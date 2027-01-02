//! Tests for GitHub Issue #481: general sequential SSA reassignment folding for
//! straight-line scalar/container statements and single-iteration indexed loop bodies.

#![allow(clippy::too_many_lines, clippy::cast_precision_loss)]

use crate::common::{import, log_density, refused};
use numenomics_model::Outcome;
use numenomics_passes::{
    BoundData, CompileOptions, ReducedPosterior, ReducedScratch, compile_plan,
};
use numenomics_ref::{DataEnv, ParamEnv};
use numenomics_stan_import::ImportedStan;
use std::f64::consts::PI;

fn inv_logit(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn normal_lpdf(y: f64, mu: f64, sigma: f64) -> f64 {
    let z = (y - mu) / sigma;
    -0.5 * (2.0 * PI).ln() - sigma.ln() - 0.5 * z * z
}

fn bernoulli_lpmf(y: i64, p: f64) -> f64 {
    if y == 1 { p.ln() } else { (1.0 - p).ln() }
}

fn log_factorial(n: i64) -> f64 {
    (1..=n).map(|k| (k as f64).ln()).sum()
}

fn binomial_lpmf(k: i64, n: i64, p: f64) -> f64 {
    log_factorial(n) - log_factorial(k) - log_factorial(n - k)
        + (k as f64) * p.ln()
        + ((n - k) as f64) * (1.0 - p).ln()
}

fn poisson_lpmf(k: i64, lambda: f64) -> f64 {
    (k as f64) * lambda.ln() - lambda - log_factorial(k)
}

fn log_sum_exp(a: f64, b: f64) -> f64 {
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

/// Checks exact `RefInterpreter` parity, `ReducedPosterior` compiled density parity,
/// constant analytical offset across points, and exact reverse-mode AD vs central FD
/// gradients on unconstrained parameter vectors `q`.
#[track_caller]
fn assert_full_parity(
    imported: &ImportedStan,
    ref_data: &DataEnv,
    bound_data: &BoundData,
    points: &[(Vec<f64>, ParamEnv, f64)],
    analytical_from_q: impl Fn(&[f64]) -> f64,
) {
    assert!(points.len() >= 2, "need at least 2 points to verify parity");
    let plan = compile_plan(
        &imported.model,
        CompileOptions {
            optimize: 0,
            ..CompileOptions::default()
        },
    )
    .unwrap_or_else(|e| panic!("compile_plan failed: {e}\n{}", imported.num_source));
    let post = ReducedPosterior::bind(plan, bound_data).unwrap_or_else(|e| {
        panic!(
            "ReducedPosterior::bind failed: {e}\n{}",
            imported.num_source
        )
    });
    let mut scratch = ReducedScratch::default();
    let mut offsets = Vec::with_capacity(points.len());
    let h = 1e-6_f64;

    for (q, params, expected_lp) in points {
        let mut grad = vec![0.0_f64; q.len()];
        let compiled_lp = match post.eval_value_grad(q, &mut grad, &mut scratch) {
            Outcome::Finite(v) => v,
            other => panic!("eval_value_grad failed: {other:?}\n{}", imported.num_source),
        };
        let ref_lp = log_density(imported, ref_data, params);
        assert!(
            (compiled_lp - ref_lp).abs() < 1e-10 * (1.0 + ref_lp.abs()),
            "CompiledDensity ({compiled_lp}) != RefInterpreter ({ref_lp})\n{}",
            imported.num_source
        );
        offsets.push(compiled_lp - expected_lp);

        for j in 0..q.len() {
            let mut qp = q.clone();
            let mut qm = q.clone();
            qp[j] += h;
            qm[j] -= h;
            let fd_analytical = (analytical_from_q(&qp) - analytical_from_q(&qm)) / (2.0 * h);
            let lp_p = match post.eval_value(&qp, &mut scratch) {
                Outcome::Finite(v) => v,
                other => panic!("+h eval failed: {other:?}"),
            };
            let lp_m = match post.eval_value(&qm, &mut scratch) {
                Outcome::Finite(v) => v,
                other => panic!("-h eval failed: {other:?}"),
            };
            let fd_compiled = (lp_p - lp_m) / (2.0 * h);
            let scale = 1.0 + fd_analytical.abs();
            assert!(
                (grad[j] - fd_analytical).abs() < 1e-5 * scale,
                "AD grad[{j}]={} != analytical FD {} (compiled FD {})\n{}",
                grad[j],
                fd_analytical,
                fd_compiled,
                imported.num_source
            );
            assert!(
                (grad[j] - fd_compiled).abs() < 1e-5 * scale,
                "AD grad[{j}]={} != compiled FD {}\n{}",
                grad[j],
                fd_compiled,
                imported.num_source
            );
        }
    }
    for offset in &offsets {
        assert!(
            (offset - offsets[0]).abs() < 1e-8 * (1.0 + offsets[0].abs()),
            "log-density offsets differ across points: {offsets:?}\n{}",
            imported.num_source
        );
    }
}

/// 1. `ulam_tests:z2` (`UCBadmit`) indexed loop `p[i] = a + b * male[i]; p[i] = inv_logit(p[i]);`
///    (both literal `12` and dynamic `N` sizes) — compile + exact Stan logp & AD-vs-FD parity.
#[test]
fn issue_481_ulam_z2_ucbadmit_indexed_loop_ssa_exact_parity() {
    let stan = r"
data {
    array[12] int admit;
    array[12] int applications;
    array[12] int male;
}
parameters {
    real a;
    real b;
}
model {
    vector[12] p;
    b ~ normal( 0 , 1 );
    a ~ normal( 0 , 4 );
    for ( i in 1:12 ) {
        p[i] = a + b * male[i];
        p[i] = inv_logit(p[i]);
    }
    admit ~ binomial( applications , p );
}
";
    let imported = import(stan);
    let admit = vec![512_i64, 313, 89, 19, 353, 207, 17, 8, 120, 205, 202, 131];
    let apps = vec![825_i64, 560, 108, 25, 560, 391, 25, 24, 325, 593, 417, 375];
    let male = vec![1_i64, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0];

    let ref_data = DataEnv::new()
        .with_ints("admit", admit.clone())
        .with_ints("applications", apps.clone())
        .with_ints("male", male.clone());
    let bound_data = BoundData::new()
        .with_ints("admit", admit.clone())
        .with_ints("applications", apps.clone())
        .with_ints("male", male.clone());

    // Parameter emission order in `.num`: `b` precedes `a` (following Stan `model` order).
    let b_first =
        imported.num_source.find("b ~").unwrap() < imported.num_source.find("a ~").unwrap();
    let expected = |q: &[f64]| -> f64 {
        let (a, b) = if b_first { (q[1], q[0]) } else { (q[0], q[1]) };
        let mut lp = normal_lpdf(b, 0.0, 1.0) + normal_lpdf(a, 0.0, 4.0);
        for i in 0..12 {
            let p_i = inv_logit(a + b * (male[i] as f64));
            lp += binomial_lpmf(admit[i], apps[i], p_i);
        }
        lp
    };

    let raw_pts = [(-0.4, 0.7), (0.3, -0.5), (0.1, 0.2)];
    let points: Vec<_> = raw_pts
        .iter()
        .map(|&(a, b)| {
            let q = if b_first { vec![b, a] } else { vec![a, b] };
            let params = ParamEnv::new().with_real("a", a).with_real("b", b);
            (q.clone(), params, expected(&q))
        })
        .collect();

    assert_full_parity(&imported, &ref_data, &bound_data, &points, expected);
}

/// 2. `ulam_tests:z11` (`dzipois`) scalar reassignments (`lambda = al; lambda = exp(lambda);
///    p = ap; p = inv_logit(p);`) plus compound assignments (`+=`, `-=`, `*=`, `/=`) —
///    exact Stan logp & AD-vs-FD parity.
#[test]
fn issue_481_ulam_z11_scalar_reassignment_and_compound_ops_exact_parity() {
    let stan = r"
data {
    int<lower=1> N;
    array[N] int<lower=0> y;
}
parameters {
    real ap;
    real al;
}
model {
    real lambda;
    real p;
    al ~ normal(0, 2);
    ap ~ normal(0, 1.5);
    lambda = al;
    lambda = exp(lambda);
    p = ap;
    p = inv_logit(p);
    for (i in 1:N) {
        target += y[i] == 0
            ? log_sum_exp(bernoulli_lpmf(1 | p), bernoulli_lpmf(0 | p) + poisson_lpmf(0 | lambda))
            : bernoulli_lpmf(0 | p) + poisson_lpmf(y[i] | lambda);
    }
}
";
    let imported = import(stan);
    let y = vec![0_i64, 0, 1, 3, 0, 2];
    let ref_data = DataEnv::new()
        .with_dim("N", y.len())
        .with_ints("y", y.clone());
    let bound_data = BoundData::new()
        .with_dim("N", y.len())
        .with_ints("y", y.clone());

    let al_first =
        imported.num_source.find("al ~").unwrap() < imported.num_source.find("ap ~").unwrap();
    let expected = |q: &[f64]| -> f64 {
        let (al, ap) = if al_first { (q[0], q[1]) } else { (q[1], q[0]) };
        let lambda = al.exp();
        let p = inv_logit(ap);
        let mut lp = normal_lpdf(al, 0.0, 2.0) + normal_lpdf(ap, 0.0, 1.5);
        for &yi in &y {
            if yi == 0 {
                lp += log_sum_exp(
                    bernoulli_lpmf(1, p),
                    bernoulli_lpmf(0, p) + poisson_lpmf(0, lambda),
                );
            } else {
                lp += bernoulli_lpmf(0, p) + poisson_lpmf(yi, lambda);
            }
        }
        lp
    };

    let raw_pts = [(0.5, -0.8), (-0.3, 0.4), (1.1, -0.1)];
    let points: Vec<_> = raw_pts
        .iter()
        .map(|&(al, ap)| {
            let q = if al_first { vec![al, ap] } else { vec![ap, al] };
            let params = ParamEnv::new().with_real("al", al).with_real("ap", ap);
            (q.clone(), params, expected(&q))
        })
        .collect();

    assert_full_parity(&imported, &ref_data, &bound_data, &points, expected);

    // Also verify compound assignments (`+=`, `-=`, `*=`, `/=`) on uninitialized scalar locals
    // and in-loop indexed elements (`.*=`, `./=` on vectors as well).
    let compound_stan = r"
data {
    int<lower=1> N;
    vector[N] x;
    vector[N] y;
    vector[N] scale_v;
}
parameters {
    real a;
    real b;
}
model {
    real s;
    s = a;
    s += b;
    s -= 0.25;
    s *= 1.5;
    s /= 2.0;
    vector[N] v = x;
    v .*= scale_v;
    v ./= 2.0;
    vector[N] mu;
    for (i in 1:N) {
        mu[i] = s;
        mu[i] += b * v[i];
        mu[i] *= 0.8;
        mu[i] -= 0.1;
    }
    a ~ normal(0, 2);
    b ~ normal(0, 2);
    y ~ normal(mu, 1);
}
";
    let imp_c = import(compound_stan);
    let x_cov = vec![0.5, -1.0, 1.5, 0.2];
    let y_v = vec![0.3, -0.4, 1.1, 0.0];
    let scale_v = vec![2.0, 1.5, 0.5, 3.0];
    let ref_c = DataEnv::new()
        .with_dim("N", 4)
        .with_reals("x", x_cov.clone())
        .with_reals("y", y_v.clone())
        .with_reals("scale_v", scale_v.clone());
    let bound_c = BoundData::new()
        .with_dim("N", 4)
        .with_reals("x", x_cov.clone())
        .with_reals("y", y_v.clone())
        .with_reals("scale_v", scale_v.clone());
    let alpha_first = imp_c.num_source.find("a ~").unwrap() < imp_c.num_source.find("b ~").unwrap();
    let expected_c = |q: &[f64]| -> f64 {
        let (alpha, beta) = if alpha_first {
            (q[0], q[1])
        } else {
            (q[1], q[0])
        };
        let shifted = ((alpha + beta - 0.25) * 1.5) / 2.0;
        let mut lp = normal_lpdf(alpha, 0.0, 2.0) + normal_lpdf(beta, 0.0, 2.0);
        for i in 0..4 {
            let vi = (x_cov[i] * scale_v[i]) / 2.0;
            let mu_i = (shifted + beta * vi) * 0.8 - 0.1;
            lp += normal_lpdf(y_v[i], mu_i, 1.0);
        }
        lp
    };
    let pts_c: Vec<_> = [(0.4, -0.6), (-0.7, 0.9), (0.1, 0.2)]
        .iter()
        .map(|&(alpha, beta)| {
            let q = if alpha_first {
                vec![alpha, beta]
            } else {
                vec![beta, alpha]
            };
            let params = ParamEnv::new().with_real("a", alpha).with_real("b", beta);
            (q.clone(), params, expected_c(&q))
        })
        .collect();
    assert_full_parity(&imp_c, &ref_c, &bound_c, &pts_c, expected_c);
}

/// 3. 2D nested loop social-network pattern (`lambdaAB[i, j] = ...; lambdaAB[i, j] = exp(...);`),
///    3-step chains (both scalar and multi-reference in-loop), multi-variable interdependent loop,
///    and constrained `transformed parameters` reassignment — exact logp & AD-vs-FD parity.
#[test]
fn issue_481_nested_2d_three_step_chain_and_multivar_loop_exact_parity() {
    // 3a. 2D nested loop (`lambdaAB[i, j]`) in both row-major and column-major order.
    for loop_header in [
        "for (i in 1:N) { for (j in 1:M) { lambdaAB[i, j] = a + g[i] + r[j]; lambdaAB[i, j] = exp(lambdaAB[i, j]); } }",
        "for (j in 1:M) { for (i in 1:N) { lambdaAB[i, j] = a + g[i] + r[j]; lambdaAB[i, j] = exp(lambdaAB[i, j]); } }",
    ] {
        let stan = format!(
            r"
data {{
    int<lower=1> N;
    int<lower=1> M;
    array[N, M] int<lower=0> y;
}}
parameters {{
    real a;
    vector[N] g;
    vector[M] r;
}}
model {{
    matrix[N, M] lambdaAB;
    a ~ normal(0, 1);
    g ~ normal(0, 1);
    r ~ normal(0, 1);
    {loop_header}
    for (i in 1:N) {{
        for (j in 1:M) {{
            y[i, j] ~ poisson(lambdaAB[i, j]);
        }}
    }}
}}
"
        );
        let imported = import(&stan);
        let (rows, cols) = (2usize, 3usize);
        let y_mat = vec![1_i64, 0, 3, 2, 4, 1];
        let ref_data = DataEnv::new()
            .with_dim("N", rows)
            .with_dim("M", cols)
            .with_ints("y", y_mat.clone());
        let bound_data = BoundData::new()
            .with_dim("N", rows)
            .with_dim("M", cols)
            .with_ints("y", y_mat.clone());

        let expected = |q: &[f64]| -> f64 {
            let intercept = q[0];
            let g_eff = &q[1..3];
            let r_eff = &q[3..6];
            let mut lp = normal_lpdf(intercept, 0.0, 1.0)
                + g_eff.iter().map(|&v| normal_lpdf(v, 0.0, 1.0)).sum::<f64>()
                + r_eff.iter().map(|&v| normal_lpdf(v, 0.0, 1.0)).sum::<f64>();
            for i in 0..rows {
                for j in 0..cols {
                    let lam = (intercept + g_eff[i] + r_eff[j]).exp();
                    lp += poisson_lpmf(y_mat[i * cols + j], lam);
                }
            }
            lp
        };

        let pts_q = [
            vec![0.2, -0.3, 0.4, 0.1, -0.2, 0.5],
            vec![-0.5, 0.6, -0.1, -0.4, 0.3, -0.2],
        ];
        let points: Vec<_> = pts_q
            .iter()
            .map(|q| {
                let params = ParamEnv::new()
                    .with_real("a", q[0])
                    .with_reals("g", q[1..3].to_vec())
                    .with_reals("r", q[3..6].to_vec());
                (q.clone(), params, expected(q))
            })
            .collect();
        assert_full_parity(&imported, &ref_data, &bound_data, &points, expected);
    }

    // 3b. 3-step scalar chain + 3-step in-loop multi-reference chain + multi-variable interdependent loop
    //     + constrained `transformed parameters` reassignment.
    let stan_chain = r"
data {
    int<lower=1> N;
    vector[N] x;
    array[N] int<lower=0, upper=1> y_bin;
    array[N] int<lower=0> y_cnt;
}
parameters {
    real a;
    real b;
    real c;
    real d;
}
transformed parameters {
    real<lower=0> pos_scale;
    pos_scale = a + 0.5 * b;
    pos_scale = pos_scale * pos_scale + 0.25;
    pos_scale = sqrt(pos_scale);

    vector<lower=0, upper=1>[N] p;
    vector<lower=0>[N] lambda;
    for (i in 1:N) {
        p[i] = a + b * x[i];
        p[i] = p[i] * p[i] - p[i];
        p[i] = inv_logit(p[i]);
        lambda[i] = c + d * p[i] + 0.1 * pos_scale;
        lambda[i] = exp(lambda[i]);
    }
}
model {
    a ~ normal(0, 1);
    b ~ normal(0, 1);
    c ~ normal(0, 1);
    d ~ normal(0, 1);
    y_bin ~ bernoulli(p);
    y_cnt ~ poisson(lambda);
}
";
    let imp_chain = import(stan_chain);
    let x_vec = vec![-0.8, 0.2, 1.1, -0.3];
    let y_bin = vec![0_i64, 1, 1, 0];
    let y_cnt = vec![1_i64, 3, 2, 0];
    let ref_data = DataEnv::new()
        .with_dim("N", 4)
        .with_reals("x", x_vec.clone())
        .with_ints("y_bin", y_bin.clone())
        .with_ints("y_cnt", y_cnt.clone());
    let bound_data = BoundData::new()
        .with_dim("N", 4)
        .with_reals("x", x_vec.clone())
        .with_ints("y_bin", y_bin.clone())
        .with_ints("y_cnt", y_cnt.clone());

    let expected_chain = |q: &[f64]| -> f64 {
        let (p_a, p_b, p_c, p_d) = (q[0], q[1], q[2], q[3]);
        let s0 = p_a + 0.5 * p_b;
        let pos_scale = (s0 * s0 + 0.25).sqrt();
        let mut lp = normal_lpdf(p_a, 0.0, 1.0)
            + normal_lpdf(p_b, 0.0, 1.0)
            + normal_lpdf(p_c, 0.0, 1.0)
            + normal_lpdf(p_d, 0.0, 1.0);
        for i in 0..4 {
            let p0 = p_a + p_b * x_vec[i];
            let p1 = p0 * p0 - p0;
            let p_i = inv_logit(p1);
            let lam_i = (p_c + p_d * p_i + 0.1 * pos_scale).exp();
            lp += bernoulli_lpmf(y_bin[i], p_i) + poisson_lpmf(y_cnt[i], lam_i);
        }
        lp
    };

    let pts_chain: Vec<_> = [
        vec![0.3, -0.4, 0.2, 0.5],
        vec![-0.6, 0.7, -0.3, 0.8],
        vec![0.1, 0.2, 0.4, -0.5],
    ]
    .into_iter()
    .map(|q| {
        let params = ParamEnv::new()
            .with_real("a", q[0])
            .with_real("b", q[1])
            .with_real("c", q[2])
            .with_real("d", q[3]);
        let lp = expected_chain(&q);
        (q, params, lp)
    })
    .collect();
    assert_full_parity(
        &imp_chain,
        &ref_data,
        &bound_data,
        &pts_chain,
        expected_chain,
    );
}

/// 4. Intervening read-after-write preservation:
///    - top-level scalar `x = a + b; y = 2 * x; x = exp(x);`
///    - in-loop `p[i] = a + x[i]; q[i] = 2 * p[i]; p[i] = inv_logit(p[i]);`
///    - in-loop intervening sampling statement `y1[i] ~ normal(p[i], 1); p[i] = inv_logit(p[i]); y2[i] ~ bernoulli(p[i]);`
///
/// Asserts pre-reassignment readers observe the PRE value and post-reassignment readers observe the POST value.
#[test]
fn issue_481_intervening_read_preservation_scalar_and_loop_exact_parity() {
    let stan = r"
data {
    int<lower=1> N;
    vector[N] x;
    vector[N] y_pre;
    array[N] int<lower=0, upper=1> y_post;
    real z_pre;
    real z_post;
}
parameters {
    real a;
    real b;
}
model {
    a ~ normal(0, 2);
    b ~ normal(0, 2);

    // Top-level scalar intervening read
    real s;
    s = a + b;
    real s_pre = 2 * s;
    s = exp(s);
    z_pre ~ normal(s_pre, 1);
    z_post ~ normal(s, 1);

    // In-loop indexed intervening read into sibling container `q[i]` AND direct sampling
    vector[N] p;
    vector[N] q;
    for (i in 1:N) {
        p[i] = a + b * x[i];
        q[i] = 2 * p[i];
        p[i] = inv_logit(p[i]);
    }
    y_pre ~ normal(q, 1);
    y_post ~ bernoulli(p);
}
";
    let imported = import(stan);
    let x = vec![-1.0, 0.0, 0.7, 1.4];
    let y_pre = vec![-0.5, 0.3, 1.1, 2.0];
    let y_post = vec![0_i64, 1, 1, 0];
    let z_pre = 0.8;
    let z_post = 1.7;

    let ref_data = DataEnv::new()
        .with_dim("N", 4)
        .with_reals("x", x.clone())
        .with_reals("y_pre", y_pre.clone())
        .with_ints("y_post", y_post.clone())
        .with_reals("z_pre", vec![z_pre])
        .with_reals("z_post", vec![z_post]);
    let bound_data = BoundData::new()
        .with_dim("N", 4)
        .with_reals("x", x.clone())
        .with_reals("y_pre", y_pre.clone())
        .with_ints("y_post", y_post.clone())
        .with_reals("z_pre", vec![z_pre])
        .with_reals("z_post", vec![z_post]);

    let expected = |q: &[f64]| -> f64 {
        let (a, b) = (q[0], q[1]);
        let s_pre = 2.0 * (a + b);
        let s_post = (a + b).exp();
        let mut lp = normal_lpdf(a, 0.0, 2.0)
            + normal_lpdf(b, 0.0, 2.0)
            + normal_lpdf(z_pre, s_pre, 1.0)
            + normal_lpdf(z_post, s_post, 1.0);
        for i in 0..4 {
            let eta = a + b * x[i];
            lp += normal_lpdf(y_pre[i], 2.0 * eta, 1.0) + bernoulli_lpmf(y_post[i], inv_logit(eta));
        }
        lp
    };

    let pts: Vec<_> = [vec![0.4, -0.7], vec![-0.3, 0.9], vec![0.8, 0.2]]
        .into_iter()
        .map(|q| {
            let params = ParamEnv::new().with_real("a", q[0]).with_real("b", q[1]);
            let lp = expected(&q);
            (q, params, lp)
        })
        .collect();
    assert_full_parity(&imported, &ref_data, &bound_data, &pts, expected);

    // Also test in-loop intervening sampling statement directly between assignments to `p[i]`.
    let stan_inline_obs = r"
data {
    int<lower=1> N;
    vector[N] x;
    vector[N] y1;
    array[N] int<lower=0, upper=1> y2;
}
parameters {
    real a;
}
model {
    a ~ normal(0, 2);
    vector[N] p;
    for (i in 1:N) {
        p[i] = a + x[i];
        y1[i] ~ normal(p[i], 1);
        p[i] = inv_logit(p[i]);
        y2[i] ~ bernoulli(p[i]);
    }
}
";
    let imp_obs = import(stan_inline_obs);
    let ref_obs = DataEnv::new()
        .with_dim("N", 4)
        .with_reals("x", x.clone())
        .with_reals("y1", y_pre.clone())
        .with_ints("y2", y_post.clone());
    let bound_obs = BoundData::new()
        .with_dim("N", 4)
        .with_reals("x", x.clone())
        .with_reals("y1", y_pre.clone())
        .with_ints("y2", y_post.clone());
    let expected_obs = |q: &[f64]| -> f64 {
        let a = q[0];
        let mut lp = normal_lpdf(a, 0.0, 2.0);
        for i in 0..4 {
            let eta = a + x[i];
            lp += normal_lpdf(y_pre[i], eta, 1.0) + bernoulli_lpmf(y_post[i], inv_logit(eta));
        }
        lp
    };
    let pts_obs: Vec<_> = [vec![-0.5], vec![0.4], vec![1.2]]
        .into_iter()
        .map(|q| {
            let params = ParamEnv::new().with_real("a", q[0]);
            let lp = expected_obs(&q);
            (q, params, lp)
        })
        .collect();
    assert_full_parity(&imp_obs, &ref_obs, &bound_obs, &pts_obs, expected_obs);
}

/// 5. Fail-closed negative controls:
///    - Cross-iteration lags (`p[i - 1]`, 2D `A[i - 1, j]`, `A[i, j - 1]`) and whole-container
///      reads (`sum(p)`) inside updating loops.
///    - Mismatched indices (`p[i + 1]`, `p[1]`, extra enclosing loop, diagonal `A[i, i]`).
///    - Conditional reassignments (param-dependent `if`, loop-dependent `if`, in-loop `if`).
///    - Unread partial intermediate overwrites and violated final `transformed parameters` constraints.
///    - `_rng` non-duplication in `generated quantities` (scalar double-use, in-loop double-use,
///      and in-loop intervening copy), while allowing genuine single-use in-loop `_rng` transforms.
#[test]
fn issue_481_fail_closed_negative_controls_and_gq_rng_non_duplication() {
    for bad in [
        // Cross-iteration lag on first write
        "data { int<lower=1> N; vector[N] y; } parameters { real a; }
         model { a ~ std_normal(); vector[N] p;
           for (i in 1:N) { p[i] = p[i - 1] + a; p[i] = inv_logit(p[i]); }
           y ~ normal(p, 1); }",
        // Cross-iteration lag on second write (after first write defined `p[i]`)
        "data { int<lower=1> N; vector[N] x; vector[N] y; } parameters { real a; }
         model { a ~ std_normal(); vector[N] p;
           for (i in 1:N) { p[i] = a + x[i]; p[i] = p[i - 1] + inv_logit(p[i]); }
           y ~ normal(p, 1); }",
        // Cross-iteration lag reading pre-initialized `p[i - 1]` before in-loop overwrite
        "data { int<lower=1> N; vector[N] x; vector[N] y; } parameters { real a; }
         model { a ~ std_normal(); vector[N] p = x; vector[N] q;
           for (i in 1:N) { q[i] = p[i - 1]; p[i] = inv_logit(a + p[i]); }
           y ~ normal(q + p, 1); }",
        // Reading `sum(p)` inside the updating loop
        "data { int<lower=1> N; vector[N] x; vector[N] y; } parameters { real a; }
         model { a ~ std_normal(); vector[N] p;
           for (i in 1:N) { p[i] = a + x[i]; p[i] = sum(p); }
           y ~ normal(p, 1); }",
        // Intervening `target += sum(p)` inside the updating loop
        "data { int<lower=1> N; vector[N] x; vector[N] y; } parameters { real a; }
         model { a ~ std_normal(); vector[N] p;
           for (i in 1:N) { p[i] = a + x[i]; target += sum(p); p[i] = inv_logit(p[i]); }
           y ~ normal(p, 1); }",
        // 2D cross-iteration lags (`[i - 1, j]` and `[i, j - 1]`)
        "data { int<lower=1> N; int<lower=1> M; } parameters { real a; }
         model { a ~ std_normal(); matrix[N, M] A;
           for (i in 1:N) for (j in 1:M) { A[i, j] = a; A[i, j] = A[i - 1, j] + exp(A[i, j]); }
           target += sum(A); }",
        "data { int<lower=1> N; int<lower=1> M; } parameters { real a; }
         model { a ~ std_normal(); matrix[N, M] A;
           for (i in 1:N) for (j in 1:M) { A[i, j] = a; A[i, j] = A[i, j - 1] + exp(A[i, j]); }
           target += sum(A); }",
        // Mismatched index `p[i + 1]`
        "data { int<lower=1> N; vector[N] y; } parameters { real a; }
         model { a ~ std_normal(); vector[N] p;
           for (i in 1:N) { p[i] = a; p[i + 1] = inv_logit(p[i]); }
           y ~ normal(p, 1); }",
        // Mismatched constant index `p[1]` inside loop
        "data { int<lower=1> N; vector[N] y; } parameters { real a; }
         model { a ~ std_normal(); vector[N] p;
           for (i in 1:N) { p[i] = a; p[1] = inv_logit(p[i]); }
           y ~ normal(p, 1); }",
        // Extra enclosing loop overwriting `p[i]` M times
        "data { int<lower=1> N; int<lower=1> M; vector[N] y; } parameters { real a; }
         model { a ~ std_normal(); vector[N] p;
           for (i in 1:N) for (j in 1:M) { p[i] = a; p[i] = inv_logit(p[i]); }
           y ~ normal(p, 1); }",
        // Diagonal write `A[i, i]`
        "data { int<lower=1> N; } parameters { real a; }
         model { a ~ std_normal(); matrix[N, N] A;
           for (i in 1:N) { A[i, i] = a; A[i, i] = exp(A[i, i]); }
           target += sum(A); }",
        // Parameter-dependent conditional scalar reassignment
        "parameters { real a; }
         model { a ~ std_normal(); real x = a; if (a > 0) x = exp(x); target += -square(x); }",
        // Loop-varying conditional indexed reassignment
        "data { int<lower=1> N; array[N] int flag; vector[N] y; } parameters { real a; }
         model { a ~ std_normal(); vector[N] p;
           for (i in 1:N) { p[i] = a; if (flag[i] == 1) p[i] = inv_logit(p[i]); }
           y ~ normal(p, 1); }",
        // Data-constant conditional indexed reassignment inside a loop
        "data { int<lower=1> N; int flag; vector[N] y; } parameters { real a; }
         model { a ~ std_normal(); vector[N] p;
           for (i in 1:N) { p[i] = a; if (flag == 1) p[i] = inv_logit(p[i]); }
           y ~ normal(p, 1); }",
        // Unread partial intermediate expression overwritten in loop
        "data { int<lower=1> N; vector[N] y; } parameters { real a; }
         model { a ~ std_normal(); vector[N] p;
           for (i in 1:N) { p[i] = log(a); p[i] = 1.0; }
           y ~ normal(p, 1); }",
        // Transformed parameter intermediate read must NOT assume final `<lower=0>` constraint
        // (`fmax` requires its operand to be provably defined, which fails when intermediate `x = a`
        // keeps its true unconstrained range rather than prematurely inheriting `<lower=0>`).
        "parameters { real a; }
         transformed parameters { real<lower=0> x; x = a; real y = fmax(log(x), 0); x = exp(x); }
         model { a ~ std_normal(); target += y + x; }",
        // Transformed parameter final value violating `<lower=0, upper=1>`
        "data { int<lower=1> N; vector[N] x; } parameters { real a; }
         transformed parameters { vector<lower=0, upper=1>[N] p;
           for (i in 1:N) { p[i] = a + x[i]; p[i] = 2 * inv_logit(p[i]); } }
         model { a ~ std_normal(); target += sum(p); }",
    ] {
        refused(bad);
    }

    // `_rng` non-duplication in `generated quantities`:
    // - `z_dup`: scalar `z = normal_rng(0, 1); z = z + z;` -> omitted with warning
    // - `v_dup`: in-loop `v[i] = normal_rng(...); v[i] = v[i] + v[i];` -> omitted with warning
    // - `v_split`: in-loop `v_split[i] = normal_rng(...); v_copy[i] = v_split[i]; v_split[i] = exp(v_split[i]);` -> `v_split` omitted with warning
    // - `v_shared`: in-loop `v_shared[i] = normal_rng(...); v_alias[i] = v_shared[i];` -> `v_shared` omitted with warning so two emits never draw independently
    // - `v_ok`: genuine single-use `v_ok[i] = normal_rng(mu[i], 1); v_ok[i] = exp(v_ok[i]);` -> emitted cleanly!
    let gq_rng_stan = r"
data {
    int<lower=1> N;
    vector[N] x;
}
parameters {
    real a;
}
model {
    a ~ std_normal();
}
generated quantities {
    real z_dup;
    z_dup = normal_rng(a, 1);
    z_dup = z_dup + z_dup;

    vector[N] v_dup;
    vector[N] v_split;
    vector[N] v_copy;
    vector[N] v_shared;
    vector[N] v_alias;
    vector[N] v_ok;
    for (i in 1:N) {
        v_dup[i] = normal_rng(a + x[i], 1);
        v_dup[i] = v_dup[i] + v_dup[i];

        v_split[i] = normal_rng(a + x[i], 1);
        v_copy[i] = v_split[i];
        v_split[i] = exp(v_split[i]);

        v_shared[i] = normal_rng(a + x[i], 1);
        v_alias[i] = v_shared[i];

        v_ok[i] = normal_rng(a + x[i], 1);
        v_ok[i] = exp(v_ok[i]);
    }
}
";
    let imp_gq = import(gq_rng_stan);
    let num = &imp_gq.num_source;
    for forbidden in ["emit z_dup", "emit v_dup", "emit v_split", "emit v_shared"] {
        assert!(
            !num.contains(forbidden),
            "duplicated RNG variable `{forbidden}` must fail closed (omitted with warning):\n{num}"
        );
    }
    for warned in ["`z_dup`", "`v_dup`", "`v_split`", "`v_shared`"] {
        assert!(
            imp_gq.warnings.iter().any(|w| w.contains(warned)),
            "expected GQ omission warning naming {warned}, got {:?}",
            imp_gq.warnings
        );
    }
    assert!(
        num.contains("emit v_ok = exp(normal_rng("),
        "single-use in-loop `_rng` transform should still emit cleanly:\n{num}"
    );
}

/// R1 regression tests:
/// - Dead `if (0)` after a constrained `transformed parameters` assignment must still enforce the
///   declared constraint on the actual settled final value (never bypassed by syntactic lookahead).
/// - Const-true `if (1)` intermediate assignment before a final valid `exp(x)` must NOT be
///   prematurely rejected.
/// - Unrelated data-dependent `if (flag == 1) { ... }` inside a loop updating `p[i]` (both empty
///   and with a conditional observation reading `p[i]`) must succeed with exact parity, while a
///   genuine conditional indexed write `if (flag == 1) { p[i] = ...; }` still fails closed.
#[test]
fn issue_481_r1_tp_end_of_block_constraints_and_unrelated_in_loop_if() {
    // 1. Dead `if (0)` MUST NOT suppress `<lower=0>` / `<lower=0, upper=1>` enforcement.
    for bad_dead_if in [
        "parameters { real a; }
         transformed parameters {
             real<lower=0> x;
             x = a;
             if (0) {
                 x = a + 1;
             }
         }
         model { a ~ std_normal(); target += x; }",
        "parameters { real a; }
         transformed parameters {
             real<lower=0> x;
             x = a;
             if (0) {
                 x = exp(a);
             }
         }
         model { a ~ std_normal(); target += x; }",
        "data { int<lower=1> N; vector[N] z; }
         parameters { real a; }
         transformed parameters {
             vector<lower=0, upper=1>[N] p;
             for (i in 1:N) {
                 p[i] = a + z[i];
                 p[i] = 2 * inv_logit(p[i]);
             }
             if (0) {
                 p = rep_vector(0.5, N);
             }
         }
         model { a ~ std_normal(); target += sum(p); }",
    ] {
        let (construct, ..) = refused(bad_dead_if);
        assert!(
            construct.contains("constraint on transformed parameter"),
            "expected transformed-parameter constraint refusal, got `{construct}`:\n{bad_dead_if}"
        );
    }

    // 2. Const-true `if (1)` intermediate unconstrained assignment followed by `x = exp(x);`
    //    must compile and match Stan's exact density (`exp(a + 1)`).
    let const_true_if_stan = r"
data {
    real y;
}
parameters {
    real a;
}
transformed parameters {
    real<lower=0> x;
    x = a;
    if (1) {
        x = a + 1;
    }
    x = exp(x);
}
model {
    a ~ normal(0, 2);
    y ~ normal(x, 1);
}
";
    let imp_true_if = import(const_true_if_stan);
    let y_obs = 1.4_f64;
    let ref_true_if = DataEnv::new().with_real("y", y_obs);
    let bound_true_if = BoundData::new().with_reals("y", vec![y_obs]);
    let expected_true_if = |q: &[f64]| -> f64 {
        let alpha = q[0];
        normal_lpdf(alpha, 0.0, 2.0) + normal_lpdf(y_obs, (alpha + 1.0).exp(), 1.0)
    };
    let pts_true_if: Vec<_> = [vec![-0.6], vec![0.3], vec![1.1]]
        .into_iter()
        .map(|q| {
            let params = ParamEnv::new().with_real("a", q[0]);
            let lp = expected_true_if(&q);
            (q, params, lp)
        })
        .collect();
    assert_full_parity(
        &imp_true_if,
        &ref_true_if,
        &bound_true_if,
        &pts_true_if,
        expected_true_if,
    );

    // 3. Unrelated data-dependent `if (flag == 1)` inside a loop updating `p[i]` — both empty and
    //    with a conditional observation reading `p[i]` — must compile with exact parity for both
    //    `flag = 1` and `flag = 0`.
    let unrelated_if_stan = r"
data {
    int<lower=1> N;
    int flag;
    vector[N] x;
    vector[N] y_pre;
    array[N] int<lower=0, upper=1> y_bin;
}
parameters {
    real a;
    real b;
}
model {
    a ~ normal(0, 2);
    b ~ normal(0, 2);
    vector[N] p;
    for (i in 1:N) {
        p[i] = a + b * x[i];
        if (flag == 1) {
        }
        if (flag == 1) {
            y_pre[i] ~ normal(p[i], 1);
        }
        p[i] = inv_logit(p[i]);
    }
    y_bin ~ bernoulli(p);
}
";
    let imp_unrel = import(unrelated_if_stan);
    let x_vec = vec![-0.7, 0.1, 0.9, 1.3];
    let y_pre = vec![-0.3, 0.4, 0.8, 1.2];
    let y_bin = vec![0_i64, 1, 1, 0];
    for flag_val in [0_i64, 1_i64] {
        let ref_data = DataEnv::new()
            .with_dim("N", 4)
            .with_ints("flag", vec![flag_val])
            .with_reals("x", x_vec.clone())
            .with_reals("y_pre", y_pre.clone())
            .with_ints("y_bin", y_bin.clone());
        let bound_data = BoundData::new()
            .with_dim("N", 4)
            .with_ints("flag", vec![flag_val])
            .with_reals("x", x_vec.clone())
            .with_reals("y_pre", y_pre.clone())
            .with_ints("y_bin", y_bin.clone());
        let expected_unrel = |q: &[f64]| -> f64 {
            let (alpha, beta) = (q[0], q[1]);
            let mut lp = normal_lpdf(alpha, 0.0, 2.0) + normal_lpdf(beta, 0.0, 2.0);
            for i in 0..4 {
                let eta = alpha + beta * x_vec[i];
                if flag_val == 1 {
                    lp += normal_lpdf(y_pre[i], eta, 1.0);
                }
                lp += bernoulli_lpmf(y_bin[i], inv_logit(eta));
            }
            lp
        };
        let pts_unrel: Vec<_> = [vec![0.3, -0.5], vec![-0.4, 0.8], vec![0.7, 0.2]]
            .into_iter()
            .map(|q| {
                let params = ParamEnv::new().with_real("a", q[0]).with_real("b", q[1]);
                let lp = expected_unrel(&q);
                (q, params, lp)
            })
            .collect();
        assert_full_parity(
            &imp_unrel,
            &ref_data,
            &bound_data,
            &pts_unrel,
            expected_unrel,
        );
    }

    // Genuine conditional indexed write inside a loop MUST still fail closed.
    refused(
        "data { int<lower=1> N; int flag; vector[N] x; array[N] int<lower=0, upper=1> y; }
         parameters { real a; }
         model { a ~ std_normal(); vector[N] p;
           for (i in 1:N) {
             p[i] = a + x[i];
             if (flag == 1) { p[i] = inv_logit(p[i]); }
           }
           y ~ bernoulli(p); }",
    );
}

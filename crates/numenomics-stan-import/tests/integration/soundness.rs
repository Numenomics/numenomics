//! Counterexamples from the mathematical review of PR #204, and sweeps over
//! the distributions, functions and operators that the importer accepts.
//!
//! Every case either keeps the Stan log density up to a constant or is refused.

use crate::common::{assert_same_density, import, import_model, log_density, refused};
use numenomics_model::Outcome;
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_stan_import::{ImportedStan, StanImportError, import_stan};
use std::f64::consts::{LN_2, PI};

fn real(name: &str, value: f64) -> ParamEnv {
    ParamEnv::new().with_real(name, value)
}

fn std_normal(x: f64) -> f64 {
    -0.5 * x * x - 0.5 * (2.0 * PI).ln()
}

fn normal(y: f64, mu: f64, sigma: f64) -> f64 {
    std_normal((y - mu) / sigma) - sigma.ln()
}

/// Checks a model with one real parameter `x` against a Stan density.
#[track_caller]
fn assert_density_of_x(imported: &ImportedStan, points: &[f64], stan: impl Fn(f64) -> f64) {
    let points: Vec<_> = points.iter().map(|&x| (real("x", x), stan(x))).collect();
    assert_same_density(imported, &DataEnv::new(), &points);
}

#[track_caller]
fn assert_refused(stan: &str, construct: &str) {
    let (got, ..) = refused(stan);
    assert!(
        got.contains(construct),
        "`{got}` is not `{construct}`\n{stan}"
    );
}

/// Refusal of a model over `real x` with a standard normal prior.
#[track_caller]
fn assert_model_refused(model: &str, construct: &str) {
    assert_refused(
        &format!("parameters {{ real x; }} model {{ x ~ std_normal(); {model} }}"),
        construct,
    );
}

// ---- P0-1: side effects of unused definitions ------------------------------

#[test]
fn an_unused_call_that_changes_target_is_refused() {
    let functions = "functions { real bump_lp(real x) { target += x; return x; }
        real check(real x) { if (x < 0) reject(x); return x; } }";
    for definition in [
        "real a = bump_lp(x);",
        "real a; a = bump_lp(x);",
        "real a = 1 + square(bump_lp(x));",
        "real a = x; a = bump_lp(x);",
        "real a = check(x);",
        "vector[3] a; for (i in 1:3) a[i] = bump_lp(x);",
        "for (i in 1:3) { real a = bump_lp(x); }",
    ] {
        for (tp, model) in [(definition, ""), ("", definition)] {
            refused(&format!(
                "{functions} parameters {{ real x; }} transformed parameters {{ {tp} }}
                 model {{ {model} x ~ std_normal(); }}"
            ));
        }
    }
}

// ---- P0-2: accumulators ----------------------------------------------------

#[test]
fn an_accumulator_keeps_its_value_when_it_is_read() {
    let imported = import(
        "parameters { real x; } model { x ~ std_normal(); real lp = 0;
           lp += x; target += lp; lp += x; target += lp; }",
    );
    assert_density_of_x(&imported, &[0.0, 1.0, -2.0], |x| std_normal(x) + 3.0 * x);

    // The same with a likelihood term.
    let imported = import(
        "data { real y; } parameters { real x; } model { x ~ std_normal(); real lp = 0;
           lp += normal_lpdf(y | x, 1); target += lp; target += lp; }",
    );
    let point = |x: f64| (real("x", x), std_normal(x) + 2.0 * normal(0.7, x, 1.0));
    assert_same_density(
        &imported,
        &DataEnv::new().with_real("y", 0.7),
        &[point(0.0), point(1.0), point(-2.0)],
    );
}

#[test]
fn an_accumulator_that_cannot_be_kept_is_refused() {
    let prior = "real lp = 0; lp += normal_lpdf(x | 0, 1);";
    let tail = "x ~ std_normal(); real lp = 0; target += lp; lp += -x^2;";
    for (model, construct) in [
        (
            format!("{prior} target += lp; target += lp;"),
            "counted twice",
        ),
        (prior.to_owned(), "never reaches target"),
        (tail.to_owned(), "never reaches target"),
        (
            "x ~ std_normal(); real lp = 0; lp += x; target += 2 * lp;".to_owned(),
            "accumulator",
        ),
        (
            "x ~ std_normal(); real lp = 0; lp += x; target += -lp;".to_owned(),
            "accumulator",
        ),
    ] {
        assert_refused(
            &format!("parameters {{ real x; }} model {{ {model} }}"),
            construct,
        );
    }
}

// ---- P0-3: weights ---------------------------------------------------------

#[test]
fn weights_must_be_nonnegative() {
    for weight in [
        "-1",
        "-0.5",
        "(1 - 3)",
        "x",
        "(x - 1)",
        "u",
        "-square(x)",
        "w",
        "v[1]",
    ] {
        assert_refused(
            &format!(
                "data {{ real y; real w; vector<lower=-1>[3] v; }} transformed data {{ real u = -2; }}
                 parameters {{ real x; }} model {{ x ~ std_normal(); target += {weight} * normal_lpdf(y | x, 1); }}"
            ),
            "weight of normal_lpdf",
        );
    }
}

#[test]
fn a_parameter_as_weight_multiplies_the_exact_density() {
    // `w * normal_lpdf(x | 0, 1)` must not gain `w * log(2)` for `x > 0`.
    let imported = import(
        "parameters { real<lower=0> w; real<lower=0> x; }
         model { w ~ exponential(1); target += w * normal_lpdf(x | 0, 1); }",
    );
    assert!(!imported.num_source.contains("half_normal"));
    let point = |w: f64, x: f64| {
        let params = ParamEnv::new().with_real("w", w).with_real("x", x);
        (params, -w + w * std_normal(x))
    };
    assert_same_density(
        &imported,
        &DataEnv::new(),
        &[point(1.0, 1.0), point(3.0, 0.2), point(0.1, 2.0)],
    );
    // A fixed weight only adds a constant.
    let imported =
        import("parameters { real<lower=0> x; } model { target += 3 * normal_lpdf(x | 0, 1); }");
    assert_density_of_x(&imported, &[0.5, 1.0, 3.0], |x| 3.0 * std_normal(x));
    // Here Stan drops constants that the weight should multiply.
    for density in ["normal_lupdf(x | 0, 1)", "normal_lupdf(y | x, 1)"] {
        assert_refused(
            &format!(
                "data {{ real y; }} parameters {{ real<lower=0> w; real x; }}
                 model {{ w ~ exponential(1); target += -x^2; target += w * {density}; }}"
            ),
            "parameter as weight",
        );
    }
}

// ---- P0-4: constraints on transformed parameters ---------------------------

#[test]
fn a_constraint_that_can_fail_is_refused() {
    for declaration in [
        "real<lower=0> a = x;",
        "real<lower=0> a; a = x;",
        "real<upper=1> a = exp(x);",
        "real<lower=0, upper=1> a = 2 * inv_logit(x);",
        "real<lower=1> a = square(x);",
        "real<lower=x> a = 1;",
        "vector<lower=0>[2] a = rep_vector(x, 2);",
        "vector<lower=0>[2] a; for (i in 1:2) a[i] = x * i;",
        "simplex[2] a = rep_vector(exp(x), 2);",
        "ordered[2] a = rep_vector(x, 2);",
        "real<lower=0> a = x / square(x);",
    ] {
        assert_refused(
            &format!(
                "parameters {{ real x; }} transformed parameters {{ {declaration} }}
                 model {{ x ~ std_normal(); }}"
            ),
            "constraint on transformed parameter",
        );
    }
}

#[test]
fn a_constraint_that_always_holds_is_kept_implicitly() {
    for (declaration, term) in [
        ("real<lower=0> a = exp(x);", "exp(x)"),
        ("real<lower=0> a = square(x) + 1;", "square"),
        ("real<lower=0> a = s * sqrt(s);", "sqrt"),
        ("real<lower=0, upper=1> a = inv_logit(x);", "sigmoid"),
        ("real<lower=0, upper=1> a = 1 - inv_logit(x);", "sigmoid"),
        ("real<lower=-1, upper=1> a = tanh(x);", "tanh"),
        ("real<lower=0> a = fmax(x, 0.5);", "select"),
    ] {
        let imported = import(&format!(
            "parameters {{ real x; real<lower=0> s; }} transformed parameters {{ {declaration} }}
             model {{ x ~ std_normal(); s ~ exponential(1); target += -a; }}"
        ));
        assert!(
            imported.num_source.contains(term),
            "{}",
            imported.num_source
        );
    }
    import(
        "parameters { vector[3] e; } transformed parameters { simplex[3] p = softmax(e); }
         model { e ~ std_normal(); target += sum(log(p)); }",
    );
    // Without parameters the check cannot tell draws apart.
    import(
        "data { real y; } transformed data { real<lower=0> s = y; } parameters { real x; }
         model { x ~ normal(0, s); }",
    );
}

// ---- P0-5: dimension aliases -----------------------------------------------

#[test]
fn a_reassigned_size_is_not_a_dimension() {
    for transformed_data in [
        "int K = 2; K = 3;",
        "int K; K = 3;",
        "int K = 2; for (i in 1:3) K = i;",
        "{ int K = 2; } { int K = 3; }",
    ] {
        refused(&format!(
            "transformed data {{ {transformed_data} }} parameters {{ vector[K] x; }}
             model {{ x ~ std_normal(); }}"
        ));
    }
    let imported = import(
        "transformed data { int K = 3; } parameters { vector[K] x; } model { x ~ std_normal(); }",
    );
    assert!(imported.num_source.contains("K = 3"));
}

// ---- P0-6: sizes -----------------------------------------------------------

#[test]
fn size_functions_follow_the_stan_shape() {
    for (call, size) in [
        ("rows(v)", 3.0),
        ("cols(v)", 1.0),
        ("size(v)", 3.0),
        ("num_elements(v)", 3.0),
        ("rows(v')", 1.0),
        ("cols(v')", 3.0),
        ("rows(M)", 2.0),
        ("cols(M)", 3.0),
        ("rows(M')", 3.0),
        ("cols(M')", 2.0),
        ("size(M)", 6.0),
        ("num_elements(M)", 6.0),
        ("rows(to_vector(M))", 6.0),
        ("cols(to_vector(M))", 1.0),
        ("size(to_vector(M))", 6.0),
        ("size(A)", 4.0),
        ("num_elements(A)", 12.0),
        ("size(x)", 1.0),
        ("cols(M[1])", 3.0),
        ("rows(M[1])", 1.0),
        ("rows(M[, 1])", 2.0),
    ] {
        let imported = import(&format!(
            "data {{ vector[3] v; matrix[2, 3] M; array[4] vector[3] A; }} parameters {{ real x; }}
             model {{ x ~ std_normal(); target += {call} * x; }}"
        ));
        let data = DataEnv::new()
            .with_reals("v", vec![0.0; 3])
            .with_reals("M", vec![0.0; 6])
            .with_reals("A", vec![0.0; 12]);
        let points = [0.0, 1.0, -0.5].map(|x| (real("x", x), std_normal(x) + size * x));
        assert_same_density(&imported, &data, &points);
    }
    assert_refused(
        "data { array[4] vector[3] A; } parameters { real x; }
         model { x ~ std_normal(); target += rows(A) * x; }",
        "rows",
    );
}

// ---- P0-7: lower triangles and integer division ----------------------------

#[test]
fn multiply_lower_tri_needs_a_lower_triangle() {
    assert_refused(
        "data { matrix[2, 2] L; } parameters { real x; }
         model { x ~ std_normal(); target += x * sum(multiply_lower_tri_self_transpose(L)); }",
        "multiply_lower_tri_self_transpose",
    );
}

#[test]
fn integer_division_is_always_refused() {
    // Runtime integer division (cannot be represented without a truncating int-div op in `.num`)
    // and integer division by zero must always be refused.
    for quotient in [
        "1 / 0",
        "-3 / 0",
        "1 %/% 0",
        "abs(n) / 2",
        "n / 2",
        "n %/% 2",
        "g[1] / 2",
        "sum(g) / 2",
        "max(g) / 2",
        "min(g) / size(g)",
        "prod(g) / 2",
        "(n > 1 ? 3 : 5) / 2",
        "(n * 3 - 1) / 2",
        "(-n) / 2",
        "(n > 1) / 2",
        "abs(g)[2] / 2",
        "rows(X) / 2",
    ] {
        assert_refused(
            &format!(
                "data {{ int n; array[3] int g; matrix[3, 2] X; }} transformed data {{ int N3 = 3; }}
                 parameters {{ real x; }} model {{ x ~ std_normal(); target += x * ({quotient}); }}"
            ),
            "integer division",
        );
    }
    // Compile-time integer quotients evaluate with exact Stan truncating-toward-zero semantics
    // (never silently emitting real division like `0.5` or floor like `-2`).
    for (quotient, value) in [
        ("1 / 2", 0.0),
        ("3 / 2", 1.0),
        ("-3 / 2", -1.0),
        ("3 / -2", -1.0),
        ("-3 / -2", 1.0),
        ("-1 / 2", 0.0),
        ("1 %/% 2", 0.0),
        ("(-3) %/% 2", -1.0),
        ("3 %/% (-2)", -1.0),
        ("(-3) %/% (-2)", 1.0),
        ("abs(3) / 2", 1.0),
        ("abs(-3) / abs(2)", 1.0),
        ("N3 / 2", 1.0),
        ("(-N3) / 2", -1.0),
        ("3.0 / 2", 1.5),
        ("abs(-3.0) / 2", 1.5),
        ("fabs(-3) / 2", 1.5),
        ("square(3) / 2", 4.5),
    ] {
        let imported = import(&format!(
            "transformed data {{ int N3 = 3; }}
             parameters {{ real x; }} model {{ x ~ std_normal(); target += x * ({quotient}); }}"
        ));
        assert_density_of_x(&imported, &[0.0, 1.0], |x| std_normal(x) + value * x);
    }
}

// ---- P0-8: Cholesky provenance ---------------------------------------------

/// `log N(y | 0, A A')` for `A = diag(s) * L(rho)`.
fn correlated(y: [f64; 2], s: [f64; 2], rho: f64) -> f64 {
    let (first, cross, second) = (s[0] * s[0], rho * s[0] * s[1], s[1] * s[1]);
    let det = first * second - cross * cross;
    let quad = (second * y[0] * y[0] - 2.0 * cross * y[0] * y[1] + first * y[1] * y[1]) / det;
    -(2.0 * PI).ln() - 0.5 * det.ln() - 0.5 * quad
}

#[test]
fn a_scaled_factor_is_cholesky_only_for_positive_scales() {
    let model = |scale: &str, factor: &str| {
        format!(
            "data {{ vector[2] y; vector[2] d; }}
             parameters {{ {scale} s; cholesky_factor_corr[2] L; real x; }}
             model {{ s ~ std_normal(); x ~ std_normal(); L ~ lkj_corr_cholesky(1); matrix[2, 2] A = {factor};
               y ~ multi_normal(rep_vector(0, 2), A * A'); }}"
        )
    };
    let scaled = "diag_pre_multiply(s, L)";
    for (scale, factor) in [
        ("vector[2]", scaled),
        ("vector<lower=0>[2]", "diag_pre_multiply(s - 1, L)"),
        ("vector<lower=0>[2]", "x * diag_pre_multiply(s, L)"),
        ("vector<lower=0>[2]", "diag_pre_multiply(d, L)"),
        ("vector<lower=0>[2]", "diag_pre_multiply(s, L')"),
        ("vector<lower=0>[2]", "diag_post_multiply(L, -s)"),
    ] {
        refused(&model(scale, factor));
    }
    let imported = import(&model("vector<lower=0>[2]", scaled));
    let y = [1.0, -0.4];
    let data = DataEnv::new()
        .with_reals("y", y.to_vec())
        .with_reals("d", vec![1.0, 1.0]);
    let point = |s: [f64; 2], rho: f64| {
        let params = ParamEnv::new()
            .with_reals("s", s.to_vec())
            .with_reals("L", vec![1.0, 0.0, rho, (1.0 - rho * rho).sqrt()])
            .with_real("x", 0.0);
        let stan = std_normal(s[0]) + std_normal(s[1]) + correlated(y, s, rho);
        (params, stan)
    };
    assert_same_density(
        &imported,
        &data,
        &[
            point([1.0, 1.0], 0.0),
            point([0.5, 2.0], 0.6),
            point([3.0, 0.2], -0.8),
        ],
    );
}

#[test]
fn a_covariance_must_be_symmetric_for_every_draw() {
    let model = |covariance: &str| {
        format!(
            "data {{ vector[2] y; }} parameters {{ matrix[2, 3] S; matrix[2, 2] R; real x; }}
             model {{ to_vector(S) ~ std_normal(); x ~ std_normal(); target += -sum(square(R));
               y ~ {covariance}; }}"
        )
    };
    for covariance in [
        "multi_normal(y, R)",
        "multi_normal_prec(y, R)",
        "multi_normal(y, add_diag(R, 1))",
    ] {
        refused(&model(covariance));
    }
}

// ---- P0-9: truncation ------------------------------------------------------

#[test]
fn truncation_needs_an_exact_cdf() {
    for (declaration, distribution) in [
        ("int y;", "poisson(exp(x)) T[2, ]"),
        ("int y;", "binomial(9, inv_logit(x)) T[1, ]"),
        ("real y;", "student_t(4, x, 1) T[1, ]"),
        ("real y;", "gamma(2, exp(x)) T[, 5]"),
        ("real y;", "beta(2, exp(x)) T[0.1, ]"),
        ("real y;", "uniform(x, 5) T[1, ]"),
        ("real y;", "weibull(2, exp(x)) T[x, ]"),
        (
            "vector[2] y;",
            "multi_normal(rep_vector(x, 2), identity_matrix(2)) T[1, ]",
        ),
    ] {
        refused(&format!(
            "data {{ {declaration} }} parameters {{ real x; }}
             model {{ x ~ std_normal(); y ~ {distribution}; }}"
        ));
    }
    // A parameter outcome takes another path.
    assert_refused(
        "parameters { real x; } model { x ~ student_t(4, 1, 1) T[0, ]; }",
        "truncated student_t",
    );
}

#[test]
fn wiener_lccdf_imports_standalone_and_inside_lapse_mixture() {
    let stan = r"
data {
  real<lower=0> t0;
  int<lower=1> N_c;
  array[N_c] real<lower=0> t_max;
}
parameters {
  real<lower=0> alpha;
  real<lower=0, upper=0.2> tau;
  real<lower=0, upper=1> beta;
  real delta;
  real<lower=0, upper=1> eps;
  real<lower=0, upper=1> p_to;
}
model {
  alpha ~ lognormal(0, 0.5);
  tau ~ beta(2, 5);
  beta ~ beta(2, 2);
  delta ~ normal(0, 2);
  eps ~ beta(1, 9);
  p_to ~ beta(2, 6);
  target += wiener_lccdf(t0 | alpha, tau, beta, delta);
  for (i in 1:N_c) {
    target += log_mix(eps, log(p_to), wiener_lccdf(t_max[i] | alpha, tau, beta, delta));
  }
}
";
    let imported = import(stan);
    assert!(
        imported.num_source.contains("wiener_lccdf"),
        "expected wiener_lccdf kernel call in imported .num:\n{}",
        imported.num_source
    );
    numenomics_model::check_model(&imported.model).expect("check_model");
    let data = DataEnv::new()
        .with_real("t0", 0.5)
        .with_dim("N_c", 3)
        .with_reals("t_max", vec![0.35, 0.65, 2.0]);
    let params = ParamEnv::new()
        .with_real("alpha", 1.2)
        .with_real("tau", 0.1)
        .with_real("beta", 0.5)
        .with_real("delta", 1.5)
        .with_real("eps", 0.1)
        .with_real("p_to", 0.25);
    let lp = log_density(&imported, &data, &params);
    assert!(lp.is_finite(), "expected finite log-density, got {lp}");
}

#[test]
fn wiener_lccdf_tau_zero_stan_import_matches_ref_and_compiled() {
    use numenomics_model::Posterior;
    use numenomics_passes::{BoundData, CompileOptions, ReducedPosterior, compile_plan};
    use std::collections::BTreeMap;

    let stan = r"
data {
  int<lower=1> N_c;
  array[N_c] real<lower=0> tm;
}
parameters {
  real<lower=0> alpha;
  real<lower=0, upper=1> beta;
  real delta;
}
model {
  alpha ~ lognormal(0, 0.5);
  beta ~ beta(2, 2);
  delta ~ normal(0, 2);
  for (i in 1:N_c) {
    target += wiener_lccdf(tm[i] | alpha, 0, beta, delta);
  }
}
";
    let imported = import(stan);
    numenomics_model::check_model(&imported.model).expect("check_model");
    let plan = compile_plan(&imported.model, CompileOptions::default()).expect("compile_plan");
    let bound = BoundData::new()
        .with_dim("N_c", 3)
        .with_reals("tm", vec![0.15, 0.55, 1.8]);
    let data = DataEnv::new()
        .with_dim("N_c", 3)
        .with_reals("tm", vec![0.15, 0.55, 1.8]);
    let post = ReducedPosterior::bind(plan, &bound).expect("bind");
    let mut ev = post.evaluator();

    for q in &[vec![0.1, 0.0, 1.5], vec![0.3, -0.8, -2.5]] {
        let mut grad = vec![0.0; q.len()];
        let Outcome::Finite(lp_compiled) = ev.value_grad(q, &mut grad) else {
            panic!("compiled eval returned non-Finite for tau=0 at q={q:?}");
        };
        let (_, jac) = post.forward_transform(q).expect("forward_transform");
        let draw = post.reconstruct(q, 0).expect("reconstruct");
        let param_env = ParamEnv {
            reals: draw.values,
            discrete: BTreeMap::new(),
        };
        let Outcome::Finite(lp_ref) =
            RefInterpreter::new(&imported.model).eval_log_density(&data, &param_env)
        else {
            panic!("ref eval returned non-Finite for tau=0 at q={q:?}");
        };
        let expected = lp_ref + jac;
        assert!(
            (lp_compiled - expected).abs() < 1e-11 * (1.0 + expected.abs()),
            "tau=0 parity mismatch at q={q:?}: compiled={lp_compiled} ref={expected}"
        );
        assert!(grad.iter().all(|g| g.is_finite()));
    }
}

#[test]
fn truncated_densities_divide_by_the_stan_cdf() {
    // (distribution, density, log P(1 < Y < 4))
    type Row = (&'static str, fn(f64, f64) -> f64, fn(f64) -> f64);
    let rows: [Row; 5] = [
        (
            "exponential(exp(x))",
            |y, x| x - x.exp() * y,
            |x| ((-x.exp()).exp() - (-4.0 * x.exp()).exp()).ln(),
        ),
        (
            "weibull(2, exp(x))",
            |y, x| LN_2 - x + (y / x.exp()).ln() - (y / x.exp()).powi(2),
            |x| ((-(-2.0 * x).exp()).exp() - (-16.0 * (-2.0 * x).exp()).exp()).ln(),
        ),
        (
            "frechet(2, exp(x))",
            |y, x| LN_2 - x - 3.0 * (y / x.exp()).ln() - (y / x.exp()).powi(-2),
            |x| ((-(2.0 * x).exp() / 16.0).exp() - (-(2.0 * x).exp()).exp()).ln(),
        ),
        (
            "cauchy(x, 1)",
            |y, x| -(1.0 + (y - x).powi(2)).ln(),
            |x| ((4.0 - x).atan() - (1.0 - x).atan()).ln(),
        ),
        (
            "double_exponential(x, 1)",
            |y, x| -(y - x).abs(),
            |x| {
                let cdf = |y: f64| {
                    if y < x {
                        0.5 * (y - x).exp()
                    } else {
                        1.0 - 0.5 * (x - y).exp()
                    }
                };
                (cdf(4.0) - cdf(1.0)).ln()
            },
        ),
    ];
    for (distribution, density, log_mass) in rows {
        let imported = import(&format!(
            "data {{ real y; }} parameters {{ real x; }}
             model {{ x ~ std_normal(); y ~ {distribution} T[1, 4]; }}"
        ));
        let points = [0.0, 0.5, -0.8, 1.7]
            .map(|x| (real("x", x), std_normal(x) + density(2.5, x) - log_mass(x)));
        assert_same_density(&imported, &DataEnv::new().with_real("y", 2.5), &points);
    }
}

// ---- P0-10: panics ---------------------------------------------------------

#[test]
fn generated_quantities_can_read_loop_locals() {
    let imported = import(
        "data { int N; vector[N] z; } parameters { real x; }
         transformed parameters { vector[N] p; for (n in 1:N) { real m = x * z[n]; p[n] = m > 0 ? log(m) : m; } }
         model { x ~ std_normal(); for (n in 1:N) target += p[n]; }
         generated quantities { real first = p[1]; real twice = 2 * p[2] + x; }",
    );
    let (z, x) = ([2.0, -3.0], 0.5);
    let data = DataEnv::new().with_dim("N", 2).with_reals("z", z.to_vec());
    let p = |x: f64| z.map(|z| if x * z > 0.0 { (x * z).ln() } else { x * z });
    let point = |x: f64| (real("x", x), std_normal(x) + p(x).iter().sum::<f64>());
    assert_same_density(&imported, &data, &[point(x), point(-1.0), point(2.0)]);
    let emits = RefInterpreter::new(&imported.model)
        .eval_emits(&data, &real("x", x))
        .expect("emits evaluate");
    assert!((emits["first"][0] - p(x)[0]).abs() < 1e-12);
    assert!((emits["twice"][0] - (2.0 * p(x)[1] + x)).abs() < 1e-12);
}

#[test]
fn a_transposed_parameter_in_a_sampling_statement_does_not_panic() {
    refused("parameters { cholesky_factor_corr[2] L; } model { L' ~ lkj_corr_cholesky(1); }");
    // Elementwise, orientation does not matter.
    for target in ["Z'", "Z"] {
        let imported = import(&format!(
            "parameters {{ matrix[2, 3] Z; }} model {{ to_vector({target}) ~ normal(0, 2); }}"
        ));
        let point = |z: [f64; 6]| {
            let stan = z.iter().map(|&v| normal(v, 0.0, 2.0)).sum();
            (ParamEnv::new().with_reals("Z", z.to_vec()), stan)
        };
        assert_same_density(
            &imported,
            &DataEnv::new(),
            &[point([0.0; 6]), point([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])],
        );
    }
}

// ---- P1 --------------------------------------------------------------------

#[test]
fn a_prior_that_depends_on_its_own_parameter_is_refused() {
    for (parameters, model) in [
        ("real x;", "x ~ normal(x, 1);"),
        ("real<lower=0> x;", "x ~ normal(0, x);"),
        ("vector[3] x;", "x ~ normal(x, 1);"),
        ("vector[3] x;", "x ~ normal(mean(x), 1);"),
        ("vector[3] x;", "for (i in 1:3) x[i] ~ normal(x[1], 1);"),
        ("vector[3] x;", "for (i in 1:3) x[i] ~ normal(x[i + 1], 1);"),
        (
            "vector[3] x;",
            "for (i in 1:3) x[i] ~ normal(i > 1 ? x[i - 1] : x[i], 1);",
        ),
        (
            "vector<lower=0>[3] x;",
            "for (i in 1:3) target += x[i] * exponential_lpdf(x[i] | 1);",
        ),
    ] {
        assert_refused(
            &format!("parameters {{ {parameters} }} model {{ {model} }}"),
            "cyclic dependency x -> x",
        );
    }
}

#[test]
fn an_autoregression_on_earlier_elements_imports() {
    let imported = import(
        "data { int T; } parameters { vector[T] h; real<lower=0> s; }
         model { s ~ exponential(1); for (t in 1:T) h[t] ~ normal(t == 1 ? 0 : 0.5 * h[t - 1], s); }",
    );
    let point = |h: [f64; 3], s: f64| {
        let stan =
            -s + normal(h[0], 0.0, s) + normal(h[1], 0.5 * h[0], s) + normal(h[2], 0.5 * h[1], s);
        let params = ParamEnv::new()
            .with_reals("h", h.to_vec())
            .with_real("s", s);
        (params, stan)
    };
    assert_same_density(
        &imported,
        &DataEnv::new().with_dim("T", 3),
        &[point([0.0, 0.0, 0.0], 1.0), point([1.0, -2.0, 0.5], 0.7)],
    );
}

#[test]
fn a_lag_needs_a_guard_against_the_first_element() {
    let model = |location: &str| {
        format!(
            "data {{ int T; }} parameters {{ vector[T] h; }}
             model {{ for (t in 1:T) h[t] ~ normal({location}, 1); }}"
        )
    };
    let point = |h: [f64; 3]| {
        let stan = normal(h[0], 9.0, 1.0) + normal(h[1], h[0], 1.0) + normal(h[2], h[1], 1.0);
        (ParamEnv::new().with_reals("h", h.to_vec()), stan)
    };
    for guarded in [
        "t == 1 ? 9 : h[t - 1]",
        "1 == t ? 9 : h[t - 1]",
        "t != 1 ? h[t - 1] : 9",
        "t > 1 ? h[t - 1] : 9",
        "1 < t ? h[t - 1] : 9",
        "t >= 2 ? h[t - 1] : 9",
        "t < 2 ? 9 : h[t - 1]",
        "t <= 1 ? 9 : h[t - 1]",
        "t == 1 ? 9 : t == 2 ? h[t - 1] : 1 * h[t - 1]",
    ] {
        assert_same_density(
            &import(&model(guarded)),
            &DataEnv::new().with_dim("T", 3),
            &[point([0.0, 0.0, 0.0]), point([1.0, -2.0, 0.5])],
        );
    }
    for unguarded in [
        "h[t - 1]",
        "t == 1 ? h[t - 1] : 9",
        "t == 2 ? 9 : h[t - 1]",
        "t == T ? 9 : h[t - 1]",
        "t == 1 ? 9 : h[t - 2]",
        "t > 0 ? h[t - 1] : 9",
    ] {
        assert_refused(&model(unguarded), "lag before the first element");
    }
}

#[test]
fn a_constrained_vector_is_declared_as_a_whole() {
    for declaration in ["simplex[3]", "ordered[3]", "array[2] ordered[3]"] {
        let array = declaration.starts_with("array");
        let (outer, element) = if array {
            ("for (j in 1:2)", "p[j, k]")
        } else {
            ("", "p[k]")
        };
        assert_refused(
            &format!(
                "data {{ vector[3] m; }} parameters {{ {declaration} p; }}
                 model {{ {outer} for (k in 1:3) {element} ~ normal(m[k], 1); }}"
            ),
            "prior on single elements of p",
        );
    }
}

#[test]
fn invalid_shapes_and_names_never_reach_num() {
    for stan in [
        "data { int seq; } parameters { vector[seq] x; } model { x ~ std_normal(); }",
        "transformed data { int plate = 3; } parameters { vector[plate] x; } model { x ~ std_normal(); }",
        "parameters { vector[3] x; } model { x ~ std_normal(); target += sum(x > 0); }",
        "parameters { vector[3] x; } model { x ~ std_normal(); target += sum(x > 0 ? x : x); }",
        "parameters { simplex[3] p; } model { p ~ dirichlet(2); }",
    ] {
        refused(stan);
    }
}

#[test]
fn an_assignment_out_of_scope_is_a_parse_error() {
    for model in [
        "for (n in 1:3) { real z = x; } z = 1;",
        "for (n in 1:3) { real z; } z = 1;",
        "for (n in 1:3) { real z; z = x; } target += z;",
        "for (n in 1:3) { for (m in 1:2) { real z; } z = 1; }",
    ] {
        let stan = format!("parameters {{ real x; }} model {{ x ~ std_normal(); {model} }}");
        let err = import_stan(&stan, "m", None).expect_err("invalid Stan");
        assert!(
            matches!(err, StanImportError::Parse { .. }),
            "{err}\n{stan}"
        );
    }
}

#[test]
fn one_observation_has_zero_variance() {
    let imported = import(
        "data { int N; vector[N] y; } parameters { real x; }
         model { x ~ std_normal(); target += x * (sd(y) + variance(y)); }",
    );
    for (y, spread) in [(vec![4.0], 0.0), (vec![1.0, 3.0], 2.0_f64.sqrt() + 2.0)] {
        let data = DataEnv::new()
            .with_dim("N", y.len())
            .with_reals("y", y.clone());
        let points = [0.0, 1.0, -0.5].map(|x| (real("x", x), std_normal(x) + spread * x));
        assert_same_density(&imported, &data, &points);
    }
}

// ---- Draws that Stan rejects inside functions ------------------------------

#[test]
fn arguments_that_stan_checks_must_be_valid_for_every_draw() {
    for term in [
        "log(normal_cdf(1 | 0, x))",
        "log(exponential_cdf(1 | x))",
        "log(exponential_cdf(x | 1))",
        "log(rayleigh_cdf(1 | x))",
        "log_mix(x, 0, 1)",
        "lgamma(x)",
        "normal_cdf(1 | 0, fmax(x, 0))",
    ] {
        refused(&format!(
            "parameters {{ real x; }} model {{ x ~ std_normal(); target += {term}; }}"
        ));
    }
    refused(
        "data { array[3] real t; vector[3] y; } parameters { real x; }
         model { x ~ std_normal(); y ~ multi_normal(rep_vector(0, 3), add_diag(gp_exp_quad_cov(t, x, 1), 1)); }",
    );
    refused(
        "parameters { real x; real<multiplier=x> z; } model { x ~ std_normal(); z ~ std_normal(); }",
    );
    refused(
        "data { array[2] real t; } parameters { real<lower=0> x; }
         model { x ~ std_normal(); matrix[2, 2] L = cholesky_decompose(gp_exp_quad_cov(t, x, 1)); }",
    );
}

#[test]
fn an_undefined_value_that_is_not_needed_does_not_reject_the_draw() {
    // Stan stores NaN in `z`; only draws that use it are affected.
    for (tp, term) in [
        ("real z = log(x);", "x > 0 ? z : 0"),
        ("real z = 1 / x + sqrt(x);", "x > 0 ? z * 0 : 0"),
    ] {
        let imported = import(&format!(
            "parameters {{ real x; }} transformed parameters {{ {tp} }}
             model {{ x ~ std_normal(); target += {term}; }}"
        ));
        let log_density = log_density(&imported, &DataEnv::new(), &real("x", -1.0));
        assert!((log_density - std_normal(-1.0)).abs() < 1e-12);
    }
}

#[test]
fn a_constraint_on_an_undefined_value_is_refused() {
    // Stan rejects `x < 0`: NaN violates every constraint.
    for declaration in [
        "real<lower=0> s = sqrt(x);",
        "real<lower=0> s; s = sqrt(x);",
        "real<lower=0> s = exp(sqrt(x));",
        "real<lower=0, upper=1> s = inv_logit(log(x));",
        "real<lower=0> s = square(1 / x);",
        "real<lower=0> s = sqrt(x) + 1;",
        "real<lower=0> s = x > 0 ? 1 : exp(log(x));",
        "real<lower=0> s = x > 0 ? exp(log(d)) : 1;",
        "vector<lower=0>[2] s = rep_vector(sqrt(x), 2);",
        "vector<lower=0>[2] s; for (i in 1:2) s[i] = sqrt(x * i);",
        "simplex[2] s = softmax(rep_vector(log(x), 2));",
        "real<lower=-1, upper=1> s = tanh(pow(x, 0.5));",
    ] {
        for term in ["", "target += -square(x);", "target += x > 0 ? 1 : 0;"] {
            assert_refused(
                &format!(
                    "data {{ real d; }} parameters {{ real x; }} transformed parameters {{ {declaration} }}
                     model {{ x ~ std_normal(); {term} }}"
                ),
                "constraint on transformed parameter s",
            );
        }
    }
    // With a positive `x` the same definitions are safe.
    for declaration in [
        "real<lower=0> s = sqrt(x);",
        "real<lower=0> s = exp(log(x));",
        "real<lower=0> s = square(1 / x);",
    ] {
        let imported = import(&format!(
            "parameters {{ real<lower=0> x; }} transformed parameters {{ {declaration} }}
             model {{ x ~ exponential(1); }}"
        ));
        assert_density_of_x(&imported, &[0.5, 1.0, 3.0], |x| -x);
    }
}

#[test]
fn an_unused_definition_that_can_fail_is_refused() {
    let spd = "cholesky_decompose(diag_matrix(rep_vector(x, 2)))";
    for definition in [
        "real z = log(x);".to_owned(),
        "real z = 1 / x;".to_owned(),
        "vector[2] z; for (i in 1:2) z[i] = sqrt(x * i);".to_owned(),
        format!("matrix[2, 2] z = {spd};"),
    ] {
        for (tp, model) in [(definition.as_str(), ""), ("", definition.as_str())] {
            assert_refused(
                &format!(
                    "parameters {{ real x; }} transformed parameters {{ {tp} }}
                     model {{ {model} x ~ std_normal(); }}"
                ),
                "unused variable z",
            );
        }
    }
    // Reading one `z` says nothing about another with the same name.
    for (first, second) in [("z", "0"), ("0", "z")] {
        assert_model_refused(
            &format!(
                "for (i in 1:2) {{ real z = log(x); target += x > 0 ? {first} : 0; }}
                 for (i in 1:2) {{ real z = log(x); target += x > 0 ? {second} : 0; }}"
            ),
            "unused variable z",
        );
    }
}

#[test]
fn a_size_does_not_hide_a_rejection_in_its_argument() {
    // Stan rejects `x <= 0`; `2 * x` alone would not.
    let spd = "cholesky_decompose(diag_matrix(rep_vector(x, 2)))";
    for size in ["rows", "cols", "size", "num_elements"] {
        for argument in [
            spd,
            "rep_vector(sqrt(x), 2)",
            "to_vector(2 * CHOL)",
            "add_diag(CHOL, 1)",
        ] {
            let argument = argument.replace("CHOL", spd);
            if size == "cols" && argument.contains("vector(sqrt") {
                continue;
            }
            assert_model_refused(
                &format!("target += {size}({argument}) * x;"),
                &format!("{size} of a value"),
            );
        }
        for (tp, model) in [("tp", ""), ("", "model")] {
            let named = |block: &str| match block {
                "" => String::new(),
                _ => format!("matrix[2, 2] L = {spd}; matrix[2, 2] M = 2 * L;"),
            };
            for name in ["L", "M"] {
                assert_refused(
                    &format!(
                        "parameters {{ real x; }} transformed parameters {{ {} }}
                         model {{ {} x ~ std_normal(); target += {size}({name}) * x; }}",
                        named(tp),
                        named(model)
                    ),
                    &format!("{size} of a value"),
                );
            }
        }
    }
    let imported = import(
        "parameters { real x; } model { x ~ std_normal(); target += rows(rep_vector(exp(x), 2)) * x; }",
    );
    assert_density_of_x(&imported, &[0.0, 1.0, -2.0], |x| std_normal(x) + 2.0 * x);
}

#[test]
fn a_direct_cholesky_factor_must_be_proven() {
    // `A` is an array of factors, so each statement also reads one of them.
    let model = |statement: &str, factor: &str| {
        format!(
            "data {{ array[4] vector[2] ys; vector[2] y; matrix[2, 2] D; vector[2] d; }}
             parameters {{ real x; vector[2] u; vector<lower=0>[2] s; cholesky_factor_corr[2] L; }}
             model {{ x ~ std_normal(); u ~ std_normal(); s ~ std_normal(); L ~ lkj_corr_cholesky(1);
               {} }}",
            statement.replace("FACTOR", factor)
        )
    };
    let statements = [
        "y ~ multi_normal_cholesky(rep_vector(0, 2), FACTOR);",
        "ys ~ multi_normal_cholesky(rep_vector(0, 2), FACTOR);",
        "target += multi_normal_cholesky_lpdf(y | rep_vector(0, 2), FACTOR);",
        "matrix[2, 2] A = FACTOR; ys ~ multi_normal_cholesky(rep_vector(0, 2), A);",
    ];
    for statement in statements {
        for factor in [
            // Nonzero above the diagonal for `x > 0`.
            "L + rep_matrix(fmax(x, 0), 2, 2)",
            "L + L",
            "x * L",
            "exp(x) * D",
            "diag_pre_multiply(u, L)",
            "diag_pre_multiply(d, L)",
            "diag_matrix(u)",
        ] {
            assert_refused(&model(statement, factor), "factor of multi_normal_cholesky");
        }
        refused(&model(statement, "L'"));
        for factor in [
            "L",
            "exp(x) * L",
            "diag_pre_multiply(s, L)",
            "diag_matrix(s)",
        ] {
            import(&model(statement, factor));
        }
    }
    assert_refused(
        &model(
            "array[4] matrix[2, 2] A; for (n in 1:4) A[n] = FACTOR;
             for (n in 1:4) ys[n] ~ multi_normal_cholesky(rep_vector(0, 2), A[n]);",
            "L + rep_matrix(fmax(x, 0), 2, 2)",
        ),
        "factor of multi_normal_cholesky",
    );
}

#[test]
fn a_failure_in_data_matters_if_a_parameter_picks_the_branch() {
    // For `d < 0`, Stan rejects `x > 0` and nothing else.
    for (td, tp) in [
        ("", "real z = sqrt(d);"),
        ("", "real z; z = 2 * sqrt(d);"),
        ("", "real w = sqrt(d); real z = w + 1;"),
        ("real z = sqrt(d);", ""),
        ("real w = sqrt(d);", "real z = exp(w);"),
        ("real z = 1 / d;", ""),
        ("real z = normal_cdf(0 | 0, 1) * lgamma(d);", ""),
    ] {
        for (definition, construct) in [
            (
                "real<lower=0> s = x > 0 ? exp(z) : 1;",
                "constraint on transformed parameter s",
            ),
            (
                "real<lower=0> s = x > 0 ? 1 : exp(z);",
                "constraint on transformed parameter s",
            ),
            (
                "real<lower=0> s = square(x > 0 ? z : 1);",
                "constraint on transformed parameter s",
            ),
            ("real s = x > 0 ? z : 1;", "unused variable s"),
            (
                "real t = x > 0 ? z : 1; real<lower=0> s = exp(t);",
                "constraint on transformed parameter s",
            ),
            ("real s = fmax(x > 0 ? z : 1, 0);", "fmax"),
            ("real s = x > 0 ? fmax(z, 0) : 1;", "fmax"),
            ("real s = x > 0 && z > 0 ? 1 : 0;", "comparison"),
            (
                "real s = rows(rep_vector(x > 0 ? z : 1, 2));",
                "rows of a value",
            ),
        ] {
            assert_refused(
                &format!(
                    "data {{ real d; }} transformed data {{ {td} }} parameters {{ real x; }}
                     transformed parameters {{ {tp} {definition} }} model {{ x ~ std_normal(); }}"
                ),
                construct,
            );
        }
    }
    // The data can be proven valid, or read outside the conditional.
    for (data, definition) in [
        (
            "real<lower=1> d;",
            "real z = sqrt(d); real<lower=0> s = x > 0 ? z : 1;",
        ),
        (
            "real d;",
            "real z = tanh(d); real<lower=-1> s = x > 0 ? z : 1;",
        ),
    ] {
        let imported = import(&format!(
            "data {{ {data} }} parameters {{ real x; }} transformed parameters {{ {definition} }}
             model {{ x ~ std_normal(); target += -s; }}"
        ));
        let value = if data.contains("lower") {
            2.0
        } else {
            4.0_f64.tanh()
        };
        let points = [1.0, -1.0, 0.5].map(|x| {
            let s = if x > 0.0 { value } else { 1.0 };
            (real("x", x), std_normal(x) - s)
        });
        assert_same_density(&imported, &DataEnv::new().with_real("d", 4.0), &points);
    }
}

#[test]
fn a_check_on_data_inside_a_parameter_branch_is_not_skipped() {
    for term in [
        "normal_cdf(1 | 0, d)",
        "exponential_cdf(1 | d)",
        "exponential_cdf(d | 1)",
        "log_mix(d, 0, 1)",
        "lgamma(d)",
    ] {
        assert_model_refused_with("real d;", &format!("target += x > 0 ? {term} : 0;"));
        // For every draw alike, the check cannot tell draws apart.
        import(&format!(
            "data {{ real d; }} parameters {{ real x; }}
             model {{ x ~ std_normal(); target += x * {term}; }}"
        ));
    }
}

#[track_caller]
fn assert_model_refused_with(data: &str, model: &str) {
    refused(&format!(
        "data {{ {data} }} parameters {{ real x; }} model {{ x ~ std_normal(); {model} }}"
    ));
}

#[test]
fn a_square_root_can_be_zero() {
    // `h` is 0 for every `x <= 0.7`, and Stan rejects a rate of 0.
    for (scale, term) in [
        ("sqrt(h)", "exponential_cdf(1 | r)"),
        ("sqrt(h)", "normal_cdf(1 | 0, r)"),
        ("sqrt(fmax(x, 0))", "exponential_cdf(1 | r)"),
        ("2 * sqrt(h)", "rayleigh_cdf(1 | r)"),
    ] {
        assert_model_refused(
            &format!("real h = x > 0.7 ? x - 0.7 : 0; real r = {scale}; target += {term};"),
            "with a possibly invalid argument",
        );
    }
    let imported = import(
        "parameters { real<lower=0> x; } model { x ~ exponential(1); target += exponential_cdf(1 | sqrt(x)); }",
    );
    assert_density_of_x(&imported, &[0.5, 1.0, 4.0], |x| 1.0 - x - (-x.sqrt()).exp());
}

#[test]
fn a_skipped_operand_can_fail_for_some_draws() {
    // Stan evaluates `g[3]`, which does not exist, only for `x > 0`.
    let model = |tp: &str, model: &str| {
        format!(
            "data {{ array[2] int g; int n; }} parameters {{ real x; }} transformed parameters {{ {tp} }}
             model {{ x ~ std_normal(); {model} }}"
        )
    };
    for (left, op) in [("x > 0", "&&"), ("x > 0", "||"), ("(n > 0 && x > 0)", "&&")] {
        let cond = format!("{left} {op} g[3]");
        assert_refused(
            &model("", &format!("target += rows(rep_vector({cond}, 2)) * x;")),
            "rows of a value",
        );
        assert_refused(
            &model(&format!("real<lower=0> s = {cond} ? 1 : 2;"), ""),
            "constraint on transformed parameter s",
        );
        assert_refused(
            &model(&format!("real s = {cond};"), ""),
            "unused variable s",
        );
    }
    // Evaluated for every draw, or always defined.
    for cond in ["g[2] && x > 0", "x > 0 && n"] {
        import(&model(
            &format!("real<lower=0> s = {cond} ? 1 : 2;"),
            "target += -s;",
        ));
    }
}

#[test]
fn an_index_that_can_be_out_of_bounds_is_not_dropped() {
    let data = "int N; array[2] matrix[2, 2] A; matrix[2, 2] M; vector[2] v; array[2] int g;";
    for index in ["x > 0 ? 1 : 3", "(x > 0) + 1", "x > 0 ? 1 : 2"] {
        for value in [
            format!("rows(A[{index}])"),
            format!("cols(A[{index}])"),
            format!("size(M[{index}])"),
            format!("num_elements(A[{index}])"),
            format!("rows(M[, {index}])"),
            format!("v[{index}]"),
            format!("rep_vector(x, 2)[{index}]"),
            format!("(v + x)[{index}]"),
        ] {
            for model in [
                format!("target += {value} * x;"),
                format!("real s = {value};"),
            ] {
                assert_refused(
                    &format!(
                        "data {{ {data} }} parameters {{ real x; }}
                         model {{ x ~ std_normal(); {model} }}"
                    ),
                    "index that depends on parameters",
                );
            }
        }
        assert_refused(
            &format!(
                "data {{ {data} }} parameters {{ real x; }}
                 transformed parameters {{ real<lower=0> s = exp(v[{index}]); }} model {{ x ~ std_normal(); }}"
            ),
            "index that depends on parameters",
        );
    }
    // A fixed index is evaluated for some draws only.
    for value in [
        "v[N]",
        "v[3]",
        "v[g[1]]",
        "rows(A[3])",
        "rep_vector(1, 2)[3]",
        "rows(A[g[1]])",
    ] {
        for definition in [
            format!("real<lower=0> s = x > 0 ? exp({value}) : 1;"),
            format!("real s = x > 0 ? {value} : 1;"),
        ] {
            refused(&format!(
                "data {{ {data} }} parameters {{ real x; }} transformed parameters {{ {definition} }}
                 model {{ x ~ std_normal(); }}"
            ));
        }
    }
    // Loop variables over the size of the container are in bounds.
    import(&format!(
        "data {{ {data} }} parameters {{ real x; }}
         transformed parameters {{ vector<lower=0>[2] s; for (i in 1:2) s[i] = x > 0 ? exp(v[i]) : 1; }}
         model {{ x ~ std_normal(); target += -s[1]; }}"
    ));
}

#[test]
fn one_factor_of_an_array_does_not_stand_for_the_others() {
    refused(
        "data { vector[2] y; } parameters { real<lower=0> x; }
         model { x ~ exponential(1); array[2] matrix[2, 2] A;
           for (j in 1:2) A[j] = cholesky_decompose(diag_matrix(rep_vector(x - j, 2)));
           y ~ multi_normal_cholesky(rep_vector(0, 2), A[1]); }",
    );
}

#[test]
fn partial_functions_need_arguments_with_finite_results() {
    // (function of `ARG`, arguments that can leave its domain, arguments that cannot)
    type Row = (
        &'static str,
        &'static [&'static str],
        &'static [&'static str],
    );
    let rows: [Row; 13] = [
        (
            "logit(ARG)",
            &["x", "fmin(s, 1)", "fmax(x, 0)", "step", "1 - fmin(s, 1)"],
            &["p", "1 - p", "inv_logit(x)"],
        ),
        (
            "log1m(ARG)",
            &["x", "s", "fmin(x, 1)", "step"],
            &["p", "-s", "fmin(x, 0.5)", "p * p"],
        ),
        (
            "log1p(ARG)",
            &["x", "-s", "fmax(x, -1)"],
            &["s", "-p", "square(x)"],
        ),
        (
            "log1m_exp(ARG)",
            &["x", "s", "fmin(x, 0)"],
            &["-s", "log(p)"],
        ),
        (
            "log_diff_exp(ARG, 0)",
            &["x", "fmax(x, 0)", "-s"],
            &["s", "exp(x)", "1 + p"],
        ),
        ("asin(ARG)", &["x", "s", "fmin(s, 1)"], &["p", "p * p"]),
        (
            "log(ARG)",
            &["x", "fmax(x, 0)", "square(x)", "step", "1 - fmin(s, 1)"],
            &["s", "p", "1 - p", "exp(x)"],
        ),
        (
            "sqrt(ARG)",
            &["x", "s - 1", "-s"],
            &["s", "square(x)", "fmax(x, 0)", "step"],
        ),
        (
            "inv(ARG)",
            &["x", "fmax(x, 0)", "step", "s - p"],
            &["s", "-s", "exp(x)", "1 + square(x)"],
        ),
        (
            "(1 / ARG)",
            &["x", "fmax(x, 0)", "step"],
            &["s", "(-s)", "(p + s)"],
        ),
        ("inv_sqrt(ARG)", &["x", "fmax(x, 0)"], &["s", "1 + step"]),
        ("pow(ARG, x)", &["x", "fmax(x, 0)", "-s"], &["s", "p"]),
        ("pow(ARG, -1)", &["x", "step"], &["s", "1 + step"]),
    ];
    let model = |value: &str| {
        format!(
            "parameters {{ real x; real<lower=0> s; real<lower=0, upper=1> p; }}
             transformed parameters {{ real step = x > 0 ? 1 : 0;
               real<lower=-1, upper=1> t = sin({value}); }}
             model {{ x ~ std_normal(); s ~ exponential(1); p ~ beta(2, 2); }}"
        )
    };
    for (function, partial, total) in rows {
        for argument in partial {
            assert_refused(
                &model(&function.replace("ARG", argument)),
                "constraint on transformed parameter t",
            );
        }
        for argument in total {
            import(&model(&function.replace("ARG", argument)));
        }
    }
    // `acos` and `atanh` have no `.num` form.
    for function in ["acos(p)", "atanh(p)"] {
        assert_refused(&model(function), "function a");
    }
    // A simplex with one entry is exactly 1.
    refused(
        "parameters { simplex[1] q; } transformed parameters { real<lower=-1> t = sin(logit(q[1])); } model { }",
    );
}

#[test]
fn an_operand_that_stan_may_ignore_must_be_defined() {
    // `fmax(NaN, 1)` is 1 and `NaN > 0` is false in Stan.
    for (term, construct) in [
        ("fmax(sqrt(x), 1)", "fmax"),
        ("fmin(1, log(x))", "fmin"),
        ("max(rep_vector(sqrt(x), 2))", "max"),
        ("(sqrt(x) > 1 ? 2 : x)", "comparison"),
        ("(1 >= log(x)) * x", "comparison"),
    ] {
        assert_model_refused(&format!("target += {term};"), construct);
    }
    for affine in ["offset=sqrt(x)", "multiplier=exp(sqrt(x))"] {
        assert_refused(
            &format!(
                "parameters {{ real x; real<{affine}> z; }} model {{ x ~ std_normal(); z ~ std_normal(); }}"
            ),
            "offset or multiplier of z",
        );
    }
}

#[test]
fn a_conditional_loop_does_not_evaluate_the_other_branch() {
    let imported = import(
        "data { int N; vector[N] z; } transformed data { vector[N] l; for (n in 1:N) l[n] = z[n] > 0 ? log(z[n]) : 0; }
         parameters { real x; } model { x ~ std_normal(); for (n in 1:N) target += x * l[n]; }",
    );
    let data = DataEnv::new()
        .with_dim("N", 2)
        .with_reals("z", vec![-1.0, 3.0]);
    let points = [0.0, 1.0, -2.0].map(|x| (real("x", x), std_normal(x) + 3.0_f64.ln() * x));
    assert_same_density(&imported, &data, &points);
}

#[test]
fn a_repeated_term_declares_the_dimension_it_repeats_over() {
    for model in ["target += rep_vector(x, 3);", "for (i in 1:3) target += x;"] {
        let imported = import(&format!(
            "parameters {{ real x; }} model {{ x ~ std_normal(); {model} }}"
        ));
        assert_density_of_x(&imported, &[0.0, 1.0, -2.0], |x| std_normal(x) + 3.0 * x);
    }
}

#[test]
fn an_indicator_assigned_in_a_loop_is_a_vector() {
    for (indicator, on, off) in [("z[n] > 0", 1.0, 0.0), ("z[n] > 0 ? 5 : x", 5.0, f64::NAN)] {
        let imported = import(&format!(
            "data {{ int N; matrix[4, N] X; vector[N] z; }} parameters {{ real x; }}
             transformed parameters {{ vector[N] d; for (n in 1:N) d[n] = {indicator}; }}
             model {{ x ~ std_normal(); target += x * sum(X * d); }}"
        ));
        let data = DataEnv::new()
            .with_dim("N", 2)
            .with_reals("X", vec![1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0])
            .with_reals("z", vec![-1.0, 3.0]);
        let points = [0.0, 1.0, -0.5].map(|x| {
            let first = if off.is_nan() { x } else { off };
            (real("x", x), std_normal(x) + x * 4.0 * (first + 2.0 * on))
        });
        assert_same_density(&imported, &data, &points);
    }
}

// ---- Names -----------------------------------------------------------------

#[test]
fn an_inlined_local_does_not_capture_another_variable() {
    // `mu` is a loop local in one block and a vector in the other.
    let imported = import(
        "data { int N; vector[N] y; vector[N] z; } parameters { real x; }
         transformed parameters { vector[N] p; for (n in 1:N) { real mu = x * z[n]; p[n] = mu > 0 ? log(mu) : mu; } }
         model { x ~ std_normal(); vector[N] mu = x + z; for (n in 1:N) y[n] ~ normal(p[n] + mu[n], 1); }",
    );
    let (y, z) = ([1.0, -0.5], [2.0, -1.0]);
    let data = DataEnv::new()
        .with_dim("N", 2)
        .with_reals("y", y.to_vec())
        .with_reals("z", z.to_vec());
    let point = |x: f64| {
        let mut stan = std_normal(x);
        for n in 0..2 {
            let m = x * z[n];
            let p = if m > 0.0 { m.ln() } else { m };
            stan += normal(y[n], p + x + z[n], 1.0);
        }
        (real("x", x), stan)
    };
    assert_same_density(&imported, &data, &[point(0.5), point(-1.0), point(2.0)]);
}

#[test]
fn nested_loops_with_the_same_index_name_stay_apart() {
    let imported = import(
        "data { int N; vector[N] z; } parameters { real x; }
         transformed parameters { vector[N] q; vector[N] p;
           for (n in 1:N) { real m = x * z[n]; q[n] = m > 0 ? log(m) : m; }
           for (n in 1:N) p[n] = z[n] * q[1] + q[n]; }
         model { x ~ std_normal(); for (n in 1:N) target += p[n]; }",
    );
    let z = [2.0, -3.0];
    let data = DataEnv::new().with_dim("N", 2).with_reals("z", z.to_vec());
    let point = |x: f64| {
        let q = z.map(|z| if x * z > 0.0 { (x * z).ln() } else { x * z });
        let p: f64 = (0..2).map(|n| z[n] * q[0] + q[n]).sum();
        (real("x", x), std_normal(x) + p)
    };
    assert_same_density(&imported, &data, &[point(0.5), point(-1.0), point(2.0)]);
}

#[test]
fn integer_data_stays_one_based_after_promotion_to_real() {
    // `g` is an index, so it is bound 0-based; its value is still 1-based.
    let imported = import(
        "data { int N; array[N] int<lower=1, upper=2> g; vector[N] y; } parameters { vector[2] a; }
         model { a ~ std_normal(); vector[N] r = to_vector(g); row_vector[N] c = to_row_vector(g);
           for (n in 1:N) { real h = g[n]; y[n] ~ normal(a[g[n]] + r[n] * a[1] + h * a[2] + c[n], 1); } }",
    );
    let (y, g) = ([0.5, 2.0], [1_usize, 0]);
    let data = DataEnv::new()
        .with_dim("N", 2)
        .with_reals("y", y.to_vec())
        .with_indices("g", &g);
    let point = |a: [f64; 2]| {
        let mut stan = std_normal(a[0]) + std_normal(a[1]);
        for n in 0..2 {
            let one_based = [2.0, 1.0][n];
            let mu = a[g[n]] + one_based * (a[0] + a[1] + 1.0);
            stan += normal(y[n], mu, 1.0);
        }
        (ParamEnv::new().with_reals("a", a.to_vec()), stan)
    };
    assert_same_density(&imported, &data, &[point([0.0, 0.0]), point([1.0, -0.6])]);
}

// ---- Sweeps ----------------------------------------------------------------

/// `log Γ(z)` by the Stirling series.
fn lgamma(z: f64) -> f64 {
    if z < 12.0 {
        return lgamma(z + 1.0) - z.ln();
    }
    let r = 1.0 / (z * z);
    (z - 0.5) * z.ln() - z
        + 0.5 * (2.0 * PI).ln()
        + (1.0 / 12.0 - r * (1.0 / 360.0 - r * (1.0 / 1260.0 - r / 1680.0))) / z
}

fn lbeta(a: f64, b: f64) -> f64 {
    lgamma(a) + lgamma(b) - lgamma(a + b)
}

/// `Φ(z)` by Simpson's rule.
fn phi(z: f64) -> f64 {
    let n = 4000;
    let h = z / f64::from(n);
    let f = |t: f64| std_normal(t).exp();
    let inner: f64 = (1..n)
        .map(|i| f64::from(2 + 2 * (i % 2)) * f(h * f64::from(i)))
        .sum();
    0.5 + h / 3.0 * (f(0.0) + inner + f(z))
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Every accepted scalar family has Stan's argument order and parameterization.
/// All arguments depend on parameters, so each normalizing constant counts.
#[test]
#[allow(clippy::too_many_lines)] // One row per family.
fn every_scalar_distribution_matches_its_stan_formula() {
    // Real outcome `y = 0.8`, count outcome `k = 3`; `a` and `b` are positive.
    type Row = (&'static str, fn(f64, f64) -> f64);
    const Y: f64 = 0.8;
    fn choose(n: f64, k: f64) -> f64 {
        -(n + 1.0).ln() - lbeta(n - k + 1.0, k + 1.0)
    }
    let rows: [Row; 27] = [
        ("y ~ normal(a, b)", |a, b| normal(Y, a, b)),
        ("y ~ cauchy(a, b)", |a, b| {
            -(PI * b).ln() - ((Y - a) / b).powi(2).ln_1p()
        }),
        ("y ~ student_t(a, b, 2)", |a, b| {
            -lbeta(a / 2.0, 0.5)
                - 0.5 * a.ln()
                - LN_2
                - (0.5 * a + 0.5) * (((Y - b) / 2.0).powi(2) / a).ln_1p()
        }),
        ("y ~ student_t(3, a, b)", |a, b| {
            -b.ln() - 2.0 * (((Y - a) / b).powi(2) / 3.0).ln_1p()
        }),
        ("y ~ double_exponential(a, b)", |a, b| {
            -(2.0 * b).ln() - (Y - a).abs() / b
        }),
        ("y ~ exponential(a + b)", |a, b| (a + b).ln() - (a + b) * Y),
        ("y ~ gamma(a, b)", |a, b| {
            a * b.ln() - lgamma(a) + (a - 1.0) * Y.ln() - b * Y
        }),
        ("y ~ inv_gamma(a, b)", |a, b| {
            a * b.ln() - lgamma(a) - (a + 1.0) * Y.ln() - b / Y
        }),
        ("y ~ beta(a, b)", |a, b| {
            -lbeta(a, b) + (a - 1.0) * Y.ln() + (b - 1.0) * (1.0 - Y).ln()
        }),
        ("y ~ uniform(-a, b + 1)", |a, b| -(a + b + 1.0).ln()),
        ("y ~ lognormal(a, b)", |a, b| normal(Y.ln(), a, b) - Y.ln()),
        ("y ~ weibull(a, b)", |a, b| {
            (a / b).ln() + (a - 1.0) * (Y / b).ln() - (Y / b).powf(a)
        }),
        ("y ~ frechet(a, b)", |a, b| {
            (a / b).ln() - (a + 1.0) * (Y / b).ln() - (Y / b).powf(-a)
        }),
        ("y ~ skew_normal(1, a, b)", |a, b| {
            normal(Y, 1.0, a) + LN_2 + phi(b * (Y - 1.0) / a).ln()
        }),
        ("y ~ von_mises(a, b)", |a, b| {
            // I0 by its power series.
            let mut term = 1.0;
            let mut bessel = 1.0;
            for i in 1..60 {
                term *= (b / 2.0 / f64::from(i)).powi(2);
                bessel += term;
            }
            b * (Y - a).cos() - (2.0 * PI * bessel).ln()
        }),
        ("y ~ scaled_inv_chi_square(a, b)", |a, b| {
            0.5 * a * (0.5 * a).ln() - lgamma(0.5 * a) + a * b.ln()
                - (0.5 * a + 1.0) * Y.ln()
                - 0.5 * a * b * b / Y
        }),
        ("one ~ bernoulli(inv_logit(a - b))", |a, b| {
            sigmoid(a - b).ln()
        }),
        ("one ~ bernoulli_logit(a - b)", |a, b| sigmoid(a - b).ln()),
        ("k ~ binomial(7, inv_logit(a - b))", |a, b| {
            choose(7.0, 3.0) + 3.0 * sigmoid(a - b).ln() + 4.0 * sigmoid(b - a).ln()
        }),
        ("k ~ binomial_logit(7, a - b)", |a, b| {
            choose(7.0, 3.0) + 3.0 * sigmoid(a - b).ln() + 4.0 * sigmoid(b - a).ln()
        }),
        ("k ~ beta_binomial(7, a, b)", |a, b| {
            choose(7.0, 3.0) + lbeta(a + 3.0, b + 4.0) - lbeta(a, b)
        }),
        ("k ~ poisson(a + b)", |a, b| 3.0 * (a + b).ln() - a - b),
        ("k ~ poisson_log(a - b)", |a, b| {
            3.0 * (a - b) - (a - b).exp()
        }),
        ("k ~ neg_binomial_2(a, b)", |a, b| {
            choose(b + 2.0, 3.0) + 3.0 * (a / (a + b)).ln() + b * (b / (a + b)).ln()
        }),
        ("k ~ neg_binomial_2_log(a, b)", |a, b| {
            let m = a.exp();
            choose(b + 2.0, 3.0) + 3.0 * (m / (m + b)).ln() + b * (b / (m + b)).ln()
        }),
        ("k ~ ordered_logistic(a, cut * b)", |a, b| {
            (sigmoid(a - b) - sigmoid(a - 2.0 * b)).ln()
        }),
        ("k ~ ordered_probit(a, cut * b)", |a, b| {
            (phi(a - b) - phi(a - 2.0 * b)).ln()
        }),
    ];
    let data = DataEnv::new()
        .with_real("y", Y)
        .with_ints("one", vec![1])
        .with_ints("k", vec![3])
        .with_reals("cut", vec![0.0, 1.0, 2.0]);
    for (statement, stan) in rows {
        let imported = import_model(
            "real y; int one; int k; vector[3] cut;",
            "real<lower=0> a; real<lower=0> b;",
            &format!("a ~ exponential(1); b ~ exponential(1); {statement};"),
        );
        let points = [(1.0, 1.0), (0.4, 2.3), (3.1, 0.6), (2.2, 4.5)].map(|(a, b)| {
            let params = ParamEnv::new().with_real("a", a).with_real("b", b);
            (params, stan(a, b) - a - b)
        });
        assert_same_density(&imported, &data, &points);
    }
}

#[test]
fn every_function_and_operator_matches_stan() {
    type Row = (&'static str, fn(f64) -> f64);
    let rows: [Row; 48] = [
        ("-x^2", |x| -(x * x)),
        ("(-x)^2", |x| x * x),
        ("2^x^2", |x| 2.0_f64.powf(x * x)),
        ("(2^x)^2", |x| 4.0_f64.powf(x)),
        ("p^-2", |x| (-2.0 * x).exp()),
        ("x^3", |x| x.powi(3)),
        ("1 - x - 2", |x| -1.0 - x),
        ("1 - (x - 2)", |x| 3.0 - x),
        ("6.0 / 2 * x", |x| 3.0 * x),
        ("6 / (2 * p)", |x| 3.0 / x.exp()),
        ("x / 2 / 4", |x| x / 8.0),
        ("-x * x", |x| -x * x),
        ("2 * -x", |x| -2.0 * x),
        ("x - -x", |x| 2.0 * x),
        ("x > 0 ? x : -x", f64::abs),
        ("x > 0 && x < 1 ? 5 : x", |x| {
            if x > 0.0 && x < 1.0 { 5.0 } else { x }
        }),
        ("x < 0 || x > 1 ? 5 : x", |x| {
            if (0.0..=1.0).contains(&x) { x } else { 5.0 }
        }),
        ("!(x > 0) ? 2 : x", |x| if x > 0.0 { x } else { 2.0 }),
        ("x > 0 ? 1 : x > -1 ? 2 : 3", |x| {
            if x > 0.0 {
                1.0
            } else if x > -1.0 {
                2.0
            } else {
                3.0
            }
        }),
        ("(x > 0) * 3", |x| if x > 0.0 { 3.0 } else { 0.0 }),
        ("exp(x)", f64::exp),
        ("log(p)", |x| x),
        ("log1p(p)", |x| x.exp().ln_1p()),
        ("log1m(q)", |x| (1.0 - sigmoid(x)).ln()),
        ("log1m_exp(-p)", |x| (-(-x.exp()).exp()).ln_1p()),
        ("log1p_exp(x)", |x| x.exp().ln_1p()),
        ("log_inv_logit(x)", |x| sigmoid(x).ln()),
        ("log1m_inv_logit(x)", |x| sigmoid(-x).ln()),
        ("inv_logit(x)", sigmoid),
        ("logit(q)", |x| x),
        ("sqrt(p)", |x| (0.5 * x).exp()),
        ("inv(p) + inv_sqrt(p) + inv_square(p)", |x| {
            (-x).exp() + (-0.5 * x).exp() + (-2.0 * x).exp()
        }),
        ("abs(x) + fabs(x)", |x| 2.0 * x.abs()),
        ("expm1(x) + tanh(x)", |x| x.exp_m1() + x.tanh()),
        ("sin(x) + cos(x) + tan(x)", |x| x.sin() + x.cos() + x.tan()),
        ("asin(q) + atan(x)", |x| sigmoid(x).asin() + x.atan()),
        ("lgamma(p)", |x| lgamma(x.exp())),
        ("Phi(x)", phi),
        ("Phi_approx(x)", |x| {
            sigmoid(0.07056 * x.powi(3) + 1.5976 * x)
        }),
        ("inv_cloglog(x)", |x| 1.0 - (-x.exp()).exp()),
        ("pow(p, x) + square(x)", |x| (x * x).exp() + x * x),
        ("fmin(x, 0.5) + 3 * fmax(x, 0.5)", |x| {
            x.min(0.5) + 3.0 * x.max(0.5)
        }),
        ("log_sum_exp(x, 1)", |x| (x.exp() + 1.0_f64.exp()).ln()),
        ("log_diff_exp(p + 1, x)", |x| {
            ((x.exp() + 1.0).exp() - x.exp()).ln()
        }),
        ("log_mix(q, 1, x)", |x| {
            (sigmoid(x) * 1.0_f64.exp() + sigmoid(-x) * x.exp()).ln()
        }),
        ("normal_cdf(x | 1, p) + std_normal_cdf(x)", |x| {
            phi((x - 1.0) / x.exp()) + phi(x)
        }),
        ("exponential_cdf(2 | p) + rayleigh_cdf(2 | p)", |x| {
            2.0 - (-2.0 * x.exp()).exp() - (-2.0 * (-2.0 * x).exp()).exp()
        }),
        ("pi() * x + e()", |x| PI * x + 1.0_f64.exp()),
    ];
    for (term, value) in rows {
        let imported = import(&format!(
            "parameters {{ real x; }} transformed parameters {{ real p = exp(x); real q = inv_logit(x); }}
             model {{ x ~ std_normal(); target += {term}; }}"
        ));
        assert_density_of_x(&imported, &[0.3, -0.4, 1.4, -1.7], |x| {
            std_normal(x) + value(x)
        });
    }
}

#[test]
fn vector_functions_match_stan() {
    type Row = (&'static str, fn([f64; 3]) -> f64);
    let rows: [Row; 8] = [
        ("sum(v) + 2 * mean(v)", |v| {
            v.iter().sum::<f64>() * (1.0 + 2.0 / 3.0)
        }),
        ("prod(v)", |v| v[0] * v[1] * v[2]),
        ("max(v) + 3 * min(v)", |v| {
            v.iter().copied().fold(f64::MIN, f64::max)
                + 3.0 * v.iter().copied().fold(f64::MAX, f64::min)
        }),
        ("log_sum_exp(v)", |v| {
            v.iter().map(|a| a.exp()).sum::<f64>().ln()
        }),
        ("softmax(v)[2] - log_softmax(v)[3]", |v| {
            let total: f64 = v.iter().map(|a| a.exp()).sum();
            v[1].exp() / total - v[2] + total.ln()
        }),
        ("dot_product(v, w) + dot_self(v) + v' * w", |v| {
            let dot = v[0] - 2.0 * v[1] + 0.5 * v[2];
            2.0 * dot + v.iter().map(|a| a * a).sum::<f64>()
        }),
        ("sum(v .* w ./ exp(v) .^ 2)", |v| {
            [1.0, -2.0, 0.5]
                .iter()
                .zip(v)
                .map(|(w, a)| a * w / (2.0 * a).exp())
                .sum()
        }),
        ("v' * diag_matrix(square(w)) * v", |v| {
            v[0] * v[0] + 4.0 * v[1] * v[1] + 0.25 * v[2] * v[2]
        }),
    ];
    for (term, value) in rows {
        let imported = import_model(
            "vector[3] w;",
            "vector[3] v;",
            &format!("v ~ std_normal(); target += {term};"),
        );
        let points = [[0.0, 0.0, 0.0], [1.0, -0.5, 0.3], [-1.2, 0.8, 2.0]].map(|v: [f64; 3]| {
            let stan = v.iter().map(|&a| std_normal(a)).sum::<f64>() + value(v);
            (ParamEnv::new().with_reals("v", v.to_vec()), stan)
        });
        let data = DataEnv::new().with_reals("w", vec![1.0, -2.0, 0.5]);
        assert_same_density(&imported, &data, &points);
    }
}

/// Where Stan rejects a draw, so does the import.
#[test]
fn invalid_draws_stay_invalid() {
    for (model, x) in [
        ("target += normal_lpdf(0 | 0, x);", -1.0),
        ("target += exponential_lpdf(1 | x);", -1.0),
        ("target += bernoulli_lpmf(1 | x);", 1.5),
        ("target += poisson_lpmf(2 | x);", -0.5),
        ("target += weibull_lccdf(2 | x, 1);", -0.5),
        ("target += log(x);", -0.5),
    ] {
        let imported = import(&format!(
            "parameters {{ real x; }} model {{ x ~ std_normal(); {model} }}"
        ));
        let outcome =
            RefInterpreter::new(&imported.model).eval_log_density(&DataEnv::new(), &real("x", x));
        assert!(
            !matches!(outcome, Outcome::Finite(_)),
            "`{model}`: {outcome:?}"
        );
    }
    assert_model_refused("target += normal_cdf(0 | 0, x);", "normal_cdf");
}

fn normal_lpdf(y: f64, mu: f64, sigma: f64) -> f64 {
    -0.5 * (2.0 * std::f64::consts::PI).ln() - sigma.ln() - 0.5 * ((y - mu) / sigma).powi(2)
}

#[test]
fn matrix_constrained_types_work_in_data_and_gq_and_refuse_in_parameters() {
    // `cov_matrix`, `corr_matrix`, and square `cholesky_factor_cov` in `data {}`,
    // plus `corr_matrix` in `generated quantities {}` (as in `hier_2pl.stan`).
    let stan = r"
data {
  int<lower=1> D;
  vector[D] y;
  cov_matrix[D] Sigma;
  cholesky_factor_cov[D] L;
  corr_matrix[D] R;
}
parameters {
  vector[D] mu;
  cholesky_factor_corr[D] L_Omega;
}
model {
  mu ~ std_normal();
  L_Omega ~ lkj_corr_cholesky(2);
  y ~ multi_normal(mu, Sigma);
  y ~ multi_normal_cholesky(mu, L);
}
generated quantities {
  corr_matrix[D] Omega;
  Omega = multiply_lower_tri_self_transpose(L_Omega);
}
";
    let imported = import(stan);
    // `corr_matrix` in `generated quantities` now lowers `multiply_lower_tri_self_transpose`
    // directly to `lower_self_transpose(L_Omega)` (`ArrayMap::LowerSelfTranspose`).
    assert!(
        imported
            .num_source
            .contains("emit Omega = lower_self_transpose(L_Omega)"),
        "expected emitted `Omega = lower_self_transpose(L_Omega)`, got:\n{}",
        imported.num_source
    );
    // Verify exact density at two points against closed-form 2D MVN with L = diag(1, 2), Sigma = diag(1, 4).
    let data = DataEnv::new()
        .with_dim("D", 2)
        .with_reals("y", vec![0.5, -1.0])
        .with_reals("Sigma", vec![1.0, 0.0, 0.0, 4.0])
        .with_reals("L", vec![1.0, 0.0, 0.0, 2.0])
        .with_reals("R", vec![1.0, 0.0, 0.0, 1.0]);
    let l_id = vec![1.0, 0.0, 0.0, 1.0];
    let points = [[0.0, 0.0], [0.4, -0.7], [-1.1, 0.3]].map(|mu| {
        let lp_mu = std_normal(mu[0]) + std_normal(mu[1]);
        // Two identical MVNs with Sigma = L L^T = diag(1, 4):
        let lp_y = 2.0 * (normal_lpdf(0.5, mu[0], 1.0) + normal_lpdf(-1.0, mu[1], 2.0));
        (
            ParamEnv::new()
                .with_reals("mu", mu.to_vec())
                .with_reals("L_Omega", l_id.clone()),
            lp_mu + lp_y,
        )
    });
    assert_same_density(&imported, &data, &points);

    // Parameter declarations of `cov_matrix` and `cholesky_factor_cov` import cleanly as
    // `spd[D]` / `chol_cov[D]`, while `corr_matrix` still refuses in favor of `cholesky_factor_corr`.
    let cov_imported = import("parameters { cov_matrix[2] S; } model { }");
    assert!(
        cov_imported.num_source.contains("S: spd[Dim2] ~ flat()"),
        "{}",
        cov_imported.num_source
    );
    let chol_imported = import("parameters { cholesky_factor_cov[2] L; } model { }");
    assert!(
        chol_imported
            .num_source
            .contains("L: chol_cov[Dim2] ~ flat()"),
        "{}",
        chol_imported.num_source
    );
    let (construct, ..) = refused("parameters { corr_matrix[2] R; } model { }");
    assert!(
        construct.contains("corr_matrix parameter"),
        "`corr_matrix[2] R;` gave `{construct}`"
    );

    // Parameter-dependent `cov_matrix` in `transformed parameters` MUST refuse (unverified SPD constraint).
    let (construct, ..) = refused(
        "data { matrix[2, 2] M; } parameters { real<lower=0> x; }
         transformed parameters { cov_matrix[2] S = x * M; }
         model { x ~ exponential(1); }",
    );
    assert!(
        construct.contains("constraint on transformed parameter"),
        "got `{construct}`"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn scalar_lpdf_expressions_match_stan_and_require_valid_domains() {
    // 1. Exact `low_dim_gauss_mix` pattern (`log_mix` + `normal_lpdf`).
    let stan = r"
data {
  int<lower=1> N;
  vector[N] y;
}
parameters {
  ordered[2] mu;
  array[2] real<lower=0> sigma;
  real<lower=0, upper=1> theta;
}
model {
  sigma ~ normal(0, 2);
  mu ~ normal(0, 2);
  theta ~ beta(5, 5);
  for (n in 1 : N) {
    target += log_mix(theta, normal_lpdf(y[n] | mu[1], sigma[1]),
                      normal_lpdf(y[n] | mu[2], sigma[2]));
  }
}
";
    let imported = import(stan);
    let ys = vec![-1.2, 0.3, 2.1];
    let data = DataEnv::new().with_dim("N", 3).with_reals("y", ys.clone());
    let points = [
        ([-0.8, 1.5], [0.7, 1.3], 0.35),
        ([0.1, 2.2], [1.4, 0.5], 0.72),
    ]
    .map(|(mu, sig, th): ([f64; 2], [f64; 2], f64)| {
        let mut lp = normal_lpdf(sig[0], 0.0, 2.0)
            + normal_lpdf(sig[1], 0.0, 2.0)
            + normal_lpdf(mu[0], 0.0, 2.0)
            + normal_lpdf(mu[1], 0.0, 2.0)
            + 4.0 * th.ln()
            + 4.0 * (1.0 - th).ln();
        for &y in &ys {
            let a = th.ln() + normal_lpdf(y, mu[0], sig[0]);
            let b = (1.0 - th).ln() + normal_lpdf(y, mu[1], sig[1]);
            let m = a.max(b);
            lp += m + ((a - m).exp() + (b - m).exp()).ln();
        }
        (
            ParamEnv::new()
                .with_reals("mu", mu.to_vec())
                .with_reals("sigma", sig.to_vec())
                .with_reals("theta", vec![th]),
            lp,
        )
    });
    assert_same_density(&imported, &data, &points);

    // 2. Mixed-family `log_mix` verifies exact normalizing constants across all 6 scalar `_lpdf` forms.
    let mixed = r"
parameters {
  real<lower=0, upper=1> w;
  real<lower=0> s;
  real<lower=0> y_pos;
}
model {
  w ~ beta(2, 2);
  s ~ exponential(1);
  y_pos ~ exponential(1);
  target += log_mix(w, cauchy_lpdf(0.4 | 0, s), double_exponential_lpdf(0.4 | 0, s));
  target += log_mix(w, exponential_lpdf(y_pos | s), lognormal_lpdf(y_pos | 0, s));
  target += log_mix(w, std_normal_lpdf(y_pos), normal_lpdf(y_pos | 0, s));
}
";
    let imp_mix = import(mixed);
    let log_mix_f = |w: f64, a: f64, b: f64| {
        let la = w.ln() + a;
        let lb = (1.0 - w).ln() + b;
        let m = la.max(lb);
        m + ((la - m).exp() + (lb - m).exp()).ln()
    };
    let pts_mix = [(0.3_f64, 0.8_f64, 1.4_f64), (0.75, 1.9, 0.5)].map(|(w, s, yp)| {
        let mut lp = w.ln() + (1.0 - w).ln() - s - yp;
        let cauchy = -std::f64::consts::PI.ln() - s.ln() - (1.0 + (0.4 / s).powi(2)).ln();
        let laplace = -std::f64::consts::LN_2 - s.ln() - 0.4 / s;
        let expon = s.ln() - s * yp;
        let logn = -0.5 * (2.0 * std::f64::consts::PI).ln()
            - s.ln()
            - yp.ln()
            - 0.5 * (yp.ln() / s).powi(2);
        lp += log_mix_f(w, cauchy, laplace);
        lp += log_mix_f(w, expon, logn);
        lp += log_mix_f(w, std_normal(yp), normal_lpdf(yp, 0.0, s));
        (
            ParamEnv::new()
                .with_reals("w", vec![w])
                .with_reals("s", vec![s])
                .with_reals("y_pos", vec![yp]),
            lp,
        )
    });
    assert_same_density(&imp_mix, &DataEnv::new(), &pts_mix);

    // 3. Domain & normalization soundness refusals:
    // - Unbounded scale inside `normal_lpdf`
    assert_model_refused(
        "target += log_mix(0.5, normal_lpdf(0 | 0, x), 0);",
        "normal_lpdf",
    );
    // - Unnormalized `normal_lupdf` inside expression (drops constants, would distort mixture weights!)
    assert_model_refused(
        "target += log_mix(0.5, normal_lupdf(0 | 0, 1), 0);",
        "inside an expression",
    );
    // - Vector `normal_lpdf` inside expression
    let (c, ..) = refused(
        "data { vector[3] y; } parameters { real a; }
         model { a ~ std_normal(); target += log_mix(0.5, normal_lpdf(y | a, 1), 0); }",
    );
    assert!(c.contains("inside an expression"), "got `{c}`");

    // 4. Fixed/data outcome support boundaries inside `log_mix` (Astra P1):
    // - `lognormal_lpdf(0 | a, 1)` returns `LOG_ZERO` in Stan while `.num` faults on `log(0)` -> refuse!
    let (c, ..) = refused(
        "parameters { real a; }
         model { a ~ std_normal(); target += log_mix(0.5, lognormal_lpdf(0 | a, 1), normal_lpdf(0 | a, 1)); }",
    );
    assert!(c.contains("lognormal_lpdf"), "got `{c}`");
    // - Data `<lower=0>` can equal 0 -> `lognormal_lpdf` must refuse it inside an expression!
    let (c, ..) = refused(
        "data { real<lower=0> y; } parameters { real a; }
         model { a ~ std_normal(); target += log_mix(0.5, lognormal_lpdf(y | a, 1), normal_lpdf(y | a, 1)); }",
    );
    assert!(c.contains("lognormal_lpdf"), "got `{c}`");
    // - Negative fixed outcome in `exponential_lpdf(-1 | a)` returns `LOG_ZERO` in Stan -> refuse!
    let (c, ..) = refused(
        "parameters { real<lower=0> a; }
         model { a ~ exponential(1); target += log_mix(0.5, exponential_lpdf(-1 | a), normal_lpdf(0 | a, 1)); }",
    );
    assert!(c.contains("exponential_lpdf"), "got `{c}`");
    // - Unbounded fixed data in `exponential_lpdf(y | a)` -> refuse!
    let (c, ..) = refused(
        "data { real y; } parameters { real<lower=0> a; }
         model { a ~ exponential(1); target += log_mix(0.5, exponential_lpdf(y | a), normal_lpdf(0 | a, 1)); }",
    );
    assert!(c.contains("exponential_lpdf"), "got `{c}`");

    // - Positive fixed outcomes `1.5` (and `0` for `exponential_lpdf`) MUST import and match Stan exactly!
    let fixed_pos = r"
parameters {
  real a;
  real<lower=0> s;
}
model {
  a ~ std_normal();
  s ~ exponential(1);
  target += log_mix(0.5, lognormal_lpdf(1.5 | a, 1), normal_lpdf(1.5 | a, 1));
  target += log_mix(0.5, exponential_lpdf(1.5 | s), exponential_lpdf(0 | s));
}
";
    let imp_fixed = import(fixed_pos);
    let pts_fixed = [(0.3_f64, 1.2_f64), (-0.7, 0.5)].map(|(a, s)| {
        let ln15 = 1.5_f64.ln();
        let logn15 = -0.5 * (2.0 * std::f64::consts::PI).ln() - ln15 - 0.5 * (ln15 - a).powi(2);
        let lp = std_normal(a) - s
            + log_mix_f(0.5, logn15, normal_lpdf(1.5, a, 1.0))
            + log_mix_f(0.5, s.ln() - 1.5 * s, s.ln());
        (
            ParamEnv::new()
                .with_reals("a", vec![a])
                .with_reals("s", vec![s]),
            lp,
        )
    });
    assert_same_density(&imp_fixed, &DataEnv::new(), &pts_fixed);
}

#[test]
#[allow(clippy::too_many_lines)]
fn first_order_recurrence_lowers_to_scan_all_and_matches_stan() {
    // 1. ARMA(1, 1) with helper `nu` + recursive `err` + additive data-residual likelihood `err ~ normal(0, sigma)`.
    let arma = r"
data {
  int<lower=1> T;
  array[T] real y;
}
parameters {
  real mu;
  real phi;
  real theta;
  real<lower=0> sigma;
}
model {
  vector[T] nu;
  vector[T] err;
  mu ~ normal(0, 10);
  phi ~ normal(0, 2);
  theta ~ normal(0, 2);
  sigma ~ cauchy(0, 2.5);
  nu[1] = mu + phi * mu;
  err[1] = y[1] - nu[1];
  for (t in 2 : T) {
    nu[t] = mu + phi * y[t - 1] + theta * err[t - 1];
    err[t] = y[t] - nu[t];
  }
  err ~ normal(0, sigma);
}
";
    let imp_arma = import(arma);
    assert!(imp_arma.num_source.contains("scan_all"));
    for ys in [vec![1.2], vec![1.2, -0.4, 0.8, 1.5, -0.9]] {
        let data = DataEnv::new()
            .with_dim("T", ys.len())
            .with_reals("y", ys.clone());
        let points = [
            (0.3_f64, 0.5_f64, -0.2_f64, 1.1_f64),
            (-0.7, -0.3, 0.4, 0.6),
        ]
        .map(|(mu, phi, th, sig)| {
            let mut lp =
                normal_lpdf(mu, 0.0, 10.0) + normal_lpdf(phi, 0.0, 2.0) + normal_lpdf(th, 0.0, 2.0)
                    - (1.0 + (sig / 2.5).powi(2)).ln();
            let mut prev_err = ys[0] - (mu + phi * mu);
            lp += normal_lpdf(prev_err, 0.0, sig);
            for t in 1..ys.len() {
                let nu_t = mu + phi * ys[t - 1] + th * prev_err;
                let err_t = ys[t] - nu_t;
                lp += normal_lpdf(err_t, 0.0, sig);
                prev_err = err_t;
            }
            (
                ParamEnv::new()
                    .with_reals("mu", vec![mu])
                    .with_reals("phi", vec![phi])
                    .with_reals("theta", vec![th])
                    .with_reals("sigma", vec![sig]),
                lp,
            )
        });
        assert_same_density(&imp_arma, &data, &points);
    }

    // 2. GARCH(1, 1) with proper priors: `sqrt(alpha0 + alpha1*(y[t-1]-mu)^2 + beta1*sigma[t-1]^2)`.
    let garch = r"
data {
  int<lower=1> T;
  array[T] real y;
  real<lower=0> sigma1;
}
parameters {
  real mu;
  real<lower=0> alpha0;
  real<lower=0, upper=1> alpha1;
  real<lower=0, upper=(1 - alpha1)> beta1;
}
model {
  mu ~ normal(0, 5);
  alpha0 ~ exponential(1);
  alpha1 ~ beta(2, 2);
  beta1 ~ uniform(0, 1 - alpha1);
  array[T] real sigma;
  sigma[1] = sigma1;
  for (t in 2 : T) {
    sigma[t] = sqrt(alpha0 + alpha1 * square(y[t - 1] - mu) + beta1 * square(sigma[t - 1]));
  }
  y ~ normal(mu, sigma);
}
";
    let imp_garch = import(garch);
    assert!(imp_garch.num_source.contains("scan_all"));
    let ys = vec![0.5, -1.3, 0.9, 2.1, -0.4];
    let sigma1 = 0.8_f64;
    let data = DataEnv::new()
        .with_dim("T", ys.len())
        .with_reals("y", ys.clone())
        .with_reals("sigma1", vec![sigma1]);
    let points =
        [(0.2_f64, 0.4_f64, 0.3_f64, 0.5_f64), (-0.5, 1.1, 0.2, 0.4)].map(|(mu, a0, a1, b1)| {
            let mut lp =
                normal_lpdf(mu, 0.0, 5.0) - a0 + a1.ln() + (1.0 - a1).ln() - (1.0 - a1).ln();
            let mut prev_s = sigma1;
            lp += normal_lpdf(ys[0], mu, prev_s);
            for t in 1..ys.len() {
                let s_t = (a0 + a1 * (ys[t - 1] - mu).powi(2) + b1 * prev_s.powi(2)).sqrt();
                lp += normal_lpdf(ys[t], mu, s_t);
                prev_s = s_t;
            }
            (
                ParamEnv::new()
                    .with_reals("mu", vec![mu])
                    .with_reals("alpha0", vec![a0])
                    .with_reals("alpha1", vec![a1])
                    .with_reals("beta1", vec![b1]),
                lp,
            )
        });
    assert_same_density(&imp_garch, &data, &points);

    // 3. Recurrence soundness refusals:
    // - Unbounded `alpha0` can make `sqrt` negative -> must refuse!
    let (c, ..) = refused(
        "data { int<lower=1> T; array[T] real y; real<lower=0> sigma1; }
         parameters { real alpha0; }
         model {
           alpha0 ~ std_normal();
           array[T] real s;
           s[1] = sigma1;
           for (t in 2:T) s[t] = sqrt(alpha0 + square(s[t - 1]));
           y ~ normal(0, s);
         }",
    );
    assert!(c.contains("may be undefined"), "got `{c}`");

    // - Lag-2 recurrence `x[t - 2]` -> must refuse!
    refused(
        "data { int<lower=1> T; array[T] real y; }
         parameters { real phi; }
         model {
           phi ~ std_normal();
           vector[T] x;
           x[1] = 0;
           for (t in 2:T) x[t] = phi * x[t - 2];
           y ~ normal(x, 1);
         }",
    );
}

#[test]
fn target_lpdf_on_transformed_expr_matches_stan() {
    let stan = r"
parameters {
  real x;
  real<lower=0> s;
}
model {
  x ~ std_normal();
  s ~ exponential(1);
  target += normal_lpdf(2 * x + 1 | 0, s);
}
";
    let imported = import(stan);
    let points = [(0.3, 1.2), (-0.8, 0.7)].map(|(x, s)| {
        let lp = std_normal(x) - s + normal_lpdf(2.0 * x + 1.0, 0.0, s);
        (
            ParamEnv::new()
                .with_reals("x", vec![x])
                .with_reals("s", vec![s]),
            lp,
        )
    });
    assert_same_density(&imported, &DataEnv::new(), &points);
}

#[test]
fn two_arg_log_sum_exp_emits_log_add_exp_and_matches_stan() {
    let stan = r"
parameters {
  real a;
  real b;
}
model {
  a ~ std_normal();
  b ~ std_normal();
  target += log_sum_exp(a, b);
}
";
    let imported = import(stan);
    assert!(
        imported.num_source.contains("log_add_exp("),
        "expected 2-arg Stan log_sum_exp(a, b) to emit log_add_exp(a, b), got:\n{}",
        imported.num_source
    );
    let points = [(0.3_f64, -1.2_f64), (1000.0, 1000.0), (-1000.0, -1000.0)].map(|(a, b)| {
        let m = a.max(b);
        let lae = m + (-(a - b).abs()).exp().ln_1p();
        let lp = std_normal(a) + std_normal(b) + lae;
        (
            ParamEnv::new()
                .with_reals("a", vec![a])
                .with_reals("b", vec![b]),
            lp,
        )
    });
    assert_same_density(&imported, &DataEnv::new(), &points);
}

//! End-to-end Stan `import_stan` -> compile -> `CompiledDensity` vs `RefInterpreter` (`< 1e-10`)
//! and 4th-order central FD AD gradient parity round-trip tests covering all newly mapped T1.6
//! distributions and T1.7 linalg/array builtins.

#![allow(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::many_single_char_names
)]

use numenomics_model::{Outcome, Posterior, check_model};
use numenomics_passes::{BoundData, CompileOptions, ReducedPosterior, compile_plan};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_stan_import::import_stan;
use numenomics_syntax::{ModuleRegistry, compile_source};
use std::collections::BTreeMap;

fn fd_grad(post: &ReducedPosterior, q: &[f64]) -> Vec<f64> {
    let mut ev = post.evaluator();
    let mut dummy = vec![0.0; q.len()];
    let mut out = vec![0.0; q.len()];
    let mut qp = q.to_vec();
    for i in 0..q.len() {
        let h = 1e-4 * q[i].abs().max(1.0);
        qp[i] = q[i] + h;
        let Outcome::Finite(p1) = ev.value_grad(&qp, &mut dummy) else {
            panic!("fd +h failed at coord {i}");
        };
        qp[i] = q[i] - h;
        let Outcome::Finite(m1) = ev.value_grad(&qp, &mut dummy) else {
            panic!("fd -h failed at coord {i}");
        };
        qp[i] = q[i] + 2.0 * h;
        let Outcome::Finite(p2) = ev.value_grad(&qp, &mut dummy) else {
            panic!("fd +2h failed at coord {i}");
        };
        qp[i] = q[i] - 2.0 * h;
        let Outcome::Finite(m2) = ev.value_grad(&qp, &mut dummy) else {
            panic!("fd -2h failed at coord {i}");
        };
        qp[i] = q[i];
        out[i] = (8.0 * (p1 - m1) - (p2 - m2)) / (12.0 * h);
    }
    out
}

fn assert_stan_audit_parity(stan: &str, name: &str, data: &BoundData, data_env: &DataEnv) {
    let imported = import_stan(stan, name, None).unwrap_or_else(|e| {
        panic!("import_stan `{name}` failed: {e}\nStan:\n{stan}");
    });
    let reg = ModuleRegistry::new();
    let model = compile_source(&imported.num_source, &reg, Some(name)).unwrap_or_else(|e| {
        panic!(
            "compile_source `{name}` failed: {e}\n.num:\n{}",
            imported.num_source
        );
    });
    check_model(&model).unwrap_or_else(|e| {
        panic!(
            "check_model `{name}` failed: {e:?}\n.num:\n{}",
            imported.num_source
        );
    });
    let plan = compile_plan(&model, CompileOptions::default())
        .unwrap_or_else(|e| panic!("compile_plan `{name}` failed: {e}"));
    let post =
        ReducedPosterior::bind(plan, data).unwrap_or_else(|e| panic!("bind `{name}` failed: {e}"));
    assert!(
        post.direct_compiled_density().is_some(),
        "`{name}` must lower directly to CompiledDensity:\n{}",
        imported.num_source
    );
    let dim = post.layout().total_dim;
    let mut ev = post.evaluator();
    let interp = RefInterpreter::new(&model);
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    for pt_idx in 0..5 {
        let mut q = Vec::with_capacity(dim);
        for _ in 0..dim {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((state >> 11) as f64) / ((1u64 << 53) as f64);
            q.push((u - 0.5) * 1.2);
        }
        let mut grad = vec![0.0; dim];
        let Outcome::Finite(c_lp) = ev.value_grad(&q, &mut grad) else {
            panic!("`{name}` compiled eval non-finite at pt[{pt_idx}] q={q:?}");
        };
        let (_, jac) = post.forward_transform(&q).expect("forward_transform");
        let draw = post.reconstruct(&q, 0).expect("reconstruct");
        let param_env = ParamEnv {
            reals: draw.values,
            discrete: BTreeMap::new(),
        };
        let Outcome::Finite(r_base) = interp.eval_log_density(data_env, &param_env) else {
            panic!("`{name}` ref eval non-finite at pt[{pt_idx}] q={q:?}");
        };
        let r_lp = r_base + jac;
        let lp_err = (c_lp - r_lp).abs();
        assert!(
            lp_err < 1e-10 * (1.0 + r_lp.abs()),
            "`{name}` pt[{pt_idx}] lp mismatch: comp={c_lp}, ref={r_lp}, err={lp_err}\n.num:\n{}",
            imported.num_source
        );
        if pt_idx < 2 {
            let fd = fd_grad(&post, &q);
            for (j, (&ag, &fg)) in grad.iter().zip(&fd).enumerate() {
                let tol = 1e-6 * (1.0 + fg.abs());
                assert!(
                    (ag - fg).abs() <= tol,
                    "`{name}` pt[{pt_idx}] grad[{j}] mismatch: ad={ag}, fd={fg}\n.num:\n{}",
                    imported.num_source
                );
            }
        }
    }
}

#[test]
fn stan_roundtrip_t1_6_new_and_reparameterized_distributions() {
    let stan = r"
data {
  int<lower=1> N;
  int<lower=1> D;
  vector<lower=0, upper=1>[N] y_unit;
  vector[N] y_real;
  vector<lower=2.0>[N] y_par;
  vector<lower=0>[N] y_pos;
  array[N] int<lower=0> y_cnt;
  vector[D] y_mv;
  cholesky_factor_cov[D] L_data;
}
parameters {
  real<lower=0, upper=1> mu_bp;
  real<lower=0> kappa_bp;
  real mu_log;
  real<lower=0> s_log;
  real mu_gum;
  real<lower=0> b_gum;
  real<lower=0> alpha_par;
  real<lower=0> nu_chi;
  real<lower=0> nu_ichi;
  real<lower=0> sigma_ray;
  real mu_emn;
  real<lower=0> sigma_emn;
  real<lower=0> lambda_emn;
  real<lower=0> alpha_nb;
  real<lower=0> beta_nb;
  real<lower=0> nu_mvt;
  vector[D] mu_mvt;
}
model {
  mu_bp ~ beta_proportion(0.5, 4.0);
  kappa_bp ~ gamma(2.0, 0.5);
  mu_log ~ logistic(0.0, 2.0);
  s_log ~ exponential(1.0);
  mu_gum ~ gumbel(0.0, 2.0);
  b_gum ~ exponential(1.0);
  alpha_par ~ gamma(2.0, 1.0);
  nu_chi ~ gamma(4.0, 1.0);
  nu_ichi ~ gamma(4.0, 1.0);
  sigma_ray ~ exponential(1.0);
  mu_emn ~ normal(0.0, 2.0);
  sigma_emn ~ exponential(1.0);
  lambda_emn ~ exponential(1.0);
  alpha_nb ~ gamma(2.0, 1.0);
  beta_nb ~ gamma(2.0, 1.0);
  nu_mvt ~ gamma(4.0, 1.0);
  mu_mvt ~ normal(0.0, 2.0);

  y_unit ~ beta_proportion(mu_bp, kappa_bp);
  y_real ~ logistic(mu_log, s_log);
  y_real ~ gumbel(mu_gum, b_gum);
  y_par ~ pareto(2.0, alpha_par);
  y_pos ~ chi_square(nu_chi);
  y_pos ~ inv_chi_square(nu_ichi);
  y_pos ~ rayleigh(sigma_ray);
  y_real ~ exp_mod_normal(mu_emn, sigma_emn, lambda_emn);
  y_cnt ~ neg_binomial(alpha_nb, beta_nb);
  y_mv ~ multi_student_t(nu_mvt, mu_mvt, multiply_lower_tri_self_transpose(L_data));
  y_mv ~ multi_student_t_cholesky(nu_mvt, mu_mvt, L_data);

  // Truncation & censoring via CDFs
  target += logistic_lcdf(0.5 | mu_log, s_log);
  target += gumbel_lccdf(-0.3 | mu_gum, b_gum);
  target += pareto_lccdf(3.5 | 2.0, alpha_par);
}
generated quantities {
  real r_bp = beta_proportion_rng(mu_bp, kappa_bp);
  real r_log = logistic_rng(mu_log, s_log);
  real r_gum = gumbel_rng(mu_gum, b_gum);
  real r_chi = chi_square_rng(nu_chi);
  real r_ichi = inv_chi_square_rng(nu_ichi);
  real r_ray = rayleigh_rng(sigma_ray);
  int r_nb = neg_binomial_rng(alpha_nb, beta_nb);
  vector[D] r_mvt = multi_student_t_cholesky_rng(nu_mvt, mu_mvt, L_data);
}
";
    let bound = BoundData::new()
        .with_dim("N", 3)
        .with_dim("D", 2)
        .with_reals("y_unit", vec![0.2, 0.5, 0.8])
        .with_reals("y_real", vec![-0.4, 0.7, 1.3])
        .with_reals("y_par", vec![2.0, 2.5, 4.1])
        .with_reals("y_pos", vec![0.6, 1.4, 2.8])
        .with_ints("y_cnt", vec![0, 2, 5])
        .with_reals("y_mv", vec![0.3, -0.8])
        .with_reals("L_data", vec![1.2, 0.0, 0.3, 0.9]);
    let data_env = DataEnv::new()
        .with_dim("N", 3)
        .with_dim("D", 2)
        .with_reals("y_unit", vec![0.2, 0.5, 0.8])
        .with_reals("y_real", vec![-0.4, 0.7, 1.3])
        .with_reals("y_par", vec![2.0, 2.5, 4.1])
        .with_reals("y_pos", vec![0.6, 1.4, 2.8])
        .with_ints("y_cnt", vec![0, 2, 5])
        .with_reals("y_mv", vec![0.3, -0.8])
        .with_reals("L_data", vec![1.2, 0.0, 0.3, 0.9]);
    assert_stan_audit_parity(stan, "stan_t1_6_dists", &bound, &data_env);
}

#[test]
fn stan_roundtrip_t1_6_expression_lpdf_lpmf_mixtures() {
    let stan = r"
data {
  real<lower=0.01, upper=0.99> u;
  real y;
  real<lower=0.01> y_pos;
  int<lower=0> k;
}
parameters {
  real<lower=0, upper=1> w;
  real<lower=0, upper=1> mu_bp;
  real<lower=0> kappa_bp;
  real loc;
  real<lower=0> scale;
  real<lower=0> nu;
  real<lower=0> alpha;
  real<lower=0> beta;
}
model {
  w ~ beta(2, 2);
  mu_bp ~ beta(2, 2);
  kappa_bp ~ gamma(2, 0.5);
  loc ~ normal(0, 2);
  scale ~ exponential(1);
  nu ~ gamma(4, 1);
  alpha ~ gamma(2, 1);
  beta ~ gamma(2, 1);

  target += log_mix(w,
    beta_proportion_lpdf(u | mu_bp, kappa_bp),
    beta_lpdf(u | 2.0, 2.0));
  target += log_mix(w,
    logistic_lpdf(y | loc, scale),
    gumbel_lpdf(y | loc, scale));
  target += log_mix(w,
    chi_square_lpdf(y_pos | nu),
    inv_chi_square_lpdf(y_pos | nu));
  target += log_mix(w,
    rayleigh_lpdf(y_pos | scale),
    exp_mod_normal_lpdf(y_pos | loc, scale, alpha));
  target += log_mix(w,
    skew_normal_lpdf(y | loc, scale, 1.5),
    von_mises_lpdf(y | loc, scale));
  target += log_mix(w,
    neg_binomial_lpmf(k | alpha, beta),
    poisson_lpmf(k | alpha));
}
";
    let bound = BoundData::new()
        .with_reals("u", vec![0.42])
        .with_reals("y", vec![0.65])
        .with_reals("y_pos", vec![1.8])
        .with_ints("k", vec![3]);
    let data_env = DataEnv::new()
        .with_real("u", 0.42)
        .with_real("y", 0.65)
        .with_real("y_pos", 1.8)
        .with_ints("k", vec![3]);
    assert_stan_audit_parity(stan, "stan_t1_6_mixtures", &bound, &data_env);
}

#[test]
fn stan_roundtrip_t1_7_linalg_and_array_builtins() {
    let stan = r"
data {
  int<lower=1> D;
  int<lower=1> C;
  matrix[D, C] X;
  vector[D] b;
  matrix[D, C] B;
  array[D] real t_grid;
}
parameters {
  real<lower=0> alpha;
  real<lower=0> rho;
  vector<lower=0>[D] s;
  cholesky_factor_corr[D] L_corr;
  vector[D] z;
}
transformed parameters {
  matrix[D, D] K = add_diag(gp_exp_quad_cov(t_grid, alpha, rho), 0.2);
  matrix[D, D] L_k = cholesky_decompose(K);
  vector[D] f = L_k * z;
  matrix[D, D] L_s = diag_pre_multiply(s, L_corr);
  matrix[D, D] A = multiply_lower_tri_self_transpose(L_s);
  vector[D] u_v = mdivide_left_tri_low(L_k, b);
  matrix[D, C] u_m = mdivide_left_tri_low(L_k, B);
  real ld = log_determinant_spd(K);
  real qv = quad_form_sym(A, b);
  matrix[C, C] qm = quad_form(A, B);
  matrix[D, D] tcp = tcrossprod(X);
  matrix[C, C] cp = crossprod(X);
  matrix[D, C] dp = diag_post_multiply(X, rep_vector(1.5, C));
  real tr_a = trace(A);
  vector[D] dg_a = diagonal(A);
  vector[D] cs_z = cumulative_sum(z);
  real var_z = variance(z);
  real sd_z = sd(z);
  vector[D] w = eigenvalues_sym(A);
  matrix[D, D] V = eigenvectors_sym(A);
  real spec = dot_self(V * b);
  real hy = hypot(alpha, rho);
}
model {
  alpha ~ exponential(1.0);
  rho ~ exponential(1.0);
  s ~ exponential(1.0);
  L_corr ~ lkj_corr_cholesky(2.0);
  z ~ std_normal();

  target += -0.05 * dot_self(f)
            - 0.05 * dot_self(u_v)
            - 0.02 * sum(square(u_m))
            - 0.1 * ld
            - 0.05 * qv
            - 0.02 * trace(qm)
            - 0.01 * trace(tcp)
            - 0.01 * trace(cp)
            - 0.01 * sum(dp)
            - 0.05 * tr_a
            - 0.05 * sum(dg_a)
            - 0.05 * dot_self(cs_z)
            - 0.05 * var_z
            - 0.05 * sd_z
            - 0.05 * sum(w)
            - 0.05 * spec
            - 0.05 * hy;
}
";
    let x_mat = vec![1.0, -0.5, 0.3, 1.2, -0.8, 0.7];
    let b_vec = vec![0.4, -0.9, 1.1];
    let b_mat = vec![0.2, 0.7, -0.5, 0.8, 1.0, -0.3];
    let t_grid = vec![0.0, 1.0, 2.3];
    let bound = BoundData::new()
        .with_dim("D", 3)
        .with_dim("C", 2)
        .with_reals("X", x_mat.clone())
        .with_reals("b", b_vec.clone())
        .with_reals("B", b_mat.clone())
        .with_reals("t_grid", t_grid.clone());
    let data_env = DataEnv::new()
        .with_dim("D", 3)
        .with_dim("C", 2)
        .with_reals("X", x_mat)
        .with_reals("b", b_vec)
        .with_reals("B", b_mat)
        .with_reals("t_grid", t_grid);
    assert_stan_audit_parity(stan, "stan_t1_7_linalg", &bound, &data_env);
}

#[test]
fn stan_astra_r1_regressions_neg_binomial_int_div_mdivide_neg_diag_and_exp_mod_normal_tail() {
    let reg = ModuleRegistry::new();

    // [P1 #2] Stan `neg_binomial(3, 2)` (integer literals AND integer data variables) must
    // promote to real division (mu = 1.5, NOT truncated integer 1) in `~`, `_lpmf`, and `_rng`!
    let stan_nb = r"
data {
  int<lower=0> y;
  int<lower=1> a;
  int<lower=1> b;
}
parameters {
  real x;
}
model {
  x ~ std_normal();
  y ~ neg_binomial(3, 2);
  y ~ neg_binomial(a, b);
  target += neg_binomial_lpmf(y | 3, 2);
  target += neg_binomial_lpmf(y | a, b);
}
generated quantities {
  int z_lit = neg_binomial_rng(3, 2);
  int z_var = neg_binomial_rng(a, b);
}
";
    let imported = import_stan(stan_nb, "nb_int_div", Some("test.nb_int_div")).expect("import");
    assert!(
        !imported.num_source.contains("neg_binomial_2(1, 3)")
            && !imported.num_source.contains("neg_binomial_2_rng(1, 3)"),
        "integer division regression in imported .num:\n{}",
        imported.num_source
    );
    let bound_nb = BoundData::new()
        .with_ints("y", vec![2])
        .with_ints("a", vec![3])
        .with_ints("b", vec![2]);
    let data_nb = DataEnv::new()
        .with_ints("y", vec![2])
        .with_ints("a", vec![3])
        .with_ints("b", vec![2]);
    assert_stan_audit_parity(stan_nb, "nb_int_div", &bound_nb, &data_nb);

    // Check exact log-density matches 4 * NB2(y=2 | mu=1.5, phi=3.0) + std_normal(0.0).
    let model_nb = compile_source(&imported.num_source, &reg, Some("nb_int_div")).expect("compile");
    let plan_nb = compile_plan(&model_nb, CompileOptions::default()).expect("plan");
    let post_nb = ReducedPosterior::bind(plan_nb, &bound_nb).expect("bind");
    let mut ev_nb = post_nb.evaluator();
    let mut g_nb = [0.0];
    let Outcome::Finite(lp_nb) = ev_nb.value_grad(&[0.0], &mut g_nb) else {
        panic!("nb_int_div must be finite");
    };
    let site = numenomics_model::SourceSpan::SYNTHETIC;
    let Outcome::Finite(nb_single) = numenomics_ref::math::scalar_dist_logp(
        numenomics_model::DistFamily::NegBinomial2,
        2.0,
        &[1.5, 3.0],
        site,
    ) else {
        panic!("nb2 ref");
    };
    let expected_lp = -0.5 * (2.0 * std::f64::consts::PI).ln() + 4.0 * nb_single;
    assert!(
        (lp_nb - expected_lp).abs() < 1e-12,
        "neg_binomial(3, 2) lp={lp_nb} vs expected NB2(1.5, 3)={expected_lp}"
    );

    // [P2 #6] Stan `mdivide_left_tri_low([[-2]], [4]) == [-2]` with negative diagonal.
    let stan_mdiv = r"
data {
  int<lower=1> D;
  matrix[D, D] L;
  vector[D] b;
}
parameters {
  real x;
}
model {
  x ~ std_normal();
  vector[D] u = mdivide_left_tri_low(L, b);
  target += x * u[1];
}
";
    let bound_mdiv = BoundData::new()
        .with_dim("D", 1)
        .with_reals("L", vec![-2.0])
        .with_reals("b", vec![4.0]);
    let data_mdiv = DataEnv::new()
        .with_dim("D", 1)
        .with_reals("L", vec![-2.0])
        .with_reals("b", vec![4.0]);
    assert_stan_audit_parity(stan_mdiv, "mdiv_neg", &bound_mdiv, &data_mdiv);

    // [P2 #7] Expression-level `exp_mod_normal_lpdf(50 | 0, 1, 1)` right-tail stability:
    // must evaluate to finite -49.5 (no erfcx(-34.65) overflow to +inf/NaN).
    let stan_emn = r"
data {
  real x_obs;
}
parameters {
  real mu;
  real<lower=0> sigma;
  real<lower=0> lambda;
}
model {
  mu ~ std_normal();
  sigma ~ exponential(1.0);
  lambda ~ exponential(1.0);
  target += exp_mod_normal_lpdf(x_obs | mu, sigma, lambda);
  target += exp_mod_normal_lpdf(50 | 0, 1, 1);
}
";
    let imported_emn =
        import_stan(stan_emn, "emn_tail", Some("test.emn_tail")).expect("import emn");
    let model_emn =
        compile_source(&imported_emn.num_source, &reg, Some("emn_tail")).expect("compile");
    let bound_emn = BoundData::new().with_reals("x_obs", vec![50.0]);
    let data_emn = DataEnv::new().with_real("x_obs", 50.0);
    assert_stan_audit_parity(stan_emn, "emn_tail", &bound_emn, &data_emn);

    // Check exact value at mu=0, sigma=1 (unconstrained 0), lambda=1 (unconstrained 0):
    // exp_mod_normal_lpdf(50 | 0, 1, 1) == -49.5 (to 1e-10).
    let plan_emn = compile_plan(&model_emn, CompileOptions::default()).expect("plan");
    let post_emn = ReducedPosterior::bind(plan_emn, &bound_emn).expect("bind");
    let mut ev_emn = post_emn.evaluator();
    let mut g_emn = [0.0; 3];
    let Outcome::Finite(lp_emn) = ev_emn.value_grad(&[0.0, 0.0, 0.0], &mut g_emn) else {
        panic!("exp_mod_normal_lpdf(50 | 0, 1, 1) must be finite");
    };
    // Prior at (0, 1, 1): std_normal(0) + exp(1; 1) + exp(1; 1) + log-Jacobians(0 + 0)
    // = -0.5*ln(2*pi) - 2.0, plus two copies of exp_mod_normal_lpdf(50 | 0, 1, 1) = 2 * (-49.5).
    let expected_emn = -0.5 * (2.0 * std::f64::consts::PI).ln() - 2.0 + 2.0 * (-49.5);
    assert!(
        (lp_emn - expected_emn).abs() < 1e-9,
        "exp_mod_normal_lpdf right-tail lp={lp_emn} vs expected={expected_emn}"
    );
}

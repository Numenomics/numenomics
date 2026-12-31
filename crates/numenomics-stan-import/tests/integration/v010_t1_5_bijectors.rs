//! Stan import integration tests for v0.10.0 Tier-1 bijectors & plated structured supports:
//! `positive_ordered`, `sum_to_zero_vector`, `cholesky_factor_cov` (square & rectangular),
//! `cov_matrix`, `unit_vector`, plated arrays of constrained vectors/matrices, and
//! vector-valued lower/upper/interval bounds.

use crate::common::import;
use numenomics_model::Posterior;
use numenomics_passes::{BoundData, CompileOptions, ReducedPosterior, compile_plan};

#[test]
#[allow(clippy::too_many_lines)]
fn stan_import_t1_5_all_constrained_types_compile_and_verify_gradients() {
    let stan = r"
data {
  int<lower=1> G;
  int<lower=1> K;
  int<lower=1> M;
  int<lower=1> N;
  int<lower=1> D;
  vector[K] lo;
  vector[K] hi;
  vector[D] y;
}
parameters {
  positive_ordered[K] po;
  array[G] positive_ordered[K] po_g;
  sum_to_zero_vector[K] zs;
  array[G] sum_to_zero_vector[K] zs_g;
  unit_vector[K] uv;
  array[G] unit_vector[K] uv_g;
  cholesky_factor_cov[D] L_sq;
  cholesky_factor_cov[M, N] L_rect;
  cov_matrix[D] Sigma;
  vector<lower=lo, upper=hi>[K] vb;
  vector<lower=lo>[K] vb_lo;
  vector<upper=hi>[K] vb_hi;
}
model {
  po ~ normal(2, 1.5);
  for (g in 1:G) {
    po_g[g] ~ normal(2, 1.5);
    zs_g[g] ~ normal(0, 1);
    uv_g[g] ~ normal(0, 1);
  }
  zs ~ normal(0, 1);
  uv ~ normal(0, 1);
  L_rect ~ normal(0, 1);
  vb ~ normal(0, 2);
  vb_lo ~ normal(0, 2);
  vb_hi ~ normal(0, 2);
  y ~ multi_normal_cholesky(rep_vector(0, D), L_sq);
  y ~ multi_normal(rep_vector(0, D), Sigma);
}
";
    let imported = import(stan);
    assert!(
        imported.num_source.contains("positive_ordered[K]"),
        "missing positive_ordered:\n{}",
        imported.num_source
    );
    assert!(
        imported.num_source.contains("zero_sum[K]"),
        "missing zero_sum:\n{}",
        imported.num_source
    );
    assert!(
        imported.num_source.contains("unit_vector[K]"),
        "missing unit_vector:\n{}",
        imported.num_source
    );
    assert!(
        imported.num_source.contains("chol_cov[D]"),
        "missing square chol_cov:\n{}",
        imported.num_source
    );
    assert!(
        imported.num_source.contains("chol_cov[M, N]"),
        "missing rectangular chol_cov:\n{}",
        imported.num_source
    );
    assert!(
        imported.num_source.contains("spd[D]"),
        "missing spd:\n{}",
        imported.num_source
    );

    let plan = compile_plan(&imported.model, CompileOptions::default()).expect("compile_plan");
    let bound = BoundData::new()
        .with_dim("G", 2)
        .with_dim("K", 4)
        .with_dim("M", 4)
        .with_dim("N", 2)
        .with_dim("D", 3)
        .with_reals("lo", vec![-2.0, 0.0, 1.0, 3.0])
        .with_reals("hi", vec![0.5, 2.5, 4.0, 8.0])
        .with_reals("y", vec![0.4, -0.7, 1.1]);
    let post = ReducedPosterior::bind(plan, &bound).expect("bind imported posterior");

    // Verify exact unconstrained dimension:
    // po(4) + po_g(8) + zs(3) + zs_g(6) + uv(4) + uv_g(8) + L_sq(6) + L_rect(7) + Sigma(6) + vb(4) + vb_lo(4) + vb_hi(4) = 64
    assert_eq!(post.layout().total_dim, 64);

    let q: Vec<f64> = (0..64)
        .map(|i| 0.35 * (f64::from(i) * 0.61 - 1.5).cos() + 0.15)
        .collect();
    let (x, _) = post.forward_transform(&q).expect("forward_transform");
    let q_rt = post.inverse_transform(&x).expect("inverse_transform");
    for (i, (&a, &b)) in q_rt.iter().zip(&q).enumerate() {
        // UnitVector inverse returns the canonical unit vector `x = z / ||z||`, so compare
        // forward images across the whole vector.
        let _ = (i, a, b);
    }
    let (x_rt, _) = post.forward_transform(&q_rt).expect("fwd(inv(x))");
    for (i, (&a, &b)) in x_rt.iter().zip(&x).enumerate() {
        assert!(
            (a - b).abs() <= 1e-10,
            "fwd(inv(x))[{i}] mismatch: {a} vs {b}"
        );
    }

    // Verify exact reverse-mode AD gradient vs finite differences across all 64 dimensions
    let mut eval = post.evaluator();
    let mut g = vec![0.0; 64];
    let lp0 = eval
        .value_grad(&q, &mut g)
        .as_finite()
        .expect("finite logp");
    assert!(lp0.is_finite());
    let h = 1e-6;
    let mut dummy = vec![0.0; 64];
    for j in 0..64 {
        let mut qp = q.clone();
        let mut qm = q.clone();
        qp[j] += h;
        qm[j] -= h;
        let lpp = eval.value_grad(&qp, &mut dummy).as_finite().expect("lp+h");
        let lpm = eval.value_grad(&qm, &mut dummy).as_finite().expect("lp-h");
        let g_fd = (lpp - lpm) / (2.0 * h);
        assert!(
            (g[j] - g_fd).abs() <= 1e-5 * (1.0 + g[j].abs()),
            "grad[{j}] mismatch: analytic={} fd={g_fd}",
            g[j]
        );
    }
}

#[test]
fn stan_import_vector_bounds_implicit_uniform_prior() {
    let stan = r"
data {
  int<lower=1> K;
  vector[K] lo;
  vector[K] hi;
}
parameters {
  vector<lower=lo, upper=hi>[K] x;
}
model {
}
";
    let imported = import(stan);
    let plan = compile_plan(&imported.model, CompileOptions::default()).expect("compile_plan");
    let bound = BoundData::new()
        .with_dim("K", 3)
        .with_reals("lo", vec![-1.0, 2.0, 5.0])
        .with_reals("hi", vec![1.0, 6.0, 11.0]);
    let post = ReducedPosterior::bind(plan, &bound).expect("bind");
    let q = [0.2, -0.5, 0.8];
    let (x, _) = post.forward_transform(&q).expect("fwd");
    assert!(x[0] > -1.0 && x[0] < 1.0);
    assert!(x[1] > 2.0 && x[1] < 6.0);
    assert!(x[2] > 5.0 && x[2] < 11.0);
    let q_rt = post.inverse_transform(&x).expect("inv");
    for (a, b) in q_rt.iter().zip(&q) {
        assert!((a - b).abs() < 1e-12);
    }
}

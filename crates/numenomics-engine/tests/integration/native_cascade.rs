//! Integration tests for self-hosted native `.num` -> `ReducedPosteriorTarget` -> Cascade.

use numenomics_core::oracle::NormalizationProvenance;
use numenomics_engine::{CascadeRegime, NativeCascadeSession, NativeRunConfig};
use serde_json::json;

const EIGHT_SCHOOLS_CENTERED_NUM: &str = r"
model eight_schools_centered[J](y: real[J], sigma: positive[J]) {
    mu ~ normal(0.0, 5.0)
    tau: positive ~ half_cauchy(5.0)
    plate g in J {
        theta[g] ~ normal(mu, tau)
        observe y[g] ~ normal(theta[g], sigma[g])
    }
}
";

const EIGHT_SCHOOLS_NONCENTERED_NUM: &str = r"
model eight_schools_noncentered[J](y: real[J], sigma: positive[J]) {
    mu ~ normal(0.0, 5.0)
    tau: positive ~ half_cauchy(5.0)
    plate g in J {
        theta_trans[g] ~ normal(0.0, 1.0)
        observe y[g] ~ normal(mu + tau * theta_trans[g], sigma[g])
    }
    emit theta = mu + tau * theta_trans
}
";

const EXACT_ZERO_DIM_NUM: &str = r"
model conjugate_0d[J](y: real[J], sigma: positive[J]) {
    plate g in J {
        theta[g] ~ normal(0.0, 2.0)
        observe y[g] ~ normal(theta[g], sigma[g])
    }
}
";

const GARCH11_IMPROPER_NUM: &str = r"
model garch11[seq T](y: real[T], sigma1: positive) {
    mu ~ flat()
    alpha0: positive ~ flat()
    alpha1: unit ~ flat()
    beta1: interval(0.0, 1.0 - alpha1) ~ flat()
    sigmas = scan_all t in T init sigma1 with |prev_s| {
        select(
            t == 0,
            sigma1,
            sqrt(alpha0 + alpha1 * (y[t - 1] - mu) ^ 2 + beta1 * prev_s ^ 2)
        )
    }
    plate t in T {
        observe y[t] ~ normal(mu, sigmas[t])
    }
}
";

fn eight_schools_data() -> serde_json::Value {
    json!({
        "J": 8,
        "y": [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0],
        "sigma": [15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0]
    })
}

#[test]
fn eight_schools_full_native_vs_blackbox_and_provenance() {
    let data = eight_schools_data();
    let native = NativeCascadeSession::open_num_source(
        EIGHT_SCHOOLS_CENTERED_NUM,
        None,
        &data,
        CascadeRegime::FullNative,
    )
    .expect("open full native");
    assert_eq!(native.reduced_dim(), 2, "Pass 4 eliminates 8D -> 2D");
    assert_eq!(native.unc_dim(), 10);
    assert_eq!(native.constrained_dim(), 10);
    assert_eq!(native.provenance(), NormalizationProvenance::Exact);
    assert_eq!(
        native.param_names(),
        &[
            "mu", "tau", "theta.1", "theta.2", "theta.3", "theta.4", "theta.5", "theta.6",
            "theta.7", "theta.8"
        ]
    );

    let cfg = NativeRunConfig {
        seed: 7,
        max_evals: 40_000,
        n_chains: 2,
        draws_per_chain: 100,
        threads: Some(1),
        ..NativeRunConfig::default()
    };
    let nat_res = native.run(&cfg).expect("run full native");
    assert!(nat_res.bench.completed);
    assert_eq!(nat_res.bench.reduced_dim, 2);
    assert!(nat_res.bench.certificates_verified >= 1);
    assert_eq!(nat_res.bench.draws_constrained.len(), 200);
    assert_eq!(nat_res.bench.draws_constrained[0].len(), 10);
    assert_eq!(nat_res.bench.draws_unconstrained[0].len(), 10);
    assert_eq!(
        nat_res.worker_diagnostics["coordinate_space"],
        json!("constrained")
    );

    let bb = NativeCascadeSession::open_num_source(
        EIGHT_SCHOOLS_CENTERED_NUM,
        None,
        &data,
        CascadeRegime::BlackBox,
    )
    .expect("open blackbox");
    assert_eq!(bb.reduced_dim(), 10, "blackbox disables Pass 4 elimination");
    assert_eq!(bb.unc_dim(), 10);
    let bb_res = bb.run(&cfg).expect("run blackbox");
    assert!(bb_res.bench.completed);
    assert_eq!(bb_res.bench.reduced_dim, 10);
    assert_eq!(bb_res.bench.certificates_verified, 0);
    assert_eq!(bb_res.bench.draws_constrained.len(), 200);
}

#[test]
fn eight_schools_noncentered_emits_theta_for_pdb_scoring() {
    let data = eight_schools_data();
    let sess = NativeCascadeSession::open_num_source(
        EIGHT_SCHOOLS_NONCENTERED_NUM,
        None,
        &data,
        CascadeRegime::FullNative,
    )
    .expect("open noncentered");
    for i in 1..=8 {
        assert!(
            sess.param_names()
                .iter()
                .any(|n| n == &format!("theta.{i}")),
            "missing emitted theta.{i} in {:?}",
            sess.param_names()
        );
    }
    let res = sess
        .run(&NativeRunConfig {
            seed: 11,
            max_evals: 15_000,
            n_chains: 2,
            draws_per_chain: 50,
            threads: Some(1),
            ..NativeRunConfig::default()
        })
        .expect("run noncentered");
    assert!(res.bench.completed);
    let mu_idx = sess.param_names().iter().position(|n| n == "mu").unwrap();
    let tau_idx = sess.param_names().iter().position(|n| n == "tau").unwrap();
    let z1_idx = sess
        .param_names()
        .iter()
        .position(|n| n == "theta_trans.1")
        .unwrap();
    let t1_idx = sess
        .param_names()
        .iter()
        .position(|n| n == "theta.1")
        .unwrap();
    for row in &res.bench.draws_constrained {
        let expected = row[mu_idx] + row[tau_idx] * row[z1_idx];
        assert!((row[t1_idx] - expected).abs() < 1e-12);
    }
}

#[test]
fn zero_dim_exact_elimination_returns_analytic_log_z_and_draws() {
    let data = json!({
        "J": 3,
        "y": [1.0, -2.0, 0.5],
        "sigma": [1.0, 1.5, 0.5]
    });
    let sess = NativeCascadeSession::open_num_source(
        EXACT_ZERO_DIM_NUM,
        None,
        &data,
        CascadeRegime::FullNative,
    )
    .expect("open 0d");
    assert_eq!(sess.reduced_dim(), 0);
    assert_eq!(sess.provenance(), NormalizationProvenance::Exact);
    let res = sess
        .run(&NativeRunConfig {
            seed: 42,
            n_chains: 2,
            draws_per_chain: 50,
            ..NativeRunConfig::default()
        })
        .expect("run 0d");
    assert!(res.bench.completed);
    assert_eq!(res.bench.route, "ExactElimination0D");
    assert_eq!(res.bench.n_evals, 1);
    assert_eq!(res.bench.log_z_se, Some(0.0));
    assert_eq!(res.bench.draws_constrained.len(), 100);

    let ys = [1.0_f64, -2.0, 0.5];
    let sigs = [1.0_f64, 1.5, 0.5];
    let mut exact_lz = 0.0_f64;
    for (y, s) in ys.iter().zip(sigs.iter()) {
        let v = 4.0 + s * s;
        exact_lz += -0.5 * (2.0 * std::f64::consts::PI * v).ln() - 0.5 * y * y / v;
    }
    let got_lz = res.bench.log_z.expect("analytic log_z");
    assert!(
        (got_lz - exact_lz).abs() < 1e-12,
        "got {got_lz}, expected {exact_lz}"
    );
}

#[test]
fn improper_flat_prior_model_marks_provenance_unknown() {
    let data = json!({
        "T": 4,
        "y": [0.1, -0.3, 0.5, -0.2],
        "sigma1": 1.0
    });
    let sess = NativeCascadeSession::open_num_source(
        GARCH11_IMPROPER_NUM,
        None,
        &data,
        CascadeRegime::FullNative,
    )
    .expect("open garch11");
    assert_eq!(sess.provenance(), NormalizationProvenance::Unknown);
    let probes = sess
        .probe_unconstrained(&[vec![0.1, -0.5, -0.8, -0.4]])
        .expect("probe garch11");
    assert_eq!(probes[0].status, "finite");
    assert!(probes[0].logp.unwrap().is_finite());
}

#[test]
fn nested_2d_json_loader_and_stan_import_ported_regime() {
    let blr_stan = r"
data {
  int<lower=0> N;
  int<lower=0> D;
  matrix[N, D] X;
  vector[N] y;
}
parameters {
  vector[D] beta;
  real<lower=0> sigma;
}
model {
  beta ~ normal(0, 10);
  sigma ~ normal(0, 10);
  y ~ normal(X * beta, sigma);
}
";
    let data = json!({
        "N": 4,
        "D": 2,
        "X": [[1.0, 2.0], [-1.0, 0.5], [0.5, -1.0], [2.0, 1.0]],
        "y": [1.5, -0.5, 0.2, 2.1]
    });
    let sess = NativeCascadeSession::open_stan_import_source(blr_stan, "blr", &data, &[])
        .expect("open ported blr");
    assert_eq!(sess.regime(), CascadeRegime::Ported);
    assert_eq!(sess.provenance(), NormalizationProvenance::Unknown);
    assert_eq!(sess.unc_dim(), 3);
    assert_eq!(sess.param_names(), &["beta.1", "beta.2", "sigma"]);
    let res = sess
        .run(&NativeRunConfig {
            seed: 3,
            max_evals: 15_000,
            n_chains: 2,
            draws_per_chain: 50,
            threads: Some(1),
            ..NativeRunConfig::default()
        })
        .expect("run ported blr");
    assert!(res.bench.completed);
}

#[test]
fn audit_provenance_rejects_mismatched_support_prior() {
    let src = r"
model truncated_normal_on_positive {
    x: positive ~ normal(0.0, 1.0)
}
";
    let sess =
        NativeCascadeSession::open_num_source(src, None, &json!({}), CascadeRegime::FullNative)
            .expect("open mismatched support");
    assert_eq!(
        sess.provenance(),
        NormalizationProvenance::Unknown,
        "normal(0, 1) on positive support has mass 1/2 and must NOT claim Exact evidence"
    );

    // Self-referential prior `x ~ normal(x, 1.0)` is improper constant density -> must be Unknown.
    let self_cycle = r"
model self_cycle {
    x ~ normal(x, 1.0)
}
";
    let sess_self = NativeCascadeSession::open_num_source(
        self_cycle,
        None,
        &json!({}),
        CascadeRegime::FullNative,
    )
    .expect("open self cycle");
    assert_eq!(
        sess_self.provenance(),
        NormalizationProvenance::Unknown,
        "self-referential prior must NOT claim Exact evidence"
    );

    // Mutual cyclic priors on Model IR (`x ~ normal(y, 1); y ~ normal(x, 1)`) -> must be Unknown.
    let mut cyclic_model = numenomics_syntax::compile_source(
        "model acyclic { x ~ normal(0.0, 1.0)\n y ~ normal(x, 1.0) }",
        &numenomics_syntax::ModuleRegistry::new(),
        Some("acyclic"),
    )
    .expect("compile acyclic");
    assert_eq!(
        numenomics_engine::native_cascade::audit_normalization_provenance(&cyclic_model, false),
        NormalizationProvenance::Exact
    );
    let y_id = cyclic_model.var_by_name("y").expect("y").id;
    let y_ref = cyclic_model.exprs.push(
        numenomics_model::ExprKind::Atom {
            atom: numenomics_model::Atom::Ref(y_id),
            dims: Vec::new(),
        },
        numenomics_model::SourceSpan::SYNTHETIC,
    );
    if let numenomics_model::FactorKind::Dist { args, .. } = &mut cyclic_model.factors[0].kind {
        args[0] = y_ref;
    }
    assert_eq!(
        numenomics_engine::native_cascade::audit_normalization_provenance(&cyclic_model, false),
        NormalizationProvenance::Unknown,
        "mutual cyclic priors on Model IR must NOT claim Exact evidence"
    );

    // Conditional prior whose scale parameter is unconstrained `Real` (`x ~ normal(0, 1); z ~ normal(0, x)`)
    // rejects x <= 0 so joint prior integrates to 1/2 -> must return Unknown!
    let partial_cond = r"
model partial_cond {
    x ~ normal(0.0, 1.0)
    z ~ normal(0.0, x)
}
";
    let sess_partial = NativeCascadeSession::open_num_source(
        partial_cond,
        None,
        &json!({}),
        CascadeRegime::FullNative,
    )
    .expect("open partial_cond");
    assert_eq!(
        sess_partial.provenance(),
        NormalizationProvenance::Unknown,
        "conditional prior with unconstrained scale `x: real` must NOT claim Exact evidence"
    );

    // Same model with `x: positive ~ half_normal(1.0)` IS provably positive -> Exact!
    let valid_cond = r"
model valid_cond {
    x: positive ~ half_normal(1.0)
    z ~ normal(0.0, x)
}
";
    let sess_valid = NativeCascadeSession::open_num_source(
        valid_cond,
        None,
        &json!({}),
        CascadeRegime::FullNative,
    )
    .expect("open valid_cond");
    assert_eq!(
        sess_valid.provenance(),
        NormalizationProvenance::Exact,
        "conditional prior with provably positive scale `x: positive` should remain Exact"
    );
}

#[test]
fn audit_provenance_enforces_plate_and_index_coverage() {
    // 1. Repeated scalar prior inside a plate: `plate n in N { t ~ normal(0, 1) }`
    //    multiplies N copies of N(t; 0, 1), which Pass 0 now rejects with N16 PlateMismatch.
    let repeated_scalar = r"
model repeated_scalar[N] {
    plate n in N {
        t ~ normal(0.0, 1.0)
    }
}
";
    let err_rep = NativeCascadeSession::open_num_source(
        repeated_scalar,
        None,
        &json!({ "N": 3 }),
        CascadeRegime::FullNative,
    )
    .expect_err("plate n in N { t ~ normal(0, 1) } must be rejected at Pass 0");
    assert!(
        err_rep.contains("PlateMismatch"),
        "expected N16 PlateMismatch for repeated_scalar, got: {err_rep}"
    );

    // 2. Diagonal-only matrix prior: `plate k in K { t[k, k] ~ normal(0, 1) }`
    //    leaves off-diagonal entries improper (Z = inf) -> Unknown.
    let diag_only = r"
model diag_only[K] {
    plate k in K {
        t[k, k] ~ normal(0.0, 1.0)
    }
}
";
    let diag_model = numenomics_syntax::compile_source(
        diag_only,
        &numenomics_syntax::ModuleRegistry::new(),
        Some("diag_only"),
    )
    .expect("compile diag_only");
    assert_eq!(
        numenomics_engine::native_cascade::audit_normalization_provenance(&diag_model, false),
        NormalizationProvenance::Unknown,
        "plate k in K {{ t[k, k] ~ normal(0, 1) }} must NOT claim Exact evidence"
    );

    // 3. Vector parameter repeated over an unrelated enclosing plate:
    //    `plate n in N { t: real[K] ~ normal(0, 1) }` is also rejected at Pass 0 (N16).
    let repeated_vec = r"
model repeated_vec[N, K] {
    plate n in N {
        t: real[K] ~ normal(0.0, 1.0)
    }
}
";
    let err_rep_vec = NativeCascadeSession::open_num_source(
        repeated_vec,
        None,
        &json!({ "N": 3, "K": 2 }),
        CascadeRegime::FullNative,
    )
    .expect_err("plate n in N { t: real[K] ~ normal(0, 1) } must be rejected at Pass 0");
    assert!(
        err_rep_vec.contains("PlateMismatch"),
        "expected N16 PlateMismatch for repeated_vec, got: {err_rep_vec}"
    );

    // 4. Positive controls: exact 1-to-1 plate + event coverage MUST remain Exact.
    let valid_plated = r"
model valid_plated[N, K] {
    v: real[K] ~ normal(0.0, 1.0)
    l: chol_corr[K] ~ lkj_corr_chol(2.0)
    plate n in N {
        w[n] ~ normal(0.0, 1.0)
        m[n]: real[K] ~ normal(0.0, 1.0)
    }
}
";
    let sess_ok = NativeCascadeSession::open_num_source(
        valid_plated,
        None,
        &json!({ "N": 3, "K": 2 }),
        CascadeRegime::FullNative,
    )
    .expect("open valid_plated");
    assert_eq!(
        sess_ok.provenance(),
        NormalizationProvenance::Exact,
        "exact 1-to-1 plate + event coverage should remain Exact"
    );
}

#[test]
fn open_stan_import_file_sanitizes_model_stan_and_digit_hyphen_filenames() {
    let stan_src = r"
data {
  int<lower=1> J;
  array[J] real y;
  array[J] real<lower=0> sigma;
}
parameters {
  real mu;
  real<lower=0> tau;
  vector[J] theta;
}
model {
  mu ~ normal(0, 5);
  tau ~ cauchy(0, 5);
  theta ~ normal(mu, tau);
  y ~ normal(theta, sigma);
}
";
    let dir = std::env::temp_dir().join(format!(
        "numenomics_stan_import_sanitize_{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let data_path = dir.join("data.json");
    std::fs::write(&data_path, eight_schools_data().to_string()).expect("write data.json");

    for filename in ["model.stan", "8-schools.stan", "plate.stan"] {
        let stan_path = dir.join(filename);
        std::fs::write(&stan_path, stan_src).expect("write stan file");
        let session =
            NativeCascadeSession::open_stan_import_file(&stan_path, Some(&data_path), None, &[])
                .unwrap_or_else(|e| panic!("open_stan_import_file({filename}) failed: {e}"));
        assert_eq!(
            session.reduced_dim(),
            2,
            "{filename}: Pass 4 should still reduce 10D -> 2D"
        );
        assert_eq!(session.unc_dim(), 10);
        let probes = session
            .probe_unconstrained(&[vec![0.5, 0.2]])
            .unwrap_or_else(|e| panic!("{filename}: probe_unconstrained failed: {e}"));
        assert_eq!(
            probes[0].status, "finite",
            "{filename}: probe must be finite"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn open_stan_import_file_exp_stan_does_not_shadow_builtin_exp() {
    // Regression: `exp.stan` calling `s = exp(a)` (both 0-dim and 1-dim) must compile and evaluate cleanly.
    let dir =
        std::env::temp_dir().join(format!("numenomics_stan_import_exp_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let exp_0d_stan = r"
data {
  real y;
}
parameters {
  real a;
}
transformed parameters {
  real s = exp(a);
}
model {
  a ~ normal(0, 1);
  y ~ normal(0, s);
}
";
    let exp_0d_path = dir.join("exp.stan");
    let exp_0d_data = dir.join("exp_0d.json");
    std::fs::write(&exp_0d_path, exp_0d_stan).expect("write exp.stan (0d)");
    std::fs::write(&exp_0d_data, json!({ "y": 1.2 }).to_string()).expect("write exp_0d.json");
    let exp_0d_session =
        NativeCascadeSession::open_stan_import_file(&exp_0d_path, Some(&exp_0d_data), None, &[])
            .expect("open_stan_import_file(exp.stan 0d) must succeed");
    let p0 = exp_0d_session
        .probe_unconstrained(&[vec![0.3]])
        .expect("probe exp.stan 0d");
    assert_eq!(p0[0].status, "finite");

    let exp_1d_stan = r"
data {
  int<lower=1> N;
  vector[N] y;
}
parameters {
  real a;
}
transformed parameters {
  real s = exp(a);
}
model {
  a ~ normal(0, 1);
  y ~ normal(0, s);
}
";
    let exp_1d_data = dir.join("exp_1d.json");
    std::fs::write(&exp_0d_path, exp_1d_stan).expect("write exp.stan (1d)");
    std::fs::write(
        &exp_1d_data,
        json!({ "N": 3, "y": [0.5, -0.2, 1.1] }).to_string(),
    )
    .expect("write exp_1d.json");
    let exp_1d_session =
        NativeCascadeSession::open_stan_import_file(&exp_0d_path, Some(&exp_1d_data), None, &[])
            .expect("open_stan_import_file(exp.stan 1d) must succeed");
    let p1 = exp_1d_session
        .probe_unconstrained(&[vec![0.3]])
        .expect("probe exp.stan 1d");
    assert_eq!(p1[0].status, "finite");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn bool_mask_json_binding_accepts_bools_and_zero_one_ints() {
    let src = r"
model masked_obs[G, N](
    g: index[G][N],
    is_missing: bool[N],
    y: real[N] | mi(is_missing)
) {
    mu ~ normal(0.0, 5.0)
    tau: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    plate j in G {
        alpha[j] ~ normal(mu, tau)
    }
    plate i in N {
        observe y[i] ~ normal(alpha[g[i]], sigma)
    }
}
";
    let model = numenomics_syntax::compile_source(
        src,
        &numenomics_syntax::ModuleRegistry::new(),
        Some("masked_obs"),
    )
    .expect("compile masked_obs");

    let data_bools = json!({
        "G": 2,
        "N": 4,
        "g": [0, 0, 1, 1],
        "is_missing": [false, true, false, false],
        "y": [1.0, 999.0, 2.0, 2.5]
    });
    let data_ints = json!({
        "G": 2,
        "N": 4,
        "g": [0, 0, 1, 1],
        "is_missing": [0, 1, 0, 0],
        "y": [1.0, 999.0, 2.0, 2.5]
    });
    let data_invalid = json!({
        "G": 2,
        "N": 4,
        "g": [0, 0, 1, 1],
        "is_missing": [0, 2, 0, 0],
        "y": [1.0, 999.0, 2.0, 2.5]
    });

    let bound_bools = numenomics_engine::load_bound_data_from_value(&data_bools, &model, &[])
        .expect("load JSON bool array for Dtype::Bool");
    let bound_ints = numenomics_engine::load_bound_data_from_value(&data_ints, &model, &[])
        .expect("load JSON 0/1 int array for Dtype::Bool");
    assert_eq!(bound_bools.ints.get("is_missing"), Some(&vec![0, 1, 0, 0]));
    assert!(!bound_bools.reals.contains_key("is_missing"));
    assert_eq!(bound_ints.ints.get("is_missing"), Some(&vec![0, 1, 0, 0]));

    let err = numenomics_engine::load_bound_data_from_value(&data_invalid, &model, &[])
        .expect_err("non-0/1 integer must be rejected for Dtype::Bool");
    assert!(
        err.contains("boolean or 0/1"),
        "unexpected error for invalid bool int: {err}"
    );

    let data_float = json!({
        "G": 2,
        "N": 4,
        "g": [0, 0, 1, 1],
        "is_missing": [0.0, 1, 0, 0],
        "y": [1.0, 999.0, 2.0, 2.5]
    });
    let err_float = numenomics_engine::load_bound_data_from_value(&data_float, &model, &[])
        .expect_err("float 0.0 must be rejected for Dtype::Bool");
    assert!(
        err_float.contains("boolean or 0/1"),
        "unexpected error for float in Dtype::Bool: {err_float}"
    );

    for (label, bad_mask) in [
        ("null", json!([0, null, 0, 0])),
        ("string", json!([0, "true", 0, 0])),
    ] {
        let data_bad = json!({
            "G": 2,
            "N": 4,
            "g": [0, 0, 1, 1],
            "is_missing": bad_mask,
            "y": [1.0, 999.0, 2.0, 2.5]
        });
        let err_bad = numenomics_engine::load_bound_data_from_value(&data_bad, &model, &[])
            .expect_err("null/string entry must be rejected for Dtype::Bool");
        assert!(
            err_bad.contains("is_missing"),
            "error for {label} should mention variable name: {err_bad}"
        );
    }

    let sess_bools =
        NativeCascadeSession::open_num_source(src, None, &data_bools, CascadeRegime::FullNative)
            .expect("open masked_obs with JSON bool array");
    let sess_ints =
        NativeCascadeSession::open_num_source(src, None, &data_ints, CascadeRegime::FullNative)
            .expect("open masked_obs with JSON 0/1 array");
    let q = vec![0.2, -0.3, 0.1];
    let pb = sess_bools
        .probe_unconstrained(std::slice::from_ref(&q))
        .expect("probe bools");
    let pi = sess_ints
        .probe_unconstrained(std::slice::from_ref(&q))
        .expect("probe ints");
    assert_eq!(pb[0].status, "finite");
    assert_eq!(pb[0].logp, pi[0].logp);
    assert_eq!(pb[0].grad, pi[0].grad);
}

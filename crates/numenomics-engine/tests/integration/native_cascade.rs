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

const MASKED_OBS_SRC: &str = r"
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

#[test]
fn bool_mask_json_binding_accepts_bools_and_zero_one_ints() {
    let model = numenomics_syntax::compile_source(
        MASKED_OBS_SRC,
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

    let bound_bools = numenomics_engine::load_bound_data_from_value(&data_bools, &model, &[])
        .expect("load JSON bool array for Dtype::Bool");
    let bound_ints = numenomics_engine::load_bound_data_from_value(&data_ints, &model, &[])
        .expect("load JSON 0/1 int array for Dtype::Bool");
    assert_eq!(bound_bools.ints.get("is_missing"), Some(&vec![0, 1, 0, 0]));
    assert!(!bound_bools.reals.contains_key("is_missing"));
    assert_eq!(bound_ints.ints.get("is_missing"), Some(&vec![0, 1, 0, 0]));

    let sess_bools = NativeCascadeSession::open_num_source(
        MASKED_OBS_SRC,
        None,
        &data_bools,
        CascadeRegime::FullNative,
    )
    .expect("open masked_obs with JSON bool array");
    let sess_ints = NativeCascadeSession::open_num_source(
        MASKED_OBS_SRC,
        None,
        &data_ints,
        CascadeRegime::FullNative,
    )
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

#[test]
fn bool_mask_json_binding_rejects_invalid_values() {
    let model = numenomics_syntax::compile_source(
        MASKED_OBS_SRC,
        &numenomics_syntax::ModuleRegistry::new(),
        Some("masked_obs"),
    )
    .expect("compile masked_obs");

    for (label, bad_mask, expected_substr) in [
        ("int 2", json!([0, 2, 0, 0]), "boolean or 0/1"),
        ("float 0.0", json!([0.0, 1, 0, 0]), "boolean or 0/1"),
        ("null", json!([0, null, 0, 0]), "is_missing"),
        ("string", json!([0, "true", 0, 0]), "is_missing"),
    ] {
        let data_bad = json!({
            "G": 2,
            "N": 4,
            "g": [0, 0, 1, 1],
            "is_missing": bad_mask,
            "y": [1.0, 999.0, 2.0, 2.5]
        });
        let err = numenomics_engine::load_bound_data_from_value(&data_bad, &model, &[])
            .expect_err("invalid Dtype::Bool entry must be rejected");
        assert!(
            err.contains(expected_substr),
            "unexpected error for {label}: {err}"
        );
    }
}

#[test]
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
fn flat_reconstruct_and_parallel_chains_are_bit_identical_to_legacy_reconstruct() {
    use numenomics_model::Posterior;
    use numenomics_passes::{FlatUncSource, ReconstructScratch};

    // Exercise 4 distinct model shapes:
    // 1. Pass 4 1D collapsed (`eight_schools_centered`)
    // 2. Pass 4 1D non-centered + deterministic `emit` (`eight_schools_noncentered`)
    // 3. Pass 4 multi-obs masked (`masked_obs`)
    // 4. Native model with unused deterministic variables (verifies emit filtering)
    const UNUSED_DET_MODEL: &str = r"
model unused_det_test[J](y: real[J], sigma: positive[J]) {
    mu ~ normal(0.0, 5.0)
    tau: positive ~ half_cauchy(5.0)
    unused_det = exp(mu) + tau * tau
    plate g in J {
        theta[g] ~ normal(mu, tau)
        observe y[g] ~ normal(theta[g], sigma[g])
    }
}
";

    let masked_data = json!({
        "G": 2,
        "N": 4,
        "g": [0, 0, 1, 1],
        "is_missing": [0, 1, 0, 0],
        "y": [1.0, 999.0, 2.0, 2.5]
    });

    let cases: [(&str, serde_json::Value, CascadeRegime); 5] = [
        (
            EIGHT_SCHOOLS_CENTERED_NUM,
            eight_schools_data(),
            CascadeRegime::FullNative,
        ),
        (
            EIGHT_SCHOOLS_NONCENTERED_NUM,
            eight_schools_data(),
            CascadeRegime::FullNative,
        ),
        (
            EIGHT_SCHOOLS_NONCENTERED_NUM,
            eight_schools_data(),
            CascadeRegime::BlackBox,
        ),
        (MASKED_OBS_SRC, masked_data, CascadeRegime::FullNative),
        (
            UNUSED_DET_MODEL,
            eight_schools_data(),
            CascadeRegime::FullNative,
        ),
    ];

    for (case_idx, (src, data, regime)) in cases.iter().enumerate() {
        let sess = NativeCascadeSession::open_num_source(src, None, data, *regime)
            .unwrap_or_else(|e| panic!("case {case_idx} open failed: {e}"));

        // 1. Direct `reconstruct_flat_into` vs legacy `Posterior::reconstruct` bit-for-bit parity.
        let posterior = sess.posterior();
        let mut slot_pairs: Vec<(String, usize)> = Vec::new();
        for name in sess.param_names() {
            if let Some((base, idx_str)) = name.split_once('.') {
                let idx = idx_str.parse::<usize>().expect("1-based index") - 1;
                slot_pairs.push((base.to_owned(), idx));
            } else {
                slot_pairs.push((name.clone(), 0));
            }
        }
        let slot_refs: Vec<(&str, usize)> =
            slot_pairs.iter().map(|(n, i)| (n.as_str(), *i)).collect();
        let plan = posterior
            .compile_flat_reconstruct_plan(&slot_refs, &[] as &[FlatUncSource])
            .unwrap_or_else(|e| panic!("case {case_idx} compile flat plan: {e}"));
        let mut scratch = ReconstructScratch::default();
        let rdim = sess.reduced_dim();
        let cdim = sess.constrained_dim();
        for probe in 0..8usize {
            let q: Vec<f64> = (0..rdim)
                .map(|j| ((probe * 7 + j * 3) as f64) * 0.13 - 0.4)
                .collect();
            let seed = 1000 + (case_idx as u64) * 100 + probe as u64;
            let legacy = posterior
                .reconstruct(&q, seed)
                .unwrap_or_else(|e| panic!("case {case_idx} legacy reconstruct: {e}"));
            let mut flat_row = vec![0.0_f64; cdim];
            posterior
                .reconstruct_flat_into(&q, seed, &plan, &mut scratch, &mut flat_row)
                .unwrap_or_else(|e| panic!("case {case_idx} flat reconstruct: {e}"));
            for (col, (var_name, idx)) in slot_pairs.iter().enumerate() {
                let expected = legacy.values[var_name][*idx];
                assert_eq!(
                    flat_row[col].to_bits(),
                    expected.to_bits(),
                    "case {case_idx} probe {probe} col {col} ({var_name}[{idx}]): flat={} vs legacy={}",
                    flat_row[col],
                    expected
                );
            }
        }

        // 2. Single-chain & multi-chain `run()` vs `run_flat()`, serial (`threads=1`) vs parallel (`threads=4`).
        for (n_chains, draws_per_chain) in [(1usize, 300usize), (4usize, 60usize)] {
            let cfg_ser = NativeRunConfig {
                seed: 23,
                max_evals: 12_000,
                n_chains,
                draws_per_chain,
                threads: Some(1),
                parallel_chains: Some(false),
                ..NativeRunConfig::default()
            };
            let cfg_par = NativeRunConfig {
                threads: Some(4),
                parallel_chains: Some(true),
                ..cfg_ser.clone()
            };
            let full_ser = sess.run(&cfg_ser).expect("run serial");
            let flat_ser = sess.run_flat(&cfg_ser).expect("run_flat serial");
            let flat_par = sess.run_flat(&cfg_par).expect("run_flat parallel");

            assert_eq!(full_ser.abstained, flat_ser.abstained);
            assert_eq!(flat_ser.abstained, flat_par.abstained);
            if !full_ser.abstained {
                let expected_flat: Vec<f64> = full_ser
                    .chains_constrained
                    .iter()
                    .flatten()
                    .flatten()
                    .copied()
                    .collect();
                assert_eq!(expected_flat.len(), flat_ser.flat_draws.len());
                assert_eq!(flat_ser.flat_draws.len(), flat_par.flat_draws.len());
                for (i, ((&a, &b), &c)) in expected_flat
                    .iter()
                    .zip(&flat_ser.flat_draws)
                    .zip(&flat_par.flat_draws)
                    .enumerate()
                {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "case {case_idx} C={n_chains} run vs run_flat mismatch at {i}: {a} vs {b}"
                    );
                    assert_eq!(
                        b.to_bits(),
                        c.to_bits(),
                        "case {case_idx} C={n_chains} serial vs parallel mismatch at {i}: {b} vs {c}"
                    );
                }
            }
        }
    }

    // 3. 0-D exact elimination `run()` vs `run_flat()` bit-identity.
    let zero_data = json!({
        "J": 4,
        "y": [1.0, -2.0, 0.5, 3.0],
        "sigma": [1.0, 1.5, 0.5, 2.0]
    });
    let zero_sess = NativeCascadeSession::open_num_source(
        EXACT_ZERO_DIM_NUM,
        None,
        &zero_data,
        CascadeRegime::FullNative,
    )
    .expect("open 0d");
    let zero_ser = zero_sess
        .run(&NativeRunConfig {
            seed: 99,
            n_chains: 4,
            draws_per_chain: 40,
            threads: Some(1),
            parallel_chains: Some(false),
            ..NativeRunConfig::default()
        })
        .expect("0d run");
    let zero_flat_par = zero_sess
        .run_flat(&NativeRunConfig {
            seed: 99,
            n_chains: 4,
            draws_per_chain: 40,
            threads: Some(4),
            parallel_chains: Some(true),
            ..NativeRunConfig::default()
        })
        .expect("0d run_flat par");
    let zero_expected: Vec<f64> = zero_ser
        .chains_constrained
        .iter()
        .flatten()
        .flatten()
        .copied()
        .collect();
    assert_eq!(zero_expected.len(), zero_flat_par.flat_draws.len());
    for (i, (&a, &b)) in zero_expected
        .iter()
        .zip(&zero_flat_par.flat_draws)
        .enumerate()
    {
        assert_eq!(a.to_bits(), b.to_bits(), "0-D mismatch at {i}: {a} vs {b}");
    }
}

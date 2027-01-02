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
fn zero_dim_exact_elimination_honors_target_ess_in_run_and_run_flat() {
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
    let cfg = NativeRunConfig {
        seed: 42,
        n_chains: 4,
        draws_per_chain: 10,
        target_ess: Some(400),
        ..NativeRunConfig::default()
    };

    // `run`: ceil(400 * 1250 / (1000 * 4 * 1.0)) = 125 draws per chain.
    let res = sess.run(&cfg).expect("run 0d target_ess");
    assert!(res.bench.completed);
    assert_eq!(res.bench.n_chains, 4);
    assert_eq!(res.bench.n_draws, 125);
    assert_eq!(res.bench.draws_constrained.len(), 500);
    let r = &res.worker_diagnostics["target_ess_receipt"];
    assert_eq!(r["target_ess"], json!(400));
    assert_eq!(r["committed_horizon"], json!(125));
    assert_eq!(r["target_reached"], json!(true));
    assert_eq!(r["gate_passed"], json!(true));

    // `run_flat`: identical 0-D sizing and receipt.
    let flat = sess.run_flat(&cfg).expect("run_flat 0d target_ess");
    assert!(!flat.abstained);
    assert_eq!(flat.n_chains, 4);
    assert_eq!(flat.draws_per_chain, 125);
    let rf = &flat.worker_diagnostics["target_ess_receipt"];
    assert_eq!(rf["target_ess"], json!(400));
    assert_eq!(rf["committed_horizon"], json!(125));
    assert_eq!(rf["target_reached"], json!(true));
    assert_eq!(rf["gate_passed"], json!(true));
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

fn fnv1a_f64_slice(vals: &[f64]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &v in vals {
        for b in v.to_bits().to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

#[test]
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
fn large_plated_indexed_models_parity_and_draws() {
    use numenomics_ir::DensityScratch;
    use numenomics_model::{Outcome, Posterior};

    // 1. Diamonds-style plated linear regression (N=5000, P=25): exercises borrowed Gather +
    //    Woodbury Pass-3 row scan early-stop (5000 qualifying Normal rows vs dim=27).
    let diamonds_src = r"
model diamonds_like[N, P](X: real[N, P], y: real[N]) {
    alpha ~ normal(0.0, 5.0)
    plate p in P {
        beta[p] ~ normal(0.0, 2.0)
    }
    sigma: positive ~ half_normal(2.0)
    plate i in N {
        observe y[i] ~ normal(alpha + dot(X[i], beta), sigma)
    }
}
";
    let (n_diam, p_diam) = (5000_usize, 25_usize);
    let x_diam: Vec<Vec<f64>> = (0..n_diam)
        .map(|i| {
            (0..p_diam)
                .map(|j| (((i * 7 + j * 13) as f64) * 0.17).sin())
                .collect()
        })
        .collect();
    let y_diam: Vec<f64> = (0..n_diam)
        .map(|i| 0.5 + ((i as f64) * 0.11).cos() * 0.4)
        .collect();
    let diam_data = json!({ "N": n_diam, "P": p_diam, "X": x_diam, "y": y_diam });

    let diam_sess = NativeCascadeSession::open_num_source(
        diamonds_src,
        Some("diamonds_like"),
        &diam_data,
        CascadeRegime::FullNative,
    )
    .expect("open diamonds_like");
    let diam_mg = diam_sess.model_graph().expect("diamonds ModelGraph");
    assert_eq!(diam_mg.woodbury_blocks.len(), 0);
    let diam_cd = diam_mg
        .compile_density()
        .expect("diamonds compiled density");
    let diam_q: Vec<f64> = (0..diam_sess.unc_dim())
        .map(|i| 0.1 * ((i as f64) * 0.37).sin())
        .collect();
    let mut diam_g_cd = vec![0.0; diam_q.len()];
    let mut sc = DensityScratch::default();
    let diam_lp_cd = diam_cd.log_density_grad(&diam_q, &mut diam_g_cd, &mut sc);
    let mut diam_g_post = vec![0.0; diam_q.len()];
    let Outcome::Finite(diam_lp_post) = diam_sess
        .posterior()
        .evaluator()
        .value_grad(&diam_q, &mut diam_g_post)
    else {
        panic!("diamonds posterior eval failed");
    };
    assert!(
        (diam_lp_cd - diam_lp_post).abs() < 1e-9,
        "diamonds lp mismatch: {diam_lp_cd} vs {diam_lp_post}"
    );
    for (i, (&a, &b)) in diam_g_cd.iter().zip(&diam_g_post).enumerate() {
        assert!(
            (a - b).abs() < 1e-8,
            "diamonds grad[{i}] mismatch: {a} vs {b}"
        );
    }

    // 2. MRP-style crossed hierarchical logistic regression (N=2500, 3 crossed groups)
    //    with Pass-0 leading affine peel: exercises borrowed Gather + lazy peeled density.
    let mrp_salted_src = r"
model mrp_salted[D, N](
    A: real[D, D],
    b: real[D],
    g1: index[D][N],
    g2: index[D][N],
    g3: index[D][N],
    y: int[N]
) {
    z: real[D] ~ flat()
    u = A @ z + b
    plate d in D {
        potential(z) += normal_lpdf(u[d], 0.0, 1.5)
    }
    plate i in N {
        observe y[i] ~ bernoulli_logit(u[g1[i]] + u[g2[i]] + u[g3[i]])
    }
}
";
    let (d_mrp, n_mrp) = (32_usize, 2500_usize);
    let mut a_mrp = vec![vec![0.0; d_mrp]; d_mrp];
    for i in 0..d_mrp {
        a_mrp[i][i] = 1.0 + 0.01 * (i as f64);
        if i + 1 < d_mrp {
            a_mrp[i][i + 1] = 0.05;
        }
    }
    let b_mrp: Vec<f64> = (0..d_mrp).map(|i| 0.02 * (i as f64) - 0.3).collect();
    let g1: Vec<usize> = (0..n_mrp).map(|i| i % 10).collect();
    let g2: Vec<usize> = (0..n_mrp).map(|i| 10 + (i * 3) % 11).collect();
    let g3: Vec<usize> = (0..n_mrp).map(|i| 21 + (i * 7) % 11).collect();
    let y_mrp: Vec<i64> = (0..n_mrp).map(|i| i64::from(i % 2 == 0)).collect();
    let mrp_data = json!({
        "D": d_mrp, "N": n_mrp, "A": a_mrp, "b": b_mrp,
        "g1": g1, "g2": g2, "g3": g3, "y": y_mrp
    });

    let mrp_sess = NativeCascadeSession::open_num_source(
        mrp_salted_src,
        Some("mrp_salted"),
        &mrp_data,
        CascadeRegime::FullNative,
    )
    .expect("open mrp_salted");
    let mrp_mg = mrp_sess.model_graph().expect("mrp ModelGraph");
    assert!(mrp_mg.affine_peel.is_some(), "expected Pass-0 affine peel");
    assert!(
        mrp_mg.compiled_density_from_graph(true),
        "direct graph should compile peeled density without invoking fallback"
    );
    let mrp_u_cd = mrp_mg
        .compile_peeled_density()
        .expect("peeled density present")
        .expect("peeled density ok");
    let mrp_z: Vec<f64> = (0..d_mrp)
        .map(|i| 0.05 * ((i as f64) * 0.29).sin())
        .collect();
    let mut mrp_u = vec![0.0; d_mrp];
    for i in 0..d_mrp {
        mrp_u[i] = b_mrp[i] + (0..d_mrp).map(|j| a_mrp[i][j] * mrp_z[j]).sum::<f64>();
    }
    let mut mrp_g_u = vec![0.0; d_mrp];
    let mrp_lp_u = mrp_u_cd.log_density_grad(&mrp_u, &mut mrp_g_u, &mut sc);
    let mut mrp_g_z = vec![0.0; d_mrp];
    let Outcome::Finite(mrp_lp_z) = mrp_sess
        .posterior()
        .evaluator()
        .value_grad(&mrp_z, &mut mrp_g_z)
    else {
        panic!("mrp posterior eval failed");
    };
    assert!(
        (mrp_lp_u - mrp_lp_z).abs() < 1e-9,
        "mrp peeled vs unpeeled lp mismatch: {mrp_lp_u} vs {mrp_lp_z}"
    );
    for j in 0..d_mrp {
        let expected_gz: f64 = (0..d_mrp).map(|i| a_mrp[i][j] * mrp_g_u[i]).sum();
        assert!(
            (mrp_g_z[j] - expected_gz).abs() < 1e-8,
            "mrp grad[{j}] mismatch: {} vs {expected_gz}",
            mrp_g_z[j]
        );
    }

    // 3. BYM2-style indexed spatial graph model (N=1000, E=4000): heavy Gather in plate.
    let bym2_src = r"
model bym2_like[N, E](node1: index[N][E], node2: index[N][E], y: real[N]) {
    alpha ~ normal(0.0, 2.0)
    sigma: positive ~ half_normal(1.0)
    plate i in N {
        phi[i] ~ normal(0.0, 1.0)
    }
    plate e in E {
        potential(phi) += -0.5 * (phi[node1[e]] - phi[node2[e]]) ^ 2
    }
    plate i in N {
        observe y[i] ~ normal(alpha + phi[i], sigma)
    }
}
";
    let (n_bym, e_bym) = (1000_usize, 4000_usize);
    let node1: Vec<usize> = (0..e_bym).map(|e| e % n_bym).collect();
    let node2: Vec<usize> = (0..e_bym)
        .map(|e| (e + 1 + (e / n_bym) * 7) % n_bym)
        .collect();
    let y_bym: Vec<f64> = (0..n_bym).map(|i| ((i as f64) * 0.19).sin()).collect();
    let bym_data = json!({ "N": n_bym, "E": e_bym, "node1": node1, "node2": node2, "y": y_bym });

    let bym_sess = NativeCascadeSession::open_num_source(
        bym2_src,
        Some("bym2_like"),
        &bym_data,
        CascadeRegime::FullNative,
    )
    .expect("open bym2_like");
    let bym_mg = bym_sess.model_graph().expect("bym2 ModelGraph");
    let bym_cd = bym_mg.compile_density().expect("bym2 compiled density");
    let bym_q: Vec<f64> = (0..bym_sess.unc_dim())
        .map(|i| 0.05 * ((i as f64) * 0.23).cos())
        .collect();
    let mut bym_g_cd = vec![0.0; bym_q.len()];
    let bym_lp_cd = bym_cd.log_density_grad(&bym_q, &mut bym_g_cd, &mut sc);
    let mut bym_g_post = vec![0.0; bym_q.len()];
    let Outcome::Finite(bym_lp_post) = bym_sess
        .posterior()
        .evaluator()
        .value_grad(&bym_q, &mut bym_g_post)
    else {
        panic!("bym2 posterior eval failed");
    };
    assert!((bym_lp_cd - bym_lp_post).abs() < 1e-9);
    for (i, (&a, &b)) in bym_g_cd.iter().zip(&bym_g_post).enumerate() {
        assert!((a - b).abs() < 1e-8, "bym2 grad[{i}] mismatch: {a} vs {b}");
    }

    // 4. Deterministic draws on a representative plated/indexed model (N=400, P=6).
    let n_draw = 400_usize;
    let p_draw = 6_usize;
    let x_draw: Vec<Vec<f64>> = (0..n_draw)
        .map(|i| {
            (0..p_draw)
                .map(|j| (((i * 5 + j * 11) as f64) * 0.21).sin())
                .collect()
        })
        .collect();
    let y_draw: Vec<f64> = (0..n_draw)
        .map(|i| 0.3 + ((i as f64) * 0.13).cos() * 0.5)
        .collect();
    let draw_data = json!({ "N": n_draw, "P": p_draw, "X": x_draw, "y": y_draw });
    let draw_sess = NativeCascadeSession::open_num_source(
        diamonds_src,
        Some("diamonds_like"),
        &draw_data,
        CascadeRegime::FullNative,
    )
    .expect("open diamonds_draw");
    let cfg = NativeRunConfig {
        seed: 42,
        max_evals: 20_000,
        n_chains: 1,
        draws_per_chain: 40,
        threads: Some(1),
        ..NativeRunConfig::default()
    };
    let run_a = draw_sess.run(&cfg).expect("run diamonds_draw a");
    let run_b = draw_sess.run(&cfg).expect("run diamonds_draw b");
    assert!(run_a.bench.completed);
    assert_eq!(run_a.bench.draws_unconstrained.len(), 40);
    let flat_a: Vec<f64> = run_a
        .bench
        .draws_unconstrained
        .iter()
        .flatten()
        .copied()
        .collect();
    let flat_b: Vec<f64> = run_b
        .bench
        .draws_unconstrained
        .iter()
        .flatten()
        .copied()
        .collect();
    assert_eq!(
        fnv1a_f64_slice(&flat_a),
        fnv1a_f64_slice(&flat_b),
        "deterministic Cascade draws must be bit-identical across runs"
    );
}

#[test]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn pdb_diamonds_native_eliminates_24_schur_coords_with_exact_parity() {
    use numenomics_ir::graph::FactorKind;
    use numenomics_ir::{DensityAuditProvenance, DensityScratch, LiftLevel};
    use numenomics_model::{Outcome, Posterior};

    let src = r"
model diamonds[N, Kc](
    Xc: real[N, Kc],
    Y: real[N]
) {
    b: real[Kc] ~ normal(0, 1)
    Intercept ~ student_t(3, 8, 10)
    sigma: positive ~ half_student_t(3, 10)
    mu = Intercept + Xc @ b
    plate i in N {
        observe Y[i] ~ normal(mu[i], sigma)
    }
}
";
    let (n, kc) = (400_usize, 24_usize);
    let mut xc: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            let base = ((i as f64) * 0.13).sin();
            (0..kc)
                .map(|j| {
                    let t = ((i * (j + 3) + j * 17) as f64) * 0.13;
                    let indep = t.sin() + 0.3 * (t * 0.7).cos();
                    // Introduce realistic collinearity matching `pdb_diamonds` polynomial terms.
                    if j < 6 {
                        0.92 * base + 0.08 * indep
                    } else {
                        indep
                    }
                })
                .collect()
        })
        .collect();
    // Center each column of Xc like `brms::make_standata` in `pdb_diamonds`.
    for j in 0..kc {
        let mean = xc.iter().map(|row| row[j]).sum::<f64>() / (n as f64);
        for row in &mut xc {
            row[j] -= mean;
        }
    }
    let b_true: Vec<f64> = (0..kc).map(|j| 0.35 * ((j as f64) * 0.41).cos()).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let lin: f64 = xc[i].iter().zip(&b_true).map(|(x, b)| x * b).sum();
            let noise = 0.2 * ((i as f64) * 1.37).sin();
            7.8 + lin + noise
        })
        .collect();
    let data = json!({ "N": n, "Kc": kc, "Xc": xc, "Y": y });

    let native = NativeCascadeSession::open_num_source(
        src,
        Some("diamonds"),
        &data,
        CascadeRegime::FullNative,
    )
    .expect("open diamonds native");
    let mg = native.model_graph().expect("diamonds ModelGraph");

    // 1. Structural & certification invariants: L2, DirectFromGraph, 1 hoisted LinearGaussian,
    //    0 opaque leaves, disjoint 24 eliminated / 2 core slots covering 0..26.
    assert_eq!(mg.dim, kc + 2);
    assert_eq!(mg.lift_level, LiftLevel::L2);
    assert!(!mg.graph.has_opaque());
    assert_eq!(
        mg.density_audit_provenance(false),
        DensityAuditProvenance::DirectFromGraph
    );
    assert_eq!(mg.hoisted_linear_predictors, 1);
    let n_lg = mg
        .graph
        .factors()
        .iter()
        .filter(|f| matches!(f.kind, FactorKind::LinearGaussian(_)))
        .count();
    assert_eq!(n_lg, 1, "expected 1 hoisted LinearGaussian factor");
    assert_eq!(mg.schur_blocks.len(), 1);
    let blk = &mg.schur_blocks[0];
    assert_eq!(blk.elim_coords.len(), kc);
    assert_eq!(blk.core_coords.len(), 2);
    assert!(blk.sparse_prec_exprs.is_some());
    for &c in &blk.elim_coords {
        assert!(
            !blk.core_coords.contains(&c),
            "elim and core slots must be strictly disjoint"
        );
    }

    // 2. Exact log-density and gradient parity (< 1e-12 relative) between compiled graph
    //    and `ReducedPosterior`.
    let cd = mg.compile_density().expect("compile diamonds density");
    let mut sc = DensityScratch::default();
    let q: Vec<f64> = (0..kc + 2)
        .map(|i| match i {
            24 => 7.75,
            25 => -1.5,
            _ => 0.1 * ((i as f64) * 0.29).sin(),
        })
        .collect();
    let mut g_cd = vec![0.0; kc + 2];
    let lp_cd = cd.log_density_grad(&q, &mut g_cd, &mut sc);
    let mut g_post = vec![0.0; kc + 2];
    let Outcome::Finite(lp_post) = native.posterior().evaluator().value_grad(&q, &mut g_post)
    else {
        panic!("posterior eval failed");
    };
    assert!(
        (lp_cd - lp_post).abs() < 1e-12 * (1.0 + lp_post.abs()),
        "logp mismatch: cd={lp_cd} post={lp_post}"
    );
    for (i, (&a, &b)) in g_cd.iter().zip(&g_post).enumerate() {
        assert!(
            (a - b).abs() < 1e-11 * (1.0 + b.abs()),
            "grad[{i}] mismatch: cd={a} post={b}"
        );
    }

    // 3. Sampling: Stage-0 exact collapse eliminates all 24 coordinates, slashes evaluations
    //    vs black-box, maintains R-hat < 1.05 & 0 divergences, and matches posterior moments.
    let cfg = NativeRunConfig {
        seed: 7,
        n_chains: 4,
        draws_per_chain: 300,
        threads: Some(2),
        ..NativeRunConfig::default()
    };
    let nat_res = native.run(&cfg).expect("run diamonds native");
    assert!(nat_res.bench.completed);
    assert_eq!(nat_res.bench.n_divergences, 0);
    assert_eq!(nat_res.worker_diagnostics["whitebox_active"], json!(true));
    assert_eq!(
        nat_res.worker_diagnostics["compiled_density_active"],
        json!(true)
    );
    assert_eq!(
        nat_res.worker_diagnostics["whitebox_schur_eliminated"],
        json!(kc)
    );

    let bb = NativeCascadeSession::open_num_source(
        src,
        Some("diamonds"),
        &data,
        CascadeRegime::BlackBox,
    )
    .expect("open diamonds blackbox");
    let bb_res = bb.run(&cfg).expect("run diamonds blackbox");
    assert!(bb_res.bench.completed);
    assert!(
        nat_res.bench.n_evals * 2 < bb_res.bench.n_evals,
        "native collapsed evals ({}) should be < half of blackbox ({})",
        nat_res.bench.n_evals,
        bb_res.bench.n_evals
    );

    for col in 0..(kc + 2) {
        let per_chain: Vec<Vec<f64>> = nat_res
            .chains_constrained
            .iter()
            .map(|ch| ch.iter().map(|d| d[col]).collect())
            .collect();
        let refs: Vec<&[f64]> = per_chain.iter().map(Vec::as_slice).collect();
        let rhat = numenomics_diag::rhat::rank_split_rhat(&refs).value;
        assert!(
            rhat < 1.05,
            "param {} ({}): R-hat {rhat:.4} >= 1.05",
            col,
            nat_res.bench.param_names[col]
        );

        let nat_vals: Vec<f64> = nat_res
            .bench
            .draws_constrained
            .iter()
            .map(|d| d[col])
            .collect();
        let bb_vals: Vec<f64> = bb_res
            .bench
            .draws_constrained
            .iter()
            .map(|d| d[col])
            .collect();
        let mean_n = nat_vals.iter().sum::<f64>() / (nat_vals.len() as f64);
        let mean_b = bb_vals.iter().sum::<f64>() / (bb_vals.len() as f64);
        let sd_n = (nat_vals.iter().map(|x| (x - mean_n).powi(2)).sum::<f64>()
            / ((nat_vals.len() - 1) as f64))
            .sqrt();
        let sd_b = (bb_vals.iter().map(|x| (x - mean_b).powi(2)).sum::<f64>()
            / ((bb_vals.len() - 1) as f64))
            .sqrt();
        assert!(
            (mean_n - mean_b).abs() < 0.30 * sd_b.max(1e-4),
            "param {} mean mismatch: native={mean_n:.5} vs bb={mean_b:.5} (sd={sd_b:.5})",
            nat_res.bench.param_names[col]
        );
        assert!(
            (sd_n - sd_b).abs() < 0.30 * sd_b.max(1e-4),
            "param {} sd mismatch: native={sd_n:.5} vs bb={sd_b:.5}",
            nat_res.bench.param_names[col]
        );
    }
}

#[test]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn negative_control_inconsistent_residual_density_and_overlapping_slots_fail_closed() {
    use numenomics_cascade::cascade::engine::schur::SchurCollapseSpec;
    use numenomics_cascade::cascade::engine::{CascadeConfig, run_cascade_with_model};
    use numenomics_cascade::target::FnTarget;
    use numenomics_ir::{DensityAuditProvenance, LiftLevel};
    use numenomics_model::{Outcome, Posterior};

    // 1. Overlapping or duplicate eliminated/core coordinate slots must be rejected fail-closed.
    assert!(
        SchurCollapseSpec::new(
            6,
            vec![0, 1, 2, 3],
            vec![3, 4, 5], // overlaps on slot 3
            vec![(0, 0), (1, 1), (2, 2), (3, 3)],
            vec![0, 0, 0, 0],
            1,
            vec![1],
            1,
            0,
        )
        .is_none(),
        "overlapping elim/core slots must fail closed"
    );
    assert!(
        SchurCollapseSpec::new(
            6,
            vec![0, 1, 1, 2], // duplicate eliminated slot
            vec![3, 4, 5],
            vec![(0, 0), (1, 1), (2, 2), (3, 3)],
            vec![0, 0, 0, 0],
            1,
            vec![1],
            1,
            0,
        )
        .is_none(),
        "duplicate elim slots must fail closed"
    );

    // 2. Inconsistent residual density under `require_certified_lift = true` must fail closed:
    //    Stage-0 / Layer-2 Schur must never activate when the oracle contradicts `ModelGraph`.
    let src = r"
model diamonds_neg[N, Kc](Xc: real[N, Kc], Y: real[N]) {
    b: real[Kc] ~ normal(0, 1)
    Intercept ~ student_t(3, 8, 10)
    sigma: positive ~ half_student_t(3, 10)
    mu = Intercept + Xc @ b
    plate i in N {
        observe Y[i] ~ normal(mu[i], sigma)
    }
}
";
    let (n, kc) = (60_usize, 6_usize);
    let xc: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            (0..kc)
                .map(|j| (((i * (j + 2) + j * 5) as f64) * 0.21).sin())
                .collect()
        })
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 7.8 + 0.2 * ((i as f64) * 0.3).cos())
        .collect();
    let data = json!({ "N": n, "Kc": kc, "Xc": xc, "Y": y });
    let sess = NativeCascadeSession::open_num_source(
        src,
        Some("diamonds_neg"),
        &data,
        CascadeRegime::FullNative,
    )
    .expect("open diamonds_neg");
    let mg = sess.model_graph().expect("ModelGraph");
    assert_eq!(mg.lift_level, LiftLevel::L2);
    assert_eq!(
        mg.density_audit_provenance(false),
        DensityAuditProvenance::DirectFromGraph
    );

    let post_a = std::sync::Arc::clone(sess.posterior());
    let post_b = std::sync::Arc::clone(sess.posterior());
    let dim = sess.reduced_dim();
    // Perturb the oracle residual density with an extra quadratic term on core coord `Intercept`
    // (`-0.5 * (x[kc] - 2.0)^2`) so it disagrees with `mg.graph`.
    let perturbed_target = FnTarget::new(
        dim,
        move |x: &[f64]| {
            let mut g = vec![0.0; dim];
            match post_a.evaluator().value_grad(x, &mut g) {
                Outcome::Finite(lp) => lp - 0.5 * (x[kc] - 2.0).powi(2),
                _ => f64::NEG_INFINITY,
            }
        },
        move |x: &[f64], g: &mut [f64]| {
            if let Outcome::Finite(lp) = post_b.evaluator().value_grad(x, g) {
                g[kc] -= x[kc] - 2.0;
                lp - 0.5 * (x[kc] - 2.0).powi(2)
            } else {
                g.fill(0.0);
                f64::NEG_INFINITY
            }
        },
    );
    let cfg = CascadeConfig {
        seed: 11,
        n_chains: 2,
        draws_per_chain: 40,
        parallel_chains: false,
        require_certified_lift: true,
        ..CascadeConfig::default()
    };
    let out = run_cascade_with_model(&perturbed_target, Some(mg), &cfg);
    assert!(!out.abstained, "fail-closed fallback should still sample");
    assert!(
        !out.diagnostics.compiled_density_active,
        "inconsistent residual density must not activate compiled density"
    );
    assert!(
        !out.diagnostics.whitebox_active,
        "inconsistent residual density must not activate whitebox transforms"
    );
    assert_eq!(
        out.diagnostics.whitebox_schur_eliminated, 0,
        "inconsistent residual density must not eliminate any Schur coordinates"
    );

    // 3. Unsupported distribution modifier (`| trunc`) still degrades to L1 / Unverified
    //    and stays fail-closed under `require_certified_lift = true`.
    let trunc_src = r"
model diamonds_trunc[N, Kc](Xc: real[N, Kc], Y: real[N]) {
    b: real[Kc] ~ normal(0, 1)
    Intercept ~ student_t(3, 8, 10)
    sigma: positive ~ normal(0, 10) | trunc(0.01, 50.0)
    mu = Intercept + Xc @ b
    plate i in N {
        observe Y[i] ~ normal(mu[i], sigma)
    }
}
";
    let trunc_sess = NativeCascadeSession::open_num_source(
        trunc_src,
        Some("diamonds_trunc"),
        &data,
        CascadeRegime::FullNative,
    )
    .expect("open diamonds_trunc");
    let trunc_mg = trunc_sess.model_graph().expect("trunc ModelGraph");
    assert_eq!(trunc_mg.lift_level, LiftLevel::L1);
    assert_eq!(
        trunc_mg.density_audit_provenance(false),
        DensityAuditProvenance::Unverified
    );
    assert!(trunc_mg.compile_density().is_err());
}

#[test]
#[allow(clippy::too_many_lines, clippy::similar_names)]
fn v090_rank5_eight_schools_centered_and_noncentered_exact_log_z_and_100k_draws() {
    use numenomics_diag::rhat::rank_split_rhat_and_bulk_ess;

    const EIGHT_SCHOOLS_LOG_Z_REF: f64 = -31.311_347_352_292_785;
    let data = eight_schools_data();

    let sess_c = NativeCascadeSession::open_num_source(
        EIGHT_SCHOOLS_CENTERED_NUM,
        None,
        &data,
        CascadeRegime::FullNative,
    )
    .expect("open centered");
    let sess_nc = NativeCascadeSession::open_num_source(
        EIGHT_SCHOOLS_NONCENTERED_NUM,
        None,
        &data,
        CascadeRegime::FullNative,
    )
    .expect("open noncentered");

    let cfg = NativeRunConfig {
        seed: 2026,
        n_chains: 4,
        draws_per_chain: 25_000, // 100,000 draws total!
        with_evidence: true,
        ..NativeRunConfig::default()
    };

    let res_c = sess_c.run(&cfg).expect("run centered 100k");
    let res_nc = sess_nc.run(&cfg).expect("run noncentered 100k");

    for (label, res) in [("centered", &res_c), ("noncentered", &res_nc)] {
        assert!(res.bench.completed, "{label} did not complete");
        assert_eq!(res.bench.route, "SqueezeRejection1D", "{label} route");
        assert_eq!(res.bench.n_divergences, 0, "{label} divergences");
        assert_eq!(res.bench.reduced_dim, 2, "{label} reduced_dim");
        assert_eq!(res.bench.n_chains, 4);
        assert_eq!(res.bench.n_draws, 25_000);
        let lz = res.bench.log_z.expect("exact log_z");
        let lb = res.bench.log_z_lb.expect("certified log_z_lb");
        let ub = res.bench.log_z_ub.expect("certified log_z_ub");
        assert!(
            (lz - EIGHT_SCHOOLS_LOG_Z_REF).abs() <= 1e-13,
            "{label}: log_z={lz:.16} vs ref={EIGHT_SCHOOLS_LOG_Z_REF:.16}"
        );
        assert!(
            lb <= EIGHT_SCHOOLS_LOG_Z_REF && EIGHT_SCHOOLS_LOG_Z_REF <= ub,
            "{label}: zero-slack violation [{lb:.16}, {ub:.16}]"
        );
        assert!(lb <= lz && lz <= ub);
        let expected_se = 0.5 * (ub - lb);
        assert!(
            (res.bench.log_z_se.expect("honest log_z_se") - expected_se).abs() < 1e-15
                && expected_se > 0.0
                && expected_se < 0.01,
            "{label}: expected honest half-width log_z_se={expected_se:.6e}, got {:?}",
            res.bench.log_z_se
        );
        assert_eq!(
            res.worker_diagnostics["squeeze_rejection_active"],
            json!(true)
        );
        assert_eq!(res.worker_diagnostics["log_z"], json!(lz));
        assert_eq!(res.worker_diagnostics["log_z_lb"], json!(lb));
        assert_eq!(res.worker_diagnostics["log_z_ub"], json!(ub));
        eprintln!(
            "Native {label} 100k: wall={:.2} ms (recon={:.2} ms), evals={}, log_z={lz:.15}, enclosure=[{lb:.12}, {ub:.12}]",
            res.bench.wall_time_s * 1000.0,
            res.bench.reconstruct_s * 1000.0,
            res.bench.n_evals,
        );
    }

    // Centered == non-centered exact log_z and enclosure bounds bit-for-bit!
    assert_eq!(
        res_c.bench.log_z.unwrap().to_bits(),
        res_nc.bench.log_z.unwrap().to_bits()
    );
    assert_eq!(
        res_c.bench.log_z_lb.unwrap().to_bits(),
        res_nc.bench.log_z_lb.unwrap().to_bits()
    );
    assert_eq!(
        res_c.bench.log_z_ub.unwrap().to_bits(),
        res_nc.bench.log_z_ub.unwrap().to_bits()
    );

    // Check ESS ~= N (100,000), R-hat < 1.005, and centered vs non-centered moment parity
    // across mu, tau, and all 8 school effects theta.1..theta.8!
    let col_chains = |res: &numenomics_engine::NativeRunResult, name: &str| -> Vec<Vec<f64>> {
        let idx = res
            .bench
            .param_names
            .iter()
            .position(|n| n == name)
            .unwrap_or_else(|| panic!("missing param {name}"));
        res.chains_constrained
            .iter()
            .map(|ch| ch.iter().map(|d| d[idx]).collect())
            .collect()
    };

    for pname in [
        "mu", "tau", "theta.1", "theta.2", "theta.3", "theta.4", "theta.5", "theta.6", "theta.7",
        "theta.8",
    ] {
        let ch_c = col_chains(&res_c, pname);
        let ch_nc = col_chains(&res_nc, pname);
        let refs_c: Vec<&[f64]> = ch_c.iter().map(Vec::as_slice).collect();
        let refs_nc: Vec<&[f64]> = ch_nc.iter().map(Vec::as_slice).collect();
        let (rh_c, ess_c) = rank_split_rhat_and_bulk_ess(&refs_c);
        let (rh_nc, ess_nc) = rank_split_rhat_and_bulk_ess(&refs_nc);
        assert!(rh_c.value < 1.005, "centered {pname} R-hat={}", rh_c.value);
        assert!(
            rh_nc.value < 1.005,
            "noncentered {pname} R-hat={}",
            rh_nc.value
        );
        assert!(
            ess_c > 90_000.0,
            "centered {pname} ESS={ess_c:.1} should be ~= 100,000"
        );
        assert!(
            ess_nc > 90_000.0,
            "noncentered {pname} ESS={ess_nc:.1} should be ~= 100,000"
        );

        let mean_c: f64 = ch_c.iter().flatten().sum::<f64>() / 100_000.0;
        let mean_nc: f64 = ch_nc.iter().flatten().sum::<f64>() / 100_000.0;
        assert!(
            (mean_c - mean_nc).abs() < 0.15,
            "{pname} centered mean ({mean_c:.4}) vs noncentered mean ({mean_nc:.4})"
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn v090_rank5_general_structural_detection_and_negative_controls() {
    use numenomics_cascade::cascade::engine::CascadeKernel;

    // 1. Arbitrary renamed 1D fixed-mu collapsed core (`reduced_dim == 1`) with HalfStudentT(3, 2).
    let fixed_mu_src = r"
model widget_fixed_scale[G](obs: real[G], se: positive[G]) {
    s_grp: positive ~ half_student_t(3.0, 2.0)
    plate g in G {
        eff[g] ~ normal(1.5, s_grp)
        observe obs[g] ~ normal(eff[g], se[g])
    }
}
";
    let fixed_data = json!({
        "G": 5,
        "obs": [3.0, -1.0, 2.5, 0.5, 4.0],
        "se": [1.0, 1.5, 0.8, 2.0, 1.2],
    });
    let sess_1d = NativeCascadeSession::open_num_source(
        fixed_mu_src,
        None,
        &fixed_data,
        CascadeRegime::FullNative,
    )
    .expect("open widget_fixed_scale");
    assert_eq!(sess_1d.reduced_dim(), 1);
    let res_1d = sess_1d
        .run(&NativeRunConfig {
            seed: 5,
            n_chains: 2,
            draws_per_chain: 500,
            with_evidence: true,
            ..NativeRunConfig::default()
        })
        .expect("run 1D fixed-mu");
    assert_eq!(res_1d.bench.route, "SqueezeRejection1D");
    assert_eq!(res_1d.bench.n_divergences, 0);
    let lz_1d = res_1d.bench.log_z.expect("1D exact log_z");
    assert!(res_1d.bench.log_z_lb.unwrap() <= lz_1d && lz_1d <= res_1d.bench.log_z_ub.unwrap());

    // 2. Arbitrary multi-observation grouped hierarchy (`IndexedMap`) with non-zero m0 and HalfNormal.
    let multi_obs_src = r"
model clinics_multi_obs[C, N](clinic: index[C][N], y: real[N]) {
    grand ~ normal(2.0, 3.0)
    between_sd: positive ~ half_normal(4.0)
    plate c in C {
        alpha[c] ~ normal(grand, between_sd)
    }
    plate i in N {
        observe y[i] ~ normal(alpha[clinic[i]], 1.5)
    }
}
";
    let multi_data = json!({
        "C": 3,
        "N": 7,
        "clinic": [0, 0, 0, 1, 1, 2, 2],
        "y": [1.0, 2.0, 3.0, -1.0, 0.5, 5.0, 6.0],
    });
    let sess_mo = NativeCascadeSession::open_num_source(
        multi_obs_src,
        None,
        &multi_data,
        CascadeRegime::FullNative,
    )
    .expect("open clinics_multi_obs");
    let res_mo = sess_mo
        .run(&NativeRunConfig {
            seed: 9,
            n_chains: 2,
            draws_per_chain: 500,
            with_evidence: true,
            ..NativeRunConfig::default()
        })
        .expect("run multi-obs");
    assert_eq!(res_mo.bench.route, "SqueezeRejection1D");
    assert_eq!(res_mo.bench.n_divergences, 0);
    let lz_mo = res_mo.bench.log_z.expect("multi-obs exact log_z");
    assert!(res_mo.bench.log_z_lb.unwrap() <= lz_mo && lz_mo <= res_mo.bench.log_z_ub.unwrap());

    // 3. Negative control: improper flat prior on tau -> MUST NOT activate SqueezeRejection1D
    //    and MUST NOT report exact log_z!
    let improper_src = r"
model improper_tau_hierarchy[J](y: real[J], sigma: positive[J]) {
    mu ~ normal(0.0, 5.0)
    tau: positive ~ flat()
    plate g in J {
        theta[g] ~ normal(mu, tau)
        observe y[g] ~ normal(theta[g], sigma[g])
    }
}
";
    let sess_imp = NativeCascadeSession::open_num_source(
        improper_src,
        None,
        &eight_schools_data(),
        CascadeRegime::FullNative,
    )
    .expect("open improper");
    assert_eq!(sess_imp.provenance(), NormalizationProvenance::Unknown);
    assert!(
        sess_imp.posterior().extract_collapsed_core_1d().is_none(),
        "improper flat prior must fail closed and never extract 1D collapsed core"
    );

    // 4. Negative control: BlackBox regime MUST NOT activate SqueezeRejection1D.
    let sess_bb = NativeCascadeSession::open_num_source(
        EIGHT_SCHOOLS_CENTERED_NUM,
        None,
        &eight_schools_data(),
        CascadeRegime::BlackBox,
    )
    .expect("open blackbox");
    assert!(sess_bb.posterior().extract_collapsed_core_1d().is_none());

    // 5. Negative control: explicit force_kernel = AdaptiveWalnuts bypasses SqueezeRejection1D.
    let sess_c = NativeCascadeSession::open_num_source(
        EIGHT_SCHOOLS_CENTERED_NUM,
        None,
        &eight_schools_data(),
        CascadeRegime::FullNative,
    )
    .expect("open centered");
    let res_forced = sess_c
        .run(&NativeRunConfig {
            seed: 7,
            max_evals: 8_000,
            n_chains: 2,
            draws_per_chain: 50,
            force_kernel: Some(CascadeKernel::AdaptiveWalnuts),
            ..NativeRunConfig::default()
        })
        .expect("run forced AdaptiveWalnuts");
    assert_ne!(res_forced.bench.route, "SqueezeRejection1D");

    // 6. B4 regression: 0-D exact elimination must NOT emit zero-width uncertified [lb, ub].
    let sess_0d = NativeCascadeSession::open_num_source(
        EXACT_ZERO_DIM_NUM,
        None,
        &eight_schools_data(),
        CascadeRegime::FullNative,
    )
    .expect("open 0d");
    let res_0d = sess_0d
        .run(&NativeRunConfig {
            seed: 3,
            n_chains: 2,
            draws_per_chain: 20,
            with_evidence: true,
            ..NativeRunConfig::default()
        })
        .expect("run 0d");
    assert!(res_0d.bench.log_z.is_some());
    assert!(
        res_0d.bench.log_z_lb.is_none() && res_0d.bench.log_z_ub.is_none(),
        "0-D point log_z must not fabricate zero-width outward bounds"
    );
    assert!(res_0d.worker_diagnostics.get("log_z_lb").is_none());
    assert!(res_0d.worker_diagnostics.get("log_z_ub").is_none());

    // 7. SF2 & SF3 regression: tight max_evals falls back cleanly with an explicit note
    //    (never silently swallowed and never exceeding max_evals!).
    let res_tight = sess_c
        .run(&NativeRunConfig {
            seed: 7,
            max_evals: 200,
            n_chains: 2,
            draws_per_chain: 20,
            ..NativeRunConfig::default()
        })
        .expect("run tight budget");
    assert_ne!(res_tight.bench.route, "SqueezeRejection1D");
    let notes_arr = res_tight.worker_diagnostics["notes"]
        .as_array()
        .expect("notes array");
    assert!(
        notes_arr.iter().any(|v| v
            .as_str()
            .is_some_and(|s| s.contains("squeeze rejection failed closed"))),
        "fallback reason must be recorded in diagnostics notes, got {notes_arr:?}"
    );
}

#[test]
fn native_cascade_session_fast_modes_optimize_laplace_pathfinder() {
    use numenomics_engine::{LaplaceConfig, OptimizeConfig, PathfinderModeConfig};

    let norm_src = r"
model norm_fast[N](y: real[N]) {
    mu: real ~ normal(0, 2)
    plate i in N {
        observe y[i] ~ normal(mu, 1)
    }
    emit mu2 = mu * mu
}
";
    let norm_data = json!({ "N": 4, "y": [2.0, 3.0, 2.5, 3.5] });
    let sess = NativeCascadeSession::open_num_source(
        norm_src,
        None,
        &norm_data,
        CascadeRegime::FullNative,
    )
    .expect("open norm_fast");

    let opt = sess
        .optimize(&OptimizeConfig::default(), true)
        .expect("optimize");
    assert!(opt.converged);
    assert!(opt.grad_norm < 1e-6);
    let mu_idx = opt.param_names.iter().position(|n| n == "mu").unwrap();
    assert!((opt.mode_constrained[mu_idx] - 11.0 / 4.25).abs() < 1e-7);

    let lap = sess
        .laplace(&LaplaceConfig {
            n_draws: 500,
            seed: 42,
            ..LaplaceConfig::default()
        })
        .expect("laplace");
    assert!(lap.converged);
    assert!(lap.laplace_log_z.expect("exact norm log_z").is_finite());
    assert!(lap.log_det_cov.is_finite());
    assert!(!lap.hessian_regularized);
    assert_ne!(lap.hessian_method, "");
    assert_eq!(lap.draws_constrained.len(), 500);

    let pf = sess
        .pathfinder(&PathfinderModeConfig {
            n_paths: 4,
            n_draws: 500,
            seed: 42,
            ..PathfinderModeConfig::default()
        })
        .expect("pathfinder");
    assert!(pf.pareto_k.is_finite());
    assert_eq!(pf.draws_constrained.len(), 500);

    // Pass 4 hierarchical model via NativeCascadeSession fast modes
    let h_sess = NativeCascadeSession::open_num_source(
        EIGHT_SCHOOLS_CENTERED_NUM,
        None,
        &eight_schools_data(),
        CascadeRegime::FullNative,
    )
    .expect("open eight schools");
    let h_lap = h_sess
        .laplace(&LaplaceConfig {
            n_draws: 200,
            seed: 7,
            ..LaplaceConfig::default()
        })
        .expect("hier laplace");
    assert_eq!(h_lap.draws_constrained.len(), 200);
    assert!(h_lap.param_names.iter().any(|n| n == "theta.1"));
    assert!(h_lap.laplace_log_z.expect("exact norm log_z").is_finite());

    let h_pf = h_sess
        .pathfinder(&PathfinderModeConfig {
            n_paths: 4,
            n_draws: 200,
            seed: 7,
            ..PathfinderModeConfig::default()
        })
        .expect("hier pathfinder");
    assert_eq!(h_pf.draws_constrained.len(), 200);
    assert!(h_pf.param_names.iter().any(|n| n == "theta.1"));
    assert!(h_pf.pareto_k.is_finite());
}

#[test]
#[allow(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::many_single_char_names
)]
fn probit_potential_and_scan_all_sv_activate_compiled_density_in_native_cascade() {
    // 1. Probit potential (`normal_cdf` + `select`) must compile cleanly to L2 `CompiledDensity`
    //    and certify `compiled_density_active = true` in `NativeCascadeSession`.
    let probit_src = r"
model probit_cascade_l2[N, P](X: real[N, P], y: real[N]) {
    weights: real[P] ~ normal(0.0, 2.0)
    eta = X @ weights
    plate n in N {
        z = eta[n]
        nz = -z
        iz2 = 1.0 / (z * z)
        lp_pos = select(
            z >= -20.0,
            log(normal_cdf(z)),
            -0.5 * z * z - log(-z) - 0.9189385332046727
                + log1p(-1.0 * iz2 + 2.5 * iz2 * iz2)
        )
        lp_neg = select(
            nz >= -20.0,
            log(normal_cdf(nz)),
            -0.5 * nz * nz - log(-nz) - 0.9189385332046727
                + log1p(-1.0 * iz2 + 2.5 * iz2 * iz2)
        )
        potential(weights) += y[n] * lp_pos + (1.0 - y[n]) * lp_neg
    }
}
";
    let n = 30usize;
    let p = 4usize;
    let x: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            (0..p)
                .map(|j| {
                    if j + 1 == p {
                        1.0
                    } else {
                        ((i as f64) * 0.37 + (j as f64) * 0.91).sin()
                    }
                })
                .collect()
        })
        .collect();
    let y: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { 1.0 } else { 0.0 }).collect();
    let probit_data = json!({ "N": n, "P": p, "X": x, "y": y });

    let probit_sess = NativeCascadeSession::open_num_source(
        probit_src,
        None,
        &probit_data,
        CascadeRegime::FullNative,
    )
    .expect("open probit_cascade_l2");
    let probit_mg = probit_sess.model_graph().expect("probit ModelGraph");
    assert_eq!(probit_mg.lift_level, numenomics_ir::LiftLevel::L2);
    assert!(!probit_mg.graph.has_opaque());
    assert!(probit_mg.compile_density().is_ok());
    let probit_res = probit_sess
        .run(&NativeRunConfig {
            seed: 11,
            n_chains: 2,
            draws_per_chain: 80,
            threads: Some(1),
            ..NativeRunConfig::default()
        })
        .expect("run probit cascade");
    assert!(probit_res.bench.completed);
    assert_eq!(probit_res.bench.n_divergences, 0);
    assert_eq!(
        probit_res.worker_diagnostics.get("compiled_density_active"),
        Some(&serde_json::Value::Bool(true)),
        "probit potential must run on certified CompiledDensity: {}",
        probit_res.worker_diagnostics
    );

    // 2. Stationary AR(1) stochastic volatility with `scan_all` (`T = 40`) must compile to L2
    //    `CompiledDensity` AND keep `sv_tridiag_transport` active.
    let sv_src = r"
model sv_cascade_l2[seq T](y: real[T]) {
    mu ~ normal(0, 2)
    phi_unit: unit ~ beta(18, 2)
    sigma: positive ~ exponential(2)
    h_std: real[T] ~ normal(0, 1)
    phi = 2 * phi_unit - 1
    h0 = mu + h_std[0] * sigma / sqrt(4 * phi_unit * (1 - phi_unit))
    h = scan_all t in T init h0 with |prev| {
        select(t == 0, h0, mu + phi * (prev - mu) + h_std[t] * sigma)
    }
    plate t in T {
        observe y[t] ~ normal(0, exp(0.5 * h[t]))
    }
}
";
    let t = 40usize;
    let sv_y: Vec<f64> = (0..t).map(|i| ((i as f64) * 0.41).sin() * 1.1).collect();
    let sv_data = json!({ "T": t, "y": sv_y });
    let sv_sess =
        NativeCascadeSession::open_num_source(sv_src, None, &sv_data, CascadeRegime::FullNative)
            .expect("open sv_cascade_l2");
    let sv_mg = sv_sess.model_graph().expect("sv ModelGraph");
    assert_eq!(sv_mg.lift_level, numenomics_ir::LiftLevel::L2);
    assert!(!sv_mg.graph.has_opaque());
    assert!(sv_mg.sv_tridiag_transport.is_some());
    assert!(sv_mg.compile_density().is_ok());
    let sv_res = sv_sess
        .run(&NativeRunConfig {
            seed: 13,
            n_chains: 2,
            draws_per_chain: 80,
            threads: Some(1),
            ..NativeRunConfig::default()
        })
        .expect("run sv cascade");
    assert!(sv_res.bench.completed);
    assert_eq!(sv_res.bench.n_divergences, 0);
    assert_eq!(
        sv_res.worker_diagnostics.get("compiled_density_active"),
        Some(&serde_json::Value::Bool(true)),
        "SV scan_all must run on certified CompiledDensity: {}",
        sv_res.worker_diagnostics
    );
    assert_eq!(
        sv_res
            .worker_diagnostics
            .get("whitebox_sv_transport_active"),
        Some(&serde_json::Value::Bool(true)),
        "SV scan_all must keep sv_tridiag_transport active: {}",
        sv_res.worker_diagnostics
    );
}

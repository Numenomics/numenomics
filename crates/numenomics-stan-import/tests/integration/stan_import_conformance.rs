//! Migration conformance tests for Stan/`brms` and `PyMC` → canonical `ModelGraph` v2 IR & `.num`.

use crate::common::{assert_compiled_parity, assert_same_density, import, log_density, refused};
use numenomics_model::Evidence;
use numenomics_passes::{BoundData, CompileOptions, compile_plan, verify_certificate};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_stan_import::{
    StanImportError, import_stan, sanitize_model_name, sanitize_module_path,
};
use numenomics_syntax::{ModuleRegistry, compile_source, format_source};
use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::path::PathBuf;
use std::process::Command;

const SCHOOLS_NUM: &str = r"
module demo.schools

model schools[School, Obs](school: index[School][Obs], y: real[Obs]) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(5)
    sigma: positive ~ exponential(1)
    plate g in School {
        alpha[g] ~ normal(mu, tau)
    }
    plate i in Obs {
        observe y[i] ~ normal(alpha[school[i]], sigma)
    }
    emit school_mean = alpha
}
";

const SCHOOLS_STAN_VECTORIZED: &str = r"
data {
  int<lower=1> School;
  int<lower=1> Obs;
  array[Obs] int<lower=1, upper=School> school;
  vector[Obs] y;
}
parameters {
  real mu;
  real<lower=0> tau;
  real<lower=0> sigma;
  vector[School] alpha;
}
model {
  mu ~ normal(0, 5);
  tau ~ normal(0, 5);
  sigma ~ exponential(1);
  alpha ~ normal(mu, tau);
  y ~ normal(alpha[school], sigma);
}
generated quantities {
  vector[School] school_mean = alpha;
}
";

const SCHOOLS_STAN_BRMS_TARGET: &str = r"
data {
  int<lower=1> School;
  int<lower=1> Obs;
  int<lower=1, upper=School> school[Obs];
  vector[Obs] y;
}
parameters {
  real mu;
  real<lower=0> tau;
  real<lower=0> sigma;
  vector[School] alpha;
}
model {
  target += normal_lpdf(mu | 0, 5);
  target += normal_lpdf(tau | 0, 5);
  target += exponential_lpdf(sigma | 1);
  target += normal_lpdf(alpha | mu, tau);
  target += normal_lpdf(y | alpha[school], sigma);
}
generated quantities {
  vector[School] school_mean = alpha;
}
";

fn workspace_root() -> PathBuf {
    // crates/numenomics-stan-import -> numenomics/
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates")
        .parent()
        .expect("numenomics root")
        .to_path_buf()
}

fn assert_10003_to_3_and_cert_valid(model: &numenomics_model::Model, label: &str) {
    let plan = compile_plan(model, CompileOptions::default()).expect("compile plan");
    assert_eq!(
        plan.eliminations.len(),
        1,
        "{label}: expected 1 Pass 4 elimination"
    );
    assert_eq!(
        plan.post_constrained.state_vars.len(),
        3,
        "{label}: expected 3 remaining latent state vars"
    );

    let mut dim_sizes = BTreeMap::new();
    dim_sizes.insert("School".to_owned(), 10_000);
    dim_sizes.insert("Obs".to_owned(), 50_000);
    let explanation = plan.explain(&dim_sizes);
    assert!(
        explanation.contains("10003 → 3 sampling dimensions"),
        "{label}: unexpected explain output:\n{explanation}"
    );
    assert!(
        explanation.contains("cert=Proved@"),
        "{label}: expected Proved certificate in explain:\n{explanation}"
    );

    verify_certificate(
        &plan.pre_density,
        &plan.post_constrained,
        &plan.eliminations[0].certificate,
    )
    .expect("certificate must verify");
}

#[test]
fn stan_vectorized_and_brms_target_match_native_hash_and_eliminate_10003_to_3() {
    let reg = ModuleRegistry::new();
    let native_model = compile_source(SCHOOLS_NUM, &reg, Some("schools")).expect("compile native");
    let native_hash = native_model.content_hash();
    let native_canon = format_source(SCHOOLS_NUM).expect("format native");

    let vec_imported =
        import_stan(SCHOOLS_STAN_VECTORIZED, "schools", Some("demo.schools")).expect("import vec");
    assert_eq!(
        vec_imported.evidence,
        Evidence::Assumed {
            by: "stan-import".into()
        }
    );
    assert!(
        vec_imported.warnings.iter().any(|w| w.contains("0-based")),
        "expected 1-based -> 0-based index warning, got: {:?}",
        vec_imported.warnings
    );
    assert!(
        vec_imported
            .warnings
            .iter()
            .any(|w| w.contains("half_normal")),
        "expected half_normal truncation warning, got: {:?}",
        vec_imported.warnings
    );
    assert_eq!(vec_imported.num_source, native_canon);
    assert_eq!(vec_imported.model.content_hash(), native_hash);
    assert_10003_to_3_and_cert_valid(&vec_imported.model, "stan_vectorized");

    let brms_imported = import_stan(SCHOOLS_STAN_BRMS_TARGET, "schools", Some("demo.schools"))
        .expect("import brms");
    assert_eq!(
        brms_imported.evidence,
        Evidence::Assumed {
            by: "stan-import".into()
        }
    );
    assert!(
        brms_imported.warnings.iter().any(|w| w.contains("0-based")),
        "expected 1-based -> 0-based index warning, got: {:?}",
        brms_imported.warnings
    );
    assert_eq!(brms_imported.num_source, native_canon);
    assert_eq!(brms_imported.model.content_hash(), native_hash);
    assert_10003_to_3_and_cert_valid(&brms_imported.model, "stan_brms");
}

#[test]
fn pymc_import_matches_native_and_stan_hash() {
    let reg = ModuleRegistry::new();
    let native_model = compile_source(SCHOOLS_NUM, &reg, Some("schools")).expect("compile native");
    let native_hash = native_model.content_hash();
    let stan_imported =
        import_stan(SCHOOLS_STAN_VECTORIZED, "schools", Some("demo.schools")).expect("import stan");

    let py_dir = workspace_root().join("bindings/numenomics-py");
    let py_script = r#"
from numenomics import (
    PyMcData,
    PyMcDeterministic,
    PyMcModel,
    PyMcRV,
    export_num,
    from_pymc,
)

school = PyMcData("school", dims="Obs", index_of="School")
y = PyMcData("y", dims="Obs", dtype="real")
mu = PyMcRV("mu", "Normal", 0, 5)
tau = PyMcRV("tau", "HalfNormal", 5)
sigma = PyMcRV("sigma", "Exponential", 1)
alpha = PyMcRV("alpha", "Normal", mu, tau, dims="School")
y_obs = PyMcRV("y_obs", "Normal", alpha[school], sigma, dims="Obs", observed=y)
school_mean = PyMcDeterministic("school_mean", alpha)

pm_model = PyMcModel(
    name="schools",
    coords={"School": range(8), "Obs": range(32)},
    data_vars=[school, y],
    free_RVs=[mu, tau, sigma, alpha],
    observed_RVs=[y_obs],
    deterministics=[school_mean],
)

builder = from_pymc(pm_model, name="schools", module="demo.schools")
print(export_num(builder), end="")
"#;

    let out = Command::new("python3")
        .env("PYTHONPATH", &py_dir)
        .arg("-c")
        .arg(py_script)
        .output()
        .expect("run python3");
    assert!(
        out.status.success(),
        "python3 failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let py_num = String::from_utf8(out.stdout).expect("utf8");
    let py_model = compile_source(&py_num, &reg, Some("schools")).expect("compile PyMC .num");

    assert_eq!(py_model.content_hash(), native_hash);
    assert_eq!(py_model.content_hash(), stan_imported.model.content_hash());
    assert_10003_to_3_and_cert_valid(&py_model, "pymc_import");
}

const SCHOOLS_LOGIT_NUM: &str = r"
module demo.schools_logit

model schools_logit[School, Obs](school: index[School][Obs], y: int[Obs]) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(5)
    plate g in School {
        alpha[g] ~ normal(mu, tau)
    }
    plate i in Obs {
        observe y[i] ~ bernoulli_logit(alpha[school[i]])
    }
}
";

const SCHOOLS_LOGIT_STAN: &str = r"
data {
  int<lower=1> School;
  int<lower=1> Obs;
  array[Obs] int<lower=1, upper=School> school;
  array[Obs] int<lower=0, upper=1> y;
}
parameters {
  real mu;
  real<lower=0> tau;
  vector[School] alpha;
}
model {
  mu ~ normal(0, 5);
  tau ~ normal(0, 5);
  alpha ~ normal(mu, tau);
  y ~ bernoulli_logit(alpha[school]);
}
";

const SCHOOLS_LOGIT_BRMS_STAN: &str = r"
data {
  int<lower=1> School;
  int<lower=1> Obs;
  int<lower=1, upper=School> school[Obs];
  int<lower=0, upper=1> y[Obs];
}
parameters {
  real mu;
  real<lower=0> tau;
  vector[School] alpha;
}
model {
  target += normal_lpdf(mu | 0, 5);
  target += normal_lpdf(tau | 0, 5);
  target += normal_lpdf(alpha | mu, tau);
  target += bernoulli_logit_lpmf(y | alpha[school]);
}
";

const RADON_VARYING_SLOPES_NUM: &str = r"
module canonical.radon

model varying_slopes[Group, K, Obs](
    X: real[Obs, K],
    group: index[Group][Obs],
    y: real[Obs]
) {
    plate i in K {
        mu[i] ~ normal(0, 5)
    }
    plate i in K {
        tau[i]: positive ~ half_normal(2)
    }
    l_omega: chol_corr[K] ~ lkj_corr_chol(2)
    l_cov = diag(tau) @ l_omega
    sigma: positive ~ half_normal(2)
    plate g in Group {
        beta[g]: real[K] ~ mv_normal_chol(mu, l_cov)
    }
    plate i in Obs {
        observe y[i] ~ normal(dot(X[i], beta[group[i]]), sigma)
    }
}
";

const RADON_VARYING_SLOPES_STAN: &str = r"
data {
  int<lower=1> Group;
  int<lower=1> K;
  int<lower=1> Obs;
  matrix[Obs, K] X;
  array[Obs] int<lower=1, upper=Group> group;
  vector[Obs] y;
}
parameters {
  vector[K] mu;
  vector<lower=0>[K] tau;
  cholesky_factor_corr[K] l_omega;
  real<lower=0> sigma;
  array[Group] vector[K] beta;
}
transformed parameters {
  matrix[K, K] l_cov = diag_pre_multiply(tau, l_omega);
}
model {
  mu ~ normal(0, 5);
  tau ~ normal(0, 2);
  l_omega ~ lkj_corr_cholesky(2);
  sigma ~ normal(0, 2);
  for (g in 1:Group) {
    beta[g] ~ multi_normal_cholesky(mu, l_cov);
  }
  for (i in 1:Obs) {
    y[i] ~ normal(dot_product(X[i], beta[group[i]]), sigma);
  }
}
";

const RADON_VARYING_SLOPES_LEGACY_STAN: &str = r"
data {
  int<lower=1> Group;
  int<lower=1> K;
  int<lower=1> Obs;
  matrix[Obs, K] X;
  int<lower=1, upper=Group> group[Obs];
  vector[Obs] y;
}
parameters {
  vector[K] mu;
  vector<lower=0>[K] tau;
  cholesky_factor_corr[K] l_omega;
  real<lower=0> sigma;
  vector[K] beta[Group];
}
transformed parameters {
  matrix[K, K] l_cov = diag_pre_multiply(tau, l_omega);
}
model {
  mu ~ normal(0, 5);
  tau ~ normal(0, 2);
  l_omega ~ lkj_corr_cholesky(2);
  sigma ~ normal(0, 2);
  beta ~ multi_normal_cholesky(mu, l_cov);
  for (i in 1:Obs) {
    y[i] ~ normal(dot_product(X[i], beta[group[i]]), sigma);
  }
}
";

const TRUNCATED_NORMAL_NUM: &str = r"
module demo.truncated

model truncated_normal[Obs](y: real[Obs]) {
    mu ~ normal(0, 5)
    sigma: positive ~ half_normal(2)
    plate i in Obs {
        observe y[i] ~ normal(mu, sigma) | trunc(0, 10)
    }
}
";

const TRUNCATED_NORMAL_STAN: &str = r"
data {
  int<lower=1> Obs;
  vector[Obs] y;
}
parameters {
  real mu;
  real<lower=0> sigma;
}
model {
  mu ~ normal(0, 5);
  sigma ~ normal(0, 2);
  y ~ normal(mu, sigma) T[0, 10];
}
";

const WEIGHTED_REG_NUM: &str = r"
module demo.weighted

model weighted_reg[Obs](w: positive[Obs], x: real[Obs], y: real[Obs]) {
    alpha ~ normal(0, 5)
    beta ~ normal(0, 2)
    sigma: positive ~ half_normal(2)
    plate i in Obs {
        observe y[i] ~ normal(alpha + beta * x[i], sigma) | weight(w[i])
    }
}
";

const WEIGHTED_REG_STAN: &str = r"
data {
  int<lower=1> Obs;
  vector<lower=0>[Obs] w;
  vector[Obs] x;
  vector[Obs] y;
}
parameters {
  real alpha;
  real beta;
  real<lower=0> sigma;
}
model {
  alpha ~ normal(0, 5);
  beta ~ normal(0, 2);
  sigma ~ normal(0, 2);
  for (i in 1:Obs) {
    target += w[i] * normal_lpdf(y[i] | alpha + beta * x[i], sigma);
  }
}
";

const WEIGHTED_NB_NUM: &str = r"
module demo.weighted_nb

model weighted_nb[Obs](w: positive[Obs], x: real[Obs], y: int[Obs]) {
    alpha ~ normal(0, 5)
    beta ~ normal(0, 2)
    phi: positive ~ exponential(1)
    plate i in Obs {
        observe y[i] ~ neg_binomial_2_log(alpha + beta * x[i], phi) | weight(w[i])
    }
}
";

const WEIGHTED_NB_STAN: &str = r"
data {
  int<lower=1> Obs;
  vector<lower=0>[Obs] w;
  vector[Obs] x;
  array[Obs] int<lower=0> y;
}
parameters {
  real alpha;
  real beta;
  real<lower=0> phi;
}
model {
  alpha ~ normal(0, 5);
  beta ~ normal(0, 2);
  phi ~ exponential(1);
  for (i in 1:Obs) {
    target += w[i] * neg_binomial_2_log_lpmf(y[i] | alpha + beta * x[i], phi);
  }
}
";

#[test]
fn stan_unsupported_while_loop_is_refused_cleanly() {
    let bad_stan = r"
data {
  int<lower=1> N;
  vector[N] y;
}
parameters {
  real mu;
}
model {
  int k = 0;
  while (k < N) {
    k = k + 1;
  }
  y ~ normal(mu, 1);
}
";
    let err = import_stan(bad_stan, "bad", None).expect_err("while loop must fail");
    match err {
        StanImportError::Unsupported {
            line,
            construct,
            hint,
        } => {
            assert!(line > 0, "expected 1-based line number");
            assert_eq!(construct, "while");
            assert!(!hint.is_empty(), "expected actionable hint");
        }
        other => panic!("expected StanImportError::Unsupported, got {other:?}"),
    }
}

#[test]
fn stan_logistic_glmm_matches_native_hash_and_triggers_pass5_non_centering() {
    let reg = ModuleRegistry::new();
    let native_model =
        compile_source(SCHOOLS_LOGIT_NUM, &reg, Some("schools_logit")).expect("compile native");
    let native_hash = native_model.content_hash();
    let native_canon = format_source(SCHOOLS_LOGIT_NUM).expect("format native");

    for (label, src) in [
        ("tilde", SCHOOLS_LOGIT_STAN),
        ("brms_lpmf", SCHOOLS_LOGIT_BRMS_STAN),
    ] {
        let imported = import_stan(src, "schools_logit", Some("demo.schools_logit"))
            .unwrap_or_else(|err| panic!("{label}: import failed: {err}"));
        assert_eq!(imported.num_source, native_canon, "{label}: canonical .num");
        assert_eq!(
            imported.model.content_hash(),
            native_hash,
            "{label}: content hash"
        );

        let plan = compile_plan(&imported.model, CompileOptions::default()).expect("compile plan");
        assert!(
            plan.eliminations.is_empty(),
            "{label}: bernoulli_logit must not trigger Pass 4 elimination"
        );
        assert_eq!(
            plan.non_centerings.len(),
            1,
            "{label}: expected Pass 5 automatic non-centering"
        );
        verify_certificate(
            &plan.pre_density,
            &plan.post_constrained,
            &plan.non_centerings[0].certificate,
        )
        .expect("Pass 5 certificate must verify");
    }
}

#[test]
fn stan_poisson_log_glmm_imports_cleanly() {
    let poisson_stan = r"
data {
  int<lower=1> School;
  int<lower=1> Obs;
  array[Obs] int<lower=1, upper=School> school;
  array[Obs] int<lower=0> y;
}
parameters {
  real mu;
  real<lower=0> tau;
  vector[School] alpha;
}
model {
  mu ~ normal(0, 5);
  tau ~ normal(0, 5);
  alpha ~ normal(mu, tau);
  y ~ poisson_log(alpha[school]);
}
";
    let imported = import_stan(
        poisson_stan,
        "schools_poisson",
        Some("demo.schools_poisson"),
    )
    .expect("import");
    let plan = compile_plan(&imported.model, CompileOptions::default()).expect("compile plan");
    assert_eq!(plan.non_centerings.len(), 1);
    verify_certificate(
        &plan.pre_density,
        &plan.post_constrained,
        &plan.non_centerings[0].certificate,
    )
    .expect("Pass 5 certificate must verify");
}

#[test]
fn stan_varying_slopes_matches_native_hash_and_triggers_pass4_block_diag_mv() {
    let reg = ModuleRegistry::new();
    let native_model = compile_source(RADON_VARYING_SLOPES_NUM, &reg, Some("varying_slopes"))
        .expect("compile native");
    let native_hash = native_model.content_hash();
    let native_canon = format_source(RADON_VARYING_SLOPES_NUM).expect("format native");

    for (label, src) in [
        ("array_for", RADON_VARYING_SLOPES_STAN),
        ("legacy_vec", RADON_VARYING_SLOPES_LEGACY_STAN),
    ] {
        let imported = import_stan(src, "varying_slopes", Some("canonical.radon"))
            .unwrap_or_else(|err| panic!("{label}: import failed: {err}"));
        assert_eq!(imported.num_source, native_canon, "{label}: canonical .num");
        assert_eq!(
            imported.model.content_hash(),
            native_hash,
            "{label}: content hash"
        );

        let plan = compile_plan(&imported.model, CompileOptions::default()).expect("compile plan");
        assert_eq!(
            plan.mv_eliminations.len(),
            1,
            "{label}: expected Pass 4 BlockDiag(k) elimination"
        );
        verify_certificate(
            &plan.pre_density,
            &plan.post_constrained,
            &plan.mv_eliminations[0].certificate,
        )
        .expect("Pass 4 BlockDiag(k) certificate must verify");
    }
}

#[test]
fn stan_truncation_and_brms_weights_match_native_hash() {
    let reg = ModuleRegistry::new();

    let trunc_native = compile_source(TRUNCATED_NORMAL_NUM, &reg, Some("truncated_normal"))
        .expect("compile trunc native");
    let trunc_imported = import_stan(
        TRUNCATED_NORMAL_STAN,
        "truncated_normal",
        Some("demo.truncated"),
    )
    .expect("import trunc");
    assert_eq!(
        trunc_imported.num_source,
        format_source(TRUNCATED_NORMAL_NUM).expect("format trunc")
    );
    assert_eq!(
        trunc_imported.model.content_hash(),
        trunc_native.content_hash()
    );

    let wt_native = compile_source(WEIGHTED_REG_NUM, &reg, Some("weighted_reg"))
        .expect("compile weight native");
    let wt_imported = import_stan(WEIGHTED_REG_STAN, "weighted_reg", Some("demo.weighted"))
        .expect("import weight");
    assert_eq!(
        wt_imported.num_source,
        format_source(WEIGHTED_REG_NUM).expect("format weight")
    );
    assert_eq!(wt_imported.model.content_hash(), wt_native.content_hash());

    let nb_native =
        compile_source(WEIGHTED_NB_NUM, &reg, Some("weighted_nb")).expect("compile nb native");
    let nb_imported =
        import_stan(WEIGHTED_NB_STAN, "weighted_nb", Some("demo.weighted_nb")).expect("import nb");
    assert_eq!(
        nb_imported.num_source,
        format_source(WEIGHTED_NB_NUM).expect("format nb")
    );
    assert_eq!(nb_imported.model.content_hash(), nb_native.content_hash());

    // Open-ended Stan truncation bounds T[lo, ] and T[, hi]
    let open_lo_stan = TRUNCATED_NORMAL_STAN.replace("T[0, 10]", "T[0, ]");
    let open_lo = import_stan(&open_lo_stan, "truncated_open_lo", Some("demo.truncated"))
        .expect("import open lo");
    assert!(open_lo.num_source.contains("| trunc(0, _)"));

    let open_hi_stan = TRUNCATED_NORMAL_STAN.replace("T[0, 10]", "T[, 10]");
    let open_hi = import_stan(&open_hi_stan, "truncated_open_hi", Some("demo.truncated"))
        .expect("import open hi");
    assert!(open_hi.num_source.contains("| trunc(_, 10)"));
}

#[test]
fn deeply_nested_parens_stan_returns_parse_error_issue_252() {
    let open = "(".repeat(20_000);
    let close = ")".repeat(20_000);
    let stan = format!(
        "data {{ int N; }}\nparameters {{ real mu; }}\nmodel {{ mu ~ normal({open}0{close}, 1); }}\n"
    );
    let err = import_stan(&stan, "deep_parens", None)
        .expect_err("20000 nested parens must return a clean StanImportError instead of aborting");
    let msg = err.to_string();
    assert!(
        msg.contains("maximum parse nesting depth"),
        "expected nesting depth parse error, got: {msg}"
    );
}

#[test]
fn stan_import_sanitizes_reserved_keywords_hyphens_and_leading_digits() {
    let simple_stan = r"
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

    assert_eq!(sanitize_model_name(""), "imported_stan");
    assert_eq!(sanitize_model_name("model"), "m_model");
    assert_eq!(sanitize_model_name("exp"), "m_exp");
    assert_eq!(sanitize_model_name("8-schools"), "m_8_schools");
    assert_eq!(sanitize_model_name("my-cool.model!"), "my_cool_model_");
    assert_eq!(sanitize_model_name("eight_schools"), "eight_schools");
    assert_eq!(sanitize_module_path("demo.schools"), "demo.schools");
    assert_eq!(
        sanitize_module_path("8-schools.model.exp"),
        "m_8_schools.m_model.m_exp"
    );
    assert_eq!(sanitize_module_path(""), "imported_stan");

    let reserved_and_tricky = [
        ("model", "m_model"),
        ("8-schools", "m_8_schools"),
        ("", "imported_stan"),
        ("module", "m_module"),
        ("import", "m_import"),
        ("as", "m_as"),
        ("fn", "m_fn"),
        ("dist", "m_dist"),
        ("plate", "m_plate"),
        ("in", "m_in"),
        ("observe", "m_observe"),
        ("emit", "m_emit"),
        ("return", "m_return"),
        ("scan", "m_scan"),
        ("scan_all", "m_scan_all"),
        ("init", "m_init"),
        ("with", "m_with"),
        ("potential", "m_potential"),
        ("set", "m_set"),
        ("seq", "m_seq"),
        ("nested", "m_nested"),
        ("true", "m_true"),
        ("false", "m_false"),
        ("real", "m_real"),
        ("int", "m_int"),
        ("index", "m_index"),
        ("exp", "m_exp"),
        ("log", "m_log"),
        ("sqrt", "m_sqrt"),
        ("sum", "m_sum"),
        ("mean", "m_mean"),
        ("normal", "m_normal"),
        ("normal_lpdf", "m_normal_lpdf"),
    ];

    for (raw, expected) in reserved_and_tricky {
        assert_eq!(sanitize_model_name(raw), expected);
        assert_eq!(
            sanitize_model_name(expected),
            expected,
            "sanitization must be idempotent for {raw:?}"
        );
        let imported = import_stan(simple_stan, raw, None)
            .unwrap_or_else(|e| panic!("import_stan failed for model_name={raw:?}: {e}"));
        assert_eq!(imported.model.name, expected);
        assert!(
            imported
                .num_source
                .starts_with(&format!("model {expected}")),
            "emitted .num for {raw:?} should start with `model {expected}`, got:\n{}",
            imported.num_source
        );
        compile_plan(&imported.model, CompileOptions::default())
            .unwrap_or_else(|e| panic!("compile_plan failed for model_name={raw:?}: {e}"));
    }
}

#[test]
fn stan_import_exp_stan_and_module_path_sanitization() {
    // `exp.stan` with `s = exp(a)` (0 dims and 1 dim) and reserved module segments must compile cleanly.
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
    let exp_0d = import_stan(exp_0d_stan, "exp", Some("8-schools.model.exp"))
        .expect("0-dim exp.stan with tricky module must import cleanly");
    assert_eq!(exp_0d.model.name, "m_exp");
    assert!(
        exp_0d
            .num_source
            .starts_with("module m_8_schools.m_model.m_exp")
    );
    compile_plan(&exp_0d.model, CompileOptions::default()).expect("compile 0-dim exp.stan");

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
    let exp_1d = import_stan(exp_1d_stan, "exp", None).expect("1-dim exp.stan must import cleanly");
    assert_eq!(exp_1d.model.name, "m_exp");
    compile_plan(&exp_1d.model, CompileOptions::default()).expect("compile 1-dim exp.stan");
}

// ---- Issue #201 + Opus B.4: slices, vector literals, mv_*_lpdf, log_sum_exp,
// ---- ~ on transformed/indexed params, SSA reassignment, functions{}/ODE -----

fn normal_lpdf_ref(y: f64, mu: f64, sigma: f64) -> f64 {
    -0.5 * ((y - mu) / sigma).powi(2) - sigma.ln() - 0.5 * (2.0 * PI).ln()
}

fn lgamma_ref(x: f64) -> f64 {
    // Lanczos approximation (g = 7, n = 9) accurate to ~1e-15 for positive x.
    const P: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let z = x - 1.0;
    let mut sum = P[0];
    for (idx, &c) in P.iter().enumerate().skip(1) {
        sum += c / (z + f64::from(u32::try_from(idx).expect("small idx")));
    }
    let t = z + 7.5;
    0.5 * (2.0 * PI).ln() + (z + 0.5) * t.ln() - t + sum.ln()
}

fn mv_normal_lpdf_2d(x: [f64; 2], mu: [f64; 2], cov: [[f64; 2]; 2]) -> f64 {
    let det = cov[0][0] * cov[1][1] - cov[0][1] * cov[1][0];
    let dx0 = x[0] - mu[0];
    let dx1 = x[1] - mu[1];
    let quad = (cov[1][1] * dx0 * dx0 - 2.0 * cov[0][1] * dx0 * dx1 + cov[0][0] * dx1 * dx1) / det;
    -(2.0 * PI).ln() - 0.5 * det.ln() - 0.5 * quad
}

fn mv_student_t_lpdf_2d(x: [f64; 2], nu: f64, mu: [f64; 2], cov: [[f64; 2]; 2]) -> f64 {
    let det = cov[0][0] * cov[1][1] - cov[0][1] * cov[1][0];
    let dx0 = x[0] - mu[0];
    let dx1 = x[1] - mu[1];
    let quad = (cov[1][1] * dx0 * dx0 - 2.0 * cov[0][1] * dx0 * dx1 + cov[0][0] * dx1 * dx1) / det;
    lgamma_ref(f64::midpoint(nu, 2.0))
        - lgamma_ref(0.5 * nu)
        - (nu * PI).ln()
        - 0.5 * det.ln()
        - f64::midpoint(nu, 2.0) * (quad / nu).ln_1p()
}

fn log_sum_exp_ref(vals: &[f64]) -> f64 {
    let m = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    m + vals.iter().map(|&v| (v - m).exp()).sum::<f64>().ln()
}

#[test]
#[allow(clippy::too_many_lines)]
fn stan_slices_1d_open_ended_and_multidim_match_stan_density() {
    // 1. Exact Neal's funnel with `u[2:D]` masked slice + `flat()` prior on `z`.
    let funnel = r"
data {
  int<lower=1> D;
  matrix[D, D] A;
  vector[D] b;
  real log_abs_det_A;
  real<lower=0> v_sd;
}
parameters {
  vector[D] z;
}
model {
  vector[D] u = A * z + b;
  target += normal_lpdf(u[1] | 0, v_sd) + normal_lpdf(u[2:D] | 0, exp(0.5 * u[1])) + log_abs_det_A;
}
";
    let imp_funnel = import(funnel);
    let a = [1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.5];
    let b = [0.2, -0.3, 0.4];
    let data = DataEnv::new()
        .with_dim("D", 3)
        .with_reals("A", a.to_vec())
        .with_reals("b", b.to_vec())
        .with_real("log_abs_det_A", 0.0)
        .with_real("v_sd", 3.0);
    let pts = [[0.5, -0.4, 1.2], [-1.1, 0.8, -0.7]].map(|z: [f64; 3]| {
        let u = [z[0] + 0.2, 2.0 * z[1] - 0.3, 0.5 * z[2] + 0.4];
        let sd = (0.5 * u[0]).exp();
        let lp = normal_lpdf_ref(u[0], 0.0, 3.0)
            + normal_lpdf_ref(u[1], 0.0, sd)
            + normal_lpdf_ref(u[2], 0.0, sd);
        (ParamEnv::new().with_reals("z", z.to_vec()), lp)
    });
    assert_same_density(&imp_funnel, &data, &pts);

    // 2. Open-ended `x[:b]`, `x[a:]`, `x[:]`, static `x[a:b]`, shifted `y[2:N] ~ normal(y[1:(N-1)], s)`,
    //    multi-dim `M[1:2, 2:3]`, and slice reductions `sum(x[2:])`.
    let slices = r"
data {
  int<lower=3> N;
  vector[N] y;
  matrix[3, 4] M;
}
parameters {
  real mu;
  real<lower=0> sigma;
}
model {
  mu ~ normal(0, 5);
  sigma ~ exponential(1);
  y[:2] ~ normal(mu, sigma);
  y[2:] ~ normal(y[:(N - 1)], sigma);
  M[1:2, 2:3] ~ normal(mu, sigma);
  target += sum(y[2:]) * mu;
}
";
    let imp_slices = import(slices);
    let ys = [0.5, 1.2, -0.4, 2.0];
    let m_mat = [
        [1.0, 2.0, 3.0, 4.0],
        [5.0, 6.0, 7.0, 8.0],
        [9.0, 10.0, 11.0, 12.0],
    ];
    let data_s = DataEnv::new()
        .with_dim("N", 4)
        .with_reals("y", ys.to_vec())
        .with_reals("M", m_mat.concat());
    let pts_s = [(0.3_f64, 1.2_f64), (-0.8, 0.6)].map(|(mu, sig)| {
        let mut lp = normal_lpdf_ref(mu, 0.0, 5.0) - sig;
        // y[:2]
        lp += normal_lpdf_ref(ys[0], mu, sig) + normal_lpdf_ref(ys[1], mu, sig);
        // y[2:] ~ normal(y[:N-1], sigma)
        for i in 1..4 {
            lp += normal_lpdf_ref(ys[i], ys[i - 1], sig);
        }
        // M[1:2, 2:3] (0-based rows 0..2, cols 1..3)
        for row in &m_mat[0..2] {
            for &val in &row[1..3] {
                lp += normal_lpdf_ref(val, mu, sig);
            }
        }
        // sum(y[2:]) * mu
        lp += (ys[1] + ys[2] + ys[3]) * mu;
        (
            ParamEnv::new().with_real("mu", mu).with_real("sigma", sig),
            lp,
        )
    });
    assert_same_density(&imp_slices, &data_s, &pts_s);

    // 3. Slice matching an existing derived dim (`vector[D - 2] s_rest` + `w[3:D]`).
    let banana = r"
data {
  int<lower=3> D;
  vector<lower=0>[D - 2] s_rest;
}
parameters {
  vector[D] w;
}
model {
  target += normal_lpdf(w[1] | 0, 1) + normal_lpdf(w[2] | square(w[1]), 0.5)
            + normal_lpdf(w[3:D] | 0, s_rest);
}
";
    let imp_banana = import(banana);
    let s_rest = [0.7, 1.3];
    let data_b = DataEnv::new()
        .with_dim("D", 4)
        .with_dim("D_minus_2", 2)
        .with_reals("s_rest", s_rest.to_vec());
    let pts_b = [[0.4, -0.2, 1.1, -0.5], [-0.9, 0.7, -0.3, 0.8]].map(|w: [f64; 4]| {
        let lp = normal_lpdf_ref(w[0], 0.0, 1.0)
            + normal_lpdf_ref(w[1], w[0] * w[0], 0.5)
            + normal_lpdf_ref(w[2], 0.0, s_rest[0])
            + normal_lpdf_ref(w[3], 0.0, s_rest[1]);
        (ParamEnv::new().with_reals("w", w.to_vec()), lp)
    });
    assert_same_density(&imp_banana, &data_b, &pts_b);

    // 4. Soundness refusals: empty slice and parameter-dependent slice bounds.
    refused(
        "data { vector[4] y; } parameters { real a; }
         model { a ~ std_normal(); y[3:2] ~ normal(a, 1); }",
    );
    refused(
        "data { vector[4] y; } parameters { real a; }
         model { a ~ std_normal(); y[1:(a > 0 ? 2 : 3)] ~ normal(a, 1); }",
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn stan_vector_literals_and_static_element_builds_match_stan_density() {
    // 1. Vector/row-vector literals `[a, b, c]'`, `[a, b, c]`, `{1, 3}` index literals,
    //    and 1-row matrix transpose `[x_vec']'`.
    let stan = r"
data {
  int<lower=1> N;
  vector[N] x_vec;
  vector[N] y;
}
transformed data {
  matrix[N, 1] X = [x_vec']';
}
parameters {
  array[4] real<lower=0> theta;
  vector[1] beta;
}
model {
  theta[{1, 3}] ~ normal(1, 0.5);
  theta[{2, 4}] ~ normal(0.05, 0.05);
  beta ~ normal(0, 2);
  vector[2] pair = [theta[1], theta[2]]';
  y ~ normal(X * beta + sum([theta[3], theta[4]]) + dot_product(pair, [0.5, 1.5]'), 1);
}
";
    let imported = import(stan);
    let xv = [1.0, -2.0, 0.5];
    let yv = [2.0, -1.0, 3.0];
    let data = DataEnv::new()
        .with_dim("N", 3)
        .with_reals("x_vec", xv.to_vec())
        .with_reals("y", yv.to_vec());
    let pts = [
        ([0.9, 0.06, 1.2, 0.04], [0.7]),
        ([1.4, 0.03, 0.7, 0.08], [-0.5]),
    ]
    .map(|(th, beta)| {
        let mut lp = normal_lpdf_ref(th[0], 1.0, 0.5)
            + normal_lpdf_ref(th[2], 1.0, 0.5)
            + normal_lpdf_ref(th[1], 0.05, 0.05)
            + normal_lpdf_ref(th[3], 0.05, 0.05)
            + normal_lpdf_ref(beta[0], 0.0, 2.0);
        let shift = th[2] + th[3] + 0.5 * th[0] + 1.5 * th[1];
        for i in 0..3 {
            lp += normal_lpdf_ref(yv[i], xv[i] * beta[0] + shift, 1.0);
        }
        (
            ParamEnv::new()
                .with_reals("theta", th.to_vec())
                .with_reals("beta", beta.to_vec()),
            lp,
        )
    });
    assert_same_density(&imported, &data, &pts);

    // 2. Static element-by-element vector build (`hier_2pl` pattern: `xi[i, 1] = ...; xi[i, 2] = ...;`).
    let hier = r"
data {
  int<lower=1> I;
}
parameters {
  vector[I] xi1;
  vector[I] xi2;
  vector[2] mu;
  vector<lower=0>[2] tau;
  cholesky_factor_corr[2] L_Omega;
}
transformed parameters {
  array[I] vector[2] xi;
  for (i in 1:I) {
    xi[i, 1] = xi1[i];
    xi[i, 2] = xi2[i];
  }
}
model {
  matrix[2, 2] L_Sigma = diag_pre_multiply(tau, L_Omega);
  for (i in 1:I) {
    target += multi_normal_cholesky_lpdf(xi[i] | mu, L_Sigma);
  }
  L_Omega ~ lkj_corr_cholesky(4);
  mu[1] ~ normal(0, 1);
  mu[2] ~ normal(0, 5);
  tau[1] ~ exponential(0.1);
  tau[2] ~ exponential(0.1);
}
";
    let imp_hier = import(hier);
    assert!(imp_hier.num_source.contains("vec_like(zeros(Dim2)"));
    assert!(imp_hier.num_source.contains("mv_normal_chol_lpdf("));
    let data_h = DataEnv::new().with_dim("I", 2);
    let pts_h = [
        ([0.2, -0.5], [1.0, 0.3], [0.1, -0.2], [1.2, 0.8], 0.3_f64),
        ([-0.4, 0.9], [-0.3, 0.6], [-0.5, 0.4], [0.7, 1.5], -0.4_f64),
    ]
    .map(|(x1, x2, mu, tau, rho)| {
        let l22 = (1.0 - rho * rho).sqrt();
        // lkj_corr_cholesky(4) for K=2: (2*4 - 2) * log(l22) = 6 * log(l22)
        let mut lp = 6.0 * l22.ln()
            + normal_lpdf_ref(mu[0], 0.0, 1.0)
            + normal_lpdf_ref(mu[1], 0.0, 5.0)
            + (0.1_f64.ln() - 0.1 * tau[0])
            + (0.1_f64.ln() - 0.1 * tau[1]);
        let l = [[tau[0], 0.0], [tau[1] * rho, tau[1] * l22]];
        let cov = [
            [l[0][0] * l[0][0], l[0][0] * l[1][0]],
            [l[1][0] * l[0][0], l[1][0] * l[1][0] + l[1][1] * l[1][1]],
        ];
        for i in 0..2 {
            lp += mv_normal_lpdf_2d([x1[i], x2[i]], mu, cov);
        }
        (
            ParamEnv::new()
                .with_reals("xi1", x1.to_vec())
                .with_reals("xi2", x2.to_vec())
                .with_reals("mu", mu.to_vec())
                .with_reals("tau", tau.to_vec())
                .with_reals("L_Omega", vec![1.0, 0.0, rho, l22]),
            lp,
        )
    });
    assert_same_density(&imp_hier, &data_h, &pts_h);
}

#[test]
#[allow(clippy::too_many_lines)]
fn stan_multivariate_lpdf_and_log_sum_exp_mixtures_match_stan_density() {
    let cov = [[1.5, 0.4], [0.4, 0.8]];
    let mu_mix = [[-1.2, 0.5], [1.4, -0.7], [0.1, 1.1]];
    let log_w = [0.2_f64.ln(), 0.5_f64.ln(), 0.3_f64.ln()];

    // 1. Gaussian mixture (`multi_normal_lpdf` in expression + `target += log_sum_exp(lps)`).
    let gauss_mix = r"
data {
  int<lower=1> D;
  int<lower=1> K;
  array[K] vector[D] mu;
  vector[K] log_w;
  cov_matrix[D] Sigma;
}
parameters {
  vector[D] z;
}
model {
  vector[K] lps;
  for (k in 1:K) {
    lps[k] = log_w[k] + multi_normal_lpdf(z | mu[k], Sigma);
  }
  target += log_sum_exp(lps);
}
";
    let imp_gm = import(gauss_mix);
    assert!(imp_gm.num_source.contains("mv_normal_mix_lpdf("));
    let data_gm = DataEnv::new()
        .with_dim("D", 2)
        .with_dim("K", 3)
        .with_reals("mu", mu_mix.concat())
        .with_reals("log_w", log_w.to_vec())
        .with_reals("Sigma", cov.concat());
    let pts_gm = [[0.2, -0.3], [-1.0, 0.9]].map(|z| {
        let terms: Vec<f64> = (0..3)
            .map(|k| log_w[k] + mv_normal_lpdf_2d(z, mu_mix[k], cov))
            .collect();
        (
            ParamEnv::new().with_reals("z", z.to_vec()),
            log_sum_exp_ref(&terms),
        )
    });
    assert_same_density(&imp_gm, &data_gm, &pts_gm);

    // 2. Multivariate Student-t (`target += multi_student_t_lpdf` AND `~ multi_student_t`).
    let mvt = r"
data {
  int<lower=1> D;
  real<lower=0> nu;
  vector[D] mu;
  cov_matrix[D] Sigma;
}
parameters {
  vector[D] z;
}
model {
  z ~ multi_student_t(nu, mu, Sigma);
}
";
    let imp_mvt = import(mvt);
    assert!(
        imp_mvt.num_source.contains("~ mv_student_t("),
        "expected declarative mv_student_t factor:\n{}",
        imp_mvt.num_source
    );
    let nu = 4.5_f64;
    let mu0 = [0.3, -0.6];
    let data_mvt = DataEnv::new()
        .with_dim("D", 2)
        .with_real("nu", nu)
        .with_reals("mu", mu0.to_vec())
        .with_reals("Sigma", cov.concat());
    let pts_mvt = [[0.5, 0.2], [-1.3, 0.8]].map(|z| {
        (
            ParamEnv::new().with_reals("z", z.to_vec()),
            mv_student_t_lpdf_2d(z, nu, mu0, cov),
        )
    });
    assert_same_density(&imp_mvt, &data_mvt, &pts_mvt);

    // 3. Multivariate Student-t mixture (`student_t_mix_10d` pattern).
    let t_mix = r"
data {
  int<lower=1> D;
  int<lower=1> K;
  array[K] vector[D] mu;
  vector[K] log_w;
  real<lower=0> nu;
  cov_matrix[D] Sigma;
}
parameters {
  vector[D] z;
}
model {
  vector[K] lps;
  for (k in 1:K) {
    lps[k] = log_w[k] + multi_student_t_lpdf(z | nu, mu[k], Sigma);
  }
  target += log_sum_exp(lps);
}
";
    let imported_tmix = import(t_mix);
    assert!(imported_tmix.num_source.contains("mv_student_t_mix_lpdf("));
    let tmix_data = data_gm.clone().with_real("nu", nu);
    let tmix_pts = [[0.2, -0.3], [-1.0, 0.9]].map(|z| {
        let terms: Vec<f64> = (0..3)
            .map(|k| log_w[k] + mv_student_t_lpdf_2d(z, nu, mu_mix[k], cov))
            .collect();
        (
            ParamEnv::new().with_reals("z", z.to_vec()),
            log_sum_exp_ref(&terms),
        )
    });
    assert_same_density(&imported_tmix, &tmix_data, &tmix_pts);

    // 4. General loop-built `log_sum_exp(lps)` (`val_logistic_tail_bimodal` pattern via `scan_all`).
    let logistic_mix = r"
data {
  int<lower=1> D;
  int<lower=1> K;
  matrix[K, D] mu;
  vector[K] log_w;
  vector<lower=0>[D] s;
}
parameters {
  vector[D] w;
}
model {
  vector[K] lps;
  for (k in 1:K) {
    vector[D] t = (w - mu[k]') ./ s;
    lps[k] = log_w[k] + sum(-t - 2 * log1p_exp(-t));
  }
  target += log_sum_exp(lps);
}
";
    let imported_logistic = import(logistic_mix);
    assert!(imported_logistic.num_source.contains("scan_all"));
    let s_vec = [0.8, 1.4];
    let logistic_data = DataEnv::new()
        .with_dim("D", 2)
        .with_dim("K", 3)
        .with_reals("mu", mu_mix.concat())
        .with_reals("log_w", log_w.to_vec())
        .with_reals("s", s_vec.to_vec());
    let logistic_pts = [[0.2, -0.3], [-1.1, 0.7]].map(|w| {
        let terms: Vec<f64> = (0..3)
            .map(|k| {
                let mut acc = log_w[k];
                for j in 0..2 {
                    let t = (w[j] - mu_mix[k][j]) / s_vec[j];
                    acc += -t - 2.0 * (-t).exp().ln_1p();
                }
                acc
            })
            .collect();
        (
            ParamEnv::new().with_reals("w", w.to_vec()),
            log_sum_exp_ref(&terms),
        )
    });
    assert_same_density(&imported_logistic, &logistic_data, &logistic_pts);

    // 5. Soundness refusal: unbounded `nu` in `multi_student_t_lpdf`.
    refused(
        "data { cov_matrix[2] S; vector[2] mu; } parameters { real nu; vector[2] z; }
         model { target += multi_student_t_lpdf(z | nu, mu, S); }",
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn stan_transformed_param_sampling_flat_priors_and_ssa_reassignment_match_stan() {
    // 1. `~` on transformed parameter (`sum(phi) ~ normal(...)`, `exp(a) ~ normal(...)`) + `flat()`.
    let bym = r"
data {
  int<lower=1> N;
}
parameters {
  vector[N] phi;
  real a;
}
model {
  a ~ normal(0, 1);
  exp(a) ~ normal(1, 0.5);
  sum(phi) ~ normal(0, 0.01 * N);
  target += -0.5 * dot_self(phi);
}
";
    let imp_bym = import(bym);
    assert!(imp_bym.num_source.contains("phi: real[N] ~ flat()"));
    let data = DataEnv::new().with_dim("N", 3);
    let pts = [([0.2, -0.1, 0.3], 0.4_f64), ([-0.5, 0.8, -0.2], -0.3)].map(|(phi, a)| {
        let s: f64 = phi.iter().sum();
        let dot: f64 = phi.iter().map(|v| v * v).sum();
        let lp = normal_lpdf_ref(a, 0.0, 1.0)
            + normal_lpdf_ref(a.exp(), 1.0, 0.5)
            + normal_lpdf_ref(s, 0.0, 0.03)
            - 0.5 * dot;
        (
            ParamEnv::new()
                .with_reals("phi", phi.to_vec())
                .with_real("a", a),
            lp,
        )
    });
    assert_same_density(&imp_bym, &data, &pts);

    // 2. Straight-line SSA local reassignment (`peel_reassign_three` pattern).
    let reassign = r"
data {
  int<lower=2> d;
  matrix[d, d] A;
  matrix[d, d] Q;
  vector[d] b;
  vector[d] c;
}
parameters {
  vector[d] z;
}
model {
  vector[d] u = A * z + b;
  u = Q * u + c;
  u = A * u + c;
  target += normal_lpdf(u[1] | 0, 3) + normal_lpdf(u[2:d] | 0, exp(u[1] / 2)) + 1.5;
}
";
    let imp_r = import(reassign);
    let a_m = [[1.0, 0.2], [0.0, 0.8]];
    let q_m = [[0.6, -0.8], [0.8, 0.6]];
    let bv = [0.1, -0.2];
    let cv = [0.3, 0.4];
    let data_r = DataEnv::new()
        .with_dim("d", 2)
        .with_reals("A", a_m.concat())
        .with_reals("Q", q_m.concat())
        .with_reals("b", bv.to_vec())
        .with_reals("c", cv.to_vec());
    let mv2 = |m: [[f64; 2]; 2], v: [f64; 2], s: [f64; 2]| {
        [
            m[0][0] * v[0] + m[0][1] * v[1] + s[0],
            m[1][0] * v[0] + m[1][1] * v[1] + s[1],
        ]
    };
    let pts_r = [[0.5, -0.3], [-0.7, 0.9]].map(|z| {
        let u1 = mv2(a_m, z, bv);
        let u2 = mv2(q_m, u1, cv);
        let u3 = mv2(a_m, u2, cv);
        let lp = normal_lpdf_ref(u3[0], 0.0, 3.0)
            + normal_lpdf_ref(u3[1], 0.0, (0.5 * u3[0]).exp())
            + 1.5;
        (ParamEnv::new().with_reals("z", z.to_vec()), lp)
    });
    assert_same_density(&imp_r, &data_r, &pts_r);

    // 3. Loop additive accumulator (`lp = lp + ...` inside `for`).
    let accum = r"
data {
  int<lower=1> T;
  vector[T] y;
}
parameters {
  real a;
  real log_s;
}
model {
  real lp = 0;
  for (t in 1:T) {
    lp = lp + normal_lpdf(y[t] | a * t, exp(log_s));
  }
  target += lp;
}
";
    let imp_acc = import(accum);
    let ys = [0.5, 1.3, -0.2];
    let data_acc = DataEnv::new().with_dim("T", 3).with_reals("y", ys.to_vec());
    let pts_acc = [(0.4_f64, -0.2_f64), (-0.3, 0.5)].map(|(a, ls)| {
        let s = ls.exp();
        let lp: f64 = ys
            .iter()
            .enumerate()
            .map(|(i, &y)| {
                normal_lpdf_ref(y, a * f64::from(u32::try_from(i + 1).expect("small")), s)
            })
            .sum();
        (ParamEnv::new().with_real("a", a).with_real("log_s", ls), lp)
    });
    assert_same_density(&imp_acc, &data_acc, &pts_acc);

    // 4. Soundness refusal: overwriting an unread partial definition (`log(x)`) MUST be refused!
    refused(
        "parameters { real x; } model { x ~ std_normal(); real a = log(x); a = 1; target += a; }",
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn stan_functions_integrate_ode_rk45_and_int_div_issue_201() {
    // 1. Full Lotka-Volterra ODE model imported via `functions {}` + `integrate_ode_rk45`,
    //    verified for exact log-density parity against native `ode_rk45_lotka_volterra` `.num`!
    let lv_stan = r"
functions {
  array[] real dz_dt(real t, array[] real z, array[] real theta,
                     array[] real x_r, array[] int x_i) {
    real u = z[1];
    real v = z[2];
    real alpha = theta[1];
    real beta = theta[2];
    real gamma = theta[3];
    real delta = theta[4];
    real du_dt = (alpha - beta * v) * u;
    real dv_dt = (-gamma + delta * u) * v;
    return {du_dt, dv_dt};
  }
}
data {
  int<lower=0> N;
  array[N] real ts;
  array[2] real y_init;
  array[N, 2] real<lower=0> y;
}
parameters {
  array[4] real<lower=0> theta;
  array[2] real<lower=0> z_init;
  array[2] real<lower=0> sigma;
}
transformed parameters {
  array[N, 2] real z = integrate_ode_rk45(dz_dt, z_init, 0, ts, theta,
                                          rep_array(0.0, 0), rep_array(0, 0), 1e-5, 1e-3, 5e2);
}
model {
  theta[{1, 3}] ~ normal(1, 0.5);
  theta[{2, 4}] ~ normal(0.05, 0.05);
  sigma ~ lognormal(-1, 1);
  z_init ~ lognormal(log(10), 1);
  for (k in 1:2) {
    y_init[k] ~ lognormal(log(z_init[k]), sigma[k]);
    y[:, k] ~ lognormal(log(z[:, k]), sigma[k]);
  }
}
";
    let lv_native_num = r"
model lotka_volterra[N, seq S = 2, seq P = 4](
    ts: real[N],
    y_init: positive[S],
    y: positive[N, S]
) {
    theta: positive[P] ~ flat()
    z_init: positive[S] ~ log_normal(log(10), 1)
    sigma: positive[S] ~ log_normal(-1, 1)
    potential(theta) += normal_lpdf(theta[0], 1, 0.5)
        + normal_lpdf(theta[2], 1, 0.5)
        + normal_lpdf(theta[1], 0.05, 0.05)
        + normal_lpdf(theta[3], 0.05, 0.05)
    z = ode_rk45_lotka_volterra(z_init, 0.0, ts, theta)
    plate k in S {
        observe y_init[k] ~ log_normal(log(z_init[k]), sigma[k])
        plate n in N {
            observe y[n, k] ~ log_normal(log(z[n, k]), sigma[k])
        }
    }
}
";
    let imp_lv = import(lv_stan);
    assert!(imp_lv.num_source.contains("ode_rk45(z_init, 0, ts) with |"));
    assert!(
        imp_lv
            .warnings
            .iter()
            .any(|w| w.contains("integrate_ode_rk45") && w.contains("tolerances")),
        "expected explicit ODE tolerance warning, got: {:?}",
        imp_lv.warnings
    );
    let native_lv = compile_source(
        lv_native_num,
        &ModuleRegistry::new(),
        Some("lotka_volterra"),
    )
    .expect("compile native LV");

    let data_lv = DataEnv::new()
        .with_dim("N", 3)
        .with_reals("ts", vec![1.0, 2.0, 3.0])
        .with_reals("y_init", vec![30.0, 4.0])
        .with_reals("y", vec![47.2, 6.1, 70.2, 9.8, 77.4, 35.2]);
    let pts_lv = [
        ([0.55, 0.028, 0.84, 0.026], [33.0, 5.5], [0.25, 0.25]),
        ([0.62, 0.032, 0.78, 0.022], [28.0, 4.5], [0.35, 0.30]),
    ];
    let mut diffs = Vec::new();
    for (theta, z_init, sigma) in pts_lv {
        let params = ParamEnv::new()
            .with_reals("theta", theta.to_vec())
            .with_reals("z_init", z_init.to_vec())
            .with_reals("sigma", sigma.to_vec());
        let got_density = log_density(&imp_lv, &data_lv, &params);
        let ref_density = match RefInterpreter::new(&native_lv).eval_log_density(&data_lv, &params)
        {
            numenomics_model::Outcome::Finite(v) => v,
            other => panic!("native LV eval failed: {other:?}"),
        };
        diffs.push(got_density - ref_density);
    }
    for d in &diffs {
        assert!(
            d.abs() < 1e-6,
            "Lotka-Volterra imported vs native log-density mismatch: diffs={diffs:?}\n{}",
            imp_lv.num_source
        );
    }

    // 2. Pure helper function in `functions {}` inlines cleanly; impure/recursive refused.
    let helper_stan = r"
functions {
  real sq_shift(real x) {
    real y = x + 1.5;
    return square(y);
  }
}
parameters {
  real a;
}
model {
  a ~ std_normal();
  target += -0.5 * sq_shift(a);
}
";
    let imp_h = import(helper_stan);
    let pts_h = [0.2_f64, -1.1].map(|a| {
        let lp = normal_lpdf_ref(a, 0.0, 1.0) - 0.5 * (a + 1.5).powi(2);
        (ParamEnv::new().with_real("a", a), lp)
    });
    assert_same_density(&imp_h, &DataEnv::new(), &pts_h);

    // 3. Stan integer division (`int / int` and `%/%`) remains soundly refused (#201).
    refused(
        "data { int a; int b; } parameters { real x; }
         model { x ~ normal(a / b, 1); }",
    );
    refused(
        "data { int a; int b; } parameters { real x; }
         model { x ~ normal(a %/% b, 1); }",
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn review_295_negative_controls_for_slices_and_function_overloads() {
    // 1. Nested masked slices inside expressions MUST fail closed (never drop upper bound `K`!).
    for stan in [
        "data { int<lower=1> N; int<lower=1> K; }
         parameters { vector[N] x; }
         model { x ~ std_normal(); target += -0.5 * square(x[:K]); }",
        "data { int<lower=1> N; int<lower=1> K; }
         parameters { vector[N] x; }
         model { x ~ std_normal(); exp(x[:K]) ~ normal(0, 1); }",
        "data { int<lower=1> N; int<lower=1> K; vector[N] y; }
         parameters { vector[N] x; }
         model { x ~ std_normal(); y[:K] - x[:K] ~ normal(0, 1); }",
        "data { int<lower=1> N; int<lower=1> A; int<lower=1> K; vector[N] y; vector[N] z; }
         parameters { real b; }
         model { b ~ std_normal(); y[A:] ~ normal(b * z[:K], 1); }",
    ] {
        refused(stan);
    }

    // 2. Data-valued or mismatched slice bounds MUST fail closed (never silently misalign!).
    for stan in [
        "data { int<lower=1> N; int<lower=1> A; int<lower=1> K; int<lower=1> B; int<lower=1> P; vector[N] y; }
         parameters { vector[N] mu; }
         model { mu ~ std_normal(); y[A:K] ~ normal(mu[B:P], 1); }",
        "data { int<lower=1> N; int<lower=1> A; int<lower=1> K; vector[N] y; vector[N] x; }
         parameters { real<lower=0> s; }
         model { s ~ exponential(1); y[A:K] ~ normal(x[1:(K - A + 1)], s); }",
        "data { int<lower=1> N; vector[N] y; vector[N] x; }
         parameters { real<lower=0> s; }
         model { s ~ exponential(1); y[2:N] ~ normal(x, s); }",
    ] {
        refused(stan);
    }

    // Exact aligned data-valued slice `y[A:K] ~ normal(mu[A:K], 1)` (zero shift, identical bounds)
    // MUST still succeed and match Stan's exact density!
    let aligned = r"
data {
  int<lower=1> N;
  int<lower=1> A;
  int<lower=1> K;
  vector[N] y;
}
parameters {
  vector[N] mu;
}
model {
  mu ~ std_normal();
  y[A:K] ~ normal(mu[A:K], 1);
}
";
    let imp_aligned = import(aligned);
    let ys = [1.0, 2.0, 3.0, 4.0];
    let data_al = DataEnv::new()
        .with_dim("N", 4)
        .with_ints("A", vec![2])
        .with_ints("K", vec![3])
        .with_reals("y", ys.to_vec());
    let pts_al = [[0.1, 0.2, 0.3, 0.4], [-0.5, 1.5, -1.0, 2.5]].map(|mu: [f64; 4]| {
        let mut lp: f64 = mu.iter().map(|&m| normal_lpdf_ref(m, 0.0, 1.0)).sum();
        // Only indices 1 and 2 (1-based 2..=3) enter the likelihood.
        lp += normal_lpdf_ref(ys[1], mu[1], 1.0) + normal_lpdf_ref(ys[2], mu[2], 1.0);
        (ParamEnv::new().with_reals("mu", mu.to_vec()), lp)
    });
    assert_same_density(&imp_aligned, &data_al, &pts_al);

    // 3. Chained slice-then-index (`x[L:N][g]`) MUST fail closed (never drop lower bound `L`!).
    for stan in [
        "data { int<lower=1> N; int<lower=1> L; int<lower=1> M; array[M] int<lower=1, upper=N> g; vector[M] y; }
         parameters { vector[N] x; }
         model { x ~ std_normal(); y ~ normal(x[L:N][g], 1); }",
        "data { int<lower=1> N; int<lower=1> L; int<lower=1> g; real y; }
         parameters { vector[N] x; }
         model { x ~ std_normal(); y ~ normal(x[L:N][g], 1); }",
    ] {
        refused(stan);
    }

    // 4. `num_elements` / `size` / `rows` on a masked slice MUST fail closed (never return full `N`!).
    for func in ["num_elements", "size", "rows"] {
        refused(&format!(
            "data {{ int<lower=1> N; int<lower=1> K; vector[N] x; }}
             parameters {{ real a; }}
             model {{ a ~ std_normal(); target += {func}(x[1:K]) * a; }}"
        ));
    }

    // 5. Overloaded functions and argument-type mismatches in `functions {}` MUST fail closed!
    // (a) Two pure overloads with the same name
    let (c1, ..) = refused(
        "functions {
           real h(real x) { return x + 1; }
           real h(int x) { return x + 2; }
         }
         parameters { real a; }
         model { a ~ std_normal(); target += h(a); }",
    );
    assert!(c1.contains("overloaded"), "got `{c1}`");

    // (b) Pure scalar overload + impure vector overload with the same name
    let (c2, ..) = refused(
        "functions {
           real h(real x) { return x + 1; }
           vector h(vector x) { if (rows(x) > 1) return x; return x; }
         }
         data { int<lower=1> N; }
         parameters { vector[N] v; }
         model { v ~ std_normal(); target += sum(h(v)); }",
    );
    assert!(c2.contains("overloaded"), "got `{c2}`");

    // (c) Single pure scalar function called with a vector argument (type mismatch)
    let (c3, ..) = refused(
        "functions {
           real h(real x) { return x + 1; }
         }
         data { int<lower=1> N; }
         parameters { vector[N] v; }
         model { v ~ std_normal(); target += sum(h(v)); }",
    );
    assert!(c3.contains("type mismatch"), "got `{c3}`");

    // (d) Single pure `real` function called with an `int` argument promotes cleanly (`1 / 2 == 0.5`).
    let promoted = import(
        "functions {
           real half_plus(real x, real y) { return x / 2 + y; }
         }
         parameters { real a; }
         model { a ~ std_normal(); target += half_plus(1, a); }",
    );
    assert_same_density(
        &promoted,
        &DataEnv::new(),
        &[
            (
                ParamEnv::new().with_real("a", 0.3),
                normal_lpdf_ref(0.3, 0.0, 1.0) + 0.5 + 0.3,
            ),
            (
                ParamEnv::new().with_real("a", -1.2),
                normal_lpdf_ref(-1.2, 0.0, 1.0) + 0.5 - 1.2,
            ),
        ],
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn review_295_sliced_arg_support_safe_dummies_uniform_and_tuple_fns() {
    let poisson_lpmf = |k: u32, rate: f64| -> f64 {
        let kf = f64::from(k);
        let log_fact: f64 = (1..=k).map(|i| f64::from(i).ln()).sum();
        kf * rate.ln() - rate - log_fact
    };
    let exp_lpdf = |x: f64, rate: f64| -> f64 { rate.ln() - rate * x };

    // 1. Sliced positive scale parameter: `y[1:K] ~ normal(0, s[1:K])` must use a positive
    // dummy (`1.0`, not `0.0`) outside the mask so evaluation is finite and exact.
    let sliced_scale = import(
        "data { int<lower=1> N; int<lower=1> K; vector[N] y; }
         parameters { vector<lower=0>[N] s; }
         model { s ~ exponential(1); y[1:K] ~ normal(0, s[1:K]); }",
    );
    let ys = [0.5, -1.2, 99.0, -50.0];
    let data_scale = DataEnv::new()
        .with_dim("N", 4)
        .with_ints("K", vec![2])
        .with_reals("y", ys.to_vec());
    let pts_scale = [[0.8, 1.5, 2.0, 0.4], [1.2, 0.7, 0.5, 3.0]].map(|s: [f64; 4]| {
        let mut lp: f64 = s.iter().map(|&v| exp_lpdf(v, 1.0)).sum();
        lp += normal_lpdf_ref(ys[0], 0.0, s[0]) + normal_lpdf_ref(ys[1], 0.0, s[1]);
        (ParamEnv::new().with_reals("s", s.to_vec()), lp)
    });
    assert_same_density(&sliced_scale, &data_scale, &pts_scale);

    // 2. Shifted location + sliced data scale with out-of-slice `se[1] = 0.0`:
    // `y[2:N] ~ normal(mu[1:(N - 1)], se[2:N])` must not trip `OutsideSupport` on `se[1]`.
    let shifted_se = import(
        "data { int<lower=2> N; vector[N] y; vector[N] se; }
         parameters { vector[N] mu; }
         model { mu ~ std_normal(); y[2:N] ~ normal(mu[1:(N - 1)], se[2:N]); }",
    );
    let ys_sh = [-999.0, 1.0, -0.5, 2.2];
    let se_sh = [0.0, 0.5, 1.2, 0.8];
    let data_sh = DataEnv::new()
        .with_dim("N", 4)
        .with_reals("y", ys_sh.to_vec())
        .with_reals("se", se_sh.to_vec());
    let pts_sh = [[0.2, -0.4, 1.1, 0.7], [-0.5, 0.9, -0.3, 1.5]].map(|mu: [f64; 4]| {
        let mut lp: f64 = mu.iter().map(|&m| normal_lpdf_ref(m, 0.0, 1.0)).sum();
        for i in 1..4 {
            lp += normal_lpdf_ref(ys_sh[i], mu[i - 1], se_sh[i]);
        }
        (ParamEnv::new().with_reals("mu", mu.to_vec()), lp)
    });
    assert_same_density(&shifted_se, &data_sh, &pts_sh);

    // 3. Sliced positive rate parameter: `y[1:K] ~ poisson(r[1:K])` with out-of-slice
    // negative sentinel `y[K+1..N] = -1` must guard both `y` and `r` cleanly.
    let sliced_pois = import(
        "data { int<lower=1> N; int<lower=1> K; array[N] int y; }
         parameters { vector<lower=0>[N] r; }
         model { r ~ exponential(1); y[1:K] ~ poisson(r[1:K]); }",
    );
    let y_pois = [2i64, 5, -1, -7];
    let data_pois = DataEnv::new()
        .with_dim("N", 4)
        .with_ints("K", vec![2])
        .with_ints("y", y_pois.to_vec());
    let pts_pois = [[1.5, 4.0, 0.3, 2.0], [3.2, 2.5, 1.1, 0.9]].map(|r: [f64; 4]| {
        let mut lp: f64 = r.iter().map(|&v| exp_lpdf(v, 1.0)).sum();
        lp += poisson_lpmf(2, r[0]) + poisson_lpmf(5, r[1]);
        (ParamEnv::new().with_reals("r", r.to_vec()), lp)
    });
    assert_same_density(&sliced_pois, &data_pois, &pts_pois);

    // 4. Sliced unit-interval probability parameter: `y[1:K] ~ bernoulli(p[1:K])`
    // must use `0.5` (not `0.0`) outside the mask.
    let sliced_bern = import(
        "data { int<lower=1> N; int<lower=1> K; array[N] int y; }
         parameters { vector<lower=0, upper=1>[N] p; }
         model { p ~ beta(2, 2); y[1:K] ~ bernoulli(p[1:K]); }",
    );
    let y_bern = [1i64, 0, -1, 9];
    let data_bern = DataEnv::new()
        .with_dim("N", 4)
        .with_ints("K", vec![2])
        .with_ints("y", y_bern.to_vec());
    let beta22_lpdf = |x: f64| -> f64 { 6.0_f64.ln() + x.ln() + (1.0 - x).ln() };
    let pts_bern = [[0.25, 0.75, 0.4, 0.6], [0.8, 0.3, 0.5, 0.2]].map(|p: [f64; 4]| {
        let mut lp: f64 = p.iter().map(|&v| beta22_lpdf(v)).sum();
        lp += p[0].ln() + (1.0 - p[1]).ln();
        (ParamEnv::new().with_reals("p", p.to_vec()), lp)
    });
    assert_same_density(&sliced_bern, &data_bern, &pts_bern);

    // 5. Sliced uniform observations:
    // (a) Data bounds with out-of-slice values outside `[lo, hi]` guard safely via midpoint.
    let sliced_unif_data = import(
        "data { int<lower=1> N; int<lower=1> K; real lo; real hi; vector[N] y; }
         parameters { real a; }
         model { a ~ std_normal(); y[1:K] ~ uniform(lo, hi); }",
    );
    let data_unif = DataEnv::new()
        .with_dim("N", 4)
        .with_ints("K", vec![2])
        .with_reals("lo", vec![10.0])
        .with_reals("hi", vec![14.0])
        .with_reals("y", vec![11.0, 13.5, -50.0, 999.0]);
    let pts_unif = [0.2, -1.1].map(|a| {
        let lp = normal_lpdf_ref(a, 0.0, 1.0) - 2.0 * (4.0_f64).ln();
        (ParamEnv::new().with_real("a", a), lp)
    });
    assert_same_density(&sliced_unif_data, &data_unif, &pts_unif);

    // (b) Parameter-dependent uniform bounds or sliced uniform bounds MUST fail closed
    // rather than evaluating masked-out observations to `-inf`.
    refused(
        "data { int<lower=1> N; int<lower=1> K; vector[N] y; }
         parameters { real<lower=0> u; }
         model { u ~ exponential(1); y[1:K] ~ uniform(0, u); }",
    );
    refused(
        "data { int<lower=1> N; int<lower=1> K; vector[N] y; vector[N] lo; vector[N] hi; }
         parameters { real a; }
         model { a ~ std_normal(); y[1:K] ~ uniform(lo[1:K], hi[1:K]); }",
    );

    // 6. `tuple(...)`-returning functions in `functions {}` must record their real function name
    // (never `"tuple"`), and must not interfere with pure functions in the same block.
    let (construct, ..) = refused(
        "functions {
           tuple(real, real) pair_fn(real x) { return (x, x); }
           tuple(int, real) other_fn(int k) { return (k, 1.0); }
         }
         parameters { real a; }
         model { a ~ std_normal(); target += pair_fn(a); }",
    );
    assert!(
        construct.contains("pair_fn") && !construct.contains("tuple"),
        "expected refusal naming `pair_fn`, got `{construct}`"
    );
    let with_tuple_sibling = import(
        "functions {
           tuple(real, real) pair_fn(real x) { return (x, x); }
           real add_one(real x) { return x + 1; }
         }
         parameters { real a; }
         model { a ~ std_normal(); target += add_one(a); }",
    );
    assert_same_density(
        &with_tuple_sibling,
        &DataEnv::new(),
        &[
            (
                ParamEnv::new().with_real("a", 0.4),
                normal_lpdf_ref(0.4, 0.0, 1.0) + 1.4,
            ),
            (
                ParamEnv::new().with_real("a", -0.8),
                normal_lpdf_ref(-0.8, 0.0, 1.0) + 0.2,
            ),
        ],
    );
}

// ---- Issue #201 Part 2: Stan integer division, multi_student_t_cholesky,
// ---- loop mixture accumulators (`lps[k] +=`), and frontier_dev 6/6 parity ---

#[test]
#[allow(clippy::too_many_lines)]
fn stan_integer_division_truncates_toward_zero_and_refuses_runtime_issue_201() {
    // 1. Positive and negative compile-time `int / int` and `int %/% int` truncate toward zero
    //    (e.g. `1 / 2 == 0`, `-3 / 2 == -1`, `3 / -2 == -1`, `-3 / -2 == 1`, NEVER real `0.5`/`-1.5`
    //    and NEVER floor `-2`).
    let cases = [
        ("1 / 2", 0.0),
        ("-1 / 2", 0.0),
        ("3 / 2", 1.0),
        ("-3 / 2", -1.0),
        ("3 / -2", -1.0),
        ("-3 / -2", 1.0),
        ("0 / -5", 0.0),
        ("4 / 2", 2.0),
        ("-7 / 3", -2.0),
        ("7 / -3", -2.0),
        ("-7 / -3", 2.0),
        ("1 %/% 2", 0.0),
        ("(-3) %/% 2", -1.0),
        ("3 %/% (-2)", -1.0),
        ("(-3) %/% (-2)", 1.0),
        ("{1, 2}[1] / 2", 0.0),
        ("{-3, 2}[1] / 2", -1.0),
        ("{1, 2.0}[1] / 2", 0.5),
        ("[1, 2][1] / 2", 0.5),
        ("fmin(1, 2) / 2", 0.5),
        ("fmax(3, 2) / 2", 1.5),
        ("rep_vector(1, 3)[1] / 2", 0.5),
        ("ones_vector(3)[2] / 2", 0.5),
        ("rep_matrix(1, 2, 3)[1, 2] / 2", 0.5),
        ("to_vector({1, 2})[1] / 2", 0.5),
        ("to_row_vector({1, 2})[1] / 2", 0.5),
        ("sum(to_vector({1, 2})) / 2", 1.5),
        ("mean({1, 2})", 1.5),
        ("mean([1, 2])", 1.5),
        ("fabs(-3) / 2", 1.5),
        ("abs(-3) / 2", 1.0),
    ];
    for (expr, expected) in cases {
        let stan = format!(
            "parameters {{ real x; }}
             model {{ x ~ std_normal(); target += x * ({expr}); }}"
        );
        let imported = import(&stan);
        let pts = [0.25_f64, -1.4].map(|x| {
            (
                ParamEnv::new().with_real("x", x),
                normal_lpdf_ref(x, 0.0, 1.0) + expected * x,
            )
        });
        assert_same_density(&imported, &DataEnv::new(), &pts);
    }

    // 2. Constant integer division in static dimension sizes (`vector[6 / 2]`).
    let dim_div = import(
        "parameters { vector[6 / 2] x; }
         model { x ~ std_normal(); }",
    );
    assert_same_density(
        &dim_div,
        &DataEnv::new(),
        &[
            (
                ParamEnv::new().with_reals("x", vec![0.1, -0.2, 0.3]),
                normal_lpdf_ref(0.1, 0.0, 1.0)
                    + normal_lpdf_ref(-0.2, 0.0, 1.0)
                    + normal_lpdf_ref(0.3, 0.0, 1.0),
            ),
            (
                ParamEnv::new().with_reals("x", vec![-1.0, 0.5, 0.8]),
                normal_lpdf_ref(-1.0, 0.0, 1.0)
                    + normal_lpdf_ref(0.5, 0.0, 1.0)
                    + normal_lpdf_ref(0.8, 0.0, 1.0),
            ),
        ],
    );

    // 3. `functions {}` integer & real parameter, local, and return-type coercion semantics:
    //    - `int` param/return keeps integer division (`idiv(-3, 2) == -1`, `id_int(-3) / 2 == -1`)
    //    - `real` return / `real` local / `array[] real` param promotes `int -> real` (`-1.5`)
    let fn_stan = r"
functions {
  int idiv(int a, int b) {
    return a / b;
  }
  int id_int(int a) {
    return a;
  }
  real to_real_ret(int a) {
    return a;
  }
  real local_real_div(int a) {
    real y = a;
    return y / 2;
  }
  real first_half(array[] real xs) {
    return xs[1] / 2;
  }
}
data {
  array[2] int g;
}
parameters {
  real x;
}
model {
  x ~ std_normal();
  target += x * (idiv(1, 2) + idiv(-3, 2) + id_int(-3) / 2
                 + to_real_ret(-3) / 2 + local_real_div(-3) + first_half(g));
}
";
    let imp_fn = import(fn_stan);
    // idiv(1, 2) = 0, idiv(-3, 2) = -1, id_int(-3) / 2 = -1,
    // to_real_ret(-3) / 2 = -1.5, local_real_div(-3) = -1.5, first_half({3, 5}) = 1.5
    // Total multiplier = 0 - 1 - 1 - 1.5 - 1.5 + 1.5 = -3.5.
    let data_fn = DataEnv::new().with_ints("g", vec![3, 5]);
    let pts_fn = [0.4_f64, -1.2].map(|x| {
        (
            ParamEnv::new().with_real("x", x),
            normal_lpdf_ref(x, 0.0, 1.0) - 3.5 * x,
        )
    });
    assert_same_density(&imp_fn, &data_fn, &pts_fn);

    // 4. Runtime `fmin(n, 5) / 2` returns `real` (NOT over-refused as integer division)
    //    and `integrate_ode_rk45` coerces integer literal `theta = {1, 3}` to `array[] real`
    //    so `theta[1] / 2 == 0.5` (NOT truncated `0`).
    let fmin_runtime = import(
        "data { int n; }
         parameters { real x; }
         model { x ~ std_normal(); target += x * (fmin(n, 5) / 2); }",
    );
    assert_same_density(
        &fmin_runtime,
        &DataEnv::new().with_ints("n", vec![3]),
        &[
            (
                ParamEnv::new().with_real("x", 0.4),
                normal_lpdf_ref(0.4, 0.0, 1.0) + 1.5 * 0.4,
            ),
            (
                ParamEnv::new().with_real("x", -1.2),
                normal_lpdf_ref(-1.2, 0.0, 1.0) + 1.5 * -1.2,
            ),
        ],
    );

    // Linear ODE dy/dt = (theta[1] / 2) * y with theta = {1, 3} => y(t) = y0 * exp(0.5 * t).
    let ode_int_theta = import(
        "functions {
           array[] real lin_rhs(real t, array[] real y, array[] real theta,
                                array[] real x_r, array[] int x_i) {
             return {(theta[1] / 2) * y[1]};
           }
         }
         data {
           int<lower=1> N;
           array[N] real ts;
           array[N] real y_obs;
         }
         parameters {
           array[1] real<lower=0> y0;
         }
         transformed parameters {
           array[N, 1] real y_hat = integrate_ode_rk45(
               lin_rhs, y0, 0, ts, {1, 3}, rep_array(0.0, 0), rep_array(0, 0));
         }
         model {
           y0 ~ lognormal(0, 1);
           for (n in 1:N) {
             y_obs[n] ~ normal(y_hat[n, 1], 1);
           }
         }",
    );
    let ts_ode = [0.5_f64, 1.0];
    let y_obs_ode = [1.4_f64, 2.0];
    let data_ode = DataEnv::new()
        .with_dim("N", 2)
        .with_reals("ts", ts_ode.to_vec())
        .with_reals("y_obs", y_obs_ode.to_vec());
    let pts_ode = [1.0_f64, 1.8].map(|y0| {
        let lp_prior = -y0.ln() - 0.5 * y0.ln().powi(2) - 0.5 * (2.0 * PI).ln();
        let lp_lik: f64 = ts_ode
            .iter()
            .zip(y_obs_ode)
            .map(|(&t, yo)| normal_lpdf_ref(yo, y0 * (0.5 * t).exp(), 1.0))
            .sum();
        (
            ParamEnv::new().with_reals("y0", vec![y0]),
            lp_prior + lp_lik,
        )
    });
    assert_same_density(&ode_int_theta, &data_ode, &pts_ode);

    // 5. Soundness refusals: runtime `int / int` (data, loop variable, int array element,
    //    int function param/return on runtime data), 32-bit Stan `int` overflow, and division by zero.
    for bad in [
        "parameters { real x; } model { x ~ std_normal(); target += x * (1 / 0); }",
        "parameters { real x; } model { x ~ std_normal(); target += x * (-3 / 0); }",
        "parameters { real x; } model { x ~ std_normal(); target += x * (1 %/% 0); }",
        "parameters { real x; } model { x ~ std_normal(); target += x * ((2000000000 + 2000000000) / 2); }",
        "parameters { real x; } model { x ~ std_normal(); target += x * (2147483648 / 2); }",
        "data { int n; } parameters { real x; } model { x ~ std_normal(); target += x * (n / 2); }",
        "data { int n; } parameters { real x; } model { x ~ std_normal(); target += x * (n %/% 2); }",
        "data { int<lower=1> K; } parameters { real x; }
         model { x ~ std_normal(); for (k in 1:K) target += x * (k / 2); }",
        "data { int<lower=1> K; array[K] int g; } parameters { real x; }
         model { x ~ std_normal(); for (k in 1:K) target += x * (g[k] / 2); }",
        "functions { int id_int(int a) { return a; } }
         data { int n; } parameters { real x; }
         model { x ~ std_normal(); target += x * (id_int(n) / 2); }",
        "functions { int idiv(int a, int b) { return a / b; } }
         data { int n; } parameters { real x; }
         model { x ~ std_normal(); target += x * idiv(n, 2); }",
        "functions { int bad_ret(real a) { return a; } }
         parameters { real x; }
         model { x ~ std_normal(); target += bad_ret(x); }",
    ] {
        refused(bad);
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn stan_multi_student_t_cholesky_and_mixtures_match_ref_and_compiled_grad() {
    // L = [[1.2, 0.0], [0.5, 0.9]] => Sigma = L L' = [[1.44, 0.60], [0.60, 1.06]]
    let l_mat = [[1.2_f64, 0.0], [0.5, 0.9]];
    let cov = [
        [l_mat[0][0] * l_mat[0][0], l_mat[0][0] * l_mat[1][0]],
        [
            l_mat[1][0] * l_mat[0][0],
            l_mat[1][0] * l_mat[1][0] + l_mat[1][1] * l_mat[1][1],
        ],
    ];
    let nu = 3.5_f64;
    let mu0 = [0.4, -0.7];

    // 1. Standalone `target += multi_student_t_cholesky_lpdf(z | nu, mu, L)` with
    //    `RefInterpreter` + `CompiledDensity` density & exact AD gradient parity.
    let mvt_chol = r"
data {
  int<lower=1> D;
  real<lower=0> nu;
  vector[D] mu;
  cholesky_factor_cov[D] L;
}
parameters {
  vector[D] z;
}
model {
  target += multi_student_t_cholesky_lpdf(z | nu, mu, L);
}
";
    let imp_chol = import(mvt_chol);
    let ref_data = DataEnv::new()
        .with_dim("D", 2)
        .with_real("nu", nu)
        .with_reals("mu", mu0.to_vec())
        .with_reals("L", l_mat.concat());
    let bound_data = BoundData::new()
        .with_dim("D", 2)
        .with_reals("nu", vec![nu])
        .with_reals("mu", mu0.to_vec())
        .with_reals("L", l_mat.concat());
    assert_compiled_parity(
        &imp_chol,
        &ref_data,
        &bound_data,
        "z",
        &[vec![0.4, -0.7], vec![1.1, 0.3], vec![-0.9, 1.4]],
        |q| mv_student_t_lpdf_2d([q[0], q[1]], nu, mu0, cov),
    );

    // 2. Sampling form `z ~ multi_student_t_cholesky(nu, mu, cholesky_decompose(Sigma))`
    //    simplifies directly to declarative `z ~ mv_student_t(nu, mu, Sigma)`.
    let mvt_decomp = r"
data {
  int<lower=1> D;
  real<lower=0> nu;
  vector[D] mu;
  cov_matrix[D] Sigma;
}
parameters {
  vector[D] z;
}
model {
  z ~ multi_student_t_cholesky(nu, mu, cholesky_decompose(Sigma));
}
";
    let imp_decomp = import(mvt_decomp);
    assert!(
        imp_decomp.num_source.contains("~ mv_student_t("),
        "expected declarative mv_student_t factor:\n{}",
        imp_decomp.num_source
    );
    let ref_cov = DataEnv::new()
        .with_dim("D", 2)
        .with_real("nu", nu)
        .with_reals("mu", mu0.to_vec())
        .with_reals("Sigma", cov.concat());
    let bound_cov = BoundData::new()
        .with_dim("D", 2)
        .with_reals("nu", vec![nu])
        .with_reals("mu", mu0.to_vec())
        .with_reals("Sigma", cov.concat());
    assert_compiled_parity(
        &imp_decomp,
        &ref_cov,
        &bound_cov,
        "z",
        &[vec![0.2, -0.5], vec![-1.2, 0.8]],
        |q| mv_student_t_lpdf_2d([q[0], q[1]], nu, mu0, cov),
    );

    // 3. Loop-built mixture using `multi_student_t_cholesky_lpdf` + `log_sum_exp(lps)`.
    let mu_mix = [[-1.1, 0.4], [1.3, -0.6], [0.2, 1.0]];
    let log_w = [0.25_f64.ln(), 0.45_f64.ln(), 0.30_f64.ln()];
    let mix_chol = r"
data {
  int<lower=1> D;
  int<lower=1> K;
  real<lower=0> nu;
  array[K] vector[D] mu;
  vector[K] log_w;
  cholesky_factor_cov[D] L;
}
parameters {
  vector[D] z;
}
model {
  vector[K] lps;
  for (k in 1:K) {
    lps[k] = log_w[k] + multi_student_t_cholesky_lpdf(z | nu, mu[k], L);
  }
  target += log_sum_exp(lps);
}
";
    let imp_mix_chol = import(mix_chol);
    let ref_mix = DataEnv::new()
        .with_dim("D", 2)
        .with_dim("K", 3)
        .with_real("nu", nu)
        .with_reals("mu", mu_mix.concat())
        .with_reals("log_w", log_w.to_vec())
        .with_reals("L", l_mat.concat());
    let bound_mix = BoundData::new()
        .with_dim("D", 2)
        .with_dim("K", 3)
        .with_reals("nu", vec![nu])
        .with_reals("mu", mu_mix.concat())
        .with_reals("log_w", log_w.to_vec())
        .with_reals("L", l_mat.concat());
    assert_compiled_parity(
        &imp_mix_chol,
        &ref_mix,
        &bound_mix,
        "z",
        &[vec![0.3, -0.2], vec![-0.8, 0.9]],
        |q| {
            let terms: Vec<f64> = (0..3)
                .map(|k| log_w[k] + mv_student_t_lpdf_2d([q[0], q[1]], nu, mu_mix[k], cov))
                .collect();
            log_sum_exp_ref(&terms)
        },
    );

    // 4. `p=3` non-diagonal `multi_student_t_cholesky_lpdf` with ALL arguments (`nu`, `mu`, `L`, `z`)
    //    parameter-dependent: verify `RefInterpreter` vs `CompiledDensity` density AND AD gradient
    //    against central finite differences across all unconstrained coordinates.
    let mvt_chol_p3_params = r"
parameters {
  real<lower=0> nu;
  vector[3] mu;
  vector<lower=0>[3] tau;
  cholesky_factor_corr[3] L_Omega;
  vector[3] z;
}
model {
  nu ~ exponential(0.2);
  mu ~ std_normal();
  tau ~ exponential(1);
  L_Omega ~ lkj_corr_cholesky(2);
  matrix[3, 3] L = diag_pre_multiply(tau, L_Omega);
  target += multi_student_t_cholesky_lpdf(z | nu, mu, L);
}
";
    let imp_p3 = import(mvt_chol_p3_params);
    let plan_p3 = compile_plan(&imp_p3.model, CompileOptions::default()).expect("compile p=3 plan");
    let post_p3 = numenomics_passes::ReducedPosterior::bind(plan_p3, &BoundData::new())
        .expect("bind p=3 posterior");
    let mut scratch_p3 = numenomics_passes::ReducedScratch::default();
    // Unconstrained layout: nu (1) + mu (3) + tau (3) + L_Omega (3*(3-1)/2 = 3) + z (3) = 13.
    let q_pts = [
        vec![
            1.2, 0.3, -0.4, 0.5, 0.1, -0.2, 0.3, 0.35, -0.25, 0.4, 0.6, -0.5, 0.2,
        ],
        vec![
            0.7, -0.2, 0.6, -0.1, -0.3, 0.4, -0.1, -0.4, 0.3, -0.2, -0.7, 0.4, 0.9,
        ],
    ];
    let h = 1e-6_f64;
    for q in &q_pts {
        let mut grad = vec![0.0_f64; q.len()];
        let lp = match post_p3.eval_value_grad(q, &mut grad, &mut scratch_p3) {
            numenomics_model::Outcome::Finite(v) => v,
            other => panic!("p=3 multi_student_t_cholesky eval failed: {other:?}"),
        };
        assert!(lp.is_finite());
        for j in 0..q.len() {
            let mut qp = q.clone();
            let mut qm = q.clone();
            qp[j] += h;
            qm[j] -= h;
            let lp_p = match post_p3.eval_value(&qp, &mut scratch_p3) {
                numenomics_model::Outcome::Finite(v) => v,
                other => panic!("p=3 +h failed: {other:?}"),
            };
            let lp_m = match post_p3.eval_value(&qm, &mut scratch_p3) {
                numenomics_model::Outcome::Finite(v) => v,
                other => panic!("p=3 -h failed: {other:?}"),
            };
            let fd = (lp_p - lp_m) / (2.0 * h);
            let scale = 1.0 + fd.abs();
            assert!(
                (grad[j] - fd).abs() < 1e-5 * scale,
                "p=3 AD grad[{j}]={} != FD {} (lp={lp})\n{}",
                grad[j],
                fd,
                imp_p3.num_source
            );
        }
    }

    // Also check exact RefInterpreter vs analytical value on a concrete non-diagonal 3x3 factor.
    let nu3 = 4.2_f64;
    let mu3 = [0.2, -0.5, 0.7];
    let tau3 = [1.1_f64, 0.8, 1.3];
    // Lower-triangular correlation Cholesky L_Omega with non-zero off-diagonals
    let r21 = 0.4_f64;
    let r22 = (1.0 - r21 * r21).sqrt();
    let r31 = -0.3_f64;
    let r32 = 0.5_f64;
    let r33 = (1.0 - r31 * r31 - r32 * r32).sqrt();
    let l_omega3 = [1.0, 0.0, 0.0, r21, r22, 0.0, r31, r32, r33];
    let l3 = [
        tau3[0],
        0.0,
        0.0,
        tau3[1] * r21,
        tau3[1] * r22,
        0.0,
        tau3[2] * r31,
        tau3[2] * r32,
        tau3[2] * r33,
    ];
    let mvt3_analytical = |z: [f64; 3]| -> f64 {
        let d0 = z[0] - mu3[0];
        let d1 = z[1] - mu3[1];
        let d2 = z[2] - mu3[2];
        let w0 = d0 / l3[0];
        let w1 = (d1 - l3[3] * w0) / l3[4];
        let w2 = (d2 - l3[6] * w0 - l3[7] * w1) / l3[8];
        let quad = w0 * w0 + w1 * w1 + w2 * w2;
        let log_det = l3[0].ln() + l3[4].ln() + l3[8].ln();
        lgamma_ref(f64::midpoint(nu3, 3.0))
            - lgamma_ref(0.5 * nu3)
            - 1.5 * (nu3 * PI).ln()
            - log_det
            - f64::midpoint(nu3, 3.0) * (quad / nu3).ln_1p()
    };
    let pts_p3_ref = [[0.8, -0.1, 1.2], [-0.6, 0.9, -0.3]].map(|z| {
        (
            ParamEnv::new()
                .with_real("nu", nu3)
                .with_reals("mu", mu3.to_vec())
                .with_reals("tau", tau3.to_vec())
                .with_reals("L_Omega", l_omega3.to_vec())
                .with_reals("z", z.to_vec()),
            mvt3_analytical(z),
        )
    });
    assert_same_density(&imp_p3, &DataEnv::new(), &pts_p3_ref);

    // 5. Soundness refusals: unproven parameter factor and unbounded `nu`.
    refused(
        "data { vector[2] mu; real<lower=0> nu; }
         parameters { vector[2] z; matrix[2, 2] L; }
         model { target += multi_student_t_cholesky_lpdf(z | nu, mu, L); }",
    );
    refused(
        "data { vector[2] mu; cholesky_factor_cov[2] L; }
         parameters { real nu; vector[2] z; }
         model { target += multi_student_t_cholesky_lpdf(z | nu, mu, L); }",
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn stan_loop_mixture_accumulators_and_array_vector_lse_match_ref_and_compiled_grad() {
    let cov = [[1.4, 0.35], [0.35, 0.9]];
    let l_mat = [[1.2_f64, 0.0], [0.4, 0.85]];
    let l_cov = [
        [l_mat[0][0] * l_mat[0][0], l_mat[0][0] * l_mat[1][0]],
        [
            l_mat[1][0] * l_mat[0][0],
            l_mat[1][0] * l_mat[1][0] + l_mat[1][1] * l_mat[1][1],
        ],
    ];
    let mu_mix = [[-1.0, 0.6], [1.2, -0.5], [0.1, 1.3]];
    let log_w = [0.2_f64.ln(), 0.5_f64.ln(), 0.3_f64.ln()];
    let nu = 4.0_f64;

    // 1. Canonical Stan User's Guide `vector[K] lps = log_w; for (k in 1:K) lps[k] += ...;`
    //    with `multi_normal_lpdf` fuses directly to `mv_normal_mix_lpdf`!
    let lps_plus_eq_mvn = r"
data {
  int<lower=1> D;
  int<lower=1> K;
  matrix[K, D] mu;
  vector[K] log_w;
  cov_matrix[D] Sigma;
}
parameters {
  vector[D] z;
}
model {
  vector[K] lps = log_w;
  for (k in 1:K) {
    lps[k] += multi_normal_lpdf(z | mu[k]', Sigma);
  }
  target += log_sum_exp(lps);
}
";
    let imp_peq = import(lps_plus_eq_mvn);
    assert!(
        imp_peq.num_source.contains("mv_normal_mix_lpdf("),
        "expected mv_normal_mix_lpdf fusion:\n{}",
        imp_peq.num_source
    );
    let ref_d = DataEnv::new()
        .with_dim("D", 2)
        .with_dim("K", 3)
        .with_reals("mu", mu_mix.concat())
        .with_reals("log_w", log_w.to_vec())
        .with_reals("Sigma", cov.concat());
    let bound_d = BoundData::new()
        .with_dim("D", 2)
        .with_dim("K", 3)
        .with_reals("mu", mu_mix.concat())
        .with_reals("log_w", log_w.to_vec())
        .with_reals("Sigma", cov.concat());
    assert_compiled_parity(
        &imp_peq,
        &ref_d,
        &bound_d,
        "z",
        &[vec![0.4, -0.3], vec![-1.1, 0.8]],
        |q| {
            let terms: Vec<f64> = (0..3)
                .map(|k| log_w[k] + mv_normal_lpdf_2d([q[0], q[1]], mu_mix[k], cov))
                .collect();
            log_sum_exp_ref(&terms)
        },
    );

    // 2. `array[K] real lps;` + loop-local `real lp = ...; lps[k] = lp;` with `multi_student_t_lpdf`
    //    fuses cleanly to `mv_student_t_mix_lpdf`.
    let arr_lps_mvt = r"
data {
  int<lower=1> D;
  int<lower=1> K;
  array[K] vector[D] mu;
  vector[K] log_w;
  real<lower=0> nu;
  cov_matrix[D] Sigma;
}
parameters {
  vector[D] z;
}
model {
  array[K] real lps;
  for (k in 1:K) {
    real lp_k = log_w[k] + multi_student_t_lpdf(z | nu, mu[k], Sigma);
    lps[k] = lp_k;
  }
  target += log_sum_exp(lps);
}
";
    let imp_arr = import(arr_lps_mvt);
    assert!(
        imp_arr.num_source.contains("mv_student_t_mix_lpdf("),
        "expected mv_student_t_mix_lpdf fusion:\n{}",
        imp_arr.num_source
    );
    assert_compiled_parity(
        &imp_arr,
        &ref_d.clone().with_real("nu", nu),
        &bound_d.clone().with_reals("nu", vec![nu]),
        "z",
        &[vec![0.5, -0.2], vec![-0.9, 1.1]],
        |q| {
            let terms: Vec<f64> = (0..3)
                .map(|k| log_w[k] + mv_student_t_lpdf_2d([q[0], q[1]], nu, mu_mix[k], cov))
                .collect();
            log_sum_exp_ref(&terms)
        },
    );

    // 3. Nested plate finite mixture (Stan User's Guide Ch. 5.3):
    //    `for (n in 1:N) { vector[K] lps = log_w; for (k in 1:K) lps[k] += normal_lpdf(...); target += log_sum_exp(lps); }`
    let nested_mix = r"
data {
  int<lower=1> N;
  int<lower=1> K;
  vector[N] y;
  vector[K] log_w;
  vector<lower=0>[K] sigma;
}
parameters {
  vector[K] mu;
}
model {
  mu ~ normal(0, 5);
  for (n in 1:N) {
    vector[K] lps = log_w;
    for (k in 1:K) {
      lps[k] += normal_lpdf(y[n] | mu[k], sigma[k]);
    }
    target += log_sum_exp(lps);
  }
}
";
    let imp_nested = import(nested_mix);
    let ys = [-1.2, 0.3, 1.5, -0.4];
    let sigs = [0.6, 1.1, 0.8];
    let ref_n = DataEnv::new()
        .with_dim("N", 4)
        .with_dim("K", 3)
        .with_reals("y", ys.to_vec())
        .with_reals("log_w", log_w.to_vec())
        .with_reals("sigma", sigs.to_vec());
    let bound_n = BoundData::new()
        .with_dim("N", 4)
        .with_dim("K", 3)
        .with_reals("y", ys.to_vec())
        .with_reals("log_w", log_w.to_vec())
        .with_reals("sigma", sigs.to_vec());
    assert_compiled_parity(
        &imp_nested,
        &ref_n,
        &bound_n,
        "mu",
        &[vec![-0.8, 0.2, 1.1], vec![0.5, -1.0, 0.4]],
        |mu| {
            let mut lp: f64 = mu.iter().map(|&m| normal_lpdf_ref(m, 0.0, 5.0)).sum();
            for &y in &ys {
                let terms: Vec<f64> = (0..3)
                    .map(|k| log_w[k] + normal_lpdf_ref(y, mu[k], sigs[k]))
                    .collect();
                lp += log_sum_exp_ref(&terms);
            }
            lp
        },
    );

    // 4. Loop mixture with `multi_normal_cholesky_lpdf` via `log_sum_exp(scan_all ...)`.
    let chol_mix = r"
data {
  int<lower=1> D;
  int<lower=1> K;
  array[K] vector[D] mu;
  vector[K] log_w;
  cholesky_factor_cov[D] L;
}
parameters {
  vector[D] z;
}
model {
  vector[K] lps = log_w;
  for (k in 1:K) {
    lps[k] += multi_normal_cholesky_lpdf(z | mu[k], L);
  }
  target += log_sum_exp(lps);
}
";
    let imp_cm = import(chol_mix);
    let ref_cm = DataEnv::new()
        .with_dim("D", 2)
        .with_dim("K", 3)
        .with_reals("mu", mu_mix.concat())
        .with_reals("log_w", log_w.to_vec())
        .with_reals("L", l_mat.concat());
    let bound_cm = BoundData::new()
        .with_dim("D", 2)
        .with_dim("K", 3)
        .with_reals("mu", mu_mix.concat())
        .with_reals("log_w", log_w.to_vec())
        .with_reals("L", l_mat.concat());
    assert_compiled_parity(
        &imp_cm,
        &ref_cm,
        &bound_cm,
        "z",
        &[vec![0.2, -0.4], vec![-0.7, 1.0]],
        |q| {
            let terms: Vec<f64> = (0..3)
                .map(|k| log_w[k] + mv_normal_lpdf_2d([q[0], q[1]], mu_mix[k], l_cov))
                .collect();
            log_sum_exp_ref(&terms)
        },
    );

    // 5. Soundness refusals for malformed `lps[k] +=` statements.
    for bad in [
        // Uninitialized `lps`
        "data { int<lower=1> K; } parameters { real x; }
         model { x ~ std_normal(); vector[K] lps; for (k in 1:K) lps[k] += x; target += log_sum_exp(lps); }",
        // Partial index update outside loop
        "data { int<lower=1> K; vector[K] w; } parameters { real x; }
         model { x ~ std_normal(); vector[K] lps = w; lps[1] += x; target += log_sum_exp(lps); }",
        // Self-referential `lps[k] += lps[k]`
        "data { int<lower=1> K; vector[K] w; } parameters { real x; }
         model { x ~ std_normal(); vector[K] lps = w; for (k in 1:K) lps[k] += lps[k] + x; target += log_sum_exp(lps); }",
        // Modifying data via `+=`
        "data { int<lower=1> K; vector[K] w; } parameters { real x; }
         model { x ~ std_normal(); for (k in 1:K) w[k] += x; }",
        // Reading whole container `l` AFTER `l[k] +=` in the same loop (Blocker 2 case 1)
        "data { int<lower=1> K; vector[K] a; vector[K] b; } parameters { real x; }
         model { x ~ std_normal(); vector[K] l = a;
           for (k in 1:K) { l[k] += x * b[k]; target += sum(l); } }",
        // Reading whole container `l` BEFORE `l[k] +=` in the same loop (Blocker 2 case 2)
        "data { int<lower=1> K; vector[K] a; vector[K] b; } parameters { real x; }
         model { x ~ std_normal(); vector[K] l = a;
           for (k in 1:K) { target += x * sum(l); l[k] += x * b[k]; } }",
        // Indirect read of a different element `l[1]` via a local before `l[k] +=` (Blocker 2 case 3)
        "data { int<lower=1> K; vector[K] a; } parameters { real x; }
         model { x ~ std_normal(); vector[K] l = a;
           for (k in 1:K) { real p = x * l[1]; l[k] += p; } target += sum(l); }",
        // Indirect read of whole `l` through another loop container `c[k]` before `l[k] +=` (Blocker 2 case 4)
        "data { int<lower=1> K; vector[K] a; } parameters { real x; }
         model { x ~ std_normal(); vector[K] l = a; vector[K] c;
           for (k in 1:K) { c[k] = x * sum(l); l[k] += c[k]; } target += sum(l); }",
    ] {
        refused(bad);
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn stan_frontier_dev_all_six_models_match_ref_and_compiled_grad_issue_201() {
    // Helper: affine map `u = A * z + b` for D-dimensional square matrix A (row-major).
    let apply_affine = |d: usize, a: &[f64], b: &[f64], z: &[f64]| -> Vec<f64> {
        (0..d)
            .map(|i| (0..d).map(|j| a[i * d + j] * z[j]).sum::<f64>() + b[i])
            .collect()
    };
    // Helper: exact lower-triangular solve `L * y = rhs` for D-dimensional lower-triangular L.
    let solve_lower = |d: usize, l: &[f64], rhs: &[f64]| -> Vec<f64> {
        let mut y = vec![0.0_f64; d];
        for i in 0..d {
            let mut s = rhs[i];
            for j in 0..i {
                s -= l[i * d + j] * y[j];
            }
            y[i] = s / l[i * d + i];
        }
        y
    };
    // Helper: Cholesky factorization of symmetric PD matrix Sigma (row-major).
    let chol = |d: usize, sig: &[f64]| -> Vec<f64> {
        let mut l = vec![0.0_f64; d * d];
        for i in 0..d {
            for j in 0..=i {
                let mut s = sig[i * d + j];
                for k in 0..j {
                    s -= l[i * d + k] * l[j * d + k];
                }
                l[i * d + j] = if i == j { s.sqrt() } else { s / l[j * d + j] };
            }
        }
        l
    };
    let mvn_logp = |d: usize, u: &[f64], mu: &[f64], l: &[f64]| -> f64 {
        let diff: Vec<f64> = u.iter().zip(mu).map(|(ui, mi)| ui - mi).collect();
        let w = solve_lower(d, l, &diff);
        let quad: f64 = w.iter().map(|v| v * v).sum();
        let log_det: f64 = (0..d).map(|i| l[i * d + i].ln()).sum();
        #[allow(clippy::cast_precision_loss)]
        let df = d as f64;
        -0.5 * df * (2.0 * PI).ln() - log_det - 0.5 * quad
    };
    let student_t_logp = |d: usize, u: &[f64], nu: f64, mu: &[f64], l: &[f64]| -> f64 {
        let diff: Vec<f64> = u.iter().zip(mu).map(|(ui, mi)| ui - mi).collect();
        let w = solve_lower(d, l, &diff);
        let quad: f64 = w.iter().map(|v| v * v).sum();
        let log_det: f64 = (0..d).map(|i| l[i * d + i].ln()).sum();
        #[allow(clippy::cast_precision_loss)]
        let df = d as f64;
        lgamma_ref(f64::midpoint(nu, df))
            - lgamma_ref(0.5 * nu)
            - 0.5 * df * (nu * PI).ln()
            - log_det
            - f64::midpoint(nu, df) * (quad / nu).ln_1p()
    };

    // Build a deterministic invertible affine map `A`, `b` of size `d`.
    let make_affine = |d: usize| -> (Vec<f64>, Vec<f64>, f64) {
        let mut a = vec![0.0_f64; d * d];
        let mut log_det = 0.0_f64;
        for i in 0..d {
            #[allow(clippy::cast_precision_loss)]
            let diag = 0.8 + 0.1 * ((i % 4) as f64);
            a[i * d + i] = diag;
            log_det += diag.ln();
            if i > 0 {
                a[i * d + (i - 1)] = 0.15;
            }
        }
        #[allow(clippy::cast_precision_loss)]
        let b: Vec<f64> = (0..d).map(|i| -0.3 + 0.12 * (i as f64)).collect();
        (a, b, log_det)
    };

    // 1 & 2. `exact_bimodal_2d` (D=2, K=2) & `exact_multimodal_4d` (D=4, K=3):
    //        shared-covariance Gaussian mixture on `u = A * z + b`.
    let gauss_mix_stan = r"
data {
  int<lower=1> D;
  matrix[D, D] A;
  vector[D] b;
  real log_abs_det_A;
  int<lower=1> K;
  array[K] vector[D] mu;
  vector[K] log_w;
  cov_matrix[D] Sigma;
}
parameters {
  vector[D] z;
}
model {
  vector[D] u = A * z + b;
  vector[K] lps;
  for (k in 1:K) {
    lps[k] = log_w[k] + multi_normal_lpdf(u | mu[k], Sigma);
  }
  target += log_sum_exp(lps) + log_abs_det_A;
}
";
    let imp_gm = import(gauss_mix_stan);
    assert!(imp_gm.num_source.contains("mv_normal_mix_lpdf("));

    // (1) exact_bimodal_2d (D=2, K=2)
    let (a2, b2, ld2) = make_affine(2);
    let sig2 = vec![1.2, 0.3, 0.3, 0.8];
    let l2 = chol(2, &sig2);
    let mu2 = vec![-1.5, 0.5, 1.5, -0.5];
    let lw2 = vec![0.5_f64.ln(), 0.5_f64.ln()];
    assert_compiled_parity(
        &imp_gm,
        &DataEnv::new()
            .with_dim("D", 2)
            .with_dim("K", 2)
            .with_reals("A", a2.clone())
            .with_reals("b", b2.clone())
            .with_real("log_abs_det_A", ld2)
            .with_reals("mu", mu2.clone())
            .with_reals("log_w", lw2.clone())
            .with_reals("Sigma", sig2.clone()),
        &BoundData::new()
            .with_dim("D", 2)
            .with_dim("K", 2)
            .with_reals("A", a2.clone())
            .with_reals("b", b2.clone())
            .with_reals("log_abs_det_A", vec![ld2])
            .with_reals("mu", mu2.clone())
            .with_reals("log_w", lw2.clone())
            .with_reals("Sigma", sig2),
        "z",
        &[vec![0.3, -0.4], vec![-1.1, 0.7]],
        |z| {
            let u = apply_affine(2, &a2, &b2, z);
            let terms = [
                lw2[0] + mvn_logp(2, &u, &mu2[0..2], &l2),
                lw2[1] + mvn_logp(2, &u, &mu2[2..4], &l2),
            ];
            log_sum_exp_ref(&terms) + ld2
        },
    );

    // (2) exact_multimodal_4d (D=4, K=3)
    let (a4, b4, ld4) = make_affine(4);
    let mut sig4 = vec![0.0_f64; 16];
    for i in 0..4 {
        sig4[i * 4 + i] = 0.6;
        if i + 1 < 4 {
            sig4[i * 4 + (i + 1)] = 0.1;
            sig4[(i + 1) * 4 + i] = 0.1;
        }
    }
    let l4 = chol(4, &sig4);
    let mu4 = vec![
        -1.0, 0.5, 0.2, -0.3, // k=0
        1.2, -0.8, 0.7, 0.4, // k=1
        0.1, 1.1, -0.9, 0.8, // k=2
    ];
    let lw4 = vec![0.2_f64.ln(), 0.5_f64.ln(), 0.3_f64.ln()];
    assert_compiled_parity(
        &imp_gm,
        &DataEnv::new()
            .with_dim("D", 4)
            .with_dim("K", 3)
            .with_reals("A", a4.clone())
            .with_reals("b", b4.clone())
            .with_real("log_abs_det_A", ld4)
            .with_reals("mu", mu4.clone())
            .with_reals("log_w", lw4.clone())
            .with_reals("Sigma", sig4.clone()),
        &BoundData::new()
            .with_dim("D", 4)
            .with_dim("K", 3)
            .with_reals("A", a4.clone())
            .with_reals("b", b4.clone())
            .with_reals("log_abs_det_A", vec![ld4])
            .with_reals("mu", mu4.clone())
            .with_reals("log_w", lw4.clone())
            .with_reals("Sigma", sig4.clone()),
        "z",
        &[vec![0.2, -0.5, 0.4, -0.1], vec![-0.8, 0.6, -0.3, 0.9]],
        |z| {
            let u = apply_affine(4, &a4, &b4, z);
            let terms: Vec<f64> = (0..3)
                .map(|k| lw4[k] + mvn_logp(4, &u, &mu4[k * 4..(k + 1) * 4], &l4))
                .collect();
            log_sum_exp_ref(&terms) + ld4
        },
    );

    // (3) `exact_student_t_4d`: multivariate Student-t on `u = A * z + b`.
    let student_t_stan = r"
data {
  int<lower=1> D;
  matrix[D, D] A;
  vector[D] b;
  real log_abs_det_A;
  real<lower=0> nu;
  vector[D] mu;
  cov_matrix[D] Sigma;
}
parameters {
  vector[D] z;
}
model {
  vector[D] u = A * z + b;
  target += multi_student_t_lpdf(u | nu, mu, Sigma) + log_abs_det_A;
}
";
    let imp_st = import(student_t_stan);
    assert!(imp_st.num_source.contains("mv_student_t_lpdf("));
    let nu4 = 1.5_f64;
    let mu_st = vec![0.1, -0.2, 0.3, -0.4];
    assert_compiled_parity(
        &imp_st,
        &DataEnv::new()
            .with_dim("D", 4)
            .with_reals("A", a4.clone())
            .with_reals("b", b4.clone())
            .with_real("log_abs_det_A", ld4)
            .with_real("nu", nu4)
            .with_reals("mu", mu_st.clone())
            .with_reals("Sigma", sig4.clone()),
        &BoundData::new()
            .with_dim("D", 4)
            .with_reals("A", a4.clone())
            .with_reals("b", b4.clone())
            .with_reals("log_abs_det_A", vec![ld4])
            .with_reals("nu", vec![nu4])
            .with_reals("mu", mu_st.clone())
            .with_reals("Sigma", sig4),
        "z",
        &[vec![0.4, -0.3, 0.5, -0.2], vec![-1.1, 0.8, -0.6, 0.3]],
        |z| {
            let u = apply_affine(4, &a4, &b4, z);
            student_t_logp(4, &u, nu4, &mu_st, &l4) + ld4
        },
    );

    // (4) `exact_funnel_10d`: Neal's funnel with masked slice `u[2:D]` on `u = A * z + b`.
    let funnel_stan = r"
data {
  int<lower=1> D;
  matrix[D, D] A;
  vector[D] b;
  real log_abs_det_A;
  real<lower=0> v_sd;
}
parameters {
  vector[D] z;
}
model {
  vector[D] u = A * z + b;
  target += normal_lpdf(u[1] | 0, v_sd) + normal_lpdf(u[2:D] | 0, exp(0.5 * u[1])) + log_abs_det_A;
}
";
    let imp_funnel = import(funnel_stan);
    let (a10, b10, ld10) = make_affine(10);
    let v_sd = 3.0_f64;
    assert_compiled_parity(
        &imp_funnel,
        &DataEnv::new()
            .with_dim("D", 10)
            .with_reals("A", a10.clone())
            .with_reals("b", b10.clone())
            .with_real("log_abs_det_A", ld10)
            .with_real("v_sd", v_sd),
        &BoundData::new()
            .with_dim("D", 10)
            .with_reals("A", a10.clone())
            .with_reals("b", b10.clone())
            .with_reals("log_abs_det_A", vec![ld10])
            .with_reals("v_sd", vec![v_sd]),
        "z",
        &[
            vec![0.4, -0.2, 0.3, -0.5, 0.1, 0.6, -0.4, 0.2, -0.1, 0.3],
            vec![-0.7, 0.5, -0.1, 0.4, -0.6, 0.2, 0.3, -0.5, 0.4, -0.2],
        ],
        |z| {
            let u = apply_affine(10, &a10, &b10, z);
            let s = (0.5 * u[0]).exp();
            let rest: f64 = u[1..].iter().map(|&ui| normal_lpdf_ref(ui, 0.0, s)).sum();
            normal_lpdf_ref(u[0], 0.0, v_sd) + rest + ld10
        },
    );

    // (5) `ill_cond_gaussian_100d`: Cholesky-parameterized ill-conditioned Gaussian on `u = A * z + b`.
    let ill_cond_stan = r"
data {
  int<lower=1> D;
  matrix[D, D] A;
  vector[D] b;
  real log_abs_det_A;
  vector[D] mu;
  cholesky_factor_cov[D] L;
}
parameters {
  vector[D] z;
}
model {
  vector[D] u = A * z + b;
  target += multi_normal_cholesky_lpdf(u | mu, L) + log_abs_det_A;
}
";
    let imp_ill = import(ill_cond_stan);
    assert!(imp_ill.num_source.contains("mv_normal_chol_lpdf("));
    let (a6, b6, ld6) = make_affine(6);
    let mut l6 = vec![0.0_f64; 36];
    for i in 0..6 {
        #[allow(clippy::cast_precision_loss)]
        let diag = 10.0_f64.powf(-(i as f64) * 0.4);
        l6[i * 6 + i] = diag;
        if i > 0 {
            l6[i * 6 + (i - 1)] = 0.2 * diag;
        }
    }
    let mu6 = vec![0.1, -0.2, 0.3, -0.4, 0.5, -0.6];
    assert_compiled_parity(
        &imp_ill,
        &DataEnv::new()
            .with_dim("D", 6)
            .with_reals("A", a6.clone())
            .with_reals("b", b6.clone())
            .with_real("log_abs_det_A", ld6)
            .with_reals("mu", mu6.clone())
            .with_reals("L", l6.clone()),
        &BoundData::new()
            .with_dim("D", 6)
            .with_reals("A", a6.clone())
            .with_reals("b", b6.clone())
            .with_reals("log_abs_det_A", vec![ld6])
            .with_reals("mu", mu6.clone())
            .with_reals("L", l6.clone()),
        "z",
        &[
            vec![0.1, -0.2, 0.05, -0.04, 0.02, -0.01],
            vec![-0.3, 0.15, -0.08, 0.03, -0.02, 0.015],
        ],
        |z| {
            let u = apply_affine(6, &a6, &b6, z);
            mvn_logp(6, &u, &mu6, &l6) + ld6
        },
    );

    // (6) `student_t_mix_10d`: 3-component multivariate Student-t mixture on `u = A * z + b`.
    let t_mix_stan = r"
data {
  int<lower=1> D;
  matrix[D, D] A;
  vector[D] b;
  real log_abs_det_A;
  int<lower=1> K;
  array[K] vector[D] mu;
  vector[K] log_w;
  real<lower=0> nu;
  cov_matrix[D] Sigma;
}
parameters {
  vector[D] z;
}
model {
  vector[D] u = A * z + b;
  vector[K] lps;
  for (k in 1:K) {
    lps[k] = log_w[k] + multi_student_t_lpdf(u | nu, mu[k], Sigma);
  }
  target += log_sum_exp(lps) + log_abs_det_A;
}
";
    let imp_t_mix = import(t_mix_stan);
    assert!(imp_t_mix.num_source.contains("mv_student_t_mix_lpdf("));
    let mut sig10 = vec![0.0_f64; 100];
    for i in 0..10 {
        sig10[i * 10 + i] = 0.75;
    }
    let chol10 = chol(10, &sig10);
    let mu10: Vec<f64> = (0_i32..3)
        .flat_map(|k| (0_i32..10).map(move |j| (f64::from(k) - 1.0) * 1.2 + 0.05 * f64::from(j)))
        .collect();
    let log_w10 = vec![0.25_f64.ln(), 0.45_f64.ln(), 0.30_f64.ln()];
    let nu10 = 3.0_f64;
    assert_compiled_parity(
        &imp_t_mix,
        &DataEnv::new()
            .with_dim("D", 10)
            .with_dim("K", 3)
            .with_reals("A", a10.clone())
            .with_reals("b", b10.clone())
            .with_real("log_abs_det_A", ld10)
            .with_reals("mu", mu10.clone())
            .with_reals("log_w", log_w10.clone())
            .with_real("nu", nu10)
            .with_reals("Sigma", sig10.clone()),
        &BoundData::new()
            .with_dim("D", 10)
            .with_dim("K", 3)
            .with_reals("A", a10.clone())
            .with_reals("b", b10.clone())
            .with_reals("log_abs_det_A", vec![ld10])
            .with_reals("mu", mu10.clone())
            .with_reals("log_w", log_w10.clone())
            .with_reals("nu", vec![nu10])
            .with_reals("Sigma", sig10),
        "z",
        &[
            vec![0.3, -0.2, 0.5, -0.1, 0.4, -0.3, 0.2, 0.1, -0.4, 0.2],
            vec![-0.9, 0.4, -0.6, 0.7, -0.2, 0.5, -0.3, 0.8, -0.1, -0.5],
        ],
        |z| {
            let u = apply_affine(10, &a10, &b10, z);
            let terms: Vec<f64> = (0..3)
                .map(|k| {
                    log_w10[k] + student_t_logp(10, &u, nu10, &mu10[k * 10..(k + 1) * 10], &chol10)
                })
                .collect();
            log_sum_exp_ref(&terms) + ld10
        },
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn stan_import_ode_bdf_ode_bdf_tol_integrate_ode_bdf_and_algebra_solver() {
    use numenomics_model::{Outcome, Posterior};
    use numenomics_passes::ReducedPosterior;
    // 1. Modern Stan `ode_bdf` and `ode_bdf_tol` with idiomatic `vector[2] dydt; dydt[1] = ...;`
    let bdf_modern_stan = r"
functions {
  vector two_pool_rhs(real t, vector y, real k1, real k2) {
    vector[2] dydt;
    dydt[1] = -k1 * y[1];
    dydt[2] = k1 * y[1] - k2 * y[2];
    return dydt;
  }
}
data {
  int<lower=1> N;
  array[N] real ts;
  vector[2] y_init;
  array[N] real y_obs;
}
parameters {
  real<lower=0> k1;
  real<lower=0> k2;
  real<lower=0> sigma;
}
transformed parameters {
  array[N] vector[2] sol = ode_bdf_tol(two_pool_rhs, y_init, 0.0, ts, 1e-10, 1e-12, 100000, k1, k2);
}
model {
  k1 ~ lognormal(4.0, 1.0);
  k2 ~ lognormal(-2.0, 1.0);
  sigma ~ exponential(1.0);
  for (n in 1:N) {
    y_obs[n] ~ normal(sol[n, 1] + sol[n, 2], sigma);
  }
}
";
    let imp_bdf = import(bdf_modern_stan);
    assert!(
        imp_bdf.num_source.contains("ode_bdf_tol("),
        "expected ode_bdf_tol in emitted .num:\n{}",
        imp_bdf.num_source
    );
    let ts = vec![0.1, 1.0, 5.0];
    let y_obs = vec![0.95, 0.85, 0.55];
    let bound = BoundData::new()
        .with_dim("N", ts.len())
        .with_reals("ts", ts.clone())
        .with_reals("y_init", vec![1.0, 0.0])
        .with_reals("y_obs", y_obs.clone());
    let data = DataEnv::new()
        .with_dim("N", ts.len())
        .with_reals("ts", ts)
        .with_reals("y_init", vec![1.0, 0.0])
        .with_reals("y_obs", y_obs);
    let plan = compile_plan(&imp_bdf.model, CompileOptions::default()).expect("plan bdf stan");
    let post = ReducedPosterior::bind(plan, &bound).expect("bind bdf stan");
    let q = vec![500.0_f64.ln(), 0.05_f64.ln(), 0.2_f64.ln()];
    let mut grad = vec![0.0; q.len()];
    let Outcome::Finite(clp) = post.evaluator().value_grad(&q, &mut grad) else {
        panic!("expected finite compiled lp for imported ode_bdf_tol");
    };
    let (_, jac) = post.forward_transform(&q).expect("jac");
    let draw = post.reconstruct(&q, 0).expect("reconstruct");
    let Outcome::Finite(rlp) = RefInterpreter::new(&imp_bdf.model).eval_log_density(
        &data,
        &ParamEnv {
            reals: draw.values,
            discrete: BTreeMap::new(),
        },
    ) else {
        panic!("expected finite ref lp for imported ode_bdf_tol");
    };
    assert!(
        (clp - (rlp + jac)).abs() < 1e-9 * (1.0 + (rlp + jac).abs()),
        "imported ode_bdf_tol compiled vs ref: {clp:.15} vs {:.15}",
        rlp + jac
    );
    assert!(grad.iter().all(|g| g.is_finite()));

    // 2. Legacy Stan `integrate_ode_bdf`
    let bdf_legacy_stan = r"
functions {
  array[] real decay_rhs(real t, array[] real y, array[] real theta, array[] real x_r, array[] int x_i) {
    array[1] real dy;
    dy[1] = -theta[1] * y[1];
    return dy;
  }
}
data {
  int<lower=1> N;
  array[N] real ts;
  array[1] real y0;
  array[N] real y_obs;
}
parameters {
  array[1] real<lower=0> theta;
  real<lower=0> sigma;
}
transformed parameters {
  array[N, 1] real z = integrate_ode_bdf(decay_rhs, y0, 0.0, ts, theta, rep_array(0.0, 0), rep_array(0, 0));
}
model {
  theta[1] ~ lognormal(0.0, 1.0);
  sigma ~ exponential(1.0);
  for (n in 1:N) {
    y_obs[n] ~ normal(z[n, 1], sigma);
  }
}
";
    let imp_leg = import(bdf_legacy_stan);
    assert!(
        imp_leg.num_source.contains("ode_bdf("),
        "expected ode_bdf in emitted .num:\n{}",
        imp_leg.num_source
    );
    let plan_leg =
        compile_plan(&imp_leg.model, CompileOptions::default()).expect("plan legacy bdf");
    let bound_leg = BoundData::new()
        .with_dim("N", 2)
        .with_reals("ts", vec![0.5, 1.0])
        .with_reals("y0", vec![2.0])
        .with_reals("y_obs", vec![1.2, 0.7]);
    let post_leg = ReducedPosterior::bind(plan_leg, &bound_leg).expect("bind legacy bdf");
    let mut g_leg = vec![0.0; 2];
    assert!(matches!(
        post_leg
            .evaluator()
            .value_grad(&[1.0_f64.ln(), 0.3_f64.ln()], &mut g_leg),
        Outcome::Finite(_)
    ));

    // 3. Stan `algebra_solver` & `algebra_solver_newton` round-trip with exact IFT gradient parity!
    let alg_stan = r"
functions {
  vector system(vector y, vector theta, array[] real x_r, array[] int x_i) {
    vector[2] z;
    z[1] = y[1] * y[1] + y[2] - theta[1];
    z[2] = exp(theta[2] * y[1]) - y[2] - 1.0;
    return z;
  }
}
data {
  vector[2] y_guess;
  vector[2] y_obs;
}
parameters {
  vector<lower=0>[2] theta;
  real<lower=0> sigma;
}
transformed parameters {
  vector[2] y_star = algebra_solver_newton(system, y_guess, theta, rep_array(0.0, 0), rep_array(0, 0), 1e-11, 1e-11, 200);
}
model {
  theta ~ lognormal(0.5, 0.5);
  sigma ~ exponential(1.0);
  y_obs ~ normal(y_star, sigma);
}
";
    let imp_alg = import(alg_stan);
    assert!(
        imp_alg.num_source.contains("algebra_solver("),
        "expected algebra_solver in emitted .num:\n{}",
        imp_alg.num_source
    );
    let alg_bound = BoundData::new()
        .with_reals("y_guess", vec![1.5, 2.0])
        .with_reals("y_obs", vec![2.0, 1.1]);
    let alg_data = DataEnv::new()
        .with_reals("y_guess", vec![1.5, 2.0])
        .with_reals("y_obs", vec![2.0, 1.1]);
    let alg_plan = compile_plan(&imp_alg.model, CompileOptions::default()).expect("plan alg stan");
    let alg_post = ReducedPosterior::bind(alg_plan, &alg_bound).expect("bind alg stan");
    let q_alg = vec![5.0_f64.ln(), 0.5_f64.ln(), 0.3_f64.ln()];
    let mut g_alg = vec![0.0; 3];
    let Outcome::Finite(alg_compiled_lp) = alg_post.evaluator().value_grad(&q_alg, &mut g_alg)
    else {
        panic!("expected finite compiled lp for imported algebra_solver_newton");
    };
    let (_, alg_jac) = alg_post.forward_transform(&q_alg).expect("alg jac");
    let alg_draw = alg_post.reconstruct(&q_alg, 0).expect("alg reconstruct");
    let Outcome::Finite(alg_ref_lp) = RefInterpreter::new(&imp_alg.model).eval_log_density(
        &alg_data,
        &ParamEnv {
            reals: alg_draw.values,
            discrete: BTreeMap::new(),
        },
    ) else {
        panic!("expected finite ref lp for imported algebra_solver_newton");
    };
    assert!(
        (alg_compiled_lp - (alg_ref_lp + alg_jac)).abs()
            < 1e-10 * (1.0 + (alg_ref_lp + alg_jac).abs()),
        "imported algebra_solver compiled vs ref: {alg_compiled_lp:.15} vs {:.15}",
        alg_ref_lp + alg_jac
    );
    // Verify central FD on imported algebra_solver IFT gradient!
    let mut ev = alg_post.evaluator();
    let mut dummy = vec![0.0; 3];
    let h = 1e-6;
    for i in 0..3 {
        let mut qp = q_alg.clone();
        let mut qm = q_alg.clone();
        qp[i] += h;
        qm[i] -= h;
        let (Outcome::Finite(p), Outcome::Finite(m)) = (
            ev.value_grad(&qp, &mut dummy),
            ev.value_grad(&qm, &mut dummy),
        ) else {
            panic!("alg FD failed");
        };
        let fd = (p - m) / (2.0 * h);
        assert!(
            (g_alg[i] - fd).abs() < 1e-7 * (1.0 + fd.abs()),
            "imported algebra_solver grad[{i}]: got={} fd={fd}",
            g_alg[i]
        );
    }
}

//! Migration conformance tests for Stan/`brms` and `PyMC` → canonical `ModelGraph` v2 IR & `.num`.

use numenomics_model::Evidence;
use numenomics_passes::{CompileOptions, compile_plan, verify_certificate};
use numenomics_stan_import::{
    StanImportError, import_stan, sanitize_model_name, sanitize_module_path,
};
use numenomics_syntax::{ModuleRegistry, compile_source, format_source};
use std::collections::BTreeMap;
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

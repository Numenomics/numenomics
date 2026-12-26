//! Migration conformance tests for Stan/`brms` and `PyMC` → canonical `ModelGraph` v2 IR & `.num`.

use numenomics_model::Evidence;
use numenomics_passes::{CompileOptions, compile_plan, verify_certificate};
use numenomics_stan_import::{StanImportError, import_stan};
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

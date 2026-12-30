//! CLI integration tests for Cascade default sampling, `--engine`/`--mode` selection,
//! and the `optimize`, `laplace`, and `pathfinder` subcommands.

use numenomics_cli::run_cli;
use numenomics_lower::NumFit;
use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

const NORMAL_MODEL: &str = r"
model normal_known[N](y: real[N]) {
    mu: real ~ normal(0, 2)
    plate i in N {
        observe y[i] ~ normal(mu, 1)
    }
    emit mu_plus_one = mu + 1
}
";

const HIER_MODEL: &str = r"
model hier_cli[J](y: real[J], sigma: positive[J]) {
    mu: real ~ normal(0, 5)
    tau: positive ~ half_normal(2)
    plate j in J {
        theta[j]: real ~ normal(mu, tau)
        observe y[j] ~ normal(theta[j], sigma[j])
    }
    emit school_shift = theta - mu
}
";

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "numenomics_cli_fast_{tag}_{}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("mkdir");
    dir
}

fn s(xs: &[&str]) -> Vec<String> {
    xs.iter().map(|x| (*x).to_owned()).collect()
}

#[test]
fn cli_sample_defaults_to_cascade_and_supports_engine_modes() {
    let dir = temp_dir("sample_modes");
    let model_path = dir.join("model.num");
    let data_path = dir.join("data.json");
    let fit_path = dir.join("fit.numfit");
    fs::write(&model_path, NORMAL_MODEL).unwrap();
    fs::write(&data_path, r#"{"dims":{"N":4},"y":[2.0,3.0,2.5,3.5]}"#).unwrap();

    // Default `sample` uses Cascade!
    let out = run_cli(&s(&[
        "sample",
        model_path.to_str().unwrap(),
        "--data",
        data_path.to_str().unwrap(),
        "--chains",
        "2",
        "--warmup",
        "50",
        "--draws",
        "60",
        "--seed",
        "42",
        "--save-fit",
        fit_path.to_str().unwrap(),
        "--json",
    ]))
    .expect("cli sample cascade");
    let doc: Value = serde_json::from_str(&out).expect("json");
    assert_eq!(doc["ok"], true);
    assert_eq!(doc["engine"], "cascade");
    assert_eq!(doc["total_draws"], 120);
    let fit = NumFit::load(&fit_path).expect("load numfit");
    assert_eq!(fit.engine.as_deref(), Some("cascade"));
    assert!(fit.param_names.iter().any(|n| n == "mu_plus_one"));

    // Explicit `--engine nuts` selects plain NUTS
    let out_nuts = run_cli(&s(&[
        "sample",
        model_path.to_str().unwrap(),
        "--data",
        data_path.to_str().unwrap(),
        "--engine",
        "nuts",
        "--chains",
        "2",
        "--warmup",
        "40",
        "--draws",
        "40",
        "--seed",
        "42",
        "--json",
    ]))
    .expect("cli sample nuts");
    let doc_nuts: Value = serde_json::from_str(&out_nuts).expect("json");
    assert_eq!(doc_nuts["engine"], "nuts");
    assert_eq!(doc_nuts["route"], "Nuts");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
#[allow(clippy::too_many_lines)]
fn cli_optimize_laplace_and_pathfinder_subcommands() {
    let dir = temp_dir("subcommands");
    let norm_path = dir.join("norm.num");
    let norm_data = dir.join("norm.json");
    let hier_path = dir.join("hier.num");
    let hier_data = dir.join("hier.json");
    let lap_fit = dir.join("lap.numfit");
    let pf_fit = dir.join("pf.numfit");

    fs::write(&norm_path, NORMAL_MODEL).unwrap();
    fs::write(&norm_data, r#"{"dims":{"N":4},"y":[2.0,3.0,2.5,3.5]}"#).unwrap();
    fs::write(&hier_path, HIER_MODEL).unwrap();
    fs::write(
        &hier_data,
        r#"{"dims":{"J":4},"y":[2.0,-1.0,4.0,1.0],"sigma":[1.0,1.0,1.0,1.0]}"#,
    )
    .unwrap();

    // 1. `numenomics optimize --json`
    let opt_json = run_cli(&s(&[
        "optimize",
        norm_path.to_str().unwrap(),
        "--data",
        norm_data.to_str().unwrap(),
        "--seed",
        "42",
        "--json",
    ]))
    .expect("cli optimize");
    let opt_doc: Value = serde_json::from_str(&opt_json).expect("opt json");
    assert_eq!(opt_doc["ok"], true);
    assert_eq!(opt_doc["engine"], "optimize");
    assert_eq!(opt_doc["converged"], true);
    assert!(opt_doc["grad_norm"].as_f64().unwrap() < 1e-6);
    assert!(
        opt_doc["emits"]["mu_plus_one"][0]
            .as_f64()
            .unwrap()
            .is_finite()
    );

    // 2. `numenomics laplace --json --save-fit` on Pass 4 hierarchical model
    let lap_json = run_cli(&s(&[
        "laplace",
        hier_path.to_str().unwrap(),
        "--data",
        hier_data.to_str().unwrap(),
        "--draws",
        "200",
        "--seed",
        "42",
        "--save-fit",
        lap_fit.to_str().unwrap(),
        "--json",
    ]))
    .expect("cli laplace");
    let lap_doc: Value = serde_json::from_str(&lap_json).expect("lap json");
    assert_eq!(lap_doc["ok"], true);
    assert_eq!(lap_doc["engine"], "laplace");
    assert_eq!(lap_doc["total_draws"], 200);
    assert!(lap_doc["laplace_log_z"].as_f64().unwrap().is_finite());
    assert!(lap_doc["log_det_cov"].as_f64().unwrap().is_finite());
    assert!(lap_doc["hessian_method"].as_str().is_some());
    assert_eq!(lap_doc["hessian_regularized"], false);
    let loaded_lap = NumFit::load(&lap_fit).expect("load laplace fit");
    assert!(loaded_lap.hessian_method.is_some());
    assert_eq!(loaded_lap.hessian_regularized, Some(false));
    assert!(loaded_lap.param_names.iter().any(|n| n == "theta[0]"));
    assert!(
        loaded_lap
            .param_names
            .iter()
            .any(|n| n == "school_shift[0]")
    );

    // `laplace` must unconditionally include the Jacobian (reject `--no-jacobian`)
    let bad_lap = run_cli(&s(&[
        "laplace",
        norm_path.to_str().unwrap(),
        "--data",
        norm_data.to_str().unwrap(),
        "--no-jacobian",
    ]));
    assert!(
        bad_lap.is_err(),
        "`numenomics laplace --no-jacobian` must be rejected"
    );

    // 3. `numenomics pathfinder --json --save-fit` on Pass 4 hierarchical model
    let pf_json = run_cli(&s(&[
        "pathfinder",
        hier_path.to_str().unwrap(),
        "--data",
        hier_data.to_str().unwrap(),
        "--paths",
        "4",
        "--draws",
        "200",
        "--seed",
        "42",
        "--save-fit",
        pf_fit.to_str().unwrap(),
        "--json",
    ]))
    .expect("cli pathfinder");
    let pf_doc: Value = serde_json::from_str(&pf_json).expect("pf json");
    assert_eq!(pf_doc["ok"], true);
    assert_eq!(pf_doc["engine"], "pathfinder");
    assert_eq!(pf_doc["total_draws"], 200);
    assert!(pf_doc["pareto_k"].as_f64().unwrap().is_finite());
    let loaded_pf = NumFit::load(&pf_fit).expect("load pf fit");
    assert!(loaded_pf.param_names.iter().any(|n| n == "theta[0]"));
    assert!(loaded_pf.param_names.iter().any(|n| n == "school_shift[0]"));

    // 4. Text help for new subcommands works cleanly
    for cmd in ["sample", "optimize", "laplace", "pathfinder"] {
        let help = run_cli(&s(&[cmd, "--help"])).expect("help");
        assert!(help.contains(cmd));
    }

    let _ = fs::remove_dir_all(&dir);
}

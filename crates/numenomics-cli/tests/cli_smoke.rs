//! In-process smoke tests exercising all six RFC-000 §9.1 CLI subcommands.

use numenomics_cli::run_cli;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

const SCHOOLS_NUM: &str = r"module demo.schools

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

const SCHOOLS_DATA_JSON: &str = r#"{
  "dims": {
    "School": 4,
    "Obs": 12
  },
  "school": [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3],
  "y": [1.1, 0.9, 1.4, -0.5, -0.8, -0.2, 2.0, 2.3, 1.8, 0.1, 0.4, -0.2]
}
"#;

static COUNTER: AtomicUsize = AtomicUsize::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("numenomics_cli_smoke_{label}_{pid}_{id}"));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn write(&self, name: &str, contents: &str) -> PathBuf {
        let file = self.path.join(name);
        fs::write(&file, contents).expect("write temp file");
        file
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn s(items: &[&str]) -> Vec<String> {
    items.iter().map(|&x| x.to_owned()).collect()
}

#[test]
fn cli_smoke_all_six_commands() {
    let dir = TempDir::new("all");
    let model_path = dir.write("schools.num", SCHOOLS_NUM);
    let data_path = dir.write("data.json", SCHOOLS_DATA_JSON);
    let model_str = model_path.to_str().expect("utf8 path");
    let data_str = data_path.to_str().expect("utf8 path");

    // 1. check (text + --json)
    let check_out = run_cli(&s(&["check", model_str, "--model", "schools"])).expect("check");
    assert!(check_out.contains("OK: schools"), "check out:\n{check_out}");
    assert!(check_out.contains("hash:"), "check hash:\n{check_out}");

    let check_json =
        run_cli(&s(&["check", model_str, "--model", "schools", "--json"])).expect("check --json");
    assert!(
        check_json.contains("\"ok\": true"),
        "check json:\n{check_json}"
    );
    assert!(
        check_json.contains("\"model_hash\":"),
        "check json hash:\n{check_json}"
    );

    // 2. fmt (default, --check, --write)
    let formatted = run_cli(&s(&["fmt", model_str])).expect("fmt");
    let canon_path = dir.write("schools_canon.num", &formatted);
    let canon_str = canon_path.to_str().expect("utf8 path");
    run_cli(&s(&["fmt", canon_str, "--check"])).expect("fmt --check on canonical output");

    // 3. explain
    let explain_out = run_cli(&s(&[
        "explain",
        model_str,
        "--model",
        "schools",
        "--data",
        data_str,
        "--optimize",
        "6",
    ]))
    .expect("explain");
    assert!(
        explain_out.contains("7 → 3 sampling dimensions"),
        "explain out:\n{explain_out}"
    );
    assert!(
        explain_out.contains("Compile time:"),
        "explain compile time:\n{explain_out}"
    );

    // 4. audit
    let audit_out = run_cli(&s(&[
        "audit", model_str, "--model", "schools", "--data", data_str,
    ]))
    .expect("audit");
    assert!(
        audit_out.contains("AUDIT PASSED"),
        "audit out:\n{audit_out}"
    );

    // 5. bisect
    let bisect_out = run_cli(&s(&[
        "bisect", model_str, "--model", "schools", "--data", data_str,
    ]))
    .expect("bisect");
    assert!(
        bisect_out.contains("BISECT CLEAN"),
        "bisect out:\n{bisect_out}"
    );

    // 6. sample (lightweight smoke config)
    let sample_out = run_cli(&s(&[
        "sample", model_str, "--model", "schools", "--data", data_str, "--chains", "2", "--warmup",
        "50", "--draws", "50", "--seed", "7",
    ]))
    .expect("sample");
    assert!(sample_out.contains("param"), "sample out:\n{sample_out}");
    assert!(sample_out.contains("3 → 7"), "sample dims:\n{sample_out}");
    assert!(sample_out.contains("mu"), "sample mu:\n{sample_out}");
}

#[test]
fn cli_check_json_failure_reports_diagnostics() {
    let dir = TempDir::new("bad");
    let bad_path = dir.write("bad.num", "model broken { x ~ nonexistent(1) }");
    let bad_str = bad_path.to_str().expect("utf8 path");

    let err = run_cli(&s(&["check", bad_str, "--json"])).expect_err("must fail check");
    assert!(err.contains("\"ok\": false"), "bad json:\n{err}");
    assert!(err.contains("\"diagnostics\""), "bad json:\n{err}");
}

#[test]
fn cli_smoke_sbc_command() {
    let dir = TempDir::new("sbc");
    let model_path = dir.write("schools.num", SCHOOLS_NUM);
    let data_path = dir.write("data.json", SCHOOLS_DATA_JSON);
    let model_str = model_path.to_str().expect("utf8 path");
    let data_str = data_path.to_str().expect("utf8 path");

    let out = run_cli(&s(&[
        "sbc", model_str, "--model", "schools", "--data", data_str, "--sims", "4", "--chains", "2",
        "--warmup", "30", "--draws", "30", "--seed", "42", "--json",
    ]))
    .unwrap_or_else(|text| text);
    let doc: serde_json::Value = serde_json::from_str(&out).expect("valid sbc JSON");
    assert_eq!(doc["model_name"], "schools", "sbc doc:\n{out}");
    assert_eq!(doc["orig_dim"], 7, "sbc doc:\n{out}");
    assert_eq!(doc["reduced_dim"], 3, "sbc doc:\n{out}");
    assert_eq!(doc["n_sims"], 4, "sbc doc:\n{out}");
    assert_eq!(doc["n_failed_sims"], 0, "sbc doc:\n{out}");
    assert!(
        doc["certificates_verified"].as_u64().expect("certs") >= 1,
        "sbc doc:\n{out}"
    );
    let qs = doc["quantities"].as_array().expect("quantities array");
    assert!(
        qs.iter().any(|q| q["name"] == "joint_log_lik"),
        "expected joint_log_lik in {qs:?}"
    );
}

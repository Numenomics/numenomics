//! In-process smoke tests exercising all six RFC-000 §9.1 CLI subcommands.

use numenomics_cli::{run_cli, run_cli_with_stdin};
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
        if let Some(parent) = file.parent() {
            fs::create_dir_all(parent).expect("create parent dirs");
        }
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
#[allow(clippy::too_many_lines)]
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

    // 6. sample (lightweight smoke config, saving .numfit artifact)
    let fit_path = dir.path.join("schools.numfit");
    let fit_str = fit_path.to_str().expect("utf8 fit path");
    let sample_out = run_cli(&s(&[
        "sample",
        model_str,
        "--model",
        "schools",
        "--data",
        data_str,
        "--chains",
        "2",
        "--warmup",
        "50",
        "--draws",
        "50",
        "--seed",
        "7",
        "--save-fit",
        fit_str,
    ]))
    .expect("sample");
    assert!(sample_out.contains("param"), "sample out:\n{sample_out}");
    assert!(sample_out.contains("3 → 7"), "sample dims:\n{sample_out}");
    assert!(sample_out.contains("mu"), "sample mu:\n{sample_out}");
    assert!(fit_path.exists(), "expected saved fit at {fit_str}");

    // 7. loo --json
    let loo_json = run_cli(&s(&["loo", fit_str, "--data", data_str, "--json"])).expect("loo");
    let loo_doc: serde_json::Value = serde_json::from_str(&loo_json).expect("valid loo JSON");
    assert_eq!(loo_doc["model_name"], "schools", "loo doc:\n{loo_json}");
    assert_eq!(loo_doc["n_draws"], 100, "loo doc:\n{loo_json}");
    assert_eq!(loo_doc["n_obs"], 12, "loo doc:\n{loo_json}");
    assert!(
        loo_doc["elpd_loo"].as_f64().expect("elpd_loo").is_finite(),
        "loo doc:\n{loo_json}"
    );
    assert!(
        loo_doc["elpd_waic"]
            .as_f64()
            .expect("elpd_waic")
            .is_finite(),
        "loo doc:\n{loo_json}"
    );

    // 8. priorsense --json
    let ps_json = run_cli(&s(&[
        "priorsense",
        fit_str,
        "--data",
        data_str,
        "--alpha",
        "1.05",
        "--json",
    ]))
    .expect("priorsense");
    let ps_doc: serde_json::Value = serde_json::from_str(&ps_json).expect("valid priorsense JSON");
    assert_eq!(ps_doc["model_name"], "schools", "ps doc:\n{ps_json}");
    assert_eq!(ps_doc["n_draws"], 100, "ps doc:\n{ps_json}");
    let params = ps_doc["params"].as_array().expect("params array");
    assert!(
        params
            .iter()
            .any(|p| p["name"] == "mu" && p["diagnosis"].is_string()),
        "expected mu in priorsense params:\n{ps_json}"
    );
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

#[test]
fn cli_fmt_recursive_dir_check_write_json_and_stdin() {
    let dir = TempDir::new("fmt_dir");
    let root_str = dir.path.to_str().expect("utf8 dir");
    let messy_a =
        "model alpha[Obs](y:real[Obs]){mu~normal(0,1)plate i in Obs{observe y[i]~normal(mu,1)}}";
    let messy_b = "model beta{x:positive~exponential(1)}";
    let path_a = dir.write("a.num", messy_a);
    let path_b = dir.write("nested/b.num", messy_b);

    // Files that MUST be ignored by recursive directory discovery.
    dir.write("README.md", "not a num model");
    dir.write(".git/ignored.num", "model broken {{{");
    dir.write("target/ignored.num", "model broken {{{");
    dir.write("node_modules/ignored.num", "model broken {{{");
    dir.write(".astro/ignored.num", "model broken {{{");

    // 1. Directory without --check/--write refuses to dump multiple files to stdout.
    let no_mode_err = run_cli(&s(&["fmt", root_str])).expect_err("must require --check or --write");
    assert!(
        no_mode_err.contains("--check") && no_mode_err.contains("--write"),
        "expected helpful error, got: {no_mode_err}"
    );

    // 2. Recursive --check fails cleanly listing both unformatted .num files.
    let check_err = run_cli(&s(&["fmt", root_str, "--check"])).expect_err("must fail check");
    assert!(
        check_err.contains(path_a.to_str().expect("utf8 path_a"))
            && check_err.contains(path_b.to_str().expect("utf8 path_b")),
        "expected unformatted paths in check output:\n{check_err}"
    );
    assert!(
        !check_err.contains("ignored.num") && !check_err.contains("README.md"),
        "ignored files must not appear in check output:\n{check_err}"
    );

    // 3. Recursive --write formats all nested .num files in place.
    let write_json =
        run_cli(&s(&["fmt", root_str, "--write", "--json"])).expect("fmt --write --json");
    let write_doc: serde_json::Value =
        serde_json::from_str(&write_json).expect("valid fmt write JSON");
    assert_eq!(write_doc["ok"], true, "write doc:\n{write_json}");
    assert_eq!(write_doc["checked"], 2, "write doc:\n{write_json}");
    assert_eq!(write_doc["changed"], 2, "write doc:\n{write_json}");

    // 4. Subsequent --check --json reports ok: true, checked: 2, changed: 0.
    let after_json =
        run_cli(&s(&["fmt", root_str, "--check", "--json"])).expect("fmt --check --json");
    let after_doc: serde_json::Value =
        serde_json::from_str(&after_json).expect("valid fmt after JSON");
    assert_eq!(after_doc["ok"], true, "after doc:\n{after_json}");
    assert_eq!(after_doc["checked"], 2, "after doc:\n{after_json}");
    assert_eq!(after_doc["changed"], 0, "after doc:\n{after_json}");
    let files = after_doc["files"].as_array().expect("files array");
    assert_eq!(files.len(), 2, "after doc:\n{after_json}");

    // 5. Stdin mode (`-` and `--stdin --check`).
    let formatted_stdin = run_cli_with_stdin(&s(&["fmt", "-"]), Some(messy_b)).expect("fmt -");
    assert!(
        formatted_stdin.contains("model beta() {\n    x: positive ~ exponential(1)\n}\n"),
        "stdin formatted:\n{formatted_stdin}"
    );
    let stdin_dirty =
        run_cli_with_stdin(&s(&["fmt", "--stdin", "--check", "--json"]), Some(messy_b))
            .expect_err("dirty stdin must fail --check");
    let dirty_doc: serde_json::Value =
        serde_json::from_str(&stdin_dirty).expect("valid dirty stdin JSON");
    assert_eq!(dirty_doc["ok"], false, "dirty stdin:\n{stdin_dirty}");
    assert_eq!(dirty_doc["changed"], 1, "dirty stdin:\n{stdin_dirty}");

    run_cli_with_stdin(&s(&["fmt", "-", "--check"]), Some(&formatted_stdin))
        .expect("canonical stdin passes --check");
}

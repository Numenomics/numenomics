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
        // Join each `/`-separated segment individually so Windows gets native `\` separators
        // matching `fs::read_dir` output.
        let file = name
            .split('/')
            .fold(self.path.clone(), |acc, seg| acc.join(seg));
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
    assert!(sample_out.contains("7 → 3"), "sample dims:\n{sample_out}");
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
        "sbc",
        model_str,
        "--model",
        "schools",
        "--data",
        data_str,
        "--sims",
        "4",
        "--chains",
        "2",
        "--warmup",
        "30",
        "--draws",
        "30",
        "--seed",
        "42",
        "--no-cache",
        "--json",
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
fn cli_sbc_cache_dir_hits_and_no_cache_bypasses() {
    let dir = TempDir::new("sbc_cache");
    let model_path = dir.write("schools.num", SCHOOLS_NUM);
    let data_path = dir.write("data.json", SCHOOLS_DATA_JSON);
    let cache_path = dir.path.join("cache");
    let cache_flag = format!("--cache-dir={}", cache_path.display());
    let run = |extra: &[&str]| {
        let mut args = s(&[
            "sbc",
            model_path.to_str().expect("utf8 path"),
            "--data",
            data_path.to_str().expect("utf8 path"),
            "--sims=2",
            "--chains=1",
            "--warmup=20",
            "--draws=20",
        ]);
        args.extend(s(extra));
        run_cli(&args).unwrap_or_else(|text| text)
    };
    let run_json = |extra: &[&str]| {
        let mut extra = extra.to_vec();
        extra.push("--json");
        let mut doc: serde_json::Value =
            serde_json::from_str(&run(&extra)).expect("valid sbc JSON");
        let cached = doc["cached"].as_bool().expect("cached flag");
        let elapsed_ms = doc["elapsed_ms"].take().as_u64().expect("elapsed_ms");
        doc["cached"].take();
        (doc, cached, elapsed_ms)
    };
    let entries = || -> Vec<PathBuf> {
        fs::read_dir(&cache_path).map_or_else(
            |_| Vec::new(),
            |dir| dir.map(|e| e.expect("entry").path()).collect(),
        )
    };

    // `--no-cache` writes nothing, even with `--cache-dir`.
    let (uncached, cached, _) = run_json(&[&cache_flag, "--no-cache"]);
    assert!(!cached);
    assert!(!cache_path.exists());

    let (first, cached, _) = run_json(&[&cache_flag]);
    assert!(!cached);
    assert_eq!(first, uncached);
    let written = entries();
    assert_eq!(written.len(), 1, "one entry and no temporary: {written:?}");
    assert_eq!(
        written[0].extension().and_then(|e| e.to_str()),
        Some("json")
    );

    let (hit, cached, elapsed_ms) = run_json(&[&cache_flag]);
    assert!(cached);
    assert_eq!(elapsed_ms, 0);
    assert_eq!(hit, first);
    assert!(run(&[&cache_flag]).contains("(cached)"));
    let fresh_text = run(&[&cache_flag, "--no-cache"]);
    assert!(!fresh_text.contains("(cached)"), "{fresh_text}");

    // Another seed or mode is another entry; `--no-cache` does not read the existing one.
    assert!(!run_json(&[&cache_flag, "--seed=43"]).1);
    assert!(!run_json(&[&cache_flag, "--mode=posterior"]).1);
    assert_eq!(entries().len(), 3);
    assert!(!run_json(&[&cache_flag, "--no-cache"]).1);

    // A corrupt entry is recomputed and repaired.
    fs::write(&written[0], "{").expect("corrupt entry");
    let (recomputed, cached, _) = run_json(&[&cache_flag]);
    assert!(!cached);
    assert_eq!(recomputed, first);
    assert!(run_json(&[&cache_flag]).1);

    let err = run_cli(&s(&["sbc", "m.num", "--data", "d.json", "--cache-dir="]))
        .expect_err("empty cache dir");
    assert!(err.contains("--cache-dir"), "{err}");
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

#[test]
fn cli_explain_mermaid_and_json_fields() {
    let dir = TempDir::new("explain_mermaid");
    let model_path = dir.write("schools.num", SCHOOLS_NUM);
    let data_path = dir.write("data.json", SCHOOLS_DATA_JSON);
    let model_str = model_path.to_str().expect("utf8 path");
    let data_str = data_path.to_str().expect("utf8 path");

    let mermaid = run_cli(&s(&[
        "explain",
        model_str,
        "--model",
        "schools",
        "--data",
        data_str,
        "--mermaid",
    ]))
    .expect("explain --mermaid");
    assert!(mermaid.starts_with("flowchart LR\n"), "mermaid:\n{mermaid}");
    assert!(
        mermaid.contains("Model[\"schools (7 coords)\"]"),
        "mermaid:\n{mermaid}"
    );
    assert!(
        mermaid.contains("Pass 4: LogQuad 1D alpha"),
        "mermaid:\n{mermaid}"
    );
    assert!(
        mermaid.contains("NumenomicsPPL.logQuad_blockDiag_sound"),
        "mermaid:\n{mermaid}"
    );
    assert!(
        mermaid.contains("Reduced[\"ReducedPosterior (3 coords)\"]"),
        "mermaid:\n{mermaid}"
    );
    assert!(
        mermaid.contains("Recon[\"Reconstruction Kernel K(q, seed)\"]"),
        "mermaid:\n{mermaid}"
    );

    let json_out = run_cli(&s(&[
        "explain", model_str, "--model", "schools", "--data", data_str, "--json",
    ]))
    .expect("explain --json");
    let doc: serde_json::Value = serde_json::from_str(&json_out).expect("valid explain JSON");
    assert_eq!(doc["mermaid"].as_str().expect("mermaid string"), mermaid);
    assert!(doc["hmm_marginals"].is_array(), "explain doc:\n{json_out}");
    assert!(
        doc["mv_eliminations"].is_array(),
        "explain doc:\n{json_out}"
    );
    assert!(
        doc["fp_stabilizations"].is_array(),
        "explain doc:\n{json_out}"
    );
}

#[test]
fn cli_pass1_fp_stabilize_only_explain_audit_bisect() {
    let dir = TempDir::new("pass1_fp_only");
    let fp_only_src = r"
model fp_only[Obs](w: real[Obs], z: real[Obs]) {
    raw ~ normal(0, 1)
    scale = log(1 + exp(raw))
    plate i in Obs {
        observe z[i] ~ normal(exp(raw * w[i]) - 1, scale) | weight(log(1 + exp(w[i])))
    }
}
";
    let fp_only_data = r#"{
        "dims": { "Obs": 4 },
        "w": [0.2, -0.6, 1.1, 0.3],
        "z": [0.1, 0.5, -0.4, 0.2]
    }"#;
    let fp_only_path = dir.write("fp_only.num", fp_only_src);
    let fp_only_data_path = dir.write("fp_only.json", fp_only_data);
    let fp_only_str = fp_only_path.to_str().expect("utf8 path");
    let fp_only_data_str = fp_only_data_path.to_str().expect("utf8 path");

    let explain_json = run_cli(&s(&[
        "explain",
        fp_only_str,
        "--data",
        fp_only_data_str,
        "--json",
    ]))
    .expect("explain fp_only --json");
    let explain_doc: serde_json::Value =
        serde_json::from_str(&explain_json).expect("valid explain JSON");
    assert_eq!(
        explain_doc["fp_stabilizations"]
            .as_array()
            .expect("fp_stabilizations")
            .len(),
        1,
        "explain doc:\n{explain_json}"
    );
    assert!(
        explain_doc["mermaid"]
            .as_str()
            .is_some_and(|m| m.contains("Pass 1: FP Stabilize 3 expr(s)")),
        "expected Pass 1 node in mermaid:\n{explain_json}"
    );
    assert!(
        explain_doc["decisions"]
            .as_array()
            .expect("decisions")
            .iter()
            .any(|d| d["pass"] == 1
                && d["rule"] == "fp_stabilize"
                && d["status"] == "fired"
                && d["certificate_digest"]
                    .as_str()
                    .is_some_and(|h| h.len() == 64)),
        "expected fired Pass 1 decision with 64-hex digest:\n{explain_json}"
    );

    let audit_json = run_cli(&s(&[
        "audit",
        fp_only_str,
        "--data",
        fp_only_data_str,
        "--json",
    ]))
    .expect("audit fp_only --json");
    let audit_doc: serde_json::Value = serde_json::from_str(&audit_json).expect("valid audit JSON");
    assert_eq!(audit_doc["ok"], true, "audit:\n{audit_json}");
    assert_eq!(
        audit_doc["certificates_verified"], 1,
        "audit:\n{audit_json}"
    );
    assert_eq!(audit_doc["certificates"][0]["pass"], 1);
    assert_eq!(audit_doc["certificates"][0]["rule_id"], "fp_stabilize");
    assert_eq!(audit_doc["receipt"]["all_certificates_verified"], true);

    let bisect_json = run_cli(&s(&[
        "bisect",
        fp_only_str,
        "--data",
        fp_only_data_str,
        "--json",
    ]))
    .expect("bisect fp_only --json");
    let bisect_doc: serde_json::Value =
        serde_json::from_str(&bisect_json).expect("valid bisect JSON");
    assert_eq!(bisect_doc["clean"], true, "bisect:\n{bisect_json}");
    assert_eq!(bisect_doc["skipped"], serde_json::json!([]));
    let passes = bisect_doc["passes"].as_array().expect("passes");
    assert_eq!(passes[0]["mode"], "identity");
    assert_ne!(
        passes[1]["mode"], "identity",
        "Pass 1 rewrite must be audited rather than treated as identity:\n{bisect_json}"
    );
}

#[test]
fn cli_pass1_and_pass4_composed_explain_audit_bisect() {
    let dir = TempDir::new("pass1_and_pass4");
    let combined_src = r"
model fp_and_pass4[Group, Obs](g: index[Group][Obs], y: real[Obs], z: real[Obs], w: real[Obs]) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(5)
    raw ~ normal(0, 1)
    scale = log(1 + exp(raw))
    plate j in Group {
        alpha[j] ~ normal(mu, tau)
    }
    plate i in Obs {
        observe y[i] ~ normal(alpha[g[i]], 1)
        observe z[i] ~ normal(exp(raw * w[i]) - 1, scale) | weight(log(1 + exp(w[i])))
    }
}
";
    let combined_data = r#"{
        "dims": { "Group": 2, "Obs": 4 },
        "g": [0, 0, 1, 1],
        "y": [0.3, -1.0, 2.0, 0.7],
        "z": [0.1, 0.5, -0.4, 0.2],
        "w": [0.2, -0.6, 1.1, 0.3]
    }"#;
    let combined_path = dir.write("combined.num", combined_src);
    let combined_data_path = dir.write("combined.json", combined_data);
    let combined_str = combined_path.to_str().expect("utf8 path");
    let combined_data_str = combined_data_path.to_str().expect("utf8 path");

    let comb_explain_json = run_cli(&s(&[
        "explain",
        combined_str,
        "--data",
        combined_data_str,
        "--json",
    ]))
    .expect("explain combined --json");
    let comb_explain: serde_json::Value =
        serde_json::from_str(&comb_explain_json).expect("valid explain JSON");
    assert_eq!(comb_explain["orig_dim"], 5);
    assert_eq!(comb_explain["reduced_dim"], 3);
    assert_eq!(
        comb_explain["fp_stabilizations"]
            .as_array()
            .expect("fp_stabilizations")
            .len(),
        1
    );
    let comb_mermaid = comb_explain["mermaid"].as_str().expect("mermaid");
    assert!(comb_mermaid.contains("Pass 1: FP Stabilize 3 expr(s)"));
    assert!(comb_mermaid.contains("Pass 4: LogQuad 1D alpha"));

    let comb_audit_json = run_cli(&s(&[
        "audit",
        combined_str,
        "--data",
        combined_data_str,
        "--json",
    ]))
    .expect("audit combined --json");
    let comb_audit: serde_json::Value =
        serde_json::from_str(&comb_audit_json).expect("valid audit JSON");
    assert_eq!(comb_audit["ok"], true, "audit:\n{comb_audit_json}");
    assert_eq!(
        comb_audit["certificates_verified"], 2,
        "audit:\n{comb_audit_json}"
    );
    assert_eq!(comb_audit["certificates"][0]["pass"], 1);
    assert_eq!(comb_audit["certificates"][0]["rule_id"], "fp_stabilize");
    assert_eq!(comb_audit["certificates"][1]["pass"], 4);
    assert_eq!(
        comb_audit["certificates"][1]["rule_id"],
        "logquad.block_diag_eliminate"
    );

    let comb_bisect_json = run_cli(&s(&[
        "bisect",
        combined_str,
        "--data",
        combined_data_str,
        "--json",
    ]))
    .expect("bisect combined --json");
    let comb_bisect: serde_json::Value =
        serde_json::from_str(&comb_bisect_json).expect("valid bisect JSON");
    assert_eq!(comb_bisect["clean"], true, "bisect:\n{comb_bisect_json}");
    assert_eq!(comb_bisect["skipped"], serde_json::json!([]));
}

#[test]
fn cli_audit_receipt_json() {
    let dir = TempDir::new("audit_receipt");
    let model_path = dir.write("schools.num", SCHOOLS_NUM);
    let data_path = dir.write("data.json", SCHOOLS_DATA_JSON);
    let model_str = model_path.to_str().expect("utf8 path");
    let data_str = data_path.to_str().expect("utf8 path");

    let receipt_out = run_cli(&s(&[
        "audit",
        model_str,
        "--model",
        "schools",
        "--data",
        data_str,
        "--receipt",
        "--json",
    ]))
    .expect("audit --receipt --json");
    let audit_doc: serde_json::Value =
        serde_json::from_str(&receipt_out).expect("valid audit JSON");
    let receipt = &audit_doc["receipt"];
    assert_eq!(receipt["schema_version"], "numenomics-receipt/v1");
    assert_eq!(receipt["model_name"], "schools");
    assert_eq!(receipt["all_certificates_verified"], true);
    assert_eq!(
        receipt["receipt_digest"]
            .as_str()
            .expect("receipt_digest")
            .len(),
        64
    );
    let proven = receipt["proven"].as_array().expect("proven array");
    assert!(
        !proven.is_empty(),
        "expected proven entries:\n{receipt_out}"
    );
    assert_eq!(audit_doc["certificates"][0]["pass"], 4);
    assert_eq!(proven[0]["rule"], "logquad.block_diag_eliminate");
    assert_eq!(
        proven[0]["theorem"],
        "NumenomicsPPL.logQuad_blockDiag_sound"
    );
    assert_eq!(
        proven[0]["cert_digest"]
            .as_str()
            .expect("cert_digest")
            .len(),
        64
    );
    assert_eq!(proven[0]["pre_hash"].as_str().expect("pre_hash").len(), 64);
    assert_eq!(
        proven[0]["post_hash"].as_str().expect("post_hash").len(),
        64
    );
    assert!(receipt["assumed"].is_array());

    // Standalone --receipt without --json outputs valid receipt JSON.
    let standalone_receipt = run_cli(&s(&[
        "audit",
        model_str,
        "--model",
        "schools",
        "--data",
        data_str,
        "--receipt",
    ]))
    .expect("audit --receipt");
    let standalone_doc: serde_json::Value =
        serde_json::from_str(&standalone_receipt).expect("valid standalone receipt JSON");
    assert_eq!(standalone_doc["schema_version"], "numenomics-receipt/v1");
    assert_eq!(standalone_doc["receipt_digest"], receipt["receipt_digest"]);
}

#[test]
fn cli_audit_ledger_drift() {
    let dir = TempDir::new("audit_ledger");
    let model_path = dir.write("schools.num", SCHOOLS_NUM);
    let data_path = dir.write("data.json", SCHOOLS_DATA_JSON);
    let ledger_path = dir.path.join("numenomics.ledger.json");
    let model_str = model_path.to_str().expect("utf8 path");
    let data_str = data_path.to_str().expect("utf8 path");
    let ledger_str = ledger_path.to_str().expect("utf8 ledger path");

    // Couplet ledger lifecycle: NEW -> ACCEPTED -> REVISED
    let first_ledger = run_cli(&s(&[
        "audit", model_str, "--model", "schools", "--data", data_str, "--ledger", ledger_str,
        "--json",
    ]))
    .expect("audit ledger NEW");
    let first_doc: serde_json::Value = serde_json::from_str(&first_ledger).expect("first JSON");
    assert_eq!(first_doc["ledger_status"], "NEW", "first:\n{first_ledger}");
    assert!(ledger_path.exists(), "expected ledger file created");

    let second_ledger = run_cli(&s(&[
        "audit", model_str, "--model", "schools", "--data", data_str, "--ledger", ledger_str,
        "--json",
    ]))
    .expect("audit ledger ACCEPTED");
    let second_doc: serde_json::Value = serde_json::from_str(&second_ledger).expect("second JSON");
    assert_eq!(
        second_doc["ledger_status"], "ACCEPTED",
        "second:\n{second_ledger}"
    );

    let edited_src = SCHOOLS_NUM.replace("normal(0, 5)", "normal(0, 10)");
    assert_ne!(edited_src, SCHOOLS_NUM);
    fs::write(&model_path, edited_src).expect("write edited model");

    let third_ledger = run_cli(&s(&[
        "audit", model_str, "--model", "schools", "--data", data_str, "--ledger", ledger_str,
        "--json",
    ]))
    .expect("audit ledger REVISED");
    let third_doc: serde_json::Value = serde_json::from_str(&third_ledger).expect("third JSON");
    assert_eq!(
        third_doc["ledger_status"], "REVISED",
        "third:\n{third_ledger}"
    );
}

#[test]
fn cli_doc_topics_and_json() {
    let overview = run_cli(&s(&["doc"])).expect("doc overview");
    assert!(
        overview.contains("overview")
            && overview.contains("distributions")
            && overview.contains("passes"),
        "doc overview:\n{overview}"
    );

    let dists = run_cli(&s(&["doc", "distributions"])).expect("doc distributions");
    assert!(
        dists.contains("62 built-in")
            && dists.contains("pareto(m, alpha)")
            && dists.contains("mv_student_t_chol(nu, mu, L)")
            && dists.contains("beta_proportion(mu, kappa)")
            && dists.contains("hurdle_neg_binomial(theta, mu, phi)")
            && dists.contains("wiener(alpha, tau, beta, delta)")
            && dists.contains("chol_corr[Dim]")
            && dists.contains("matern52")
            && dists.contains("ode_rk45"),
        "doc distributions:\n{dists}"
    );

    let passes_json = run_cli(&s(&["doc", "passes", "--json"])).expect("doc passes --json");
    let passes_doc: serde_json::Value =
        serde_json::from_str(&passes_json).expect("valid doc passes JSON");
    assert_eq!(passes_doc["topic"], "passes");
    assert_eq!(
        passes_doc["available_topics"]
            .as_array()
            .expect("available_topics")
            .len(),
        7
    );
    let content = passes_doc["content"].as_str().expect("content string");
    assert!(
        content.contains("logQuad_blockDiag_sound")
            && content.contains("logQuad_blockDiag_mv_sound")
            && content.contains("nonCenter_sound")
            && content.contains("hmm_marginal_sound"),
        "doc passes content:\n{content}"
    );

    let unknown_err = run_cli(&s(&["doc", "bogus_topic"])).expect_err("unknown topic must fail");
    assert!(
        unknown_err.contains("unknown doc topic")
            && unknown_err.contains("overview")
            && unknown_err.contains("importers"),
        "unknown topic err:\n{unknown_err}"
    );
}

#[test]
fn cli_bench_card_json_and_svg() {
    let dir = TempDir::new("bench");
    let model_path = dir.write("schools.num", SCHOOLS_NUM);
    let data_path = dir.write("data.json", SCHOOLS_DATA_JSON);
    let svg_path = dir.path.join("card.svg");
    let model_str = model_path.to_str().expect("utf8 model path");
    let data_str = data_path.to_str().expect("utf8 data path");
    let svg_str = svg_path.to_str().expect("utf8 svg path");

    let json_out = run_cli(&s(&[
        "bench", model_str, "--data", data_str, "--iters", "20", "--card", "--svg", svg_str,
        "--json",
    ]))
    .expect("bench --card --svg --json");
    let doc: serde_json::Value = serde_json::from_str(&json_out).expect("valid bench JSON");
    assert_eq!(doc["parity_passed"], true, "bench doc:\n{json_out}");
    assert!(
        doc["certificates_verified"].as_u64().expect("certs") >= 1,
        "bench doc:\n{json_out}"
    );
    let before_dim = doc["before_dim"].as_u64().expect("before_dim");
    let after_dim = doc["after_dim"].as_u64().expect("after_dim");
    assert!(
        after_dim < before_dim,
        "expected dimension reduction ({before_dim} -> {after_dim}):\n{json_out}"
    );
    let card_text = doc["card_text"].as_str().expect("card_text");
    assert!(
        card_text.contains("numenomics speedup receipt")
            && card_text.contains("parity PASS")
            && card_text.contains("VERIFIED"),
        "card_text:\n{card_text}"
    );
    assert_eq!(doc["svg_path"].as_str(), Some(svg_str));

    let svg = fs::read_to_string(&svg_path).expect("read generated SVG");
    assert!(
        svg.starts_with("<svg ") && svg.trim_end().ends_with("</svg>"),
        "invalid SVG:\n{svg}"
    );
    assert!(
        svg.contains("schools") && svg.contains("parity PASS"),
        "SVG missing expected fields:\n{svg}"
    );
}

#[test]
fn ppl_crates_contain_no_unsafe() {
    let workspace_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let crates = [
        "numenomics-model",
        "numenomics-syntax",
        "numenomics-ref",
        "numenomics-cert",
        "numenomics-passes",
        "numenomics-lower",
        "numenomics-stan-import",
        "numenomics-lsp",
        "numenomics-cli",
    ];
    let patterns = ["unsafe {", "unsafe fn", "unsafe impl", "unsafe trait"];

    let mut files = Vec::new();
    for crate_name in crates {
        let src_dir = workspace_root.join("crates").join(crate_name).join("src");
        collect_rs_files(&src_dir, &mut files);
    }
    let wasm_ppl = workspace_root.join("bindings/numenomics-wasm/src/ppl.rs");
    assert!(
        wasm_ppl.exists(),
        "expected wasm PPL binding at {}",
        wasm_ppl.display()
    );
    files.push(wasm_ppl);

    assert!(!files.is_empty(), "expected .rs source files to scan");
    let mut violations = Vec::new();
    for path in files {
        let contents = fs::read_to_string(&path)
            .unwrap_or_else(|err| panic!("failed to read {}: {err}", path.display()));
        for (line_idx, line) in contents.lines().enumerate() {
            let trimmed = line.trim_start();
            if trimmed.starts_with("//") {
                continue;
            }
            for pat in patterns {
                if trimmed.contains(pat) {
                    violations.push(format!(
                        "{}:{}: contains `{pat}`",
                        path.display(),
                        line_idx + 1
                    ));
                }
            }
        }
    }
    assert!(
        violations.is_empty(),
        "found forbidden `unsafe` in PPL crates:\n{}",
        violations.join("\n")
    );
}

fn collect_rs_files(dir: &std::path::Path, out: &mut Vec<PathBuf>) {
    let entries = fs::read_dir(dir)
        .unwrap_or_else(|err| panic!("failed to read dir {}: {err}", dir.display()));
    for entry in entries {
        let path = entry.expect("dir entry").path();
        if path.is_dir() {
            collect_rs_files(&path, out);
        } else if path.extension().and_then(|ext| ext.to_str()) == Some("rs") {
            out.push(path);
        }
    }
}

fn make_collinear_design_json(n: u32, p: u32) -> serde_json::Value {
    let mut x = Vec::with_capacity((n * p) as usize);
    let mut y = Vec::with_capacity(n as usize);
    for i in 0..n {
        let base = (f64::from(i) - f64::from(n) * 0.5) / f64::from(n).max(1.0);
        let mut row = Vec::with_capacity(p as usize);
        for j in 0..p {
            let eps = f64::from((i * 13 + j * 7 + 3) % 11) * 1e-2 - 0.05;
            let val = if j == 0 { base } else { base + 0.08 * eps };
            row.push(val);
            x.push(val);
        }
        let noise = f64::from((i * 17 + 5) % 9) * 0.05 - 0.2;
        y.push(0.5 + 1.2 * row[0] - 0.4 * row[1] + noise);
    }
    serde_json::json!({
        "dims": { "N": n, "P": p },
        "X": x,
        "y": y,
    })
}

#[test]
#[allow(clippy::too_many_lines)]
fn cli_collinear_regression_fires_thin_qr_and_ablates() {
    let model_src = r"
module test.cli_thin_qr

model linreg[N, P](X: real[N, P], y: real[N]) {
    alpha ~ normal(0, 5)
    beta: real[P] ~ normal(0, 2)
    sigma: positive ~ exponential(1)
    plate i in N {
        observe y[i] ~ normal(alpha + dot(X[i], beta), sigma)
    }
}
";
    let dir = TempDir::new("cli_thin_qr");
    let model_path = dir.write("linreg.num", model_src);
    let data_val = make_collinear_design_json(24, 3);
    let data_path = dir.write("data.json", &data_val.to_string());
    let newdata_val = serde_json::json!({
        "dims": { "N": 4, "P": 3 },
        "X": [0.1, 0.11, 0.09, -0.2, -0.19, -0.21, 0.3, 0.31, 0.29, 0.0, 0.01, -0.01],
    });
    let newdata_path = dir.write("newdata.json", &newdata_val.to_string());
    let fit_path = dir.path.join("linreg.numfit");
    let model_str = model_path.to_str().expect("utf8 model path");
    let data_str = data_path.to_str().expect("utf8 data path");
    let newdata_str = newdata_path.to_str().expect("utf8 newdata path");
    let fit_str = fit_path.to_str().expect("utf8 fit path");

    // 1. `explain --data` fires Pass 5 `thin_qr` automatically.
    let exp_out = run_cli(&s(&["explain", model_str, "--data", data_str, "--json"]))
        .expect("explain collinear regression");
    let exp_doc: serde_json::Value = serde_json::from_str(&exp_out).expect("explain JSON");
    let decisions = exp_doc["decisions"].as_array().expect("decisions");
    assert!(
        decisions
            .iter()
            .any(|d| d["rule"] == "pass5.thin_qr" && d["status"] == "fired"),
        "expected pass5.thin_qr to fire with collinear X:\n{exp_out}"
    );

    // 2. `--ablate-pass thin_qr` suppresses `thin_qr`.
    let exp_abl_out = run_cli(&s(&[
        "explain",
        model_str,
        "--data",
        data_str,
        "--ablate-pass",
        "thin_qr",
        "--json",
    ]))
    .expect("explain --ablate-pass thin_qr");
    let exp_abl_doc: serde_json::Value =
        serde_json::from_str(&exp_abl_out).expect("ablated explain JSON");
    let abl_decisions = exp_abl_doc["decisions"].as_array().expect("abl decisions");
    assert!(
        !abl_decisions
            .iter()
            .any(|d| d["rule"] == "pass5.thin_qr" && d["status"] == "fired"),
        "expected --ablate-pass thin_qr to suppress pass5.thin_qr:\n{exp_abl_out}"
    );

    // 3. `plan --data` emits a valid `inference-plan/v3` carrying the Thin-QR rewrite witness.
    let plan_out = run_cli(&s(&["plan", model_str, "--data", data_str, "--json"]))
        .expect("plan collinear regression");
    let plan_doc: serde_json::Value = serde_json::from_str(&plan_out).expect("plan JSON");
    assert_eq!(plan_doc["schema"], "inference-plan/v3");
    let witnesses = plan_doc["schedule"]["rewrite_witnesses"]
        .as_array()
        .expect("rewrite_witnesses");
    assert!(
        witnesses.iter().any(|w| w["rule"] == "pass5.thin_qr"),
        "expected pass5.thin_qr witness in plan:\n{plan_out}"
    );

    // 4. `sample --data` fires Thin-QR, reconstructs original `beta[0..3]`, and feeds
    //    `predict`, `loo`, and `priorsense` cleanly.
    let sample_out = run_cli(&s(&[
        "sample",
        model_str,
        "--data",
        data_str,
        "--chains",
        "2",
        "--warmup",
        "40",
        "--draws",
        "40",
        "--seed",
        "42",
        "--save-fit",
        fit_str,
        "--json",
    ]))
    .expect("sample collinear regression");
    let sample_doc: serde_json::Value = serde_json::from_str(&sample_out).expect("sample JSON");
    assert_eq!(sample_doc["ok"], true);
    assert!(
        sample_doc["certificates_verified"].as_u64().unwrap_or(0) >= 1,
        "expected Thin-QR certificate verified during sample:\n{sample_out}"
    );
    let summary_names: Vec<&str> = sample_doc["summaries"]
        .as_array()
        .expect("summaries")
        .iter()
        .filter_map(|row| row["name"].as_str())
        .collect();
    assert!(
        summary_names.contains(&"alpha")
            && summary_names.contains(&"beta[0]")
            && summary_names.contains(&"beta[1]")
            && summary_names.contains(&"beta[2]")
            && summary_names.contains(&"sigma"),
        "expected original constrained parameter names in summaries, got: {summary_names:?}"
    );
    assert!(
        !summary_names.iter().any(|n| n.contains("theta_qr")),
        "internal Thin-QR auxiliary must not leak into summaries: {summary_names:?}"
    );

    let pred_out = run_cli(&s(&[
        "predict",
        fit_str,
        "--newdata",
        newdata_str,
        "--kind",
        "epred",
        "--json",
    ]))
    .expect("predict epred after thin_qr");
    let pred_doc: serde_json::Value = serde_json::from_str(&pred_out).expect("predict JSON");
    assert_eq!(
        pred_doc["summaries"].as_array().map(Vec::len),
        Some(4),
        "predict JSON:\n{pred_out}"
    );

    let loo_out =
        run_cli(&s(&["loo", fit_str, "--data", data_str, "--json"])).expect("loo after thin_qr");
    let loo_doc: serde_json::Value = serde_json::from_str(&loo_out).expect("loo JSON");
    assert!(
        loo_doc["elpd_loo"].as_f64().is_some_and(f64::is_finite),
        "loo JSON:\n{loo_out}"
    );

    let ps_out = run_cli(&s(&["priorsense", fit_str, "--data", data_str, "--json"]))
        .expect("priorsense after thin_qr");
    let ps_doc: serde_json::Value = serde_json::from_str(&ps_out).expect("priorsense JSON");
    assert!(
        ps_doc["params"]
            .as_array()
            .is_some_and(|rows| !rows.is_empty()),
        "priorsense JSON:\n{ps_out}"
    );

    // 5. `sample --ablate-pass thin_qr` suppresses Thin-QR cleanly.
    let sample_abl_out = run_cli(&s(&[
        "sample",
        model_str,
        "--data",
        data_str,
        "--ablate-pass",
        "thin_qr",
        "--chains",
        "2",
        "--warmup",
        "30",
        "--draws",
        "30",
        "--seed",
        "42",
        "--json",
    ]))
    .expect("sample --ablate-pass thin_qr");
    let sample_abl_doc: serde_json::Value =
        serde_json::from_str(&sample_abl_out).expect("ablated sample JSON");
    assert_eq!(sample_abl_doc["ok"], true);
    assert_eq!(sample_abl_doc["certificates_verified"], 0);
}

#[test]
#[allow(clippy::too_many_lines)]
fn cli_hierarchical_model_fires_partial_center_ablates_and_nested_pc_samples() {
    let glmm_src = r"
module test.cli_partial_center

model glmm_pc[G, N](g: index[G][N], y: int[N]) {
    mu ~ normal(0, 2)
    tau: positive ~ half_normal(1)
    plate j in G {
        u[j] ~ normal(mu, tau)
    }
    plate i in N {
        observe y[i] ~ bernoulli_logit(u[g[i]])
    }
}
";
    let glmm_data = r#"{"dims":{"G":3,"N":6},"g":[0,0,1,1,2,2],"y":[1,0,1,1,0,0]}"#;
    let glmm_newdata = r#"{"dims":{"G":3,"N":2},"g":[0,2]}"#;

    let dir = TempDir::new("cli_partial_center");
    let model_path = dir.write("glmm.num", glmm_src);
    let data_path = dir.write("data.json", glmm_data);
    let newdata_path = dir.write("newdata.json", glmm_newdata);
    let fit_path = dir.path.join("glmm.numfit");
    let model_str = model_path.to_str().expect("utf8 model path");
    let data_str = data_path.to_str().expect("utf8 data path");
    let newdata_str = newdata_path.to_str().expect("utf8 newdata path");
    let fit_str = fit_path.to_str().expect("utf8 fit path");

    // 1. `explain --data` fires `pass5.partial_center`.
    let exp_out = run_cli(&s(&["explain", model_str, "--data", data_str, "--json"]))
        .expect("explain glmm_pc");
    let exp_doc: serde_json::Value = serde_json::from_str(&exp_out).expect("explain JSON");
    assert!(
        exp_doc["decisions"]
            .as_array()
            .expect("decisions")
            .iter()
            .any(|d| d["rule"] == "pass5.partial_center" && d["status"] == "fired"),
        "expected pass5.partial_center to fire:\n{exp_out}"
    );

    // 2. `--ablate-pass partial_center` suppresses `pass5.partial_center`.
    let exp_abl_out = run_cli(&s(&[
        "explain",
        model_str,
        "--data",
        data_str,
        "--ablate-pass",
        "partial_center",
        "--json",
    ]))
    .expect("explain --ablate-pass partial_center");
    let exp_abl_doc: serde_json::Value =
        serde_json::from_str(&exp_abl_out).expect("ablated explain JSON");
    assert!(
        !exp_abl_doc["decisions"]
            .as_array()
            .expect("abl decisions")
            .iter()
            .any(|d| d["rule"] == "pass5.partial_center" && d["status"] == "fired"),
        "expected --ablate-pass partial_center to suppress pass5.partial_center:\n{exp_abl_out}"
    );

    // 3. `plan --data` emits valid `inference-plan/v3` carrying `pass5.partial_center`.
    let plan_out =
        run_cli(&s(&["plan", model_str, "--data", data_str, "--json"])).expect("plan glmm_pc");
    let plan_doc: serde_json::Value = serde_json::from_str(&plan_out).expect("plan JSON");
    assert_eq!(plan_doc["schema"], "inference-plan/v3");
    assert!(
        plan_doc["schedule"]["rewrite_witnesses"]
            .as_array()
            .expect("witnesses")
            .iter()
            .any(|w| w["rule"] == "pass5.partial_center"),
        "expected pass5.partial_center witness in plan:\n{plan_out}"
    );

    // 4. `sample`, `predict`, `loo`, and `priorsense` reconstruct original `u[0..3]` cleanly.
    let sample_out = run_cli(&s(&[
        "sample",
        model_str,
        "--data",
        data_str,
        "--chains",
        "2",
        "--warmup",
        "40",
        "--draws",
        "40",
        "--seed",
        "42",
        "--save-fit",
        fit_str,
        "--json",
    ]))
    .expect("sample glmm_pc");
    let sample_doc: serde_json::Value = serde_json::from_str(&sample_out).expect("sample JSON");
    assert_eq!(sample_doc["ok"], true);
    assert_eq!(sample_doc["certificates_verified"], 1);
    let summary_names: Vec<&str> = sample_doc["summaries"]
        .as_array()
        .expect("summaries")
        .iter()
        .filter_map(|row| row["name"].as_str())
        .collect();
    assert!(
        summary_names.contains(&"mu")
            && summary_names.contains(&"tau")
            && summary_names.contains(&"u[0]")
            && summary_names.contains(&"u[1]")
            && summary_names.contains(&"u[2]"),
        "expected original constrained names in summaries, got: {summary_names:?}"
    );
    assert!(
        !summary_names.iter().any(|n| n.contains("_pc")),
        "internal partial-centering auxiliary leaked: {summary_names:?}"
    );

    let pred_out = run_cli(&s(&[
        "predict",
        fit_str,
        "--newdata",
        newdata_str,
        "--kind",
        "epred",
        "--json",
    ]))
    .expect("predict epred after partial_center");
    let pred_doc: serde_json::Value = serde_json::from_str(&pred_out).expect("pred json");
    assert_eq!(
        pred_doc["summaries"].as_array().map(Vec::len),
        Some(2),
        "pred JSON:\n{pred_out}"
    );

    let loo_out = run_cli(&s(&["loo", fit_str, "--data", data_str, "--json"]))
        .expect("loo after partial_center");
    let loo_doc: serde_json::Value = serde_json::from_str(&loo_out).expect("loo json");
    assert!(
        loo_doc["elpd_loo"].as_f64().is_some_and(f64::is_finite),
        "loo JSON:\n{loo_out}"
    );

    let ps_out = run_cli(&s(&["priorsense", fit_str, "--data", data_str, "--json"]))
        .expect("priorsense after partial_center");
    let ps_doc: serde_json::Value = serde_json::from_str(&ps_out).expect("ps json");
    assert!(
        ps_doc["params"]
            .as_array()
            .is_some_and(|rows| !rows.is_empty()),
        "ps JSON:\n{ps_out}"
    );

    // 5. Nested hierarchical `nested_pc[H, J, N]` explains, audits, and samples cleanly.
    let nested_src = r"
module test.cli_nested_pc

model nested_pc[H, J, N](
    h: index[H][J],
    j_idx: index[J][N],
    y: int[N],
) {
    mu: real ~ normal(0.0, 3.0)
    tau_v: positive ~ half_normal(1.5)
    plate k in H {
        v[k]: real ~ normal(mu, tau_v)
        tau_u[k]: positive ~ half_normal(1.0)
    }
    plate j in J {
        u[j]: real ~ normal(v[h[j]], tau_u[h[j]])
    }
    plate i in N {
        observe y[i] ~ bernoulli_logit(u[j_idx[i]])
    }
}
";
    let nested_data = r#"{"dims":{"H":3,"J":6,"N":12},"h":[0,0,1,1,2,2],"j_idx":[0,0,1,2,2,3,4,4,5,5,0,3],"y":[1,0,1,1,0,0,1,1,0,1,0,1]}"#;
    let nested_path = dir.write("nested_pc.num", nested_src);
    let nested_data_path = dir.write("nested_data.json", nested_data);
    let nested_str = nested_path.to_str().expect("utf8 nested path");
    let nested_data_str = nested_data_path.to_str().expect("utf8 nested data path");

    let nested_audit_out = run_cli(&s(&[
        "audit",
        nested_str,
        "--data",
        nested_data_str,
        "--json",
    ]))
    .expect("audit nested_pc");
    let nested_audit: serde_json::Value =
        serde_json::from_str(&nested_audit_out).expect("nested audit JSON");
    assert_eq!(nested_audit["passed"], true, "{nested_audit_out}");

    let nested_sample_out = run_cli(&s(&[
        "sample",
        nested_str,
        "--data",
        nested_data_str,
        "--chains",
        "2",
        "--warmup",
        "30",
        "--draws",
        "30",
        "--seed",
        "42",
        "--json",
    ]))
    .expect("sample nested_pc");
    let nested_sample: serde_json::Value =
        serde_json::from_str(&nested_sample_out).expect("nested sample JSON");
    assert_eq!(nested_sample["ok"], true, "{nested_sample_out}");
}

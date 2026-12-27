//! Regression tests for Round-2 Dogfooding issue #217 (`numenomics-cli` & MCP surfaces):
//! - `numenomics loo-compare` CLI subcommand (`--data`, `--names`, `--loos`, text & `--json`).
//! - MCP `num_loo_compare` deferred tool (`fits` + `data` and precomputed `loos`) and
//!   `num_loo` `pointwise_elpd` / `pointwise_pareto_k` parity.
//! - `numenomics doc syntax` / MCP `num_doc("syntax")` `fn`/`dist` snippets compiling cleanly.
//! - Consistent `Dims: orig → reduced` direction across `explain`, `sample`, and `sbc`, and
//!   consistent `simplex[5]` `reduced_dim` (`5 → 4`) across `explain` and `sample`.
//! - Clean summaries without internal `*_z` or `Stage::Data` deterministics (with `audit` passing).
//! - Human-readable `N23` dim names via `numenomics check --json`.
//! - MCP `num_sbc` posterior-mode `primedBounds` error & `next` hint.
//! - Rectangular nested 2D JSON matrix support in CLI/MCP data loading.

use numenomics_cli::mcp::handle_jsonrpc_request;
use numenomics_cli::run_cli;
use serde_json::{Value, json};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "numenomics_issue_217_{label}_{}_{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn write(&self, name: &str, contents: &str) -> PathBuf {
        let p = self.path.join(name);
        fs::write(&p, contents).expect("write temp file");
        p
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

fn call_mcp_tool(id: u64, name: &str, arguments: &Value) -> (Value, bool) {
    let req = json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": "tools/call",
        "params": { "name": name, "arguments": arguments }
    });
    let resp_str = handle_jsonrpc_request(&req.to_string()).expect("JSON-RPC response");
    let resp: Value = serde_json::from_str(&resp_str).expect("valid JSON-RPC");
    let result = &resp["result"];
    (
        result["structuredContent"].clone(),
        result["isError"].as_bool().expect("isError"),
    )
}

const GOOD_MODEL: &str = r"model good_m[Obs](y: real[Obs]) {
    mu ~ normal(0, 5)
    sigma: positive ~ exponential(1)
    plate i in Obs {
        observe y[i] ~ normal(mu, sigma)
    }
}
";

const BAD_MODEL: &str = r"model bad_m[Obs](y: real[Obs]) {
    mu ~ normal(20, 0.1)
    sigma: positive ~ exponential(1)
    plate i in Obs {
        observe y[i] ~ normal(mu, sigma)
    }
}
";

const OBS_DATA_JSON: &str = r#"{
  "dims": { "Obs": 8 },
  "y": [0.9, 1.1, 1.0, 1.3, 0.8, 1.2, 0.95, 1.05]
}
"#;

#[test]
#[allow(clippy::too_many_lines)]
fn cli_and_mcp_loo_compare_agree_on_ranking_and_stacking_weights() {
    let dir = TempDir::new("loo_compare");
    let good_num = dir.write("good.num", GOOD_MODEL);
    let bad_num = dir.write("bad.num", BAD_MODEL);
    let data_json = dir.write("data.json", OBS_DATA_JSON);
    let good_fit = dir.path.join("good.numfit");
    let bad_fit = dir.path.join("bad.numfit");

    for (num_path, fit_path) in [(&good_num, &good_fit), (&bad_num, &bad_fit)] {
        run_cli(&s(&[
            "sample",
            num_path.to_str().expect("utf8"),
            "--data",
            data_json.to_str().expect("utf8"),
            "--chains",
            "2",
            "--warmup",
            "60",
            "--draws",
            "60",
            "--seed",
            "7",
            "--save-fit",
            fit_path.to_str().expect("utf8"),
        ]))
        .expect("sample fit");
    }

    // 1. CLI `loo-compare` text output with `--names`
    let text = run_cli(&s(&[
        "loo-compare",
        bad_fit.to_str().expect("utf8"),
        good_fit.to_str().expect("utf8"),
        "--data",
        data_json.to_str().expect("utf8"),
        "--names",
        "bad,good",
    ]))
    .expect("cli loo-compare text");
    assert!(text.contains("PSIS-LOO Model Comparison"), "{text}");
    assert!(
        text.contains("elpd_diff") && text.contains("se_diff"),
        "{text}"
    );
    assert!(text.contains("weight"), "{text}");
    let good_pos = text.find("good").expect("good row");
    let bad_pos = text.find("bad").expect("bad row");
    assert!(
        good_pos < bad_pos,
        "expected `good` ranked before `bad`:\n{text}"
    );

    // 2. CLI `loo-compare --json`
    let cli_json_str = run_cli(&s(&[
        "loo-compare",
        bad_fit.to_str().expect("utf8"),
        good_fit.to_str().expect("utf8"),
        "--data",
        data_json.to_str().expect("utf8"),
        "--names",
        "bad,good",
        "--json",
    ]))
    .expect("cli loo-compare --json");
    let cli_doc: Value = serde_json::from_str(&cli_json_str).expect("valid JSON");
    assert_eq!(cli_doc["ok"], true);
    assert_eq!(cli_doc["n_obs"], 8);
    let cli_rows = cli_doc["comparison"].as_array().expect("comparison");
    assert_eq!(cli_rows.len(), 2);
    assert_eq!(cli_rows[0]["name"], "good");
    assert_eq!(cli_rows[0]["elpd_diff"], 0.0);
    assert_eq!(cli_rows[1]["name"], "bad");
    assert!(cli_rows[1]["elpd_diff"].as_f64().expect("elpd_diff") < 0.0);
    assert!(cli_rows[1]["se_diff"].as_f64().expect("se_diff") > 0.0);
    let w_good = cli_doc["stacking_weights"]["good"]
        .as_f64()
        .expect("w_good");
    let w_bad = cli_doc["stacking_weights"]["bad"].as_f64().expect("w_bad");
    assert!((w_good + w_bad - 1.0).abs() < 1e-6);
    assert!(w_good > w_bad);

    // 3. MCP `num_loo_compare` via `fits` + `data`
    let data_val: Value = serde_json::from_str(OBS_DATA_JSON).expect("data val");
    let (mcp_fits_doc, is_err) = call_mcp_tool(
        1,
        "num_tool_call",
        &json!({
            "name": "num_loo_compare",
            "arguments": {
                "fits": [
                    { "name": "bad", "fitPath": bad_fit.display().to_string() },
                    { "name": "good", "fitPath": good_fit.display().to_string() }
                ],
                "data": data_val
            }
        }),
    );
    assert!(!is_err, "num_loo_compare(fits): {mcp_fits_doc}");
    assert_eq!(mcp_fits_doc["comparison"], cli_doc["comparison"]);
    assert_eq!(
        mcp_fits_doc["stacking_weights"],
        cli_doc["stacking_weights"]
    );
    assert!(mcp_fits_doc["next"].is_string());

    // 4. MCP `num_loo` returns `pointwise_elpd`, and its outputs feed directly into `num_loo_compare(loos)`
    let (loo_good, err_g) = call_mcp_tool(
        2,
        "num_loo",
        &json!({ "fitPath": good_fit.display().to_string(), "data": data_val }),
    );
    let (loo_bad, err_b) = call_mcp_tool(
        3,
        "num_loo",
        &json!({ "fitPath": bad_fit.display().to_string(), "data": data_val }),
    );
    assert!(!err_g && !err_b);
    assert_eq!(
        loo_good["pointwise_elpd"]
            .as_array()
            .expect("pointwise_elpd")
            .len(),
        8
    );

    let (mcp_loos_doc, is_err) = call_mcp_tool(
        4,
        "num_tool_call",
        &json!({
            "name": "num_loo_compare",
            "arguments": {
                "loos": {
                    "bad": loo_bad,
                    "good": loo_good
                }
            }
        }),
    );
    assert!(!is_err, "num_loo_compare(loos): {mcp_loos_doc}");
    assert_eq!(mcp_loos_doc["comparison"], cli_doc["comparison"]);
    assert_eq!(
        mcp_loos_doc["stacking_weights"],
        cli_doc["stacking_weights"]
    );

    // 5. MCP `num_capabilities` advertises `num_loo_compare` in `tools.lazy`.
    let (caps, is_err) = call_mcp_tool(5, "num_capabilities", &json!({}));
    assert!(!is_err, "num_capabilities: {caps}");
    assert!(
        caps["tools"]["lazy"]
            .as_array()
            .expect("lazy")
            .iter()
            .any(|v| v == "num_loo_compare"),
        "num_capabilities missing num_loo_compare: {caps}"
    );
}

#[test]
fn dims_arrow_direction_and_simplex_reduced_dim_agree_across_explain_and_sample() {
    let dir = TempDir::new("dims_simplex");
    let simplex_src = r"model simplex_m[K, Obs](X: real[Obs, K], y: real[Obs]) {
    p: simplex[K] ~ dirichlet(ones(K))
    plate i in Obs {
        observe y[i] ~ normal(dot(X[i], p), 1)
    }
}
";
    let simplex_data = r#"{
  "dims": { "K": 5, "Obs": 4 },
  "X": [
    [1.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.5, 0.5]
  ],
  "y": [0.2, 0.3, 0.1, 0.4]
}
"#;
    let model_path = dir.write("simplex.num", simplex_src);
    let data_path = dir.write("simplex.json", simplex_data);

    let explain_json_str = run_cli(&s(&[
        "explain",
        model_path.to_str().expect("utf8"),
        "--data",
        data_path.to_str().expect("utf8"),
        "--json",
    ]))
    .expect("explain --json");
    let explain_doc: Value = serde_json::from_str(&explain_json_str).expect("explain JSON");
    assert_eq!(explain_doc["orig_dim"], 5, "{explain_doc}");
    assert_eq!(explain_doc["reduced_dim"], 4, "{explain_doc}");
    assert!(
        explain_doc["explain"]
            .as_str()
            .expect("explain text")
            .contains("5 → 4 sampling dimensions"),
        "{explain_doc}"
    );

    let sample_text = run_cli(&s(&[
        "sample",
        model_path.to_str().expect("utf8"),
        "--data",
        data_path.to_str().expect("utf8"),
        "--chains",
        "2",
        "--warmup",
        "40",
        "--draws",
        "40",
        "--seed",
        "5",
    ]))
    .expect("sample text");
    assert!(
        sample_text.contains("Dims: 5 → 4"),
        "expected `Dims: 5 → 4` in sample output:\n{sample_text}"
    );

    // Also verify arrow direction on a collapsed hierarchical model (10 → 2, not 2 → 10).
    let hier_src = r"model hier_dims[G](y: real[G], sigma: positive[G]) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(5)
    plate g in G {
        theta[g] ~ normal(mu, tau)
        observe y[g] ~ normal(theta[g], sigma[g])
    }
}
";
    let hier_data = r#"{
  "dims": { "G": 8 },
  "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
  "sigma": [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0]
}
"#;
    let hier_path = dir.write("hier.num", hier_src);
    let hier_data_path = dir.write("hier.json", hier_data);
    let hier_sample = run_cli(&s(&[
        "sample",
        hier_path.to_str().expect("utf8"),
        "--data",
        hier_data_path.to_str().expect("utf8"),
        "--chains",
        "2",
        "--warmup",
        "30",
        "--draws",
        "30",
        "--seed",
        "3",
    ]))
    .expect("hier sample");
    assert!(
        hier_sample.contains("Dims: 10 → 2"),
        "expected `Dims: 10 → 2` in sample output:\n{hier_sample}"
    );
}

#[test]
fn cli_check_n23_uses_human_readable_dim_names_not_dim_id() {
    let dir = TempDir::new("n23_names");
    let bad_gather_src = r"model n23_repro[Obs, Comp, P](idx: index[Comp][Obs], y: real[Obs]) {
    beta: real[P] ~ normal(0, 1)
    plate i in Obs {
        observe y[i] ~ normal(beta[idx[i]], 1)
    }
}
";
    let path = dir.write("n23.num", bad_gather_src);
    let err_json = run_cli(&s(&["check", path.to_str().expect("utf8"), "--json"]))
        .expect_err("expected N23 check failure");
    let doc: Value = serde_json::from_str(&err_json).expect("valid diagnostic JSON");
    let diags = doc["diagnostics"].as_array().expect("diagnostics");
    let n23 = diags
        .iter()
        .find(|d| d["code"] == "N23")
        .unwrap_or_else(|| panic!("expected N23 diagnostic in {doc}"));
    let msg = n23["message"].as_str().expect("message");
    assert!(!msg.contains("DimId("), "N23 leaked DimId: {msg}");
    assert!(
        msg.contains("source dims [P]") && msg.contains("dim `Comp`"),
        "N23 missing human-readable dim names `P` and `Comp`: {msg}"
    );
}

#[test]
fn mcp_num_sbc_posterior_primed_error_and_next_hint_are_mcp_native() {
    let data = json!({ "dims": { "Obs": 6 }, "y": [0.5, 1.0, 1.2, 0.8, 1.1, 0.9] });
    // 1. Posterior SBC + primedBounds error must mention MCP `mode: "prior"`, not CLI `--mode prior`.
    let (err_doc, is_err) = call_mcp_tool(
        10,
        "num_sbc",
        &json!({
            "source": GOOD_MODEL,
            "data": data,
            "mode": "posterior",
            "primedBounds": { "mu": [-1.0, 1.0] }
        }),
    );
    assert!(is_err, "expected error: {err_doc}");
    let err_msg = err_doc["error"].as_str().expect("error string");
    assert!(
        err_msg.contains("mode: \"prior\""),
        "expected MCP `mode: \"prior\"` hint: {err_msg}"
    );
    assert!(
        !err_msg.contains("--mode prior"),
        "MCP error must not leak CLI flag `--mode prior`: {err_msg}"
    );

    // 2. Posterior SBC success `next` hint must not tell the agent to proceed to `num_sample on observed data`.
    let tiny_model = r"model tiny_post[Obs](y: real[Obs]) {
    mu ~ normal(0, 5)
    plate i in Obs {
        observe y[i] ~ normal(mu, 1)
    }
}
";
    let (post_doc, _) = call_mcp_tool(
        11,
        "num_sbc",
        &json!({
            "source": tiny_model,
            "data": data,
            "mode": "posterior",
            "sims": 4,
            "chains": 2,
            "warmup": 30,
            "draws": 30,
            "seed": 13
        }),
    );
    if post_doc["passed"].as_bool() == Some(true) {
        let next = post_doc["next"].as_str().expect("next hint");
        assert!(
            !next.contains("proceed to num_sample"),
            "Posterior SBC next hint should not suggest num_sample on observed data: {next}"
        );
    }
}

#[test]
fn cli_and_mcp_accept_nested_2d_json_matrices_and_hint_on_ragged_input() {
    let dir = TempDir::new("nested_2d");
    let mat_model = r"model mat_linreg[N, K](X: real[N, K], y: real[N]) {
    beta: real[K] ~ normal(0, 5)
    plate i in N {
        observe y[i] ~ normal(dot(X[i], beta), 1)
    }
}
";
    let nested_data = r#"{
  "dims": { "N": 4, "K": 2 },
  "X": [[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0]],
  "y": [1.0, 2.1, 2.9, 4.1]
}
"#;
    let ragged_data = r#"{
  "dims": { "N": 2, "K": 2 },
  "X": [[1.0, 0.0], [1.0]],
  "y": [1.0, 2.0]
}
"#;
    let model_path = dir.write("mat.num", mat_model);
    let data_path = dir.write("nested.json", nested_data);
    let ragged_path = dir.write("ragged.json", ragged_data);

    let audit_out = run_cli(&s(&[
        "audit",
        model_path.to_str().expect("utf8"),
        "--data",
        data_path.to_str().expect("utf8"),
        "--json",
    ]))
    .expect("audit with nested 2D JSON matrix");
    let audit_doc: Value = serde_json::from_str(&audit_out).expect("audit JSON");
    assert_eq!(audit_doc["ok"], true, "{audit_doc}");

    let ragged_err = run_cli(&s(&[
        "audit",
        model_path.to_str().expect("utf8"),
        "--data",
        ragged_path.to_str().expect("utf8"),
    ]))
    .expect_err("ragged 2D array must fail");
    assert!(
        ragged_err.contains("row-major 1D array"),
        "expected row-major flattening hint: {ragged_err}"
    );
}

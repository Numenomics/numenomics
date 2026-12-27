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
#[allow(clippy::too_many_lines)]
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

    // Transposed 2D matrix (`2x4` passed for `real[4, 2]`) must be rejected with expected vs actual shape.
    let transposed_path = dir.write(
        "transposed.json",
        r#"{
  "dims": { "N": 4, "K": 2 },
  "X": [[1.0, 1.0, 1.0, 1.0], [0.0, 1.0, 2.0, 3.0]],
  "y": [1.0, 2.1, 2.9, 4.1]
}
"#,
    );
    let transposed_err = run_cli(&s(&[
        "audit",
        model_path.to_str().expect("utf8"),
        "--data",
        transposed_path.to_str().expect("utf8"),
    ]))
    .expect_err("transposed 2D matrix must fail");
    assert!(
        transposed_err.contains("[2, 4]") && transposed_err.contains("N=4"),
        "expected shape mismatch error: {transposed_err}"
    );

    // 3D nested tensor: valid 2x2x2 accepted, ragged-across-parents / mixed-depth / wrong-rank rejected.
    let cube_model = r"model cube_cli[A, seq B, seq C](T: real[A, B, C], y: real[A]) {
    mu ~ normal(0, 5)
    plate i in A {
        observe y[i] ~ normal(mu + T[i, 0, 0], 1)
    }
}
";
    let cube_path = dir.write("cube.num", cube_model);
    let cube_ok = dir.write(
        "cube_ok.json",
        r#"{
  "dims": { "A": 2, "B": 2, "C": 2 },
  "T": [[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]],
  "y": [1.0, 5.0]
}"#,
    );
    let cube_explain = run_cli(&s(&[
        "explain",
        cube_path.to_str().expect("utf8"),
        "--data",
        cube_ok.to_str().expect("utf8"),
        "--json",
    ]))
    .expect("valid 3D JSON tensor accepted");
    let cube_doc: Value = serde_json::from_str(&cube_explain).expect("cube explain JSON");
    assert_eq!(cube_doc["ok"], true);

    for (label, json_body, expected_substr) in [
        (
            "ragged_3d.json",
            r#"{"dims":{"A":2,"B":2,"C":3},"T":[[[1,2,3],[4,5,6]],[[7],[8]]],"y":[1,2]}"#,
            "ragged",
        ),
        (
            "mixed_3d.json",
            r#"{"dims":{"A":2,"B":2,"C":3},"T":[[[1,2,3],[4,5,6]],[7,8]],"y":[1,2]}"#,
            "mixed nesting depth",
        ),
        (
            "wrong_rank_3d.json",
            r#"{"dims":{"A":2,"B":2,"C":2},"T":[[1,2,3,4],[5,6,7,8]],"y":[1,2]}"#,
            "expected rank 3",
        ),
    ] {
        let p = dir.write(label, json_body);
        let err = run_cli(&s(&[
            "explain",
            cube_path.to_str().expect("utf8"),
            "--data",
            p.to_str().expect("utf8"),
        ]))
        .expect_err(&format!("{label} must fail"));
        assert!(
            err.contains(expected_substr),
            "{label}: expected `{expected_substr}` in error, got: {err}"
        );
    }

    // Cross-variable conflicting inferred dims when `dims` are omitted (`X: 3x2` vs `Z: 2x2` sharing `N`)
    // must fail upfront even in `explain --data`.
    let two_mat_model = r"model two_mats[N, K](X: real[N, K], Z: real[N, K], y: real[N]) {
    beta: real[K] ~ normal(0, 5)
    plate i in N {
        observe y[i] ~ normal(dot(X[i] + Z[i], beta), 1)
    }
}
";
    let two_mat_path = dir.write("two_mats.num", two_mat_model);
    let conflict_path = dir.write(
        "conflict_inferred.json",
        r#"{
  "X": [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
  "Z": [[1.0, 2.0], [3.0, 4.0]],
  "y": [1.0, 2.0, 3.0]
}"#,
    );
    let conflict_err = run_cli(&s(&[
        "explain",
        two_mat_path.to_str().expect("utf8"),
        "--data",
        conflict_path.to_str().expect("utf8"),
    ]))
    .expect_err("conflicting inferred N across X (3x2) and Z (2x2) must fail in explain --data");
    assert!(
        conflict_err.contains("N=3") && conflict_err.contains("[2, 2]"),
        "expected cross-variable shape conflict on N: {conflict_err}"
    );
}

#[test]
fn loo_compare_rejects_duplicate_names_invalid_flag_combos_and_preserves_null_pareto_k() {
    let dir = TempDir::new("loo_edge");
    let sample_loo = |elpd: f64, pareto_k: Value| {
        json!({
            "model_name": "m",
            "n_draws": 10,
            "n_obs": 2,
            "elpd_loo": elpd,
            "se_elpd_loo": 0.5,
            "p_loo": 0.4,
            "elpd_waic": elpd,
            "p_waic": 0.4,
            "max_pareto_k": pareto_k,
            "n_k_good": 1,
            "n_k_ok": 0,
            "n_k_bad": 1,
            "n_k_very_bad": 1,
            "pointwise_elpd": [elpd / 2.0, elpd / 2.0],
            "pointwise_pareto_k": [0.2, pareto_k]
        })
    };

    // 1. Duplicate names in array-form `loos` must fail in both CLI and MCP.
    let dup_loos = json!([
        { "name": "a", "loo": sample_loo(-2.0, json!(0.2)) },
        { "name": "a", "loo": sample_loo(-8.0, json!(0.2)) }
    ]);
    let dup_path = dir.write("dup_loos.json", &dup_loos.to_string());
    let cli_err = run_cli(&s(&[
        "loo-compare",
        "--loos",
        dup_path.to_str().expect("utf8"),
        "--json",
    ]))
    .expect_err("CLI must reject duplicate names in --loos");
    assert!(
        cli_err.contains("duplicate model name `a`"),
        "unexpected dup CLI error: {cli_err}"
    );
    let (mcp_doc, is_err) = call_mcp_tool(20, "num_loo_compare", &json!({ "loos": dup_loos }));
    assert!(is_err, "MCP must reject duplicate names in loos: {mcp_doc}");
    assert!(
        mcp_doc["error"]
            .as_str()
            .expect("error")
            .contains("duplicate model name `a`"),
        "unexpected dup MCP error: {mcp_doc}"
    );

    // 2. Null Pareto-k renders as `inf` in text and serializes back as `null` in JSON (never 1.797e308).
    let null_k_loos = json!({
        "good": sample_loo(-2.0, json!(0.2)),
        "bad_tail": sample_loo(-5.0, Value::Null)
    });
    let null_k_path = dir.write("null_k.json", &null_k_loos.to_string());
    let text = run_cli(&s(&[
        "loo-compare",
        "--loos",
        null_k_path.to_str().expect("utf8"),
    ]))
    .expect("loo-compare with null Pareto-k text");
    assert!(
        text.contains("inf"),
        "expected `inf` in text table:\n{text}"
    );
    assert!(
        !text.contains("179769313486"),
        "must not print f64::MAX:\n{text}"
    );
    let json_str = run_cli(&s(&[
        "loo-compare",
        "--loos",
        null_k_path.to_str().expect("utf8"),
        "--json",
    ]))
    .expect("loo-compare with null Pareto-k JSON");
    let doc: Value = serde_json::from_str(&json_str).expect("valid JSON");
    let bad_row = doc["comparison"]
        .as_array()
        .expect("comparison")
        .iter()
        .find(|r| r["name"] == "bad_tail")
        .expect("bad_tail row");
    assert!(
        bad_row["max_pareto_k"].is_null(),
        "expected JSON null for infinite max_pareto_k, got: {bad_row}"
    );

    // 3. Combining `--loos` with `--names` or `--data` must error explicitly.
    let err_names = run_cli(&s(&[
        "loo-compare",
        "--loos",
        null_k_path.to_str().expect("utf8"),
        "--names",
        "x,y",
    ]))
    .expect_err("--loos with --names must fail");
    assert!(err_names.contains("--names"), "{err_names}");

    let err_data = run_cli(&s(&[
        "loo-compare",
        "--loos",
        null_k_path.to_str().expect("utf8"),
        "--data",
        null_k_path.to_str().expect("utf8"),
    ]))
    .expect_err("--loos with --data must fail");
    assert!(err_data.contains("--data"), "{err_data}");
}

#[test]
#[allow(clippy::too_many_lines)]
fn explain_without_data_reports_symbolic_dims_and_bench_matches_chol_corr_reduced_dim() {
    let dir = TempDir::new("explain_unbound_and_bench");
    let simplex_src = r"model simplex_unbound[K, Obs](X: real[Obs, K], y: real[Obs]) {
    p: simplex[K] ~ dirichlet(ones(K))
    plate i in Obs {
        observe y[i] ~ normal(dot(X[i], p), 1)
    }
}
";
    let chol_src = r"model chol_bench[K, N](y: real[N, K]) {
    l_omega: chol_corr[K] ~ lkj_corr_chol(2)
    plate i in N {
        observe y[i] ~ mv_normal_chol(zeros(K), l_omega)
    }
}
";
    let simplex_path = dir.write("simplex_unbound.num", simplex_src);
    let chol_path = dir.write("chol_bench.num", chol_src);

    // 1. CLI `explain` without `--data` on `simplex[K]` and `chol_corr[K]` reports symbolic dims.
    for (label, path) in [("simplex", &simplex_path), ("chol_corr", &chol_path)] {
        let json_str = run_cli(&s(&["explain", path.to_str().expect("utf8"), "--json"]))
            .expect("explain without data");
        let doc: Value = serde_json::from_str(&json_str).expect("valid JSON");
        assert!(
            doc["orig_dim"].is_null() && doc["reduced_dim"].is_null(),
            "{label}: expected null symbolic dims without --data, got {doc}"
        );
        let explain_text = doc["explain"].as_str().expect("explain text");
        assert!(
            explain_text.contains("symbolic sampling dimensions"),
            "{label}: expected symbolic dims header:\n{explain_text}"
        );
        assert!(
            !explain_text.contains("1 → 0"),
            "{label}: must not fabricate 1 → 0:\n{explain_text}"
        );
    }

    // 2. MCP `num_explain` on Pass 6 bijector-only `simplex[K]` must not claim `"Analytical reduction fired"`
    //    either without `data` OR with concrete `data` (`3 → 2` comes from the simplex bijector, not Pass 3/4).
    let (mcp_exp, is_err) = call_mcp_tool(30, "num_explain", &json!({ "source": simplex_src }));
    assert!(!is_err, "num_explain unbound: {mcp_exp}");
    assert!(mcp_exp["orig_dim"].is_null() && mcp_exp["reduced_dim"].is_null());
    let next = mcp_exp["next"].as_str().expect("next");
    assert!(
        !next.contains("Analytical reduction fired"),
        "unbound simplex must not claim analytical reduction: {next}"
    );

    let (mcp_exp_bound, is_err) = call_mcp_tool(
        31,
        "num_explain",
        &json!({
            "source": simplex_src,
            "data": {
                "dims": { "K": 3, "Obs": 2 },
                "X": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                "y": [0.2, 0.3]
            }
        }),
    );
    assert!(!is_err, "num_explain bound simplex: {mcp_exp_bound}");
    assert_eq!(mcp_exp_bound["orig_dim"], 3);
    assert_eq!(mcp_exp_bound["reduced_dim"], 2);
    let next_bound = mcp_exp_bound["next"].as_str().expect("next");
    assert!(
        !next_bound.contains("Analytical reduction fired"),
        "Pass 6 bijector-only simplex[3] must not claim analytical reduction: {next_bound}"
    );

    // 3. With concrete data (`K = 3`), `explain`, `sample` saved `.numfit` `explain_text`,
    //    and `bench` all agree on `9 → 3` for `chol_corr[3]`.
    let chol_data = dir.write(
        "chol_data.json",
        r#"{
  "dims": { "K": 3, "N": 4 },
  "y": [
    [0.1, -0.2, 0.3],
    [-0.4, 0.2, 0.1],
    [0.3, 0.5, -0.2],
    [-0.1, -0.3, 0.4]
  ]
}"#,
    );
    let exp_json = run_cli(&s(&[
        "explain",
        chol_path.to_str().expect("utf8"),
        "--data",
        chol_data.to_str().expect("utf8"),
        "--json",
    ]))
    .expect("explain chol_corr");
    let exp_doc: Value = serde_json::from_str(&exp_json).expect("explain JSON");
    assert_eq!(
        (
            exp_doc["orig_dim"].as_u64(),
            exp_doc["reduced_dim"].as_u64()
        ),
        (Some(9), Some(3))
    );

    let bench_json = run_cli(&s(&[
        "bench",
        chol_path.to_str().expect("utf8"),
        "--data",
        chol_data.to_str().expect("utf8"),
        "--iters",
        "5",
        "--json",
    ]))
    .expect("bench chol_corr");
    let bench_doc: Value = serde_json::from_str(&bench_json).expect("bench JSON");
    assert_eq!(
        (
            bench_doc["before_dim"].as_u64(),
            bench_doc["after_dim"].as_u64()
        ),
        (Some(9), Some(3)),
        "bench dims mismatch: {bench_doc}"
    );

    let fit_path = dir.path.join("chol.numfit");
    run_cli(&s(&[
        "sample",
        chol_path.to_str().expect("utf8"),
        "--data",
        chol_data.to_str().expect("utf8"),
        "--chains",
        "2",
        "--warmup",
        "30",
        "--draws",
        "30",
        "--seed",
        "3",
        "--save-fit",
        fit_path.to_str().expect("utf8"),
    ]))
    .expect("sample chol_corr");
    let fit_doc: Value = serde_json::from_str(&fs::read_to_string(&fit_path).expect("read numfit"))
        .expect("parse numfit");
    assert_eq!(
        (
            fit_doc["orig_dim"].as_u64(),
            fit_doc["reduced_dim"].as_u64()
        ),
        (Some(9), Some(3))
    );
    assert!(
        fit_doc["explain_text"]
            .as_str()
            .expect("explain_text")
            .contains("9 → 3 sampling dimensions"),
        "saved .numfit explain_text mismatch: {}",
        fit_doc["explain_text"]
    );
}

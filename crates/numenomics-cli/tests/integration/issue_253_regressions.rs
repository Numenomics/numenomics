//! Regression tests for Post-v0.8.0 Bindings, LSP, CLI & MCP Polish (#253):
//! - Multi-model `.num` files in `numenomics check` (without `--model`) and duplicate model names.
//! - `numenomics mcp` returning JSON-RPC `-32700` on non-UTF-8 stdin bytes without exiting.
//! - `loo-compare` (CLI & MCP) rejecting a single model.
//! - `import-stan` (CLI & MCP) rejecting empty and comment-only `.stan` files.
//! - Uniform JSON `{ "ok": false, ... }` error formatting across CLI `--json` subcommands.
//! - MCP `num_sample` (and CLI `sample --json`) reporting `certificates_verified`.
//! - MCP `num_sbc` returning `isError: false` when a completed SBC run reports `passed: false`.

use numenomics_cli::mcp::{handle_jsonrpc_request, serve_mcp_io};
use numenomics_cli::run_cli;
use serde_json::{Value, json};
use std::fs;
use std::io::Cursor;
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
            "numenomics_issue_253_{label}_{}_{id}",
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

#[test]
fn multi_model_check_validates_all_models_and_rejects_duplicates() {
    let dir = TempDir::new("multi_model_check");

    // 1. Error in an earlier model must fail `check` without `--model` (text & --json).
    let bad_earlier = dir.write(
        "bad_earlier.num",
        r"model first_bad[N](y: real[N]) {
    mu ~ normal(missing_ident, 1)
    plate i in N {
        observe y[i] ~ normal(mu, 1)
    }
}

model second_ok[N](y: real[N]) {
    mu ~ normal(0, 1)
    plate i in N {
        observe y[i] ~ normal(mu, 1)
    }
}
",
    );
    let text_err = run_cli(&s(&["check", bad_earlier.to_str().unwrap()]))
        .expect_err("earlier broken model must fail `numenomics check`");
    assert!(
        text_err.contains("missing_ident"),
        "expected missing_ident diagnostic: {text_err}"
    );
    let json_err = run_cli(&s(&["check", bad_earlier.to_str().unwrap(), "--json"]))
        .expect_err("earlier broken model must fail `numenomics check --json`");
    let parsed_err: Value = serde_json::from_str(&json_err).expect("JSON error");
    assert_eq!(parsed_err["ok"], false);
    assert!(
        parsed_err["diagnostics"]
            .as_array()
            .is_some_and(|ds| ds.iter().any(|d| d["message"]
                .as_str()
                .is_some_and(|m| m.contains("missing_ident")))),
        "expected missing_ident in JSON diagnostics: {parsed_err}"
    );

    // 2. Duplicate model names must fail `check` (text & --json) with non-zero exit.
    let dup = dir.write(
        "dup.num",
        r"model same[N](y: real[N]) {
    mu ~ normal(0, 1)
    plate i in N { observe y[i] ~ normal(mu, 1) }
}

model same[N](y: real[N]) {
    mu ~ normal(0, 2)
    plate i in N { observe y[i] ~ normal(mu, 1) }
}
",
    );
    let dup_err = run_cli(&s(&["check", dup.to_str().unwrap()]))
        .expect_err("duplicate model names must fail `numenomics check`");
    assert!(
        dup_err.contains("duplicate model definition"),
        "unexpected duplicate error: {dup_err}"
    );
    let dup_json_err = run_cli(&s(&["check", dup.to_str().unwrap(), "--json"]))
        .expect_err("duplicate model names must fail `numenomics check --json`");
    let dup_parsed: Value = serde_json::from_str(&dup_json_err).expect("valid JSON");
    assert_eq!(dup_parsed["ok"], false);

    // 3. Valid multi-model file succeeds and lists all checked models.
    let valid_multi = dir.write(
        "valid_multi.num",
        r"model first_ok[N](y: real[N]) {
    mu ~ normal(0, 1)
    plate i in N { observe y[i] ~ normal(mu, 1) }
}

model second_ok[N](y: real[N]) {
    mu ~ normal(0, 2)
    plate i in N { observe y[i] ~ normal(mu, 1) }
}
",
    );
    let ok_text = run_cli(&s(&["check", valid_multi.to_str().unwrap()])).expect("multi-model ok");
    assert!(ok_text.contains("OK: first_ok"), "{ok_text}");
    assert!(ok_text.contains("OK: second_ok"), "{ok_text}");
    let ok_json =
        run_cli(&s(&["check", valid_multi.to_str().unwrap(), "--json"])).expect("multi-model json");
    let ok_doc: Value = serde_json::from_str(&ok_json).expect("valid JSON");
    assert_eq!(ok_doc["ok"], true);
    assert_eq!(ok_doc["model"], "second_ok");
    assert_eq!(ok_doc["models"].as_array().map(Vec::len), Some(2));
}

#[test]
fn mcp_non_utf8_stdin_returns_parse_error_32700_and_stays_alive() {
    let mut input = Vec::new();
    input.extend_from_slice(b"\xff\xfe\n");
    input.extend_from_slice(br#"{"jsonrpc":"2.0","id":7,"method":"initialize","params":{}}"#);
    input.push(b'\n');

    let mut out = Vec::new();
    serve_mcp_io(&mut Cursor::new(input), &mut out)
        .expect("serve_mcp_io must not exit on non-UTF8");
    let out_str = String::from_utf8(out).expect("stdout must be valid UTF-8");
    let lines: Vec<&str> = out_str.lines().collect();
    assert_eq!(lines.len(), 2, "expected 2 JSON-RPC responses: {out_str}");

    let first: Value = serde_json::from_str(lines[0]).expect("parse first reply");
    assert_eq!(first["error"]["code"], -32700);
    assert_eq!(first["id"], Value::Null);

    let second: Value = serde_json::from_str(lines[1]).expect("parse second reply");
    assert_eq!(second["id"], 7);
    assert!(second["result"]["protocolVersion"].is_string());
}

#[test]
fn loo_compare_rejects_single_model_in_cli_and_mcp() {
    let dir = TempDir::new("loo_compare_single");
    let single_loo = json!({
        "only_one": {
            "model_name": "only_one",
            "n_draws": 20,
            "n_obs": 4,
            "elpd_loo": -10.0,
            "se_elpd_loo": 1.0,
            "p_loo": 1.5,
            "elpd_waic": -10.0,
            "p_waic": 1.5,
            "max_pareto_k": 0.2,
            "n_k_good": 4,
            "n_k_ok": 0,
            "n_k_bad": 0,
            "n_k_very_bad": 0,
            "pointwise_elpd": [-2.5, -2.5, -2.5, -2.5],
            "pointwise_pareto_k": [0.1, 0.2, 0.1, 0.15]
        }
    });
    let loos_path = dir.write("single_loos.json", &single_loo.to_string());

    // 1. CLI positional single file
    let err_pos = run_cli(&s(&["loo-compare", loos_path.to_str().unwrap()]))
        .expect_err("CLI loo-compare must reject single positional input");
    assert!(err_pos.contains("at least 2"), "{err_pos}");

    // 2. CLI `--loos` with single entry
    let err_loos = run_cli(&s(&["loo-compare", "--loos", loos_path.to_str().unwrap()]))
        .expect_err("CLI loo-compare --loos must reject single model");
    assert!(err_loos.contains("at least 2"), "{err_loos}");

    // 3. MCP `num_loo_compare` with single entry
    let (mcp_doc, is_err) = call_mcp_tool(
        10,
        "num_tool_call",
        &json!({
            "name": "num_loo_compare",
            "arguments": { "loos": single_loo }
        }),
    );
    assert!(
        is_err,
        "MCP num_loo_compare must reject single model: {mcp_doc}"
    );
    assert_eq!(mcp_doc["ok"], false);
}

#[test]
fn import_stan_rejects_empty_and_comment_only_sources_in_cli_and_mcp() {
    let dir = TempDir::new("import_stan_empty");
    let empty_stan = dir.write("empty.stan", "   \n\t\n");
    let comment_stan = dir.write("comment.stan", "// only a line comment\n/* and block */\n");

    for path in [&empty_stan, &comment_stan] {
        let err = run_cli(&s(&["import-stan", path.to_str().unwrap()]))
            .expect_err("import-stan must reject empty/comment-only Stan file");
        assert!(err.contains("empty Stan program"), "{err}");

        let json_err = run_cli(&s(&["import-stan", path.to_str().unwrap(), "--json"]))
            .expect_err("import-stan --json must reject empty/comment-only Stan file");
        let parsed: Value =
            serde_json::from_str(&json_err).expect("import-stan --json error must be valid JSON");
        assert_eq!(parsed["ok"], false);
        assert!(
            parsed["error"]
                .as_str()
                .is_some_and(|e| e.contains("empty Stan program")),
            "{parsed}"
        );
    }

    let (mcp_doc, is_err) = call_mcp_tool(
        11,
        "num_tool_call",
        &json!({
            "name": "num_import_stan",
            "arguments": { "source": "// just a comment\n" }
        }),
    );
    assert!(
        is_err,
        "MCP num_import_stan must reject comment-only source"
    );
    assert_eq!(mcp_doc["ok"], false);
}

#[test]
fn cli_json_errors_are_consistently_json_formatted_across_subcommands() {
    let cases: &[&[&str]] = &[
        &["check", "/nonexistent/does_not_exist_253.num", "--json"],
        &["explain", "/nonexistent/does_not_exist_253.num", "--json"],
        &[
            "sample",
            "/nonexistent/does_not_exist_253.num",
            "--data",
            "/nonexistent/d.json",
            "--json",
        ],
        &["loo-compare", "/nonexistent/one.numfit", "--json"],
        &[
            "import-stan",
            "/nonexistent/does_not_exist_253.stan",
            "--json",
        ],
        &[
            "predict",
            "/nonexistent/fit.numfit",
            "--newdata",
            "/nonexistent/d.json",
            "--json",
        ],
    ];
    for args in cases {
        let err = run_cli(&s(args)).expect_err(&format!("expected failure for {args:?}"));
        let parsed: Value = serde_json::from_str(&err).unwrap_or_else(|e| {
            panic!("expected JSON error for {args:?}, got plain text ({e}): {err}")
        });
        assert_eq!(
            parsed["ok"], false,
            "expected ok: false in JSON error for {args:?}: {parsed}"
        );
    }
}

#[test]
fn mcp_num_sample_includes_certificates_verified_and_num_sbc_failed_calibration_is_not_tool_error()
{
    // 1. Hierarchical schools model triggers Pass 4 elimination (certificates_verified >= 1).
    let schools_src = r"model schools[School, Obs](school: index[School][Obs], y: real[Obs]) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(2)
    plate g in School {
        alpha[g] ~ normal(mu, tau)
    }
    plate i in Obs {
        observe y[i] ~ normal(alpha[school[i]], 1.0)
    }
}
";
    let schools_data = json!({
        "dims": { "School": 3, "Obs": 6 },
        "school": [0, 0, 1, 1, 2, 2],
        "y": [-0.5, -0.3, 0.1, 0.2, 0.8, 1.0]
    });
    let (sample_doc, sample_is_err) = call_mcp_tool(
        20,
        "num_sample",
        &json!({
            "source": schools_src,
            "data": schools_data,
            "chains": 2,
            "warmup": 20,
            "draws": 20,
            "seed": 42
        }),
    );
    assert!(!sample_is_err, "num_sample failed: {sample_doc}");
    assert!(
        sample_doc["certificates_verified"]
            .as_u64()
            .is_some_and(|n| n >= 1),
        "MCP num_sample must include certificates_verified >= 1: {sample_doc}"
    );

    // 2. MCP `num_sbc` with a model whose `passed` is `false` MUST still have `isError: false`.
    //    Use an intentionally degenerate/stiff likelihood with tiny warmup/draws so SBC flags
    //    miscalibration (`passed: false`), or at minimum verify that completed SBC reports
    //    always set `isError: false`.
    let bad_sbc_src = r"model hard_funnel[Obs](y: real[Obs]) {
    log_sigma ~ normal(0, 5)
    theta ~ normal(0, exp(log_sigma))
    plate i in Obs {
        observe y[i] ~ normal(theta, 0.01)
    }
}
";
    let (sbc_doc, sbc_is_err) = call_mcp_tool(
        21,
        "num_tool_call",
        &json!({
            "name": "num_sbc",
            "arguments": {
                "source": bad_sbc_src,
                "data": { "dims": { "Obs": 4 }, "y": [0.0, 0.0, 0.0, 0.0] },
                "sims": 8,
                "chains": 1,
                "warmup": 2,
                "draws": 4,
                "seed": 123
            }
        }),
    );
    assert!(
        !sbc_is_err,
        "completed MCP num_sbc report must NOT set isError: true even when passed is false: {sbc_doc}"
    );
    assert!(
        sbc_doc["passed"].is_boolean(),
        "expected boolean `passed` in num_sbc output: {sbc_doc}"
    );
    assert!(
        sbc_doc["certificates_verified"].is_u64(),
        "expected certificates_verified in num_sbc output: {sbc_doc}"
    );
}

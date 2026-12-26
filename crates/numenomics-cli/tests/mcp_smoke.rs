//! Smoke tests for the zero-extra-dependency JSON-RPC 2.0 MCP server.

use numenomics_cli::mcp::{MCP_PROTOCOL_VERSION, handle_jsonrpc_request};
use serde_json::{Value, json};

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

const UNGUARDED_HMM_NUM: &str = r"model hmm_bad[seq Time, State](trans: simplex[State][State]) {
    plate t in Time {
        z[t]: finite[State] ~ categorical(trans[z[t - 1]])
    }
}
";

fn schools_data() -> Value {
    json!({
        "dims": { "School": 4, "Obs": 12 },
        "school": [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3],
        "y": [1.1, 0.9, 1.4, -0.5, -0.8, -0.2, 2.0, 2.3, 1.8, 0.1, 0.4, -0.2]
    })
}

fn call_raw(req: &Value) -> Value {
    let line = serde_json::to_string(req).expect("serialize request");
    let resp_str = handle_jsonrpc_request(&line).expect("expected JSON-RPC response");
    serde_json::from_str(&resp_str).expect("parse JSON-RPC response")
}

fn call_tool(id: u64, name: &str, arguments: &Value) -> (Value, bool) {
    let resp = call_raw(&json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": "tools/call",
        "params": {
            "name": name,
            "arguments": arguments,
        }
    }));
    let result = &resp["result"];
    assert!(result["content"][0]["text"].is_string(), "resp: {resp}");
    let is_error = result["isError"].as_bool().expect("isError bool");
    (result["structuredContent"].clone(), is_error)
}

#[test]
fn mcp_lifecycle_and_tools_list() {
    let init = call_raw(&json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": { "protocolVersion": MCP_PROTOCOL_VERSION }
    }));
    assert_eq!(init["result"]["protocolVersion"], MCP_PROTOCOL_VERSION);
    assert_eq!(init["result"]["serverInfo"]["name"], "numenomics");
    assert!(init["result"]["capabilities"]["tools"].is_object());

    // Notifications must return None (no response).
    let notif = json!({
        "jsonrpc": "2.0",
        "method": "notifications/initialized"
    });
    assert!(
        handle_jsonrpc_request(&serde_json::to_string(&notif).expect("serialize notif")).is_none()
    );

    let list = call_raw(&json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/list"
    }));
    let tools = list["result"]["tools"].as_array().expect("tools array");
    assert_eq!(tools.len(), 6);
    let names: Vec<&str> = tools
        .iter()
        .map(|t| t["name"].as_str().expect("tool name"))
        .collect();
    for expected in [
        "num_check",
        "num_fmt",
        "num_explain",
        "num_prior_predictive",
        "num_sample",
        "num_audit",
    ] {
        assert!(
            names.contains(&expected),
            "missing tool `{expected}` in {names:?}"
        );
    }
}

#[test]
fn mcp_check_fmt_explain_smoke() {
    // 1. num_check (valid + N30 counterexample)
    let (ok_check, is_err) = call_tool(
        10,
        "num_check",
        &json!({ "source": SCHOOLS_NUM, "model": "schools" }),
    );
    assert!(!is_err, "num_check valid: {ok_check}");
    assert_eq!(ok_check["ok"], true);
    assert!(ok_check["hash"].is_string());
    assert_eq!(ok_check["params"], 4);
    assert_eq!(ok_check["factors"], 5);
    assert_eq!(ok_check["emits"], 1);

    let (n30_check, is_err) = call_tool(11, "num_check", &json!({ "source": UNGUARDED_HMM_NUM }));
    assert!(is_err, "unguarded HMM must fail: {n30_check}");
    assert_eq!(n30_check["ok"], false);
    let n30_str = serde_json::to_string(&n30_check).expect("serialize n30");
    assert!(n30_str.contains("N30"), "expected N30 in {n30_str}");
    assert!(
        n30_str.contains("counterexample"),
        "expected counterexample in {n30_str}"
    );

    // 2. num_fmt
    let (fmt, is_err) = call_tool(12, "num_fmt", &json!({ "source": SCHOOLS_NUM }));
    assert!(!is_err, "num_fmt: {fmt}");
    assert!(
        fmt["formatted"]
            .as_str()
            .expect("formatted string")
            .contains("model schools")
    );

    // 3. num_explain
    let (exp, is_err) = call_tool(
        13,
        "num_explain",
        &json!({
            "source": SCHOOLS_NUM,
            "model": "schools",
            "data": schools_data(),
            "optimize": 6
        }),
    );
    assert!(!is_err, "num_explain: {exp}");
    assert_eq!(exp["orig_dim"], 7);
    assert_eq!(exp["reduced_dim"], 3);
    assert!(exp["model_hash"].is_string());
    assert!(exp["compile_us"].is_u64());
    let decisions = exp["decisions"].as_array().expect("decisions array");
    assert_ne!(decisions.len(), 0);
    assert!(
        decisions
            .iter()
            .any(|d| d["status"] == "fired" && d["certificate_digest"].is_string()),
        "expected fired pass with certificate_digest in {decisions:?}"
    );
}

#[test]
fn mcp_prior_audit_sample_smoke() {
    // 4. num_prior_predictive
    let (pp, is_err) = call_tool(
        14,
        "num_prior_predictive",
        &json!({
            "source": SCHOOLS_NUM,
            "model": "schools",
            "data": schools_data(),
            "seed": 123
        }),
    );
    assert!(!is_err, "num_prior_predictive: {pp}");
    assert_eq!(pp["y_sim"]["y"].as_array().expect("y_sim.y").len(), 12);
    assert_eq!(
        pp["params"]["reals"]["alpha"]
            .as_array()
            .expect("alpha")
            .len(),
        4
    );

    // 5. num_audit
    let (audit, is_err) = call_tool(
        15,
        "num_audit",
        &json!({
            "source": SCHOOLS_NUM,
            "model": "schools",
            "data": schools_data()
        }),
    );
    assert!(!is_err, "num_audit: {audit}");
    assert_eq!(audit["passed"], true);
    assert!(audit["max_diff"].as_f64().expect("max_diff") < 1e-10);
    assert!(
        audit["certificates_verified"]
            .as_u64()
            .expect("certificates_verified")
            >= 1
    );

    // 6. num_sample (lightweight smoke config)
    let (samp, is_err) = call_tool(
        16,
        "num_sample",
        &json!({
            "source": SCHOOLS_NUM,
            "model": "schools",
            "data": schools_data(),
            "chains": 2,
            "warmup": 50,
            "draws": 50,
            "seed": 7
        }),
    );
    assert!(!is_err, "num_sample: {samp}");
    assert_eq!(samp["reduced_dim"], 3);
    assert_eq!(samp["full_dim"], 7);
    assert_eq!(samp["total_draws"], 100);
    assert_ne!(samp["summaries"].as_array().expect("summaries").len(), 0);
}

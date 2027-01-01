//! Smoke tests for the zero-extra-dependency JSON-RPC 2.0 MCP server.

use numenomics_cli::mcp::{MCP_PROTOCOL_VERSION, McpServer, handle_jsonrpc_request};
use serde_json::{Value, json};
use std::fs;
use std::time::{Duration, Instant};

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

const SCHOOLS_STAN: &str = r"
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
fn mcp_lifecycle_and_eager_tools_list() {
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
        "num_explain",
        "num_sample",
        "num_job_status",
        "num_tool_search",
        "num_tool_call",
    ] {
        assert!(
            names.contains(&expected),
            "missing eager tool `{expected}` in {names:?}"
        );
    }
    for tool in tools {
        assert!(
            tool["inputSchema"]["properties"]["toolSummary"].is_object(),
            "tool missing toolSummary: {tool}"
        );
    }
}

#[test]
fn mcp_tool_search_and_deferred_dispatch() {
    let (search, is_err) = call_tool(20, "num_tool_search", &json!({ "query": "" }));
    assert!(!is_err, "num_tool_search: {search}");
    assert_eq!(search["totalLazy"], 12);
    let matches = search["matches"].as_array().expect("matches array");
    let found: Vec<&str> = matches
        .iter()
        .map(|m| m["name"].as_str().expect("name"))
        .collect();
    for expected in [
        "num_doc",
        "num_fmt",
        "num_prior_predictive",
        "num_predict",
        "num_loo",
        "num_loo_compare",
        "num_priorsense",
        "num_sbc",
        "num_audit",
        "num_import_stan",
        "num_job_cancel",
        "num_capabilities",
    ] {
        assert!(
            found.contains(&expected),
            "missing deferred tool `{expected}` in {found:?}"
        );
    }

    // Dispatch num_doc via num_tool_call.
    let (doc_resp, is_err) = call_tool(
        200,
        "num_tool_call",
        &json!({
            "name": "num_doc",
            "arguments": {
                "topic": "passes",
                "toolSummary": "Read compiler pass reference"
            }
        }),
    );
    assert!(!is_err, "num_doc: {doc_resp}");
    assert_eq!(doc_resp["ok"], true, "num_doc: {doc_resp}");
    assert!(
        doc_resp["content"]
            .as_str()
            .expect("doc content")
            .contains("LogQuad"),
        "expected LogQuad in num_doc passes: {doc_resp}"
    );
    assert!(doc_resp["next"].is_string(), "num_doc missing next hint");

    // Search narrowed to loo and priorsense.
    let (loo_search, is_err) = call_tool(202, "num_tool_search", &json!({ "query": "loo" }));
    assert!(!is_err, "loo search: {loo_search}");
    assert_eq!(
        loo_search["matches"][0]["name"], "num_loo",
        "expected num_loo: {loo_search}"
    );

    let (ps_search, is_err) = call_tool(203, "num_tool_search", &json!({ "query": "priorsense" }));
    assert!(!is_err, "priorsense search: {ps_search}");
    assert_eq!(
        ps_search["matches"][0]["name"], "num_priorsense",
        "expected num_priorsense: {ps_search}"
    );

    // Search narrowed to sbc.
    let (sbc_search, is_err) = call_tool(201, "num_tool_search", &json!({ "query": "sbc" }));
    assert!(!is_err, "sbc search: {sbc_search}");
    assert_eq!(
        sbc_search["matches"][0]["name"], "num_sbc",
        "expected num_sbc: {sbc_search}"
    );

    // Search narrowed by purpose.
    let (stan_search, is_err) = call_tool(21, "num_tool_search", &json!({ "query": "stan" }));
    assert!(!is_err, "stan search: {stan_search}");
    assert_eq!(
        stan_search["matches"][0]["name"], "num_import_stan",
        "expected num_import_stan: {stan_search}"
    );

    // Dispatch num_capabilities via num_tool_call.
    let (caps, is_err) = call_tool(
        22,
        "num_tool_call",
        &json!({
            "name": "num_capabilities",
            "arguments": { "toolSummary": "Inspect server capabilities" }
        }),
    );
    assert!(!is_err, "num_capabilities: {caps}");
    assert_eq!(caps["protocolVersion"], MCP_PROTOCOL_VERSION);
    assert_eq!(
        caps["compiler"]["passes"].as_array().expect("passes").len(),
        16
    );
    assert_eq!(caps["distributions"].as_array().expect("dists").len(), 62);
    assert_eq!(caps["importers"], json!(["stan", "brms"]));
    assert!(caps["next"].is_string());
}

#[test]
fn mcp_import_stan_deferred_dispatch() {
    // Dispatch num_import_stan via num_tool_call and verify byte-identical hash vs SCHOOLS_NUM.
    let (native_check, is_err) = call_tool(
        23,
        "num_check",
        &json!({ "source": SCHOOLS_NUM, "model": "schools" }),
    );
    assert!(!is_err, "native check: {native_check}");
    let native_hash = native_check["hash"].as_str().expect("native hash");

    let (imported, is_err) = call_tool(
        24,
        "num_tool_call",
        &json!({
            "name": "num_import_stan",
            "arguments": {
                "source": SCHOOLS_STAN,
                "model": "schools",
                "module": "demo.schools",
                "toolSummary": "Import Stan schools model"
            }
        }),
    );
    assert!(!is_err, "num_import_stan: {imported}");
    assert_eq!(imported["hash"].as_str().expect("stan hash"), native_hash);
    assert_eq!(imported["evidence"]["Assumed"]["by"], "stan-import");
    assert!(imported["next"].is_string());
}

#[test]
#[allow(clippy::too_many_lines)]
fn mcp_async_sample_idempotency_and_fit_path() {
    let fit_path =
        std::env::temp_dir().join(format!("numenomics-mcp-fit-{}.json", std::process::id()));
    let _ = fs::remove_file(&fit_path);
    let req_args = json!({
        "source": SCHOOLS_NUM,
        "model": "schools",
        "data": schools_data(),
        "chains": 2,
        "warmup": 40,
        "draws": 40,
        "seed": 11,
        "mode": "async",
        "clientRequestId": "smoke-schools-async-1",
        "fitPath": fit_path.display().to_string(),
        "toolSummary": "Async sample schools"
    });

    let (first, is_err) = call_tool(30, "num_sample", &req_args);
    assert!(!is_err, "first async num_sample: {first}");
    let job_id = first["jobId"].as_str().expect("jobId").to_owned();
    assert_eq!(first["deduplicated"], false);
    assert!(first["next"].is_string());

    // Repeating with same clientRequestId must return the existing jobId.
    let (dup, is_err) = call_tool(31, "num_sample", &req_args);
    assert!(!is_err, "dup async num_sample: {dup}");
    assert_eq!(dup["jobId"], job_id);
    assert_eq!(dup["deduplicated"], true);

    // Wait for completion via num_job_status.
    let deadline = Instant::now() + Duration::from_secs(15);
    let final_status = loop {
        let (status, is_err) = call_tool(32, "num_job_status", &json!({ "jobId": job_id }));
        assert!(!is_err, "num_job_status: {status}");
        if status["state"] != "running" {
            break status;
        }
        assert!(Instant::now() < deadline, "async job timed out: {status}");
        std::thread::sleep(Duration::from_millis(10));
    };

    assert_eq!(final_status["state"], "completed");
    assert_eq!(final_status["reduced_dim"], 3);
    assert_eq!(final_status["full_dim"], 7);
    assert_eq!(final_status["total_draws"], 80);
    assert_ne!(
        final_status["summaries"]
            .as_array()
            .expect("summaries")
            .len(),
        0
    );
    assert!(final_status["next"].is_string());
    assert!(fit_path.exists(), "expected fit artifact at {fit_path:?}");
    let fit_raw = fs::read_to_string(&fit_path).expect("read fit artifact");
    let fit_doc: Value = serde_json::from_str(&fit_raw).expect("parse fit artifact");
    assert_eq!(fit_doc["schema_version"], "numfit/v1");
    assert_eq!(fit_doc["draws"].as_array().expect("draws").len(), 80);

    // Invoke num_loo and num_priorsense via num_tool_call on the saved fitPath.
    let (loo, is_err) = call_tool(
        33,
        "num_tool_call",
        &json!({
            "name": "num_loo",
            "arguments": {
                "fitPath": fit_path.display().to_string(),
                "data": schools_data(),
                "toolSummary": "Compute PSIS-LOO for schools"
            }
        }),
    );
    assert!(!is_err, "num_loo: {loo}");
    assert_eq!(loo["model"], "schools");
    assert_eq!(loo["n_obs"], 12);
    assert!(loo["elpd_loo"].as_f64().expect("elpd_loo").is_finite());
    assert!(
        loo["se_elpd_loo"]
            .as_f64()
            .expect("se_elpd_loo")
            .is_finite()
    );
    assert!(loo["p_loo"].as_f64().expect("p_loo").is_finite());
    assert!(loo["elpd_waic"].as_f64().expect("elpd_waic").is_finite());
    assert!(
        loo["max_pareto_k"]
            .as_f64()
            .expect("max_pareto_k")
            .is_finite()
    );
    assert!(loo["n_k_bad"].is_u64());
    assert_eq!(
        loo["pointwise_elpd"]
            .as_array()
            .expect("pointwise_elpd")
            .len(),
        12
    );
    assert_eq!(
        loo["pointwise_pareto_k"]
            .as_array()
            .expect("pointwise_pareto_k")
            .len(),
        12
    );
    assert!(loo["next"].is_string(), "num_loo missing next hint: {loo}");

    let (ps, is_err) = call_tool(
        34,
        "num_tool_call",
        &json!({
            "name": "num_priorsense",
            "arguments": {
                "fitPath": fit_path.display().to_string(),
                "data": schools_data(),
                "alpha": 1.05,
                "toolSummary": "Run priorsense on schools"
            }
        }),
    );
    assert!(!is_err, "num_priorsense: {ps}");
    assert_eq!(ps["model"], "schools");
    assert!(
        ps["prior_pareto_k_hi"]
            .as_f64()
            .expect("prior_pareto_k_hi")
            .is_finite()
    );
    let ps_params = ps["params"].as_array().expect("params array");
    assert!(
        ps_params
            .iter()
            .any(|p| p["name"] == "mu" && p["diagnosis"].is_string()),
        "expected mu in priorsense params: {ps}"
    );
    assert!(
        ps["next"].is_string(),
        "num_priorsense missing next hint: {ps}"
    );

    let _ = fs::remove_file(&fit_path);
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
    assert!(ok_check["next"].is_string());

    let (n30_check, is_err) = call_tool(11, "num_check", &json!({ "source": UNGUARDED_HMM_NUM }));
    assert!(is_err, "unguarded HMM must fail: {n30_check}");
    assert_eq!(n30_check["ok"], false);
    let n30_str = serde_json::to_string(&n30_check).expect("serialize n30");
    assert!(n30_str.contains("N30"), "expected N30 in {n30_str}");
    assert!(
        n30_str.contains("counterexample"),
        "expected counterexample in {n30_str}"
    );
    assert!(
        n30_check["next"]
            .as_str()
            .expect("next hint")
            .contains("select"),
        "expected select guard hint in {n30_check}"
    );

    // 2. num_fmt (direct tools/call backwards compatibility)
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
    let mermaid = exp["mermaid"].as_str().expect("mermaid string");
    assert!(mermaid.starts_with("flowchart LR\n"), "mermaid:\n{mermaid}");
    assert!(
        mermaid.contains("Pass 4: LogQuad 1D alpha"),
        "mermaid:\n{mermaid}"
    );
    assert!(exp["hmm_marginals"].is_array(), "num_explain: {exp}");
    assert!(exp["mv_eliminations"].is_array(), "num_explain: {exp}");
}

#[test]
fn mcp_prior_audit_sample_smoke() {
    // 4. num_prior_predictive (direct tools/call backwards compatibility)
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

    // 5. num_audit (direct tools/call backwards compatibility)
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
    assert_audit_receipt(&audit);

    // 6. num_sample (default wait mode, lightweight smoke config)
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
    assert_eq!(samp["state"], "completed");
    assert_eq!(samp["reduced_dim"], 3);
    assert_eq!(samp["full_dim"], 7);
    assert_eq!(samp["total_draws"], 100);
    assert_ne!(samp["summaries"].as_array().expect("summaries").len(), 0);

    // 7. num_sbc (deferred tool invoked via num_tool_call, lightweight smoke config)
    let (sbc, _is_err) = call_tool(
        17,
        "num_tool_call",
        &json!({
            "name": "num_sbc",
            "arguments": {
                "source": SCHOOLS_NUM,
                "model": "schools",
                "data": schools_data(),
                "sims": 4,
                "chains": 2,
                "warmup": 30,
                "draws": 30,
                "seed": 42,
                "toolSummary": "Run lightweight SBC smoke"
            }
        }),
    );
    assert_eq!(sbc["model"], "schools", "num_sbc: {sbc}");
    assert_eq!(sbc["orig_dim"], 7, "num_sbc: {sbc}");
    assert_eq!(sbc["reduced_dim"], 3, "num_sbc: {sbc}");
    assert_eq!(sbc["n_sims"], 4, "num_sbc: {sbc}");
    assert_eq!(sbc["n_failed_sims"], 0, "num_sbc: {sbc}");
    assert!(
        sbc["certificates_verified"].as_u64().expect("certs") >= 1,
        "num_sbc: {sbc}"
    );
    let sbc_qs = sbc["quantities"].as_array().expect("quantities");
    assert!(
        sbc_qs.iter().any(|q| q["name"] == "joint_log_lik"),
        "expected joint_log_lik in {sbc_qs:?}"
    );
    assert!(sbc["next"].is_string(), "num_sbc missing next hint: {sbc}");
}

fn assert_audit_receipt(audit: &Value) {
    let receipt = &audit["receipt"];
    assert_eq!(
        receipt["schema_version"], "numenomics-receipt/v1",
        "audit: {audit}"
    );
    assert_eq!(receipt["all_certificates_verified"], true, "audit: {audit}");
    assert!(
        !receipt["proven"].as_array().expect("proven").is_empty(),
        "expected proven receipt entries: {audit}"
    );
    assert!(receipt["assumed"].is_array(), "audit: {audit}");
    assert_eq!(
        receipt["receipt_digest"]
            .as_str()
            .expect("receipt_digest")
            .len(),
        64,
        "audit: {audit}"
    );
}

#[test]
fn one_server_compiles_an_unchanged_model_once() {
    let mut server = McpServer::new();
    let mut call = |name: &str, arguments: Value| {
        let line = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": { "name": name, "arguments": arguments },
        })
        .to_string();
        let resp: Value =
            serde_json::from_str(&server.handle_request(&line).expect("response")).expect("JSON");
        assert_eq!(resp["result"]["isError"], false, "{resp}");
        let plans = server.plan_cache();
        let counts = (plans.hits(), plans.misses());
        (resp["result"]["structuredContent"].clone(), counts)
    };

    // Data-free `num_explain` hits the shared data-independent `PlanCache`.
    let explain = json!({ "source": SCHOOLS_NUM });
    let (mut first, counts) = call("num_explain", explain.clone());
    assert_eq!(first["plan_cached"], false);
    assert_eq!(counts, (0, 1));

    // Directly and through `num_tool_call`.
    let (mut second, counts) = call("num_explain", explain.clone());
    assert_eq!(second["plan_cached"], true);
    assert_eq!(counts, (1, 1));
    for doc in [&mut first, &mut second] {
        doc["plan_cached"].take();
        doc["compile_us"].take();
    }
    assert_eq!(first, second);
    let (_, counts) = call(
        "num_tool_call",
        json!({ "name": "num_explain", "arguments": explain }),
    );
    assert_eq!(counts, (2, 1));

    // Data-bound `num_explain` and `num_audit` use data-informed compilation and bypass
    // `PlanCache` so dataset-specific passes never leak across datasets.
    let (with_data, counts) = call(
        "num_explain",
        json!({ "source": SCHOOLS_NUM, "data": schools_data() }),
    );
    assert_eq!(with_data["plan_cached"], false);
    assert_eq!(with_data["orig_dim"], 7);
    assert_eq!(counts, (2, 1));

    let (audit, counts) = call(
        "num_audit",
        json!({ "source": SCHOOLS_NUM, "data": schools_data() }),
    );
    assert_eq!(audit["passed"], true);
    assert_eq!(counts, (2, 1));

    let (other, counts) = call(
        "num_explain",
        json!({ "source": SCHOOLS_NUM, "optimize": 3 }),
    );
    assert_eq!(other["optimize"], 3);
    assert_eq!(counts, (2, 2));
}

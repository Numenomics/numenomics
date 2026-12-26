//! Zero-extra-dependency JSON-RPC 2.0 stdio MCP server for Numenomics.
//!
//! Exposes six agent-oriented tools (`num_check`, `num_fmt`, `num_explain`,
//! `num_prior_predictive`, `num_sample`, `num_audit`) accepting inline `.num`
//! sources and inline JSON data objects — no temporary files required.

use crate::{
    audit_model_json, bound_to_ref_data, check_source_json, explain_model_json,
    load_json_value_data, sample_model_json,
};
use numenomics_lower::SampleConfig;
use numenomics_lower::effects::PriorPredictive;
use numenomics_model::Model;
use numenomics_syntax::{ModuleRegistry, compile_source, format_source};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::io::{self, BufRead, Write};

/// MCP protocol version advertised during `initialize`.
pub const MCP_PROTOCOL_VERSION: &str = "2024-11-05";

/// Runs the line-delimited JSON-RPC 2.0 MCP server over stdin/stdout.
///
/// # Errors
/// Returns an error string on stdin read or stdout write/flush failures.
pub fn serve_mcp_stdio() -> Result<(), String> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());

    for line_res in stdin.lock().lines() {
        let line = line_res.map_err(|e| format!("failed reading stdin: {e}"))?;
        if line.trim().is_empty() {
            continue;
        }
        if let Some(resp) = handle_jsonrpc_request(&line) {
            writeln!(out, "{resp}").map_err(|e| format!("failed writing stdout: {e}"))?;
            out.flush()
                .map_err(|e| format!("failed flushing stdout: {e}"))?;
        }
    }
    Ok(())
}

/// Handles a single JSON-RPC 2.0 request line, returning `None` for notifications.
#[must_use]
pub fn handle_jsonrpc_request(line: &str) -> Option<String> {
    let req: Value = match serde_json::from_str(line) {
        Ok(v) => v,
        Err(e) => {
            let resp = jsonrpc_error(Value::Null, -32700, &format!("parse error: {e}"));
            return serialize_response(&resp);
        }
    };

    let Some(obj) = req.as_object() else {
        let resp = jsonrpc_error(Value::Null, -32600, "invalid request: expected JSON object");
        return serialize_response(&resp);
    };

    let id = obj.get("id").cloned();
    let Some(method) = obj.get("method").and_then(Value::as_str) else {
        let resp = jsonrpc_error(
            id.unwrap_or(Value::Null),
            -32600,
            "invalid request: missing string `method`",
        );
        return serialize_response(&resp);
    };

    // Notifications carry no `id` and never receive a JSON-RPC response.
    let req_id = id?;
    if method == "notifications/initialized" {
        return None;
    }
    let params = obj.get("params").unwrap_or(&Value::Null);

    let resp = match method {
        "initialize" => jsonrpc_result(req_id, initialize_result()),
        "tools/list" => jsonrpc_result(req_id, tools_list_result()),
        "tools/call" => handle_tools_call(req_id, params),
        other => jsonrpc_error(req_id, -32601, &format!("method not found: `{other}`")),
    };
    serialize_response(&resp)
}

fn serialize_response(val: &Value) -> Option<String> {
    serde_json::to_string(val).ok()
}

fn jsonrpc_result(id: Value, result: Value) -> Value {
    let mut map = serde_json::Map::with_capacity(3);
    map.insert("jsonrpc".into(), Value::String("2.0".into()));
    map.insert("id".into(), id);
    map.insert("result".into(), result);
    Value::Object(map)
}

fn jsonrpc_error(id: Value, code: i64, message: &str) -> Value {
    let mut map = serde_json::Map::with_capacity(3);
    map.insert("jsonrpc".into(), Value::String("2.0".into()));
    map.insert("id".into(), id);
    map.insert(
        "error".into(),
        json!({
            "code": code,
            "message": message,
        }),
    );
    Value::Object(map)
}

fn initialize_result() -> Value {
    json!({
        "protocolVersion": MCP_PROTOCOL_VERSION,
        "capabilities": {
            "tools": {},
        },
        "serverInfo": {
            "name": "numenomics",
            "version": env!("CARGO_PKG_VERSION"),
        },
    })
}

fn tools_list_result() -> Value {
    json!({
        "tools": [
            {
                "name": "num_check",
                "description": "Parse, lower, and Pass-0 check a .num model source, returning canonical SHA-256 hash and counts or structured diagnostics (including N30 guard counterexamples).",
                "inputSchema": {
                    "type": "object",
                    "required": ["source"],
                    "properties": {
                        "source": { "type": "string", "description": "Inline .num model source code." },
                        "model": { "type": "string", "description": "Optional entry model name." }
                    }
                }
            },
            {
                "name": "num_fmt",
                "description": "Canonically format a .num source string.",
                "inputSchema": {
                    "type": "object",
                    "required": ["source"],
                    "properties": {
                        "source": { "type": "string", "description": "Inline .num source code." }
                    }
                }
            },
            {
                "name": "num_explain",
                "description": "Compile a .num model and return its RFC explain report, dimension reduction summary, compile time, SHA-256 hash, and pass decisions with certificate digests.",
                "inputSchema": {
                    "type": "object",
                    "required": ["source"],
                    "properties": {
                        "source": { "type": "string", "description": "Inline .num model source code." },
                        "model": { "type": "string", "description": "Optional entry model name." },
                        "data": { "type": "object", "description": "Optional inline JSON data object for concrete dimension sizes." },
                        "optimize": { "type": "integer", "minimum": 0, "maximum": 7, "description": "Pass stack optimization level (default 6)." }
                    }
                }
            },
            {
                "name": "num_prior_predictive",
                "description": "Run the PriorPredictive effect handler over an immutable .num Model and return deterministic simulated parameters and observations.",
                "inputSchema": {
                    "type": "object",
                    "required": ["source", "data"],
                    "properties": {
                        "source": { "type": "string", "description": "Inline .num model source code." },
                        "model": { "type": "string", "description": "Optional entry model name." },
                        "data": { "type": "object", "description": "Inline JSON data object binding dims and covariates." },
                        "seed": { "type": "integer", "minimum": 0, "description": "Deterministic Philox seed (default 0)." }
                    }
                }
            },
            {
                "name": "num_sample",
                "description": "Compile, bind ReducedPosterior, run Cascade NUTS sampling, and return posterior summaries and timing metrics.",
                "inputSchema": {
                    "type": "object",
                    "required": ["source", "data"],
                    "properties": {
                        "source": { "type": "string", "description": "Inline .num model source code." },
                        "model": { "type": "string", "description": "Optional entry model name." },
                        "data": { "type": "object", "description": "Inline JSON data object binding dims and observations." },
                        "chains": { "type": "integer", "minimum": 1, "description": "Number of Markov chains." },
                        "warmup": { "type": "integer", "minimum": 1, "description": "Warmup iterations per chain." },
                        "draws": { "type": "integer", "minimum": 1, "description": "Post-warmup draws per chain." },
                        "seed": { "type": "integer", "minimum": 0, "description": "Root Philox PRNG seed." }
                    }
                }
            },
            {
                "name": "num_audit",
                "description": "Replay emitted RewriteCertificates through numenomics-cert and run differential Bayes-factorization audit against the zero-shared-kernel Reference Interpreter.",
                "inputSchema": {
                    "type": "object",
                    "required": ["source", "data"],
                    "properties": {
                        "source": { "type": "string", "description": "Inline .num model source code." },
                        "model": { "type": "string", "description": "Optional entry model name." },
                        "data": { "type": "object", "description": "Inline JSON data object binding dims and observations." }
                    }
                }
            }
        ]
    })
}

fn handle_tools_call(id: Value, params: &Value) -> Value {
    let Some(name) = params.get("name").and_then(Value::as_str) else {
        return jsonrpc_error(id, -32602, "invalid params: missing string `name`");
    };
    let args = params.get("arguments").unwrap_or(&Value::Null);

    let (structured, is_error) = match name {
        "num_check" => tool_num_check(args),
        "num_fmt" => tool_num_fmt(args),
        "num_explain" => tool_num_explain(args),
        "num_prior_predictive" => tool_num_prior_predictive(args),
        "num_sample" => tool_num_sample(args),
        "num_audit" => tool_num_audit(args),
        other => {
            return jsonrpc_error(id, -32601, &format!("unknown tool: `{other}`"));
        }
    };

    let text = serde_json::to_string_pretty(&structured)
        .unwrap_or_else(|e| format!("{{\"error\":\"serialization failed: {e}\"}}"));
    jsonrpc_result(
        id,
        json!({
            "content": [{ "type": "text", "text": text }],
            "structuredContent": structured,
            "isError": is_error,
        }),
    )
}

fn tool_num_check(args: &Value) -> (Value, bool) {
    let source = match required_str(args, "source") {
        Ok(s) => s,
        Err(msg) => return (error_doc(&msg), true),
    };
    let model = optional_str(args, "model");
    let (ok, doc) = check_source_json(source, model, None);
    (doc, !ok)
}

fn tool_num_fmt(args: &Value) -> (Value, bool) {
    let source = match required_str(args, "source") {
        Ok(s) => s,
        Err(msg) => return (error_doc(&msg), true),
    };
    match format_source(source) {
        Ok(formatted) => (json!({ "ok": true, "formatted": formatted }), false),
        Err(e) => (error_doc(&e.to_string()), true),
    }
}

fn tool_num_explain(args: &Value) -> (Value, bool) {
    let model = match compile_inline_model(args) {
        Ok(m) => m,
        Err(msg) => return (error_doc(&msg), true),
    };
    let dim_sizes = match args.get("data") {
        Some(data_val) if !data_val.is_null() => match load_json_value_data(data_val, &model) {
            Ok(bound) => bound.dim_sizes,
            Err(msg) => return (error_doc(&msg), true),
        },
        _ => BTreeMap::new(),
    };
    let optimize = match optional_u64(args, "optimize") {
        Ok(Some(v)) => match u8::try_from(v) {
            Ok(level) if level <= 7 => level,
            _ => return (error_doc("`optimize` must be an integer in 0..=7"), true),
        },
        Ok(None) => 6,
        Err(msg) => return (error_doc(&msg), true),
    };

    match explain_model_json(&model, &dim_sizes, optimize) {
        Ok((_, _, doc)) => (doc, false),
        Err(msg) => (error_doc(&msg), true),
    }
}

fn tool_num_prior_predictive(args: &Value) -> (Value, bool) {
    let model = match compile_inline_model(args) {
        Ok(m) => m,
        Err(msg) => return (error_doc(&msg), true),
    };
    let Some(data_val) = args.get("data") else {
        return (error_doc("missing required argument `data`"), true);
    };
    let bound = match load_json_value_data(data_val, &model) {
        Ok(b) => b,
        Err(msg) => return (error_doc(&msg), true),
    };
    let seed = match optional_u64(args, "seed") {
        Ok(s) => s.unwrap_or(0),
        Err(msg) => return (error_doc(&msg), true),
    };

    let ref_data = bound_to_ref_data(&bound);
    match PriorPredictive.sample(&model, &ref_data, seed) {
        Ok(sample) => (
            json!({
                "ok": true,
                "model": model.name,
                "seed": seed,
                "params": {
                    "reals": sample.params.reals,
                    "discrete": sample.params.discrete,
                },
                "y_sim": sample.y_sim,
            }),
            false,
        ),
        Err(msg) => (error_doc(&msg), true),
    }
}

fn tool_num_sample(args: &Value) -> (Value, bool) {
    let model = match compile_inline_model(args) {
        Ok(m) => m,
        Err(msg) => return (error_doc(&msg), true),
    };
    let Some(data_val) = args.get("data") else {
        return (error_doc("missing required argument `data`"), true);
    };
    let bound = match load_json_value_data(data_val, &model) {
        Ok(b) => b,
        Err(msg) => return (error_doc(&msg), true),
    };

    let defaults = SampleConfig::default();
    let config = SampleConfig {
        n_chains: match optional_usize(args, "chains") {
            Ok(Some(v)) if v >= 1 => v,
            Ok(Some(_)) => return (error_doc("`chains` must be >= 1"), true),
            Ok(None) => defaults.n_chains,
            Err(msg) => return (error_doc(&msg), true),
        },
        n_warmup: match optional_usize(args, "warmup") {
            Ok(Some(v)) if v >= 1 => v,
            Ok(Some(_)) => return (error_doc("`warmup` must be >= 1"), true),
            Ok(None) => defaults.n_warmup,
            Err(msg) => return (error_doc(&msg), true),
        },
        n_draws: match optional_usize(args, "draws") {
            Ok(Some(v)) if v >= 1 => v,
            Ok(Some(_)) => return (error_doc("`draws` must be >= 1"), true),
            Ok(None) => defaults.n_draws,
            Err(msg) => return (error_doc(&msg), true),
        },
        seed: match optional_u64(args, "seed") {
            Ok(v) => v.unwrap_or(defaults.seed),
            Err(msg) => return (error_doc(&msg), true),
        },
    };

    match sample_model_json(&model, &bound, &config) {
        Ok((_, _, _, doc)) => (doc, false),
        Err(msg) => (error_doc(&msg), true),
    }
}

fn tool_num_audit(args: &Value) -> (Value, bool) {
    let model = match compile_inline_model(args) {
        Ok(m) => m,
        Err(msg) => return (error_doc(&msg), true),
    };
    let Some(data_val) = args.get("data") else {
        return (error_doc("missing required argument `data`"), true);
    };
    let bound = match load_json_value_data(data_val, &model) {
        Ok(b) => b,
        Err(msg) => return (error_doc(&msg), true),
    };

    match audit_model_json(&model, &bound) {
        Ok((_, _, _, _, passed, doc)) => (doc, !passed),
        Err(msg) => (error_doc(&msg), true),
    }
}

fn compile_inline_model(args: &Value) -> Result<Model, String> {
    let source = required_str(args, "source")?;
    let entry_model = optional_str(args, "model");
    compile_source(source, &ModuleRegistry::new(), entry_model).map_err(|e| e.to_string())
}

fn required_str<'a>(args: &'a Value, field: &str) -> Result<&'a str, String> {
    args.get(field)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("missing required string argument `{field}`"))
}

fn optional_str<'a>(args: &'a Value, field: &str) -> Option<&'a str> {
    args.get(field).and_then(Value::as_str)
}

fn optional_u64(args: &Value, field: &str) -> Result<Option<u64>, String> {
    match args.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_u64()
            .map(Some)
            .ok_or_else(|| format!("expected non-negative integer for `{field}`, got {v}")),
    }
}

fn optional_usize(args: &Value, field: &str) -> Result<Option<usize>, String> {
    match optional_u64(args, field)? {
        None => Ok(None),
        Some(v) => usize::try_from(v)
            .map(Some)
            .map_err(|_| format!("integer overflow for `{field}`: {v}")),
    }
}

fn error_doc(message: &str) -> Value {
    json!({
        "ok": false,
        "error": message,
    })
}

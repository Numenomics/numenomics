//! Zero-extra-dependency JSON-RPC 2.0 stdio MCP server for Numenomics.
//!
//! Adopts progressive tool discovery (`tools/list` exposes a lean 6-tool eager
//! core plus `num_tool_search` / `num_tool_call` for deferred tools), async
//! sampling jobs with `clientRequestId` idempotency and cancellation, optional
//! `fitPath` artifact offloading, and actionable `next` guidance. Direct
//! `tools/call` remains enabled for all 18 tools.

use crate::atomic_write::write_atomic;
use crate::doc::{distribution_names, doc_json};
use crate::sbc_cache::SbcRun;
use crate::{
    DEFAULT_IMPORT_MODEL, bound_to_ref_data, check_source_json, compile_text, explain_model_json,
    format_loo_compare, import_stan_json, load_json_value_data, parse_primed_bounds,
    sample_model_json_with_fit,
};
use numenomics_lower::effects::PriorPredictive;
use numenomics_lower::{
    DEFAULT_POWER_SCALE_ALPHA, NumFit, PredictData, PredictKind, SampleConfig, SbcConfig, SbcMode,
    audit_plan, compute_loo, parse_named_loos_value, power_scale_sensitivity, predict_with_kind,
};
use numenomics_model::{CanonicalEncoder, ContentHash, Model};
use numenomics_passes::{BoundData, CompileOptions, PlanCache, compile_plan_with_data};
use numenomics_syntax::format_source;
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, BufRead, Write};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

/// MCP protocol version advertised during `initialize`.
pub const MCP_PROTOCOL_VERSION: &str = "2024-11-05";

/// Maximum wait timeout accepted by `num_sample` in `"wait"` mode (milliseconds).
const MAX_WAIT_TIMEOUT_MS: u64 = 45_000;

/// Finished `num_sample` jobs kept for `num_job_status`. Running jobs do not count.
const MAX_FINISHED_MCP_JOBS: usize = 128;

/// Tool discovery tier controlling inclusion in `tools/list`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ToolTier {
    Eager,
    Lazy,
}

/// Static metadata describing an MCP tool for discovery and dispatch.
struct ToolMeta {
    name: &'static str,
    tier: ToolTier,
    keywords: &'static [&'static str],
    description: &'static str,
    schema: fn() -> Value,
}

/// Execution state of an in-process sampling job.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JobState {
    Running,
    Completed,
    Failed,
    Cancelled,
}

impl JobState {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }

    const fn is_terminal(self) -> bool {
        !matches!(self, Self::Running)
    }
}

struct JobRecord {
    id: String,
    model: String,
    state: JobState,
    result: Option<Value>,
    error: Option<String>,
    fit_path: Option<String>,
    fit_bytes: Option<usize>,
    started_at: Instant,
    finished_at: Option<Instant>,
}

struct JobSlot {
    record: Mutex<JobRecord>,
    done: Condvar,
    cancel_flag: AtomicBool,
}

/// Job that a `clientRequestId` stands for, with the request that started it.
struct IdempotencyEntry {
    fingerprint: ContentHash,
    job_id: String,
}

struct RegistryInner {
    next_seq: u64,
    jobs: BTreeMap<String, Arc<JobSlot>>,
    by_request_id: BTreeMap<String, IdempotencyEntry>,
}

struct JobRegistry {
    inner: Arc<Mutex<RegistryInner>>,
}

struct SampleJobRequest {
    model: Model,
    num_source: String,
    bound: BoundData,
    config: SampleConfig,
    fit_path: Option<String>,
}

struct SampleWaitSpec {
    is_async: bool,
    timeout_ms: u64,
}

impl SampleJobRequest {
    /// SHA-256 over the tool name and everything that determines the job's outcome: source,
    /// entry model, bound data, resolved sampler configuration, and artifact path.
    ///
    /// Computed after defaults and JSON key order are resolved, so equal requests agree however
    /// they were spelled. `mode`, `timeoutMs`, and `toolSummary` only shape the reply and are
    /// left out: a caller may retry a timed-out `wait` as `async` under the same key.
    fn fingerprint(&self) -> ContentHash {
        let mut enc = CanonicalEncoder::new("numenomics.mcp.request.v1");
        enc.write_str("num_sample");
        enc.write_str(&self.num_source);
        enc.write_slice(&self.model.content_hash().0, |e, &b| e.write_tag(b));
        enc.write_usize(self.bound.dim_sizes.len());
        for (name, &size) in &self.bound.dim_sizes {
            enc.write_str(name);
            enc.write_usize(size);
        }
        enc.write_usize(self.bound.reals.len());
        for (name, vals) in &self.bound.reals {
            enc.write_str(name);
            enc.write_slice(vals, |e, &v| e.write_f64(v));
        }
        enc.write_usize(self.bound.ints.len());
        for (name, vals) in &self.bound.ints {
            enc.write_str(name);
            enc.write_slice(vals, |e, &v| e.write_i64(v));
        }
        let SampleConfig {
            n_chains,
            n_warmup,
            n_draws,
            seed,
        } = self.config;
        enc.write_usize(n_chains);
        enc.write_usize(n_warmup);
        enc.write_usize(n_draws);
        enc.write_u64(seed);
        enc.write_bool(self.fit_path.is_some());
        if let Some(path) = &self.fit_path {
            enc.write_str(path);
        }
        enc.finish_hash()
    }
}

impl RegistryInner {
    /// Drops the finished jobs beyond the newest [`MAX_FINISHED_MCP_JOBS`], oldest finish first,
    /// along with their idempotency keys. Running jobs are never dropped.
    fn evict_finished(&mut self) {
        let mut finished: Vec<(Instant, String)> = self
            .jobs
            .iter()
            .filter_map(|(id, slot)| {
                let rec = slot.record.lock().unwrap_or_else(PoisonError::into_inner);
                rec.state
                    .is_terminal()
                    .then(|| (rec.finished_at.unwrap_or(rec.started_at), id.clone()))
            })
            .collect();
        let excess = finished.len().saturating_sub(MAX_FINISHED_MCP_JOBS);
        if excess == 0 {
            return;
        }
        finished.sort_unstable();
        for (_, id) in &finished[..excess] {
            self.jobs.remove(id);
        }
        let jobs = &self.jobs;
        self.by_request_id
            .retain(|_, entry| jobs.contains_key(&entry.job_id));
    }
}

impl JobRegistry {
    fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(RegistryInner {
                next_seq: 1,
                jobs: BTreeMap::new(),
                by_request_id: BTreeMap::new(),
            })),
        }
    }

    fn get(&self, job_id: &str) -> Option<Arc<JobSlot>> {
        let guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        guard.jobs.get(job_id).cloned()
    }

    /// Starts a job, or returns the one that `client_request_id` already stands for (`true`).
    ///
    /// # Errors
    /// Returns an error if `client_request_id` was used for a different request.
    fn submit_or_get(
        &self,
        client_request_id: Option<String>,
        req: SampleJobRequest,
    ) -> Result<(Arc<JobSlot>, bool), String> {
        let keyed = client_request_id.map(|id| (id, req.fingerprint()));
        let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((req_id, fingerprint)) = &keyed
            && let Some(entry) = guard.by_request_id.get(req_id)
            && let Some(slot) = guard.jobs.get(&entry.job_id)
        {
            if entry.fingerprint != *fingerprint {
                return Err(format!(
                    "clientRequestId `{req_id}` was already used by {} for a different num_sample request; use a fresh clientRequestId",
                    entry.job_id
                ));
            }
            return Ok((Arc::clone(slot), true));
        }

        let id = format!("job-{}", guard.next_seq);
        guard.next_seq += 1;
        let slot = Arc::new(JobSlot {
            record: Mutex::new(JobRecord {
                id: id.clone(),
                model: req.model.name.clone(),
                state: JobState::Running,
                result: None,
                error: None,
                fit_path: req.fit_path.clone(),
                fit_bytes: None,
                started_at: Instant::now(),
                finished_at: None,
            }),
            done: Condvar::new(),
            cancel_flag: AtomicBool::new(false),
        });
        guard.jobs.insert(id.clone(), Arc::clone(&slot));
        if let Some((req_id, fingerprint)) = keyed {
            guard.by_request_id.insert(
                req_id,
                IdempotencyEntry {
                    fingerprint,
                    job_id: id.clone(),
                },
            );
        }
        guard.evict_finished();
        drop(guard);

        let worker_slot = Arc::clone(&slot);
        let registry = Arc::clone(&self.inner);
        let spawn_res = thread::Builder::new()
            .name(format!("num-sample-{id}"))
            .spawn(move || {
                run_sample_worker(&worker_slot, &req);
                registry
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .evict_finished();
            });
        if let Err(err) = spawn_res {
            finish_job_failed(&slot, format!("failed to spawn sampling thread: {err}"));
        }
        Ok((slot, false))
    }
}

fn job_registry() -> &'static JobRegistry {
    static REGISTRY: OnceLock<JobRegistry> = OnceLock::new();
    REGISTRY.get_or_init(JobRegistry::new)
}

fn run_sample_worker(slot: &Arc<JobSlot>, req: &SampleJobRequest) {
    if slot.cancel_flag.load(Ordering::Acquire) {
        return;
    }
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        let (_, _, _, doc, num_fit) =
            sample_model_json_with_fit(&req.model, &req.num_source, &req.bound, &req.config)?;
        if slot.cancel_flag.load(Ordering::Acquire) {
            return Ok(None);
        }
        let fit_bytes = req
            .fit_path
            .as_deref()
            .map(|path| write_fit_artifact(path, &num_fit))
            .transpose()?;
        Ok::<Option<(Value, Option<usize>)>, String>(Some((doc, fit_bytes)))
    }));

    match outcome {
        Ok(Ok(Some((doc, fit_bytes)))) => finish_job_completed(slot, doc, fit_bytes),
        Ok(Ok(None)) => {}
        Ok(Err(msg)) => finish_job_failed(slot, msg),
        Err(_) => finish_job_failed(slot, "sampling worker panicked".to_owned()),
    }
}

fn finish_job_completed(slot: &Arc<JobSlot>, doc: Value, fit_bytes: Option<usize>) {
    let mut rec = slot.record.lock().unwrap_or_else(PoisonError::into_inner);
    if rec.state == JobState::Cancelled || slot.cancel_flag.load(Ordering::Acquire) {
        return;
    }
    rec.state = JobState::Completed;
    rec.result = Some(doc);
    rec.fit_bytes = fit_bytes;
    rec.finished_at = Some(Instant::now());
    drop(rec);
    slot.done.notify_all();
}

fn finish_job_failed(slot: &Arc<JobSlot>, error: String) {
    let mut rec = slot.record.lock().unwrap_or_else(PoisonError::into_inner);
    if rec.state == JobState::Cancelled || slot.cancel_flag.load(Ordering::Acquire) {
        return;
    }
    rec.state = JobState::Failed;
    rec.error = Some(error);
    rec.finished_at = Some(Instant::now());
    drop(rec);
    slot.done.notify_all();
}

fn wait_for_job(slot: &Arc<JobSlot>, timeout_ms: u64) -> (Value, bool) {
    let deadline = Instant::now() + Duration::from_millis(timeout_ms);
    let mut rec = slot.record.lock().unwrap_or_else(PoisonError::into_inner);
    while !rec.state.is_terminal() {
        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
            break;
        };
        if remaining.is_zero() {
            break;
        }
        let (next_rec, wait_res) = slot
            .done
            .wait_timeout(rec, remaining)
            .unwrap_or_else(PoisonError::into_inner);
        rec = next_rec;
        if wait_res.timed_out() {
            break;
        }
    }
    snapshot_record(&rec, None)
}

/// Split R-hat above which chains disagree too much to report (Vehtari et al. 2021 use 1.01).
const RHAT_LIMIT: f64 = 1.05;

/// Bulk ESS per chain below which Vehtari et al. (2021) call R-hat itself unreliable.
const MIN_ESS_PER_CHAIN: f64 = 100.0;

/// Next step for a finished `num_sample`: the worst convergence problem, or validation.
fn sample_next_hint(result: &Value) -> String {
    let n_chains = result["n_chains"].as_f64().unwrap_or(4.0);
    let worst = |field: &str, sign: f64| {
        result["summaries"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|s| Some((s["name"].as_str()?, s[field].as_f64()?)))
            .max_by(|a, b| (sign * a.1).total_cmp(&(sign * b.1)))
    };

    let mut problems = Vec::new();
    if let Some(n) = result["divergences"].as_u64().filter(|&n| n > 0) {
        problems.push(format!("{n} divergences"));
    }
    if let Some((name, rhat)) = worst("rhat", 1.0).filter(|w| w.1 > RHAT_LIMIT) {
        problems.push(format!(
            "max R-hat {rhat:.2} (`{name}`) exceeds {RHAT_LIMIT}"
        ));
    }
    // Constants have neither spread nor R-hat. Spread without R-hat means stuck chains.
    if let Some(name) = result["summaries"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|s| s["rhat"].is_null() && s["sd"].as_f64().is_some_and(|sd| sd > 0.0))
        .and_then(|s| s["name"].as_str())
    {
        problems.push(format!("R-hat of `{name}` is undefined"));
    }
    let min_ess = MIN_ESS_PER_CHAIN * n_chains;
    if let Some((name, ess)) = worst("ess_bulk", -1.0).filter(|w| w.1 < min_ess) {
        problems.push(format!(
            "min bulk ESS {ess:.0} (`{name}`) is below {min_ess:.0}"
        ));
    }
    if problems.is_empty() {
        return "Converged: no divergences, R-hat and bulk ESS within limits. Validate with num_audit, num_loo or num_priorsense via num_tool_call.".to_owned();
    }
    format!(
        "Do not use this fit: {}. Re-run num_sample with more `warmup` and `draws`; if it persists, inspect geometry with num_explain or verify rewrites with num_audit via num_tool_call.",
        problems.join("; ")
    )
}

fn snapshot_record(rec: &JobRecord, deduplicated: Option<bool>) -> (Value, bool) {
    let elapsed_ms = rec
        .finished_at
        .unwrap_or_else(Instant::now)
        .duration_since(rec.started_at)
        .as_millis();
    let elapsed_ms_u64 = u64::try_from(elapsed_ms).unwrap_or(u64::MAX);

    let (mut doc, is_error) = match rec.state {
        JobState::Running => (
            json!({
                "ok": true,
                "model": rec.model,
                "next": "Call num_job_status with this jobId after work finishes; do not poll in a tight loop.",
            }),
            false,
        ),
        JobState::Completed => {
            let mut val = rec.result.clone().unwrap_or_else(|| json!({}));
            let next = sample_next_hint(&val);
            if let Some(obj) = val.as_object_mut() {
                obj.insert("ok".to_owned(), Value::Bool(true));
                obj.insert("next".to_owned(), Value::String(next));
            }
            (val, false)
        }
        JobState::Failed => (
            json!({
                "ok": false,
                "model": rec.model,
                "error": rec.error.clone().unwrap_or_else(|| "sampling failed".to_owned()),
                "next": "Fix the reported model or data error using num_check and num_explain before retrying.",
            }),
            true,
        ),
        JobState::Cancelled => (
            json!({
                "ok": false,
                "model": rec.model,
                "next": "Job was cancelled; start a new num_sample run with a fresh clientRequestId if needed.",
            }),
            false,
        ),
    };

    if let Some(obj) = doc.as_object_mut() {
        obj.insert("jobId".to_owned(), Value::String(rec.id.clone()));
        obj.insert(
            "state".to_owned(),
            Value::String(rec.state.as_str().to_owned()),
        );
        obj.insert("elapsed_ms".to_owned(), json!(elapsed_ms_u64));
        if let Some(dedup) = deduplicated {
            obj.insert("deduplicated".to_owned(), Value::Bool(dedup));
        }
        if let Some(ref path) = rec.fit_path {
            obj.insert("fitPath".to_owned(), Value::String(path.clone()));
        }
        if let Some(bytes) = rec.fit_bytes {
            obj.insert("fitBytes".to_owned(), json!(bytes));
        }
    }
    (doc, is_error)
}

fn write_fit_artifact(fit_path: &str, num_fit: &NumFit) -> Result<usize, String> {
    let json = num_fit.to_json_string()?;
    let bytes = json.as_bytes();
    write_atomic(Path::new(fit_path), "numfit", bytes)
        .map_err(|e| format!("failed writing fit artifact `{fit_path}`: {e}"))?;
    Ok(bytes.len())
}

const MCP_ABORT_PROFILE_ERROR: &str = "numenomics mcp requires a `panic = \"unwind\"` build (e.g. `--profile dist` or `--profile release`) so background sampling jobs are isolated via `catch_unwind`; this binary was built with `panic = \"abort\"` (e.g. `--profile dist-bin`).";

/// Runs the line-delimited JSON-RPC 2.0 MCP server over stdin/stdout.
///
/// # Errors
/// Returns an error string if the binary was built with `panic = "abort"`, or on stdin
/// read or stdout write/flush failures.
pub fn serve_mcp_stdio() -> Result<(), String> {
    if cfg!(panic = "abort") {
        return Err(MCP_ABORT_PROFILE_ERROR.to_owned());
    }
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = stdin.lock();
    let mut out = io::BufWriter::new(stdout.lock());
    serve_mcp_io(&mut reader, &mut out)
}

/// Runs the line-delimited JSON-RPC 2.0 MCP server over arbitrary buffered streams.
///
/// Invalid UTF-8 input lines return JSON-RPC `-32700` Parse Error and keep the session
/// alive rather than aborting the server process.
///
/// # Errors
/// Returns an error string if the binary was built with `panic = "abort"`, or on
/// underlying I/O read/write/flush failures.
pub fn serve_mcp_io<R: BufRead, W: Write>(reader: &mut R, writer: &mut W) -> Result<(), String> {
    if cfg!(panic = "abort") {
        return Err(MCP_ABORT_PROFILE_ERROR.to_owned());
    }
    let mut server = McpServer::new();
    let mut buf = Vec::new();

    loop {
        buf.clear();
        let n = reader
            .read_until(b'\n', &mut buf)
            .map_err(|e| format!("failed reading stdin: {e}"))?;
        if n == 0 {
            break;
        }
        while buf.last().is_some_and(|&b| b == b'\n' || b == b'\r') {
            buf.pop();
        }
        if buf.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        let resp = match std::str::from_utf8(&buf) {
            Ok(line) => server.handle_request(line),
            Err(e) => serialize_response(&jsonrpc_error(
                Value::Null,
                -32700,
                &format!("parse error: invalid UTF-8: {e}"),
            )),
        };
        if let Some(resp) = resp {
            writeln!(writer, "{resp}").map_err(|e| format!("failed writing stdout: {e}"))?;
            writer
                .flush()
                .map_err(|e| format!("failed flushing stdout: {e}"))?;
        }
    }
    Ok(())
}

/// Transport-independent MCP server state.
///
/// One server should answer a whole session, so that repeated tool calls on an unchanged model
/// reuse its compiled plan. [`serve_mcp_stdio`] runs one over stdin/stdout.
#[derive(Debug, Default)]
pub struct McpServer {
    plans: PlanCache,
}

impl McpServer {
    /// Creates a server with an empty plan cache.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the cache of compiled plans shared by the tools.
    #[must_use]
    pub const fn plan_cache(&self) -> &PlanCache {
        &self.plans
    }

    /// Handles a single JSON-RPC 2.0 request line, returning `None` for notifications.
    #[must_use]
    pub fn handle_request(&mut self, line: &str) -> Option<String> {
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

        let req_id = id?;
        if method == "notifications/initialized" {
            return None;
        }
        let params = obj.get("params").unwrap_or(&Value::Null);

        let resp = match method {
            "initialize" => jsonrpc_result(req_id, initialize_result()),
            "tools/list" => jsonrpc_result(req_id, tools_list_result()),
            "tools/call" => handle_tools_call(&mut self.plans, req_id, params),
            other => jsonrpc_error(req_id, -32601, &format!("method not found: `{other}`")),
        };
        serialize_response(&resp)
    }
}

/// Handles a single JSON-RPC 2.0 request line on a fresh [`McpServer`], returning `None` for
/// notifications.
#[must_use]
pub fn handle_jsonrpc_request(line: &str) -> Option<String> {
    McpServer::new().handle_request(line)
}

fn serialize_response(val: &Value) -> Option<String> {
    serde_json::to_string(val).ok()
}

fn jsonrpc_result(id: Value, result: Value) -> Value {
    let mut map = Map::with_capacity(3);
    map.insert("jsonrpc".into(), Value::String("2.0".into()));
    map.insert("id".into(), id);
    map.insert("result".into(), result);
    Value::Object(map)
}

fn jsonrpc_error(id: Value, code: i64, message: &str) -> Value {
    let mut map = Map::with_capacity(3);
    map.insert("jsonrpc".into(), Value::String("2.0".into()));
    map.insert("id".into(), id);
    map.insert("error".into(), json!({ "code": code, "message": message }));
    Value::Object(map)
}

fn initialize_result() -> Value {
    json!({
        "protocolVersion": MCP_PROTOCOL_VERSION,
        "capabilities": { "tools": {} },
        "serverInfo": {
            "name": "numenomics",
            "version": env!("CARGO_PKG_VERSION"),
        },
    })
}

const TOOL_CATALOG: &[ToolMeta] = &[
    ToolMeta {
        name: "num_check",
        tier: ToolTier::Eager,
        keywords: &["check", "validate", "parse", "n30", "hash", "diagnostics"],
        description: "Parse and Pass-0 validate an inline `.num` model. Returns canonical SHA-256 hash or structured diagnostics including `N30` counterexamples.",
        schema: schema_num_check,
    },
    ToolMeta {
        name: "num_explain",
        tier: ToolTier::Eager,
        keywords: &[
            "explain",
            "compile",
            "passes",
            "cert",
            "dimension",
            "collapse",
            "mermaid",
            "hmm",
        ],
        description: "Compile a `.num` model through Passes 0-6 with certificate replay. Returns dimension collapse, pass decisions, Mermaid rewrite graph (`mermaid`), `hmm_marginals`, `mv_eliminations`, and compile time.",
        schema: schema_num_explain,
    },
    ToolMeta {
        name: "num_sample",
        tier: ToolTier::Eager,
        keywords: &[
            "sample",
            "nuts",
            "mcmc",
            "cascade",
            "async",
            "fit",
            "posterior",
        ],
        description: "Compile and run Cascade NUTS sampling in `wait` or `async` mode with optional `clientRequestId` deduplication. Returns compact summaries or a running `jobId`.",
        schema: schema_num_sample,
    },
    ToolMeta {
        name: "num_job_status",
        tier: ToolTier::Eager,
        keywords: &["job", "status", "async", "poll", "progress", "sample"],
        description: "Inspect an async `num_sample` job by `jobId`. Returns `running`, `completed`, `failed`, or `cancelled` plus compact results and `next` guidance.",
        schema: schema_num_job_status,
    },
    ToolMeta {
        name: "num_tool_search",
        tier: ToolTier::Eager,
        keywords: &["search", "discover", "lazy", "deferred", "tools", "schema"],
        description: "Search deferred Numenomics tools (`doc`, `fmt`, `prior_predictive`, `predict`, `loo`, `loo_compare`, `priorsense`, `sbc`, `audit`, `import_stan`, `job_cancel`, `capabilities`). Returns compact matching tool schemas.",
        schema: schema_num_tool_search,
    },
    ToolMeta {
        name: "num_tool_call",
        tier: ToolTier::Eager,
        keywords: &["call", "invoke", "dispatch", "lazy", "deferred", "tool"],
        description: "Invoke any Numenomics MCP tool (eager or deferred) by exact name and `arguments`. Direct `tools/call` also remains supported for every tool.",
        schema: schema_num_tool_call,
    },
    ToolMeta {
        name: "num_doc",
        tier: ToolTier::Lazy,
        keywords: &[
            "doc",
            "docs",
            "reference",
            "help",
            "syntax",
            "distributions",
            "passes",
            "diagnostics",
            "workflow",
            "importers",
        ],
        description: "Return offline `.num` language and toolchain documentation (`overview`, `syntax`, `distributions`, `passes`, `diagnostics`, `workflow`, `importers`).",
        schema: schema_num_doc,
    },
    ToolMeta {
        name: "num_fmt",
        tier: ToolTier::Lazy,
        keywords: &["fmt", "format", "canonical", "pretty", "style"],
        description: "Canonically format an inline `.num` source string.",
        schema: schema_num_fmt,
    },
    ToolMeta {
        name: "num_prior_predictive",
        tier: ToolTier::Lazy,
        keywords: &["prior", "predictive", "simulate", "forward", "philox"],
        description: "Run the deterministic `PriorPredictive` effect handler over a `.num` model. Returns simulated parameters and `y_sim`.",
        schema: schema_num_prior_predictive,
    },
    ToolMeta {
        name: "num_predict",
        tier: ToolTier::Lazy,
        keywords: &[
            "predict",
            "posterior",
            "linpred",
            "epred",
            "ppd",
            "newdata",
            "forecast",
        ],
        description: "Evaluate out-of-sample posterior predictions (`linpred`, `epred`, or `predict`) from a persisted `numfit/v1` artifact (`fitPath`) and inline `newdata`.",
        schema: schema_num_predict,
    },
    ToolMeta {
        name: "num_loo",
        tier: ToolTier::Lazy,
        keywords: &[
            "loo", "psis", "waic", "elpd", "pareto", "cv", "compare", "stacking",
        ],
        description: "Compute Hurwitz-Zeta PSIS-LOO and WAIC diagnostics (including pointwise_elpd) from a `numfit/v1` artifact (`fitPath` or inline `fitJson`) and inline `data`.",
        schema: schema_num_loo,
    },
    ToolMeta {
        name: "num_loo_compare",
        tier: ToolTier::Lazy,
        keywords: &[
            "loo",
            "compare",
            "loo_compare",
            "stacking",
            "elpd",
            "elpd_diff",
            "se_diff",
            "selection",
        ],
        description: "Compare multiple fitted models by PSIS-LOO `elpd_diff`, paired `se_diff`, and Yao et al. (2018) Bayesian stacking weights from `fits` (+ `data`) or precomputed `loos`.",
        schema: schema_num_loo_compare,
    },
    ToolMeta {
        name: "num_priorsense",
        tier: ToolTier::Lazy,
        keywords: &[
            "priorsense",
            "sensitivity",
            "power",
            "scale",
            "conflict",
            "prior",
            "likelihood",
        ],
        description: "Run Kallioinen et al. (2024) `priorsense` power-scaling sensitivity over a `numfit/v1` artifact (`fitPath` or inline `fitJson`) and inline `data`.",
        schema: schema_num_priorsense,
    },
    ToolMeta {
        name: "num_sbc",
        tier: ToolTier::Lazy,
        keywords: &[
            "sbc",
            "calibration",
            "ranks",
            "gamma",
            "primed",
            "simulation",
            "verify",
        ],
        description: "Run Simulation-Based Calibration (Talts / Säilynoja / Modrák + Primed-Prior SBC 2408.06504). Returns compact per-quantity `log_gamma`, coverage, contraction, and `passed`.",
        schema: schema_num_sbc,
    },
    ToolMeta {
        name: "num_audit",
        tier: ToolTier::Lazy,
        keywords: &[
            "audit",
            "verify",
            "certificate",
            "receipt",
            "ledger",
            "bayes",
            "reference",
            "oracle",
        ],
        description: "Replay rewrite certificates across all 8 certified rules via `numenomics-cert`, run differential Bayes-factorization checks against the Reference Interpreter, and return an Anneal-style `numenomics-receipt/v1` receipt.",
        schema: schema_num_audit,
    },
    ToolMeta {
        name: "num_import_stan",
        tier: ToolTier::Lazy,
        keywords: &["import", "stan", "brms", "migrate", "convert", "hash"],
        description: "Translate Stan or `brms` `.stan` source into canonical `.num` and `ModelGraph` v2 IR without C++ or `stanc`. Tags provenance as `Evidence::Assumed`.",
        schema: schema_num_import_stan,
    },
    ToolMeta {
        name: "num_job_cancel",
        tier: ToolTier::Lazy,
        keywords: &["job", "cancel", "abort", "stop", "async", "sample"],
        description: "Request best-effort cancellation for a running `num_sample` job by `jobId`.",
        schema: schema_num_job_cancel,
    },
    ToolMeta {
        name: "num_capabilities",
        tier: ToolTier::Lazy,
        keywords: &[
            "capabilities",
            "version",
            "passes",
            "distributions",
            "importers",
            "limits",
        ],
        description: "Return supported `.num` capabilities, compiler passes (0-6), distributions, importers, and MCP runtime limits in one compact object.",
        schema: schema_num_capabilities,
    },
];

fn tool_descriptor(meta: &ToolMeta) -> Value {
    json!({
        "name": meta.name,
        "description": meta.description,
        "inputSchema": (meta.schema)(),
    })
}

fn tools_list_result() -> Value {
    let tools: Vec<Value> = TOOL_CATALOG
        .iter()
        .filter(|m| m.tier == ToolTier::Eager)
        .map(tool_descriptor)
        .collect();
    json!({ "tools": tools })
}

fn schema_with_summary(required: &[&str], mut properties: Map<String, Value>) -> Value {
    properties.insert(
        "toolSummary".to_owned(),
        json!({ "type": "string", "description": "Optional 2-5 word noun phrase for host UIs." }),
    );
    let mut obj = Map::with_capacity(3);
    obj.insert("type".to_owned(), Value::String("object".to_owned()));
    if !required.is_empty() {
        obj.insert("required".to_owned(), json!(required));
    }
    obj.insert("properties".to_owned(), Value::Object(properties));
    Value::Object(obj)
}

fn map_from(val: Value) -> Map<String, Value> {
    match val {
        Value::Object(map) => map,
        _ => Map::new(),
    }
}

fn schema_num_check() -> Value {
    schema_with_summary(
        &["source"],
        map_from(json!({
            "source": { "type": "string", "description": "Inline .num model source code." },
            "model": { "type": "string", "description": "Optional entry model name." }
        })),
    )
}

fn schema_num_explain() -> Value {
    schema_with_summary(
        &["source"],
        map_from(json!({
            "source": { "type": "string", "description": "Inline .num model source code." },
            "model": { "type": "string", "description": "Optional entry model name." },
            "data": { "type": "object", "description": "Optional inline JSON data for concrete dim sizes." },
            "optimize": { "type": "integer", "minimum": 0, "maximum": 7, "description": "Pass stack level (default 6)." }
        })),
    )
}

fn schema_num_sample() -> Value {
    schema_with_summary(
        &["source", "data"],
        map_from(json!({
            "source": { "type": "string", "description": "Inline .num model source code." },
            "model": { "type": "string", "description": "Optional entry model name." },
            "data": { "type": "object", "description": "Inline JSON data binding dims and observations." },
            "chains": { "type": "integer", "minimum": 1, "description": "Number of Markov chains." },
            "warmup": { "type": "integer", "minimum": 1, "description": "Warmup iterations per chain." },
            "draws": { "type": "integer", "minimum": 1, "description": "Post-warmup draws per chain." },
            "seed": { "type": "integer", "minimum": 0, "description": "Root Philox PRNG seed." },
            "mode": { "type": "string", "enum": ["wait", "async"], "description": "Execution mode (default `wait`)." },
            "timeoutMs": { "type": "integer", "minimum": 0, "maximum": MAX_WAIT_TIMEOUT_MS, "description": "Wait timeout in ms; returns running jobId if exceeded." },
            "clientRequestId": { "type": "string", "description": "Optional idempotency key deduplicating repeated identical calls; reuse with a different request is an error." },
            "fitPath": { "type": "string", "description": "Optional file path to write compact fit summary and draws JSON." }
        })),
    )
}

fn schema_num_job_status() -> Value {
    schema_with_summary(
        &["jobId"],
        map_from(json!({
            "jobId": { "type": "string", "description": "Job identifier returned by num_sample." }
        })),
    )
}

fn schema_num_tool_search() -> Value {
    schema_with_summary(
        &[],
        map_from(json!({
            "query": { "type": "string", "description": "Keyword(s) matching tool name or purpose." },
            "tier": { "type": "string", "enum": ["lazy", "eager", "all"], "description": "Tool tier filter (default `lazy`)." }
        })),
    )
}

fn schema_num_tool_call() -> Value {
    schema_with_summary(
        &["name"],
        map_from(json!({
            "name": { "type": "string", "description": "Exact MCP tool name to invoke." },
            "arguments": { "type": "object", "description": "Arguments passed to the target tool." }
        })),
    )
}

fn schema_num_doc() -> Value {
    schema_with_summary(
        &[],
        map_from(json!({
            "topic": { "type": "string", "description": "Optional doc topic (`overview`, `syntax`, `distributions`, `passes`, `diagnostics`, `workflow`, `importers`)." }
        })),
    )
}

fn schema_num_fmt() -> Value {
    schema_with_summary(
        &["source"],
        map_from(json!({
            "source": { "type": "string", "description": "Inline .num source code." }
        })),
    )
}

fn schema_num_prior_predictive() -> Value {
    schema_with_summary(
        &["source", "data"],
        map_from(json!({
            "source": { "type": "string", "description": "Inline .num model source code." },
            "model": { "type": "string", "description": "Optional entry model name." },
            "data": { "type": "object", "description": "Inline JSON data binding dims and covariates." },
            "seed": { "type": "integer", "minimum": 0, "description": "Deterministic Philox seed (default 0)." }
        })),
    )
}

fn schema_num_predict() -> Value {
    schema_with_summary(
        &["fitPath", "newdata"],
        map_from(json!({
            "fitPath": { "type": "string", "description": "Path to a persisted numfit/v1 JSON artifact." },
            "newdata": { "type": "object", "description": "Out-of-sample JSON data binding dims and covariates." },
            "kind": { "type": "string", "enum": ["linpred", "epred", "predict"], "description": "Prediction quantity (default `predict`)." },
            "allowNewLevels": { "type": "boolean", "description": "Draw fresh random effects for unseen Set-dim levels (default true)." },
            "seed": { "type": "integer", "minimum": 0, "description": "Deterministic Philox PRNG seed (default 42)." }
        })),
    )
}

fn schema_num_loo() -> Value {
    schema_with_summary(
        &["data"],
        map_from(json!({
            "fitPath": { "type": "string", "description": "Path to a persisted numfit/v1 JSON artifact." },
            "fitJson": { "type": ["string", "object"], "description": "Inline numfit/v1 artifact JSON string or object (alternative to fitPath)." },
            "data": { "type": "object", "description": "Inline JSON data binding dims and observations." }
        })),
    )
}

fn schema_num_loo_compare() -> Value {
    schema_with_summary(
        &[],
        map_from(json!({
            "fits": {
                "type": "array",
                "description": "Array of `{ name, fitPath | fitJson, data? }` entries to evaluate with PSIS-LOO and compare (requires top-level `data` unless each entry supplies `data`).",
                "items": {
                    "type": "object",
                    "required": ["name"],
                    "properties": {
                        "name": { "type": "string", "description": "Unique label for this model in the comparison table." },
                        "fitPath": { "type": "string", "description": "Path to a persisted numfit/v1 JSON artifact." },
                        "fitJson": { "type": ["string", "object"], "description": "Inline numfit/v1 JSON string or object." },
                        "data": { "type": "object", "description": "Optional per-model data override." }
                    }
                }
            },
            "data": { "type": "object", "description": "Shared inline JSON data binding dims and observations when comparing `fits`." },
            "loos": {
                "type": ["object", "array"],
                "description": "Precomputed named `num_loo` results (`{ \"m1\": loo1, \"m2\": loo2 }` or `[{ \"name\": \"m1\", \"loo\": loo1 }, ...]`). Alternative to `fits`."
            }
        })),
    )
}

fn schema_num_priorsense() -> Value {
    schema_with_summary(
        &["data"],
        map_from(json!({
            "fitPath": { "type": "string", "description": "Path to a persisted numfit/v1 JSON artifact." },
            "fitJson": { "type": ["string", "object"], "description": "Inline numfit/v1 artifact JSON string or object (alternative to fitPath)." },
            "data": { "type": "object", "description": "Inline JSON data binding dims and observations." },
            "alpha": { "type": "number", "exclusiveMinimum": 1.0, "description": "Power-scaling exponent > 1.0 (default 1.05)." }
        })),
    )
}

fn schema_num_sbc() -> Value {
    schema_with_summary(
        &["source", "data"],
        map_from(json!({
            "source": { "type": "string", "description": "Inline .num model source code." },
            "model": { "type": "string", "description": "Optional entry model name." },
            "data": { "type": "object", "description": "Inline JSON data binding dims and covariates." },
            "sims": { "type": "integer", "minimum": 1, "description": "Number of SBC simulation replications (default 24)." },
            "chains": { "type": "integer", "minimum": 1, "description": "Markov chains per simulation (default 2)." },
            "warmup": { "type": "integer", "minimum": 1, "description": "Warmup iterations per chain (default 80)." },
            "draws": { "type": "integer", "minimum": 1, "description": "Post-warmup draws per chain (default 80)." },
            "seed": { "type": "integer", "minimum": 0, "description": "Base Philox PRNG seed (default 42)." },
            "mode": { "type": "string", "enum": ["prior", "posterior"], "description": "Prior SBC (default) or data-conditioned Posterior SBC (Sailynoja et al. 2025)." },
            "primedBounds": { "type": "object", "description": "Optional Primed-Prior SBC (2408.06504) bounds map `{ \"param\": [lo, hi] }`." }
        })),
    )
}

fn schema_num_audit() -> Value {
    schema_with_summary(
        &["source", "data"],
        map_from(json!({
            "source": { "type": "string", "description": "Inline .num model source code." },
            "model": { "type": "string", "description": "Optional entry model name." },
            "data": { "type": "object", "description": "Inline JSON data binding dims and observations." },
            "ndjson": { "type": "boolean", "description": "When true, include Tenet-style NDJSON receipt output under `ndjson`." }
        })),
    )
}

fn schema_num_import_stan() -> Value {
    schema_with_summary(
        &["source"],
        map_from(json!({
            "source": { "type": "string", "description": "Inline Stan or brms `.stan` source code." },
            "model": { "type": "string", "description": "Target `.num` model name (default `imported_model`)." },
            "module": { "type": "string", "description": "Optional `.num` module path." }
        })),
    )
}

fn schema_num_job_cancel() -> Value {
    schema_with_summary(
        &["jobId"],
        map_from(json!({
            "jobId": { "type": "string", "description": "Running job identifier to cancel." }
        })),
    )
}

fn schema_num_capabilities() -> Value {
    schema_with_summary(&[], Map::new())
}

fn handle_tools_call(plans: &mut PlanCache, id: Value, params: &Value) -> Value {
    let Some(name) = params.get("name").and_then(Value::as_str) else {
        return jsonrpc_error(id, -32602, "invalid params: missing string `name`");
    };
    let args = params.get("arguments").unwrap_or(&Value::Null);

    let Some((structured, is_error)) = dispatch_tool(plans, name, args) else {
        return jsonrpc_error(id, -32601, &format!("unknown tool: `{name}`"));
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

fn dispatch_tool(plans: &mut PlanCache, name: &str, args: &Value) -> Option<(Value, bool)> {
    let result = match name {
        "num_check" => tool_num_check(args),
        "num_explain" => tool_num_explain(plans, args),
        "num_sample" => tool_num_sample(args),
        "num_job_status" => tool_num_job_status(args),
        "num_tool_search" => tool_num_tool_search(args),
        "num_tool_call" => tool_num_tool_call(plans, args),
        "num_doc" => tool_num_doc(args),
        "num_fmt" => tool_num_fmt(args),
        "num_prior_predictive" => tool_num_prior_predictive(args),
        "num_predict" => tool_num_predict(args),
        "num_loo" => tool_num_loo(args),
        "num_loo_compare" => tool_num_loo_compare(args),
        "num_priorsense" => tool_num_priorsense(args),
        "num_sbc" => tool_num_sbc(args),
        "num_audit" => tool_num_audit(plans, args),
        "num_import_stan" => tool_num_import_stan(args),
        "num_job_cancel" => tool_num_job_cancel(args),
        "num_capabilities" => tool_num_capabilities(),
        _ => return None,
    };
    Some(result)
}

fn tool_num_check(args: &Value) -> (Value, bool) {
    let source = match required_str(args, "source") {
        Ok(s) => s,
        Err(msg) => return (error_doc(&msg), true),
    };
    let model = optional_str(args, "model");
    let (ok, mut doc) = check_source_json(source, model, None);
    let next = if ok {
        "Run num_explain to inspect dimension reduction and certificates, or num_sample to fit."
    } else if doc["diagnostics"]
        .as_array()
        .is_some_and(|diags| diags.iter().any(|d| d["code"] == "N30"))
    {
        "Guard sequence lag indexing with select(t == 0, init, trans[z[t - 1]]) and re-run num_check."
    } else {
        "Fix the reported diagnostic and re-run num_check."
    };
    if let Some(obj) = doc.as_object_mut() {
        obj.insert("next".to_owned(), Value::String(next.to_owned()));
    }
    (doc, !ok)
}

fn tool_num_doc(args: &Value) -> (Value, bool) {
    let topic = optional_str(args, "topic");
    match doc_json(topic) {
        Ok(mut doc) => {
            if let Some(obj) = doc.as_object_mut() {
                obj.insert("ok".to_owned(), Value::Bool(true));
                obj.insert(
                    "next".to_owned(),
                    Value::String(
                        "Query another topic via num_doc (`syntax`, `distributions`, `passes`, `diagnostics`, `workflow`, `importers`) or validate a model with num_check."
                            .to_owned(),
                    ),
                );
            }
            (doc, false)
        }
        Err(msg) => (error_doc(&msg), true),
    }
}

fn tool_num_fmt(args: &Value) -> (Value, bool) {
    let source = match required_str(args, "source") {
        Ok(s) => s,
        Err(msg) => return (error_doc(&msg), true),
    };
    match format_source(source) {
        Ok(formatted) => (
            json!({
                "ok": true,
                "formatted": formatted,
                "next": "Run num_check to validate the formatted source.",
            }),
            false,
        ),
        Err(e) => (error_doc(&e.to_string()), true),
    }
}

fn tool_num_explain(plans: &mut PlanCache, args: &Value) -> (Value, bool) {
    let model = match compile_inline_model(args) {
        Ok(m) => m,
        Err(msg) => return (error_doc(&msg), true),
    };
    let bound = match args.get("data") {
        Some(data_val) if !data_val.is_null() => match load_json_value_data(data_val, &model) {
            Ok(bound) => Some(bound),
            Err(msg) => return (error_doc(&msg), true),
        },
        _ => None,
    };
    let optimize = match optional_u64(args, "optimize") {
        Ok(Some(v)) => match u8::try_from(v) {
            Ok(level) if level <= 7 => level,
            _ => return (error_doc("`optimize` must be an integer in 0..=7"), true),
        },
        Ok(None) => 6,
        Err(msg) => return (error_doc(&msg), true),
    };

    let hits_before = plans.hits();
    match explain_model_json(plans, &model, bound.as_ref(), optimize) {
        Ok((plan, _, mut doc)) => {
            let has_structural_reduction = !plan.hmm_marginals.is_empty()
                || !plan.eliminations.is_empty()
                || !plan.multi_obs_eliminations.is_empty()
                || !plan.mv_eliminations.is_empty()
                || !plan.nc_mv_eliminations.is_empty()
                || !plan.nc_2d_eliminations.is_empty()
                || !plan.dense_gp_eliminations.is_empty()
                || !plan.kronecker_gp_eliminations.is_empty()
                || !plan.dynamic_block_eliminations.is_empty()
                || !plan.conjugate_eliminations.is_empty()
                || !plan.helmert_collapses.is_empty()
                || !plan.helmert_zero_means.is_empty();
            let next = match (
                doc.get("orig_dim").and_then(Value::as_u64),
                doc.get("reduced_dim").and_then(Value::as_u64),
            ) {
                (Some(orig), Some(reduced)) if reduced < orig && has_structural_reduction => {
                    "Analytical reduction fired; run num_sample to fit the collapsed posterior or num_audit via num_tool_call."
                }
                (None, _) | (_, None) if has_structural_reduction => {
                    "Analytical reduction fired (pass `data` for concrete dimension counts); run num_sample to fit the collapsed posterior or num_audit via num_tool_call."
                }
                (None, _) | (_, None) => {
                    "Dimensions are symbolic (pass `data` for concrete dimension counts); run num_sample with `data` to fit the posterior."
                }
                _ => {
                    "Run num_sample to fit the posterior, or num_prior_predictive via num_tool_call to check prior scale."
                }
            };
            if let Some(obj) = doc.as_object_mut() {
                // On a hit, `compile_us` is the time of the lookup.
                obj.insert(
                    "plan_cached".to_owned(),
                    Value::Bool(plans.hits() > hits_before),
                );
                obj.insert("next".to_owned(), Value::String(next.to_owned()));
            }
            (doc, false)
        }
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
                "next": "Inspect simulated scales; run num_sample to fit observed data or adjust priors and re-run.",
            }),
            false,
        ),
        Err(msg) => (error_doc(&msg), true),
    }
}

fn tool_num_sample(args: &Value) -> (Value, bool) {
    let source = match required_str(args, "source") {
        Ok(s) => s.to_owned(),
        Err(msg) => return (error_doc(&msg), true),
    };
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
    let config = match parse_sample_config(args) {
        Ok(c) => c,
        Err(msg) => return (error_doc(&msg), true),
    };
    let wait_spec = match parse_sample_wait_spec(args) {
        Ok(s) => s,
        Err(msg) => return (error_doc(&msg), true),
    };

    let client_request_id = optional_str(args, "clientRequestId").map(str::to_owned);
    let req = SampleJobRequest {
        model,
        num_source: source,
        bound,
        config,
        fit_path: optional_str(args, "fitPath").map(str::to_owned),
    };
    let (slot, deduplicated) = match job_registry().submit_or_get(client_request_id, req) {
        Ok(submitted) => submitted,
        Err(msg) => return (error_doc(&msg), true),
    };
    if wait_spec.is_async {
        let rec = slot.record.lock().unwrap_or_else(PoisonError::into_inner);
        return snapshot_record(&rec, Some(deduplicated));
    }

    let (mut doc, is_error) = wait_for_job(&slot, wait_spec.timeout_ms);
    if let Some(obj) = doc.as_object_mut() {
        obj.insert("deduplicated".to_owned(), Value::Bool(deduplicated));
    }
    (doc, is_error)
}

fn parse_sample_config(args: &Value) -> Result<SampleConfig, String> {
    let defaults = SampleConfig::default();
    let n_chains = match optional_usize(args, "chains")? {
        Some(v) if v >= 1 => v,
        Some(_) => return Err("`chains` must be >= 1".to_owned()),
        None => defaults.n_chains,
    };
    let n_warmup = match optional_usize(args, "warmup")? {
        Some(v) if v >= 1 => v,
        Some(_) => return Err("`warmup` must be >= 1".to_owned()),
        None => defaults.n_warmup,
    };
    let n_draws = match optional_usize(args, "draws")? {
        Some(v) if v >= 1 => v,
        Some(_) => return Err("`draws` must be >= 1".to_owned()),
        None => defaults.n_draws,
    };
    let seed = optional_u64(args, "seed")?.unwrap_or(defaults.seed);
    Ok(SampleConfig {
        n_chains,
        n_warmup,
        n_draws,
        seed,
    })
}

fn parse_sample_wait_spec(args: &Value) -> Result<SampleWaitSpec, String> {
    let is_async = match optional_str(args, "mode") {
        None | Some("wait") => false,
        Some("async") => true,
        Some(other) => return Err(format!("`mode` must be `wait` or `async`, got `{other}`")),
    };
    let timeout_ms = optional_u64(args, "timeoutMs")?
        .map_or(MAX_WAIT_TIMEOUT_MS, |ms| ms.min(MAX_WAIT_TIMEOUT_MS));
    Ok(SampleWaitSpec {
        is_async,
        timeout_ms,
    })
}

fn tool_num_job_status(args: &Value) -> (Value, bool) {
    let job_id = match required_str(args, "jobId") {
        Ok(id) => id,
        Err(msg) => return (error_doc(&msg), true),
    };
    let Some(slot) = job_registry().get(job_id) else {
        return (
            json!({
                "ok": false,
                "jobId": job_id,
                "error": format!("unknown jobId `{job_id}`"),
                "next": "Start a new sampling run with num_sample.",
            }),
            true,
        );
    };
    let rec = slot.record.lock().unwrap_or_else(PoisonError::into_inner);
    snapshot_record(&rec, None)
}

fn tool_num_job_cancel(args: &Value) -> (Value, bool) {
    let job_id = match required_str(args, "jobId") {
        Ok(id) => id,
        Err(msg) => return (error_doc(&msg), true),
    };
    let Some(slot) = job_registry().get(job_id) else {
        return (
            json!({
                "ok": false,
                "jobId": job_id,
                "error": format!("unknown jobId `{job_id}`"),
                "next": "Verify the jobId returned by num_sample.",
            }),
            true,
        );
    };
    slot.cancel_flag.store(true, Ordering::Release);
    let mut rec = slot.record.lock().unwrap_or_else(PoisonError::into_inner);
    let cancelled = if rec.state == JobState::Running {
        rec.state = JobState::Cancelled;
        rec.finished_at = Some(Instant::now());
        true
    } else {
        false
    };
    let state = rec.state.as_str();
    drop(rec);
    slot.done.notify_all();
    let next = if cancelled {
        "Cancellation recorded; start a new num_sample run with a fresh clientRequestId if needed."
    } else {
        "Job was already terminal; call num_job_status to inspect its final outcome."
    };
    (
        json!({
            "ok": true,
            "jobId": job_id,
            "state": state,
            "cancelled": cancelled,
            "next": next,
        }),
        false,
    )
}

fn tool_num_tool_search(args: &Value) -> (Value, bool) {
    let query = optional_str(args, "query").unwrap_or("").trim();
    let tier_filter = optional_str(args, "tier").unwrap_or("lazy");
    if !matches!(tier_filter, "lazy" | "eager" | "all") {
        return (error_doc("`tier` must be `lazy`, `eager`, or `all`"), true);
    }
    let tokens: Vec<String> = query
        .split_whitespace()
        .map(str::to_ascii_lowercase)
        .collect();

    let matches: Vec<Value> = TOOL_CATALOG
        .iter()
        .filter(|meta| match tier_filter {
            "lazy" => meta.tier == ToolTier::Lazy,
            "eager" => meta.tier == ToolTier::Eager,
            _ => true,
        })
        .filter(|meta| tool_matches_tokens(meta, &tokens))
        .map(|meta| {
            let mut desc = tool_descriptor(meta);
            if let Some(obj) = desc.as_object_mut() {
                let tier_name = match meta.tier {
                    ToolTier::Eager => "eager",
                    ToolTier::Lazy => "lazy",
                };
                obj.insert("tier".to_owned(), Value::String(tier_name.to_owned()));
            }
            desc
        })
        .collect();

    let total_lazy = TOOL_CATALOG
        .iter()
        .filter(|m| m.tier == ToolTier::Lazy)
        .count();
    (
        json!({
            "ok": true,
            "query": query,
            "tier": tier_filter,
            "totalLazy": total_lazy,
            "matches": matches,
            "next": "Invoke any returned tool via num_tool_call with its exact name and arguments.",
        }),
        false,
    )
}

fn tool_matches_tokens(meta: &ToolMeta, tokens: &[String]) -> bool {
    if tokens.is_empty() {
        return true;
    }
    let haystack_name = meta.name.to_ascii_lowercase();
    let haystack_desc = meta.description.to_ascii_lowercase();
    tokens.iter().all(|tok| {
        haystack_name.contains(tok)
            || haystack_desc.contains(tok)
            || meta.keywords.iter().any(|kw| kw.contains(tok.as_str()))
    })
}

fn tool_num_tool_call(plans: &mut PlanCache, args: &Value) -> (Value, bool) {
    let name = match required_str(args, "name") {
        Ok(n) => n,
        Err(msg) => return (error_doc(&msg), true),
    };
    if name == "num_tool_call" {
        return (
            error_doc("refusing recursive call to `num_tool_call`"),
            true,
        );
    }
    let target_args = args.get("arguments").unwrap_or(&Value::Null);
    if !target_args.is_null() && !target_args.is_object() {
        return (error_doc("`arguments` must be a JSON object"), true);
    }
    dispatch_tool(plans, name, target_args).unwrap_or_else(|| {
        (
            json!({
                "ok": false,
                "error": format!("unknown tool: `{name}`"),
                "next": "Run num_tool_search to discover valid tool names.",
            }),
            true,
        )
    })
}

fn tool_num_predict(args: &Value) -> (Value, bool) {
    let fit_path = match required_str(args, "fitPath") {
        Ok(p) => p,
        Err(msg) => return (error_doc(&msg), true),
    };
    let Some(newdata_val) = args.get("newdata") else {
        return (error_doc("missing required argument `newdata`"), true);
    };
    let kind = match optional_str(args, "kind") {
        None => PredictKind::Predict,
        Some(raw) => match PredictKind::parse(raw) {
            Ok(k) => k,
            Err(msg) => return (error_doc(&msg), true),
        },
    };
    let allow_new_levels = match args.get("allowNewLevels") {
        None | Some(Value::Null) => true,
        Some(Value::Bool(flag)) => *flag,
        Some(other) => {
            return (
                error_doc(&format!(
                    "expected boolean for `allowNewLevels`, got {other}"
                )),
                true,
            );
        }
    };
    let seed = match optional_u64(args, "seed") {
        Ok(s) => s.unwrap_or(42),
        Err(msg) => return (error_doc(&msg), true),
    };
    let fit = match NumFit::load(fit_path) {
        Ok(f) => f,
        Err(msg) => return (error_doc(&msg), true),
    };
    let model = match compile_text(&fit.num_source, Some(&fit.model_name), "fit") {
        Ok(m) => m,
        Err(msg) => return (error_doc(&msg), true),
    };
    let mut newdata = match PredictData::from_json_value(newdata_val, &model) {
        Ok(d) => d,
        Err(msg) => return (error_doc(&msg), true),
    };
    newdata.allow_new_levels = allow_new_levels;
    match predict_with_kind(&fit, &newdata, kind, seed) {
        Ok(pred) => {
            let next = match pred.kind {
                PredictKind::Linpred => {
                    "Use kind `epred` for response-scale expectations or `predict` for posterior predictive draws."
                }
                PredictKind::Epred => {
                    "Use kind `predict` to include observation noise, or run num_loo via num_tool_call."
                }
                PredictKind::Predict => {
                    "Compare summaries against held-out observations, or run num_loo via num_tool_call."
                }
            };
            (
                json!({
                    "ok": true,
                    "kind": pred.kind,
                    "model": pred.model_name,
                    "observed_var": pred.observed_var,
                    "n_draws": pred.n_draws,
                    "n_obs": pred.n_obs,
                    "n_seen_groups": pred.n_seen_groups,
                    "n_unseen_groups_drawn": pred.n_unseen_groups_drawn,
                    "summaries": pred.summaries,
                    "next": next,
                }),
                false,
            )
        }
        Err(msg) => (error_doc(&msg), true),
    }
}

fn loo_next_guidance(loo: &numenomics_lower::LooResult) -> &'static str {
    if loo.n_k_bad + loo.n_k_very_bad > 0 {
        "High Pareto-k observations detected (> 0.7); run num_priorsense to inspect prior-data conflict or consider a heavier-tailed likelihood."
    } else {
        "All Pareto-k values are <= 0.7; compare candidate models with num_loo_compare or check sensitivity with num_priorsense via num_tool_call."
    }
}

fn tool_num_loo(args: &Value) -> (Value, bool) {
    let fit = match load_fit_from_args(args) {
        Ok(f) => f,
        Err(msg) => return (error_doc(&msg), true),
    };
    let Some(data_val) = args.get("data") else {
        return (error_doc("missing required argument `data`"), true);
    };
    let model = match compile_text(&fit.num_source, Some(&fit.model_name), "fit") {
        Ok(m) => m,
        Err(msg) => return (error_doc(&msg), true),
    };
    let bound = match load_json_value_data(data_val, &model) {
        Ok(b) => b,
        Err(msg) => return (error_doc(&msg), true),
    };
    match compute_loo(&fit, &bound) {
        Ok(loo) => {
            let next = loo_next_guidance(&loo);
            (
                json!({
                    "ok": true,
                    "model": loo.model_name,
                    "n_draws": loo.n_draws,
                    "n_obs": loo.n_obs,
                    "elpd_loo": loo.elpd_loo,
                    "se_elpd_loo": loo.se_elpd_loo,
                    "p_loo": loo.p_loo,
                    "elpd_waic": loo.elpd_waic,
                    "p_waic": loo.p_waic,
                    "max_pareto_k": loo.max_pareto_k,
                    "n_k_good": loo.n_k_good,
                    "n_k_ok": loo.n_k_ok,
                    "n_k_bad": loo.n_k_bad,
                    "n_k_very_bad": loo.n_k_very_bad,
                    "pointwise_elpd": loo.pointwise_elpd,
                    "pointwise_pareto_k": loo.pointwise_pareto_k,
                    "next": next,
                }),
                false,
            )
        }
        Err(msg) => (error_doc(&msg), true),
    }
}

fn tool_num_loo_compare(args: &Value) -> (Value, bool) {
    let has_fits = args.get("fits").is_some_and(|v| !v.is_null());
    let has_loos = args.get("loos").is_some_and(|v| !v.is_null());
    if has_fits && has_loos {
        return (
            error_doc("pass either `fits` or `loos` to `num_loo_compare`, not both"),
            true,
        );
    }
    if !has_fits && !has_loos {
        return (
            error_doc("missing required argument `fits` (with `data`) or `loos`"),
            true,
        );
    }

    let named_loos = if let Some(loos_val) = args.get("loos").filter(|v| !v.is_null()) {
        match parse_named_loos_value(loos_val) {
            Ok(v) => v,
            Err(msg) => return (error_doc(&msg), true),
        }
    } else {
        match compute_named_loos_from_fits(args) {
            Ok(v) => v,
            Err(msg) => return (error_doc(&msg), true),
        }
    };

    match format_loo_compare(&named_loos) {
        Ok((mut doc, _)) => {
            let best_name = doc["comparison"]
                .as_array()
                .and_then(|rows| rows.first())
                .and_then(|row| row["name"].as_str())
                .unwrap_or("top model");
            let best_weight = doc["stacking_weights"]
                .get(best_name)
                .and_then(Value::as_f64)
                .unwrap_or(1.0);
            let next = format!(
                "Top model by PSIS-LOO is `{best_name}` (stacking weight {best_weight:.3}); inspect `elpd_diff` vs `se_diff` and verify sensitivity with num_priorsense."
            );
            if let Some(obj) = doc.as_object_mut() {
                obj.insert("next".to_owned(), Value::String(next));
            }
            (doc, false)
        }
        Err(msg) => (error_doc(&msg), true),
    }
}

fn compute_named_loos_from_fits(
    args: &Value,
) -> Result<Vec<(String, numenomics_lower::LooResult)>, String> {
    let entries = args
        .get("fits")
        .and_then(Value::as_array)
        .ok_or_else(|| "`fits` must be a JSON array".to_owned())?;
    if entries.is_empty() {
        return Err("`fits` must contain at least one model entry".to_owned());
    }
    let shared_data = args.get("data").filter(|v| !v.is_null());
    let mut seen_names = BTreeSet::new();
    let mut out = Vec::with_capacity(entries.len());
    for (idx, entry) in entries.iter().enumerate() {
        let obj = entry
            .as_object()
            .ok_or_else(|| format!("`fits[{idx}]` must be a JSON object"))?;
        let name = obj
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| format!("`fits[{idx}]` missing non-empty string field `name`"))?;
        if !seen_names.insert(name.to_owned()) {
            return Err(format!("duplicate model name `{name}` in `fits`"));
        }
        let fit =
            load_fit_from_args(entry).map_err(|msg| format!("`fits[{idx}]` (`{name}`): {msg}"))?;
        let data_val = obj
            .get("data")
            .filter(|v| !v.is_null())
            .or(shared_data)
            .ok_or_else(|| {
                format!(
                    "missing `data` for `fits[{idx}]` (`{name}`); pass top-level `data` or per-entry `data`"
                )
            })?;
        let model = compile_text(&fit.num_source, Some(&fit.model_name), name)?;
        let bound = load_json_value_data(data_val, &model)?;
        let loo = compute_loo(&fit, &bound)?;
        out.push((name.to_owned(), loo));
    }
    Ok(out)
}

fn tool_num_priorsense(args: &Value) -> (Value, bool) {
    let fit = match load_fit_from_args(args) {
        Ok(f) => f,
        Err(msg) => return (error_doc(&msg), true),
    };
    let Some(data_val) = args.get("data") else {
        return (error_doc("missing required argument `data`"), true);
    };
    let alpha = match parse_alpha_arg(args) {
        Ok(a) => a,
        Err(msg) => return (error_doc(&msg), true),
    };
    let model = match compile_text(&fit.num_source, Some(&fit.model_name), "fit") {
        Ok(m) => m,
        Err(msg) => return (error_doc(&msg), true),
    };
    let bound = match load_json_value_data(data_val, &model) {
        Ok(b) => b,
        Err(msg) => return (error_doc(&msg), true),
    };
    match power_scale_sensitivity(&fit, &bound, alpha) {
        Ok(ps) => {
            let has_conflict = ps
                .params
                .iter()
                .any(|p| p.diagnosis == "prior-data conflict");
            let has_weak = ps
                .params
                .iter()
                .any(|p| p.diagnosis == "weak likelihood / prior-dominated");
            let next = if has_conflict {
                "Prior-data conflict detected; inspect conflicting parameters and relax/revise priors before trusting conclusions."
            } else if has_weak {
                "One or more parameters are prior-dominated; collect more informative data or verify prior specification."
            } else {
                "No prior-data conflict detected; run num_loo via num_tool_call to inspect predictive accuracy."
            };
            (
                json!({
                    "ok": true,
                    "model": ps.model_name,
                    "n_draws": ps.n_draws,
                    "alpha": ps.alpha,
                    "prior_pareto_k_lo": ps.prior_pareto_k_lo,
                    "prior_pareto_k_hi": ps.prior_pareto_k_hi,
                    "lik_pareto_k_lo": ps.lik_pareto_k_lo,
                    "lik_pareto_k_hi": ps.lik_pareto_k_hi,
                    "params": ps.params,
                    "next": next,
                }),
                false,
            )
        }
        Err(msg) => (error_doc(&msg), true),
    }
}

fn load_fit_from_args(args: &Value) -> Result<NumFit, String> {
    if let Some(fit_path) = optional_str(args, "fitPath") {
        return NumFit::load(fit_path);
    }
    match args.get("fitJson") {
        Some(Value::String(raw)) => NumFit::from_json_str(raw),
        Some(obj @ Value::Object(_)) => {
            let raw = serde_json::to_string(obj)
                .map_err(|e| format!("failed to serialize inline `fitJson`: {e}"))?;
            NumFit::from_json_str(&raw)
        }
        Some(other) => Err(format!(
            "`fitJson` must be a JSON string or object, got {other}"
        )),
        None => Err("missing required argument `fitPath` or `fitJson`".to_owned()),
    }
}

fn parse_alpha_arg(args: &Value) -> Result<f64, String> {
    match args.get("alpha") {
        None | Some(Value::Null) => Ok(DEFAULT_POWER_SCALE_ALPHA),
        Some(val) => {
            let alpha = val
                .as_f64()
                .ok_or_else(|| format!("expected number for `alpha`, got {val}"))?;
            if !alpha.is_finite() || alpha <= 1.0 {
                return Err(format!("`alpha` must be finite and > 1.0, got {alpha}"));
            }
            Ok(alpha)
        }
    }
}

fn tool_num_sbc(args: &Value) -> (Value, bool) {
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
    let (cfg, mode) = match parse_sbc_config(args) {
        Ok(pair) => pair,
        Err(msg) => return (error_doc(&msg), true),
    };
    if mode == SbcMode::Posterior && !cfg.primed_bounds.is_empty() {
        return (
            error_doc("`primedBounds` is only supported in prior SBC mode (`mode: \"prior\"`)"),
            true,
        );
    }

    match SbcRun::new(cfg, mode).and_then(|run| run.execute(&model, &bound)) {
        Ok(report) => {
            let quantities: Vec<Value> = report
                .quantities
                .iter()
                .map(|q| {
                    json!({
                        "name": q.name,
                        "log_gamma": q.log_gamma,
                        "coverage_50": q.coverage_50,
                        "coverage_90": q.coverage_90,
                        "contraction": q.contraction,
                        "passed": q.passed,
                    })
                })
                .collect();
            let next = if report.passed {
                match report.mode {
                    SbcMode::Prior => {
                        "Prior SBC calibration passed across all tracked quantities; proceed to num_sample on observed data."
                    }
                    SbcMode::Posterior => {
                        "Posterior SBC calibration passed conditioned on observed data; proceed to num_loo, num_priorsense, or num_predict."
                    }
                }
            } else {
                "SBC flagged potential miscalibration or simulation failures; inspect low log_gamma quantities and run num_explain/num_audit."
            };
            (
                json!({
                    "ok": report.passed,
                    "mode": report.mode,
                    "model": report.model_name,
                    "model_hash": report.model_hash,
                    "orig_dim": report.orig_dim,
                    "reduced_dim": report.reduced_dim,
                    "certificates_verified": report.certificates_verified,
                    "n_sims": report.n_sims,
                    "n_failed_sims": report.n_failed_sims,
                    "total_divergences": report.total_divergences,
                    "primed_acceptance_rate": report.primed_acceptance_rate,
                    "elapsed_ms": report.elapsed_ms,
                    "min_log_gamma": report.min_log_gamma,
                    "passed": report.passed,
                    "quantities": quantities,
                    "next": next,
                }),
                false,
            )
        }
        Err(msg) => (error_doc(&msg), true),
    }
}

fn parse_sbc_config(args: &Value) -> Result<(SbcConfig, SbcMode), String> {
    let n_sims = match optional_usize(args, "sims")? {
        Some(v) if v >= 1 => v,
        Some(_) => return Err("`sims` must be >= 1".to_owned()),
        None => 24,
    };
    let n_chains = match optional_usize(args, "chains")? {
        Some(v) if v >= 1 => v,
        Some(_) => return Err("`chains` must be >= 1".to_owned()),
        None => 2,
    };
    let n_warmup = match optional_usize(args, "warmup")? {
        Some(v) if v >= 1 => v,
        Some(_) => return Err("`warmup` must be >= 1".to_owned()),
        None => 80,
    };
    let n_draws = match optional_usize(args, "draws")? {
        Some(v) if v >= 1 => v,
        Some(_) => return Err("`draws` must be >= 1".to_owned()),
        None => 80,
    };
    let seed = optional_u64(args, "seed")?.unwrap_or(42);
    let mode = match optional_str(args, "mode") {
        None => SbcMode::Prior,
        Some(raw) if raw.eq_ignore_ascii_case("prior") => SbcMode::Prior,
        Some(raw) if raw.eq_ignore_ascii_case("posterior") => SbcMode::Posterior,
        Some(other) => {
            return Err(format!(
                "`mode` must be `prior` or `posterior`, got `{other}`"
            ));
        }
    };
    let primed_bounds = match args.get("primedBounds") {
        None | Some(Value::Null) => BTreeMap::new(),
        Some(doc) => parse_primed_bounds(doc, "primedBounds")?,
    };

    Ok((
        SbcConfig {
            n_sims,
            sample: SampleConfig {
                n_chains,
                n_warmup,
                n_draws,
                seed,
            },
            primed_bounds,
            ..SbcConfig::default()
        },
        mode,
    ))
}

fn tool_num_audit(plans: &mut PlanCache, args: &Value) -> (Value, bool) {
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

    let emit_ndjson = match args.get("ndjson") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(flag)) => *flag,
        Some(other) => {
            return (
                error_doc(&format!("expected boolean for `ndjson`, got {other}")),
                true,
            );
        }
    };

    let plan = if bound.is_empty() {
        match plans.get_or_compile(&model, CompileOptions::default()) {
            Ok(plan) => plan,
            Err(err) => return (error_doc(&err.to_string()), true),
        }
    } else {
        match compile_plan_with_data(&model, CompileOptions::default(), &bound) {
            Ok(plan) => Arc::new(plan),
            Err(err) => return (error_doc(&err.to_string()), true),
        }
    };
    match audit_plan(&plan, &bound) {
        Ok(report) => {
            let passed = report.passed;
            let mut doc = match serde_json::to_value(&report) {
                Ok(doc) => doc,
                Err(e) => {
                    return (
                        error_doc(&format!("failed to serialize audit report: {e}")),
                        true,
                    );
                }
            };
            let next = if passed {
                "Certificates verified and Bayes factorization + FD gradients hold; proceed to num_sample."
            } else {
                "Audit discrepancy exceeded tolerance; inspect pass decisions with num_explain."
            };
            if let Some(obj) = doc.as_object_mut() {
                if emit_ndjson {
                    obj.insert(
                        "ndjson".to_owned(),
                        Value::String(report.receipt.to_ndjson()),
                    );
                }
                obj.insert("next".to_owned(), Value::String(next.to_owned()));
            }
            (doc, !passed)
        }
        Err(msg) => (error_doc(&msg), true),
    }
}

fn tool_num_import_stan(args: &Value) -> (Value, bool) {
    let stan_source = match required_str(args, "source") {
        Ok(s) => s,
        Err(msg) => return (error_doc(&msg), true),
    };
    let model_name = optional_str(args, "model").unwrap_or(DEFAULT_IMPORT_MODEL);
    match import_stan_json(stan_source, model_name, optional_str(args, "module")) {
        Ok(mut doc) => {
            doc["next"] = json!(
                "Imported with Evidence::Assumed; run num_explain and num_audit to verify equivalence and certificates."
            );
            (doc, false)
        }
        Err(msg) => (error_doc(&msg), true),
    }
}

fn tool_num_capabilities() -> (Value, bool) {
    let eager: Vec<&str> = TOOL_CATALOG
        .iter()
        .filter(|m| m.tier == ToolTier::Eager)
        .map(|m| m.name)
        .collect();
    let lazy: Vec<&str> = TOOL_CATALOG
        .iter()
        .filter(|m| m.tier == ToolTier::Lazy)
        .map(|m| m.name)
        .collect();
    (
        json!({
            "ok": true,
            "server": "numenomics",
            "version": env!("CARGO_PKG_VERSION"),
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "language": {
                "format": ".num",
                "ir": "ModelGraph v2",
            },
            "compiler": {
                "passes": [
                    { "pass": 0, "name": "static_check", "description": "Dim, stage, support, and N30 guard verification." },
                    { "pass": 1, "name": "normalize", "description": "Canonical ModelGraph normalization." },
                    { "pass": 1, "name": "fp_stabilize", "description": "Certified floating-point expression stabilization rewrites." },
                    { "pass": 2, "name": "sufficient_stats", "description": "Indexed observation sufficient-statistics reduction." },
                    { "pass": 3, "name": "hmm_forward_marginal", "description": "Certified exact HMM forward discrete marginalization." },
                    { "pass": 4, "name": "logquad_block_diag", "description": "Certified Gaussian 1D, MV, non-centered, and multi-obs masked BlockDiag marginalization." },
                    { "pass": 4, "name": "dense_gp", "description": "Certified dense RBF Gaussian Process marginalization with Matheron reconstruction." },
                    { "pass": 4, "name": "kronecker_gp", "description": "Certified separable 2D Kronecker GP spectral marginalization." },
                    { "pass": 4, "name": "dynamic_block", "description": "Certified dynamic sparse Gaussian block marginalization with Takahashi selected-inverse VJP." },
                    { "pass": 4, "name": "conjugate", "description": "Certified non-Gaussian conjugate marginalization (Beta-Binomial, Gamma-Poisson, Dirichlet-Multinomial)." },
                    { "pass": 5, "name": "thin_qr", "description": "Certified data-informed Stan-scaled thin-QR regression orthogonalization." },
                    { "pass": 5, "name": "helmert_collapse", "description": "Certified Helmert intercept-mean collapse with fiberwise conditional redraw." },
                    { "pass": 5, "name": "helmert_zero_mean", "description": "Certified standalone Helmert u - mean(u) dead-mean elimination with exact prior mean redraw." },
                    { "pass": 5, "name": "partial_center", "description": "Certified data-informed per-group continuous partial centering." },
                    { "pass": 5, "name": "non_center_chart", "description": "Certified automatic Gaussian non-centering chart selection." },
                    { "pass": 6, "name": "bijectors", "description": "Constrained-to-unconstrained support bijectors." }
                ],
                "optimizeRange": [0, 7],
                "certifiedByDefault": true,
            },
            "distributions": distribution_names(),
            // Source formats of `num_import_stan`, the only importer this server exposes.
            "importers": ["stan", "brms"],
            "tools": {
                "eager": eager,
                "lazy": lazy,
            },
            "limits": {
                "maxWaitTimeoutMs": MAX_WAIT_TIMEOUT_MS,
                "maxFinishedJobs": MAX_FINISHED_MCP_JOBS,
                "asyncJobsSupported": true,
                "idempotencyKey": "clientRequestId",
                "fitArtifactParam": "fitPath",
            },
            "next": "Use num_check, num_explain, and num_sample directly, or num_tool_search to discover deferred tools.",
        }),
        false,
    )
}

fn compile_inline_model(args: &Value) -> Result<Model, String> {
    let source = required_str(args, "source")?;
    let entry_model = optional_str(args, "model");
    compile_text(source, entry_model, "source")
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

#[cfg(test)]
mod tests {
    use super::*;

    const SOURCE: &str = r"
model tiny[Obs](y: real[Obs]) {
    mu ~ normal(0, 5)
    plate i in Obs {
        observe y[i] ~ normal(mu, 1)
    }
}
";

    fn request(edit: impl FnOnce(&mut SampleJobRequest)) -> SampleJobRequest {
        let mut req = SampleJobRequest {
            model: compile_text(SOURCE, None, "tiny").expect("compile"),
            num_source: SOURCE.to_owned(),
            bound: BoundData::new()
                .with_dim("Obs", 2)
                .with_reals("y", vec![0.5, -0.5]),
            config: SampleConfig {
                n_chains: 1,
                n_warmup: 10,
                n_draws: 10,
                seed: 1,
            },
            fit_path: None,
        };
        edit(&mut req);
        req
    }

    fn finished_slot(id: &str, state: JobState, at: Instant) -> Arc<JobSlot> {
        Arc::new(JobSlot {
            record: Mutex::new(JobRecord {
                id: id.to_owned(),
                model: "tiny".to_owned(),
                state,
                result: None,
                error: None,
                fit_path: None,
                fit_bytes: None,
                started_at: at,
                finished_at: state.is_terminal().then_some(at),
            }),
            done: Condvar::new(),
            cancel_flag: AtomicBool::new(false),
        })
    }

    #[test]
    fn fingerprint_covers_every_outcome_parameter() {
        let base = request(|_| {}).fingerprint();
        assert_eq!(base, request(|_| {}).fingerprint());
        let variants = [
            request(|r| r.num_source.push(' ')),
            request(|r| r.model.name.push('x')),
            request(|r| r.bound.reals.get_mut("y").expect("y")[1] = -0.25),
            request(|r| {
                r.bound.dim_sizes.insert("Extra".to_owned(), 2);
            }),
            request(|r| {
                r.bound.ints.insert("g".to_owned(), vec![0, 1]);
            }),
            request(|r| r.config.n_chains = 2),
            request(|r| r.config.n_warmup = 11),
            request(|r| r.config.n_draws = 11),
            request(|r| r.config.seed = 2),
            request(|r| r.fit_path = Some("fit.json".to_owned())),
        ];
        for (i, variant) in variants.iter().enumerate() {
            assert_ne!(base, variant.fingerprint(), "variant {i} not covered");
        }
    }

    #[test]
    fn reused_request_id_with_another_request_is_an_error() {
        let registry = JobRegistry::new();
        let key = || Some("key".to_owned());
        let (first, dedup) = registry
            .submit_or_get(key(), request(|_| {}))
            .expect("first");
        assert!(!dedup);
        let (again, dedup) = registry
            .submit_or_get(key(), request(|_| {}))
            .expect("same request");
        assert!(dedup && Arc::ptr_eq(&first, &again));

        let err = registry
            .submit_or_get(key(), request(|r| r.config.seed = 2))
            .err()
            .expect("a different seed must not return the stale job");
        assert!(err.contains("clientRequestId `key`"), "{err}");
        let (other, dedup) = registry
            .submit_or_get(Some("key-2".to_owned()), request(|r| r.config.seed = 2))
            .expect("fresh key");
        assert!(!dedup && !Arc::ptr_eq(&first, &other));
        for slot in [&first, &other] {
            wait_for_job(slot, MAX_WAIT_TIMEOUT_MS);
        }
    }

    #[test]
    fn loo_next_guidance_warns_when_only_very_bad_pareto_k_present() {
        let mut loo = numenomics_lower::LooResult {
            model_name: "outlier".to_owned(),
            n_draws: 100,
            n_obs: 10,
            elpd_loo: -20.0,
            se_elpd_loo: 2.0,
            p_loo: 1.5,
            elpd_waic: -20.0,
            p_waic: 1.5,
            max_pareto_k: 1.35,
            n_k_good: 9,
            n_k_ok: 0,
            n_k_bad: 0,
            n_k_very_bad: 1,
            pointwise_elpd: vec![-2.0; 10],
            pointwise_pareto_k: vec![0.1; 10],
        };
        assert!(
            loo_next_guidance(&loo).contains("High Pareto-k"),
            "must warn when n_k_very_bad > 0 even if n_k_bad == 0"
        );
        loo.n_k_very_bad = 0;
        loo.n_k_good = 10;
        assert!(loo_next_guidance(&loo).contains("<= 0.7"));
    }

    #[test]
    fn eviction_drops_oldest_finished_jobs_and_keeps_running_ones() {
        let registry = JobRegistry::new();
        let mut inner = registry.inner.lock().expect("lock");
        let start = Instant::now();
        let total = MAX_FINISHED_MCP_JOBS + 5;
        for i in 0..total {
            // Even the very first job is still running; the rest finished in order.
            let state = match i {
                0 => JobState::Running,
                i if i % 3 == 0 => JobState::Failed,
                i if i % 3 == 1 => JobState::Cancelled,
                _ => JobState::Completed,
            };
            let id = format!("job-{i}");
            let at = start + Duration::from_millis(i as u64);
            inner.jobs.insert(id.clone(), finished_slot(&id, state, at));
            inner.by_request_id.insert(
                format!("req-{i}"),
                IdempotencyEntry {
                    fingerprint: ContentHash::default(),
                    job_id: id,
                },
            );
        }
        inner.evict_finished();

        assert_eq!(inner.jobs.len(), MAX_FINISHED_MCP_JOBS + 1);
        assert_eq!(inner.by_request_id.len(), inner.jobs.len());
        assert!(inner.jobs.contains_key("job-0"), "running job evicted");
        for i in 1..total {
            let kept = i >= total - MAX_FINISHED_MCP_JOBS;
            assert_eq!(inner.jobs.contains_key(&format!("job-{i}")), kept, "{i}");
            assert_eq!(
                inner.by_request_id.contains_key(&format!("req-{i}")),
                kept,
                "{i}"
            );
        }
    }
}

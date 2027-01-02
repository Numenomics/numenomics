//! Additive C-ABI PPL JSON-in / JSON-out entry points (`bindings/numenomics-ffi/src/ppl.rs`).
//!
//! Strictly matches `bindings/numenomics-ffi/include/numenomics_ppl.h`.
//!
//! Zero duplicated math: every entry point delegates directly to `numenomics-syntax`,
//! `numenomics-passes`, `numenomics-lower`, `numenomics-ref`, and `numenomics-stan-import`.
//! Every `extern "C"` boundary is guarded by `catch_unwind` so Rust panics never unwind
//! into foreign runtimes.

use std::collections::{BTreeMap, VecDeque};
use std::ffi::{CStr, CString, c_char, c_int};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;
use std::time::Instant;

use numenomics_lower::{
    InferenceMode, LooResult, NumFit, PosteriorSbcConfig, PplLaplaceOptions, PplOptimizeOptions,
    PplPathfinderOptions, PredictData, PredictKind, SampleConfig, SampleOptions, SbcConfig,
    SbcMode, TargetEssConfig, TargetEssExtensionMode, TargetEssTopologyPreference, attach_emits,
    audit_plan, compute_loo, laplace_posterior, loo_compare, normalize_explain_dim_header,
    optimize_posterior, parse_bound_data_str, parse_named_loos_str, pathfinder_posterior,
    power_scale_sensitivity, predict_with_kind, replay_plan_certificates, run_posterior_sbc,
    run_sbc, sample_reduced_posterior_with_options, stacking_weights, try_count_reduced_coords,
    try_count_state_coords,
};
use numenomics_model::{DecisionStatus, Model, Outcome, Support, VarKind};
use numenomics_passes::{
    BoundData, CompileOptions, CompiledPlan, ReducedPosterior, compile_plan_for_data,
};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_stan_import::import_stan;
use numenomics_syntax::{CompileError, ModuleRegistry, compile_source, format_source};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::{
    NUMENOMICS_ERR_INVALID_ARG, NUMENOMICS_ERR_NULL_POINTER, NUMENOMICS_ERR_ORACLE_EVAL,
    NUMENOMICS_ERR_PANIC, NUMENOMICS_OK, NumenomicsError, clear_out_err, write_error,
};

/// Current C-ABI version for the `numenomics_ppl_*` JSON interface.
pub const NUMENOMICS_PPL_ABI_VERSION: u32 = 1;

// ============================================================================
// C-String & Out-Pointer Helpers
// ============================================================================

fn clear_out_json(out_json: *mut *mut c_char) {
    if !out_json.is_null() {
        // SAFETY: `out_json` was verified non-null and is writable per C-ABI contract.
        unsafe {
            *out_json = ptr::null_mut();
        }
    }
}

unsafe fn read_required_str<'a>(
    ptr: *const c_char,
    label: &str,
) -> Result<&'a str, (c_int, String)> {
    if ptr.is_null() {
        return Err((
            NUMENOMICS_ERR_NULL_POINTER,
            format!("required C string `{label}` is null"),
        ));
    }
    // SAFETY: Caller guarantees `ptr` is a valid non-null NUL-terminated C string.
    unsafe { CStr::from_ptr(ptr) }.to_str().map_err(|e| {
        (
            NUMENOMICS_ERR_INVALID_ARG,
            format!("invalid UTF-8 in `{label}`: {e}"),
        )
    })
}

unsafe fn read_optional_str<'a>(
    ptr: *const c_char,
    label: &str,
) -> Result<Option<&'a str>, (c_int, String)> {
    if ptr.is_null() {
        return Ok(None);
    }
    // SAFETY: Caller guarantees non-null `ptr` is a valid NUL-terminated C string.
    let s = unsafe { CStr::from_ptr(ptr) }.to_str().map_err(|e| {
        (
            NUMENOMICS_ERR_INVALID_ARG,
            format!("invalid UTF-8 in `{label}`: {e}"),
        )
    })?;
    Ok(Some(s))
}

fn write_raw_json_string(
    s: String,
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    if out_json.is_null() {
        return write_error(
            out_err,
            NUMENOMICS_ERR_NULL_POINTER,
            "required `out_json` pointer is null",
        );
    }
    let Ok(cstr) = CString::new(s) else {
        return write_error(
            out_err,
            NUMENOMICS_ERR_INVALID_ARG,
            "serialized JSON contains interior NUL byte",
        );
    };
    // SAFETY: `out_json` is non-null and writable; caller owns returned pointer until `numenomics_ppl_string_free`.
    unsafe {
        *out_json = cstr.into_raw();
    }
    NUMENOMICS_OK
}

// ============================================================================
// JSON Data & Parameter Parsing
// ============================================================================

fn flatten_json_reals(val: &Value, key: &str, out: &mut Vec<f64>) -> Result<(), String> {
    match val {
        Value::Number(n) => {
            let f = n
                .as_f64()
                .ok_or_else(|| format!("expected finite number for `{key}`"))?;
            if !f.is_finite() {
                return Err(format!("non-finite number for `{key}`"));
            }
            out.push(f);
            Ok(())
        }
        Value::Array(arr) => {
            for elem in arr {
                flatten_json_reals(elem, key, out)?;
            }
            Ok(())
        }
        other => Err(format!(
            "expected number or array of numbers for `{key}`, got {other}"
        )),
    }
}

fn flatten_json_ints(val: &Value, key: &str, out: &mut Vec<i64>) -> Result<(), String> {
    match val {
        Value::Number(n) => {
            let i = n
                .as_i64()
                .ok_or_else(|| format!("expected integer for `{key}`"))?;
            out.push(i);
            Ok(())
        }
        Value::Bool(b) => {
            out.push(i64::from(*b));
            Ok(())
        }
        Value::Array(arr) => {
            for elem in arr {
                flatten_json_ints(elem, key, out)?;
            }
            Ok(())
        }
        other => Err(format!(
            "expected integer/bool or array for `{key}`, got {other}"
        )),
    }
}

fn normalized_explain_text(plan: &CompiledPlan, bound: &BoundData) -> String {
    let orig_dim =
        try_count_state_coords(&plan.pre_density.state_vars, &plan.model, &bound.dim_sizes);
    let reduced_dim = try_count_reduced_coords(plan, &bound.dim_sizes);
    normalize_explain_dim_header(&plan.explain(&bound.dim_sizes), orig_dim, reduced_dim)
}

fn parse_bound_data(data_json: &str, model: &Model) -> Result<BoundData, String> {
    let trimmed = data_json.trim();
    if trimmed.is_empty() {
        return Ok(BoundData::new());
    }
    parse_bound_data_str(trimmed, model)
}

fn parse_primed_bounds(json: &str) -> Result<BTreeMap<String, (f64, f64)>, String> {
    let mut bounds = BTreeMap::new();
    let trimmed = json.trim();
    if trimmed.is_empty() || trimmed == "null" {
        return Ok(bounds);
    }
    let val: Value =
        serde_json::from_str(trimmed).map_err(|e| format!("invalid primed_bounds JSON: {e}"))?;
    if val.is_null() {
        return Ok(bounds);
    }
    let obj = val.as_object().ok_or_else(|| {
        "primed_bounds JSON must be an object mapping param -> [lo, hi]".to_owned()
    })?;
    for (param, entry) in obj {
        let arr = entry
            .as_array()
            .ok_or_else(|| format!("primed_bounds.{param} must be a 2-element array [lo, hi]"))?;
        if arr.len() != 2 {
            return Err(format!(
                "primed_bounds.{param} must have exactly 2 elements [lo, hi], got {}",
                arr.len()
            ));
        }
        let lo = arr[0]
            .as_f64()
            .ok_or_else(|| format!("primed_bounds.{param}[0] must be a finite number"))?;
        let hi = arr[1]
            .as_f64()
            .ok_or_else(|| format!("primed_bounds.{param}[1] must be a finite number"))?;
        if !(lo.is_finite() && hi.is_finite() && lo < hi) {
            return Err(format!(
                "primed_bounds.{param} must be finite with lo < hi, got [{lo}, {hi}]"
            ));
        }
        bounds.insert(param.clone(), (lo, hi));
    }
    Ok(bounds)
}

fn parse_param_env(params_json: &str, model: &Model) -> Result<ParamEnv, String> {
    let trimmed = params_json.trim();
    if trimmed.is_empty() {
        return Ok(ParamEnv::new());
    }
    let val: Value =
        serde_json::from_str(trimmed).map_err(|e| format!("invalid params JSON: {e}"))?;
    let obj = val
        .as_object()
        .ok_or_else(|| "JSON params root must be an object".to_owned())?;
    let mut env = ParamEnv::new();

    for (key, item) in obj {
        let is_finite_discrete = model
            .var_by_name(key)
            .is_some_and(|v| matches!(v.ty.support, Support::Finite(_)));

        if is_finite_discrete {
            let mut ints = Vec::new();
            flatten_json_ints(item, key, &mut ints)?;
            let mut idxs = Vec::with_capacity(ints.len());
            for v in ints {
                let u = usize::try_from(v).map_err(|_| {
                    format!("expected non-negative discrete index for `{key}`, got {v}")
                })?;
                idxs.push(u);
            }
            env.discrete.insert(key.clone(), idxs);
        } else {
            let mut reals = Vec::new();
            flatten_json_reals(item, key, &mut reals)?;
            env.reals.insert(key.clone(), reals);
        }
    }
    Ok(env)
}

fn bound_to_data_env(bound: BoundData) -> DataEnv {
    DataEnv {
        dim_sizes: bound.dim_sizes,
        reals: bound.reals,
        ints: bound.ints,
    }
}

fn compile_error_json(err: &CompileError) -> Value {
    let (stage, diagnostics) = match err {
        CompileError::Parse(e) => (
            "parse",
            vec![json!({ "kind": "ParseError", "message": e.to_string() })],
        ),
        CompileError::Lower(e) => (
            "lower",
            vec![json!({ "kind": "LowerError", "message": e.to_string() })],
        ),
        CompileError::Check(errs) => {
            let diags = errs
                .iter()
                .map(|e| {
                    let mut entry = json!({
                        "kind": e.kind.to_string(),
                        "span": e.span.to_string(),
                        "message": e.message,
                    });
                    if let (Some(cx_raw), Some(obj)) =
                        (&e.counterexample_json, entry.as_object_mut())
                        && let Ok(cx_val) = serde_json::from_str::<Value>(cx_raw)
                        && let Some(cx_obj) = cx_val.as_object()
                    {
                        for (k, v) in cx_obj {
                            if k != "status" {
                                obj.insert(k.clone(), v.clone());
                            }
                        }
                    }
                    entry
                })
                .collect();
            ("check", diags)
        }
    };
    json!({ "ok": false, "stage": stage, "diagnostics": diagnostics })
}

// ============================================================================
// Exported C-ABI PPL Functions
// ============================================================================

/// Free a NUL-terminated UTF-8 JSON string returned by any `numenomics_ppl_*` function.
/// Passing `NULL` is a safe no-op.
///
/// # Safety
/// `s` must be null or a pointer previously returned via `out_json` by a `numenomics_ppl_*`
/// function and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_ppl_string_free(s: *mut c_char) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !s.is_null() {
            // SAFETY: `s` was allocated via `CString::into_raw` in `write_raw_json_string`.
            unsafe {
                drop(CString::from_raw(s));
            }
        }
    }));
}

/// Parse, lower, and Pass-0 statically validate a `.num` source string, returning JSON.
///
/// # Safety
/// - `source` must be a valid non-null NUL-terminated UTF-8 C string.
/// - `model_name` must be null or a valid NUL-terminated UTF-8 C string.
/// - `out_json` must be a valid non-null writable pointer.
/// - `out_err` must be null or a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_ppl_check(
    source: *const c_char,
    model_name: *const c_char,
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    clear_out_json(out_json);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if out_json.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "required `out_json` pointer is null in numenomics_ppl_check",
            );
        }
        // SAFETY: Caller passes valid NUL-terminated C strings per header contract.
        let src = match unsafe { read_required_str(source, "source") } {
            Ok(s) => s,
            Err((code, msg)) => return write_error(out_err, code, msg),
        };
        // SAFETY: `model_name` is nullable or valid NUL-terminated UTF-8.
        let model = match unsafe { read_optional_str(model_name, "model_name") } {
            Ok(m) => m,
            Err((code, msg)) => return write_error(out_err, code, msg),
        };

        let doc = match compile_source(src, &ModuleRegistry::new(), model) {
            Ok(m) => {
                let hash = m.content_hash().to_hex();
                let param_count = m.vars.iter().filter(|v| v.kind == VarKind::Param).count();
                let data_count = m.vars.iter().filter(|v| v.kind == VarKind::Data).count();
                let det_count = m
                    .vars
                    .iter()
                    .filter(|v| v.kind == VarKind::Deterministic)
                    .count();
                let dims: Vec<&str> = m.dims.iter().map(|d| d.name.as_str()).collect();
                json!({
                    "ok": true,
                    "model": m.name,
                    "module": m.module,
                    "hash": hash,
                    "model_hash": hash,
                    "dims": dims,
                    "data_vars": data_count,
                    "params": param_count,
                    "deterministics": det_count,
                    "factors": m.factors.len(),
                    "emits": m.emits.len(),
                })
            }
            Err(err) => compile_error_json(&err),
        };

        match serde_json::to_string(&doc) {
            Ok(s) => write_raw_json_string(s, out_json, out_err),
            Err(e) => write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        }
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_ppl_check",
        )
    })
}

/// Compile a `.num` model, replay all rewrite certificates, and return the `explain()` JSON report.
///
/// # Safety
/// - `source` must be a valid non-null NUL-terminated UTF-8 C string.
/// - `data_json` and `model_name` must be null or valid NUL-terminated UTF-8 C strings.
/// - `out_json` must be a valid non-null writable pointer.
/// - `out_err` must be null or a valid writable pointer.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_lines)]
pub unsafe extern "C" fn numenomics_ppl_explain(
    source: *const c_char,
    data_json: *const c_char,
    model_name: *const c_char,
    optimize: u8,
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    clear_out_json(out_json);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if out_json.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "required `out_json` pointer is null in numenomics_ppl_explain",
            );
        }
        if optimize > 7 {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                format!("`optimize` level must be in 0..=7, got {optimize}"),
            );
        }
        // SAFETY: Caller passes valid NUL-terminated C strings per header contract.
        let src = match unsafe { read_required_str(source, "source") } {
            Ok(s) => s,
            Err((code, msg)) => return write_error(out_err, code, msg),
        };
        // SAFETY: `data_json` is nullable or valid NUL-terminated UTF-8.
        let data_str = match unsafe { read_optional_str(data_json, "data_json") } {
            Ok(s) => s.unwrap_or("{}"),
            Err((code, msg)) => return write_error(out_err, code, msg),
        };
        // SAFETY: `model_name` is nullable or valid NUL-terminated UTF-8.
        let model = match unsafe { read_optional_str(model_name, "model_name") } {
            Ok(m) => m,
            Err((code, msg)) => return write_error(out_err, code, msg),
        };

        let m = match compile_source(src, &ModuleRegistry::new(), model) {
            Ok(m) => m,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        };
        let bound = match parse_bound_data(data_str, &m) {
            Ok(b) => b,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e),
        };
        let dim_sizes = &bound.dim_sizes;
        let t0 = Instant::now();
        let plan = match compile_plan_for_data(
            &m,
            CompileOptions {
                optimize,
                certified: true,
                ..CompileOptions::default()
            },
            Some(&bound),
        ) {
            Ok(p) => p,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_ORACLE_EVAL, e.to_string()),
        };
        let compile_us = u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);
        let (certs, _) = match replay_plan_certificates(&plan) {
            Ok(c) => c,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_ORACLE_EVAL, e),
        };
        let orig_dim = try_count_state_coords(&plan.pre_density.state_vars, &plan.model, dim_sizes);
        let reduced_dim = try_count_reduced_coords(&plan, dim_sizes);
        let explain_text =
            normalize_explain_dim_header(&plan.explain(dim_sizes), orig_dim, reduced_dim);

        let mut cert_digests: BTreeMap<(u8, String), VecDeque<String>> = BTreeMap::new();
        for step in plan.certificate_steps() {
            cert_digests
                .entry((step.pass, step.certificate.rule_id.clone()))
                .or_default()
                .push_back(step.certificate.digest.to_hex());
        }
        let decisions: Vec<Value> = plan
            .decisions
            .iter()
            .map(|d| {
                let status = match d.status {
                    DecisionStatus::Fired => "fired",
                    DecisionStatus::Refused => "refused",
                    DecisionStatus::Skipped => "skipped",
                };
                let rule_str = d.rule.to_string();
                let cert_digest = if d.status == DecisionStatus::Fired {
                    cert_digests
                        .get_mut(&(d.pass, rule_str.clone()))
                        .and_then(VecDeque::pop_front)
                } else {
                    None
                };
                json!({
                    "pass": d.pass,
                    "rule": rule_str,
                    "status": status,
                    "reason": d.reason,
                    "predicted_cost": d.predicted_cost,
                    "certificate_digest": cert_digest,
                })
            })
            .collect();

        let doc = json!({
            "model": m.name,
            "optimize": optimize,
            "model_hash": plan.model_hash.to_hex(),
            "orig_dim": orig_dim,
            "reduced_dim": reduced_dim,
            "compile_us": compile_us,
            "certificates_verified": certs.len(),
            "explain": explain_text,
            "decisions": decisions,
        });
        match serde_json::to_string(&doc) {
            Ok(s) => write_raw_json_string(s, out_json, out_err),
            Err(e) => write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        }
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_ppl_explain",
        )
    })
}

/// Replay rewrite certificates and run the differential Bayes-factorization audit
/// via `numenomics_lower::audit_plan`.
///
/// # Safety
/// - `source` must be a valid non-null NUL-terminated UTF-8 C string.
/// - `data_json` and `model_name` must be null or valid NUL-terminated UTF-8 C strings.
/// - `out_json` must be a valid non-null writable pointer.
/// - `out_err` must be null or a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_ppl_audit(
    source: *const c_char,
    data_json: *const c_char,
    model_name: *const c_char,
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    clear_out_json(out_json);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if out_json.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "required `out_json` pointer is null in numenomics_ppl_audit",
            );
        }
        // SAFETY: Caller passes valid NUL-terminated C strings per header contract.
        let src = match unsafe { read_required_str(source, "source") } {
            Ok(s) => s,
            Err((code, msg)) => return write_error(out_err, code, msg),
        };
        // SAFETY: `data_json` is nullable or valid NUL-terminated UTF-8.
        let data_str = match unsafe { read_optional_str(data_json, "data_json") } {
            Ok(s) => s.unwrap_or("{}"),
            Err((code, msg)) => return write_error(out_err, code, msg),
        };
        // SAFETY: `model_name` is nullable or valid NUL-terminated UTF-8.
        let model = match unsafe { read_optional_str(model_name, "model_name") } {
            Ok(m) => m,
            Err((code, msg)) => return write_error(out_err, code, msg),
        };

        let m = match compile_source(src, &ModuleRegistry::new(), model) {
            Ok(m) => m,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        };
        let bound = match parse_bound_data(data_str, &m) {
            Ok(b) => b,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e),
        };
        let plan = match compile_plan_for_data(&m, CompileOptions::default(), Some(&bound)) {
            Ok(p) => p,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_ORACLE_EVAL, e.to_string()),
        };
        let report = match audit_plan(&plan, &bound) {
            Ok(r) => r,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_ORACLE_EVAL, e),
        };
        match serde_json::to_string(&report) {
            Ok(s) => write_raw_json_string(s, out_json, out_err),
            Err(e) => write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        }
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_ppl_audit",
        )
    })
}

/// Compile, certify, and sample a `.num` model via the default Cascade engine,
/// returning a serialized `numfit/v1` JSON artifact.
///
/// # Safety
/// - `source` must be a valid non-null NUL-terminated UTF-8 C string.
/// - `data_json` and `model_name` must be null or valid NUL-terminated UTF-8 C strings.
/// - `out_json` must be a valid non-null writable pointer.
/// - `out_err` must be null or a valid writable pointer.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn numenomics_ppl_sample(
    source: *const c_char,
    data_json: *const c_char,
    model_name: *const c_char,
    chains: usize,
    warmup: usize,
    draws: usize,
    seed: u64,
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    // SAFETY: Caller upholds all pointer contracts; `ptr::null()` selects default `"cascade"` mode.
    unsafe {
        numenomics_ppl_sample_with_mode(
            source,
            data_json,
            model_name,
            ptr::null(),
            chains,
            warmup,
            draws,
            seed,
            out_json,
            out_err,
        )
    }
}

/// Strict JSON options payload accepted in `mode` by [`numenomics_ppl_sample_with_mode`].
/// Unknown or misspelled fields are rejected fail-closed (`deny_unknown_fields`).
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PplSampleJsonOptions {
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    target_ess: Option<u64>,
    #[serde(default)]
    target_ess_mode: Option<String>,
    #[serde(default)]
    topology: Option<String>,
}

fn parse_ppl_sample_mode_and_options(
    mode_str: &str,
    draws: usize,
) -> Result<(InferenceMode, Option<u64>, Option<TargetEssConfig>), String> {
    let (inf_mode, target_ess, target_ess_config) = if mode_str.trim_start().starts_with('{') {
        let opts: PplSampleJsonOptions = serde_json::from_str(mode_str)
            .map_err(|e| format!("invalid JSON options in `mode`: {e}"))?;
        let parsed_mode = InferenceMode::parse(opts.mode.as_deref().unwrap_or("cascade"))?;
        let te_mode = opts
            .target_ess_mode
            .as_deref()
            .map(TargetEssExtensionMode::parse_flexible)
            .transpose()?;
        let te_topo = opts
            .topology
            .as_deref()
            .map(TargetEssTopologyPreference::parse_flexible)
            .transpose()?;
        let te_cfg = if opts.target_ess.is_some() || te_mode.is_some() || te_topo.is_some() {
            let mut cfg = TargetEssConfig::with_target_ess(opts.target_ess.unwrap_or(400));
            if let Some(m) = te_mode {
                cfg.extension_mode = m;
            }
            if let Some(t) = te_topo {
                cfg.topology = t;
            }
            cfg.validate()?;
            Some(cfg)
        } else {
            None
        };
        (parsed_mode, opts.target_ess, te_cfg)
    } else {
        let parsed_mode = InferenceMode::parse(mode_str)?;
        (parsed_mode, None, None)
    };

    if target_ess_config.is_some() && inf_mode != InferenceMode::Cascade {
        return Err(format!(
            "`target_ess` is only supported with `cascade` mode (got `{}`)",
            inf_mode.as_str()
        ));
    }
    if target_ess_config.is_none() && draws == 0 {
        return Err("`draws` must be >= 1 in numenomics_ppl_sample".to_owned());
    }

    Ok((inf_mode, target_ess, target_ess_config))
}

/// Compile, certify, and run inference on a `.num` model under an explicit mode
/// (`"cascade"` [default], `"nuts"`, `"pathfinder"`, `"laplace"`, or `"optimize"`),
/// returning a serialized `numfit/v1` JSON artifact.
///
/// # Safety
/// - `source` must be a valid non-null NUL-terminated UTF-8 C string.
/// - `data_json`, `model_name`, and `mode` must be null or valid NUL-terminated UTF-8 C strings.
/// - `out_json` must be a valid non-null writable pointer.
/// - `out_err` must be null or a valid writable pointer.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub unsafe extern "C" fn numenomics_ppl_sample_with_mode(
    source: *const c_char,
    data_json: *const c_char,
    model_name: *const c_char,
    mode: *const c_char,
    chains: usize,
    warmup: usize,
    draws: usize,
    seed: u64,
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    clear_out_json(out_json);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if out_json.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "required `out_json` pointer is null in numenomics_ppl_sample_with_mode",
            );
        }
        if chains == 0 {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "`chains` must be >= 1 in numenomics_ppl_sample",
            );
        }
        // SAFETY: Caller passes valid NUL-terminated C strings per header contract.
        let src = match unsafe { read_required_str(source, "source") } {
            Ok(s) => s,
            Err((code, msg)) => return write_error(out_err, code, msg),
        };
        // SAFETY: `data_json` is nullable or valid NUL-terminated UTF-8.
        let data_str = match unsafe { read_optional_str(data_json, "data_json") } {
            Ok(s) => s.unwrap_or("{}"),
            Err((code, msg)) => return write_error(out_err, code, msg),
        };
        // SAFETY: `model_name` is nullable or valid NUL-terminated UTF-8.
        let model = match unsafe { read_optional_str(model_name, "model_name") } {
            Ok(m) => m,
            Err((code, msg)) => return write_error(out_err, code, msg),
        };
        // SAFETY: `mode` is nullable or valid NUL-terminated UTF-8.
        let mode_str = match unsafe { read_optional_str(mode, "mode") } {
            Ok(m) => m.unwrap_or("cascade"),
            Err((code, msg)) => return write_error(out_err, code, msg),
        };
        let (inf_mode, target_ess, target_ess_config) =
            match parse_ppl_sample_mode_and_options(mode_str, draws) {
                Ok(parsed) => parsed,
                Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e),
            };

        let canonical = match format_source(src) {
            Ok(c) => c,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        };
        let m = match compile_source(&canonical, &ModuleRegistry::new(), model) {
            Ok(m) => m,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        };
        let bound = match parse_bound_data(data_str, &m) {
            Ok(b) => b,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e),
        };
        let plan = match compile_plan_for_data(&m, CompileOptions::default(), Some(&bound)) {
            Ok(p) => p,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_ORACLE_EVAL, e.to_string()),
        };
        let (certs, _) = match replay_plan_certificates(&plan) {
            Ok(c) => c,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_ORACLE_EVAL, e),
        };
        let explain_text = normalized_explain_text(&plan, &bound);
        let model_hash = plan.model_hash.to_hex();
        let dim_sizes = bound.dim_sizes.clone();
        let posterior = match ReducedPosterior::bind(plan, &bound) {
            Ok(p) => p,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e),
        };
        let sample_opts = SampleOptions {
            n_chains: chains,
            n_warmup: warmup,
            n_draws: draws,
            seed,
            mode: inf_mode,
            target_ess,
            target_ess_config,
        };
        let (mut output, meta) = match sample_reduced_posterior_with_options(
            &posterior,
            Some(&bound),
            &sample_opts,
            &m.name,
        ) {
            Ok(pair) => pair,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_ORACLE_EVAL, e),
        };
        let base_cfg = sample_opts.to_sample_config();
        let effective_cfg = meta.effective_sample_config(&base_cfg);
        if let Err(e) = attach_emits(&m, &bound, &effective_cfg, &mut output) {
            return write_error(out_err, NUMENOMICS_ERR_ORACLE_EVAL, e);
        }
        let fit = match NumFit::from_sample_result(
            m.name,
            model_hash,
            canonical,
            dim_sizes,
            explain_text,
            certs.len(),
            &effective_cfg,
            &output,
        ) {
            Ok(f) => f.with_engine_meta(&meta),
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_ORACLE_EVAL, e),
        };
        match fit.to_json_string() {
            Ok(s) => write_raw_json_string(s, out_json, out_err),
            Err(e) => write_error(out_err, NUMENOMICS_ERR_ORACLE_EVAL, e),
        }
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_ppl_sample_with_mode",
        )
    })
}

/// Compute an L-BFGS MAP (`jacobian != 0`) or constrained penalized-MLE (`jacobian == 0`)
/// point estimate over a `.num` model, returning serialized `OptimizeResult` JSON.
///
/// # Safety
/// - `source` must be a valid non-null NUL-terminated UTF-8 C string.
/// - `data_json` and `model_name` must be null or valid NUL-terminated UTF-8 C strings.
/// - `out_json` must be a valid non-null writable pointer.
/// - `out_err` must be null or a valid writable pointer.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn numenomics_ppl_optimize(
    source: *const c_char,
    data_json: *const c_char,
    model_name: *const c_char,
    jacobian: c_int,
    max_iters: usize,
    grad_tol: f64,
    seed: u64,
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    clear_out_json(out_json);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if out_json.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "required `out_json` pointer is null in numenomics_ppl_optimize",
            );
        }
        // SAFETY: Caller passes valid NUL-terminated C strings per header contract.
        let src = match unsafe { read_required_str(source, "source") } {
            Ok(s) => s,
            Err((code, msg)) => return write_error(out_err, code, msg),
        };
        // SAFETY: `data_json` is nullable or valid NUL-terminated UTF-8.
        let data_str = match unsafe { read_optional_str(data_json, "data_json") } {
            Ok(s) => s.unwrap_or("{}"),
            Err((code, msg)) => return write_error(out_err, code, msg),
        };
        // SAFETY: `model_name` is nullable or valid NUL-terminated UTF-8.
        let model = match unsafe { read_optional_str(model_name, "model_name") } {
            Ok(m) => m,
            Err((code, msg)) => return write_error(out_err, code, msg),
        };

        let canonical = match format_source(src) {
            Ok(c) => c,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        };
        let m = match compile_source(&canonical, &ModuleRegistry::new(), model) {
            Ok(m) => m,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        };
        let bound = match parse_bound_data(data_str, &m) {
            Ok(b) => b,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e),
        };
        let plan = match compile_plan_for_data(&m, CompileOptions::default(), Some(&bound)) {
            Ok(p) => p,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_ORACLE_EVAL, e.to_string()),
        };
        let (certs, _) = match replay_plan_certificates(&plan) {
            Ok(c) => c,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_ORACLE_EVAL, e),
        };
        let posterior = match ReducedPosterior::bind(plan, &bound) {
            Ok(p) => p,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e),
        };
        let defaults = PplOptimizeOptions::default();
        let opts = PplOptimizeOptions {
            jacobian: jacobian != 0,
            max_iters: if max_iters == 0 {
                defaults.max_iters
            } else {
                max_iters
            },
            grad_tol: if grad_tol.is_finite() && grad_tol > 0.0 {
                grad_tol
            } else {
                defaults.grad_tol
            },
            seed,
        };
        let out = match optimize_posterior(&m, &posterior, &bound, certs.len(), &opts) {
            Ok(o) => o,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_ORACLE_EVAL, e),
        };
        match serde_json::to_string(&out) {
            Ok(s) => write_raw_json_string(s, out_json, out_err),
            Err(e) => write_error(out_err, NUMENOMICS_ERR_ORACLE_EVAL, e.to_string()),
        }
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_ppl_optimize",
        )
    })
}

/// Compute a Laplace Gaussian approximation at the MAP mode over a `.num` model
/// (unconditionally including the Pass 6 support bijector log-Jacobian), returning a
/// serialized `numfit/v1` JSON artifact with `log_det_cov`, `hessian_method`,
/// `hessian_regularized`, and (when normalization provenance is `Exact`, optimization
/// converged, and `-H(q*)` is unregularized strictly SPD) `laplace_log_z`.
///
/// # Safety
/// - `source` must be a valid non-null NUL-terminated UTF-8 C string.
/// - `data_json` and `model_name` must be null or valid NUL-terminated UTF-8 C strings.
/// - `out_json` must be a valid non-null writable pointer.
/// - `out_err` must be null or a valid writable pointer.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn numenomics_ppl_laplace(
    source: *const c_char,
    data_json: *const c_char,
    model_name: *const c_char,
    draws: usize,
    max_iters: usize,
    grad_tol: f64,
    seed: u64,
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    clear_out_json(out_json);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if out_json.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "required `out_json` pointer is null in numenomics_ppl_laplace",
            );
        }
        if draws == 0 {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "`draws` must be >= 1 in numenomics_ppl_laplace",
            );
        }
        // SAFETY: Caller passes valid NUL-terminated C strings per header contract.
        let src = match unsafe { read_required_str(source, "source") } {
            Ok(s) => s,
            Err((code, msg)) => return write_error(out_err, code, msg),
        };
        // SAFETY: `data_json` is nullable or valid NUL-terminated UTF-8.
        let data_str = match unsafe { read_optional_str(data_json, "data_json") } {
            Ok(s) => s.unwrap_or("{}"),
            Err((code, msg)) => return write_error(out_err, code, msg),
        };
        // SAFETY: `model_name` is nullable or valid NUL-terminated UTF-8.
        let model = match unsafe { read_optional_str(model_name, "model_name") } {
            Ok(m) => m,
            Err((code, msg)) => return write_error(out_err, code, msg),
        };

        let canonical = match format_source(src) {
            Ok(c) => c,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        };
        let m = match compile_source(&canonical, &ModuleRegistry::new(), model) {
            Ok(m) => m,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        };
        let bound = match parse_bound_data(data_str, &m) {
            Ok(b) => b,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e),
        };
        let plan = match compile_plan_for_data(&m, CompileOptions::default(), Some(&bound)) {
            Ok(p) => p,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_ORACLE_EVAL, e.to_string()),
        };
        let (certs, _) = match replay_plan_certificates(&plan) {
            Ok(c) => c,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_ORACLE_EVAL, e),
        };
        let explain_text = normalized_explain_text(&plan, &bound);
        let posterior = match ReducedPosterior::bind(plan, &bound) {
            Ok(p) => p,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e),
        };
        let defaults = PplLaplaceOptions::default();
        let opts = PplLaplaceOptions {
            n_draws: draws,
            seed,
            max_iters: if max_iters == 0 {
                defaults.max_iters
            } else {
                max_iters
            },
            grad_tol: if grad_tol.is_finite() && grad_tol > 0.0 {
                grad_tol
            } else {
                defaults.grad_tol
            },
        };
        let (fit, _, _) = match laplace_posterior(
            &m,
            &canonical,
            &posterior,
            &bound,
            explain_text,
            certs.len(),
            &opts,
        ) {
            Ok(res) => res,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_ORACLE_EVAL, e),
        };
        match fit.to_json_string() {
            Ok(s) => write_raw_json_string(s, out_json, out_err),
            Err(e) => write_error(out_err, NUMENOMICS_ERR_ORACLE_EVAL, e),
        }
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_ppl_laplace",
        )
    })
}

/// Run multi-path Pathfinder with PSIS resampling over a `.num` model, returning a
/// serialized `numfit/v1` JSON artifact with `pareto_k` and `elbo`.
///
/// # Safety
/// - `source` must be a valid non-null NUL-terminated UTF-8 C string.
/// - `data_json` and `model_name` must be null or valid NUL-terminated UTF-8 C strings.
/// - `out_json` must be a valid non-null writable pointer.
/// - `out_err` must be null or a valid writable pointer.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn numenomics_ppl_pathfinder(
    source: *const c_char,
    data_json: *const c_char,
    model_name: *const c_char,
    paths: usize,
    draws: usize,
    draws_per_path: usize,
    max_evals_per_path: usize,
    seed: u64,
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    clear_out_json(out_json);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if out_json.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "required `out_json` pointer is null in numenomics_ppl_pathfinder",
            );
        }
        if draws == 0 {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "`draws` must be >= 1 in numenomics_ppl_pathfinder",
            );
        }
        // SAFETY: Caller passes valid NUL-terminated C strings per header contract.
        let src = match unsafe { read_required_str(source, "source") } {
            Ok(s) => s,
            Err((code, msg)) => return write_error(out_err, code, msg),
        };
        // SAFETY: `data_json` is nullable or valid NUL-terminated UTF-8.
        let data_str = match unsafe { read_optional_str(data_json, "data_json") } {
            Ok(s) => s.unwrap_or("{}"),
            Err((code, msg)) => return write_error(out_err, code, msg),
        };
        // SAFETY: `model_name` is nullable or valid NUL-terminated UTF-8.
        let model = match unsafe { read_optional_str(model_name, "model_name") } {
            Ok(m) => m,
            Err((code, msg)) => return write_error(out_err, code, msg),
        };

        let canonical = match format_source(src) {
            Ok(c) => c,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        };
        let m = match compile_source(&canonical, &ModuleRegistry::new(), model) {
            Ok(m) => m,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        };
        let bound = match parse_bound_data(data_str, &m) {
            Ok(b) => b,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e),
        };
        let plan = match compile_plan_for_data(&m, CompileOptions::default(), Some(&bound)) {
            Ok(p) => p,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_ORACLE_EVAL, e.to_string()),
        };
        let (certs, _) = match replay_plan_certificates(&plan) {
            Ok(c) => c,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_ORACLE_EVAL, e),
        };
        let explain_text = normalized_explain_text(&plan, &bound);
        let posterior = match ReducedPosterior::bind(plan, &bound) {
            Ok(p) => p,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e),
        };
        let defaults = PplPathfinderOptions::default();
        let opts = PplPathfinderOptions {
            n_paths: if paths == 0 { defaults.n_paths } else { paths },
            n_draws: draws,
            draws_per_path,
            max_evals_per_path,
            seed,
        };
        let (fit, _, _) = match pathfinder_posterior(
            &m,
            &canonical,
            &posterior,
            &bound,
            explain_text,
            certs.len(),
            &opts,
        ) {
            Ok(res) => res,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_ORACLE_EVAL, e),
        };
        match fit.to_json_string() {
            Ok(s) => write_raw_json_string(s, out_json, out_err),
            Err(e) => write_error(out_err, NUMENOMICS_ERR_ORACLE_EVAL, e),
        }
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_ppl_pathfinder",
        )
    })
}

/// Translate supported Stan / `brms` `.stan` source into canonical `.num` and IR metadata JSON.
///
/// # Safety
/// - `stan_source` must be a valid non-null NUL-terminated UTF-8 C string.
/// - `module_name` and `model_name` must be null or valid NUL-terminated UTF-8 C strings.
/// - `out_json` must be a valid non-null writable pointer.
/// - `out_err` must be null or a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_ppl_import_stan(
    stan_source: *const c_char,
    module_name: *const c_char,
    model_name: *const c_char,
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    clear_out_json(out_json);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if out_json.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "required `out_json` pointer is null in numenomics_ppl_import_stan",
            );
        }
        // SAFETY: Caller passes valid NUL-terminated C strings per header contract.
        let stan = match unsafe { read_required_str(stan_source, "stan_source") } {
            Ok(s) => s,
            Err((code, msg)) => return write_error(out_err, code, msg),
        };
        // SAFETY: `module_name` is nullable or valid NUL-terminated UTF-8.
        let module = match unsafe { read_optional_str(module_name, "module_name") } {
            Ok(m) => m,
            Err((code, msg)) => return write_error(out_err, code, msg),
        };
        // SAFETY: `model_name` is nullable or valid NUL-terminated UTF-8.
        let model = match unsafe { read_optional_str(model_name, "model_name") } {
            Ok(m) => m,
            Err((code, msg)) => return write_error(out_err, code, msg),
        };

        let imported = match import_stan(stan, model.unwrap_or("stan_model"), module) {
            Ok(i) => i,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        };
        let doc = json!({
            "model_name": imported.model.name,
            "module": imported.model.module,
            "model_hash": imported.model.content_hash().to_hex(),
            "num_source": imported.num_source,
            "warnings": imported.warnings,
            "evidence": "assumed:stan-import",
        });
        match serde_json::to_string(&doc) {
            Ok(s) => write_raw_json_string(s, out_json, out_err),
            Err(e) => write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        }
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_ppl_import_stan",
        )
    })
}

/// Evaluate the exact joint constrained log-density `log p(params, data)` via
/// `numenomics_ref::RefInterpreter::eval_log_density`.
///
/// # Safety
/// - `source` must be a valid non-null NUL-terminated UTF-8 C string.
/// - `data_json`, `params_json`, and `model_name` must be null or valid NUL-terminated UTF-8.
/// - `out_json` must be a valid non-null writable pointer.
/// - `out_err` must be null or a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_ppl_log_density(
    source: *const c_char,
    data_json: *const c_char,
    params_json: *const c_char,
    model_name: *const c_char,
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    clear_out_json(out_json);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if out_json.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "required `out_json` pointer is null in numenomics_ppl_log_density",
            );
        }
        // SAFETY: Caller passes valid NUL-terminated C strings per header contract.
        let src = match unsafe { read_required_str(source, "source") } {
            Ok(s) => s,
            Err((code, msg)) => return write_error(out_err, code, msg),
        };
        // SAFETY: `data_json` is nullable or valid NUL-terminated UTF-8.
        let data_str = match unsafe { read_optional_str(data_json, "data_json") } {
            Ok(s) => s.unwrap_or("{}"),
            Err((code, msg)) => return write_error(out_err, code, msg),
        };
        // SAFETY: `params_json` is nullable or valid NUL-terminated UTF-8.
        let params_str = match unsafe { read_optional_str(params_json, "params_json") } {
            Ok(s) => s.unwrap_or("{}"),
            Err((code, msg)) => return write_error(out_err, code, msg),
        };
        // SAFETY: `model_name` is nullable or valid NUL-terminated UTF-8.
        let model = match unsafe { read_optional_str(model_name, "model_name") } {
            Ok(m) => m,
            Err((code, msg)) => return write_error(out_err, code, msg),
        };

        let m = match compile_source(src, &ModuleRegistry::new(), model) {
            Ok(m) => m,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        };
        let bound = match parse_bound_data(data_str, &m) {
            Ok(b) => b,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e),
        };
        let params = match parse_param_env(params_str, &m) {
            Ok(p) => p,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e),
        };
        let data_env = bound_to_data_env(bound);
        let outcome = RefInterpreter::new(&m).eval_log_density(&data_env, &params);
        let doc = match outcome {
            Outcome::Finite(lp) => json!({
                "ok": true,
                "outcome": "finite",
                "log_density": lp,
            }),
            Outcome::OutsideSupport => json!({
                "ok": true,
                "outcome": "outside_support",
                "log_density": null,
            }),
            Outcome::Fault {
                site,
                kind,
                message,
            } => json!({
                "ok": false,
                "outcome": "fault",
                "site": site.to_string(),
                "fault_kind": kind.to_string(),
                "message": message,
            }),
        };
        match serde_json::to_string(&doc) {
            Ok(s) => write_raw_json_string(s, out_json, out_err),
            Err(e) => write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        }
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_ppl_log_density",
        )
    })
}

/// Compute PSIS-LOO-CV and WAIC diagnostics from a serialized `numfit/v1` artifact and data JSON
/// via `numenomics_lower::compute_loo`.
///
/// # Safety
/// - `fit_json` must be a valid non-null NUL-terminated UTF-8 JSON string (`numfit/v1`).
/// - `data_json` must be null or a valid NUL-terminated UTF-8 JSON string.
/// - `out_json` must be a valid non-null writable pointer.
/// - `out_err` must be null or a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_ppl_loo(
    fit_json: *const c_char,
    data_json: *const c_char,
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    clear_out_json(out_json);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if out_json.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "required `out_json` pointer is null in numenomics_ppl_loo",
            );
        }
        // SAFETY: Caller passes valid NUL-terminated C strings per header contract.
        let fit_str = match unsafe { read_required_str(fit_json, "fit_json") } {
            Ok(s) => s,
            Err((code, msg)) => return write_error(out_err, code, msg),
        };
        // SAFETY: `data_json` is nullable or valid NUL-terminated UTF-8.
        let data_str = match unsafe { read_optional_str(data_json, "data_json") } {
            Ok(s) => s.unwrap_or("{}"),
            Err((code, msg)) => return write_error(out_err, code, msg),
        };

        let fit = match NumFit::from_json_str(fit_str) {
            Ok(f) => f,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e),
        };
        let m = match compile_source(
            &fit.num_source,
            &ModuleRegistry::new(),
            Some(&fit.model_name),
        ) {
            Ok(m) => m,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        };
        let bound = match parse_bound_data(data_str, &m) {
            Ok(b) => b,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e),
        };
        let loo = match compute_loo(&fit, &bound) {
            Ok(r) => r,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_ORACLE_EVAL, e),
        };
        match serde_json::to_string(&loo) {
            Ok(s) => write_raw_json_string(s, out_json, out_err),
            Err(e) => write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        }
    }));
    res.unwrap_or_else(|_| {
        write_error(out_err, NUMENOMICS_ERR_PANIC, "panic in numenomics_ppl_loo")
    })
}

/// Compare multiple PSIS-LOO results and compute Yao et al. (2018) Bayesian stacking weights
/// via `numenomics_lower::loo_compare` and `numenomics_lower::stacking_weights`.
///
/// # Safety
/// - `named_loos_json` must be a valid non-null NUL-terminated UTF-8 JSON string (either a JSON
///   object `{"m1": {...}, ...}` or an array `[{"name": "m1", "loo": {...}}, ...]`).
/// - `out_json` must be a valid non-null writable pointer.
/// - `out_err` must be null or a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_ppl_loo_compare(
    named_loos_json: *const c_char,
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    clear_out_json(out_json);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if out_json.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "required `out_json` pointer is null in numenomics_ppl_loo_compare",
            );
        }
        // SAFETY: Caller passes a valid NUL-terminated C string per header contract.
        let loos_str = match unsafe { read_required_str(named_loos_json, "named_loos_json") } {
            Ok(s) => s,
            Err((code, msg)) => return write_error(out_err, code, msg),
        };

        let named = match parse_named_loos_str(loos_str) {
            Ok(n) => n,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e),
        };
        let compare_refs: Vec<(&str, &LooResult)> = named
            .iter()
            .map(|(name, res)| (name.as_str(), res))
            .collect();
        let loo_refs: Vec<&LooResult> = named.iter().map(|(_, res)| res).collect();
        let comparison = match loo_compare(&compare_refs) {
            Ok(c) => c,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e),
        };
        let weights = match stacking_weights(&loo_refs) {
            Ok(w) => w,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e),
        };
        let weight_map: BTreeMap<String, f64> = named
            .iter()
            .zip(weights)
            .map(|((name, _), w)| (name.clone(), w))
            .collect();
        let doc = json!({
            "comparison": comparison,
            "stacking_weights": weight_map,
        });
        match serde_json::to_string(&doc) {
            Ok(s) => write_raw_json_string(s, out_json, out_err),
            Err(e) => write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        }
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_ppl_loo_compare",
        )
    })
}

/// Compute Kallioinen et al. (2024) `priorsense` power-scaling prior/likelihood sensitivity
/// diagnostics via `numenomics_lower::power_scale_sensitivity`.
///
/// # Safety
/// - `fit_json` must be a valid non-null NUL-terminated UTF-8 JSON string (`numfit/v1`).
/// - `data_json` must be null or a valid NUL-terminated UTF-8 JSON string.
/// - `out_json` must be a valid non-null writable pointer.
/// - `out_err` must be null or a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_ppl_priorsense(
    fit_json: *const c_char,
    data_json: *const c_char,
    alpha: f64,
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    clear_out_json(out_json);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if out_json.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "required `out_json` pointer is null in numenomics_ppl_priorsense",
            );
        }
        if !alpha.is_finite() || alpha <= 1.0 {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                format!("power-scaling exponent `alpha` must be finite and > 1.0, got {alpha}"),
            );
        }
        // SAFETY: Caller passes valid NUL-terminated C strings per header contract.
        let fit_str = match unsafe { read_required_str(fit_json, "fit_json") } {
            Ok(s) => s,
            Err((code, msg)) => return write_error(out_err, code, msg),
        };
        // SAFETY: `data_json` is nullable or valid NUL-terminated UTF-8.
        let data_str = match unsafe { read_optional_str(data_json, "data_json") } {
            Ok(s) => s.unwrap_or("{}"),
            Err((code, msg)) => return write_error(out_err, code, msg),
        };

        let fit = match NumFit::from_json_str(fit_str) {
            Ok(f) => f,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e),
        };
        let m = match compile_source(
            &fit.num_source,
            &ModuleRegistry::new(),
            Some(&fit.model_name),
        ) {
            Ok(m) => m,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        };
        let bound = match parse_bound_data(data_str, &m) {
            Ok(b) => b,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e),
        };
        let ps = match power_scale_sensitivity(&fit, &bound, alpha) {
            Ok(r) => r,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_ORACLE_EVAL, e),
        };
        match serde_json::to_string(&ps) {
            Ok(s) => write_raw_json_string(s, out_json, out_err),
            Err(e) => write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        }
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_ppl_priorsense",
        )
    })
}

/// Evaluate out-of-sample posterior predictions (`linpred`, `epred`, or `predict`) from a
/// serialized `numfit/v1` artifact via `numenomics_lower::predict_with_kind`.
///
/// # Safety
/// - `fit_json` must be a valid non-null NUL-terminated UTF-8 JSON string (`numfit/v1`).
/// - `newdata_json` and `kind` must be null or valid NUL-terminated UTF-8 C strings.
/// - `out_json` must be a valid non-null writable pointer.
/// - `out_err` must be null or a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_ppl_predict(
    fit_json: *const c_char,
    newdata_json: *const c_char,
    allow_new_levels: c_int,
    seed: u64,
    kind: *const c_char,
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    clear_out_json(out_json);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if out_json.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "required `out_json` pointer is null in numenomics_ppl_predict",
            );
        }
        // SAFETY: Caller passes valid NUL-terminated C strings per header contract.
        let fit_str = match unsafe { read_required_str(fit_json, "fit_json") } {
            Ok(s) => s,
            Err((code, msg)) => return write_error(out_err, code, msg),
        };
        // SAFETY: `newdata_json` is nullable or valid NUL-terminated UTF-8.
        let newdata_raw = match unsafe { read_optional_str(newdata_json, "newdata_json") } {
            Ok(s) => s.unwrap_or("{}"),
            Err((code, msg)) => return write_error(out_err, code, msg),
        };
        // SAFETY: `kind` is nullable or valid NUL-terminated UTF-8.
        let kind_str = match unsafe { read_optional_str(kind, "kind") } {
            Ok(s) => s.unwrap_or("predict"),
            Err((code, msg)) => return write_error(out_err, code, msg),
        };

        let pred_kind = match PredictKind::parse(kind_str) {
            Ok(k) => k,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e),
        };
        let fit = match NumFit::from_json_str(fit_str) {
            Ok(f) => f,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e),
        };
        let m = match compile_source(
            &fit.num_source,
            &ModuleRegistry::new(),
            Some(&fit.model_name),
        ) {
            Ok(m) => m,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        };
        let newdata_str = if newdata_raw.trim().is_empty() {
            "{}"
        } else {
            newdata_raw
        };
        let mut newdata = match PredictData::from_json_str(newdata_str, &m) {
            Ok(d) => d,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e),
        };
        newdata.allow_new_levels = allow_new_levels != 0;
        let pred = match predict_with_kind(&fit, &newdata, pred_kind, seed) {
            Ok(p) => p,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_ORACLE_EVAL, e),
        };
        match serde_json::to_string(&pred) {
            Ok(s) => write_raw_json_string(s, out_json, out_err),
            Err(e) => write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        }
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_ppl_predict",
        )
    })
}

#[allow(clippy::too_many_arguments)]
fn run_ppl_sbc_impl(
    src: &str,
    data_str: &str,
    model: Option<&str>,
    sims: usize,
    chains: usize,
    warmup: usize,
    draws: usize,
    seed: u64,
    primed_raw: Option<&str>,
    mode_str: &str,
) -> Result<String, (c_int, String)> {
    let sbc_mode = if mode_str.eq_ignore_ascii_case("prior") {
        SbcMode::Prior
    } else if mode_str.eq_ignore_ascii_case("posterior") {
        SbcMode::Posterior
    } else {
        return Err((
            NUMENOMICS_ERR_INVALID_ARG,
            format!("invalid SBC mode `{mode_str}`; expected \"prior\" or \"posterior\""),
        ));
    };

    let m = compile_source(src, &ModuleRegistry::new(), model)
        .map_err(|e| (NUMENOMICS_ERR_INVALID_ARG, e.to_string()))?;
    let bound = parse_bound_data(data_str, &m).map_err(|e| (NUMENOMICS_ERR_INVALID_ARG, e))?;
    let primed_bounds = match primed_raw {
        Some(raw) => parse_primed_bounds(raw).map_err(|e| (NUMENOMICS_ERR_INVALID_ARG, e))?,
        None => BTreeMap::new(),
    };
    let sample = SampleConfig {
        n_chains: chains,
        n_warmup: warmup,
        n_draws: draws,
        seed,
    };
    let report = match sbc_mode {
        SbcMode::Prior => {
            let cfg = SbcConfig {
                n_sims: sims,
                sample,
                primed_bounds,
                ..SbcConfig::default()
            };
            run_sbc(&m, &bound, &cfg).map_err(|e| (NUMENOMICS_ERR_ORACLE_EVAL, e))?
        }
        SbcMode::Posterior => {
            if !primed_bounds.is_empty() {
                return Err((
                    NUMENOMICS_ERR_INVALID_ARG,
                    "primed_bounds is only supported in prior SBC mode (mode = \"prior\")"
                        .to_owned(),
                ));
            }
            let post_cfg = PosteriorSbcConfig {
                n_sims: sims,
                baseline_sample: sample.clone(),
                refit_sample: sample,
                ..PosteriorSbcConfig::default()
            };
            run_posterior_sbc(&m, &bound, &post_cfg).map_err(|e| (NUMENOMICS_ERR_ORACLE_EVAL, e))?
        }
    };
    serde_json::to_string(&report).map_err(|e| (NUMENOMICS_ERR_INVALID_ARG, e.to_string()))
}

/// Run Simulation-Based Calibration (Talts / Säilynoja / Modrák + Primed-Prior & Posterior SBC)
/// via `numenomics_lower::run_sbc` and `numenomics_lower::run_posterior_sbc`.
///
/// # Safety
/// - `source` must be a valid non-null NUL-terminated UTF-8 `.num` source string.
/// - `data_json`, `model_name`, `primed_bounds_json`, and `mode` must be null or valid
///   NUL-terminated UTF-8 C strings.
/// - `out_json` must be a valid non-null writable pointer.
/// - `out_err` must be null or a valid writable pointer.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn numenomics_ppl_sbc(
    source: *const c_char,
    data_json: *const c_char,
    model_name: *const c_char,
    sims: usize,
    chains: usize,
    warmup: usize,
    draws: usize,
    seed: u64,
    primed_bounds_json: *const c_char,
    mode: *const c_char,
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    clear_out_json(out_json);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if out_json.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "required `out_json` pointer is null in numenomics_ppl_sbc",
            );
        }
        if sims == 0 {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "`sims` must be >= 1 in numenomics_ppl_sbc",
            );
        }
        if chains == 0 {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "`chains` must be >= 1 in numenomics_ppl_sbc",
            );
        }
        if draws == 0 {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "`draws` must be >= 1 in numenomics_ppl_sbc",
            );
        }
        // SAFETY: Caller passes valid NUL-terminated C strings per header contract.
        let src = match unsafe { read_required_str(source, "source") } {
            Ok(s) => s,
            Err((code, msg)) => return write_error(out_err, code, msg),
        };
        // SAFETY: `data_json` is nullable or valid NUL-terminated UTF-8.
        let data_str = match unsafe { read_optional_str(data_json, "data_json") } {
            Ok(s) => s.unwrap_or("{}"),
            Err((code, msg)) => return write_error(out_err, code, msg),
        };
        // SAFETY: `model_name` is nullable or valid NUL-terminated UTF-8.
        let model = match unsafe { read_optional_str(model_name, "model_name") } {
            Ok(m) => m,
            Err((code, msg)) => return write_error(out_err, code, msg),
        };
        // SAFETY: `primed_bounds_json` is nullable or valid NUL-terminated UTF-8.
        let primed_raw =
            match unsafe { read_optional_str(primed_bounds_json, "primed_bounds_json") } {
                Ok(p) => p,
                Err((code, msg)) => return write_error(out_err, code, msg),
            };
        // SAFETY: `mode` is nullable or valid NUL-terminated UTF-8.
        let mode_str = match unsafe { read_optional_str(mode, "mode") } {
            Ok(s) => s.unwrap_or("prior"),
            Err((code, msg)) => return write_error(out_err, code, msg),
        };

        match run_ppl_sbc_impl(
            src, data_str, model, sims, chains, warmup, draws, seed, primed_raw, mode_str,
        ) {
            Ok(s) => write_raw_json_string(s, out_json, out_err),
            Err((code, msg)) => write_error(out_err, code, msg),
        }
    }));
    res.unwrap_or_else(|_| {
        write_error(out_err, NUMENOMICS_ERR_PANIC, "panic in numenomics_ppl_sbc")
    })
}

/// Bind a typed columnar tabular JSON payload (`{"__numenomics_tabular__": true, ...}`)
/// against a `.num` model's declared data signature via `numenomics_lower::bind_tabular_payload_json`.
///
/// # Safety
/// - `source` and `tabular_json` must be valid non-null NUL-terminated UTF-8 C strings.
/// - `model_name` and `column_map_json` must be null or valid NUL-terminated UTF-8 C strings.
/// - `out_json` must be a valid non-null writable pointer.
/// - `out_err` must be null or a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_ppl_bind_tabular(
    source: *const c_char,
    tabular_json: *const c_char,
    model_name: *const c_char,
    column_map_json: *const c_char,
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    clear_out_json(out_json);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if out_json.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "required `out_json` pointer is null in numenomics_ppl_bind_tabular",
            );
        }
        // SAFETY: Caller passes valid NUL-terminated C strings per header contract.
        let src = match unsafe { read_required_str(source, "source") } {
            Ok(s) => s,
            Err((code, msg)) => return write_error(out_err, code, msg),
        };
        // SAFETY: Caller passes valid NUL-terminated C string per header contract.
        let payload = match unsafe { read_required_str(tabular_json, "tabular_json") } {
            Ok(s) => s,
            Err((code, msg)) => return write_error(out_err, code, msg),
        };
        // SAFETY: `model_name` is nullable or valid NUL-terminated UTF-8.
        let model = match unsafe { read_optional_str(model_name, "model_name") } {
            Ok(m) => m,
            Err((code, msg)) => return write_error(out_err, code, msg),
        };
        // SAFETY: `column_map_json` is nullable or valid NUL-terminated UTF-8.
        let col_map = match unsafe { read_optional_str(column_map_json, "column_map_json") } {
            Ok(c) => c,
            Err((code, msg)) => return write_error(out_err, code, msg),
        };

        match numenomics_lower::bind_tabular_payload_json(payload, src, model, col_map) {
            Ok(s) => write_raw_json_string(s, out_json, out_err),
            Err(msg) => write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, msg),
        }
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_ppl_bind_tabular",
        )
    })
}

/// Bind a typed columnar tabular JSON payload as out-of-sample `newdata` against a `numfit/v1`
/// JSON artifact and optional training `known_encodings_json`.
///
/// # Safety
/// - `fit_json` and `tabular_json` must be valid non-null NUL-terminated UTF-8 C strings.
/// - `column_map_json` and `known_encodings_json` must be null or valid NUL-terminated UTF-8 C strings.
/// - `out_json` must be a valid non-null writable pointer.
/// - `out_err` must be null or a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_ppl_bind_tabular_predict(
    fit_json: *const c_char,
    tabular_json: *const c_char,
    column_map_json: *const c_char,
    known_encodings_json: *const c_char,
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    clear_out_json(out_json);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if out_json.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "required `out_json` pointer is null in numenomics_ppl_bind_tabular_predict",
            );
        }
        // SAFETY: Caller passes valid NUL-terminated C strings per header contract.
        let fit_str = match unsafe { read_required_str(fit_json, "fit_json") } {
            Ok(s) => s,
            Err((code, msg)) => return write_error(out_err, code, msg),
        };
        // SAFETY: Caller passes valid NUL-terminated C string per header contract.
        let payload = match unsafe { read_required_str(tabular_json, "tabular_json") } {
            Ok(s) => s,
            Err((code, msg)) => return write_error(out_err, code, msg),
        };
        // SAFETY: `column_map_json` is nullable or valid NUL-terminated UTF-8.
        let col_map = match unsafe { read_optional_str(column_map_json, "column_map_json") } {
            Ok(c) => c,
            Err((code, msg)) => return write_error(out_err, code, msg),
        };
        // SAFETY: `known_encodings_json` is nullable or valid NUL-terminated UTF-8.
        let known = match unsafe { read_optional_str(known_encodings_json, "known_encodings_json") }
        {
            Ok(k) => k,
            Err((code, msg)) => return write_error(out_err, code, msg),
        };

        match numenomics_lower::bind_tabular_predict_payload_json(fit_str, payload, col_map, known)
        {
            Ok(s) => write_raw_json_string(s, out_json, out_err),
            Err(msg) => write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, msg),
        }
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_ppl_bind_tabular_predict",
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numenomics_string_free;

    fn call_explain(src: &str, data_json: &str) -> Value {
        let c_src = CString::new(src).expect("src cstr");
        let c_data = CString::new(data_json).expect("data cstr");
        let mut out_json: *mut c_char = ptr::null_mut();
        let mut out_err: *mut NumenomicsError = ptr::null_mut();
        // SAFETY: Valid C strings and writable out pointers.
        let rc = unsafe {
            numenomics_ppl_explain(
                c_src.as_ptr(),
                c_data.as_ptr(),
                ptr::null(),
                6,
                &raw mut out_json,
                &raw mut out_err,
            )
        };
        assert_eq!(rc, NUMENOMICS_OK, "explain failed with code {rc}");
        assert!(out_err.is_null());
        assert!(!out_json.is_null());
        // SAFETY: `out_json` is a NUL-terminated UTF-8 string allocated by `numenomics_ppl_explain`.
        let text = unsafe { CStr::from_ptr(out_json) }
            .to_str()
            .expect("utf8")
            .to_owned();
        // SAFETY: Freed via matching FFI destructor.
        unsafe {
            numenomics_string_free(out_json);
        }
        serde_json::from_str(&text).expect("valid explain json")
    }

    #[test]
    fn ffi_explain_reports_unconstrained_structured_reduced_dim_and_v010_digests() {
        let structured_src = r"
model structured_dims[K5, K4, K3]() {
    p: simplex[K5] ~ dirichlet(ones(K5))
    L: chol_corr[K4] ~ lkj_corr_chol(2.0)
    S: spd[K3] ~ flat()
    z: zero_sum[K5] ~ normal(0.0, 1.0)
}
";
        let structured_data = r#"{"dims":{"K5":5,"K4":4,"K3":3}}"#;
        let doc = call_explain(structured_src, structured_data);
        assert_eq!(doc["orig_dim"], 35);
        assert_eq!(doc["reduced_dim"], 20);
        assert_eq!(doc["certificates_verified"], 0);
        assert!(
            doc["explain"]
                .as_str()
                .unwrap_or("")
                .contains("35 → 20 sampling dimensions"),
            "explain header mismatch: {}",
            doc["explain"]
        );

        let conj_src = r"
model efron_morris[N](at_bats: int[N], hits: int[N]) {
    m: unit ~ uniform(0.0, 1.0)
    kappa: lower(1.0) ~ flat()
    potential(kappa) += log(1.5) - 2.5 * log(kappa)
    plate i in N {
        phi[i]: unit ~ beta(m * kappa, (1.0 - m) * kappa)
        observe hits[i] ~ binomial(at_bats[i], phi[i])
    }
}
";
        let conj_data = r#"{"dims":{"N":4},"at_bats":[45,45,45,45],"hits":[18,17,16,15]}"#;
        let conj_doc = call_explain(conj_src, conj_data);
        assert_eq!(conj_doc["orig_dim"], 6);
        assert_eq!(conj_doc["reduced_dim"], 2);
        assert_eq!(conj_doc["certificates_verified"], 1);
        let decisions = conj_doc["decisions"].as_array().expect("decisions array");
        let conj_decision = decisions
            .iter()
            .find(|d| d["rule"] == "pass4.conjugate_beta_binomial" && d["status"] == "fired")
            .expect("expected fired pass4.conjugate_beta_binomial decision");
        let digest = conj_decision["certificate_digest"]
            .as_str()
            .expect("v0.10.0 conjugate decision must emit non-null certificate_digest");
        assert_eq!(digest.len(), 64, "expected 64-hex digest, got {digest}");
    }

    #[test]
    fn ffi_sample_json_options_fail_closed_and_allow_zero_draws_with_target_ess() {
        // Valid JSON options with draws == 0 are accepted when target_ess is set.
        let (mode, te, cfg) = parse_ppl_sample_mode_and_options(
            r#"{"mode":"cascade","target_ess":400,"target_ess_mode":"discard-and-double","topology":"auto"}"#,
            0,
        )
        .expect("valid target_ess JSON options with draws=0 must succeed");
        assert_eq!(mode, InferenceMode::Cascade);
        assert_eq!(te, Some(400));
        let cfg = cfg.expect("TargetEssConfig present");
        assert_eq!(cfg.target_ess, 400);
        assert_eq!(cfg.extension_mode, TargetEssExtensionMode::DiscardAndDouble);
        assert_eq!(cfg.topology, TargetEssTopologyPreference::Auto);

        // Plain mode with draws == 0 must still be rejected.
        assert!(parse_ppl_sample_mode_and_options("cascade", 0).is_err());
        assert!(parse_ppl_sample_mode_and_options(r#"{"mode":"cascade"}"#, 0).is_err());

        // Misspelled / unknown keys fail closed via deny_unknown_fields.
        let err_typo = parse_ppl_sample_mode_and_options(r#"{"target_es":400}"#, 200)
            .expect_err("misspelled key target_es must fail closed");
        assert!(err_typo.contains("unknown field"));

        // Wrong types fail closed (negative int, string for u64, int for mode string).
        assert!(parse_ppl_sample_mode_and_options(r#"{"target_ess":-1}"#, 200).is_err());
        assert!(parse_ppl_sample_mode_and_options(r#"{"target_ess":"400"}"#, 200).is_err());
        assert!(parse_ppl_sample_mode_and_options(r#"{"target_ess_mode":123}"#, 200).is_err());

        // Incompatible mode + target_ess rejected as invalid argument (before sampling).
        let err_mode =
            parse_ppl_sample_mode_and_options(r#"{"mode":"nuts","target_ess":400}"#, 200)
                .expect_err("nuts + target_ess must fail closed");
        assert!(err_mode.contains("cascade"));

        // Out-of-gate target_ess (< 100) rejected cleanly.
        assert!(parse_ppl_sample_mode_and_options(r#"{"target_ess":50}"#, 200).is_err());
    }
}

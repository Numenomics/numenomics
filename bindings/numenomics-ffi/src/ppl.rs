//! Additive C-ABI PPL JSON-in / JSON-out entry points (`bindings/numenomics-ffi/src/ppl.rs`).
//!
//! Strictly matches `bindings/numenomics-ffi/include/numenomics_ppl.h`.
//!
//! Zero duplicated math: every entry point delegates directly to `numenomics-syntax`,
//! `numenomics-passes`, `numenomics-lower`, `numenomics-ref`, and `numenomics-stan-import`.
//! Every `extern "C"` boundary is guarded by `catch_unwind` so Rust panics never unwind
//! into foreign runtimes.

use std::collections::BTreeMap;
use std::ffi::{CStr, CString, c_char, c_int};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;
use std::time::Instant;

use numenomics_cert::{
    RULE_FP_STABILIZE, RULE_HMM_MARGINAL, RULE_LOGQUAD_BLOCK_DIAG, RULE_LOGQUAD_BLOCK_DIAG_MV,
    RULE_NON_CENTER,
};
use numenomics_lower::{
    NumFit, SampleConfig, audit_plan, replay_plan_certificates, sample_posterior,
};
use numenomics_model::{
    DecisionStatus, DimId, Dtype, Model, Outcome, Size, Support, VarDecl, VarKind,
};
use numenomics_passes::{BoundData, CompileOptions, ReducedPosterior, compile_plan};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_stan_import::import_stan;
use numenomics_syntax::{CompileError, ModuleRegistry, compile_source, format_source};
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

fn parse_bound_data(data_json: &str, model: &Model) -> Result<BoundData, String> {
    let trimmed = data_json.trim();
    if trimmed.is_empty() {
        return Ok(BoundData::new());
    }
    let val: Value =
        serde_json::from_str(trimmed).map_err(|e| format!("invalid data JSON: {e}"))?;
    let obj = val
        .as_object()
        .ok_or_else(|| "JSON data root must be an object".to_owned())?;
    let mut bound = BoundData::new();

    if let Some(dims_val) = obj.get("dims") {
        let dims_obj = dims_val
            .as_object()
            .ok_or_else(|| "JSON field `dims` must be an object".to_owned())?;
        for (k, v) in dims_obj {
            let n = v
                .as_u64()
                .ok_or_else(|| format!("expected non-negative integer for `dims.{k}`"))?;
            let size =
                usize::try_from(n).map_err(|_| format!("integer overflow for `dims.{k}`"))?;
            bound.dim_sizes.insert(k.clone(), size);
        }
    }

    for (key, item) in obj {
        if key == "dims" {
            continue;
        }
        let is_int_or_bool = model
            .var_by_name(key)
            .is_some_and(|v| matches!(v.ty.dtype, Dtype::Int | Dtype::Bool | Dtype::Index(_)));
        let is_dyn_dim = model.dims.iter().any(|d| match &d.size {
            Size::Dynamic(dn) => dn == key || d.name == *key,
            Size::Static(_) => false,
        });

        match item {
            Value::Array(_) => {
                if is_int_or_bool {
                    let mut ints = Vec::new();
                    flatten_json_ints(item, key, &mut ints)?;
                    bound.ints.insert(key.clone(), ints);
                } else {
                    let mut reals = Vec::new();
                    flatten_json_reals(item, key, &mut reals)?;
                    bound.reals.insert(key.clone(), reals);
                }
            }
            Value::Number(_) => {
                if is_dyn_dim && model.var_by_name(key).is_none() {
                    let n = item
                        .as_u64()
                        .ok_or_else(|| format!("expected non-negative integer for `{key}`"))?;
                    let size =
                        usize::try_from(n).map_err(|_| format!("integer overflow for `{key}`"))?;
                    bound.dim_sizes.insert(key.clone(), size);
                } else if is_int_or_bool {
                    let v = item
                        .as_i64()
                        .ok_or_else(|| format!("expected integer for `{key}`"))?;
                    bound.ints.insert(key.clone(), vec![v]);
                } else {
                    let f = item
                        .as_f64()
                        .ok_or_else(|| format!("expected number for `{key}`"))?;
                    if !f.is_finite() {
                        return Err(format!("non-finite number for `{key}`"));
                    }
                    bound.reals.insert(key.clone(), vec![f]);
                }
            }
            Value::Bool(b) => {
                bound.ints.insert(key.clone(), vec![i64::from(*b)]);
            }
            other => {
                return Err(format!(
                    "unsupported JSON value for `{key}`: expected number, bool, or array, got {other}"
                ));
            }
        }
    }
    Ok(bound)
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

fn resolve_dim_len(model: &Model, dim_id: DimId, dim_sizes: &BTreeMap<String, usize>) -> usize {
    let Some(d) = model.dim(dim_id) else {
        return 1;
    };
    match &d.size {
        Size::Static(n) => *n,
        Size::Dynamic(name) => dim_sizes.get(name).copied().unwrap_or(1),
    }
}

fn count_state_coords(
    vars: &[VarDecl],
    model: &Model,
    dim_sizes: &BTreeMap<String, usize>,
) -> usize {
    let mut total = 0usize;
    for v in vars {
        let mut prod = 1usize;
        for &did in &v.ty.dims {
            prod = prod.saturating_mul(resolve_dim_len(model, did, dim_sizes));
        }
        total = total.saturating_add(prod);
    }
    total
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
        let dim_sizes = match parse_bound_data(data_str, &m) {
            Ok(b) => b.dim_sizes,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e),
        };
        let t0 = Instant::now();
        let plan = match compile_plan(
            &m,
            CompileOptions {
                optimize,
                certified: true,
            },
        ) {
            Ok(p) => p,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_ORACLE_EVAL, e.to_string()),
        };
        let compile_us = u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);
        let (certs, _) = match replay_plan_certificates(&plan) {
            Ok(c) => c,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_ORACLE_EVAL, e),
        };
        let explain_text = plan.explain(&dim_sizes);
        let orig_dim = count_state_coords(&plan.pre_density.state_vars, &plan.model, &dim_sizes);
        let reduced_dim =
            count_state_coords(&plan.post_constrained.state_vars, &plan.model, &dim_sizes);

        let mut fp_iter = plan.fp_stabilizations.iter();
        let mut hmm_iter = plan.hmm_marginals.iter();
        let mut elim_iter = plan.eliminations.iter();
        let mut mv_iter = plan.mv_eliminations.iter();
        let mut nc_iter = plan.non_centerings.iter();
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
                    match (d.pass, rule_str.as_str()) {
                        (1, RULE_FP_STABILIZE) => {
                            fp_iter.next().map(|item| item.certificate.digest.to_hex())
                        }
                        (3, RULE_HMM_MARGINAL) => {
                            hmm_iter.next().map(|item| item.certificate.digest.to_hex())
                        }
                        (4, RULE_LOGQUAD_BLOCK_DIAG) => elim_iter
                            .next()
                            .map(|item| item.certificate.digest.to_hex()),
                        (4, RULE_LOGQUAD_BLOCK_DIAG_MV) => {
                            mv_iter.next().map(|item| item.certificate.digest.to_hex())
                        }
                        (5, RULE_NON_CENTER) => {
                            nc_iter.next().map(|item| item.certificate.digest.to_hex())
                        }
                        _ => None,
                    }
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
        let plan = match compile_plan(&m, CompileOptions::default()) {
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

/// Compile, certify, and sample a `.num` model via `numenomics_lower::sample_posterior`,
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
    clear_out_err(out_err);
    clear_out_json(out_json);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if out_json.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "required `out_json` pointer is null in numenomics_ppl_sample",
            );
        }
        if chains == 0 {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "`chains` must be >= 1 in numenomics_ppl_sample",
            );
        }
        if draws == 0 {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "`draws` must be >= 1 in numenomics_ppl_sample",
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
        let plan = match compile_plan(&m, CompileOptions::default()) {
            Ok(p) => p,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_ORACLE_EVAL, e.to_string()),
        };
        let (certs, _) = match replay_plan_certificates(&plan) {
            Ok(c) => c,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_ORACLE_EVAL, e),
        };
        let explain_text = plan.explain(&bound.dim_sizes);
        let model_hash = plan.model_hash.to_hex();
        let dim_sizes = bound.dim_sizes.clone();
        let posterior = match ReducedPosterior::bind(plan, &bound) {
            Ok(p) => p,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e),
        };
        let cfg = SampleConfig {
            n_chains: chains,
            n_warmup: warmup,
            n_draws: draws,
            seed,
        };
        let output = match sample_posterior(&posterior, &cfg, &m.name) {
            Ok(o) => o,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_ORACLE_EVAL, e),
        };
        let fit = match NumFit::from_sample_result(
            m.name,
            model_hash,
            canonical,
            dim_sizes,
            explain_text,
            certs.len(),
            &cfg,
            &output,
        ) {
            Ok(f) => f,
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
            "panic in numenomics_ppl_sample",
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

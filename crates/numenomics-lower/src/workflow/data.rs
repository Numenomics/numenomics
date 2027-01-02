//! Shared JSON data, parameter, primed-bounds, and SBC-mode parsing helpers.

use crate::fit::{parse_bound_data_str, parse_json_tensor_f64};
use crate::sbc::SbcMode;
use numenomics_model::{Model, Support};
use numenomics_passes::BoundData;
use numenomics_ref::{DataEnv, ParamEnv};
use serde_json::Value;
use std::collections::BTreeMap;

/// Parses a JSON data string into [`BoundData`] matching `model`, treating an empty or
/// whitespace-only string as an empty [`BoundData`].
///
/// # Errors
/// Returns an error string if the JSON is malformed, not an object, or fails model typing/shape
/// validation.
pub fn parse_bound_data(data_json: &str, model: &Model) -> Result<BoundData, String> {
    let trimmed = data_json.trim();
    if trimmed.is_empty() {
        return Ok(BoundData::new());
    }
    parse_bound_data_str(trimmed, model)
}

/// Converts a borrowed [`BoundData`] into a [`DataEnv`] for `numenomics-ref` evaluation.
#[must_use]
pub fn bound_to_ref_data(bound: &BoundData) -> DataEnv {
    DataEnv {
        dim_sizes: bound.dim_sizes.clone(),
        reals: bound.reals.clone(),
        ints: bound.ints.clone(),
    }
}

/// Converts an owned [`BoundData`] into a [`DataEnv`] without cloning buffers.
#[must_use]
pub fn bound_into_ref_data(bound: BoundData) -> DataEnv {
    DataEnv {
        dim_sizes: bound.dim_sizes,
        reals: bound.reals,
        ints: bound.ints,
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

/// Parses a JSON parameter object into a constrained [`ParamEnv`] for `RefInterpreter`.
///
/// Supports both finite discrete parameters (`Support::Finite(_)`) and scalar or rectangular
/// nested real arrays. An empty or whitespace-only string yields an empty [`ParamEnv`].
///
/// # Errors
/// Returns an error string if the JSON is malformed, not an object, or contains non-finite
/// numbers or invalid discrete indices.
pub fn parse_param_env(params_json: &str, model: &Model) -> Result<ParamEnv, String> {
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
            let reals = match item {
                Value::Array(_) => parse_json_tensor_f64(item, key)?.0,
                Value::Number(n) => {
                    let f = n
                        .as_f64()
                        .ok_or_else(|| format!("expected finite number for `{key}`"))?;
                    if !f.is_finite() {
                        return Err(format!("non-finite number for `{key}`"));
                    }
                    vec![f]
                }
                other => {
                    return Err(format!(
                        "expected number or array of numbers for `{key}`, got {other}"
                    ));
                }
            };
            env.reals.insert(key.clone(), reals);
        }
    }
    Ok(env)
}

/// Parses Primed-Prior SBC bounds `{ "param": [lo, hi] }` from a parsed JSON [`Value`],
/// naming `field` in any error message.
///
/// When `allow_equal` is `false`, strictly enforces `lo < hi`; when `true`, allows `lo <= hi`.
///
/// # Errors
/// Returns an error string if `doc` is not an object or any entry is not a finite 2-element
/// `[lo, hi]` interval.
pub fn parse_primed_bounds_value(
    doc: &Value,
    field: &str,
    allow_equal: bool,
) -> Result<BTreeMap<String, (f64, f64)>, String> {
    if doc.is_null() {
        return Ok(BTreeMap::new());
    }
    let entries = doc
        .as_object()
        .ok_or_else(|| format!("`{field}` must be a JSON object mapping param -> [lo, hi]"))?;
    let mut bounds = BTreeMap::new();
    for (param, entry) in entries {
        let Some(arr) = entry.as_array() else {
            return Err(format!(
                "`{field}` bounds of `{param}` must be a 2-element array [lo, hi], got {entry}"
            ));
        };
        if arr.len() != 2 {
            return Err(format!(
                "`{field}` bounds of `{param}` must have exactly 2 elements [lo, hi], got {}",
                arr.len()
            ));
        }
        let lo = arr[0]
            .as_f64()
            .ok_or_else(|| format!("{field}.{param}[0] must be a finite number"))?;
        let hi = arr[1]
            .as_f64()
            .ok_or_else(|| format!("{field}.{param}[1] must be a finite number"))?;
        let ordered = if allow_equal { lo <= hi } else { lo < hi };
        if !(lo.is_finite() && hi.is_finite() && ordered) {
            let cmp = if allow_equal { "lo <= hi" } else { "lo < hi" };
            return Err(format!(
                "`{field}` bounds of `{param}` must be finite with {cmp}, got [{lo}, {hi}]"
            ));
        }
        bounds.insert(param.clone(), (lo, hi));
    }
    Ok(bounds)
}

fn parse_primed_bounds_str_inner(
    json: &str,
    allow_equal: bool,
) -> Result<BTreeMap<String, (f64, f64)>, String> {
    let trimmed = json.trim();
    if trimmed.is_empty() || trimmed == "null" {
        return Ok(BTreeMap::new());
    }
    let val: Value =
        serde_json::from_str(trimmed).map_err(|e| format!("invalid primed_bounds JSON: {e}"))?;
    parse_primed_bounds_value(&val, "primed_bounds", allow_equal)
}

/// Parses Primed-Prior SBC bounds JSON requiring strictly ordered finite intervals (`lo < hi`).
///
/// Empty strings and `"null"` yield an empty map.
///
/// # Errors
/// Returns an error string on malformed JSON or invalid `[lo, hi]` intervals.
pub fn parse_primed_bounds(json: &str) -> Result<BTreeMap<String, (f64, f64)>, String> {
    parse_primed_bounds_str_inner(json, false)
}

/// Parses Primed-Prior SBC bounds JSON allowing degenerate intervals (`lo <= hi`).
///
/// Empty strings and `"null"` yield an empty map.
///
/// # Errors
/// Returns an error string on malformed JSON or invalid `[lo, hi]` intervals.
pub fn parse_primed_bounds_inclusive(json: &str) -> Result<BTreeMap<String, (f64, f64)>, String> {
    parse_primed_bounds_str_inner(json, true)
}

/// Parses an SBC mode label (`"prior"` or `"posterior"`, case-insensitive).
///
/// # Errors
/// Returns an error string if `mode` is neither `"prior"` nor `"posterior"`.
pub fn parse_sbc_mode(mode: &str) -> Result<SbcMode, String> {
    if mode.eq_ignore_ascii_case("prior") {
        Ok(SbcMode::Prior)
    } else if mode.eq_ignore_ascii_case("posterior") {
        Ok(SbcMode::Posterior)
    } else {
        Err(format!(
            "invalid SBC mode `{mode}`; expected \"prior\" or \"posterior\""
        ))
    }
}

//! JSON data binding and shape validation for native `.num` / imported `.stan` models.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use numenomics_model::{Dtype, Model, Size, Support, VarKind};
use numenomics_passes::BoundData;
use serde_json::Value;

/// Loads [`BoundData`] for `model` from a JSON file, supporting nested N-D row-major arrays
/// (e.g. `blr` design matrix `X`, `lotka_volterra` `y[N][2]`, `frontier` covariance matrices)
/// and explicit 1-based index rebasing.
///
/// # Errors
/// Returns an error string on I/O, JSON parse, missing data, or shape mismatch failures.
pub fn load_bound_data_from_file(
    path: &Path,
    model: &Model,
    rebase_1based: &[String],
) -> Result<BoundData, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("failed to read data file {}: {e}", path.display()))?;
    let val: Value = serde_json::from_str(&text)
        .map_err(|e| format!("failed to parse JSON data {}: {e}", path.display()))?;
    load_bound_data_from_value(&val, model, rebase_1based)
}

/// Loads [`BoundData`] for `model` from a parsed `serde_json::Value`.
///
/// # Errors
/// Returns an error string if the root is not a JSON object, a required dynamic dimension or
/// data array is missing, or any nested array is ragged / disagrees with the declared shape.
#[allow(clippy::too_many_lines)]
pub fn load_bound_data_from_value(
    raw: &Value,
    model: &Model,
    rebase_1based: &[String],
) -> Result<BoundData, String> {
    let Some(obj) = raw.as_object() else {
        return Err("JSON data root must be an object".to_owned());
    };
    let rebase_set: BTreeSet<&str> = rebase_1based.iter().map(String::as_str).collect();
    let mut data = BoundData::new();

    // 1. Bind explicitly provided dynamic dimensions and validate any provided static dimensions.
    for d in &model.dims {
        match &d.size {
            Size::Dynamic(name) => {
                if let Some(v) = obj.get(name) {
                    let n = json_to_usize(v, name)?;
                    data.dim_sizes.insert(name.clone(), n);
                }
            }
            Size::Static(expected) => {
                if model.var_by_name(&d.name).is_none()
                    && let Some(v) = obj.get(&d.name)
                {
                    let actual = json_to_usize(v, &d.name)?;
                    if actual != *expected {
                        return Err(format!(
                            "static dimension `{}` has fixed size {expected}, but JSON `{}` supplied {actual}",
                            d.name, d.name
                        ));
                    }
                }
            }
        }
    }

    // 2. Infer any still-missing dynamic dimensions from declared `Data` JSON array shapes.
    for var in &model.vars {
        if var.kind != VarKind::Data {
            continue;
        }
        let Some(val) = obj.get(&var.name) else {
            continue;
        };
        if var.ty.dims.is_empty() {
            continue;
        }
        let shape = infer_json_shape(val, &var.name)?;
        if shape.len() == var.ty.dims.len() {
            for (&did, &dim_len) in var.ty.dims.iter().zip(&shape) {
                if let Some(dim_decl) = model.dim(did)
                    && let Size::Dynamic(dname) = &dim_decl.size
                {
                    if let Some(&existing) = data.dim_sizes.get(dname) {
                        if existing != dim_len {
                            return Err(format!(
                                "dimension `{dname}` conflict: JSON declared {existing}, but data `{}` axis has length {dim_len}",
                                var.name
                            ));
                        }
                    } else {
                        data.dim_sizes.insert(dname.clone(), dim_len);
                    }
                }
            }
        }
    }

    // 3. Validate and flatten all `Data` variables into `BoundData::reals` / `BoundData::ints`.
    for var in &model.vars {
        if var.kind != VarKind::Data {
            continue;
        }
        let Some(val) = obj.get(&var.name) else {
            return Err(format!(
                "missing required data variable `{}` in JSON",
                var.name
            ));
        };
        let mut expected_shape = Vec::with_capacity(var.ty.dims.len());
        for &did in &var.ty.dims {
            let dim_decl = model
                .dim(did)
                .ok_or_else(|| format!("unknown dim {did:?} on data `{}`", var.name))?;
            let len = match &dim_decl.size {
                Size::Static(n) => *n,
                Size::Dynamic(dname) => *data.dim_sizes.get(dname).ok_or_else(|| {
                    format!("missing dynamic dimension `{dname}` for `{}`", var.name)
                })?,
            };
            expected_shape.push(len);
        }
        let actual_shape = infer_json_shape(val, &var.name)?;
        if actual_shape != expected_shape {
            return Err(format!(
                "data `{}` shape mismatch: expected {:?}, got {:?}",
                var.name, expected_shape, actual_shape
            ));
        }

        let is_bool = matches!(var.ty.dtype, Dtype::Bool);
        let is_int = matches!(var.ty.dtype, Dtype::Int | Dtype::Index(_))
            || matches!(var.ty.support, Support::Finite(_));
        if is_bool {
            let mut flat = Vec::new();
            flatten_json_bools(val, &var.name, &mut flat)?;
            data.ints.insert(var.name.clone(), flat);
        } else if is_int {
            let mut flat = Vec::new();
            flatten_json_ints(val, &var.name, &mut flat)?;
            if rebase_set.contains(var.name.as_str()) {
                for (idx, elem) in flat.iter_mut().enumerate() {
                    if *elem < 1 {
                        return Err(format!(
                            "1-based index rebase on `{}`[{idx}] saw value {} < 1",
                            var.name, *elem
                        ));
                    }
                    *elem -= 1;
                }
            }
            data.ints.insert(var.name.clone(), flat);
        } else {
            let mut flat = Vec::new();
            flatten_json_reals(val, &var.name, &mut flat)?;
            data.reals.insert(var.name.clone(), flat);
        }
    }

    Ok(data)
}

fn json_to_usize(v: &Value, name: &str) -> Result<usize, String> {
    if let Some(u) = v.as_u64() {
        usize::try_from(u).map_err(|_| format!("dimension `{name}` = {u} overflows usize"))
    } else if let Some(i) = v.as_i64() {
        usize::try_from(i).map_err(|_| format!("dimension `{name}` must be non-negative, got {i}"))
    } else {
        Err(format!("dimension `{name}` must be a non-negative integer"))
    }
}

fn infer_json_shape(val: &Value, name: &str) -> Result<Vec<usize>, String> {
    match val {
        Value::Number(_) | Value::Bool(_) => Ok(Vec::new()),
        Value::Array(items) => {
            if items.is_empty() {
                return Ok(vec![0]);
            }
            let first = infer_json_shape(&items[0], name)?;
            for (idx, item) in items.iter().enumerate().skip(1) {
                let s = infer_json_shape(item, name)?;
                if s != first {
                    return Err(format!(
                        "ragged JSON array for `{name}`: element 0 has shape {first:?}, element {idx} has shape {s:?}"
                    ));
                }
            }
            let mut out = Vec::with_capacity(1 + first.len());
            out.push(items.len());
            out.extend(first);
            Ok(out)
        }
        other => Err(format!(
            "unsupported JSON value kind for data `{name}`: {other}"
        )),
    }
}

fn flatten_json_reals(val: &Value, name: &str, out: &mut Vec<f64>) -> Result<(), String> {
    match val {
        Value::Number(n) => {
            let f = n
                .as_f64()
                .ok_or_else(|| format!("non-representable number in `{name}`"))?;
            if !f.is_finite() {
                return Err(format!("non-finite number in `{name}`"));
            }
            out.push(f);
            Ok(())
        }
        Value::Bool(b) => {
            out.push(if *b { 1.0 } else { 0.0 });
            Ok(())
        }
        Value::Array(items) => {
            for item in items {
                flatten_json_reals(item, name, out)?;
            }
            Ok(())
        }
        other => Err(format!("expected number/array for `{name}`, got {other}")),
    }
}

fn flatten_json_ints(val: &Value, name: &str, out: &mut Vec<i64>) -> Result<(), String> {
    match val {
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                out.push(i);
                Ok(())
            } else if let Some(u) = n.as_u64() {
                let i =
                    i64::try_from(u).map_err(|_| format!("integer overflow in `{name}`: {u}"))?;
                out.push(i);
                Ok(())
            } else if let Some(f) = n.as_f64() {
                #[allow(clippy::cast_possible_truncation)]
                let rounded = f.round() as i64;
                #[allow(clippy::cast_precision_loss)]
                if f.is_finite() && (f - rounded as f64).abs() == 0.0 {
                    out.push(rounded);
                    Ok(())
                } else {
                    Err(format!("expected integer in `{name}`, got float {f}"))
                }
            } else {
                Err(format!("invalid integer in `{name}`"))
            }
        }
        Value::Bool(b) => {
            out.push(i64::from(*b));
            Ok(())
        }
        Value::Array(items) => {
            for item in items {
                flatten_json_ints(item, name, out)?;
            }
            Ok(())
        }
        other => Err(format!("expected integer/array for `{name}`, got {other}")),
    }
}

fn flatten_json_bools(val: &Value, name: &str, out: &mut Vec<i64>) -> Result<(), String> {
    match val {
        Value::Bool(b) => {
            out.push(i64::from(*b));
            Ok(())
        }
        Value::Number(n) => {
            let parsed = n
                .as_i64()
                .or_else(|| n.as_u64().and_then(|u| i64::try_from(u).ok()));
            match parsed {
                Some(0) => {
                    out.push(0);
                    Ok(())
                }
                Some(1) => {
                    out.push(1);
                    Ok(())
                }
                _ => Err(format!(
                    "expected boolean or 0/1 integer in `{name}`, got {n}"
                )),
            }
        }
        Value::Array(items) => {
            for item in items {
                flatten_json_bools(item, name, out)?;
            }
            Ok(())
        }
        other => Err(format!(
            "expected boolean, 0/1 integer, or array for `{name}`, got {other}"
        )),
    }
}

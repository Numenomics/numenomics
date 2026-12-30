//! Client-side tabular CSV/TSV -> `.num` data importer (`parse_tabular_for_model`).
//!
//! Parses RFC-4180 CSV/TSV text directly against a compiled `.num` model's declared data
//! signature with a strict statistical semantic boundary:
//! - **YES:** Auto-encodes categorical/string columns **strictly** when bound to hierarchical
//!   group ID declarations (`index[Group][Obs]`), mapping sorted unique labels deterministically
//!   to `0..G-1` and returning exact `group_encodings` + inferred dimensions.
//! - **NEVER:** Strictly rejects string/categorical columns bound to `real[...]`, `positive[...]`,
//!   or design-matrix predictors (`real[Obs, K]`), explaining that statistical contrast coding
//!   (dummy/one-hot/effect/Helmert) must stay explicit (matching Stan).

#![forbid(unsafe_code)]

use numenomics_model::{
    Atom, DimId, Dtype, ExprKind, Literal, Model, Size, Support, VarDecl, VarKind,
};
use numenomics_syntax::{ModuleRegistry, compile_source};
use serde::Serialize;
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use wasm_bindgen::prelude::*;

#[derive(Debug)]
struct ParsedTable {
    delimiter: char,
    headers: Vec<String>,
    rows: Vec<Vec<String>>,
}

#[derive(Serialize)]
struct TabularImportResponse {
    data_json: String,
    dims: BTreeMap<String, usize>,
    group_encodings: BTreeMap<String, Vec<String>>,
    dim_encodings: BTreeMap<String, Vec<String>>,
    warnings: Vec<String>,
    delimiter: &'static str,
    n_rows: usize,
    columns: Vec<String>,
}

// ============================================================================
// RFC-4180 CSV / TSV Parser
// ============================================================================

fn detect_delimiter(input: &str) -> char {
    let mut in_quotes = false;
    let mut commas = 0usize;
    let mut tabs = 0usize;
    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '"' => {
                if in_quotes && chars.peek() == Some(&'"') {
                    let _ = chars.next();
                } else {
                    in_quotes = !in_quotes;
                }
            }
            '\n' | '\r' if !in_quotes => break,
            ',' if !in_quotes => commas += 1,
            '\t' if !in_quotes => tabs += 1,
            _ => {}
        }
    }
    if tabs > 0 && tabs >= commas {
        '\t'
    } else {
        ','
    }
}

#[allow(clippy::too_many_lines)]
fn parse_delimited_table(raw: &str) -> Result<ParsedTable, String> {
    let input = raw.strip_prefix('\u{FEFF}').unwrap_or(raw);
    if input.trim().is_empty() {
        return Err("tabular input is empty".to_owned());
    }
    let delimiter = detect_delimiter(input);
    let mut records: Vec<(usize, Vec<String>)> = Vec::new();

    let mut chars = input.chars().peekable();
    let mut row_num = 1usize;

    while chars.peek().is_some() {
        let mut fields: Vec<String> = Vec::new();
        let mut record_had_quote = false;
        let record_start_row = row_num;

        loop {
            let mut field = String::new();

            // Allow leading spaces before an opening quote (never swallow tab if delimiter is '\t').
            if delimiter != '\t' {
                while let Some(&c) = chars.peek() {
                    if c == ' ' {
                        field.push(c);
                        let _ = chars.next();
                    } else {
                        break;
                    }
                }
            }

            if chars.peek() == Some(&'"') {
                field.clear();
                record_had_quote = true;
                let _ = chars.next(); // consume opening quote
                let mut closed = false;
                while let Some(ch) = chars.next() {
                    if ch == '"' {
                        if chars.peek() == Some(&'"') {
                            let _ = chars.next();
                            field.push('"');
                        } else {
                            closed = true;
                            break;
                        }
                    } else {
                        if ch == '\n' {
                            row_num += 1;
                        }
                        field.push(ch);
                    }
                }
                if !closed {
                    return Err(format!(
                        "unclosed quoted field starting at row {record_start_row}"
                    ));
                }
                // Consume optional trailing spaces after closing quote.
                while let Some(&c) = chars.peek() {
                    if c == ' ' || (delimiter != '\t' && c == '\t') {
                        let _ = chars.next();
                    } else {
                        break;
                    }
                }
                match chars.peek() {
                    Some(&c) if c == delimiter => {
                        let _ = chars.next();
                        fields.push(field);
                        continue;
                    }
                    Some('\r') => {
                        let _ = chars.next();
                        if chars.peek() == Some(&'\n') {
                            let _ = chars.next();
                        }
                        row_num += 1;
                        fields.push(field);
                        break;
                    }
                    Some('\n') => {
                        let _ = chars.next();
                        row_num += 1;
                        fields.push(field);
                        break;
                    }
                    None => {
                        fields.push(field);
                        break;
                    }
                    Some(&other) => {
                        return Err(format!(
                            "unexpected character `{other}` after closing quote at row {record_start_row}"
                        ));
                    }
                }
            }
            // Unquoted field.
            let mut ended_by_delim = false;
            while let Some(ch) = chars.next() {
                if ch == delimiter {
                    ended_by_delim = true;
                    break;
                }
                if ch == '\r' {
                    if chars.peek() == Some(&'\n') {
                        let _ = chars.next();
                    }
                    row_num += 1;
                    break;
                }
                if ch == '\n' {
                    row_num += 1;
                    break;
                }
                if ch == '"' {
                    return Err(format!(
                        "unescaped quote inside unquoted field at row {record_start_row}"
                    ));
                }
                field.push(ch);
            }
            fields.push(field.trim().to_owned());
            if !ended_by_delim {
                break;
            }
        }

        // Skip completely empty unquoted leading/trailing blank lines,
        // while preserving explicit quoted empty fields like `""` in single-column files.
        if !record_had_quote && fields.len() == 1 && fields[0].is_empty() && records.is_empty() {
            continue;
        }
        if !record_had_quote && fields.len() == 1 && fields[0].is_empty() && chars.peek().is_none()
        {
            break;
        }
        records.push((record_start_row, fields));
    }

    if records.is_empty() {
        return Err("tabular input contains no header row".to_owned());
    }

    let (_, headers) = records.remove(0);
    if headers.is_empty() {
        return Err("tabular header row is empty".to_owned());
    }
    let mut seen_headers = BTreeSet::new();
    for (idx, h) in headers.iter().enumerate() {
        if h.is_empty() {
            return Err(format!("empty column header at column {}", idx + 1));
        }
        if !seen_headers.insert(h.clone()) {
            return Err(format!("duplicate column header `{h}`"));
        }
    }

    if records.is_empty() {
        return Err("tabular input has a header row but 0 data rows".to_owned());
    }

    let expected_cols = headers.len();
    let mut rows = Vec::with_capacity(records.len());
    for (line_no, row) in records {
        if row.len() != expected_cols {
            return Err(format!(
                "row {line_no} has {} column(s), expected {expected_cols} matching header",
                row.len()
            ));
        }
        rows.push(row);
    }

    Ok(ParsedTable {
        delimiter,
        headers,
        rows,
    })
}

fn is_missing_or_nonfinite_token(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return true;
    }
    matches!(
        trimmed.to_ascii_lowercase().as_str(),
        "na" | "n/a"
            | "nan"
            | "null"
            | "none"
            | "."
            | "inf"
            | "+inf"
            | "-inf"
            | "infinity"
            | "+infinity"
            | "-infinity"
    )
}

// ============================================================================
// Model-Typed Binding & Strict Semantic Boundary Enforcement
// ============================================================================

fn parse_column_map(
    column_map_json: Option<&str>,
) -> Result<BTreeMap<String, Vec<String>>, String> {
    let Some(raw) = column_map_json.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(BTreeMap::new());
    };
    let val: Value =
        serde_json::from_str(raw).map_err(|e| format!("invalid column_map_json: {e}"))?;
    let obj = val
        .as_object()
        .ok_or_else(|| "column_map_json must be a JSON object".to_owned())?;
    let mut out = BTreeMap::new();
    for (k, v) in obj {
        match v {
            Value::String(s) => {
                out.insert(k.clone(), vec![s.clone()]);
            }
            Value::Array(arr) => {
                let mut cols = Vec::with_capacity(arr.len());
                for item in arr {
                    let s = item.as_str().ok_or_else(|| {
                        format!("column_map_json entry `{k}` must contain only string column names")
                    })?;
                    cols.push(s.to_owned());
                }
                if cols.is_empty() {
                    return Err(format!("column_map_json entry `{k}` must not be empty"));
                }
                out.insert(k.clone(), cols);
            }
            _ => {
                return Err(format!(
                    "column_map_json entry `{k}` must be a column name string or array of column names"
                ));
            }
        }
    }
    Ok(out)
}

fn describe_var_type(model: &Model, var: &VarDecl) -> String {
    let base = match var.ty.dtype {
        Dtype::Real => match var.ty.support {
            Support::Lower(e) if const_expr_as_f64(model, e) == Some(0.0) => "positive".to_owned(),
            Support::Lower(_) => "lower-bounded real".to_owned(),
            Support::Upper(_) => "upper-bounded real".to_owned(),
            Support::Interval(_, _) => "interval real".to_owned(),
            _ => "real".to_owned(),
        },
        Dtype::Int => "int".to_owned(),
        Dtype::Bool => "bool".to_owned(),
        Dtype::Index(codomain) => {
            let g_name = model.dim(codomain).map_or("?", |d| d.name.as_str());
            format!("index[{g_name}]")
        }
    };
    if var.ty.dims.is_empty() {
        base
    } else {
        let dims: Vec<&str> = var
            .ty
            .dims
            .iter()
            .map(|&d| model.dim(d).map_or("?", |dim| dim.name.as_str()))
            .collect();
        format!("{base}[{}]", dims.join(", "))
    }
}

fn const_expr_as_f64(model: &Model, expr_id: numenomics_model::ExprId) -> Option<f64> {
    let node = model.exprs.get(expr_id)?;
    if let ExprKind::Atom {
        atom: Atom::Const(lit),
        ..
    } = &node.kind
    {
        match *lit {
            Literal::Real(v) => Some(v),
            #[allow(clippy::cast_precision_loss)]
            Literal::Int(i) => Some(i as f64),
            Literal::Bool(_) => None,
        }
    } else {
        None
    }
}

fn validate_real_support(
    model: &Model,
    var: &VarDecl,
    val: f64,
    csv_row: usize,
    col_name: &str,
) -> Result<(), String> {
    match var.ty.support {
        Support::Lower(lo_expr) => {
            if let Some(lo) = const_expr_as_f64(model, lo_expr)
                && val <= lo
            {
                return Err(format!(
                    "value {val} at row {csv_row}, column `{col_name}` violates support `{}` (must be > {lo})",
                    describe_var_type(model, var)
                ));
            }
        }
        Support::Upper(hi_expr) => {
            if let Some(hi) = const_expr_as_f64(model, hi_expr)
                && val >= hi
            {
                return Err(format!(
                    "value {val} at row {csv_row}, column `{col_name}` violates support `{}` (must be < {hi})",
                    describe_var_type(model, var)
                ));
            }
        }
        Support::Interval(lo_expr, hi_expr) => {
            if let Some(lo) = const_expr_as_f64(model, lo_expr)
                && val <= lo
            {
                return Err(format!(
                    "value {val} at row {csv_row}, column `{col_name}` violates lower bound > {lo} for `{}`",
                    describe_var_type(model, var)
                ));
            }
            if let Some(hi) = const_expr_as_f64(model, hi_expr)
                && val >= hi
            {
                return Err(format!(
                    "value {val} at row {csv_row}, column `{col_name}` violates upper bound < {hi} for `{}`",
                    describe_var_type(model, var)
                ));
            }
        }
        _ => {}
    }
    Ok(())
}

fn record_dim(
    model: &Model,
    dims_out: &mut BTreeMap<String, usize>,
    dim_id: DimId,
    inferred: usize,
    ctx: &str,
) -> Result<(), String> {
    let Some(dim) = model.dim(dim_id) else {
        return Ok(());
    };
    match &dim.size {
        Size::Static(expected) => {
            if inferred != *expected {
                return Err(format!(
                    "dimension `{}` for {ctx} has inferred size {inferred}, expected static size {expected}",
                    dim.name
                ));
            }
            dims_out.insert(dim.name.clone(), *expected);
        }
        Size::Dynamic(dyn_name) => {
            let key = dyn_name.clone();
            if let Some(&prev) = dims_out.get(&key)
                && prev != inferred
            {
                return Err(format!(
                    "dimension `{key}` conflict for {ctx}: inferred {inferred}, previously bound as {prev}"
                ));
            }
            dims_out.insert(key, inferred);
        }
    }
    Ok(())
}

fn parse_real_cell(
    raw: &str,
    csv_row: usize,
    col_name: &str,
    model: &Model,
    var: &VarDecl,
) -> Result<f64, String> {
    let trimmed = raw.trim();
    if is_missing_or_nonfinite_token(trimmed) {
        return Err(format!(
            "missing or non-finite value `{trimmed}` at row {csv_row}, column `{col_name}`"
        ));
    }
    let val = trimmed.parse::<f64>().map_err(|_| {
        format!(
            "cannot auto-encode string/categorical value `{trimmed}` at row {csv_row}, column `{col_name}` \
             bound to `{}: {}`: statistical contrast coding (dummy, one-hot, effect, or Helmert coding) \
             must stay explicit (matching Stan); automatic label encoding is strictly restricted to \
             hierarchical group IDs declared as `index[Group][Obs]`",
            var.name,
            describe_var_type(model, var)
        )
    })?;
    if !val.is_finite() {
        return Err(format!(
            "non-finite numeric value `{trimmed}` at row {csv_row}, column `{col_name}`"
        ));
    }
    validate_real_support(model, var, val, csv_row, col_name)?;
    Ok(val)
}

fn parse_int_cell(
    raw: &str,
    csv_row: usize,
    col_name: &str,
    model: &Model,
    var: &VarDecl,
) -> Result<i64, String> {
    let trimmed = raw.trim();
    if is_missing_or_nonfinite_token(trimmed) {
        return Err(format!(
            "missing or non-finite value `{trimmed}` at row {csv_row}, column `{col_name}`"
        ));
    }
    trimmed.parse::<i64>().map_err(|_| {
        format!(
            "expected integer at row {csv_row}, column `{col_name}` bound to `{}: {}`, got `{trimmed}` \
             (categorical string auto-encoding is strictly restricted to `index[Group][Obs]`)",
            var.name,
            describe_var_type(model, var)
        )
    })
}

fn parse_bool_cell(
    raw: &str,
    csv_row: usize,
    col_name: &str,
    var: &VarDecl,
) -> Result<bool, String> {
    let trimmed = raw.trim();
    if is_missing_or_nonfinite_token(trimmed) {
        return Err(format!(
            "missing or non-finite value `{trimmed}` at row {csv_row}, column `{col_name}`"
        ));
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "true" | "1" => Ok(true),
        "false" | "0" => Ok(false),
        _ => Err(format!(
            "expected boolean (true/false/1/0) at row {csv_row}, column `{col_name}` bound to `{}`, got `{trimmed}`",
            var.name
        )),
    }
}

/// Finds indexed design-matrix columns matching `X[0]`, `X_0`, or `X.0` (sorted by numeric index).
fn find_prefixed_matrix_columns(headers: &[String], var_name: &str) -> Vec<(usize, String)> {
    let mut matches: Vec<(usize, usize, String)> = Vec::new();
    for (col_idx, h) in headers.iter().enumerate() {
        let idx_opt = h.strip_prefix(var_name).and_then(|rest| {
            if let Some(inner) = rest.strip_prefix('[').and_then(|r| r.strip_suffix(']')) {
                inner.parse::<usize>().ok()
            } else if let Some(inner) = rest.strip_prefix('_').or_else(|| rest.strip_prefix('.')) {
                inner.parse::<usize>().ok()
            } else {
                None
            }
        });
        if let Some(parsed_k) = idx_opt {
            matches.push((parsed_k, col_idx, h.clone()));
        }
    }
    matches.sort_by_key(|(k, col_idx, _)| (*k, *col_idx));
    matches
        .into_iter()
        .map(|(_, col_idx, name)| (col_idx, name))
        .collect()
}

struct IndexColumnRaw<'a> {
    var: &'a VarDecl,
    col_name: String,
    raw_cells: Vec<&'a str>,
    parsed_ints: Option<Vec<i64>>,
}

/// Pure-Rust core for [`parse_tabular_for_model`]: parses CSV/TSV text directly against a `.num`
/// model's declared data signature, returning `{ data_json, dims, group_encodings, warnings, ... }`.
///
/// # Errors
/// Returns an error string on CSV/TSV syntax errors, missing/NA/NaN values, model compilation
/// failures, missing required data columns, dimension conflicts, or string/categorical columns
/// bound to non-`index[Group][Obs]` data declarations (such as `real[...]` / design matrices).
#[allow(clippy::too_many_lines)]
pub fn parse_tabular_for_model_json(
    tabular_text: &str,
    model_src: &str,
    model: Option<&str>,
    column_map_json: Option<&str>,
) -> Result<String, String> {
    let compiled = compile_source(model_src, &ModuleRegistry::new(), model)
        .map_err(|e| format!("failed to compile .num model: {e}"))?;
    let table = parse_delimited_table(tabular_text)?;
    let col_map = parse_column_map(column_map_json)?;

    let header_index: BTreeMap<&str, usize> = table
        .headers
        .iter()
        .enumerate()
        .map(|(i, h)| (h.as_str(), i))
        .collect();

    let data_vars: Vec<&VarDecl> = compiled
        .vars
        .iter()
        .filter(|v| v.kind == VarKind::Data)
        .collect();

    // First resolve explicit + exact-name bindings for scalar and 1D variables so we know
    // which columns remain unused if a single 2D design matrix exists.
    let mut used_cols: BTreeSet<usize> = BTreeSet::new();
    let mut bound_cols_for_var: BTreeMap<String, Vec<(usize, String)>> = BTreeMap::new();
    let mut unbound_2d_vars: Vec<&VarDecl> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();

    for &var in &data_vars {
        let rank = var.ty.dims.len();
        if rank > 2 {
            return Err(format!(
                "tabular CSV/TSV import does not support rank-{rank} data declaration `{}: {}`",
                var.name,
                describe_var_type(&compiled, var)
            ));
        }

        if let Some(mapped) = col_map.get(&var.name) {
            if rank <= 1 && mapped.len() != 1 {
                return Err(format!(
                    "column_map_json for rank-{rank} data `{}` must specify exactly 1 column, got {}",
                    var.name,
                    mapped.len()
                ));
            }
            let mut cols = Vec::with_capacity(mapped.len());
            for name in mapped {
                let &idx = header_index.get(name.as_str()).ok_or_else(|| {
                    format!(
                        "column_map_json maps `{}` to column `{name}`, which does not exist in header {:?}",
                        var.name, table.headers
                    )
                })?;
                used_cols.insert(idx);
                cols.push((idx, name.clone()));
            }
            bound_cols_for_var.insert(var.name.clone(), cols);
            continue;
        }

        match rank {
            0 | 1 => {
                if let Some(&idx) = header_index.get(var.name.as_str()) {
                    used_cols.insert(idx);
                    bound_cols_for_var.insert(var.name.clone(), vec![(idx, var.name.clone())]);
                } else {
                    return Err(format!(
                        "missing required column `{}` for model data declaration `{}: {}` (available columns: {:?})",
                        var.name,
                        var.name,
                        describe_var_type(&compiled, var),
                        table.headers
                    ));
                }
            }
            2 => {
                let prefixed = find_prefixed_matrix_columns(&table.headers, &var.name);
                if !prefixed.is_empty() {
                    for &(idx, _) in &prefixed {
                        used_cols.insert(idx);
                    }
                    bound_cols_for_var.insert(var.name.clone(), prefixed);
                } else if let Some(&idx) = header_index.get(var.name.as_str()) {
                    used_cols.insert(idx);
                    bound_cols_for_var.insert(var.name.clone(), vec![(idx, var.name.clone())]);
                } else {
                    unbound_2d_vars.push(var);
                }
            }
            _ => {
                return Err(format!(
                    "tabular CSV/TSV import does not support rank-{rank} data declaration `{}: {}`",
                    var.name,
                    describe_var_type(&compiled, var)
                ));
            }
        }
    }

    // If a single 2D design matrix wasn't matched by prefix/map, bind remaining tabular columns to it
    // (still enforcing strict numeric validation and rejecting any categorical string column!).
    if unbound_2d_vars.len() == 1 {
        let var = unbound_2d_vars[0];
        let remaining: Vec<(usize, String)> = table
            .headers
            .iter()
            .enumerate()
            .filter(|(idx, _)| !used_cols.contains(idx))
            .map(|(idx, name)| (idx, name.clone()))
            .collect();
        if remaining.is_empty() {
            return Err(format!(
                "missing columns for 2D design matrix `{}: {}` (provide columns named `{}[0], {}[1], ...` or a column_map_json)",
                var.name,
                describe_var_type(&compiled, var),
                var.name,
                var.name
            ));
        }
        let col_names: Vec<&str> = remaining.iter().map(|(_, n)| n.as_str()).collect();
        warnings.push(format!(
            "bound remaining tabular columns {col_names:?} to 2D data variable `{}`",
            var.name
        ));
        for &(idx, _) in &remaining {
            used_cols.insert(idx);
        }
        bound_cols_for_var.insert(var.name.clone(), remaining);
    } else if unbound_2d_vars.len() > 1 {
        let names: Vec<&str> = unbound_2d_vars.iter().map(|v| v.name.as_str()).collect();
        return Err(format!(
            "multiple 2D data declarations ({names:?}) could not be matched automatically; \
             name columns as `var[0], var[1], ...` or pass `column_map_json`"
        ));
    }

    for (idx, h) in table.headers.iter().enumerate() {
        if !used_cols.contains(&idx) {
            warnings.push(format!(
                "ignoring unused tabular column `{h}` (not declared as data in model `{}`)",
                compiled.name
            ));
        }
    }

    let n_rows = table.rows.len();
    let mut dims_out: BTreeMap<String, usize> = BTreeMap::new();
    let mut group_encodings: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut dim_encodings: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut data_fields: Map<String, Value> = Map::new();

    // Pre-pass for all 1D `index[Group][Obs]` columns grouped by shared codomain `DimId`:
    // builds ONE unified sorted categorical dictionary per codomain dimension (or unified
    // 0-based integer domain) and rejects mixing raw integer IDs with string labels for the
    // same codomain dimension.
    let mut index_vars_by_codomain: BTreeMap<DimId, Vec<&VarDecl>> = BTreeMap::new();
    for &var in &data_vars {
        if var.ty.dims.len() == 1
            && let Dtype::Index(codomain_dim) = var.ty.dtype
        {
            index_vars_by_codomain
                .entry(codomain_dim)
                .or_default()
                .push(var);
        }
    }

    for (codomain_dim, vars_for_dim) in index_vars_by_codomain {
        let dim_name = compiled
            .dim(codomain_dim)
            .map_or_else(|| format!("dim_{}", codomain_dim.0), |d| d.name.clone());

        let mut col_raws: Vec<IndexColumnRaw<'_>> = Vec::with_capacity(vars_for_dim.len());
        let mut first_int_col: Option<String> = None;
        let mut first_str_col: Option<String> = None;

        for &var in &vars_for_dim {
            let cols = bound_cols_for_var.get(&var.name).ok_or_else(|| {
                format!("internal binding error: missing columns for `{}`", var.name)
            })?;
            if cols.len() != 1 {
                return Err(format!(
                    "1D data `{}` must map to exactly 1 column, got {}",
                    var.name,
                    cols.len()
                ));
            }
            let (col_idx, ref col_name) = cols[0];
            let obs_dim = var.ty.dims[0];
            record_dim(&compiled, &mut dims_out, obs_dim, n_rows, &var.name)?;

            let mut raw_cells = Vec::with_capacity(n_rows);
            for (r, row) in table.rows.iter().enumerate() {
                let cell = row[col_idx].trim();
                if is_missing_or_nonfinite_token(cell) {
                    return Err(format!(
                        "missing or non-finite group label `{cell}` at row {}, column `{col_name}`",
                        r + 2
                    ));
                }
                raw_cells.push(cell);
            }
            let parsed_ints: Option<Vec<i64>> =
                raw_cells.iter().map(|c| c.parse::<i64>().ok()).collect();
            if parsed_ints.is_some() {
                if first_int_col.is_none() {
                    first_int_col = Some(col_name.clone());
                }
            } else if first_str_col.is_none() {
                first_str_col = Some(col_name.clone());
            }
            col_raws.push(IndexColumnRaw {
                var,
                col_name: col_name.clone(),
                raw_cells,
                parsed_ints,
            });
        }

        if let (Some(int_col), Some(str_col)) = (first_int_col, first_str_col) {
            return Err(format!(
                "cannot mix raw integer IDs (column `{int_col}`) and categorical string labels \
                 (column `{str_col}`) for shared index dimension `{dim_name}`; supply either \
                 consistent string labels or consistent 0-based integer indices across all columns \
                 targeting `{dim_name}`"
            ));
        }

        if col_raws.iter().all(|c| c.parsed_ints.is_some()) {
            let mut global_min = i64::MAX;
            let mut global_max = 0_i64;
            for col in &col_raws {
                let Some(ints) = col.parsed_ints.as_ref() else {
                    continue;
                };
                if let Some((r, &neg)) = ints.iter().enumerate().find(|(_, v)| **v < 0) {
                    return Err(format!(
                        "negative group index {neg} at row {}, column `{}` bound to `{}`",
                        r + 2,
                        col.col_name,
                        describe_var_type(&compiled, col.var)
                    ));
                }
                if let Some(&mn) = ints.iter().min() {
                    global_min = global_min.min(mn);
                }
                if let Some(&mx) = ints.iter().max() {
                    global_max = global_max.max(mx);
                }
            }
            let inferred_g = usize::try_from(global_max)
                .ok()
                .and_then(|m| m.checked_add(1))
                .ok_or_else(|| format!("group index overflow for index dimension `{dim_name}`"))?;
            if global_min >= 1 {
                warnings.push(format!(
                    "integer group IDs for `{dim_name}` start at {global_min}; \
                     kept verbatim as 0-based `.num` indices (inferred group dimension = {inferred_g})"
                ));
            }
            record_dim(
                &compiled,
                &mut dims_out,
                codomain_dim,
                inferred_g,
                &dim_name,
            )?;
            for col in col_raws {
                if let Some(ints) = col.parsed_ints {
                    data_fields.insert(
                        col.var.name.clone(),
                        Value::Array(ints.into_iter().map(Value::from).collect()),
                    );
                }
            }
        } else {
            // Unified sorted categorical dictionary across ALL `index[Group][Obs]` columns targeting `codomain_dim`.
            let mut unique_set: BTreeSet<String> = BTreeSet::new();
            for col in &col_raws {
                for &cell in &col.raw_cells {
                    unique_set.insert(cell.to_owned());
                }
            }
            let unique_sorted: Vec<String> = unique_set.into_iter().collect();
            let mut label_to_idx: BTreeMap<&str, i64> = BTreeMap::new();
            for (idx, lbl) in unique_sorted.iter().enumerate() {
                let idx_i64 = i64::try_from(idx).map_err(|_| {
                    format!("group count overflow for index dimension `{dim_name}`")
                })?;
                label_to_idx.insert(lbl.as_str(), idx_i64);
            }
            let g = unique_sorted.len();
            record_dim(&compiled, &mut dims_out, codomain_dim, g, &dim_name)?;
            dim_encodings.insert(dim_name, unique_sorted.clone());
            for col in col_raws {
                let encoded: Vec<Value> = col
                    .raw_cells
                    .iter()
                    .map(|c| Value::from(label_to_idx[*c]))
                    .collect();
                group_encodings.insert(col.var.name.clone(), unique_sorted.clone());
                data_fields.insert(col.var.name.clone(), Value::Array(encoded));
            }
        }
    }

    for &var in &data_vars {
        let cols = bound_cols_for_var
            .get(&var.name)
            .ok_or_else(|| format!("internal binding error: missing columns for `{}`", var.name))?;

        match var.ty.dims.len() {
            0 => {
                if cols.len() != 1 {
                    return Err(format!(
                        "scalar data `{}` must map to exactly 1 column, got {}",
                        var.name,
                        cols.len()
                    ));
                }
                let (col_idx, ref col_name) = cols[0];
                let first_val = match var.ty.dtype {
                    Dtype::Real => {
                        let v0 =
                            parse_real_cell(&table.rows[0][col_idx], 2, col_name, &compiled, var)?;
                        for (r, row) in table.rows.iter().enumerate().skip(1) {
                            let vr =
                                parse_real_cell(&row[col_idx], r + 2, col_name, &compiled, var)?;
                            if vr.to_bits() != v0.to_bits() {
                                return Err(format!(
                                    "column `{col_name}` bound to scalar `{}` has varying values ({v0} vs {vr} at row {})",
                                    var.name,
                                    r + 2
                                ));
                            }
                        }
                        Value::from(v0)
                    }
                    Dtype::Int => {
                        let v0 =
                            parse_int_cell(&table.rows[0][col_idx], 2, col_name, &compiled, var)?;
                        for (r, row) in table.rows.iter().enumerate().skip(1) {
                            let vr =
                                parse_int_cell(&row[col_idx], r + 2, col_name, &compiled, var)?;
                            if vr != v0 {
                                return Err(format!(
                                    "column `{col_name}` bound to scalar `{}` has varying values ({v0} vs {vr} at row {})",
                                    var.name,
                                    r + 2
                                ));
                            }
                        }
                        Value::from(v0)
                    }
                    Dtype::Bool => {
                        let v0 = parse_bool_cell(&table.rows[0][col_idx], 2, col_name, var)?;
                        for (r, row) in table.rows.iter().enumerate().skip(1) {
                            let vr = parse_bool_cell(&row[col_idx], r + 2, col_name, var)?;
                            if vr != v0 {
                                return Err(format!(
                                    "column `{col_name}` bound to scalar `{}` has varying values at row {}",
                                    var.name,
                                    r + 2
                                ));
                            }
                        }
                        Value::from(v0)
                    }
                    Dtype::Index(_) => {
                        return Err(format!(
                            "scalar index data `{}` is not supported for tabular import",
                            var.name
                        ));
                    }
                };
                data_fields.insert(var.name.clone(), first_val);
            }
            1 => {
                if cols.len() != 1 {
                    return Err(format!(
                        "1D data `{}` must map to exactly 1 column, got {}",
                        var.name,
                        cols.len()
                    ));
                }
                let (col_idx, ref col_name) = cols[0];
                let obs_dim = var.ty.dims[0];
                record_dim(&compiled, &mut dims_out, obs_dim, n_rows, &var.name)?;

                match var.ty.dtype {
                    Dtype::Index(_) => {
                        // Already bound with unified shared codomain dictionary in the pre-pass above.
                    }
                    Dtype::Real => {
                        let mut vals = Vec::with_capacity(n_rows);
                        for (r, row) in table.rows.iter().enumerate() {
                            let v =
                                parse_real_cell(&row[col_idx], r + 2, col_name, &compiled, var)?;
                            vals.push(Value::from(v));
                        }
                        data_fields.insert(var.name.clone(), Value::Array(vals));
                    }
                    Dtype::Int => {
                        let mut vals = Vec::with_capacity(n_rows);
                        for (r, row) in table.rows.iter().enumerate() {
                            let v = parse_int_cell(&row[col_idx], r + 2, col_name, &compiled, var)?;
                            vals.push(Value::from(v));
                        }
                        data_fields.insert(var.name.clone(), Value::Array(vals));
                    }
                    Dtype::Bool => {
                        let mut vals = Vec::with_capacity(n_rows);
                        for (r, row) in table.rows.iter().enumerate() {
                            let v = parse_bool_cell(&row[col_idx], r + 2, col_name, var)?;
                            vals.push(Value::from(v));
                        }
                        data_fields.insert(var.name.clone(), Value::Array(vals));
                    }
                }
            }
            2 => {
                let row_dim = var.ty.dims[0];
                let col_dim = var.ty.dims[1];
                record_dim(&compiled, &mut dims_out, row_dim, n_rows, &var.name)?;
                record_dim(&compiled, &mut dims_out, col_dim, cols.len(), &var.name)?;

                let mut matrix_rows = Vec::with_capacity(n_rows);
                for (r, row) in table.rows.iter().enumerate() {
                    let mut out_row = Vec::with_capacity(cols.len());
                    for &(col_idx, ref col_name) in cols {
                        let cell_val = match var.ty.dtype {
                            Dtype::Real => Value::from(parse_real_cell(
                                &row[col_idx],
                                r + 2,
                                col_name,
                                &compiled,
                                var,
                            )?),
                            Dtype::Int => Value::from(parse_int_cell(
                                &row[col_idx],
                                r + 2,
                                col_name,
                                &compiled,
                                var,
                            )?),
                            Dtype::Bool => {
                                Value::from(parse_bool_cell(&row[col_idx], r + 2, col_name, var)?)
                            }
                            Dtype::Index(_) => {
                                return Err(format!(
                                    "2D index matrix `{}` is not supported for tabular import",
                                    var.name
                                ));
                            }
                        };
                        out_row.push(cell_val);
                    }
                    matrix_rows.push(Value::Array(out_row));
                }
                data_fields.insert(var.name.clone(), Value::Array(matrix_rows));
            }
            rank => {
                return Err(format!(
                    "tabular CSV/TSV import does not support rank-{rank} data declaration `{}: {}`",
                    var.name,
                    describe_var_type(&compiled, var)
                ));
            }
        }
    }

    // Build final `data_json` object with `dims` + all bound data variables.
    let mut root_obj = Map::new();
    let dims_map: Map<String, Value> = dims_out
        .iter()
        .map(|(k, &v)| (k.clone(), Value::from(v)))
        .collect();
    root_obj.insert("dims".to_owned(), Value::Object(dims_map));
    for (k, v) in data_fields {
        root_obj.insert(k, v);
    }
    let data_json = serde_json::to_string(&Value::Object(root_obj)).map_err(|e| e.to_string())?;

    let resp = TabularImportResponse {
        data_json,
        dims: dims_out,
        group_encodings,
        dim_encodings,
        warnings,
        delimiter: if table.delimiter == '\t' { "\t" } else { "," },
        n_rows,
        columns: table.headers,
    };
    serde_json::to_string(&resp).map_err(|e| e.to_string())
}

/// Parses CSV or TSV tabular text directly against a `.num` model's declared data signature.
///
/// Auto-encodes categorical/string columns **strictly** for `index[Group][Obs]` hierarchical
/// group declarations (sorted unique labels -> `0..G-1`, returning `group_encodings`), and
/// strictly rejects string/categorical columns bound to `real[...]` / `positive[...]` / design
/// matrix predictors so statistical contrast coding remains explicit.
///
/// # Errors
/// Returns a `JsValue` error string on parse, NA/NaN, type, support, or contrast-coding errors.
#[wasm_bindgen]
#[allow(clippy::needless_pass_by_value)]
pub fn parse_tabular_for_model(
    tabular_text: &str,
    model_src: &str,
    model: Option<String>,
    column_map_json: Option<String>,
) -> Result<String, JsValue> {
    parse_tabular_for_model_json(
        tabular_text,
        model_src,
        model.as_deref(),
        column_map_json.as_deref(),
    )
    .map_err(|e| JsValue::from_str(&e))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ppl::sample_num_json;

    const SCHOOLS_MODEL: &str = r"
model schools[School, Obs](
    school: index[School][Obs],
    y: real[Obs]
) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(5)
    sigma: positive ~ exponential(1)
    plate g in School {
        alpha[g] ~ normal(mu, tau)
    }
    plate i in Obs {
        observe y[i] ~ normal(alpha[school[i]], sigma)
    }
}
";

    const DESIGN_MATRIX_MODEL: &str = r"
model hier_reg[Group, K, Obs](
    X: real[Obs, K],
    group: index[Group][Obs],
    y: real[Obs]
) {
    mu: real[K] ~ normal(0, 5)
    sigma: positive ~ half_normal(2)
    plate g in Group {
        alpha[g] ~ normal(0, 2)
    }
    plate i in Obs {
        observe y[i] ~ normal(alpha[group[i]] + dot(X[i], mu), sigma)
    }
}
";

    #[test]
    fn tabular_auto_encodes_index_group_strings_deterministically_and_runs_end_to_end() {
        // Quoted RFC-4180 labels with embedded comma and escaped quote, unsorted in CSV.
        let csv = "school,y\n\"Lincoln, High\",12.5\nAdams,8.0\n\"Lincoln, High\",14.0\n\"O\"\"Brien\",-1.5\nAdams,7.5\n";
        let raw = parse_tabular_for_model_json(csv, SCHOOLS_MODEL, Some("schools"), None)
            .expect("parse schools csv");
        let v: Value = serde_json::from_str(&raw).expect("valid JSON");

        assert_eq!(v["delimiter"], ",");
        assert_eq!(v["n_rows"], 5);
        assert_eq!(v["dims"]["School"], 3);
        assert_eq!(v["dims"]["Obs"], 5);
        // Sorted lexicographically: "Adams" -> 0, "Lincoln, High" -> 1, "O\"Brien" -> 2
        assert_eq!(
            v["group_encodings"]["school"],
            serde_json::json!(["Adams", "Lincoln, High", "O\"Brien"])
        );

        let data_json = v["data_json"].as_str().expect("data_json");
        let data_v: Value = serde_json::from_str(data_json).expect("valid data_json");
        assert_eq!(data_v["school"], serde_json::json!([1, 0, 1, 2, 0]));
        assert_eq!(data_v["y"], serde_json::json!([12.5, 8.0, 14.0, -1.5, 7.5]));

        // End-to-end: emitted data_json feeds directly into sample_num_json!
        let sample_raw = sample_num_json(
            SCHOOLS_MODEL,
            data_json,
            Some("schools"),
            2,
            30,
            30,
            42,
            None,
        )
        .expect("sample with imported data_json");
        let sv: Value = serde_json::from_str(&sample_raw).expect("sample JSON");
        assert_eq!(sv["total_draws"], 60);
    }

    #[test]
    fn tabular_auto_detects_tsv_and_parses_numeric_design_matrix() {
        let tsv = "X[0]\tX[1]\tgroup\ty\n1.0\t-0.5\tWest\t2.1\n1.0\t0.5\tEast\t3.4\n1.0\t1.5\tWest\t4.2\n";
        let raw = parse_tabular_for_model_json(tsv, DESIGN_MATRIX_MODEL, None, None)
            .expect("parse design matrix tsv");
        let v: Value = serde_json::from_str(&raw).expect("valid JSON");

        assert_eq!(v["delimiter"], "\t");
        assert_eq!(v["dims"]["Obs"], 3);
        assert_eq!(v["dims"]["K"], 2);
        assert_eq!(v["dims"]["Group"], 2);
        assert_eq!(
            v["group_encodings"]["group"],
            serde_json::json!(["East", "West"])
        );

        let data_v: Value =
            serde_json::from_str(v["data_json"].as_str().expect("data_json")).expect("data_json");
        assert_eq!(
            data_v["X"],
            serde_json::json!([[1.0, -0.5], [1.0, 0.5], [1.0, 1.5]])
        );
        assert_eq!(data_v["group"], serde_json::json!([1, 0, 1]));
    }

    #[test]
    fn tabular_strictly_rejects_categorical_strings_for_real_positive_and_design_matrix() {
        // 1. Categorical predictor bound to `real[Obs]` -> MUST REJECT with contrast-coding message.
        let lin_model = r"
model lin[Obs](x: real[Obs], y: real[Obs]) {
    b ~ normal(0, 2)
    plate i in Obs { observe y[i] ~ normal(b * x[i], 1) }
}
";
        let csv_real = "x,y\ncontrol,1.0\ntreatment,2.5\n";
        let err_real = parse_tabular_for_model_json(csv_real, lin_model, None, None).unwrap_err();
        assert!(
            err_real.contains("contrast coding")
                && err_real.contains("row 2")
                && err_real.contains("`x`"),
            "unexpected error for real[Obs] string: {err_real}"
        );

        // 2. Categorical string bound to `positive[Obs]` -> MUST REJECT.
        let pos_model = r"
model pos[Obs](se: positive[Obs], y: real[Obs]) {
    mu ~ normal(0, 5)
    plate i in Obs { observe y[i] ~ normal(mu, se[i]) }
}
";
        let csv_pos_str = "se,y\nhigh,1.0\nlow,2.0\n";
        let err_pos_str =
            parse_tabular_for_model_json(csv_pos_str, pos_model, None, None).unwrap_err();
        assert!(
            err_pos_str.contains("contrast coding") && err_pos_str.contains("`se`"),
            "unexpected error for positive[Obs] string: {err_pos_str}"
        );
        // Also verify non-positive numeric value rejected for `positive[Obs]`.
        let csv_pos_neg = "se,y\n0.5,1.0\n0.0,2.0\n";
        let err_pos_neg =
            parse_tabular_for_model_json(csv_pos_neg, pos_model, None, None).unwrap_err();
        assert!(
            err_pos_neg.contains("row 3") && err_pos_neg.contains("positive"),
            "unexpected error for non-positive value: {err_pos_neg}"
        );

        // 3. Categorical string inside 2D design matrix `X: real[Obs, K]` -> MUST REJECT.
        let csv_design = "X[0],X[1],group,y\n1.0,urban,North,2.1\n1.0,rural,South,3.4\n";
        let err_design =
            parse_tabular_for_model_json(csv_design, DESIGN_MATRIX_MODEL, None, None).unwrap_err();
        assert!(
            err_design.contains("contrast coding")
                && err_design.contains("row 2")
                && err_design.contains("`X[1]`")
                && err_design.contains("`X: real[Obs, K]`"),
            "unexpected error for design matrix string: {err_design}"
        );

        // 4. Unprefixed leftover column containing strings bound to 2D design matrix -> MUST REJECT.
        let csv_unprefixed = "intercept,region,group,y\n1.0,urban,North,2.1\n1.0,rural,South,3.4\n";
        let err_unprefixed =
            parse_tabular_for_model_json(csv_unprefixed, DESIGN_MATRIX_MODEL, None, None)
                .unwrap_err();
        assert!(
            err_unprefixed.contains("contrast coding") && err_unprefixed.contains("`region`"),
            "unexpected error for unprefixed design matrix string: {err_unprefixed}"
        );
    }

    #[test]
    fn tabular_rejects_na_nan_and_malformed_rows_with_exact_locations() {
        let csv_na = "school,y\nA,1.0\nB,NA\n";
        let err_na = parse_tabular_for_model_json(csv_na, SCHOOLS_MODEL, None, None).unwrap_err();
        assert!(
            err_na.contains("row 3") && err_na.contains("`y`") && err_na.contains("NA"),
            "unexpected NA error: {err_na}"
        );

        let csv_nan = "school,y\nA,NaN\nB,2.0\n";
        let err_nan = parse_tabular_for_model_json(csv_nan, SCHOOLS_MODEL, None, None).unwrap_err();
        assert!(
            err_nan.contains("row 2") && err_nan.contains("`y`"),
            "unexpected NaN error: {err_nan}"
        );

        let csv_missing_group = "school,y\nA,1.0\n,2.0\n";
        let err_grp =
            parse_tabular_for_model_json(csv_missing_group, SCHOOLS_MODEL, None, None).unwrap_err();
        assert!(
            err_grp.contains("row 3") && err_grp.contains("`school`"),
            "unexpected missing group error: {err_grp}"
        );

        let csv_ragged = "school,y\nA,1.0\nB,2.0,3.0\n";
        let err_ragged =
            parse_tabular_for_model_json(csv_ragged, SCHOOLS_MODEL, None, None).unwrap_err();
        assert!(
            err_ragged.contains("row 3") && err_ragged.contains("expected 2"),
            "unexpected ragged error: {err_ragged}"
        );
    }

    #[test]
    fn tabular_shares_unified_categorical_dictionary_across_columns_with_same_codomain() {
        let match_model = r"
model bradley_terry[Team, Match](
    home_team: index[Team][Match],
    away_team: index[Team][Match],
    y: real[Match]
) {
    sigma: positive ~ exponential(1)
    plate t in Team {
        ability[t] ~ normal(0, 2)
    }
    plate m in Match {
        observe y[m] ~ normal(ability[home_team[m]] - ability[away_team[m]], sigma)
    }
}
";
        // home_team has {A, B}, away_team has {B, C} -> unified Team dictionary MUST be ["A", "B", "C"].
        let csv = "home_team,away_team,y\nA,B,1.2\nB,C,-0.5\n";
        let raw = parse_tabular_for_model_json(csv, match_model, Some("bradley_terry"), None)
            .expect("shared codomain parse");
        let v: Value = serde_json::from_str(&raw).expect("valid JSON");

        assert_eq!(v["dims"]["Team"], 3);
        assert_eq!(v["dims"]["Match"], 2);
        let expected_dict = serde_json::json!(["A", "B", "C"]);
        assert_eq!(v["dim_encodings"]["Team"], expected_dict);
        assert_eq!(v["group_encodings"]["home_team"], expected_dict);
        assert_eq!(v["group_encodings"]["away_team"], expected_dict);

        let data_v: Value =
            serde_json::from_str(v["data_json"].as_str().expect("data_json")).expect("data_json");
        // A -> 0, B -> 1, C -> 2; "B" must get identical ID (1) in both columns!
        assert_eq!(data_v["home_team"], serde_json::json!([0, 1]));
        assert_eq!(data_v["away_team"], serde_json::json!([1, 2]));

        // Mixing raw integer IDs and string labels for the same codomain dimension must be rejected.
        let mixed_csv = "home_team,away_team,y\n0,B,1.2\n1,C,-0.5\n";
        let mixed_err =
            parse_tabular_for_model_json(mixed_csv, match_model, Some("bradley_terry"), None)
                .unwrap_err();
        assert!(
            mixed_err.contains("cannot mix raw integer IDs") && mixed_err.contains("`Team`"),
            "unexpected mixed int/string error: {mixed_err}"
        );

        // Two integer columns with disjoint maxima ([0, 1] and [1, 2]) share unified max + 1 = 3.
        let int_csv = "home_team,away_team,y\n0,1,1.2\n1,2,-0.5\n";
        let int_v: Value = serde_json::from_str(
            &parse_tabular_for_model_json(int_csv, match_model, Some("bradley_terry"), None)
                .expect("shared int codomain"),
        )
        .expect("json");
        assert_eq!(int_v["dims"]["Team"], 3);
    }

    #[test]
    fn tabular_rejects_unsupported_rank_even_with_explicit_column_map() {
        let rank3_model = r"
model cube[A, B, C](T: real[A, B, C]) {
    mu ~ normal(0, 1)
    plate a in A {
        plate b in B {
            plate c in C {
                observe T[a, b, c] ~ normal(mu, 1)
            }
        }
    }
}
";
        let csv = "c0,c1\n1.0,2.0\n3.0,4.0\n";
        let err = parse_tabular_for_model_json(
            csv,
            rank3_model,
            Some("cube"),
            Some(r#"{"T":["c0","c1"]}"#),
        )
        .unwrap_err();
        assert!(
            err.contains("rank-3") && err.contains("`T"),
            "unexpected rank-3 error: {err}"
        );
    }

    #[test]
    fn tabular_preserves_final_quoted_empty_field_in_single_column_csv() {
        let one_col_model = r"
model single_y[Obs](y: real[Obs]) {
    mu ~ normal(0, 5)
    plate i in Obs {
        observe y[i] ~ normal(mu, 1)
    }
}
";
        // Trailing quoted empty field `""` (both without and with trailing newline) must be caught as missing!
        for csv in ["y\n1.0\n\"\"", "y\n1.0\n\"\"\n"] {
            let err = parse_tabular_for_model_json(csv, one_col_model, Some("single_y"), None)
                .unwrap_err();
            assert!(
                err.contains("missing or non-finite")
                    && err.contains("row 3")
                    && err.contains("`y`"),
                "expected missing-value rejection for `{csv:?}`, got: {err}"
            );
        }
    }
}

//! Unified model-typed tabular data importer shared across CLI, WASM, Python, R, and Julia.
//!
//! Converts delimited text (RFC-4180 CSV/TSV) or typed columnar tables (Parquet, `pandas`/`polars`/
//! `pyarrow` data frames, R `data.frame`/`tibble`, Julia `Tables.jl`) directly against a compiled
//! `.num` model's declared data signature under a strict statistical contract:
//!
//! - **Hierarchical Group IDs ONLY:** Categorical / string / factor columns auto-encode
//!   **strictly** when bound to `index[Group][Obs]` declarations, mapping unique labels
//!   deterministically to 0-based `.num` indices `0..G-1` and returning exact `group_encodings`,
//!   `dim_encodings`, and inferred `dims`.
//! - **NEVER Contrast Coding:** Strictly rejects string/categorical/factor columns bound to
//!   `real[...]`, `positive[...]`, `int[...]`, `bool[...]`, or 2D design matrices `real[Obs, K]`,
//!   explaining that statistical contrast coding (dummy, one-hot, effect, Helmert) must stay
//!   explicit (matching Stan).
//! - **Strict Hygiene:** Rejects empty tables, duplicate/empty column names, ragged columns,
//!   missing/NA/NaN/Inf values, and unsupported/mixed types with crisp row & column diagnostics.

use std::collections::{BTreeMap, BTreeSet};

use numenomics_model::{
    Atom, DimId, Dtype, ExprKind, FactorKind, FactorRole, Literal, Model, Size, Support, VarDecl,
    VarKind,
};
use numenomics_passes::BoundData;
use numenomics_syntax::{ModuleRegistry, compile_source};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::effects::root_var_id;
use crate::fit::{NumFit, PredictData, parse_bound_data_value};

/// Origin format of a [`TabularTable`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TabularFormat {
    /// Comma-separated values (RFC-4180).
    Csv,
    /// Tab-separated values (RFC-4180).
    Tsv,
    /// Apache Parquet columnar file.
    Parquet,
    /// In-memory host language table (`DataFrame`, `tibble`, `Tables.jl`, Arrow).
    DataFrame,
}

impl TabularFormat {
    /// Returns the delimiter string for text formats, or `""` for binary/in-memory tables.
    #[must_use]
    pub const fn delimiter_str(self) -> &'static str {
        match self {
            Self::Csv => ",",
            Self::Tsv => "\t",
            Self::Parquet | Self::DataFrame => "",
        }
    }

    /// Returns 1-based user-facing row number for 0-based data row index `r`.
    /// CSV/TSV files have a header on row 1, so data starts on row 2 (matching `#363`).
    #[must_use]
    const fn display_row(self, r: usize) -> usize {
        match self {
            Self::Csv | Self::Tsv => r + 2,
            Self::Parquet | Self::DataFrame => r + 1,
        }
    }
}

/// Typed columnar payload for one column in a [`TabularTable`].
#[derive(Debug, Clone, PartialEq)]
pub enum TabularColumnData {
    /// Floating-point column (`None` = missing/null).
    Float(Vec<Option<f64>>),
    /// Signed 64-bit integer column (`None` = missing/null).
    Int(Vec<Option<i64>>),
    /// Boolean column (`None` = missing/null).
    Bool(Vec<Option<bool>>),
    /// UTF-8 string column (`None` = missing/null).
    Str(Vec<Option<String>>),
    /// Explicit categorical / factor column with declared `levels` and 0-based `codes`.
    Categorical {
        /// Ordered unique category labels.
        levels: Vec<String>,
        /// 0-based indices into `levels` (`None` = missing/NA).
        codes: Vec<Option<usize>>,
    },
    /// Raw untyped text cells from CSV/TSV parsed according to each variable's `.num` type.
    Text(Vec<String>),
}

impl TabularColumnData {
    /// Number of rows in this column.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Float(v) => v.len(),
            Self::Int(v) => v.len(),
            Self::Bool(v) => v.len(),
            Self::Str(v) => v.len(),
            Self::Categorical { codes, .. } => codes.len(),
            Self::Text(v) => v.len(),
        }
    }

    /// Returns `true` if this column has 0 rows.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// A named column in a [`TabularTable`].
#[derive(Debug, Clone, PartialEq)]
pub struct TabularColumn {
    /// Column name (non-empty, unique within its table).
    pub name: String,
    /// Column values.
    pub data: TabularColumnData,
}

/// Column-oriented tabular dataset ready to bind against a `.num` [`Model`].
#[derive(Debug, Clone, PartialEq)]
pub struct TabularTable {
    /// Ordered columns.
    pub columns: Vec<TabularColumn>,
    /// Row count shared across all columns.
    pub n_rows: usize,
    /// Source format metadata.
    pub format: TabularFormat,
}

/// Result of binding a [`TabularTable`] against a `.num` [`Model`].
#[derive(Debug, Clone, Serialize)]
pub struct TabularImportResult {
    /// Ready-to-compile [`BoundData`] for native Rust callers (skipped in JSON serialization).
    #[serde(skip_serializing)]
    pub bound: BoundData,
    /// Canonical `.num` data JSON string (`{"dims": {...}, ...}`).
    pub data_json: String,
    /// Inferred and statically verified dimension sizes.
    pub dims: BTreeMap<String, usize>,
    /// Per-column deterministic group label dictionaries (`label = group_encodings[col][id]`).
    pub group_encodings: BTreeMap<String, Vec<String>>,
    /// Per-codomain-dimension unified group label dictionaries (`label = dim_encodings[Dim][id]`).
    pub dim_encodings: BTreeMap<String, Vec<String>>,
    /// Non-fatal informational warnings (e.g. ignored unused columns, 1-based integer ID notice).
    pub warnings: Vec<String>,
    /// Delimiter (`","`, `"\t"`, or `""` for binary/in-memory formats).
    pub delimiter: &'static str,
    /// Source tabular format.
    pub format: TabularFormat,
    /// Number of bound data rows.
    pub n_rows: usize,
    /// Ordered column names from the input table.
    pub columns: Vec<String>,
}

/// Result of binding a [`TabularTable`] as out-of-sample `newdata` for `predict`.
#[derive(Debug, Clone, Serialize)]
pub struct TabularPredictResult {
    /// Ready-to-evaluate [`PredictData`] for native Rust callers.
    #[serde(skip_serializing)]
    pub newdata: PredictData,
    /// Canonical `newdata` JSON string (`{"dims": {...}, ...}`).
    pub newdata_json: String,
    /// Inferred dimension sizes for prediction.
    pub dims: BTreeMap<String, usize>,
    /// Per-column group label dictionaries used to encode `index[Group][Obs]` columns.
    pub group_encodings: BTreeMap<String, Vec<String>>,
    /// Per-codomain-dimension group label dictionaries used to encode `index[Group][Obs]` columns.
    pub dim_encodings: BTreeMap<String, Vec<String>>,
    /// Non-fatal warnings.
    pub warnings: Vec<String>,
    /// Source tabular format.
    pub format: TabularFormat,
    /// Number of prediction rows.
    pub n_rows: usize,
    /// Ordered column names from the input table.
    pub columns: Vec<String>,
}

/// Wire sentinel key identifying a typed columnar tabular JSON payload.
pub const TABULAR_WIRE_KEY: &str = "__numenomics_tabular__";

impl TabularTable {
    /// Returns `true` if `val` is a typed columnar tabular JSON payload (`{"__numenomics_tabular__": true, ...}`).
    #[must_use]
    pub fn is_tabular_json_value(val: &Value) -> bool {
        val.as_object()
            .and_then(|o| o.get(TABULAR_WIRE_KEY))
            .and_then(Value::as_bool)
            .unwrap_or(false)
    }

    /// Parses RFC-4180 CSV or TSV text into a [`TabularTable`].
    ///
    /// # Errors
    /// Returns an error string on empty input, unclosed quotes, empty/duplicate headers,
    /// 0 data rows, or ragged row widths.
    pub fn from_delimited(raw: &str, forced_delimiter: Option<char>) -> Result<Self, String> {
        parse_delimited_table(raw, forced_delimiter)
    }

    /// Parses a typed columnar tabular JSON string (`{"__numenomics_tabular__": true, ...}`).
    ///
    /// # Errors
    /// Returns an error string if JSON parsing fails or the payload violates the columnar schema.
    pub fn from_json_str(raw: &str) -> Result<Self, String> {
        let val: Value =
            serde_json::from_str(raw).map_err(|e| format!("invalid tabular JSON payload: {e}"))?;
        Self::from_json_value(&val)
    }

    /// Parses a typed columnar tabular [`serde_json::Value`].
    ///
    /// Expected JSON schema:
    /// ```json
    /// {
    ///   "__numenomics_tabular__": true,
    ///   "format": "dataframe",
    ///   "n_rows": 3,
    ///   "columns": [
    ///     {"name": "school", "kind": "categorical", "levels": ["A", "B"], "codes": [0, 1, 0]},
    ///     {"name": "y", "kind": "float", "values": [1.0, 2.5, 3.0]}
    ///   ]
    /// }
    /// ```
    ///
    /// # Errors
    /// Returns an error string on malformed structure, unknown column kind, duplicate/empty column
    /// names, mismatched row counts, or invalid cell encodings.
    #[allow(clippy::too_many_lines)]
    pub fn from_json_value(val: &Value) -> Result<Self, String> {
        let obj = val
            .as_object()
            .ok_or_else(|| "tabular payload JSON root must be an object".to_owned())?;
        let format = match obj.get("format").and_then(Value::as_str) {
            Some("csv") => TabularFormat::Csv,
            Some("tsv") => TabularFormat::Tsv,
            Some("parquet") => TabularFormat::Parquet,
            Some("dataframe") | None => TabularFormat::DataFrame,
            Some(other) => {
                return Err(format!("unknown tabular format `{other}`"));
            }
        };
        let cols_val = obj
            .get("columns")
            .and_then(Value::as_array)
            .ok_or_else(|| "tabular payload must include a `columns` array".to_owned())?;
        if cols_val.is_empty() {
            return Err("tabular input has 0 columns".to_owned());
        }

        let explicit_n_rows = obj
            .get("n_rows")
            .map(|v| {
                v.as_u64()
                    .and_then(|u| usize::try_from(u).ok())
                    .ok_or_else(|| {
                        format!("tabular payload `n_rows` must be a non-negative integer, got {v}")
                    })
            })
            .transpose()?;

        let mut columns = Vec::with_capacity(cols_val.len());
        let mut seen = BTreeSet::new();
        let mut inferred_n_rows: Option<usize> = explicit_n_rows;

        for (idx, col_val) in cols_val.iter().enumerate() {
            let col_obj = col_val
                .as_object()
                .ok_or_else(|| format!("tabular column entry {} must be a JSON object", idx + 1))?;
            let name = col_obj
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| format!("tabular column {} is missing string `name`", idx + 1))?
                .trim()
                .to_owned();
            if name.is_empty() {
                return Err(format!("empty column header at column {}", idx + 1));
            }
            if !seen.insert(name.clone()) {
                return Err(format!("duplicate column header `{name}`"));
            }
            let kind = col_obj
                .get("kind")
                .and_then(Value::as_str)
                .ok_or_else(|| format!("tabular column `{name}` is missing string `kind`"))?;

            let data = match kind {
                "float" => {
                    let arr = col_obj
                        .get("values")
                        .and_then(Value::as_array)
                        .ok_or_else(|| format!("float column `{name}` requires `values` array"))?;
                    let mut out = Vec::with_capacity(arr.len());
                    for (r, item) in arr.iter().enumerate() {
                        match item {
                            Value::Null => out.push(None),
                            Value::Number(n) => {
                                let f = n.as_f64().ok_or_else(|| {
                                    format!(
                                        "non-representable float at row {}, column `{name}`",
                                        format.display_row(r)
                                    )
                                })?;
                                out.push(Some(f));
                            }
                            Value::String(s) if is_missing_or_nonfinite_token(s) => {
                                // Tagged non-finite sentinel (e.g. "NaN", "Inf", "-Inf") from host
                                // languages whose JSON serializer cannot emit non-finite numbers.
                                let lower = s.trim().to_ascii_lowercase();
                                if lower.contains("inf") {
                                    let f = if lower.starts_with('-') {
                                        f64::NEG_INFINITY
                                    } else {
                                        f64::INFINITY
                                    };
                                    out.push(Some(f));
                                } else if lower == "nan" {
                                    out.push(Some(f64::NAN));
                                } else {
                                    out.push(None);
                                }
                            }
                            other => {
                                return Err(format!(
                                    "expected numeric value in float column `{name}` at row {}, got {other}",
                                    format.display_row(r)
                                ));
                            }
                        }
                    }
                    TabularColumnData::Float(out)
                }
                "int" => {
                    let arr = col_obj
                        .get("values")
                        .and_then(Value::as_array)
                        .ok_or_else(|| format!("int column `{name}` requires `values` array"))?;
                    let mut out = Vec::with_capacity(arr.len());
                    for (r, item) in arr.iter().enumerate() {
                        match item {
                            Value::Null => out.push(None),
                            Value::Number(n) => {
                                if let Some(i) = n.as_i64() {
                                    out.push(Some(i));
                                } else if let Some(f) = n.as_f64()
                                    && is_exact_int_f64(f)
                                {
                                    #[allow(clippy::cast_possible_truncation)]
                                    let i = f as i64;
                                    #[allow(clippy::cast_precision_loss)]
                                    if (i as f64).to_bits() == f.to_bits() {
                                        out.push(Some(i));
                                    } else {
                                        return Err(format!(
                                            "integer out of 64-bit range at row {}, column `{name}`: {n}",
                                            format.display_row(r)
                                        ));
                                    }
                                } else {
                                    return Err(format!(
                                        "expected integer in int column `{name}` at row {}, got {n}",
                                        format.display_row(r)
                                    ));
                                }
                            }
                            other => {
                                return Err(format!(
                                    "expected integer in int column `{name}` at row {}, got {other}",
                                    format.display_row(r)
                                ));
                            }
                        }
                    }
                    TabularColumnData::Int(out)
                }
                "bool" => {
                    let arr = col_obj
                        .get("values")
                        .and_then(Value::as_array)
                        .ok_or_else(|| format!("bool column `{name}` requires `values` array"))?;
                    let mut out = Vec::with_capacity(arr.len());
                    for (r, item) in arr.iter().enumerate() {
                        match item {
                            Value::Null => out.push(None),
                            Value::Bool(b) => out.push(Some(*b)),
                            other => {
                                return Err(format!(
                                    "expected boolean in bool column `{name}` at row {}, got {other}",
                                    format.display_row(r)
                                ));
                            }
                        }
                    }
                    TabularColumnData::Bool(out)
                }
                "str" => {
                    let arr = col_obj
                        .get("values")
                        .and_then(Value::as_array)
                        .ok_or_else(|| format!("str column `{name}` requires `values` array"))?;
                    let mut out = Vec::with_capacity(arr.len());
                    for (r, item) in arr.iter().enumerate() {
                        match item {
                            Value::Null => out.push(None),
                            Value::String(s) => out.push(Some(s.clone())),
                            other => {
                                return Err(format!(
                                    "expected string in str column `{name}` at row {}, got {other}",
                                    format.display_row(r)
                                ));
                            }
                        }
                    }
                    TabularColumnData::Str(out)
                }
                "categorical" => {
                    let levels_arr =
                        col_obj
                            .get("levels")
                            .and_then(Value::as_array)
                            .ok_or_else(|| {
                                format!("categorical column `{name}` requires `levels` array")
                            })?;
                    let mut levels = Vec::with_capacity(levels_arr.len());
                    for (li, item) in levels_arr.iter().enumerate() {
                        let s = item.as_str().ok_or_else(|| {
                            format!(
                                "categorical column `{name}` level {} must be a string, got {item}",
                                li + 1
                            )
                        })?;
                        levels.push(s.to_owned());
                    }
                    let codes_arr =
                        col_obj
                            .get("codes")
                            .and_then(Value::as_array)
                            .ok_or_else(|| {
                                format!("categorical column `{name}` requires `codes` array")
                            })?;
                    let mut codes = Vec::with_capacity(codes_arr.len());
                    for (r, item) in codes_arr.iter().enumerate() {
                        match item {
                            Value::Null => codes.push(None),
                            Value::Number(n) => {
                                let idx_val = n
                                    .as_i64()
                                    .ok_or_else(|| {
                                        format!(
                                            "categorical code must be integer at row {}, column `{name}`, got {n}",
                                            format.display_row(r)
                                        )
                                    })?;
                                if idx_val < 0 {
                                    // Negative code (e.g. Pandas -1) denotes missing.
                                    codes.push(None);
                                } else {
                                    let u = usize::try_from(idx_val).map_err(|_| {
                                        format!(
                                            "categorical code overflow at row {}, column `{name}`",
                                            format.display_row(r)
                                        )
                                    })?;
                                    if u >= levels.len() {
                                        return Err(format!(
                                            "categorical code {u} out of bounds for column `{name}` (levels len = {}) at row {}",
                                            levels.len(),
                                            format.display_row(r)
                                        ));
                                    }
                                    codes.push(Some(u));
                                }
                            }
                            other => {
                                return Err(format!(
                                    "expected integer code or null in categorical column `{name}` at row {}, got {other}",
                                    format.display_row(r)
                                ));
                            }
                        }
                    }
                    TabularColumnData::Categorical { levels, codes }
                }
                "text" => {
                    let arr = col_obj
                        .get("values")
                        .and_then(Value::as_array)
                        .ok_or_else(|| format!("text column `{name}` requires `values` array"))?;
                    let mut out = Vec::with_capacity(arr.len());
                    for (r, item) in arr.iter().enumerate() {
                        match item {
                            Value::Null => out.push(String::new()),
                            Value::String(s) => out.push(s.clone()),
                            other => {
                                return Err(format!(
                                    "expected string in text column `{name}` at row {}, got {other}",
                                    format.display_row(r)
                                ));
                            }
                        }
                    }
                    TabularColumnData::Text(out)
                }
                other => {
                    return Err(format!(
                        "unsupported tabular column kind `{other}` for column `{name}` \
                         (expected float, int, bool, str, categorical, or text)"
                    ));
                }
            };

            let col_len = data.len();
            if let Some(expected) = inferred_n_rows {
                if col_len != expected {
                    return Err(format!(
                        "column `{name}` has {col_len} row(s), expected {expected}"
                    ));
                }
            } else {
                inferred_n_rows = Some(col_len);
            }

            columns.push(TabularColumn { name, data });
        }

        let n_rows = inferred_n_rows.unwrap_or(0);
        if n_rows == 0 {
            return Err("tabular input has 0 data rows".to_owned());
        }

        Ok(Self {
            columns,
            n_rows,
            format,
        })
    }

    /// Validates structural invariants (non-empty columns/rows, unique non-empty names, uniform lengths).
    ///
    /// # Errors
    /// Returns an error string if any structural invariant is violated.
    pub fn validate(&self) -> Result<(), String> {
        if self.columns.is_empty() {
            return Err("tabular input has 0 columns".to_owned());
        }
        if self.n_rows == 0 {
            return Err("tabular input has 0 data rows".to_owned());
        }
        let mut seen = BTreeSet::new();
        for (idx, col) in self.columns.iter().enumerate() {
            if col.name.trim().is_empty() {
                return Err(format!("empty column header at column {}", idx + 1));
            }
            if !seen.insert(col.name.as_str()) {
                return Err(format!("duplicate column header `{}`", col.name));
            }
            if col.data.len() != self.n_rows {
                return Err(format!(
                    "column `{}` has {} row(s), expected {}",
                    col.name,
                    col.data.len(),
                    self.n_rows
                ));
            }
        }
        Ok(())
    }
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

/// Parses RFC-4180 CSV or TSV text into a [`TabularTable`] with [`TabularColumnData::Text`] columns.
///
/// If `forced_delimiter` is `None`, auto-detects comma (`,`) vs tab (`\t`) from the header row.
///
/// # Errors
/// Returns an error string on empty input, unclosed quotes, unexpected characters after closing
/// quotes, empty/duplicate headers, 0 data rows, or ragged row widths.
#[allow(clippy::too_many_lines)]
pub fn parse_delimited_table(
    raw: &str,
    forced_delimiter: Option<char>,
) -> Result<TabularTable, String> {
    let input = raw.strip_prefix('\u{FEFF}').unwrap_or(raw);
    if input.trim().is_empty() {
        return Err("tabular input is empty".to_owned());
    }
    let delimiter = forced_delimiter.unwrap_or_else(|| detect_delimiter(input));
    let format = if delimiter == '\t' {
        TabularFormat::Tsv
    } else {
        TabularFormat::Csv
    };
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
    let n_rows = records.len();
    let mut cols: Vec<Vec<String>> = (0..expected_cols)
        .map(|_| Vec::with_capacity(n_rows))
        .collect();
    for (line_no, row) in records {
        if row.len() != expected_cols {
            return Err(format!(
                "row {line_no} has {} column(s), expected {expected_cols} matching header",
                row.len()
            ));
        }
        for (c, cell) in row.into_iter().enumerate() {
            cols[c].push(cell);
        }
    }

    let columns = headers
        .into_iter()
        .zip(cols)
        .map(|(name, values)| TabularColumn {
            name,
            data: TabularColumnData::Text(values),
        })
        .collect();

    Ok(TabularTable {
        columns,
        n_rows,
        format,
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

#[inline]
fn is_exact_int_f64(v: f64) -> bool {
    v.is_finite() && (v.fract() + 0.0).to_bits() == 0
}

// ============================================================================
// Column Map & Known Encodings JSON Parsers
// ============================================================================

/// Parses an optional JSON object mapping model data variable names to one or more column names.
///
/// # Errors
/// Returns an error string if the JSON is malformed or has non-string/empty entries.
pub fn parse_column_map(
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

/// Parses an optional JSON object mapping codomain dimension names to ordered level label lists.
///
/// # Errors
/// Returns an error string if the JSON is malformed or contains non-string labels.
pub fn parse_known_encodings(
    known_encodings_json: Option<&str>,
) -> Result<BTreeMap<String, Vec<String>>, String> {
    let Some(raw) = known_encodings_json
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return Ok(BTreeMap::new());
    };
    let val: Value =
        serde_json::from_str(raw).map_err(|e| format!("invalid known_encodings_json: {e}"))?;
    let obj = val
        .as_object()
        .ok_or_else(|| "known_encodings_json must be a JSON object".to_owned())?;
    let mut out = BTreeMap::new();
    for (k, v) in obj {
        let arr = v.as_array().ok_or_else(|| {
            format!("known_encodings_json entry `{k}` must be an array of label strings")
        })?;
        let mut labels = Vec::with_capacity(arr.len());
        for item in arr {
            let s = item.as_str().ok_or_else(|| {
                format!("known_encodings_json entry `{k}` must contain only strings")
            })?;
            labels.push(s.to_owned());
        }
        out.insert(k.clone(), labels);
    }
    Ok(out)
}

// ============================================================================
// Model-Typed Binding & Strict Semantic Boundary Enforcement
// ============================================================================

fn describe_var_type(model: &Model, var: &VarDecl) -> String {
    let base = match var.ty.dtype {
        Dtype::Real => match var.ty.support {
            Support::Lower(e) if const_expr_as_f64(model, e).is_some_and(|v| v.to_bits() == 0) => {
                "positive".to_owned()
            }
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
    row_no: usize,
    col_name: &str,
) -> Result<(), String> {
    match var.ty.support {
        Support::Lower(lo_expr) => {
            if let Some(lo) = const_expr_as_f64(model, lo_expr)
                && val <= lo
            {
                return Err(format!(
                    "value {val} at row {row_no}, column `{col_name}` violates support `{}` (must be > {lo})",
                    describe_var_type(model, var)
                ));
            }
        }
        Support::Upper(hi_expr) => {
            if let Some(hi) = const_expr_as_f64(model, hi_expr)
                && val >= hi
            {
                return Err(format!(
                    "value {val} at row {row_no}, column `{col_name}` violates support `{}` (must be < {hi})",
                    describe_var_type(model, var)
                ));
            }
        }
        Support::Interval(lo_expr, hi_expr) => {
            if let Some(lo) = const_expr_as_f64(model, lo_expr)
                && val <= lo
            {
                return Err(format!(
                    "value {val} at row {row_no}, column `{col_name}` violates lower bound > {lo} for `{}`",
                    describe_var_type(model, var)
                ));
            }
            if let Some(hi) = const_expr_as_f64(model, hi_expr)
                && val >= hi
            {
                return Err(format!(
                    "value {val} at row {row_no}, column `{col_name}` violates upper bound < {hi} for `{}`",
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

fn contrast_coding_error(
    sample_val: &str,
    row_no: usize,
    col_name: &str,
    model: &Model,
    var: &VarDecl,
) -> String {
    format!(
        "cannot auto-encode string/categorical value `{sample_val}` at row {row_no}, column `{col_name}` \
         bound to `{}: {}`: statistical contrast coding (dummy, one-hot, effect, or Helmert coding) \
         must stay explicit (matching Stan); automatic label encoding is strictly restricted to \
         hierarchical group IDs declared as `index[Group][Obs]`",
        var.name,
        describe_var_type(model, var)
    )
}

fn extract_real_cell(
    col: &TabularColumn,
    r: usize,
    format: TabularFormat,
    model: &Model,
    var: &VarDecl,
) -> Result<f64, String> {
    let row_no = format.display_row(r);
    let col_name = col.name.as_str();
    let val = match &col.data {
        TabularColumnData::Float(v) => {
            let Some(f) = v[r] else {
                return Err(format!(
                    "missing or non-finite value `null/NA` at row {row_no}, column `{col_name}`"
                ));
            };
            if !f.is_finite() {
                return Err(format!(
                    "non-finite numeric value `{f}` at row {row_no}, column `{col_name}`"
                ));
            }
            f
        }
        TabularColumnData::Int(v) => {
            let Some(i) = v[r] else {
                return Err(format!(
                    "missing or non-finite value `null/NA` at row {row_no}, column `{col_name}`"
                ));
            };
            #[allow(clippy::cast_precision_loss)]
            let f = i as f64;
            f
        }
        TabularColumnData::Bool(_) => {
            return Err(format!(
                "expected numeric value at row {row_no}, column `{col_name}` bound to `{}: {}`, got boolean",
                var.name,
                describe_var_type(model, var)
            ));
        }
        TabularColumnData::Str(v) => {
            let Some(s) = v[r].as_deref() else {
                return Err(format!(
                    "missing or non-finite value `null/NA` at row {row_no}, column `{col_name}`"
                ));
            };
            return Err(contrast_coding_error(s, row_no, col_name, model, var));
        }
        TabularColumnData::Categorical { levels, codes } => {
            let Some(code) = codes[r] else {
                return Err(format!(
                    "missing or non-finite value `null/NA` at row {row_no}, column `{col_name}`"
                ));
            };
            let lbl = levels.get(code).map_or("<unknown>", String::as_str);
            return Err(contrast_coding_error(lbl, row_no, col_name, model, var));
        }
        TabularColumnData::Text(v) => {
            let trimmed = v[r].trim();
            if is_missing_or_nonfinite_token(trimmed) {
                return Err(format!(
                    "missing or non-finite value `{trimmed}` at row {row_no}, column `{col_name}`"
                ));
            }
            let f = trimmed
                .parse::<f64>()
                .map_err(|_| contrast_coding_error(trimmed, row_no, col_name, model, var))?;
            if !f.is_finite() {
                return Err(format!(
                    "non-finite numeric value `{trimmed}` at row {row_no}, column `{col_name}`"
                ));
            }
            f
        }
    };
    validate_real_support(model, var, val, row_no, col_name)?;
    Ok(val)
}

fn extract_int_cell(
    col: &TabularColumn,
    r: usize,
    format: TabularFormat,
    model: &Model,
    var: &VarDecl,
) -> Result<i64, String> {
    let row_no = format.display_row(r);
    let col_name = col.name.as_str();
    match &col.data {
        TabularColumnData::Int(v) => v[r].ok_or_else(|| {
            format!("missing or non-finite value `null/NA` at row {row_no}, column `{col_name}`")
        }),
        TabularColumnData::Float(v) => {
            let Some(f) = v[r] else {
                return Err(format!(
                    "missing or non-finite value `null/NA` at row {row_no}, column `{col_name}`"
                ));
            };
            if !f.is_finite() {
                return Err(format!(
                    "non-finite numeric value `{f}` at row {row_no}, column `{col_name}`"
                ));
            }
            if !is_exact_int_f64(f) {
                return Err(format!(
                    "expected integer at row {row_no}, column `{col_name}` bound to `{}: {}`, got non-integer float {f}",
                    var.name,
                    describe_var_type(model, var)
                ));
            }
            #[allow(clippy::cast_possible_truncation)]
            let i = f as i64;
            #[allow(clippy::cast_precision_loss)]
            if (i as f64).to_bits() != (f + 0.0).to_bits() {
                return Err(format!(
                    "integer value {f} out of 64-bit range at row {row_no}, column `{col_name}`"
                ));
            }
            Ok(i)
        }
        TabularColumnData::Bool(_) => Err(format!(
            "expected integer at row {row_no}, column `{col_name}` bound to `{}: {}`, got boolean",
            var.name,
            describe_var_type(model, var)
        )),
        TabularColumnData::Str(v) => {
            let Some(s) = v[r].as_deref() else {
                return Err(format!(
                    "missing or non-finite value `null/NA` at row {row_no}, column `{col_name}`"
                ));
            };
            Err(format!(
                "expected integer at row {row_no}, column `{col_name}` bound to `{}: {}`, got `{s}` \
                 (categorical string auto-encoding is strictly restricted to `index[Group][Obs]`)",
                var.name,
                describe_var_type(model, var)
            ))
        }
        TabularColumnData::Categorical { levels, codes } => {
            let Some(code) = codes[r] else {
                return Err(format!(
                    "missing or non-finite value `null/NA` at row {row_no}, column `{col_name}`"
                ));
            };
            let lbl = levels.get(code).map_or("<unknown>", String::as_str);
            Err(format!(
                "expected integer at row {row_no}, column `{col_name}` bound to `{}: {}`, got categorical `{lbl}` \
                 (categorical auto-encoding is strictly restricted to `index[Group][Obs]`)",
                var.name,
                describe_var_type(model, var)
            ))
        }
        TabularColumnData::Text(v) => {
            let trimmed = v[r].trim();
            if is_missing_or_nonfinite_token(trimmed) {
                return Err(format!(
                    "missing or non-finite value `{trimmed}` at row {row_no}, column `{col_name}`"
                ));
            }
            trimmed.parse::<i64>().map_err(|_| {
                format!(
                    "expected integer at row {row_no}, column `{col_name}` bound to `{}: {}`, got `{trimmed}` \
                     (categorical string auto-encoding is strictly restricted to `index[Group][Obs]`)",
                    var.name,
                    describe_var_type(model, var)
                )
            })
        }
    }
}

fn extract_bool_cell(
    col: &TabularColumn,
    r: usize,
    format: TabularFormat,
    var: &VarDecl,
) -> Result<bool, String> {
    let row_no = format.display_row(r);
    let col_name = col.name.as_str();
    match &col.data {
        TabularColumnData::Bool(v) => v[r].ok_or_else(|| {
            format!("missing or non-finite value `null/NA` at row {row_no}, column `{col_name}`")
        }),
        TabularColumnData::Int(v) => match v[r] {
            None => Err(format!(
                "missing or non-finite value `null/NA` at row {row_no}, column `{col_name}`"
            )),
            Some(0) => Ok(false),
            Some(1) => Ok(true),
            Some(other) => Err(format!(
                "expected boolean (true/false/1/0) at row {row_no}, column `{col_name}` bound to `{}`, got {other}",
                var.name
            )),
        },
        TabularColumnData::Text(v) => {
            let trimmed = v[r].trim();
            if is_missing_or_nonfinite_token(trimmed) {
                return Err(format!(
                    "missing or non-finite value `{trimmed}` at row {row_no}, column `{col_name}`"
                ));
            }
            match trimmed.to_ascii_lowercase().as_str() {
                "true" | "1" => Ok(true),
                "false" | "0" => Ok(false),
                _ => Err(format!(
                    "expected boolean (true/false/1/0) at row {row_no}, column `{col_name}` bound to `{}`, got `{trimmed}`",
                    var.name
                )),
            }
        }
        TabularColumnData::Float(_)
        | TabularColumnData::Str(_)
        | TabularColumnData::Categorical { .. } => Err(format!(
            "expected boolean at row {row_no}, column `{col_name}` bound to `{}`",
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

enum IndexColumnPrepared<'a> {
    Integers {
        var: &'a VarDecl,
        col_name: String,
        ints: Vec<i64>,
    },
    Labels {
        var: &'a VarDecl,
        col_name: String,
        labels: Vec<String>,
        explicit_levels: Option<Vec<String>>,
    },
}

#[allow(clippy::too_many_lines)]
fn prepare_index_column<'a>(
    var: &'a VarDecl,
    col: &TabularColumn,
    format: TabularFormat,
    model: &Model,
    force_categorical: bool,
) -> Result<IndexColumnPrepared<'a>, String> {
    let col_name = col.name.clone();
    match &col.data {
        TabularColumnData::Int(vals) => {
            if force_categorical {
                let mut labels = Vec::with_capacity(vals.len());
                for (r, &v) in vals.iter().enumerate() {
                    let Some(i) = v else {
                        return Err(format!(
                            "missing or non-finite group label `null/NA` at row {}, column `{col_name}`",
                            format.display_row(r)
                        ));
                    };
                    labels.push(i.to_string());
                }
                return Ok(IndexColumnPrepared::Labels {
                    var,
                    col_name,
                    labels,
                    explicit_levels: None,
                });
            }
            let mut ints = Vec::with_capacity(vals.len());
            for (r, &v) in vals.iter().enumerate() {
                let Some(i) = v else {
                    return Err(format!(
                        "missing or non-finite group label `null/NA` at row {}, column `{col_name}`",
                        format.display_row(r)
                    ));
                };
                ints.push(i);
            }
            Ok(IndexColumnPrepared::Integers {
                var,
                col_name,
                ints,
            })
        }
        TabularColumnData::Float(vals) => {
            let mut ints = Vec::with_capacity(vals.len());
            for (r, &v) in vals.iter().enumerate() {
                let row_no = format.display_row(r);
                let Some(f) = v else {
                    return Err(format!(
                        "missing or non-finite group label `null/NA` at row {row_no}, column `{col_name}`"
                    ));
                };
                if !f.is_finite() {
                    return Err(format!(
                        "non-finite group index `{f}` at row {row_no}, column `{col_name}`"
                    ));
                }
                if !is_exact_int_f64(f) {
                    return Err(format!(
                        "expected integer or categorical group ID at row {row_no}, column `{col_name}` \
                         bound to `{}`, got non-integer float {f}",
                        describe_var_type(model, var)
                    ));
                }
                #[allow(clippy::cast_possible_truncation)]
                let i = f as i64;
                #[allow(clippy::cast_precision_loss)]
                if (i as f64).to_bits() != (f + 0.0).to_bits() {
                    return Err(format!(
                        "group index {f} out of 64-bit integer range at row {row_no}, column `{col_name}`"
                    ));
                }
                ints.push(i);
            }
            if force_categorical {
                let labels = ints.into_iter().map(|i| i.to_string()).collect();
                return Ok(IndexColumnPrepared::Labels {
                    var,
                    col_name,
                    labels,
                    explicit_levels: None,
                });
            }
            Ok(IndexColumnPrepared::Integers {
                var,
                col_name,
                ints,
            })
        }
        TabularColumnData::Bool(_) => Err(format!(
            "boolean column `{col_name}` cannot bind to hierarchical group index `{}: {}`",
            var.name,
            describe_var_type(model, var)
        )),
        TabularColumnData::Str(vals) => {
            let mut labels = Vec::with_capacity(vals.len());
            for (r, item) in vals.iter().enumerate() {
                let row_no = format.display_row(r);
                let Some(raw) = item.as_deref() else {
                    return Err(format!(
                        "missing or non-finite group label `null/NA` at row {row_no}, column `{col_name}`"
                    ));
                };
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    return Err(format!(
                        "missing or empty group label at row {row_no}, column `{col_name}`"
                    ));
                }
                labels.push(trimmed.to_owned());
            }
            Ok(IndexColumnPrepared::Labels {
                var,
                col_name,
                labels,
                explicit_levels: None,
            })
        }
        TabularColumnData::Categorical { levels, codes } => {
            if levels.is_empty() {
                return Err(format!(
                    "categorical column `{col_name}` has 0 declared levels"
                ));
            }
            let mut seen_levels = BTreeSet::new();
            let mut clean_levels = Vec::with_capacity(levels.len());
            for (li, lbl) in levels.iter().enumerate() {
                let trimmed = lbl.trim();
                if trimmed.is_empty() {
                    return Err(format!(
                        "categorical column `{col_name}` has an empty level at position {}",
                        li + 1
                    ));
                }
                if !seen_levels.insert(trimmed.to_owned()) {
                    return Err(format!(
                        "categorical column `{col_name}` has duplicate level `{trimmed}`"
                    ));
                }
                clean_levels.push(trimmed.to_owned());
            }
            let mut labels = Vec::with_capacity(codes.len());
            for (r, &code_opt) in codes.iter().enumerate() {
                let row_no = format.display_row(r);
                let Some(code) = code_opt else {
                    return Err(format!(
                        "missing or non-finite group label `NA` at row {row_no}, column `{col_name}`"
                    ));
                };
                let Some(lbl) = clean_levels.get(code) else {
                    return Err(format!(
                        "categorical code {code} out of bounds for column `{col_name}` at row {row_no}"
                    ));
                };
                labels.push(lbl.clone());
            }
            Ok(IndexColumnPrepared::Labels {
                var,
                col_name,
                labels,
                explicit_levels: Some(clean_levels),
            })
        }
        TabularColumnData::Text(vals) => {
            let mut raw_cells = Vec::with_capacity(vals.len());
            for (r, cell_raw) in vals.iter().enumerate() {
                let cell = cell_raw.trim();
                if is_missing_or_nonfinite_token(cell) {
                    return Err(format!(
                        "missing or non-finite group label `{cell}` at row {}, column `{col_name}`",
                        format.display_row(r)
                    ));
                }
                raw_cells.push(cell);
            }
            // If a known training categorical dictionary exists for this dimension (e.g.
            // trained on `["1", "A"]` where `"1"` -> ID 0), ALWAYS treat delimited text cells
            // as categorical labels rather than re-inferring them as raw integer group IDs!
            let parsed_ints: Option<Vec<i64>> = if force_categorical {
                None
            } else {
                raw_cells.iter().map(|c| c.parse::<i64>().ok()).collect()
            };
            if let Some(ints) = parsed_ints {
                Ok(IndexColumnPrepared::Integers {
                    var,
                    col_name,
                    ints,
                })
            } else {
                Ok(IndexColumnPrepared::Labels {
                    var,
                    col_name,
                    labels: raw_cells.into_iter().map(str::to_owned).collect(),
                    explicit_levels: None,
                })
            }
        }
    }
}

fn observed_data_var_names(model: &Model) -> BTreeSet<String> {
    let mut observed = BTreeSet::new();
    for factor in &model.factors {
        if let FactorKind::Dist {
            role: FactorRole::Observed,
            value,
            ..
        } = &factor.kind
            && let Some(vid) = root_var_id(model, *value)
            && let Some(var) = model.var(vid)
            && var.kind == VarKind::Data
        {
            observed.insert(var.name.clone());
        }
    }
    observed
}

struct BoundTabularCore {
    root_val: Value,
    dims: BTreeMap<String, usize>,
    group_encodings: BTreeMap<String, Vec<String>>,
    dim_encodings: BTreeMap<String, Vec<String>>,
    warnings: Vec<String>,
    headers: Vec<String>,
}

#[allow(clippy::too_many_lines)]
fn bind_tabular_core(
    table: &TabularTable,
    model: &Model,
    column_map: Option<&BTreeMap<String, Vec<String>>>,
    known_dim_encodings: Option<&BTreeMap<String, Vec<String>>>,
    allow_missing_observed: bool,
) -> Result<BoundTabularCore, String> {
    table.validate()?;

    let empty_map = BTreeMap::new();
    let col_map = column_map.unwrap_or(&empty_map);
    let headers: Vec<String> = table.columns.iter().map(|c| c.name.clone()).collect();
    let header_index: BTreeMap<&str, usize> = headers
        .iter()
        .enumerate()
        .map(|(i, h)| (h.as_str(), i))
        .collect();

    let observed_vars = if allow_missing_observed {
        observed_data_var_names(model)
    } else {
        BTreeSet::new()
    };

    let all_data_vars: Vec<&VarDecl> = model
        .vars
        .iter()
        .filter(|v| v.kind == VarKind::Data)
        .collect();

    let mut used_cols: BTreeSet<usize> = BTreeSet::new();
    let mut bound_cols_for_var: BTreeMap<String, Vec<(usize, String)>> = BTreeMap::new();
    let mut unbound_2d_vars: Vec<&VarDecl> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();
    let mut active_data_vars: Vec<&VarDecl> = Vec::new();

    for &var in &all_data_vars {
        let rank = var.ty.dims.len();
        if rank > 2 {
            if allow_missing_observed && observed_vars.contains(&var.name) {
                continue;
            }
            return Err(format!(
                "tabular import does not support rank-{rank} data declaration `{}: {}`",
                var.name,
                describe_var_type(model, var)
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
                        "column_map_json maps `{}` to column `{name}`, which does not exist in header {headers:?}",
                        var.name
                    )
                })?;
                used_cols.insert(idx);
                cols.push((idx, name.clone()));
            }
            bound_cols_for_var.insert(var.name.clone(), cols);
            active_data_vars.push(var);
            continue;
        }

        match rank {
            0 | 1 => {
                if let Some(&idx) = header_index.get(var.name.as_str()) {
                    used_cols.insert(idx);
                    bound_cols_for_var.insert(var.name.clone(), vec![(idx, var.name.clone())]);
                    active_data_vars.push(var);
                } else if allow_missing_observed && observed_vars.contains(&var.name) {
                    // Prediction `newdata` typically omits observed targets `y`.
                } else {
                    return Err(format!(
                        "missing required column `{}` for model data declaration `{}: {}` (available columns: {headers:?})",
                        var.name,
                        var.name,
                        describe_var_type(model, var)
                    ));
                }
            }
            2 => {
                let prefixed = find_prefixed_matrix_columns(&headers, &var.name);
                if !prefixed.is_empty() {
                    for &(idx, _) in &prefixed {
                        used_cols.insert(idx);
                    }
                    bound_cols_for_var.insert(var.name.clone(), prefixed);
                    active_data_vars.push(var);
                } else if let Some(&idx) = header_index.get(var.name.as_str()) {
                    used_cols.insert(idx);
                    bound_cols_for_var.insert(var.name.clone(), vec![(idx, var.name.clone())]);
                    active_data_vars.push(var);
                } else if allow_missing_observed && observed_vars.contains(&var.name) {
                    // Observed matrix target omitted during prediction.
                } else {
                    unbound_2d_vars.push(var);
                    active_data_vars.push(var);
                }
            }
            _ => unreachable!(),
        }
    }

    if unbound_2d_vars.len() == 1 {
        let var = unbound_2d_vars[0];
        let remaining: Vec<(usize, String)> = headers
            .iter()
            .enumerate()
            .filter(|(idx, _)| !used_cols.contains(idx))
            .map(|(idx, name)| (idx, name.clone()))
            .collect();
        if remaining.is_empty() {
            return Err(format!(
                "missing columns for 2D design matrix `{}: {}` (provide columns named `{}[0], {}[1], ...` or a column_map_json)",
                var.name,
                describe_var_type(model, var),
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

    for (idx, h) in headers.iter().enumerate() {
        if !used_cols.contains(&idx) {
            warnings.push(format!(
                "ignoring unused tabular column `{h}` (not declared as data in model `{}`)",
                model.name
            ));
        }
    }

    let n_rows = table.n_rows;
    let mut dims_out: BTreeMap<String, usize> = BTreeMap::new();
    let mut group_encodings: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut dim_encodings: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut data_fields: Map<String, Value> = Map::new();

    // Pre-pass for all 1D `index[Group][Obs]` columns grouped by shared codomain `DimId`:
    // builds ONE unified dictionary per codomain dimension and rejects mixing integer IDs
    // with categorical/string labels for the same codomain dimension.
    let mut index_vars_by_codomain: BTreeMap<DimId, Vec<&VarDecl>> = BTreeMap::new();
    for &var in &active_data_vars {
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
        let dim_name = model
            .dim(codomain_dim)
            .map_or_else(|| format!("dim_{}", codomain_dim.0), |d| d.name.clone());
        let has_known_dict = known_dim_encodings.is_some_and(|m| m.contains_key(&dim_name));

        let mut prepared = Vec::with_capacity(vars_for_dim.len());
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
            let (col_idx, _) = cols[0];
            let obs_dim = var.ty.dims[0];
            record_dim(model, &mut dims_out, obs_dim, n_rows, &var.name)?;

            let prep = prepare_index_column(
                var,
                &table.columns[col_idx],
                table.format,
                model,
                has_known_dict,
            )?;
            match &prep {
                IndexColumnPrepared::Integers { col_name, .. } => {
                    if first_int_col.is_none() {
                        first_int_col = Some(col_name.clone());
                    }
                }
                IndexColumnPrepared::Labels { col_name, .. } => {
                    if first_str_col.is_none() {
                        first_str_col = Some(col_name.clone());
                    }
                }
            }
            prepared.push(prep);
        }

        if let (Some(int_col), Some(str_col)) = (first_int_col, first_str_col) {
            return Err(format!(
                "cannot mix raw integer IDs (column `{int_col}`) and categorical string labels \
                 (column `{str_col}`) for shared index dimension `{dim_name}`; supply either \
                 consistent string labels or consistent 0-based integer indices across all columns \
                 targeting `{dim_name}`"
            ));
        }

        if prepared
            .iter()
            .all(|p| matches!(p, IndexColumnPrepared::Integers { .. }))
        {
            let mut global_min = i64::MAX;
            let mut global_max = 0_i64;
            for item in &prepared {
                let IndexColumnPrepared::Integers {
                    var,
                    col_name,
                    ints,
                } = item
                else {
                    continue;
                };
                if let Some((r, &neg)) = ints.iter().enumerate().find(|(_, v)| **v < 0) {
                    return Err(format!(
                        "negative group index {neg} at row {}, column `{col_name}` bound to `{}`",
                        table.format.display_row(r),
                        describe_var_type(model, var)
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
            record_dim(model, &mut dims_out, codomain_dim, inferred_g, &dim_name)?;
            for item in prepared {
                if let IndexColumnPrepared::Integers { var, ints, .. } = item {
                    data_fields.insert(
                        var.name.clone(),
                        Value::Array(ints.into_iter().map(Value::from).collect()),
                    );
                }
            }
        } else {
            // Determine the canonical ordered dictionary for `codomain_dim`:
            // 1. If training `known_dim_encodings` exist (e.g. `predict` with unseen levels),
            //    preserve training label IDs `0..G_train-1` and append any unseen labels in
            //    deterministic lexicographical order at `G_train..`.
            // 2. Else if ALL columns targeting `codomain_dim` are explicit categoricals/factors
            //    sharing the EXACT same declared `levels` vector, preserve that factor ordering!
            // 3. Otherwise, build ONE unified lexicographically sorted dictionary across all
            //    columns targeting `codomain_dim`.
            let known_levels = known_dim_encodings.and_then(|m| m.get(&dim_name));

            // Fail closed during prediction if categorical/string group labels are supplied
            // without a training dictionary for `dim_name`: otherwise labels would be re-indexed
            // from 0..K-1 independently of the fitted model's random-effect coordinates!
            if allow_missing_observed && known_levels.is_none() {
                return Err(format!(
                    "cannot encode categorical/string group labels for index dimension `{dim_name}` \
                     during prediction without a training group dictionary (`dim_encodings` missing \
                     for `{dim_name}`); fit from tabular data so `dim_encodings` is persisted in \
                     the `.numfit` artifact, or pass explicit 0-based integer group IDs"
                ));
            }

            let dictionary: Vec<String> = if let Some(base_levels) = known_levels {
                let mut dict = base_levels.clone();
                let mut seen: BTreeSet<String> = dict.iter().cloned().collect();
                let mut unseen: BTreeSet<String> = BTreeSet::new();
                for item in &prepared {
                    if let IndexColumnPrepared::Labels { labels, .. } = item {
                        for lbl in labels {
                            if !seen.contains(lbl) {
                                unseen.insert(lbl.clone());
                            }
                        }
                    }
                }
                for lbl in unseen {
                    seen.insert(lbl.clone());
                    dict.push(lbl);
                }
                dict
            } else {
                let first_explicit = prepared.first().and_then(|p| match p {
                    IndexColumnPrepared::Labels {
                        explicit_levels, ..
                    } => explicit_levels.as_ref(),
                    IndexColumnPrepared::Integers { .. } => None,
                });
                let all_same_explicit = first_explicit.is_some_and(|first_lvls| {
                    prepared.iter().all(|p| match p {
                        IndexColumnPrepared::Labels {
                            explicit_levels: Some(lvls),
                            ..
                        } => lvls == first_lvls,
                        _ => false,
                    })
                });
                if all_same_explicit && let Some(lvls) = first_explicit {
                    lvls.clone()
                } else {
                    let mut unique_set: BTreeSet<String> = BTreeSet::new();
                    for item in &prepared {
                        if let IndexColumnPrepared::Labels {
                            labels,
                            explicit_levels,
                            ..
                        } = item
                        {
                            if let Some(lvls) = explicit_levels {
                                for l in lvls {
                                    unique_set.insert(l.clone());
                                }
                            }
                            for l in labels {
                                unique_set.insert(l.clone());
                            }
                        }
                    }
                    unique_set.into_iter().collect()
                }
            };

            let mut label_to_idx: BTreeMap<&str, i64> = BTreeMap::new();
            for (idx, lbl) in dictionary.iter().enumerate() {
                let idx_i64 = i64::try_from(idx).map_err(|_| {
                    format!("group count overflow for index dimension `{dim_name}`")
                })?;
                label_to_idx.insert(lbl.as_str(), idx_i64);
            }
            let g = dictionary.len();
            record_dim(model, &mut dims_out, codomain_dim, g, &dim_name)?;
            dim_encodings.insert(dim_name, dictionary.clone());
            for item in prepared {
                if let IndexColumnPrepared::Labels { var, labels, .. } = item {
                    let encoded: Vec<Value> = labels
                        .iter()
                        .map(|lbl| Value::from(label_to_idx[lbl.as_str()]))
                        .collect();
                    group_encodings.insert(var.name.clone(), dictionary.clone());
                    data_fields.insert(var.name.clone(), Value::Array(encoded));
                }
            }
        }
    }

    for &var in &active_data_vars {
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
                let col = &table.columns[col_idx];
                let first_val = match var.ty.dtype {
                    Dtype::Real => {
                        let v0 = extract_real_cell(col, 0, table.format, model, var)?;
                        for r in 1..n_rows {
                            let vr = extract_real_cell(col, r, table.format, model, var)?;
                            if vr.to_bits() != v0.to_bits() {
                                return Err(format!(
                                    "column `{col_name}` bound to scalar `{}` has varying values ({v0} vs {vr} at row {})",
                                    var.name,
                                    table.format.display_row(r)
                                ));
                            }
                        }
                        Value::from(v0)
                    }
                    Dtype::Int => {
                        let v0 = extract_int_cell(col, 0, table.format, model, var)?;
                        for r in 1..n_rows {
                            let vr = extract_int_cell(col, r, table.format, model, var)?;
                            if vr != v0 {
                                return Err(format!(
                                    "column `{col_name}` bound to scalar `{}` has varying values ({v0} vs {vr} at row {})",
                                    var.name,
                                    table.format.display_row(r)
                                ));
                            }
                        }
                        Value::from(v0)
                    }
                    Dtype::Bool => {
                        let v0 = extract_bool_cell(col, 0, table.format, var)?;
                        for r in 1..n_rows {
                            let vr = extract_bool_cell(col, r, table.format, var)?;
                            if vr != v0 {
                                return Err(format!(
                                    "column `{col_name}` bound to scalar `{}` has varying values at row {}",
                                    var.name,
                                    table.format.display_row(r)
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
                let (col_idx, _) = cols[0];
                let col = &table.columns[col_idx];
                let obs_dim = var.ty.dims[0];
                record_dim(model, &mut dims_out, obs_dim, n_rows, &var.name)?;

                match var.ty.dtype {
                    Dtype::Index(_) => {
                        // Already bound in the shared codomain pre-pass above.
                    }
                    Dtype::Real => {
                        let mut vals = Vec::with_capacity(n_rows);
                        for r in 0..n_rows {
                            let v = extract_real_cell(col, r, table.format, model, var)?;
                            vals.push(Value::from(v));
                        }
                        data_fields.insert(var.name.clone(), Value::Array(vals));
                    }
                    Dtype::Int => {
                        let mut vals = Vec::with_capacity(n_rows);
                        for r in 0..n_rows {
                            let v = extract_int_cell(col, r, table.format, model, var)?;
                            vals.push(Value::from(v));
                        }
                        data_fields.insert(var.name.clone(), Value::Array(vals));
                    }
                    Dtype::Bool => {
                        let mut vals = Vec::with_capacity(n_rows);
                        for r in 0..n_rows {
                            let v = extract_bool_cell(col, r, table.format, var)?;
                            vals.push(Value::from(v));
                        }
                        data_fields.insert(var.name.clone(), Value::Array(vals));
                    }
                }
            }
            2 => {
                let row_dim = var.ty.dims[0];
                let col_dim = var.ty.dims[1];
                record_dim(model, &mut dims_out, row_dim, n_rows, &var.name)?;
                record_dim(model, &mut dims_out, col_dim, cols.len(), &var.name)?;

                let mut matrix_rows = Vec::with_capacity(n_rows);
                for r in 0..n_rows {
                    let mut out_row = Vec::with_capacity(cols.len());
                    for &(col_idx, _) in cols {
                        let col = &table.columns[col_idx];
                        let cell_val = match var.ty.dtype {
                            Dtype::Real => {
                                Value::from(extract_real_cell(col, r, table.format, model, var)?)
                            }
                            Dtype::Int => {
                                Value::from(extract_int_cell(col, r, table.format, model, var)?)
                            }
                            Dtype::Bool => {
                                Value::from(extract_bool_cell(col, r, table.format, var)?)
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
                    "tabular import does not support rank-{rank} data declaration `{}: {}`",
                    var.name,
                    describe_var_type(model, var)
                ));
            }
        }
    }

    let mut root_obj = Map::new();
    let dims_map: Map<String, Value> = dims_out
        .iter()
        .map(|(k, &v)| (k.clone(), Value::from(v)))
        .collect();
    root_obj.insert("dims".to_owned(), Value::Object(dims_map));
    for (k, v) in data_fields {
        root_obj.insert(k, v);
    }

    Ok(BoundTabularCore {
        root_val: Value::Object(root_obj),
        dims: dims_out,
        group_encodings,
        dim_encodings,
        warnings,
        headers,
    })
}

/// Binds a [`TabularTable`] directly against a compiled `.num` [`Model`].
///
/// # Errors
/// Returns an error string on structural errors, missing/NA/non-finite values, missing required
/// columns, support violations, dimension conflicts, or categorical/string columns bound to
/// non-`index[Group][Obs]` declarations.
pub fn bind_tabular_to_model(
    table: &TabularTable,
    model: &Model,
    column_map: Option<&BTreeMap<String, Vec<String>>>,
) -> Result<TabularImportResult, String> {
    let core = bind_tabular_core(table, model, column_map, None, false)?;
    let bound = parse_bound_data_value(&core.root_val, model)?;
    let data_json = serde_json::to_string(&core.root_val).map_err(|e| e.to_string())?;
    Ok(TabularImportResult {
        bound,
        data_json,
        dims: core.dims,
        group_encodings: core.group_encodings,
        dim_encodings: core.dim_encodings,
        warnings: core.warnings,
        delimiter: table.format.delimiter_str(),
        format: table.format,
        n_rows: table.n_rows,
        columns: core.headers,
    })
}

/// Binds a [`TabularTable`] as out-of-sample `newdata` for prediction against `model`.
///
/// Observed target columns (e.g. `y`) may be omitted from `table`. If `known_dim_encodings`
/// supplies training group label dictionaries, seen labels preserve their training IDs
/// `0..G_train-1` and unseen labels receive deterministic IDs `>= G_train`.
///
/// # Errors
/// Returns an error string on structural errors, missing/NA/non-finite values, missing required
/// predictor columns, support violations, or categorical/string columns bound to non-`index` vars.
pub fn bind_tabular_to_predict_data(
    table: &TabularTable,
    model: &Model,
    column_map: Option<&BTreeMap<String, Vec<String>>>,
    known_dim_encodings: Option<&BTreeMap<String, Vec<String>>>,
) -> Result<TabularPredictResult, String> {
    let core = bind_tabular_core(table, model, column_map, known_dim_encodings, true)?;
    let newdata = PredictData::from_json_value(&core.root_val, model)?;
    let newdata_json = serde_json::to_string(&core.root_val).map_err(|e| e.to_string())?;
    Ok(TabularPredictResult {
        newdata,
        newdata_json,
        dims: core.dims,
        group_encodings: core.group_encodings,
        dim_encodings: core.dim_encodings,
        warnings: core.warnings,
        format: table.format,
        n_rows: table.n_rows,
        columns: core.headers,
    })
}

/// Parses CSV or TSV text directly against a `.num` model source and returns the serialized
/// [`TabularImportResult`] JSON (matching the `#363` WASM tabular importer response schema).
///
/// # Errors
/// Returns an error string on model compile, CSV/TSV parse, NA/NaN, type, support, or
/// contrast-coding errors.
pub fn parse_tabular_for_model_json(
    tabular_text: &str,
    model_src: &str,
    model: Option<&str>,
    column_map_json: Option<&str>,
) -> Result<String, String> {
    let compiled = compile_source(model_src, &ModuleRegistry::new(), model)
        .map_err(|e| format!("failed to compile .num model: {e}"))?;
    let table = parse_delimited_table(tabular_text, None)?;
    let col_map = parse_column_map(column_map_json)?;
    let res = bind_tabular_to_model(&table, &compiled, Some(&col_map))?;
    serde_json::to_string(&res).map_err(|e| e.to_string())
}

/// Binds a typed columnar tabular JSON payload (`{"__numenomics_tabular__": true, ...}`) against
/// a `.num` model source and returns the serialized [`TabularImportResult`] JSON.
///
/// Used across Python, R, and Julia bindings so all language frontends share the exact same
/// Rust model-typed validation, hierarchical group-ID encoding, and contrast-coding rejection.
///
/// # Errors
/// Returns an error string on model compile, payload parse, NA/NaN, type, support, or
/// contrast-coding errors.
pub fn bind_tabular_payload_json(
    payload_json: &str,
    model_src: &str,
    model: Option<&str>,
    column_map_json: Option<&str>,
) -> Result<String, String> {
    let compiled = compile_source(model_src, &ModuleRegistry::new(), model)
        .map_err(|e| format!("failed to compile .num model: {e}"))?;
    let table = TabularTable::from_json_str(payload_json)?;
    let col_map = parse_column_map(column_map_json)?;
    let res = bind_tabular_to_model(&table, &compiled, Some(&col_map))?;
    serde_json::to_string(&res).map_err(|e| e.to_string())
}

/// Binds a typed columnar tabular JSON payload as out-of-sample `newdata` against a persisted
/// `numfit/v1` JSON artifact and optional training `known_dim_encodings` JSON.
///
/// # Errors
/// Returns an error string on fit/model compile, payload parse, missing values, or type errors.
pub fn bind_tabular_predict_payload_json(
    fit_json: &str,
    payload_json: &str,
    column_map_json: Option<&str>,
    known_dim_encodings_json: Option<&str>,
) -> Result<String, String> {
    let fit = NumFit::from_json_str(fit_json)?;
    let compiled = compile_source(
        &fit.num_source,
        &ModuleRegistry::new(),
        Some(&fit.model_name),
    )
    .map_err(|e| format!("failed to compile embedded .num model: {e}"))?;
    let table = TabularTable::from_json_str(payload_json)?;
    let col_map = parse_column_map(column_map_json)?;
    // Merge persisted training `fit.dim_encodings` with any explicit `known_dim_encodings_json`.
    let mut merged_known = fit.dim_encodings.clone();
    for (dim_name, levels) in parse_known_encodings(known_dim_encodings_json)? {
        merged_known.insert(dim_name, levels);
    }
    let known_opt = (!merged_known.is_empty()).then_some(&merged_known);
    let res = bind_tabular_to_predict_data(&table, &compiled, Some(&col_map), known_opt)?;
    serde_json::to_string(&res).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn categorical_factor_preserves_explicit_level_order_for_index_column() {
        let model = compile_source(SCHOOLS_MODEL, &ModuleRegistry::new(), Some("schools"))
            .expect("compile schools");
        let table = TabularTable {
            format: TabularFormat::DataFrame,
            n_rows: 4,
            columns: vec![
                TabularColumn {
                    name: "school".to_owned(),
                    data: TabularColumnData::Categorical {
                        levels: vec!["Zeta".to_owned(), "Alpha".to_owned(), "Unused".to_owned()],
                        codes: vec![Some(0), Some(1), Some(0), Some(1)],
                    },
                },
                TabularColumn {
                    name: "y".to_owned(),
                    data: TabularColumnData::Float(vec![
                        Some(1.0),
                        Some(2.0),
                        Some(1.5),
                        Some(2.5),
                    ]),
                },
            ],
        };
        let res = bind_tabular_to_model(&table, &model, None).expect("bind factor");
        assert_eq!(res.dims["School"], 3);
        assert_eq!(res.dims["Obs"], 4);
        assert_eq!(
            res.group_encodings["school"],
            vec!["Zeta", "Alpha", "Unused"]
        );
        assert_eq!(res.bound.ints["school"], vec![0, 1, 0, 1]);
    }

    #[test]
    fn categorical_factor_rejected_for_real_and_design_matrix_columns() {
        let model = compile_source(
            DESIGN_MATRIX_MODEL,
            &ModuleRegistry::new(),
            Some("hier_reg"),
        )
        .expect("compile hier_reg");
        let table = TabularTable {
            format: TabularFormat::DataFrame,
            n_rows: 2,
            columns: vec![
                TabularColumn {
                    name: "X[0]".to_owned(),
                    data: TabularColumnData::Float(vec![Some(1.0), Some(1.0)]),
                },
                TabularColumn {
                    name: "X[1]".to_owned(),
                    data: TabularColumnData::Categorical {
                        levels: vec!["ctrl".to_owned(), "trt".to_owned()],
                        codes: vec![Some(0), Some(1)],
                    },
                },
                TabularColumn {
                    name: "group".to_owned(),
                    data: TabularColumnData::Str(vec![
                        Some("East".to_owned()),
                        Some("West".to_owned()),
                    ]),
                },
                TabularColumn {
                    name: "y".to_owned(),
                    data: TabularColumnData::Float(vec![Some(1.0), Some(2.0)]),
                },
            ],
        };
        let err = bind_tabular_to_model(&table, &model, None).unwrap_err();
        assert!(
            err.contains("contrast coding") && err.contains("`X[1]`"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn wire_payload_roundtrip_and_missing_value_rejection() {
        let payload = serde_json::json!({
            "__numenomics_tabular__": true,
            "format": "dataframe",
            "n_rows": 3,
            "columns": [
                {"name": "school", "kind": "str", "values": ["Lincoln", "Adams", "Lincoln"]},
                {"name": "y", "kind": "float", "values": [10.0, 20.0, 12.0]}
            ]
        })
        .to_string();
        let out = bind_tabular_payload_json(&payload, SCHOOLS_MODEL, Some("schools"), None)
            .expect("bind payload");
        let v: Value = serde_json::from_str(&out).expect("json");
        assert_eq!(v["dims"]["School"], 2);
        assert_eq!(v["dims"]["Obs"], 3);
        assert_eq!(
            v["group_encodings"]["school"],
            serde_json::json!(["Adams", "Lincoln"])
        );
        let data_v: Value =
            serde_json::from_str(v["data_json"].as_str().expect("data_json")).expect("data_json");
        assert_eq!(data_v["school"], serde_json::json!([1, 0, 1]));

        // Null in float column must fail crisply with row + column.
        let bad = serde_json::json!({
            "__numenomics_tabular__": true,
            "format": "dataframe",
            "n_rows": 2,
            "columns": [
                {"name": "school", "kind": "str", "values": ["A", "B"]},
                {"name": "y", "kind": "float", "values": [1.0, null]}
            ]
        })
        .to_string();
        let err =
            bind_tabular_payload_json(&bad, SCHOOLS_MODEL, Some("schools"), None).unwrap_err();
        assert!(
            err.contains("row 2") && err.contains("`y`"),
            "unexpected missing error: {err}"
        );
    }

    #[test]
    fn predict_tabular_preserves_training_group_ids_and_appends_unseen_levels() {
        let model = compile_source(SCHOOLS_MODEL, &ModuleRegistry::new(), Some("schools"))
            .expect("compile schools");
        let mut known = BTreeMap::new();
        known.insert(
            "School".to_owned(),
            vec!["Adams".to_owned(), "Lincoln".to_owned()],
        );
        // Prediction table omits observed `y`, has seen "Lincoln" (1) and unseen "Zeta" (2).
        let table = TabularTable {
            format: TabularFormat::DataFrame,
            n_rows: 2,
            columns: vec![TabularColumn {
                name: "school".to_owned(),
                data: TabularColumnData::Str(vec![
                    Some("Lincoln".to_owned()),
                    Some("Zeta".to_owned()),
                ]),
            }],
        };
        let res =
            bind_tabular_to_predict_data(&table, &model, None, Some(&known)).expect("predict bind");
        assert_eq!(res.dims["Obs"], 2);
        assert_eq!(res.dims["School"], 3);
        assert_eq!(
            res.dim_encodings["School"],
            vec!["Adams", "Lincoln", "Zeta"]
        );
        assert_eq!(res.newdata.ints["school"], vec![1, 2]);
    }

    #[test]
    fn predict_tabular_fails_closed_without_training_dictionary_for_string_labels() {
        let model = compile_source(SCHOOLS_MODEL, &ModuleRegistry::new(), Some("schools"))
            .expect("compile schools");
        let table = TabularTable {
            format: TabularFormat::DataFrame,
            n_rows: 1,
            columns: vec![TabularColumn {
                name: "school".to_owned(),
                data: TabularColumnData::Str(vec![Some("B".to_owned())]),
            }],
        };
        let err = bind_tabular_to_predict_data(&table, &model, None, None)
            .expect_err("must fail closed without training dim_encodings");
        assert!(
            err.contains("training group dictionary") && err.contains("`School`"),
            "unexpected fail-closed error: {err}"
        );
    }

    #[test]
    fn predict_csv_numeric_looking_label_uses_training_categorical_dictionary() {
        let model = compile_source(SCHOOLS_MODEL, &ModuleRegistry::new(), Some("schools"))
            .expect("compile schools");
        // Trained on CSV with labels ["1", "A"] -> sorted dictionary ["1", "A"] ("1" => 0, "A" => 1).
        let train_tbl = parse_delimited_table("school,y\n1,-5.0\nA,5.0\n", Some(',')).unwrap();
        let train_res = bind_tabular_to_model(&train_tbl, &model, None).unwrap();
        assert_eq!(train_res.dim_encodings["School"], vec!["1", "A"]);
        assert_eq!(train_res.bound.ints["school"], vec![0, 1]);

        // Predicting on a single-row CSV containing only "1" MUST resolve via the training
        // dictionary to ID 0 (NOT integer ID 1)!
        let pred_tbl = parse_delimited_table("school\n1\n", Some(',')).unwrap();
        let pred_res =
            bind_tabular_to_predict_data(&pred_tbl, &model, None, Some(&train_res.dim_encodings))
                .expect("predict numeric-looking csv label");
        assert_eq!(pred_res.newdata.ints["school"], vec![0]);
        assert_eq!(pred_res.dims["School"], 2);
    }

    #[test]
    fn predict_tabular_supports_boolean_predictors() {
        let bool_model_src = r"
model bool_reg[Obs](flag: bool[Obs], y: real[Obs]) {
    b0 ~ normal(0, 5)
    b1 ~ normal(0, 5)
    sigma: positive ~ exponential(1)
    plate i in Obs {
        observe y[i] ~ normal(select(flag[i], b1, b0), sigma)
    }
}
";
        let model = compile_source(bool_model_src, &ModuleRegistry::new(), Some("bool_reg"))
            .expect("compile bool_reg");
        let pred_tbl = parse_delimited_table("flag\ntrue\nfalse\n", Some(',')).unwrap();
        let pred_res = bind_tabular_to_predict_data(&pred_tbl, &model, None, None)
            .expect("bind bool predict csv");
        assert_eq!(pred_res.newdata.ints["flag"], vec![1, 0]);
        assert_eq!(pred_res.dims["Obs"], 2);
    }

    #[test]
    fn predict_scalar_bool_accepts_bool_and_rejects_bool_for_scalar_int() {
        let scalar_bool_src = r"
model sb[Obs](flag: bool, y: real[Obs]) {
    b0 ~ normal(0, 5)
    b1 ~ normal(0, 5)
    sigma: positive ~ exponential(1)
    plate i in Obs {
        observe y[i] ~ normal(select(flag, b1, b0), sigma)
    }
}
";
        let model = compile_source(scalar_bool_src, &ModuleRegistry::new(), Some("sb"))
            .expect("compile sb");
        // Tabular prediction with scalar bool column (constant across rows).
        let pred_tbl = parse_delimited_table("flag\ntrue\ntrue\n", Some(',')).unwrap();
        let pred_res = bind_tabular_to_predict_data(&pred_tbl, &model, None, None)
            .expect("bind scalar bool predict csv");
        assert_eq!(pred_res.newdata.ints["flag"], vec![1]);

        // JSON PredictData with scalar bool `true` and `false`.
        let json_true = serde_json::json!({"dims": {"Obs": 1}, "flag": true});
        let pd_true =
            crate::fit::PredictData::from_json_value(&json_true, &model).expect("scalar bool true");
        assert_eq!(pd_true.ints["flag"], vec![1]);
        let json_false = serde_json::json!({"dims": {"Obs": 1}, "flag": false});
        let pd_false = crate::fit::PredictData::from_json_value(&json_false, &model)
            .expect("scalar bool false");
        assert_eq!(pd_false.ints["flag"], vec![0]);

        // Scalar `int` MUST reject JSON boolean `true` (never coerce true -> 1 for int!).
        let scalar_int_src = r"
model si[Obs](k: int, y: real[Obs]) {
    mu ~ normal(0, 5)
    sigma: positive ~ exponential(1)
    plate i in Obs {
        observe y[i] ~ normal(mu + k, sigma)
    }
}
";
        let int_model =
            compile_source(scalar_int_src, &ModuleRegistry::new(), Some("si")).expect("compile si");
        let bad_int = serde_json::json!({"dims": {"Obs": 1}, "k": true});
        crate::fit::PredictData::from_json_value(&bad_int, &int_model)
            .expect_err("scalar int must reject JSON bool");
    }

    #[test]
    fn predict_typed_integer_column_respects_training_categorical_dictionary() {
        let model = compile_source(SCHOOLS_MODEL, &ModuleRegistry::new(), Some("schools"))
            .expect("compile schools");
        let mut known = BTreeMap::new();
        known.insert("School".to_owned(), vec!["1".to_owned(), "A".to_owned()]);

        // Typed Int64 column [1] (e.g. from pandas/Parquet/R/Julia) MUST look up "1" -> ID 0!
        let int_tbl = TabularTable {
            format: TabularFormat::DataFrame,
            n_rows: 1,
            columns: vec![TabularColumn {
                name: "school".to_owned(),
                data: TabularColumnData::Int(vec![Some(1)]),
            }],
        };
        let res = bind_tabular_to_predict_data(&int_tbl, &model, None, Some(&known))
            .expect("typed int lookup");
        assert_eq!(res.newdata.ints["school"], vec![0]);
        assert_eq!(res.dims["School"], 2);
        assert_eq!(res.dim_encodings["School"], vec!["1", "A"]);

        // Unseen typed integer [99] appends as unseen label "99" -> ID 2!
        let unseen_tbl = TabularTable {
            format: TabularFormat::DataFrame,
            n_rows: 1,
            columns: vec![TabularColumn {
                name: "school".to_owned(),
                data: TabularColumnData::Int(vec![Some(99)]),
            }],
        };
        let unseen_res = bind_tabular_to_predict_data(&unseen_tbl, &model, None, Some(&known))
            .expect("unseen int lookup");
        assert_eq!(unseen_res.newdata.ints["school"], vec![2]);
        assert_eq!(unseen_res.dims["School"], 3);
        assert_eq!(unseen_res.dim_encodings["School"], vec!["1", "A", "99"]);

        // Non-integer float [1.5] MUST still be rejected cleanly!
        let bad_float_tbl = TabularTable {
            format: TabularFormat::DataFrame,
            n_rows: 1,
            columns: vec![TabularColumn {
                name: "school".to_owned(),
                data: TabularColumnData::Float(vec![Some(1.5)]),
            }],
        };
        let err = bind_tabular_to_predict_data(&bad_float_tbl, &model, None, Some(&known))
            .expect_err("non-integer float must fail");
        assert!(
            err.contains("non-integer float"),
            "unexpected float error: {err}"
        );
    }
}

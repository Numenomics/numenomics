//! File-based tabular data ingestion for `numenomics-cli`: CSV, TSV, Parquet, and JSON.
//!
//! All tabular formats lower into [`numenomics_lower::TabularTable`] and bind through
//! [`numenomics_lower::bind_tabular_to_model`] / [`numenomics_lower::bind_tabular_to_predict_data`],
//! enforcing identical deterministic hierarchical group-ID encoding (`0..G-1`) and strict
//! rejection of automatic contrast coding across CLI, WASM, Python, R, and Julia.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Read as _;
use std::path::Path;

use numenomics_lower::{
    PredictData, TabularColumn, TabularColumnData, TabularFormat, TabularImportResult,
    TabularTable, bind_tabular_to_model, bind_tabular_to_predict_data, parse_bound_data_value,
    parse_delimited_table,
};
use numenomics_model::Model;
use numenomics_passes::BoundData;
use parquet::basic::{ConvertedType, LogicalType, Type as PhysicalType};
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::record::Field;
use serde_json::Value;

/// Maximum initial per-column vector pre-allocation when reading a Parquet file.
///
/// Caps pre-allocation regardless of untrusted footer `num_rows` metadata so crafted
/// headers cannot trigger panics or OOM before row decoding begins.
pub const INITIAL_PARQUET_CAP: usize = 65_536;

/// Maximum number of columns accepted in a single Parquet table.
pub const MAX_PARQUET_COLUMNS: usize = 4_096;

/// Default maximum number of rows decoded from a Parquet file.
pub const MAX_PARQUET_ROWS: usize = 10_000_000;

/// Default maximum cumulative decoded payload bytes (including decompressed strings)
/// accepted from a single Parquet file (256 MiB).
pub const MAX_PARQUET_DECODED_BYTES: usize = 256 * 1024 * 1024;

/// Detected file format for `--data` and `--newdata` inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DataFileKind {
    /// Standard `.num` JSON object (or `__numenomics_tabular__` columnar wire JSON).
    Json,
    /// Comma-separated values (`.csv`).
    Csv,
    /// Tab-separated values (`.tsv`, `.tab`).
    Tsv,
    /// Apache Parquet columnar file (`.parquet`, `.pq`, or `PAR1` magic header).
    Parquet,
}

/// Bound data together with any hierarchical group label dictionaries inferred from tabular input.
#[derive(Debug, Clone)]
pub struct LoadedModelData {
    /// Bound numeric/integer arrays and dimension sizes.
    pub bound: BoundData,
    /// Per-column hierarchical group label dictionaries (empty for non-tabular JSON inputs).
    pub group_encodings: BTreeMap<String, Vec<String>>,
    /// Per-codomain-dimension unified hierarchical group label dictionaries.
    pub dim_encodings: BTreeMap<String, Vec<String>>,
}

/// Detects the file format from path extension (falling back to `PAR1` Parquet magic bytes).
///
/// # Errors
/// Returns an error string if the file cannot be opened for magic-byte probing when extension
/// detection is ambiguous.
pub fn detect_data_file_kind(path: &Path) -> Result<DataFileKind, String> {
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        match ext.to_ascii_lowercase().as_str() {
            "csv" => return Ok(DataFileKind::Csv),
            "tsv" | "tab" => return Ok(DataFileKind::Tsv),
            "parquet" | "pq" => return Ok(DataFileKind::Parquet),
            "json" => return Ok(DataFileKind::Json),
            _ => {}
        }
    }
    let mut f = File::open(path)
        .map_err(|e| format!("failed to read data file `{}`: {e}", path.display()))?;
    let mut magic = [0_u8; 4];
    let n = f
        .read(&mut magic)
        .map_err(|e| format!("failed to read data file `{}`: {e}", path.display()))?;
    if n == 4 && &magic == b"PAR1" {
        return Ok(DataFileKind::Parquet);
    }
    Ok(DataFileKind::Json)
}

enum ParquetColAcc {
    Bool(Vec<Option<bool>>),
    Int(Vec<Option<i64>>),
    Float(Vec<Option<f64>>),
    Str(Vec<Option<String>>),
}

impl ParquetColAcc {
    fn new_with_try_reserve(kind: &str, cap: usize) -> Result<Self, String> {
        match kind {
            "bool" => {
                let mut v = Vec::new();
                v.try_reserve(cap)
                    .map_err(|e| format!("Parquet allocation failed for bool column: {e}"))?;
                Ok(Self::Bool(v))
            }
            "int" => {
                let mut v = Vec::new();
                v.try_reserve(cap)
                    .map_err(|e| format!("Parquet allocation failed for int column: {e}"))?;
                Ok(Self::Int(v))
            }
            "float" => {
                let mut v = Vec::new();
                v.try_reserve(cap)
                    .map_err(|e| format!("Parquet allocation failed for float column: {e}"))?;
                Ok(Self::Float(v))
            }
            "str" => {
                let mut v = Vec::new();
                v.try_reserve(cap)
                    .map_err(|e| format!("Parquet allocation failed for string column: {e}"))?;
                Ok(Self::Str(v))
            }
            _ => unreachable!("internal Parquet column kind `{kind}`"),
        }
    }

    fn into_column_data(self) -> TabularColumnData {
        match self {
            Self::Bool(v) => TabularColumnData::Bool(v),
            Self::Int(v) => TabularColumnData::Int(v),
            Self::Float(v) => TabularColumnData::Float(v),
            Self::Str(v) => TabularColumnData::Str(v),
        }
    }
}

fn push_checked<T>(vec: &mut Vec<T>, val: T, col_name: &str) -> Result<(), String> {
    if vec.len() == vec.capacity() {
        vec.try_reserve(1).map_err(|e| {
            format!("Parquet allocation failed while growing column `{col_name}`: {e}")
        })?;
    }
    vec.push(val);
    Ok(())
}

/// Reads an Apache Parquet file into a typed [`TabularTable`] with default safety limits
/// ([`MAX_PARQUET_ROWS`] and [`MAX_PARQUET_DECODED_BYTES`]).
///
/// Rejects nested columns, temporal/decimal/binary columns, empty tables, duplicate column
/// names, oversized untrusted metadata, and decoded-byte budget overflows with crisp actionable
/// diagnostics; preserves nulls as `None` so downstream model binding reports exact row and
/// column locations without silent coercion.
///
/// # Errors
/// Returns an error string on I/O errors, corrupt Parquet metadata, unsupported types,
/// duplicate headers, budget violations, row-count mismatches, or 0-row tables.
pub fn read_parquet_table(path: &Path) -> Result<TabularTable, String> {
    read_parquet_table_with_limits(path, MAX_PARQUET_ROWS, MAX_PARQUET_DECODED_BYTES)
}

/// Reads an Apache Parquet file into a typed [`TabularTable`] enforcing explicit `max_rows`
/// and `max_decoded_bytes` budgets against untrusted/compressed inputs.
///
/// # Errors
/// Returns an error string on I/O errors, corrupt or oversized Parquet metadata, unsupported
/// types, duplicate headers, decoded byte/row budget exhaustion, or 0-row tables.
#[allow(clippy::too_many_lines)]
pub fn read_parquet_table_with_limits(
    path: &Path,
    max_rows: usize,
    max_decoded_bytes: usize,
) -> Result<TabularTable, String> {
    let file = File::open(path)
        .map_err(|e| format!("failed to open Parquet file `{}`: {e}", path.display()))?;
    let reader = SerializedFileReader::new(file)
        .map_err(|e| format!("failed to read Parquet file `{}`: {e}", path.display()))?;
    let meta = reader.metadata().file_metadata();
    let schema = meta.schema();
    let fields = schema.get_fields();
    if fields.is_empty() {
        return Err(format!(
            "tabular Parquet file `{}` has 0 columns",
            path.display()
        ));
    }
    if fields.len() > MAX_PARQUET_COLUMNS {
        return Err(format!(
            "tabular Parquet file `{}` has {} columns, exceeding maximum supported limit ({MAX_PARQUET_COLUMNS})",
            path.display(),
            fields.len()
        ));
    }

    let raw_meta_rows = meta.num_rows();
    if raw_meta_rows < 0 {
        return Err(format!(
            "corrupt Parquet metadata in `{}`: negative row count {raw_meta_rows}",
            path.display()
        ));
    }
    let expected_rows = usize::try_from(raw_meta_rows).map_err(|_| {
        format!(
            "Parquet metadata row count {raw_meta_rows} in `{}` exceeds platform limit",
            path.display()
        )
    })?;
    if expected_rows > max_rows {
        return Err(format!(
            "Parquet metadata row count {expected_rows} in `{}` exceeds maximum allowed rows ({max_rows})",
            path.display()
        ));
    }
    // Check row-group sum consistency against footer `num_rows` before allocating.
    let mut row_group_sum: u128 = 0;
    for rg_idx in 0..reader.metadata().num_row_groups() {
        let rg_rows = reader.metadata().row_group(rg_idx).num_rows();
        if rg_rows < 0 {
            return Err(format!(
                "corrupt Parquet row group {rg_idx} in `{}`: negative row count {rg_rows}",
                path.display()
            ));
        }
        row_group_sum = row_group_sum.saturating_add(u128::try_from(rg_rows).unwrap_or(u128::MAX));
        if row_group_sum > max_rows as u128 {
            return Err(format!(
                "Parquet row-group row count in `{}` exceeds maximum allowed rows ({max_rows})",
                path.display()
            ));
        }
    }
    if row_group_sum != expected_rows as u128 {
        return Err(format!(
            "Parquet metadata row count mismatch in `{}`: footer declared {expected_rows}, row groups sum to {row_group_sum}",
            path.display()
        ));
    }

    // Cap initial per-column allocation strictly so crafted metadata cannot OOM/panic.
    let initial_cap = expected_rows.min(INITIAL_PARQUET_CAP);
    let mut col_names = Vec::with_capacity(fields.len());
    let mut col_accs = Vec::with_capacity(fields.len());
    let mut seen = BTreeSet::new();

    for (idx, field) in fields.iter().enumerate() {
        let name = field.name().trim().to_owned();
        if name.is_empty() {
            return Err(format!(
                "empty column header at column {} in Parquet file `{}`",
                idx + 1,
                path.display()
            ));
        }
        if !seen.insert(name.clone()) {
            return Err(format!(
                "duplicate column header `{name}` in Parquet file `{}`",
                path.display()
            ));
        }
        if !field.is_primitive() {
            return Err(format!(
                "unsupported nested Parquet column `{name}` in `{}` \
                 (only flat scalar columns are supported)",
                path.display()
            ));
        }
        let info = field.get_basic_info();
        let logical = info.logical_type();
        let converted = info.converted_type();
        if matches!(
            logical,
            Some(
                LogicalType::Date
                    | LogicalType::Time { .. }
                    | LogicalType::Timestamp { .. }
                    | LogicalType::Decimal { .. }
                    | LogicalType::Uuid
                    | LogicalType::Json
                    | LogicalType::Bson
                    | LogicalType::Float16
            )
        ) || matches!(
            converted,
            ConvertedType::DATE
                | ConvertedType::TIME_MILLIS
                | ConvertedType::TIME_MICROS
                | ConvertedType::TIMESTAMP_MILLIS
                | ConvertedType::TIMESTAMP_MICROS
                | ConvertedType::DECIMAL
                | ConvertedType::INTERVAL
                | ConvertedType::JSON
                | ConvertedType::BSON
        ) {
            return Err(format!(
                "unsupported Parquet logical type for column `{name}` in `{}`; \
                 convert temporal/decimal/special columns explicitly to numeric before modeling",
                path.display()
            ));
        }

        let kind = match field.get_physical_type() {
            PhysicalType::BOOLEAN => "bool",
            PhysicalType::INT32 | PhysicalType::INT64 => "int",
            PhysicalType::FLOAT | PhysicalType::DOUBLE => "float",
            PhysicalType::BYTE_ARRAY => {
                let is_utf8 = matches!(logical, Some(LogicalType::String | LogicalType::Enum))
                    || matches!(converted, ConvertedType::UTF8 | ConvertedType::ENUM);
                if !is_utf8 {
                    return Err(format!(
                        "unsupported binary Parquet column `{name}` in `{}` \
                         (expected UTF-8 string or numeric column)",
                        path.display()
                    ));
                }
                "str"
            }
            other => {
                return Err(format!(
                    "unsupported Parquet physical type `{other}` for column `{name}` in `{}`",
                    path.display()
                ));
            }
        };

        col_names.push(name);
        col_accs.push(ParquetColAcc::new_with_try_reserve(kind, initial_cap)?);
    }

    let row_iter = reader.get_row_iter(None).map_err(|e| {
        format!(
            "failed to iterate rows in Parquet file `{}`: {e}",
            path.display()
        )
    })?;

    let mut n_rows = 0usize;
    let mut decoded_bytes = 0usize;

    let mut add_bytes = |delta: usize| -> Result<(), String> {
        decoded_bytes = decoded_bytes.saturating_add(delta);
        if decoded_bytes > max_decoded_bytes {
            return Err(format!(
                "Parquet decoded payload in `{}` exceeds maximum decoded byte budget ({max_decoded_bytes} bytes)",
                path.display()
            ));
        }
        Ok(())
    };

    for row_res in row_iter {
        let row = row_res.map_err(|e| {
            format!(
                "failed to decode row {} in Parquet file `{}`: {e}",
                n_rows + 1,
                path.display()
            )
        })?;
        n_rows += 1;
        if n_rows > max_rows {
            return Err(format!(
                "Parquet file `{}` exceeds maximum allowed rows ({max_rows})",
                path.display()
            ));
        }

        for (col_idx, (_, cell)) in row.get_column_iter().enumerate() {
            let col_name = &col_names[col_idx];
            match (&mut col_accs[col_idx], cell) {
                (ParquetColAcc::Bool(v), Field::Null) => {
                    add_bytes(std::mem::size_of::<Option<bool>>())?;
                    push_checked(v, None, col_name)?;
                }
                (ParquetColAcc::Bool(v), Field::Bool(b)) => {
                    add_bytes(std::mem::size_of::<Option<bool>>())?;
                    push_checked(v, Some(*b), col_name)?;
                }

                (ParquetColAcc::Int(v), Field::Null) => {
                    add_bytes(std::mem::size_of::<Option<i64>>())?;
                    push_checked(v, None, col_name)?;
                }
                (ParquetColAcc::Int(v), Field::Byte(x)) => {
                    add_bytes(std::mem::size_of::<Option<i64>>())?;
                    push_checked(v, Some(i64::from(*x)), col_name)?;
                }
                (ParquetColAcc::Int(v), Field::Short(x)) => {
                    add_bytes(std::mem::size_of::<Option<i64>>())?;
                    push_checked(v, Some(i64::from(*x)), col_name)?;
                }
                (ParquetColAcc::Int(v), Field::Int(x)) => {
                    add_bytes(std::mem::size_of::<Option<i64>>())?;
                    push_checked(v, Some(i64::from(*x)), col_name)?;
                }
                (ParquetColAcc::Int(v), Field::Long(x)) => {
                    add_bytes(std::mem::size_of::<Option<i64>>())?;
                    push_checked(v, Some(*x), col_name)?;
                }
                (ParquetColAcc::Int(v), Field::UByte(x)) => {
                    add_bytes(std::mem::size_of::<Option<i64>>())?;
                    push_checked(v, Some(i64::from(*x)), col_name)?;
                }
                (ParquetColAcc::Int(v), Field::UShort(x)) => {
                    add_bytes(std::mem::size_of::<Option<i64>>())?;
                    push_checked(v, Some(i64::from(*x)), col_name)?;
                }
                (ParquetColAcc::Int(v), Field::UInt(x)) => {
                    add_bytes(std::mem::size_of::<Option<i64>>())?;
                    push_checked(v, Some(i64::from(*x)), col_name)?;
                }
                (ParquetColAcc::Int(v), Field::ULong(x)) => {
                    let signed = i64::try_from(*x).map_err(|_| {
                        format!(
                            "unsigned 64-bit integer {x} out of signed i64 range at row {n_rows}, \
                             column `{col_name}` in `{}`",
                            path.display()
                        )
                    })?;
                    add_bytes(std::mem::size_of::<Option<i64>>())?;
                    push_checked(v, Some(signed), col_name)?;
                }

                (ParquetColAcc::Float(v), Field::Null) => {
                    add_bytes(std::mem::size_of::<Option<f64>>())?;
                    push_checked(v, None, col_name)?;
                }
                (ParquetColAcc::Float(v), Field::Float(x)) => {
                    add_bytes(std::mem::size_of::<Option<f64>>())?;
                    push_checked(v, Some(f64::from(*x)), col_name)?;
                }
                (ParquetColAcc::Float(v), Field::Double(x)) => {
                    add_bytes(std::mem::size_of::<Option<f64>>())?;
                    push_checked(v, Some(*x), col_name)?;
                }

                (ParquetColAcc::Str(v), Field::Null) => {
                    add_bytes(std::mem::size_of::<Option<String>>())?;
                    push_checked(v, None, col_name)?;
                }
                (ParquetColAcc::Str(v), Field::Str(s)) => {
                    add_bytes(std::mem::size_of::<Option<String>>().saturating_add(s.len()))?;
                    push_checked(v, Some(s.clone()), col_name)?;
                }

                (_, other) => {
                    return Err(format!(
                        "unexpected Parquet cell value `{other}` at row {n_rows}, column `{col_name}` in `{}`",
                        path.display()
                    ));
                }
            }
        }
    }

    if n_rows == 0 {
        return Err(format!(
            "tabular Parquet file `{}` has 0 data rows",
            path.display()
        ));
    }
    if n_rows != expected_rows {
        return Err(format!(
            "Parquet metadata row count mismatch in `{}`: footer declared {expected_rows}, decoded {n_rows}",
            path.display()
        ));
    }

    let columns = col_names
        .into_iter()
        .zip(col_accs)
        .map(|(name, acc)| TabularColumn {
            name,
            data: acc.into_column_data(),
        })
        .collect();

    Ok(TabularTable {
        columns,
        n_rows,
        format: TabularFormat::Parquet,
    })
}

/// Loads a CSV, TSV, or Parquet file into a [`TabularTable`].
///
/// # Errors
/// Returns an error string on I/O, format, syntax, or schema errors.
pub fn load_table_file(path: &Path) -> Result<TabularTable, String> {
    match detect_data_file_kind(path)? {
        DataFileKind::Csv => {
            let raw = fs::read_to_string(path)
                .map_err(|e| format!("failed to read CSV file `{}`: {e}", path.display()))?;
            parse_delimited_table(&raw, Some(','))
        }
        DataFileKind::Tsv => {
            let raw = fs::read_to_string(path)
                .map_err(|e| format!("failed to read TSV file `{}`: {e}", path.display()))?;
            parse_delimited_table(&raw, Some('\t'))
        }
        DataFileKind::Parquet => read_parquet_table(path),
        DataFileKind::Json => {
            let raw = fs::read_to_string(path)
                .map_err(|e| format!("failed to read data file `{}`: {e}", path.display()))?;
            TabularTable::from_json_str(&raw)
        }
    }
}

/// Loads a tabular file (CSV, TSV, Parquet, or columnar wire JSON) and binds it against `model`,
/// returning both [`BoundData`] and group-encoding metadata ([`TabularImportResult`]).
///
/// # Errors
/// Returns an error string on file read, parse, NA/NaN, type, support, or contrast-coding errors.
pub fn load_tabular_data_file(
    path: &Path,
    model: &Model,
    column_map: Option<&BTreeMap<String, Vec<String>>>,
) -> Result<TabularImportResult, String> {
    let table = load_table_file(path)?;
    bind_tabular_to_model(&table, model, column_map)
}

/// Loads model data together with any hierarchical group-encoding dictionaries inferred from
/// tabular inputs (CSV, TSV, Parquet, or columnar wire JSON).
///
/// # Errors
/// Returns an error string if reading, parsing, or model-typed validation fails.
pub fn load_model_data_with_encodings(
    path: &Path,
    model: &Model,
) -> Result<LoadedModelData, String> {
    match detect_data_file_kind(path)? {
        DataFileKind::Csv | DataFileKind::Tsv | DataFileKind::Parquet => {
            let res = load_tabular_data_file(path, model, None)?;
            Ok(LoadedModelData {
                bound: res.bound,
                group_encodings: res.group_encodings,
                dim_encodings: res.dim_encodings,
            })
        }
        DataFileKind::Json => {
            let raw = fs::read_to_string(path)
                .map_err(|e| format!("failed to read data file `{}`: {e}", path.display()))?;
            let val: Value = serde_json::from_str(&raw)
                .map_err(|e| format!("failed to parse JSON data `{}`: {e}", path.display()))?;
            if TabularTable::is_tabular_json_value(&val) {
                let table = TabularTable::from_json_value(&val)?;
                let res = bind_tabular_to_model(&table, model, None)?;
                Ok(LoadedModelData {
                    bound: res.bound,
                    group_encodings: res.group_encodings,
                    dim_encodings: res.dim_encodings,
                })
            } else {
                let bound = parse_bound_data_value(&val, model)?;
                Ok(LoadedModelData {
                    bound,
                    group_encodings: BTreeMap::new(),
                    dim_encodings: BTreeMap::new(),
                })
            }
        }
    }
}

/// Loads model data from JSON, CSV, TSV, or Parquet automatically based on file format.
///
/// # Errors
/// Returns an error string if reading, parsing, or model-typed validation fails.
pub fn load_model_data_file(path: &Path, model: &Model) -> Result<BoundData, String> {
    Ok(load_model_data_with_encodings(path, model)?.bound)
}

/// Loads `predict` `newdata` from JSON, CSV, TSV, or Parquet automatically based on file format,
/// using `known_dim_encodings` from the persisted fit to preserve training group IDs and fail
/// closed when categorical group labels lack a training dictionary.
///
/// # Errors
/// Returns an error string if reading, parsing, or model-typed validation fails.
pub fn load_predict_data_file(
    path: &Path,
    model: &Model,
    known_dim_encodings: Option<&BTreeMap<String, Vec<String>>>,
) -> Result<PredictData, String> {
    match detect_data_file_kind(path)? {
        DataFileKind::Csv | DataFileKind::Tsv | DataFileKind::Parquet => {
            let table = load_table_file(path)?;
            Ok(bind_tabular_to_predict_data(&table, model, None, known_dim_encodings)?.newdata)
        }
        DataFileKind::Json => {
            let raw = fs::read_to_string(path)
                .map_err(|e| format!("failed to read newdata file `{}`: {e}", path.display()))?;
            let val: Value = serde_json::from_str(&raw)
                .map_err(|e| format!("failed to parse JSON newdata `{}`: {e}", path.display()))?;
            if TabularTable::is_tabular_json_value(&val) {
                let table = TabularTable::from_json_value(&val)?;
                Ok(bind_tabular_to_predict_data(&table, model, None, known_dim_encodings)?.newdata)
            } else {
                PredictData::from_json_value(&val, model)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use parquet::basic::Compression;
    use parquet::column::writer::ColumnWriter;
    use parquet::data_type::ByteArray;
    use parquet::file::properties::WriterProperties;
    use parquet::file::writer::SerializedFileWriter;
    use parquet::schema::parser::parse_message_type;
    use std::sync::Arc;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn write_test_parquet(path: &Path, labels: &[&str], ys: &[f64]) {
        let schema = Arc::new(
            parse_message_type(
                "message m { REQUIRED BYTE_ARRAY label (UTF8); REQUIRED DOUBLE y; }",
            )
            .expect("schema"),
        );
        let props = Arc::new(
            WriterProperties::builder()
                .set_compression(Compression::SNAPPY)
                .build(),
        );
        let file = File::create(path).expect("create");
        let mut writer = SerializedFileWriter::new(file, schema, props).expect("writer");
        let mut rg = writer.next_row_group().expect("rg");
        {
            let mut cw = rg.next_column().expect("c0").expect("label");
            if let ColumnWriter::ByteArrayColumnWriter(typed) = cw.untyped() {
                let vals: Vec<ByteArray> = labels.iter().map(|s| ByteArray::from(*s)).collect();
                typed.write_batch(&vals, None, None).expect("write labels");
            }
            cw.close().expect("close label");
        }
        {
            let mut cw = rg.next_column().expect("c1").expect("y");
            if let ColumnWriter::DoubleColumnWriter(typed) = cw.untyped() {
                typed.write_batch(ys, None, None).expect("write y");
            }
            cw.close().expect("close y");
        }
        rg.close().expect("close rg");
        writer.close().expect("close writer");
    }

    #[test]
    fn parquet_enforces_row_and_decoded_byte_budgets_without_oom() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "numenomics_parquet_budget_{}_{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("mkdir");
        let pq = dir.join("budget.parquet");

        // Highly compressible repetitive strings (compresses tiny under Snappy, expands in RAM).
        let big_str = "X".repeat(2048);
        let labels = vec![big_str.as_str(); 20];
        let ys = vec![1.0_f64; 20];
        write_test_parquet(&pq, &labels, &ys);

        // 1. Row limit enforced BEFORE decoding all rows.
        let err_rows = read_parquet_table_with_limits(&pq, 5, MAX_PARQUET_DECODED_BYTES)
            .expect_err("row limit must fail");
        assert!(
            err_rows.contains("exceeds maximum allowed rows (5)"),
            "unexpected row-budget error: {err_rows}"
        );

        // 2. Decoded byte budget enforced on decompressed string expansion.
        let err_bytes = read_parquet_table_with_limits(&pq, MAX_PARQUET_ROWS, 4096)
            .expect_err("byte budget must fail");
        assert!(
            err_bytes.contains("maximum decoded byte budget (4096 bytes)"),
            "unexpected byte-budget error: {err_bytes}"
        );

        // 3. Patch footer Thrift `num_rows` varint (field 3 in FileMetaData) to huge value:
        //    even if Parquet parses a forged huge row count, reader MUST return Err cleanly,
        //    never panic or OOM!
        let mut bytes = fs::read(&pq).expect("read pq");
        let len = bytes.len();
        let footer_len = u32::from_le_bytes(bytes[len - 8..len - 4].try_into().unwrap()) as usize;
        let footer_start = len - 8 - footer_len;
        // Corrupt the footer num_rows / structure or verify huge footer length fails cleanly.
        let mut forged = bytes.clone();
        // Flip footer length to a huge bogus value (1 GiB) -> reader rejects cleanly without OOM.
        forged[len - 8..len - 4].copy_from_slice(&0x4000_0000_u32.to_le_bytes());
        let forged_pq = dir.join("forged_footer.parquet");
        fs::write(&forged_pq, &forged).expect("write forged");
        let err_forged = read_parquet_table(&forged_pq).expect_err("forged footer must fail");
        assert!(
            err_forged.contains("failed to read Parquet file"),
            "unexpected forged error: {err_forged}"
        );

        // Also forge `num_rows` inside valid Thrift FileMetaData (`field 3 = i64` encoded as
        // compact protocol field delta + zigzag varint: 0x16 followed by zigzag(20) = 0x28).
        if let Some(pos) = bytes[footer_start..len - 8]
            .windows(2)
            .position(|w| w == [0x16, 0x28])
        {
            // Patch zigzag(20) -> multi-byte varint? Keep exact byte length by replacing `0x28`
            // (20) with `0x7e` (63), making footer `num_rows = 63` while row group has 20!
            bytes[footer_start + pos + 1] = 0x7e;
            let mismatch_pq = dir.join("mismatch_rows.parquet");
            fs::write(&mismatch_pq, &bytes).expect("write mismatch");
            let err_mismatch =
                read_parquet_table(&mismatch_pq).expect_err("mismatched num_rows must fail");
            assert!(
                err_mismatch.contains("row count mismatch")
                    || err_mismatch.contains("failed to read Parquet file"),
                "unexpected mismatch error: {err_mismatch}"
            );
        }

        let _ = fs::remove_dir_all(&dir);
    }
}

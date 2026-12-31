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
    fn into_column_data(self) -> TabularColumnData {
        match self {
            Self::Bool(v) => TabularColumnData::Bool(v),
            Self::Int(v) => TabularColumnData::Int(v),
            Self::Float(v) => TabularColumnData::Float(v),
            Self::Str(v) => TabularColumnData::Str(v),
        }
    }
}

/// Reads an Apache Parquet file into a typed [`TabularTable`].
///
/// Rejects nested columns, temporal/decimal/binary columns, empty tables, and duplicate column
/// names with crisp actionable diagnostics; preserves nulls as `None` so downstream model binding
/// reports exact row and column locations without silent coercion.
///
/// # Errors
/// Returns an error string on I/O errors, corrupt Parquet metadata, unsupported types,
/// duplicate headers, or 0-row tables.
#[allow(clippy::too_many_lines)]
pub fn read_parquet_table(path: &Path) -> Result<TabularTable, String> {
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

    let expected_rows = usize::try_from(meta.num_rows()).unwrap_or(0);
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

        let acc = match field.get_physical_type() {
            PhysicalType::BOOLEAN => ParquetColAcc::Bool(Vec::with_capacity(expected_rows)),
            PhysicalType::INT32 | PhysicalType::INT64 => {
                ParquetColAcc::Int(Vec::with_capacity(expected_rows))
            }
            PhysicalType::FLOAT | PhysicalType::DOUBLE => {
                ParquetColAcc::Float(Vec::with_capacity(expected_rows))
            }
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
                ParquetColAcc::Str(Vec::with_capacity(expected_rows))
            }
            other => {
                return Err(format!(
                    "unsupported Parquet physical type `{other}` for column `{name}` in `{}`",
                    path.display()
                ));
            }
        };

        col_names.push(name);
        col_accs.push(acc);
    }

    let row_iter = reader.get_row_iter(None).map_err(|e| {
        format!(
            "failed to iterate rows in Parquet file `{}`: {e}",
            path.display()
        )
    })?;

    let mut n_rows = 0usize;
    for row_res in row_iter {
        let row = row_res.map_err(|e| {
            format!(
                "failed to decode row {} in Parquet file `{}`: {e}",
                n_rows + 1,
                path.display()
            )
        })?;
        n_rows += 1;

        for (col_idx, (_, cell)) in row.get_column_iter().enumerate() {
            let col_name = &col_names[col_idx];
            match (&mut col_accs[col_idx], cell) {
                (ParquetColAcc::Bool(v), Field::Null) => v.push(None),
                (ParquetColAcc::Bool(v), Field::Bool(b)) => v.push(Some(*b)),

                (ParquetColAcc::Int(v), Field::Null) => v.push(None),
                (ParquetColAcc::Int(v), Field::Byte(x)) => v.push(Some(i64::from(*x))),
                (ParquetColAcc::Int(v), Field::Short(x)) => v.push(Some(i64::from(*x))),
                (ParquetColAcc::Int(v), Field::Int(x)) => v.push(Some(i64::from(*x))),
                (ParquetColAcc::Int(v), Field::Long(x)) => v.push(Some(*x)),
                (ParquetColAcc::Int(v), Field::UByte(x)) => v.push(Some(i64::from(*x))),
                (ParquetColAcc::Int(v), Field::UShort(x)) => v.push(Some(i64::from(*x))),
                (ParquetColAcc::Int(v), Field::UInt(x)) => v.push(Some(i64::from(*x))),
                (ParquetColAcc::Int(v), Field::ULong(x)) => {
                    let signed = i64::try_from(*x).map_err(|_| {
                        format!(
                            "unsigned 64-bit integer {x} out of signed i64 range at row {n_rows}, \
                             column `{col_name}` in `{}`",
                            path.display()
                        )
                    })?;
                    v.push(Some(signed));
                }

                (ParquetColAcc::Float(v), Field::Null) => v.push(None),
                (ParquetColAcc::Float(v), Field::Float(x)) => v.push(Some(f64::from(*x))),
                (ParquetColAcc::Float(v), Field::Double(x)) => v.push(Some(*x)),

                (ParquetColAcc::Str(v), Field::Null) => v.push(None),
                (ParquetColAcc::Str(v), Field::Str(s)) => v.push(Some(s.clone())),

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

/// Loads model data from JSON, CSV, TSV, or Parquet automatically based on file format.
///
/// # Errors
/// Returns an error string if reading, parsing, or model-typed validation fails.
pub fn load_model_data_file(path: &Path, model: &Model) -> Result<BoundData, String> {
    match detect_data_file_kind(path)? {
        DataFileKind::Csv | DataFileKind::Tsv | DataFileKind::Parquet => {
            Ok(load_tabular_data_file(path, model, None)?.bound)
        }
        DataFileKind::Json => {
            let raw = fs::read_to_string(path)
                .map_err(|e| format!("failed to read data file `{}`: {e}", path.display()))?;
            let val: Value = serde_json::from_str(&raw)
                .map_err(|e| format!("failed to parse JSON data `{}`: {e}", path.display()))?;
            if TabularTable::is_tabular_json_value(&val) {
                let table = TabularTable::from_json_value(&val)?;
                Ok(bind_tabular_to_model(&table, model, None)?.bound)
            } else {
                parse_bound_data_value(&val, model)
            }
        }
    }
}

/// Loads `predict` `newdata` from JSON, CSV, TSV, or Parquet automatically based on file format.
///
/// # Errors
/// Returns an error string if reading, parsing, or model-typed validation fails.
pub fn load_predict_data_file(path: &Path, model: &Model) -> Result<PredictData, String> {
    match detect_data_file_kind(path)? {
        DataFileKind::Csv | DataFileKind::Tsv | DataFileKind::Parquet => {
            let table = load_table_file(path)?;
            Ok(bind_tabular_to_predict_data(&table, model, None, None)?.newdata)
        }
        DataFileKind::Json => {
            let raw = fs::read_to_string(path)
                .map_err(|e| format!("failed to read newdata file `{}`: {e}", path.display()))?;
            let val: Value = serde_json::from_str(&raw)
                .map_err(|e| format!("failed to parse JSON newdata `{}`: {e}", path.display()))?;
            if TabularTable::is_tabular_json_value(&val) {
                let table = TabularTable::from_json_value(&val)?;
                Ok(bind_tabular_to_predict_data(&table, model, None, None)?.newdata)
            } else {
                PredictData::from_json_value(&val, model)
            }
        }
    }
}

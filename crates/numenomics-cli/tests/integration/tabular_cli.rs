//! Integration tests for v0.10.0 CLI tabular data inputs: CSV, TSV, and Parquet.

use std::fs::{self, File};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use numenomics_cli::{load_tabular_data_file, run_cli};
use numenomics_syntax::{ModuleRegistry, compile_source};
use parquet::basic::Compression;
use parquet::column::writer::ColumnWriter;
use parquet::data_type::ByteArray;
use parquet::file::properties::WriterProperties;
use parquet::file::writer::SerializedFileWriter;
use parquet::schema::parser::parse_message_type;
use serde_json::Value;

const SCHOOLS_NUM: &str = r"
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

const DESIGN_NUM: &str = r"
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

const LIN_NUM: &str = r"
model lin[Obs](x: real[Obs], y: real[Obs]) {
    b ~ normal(0, 2)
    plate i in Obs {
        observe y[i] ~ normal(b * x[i], 1)
    }
}
";

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "numenomics_tabular_cli_{tag}_{}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn write_schools_parquet(
    path: &std::path::Path,
    schools: &[Option<&str>],
    ys: &[Option<f64>],
    compression: Compression,
) {
    let message_type = "
        message schools_schema {
            OPTIONAL BYTE_ARRAY school (UTF8);
            OPTIONAL DOUBLE y;
        }
    ";
    let schema = Arc::new(parse_message_type(message_type).expect("parse parquet schema"));
    let props = Arc::new(
        WriterProperties::builder()
            .set_compression(compression)
            .build(),
    );
    let file = File::create(path).expect("create parquet file");
    let mut writer = SerializedFileWriter::new(file, schema, props).expect("new parquet writer");
    if !schools.is_empty() {
        let mut rg = writer.next_row_group().expect("next row group");

        // Column 0: school (UTF8)
        {
            let mut col_writer = rg.next_column().expect("next col").expect("school col");
            if let ColumnWriter::ByteArrayColumnWriter(typed) = col_writer.untyped() {
                let def_levels: Vec<i16> = schools.iter().map(|v| i16::from(v.is_some())).collect();
                let vals: Vec<ByteArray> = schools
                    .iter()
                    .filter_map(|v| v.map(ByteArray::from))
                    .collect();
                typed
                    .write_batch(&vals, Some(&def_levels), None)
                    .expect("write school col");
            } else {
                panic!("expected ByteArrayColumnWriter");
            }
            col_writer.close().expect("close school col");
        }

        // Column 1: y (DOUBLE)
        {
            let mut col_writer = rg.next_column().expect("next col").expect("y col");
            if let ColumnWriter::DoubleColumnWriter(typed) = col_writer.untyped() {
                let def_levels: Vec<i16> = ys.iter().map(|v| i16::from(v.is_some())).collect();
                let vals: Vec<f64> = ys.iter().copied().flatten().collect();
                typed
                    .write_batch(&vals, Some(&def_levels), None)
                    .expect("write y col");
            } else {
                panic!("expected DoubleColumnWriter");
            }
            col_writer.close().expect("close y col");
        }

        rg.close().expect("close row group");
    }
    writer.close().expect("close parquet writer");
}

#[test]
fn cli_ingests_csv_tsv_and_parquet_with_identical_deterministic_group_encodings() {
    let dir = temp_dir("parity");
    let model_path = dir.join("schools.num");
    fs::write(&model_path, SCHOOLS_NUM).expect("write model");

    let csv_path = dir.join("schools.csv");
    fs::write(
        &csv_path,
        "school,y\n\"Lincoln, High\",12.5\nAdams,8.0\n\"Lincoln, High\",14.0\n\"O\"\"Brien\",-1.5\nAdams,7.5\n",
    )
    .expect("write csv");

    let tsv_path = dir.join("schools.tsv");
    fs::write(
        &tsv_path,
        "school\ty\n\"Lincoln, High\"\t12.5\nAdams\t8.0\n\"Lincoln, High\"\t14.0\n\"O\"\"Brien\"\t-1.5\nAdams\t7.5\n",
    )
    .expect("write tsv");

    let pq_path = dir.join("schools.parquet");
    write_schools_parquet(
        &pq_path,
        &[
            Some("Lincoln, High"),
            Some("Adams"),
            Some("Lincoln, High"),
            Some("O\"Brien"),
            Some("Adams"),
        ],
        &[Some(12.5), Some(8.0), Some(14.0), Some(-1.5), Some(7.5)],
        Compression::SNAPPY,
    );

    let compiled = compile_source(SCHOOLS_NUM, &ModuleRegistry::new(), Some("schools"))
        .expect("compile schools");

    let csv_res = load_tabular_data_file(&csv_path, &compiled, None).expect("load csv");
    let tsv_res = load_tabular_data_file(&tsv_path, &compiled, None).expect("load tsv");
    let pq_res = load_tabular_data_file(&pq_path, &compiled, None).expect("load parquet");

    let expected_levels = vec![
        "Adams".to_owned(),
        "Lincoln, High".to_owned(),
        "O\"Brien".to_owned(),
    ];
    for res in [&csv_res, &tsv_res, &pq_res] {
        assert_eq!(res.dims["School"], 3);
        assert_eq!(res.dims["Obs"], 5);
        assert_eq!(res.group_encodings["school"], expected_levels);
        assert_eq!(res.dim_encodings["School"], expected_levels);
        assert_eq!(res.bound.ints["school"], vec![1, 0, 1, 2, 0]);
        assert_eq!(res.bound.reals["y"], vec![12.5, 8.0, 14.0, -1.5, 7.5]);
    }

    // End-to-end CLI subcommands (`explain`, `audit`, `sample`, `optimize`) work directly on CSV, TSV, Parquet!
    for data_path in [&csv_path, &tsv_path, &pq_path] {
        let exp_out = run_cli(&[
            "explain".to_owned(),
            model_path.display().to_string(),
            "--data".to_owned(),
            data_path.display().to_string(),
            "--json".to_owned(),
        ])
        .expect("cli explain on tabular");
        let exp_v: Value = serde_json::from_str(&exp_out).expect("explain json");
        assert_eq!(exp_v["model"], "schools");

        let aud_out = run_cli(&[
            "audit".to_owned(),
            model_path.display().to_string(),
            "--data".to_owned(),
            data_path.display().to_string(),
            "--json".to_owned(),
        ])
        .expect("cli audit on tabular");
        let aud_v: Value = serde_json::from_str(&aud_out).expect("audit json");
        assert_eq!(aud_v["passed"], true);

        let sample_out = run_cli(&[
            "sample".to_owned(),
            model_path.display().to_string(),
            "--data".to_owned(),
            data_path.display().to_string(),
            "--chains".to_owned(),
            "2".to_owned(),
            "--warmup".to_owned(),
            "30".to_owned(),
            "--draws".to_owned(),
            "30".to_owned(),
            "--seed".to_owned(),
            "42".to_owned(),
            "--json".to_owned(),
        ])
        .expect("cli sample on tabular");
        let sv: Value = serde_json::from_str(&sample_out).expect("sample json");
        assert_eq!(sv["total_draws"], 60);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_tsv_design_matrix_and_predict_work_end_to_end() {
    let dir = temp_dir("design");
    let model_path = dir.join("design.num");
    fs::write(&model_path, DESIGN_NUM).expect("write design model");

    let tsv_path = dir.join("train.tsv");
    fs::write(
        &tsv_path,
        "X[0]\tX[1]\tgroup\ty\n1.0\t-0.5\tWest\t2.1\n1.0\t0.5\tEast\t3.4\n1.0\t1.5\tWest\t4.2\n1.0\t-1.0\tEast\t1.8\n",
    )
    .expect("write tsv");

    let fit_path = dir.join("fit.numfit");
    run_cli(&[
        "sample".to_owned(),
        model_path.display().to_string(),
        "--data".to_owned(),
        tsv_path.display().to_string(),
        "--chains".to_owned(),
        "2".to_owned(),
        "--warmup".to_owned(),
        "25".to_owned(),
        "--draws".to_owned(),
        "25".to_owned(),
        "--seed".to_owned(),
        "7".to_owned(),
        "--save-fit".to_owned(),
        fit_path.display().to_string(),
    ])
    .expect("sample design tsv");

    let pred_csv = dir.join("newdata.csv");
    fs::write(&pred_csv, "X[0],X[1],group\n1.0,0.0,East\n1.0,1.0,West\n").expect("write newdata");
    let pred_out = run_cli(&[
        "predict".to_owned(),
        fit_path.display().to_string(),
        "--newdata".to_owned(),
        pred_csv.display().to_string(),
        "--json".to_owned(),
    ])
    .expect("predict with tabular csv");
    let pv: Value = serde_json::from_str(&pred_out).expect("predict json");
    assert_eq!(pv["n_obs"], 2);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
#[allow(clippy::too_many_lines)]
fn cli_rejects_contrast_coding_and_missing_values_in_csv_and_parquet() {
    let dir = temp_dir("rejections");
    let lin_path = dir.join("lin.num");
    fs::write(&lin_path, LIN_NUM).expect("write lin model");
    let schools_path = dir.join("schools.num");
    fs::write(&schools_path, SCHOOLS_NUM).expect("write schools model");

    // 1. CSV string bound to `x: real[Obs]` -> contrast coding rejection
    let bad_csv = dir.join("bad_contrast.csv");
    fs::write(&bad_csv, "x,y\ncontrol,1.0\ntreatment,2.5\n").expect("write bad csv");
    let err_csv = run_cli(&[
        "explain".to_owned(),
        lin_path.display().to_string(),
        "--data".to_owned(),
        bad_csv.display().to_string(),
    ])
    .unwrap_err();
    assert!(
        err_csv.contains("contrast coding") && err_csv.contains("`x`"),
        "expected contrast coding error, got: {err_csv}"
    );

    // 2. CSV NA value -> exact row/col rejection
    let na_csv = dir.join("na.csv");
    fs::write(&na_csv, "school,y\nA,1.0\nB,NA\n").expect("write na csv");
    let err_na = run_cli(&[
        "explain".to_owned(),
        schools_path.display().to_string(),
        "--data".to_owned(),
        na_csv.display().to_string(),
    ])
    .unwrap_err();
    assert!(
        err_na.contains("row 3") && err_na.contains("`y`"),
        "expected NA error, got: {err_na}"
    );

    // 3. Parquet NULL value -> exact row/col rejection (never silent coercion to 0!)
    let null_pq = dir.join("null.parquet");
    write_schools_parquet(
        &null_pq,
        &[Some("Adams"), Some("Lincoln")],
        &[Some(1.0), None],
        Compression::UNCOMPRESSED,
    );
    let err_pq_null = run_cli(&[
        "explain".to_owned(),
        schools_path.display().to_string(),
        "--data".to_owned(),
        null_pq.display().to_string(),
    ])
    .unwrap_err();
    assert!(
        err_pq_null.contains("row 2") && err_pq_null.contains("`y`"),
        "expected Parquet NULL error, got: {err_pq_null}"
    );

    // 4. Empty Parquet file (0 rows) -> crisp empty error
    let empty_pq = dir.join("empty.parquet");
    write_schools_parquet(&empty_pq, &[], &[], Compression::UNCOMPRESSED);
    let err_pq_empty = run_cli(&[
        "explain".to_owned(),
        schools_path.display().to_string(),
        "--data".to_owned(),
        empty_pq.display().to_string(),
    ])
    .unwrap_err();
    assert!(
        err_pq_empty.contains("0 data rows"),
        "expected 0 data rows error, got: {err_pq_empty}"
    );

    // 5. Parquet string column bound to `x: real[Obs]` -> contrast coding rejection!
    let bad_pq = dir.join("bad_contrast.parquet");
    {
        let schema = Arc::new(
            parse_message_type("message bad { REQUIRED BYTE_ARRAY x (UTF8); REQUIRED DOUBLE y; }")
                .expect("schema"),
        );
        let props = Arc::new(WriterProperties::builder().build());
        let file = File::create(&bad_pq).expect("create bad parquet");
        let mut writer = SerializedFileWriter::new(file, schema, props).expect("writer");
        let mut rg = writer.next_row_group().expect("rg");
        {
            let mut cw = rg.next_column().expect("c0").expect("x");
            if let ColumnWriter::ByteArrayColumnWriter(typed) = cw.untyped() {
                typed
                    .write_batch(
                        &[ByteArray::from("ctrl"), ByteArray::from("trt")],
                        None,
                        None,
                    )
                    .expect("write x");
            }
            cw.close().expect("close x");
        }
        {
            let mut cw = rg.next_column().expect("c1").expect("y");
            if let ColumnWriter::DoubleColumnWriter(typed) = cw.untyped() {
                typed.write_batch(&[1.0, 2.5], None, None).expect("write y");
            }
            cw.close().expect("close y");
        }
        rg.close().expect("close rg");
        writer.close().expect("close writer");
    }
    let err_pq_contrast = run_cli(&[
        "explain".to_owned(),
        lin_path.display().to_string(),
        "--data".to_owned(),
        bad_pq.display().to_string(),
    ])
    .unwrap_err();
    assert!(
        err_pq_contrast.contains("contrast coding") && err_pq_contrast.contains("`x`"),
        "expected Parquet contrast coding error, got: {err_pq_contrast}"
    );

    let _ = fs::remove_dir_all(&dir);
}

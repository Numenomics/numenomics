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

#[test]
#[allow(clippy::too_many_lines)]
fn cli_predict_persists_training_group_dictionaries_and_fails_closed_when_missing() {
    let dir = temp_dir("predict_dict");
    let model_path = dir.join("schools.num");
    fs::write(&model_path, SCHOOLS_NUM).expect("write schools model");

    // Train with strong separation: group "A" around -5.0, group "B" around +5.0.
    let train_csv = dir.join("train.csv");
    fs::write(
        &train_csv,
        "school,y\nA,-5.1\nA,-4.9\nA,-5.0\nA,-5.05\nB,5.1\nB,4.9\nB,5.0\nB,5.05\n",
    )
    .expect("write train csv");

    let fit_path = dir.join("fit.numfit");
    run_cli(&[
        "sample".to_owned(),
        model_path.display().to_string(),
        "--data".to_owned(),
        train_csv.display().to_string(),
        "--chains".to_owned(),
        "2".to_owned(),
        "--warmup".to_owned(),
        "60".to_owned(),
        "--draws".to_owned(),
        "60".to_owned(),
        "--seed".to_owned(),
        "42".to_owned(),
        "--save-fit".to_owned(),
        fit_path.display().to_string(),
    ])
    .expect("sample train csv");

    // Verify saved .numfit persisted `dim_encodings` and `group_encodings`.
    let saved_json: Value =
        serde_json::from_str(&fs::read_to_string(&fit_path).expect("read fit")).expect("fit json");
    assert_eq!(
        saved_json["dim_encodings"]["School"],
        serde_json::json!(["A", "B"])
    );
    assert_eq!(
        saved_json["group_encodings"]["school"],
        serde_json::json!(["A", "B"])
    );

    // 1. Single-row "A" -> mean near -5.0
    let pred_a = dir.join("pred_a.csv");
    fs::write(&pred_a, "school\nA\n").expect("write pred_a");
    let out_a: Value = serde_json::from_str(
        &run_cli(&[
            "predict".to_owned(),
            fit_path.display().to_string(),
            "--newdata".to_owned(),
            pred_a.display().to_string(),
            "--kind".to_owned(),
            "epred".to_owned(),
            "--json".to_owned(),
        ])
        .expect("predict A"),
    )
    .expect("json A");
    let mean_a = out_a["summaries"][0]["mean"].as_f64().unwrap();
    assert!(
        mean_a < -2.0,
        "expected group A prediction < -2, got {mean_a}"
    );
    assert_eq!(out_a["n_unseen_groups_drawn"], 0);

    // 2. Single-row "B" -> MUST map to ID 1 (mean near +5.0), NOT ID 0!
    let pred_b = dir.join("pred_b.csv");
    fs::write(&pred_b, "school\nB\n").expect("write pred_b");
    let out_b: Value = serde_json::from_str(
        &run_cli(&[
            "predict".to_owned(),
            fit_path.display().to_string(),
            "--newdata".to_owned(),
            pred_b.display().to_string(),
            "--kind".to_owned(),
            "epred".to_owned(),
            "--json".to_owned(),
        ])
        .expect("predict B"),
    )
    .expect("json B");
    let mean_b = out_b["summaries"][0]["mean"].as_f64().unwrap();
    assert!(
        mean_b > 2.0,
        "expected group B prediction > +2, got {mean_b}"
    );
    assert_eq!(out_b["n_unseen_groups_drawn"], 0);

    // 3. Reordered [B, A] -> [+5, -5]
    let pred_reordered = dir.join("pred_ba.csv");
    fs::write(&pred_reordered, "school\nB\nA\n").expect("write pred_ba");
    let out_reordered: Value = serde_json::from_str(
        &run_cli(&[
            "predict".to_owned(),
            fit_path.display().to_string(),
            "--newdata".to_owned(),
            pred_reordered.display().to_string(),
            "--kind".to_owned(),
            "epred".to_owned(),
            "--json".to_owned(),
        ])
        .expect("predict [B, A]"),
    )
    .expect("json BA");
    assert!(out_reordered["summaries"][0]["mean"].as_f64().unwrap() > 2.0);
    assert!(out_reordered["summaries"][1]["mean"].as_f64().unwrap() < -2.0);

    // 4. Unseen "C" with `--no-allow-new-levels` MUST fail!
    let pred_c = dir.join("pred_c.csv");
    fs::write(&pred_c, "school\nC\n").expect("write pred_c");
    let err_c = run_cli(&[
        "predict".to_owned(),
        fit_path.display().to_string(),
        "--newdata".to_owned(),
        pred_c.display().to_string(),
        "--no-allow-new-levels".to_owned(),
        "--json".to_owned(),
    ])
    .expect_err("unseen group C must be rejected with --no-allow-new-levels");
    assert!(
        err_c.contains("unseen") || err_c.contains("allow_new_levels") || err_c.contains("School"),
        "unexpected unseen-level error: {err_c}"
    );

    // 5. Unseen "C" with `--allow-new-levels` succeeds and draws 1 unseen group!
    let out_c: Value = serde_json::from_str(
        &run_cli(&[
            "predict".to_owned(),
            fit_path.display().to_string(),
            "--newdata".to_owned(),
            pred_c.display().to_string(),
            "--allow-new-levels".to_owned(),
            "--json".to_owned(),
        ])
        .expect("predict C allow_new_levels"),
    )
    .expect("json C");
    assert_eq!(out_c["n_unseen_groups_drawn"], 1);

    // 6. Fail closed when predicting categorical strings against a raw-JSON-trained fit
    //    (which has no persisted `dim_encodings`)!
    let raw_json_data = dir.join("raw.json");
    fs::write(
        &raw_json_data,
        r#"{"dims":{"School":2,"Obs":4},"school":[0,0,1,1],"y":[-5.0,-4.9,5.0,5.1]}"#,
    )
    .expect("write raw json");
    let raw_fit_path = dir.join("raw_fit.numfit");
    run_cli(&[
        "sample".to_owned(),
        model_path.display().to_string(),
        "--data".to_owned(),
        raw_json_data.display().to_string(),
        "--chains".to_owned(),
        "1".to_owned(),
        "--warmup".to_owned(),
        "20".to_owned(),
        "--draws".to_owned(),
        "20".to_owned(),
        "--save-fit".to_owned(),
        raw_fit_path.display().to_string(),
    ])
    .expect("sample raw json");
    let err_missing_dict = run_cli(&[
        "predict".to_owned(),
        raw_fit_path.display().to_string(),
        "--newdata".to_owned(),
        pred_b.display().to_string(),
        "--json".to_owned(),
    ])
    .expect_err("predict string labels without training dim_encodings must fail closed");
    assert!(
        err_missing_dict.contains("training group dictionary"),
        "unexpected fail-closed error: {err_missing_dict}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
#[allow(clippy::too_many_lines)]
fn cli_csv_numeric_looking_labels_and_bool_predictor_train_to_predict() {
    let dir = temp_dir("p2_regressions");

    // P2 #6: numeric-looking CSV labels ["1", "A"] -> predicting single-row "1" maps to ID 0 (-5), NOT ID 1 (+5)!
    let schools_path = dir.join("schools.num");
    fs::write(&schools_path, SCHOOLS_NUM).expect("write schools");
    let num_lbl_train = dir.join("num_lbl_train.csv");
    fs::write(
        &num_lbl_train,
        "school,y\n1,-5.1\n1,-4.9\n1,-5.0\nA,5.1\nA,4.9\nA,5.0\n",
    )
    .expect("write num_lbl_train");
    let num_lbl_fit = dir.join("num_lbl.numfit");
    run_cli(&[
        "sample".to_owned(),
        schools_path.display().to_string(),
        "--data".to_owned(),
        num_lbl_train.display().to_string(),
        "--chains".to_owned(),
        "2".to_owned(),
        "--warmup".to_owned(),
        "50".to_owned(),
        "--draws".to_owned(),
        "50".to_owned(),
        "--seed".to_owned(),
        "19".to_owned(),
        "--save-fit".to_owned(),
        num_lbl_fit.display().to_string(),
    ])
    .expect("sample num_lbl");

    let pred_one = dir.join("pred_one.csv");
    fs::write(&pred_one, "school\n1\n").expect("write pred_one");
    let out_one: Value = serde_json::from_str(
        &run_cli(&[
            "predict".to_owned(),
            num_lbl_fit.display().to_string(),
            "--newdata".to_owned(),
            pred_one.display().to_string(),
            "--kind".to_owned(),
            "epred".to_owned(),
            "--json".to_owned(),
        ])
        .expect("predict numeric label 1"),
    )
    .expect("json one");
    let mean_one = out_one["summaries"][0]["mean"].as_f64().unwrap();
    assert!(
        mean_one < -2.0,
        "expected label \"1\" (ID 0) prediction < -2, got {mean_one}"
    );

    // P2 #5: End-to-end CSV train -> predict with `bool[Obs]` predictor column!
    let bool_model = r"
model bool_reg[Obs](flag: bool[Obs], y: real[Obs]) {
    b0 ~ normal(0, 5)
    b1 ~ normal(0, 5)
    sigma: positive ~ exponential(1)
    plate i in Obs {
        observe y[i] ~ normal(select(flag[i], b1, b0), sigma)
    }
}
";
    let bool_path = dir.join("bool_reg.num");
    fs::write(&bool_path, bool_model).expect("write bool_reg");
    let bool_train = dir.join("bool_train.csv");
    fs::write(
        &bool_train,
        "flag,y\nfalse,-4.0\nfalse,-4.1\nfalse,-3.9\ntrue,4.0\ntrue,4.1\ntrue,3.9\n",
    )
    .expect("write bool_train");
    let bool_fit = dir.join("bool.numfit");
    run_cli(&[
        "sample".to_owned(),
        bool_path.display().to_string(),
        "--data".to_owned(),
        bool_train.display().to_string(),
        "--chains".to_owned(),
        "2".to_owned(),
        "--warmup".to_owned(),
        "40".to_owned(),
        "--draws".to_owned(),
        "40".to_owned(),
        "--seed".to_owned(),
        "23".to_owned(),
        "--save-fit".to_owned(),
        bool_fit.display().to_string(),
    ])
    .expect("sample bool_reg");

    let bool_pred_csv = dir.join("bool_pred.csv");
    fs::write(&bool_pred_csv, "flag\ntrue\nfalse\n").expect("write bool_pred");
    let out_bool: Value = serde_json::from_str(
        &run_cli(&[
            "predict".to_owned(),
            bool_fit.display().to_string(),
            "--newdata".to_owned(),
            bool_pred_csv.display().to_string(),
            "--kind".to_owned(),
            "epred".to_owned(),
            "--json".to_owned(),
        ])
        .expect("predict bool csv"),
    )
    .expect("json bool");
    assert!(out_bool["summaries"][0]["mean"].as_f64().unwrap() > 1.5);
    assert!(out_bool["summaries"][1]["mean"].as_f64().unwrap() < -1.5);

    // B2: Predicting from a Parquet file with an Int64 `school` column `[1]` against
    // a fit trained on `["1", "A"]` MUST map `1` -> `"1"` (ID 0, mean ~ -5), NOT ID 1 (+5)!
    let pq_int_path = dir.join("pred_int_school.parquet");
    let pq_schema = Arc::new(
        parse_message_type("message schema { REQUIRED INT64 school; }").expect("parse schema"),
    );
    let pq_file = fs::File::create(&pq_int_path).expect("create parquet");
    let mut pq_writer = SerializedFileWriter::new(
        pq_file,
        pq_schema,
        Arc::new(WriterProperties::builder().build()),
    )
    .expect("parquet writer");
    {
        let mut rg = pq_writer.next_row_group().expect("row group");
        let mut col = rg.next_column().expect("next col").expect("col");
        if let ColumnWriter::Int64ColumnWriter(typed) = col.untyped() {
            typed
                .write_batch(&[1_i64], None, None)
                .expect("write int64");
        } else {
            panic!("expected Int64ColumnWriter");
        }
        col.close().expect("close col");
        rg.close().expect("close rg");
    }
    pq_writer.close().expect("close parquet");

    let out_pq_one: Value = serde_json::from_str(
        &run_cli(&[
            "predict".to_owned(),
            num_lbl_fit.display().to_string(),
            "--newdata".to_owned(),
            pq_int_path.display().to_string(),
            "--kind".to_owned(),
            "epred".to_owned(),
            "--json".to_owned(),
        ])
        .expect("predict parquet int64 label 1"),
    )
    .expect("json pq one");
    let mean_pq_one = out_pq_one["summaries"][0]["mean"].as_f64().unwrap();
    assert!(
        mean_pq_one < -2.0,
        "expected Parquet Int64 [1] to map to label \"1\" (ID 0, < -2), got {mean_pq_one}"
    );

    // B1: Scalar `bool` data trains AND predicts cleanly via both CSV and JSON!
    let scalar_bool_model = r"
model sb[Obs](flag: bool, y: real[Obs]) {
    b0 ~ normal(0, 5)
    b1 ~ normal(0, 5)
    sigma: positive ~ exponential(1)
    plate i in Obs {
        observe y[i] ~ normal(select(flag, b1, b0), sigma)
    }
}
";
    let sb_path = dir.join("sb.num");
    fs::write(&sb_path, scalar_bool_model).expect("write sb");
    let sb_train = dir.join("sb_train.csv");
    fs::write(&sb_train, "flag,y\ntrue,4.0\ntrue,4.1\ntrue,3.9\n").expect("write sb_train");
    let sb_fit = dir.join("sb.numfit");
    run_cli(&[
        "sample".to_owned(),
        sb_path.display().to_string(),
        "--data".to_owned(),
        sb_train.display().to_string(),
        "--chains".to_owned(),
        "2".to_owned(),
        "--warmup".to_owned(),
        "40".to_owned(),
        "--draws".to_owned(),
        "40".to_owned(),
        "--seed".to_owned(),
        "29".to_owned(),
        "--save-fit".to_owned(),
        sb_fit.display().to_string(),
    ])
    .expect("sample scalar bool");

    // Predict scalar bool via JSON (`flag: true`)
    let sb_pred_json = dir.join("sb_pred.json");
    fs::write(&sb_pred_json, r#"{"dims":{"Obs":1},"flag":true}"#).expect("write sb_pred_json");
    let out_sb_json: Value = serde_json::from_str(
        &run_cli(&[
            "predict".to_owned(),
            sb_fit.display().to_string(),
            "--newdata".to_owned(),
            sb_pred_json.display().to_string(),
            "--kind".to_owned(),
            "epred".to_owned(),
            "--json".to_owned(),
        ])
        .expect("predict scalar bool json"),
    )
    .expect("json sb json");
    assert!(out_sb_json["summaries"][0]["mean"].as_f64().unwrap() > 1.5);

    // Predict scalar bool via CSV (`flag\ntrue\n`)
    let sb_pred_csv = dir.join("sb_pred.csv");
    fs::write(&sb_pred_csv, "flag\ntrue\n").expect("write sb_pred_csv");
    let out_sb_csv: Value = serde_json::from_str(
        &run_cli(&[
            "predict".to_owned(),
            sb_fit.display().to_string(),
            "--newdata".to_owned(),
            sb_pred_csv.display().to_string(),
            "--kind".to_owned(),
            "epred".to_owned(),
            "--json".to_owned(),
        ])
        .expect("predict scalar bool csv"),
    )
    .expect("json sb csv");
    assert!(out_sb_csv["summaries"][0]["mean"].as_f64().unwrap() > 1.5);

    let _ = fs::remove_dir_all(&dir);
}

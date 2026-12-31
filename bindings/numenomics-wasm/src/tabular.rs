//! Client-side tabular CSV/TSV -> `.num` data importer (`parse_tabular_for_model`).
//!
//! Thin `wasm_bindgen` adapter over [`numenomics_lower::tabular::parse_tabular_for_model_json`],
//! ensuring identical RFC-4180 CSV/TSV parsing, deterministic `0..G-1` hierarchical group ID
//! encoding, and strict rejection of automatic contrast coding across WASM, CLI, and language
//! bindings.

#![forbid(unsafe_code)]

use wasm_bindgen::prelude::*;

pub use numenomics_lower::tabular::parse_tabular_for_model_json;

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
    use serde_json::Value;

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

        let csv_pos_neg = "se,y\n0.5,1.0\n0.0,2.0\n";
        let err_pos_neg =
            parse_tabular_for_model_json(csv_pos_neg, pos_model, None, None).unwrap_err();
        assert!(
            err_pos_neg.contains("row 3") && err_pos_neg.contains("positive"),
            "unexpected error for non-positive value: {err_pos_neg}"
        );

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
        assert_eq!(data_v["home_team"], serde_json::json!([0, 1]));
        assert_eq!(data_v["away_team"], serde_json::json!([1, 2]));

        let mixed_csv = "home_team,away_team,y\n0,B,1.2\n1,C,-0.5\n";
        let mixed_err =
            parse_tabular_for_model_json(mixed_csv, match_model, Some("bradley_terry"), None)
                .unwrap_err();
        assert!(
            mixed_err.contains("cannot mix raw integer IDs") && mixed_err.contains("`Team`"),
            "unexpected mixed int/string error: {mixed_err}"
        );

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

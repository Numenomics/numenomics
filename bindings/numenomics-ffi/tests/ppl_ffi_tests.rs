//! FFI contract tests for `bindings/numenomics-ffi/src/ppl.rs` (`numenomics_ppl.h`).

use std::ffi::{CStr, CString, c_char};
use std::ptr;

use numenomics_ffi::ppl::{
    numenomics_ppl_audit, numenomics_ppl_check, numenomics_ppl_explain, numenomics_ppl_import_stan,
    numenomics_ppl_laplace, numenomics_ppl_log_density, numenomics_ppl_loo,
    numenomics_ppl_loo_compare, numenomics_ppl_optimize, numenomics_ppl_pathfinder,
    numenomics_ppl_predict, numenomics_ppl_priorsense, numenomics_ppl_sample,
    numenomics_ppl_sample_with_mode, numenomics_ppl_sbc, numenomics_ppl_string_free,
};
use numenomics_ffi::{
    NUMENOMICS_ERR_INVALID_ARG, NUMENOMICS_ERR_NULL_POINTER, NUMENOMICS_ERR_ORACLE_EVAL,
    NUMENOMICS_OK, NumenomicsError, numenomics_error_code, numenomics_error_free,
    numenomics_error_message,
};
use serde_json::Value;

const NORMAL_MEAN_NUM: &str = r"
model normal_mean[N](y: real[N]) {
    mu: real ~ normal(0, 5)
    sigma: positive ~ half_normal(2)
    plate i in N {
        observe y[i] ~ normal(mu, sigma)
    }
}
";

const EIGHT_SCHOOLS_NUM: &str = r"
model eight_schools[J](y: real[J], sigma: positive[J]) {
    mu: real ~ normal(0, 5)
    tau: positive ~ half_cauchy(5)
    plate j in J {
        theta[j]: real ~ normal(mu, tau)
        observe y[j] ~ normal(theta[j], sigma[j])
    }
}
";

fn take_json_string(ptr: *mut c_char) -> Value {
    assert!(!ptr.is_null(), "expected non-null out_json");
    // SAFETY: `ptr` was returned by a `numenomics_ppl_*` function with status `NUMENOMICS_OK`.
    let text = unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .expect("valid UTF-8")
        .to_owned();
    // SAFETY: Caller owns `ptr` and frees it once via `numenomics_ppl_string_free`.
    unsafe {
        numenomics_ppl_string_free(ptr);
    }
    serde_json::from_str(&text).expect("valid JSON output")
}

fn take_error(err: *mut NumenomicsError) -> (i32, String) {
    assert!(!err.is_null(), "expected non-null out_err");
    // SAFETY: `err` was populated by a failing `numenomics_ppl_*` call.
    let code = unsafe { numenomics_error_code(err) };
    // SAFETY: `err` is valid until `numenomics_error_free`.
    let msg = unsafe { CStr::from_ptr(numenomics_error_message(err)) }
        .to_str()
        .expect("valid UTF-8")
        .to_owned();
    // SAFETY: Caller owns `err` and frees it once.
    unsafe {
        numenomics_error_free(err);
    }
    (code, msg)
}

#[test]
fn ppl_string_free_null_is_safe_noop() {
    // SAFETY: NULL is explicitly documented as a safe no-op.
    unsafe {
        numenomics_ppl_string_free(ptr::null_mut());
    }
}

#[test]
fn ppl_check_valid_and_invalid_models() {
    let src = CString::new(NORMAL_MEAN_NUM).unwrap();
    let mut out_json: *mut c_char = ptr::null_mut();
    let mut out_err: *mut NumenomicsError = ptr::null_mut();

    // SAFETY: Valid pointers and NUL-terminated string.
    let rc = unsafe {
        numenomics_ppl_check(
            src.as_ptr(),
            ptr::null(),
            &raw mut out_json,
            &raw mut out_err,
        )
    };
    assert_eq!(rc, NUMENOMICS_OK);
    assert!(out_err.is_null());
    let doc = take_json_string(out_json);
    assert_eq!(doc["ok"], true);
    assert_eq!(doc["model"], "normal_mean");
    assert_eq!(doc["params"], 2);
    assert_eq!(doc["data_vars"], 1);
    assert!(doc["model_hash"].as_str().is_some_and(|h| h.len() == 64));

    // Invalid .num returns NUMENOMICS_OK with structured diagnostics (`ok: false`)
    let bad = CString::new("model broken( { ???").unwrap();
    let mut out_json2: *mut c_char = ptr::null_mut();
    let mut out_err2: *mut NumenomicsError = ptr::null_mut();
    // SAFETY: Valid pointers and NUL-terminated string.
    let rc2 = unsafe {
        numenomics_ppl_check(
            bad.as_ptr(),
            ptr::null(),
            &raw mut out_json2,
            &raw mut out_err2,
        )
    };
    assert_eq!(rc2, NUMENOMICS_OK);
    assert!(out_err2.is_null());
    let doc2 = take_json_string(out_json2);
    assert_eq!(doc2["ok"], false);
    assert_eq!(doc2["stage"], "parse");
    assert_ne!(doc2["diagnostics"].as_array().unwrap().len(), 0);
}

#[test]
fn ppl_null_pointer_guards_on_all_entrypoints() {
    let src = CString::new(NORMAL_MEAN_NUM).unwrap();
    let mut out_json: *mut c_char = ptr::null_mut();
    let mut out_err: *mut NumenomicsError = ptr::null_mut();

    // Null source
    // SAFETY: Intentionally passing NULL source to test defensive guard.
    let rc = unsafe {
        numenomics_ppl_check(
            ptr::null(),
            ptr::null(),
            &raw mut out_json,
            &raw mut out_err,
        )
    };
    assert_eq!(rc, NUMENOMICS_ERR_NULL_POINTER);
    assert!(out_json.is_null());
    let (code, msg) = take_error(out_err);
    assert_eq!(code, NUMENOMICS_ERR_NULL_POINTER);
    assert!(msg.contains("source"));

    // Null out_json
    out_err = ptr::null_mut();
    // SAFETY: Intentionally passing NULL out_json to test defensive guard.
    let rc = unsafe {
        numenomics_ppl_explain(
            src.as_ptr(),
            ptr::null(),
            ptr::null(),
            6,
            ptr::null_mut(),
            &raw mut out_err,
        )
    };
    assert_eq!(rc, NUMENOMICS_ERR_NULL_POINTER);
    let (code, _) = take_error(out_err);
    assert_eq!(code, NUMENOMICS_ERR_NULL_POINTER);

    // Out-of-range optimize level in explain (> 7)
    out_json = ptr::null_mut();
    out_err = ptr::null_mut();
    // SAFETY: Valid pointers, invalid optimize=8.
    let rc = unsafe {
        numenomics_ppl_explain(
            src.as_ptr(),
            ptr::null(),
            ptr::null(),
            8,
            &raw mut out_json,
            &raw mut out_err,
        )
    };
    assert_eq!(rc, NUMENOMICS_ERR_INVALID_ARG);
    assert!(out_json.is_null());
    let (code, msg) = take_error(out_err);
    assert_eq!(code, NUMENOMICS_ERR_INVALID_ARG);
    assert!(msg.contains("optimize"));

    // Invalid chains = 0 in sample
    out_json = ptr::null_mut();
    out_err = ptr::null_mut();
    // SAFETY: Valid pointers, invalid chains=0.
    let rc = unsafe {
        numenomics_ppl_sample(
            src.as_ptr(),
            ptr::null(),
            ptr::null(),
            0,
            10,
            10,
            42,
            &raw mut out_json,
            &raw mut out_err,
        )
    };
    assert_eq!(rc, NUMENOMICS_ERR_INVALID_ARG);
    assert!(out_json.is_null());
    let (code, msg) = take_error(out_err);
    assert_eq!(code, NUMENOMICS_ERR_INVALID_ARG);
    assert!(msg.contains("chains"));
}

#[test]
fn ppl_explain_and_audit_eight_schools() {
    let src = CString::new(EIGHT_SCHOOLS_NUM).unwrap();
    let data = CString::new(
        r#"{"dims":{"J":8},"y":[28.0,8.0,-3.0,7.0,-1.0,1.0,18.0,12.0],"sigma":[15.0,10.0,16.0,11.0,9.0,11.0,10.0,18.0]}"#,
    )
    .unwrap();

    let mut out_json: *mut c_char = ptr::null_mut();
    let mut out_err: *mut NumenomicsError = ptr::null_mut();
    // SAFETY: Valid pointers and NUL-terminated UTF-8 strings.
    let rc = unsafe {
        numenomics_ppl_explain(
            src.as_ptr(),
            data.as_ptr(),
            ptr::null(),
            6,
            &raw mut out_json,
            &raw mut out_err,
        )
    };
    assert_eq!(rc, NUMENOMICS_OK);
    assert!(out_err.is_null());
    let exp = take_json_string(out_json);
    assert_eq!(exp["model"], "eight_schools");
    assert_eq!(exp["orig_dim"], 10);
    assert!(exp["reduced_dim"].as_u64().unwrap() < 10);
    assert!(exp["certificates_verified"].as_u64().unwrap() >= 1);

    let mut audit_json: *mut c_char = ptr::null_mut();
    let mut audit_err: *mut NumenomicsError = ptr::null_mut();
    // SAFETY: Valid pointers and NUL-terminated UTF-8 strings.
    let rc_audit = unsafe {
        numenomics_ppl_audit(
            src.as_ptr(),
            data.as_ptr(),
            ptr::null(),
            &raw mut audit_json,
            &raw mut audit_err,
        )
    };
    assert_eq!(rc_audit, NUMENOMICS_OK);
    assert!(audit_err.is_null());
    let audit = take_json_string(audit_json);
    assert_eq!(audit["passed"], true);
    assert_eq!(audit["ok"], true);
    assert!(audit["max_diff"].as_f64().unwrap() < audit["tolerance"].as_f64().unwrap());
}

#[test]
fn ppl_sample_returns_valid_numfit_v1() {
    let src = CString::new(NORMAL_MEAN_NUM).unwrap();
    let data = CString::new(r#"{"dims":{"N":6},"y":[2.1,1.9,2.4,1.8,2.0,2.2]}"#).unwrap();

    let mut out_json: *mut c_char = ptr::null_mut();
    let mut out_err: *mut NumenomicsError = ptr::null_mut();
    // SAFETY: Valid pointers and sampling arguments.
    let rc = unsafe {
        numenomics_ppl_sample(
            src.as_ptr(),
            data.as_ptr(),
            ptr::null(),
            2,
            80,
            60,
            12345,
            &raw mut out_json,
            &raw mut out_err,
        )
    };
    assert_eq!(rc, NUMENOMICS_OK);
    assert!(out_err.is_null());
    let fit = take_json_string(out_json);
    assert_eq!(fit["schema_version"], "numfit/v1");
    assert_eq!(fit["model_name"], "normal_mean");
    assert_eq!(fit["chains"], 2);
    assert_eq!(fit["draws_per_chain"], 60);
    assert_eq!(fit["draws"].as_array().unwrap().len(), 120);
    let summaries = fit["summaries"].as_array().unwrap();
    assert_eq!(summaries.len(), 2);
}

#[test]
fn ppl_import_stan_translates_valid_and_rejects_unsupported() {
    let stan = CString::new(
        r"
        data { int<lower=1> N; vector[N] y; }
        parameters { real mu; real<lower=0> sigma; }
        model { mu ~ normal(0, 5); sigma ~ normal(0, 2); y ~ normal(mu, sigma); }
        ",
    )
    .unwrap();
    let model_name = CString::new("stan_normal").unwrap();
    let mut out_json: *mut c_char = ptr::null_mut();
    let mut out_err: *mut NumenomicsError = ptr::null_mut();

    // SAFETY: Valid pointers and NUL-terminated UTF-8 strings.
    let rc = unsafe {
        numenomics_ppl_import_stan(
            stan.as_ptr(),
            ptr::null(),
            model_name.as_ptr(),
            &raw mut out_json,
            &raw mut out_err,
        )
    };
    assert_eq!(rc, NUMENOMICS_OK);
    assert!(out_err.is_null());
    let imported = take_json_string(out_json);
    assert_eq!(imported["model_name"], "stan_normal");
    assert_eq!(imported["evidence"], "assumed:stan-import");
    assert!(
        imported["num_source"]
            .as_str()
            .unwrap()
            .contains("half_normal")
    );

    let bad_stan = CString::new(
        "parameters { real mu; } model { int i = 0; while (i < 1) { i = i + 1; } mu ~ normal(0, 1); }",
    )
    .unwrap();
    let mut out_json2: *mut c_char = ptr::null_mut();
    let mut out_err2: *mut NumenomicsError = ptr::null_mut();
    // SAFETY: Valid pointers, unsupported Stan construct.
    let rc2 = unsafe {
        numenomics_ppl_import_stan(
            bad_stan.as_ptr(),
            ptr::null(),
            ptr::null(),
            &raw mut out_json2,
            &raw mut out_err2,
        )
    };
    assert_eq!(rc2, NUMENOMICS_ERR_INVALID_ARG);
    assert!(out_json2.is_null());
    let (code, _msg) = take_error(out_err2);
    assert_eq!(code, NUMENOMICS_ERR_INVALID_ARG);
}

#[test]
fn ppl_log_density_matches_analytic_normal_and_outside_support() {
    let src = CString::new(NORMAL_MEAN_NUM).unwrap();
    let data = CString::new(r#"{"dims":{"N":2},"y":[1.0,3.0]}"#).unwrap();
    let params = CString::new(r#"{"mu":2.0,"sigma":1.5}"#).unwrap();

    let mut out_json: *mut c_char = ptr::null_mut();
    let mut out_err: *mut NumenomicsError = ptr::null_mut();
    // SAFETY: Valid pointers and NUL-terminated UTF-8 strings.
    let rc = unsafe {
        numenomics_ppl_log_density(
            src.as_ptr(),
            data.as_ptr(),
            params.as_ptr(),
            ptr::null(),
            &raw mut out_json,
            &raw mut out_err,
        )
    };
    assert_eq!(rc, NUMENOMICS_OK);
    assert!(out_err.is_null());
    let res = take_json_string(out_json);
    assert_eq!(res["ok"], true);
    assert_eq!(res["outcome"], "finite");
    let lp = res["log_density"].as_f64().unwrap();
    let ln2pi = (2.0 * std::f64::consts::PI).ln();
    let expected = (-0.5 * ln2pi - 5.0_f64.ln() - 0.5 * (2.0 / 5.0_f64).powi(2))
        + (2.0_f64.ln() - 0.5 * ln2pi - 2.0_f64.ln() - 0.5 * (1.5 / 2.0_f64).powi(2))
        + 2.0 * (-0.5 * ln2pi - 1.5_f64.ln() - 0.5 * (1.0 / 1.5_f64).powi(2));
    assert!((lp - expected).abs() < 1e-12, "lp={lp} expected={expected}");

    // Negative sigma is outside support -> outcome == "outside_support"
    let bad_params = CString::new(r#"{"mu":2.0,"sigma":-0.5}"#).unwrap();
    let mut out_json2: *mut c_char = ptr::null_mut();
    let mut out_err2: *mut NumenomicsError = ptr::null_mut();
    // SAFETY: Valid pointers.
    let rc2 = unsafe {
        numenomics_ppl_log_density(
            src.as_ptr(),
            data.as_ptr(),
            bad_params.as_ptr(),
            ptr::null(),
            &raw mut out_json2,
            &raw mut out_err2,
        )
    };
    assert_eq!(rc2, NUMENOMICS_OK);
    assert!(out_err2.is_null());
    let res2 = take_json_string(out_json2);
    assert_eq!(res2["ok"], true);
    assert_eq!(res2["outcome"], "outside_support");
    assert!(res2["log_density"].is_null());
}

const NORMAL_TIGHT_PRIOR_NUM: &str = r"
model normal_tight[N](y: real[N]) {
    mu: real ~ normal(0, 0.25)
    sigma: positive ~ half_normal(2)
    plate i in N {
        observe y[i] ~ normal(mu, sigma)
    }
}
";

const LOGISTIC_REG_NUM: &str = r"
model logistic_reg[N](x: real[N], y: int[N]) {
    alpha: real ~ normal(0, 2)
    beta: real ~ normal(0, 2)
    plate i in N {
        observe y[i] ~ bernoulli_logit(alpha + beta * x[i])
    }
}
";

const GROUPED_HIER_NUM: &str = r"
model grouped_hier[G, N](group: index[G][N], y: real[N]) {
    mu: real ~ normal(0, 3)
    tau: positive ~ half_normal(1)
    sigma: positive ~ half_normal(1)
    plate g in G {
        a[g]: real ~ normal(mu, tau)
    }
    plate i in N {
        observe y[i] ~ normal(a[group[i]], sigma)
    }
}
";

fn sample_fit_json(
    src: &str,
    data: &str,
    chains: usize,
    warmup: usize,
    draws: usize,
    seed: u64,
) -> String {
    let c_src = CString::new(src).unwrap();
    let c_data = CString::new(data).unwrap();
    let mut out_json: *mut c_char = ptr::null_mut();
    let mut out_err: *mut NumenomicsError = ptr::null_mut();
    // SAFETY: Valid pointers and NUL-terminated UTF-8 strings.
    let rc = unsafe {
        numenomics_ppl_sample(
            c_src.as_ptr(),
            c_data.as_ptr(),
            ptr::null(),
            chains,
            warmup,
            draws,
            seed,
            &raw mut out_json,
            &raw mut out_err,
        )
    };
    assert_eq!(rc, NUMENOMICS_OK, "sample_fit_json failed");
    assert!(out_err.is_null());
    assert!(!out_json.is_null());
    // SAFETY: `out_json` is owned by caller until `numenomics_ppl_string_free`.
    let text = unsafe { CStr::from_ptr(out_json) }
        .to_str()
        .expect("valid UTF-8")
        .to_owned();
    // SAFETY: Free once via `numenomics_ppl_string_free`.
    unsafe {
        numenomics_ppl_string_free(out_json);
    }
    text
}

#[test]
fn ppl_loo_and_loo_compare_end_to_end() {
    let data = r#"{"dims":{"N":6},"y":[2.1,1.9,2.4,1.8,2.0,2.2]}"#;
    let fit1 = sample_fit_json(NORMAL_MEAN_NUM, data, 2, 80, 80, 101);
    let fit2 = sample_fit_json(NORMAL_TIGHT_PRIOR_NUM, data, 2, 80, 80, 102);

    let c_fit1 = CString::new(fit1).unwrap();
    let c_fit2 = CString::new(fit2).unwrap();
    let c_data = CString::new(data).unwrap();

    let mut out_loo1: *mut c_char = ptr::null_mut();
    let mut out_err: *mut NumenomicsError = ptr::null_mut();
    // SAFETY: Valid pointers and NUL-terminated UTF-8 strings.
    let rc1 = unsafe {
        numenomics_ppl_loo(
            c_fit1.as_ptr(),
            c_data.as_ptr(),
            &raw mut out_loo1,
            &raw mut out_err,
        )
    };
    assert_eq!(rc1, NUMENOMICS_OK);
    assert!(out_err.is_null());
    let loo1 = take_json_string(out_loo1);
    assert_eq!(loo1["model_name"], "normal_mean");
    assert_eq!(loo1["n_obs"], 6);
    assert_eq!(loo1["n_draws"], 160);
    assert!(loo1["elpd_loo"].as_f64().unwrap().is_finite());
    assert!(loo1["se_elpd_loo"].as_f64().unwrap().is_finite());
    assert!(loo1["p_loo"].as_f64().unwrap().is_finite());
    assert!(loo1["elpd_waic"].as_f64().unwrap().is_finite());
    assert_eq!(loo1["pointwise_elpd"].as_array().unwrap().len(), 6);
    assert_eq!(loo1["pointwise_pareto_k"].as_array().unwrap().len(), 6);
    let k_total = loo1["n_k_good"].as_u64().unwrap()
        + loo1["n_k_ok"].as_u64().unwrap()
        + loo1["n_k_bad"].as_u64().unwrap()
        + loo1["n_k_very_bad"].as_u64().unwrap();
    assert_eq!(k_total, 6);

    let mut out_loo2: *mut c_char = ptr::null_mut();
    // SAFETY: Valid pointers and NUL-terminated UTF-8 strings.
    let rc2 = unsafe {
        numenomics_ppl_loo(
            c_fit2.as_ptr(),
            c_data.as_ptr(),
            &raw mut out_loo2,
            &raw mut out_err,
        )
    };
    assert_eq!(rc2, NUMENOMICS_OK);
    assert!(out_err.is_null());
    let loo2 = take_json_string(out_loo2);
    assert_eq!(loo2["model_name"], "normal_tight");

    // Compare via JSON object form
    let obj_payload = serde_json::json!({ "wide": loo1, "tight": loo2 }).to_string();
    let c_obj = CString::new(obj_payload).unwrap();
    let mut out_cmp: *mut c_char = ptr::null_mut();
    // SAFETY: Valid pointers and NUL-terminated UTF-8 string.
    let rc_cmp =
        unsafe { numenomics_ppl_loo_compare(c_obj.as_ptr(), &raw mut out_cmp, &raw mut out_err) };
    assert_eq!(rc_cmp, NUMENOMICS_OK);
    assert!(out_err.is_null());
    let cmp = take_json_string(out_cmp);
    let rows = cmp["comparison"].as_array().unwrap();
    assert_eq!(rows.len(), 2);
    assert!((rows[0]["elpd_diff"].as_f64().unwrap()).abs() < 1e-12);
    assert!(rows[1]["elpd_diff"].as_f64().unwrap() <= 0.0);
    let weights = cmp["stacking_weights"].as_object().unwrap();
    assert_eq!(weights.len(), 2);
    let weight_sum: f64 = weights.values().map(|v| v.as_f64().unwrap()).sum();
    assert!((weight_sum - 1.0).abs() < 1e-6, "weight_sum={weight_sum}");

    // Compare via JSON array form `[{"name": ..., "loo": ...}]`
    let arr_payload = serde_json::json!([
        { "name": "wide", "loo": loo1 },
        { "name": "tight", "loo": loo2 },
    ])
    .to_string();
    let c_arr = CString::new(arr_payload).unwrap();
    let mut out_cmp2: *mut c_char = ptr::null_mut();
    // SAFETY: Valid pointers and NUL-terminated UTF-8 string.
    let rc_cmp2 =
        unsafe { numenomics_ppl_loo_compare(c_arr.as_ptr(), &raw mut out_cmp2, &raw mut out_err) };
    assert_eq!(rc_cmp2, NUMENOMICS_OK);
    assert!(out_err.is_null());
    let cmp2 = take_json_string(out_cmp2);
    assert_eq!(cmp2["comparison"][0]["name"], cmp["comparison"][0]["name"]);
}

#[test]
fn ppl_priorsense_valid_and_invalid_alpha() {
    let data = r#"{"dims":{"N":6},"y":[2.1,1.9,2.4,1.8,2.0,2.2]}"#;
    let fit = sample_fit_json(NORMAL_MEAN_NUM, data, 2, 80, 80, 201);
    let c_fit = CString::new(fit).unwrap();
    let c_data = CString::new(data).unwrap();

    let mut out_json: *mut c_char = ptr::null_mut();
    let mut out_err: *mut NumenomicsError = ptr::null_mut();
    // SAFETY: Valid pointers and alpha > 1.0.
    let rc = unsafe {
        numenomics_ppl_priorsense(
            c_fit.as_ptr(),
            c_data.as_ptr(),
            1.05,
            &raw mut out_json,
            &raw mut out_err,
        )
    };
    assert_eq!(rc, NUMENOMICS_OK);
    assert!(out_err.is_null());
    let ps = take_json_string(out_json);
    assert_eq!(ps["model_name"], "normal_mean");
    assert!((ps["alpha"].as_f64().unwrap() - 1.05).abs() < 1e-12);
    let params = ps["params"].as_array().unwrap();
    assert_eq!(params.len(), 2);
    for p in params {
        assert!(p["prior_sensitivity"].as_f64().unwrap().is_finite());
        assert!(p["lik_sensitivity"].as_f64().unwrap().is_finite());
        assert!(p["diagnosis"].as_str().is_some());
    }

    // Invalid alpha values: 1.0, 0.5, NaN, Infinity
    for bad_alpha in [1.0, 0.5, f64::NAN, f64::INFINITY] {
        out_json = ptr::null_mut();
        out_err = ptr::null_mut();
        // SAFETY: Valid pointers, invalid alpha.
        let rc_bad = unsafe {
            numenomics_ppl_priorsense(
                c_fit.as_ptr(),
                c_data.as_ptr(),
                bad_alpha,
                &raw mut out_json,
                &raw mut out_err,
            )
        };
        assert_eq!(rc_bad, NUMENOMICS_ERR_INVALID_ARG);
        assert!(out_json.is_null());
        let (code, msg) = take_error(out_err);
        assert_eq!(code, NUMENOMICS_ERR_INVALID_ARG);
        assert!(msg.contains("alpha"));
    }
}

#[test]
fn ppl_predict_kinds_and_invalid_kind() {
    let log_data = r#"{"dims":{"N":6},"x":[-2.0,-1.0,-0.2,0.4,1.2,2.1],"y":[0,0,0,1,1,1]}"#;
    let log_fit = sample_fit_json(LOGISTIC_REG_NUM, log_data, 2, 80, 60, 301);
    let c_log_fit = CString::new(log_fit).unwrap();
    let c_newdata = CString::new(r#"{"dims":{"N":3},"x":[-1.5,0.0,1.5]}"#).unwrap();

    for (kind_opt, expected_kind) in [
        (Some("linpred"), "linpred"),
        (Some("epred"), "epred"),
        (Some("predict"), "predict"),
        (None, "predict"),
    ] {
        let c_kind = kind_opt.map(|k| CString::new(k).unwrap());
        let mut out_json: *mut c_char = ptr::null_mut();
        let mut out_err: *mut NumenomicsError = ptr::null_mut();
        // SAFETY: Valid pointers and NUL-terminated UTF-8 strings.
        let rc = unsafe {
            numenomics_ppl_predict(
                c_log_fit.as_ptr(),
                c_newdata.as_ptr(),
                1,
                42,
                c_kind.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
                &raw mut out_json,
                &raw mut out_err,
            )
        };
        assert_eq!(rc, NUMENOMICS_OK);
        assert!(out_err.is_null());
        let pred = take_json_string(out_json);
        assert_eq!(pred["kind"], expected_kind);
        assert_eq!(pred["n_draws"], 120);
        assert_eq!(pred["n_obs"], 3);
        assert_eq!(pred["summaries"].as_array().unwrap().len(), 3);
        let draws = pred["draws"].as_array().unwrap();
        assert_eq!(draws.len(), 120);
        for row in draws {
            for val in row.as_array().unwrap() {
                let v = val.as_f64().unwrap();
                assert!(v.is_finite());
                if expected_kind == "epred" {
                    assert!(v > 0.0 && v < 1.0, "epred out of (0,1): {v}");
                } else if expected_kind == "predict" {
                    assert!(
                        v.abs() < 1e-12 || (v - 1.0).abs() < 1e-12,
                        "bernoulli predict not 0/1: {v}"
                    );
                }
            }
        }
    }

    let c_bad_kind = CString::new("bogus").unwrap();
    let mut out_json: *mut c_char = ptr::null_mut();
    let mut out_err: *mut NumenomicsError = ptr::null_mut();
    // SAFETY: Valid pointers, invalid kind string.
    let rc_bad = unsafe {
        numenomics_ppl_predict(
            c_log_fit.as_ptr(),
            c_newdata.as_ptr(),
            1,
            42,
            c_bad_kind.as_ptr(),
            &raw mut out_json,
            &raw mut out_err,
        )
    };
    assert_eq!(rc_bad, NUMENOMICS_ERR_INVALID_ARG);
    assert!(out_json.is_null());
    let (code, _) = take_error(out_err);
    assert_eq!(code, NUMENOMICS_ERR_INVALID_ARG);
}

#[test]
fn ppl_predict_allow_new_levels_behavior() {
    let grp_data = r#"{"dims":{"G":2,"N":4},"group":[0,0,1,1],"y":[1.0,1.2,-1.0,-0.8]}"#;
    let grp_fit = sample_fit_json(GROUPED_HIER_NUM, grp_data, 2, 60, 50, 302);
    let c_grp_fit = CString::new(grp_fit).unwrap();
    let c_unseen = CString::new(r#"{"dims":{"G":3,"N":2},"group":[0,2]}"#).unwrap();

    let mut out_json: *mut c_char = ptr::null_mut();
    let mut out_err: *mut NumenomicsError = ptr::null_mut();
    // SAFETY: Valid pointers; allow_new_levels=1 permits unseen group index 2.
    let rc_allow = unsafe {
        numenomics_ppl_predict(
            c_grp_fit.as_ptr(),
            c_unseen.as_ptr(),
            1,
            77,
            ptr::null(),
            &raw mut out_json,
            &raw mut out_err,
        )
    };
    assert_eq!(rc_allow, NUMENOMICS_OK);
    assert!(out_err.is_null());
    let pred_allow = take_json_string(out_json);
    assert_eq!(pred_allow["n_seen_groups"], 1);
    assert_eq!(pred_allow["n_unseen_groups_drawn"], 1);

    out_json = ptr::null_mut();
    out_err = ptr::null_mut();
    // SAFETY: Valid pointers; allow_new_levels=0 must reject unseen group index 2.
    let rc_deny = unsafe {
        numenomics_ppl_predict(
            c_grp_fit.as_ptr(),
            c_unseen.as_ptr(),
            0,
            77,
            ptr::null(),
            &raw mut out_json,
            &raw mut out_err,
        )
    };
    assert_eq!(rc_deny, NUMENOMICS_ERR_ORACLE_EVAL);
    assert!(out_json.is_null());
    let (code, _msg) = take_error(out_err);
    assert_eq!(code, NUMENOMICS_ERR_ORACLE_EVAL);
}

#[test]
fn ppl_sbc_prior_and_primed_modes() {
    let c_src = CString::new(NORMAL_MEAN_NUM).unwrap();
    let c_data = CString::new(r#"{"dims":{"N":4},"y":[0.5,-0.2,0.8,0.1]}"#).unwrap();

    // 1. Prior SBC with default NULL mode
    let mut out_json: *mut c_char = ptr::null_mut();
    let mut out_err: *mut NumenomicsError = ptr::null_mut();
    // SAFETY: Valid pointers and arguments.
    let rc_prior = unsafe {
        numenomics_ppl_sbc(
            c_src.as_ptr(),
            c_data.as_ptr(),
            ptr::null(),
            4,
            1,
            30,
            20,
            42,
            ptr::null(),
            ptr::null(),
            &raw mut out_json,
            &raw mut out_err,
        )
    };
    assert_eq!(rc_prior, NUMENOMICS_OK);
    assert!(out_err.is_null());
    let rep_prior = take_json_string(out_json);
    assert_eq!(rep_prior["mode"], "prior");
    assert_eq!(rep_prior["model_name"], "normal_mean");
    assert_eq!(rep_prior["n_sims"], 4);
    assert_eq!(rep_prior["n_failed_sims"], 0);
    assert!((rep_prior["primed_acceptance_rate"].as_f64().unwrap() - 1.0).abs() < 1e-12);
    let quants = rep_prior["quantities"].as_array().unwrap();
    assert!(quants.iter().any(|q| q["name"] == "joint_log_lik"));

    // 2. Primed-Prior SBC with parameter bounds
    let c_primed = CString::new(r#"{"mu":[-2.0,2.0]}"#).unwrap();
    let c_prior_mode = CString::new("prior").unwrap();
    out_json = ptr::null_mut();
    out_err = ptr::null_mut();
    // SAFETY: Valid pointers and primed bounds.
    let rc_primed = unsafe {
        numenomics_ppl_sbc(
            c_src.as_ptr(),
            c_data.as_ptr(),
            ptr::null(),
            4,
            1,
            30,
            20,
            43,
            c_primed.as_ptr(),
            c_prior_mode.as_ptr(),
            &raw mut out_json,
            &raw mut out_err,
        )
    };
    assert_eq!(rc_primed, NUMENOMICS_OK);
    assert!(out_err.is_null());
    let rep_primed = take_json_string(out_json);
    assert_eq!(rep_primed["mode"], "prior");
    assert_eq!(rep_primed["n_failed_sims"], 0);
    let rate = rep_primed["primed_acceptance_rate"].as_f64().unwrap();
    assert!(rate > 0.0 && rate <= 1.0, "unexpected primed rate: {rate}");
}

#[test]
fn ppl_sbc_posterior_mode_and_primed_rejection() {
    let c_src = CString::new(NORMAL_MEAN_NUM).unwrap();
    let c_data = CString::new(r#"{"dims":{"N":4},"y":[0.5,-0.2,0.8,0.1]}"#).unwrap();
    let c_post_mode = CString::new("posterior").unwrap();
    let c_primed = CString::new(r#"{"mu":[-2.0,2.0]}"#).unwrap();

    let mut out_json: *mut c_char = ptr::null_mut();
    let mut out_err: *mut NumenomicsError = ptr::null_mut();
    // SAFETY: Valid pointers and posterior mode.
    let rc_post = unsafe {
        numenomics_ppl_sbc(
            c_src.as_ptr(),
            c_data.as_ptr(),
            ptr::null(),
            3,
            1,
            30,
            20,
            44,
            ptr::null(),
            c_post_mode.as_ptr(),
            &raw mut out_json,
            &raw mut out_err,
        )
    };
    assert_eq!(rc_post, NUMENOMICS_OK);
    assert!(out_err.is_null());
    let rep_post = take_json_string(out_json);
    assert_eq!(rep_post["mode"], "posterior");
    assert_eq!(rep_post["n_sims"], 3);
    assert_eq!(rep_post["n_failed_sims"], 0);
    assert_ne!(rep_post["quantities"].as_array().unwrap().len(), 0);

    // Reject primed_bounds in posterior mode
    out_json = ptr::null_mut();
    out_err = ptr::null_mut();
    // SAFETY: Valid pointers; primed_bounds rejected in posterior mode.
    let rc_bad_combo = unsafe {
        numenomics_ppl_sbc(
            c_src.as_ptr(),
            c_data.as_ptr(),
            ptr::null(),
            2,
            1,
            20,
            10,
            45,
            c_primed.as_ptr(),
            c_post_mode.as_ptr(),
            &raw mut out_json,
            &raw mut out_err,
        )
    };
    assert_eq!(rc_bad_combo, NUMENOMICS_ERR_INVALID_ARG);
    assert!(out_json.is_null());
    let (code, msg) = take_error(out_err);
    assert_eq!(code, NUMENOMICS_ERR_INVALID_ARG);
    assert!(msg.contains("primed_bounds"));
}

#[test]
fn ppl_loo_null_and_utf8_guards() {
    let invalid_utf8: [u8; 3] = [0xFF, 0xFE, 0x00];
    let bad_cstr = invalid_utf8.as_ptr().cast::<c_char>();
    let valid_json = CString::new("{}").unwrap();

    let mut out_json: *mut c_char = ptr::null_mut();
    let mut out_err: *mut NumenomicsError = ptr::null_mut();
    // SAFETY: Intentionally passing NULL fit_json to test defensive guard.
    let rc = unsafe {
        numenomics_ppl_loo(
            ptr::null(),
            ptr::null(),
            &raw mut out_json,
            &raw mut out_err,
        )
    };
    assert_eq!(rc, NUMENOMICS_ERR_NULL_POINTER);
    assert!(out_json.is_null());
    assert_eq!(take_error(out_err).0, NUMENOMICS_ERR_NULL_POINTER);

    out_err = ptr::null_mut();
    // SAFETY: Intentionally passing NULL out_json to test defensive guard.
    let rc = unsafe {
        numenomics_ppl_loo(
            valid_json.as_ptr(),
            ptr::null(),
            ptr::null_mut(),
            &raw mut out_err,
        )
    };
    assert_eq!(rc, NUMENOMICS_ERR_NULL_POINTER);
    assert_eq!(take_error(out_err).0, NUMENOMICS_ERR_NULL_POINTER);

    out_json = ptr::null_mut();
    out_err = ptr::null_mut();
    // SAFETY: `bad_cstr` is NUL-terminated non-UTF-8 bytes; tests UTF-8 guard.
    let rc =
        unsafe { numenomics_ppl_loo(bad_cstr, ptr::null(), &raw mut out_json, &raw mut out_err) };
    assert_eq!(rc, NUMENOMICS_ERR_INVALID_ARG);
    assert!(out_json.is_null());
    assert!(take_error(out_err).1.contains("UTF-8"));

    out_json = ptr::null_mut();
    out_err = ptr::null_mut();
    // SAFETY: `bad_cstr` is NUL-terminated non-UTF-8 bytes in data_json.
    let rc = unsafe {
        numenomics_ppl_loo(
            valid_json.as_ptr(),
            bad_cstr,
            &raw mut out_json,
            &raw mut out_err,
        )
    };
    assert_eq!(rc, NUMENOMICS_ERR_INVALID_ARG);
    assert!(out_json.is_null());
    assert!(take_error(out_err).1.contains("UTF-8"));
}

#[test]
fn ppl_loo_compare_and_priorsense_null_and_utf8_guards() {
    let invalid_utf8: [u8; 3] = [0xFF, 0xFE, 0x00];
    let bad_cstr = invalid_utf8.as_ptr().cast::<c_char>();
    let valid_json = CString::new("{}").unwrap();

    let mut out_json: *mut c_char = ptr::null_mut();
    let mut out_err: *mut NumenomicsError = ptr::null_mut();
    // SAFETY: Intentionally passing NULL named_loos_json.
    let rc =
        unsafe { numenomics_ppl_loo_compare(ptr::null(), &raw mut out_json, &raw mut out_err) };
    assert_eq!(rc, NUMENOMICS_ERR_NULL_POINTER);
    assert_eq!(take_error(out_err).0, NUMENOMICS_ERR_NULL_POINTER);

    out_err = ptr::null_mut();
    // SAFETY: Intentionally passing NULL out_json.
    let rc = unsafe {
        numenomics_ppl_loo_compare(valid_json.as_ptr(), ptr::null_mut(), &raw mut out_err)
    };
    assert_eq!(rc, NUMENOMICS_ERR_NULL_POINTER);
    assert_eq!(take_error(out_err).0, NUMENOMICS_ERR_NULL_POINTER);

    out_json = ptr::null_mut();
    out_err = ptr::null_mut();
    // SAFETY: `bad_cstr` is NUL-terminated non-UTF-8 bytes.
    let rc = unsafe { numenomics_ppl_loo_compare(bad_cstr, &raw mut out_json, &raw mut out_err) };
    assert_eq!(rc, NUMENOMICS_ERR_INVALID_ARG);
    assert!(take_error(out_err).1.contains("UTF-8"));

    out_json = ptr::null_mut();
    out_err = ptr::null_mut();
    // SAFETY: Empty JSON object rejected by `parse_named_loos_str`.
    let rc = unsafe {
        numenomics_ppl_loo_compare(valid_json.as_ptr(), &raw mut out_json, &raw mut out_err)
    };
    assert_eq!(rc, NUMENOMICS_ERR_INVALID_ARG);
    assert!(out_json.is_null());
    assert_eq!(take_error(out_err).0, NUMENOMICS_ERR_INVALID_ARG);

    out_json = ptr::null_mut();
    out_err = ptr::null_mut();
    // SAFETY: Intentionally passing NULL fit_json to priorsense.
    let rc = unsafe {
        numenomics_ppl_priorsense(
            ptr::null(),
            ptr::null(),
            1.05,
            &raw mut out_json,
            &raw mut out_err,
        )
    };
    assert_eq!(rc, NUMENOMICS_ERR_NULL_POINTER);
    assert_eq!(take_error(out_err).0, NUMENOMICS_ERR_NULL_POINTER);

    out_err = ptr::null_mut();
    // SAFETY: Intentionally passing NULL out_json to priorsense.
    let rc = unsafe {
        numenomics_ppl_priorsense(
            valid_json.as_ptr(),
            ptr::null(),
            1.05,
            ptr::null_mut(),
            &raw mut out_err,
        )
    };
    assert_eq!(rc, NUMENOMICS_ERR_NULL_POINTER);
    assert_eq!(take_error(out_err).0, NUMENOMICS_ERR_NULL_POINTER);

    out_json = ptr::null_mut();
    out_err = ptr::null_mut();
    // SAFETY: `bad_cstr` is NUL-terminated non-UTF-8 bytes in fit_json.
    let rc = unsafe {
        numenomics_ppl_priorsense(
            bad_cstr,
            ptr::null(),
            1.05,
            &raw mut out_json,
            &raw mut out_err,
        )
    };
    assert_eq!(rc, NUMENOMICS_ERR_INVALID_ARG);
    assert!(take_error(out_err).1.contains("UTF-8"));
}

#[test]
fn ppl_predict_null_and_utf8_guards() {
    let invalid_utf8: [u8; 3] = [0xFF, 0xFE, 0x00];
    let bad_cstr = invalid_utf8.as_ptr().cast::<c_char>();
    let valid_json = CString::new("{}").unwrap();

    let mut out_json: *mut c_char = ptr::null_mut();
    let mut out_err: *mut NumenomicsError = ptr::null_mut();
    // SAFETY: Intentionally passing NULL fit_json to predict.
    let rc = unsafe {
        numenomics_ppl_predict(
            ptr::null(),
            ptr::null(),
            1,
            42,
            ptr::null(),
            &raw mut out_json,
            &raw mut out_err,
        )
    };
    assert_eq!(rc, NUMENOMICS_ERR_NULL_POINTER);
    assert_eq!(take_error(out_err).0, NUMENOMICS_ERR_NULL_POINTER);

    out_err = ptr::null_mut();
    // SAFETY: Intentionally passing NULL out_json to predict.
    let rc = unsafe {
        numenomics_ppl_predict(
            valid_json.as_ptr(),
            ptr::null(),
            1,
            42,
            ptr::null(),
            ptr::null_mut(),
            &raw mut out_err,
        )
    };
    assert_eq!(rc, NUMENOMICS_ERR_NULL_POINTER);
    assert_eq!(take_error(out_err).0, NUMENOMICS_ERR_NULL_POINTER);

    out_json = ptr::null_mut();
    out_err = ptr::null_mut();
    // SAFETY: `bad_cstr` is NUL-terminated non-UTF-8 bytes in newdata_json.
    let rc = unsafe {
        numenomics_ppl_predict(
            valid_json.as_ptr(),
            bad_cstr,
            1,
            42,
            ptr::null(),
            &raw mut out_json,
            &raw mut out_err,
        )
    };
    assert_eq!(rc, NUMENOMICS_ERR_INVALID_ARG);
    assert!(take_error(out_err).1.contains("UTF-8"));

    out_json = ptr::null_mut();
    out_err = ptr::null_mut();
    // SAFETY: `bad_cstr` is NUL-terminated non-UTF-8 bytes in kind.
    let rc = unsafe {
        numenomics_ppl_predict(
            valid_json.as_ptr(),
            ptr::null(),
            1,
            42,
            bad_cstr,
            &raw mut out_json,
            &raw mut out_err,
        )
    };
    assert_eq!(rc, NUMENOMICS_ERR_INVALID_ARG);
    assert!(take_error(out_err).1.contains("UTF-8"));
}

#[test]
fn ppl_sbc_null_and_count_guards() {
    let valid_src = CString::new(NORMAL_MEAN_NUM).unwrap();

    let mut out_json: *mut c_char = ptr::null_mut();
    let mut out_err: *mut NumenomicsError = ptr::null_mut();
    // SAFETY: Intentionally passing NULL source to sbc.
    let rc = unsafe {
        numenomics_ppl_sbc(
            ptr::null(),
            ptr::null(),
            ptr::null(),
            2,
            1,
            10,
            10,
            42,
            ptr::null(),
            ptr::null(),
            &raw mut out_json,
            &raw mut out_err,
        )
    };
    assert_eq!(rc, NUMENOMICS_ERR_NULL_POINTER);
    assert_eq!(take_error(out_err).0, NUMENOMICS_ERR_NULL_POINTER);

    out_err = ptr::null_mut();
    // SAFETY: Intentionally passing NULL out_json to sbc.
    let rc = unsafe {
        numenomics_ppl_sbc(
            valid_src.as_ptr(),
            ptr::null(),
            ptr::null(),
            2,
            1,
            10,
            10,
            42,
            ptr::null(),
            ptr::null(),
            ptr::null_mut(),
            &raw mut out_err,
        )
    };
    assert_eq!(rc, NUMENOMICS_ERR_NULL_POINTER);
    assert_eq!(take_error(out_err).0, NUMENOMICS_ERR_NULL_POINTER);

    for (sims, chains, draws, needle) in [
        (0usize, 1usize, 10usize, "sims"),
        (2, 0, 10, "chains"),
        (2, 1, 0, "draws"),
    ] {
        out_json = ptr::null_mut();
        out_err = ptr::null_mut();
        // SAFETY: Valid pointers; intentionally testing zero count argument rejection.
        let rc = unsafe {
            numenomics_ppl_sbc(
                valid_src.as_ptr(),
                ptr::null(),
                ptr::null(),
                sims,
                chains,
                10,
                draws,
                42,
                ptr::null(),
                ptr::null(),
                &raw mut out_json,
                &raw mut out_err,
            )
        };
        assert_eq!(rc, NUMENOMICS_ERR_INVALID_ARG);
        assert!(out_json.is_null());
        let (code, msg) = take_error(out_err);
        assert_eq!(code, NUMENOMICS_ERR_INVALID_ARG);
        assert!(msg.contains(needle));
    }
}

#[test]
fn ppl_sbc_mode_bounds_and_utf8_guards() {
    let invalid_utf8: [u8; 3] = [0xFF, 0xFE, 0x00];
    let bad_cstr = invalid_utf8.as_ptr().cast::<c_char>();
    let valid_src = CString::new(NORMAL_MEAN_NUM).unwrap();
    let valid_json = CString::new("{}").unwrap();

    let bad_mode = CString::new("invalid_mode").unwrap();
    let mut out_json: *mut c_char = ptr::null_mut();
    let mut out_err: *mut NumenomicsError = ptr::null_mut();
    // SAFETY: Valid pointers, invalid SBC mode string.
    let rc = unsafe {
        numenomics_ppl_sbc(
            valid_src.as_ptr(),
            ptr::null(),
            ptr::null(),
            2,
            1,
            10,
            10,
            42,
            ptr::null(),
            bad_mode.as_ptr(),
            &raw mut out_json,
            &raw mut out_err,
        )
    };
    assert_eq!(rc, NUMENOMICS_ERR_INVALID_ARG);
    assert!(take_error(out_err).1.contains("mode"));

    let bad_primed = CString::new(r#"{"mu":[2.0,2.0]}"#).unwrap();
    out_json = ptr::null_mut();
    out_err = ptr::null_mut();
    // SAFETY: Valid pointers, degenerate primed_bounds (lo == hi).
    let rc = unsafe {
        numenomics_ppl_sbc(
            valid_src.as_ptr(),
            valid_json.as_ptr(),
            ptr::null(),
            2,
            1,
            10,
            10,
            42,
            bad_primed.as_ptr(),
            ptr::null(),
            &raw mut out_json,
            &raw mut out_err,
        )
    };
    assert_eq!(rc, NUMENOMICS_ERR_INVALID_ARG);
    assert!(take_error(out_err).1.contains("lo < hi"));

    out_json = ptr::null_mut();
    out_err = ptr::null_mut();
    // SAFETY: `bad_cstr` is NUL-terminated non-UTF-8 bytes in source.
    let rc = unsafe {
        numenomics_ppl_sbc(
            bad_cstr,
            ptr::null(),
            ptr::null(),
            2,
            1,
            10,
            10,
            42,
            ptr::null(),
            ptr::null(),
            &raw mut out_json,
            &raw mut out_err,
        )
    };
    assert_eq!(rc, NUMENOMICS_ERR_INVALID_ARG);
    assert!(take_error(out_err).1.contains("UTF-8"));
}

#[test]
#[allow(clippy::too_many_lines)]
fn ppl_sample_defaults_to_cascade_and_fast_modes_work_over_ffi() {
    let normal_known = CString::new(
        r"
model normal_known[N](y: real[N]) {
    mu: real ~ normal(0, 2)
    plate i in N {
        observe y[i] ~ normal(mu, 1)
    }
    emit mu_sq = mu * mu
}
",
    )
    .unwrap();
    let normal_data = CString::new(r#"{"dims":{"N":4},"y":[2.0,3.0,2.5,3.5]}"#).unwrap();

    // 1. Default `numenomics_ppl_sample` runs Cascade.
    let mut out_json: *mut c_char = ptr::null_mut();
    let mut out_err: *mut NumenomicsError = ptr::null_mut();
    // SAFETY: Valid pointers and NUL-terminated strings.
    let rc = unsafe {
        numenomics_ppl_sample(
            normal_known.as_ptr(),
            normal_data.as_ptr(),
            ptr::null(),
            2,
            40,
            60,
            42,
            &raw mut out_json,
            &raw mut out_err,
        )
    };
    assert_eq!(rc, NUMENOMICS_OK);
    let fit = take_json_string(out_json);
    assert_eq!(fit["engine"], "cascade");
    assert_eq!(fit["draws"].as_array().unwrap().len(), 120);
    assert!(
        fit["param_names"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "mu_sq")
    );

    // 2. Explicit `mode = "nuts"` via `numenomics_ppl_sample_with_mode`.
    let mode_nuts = CString::new("nuts").unwrap();
    out_json = ptr::null_mut();
    out_err = ptr::null_mut();
    // SAFETY: Valid pointers and NUL-terminated strings.
    let rc = unsafe {
        numenomics_ppl_sample_with_mode(
            normal_known.as_ptr(),
            normal_data.as_ptr(),
            ptr::null(),
            mode_nuts.as_ptr(),
            2,
            40,
            40,
            42,
            &raw mut out_json,
            &raw mut out_err,
        )
    };
    assert_eq!(rc, NUMENOMICS_OK);
    let nuts_fit = take_json_string(out_json);
    assert_eq!(nuts_fit["engine"], "nuts");
    assert_eq!(nuts_fit["route"], "Nuts");

    // Invalid mode is rejected cleanly.
    let mode_bad = CString::new("bogus").unwrap();
    out_json = ptr::null_mut();
    out_err = ptr::null_mut();
    // SAFETY: Valid pointers; testing invalid mode string rejection.
    let rc = unsafe {
        numenomics_ppl_sample_with_mode(
            normal_known.as_ptr(),
            normal_data.as_ptr(),
            ptr::null(),
            mode_bad.as_ptr(),
            2,
            20,
            20,
            42,
            &raw mut out_json,
            &raw mut out_err,
        )
    };
    assert_eq!(rc, NUMENOMICS_ERR_INVALID_ARG);
    let (code, msg) = take_error(out_err);
    assert_eq!(code, NUMENOMICS_ERR_INVALID_ARG);
    assert!(msg.contains("mode"));

    // 3. `numenomics_ppl_optimize` finds exact analytical MAP mode (`mu* = 11 / 4.25`).
    out_json = ptr::null_mut();
    out_err = ptr::null_mut();
    // SAFETY: Valid pointers and NUL-terminated strings.
    let rc = unsafe {
        numenomics_ppl_optimize(
            normal_known.as_ptr(),
            normal_data.as_ptr(),
            ptr::null(),
            1,
            500,
            1e-8,
            42,
            &raw mut out_json,
            &raw mut out_err,
        )
    };
    assert_eq!(rc, NUMENOMICS_OK);
    let opt = take_json_string(out_json);
    assert_eq!(opt["engine"], "optimize");
    assert_eq!(opt["converged"], true);
    assert!(opt["grad_norm"].as_f64().unwrap() < 1e-6);
    assert!((opt["params"]["mu"][0].as_f64().unwrap() - 11.0 / 4.25).abs() < 1e-7);

    // 4. `numenomics_ppl_laplace` on Pass 4 collapsed Eight Schools model.
    let hier_src = CString::new(EIGHT_SCHOOLS_NUM).unwrap();
    let hier_data =
        CString::new(r#"{"dims":{"J":4},"y":[2.0,-1.0,4.0,1.0],"sigma":[1.0,1.0,1.0,1.0]}"#)
            .unwrap();
    out_json = ptr::null_mut();
    out_err = ptr::null_mut();
    // SAFETY: Valid pointers and NUL-terminated strings.
    let rc = unsafe {
        numenomics_ppl_laplace(
            hier_src.as_ptr(),
            hier_data.as_ptr(),
            ptr::null(),
            200,
            500,
            1e-8,
            42,
            &raw mut out_json,
            &raw mut out_err,
        )
    };
    assert_eq!(rc, NUMENOMICS_OK);
    let lap = take_json_string(out_json);
    assert_eq!(lap["engine"], "laplace");
    assert_eq!(lap["draws"].as_array().unwrap().len(), 200);
    assert!(lap["laplace_log_z"].as_f64().unwrap().is_finite());
    assert!(lap["log_det_cov"].as_f64().unwrap().is_finite());
    assert!(lap["hessian_method"].as_str().is_some());
    assert_eq!(lap["hessian_regularized"], false);
    assert!(
        lap["param_names"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "theta[0]")
    );

    // 5. `numenomics_ppl_pathfinder` on Pass 4 collapsed Eight Schools model.
    out_json = ptr::null_mut();
    out_err = ptr::null_mut();
    // SAFETY: Valid pointers and NUL-terminated strings.
    let rc = unsafe {
        numenomics_ppl_pathfinder(
            hier_src.as_ptr(),
            hier_data.as_ptr(),
            ptr::null(),
            4,
            200,
            0,
            0,
            42,
            &raw mut out_json,
            &raw mut out_err,
        )
    };
    assert_eq!(rc, NUMENOMICS_OK);
    let pf = take_json_string(out_json);
    assert_eq!(pf["engine"], "pathfinder");
    assert_eq!(pf["draws"].as_array().unwrap().len(), 200);
    assert!(pf["pareto_k"].as_f64().unwrap().is_finite());
    assert!(
        pf["param_names"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "theta[0]")
    );
}

#[test]
fn ppl_c_header_and_rust_exports_are_in_100_percent_symbol_parity() {
    use std::collections::BTreeSet;
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let rs_text = std::fs::read_to_string(manifest_dir.join("src/ppl.rs")).expect("read ppl.rs");
    let h_text = std::fs::read_to_string(manifest_dir.join("include/numenomics_ppl.h"))
        .expect("read numenomics_ppl.h");

    let mut rs_syms = BTreeSet::new();
    for line in rs_text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("pub unsafe extern \"C\" fn ")
            && let Some(name) = rest.split('(').next()
        {
            rs_syms.insert(name.trim().to_owned());
        }
    }

    let mut h_syms = BTreeSet::new();
    for line in h_text.lines() {
        let trimmed = line.trim();
        for prefix in ["int ", "void "] {
            if let Some(rest) = trimmed.strip_prefix(prefix)
                && rest.starts_with("numenomics_ppl_")
                && let Some(name) = rest.split('(').next()
            {
                h_syms.insert(name.trim().to_owned());
            }
        }
    }

    assert!(
        rs_syms.len() >= 15,
        "expected >= 15 numenomics_ppl_* exports, found {}",
        rs_syms.len()
    );
    assert_eq!(
        rs_syms, h_syms,
        "numenomics_ppl.h declarations must match Rust extern \"C\" exports 100%"
    );
}

#[test]
fn ppl_bind_tabular_and_predict_c_abi() {
    let c_src = CString::new(GROUPED_HIER_NUM).unwrap();
    let payload = serde_json::json!({
        "__numenomics_tabular__": true,
        "format": "dataframe",
        "n_rows": 4,
        "columns": [
            {"name": "group", "kind": "str", "values": ["West", "East", "West", "East"]},
            {"name": "y", "kind": "float", "values": [1.0, 1.2, -1.0, -0.8]}
        ]
    })
    .to_string();
    let c_payload = CString::new(payload).unwrap();

    let mut out_json: *mut c_char = ptr::null_mut();
    let mut out_err: *mut NumenomicsError = ptr::null_mut();
    // SAFETY: Valid C strings and non-null out_json.
    let rc = unsafe {
        numenomics_ffi::ppl::numenomics_ppl_bind_tabular(
            c_src.as_ptr(),
            c_payload.as_ptr(),
            ptr::null(),
            ptr::null(),
            &raw mut out_json,
            &raw mut out_err,
        )
    };
    assert_eq!(rc, NUMENOMICS_OK);
    assert!(out_err.is_null());
    let bound_res = take_json_string(out_json);
    assert_eq!(bound_res["dims"]["G"], 2);
    assert_eq!(bound_res["dims"]["N"], 4);
    assert_eq!(
        bound_res["group_encodings"]["group"],
        serde_json::json!(["East", "West"])
    );

    let data_json_str = bound_res["data_json"].as_str().unwrap();
    let fit_json = sample_fit_json(GROUPED_HIER_NUM, data_json_str, 2, 30, 30, 303);
    let c_fit = CString::new(fit_json).unwrap();
    let pred_payload = serde_json::json!({
        "__numenomics_tabular__": true,
        "format": "dataframe",
        "n_rows": 2,
        "columns": [
            {"name": "group", "kind": "str", "values": ["West", "North"]}
        ]
    })
    .to_string();
    let c_pred_payload = CString::new(pred_payload).unwrap();
    let c_known = CString::new(r#"{"G":["East","West"]}"#).unwrap();

    out_json = ptr::null_mut();
    out_err = ptr::null_mut();
    // SAFETY: Valid C strings and non-null out_json.
    let rc_pred = unsafe {
        numenomics_ffi::ppl::numenomics_ppl_bind_tabular_predict(
            c_fit.as_ptr(),
            c_pred_payload.as_ptr(),
            ptr::null(),
            c_known.as_ptr(),
            &raw mut out_json,
            &raw mut out_err,
        )
    };
    assert_eq!(rc_pred, NUMENOMICS_OK);
    assert!(out_err.is_null());
    let pred_res = take_json_string(out_json);
    let nd_v: Value = serde_json::from_str(pred_res["newdata_json"].as_str().unwrap()).unwrap();
    assert_eq!(nd_v["group"], serde_json::json!([1, 2]));
    assert_eq!(nd_v["dims"]["G"], 3);
}

#[test]
#[allow(clippy::too_many_lines)]
fn ppl_ffi_data_informed_thin_qr_and_partial_center_parity() {
    // 1. Collinear regression fires Pass 5 Thin-QR via `explain`, `audit`, and `sample`.
    let reg_src = CString::new(
        r"
model linreg_qr[N, P](X: real[N, P], y: real[N]) {
    alpha ~ normal(0, 5)
    beta: real[P] ~ normal(0, 2)
    sigma: positive ~ exponential(1)
    plate i in N { observe y[i] ~ normal(alpha + dot(X[i], beta), sigma) }
}
",
    )
    .unwrap();
    let n = 20u32;
    let p = 3u32;
    let mut x = Vec::with_capacity((n * p) as usize);
    let mut y = Vec::with_capacity(n as usize);
    for i in 0..n {
        let base = (f64::from(i) - 10.0) / 20.0;
        let x0 = base;
        let x1 = base + 0.01 * (f64::from((i * 7 + 1) % 5) - 2.0);
        let x2 = base + 0.01 * (f64::from((i * 11 + 3) % 5) - 2.0);
        x.extend_from_slice(&[x0, x1, x2]);
        y.push(0.5 + x0 - 0.3 * x1 + 0.05 * (f64::from(i % 3) - 1.0));
    }
    let reg_data =
        CString::new(serde_json::json!({ "dims": { "N": n, "P": p }, "X": x, "y": y }).to_string())
            .unwrap();

    let mut out_json: *mut c_char = ptr::null_mut();
    let mut out_err: *mut NumenomicsError = ptr::null_mut();
    // SAFETY: Valid C strings and non-null out_json.
    let rc_exp = unsafe {
        numenomics_ppl_explain(
            reg_src.as_ptr(),
            reg_data.as_ptr(),
            ptr::null(),
            6,
            &raw mut out_json,
            &raw mut out_err,
        )
    };
    assert_eq!(rc_exp, NUMENOMICS_OK);
    assert!(out_err.is_null());
    let exp = take_json_string(out_json);
    assert!(
        exp["decisions"]
            .as_array()
            .unwrap()
            .iter()
            .any(|d| d["rule"] == "pass5.thin_qr" && d["status"] == "fired"),
        "expected pass5.thin_qr via FFI explain: {exp}"
    );

    let fit_str = sample_fit_json(
        reg_src.to_str().unwrap(),
        reg_data.to_str().unwrap(),
        2,
        30,
        30,
        42,
    );
    let fit: Value = serde_json::from_str(&fit_str).unwrap();
    assert!(fit["certificates_verified"].as_u64().unwrap() >= 1);
    let names: Vec<&str> = fit["param_names"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert!(names.contains(&"beta[0]") && names.contains(&"beta[2]"));

    // 2. Hierarchical GLMM fires Pass 5 Partial Centering via FFI `explain` + `audit`.
    let glmm_src = CString::new(
        r"
model glmm_pc[G, N](g: index[G][N], y: int[N]) {
    mu ~ normal(0, 2)
    tau: positive ~ half_normal(1)
    plate j in G { u[j] ~ normal(mu, tau) }
    plate i in N { observe y[i] ~ bernoulli_logit(u[g[i]]) }
}
",
    )
    .unwrap();
    let glmm_data =
        CString::new(r#"{"dims":{"G":3,"N":6},"g":[0,0,1,1,2,2],"y":[1,0,1,1,0,0]}"#).unwrap();

    out_json = ptr::null_mut();
    out_err = ptr::null_mut();
    // SAFETY: Valid C strings and non-null out_json.
    let rc_glmm_explain = unsafe {
        numenomics_ppl_explain(
            glmm_src.as_ptr(),
            glmm_data.as_ptr(),
            ptr::null(),
            6,
            &raw mut out_json,
            &raw mut out_err,
        )
    };
    assert_eq!(rc_glmm_explain, NUMENOMICS_OK);
    let glmm_exp = take_json_string(out_json);
    assert!(
        glmm_exp["decisions"]
            .as_array()
            .unwrap()
            .iter()
            .any(|d| d["rule"] == "pass5.partial_center" && d["status"] == "fired"),
        "expected pass5.partial_center via FFI explain: {glmm_exp}"
    );

    out_json = ptr::null_mut();
    out_err = ptr::null_mut();
    // SAFETY: Valid C strings and non-null out_json.
    let rc_glmm_audit = unsafe {
        numenomics_ppl_audit(
            glmm_src.as_ptr(),
            glmm_data.as_ptr(),
            ptr::null(),
            &raw mut out_json,
            &raw mut out_err,
        )
    };
    assert_eq!(rc_glmm_audit, NUMENOMICS_OK);
    let glmm_audit = take_json_string(out_json);
    assert_eq!(glmm_audit["passed"], true);
    assert_eq!(
        glmm_audit["certificates"][0]["rule_id"],
        "pass5.partial_center"
    );
}

#[test]
fn ppl_ffi_sample_normalizes_simplex_explain_dim_header() {
    let src = CString::new(
        r"
model simplex_dir[K](y: real[K]) {
    theta: simplex[K] ~ dirichlet(ones(K))
    plate k in K { observe y[k] ~ normal(theta[k], 1.0) }
}
",
    )
    .unwrap();
    let data = CString::new(r#"{"dims":{"K":3},"y":[0.2,0.5,0.3]}"#).unwrap();

    let mut out_json: *mut c_char = ptr::null_mut();
    let mut out_err: *mut NumenomicsError = ptr::null_mut();
    // SAFETY: Valid C strings and non-null out_json.
    let rc_exp = unsafe {
        numenomics_ppl_explain(
            src.as_ptr(),
            data.as_ptr(),
            ptr::null(),
            6,
            &raw mut out_json,
            &raw mut out_err,
        )
    };
    assert_eq!(rc_exp, NUMENOMICS_OK);
    let exp = take_json_string(out_json);
    assert_eq!(exp["orig_dim"], 3);
    assert_eq!(exp["reduced_dim"], 2);
    assert!(
        exp["explain"].as_str().unwrap().contains("3 → 2"),
        "expected normalized header in explain JSON: {}",
        exp["explain"]
    );

    let fit_str = sample_fit_json(src.to_str().unwrap(), data.to_str().unwrap(), 2, 20, 20, 42);
    let fit: Value = serde_json::from_str(&fit_str).unwrap();
    assert_eq!(fit["orig_dim"], 3);
    assert_eq!(fit["reduced_dim"], 2);
    assert!(
        fit["explain_text"].as_str().unwrap().contains("3 → 2"),
        "expected normalized unconstrained dim header (3 → 2) in fit.explain_text, got: {}",
        fit["explain_text"]
    );
}

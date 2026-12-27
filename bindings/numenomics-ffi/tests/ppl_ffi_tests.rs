//! FFI contract tests for `bindings/numenomics-ffi/src/ppl.rs` (`numenomics_ppl.h`).

use std::ffi::{CStr, CString, c_char};
use std::ptr;

use numenomics_ffi::ppl::{
    numenomics_ppl_audit, numenomics_ppl_check, numenomics_ppl_explain, numenomics_ppl_import_stan,
    numenomics_ppl_log_density, numenomics_ppl_sample, numenomics_ppl_string_free,
};
use numenomics_ffi::{
    NUMENOMICS_ERR_INVALID_ARG, NUMENOMICS_ERR_NULL_POINTER, NUMENOMICS_OK, NumenomicsError,
    numenomics_error_code, numenomics_error_free, numenomics_error_message,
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

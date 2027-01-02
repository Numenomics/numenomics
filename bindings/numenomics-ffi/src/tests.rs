use std::ffi::{c_int, c_void};
use std::mem::size_of;
use std::ptr;

use numenomics_core::oracle::{CapabilitySet, NormalizationProvenance};
use numenomics_engine::cascade::{CascadeOutput, LogZReliability};

use super::*;
use crate::abi::{checked_slice, checked_slice_mut};
use crate::cascade::prod_cascade_summary;
use numenomics_engine::cascade::{CascadeDiagnostics, IntegralEstimateSummary};

fn sample_output(integral_estimate: Option<IntegralEstimateSummary>) -> CascadeOutput {
    CascadeOutput {
        chains: vec![vec![vec![0.0]; 4]; 2],
        log_weights: None,
        integral_estimate,
        abstained: false,
        abstain_reason: None,
        diagnostics: CascadeDiagnostics::default(),
    }
}

fn sample_ie(
    provenance: NormalizationProvenance,
    log_z_hat: f64,
    log_z_mcse: f64,
) -> IntegralEstimateSummary {
    let is_absolute_evidence = matches!(provenance, NormalizationProvenance::Exact);
    let log_z_reliability = LogZReliability::from_mcse(log_z_mcse);
    IntegralEstimateSummary {
        normalization_provenance: provenance,
        is_absolute_evidence,
        log_z_reliability,
        absolute_log_z_hat: (is_absolute_evidence && log_z_reliability.is_reliable())
            .then_some(log_z_hat),
        log_z_lb: None,
        log_z_ub: None,
        log_z_hat,
        log_z_mcse,
        mean_estimate: vec![0.0],
        mean_mcse: vec![0.01],
        second_moment_estimate: vec![1.0],
        kish_ess: 100.0,
        psis_khat: 0.1,
        defensive_alpha: 0.1,
        n_replicates: 8,
        points_per_replicate: 32,
        total_evals: 256,
    }
}

#[test]
fn prod_cascade_summary_enforces_mcse_gate_and_emits_reliability() {
    // 1. Exact target with MCSE >= 0.3 -> log_evidence MUST be null and status "unreliable".
    let unreliable_exact =
        sample_output(Some(sample_ie(NormalizationProvenance::Exact, -4.2, 0.35)));
    let json = prod_cascade_summary(&unreliable_exact);
    assert!(
        json["log_evidence"].is_null(),
        "unreliable exact estimate must withhold log_evidence: {json}"
    );
    assert_eq!(json["log_z_reliability"], serde_json::json!("unreliable"));
    assert_eq!(json["log_z_se"], serde_json::json!(0.35));

    // 2. Relative target with MCSE >= 0.3 -> also withheld (null) and "unreliable".
    let unreliable_rel = sample_output(Some(sample_ie(
        NormalizationProvenance::Unknown,
        -4.2,
        0.40,
    )));
    let json_rel = prod_cascade_summary(&unreliable_rel);
    assert!(
        json_rel["log_evidence"].is_null(),
        "unreliable relative estimate must withhold log_evidence: {json_rel}"
    );
    assert_eq!(
        json_rel["log_z_reliability"],
        serde_json::json!("unreliable")
    );
    assert_eq!(json_rel["log_z_se"], serde_json::json!(0.40));

    // 3. Exact target with MCSE < 0.3 -> published log_evidence and status "reliable".
    let reliable_exact =
        sample_output(Some(sample_ie(NormalizationProvenance::Exact, -1.25, 0.02)));
    let json_ok = prod_cascade_summary(&reliable_exact);
    assert_eq!(json_ok["log_evidence"], serde_json::json!(-1.25));
    assert_eq!(json_ok["log_z_reliability"], serde_json::json!("reliable"));
    assert_eq!(json_ok["log_z_se"], serde_json::json!(0.02));

    // 4. Absent integral estimate -> all three fields null.
    let none_out = sample_output(None);
    let json_none = prod_cascade_summary(&none_out);
    assert!(json_none["log_evidence"].is_null());
    assert!(json_none["log_z_se"].is_null());
    assert!(json_none["log_z_reliability"].is_null());
}

#[test]
#[allow(
    clippy::too_many_lines,
    clippy::cast_ptr_alignment,
    clippy::undocumented_unsafe_blocks
)]
fn checked_slice_and_run_plan_reject_overflow_and_misaligned_pointers() {
    unsafe extern "C" fn dummy_release(_ctx: *mut c_void) {}
    unsafe extern "C" fn dummy_lp(
        _ctx: *mut c_void,
        theta: *const f64,
        _dim: usize,
        out_lp: *mut f64,
        _err_buf: *mut u8,
        _err_len: usize,
        _err_written: *mut usize,
    ) -> c_int {
        unsafe {
            let x = *theta;
            *out_lp = -0.5 * x * x;
        }
        NUMENOMICS_EVAL_OK
    }
    unsafe extern "C" fn dummy_grad(
        _ctx: *mut c_void,
        theta: *const f64,
        _dim: usize,
        out_lp: *mut f64,
        out_grad: *mut f64,
        _err_buf: *mut u8,
        _err_len: usize,
        _err_written: *mut usize,
    ) -> c_int {
        unsafe {
            let x = *theta;
            *out_lp = -0.5 * x * x;
            *out_grad = -x;
        }
        NUMENOMICS_EVAL_OK
    }

    // 1. `checked_slice` / `checked_slice_mut`: len = usize::MAX and misaligned pointers -> None.
    let aligned_buf = [1.0_f64, 2.0];
    let mut aligned_mut = [1.0_f64, 2.0];
    let misaligned_const = aligned_buf
        .as_ptr()
        .cast::<u8>()
        .wrapping_add(1)
        .cast::<f64>();
    let misaligned_mut = aligned_mut
        .as_mut_ptr()
        .cast::<u8>()
        .wrapping_add(1)
        .cast::<f64>();
    unsafe {
        assert!(checked_slice(aligned_buf.as_ptr(), usize::MAX).is_none());
        assert!(checked_slice_mut(aligned_mut.as_mut_ptr(), usize::MAX).is_none());
        assert!(checked_slice(misaligned_const, 1).is_none());
        assert!(checked_slice_mut(misaligned_mut, 1).is_none());
        assert!(checked_slice(ptr::null::<f64>(), 0).is_some());
        assert!(checked_slice(ptr::null::<f64>(), 1).is_none());
    }

    // 2. FFI entrypoint (`numenomics_stein_cv_mean`) with len = usize::MAX or misaligned pointer
    //    must return `NUMENOMICS_ERR_INVALID_ARG` cleanly without aborting.
    let mut out_mean = vec![0.0_f64; 1];
    let mut out_err: *mut NumenomicsError = ptr::null_mut();
    let rc_huge = unsafe {
        numenomics_stein_cv_mean(
            aligned_buf.as_ptr(),
            aligned_buf.as_ptr(),
            ptr::null(),
            usize::MAX,
            1,
            out_mean.as_mut_ptr(),
            &raw mut out_err,
        )
    };
    assert_eq!(rc_huge, NUMENOMICS_ERR_INVALID_ARG);
    unsafe { numenomics_error_free(out_err) };

    out_err = ptr::null_mut();
    let rc_misaligned = unsafe {
        numenomics_stein_cv_mean(
            misaligned_const,
            aligned_buf.as_ptr(),
            ptr::null(),
            1,
            1,
            out_mean.as_mut_ptr(),
            &raw mut out_err,
        )
    };
    assert_eq!(rc_misaligned, NUMENOMICS_ERR_INVALID_ARG);
    unsafe { numenomics_error_free(out_err) };

    // 3. `numenomics_run_nuts` with overflowing `n_chains * n_draws` must return
    //    `NUMENOMICS_ERR_INVALID_ARG` cleanly without attempting allocation.
    let vtable = NumenomicsOracleVTable {
        struct_size: size_of::<NumenomicsOracleVTable>(),
        abi_version: NUMENOMICS_ABI_VERSION,
        affinity: NUMENOMICS_AFFINITY_CALLER_THREAD_ONLY,
        capabilities: (CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD).bits(),
        dim: 1,
        normalization: NUMENOMICS_NORM_EXACT,
        reference_measure: NUMENOMICS_MEASURE_LEBESGUE,
        context: ptr::null_mut(),
        retain_context: None,
        release_context: Some(dummy_release),
        log_density: Some(dummy_lp),
        log_density_grad: Some(dummy_grad),
        log_density_hvp: None,
        log_density_hessian: None,
    };
    let mut oracle: *mut NumenomicsOracle = ptr::null_mut();
    out_err = ptr::null_mut();
    let reg_rc =
        unsafe { numenomics_oracle_register(&raw const vtable, &raw mut oracle, &raw mut out_err) };
    assert_eq!(reg_rc, NUMENOMICS_OK);
    assert!(!oracle.is_null());

    let huge = 1_usize << (usize::BITS / 2);
    let mut result: *mut NumenomicsResult = ptr::null_mut();
    out_err = ptr::null_mut();
    let run_rc = unsafe {
        numenomics_run_nuts(
            oracle,
            huge,
            10,
            huge,
            42,
            &raw mut result,
            &raw mut out_err,
        )
    };
    assert_eq!(run_rc, NUMENOMICS_ERR_INVALID_ARG);
    assert!(result.is_null());
    unsafe {
        numenomics_error_free(out_err);
        let free_rc = numenomics_oracle_free(oracle, &raw mut out_err);
        assert_eq!(free_rc, NUMENOMICS_OK);
    }
}

#[test]
#[allow(clippy::cast_ptr_alignment, clippy::undocumented_unsafe_blocks)]
fn prism_prior_shift_ffi_rejects_misaligned_and_handles_in_place_output() {
    let mut buf = [0.0_f64, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
    let lrs = [0.0_f64, 0.2, -0.1, 0.3];
    let mut ess = 0.0_f64;
    let mut k_hat = 0.0_f64;
    let mut out_err: *mut NumenomicsError = ptr::null_mut();

    // Misaligned pointer must return INVALID_ARG cleanly (no UB).
    let unaligned_ptr = unsafe { (buf.as_mut_ptr().cast::<u8>()).add(1).cast::<f64>() };
    let rc_mis = unsafe {
        numenomics_prism_prior_shift_resample(
            unaligned_ptr,
            lrs.as_ptr(),
            4,
            2,
            4,
            123,
            buf.as_mut_ptr(),
            &raw mut ess,
            &raw mut k_hat,
            &raw mut out_err,
        )
    };
    assert_eq!(rc_mis, NUMENOMICS_ERR_INVALID_ARG);
    unsafe { numenomics_error_free(out_err) };

    // Byte-length overflow (> isize::MAX) must return INVALID_ARG cleanly.
    out_err = ptr::null_mut();
    let rc_ovf = unsafe {
        numenomics_prism_prior_shift_resample(
            buf.as_ptr(),
            lrs.as_ptr(),
            (isize::MAX as usize) / 4,
            1,
            4,
            123,
            buf.as_mut_ptr(),
            &raw mut ess,
            &raw mut k_hat,
            &raw mut out_err,
        )
    };
    assert_eq!(rc_ovf, NUMENOMICS_ERR_INVALID_ARG);
    unsafe { numenomics_error_free(out_err) };

    // In-place output (`out_draws == candidates`) must succeed cleanly without aliasing UB.
    out_err = ptr::null_mut();
    let rc_ok = unsafe {
        numenomics_prism_prior_shift_resample(
            buf.as_ptr(),
            lrs.as_ptr(),
            4,
            2,
            4,
            123,
            buf.as_mut_ptr(),
            &raw mut ess,
            &raw mut k_hat,
            &raw mut out_err,
        )
    };
    assert_eq!(rc_ok, NUMENOMICS_OK);
    assert!(out_err.is_null());
    assert!(ess.is_finite() && ess > 1.0);
}

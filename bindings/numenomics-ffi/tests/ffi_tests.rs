//! Integration tests for Layer 4 (`numenomics-ffi`) C ABI safety contract.
//!
//! Covers:
//! 1. End-to-end foreign C callback running NUTS & Importance Sampling with valid diagnostics
//! 2. Exported `NumenomicsBufferView` outliving `numenomics_result_free`, two simultaneous views
//!    staying valid until both release, and backing `Arc<[f64]>` dropping exactly once
//! 3. Malformed vtables (truncated `struct_size`, bad `abi_version`, missing required/advertised
//!    callbacks, null vtable) -> `NUMENOMICS_ERR_MALFORMED_VTABLE`
//! 4. Failing `retain_context` -> `NUMENOMICS_ERR_RETAIN_FAILED` with 0 `release_context` calls
//! 5. Wrong-thread `CallerThreadOnly` evaluation AND wrong-thread `numenomics_oracle_free`
//!    -> `NUMENOMICS_ERR_WRONG_THREAD`

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::mem::size_of;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};

use numenomics_core::oracle::CapabilitySet;
use numenomics_ffi::{
    NUMENOMICS_ABI_VERSION, NUMENOMICS_AFFINITY_ANY_THREAD_SERIALIZED,
    NUMENOMICS_AFFINITY_CALLER_THREAD_ONLY, NUMENOMICS_AFFINITY_CONCURRENT_WORKERS,
    NUMENOMICS_CASCADE_FLAG_PROGRESS, NUMENOMICS_ERR_MALFORMED_VTABLE, NUMENOMICS_ERR_NULL_POINTER,
    NUMENOMICS_ERR_ORACLE_EVAL, NUMENOMICS_ERR_RETAIN_FAILED, NUMENOMICS_ERR_WRONG_THREAD,
    NUMENOMICS_EVAL_OK, NUMENOMICS_MEASURE_LEBESGUE, NUMENOMICS_NORM_EXACT,
    NUMENOMICS_NORM_UNNORMALIZED, NUMENOMICS_OK, NumenomicsBufferView, NumenomicsError,
    NumenomicsOracle, NumenomicsOracleVTable, NumenomicsResult, buffer_view_from_arc,
    numenomics_buffer_view_release, numenomics_error_code, numenomics_error_free,
    numenomics_error_message, numenomics_oracle_free, numenomics_oracle_register,
    numenomics_result_diagnostics_json, numenomics_result_draws_strong_count,
    numenomics_result_draws_view, numenomics_result_free, numenomics_run_cascade_stan,
    numenomics_run_importance, numenomics_run_nuts, numenomics_string_free,
};

struct ForeignGaussianCtx {
    mean: [f64; 2],
    retain_calls: AtomicUsize,
    release_calls: AtomicUsize,
    retain_status: AtomicI32,
}

impl ForeignGaussianCtx {
    fn new(mean: [f64; 2]) -> Self {
        Self {
            mean,
            retain_calls: AtomicUsize::new(0),
            release_calls: AtomicUsize::new(0),
            retain_status: AtomicI32::new(0),
        }
    }
}

unsafe extern "C" fn cb_retain(ctx: *mut c_void) -> c_int {
    // SAFETY: `ctx` points to a valid `ForeignGaussianCtx` owned by the test.
    let c = unsafe { &*(ctx.cast::<ForeignGaussianCtx>()) };
    c.retain_calls.fetch_add(1, Ordering::SeqCst);
    c.retain_status.load(Ordering::SeqCst)
}

unsafe extern "C" fn cb_release(ctx: *mut c_void) {
    // SAFETY: `ctx` points to a valid `ForeignGaussianCtx` owned by the test.
    let c = unsafe { &*(ctx.cast::<ForeignGaussianCtx>()) };
    c.release_calls.fetch_add(1, Ordering::SeqCst);
}

#[allow(clippy::cast_precision_loss)]
unsafe extern "C" fn cb_log_density(
    ctx: *mut c_void,
    theta: *const f64,
    dim: usize,
    out_lp: *mut f64,
    _err_buf: *mut u8,
    _err_buf_len: usize,
    err_written: *mut usize,
) -> c_int {
    // SAFETY: Caller passes valid `ctx`, `theta[..dim]`, `out_lp`, `err_written`.
    unsafe {
        let c = &*(ctx.cast::<ForeignGaussianCtx>());
        let x = std::slice::from_raw_parts(theta, dim);
        let mut quad = 0.0;
        for (&xi, &mi) in x.iter().zip(c.mean.iter()) {
            let d = xi - mi;
            quad += d * d;
        }
        *out_lp = -0.5 * quad - (dim as f64) * 0.5 * (2.0 * std::f64::consts::PI).ln();
        *err_written = 0;
    }
    NUMENOMICS_EVAL_OK
}

#[allow(clippy::cast_precision_loss)]
unsafe extern "C" fn cb_log_density_grad(
    ctx: *mut c_void,
    theta: *const f64,
    dim: usize,
    out_lp: *mut f64,
    out_grad: *mut f64,
    _err_buf: *mut u8,
    _err_buf_len: usize,
    err_written: *mut usize,
) -> c_int {
    // SAFETY: Caller passes valid `ctx`, `theta[..dim]`, `out_lp`, `out_grad[..dim]`, `err_written`.
    unsafe {
        let c = &*(ctx.cast::<ForeignGaussianCtx>());
        let x = std::slice::from_raw_parts(theta, dim);
        let g = std::slice::from_raw_parts_mut(out_grad, dim);
        let mut quad = 0.0;
        for i in 0..dim {
            let d = x[i] - c.mean[i];
            quad += d * d;
            g[i] = -d;
        }
        *out_lp = -0.5 * quad - (dim as f64) * 0.5 * (2.0 * std::f64::consts::PI).ln();
        *err_written = 0;
    }
    NUMENOMICS_EVAL_OK
}

fn make_valid_vtable(ctx: &mut ForeignGaussianCtx, affinity: u32) -> NumenomicsOracleVTable {
    NumenomicsOracleVTable {
        struct_size: size_of::<NumenomicsOracleVTable>(),
        abi_version: NUMENOMICS_ABI_VERSION,
        affinity,
        capabilities: (CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD).bits(),
        dim: 2,
        normalization: NUMENOMICS_NORM_EXACT,
        reference_measure: NUMENOMICS_MEASURE_LEBESGUE,
        context: ptr::from_mut(ctx).cast::<c_void>(),
        retain_context: Some(cb_retain),
        release_context: Some(cb_release),
        log_density: Some(cb_log_density),
        log_density_grad: Some(cb_log_density_grad),
        log_density_hvp: None,
        log_density_hessian: None,
    }
}

fn read_and_free_error(err: *mut NumenomicsError) -> (c_int, String) {
    assert!(!err.is_null(), "expected non-null NumenomicsError");
    // SAFETY: `err` is non-null and allocated by `numenomics-ffi`.
    unsafe {
        let code = numenomics_error_code(err);
        let msg = CStr::from_ptr(numenomics_error_message(err))
            .to_string_lossy()
            .into_owned();
        numenomics_error_free(err);
        (code, msg)
    }
}

#[test]
fn end_to_end_foreign_callback_nuts_and_importance() {
    let mut ctx = ForeignGaussianCtx::new([1.25, -0.75]);
    let vtable = make_valid_vtable(&mut ctx, NUMENOMICS_AFFINITY_CONCURRENT_WORKERS);

    let mut oracle: *mut NumenomicsOracle = ptr::null_mut();
    let mut err: *mut NumenomicsError = ptr::null_mut();
    // SAFETY: Valid pointers for registration.
    let status =
        unsafe { numenomics_oracle_register(&raw const vtable, &raw mut oracle, &raw mut err) };
    assert_eq!(status, NUMENOMICS_OK);
    assert!(err.is_null());
    assert!(!oracle.is_null());
    assert_eq!(ctx.retain_calls.load(Ordering::SeqCst), 1);
    assert_eq!(ctx.release_calls.load(Ordering::SeqCst), 0);

    // Run NUTS (2 chains, 80 warmup, 120 draws)
    let mut nuts_res: *mut NumenomicsResult = ptr::null_mut();
    // SAFETY: Valid oracle and output pointers.
    let status =
        unsafe { numenomics_run_nuts(oracle, 2, 80, 120, 42, &raw mut nuts_res, &raw mut err) };
    assert_eq!(status, NUMENOMICS_OK);
    assert!(err.is_null());
    assert!(!nuts_res.is_null());

    // Fetch diagnostics JSON for NUTS
    let mut diag_json: *mut c_char = ptr::null_mut();
    // SAFETY: Valid result and output pointer.
    let status =
        unsafe { numenomics_result_diagnostics_json(nuts_res, &raw mut diag_json, &raw mut err) };
    assert_eq!(status, NUMENOMICS_OK);
    assert!(!diag_json.is_null());
    // SAFETY: `diag_json` is a valid NUL-terminated C string from `numenomics-ffi`.
    let json_str = unsafe {
        let s = CStr::from_ptr(diag_json).to_string_lossy().into_owned();
        numenomics_string_free(diag_json);
        s
    };
    let parsed: serde_json::Value = serde_json::from_str(&json_str).expect("valid NUTS diag JSON");
    assert_eq!(parsed["split_rank_rhat"].as_array().unwrap().len(), 2);
    assert_eq!(parsed["ess_bulk"].as_array().unwrap().len(), 2);

    // Verify exported draws mean is near [1.25, -0.75]
    let mut view = NumenomicsBufferView {
        ptr: ptr::null(),
        shape: [0; 3],
        strides: [0; 3],
        owner: ptr::null_mut(),
        release: None,
    };
    // SAFETY: Valid result and view pointers.
    let status = unsafe { numenomics_result_draws_view(nuts_res, &raw mut view, &raw mut err) };
    assert_eq!(status, NUMENOMICS_OK);
    assert_eq!(view.shape, [120, 2, 2]);
    assert_eq!(view.strides, [1, 120, 240]);
    // SAFETY: `view.ptr` points to 120*2*2 contiguous f64 values.
    let slice = unsafe { std::slice::from_raw_parts(view.ptr, 120 * 2 * 2) };
    let mean0: f64 = slice[0..240].iter().sum::<f64>() / 240.0;
    let mean1: f64 = slice[240..480].iter().sum::<f64>() / 240.0;
    assert!((mean0 - 1.25).abs() < 0.35, "mean0={mean0}");
    assert!((mean1 - (-0.75)).abs() < 0.35, "mean1={mean1}");

    // SAFETY: Release view and NUTS result.
    unsafe {
        numenomics_buffer_view_release(&raw mut view);
        numenomics_result_free(nuts_res);
    }

    // Run Importance Sampling
    let mut is_res: *mut NumenomicsResult = ptr::null_mut();
    // SAFETY: Valid oracle and output pointers.
    let status =
        unsafe { numenomics_run_importance(oracle, 400, 99, &raw mut is_res, &raw mut err) };
    assert_eq!(status, NUMENOMICS_OK);
    assert!(!is_res.is_null());

    let mut is_json: *mut c_char = ptr::null_mut();
    // SAFETY: Valid result and output pointer.
    let status =
        unsafe { numenomics_result_diagnostics_json(is_res, &raw mut is_json, &raw mut err) };
    assert_eq!(status, NUMENOMICS_OK);
    // SAFETY: Valid C string from `numenomics-ffi`.
    let is_str = unsafe {
        let s = CStr::from_ptr(is_json).to_string_lossy().into_owned();
        numenomics_string_free(is_json);
        s
    };
    let is_parsed: serde_json::Value =
        serde_json::from_str(&is_str).expect("valid Importance diag JSON");
    assert!(is_parsed["ess_is"].as_f64().unwrap() > 10.0);

    // SAFETY: Clean up result and oracle.
    unsafe {
        numenomics_result_free(is_res);
        let free_status = numenomics_oracle_free(oracle, &raw mut err);
        assert_eq!(free_status, NUMENOMICS_OK);
    }
    assert_eq!(ctx.release_calls.load(Ordering::SeqCst), 1);
}

#[test]
fn buffer_view_outlives_result_free_and_arc_drops_once() {
    let mut ctx = ForeignGaussianCtx::new([0.0, 0.0]);
    let vtable = make_valid_vtable(&mut ctx, NUMENOMICS_AFFINITY_CALLER_THREAD_ONLY);

    let mut oracle: *mut NumenomicsOracle = ptr::null_mut();
    let mut err: *mut NumenomicsError = ptr::null_mut();
    // SAFETY: Valid registration pointers.
    let reg_status =
        unsafe { numenomics_oracle_register(&raw const vtable, &raw mut oracle, &raw mut err) };
    assert_eq!(reg_status, NUMENOMICS_OK);

    let mut res: *mut NumenomicsResult = ptr::null_mut();
    // SAFETY: Valid NUTS call.
    let nuts_status =
        unsafe { numenomics_run_nuts(oracle, 1, 20, 30, 7, &raw mut res, &raw mut err) };
    assert_eq!(nuts_status, NUMENOMICS_OK);
    // SAFETY: `res` is valid.
    assert_eq!(unsafe { numenomics_result_draws_strong_count(res) }, 1);

    let empty_view = || NumenomicsBufferView {
        ptr: ptr::null(),
        shape: [0; 3],
        strides: [0; 3],
        owner: ptr::null_mut(),
        release: None,
    };
    let mut view1 = empty_view();
    let mut view2 = empty_view();

    // SAFETY: Export two independent views from the same result.
    let v1_status = unsafe { numenomics_result_draws_view(res, &raw mut view1, &raw mut err) };
    assert_eq!(v1_status, NUMENOMICS_OK);
    // SAFETY: `res` is valid.
    assert_eq!(unsafe { numenomics_result_draws_strong_count(res) }, 2);

    // SAFETY: Export second view.
    let v2_status = unsafe { numenomics_result_draws_view(res, &raw mut view2, &raw mut err) };
    assert_eq!(v2_status, NUMENOMICS_OK);
    // SAFETY: `res` is valid.
    assert_eq!(unsafe { numenomics_result_draws_strong_count(res) }, 3);

    // Snapshot expected values before freeing the result handle.
    // SAFETY: Both views point to 30*1*2 contiguous f64 values.
    let expected: Vec<f64> = unsafe { std::slice::from_raw_parts(view1.ptr, 60) }.to_vec();

    // Free the result handle while BOTH views are still alive!
    // SAFETY: `res` is valid; views hold their own Arc clones.
    unsafe {
        numenomics_result_free(res);
    }

    // Both views must still be completely valid and readable!
    // SAFETY: Both views own independent Arc clones.
    unsafe {
        assert_eq!(
            std::slice::from_raw_parts(view1.ptr, 60),
            expected.as_slice()
        );
        assert_eq!(
            std::slice::from_raw_parts(view2.ptr, 60),
            expected.as_slice()
        );
    }

    // Release view1; view2 must remain valid.
    // SAFETY: `view1` is valid.
    unsafe {
        numenomics_buffer_view_release(&raw mut view1);
        assert!(view1.ptr.is_null());
        assert!(view1.owner.is_null());
        assert_eq!(
            std::slice::from_raw_parts(view2.ptr, 60),
            expected.as_slice()
        );
        // Release view2 (and verify double-release is a safe no-op).
        numenomics_buffer_view_release(&raw mut view2);
        numenomics_buffer_view_release(&raw mut view2);
    }

    // Directly verify via Weak<[f64]> that the backing Arc<[f64]> drops EXACTLY once
    // when two simultaneous views are released.
    let backing: Arc<[f64]> = Arc::from(vec![1.0, 2.0, 3.0, 4.0]);
    let weak = Arc::downgrade(&backing);
    let mut v_a = buffer_view_from_arc(Arc::clone(&backing), [2, 1, 2], [1, 2, 2]);
    let mut v_b = buffer_view_from_arc(Arc::clone(&backing), [2, 1, 2], [1, 2, 2]);
    assert_eq!(weak.strong_count(), 3);
    drop(backing);
    assert_eq!(weak.strong_count(), 2);
    // SAFETY: Release both views.
    unsafe {
        numenomics_buffer_view_release(&raw mut v_a);
        assert_eq!(weak.strong_count(), 1);
        numenomics_buffer_view_release(&raw mut v_b);
        assert_eq!(weak.strong_count(), 0);
        assert!(weak.upgrade().is_none());
    }

    // SAFETY: Free oracle on registering thread.
    unsafe {
        assert_eq!(numenomics_oracle_free(oracle, &raw mut err), NUMENOMICS_OK);
    }
}

#[test]
fn malformed_vtable_rejections() {
    let mut ctx = ForeignGaussianCtx::new([0.0, 0.0]);
    let mut oracle: *mut NumenomicsOracle = ptr::null_mut();
    let mut err: *mut NumenomicsError = ptr::null_mut();

    // 1. Null vtable pointer
    // SAFETY: Deliberate null vtable test.
    let status = unsafe { numenomics_oracle_register(ptr::null(), &raw mut oracle, &raw mut err) };
    assert_eq!(status, NUMENOMICS_ERR_MALFORMED_VTABLE);
    assert!(oracle.is_null());
    let (code, _) = read_and_free_error(err);
    assert_eq!(code, NUMENOMICS_ERR_MALFORMED_VTABLE);

    // 2. Truncated struct_size (smaller than header; only `usize` bytes allocated!)
    let tiny_size: usize = 4;
    // SAFETY: `read_vtable_sized_prefix` reads ONLY `size_of::<usize>()` bytes first, never past `struct_size`.
    let status = unsafe {
        numenomics_oracle_register(
            ptr::from_ref(&tiny_size).cast::<NumenomicsOracleVTable>(),
            &raw mut oracle,
            &raw mut err,
        )
    };
    assert_eq!(status, NUMENOMICS_ERR_MALFORMED_VTABLE);
    read_and_free_error(err);

    // 3. Bad abi_version
    let mut bad_ver = make_valid_vtable(&mut ctx, NUMENOMICS_AFFINITY_CALLER_THREAD_ONLY);
    bad_ver.abi_version = 999;
    // SAFETY: Valid struct with bad abi_version.
    let status =
        unsafe { numenomics_oracle_register(&raw const bad_ver, &raw mut oracle, &raw mut err) };
    assert_eq!(status, NUMENOMICS_ERR_MALFORMED_VTABLE);
    read_and_free_error(err);

    // 4. Missing log_density when LOG_DENSITY is advertised
    let mut missing_ld = make_valid_vtable(&mut ctx, NUMENOMICS_AFFINITY_CALLER_THREAD_ONLY);
    missing_ld.log_density = None;
    // SAFETY: Valid struct with null log_density slot.
    let status =
        unsafe { numenomics_oracle_register(&raw const missing_ld, &raw mut oracle, &raw mut err) };
    assert_eq!(status, NUMENOMICS_ERR_MALFORMED_VTABLE);
    read_and_free_error(err);

    // 5. Missing log_density_grad when GRAD is advertised
    let mut missing_grad = make_valid_vtable(&mut ctx, NUMENOMICS_AFFINITY_CALLER_THREAD_ONLY);
    missing_grad.log_density_grad = None;
    // SAFETY: Valid struct with null log_density_grad slot.
    let status = unsafe {
        numenomics_oracle_register(&raw const missing_grad, &raw mut oracle, &raw mut err)
    };
    assert_eq!(status, NUMENOMICS_ERR_MALFORMED_VTABLE);
    read_and_free_error(err);

    // 6. Missing release_context
    let mut missing_rel = make_valid_vtable(&mut ctx, NUMENOMICS_AFFINITY_CALLER_THREAD_ONLY);
    missing_rel.release_context = None;
    // SAFETY: Valid struct with null release_context slot.
    let status = unsafe {
        numenomics_oracle_register(&raw const missing_rel, &raw mut oracle, &raw mut err)
    };
    assert_eq!(status, NUMENOMICS_ERR_MALFORMED_VTABLE);
    read_and_free_error(err);

    // None of these malformed registrations should have called retain or release!
    assert_eq!(ctx.retain_calls.load(Ordering::SeqCst), 0);
    assert_eq!(ctx.release_calls.load(Ordering::SeqCst), 0);
}

#[test]
fn retain_failure_does_not_call_release() {
    let mut ctx = ForeignGaussianCtx::new([0.0, 0.0]);
    ctx.retain_status.store(-77, Ordering::SeqCst);
    let vtable = make_valid_vtable(&mut ctx, NUMENOMICS_AFFINITY_CALLER_THREAD_ONLY);

    let mut oracle: *mut NumenomicsOracle = ptr::null_mut();
    let mut err: *mut NumenomicsError = ptr::null_mut();
    // SAFETY: Valid pointers; `cb_retain` returns -77.
    let status =
        unsafe { numenomics_oracle_register(&raw const vtable, &raw mut oracle, &raw mut err) };
    assert_eq!(status, NUMENOMICS_ERR_RETAIN_FAILED);
    assert!(oracle.is_null());
    let (code, _) = read_and_free_error(err);
    assert_eq!(code, NUMENOMICS_ERR_RETAIN_FAILED);

    assert_eq!(ctx.retain_calls.load(Ordering::SeqCst), 1);
    assert_eq!(
        ctx.release_calls.load(Ordering::SeqCst),
        0,
        "release_context MUST NOT be called when retain_context fails"
    );
}

#[test]
fn wrong_thread_eval_and_free_return_wrong_thread() {
    let mut ctx = ForeignGaussianCtx::new([0.0, 0.0]);
    let vtable = make_valid_vtable(&mut ctx, NUMENOMICS_AFFINITY_CALLER_THREAD_ONLY);

    let mut oracle: *mut NumenomicsOracle = ptr::null_mut();
    let mut err: *mut NumenomicsError = ptr::null_mut();
    // SAFETY: Register on main test thread.
    let reg_status =
        unsafe { numenomics_oracle_register(&raw const vtable, &raw mut oracle, &raw mut err) };
    assert_eq!(reg_status, NUMENOMICS_OK);

    // Pass raw pointer address to another OS thread to test runtime ThreadId enforcement.
    let oracle_addr = oracle as usize;
    let handle = std::thread::spawn(move || {
        let foreign_oracle = oracle_addr as *mut NumenomicsOracle;
        let mut res: *mut NumenomicsResult = ptr::null_mut();
        let mut t_err: *mut NumenomicsError = ptr::null_mut();

        // 1. Wrong-thread NUTS evaluation must fail with NUMENOMICS_ERR_WRONG_THREAD.
        // SAFETY: Testing runtime wrong-thread rejection; oracle remains live on main thread.
        let eval_status = unsafe {
            numenomics_run_nuts(foreign_oracle, 1, 5, 5, 1, &raw mut res, &raw mut t_err)
        };
        assert_eq!(eval_status, NUMENOMICS_ERR_WRONG_THREAD);
        assert!(res.is_null());
        let (code, _) = read_and_free_error(t_err);
        assert_eq!(code, NUMENOMICS_ERR_WRONG_THREAD);

        // 2. Wrong-thread Importance evaluation must also fail with NUMENOMICS_ERR_WRONG_THREAD.
        // SAFETY: Testing runtime wrong-thread rejection.
        let is_status = unsafe {
            numenomics_run_importance(foreign_oracle, 10, 1, &raw mut res, &raw mut t_err)
        };
        assert_eq!(is_status, NUMENOMICS_ERR_WRONG_THREAD);
        read_and_free_error(t_err);

        // 3. Wrong-thread numenomics_oracle_free must fail with NUMENOMICS_ERR_WRONG_THREAD
        //    and leave the handle intact without calling release_context!
        // SAFETY: Testing runtime wrong-thread free rejection.
        let free_status = unsafe { numenomics_oracle_free(foreign_oracle, &raw mut t_err) };
        assert_eq!(free_status, NUMENOMICS_ERR_WRONG_THREAD);
        let (code, _) = read_and_free_error(t_err);
        assert_eq!(code, NUMENOMICS_ERR_WRONG_THREAD);
    });
    handle.join().expect("worker thread completed");

    // Context must NOT have been released by the wrong thread!
    assert_eq!(ctx.release_calls.load(Ordering::SeqCst), 0);

    // Now freeing on the original registering OS thread succeeds and invokes release_context once.
    // SAFETY: Calling on the registering OS thread.
    let ok_status = unsafe { numenomics_oracle_free(oracle, &raw mut err) };
    assert_eq!(ok_status, NUMENOMICS_OK);
    assert!(err.is_null());
    assert_eq!(ctx.release_calls.load(Ordering::SeqCst), 1);
}

struct SerializedStressContext {
    in_flight: AtomicUsize,
    overlap_detected: AtomicUsize,
    total_calls: AtomicUsize,
    release_calls: AtomicUsize,
}

unsafe extern "C" fn serialized_release(ctx: *mut c_void) {
    // SAFETY: Test passes a valid `SerializedStressContext` pointer.
    let c = unsafe { &*ctx.cast::<SerializedStressContext>() };
    let prev = c.in_flight.fetch_add(1, Ordering::SeqCst);
    if prev != 0 {
        c.overlap_detected.fetch_add(1, Ordering::SeqCst);
    }
    c.release_calls.fetch_add(1, Ordering::SeqCst);
    c.in_flight.fetch_sub(1, Ordering::SeqCst);
}

unsafe extern "C" fn serialized_log_density(
    ctx: *mut c_void,
    theta: *const f64,
    dim: usize,
    out_lp: *mut f64,
    _err_buf: *mut u8,
    _err_buf_len: usize,
    err_written: *mut usize,
) -> c_int {
    // SAFETY: Test passes valid pointers matching `dim`.
    let c = unsafe { &*ctx.cast::<SerializedStressContext>() };
    let prev = c.in_flight.fetch_add(1, Ordering::SeqCst);
    if prev != 0 {
        c.overlap_detected.fetch_add(1, Ordering::SeqCst);
    }
    c.total_calls.fetch_add(1, Ordering::SeqCst);
    // Widen any potential race window across concurrent OS threads.
    std::hint::spin_loop();
    std::thread::yield_now();
    // SAFETY: `theta` has length `dim`.
    let x = unsafe { std::slice::from_raw_parts(theta, dim) };
    let lp = -0.5 * x.iter().map(|v| v * v).sum::<f64>();
    // SAFETY: Output pointers are valid.
    unsafe {
        *out_lp = lp;
        *err_written = 0;
    }
    c.in_flight.fetch_sub(1, Ordering::SeqCst);
    NUMENOMICS_EVAL_OK
}

unsafe extern "C" fn serialized_log_density_grad(
    ctx: *mut c_void,
    theta: *const f64,
    dim: usize,
    out_lp: *mut f64,
    out_grad: *mut f64,
    _err_buf: *mut u8,
    _err_buf_len: usize,
    err_written: *mut usize,
) -> c_int {
    // SAFETY: Test passes valid pointers matching `dim`.
    let c = unsafe { &*ctx.cast::<SerializedStressContext>() };
    let prev = c.in_flight.fetch_add(1, Ordering::SeqCst);
    if prev != 0 {
        c.overlap_detected.fetch_add(1, Ordering::SeqCst);
    }
    c.total_calls.fetch_add(1, Ordering::SeqCst);
    // Widen any potential race window across concurrent OS threads.
    std::hint::spin_loop();
    std::thread::yield_now();
    // SAFETY: `theta` has length `dim`.
    let x = unsafe { std::slice::from_raw_parts(theta, dim) };
    // SAFETY: `out_grad` has length `dim`.
    let g = unsafe { std::slice::from_raw_parts_mut(out_grad, dim) };
    let mut sq = 0.0;
    for i in 0..dim {
        sq += x[i] * x[i];
        g[i] = -x[i];
    }
    // SAFETY: Output pointers are valid.
    unsafe {
        *out_lp = -0.5 * sq;
        *err_written = 0;
    }
    c.in_flight.fetch_sub(1, Ordering::SeqCst);
    NUMENOMICS_EVAL_OK
}

#[test]
fn any_thread_serialized_prevents_concurrent_callback_overlap_across_four_threads() {
    let mut ctx = Box::new(SerializedStressContext {
        in_flight: AtomicUsize::new(0),
        overlap_detected: AtomicUsize::new(0),
        total_calls: AtomicUsize::new(0),
        release_calls: AtomicUsize::new(0),
    });

    let vtable = NumenomicsOracleVTable {
        struct_size: size_of::<NumenomicsOracleVTable>(),
        abi_version: NUMENOMICS_ABI_VERSION,
        affinity: NUMENOMICS_AFFINITY_ANY_THREAD_SERIALIZED,
        capabilities: (CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD).bits(),
        dim: 2,
        normalization: NUMENOMICS_NORM_UNNORMALIZED,
        reference_measure: NUMENOMICS_MEASURE_LEBESGUE,
        context: (&raw mut *ctx).cast::<c_void>(),
        retain_context: None,
        release_context: Some(serialized_release),
        log_density: Some(serialized_log_density),
        log_density_grad: Some(serialized_log_density_grad),
        log_density_hvp: None,
        log_density_hessian: None,
    };

    let mut oracle: *mut NumenomicsOracle = ptr::null_mut();
    let mut err: *mut NumenomicsError = ptr::null_mut();
    // SAFETY: Valid vtable and out pointers.
    let status =
        unsafe { numenomics_oracle_register(&raw const vtable, &raw mut oracle, &raw mut err) };
    assert_eq!(status, NUMENOMICS_OK);
    assert!(err.is_null());

    let oracle_addr = oracle as usize;
    let barrier = std::sync::Arc::new(std::sync::Barrier::new(4));
    let mut handles = Vec::with_capacity(4);
    for tid in 0..4_u64 {
        let b = std::sync::Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            let shared_oracle = oracle_addr as *const NumenomicsOracle;
            b.wait();
            let mut res: *mut NumenomicsResult = ptr::null_mut();
            let mut t_err: *mut NumenomicsError = ptr::null_mut();
            let rc = if tid % 2 == 0 {
                // SAFETY: `AnyThreadSerialized` oracle is safe to invoke concurrently across OS threads.
                unsafe {
                    numenomics_run_nuts(
                        shared_oracle,
                        1,
                        15,
                        20,
                        100 + tid,
                        &raw mut res,
                        &raw mut t_err,
                    )
                }
            } else {
                // SAFETY: `AnyThreadSerialized` oracle is safe to invoke concurrently across OS threads.
                unsafe {
                    numenomics_run_importance(
                        shared_oracle,
                        64,
                        200 + tid,
                        &raw mut res,
                        &raw mut t_err,
                    )
                }
            };
            assert_eq!(rc, NUMENOMICS_OK, "thread {tid} run failed");
            assert!(t_err.is_null());
            assert!(!res.is_null());
            // SAFETY: Valid result handle returned above.
            unsafe { numenomics_result_free(res) };
        }));
    }

    for h in handles {
        h.join().expect("worker thread panicked");
    }

    // SAFETY: All worker threads finished using `oracle`.
    let free_rc = unsafe { numenomics_oracle_free(oracle, &raw mut err) };
    assert_eq!(free_rc, NUMENOMICS_OK);
    assert!(err.is_null());

    assert_eq!(
        ctx.overlap_detected.load(Ordering::SeqCst),
        0,
        "AnyThreadSerialized MUST guarantee zero overlapping callback entries"
    );
    assert!(
        ctx.total_calls.load(Ordering::SeqCst) > 100,
        "expected substantial callback traffic across 4 threads"
    );
    assert_eq!(ctx.release_calls.load(Ordering::SeqCst), 1);
}

#[test]
fn cascade_stan_ffi_validates_args_and_errors_cleanly() {
    let mut res: *mut NumenomicsResult = ptr::null_mut();
    let mut summary: *mut std::ffi::c_char = ptr::null_mut();
    let mut err: *mut NumenomicsError = ptr::null_mut();

    // 1. Null library_path -> NUMENOMICS_ERR_NULL_POINTER
    // SAFETY: Passing null library_path is explicitly checked by the FFI entry point.
    let rc = unsafe {
        numenomics_run_cascade_stan(
            ptr::null(),
            ptr::null(),
            2,
            50,
            50,
            0,
            42,
            NUMENOMICS_CASCADE_FLAG_PROGRESS,
            &raw mut res,
            &raw mut summary,
            &raw mut err,
        )
    };
    assert_eq!(rc, NUMENOMICS_ERR_NULL_POINTER);
    assert!(res.is_null());
    assert!(summary.is_null());
    assert!(!err.is_null());
    // SAFETY: `err` was returned by `numenomics_run_cascade_stan`.
    unsafe { numenomics_error_free(err) };
    err = ptr::null_mut();

    // 2. Non-existent shared library -> clean NUMENOMICS_ERR_ORACLE_EVAL (no panic)
    // SAFETY: Valid NUL-terminated C string path.
    let rc2 = unsafe {
        numenomics_run_cascade_stan(
            c"/nonexistent/numenomics_missing_stan_model.so".as_ptr(),
            ptr::null(),
            2,
            50,
            50,
            0,
            42,
            0,
            &raw mut res,
            &raw mut summary,
            &raw mut err,
        )
    };
    assert_eq!(rc2, NUMENOMICS_ERR_ORACLE_EVAL);
    assert!(res.is_null());
    assert!(summary.is_null());
    assert!(!err.is_null());
    // SAFETY: `err` was returned by `numenomics_run_cascade_stan`.
    unsafe { numenomics_error_free(err) };
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn sbi_mdn_fit_and_sample_ffi_roundtrip() {
    use numenomics_ffi::numenomics_sbi_mdn_fit_and_sample;

    let n_train = 200_usize;
    let d_y = 2_usize;
    let d_theta = 2_usize;
    let mut train_y = Vec::with_capacity(n_train * d_y);
    let mut train_th = Vec::with_capacity(n_train * d_theta);
    for i in 0..n_train {
        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        let t0 = sign * 1.5 + ((i as f64) * 0.013).sin() * 0.2;
        let t1 = ((i as f64) * 0.029).cos() * 0.3;
        train_th.push(t0);
        train_th.push(t1);
        train_y.push(t0 * t0);
        train_y.push(t1);
    }

    let eval_y = [2.25_f64, 0.0];
    let n_eval = 1_usize;
    let n_samples = 64_usize;
    let mut out_samples = vec![0.0_f64; n_eval * n_samples * d_theta];
    let mut out_log_q = vec![0.0_f64; n_eval * n_samples];
    let mut summary: *mut c_char = ptr::null_mut();
    let mut err: *mut NumenomicsError = ptr::null_mut();

    // SAFETY: All input/output buffers match the declared dimensions.
    let rc = unsafe {
        numenomics_sbi_mdn_fit_and_sample(
            train_y.as_ptr(),
            n_train,
            d_y,
            train_th.as_ptr(),
            d_theta,
            eval_y.as_ptr(),
            n_eval,
            2,
            24,
            30,
            n_samples,
            2026,
            out_samples.as_mut_ptr(),
            out_log_q.as_mut_ptr(),
            &raw mut summary,
            &raw mut err,
        )
    };
    assert_eq!(rc, NUMENOMICS_OK);
    assert!(err.is_null());
    assert!(!summary.is_null());
    assert!(out_samples.iter().all(|v| v.is_finite()));
    assert!(out_log_q.iter().all(|v| v.is_finite()));

    // SAFETY: `summary` was returned by `numenomics_sbi_mdn_fit_and_sample`.
    let json_str = unsafe { CStr::from_ptr(summary) }
        .to_str()
        .expect("utf8 summary")
        .to_owned();
    let val: serde_json::Value = serde_json::from_str(&json_str).expect("valid json");
    assert_eq!(val["n_components"], 2);
    assert_eq!(val["d_y"], 2);
    assert_eq!(val["d_theta"], 2);
    // SAFETY: `summary` was allocated by `numenomics-ffi`.
    unsafe { numenomics_string_free(summary) };
}

#[test]
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
fn sbi_auto_and_deepset_and_vulkan_ffi_roundtrip() {
    use numenomics_ffi::{
        numenomics_run_vulkan_cascade_json, numenomics_run_vulkan_cascade_raw,
        numenomics_sbi_auto_fit_and_sample, numenomics_sbi_deepset_fit_and_sample,
        numenomics_vulkan_probe_json,
    };

    // 1. numenomics_sbi_auto_fit_and_sample
    let n_train = 120_usize;
    let d_y = 2_usize;
    let d_theta = 2_usize;
    let mut train_y = Vec::with_capacity(n_train * d_y);
    let mut train_th = Vec::with_capacity(n_train * d_theta);
    for i in 0..n_train {
        let t0 = ((i as f64) * 0.13).sin();
        let t1 = ((i as f64) * 0.27).cos();
        train_th.push(t0);
        train_th.push(t1);
        train_y.push(t0 + 0.1 * t1);
        train_y.push(t1 - 0.1 * t0);
    }
    let eval_y = [0.5_f64, -0.5];
    let n_samples = 16_usize;
    let mut out_samples = vec![0.0_f64; n_samples * d_theta];
    let mut out_log_q = vec![0.0_f64; n_samples];
    let mut summary: *mut c_char = ptr::null_mut();
    let mut err: *mut NumenomicsError = ptr::null_mut();

    // SAFETY: All input/output buffers match declared dimensions.
    let rc = unsafe {
        numenomics_sbi_auto_fit_and_sample(
            train_y.as_ptr(),
            n_train,
            d_y,
            train_th.as_ptr(),
            d_theta,
            eval_y.as_ptr(),
            1,
            2,
            2,
            16,
            15,
            n_samples,
            42,
            out_samples.as_mut_ptr(),
            out_log_q.as_mut_ptr(),
            &raw mut summary,
            &raw mut err,
        )
    };
    assert_eq!(rc, NUMENOMICS_OK);
    assert!(err.is_null());
    assert!(!summary.is_null());
    assert!(out_samples.iter().all(|v| v.is_finite()));
    assert!(out_log_q.iter().all(|v| v.is_finite()));
    // SAFETY: `summary` is a valid C string allocated by numenomics-ffi.
    let auto_json: serde_json::Value =
        serde_json::from_str(unsafe { CStr::from_ptr(summary) }.to_str().expect("utf8"))
            .expect("json");
    assert!(
        auto_json["selected_model"] == "CascadeMdn" || auto_json["selected_model"] == "CascadeFlow"
    );
    // SAFETY: `summary` was allocated by numenomics-ffi.
    unsafe { numenomics_string_free(summary) };

    // 2. numenomics_sbi_deepset_fit_and_sample
    let n_sets = 24_usize;
    let d_x = 2_usize;
    let mut flat_sets = Vec::new();
    let mut set_lens = Vec::with_capacity(n_sets);
    let mut set_th = Vec::with_capacity(n_sets * 2);
    for m in 0..n_sets {
        let len = 3 + (m % 4);
        let mu = (m as f64) * 0.05 - 0.5;
        set_lens.push(len);
        set_th.push(mu);
        set_th.push(-mu);
        for k in 0..len {
            flat_sets.push(mu + 0.05 * (k as f64));
            flat_sets.push(-mu - 0.05 * (k as f64));
        }
    }
    let eval_set = [0.1_f64, -0.1, 0.15, -0.15, 0.2, -0.2];
    let mut ds_samples = vec![0.0_f64; 16 * 2];
    let mut ds_log_q = vec![0.0_f64; 16];
    let mut ds_summary: *mut c_char = ptr::null_mut();

    // SAFETY: All input/output buffers match declared dimensions.
    let rc_ds = unsafe {
        numenomics_sbi_deepset_fit_and_sample(
            flat_sets.as_ptr(),
            set_lens.as_ptr(),
            n_sets,
            d_x,
            set_th.as_ptr(),
            2,
            eval_set.as_ptr(),
            3,
            8,
            8,
            16,
            2,
            15,
            16,
            99,
            ds_samples.as_mut_ptr(),
            ds_log_q.as_mut_ptr(),
            &raw mut ds_summary,
            &raw mut err,
        )
    };
    assert_eq!(rc_ds, NUMENOMICS_OK);
    assert!(err.is_null());
    assert!(ds_samples.iter().all(|v| v.is_finite()));
    assert!(ds_log_q.iter().all(|v| v.is_finite()));
    // SAFETY: `ds_summary` was allocated by numenomics-ffi.
    unsafe { numenomics_string_free(ds_summary) };

    // 3. numenomics_vulkan_probe_json
    let mut probe_ptr: *mut c_char = ptr::null_mut();
    // SAFETY: `probe_ptr` and `err` are valid writable pointers.
    let rc_probe = unsafe { numenomics_vulkan_probe_json(&raw mut probe_ptr, &raw mut err) };
    assert_eq!(rc_probe, NUMENOMICS_OK);
    assert!(err.is_null());
    assert!(!probe_ptr.is_null());
    // SAFETY: `probe_ptr` is a valid C string allocated by numenomics-ffi.
    let probe_val: serde_json::Value =
        serde_json::from_str(unsafe { CStr::from_ptr(probe_ptr) }.to_str().expect("utf8"))
            .expect("json");
    assert!(probe_val["device_label"].is_string());
    assert!(probe_val["vulkan_available"].is_boolean());
    assert!(probe_val["shader_f64_supported"].is_boolean());
    // SAFETY: `probe_ptr` was allocated by numenomics-ffi.
    unsafe { numenomics_string_free(probe_ptr) };

    // 4. numenomics_run_vulkan_cascade_json
    let spec = std::ffi::CString::new(
        r#"{"target":{"Gaussian":{"mean":[0.5,-0.5],"inv_diag_var":[1.0,2.0]}},"config":{"n_particles":256,"n_chains":4,"n_hmc_steps":2,"n_leapfrog":4,"step_size":0.2,"seed":42,"prefer_vulkan":true,"adapter_index":null}}"#,
    )
    .expect("cstring");
    let mut vk_out: *mut c_char = ptr::null_mut();
    // SAFETY: `spec` is a valid C string and `vk_out`/`err` are writable.
    let rc_vk =
        unsafe { numenomics_run_vulkan_cascade_json(spec.as_ptr(), &raw mut vk_out, &raw mut err) };
    assert_eq!(rc_vk, NUMENOMICS_OK);
    assert!(err.is_null());
    assert!(!vk_out.is_null());
    // SAFETY: `vk_out` is a valid C string allocated by numenomics-ffi.
    let vk_val: serde_json::Value =
        serde_json::from_str(unsafe { CStr::from_ptr(vk_out) }.to_str().expect("utf8"))
            .expect("json");
    assert!(vk_val["ess"].as_f64().unwrap_or(0.0) > 10.0);
    assert!(vk_val["log_z_hat"].as_f64().is_some_and(f64::is_finite));
    assert!(vk_val["device_label"].is_string());
    assert!(vk_val["elapsed_ms"].as_f64().is_some_and(|v| v >= 0.0));
    // SAFETY: `vk_out` was allocated by numenomics-ffi.
    unsafe { numenomics_string_free(vk_out) };

    // 5. numenomics_run_vulkan_cascade_json with full-Cholesky proposal_charts
    let chol_spec = std::ffi::CString::new(
        r#"{"target":{"AffineGaussian":{"mean":[0.5,-0.5],"precision_chol_lower":[1.0,0.0,-0.7,1.4],"dim":2}},"proposal_charts":[{"weight":1.0,"center":[0.5,-0.5],"chol_lower":[1.0,0.0,0.5,0.7]}],"config":{"n_particles":512,"n_chains":0,"n_hmc_steps":0,"n_leapfrog":0,"step_size":0.2,"seed":42,"prefer_vulkan":true,"adapter_index":null}}"#,
    )
    .expect("cstring");
    let mut vk_chol_out: *mut c_char = ptr::null_mut();
    // SAFETY: `chol_spec` is a valid C string and `vk_chol_out`/`err` are writable.
    let rc_chol = unsafe {
        numenomics_run_vulkan_cascade_json(chol_spec.as_ptr(), &raw mut vk_chol_out, &raw mut err)
    };
    assert_eq!(rc_chol, NUMENOMICS_OK);
    assert!(err.is_null());
    assert!(!vk_chol_out.is_null());
    // SAFETY: `vk_chol_out` is a valid C string allocated by numenomics-ffi.
    let chol_val: serde_json::Value = serde_json::from_str(
        unsafe { CStr::from_ptr(vk_chol_out) }
            .to_str()
            .expect("utf8"),
    )
    .expect("json");
    assert!(chol_val["ess"].as_f64().unwrap_or(0.0) > 100.0);
    assert!(chol_val["log_z_hat"].as_f64().is_some_and(f64::is_finite));
    // SAFETY: `vk_chol_out` was allocated by numenomics-ffi.
    unsafe { numenomics_string_free(vk_chol_out) };

    // 6. numenomics_run_vulkan_cascade_raw binary buffer roundtrip & parity with JSON
    let mut raw_draws = vec![f64::NAN; 256 * 2];
    let mut raw_lws = vec![f64::NAN; 256];
    let mut raw_summary: *mut c_char = ptr::null_mut();
    // SAFETY: `spec`, `raw_draws`, `raw_lws`, `raw_summary`, `err` are valid with matching caps.
    let rc_raw = unsafe {
        numenomics_run_vulkan_cascade_raw(
            spec.as_ptr(),
            raw_draws.as_mut_ptr(),
            raw_draws.len(),
            raw_lws.as_mut_ptr(),
            raw_lws.len(),
            &raw mut raw_summary,
            &raw mut err,
        )
    };
    assert_eq!(rc_raw, NUMENOMICS_OK);
    assert!(err.is_null());
    assert!(!raw_summary.is_null());
    // SAFETY: `raw_summary` is a valid C string allocated by numenomics-ffi.
    let raw_val: serde_json::Value = serde_json::from_str(
        unsafe { CStr::from_ptr(raw_summary) }
            .to_str()
            .expect("utf8"),
    )
    .expect("json");
    assert_eq!(raw_val["n_draws"].as_u64(), Some(256));
    assert_eq!(raw_val["dim"].as_u64(), Some(2));
    assert!(raw_val.get("draws").is_none());
    assert!(raw_val.get("log_weights").is_none());
    assert!(
        (raw_val["log_z_hat"].as_f64().unwrap() - vk_val["log_z_hat"].as_f64().unwrap()).abs()
            < 1e-12
    );
    assert!((raw_val["ess"].as_f64().unwrap() - vk_val["ess"].as_f64().unwrap()).abs() < 1e-12);
    assert!(raw_draws.iter().all(|v| v.is_finite()));
    assert!(raw_lws.iter().all(|v| v.is_finite()));
    let json_draws: Vec<f64> = vk_val["draws"]
        .as_array()
        .expect("draws array")
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    assert_eq!(raw_draws.len(), json_draws.len());
    for (a, b) in raw_draws.iter().zip(json_draws.iter()) {
        assert!((a - b).abs() <= 1e-14 * (1.0 + a.abs()), "{a} vs {b}");
    }
    // SAFETY: `raw_summary` was allocated by numenomics-ffi.
    unsafe { numenomics_string_free(raw_summary) };

    // Undersized capacity must fail cleanly without panicking.
    let mut small_draws = vec![0.0_f64; 4];
    let mut small_summary: *mut c_char = ptr::null_mut();
    // SAFETY: Valid pointers; intentionally small draws_cap.
    let rc_small = unsafe {
        numenomics_run_vulkan_cascade_raw(
            spec.as_ptr(),
            small_draws.as_mut_ptr(),
            small_draws.len(),
            raw_lws.as_mut_ptr(),
            raw_lws.len(),
            &raw mut small_summary,
            &raw mut err,
        )
    };
    assert_ne!(rc_small, NUMENOMICS_OK);
    assert!(!err.is_null());
    // SAFETY: `err` was allocated by numenomics-ffi.
    unsafe { numenomics_error_free(err) };
}

#[test]
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
fn stan_domain_adapter_translates_domain_error_and_recovers_posterior() {
    use numenomics_core::oracle::{
        DensityEvaluator, DensityOracle, DensitySemantics, EvalOutcome, ExecutionAffinity,
        GradEvaluator, LocalOracle, OracleDescriptor, OracleError, OracleKind, SyncOracle,
    };
    use numenomics_engine::cascade::target::SyncOracleTarget;
    use numenomics_engine::cascade::{CascadeConfig, run_cascade};
    use numenomics_ffi::StanDomainAdapter;

    /// Mock Stan oracle: 2D standard Gaussian truncated to `|x_i| <= 3.0`,
    /// returning `Err(OracleError::DomainError)` outside that box (just like Stan `reject()`
    /// or non-PD Cholesky in `gp_regr` / `garch11` / `lotka_volterra`).
    /// Also triggers fatal errors on sentinel coordinates to verify non-domain errors propagate.
    #[derive(Clone)]
    struct MockConstrainedStanOracle;

    struct MockConstrainedStanEval;

    impl LocalOracle for MockConstrainedStanOracle {
        fn descriptor(&self) -> OracleDescriptor {
            OracleDescriptor {
                name: "MockConstrainedStan".to_owned(),
                dim: 2,
                kind: OracleKind::Density(DensitySemantics::unnormalized_lebesgue()),
                affinity: ExecutionAffinity::ConcurrentWorkers,
                capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD,
                grad_source: None,
                hessian_source: None,
                param_names: vec!["x0".to_owned(), "x1".to_owned()],
            }
        }
    }

    impl DensityOracle for MockConstrainedStanOracle {
        type Evaluator<'a> = MockConstrainedStanEval;
        fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError> {
            Ok(MockConstrainedStanEval)
        }
    }

    impl SyncOracle for MockConstrainedStanOracle {
        type WorkerEvaluator = MockConstrainedStanEval;
        fn spawn_worker_evaluator(&self) -> Result<Self::WorkerEvaluator, OracleError> {
            Ok(MockConstrainedStanEval)
        }
    }

    impl DensityEvaluator for MockConstrainedStanEval {
        fn dim(&self) -> usize {
            2
        }

        fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
            if theta.len() != 2 {
                return Err(OracleError::DimensionMismatch {
                    expected: 2,
                    actual: theta.len(),
                });
            }
            if theta[0].to_bits() == 999.0_f64.to_bits() {
                return Err(OracleError::BackendFailure {
                    message: "fatal backend crash".to_owned(),
                });
            }
            if theta[0].to_bits() == 998.0_f64.to_bits() {
                return Err(OracleError::Cancelled);
            }
            if theta[0].to_bits() == 997.0_f64.to_bits() {
                return Err(OracleError::WrongThread {
                    detail: "wrong thread".to_owned(),
                });
            }
            if theta[0].to_bits() == 996.0_f64.to_bits() {
                return Err(OracleError::NonFiniteOutput {
                    detail: "nan".to_owned(),
                });
            }
            if theta[0].abs() > 3.0 || theta[1].abs() > 3.0 {
                return Err(OracleError::DomainError {
                    message: "Stan reject(): outside constrained box".to_owned(),
                });
            }
            let d0 = theta[0] - 0.6;
            let d1 = theta[1] + 0.4;
            Ok(EvalOutcome::Finite(-0.5 * (d0 * d0 + d1 * d1) / 0.25))
        }
    }

    impl GradEvaluator for MockConstrainedStanEval {
        fn log_density_grad(
            &mut self,
            theta: &[f64],
            grad_out: &mut [f64],
        ) -> Result<EvalOutcome<f64>, OracleError> {
            let outcome = self.log_density(theta)?;
            if matches!(outcome, EvalOutcome::Finite(_)) {
                grad_out[0] = -(theta[0] - 0.6) / 0.25;
                grad_out[1] = -(theta[1] + 0.4) / 0.25;
            }
            Ok(outcome)
        }
    }

    let adapted = StanDomainAdapter::new(MockConstrainedStanOracle);
    let mut eval = adapted.acquire_evaluator().expect("evaluator");
    let mut grad = [0.0; 2];

    // 1. DomainError outside support translates to Ok(EvalOutcome::OutsideSupport).
    assert_eq!(
        eval.log_density(&[4.0, 0.0]).expect("domain mapped"),
        EvalOutcome::OutsideSupport
    );
    assert_eq!(
        eval.log_density_grad(&[0.0, -4.0], &mut grad)
            .expect("grad domain mapped"),
        EvalOutcome::OutsideSupport
    );

    // 2. Fatal errors MUST still propagate untouched.
    assert!(matches!(
        eval.log_density(&[999.0, 0.0]),
        Err(OracleError::BackendFailure { .. })
    ));
    assert!(matches!(
        eval.log_density(&[998.0, 0.0]),
        Err(OracleError::Cancelled)
    ));
    assert!(matches!(
        eval.log_density(&[997.0, 0.0]),
        Err(OracleError::WrongThread { .. })
    ));
    assert!(matches!(
        eval.log_density(&[996.0, 0.0]),
        Err(OracleError::NonFiniteOutput { .. })
    ));
    assert!(matches!(
        eval.log_density(&[0.0]),
        Err(OracleError::DimensionMismatch {
            expected: 2,
            actual: 1
        })
    ));

    // 3. End-to-end Cascade run succeeds and recovers mean ~ [0.6, -0.4] despite DomainErrors!
    let target = SyncOracleTarget::new(adapted);
    let cfg = CascadeConfig {
        n_chains: 2,
        draws_per_chain: 160,
        seed: 2026,
        parallel_chains: false,
        ..CascadeConfig::default()
    };
    let out = run_cascade(&target, &cfg);
    assert!(
        !out.abstained,
        "cascade abstained: {:?}",
        out.abstain_reason
    );
    let n_total = (out.n_chains() * out.draws_per_chain()) as f64;
    let mut m0 = 0.0_f64;
    let mut m1 = 0.0_f64;
    for chain in &out.chains {
        for draw in chain {
            m0 += draw[0];
            m1 += draw[1];
        }
    }
    m0 /= n_total;
    m1 /= n_total;
    assert!((m0 - 0.6).abs() < 0.25, "m0={m0} far from 0.6");
    assert!((m1 - (-0.4)).abs() < 0.25, "m1={m1} far from -0.4");
}

#[test]
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
fn sbi_stateful_handle_fit_sample_twice_and_free() {
    use numenomics_ffi::{
        NumenomicsSbiModel, numenomics_sbi_auto_fit, numenomics_sbi_model_free,
        numenomics_sbi_model_sample,
    };

    let n_train = 120_usize;
    let d_y = 2_usize;
    let d_theta = 2_usize;
    let mut train_y = Vec::with_capacity(n_train * d_y);
    let mut train_th = Vec::with_capacity(n_train * d_theta);
    for i in 0..n_train {
        let t0 = ((i as f64) * 0.13).sin();
        let t1 = ((i as f64) * 0.27).cos();
        train_th.push(t0);
        train_th.push(t1);
        train_y.push(t0 + 0.1 * t1);
        train_y.push(t1 - 0.1 * t0);
    }

    let mut model: *mut NumenomicsSbiModel = ptr::null_mut();
    let mut summary: *mut c_char = ptr::null_mut();
    let mut err: *mut NumenomicsError = ptr::null_mut();

    // 1. Fit once -> frozen opaque handle
    // SAFETY: All input/output buffers match declared dimensions.
    let rc_fit = unsafe {
        numenomics_sbi_auto_fit(
            train_y.as_ptr(),
            n_train,
            d_y,
            train_th.as_ptr(),
            d_theta,
            2,
            2,
            16,
            15,
            2026,
            &raw mut model,
            &raw mut summary,
            &raw mut err,
        )
    };
    assert_eq!(rc_fit, NUMENOMICS_OK);
    assert!(err.is_null());
    assert!(!model.is_null());
    assert!(!summary.is_null());
    // SAFETY: `summary` is a valid C string allocated by numenomics-ffi.
    let fit_json: serde_json::Value =
        serde_json::from_str(unsafe { CStr::from_ptr(summary) }.to_str().expect("utf8"))
            .expect("json");
    assert!(
        fit_json["selected_model"] == "CascadeMdn" || fit_json["selected_model"] == "CascadeFlow"
    );
    // SAFETY: `summary` was allocated by numenomics-ffi.
    unsafe { numenomics_string_free(summary) };

    // 2. Sample first batch (2 eval rows, 16 draws each) with log_q
    let eval_y_1 = [0.5_f64, -0.5, -0.25, 0.75];
    let n_eval_1 = 2_usize;
    let n_samples = 16_usize;
    let mut samples_1 = vec![0.0_f64; n_eval_1 * n_samples * d_theta];
    let mut log_q_1 = vec![0.0_f64; n_eval_1 * n_samples];
    // SAFETY: `model` is valid and output buffers match declared sizes.
    let rc_s1 = unsafe {
        numenomics_sbi_model_sample(
            model,
            eval_y_1.as_ptr(),
            n_eval_1,
            n_samples,
            101,
            samples_1.as_mut_ptr(),
            log_q_1.as_mut_ptr(),
            &raw mut err,
        )
    };
    assert_eq!(rc_s1, NUMENOMICS_OK);
    assert!(err.is_null());
    assert!(samples_1.iter().all(|v| v.is_finite()));
    assert!(log_q_1.iter().all(|v| v.is_finite()));

    // 3. Sample second batch (different eval_y, null out_log_q) without retraining
    let eval_y_2 = [-0.8_f64, 0.2];
    let n_eval_2 = 1_usize;
    let mut samples_2 = vec![0.0_f64; n_eval_2 * n_samples * d_theta];
    // SAFETY: `model` is valid; `out_log_q` is intentionally null.
    let rc_s2 = unsafe {
        numenomics_sbi_model_sample(
            model,
            eval_y_2.as_ptr(),
            n_eval_2,
            n_samples,
            202,
            samples_2.as_mut_ptr(),
            ptr::null_mut(),
            &raw mut err,
        )
    };
    assert_eq!(rc_s2, NUMENOMICS_OK);
    assert!(err.is_null());
    assert!(samples_2.iter().all(|v| v.is_finite()));
    assert_ne!(samples_2, samples_1[..n_samples * d_theta]);

    // 4. Null model pointer rejected cleanly
    // SAFETY: Deliberate null-model check.
    let rc_null = unsafe {
        numenomics_sbi_model_sample(
            ptr::null(),
            eval_y_2.as_ptr(),
            1,
            4,
            1,
            samples_2.as_mut_ptr(),
            ptr::null_mut(),
            &raw mut err,
        )
    };
    assert_eq!(rc_null, NUMENOMICS_ERR_NULL_POINTER);
    read_and_free_error(err);

    // 5. Free handle (and verify null free is a safe no-op)
    // SAFETY: `model` was returned by `numenomics_sbi_auto_fit` and not yet freed.
    unsafe {
        numenomics_sbi_model_free(model);
        numenomics_sbi_model_free(ptr::null_mut());
    }
}

unsafe extern "C" fn audit_std_normal_oracle(
    theta: *const f64,
    dim: usize,
    out_lp: *mut f64,
    out_grad: *mut f64,
    _ctx: *mut c_void,
) -> c_int {
    // SAFETY: Caller passes valid `theta` and `out_grad` of length `dim`, and valid `out_lp`.
    let x = unsafe { std::slice::from_raw_parts(theta, dim) };
    // SAFETY: `out_grad` has length `dim`.
    let g = unsafe { std::slice::from_raw_parts_mut(out_grad, dim) };
    let mut sq = 0.0;
    for i in 0..dim {
        sq += x[i] * x[i];
        g[i] = -x[i];
    }
    // SAFETY: `out_lp` is valid writable.
    unsafe {
        *out_lp = -0.5 * sq;
    }
    0
}

#[test]
#[allow(clippy::too_many_lines)]
fn cascade_audit_and_stein_cv_ffi_roundtrip() {
    use numenomics_core::rng::{PhaseDomain, Substream};
    use numenomics_ffi::{
        numenomics_audit_calibrate_json, numenomics_audit_probes_json, numenomics_audit_score_json,
        numenomics_stein_cv_mean,
    };

    let n = 64_usize;
    let dim = 2_usize;
    let cfg_json = CString::new(
        r#"{"n_boot":64,"ascent_steps":15,"n_scouts":10,"n_is_per_basin":32,"seed":12345}"#,
    )
    .expect("cstr");

    // 1. Collect 6 clean probe JSON objects (mix of explicit scores and oracle-computed scores)
    let mut clean_probes: Vec<serde_json::Value> = Vec::new();
    for k in 0..6_u64 {
        let mut rng = Substream::new(1000 + k, PhaseDomain::Production, 1, 0);
        let mut draws = vec![0.0_f64; n * dim];
        rng.fill_normal_f64(&mut draws);
        let scores: Vec<f64> = draws.iter().map(|v| -v).collect();
        let mut out_json: *mut c_char = ptr::null_mut();
        let mut err: *mut NumenomicsError = ptr::null_mut();

        let (scores_ptr, oracle_opt) = if k % 2 == 0 {
            (scores.as_ptr(), None)
        } else {
            (
                ptr::null(),
                Some(
                    audit_std_normal_oracle
                        as unsafe extern "C" fn(
                            *const f64,
                            usize,
                            *mut f64,
                            *mut f64,
                            *mut c_void,
                        ) -> c_int,
                ),
            )
        };
        // SAFETY: Buffers match `(n, dim)`; `cfg_json` and out pointers are valid.
        let rc = unsafe {
            numenomics_audit_probes_json(
                draws.as_ptr(),
                scores_ptr,
                ptr::null(),
                n,
                dim,
                oracle_opt,
                ptr::null_mut(),
                cfg_json.as_ptr(),
                &raw mut out_json,
                &raw mut err,
            )
        };
        assert_eq!(rc, NUMENOMICS_OK);
        assert!(err.is_null());
        assert!(!out_json.is_null());
        // SAFETY: `out_json` is a valid C string allocated by numenomics-ffi.
        let val: serde_json::Value =
            serde_json::from_str(unsafe { CStr::from_ptr(out_json) }.to_str().expect("utf8"))
                .expect("json");
        assert!(val["weight_health"].is_f64());
        assert!(val["near_duplicates"].is_f64());
        assert!(val["ksd"].is_f64());
        assert!(val["stein_moments"].is_f64());
        assert!(val["basin_mass"].is_f64());
        clean_probes.push(val);
        // SAFETY: `out_json` was allocated by numenomics-ffi.
        unsafe { numenomics_string_free(out_json) };
    }

    // 2. Calibrate conformal threshold
    let clean_json_c = CString::new(serde_json::to_string(&clean_probes).expect("ser")).expect("c");
    let mut cal_json: *mut c_char = ptr::null_mut();
    let mut err: *mut NumenomicsError = ptr::null_mut();
    // SAFETY: Valid C string and out pointers.
    let rc_cal = unsafe {
        numenomics_audit_calibrate_json(
            clean_json_c.as_ptr(),
            0.05,
            &raw mut cal_json,
            &raw mut err,
        )
    };
    assert_eq!(rc_cal, NUMENOMICS_OK);
    assert!(err.is_null());
    assert!(!cal_json.is_null());

    // 3. Score a clean probe row -> not flagged
    let clean_one_c =
        CString::new(serde_json::to_string(&clean_probes[0]).expect("ser")).expect("c");
    let mut clean_score = f64::NAN;
    let mut clean_flagged = -1_i32;
    // SAFETY: Valid C strings and writable out pointers.
    let rc_s1 = unsafe {
        numenomics_audit_score_json(
            cal_json,
            clean_one_c.as_ptr(),
            &raw mut clean_score,
            &raw mut clean_flagged,
            &raw mut err,
        )
    };
    assert_eq!(rc_s1, NUMENOMICS_OK);
    assert!(err.is_null());
    assert!(clean_score.is_finite());
    assert_eq!(clean_flagged, 0);

    // 4. Compute probes for a badly shifted draw set -> flagged
    let mut rng_bad = Substream::new(9999, PhaseDomain::Production, 1, 0);
    let mut bad_draws = vec![0.0_f64; n * dim];
    rng_bad.fill_normal_f64(&mut bad_draws);
    for v in &mut bad_draws {
        *v += 6.0;
    }
    let bad_scores: Vec<f64> = bad_draws.iter().map(|v| -v).collect();
    let mut bad_probes_json: *mut c_char = ptr::null_mut();
    // SAFETY: Buffers match `(n, dim)`.
    let rc_bad = unsafe {
        numenomics_audit_probes_json(
            bad_draws.as_ptr(),
            bad_scores.as_ptr(),
            ptr::null(),
            n,
            dim,
            None,
            ptr::null_mut(),
            cfg_json.as_ptr(),
            &raw mut bad_probes_json,
            &raw mut err,
        )
    };
    assert_eq!(rc_bad, NUMENOMICS_OK);
    assert!(err.is_null());
    let mut bad_score = f64::NAN;
    let mut bad_flagged = -1_i32;
    // SAFETY: Valid C strings and writable out pointers.
    let rc_s2 = unsafe {
        numenomics_audit_score_json(
            cal_json,
            bad_probes_json,
            &raw mut bad_score,
            &raw mut bad_flagged,
            &raw mut err,
        )
    };
    assert_eq!(rc_s2, NUMENOMICS_OK);
    assert!(err.is_null());
    assert_eq!(
        bad_flagged, 1,
        "shifted draws should be flagged, score={bad_score}"
    );
    assert!(bad_score > clean_score);
    // SAFETY: Strings allocated by numenomics-ffi.
    unsafe {
        numenomics_string_free(bad_probes_json);
        numenomics_string_free(cal_json);
    }

    // 5. Harlequin #08 Stein Control Variates on Gaussian target (exact zero-variance mean)
    let mut rng_cv = Substream::new(2026, PhaseDomain::Production, 7, 0);
    let n_cv = 128_usize;
    let mut cv_draws = vec![0.0_f64; n_cv * dim];
    rng_cv.fill_normal_f64(&mut cv_draws);
    let cv_scores: Vec<f64> = cv_draws.iter().map(|v| -v).collect();
    let mut cv_mean = [f64::NAN; 2];
    // SAFETY: Buffers match `(n_cv, dim)`.
    let rc_cv = unsafe {
        numenomics_stein_cv_mean(
            cv_draws.as_ptr(),
            cv_scores.as_ptr(),
            ptr::null(),
            n_cv,
            dim,
            cv_mean.as_mut_ptr(),
            &raw mut err,
        )
    };
    assert_eq!(rc_cv, NUMENOMICS_OK);
    assert!(err.is_null());
    assert!(
        cv_mean[0].abs() < 1e-8 && cv_mean[1].abs() < 1e-8,
        "Gaussian Stein CV mean should be ~0, got {cv_mean:?}"
    );
}

unsafe extern "C" fn pde_quad_boundary(
    x: *const f64,
    dim: usize,
    out_val: *mut f64,
    _ctx: *mut c_void,
) -> c_int {
    // SAFETY: Caller passes `x` of length `dim` and writable `out_val`.
    let xs = unsafe { std::slice::from_raw_parts(x, dim) };
    let val = 0.5 * xs[0] * xs[0] + xs[1] * xs[1];
    // SAFETY: `out_val` is valid writable.
    unsafe {
        *out_val = val;
    }
    0
}

unsafe extern "C" fn pde_nonquad_boundary(
    x: *const f64,
    dim: usize,
    out_val: *mut f64,
    ctx: *mut c_void,
) -> c_int {
    if !ctx.is_null() {
        // SAFETY: Test passes a valid `&AtomicUsize` as `ctx`.
        let counter = unsafe { &*ctx.cast::<AtomicUsize>() };
        counter.fetch_add(1, Ordering::Relaxed);
    }
    // SAFETY: Caller passes `x` of length `dim` and writable `out_val`.
    let xs = unsafe { std::slice::from_raw_parts(x, dim) };
    let val = xs[0].sin() + xs[1].cos();
    // SAFETY: `out_val` is valid writable.
    unsafe {
        *out_val = val;
    }
    0
}

#[test]
#[allow(clippy::too_many_lines)]
fn cascade_pde_ffi_roundtrip_closed_form_and_qmc() {
    use numenomics_ffi::{
        NumenomicsPdeSolver, numenomics_pde_eval_batch, numenomics_pde_fit,
        numenomics_pde_solver_free,
    };

    let spec_json = CString::new(
        r#"{
            "kind": "hjb",
            "dim": 2,
            "domain_lo": [-2.0, -2.0],
            "domain_hi": [2.0, 2.0],
            "t_horizon": 1.0,
            "boundary_time": 1.0,
            "params": { "diffusion_coeff": 0.5, "quad_grad_coeff": 0.25 },
            "seed": 42,
            "n_qmc": 64
        }"#,
    )
    .expect("cstr");

    // 1. Quadratic terminal data -> RiccatiClosedForm, repeated batch evaluations
    let mut solver: *mut NumenomicsPdeSolver = ptr::null_mut();
    let mut summary: *mut c_char = ptr::null_mut();
    let mut err: *mut NumenomicsError = ptr::null_mut();
    // SAFETY: Valid spec, callback, and out pointers.
    let rc_fit = unsafe {
        numenomics_pde_fit(
            spec_json.as_ptr(),
            Some(pde_quad_boundary),
            ptr::null_mut(),
            &raw mut solver,
            &raw mut summary,
            &raw mut err,
        )
    };
    assert_eq!(rc_fit, NUMENOMICS_OK);
    assert!(err.is_null());
    assert!(!solver.is_null());
    assert!(!summary.is_null());
    // SAFETY: `summary` is a valid C string allocated by numenomics-ffi.
    let fit_val: serde_json::Value =
        serde_json::from_str(unsafe { CStr::from_ptr(summary) }.to_str().expect("utf8"))
            .expect("json");
    assert_eq!(fit_val["method"], "riccati_closed_form");
    // SAFETY: `summary` was allocated by numenomics-ffi.
    unsafe { numenomics_string_free(summary) };

    let xs1 = [0.5_f64, -0.5, 1.0, 0.25];
    let ts1 = [0.2_f64, 0.8];
    let mut vals1 = [0.0_f64; 2];
    // SAFETY: `solver` is valid and slices match `n_queries = 2`, `dim = 2`.
    let rc_e1 = unsafe {
        numenomics_pde_eval_batch(
            solver,
            xs1.as_ptr(),
            ts1.as_ptr(),
            2,
            vals1.as_mut_ptr(),
            &raw mut err,
        )
    };
    assert_eq!(rc_e1, NUMENOMICS_OK);
    assert!(err.is_null());
    assert!(vals1.iter().all(|v| v.is_finite()));

    // Verify exact Riccati formula at (x, t): tau = 1 - t, nu = 0.5, kappa = 0.25, eig = [1, 2]
    for (idx, &t) in ts1.iter().enumerate() {
        let tau = 1.0 - t;
        let nu = 0.5;
        let kappa = 0.25;
        let x0 = xs1[idx * 2];
        let x1 = xs1[idx * 2 + 1];
        let term = |x: f64, h: f64| {
            let a = 1.0 + 2.0 * kappa * tau * h;
            0.5 * h * x * x / a + (nu / (2.0 * kappa)) * a.ln()
        };
        let exact = term(x0, 1.0) + term(x1, 2.0);
        assert!(
            (vals1[idx] - exact).abs() < 1e-11,
            "Riccati mismatch: got {}, exact {exact}",
            vals1[idx]
        );
    }

    // Second batch on the same handle (no refitting)
    let xs2 = [0.0_f64, 0.0];
    let ts2 = [1.0_f64];
    let mut vals2 = [f64::NAN; 1];
    // SAFETY: `solver` is valid and slices match `n_queries = 1`, `dim = 2`.
    let rc_e2 = unsafe {
        numenomics_pde_eval_batch(
            solver,
            xs2.as_ptr(),
            ts2.as_ptr(),
            1,
            vals2.as_mut_ptr(),
            &raw mut err,
        )
    };
    assert_eq!(rc_e2, NUMENOMICS_OK);
    assert!(vals2[0].abs() < 1e-12);
    // SAFETY: `solver` was returned by `numenomics_pde_fit`.
    unsafe {
        numenomics_pde_solver_free(solver);
        numenomics_pde_solver_free(ptr::null_mut());
    }

    // 2. Non-quadratic terminal data -> ColeHopfQmc (calls boundary_fn during eval_batch)
    let eval_counter = AtomicUsize::new(0);
    let mut qmc_solver: *mut NumenomicsPdeSolver = ptr::null_mut();
    let mut qmc_summary: *mut c_char = ptr::null_mut();
    // SAFETY: `eval_counter` outlives `qmc_solver`.
    let rc_qmc_fit = unsafe {
        numenomics_pde_fit(
            spec_json.as_ptr(),
            Some(pde_nonquad_boundary),
            (&raw const eval_counter).cast_mut().cast::<c_void>(),
            &raw mut qmc_solver,
            &raw mut qmc_summary,
            &raw mut err,
        )
    };
    assert_eq!(rc_qmc_fit, NUMENOMICS_OK);
    assert!(err.is_null());
    // SAFETY: `qmc_summary` is a valid C string allocated by numenomics-ffi.
    let qmc_val: serde_json::Value = serde_json::from_str(
        unsafe { CStr::from_ptr(qmc_summary) }
            .to_str()
            .expect("utf8"),
    )
    .expect("json");
    assert_eq!(qmc_val["method"], "cole_hopf_qmc");
    // SAFETY: `qmc_summary` was allocated by numenomics-ffi.
    unsafe { numenomics_string_free(qmc_summary) };

    let before_eval = eval_counter.load(Ordering::Relaxed);
    let mut qmc_out = [f64::NAN; 2];
    // SAFETY: `qmc_solver` and `eval_counter` are valid.
    let rc_qmc_eval = unsafe {
        numenomics_pde_eval_batch(
            qmc_solver,
            xs1.as_ptr(),
            ts1.as_ptr(),
            2,
            qmc_out.as_mut_ptr(),
            &raw mut err,
        )
    };
    assert_eq!(rc_qmc_eval, NUMENOMICS_OK);
    assert!(err.is_null());
    assert!(qmc_out.iter().all(|v| v.is_finite()));
    assert!(
        eval_counter.load(Ordering::Relaxed) > before_eval,
        "ColeHopfQmc should invoke boundary_fn during eval_batch"
    );
    // SAFETY: `qmc_solver` was returned by `numenomics_pde_fit`.
    unsafe { numenomics_pde_solver_free(qmc_solver) };
}

unsafe extern "C" fn opt_sphere_eval(
    x: *const f64,
    dim: usize,
    out_f: *mut f64,
    _ctx: *mut c_void,
) -> c_int {
    // SAFETY: Caller passes `x` of length `dim` and writable `out_f`.
    let xs = unsafe { std::slice::from_raw_parts(x, dim) };
    let d0 = xs[0] - 0.3;
    let d1 = xs[1] + 0.4;
    // SAFETY: `out_f` is valid writable.
    unsafe {
        *out_f = d0 * d0 + d1 * d1 + 1.5;
    }
    0
}

unsafe extern "C" fn opt_sphere_grad(
    x: *const f64,
    dim: usize,
    out_f: *mut f64,
    out_grad: *mut f64,
    _ctx: *mut c_void,
) -> c_int {
    // SAFETY: Caller passes `x` and `out_grad` of length `dim`, and writable `out_f`.
    let xs = unsafe { std::slice::from_raw_parts(x, dim) };
    // SAFETY: `out_grad` has length `dim`.
    let g = unsafe { std::slice::from_raw_parts_mut(out_grad, dim) };
    let d0 = xs[0] - 0.3;
    let d1 = xs[1] + 0.4;
    g[0] = 2.0 * d0;
    g[1] = 2.0 * d1;
    // SAFETY: `out_f` is valid writable.
    unsafe {
        *out_f = d0 * d0 + d1 * d1 + 1.5;
    }
    0
}

unsafe extern "C" fn opt_sphere_interval(
    lo: *const f64,
    hi: *const f64,
    dim: usize,
    out_lo: *mut f64,
    out_hi: *mut f64,
    _ctx: *mut c_void,
) -> c_int {
    // SAFETY: Caller passes `lo` and `hi` of length `dim`, and writable `out_lo`/`out_hi`.
    let l = unsafe { std::slice::from_raw_parts(lo, dim) };
    // SAFETY: `hi` has length `dim`.
    let h = unsafe { std::slice::from_raw_parts(hi, dim) };
    let sq_bounds = |a: f64, b: f64| -> (f64, f64) {
        let lo_sq = if a <= 0.0 && 0.0 <= b {
            0.0
        } else {
            (a * a).min(b * b)
        };
        let hi_sq = (a * a).max(b * b);
        (lo_sq, hi_sq)
    };
    let (l0, h0) = sq_bounds(l[0] - 0.3, h[0] - 0.3);
    let (l1, h1) = sq_bounds(l[1] + 0.4, h[1] + 0.4);
    // SAFETY: `out_lo` and `out_hi` are valid writable.
    unsafe {
        *out_lo = l0 + l1 + 1.5;
        *out_hi = h0 + h1 + 1.5;
    }
    0
}

#[test]
fn cascade_opt_minimize_certified_interval_ffi_roundtrip() {
    use numenomics_ffi::numenomics_opt_minimize;

    let cfg = CString::new(
        r#"{
            "dim": 2,
            "lower": [-2.0, -2.0],
            "upper": [2.0, 2.0],
            "max_evals": 400,
            "max_interval_evals": 5000,
            "seed": 7,
            "target_gap": 1e-8
        }"#,
    )
    .expect("cstr");

    let mut best_x = [f64::NAN; 2];
    let mut res_json: *mut c_char = ptr::null_mut();
    let mut err: *mut NumenomicsError = ptr::null_mut();
    // SAFETY: Valid config JSON, callbacks, and writable output buffers.
    let rc = unsafe {
        numenomics_opt_minimize(
            cfg.as_ptr(),
            Some(opt_sphere_eval),
            Some(opt_sphere_grad),
            Some(opt_sphere_interval),
            ptr::null_mut(),
            best_x.as_mut_ptr(),
            &raw mut res_json,
            &raw mut err,
        )
    };
    assert_eq!(rc, NUMENOMICS_OK);
    assert!(err.is_null());
    assert!(!res_json.is_null());
    // SAFETY: `res_json` is a valid C string allocated by numenomics-ffi.
    let val: serde_json::Value =
        serde_json::from_str(unsafe { CStr::from_ptr(res_json) }.to_str().expect("utf8"))
            .expect("json");
    // SAFETY: `res_json` was allocated by numenomics-ffi.
    unsafe { numenomics_string_free(res_json) };

    assert_eq!(val["certified"], true, "expected certified result: {val}");
    assert_eq!(val["used_exact_gradient"], true);
    assert!(val["n_interval_evals"].as_u64().expect("u64") > 0);
    let best_f = val["best_f"].as_f64().expect("f64");
    let lower_bound = val["lower_bound"].as_f64().expect("f64");
    let gap = val["gap"].as_f64().expect("f64");
    assert!((best_f - 1.5).abs() < 1e-8);
    assert!(lower_bound <= 1.5 + 1e-12);
    assert!(gap <= 1e-8);
    assert!((best_x[0] - 0.3).abs() <= 1e-4);
    assert!((best_x[1] + 0.4).abs() <= 1e-4);

    // Null eval_fn rejected cleanly
    // SAFETY: Deliberate null-callback test.
    let rc_null = unsafe {
        numenomics_opt_minimize(
            cfg.as_ptr(),
            None,
            None,
            None,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            &raw mut err,
        )
    };
    assert_eq!(rc_null, NUMENOMICS_ERR_NULL_POINTER);
    read_and_free_error(err);
}

fn eval_bimodal_2d(x: &[f64], g_out: &mut [f64]) -> f64 {
    let sep = 4.0_f64;
    let d0a = x[0] + sep;
    let d0b = x[0] - sep;
    let tail = x[1] * x[1];
    let la = -0.5 * (d0a * d0a + tail);
    let lb = -0.5 * (d0b * d0b + tail);
    let m = la.max(lb);
    let lp = m + ((la - m).exp() + (lb - m).exp()).ln() - 2.0_f64.ln();
    let pa = (la - lp - 2.0_f64.ln()).exp();
    let pb = 1.0 - pa;
    g_out[0] = pa * (-d0a) + pb * (-d0b);
    g_out[1] = -x[1];
    lp
}

unsafe extern "C" fn audit_bimodal_scalar_oracle(
    theta: *const f64,
    dim: usize,
    out_lp: *mut f64,
    out_grad: *mut f64,
    ctx: *mut c_void,
) -> c_int {
    if !ctx.is_null() {
        // SAFETY: Test passes a valid `&AtomicUsize` as `ctx`.
        unsafe { &*ctx.cast::<AtomicUsize>() }.fetch_add(1, Ordering::Relaxed);
    }
    // SAFETY: Caller passes valid slices of length `dim` and writable `out_lp`.
    let x = unsafe { std::slice::from_raw_parts(theta, dim) };
    // SAFETY: `out_grad` has length `dim`.
    let g = unsafe { std::slice::from_raw_parts_mut(out_grad, dim) };
    let lp = eval_bimodal_2d(x, g);
    // SAFETY: `out_lp` is valid writable.
    unsafe {
        *out_lp = lp;
    }
    0
}

unsafe extern "C" fn audit_bimodal_batch_oracle(
    thetas: *const f64,
    n_points: usize,
    dim: usize,
    out_lps: *mut f64,
    out_grads: *mut f64,
    ctx: *mut c_void,
) -> c_int {
    if !ctx.is_null() {
        // SAFETY: Test passes a valid `&AtomicUsize` as `ctx`.
        unsafe { &*ctx.cast::<AtomicUsize>() }.fetch_add(1, Ordering::Relaxed);
    }
    // SAFETY: Caller passes valid buffers for `n_points` rows of width `dim`.
    let xs = unsafe { std::slice::from_raw_parts(thetas, n_points * dim) };
    // SAFETY: `out_lps` has length `n_points`.
    let lps = unsafe { std::slice::from_raw_parts_mut(out_lps, n_points) };
    // SAFETY: `out_grads` has length `n_points * dim`.
    let gs = unsafe { std::slice::from_raw_parts_mut(out_grads, n_points * dim) };
    for i in 0..n_points {
        lps[i] = eval_bimodal_2d(&xs[i * dim..(i + 1) * dim], &mut gs[i * dim..(i + 1) * dim]);
    }
    0
}

#[test]
#[allow(clippy::too_many_lines)]
fn cascade_audit_batch_ffi_matches_scalar_with_far_fewer_calls() {
    use numenomics_core::rng::{PhaseDomain, Substream};
    use numenomics_ffi::{numenomics_audit_probes_batch_json, numenomics_audit_probes_json};

    let n = 120_usize;
    let dim = 2_usize;
    let mut rng = Substream::new(4242, PhaseDomain::Production, 1, 0);
    let mut draws = vec![0.0_f64; n * dim];
    rng.fill_normal_f64(&mut draws);
    // Missing-mode draws (only around +4 e_0) so basin_mass is non-zero and exercises
    // ascend + merge_basins + Student-t IS.
    for i in 0..n {
        draws[i * dim] += 4.0;
    }

    let cfg_json = CString::new(
        r#"{"n_boot":64,"ascent_steps":80,"n_scouts":25,"n_is_per_basin":64,"seed":5}"#,
    )
    .expect("cstr");

    let scalar_calls = AtomicUsize::new(0);
    let mut scalar_out: *mut c_char = ptr::null_mut();
    let mut err: *mut NumenomicsError = ptr::null_mut();
    // SAFETY: Buffers and context pointer are valid for the duration of the call.
    let rc_s = unsafe {
        numenomics_audit_probes_json(
            draws.as_ptr(),
            ptr::null(),
            ptr::null(),
            n,
            dim,
            Some(audit_bimodal_scalar_oracle),
            (&raw const scalar_calls).cast_mut().cast::<c_void>(),
            cfg_json.as_ptr(),
            &raw mut scalar_out,
            &raw mut err,
        )
    };
    assert_eq!(rc_s, NUMENOMICS_OK);
    assert!(err.is_null());
    // SAFETY: `scalar_out` is a valid C string allocated by numenomics-ffi.
    let scalar_val: serde_json::Value = serde_json::from_str(
        unsafe { CStr::from_ptr(scalar_out) }
            .to_str()
            .expect("utf8"),
    )
    .expect("json");
    // SAFETY: `scalar_out` was allocated by numenomics-ffi.
    unsafe { numenomics_string_free(scalar_out) };

    let batch_calls = AtomicUsize::new(0);
    let mut batch_out: *mut c_char = ptr::null_mut();
    // SAFETY: Buffers and context pointer are valid for the duration of the call.
    let rc_b = unsafe {
        numenomics_audit_probes_batch_json(
            draws.as_ptr(),
            ptr::null(),
            ptr::null(),
            n,
            dim,
            Some(audit_bimodal_batch_oracle),
            (&raw const batch_calls).cast_mut().cast::<c_void>(),
            cfg_json.as_ptr(),
            &raw mut batch_out,
            &raw mut err,
        )
    };
    assert_eq!(rc_b, NUMENOMICS_OK);
    assert!(err.is_null());
    // SAFETY: `batch_out` is a valid C string allocated by numenomics-ffi.
    let batch_val: serde_json::Value =
        serde_json::from_str(unsafe { CStr::from_ptr(batch_out) }.to_str().expect("utf8"))
            .expect("json");
    // SAFETY: `batch_out` was allocated by numenomics-ffi.
    unsafe { numenomics_string_free(batch_out) };

    for key in [
        "weight_health",
        "near_duplicates",
        "ksd",
        "stein_moments",
        "basin_mass",
    ] {
        let a = scalar_val[key].as_f64().expect("scalar f64");
        let b = batch_val[key].as_f64().expect("batch f64");
        assert!(
            (a - b).abs() < 1e-12,
            "audit probe `{key}` mismatch: scalar={a}, batch={b}"
        );
    }
    assert!(
        batch_val["basin_mass"].as_f64().expect("f64") > 5.0,
        "expected strong missing-mode basin_mass, got {batch_val}"
    );
    let n_scalar = scalar_calls.load(Ordering::Relaxed);
    let n_batch = batch_calls.load(Ordering::Relaxed);
    assert!(
        n_batch * 20 < n_scalar,
        "expected >=20x fewer audit callback invocations: batch={n_batch}, scalar={n_scalar}"
    );
}

unsafe extern "C" fn pde_nonquad_boundary_batch(
    xs: *const f64,
    n_points: usize,
    dim: usize,
    out_vals: *mut f64,
    ctx: *mut c_void,
) -> c_int {
    if !ctx.is_null() {
        // SAFETY: Test passes a valid `&AtomicUsize` as `ctx`.
        unsafe { &*ctx.cast::<AtomicUsize>() }.fetch_add(1, Ordering::Relaxed);
    }
    // SAFETY: Caller passes valid buffers of size `n_points * dim` and `n_points`.
    let x_slice = unsafe { std::slice::from_raw_parts(xs, n_points * dim) };
    // SAFETY: `out_vals` has length `n_points`.
    let out = unsafe { std::slice::from_raw_parts_mut(out_vals, n_points) };
    for i in 0..n_points {
        let row = &x_slice[i * dim..(i + 1) * dim];
        out[i] = row[0].sin() + row[1].cos();
    }
    0
}

unsafe extern "C" fn pde_kinked_ridge_scalar(
    x: *const f64,
    dim: usize,
    out_val: *mut f64,
    ctx: *mut c_void,
) -> c_int {
    if !ctx.is_null() {
        // SAFETY: Test passes a valid `&AtomicUsize` as `ctx`.
        unsafe { &*ctx.cast::<AtomicUsize>() }.fetch_add(1, Ordering::Relaxed);
    }
    // SAFETY: Caller passes valid `x` of length `dim` and writable `out_val`.
    let row = unsafe { std::slice::from_raw_parts(x, dim) };
    let val = (0.5 * row[0] - 0.3 * row[1] + 0.2 * row[2] - 0.1).max(0.0);
    // SAFETY: `out_val` is writable.
    unsafe {
        *out_val = val;
    }
    0
}

unsafe extern "C" fn pde_kinked_ridge_batch(
    xs: *const f64,
    n_points: usize,
    dim: usize,
    out_vals: *mut f64,
    ctx: *mut c_void,
) -> c_int {
    if !ctx.is_null() {
        // SAFETY: Test passes a valid `&AtomicUsize` as `ctx`.
        unsafe { &*ctx.cast::<AtomicUsize>() }.fetch_add(1, Ordering::Relaxed);
    }
    // SAFETY: Caller passes valid buffers of size `n_points * dim` and `n_points`.
    let x_slice = unsafe { std::slice::from_raw_parts(xs, n_points * dim) };
    // SAFETY: `out_vals` has length `n_points`.
    let out = unsafe { std::slice::from_raw_parts_mut(out_vals, n_points) };
    for i in 0..n_points {
        let row = &x_slice[i * dim..(i + 1) * dim];
        out[i] = (0.5 * row[0] - 0.3 * row[1] + 0.2 * row[2] - 0.1).max(0.0);
    }
    0
}

#[test]
#[allow(clippy::too_many_lines)]
fn cascade_pde_batch_ffi_matches_scalar_with_far_fewer_calls() {
    use numenomics_ffi::{
        NumenomicsPdeSolver, numenomics_pde_eval_batch, numenomics_pde_fit,
        numenomics_pde_fit_batch, numenomics_pde_solver_free,
    };

    // 1. Non-quadratic HJB (ColeHopfQmc): fit + eval_batch
    let hjb_spec = CString::new(
        r#"{
            "kind": "hjb",
            "dim": 2,
            "domain_lo": [-2.0, -2.0],
            "domain_hi": [2.0, 2.0],
            "t_horizon": 1.0,
            "boundary_time": 1.0,
            "params": { "diffusion_coeff": 0.5, "quad_grad_coeff": 0.25 },
            "seed": 42,
            "n_qmc": 64
        }"#,
    )
    .expect("cstr");

    let scalar_calls = AtomicUsize::new(0);
    let batch_calls = AtomicUsize::new(0);
    let mut s_solver: *mut NumenomicsPdeSolver = ptr::null_mut();
    let mut b_solver: *mut NumenomicsPdeSolver = ptr::null_mut();
    let mut err: *mut NumenomicsError = ptr::null_mut();

    // SAFETY: Valid spec, callbacks, contexts, and out pointers.
    unsafe {
        assert_eq!(
            numenomics_pde_fit(
                hjb_spec.as_ptr(),
                Some(pde_nonquad_boundary),
                (&raw const scalar_calls).cast_mut().cast::<c_void>(),
                &raw mut s_solver,
                ptr::null_mut(),
                &raw mut err,
            ),
            NUMENOMICS_OK
        );
        assert!(err.is_null());
        assert_eq!(
            numenomics_pde_fit_batch(
                hjb_spec.as_ptr(),
                Some(pde_nonquad_boundary_batch),
                (&raw const batch_calls).cast_mut().cast::<c_void>(),
                &raw mut b_solver,
                ptr::null_mut(),
                &raw mut err,
            ),
            NUMENOMICS_OK
        );
        assert!(err.is_null());
    }
    assert_eq!(
        batch_calls.load(Ordering::Relaxed),
        1,
        "quadratic probe should take 1 batch call"
    );

    let xs = [0.5_f64, -0.5, 1.0, 0.25, -0.75, 0.4];
    let ts = [0.2_f64, 0.8, 0.5];
    let mut s_vals = [0.0_f64; 3];
    let mut b_vals = [0.0_f64; 3];
    // SAFETY: Solvers and slices are valid.
    unsafe {
        assert_eq!(
            numenomics_pde_eval_batch(
                s_solver,
                xs.as_ptr(),
                ts.as_ptr(),
                3,
                s_vals.as_mut_ptr(),
                &raw mut err,
            ),
            NUMENOMICS_OK
        );
        assert_eq!(
            numenomics_pde_eval_batch(
                b_solver,
                xs.as_ptr(),
                ts.as_ptr(),
                3,
                b_vals.as_mut_ptr(),
                &raw mut err,
            ),
            NUMENOMICS_OK
        );
        numenomics_pde_solver_free(s_solver);
        numenomics_pde_solver_free(b_solver);
    }
    for i in 0..3 {
        assert!(
            (s_vals[i] - b_vals[i]).abs() < 1e-13,
            "HJB QMC mismatch at {i}: scalar={}, batch={}",
            s_vals[i],
            b_vals[i]
        );
    }
    assert_eq!(
        batch_calls.load(Ordering::Relaxed),
        4,
        "expected 1 fit + 3 query batch calls"
    );
    assert!(
        scalar_calls.load(Ordering::Relaxed) > 400,
        "expected >400 scalar calls, got {}",
        scalar_calls.load(Ordering::Relaxed)
    );

    // 2. Black-Scholes kinked ridge (RidgeCellExact: 8001-point tabulation in 1 batch call!)
    let bs_spec = CString::new(
        r#"{
            "kind": "black_scholes",
            "dim": 3,
            "domain_lo": [-2.0, -2.0, -2.0],
            "domain_hi": [2.0, 2.0, 2.0],
            "t_horizon": 1.0,
            "boundary_time": 1.0,
            "params": {
                "r": 0.05,
                "drift": [0.1, 0.05, 0.0],
                "cov": [0.3, 0.05, 0.0, 0.05, 0.2, 0.04, 0.0, 0.04, 0.25]
            },
            "seed": 42,
            "n_qmc": 64
        }"#,
    )
    .expect("cstr");

    let bs_scalar_calls = AtomicUsize::new(0);
    let bs_batch_calls = AtomicUsize::new(0);
    let mut bs_scalar_solver: *mut NumenomicsPdeSolver = ptr::null_mut();
    let mut bs_batch_solver: *mut NumenomicsPdeSolver = ptr::null_mut();
    let mut bs_summary: *mut c_char = ptr::null_mut();

    // SAFETY: Valid spec, callbacks, contexts, and out pointers.
    unsafe {
        assert_eq!(
            numenomics_pde_fit(
                bs_spec.as_ptr(),
                Some(pde_kinked_ridge_scalar),
                (&raw const bs_scalar_calls).cast_mut().cast::<c_void>(),
                &raw mut bs_scalar_solver,
                ptr::null_mut(),
                &raw mut err,
            ),
            NUMENOMICS_OK
        );
        assert_eq!(
            numenomics_pde_fit_batch(
                bs_spec.as_ptr(),
                Some(pde_kinked_ridge_batch),
                (&raw const bs_batch_calls).cast_mut().cast::<c_void>(),
                &raw mut bs_batch_solver,
                &raw mut bs_summary,
                &raw mut err,
            ),
            NUMENOMICS_OK
        );
        assert!(err.is_null());
    }
    // SAFETY: `bs_summary` is a valid C string allocated by numenomics-ffi.
    let bs_val: serde_json::Value = serde_json::from_str(
        unsafe { CStr::from_ptr(bs_summary) }
            .to_str()
            .expect("utf8"),
    )
    .expect("json");
    assert_eq!(bs_val["method"], "ridge_cell_exact");
    // SAFETY: `bs_summary` was allocated by numenomics-ffi.
    unsafe { numenomics_string_free(bs_summary) };

    let bs_points = [0.2_f64, -0.4, 0.6, -0.5, 0.3, -0.1];
    let bs_times = [0.25_f64, 0.75];
    let mut bs_scalar_vals = [0.0_f64; 2];
    let mut bs_batch_vals = [0.0_f64; 2];
    // SAFETY: Solvers and slices are valid.
    unsafe {
        assert_eq!(
            numenomics_pde_eval_batch(
                bs_scalar_solver,
                bs_points.as_ptr(),
                bs_times.as_ptr(),
                2,
                bs_scalar_vals.as_mut_ptr(),
                &raw mut err,
            ),
            NUMENOMICS_OK
        );
        assert_eq!(
            numenomics_pde_eval_batch(
                bs_batch_solver,
                bs_points.as_ptr(),
                bs_times.as_ptr(),
                2,
                bs_batch_vals.as_mut_ptr(),
                &raw mut err,
            ),
            NUMENOMICS_OK
        );
        numenomics_pde_solver_free(bs_scalar_solver);
        numenomics_pde_solver_free(bs_batch_solver);
    }
    for i in 0..2 {
        assert!(
            (bs_scalar_vals[i] - bs_batch_vals[i]).abs() < 1e-13,
            "BS ridge mismatch at {i}: scalar={}, batch={}",
            bs_scalar_vals[i],
            bs_batch_vals[i]
        );
    }
    let n_bs_scalar = bs_scalar_calls.load(Ordering::Relaxed);
    let n_bs_batch = bs_batch_calls.load(Ordering::Relaxed);
    assert!(
        n_bs_batch <= 12 && n_bs_scalar > 8000,
        "expected <=12 batch calls vs >8000 scalar calls: batch={n_bs_batch}, scalar={n_bs_scalar}"
    );
}

#[test]
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
fn audit_oracle_callback_fatal_error_propagates_non_zero_status() {
    use numenomics_ffi::{
        NUMENOMICS_ERR_ORACLE_EVAL, numenomics_audit_probes_batch_json,
        numenomics_audit_probes_json, numenomics_error_free,
    };

    unsafe extern "C" fn fail_scalar_oracle(
        _theta: *const f64,
        _dim: usize,
        _out_lp: *mut f64,
        _out_grad: *mut f64,
        _ctx: *mut c_void,
    ) -> c_int {
        -2
    }

    unsafe extern "C" fn fail_batch_oracle(
        _thetas: *const f64,
        _n_points: usize,
        _dim: usize,
        _out_lps: *mut f64,
        _out_grads: *mut f64,
        _ctx: *mut c_void,
    ) -> c_int {
        -2
    }

    let dim = 2_usize;
    let n = 16_usize;
    let draws: Vec<f64> = (0..n * dim).map(|i| (i as f64) * 0.05 - 0.5).collect();
    let scores: Vec<f64> = draws.iter().map(|v| -v).collect();
    let cfg_json = CString::new(r#"{"seed":42,"basin_n_restarts":4,"basin_n_steps":4}"#).unwrap();

    // 1. Batch score acquisition failure (scores == null) -> non-zero FFI error
    let mut out_json: *mut c_char = ptr::null_mut();
    let mut err: *mut NumenomicsError = ptr::null_mut();
    // SAFETY: Buffers and out pointers are valid for `(n, dim)`.
    let rc = unsafe {
        numenomics_audit_probes_batch_json(
            draws.as_ptr(),
            ptr::null(),
            ptr::null(),
            n,
            dim,
            Some(fail_batch_oracle),
            ptr::null_mut(),
            cfg_json.as_ptr(),
            &raw mut out_json,
            &raw mut err,
        )
    };
    assert_eq!(rc, NUMENOMICS_ERR_ORACLE_EVAL);
    assert!(out_json.is_null());
    assert!(!err.is_null());
    // SAFETY: `err` was allocated by numenomics-ffi.
    unsafe { numenomics_error_free(err) };

    // 2. Batch basin census failure (scores provided, oracle fails during census) -> non-zero FFI error
    err = ptr::null_mut();
    // SAFETY: Buffers and out pointers are valid for `(n, dim)`.
    let rc2 = unsafe {
        numenomics_audit_probes_batch_json(
            draws.as_ptr(),
            scores.as_ptr(),
            ptr::null(),
            n,
            dim,
            Some(fail_batch_oracle),
            ptr::null_mut(),
            cfg_json.as_ptr(),
            &raw mut out_json,
            &raw mut err,
        )
    };
    assert_eq!(rc2, NUMENOMICS_ERR_ORACLE_EVAL);
    assert!(out_json.is_null());
    assert!(!err.is_null());
    // SAFETY: `err` was allocated by numenomics-ffi.
    unsafe { numenomics_error_free(err) };

    // 3. Scalar score acquisition failure -> non-zero FFI error
    err = ptr::null_mut();
    // SAFETY: Buffers and out pointers are valid for `(n, dim)`.
    let rc3 = unsafe {
        numenomics_audit_probes_json(
            draws.as_ptr(),
            ptr::null(),
            ptr::null(),
            n,
            dim,
            Some(fail_scalar_oracle),
            ptr::null_mut(),
            cfg_json.as_ptr(),
            &raw mut out_json,
            &raw mut err,
        )
    };
    assert_eq!(rc3, NUMENOMICS_ERR_ORACLE_EVAL);
    assert!(out_json.is_null());
    assert!(!err.is_null());
    // SAFETY: `err` was allocated by numenomics-ffi.
    unsafe { numenomics_error_free(err) };

    // 4. Scalar basin census failure -> non-zero FFI error
    err = ptr::null_mut();
    // SAFETY: Buffers and out pointers are valid for `(n, dim)`.
    let rc4 = unsafe {
        numenomics_audit_probes_json(
            draws.as_ptr(),
            scores.as_ptr(),
            ptr::null(),
            n,
            dim,
            Some(fail_scalar_oracle),
            ptr::null_mut(),
            cfg_json.as_ptr(),
            &raw mut out_json,
            &raw mut err,
        )
    };
    assert_eq!(rc4, NUMENOMICS_ERR_ORACLE_EVAL);
    assert!(out_json.is_null());
    assert!(!err.is_null());
    // SAFETY: `err` was allocated by numenomics-ffi.
    unsafe { numenomics_error_free(err) };
}

#[test]
#[allow(clippy::too_many_lines)]
fn pde_boundary_callback_error_propagates_in_fit_and_eval_batch() {
    use std::sync::atomic::{AtomicBool, Ordering};

    use numenomics_ffi::{
        NUMENOMICS_ERR_ORACLE_EVAL, NumenomicsPdeSolver, numenomics_error_free,
        numenomics_pde_eval_batch, numenomics_pde_fit, numenomics_pde_fit_batch,
        numenomics_pde_solver_free,
    };

    unsafe extern "C" fn always_fail_scalar(
        _x: *const f64,
        _dim: usize,
        _out: *mut f64,
        _ctx: *mut c_void,
    ) -> c_int {
        -1
    }

    unsafe extern "C" fn always_fail_batch(
        _xs: *const f64,
        _n_points: usize,
        _dim: usize,
        _out: *mut f64,
        _ctx: *mut c_void,
    ) -> c_int {
        -1
    }

    unsafe extern "C" fn fail_on_flag_batch(
        xs: *const f64,
        n_points: usize,
        dim: usize,
        out: *mut f64,
        ctx: *mut c_void,
    ) -> c_int {
        // SAFETY: `ctx` points to the live `AtomicBool` owned by the test.
        let should_fail = unsafe { &*(ctx as *const AtomicBool) };
        if should_fail.load(Ordering::Relaxed) {
            return -2;
        }
        // SAFETY: `xs` has length `n_points * dim` and `out` has length `n_points`.
        let x_slice = unsafe { std::slice::from_raw_parts(xs, n_points * dim) };
        // SAFETY: `out` is valid writable for `n_points` elements.
        let o_slice = unsafe { std::slice::from_raw_parts_mut(out, n_points) };
        for i in 0..n_points {
            let x0 = x_slice[i * dim];
            // Non-quadratic so HJB selects Cole-Hopf QMC and invokes callback during eval_batch.
            o_slice[i] = x0.sin() + 0.25 * (x0 * x0 * x0).cos();
        }
        0
    }

    let spec = CString::new(
        r#"{
            "kind":"hjb",
            "dim":2,
            "t_horizon":0.5,
            "boundary_time":0.5,
            "domain_lo":[-1.0,-1.0],
            "domain_hi":[1.0,1.0],
            "params":{"diffusion_coeff":0.5,"quad_grad_coeff":0.5},
            "n_qmc":32,
            "seed":7
        }"#,
    )
    .unwrap();

    // 1. Always-failing scalar callback in fit -> error, no handle published
    let mut solver: *mut NumenomicsPdeSolver = ptr::null_mut();
    let mut err: *mut NumenomicsError = ptr::null_mut();
    // SAFETY: `spec` and out pointers are valid.
    let rc_fit = unsafe {
        numenomics_pde_fit(
            spec.as_ptr(),
            Some(always_fail_scalar),
            ptr::null_mut(),
            &raw mut solver,
            ptr::null_mut(),
            &raw mut err,
        )
    };
    assert_eq!(rc_fit, NUMENOMICS_ERR_ORACLE_EVAL);
    assert!(solver.is_null());
    assert!(!err.is_null());
    // SAFETY: `err` was allocated by numenomics-ffi.
    unsafe { numenomics_error_free(err) };

    // 2. Always-failing batch callback in fit_batch -> error, no handle published
    err = ptr::null_mut();
    // SAFETY: `spec` and out pointers are valid.
    let rc_fit_b = unsafe {
        numenomics_pde_fit_batch(
            spec.as_ptr(),
            Some(always_fail_batch),
            ptr::null_mut(),
            &raw mut solver,
            ptr::null_mut(),
            &raw mut err,
        )
    };
    assert_eq!(rc_fit_b, NUMENOMICS_ERR_ORACLE_EVAL);
    assert!(solver.is_null());
    assert!(!err.is_null());
    // SAFETY: `err` was allocated by numenomics-ffi.
    unsafe { numenomics_error_free(err) };

    // 3. Succeeds during fit_batch, fails during eval_batch -> error, never NUMENOMICS_OK with NaN
    let fail_flag = AtomicBool::new(false);
    err = ptr::null_mut();
    // SAFETY: `spec`, `fail_flag`, and out pointers remain valid through solver free.
    let rc_ok = unsafe {
        numenomics_pde_fit_batch(
            spec.as_ptr(),
            Some(fail_on_flag_batch),
            (&raw const fail_flag).cast_mut().cast::<c_void>(),
            &raw mut solver,
            ptr::null_mut(),
            &raw mut err,
        )
    };
    assert_eq!(rc_ok, NUMENOMICS_OK);
    assert!(!solver.is_null());

    fail_flag.store(true, Ordering::Relaxed);
    let qx = [0.1_f64, -0.2];
    let qt = [0.25_f64];
    let mut out_val = [0.0_f64; 1];
    // SAFETY: `solver` and query buffers are valid.
    let rc_eval = unsafe {
        numenomics_pde_eval_batch(
            solver,
            qx.as_ptr(),
            qt.as_ptr(),
            1,
            out_val.as_mut_ptr(),
            &raw mut err,
        )
    };
    assert_eq!(rc_eval, NUMENOMICS_ERR_ORACLE_EVAL);
    assert!(!err.is_null());
    // SAFETY: `err` and `solver` were allocated by numenomics-ffi.
    unsafe {
        numenomics_error_free(err);
        numenomics_pde_solver_free(solver);
    }
}

#[test]
fn ffi_run_mams_and_cascade_mams_flag() {
    use numenomics_ffi::{
        NUMENOMICS_CASCADE_FLAG_MAMS, numenomics_run_cascade, numenomics_run_mams,
    };

    let mut ctx = ForeignGaussianCtx::new([1.5, -0.75]);
    let vtable = make_valid_vtable(&mut ctx, NUMENOMICS_AFFINITY_CONCURRENT_WORKERS);
    let mut oracle: *mut NumenomicsOracle = ptr::null_mut();
    let mut err: *mut NumenomicsError = ptr::null_mut();

    // SAFETY: `vtable`, `oracle`, and `err` are valid stack pointers.
    let rc_reg =
        unsafe { numenomics_oracle_register(&raw const vtable, &raw mut oracle, &raw mut err) };
    assert_eq!(rc_reg, NUMENOMICS_OK);
    assert!(!oracle.is_null());

    // 1. Direct `numenomics_run_mams`
    let mut res_mams: *mut NumenomicsResult = ptr::null_mut();
    let mut summary_mams: *mut c_char = ptr::null_mut();
    // SAFETY: `oracle` is valid and all out pointers are writable.
    let rc_mams = unsafe {
        numenomics_run_mams(
            oracle,
            2,
            150,
            200,
            2026_1207,
            &raw mut res_mams,
            &raw mut summary_mams,
            &raw mut err,
        )
    };
    assert_eq!(rc_mams, NUMENOMICS_OK);
    assert!(!res_mams.is_null());
    assert!(!summary_mams.is_null());
    // SAFETY: `summary_mams` is a NUL-terminated string allocated by numenomics-ffi.
    let mams_json = unsafe { CStr::from_ptr(summary_mams).to_string_lossy().into_owned() };
    assert!(
        mams_json.contains("\"method\":\"MAMS\""),
        "summary={mams_json}"
    );
    // SAFETY: Free pointers allocated by numenomics-ffi.
    unsafe {
        numenomics_string_free(summary_mams);
        numenomics_result_free(res_mams);
    }

    // 2. `numenomics_run_cascade` with `NUMENOMICS_CASCADE_FLAG_MAMS`
    let mut res_casc: *mut NumenomicsResult = ptr::null_mut();
    let mut summary_casc: *mut c_char = ptr::null_mut();
    // SAFETY: `oracle` is valid and all out pointers are writable.
    let rc_casc = unsafe {
        numenomics_run_cascade(
            oracle,
            2,
            150,
            200,
            0,
            2026_1208,
            NUMENOMICS_CASCADE_FLAG_MAMS,
            &raw mut res_casc,
            &raw mut summary_casc,
            &raw mut err,
        )
    };
    assert_eq!(rc_casc, NUMENOMICS_OK);
    assert!(!res_casc.is_null());
    assert!(!summary_casc.is_null());
    // SAFETY: `summary_casc` is a NUL-terminated string allocated by numenomics-ffi.
    let casc_json = unsafe { CStr::from_ptr(summary_casc).to_string_lossy().into_owned() };
    assert!(
        casc_json.contains("\"route\":\"MicrocanonicalMams\""),
        "cascade summary={casc_json}"
    );
    // SAFETY: Free pointers allocated by numenomics-ffi.
    unsafe {
        numenomics_string_free(summary_casc);
        numenomics_result_free(res_casc);
        numenomics_oracle_free(oracle, &raw mut err);
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn c11_header_mams_abi_and_live_c_call_smoke() {
    use std::path::PathBuf;
    use std::process::Command;

    struct TmpDirGuard(PathBuf);
    impl Drop for TmpDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let include_dir = manifest_dir.join("include");
    let c_src = r#"
#include <stdio.h>
#include <string.h>
#include "numenomics.h"

static int std_gauss_2d_lp(
    void *ctx, const double *theta, size_t dim, double *out_lp,
    uint8_t *err_buf, size_t err_buf_len, size_t *err_written
) {
    (void)ctx; (void)err_buf; (void)err_buf_len; (void)err_written;
    double s = 0.0;
    for (size_t i = 0; i < dim; ++i) s += theta[i] * theta[i];
    *out_lp = -0.5 * s;
    return NUMENOMICS_EVAL_OK;
}

static int std_gauss_2d_lpg(
    void *ctx, const double *theta, size_t dim, double *out_lp, double *out_grad,
    uint8_t *err_buf, size_t err_buf_len, size_t *err_written
) {
    (void)ctx; (void)err_buf; (void)err_buf_len; (void)err_written;
    double s = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        s += theta[i] * theta[i];
        out_grad[i] = -theta[i];
    }
    *out_lp = -0.5 * s;
    return NUMENOMICS_EVAL_OK;
}

static int noop_retain(void *ctx) { (void)ctx; return 0; }
static void noop_release(void *ctx) { (void)ctx; }

int main(void) {
    int (*mams_fn)(
        const NumenomicsOracle *, size_t, size_t, size_t, uint64_t,
        NumenomicsResult **, char **, NumenomicsError **
    ) = &numenomics_run_mams;
    (void)mams_fn;

    int dummy_ctx = 0;
    NumenomicsOracleVTable vt;
    memset(&vt, 0, sizeof(vt));
    vt.struct_size = sizeof(vt);
    vt.abi_version = NUMENOMICS_ABI_VERSION;
    vt.affinity = NUMENOMICS_AFFINITY_CONCURRENT_WORKERS;
    vt.capabilities = NUMENOMICS_CAP_LOG_DENSITY | NUMENOMICS_CAP_GRAD;
    vt.dim = 2;
    vt.normalization = NUMENOMICS_NORM_EXACT;
    vt.reference_measure = NUMENOMICS_MEASURE_LEBESGUE;
    vt.context = &dummy_ctx;
    vt.retain_context = noop_retain;
    vt.release_context = noop_release;
    vt.log_density = std_gauss_2d_lp;
    vt.log_density_grad = std_gauss_2d_lpg;

    NumenomicsOracle *oracle = NULL;
    NumenomicsError *err = NULL;
    int rc = numenomics_oracle_register(&vt, &oracle, &err);
    if (rc != NUMENOMICS_OK || !oracle || err) return 10;

    NumenomicsResult *res = NULL;
    char *summary = NULL;
    rc = numenomics_run_mams(oracle, 2, 40, 40, 20261207ULL, &res, &summary, &err);
    if (rc != NUMENOMICS_OK || !res || !summary || err) return 20;
    if (!strstr(summary, "\"method\":\"MAMS\"")) return 21;
    numenomics_string_free(summary);
    numenomics_result_free(res);

    res = NULL;
    summary = NULL;
    rc = numenomics_run_cascade(
        oracle, 2, 40, 40, 0, 20261208ULL, NUMENOMICS_CASCADE_FLAG_MAMS,
        &res, &summary, &err
    );
    if (rc != NUMENOMICS_OK || !res || !summary || err) return 30;
    if (!strstr(summary, "\"route\":\"MicrocanonicalMams\"")) return 31;
    numenomics_string_free(summary);
    numenomics_result_free(res);

    rc = numenomics_oracle_free(oracle, &err);
    if (rc != NUMENOMICS_OK || err) return 40;
    return 0;
}
"#;

    let tmp_dir = std::env::temp_dir().join(format!("numenomics_c11_mams_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).expect("create tmp dir");
    let _guard = TmpDirGuard(tmp_dir.clone());
    let c_path = tmp_dir.join("mams_smoke.c");
    std::fs::write(&c_path, c_src).expect("write C smoke source");

    // 1. Verify strict C11 header signature compilation against numenomics.h.
    //    On Unix this is mandatory and must fail loudly if `cc` cannot be launched.
    let cc_check = Command::new("cc")
        .args(["-std=c11", "-Wall", "-Wextra", "-Werror", "-fsyntax-only"])
        .arg(format!("-I{}", include_dir.display()))
        .arg(&c_path)
        .output();
    #[cfg(unix)]
    let out = cc_check.expect("failed to launch C compiler `cc` for C11 header check");
    #[cfg(not(unix))]
    let Ok(out) = cc_check else {
        return;
    };
    assert!(
        out.status.success(),
        "C11 header signature check failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    // 2. On Unix, resolve the `numenomics_ffi` cdylib and link + execute the C11
    //    smoke program against it:
    //    - Prefer an explicit `NUMENOMICS_FFI_CDYLIB_PATH` (set in CI after a
    //      pre-build step so `cargo test` never spawns a nested `cargo build`).
    //    - Otherwise fall back to `cargo build -p numenomics-ffi --lib` while
    //      aligning `CARGO_PROFILE_DEV_*` with the active test profile so Cargo
    //      reuses already-compiled workspace `.rlib` dependencies instead of
    //      rebuilding the workspace under unoptimized `profile.dev`.
    #[cfg(unix)]
    {
        let lib_file = if let Some(env_path) =
            std::env::var_os("NUMENOMICS_FFI_CDYLIB_PATH").filter(|v| !v.is_empty())
        {
            let p = PathBuf::from(env_path);
            assert!(
                p.is_file(),
                "NUMENOMICS_FFI_CDYLIB_PATH does not point to an existing file: {}",
                p.display()
            );
            p
        } else {
            let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned());
            let mut cmd = Command::new(cargo);
            cmd.args([
                "build",
                "-p",
                "numenomics-ffi",
                "--lib",
                "--message-format=json",
            ]);
            if cfg!(not(debug_assertions)) {
                cmd.arg("--release");
            } else {
                // Mirror active test profile settings onto `profile.dev` when unset
                // so Cargo shares compiled workspace `.rlib`s with `cargo test`
                // (workspace `[profile.test]` defaults to `opt-level = 2`).
                if std::env::var_os("CARGO_PROFILE_DEV_OPT_LEVEL").is_none() {
                    let opt = std::env::var("CARGO_PROFILE_TEST_OPT_LEVEL")
                        .unwrap_or_else(|_| "2".to_owned());
                    cmd.env("CARGO_PROFILE_DEV_OPT_LEVEL", opt);
                }
                if std::env::var_os("CARGO_PROFILE_DEV_CODEGEN_UNITS").is_none()
                    && let Ok(cgu) = std::env::var("CARGO_PROFILE_TEST_CODEGEN_UNITS")
                {
                    cmd.env("CARGO_PROFILE_DEV_CODEGEN_UNITS", cgu);
                }
                if std::env::var_os("CARGO_PROFILE_DEV_DEBUG").is_none()
                    && let Ok(dbg) = std::env::var("CARGO_PROFILE_TEST_DEBUG")
                {
                    cmd.env("CARGO_PROFILE_DEV_DEBUG", dbg);
                }
            }
            let build_out = cmd
                .current_dir(&manifest_dir)
                .output()
                .expect("build numenomics-ffi cdylib");
            assert!(
                build_out.status.success(),
                "cargo build -p numenomics-ffi failed:\nstderr: {}",
                String::from_utf8_lossy(&build_out.stderr)
            );

            let cdylib_ext = if cfg!(target_os = "macos") {
                "dylib"
            } else {
                "so"
            };
            let mut found: Option<PathBuf> = None;
            for line in String::from_utf8_lossy(&build_out.stdout).lines() {
                let Ok(msg) = serde_json::from_str::<serde_json::Value>(line) else {
                    continue;
                };
                if msg.get("reason").and_then(|v| v.as_str()) != Some("compiler-artifact") {
                    continue;
                }
                let target = msg.get("target");
                let is_ffi = target.and_then(|t| t.get("name")).and_then(|v| v.as_str())
                    == Some("numenomics_ffi");
                let has_cdylib = target
                    .and_then(|t| t.get("crate_types"))
                    .and_then(|v| v.as_array())
                    .is_some_and(|arr| arr.iter().any(|x| x.as_str() == Some("cdylib")));
                if is_ffi
                    && has_cdylib
                    && let Some(filenames) = msg.get("filenames").and_then(|v| v.as_array())
                {
                    for f in filenames {
                        if let Some(s) = f.as_str() {
                            let p = PathBuf::from(s);
                            if p.extension().and_then(|e| e.to_str()) == Some(cdylib_ext) {
                                found = Some(p);
                                break;
                            }
                        }
                    }
                }
            }
            let p = found.expect("cargo compiler-artifact did not report numenomics_ffi cdylib");
            assert!(p.is_file(), "reported cdylib missing at {}", p.display());
            p
        };
        let lib_dir = lib_file.parent().expect("cdylib parent dir");
        let bin_path = tmp_dir.join("mams_smoke");
        let link = Command::new("cc")
            .args(["-std=c11", "-Wall", "-Wextra", "-Werror"])
            .arg(format!("-I{}", include_dir.display()))
            .arg(&c_path)
            .arg("-o")
            .arg(&bin_path)
            .arg(&lib_file)
            .arg(format!("-Wl,-rpath,{}", lib_dir.display()))
            .output()
            .expect("link C11 mams smoke");
        assert!(
            link.status.success(),
            "C11 link failed:\nstderr: {}",
            String::from_utf8_lossy(&link.stderr)
        );
        let run = Command::new(&bin_path)
            .output()
            .expect("run C11 mams smoke");
        assert!(
            run.status.success(),
            "C11 live MAMS FFI call failed with code {:?}:\nstderr: {}",
            run.status.code(),
            String::from_utf8_lossy(&run.stderr)
        );
    }
}

#[test]
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
fn prism_ffi_dense_sets_log_prob_and_json_roundtrip() {
    use numenomics_ffi::{
        NUMENOMICS_OK, NumenomicsError, NumenomicsPrismModel, numenomics_error_free,
        numenomics_prism_fit_dense, numenomics_prism_fit_sets, numenomics_prism_free,
        numenomics_prism_from_json, numenomics_prism_log_prob_dense,
        numenomics_prism_log_prob_sets, numenomics_prism_sample_dense,
        numenomics_prism_sample_sets, numenomics_prism_to_json, numenomics_string_free,
    };

    let cfg_json = CString::new(
        r#"{"max_epochs":12,"hidden_dim":16,"batch_size":32,"mdn_components":3,"flow_blocks":2,"cm_charts":2,"cm_residual_blocks":1}"#,
    )
    .expect("cfg cstr");

    // ------------------------------------------------------------------------
    // 1. Dense fit (with bounded + lower-bounded supports), sample, log_prob, JSON round-trip
    // ------------------------------------------------------------------------
    let n_train = 96_usize;
    let d_y = 2_usize;
    let d_theta = 2_usize;
    let mut train_y = Vec::with_capacity(n_train * d_y);
    let mut train_theta = Vec::with_capacity(n_train * d_theta);
    let mut state = 0x1234_5678_9ABC_DEF0_u64;
    let mut next_u01 = || -> f64 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        ((state >> 11) as f64) / ((1_u64 << 53) as f64)
    };
    for _ in 0..n_train {
        let t0 = 0.05 + 0.90 * next_u01(); // Bounded (0, 1)
        let t1 = 0.2 + 2.0 * next_u01(); // LowerBounded (0, +inf)
        train_theta.push(t0);
        train_theta.push(t1);
        train_y.push(t0 + 0.1 * (next_u01() - 0.5));
        train_y.push(t1 + 0.2 * (next_u01() - 0.5));
    }

    let support_kinds = [1_i32, 2_i32]; // Bounded, LowerBounded
    let support_lo = [0.0_f64, 0.0_f64];
    let support_hi = [1.0_f64, 0.0_f64];

    let mut model: *mut NumenomicsPrismModel = ptr::null_mut();
    let mut summary_json: *mut c_char = ptr::null_mut();
    let mut err: *mut NumenomicsError = ptr::null_mut();

    // SAFETY: All buffers match passed lengths and out pointers are valid.
    let rc = unsafe {
        numenomics_prism_fit_dense(
            train_y.as_ptr(),
            n_train,
            d_y,
            train_theta.as_ptr(),
            d_theta,
            support_kinds.as_ptr(),
            support_lo.as_ptr(),
            support_hi.as_ptr(),
            cfg_json.as_ptr(),
            42,
            &raw mut model,
            &raw mut summary_json,
            &raw mut err,
        )
    };
    assert_eq!(rc, NUMENOMICS_OK);
    assert!(!model.is_null());
    assert!(!summary_json.is_null());
    assert!(err.is_null());
    // SAFETY: `summary_json` is a valid C string returned by FFI.
    let sum_str = unsafe { CStr::from_ptr(summary_json) }
        .to_str()
        .expect("utf8");
    assert!(sum_str.contains("cal_energy_score"));
    // SAFETY: Free C string returned by FFI.
    unsafe { numenomics_string_free(summary_json) };

    // Sample 2 eval observations x 16 draws each.
    let eval_y = [0.4_f64, 1.1, 0.75, 1.8];
    let n_eval = 2_usize;
    let n_samples = 16_usize;
    let mut out_samples = vec![0.0_f64; n_eval * n_samples * d_theta];
    let mut out_log_q = vec![0.0_f64; n_eval * n_samples];
    let mut out_ood = vec![0.0_f64; n_eval];

    // SAFETY: Model is live and output buffers have exact required capacities.
    let rc = unsafe {
        numenomics_prism_sample_dense(
            model,
            eval_y.as_ptr(),
            n_eval,
            n_samples,
            101,
            out_samples.as_mut_ptr(),
            out_log_q.as_mut_ptr(),
            out_ood.as_mut_ptr(),
            &raw mut err,
        )
    };
    assert_eq!(rc, NUMENOMICS_OK);
    for i in 0..(n_eval * n_samples) {
        let th0 = out_samples[i * d_theta];
        let th1 = out_samples[i * d_theta + 1];
        assert!(th0 > 0.0 && th0 < 1.0, "th0 out of (0,1): {th0}");
        assert!(th1 > 0.0, "th1 out of (0,inf): {th1}");
        assert!(out_log_q[i].is_finite());
    }
    assert!(out_ood.iter().all(|v| v.is_finite() && *v >= 0.0));

    // Score the exact same sampled points via log_prob_dense -> must match out_log_q!
    let mut out_lp_check = vec![0.0_f64; n_eval * n_samples];
    // SAFETY: Buffers have exact capacities.
    let rc = unsafe {
        numenomics_prism_log_prob_dense(
            model,
            eval_y.as_ptr(),
            n_eval,
            out_samples.as_ptr(),
            n_samples,
            out_lp_check.as_mut_ptr(),
            &raw mut err,
        )
    };
    assert_eq!(rc, NUMENOMICS_OK);
    for i in 0..(n_eval * n_samples) {
        assert!(
            (out_log_q[i] - out_lp_check[i]).abs() < 1e-10,
            "log_prob mismatch at {i}: {} vs {}",
            out_log_q[i],
            out_lp_check[i]
        );
    }

    // JSON serialization round-trip preserves exact log_prob.
    let mut model_json: *mut c_char = ptr::null_mut();
    // SAFETY: `model` is live.
    let rc = unsafe { numenomics_prism_to_json(model, &raw mut model_json, &raw mut err) };
    assert_eq!(rc, NUMENOMICS_OK);
    assert!(!model_json.is_null());

    let mut model_rt: *mut NumenomicsPrismModel = ptr::null_mut();
    // SAFETY: `model_json` is a valid C string returned by `numenomics_prism_to_json`.
    let rc = unsafe { numenomics_prism_from_json(model_json, &raw mut model_rt, &raw mut err) };
    assert_eq!(rc, NUMENOMICS_OK);
    assert!(!model_rt.is_null());

    let mut out_lp_rt = vec![0.0_f64; n_eval * n_samples];
    // SAFETY: `model_rt` is live.
    let rc = unsafe {
        numenomics_prism_log_prob_dense(
            model_rt,
            eval_y.as_ptr(),
            n_eval,
            out_samples.as_ptr(),
            n_samples,
            out_lp_rt.as_mut_ptr(),
            &raw mut err,
        )
    };
    assert_eq!(rc, NUMENOMICS_OK);
    for i in 0..(n_eval * n_samples) {
        assert!((out_log_q[i] - out_lp_rt[i]).abs() < 1e-12);
    }

    // SAFETY: Free handles and JSON string.
    unsafe {
        numenomics_string_free(model_json);
        numenomics_prism_free(model_rt);
        numenomics_prism_free(model);
        numenomics_error_free(err);
    }

    // ------------------------------------------------------------------------
    // 2. Ragged ExchangeableSet fit, sample_sets, log_prob_sets
    // ------------------------------------------------------------------------
    let n_sets = 64_usize;
    let item_dim = 2_usize;
    let mut items_flat = Vec::new();
    let mut offsets = vec![0_usize];
    let mut set_thetas = Vec::with_capacity(n_sets);
    for i in 0..n_sets {
        let mu = -1.0 + 2.0 * next_u01();
        set_thetas.push(mu);
        let k = 3 + (i % 3);
        for _ in 0..k {
            items_flat.push(mu + 0.3 * (next_u01() - 0.5));
            items_flat.push(-mu + 0.3 * (next_u01() - 0.5));
        }
        offsets.push(offsets.last().copied().unwrap_or(0) + k);
    }

    let mut set_model: *mut NumenomicsPrismModel = ptr::null_mut();
    let mut set_err: *mut NumenomicsError = ptr::null_mut();
    // SAFETY: CSR buffers match passed dimensions.
    let rc = unsafe {
        numenomics_prism_fit_sets(
            1, // ExchangeableSet
            items_flat.as_ptr(),
            offsets.as_ptr(),
            n_sets,
            item_dim,
            set_thetas.as_ptr(),
            1,
            ptr::null(),
            ptr::null(),
            ptr::null(),
            cfg_json.as_ptr(),
            77,
            &raw mut set_model,
            ptr::null_mut(),
            &raw mut set_err,
        )
    };
    assert_eq!(rc, NUMENOMICS_OK);
    assert!(!set_model.is_null());

    let eval_items = [0.2_f64, -0.2, 0.3, -0.3, 0.1, -0.1, -0.5, 0.5, -0.4, 0.4];
    let eval_offsets = [0_usize, 3, 5];
    let mut set_samples = vec![0.0_f64; 2 * 8];
    let mut set_lqs = vec![0.0_f64; 2 * 8];
    let mut set_ood = vec![0.0_f64; 2];
    // SAFETY: Live model and properly sized buffers.
    let rc = unsafe {
        numenomics_prism_sample_sets(
            set_model,
            eval_items.as_ptr(),
            eval_offsets.as_ptr(),
            2,
            8,
            99,
            set_samples.as_mut_ptr(),
            set_lqs.as_mut_ptr(),
            set_ood.as_mut_ptr(),
            &raw mut set_err,
        )
    };
    assert_eq!(rc, NUMENOMICS_OK);

    let mut set_lqs_check = vec![0.0_f64; 2 * 8];
    // SAFETY: Live model and properly sized buffers.
    let rc = unsafe {
        numenomics_prism_log_prob_sets(
            set_model,
            eval_items.as_ptr(),
            eval_offsets.as_ptr(),
            2,
            set_samples.as_ptr(),
            8,
            set_lqs_check.as_mut_ptr(),
            &raw mut set_err,
        )
    };
    assert_eq!(rc, NUMENOMICS_OK);
    for i in 0..16 {
        assert!((set_lqs[i] - set_lqs_check[i]).abs() < 1e-10);
    }

    // SAFETY: Free handle and error pointer.
    unsafe {
        numenomics_prism_free(set_model);
        numenomics_error_free(set_err);
    }
}

#[test]
fn weighted_particles_strided_zero_copy_edge_cases() {
    use numenomics_ffi::buffer_view_from_arc;
    use std::sync::Arc;

    // 1. Empty buffer edge case (n_particles = 0)
    let empty_arc: Arc<[f64]> = Arc::from([]);
    let mut empty_view = buffer_view_from_arc(Arc::clone(&empty_arc), [0, 1, 3], [3, 3, 1]);
    assert_eq!(empty_view.shape, [0, 1, 3]);
    assert_eq!(empty_view.strides, [3, 3, 1]);
    assert_eq!(Arc::strong_count(&empty_arc), 2);
    // SAFETY: `empty_view` was created by `buffer_view_from_arc`.
    unsafe {
        numenomics_buffer_view_release(&raw mut empty_view);
        // Double release must be a safe no-op.
        numenomics_buffer_view_release(&raw mut empty_view);
    }
    assert_eq!(Arc::strong_count(&empty_arc), 1);

    // 2. Single-parameter (`n_params = 1`) strided view check
    let mut ctx1 = ForeignGaussianCtx::new([0.0, 0.0]);
    let mut vt1 = make_valid_vtable(&mut ctx1, NUMENOMICS_AFFINITY_CALLER_THREAD_ONLY);
    vt1.dim = 1;
    let mut oracle1: *mut NumenomicsOracle = ptr::null_mut();
    let mut err: *mut NumenomicsError = ptr::null_mut();
    // SAFETY: Valid 1D oracle registration pointers.
    let reg_rc =
        unsafe { numenomics_oracle_register(&raw const vt1, &raw mut oracle1, &raw mut err) };
    assert_eq!(reg_rc, NUMENOMICS_OK);
    let mut res1: *mut NumenomicsResult = ptr::null_mut();
    // SAFETY: Valid 1D importance sampling call.
    let run_rc = unsafe { numenomics_run_importance(oracle1, 10, 7, &raw mut res1, &raw mut err) };
    assert_eq!(run_rc, NUMENOMICS_OK);
    let mut v1d = NumenomicsBufferView {
        ptr: ptr::null(),
        shape: [0; 3],
        strides: [0; 3],
        owner: ptr::null_mut(),
        release: None,
    };
    // SAFETY: Valid result and view pointer.
    let view_rc = unsafe { numenomics_result_draws_view(res1, &raw mut v1d, &raw mut err) };
    assert_eq!(view_rc, NUMENOMICS_OK);
    assert_eq!(v1d.shape, [10, 1, 1]);
    assert_eq!(v1d.strides, [1, 1, 1]);
    // SAFETY: Cleanup handles.
    unsafe {
        numenomics_buffer_view_release(&raw mut v1d);
        numenomics_result_free(res1);
        assert_eq!(numenomics_oracle_free(oracle1, &raw mut err), NUMENOMICS_OK);
    }
}

#[test]
fn weighted_particles_strided_zero_copy_view_and_refcount_safety() {
    use numenomics_ffi::numenomics_result_weights_view;

    let mut ctx = ForeignGaussianCtx::new([1.25, -0.75]);
    let vtable = make_valid_vtable(&mut ctx, NUMENOMICS_AFFINITY_CALLER_THREAD_ONLY);
    let mut oracle: *mut NumenomicsOracle = ptr::null_mut();
    let mut err: *mut NumenomicsError = ptr::null_mut();
    // SAFETY: Valid registration pointers.
    let reg_status =
        unsafe { numenomics_oracle_register(&raw const vtable, &raw mut oracle, &raw mut err) };
    assert_eq!(reg_status, NUMENOMICS_OK);

    for n_particles in [1usize, 300usize] {
        let mut is_res: *mut NumenomicsResult = ptr::null_mut();
        // SAFETY: Valid importance call.
        let status = unsafe {
            numenomics_run_importance(oracle, n_particles, 123, &raw mut is_res, &raw mut err)
        };
        assert_eq!(status, NUMENOMICS_OK);
        // SAFETY: `is_res` is a valid WeightedParticles handle.
        assert_eq!(unsafe { numenomics_result_draws_strong_count(is_res) }, 1);

        let zero_view = || NumenomicsBufferView {
            ptr: ptr::null(),
            shape: [0; 3],
            strides: [0; 3],
            owner: ptr::null_mut(),
            release: None,
        };
        let (mut v1, mut v2, mut wv) = (zero_view(), zero_view(), zero_view());

        // SAFETY: Export first zero-copy strided view.
        let rc1 = unsafe { numenomics_result_draws_view(is_res, &raw mut v1, &raw mut err) };
        assert_eq!(rc1, NUMENOMICS_OK);
        // SAFETY: `is_res` is valid.
        assert_eq!(unsafe { numenomics_result_draws_strong_count(is_res) }, 2);

        // SAFETY: Export second view sharing the exact same backing pointer.
        let rc2 = unsafe { numenomics_result_draws_view(is_res, &raw mut v2, &raw mut err) };
        assert_eq!(rc2, NUMENOMICS_OK);
        // SAFETY: `is_res` is valid.
        assert_eq!(unsafe { numenomics_result_draws_strong_count(is_res) }, 3);
        assert_eq!(
            v1.ptr, v2.ptr,
            "WeightedParticles draws_view must be zero-copy"
        );
        assert_eq!(v1.shape, [n_particles, 1, 2]);
        assert_eq!(v1.strides, [2, 2, 1]);
        assert_eq!(v2.strides, [2, 2, 1]);

        // SAFETY: Export weights view.
        let rcw = unsafe { numenomics_result_weights_view(is_res, &raw mut wv, &raw mut err) };
        assert_eq!(rcw, NUMENOMICS_OK);
        assert_eq!(wv.shape, [n_particles, 1, 1]);

        // Snapshot strided values before freeing result handle.
        let mut expected = Vec::with_capacity(n_particles * 2);
        for i in 0..n_particles {
            for p in 0..2 {
                let off = i * v1.strides[0] + p * v1.strides[2];
                // SAFETY: `off < n_particles * 2` is within the live view buffer.
                let val = unsafe { *v1.ptr.add(off) };
                assert!(val.is_finite());
                expected.push(val);
            }
        }

        // SAFETY: Free result handle while both views remain live via independent Arc clones.
        unsafe { numenomics_result_free(is_res) };

        let mut max_lw = f64::NEG_INFINITY;
        for i in 0..n_particles {
            // SAFETY: `i < n_particles` within live weights view.
            let lw = unsafe { *wv.ptr.add(i * wv.strides[0]) };
            if lw > max_lw {
                max_lw = lw;
            }
        }
        let (mut sum_w, mut means) = (0.0, [0.0; 2]);
        for i in 0..n_particles {
            // SAFETY: `i < n_particles` within live weights view.
            let lw = unsafe { *wv.ptr.add(i * wv.strides[0]) };
            let w = (lw - max_lw).exp();
            sum_w += w;
            for p in 0..2 {
                let off = i * v2.strides[0] + p * v2.strides[2];
                // SAFETY: `v1` and `v2` are both still live.
                let (val1, val2) = unsafe { (*v1.ptr.add(off), *v2.ptr.add(off)) };
                assert_eq!(val1.to_bits(), expected[i * 2 + p].to_bits());
                assert_eq!(val2.to_bits(), expected[i * 2 + p].to_bits());
                means[p] += w * val2;
            }
        }
        if n_particles == 300 {
            assert!((means[0] / sum_w - 1.25).abs() < 0.6);
            assert!((means[1] / sum_w - (-0.75)).abs() < 0.6);
        }

        // SAFETY: Release v1, verify v2 still reads cleanly, then release v2 and wv.
        unsafe {
            numenomics_buffer_view_release(&raw mut v1);
            let last_off = (n_particles - 1) * v2.strides[0] + v2.strides[2];
            assert_eq!(
                (*v2.ptr.add(last_off)).to_bits(),
                expected[(n_particles - 1) * 2 + 1].to_bits()
            );
            numenomics_buffer_view_release(&raw mut v2);
            numenomics_buffer_view_release(&raw mut wv);
        }
    }

    // SAFETY: Free oracle handle.
    let free_rc = unsafe { numenomics_oracle_free(oracle, &raw mut err) };
    assert_eq!(free_rc, NUMENOMICS_OK);
}

#[test]
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
fn ffi_run_cascade_v08_3d_standard_normal() {
    use numenomics_ffi::numenomics_run_cascade;

    unsafe extern "C" fn std_normal_3d_lp(
        _ctx: *mut c_void,
        theta: *const f64,
        dim: usize,
        out_lp: *mut f64,
        _err_buf: *mut u8,
        _err_buf_len: usize,
        _err_written: *mut usize,
    ) -> c_int {
        // SAFETY: `theta` points to `dim` readable doubles and `out_lp` is writable.
        let xs = unsafe { std::slice::from_raw_parts(theta, dim) };
        let sq: f64 = xs.iter().map(|&x| x * x).sum();
        // SAFETY: `out_lp` is valid.
        unsafe {
            *out_lp = -0.5 * sq;
        }
        NUMENOMICS_EVAL_OK
    }

    unsafe extern "C" fn std_normal_3d_lpg(
        _ctx: *mut c_void,
        theta: *const f64,
        dim: usize,
        out_lp: *mut f64,
        out_grad: *mut f64,
        _err_buf: *mut u8,
        _err_buf_len: usize,
        _err_written: *mut usize,
    ) -> c_int {
        // SAFETY: `theta` spans `dim` readable elements.
        let xs = unsafe { std::slice::from_raw_parts(theta, dim) };
        // SAFETY: `out_grad` spans `dim` writable elements.
        let gs = unsafe { std::slice::from_raw_parts_mut(out_grad, dim) };
        let mut sq = 0.0;
        for (i, &x) in xs.iter().enumerate() {
            sq += x * x;
            gs[i] = -x;
        }
        // SAFETY: `out_lp` is valid.
        unsafe {
            *out_lp = -0.5 * sq;
        }
        NUMENOMICS_EVAL_OK
    }

    unsafe extern "C" fn count_retain(ctx: *mut c_void) -> c_int {
        // SAFETY: `ctx` points to a live `(AtomicUsize, AtomicUsize)` for the test duration.
        let (retains, _) = unsafe { &*(ctx.cast::<(AtomicUsize, AtomicUsize)>()) };
        retains.fetch_add(1, Ordering::SeqCst);
        0
    }
    unsafe extern "C" fn count_release(ctx: *mut c_void) {
        // SAFETY: `ctx` points to a live `(AtomicUsize, AtomicUsize)` for the test duration.
        let (_, releases) = unsafe { &*(ctx.cast::<(AtomicUsize, AtomicUsize)>()) };
        releases.fetch_add(1, Ordering::SeqCst);
    }

    let mut ctx_counts = (AtomicUsize::new(0), AtomicUsize::new(0));
    let vtable = NumenomicsOracleVTable {
        struct_size: size_of::<NumenomicsOracleVTable>(),
        abi_version: NUMENOMICS_ABI_VERSION,
        affinity: NUMENOMICS_AFFINITY_CONCURRENT_WORKERS,
        capabilities: (CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD).bits(),
        dim: 3,
        normalization: NUMENOMICS_NORM_EXACT,
        reference_measure: NUMENOMICS_MEASURE_LEBESGUE,
        context: (&raw mut ctx_counts).cast::<c_void>(),
        retain_context: Some(count_retain),
        release_context: Some(count_release),
        log_density: Some(std_normal_3d_lp),
        log_density_grad: Some(std_normal_3d_lpg),
        log_density_hvp: None,
        log_density_hessian: None,
    };

    let mut oracle: *mut NumenomicsOracle = ptr::null_mut();
    let mut err: *mut NumenomicsError = ptr::null_mut();
    // SAFETY: Stack pointers are valid.
    let rc_reg =
        unsafe { numenomics_oracle_register(&raw const vtable, &raw mut oracle, &raw mut err) };
    assert_eq!(rc_reg, NUMENOMICS_OK);
    assert!(!oracle.is_null());

    let n_chains = 4_usize;
    let n_draws = 200_usize;
    let mut res: *mut NumenomicsResult = ptr::null_mut();
    let mut summary_ptr: *mut c_char = ptr::null_mut();
    // SAFETY: `oracle` is valid and all out pointers are writable.
    let rc = unsafe {
        numenomics_run_cascade(
            oracle,
            n_chains,
            100,
            n_draws,
            0,
            2026_0189,
            0,
            &raw mut res,
            &raw mut summary_ptr,
            &raw mut err,
        )
    };
    assert_eq!(rc, NUMENOMICS_OK);
    assert!(!res.is_null());
    assert!(!summary_ptr.is_null());

    // SAFETY: `summary_ptr` is a NUL-terminated UTF-8 string allocated by `numenomics_run_cascade`.
    let json_text = unsafe { CStr::from_ptr(summary_ptr).to_string_lossy().into_owned() };
    let summary: serde_json::Value = serde_json::from_str(&json_text).expect("valid summary json");
    assert_eq!(
        summary["engine"],
        serde_json::json!("cascade-0.8"),
        "summary={json_text}"
    );
    assert_eq!(
        summary["route"],
        serde_json::json!("Cascade"),
        "summary={json_text}"
    );
    assert_eq!(summary["n_chains"], serde_json::json!(n_chains));
    assert_eq!(summary["n_draws"], serde_json::json!(n_draws));
    assert!(summary["eval_count"].as_u64().unwrap_or(0) > 0);

    let mut view = NumenomicsBufferView {
        ptr: ptr::null(),
        shape: [0; 3],
        strides: [0; 3],
        owner: ptr::null_mut(),
        release: None,
    };
    // SAFETY: `res` and `view` are valid pointers.
    let rc_view = unsafe { numenomics_result_draws_view(res, &raw mut view, &raw mut err) };
    assert_eq!(rc_view, NUMENOMICS_OK);
    assert_eq!(view.shape, [n_draws, n_chains, 3]);

    let total_per_param = (n_draws * n_chains) as f64;
    for p in 0..3 {
        let mut sum = 0.0;
        let mut sum_sq = 0.0;
        for c in 0..n_chains {
            for d in 0..n_draws {
                let off = d * view.strides[0] + c * view.strides[1] + p * view.strides[2];
                // SAFETY: `off` is in-bounds of the exported `[n_draws, n_chains, 3]` view.
                let val = unsafe { *view.ptr.add(off) };
                assert!(val.is_finite());
                sum += val;
                sum_sq += val * val;
            }
        }
        let mean = sum / total_per_param;
        let sd = (sum_sq / total_per_param - mean * mean).max(0.0).sqrt();
        assert!(mean.abs() < 0.25, "param {p} mean {mean} too far from 0.0");
        assert!(
            (sd - 1.0).abs() < 0.25,
            "param {p} sd {sd} too far from 1.0"
        );
    }

    // SAFETY: Free all handles allocated by numenomics-ffi.
    unsafe {
        numenomics_buffer_view_release(&raw mut view);
        numenomics_string_free(summary_ptr);
        numenomics_result_free(res);
        assert_eq!(
            ctx_counts.1.load(Ordering::SeqCst),
            0,
            "context must stay retained until numenomics_oracle_free"
        );
        assert_eq!(numenomics_oracle_free(oracle, &raw mut err), NUMENOMICS_OK);
    }
    assert_eq!(ctx_counts.0.load(Ordering::SeqCst), 1);
    assert_eq!(
        ctx_counts.1.load(Ordering::SeqCst),
        1,
        "ConcurrentWorkers Cascade must not leak FfiContextGuard into worker TLS"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn ffi_run_cascade_v08_caller_thread_only_with_evidence() {
    use numenomics_ffi::{
        NUMENOMICS_ABI_VERSION, NUMENOMICS_AFFINITY_CALLER_THREAD_ONLY,
        NUMENOMICS_CASCADE_REQUEST_EVIDENCE, NUMENOMICS_EVAL_OK, NUMENOMICS_MEASURE_LEBESGUE,
        NUMENOMICS_NORM_EXACT, NUMENOMICS_OK, NumenomicsError, NumenomicsOracle,
        NumenomicsOracleVTable, NumenomicsResult, numenomics_oracle_free,
        numenomics_oracle_register, numenomics_result_free, numenomics_run_cascade,
        numenomics_string_free,
    };

    unsafe extern "C" fn std_normal_2d_lp(
        _ctx: *mut c_void,
        x: *const f64,
        dim: usize,
        out_lp: *mut f64,
        _err_buf: *mut u8,
        _err_buf_len: usize,
        _err_written: *mut usize,
    ) -> c_int {
        // SAFETY: Caller passes valid `x[..dim]`.
        let xs = unsafe { std::slice::from_raw_parts(x, dim) };
        let sq: f64 = xs.iter().map(|v| v * v).sum();
        // SAFETY: Caller passes writable `out_lp`.
        unsafe {
            *out_lp = -0.5 * sq;
        }
        NUMENOMICS_EVAL_OK
    }

    unsafe extern "C" fn std_normal_2d_lpg(
        _ctx: *mut c_void,
        x: *const f64,
        dim: usize,
        out_lp: *mut f64,
        out_grad: *mut f64,
        _err_buf: *mut u8,
        _err_buf_len: usize,
        _err_written: *mut usize,
    ) -> c_int {
        // SAFETY: Caller passes valid `x[..dim]`.
        let xs = unsafe { std::slice::from_raw_parts(x, dim) };
        // SAFETY: Caller passes writable `out_grad[..dim]`.
        let g = unsafe { std::slice::from_raw_parts_mut(out_grad, dim) };
        let mut sq = 0.0;
        for (xi, gi) in xs.iter().zip(g.iter_mut()) {
            sq += xi * xi;
            *gi = -*xi;
        }
        // SAFETY: Caller passes writable `out_lp`.
        unsafe {
            *out_lp = -0.5 * sq;
        }
        NUMENOMICS_EVAL_OK
    }

    unsafe extern "C" fn noop_retain(_ctx: *mut c_void) -> c_int {
        0
    }
    unsafe extern "C" fn noop_release(_ctx: *mut c_void) {}

    let mut dummy_ctx = 0_u8;
    let vtable = NumenomicsOracleVTable {
        struct_size: size_of::<NumenomicsOracleVTable>(),
        abi_version: NUMENOMICS_ABI_VERSION,
        affinity: NUMENOMICS_AFFINITY_CALLER_THREAD_ONLY,
        capabilities: (CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD).bits(),
        dim: 2,
        normalization: NUMENOMICS_NORM_EXACT,
        reference_measure: NUMENOMICS_MEASURE_LEBESGUE,
        context: (&raw mut dummy_ctx).cast::<c_void>(),
        retain_context: Some(noop_retain),
        release_context: Some(noop_release),
        log_density: Some(std_normal_2d_lp),
        log_density_grad: Some(std_normal_2d_lpg),
        log_density_hvp: None,
        log_density_hessian: None,
    };

    let mut oracle: *mut NumenomicsOracle = ptr::null_mut();
    let mut err: *mut NumenomicsError = ptr::null_mut();
    // SAFETY: Stack pointers are valid.
    let rc_reg =
        unsafe { numenomics_oracle_register(&raw const vtable, &raw mut oracle, &raw mut err) };
    assert_eq!(rc_reg, NUMENOMICS_OK);
    assert!(!oracle.is_null());

    let mut res: *mut NumenomicsResult = ptr::null_mut();
    let mut summary_ptr: *mut c_char = ptr::null_mut();
    // SAFETY: `oracle` is valid and all out pointers are writable.
    let rc = unsafe {
        numenomics_run_cascade(
            oracle,
            2,
            60,
            80,
            0,
            2026_0190,
            NUMENOMICS_CASCADE_REQUEST_EVIDENCE,
            &raw mut res,
            &raw mut summary_ptr,
            &raw mut err,
        )
    };
    assert_eq!(
        rc, NUMENOMICS_OK,
        "CallerThreadOnly + evidence must execute strictly on caller thread without WrongThread"
    );
    assert!(!res.is_null());
    assert!(!summary_ptr.is_null());

    // SAFETY: `summary_ptr` is a NUL-terminated UTF-8 string allocated by `numenomics_run_cascade`.
    let json_text = unsafe { CStr::from_ptr(summary_ptr).to_string_lossy().into_owned() };
    let summary: serde_json::Value = serde_json::from_str(&json_text).expect("valid summary json");
    assert_eq!(summary["engine"], serde_json::json!("cascade-0.8"));
    assert!(
        summary["log_evidence"].as_f64().is_some_and(f64::is_finite),
        "expected finite log_evidence in {json_text}"
    );

    // SAFETY: Free all handles allocated by numenomics-ffi.
    unsafe {
        numenomics_string_free(summary_ptr);
        numenomics_result_free(res);
        assert_eq!(numenomics_oracle_free(oracle, &raw mut err), NUMENOMICS_OK);
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn ffi_run_cascade_v08_concurrent_propagates_fatal_errors() {
    use numenomics_ffi::{
        NUMENOMICS_ABI_VERSION, NUMENOMICS_AFFINITY_CONCURRENT_WORKERS, NUMENOMICS_ERR_ORACLE_EVAL,
        NUMENOMICS_EVAL_HOST_EXCEPTION, NUMENOMICS_EVAL_INTERRUPTED, NUMENOMICS_MEASURE_LEBESGUE,
        NUMENOMICS_NORM_EXACT, NUMENOMICS_OK, NumenomicsError, NumenomicsOracle,
        NumenomicsOracleVTable, NumenomicsResult, numenomics_oracle_free,
        numenomics_oracle_register, numenomics_run_cascade,
    };

    struct FatalCtx {
        status: c_int,
        msg: &'static [u8],
        releases: AtomicUsize,
    }

    unsafe extern "C" fn fatal_lp(
        ctx: *mut c_void,
        _x: *const f64,
        _dim: usize,
        _out_lp: *mut f64,
        err_buf: *mut u8,
        err_buf_len: usize,
        err_written: *mut usize,
    ) -> c_int {
        // SAFETY: `ctx` points to a live `FatalCtx`; `err_buf` and `err_written` are valid.
        let c = unsafe { &*(ctx.cast::<FatalCtx>()) };
        let n = c.msg.len().min(err_buf_len);
        // SAFETY: `err_buf` has capacity `err_buf_len >= n`.
        unsafe {
            ptr::copy_nonoverlapping(c.msg.as_ptr(), err_buf, n);
            *err_written = n;
        }
        c.status
    }

    unsafe extern "C" fn fatal_lpg(
        ctx: *mut c_void,
        x: *const f64,
        dim: usize,
        out_lp: *mut f64,
        _out_grad: *mut f64,
        err_buf: *mut u8,
        err_buf_len: usize,
        err_written: *mut usize,
    ) -> c_int {
        // SAFETY: Forward to `fatal_lp` with identical valid pointers.
        unsafe { fatal_lp(ctx, x, dim, out_lp, err_buf, err_buf_len, err_written) }
    }

    unsafe extern "C" fn fatal_retain(_ctx: *mut c_void) -> c_int {
        0
    }

    unsafe extern "C" fn fatal_release(ctx: *mut c_void) {
        // SAFETY: `ctx` points to a live `FatalCtx`.
        let c = unsafe { &*(ctx.cast::<FatalCtx>()) };
        c.releases.fetch_add(1, Ordering::SeqCst);
    }

    for (eval_status, expected_rc, msg, expected_substr) in [
        (
            NUMENOMICS_EVAL_HOST_EXCEPTION,
            NUMENOMICS_ERR_ORACLE_EVAL,
            b"boom from concurrent host".as_slice(),
            "boom from concurrent host",
        ),
        (
            NUMENOMICS_EVAL_INTERRUPTED,
            NUMENOMICS_ERR_ORACLE_EVAL,
            b"user interrupted".as_slice(),
            "cancel",
        ),
    ] {
        let mut ctx = FatalCtx {
            status: eval_status,
            msg,
            releases: AtomicUsize::new(0),
        };
        let vtable = NumenomicsOracleVTable {
            struct_size: size_of::<NumenomicsOracleVTable>(),
            abi_version: NUMENOMICS_ABI_VERSION,
            affinity: NUMENOMICS_AFFINITY_CONCURRENT_WORKERS,
            capabilities: (CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD).bits(),
            dim: 2,
            normalization: NUMENOMICS_NORM_EXACT,
            reference_measure: NUMENOMICS_MEASURE_LEBESGUE,
            context: (&raw mut ctx).cast::<c_void>(),
            retain_context: Some(fatal_retain),
            release_context: Some(fatal_release),
            log_density: Some(fatal_lp),
            log_density_grad: Some(fatal_lpg),
            log_density_hvp: None,
            log_density_hessian: None,
        };

        let mut oracle: *mut NumenomicsOracle = ptr::null_mut();
        let mut err: *mut NumenomicsError = ptr::null_mut();
        // SAFETY: Stack pointers are valid.
        let rc_reg =
            unsafe { numenomics_oracle_register(&raw const vtable, &raw mut oracle, &raw mut err) };
        assert_eq!(rc_reg, NUMENOMICS_OK);
        assert!(!oracle.is_null());

        let mut res: *mut NumenomicsResult = ptr::null_mut();
        let mut summary_ptr: *mut c_char = ptr::null_mut();
        // SAFETY: `oracle` is valid and all out pointers are writable.
        let rc = unsafe {
            numenomics_run_cascade(
                oracle,
                4,
                20,
                20,
                0,
                2026_0191,
                0,
                &raw mut res,
                &raw mut summary_ptr,
                &raw mut err,
            )
        };
        assert_eq!(
            rc, expected_rc,
            "fatal ConcurrentWorkers callback status={eval_status} must propagate rc={expected_rc}"
        );
        assert!(res.is_null());
        assert!(summary_ptr.is_null());
        let (err_code, err_msg) = read_and_free_error(err);
        assert_eq!(err_code, expected_rc);
        assert!(
            err_msg.to_ascii_lowercase().contains(expected_substr),
            "expected `{expected_substr}` in error message `{err_msg}`"
        );

        // SAFETY: `oracle` is valid and has no leaked worker TLS references.
        unsafe {
            assert_eq!(numenomics_oracle_free(oracle, &raw mut err), NUMENOMICS_OK);
        }
        assert_eq!(
            ctx.releases.load(Ordering::SeqCst),
            1,
            "context must be released immediately after fatal ConcurrentWorkers error"
        );
    }
}

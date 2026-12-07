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

use std::ffi::{CStr, c_char, c_int, c_void};
use std::mem::size_of;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};

use numenomics_core::oracle::CapabilitySet;
use numenomics_ffi::{
    NUMENOMICS_ABI_VERSION, NUMENOMICS_AFFINITY_ANY_THREAD_SERIALIZED,
    NUMENOMICS_AFFINITY_CALLER_THREAD_ONLY, NUMENOMICS_AFFINITY_CONCURRENT_WORKERS,
    NUMENOMICS_ERR_MALFORMED_VTABLE, NUMENOMICS_ERR_RETAIN_FAILED, NUMENOMICS_ERR_WRONG_THREAD,
    NUMENOMICS_EVAL_OK, NUMENOMICS_MEASURE_LEBESGUE, NUMENOMICS_NORM_EXACT,
    NUMENOMICS_NORM_UNNORMALIZED, NUMENOMICS_OK, NumenomicsBufferView, NumenomicsError,
    NumenomicsOracle, NumenomicsOracleVTable, NumenomicsResult, buffer_view_from_arc,
    numenomics_buffer_view_release, numenomics_error_code, numenomics_error_free,
    numenomics_error_message, numenomics_oracle_free, numenomics_oracle_register,
    numenomics_result_diagnostics_json, numenomics_result_draws_strong_count,
    numenomics_result_draws_view, numenomics_result_free, numenomics_run_importance,
    numenomics_run_nuts, numenomics_string_free,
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

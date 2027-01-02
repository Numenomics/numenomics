//! Run-owned opaque FFI error object and heap C-string helpers.

use std::ffi::{CString, c_char, c_int};
use std::ptr;

use serde::Serialize;

use crate::abi::{NUMENOMICS_ERR_INVALID_ARG, NUMENOMICS_OK};

// ============================================================================
// Run-Owned Error Object
// ============================================================================

/// Opaque heap-owned error returned via `NumenomicsError** out_err`.
#[derive(Debug)]
pub struct NumenomicsError {
    code: c_int,
    message: CString,
}

pub(crate) fn write_error(
    out_err: *mut *mut NumenomicsError,
    code: c_int,
    msg: impl Into<String>,
) -> c_int {
    if !out_err.is_null() {
        let raw_msg = msg.into().replace('\0', " ");
        let cstr = CString::new(raw_msg).unwrap_or_else(|_| {
            CString::new("numenomics error").expect("static string has no NUL")
        });
        let boxed = Box::new(NumenomicsError {
            code,
            message: cstr,
        });
        // SAFETY: `out_err` was checked non-null; caller owns the returned pointer until `numenomics_error_free`.
        unsafe {
            *out_err = Box::into_raw(boxed);
        }
    }
    code
}

pub(crate) fn clear_out_err(out_err: *mut *mut NumenomicsError) {
    if !out_err.is_null() {
        // SAFETY: `out_err` is non-null and writable per C ABI contract.
        unsafe {
            *out_err = ptr::null_mut();
        }
    }
}

/// Return a NUL-terminated UTF-8 message for `err`, or `""` if `err` is null.
///
/// The returned pointer borrows from `err` and remains valid until [`numenomics_error_free`].
///
/// # Safety
/// `err` must be null or a valid pointer returned by a `numenomics_*` function.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_error_message(err: *const NumenomicsError) -> *const c_char {
    if err.is_null() {
        return c"".as_ptr();
    }
    // SAFETY: Caller passes a valid pointer returned by a `numenomics_*` function.
    unsafe { (*err).message.as_ptr() }
}

/// Return the integer status code stored in `err`, or `NUMENOMICS_OK` if `err` is null.
///
/// # Safety
/// `err` must be null or a valid pointer returned by a `numenomics_*` function.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_error_code(err: *const NumenomicsError) -> c_int {
    if err.is_null() {
        return NUMENOMICS_OK;
    }
    // SAFETY: Caller passes a valid pointer returned by a `numenomics_*` function.
    unsafe { (*err).code }
}

/// Free a heap-allocated [`NumenomicsError`]. Safe to call with `NULL`.
///
/// # Safety
/// `err` must be null or a pointer previously returned via `out_err` and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_error_free(err: *mut NumenomicsError) {
    if !err.is_null() {
        // SAFETY: `err` was allocated via `Box::into_raw` in `write_error`.
        unsafe {
            drop(Box::from_raw(err));
        }
    }
}

/// Free a NUL-terminated C string returned by `numenomics_*` (e.g. diagnostics JSON).
///
/// # Safety
/// `s` must be null or a pointer returned by a `numenomics_*` string-returning function and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_string_free(s: *mut c_char) {
    if !s.is_null() {
        // SAFETY: `s` was allocated via `CString::into_raw`.
        unsafe {
            drop(CString::from_raw(s));
        }
    }
}

// ============================================================================
// Helper: JSON Serialization to Heap C String
// ============================================================================

pub(crate) fn write_json_cstring<T: Serialize>(
    value: &T,
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    let mut buf = Vec::with_capacity(256);
    if let Err(e) = serde_json::to_writer(&mut buf, value) {
        return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string());
    }
    buf.push(0);
    match CString::from_vec_with_nul(buf) {
        Ok(cstr) => {
            // SAFETY: Caller verified `out_json` is non-null and writable.
            unsafe {
                *out_json = cstr.into_raw();
            }
            NUMENOMICS_OK
        }
        Err(e) => write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
    }
}

//! Vulkan adapter probe and GPU Cascade C-ABI entry points.

use std::ffi::{CStr, CString, c_char, c_int};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;
use std::time::Instant;

use numenomics_gpu::cascade_vulkan::{
    DefensiveProposal, DefensiveProposalChart, VulkanCascadeConfig, VulkanCascadeEngine,
    VulkanCascadeTarget,
};
use numenomics_gpu::device::probe_vulkan_adapter;
use serde::{Deserialize, Serialize};

use crate::abi::{
    NUMENOMICS_ERR_INVALID_ARG, NUMENOMICS_ERR_NULL_POINTER, NUMENOMICS_ERR_ORACLE_EVAL,
    NUMENOMICS_ERR_PANIC, NUMENOMICS_OK, checked_slice_mut,
};
use crate::error::{NumenomicsError, clear_out_err, write_error, write_json_cstring};

#[derive(Serialize)]
struct VulkanProbeJson {
    vulkan_available: bool,
    adapter_name: String,
    backend: String,
    shader_f64_supported: bool,
    device_type: String,
    driver: String,
    max_buffer_size: u64,
    device_label: String,
}

/// Probe host vendor-neutral Vulkan compute availability (`wgpu` `SHADER_F64`) and return a
/// NUL-terminated JSON report in `out_json` (caller frees via [`crate::numenomics_string_free`]).
///
/// # Safety
/// `out_json` and `out_err` (if non-null) must be valid writable pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_vulkan_probe_json(
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if out_json.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "out_json pointer is null in numenomics_vulkan_probe_json",
            );
        }
        // SAFETY: `out_json` is non-null.
        unsafe {
            *out_json = ptr::null_mut();
        }
        let report = probe_vulkan_adapter();
        let device_label = if report.vulkan_available && report.shader_f64 {
            format!("vulkan:gpu:{}", report.adapter_name)
        } else {
            "cpu:fp64".to_owned()
        };
        let payload = VulkanProbeJson {
            vulkan_available: report.vulkan_available,
            adapter_name: report.adapter_name,
            backend: report.backend,
            shader_f64_supported: report.shader_f64,
            device_type: report.device_type,
            driver: report.driver,
            max_buffer_size: report.max_buffer_size,
            device_label,
        };
        let mut buf = Vec::with_capacity(256);
        if let Err(e) = serde_json::to_writer(&mut buf, &payload) {
            return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string());
        }
        buf.push(0);
        match CString::from_vec_with_nul(buf) {
            Ok(cstr) => {
                // SAFETY: `out_json` is non-null and writable.
                unsafe {
                    *out_json = cstr.into_raw();
                }
                NUMENOMICS_OK
            }
            Err(e) => write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        }
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_vulkan_probe_json",
        )
    })
}

#[derive(Deserialize)]
struct VulkanCascadeJsonSpec {
    target: VulkanCascadeTarget,
    #[serde(default)]
    proposal_charts: Option<Vec<DefensiveProposalChart>>,
    #[serde(default)]
    config: VulkanCascadeConfig,
}

#[derive(Serialize)]
struct VulkanCascadeJsonResult {
    draws: Vec<f64>,
    log_weights: Vec<f64>,
    log_z_hat: f64,
    ess: f64,
    posterior_mean: Vec<f64>,
    posterior_var: Vec<f64>,
    hmc_accept_rate: f64,
    device_label: String,
    backend_used: String,
    elapsed_ms: f64,
}

/// Run batched vendor-neutral Vulkan (`wgpu` `SHADER_F64`) / CPU FP64 Cascade from a JSON
/// specification and write a NUL-terminated JSON result into `out_json` (caller frees via
/// [`crate::numenomics_string_free`]).
///
/// # Safety
/// `spec_json` must be a valid NUL-terminated UTF-8 C string; `out_json` and `out_err` (if
/// non-null) must be valid writable pointers.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_lines)]
pub unsafe extern "C" fn numenomics_run_vulkan_cascade_json(
    spec_json: *const c_char,
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if spec_json.is_null() || out_json.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "spec_json or out_json pointer is null in numenomics_run_vulkan_cascade_json",
            );
        }
        // SAFETY: `out_json` is non-null.
        unsafe {
            *out_json = ptr::null_mut();
        }
        // SAFETY: `spec_json` is a non-null NUL-terminated C string per caller contract.
        let spec_str = match unsafe { CStr::from_ptr(spec_json) }.to_str() {
            Ok(s) => s,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        };
        let spec: VulkanCascadeJsonSpec = match serde_json::from_str(spec_str) {
            Ok(s) => s,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        };

        let t0 = Instant::now();
        let dim = spec.target.dim();
        let proposal = match spec.proposal_charts {
            Some(charts) => match DefensiveProposal::new(charts) {
                Ok(p) => p,
                Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
            },
            None => match DefensiveProposal::single_isotropic(vec![0.0; dim], 1.5) {
                Ok(p) => p,
                Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
            },
        };

        let engine = match VulkanCascadeEngine::new(spec.config) {
            Ok(e) => e,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_ORACLE_EVAL, e.to_string()),
        };
        let batch_res = match engine.run_cascade(&spec.target, &proposal) {
            Ok(r) => r,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_ORACLE_EVAL, e.to_string()),
        };
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

        let device_label = if batch_res.backend_used == "Vulkan(SHADER_F64)" {
            format!("vulkan:gpu:{}", batch_res.adapter_report.adapter_name)
        } else if batch_res.backend_used.starts_with("Mixed(") {
            format!(
                "mixed:vulkan:{}+cpu:fp64",
                batch_res.adapter_report.adapter_name
            )
        } else {
            "cpu:fp64".to_owned()
        };
        let payload = VulkanCascadeJsonResult {
            draws: batch_res.draws,
            log_weights: batch_res.log_weights,
            log_z_hat: batch_res.log_evidence,
            ess: batch_res.ess,
            posterior_mean: batch_res.posterior_mean,
            posterior_var: batch_res.posterior_var,
            hmc_accept_rate: batch_res.hmc_accept_rate,
            device_label,
            backend_used: batch_res.backend_used,
            elapsed_ms,
        };

        let mut buf = Vec::with_capacity(1024);
        if let Err(e) = serde_json::to_writer(&mut buf, &payload) {
            return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string());
        }
        buf.push(0);
        match CString::from_vec_with_nul(buf) {
            Ok(cstr) => {
                // SAFETY: `out_json` is non-null and writable.
                unsafe {
                    *out_json = cstr.into_raw();
                }
                NUMENOMICS_OK
            }
            Err(e) => write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        }
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_run_vulkan_cascade_json",
        )
    })
}

#[derive(Serialize)]
struct VulkanCascadeSummaryJsonResult {
    n_draws: usize,
    dim: usize,
    log_z_hat: f64,
    ess: f64,
    posterior_mean: Vec<f64>,
    posterior_var: Vec<f64>,
    hmc_accept_rate: f64,
    device_label: String,
    backend_used: String,
    elapsed_ms: f64,
}

/// Run batched vendor-neutral Vulkan (`wgpu` `SHADER_F64`) / CPU FP64 Cascade from a JSON
/// specification, writing `draws` (`[n_draws * dim]`) and `log_weights` (`[n_draws]`) directly
/// into caller-provided binary `f64` buffers and returning compact scalar diagnostics in
/// `out_summary_json` (caller frees via [`crate::numenomics_string_free`]).
///
/// Either `out_draws` or `out_log_weights` may be null only when its corresponding capacity
/// (`draws_cap` or `weights_cap`) is `0`, in which case that array is omitted.
///
/// # Safety
/// `spec_json` must be a valid NUL-terminated UTF-8 C string; `out_draws` (if non-null) must be
/// writable for `draws_cap` `f64`s; `out_log_weights` (if non-null) must be writable for
/// `weights_cap` `f64`s; `out_summary_json` and `out_err` (if non-null) must be valid writable
/// pointers.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_lines)]
pub unsafe extern "C" fn numenomics_run_vulkan_cascade_raw(
    spec_json: *const c_char,
    out_draws: *mut f64,
    draws_cap: usize,
    out_log_weights: *mut f64,
    weights_cap: usize,
    out_summary_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if spec_json.is_null() || out_summary_json.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "spec_json or out_summary_json pointer is null in numenomics_run_vulkan_cascade_raw",
            );
        }
        if (draws_cap > 0 && out_draws.is_null()) || (weights_cap > 0 && out_log_weights.is_null())
        {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "non-zero buffer capacity paired with null output pointer in numenomics_run_vulkan_cascade_raw",
            );
        }
        // SAFETY: `out_summary_json` is non-null.
        unsafe {
            *out_summary_json = ptr::null_mut();
        }
        // SAFETY: `spec_json` is a non-null NUL-terminated C string per caller contract.
        let spec_str = match unsafe { CStr::from_ptr(spec_json) }.to_str() {
            Ok(s) => s,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        };
        let spec: VulkanCascadeJsonSpec = match serde_json::from_str(spec_str) {
            Ok(s) => s,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        };

        let t0 = Instant::now();
        let dim = spec.target.dim();
        let proposal = match spec.proposal_charts {
            Some(charts) => match DefensiveProposal::new(charts) {
                Ok(p) => p,
                Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
            },
            None => match DefensiveProposal::single_isotropic(vec![0.0; dim], 1.5) {
                Ok(p) => p,
                Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
            },
        };

        let engine = match VulkanCascadeEngine::new(spec.config) {
            Ok(e) => e,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_ORACLE_EVAL, e.to_string()),
        };
        let batch_res = match engine.run_cascade(&spec.target, &proposal) {
            Ok(r) => r,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_ORACLE_EVAL, e.to_string()),
        };
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

        if !out_draws.is_null() {
            if draws_cap < batch_res.draws.len() {
                return write_error(
                    out_err,
                    NUMENOMICS_ERR_INVALID_ARG,
                    format!(
                        "draws_cap ({draws_cap}) smaller than required draws length ({})",
                        batch_res.draws.len()
                    ),
                );
            }
            // SAFETY: `out_draws` is non-null and writable for at least `batch_res.draws.len()` f64s.
            let Some(dst) = (unsafe { checked_slice_mut(out_draws, batch_res.draws.len()) }) else {
                return write_error(
                    out_err,
                    NUMENOMICS_ERR_INVALID_ARG,
                    "invalid or misaligned out_draws buffer",
                );
            };
            dst.copy_from_slice(&batch_res.draws);
        }
        if !out_log_weights.is_null() {
            if weights_cap < batch_res.log_weights.len() {
                return write_error(
                    out_err,
                    NUMENOMICS_ERR_INVALID_ARG,
                    format!(
                        "weights_cap ({weights_cap}) smaller than required log_weights length ({})",
                        batch_res.log_weights.len()
                    ),
                );
            }
            // SAFETY: `out_log_weights` is non-null and writable for at least `batch_res.log_weights.len()` f64s.
            let Some(dst) =
                (unsafe { checked_slice_mut(out_log_weights, batch_res.log_weights.len()) })
            else {
                return write_error(
                    out_err,
                    NUMENOMICS_ERR_INVALID_ARG,
                    "invalid or misaligned out_log_weights buffer",
                );
            };
            dst.copy_from_slice(&batch_res.log_weights);
        }

        let device_label = if batch_res.backend_used == "Vulkan(SHADER_F64)" {
            format!("vulkan:gpu:{}", batch_res.adapter_report.adapter_name)
        } else if batch_res.backend_used.starts_with("Mixed(") {
            format!(
                "mixed:vulkan:{}+cpu:fp64",
                batch_res.adapter_report.adapter_name
            )
        } else {
            "cpu:fp64".to_owned()
        };
        let n_draws = batch_res.draws.len().checked_div(dim).unwrap_or(0);
        let summary = VulkanCascadeSummaryJsonResult {
            n_draws,
            dim,
            log_z_hat: batch_res.log_evidence,
            ess: batch_res.ess,
            posterior_mean: batch_res.posterior_mean,
            posterior_var: batch_res.posterior_var,
            hmc_accept_rate: batch_res.hmc_accept_rate,
            device_label,
            backend_used: batch_res.backend_used,
            elapsed_ms,
        };
        write_json_cstring(&summary, out_summary_json, out_err)
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_run_vulkan_cascade_raw",
        )
    })
}

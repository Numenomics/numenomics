//! Layer 4 (`numenomics-py`): Standalone `pyo3` + `maturin` Python bindings for Numenomics.
//!
//! Exports:
//! - `run_nuts_golden`
//! - `run_importance_golden`
//! - `run_jet_sheaf_golden`
//! - `run_coalescence_golden`
//! - `run_stan_nuts`
//!
//! All draw arrays are exported as **read-only (`WRITEABLE = False`)** zero-copy F-contiguous
//! NumPy views backed by a per-view owned `Arc<[f64]>` `PyCapsule` (never aliasing shared Rust
//! memory through a writable NumPy array).

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::ffi::c_void;
use std::sync::Arc;
use std::time::Instant;

use numenomics_cert::{
    RULE_FP_STABILIZE, RULE_HMM_MARGINAL, RULE_LOGQUAD_BLOCK_DIAG, RULE_LOGQUAD_BLOCK_DIAG_MV,
    RULE_NON_CENTER,
};
use numenomics_core::golden::{
    CorrelatedGaussian, NealsFunnel, Rosenbrock2D, StandardNormal, StudentT,
};
use numenomics_core::oracle::{
    DensityOracle, ExecutionAffinity, GradEvaluator, LocalOracle, SyncOracle,
};
use numenomics_core::plan::{ExecutionDevice, InferencePlan};
use numenomics_core::result::{ChainDrawsArchive, InferenceResult, ResultPayload};
use numenomics_engine::{
    BridgeStanConfig, BridgeStanOracle, CoalescenceConfig, JetSheafConfig, NutsConfig,
    run_coalescence_parallel, run_importance_defensive, run_jet_sheaf_fd_fallback,
    run_jet_sheaf_local, run_nuts_local_with_config, run_nuts_parallel,
};
use numenomics_lower::{
    DEFAULT_POWER_SCALE_ALPHA, LooResult, NumFit, PosteriorSbcConfig, PredictData, PredictKind,
    SampleConfig, SbcConfig, SbcMode, compute_loo, loo_compare, power_scale_sensitivity,
    predict_with_kind, run_posterior_sbc, run_sbc, sample_posterior, stacking_weights,
};
use numenomics_model::{
    Atom, BijectorKind, DecisionStatus, DimId, Dtype, ExprId, ExprKind, Literal, Model, Outcome,
    Posterior, Size, Support, VarDecl, VarKind,
};
use numenomics_passes::{BoundData, CompileOptions, CompiledPlan, ReducedPosterior, compile_plan};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_stan_import::import_stan as stan_import_to_num;
use numenomics_syntax::{CompileError, ModuleRegistry, compile_source, format_source};
use numpy::npyffi::{
    NPY_ARRAY_F_CONTIGUOUS, NPY_ARRAY_WRITEABLE, NPY_TYPES, NpyTypes, PY_ARRAY_API, PyArrayObject,
    get_type_object, npy_intp,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyDict};
use serde_json::{Value, json};

/// Export a column-major `[n_draws, n_chains, n_params]` `Arc<[f64]>` as a **read-only**
/// (`WRITEABLE = False`) zero-copy NumPy `ndarray` backed by a dedicated `PyCapsule` owner.
fn arc_draws_to_readonly_numpy<'py>(
    py: Python<'py>,
    arc: Arc<[f64]>,
    shape: [usize; 3],
) -> PyResult<Bound<'py, PyAny>> {
    let expected = shape[0]
        .checked_mul(shape[1])
        .and_then(|v| v.checked_mul(shape[2]))
        .ok_or_else(|| PyValueError::new_err("draw shape overflow"))?;
    if arc.len() != expected {
        return Err(PyValueError::new_err(format!(
            "buffer length {} does not match shape {:?}",
            arc.len(),
            shape
        )));
    }

    let data_ptr = arc.as_ptr() as *mut c_void;
    let capsule = PyCapsule::new_with_value(py, arc, c"numenomics.arc_f64")?;

    let mut dims: [npy_intp; 3] = [
        shape[0] as npy_intp,
        shape[1] as npy_intp,
        shape[2] as npy_intp,
    ];
    let elem_bytes = std::mem::size_of::<f64>() as npy_intp;
    let mut strides: [npy_intp; 3] = [
        elem_bytes,
        (shape[0] as npy_intp) * elem_bytes,
        ((shape[0] * shape[1]) as npy_intp) * elem_bytes,
    ];

    // SAFETY: Calling NumPy C API with the GIL held, valid dims/strides matching `arc`,
    // read-only flags (NPY_ARRAY_WRITEABLE explicitly NOT set and cleared below), and
    // attaching `capsule` as the array's owning base object.
    unsafe {
        let descr = PY_ARRAY_API.PyArray_DescrFromType(py, NPY_TYPES::NPY_DOUBLE as i32);
        if descr.is_null() {
            return Err(PyRuntimeError::new_err(
                "PyArray_DescrFromType returned null",
            ));
        }
        let subtype = get_type_object(py, NpyTypes::PyArray_Type);
        let arr_ptr = PY_ARRAY_API.PyArray_NewFromDescr(
            py,
            subtype,
            descr,
            3,
            dims.as_mut_ptr(),
            strides.as_mut_ptr(),
            data_ptr,
            NPY_ARRAY_F_CONTIGUOUS,
            std::ptr::null_mut(),
        );
        if arr_ptr.is_null() {
            return Err(PyRuntimeError::new_err(
                "PyArray_NewFromDescr returned null",
            ));
        }

        // Explicitly clear NPY_ARRAY_WRITEABLE before returning to Python!
        (*arr_ptr.cast::<PyArrayObject>()).fields.flags &= !NPY_ARRAY_WRITEABLE;

        // Transfer a strong reference to `capsule` into the NumPy array as its base owner.
        let base_ptr = capsule.into_ptr();
        let rc = PY_ARRAY_API.PyArray_SetBaseObject(py, arr_ptr.cast::<PyArrayObject>(), base_ptr);
        if rc != 0 {
            pyo3::ffi::Py_DECREF(arr_ptr);
            return Err(PyRuntimeError::new_err("PyArray_SetBaseObject failed"));
        }

        Ok(Bound::from_owned_ptr(py, arr_ptr))
    }
}

/// Export a 2D row-major `[n_rows, n_cols]` `Arc<[f64]>` as a **read-only** zero-copy NumPy array.
fn arc_2d_to_readonly_numpy<'py>(
    py: Python<'py>,
    arc: Arc<[f64]>,
    n_rows: usize,
    n_cols: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let expected = n_rows
        .checked_mul(n_cols)
        .ok_or_else(|| PyValueError::new_err("2D array shape overflow"))?;
    if arc.len() != expected {
        return Err(PyValueError::new_err(format!(
            "2D buffer length {} does not match shape [{n_rows}, {n_cols}]",
            arc.len()
        )));
    }

    let data_ptr = arc.as_ptr() as *mut c_void;
    let capsule = PyCapsule::new_with_value(py, arc, c"numenomics.arc_f64")?;

    let mut dims: [npy_intp; 2] = [n_rows as npy_intp, n_cols as npy_intp];
    let elem_bytes = std::mem::size_of::<f64>() as npy_intp;
    let mut strides: [npy_intp; 2] = [(n_cols as npy_intp) * elem_bytes, elem_bytes];

    // SAFETY: GIL held, valid 2D row-major dims/strides, read-only flag enforced, capsule owns Arc.
    unsafe {
        let descr = PY_ARRAY_API.PyArray_DescrFromType(py, NPY_TYPES::NPY_DOUBLE as i32);
        if descr.is_null() {
            return Err(PyRuntimeError::new_err(
                "PyArray_DescrFromType returned null",
            ));
        }
        let subtype = get_type_object(py, NpyTypes::PyArray_Type);
        let arr_ptr = PY_ARRAY_API.PyArray_NewFromDescr(
            py,
            subtype,
            descr,
            2,
            dims.as_mut_ptr(),
            strides.as_mut_ptr(),
            data_ptr,
            0,
            std::ptr::null_mut(),
        );
        if arr_ptr.is_null() {
            return Err(PyRuntimeError::new_err(
                "PyArray_NewFromDescr returned null",
            ));
        }
        (*arr_ptr.cast::<PyArrayObject>()).fields.flags &= !NPY_ARRAY_WRITEABLE;
        let base_ptr = capsule.into_ptr();
        let rc = PY_ARRAY_API.PyArray_SetBaseObject(py, arr_ptr.cast::<PyArrayObject>(), base_ptr);
        if rc != 0 {
            pyo3::ffi::Py_DECREF(arr_ptr);
            return Err(PyRuntimeError::new_err("PyArray_SetBaseObject failed"));
        }
        Ok(Bound::from_owned_ptr(py, arr_ptr))
    }
}

/// Export a 1D `Arc<[f64]>` as a **read-only** zero-copy NumPy array.
fn arc_1d_to_readonly_numpy<'py>(py: Python<'py>, arc: Arc<[f64]>) -> PyResult<Bound<'py, PyAny>> {
    let n = arc.len();
    let data_ptr = arc.as_ptr() as *mut c_void;
    let capsule = PyCapsule::new_with_value(py, arc, c"numenomics.arc_f64")?;

    let mut dims: [npy_intp; 1] = [n as npy_intp];
    let mut strides: [npy_intp; 1] = [std::mem::size_of::<f64>() as npy_intp];

    // SAFETY: GIL held, valid 1D dims/strides, read-only flag enforced, capsule owns Arc.
    unsafe {
        let descr = PY_ARRAY_API.PyArray_DescrFromType(py, NPY_TYPES::NPY_DOUBLE as i32);
        if descr.is_null() {
            return Err(PyRuntimeError::new_err(
                "PyArray_DescrFromType returned null",
            ));
        }
        let subtype = get_type_object(py, NpyTypes::PyArray_Type);
        let arr_ptr = PY_ARRAY_API.PyArray_NewFromDescr(
            py,
            subtype,
            descr,
            1,
            dims.as_mut_ptr(),
            strides.as_mut_ptr(),
            data_ptr,
            0,
            std::ptr::null_mut(),
        );
        if arr_ptr.is_null() {
            return Err(PyRuntimeError::new_err(
                "PyArray_NewFromDescr returned null",
            ));
        }
        (*arr_ptr.cast::<PyArrayObject>()).fields.flags &= !NPY_ARRAY_WRITEABLE;
        let base_ptr = capsule.into_ptr();
        let rc = PY_ARRAY_API.PyArray_SetBaseObject(py, arr_ptr.cast::<PyArrayObject>(), base_ptr);
        if rc != 0 {
            pyo3::ffi::Py_DECREF(arr_ptr);
            return Err(PyRuntimeError::new_err("PyArray_SetBaseObject failed"));
        }
        Ok(Bound::from_owned_ptr(py, arr_ptr))
    }
}

fn chain_draws_result_to_py<'py>(
    py: Python<'py>,
    res: &InferenceResult,
) -> PyResult<Bound<'py, PyDict>> {
    let ResultPayload::ChainDraws { data, diagnostics } = res.payload() else {
        return Err(PyRuntimeError::new_err("expected ChainDraws payload"));
    };
    let out = PyDict::new(py);
    let arr = chain_archive_to_readonly_numpy(py, data)?;
    out.set_item("draws", arr)?;
    out.set_item("param_names", data.param_names())?;
    out.set_item(
        "diagnostics_json",
        serde_json::to_string(diagnostics).map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
    )?;
    out.set_item("n_divergent", diagnostics.n_divergent)?;
    out.set_item("split_rank_rhat", &diagnostics.split_rank_rhat)?;
    out.set_item("ess_bulk", &diagnostics.ess_bulk)?;
    out.set_item("ess_tail", &diagnostics.ess_tail)?;
    Ok(out)
}

fn chain_archive_to_readonly_numpy<'py>(
    py: Python<'py>,
    data: &ChainDrawsArchive,
) -> PyResult<Bound<'py, PyAny>> {
    arc_draws_to_readonly_numpy(
        py,
        data.draws_unconstrained_arc(),
        [data.n_draws(), data.n_chains(), data.n_params()],
    )
}

fn weighted_result_to_py<'py>(
    py: Python<'py>,
    res: &InferenceResult,
) -> PyResult<Bound<'py, PyDict>> {
    let ResultPayload::WeightedParticles { data, diagnostics } = res.payload() else {
        return Err(PyRuntimeError::new_err(
            "expected WeightedParticles payload",
        ));
    };
    let out = PyDict::new(py);
    out.set_item(
        "particles",
        arc_2d_to_readonly_numpy(
            py,
            Arc::clone(&data.particles),
            data.n_particles,
            data.n_params,
        )?,
    )?;
    out.set_item(
        "log_weights",
        arc_1d_to_readonly_numpy(py, Arc::clone(&data.log_weights))?,
    )?;
    out.set_item("log_evidence_est", data.log_evidence_est)?;
    out.set_item("ess_is", diagnostics.ess_is)?;
    out.set_item(
        "diagnostics_json",
        serde_json::to_string(diagnostics).map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
    )?;
    Ok(out)
}

fn run_nuts_for_sync_oracle<O>(
    oracle: &O,
    n_chains: usize,
    n_warmup: usize,
    n_draws: usize,
    seed: u64,
) -> PyResult<InferenceResult>
where
    O: SyncOracle,
    O::WorkerEvaluator: GradEvaluator,
{
    let device = ExecutionDevice::cpu();
    let plan = InferencePlan::nuts(n_chains, n_warmup, n_draws, seed);
    let prepared = plan
        .prepare_parallel(oracle, &device)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    run_nuts_parallel(prepared, &NutsConfig::default())
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

fn run_importance_for_oracle<O: DensityOracle>(
    oracle: &O,
    n_particles: usize,
    seed: u64,
) -> PyResult<InferenceResult> {
    let device = ExecutionDevice::cpu();
    let plan = InferencePlan::weighted_importance(n_particles, seed);
    let prepared = plan
        .prepare(oracle, &device)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    run_importance_defensive(prepared).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

fn run_coalescence_for_sync_oracle<O>(
    oracle: &O,
    n_replicates: usize,
    lag: usize,
    window_start: usize,
    window_end: usize,
    max_steps: usize,
    seed: u64,
) -> PyResult<InferenceResult>
where
    O: SyncOracle,
    O::WorkerEvaluator: GradEvaluator,
{
    let device = ExecutionDevice::cpu();
    let plan = InferencePlan::nuts(1, 0, n_replicates, seed);
    let prepared = plan
        .prepare_parallel(oracle, &device)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let cfg = CoalescenceConfig {
        observable_id: "theta[0]".to_owned(),
        lag,
        window_start,
        window_end,
        max_steps,
        ..CoalescenceConfig::default()
    };
    run_coalescence_parallel(prepared, &cfg, |theta| theta[0])
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// Run parallel NUTS on a built-in golden target (`"standard_normal"`, `"correlated_gaussian"`,
/// `"student_t"`, `"rosenbrock"`, `"neals_funnel"`).
#[pyfunction]
#[pyo3(signature = (target_name="standard_normal", dim=2, n_chains=4, n_warmup=200, n_draws=500, seed=0))]
fn run_nuts_golden<'py>(
    py: Python<'py>,
    target_name: &str,
    dim: usize,
    n_chains: usize,
    n_warmup: usize,
    n_draws: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let result = py.detach(|| match target_name {
        "standard_normal" => {
            let t = StandardNormal::new(dim);
            run_nuts_for_sync_oracle(&t, n_chains, n_warmup, n_draws, seed)
        }
        "correlated_gaussian" => {
            let t = CorrelatedGaussian::bivariate([1.0, -0.5], 0.8)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            run_nuts_for_sync_oracle(&t, n_chains, n_warmup, n_draws, seed)
        }
        "student_t" => {
            let t = StudentT::new(dim, 6.0)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            run_nuts_for_sync_oracle(&t, n_chains, n_warmup, n_draws, seed)
        }
        "rosenbrock" => {
            let t = Rosenbrock2D::default();
            run_nuts_for_sync_oracle(&t, n_chains, n_warmup, n_draws, seed)
        }
        "neals_funnel" => {
            let t = NealsFunnel::new(dim.max(2))
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            run_nuts_for_sync_oracle(&t, n_chains, n_warmup, n_draws, seed)
        }
        other => Err(PyValueError::new_err(format!(
            "unknown golden target '{other}'; expected standard_normal, correlated_gaussian, student_t, rosenbrock, or neals_funnel"
        ))),
    })?;
    chain_draws_result_to_py(py, &result)
}

/// Run Self-Normalized Importance Sampling (with Paper 14 `HzPsis`) on a built-in golden target.
#[pyfunction]
#[pyo3(signature = (target_name="standard_normal", dim=2, n_particles=1000, seed=0))]
fn run_importance_golden<'py>(
    py: Python<'py>,
    target_name: &str,
    dim: usize,
    n_particles: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let result = py.detach(|| match target_name {
        "standard_normal" => {
            let t = StandardNormal::new(dim);
            run_importance_for_oracle(&t, n_particles, seed)
        }
        "correlated_gaussian" => {
            let t = CorrelatedGaussian::bivariate([1.0, -0.5], 0.8)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            run_importance_for_oracle(&t, n_particles, seed)
        }
        "student_t" => {
            let t = StudentT::new(dim, 6.0).map_err(|e| PyValueError::new_err(e.to_string()))?;
            run_importance_for_oracle(&t, n_particles, seed)
        }
        "rosenbrock" => {
            let t = Rosenbrock2D::default();
            run_importance_for_oracle(&t, n_particles, seed)
        }
        other => Err(PyValueError::new_err(format!(
            "unknown golden target '{other}'"
        ))),
    })?;
    weighted_result_to_py(py, &result)
}

/// Run Paper 01 Jet-Sheaf Atlas on a built-in golden target.
#[pyfunction]
#[pyo3(signature = (target_name="standard_normal", dim=2, n_particles=512, seed=0))]
fn run_jet_sheaf_golden<'py>(
    py: Python<'py>,
    target_name: &str,
    dim: usize,
    n_particles: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let result = py.detach(|| {
        let device = ExecutionDevice::cpu();
        let plan = InferencePlan::weighted_importance(n_particles, seed);
        let cfg = JetSheafConfig::default();
        match target_name {
            "standard_normal" => {
                let t = StandardNormal::new(dim);
                let prepared = plan
                    .prepare(&t, &device)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
                run_jet_sheaf_local(prepared, &cfg)
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))
            }
            "correlated_gaussian" => {
                let t = CorrelatedGaussian::bivariate([1.0, -0.5], 0.8)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
                let prepared = plan
                    .prepare(&t, &device)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
                run_jet_sheaf_fd_fallback(prepared, &cfg)
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))
            }
            other => Err(PyValueError::new_err(format!(
                "unknown golden target '{other}'"
            ))),
        }
    })?;
    weighted_result_to_py(py, &result)
}

/// Run Paper 10 Coalescence Unbiased HMC in parallel on a built-in golden target.
#[pyfunction]
#[pyo3(signature = (target_name="standard_normal", dim=2, n_replicates=32, lag=5, window_start=5, window_end=25, max_steps=500, seed=0))]
#[allow(clippy::too_many_arguments)]
fn run_coalescence_golden<'py>(
    py: Python<'py>,
    target_name: &str,
    dim: usize,
    n_replicates: usize,
    lag: usize,
    window_start: usize,
    window_end: usize,
    max_steps: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let result = py.detach(|| match target_name {
        "standard_normal" => {
            let t = StandardNormal::new(dim);
            run_coalescence_for_sync_oracle(
                &t,
                n_replicates,
                lag,
                window_start,
                window_end,
                max_steps,
                seed,
            )
        }
        "correlated_gaussian" => {
            let t = CorrelatedGaussian::bivariate([1.0, -0.5], 0.8)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            run_coalescence_for_sync_oracle(
                &t,
                n_replicates,
                lag,
                window_start,
                window_end,
                max_steps,
                seed,
            )
        }
        other => Err(PyValueError::new_err(format!(
            "unknown golden target '{other}'"
        ))),
    })?;

    let ResultPayload::SignedUnbiasedEstimate { data, diagnostics } = result.payload() else {
        return Err(PyRuntimeError::new_err(
            "expected SignedUnbiasedEstimate payload",
        ));
    };
    let out = PyDict::new(py);
    out.set_item("estimate_mean", diagnostics.estimate_mean)?;
    out.set_item("replicate_se", diagnostics.replicate_se)?;
    out.set_item("all_met", diagnostics.all_met)?;
    out.set_item("n_censored", diagnostics.n_censored)?;
    out.set_item("replicates", &data.replicates)?;
    out.set_item("meeting_times", &data.meeting_times)?;
    out.set_item(
        "diagnostics_json",
        serde_json::to_string(diagnostics).map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
    )?;
    Ok(out)
}

/// Run NUTS on a BridgeStan-compiled shared library (`.so`/`.dylib`/`.dll`), releasing the GIL
/// during Rust execution and returning read-only zero-copy NumPy draws.
#[pyfunction]
#[pyo3(signature = (lib_path, data_json=None, n_chains=4, n_warmup=200, n_draws=500, seed=0))]
fn run_stan_nuts<'py>(
    py: Python<'py>,
    lib_path: &str,
    data_json: Option<&str>,
    n_chains: usize,
    n_warmup: usize,
    n_draws: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let result = py.detach(|| {
        let mut cfg = BridgeStanConfig::new(lib_path);
        if let Some(data) = data_json {
            cfg = cfg.with_data_json(data);
        }
        let oracle =
            BridgeStanOracle::open(cfg).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let device = ExecutionDevice::cpu();
        let plan = InferencePlan::nuts(n_chains, n_warmup, n_draws, seed);
        if oracle.descriptor().affinity == ExecutionAffinity::ConcurrentWorkers && n_chains > 1 {
            let prepared = plan
                .prepare_parallel(&oracle, &device)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            run_nuts_parallel(prepared, &NutsConfig::default())
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))
        } else {
            let prepared = plan
                .prepare(&oracle, &device)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            run_nuts_local_with_config(prepared, &NutsConfig::default())
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))
        }
    })?;
    chain_draws_result_to_py(py, &result)
}

// ---------------------------------------------------------------------------
// PPL native bindings (`.num` check/fmt/explain/sample/audit, Stan import, `.numfit` predict)
// ---------------------------------------------------------------------------

const PPL_AUDIT_TOL: f64 = 1e-10;

fn ppl_parse_bound_data(data_json: &str, model: &Model) -> Result<BoundData, String> {
    let val: Value =
        serde_json::from_str(data_json).map_err(|e| format!("invalid data JSON: {e}"))?;
    let obj = val
        .as_object()
        .ok_or_else(|| "JSON data root must be an object".to_owned())?;
    let mut bound = BoundData::new();
    if let Some(dims_val) = obj.get("dims") {
        let dims_obj = dims_val
            .as_object()
            .ok_or_else(|| "JSON field `dims` must be an object".to_owned())?;
        for (k, v) in dims_obj {
            let n = v
                .as_u64()
                .ok_or_else(|| format!("expected non-negative integer for `dims.{k}`"))?;
            let size =
                usize::try_from(n).map_err(|_| format!("integer overflow for `dims.{k}`"))?;
            bound.dim_sizes.insert(k.clone(), size);
        }
    }
    for (key, item) in obj {
        if key == "dims" {
            continue;
        }
        let is_int = model
            .var_by_name(key)
            .is_some_and(|v| matches!(v.ty.dtype, Dtype::Int | Dtype::Index(_)));
        let is_dyn_dim = model.dims.iter().any(|d| match &d.size {
            Size::Dynamic(dn) => dn == key || d.name == *key,
            Size::Static(_) => false,
        });
        match item {
            Value::Array(arr) => {
                if is_int {
                    let mut ints = Vec::with_capacity(arr.len());
                    for (i, e) in arr.iter().enumerate() {
                        ints.push(
                            e.as_i64()
                                .ok_or_else(|| format!("expected integer for `{key}[{i}]`"))?,
                        );
                    }
                    bound.ints.insert(key.clone(), ints);
                } else {
                    let mut reals = Vec::with_capacity(arr.len());
                    for (i, e) in arr.iter().enumerate() {
                        let f = e
                            .as_f64()
                            .ok_or_else(|| format!("expected number for `{key}[{i}]`"))?;
                        if !f.is_finite() {
                            return Err(format!("non-finite number for `{key}[{i}]`"));
                        }
                        reals.push(f);
                    }
                    bound.reals.insert(key.clone(), reals);
                }
            }
            Value::Number(_) => {
                if is_dyn_dim && model.var_by_name(key).is_none() {
                    let n = item
                        .as_u64()
                        .ok_or_else(|| format!("expected non-negative integer for `{key}`"))?;
                    let size =
                        usize::try_from(n).map_err(|_| format!("integer overflow for `{key}`"))?;
                    bound.dim_sizes.insert(key.clone(), size);
                } else if is_int {
                    let v = item
                        .as_i64()
                        .ok_or_else(|| format!("expected integer for `{key}`"))?;
                    bound.ints.insert(key.clone(), vec![v]);
                } else {
                    let f = item
                        .as_f64()
                        .ok_or_else(|| format!("expected number for `{key}`"))?;
                    if !f.is_finite() {
                        return Err(format!("non-finite number for `{key}`"));
                    }
                    bound.reals.insert(key.clone(), vec![f]);
                }
            }
            other => {
                return Err(format!(
                    "unsupported JSON value for `{key}`: expected number or array, got {other}"
                ));
            }
        }
    }
    Ok(bound)
}

fn ppl_count_state_coords(
    vars: &[VarDecl],
    model: &Model,
    dim_sizes: &BTreeMap<String, usize>,
) -> usize {
    let mut total = 0usize;
    for v in vars {
        let mut prod = 1usize;
        for &did in &v.ty.dims {
            prod *= ppl_resolve_dim_len(model, did, dim_sizes);
        }
        total += prod;
    }
    total
}

fn ppl_resolve_dim_len(model: &Model, dim_id: DimId, dim_sizes: &BTreeMap<String, usize>) -> usize {
    let Some(d) = model.dim(dim_id) else {
        return 1;
    };
    match &d.size {
        Size::Static(n) => *n,
        Size::Dynamic(name) => dim_sizes.get(name).copied().unwrap_or(1),
    }
}

fn ppl_compile_error_json(err: &CompileError) -> Value {
    let (stage, diagnostics) = match err {
        CompileError::Parse(e) => (
            "parse",
            vec![json!({ "kind": "ParseError", "message": e.to_string() })],
        ),
        CompileError::Lower(e) => (
            "lower",
            vec![json!({ "kind": "LowerError", "message": e.to_string() })],
        ),
        CompileError::Check(errs) => {
            let diags = errs
                .iter()
                .map(|e| {
                    let mut entry = json!({
                        "kind": e.kind.to_string(),
                        "span": e.span.to_string(),
                        "message": e.message,
                    });
                    if let (Some(cx_raw), Some(obj)) =
                        (&e.counterexample_json, entry.as_object_mut())
                        && let Ok(cx_val) = serde_json::from_str::<Value>(cx_raw)
                        && let Some(cx_obj) = cx_val.as_object()
                    {
                        for (k, v) in cx_obj {
                            if k != "status" {
                                obj.insert(k.clone(), v.clone());
                            }
                        }
                    }
                    entry
                })
                .collect();
            ("check", diags)
        }
    };
    json!({ "ok": false, "stage": stage, "diagnostics": diagnostics })
}

fn ppl_eval_const_bound(plan: &CompiledPlan, expr: ExprId) -> Result<f64, String> {
    match plan.post_constrained.exprs.get(expr).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            ..
        }) => Ok(*v),
        #[allow(clippy::cast_precision_loss)]
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Int(v)),
            ..
        }) => Ok(*v as f64),
        other => Err(format!("non-constant support bound in audit: {other:?}")),
    }
}

fn ppl_constrain_to_unconstrained(
    plan: &CompiledPlan,
    theta: &[f64],
) -> Result<(Vec<f64>, f64), String> {
    let mut u = theta.to_vec();
    let mut total_log_jac = 0.0_f64;
    for bt in &plan.bijectors {
        let Some((idx, _)) = plan
            .post_constrained
            .state_vars
            .iter()
            .enumerate()
            .find(|(_, v)| v.id == bt.var)
        else {
            continue;
        };
        let x = theta[idx];
        match bt.bijector {
            BijectorKind::Identity => {}
            BijectorKind::LowerExp { lower } => {
                let lo = ppl_eval_const_bound(plan, lower)?;
                let q = (x - lo).ln();
                if !q.is_finite() {
                    return Err(format!("probe value {x} not above lower bound {lo}"));
                }
                u[idx] = q;
                total_log_jac += q;
            }
            BijectorKind::UpperNegExp { upper } => {
                let hi = ppl_eval_const_bound(plan, upper)?;
                let q = (hi - x).ln();
                if !q.is_finite() {
                    return Err(format!("probe value {x} not below upper bound {hi}"));
                }
                u[idx] = q;
                total_log_jac += q;
            }
            BijectorKind::IntervalLogit { lower, upper } => {
                let lo = ppl_eval_const_bound(plan, lower)?;
                let hi = ppl_eval_const_bound(plan, upper)?;
                let width = hi - lo;
                let s = (x - lo) / width;
                if s <= 0.0 || s >= 1.0 {
                    return Err(format!("probe value {x} not strictly inside ({lo}, {hi})"));
                }
                u[idx] = (s / (1.0 - s)).ln();
                total_log_jac += width.ln() + s.ln() + (1.0 - s).ln();
            }
            ref other => {
                return Err(format!("unsupported bijector {other:?} in audit"));
            }
        }
    }
    Ok((u, total_log_jac))
}

fn ppl_normal_logpdf(x: f64, mean: f64, sd: f64) -> f64 {
    let z = (x - mean) / sd;
    -0.5 * (2.0 * PI).ln() - sd.ln() - 0.5 * z * z
}

fn ppl_differential_audit(plan: &CompiledPlan, bound: &BoundData) -> Result<f64, String> {
    let posterior = ReducedPosterior::bind(plan.clone(), bound)?;
    let ref_data = DataEnv {
        dim_sizes: bound.dim_sizes.clone(),
        reals: bound.reals.clone(),
        ints: bound.ints.clone(),
    };
    let interp = RefInterpreter::new(&plan.model);

    let vars = &plan.post_constrained.state_vars;
    let mut probes = [const { Vec::new() }; 3];
    for (v_idx, var) in vars.iter().enumerate() {
        for (p_idx, probe) in probes.iter_mut().enumerate() {
            #[allow(clippy::cast_precision_loss)]
            let offset = 0.35 * (p_idx as f64) + 0.17 * ((v_idx % 4) as f64);
            let val = match var.ty.support {
                Support::Real => {
                    let base = match p_idx {
                        0 => 0.25,
                        1 => -0.65,
                        _ => 1.15,
                    };
                    base + 0.1 * offset
                }
                Support::Lower(lo) => ppl_eval_const_bound(plan, lo)? + 0.65 + offset,
                Support::Upper(hi) => ppl_eval_const_bound(plan, hi)? - 0.65 - offset,
                Support::Interval(lo, hi) => {
                    let lo_v = ppl_eval_const_bound(plan, lo)?;
                    let hi_v = ppl_eval_const_bound(plan, hi)?;
                    let frac = match p_idx {
                        0 => 0.25,
                        1 => 0.5,
                        _ => 0.75,
                    };
                    lo_v + frac * (hi_v - lo_v)
                }
                ref other => {
                    return Err(format!(
                        "unsupported support {other:?} for audit probe on `{}`",
                        var.name
                    ));
                }
            };
            probe.push(val);
        }
    }

    let d = posterior.layout().total_dim;
    let mut grad = vec![0.0_f64; d];
    let mut evaluator = posterior.evaluator();
    let mut max_disc = 0.0_f64;

    for probe_theta in &probes {
        let (q, total_log_jac) = if posterior.layout().unconstrained {
            ppl_constrain_to_unconstrained(plan, probe_theta)?
        } else {
            (probe_theta.clone(), 0.0)
        };
        let logp_marg = match evaluator.value_grad(&q, &mut grad) {
            Outcome::Finite(v) => v - total_log_jac,
            Outcome::OutsideSupport => {
                return Err("audit probe landed outside support".to_owned());
            }
            Outcome::Fault { kind, message, .. } => {
                return Err(format!("reduced evaluator fault ({kind}): {message}"));
            }
        };

        let mut block_moments = Vec::with_capacity(plan.eliminations.len());
        for b_idx in 0..plan.eliminations.len() {
            block_moments.push(posterior.conditional_moments(&q, b_idx)?);
        }

        for z_shift in [0.0_f64, 0.75_f64, -1.3_f64] {
            let mut ref_params = ParamEnv::new();
            for (var, &val) in vars.iter().zip(probe_theta) {
                ref_params.reals.insert(var.name.clone(), vec![val]);
            }
            let mut logp_cond = 0.0_f64;
            for (b_idx, elim) in plan.eliminations.iter().enumerate() {
                let moments = &block_moments[b_idx];
                let mut alpha = Vec::with_capacity(moments.len());
                for (g, &(m, s)) in moments.iter().enumerate() {
                    let sign = if g % 2 == 0 { 1.0 } else { -1.0 };
                    #[allow(clippy::cast_precision_loss)]
                    let wave = 0.35 * ((g % 5) as f64 - 2.0);
                    let a = m + s * (z_shift * sign + wave);
                    logp_cond += ppl_normal_logpdf(a, m, s);
                    alpha.push(a);
                }
                ref_params.reals.insert(elim.eliminated_name.clone(), alpha);
            }
            let logp_ref = match interp.eval_log_density(&ref_data, &ref_params) {
                Outcome::Finite(v) => v,
                Outcome::OutsideSupport => {
                    return Err("Reference Interpreter reported OutsideSupport at probe".to_owned());
                }
                Outcome::Fault { kind, message, .. } => {
                    return Err(format!("Reference Interpreter fault ({kind}): {message}"));
                }
            };
            let disc = (logp_ref - (logp_marg + logp_cond)).abs();
            if !disc.is_finite() {
                return Err("non-finite audit discrepancy".to_owned());
            }
            if disc > max_disc {
                max_disc = disc;
            }
        }
    }

    Ok(max_disc)
}

fn ppl_verify_plan_certs(plan: &CompiledPlan) -> Result<Vec<Value>, String> {
    let steps = plan
        .replay_certificates()
        .map_err(|e| format!("certificate verification failed: {e}"))?;
    Ok(steps
        .into_iter()
        .map(|step| {
            json!({
                "pass": step.pass,
                "rule_id": step.certificate.rule_id,
                "theorem": step.certificate.theorem,
                "digest": step.certificate.digest.to_hex(),
                "eliminated": step.target,
                "verified": true,
            })
        })
        .collect())
}

/// Parse, lower, and Pass-0 check a `.num` source string, returning JSON.
#[pyfunction]
#[pyo3(signature = (source, model=None))]
fn ppl_check(source: &str, model: Option<&str>) -> PyResult<String> {
    let doc = match compile_source(source, &ModuleRegistry::new(), model) {
        Ok(m) => {
            let hash = m.content_hash().to_hex();
            let param_count = m.vars.iter().filter(|v| v.kind == VarKind::Param).count();
            let data_count = m.vars.iter().filter(|v| v.kind == VarKind::Data).count();
            let det_count = m
                .vars
                .iter()
                .filter(|v| v.kind == VarKind::Deterministic)
                .count();
            let dims: Vec<&str> = m.dims.iter().map(|d| d.name.as_str()).collect();
            json!({
                "ok": true,
                "model": m.name,
                "module": m.module,
                "hash": hash,
                "model_hash": hash,
                "dims": dims,
                "data_vars": data_count,
                "params": param_count,
                "deterministics": det_count,
                "factors": m.factors.len(),
                "emits": m.emits.len(),
            })
        }
        Err(err) => ppl_compile_error_json(&err),
    };
    serde_json::to_string(&doc).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// Canonically format a `.num` source string.
#[pyfunction]
fn ppl_format(source: &str) -> PyResult<String> {
    format_source(source).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Compile a `.num` model and return its RFC `explain()` report as JSON.
#[pyfunction]
#[pyo3(signature = (source, data_json="{}", model=None, optimize=6))]
fn ppl_explain(
    source: &str,
    data_json: &str,
    model: Option<&str>,
    optimize: u8,
) -> PyResult<String> {
    let m = compile_source(source, &ModuleRegistry::new(), model)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let dim_sizes = if data_json.trim().is_empty() {
        BTreeMap::new()
    } else {
        ppl_parse_bound_data(data_json, &m)
            .map_err(PyValueError::new_err)?
            .dim_sizes
    };
    let t0 = Instant::now();
    let plan = compile_plan(
        &m,
        CompileOptions {
            optimize,
            certified: true,
        },
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let compile_us = u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);
    let explain_text = plan.explain(&dim_sizes);
    let orig_dim = ppl_count_state_coords(&plan.pre_density.state_vars, &plan.model, &dim_sizes);
    let reduced_dim =
        ppl_count_state_coords(&plan.post_constrained.state_vars, &plan.model, &dim_sizes);
    let mut fp_iter = plan.fp_stabilizations.iter();
    let mut hmm_iter = plan.hmm_marginals.iter();
    let mut elim_iter = plan.eliminations.iter();
    let mut mv_iter = plan.mv_eliminations.iter();
    let mut nc_iter = plan.non_centerings.iter();
    let decisions: Vec<Value> = plan
        .decisions
        .iter()
        .map(|d| {
            let status = match d.status {
                DecisionStatus::Fired => "fired",
                DecisionStatus::Refused => "refused",
                DecisionStatus::Skipped => "skipped",
            };
            let rule_str = d.rule.to_string();
            let cert_digest = if d.status == DecisionStatus::Fired {
                match (d.pass, rule_str.as_str()) {
                    (1, RULE_FP_STABILIZE) => {
                        fp_iter.next().map(|item| item.certificate.digest.to_hex())
                    }
                    (3, RULE_HMM_MARGINAL) => {
                        hmm_iter.next().map(|item| item.certificate.digest.to_hex())
                    }
                    (4, RULE_LOGQUAD_BLOCK_DIAG) => elim_iter
                        .next()
                        .map(|item| item.certificate.digest.to_hex()),
                    (4, RULE_LOGQUAD_BLOCK_DIAG_MV) => {
                        mv_iter.next().map(|item| item.certificate.digest.to_hex())
                    }
                    (5, RULE_NON_CENTER) => {
                        nc_iter.next().map(|item| item.certificate.digest.to_hex())
                    }
                    _ => None,
                }
            } else {
                None
            };
            json!({
                "pass": d.pass,
                "rule": rule_str,
                "status": status,
                "reason": d.reason,
                "predicted_cost": d.predicted_cost,
                "certificate_digest": cert_digest,
            })
        })
        .collect();
    let doc = json!({
        "model": m.name,
        "optimize": optimize,
        "model_hash": plan.model_hash.to_hex(),
        "orig_dim": orig_dim,
        "reduced_dim": reduced_dim,
        "compile_us": compile_us,
        "explain": explain_text,
        "decisions": decisions,
    });
    serde_json::to_string(&doc).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// Compile, certify, sample via Cascade NUTS, and return a serialized `numfit/v1` JSON artifact.
#[pyfunction]
#[pyo3(signature = (source, data_json, model=None, chains=4, warmup=200, draws=200, seed=42))]
#[allow(clippy::too_many_arguments)]
fn ppl_sample(
    py: Python<'_>,
    source: &str,
    data_json: &str,
    model: Option<&str>,
    chains: usize,
    warmup: usize,
    draws: usize,
    seed: u64,
) -> PyResult<String> {
    py.detach(|| {
        let canonical = format_source(source).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let m = compile_source(&canonical, &ModuleRegistry::new(), model)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let bound = ppl_parse_bound_data(data_json, &m).map_err(PyValueError::new_err)?;
        let plan = compile_plan(&m, CompileOptions::default())
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let certs = ppl_verify_plan_certs(&plan).map_err(PyRuntimeError::new_err)?;
        let explain_text = plan.explain(&bound.dim_sizes);
        let model_hash = plan.model_hash.to_hex();
        let dim_sizes = bound.dim_sizes.clone();
        let posterior = ReducedPosterior::bind(plan, &bound).map_err(PyValueError::new_err)?;
        let cfg = SampleConfig {
            n_chains: chains,
            n_warmup: warmup,
            n_draws: draws,
            seed,
        };
        let output =
            sample_posterior(&posterior, &cfg, &m.name).map_err(PyRuntimeError::new_err)?;
        let fit = NumFit::from_sample_result(
            m.name,
            model_hash,
            canonical,
            dim_sizes,
            explain_text,
            certs.len(),
            &cfg,
            &output,
        )
        .map_err(PyRuntimeError::new_err)?;
        fit.to_json_string().map_err(PyRuntimeError::new_err)
    })
}

fn ppl_parse_primed_bounds(json: &str) -> Result<BTreeMap<String, (f64, f64)>, String> {
    let mut bounds = BTreeMap::new();
    let trimmed = json.trim();
    if trimmed.is_empty() || trimmed == "null" {
        return Ok(bounds);
    }
    let val: Value =
        serde_json::from_str(trimmed).map_err(|e| format!("invalid primed_bounds JSON: {e}"))?;
    if val.is_null() {
        return Ok(bounds);
    }
    let obj = val.as_object().ok_or_else(|| {
        "primed_bounds JSON must be an object mapping param -> [lo, hi]".to_owned()
    })?;
    for (param, entry) in obj {
        let arr = entry
            .as_array()
            .ok_or_else(|| format!("primed_bounds.{param} must be a 2-element array [lo, hi]"))?;
        if arr.len() != 2 {
            return Err(format!(
                "primed_bounds.{param} must have exactly 2 elements [lo, hi], got {}",
                arr.len()
            ));
        }
        let lo = arr[0]
            .as_f64()
            .ok_or_else(|| format!("primed_bounds.{param}[0] must be a finite number"))?;
        let hi = arr[1]
            .as_f64()
            .ok_or_else(|| format!("primed_bounds.{param}[1] must be a finite number"))?;
        if !(lo.is_finite() && hi.is_finite() && lo <= hi) {
            return Err(format!(
                "primed_bounds.{param} must be finite with lo <= hi, got [{lo}, {hi}]"
            ));
        }
        bounds.insert(param.clone(), (lo, hi));
    }
    Ok(bounds)
}

/// Run Simulation-Based Calibration (Talts / Säilynoja / Modrák + Primed-Prior & Posterior SBC).
#[pyfunction]
#[pyo3(signature = (source, data_json, model=None, sims=24, chains=2, warmup=80, draws=80, seed=42, primed_bounds_json=None, mode="prior"))]
#[allow(clippy::too_many_arguments)]
fn ppl_sbc(
    py: Python<'_>,
    source: &str,
    data_json: &str,
    model: Option<&str>,
    sims: usize,
    chains: usize,
    warmup: usize,
    draws: usize,
    seed: u64,
    primed_bounds_json: Option<&str>,
    mode: &str,
) -> PyResult<String> {
    let sbc_mode = if mode.eq_ignore_ascii_case("prior") {
        SbcMode::Prior
    } else if mode.eq_ignore_ascii_case("posterior") {
        SbcMode::Posterior
    } else {
        return Err(PyValueError::new_err(format!(
            "invalid SBC mode `{mode}`; expected \"prior\" or \"posterior\""
        )));
    };
    py.detach(|| {
        let m = compile_source(source, &ModuleRegistry::new(), model)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let bound = ppl_parse_bound_data(data_json, &m).map_err(PyValueError::new_err)?;
        let primed_bounds = match primed_bounds_json {
            Some(raw) => ppl_parse_primed_bounds(raw).map_err(PyValueError::new_err)?,
            None => BTreeMap::new(),
        };
        let sample = SampleConfig {
            n_chains: chains,
            n_warmup: warmup,
            n_draws: draws,
            seed,
        };
        let report = match sbc_mode {
            SbcMode::Prior => {
                let cfg = SbcConfig {
                    n_sims: sims,
                    sample,
                    primed_bounds,
                    ..SbcConfig::default()
                };
                run_sbc(&m, &bound, &cfg).map_err(PyRuntimeError::new_err)?
            }
            SbcMode::Posterior => {
                if !primed_bounds.is_empty() {
                    return Err(PyValueError::new_err(
                        "primed_bounds is only supported in prior SBC mode (mode=\"prior\")",
                    ));
                }
                let post_cfg = PosteriorSbcConfig {
                    n_sims: sims,
                    baseline_sample: sample.clone(),
                    refit_sample: sample,
                    ..PosteriorSbcConfig::default()
                };
                run_posterior_sbc(&m, &bound, &post_cfg).map_err(PyRuntimeError::new_err)?
            }
        };
        serde_json::to_string(&report).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    })
}

/// Replay rewrite certificates and run the differential Bayes-factorization audit.
#[pyfunction]
#[pyo3(signature = (source, data_json, model=None))]
fn ppl_audit(
    py: Python<'_>,
    source: &str,
    data_json: &str,
    model: Option<&str>,
) -> PyResult<String> {
    py.detach(|| {
        let m = compile_source(source, &ModuleRegistry::new(), model)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let bound = ppl_parse_bound_data(data_json, &m).map_err(PyValueError::new_err)?;
        let plan = compile_plan(&m, CompileOptions::default())
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let certs = ppl_verify_plan_certs(&plan).map_err(PyRuntimeError::new_err)?;
        let max_diff = ppl_differential_audit(&plan, &bound).map_err(PyRuntimeError::new_err)?;
        let passed = max_diff < PPL_AUDIT_TOL;
        let doc = json!({
            "model": m.name,
            "model_hash": plan.model_hash.to_hex(),
            "passed": passed,
            "max_diff": max_diff,
            "tolerance": PPL_AUDIT_TOL,
            "certificates_verified": certs.len(),
            "certificates": certs,
        });
        serde_json::to_string(&doc).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    })
}

/// Translate supported Stan / `brms` `.stan` code into canonical `.num` and IR metadata JSON.
#[pyfunction]
#[pyo3(signature = (stan_source, module_name=None, model_name=None))]
fn ppl_import_stan(
    stan_source: &str,
    module_name: Option<&str>,
    model_name: Option<&str>,
) -> PyResult<String> {
    let imported = stan_import_to_num(stan_source, model_name.unwrap_or("stan_model"), module_name)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let doc = json!({
        "model_name": imported.model.name,
        "module": imported.model.module,
        "model_hash": imported.model.content_hash().to_hex(),
        "num_source": imported.num_source,
        "warnings": imported.warnings,
        "evidence": "assumed:stan-import",
    });
    serde_json::to_string(&doc).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// Run out-of-sample posterior prediction (`linpred`, `epred`, or `predict`) from a `numfit/v1` artifact.
#[pyfunction]
#[pyo3(signature = (fit_json, newdata_json, allow_new_levels=true, seed=42, kind="predict"))]
fn ppl_predict(
    py: Python<'_>,
    fit_json: &str,
    newdata_json: &str,
    allow_new_levels: bool,
    seed: u64,
    kind: &str,
) -> PyResult<String> {
    let pred_kind = PredictKind::parse(kind).map_err(PyValueError::new_err)?;
    py.detach(|| {
        let fit = NumFit::from_json_str(fit_json).map_err(PyValueError::new_err)?;
        let m = compile_source(
            &fit.num_source,
            &ModuleRegistry::new(),
            Some(&fit.model_name),
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let mut newdata =
            PredictData::from_json_str(newdata_json, &m).map_err(PyValueError::new_err)?;
        newdata.allow_new_levels = allow_new_levels;
        let pred =
            predict_with_kind(&fit, &newdata, pred_kind, seed).map_err(PyRuntimeError::new_err)?;
        serde_json::to_string(&pred).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    })
}

fn ppl_parse_named_loos(named_loos_json: &str) -> Result<Vec<(String, LooResult)>, String> {
    let val: Value = serde_json::from_str(named_loos_json)
        .map_err(|e| format!("invalid named_loos JSON: {e}"))?;
    match val {
        Value::Object(map) => {
            let mut out = Vec::with_capacity(map.len());
            for (name, entry) in map {
                let loo: LooResult = serde_json::from_value(entry)
                    .map_err(|e| format!("invalid LooResult for model `{name}`: {e}"))?;
                out.push((name, loo));
            }
            Ok(out)
        }
        Value::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for (idx, item) in items.into_iter().enumerate() {
                let mut obj = item.as_object().cloned().ok_or_else(|| {
                    format!("named_loos[{idx}] must be an object with `name` and `loo`")
                })?;
                let name = obj
                    .remove("name")
                    .and_then(|v| v.as_str().map(str::to_owned))
                    .ok_or_else(|| format!("named_loos[{idx}] missing string field `name`"))?;
                let loo_val = obj
                    .remove("loo")
                    .ok_or_else(|| format!("named_loos[{idx}] missing object field `loo`"))?;
                let loo: LooResult = serde_json::from_value(loo_val)
                    .map_err(|e| format!("invalid LooResult for model `{name}`: {e}"))?;
                out.push((name, loo));
            }
            Ok(out)
        }
        other => Err(format!(
            "named_loos JSON must be an object or array of {{name, loo}}, got {other}"
        )),
    }
}

/// Compute PSIS-LOO-CV and WAIC diagnostics from a serialized `numfit/v1` artifact and data JSON.
#[pyfunction]
fn ppl_loo(py: Python<'_>, fit_json: &str, data_json: &str) -> PyResult<String> {
    py.detach(|| {
        let fit = NumFit::from_json_str(fit_json).map_err(PyValueError::new_err)?;
        let m = compile_source(
            &fit.num_source,
            &ModuleRegistry::new(),
            Some(&fit.model_name),
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let bound = ppl_parse_bound_data(data_json, &m).map_err(PyValueError::new_err)?;
        let res = compute_loo(&fit, &bound).map_err(PyRuntimeError::new_err)?;
        serde_json::to_string(&res).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    })
}

/// Compare multiple PSIS-LOO results and compute Yao et al. (2018) Bayesian stacking weights.
#[pyfunction]
fn ppl_loo_compare(py: Python<'_>, named_loos_json: &str) -> PyResult<String> {
    py.detach(|| {
        let named = ppl_parse_named_loos(named_loos_json).map_err(PyValueError::new_err)?;
        let compare_refs: Vec<(&str, &LooResult)> = named
            .iter()
            .map(|(name, res)| (name.as_str(), res))
            .collect();
        let loo_refs: Vec<&LooResult> = named.iter().map(|(_, res)| res).collect();
        let comparison = loo_compare(&compare_refs).map_err(PyValueError::new_err)?;
        let weights = stacking_weights(&loo_refs).map_err(PyValueError::new_err)?;
        let weight_map: BTreeMap<String, f64> = named
            .iter()
            .zip(weights)
            .map(|((name, _), w)| (name.clone(), w))
            .collect();
        let doc = json!({
            "comparison": comparison,
            "stacking_weights": weight_map,
        });
        serde_json::to_string(&doc).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    })
}

/// Compute Kallioinen et al. (2024) `priorsense` power-scaling sensitivity diagnostics.
#[pyfunction]
#[pyo3(signature = (fit_json, data_json, alpha=DEFAULT_POWER_SCALE_ALPHA))]
fn ppl_priorsense(py: Python<'_>, fit_json: &str, data_json: &str, alpha: f64) -> PyResult<String> {
    if !alpha.is_finite() || alpha <= 1.0 {
        return Err(PyValueError::new_err(format!(
            "power-scaling exponent `alpha` must be finite and > 1.0, got {alpha}"
        )));
    }
    py.detach(|| {
        let fit = NumFit::from_json_str(fit_json).map_err(PyValueError::new_err)?;
        let m = compile_source(
            &fit.num_source,
            &ModuleRegistry::new(),
            Some(&fit.model_name),
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let bound = ppl_parse_bound_data(data_json, &m).map_err(PyValueError::new_err)?;
        let res = power_scale_sensitivity(&fit, &bound, alpha).map_err(PyRuntimeError::new_err)?;
        serde_json::to_string(&res).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    })
}

#[pymodule]
fn _numenomics(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(run_nuts_golden, m)?)?;
    m.add_function(wrap_pyfunction!(run_importance_golden, m)?)?;
    m.add_function(wrap_pyfunction!(run_jet_sheaf_golden, m)?)?;
    m.add_function(wrap_pyfunction!(run_coalescence_golden, m)?)?;
    m.add_function(wrap_pyfunction!(run_stan_nuts, m)?)?;
    m.add_function(wrap_pyfunction!(ppl_check, m)?)?;
    m.add_function(wrap_pyfunction!(ppl_format, m)?)?;
    m.add_function(wrap_pyfunction!(ppl_explain, m)?)?;
    m.add_function(wrap_pyfunction!(ppl_sample, m)?)?;
    m.add_function(wrap_pyfunction!(ppl_sbc, m)?)?;
    m.add_function(wrap_pyfunction!(ppl_audit, m)?)?;
    m.add_function(wrap_pyfunction!(ppl_import_stan, m)?)?;
    m.add_function(wrap_pyfunction!(ppl_predict, m)?)?;
    m.add_function(wrap_pyfunction!(ppl_loo, m)?)?;
    m.add_function(wrap_pyfunction!(ppl_loo_compare, m)?)?;
    m.add_function(wrap_pyfunction!(ppl_priorsense, m)?)?;
    Ok(())
}

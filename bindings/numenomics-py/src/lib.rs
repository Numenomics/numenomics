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

use std::ffi::c_void;
use std::sync::Arc;

use numenomics_core::golden::{CorrelatedGaussian, NealsFunnel, Rosenbrock2D, StandardNormal, StudentT};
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
use numpy::npyffi::{
    NPY_ARRAY_F_CONTIGUOUS, NPY_ARRAY_WRITEABLE, NPY_TYPES, NpyTypes, PY_ARRAY_API, PyArrayObject,
    get_type_object, npy_intp,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyDict};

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
            return Err(PyRuntimeError::new_err("PyArray_DescrFromType returned null"));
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
            return Err(PyRuntimeError::new_err("PyArray_NewFromDescr returned null"));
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
            return Err(PyRuntimeError::new_err("PyArray_DescrFromType returned null"));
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
            return Err(PyRuntimeError::new_err("PyArray_NewFromDescr returned null"));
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
            return Err(PyRuntimeError::new_err("PyArray_DescrFromType returned null"));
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
            return Err(PyRuntimeError::new_err("PyArray_NewFromDescr returned null"));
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
        return Err(PyRuntimeError::new_err("expected WeightedParticles payload"));
    };
    let out = PyDict::new(py);
    out.set_item(
        "particles",
        arc_2d_to_readonly_numpy(py, Arc::clone(&data.particles), data.n_particles, data.n_params)?,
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
            let t = StudentT::new(dim, 6.0)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            run_importance_for_oracle(&t, n_particles, seed)
        }
        "rosenbrock" => {
            let t = Rosenbrock2D::default();
            run_importance_for_oracle(&t, n_particles, seed)
        }
        other => Err(PyValueError::new_err(format!("unknown golden target '{other}'"))),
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
            other => Err(PyValueError::new_err(format!("unknown golden target '{other}'"))),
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
        other => Err(PyValueError::new_err(format!("unknown golden target '{other}'"))),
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
        let oracle = BridgeStanOracle::open(cfg)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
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

#[pymodule]
fn _numenomics(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(run_nuts_golden, m)?)?;
    m.add_function(wrap_pyfunction!(run_importance_golden, m)?)?;
    m.add_function(wrap_pyfunction!(run_jet_sheaf_golden, m)?)?;
    m.add_function(wrap_pyfunction!(run_coalescence_golden, m)?)?;
    m.add_function(wrap_pyfunction!(run_stan_nuts, m)?)?;
    Ok(())
}

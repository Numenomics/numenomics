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

use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::sync::Arc;
use std::time::Instant;

use numenomics_core::golden::{
    CorrelatedGaussian, NealsFunnel, Rosenbrock2D, StandardNormal, StudentT,
};
use numenomics_core::oracle::{
    CapabilitySet, DensityEvaluator, DensityOracle, DensitySemantics, DerivativeSource,
    EvalOutcome, ExecutionAffinity, GradEvaluator, LocalOracle, OracleDescriptor, OracleError,
    OracleKind, SyncOracle,
};
use numenomics_core::plan::{ExecutionDevice, InferencePlan};
use numenomics_core::result::{ChainDrawsArchive, InferenceResult, ResultPayload};
use numenomics_engine::{
    BridgeStanConfig, BridgeStanOracle, CoalescenceConfig, JetSheafConfig, NutsConfig,
    run_coalescence_parallel, run_importance_defensive, run_jet_sheaf_fd_fallback,
    run_jet_sheaf_local, run_nuts_local_with_config, run_nuts_parallel,
};
use numenomics_lower::fit::parse_json_tensor_f64;
use numenomics_lower::{
    DEFAULT_POWER_SCALE_ALPHA, InferenceMode, LooResult, NumFit, PointwiseLogLik,
    PosteriorSbcConfig, PplLaplaceOptions, PplOptimizeOptions, PplPathfinderOptions, PredictData,
    PredictKind, SampleConfig, SampleOptions, SbcConfig, SbcMode, TargetEssConfig,
    TargetEssExtensionMode, TargetEssTopologyPreference, attach_emits, audit_plan, compute_loo,
    laplace_posterior, loo_compare, normalize_explain_dim_header, optimize_posterior,
    parse_bound_data_str, parse_named_loos_str, pathfinder_posterior, power_scale_sensitivity,
    predict_with_kind, replay_plan_certificates, run_posterior_sbc, run_sbc,
    sample_reduced_posterior_with_options, stacking_weights, try_count_reduced_coords,
    try_count_state_coords,
};
use numenomics_model::{DecisionStatus, FactorKind, FactorRole, Model, Outcome, VarKind};
use numenomics_passes::{
    BoundData, CompileOptions, CompiledPlan, ReducedPosterior, compile_plan_for_data,
};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_stan_import::import_stan as stan_import_to_num;
use numenomics_syntax::{CompileError, ModuleRegistry, compile_source, format_source};
use numpy::npyffi::{
    NPY_ARRAY_F_CONTIGUOUS, NPY_ARRAY_WRITEABLE, NPY_TYPES, NpyTypes, PY_ARRAY_API, PyArrayObject,
    get_type_object, npy_intp,
};
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyDict};
use serde_json::{Value, json};

mod sbi_py;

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
    out.set_item("mcse", &diagnostics.mcse)?;
    out.set_item("e_bfmi", &diagnostics.e_bfmi)?;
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

fn ppl_parse_bound_data(data_json: &str, model: &Model) -> Result<BoundData, String> {
    parse_bound_data_str(data_json, model)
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
    let bound = if data_json.trim().is_empty() {
        BoundData::new()
    } else {
        ppl_parse_bound_data(data_json, &m).map_err(PyValueError::new_err)?
    };
    let dim_sizes = &bound.dim_sizes;
    let t0 = Instant::now();
    let plan = compile_plan_for_data(
        &m,
        CompileOptions {
            optimize,
            certified: true,
            ..CompileOptions::default()
        },
        Some(&bound),
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let compile_us = u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);
    let (certs, _) = replay_plan_certificates(&plan).map_err(PyRuntimeError::new_err)?;
    let orig_dim = try_count_state_coords(&plan.pre_density.state_vars, &plan.model, dim_sizes);
    let reduced_dim = try_count_reduced_coords(&plan, dim_sizes);
    let explain_text =
        normalize_explain_dim_header(&plan.explain(dim_sizes), orig_dim, reduced_dim);
    let mut cert_digests: BTreeMap<(u8, String), VecDeque<String>> = BTreeMap::new();
    for step in plan.certificate_steps() {
        cert_digests
            .entry((step.pass, step.certificate.rule_id.clone()))
            .or_default()
            .push_back(step.certificate.digest.to_hex());
    }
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
                cert_digests
                    .get_mut(&(d.pass, rule_str.clone()))
                    .and_then(VecDeque::pop_front)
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
        "certificates_verified": certs.len(),
        "explain": explain_text,
        "decisions": decisions,
    });
    serde_json::to_string(&doc).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

fn ppl_normalized_explain_text(plan: &CompiledPlan, bound: &BoundData) -> String {
    let orig_dim =
        try_count_state_coords(&plan.pre_density.state_vars, &plan.model, &bound.dim_sizes);
    let reduced_dim = try_count_reduced_coords(plan, &bound.dim_sizes);
    normalize_explain_dim_header(&plan.explain(&bound.dim_sizes), orig_dim, reduced_dim)
}

/// Compile, certify, and sample/approximate a `.num` model (`mode = "cascade"` [default],
/// `"nuts"`, `"pathfinder"`, `"laplace"`, or `"optimize"`), returning a `numfit/v1` JSON artifact.
///
/// Optional `target_ess` (`>= 100`, e.g. `400`), `target_ess_mode` (`"discard-and-double"` |
/// `"independent-pilot"` | `"bounded-geometric"`), and `topology` (`"auto"` | `"single-chain"` |
/// `"lockstep-w4"` | `"gpu-many-chain"`) enable `#392` Part 2 zero-bias adaptive-horizon sampling.
#[pyfunction]
#[pyo3(signature = (source, data_json, model=None, chains=4, warmup=200, draws=200, seed=42, mode="cascade", target_ess=None, target_ess_mode=None, topology=None))]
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
    mode: &str,
    target_ess: Option<u64>,
    target_ess_mode: Option<&str>,
    topology: Option<&str>,
) -> PyResult<String> {
    let inf_mode = InferenceMode::parse(mode).map_err(PyValueError::new_err)?;
    let parsed_te_mode = target_ess_mode
        .map(TargetEssExtensionMode::parse_flexible)
        .transpose()
        .map_err(PyValueError::new_err)?;
    let parsed_topo = topology
        .map(TargetEssTopologyPreference::parse_flexible)
        .transpose()
        .map_err(PyValueError::new_err)?;
    let target_ess_config =
        if target_ess.is_some() || parsed_te_mode.is_some() || parsed_topo.is_some() {
            let mut te = TargetEssConfig::with_target_ess(target_ess.unwrap_or(400));
            if let Some(m) = parsed_te_mode {
                te.extension_mode = m;
            }
            if let Some(t) = parsed_topo {
                te.topology = t;
            }
            te.validate().map_err(PyValueError::new_err)?;
            Some(te)
        } else {
            None
        };
    py.detach(|| {
        let canonical = format_source(source).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let m = compile_source(&canonical, &ModuleRegistry::new(), model)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let bound = ppl_parse_bound_data(data_json, &m).map_err(PyValueError::new_err)?;
        let plan = compile_plan_for_data(&m, CompileOptions::default(), Some(&bound))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let (certs, _) = replay_plan_certificates(&plan).map_err(PyRuntimeError::new_err)?;
        let explain_text = ppl_normalized_explain_text(&plan, &bound);
        let model_hash = plan.model_hash.to_hex();
        let dim_sizes = bound.dim_sizes.clone();
        let posterior = ReducedPosterior::bind(plan, &bound).map_err(PyValueError::new_err)?;
        let sample_opts = SampleOptions {
            n_chains: chains,
            n_warmup: warmup,
            n_draws: draws,
            seed,
            mode: inf_mode,
            target_ess,
            target_ess_config,
        };
        let (mut output, meta) =
            sample_reduced_posterior_with_options(&posterior, Some(&bound), &sample_opts, &m.name)
                .map_err(PyRuntimeError::new_err)?;
        let base_cfg = sample_opts.to_sample_config();
        let effective_cfg = meta.effective_sample_config(&base_cfg);
        attach_emits(&m, &bound, &effective_cfg, &mut output).map_err(PyRuntimeError::new_err)?;
        let fit = NumFit::from_sample_result(
            m.name,
            model_hash,
            canonical,
            dim_sizes,
            explain_text,
            certs.len(),
            &effective_cfg,
            &output,
        )
        .map_err(PyRuntimeError::new_err)?
        .with_engine_meta(&meta);
        fit.to_json_string().map_err(PyRuntimeError::new_err)
    })
}

/// Compute an L-BFGS MAP (`jacobian=True`) or constrained penalized-MLE (`jacobian=False`)
/// point estimate, returning serialized `OptimizeResult` JSON.
#[pyfunction]
#[pyo3(signature = (source, data_json="{}", model=None, jacobian=true, max_iters=500, grad_tol=1e-8, seed=42))]
#[allow(clippy::too_many_arguments)]
fn ppl_optimize(
    py: Python<'_>,
    source: &str,
    data_json: &str,
    model: Option<&str>,
    jacobian: bool,
    max_iters: usize,
    grad_tol: f64,
    seed: u64,
) -> PyResult<String> {
    py.detach(|| {
        let canonical = format_source(source).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let m = compile_source(&canonical, &ModuleRegistry::new(), model)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let bound = ppl_parse_bound_data(data_json, &m).map_err(PyValueError::new_err)?;
        let plan = compile_plan_for_data(&m, CompileOptions::default(), Some(&bound))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let (certs, _) = replay_plan_certificates(&plan).map_err(PyRuntimeError::new_err)?;
        let posterior = ReducedPosterior::bind(plan, &bound).map_err(PyValueError::new_err)?;
        let opts = PplOptimizeOptions {
            jacobian,
            max_iters,
            grad_tol,
            seed,
        };
        let res = optimize_posterior(&m, &posterior, &bound, certs.len(), &opts)
            .map_err(PyRuntimeError::new_err)?;
        serde_json::to_string(&res).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    })
}

/// Compute a Laplace Gaussian approximation at the MAP mode (unconditionally including the
/// Pass 6 support bijector log-Jacobian), returning a `numfit/v1` JSON artifact.
#[pyfunction]
#[pyo3(signature = (source, data_json="{}", model=None, draws=1000, max_iters=500, grad_tol=1e-8, seed=42))]
#[allow(clippy::too_many_arguments)]
fn ppl_laplace(
    py: Python<'_>,
    source: &str,
    data_json: &str,
    model: Option<&str>,
    draws: usize,
    max_iters: usize,
    grad_tol: f64,
    seed: u64,
) -> PyResult<String> {
    py.detach(|| {
        let canonical = format_source(source).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let m = compile_source(&canonical, &ModuleRegistry::new(), model)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let bound = ppl_parse_bound_data(data_json, &m).map_err(PyValueError::new_err)?;
        let plan = compile_plan_for_data(&m, CompileOptions::default(), Some(&bound))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let (certs, _) = replay_plan_certificates(&plan).map_err(PyRuntimeError::new_err)?;
        let explain_text = ppl_normalized_explain_text(&plan, &bound);
        let posterior = ReducedPosterior::bind(plan, &bound).map_err(PyValueError::new_err)?;
        let opts = PplLaplaceOptions {
            n_draws: draws,
            seed,
            max_iters,
            grad_tol,
        };
        let (fit, _, _) = laplace_posterior(
            &m,
            &canonical,
            &posterior,
            &bound,
            explain_text,
            certs.len(),
            &opts,
        )
        .map_err(PyRuntimeError::new_err)?;
        fit.to_json_string().map_err(PyRuntimeError::new_err)
    })
}

/// Run multi-path Pathfinder with PSIS resampling, returning a `numfit/v1` JSON artifact.
#[pyfunction]
#[pyo3(signature = (source, data_json="{}", model=None, paths=4, draws=1000, draws_per_path=0, max_evals_per_path=0, seed=42))]
#[allow(clippy::too_many_arguments)]
fn ppl_pathfinder(
    py: Python<'_>,
    source: &str,
    data_json: &str,
    model: Option<&str>,
    paths: usize,
    draws: usize,
    draws_per_path: usize,
    max_evals_per_path: usize,
    seed: u64,
) -> PyResult<String> {
    py.detach(|| {
        let canonical = format_source(source).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let m = compile_source(&canonical, &ModuleRegistry::new(), model)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let bound = ppl_parse_bound_data(data_json, &m).map_err(PyValueError::new_err)?;
        let plan = compile_plan_for_data(&m, CompileOptions::default(), Some(&bound))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let (certs, _) = replay_plan_certificates(&plan).map_err(PyRuntimeError::new_err)?;
        let explain_text = ppl_normalized_explain_text(&plan, &bound);
        let posterior = ReducedPosterior::bind(plan, &bound).map_err(PyValueError::new_err)?;
        let opts = PplPathfinderOptions {
            n_paths: paths,
            n_draws: draws,
            draws_per_path,
            max_evals_per_path,
            seed,
        };
        let (fit, _, _) = pathfinder_posterior(
            &m,
            &canonical,
            &posterior,
            &bound,
            explain_text,
            certs.len(),
            &opts,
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
        let plan = compile_plan_for_data(&m, CompileOptions::default(), Some(&bound))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let report = audit_plan(&plan, &bound).map_err(PyRuntimeError::new_err)?;
        serde_json::to_string(&report).map_err(|e| PyRuntimeError::new_err(e.to_string()))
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
    parse_named_loos_str(named_loos_json)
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

fn bound_to_ref_data(bound: &BoundData) -> DataEnv {
    DataEnv {
        dim_sizes: bound.dim_sizes.clone(),
        reals: bound.reals.clone(),
        ints: bound.ints.clone(),
    }
}

fn ppl_parse_params(params_json: &str) -> Result<ParamEnv, String> {
    let val: Value =
        serde_json::from_str(params_json).map_err(|e| format!("invalid params JSON: {e}"))?;
    let obj = val
        .as_object()
        .ok_or_else(|| "JSON params root must be an object".to_owned())?;
    let mut env = ParamEnv::new();
    for (key, item) in obj {
        let reals = match item {
            Value::Array(_) => parse_json_tensor_f64(item, key)?.0,
            Value::Number(n) => {
                let f = n
                    .as_f64()
                    .ok_or_else(|| format!("expected number for `{key}`, got {n}"))?;
                if !f.is_finite() {
                    return Err(format!("non-finite number for `{key}`"));
                }
                vec![f]
            }
            other => {
                return Err(format!("expected number or array for `{key}`, got {other}"));
            }
        };
        env.reals.insert(key.clone(), reals);
    }
    Ok(env)
}

/// Evaluate exact constrained joint log-density `log p(params, data)` of a `.num` model via
/// `numenomics-ref`'s zero-shared-kernel `RefInterpreter`.
#[pyfunction]
#[pyo3(signature = (source, data_json, params_json, model=None))]
fn ppl_log_density(
    py: Python<'_>,
    source: &str,
    data_json: &str,
    params_json: &str,
    model: Option<&str>,
) -> PyResult<String> {
    py.detach(|| {
        let m = compile_source(source, &ModuleRegistry::new(), model)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let bound = ppl_parse_bound_data(data_json, &m).map_err(PyValueError::new_err)?;
        let params = ppl_parse_params(params_json).map_err(PyValueError::new_err)?;
        let ref_data = bound_to_ref_data(&bound);
        let outcome = RefInterpreter::new(&m).eval_log_density(&ref_data, &params);
        let doc = match outcome {
            Outcome::Finite(v) => json!({ "status": "finite", "log_density": v }),
            Outcome::OutsideSupport => json!({ "status": "outside_support" }),
            Outcome::Fault {
                kind,
                message,
                site,
            } => json!({
                "status": "fault",
                "kind": format!("{kind}"),
                "site": site.to_string(),
                "message": message,
            }),
        };
        serde_json::to_string(&doc).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    })
}

fn observed_factor_name(model: &Model, value_expr: numenomics_model::ExprId, idx: usize) -> String {
    let mut cur = value_expr;
    loop {
        let Some(node) = model.exprs.get(cur) else {
            return format!("obs_{idx}");
        };
        match &node.kind {
            numenomics_model::ExprKind::Atom {
                atom: numenomics_model::Atom::Ref(vid),
                ..
            } => {
                return model
                    .var(*vid)
                    .map_or_else(|| format!("obs_{idx}"), |v| v.name.clone());
            }
            numenomics_model::ExprKind::Gather { source, .. } => cur = *source,
            _ => return format!("obs_{idx}"),
        }
    }
}

/// Evaluate pointwise observed log-likelihoods for every draw in a serialized `numfit/v1` artifact.
#[pyfunction]
fn ppl_log_likelihood(py: Python<'_>, fit_json: &str, data_json: &str) -> PyResult<String> {
    py.detach(|| {
        let fit = NumFit::from_json_str(fit_json).map_err(PyValueError::new_err)?;
        let m = compile_source(
            &fit.num_source,
            &ModuleRegistry::new(),
            Some(&fit.model_name),
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let bound = ppl_parse_bound_data(data_json, &m).map_err(PyValueError::new_err)?;
        let ref_data = bound_to_ref_data(&bound);

        // Map each parameter variable to its ordered column indices in `fit.draws`.
        let mut var_cols: Vec<(String, Vec<usize>)> = Vec::new();
        for var in &m.vars {
            if var.kind != VarKind::Param {
                continue;
            }
            let prefix = format!("{}[", var.name);
            let mut cols: Vec<usize> = Vec::new();
            for (c, col_name) in fit.param_names.iter().enumerate() {
                if col_name == &var.name || col_name.starts_with(&prefix) {
                    cols.push(c);
                }
            }
            if !cols.is_empty() {
                var_cols.push((var.name.clone(), cols));
            }
        }

        // Collect observed factor names in model factor order.
        let mut factor_names: Vec<String> = Vec::new();
        let mut seen_counts: BTreeMap<String, usize> = BTreeMap::new();
        for (idx, factor) in m.factors.iter().enumerate() {
            if let FactorKind::Dist {
                value,
                role: FactorRole::Observed,
                ..
            } = &factor.kind
            {
                let base = observed_factor_name(&m, *value, idx);
                let count = seen_counts.entry(base.clone()).or_insert(0);
                let unique = if *count == 0 {
                    base
                } else {
                    format!("{base}_{count}")
                };
                *count += 1;
                factor_names.push(unique);
            }
        }

        let n_draws = fit.draws.len();
        let mut by_name: BTreeMap<String, Vec<Vec<f64>>> = BTreeMap::new();
        for name in &factor_names {
            by_name.insert(name.clone(), Vec::with_capacity(n_draws));
        }

        for row in &fit.draws {
            let mut params = ParamEnv::new();
            for (vname, cols) in &var_cols {
                let vals: Vec<f64> = cols.iter().map(|&c| row[c]).collect();
                params.reals.insert(vname.clone(), vals);
            }
            let res = PointwiseLogLik
                .eval(&m, &ref_data, &params)
                .map_err(PyRuntimeError::new_err)?;
            for (name, (_, vals)) in factor_names.iter().zip(res.by_factor) {
                if let Some(slot) = by_name.get_mut(name) {
                    slot.push(vals);
                }
            }
        }

        let doc = json!({
            "chains": fit.chains,
            "draws_per_chain": fit.draws_per_chain,
            "obs_names": factor_names,
            "log_likelihood": by_name,
        });
        serde_json::to_string(&doc).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    })
}

/// Caller-thread `DensityOracle` wrapping a Python `value_and_grad(theta_1d) -> (lp, grad_1d)`
/// callback (e.g. `jax.jit(jax.value_and_grad(log_prob_fn))`) for black-box NUTS sampling.
///
/// When `offset` is `Some(q0)`, NUTS operates in the translated coordinates `u = theta - q0`
/// (exact unit-Jacobian isometry, `log |det J| = 0`, unchanged gradients) so chains initialize
/// jittered around `q0` instead of the origin, and returned draws are shifted back by `+ q0`.
struct PyCallbackOracle<'py> {
    py: Python<'py>,
    callback: Bound<'py, PyAny>,
    descriptor: OracleDescriptor,
    offset: Option<Vec<f64>>,
}

struct PyCallbackEvaluator<'a, 'py> {
    py: Python<'py>,
    callback: &'a Bound<'py, PyAny>,
    dim: usize,
    offset: Option<&'a [f64]>,
}

impl LocalOracle for PyCallbackOracle<'_> {
    fn descriptor(&self) -> OracleDescriptor {
        self.descriptor.clone()
    }
}

impl DensityOracle for PyCallbackOracle<'_> {
    type Evaluator<'a>
        = PyCallbackEvaluator<'a, 'a>
    where
        Self: 'a;

    fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError> {
        Ok(PyCallbackEvaluator {
            py: self.py,
            callback: &self.callback,
            dim: self.descriptor.dim,
            offset: self.offset.as_deref(),
        })
    }
}

impl PyCallbackEvaluator<'_, '_> {
    fn eval_callback(&self, theta: &[f64]) -> Result<(f64, Vec<f64>), OracleError> {
        if theta.len() != self.dim {
            return Err(OracleError::DimensionMismatch {
                expected: self.dim,
                actual: theta.len(),
            });
        }
        let arr = if let Some(off) = self.offset {
            let shifted: Vec<f64> = theta.iter().zip(off.iter()).map(|(t, o)| t + o).collect();
            PyArray1::from_slice(self.py, &shifted)
        } else {
            PyArray1::from_slice(self.py, theta)
        };
        let result = self
            .callback
            .call1((arr,))
            .map_err(|e| OracleError::BackendFailure {
                message: format!("Python log_prob/grad callback raised: {e}"),
            })?;
        let (lp, grad_obj): (f64, Bound<'_, PyAny>) =
            result.extract().map_err(|e| OracleError::BackendFailure {
                message: format!(
                    "Python callback must return (float, 1D float64 array) of length {}: {e}",
                    self.dim
                ),
            })?;
        let grad: Vec<f64> = if let Ok(ro) = grad_obj.extract::<PyReadonlyArray1<'_, f64>>() {
            ro.as_slice()
                .map_err(|e| OracleError::BackendFailure {
                    message: format!("callback gradient array must be contiguous float64: {e}"),
                })?
                .to_vec()
        } else {
            grad_obj
                .extract::<Vec<f64>>()
                .map_err(|e| OracleError::BackendFailure {
                    message: format!("failed to extract float64 gradient vector: {e}"),
                })?
        };
        if grad.len() != self.dim {
            return Err(OracleError::DimensionMismatch {
                expected: self.dim,
                actual: grad.len(),
            });
        }
        Ok((lp, grad))
    }
}

impl DensityEvaluator for PyCallbackEvaluator<'_, '_> {
    fn dim(&self) -> usize {
        self.dim
    }

    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        let (lp, _) = self.eval_callback(theta)?;
        if lp.is_finite() {
            Ok(EvalOutcome::Finite(lp))
        } else {
            Ok(EvalOutcome::OutsideSupport)
        }
    }
}

impl GradEvaluator for PyCallbackEvaluator<'_, '_> {
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        if grad_out.len() != self.dim {
            return Err(OracleError::DimensionMismatch {
                expected: self.dim,
                actual: grad_out.len(),
            });
        }
        let (lp, grad) = self.eval_callback(theta)?;
        if !lp.is_finite() || grad.iter().any(|g| !g.is_finite()) {
            return Ok(EvalOutcome::OutsideSupport);
        }
        grad_out.copy_from_slice(&grad);
        Ok(EvalOutcome::Finite(lp))
    }
}

/// Run Multinomial NUTS on an arbitrary Python `value_and_grad(theta_1d) -> (lp, grad_1d)`
/// callback (such as `jax.jit(jax.value_and_grad(log_prob_fn))`).
#[pyfunction]
#[pyo3(signature = (value_and_grad_fn, dim, n_chains=4, n_warmup=200, n_draws=200, seed=42, param_names=None, target_accept=0.8, max_tree_depth=10, init_position=None))]
#[allow(clippy::too_many_arguments)]
fn run_callback_nuts<'py>(
    py: Python<'py>,
    value_and_grad_fn: Bound<'py, PyAny>,
    dim: usize,
    n_chains: usize,
    n_warmup: usize,
    n_draws: usize,
    seed: u64,
    param_names: Option<Vec<String>>,
    target_accept: f64,
    max_tree_depth: usize,
    init_position: Option<Vec<f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    if dim == 0 {
        return Err(PyValueError::new_err("dim must be >= 1"));
    }
    if n_chains == 0 || n_draws == 0 {
        return Err(PyValueError::new_err(
            "n_chains and n_draws must both be >= 1",
        ));
    }
    if !(0.0 < target_accept && target_accept < 1.0) {
        return Err(PyValueError::new_err(format!(
            "target_accept must be in (0, 1), got {target_accept}"
        )));
    }
    if let Some(ref pos) = init_position {
        if pos.len() != dim {
            return Err(PyValueError::new_err(format!(
                "init_position length {} does not match dim {dim}",
                pos.len()
            )));
        }
        if pos.iter().any(|v| !v.is_finite()) {
            return Err(PyValueError::new_err(
                "init_position must contain only finite numbers",
            ));
        }
    }
    let names = match param_names {
        Some(v) => {
            if v.len() != dim {
                return Err(PyValueError::new_err(format!(
                    "param_names length {} does not match dim {dim}",
                    v.len()
                )));
            }
            v
        }
        None => (0..dim).map(|i| format!("theta[{i}]")).collect(),
    };
    let descriptor = OracleDescriptor {
        name: "jax_callback".to_owned(),
        dim,
        kind: OracleKind::Density(DensitySemantics::exact_lebesgue()),
        affinity: ExecutionAffinity::CallerThreadOnly,
        capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD,
        grad_source: Some(DerivativeSource::ExactAd),
        hessian_source: None,
        param_names: names,
    };
    let oracle = PyCallbackOracle {
        py,
        callback: value_and_grad_fn,
        descriptor,
        offset: init_position.clone(),
    };
    let device = ExecutionDevice::cpu();
    let plan = InferencePlan::nuts(n_chains, n_warmup, n_draws, seed);
    let prepared = plan
        .prepare(&oracle, &device)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let cfg = NutsConfig {
        target_accept,
        max_tree_depth,
        ..NutsConfig::default()
    };
    let result = run_nuts_local_with_config(prepared, &cfg)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    if let Some(ref off) = init_position {
        let ResultPayload::ChainDraws { data, diagnostics } = result.payload() else {
            return Err(PyRuntimeError::new_err("expected ChainDraws payload"));
        };
        let nd = data.n_draws();
        let nc = data.n_chains();
        let np = data.n_params();
        let stride_p = nd * nc;
        let raw_buf = data.draws_unconstrained();
        let mut shifted = vec![0.0_f64; raw_buf.len()];
        for (p, &off_p) in off.iter().enumerate() {
            let base = p * stride_p;
            for idx in 0..stride_p {
                shifted[base + idx] = raw_buf[base + idx] + off_p;
            }
        }
        let shifted_arc: Arc<[f64]> = Arc::from(shifted);
        let out = PyDict::new(py);
        out.set_item(
            "draws",
            arc_draws_to_readonly_numpy(py, shifted_arc, [nd, nc, np])?,
        )?;
        out.set_item("param_names", data.param_names())?;
        out.set_item(
            "diagnostics_json",
            serde_json::to_string(diagnostics)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
        )?;
        out.set_item("n_divergent", diagnostics.n_divergent)?;
        out.set_item("split_rank_rhat", &diagnostics.split_rank_rhat)?;
        out.set_item("ess_bulk", &diagnostics.ess_bulk)?;
        out.set_item("ess_tail", &diagnostics.ess_tail)?;
        out.set_item("mcse", &diagnostics.mcse)?;
        out.set_item("e_bfmi", &diagnostics.e_bfmi)?;
        return Ok(out);
    }
    chain_draws_result_to_py(py, &result)
}

/// Bind a typed columnar tabular JSON payload against a `.num` model's declared data signature.
#[pyfunction]
#[pyo3(signature = (tabular_json, source, model=None, column_map_json=None))]
fn ppl_bind_tabular(
    tabular_json: &str,
    source: &str,
    model: Option<&str>,
    column_map_json: Option<&str>,
) -> PyResult<String> {
    numenomics_lower::bind_tabular_payload_json(tabular_json, source, model, column_map_json)
        .map_err(PyValueError::new_err)
}

/// Bind a typed columnar tabular JSON payload as out-of-sample `newdata` for `predict`.
#[pyfunction]
#[pyo3(signature = (fit_json, tabular_json, column_map_json=None, known_encodings_json=None))]
fn ppl_bind_tabular_predict(
    fit_json: &str,
    tabular_json: &str,
    column_map_json: Option<&str>,
    known_encodings_json: Option<&str>,
) -> PyResult<String> {
    numenomics_lower::bind_tabular_predict_payload_json(
        fit_json,
        tabular_json,
        column_map_json,
        known_encodings_json,
    )
    .map_err(PyValueError::new_err)
}

#[pymodule]
fn _numenomics(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(run_nuts_golden, m)?)?;
    m.add_function(wrap_pyfunction!(run_importance_golden, m)?)?;
    m.add_function(wrap_pyfunction!(run_jet_sheaf_golden, m)?)?;
    m.add_function(wrap_pyfunction!(run_coalescence_golden, m)?)?;
    m.add_function(wrap_pyfunction!(run_stan_nuts, m)?)?;
    m.add_function(wrap_pyfunction!(run_callback_nuts, m)?)?;
    m.add_function(wrap_pyfunction!(ppl_check, m)?)?;
    m.add_function(wrap_pyfunction!(ppl_format, m)?)?;
    m.add_function(wrap_pyfunction!(ppl_explain, m)?)?;
    m.add_function(wrap_pyfunction!(ppl_sample, m)?)?;
    m.add_function(wrap_pyfunction!(ppl_optimize, m)?)?;
    m.add_function(wrap_pyfunction!(ppl_laplace, m)?)?;
    m.add_function(wrap_pyfunction!(ppl_pathfinder, m)?)?;
    m.add_function(wrap_pyfunction!(ppl_sbc, m)?)?;
    m.add_function(wrap_pyfunction!(ppl_audit, m)?)?;
    m.add_function(wrap_pyfunction!(ppl_log_density, m)?)?;
    m.add_function(wrap_pyfunction!(ppl_log_likelihood, m)?)?;
    m.add_function(wrap_pyfunction!(ppl_import_stan, m)?)?;
    m.add_function(wrap_pyfunction!(ppl_predict, m)?)?;
    m.add_function(wrap_pyfunction!(ppl_loo, m)?)?;
    m.add_function(wrap_pyfunction!(ppl_loo_compare, m)?)?;
    m.add_function(wrap_pyfunction!(ppl_priorsense, m)?)?;
    m.add_function(wrap_pyfunction!(ppl_bind_tabular, m)?)?;
    m.add_function(wrap_pyfunction!(ppl_bind_tabular_predict, m)?)?;
    m.add_function(wrap_pyfunction!(sbi_py::sbi_fit_json, m)?)?;
    m.add_function(wrap_pyfunction!(sbi_py::sbi_verify_json, m)?)?;
    m.add_function(wrap_pyfunction!(sbi_py::sbi_sample_json, m)?)?;
    m.add_function(wrap_pyfunction!(sbi_py::sbi_prior_shift_json, m)?)?;
    m.add_function(wrap_pyfunction!(sbi_py::sbi_log_prob_json, m)?)?;
    m.add_function(wrap_pyfunction!(sbi_py::sbi_compare_json, m)?)?;
    m.add_function(wrap_pyfunction!(sbi_py::sbi_diagnose_json, m)?)?;
    m.add_function(wrap_pyfunction!(sbi_py::sbi_verify_policy_json, m)?)?;
    m.add_function(wrap_pyfunction!(sbi_py::sbi_escalate_json, m)?)?;
    Ok(())
}

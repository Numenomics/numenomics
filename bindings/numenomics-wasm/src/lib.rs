//! Layer 4 (`numenomics-wasm`): Thin browser WebAssembly (`wasm-bindgen`) bindings
//! strictly over Layers 0–2a (`numenomics-core`, `numenomics-diag`, `numenomics-algo`).
//!
//! Zero inference math lives here: every entry point delegates through `numenomics-core`'s
//! non-bypassable `InferencePlan::prepare(oracle, &ExecutionDevice::wasm())` gate and
//! executes the corresponding `numenomics-algo` kernel.

use numenomics_algo::coalescence::{CoalescenceConfig, run_coalescence_local};
use numenomics_algo::importance::{ImportanceConfig, ProposalDist, run_importance_local};
use numenomics_algo::jet_sheaf::{JetSheafConfig, run_jet_sheaf_fd_fallback, run_jet_sheaf_local};
use numenomics_algo::nuts::run_nuts_local;
use numenomics_core::golden::{
    CorrelatedGaussian, NealsFunnel, Rosenbrock2D, StandardNormal, StudentT,
};
use numenomics_core::oracle::{CapabilitySet, DensityOracle, GradEvaluator, OracleError};
use numenomics_core::plan::{
    ExecutionDevice, ExecutionPrecision, InferencePlan, OutputRequest, PlanValidationError,
};
use numenomics_core::result::{
    ChainDiagnostics, ImportanceDiagnostics, InferenceResult, ResultPayload, RunProvenance,
    UnbiasedDiagnostics,
};
use serde::Serialize;
use wasm_bindgen::prelude::*;

pub mod export;
pub mod ppl;
pub mod sbi;
pub mod tabular;

#[derive(Serialize)]
struct NutsMetadataJson {
    provenance: RunProvenance,
    n_draws: usize,
    n_chains: usize,
    n_params: usize,
    param_names: Vec<String>,
    means: Vec<f64>,
    diagnostics: ChainDiagnostics,
}

/// Typed binary result for NUTS inference in WebAssembly.
///
/// Exports raw column-major `[n_draws, n_chains, n_params]` draws directly as an owned JS
/// `Float64Array` (copied out of WASM linear memory, 100% safe across linear-memory growth)
/// while serializing only compact summary metadata to JSON.
#[wasm_bindgen]
#[derive(Debug)]
pub struct NutsTypedResult {
    metadata_json: String,
    n_draws: usize,
    n_chains: usize,
    n_params: usize,
    draws_unconstrained: Vec<f64>,
}

#[wasm_bindgen]
impl NutsTypedResult {
    /// Compact JSON metadata (`provenance`, dimensions, `param_names`, `means`, `diagnostics`).
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn metadata_json(&self) -> String {
        self.metadata_json.clone()
    }

    /// Number of post-warmup draws per chain.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn n_draws(&self) -> usize {
        self.n_draws
    }

    /// Number of chains.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn n_chains(&self) -> usize {
        self.n_chains
    }

    /// Number of parameters.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn n_params(&self) -> usize {
        self.n_params
    }

    /// Owned JS `Float64Array` containing column-major `[n_draws, n_chains, n_params]`
    /// unconstrained draws (memory-safe even across WASM linear-memory growth).
    #[must_use]
    pub fn draws_unconstrained(&self) -> Vec<f64> {
        self.draws_unconstrained.clone()
    }

    /// Move the unconstrained draws out as an owned JS `Float64Array` without an extra
    /// Rust-side clone (leaves the internal draw buffer empty).
    #[must_use]
    pub fn take_draws_unconstrained(&mut self) -> Vec<f64> {
        std::mem::take(&mut self.draws_unconstrained)
    }
}

impl NutsTypedResult {
    /// Borrow the raw column-major `[n_draws, n_chains, n_params]` draw slice natively.
    #[must_use]
    pub fn draws_unconstrained_slice(&self) -> &[f64] {
        &self.draws_unconstrained
    }

    /// Borrow the compact JSON metadata string natively.
    #[must_use]
    pub fn metadata_json_str(&self) -> &str {
        &self.metadata_json
    }
}

#[derive(Serialize)]
struct NutsJsonResponse {
    provenance: RunProvenance,
    n_draws: usize,
    n_chains: usize,
    n_params: usize,
    param_names: Vec<String>,
    means: Vec<f64>,
    draws_unconstrained: Vec<f64>,
    diagnostics: ChainDiagnostics,
}

#[derive(Serialize)]
struct WeightedJsonResponse {
    provenance: RunProvenance,
    n_particles: usize,
    n_params: usize,
    weighted_means: Vec<f64>,
    log_evidence_est: Option<f64>,
    diagnostics: ImportanceDiagnostics,
}

#[derive(Serialize)]
struct CoalescenceJsonResponse {
    provenance: RunProvenance,
    observable_id: String,
    lag: usize,
    window_start: usize,
    window_end: usize,
    n_replicates: usize,
    replicates: Vec<f64>,
    meeting_times: Vec<Option<u64>>,
    diagnostics: UnbiasedDiagnostics,
}

#[allow(clippy::cast_precision_loss)]
fn compute_nuts_means(buf: &[f64], n_draws: usize, n_chains: usize, n_params: usize) -> Vec<f64> {
    let stride = n_draws * n_chains;
    let total_per_param = stride as f64;
    let mut means = Vec::with_capacity(n_params);
    for p in 0..n_params {
        if stride == 0 {
            means.push(0.0);
        } else {
            let start = p * stride;
            let slice = &buf[start..start + stride];
            means.push(slice.iter().sum::<f64>() / total_per_param);
        }
    }
    means
}

/// Build a binary-backed [`NutsTypedResult`] from an [`InferenceResult`] without JSON-encoding
/// the raw `draws_unconstrained` buffer.
///
/// # Errors
/// Returns an error string if `res` is not a `ChainDraws` payload or metadata serialization fails.
pub fn build_nuts_typed_result(res: &InferenceResult) -> Result<NutsTypedResult, String> {
    let ResultPayload::ChainDraws { data, diagnostics } = res.payload() else {
        return Err("unexpected payload variant for NUTS".to_owned());
    };
    let n_draws = data.n_draws();
    let n_chains = data.n_chains();
    let n_params = data.n_params();
    let buf = data.draws_unconstrained();
    let means = compute_nuts_means(buf, n_draws, n_chains, n_params);

    let meta = NutsMetadataJson {
        provenance: res.provenance().clone(),
        n_draws,
        n_chains,
        n_params,
        param_names: data.param_names().to_vec(),
        means,
        diagnostics: diagnostics.clone(),
    };
    let metadata_json = serde_json::to_string(&meta).map_err(|e| e.to_string())?;
    Ok(NutsTypedResult {
        metadata_json,
        n_draws,
        n_chains,
        n_params,
        draws_unconstrained: buf.to_vec(),
    })
}

fn serialize_nuts_result(res: &InferenceResult) -> Result<String, String> {
    let ResultPayload::ChainDraws { data, diagnostics } = res.payload() else {
        return Err("unexpected payload variant for NUTS".to_owned());
    };
    let n_draws = data.n_draws();
    let n_chains = data.n_chains();
    let n_params = data.n_params();
    let buf = data.draws_unconstrained();
    let means = compute_nuts_means(buf, n_draws, n_chains, n_params);

    let payload = NutsJsonResponse {
        provenance: res.provenance().clone(),
        n_draws,
        n_chains,
        n_params,
        param_names: data.param_names().to_vec(),
        means,
        draws_unconstrained: buf.to_vec(),
        diagnostics: diagnostics.clone(),
    };
    serde_json::to_string(&payload).map_err(|e| e.to_string())
}

fn serialize_weighted_result(res: &InferenceResult) -> Result<String, String> {
    let ResultPayload::WeightedParticles { data, diagnostics } = res.payload() else {
        return Err("unexpected payload variant for WeightedParticles".to_owned());
    };
    let n = data.n_particles;
    let d = data.n_params;
    let max_lw = data
        .log_weights
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    if !max_lw.is_finite() {
        return Err(
            "all importance weights have zero mass (cannot compute weighted means)".to_owned(),
        );
    }
    let mut weighted_means = vec![0.0; d];
    let mut sum_w = 0.0;
    for i in 0..n {
        let lw = data.log_weights[i];
        if !lw.is_finite() {
            continue;
        }
        let w = (lw - max_lw).exp();
        sum_w += w;
        for (j, mean_j) in weighted_means.iter_mut().enumerate().take(d) {
            *mean_j += w * data.particles[i * d + j];
        }
    }
    if sum_w <= 0.0 || !sum_w.is_finite() {
        return Err(
            "all importance weights have zero mass (cannot compute weighted means)".to_owned(),
        );
    }
    for m in &mut weighted_means {
        *m /= sum_w;
    }

    let payload = WeightedJsonResponse {
        provenance: res.provenance().clone(),
        n_particles: n,
        n_params: d,
        weighted_means,
        log_evidence_est: data.log_evidence_est,
        diagnostics: diagnostics.clone(),
    };
    serde_json::to_string(&payload).map_err(|e| e.to_string())
}

fn serialize_coalescence_result(res: &InferenceResult) -> Result<String, String> {
    let ResultPayload::SignedUnbiasedEstimate { data, diagnostics } = res.payload() else {
        return Err("unexpected payload variant for SignedUnbiasedEstimate".to_owned());
    };
    let payload = CoalescenceJsonResponse {
        provenance: res.provenance().clone(),
        observable_id: data.observable_id.clone(),
        lag: data.lag,
        window_start: data.window_start,
        window_end: data.window_end,
        n_replicates: data.replicates.len(),
        replicates: data.replicates.clone(),
        meeting_times: data.meeting_times.clone(),
        diagnostics: diagnostics.clone(),
    };
    serde_json::to_string(&payload).map_err(|e| e.to_string())
}

fn execute_nuts_for_oracle<'o, O>(
    oracle: &'o O,
    plan: &InferencePlan,
) -> Result<InferenceResult, String>
where
    O: DensityOracle,
    O::Evaluator<'o>: GradEvaluator,
{
    let prepared = plan
        .prepare(oracle, &ExecutionDevice::wasm())
        .map_err(|e| e.to_string())?;
    run_nuts_local(prepared).map_err(|e: OracleError| e.to_string())
}

fn execute_nuts_golden(
    target_name: &str,
    dim: usize,
    n_chains: usize,
    n_warmup: usize,
    n_draws: usize,
    seed: u64,
) -> Result<InferenceResult, String> {
    if dim == 0 {
        return Err("dim must be >= 1".to_owned());
    }
    let plan = InferencePlan::nuts(n_chains, n_warmup, n_draws, seed);
    match target_name {
        "standard_normal" => {
            let target = StandardNormal::new(dim);
            execute_nuts_for_oracle(&target, &plan)
        }
        "correlated_gaussian" => {
            if dim != 2 {
                return Err("correlated_gaussian demo requires dim == 2".to_owned());
            }
            let target =
                CorrelatedGaussian::bivariate([0.0, 0.0], 0.7).map_err(|e| e.to_string())?;
            execute_nuts_for_oracle(&target, &plan)
        }
        "student_t" => {
            let target = StudentT::new(dim, 6.0).map_err(|e| e.to_string())?;
            execute_nuts_for_oracle(&target, &plan)
        }
        "rosenbrock" => {
            if dim != 2 {
                return Err("rosenbrock demo requires dim == 2".to_owned());
            }
            let target = Rosenbrock2D::default();
            execute_nuts_for_oracle(&target, &plan)
        }
        "neals_funnel" => {
            let target = NealsFunnel::new(dim).map_err(|e| e.to_string())?;
            execute_nuts_for_oracle(&target, &plan)
        }
        other => Err(format!("unknown target '{other}'")),
    }
}

/// Pure-Rust core for [`validate_and_run_nuts`], testable natively without a JS runtime.
///
/// # Errors
/// Returns a human-readable error string on unknown target, invalid dimension,
/// `PlanValidationError`, or `OracleError`.
pub fn validate_and_run_nuts_json(
    target_name: &str,
    dim: usize,
    n_chains: usize,
    n_warmup: usize,
    n_draws: usize,
    seed: u64,
) -> Result<String, String> {
    let res = execute_nuts_golden(target_name, dim, n_chains, n_warmup, n_draws, seed)?;
    serialize_nuts_result(&res)
}

/// Pure-Rust core for [`run_nuts_golden_typed`], testable natively without a JS runtime.
///
/// Returns a [`NutsTypedResult`] carrying raw binary `f64` draws and compact JSON metadata,
/// avoiding multi-MB JSON serialization of draw arrays.
///
/// # Errors
/// Returns a human-readable error string on unknown target, invalid dimension,
/// `PlanValidationError`, or `OracleError`.
pub fn validate_and_run_nuts_typed(
    target_name: &str,
    dim: usize,
    n_chains: usize,
    n_warmup: usize,
    n_draws: usize,
    seed: u64,
) -> Result<NutsTypedResult, String> {
    let res = execute_nuts_golden(target_name, dim, n_chains, n_warmup, n_draws, seed)?;
    build_nuts_typed_result(&res)
}

/// Pure-Rust core for [`run_importance_demo`], testable natively without a JS runtime.
///
/// # Errors
/// Returns an error string on validation or evaluation failure.
pub fn run_importance_demo_json(
    target_name: &str,
    dim: usize,
    n_draws: usize,
    seed: u64,
) -> Result<String, String> {
    if dim == 0 {
        return Err("dim must be >= 1".to_owned());
    }
    let plan = InferencePlan::weighted_importance(n_draws, seed);
    let config = ImportanceConfig::new(ProposalDist::isotropic_student_t(dim, 1.5, 5.0));
    match target_name {
        "standard_normal" => {
            let target = StandardNormal::new(dim);
            let prepared = plan
                .prepare(&target, &ExecutionDevice::wasm())
                .map_err(|e| e.to_string())?;
            let res = run_importance_local(prepared, &config).map_err(|e| e.to_string())?;
            serialize_weighted_result(&res)
        }
        "student_t" => {
            let target = StudentT::new(dim, 6.0).map_err(|e| e.to_string())?;
            let prepared = plan
                .prepare(&target, &ExecutionDevice::wasm())
                .map_err(|e| e.to_string())?;
            let res = run_importance_local(prepared, &config).map_err(|e| e.to_string())?;
            serialize_weighted_result(&res)
        }
        other => Err(format!("unsupported importance target '{other}'")),
    }
}

/// Pure-Rust core for [`run_jet_sheaf_demo`], testable natively without a JS runtime.
///
/// # Errors
/// Returns an error string on validation or evaluation failure.
pub fn run_jet_sheaf_demo_json(
    target_name: &str,
    dim: usize,
    n_draws: usize,
    seed: u64,
) -> Result<String, String> {
    if dim == 0 {
        return Err("dim must be >= 1".to_owned());
    }
    let plan = InferencePlan::weighted_importance(n_draws, seed);
    let config = JetSheafConfig::default();
    match target_name {
        "standard_normal" => {
            let target = StandardNormal::new(dim);
            let prepared = plan
                .prepare(&target, &ExecutionDevice::wasm())
                .map_err(|e| e.to_string())?;
            let res = run_jet_sheaf_local(prepared, &config).map_err(|e| e.to_string())?;
            serialize_weighted_result(&res)
        }
        "rosenbrock" => {
            if dim != 2 {
                return Err("rosenbrock demo requires dim == 2".to_owned());
            }
            let target = Rosenbrock2D::default();
            let prepared = plan
                .prepare(&target, &ExecutionDevice::wasm())
                .map_err(|e| e.to_string())?;
            let res = run_jet_sheaf_fd_fallback(prepared, &config).map_err(|e| e.to_string())?;
            serialize_weighted_result(&res)
        }
        other => Err(format!("unsupported jet-sheaf target '{other}'")),
    }
}

/// Pure-Rust core for [`run_coalescence_demo`], testable natively without a JS runtime.
///
/// # Errors
/// Returns an error string on validation or evaluation failure.
pub fn run_coalescence_demo_json(
    target_name: &str,
    dim: usize,
    n_replicates: usize,
    lag: usize,
    window_start: usize,
    window_end: usize,
    seed: u64,
) -> Result<String, String> {
    if dim == 0 {
        return Err("dim must be >= 1".to_owned());
    }
    let plan = InferencePlan {
        method_name: "Coalescence-HMC".to_owned(),
        output_request: OutputRequest::UnbiasedExpectation,
        required_capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD,
        execution_precision: ExecutionPrecision::Fp64,
        requires_continuous_lebesgue: true,
        requires_unconstrained_jacobian: true,
        n_chains: 1,
        n_warmup: 0,
        n_draws: n_replicates,
        seed,
    };
    let config = CoalescenceConfig {
        observable_id: "x[0]".to_owned(),
        lag,
        window_start,
        window_end,
        ..CoalescenceConfig::default()
    };
    match target_name {
        "standard_normal" => {
            let target = StandardNormal::new(dim);
            let prepared = plan
                .prepare(&target, &ExecutionDevice::wasm())
                .map_err(|e| e.to_string())?;
            let res =
                run_coalescence_local(prepared, &config, |x| x[0]).map_err(|e| e.to_string())?;
            serialize_coalescence_result(&res)
        }
        other => Err(format!("unsupported coalescence target '{other}'")),
    }
}

/// Pure-Rust helper verifying that preparing an `Fp64` NUTS plan against `ExecutionDevice::gpu_webgpu()`
/// returns the exact same [`PlanValidationError::Fp64UnsupportedOnDevice`] in WASM as on native Rust.
///
/// # Errors
/// Always returns `Err(PlanValidationError::Fp64UnsupportedOnDevice { device: DeviceProfile::GpuWebGpu })`.
pub fn check_webgpu_fp64_rejected_error() -> Result<(), PlanValidationError> {
    let target = StandardNormal::new(2);
    let plan = InferencePlan::nuts(2, 10, 10, 42);
    let _prepared = plan.prepare(&target, &ExecutionDevice::gpu_webgpu())?;
    Ok(())
}

/// Validate a NUTS plan through `numenomics-core::InferencePlan::prepare` on `ExecutionDevice::wasm()`
/// and run Multinomial NUTS, returning a JSON string with summary, draws, and diagnostics.
///
/// # Errors
/// Returns a `JsValue` error string if plan validation or execution fails.
#[wasm_bindgen]
pub fn validate_and_run_nuts(
    target_name: &str,
    dim: usize,
    n_chains: usize,
    n_warmup: usize,
    n_draws: usize,
    seed: u64,
) -> Result<String, JsValue> {
    validate_and_run_nuts_json(target_name, dim, n_chains, n_warmup, n_draws, seed)
        .map_err(|e| JsValue::from_str(&e))
}

/// Validate a NUTS plan through `numenomics-core::InferencePlan::prepare` on `ExecutionDevice::wasm()`
/// and run Multinomial NUTS, returning a [`NutsTypedResult`] with binary `Float64Array` draws
/// and compact metadata JSON.
///
/// # Errors
/// Returns a `JsValue` error string if plan validation or execution fails.
#[wasm_bindgen]
pub fn run_nuts_golden_typed(
    target_name: &str,
    dim: usize,
    n_chains: usize,
    n_warmup: usize,
    n_draws: usize,
    seed: u64,
) -> Result<NutsTypedResult, JsValue> {
    validate_and_run_nuts_typed(target_name, dim, n_chains, n_warmup, n_draws, seed)
        .map_err(|e| JsValue::from_str(&e))
}

/// Run Self-Normalized Importance Sampling (SNIS) in WASM through `InferencePlan::prepare`.
///
/// # Errors
/// Returns a `JsValue` error string if plan validation or execution fails.
#[wasm_bindgen]
pub fn run_importance_demo(
    target_name: &str,
    dim: usize,
    n_draws: usize,
    seed: u64,
) -> Result<String, JsValue> {
    run_importance_demo_json(target_name, dim, n_draws, seed).map_err(|e| JsValue::from_str(&e))
}

/// Run Paper 01 Jet-Sheaf Atlas in WASM through `InferencePlan::prepare`.
///
/// # Errors
/// Returns a `JsValue` error string if plan validation or execution fails.
#[wasm_bindgen]
pub fn run_jet_sheaf_demo(
    target_name: &str,
    dim: usize,
    n_draws: usize,
    seed: u64,
) -> Result<String, JsValue> {
    run_jet_sheaf_demo_json(target_name, dim, n_draws, seed).map_err(|e| JsValue::from_str(&e))
}

/// Run Paper 10 Coalescence Unbiased HMC in WASM through `InferencePlan::prepare`.
///
/// # Errors
/// Returns a `JsValue` error string if plan validation or execution fails.
#[wasm_bindgen]
pub fn run_coalescence_demo(
    target_name: &str,
    dim: usize,
    n_replicates: usize,
    lag: usize,
    window_start: usize,
    window_end: usize,
    seed: u64,
) -> Result<String, JsValue> {
    run_coalescence_demo_json(
        target_name,
        dim,
        n_replicates,
        lag,
        window_start,
        window_end,
        seed,
    )
    .map_err(|e| JsValue::from_str(&e))
}

/// Explicit invalid-plan rejection check proving WASM receives the exact same
/// `PlanValidationError::Fp64UnsupportedOnDevice` as native Rust when requesting `Fp64` on `GpuWebGpu`.
///
/// Returns `Ok(error_message)` when the invalid plan is properly rejected, or `Err` if it unexpectedly succeeded.
///
/// # Errors
/// Returns `Err` only if `GpuWebGpu` + `Fp64` was unexpectedly accepted.
#[wasm_bindgen]
pub fn check_webgpu_fp64_rejected() -> Result<String, JsValue> {
    match check_webgpu_fp64_rejected_error() {
        Err(err) => Ok(err.to_string()),
        Ok(()) => Err(JsValue::from_str(
            "expected Fp64UnsupportedOnDevice on GpuWebGpu, but plan was accepted",
        )),
    }
}

#[cfg(test)]
mod tests {
    use numenomics_core::plan::{DeviceProfile, PlanValidationError};

    use super::*;

    #[test]
    fn wasm_nuts_json_roundtrip() {
        let json = validate_and_run_nuts_json("standard_normal", 2, 2, 40, 60, 1234).unwrap();
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(v["n_draws"], 60);
        assert_eq!(v["n_chains"], 2);
        assert_eq!(v["n_params"], 2);
    }

    #[test]
    fn wasm_importance_and_jet_sheaf_and_coalescence_demos() {
        let is_json = run_importance_demo_json("standard_normal", 2, 100, 7).unwrap();
        let is_v: serde_json::Value = serde_json::from_str(&is_json).unwrap();
        assert_eq!(is_v["n_particles"], 100);
        assert!(is_v["log_evidence_est"].is_f64());

        let js_json = run_jet_sheaf_demo_json("standard_normal", 2, 100, 9).unwrap();
        let js_v: serde_json::Value = serde_json::from_str(&js_json).unwrap();
        assert_eq!(js_v["n_particles"], 100);

        let coal_json = run_coalescence_demo_json("standard_normal", 2, 8, 3, 3, 10, 11).unwrap();
        let coal_v: serde_json::Value = serde_json::from_str(&coal_json).unwrap();
        assert_eq!(coal_v["n_replicates"], 8);
    }

    #[test]
    fn wasm_rejects_webgpu_fp64_identically_to_native() {
        let err = check_webgpu_fp64_rejected_error().unwrap_err();
        assert_eq!(
            err,
            PlanValidationError::Fp64UnsupportedOnDevice {
                device: DeviceProfile::GpuWebGpu,
            }
        );
    }

    #[test]
    fn wasm_weighted_result_rejects_all_zero_mass_weights() {
        use numenomics_core::cert::GuaranteeLevel;
        use numenomics_core::plan::DeviceProfile;
        use numenomics_core::result::{
            TailIndexOutcome, TailIndexQuality, WeightedParticlesArchive,
        };
        use numenomics_core::rng::RNG_SPEC_ID;
        use std::sync::Arc;

        let prov = RunProvenance {
            method_name: "IS".to_owned(),
            oracle_name: "ZeroMass".to_owned(),
            device_profile: DeviceProfile::Wasm,
            execution_precision: ExecutionPrecision::Fp64,
            rng_spec: RNG_SPEC_ID.to_owned(),
            root_seed: 1,
            gil_bound: false,
            notes: vec![],
        };
        let res = InferenceResult::new(
            prov,
            GuaranteeLevel::Empirical,
            ResultPayload::WeightedParticles {
                data: WeightedParticlesArchive {
                    n_particles: 3,
                    n_params: 2,
                    particles: Arc::from([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
                    log_weights: Arc::from([f64::NEG_INFINITY; 3]),
                    log_evidence_est: None,
                },
                diagnostics: ImportanceDiagnostics {
                    tail_index: TailIndexOutcome::TiedWeightsUndefined,
                    k_hat_gmr: None,
                    k_hat_2nd: None,
                    k_hat_safe: None,
                    k_hat_fisher: None,
                    tail_drift: None,
                    quality: TailIndexQuality::Fail,
                    ess_is: 0.0,
                    tail_len: 0,
                },
            },
        )
        .unwrap();
        let err = serialize_weighted_result(&res).unwrap_err();
        assert!(err.contains("zero mass"), "unexpected error: {err}");
    }

    #[test]
    fn wasm_nuts_typed_parity_with_json_single_and_multichain() {
        for (dim, n_chains, n_warmup, n_draws, seed) in [
            (1, 1, 10, 1, 101),
            (3, 4, 30, 50, 4242),
            (2, 2, 20, 40, 777),
        ] {
            let json_str = validate_and_run_nuts_json(
                "standard_normal",
                dim,
                n_chains,
                n_warmup,
                n_draws,
                seed,
            )
            .unwrap();
            let mut typed = validate_and_run_nuts_typed(
                "standard_normal",
                dim,
                n_chains,
                n_warmup,
                n_draws,
                seed,
            )
            .unwrap();

            assert_eq!(typed.n_draws(), n_draws);
            assert_eq!(typed.n_chains(), n_chains);
            assert_eq!(typed.n_params(), dim);
            assert_eq!(
                typed.draws_unconstrained_slice().len(),
                n_draws * n_chains * dim
            );

            let json_v: serde_json::Value = serde_json::from_str(&json_str).unwrap();
            let meta_v: serde_json::Value =
                serde_json::from_str(typed.metadata_json_str()).unwrap();
            assert_eq!(meta_v["provenance"], json_v["provenance"]);
            assert_eq!(meta_v["n_draws"], json_v["n_draws"]);
            assert_eq!(meta_v["n_chains"], json_v["n_chains"]);
            assert_eq!(meta_v["n_params"], json_v["n_params"]);
            assert_eq!(meta_v["param_names"], json_v["param_names"]);
            assert_eq!(meta_v["means"], json_v["means"]);
            assert_eq!(meta_v["diagnostics"], json_v["diagnostics"]);
            assert!(meta_v.get("draws_unconstrained").is_none());

            let json_draws: Vec<f64> = json_v["draws_unconstrained"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap())
                .collect();
            assert_eq!(json_draws.len(), typed.draws_unconstrained_slice().len());
            for (a, b) in json_draws.iter().zip(typed.draws_unconstrained_slice()) {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "bit mismatch between JSON and typed draws"
                );
            }

            let cloned = typed.draws_unconstrained();
            assert_eq!(cloned, json_draws);
            let moved = typed.take_draws_unconstrained();
            assert_eq!(moved, json_draws);
            assert_eq!(typed.draws_unconstrained_slice().len(), 0);
        }
    }

    #[test]
    fn wasm_nuts_typed_handles_empty_draws_and_errors() {
        use numenomics_core::cert::GuaranteeLevel;
        use numenomics_core::result::ChainDrawsArchive;
        use numenomics_core::rng::RNG_SPEC_ID;
        use std::sync::Arc;

        // Error paths
        assert!(validate_and_run_nuts_typed("standard_normal", 0, 1, 5, 5, 1).is_err());
        assert!(validate_and_run_nuts_typed("no_such_target", 2, 1, 5, 5, 1).is_err());

        // Synthetic empty draws (0 draws, 1 chain, 2 params)
        let prov = RunProvenance {
            method_name: "NUTS".to_owned(),
            oracle_name: "Empty".to_owned(),
            device_profile: DeviceProfile::Wasm,
            execution_precision: ExecutionPrecision::Fp64,
            rng_spec: RNG_SPEC_ID.to_owned(),
            root_seed: 1,
            gil_bound: false,
            notes: vec![],
        };
        let archive = ChainDrawsArchive::new(
            0,
            1,
            2,
            vec!["x[0]".to_owned(), "x[1]".to_owned()],
            Arc::from([]),
            None,
        )
        .unwrap();
        let diag = ChainDiagnostics {
            split_rank_rhat: vec![],
            rhat_status: vec![],
            ess_bulk: vec![],
            ess_tail: vec![],
            mcse: vec![],
            e_bfmi: vec![],
            n_divergent: 0,
        };
        let res = InferenceResult::new(
            prov,
            GuaranteeLevel::Empirical,
            ResultPayload::ChainDraws {
                data: archive,
                diagnostics: diag,
            },
        )
        .unwrap();
        let typed = build_nuts_typed_result(&res).unwrap();
        let json = serialize_nuts_result(&res).unwrap();
        assert_eq!(typed.n_draws(), 0);
        assert_eq!(typed.draws_unconstrained_slice().len(), 0);
        let meta_v: serde_json::Value = serde_json::from_str(typed.metadata_json_str()).unwrap();
        let json_v: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(meta_v["means"], json_v["means"]);
    }
}

# Architecture

This document specifies the technical architecture of `numenomics`: a Rust-core probabilistic inference engine for CPU, GPU, and browser WebAssembly (`wasm32-unknown-unknown` with `std`) with first-class Bridges to Stan (BridgeStan-compiled libraries), Python, R, and Julia.

All domain terms follow [GLOSSARY.md](GLOSSARY.md). Architectural prose follows deep-module design vocabulary (**module**, **interface**, **implementation**, **depth**, **seam**, **adapter**, **leverage**, **locality**).

---

## 1. Design Philosophy & Deep-Module Discipline

Probabilistic inference systems routinely decay into shallow wrapper soup: thin layers invoking foreign callbacks on unsafe OS threads, leaking autodiff quirks into samplers, conflating floating-point execution with mathematical proof, and forcing incompatible result types into one generic draw array. `numenomics` prevents that decay through five structural rules:

1. **Deep modules behind narrow seams.** Each inference method (NUTS, Jet-Sheaf Atlas, Lévy Curl-Transport, Polished INLA, Coalescence HMC, Speculative HMC, Spatial-JIT Krylov–Magnus, CROWN-OS\*, FEP Model Graph, Stein-SOS, GenBayes MBAR) is a deep module whose external interface takes a bound `PreparedRun` (or `PreparedParallelRun`)—already binding the validated Oracle handle, probed device, and method config—and returns a typed `InferenceResult`, hiding integrators, preconditioners, scratch buffers, and diagnostic synthesis inside its implementation.
2. **Caller-thread safety by default & honest problem separation.** `LocalOracle` (`!Send`, `!Sync` allowed) is the minimal base handle, split cleanly into `DensityOracle` (requiring `log_density`), `SimulatorOracle` (likelihood-free generative models for Paper 12 / SBI with **no fake `log_density`**), and `TractableSimulatorOracle` (implementing both). Independent parallel worker dispatch requires **both** `SyncOracle: DensityOracle + Send + Sync` (or `SyncSimulatorOracle`) **and** `ExecutionAffinity::ConcurrentWorkers`.
3. **Non-bypassable bound validation.** Plan validation lives in the pure-Rust `numenomics-core` (portable to `wasm32`) (`Plan::prepare(oracle, device) -> PreparedRun<'o, O, M>` / `prepare_parallel -> PreparedParallelRun<'o, O, M>`). There is no split `execute(&ValidatedPlan, separate_oracle)` API—validating Oracle A and executing against Oracle B is impossible by construction, and Rust, FFI/Julia, Python, R, and browser WASM callers all pass through the exact same gate.
4. **Honest precision and sealed independent certification.** `ExecutionPrecision` (`Fp64`, `MixedDraftFp64Verify`, `Fp32Approx`) is strictly decoupled from `GuaranteeLevel` (`Empirical`, `ExactReplay`, `Certified(Box<VerifiedCertificate>)`, `Uncertified`). Floating-point `Fp64` execution never self-certifies mathematical bounds, and deserialized bytes yield an `UnverifiedProofArtifact` that can **only** promote to `VerifiedCertificate` via the crate-sealed pure-Rust verifiers co-located in `numenomics-core::cert` (`CrownOsVerifier`, `SteinSosVerifier`, `verify_proof_artifact(...)`) checking the actual target and claimed endpoints.
5. **The interface is the test surface.** Verification suites match each test to its mathematical claim across the public `DensityOracle`/`SyncOracle`/`SimulatorOracle` -> `PreparedRun` -> `InferenceResult` seam.

---

## 2. Workspace Crate Graph & Strictly Downward Layering

The workspace is strictly layered into five acyclic tiers (`Layer 0` through `Layer 4`). **Every dependency points strictly downward; zero lateral edges and zero upward imports are permitted.**

Crucially:
- **Layer 0 (`numenomics-core`)** owns all shared traits (`LocalOracle`, `DensityOracle`, `SyncOracle`, `SimulatorOracle`, `TractableSimulatorOracle`), non-bypassable bound validation (`PreparedRun` / `PreparedParallelRun`), `Philox-4x32-10` RNG, all shared result, diagnostic, and provenance **value types**, AND the **`numenomics-core::cert`** module co-locating module-private/`pub(crate)` `CertificateSeal`, `UnverifiedProofArtifact`, sealed `VerifiedCertificate`, and the pure-Rust, BLAS-free independent certificate verifiers (`CrownOsVerifier`, `SteinSosVerifier`, `verify_proof_artifact(...)`)—with **zero** public constructor accepting a boolean/success flag.
- **Layer 1 (`numenomics-diag`)** owns empirical statistical diagnostic **computation** (`rank_split_rhat`, `bulk_tail_ess`, Paper 14 `HzPsis`, straggler telemetry) and may re-export `numenomics_core::cert::*` for ergonomics.
- **Layer 2** holds `numenomics-algo`, `numenomics-gpu`, and **`numenomics-stan`** (strictly below `numenomics-engine` in Layer 3, eliminating any lateral edge).

```mermaid
flowchart TD
    subgraph L4["Layer 4: Leaf Bindings (Zero Downstream Dependents)"]
        PY["numenomics-py (pyo3 0.30 / maturin / numpy / dlpark 0.9 / pyo3-arrow)"]
        R["numenomics-r (extendr provisional; Phase 0 CRAN gate vs savvy)"]
        FFI["numenomics-ffi (C ABI + runtime trampolines + Arrow C Data -> Julia JLL & C/C++)"]
        WASM["numenomics-wasm (wasm-bindgen + simd128)"]
    end

    subgraph L3["Layer 3: Native Orchestration"]
        ENG["numenomics-engine (Rayon pool, Execution dispatch, Provenance, Process pool manager)"]
    end

    subgraph L2["Layer 2: Inference Algorithms, GPU Kernels & Stan Bridge"]
        ALGO["numenomics-algo (NUTS + Papers 01, 03-10, 13; default-on rayon + SIMD; default-features = false for wasm32)"]
        GPU["numenomics-gpu (vendor-neutral Vulkan via wgpu 31 + SHADER_F64; Papers 02, 04, 05, 10-12)"]
        STAN["numenomics-stan (BridgeStan 2.9+ C ABI + upstream guards + numenomics-stan-worker bin)"]
    end

    subgraph L1["Layer 1: Empirical Statistical Diagnostics"]
        DIAG["numenomics-diag (Paper 14 HzPsis, rank_split_rhat, bulk_tail_ess, straggler telemetry; re-exports core::cert)"]
    end

    subgraph L0["Layer 0: Native Pure-Rust Core (std, Portable to wasm32; Zero OS/IO/Threads/GPU/BLAS)"]
        CORE["numenomics-core (Density/Sync/Simulator Oracles, Erased traits, PreparedRun, Philox RNG, DensitySemantics, Result value types, cert verifiers: CrownOsVerifier & SteinSosVerifier, faer/pulp)"]
    end

    PY --> ENG
    R --> ENG
    FFI --> ENG
    WASM --> ALGO
    WASM --> DIAG
    WASM --> CORE

    ENG --> ALGO
    ENG --> GPU
    ENG --> STAN
    ENG --> DIAG
    ENG --> CORE

    ALGO --> DIAG
    ALGO --> CORE
    GPU --> CORE
    STAN --> CORE
    DIAG --> CORE
```

### Layering Invariants (Enforced in CI)

| Layer | Crates | Allowed Dependencies & Constraints | `wasm32-unknown-unknown` (`std`)? |
| :--- | :--- | :--- | :--- |
| **Layer 0** | `numenomics-core` | Pure Rust + `std` (`faer` with `["std", "linalg", "sparse-linalg"]`, `pulp`, `serde`, `thiserror`). Owns Oracle traits, bound `PreparedRun`, `Philox-4x32-10`, result/diagnostic/provenance value types, and `numenomics-core::cert` (sealed `VerifiedCertificate` + pure-Rust BLAS-free `CrownOsVerifier`, `SteinSosVerifier`, `verify_proof_artifact`). **Zero** OS threads, filesystem, sockets, `libloading`, GPU, BLAS/LAPACK, or `std::time`. We target browser WASM (`wasm32-unknown-unknown` with `std`) and do **not** claim untested `no_std + alloc`. | **Mandatory** |
| **Layer 1** | `numenomics-diag` | Depends strictly on `numenomics-core`. Pure deterministic `f64` empirical statistical diagnostics (`rank_split_rhat`, `bulk_tail_ess`, Paper 14 `HzPsis`, straggler telemetry); may re-export `numenomics_core::cert::*` for ergonomics. Zero BLAS/LAPACK. | **Mandatory** |
| **Layer 2a** | `numenomics-algo` | Depends strictly on `numenomics-core`, `numenomics-diag`. Native Rust core with SIMD + Rayon multi-core parallelism (`parallel = ["dep:rayon", "faer/rayon"]`) enabled by default; BLAS-free; compiles cleanly to `wasm32-unknown-unknown` via `default-features = false`. Optional features: `dual` (`num-dual`), and native-only `sdp-solver` (`clarabel` + platform BLAS/LAPACK for Paper 09 candidate solves). | **Mandatory (`default-features = false`)** |
| **Layer 2b** | `numenomics-gpu` | Depends strictly on `numenomics-core`, `numenomics-diag`, optional `wgpu` (`vulkan` feature), optional `burn` (Phase 3 `amortized`). Never imported by `core`, `diag`, `algo`, `stan`, `wasm`, or CRAN `r`. | Never |
| **Layer 2c** | `numenomics-stan` | Depends strictly on `numenomics-core`, `libloading`, IPC primitives. Also builds the dedicated `numenomics-stan-worker` helper binary. Sits strictly below `numenomics-engine`. | Never |
| **Layer 3** | `numenomics-engine` | Native façade depending strictly downward on `algo`, optional `gpu`, optional `stan`, `diag`, and `core`. Owns `rayon` dispatch, clock/host provenance stamping, and process-pool orchestration. | Never |
| **Layer 4** | `numenomics-ffi`, `numenomics-py`, `numenomics-r`, `numenomics-wasm` | Thin leaf adapters containing **zero inference math**. `ffi`/`py`/`r` depend on `numenomics-engine`; `wasm` depends on `algo`, `diag`, `core`. | `numenomics-wasm` only |

---

## 3. Thread-Affinity-Safe, Capability-Stratified Oracle Hierarchy

The 14 papers require radically different mathematical queries: scalar `logp` and `grad` for NUTS and Lévy bridges, 4th-order directional or curved-path Taylor jets for Paper 01, deterministic low-precision forces + HVP + reverse tier checks for Paper 02, batched exact scalar `logp` without exact gradients for Paper 11, split prior/likelihood pointwise scores and curvatures for Paper 13, factored base + exterior ceiling + box bounds for Paper 05, multi-target model graphs with coordinate maps for Paper 06, and conditionable simulators for Paper 12 and SBC.

Equally critical, foreign language runtimes impose strict OS-thread and GC-lifetime rules that a blanket `Oracle: Send + Sync` trait violates. `numenomics-core` therefore separates **local caller-thread evaluation** from **multi-thread worker evaluation**, and pairs static generic traits with `dyn`-compatible erased evaluators.

### 3.1 Caller-Thread Baseline, Density vs Simulator Split (`DensityOracle`, `SyncOracle`, `SimulatorOracle`), and `ExecutionAffinity`

```rust
/// Declares which OS threads may legally invoke an Oracle's evaluator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ExecutionAffinity {
    /// MUST execute strictly on the OS thread that created/registered the Oracle.
    /// Mandatory for R callbacks (R main thread only), default Julia `@cfunction`
    /// callbacks (Julia-owned calling task), unverified Python callbacks, and WASM.
    /// A mutex on a rayon worker thread does NOT satisfy this contract; FFI adapters
    /// enforce registration-thread OS `ThreadId` identity on BOTH evaluation and release.
    CallerThreadOnly,
    /// May execute on another OS thread only under strict mutual exclusion (one active call
    /// at a time). Example: opt-in in-process fallback for non-`STAN_THREADS` BridgeStan
    /// serialized under a **process-global** static Stan AD lock (NEVER a per-oracle mutex!).
    /// NEVER valid for R main-thread-only callbacks or independent parallel dispatch.
    AnyThreadSerialized,
    /// Truly thread-safe across independent concurrent OS worker threads.
    /// Independent parallel dispatch requires BOTH `ExecutionAffinity::ConcurrentWorkers`
    /// AND implementing `SyncOracle` (`Send + Sync`, `WorkerEvaluator: Send + 'static`).
    ConcurrentWorkers,
}

/// Distinguishes mathematically valid outside-support evaluations from domain rejections,
/// numerical faults, registration/affinity errors, and fatal runtime/FFI failures.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EvalOutcome<T> {
    /// Finite valid evaluation (e.g., finite log-density `val`).
    Finite(T),
    /// Point lies outside target support (`log_density == -inf`).
    /// Valid zero-density rejection in MH / zero importance weight; not an error.
    OutsideSupport,
}

#[derive(Clone, Debug, thiserror::Error)]
pub enum OracleError {
    /// Recoverable model domain rejection (e.g., Stan `reject()`, non-PD Cholesky at a
    /// proposed point). Treated as a rejected proposal and logged in sample telemetry.
    #[error("model domain error: {message}")]
    DomainError { message: String },
    /// Numerical fault: `NaN` or `+inf` returned by target or derivative.
    /// Flagged as divergence/fault or aborts according to plan fault policy.
    #[error("non-finite numerical output ({detail})")]
    NonFiniteOutput { detail: String },
    /// Invoking a capability not advertised by the Oracle.
    #[error("unsupported capability: {0:?}")]
    UnsupportedCapability(CapabilitySet),
    /// Registration-time FFI vtable error: null vtable, truncated `struct_size`, unsupported
    /// `abi_version`, or a null function pointer for any required hook or advertised capability.
    /// Maps 1-to-1 to `NUMENOMICS_ERR_MALFORMED_VTABLE`.
    #[error("malformed FFI oracle vtable: {detail}")]
    MalformedVTable { detail: String },
    /// Registration-time `retain_context` callback failed before handle construction.
    /// Maps 1-to-1 to `NUMENOMICS_ERR_RETAIN_FAILED`.
    #[error("context retain failed with status {status}")]
    RetainFailed { status: i32 },
    /// Runtime thread-affinity violation (e.g. evaluating or freeing a `CallerThreadOnly`
    /// FFI oracle from an OS thread other than its registered `owner_thread: ThreadId`).
    /// Maps 1-to-1 to `NUMENOMICS_ERR_WRONG_THREAD`.
    #[error("thread affinity violation: {detail}")]
    AffinityViolation { detail: String },
    /// Fatal backend, IPC, host-runtime exception, or non-recoverable runtime error.
    /// Aborts execution cleanly with run-owned error state.
    #[error("backend failure: {message}")]
    BackendFailure { message: String },
    /// Execution cancelled cooperatively by caller, timeout, or host interrupt (e.g. R SIGINT).
    #[error("execution cancelled")]
    Cancelled,
}

/// Minimal base handle common to all density and simulator Oracles (`!Send`, `!Sync` permitted).
/// Intentionally does NOT require `log_density` so likelihood-free Paper 12 / SBI targets
/// never have to fabricate a fake density function.
pub trait LocalOracle {
    fn descriptor(&self) -> OracleDescriptor;
}

/// Caller-thread density target handle (`!Send`, `!Sync` permitted).
/// Local evaluators may borrow the model or caller slices directly without `Arc` or locking.
pub trait DensityOracle: LocalOracle {
    type Evaluator<'a>: DensityEvaluator
    where
        Self: 'a;

    /// Acquire a caller-thread mutable evaluator owning reusable scratch buffers.
    fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError>;
}

/// Multi-thread worker-capable density target handle (`Send + Sync`).
/// Implemented ONLY by adapters proven OS-thread-safe (pure Rust targets,
/// `STAN_THREADS=true` BridgeStan, `numenomics-stan-worker` IPC pool, verified
/// native C-ABI pointers, or explicitly synchronized device dispatchers).
/// Independent parallel dispatch requires BOTH `SyncOracle` AND `ExecutionAffinity::ConcurrentWorkers`.
pub trait SyncOracle: DensityOracle + Send + Sync {
    type WorkerEvaluator: DensityEvaluator + Send + 'static;

    /// Spawn an independent per-worker evaluator owning thread-local scratch,
    /// per-thread `bs_rng*`, or a dedicated IPC pipe to a worker process.
    fn spawn_worker_evaluator(&self) -> Result<Self::WorkerEvaluator, OracleError>;
}

/// Per-evaluator Tier 0 density trait (`DensityOracle`). Need NOT be `Send`.
pub trait DensityEvaluator {
    fn dim(&self) -> usize;
    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError>;

    /// Optional unconstrained -> constrained transform for result materialization.
    fn constrain(
        &mut self,
        theta_unc: &[f64],
        include_tp: bool,
        include_gq: bool,
        substream: Option<&mut Substream>,
        out: &mut [f64],
    ) -> Result<(), OracleError> {
        let _ = (theta_unc, include_tp, include_gq, substream, out);
        Err(OracleError::UnsupportedCapability(CapabilitySet::CONSTRAIN))
    }
}

/// Likelihood-free simulator target handle (Paper 12 / SBI).
/// NEVER requires `log_density`; density/evidence plans are rejected both statically
/// (missing `DensityOracle`) and dynamically (`OracleKind::SimulatorOnly`).
pub trait SimulatorOracle: LocalOracle {
    type Simulator<'a>: SimulatorEvaluator
    where
        Self: 'a;
    /// Result of conditioning on observed data `y_obs` (e.g., an observation/summary context
    /// for pure SBI, or a fresh `DensityOracle` for tractable generative models / SBC).
    type Conditioned;

    fn acquire_simulator(&self) -> Result<Self::Simulator<'_>, OracleError>;
    fn condition_on(&self, y_obs: &[f64]) -> Result<Self::Conditioned, OracleError>;
}

/// Multi-thread worker-capable simulator handle (`Send + Sync`).
pub trait SyncSimulatorOracle: SimulatorOracle + Send + Sync {
    type WorkerSimulator: SimulatorEvaluator + Send + 'static;

    fn spawn_worker_simulator(&self) -> Result<Self::WorkerSimulator, OracleError>;
}

/// Per-evaluator generative trait for likelihood-free simulators (NO `log_density`).
pub trait SimulatorEvaluator {
    fn param_dim(&self) -> usize;
    fn data_dim(&self) -> usize;
    fn sample_prior(
        &mut self,
        substream: &mut Substream,
        theta_out: &mut [f64],
    ) -> Result<(), OracleError>;
    fn simulate_data(
        &mut self,
        theta: &[f64],
        substream: &mut Substream,
        y_out: &mut [f64],
    ) -> Result<(), OracleError>;
}

/// Tractable generative target implementing BOTH `DensityOracle` and `SimulatorOracle`
/// whose `condition_on(y_sim)` yields a fresh `DensityOracle` (Paper 12 tractable mode & SBC).
pub trait TractableSimulatorOracle: DensityOracle + SimulatorOracle
where
    Self::Conditioned: DensityOracle,
{
}
```

#### Mandatory Per-Runtime Thread-Affinity, OS `ThreadId`, & Rooting Rules

- **OS `ThreadId` Enforcement on Local FFI Evaluation AND Release**: Every `CallerThreadOnly` FFI adapter records `owner_thread: std::thread::ThreadId = std::thread::current().id()` at registration (`numenomics_oracle_create`). Every evaluation call (`acquire_evaluator`, `log_density*`, etc.) AND handle release (`numenomics_oracle_free` / `release_context`) verifies `std::thread::current().id() == self.owner_thread`, failing immediately with `OracleError::AffinityViolation` / `NUMENOMICS_ERR_WRONG_THREAD` rather than ever invoking or releasing a foreign host context on the wrong OS thread.
- **R (`numenomics-r`)**: Every R callback is unconditionally `ExecutionAffinity::CallerThreadOnly` and executes **exclusively on R's main OS thread**. `numenomics-engine` NEVER dispatches an R callback onto a `rayon` worker thread, even behind a mutex. Because `R_tryCatchError` catches only R `error` conditions and **does NOT catch user interrupts** (`R_CheckUserInterrupt` can `longjmp` straight across live Rust stack frames!), every R callback MUST execute inside a **C-side protected trampoline** (`R_ToplevelExec` or `R_UnwindProtect` + C cleanup with deferred `R_ContinueUnwind` only AFTER all Rust stack frames have returned to the C/R boundary). The R model closure, callback environment, and auxiliary data are rooted via `R_PreserveObject` (or a package-owned preserve list) for the entire registration lifetime and released deterministically on R's main thread.
- **Julia (`Numenomics.jl` over `numenomics-ffi`)**: Although Julia 1.9 added automatic foreign-thread adoption for `@cfunction`, foreign-thread adoption establishes neither thread safety of an arbitrary `LogDensityProblems.jl` model nor GC liveness of captured closures. Julia callbacks therefore **default to `ExecutionAffinity::CallerThreadOnly`** running synchronously on the Julia-owned calling task (enforcing registration `ThreadId` on eval and release). Models, closures, and contexts are rooted (`GC.@preserve` / global rooted `IdDict` handle table) for the full registration lifetime. Opt-in `ConcurrentWorkers` requires explicit user attestation (`unsafe_threadsafe = true`) plus rooted immutable model state.
- **Python (`numenomics-py`)**: A `ctypes` function pointer may be a trampoline back into the Python interpreter, and JAX XLA FFI registers native C/C++ code **for JAX to invoke**—it does *not* export an arbitrary JAX model as a GIL-free C callback. Therefore:
  - Plain Python callables and unverified `ctypes` pointers default to `CallerThreadOnly` (GIL-acquired on the calling thread, stamped `gil_bound = true` in `ProvenanceRecord`).
  - Batched JAX/PyTorch DLPack callables run via host-orchestrated batching (Section 4.2), acquiring the GIL once per batch of $B$ states on the orchestrating thread (`CallerThreadOnly` or `AnyThreadSerialized` with explicit `Python::attach`).
  - Only **proven native C-ABI targets** (BridgeStan `.so`, Numba `@cfunc` compiled in `nopython` mode, or C/C++/Cython `nogil` pointers with explicit unsafe attestation) may declare `ConcurrentWorkers` and execute under `py.detach(...)`.
- **Mandatory Lifetime, Interrupt & Concurrency Tests**: Every language bridge must pass automated tests covering: (1) **real interrupted-R-evaluation** (`R_CheckUserInterrupt` / `SIGINT` during an active R callback verifying zero `longjmp` through Rust frames and zero leaked `R_PreserveObject` roots—distinct from testing only an atomic cancellation token!), (2) cooperative cancellation mid-run, (3) forced host GC during callback execution (`gc()` in R, `GC.gc()` in Julia, `gc.collect()` in Python), (4) callback re-entry rejection/isolation, (5) wrong-thread evaluation AND wrong-thread release rejection (`NUMENOMICS_ERR_WRONG_THREAD`), and (6) handle teardown while work is outstanding or after an early error.

### 3.2 Stratified Capability Tiers

Every specialized mathematical operation is an explicit, opt-in subtrait (static Rust) and capability bit + typed vtable slot (dynamic/FFI). Operations with distinct mathematical contracts—such as batched scalar log-densities vs batched gradients, affine directional jets vs curved Taylor paths, or likelihood-free simulators vs density targets—are explicitly separated:

| Tier | Capability Bit(s) & Trait | Core Operation(s) | Primary Consumers | Typical Providers |
| :--- | :--- | :--- | :--- | :--- |
| **0** | `LOG_DENSITY` (`DensityEvaluator` on `DensityOracle`) | `log_density(theta) -> EvalOutcome<f64>`; optional `CONSTRAIN` | MH, IS, baseline SMC | All `DensityOracle` & `TractableSimulatorOracle` targets (**NOT required on pure `SimulatorOracle`**) |
| **1** | `GRAD` (`GradEvaluator`) | `log_density_grad(theta, grad_out) -> EvalOutcome<f64>` | NUTS/HMC, Papers 03, 04, 06, 08, 10 | BridgeStan, `LogDensityProblems.jl`, JAX/PyTorch, Numba, Rust |
| **2a** | `HVP`, `HESSIAN`, `HIGHER_ORDER_DERIV` (`HvpEvaluator`, `HessianEvaluator`, `HigherOrderEvaluator`) | `log_density_hvp(theta, v, out)`; `log_density_hessian(theta, out)`; optional 3rd/4th-order probes (`\nabla_z(v^\top H(z) v)`). Declares `DerivativeSource::ExactAd` vs `FiniteDiffHeuristic`! | Papers 01, 02, 07, 08 | BridgeStan (`bs_log_density_hessian*` — parsed via strict `KEY=VALUE` `BRIDGESTAN_AD_HESSIAN == "true"`, FD default otherwise), JAX/PyTorch nested AD, Rust `num-dual` |
| **2b** | `BATCH_LOG_DENSITY` (`BatchScalarOracle`) & `BATCH_GRAD` (`BatchGradOracle`) | `log_density_batch(states_slab, lps_out)` (**no exact grad required!**); `log_density_grad_batch(states_slab, lps_out, grads_out)` | **Paper 11** (`BATCH_LOG_DENSITY`), Papers 03, 04, 10, multi-chain SIMD/GPU (`BATCH_GRAD`) | Vulkan (`wgpu`) compute shaders, BridgeStan threaded/`numenomics-stan-worker` pool, DLPack JAX/PyTorch |
| **2c** | `MIXED_PRECISION` (`LowPrecisionForceEvaluator`) & `DRAFT_ORACLE` | Deterministic low-precision force evaluation (`bf16`/`fp32`) + frozen surrogate gradient (`DraftOracle`) | **Paper 02** (deterministic low-p force), **Paper 11** (frozen surrogate grad) | Vulkan (`wgpu`, probed `bf16` or software emulation), CPU emulated `bf16`/`fp32`, frozen neural/Laplace surrogate |
| **3a** | `TAYLOR_JET_AFFINE` & `TAYLOR_PATH_JET` (`TaylorJetEvaluator`) | Fixed 4th-order Taylor coefficients $c_k = \frac{1}{k!} \frac{d^k}{dt^k}\big|_{t=0} f(\gamma(t))$ (`Jet4 = [f64; 5]`): affine ray $\gamma(t) = \theta + t v$ or curved Taylor path $\gamma(t) = \sum_{k=0}^4 \gamma_k t^k$ | **Paper 01** (Jet-Sheaf Atlas: affine charts first; curved charts via Taylor path) | Pure Rust `Jet4` / `num-dual`, JAX `jax.experimental.jet` |
| **3b** | `SPLIT_PRIOR_LIK`, `POINTWISE_LOG_LIK`, `POINTWISE_SCORES`, `POINTWISE_CURVATURE` | Separate `log_prior_and_jacobian(theta)` + per-observation $\ell_i(\theta)$, $\nabla_\theta \ell_i(\theta)$, optional $\nabla^2_\theta \ell_i(\theta)$ / leverage + obs ordering or cluster IDs | **Paper 13** (GenBayes MBAR + HC2/HAC/CR1), PSIS-LOO | Split-likelihood Rust/C/Python/Julia callbacks (note: Stan `log_lik` GQ provides values only, not $\nabla_\theta \ell_i$) |
| **4a** | `WHITEBOX_DAG`, `BOX_BOUND_PROBLEM`, `POLYNOMIAL_MOMENT_PROBLEM` | Factored base (tilted box masses + exact tail sampler) + box likelihood bounds + justified exterior global ceiling (**Paper 05**); `DagIr` taint + Hessian/3rd/4th probes (**Paper 07**); polynomial objective + potential/transfer + domain + boundary/compactification (**Paper 09**) | **Paper 05** (CROWN-OS\*), **Paper 07** (Compiler Reparam), **Paper 09** (Stein-SOS) | Supported Rust primitive builder, verified `jaxpr`/`stanc3` subset exporters |
| **4b** | `MODEL_GRAPH` (`ModelGraphProblem`) | Multi-target vertex Oracles + edges with explicit `CoordinateMap` and normalized conditional pseudo-priors + reference vertex ID | **Paper 06** (FEP Model Graph) | Multi-Oracle problem composed from Tier 1 `DensityOracle`s |
| **4c** | `SIMULATOR` (`SimulatorOracle`), `CONDITIONABLE`, `TRACTABLE_SIMULATOR` (`TractableSimulatorOracle`) | `sample_prior(substream, theta_out)`, `simulate_data(theta, substream, y_out)`, `condition_on(y_obs)` (**NO `log_density` on pure `SimulatorOracle`**); `TractableSimulatorOracle` implements both `DensityOracle` and `SimulatorOracle` with `Conditioned: DensityOracle` | **Paper 12** (Aegis-ABI: simulator-only vs tractable-likelihood), SBC verification harness | Pure Rust test targets, Python/R/Julia generative + conditioning adapters |

### 3.3 Provenance-Aware `DensitySemantics` & `OracleKind`

Two booleans cannot distinguish an audited exact normalizing constant from Stan's `propto = false` (which retains built-in distribution constants but cannot restore a manually omitted likelihood offset or verify prior propriety), nor can a likelihood-free simulator honestly supply density semantics. `numenomics-core` therefore distinguishes `OracleKind` and models full density provenance:

```rust
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ReferenceMeasure {
    Lebesgue,
    Counting,
    ProductMixed,
    Custom { description: String },
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum CoordinateSpace {
    UnconstrainedEuclidean,
    ConstrainedDirect,
    Transformed { transform_id: String },
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum NormalizationProvenance {
    /// All normalizing constants verified/known (e.g., analytic closed-form target,
    /// or BridgeStan `propto = false` accompanied by explicit caller `ConstantAttestation`
    /// confirming proper priors and no dropped likelihood constants).
    Exact,
    /// Normalized up to a shared additive log-constant matching another Oracle with `ref_id`.
    KnownRelative { ref_id: String },
    /// Normalizing constants intentionally omitted (e.g., BridgeStan `propto = true`).
    Unnormalized,
    /// Normalization provenance unknown or unverified (default for black-box callbacks
    /// and unattested BridgeStan `propto = false` libraries).
    Unknown,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct DensitySemantics {
    pub reference_measure: ReferenceMeasure,
    pub coordinate_space: CoordinateSpace,
    pub normalization: NormalizationProvenance,
    /// True if the unconstrained change-of-variables `log|det J|` is included.
    pub includes_jacobian: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SimulatorSemantics {
    pub param_dim: usize,
    pub data_dim: usize,
    pub supports_conditioning: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum OracleKind {
    Density(DensitySemantics),
    /// Likelihood-free simulator (Paper 12 / SBI). Carries NO `DensitySemantics`.
    SimulatorOnly(SimulatorSemantics),
    TractableSimulator {
        density: DensitySemantics,
        simulator: SimulatorSemantics,
    },
}
```

#### Density Semantics & Measure Validation by Requested Output

| Requested Output | Required `OracleKind` & `ReferenceMeasure` | Required `CoordinateSpace` & Jacobian | Required `NormalizationProvenance` |
| :--- | :--- | :--- | :--- |
| **Continuous Posterior Sampling** (NUTS/HMC, Papers 01, 02, 04, 07, 08, 10, 11, 13) | `Density` / `TractableSimulator`; **`ReferenceMeasure::Lebesgue` ONLY** (rejects `Counting`, `ProductMixed`, `Custom` with `IncompatibleReferenceMeasure`) | `UnconstrainedEuclidean` + `includes_jacobian == true` | Any (`Exact`, `KnownRelative`, `Unnormalized`, `Unknown`) |
| **Absolute Marginal Likelihood ($\hat{Z}, \log \hat{Z}$)** | `Density` / `TractableSimulator`; `Lebesgue` (for continuous integrals) | `UnconstrainedEuclidean` + `includes_jacobian == true` | **`Exact` ONLY** (unattested BridgeStan `propto = false` is rejected until caller supplies explicit `ConstantAttestation` stamped into `ProvenanceRecord`) |
| **Relative Evidence / FEP Graph** (`ModelGraphEvidence`) | `Density` / `TractableSimulator`; matched `ReferenceMeasure` per edge | Matched per edge via explicit `CoordinateMap` + `includes_jacobian == true` | **`Exact`** OR matching **`KnownRelative { ref_id }`** across connected vertices |
| **Stein-SOS Moment Bounds** (Paper 09, `CertifiedBound`) | `Density` / `TractableSimulator`; `Lebesgue` on declared domain | Declared problem domain (bounded or explicitly compactified) | Any — Stein moment equations do **not** require absolute target normalization |
| **Likelihood-Free Amortized Inference** (Paper 12 simulator-only) | `SimulatorOnly` or `TractableSimulator` (density/evidence plans rejected statically & dynamically on `SimulatorOnly`) | Prior/data dimensions declared in `SimulatorSemantics` | N/A — simulator-only mode cannot emit exact marginal likelihoods |

### 3.4 Non-Bypassable Bound Validation (`PreparedRun`) & HRTB-Free Rust Dispatch

#### Bound `PreparedRun` & `PreparedParallelRun` (Layer 0 — No Validate-A-Run-B Split)

All semantic, capability, problem-kind, reference-measure, thread-affinity, density-semantics, and hardware-precision checks live in **`numenomics-core`**. Crucially, `numenomics-core` **forbids** any split `execute(&ValidatedPlan, separate_oracle)` API where a caller could validate an `Exact` Oracle A and execute against an `Unknown` Oracle B of the same type. Instead, validation returns an opaque, private-field **`PreparedRun<'o, O, M>`** (or **`PreparedParallelRun<'o, O, M>`**) bound directly to the actual validated oracle reference, probed device handle, and method configuration:

```rust
/// Opaque, private-field bound plan for caller-thread / local execution.
/// Binds the actual validated oracle handle `&'o O`, probed device, and method config `M`.
/// Constructible ONLY via `Plan::prepare(oracle, device)` in `numenomics-core`.
pub struct PreparedRun<'o, O: LocalOracle + ?Sized, M> {
    oracle: &'o O,
    device: ExecutionDevice,
    method: M,
}

/// Opaque, private-field bound plan for independent parallel worker execution.
/// Constructible ONLY via `Plan::prepare_parallel(oracle, device)` when BOTH:
/// (1) `O: SyncOracle` (static `Send + Sync` + `WorkerEvaluator: Send + 'static`), AND
/// (2) `oracle.descriptor().affinity == ExecutionAffinity::ConcurrentWorkers`.
pub struct PreparedParallelRun<'o, O: SyncOracle + ?Sized, M> {
    oracle: &'o O,
    device: ExecutionDevice,
    method: M,
}

impl NutsPlan {
    pub fn prepare<'o, O: DensityOracle + ?Sized>(
        &self,
        oracle: &'o O,
        device: &ExecutionDevice,
    ) -> Result<PreparedRun<'o, O, NutsPlan>, PlanValidationError> { /* ... */ }

    pub fn prepare_parallel<'o, O: SyncOracle + ?Sized>(
        &self,
        oracle: &'o O,
        device: &ExecutionDevice,
    ) -> Result<PreparedParallelRun<'o, O, NutsPlan>, PlanValidationError> { /* ... */ }
}

impl SbiPlan {
    pub fn prepare_simulator<'o, O: SimulatorOracle + ?Sized>(
        &self,
        oracle: &'o O,
        device: &ExecutionDevice,
    ) -> Result<PreparedRun<'o, O, SbiPlan>, PlanValidationError> { /* ... */ }
}
```

Every public execution entry point—generic Rust kernels in `numenomics-algo`, native execution in `numenomics-engine`, C ABI in `numenomics-ffi`, Python in `numenomics-py`, R in `numenomics-r`, and browser WASM in `numenomics-wasm`—accepts ONLY `PreparedRun` / `PreparedParallelRun` (or calls `prepare` / `prepare_parallel` internally on the exact oracle & device handle immediately before execution, never separating validation from execution). A read-only `check_compatibility(&OracleDescriptor, &TargetCapabilities) -> Result<(), PlanValidationError>` helper may be used for dry-run UI/CLI diagnostics, but returns `()` and produces no executable token.

`prepare` / `prepare_parallel` checks and returns `PlanValidationError`:
1. **Problem kind (`DensityOracle` vs `SimulatorOracle`):** Density/evidence plans reject `OracleKind::SimulatorOnly` statically (trait bound `O: DensityOracle`) and dynamically (`PlanValidationError::DensityOracleRequired`). Simulator plans require `SimulatorOracle` / `CapabilitySet::SIMULATOR`.
2. **Capabilities:** `oracle.capabilities.contains(required)` (`PlanValidationError::MissingCapability`). *(Note: FFI registration failures are rejected earlier at `numenomics_oracle_create`, so no invalid FFI oracle handle can ever reach `prepare`: malformed vtable metadata or missing required/advertised callback pointers fail with `OracleError::MalformedVTable` / `NUMENOMICS_ERR_MALFORMED_VTABLE`, while a failing `retain_context` callback fails with `OracleError::RetainFailed` / `NUMENOMICS_ERR_RETAIN_FAILED` without calling `release_context`.)*
3. **Thread affinity & concurrency:** `prepare_parallel` requires **BOTH** `O: SyncOracle` **AND** `oracle.affinity == ExecutionAffinity::ConcurrentWorkers`, rejecting both `CallerThreadOnly` and `AnyThreadSerialized` with `PlanValidationError::AffinityViolation`.
4. **Reference measure & density semantics:** Continuous Euclidean samplers (NUTS/HMC, Papers 01, 02, 04, 07, 08, 10, 11, 13) require `ReferenceMeasure::Lebesgue` (explicitly rejecting `ReferenceMeasure::Counting`, `ProductMixed`, or `Custom` with `PlanValidationError::IncompatibleReferenceMeasure`), plus the coordinate space, Jacobian, and `NormalizationProvenance` required by the requested output (`PlanValidationError::IncompatibleDensitySemantics`).
5. **Execution precision × hardware capability:** `self.execution_precision` is supported by the individually probed `ExecutionDevice` capabilities (e.g., `Fp64` rejected on `GpuWebGpu` and on `GpuVulkan` without `SHADER_F64`; `MixedDraftFp64Verify { draft: Bf16 }` with native hardware mode rejected if `supports_bf16 == false`).

Result: a generic Rust model, a foreign callback, and a browser WASM caller receive the **exact same `PlanValidationError`** for the same invalid plan, and it is impossible to validate Oracle A and run Oracle B.

#### Static Generics (HRTB-Free, Verified on `rustc 1.99`) vs `dyn`-Compatible Erased Evaluators

Rust trait objects cannot hold associated types like `type Evaluator<'a>` or `const`-generic methods like `log_density_jet<const K: usize>`. Moreover, bounding a GAT with a higher-ranked trait bound (`where for<'a> O::Evaluator<'a>: GradEvaluator`) triggers **`rustc E0521` ("borrowed data escapes outside of function")** whenever a caller passes a local oracle borrowing a non-`'static` slice (`struct BorrowedSliceGaussian<'d> { mean: &'d [f64] }`), because `for<'a>` forces `O: 'static` through `where Self: 'a`!

`numenomics-core` avoids `E0521` completely by bounding local kernels on the **concrete run borrow lifetime `'o` (or `'run` with `'o: 'run`)**, and parallel kernels directly on **`O::WorkerEvaluator`**:

```rust
/// Local caller-thread gradient kernel: bounds concrete `O::Evaluator<'o>: GradEvaluator`.
/// Compiles cleanly for non-`'static` borrowed-slice oracles (ZERO `E0521`)!
pub fn run_nuts_local<'o, O>(
    run: PreparedRun<'o, O, NutsPlan>,
) -> Result<InferenceResult, OracleError>
where
    O: DensityOracle,
    O::Evaluator<'o>: GradEvaluator,
{ /* let mut eval = run.oracle().acquire_evaluator()?; ... */ }

/// Reborrow variant when a caller runs multiple phases against `&'run PreparedRun<'o, O, M>`:
pub fn run_nuts_local_borrowed<'o, 'run, O>(
    run: &'run PreparedRun<'o, O, NutsPlan>,
) -> Result<InferenceResult, OracleError>
where
    'o: 'run,
    O: DensityOracle,
    O::Evaluator<'run>: GradEvaluator,
{ /* let oracle: &'run O = run.oracle(); let mut eval = oracle.acquire_evaluator()?; ... */ }

/// Parallel worker gradient kernel: bounds `O::WorkerEvaluator: GradEvaluator` directly.
pub fn run_nuts_parallel<'o, O>(
    run: PreparedParallelRun<'o, O, NutsPlan>,
) -> Result<InferenceResult, OracleError>
where
    O: SyncOracle,
    O::WorkerEvaluator: GradEvaluator,
{ /* spawns `run.oracle().spawn_worker_evaluator()?` across workers */ }
```

- **Static Generic Rust Kernels (`numenomics-algo`)**: Generic over `PreparedRun<'o, O, M>` (with `O::Evaluator<'o>: CapabilityTrait`) or `PreparedParallelRun<'o, O, M>` (with `O::WorkerEvaluator: CapabilityTrait`) for full monomorphization, zero `E0521` on borrowed-slice oracles, and zero `'static` restriction on local models.
- **`dyn`-Compatible Erased Evaluators (Registries, `ModelGraph`, FFI)**: Concrete adapters cleanly separate density from simulation:
  - `DynamicLocalDensityOracle` / `DynamicSyncDensityOracle` wrap `dyn ErasedDensityEvaluator` (zero associated types, zero `const`-generic methods; exposes `log_density`, `log_density_grad`, `log_density_hvp`, `log_density_hessian`, `log_density_batch`, `log_density_grad_batch`, `log_density_jet4(&mut self, path: &TaylorPath4, out: &mut Jet4)`, `pointwise_log_lik_scores`, etc.).
  - `DynamicLocalSimulatorOracle` / `DynamicSyncSimulatorOracle` wrap `dyn ErasedSimulatorEvaluator` (`sample_prior`, `simulate_data`, `condition_on` — **NO `log_density`!**).
  - Static Rust kernels run directly against these dynamic adapters without duplicating a single line of inference algorithm code!

---

## 4. Compute, GPU Execution, Precision vs Certification, Portable RNG & Typed Results

### 4.1 CPU Numerics (`faer` + `pulp` + optional `rayon`)

- **Dense & Sparse Linear Algebra (`faer 0.24.4`)**: Configured explicitly as `faer = { version = "0.24.4", default-features = false, features = ["std", "linalg", "sparse-linalg"] }`—BLAS-free and `rayon`-free inside Layer 0 (keeping `numenomics-core` portable to `wasm32`), with `faer/rayon` enabled by default in `numenomics-algo`'s `parallel` feature for native multi-core builds. Powers mass-matrix Cholesky whitening (NUTS, Paper 10), block-Hessian Schur complements and $\log\det H_{xx}$ (Paper 08), weighted Graph Laplacian GLS solves (Paper 06), and HC2/HAC/CR1 Path-Sandwich covariances (Paper 13). `nalgebra 0.35.0` is limited to small fixed-dimension `num-dual` interop.
- **Portable SIMD (`pulp 0.22.3`)**: Stable-Rust runtime CPU feature dispatch (AVX-512, AVX2, ARM NEON, WASM `simd128`) for leapfrog kicks, `Jet4` truncated polynomial algebra (Cauchy product in $O(K^2)$ scalar ops), Chambers–Mallows–Stuck transforms (Paper 04), and vectorized GPD/Chebyshev evaluations (Paper 14).
- **Special Functions (`numenomics-core::special`)**: Pure-Rust `f64` implementations of `erfcx`, `log_ndtr`, `ndtri` (with explicit error-bound metadata consumed by the Paper 05 verifier), analytic continuation of Hurwitz zeta $\zeta(s, a)$ with Euler–Maclaurin remainder control, and Brent's root finder `brentq` (Paper 14).
- **Scratch Reuse (Qualified Honesty)**: Rust sampler kernels preallocate and reuse all evaluator scratch buffers (`theta`, `grad`, `hvp`, `Jet4`, leapfrog momentum) in hot loops with zero Rust-side per-step heap allocation. External targets (such as Stan's reverse-mode autodiff arena or foreign language callbacks) may still allocate internally.
- **Deterministic Parallel Reductions**: All `rayon` reductions (batch log-sum-exp, split-$\hat{R}$, ESS, MBAR fixed-point updates) use fixed index-keyed binary reduction trees so CPU results are invariant to `n_threads`.

### 4.2 GPU Compute: Device-Compiled vs Host-Orchestrated Execution

A raw GPU buffer handle makes device memory accessible; it does **not** let a Vulkan compute shader call BridgeStan, Julia, or Python. `numenomics-gpu` therefore defines **two distinct GPU execution paths**:

1. **Path A — Device-Compiled Models (vendor-neutral Vulkan via `wgpu 31.0.1` + `Backends::VULKAN`)**:
   - Both the target log-density/force model and the inference kernel (Paper 02 Krylov–Magnus, Paper 04 Lévy curl-transport, Paper 05 batched CROWN box evaluation, Paper 10 coupled chain ensembles, Paper 11 speculative lookahead + exact verification) target vendor-neutral Vulkan compute pipelines across AMD, Intel, NVIDIA, Lavapipe, and MoltenVK (WGSL `f32` draft shaders, validated `SHADER_F64` / `enable wgpu_f64;` for `f64` verification, and deterministic CPU reference execution).
   - Entire rollouts stay on-device with zero host round-trips per step.
2. **Path B — Host-Orchestrated Batched Device Transfers (`BatchedDeviceBuffer` + `dlpark 0.9.1`)**:
   - External GPU frameworks (JAX, PyTorch) keep their compiled model on-device. Rust maintains `[batch, param]` working storage (strictly decoupled from canonical column-major result archive layout) and invokes the foreign batched evaluator once per batch via `DLManagedTensorVersioned` (`dlpark 0.9.1`).
   - **Mandatory Device-Buffer & Synchronization Contract**: Every `DeviceSlab` handoff specifies and checks:
     - **Device & Context Identity**: exact `DLDevice { device_type, device_id }` match (mismatched device/GPU ID fails validation immediately).
     - **Layout & Mutability**: explicit `dtype` (`f64`, `f32`, `bf16`), `shape = [batch, dim]`, element/byte `strides`, and read-only input vs write-only output buffers (never aliasing in-place across the FFI boundary).
     - **Ownership & Lifetime**: ref-counted `DLManagedTensorVersioned` deleter; Rust never reuses or frees an input/output slab until the foreign consumer invokes its deleter or signals completion.
     - **Queue Handoff & Completion Synchronization**: explicit queue submission and completion poll/fence synchronization before reading or enqueueing the next step.
     - **Cancellation Before Buffer Reuse**: if a run is cancelled or fails while a device batch is in flight, Rust synchronizes on pending device work before freeing or recycling any working slab—preventing GPU use-after-free.

#### Per-Feature Hardware Probing (No Coarse Guessing)

Hardware capabilities are probed individually into `TargetCapabilities`:
- `supports_fp64`: `true` on CPU/WASM and `GpuVulkan` adapters advertising `wgpu::Features::SHADER_F64`; **`false` on `GpuWebGpu`/browser WGSL** and on Vulkan adapters without `SHADER_F64`.
- `supports_native_bf16`: **`true` ONLY on `GpuVulkan` adapters advertising native hardware BF16**; `false` otherwise (callers explicitly opt into `Bf16Mode::SoftwareEmulation` or `LowPrecision::Fp32`).
- `supports_fp32`: `true` on all targets.

### 4.3 Decoupled `ExecutionPrecision` vs `GuaranteeLevel` & Sealed Independent Verifiers

Floating-point `f64` execution—whether on CPU or Vulkan GPU—does **not** establish the mathematical guarantees of Paper 05 (CROWN-OS\*) or Paper 09 (Stein-SOS), and **deserializing untrusted bytes MUST NEVER fabricate `GuaranteeLevel::Certified`**. `numenomics-core` therefore decouples **how arithmetic runs** from **what epistemic guarantee the result carries**, and co-locates `CertificateSeal`, `UnverifiedProofArtifact`, sealed `VerifiedCertificate`, and the pure-Rust BLAS-free proof verifiers (`CrownOsVerifier`, `SteinSosVerifier`, `verify_proof_artifact(...)`) directly inside **`numenomics-core::cert`** so Rust crate/module visibility statically enforces unforgeable certification with **zero** public constructor accepting a boolean or success flag:

```rust
// Module: `numenomics_core::cert` (Layer 0 — native pure Rust, BLAS-free, portable to wasm32)

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum LowPrecision {
    Bf16,
    Fp32,
}

/// Governs floating-point arithmetic during execution.
/// Never by itself certifies mathematical bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ExecutionPrecision {
    /// All state, gradients, accept/reject ratios, and linear algebra in IEEE-754 f64.
    Fp64,
    /// Deterministic low-precision draft forces/lookahead with IEEE-754 f64 state,
    /// reverse tier/guard checks, and MH / prefix verification.
    MixedDraftFp64Verify { draft: LowPrecision },
    /// Explicitly approximate f32 compute (e.g., amortized neural training or demos).
    Fp32Approx,
}

/// Module-private (or `pub(crate)`) unforgeable witness token living in `numenomics_core::cert`.
/// ZERO public constructor (and ZERO constructor accepting a boolean/success flag).
/// Only the pure-Rust proof verifiers co-located inside `numenomics_core::cert` can mint it.
#[derive(Clone, Debug, PartialEq, Eq)]
struct CertificateSeal(());

/// Wire/disk representation of a proof artifact (implements `Serialize + Deserialize`).
/// Deserializing bytes ALWAYS yields an `UnverifiedProofArtifact` — NEVER `VerifiedCertificate`!
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct UnverifiedProofArtifact {
    pub target_digest: [u8; 32],
    pub claimed_lower: f64,
    pub claimed_upper: f64,
    pub proof_kind: ProofKind,
    pub proof_inputs: ProofInputs,
}

/// Sealed, private-field verified certificate. Intentionally DOES NOT implement `Deserialize`
/// and exposes ZERO public constructors (never constructible from a boolean/success flag).
/// Constructible ONLY inside `numenomics_core::cert` by `CrownOsVerifier`, `SteinSosVerifier`,
/// or `verify_proof_artifact(...)` after all proof checks succeed against the actual target
/// and claimed endpoints.
#[derive(Clone, Debug, PartialEq)]
pub struct VerifiedCertificate {
    target_digest: [u8; 32],
    verified_lower: f64,
    verified_upper: f64,
    verifier_id: &'static str,
    artifact: UnverifiedProofArtifact,
    _seal: CertificateSeal, // module-private / `pub(crate)` token — inaccessible outside `core`
}

impl VerifiedCertificate {
    /// Module-private constructor callable ONLY by co-located verifiers in `numenomics_core::cert`.
    fn mint(
        target_digest: [u8; 32],
        verified_lower: f64,
        verified_upper: f64,
        verifier_id: &'static str,
        artifact: UnverifiedProofArtifact,
        seal: CertificateSeal,
    ) -> Self {
        Self {
            target_digest,
            verified_lower,
            verified_upper,
            verifier_id,
            artifact,
            _seal: seal,
        }
    }

    pub fn verified_lower(&self) -> f64 { self.verified_lower }
    pub fn verified_upper(&self) -> f64 { self.verified_upper }
    pub fn verifier_id(&self) -> &'static str { self.verifier_id }
    /// Export replayable proof bytes; re-deserializing them yields `UnverifiedProofArtifact`.
    pub fn to_unverified_artifact(&self) -> &UnverifiedProofArtifact { &self.artifact }
}

/// Live epistemic status attached to every `InferenceResult`.
/// Intentionally DOES NOT implement `Deserialize` into `Certified`: deserialized wire
/// payloads carry `UnverifiedProofArtifact` until verified inside `numenomics_core::cert`.
#[derive(Clone, Debug, PartialEq)]
pub enum GuaranteeLevel {
    /// Standard Monte Carlo / numerical estimate backed by empirical diagnostics.
    Empirical,
    /// Deterministic replayable trajectory or exact-invariance MH transition under stated
    /// `ExecutionPrecision` (e.g., NUTS, Paper 02 with reverse tier + anchor check, Paper 11).
    ExactReplay,
    /// Issued EXCLUSIVELY by the co-located pure-Rust verifiers in `numenomics_core::cert`
    /// (`CrownOsVerifier`, `SteinSosVerifier`, `verify_proof_artifact(...)`) checking
    /// explicit assumptions, replayable proof inputs, actual target, and endpoints.
    Certified(Box<VerifiedCertificate>),
    /// Verification was requested/applicable but failed, was skipped, or lacked assumptions.
    Uncertified { reason: UncertifiedReason },
}

pub trait CertificateVerifier: private::Sealed {
    type TargetSpec;

    /// Independently checks `artifact` against the actual `target` and claimed endpoints.
    /// Returns `GuaranteeLevel::Certified(Box<VerifiedCertificate>)` ONLY if every check passes;
    /// otherwise returns `GuaranteeLevel::Uncertified { reason }`.
    fn verify(
        &self,
        artifact: &UnverifiedProofArtifact,
        target: &Self::TargetSpec,
    ) -> GuaranteeLevel;
}

/// Pure-Rust, BLAS-free Paper 05 verifier co-located in `numenomics_core::cert`.
pub struct CrownOsVerifier;
/// Pure-Rust, BLAS-free Paper 09 verifier co-located in `numenomics_core::cert`.
pub struct SteinSosVerifier;

/// Unified entry point in `numenomics_core::cert` dispatching `artifact` to `CrownOsVerifier`
/// or `SteinSosVerifier` against the actual `target` specification.
pub fn verify_proof_artifact(
    artifact: &UnverifiedProofArtifact,
    target: &VerificationTarget<'_>,
) -> GuaranteeLevel { /* ... */ }
```

#### `ExecutionTarget` × `ExecutionPrecision` Enforcement Matrix

| `ExecutionTarget` | `Fp64` | `MixedDraftFp64Verify { Fp32 }` | `MixedDraftFp64Verify { Bf16 }` | `Fp32Approx` |
| :--- | :--- | :--- | :--- | :--- |
| `CpuCallerThread` | **Allowed** | **Allowed** | **Allowed** (emulated deterministic `bf16`) | **Allowed** (stamped) |
| `CpuParallel` (`rayon`) | **Allowed** | **Allowed** | **Allowed** (emulated deterministic `bf16`) | **Allowed** (stamped) |
| `WasmSimd` (`wasm32` + `std`) | **Allowed** | **Allowed** | **Allowed** (emulated deterministic `bf16`) | **Allowed** (stamped) |
| `GpuVulkan` (`SHADER_F64=false`) | **HARD REJECTED** (`Fp64Unsupported`) | **HARD REJECTED** (`Fp64Unsupported`) | **HARD REJECTED** (`Fp64Unsupported`) | **Allowed** (stamped) |
| `GpuVulkan` (`SHADER_F64=true, bf16=false`) | **Allowed** (probed `SHADER_F64`) | **Allowed** (`f32` + `f64`) | **HARD REJECTED** (`Bf16UnsupportedOnDevice`; use `SoftwareEmulation`) | **Allowed** (stamped) |
| `GpuVulkan` (`SHADER_F64=true, bf16=true`) | **Allowed** (probed `SHADER_F64`) | **Allowed** (`f32` + `f64`) | **Allowed** (native `bf16` + `f64`) | **Allowed** (stamped) |
| `GpuWebGpu` (Browser WGSL) | **HARD REJECTED** (`Fp64Unsupported`) | **Split-device only** (WebGPU `f32` draft + CPU `f64` verify) | **HARD REJECTED** | **Allowed** (stamped) |

#### Independent Pure-Rust Certificate Verifier Seam (`numenomics-core::cert`)

Candidate generation (CPU, GPU, or optional `clarabel` SDP) is strictly separated from verification, AND the pure-Rust proof verifiers are **co-located in `numenomics-core::cert`** alongside `CertificateSeal`, `UnverifiedProofArtifact`, and `VerifiedCertificate`. Under Rust's crate-visibility rules, placing verifiers in a downstream crate (`numenomics-diag`) would make `core`'s private `CertificateSeal` inaccessible unless `core` leaked a forgeable public constructor. Co-locating them inside `numenomics-core::cert` (with module-private/`pub(crate)` `CertificateSeal` and **zero** public constructor accepting a boolean or success flag) makes unverified certification statically unrepresentable across the entire workspace while keeping Layer 0 100% pure Rust, BLAS-free, and portable to `wasm32`. Empirical statistical diagnostics (`rank_split_rhat`, `bulk_tail_ess`, Paper 14 `HzPsis`, straggler telemetry) stay in `numenomics-diag`, which may `pub use numenomics_core::cert::*;` for ergonomics:

- **Paper 05 Verifier (`numenomics_core::cert::CrownOsVerifier`)**: Pure Rust, BLAS-free, runnable on CPU and WASM. Independently verifies against the actual target specification and claimed bounds: (1) disjoint/complete partition coverage over the bounded domain and ancestor-box hierarchy consistency, (2) outward-rounded interval arithmetic (`next_down`/`next_up` or directed-rounding emulation) on every primitive op, (3) explicit certified error envelopes for transcendental functions (`exp`, `log`, `erfcx`, `log_ndtr`, `ndtri`), and (4) validity of the justified exterior global ceiling on $\mathbb{R}^d \setminus \bigcup B_i$.
- **Paper 09 Verifier (`numenomics_core::cert::SteinSosVerifier`)**: Pure Rust, BLAS-free, runnable on CPU and WASM. Independently reconstructs PSD Gram matrices from solver factors ($G = L L^\top$ with certified positive-semidefinite eigenvalue/Cholesky margin), accumulates the dual polynomial residual in **exact dyadic arithmetic** (arbitrary-precision integer mantissa $\times 2^e$), verifies the target polynomial/potential/domain match, and checks that claimed moment lower/upper endpoints lie strictly outward of the verified interval.
- **Unified Entry Point (`numenomics_core::cert::verify_proof_artifact(...)`)**: Dispatches any `UnverifiedProofArtifact` to `CrownOsVerifier` or `SteinSosVerifier` against the actual `VerificationTarget`, minting `VerifiedCertificate` exclusively via module-private `CertificateSeal(())` once all checks pass.
- **Candidate-Solver Isolation**: `clarabel` SDP solves require a platform BLAS/LAPACK backend (`sdp-openblas`, `sdp-accelerate`, `sdp-mkl`, or `sdp-netlib`). That dependency lives exclusively behind the opt-in native feature `numenomics-algo/sdp-solver`—never in default features, `numenomics-core`, WASM, or CRAN R bundles. Any `UnverifiedProofArtifact` produced by a native solver can be verified independently on any platform (including browser WASM) by `numenomics_core::cert::SteinSosVerifier::verify` / `verify_proof_artifact(...)`.
- **Untrusted Deserialization & Failure Honesty**: Persisted/transmitted JSON or binary files deserialize ONLY into `UnverifiedProofArtifact` (never `GuaranteeLevel::Certified`). If any verifier check fails, the target digest mismatches, or an assumption is missing, `verify(...)` / `verify_proof_artifact(...)` MUST return `GuaranteeLevel::Uncertified { reason }` (never silently downgrading to a pass).

### 4.4 Single Portable Counter-Based `Philox-4x32-10` RNG

To avoid divergent CPU (ChaCha) vs GPU (Philox) streams, `numenomics-core` implements **one single portable counter-based PRNG everywhere**: **`Philox-4x32-10`** (Salmon et al. 2011), pinned against published golden test vectors in unit tests on CPU, WASM, and `#[cube]` GPU kernels.

- **Explicit Logical Address -> Philox Input Mapping**:
  Every draw address is uniquely identified by:
  `(root_seed: u64, phase_domain: u32, chain_or_replicate_id: u32, step_idx: u64, subdraw_lane: u32)`
  mapped deterministically in little-endian layout to:
  - `key: [u32; 2]` = `[root_seed as u32, (root_seed >> 32) as u32]` (mixed with `phase_domain` via keyed bijective mix)
  - `counter: [u32; 4]` = `[subdraw_lane, step_idx as u32, (step_idx >> 32) as u32, chain_or_replicate_id]`
  - Uniform `f64` conversion pinned to exact 53-bit mantissa mapping from two `u32` words: `(((w0 as u64) << 21) | ((w1 as u64) >> 11)) as f64 * 2^-53` (open/half-open interval documented per transform).
- **Isolated `phase_domain` Constants**:
  - `PHASE_PILOT_ADAPT = 1` (warmup, mass-matrix / step-size tuning, Paper 04 pilot control fitting)
  - `PHASE_PRODUCTION = 2` (production sampling / independent execution randomness)
  - `PHASE_RESAMPLING = 3` (SMC/WFR/MIS resampling & antithetic pairing)
  - `PHASE_COUPLED_PAIR = 4` (Paper 10 shared reflection-maximal MALA & synchronous HMC coupling)
  - `PHASE_STAN_MODEL_CONSTRUCTION = 5` (BridgeStan `transformed data` seed — strictly separate!)
  - `PHASE_STAN_GQ = 6` (BridgeStan per-draw `generated quantities` `bs_rng*` seed)
- **Exact Scope of Replay (Honest Contract)**:
  - **Bit-identical across CPU, WASM, GPU, worker counts, and batch boundaries:** Raw `Philox-4x32-10` 32-bit uniform words and 53-bit `f64` uniforms at every logical address.
  - **Requires matching arithmetic backend + model build hash:** Derived Box–Muller/Ziggurat normals, transcendental evaluations, external Stan/Python/R/Julia log-density outputs, and downstream MH accept/reject trajectories (because FMA contraction, `libm` variants, or GPU math libraries can differ by 1 ULP). `ProvenanceRecord` therefore records the exact arithmetic backend, FMA mode, library/model hash, and RNG spec version.

### 4.5 Type-Paired `InferenceResult` & `ResultPayload`

A single draw tensor cannot represent lagged signed Glynn–Rhee replicates (Paper 10), certified polynomial moment intervals (Paper 09), multi-model relative evidence graphs (Paper 06), or audit refusals (Papers 03, 12, 13)—and allowing chain ESS or split rank-$\hat{R}$ to run on weighted particles or signed terms produces statistically meaningless numbers. Furthermore, exposing independent public `payload` and `diagnostics` fields would still allow constructing impossible pairs such as `WeightedParticles` + `ChainDiagnostics`. `numenomics-core` therefore **pairs each payload with its matched diagnostics directly inside `ResultPayload`** and keeps `InferenceResult` fields **private** behind checked constructors and read-only getters:

```rust
/// Private-field canonical inference result.
/// Constructible ONLY via checked constructors enforcing payload/guarantee invariants;
/// exposes read-only getters (`provenance()`, `guarantee()`, `payload()`).
pub struct InferenceResult {
    provenance: ProvenanceRecord,
    guarantee: GuaranteeLevel,
    payload: ResultPayload,
}

impl InferenceResult {
    pub fn provenance(&self) -> &ProvenanceRecord { &self.provenance }
    pub fn guarantee(&self) -> &GuaranteeLevel { &self.guarantee }
    pub fn payload(&self) -> &ResultPayload { &self.payload }
    /* Checked crate/domain constructors reject mismatched guarantee/payload pairs. */
}

/// Strictly type-paired payload + diagnostics variants.
/// Impossible combinations (e.g. `WeightedParticles` + `ChainDiagnostics`) are unrepresentable!
/// Chain ESS and split rank-Rhat exist ONLY on `ChainDiagnostics`.
pub enum ResultPayload {
    /// Standard MCMC draws (NUTS, HMC, Paper 02, Paper 07, Paper 11).
    ChainDraws {
        data: ChainDrawsArchive,
        diagnostics: ChainDiagnostics,         // split rank-Rhat, uncapped bulk/tail ESS, MCSE, E-BFMI, divergences
    },
    /// Importance-weighted particle clouds & evidence (Papers 01, 04, 05, 08, 12 tractable).
    WeightedParticles {
        data: WeightedParticlesArchive,
        diagnostics: ImportanceDiagnostics,    // Paper 14 TailIndexOutcome (k_2nd, heuristic k_safe, Fisher buffer), ESS_IS, ancestry
    },
    /// Lagged coupled-chain signed replicates (Paper 10).
    SignedUnbiasedEstimate {
        data: SignedReplicateArchive,
        diagnostics: CoupledSignedDiagnostics, // meeting time distribution, censoring count, replicate SE, non-censoring flag
    },
    /// Independently verifiable bounds & replayable proof inputs (Papers 05, 09).
    CertifiedBound {
        data: CertifiedBoundArchive,
        diagnostics: CertificationDiagnostics, // verifier ID, residual/margin, coverage metrics
    },
    /// Multi-target relative log-evidences, reference vertex, and shared-draw covariance (Paper 06).
    ModelGraphEvidence {
        data: ModelGraphEvidenceArchive,
        diagnostics: ModelGraphDiagnostics,    // cycle closure residuals, LOO edge blame, per-edge diagnostics
    },
    /// Structured verification, calibration, or refusal verdicts (Papers 03, 12, 13).
    AuditVerdict {
        data: AuditVerdictArchive,
        diagnostics: AuditDiagnostics,         // refusal reasons, root/covariance checks, shrunk witness info
    },
}
```

#### Canonical `ChainDrawsArchive` Layout & Immutable Zero-Copy View Semantics (`Arc` Is Lifetime, NOT Immutability)

For `ResultPayload::ChainDraws`, draws are stored in a contiguous **column-major `[n_draws, n_chains, n_params]`** `f64` buffer (`draws_unconstrained`, plus optional `draws_constrained`). Because `Arc` guarantees **memory lifetime**—**NOT immutability**—aliasing shared `*const f64` Rust storage through a writable foreign array is immediate undefined behavior / data-race UB. Every zero-copy view export therefore enforces **strict read-only immutability** alongside independent ref-counted ownership:

- **Python (`numpy` / `arviz`)**: Column-major layout exposes an $O(1)$ strided `F`-contiguous NumPy view backed by a ref-counted Rust `Arc` owner capsule—with **one dedicated owned `Arc` clone and release callback per exported view**—and **explicitly clears `NPY_ARRAY_WRITEABLE` (`arr.flags.writeable = False`) BEFORE handing the array to Python**! Converting to `arviz.InferenceData` slices/reshapes into named variables with `(chain, draw, *var_shape)` axes per ArviZ's schema (not falsely claimed to be zero-copy across arbitrary variable reshapes).
- **R (`posterior::draws_array`)**: Column-major `[iteration, chain, variable]` matches `posterior::draws_array` without permutation or transpose, requiring **one contiguous copy** into R-owned `REALSXP` memory (naturally mutable in R without aliasing Rust memory).
- **Julia (`NumenomicsReadOnlyArray` + `copy_draws`)**: **NEVER** return a writable `unsafe_wrap(Array, ptr, dims)` over shared `*const f64` storage! Default zero-copy export wraps the `NumenomicsBufferView` in a **read-only `AbstractArray` subtype (`NumenomicsReadOnlyArray{Float64, 3} <: AbstractArray{Float64, 3}`)** that implements read-only indexing/strides, forbids `setindex!`, and attaches a `finalizer` calling its own dedicated `release(owner)` callback when GC collects the wrapper. Users who want a mutable Julia `Array{Float64, 3}` call explicit **`copy_draws(res)`** (or `Array(view)`), copying into freshly allocated Julia-owned memory.

---

## 5. Ecosystem Bridges (No-PPL Strategy)

### 5.1 Stan / BridgeStan Bridge (`numenomics-stan`, Layer 2)

`numenomics-stan` loads **BridgeStan-compiled shared libraries** (2.9.0+, `.so`/`.dylib`/`.dll`) via `libloading 0.8`. A BridgeStan-compiled library is distinct from a standalone CmdStan executable; users with a `.stan` file or CmdStan model compile it to a BridgeStan library via the `cmdstanr`/`cmdstanpy`/BridgeStan helper workflow.

- **Upstream BridgeStan Protections Preserved (Mandatory)**:
  1. **ABI Version Globals Check**: At load time, inspect `bs_major_version`, `bs_minor_version`, and `bs_patch_version` before binding or invoking model symbols, failing fast on ABI mismatch.
  2. **Strict `KEY=VALUE` `bs_model_info()` Parsing (`STAN_THREADS` & `BRIDGESTAN_AD_HESSIAN`)**: BridgeStan 2.9 emits explicit `KEY=VALUE` lines such as `STAN_THREADS=true`/`false` and **`BRIDGESTAN_AD_HESSIAN=true` OR `BRIDGESTAN_AD_HESSIAN=false`**. Checking mere substring presence mislabels finite-difference Hessians as exact AD! `numenomics-stan` MUST parse `bs_model_info()` line-by-line into trimmed `KEY=VALUE` entries and require:
     - `kv.get("STAN_THREADS") == Some(&"true")` before declaring `ExecutionAffinity::ConcurrentWorkers`.
     - `kv.get("BRIDGESTAN_AD_HESSIAN") == Some(&"true")` before stamping `DerivativeSource::ExactAd` onto the Oracle's Hessian/HVP descriptor (`"false"` or absent MUST stamp `DerivativeSource::FiniteDiffHeuristic` — critical for Paper 08!).
  3. **Unload-Deadlock Prevention (`bridgestan#111`)**: Deliberately keep loaded BridgeStan shared libraries mapped (`ManuallyDrop<Library>` + `std::mem::forget` on drop) so threaded Stan/TBB libraries never trigger unload deadlocks. `bs_model_destruct` and `bs_rng_destruct` still execute deterministically on `Drop` to free model and RNG memory cleanly; an explicit `unsafe fn unload_library` escape hatch exists only for advanced single-threaded callers.
  4. **Error String Hygiene**: Every non-null `char* err_msg` returned by BridgeStan is freed via `bs_free_error_msg` on all error paths.
- **Density Semantics Honesty**:
  - `propto = true` -> `NormalizationProvenance::Unnormalized`.
  - `propto = false` -> defaults to `NormalizationProvenance::Unknown` (retains Stan's built-in constants, but cannot prove user-written `target +=` offsets weren't dropped or that priors are proper). Callers requiring absolute evidence supply an explicit `ConstantAttestation` upgrading provenance to `Exact` or `KnownRelative { ref_id }`, recorded in `ProvenanceRecord`.
- **Non-`STAN_THREADS` Safety: Process-Global AD Stack & `numenomics-stan-worker` Isolation**:
  When `STAN_THREADS != "true"`, Stan Math's `AutodiffStackStorage` is **process-global across ALL handles**—independent per-oracle mutexes CANNOT protect two non-threaded BridgeStan handles from corrupting each other's AD tape! Therefore, non-`STAN_THREADS` libraries MUST follow one of two strict paths:
  - **Default / Recommended — Dedicated Helper Process (`numenomics-stan-worker`, NEVER `std::env::current_exe()`)**: Route non-`STAN_THREADS` libraries exclusively through isolated `numenomics-stan-worker` child processes (built from `crates/numenomics-stan/src/bin/numenomics-stan-worker.rs`), giving each worker its own OS address space and isolated `AutodiffStackStorage`. Discovered in strict order: (1) explicit path in `StanPoolConfig`, (2) `NUMENOMICS_STAN_WORKER` env var, (3) co-located package binary directory (Python wheel bin / `numenomics_jll` artifact / R package `exec/`). Never invokes `R`, `python`, or `julia` as a worker!
  - **Opt-In In-Process Fallback (`AnyThreadSerialized` with Process-Global Lock)**: If an explicit opt-in policy permits in-process loading of a non-`STAN_THREADS` library, `numenomics-stan` MUST guard **model construction (`bs_model_construct`), EVERY evaluation (`bs_log_density*`, `bs_param_constrain`), and destruction (`bs_model_destruct`) of every non-threaded handle** under a single **process-global** static lock (`static NON_THREADED_STAN_AD_LOCK: Mutex<()>`), OR reject opening concurrent/multiple non-threaded handles in-process—NEVER relying on a per-oracle mutex!
  - **Mandatory Startup Handshake**: Before serving any evaluation, every `numenomics-stan-worker` completes a versioned handshake verifying:
    1. Worker IPC protocol version
    2. Shared library path + canonical identity hash (SHA-256)
    3. BridgeStan ABI version (`major.minor.patch`)
    4. Data JSON payload (inline or path + SHA-256 content hash)
    5. **`model_construction_seed: u32`** (derived from `PHASE_STAN_MODEL_CONSTRUCTION`, strictly separate from `PHASE_STAN_GQ` `generated quantities` seeds!)
    6. Verified `dim_unc`, `dim_constrained`, and parameter-name hash
    7. Exact BridgeStan density flags (`propto`, `jacobian`)
  - **Mandatory Parity Gate Before Advertising Fallback**: A Stan fixture using RNG in `transformed data` MUST pass exact parity across **scalar in-process**, **batched process-pool**, and **restarted-worker** evaluations before the process-pool fallback is advertised as supported.

### 5.2 Complete C ABI Safety Contract (`numenomics-ffi`) & Julia Bridge (`Numenomics.jl`)

`numenomics-ffi` compiles to a `cdylib`/`staticlib` with a `cbindgen`-generated `numenomics.h` header serving C/C++ embedders and Julia (`Numenomics.jl` via Yggdrasil `numenomics_jll`).

1. **Exception, Interrupt & Unwind Contract (No Broken `catch_unwind` Myth)**:
   - `std::panic::catch_unwind` at `numenomics-ffi` entry points protects **ONLY against panics originating inside Rust** before returning to C. It **cannot** catch a panic unwinding across an `extern "C"` callback (which aborts the process / is UB in Rust), nor an R `Rf_error` or **`R_CheckUserInterrupt`** (`longjmp`), nor a Julia exception crossing C, nor a bad pointer.
   - **Mandatory Runtime Trampoline Rule**: Every foreign language bridge MUST wrap its callback in a host-side trampoline that catches **ALL** host errors and nonlocal exits inside that runtime (Julia `try/catch` inside `@cfunction`; **R C-side protected wrapper using `R_ToplevelExec` or `R_UnwindProtect` + C cleanup with deferred `R_ContinueUnwind` AFTER all Rust stack frames return—covering BOTH R `error` conditions AND `R_CheckUserInterrupt` user interrupts, NEVER `R_tryCatchError` alone!**; Python `try/except`; Rust-in-C `catch_unwind`), writes a diagnostic message into the caller-provided error buffer `(err_buf: *mut u8, err_buf_len: usize, err_written: *mut usize)`, and returns a negative `NumenomicsStatus` code (`EVAL_OUTSIDE_SUPPORT`, `EVAL_DOMAIN_ERROR`, `EVAL_HOST_EXCEPTION`, `EVAL_INTERRUPTED` / `EVAL_CANCELLED`).
2. **Nullable Versioned VTable, Sized-Prefix Reading, Retain-Through-Last-Run & Affinity-Correct Release**:
   - **ALL Function Pointer Slots Are Nullable (`Option<unsafe extern "C" fn(...)>`)**: In Rust, storing a C `NULL` in a non-`Option` `extern "C" fn` field is immediate UB before validation can run. Every function pointer slot in `#[repr(C)] pub struct NumenomicsOracleVTable`—including required callbacks like `release_context` and `log_density`—MUST be typed as `Option<unsafe extern "C" fn(...) -> ...>` until validated!
   - **Strict Sized-Prefix Reading Before Casting/Reading Versioned Fields**: `numenomics_oracle_create(vtable_ptr: *const NumenomicsOracleVTable, ...)` MUST:
     1. Reject `vtable_ptr.is_null()` immediately with `OracleError::MalformedVTable` (`NUMENOMICS_ERR_MALFORMED_VTABLE`).
     2. Read **ONLY the leading `struct_size: usize` bytes** first (`ptr::read_unaligned(vtable_ptr.cast::<usize>())`), verifying `struct_size >= size_of::<NumenomicsVTableHeader>()` before reading `abi_version: u32`.
     3. Validate `abi_version` (= `1`) and `struct_size >= min_size_for_abi(abi_version)`, and copy/read **ONLY `min(struct_size, size_of::<NumenomicsOracleVTable>())` bytes** (never reading past `struct_size`!).
   - `NumenomicsOracleVTable` fields:
     - Header: `struct_size: usize`, `abi_version: u32` (= `1`)
     - Metadata: `affinity: u32` (`CALLER_THREAD_ONLY`, `ANY_THREAD_SERIALIZED`, `CONCURRENT_WORKERS`), `oracle_kind: u32` (`DENSITY`, `SIMULATOR_ONLY`, `TRACTABLE_SIMULATOR`), `capabilities: u64` (`CapabilitySet` bitmask), `semantics: NumenomicsDensitySemantics` (validated when `oracle_kind != SIMULATOR_ONLY`), `dim: usize`, `data_dim: usize`, `user_data: *mut c_void`
     - Lifecycle hooks (all `Option<unsafe extern "C" fn(...)>`): `retain_context`, `release_context` (required `Some`), `spawn_worker`, `destroy_worker`
     - Typed callback pointers (all `Option<unsafe extern "C" fn(...)>`): `log_density` (required `Some` for density oracles; `None` allowed for `SIMULATOR_ONLY`), `log_density_grad`, `log_density_hvp`, `log_density_hessian`, `log_density_batch`, `log_density_grad_batch`, `log_density_jet4`, `pointwise_log_lik_scores`, `sample_prior`, `simulate_data`, `condition_on`, etc.
   - **Strict Registration-Time Validation & Consistent Error Mapping**: Oracle construction verifies `release_context.is_some()`, every set bit in `capabilities` has `Some(fn_ptr)`, `oracle_kind` matches required callbacks, and `CONCURRENT_WORKERS` has valid worker hooks—failing immediately at `numenomics_oracle_create` with **`OracleError::MalformedVTable`** -> **`NUMENOMICS_ERR_MALFORMED_VTABLE`**.
   - **Retain-Through-Last-Run & Affinity-Correct Release**: If `retain_context` is `Some(f)`, `numenomics_oracle_create` invokes `f(user_data)` and requires a `0` (success) return before creating the handle (returning `OracleError::RetainFailed` / `NUMENOMICS_ERR_RETAIN_FAILED` without calling `release_context` on failure). The retained context is wrapped in an `Arc<FfiContextGuard>` cloned into every active run, guaranteeing the foreign context stays retained **through completion of the last active run** before `release_context(user_data)` runs. For `CallerThreadOnly`, both evaluation AND `numenomics_oracle_free` / `release_context` enforce registration-thread OS `ThreadId` identity (returning `OracleError::AffinityViolation` / `NUMENOMICS_ERR_WRONG_THREAD` if invoked from another OS thread!).
   - **Explicit Lengths & Strides**: Every array argument across the C ABI carries explicit `(ptr, len: usize, stride: usize)` and documented read-only vs write-only mutability.
3. **Run-Owned Error State**:
   - Every fallible C API call accepts an optional out-parameter `NumenomicsError** out_err` (an opaque heap-owned error object freed via `numenomics_error_free`). Errors produced on worker threads are moved into the run-owned error object and returned cleanly on the caller thread without relying on fragile thread-local state.
4. **Immutable, Independently Ref-Counted Exported Views**:
   - Raw buffer exports return `NumenomicsBufferView { data: *const f64, ndim: u32, shape: [usize; 4], strides_elems: [usize; 4], owner: *mut c_void, release: extern "C" fn(*mut c_void) }` backed by a dedicated per-view `Arc` clone in Rust (one owned `release` callback per exported view); tabular exports use the **Arrow C Data Interface** (`FFI_ArrowArray` / `FFI_ArrowSchema`) with standard `release` callbacks.
   - **Lifetime AND Immutability Guarantee**: `Arc` guarantees lifetime, **not** immutability. Freeing `NumenomicsResult*` decrements only the result handle's reference; each exported view holds its own `Arc` clone and frees the underlying Rust memory **exactly once** when the last view calls `release(owner)`. Consumers MUST treat `data: *const f64` as strictly **read-only** (Python marks NumPy views `WRITEABLE = False`; Julia wraps them in `NumenomicsReadOnlyArray`, never writable `unsafe_wrap(Array, ...)`).
5. **Julia Integration (`Numenomics.jl`)**:
   - Distributed via `BinaryBuilder.jl` / Yggdrasil (`numenomics_jll`).
   - Maps `LogDensityProblems.capabilities(m)` onto `CapabilitySet`, registers `CallerThreadOnly` `@cfunction` trampolines by default (running on the Julia-owned calling task with `try/catch`, `ThreadId`-checked eval & release, and `GC.@preserve` / rooted handle table), wraps exported `NumenomicsBufferView` buffers in a **read-only `NumenomicsReadOnlyArray <: AbstractArray`** whose `finalizer` calls `release(owner)` (forbidding `setindex!` and never returning writable `unsafe_wrap(Array, ...)`), and provides explicit `copy_draws` for mutable Julia `Array{Float64, 3}` copies.

### 5.3 Python Bridge (`numenomics-py`)

Built with **`pyo3 0.30.1` + `maturin 1.14` + `numpy 0.30.0` + `dlpark 0.9.1` + `pyo3-arrow`**:

- **Honest Three-Tier Execution Model**:
  1. **Verified Native C-ABI Oracles (`ConcurrentWorkers`, GIL-free via `py.detach`)**: BridgeStan-compiled `.so`/`.dylib`/`.dll` libraries, Numba `@cfunc` (compiled in `nopython` mode), or explicitly attested native C/C++/Cython `nogil` pointers.
  2. **Host-Orchestrated Batched DLPack Oracles (JAX / PyTorch)**: Uses `dlpark 0.9.1` (`DLManagedTensorVersioned` `PyCapsule`) on CPU or Vulkan GPU (obeying Section 4.2 synchronization/cancellation rules), acquiring the GIL once per batch of $B$ states to amortize Python overhead without falsely claiming JAX XLA FFI exports arbitrary JAX models as GIL-free C callbacks.
  3. **Prototyping Python / Unverified `ctypes` Callables (`CallerThreadOnly`)**: Executes strictly on the calling Python thread under the GIL with `try/except` trampoline capture, explicitly stamped `gil_bound = true` in `ProvenanceRecord`.
- **Outputs**: Exposes **read-only (`WRITEABLE = False` set BEFORE handing to Python)** ref-counted strided NumPy views with **one dedicated owned release capsule per exported view** (verified to outlive the Python `InferenceResult` handle and reject writes with `ValueError`), Arrow tables (`pyo3-arrow`), ArviZ `InferenceData` (reshaping/splitting named variables into `(chain, draw, *var_shape)`), and typed Python objects for `WeightedParticles`, `SignedUnbiasedEstimate`, `CertifiedBound`, `ModelGraphEvidence`, and `AuditVerdict`.

### 5.4 R Bridge (`numenomics-r`) — Measured Phase 0 CRAN Gate

- **Measured Binding Selection (`extendr` vs `savvy`)**: `extendr` / `rextendr` is the **provisional default**, gated by a mandatory **Phase 0 CRAN feasibility benchmark** comparing `extendr` and `savvy` on the exact same R-only engine closure (standalone release `Cargo.toml` + `Cargo.lock`, Layers 0–3 excluding `numenomics-gpu` and optional `clarabel` BLAS/LAPACK):
  1. Compressed source tarball size vs CRAN's **10 MB guidance**
  2. Clean offline `R CMD INSTALL` compile time at **`CARGO_BUILD_JOBS=2`**
  3. Peak compiler RSS memory
  4. Clean installation on **Windows Rtools GNU target (`x86_64-pc-windows-gnu`)** in addition to native MSVC CI
- **Main-Thread Safety, C-Side Interrupt Protection & Stan Ergonomics**:
  - All R callbacks are strictly `CallerThreadOnly` (enforcing registration-thread OS `ThreadId` on both eval and release), invoked through a **C-side protected wrapper (`R_ToplevelExec` or `R_UnwindProtect` + C cleanup with deferred `R_ContinueUnwind` after all Rust stack frames exit)** covering **ALL** nonlocal R exits—both `error` conditions and `R_CheckUserInterrupt` user interrupts (`R_tryCatchError` alone is forbidden because interrupts would `longjmp` across live Rust frames!). Closures are rooted via `R_PreserveObject` for the entire registration lifetime and verified by a **real interrupted-R-evaluation test** in CI.
  - Accepts a **BridgeStan-compiled library** path + data JSON directly, plus a `cmdstanr` helper that compiles a `.stan` model into a BridgeStan library (`STAN_THREADS=true`)—distinct from a standalone CmdStan executable.
  - Materializes `ChainDraws` into `posterior::draws_array` via one contiguous non-transposed copy into R-owned `REALSXP` storage, plus typed S3 classes for non-chain `ResultPayload` variants and their paired diagnostic summaries.

### 5.5 Browser WebAssembly Bridge (`numenomics-wasm`)

Built with **`wasm-bindgen 0.2`** targeting **`wasm32-unknown-unknown` with `std`** and `-C target-feature=+simd128`:

- Links strictly against Layers 0–2a (`numenomics-core`, `numenomics-diag`, `numenomics-algo` default features)—zero `rayon`, zero `libloading`, zero GPU, zero BLAS/LAPACK.
- Calls the exact same `Plan::prepare(oracle, device) -> PreparedRun` in `numenomics-core`, guaranteeing identical validation rejections in the browser as on native Rust/FFI.
- Runs single-threaded (`CallerThreadOnly`) by default with step-chunked iterators (`step_batch(n_steps)`) so browser visualizations run on any static host without COOP/COEP headers.

---

## 6. Mapping All 14 Papers into Phased Implementation Slices

### 6.1 Master 14-Paper Architectural Matrix (Frozen Round 3 Contracts)

| Paper / Method | Crate | Required Capabilities & Inputs | `ExecutionPrecision` / `GuaranteeLevel` | `ResultPayload` | Phase | Key Contract Requirements (Round 3) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline NUTS / HMC** | `numenomics-algo` | `DensityOracle`, `GRAD` (`Lebesgue`, unconstrained, `includes_jacobian = true`) | `Fp64` / `ExactReplay` | `ChainDraws` | **1A** | Preallocated leapfrog scratch, dual averaging, `faer` diagonal/dense mass matrix, `Philox-4x32-10` substreams. Rejects `ReferenceMeasure::Counting` and `SimulatorOnly`. |
| **Paper 14: `HZ-PSIS` & Uncapped $\hat{R}$/ESS** | `numenomics-diag` | Raw log-weights (weighted) or draws (chain) | `Fp64` / `Empirical` | Paired (`ImportanceDiagnostics` / `ChainDiagnostics`) | **1A** | Separate exact Pareto-oracle concentration result from fitted finite-sample diagnostics (`k_2nd`, heuristic `k_safe`, Fisher buffer). Specify smoothing, clipping, tail length $M$, insufficient-sample rules, and `TailIndexOutcome` preserving **Paper 08's undefined index** vs **Paper 14's numerical sentinel** on tied weights! |
| **Paper 01: Jet-Sheaf Atlas** | `numenomics-algo` | `GRAD`, `HESSIAN`/`HVP`, `TAYLOR_JET_AFFINE` (Ph. 1B affine) / `TAYLOR_PATH_JET` (curved) | `Fp64` / `Empirical` | `WeightedParticles` | **1B** | Canonical `Jet4` convention = Taylor coefficients $c_k = \frac{1}{k!} f^{(k)}(0)$ (explicit factorial conversion helpers). Curved charts compose $\exp(s)$, PoU, and nonlinear chart map + Jacobian—a straight-line jet does NOT supply this! Scope initial release to affine charts and accept a `TaylorPath4` (or composed scalar jet) evaluator for curved charts; test all 5 coefficients ($k=0..4$) on a curved chart. |
| **Paper 04: Lévy Curl-Transport** | `numenomics-algo` (+ `gpu` Ph. 2) | `GRAD`, `BATCH_GRAD`, `FrozenTransportPlan` (or pilot budget); `Exact` normalization for $\hat{Z}$ | `Fp64` / `Empirical` | `WeightedParticles` | **1B** (CPU/WASM); **2** (Vulkan) | Separate pilot-fitted `FrozenTransportPlan` from inference request. Train controls in `PHASE_PILOT_ADAPT`, freeze, and execute production with independent `PHASE_PRODUCTION` randomness, even antithetic particle count, and raw target values. Preserve ancestry; distinguish unbiased $\hat{Z}$ from biased $\log\hat{Z}$. CPU/WASM milestone budgets pilot fitting or accepts pre-fitted plan. |
| **Paper 08: Polished Black-Box INLA** | `numenomics-algo` | `GRAD`, `HESSIAN`/`HVP` + explicit partition mode (`UserSupplied`, `HigherOrderAd`, or costed `FiniteDiffHeuristic`) | `Fp64` / `Empirical` | `WeightedParticles` | **1B** | **Phase 1 BridgeStan default Hessian/HVP is finite-difference** (parsed strictly via `KEY=VALUE` `BRIDGESTAN_AD_HESSIAN == "true"`, never substring presence!) and cannot directly supply exact $\nabla_z(v^\top H(z)v)$ & diagonal Hessian derivatives! Support supplied partition, higher-order callback, or explicitly costed/stamped FD heuristic. Preserve raw evidence weights, Sobol Student-$t$ MIS law, fresh iid proposals for IMH fallback, and undefined tied-weight index. |
| **Paper 10: Coalescence Unbiased HMC** | `numenomics-algo` (+ `gpu` Ph. 2) | `GRAD`, `BATCH_GRAD`, observable $h(\theta)$, lag $L$, window $[k, m]$ | `Fp64` / `ExactReplay` | `SignedUnbiasedEstimate` | **1B** (CPU); **2** (Vulkan) | Accept observable $h$, lag, and averaging window. Return signed replicate estimates, meeting times $\tau_r$, and completion status. On step cap or cancellation, **preserve resumable pair state or report explicit censoring**—NEVER discard unfinished pairs! Test exact meeting, post-meeting coalescence, and streaming vs stored-path equality. |
| **Paper 11: Speculative Parallel-in-Time HMC** | `numenomics-gpu` + `algo` | Frozen surrogate `DraftOracle` (`GRAD`) + target **`BATCH_LOG_DENSITY`** (exact target grad NOT required!) | `Fp64` or `MixedDraftFp64Verify` / `ExactReplay` | `ChainDraws` | **2** | Principal kernel uses frozen surrogate gradient + batched exact scalar log-densities (mixed precision is optional!). Distinct `BATCH_LOG_DENSITY` capability avoids rejecting gradient-free exact targets. Test committed trajectory parity against sequential surrogate-proposal HMC with identical step-indexed `Philox` randomness, including first disagreement. |
| **Paper 02: Spatial-JIT Krylov–Magnus HMC** | `numenomics-gpu` + `algo` | `GRAD`, `HVP`, deterministic low-p force (`bf16`/`fp32`) | `MixedDraftFp64Verify` (probed `bf16` or software emulation) / `ExactReplay` | `ChainDraws` | **2** | Deterministic low-precision force evaluation + IEEE-754 `f64` state & endpoint evaluations + **reverse tier-membership check** + **auxiliary-anchor proposal-density ratio** in MH acceptance (FP64 energy check alone is incomplete!). Test guard-boundary and reverse-map fixtures. |
| **Paper 05: CROWN-OS\* Exact Sampling** | `numenomics-algo` + `gpu` + `numenomics-core::cert` verifier | `BOX_BOUND_PROBLEM`: factored base (tilted box masses + exact tail sampler) + box likelihood bounds + **justified global exterior ceiling** | `Fp64` / **`Certified`** (via `CrownOsVerifier`) or `Uncertified` | `WeightedParticles` / `CertifiedBound` | **2** | A DAG or box-bound callback alone cannot cover $\mathbb{R}^d$! Require factored base, box bounds, and exterior ceiling. Ship supported primitive subset + pure-Rust outward-rounded interval/coverage/transcendental verifier in `numenomics-core::cert` before arbitrary graph imports. |
| **Paper 06: FEP Model Graph** | `numenomics-algo` | `MODEL_GRAPH`: multi-target Oracles + edges with explicit `CoordinateMap` + normalized conditional pseudo-priors + reference vertex | `Fp64` / `Empirical` | `ModelGraphEvidence` | **2** | Multi-target problem (matching param names NEVER imply matching coordinates/measures!). Require explicit coordinate correspondence & normalized conditional pseudo-priors for private coords. Preserve endpoint draw & chain identity for cross-edge shared-draw covariance; identify reference vertex. |
| **Paper 09: Stein-SOS Certified Moments** | `numenomics-algo` (`sdp-solver` opt-in) + `numenomics-core::cert` verifier | `POLYNOMIAL_MOMENT_PROBLEM`: polynomial objective $p(\theta)$, potential/transfer, domain, boundary/compactification assumptions (absolute normalization NOT required) | `Fp64` / **`Certified`** (via `SteinSosVerifier`) or `Uncertified` | `CertifiedBound` | **2** | Candidate SDP solve via optional native `clarabel` (BLAS/LAPACK isolated behind `sdp-solver`). Independent pure-Rust `SteinSosVerifier` in `numenomics-core::cert` reconstructs PSD Gram matrices, accumulates dual polynomial residual in **exact dyadic arithmetic**, rounds endpoints outward, and returns replayable proof inputs. Unbounded targets require explicit compactification or tail arguments. |
| **Paper 13: Single-Pass GenBayes MBAR** | `numenomics-algo` | `SPLIT_PRIOR_LIK`, `POINTWISE_LOG_LIK`, `POINTWISE_SCORES`, optional `POINTWISE_CURVATURE` (HC2) + obs order / cluster IDs | `Fp64` / `Empirical` | `WeightedParticles` / `AuditVerdict` | **2** | Stan `log_lik` GQ provides values only, not $\nabla_\theta \ell_i$ or HC2 individual curvatures/leverages. Prior/likelihood split guarantees tempering scales ONLY likelihood (leaving prior & Jacobian untempered). Carry obs order/cluster IDs for Bartlett-HAC/CR1; return structured refusal in `AuditVerdict` if root or PD-covariance check fails. |
| **Paper 07: Compiler-Pass Reparameterization** | `numenomics-algo` | `WHITEBOX_DAG` taint + numeric `HESSIAN` probes + selected 3rd/4th derivatives (or explicit Hessian-only fallback) | `Fp64` / `ExactReplay` | `ChainDraws` (with reparam provenance) | **3** | Full pass requires graph taint + Hessian probes + selected 3rd/4th derivatives. Record exact passes executed in `ProvenanceRecord`; freeze fitted triangular bijection before sampling; test inverse & log-Jacobian parity. Stamp Hessian-only affine whitening separately (`ReparamPass::AffineHessianWhitening`). |
| **Paper 03: Bayes-AFL Adversarial Fuzzer** | `numenomics-algo` (verification harness) | Generated invertible transform AST + iid truth draws + latent responsibilities + solver telemetry (solver sees `GRAD` + `BATCH_GRAD`) | `Fp64` / `Empirical` | `AuditVerdict` | **3** | Lives in verification/audit harness. Retains solvability gate; commits frozen shrunk regression fixtures for ordinary PR CI and runs live coverage-guided fuzzing nightly. |
| **Paper 12: Aegis-ABI Amortized Exact** | `numenomics-gpu` (`amortized`) | `SimulatorOracle` (`SIMULATOR`, `CONDITIONABLE`, **NO fake `log_density`**) vs `TractableSimulatorOracle` (`DensityOracle + SimulatorOracle`) | `Fp32Approx` (train) + `Fp64` (weight/SBC) / `Empirical` | `WeightedParticles` / `AuditVerdict` | **3** | Explicitly separate `TractableSimulatorOracle` mode (evaluable prior, likelihood, learned proposal) from pure `SimulatorOracle` mode (no `log_density`, can refuse escalation, density/evidence plans statically & dynamically rejected). SBC requires `TractableSimulatorOracle::condition_on(y_sim)` to bind a fresh `DensityOracle` to simulated data. |

### 6.2 Phased Delivery Plan

- **Phase 0 — Foundation, Parity Gates & R Binding Benchmark**:
  - Implement `numenomics-core` (`LocalOracle`, `DensityOracle`, `SyncOracle`, `SimulatorOracle`, `TractableSimulatorOracle`, `ErasedDensityEvaluator`, `ErasedSimulatorEvaluator`, `ExecutionAffinity`, `OracleKind`, `DensitySemantics`, `ExecutionPrecision`, `numenomics-core::cert` with module-private/`pub(crate)` `CertificateSeal`, `UnverifiedProofArtifact`, sealed `VerifiedCertificate`, `GuaranteeLevel`, and `verify_proof_artifact(...)` seam, bound `PreparedRun` / `PreparedParallelRun`, `Philox-4x32-10` with pinned test vectors, type-paired `InferenceResult` & `ResultPayload` value types, `faer`/`pulp` helpers), verified against the borrowed-slice local oracle compile-pass fixture (`rustc 1.99` zero `E0521`).
  - Implement `numenomics-stan` + `numenomics-stan-worker` with all upstream protections (strict `KEY=VALUE` `STAN_THREADS`/`BRIDGESTAN_AD_HESSIAN` parsing, process-global AD lock for opt-in in-process non-`STAN_THREADS`, keep-loaded unload safety) and pass the random-`transformed data` parity gate (scalar vs batch vs restarted worker).
  - Run the **measured Phase 0 CRAN gate** comparing `extendr` vs `savvy` on the standalone R-only engine manifest (tarball size vs 10 MB, offline `-j2` build time, peak RAM, Windows Rtools GNU target).
  - Stand up CI across Linux, macOS, Windows MSVC, Windows Rtools GNU, and `wasm32-unknown-unknown` (`std` + `+simd128`).
- **Phase 1A — Narrow End-to-End Vertical Slice (Pre-ABI-Freeze Proof)** (walked through in full in Section 7):
  - One native Rust target + one caller-thread foreign callback (`numenomics-ffi`), NUTS (`ChainDraws`), one weighted importance estimator (`WeightedParticles`), Paper 14 diagnostics (`TailIndexOutcome`), and compile/type-level design counterexamples for Paper 10 (`SignedUnbiasedEstimate`) and Paper 09 (`CertifiedBound`).
- **Phase 1B — Full CPU/WASM MVP & Language Bridges**:
  - Complete Papers 14, 01 (affine charts first, then curved Taylor-path), 04, 08 (supplied partition / higher-order / costed FD heuristic), and 10, plus `numenomics-ffi` (`Numenomics.jl`), `numenomics-py`, `numenomics-r`, and `numenomics-wasm`.
- **Phase 2 — GPU Compute, Independent Verifiers, Multi-Model & GenBayes**:
  - Stand up `numenomics-gpu` (vendor-neutral Vulkan via `wgpu 31.0.1` + `SHADER_F64` + `dlpark 0.9.1`), Papers 11, 02 (probed `bf16` or deterministic software emulation), 05 (+ `numenomics-core::cert::CrownOsVerifier`), 06, 09 (+ `numenomics-core::cert::SteinSosVerifier` + opt-in `numenomics-algo/sdp-solver`), and 13.
- **Phase 3 — White-Box IR, Adversarial Fuzzing & Amortized Inference**:
  - Implement Papers 07, 03 (integrated into nightly CI), and 12 (behind `numenomics-gpu/amortized`).

---

## 7. Phase 1A Vertical Slice Walkthrough (End-to-End Trace & ABI Counterexamples)

Before freezing the Layer 0 and Layer 4 ABIs, Phase 1A implements and exercises a narrow vertical slice proving **validation → execution → failure → ownership/drop** end to end, stress-tested against two non-draw counterexamples (Paper 10 and Paper 09).

### 7.1 Target Pair Exercised
1. **Native Rust Target (`GaussianTarget`)**: Implements `DensityOracle` and `SyncOracle` (`ExecutionAffinity::ConcurrentWorkers`, `CapabilitySet::LOG_DENSITY | GRAD`, `OracleKind::Density(Lebesgue / UnconstrainedEuclidean / Exact / includes_jacobian = true)`), plus a non-`'static` borrowed-slice `BorrowedSliceGaussian<'d>` (`DensityOracle`, `CallerThreadOnly`) proving HRTB-free local kernel compilation.
2. **Caller-Thread Foreign Callback (`FfiCallbackOracle`)**: Registered across `numenomics-ffi` with a nullable-slot `NumenomicsOracleVTable { struct_size, abi_version: 1, affinity: CALLER_THREAD_ONLY, oracle_kind: DENSITY, capabilities: LOG_DENSITY | GRAD, semantics: Lebesgue / Unknown / UnconstrainedEuclidean / includes_jacobian=true, retain_context: Some(..), release_context: Some(..), log_density: Some(..), log_density_grad: Some(..) }` wrapped in a host trampoline (simulating R's C-side `R_ToplevelExec`/`R_UnwindProtect` interrupt-safe wrapper or Julia's `@cfunction` `try/catch`). Captures registration-thread OS `ThreadId`.

### 7.2 End-to-End Trace: Registration → Bound Preparation → Execution → Failure → Ownership/Drop

#### A. Registration & Bound Preparation Gate (Identical Across Rust, FFI, and WASM)
1. **Valid Parallel NUTS on `GaussianTarget` (`CpuParallel`, 4 chains, `Fp64`)**: `NutsPlan::prepare_parallel(&gaussian, &cpu_device)` verifies `DensityOracle`, `SyncOracle`, `ConcurrentWorkers`, `GRAD`, `ReferenceMeasure::Lebesgue`, `UnconstrainedEuclidean + includes_jacobian`, and `Fp64` on CPU -> returns `Ok(PreparedParallelRun<'o, GaussianTarget, NutsPlan>)` bound directly to `&gaussian` and `&cpu_device` (impossible to swap in another oracle!).
2. **Invalid Parallel NUTS on `FfiCallbackOracle` (`CpuParallel`, 4 chains)**: Rejected both statically (does not implement `SyncOracle`) and dynamically via `prepare_parallel` (`PlanValidationError::AffinityViolation { required: ConcurrentWorkers, actual: CallerThreadOnly }`) before any thread or buffer is allocated. Switching to `NutsPlan::prepare(&ffi_oracle, &cpu_caller_device)` binds `PreparedRun` cleanly and runs 4 chains sequentially on the caller thread using deterministic per-chain `Philox-4x32-10` substreams!
3. **Invalid Continuous NUTS on Discrete Target (`ReferenceMeasure::Counting`)**: `NutsPlan::prepare` fails immediately with `Err(PlanValidationError::IncompatibleReferenceMeasure { required: Lebesgue, actual: Counting })`.
4. **Invalid Density Plan on Pure `SimulatorOracle` (`OracleKind::SimulatorOnly`)**: Rejected at compile time (does not implement `DensityOracle`) AND dynamically on erased FFI handles with `Err(PlanValidationError::DensityOracleRequired)`.
5. **Invalid Weighted Importance Estimator requesting absolute `log Z` on `FfiCallbackOracle` (`NormalizationProvenance::Unknown`)**: fails immediately with `Err(PlanValidationError::IncompatibleDensitySemantics { required: Exact, actual: Unknown })`—identically in Rust, C FFI, and WASM.
6. **Malformed VTable Registration (`capabilities` advertises `GRAD`, `log_density_grad == None`, or truncated `struct_size`)**: rejected at **`numenomics_oracle_create`** (before any `prepare` call can ever run) with **`OracleError::MalformedVTable`** / run-owned `NumenomicsError` (`NUMENOMICS_ERR_MALFORMED_VTABLE`).

#### B. Execution & Type-Paired Diagnostics
1. **NUTS (`ResultPayload::ChainDraws { data, diagnostics }`)**:
   - `run_nuts_parallel(prepared_parallel)` spawns 4 `WorkerEvaluator`s (bounded by `O::WorkerEvaluator: GradEvaluator`) across `rayon` (each with `PHASE_PILOT_ADAPT` then `PHASE_PRODUCTION` `Philox` streams). `run_nuts_local(prepared_local)` acquires a local evaluator (bounded by `O::Evaluator<'o>: GradEvaluator`, zero `E0521`) on the registration thread (verifying `ThreadId` identity) and runs 4 chains sequentially with identical `(chain_id, step_idx)` `Philox` addresses.
   - `numenomics-diag` computes `ChainDiagnostics { split_rank_rhat, ess_bulk, ess_tail, mcse, e_bfmi, n_divergent }`.
   - Returns private-field `InferenceResult` constructed via checked constructor with `GuaranteeLevel::ExactReplay` and `ResultPayload::ChainDraws { data, diagnostics }` (read via `result.guarantee()`, `result.payload()`).
2. **Weighted Importance Estimator (`ResultPayload::WeightedParticles { data, diagnostics }`) + Paper 14 Diagnostics**:
   - Evaluates proposal draws and raw log-weights $\log w_i$ (using `PHASE_PRODUCTION` `Philox` streams).
   - `numenomics-diag` computes `ImportanceDiagnostics { tail_index, ess_is, .. }` paired inside `ResultPayload::WeightedParticles { data, diagnostics }`, where `tail_index` reports `TailIndexOutcome`:
     - On normal non-tied weights: `Fitted { k_2nd, k_safe_heuristic, fisher_buffer, tail_len, .. }`.
     - On all-tied weights: preserves both **Paper 08's undefined index (`UndefinedTiedWeights`)** and **Paper 14's explicit numerical sentinel (`TiedWeightSentinel`)** via consumer policy rather than silently conflating them.
   - Pairing `WeightedParticles` with `ChainDiagnostics` is **unrepresentable at the type level**!

#### C. Failure, Interrupt & Cancellation Paths
1. **Outside-Support ($-\infty$)**: Callback returns `EVAL_OUTSIDE_SUPPORT` -> `EvalOutcome::OutsideSupport` -> MH cleanly rejects proposal (or assigns zero weight); run continues without error.
2. **Recoverable Model Domain Error**: Callback catches domain error and returns `EVAL_DOMAIN_ERROR` + message -> `OracleError::DomainError` -> NUTS records divergence/rejection in sample stats and continues (or aborts if threshold exceeded).
3. **Host Exception Inside Callback Trampoline**: Foreign trampoline catches host exception (never unwinding across `extern "C"`!), writes error text into `err_buf`, returns `EVAL_HOST_EXCEPTION` -> Rust aborts cleanly, moves the error into run-owned `NumenomicsError*`, returns negative status to caller on the calling thread, and releases all worker handles.
4. **Real R Interrupt vs Mid-Run Cancellation**:
   - In R, a real user interrupt (`R_CheckUserInterrupt` / `SIGINT` during an active R callback) is intercepted by the C-side `R_ToplevelExec` / `R_UnwindProtect` trampoline (zero `longjmp` through Rust frames!), returns `EVAL_INTERRUPTED` -> `OracleError::Cancelled`, cleanly drops all Rust state, and only propagates/continues unwind after every Rust frame has exited.
   - Cooperative atomic cancellation triggers `OracleError::Cancelled` cleanly between steps (never leaving foreign contexts leaked or GPU slabs un-synchronized).

#### D. Ownership, Immutability & Drop Trace
1. At `numenomics_oracle_create`, Rust reads the `struct_size` prefix, validates all `Option<extern "C" fn>` slots, records `owner_thread = ThreadId`, and invokes `retain_context(user_data)` (requiring status `0`; host roots closure/model).
2. `numenomics_run` clones the `Arc<FfiContextGuard>` into the active run (guaranteeing context retention through the last active run) and returns `NumenomicsResult*` owning `Arc<ChainDrawsArchive>`.
3. Caller exports a zero-copy view:
   - C ABI / Julia: `numenomics_result_export_view` clones the `Arc` into a dedicated `NumenomicsBufferView` (`owner = Arc::into_raw(...)`, `release = drop_arc`), which `Numenomics.jl` wraps in a **read-only `NumenomicsReadOnlyArray`** (never writable `unsafe_wrap(Array, ...)`!).
   - Python: `numenomics-py` exports an `F`-contiguous NumPy view with its **own dedicated `Arc` clone / release capsule** and **`WRITEABLE = False` set BEFORE returning to Python**!
4. Calling `numenomics_oracle_free` from a wrong OS thread on a `CallerThreadOnly` handle returns `NUMENOMICS_ERR_WRONG_THREAD` without calling `release_context`. Calling it on the registration thread (after the last active run finishes) invokes `release_context(user_data)` once (host unroots closure/model).
5. Caller calls `numenomics_result_free` -> decrements `Arc` count from 2 to 1; exported Python/Julia read-only views remain completely valid and readable (and reject mutation attempts)!
6. When the Python NumPy capsule or Julia `NumenomicsReadOnlyArray` finalizer drops the view, its dedicated `release(owner)` decrements `Arc` from 1 to 0 and frees the Rust buffer **exactly once** (verified in CI with an atomic drop counter and ASan/Miri).

### 7.3 Design Counterexamples Tested Before ABI Freeze

1. **Counterexample A — Paper 10 (`ResultPayload::SignedUnbiasedEstimate { data, diagnostics }`)**:
   - Proves the result ABI does not assume a rectangular `[n_draws, n_chains, n_params]` tensor or chain ESS/$\hat{R}$.
   - `SignedReplicateArchive` holds observable specification ID, lag $L$, window $[k, m]$, per-replicate signed values `Vec<f64>`, meeting times `Vec<Option<u64>>`, and `CompletionStatus { AllMet, CensoredWithResumableState { unfinished_pairs } }`, type-paired with `CoupledSignedDiagnostics`.
   - Verifies at the type level that hitting a step cap CANNOT silently drop unfinished pairs—it must either serialize resumable pair states or mark `CensoredWithResumableState`.
2. **Counterexample B — Paper 09 (`ResultPayload::CertifiedBound { data, diagnostics }` + Sealed `VerifiedCertificate`)**:
   - Proves `ExecutionPrecision::Fp64` is cleanly decoupled from `GuaranteeLevel::Certified`, works with `NormalizationProvenance::Unnormalized` / `Unknown`, and cannot be forged via deserialization.
   - Candidate solver produces an `UnverifiedProofArtifact` (holding target digest, claimed lower/upper endpoints, Gram factors, dual polynomial coefficients, domain spec, and boundary assumptions). Serializing and deserializing this artifact ALWAYS yields `UnverifiedProofArtifact` (never `GuaranteeLevel::Certified`!).
   - Pure-Rust `numenomics_core::cert::SteinSosVerifier::verify(&artifact, &target_spec)` / `verify_proof_artifact(...)` (co-located in `numenomics-core::cert` with module-private `CertificateSeal`, zero `clarabel`, zero BLAS/LAPACK) replays PSD Gram reconstruction + exact-dyadic dual residual against the actual target and claimed endpoints, returning `GuaranteeLevel::Certified(Box<VerifiedCertificate>)` on a valid proof, and `GuaranteeLevel::Uncertified { reason: ResidualExceedsMargin | TargetMismatch }` when a test deliberately perturbs a single Gram entry by $10^{-6}$ or swaps the target spec.

---

## 8. Claim-Matched Verification, Failure Taxonomy & CI Matrix

Verification matches each test directly to its mathematical claim rather than applying one uniform check to heterogeneous algorithms:

1. **Exact-Truth Golden Suite & Compile-Pass/Fail Trait Fixtures (Every PR)**:
   - **Trait Ergonomics & Borrowed-Oracle Compile Fixture (Mandatory)**: Compiles a non-`'static` borrowed-slice local oracle (`BorrowedSliceGaussian<'d> { mean: &'d [f64] }` borrowing a local stack `Vec<f64>`) through `NutsPlan::prepare` -> `run_nuts_local` / `run_nuts_local_borrowed` (proving **zero `rustc E0521`** on Rust 1.99+), a parallel `SyncOracle` (`OwnedGaussian`) through `prepare_parallel` -> `run_nuts_parallel`, a pure `SimulatorOracle` through `SbiPlan::prepare_simulator` (with compile-fail `trybuild` test proving `NutsPlan::prepare` rejects pure `SimulatorOracle` statically!), and a `trybuild` test proving external crates (including `numenomics-diag` and `numenomics-algo`) cannot construct `CertificateSeal` or `VerifiedCertificate` directly, nor forge `GuaranteeLevel::Certified` via `serde::Deserialize` or mismatch it with `ResultPayload`.
   - Analytic reference targets: Isotropic Gaussian ($d \in \{2, 20, 100\}$), 2D Separated Bimodal Mixture, **Student-$t_6$** (finite 4th moment -> valid covariance MCSE checks), **Heavy-Tailed Student-$t_{2.5}$** (finite variance, **infinite 4th moment** -> tested via **quantiles and CDF KS bounds**, NEVER Gaussian MCSE bounds on sample covariance!), Neal's Funnel ($d = 10$), Rosenbrock Banana, and Eight Schools (via BridgeStan when Stan toolchain is present).
   - Verifies Paper 14 `TailIndexOutcome` diagnostics (both fitted `k_2nd`/heuristic `k_safe`/Fisher buffer and tied-weight Paper 08 undefined vs Paper 14 sentinel behavior).
2. **Claim-Matched Algorithm Verification (Nightly & Release)**:
   - **SBC for Generative Posterior Samplers (NUTS, Papers 01, 02, 04, 08, 11, 12 tractable)**: Requires `TractableSimulatorOracle::condition_on(y_sim)` generating fresh `DensityOracle` instances per simulated dataset, with rank construction appropriate to the returned payload (recognizing SBC is necessary but not sufficient—paired with exact-truth and invariance checks).
   - **Paper 01 (Curved Charts)**: Exact comparison of all 5 Taylor coefficients ($k=0..4$) against an analytic reference on a curved chart.
   - **Paper 02 (Spatial-JIT)**: Guard-boundary transition tests and reverse tier-membership / auxiliary-anchor proposal-ratio parity fixtures.
   - **Paper 05 (CROWN-OS\*)**: Verified containment tests (true mass / target density strictly inside certified interval), exterior global ceiling soundness, and rejection of corrupted box partitions or swapped target specs as `Uncertified`.
   - **Paper 09 (Stein-SOS)**: Independent pure-Rust proof replay via `numenomics_core::cert::SteinSosVerifier::verify(&artifact, &target)` / `verify_proof_artifact(...)` verifying valid certificates (`Certified(VerifiedCertificate)`), untrusted-deserialization confinement (`Deserialize -> UnverifiedProofArtifact`), and rejection of deliberately perturbed Gram/residual artifacts or mismatched targets/endpoints (`Uncertified`), runnable on CPU and WASM without `clarabel`.
   - **Paper 10 (Coalescence HMC)**: Replicate-mean unbiasedness test against exact analytic expectations, exact meeting & continued post-meeting coalescence test, streaming vs stored-path equality test, and non-censoring cap test.
   - **Paper 11 (Speculative HMC)**: Exact pathwise equivalence against sequential surrogate-proposal HMC under identical step-indexed `Philox-4x32-10` draws, explicitly testing the first draft/exact disagreement without requiring exact target gradients.
3. **Deterministic `Philox-4x32-10` Replay & Concurrency Invariance (Every PR)**:
   - Pinned golden test vectors for `Philox-4x32-10` across CPU, WASM, and (Phase 2) Vulkan GPU.
   - Asserts identical uniform streams under varying worker counts (`n_threads = 1` vs `8`) and varying batch boundaries (`batch_size = 1` vs `16` vs `64`), plus isolated phase domains (pilot vs production vs resampling vs Stan model construction vs Stan GQ).
4. **Non-Bypassable Negative Validation & Registration Rejection Tests (Every PR)**:
   - **Plan Preparation Rejections (`PlanValidationError` — identical across Rust, FFI, and WASM)**: `Fp64` on `GpuWebGpu` or `GpuVulkan` without `SHADER_F64`, native `Bf16` on `GpuVulkan` without `supports_bf16`, `CallerThreadOnly` or `AnyThreadSerialized` on `prepare_parallel`, incompatible `ReferenceMeasure` (e.g. `Counting` for continuous NUTS/HMC), density/evidence plan on `OracleKind::SimulatorOnly`, absolute evidence on `NormalizationProvenance::Unknown`, and missing capability bits.
   - **Registration-Time FFI VTable & Retain Rejections (`OracleError::MalformedVTable` / `NUMENOMICS_ERR_MALFORMED_VTABLE` & `OracleError::RetainFailed` / `NUMENOMICS_ERR_RETAIN_FAILED`)**: null vtable pointer, truncated `struct_size` (proving no out-of-bounds read past `struct_size` under ASan/Miri!), unsupported `abi_version`, and `None` function pointer for `release_context` or any advertised capability bit (all mapping to `MalformedVTable` / `NUMENOMICS_ERR_MALFORMED_VTABLE`), plus failing `retain_context` (mapping to `RetainFailed` / `NUMENOMICS_ERR_RETAIN_FAILED` and confirming `release_context` is NOT invoked when `retain` fails).
5. **Failure Taxonomy, BridgeStan Parity & FFI/Runtime Safety Audits (Every PR)**:
   - Explicitly tests all evaluation outcomes: `OutsideSupport` ($-\infty$), recoverable `DomainError`, `NonFiniteOutput` (`NaN`/`+inf`), `AffinityViolation`, and fatal `BackendFailure` / `Cancelled`.
   - **BridgeStan Safety & Parity Gate**:
     - Unit-tests strict `KEY=VALUE` parsing of `bs_model_info()` confirming `BRIDGESTAN_AD_HESSIAN=false` stamps `DerivativeSource::FiniteDiffHeuristic` and ONLY `BRIDGESTAN_AD_HESSIAN=true` stamps `ExactAd` (and same for `STAN_THREADS=false` vs `=true`).
     - Exercises `STAN_THREADS=true` parallel runs, keep-loaded drop safety, non-`STAN_THREADS` multi-handle isolation (`numenomics-stan-worker` default + process-global AD lock in opt-in in-process mode), and a Stan fixture with RNG in `transformed data` verifying exact parity across scalar in-process, batched `numenomics-stan-worker` pool, and restarted-worker evaluations.
   - **FFI & Binding Safety Suite**: Tests host-trampoline error return (never panicking across `extern "C"`), **real interrupted-R-evaluation (`R_CheckUserInterrupt` / `SIGINT` inside an active R callback via the C-side `R_ToplevelExec`/`R_UnwindProtect` trampoline—NOT merely an atomic cancellation token!)**, wrong-thread evaluation AND wrong-thread `numenomics_oracle_free` rejection (`NUMENOMICS_ERR_WRONG_THREAD`), forced host GC during callbacks, re-entry isolation, teardown with outstanding runs (confirming `retain` holds through the last active run), run-owned error transfer from worker to caller thread, **NumPy view `WRITEABLE == False` enforcement (mutation raises `ValueError`) + one owned release callback per view**, **Julia `NumenomicsReadOnlyArray` immutability (`setindex!` throws) + `copy_draws` mutability**, and exported views outliving `numenomics_result_free` and freeing Rust memory **exactly once** (under ASan / Miri where applicable).
6. **Adversarial Continuous Fuzzing (Phase 3)**:
   - `Bayes-AFL` (Paper 03) runs frozen shrunk fixtures in ordinary PR CI and live coverage-guided fuzzing nightly, preserving its solvability gate.

### Continuous Integration Matrix

| Target / Job | Frequency | Checks |
| :--- | :--- | :--- |
| `x86_64-unknown-linux-gnu` | Every PR | Full workspace `cargo test`, `clippy --all-targets`, borrowed-oracle & compile-fail `trybuild` fixtures, crate-DAG upward/lateral dependency check, `numenomics-py` pytest (incl. `WRITEABLE = False` & multi-view lifetime tests), `numenomics-r` `R CMD check` (offline `-j2`, incl. real `R_CheckUserInterrupt` callback test), `numenomics-ffi` C + Julia smoke test (sized-prefix vtable, `ThreadId` eval/release, GC-during-callback, `NumenomicsReadOnlyArray` immutability & view lifetime), BridgeStan `KEY=VALUE` parsing, `STAN_THREADS` on/off + random-`transformed data` worker parity |
| `aarch64-apple-darwin` | Every PR | Native NEON SIMD tests, `maturin` wheel & R package offline build |
| `x86_64-pc-windows-msvc` | Every PR | Native MSVC build, Python wheel, Windows named-pipe `numenomics-stan-worker` tests |
| `x86_64-pc-windows-gnu` (Rtools) | Every PR | **CRAN-required Windows Rtools GNU target** build & `R CMD check` for `numenomics-r` |
| `wasm32-unknown-unknown` (`std`) | Every PR | `cargo check --target wasm32-unknown-unknown` on `core`, `diag`, `algo` (default), `wasm` (`+simd128`) + headless `wasm-bindgen-test` (including validation parity & `numenomics-core::cert` pure-Rust verifier tests) |
| `Vulkan (AMD / Intel / NVIDIA / Lavapipe runner)` | Nightly & GPU PRs | `numenomics-gpu` `vulkan` (`wgpu` + `SHADER_F64`) `Fp64` & `MixedDraftFp64Verify`, missing-`SHADER_F64` / missing-`bf16` rejection unit tests, DLPack interop, claim-matched verification |

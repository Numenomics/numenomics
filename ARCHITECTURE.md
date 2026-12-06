# Architecture

This document specifies the technical architecture of `numenomics`: a Rust-core probabilistic inference engine for CPU, GPU, and browser WebAssembly (`wasm32-unknown-unknown` with `std`) with first-class Bridges to Stan (BridgeStan-compiled libraries), Python, R, and Julia.

All domain terms follow [GLOSSARY.md](GLOSSARY.md). Architectural prose follows deep-module design vocabulary (**module**, **interface**, **implementation**, **depth**, **seam**, **adapter**, **leverage**, **locality**).

---

## 1. Design Philosophy & Deep-Module Discipline

Probabilistic inference systems routinely decay into shallow wrapper soup: thin layers invoking foreign callbacks on unsafe OS threads, leaking autodiff quirks into samplers, conflating floating-point execution with mathematical proof, and forcing incompatible result types into one generic draw array. `numenomics` prevents that decay through five structural rules:

1. **Deep modules behind narrow seams.** Each inference method (NUTS, Jet-Sheaf Atlas, Lévy Curl-Transport, Polished INLA, Coalescence HMC, Speculative HMC, Spatial-JIT Krylov–Magnus, CROWN-OS\*, FEP Model Graph, Stein-SOS, GenBayes MBAR) is a deep module whose external interface takes a `ValidatedPlan` and an Oracle and returns a typed `InferenceResult`, hiding integrators, preconditioners, scratch buffers, and diagnostic synthesis inside its implementation.
2. **Caller-thread safety by default.** `LocalOracle` (`!Send`, `!Sync` allowed) is the universal baseline. Parallel worker dispatch requires `SyncOracle: LocalOracle + Send + Sync` and explicit `ExecutionAffinity::ConcurrentWorkers`.
3. **Non-bypassable validation.** Plan validation lives in WASM-clean `numenomics-core` (`InferencePlan::validate -> ValidatedPlan`). Pure Rust, FFI/Julia, Python, R, and browser WASM callers all pass through the exact same gate and receive identical rejections for invalid plans.
4. **Honest precision and independent certification.** `ExecutionPrecision` (`Fp64`, `MixedDraftFp64Verify`, `Fp32Approx`) is strictly decoupled from `GuaranteeLevel` (`Empirical`, `ExactReplay`, `Certified`, `Uncertified`). Floating-point `Fp64` execution never self-certifies mathematical bounds.
5. **The interface is the test surface.** Verification suites match each test to its mathematical claim across the public `LocalOracle`/`SyncOracle` -> `ValidatedPlan` -> `InferenceResult` seam.

---

## 2. Workspace Crate Graph & Strictly Downward Layering

The workspace is strictly layered into five acyclic tiers (`Layer 0` through `Layer 4`). **Every dependency points strictly downward; zero lateral edges and zero upward imports are permitted.**

Crucially:
- **Layer 0 (`numenomics-core`)** owns all shared traits, non-bypassable validation (`ValidatedPlan`), `Philox-4x32-10` RNG, and all shared result, diagnostic, certificate, and provenance **value types**.
- **Layer 1 (`numenomics-diag`)** owns diagnostic **computation** (Paper 14 `HZ-PSIS`, rank-$\hat{R}$, uncapped ESS) and pure-Rust **independent certificate verifiers** (Papers 05 & 09).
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
        ALGO["numenomics-algo (NUTS + Papers 01, 03-10, 13; opt-in rayon, sdp-solver, dual)"]
        GPU["numenomics-gpu (cubecl 0.11 CUDA/WGPU + cudarc 0.19; Papers 02, 04, 05, 10-12)"]
        STAN["numenomics-stan (BridgeStan 2.9+ C ABI + upstream guards + numenomics-stan-worker bin)"]
    end

    subgraph L1["Layer 1: Diagnostics & Independent Verifiers"]
        DIAG["numenomics-diag (Paper 14 HZ-PSIS, rank-Rhat, uncapped ESS, Paper 05 & 09 Pure-Rust Verifiers)"]
    end

    subgraph L0["Layer 0: Browser-WASM-Clean Core (std, Zero OS/IO/Threads/GPU/BLAS)"]
        CORE["numenomics-core (LocalOracle/SyncOracle, Erased traits, ValidatedPlan, Philox RNG, DensitySemantics, Result value types, faer/pulp)"]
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
| **Layer 0** | `numenomics-core` | Pure Rust + `std` (`faer` with `["std", "linalg", "sparse-linalg"]`, `pulp`, `serde`, `thiserror`). **Zero** OS threads, filesystem, sockets, `libloading`, GPU, BLAS/LAPACK, or `std::time`. We target browser WASM (`wasm32-unknown-unknown` with `std`) and do **not** claim untested `no_std + alloc`. | **Mandatory** |
| **Layer 1** | `numenomics-diag` | Depends strictly on `numenomics-core`. Pure deterministic `f64` & exact-dyadic/interval post-processing and independent verification. Zero BLAS/LAPACK. | **Mandatory** |
| **Layer 2a** | `numenomics-algo` | Depends strictly on `numenomics-core`, `numenomics-diag`. Default features are single-threaded, BLAS-free, and WASM-clean. Opt-in Cargo features: `parallel` (`rayon`), `dual` (`num-dual`), and native-only `sdp-solver` (`clarabel` + platform BLAS/LAPACK for Paper 09 candidate solves). | **Mandatory (default features)** |
| **Layer 2b** | `numenomics-gpu` | Depends strictly on `numenomics-core`, `cubecl`, optional `cudarc`, optional `burn` (Phase 3 `amortized`). Never imported by `core`, `diag`, `algo`, `stan`, `wasm`, or CRAN `r`. | Never |
| **Layer 2c** | `numenomics-stan` | Depends strictly on `numenomics-core`, `libloading`, IPC primitives. Also builds the dedicated `numenomics-stan-worker` helper binary. Sits strictly below `numenomics-engine`. | Never |
| **Layer 3** | `numenomics-engine` | Native façade depending strictly downward on `algo`, optional `gpu`, optional `stan`, `diag`, and `core`. Owns `rayon` dispatch, clock/host provenance stamping, and process-pool orchestration. | Never |
| **Layer 4** | `numenomics-ffi`, `numenomics-py`, `numenomics-r`, `numenomics-wasm` | Thin leaf adapters containing **zero inference math**. `ffi`/`py`/`r` depend on `numenomics-engine`; `wasm` depends on `algo`, `diag`, `core`. | `numenomics-wasm` only |

---

## 3. Thread-Affinity-Safe, Capability-Stratified Oracle Hierarchy

The 14 papers require radically different mathematical queries: scalar `logp` and `grad` for NUTS and Lévy bridges, 4th-order directional or curved-path Taylor jets for Paper 01, deterministic low-precision forces + HVP + reverse tier checks for Paper 02, batched exact scalar `logp` without exact gradients for Paper 11, split prior/likelihood pointwise scores and curvatures for Paper 13, factored base + exterior ceiling + box bounds for Paper 05, multi-target model graphs with coordinate maps for Paper 06, and conditionable simulators for Paper 12 and SBC.

Equally critical, foreign language runtimes impose strict OS-thread and GC-lifetime rules that a blanket `Oracle: Send + Sync` trait violates. `numenomics-core` therefore separates **local caller-thread evaluation** from **multi-thread worker evaluation**, and pairs static generic traits with `dyn`-compatible erased evaluators.

### 3.1 Caller-Thread Baseline (`LocalOracle`), `SyncOracle`, and `ExecutionAffinity`

```rust
/// Declares which OS threads may legally invoke an Oracle's evaluator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ExecutionAffinity {
    /// MUST execute strictly on the OS thread that created/registered the Oracle.
    /// Mandatory for R callbacks (R main thread only), default Julia `@cfunction`
    /// callbacks (Julia-owned calling task), unverified Python callbacks, and WASM.
    /// A mutex on a rayon worker thread does NOT satisfy this contract.
    CallerThreadOnly,
    /// May execute on another OS thread only under mutual exclusion (one active call
    /// at a time). Example: in-process serialized fallback for non-`STAN_THREADS`
    /// BridgeStan. NEVER valid for R main-thread-only callbacks.
    AnyThreadSerialized,
    /// Truly thread-safe across independent concurrent OS worker threads.
    /// Requires implementing `SyncOracle` (`Send + Sync`) with `WorkerEvaluator: Send`.
    ConcurrentWorkers,
}

/// Distinguishes mathematically valid outside-support evaluations from domain rejections,
/// numerical faults, and fatal runtime/FFI failures.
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
    /// Missing advertised capability or malformed vtable function pointer.
    #[error("unsupported capability: {0:?}")]
    UnsupportedCapability(CapabilitySet),
    /// Fatal backend, IPC, host-runtime exception, or cancellation error.
    /// Aborts execution cleanly with run-owned error state.
    #[error("backend failure: {message}")]
    BackendFailure { message: String },
    /// Execution cancelled cooperatively by caller or timeout.
    #[error("execution cancelled")]
    Cancelled,
}

/// Universal baseline target handle (`!Send`, `!Sync` permitted).
/// Local evaluators may borrow the model directly without `Arc` or locking.
pub trait LocalOracle {
    type Evaluator<'a>: LocalOracleEvaluator
    where
        Self: 'a;

    fn descriptor(&self) -> OracleDescriptor;

    /// Acquire a caller-thread mutable evaluator owning reusable scratch buffers.
    fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError>;
}

/// Multi-thread capable target handle (`Send + Sync`).
/// Implemented ONLY by adapters proven OS-thread-safe (pure Rust targets,
/// `STAN_THREADS=true` BridgeStan, `numenomics-stan-worker` IPC pool, verified
/// native C-ABI pointers, or explicitly synchronized device dispatchers).
pub trait SyncOracle: LocalOracle + Send + Sync {
    type WorkerEvaluator: LocalOracleEvaluator + Send + 'static;

    /// Spawn an independent per-worker evaluator owning thread-local scratch,
    /// per-thread `bs_rng*`, or a dedicated IPC pipe to a worker process.
    fn spawn_worker_evaluator(&self) -> Result<Self::WorkerEvaluator, OracleError>;
}

/// Per-evaluator base trait (Tier 0). Need NOT be `Send`.
pub trait LocalOracleEvaluator {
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
```

#### Mandatory Per-Runtime Thread-Affinity & Rooting Rules

- **R (`numenomics-r`)**: Every R callback is unconditionally `ExecutionAffinity::CallerThreadOnly` and executes **exclusively on R's main OS thread**. `numenomics-engine` NEVER dispatches an R callback onto a `rayon` worker thread, even behind a mutex. The R model closure, callback environment, and auxiliary data are rooted via `R_PreserveObject` (or a package-owned preserve list) for the entire registration lifetime and released deterministically on oracle drop.
- **Julia (`Numenomics.jl` over `numenomics-ffi`)**: Although Julia 1.9 added automatic foreign-thread adoption for `@cfunction`, foreign-thread adoption establishes neither thread safety of an arbitrary `LogDensityProblems.jl` model nor GC liveness of captured closures. Julia callbacks therefore **default to `ExecutionAffinity::CallerThreadOnly`** running synchronously on the Julia-owned calling task. Models, closures, and contexts are rooted (`GC.@preserve` / global rooted `IdDict` handle table) for the full registration lifetime. Opt-in `ConcurrentWorkers` requires explicit user attestation (`unsafe_threadsafe = true`) plus rooted immutable model state.
- **Python (`numenomics-py`)**: A `ctypes` function pointer may be a trampoline back into the Python interpreter, and JAX XLA FFI registers native C/C++ code **for JAX to invoke**—it does *not* export an arbitrary JAX model as a GIL-free C callback. Therefore:
  - Plain Python callables and unverified `ctypes` pointers default to `CallerThreadOnly` (GIL-acquired on the calling thread, stamped `gil_bound = true` in `ProvenanceRecord`).
  - Batched JAX/PyTorch DLPack callables run via host-orchestrated batching (Section 4.2), acquiring the GIL once per batch of $B$ states on the orchestrating thread (`CallerThreadOnly` or `AnyThreadSerialized` with explicit `Python::attach`).
  - Only **proven native C-ABI targets** (BridgeStan `.so`, Numba `@cfunc` compiled in `nopython` mode, or C/C++/Cython `nogil` pointers with explicit unsafe attestation) may declare `ConcurrentWorkers` and execute under `py.detach(...)`.
- **Mandatory Lifetime & Concurrency Tests**: Every language bridge must pass automated tests covering: (1) cooperative cancellation mid-run, (2) forced host GC during callback execution (`gc()` in R, `GC.gc()` in Julia, `gc.collect()` in Python), (3) callback re-entry rejection/isolation, and (4) handle teardown while work is outstanding or after an early error.

### 3.2 Stratified Capability Tiers

Every specialized mathematical operation is an explicit, opt-in subtrait (static Rust) and capability bit + typed vtable slot (dynamic/FFI). Operations with distinct mathematical contracts—such as batched scalar log-densities vs batched gradients, or affine directional jets vs curved Taylor paths—are explicitly separated:

| Tier | Capability Bit(s) & Trait | Core Operation(s) | Primary Consumers | Typical Providers |
| :--- | :--- | :--- | :--- | :--- |
| **0** | `LOG_DENSITY` (`LocalOracleEvaluator`) | `log_density(theta) -> EvalOutcome<f64>`; optional `CONSTRAIN` | MH, IS, baseline SMC | All Oracles |
| **1** | `GRAD` (`GradEvaluator`) | `log_density_grad(theta, grad_out) -> EvalOutcome<f64>` | NUTS/HMC, Papers 03, 04, 06, 08, 10 | BridgeStan, `LogDensityProblems.jl`, JAX/PyTorch, Numba, Rust |
| **2a** | `HVP`, `HESSIAN`, `HIGHER_ORDER_DERIV` (`HvpEvaluator`, `HessianEvaluator`, `HigherOrderEvaluator`) | `log_density_hvp(theta, v, out)`; `log_density_hessian(theta, out)`; optional 3rd/4th-order probes (`\nabla_z(v^\top H(z) v)`). Declares `DerivativeSource::ExactAd` vs `FiniteDiffHeuristic`! | Papers 01, 02, 07, 08 | BridgeStan (`bs_log_density_hessian*` — note FD default unless `BRIDGESTAN_AD_HESSIAN`), JAX/PyTorch nested AD, Rust `num-dual` |
| **2b** | `BATCH_LOG_DENSITY` (`BatchScalarOracle`) & `BATCH_GRAD` (`BatchGradOracle`) | `log_density_batch(states_slab, lps_out)` (**no exact grad required!**); `log_density_grad_batch(states_slab, lps_out, grads_out)` | **Paper 11** (`BATCH_LOG_DENSITY`), Papers 03, 04, 10, multi-chain SIMD/GPU (`BATCH_GRAD`) | `cubecl` kernels, BridgeStan threaded/`numenomics-stan-worker` pool, DLPack JAX/PyTorch |
| **2c** | `MIXED_PRECISION` (`LowPrecisionForceEvaluator`) & `DRAFT_ORACLE` | Deterministic low-precision force evaluation (`bf16`/`fp32`) + frozen surrogate gradient (`DraftOracle`) | **Paper 02** (deterministic low-p force), **Paper 11** (frozen surrogate grad) | `cubecl-cuda` (CC $\ge 8.0$ for `bf16`), CPU emulated `bf16`/`fp32`, frozen neural/Laplace surrogate |
| **3a** | `TAYLOR_JET_AFFINE` & `TAYLOR_PATH_JET` (`TaylorJetEvaluator`) | Fixed 4th-order Taylor coefficients $c_k = \frac{1}{k!} \frac{d^k}{dt^k}\big|_{t=0} f(\gamma(t))$ (`Jet4 = [f64; 5]`): affine ray $\gamma(t) = \theta + t v$ or curved Taylor path $\gamma(t) = \sum_{k=0}^4 \gamma_k t^k$ | **Paper 01** (Jet-Sheaf Atlas: affine charts first; curved charts via Taylor path) | Pure Rust `Jet4` / `num-dual`, JAX `jax.experimental.jet` |
| **3b** | `SPLIT_PRIOR_LIK`, `POINTWISE_LOG_LIK`, `POINTWISE_SCORES`, `POINTWISE_CURVATURE` | Separate `log_prior_and_jacobian(theta)` + per-observation $\ell_i(\theta)$, $\nabla_\theta \ell_i(\theta)$, optional $\nabla^2_\theta \ell_i(\theta)$ / leverage + obs ordering or cluster IDs | **Paper 13** (GenBayes MBAR + HC2/HAC/CR1), PSIS-LOO | Split-likelihood Rust/C/Python/Julia callbacks (note: Stan `log_lik` GQ provides values only, not $\nabla_\theta \ell_i$) |
| **4a** | `WHITEBOX_DAG`, `BOX_BOUND_PROBLEM`, `POLYNOMIAL_MOMENT_PROBLEM` | Factored base (tilted box masses + exact tail sampler) + box likelihood bounds + justified exterior global ceiling (**Paper 05**); `DagIr` taint + Hessian/3rd/4th probes (**Paper 07**); polynomial objective + potential/transfer + domain + boundary/compactification (**Paper 09**) | **Paper 05** (CROWN-OS\*), **Paper 07** (Compiler Reparam), **Paper 09** (Stein-SOS) | Supported Rust primitive builder, verified `jaxpr`/`stanc3` subset exporters |
| **4b** | `MODEL_GRAPH` (`ModelGraphProblem`) | Multi-target vertex Oracles + edges with explicit `CoordinateMap` and normalized conditional pseudo-priors + reference vertex ID | **Paper 06** (FEP Model Graph) | Multi-Oracle problem composed from Tier 1 Oracles |
| **4c** | `SIMULATOR`, `CONDITIONABLE_TARGET`, `TRACTABLE_LIKELIHOOD` | `sample_prior(substream, theta_out)`, `simulate_data(theta, substream, y_out)`, `condition_on(y_sim) -> FreshOracle`, plus explicit tractable-likelihood vs simulator-only mode | **Paper 12** (Aegis-ABI), SBC verification harness | Pure Rust test targets, Python/R/Julia generative + conditioning adapters |

### 3.3 Provenance-Aware `DensitySemantics`

Two booleans cannot distinguish an audited exact normalizing constant from Stan's `propto = false` (which retains built-in distribution constants but cannot restore a manually omitted likelihood offset or verify prior propriety). `numenomics-core` therefore models full density provenance:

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
```

#### Density Semantics Validation by Requested Output

| Requested Output | Required `CoordinateSpace` & Jacobian | Required `NormalizationProvenance` |
| :--- | :--- | :--- |
| **Posterior Sampling** (`ChainDraws`, `SignedUnbiasedEstimate`) | `UnconstrainedEuclidean` + `includes_jacobian == true` | Any (`Exact`, `KnownRelative`, `Unnormalized`, `Unknown`) |
| **Absolute Marginal Likelihood ($\hat{Z}, \log \hat{Z}$)** | `UnconstrainedEuclidean` + `includes_jacobian == true` | **`Exact` ONLY** (unattested BridgeStan `propto = false` is rejected until caller supplies explicit `ConstantAttestation` stamped into `ProvenanceRecord`) |
| **Relative Evidence / FEP Graph** (`ModelGraphEvidence`) | Matched per edge via explicit `CoordinateMap` + `includes_jacobian == true` | **`Exact`** OR matching **`KnownRelative { ref_id }`** across connected vertices |
| **Stein-SOS Moment Bounds** (Paper 09, `CertifiedBound`) | Declared problem domain (bounded or explicitly compactified) | Any — Stein moment equations do **not** require absolute target normalization |

### 3.4 Non-Bypassable WASM-Clean Validation & `dyn`-Compatible Erased Oracles

#### Non-Bypassable `ValidatedPlan` (Layer 0)

All semantic, capability, thread-affinity, density-semantics, and hardware-precision checks live in **`numenomics-core`** via:

```rust
/// Opaque, private-field executable plan. Constructible ONLY via `InferencePlan::validate`.
pub struct ValidatedPlan { /* private fields */ }

impl InferencePlan {
    pub fn validate(
        &self,
        oracle: &OracleDescriptor,
        target: &TargetCapabilities,
    ) -> Result<ValidatedPlan, PlanValidationError> { ... }
}
```

Every public entry point—generic Rust functions in `numenomics-algo`, native execution in `numenomics-engine`, C ABI in `numenomics-ffi`, Python in `numenomics-py`, R in `numenomics-r`, and browser WASM in `numenomics-wasm`—accepts `&ValidatedPlan` (or calls `InferencePlan::validate` internally before any allocation or sampling step). Validation checks:
1. **Capabilities & vtable integrity:** `oracle.capabilities.contains(required)` AND for dynamic/FFI oracles, every advertised capability bit was verified to have a **non-null function pointer** at construction (`OracleError::MalformedVTable` otherwise).
2. **Thread affinity:** `ExecutionTarget::CpuParallel` / worker-thread pools are rejected with `PlanValidationError::AffinityViolation` whenever `oracle.affinity == ExecutionAffinity::CallerThreadOnly`.
3. **Density semantics:** `oracle.density_semantics` satisfies the requested output's measure, coordinate, Jacobian, and normalization provenance rules.
4. **Execution precision × hardware capability:** `self.execution_precision` is supported by the individually probed `TargetCapabilities` (e.g., `Fp64` rejected on `GpuWgpu`; `MixedDraftFp64Verify { draft: Bf16 }` on CUDA rejected if `cuda_cc < (8, 0)`).

Result: a generic Rust model, a foreign callback, and a browser WASM caller receive the **exact same `PlanValidationError`** for the same invalid plan.

#### Static Generics vs `dyn`-Compatible Erased Evaluators

Rust trait objects cannot hold associated types like `type Evaluator<'a>` or `const`-generic methods like `log_density_jet<const K: usize>`. `numenomics-core` cleanly separates the two dispatch worlds:

- **Static Generic Rust Kernels (`numenomics-algo`)**: Generic over `O: LocalOracle` (or `O: SyncOracle`) and capability subtraits (`where for<'a> O::Evaluator<'a>: GradEvaluator`) for full monomorphization and inlining.
- **`dyn`-Compatible Erased Evaluators (Registries, `ModelGraph`, FFI)**: Concrete adapters (`DynamicLocalOracle`, `DynamicSyncOracle`) implement `LocalOracle` / `SyncOracle` by wrapping an explicitly `dyn`-compatible trait `ErasedLocalEvaluator`:
  - Zero associated types; zero `const`-generic methods.
  - Exposes concrete typed methods returning `Result<EvalOutcome<...>, OracleError>` (or `UnsupportedCapability` only if called outside a validated plan): `log_density`, `log_density_grad`, `log_density_hvp`, `log_density_hessian`, `log_density_batch`, `log_density_grad_batch`, `log_density_jet4(&mut self, path: &TaylorPath4, out: &mut Jet4)` (fixed 4th-order `[f64; 5]`, or runtime-checked slice `log_density_jet_slice`), `pointwise_log_lik_scores`, etc.
  - Static Rust kernels run directly against `DynamicLocalOracle` / `DynamicSyncOracle` without duplicating a single line of inference algorithm code!

---

## 4. Compute, GPU Execution, Precision vs Certification, Portable RNG & Typed Results

### 4.1 CPU Numerics (`faer` + `pulp` + optional `rayon`)

- **Dense & Sparse Linear Algebra (`faer 0.24.4`)**: Configured explicitly as `faer = { version = "0.24.4", default-features = false, features = ["std", "linalg", "sparse-linalg"] }`—BLAS-free, `rayon`-free inside Layer 0 (preventing nested thread oversubscription inside outer chain parallelism), and browser-WASM-clean. Powers mass-matrix Cholesky whitening (NUTS, Paper 10), block-Hessian Schur complements and $\log\det H_{xx}$ (Paper 08), weighted Graph Laplacian GLS solves (Paper 06), and HC2/HAC/CR1 Path-Sandwich covariances (Paper 13). `nalgebra 0.35.0` is limited to small fixed-dimension `num-dual` interop.
- **Portable SIMD (`pulp 0.22.3`)**: Stable-Rust runtime CPU feature dispatch (AVX-512, AVX2, ARM NEON, WASM `simd128`) for leapfrog kicks, `Jet4` truncated polynomial algebra (Cauchy product in $O(K^2)$ scalar ops), Chambers–Mallows–Stuck transforms (Paper 04), and vectorized GPD/Chebyshev evaluations (Paper 14).
- **Special Functions (`numenomics-core::special`)**: Pure-Rust `f64` implementations of `erfcx`, `log_ndtr`, `ndtri` (with explicit error-bound metadata consumed by the Paper 05 verifier), analytic continuation of Hurwitz zeta $\zeta(s, a)$ with Euler–Maclaurin remainder control, and Brent's root finder `brentq` (Paper 14).
- **Scratch Reuse (Qualified Honesty)**: Rust sampler kernels preallocate and reuse all evaluator scratch buffers (`theta`, `grad`, `hvp`, `Jet4`, leapfrog momentum) in hot loops with zero Rust-side per-step heap allocation. External targets (such as Stan's reverse-mode autodiff arena or foreign language callbacks) may still allocate internally.
- **Deterministic Parallel Reductions**: All `rayon` reductions (batch log-sum-exp, split-$\hat{R}$, ESS, MBAR fixed-point updates) use fixed index-keyed binary reduction trees so CPU results are invariant to `n_threads`.

### 4.2 GPU Compute: Device-Compiled vs Host-Orchestrated Execution

A raw CUDA pointer makes device memory accessible; it does **not** let a `cubecl` GPU kernel call BridgeStan, Julia, or Python. `numenomics-gpu` therefore defines **two distinct GPU execution paths**:

1. **Path A — Device-Compiled Models (`cubecl 0.11.4` `#[cube]` kernels)**:
   - Both the target log-density/force model and the inference kernel (Paper 02 Krylov–Magnus, Paper 04 Lévy curl-transport, Paper 05 batched CROWN box evaluation, Paper 10 coupled chain ensembles, Paper 11 speculative lookahead + exact verification) are authored in `#[cube]` and compiled via `cubecl-cuda` (PTX/CUDA), `cubecl-wgpu` (`fp32` draft / neural only), or `cubecl-cpu` (LLVM+SIMD verification target).
   - Entire rollouts stay on-device with zero host round-trips per step.
2. **Path B — Host-Orchestrated Batched Device Transfers (`cudarc 0.19.10` + `dlpark 0.9.1`)**:
   - External GPU frameworks (JAX, PyTorch) keep their compiled model on-device. Rust maintains `[batch, param]` working storage on the same device (strictly decoupled from canonical column-major result archive layout) and invokes the foreign batched evaluator once per batch via `DLManagedTensorVersioned` (`dlpark 0.9.1`).
   - **Mandatory Device-Buffer & Synchronization Contract**: Every `DeviceSlab` handoff specifies and checks:
     - **Device & Context Identity**: exact `DLDevice { device_type, device_id }` and CUDA primary context match (mismatched device/GPU ID fails validation immediately).
     - **Layout & Mutability**: explicit `dtype` (`f64`, `f32`, `bf16`), `shape = [batch, dim]`, element/byte `strides`, and read-only input vs write-only output buffers (never aliasing in-place across the FFI boundary).
     - **Ownership & Lifetime**: ref-counted `DLManagedTensorVersioned` deleter; Rust never reuses or frees an input/output slab until the foreign consumer invokes its deleter or signals completion.
     - **Stream Handoff & Completion Events**: explicit CUDA stream (`CUstream`) passed via DLPack stream protocol; Rust records a CUDA event (`cuEventRecord`) before handoff and waits (`cuStreamWaitEvent` / event sync) on output readiness before reading or enqueueing the next step.
     - **Cancellation Before Buffer Reuse**: if a run is cancelled or fails while a device batch is in flight, Rust synchronizes on the pending completion event before freeing or recycling any working slab—preventing GPU use-after-free.

#### Per-Feature Hardware Probing (No Coarse Guessing)

Hardware capabilities are probed individually into `TargetCapabilities`:
- `supports_fp64`: `true` on CPU/WASM and CUDA devices passing FP64 capability check (CC $\ge 6.0$); **`false` on `GpuWgpu`/WGSL**.
- `supports_native_bf16`: **`true` ONLY on CUDA Compute Capability $\ge 8.0$ (Ampere and newer)**; `false` on CUDA CC 6.x/7.x (Pascal/Volta/Turing lack native BF16 arithmetic!) and WGPU.
- `supports_fp32`: `true` on all targets.

### 4.3 Decoupled `ExecutionPrecision` vs `GuaranteeLevel` & Independent Verifiers

Floating-point `f64` execution—whether on CPU or CUDA—does **not** establish the mathematical guarantees of Paper 05 (CROWN-OS\*) or Paper 09 (Stein-SOS). `numenomics-core` therefore decouples **how arithmetic runs** from **what epistemic guarantee the result carries**:

```rust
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

/// Epistemic status attached to every InferenceResult, strictly separate from ExecutionPrecision.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum GuaranteeLevel {
    /// Standard Monte Carlo / numerical estimate backed by empirical diagnostics.
    Empirical,
    /// Deterministic replayable trajectory or exact-invariance MH transition under stated
    /// `ExecutionPrecision` (e.g., NUTS, Paper 02 with reverse tier + anchor check, Paper 11).
    ExactReplay,
    /// Issued EXCLUSIVELY by an independent pure-Rust verifier checking explicit assumptions
    /// and replayable proof inputs (Papers 05 & 09).
    Certified(Box<CertificatePayload>),
    /// Verification was requested/applicable but failed, was skipped, or lacked assumptions.
    Uncertified { reason: UncertifiedReason },
}
```

#### `ExecutionTarget` × `ExecutionPrecision` Enforcement Matrix

| `ExecutionTarget` | `Fp64` | `MixedDraftFp64Verify { Fp32 }` | `MixedDraftFp64Verify { Bf16 }` | `Fp32Approx` |
| :--- | :--- | :--- | :--- | :--- |
| `CpuCallerThread` | **Allowed** | **Allowed** | **Allowed** (emulated deterministic `bf16`) | **Allowed** (stamped) |
| `CpuParallel` (`rayon`) | **Allowed** | **Allowed** | **Allowed** (emulated deterministic `bf16`) | **Allowed** (stamped) |
| `WasmSimd` (`wasm32` + `std`) | **Allowed** | **Allowed** | **Allowed** (emulated deterministic `bf16`) | **Allowed** (stamped) |
| `GpuCuda` (CC $6.0 \le \text{CC} < 8.0$) | **Allowed** (probed `f64`) | **Allowed** (`f32` + `f64`) | **HARD REJECTED** (`Bf16RequiresCc80`) | **Allowed** (stamped) |
| `GpuCuda` (CC $\ge 8.0$) | **Allowed** (native `f64`) | **Allowed** (`f32` + `f64`) | **Allowed** (native `bf16` + `f64`) | **Allowed** (stamped) |
| `GpuWgpu` (Vulkan/Metal/WGSL) | **HARD REJECTED** (`Fp64Unsupported`) | **Split-device only** (WGPU `f32` draft + CPU `f64` verify) | **HARD REJECTED** | **Allowed** (stamped) |

#### Independent Pure-Rust Certificate Verifier Seam (`numenomics-diag`)

Candidate generation (CPU, GPU, or optional `clarabel` SDP) is strictly separated from verification:

- **Paper 05 Verifier (`CrownOsVerifier`)**: Pure Rust, BLAS-free, runnable on CPU and WASM. Independently verifies: (1) disjoint/complete partition coverage over the bounded domain and ancestor-box hierarchy consistency, (2) outward-rounded interval arithmetic (`next_down`/`next_up` or directed-rounding emulation) on every primitive op, (3) explicit certified error envelopes for transcendental functions (`exp`, `log`, `erfcx`, `log_ndtr`, `ndtri`), and (4) validity of the justified exterior global ceiling on $\mathbb{R}^d \setminus \bigcup B_i$.
- **Paper 09 Verifier (`SteinSosVerifier`)**: Pure Rust, BLAS-free, runnable on CPU and WASM. Independently reconstructs PSD Gram matrices from solver factors ($G = L L^\top$ with certified positive-semidefinite eigenvalue/Cholesky margin), accumulates the dual polynomial residual in **exact dyadic arithmetic** (arbitrary-precision integer mantissa $\times 2^e$), and rounds moment lower/upper endpoints strictly outward.
- **Candidate-Solver Isolation**: `clarabel` SDP solves require a platform BLAS/LAPACK backend (`sdp-openblas`, `sdp-accelerate`, `sdp-mkl`, or `sdp-netlib`). That dependency lives exclusively behind the opt-in native feature `numenomics-algo/sdp-solver`—never in default features, WASM, or CRAN R bundles. Any proof artifact produced by a native solver can be verified independently on any platform (including browser WASM) by `SteinSosVerifier`.
- **Failure Honesty**: If any verifier check fails or an assumption is missing, the verifier MUST return `GuaranteeLevel::Uncertified { reason }` (never silently downgrading to a pass).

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
  - **Requires matching arithmetic backend + model build hash:** Derived Box–Muller/Ziggurat normals, transcendental evaluations, external Stan/Python/R/Julia log-density outputs, and downstream MH accept/reject trajectories (because FMA contraction, `libm` variants, or CUDA math libraries can differ by 1 ULP). `ProvenanceRecord` therefore records the exact arithmetic backend, FMA mode, library/model hash, and RNG spec version.

### 4.5 Typed `InferenceResult` & `ResultPayload`

A single draw tensor cannot represent lagged signed Glynn–Rhee replicates (Paper 10), certified polynomial moment intervals (Paper 09), multi-model relative evidence graphs (Paper 06), or audit refusals (Papers 03, 12, 13)—and allowing chain ESS or split rank-$\hat{R}$ to run on weighted particles or signed terms produces statistically meaningless numbers. `numenomics-core` therefore defines a strictly typed `InferenceResult`:

```rust
pub struct InferenceResult {
    pub provenance: ProvenanceRecord,
    pub guarantee: GuaranteeLevel,
    pub diagnostics: DiagnosticReport,
    pub payload: ResultPayload,
}

pub enum ResultPayload {
    /// Standard MCMC draws (NUTS, HMC, Paper 02, Paper 07, Paper 11).
    ChainDraws(ChainDrawsArchive),
    /// Importance-weighted particle clouds & evidence (Papers 01, 04, 05, 08, 12 tractable).
    WeightedParticles(WeightedParticlesArchive),
    /// Lagged coupled-chain signed replicates (Paper 10).
    SignedUnbiasedEstimate(SignedReplicateArchive),
    /// Independently verifiable bounds & replayable proof inputs (Papers 05, 09).
    CertifiedBound(CertifiedBoundArchive),
    /// Multi-target relative log-evidences, reference vertex, and shared-draw covariance (Paper 06).
    ModelGraphEvidence(ModelGraphEvidenceArchive),
    /// Structured verification, calibration, or refusal verdicts (Papers 03, 12, 13).
    AuditVerdict(AuditVerdictArchive),
}

/// Type-restricted diagnostics matched to `ResultPayload`.
/// Chain ESS and split rank-Rhat exist ONLY on `ChainDiagnostics`, making it impossible
/// to compute them on weighted particles, signed Glynn-Rhee terms, or bounds.
pub enum DiagnosticReport {
    Chain(ChainDiagnostics),                    // split rank-Rhat, uncapped bulk/tail ESS, MCSE, E-BFMI, divergences
    Weighted(WeightedDiagnostics),              // Paper 14 TailIndexOutcome (k_2nd, heuristic k_safe, Fisher buffer), ESS_IS, ancestry
    CoupledSigned(CoupledSignedDiagnostics),    // meeting time distribution, censoring count, replicate SE, non-censoring flag
    Certification(CertificationDiagnostics),    // verifier ID, residual/margin, coverage metrics
    ModelGraph(ModelGraphDiagnostics),          // cycle closure residuals, LOO edge blame, per-edge diagnostics
    Audit(AuditDiagnostics),                    // refusal reasons, root/covariance checks, shrunk witness info
}
```

#### Canonical `ChainDrawsArchive` Layout & Qualified Copy/View Semantics

For `ResultPayload::ChainDraws`, draws are stored in a contiguous **column-major `[n_draws, n_chains, n_params]`** `f64` buffer (`draws_unconstrained`, plus optional `draws_constrained`):
- **Python (`numpy` / `arviz`)**: Column-major layout exposes an $O(1)$ strided `F`-contiguous NumPy view backed by a ref-counted Rust owner capsule. Converting to `arviz.InferenceData` slices/reshapes into named variables with `(chain, draw, *var_shape)` axes per ArviZ's schema (not falsely claimed to be zero-copy across arbitrary variable reshapes).
- **R (`posterior::draws_array`)**: Column-major `[iteration, chain, variable]` matches `posterior::draws_array` without permutation or transpose, requiring **one contiguous copy** into R-owned `REALSXP` memory.
- **Julia (`Array{Float64, 3}`)**: Natively column-major—wrapped with `unsafe_wrap` over a ref-counted `NumenomicsBufferView` whose finalizer calls `release(owner)` when GC collects the array.

---

## 5. Ecosystem Bridges (No-PPL Strategy)

### 5.1 Stan / BridgeStan Bridge (`numenomics-stan`, Layer 2)

`numenomics-stan` loads **BridgeStan-compiled shared libraries** (2.9.0+, `.so`/`.dylib`/`.dll`) via `libloading 0.8`. A BridgeStan-compiled library is distinct from a standalone CmdStan executable; users with a `.stan` file or CmdStan model compile it to a BridgeStan library via the `cmdstanr`/`cmdstanpy`/BridgeStan helper workflow.

- **Upstream BridgeStan Protections Preserved (Mandatory)**:
  1. **ABI Version Globals Check**: At load time, inspect `bs_major_version`, `bs_minor_version`, and `bs_patch_version` before binding or invoking model symbols, failing fast on ABI mismatch.
  2. **`STAN_THREADS=true` Inspection**: Parse `bs_model_info()` at model construction time. Also inspect whether `BRIDGESTAN_AD_HESSIAN` is present and stamp `DerivativeSource::ExactAd` vs `DerivativeSource::FiniteDiffHeuristic` onto the Oracle's descriptor (critical for Paper 08!).
  3. **Unload-Deadlock Prevention (`bridgestan#111`)**: Deliberately keep loaded BridgeStan shared libraries mapped (`ManuallyDrop<Library>` + `std::mem::forget` on drop) so threaded Stan/TBB libraries never trigger unload deadlocks. `bs_model_destruct` and `bs_rng_destruct` still execute deterministically on `Drop` to free model and RNG memory cleanly; an explicit `unsafe fn unload_library` escape hatch exists only for advanced single-threaded callers.
  4. **Error String Hygiene**: Every non-null `char* err_msg` returned by BridgeStan is freed via `bs_free_error_msg` on all error paths.
- **Density Semantics Honesty**:
  - `propto = true` -> `NormalizationProvenance::Unnormalized`.
  - `propto = false` -> defaults to `NormalizationProvenance::Unknown` (retains Stan's built-in constants, but cannot prove user-written `target +=` offsets weren't dropped or that priors are proper). Callers requiring absolute evidence supply an explicit `ConstantAttestation` upgrading provenance to `Exact` or `KnownRelative { ref_id }`, recorded in `ProvenanceRecord`.
- **Non-`STAN_THREADS` Process-Pool Fallback (`numenomics-stan-worker`)**:
  When `STAN_THREADS=true` is absent and parallel execution is requested:
  - **Dedicated Helper Binary (NEVER `std::env::current_exe()`)**: `numenomics-stan` builds a standalone helper executable `numenomics-stan-worker` (in `crates/numenomics-stan/src/bin/numenomics-stan-worker.rs`), discovered in strict order: (1) explicit path in `StanPoolConfig`, (2) `NUMENOMICS_STAN_WORKER` env var, (3) co-located package binary directory (Python wheel bin / `numenomics_jll` artifact / R package `exec/`). If unavailable, fails clearly or falls back to `AnyThreadSerialized` in-process if policy permits—never invoking `R`, `python`, or `julia` as a worker!
  - **Mandatory Startup Handshake**: Before serving any evaluation, every worker completes a versioned handshake verifying:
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

1. **Exception & Unwind Contract (No Broken `catch_unwind` Myth)**:
   - `std::panic::catch_unwind` at `numenomics-ffi` entry points protects **ONLY against panics originating inside Rust** before returning to C. It **cannot** catch a panic unwinding across an `extern "C"` callback (which aborts the process / is UB in Rust), nor an R `Rf_error` (`longjmp`), nor a Julia exception crossing C, nor a bad pointer.
   - **Mandatory Runtime Trampoline Rule**: Every foreign language bridge MUST wrap its callback in a host-side trampoline that catches all host errors inside that runtime (Julia `try/catch` inside `@cfunction`, R `R_tryCatchError` on R's main thread, Python `try/except`, Rust-in-C `catch_unwind`), writes a diagnostic message into the caller-provided error buffer `(err_buf: *mut u8, err_buf_len: usize, err_written: *mut usize)`, and returns a negative `NumenomicsStatus` code (`EVAL_OUTSIDE_SUPPORT`, `EVAL_DOMAIN_ERROR`, `EVAL_HOST_EXCEPTION`, `EVAL_CANCELLED`).
2. **Versioned, Sized VTable & Context Lifecycle**:
   - `NumenomicsOracleVTable` includes:
     - `struct_size: usize` (validated against `size_of::<NumenomicsOracleVTable>()` for forward/backward ABI checks)
     - `abi_version: u32` (= `1`)
     - `affinity: u32` (`CALLER_THREAD_ONLY`, `ANY_THREAD_SERIALIZED`, `CONCURRENT_WORKERS`)
     - `capabilities: u64` (`CapabilitySet` bitmask)
     - `semantics: NumenomicsDensitySemantics`
     - `dim: usize`
     - `user_data: *mut c_void`
     - Lifecycle hooks: `retain_context: Option<extern "C" fn(*mut c_void) -> i32>`, `release_context: extern "C" fn(*mut c_void)`, `spawn_worker`, `destroy_worker`
     - Typed callback pointers (`log_density`, `log_density_grad`, `log_density_hvp`, `log_density_batch`, `log_density_grad_batch`, `log_density_jet4`, `pointwise_log_lik_scores`, etc.)
   - **Strict Pointer-vs-Capability Validation**: Oracle construction verifies that every set bit in `capabilities` has a non-null corresponding function pointer (and rejects `CONCURRENT_WORKERS` if `spawn_worker`/`destroy_worker` are inconsistent), failing immediately with `NUMENOMICS_ERR_MALFORMED_VTABLE`.
   - **Explicit Lengths & Strides**: Every array argument across the C ABI carries explicit `(ptr, len: usize, stride: usize)` and documented read-only vs write-only mutability.
3. **Run-Owned Error State**:
   - Every fallible C API call accepts an optional out-parameter `NumenomicsError** out_err` (an opaque heap-owned error object freed via `numenomics_error_free`). Errors produced on worker threads are moved into the run-owned error object and returned cleanly on the caller thread without relying on fragile thread-local state.
4. **Ref-Counted Exported Views**:
   - Raw buffer exports return `NumenomicsBufferView { data: *const f64, ndim: u32, shape: [usize; 4], strides_elems: [usize; 4], owner: *mut c_void, release: extern "C" fn(*mut c_void) }` backed by an `Arc` allocation in Rust; tabular exports use the **Arrow C Data Interface** (`FFI_ArrowArray` / `FFI_ArrowSchema`) with standard `release` callbacks.
   - **Ownership Guarantee**: Freeing `NumenomicsResult*` decrements only the result handle's reference; any live Python NumPy view or Julia `Array` holding a `NumenomicsBufferView` remains valid and frees the underlying Rust memory **exactly once** when the last view's finalizer/capsule calls `release(owner)`.
5. **Julia Integration (`Numenomics.jl`)**:
   - Distributed via `BinaryBuilder.jl` / Yggdrasil (`numenomics_jll`).
   - Maps `LogDensityProblems.capabilities(m)` onto `CapabilitySet`, registers `CallerThreadOnly` `@cfunction` trampolines by default (running on the Julia-owned calling task with `try/catch` and `GC.@preserve` / rooted handle table), and wraps exported `NumenomicsBufferView` buffers with Julia `finalizer` hooks calling `release(owner)`.

### 5.3 Python Bridge (`numenomics-py`)

Built with **`pyo3 0.30.1` + `maturin 1.14` + `numpy 0.30.0` + `dlpark 0.9.1` + `pyo3-arrow`**:

- **Honest Three-Tier Execution Model**:
  1. **Verified Native C-ABI Oracles (`ConcurrentWorkers`, GIL-free via `py.detach`)**: BridgeStan-compiled `.so`/`.dylib`/`.dll` libraries, Numba `@cfunc` (compiled in `nopython` mode), or explicitly attested native C/C++/Cython `nogil` pointers.
  2. **Host-Orchestrated Batched DLPack Oracles (JAX / PyTorch)**: Uses `dlpark 0.9.1` (`DLManagedTensorVersioned` `PyCapsule`) on CPU or CUDA (obeying Section 4.2 stream/event/cancellation rules), acquiring the GIL once per batch of $B$ states to amortize Python overhead without falsely claiming JAX XLA FFI exports arbitrary JAX models as GIL-free C callbacks.
  3. **Prototyping Python / Unverified `ctypes` Callables (`CallerThreadOnly`)**: Executes strictly on the calling Python thread under the GIL with `try/except` trampoline capture, explicitly stamped `gil_bound = true` in `ProvenanceRecord`.
- **Outputs**: Exposes ref-counted strided NumPy views (verified to outlive the Python `InferenceResult` handle), Arrow tables (`pyo3-arrow`), ArviZ `InferenceData` (reshaping/splitting named variables into `(chain, draw, *var_shape)`), and typed Python objects for `WeightedParticles`, `SignedUnbiasedEstimate`, `CertifiedBound`, `ModelGraphEvidence`, and `AuditVerdict`.

### 5.4 R Bridge (`numenomics-r`) — Measured Phase 0 CRAN Gate

- **Measured Binding Selection (`extendr` vs `savvy`)**: `extendr` / `rextendr` is the **provisional default**, gated by a mandatory **Phase 0 CRAN feasibility benchmark** comparing `extendr` and `savvy` on the exact same R-only engine closure (standalone release `Cargo.toml` + `Cargo.lock`, Layers 0–3 excluding `numenomics-gpu` and optional `clarabel` BLAS/LAPACK):
  1. Compressed source tarball size vs CRAN's **10 MB guidance**
  2. Clean offline `R CMD INSTALL` compile time at **`CARGO_BUILD_JOBS=2`**
  3. Peak compiler RSS memory
  4. Clean installation on **Windows Rtools GNU target (`x86_64-pc-windows-gnu`)** in addition to native MSVC CI
- **Main-Thread Safety & Stan Ergonomics**:
  - All R callbacks are strictly `CallerThreadOnly`, wrapped in `R_tryCatchError` on R's main OS thread, with closures rooted via `R_PreserveObject` for the entire registration lifetime.
  - Accepts a **BridgeStan-compiled library** path + data JSON directly, plus a `cmdstanr` helper that compiles a `.stan` model into a BridgeStan library (`STAN_THREADS=true`)—distinct from a standalone CmdStan executable.
  - Materializes `ChainDraws` into `posterior::draws_array` via one contiguous non-transposed copy into R-owned `REALSXP` storage, plus typed S3 classes for non-chain `ResultPayload` variants and `DiagnosticReport` summaries.

### 5.5 Browser WebAssembly Bridge (`numenomics-wasm`)

Built with **`wasm-bindgen 0.2`** targeting **`wasm32-unknown-unknown` with `std`** and `-C target-feature=+simd128`:

- Links strictly against Layers 0–2a (`numenomics-core`, `numenomics-diag`, `numenomics-algo` default features)—zero `rayon`, zero `libloading`, zero GPU, zero BLAS/LAPACK.
- Calls the exact same `InferencePlan::validate -> ValidatedPlan` in `numenomics-core`, guaranteeing identical validation rejections in the browser as on native Rust/FFI.
- Runs single-threaded (`CallerThreadOnly`) by default with step-chunked iterators (`step_batch(n_steps)`) so browser visualizations run on any static host without COOP/COEP headers.

---

## 6. Mapping All 14 Papers into Phased Implementation Slices

### 6.1 Master 14-Paper Architectural Matrix (Updated Round 2 Contracts)

| Paper / Method | Crate | Required Capabilities & Inputs | `ExecutionPrecision` / `GuaranteeLevel` | `ResultPayload` | Phase | Key Contract Requirements (Round 2) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline NUTS / HMC** | `numenomics-algo` | `GRAD` (unconstrained, `includes_jacobian = true`) | `Fp64` / `ExactReplay` | `ChainDraws` | **1A** | Preallocated leapfrog scratch, dual averaging, `faer` diagonal/dense mass matrix, `Philox-4x32-10` substreams. |
| **Paper 14: `HZ-PSIS` & Uncapped $\hat{R}$/ESS** | `numenomics-diag` | Raw log-weights (weighted) or draws (chain) | `Fp64` / `Empirical` | Diagnostics (`Weighted` / `Chain`) | **1A** | Separate exact Pareto-oracle concentration result from fitted finite-sample diagnostics (`k_2nd`, heuristic `k_safe`, Fisher buffer). Specify smoothing, clipping, tail length $M$, insufficient-sample rules, and `TailIndexOutcome` preserving **Paper 08's undefined index** vs **Paper 14's numerical sentinel** on tied weights! |
| **Paper 01: Jet-Sheaf Atlas** | `numenomics-algo` | `GRAD`, `HESSIAN`/`HVP`, `TAYLOR_JET_AFFINE` (Ph. 1B affine) / `TAYLOR_PATH_JET` (curved) | `Fp64` / `Empirical` | `WeightedParticles` | **1B** | Canonical `Jet4` convention = Taylor coefficients $c_k = \frac{1}{k!} f^{(k)}(0)$ (explicit factorial conversion helpers). Curved charts compose $\exp(s)$, PoU, and nonlinear chart map + Jacobian—a straight-line jet does NOT supply this! Scope initial release to affine charts and accept a `TaylorPath4` (or composed scalar jet) evaluator for curved charts; test all 5 coefficients ($k=0..4$) on a curved chart. |
| **Paper 04: Lévy Curl-Transport** | `numenomics-algo` (+ `gpu` Ph. 2) | `GRAD`, `BATCH_GRAD`, `FrozenTransportPlan` (or pilot budget); `Exact` normalization for $\hat{Z}$ | `Fp64` / `Empirical` | `WeightedParticles` | **1B** (CPU/WASM); **2** (CUDA) | Separate pilot-fitted `FrozenTransportPlan` from inference request. Train controls in `PHASE_PILOT_ADAPT`, freeze, and execute production with independent `PHASE_PRODUCTION` randomness, even antithetic particle count, and raw target values. Preserve ancestry; distinguish unbiased $\hat{Z}$ from biased $\log\hat{Z}$. CPU/WASM milestone budgets pilot fitting or accepts pre-fitted plan. |
| **Paper 08: Polished Black-Box INLA** | `numenomics-algo` | `GRAD`, `HESSIAN`/`HVP` + explicit partition mode (`UserSupplied`, `HigherOrderAd`, or costed `FiniteDiffHeuristic`) | `Fp64` / `Empirical` | `WeightedParticles` | **1B** | **Phase 1 BridgeStan default Hessian/HVP is finite-difference** (unless compiled with `BRIDGESTAN_AD_HESSIAN`) and cannot directly supply exact $\nabla_z(v^\top H(z)v)$ & diagonal Hessian derivatives! Support supplied partition, higher-order callback, or explicitly costed/stamped FD heuristic. Preserve raw evidence weights, Sobol Student-$t$ MIS law, fresh iid proposals for IMH fallback, and undefined tied-weight index. |
| **Paper 10: Coalescence Unbiased HMC** | `numenomics-algo` (+ `gpu` Ph. 2) | `GRAD`, `BATCH_GRAD`, observable $h(\theta)$, lag $L$, window $[k, m]$ | `Fp64` / `ExactReplay` | `SignedUnbiasedEstimate` | **1B** (CPU); **2** (CUDA) | Accept observable $h$, lag, and averaging window. Return signed replicate estimates, meeting times $\tau_r$, and completion status. On step cap or cancellation, **preserve resumable pair state or report explicit censoring**—NEVER discard unfinished pairs! Test exact meeting, post-meeting coalescence, and streaming vs stored-path equality. |
| **Paper 11: Speculative Parallel-in-Time HMC** | `numenomics-gpu` + `algo` | Frozen surrogate `DraftOracle` (`GRAD`) + target **`BATCH_LOG_DENSITY`** (exact target grad NOT required!) | `Fp64` or `MixedDraftFp64Verify` / `ExactReplay` | `ChainDraws` | **2** | Principal kernel uses frozen surrogate gradient + batched exact scalar log-densities (mixed precision is optional!). Distinct `BATCH_LOG_DENSITY` capability avoids rejecting gradient-free exact targets. Test committed trajectory parity against sequential surrogate-proposal HMC with identical step-indexed `Philox` randomness, including first disagreement. |
| **Paper 02: Spatial-JIT Krylov–Magnus HMC** | `numenomics-gpu` + `algo` | `GRAD`, `HVP`, deterministic low-p force (`bf16`/`fp32`) | `MixedDraftFp64Verify` (CUDA CC $\ge 8.0$ for `bf16`) / `ExactReplay` | `ChainDraws` | **2** | Deterministic low-precision force evaluation + IEEE-754 `f64` state & endpoint evaluations + **reverse tier-membership check** + **auxiliary-anchor proposal-density ratio** in MH acceptance (FP64 energy check alone is incomplete!). Test guard-boundary and reverse-map fixtures. |
| **Paper 05: CROWN-OS\* Exact Sampling** | `numenomics-algo` + `gpu` + `diag` verifier | `BOX_BOUND_PROBLEM`: factored base (tilted box masses + exact tail sampler) + box likelihood bounds + **justified global exterior ceiling** | `Fp64` / **`Certified`** (via `CrownOsVerifier`) or `Uncertified` | `WeightedParticles` / `CertifiedBound` | **2** | A DAG or box-bound callback alone cannot cover $\mathbb{R}^d$! Require factored base, box bounds, and exterior ceiling. Ship supported primitive subset + pure-Rust outward-rounded interval/coverage/transcendental verifier before arbitrary graph imports. |
| **Paper 06: FEP Model Graph** | `numenomics-algo` | `MODEL_GRAPH`: multi-target Oracles + edges with explicit `CoordinateMap` + normalized conditional pseudo-priors + reference vertex | `Fp64` / `Empirical` | `ModelGraphEvidence` | **2** | Multi-target problem (matching param names NEVER imply matching coordinates/measures!). Require explicit coordinate correspondence & normalized conditional pseudo-priors for private coords. Preserve endpoint draw & chain identity for cross-edge shared-draw covariance; identify reference vertex. |
| **Paper 09: Stein-SOS Certified Moments** | `numenomics-algo` (`sdp-solver` opt-in) + `diag` verifier | `POLYNOMIAL_MOMENT_PROBLEM`: polynomial objective $p(\theta)$, potential/transfer, domain, boundary/compactification assumptions (absolute normalization NOT required) | `Fp64` / **`Certified`** (via `SteinSosVerifier`) or `Uncertified` | `CertifiedBound` | **2** | Candidate SDP solve via optional native `clarabel` (BLAS/LAPACK isolated behind `sdp-solver`). Independent pure-Rust `SteinSosVerifier` reconstructs PSD Gram matrices, accumulates dual polynomial residual in **exact dyadic arithmetic**, rounds endpoints outward, and returns replayable proof inputs. Unbounded targets require explicit compactification or tail arguments. |
| **Paper 13: Single-Pass GenBayes MBAR** | `numenomics-algo` | `SPLIT_PRIOR_LIK`, `POINTWISE_LOG_LIK`, `POINTWISE_SCORES`, optional `POINTWISE_CURVATURE` (HC2) + obs order / cluster IDs | `Fp64` / `Empirical` | `WeightedParticles` / `AuditVerdict` | **2** | Stan `log_lik` GQ provides values only, not $\nabla_\theta \ell_i$ or HC2 individual curvatures/leverages. Prior/likelihood split guarantees tempering scales ONLY likelihood (leaving prior & Jacobian untempered). Carry obs order/cluster IDs for Bartlett-HAC/CR1; return structured refusal in `AuditVerdict` if root or PD-covariance check fails. |
| **Paper 07: Compiler-Pass Reparameterization** | `numenomics-algo` | `WHITEBOX_DAG` taint + numeric `HESSIAN` probes + selected 3rd/4th derivatives (or explicit Hessian-only fallback) | `Fp64` / `ExactReplay` | `ChainDraws` (with reparam provenance) | **3** | Full pass requires graph taint + Hessian probes + selected 3rd/4th derivatives. Record exact passes executed in `ProvenanceRecord`; freeze fitted triangular bijection before sampling; test inverse & log-Jacobian parity. Stamp Hessian-only affine whitening separately (`ReparamPass::AffineHessianWhitening`). |
| **Paper 03: Bayes-AFL Adversarial Fuzzer** | `numenomics-algo` (verification harness) | Generated invertible transform AST + iid truth draws + latent responsibilities + solver telemetry (solver sees `GRAD` + `BATCH_GRAD`) | `Fp64` / `Empirical` | `AuditVerdict` | **3** | Lives in verification/audit harness. Retains solvability gate; commits frozen shrunk regression fixtures for ordinary PR CI and runs live coverage-guided fuzzing nightly. |
| **Paper 12: Aegis-ABI Amortized Exact** | `numenomics-gpu` (`amortized`) | `SIMULATOR` + `CONDITIONABLE_TARGET` (`condition_on(y_sim)`); explicit `TractableLikelihood` vs `SimulatorOnly` mode | `Fp32Approx` (train) + `Fp64` (weight/SBC) / `Empirical` | `WeightedParticles` / `AuditVerdict` | **3** | Explicitly separate tractable-likelihood mode (evaluable prior, likelihood, learned proposal) from simulator-only mode (can refuse escalation; cannot report exact evidence). SBC requires `condition_on(y_sim)` to bind a fresh target to simulated data. |

### 6.2 Phased Delivery Plan

- **Phase 0 — Foundation, Parity Gates & R Binding Benchmark**:
  - Implement `numenomics-core` (`LocalOracle`, `SyncOracle`, `ErasedLocalEvaluator`, `ExecutionAffinity`, `DensitySemantics`, `ExecutionPrecision`, `GuaranteeLevel`, `InferencePlan::validate -> ValidatedPlan`, `Philox-4x32-10` with pinned test vectors, `InferenceResult` & `ResultPayload` value types, `faer`/`pulp` helpers).
  - Implement `numenomics-stan` + `numenomics-stan-worker` with all upstream protections and pass the random-`transformed data` parity gate (scalar vs batch vs restarted worker).
  - Run the **measured Phase 0 CRAN gate** comparing `extendr` vs `savvy` on the standalone R-only engine manifest (tarball size vs 10 MB, offline `-j2` build time, peak RAM, Windows Rtools GNU target).
  - Stand up CI across Linux, macOS, Windows MSVC, Windows Rtools GNU, and `wasm32-unknown-unknown` (`std` + `+simd128`).
- **Phase 1A — Narrow End-to-End Vertical Slice (Pre-ABI-Freeze Proof)** (walked through in full in Section 7):
  - One native Rust target + one caller-thread foreign callback (`numenomics-ffi`), NUTS (`ChainDraws`), one weighted importance estimator (`WeightedParticles`), Paper 14 diagnostics (`TailIndexOutcome`), and compile/type-level design counterexamples for Paper 10 (`SignedUnbiasedEstimate`) and Paper 09 (`CertifiedBound`).
- **Phase 1B — Full CPU/WASM MVP & Language Bridges**:
  - Complete Papers 14, 01 (affine charts first, then curved Taylor-path), 04, 08 (supplied partition / higher-order / costed FD heuristic), and 10, plus `numenomics-ffi` (`Numenomics.jl`), `numenomics-py`, `numenomics-r`, and `numenomics-wasm`.
- **Phase 2 — GPU Compute, Independent Verifiers, Multi-Model & GenBayes**:
  - Stand up `numenomics-gpu` (`cubecl 0.11.4` + `cudarc 0.19.10` + `dlpark 0.9.1`), Papers 11, 02 (CUDA CC $\ge 8.0$ `bf16`), 05 (+ `CrownOsVerifier`), 06, 09 (+ `SteinSosVerifier` + opt-in `sdp-solver`), and 13.
- **Phase 3 — White-Box IR, Adversarial Fuzzing & Amortized Inference**:
  - Implement Papers 07, 03 (integrated into nightly CI), and 12 (behind `numenomics-gpu/amortized`).

---

## 7. Phase 1A Vertical Slice Walkthrough (End-to-End Trace & ABI Counterexamples)

Before freezing the Layer 0 and Layer 4 ABIs, Phase 1A implements and exercises a narrow vertical slice proving **validation → execution → failure → ownership/drop** end to end, stress-tested against two non-draw counterexamples (Paper 10 and Paper 09).

### 7.1 Target Pair Exercised
1. **Native Rust Target (`GaussianTarget`)**: Implements `LocalOracle` and `SyncOracle` (`ExecutionAffinity::ConcurrentWorkers`, `CapabilitySet::LOG_DENSITY | GRAD`, `NormalizationProvenance::Exact`, `CoordinateSpace::UnconstrainedEuclidean`, `includes_jacobian = true`).
2. **Caller-Thread Foreign Callback (`FfiCallbackOracle`)**: Registered across `numenomics-ffi` with `NumenomicsOracleVTable { struct_size, abi_version: 1, affinity: CALLER_THREAD_ONLY, capabilities: LOG_DENSITY | GRAD, semantics: Unknown / UnconstrainedEuclidean / includes_jacobian=true, retain_context, release_context, log_density, log_density_grad }` wrapped in a host trampoline (simulating R's main-thread `R_tryCatchError` or Julia's `@cfunction` `try/catch`).

### 7.2 End-to-End Trace: Validation → Execution → Failure → Ownership/Drop

#### A. Validation Gate (Identical Across Rust, FFI, and WASM)
1. **Valid NUTS on `GaussianTarget` (`CpuParallel`, 4 chains, `Fp64`)**: `InferencePlan::validate` verifies `GRAD`, `UnconstrainedEuclidean + includes_jacobian`, `ConcurrentWorkers` compatibility with `CpuParallel`, and `Fp64` on CPU -> returns `Ok(ValidatedPlan)`.
2. **Invalid Parallel NUTS on `FfiCallbackOracle` (`CpuParallel`, 4 chains)**: `InferencePlan::validate` sees `oracle.affinity == CallerThreadOnly` vs `ExecutionTarget::CpuParallel` -> fails immediately with `Err(PlanValidationError::AffinityViolation { required: ConcurrentWorkers, actual: CallerThreadOnly })` before any thread or buffer is allocated. Switching `ExecutionTarget` to `CpuCallerThread` validates cleanly and runs 4 chains sequentially on the caller thread using deterministic per-chain `Philox-4x32-10` substreams!
3. **Invalid Weighted Importance Estimator requesting absolute `log Z` on `FfiCallbackOracle` (`NormalizationProvenance::Unknown`)**: fails immediately with `Err(PlanValidationError::IncompatibleDensitySemantics { required: Exact, actual: Unknown })`—identically in Rust, C FFI, and WASM.
4. **Malformed VTable (`capabilities` advertises `GRAD`, `log_density_grad == NULL`)**: rejected at `numenomics_oracle_create` with run-owned `NumenomicsError` (`NUMENOMICS_ERR_MALFORMED_VTABLE`).

#### B. Execution & Diagnostics
1. **NUTS (`ResultPayload::ChainDraws`)**:
   - `GaussianTarget` spawns 4 `WorkerEvaluator`s across `rayon` (each with `PHASE_PILOT_ADAPT` then `PHASE_PRODUCTION` `Philox` streams). `FfiCallbackOracle` acquires a single local evaluator on the caller thread and runs the 4 chains sequentially with the exact same `(chain_id, step_idx)` `Philox` addresses.
   - `numenomics-diag` computes `DiagnosticReport::Chain(ChainDiagnostics { split_rank_rhat, ess_bulk, ess_tail, mcse, e_bfmi, n_divergent })`.
   - Returns `InferenceResult { guarantee: GuaranteeLevel::ExactReplay, payload: ResultPayload::ChainDraws(..), diagnostics: DiagnosticReport::Chain(..) }`.
2. **Weighted Importance Estimator (`ResultPayload::WeightedParticles`) + Paper 14 Diagnostics**:
   - Evaluates proposal draws and raw log-weights $\log w_i$ (using `PHASE_PRODUCTION` `Philox` streams).
   - `numenomics-diag` computes `DiagnosticReport::Weighted(WeightedDiagnostics { tail_index, ess_is, .. })` where `tail_index` reports `TailIndexOutcome`:
     - On normal non-tied weights: `Fitted { k_2nd, k_safe_heuristic, fisher_buffer, tail_len, .. }`.
     - On all-tied weights: preserves both **Paper 08's undefined index (`UndefinedTiedWeights`)** and **Paper 14's explicit numerical sentinel (`TiedWeightSentinel`)** via consumer policy rather than silently conflating them.
   - Attempting to compute `ChainDiagnostics` on `WeightedParticles` is a compile-time type error!

#### C. Failure & Cancellation Paths
1. **Outside-Support ($-\infty$)**: Callback returns `EVAL_OUTSIDE_SUPPORT` -> `EvalOutcome::OutsideSupport` -> MH cleanly rejects proposal (or assigns zero weight); run continues without error.
2. **Recoverable Model Domain Error**: Callback catches domain error and returns `EVAL_DOMAIN_ERROR` + message -> `OracleError::DomainError` -> NUTS records divergence/rejection in sample stats and continues (or aborts if threshold exceeded).
3. **Host Exception Inside Callback Trampoline**: Foreign trampoline catches host exception (never unwinding across `extern "C"`!), writes error text into `err_buf`, returns `EVAL_HOST_EXCEPTION` -> Rust aborts cleanly, moves the error into run-owned `NumenomicsError*`, returns negative status to caller on the calling thread, and releases all worker handles.
4. **Mid-Run Cancellation**: Atomic cancellation token triggers `OracleError::Cancelled` cleanly between steps (never leaving foreign contexts leaked or un-synchronized).

#### D. Ownership & Drop Trace
1. At `numenomics_oracle_create`, Rust invokes `retain_context(user_data)` (host roots closure/model).
2. `numenomics_run` returns `NumenomicsResult*` owning `Arc<ChainDrawsArchive>`.
3. Caller exports `NumenomicsBufferView` (increments `Arc` strong count; `owner = Arc::into_raw(...)`, `release = drop_arc`).
4. Caller calls `numenomics_oracle_free` -> invokes `release_context(user_data)` (host unroots closure/model).
5. Caller calls `numenomics_result_free` -> decrements `Arc` count from 2 to 1; exported Python/Julia buffer view remains completely valid and readable!
6. When the Python NumPy capsule or Julia `finalizer` drops the view, `release(owner)` decrements `Arc` from 1 to 0 and frees the Rust buffer **exactly once** (verified in CI with an atomic drop counter and ASan/Miri).

### 7.3 Design Counterexamples Tested Before ABI Freeze

1. **Counterexample A — Paper 10 (`ResultPayload::SignedUnbiasedEstimate`)**:
   - Proves the result ABI does not assume a rectangular `[n_draws, n_chains, n_params]` tensor or chain ESS/$\hat{R}$.
   - `SignedReplicateArchive` holds observable specification ID, lag $L$, window $[k, m]$, per-replicate signed values `Vec<f64>`, meeting times `Vec<Option<u64>>`, `CompletionStatus { AllMet, CensoredWithResumableState { unfinished_pairs } }`, and `DiagnosticReport::CoupledSigned`.
   - Verifies at the type level that hitting a step cap CANNOT silently drop unfinished pairs—it must either serialize resumable pair states or mark `CensoredWithResumableState`.
2. **Counterexample B — Paper 09 (`ResultPayload::CertifiedBound` + `GuaranteeLevel::Certified`)**:
   - Proves `ExecutionPrecision::Fp64` is cleanly decoupled from `GuaranteeLevel::Certified` and works with `NormalizationProvenance::Unnormalized` / `Unknown`.
   - Candidate solver produces `CandidateMomentProof { moment_lower_cand, moment_upper_cand, gram_factors, dual_poly_coeffs, domain_spec, boundary_assumptions }`.
   - Pure-Rust `SteinSosVerifier` (zero `clarabel`, zero BLAS/LAPACK) replays PSD Gram reconstruction + exact-dyadic dual residual and returns `GuaranteeLevel::Certified(CertificatePayload)` on a valid proof, and `GuaranteeLevel::Uncertified { reason: ResidualExceedsMargin }` when a test deliberately perturbs a single Gram entry by $10^{-6}$.

---

## 8. Claim-Matched Verification, Failure Taxonomy & CI Matrix

Verification matches each test directly to its mathematical claim rather than applying one uniform check to heterogeneous algorithms:

1. **Exact-Truth Golden Suite (Every PR)**:
   - Analytic reference targets: Isotropic Gaussian ($d \in \{2, 20, 100\}$), 2D Separated Bimodal Mixture, **Student-$t_6$** (finite 4th moment -> valid covariance MCSE checks), **Heavy-Tailed Student-$t_{2.5}$** (finite variance, **infinite 4th moment** -> tested via **quantiles and CDF KS bounds**, NEVER Gaussian MCSE bounds on sample covariance!), Neal's Funnel ($d = 10$), Rosenbrock Banana, and Eight Schools (via BridgeStan when Stan toolchain is present).
   - Verifies Paper 14 `TailIndexOutcome` diagnostics (both fitted `k_2nd`/heuristic `k_safe`/Fisher buffer and tied-weight Paper 08 undefined vs Paper 14 sentinel behavior).
2. **Claim-Matched Algorithm Verification (Nightly & Release)**:
   - **SBC for Generative Posterior Samplers (NUTS, Papers 01, 02, 04, 08, 11, 12 tractable)**: Requires `SimulatorOracle` + `ConditionableTarget::condition_on(y_sim)` generating fresh target instances per simulated dataset, with rank construction appropriate to the returned payload (recognizing SBC is necessary but not sufficient—paired with exact-truth and invariance checks).
   - **Paper 01 (Curved Charts)**: Exact comparison of all 5 Taylor coefficients ($k=0..4$) against an analytic reference on a curved chart.
   - **Paper 02 (Spatial-JIT)**: Guard-boundary transition tests and reverse tier-membership / auxiliary-anchor proposal-ratio parity fixtures.
   - **Paper 05 (CROWN-OS\*)**: Verified containment tests (true mass / target density strictly inside certified interval), exterior global ceiling soundness, and rejection of corrupted box partitions as `Uncertified`.
   - **Paper 09 (Stein-SOS)**: Independent pure-Rust proof replay verifying both valid certificates (`Certified`) and deliberately perturbed Gram/residual artifacts (`Uncertified`), runnable on CPU and WASM without `clarabel`.
   - **Paper 10 (Coalescence HMC)**: Replicate-mean unbiasedness test against exact analytic expectations, exact meeting & continued post-meeting coalescence test, streaming vs stored-path equality test, and non-censoring cap test.
   - **Paper 11 (Speculative HMC)**: Exact pathwise equivalence against sequential surrogate-proposal HMC under identical step-indexed `Philox-4x32-10` draws, explicitly testing the first draft/exact disagreement without requiring exact target gradients.
3. **Deterministic `Philox-4x32-10` Replay & Concurrency Invariance (Every PR)**:
   - Pinned golden test vectors for `Philox-4x32-10` across CPU, WASM, and (Phase 2) `cubecl` CUDA.
   - Asserts identical uniform streams under varying worker counts (`n_threads = 1` vs `8`) and varying batch boundaries (`batch_size = 1` vs `16` vs `64`), plus isolated phase domains (pilot vs production vs resampling vs Stan model construction vs Stan GQ).
4. **Non-Bypassable Negative Validation Tests (Every PR)**:
   - Demonstrates that a generic Rust target, a foreign FFI callback, and a browser WASM caller all receive the **exact same `PlanValidationError`** for: `Fp64` on `GpuWgpu`, `Bf16` on CUDA CC $< 8.0$, `CallerThreadOnly` on `CpuParallel`, absolute evidence on `NormalizationProvenance::Unknown`, missing capability bits, and null vtable function pointers.
5. **Failure Taxonomy, BridgeStan Parity & FFI/Runtime Safety Audits (Every PR)**:
   - Explicitly tests all four evaluation outcomes: `OutsideSupport` ($-\infty$), recoverable `DomainError`, `NonFiniteOutput` (`NaN`/`+inf`), and fatal `BackendFailure` / `Cancelled`.
   - **BridgeStan Parity Gate**: Exercises `STAN_THREADS=true` parallel runs, keep-loaded drop safety, and a Stan fixture with RNG in `transformed data` verifying exact parity across scalar in-process, batched `numenomics-stan-worker` pool, and restarted-worker evaluations.
   - **FFI & Binding Safety Suite**: Tests host-trampoline error return (never panicking across `extern "C"`), forced host GC during callbacks, re-entry isolation, mid-run cancellation, teardown with outstanding work, run-owned error transfer from worker to caller thread, and exported Python/Julia views outliving `numenomics_result_free` and freeing Rust memory **exactly once** (under ASan / Miri where applicable).
6. **Adversarial Continuous Fuzzing (Phase 3)**:
   - `Bayes-AFL` (Paper 03) runs frozen shrunk fixtures in ordinary PR CI and live coverage-guided fuzzing nightly, preserving its solvability gate.

### Continuous Integration Matrix

| Target / Job | Frequency | Checks |
| :--- | :--- | :--- |
| `x86_64-unknown-linux-gnu` | Every PR | Full workspace `cargo test`, `clippy --all-targets`, crate-DAG upward/lateral dependency check, `numenomics-py` pytest (incl. view-lifetime tests), `numenomics-r` `R CMD check` (offline `-j2`), `numenomics-ffi` C + Julia smoke test (GC-during-callback & view-lifetime), BridgeStan `STAN_THREADS` on/off + random-`transformed data` worker parity |
| `aarch64-apple-darwin` | Every PR | Native NEON SIMD tests, `maturin` wheel & R package offline build |
| `x86_64-pc-windows-msvc` | Every PR | Native MSVC build, Python wheel, Windows named-pipe `numenomics-stan-worker` tests |
| `x86_64-pc-windows-gnu` (Rtools) | Every PR | **CRAN-required Windows Rtools GNU target** build & `R CMD check` for `numenomics-r` |
| `wasm32-unknown-unknown` (`std`) | Every PR | `cargo check --target wasm32-unknown-unknown` on `core`, `diag`, `algo` (default), `wasm` (`+simd128`) + headless `wasm-bindgen-test` (including validation parity & pure-Rust verifier tests) |
| `CUDA (NVIDIA CC >= 8.0 runner)` | Nightly & GPU PRs | `numenomics-gpu` `cubecl-cuda` `Fp64` & `MixedDraftFp64Verify { Bf16 }`, CC $< 8.0$ rejection unit tests, DLPack stream/event/cancellation interop, claim-matched verification |

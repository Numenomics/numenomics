# Architecture

This document specifies the technical architecture of `numenomics`: a Rust-core probabilistic inference engine for CPU, GPU, and WebAssembly with first-class Bridges to Stan, Python, R, and Julia.

All domain terms follow [GLOSSARY.md](GLOSSARY.md). Architectural prose follows deep-module design vocabulary (**module**, **interface**, **implementation**, **depth**, **seam**, **adapter**, **leverage**, **locality**).

---

## 1. Design Philosophy & Deep-Module Discipline

Probabilistic inference systems routinely decay into shallow wrapper soup: thin layers passing model state across language runtimes, leaking autodiff tape quirks into samplers, and scattering precision or RNG assumptions across callers. `numenomics` prevents that decay through four structural rules:

1. **Deep modules behind narrow seams.** Each inference method (NUTS, Jet-Sheaf Atlas, Lévy Curl-Transport, Polished INLA, Coalescence HMC, CROWN-OS\*, FEP Model Graph, Stein-SOS, GenBayes MBAR) is a deep module whose external interface is small (`InferencePlan` + typed `Oracle` -> `InferenceArchive`), hiding integrators, preconditioners, scratch buffers, and diagnostic synthesis inside its implementation.
2. **Real seams only.** We introduce a seam only where at least two distinct adapters exist (e.g., BridgeStan vs C-ABI/Julia vs DLPack/Python vs synthetic exact Rust targets across the `Oracle` seam; CPU vs CUDA vs WGPU across the compute seam). Single-adapter pass-through abstractions are rejected.
3. **The interface is the test surface.** Correctness, calibration (SBC), determinism, and precision-guard tests exercise the same `Oracle` -> `Engine` -> `InferenceArchive` seam that callers use, surviving internal refactors without rewiring.
4. **No silent degradation.** Missing `Capability Tiers`, mismatched `Density Semantics`, unsafe Stan threading configurations, or hardware lacking required `Precision Policy` support fail fast at plan validation with structured, actionable errors.

---

## 2. Workspace Crate Graph & Acyclic Layering

The workspace is strictly layered into five acyclic tiers (`Layer 0` through `Layer 4`). Dependencies point strictly downward; no lateral cycles and no upward imports are permitted.

```mermaid
flowchart TD
    subgraph L4["Layer 4: Leaf Bindings (Zero Downstream Dependents)"]
        PY["numenomics-py (pyo3 0.30 / maturin / numpy / dlpark / pyo3-arrow)"]
        R["numenomics-r (extendr / rextendr / CRAN vendoring)"]
        FFI["numenomics-ffi (Panic-safe C ABI / Arrow C Data Interface -> Julia JLL & C/C++)"]
        WASM["numenomics-wasm (wasm-bindgen + simd128)"]
    end

    subgraph L3["Layer 3: Native Orchestration & Ecosystem Bridges"]
        ENG["numenomics-engine (Plan validator, Precision guard, rayon pool, Provenance)"]
        STAN["numenomics-stan (BridgeStan 2.9 C ABI via libloading + STAN_THREADS guard)"]
    end

    subgraph L2["Layer 2: Inference Algorithms & GPU Kernels"]
        ALGO["numenomics-algo (NUTS + Papers 01, 03-10, 13; optional rayon & clarabel)"]
        GPU["numenomics-gpu (cubecl 0.11 CUDA/WGPU + cudarc 0.19; Papers 02, 04, 05, 10-12)"]
    end

    subgraph L1["Layer 1: Diagnostics & Certification"]
        DIAG["numenomics-diag (Paper 14 HZ-PSIS, rank-Rhat, uncapped ESS, Certificates)"]
    end

    subgraph L0["Layer 0: Pure WASM-Clean Core"]
        CORE["numenomics-core (Oracle traits, CapabilitySet, PrecisionPolicy, Substream RNG, faer/pulp, Jet, Special Fns)"]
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
    STAN --> CORE

    ALGO --> DIAG
    ALGO --> CORE
    GPU --> CORE
    DIAG --> CORE
```

### Layering Invariants (Enforced in CI)

| Layer | Crates | Allowed System Dependencies | `wasm32-unknown-unknown`? |
| :--- | :--- | :--- | :--- |
| **Layer 0** | `numenomics-core` | Pure Rust + `alloc` (`faer`, `pulp`, `rand_chacha`, `serde`, `thiserror`). **Zero** OS threads, filesystem, sockets, `libloading`, GPU, or `std::time`. | **Mandatory** |
| **Layer 1** | `numenomics-diag` | Depends only on `numenomics-core`. Pure deterministic `f64` post-processing & certification. | **Mandatory** |
| **Layer 2a** | `numenomics-algo` | Depends on `numenomics-core`, `numenomics-diag`. Default features are single-threaded and WASM-clean; `parallel` (`rayon`), `conic` (`clarabel`), and `dual` (`num-dual`) are opt-in Cargo features. | **Mandatory (default features)** |
| **Layer 2b** | `numenomics-gpu` | Depends on `numenomics-core`, `cubecl`, optional `cudarc`, optional `burn` (Phase 3). Never imported by `core`, `diag`, `algo`, or `wasm`. | Never |
| **Layer 3** | `numenomics-stan`, `numenomics-engine` | Native OS features (`libloading`, `rayon`, process-pool IPC, clock/provenance). `numenomics-engine` is the single façade composing `algo`, optional `gpu`, and optional `stan`. | Never |
| **Layer 4** | `numenomics-ffi`, `numenomics-py`, `numenomics-r`, `numenomics-wasm` | Thin leaf adapters containing **zero inference math**. Each translates foreign types across its seam into `numenomics-engine` (or `algo`/`diag`/`core` for `wasm`). | `numenomics-wasm` only |

---

## 3. Capability-Stratified Oracle Hierarchy

The 14 papers require radically different mathematical queries: pure `logp`/`grad` for NUTS and Lévy bridges, 4th-order directional Taylor jets for Paper 01, mixed `bf16`/`fp64` forces + HVP for Paper 02, pointwise per-observation scores for Paper 13, backward-CROWN interval enclosures for Paper 05, multi-model vertex registries for Paper 06, and forward simulators for Paper 12 and SBC.

A monolithic trait with default `unimplemented!()` stubs would create a shallow, fragile interface where mismatches surface mid-run. Instead, `numenomics-core` defines a **capability-stratified trait hierarchy** paired with a **Prototype / Evaluator split**.

### 3.1 The Prototype / Evaluator Split

```rust
/// Shared, immutable mathematical target handle (`Send + Sync`).
/// Spawns independent per-worker evaluators so hot loops never contend on locks
/// and never heap-allocate scratch buffers.
pub trait Oracle: Send + Sync {
    type Evaluator: OracleEvaluator + Send;

    fn dim(&self) -> usize;
    fn capabilities(&self) -> CapabilitySet;
    fn density_semantics(&self) -> DensitySemantics;
    fn precision(&self) -> OraclePrecision;
    fn param_schema(&self) -> Option<&ParamSchema> { None }

    /// Acquire a per-worker mutable evaluator owning thread-local scratch,
    /// per-thread RNG handles (e.g. BridgeStan `bs_rng*`), or an isolated IPC channel.
    fn spawn_evaluator(&self) -> Result<Self::Evaluator, OracleError>;
}

/// Per-worker mutable base evaluator (Tier 0).
pub trait OracleEvaluator {
    fn dim(&self) -> usize;
    fn log_density(&mut self, theta: &[f64]) -> Result<f64, OracleError>;

    /// Optional unconstrained -> constrained transform for archive materialization.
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

**Why this seam pays off across every adapter:**
- **Zero-allocation hot loops:** Each worker's `Evaluator` owns preallocated scratch buffers (`grad`, `hvp`, Taylor tapes, Stan autodiff arenas), eliminating per-step allocations.
- **Lock-free `STAN_THREADS=true` BridgeStan:** Workers share the immutable `bs_model*` while each `Evaluator` owns its own thread-local `bs_rng*` for deterministic `generated quantities`.
- **Safe non-`STAN_THREADS` BridgeStan:** Worker `0` may evaluate in-process or every worker `0..N-1` owns a dedicated IPC channel to an isolated worker process—zero mutex contention and zero concurrent autodiff UB.
- **Zero-overhead WASM & stateless Rust:** On single-threaded WASM, only one `Evaluator` is spawned; for stateless pure-Rust functions, a blanket `StatelessOracle<F>` adapter eliminates boilerplate.

### 3.2 Stratified Capability Tiers

Every specialized capability is an opt-in subtrait of `OracleEvaluator` (or `Oracle` for structural/batch targets):

| Tier | Trait | Core Method(s) | Primary Consumers | Typical Providers |
| :--- | :--- | :--- | :--- | :--- |
| **0** | `OracleEvaluator` | `log_density(theta) -> f64` | MH, IS, baseline SMC | All Oracles |
| **1** | `GradEvaluator` | `log_density_grad(theta, grad_out) -> f64` | NUTS/HMC, Papers 03, 04, 06, 08, 10, 11 | BridgeStan, JAX/PyTorch/Numba/C ABI, `LogDensityProblems.jl`, Rust |
| **2a** | `HvpEvaluator` / `HessianEvaluator` | `log_density_hvp(theta, v, out) -> f64`; `log_density_hessian(theta, out)` | Papers 01, 02, 07, 08 | BridgeStan (`bs_log_density_hessian*`), JAX/PyTorch, Rust `num-dual` |
| **2b** | `BatchOracle` | `log_density_grad_batch(slab_in, lps_out, grads_out)` (CPU slice or GPU `DeviceSlab`) | Papers 03, 04, 10, 11, multi-chain SIMD/GPU | `cubecl` kernels, BridgeStan threaded/process pool, DLPack JAX/PyTorch |
| **2c** | `MixedPrecisionEvaluator` | `log_density_grad_lowp(theta, LowPrecision, grad_out) -> f64` | Papers 02 (`bf16` force), 11 (`fp32` draft) | `cubecl` CUDA/WGPU kernels, JAX/PyTorch mixed-precision callbacks |
| **3a** | `TaylorJetEvaluator` | `log_density_jet<const K: usize>(theta, dir, coeffs: &mut [f64; K])` | **Paper 01** (Jet-Sheaf Atlas, $K=5$) | Pure Rust `Jet<f64, 5>` / `num-dual`, JAX `jax.experimental.jet` bridge |
| **3b** | `PointwiseLogLikEvaluator` | `n_obs() -> usize`; `pointwise_log_lik_scores(theta, ll, scores)` | **Paper 13** (GenBayes MBAR), PSIS-LOO | Pointwise C/Python/Julia callbacks, Stan `generated quantities` / split-likelihood bridge |
| **4a** | `WhiteBoxGraphOracle` / `IntervalBoundOracle` | `dag_ir() -> &DagIr`; `crown_linear_bounds(lo, hi) -> AffineEnclosure` | **Paper 05** (CROWN-OS\*), **Paper 07** (Compiler Reparam), **Paper 09** (Stein-SOS) | Rust operator-overloaded `DagIr` builder, JAX `jaxpr` exporter, `stanc3` IR exporter |
| **4b** | `ModelGraphOracle` | `vertices() -> &[ModelVertex]`; `edges() -> &[PerturbationEdge]` | **Paper 06** (FEP Model Graph) | Multi-Oracle registry composed from any Tier 1 Oracles |
| **4c** | `SimulatorOracle` | `sample_prior(substream, theta_out)`; `simulate_data(theta, substream, y_out)` | **Paper 12** (Aegis-ABI), SBC verification harness | Pure Rust test targets, Python/R/Julia generative callbacks |

### 3.3 Explicit `DensitySemantics`

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct DensitySemantics {
    /// True if all normalizing constants (e.g. Stan `propto = false`) are retained.
    /// Required for evidence / Bayes factors (Papers 01, 04, 05, 06, 08, 09, 13).
    pub include_constants: bool,
    /// True if the unconstrained change-of-variables log|det J| is included.
    /// Mandatory for all sampling and integration in unconstrained Parameter Space.
    pub include_jacobian: bool,
}
```

### 3.4 Static Generics vs Dynamic FFI Negotiation

- **Pure Rust callers** invoke algorithm modules directly through static trait bounds (`fn sample_levy<O: Oracle>(oracle: &O, ...) where O::Evaluator: GradEvaluator`) with full monomorphization and inlining.
- **Foreign Bridges (Stan, C ABI, Python, R, Julia)** wrap models into `DynamicOracle`, which pairs a `CapabilitySet` bitflags header with optional typed sub-vtables (`Option<GradVTable>`, `Option<HvpVTable>`, `Option<BatchVTable>`, `Option<JetVTable>`, `Option<PointwiseVTable>`, etc.).
- **Pre-Flight Contract Validation (`numenomics-engine::validate_plan`)** runs before any allocation or sampling step:
  1. Verifies `oracle.capabilities().contains(algorithm.required_capabilities())`.
  2. Verifies `oracle.density_semantics()` satisfies `algorithm.required_semantics()` (e.g., rejects `include_constants == false` for marginal likelihood algorithms unless the plan explicitly requests relative-only mode).
  3. Verifies `(plan.precision_policy, plan.execution_target, oracle.precision())` against the Precision Contract Matrix (Section 4.3).
  4. Returns a structured `PlanValidationError` naming the exact missing capability or precision violation and its concrete remediation (e.g., *"Recompile Stan model or load with `include_constants = true` (`propto = false`)"*).

---

## 4. Compute, Memory Layout & Precision Architecture

### 4.1 CPU Numerics (`faer` + `pulp` + `rayon`)

- **Dense & Sparse Linear Algebra (`faer 0.24.4`)**: Pure-Rust, BLAS-free, SIMD-accelerated Cholesky, LDLT, QR, symmetric eigendecomposition, and sparse factorizations powering mass-matrix whitening (NUTS, Paper 10), block-Hessian Schur complements and $\log\det H_{xx}$ (Paper 08), weighted Graph Laplacian GLS solves (Paper 06), and HC2/HAC/Cluster Path-Sandwich covariance matrices (Paper 13). `nalgebra 0.35` is restricted strictly to fixed small-dimension interop with `num-dual`.
- **Portable SIMD (`pulp 0.22.3`)**: Stable-Rust runtime CPU feature dispatch (AVX-512, AVX2, ARM NEON, and WASM `simd128`) for leapfrog kicks, univariate truncated Taylor polynomial multiplication (`Jet<f64, 5>` in $O(K^2)$ scalar ops with zero heap allocation for Paper 01), Chambers–Mallows–Stuck $(\alpha/2)$-stable transforms (Paper 04), and vectorized Chebyshev / GPD tail fits (Paper 14).
- **Special Functions (`numenomics-core::special`)**: Dedicated, IEEE-754 `f64`-accurate pure-Rust implementations of `erfcx`, `log_ndtr`, `ndtri` (Paper 05 tail slabs), analytic continuation of Hurwitz zeta $\zeta(s, a)$ with Euler–Maclaurin remainder control, and Brent's root finder `brentq` (Paper 14).
- **Deterministic Parallel Reductions**: All `rayon` reductions (batch log-sum-exp, split-$\hat{R}$, ESS, MBAR fixed-point updates) use fixed-tree chunking keyed by index rather than nondeterministic work-stealing reduction order, guaranteeing bit-identical CPU results across `n_threads = 1` and `n_threads = N`.

### 4.2 GPU Compute (`cubecl 0.11.4` + `cudarc 0.19.10`)

- **Single-Source Kernels (`cubecl 0.11.4`)**: Custom batched numerical kernels—speculative lookahead rollouts and exact trajectory verification (Paper 11), mixed-precision Krylov–Magnus trajectories (Paper 02), batched Lévy curl-transport scans (Paper 04), coupled chain ensembles (Paper 10), and batched CROWN box evaluations (Paper 05)—are authored once with `#[cube]` and compiled to:
  - **`cubecl-cuda` (PTX/CUDA)**: Primary high-precision GPU target with native IEEE-754 `f64` and `bf16` Tensor Core support.
  - **`cubecl-wgpu` (Vulkan/Metal/DX12/WebGPU)**: Cross-vendor target strictly restricted to `fp32` drafting, approximate visualizations, and neural amortized workloads (Paper 12).
  - **`cubecl-cpu` (LLVM+SIMD)**: Verification and debugging target executing the exact same kernel IR on CPU.
- **Zero-Copy Device Exchange (`cudarc` + `dlpark`)**: `DeviceSlab` exposes raw CUDA device pointers wrapped in `DLManagedTensorVersioned` (`dlpark`), allowing JAX and PyTorch GPU models to evaluate batched `[B, D]` parameter slabs directly in GPU memory without PCIe host round-trips.
- **Neural Isolation (Phase 3)**: `burn 0.22` (sharing the same `cubecl` runtime) is gated behind an optional `amortized` Cargo feature in `numenomics-gpu` exclusively for Paper 12 (Aegis-ABI) so core MCMC/evidence users never pay deep-learning compile-time or binary-size costs.

### 4.3 Non-Bypassable `PrecisionPolicy` Contract

Because `wgpu` / WGSL / WebGPU lacks portable native `fp64` support, naive GPU dispatch would silently truncate exact MCMC acceptance tests, CROWN enclosures, or Cholesky solves to `fp32`—destroying detailed balance and mathematical soundness. `numenomics` makes precision a first-class, non-bypassable contract:

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum LowPrecision {
    Bf16,
    Fp32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum PrecisionPolicy {
    /// All state, gradients, accept/reject ratios, decompositions, and enclosures in IEEE-754 f64.
    Fp64Exact,
    /// Draft forces or speculative lookahead in `draft` precision; state accumulation, guards,
    /// and Metropolis-Hastings / prefix verification strictly in IEEE-754 f64.
    MixedDraftFp64Verify { draft: LowPrecision },
    /// Explicitly approximate f32 compute (amortized neural inference or exploratory demos only).
    /// Always stamped onto DiagnosticCertificate.
    Fp32Approx,
}
```

#### Precision × Execution Target Enforcement Matrix

| `ExecutionTarget` | `Fp64Exact` | `MixedDraftFp64Verify` | `Fp32Approx` |
| :--- | :--- | :--- | :--- |
| `CpuSingle` | **Allowed** | **Allowed** (emulated `bf16`/`f32` draft) | **Allowed** (stamped) |
| `CpuParallel` (`rayon`) | **Allowed** | **Allowed** | **Allowed** (stamped) |
| `WasmSimd` (`wasm32`) | **Allowed** | **Allowed** | **Allowed** (stamped) |
| `GpuCuda` (CC $\ge 6.0$) | **Allowed** (native `f64`) | **Allowed** (native `bf16`/`f32` + `f64`) | **Allowed** (stamped) |
| `GpuWgpu` (Vulkan/Metal/WGSL) | **HARD REJECTED** (`PrecisionPolicyViolation`) | **Split-device only** (WGPU draft + CPU `f64` verify) | **Allowed** (stamped) |

Any algorithm whose mathematical soundness requires `Fp64Exact` (CROWN-OS\*, Stein-SOS, `HZ-PSIS`, baseline NUTS, Coalescence HMC, Lévy bridges, Polished INLA, FEP Graph, GenBayes MBAR) statically declares `min_precision() == PrecisionPolicy::Fp64Exact`.

### 4.4 Deterministic Counter-Based `Substream` RNG

Stateful thread-local PRNGs break bit-reproducibility across thread counts and cannot be shared cleanly across GPU warps or coupled chains. `numenomics-core` implements a counter-based splittable RNG built on **ChaCha12** (CPU/WASM, via `rand_chacha` / counter block) and **Philox-4x32-10** (available identically on CPU, WASM, and `#[cube]` GPU kernels so CPU and GPU produce bit-identical uniform draws from the same seed):

- Every draw address is uniquely identified by `(root_seed: u64, domain_tag: u64, stream_id: u64, step_id: u64, counter: u64)`.
- **Coupled RNG sharing (Paper 10):** A coupled chain pair $(X_t, Y_t)$ in replicate $r$ derives both chains' reflection-maximal MALA uniforms and shared synchronous HMC momenta from the exact same `(root_seed, DOMAIN_COUPLED_PAIR, r, t, _)`, eliminating ad-hoc RNG cloning bugs.
- **Stan `generated quantities` replay:** Each BridgeStan worker seeds its thread-local `bs_rng*` deterministically from `(root_seed, DOMAIN_STAN_GQ, chain_id, draw_index, 0)`.

### 4.5 Canonical `InferenceArchive` Layout

```rust
pub struct InferenceArchive {
    /// Column-major contiguous buffer: shape [n_draws, n_chains, n_params_unc].
    /// Stride layout matches R `posterior::draws_array` with zero transpose.
    pub draws_unconstrained: ContiguousTensor3<f64>,
    /// Optional constrained + transformed parameters + generated quantities:
    /// shape [n_draws, n_chains, n_params_constrained].
    pub draws_constrained: Option<ContiguousTensor3<f64>>,
    pub param_names_unconstrained: Vec<String>,
    pub param_names_constrained: Vec<String>,
    /// Optional importance log-weights [n_draws, n_chains] and log marginal likelihood estimate.
    pub log_weights: Option<Vec<f64>>,
    pub log_evidence: Option<EvidenceEstimate>,
    /// Per-draw sampler telemetry (energy, step_size, tree_depth, divergent, n_leapfrog, etc.).
    pub sample_stats: SampleStatsTable,
    /// Paper 14 HZ-PSIS, split rank-Rhat, uncapped bulk/tail ESS, certification envelopes.
    pub certificate: DiagnosticCertificate,
    /// Immutable reproducibility record (plan, precision achieved, seed, target info hash).
    pub provenance: ProvenanceRecord,
}
```

Choosing **column-major `[n_draws, n_chains, n_params]`** is deliberate:
- In **R**, `posterior::draws_array` uses `[iteration, chain, variable]` in Fortran/column-major order—enabling zero-copy / single-memcpy construction with zero permutation.
- In **Python (`numpy` / `arviz`)**, `ndarray` accepts explicit byte strides (`F`-contiguous view), creating an ArviZ `InferenceData` view in $O(1)$ without reordering memory.
- In **Julia**, `Array{Float64, 3}` is natively column-major—zero-copy `unsafe_wrap` over the buffer.

---

## 5. Ecosystem Bridges (No-PPL Strategy)

`numenomics` achieves adoption without building a PPL by providing five narrow, deep Bridges at Layers 3 and 4.

### 5.1 Stan / BridgeStan Bridge (`numenomics-stan`)

Extracted and hardened from `apin/crates/apin-broker/src/target.rs`, `numenomics-stan` loads any BridgeStan 2.9.0+ shared library (`.so`/`.dylib`/`.dll`) directly via `libloading 0.8`:

- **Bound C symbols:** `bs_model_construct`, `bs_model_destruct`, `bs_free_error_msg`, `bs_model_info`, `bs_param_unc_num`, `bs_param_num`, `bs_param_names`, `bs_param_unc_names`, `bs_param_constrain`, `bs_param_unconstrain`, `bs_param_unconstrain_json`, `bs_rng_construct`, `bs_rng_destruct`, `bs_log_density`, `bs_log_density_gradient`, `bs_log_density_hessian`, `bs_log_density_hessian_vector_product`.
- **Automatic `STAN_THREADS=true` Safety Guard (`bridgestan#336`):**
  Stan's reverse-mode autodiff tape is process-global unless compiled with `STAN_THREADS=true`. At load time, `BridgeStanOracle` parses `bs_model_info()`:
  1. **`STAN_THREADS=true` present:** Spawns lock-free per-thread `Evaluator` instances sharing `bs_model*` across `rayon` workers, each with its own `bs_rng*`.
  2. **`STAN_THREADS=true` absent + `ParallelMode::AutoSafe` (default):** Never runs concurrent autodiff in one process. Uses mutex-serialized in-process evaluation for single-chain or lightweight calls, or spawns an isolated $N$-process worker pool (POSIX `AF_UNIX` socketpairs; Windows named pipes) when multi-worker parallelism is requested.
  3. **`STAN_THREADS=true` absent + `ParallelMode::RequireThreads`:** Fails fast at load time with instructions to recompile with `STAN_THREADS=true`.
- **Memory & Drop-Order Safety:** `bs_model_destruct` is always executed inside `Drop::drop` while the owning `libloading::Library` handle is still alive; every non-null `err_msg` returned by BridgeStan is freed via `bs_free_error_msg` on all error paths.
- **Density Semantics Mapping:** `DensitySemantics { include_constants, include_jacobian }` maps directly to BridgeStan's `(propto = !include_constants, jacobian = include_jacobian)` arguments—preventing accidental `propto = true` runs during marginal likelihood estimation.
- **Stan Capabilities Advertised:** `LOG_DENSITY | GRAD | HVP | HESSIAN | BATCH | CONSTRAIN` (plus `POINTWISE_LOG_LIK` when paired with a user-declared `log_lik` generated quantity or split-likelihood bridge).

### 5.2 Panic-Safe C ABI (`numenomics-ffi`) & Julia Bridge (`Numenomics.jl`)

`numenomics-ffi` compiles to a `cdylib` / `staticlib` with a `cbindgen`-generated `numenomics.h` header. It serves both C/C++ embedders and **Julia**:

- **Zero-UB Panic Firewall:** Every `extern "C"` entry point wraps execution in `std::panic::catch_unwind`, converting panics into negative `NumenomicsStatus` error codes and storing thread-local diagnostic messages retrievable via `numenomics_last_error()`.
- **Opaque Handles & Versioned VTable:**
  - Opaque handles: `NumenomicsOracle*`, `NumenomicsPlan*`, `NumenomicsArchive*`.
  - Versioned `NumenomicsOracleVTable` (`abi_version: u32 = 1`, `capabilities: u64`, `semantics: u32`, `dim: usize`, `user_data: *mut c_void`, `spawn_worker`, `destroy_worker`, `log_density`, optional `log_density_grad`, `log_density_hvp`, `log_density_batch`, `log_density_jet`, `pointwise_log_lik_scores`).
- **Zero-Copy Archive Export:** Exposes both raw contiguous column-major buffer views (`const double*`, shape `[3]`) and **Arrow C Data Interface** (`FFI_ArrowArray` / `FFI_ArrowSchema`) for tabular sample stats and certificates.
- **Julia Integration (`Numenomics.jl`):**
  - Distributed via `BinaryBuilder.jl` / Yggdrasil (`numenomics_jll`) so Julia users install with zero Rust toolchain required.
  - Adapts any `LogDensityProblems.jl` model by mapping `LogDensityProblems.capabilities(m)` (`LogDensityOrder{0}`, `LogDensityOrder{1}`, `LogDensityOrder{2}`) directly onto `CapabilitySet` and registering `@cfunction` callbacks taking raw `Ptr{Cdouble}` views—zero GC allocation in hot loops.
  - Wraps returned `InferenceArchive` buffers into column-major Julia `Array{Float64, 3}` / `Chains` / `InferenceData`.

### 5.3 Python Bridge (`numenomics-py`)

Built with **`pyo3 0.30.1` + `maturin 1.14.0` + `numpy 0.30.0` + `dlpark` + `pyo3-arrow`**, distributing prebuilt manylinux, macOS arm64/x86_64, and Windows wheels:

- **GIL-Free Execution Tiers:**
  1. **Zero-GIL Native Oracles (Recommended):** Direct BridgeStan `.so` loading (e.g., from `cmdstanpy` / `bridgestan`), or raw C function pointers passed from Numba `@cfunc`, `ctypes`, Cython, or JAX XLA FFI. `numenomics-py` releases the GIL via `py.detach(...)` for the entire inference run.
  2. **Amortized-GIL Batched DLPack Oracles:** Accepts JAX (`jax.dlpack`) or PyTorch (`torch.from_dlpack`) batched callables via `dlpark` `PyCapsule` (`DLManagedTensorVersioned`). Rust invokes Python once per batch of $B$ states (CPU or zero-copy CUDA device pointers), amortizing GIL acquisition by $B\times$.
  3. **Prototyping Python Callbacks:** Plain Python callables are supported for quick experimentation, automatically guarded by GIL acquisition and explicitly flagged `gil_bound = true` in `ProvenanceRecord`.
- **Ecosystem Output:** Exports zero-copy NumPy strided arrays, Arrow tables (`pyo3-arrow`), and native `arviz.InferenceData` (`posterior`, `posterior_predictive`, `sample_stats`, `log_likelihood`, and `numenomics_certificate`).

### 5.4 R Bridge (`numenomics-r`)

Built decisively with **`extendr` / `rextendr`** (see [ADR-0004](docs/adr/0004-r-python-julia-binding-strategy.md)):

- **CRAN-Compliant Offline Packaging:** Uses `rextendr::vendor_crates()` to bundle all workspace crates into `src/vendor.tar.xz` with `.cargo/config.toml`, satisfying CRAN's strict offline build policy and Windows path-length limits.
- **Thin-Binding Discipline:** `numenomics-r` exposes a minimal surface (`numenomics_sample_stan`, `numenomics_sample_r_oracle`, `numenomics_diagnose_psis`, `numenomics_plan_*`) with all inference logic inside `numenomics-engine`. Rust panics are caught cleanly by `extendr` and translated into R errors (`Rf_error`).
- **First-Class Stan / `posterior` Ergonomics:**
  - Accepts a compiled BridgeStan `.so`/`.dll` path + data JSON directly (or wraps a `cmdstanr::CmdStanModel` helper that invokes BridgeStan compilation with `STAN_THREADS=true`).
  - Returns column-major `REALSXP` arrays wrapped directly into `posterior::draws_array`, plus S3 methods for `posterior::as_draws_array()`, `as_draws_df()`, `as_draws_rvars()`, and `summary()` surfacing the `DiagnosticCertificate` (`HZ-PSIS` $\hat{k}_{\text{safe}}$, uncapped ESS, rank-$\hat{R}$).

### 5.5 WebAssembly Bridge (`numenomics-wasm`)

Built with **`wasm-bindgen 0.2`** targeting `wasm32-unknown-unknown` with `-C target-feature=+simd128`:

- Links strictly against **Layer 0–2 (`numenomics-core`, `numenomics-diag`, `numenomics-algo` with default no-threads features)**—zero `rayon`, zero `libloading`, zero GPU crate bloat.
- Runs single-threaded by default so interactive browser visualizations work on any static host (GitHub Pages, Cloudflare Pages, documentation sites) without requiring `Cross-Origin-Opener-Policy` / `Cross-Origin-Embedder-Policy` headers.
- Exposes step-chunked iterators (`step_batch(n_steps) -> JsValue`) so browser UIs animate live NUTS trajectories, Lévy curl-transport particle clouds, and `HZ-PSIS` tail diagnostics at 60 FPS without freezing the main thread (or inside a standard Web Worker).
- Optional multi-threaded `wasm-bindgen-rayon` remains isolated behind an opt-in nightly build profile for specialized deployments with COOP/COEP headers.

---

## 6. Mapping All 14 Papers into Phased Implementation Slices

Every paper in the Numenomics portfolio maps cleanly to a crate, Capability Tier set, Precision Policy, Execution Target, and delivery phase.

### 6.1 Master 14-Paper Architectural Matrix

| Paper / Method | Crate | Required Capability Tiers | Minimum `PrecisionPolicy` | Target `ExecutionTarget` | Phase | Key Internal Seam / Primitives |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline NUTS / HMC** | `numenomics-algo` | `Grad` (+ optional `Batch`) | `Fp64Exact` | CPU, WASM | **Phase 1** | Zero-alloc leapfrog, dual averaging, diagonal/dense `faer` mass matrix |
| **Paper 14: `HZ-PSIS` & Uncapped $\hat{R}$/ESS** | `numenomics-diag` | Draws / log-weights | `Fp64Exact` | CPU, WASM | **Phase 1** | Hurwitz $\zeta(s, a)$ analytic continuation, Chebyshev eval, `brentq`, $\hat{k}_{\text{2nd}}$, $\hat{k}_{\text{safe}}$ |
| **Paper 01: Jet-Sheaf Atlas** | `numenomics-algo` | `Grad`, `Hessian`/`Hvp`, **`TaylorJet`** | `Fp64Exact` | CPU, WASM | **Phase 1** | `Jet<f64, 5>` algebra, SAS-$t$ radial collapse, Čech-nerve PoU, Sobol QMC |
| **Paper 04: Lévy Curl-Transport** | `numenomics-algo` (+ `gpu` Ph. 2) | `Grad`, `Batch` | `Fp64Exact` | CPU, WASM (Ph. 1); CUDA (Ph. 2) | **Phase 1** | Chambers–Mallows–Stuck RNG, low-rank curl gauge, partial WFR cloning, Girsanov–Jarzynski $\log Z$ |
| **Paper 08: Polished Black-Box INLA** | `numenomics-algo` | `Grad`, `Hessian`/`Hvp` | `Fp64Exact` | CPU | **Phase 1** | Curvature-coupled $(\theta, x)$ partition, `faer` Schur complement / $\log\det$, Sobol Student-$t$ MIS, `HZ-PSIS` polish |
| **Paper 10: Coalescence Unbiased HMC** | `numenomics-algo` (+ `gpu` Ph. 2) | `Grad`, `Batch` | `Fp64Exact` | CPU (Ph. 1); CUDA (Ph. 2) | **Phase 1** | Frozen `faer` Cholesky whitening, two-scale reflection-maximal MALA, shared `Substream` HMC, Glynn–Rhee estimator |
| **Paper 11: Speculative Parallel-in-Time HMC** | `numenomics-gpu` | `Grad`, `Batch`, **`MixedPrecision`** (or `DraftOracle`) | `MixedDraftFp64Verify` | CUDA (`cubecl-cuda`), CPU | **Phase 2** | Speculative draft lookahead + parallel exact `f64` prefix verification preserving detailed balance |
| **Paper 02: Spatial-JIT Krylov–Magnus HMC** | `numenomics-gpu` + `algo` | `Grad`, `Hvp`, **`MixedPrecision`** | `MixedDraftFp64Verify { Bf16 }` | CUDA (`cubecl-cuda`), CPU | **Phase 2** | `bf16` force guard + Lanczos HVP tridiagonalization + small dense `expm` exponential HMC |
| **Paper 05: CROWN-OS\* Exact Sampling** | `numenomics-algo` + `gpu` | **`WhiteBoxGraph` / `IntervalBound`** | `Fp64Exact` | CPU, CUDA (`cubecl-cuda`) | **Phase 2** | Backward sign-switched CROWN bounds, McCormick relaxations, `erfcx`/`log_ndtr`/`ndtri` tail slabs |
| **Paper 06: FEP Model Graph** | `numenomics-algo` | **`ModelGraph`** (Tier 1 vertices, `include_constants = true`) | `Fp64Exact` | CPU, CUDA | **Phase 2** | 2-edge-connected graph, 3-tier edge estimators (IS/`HZ-PSIS`, BAR, Tempered SMC), `faer` Graph Laplacian GLS + Sherman–Morrison LOO blame |
| **Paper 09: Stein-SOS Certified Moments** | `numenomics-algo` (`conic`) | **`WhiteBoxGraph`** (poly / Taylor enclosure) | `Fp64Exact` | CPU | **Phase 2** | Boundary-vanishing Stein moment equations, Lasserre PSD/SOS SDP via Rust-native `clarabel` |
| **Paper 13: Single-Pass GenBayes MBAR** | `numenomics-algo` | `Grad`, **`PointwiseLogLik`** | `Fp64Exact` | CPU | **Phase 2** | Single-pass MBAR fixed-point solver, `HZ-PSIS`, HC2/Bartlett-HAC/Cluster Path-Sandwich (`faer` Cholesky) |
| **Paper 07: Compiler-Pass Reparameterization** | `numenomics-algo` | `WhiteBoxGraph` (or `Hessian` fallback) | `Fp64Exact` | CPU | **Phase 3** | `DagIr` funnel/ridge inspection + local Laplace whitening fallback -> frozen $O(d)/O(d^2)$ triangular bijection -> NUTS |
| **Paper 03: Bayes-AFL Adversarial Fuzzer** | `numenomics-algo` (test/audit) | `Grad`, `Batch` | `Fp64Exact` | CPU | **Phase 3** | Pushforward diffeomorphism AST generator, coverage-guided fuzzer, `ddmin` delta-shrinking, BayesSort |
| **Paper 12: Aegis-ABI Amortized Exact** | `numenomics-gpu` (`amortized`) | **`Simulator`** (+ DLPack / `burn`) | `Fp32Approx` (train) + `Fp64Exact` (certify) | CUDA / WGPU (`burn`/`cubecl`) + CPU | **Phase 3** | Prior-disentangled calibrator, Hodge cycle-consistent model comparison, local SBC certification, Program-Conditioned PFN |

### 6.2 Phased Delivery Plan

#### Phase 0 — Foundation & CI Skeleton
- Populate `numenomics-core` (Oracle/Evaluator traits, `CapabilitySet`, `DensitySemantics`, `PrecisionPolicy`, `Substream` ChaCha12/Philox RNG, `faer`/`pulp` linear algebra helpers, `InferenceArchive` column-major container).
- Populate `numenomics-stan` (direct BridgeStan 2.9.0 C ABI loader extracted from `apin-broker`, adding `bs_param_constrain`, `bs_param_names`, thread-local `bs_rng*`, `STAN_THREADS=true` guard, and process-pool fallback).
- Implement synthetic exact golden Oracles (Isotropic Gaussian, Neal's Funnel, Rosenbrock, 2D Bimodal Mixture, Heavy-Tailed Student-$t$).
- Stand up CI matrix verifying Linux, macOS, Windows, and `wasm32-unknown-unknown` builds plus `cargo clippy` and `unsafe` audits.

#### Phase 1 — Milestone 1 (MVP Vertical Slice)
- **`numenomics-diag`:** Full **Paper 14** (`HZ-PSIS`, Hurwitz $\zeta(s,a)$, $\hat{k}_{\text{2nd}}$, $\hat{k}_{\text{safe}}$), split rank-normalized $\hat{R}$, uncapped bulk/tail ESS, MCSE, E-BFMI, and `DiagnosticCertificate`.
- **`numenomics-algo`:** Baseline Euclidean **NUTS/HMC** plus four high-impact flagship paper modules:
  1. **Paper 01** (Jet-Sheaf Atlas) — proves `TaylorJetEvaluator` & `Jet<f64, 5>` algebra.
  2. **Paper 04** (Lévy Curl-Transport) — proves heavy-tailed/multimodal sampling + $\log Z$ evidence + `HZ-PSIS` integration.
  3. **Paper 08** (Polished Black-Box INLA) — proves block-Hessian `faer` Schur complement + QMC MIS + polishing on hierarchical Stan models.
  4. **Paper 10** (Coalescence Unbiased HMC) — proves coupled `Substream` sharing + zero-burn-in parallel inference.
- **`numenomics-engine` + Leaf Binding Vertical Slices:**
  - `numenomics-ffi` C ABI + `Numenomics.jl` smoke test over `LogDensityProblems.jl`.
  - `numenomics-py` (`pyo3 0.30` + `maturin`) running BridgeStan + ArviZ export without GIL contention.
  - `numenomics-r` (`extendr`) running BridgeStan + returning `posterior::draws_array` + CRAN `vendor_crates()` check.
  - `numenomics-wasm` (`wasm-bindgen` + `+simd128`) running NUTS + Paper 04 + Paper 14 inside headless browser tests.

#### Phase 2 — GPU Compute, Certified Bounds, Multi-Model & GenBayes
- Stand up `numenomics-gpu` (`cubecl 0.11.4` CUDA/WGPU + `cudarc` + `dlpark` zero-copy CUDA tensors).
- Implement **Paper 11** (Speculative Parallel-in-Time Exact HMC) and **Paper 02** (Spatial-JIT Krylov–Magnus Mixed-Precision HMC), plus GPU batch acceleration for Papers 04 & 10.
- Implement **Paper 05** (CROWN-OS\* Exact Sampling with `DagIr`/`IntervalBoundOracle` and `erfcx`/`log_ndtr`/`ndtri`), **Paper 06** (FEP Model Graph), **Paper 09** (Stein-SOS via `clarabel`), and **Paper 13** (Single-Pass GenBayes MBAR via `PointwiseLogLikEvaluator`).

#### Phase 3 — White-Box IR, Adversarial Verification & Amortized Inference
- Implement **Paper 07** (Compiler-Pass Reparameterization consuming `DagIr` exported from JAX `jaxpr` or `stanc3`, with local Laplace affine whitening fallback for black-box Oracles).
- Implement **Paper 03** (Bayes-AFL) and wire it into `numenomics`'s nightly CI regression suite to continuously fuzz all samplers and diagnostics.
- Implement **Paper 12** (Aegis-ABI) behind the opt-in `numenomics-gpu/amortized` feature (`burn` or PyTorch/JAX DLPack bridge).

---

## 7. Testing, Verification & Numerical Correctness Contract

Because the interface is the test surface, verification concentrates on six enforceable contracts rather than brittle unit tests against internal helper structs:

1. **Exact-Truth Golden Suite (Every PR):**
   - Analytic reference targets: Isotropic Gaussian ($d \in \{2, 20, 100\}$), 2D Separated Bimodal Mixture, Heavy-Tailed Student-$t$ ($\nu = 2.5$), Neal's Funnel ($d = 10$), Rosenbrock Banana, and Eight Schools (via BridgeStan when Stan toolchain is present).
   - Asserts moment accuracy (mean, covariance, quantiles within Monte Carlo SE bounds), $\log Z$ accuracy within certified tolerance, and `DiagnosticCertificate` pass/fail verdicts (e.g., intentionally ill-posed heavy-tailed weights must trigger `HZ-PSIS` $\hat{k}_{\text{safe}} > 0.7$).
2. **Simulation-Based Calibration (SBC) Suite (Nightly & Release):**
   - Uses `SimulatorOracle` across conjugate and hierarchical priors to verify uniform rank statistics (KS / $\chi^2$ test at controlled false-positive rate) for NUTS, Papers 01, 04, 08, 10, 11, and 02.
   - Any regression in detailed balance, Jacobian handling, or coupling symmetry surfaces immediately as SBC non-uniformity.
3. **Deterministic Seed Replay & Concurrency Invariance (Every PR):**
   - Asserts bit-identical `Substream` sequences across single-threaded CPU, multi-threaded `rayon` ($N \in \{1, 2, 8\}$), `wasm32`, and (Phase 2) `cubecl` CUDA kernels.
   - Asserts identical `InferenceArchive` draws on CPU between `n_threads = 1` and `n_threads = 8`.
4. **Negative Contract & Precision-Guard Tests (Every PR):**
   - `Fp64Exact` on `GpuWgpu` MUST return `Err(PlanValidationError::PrecisionPolicyViolation)`.
   - Evidence plans (`Paper 04`, `06`, `08`) against an Oracle with `include_constants = false` MUST return `Err(PlanValidationError::IncompatibleDensitySemantics)`.
   - `Paper 13` against a Tier 1-only Oracle MUST return `Err(PlanValidationError::MissingCapability { missing: POINTWISE_LOG_LIK, .. })`.
5. **FFI, Memory & Thread-Safety Audits (Every PR):**
   - Panic-containment tests intentionally panicking inside a foreign callback and asserting `numenomics-ffi` returns a structured error status without aborting the process.
   - BridgeStan stress tests exercising both `STAN_THREADS=true` (parallel `rayon`) and non-`STAN_THREADS` (serialized / isolated process pool) under AddressSanitizer / Miri (where applicable) to verify zero leaks, zero use-after-unload, and zero autodiff data races.
6. **Adversarial Continuous Fuzzing (Phase 3 Nightly):**
   - `Bayes-AFL` (Paper 03) generates pathological pushforward geometries and delta-shrinks any failure into a minimal reproducible regression target committed to the golden suite.

### Continuous Integration Matrix

| Target / Job | Frequency | Checks |
| :--- | :--- | :--- |
| `x86_64-unknown-linux-gnu` | Every PR | Full workspace `cargo test`, `clippy --all-targets`, `numenomics-py` pytest, `numenomics-r` `R CMD check`, `numenomics-ffi` C + Julia smoke test, BridgeStan `STAN_THREADS` on/off tests |
| `aarch64-apple-darwin` | Every PR | Native NEON SIMD tests, `maturin` wheel & `rextendr` build |
| `x86_64-pc-windows-msvc` | Every PR | MSVC + UCRT R build, Windows named-pipe/mutex BridgeStan fallback, vendored path-length check |
| `wasm32-unknown-unknown` | Every PR | `cargo check --target wasm32-unknown-unknown` on `core`, `diag`, `algo`, `wasm` (`+simd128`) + headless `wasm-bindgen-test` |
| `CUDA (NVIDIA GPU runner)` | Nightly & GPU PRs | `numenomics-gpu` `cubecl-cuda` `Fp64Exact` & `MixedDraftFp64Verify` accuracy, DLPack zero-copy interop, SBC |

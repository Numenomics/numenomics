# numenomics

**A Rust-core probabilistic inference engine for state-of-the-art Bayesian sampling, marginal likelihood estimation, independently verified bounds, and finite-sample diagnostics—on CPU, GPU, and WebAssembly, with first-class Stan, Python, R, and Julia bridges.**

> **What `numenomics` is NOT:** `numenomics` is **not** a new probabilistic programming language (PPL). Keep writing your models in **Stan**, **JAX**, **PyTorch**, **Julia (`LogDensityProblems.jl`)**, or **Rust**. `numenomics` plugs directly into them via narrow, thread-affinity-safe, capability-stratified **Bridges** and runs next-generation inference algorithms at native speed.

---

## Architecture Overview

`numenomics` is a **native Rust** workspace organized into five strictly acyclic layers with **zero lateral dependencies**. On desktop and server targets (`x86_64` / `aarch64`), the entire engine compiles to native machine code with SIMD linear algebra (`faer`/`pulp`), Rayon multi-threading (`numenomics-engine`), vendor-neutral Vulkan GPU compute (`numenomics-gpu`), and native C ABI / Python / R / Julia bridges. Because Layer 0 (`numenomics-core`), Layer 1 (`numenomics-diag`), and default Layer 2a (`numenomics-algo`) keep OS I/O, threads, and GPU drivers strictly out of the core math traits, those crates *also* compile cleanly to `wasm32-unknown-unknown` for the optional browser binding (`numenomics-wasm`). Layer 0 owns all shared Oracle traits, non-bypassable plan validation, `Philox-4x32-10` RNG, shared result/diagnostic/provenance value types, and **`numenomics-core::cert`** (co-locating module-private/`pub(crate)` `CertificateSeal`, sealed `VerifiedCertificate`, and the pure-Rust BLAS-free proof verifiers `CrownOsVerifier`, `SteinSosVerifier`, and `verify_proof_artifact(...)`). Empirical statistical diagnostics (`rank_split_rhat`, `bulk_tail_ess`, Paper 14 `HzPsis`, straggler telemetry; optionally re-exports `numenomics_core::cert::*`) sit at Layer 1; CPU/GPU inference algorithms and the BridgeStan adapter sit strictly below the native orchestrator in Layer 2; language bindings sit cleanly at Layer 4.

```mermaid
flowchart TD
    subgraph L4["Layer 4: Language & Browser Leaf Bindings"]
        PY["numenomics-py (PyO3 0.30 / maturin / dlpark 0.9 / ArviZ)"]
        R["numenomics-r (extendr provisional / Phase 0 CRAN gate vs savvy)"]
        FFI["numenomics-ffi (C ABI + runtime trampolines + Arrow C Data -> Julia JLL & C/C++)"]
        WASM["numenomics-wasm (wasm-bindgen + simd128)"]
    end

    subgraph L3["Layer 3: Native Orchestration"]
        ENG["numenomics-engine (Rayon pool, Execution dispatch, Provenance, Process pool manager)"]
    end

    subgraph L2["Layer 2: Inference Modules, GPU Kernels & Stan Bridge"]
        ALGO["numenomics-algo (NUTS + Papers 01, 03-10, 13; opt-in sdp-solver)"]
        GPU["numenomics-gpu (Vendor-neutral Vulkan via wgpu + SHADER_F64: Papers 02, 04, 05, 10-12)"]
        STAN["numenomics-stan (BridgeStan C ABI + upstream guards + numenomics-stan-worker bin)"]
    end

    subgraph L1["Layer 1: Empirical Statistical Diagnostics"]
        DIAG["numenomics-diag (Paper 14 HzPsis, rank_split_rhat, bulk_tail_ess, straggler telemetry; re-exports core::cert)"]
    end

    subgraph L0["Layer 0: Pure-Math Rust Core (Native SIMD; also portable to wasm32)"]
        CORE["numenomics-core (Density/Sync/Simulator Oracles, PreparedRun, Philox RNG, Result value types, cert verifiers: CrownOsVerifier & SteinSosVerifier, faer/pulp)"]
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

---

## Key Design Pillars

- **Caller-Thread Baseline, Density vs Simulator Split & Thread Affinity**: `LocalOracle` (`!Send`, `!Sync` allowed) splits cleanly into `DensityOracle` (requires `log_density`), `SimulatorOracle` (likelihood-free Paper 12 / SBI with no fake `log_density`), and `TractableSimulatorOracle`. Parallel dispatch requires **both** `SyncOracle` (`Send + Sync`) **and** `ConcurrentWorkers`. R callbacks run exclusively on R's main OS thread inside a C-side interrupt-safe wrapper (`R_ToplevelExec`/`R_UnwindProtect`); Julia callbacks default to a Julia-owned calling task; `CallerThreadOnly` FFI handles enforce registration OS `ThreadId` on eval and release.
- **Non-Bypassable Bound Validation**: `Plan::prepare(oracle, device)` / `prepare_parallel` lives in the native pure-Rust `numenomics-core` (portable to `wasm32`) and binds the validated oracle, probed device, and method config into an opaque `PreparedRun` / `PreparedParallelRun` (preventing validate-A-run-B swaps). Pure Rust, FFI, Python, R, and browser WASM callers all pass through the exact same gate.
- **Decoupled Precision & Sealed Independent Certification**: `ExecutionPrecision` (`Fp64`, `MixedDraftFp64Verify`, `Fp32Approx`) is strictly separate from `GuaranteeLevel` (`Empirical`, `ExactReplay`, `Certified(Box<VerifiedCertificate>)`, `Uncertified`). Floating-point `Fp64` execution never self-certifies Papers 05 or 09, and deserialized proof bytes always yield `UnverifiedProofArtifact` until verified by the crate-sealed pure-Rust verifiers co-located in `numenomics-core::cert` (`CrownOsVerifier`, `SteinSosVerifier`, `verify_proof_artifact(...)`) with zero public constructor accepting a boolean/success flag.
- **Type-Paired Result Payloads, Immutable Views & Provenance-Aware Densities**: `InferenceResult` embeds matched diagnostics directly inside each `ResultPayload` variant (`ChainDraws`, `WeightedParticles`, `SignedUnbiasedEstimate`, `CertifiedBound`, `ModelGraphEvidence`, `AuditVerdict`) behind private fields and checked constructors. Exported zero-copy views enforce strict immutability (`WRITEABLE = False` in Python; read-only `NumenomicsReadOnlyArray` + `copy_draws` in Julia). `DensitySemantics` tracks reference measure (explicitly rejecting `Counting` for continuous NUTS/HMC), coordinate space, normalization provenance, and Jacobian inclusion.
- **Hardened Stan Adoption**: `numenomics-stan` consumes **BridgeStan-compiled libraries** (distinct from standalone CmdStan executables), parses `bs_model_info()` strictly as `KEY=VALUE` lines (`STAN_THREADS == "true"`, `BRIDGESTAN_AD_HESSIAN == "true"`), preserves `bridgestan#111` keep-loaded unload safety, and isolates non-`STAN_THREADS` libraries via `numenomics-stan-worker` child processes (or a process-global static AD lock for opt-in in-process use).
- **Single Portable `Philox-4x32-10` RNG**: One test-vector-pinned counter-based algorithm across CPU, WASM, and GPU with separate phase domains for pilot, production, resampling, coupled pairs, model construction, and generated quantities.

---

## Roadmap

| Phase | Milestone | Scope |
| :--- | :--- | :--- |
| **Phase 0** | Foundation, CI & R Binding Gate | `numenomics-core` traits (`DensityOracle`/`SyncOracle`/`SimulatorOracle`/erased), bound `PreparedRun`/`PreparedParallelRun`, `Philox-4x32-10`, type-paired result & `numenomics-core::cert` sealed certificate/verifier seam; borrowed-oracle compile-pass fixture (`rustc 1.99`); `numenomics-stan` + `numenomics-stan-worker` parity gate; golden exact targets; measured CRAN gate (`extendr` vs `savvy`); Linux/macOS/Windows (MSVC + Rtools GNU) + `wasm32` CI. |
| **Phase 1A** | Narrow End-to-End Vertical Slice | One native Rust target + one caller-thread foreign callback; NUTS (`ChainDraws`) + one weighted estimator (`WeightedParticles`) + Paper 14 diagnostics (`TailIndexOutcome`); ABI counterexample compile/type checks for Paper 10 (`SignedUnbiasedEstimate`) and Paper 09 (`CertifiedBound`). |
| **Phase 1B** | Full CPU/WASM MVP & Bridges | **Paper 14** (`HZ-PSIS` + uncapped ESS/rank-$\hat{R}$), **Paper 01** (Jet-Sheaf Atlas — affine first, curved Taylor-path), **Paper 04** (Lévy Curl-Transport), **Paper 08** (Polished Black-Box INLA), **Paper 10** (Coalescence Unbiased HMC), plus `numenomics-ffi` (Julia), `numenomics-py`, `numenomics-r`, and `numenomics-wasm`. |
| **Phase 2** | GPU, Certified Bounds & Multi-Model | `numenomics-gpu` (vendor-neutral Vulkan via `wgpu` + `SHADER_F64` + `dlpark 0.9.1`), **Paper 11** (Speculative Parallel-in-Time HMC), **Paper 02** (Spatial-JIT Krylov–Magnus, probed `bf16` or deterministic software emulation), **Paper 05** (CROWN-OS\* + `numenomics-core::cert` pure-Rust verifier), **Paper 06** (FEP Model Graph), **Paper 09** (Stein-SOS + `numenomics-core::cert` pure-Rust dyadic verifier), **Paper 13** (Single-Pass GenBayes MBAR). |
| **Phase 3** | White-Box IR, Fuzzing & Amortized | **Paper 07** (Compiler-Pass Reparameterization), **Paper 03** (Bayes-AFL verification harness integrated into nightly CI), **Paper 12** (Aegis-ABI Amortized Exact Inference — tractable-likelihood and simulator-only modes). |

---

## Documentation

- [VISION.md](VISION.md) — Strategic goals, non-goals, target users, and numerical/correctness guarantees.
- [GLOSSARY.md](GLOSSARY.md) — Canonical domain vocabulary.
- [ARCHITECTURE.md](ARCHITECTURE.md) — Full deep-module technical architecture, strictly downward crate DAG, trait & erased seams, compute/precision/verification model, C ABI & bridges, 14-paper roadmap, Phase 1A vertical slice walkthrough, and claim-matched verification plan.
- [docs/adr/](docs/adr/) — Architectural Decision Records:
  - [ADR-0001: No-PPL Strategy, Caller-Thread Baseline, and Capability-Stratified Oracles](docs/adr/0001-no-ppl-capability-oracles.md)
  - [ADR-0002: Compute Backends, Precision vs Certification, and Portable Philox RNG](docs/adr/0002-compute-backend-and-precision-contract.md)
  - [ADR-0003: Hardened BridgeStan and Runtime-Safe C-ABI Bridge Architecture](docs/adr/0003-stan-and-ffi-bridge-architecture.md)
  - [ADR-0004: R, Python, and Julia Language Binding Strategy (with Phase 0 CRAN Gate)](docs/adr/0004-r-python-julia-binding-strategy.md)
  - [ADR-0005: Strictly Downward Crate Layering and Browser-WASM Seam](docs/adr/0005-crate-layering-and-wasm-boundary.md)

## License

Licensed under the [Apache License, Version 2.0](LICENSE).

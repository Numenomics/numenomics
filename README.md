# numenomics

**A Rust-core probabilistic inference engine for state-of-the-art Bayesian sampling, marginal likelihood estimation, certified inference, and finite-sample diagnostics—on CPU, GPU, and WebAssembly, with first-class Stan, Python, R, and Julia bridges.**

> **What `numenomics` is NOT:** `numenomics` is **not** a new probabilistic programming language (PPL). Keep writing your models in **Stan**, **JAX**, **PyTorch**, **Julia (`LogDensityProblems.jl`)**, or **Rust**. `numenomics` plugs directly into them via narrow, capability-stratified **Bridges** and runs next-generation inference algorithms at native speed.

---

## Architecture Overview

`numenomics` is organized as a strictly acyclic five-layer Rust workspace. A pure, WASM-clean numerical core sits at the base; CPU/GPU inference algorithms and diagnostics build on it; ecosystem Bridges and language bindings sit cleanly at the outer seams.

```mermaid
flowchart TD
    subgraph L4["Layer 4: Language & Browser Leaf Bindings"]
        PY["numenomics-py (PyO3 / maturin / DLPack / ArviZ)"]
        R["numenomics-r (extendr / CRAN / posterior / cmdstanr)"]
        FFI["numenomics-ffi (Panic-safe C ABI -> Julia JLL & C/C++)"]
        WASM["numenomics-wasm (wasm-bindgen + simd128)"]
    end

    subgraph L3["Layer 3: Orchestration & Model Bridges"]
        ENG["numenomics-engine (Plan validation, Execution, Provenance)"]
        STAN["numenomics-stan (BridgeStan C ABI + STAN_THREADS guard)"]
    end

    subgraph L2["Layer 2: Inference Modules (CPU & GPU)"]
        ALGO["numenomics-algo (NUTS + Papers 01, 03-10, 13)"]
        GPU["numenomics-gpu (CubeCL CUDA/WGPU + cudarc: Papers 02, 04, 05, 10-12)"]
    end

    subgraph L1["Layer 1: Diagnostics & Certification"]
        DIAG["numenomics-diag (Paper 14 HZ-PSIS, rank-Rhat, uncapped ESS)"]
    end

    subgraph L0["Layer 0: WASM-Clean Core"]
        CORE["numenomics-core (Oracle traits, PrecisionPolicy, Substream RNG, faer/pulp)"]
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
    STAN --> CORE

    ALGO --> DIAG
    ALGO --> CORE
    GPU --> CORE
    DIAG --> CORE
```

---

## Key Design Pillars

- **Capability-Stratified Oracles**: Models expose only the mathematical queries they support (`LogDensity`, `Grad`, `Hvp`, `Batch`, `MixedPrecision`, `TaylorJet`, `PointwiseLogLik`, `WhiteBoxGraph`, `ModelGraph`, `Simulator`). Algorithms statically and dynamically validate requirements before execution.
- **Hard Precision Contracts**: `Fp64Exact`, `MixedDraftFp64Verify`, and `Fp32Approx` are enforced at plan validation. Exact algorithms refuse to run on `fp32`-only GPU targets (like WGSL/WebGPU) instead of silently truncating.
- **First-Class Stan Adoption**: Direct BridgeStan 2.9.0 C ABI loading via `libloading`, automatic `STAN_THREADS=true` inspection with safe process-pool fallback, `DensitySemantics` checks (`propto` / `jacobian`), and zero-copy `posterior::draws_array` / ArviZ export.
- **Deterministic Counter-Based RNG**: Splittable `Substream` hierarchy gives bit-identical random streams across single-core CPU, `rayon` threads, WebAssembly, and `cubecl` GPU warps—enabling effortless coupled-chain sharing.

---

## Roadmap

| Phase | Milestone | Scope |
| :--- | :--- | :--- |
| **Phase 0** | Foundation & CI Skeleton | `numenomics-core` traits, `Substream` RNG, `PrecisionPolicy` guards, `numenomics-stan` BridgeStan adapter, golden exact targets, Linux/macOS/Windows + `wasm32` CI. |
| **Phase 1** | MVP Vertical Slice | **Paper 14** (`HZ-PSIS` + uncapped ESS/rank-$\hat{R}$), baseline **NUTS/HMC**, **Paper 01** (Jet-Sheaf Atlas), **Paper 04** (Lévy Curl-Transport), **Paper 08** (Polished Black-Box INLA), **Paper 10** (Coalescence Unbiased HMC), plus `numenomics-ffi` (Julia), `numenomics-py`, `numenomics-r`, and `numenomics-wasm` vertical slices. |
| **Phase 2** | GPU, Certified Bounds & Multi-Model | `numenomics-gpu` (`cubecl` CUDA/WGPU + `dlpark`), **Paper 11** (Speculative Parallel-in-Time HMC), **Paper 02** (Spatial-JIT Krylov–Magnus), **Paper 05** (CROWN-OS\* Exact Sampling), **Paper 06** (FEP Model Graph), **Paper 09** (Stein-SOS via `clarabel`), **Paper 13** (Single-Pass GenBayes MBAR). |
| **Phase 3** | White-Box IR, Fuzzing & Amortized | **Paper 07** (Compiler-Pass Reparameterization), **Paper 03** (Bayes-AFL adversarial fuzzer integrated into CI), **Paper 12** (Aegis-ABI Amortized Exact Inference). |

---

## Documentation

- [VISION.md](VISION.md) — Strategic goals, non-goals, target users, and numerical guarantees.
- [GLOSSARY.md](GLOSSARY.md) — Canonical domain vocabulary.
- [ARCHITECTURE.md](ARCHITECTURE.md) — Full deep-module technical architecture, crate DAG, trait seams, compute/precision model, bridges, 14-paper roadmap, and verification contract.
- [docs/adr/](docs/adr/) — Architectural Decision Records:
  - [ADR-0001: No-PPL Strategy and Capability-Stratified Oracles](docs/adr/0001-no-ppl-capability-oracles.md)
  - [ADR-0002: Compute Backends and Non-Bypassable Precision Contracts](docs/adr/0002-compute-backend-and-precision-contract.md)
  - [ADR-0003: Stan and C-ABI Bridge Architecture](docs/adr/0003-stan-and-ffi-bridge-architecture.md)
  - [ADR-0004: R, Python, and Julia Language Binding Strategy](docs/adr/0004-r-python-julia-binding-strategy.md)
  - [ADR-0005: Acyclic Crate Layering and WASM Seam](docs/adr/0005-crate-layering-and-wasm-boundary.md)

## License

Licensed under the [BSD 3-Clause License](LICENSE).

---
status: proposed
---

# Strictly Downward Crate Layering and Browser-WASM Seam

The `numenomics` workspace enforces a **strictly downward, five-layer acyclic crate DAG with zero lateral dependencies**. **Layer 0 (`numenomics-core`)** owns all shared Oracle traits (`LocalOracle`, `DensityOracle`, `SyncOracle`, `SimulatorOracle`, `TractableSimulatorOracle`, erased evaluators), non-bypassable bound plan preparation (`Plan::prepare -> PreparedRun`, `prepare_parallel -> PreparedParallelRun`), `Philox-4x32-10` RNG, `OracleKind`, `DensitySemantics`, `ExecutionPrecision`, `UnverifiedProofArtifact`, sealed `VerifiedCertificate`, `GuaranteeLevel`, and all shared type-paired result/diagnostic/provenance **value types**. **Layer 1 (`numenomics-diag`)** owns diagnostic **computation** (Paper 14 `HZ-PSIS`, rank-$\hat{R}$, uncapped ESS) and pure-Rust **independent certificate verifiers** (Papers 05 & 09), depending only on Layer 0. **Layer 2** holds `numenomics-algo`, `numenomics-gpu`, and **`numenomics-stan`** (strictly below `numenomics-engine` in Layer 3, eliminating any lateral edge). **Layer 0, Layer 1, and Layer 2a (`numenomics-algo`, default features)** target **browser WebAssembly (`wasm32-unknown-unknown` with `std` and `+simd128`)**—explicitly forbidding OS threads, filesystem, sockets, `libloading`, GPU runtimes, BLAS/LAPACK, and `std::time` without claiming untested `no_std + alloc`.

## Considered Options

- **Place `numenomics-stan` in Layer 3 alongside `numenomics-engine` with a lateral `engine -> stan` edge, and place certificate value types in `numenomics-diag`:** Rejected. A lateral `engine -> stan` edge violates strict downward layering, and placing result/certificate value types in `numenomics-diag` creates an ownership conflict with `numenomics-core` owning `InferenceResult`. Moving shared value types into `numenomics-core` (Layer 0), computation/verifiers into `numenomics-diag` (Layer 1), and `numenomics-stan` into Layer 2 restores a clean, strictly downward DAG.
- **Claim `no_std + alloc` portability on Layer 0 without compiling or testing a `no_std` target:** Rejected. Browser WebAssembly (`wasm32-unknown-unknown`) supports `std` cleanly while still rejecting OS threads, filesystem I/O, sockets, and dynamic loading. Promising `wasm32-unknown-unknown` with `std` (and testing it on every PR) is honest and verifiable; true `no_std + alloc` can only be advertised if an actual `no_std` embedded target is added to CI.
- **Keep plan validation only in Layer 3 (`numenomics-engine`):** Rejected. Because `numenomics-wasm` and pure-Rust callers invoke `numenomics-algo` directly without Layer 3, keeping validation in `numenomics-engine` makes it bypassable. Placing `Plan::prepare -> PreparedRun` / `PreparedParallelRun` in Layer 0 (`numenomics-core`) guarantees identical, oracle-bound validation across Rust, FFI, Python, R, and WASM.
- **Require multi-threaded `wasm-bindgen-rayon` as the default browser build:** Rejected. Multi-threaded WASM requires nightly Rust (`-Z build-std`), `SharedArrayBuffer`, and COOP/COEP headers that break static hosting; single-threaded `wasm32-unknown-unknown` + `simd128` works on stable Rust everywhere.

## Consequences

- **Zero lateral arrows in the workspace DAG:** Every crate in Layer $k$ depends strictly on crates in Layers $< k$:
  - Layer 0: `numenomics-core`
  - Layer 1: `numenomics-diag` -> `core`
  - Layer 2: `numenomics-algo` -> `diag`, `core`; `numenomics-gpu` -> `core`; `numenomics-stan` -> `core`
  - Layer 3: `numenomics-engine` -> `algo`, optional `gpu`, optional `stan`, `diag`, `core`
  - Layer 4: `numenomics-ffi` / `numenomics-py` / `numenomics-r` -> `engine`; `numenomics-wasm` -> `algo`, `diag`, `core`
- **Minimal closures for WASM and CRAN:** `numenomics-wasm` links only `core`, `diag`, and `algo` (default features); `numenomics-r` links `engine` without `numenomics-gpu` or optional `clarabel` BLAS/LAPACK features, keeping CRAN offline bundles lean.
- **CI-enforced seam integrity:** Every PR runs `cargo check --target wasm32-unknown-unknown` on `core`, `diag`, `algo`, and `wasm`, plus a workspace dependency-tree check verifying zero upward/lateral edges and zero BLAS/GPU leaks into default/WASM/R builds.

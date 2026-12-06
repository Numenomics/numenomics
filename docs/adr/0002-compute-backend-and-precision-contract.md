---
status: proposed
---

# Compute Backends and Non-Bypassable Precision Contracts

`numenomics` standardizes on `faer` + `pulp` + `rayon` for CPU numerics, `cubecl` (`0.11.4`, targeting CUDA, WGPU, and LLVM-SIMD CPU) paired with `cudarc` (`0.19.10`) for GPU kernels and CUDA/DLPack interop, and a counter-based splittable `Substream` RNG (`ChaCha12` / `Philox-4x32-10`). Every `InferencePlan` enforces an explicit `PrecisionPolicy` (`Fp64Exact`, `MixedDraftFp64Verify`, or `Fp32Approx`) validated against the `ExecutionTarget` before execution—hard-rejecting `Fp64Exact` on `GpuWgpu` / WGSL targets that lack portable native `fp64`.

## Considered Options

- **Use `wgpu` / WGSL uniformly for all GPU inference:** Rejected. WGSL and WebGPU lack portable native IEEE-754 `fp64`; silently downcasting exact MCMC Metropolis–Hastings verification, CROWN-OS\* enclosures (Paper 05), or Cholesky solves to `fp32` breaks detailed balance and mathematical soundness.
- **CUDA-only (`cudarc` raw PTX) with no portable kernel layer:** Rejected. Duplicates batched numerical kernels across CPU SIMD, NVIDIA CUDA, and non-NVIDIA GPUs (Apple Metal / Vulkan for `fp32` drafts and Phase 3 amortized inference).
- **Use `nalgebra` or BLAS/LAPACK (`ndarray-linalg`) for primary CPU linear algebra:** Rejected. System BLAS/LAPACK breaks pure-Rust cross-compilation, CRAN offline vendoring, and WebAssembly builds; `faer` matches or beats BLAS in pure Rust with native `pulp` SIMD and sparse support.
- **Per-thread mutable PRNG (`Xoshiro256++`):** Rejected. Output depends on thread scheduling and cannot be shared cleanly across GPU warps or coupled chains (Paper 10).

## Consequences

- **Strict `fp64` GPU workloads require `cubecl-cuda` (CC $\ge 6.0$):** Users on Apple Silicon / Vulkan-only GPUs run `Fp64Exact` on multi-core CPU (`faer` + `pulp` + `rayon`) or use `GpuWgpu` strictly for `Fp32Approx` (Paper 12) and split-device `fp32` drafting.
- **Bit-identical random streams across hardware:** Counter-addressed `Substream` draws are invariant to thread count and identical across CPU, WASM, and CUDA, making coupled-chain RNG sharing trivial.
- **Honest provenance:** Any `Fp32Approx` run is permanently stamped onto the `DiagnosticCertificate` and can never masquerade as exact `fp64` inference.

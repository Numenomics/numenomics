---
status: proposed
---

# Compute Backends, Precision vs Certification, and Portable Philox RNG

`numenomics` standardizes on `faer` (with explicit features `["std", "linalg", "sparse-linalg"]`) + `pulp` + optional `rayon` for CPU numerics, `cubecl` (`0.11.4`) + `cudarc` (`0.19.10`) + `dlpark` (`0.9.1`) for GPU compute and host-orchestrated device transfers, and **one single portable counter-based RNG algorithm (`Philox-4x32-10`)** across CPU, WASM, and GPU. Crucially, `numenomics` **decouples `ExecutionPrecision` (`Fp64`, `MixedDraftFp64Verify`, `Fp32Approx`) from `GuaranteeLevel` (`Empirical`, `ExactReplay`, `Certified`, `Uncertified`)**: floating-point `Fp64` execution never self-certifies Papers 05 or 09; `Certified` is issued exclusively by an independent pure-Rust verifier checking explicit assumptions and replayable proof inputs.

## Considered Options

- **Equate `Fp64Exact` execution with mathematical certification (Papers 05 & 09):** Rejected. A CUDA double, a successful Cholesky factorization, or a small Clarabel solver residual establishes neither Paper 05's partition coverage / outward-rounded transcendental bounds nor Paper 09's positive-semidefinite Gram reconstruction and exact-dyadic dual polynomial residual. Conflating floating-point execution with proof lets unverified numerical outputs masquerade as certificates.
- **Link Clarabel's BLAS/LAPACK SDP backend into default CPU/WASM/R builds:** Rejected. Clarabel's SDP solver requires a BLAS/LAPACK feature (`sdp-openblas`, `sdp-accelerate`, `sdp-mkl`, or `sdp-netlib`). Keeping `clarabel` strictly behind an optional native candidate-solver feature (`sdp-solver`) keeps Layer 0–2 default builds, WASM, and CRAN offline bundles BLAS-free while keeping the pure-Rust certificate verifier runnable everywhere.
- **Assume CUDA CC $\ge 6.0$ supports native `bf16` or conflate GPU device pointers with in-kernel foreign model execution:** Rejected. Native CUDA `bf16` arithmetic requires Compute Capability $\ge 8.0$ (Ampere+), whereas `f64` is probed independently. Moreover, exposing a CUDA pointer via DLPack does not let a `cubecl` kernel invoke BridgeStan, Julia, or Python; GPU execution must explicitly separate **Device-Compiled Models** (`#[cube]`) from **Host-Orchestrated Batched Device Transfers** (DLPack/PyTorch/JAX) with full device/context/stream/event/cancellation rules.
- **Use ChaCha12 on CPU and Philox-4x32-10 on GPU:** Rejected. Two algorithms cannot produce identical uniform random words across CPU and GPU from the same seed. Standardizing on test-vector-pinned `Philox-4x32-10` everywhere guarantees identical uniform words across CPU, WASM, GPU, worker counts, and batch boundaries, while honestly recording that full trajectory replay additionally depends on arithmetic backend and model build identity.

## Consequences

- **Independent certification seam:** Candidate solvers (CPU, CUDA, or optional `clarabel` SDP) produce candidate proofs; pure-Rust verifiers in `numenomics-diag` independently validate coverage/outward-rounded intervals (Paper 05) or PSD Gram + exact-dyadic residual (Paper 09) and return `GuaranteeLevel::Certified(CertificatePayload)` or `GuaranteeLevel::Uncertified { reason }`.
- **Per-feature hardware probing:** `ExecutionPrecision::Fp64` is hard-rejected on `GpuWgpu` / WGSL; `MixedDraftFp64Verify { draft: Bf16 }` requires probed CUDA CC $\ge 8.0$ (or explicit software emulation on CPU), preventing invalid GPU plans at validation time.
- **Exact RNG replay boundaries:** `Philox-4x32-10` maps `(root_seed, phase_domain, chain_or_replicate_id, step_idx, subdraw_lane)` deterministically with isolated phase domains for pilot, production, resampling, coupled pairs, model construction, and Stan generated quantities. Uniform words are bit-identical across backends; trajectory replay records arithmetic backend and model build hash in `ProvenanceRecord`.

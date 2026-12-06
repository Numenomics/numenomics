# Vision

## Mission

`numenomics` exists to bring state-of-the-art Bayesian sampling, marginal likelihood estimation, independently verified bounds, and finite-sample diagnostics from research papers directly into practitioners' existing workflows—at native Rust CPU and GPU speed, with honest numerical contracts and zero modeling-language lock-in.

Most breakthroughs in probabilistic inference remain stranded in one-off research scripts tied to a single autodiff framework, leaving Stan, R, Python, and Julia practitioners stuck on decade-old defaults. `numenomics` closes that gap by building one deep, rigorously verified Rust inference engine and bridging it directly to the models users already write.

## What `numenomics` Is

- **An inference, evidence, and certification engine**: One Rust core implementing classic NUTS/HMC alongside 14 next-generation methods spanning directional/path Taylor-mode atlases, Lévy curl-transport bridges, polished black-box INLA, unbiased coupled HMC, speculative parallel-in-time HMC, Krylov–Magnus mixed-precision HMC, CROWN exact sampling, FEP multi-model evidence graphs, Stein-SOS certified moments, single-pass generalized Bayes, compiler-pass reparameterization, adversarial inference fuzzing, amortized self-healing inference, and Hurwitz-zeta PSIS diagnostics.
- **Ecosystem-first via Bridges**: Narrow, thread-affinity-safe Bridges into **Stan** (BridgeStan-compiled shared libraries, plus helper workflows for `cmdstanr`/`cmdstanpy` source recompilation), **Python** (NumPy, JAX, PyTorch/DLPack, Numba, ArviZ), **R** (`posterior`, `cmdstanr`), **Julia** (`LogDensityProblems.jl`), and **browser WebAssembly** (`wasm32-unknown-unknown` with `std` and `+simd128`).
- **Precision-honest, certificate-honest, and reproducible by construction**: Explicit `ExecutionPrecision` enforcement prevents silent `fp32` truncation on `f64`-required algorithms; independent pure-Rust verifiers separate `GuaranteeLevel::Certified` from ordinary floating-point execution; and a single portable counter-based `Philox-4x32-10` `Substream` RNG yields bit-identical uniform random words across CPU, WebAssembly, and GPU.

## Explicit Non-Goals

- **Not a probabilistic programming language (PPL)**: `numenomics` will not invent a new model-specification syntax, parser, or general-purpose reverse-mode autodiff compiler. Stan, JAX, PyTorch, NumPyro, PyMC, and Turing.jl already solve model authoring well.
- **Not a general deep-learning framework**: Neural modules (used only for Phase 3 amortized inference) remain strictly isolated behind an optional GPU feature or external DLPack bridge.
- **Not a silent approximation engine**: Whenever an algorithm requires stronger mathematical capabilities (e.g., verified normalizing-constant provenance, pointwise observation scores/curvatures, Taylor-path jets, or native IEEE-754 `f64`), `numenomics` refuses to silently degrade and surfaces a structured, non-bypassable validation error—or explicitly returns `GuaranteeLevel::Uncertified` when certification cannot be established.

## Target Users

1. **Stan & R practitioners (`cmdstanr`, `posterior`, `brms`)**: Point `numenomics` at an existing **BridgeStan-compiled library** (`.so`/`.dylib`/`.dll`) and data JSON—or use the `cmdstanr` helper workflow to compile a `.stan` model into a BridgeStan library (distinct from a standalone CmdStan executable)—to run NUTS, unbiased parallel HMC, polished INLA marginalization, Lévy bridges, multi-model FEP Bayes factors, and Hurwitz-debiased PSIS, receiving `posterior::draws_array` outputs (via a single contiguous non-transposed copy into R-owned storage) or typed result objects.
2. **Python & JAX/PyTorch researchers (`cmdstanpy`, `arviz`, `numpyro`, `pymc`)**: Run GIL-free native CPU and vendor-neutral Vulkan GPU inference against BridgeStan-compiled libraries or verified native C-ABI callbacks, or host-orchestrated batched DLPack tensors against JAX/PyTorch models, exporting read-only (`WRITEABLE = False`) strided NumPy views, Arrow tables, and ArviZ `InferenceData`.
3. **Julia Bayesian community (`Turing.jl`, `LogDensityProblems.jl`)**: Consume `numenomics` via a lightweight Yggdrasil JLL (`ccall`) with caller-thread-safe default execution, rooted callbacks, and read-only `NumenomicsReadOnlyArray` column-major views (plus explicit `copy_draws` for mutable Julia arrays).
4. **Statistical methodology researchers & educators**: Embed pure-Rust samplers directly in benchmarks or compile Layers 0–2 to browser WebAssembly (`wasm32-unknown-unknown` with `std`) for zero-server interactive visualizations.

## Numerical & Correctness Guarantees

Every inference module shipped in `numenomics` adheres to five non-negotiable guarantees:

1. **Caller-Thread Safety by Default**: Foreign callbacks run on the caller's OS thread (`CallerThreadOnly`) unless an adapter explicitly satisfies multi-thread OS safety (`SyncOracle` + `ConcurrentWorkers`). R callbacks never execute off R's main OS thread; Julia callbacks default to a Julia-owned calling task; Python callbacks are never assumed GIL-free without explicit C-ABI proof.
2. **Decoupled Execution Precision and Certification**: `ExecutionPrecision` (`Fp64`, `MixedDraftFp64Verify`, `Fp32Approx`) is enforced by a non-bypassable pure-Rust validator in `numenomics-core` (portable to `wasm32`). Hardware lacking native `f64` (such as browser WebGPU/WGSL or Vulkan adapters without `SHADER_F64`) is rejected for `Fp64` plans, and native hardware `bf16` requires probed adapter BF16 support (otherwise deterministic software emulation or `fp32` draft is required). `Fp64` execution alone never certifies bounds: `GuaranteeLevel::Certified` is issued exclusively by an independent pure-Rust verifier with explicit assumptions and replayable proof inputs.
3. **Provenance-Aware Density Semantics**: `DensitySemantics` records reference measure, coordinate space, normalization provenance (`Exact`, `KnownRelative`, `Unnormalized`, `Unknown`), and Jacobian inclusion. Absolute evidence methods never blindly trust Stan's `propto = false` without explicit constant attestation.
4. **Portable `Philox-4x32-10` Substream Replay**: A single test-vector-pinned counter-based RNG yields bit-identical uniform words across CPU, WASM, GPU, worker counts, and batch boundaries, with separate phase domains for pilot, production, resampling, coupled pairs, model construction, and Stan generated quantities. Full trajectory replay additionally pins arithmetic backend and model build identity in `ProvenanceRecord`.
5. **Claim-Matched Verification Harness**: Every sampler, estimator, and verifier is tested with methods matched to its mathematical claim—SBC (with fresh-data conditioning) for generative posterior samplers, replicate-mean and meeting tests for Paper 10, containment tests for Paper 05, independent proof replay (including invalid-proof rejection) for Paper 09, sequential pathwise parity for Paper 11, and nightly `Bayes-AFL` adversarial fuzzing in Phase 3.

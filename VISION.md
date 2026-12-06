# Vision

## Mission

`numenomics` exists to bring state-of-the-art Bayesian sampling, marginal likelihood estimation, certified inference, and finite-sample diagnostics from research papers directly into practitioners' existing workflows—at native Rust CPU and GPU speed, with strict numerical guarantees and zero modeling-language lock-in.

Most breakthroughs in probabilistic inference remain stranded in one-off research scripts tied to a single autodiff framework, leaving Stan, R, Python, and Julia practitioners stuck on decade-old defaults. `numenomics` closes that gap by building one deep, rigorously verified Rust inference engine and bridging it directly to the models users already write.

## What `numenomics` Is

- **An inference, evidence, and certification engine**: One Rust core implementing classic NUTS/HMC alongside 14 next-generation methods spanning directional Taylor-mode atlases, Lévy curl-transport bridges, polished black-box INLA, unbiased coupled HMC, speculative parallel-in-time HMC, Krylov–Magnus mixed-precision HMC, CROWN exact sampling, FEP multi-model evidence graphs, Stein-SOS certified moments, single-pass generalized Bayes, compiler-pass reparameterization, adversarial inference fuzzing, amortized self-healing inference, and Hurwitz-zeta PSIS diagnostics.
- **Ecosystem-first via Bridges**: Native, zero-copy or near-zero-copy Bridges into **Stan** (BridgeStan, `cmdstanr`, `cmdstanpy`, `posterior`), **Python** (NumPy, JAX, PyTorch/DLPack, Numba, ArviZ), **R** (`posterior`, `cmdstanr`), **Julia** (`LogDensityProblems.jl`), and **browser WebAssembly** (`wasm32` + SIMD).
- **Precision-honest and reproducible by construction**: Explicit `Precision Policy` enforcement prevents silent FP32 truncation on exact algorithms; counter-based `Substream` RNG guarantees bit-for-bit reproducible streams across single-threaded CPU, multi-core CPU, WebAssembly, and GPU execution.

## Explicit Non-Goals

- **Not a probabilistic programming language (PPL)**: `numenomics` will not invent a new model-specification syntax, parser, or general-purpose reverse-mode autodiff compiler. Stan, JAX, PyTorch, NumPyro, PyMC, and Turing.jl already solve model authoring well.
- **Not a general deep-learning framework**: Neural modules (used only for Phase 3 amortized inference) remain strictly isolated behind an optional GPU module or external DLPack bridge.
- **Not a silent approximation engine**: Whenever an algorithm requires stronger mathematical capabilities (e.g., exact normalizing constants, pointwise scores, directional Taylor jets, or native IEEE-754 `fp64`), `numenomics` refuses to silently degrade and surfaces an explicit contract error or stamps the achieved precision onto the `Diagnostic Certificate`.

## Target Users

1. **Stan & R practitioners (`cmdstanr`, `posterior`, `brms`)**: Point `numenomics` at an existing compiled Stan model (`.so`/`.dylib`/`.dll`) and data JSON to unlock unbiased parallel HMC, polished INLA marginalization, Lévy bridges, multi-model FEP Bayes factors, and Hurwitz-debiased PSIS—receiving standard `posterior::draws_array` outputs.
2. **Python & JAX/PyTorch researchers (`cmdstanpy`, `arviz`, `numpyro`, `pymc`)**: Run GIL-free native CPU and CUDA inference against Stan models, C-callback / Numba / XLA-FFI targets, or batched DLPack GPU tensors, returning ArviZ-ready `InferenceData`.
3. **Julia Bayesian community (`Turing.jl`, `LogDensityProblems.jl`)**: Consume `numenomics` via a lightweight Yggdrasil JLL (`ccall`) with zero GC overhead in hot loops.
4. **Statistical methodology researchers & educators**: Embed pure-Rust samplers directly in benchmarks or compile them to WebAssembly for zero-server interactive visualizations in the browser.

## Numerical & Correctness Guarantees

Every inference module shipped in `numenomics` adheres to four non-negotiable guarantees:

1. **Contract-checked Precision Policy**: Exact MCMC, exact rejection sampling (CROWN-OS\*), SDP moment certification (Stein-SOS), and tail diagnostics (`HZ-PSIS`) enforce `Fp64Exact` (or verified `MixedDraftFp64Verify`). Hardware targets lacking native `fp64` (such as WGPU/WGSL) are rejected at plan validation time rather than silently rounding to `fp32`.
2. **Explicit Density Semantics**: Evidence and Bayes-factor methods reject Oracles that drop normalizing constants (`propto = true`) or omit Jacobian adjustments (`jacobian = false`), eliminating silent evidence corruption.
3. **Deterministic Substream Replay**: A fixed `(Inference Plan, Oracle, root_seed)` produces identical random streams regardless of thread count or GPU warp scheduling.
4. **Mandatory Verification Harness**: Every sampler and estimator passes exact-truth golden tests, Simulation-Based Calibration (SBC) rank uniformity tests, and—once Phase 3 lands—adversarial `Bayes-AFL` fuzzing in continuous integration.

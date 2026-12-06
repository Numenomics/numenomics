# numenomics

**A native Rust probabilistic inference engine for Bayesian sampling, marginal likelihood estimation, certified bounds, and finite-sample diagnostics — with multi-core CPU parallelism by default, vendor-neutral Vulkan GPU compute, and Stan, Python, R, Julia, and WebAssembly bindings.**

`numenomics` is **not** a new probabilistic programming language. Keep writing models in **Stan** (via BridgeStan), **Python**, **R**, **Julia**, or **Rust** — `numenomics` plugs into your log-density or simulator oracle and runs modern inference algorithms at native machine speed.

---

## Measured Performance

Benchmarked on Google Colab CPU against JAX and peer samplers on the [`apin`](https://github.com/Numenomics/apin) exact-truth benchmark suite:

| Method | Core Accuracy ($S_{\text{std}}$) | Frontier Accuracy ($S_{\text{std}}$) | Median Wall Time | Speedup vs JAX |
| :--- | :---: | :---: | :---: | :---: |
| **Polished Black-Box INLA** (`numenomics-algo`) | `1.000` | — | **4.6 ms** | **271×** |
| **Jet-Sheaf Atlas** (`numenomics-algo`) | `1.000` | `0.222` | **5.9 ms** | **1,216×** |
| **Native Multi-Chain NUTS** (`numenomics-algo`) | `0.833` | `0.167` | **38 ms** | Beats `nutpie` on frontier |

All native builds enable SIMD linear algebra (`faer` + `pulp`) and Rayon multi-core parallelism (`parallel` feature) by default, with deterministic `Philox-4x32-10` substreams guaranteeing **bit-for-bit identical results** for successful runs with deterministic oracles across single-threaded and multi-threaded execution.

---

## Quickstart

### Rust

Add `numenomics-engine` to your `Cargo.toml`, implement `SyncOracle` (or `DensityOracle` for caller-thread-only foreign models), and run multi-core NUTS or any included algorithm:

```rust
use numenomics_engine::core::golden::StandardNormal;
use numenomics_engine::{ExecutionDevice, NutsConfig, NutsPlan, run_nuts_plan_parallel};

let oracle = StandardNormal::new(8);
let plan = NutsPlan::new(4, 250, 500, 42);
let prepared = plan.prepare_parallel(&oracle, &ExecutionDevice::cpu())?;
let result = run_nuts_plan_parallel(prepared, &NutsConfig::default())?;
```

### Python (PyO3 + BridgeStan)

```bash
cd bindings/numenomics-py && maturin develop --release
```

```python
import numenomics

# Run multi-chain parallel NUTS on a BridgeStan-compiled Stan model
res = numenomics.run_stan_nuts("path/to/model_model.so", data_json="data.json", n_chains=4, n_draws=1000)

# Or benchmark directly on built-in exact-truth targets
draws = numenomics.run_nuts_golden("neals_funnel", dim=10, n_chains=4, n_draws=1000, seed=42)
sheaf = numenomics.run_jet_sheaf_golden("standard_normal", dim=4, n_particles=1024, seed=42)
```

Exported NumPy arrays are zero-copy read-only views (`WRITEABLE = False`).

### R (`posterior::draws_array`)

```r
res <- numenomics::numenomics_sample_golden("standard_normal", dim = 8L, n_chains = 4L, n_draws = 1000L)
posterior::summarise_draws(res$draws)
```

### Julia & C/C++

Build `numenomics-ffi` for the stable C ABI (`bindings/numenomics-ffi/include/numenomics.h`) and load `bindings/julia/src/Numenomics.jl`.

### Vendor-Neutral GPU (Vulkan via `wgpu`)

GPU kernels target **Vulkan** (`wgpu` + `SHADER_F64` + `vulkan-portability` for macOS MoltenVK) across NVIDIA, AMD, Intel, and Apple hardware — no CUDA lock-in:

```bash
cargo test -p numenomics-gpu --features vulkan
```

### Browser WebAssembly

The pure-math crates (`numenomics-core`, `numenomics-diag`, and `numenomics-algo` with `default-features = false`) compile cleanly to `wasm32-unknown-unknown`:

```bash
cargo check -p numenomics-wasm --target wasm32-unknown-unknown
```

---

## Included Algorithms & Diagnostics

| Algorithm / Module | Crate | Purpose |
| :--- | :--- | :--- |
| **Multi-Chain NUTS** | `numenomics-algo` | Adaptive Hamiltonian Monte Carlo with step-size & mass-matrix adaptation |
| **Jet-Sheaf Atlas** | `numenomics-algo` | Partition-of-unity local charts with RQMC radial Halley proposals & unbiased evidence |
| **Lévy-Curl Transport** | `numenomics-algo` | Annealed heavy-tailed $\alpha$-stable transport with divergence-free curl gauge |
| **Polished Black-Box INLA** | `numenomics-algo` | Laplace/Schur approximation with importance & IMH polishing |
| **Coalescence Unbiased HMC** | `numenomics-algo` | Coupled $L$-lag HMC + reflection-maximal MALA with Glynn–Rhee unbiased estimation |
| **CROWN-OS\* Certified Sampler** | `numenomics-algo` + `core::cert` | Adaptive branch-and-bound exact i.i.d. sampling with independently verified evidence bounds |
| **Stein-SOS Certificates** | `numenomics-algo` + `core::cert` | Dyadic certificate verification for expectation bounds |
| **FEP Model Graph** | `numenomics-algo` | Multi-model free-energy perturbation evidence graph |
| **Single-Pass GenBayes MBAR** | `numenomics-algo` | Generalized Bayes multi-state Bennett acceptance ratio |
| **Speculative Parallel-in-Time HMC** | `numenomics-gpu` | Parallel-in-time speculative leapfrog verification over batch evaluators (plus standalone Vulkan Gaussian compute kernels under `--features vulkan`) |
| **Spatial-JIT Krylov–Magnus** | `numenomics-gpu` | Exponential-integrator Hamiltonian dynamics over HVP evaluators with mixed-precision draft verification |
| **HZ-PSIS, Rank-$\hat{R}$, Bulk/Tail ESS** | `numenomics-diag` | Pareto-smoothed importance sampling tail index & finite-sample chain diagnostics |

---

## Workspace Layout

- `crates/numenomics-core` — Oracle traits (`DensityOracle`, `SyncOracle`, `SimulatorOracle`), bound plan validation (`PreparedRun` / `PreparedParallelRun`), `Philox-4x32-10` RNG, result types, and sealed pure-Rust certificate verifiers (`numenomics-core::cert`).
- `crates/numenomics-diag` — Empirical convergence and tail diagnostics (`HzPsis`, rank-normalized split-$\hat{R}$, bulk/tail ESS).
- `crates/numenomics-algo` — Native Rayon-parallel CPU inference algorithms (`default = ["parallel"]`; opt-out with `default-features = false` for `wasm32`).
- `crates/numenomics-gpu` — Vendor-neutral Vulkan (`wgpu` + `SHADER_F64`) compute kernels with automatic CPU fallback.
- `crates/numenomics-stan` — BridgeStan C ABI adapter + process-isolated `numenomics-stan-worker` for non-thread-safe Stan libraries.
- `crates/numenomics-engine` — Unified native Rust facade.
- `bindings/` — Language bindings for Python (`numenomics-py`), R (`numenomics-r`), C/Julia (`numenomics-ffi`, `julia/Numenomics.jl`), and WebAssembly (`numenomics-wasm`).

---

## Build & Test

```bash
# Full native workspace (parallel + SIMD enabled by default)
cargo test --workspace

# Single-threaded / WASM-compatible algorithm build
cargo test -p numenomics-algo --no-default-features
cargo check -p numenomics-wasm --target wasm32-unknown-unknown

# Vulkan GPU backend
cargo test -p numenomics-gpu --features vulkan
```

See [ARCHITECTURE.md](ARCHITECTURE.md), [GLOSSARY.md](GLOSSARY.md), and [docs/adr/](docs/adr/) for design internals and ADRs.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).

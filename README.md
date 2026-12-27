# Numenomics

<img align="right" src="assets/branding/numenomics-logo.webp" alt="Hand-painted Numenomics logo of a snail pulling a plow under the Big Dipper" width="160" height="160">

Numenomics is a Rust library for Bayesian posterior inference, with bindings for Python, R, Julia, C, BridgeStan, Vulkan GPUs, and WebAssembly.

- **Flagship sampler:** **Cascade** (`numenomics_engine::cascade`, currently v0.8) adapts to computational budgets and model geometry, with versioned submodules (`cascade::v02`–`cascade::v06`) kept for reproducibility. See [docs/CASCADE.md](docs/CASCADE.md) for version details and extended examples.
- **Ecosystem:** [numenomics.com](https://numenomics.com) · [APIN benchmarks](https://apin.numenomics.com) · [Inference Atlas](https://atlas.numenomics.com) · [Research papers](https://papers.numenomics.com) · [Mechanized proofs (`pudding`)](https://github.com/Numenomics/pudding)

The logo was painted by my [lovely mom](https://www.artandfun.net/).

<br clear="right">

## Quickstart by language

### Rust

```rust
use numenomics_engine::core::golden::StandardNormal;
use numenomics_engine::{ExecutionDevice, NutsConfig, NutsPlan, run_nuts_plan_parallel};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let oracle = StandardNormal::new(8);
    let prepared = NutsPlan::new(4, 250, 500, 42).prepare_parallel(&oracle, &ExecutionDevice::cpu())?;
    let _result = run_nuts_plan_parallel(prepared, &NutsConfig::default())?;
    Ok(())
}
```

For custom log-density oracles, Cascade (`run_cascade_v06` / `run_cascade_v06_with_model`), simulation-based inference (`Prism`, `DeFinettiEpistemicPFN`), and specialized samplers, see [docs/CASCADE.md](docs/CASCADE.md) and [`crates/numenomics-engine/examples/`](crates/numenomics-engine/examples/).

### Python

Build the PyO3 extension with `cd bindings/numenomics-py && maturin develop --release`:

```python
import numenomics

res = numenomics.run_stan_nuts("model_model.so", data_json="data.json", n_chains=4, n_draws=1000)
funnel = numenomics.run_nuts_golden("neals_funnel", dim=10, n_chains=4, n_draws=1000, seed=42)
```

### R

Install the R package from source (`R CMD INSTALL bindings/numenomics-r`, requires Cargo / `rustc >= 1.101`). Results convert directly to `posterior::draws_array`:

```r
# Latest Cascade sampler on a BridgeStan-compiled model (returns constrained draws + lp__)
res <- numenomics::numenomics_sample_stan_cascade(
  "model_model.so", data_json = "data.json", n_chains = 4L, draws_per_chain = 1000L, cores = 4L
)
posterior::summarise_draws(res$draws)
```

To fit `brms` models with Cascade (requires `brms`, `rstan`, and [`bridgestan`](https://roualdes.github.io/bridgestan/R)):

```r
fit <- numenomics::brm_cascade(
  y ~ x + (1 | group),
  data = my_data,
  chains = 4L,
  iter = 2000L,
  cores = 4L
)
summary(fit)
brms::pp_check(fit)
```

For a model from `numenomics_compile_stan()`, and so for `brm_cascade()`, Cascade also reads the Stan program with the `stanc` that BridgeStan installs and samples on its own compiled density once that agrees with the shared library. `whitebox = FALSE` turns this off; `diagnostics$compiled_density_active` and `diagnostics$notes` say what a run used.

For NUTS on BridgeStan models, `numenomics::numenomics_sample_stan()` is also available.

### Julia & C ABI

Build `libnumenomics_ffi` (`cargo build --release -p numenomics-ffi`; header at [`bindings/numenomics-ffi/include/numenomics.h`](bindings/numenomics-ffi/include/numenomics.h)):

```julia
include("bindings/julia/src/Numenomics.jl")
using .Numenomics

oracle = register_logdensity_oracle(model) # any LogDensityProblems.jl model
res = run_nuts(oracle; n_chains=4, n_warmup=250, n_draws=500, seed=42)
draws = draws_view(res)
```

### BridgeStan (Rust)

For non-`STAN_THREADS` models, build `cargo build --release -p numenomics-stan --bin numenomics-stan-worker` and point `NUMENOMICS_STAN_WORKER` to the binary:

```rust
let oracle = BridgeStanOracle::open(BridgeStanConfig::new("model_model.so").with_data_json(data))?;
let prepared = NutsPlan::new(4, 250, 500, 42).prepare_parallel(&oracle, &ExecutionDevice::cpu())?;
let result = run_nuts_plan_parallel(prepared, &NutsConfig::default())?;
```

## Workspace crates

| Crate | Role |
| :--- | :--- |
| [`numenomics-engine`](crates/numenomics-engine/src/lib.rs) | Top-level Rust facade, versioned `cascade` module, `numenomics-worker` binary, and runnable examples |
| [`numenomics-vnext`](crates/numenomics-vnext/src/lib.rs) | Cascade v0.8 (`cascade::v06`, default), Cascade v0.5 (`cascade`), and Cascade v0.3 (`tce`, structural dispatcher, `StateGraph` MBAR) |
| [`numenomics-algo`](crates/numenomics-algo/src/lib.rs) | NUTS, MAMS, Jet-Sheaf Atlas, Polished INLA, Coalescence HMC, Compiler-Reparam HMC, CROWN-OS\*, Stein-SOS, Aegis-ABI, GenBayes, Bayes-AFL, Lévy-Curl, and Cascade v0.2 |
| [`cascade-next`](crates/cascade-next/src/lib.rs) | Cascade v0.4 frozen-transport and conditional-shell kernels |
| [`numenomics-sbi`](crates/numenomics-sbi/src/lib.rs) | `Prism` simulation-based posterior estimation and `DeFinettiEpistemicPFN` joint predictive networks |
| [`numenomics-cert-pdmp`](crates/numenomics-cert-pdmp/src/lib.rs) | Certified bounds and piecewise deterministic Markov process samplers |
| [`numenomics-ir`](crates/numenomics-ir/src/lib.rs) | Factor-graph intermediate representation and exact structural reductions |
| [`numenomics-gpu`](crates/numenomics-gpu/src/lib.rs) | Vulkan (`wgpu` + `SHADER_F64`) compute kernels, Spatial-JIT Krylov–Magnus, Speculative HMC, and batched SoA ROW-MHMC |
| [`numenomics-stan`](crates/numenomics-stan/src/lib.rs) | BridgeStan C ABI loader and process-isolated worker pool |
| [`numenomics-diag`](crates/numenomics-diag/src/lib.rs) | HZ-PSIS, rank-normalized split-$\hat{R}$, and bulk/tail ESS |
| [`numenomics-core`](crates/numenomics-core/src/lib.rs) | Oracle traits, run plans, `Philox-4x32-10` RNG, result types, and pure-Rust certificate verifiers |
| [`numenomics-kernels`](crates/numenomics-kernels/README.md) | `#![no_std]` discrete and bit-level primitives with colocated `cargo-anneal` MIR proofs (`proofs/`) |
| [`bindings/`](bindings/) | Python (`numenomics-py`), R (`numenomics-r`, with Cascade and `brms` support), C/Julia (`numenomics-ffi`, `julia/`), and WebAssembly (`numenomics-wasm`) |

## Build and test

```bash
cargo test --workspace
cargo test -p numenomics-algo --no-default-features
cargo check -p numenomics-wasm --target wasm32-unknown-unknown
cargo test -p numenomics-gpu --features vulkan
cargo +nightly miri test -p numenomics-kernels
bash crates/numenomics-kernels/proofs/verify.sh
```

**Cargo build profiles:** `--release` uses parallel incremental compilation (`lto = "off"`, `codegen-units = 16`, `incremental = true`) for fast local iteration. Use `--profile dist` (`cargo build --profile dist`) for final distribution and official bake-off binaries (`lto = "thin"`, `codegen-units = 1`).

## License

Licensed under the [Apache License, Version 2.0](LICENSE).

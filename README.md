# Numenomics

Numenomics is a Rust library for Bayesian inference. **Cascade** uses the model representation and a computational budget to choose how to estimate posterior quantities. It can return partial results when it cannot meet the requested conditions.

- For Numenomics v0.5.1, start with [`SotaPlan`](crates/numenomics-vnext/src/sota/plan.rs). For Cascade v0.2–v0.3, see [the Rust entry points and result types](docs/CASCADE.md).
- For the archived single-driver coordinate experiments (`001`–`018`), read [the vNext experiment notes](docs/CASCADE-NEXT.md).
- To run a particular sampler directly, use the NUTS examples below.
- Compare sampler results on [numenomics-eval](https://eval.numenomics.com) and the [apin community benchmark](https://apin.numenomics.com). The [Inference Atlas](https://atlas.numenomics.com) illustrates how samplers move in two dimensions.

## Rust Quickstart

Add `numenomics-engine` to your `Cargo.toml`.

### 1. Multi-chain NUTS on a built-in target

```rust
use numenomics_engine::core::golden::StandardNormal;
use numenomics_engine::{
    ExecutionDevice, NutsConfig, NutsPlan, ResultPayload, run_nuts_plan_parallel,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let oracle = StandardNormal::new(8);
    let plan = NutsPlan::new(4, 250, 500, 42);
    let prepared = plan.prepare_parallel(&oracle, &ExecutionDevice::cpu())?;
    let result = run_nuts_plan_parallel(prepared, &NutsConfig::default())?;

    if let ResultPayload::ChainDraws { data, diagnostics } = result.payload() {
        println!(
            "chains={}, draws={}, max_rhat={:.4}, divergent={}",
            data.n_chains(),
            data.n_draws(),
            diagnostics.split_rank_rhat.iter().copied().fold(0.0_f64, f64::max),
            diagnostics.n_divergent,
        );
    }
    Ok(())
}
```

### 2. Custom `SyncOracle` (2D Bayesian linear regression)

Implement `LocalOracle`, `DensityOracle`, `SyncOracle`, `DensityEvaluator`, and `GradEvaluator` to sample your own model in parallel and inspect posterior means, split-$\hat{R}$, and bulk/tail ESS. See the full runnable example at [crates/numenomics-engine/examples/nuts_custom_oracle.rs](crates/numenomics-engine/examples/nuts_custom_oracle.rs):

```rust
use std::sync::Arc;
use numenomics_engine::core::oracle::{DensitySemantics, DerivativeSource, OracleKind};
use numenomics_engine::{
    CapabilitySet, DensityEvaluator, DensityOracle, EvalOutcome, ExecutionAffinity,
    ExecutionDevice, GradEvaluator, LocalOracle, NutsConfig, NutsPlan, OracleDescriptor,
    OracleError, ResultPayload, SyncOracle, run_nuts_plan_parallel,
};

#[derive(Clone, Debug)]
struct BayesianLinearRegression {
    data: Arc<[(f64, f64)]>,
    sigma: f64,
    prior_sd: f64,
}

// Implement `LocalOracle`, `DensityOracle`, `SyncOracle` on `BayesianLinearRegression`,
// and `DensityEvaluator` + `GradEvaluator` on `RegressionEvaluator`.

let plan = NutsPlan::new(4, 200, 400, 42);
let prepared = plan.prepare_parallel(&oracle, &ExecutionDevice::cpu())?;
let result = run_nuts_plan_parallel(prepared, &NutsConfig::default())?;

if let ResultPayload::ChainDraws { data, diagnostics } = result.payload() {
    for (p, name) in data.param_names().iter().enumerate() {
        println!(
            "{name}: rhat={:.4}, ess_bulk={:.1}, ess_tail={:.1}",
            diagnostics.split_rank_rhat[p],
            diagnostics.ess_bulk[p],
            diagnostics.ess_tail[p],
        );
    }
}
```

Run it directly:

```bash
cargo run -p numenomics-engine --example nuts_custom_oracle
```

### 3. Alternative inference algorithms

`numenomics-engine` exposes Jet-Sheaf Atlas, Polished Black-Box INLA, Coalescence Unbiased HMC, Importance Sampling (with HZ-PSIS), and CROWN-OS\* certified bounds under the same `InferencePlan` gate. See [crates/numenomics-engine/examples/algorithms_tour.rs](crates/numenomics-engine/examples/algorithms_tour.rs):

```rust
use numenomics_engine::core::golden::CorrelatedGaussian;
use numenomics_engine::{
    CoalescenceConfig, ExecutionDevice, ImportanceConfig, InferencePlan, JetSheafConfig,
    PolishedInlaConfig, ProposalDist, run_coalescence_parallel, run_importance_parallel,
    run_jet_sheaf_fd_fallback_parallel, run_polished_inla_parallel,
};

let oracle = CorrelatedGaussian::bivariate([0.0, 0.0], 0.7)?;
let device = ExecutionDevice::cpu();

// Importance Sampling + HZ-PSIS
let is_res = run_importance_parallel(
    InferencePlan::weighted_importance(1024, 42).prepare_parallel(&oracle, &device)?,
    &ImportanceConfig::new(ProposalDist::isotropic_student_t(2, 1.5, 5.0)),
)?;

// Jet-Sheaf Atlas (local Taylor charts + spherical rays)
let js_res = run_jet_sheaf_fd_fallback_parallel(
    InferencePlan::weighted_importance(512, 42).prepare_parallel(&oracle, &device)?,
    &JetSheafConfig::default(),
)?;

// Polished Black-Box INLA
let inla_res = run_polished_inla_parallel(
    InferencePlan::weighted_importance(512, 42).prepare_parallel(&oracle, &device)?,
    &PolishedInlaConfig::default(),
)?;

// Coalescence Unbiased HMC (coupled chains for E[theta_0 * theta_1])
let coal_res = run_coalescence_parallel(
    InferencePlan::nuts(1, 0, 16, 42).prepare_parallel(&oracle, &device)?,
    &CoalescenceConfig::default(),
    |theta| theta[0] * theta[1],
)?;
```

For certified box-domain bounds and exact i.i.d. rejection draws, use `run_crown_os(&spec, &CrownOsConfig::default())` from `numenomics_engine::algo::crown_os`.

Run the tour:

```bash
cargo run -p numenomics-engine --example algorithms_tour
```

---

## Stan (via BridgeStan)

Load any BridgeStan 2.9+ compiled shared library (`.so` / `.dylib` / `.dll`). Non-`STAN_THREADS` libraries automatically isolate evaluations in a `numenomics-stan-worker` process pool. First build the worker helper binary and either place it on `PATH` or point `NUMENOMICS_STAN_WORKER` to it:

```bash
cargo build --release -p numenomics-stan --bin numenomics-stan-worker
export NUMENOMICS_STAN_WORKER="$PWD/target/release/numenomics-stan-worker"
```

**Rust:**

```rust
use numenomics_engine::{
    BridgeStanConfig, BridgeStanOracle, ExecutionDevice, NutsConfig, NutsPlan,
    run_nuts_plan_parallel,
};

let config = BridgeStanConfig::new("path/to/model_model.so")
    .with_data_json(r#"{"N": 10, "y": [0, 1, 0, 0, 1, 0, 0, 0, 0, 1]}"#);
let oracle = BridgeStanOracle::open(config)?;
let prepared = NutsPlan::new(4, 250, 500, 42).prepare_parallel(&oracle, &ExecutionDevice::cpu())?;
let result = run_nuts_plan_parallel(prepared, &NutsConfig::default())?;
```

**Python:**

```python
import numenomics

res = numenomics.run_stan_nuts(
    "path/to/model_model.so",
    data_json="data.json",
    n_chains=4,
    n_warmup=250,
    n_draws=500,
    seed=42,
)
```

---

## Python

Build and install the PyO3 extension:

```bash
cd bindings/numenomics-py && maturin develop --release
```

```python
import numenomics

# Sample a BridgeStan-compiled Stan model
stan_res = numenomics.run_stan_nuts("path/to/model_model.so", data_json="data.json", n_chains=4, n_draws=1000)

# Or run directly on built-in benchmark targets
nuts_res = numenomics.run_nuts_golden("neals_funnel", dim=10, n_chains=4, n_draws=1000, seed=42)
sheaf_res = numenomics.run_jet_sheaf_golden("standard_normal", dim=4, n_particles=1024, seed=42)
```

Exported NumPy arrays are zero-copy read-only views (`WRITEABLE = False`).

---

## R

Results convert directly to `posterior::draws_array`:

```r
# Built-in target
res <- numenomics::numenomics_sample_golden("standard_normal", dim = 8L, n_chains = 4L, n_draws = 1000L)
posterior::summarise_draws(res$draws)

# BridgeStan-compiled Stan model
stan_res <- numenomics::numenomics_sample_stan(
  "path/to/model_model.so",
  data_json = "data.json",
  n_chains = 4L,
  n_warmup = 250L,
  n_draws = 1000L,
  seed = 42
)
posterior::summarise_draws(stan_res$draws)
```

---

## Julia & C ABI

Build `libnumenomics_ffi` (`cargo build --release -p numenomics-ffi`; C header at [bindings/numenomics-ffi/include/numenomics.h](bindings/numenomics-ffi/include/numenomics.h)) and load [bindings/julia/src/Numenomics.jl](bindings/julia/src/Numenomics.jl):

```julia
include("bindings/julia/src/Numenomics.jl")
using .Numenomics

# Wrap any LogDensityProblems.jl-compatible model
oracle = register_logdensity_oracle(model)
res = run_nuts(oracle; n_chains=4, n_warmup=250, n_draws=500, seed=42)

# Zero-copy read-only [n_draws, n_chains, n_params] view (or copy_draws(view) for a mutable Array)
draws = draws_view(res)
diag = diagnostics_dict(res)
```

---

## Vulkan GPU & WebAssembly

GPU kernels target Vulkan via `wgpu` (`SHADER_F64` + `vulkan-portability` for macOS MoltenVK) across NVIDIA, AMD, Intel, and Apple hardware:

```bash
cargo test -p numenomics-gpu --features vulkan
```

Pure-math crates (`numenomics-core`, `numenomics-diag`, and `numenomics-algo` with `--no-default-features`) compile to `wasm32-unknown-unknown`:

```bash
cargo check -p numenomics-wasm --target wasm32-unknown-unknown
```

---

## Composed SOTA Engine (`v0.5.1`), GPU SoA Kernel & Unified Worker

The two-phase budget-adaptive posterior engine lives in `numenomics_vnext::sota` (`crates/numenomics-vnext/src/sota/`). Call `run_sota(target, &cfg)` to fit and execute in one call, `run_sota_with_plan(target, &cfg)` to fit, execute, and retain the frozen `SotaPlan` alongside `SotaRunOutput` for inspection, or `fit_sota_plan` to run only the planning phase (`SotaRunConfig`, rotation-equivariant `discover_conditional_subspace`, 2D/pulled-back fiber multi-driver CGTT certification, split-harmonic ROW-MHMC, WALNUTS-NUTS, and the EMST-connected multi-chart $C^2$ radial-tail DEO residual bridge).

The batched lockstep GPU SoA ROW-MHMC kernel lives in `numenomics_gpu::vnext_soa` (`crates/numenomics-gpu/src/vnext_soa.rs`): `RowMhmcSoaConfig` and `run_row_mhmc_soa_batched` over `BatchedSoaTarget`. The top-level `numenomics_engine` facade also re-exports `infer_vnext`, `infer_vnext_sbi`, `infer_vnext_fast_approx`, and the legacy v0.2 `run_cascade_parallel`.

One unified worker binary (`numenomics-worker`) serves `apin` Broker v1/v2, BridgeStan C-ABI (`libapin_meter.so`), and `shell-audit` modes:

```bash
cargo build --release -p numenomics-engine --bin numenomics-worker
./target/release/numenomics-worker shell-audit <affine|shell|cloud> <seed> <dim>
./target/release/numenomics-worker --broker-fd <fd> --dim <dim> [--arm <arm>] [--config <path.json>] [--scalar-gradients]
./target/release/numenomics-worker --bridgestan-so <path.so> [--data <data.json>] --max-draws <N> --max-evals <B> [--max-seconds <S>] [--seed <u64>] [--n-chains <C>] [--threads <k>] --out <out_v2.bin>
```

---

## Algorithms & Diagnostics

| Algorithm / Module | Crate | Purpose |
| :--- | :--- | :--- |
| **Multi-Chain NUTS** | `numenomics-algo` | Adaptive Hamiltonian Monte Carlo with step-size & mass-matrix adaptation |
| **Jet-Sheaf Atlas** | `numenomics-algo` | Partition-of-unity local charts with 4th-order Taylor jets & radial Student-$t$ proposals |
| **Spatial-JIT Krylov–Magnus** | `numenomics-gpu` | Exponential-integrator Hamiltonian dynamics over HVP evaluators |
| **Bayes-AFL** | `numenomics-algo` | Coverage-guided pushforward diffeomorphism fuzzer & `ddmin` shrinker for Bayesian samplers |
| **Lévy-Curl Transport** | `numenomics-algo` | Annealed heavy-tailed $\alpha$-stable transport with divergence-free curl gauge |
| **CROWN-OS\* Certified Sampler** | `numenomics-algo` + `core::cert` | Adaptive branch-and-bound exact i.i.d. sampling with verified evidence bounds |
| **FEP Model Graph** | `numenomics-algo` | Multi-model free-energy perturbation evidence graph |
| **Compiler-Pass Reparameterization** | `numenomics-algo` | White-box DAG funnel/ridge detection & invertible triangular flattening for HMC/NUTS |
| **Polished Black-Box INLA** | `numenomics-algo` | Laplace/Schur approximation with importance & IMH polishing |
| **Stein-SOS Certificates** | `numenomics-algo` + `core::cert` | Dyadic certificate verification for expectation bounds |
| **Coalescence Unbiased HMC** | `numenomics-algo` | Coupled $L$-lag HMC + reflection-maximal MALA with Glynn–Rhee unbiased estimation |
| **Speculative Parallel-in-Time HMC** | `numenomics-gpu` | Parallel-in-time speculative leapfrog verification + Vulkan compute kernels |
| **Aegis-ABI** | `numenomics-algo` | Prior-disentangled amortized inference, local certification, self-healing calibration & Hodge model comparison |
| **Single-Pass GenBayes MBAR** | `numenomics-algo` | Generalized Bayes multi-state Bennett acceptance ratio |
| **Prism** | `numenomics-sbi` | Learn a parameter posterior from simulations, stack density estimators and calibrate intervals |
| **DeFinettiEpistemicPFN** | `numenomics-sbi` | Predict joint response blocks with context-only model discovery, dyadic scoring and a continuous process law |
| **HZ-PSIS, Rank-$\hat{R}$, Bulk/Tail ESS** | `numenomics-diag` | Pareto-smoothed importance sampling tail index & finite-sample chain diagnostics |

### Joint prediction and simulation-based inference

Use [`DeFinettiEpistemicPFN`](crates/numenomics-sbi/src/pfn.rs) to predict responses at new sites. A frozen model conditions once on observed features and outcomes. Set `VisibleSpec::auto_discover` to `Some(true)` to average linear, Gaussian process, Student-t and eligible AR(1) models by context evidence. Reordering or dropping queries leaves the remaining predictions unchanged.

```rust
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_sbi::{DeFinettiEpistemicPFN, PfnConfig, pfn::synthetic};

let mut rng = Substream::new(42, PhaseDomain::Pilot, 0, 0);
let model = DeFinettiEpistemicPFN::new(PfnConfig::default(), &mut rng)?.freeze()?;
let task = synthetic::nig(3);
let fitted = model.condition(&task.context, &task.spec)?;
let joint = fitted.predict(&task.queries)?;
let tickets = joint.table();
let process = joint.continuous_law();
```

The dyadic head samples and scores a shared state and conditional response cells using $2^{24}$ tickets per row. For continuous responses, analytic and learned modes also expose a joint mixture of Gaussian and Student-t processes. Shared factors retain cross-site dependence, and latent predictions omit observation noise. The MIR/Lean proof boundary covers the [discrete scalar kernels](crates/numenomics-sbi/src/pfn_kernels.rs). It excludes floating-point fitting, model selection and the continuous mixture.

Build the JSON Lines worker and check its `numenomics.pfn_worker.v2` handshake with

```bash
cargo build --release -p numenomics-sbi --example pfn_worker
echo '{"cmd":"ping"}' | ./target/release/examples/pfn_worker
```

For parameter inference from simulations, [`Prism::fit_dense`](crates/numenomics-sbi/src/prism/portfolio.rs) fits a posterior from paired observation and parameter arrays. Call `artifact.condition_dense(&observed)?` to score or sample parameters for a new observation. Use `Prism::fit_ragged` for variable-length observations.

## Workspace Crates

- [`numenomics-vnext`](crates/numenomics-vnext/src/lib.rs) implements `SotaPlan` v0.5.1 and Cascade v0.3 (`TCE`). The older `numenomics-algo::cascade` remains a v0.2 benchmark baseline.
- [`cascade-next`](crates/cascade-next/src/lib.rs) preserves the archived rounds `001`–`018` research prototypes for replay; no production binding calls it.
- [`numenomics-ir`](crates/numenomics-ir/src/lib.rs) represents model structure and compiles reduced problems.
- [`numenomics-cert-pdmp`](crates/numenomics-cert-pdmp/src/lib.rs) implements certified bounds and piecewise deterministic samplers.
- [`numenomics-sbi`](crates/numenomics-sbi/src/lib.rs) provides Prism for simulation-based posterior estimation, DeFinettiEpistemicPFN for joint prediction, CAP block proposals, TailFlow-SBI, LC2ST diagnostics and split-conformal calibration.
- `crates/numenomics-core` — Oracle traits (`DensityOracle`, `SyncOracle`, `SimulatorOracle`), plan validation (`PreparedRun` / `PreparedParallelRun`), `Philox-4x32-10` RNG, result types, and pure-Rust certificate verifiers (`numenomics-core::cert`).
- `crates/numenomics-diag` — Empirical convergence and tail diagnostics (`HzPsis`, rank-normalized split-$\hat{R}$, bulk/tail ESS).
- `crates/numenomics-algo` — Native Rayon-parallel CPU inference algorithms (`default = ["parallel"]`; opt-out with `--no-default-features` for `wasm32`).
- `crates/numenomics-gpu` — Vulkan (`wgpu` + `SHADER_F64`) compute kernels with automatic CPU fallback.
- `crates/numenomics-stan` — BridgeStan C ABI adapter + process-isolated `numenomics-stan-worker`.
- `crates/numenomics-engine` — Unified native Rust facade and runnable examples.
- `bindings/` — Language bindings for Python (`numenomics-py`), R (`numenomics-r`), C/Julia (`numenomics-ffi`, `julia/Numenomics.jl`), and WebAssembly (`numenomics-wasm`).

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

## License

Licensed under the [Apache License, Version 2.0](LICENSE).

# Numenomics

<img align="right" src="assets/branding/numenomics-logo.webp" alt="Hand-painted Numenomics logo of a snail pulling a plow under the Big Dipper" width="160" height="160">

Numenomics is a Rust probabilistic programming language (**Numenomics PPL**, `.num`) and Bayesian posterior inference engine (**Cascade**), with prebuilt packages for **Python** (PyPI), **R** (R-universe), and **CLI / LSP / C ABI** (GitHub Releases), plus bindings for Julia, BridgeStan, Vulkan GPUs, and WebAssembly.

- **Numenomics PPL (`.num`):** Structure-preserving declarative modeling with **62 built-in distributions** (with `62/62` `<dist>_rng` samplers & Stan `generated quantities` → `emit`), 13 typed supports (`positive_ordered`, `chol_cov`, `spd`, `unit_vector`, etc.), 16 linear-algebra ops + `kron`, certificate-checked graph rewrites (Pass 1 FP stabilization, Pass 3 HMM, Pass 4 `LogQuad`/dense & Kronecker GPs/dynamic sparse blocks/non-Gaussian conjugacy, Pass 5 Thin-QR/Helmert collapse/standalone zero-mean elimination/partial centering), fast inference modes (`optimize`, `laplace`, `pathfinder`), tabular inputs (CSV/TSV/Parquet, pandas/Polars/Arrow, `data.frame`/`tibble`, `Tables.jl`), `plan`/`--plan-json` and `--ablate-pass`, an independent Reference Interpreter (`audit` / `bisect`), Stan/PyMC/NumPyro/Turing/`brms` importers, `numenomics` CLI/MCP server, and `numenomics-lsp`. See [docs/rosetta-stone.md](docs/rosetta-stone.md) and [docs/llms.txt](docs/llms.txt).
- **Flagship sampler:** **Cascade** (`numenomics_engine::cascade`) adapts to computational budgets and model geometry, combining Layer-1 Adaptive-WALNUTS + `FrozenStudentImh` + `ESS+ASIS` for uncollapsed GPs with Layer-2 always-on white-box `ModelGraph` structural passes and compiled densities. See [docs/CASCADE.md](docs/CASCADE.md) for architecture details and extended examples.
- **Ecosystem:** [numenomics.com](https://numenomics.com) · [Docs](https://numenomics.com/docs/) · [PyPI](https://pypi.org/project/numenomics/) · [R-universe](https://numenomics.r-universe.dev) · [APIN benchmarks](https://apin.numenomics.com) · [Inference Atlas](https://atlas.numenomics.com) · [Research papers](https://papers.numenomics.com) · [Mechanized proofs (`pudding`)](https://github.com/Numenomics/pudding)

The logo was painted by my [lovely mom](https://www.artandfun.net/).

<br clear="right">

## Quickstart by language

### Python

Install prebuilt universal `cp310-abi3` wheels (Python 3.10+, zero C++ toolchain) from [PyPI](https://pypi.org/project/numenomics/):

```bash
pip install numenomics
# Optional ArviZ integration:
pip install "numenomics[arviz]"
```

Or build from source with `cd bindings/numenomics-py && maturin develop --release`.

#### Declarative Numenomics PPL

```python
import numenomics as nm

with nm.model("schools") as m:
    G = m.dim_set("G")
    N = m.dim_set("N")
    g = m.data("g", nm.Index(G)[N])
    y = m.data("y", nm.Real[N])

    mu = m.rv("mu", nm.Normal(0, 5))
    tau = m.rv("tau", nm.HalfNormal(5), support=nm.Positive)
    sigma = m.rv("sigma", nm.Exponential(1), support=nm.Positive)
    with m.plate("j", G) as j:
        a = m.rv("a", nm.Normal(mu, tau), index=j)
    with m.plate("i", N) as i:
        m.observe(y[i], nm.Normal(a[g[i]], sigma))

data = {"dims": {"G": 2, "N": 4}, "g": [0, 0, 1, 1], "y": [1.0, 1.2, 2.0, 2.1]}
print(m.explain(data))
fit = m.sample(data, chains=4, warmup=200, draws=500, seed=42)
```

PyMC, NumPyro, and Stan models can also be translated directly to `.num` via `nm.from_pymc(...)`, `nm.from_numpyro(...)`, and `nm.import_stan(...)`. Tabular data frames (`pandas`, `polars`, `pyarrow`) can be passed directly to `m.sample(...)`, `m.explain(...)`, `nm.optimize_num(...)`, `nm.laplace_num(...)`, and `nm.pathfinder_num(...)`.

#### Direct Sampling & BridgeStan

```python
import numenomics

res = numenomics.run_stan_nuts("model_model.so", data_json="data.json", n_chains=4, n_draws=1000)
funnel = numenomics.run_nuts_golden("neals_funnel", dim=10, n_chains=4, n_draws=1000, seed=42)
```

### R

Install prebuilt binaries from [Numenomics R-universe](https://numenomics.r-universe.dev) (no local Rust or C++ toolchain required on macOS/Windows/Ubuntu):

```r
install.packages(
  "numenomics",
  repos = c("https://numenomics.r-universe.dev", "https://cloud.r-project.org")
)
```

Or install from a local checkout (`R CMD INSTALL bindings/numenomics-r`, requires Cargo / `rustc >= 1.101`; use `python3 scripts/stage_r_package.py --out /tmp/numenomics-r` to stage a standalone source tarball).

#### Declarative Numenomics PPL

```r
library(numenomics)

schools <- model({
  G <- dim_set()
  N <- dim_set()
  g[N] <- data(index(G))
  y[N] <- data(real())
  mu ~ normal(0, 5)
  tau: positive ~ half_normal(5)
  sigma: positive ~ exponential(1)
  for (j in G) { a[j] ~ normal(mu, tau) }
  for (i in N) { observe(y[i] ~ normal(a[g[i]], sigma)) }
}, name = "schools")

dat <- list(dims = list(G = 2L, N = 4L), g = c(0L, 0L, 1L, 1L), y = c(1.0, 1.2, 2.0, 2.1))
explain_num(schools, dat)
fit <- sample_num(schools, dat, chains = 4L, warmup = 200L, draws = 500L)
loo_num(fit, dat)
```

Stan and `brms` models can also be imported into `.num` via `import_stan()` and `brms_to_num()`. `data.frame` / `tibble` inputs work directly with `sample_num()`, `explain_num()`, `optimize_num()`, `laplace_num()`, and `pathfinder_num()`.

#### BridgeStan & `brms` with Cascade

Results convert directly to `posterior::draws_array`:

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

### CLI, LSP & MCP

Download prebuilt archives (`numenomics`, `numenomics-lsp`, `numenomics-worker`, `numenomics-stan-worker`, `libnumenomics_ffi`, `include/numenomics.h`, and `include/numenomics_ppl.h`) for Linux (`x86_64`, `aarch64`), macOS (`arm64`), and Windows (`x86_64`) from [GitHub Releases](https://github.com/Numenomics/numenomics/releases) (tagged releases or the rolling `nightly` pre-release), or build from source:

```bash
# Build release binaries from source
cargo build --profile dist -p numenomics-cli --bin numenomics -p numenomics-lsp --bin numenomics-lsp

# Core CLI workflow (`--data` / `--newdata` accept JSON, CSV, TSV, or Parquet)
numenomics check model.num
numenomics fmt --check model.num
numenomics explain model.num --data data.json
numenomics plan model.num --data data.json
numenomics optimize model.num --data data.json
numenomics laplace model.num --data data.json --draws 1000
numenomics pathfinder model.num --data data.json --draws 1000
numenomics sample model.num --data data.json --chains 4 --draws 500 --save-fit fit.numfit
numenomics loo fit.numfit --data data.json
numenomics audit model.num --data data.json
numenomics import-stan model.stan -o model.num
numenomics mcp            # JSON-RPC 2.0 stdio MCP server for coding agents
numenomics-lsp            # Stdio LSP server for .num models
```

`crates/numenomics-cli/Cargo.toml` and `crates/numenomics-lsp/Cargo.toml` are published to crates.io and ship `[package.metadata.binstall]` metadata matching the GitHub Release archive layout:

```bash
# Prebuilt binaries via cargo-binstall or source install from crates.io
cargo binstall numenomics-cli numenomics-lsp
cargo install numenomics-cli numenomics-lsp
```

### Rust

Add `numenomics-engine` from [crates.io](https://crates.io/crates/numenomics-engine):

```bash
cargo add numenomics-engine
```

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

For custom log-density oracles, Cascade (`run_cascade` / `run_cascade_with_model`), simulation-based inference (`Prism`, `DeFinettiEpistemicPFN`), and specialized samplers, see [docs/CASCADE.md](docs/CASCADE.md) and [`crates/numenomics-engine/examples/`](crates/numenomics-engine/examples/).

### Julia & C ABI

Install the Julia package directly from GitHub (`subdir="bindings/julia"`), or download `libnumenomics_ffi` + headers from [GitHub Releases](https://github.com/Numenomics/numenomics/releases) / build from source (`cargo build --release -p numenomics-ffi`; C headers at [`bindings/numenomics-ffi/include/numenomics.h`](bindings/numenomics-ffi/include/numenomics.h) and [`bindings/numenomics-ffi/include/numenomics_ppl.h`](bindings/numenomics-ffi/include/numenomics_ppl.h); see [`bindings/julia/README.md`](bindings/julia/README.md)):

```julia
using Pkg
Pkg.add(url="https://github.com/Numenomics/numenomics", subdir="bindings/julia")

using Numenomics

# Native `.num` PPL workflow (full parity with CLI, Python, and R)
fit = sample_num(source, data; chains=4, warmup=200, draws=500, seed=42)
loo = loo_num(fit, data)
cmp = loo_compare_num(Dict("m1" => loo, "m2" => loo2))
ps  = priorsense_num(fit, data; alpha=1.05)
pp  = predict_num(fit, newdata; kind="predict", allow_new_levels=true, seed=42)
sbc = sbc_num(source, data; sims=24, chains=2, warmup=80, draws=80, mode="prior")

# Black-box LogDensityProblems.jl oracle
oracle = register_logdensity_oracle(model)
res = run_nuts(oracle; n_chains=4, n_warmup=250, n_draws=500, seed=42)
draws_arr = draws_view(res)
```

### BridgeStan (Rust)

For non-`STAN_THREADS` models, build `cargo build --release -p numenomics-stan --bin numenomics-stan-worker` and point `NUMENOMICS_STAN_WORKER` to the binary:

```rust
let oracle = BridgeStanOracle::open(BridgeStanConfig::new("model_model.so").with_data_json(data))?;
let prepared = NutsPlan::new(4, 250, 500, 42).prepare_parallel(&oracle, &ExecutionDevice::cpu())?;
let result = run_nuts_plan_parallel(prepared, &NutsConfig::default())?;
```

## Verify It Yourself & Independent Auditability

Key claims, certified rewrites, and benchmark results in Numenomics are backed by public artifacts you can inspect or re-run directly:

- **Methods & Papers ([papers.numenomics.com](https://papers.numenomics.com/)):**
  - [Paper 23 — Cascade](https://papers.numenomics.com/html/23-cascade.html) (structural program analysis, conditional-Gaussian marginalization, and adaptive HMC)
  - [Paper 18 — Split-Reference Evaluation](https://papers.numenomics.com/html/18-split-reference-evaluation.html) (`Bias-ESS`, formal auditing, and adversarial sampler evaluation)
  - [Paper 24 — Methodology Report](https://papers.numenomics.com/html/24-numenomics-methodology-report.html) (proof-first, zero-trust, human-steered verification methodology)
  - [Paper 15 — Cascade Engineering Report](https://papers.numenomics.com/html/15-cascade.html) (budgeted posterior inference and coupled final moves)
  - [Paper 07 — Compiler Reparameterization](https://papers.numenomics.com/html/07-compiler-reparam-hmc.html) (white-box compiler-pass reparameterization and local flattening for HMC)
- **Formal Verification & TCB:**
  - [`pudding/TRUSTED.md`](https://github.com/Numenomics/pudding/blob/main/TRUSTED.md) — explicit Trusted Computing Base for Lean `v4.37.0`, 5,024 combined audited declarations across 6 `*Audit.lean` files (4,900 in `lean/src/` [1,250 comparator-pinned across 45 specs + 3,650] + 124 in `lean/plan/NumenomicsPlan/Audit.lean`), and `--paranoid` multi-kernel replay across 6 independent checkers (`Lean default`, `Lean paranoid`, `lean4lean`, `nanoda`, `con-leche`, `con-ron`)
  - [`crates/numenomics-kernels/README.md`](crates/numenomics-kernels/README.md) — `#![no_std]` primitives verified directly from compiled Rust MIR with `cargo-anneal` (24 proof units across all 16 modules + 29 seeded mutant rejections in [`proofs/verify.sh`](crates/numenomics-kernels/proofs/verify.sh)) and Miri UB / Tree Borrows checks
  - [Compiler Certificates](https://numenomics.com/docs/compiler/certificates/) — Pass 0–6 structural certificates, `numenomics-cert` replay verifier, and zero-shared-kernel Reference Interpreter differential auditing
- **Independent Benchmarks & Parity Receipts:**
  - [Evaluation Dashboard](https://eval.numenomics.com/) (interactive release & sampler comparisons at `eval.numenomics.com`)
  - [APIN Benchmark Suite](https://apin.numenomics.com/) and model-level parity receipts ([`parity_receipts.json`](https://github.com/Numenomics/apin/blob/main/models/num/parity_receipts.json))

### Audit an arbitrary `.stan` model locally

```bash
# 1. Translate Stan to canonical .num (zero C++ / stanc3 required), inspect
#    certified rewrites, verify Bayes factorization against the Reference
#    Interpreter, and spot-check gradients by finite differences:
numenomics import-stan my_model.stan -o my_model.num
numenomics explain my_model.num --data data.json
numenomics audit my_model.num --data data.json --receipt --json

# 2. Run Cascade directly against a BridgeStan-compiled .so oracle:
cargo run --profile dist -p numenomics-engine --bin stan_bench -- \
  --engine cascade --stan-lib my_model_model.so --stan-data data.json \
  --n-chains 4 --n-draws 1000 --seed 42 --json-out cascade_draws.json

# 3a. Probe unconstrained log-density & gradient parity at points in probes.json
#     (JSON array `[[q...], ...]`; exits after emitting the probe report so you can
#     compare against BridgeStan, or use `apin/scripts/check_stan_model.py --stan
#     my_model.stan --data my_data.json` for 1-command automated parity + CmdStan comparison):
cargo run --profile dist -p numenomics-engine --bin num_bench -- \
  --stan-import my_model.stan --data data.json \
  --probe-parity probes.json --json-out parity_probes.json

# 3b. Sample directly with the zero-stanc native importer (without --probe-parity):
cargo run --profile dist -p numenomics-engine --bin num_bench -- \
  --stan-import my_model.stan --data data.json \
  --n-chains 4 --n-draws 1000 --seed 42 --json-out native_draws.json
```

## Workspace crates

| Crate | Role |
| :--- | :--- |
| [`numenomics-cli`](crates/numenomics-cli/src/lib.rs) | Unified CLI & MCP server (`doc`, `check`, `fmt`, `explain`, `plan`, `bench`, `sample`, `optimize`, `laplace`, `pathfinder`, `predict`, `loo`, `loo-compare`, `priorsense`, `sbc`, `audit`, `bisect`, `import-stan`, `mcp`) |
| [`numenomics-lsp`](crates/numenomics-lsp/src/main.rs) | Zero-dependency stdio LSP server for `.num` models (diagnostics with `N30` counterexamples, canonical formatting, elimination/bijector hover) |
| [`numenomics-lower`](crates/numenomics-lower/src/lib.rs) | PPL posterior sampling, `NumFit` persistence, predictions, PSIS-LOO/WAIC, `priorsense`, and SBC |
| [`numenomics-passes`](crates/numenomics-passes/src/lib.rs) | Fixed Pass 0–6 compiler stack: sufficient statistics, certificate-emitting `LogQuad`/`BlockDiag` elimination, bijectors, and `explain()` |
| [`numenomics-cert`](crates/numenomics-cert/src/lib.rs) | Minimal certificate format, verification receipts, and replay verifier (portable to `wasm32`) |
| [`numenomics-ref`](crates/numenomics-ref/src/lib.rs) | Zero-shared-kernel Reference Interpreter for differential Bayes-factorization auditing (portable to `wasm32`) |
| [`numenomics-stan-import`](crates/numenomics-stan-import/src/lib.rs) | Quarantined Stan / `brms` importer lowering supported `.stan` models directly to canonical `.num` (zero C++ required) |
| [`numenomics-syntax`](crates/numenomics-syntax/src/lib.rs) | `.num` lexer, span-preserving parser, canonical formatter, and module/submodel resolver (portable to `wasm32`) |
| [`numenomics-model`](crates/numenomics-model/src/lib.rs) | `ModelGraph` v2 IR, typed supports, dimensions, and stage checks (portable to `wasm32`) |
| [`numenomics-engine`](crates/numenomics-engine/src/lib.rs) | Top-level Rust facade, canonical `cascade` module, `numenomics-worker` binary, and runnable examples |
| [`numenomics-cascade`](crates/numenomics-cascade/src/lib.rs) | Canonical two-layer Cascade posterior inference engine (`Adaptive-WALNUTS`, `FrozenStudentImh`, `ESS+ASIS`, fast modes `optimize`/`laplace`/`pathfinder`, and always-on white-box `ModelGraph` passes) |
| [`numenomics-algo`](crates/numenomics-algo/src/lib.rs) | NUTS, MAMS, importance sampling, and specialized samplers (`default-features = false` portable to `wasm32`) |
| [`numenomics-sbi`](crates/numenomics-sbi/src/lib.rs) | `Prism` simulation-based posterior estimation and `DeFinettiEpistemicPFN` joint predictive networks |
| [`numenomics-ir`](crates/numenomics-ir/src/lib.rs) | Factor-graph intermediate representation and exact structural reductions |
| [`numenomics-gpu`](crates/numenomics-gpu/src/lib.rs) | Vulkan (`wgpu` + `SHADER_F64`) compute kernels, Spatial-JIT Krylov–Magnus, Speculative HMC, and batched SoA ROW-MHMC |
| [`numenomics-stan`](crates/numenomics-stan/src/lib.rs) | BridgeStan C ABI loader and process-isolated worker pool |
| [`numenomics-diag`](crates/numenomics-diag/src/lib.rs) | HZ-PSIS, rank-normalized split-$\hat{R}$, and bulk/tail ESS |
| [`numenomics-core`](crates/numenomics-core/src/lib.rs) | Oracle traits, run plans, `Philox-4x32-10` RNG, result types, and pure-Rust certificate verifiers |
| [`numenomics-kernels`](crates/numenomics-kernels/README.md) | `#![no_std]` discrete and bit-level primitives with colocated `cargo-anneal` MIR proofs (`proofs/`) |
| [`bindings/`](bindings/) | Python (`numenomics-py`, PyPI `cp310-abi3`), R (`numenomics-r`, R-universe, Cascade & `brms`), C/Julia (`numenomics-ffi`, `julia/`), and WebAssembly (`numenomics-wasm`) |

## Releases, nightlies & versioning

- **Unified versioning:** All Cargo (plus internal path dependencies), Julia, Python, R, and WASM manifests stay locked to one version via [`scripts/bump_version.py`](scripts/bump_version.py) (`python3 scripts/bump_version.py --check` runs in CI and release verification; `python3 scripts/bump_version.py bump X.Y.Z` updates all manifests in lockstep).
- **Rolling nightlies:** [`.github/workflows/nightly.yml`](.github/workflows/nightly.yml) builds cross-platform CLI/LSP/FFI archives, universal Python `cp310-abi3` wheels + sdist, and self-contained R source/binary packages daily, publishing to the rolling `nightly` GitHub pre-release (`SHA256SUMS.txt` included) and syncing the `r-universe` branch.
- **Tagged releases (`v*`):** [`.github/workflows/release.yml`](.github/workflows/release.yml) verifies version/tag parity and workspace crates.io packaging (`scripts/publish_crates.py --dry-run`), builds `--profile dist` native archives, publishes Python wheels & sdist to PyPI via OIDC Trusted Publishing (`pypa/gh-action-pypi-publish`), publishes all 19 workspace crates in topological order to crates.io via OIDC Trusted Publishing (`rust-lang/crates-io-auth-action`), publishes the GitHub Release with `SHA256SUMS.txt`, and syncs the `r-universe` branch for [Numenomics/numenomics.r-universe.dev](https://github.com/Numenomics/numenomics.r-universe.dev).
- **Standalone R packaging:** [`scripts/stage_r_package.py`](scripts/stage_r_package.py) stages a self-contained R package tree (bundling only transitive workspace library crates and a generated `src/rust/Cargo.lock`) suitable for standalone `R CMD build`, `R CMD check`, and R-universe.

## Build and test

```bash
cargo test --workspace
cargo test -p numenomics-algo --no-default-features
cargo check -p numenomics-wasm --target wasm32-unknown-unknown
cargo test -p numenomics-gpu --features vulkan
cargo +nightly miri test -p numenomics-kernels
python3 scripts/bump_version.py --check
bash crates/numenomics-kernels/proofs/verify.sh
```

**Cargo build profiles:** `--release` uses parallel incremental compilation (`lto = "off"`, `codegen-units = 16`, `incremental = true`) for fast local iteration. Use `--profile dist` (`cargo build --profile dist`) for final distribution and benchmark binaries (`lto = "fat"`, `codegen-units = 1`, `panic = "unwind"`). For standalone batch CLI and benchmark binaries only (never shared FFI/Python/R libraries or `numenomics mcp`), an opt-in `--profile dist-bin` (`panic = "abort"`) is also provided, alongside the profile-guided optimization pipeline in [`scripts/build_pgo.py`](scripts/build_pgo.py).

## License

Licensed under the [Apache License, Version 2.0](LICENSE).

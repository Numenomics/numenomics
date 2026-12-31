# Numenomics.jl

Julia bindings for Numenomics (`libnumenomics_ffi`), providing full parity with the
CLI, Python, and R Bayesian workflow:

- **Native `.num` PPL workflow**: `check_num`, `explain_num`, `audit_num`,
  `sample_num`, `save_numfit`, `load_numfit`, `import_stan`, `log_density_num`
- **Fast approximate inference modes**: `optimize_num` (L-BFGS MAP / penalized MLE),
  `laplace_num` (Laplace Gaussian approximation at the MAP mode), `pathfinder_num`
  (multi-path Pathfinder with PSIS resampling), plus `sample_num(...; mode=...)`
  (`"cascade"`, `"nuts"`, `"pathfinder"`, `"laplace"`, `"optimize"`)
- **Tabular data inputs (`Tables.jl` / `DataFrames.jl`)**: `prepare_tabular_data`
  and direct table passing to `sample_num`, `explain_num`, `audit_num`, `optimize_num`,
  `laplace_num`, `pathfinder_num`, and `predict_num`
- **Post-fit workflow diagnostics & prediction**:
  - `loo_num` — Hurwitz-Zeta debiased PSIS-LOO-CV and WAIC
  - `loo_compare_num` — paired `elpd_diff` model ranking and Yao et al. (2018) Bayesian stacking weights
  - `priorsense_num` — Kallioinen et al. (2024) power-scaling prior and likelihood sensitivity
  - `predict_num`, `posterior_linpred`, `posterior_epred`, `posterior_predict` — out-of-sample predictive draws (with `allow_new_levels` for unseen `Set`-dim groups)
  - `sbc_num`, `posterior_sbc` — Prior, Primed-Prior, and data-conditioned Posterior Simulation-Based Calibration
- **Julia ecosystem interop**: `from_turing` (`Turing.jl` / `DynamicPPL.jl` sound-or-raise lowering; see [`LOWERING_TURING.md`](LOWERING_TURING.md)), `to_chains` / `MCMCChains.Chains(fit)`, and `register_logdensity_oracle` + `run_cascade` / `run_nuts` (`LogDensityProblems.jl`).

## Installation

Install directly from GitHub while Julia General Registry registration is in progress:

```julia
using Pkg
Pkg.add(url="https://github.com/Numenomics/numenomics", subdir="bindings/julia")
```

Once registered in the Julia General Registry, `Pkg.add("Numenomics")` will install the package and automatically download prebuilt `libnumenomics_ffi` binary artifacts (`Linux x86_64/aarch64`, `macOS aarch64`, `Windows x86_64`) via `Pkg.Artifacts`.

> **Native library requirement:** Fast inference modes (`optimize_num`, `laplace_num`, `pathfinder_num`, `sample_num(...; mode=...)`) and tabular binding helpers require `libnumenomics_ffi >= 0.10.0` (built automatically from this repository or downloaded from GitHub Releases).

### Building `libnumenomics_ffi` from Source

Build the Rust shared library from the repository root (or point `ENV["NUMENOMICS_FFI_LIB"]` / `set_library_path!` to a downloaded binary):

```bash
cargo build --release -p numenomics-ffi
```

Library discovery order:
1. Explicit path set via `set_library_path!(path)`
2. Explicit override `ENV["NUMENOMICS_FFI_LIB"]` (if non-empty and exists)
3. Local Cargo workspace build (`target/dist`, `target/release`, `target/debug`) when running inside a Numenomics git checkout
4. Prebuilt `Pkg.Artifacts` binary (`numenomics_ffi` from `Artifacts.toml`)
5. System dynamic linker fallback (`libnumenomics_ffi` / `numenomics_ffi`)

## Quick Start

```julia
using Numenomics

src = """
model normal_mean[N](y: real[N]) {
    mu: real ~ normal(0, 5)
    sigma: positive ~ half_normal(2)
    plate i in N {
        observe y[i] ~ normal(mu, sigma)
    }
}
"""
src_t = """
model student_mean[N](y: real[N]) {
    mu: real ~ normal(0, 5)
    sigma: positive ~ half_normal(2)
    plate i in N {
        observe y[i] ~ student_t(4, mu, sigma)
    }
}
"""
data = Dict("dims" => Dict("N" => 6), "y" => [2.1, 1.9, 2.4, 1.8, 2.0, 2.2])

# 1. Check, explain, audit, and sample
chk = check_num(src)
exp = explain_num(src, data)
aud = audit_num(src, data)
fit = sample_num(src, data; chains=2, warmup=100, draws=100, seed=42)
fit_t = sample_num(src_t, data; chains=2, warmup=100, draws=100, seed=42)

# 2. Persist or reload `numfit/v1` artifacts
save_numfit(fit, "normal_mean.numfit")
fit2 = load_numfit("normal_mean.numfit")

# 3. PSIS-LOO-CV, model comparison, and Bayesian stacking
loo1 = loo_num(fit, data)
loo2 = loo_num(fit_t, data)
cmp  = loo_compare_num(["normal" => loo1, "student_t" => loo2])

# 4. Prior/likelihood power-scaling sensitivity
ps = priorsense_num(fit, data; alpha=1.05)

# 5. Out-of-sample predictions (`linpred`, `epred`, `predict`)
pred = predict_num(fit, Dict("dims" => Dict("N" => 3)); kind="predict", seed=42)
lin  = posterior_linpred(fit, Dict("dims" => Dict("N" => 3)); seed=42)
ep   = posterior_epred(fit, Dict("dims" => Dict("N" => 3)); seed=42)
pp   = posterior_predict(fit, Dict("dims" => Dict("N" => 3)); seed=42)

# 6. Prior, Primed-Prior, and Posterior SBC
sbc_prior = sbc_num(src, data; sims=4, chains=2, warmup=40, draws=40, seed=42)
sbc_primed = sbc_num(src, data; sims=4, chains=2, warmup=40, draws=40,
                     primed_bounds=Dict("mu" => (-2.0, 2.0)), seed=42)
sbc_post = posterior_sbc(src, data; sims=4, chains=2, warmup=40, draws=40, seed=42)
```

## Fast Inference Modes & `Tables.jl` Inputs

Any `Tables.jl`-compatible table (named tuples of vectors, `DataFrames.DataFrame`, `CSV.File`, `Arrow.Table`, etc.) can be passed directly to `explain_num`, `sample_num`, `optimize_num`, `laplace_num`, `pathfinder_num`, and `predict_num`, or bound explicitly via `prepare_tabular_data`:

```julia
using Numenomics

hier_src = """
model hier[Group, Obs](group: index[Group][Obs], y: real[Obs]) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(2)
    sigma: positive ~ exponential(1)
    plate g in Group { alpha[g] ~ normal(mu, tau) }
    plate i in Obs { observe y[i] ~ normal(alpha[group[i]], sigma) }
}
"""

# Any Tables.jl table (e.g. a DataFrame or column-oriented NamedTuple) works directly:
tbl = (group = ["north", "north", "south", "south", "west", "west"],
       y     = [1.1, 1.3, 2.0, 2.2, 0.7, 0.9])

prepared = prepare_tabular_data(tbl, hier_src)
exp_tbl  = explain_num(hier_src, tbl)
opt      = optimize_num(hier_src, tbl; jacobian=true)
lap      = laplace_num(hier_src, tbl; draws=200, seed=42)
pf       = pathfinder_num(hier_src, tbl; paths=2, draws=200, seed=42)
fit_tbl  = sample_num(hier_src, tbl; mode="cascade", chains=2, warmup=80, draws=80, seed=42)
pred_tbl = predict_num(fit_tbl, (group = ["north", "unseen_region"],); kind="predict", seed=42)
```

## Black-Box `LogDensityProblems.jl` Oracles with Cascade

```julia
using LogDensityProblems
using Numenomics

struct StdNormal4 end
LogDensityProblems.dimension(::StdNormal4) = 4
LogDensityProblems.capabilities(::Type{StdNormal4}) = LogDensityProblems.LogDensityOrder{1}()
LogDensityProblems.logdensity(::StdNormal4, x) = -0.5 * sum(abs2, x)
function LogDensityProblems.logdensity_and_gradient(::StdNormal4, x)
    return (-0.5 * sum(abs2, x), -collect(Float64, x))
end

oracle = register_logdensity_oracle(StdNormal4())
out = run_cascade(oracle; n_chains=2, n_warmup=100, n_draws=100, seed=42)
arr = copy_draws(draws_view(out.result))
```

## Running Tests

```bash
cargo build --release -p numenomics-ffi
NUMENOMICS_FFI_LIB=$PWD/target/release/libnumenomics_ffi.so \
  julia --project=bindings/julia -e 'using Pkg; Pkg.test()'
```

## Registering a Release on the Julia General Registry

Each tagged release (`vX.Y.Z`) builds standalone per-platform `numenomics-ffi-vX.Y.Z-<target>.tar.gz`
tarballs and attaches a generated `Artifacts.toml` to the GitHub Release. To publish
the Julia package version to the `General` registry:

```bash
# 1. Fetch the release-generated Artifacts.toml and commit it to main:
gh release download vX.Y.Z -p Artifacts.toml -O bindings/julia/Artifacts.toml --clobber \
  && git add bindings/julia/Artifacts.toml \
  && git commit -m "chore(julia): update Artifacts.toml for vX.Y.Z" \
  && git push
```

2. Trigger registration by posting a comment on that commit on GitHub:

```text
@JuliaRegistrator register subdir=bindings/julia
```

Once the General registry PR merges, `.github/workflows/TagBot.yml` automatically creates
the subpackage tag and release notes.

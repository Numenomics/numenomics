# Numenomics.jl

Julia bindings for Numenomics (`libnumenomics_ffi`), providing full parity with the
CLI, Python, and R Bayesian workflow:

- **Native `.num` PPL workflow**: `check_num`, `explain_num`, `audit_num`,
  `sample_num`, `save_numfit`, `load_numfit`, `import_stan`, `log_density_num`
- **Post-fit workflow diagnostics & prediction**:
  - `loo_num` — Hurwitz-Zeta debiased PSIS-LOO-CV and WAIC
  - `loo_compare_num` — paired `elpd_diff` model ranking and Yao et al. (2018) Bayesian stacking weights
  - `priorsense_num` — Kallioinen et al. (2024) power-scaling prior and likelihood sensitivity
  - `predict_num`, `posterior_linpred`, `posterior_epred`, `posterior_predict` — out-of-sample predictive draws (with `allow_new_levels` for unseen `Set`-dim groups)
  - `sbc_num`, `posterior_sbc` — Prior, Primed-Prior, and data-conditioned Posterior Simulation-Based Calibration
- **Julia ecosystem interop**: `from_turing` (`Turing.jl` / `DynamicPPL.jl` sound-or-raise lowering; see [`LOWERING_TURING.md`](LOWERING_TURING.md)), `to_chains` / `MCMCChains.Chains(fit)`, and `register_logdensity_oracle` (`LogDensityProblems.jl`).

## Installation

Build the Rust shared library from the repository root (or download a prebuilt release
archive and set `ENV["NUMENOMICS_FFI_LIB"]` / `set_library_path!`):

```bash
cargo build --release -p numenomics-ffi
```

Then install or develop the Julia package:

```julia
using Pkg
Pkg.add(url="https://github.com/Numenomics/numenomics", subdir="bindings/julia")
```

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
data = Dict("dims" => Dict("N" => 6), "y" => [2.1, 1.9, 2.4, 1.8, 2.0, 2.2])

# 1. Check, explain, audit, and sample
chk = check_num(src)
exp = explain_num(src, data)
aud = audit_num(src, data)
fit = sample_num(src, data; chains=4, warmup=200, draws=200, seed=42)

# 2. Persist or reload `numfit/v1` artifacts
save_numfit(fit, "normal_mean.numfit")
fit2 = load_numfit("normal_mean.numfit")

# 3. PSIS-LOO-CV, model comparison, and Bayesian stacking
loo1 = loo_num(fit, data)
cmp  = loo_compare_num(["m1" => loo1, "m2" => loo2])

# 4. Prior/likelihood power-scaling sensitivity
ps = priorsense_num(fit, data; alpha=1.05)

# 5. Out-of-sample predictions (`linpred`, `epred`, `predict`)
pred = predict_num(fit, Dict("dims" => Dict("N" => 3)); kind="predict", seed=42)
lin  = posterior_linpred(fit, Dict("dims" => Dict("N" => 3)); seed=42)
ep   = posterior_epred(fit, Dict("dims" => Dict("N" => 3)); seed=42)
pp   = posterior_predict(fit, Dict("dims" => Dict("N" => 3)); seed=42)

# 6. Prior, Primed-Prior, and Posterior SBC
sbc_prior = sbc_num(src, data; sims=12, chains=2, warmup=80, draws=80, seed=42)
sbc_primed = sbc_num(src, data; sims=12, chains=2, warmup=80, draws=80,
                     primed_bounds=Dict("mu" => (-2.0, 2.0)), seed=42)
sbc_post = posterior_sbc(src, data; sims=8, chains=2, warmup=80, draws=80, seed=42)
```

## Running Tests

```bash
cargo build --release -p numenomics-ffi
NUMENOMICS_FFI_LIB=$PWD/target/release/libnumenomics_ffi.so \
  julia --project=bindings/julia -e 'using Pkg; Pkg.test()'
```

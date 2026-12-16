# Cascade versions and Rust guides

Numenomics organizes **Cascade** under the versioned `numenomics_engine::cascade` namespace. The root module always re-exports the current default release (`v05`), while earlier releases stay addressable under explicit version submodules for reproducibility and side-by-side comparison in [Inference Atlas](https://atlas.numenomics.com) and [APIN](https://apin.numenomics.com).

## Versioned Cascade modules

| Module | Release | Entry points | Reference |
| :--- | :--- | :--- | :--- |
| `numenomics_engine::cascade` / `cascade::v05` | **Cascade v0.5** (default) | `run_cascade`, `run_cascade_with_plan`, `fit_cascade_plan`, `CascadePlan`, `CascadeRunConfig` | [Paper 16](https://papers.numenomics.com/html/16-sota-posterior-engine.html) |
| `numenomics_engine::cascade::v04` | **Cascade v0.4** | `shell_plan`, `sample_shell`, `sample_slices`, `sample_hmc` | Frozen-transport & conditional-shell prototypes (`cascade-next`) |
| `numenomics_engine::cascade::v03` | **Cascade v0.3** | `infer`, `infer_fast_approx`, `infer_sbi`, `dispatch`, `tce::run_tce` | [Paper 15](https://papers.numenomics.com/html/15-cascade.html) |
| `numenomics_engine::cascade::v02` | **Cascade v0.2** | `run_cascade_parallel`, `run_cascade_local`, `CascadeConfig` | Discrete five-route baseline (`numenomics-algo::cascade`) |

### Running Cascade v0.5

```rust
use numenomics_engine::cascade::{CascadeRunConfig, run_cascade};
use numenomics_engine::vnext::target::FnTarget;

let target = FnTarget::new(4, |x, mut grad| {
    let mut lp = 0.0;
    for (i, &xi) in x.iter().enumerate() {
        lp -= 0.5 * xi * xi;
        if let Some(g) = grad.as_deref_mut() {
            g[i] = -xi;
        }
    }
    lp
});

let cfg = CascadeRunConfig {
    max_evals: 25_000,
    n_chains: 4,
    draws_per_chain: 500,
    seed: 42,
    ..CascadeRunConfig::default()
};
let out = run_cascade(&target, &cfg);
assert!(!out.abstained);
```

### Coupled burn-in diagnostics

The optional `require_coupled_burnin` flag defaults to `false` in Rust and in the worker's JSON configuration. Setting it to `true` currently returns an abstention before warmup, with no draws. Cascade's production chains start from fitted states and use different transitions from the standalone coupling experiment. A bound for that experiment cannot certify the returned draws.

Use `certify_uncensored_coupled_burnin` with `require = false` to inspect the standalone experiment. The observed meeting times and `empirical_mean_count` describe the simulated pairs. Even a complete batch with a mean count of zero can miss a distant mode. Only a valid caller-supplied domination bound for the same target can support a certificate for the diagnostic kernel. When no certificate is available, `certified` is false, `burn_in` is absent and `tv_upper` is 1.

Older JSON reports keep the observed meeting times. Loading a saved empirical zero can no longer restore a total variation guarantee. Rust callers constructing `CoupledBurnInCertification` or `RunDiagnostics` directly must account for the added fields. Use `..` when matching diagnostic records and `mean_lagged_meeting_count` in place of the deprecated `tv_bound` statistic.

### Worker CLI (`numenomics-worker`)

`numenomics-worker` runs Cascade over `apin` Broker v1/v2 sockets and BridgeStan shared libraries:

```bash
cargo build --release -p numenomics-engine --bin numenomics-worker

# BridgeStan shared library
./target/release/numenomics-worker \
  --bridgestan-so path/to/model_model.so \
  --data data.json \
  --max-draws 500 \
  --max-evals 100000 \
  --n-chains 4 \
  --seed 42 \
  --out draws_v2.bin

# APIN broker mode (defaults to --arm cascade; pass --arm v03 for Cascade v0.3)
./target/release/numenomics-worker --broker-fd 3 --dim 10
```

## Extended Rust examples

Runnable multi-file examples live in the crate `examples/` directories:

- **Custom `SyncOracle` with multi-chain NUTS:** `cargo run -p numenomics-engine --example nuts_custom_oracle` ([source](../crates/numenomics-engine/examples/nuts_custom_oracle.rs))
- **Tour of specialized algorithms (Importance + HZ-PSIS, Jet-Sheaf Atlas, Polished INLA, Coalescence HMC, CROWN-OS\*):** `cargo run -p numenomics-engine --example algorithms_tour` ([source](../crates/numenomics-engine/examples/algorithms_tour.rs))
- **Simulation-based inference (`Prism`) and joint predictive PFNs (`DeFinettiEpistemicPFN`):** `cargo build --release -p numenomics-sbi --example pfn_worker` ([`numenomics-sbi`](../crates/numenomics-sbi/src/lib.rs))

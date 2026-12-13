# Cascade v0.3 in the Rust engine

The [cascade-v0.3 tag](https://github.com/Numenomics/numenomics/tree/cascade-v0.3) pins the Tempered Coupled Ensemble (`TCE`) sampler baseline. Workspace crate versions (`0.5.1`) advance independently of that sampler label: the newer two-phase `SotaPlan` engine lives in [`numenomics_vnext::sota`](../crates/numenomics-vnext/src/sota/mod.rs), while archived coordinate-warp experiments live in [`cascade-next`](CASCADE-NEXT.md).

Use `numenomics_engine::infer_vnext` or its underlying function [`numenomics_vnext::infer`](../crates/numenomics-vnext/src/dispatcher.rs). The name `run_cascade_parallel` selects the older v0.2 implementation. Both appear in the [engine exports](../crates/numenomics-engine/src/lib.rs).

## Choose the input

| Available information | Entry point | What it exercises |
| --- | --- | --- |
| Log density and gradient | `infer` with `ModelInput::Opaque` | Thermodynamic continuation, including importance sampling, tempering and stationary chains |
| Factor graph | `ModelInput::from_graph`, then `infer` | Planner, structural reduction and route selection |
| Spike-and-slab graph | `infer` with `ModelInput::Spdmp` | Sticky process sampler |
| Simulator | `infer_sbi` | Simulation-based inference with its own diagnostics |

The [typestate tests](../crates/numenomics-vnext/tests/typestate.rs) include a normalized Gaussian, a heavy-tailed density and a budget too small to complete inference. The [defaults](../crates/numenomics-vnext/src/laws.rs) specify a target tier, accuracy, risk, memory and evaluation budget. A separate wall-clock deadline belongs to the caller.

## Interpret the result

Check [`InferenceOutcome`](../crates/numenomics-vnext/src/types.rs) before using draws. Both variants expose `result()`. An incomplete run may contain useful diagnostics and draws while leaving claims unresolved. Inspect the claim and its domain before reporting evidence or a bound. Approximate inference has a separate entry point, `infer_fast_approx`.

The [ensemble implementation](../crates/numenomics-vnext/src/tce.rs) fits a proposal, uses pilot data to decide how much tempering is needed, and separates the production randomness from the pilot. For a fitted proposal, the [two-bin test](../crates/numenomics-vnext/tests/pilot_proposal.rs) compares log-space accumulation with direct arithmetic. [Pudding](https://github.com/Numenomics/pudding/blob/main/CASCADE.md) explains the corresponding finite expectation identity and its assumptions.

## Interpret the benchmarks

- The [posterior runner](../benchmarks/paper_evals/src/runners.rs) gives Cascade an opaque target, so those runs do not isolate the effect of factor-graph compilation. Both local NUTS baselines (`RustNuts_Welford` and `RustNuts_FisherGM`, historically keyed as `Nutpie` in archived v0.3 JSON files) call the Rust NUTS implementation in `numenomics-algo`.
- The [reference suite](../benchmarks/vnext_bakeoff/README.md) compares the current and earlier engines. Its reference-error criterion differs from the dashboard's fixed diagnostic threshold.
- The [applied benchmark](../benchmarks/friends_benchmark/src/) includes prediction tasks. Classification accuracy alone cannot establish posterior accuracy.

The [current design proposal](CASCADE_VNEXT_DESIGN.md) and [earlier design](CASCADE_DESIGN.md) document intent and alternatives. Check the dispatcher, enabled features and tests for the path a run actually takes.

---
status: proposed
---

# No-PPL Strategy and Capability-Stratified Oracles

`numenomics` will not build a new probabilistic programming language (PPL) or general-purpose reverse-mode autodiff compiler. Instead, external ecosystems supply models across a capability-stratified `Oracle` / `OracleEvaluator` seam (Tiers 0–4c: log-density, gradients, HVPs/Hessians, batching, mixed-precision forces, directional Taylor jets, pointwise scores, white-box `DagIr`/CROWN enclosures, model graphs, and forward simulators) paired with explicit `DensitySemantics` and pre-flight validation.

## Considered Options

- **Build a Rust-native PPL + tape AD (or depend on `std::autodiff`/Enzyme):** Rejected. Practitioners already have decades of models in Stan, JAX, PyTorch, and Julia; forcing model rewrites kills adoption. Moreover, `std::autodiff` (Enzyme) remains nightly-only in 2026 and cannot serve as a production dependency.
- **Single monolithic `LogDensity` trait with default `unimplemented!()` methods:** Rejected. The 14-paper portfolio spans radically different mathematical queries (from 4th-order directional Taylor jets in Paper 01 to pointwise scores in Paper 13 and CROWN interval bounds in Paper 05). Dummy stubs hide capability mismatches until mid-run and create a shallow, fragile interface.
- **Separate engine per paper/capability class:** Rejected. Splits diagnostics (`HZ-PSIS`, rank-$\hat{R}$, uncapped ESS), deterministic RNG, Bridges, and verification harnesses across incompatible codebases.

## Consequences

- **High adoption leverage:** Any Stan, JAX, PyTorch, or `LogDensityProblems.jl` model immediately gains NUTS/HMC, Lévy bridges (Paper 04), Polished INLA (Paper 08), Coalescence Unbiased HMC (Paper 10), and `HZ-PSIS` (Paper 14) without syntax changes.
- **Static + dynamic dual dispatch:** Pure-Rust callers get zero-cost monomorphization on capability subtraits, while foreign Bridges use `DynamicOracle` with `CapabilitySet` bitmasks checked before execution.
- **Explicit limits on white-box papers:** Papers requiring computation-graph structure (Paper 05 CROWN-OS\*, Paper 07 white-box reparameterization, Paper 09 Stein-SOS) require an explicit `DagIr` export (from JAX `jaxpr`, `stanc3`, or Rust operator overloading) rather than working on opaque black-box callbacks.

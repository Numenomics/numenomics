# Changelog

All notable changes to Numenomics are documented in this file.

## [0.9.1] - 2026-12-30

### Lockstep Lean 4 Formal Verification
- Remains paired in lockstep with **`Numenomics/pudding` `v0.9.0`** (`5e8217f7`): **4,532 audited declarations**, 6-kernel `paranoid.yml` **18/18 green** (run `52747500498`), restricted strictly to `[propext, Classical.choice, Quot.sound]`.

### Packaging & Multi-Language Bindings
- First-class Julia `Pkg.Artifacts` packaging (`#358`, `9ba4822d`): added `bindings/julia/LICENSE`, `Artifacts` stdlib + General Registry AutoMerge `[compat]` bounds in `bindings/julia/Project.toml`, thread-safe `libnumenomics()` loading `numenomics_ffi` (`Pkg.Artifacts`) with environment and local development overrides, `run_cascade` and `NUMENOMICS_NORM_*` FFI bindings, `scripts/generate_julia_artifacts.py`, `.github/workflows/TagBot.yml`, and `.github/workflows/release.yml` per-platform `numenomics-ffi` tarball and `Artifacts.toml` generation.
- Upgraded R `bindings/numenomics-r/src/Makevars` / `Makevars.win` and `.github/workflows/nightly.yml` to `--profile dist` (`lto = "fat"`, `codegen-units = 1`, `panic = "unwind"` in `bindings/numenomics-r/src/rust/Cargo.toml`; `#358`, `9ba4822d`).

### Calibration & GPU Verification
- Binary-prediction Bayes-factor simulation-based calibration (Modrák, Stroppel & Bürkner, arXiv:2508.11814; `#359`, `041b1846`, fixes `#318`): exact Poisson-Binomial DP, Berry-Esseen Spiegelhalter test, tie-preserving binning, scale-invariant Cox recalibration, and exact finite-sample FWER guarantees.
- Real-device WGSL Dekker `df_*` runtime storage-buffer probe (`DEKKER_DF_PROBE_WGSL`, 45 bit-exact test cases, single-source `wgsl_dekker_df_defs!`), LIFO `wgpu` error scopes with fail-closed fallback to host `f64` MH acceptance, RAII staging unmap guard, and bounded `PollType::Wait` timeout (`#360`, `06f7afd8`, fixes `#320`).

## [0.9.0] - 2026-12-30 (`ca804b87`)

### Lockstep Lean 4 Formal Verification
- Paired in lockstep with **`Numenomics/pudding` `v0.9.0`** (`5e8217f7`, byte-identical Lean/comparator proof tree to `78f247b7`): **4,532 audited declarations**, 6-kernel `paranoid.yml` **18/18 green** (run `52747500498`), restricted strictly to `[propext, Classical.choice, Quot.sound]`.

### 13-Shard Hostile Audit Closure (`#328`–`#333`, 100% P0/P1/P2 Closed)
- Fail closed on non-finite log-sum-exp in SoA block CSIR and tempered SMC (`#335`).
- Add WALNUTS asymmetric non-finite skipping regression test (`#326`, `#336`).
- **P0 `#328`:** Enforce frame preservation, exact HMM/MV marginals, and HMM wrapper replay in certificate verification and passes (`#337`).
- **P0 `#329`:** Enforce totality and finite support cardinality in `audit_normalization_provenance` (`#338`).
- **P1 `#332`:** Reserve Pass 3/4 bound variables in Pass 5 and allow data multivariate hyperparameters (`#342`).
- **P2 `#333`:** Numerical and edge-case hardening across core, IR, passes, engine, and algo (`#345`).
- Enforce symmetric `|ΔH| <= 1000` divergence / detailed-balance guard across GPU SoA and CPU ChEES-HMC (`#346`).
- **P1 `#330`:** Certify `basin_evidence.rs` upper bound at `effective = 1.0` with generative lifetime branding (`#347`, `pudding#181`).

### Everyday-CPU Zero-Alloc & Compiler Fast Paths (`#334`, `COMPILER_ABI_VERSION = 9`)
- Fused single-sort zero-alloc `DiagnosticWorkspace` and parallel FFI packer (`2.93×`, `#339`).
- Zero-alloc `faer` `DenseGpBlock` LLT/inverse (`4.2×`) plus `zero_alloc_hot_paths.rs` `GlobalAlloc` CI guardrail (`#340`).
- Plated `CondBranch` support-guard hoisting, `Stage::Data` `ArrayMap` folding, and TLS scratch reuse (`10–62×`, `#348`).
- Woodbury `O(N^3)` TRSM elimination, zero-scan `SparseGaussianPlan` LLT/VJP/Takahashi, and explicit `faer::Par::Seq` (`1.35–4.41×`, `#349`).
- Eliminate `vmath`/`program.rs` `vzeroupper` thrashing, zero-alloc HMM/TCE hot paths, and bitwise RK45 target-identity gate (`#350`).
- AVX2 `vmath::{ln1p, log1p_sq, lgamma, digamma}`, overflow-free `Log1pSq`/`Log1pSqDiv`, Beta complement hoisting, LogNormal QR, and stack-buffered `chol_corr_vjp` (`2.5–55×`, `#354`, `pudding#187`).
- Ranged lane-masked plated `select()` lowering, `ModelGraph::compile_density()` zero-fallback path, `O(N^2)` bind fixes, and unified IEEE-754 signed-zero parity (`4.9–11.3×` Cascade, `#355`, `pudding#187`).
- Upgraded `[profile.dist]` to fat LTO (`lto = "fat"`, `codegen-units = 1`, `opt-level = 3`, `strip = "symbols"`, `panic = "unwind"`) across native release archives and PyPI wheels (`maturin --profile dist`).

### Exact Structural Collapses & Stan Compatibility
- Lean-backed `DynamicBlock` sparse Gaussian marginalization and Takahashi VJP (`#324`).
- `stan-import` support for all 12 discrete `_lpmf`/`_lupmf` families and both 2D plated recurrence axis orders (`#351`).
- `DynamicBlock` HSGP/Woodbury (`M <= 128`) and tridiagonal Gaussian SSM collapse (`#352`, `pudding#186`).
- Pass 3 non-Normal and discrete HMM marginalization across 15 families, `| mi(mask)`, bind-once LOO, and FFBS (`#353`, `pudding#186`).
- Guarded semi-BYM2 spatial transport (`#321`), 1D collapsed-core exact TV=0 squeeze rejection with certified `[log Z_lb, log Z_ub]` enclosures (`#322`), right-censored Wiener survival `wiener_lccdf` (`#323`), browser-WASM model inspection exports (`#325`), and 100-column multi-line `numenomics fmt` wrapping (`#327`).
- Bundle `include/numenomics_ppl.h` in native release archives and preserve full Pass 4 collapsed-latent summaries and traces in browser WASM `sample_num` (`#357`).

### Inference & GPU
- Certified statistical Fisher shrinkage, spectral damping, and capped warmup guard (`#316`).
- Frozen-Transport `BridgeLogZ` typestate and `#317` MCSE `< 0.3` gate (`#341`, `pudding#179`).
- Portable `wgpu`/WGSL `ScratchSlotPool` pipeline/buffer caching, pre-GPU `eval_soa` skip, and zero-weight CDF hardening (`#343`).
- `QuadraticShear` on `ConditionalTransport` and `FrozenTransport` (`5.2–19.9×` ESS/1k-evals on curved ridges, `#344`, `pudding#183`).

## [0.8.1] - 2026-12-30 (`a4f82a4e`, off `5bbc285e`)

- Certified Pass 4 dense RBF GP marginalization with non-deduplicating Matheron reconstruction (`#308`, `#311`).
- `SparseGaussian` transport, `ArrayMap::GaussTransport`, and SV tridiagonal transport (`#309`, `#314`).
- `CompiledDensity` lowering for user-defined `ode_rk45.user:*`, `ode_rk45_sir`, and `ode_rk45_one_comp_mm` dynamics (`#301`, `#315`).
- Stan importer expansion (slices, literals, multivariate LPDFs, flat priors, SSA, ODE functions, exact integer division, Stan 2.37+ simplex/Dirichlet, and `lps[k] +=` mixtures: `#292`, `#295`, `#304`, `#307`).
- Native `ModelGraph` compile-time and runtime speedups, Stage-0 structural lifts, and kernel contract hardening (`#291`, `#296`, `#298`, `#300`, `#303`, `#305`, `#310`).
- Julia workflow parity (`loo`, `loo_compare`, `priorsense`, `predict`, `sbc`; `#299`) and R/Python/LSP/CLI/MCP polish (`#294`, `#302`, `#313`).

## [0.8.0] - 2026-12-29 (`bcc17712`)

- Unified multi-language ecosystem release across Rust (`crates.io`), Python (`cp310-abi3` PyPI wheels), R (self-contained R-universe staging), Julia, C FFI, WebAssembly, CLI/MCP, and `numenomics-lsp` (`#218`, `#259`, `#286`).
- Numenomics PPL (`.num`) shipping 52 distributions, 11 supports, chainable likelihood modifiers (`| trunc`, `| cens`, `| weight`, `| mi`), certificate-checked Pass 4 graph rewrites, independent Reference Interpreter (`audit` / `bisect`), and the adaptive Cascade v0.8 sampler.

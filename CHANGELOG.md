# Changelog

All notable changes to Numenomics are documented in this file.

## [0.10.0] - 2027-01-01

### Lockstep Lean 4 Formal Verification & Compiler Certificates
- Verified in lockstep with **`Numenomics/pudding`** (`8c71b251`): **5,024 combined audited declarations** across six `*Audit.lean` files (4,900 in `lean/src/` and 124 in `lean/plan/NumenomicsPlan/Audit.lean`), checked across six independent proof checkers (`Lean default`, `Lean paranoid`, `lean4lean`, `nanoda`, `con-leche`, `con-ron`), restricted strictly to `[propext, Classical.choice, Quot.sound]` (`#385`).
- Added declarative `inference-plan/v3` and `contract-program/v3` plan emission (`numenomics plan` and `--plan-json`) with continuous Lean-vs-Rust differential verification against `plan_validator` (`#372`, `#385`).
- Enforced compile-time `ExactNorm` vs. `UpToConstant` normalization typestates across `numenomics-core`, `numenomics-cascade`, and `numenomics-engine` so marginal-likelihood and evidence computations only accept exact normalized targets (`#361`).

### Certified Compiler Passes & Modeling Language (`.num`)
- Added certified Pass 4 exact non-Gaussian conjugacy (`Beta-Binomial`, `Gamma-Poisson`, `Dirichlet-Multinomial`) and Markov `normal_lpdf` lifts with scoped certificate receipts (`#374`, `#385`), plus exact 2D separable `KroneckerGp` (`kron(A, B)`) marginalization (`#377`).
- Added certified Pass 5 rewrites: data-informed `ThinQr` orthogonalization (for regressions and `potential += normal_lpdf` sites), `HelmertCollapse` intercept-mean collapse, standalone `HelmertZeroMean` (`u - mean(u)`) dead-mean elimination with exact prior mean redraw, and continuous `PartialCenter` reparameterization (`#377`, `#383`, `#402`).
- Wired data-informed pass compilation (`compile_plan_for_data`) across the CLI, Python, R, Julia, MCP, and WebAssembly bindings — with full `audit_plan` certificate replay plus differential density and gradient verification on native targets (Rust, CLI, Python, R, Julia, MCP) and structural certificate replay (`replay_certificates()`) in WebAssembly — alongside repeatable `--ablate-pass <name>` flags for pass-by-pass inspection and benchmarking (`#382`, `#391`).
- Added Stage-0 `GaussianMarginal` fast paths (`AggregatedCell` deduplication, `HoistedMultiGroup`, and `DynamicBlockArrowhead` primal/adjoint evaluation) (`#406`).
- Expanded the `.num` standard library to **62 built-in distributions** with **62/62 `<dist>_rng` samplers** for `emit` blocks, **13 typed supports** (including `positive_ordered`, `chol_cov`, `spd`, `unit_vector`, and plated structured supports), **16 linear-algebra operations** plus `kron`, and compiled AD CDFs and special functions (`#365`, `#370`, `#371`, `#375`, `#381`).
- Broadened zero-C++ model importers for Stan and `brms` (including `generated quantities` → `emit`; `#367`, `#370`, `#381`), PyMC (`pm.Potential`, `Pareto`, `Erfcx`, Cholesky, reductions, and LKJ operations; `#365`), and NumPyro (`Pareto`, `log_ndtr`/`ndtr`/`erfc`, transpose, slices, concat/stack, iota, and closure constants; `#369`).

### Cascade Sampler, Fast Inference Modes & Runtime Speedups
- Made **Cascade** the default `.num` inference engine and added fast approximate modes — `optimize` (L-BFGS MAP / penalized MLE), `laplace` (Gaussian approximation at the MAP mode with exact `laplace_log_z`), and `pathfinder` (multi-path variational inference with PSIS resampling) — across the CLI, Python, R, Julia, and C FFI (`#366`).
- Consolidated Cascade onto a single unified engine and worker dispatch path, removing legacy Cascade facades (`#386`).
- Added `EssAsis` (Elliptical Slice Sampling with Ancillarity-Sufficiency Interweaving, `n_f_steps=16`) for uncollapsed Gaussian processes with compiler-verified provenance and strict evaluation-budget accounting (`#373`, `#400`).
- Extended high-dimensional multimodal basin exploration up to `D = 128` with bimodal deferral, connected-stall basin pruning, fail-closed scout pilot matching, singleton forking, and cross-basin bridge guards (`#400`, `#403`).
- Added bounded pure-MCMC collapsed-neck warmup continuation for narrow singularity necks, unbiased `RowMhmc` radial-shell sampling, and faster high-dimensional warmup metric and subspace linear algebra (`#399`, `#406`).
- Compiled `CondBranchExpression` potentials and bounded `scan_all` recurrences directly into Level-2 `ModelGraph` `CompiledDensity` programs (`#401`).
- Added AVX2+FMA multiversioned math kernels (preserving bit-exact diagonal momentum parity), sampler hot-path optimizations, opt-in `[profile.dist-bin]` (`panic = "abort"`) for batch CLI binaries, and a profile-guided optimization pipeline (`scripts/build_pgo.py`) (`#378`, `#379`, `#380`, `#382`).

### Simulation-Based Inference (`Prism`)
- Expanded `numenomics-sbi` with `NestedSet` ANOVA and joint dense/set MAF-RQS encoders, Student-t and Gaussian GMM-base MAF-RQS flows, `PrismModelComparison` with frozen conformal OOD abstention, `BoundedOrderedStickChart`, FFI prior-shift resampling, and the portable `.numsbi/v1` artifact contract (`#404`).
- Added the standalone `numenomics-sbi-train-gpu` crate (Burn `0.22` / CubeCL `0.11`, supporting `ndarray`, `wgpu`, and `cuda` backends) with exact RQS prefix sums, batched Muon / C-AdamW / SODA optimizers, MADE routing, guarded L-BFGS, and robust dense preprocessing (`#405`, `#407`).

### Bindings, CLI, WebAssembly & Packaging
- Added native tabular data inputs across four file formats (JSON, CSV, TSV, Parquet) in the CLI (`--data` / `--newdata`) and DataFrame/table integration for Python (`pandas`, `polars`, `pyarrow`), R (`data.frame`, `tibble`), and Julia (`Tables.jl`, `DataFrames.jl`), persisting `dim_encodings` consistently across `predict`, `loo`, `loo_compare`, and `priorsense` (`#376`, `#388`, `#391`).
- Unified `explain` output across CLI, Python, R, Julia, MCP, and WebAssembly; added R `predict_numfit`; and expanded `bindings/julia/README.md` and the runnable Julia test suite (`#366`, `#376`, `#391`).
- Upgraded browser WebAssembly (`numenomics-wasm`) with multi-worker per-chain sampling (`sample_num_chain` + `combine_chain_fits`), real NUTS and Cascade treedepth tracking, combined-draw posterior predictive checks and PSIS-LOO (`compute_predictive_checks`), tabular CSV/TSV import, and Apache Arrow IPC / reproducible ZIP fit-bundle export (`#363`, `#368`).
- Added `+simd128` WebAssembly release tarballs (`numenomics-wasm-vX.Y.Z.tar.gz`), headless browser-WASM CI, and automated `CHANGELOG.md` release-note extraction (`scripts/extract_release_notes.py`) (`#384`).

### Reliability & Numerical Precision Fixes
- Hardened SIMD, FFI, and CSR slice/buffer bounds against integer overflow and out-of-bounds access (`#380`, `#389`, `#404`).
- Fixed extreme-dispersion overflow and subnormal underflow in `neg_binomial_2` and hurdle negative-binomial models, added cancellation-free log-rising-factorial evaluation, and switched binomial random-variate generation to `O(1)` BTPE/BINV sampling (`#374`, `#381`, `#387`, `#389`).
- Tightened fail-closed `ModelGraph` assembly and Pass 6 bijector/Cholesky/support validation, along with range-safe QR rank checks and fallback handling (`#367`, `#375`, `#389`, `#398`, `#406`).

## [0.9.1] - 2026-12-30

### Lockstep Lean 4 Formal Verification
- Remains verified in lockstep with **`Numenomics/pudding` `v0.9.0`**: **4,532 audited declarations** checked across six independent proof checkers, restricted strictly to `[propext, Classical.choice, Quot.sound]`.

### Packaging & Multi-Language Bindings
- First-class Julia `Pkg.Artifacts` packaging (`#358`): added `bindings/julia/LICENSE`, `Artifacts` stdlib and General Registry `[compat]` bounds in `bindings/julia/Project.toml`, thread-safe `libnumenomics()` discovery via `Pkg.Artifacts` with environment and local development overrides, `run_cascade` and `NUMENOMICS_NORM_*` FFI bindings, and per-platform `numenomics-ffi` release tarballs with generated `Artifacts.toml`.
- Upgraded R package builds (`bindings/numenomics-r/src/Makevars`, `Makevars.win`, and `bindings/numenomics-r/src/rust/Cargo.toml`) to `--profile dist` (`lto = "fat"`, `codegen-units = 1`, `panic = "unwind"`; `#358`).

### Calibration & GPU Verification
- Binary-prediction Bayes-factor simulation-based calibration (Modrák, Stroppel & Bürkner, arXiv:2508.11814; `#359`, fixes `#318`): exact Poisson-Binomial DP, Berry-Esseen Spiegelhalter test, tie-preserving binning, scale-invariant Cox recalibration, and exact finite-sample FWER guarantees.
- Real-device WGSL Dekker `df_*` runtime storage-buffer probe (45 bit-exact test cases), LIFO `wgpu` error scopes with fail-closed fallback to host `f64` Metropolis-Hastings acceptance, RAII staging unmap guard, and bounded `PollType::Wait` timeout (`#360`, fixes `#320`).

## [0.9.0] - 2026-12-30

### Lockstep Lean 4 Formal Verification
- Verified in lockstep with **`Numenomics/pudding` `v0.9.0`**: **4,532 audited declarations** checked across six independent proof checkers, restricted strictly to `[propext, Classical.choice, Quot.sound]`.

### Soundness & Numerical Hardening
- Fail closed on non-finite log-sum-exp in SoA block CSIR and tempered SMC (`#335`).
- Add WALNUTS asymmetric non-finite skipping regression test (`#326`, `#336`).
- Enforce frame preservation, exact HMM/MV marginals, and HMM wrapper replay in certificate verification and passes (`#328`, `#337`).
- Enforce totality and finite support cardinality in `audit_normalization_provenance` (`#329`, `#338`).
- Reserve Pass 3/4 bound variables in Pass 5 and allow data multivariate hyperparameters (`#332`, `#342`).
- Numerical and edge-case hardening across core, IR, passes, engine, and algo (`#333`, `#345`).
- Enforce symmetric `|ΔH| <= 1000` divergence and detailed-balance guard across GPU SoA and CPU ChEES-HMC (`#346`).
- Certify `basin_evidence.rs` upper bound at `effective = 1.0` with generative lifetime branding and Lean 4 formal proofs (`#330`, `#347`).

### Everyday-CPU Zero-Alloc & Compiler Fast Paths
- Fused single-sort zero-alloc `DiagnosticWorkspace` and parallel FFI packer (`2.93×`, `#339`).
- Zero-alloc `faer` `DenseGpBlock` LLT and inverse (`4.2×`) with zero heap allocations on sampling hot paths (`#340`).
- Plated `CondBranch` support-guard hoisting, `Stage::Data` `ArrayMap` folding, and TLS scratch reuse (`10–62×`, `#348`).
- Woodbury `O(N^3)` TRSM elimination, zero-scan `SparseGaussianPlan` LLT/VJP/Takahashi, and explicit `faer::Par::Seq` (`1.35–4.41×`, `#349`).
- Eliminate `vmath`/`program.rs` `vzeroupper` thrashing, zero-alloc HMM/TCE hot paths, and bitwise RK45 target-identity verification (`#350`).
- AVX2 `vmath::{ln1p, log1p_sq, lgamma, digamma}`, overflow-free `Log1pSq`/`Log1pSqDiv`, Beta complement hoisting, LogNormal QR, and stack-buffered `chol_corr_vjp` (`2.5–55×`, `#354`).
- Ranged lane-masked plated `select()` lowering, `ModelGraph::compile_density()` zero-fallback path, `O(N^2)` bind fixes, and unified IEEE-754 signed-zero parity (`4.9–11.3×` Cascade, `#355`).
- Upgraded `[profile.dist]` to fat LTO (`lto = "fat"`, `codegen-units = 1`, `opt-level = 3`, `strip = "symbols"`, `panic = "unwind"`) across native release archives and PyPI wheels (`maturin --profile dist`).

### Exact Structural Collapses & Stan Compatibility
- Lean-backed `DynamicBlock` sparse Gaussian marginalization and Takahashi VJP (`#324`).
- `stan-import` support for all 12 discrete `_lpmf`/`_lupmf` families and both 2D plated recurrence axis orders (`#351`).
- `DynamicBlock` HSGP/Woodbury (`M <= 128`) and tridiagonal Gaussian SSM collapse with Lean 4 formal proofs (`#352`).
- Pass 3 non-Normal and discrete HMM marginalization across 15 families, `| mi(mask)`, bind-once LOO, and FFBS (`#353`).
- Guarded semi-BYM2 spatial transport (`#321`), 1D collapsed-core exact TV=0 squeeze rejection with certified `[log Z_lb, log Z_ub]` enclosures (`#322`), right-censored Wiener survival `wiener_lccdf` (`#323`), browser-WASM model inspection exports (`#325`), and 100-column multi-line `numenomics fmt` wrapping (`#327`).
- Bundle `include/numenomics_ppl.h` in native release archives and preserve full Pass 4 collapsed-latent summaries and traces in browser WASM `sample_num` (`#357`).

### Inference & GPU
- Certified statistical Fisher shrinkage, spectral damping, and capped warmup guard (`#316`).
- Frozen-Transport `BridgeLogZ` typestate and MCSE `< 0.3` reliability classification for marginal-likelihood estimates (`#317`, `#341`).
- Portable `wgpu`/WGSL `ScratchSlotPool` pipeline/buffer caching, pre-GPU `eval_soa` skip, and zero-weight CDF hardening (`#343`).
- `QuadraticShear` on `ConditionalTransport` and `FrozenTransport` (`5.2–19.9×` ESS/1k-evals on curved ridges, `#344`).

## [0.8.1] - 2026-12-30

- Certified Pass 4 dense RBF GP marginalization with non-deduplicating Matheron reconstruction (`#308`, `#311`).
- `SparseGaussian` transport, `ArrayMap::GaussTransport`, and SV tridiagonal transport (`#309`, `#314`).
- `CompiledDensity` lowering for user-defined `ode_rk45.user:*`, `ode_rk45_sir`, and `ode_rk45_one_comp_mm` dynamics (`#301`, `#315`).
- Stan importer expansion (slices, literals, multivariate LPDFs, flat priors, SSA, ODE functions, exact integer division, Stan 2.37+ simplex/Dirichlet, and `lps[k] +=` mixtures: `#292`, `#295`, `#304`, `#307`).
- Native `ModelGraph` compile-time and runtime speedups, Stage-0 structural lifts, and kernel contract hardening (`#291`, `#296`, `#298`, `#300`, `#303`, `#305`, `#310`).
- Julia workflow parity (`loo`, `loo_compare`, `priorsense`, `predict`, `sbc`; `#299`) and R/Python/LSP/CLI/MCP polish (`#294`, `#302`, `#313`).

## [0.8.0] - 2026-12-29

- Unified multi-language ecosystem release across Rust (`crates.io`), Python (`cp310-abi3` PyPI wheels), R (self-contained R-universe staging), Julia, C FFI, WebAssembly, CLI/MCP, and `numenomics-lsp` (`#218`, `#259`, `#286`).
- Numenomics PPL (`.num`) shipping 52 distributions, 11 supports, chainable likelihood modifiers (`| trunc`, `| cens`, `| weight`, `| mi`), certificate-checked Pass 4 graph rewrites, independent Reference Interpreter (`audit` / `bisect`), and the adaptive Cascade v0.8 sampler.

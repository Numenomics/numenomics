# RFC-000: Numenomics (`.num`) — A Structure-Preserving, Formally Validated PPL

> [!IMPORTANT]
> **Project Starter RFC (Finalized Draft)** — Synthesized from joint architectural design with **Astra** (ergonomics, ecosystem, packaging, roadmap) and **Opus** (IR semantics, formal verification, codebase audit, Day-1 traps), with user decisions locked in. Copy directly into `docs/RFC-000-architecture.md` when initializing the workspace.

---

## 1. Executive Thesis & Positioning

**Brand & Identity:** Make the PPL part of **`numenomics`** directly (unified `numenomics` R package, `numenomics` Python package, `numenomics` CLI, and **`.num`** model files—explicitly avoiding `.nn`, which collides with neural-network conventions). Splitting brand equity between the language and the Cascade engine would weaken adoption; Stan's strength is that language, compiler, and runtime share one name.

**Do not position this project as "a faster Stan compiler."** [`stanli`](https://github.com/seantalts/stanli) already reports a 3.91× median gradient speedup over CmdStan across 404 models via data staging, sufficient-statistic collapse, and a SIMD JIT.

**Our actual moat is exact, certified, measure-level structural compilation paired with Cascade's runtime geometry:**
1. **Structure declared, never reverse-engineered:** Plates, named dimensions, index maps, supports, discrete latents, and linear-Gaussian structure are first-class types—eliminating ~9,300+ lines of fragile Stan MIR archaeology (`stan_mir.rs`, funnel/GP/HMM/MLP recognizers).
2. **Exact elimination with proof-carrying certificates:** The compiler collapses conjugacies (Schur, Woodbury, GP, Kalman), finite discrete latents (HMM/sum-product), and `Set`-dimension symmetries before sampling ever starts—and emits machine-checkable certificates proving `ν.bind K = μ` plus exact conditional reconstruction kernels `K`.
3. **Zero-C++ scientific UX:** Prebuilt Rust packages (R via R-universe, Python wheels, CLI, WASM) with no C++ compiler toolchain, no LLVM requirement in default installs, and full post-rewrite explainability (`numenomics explain`).

### The v0.1 Killer Demo
A user writes a natural, *centered* hierarchical Gaussian model with 10,000 schools—identically in **`.num`**, **R (`model({ ... })`)**, or **Python (`with model(...)`)**:
- **Declared model:** `10,003` latent parameters.
- **Compiler plan (`numenomics explain`):** `10,003 → 3` sampled coordinates (10,000 independent Gaussian intercepts analytically eliminated via `LogQuad`/`BlockDiag` + data-load sufficient statistics) → `10,003` exact reconstructed posterior draws.
- **Verified:** Byte-identical `Model` IR hash across `.num`, R, and Python; checked certificate against Lean 4 measure semantics; differential agreement with an independent Reference Interpreter.

---

## 2. Synthesis: Key Architectural Calls

Astra and Opus converged strongly on positioning, Rust + Lean 4, named dimensions by identity, zero-C++ packaging, no mandatory JIT, and explicit `explain()` UX. On four genuine design tensions, this RFC makes explicit calls:

| Tension | Astra's Position | Opus's Position | RFC-000 Decision |
| :--- | :--- | :--- | :--- |
| **IR foundation** | Thin HIR over existing `FactorGraph` / `ModelGraph` | Clean-slate 3-level `Model → Density<Frame> → Program` with unified `LogQuad`; do **not** port v1 `ModelGraph` | **Adopt Opus.** V1 `ModelGraph` embeds Stan's scars (7 parallel Gaussian specs, `requires_affine_peel` copied across 5 structs, two separate lifters). Reuse `Program`, `ArrayMap`, numeric solvers, kernels, and Cascade—not v1 `ModelGraph`. |
| **Authoring surfaces (v0.1)** | Standalone blockless DSL owns semantics from v0.1 | Embedded host builder + canonical text IR first | **All three in v0.1, anchored by `.num` semantics.** Standalone `.num` (with hygienic modules, submodels, formatter, and LSP) owns the language semantics; **R (`model({ ... })`)** and **Python (`with model(...)`)** both ship in v0.1 as thin AST capture surfaces with `export_num()` eject and a cross-surface CI gate asserting **byte-identical `Model` IR hashes** across `.num`, R, and Python. |
| **Verification depth** | Reference semantics, derivative checks, high-precision refs, SBC | Untrusted optimizer emitting certificates replayed by a tiny verified checker + Lean 4 CI + independent Reference Interpreter | **Adopt Opus + Astra's transform parity checks.** Build the zero-shared-kernel Reference Interpreter *before* Pass 1 (replacing BridgeStan as referee for native models), keep BridgeStan as the reference for imported Stan models, and enforce the Gate 2 certificate Stop Condition. |
| **Stan & `stanli` role** | Bundled `stanc3` → `stan_mir` as a first-class adoption wedge | **Drop `stanli` from the build plan** (StanLIR is internal/low-level; Portable MIR still requires structure recovery). Freeze `stanc --debug-mir` behind `import-stan` pinned to one `stanc` version | **Freeze `stanc --debug-mir` in `import-stan` (one pinned `stanc` version; fix the current 2.39/2.40 fixture split), emitting IR v2 tagged `Assumed{by: "stan-import"}`.** Drop `stanli` from the core build plan—add `stanli`'s public C API (`capi.h`) *only* if R users later need unsupported Stan models to run without a C++ toolchain, strictly as an optional evaluator fallback and never its IR. |

---

## 3. Ecosystem Audit & Lessons from `numenomics-ir`

### 3.1 "Steal This / Avoid This" Across PPLs

| System | Steal This | Avoid This |
| :--- | :--- | :--- |
| **Stan** | Explicit supports, bijections, Jacobians, statistical diagnostics, mathematical conventions | Cross-block boilerplate (`data`/`parameters`/`transformed`/`model`), per-model C++ compilation, `target +=` as the primary modeling idiom |
| **`stanli` / `StanLIR`** | Data-vs-parameter staging, load-time folding, static joint forward/backward AD, reference walker beside JIT, sparse Laplace whitening (as an opt-in, pilot-gated chart) | Making Stan compatibility the organizing principle of the native IR; turning on Laplace whitening blindly (reported 69× better to 14× worse ESS/grad) |
| **Laplace** (Stan Discourse) & **SlicStan** | Hygienic reusable submodels (`@template`/`@use` lexical scoping), blockless declarations, dependency-based staging, source provenance | Lowering through Stan blocks as a permanent execution dependency |
| **Turing.jl / DynamicPPL** | First-class composable submodels with prefixes, `condition`/`fix` algebra, native ODE primitives with sensitivities | Requiring a heavy host runtime (Julia TTFX/embedding friction) or runtime-only linked/unlinked state that breaks static typing |
| **PyMC / PyTensor** | Deriving log-densities from a random-variable graph, named dimensions/coords, `do`/`observe`, `ArviZ` `InferenceData`, pluggable backends | Broadcasting by shape/position, dims as untyped metadata labels, globally ordered rewrite databases, opaque custom `Op`s without structural contracts |
| **BlackJAX** | Pure functional `init`/`step` sampler kernels, explicit PRNG keys, decoupled adaptation | Flat log-density-only seam that strips all model structure before the sampler |

### 3.2 What Stan Currently Forces `numenomics-ir` to Reverse-Engineer

Auditing the current repository makes the cost of building on Stan MIR concrete:

| Structure | Current Workaround in `numenomics-ir` | Fragility / Cost |
| :--- | :--- | :--- |
| **Plates** | [`data_dependent_extent`](file:///home/m0hawk/.t3/worktrees/numenomics/t3-5e1f4df7-174ba8448fca8583/numenomics/crates/numenomics-ir/src/stan_mir.rs#L2291) + union-find in [`compute_plates`](file:///home/m0hawk/.t3/worktrees/numenomics/t3-5e1f4df7-174ba8448fca8583/numenomics/crates/numenomics-ir/src/graph/structure.rs#L330) | `vector[8] theta` vs `vector[J] theta` behave differently; loops unroll before plate detection. |
| **Data vs. prior** | [`looks_like_data_likelihood_residual`](file:///home/m0hawk/.t3/worktrees/numenomics/t3-5e1f4df7-174ba8448fca8583/numenomics/crates/numenomics-ir/src/model_graph.rs#L1159) checks for nonzero folded constants | An observed value of exact `0.0` can classify differently from `1e-300`. |
| **Funnels** | ~500 lines in [`extract_funnel_edges`](file:///home/m0hawk/.t3/worktrees/numenomics/t3-5e1f4df7-174ba8448fca8583/numenomics/crates/numenomics-ir/src/model_graph.rs#L1212) hunting squares, signs, and probing 2 points | `theta ~ normal(mu, tau)` declares the parent-child edge directly. |
| **Gaussian conjugacy** | 7 separate structs (`LinearGaussianSpec`, `MvnPrecSpec`, `GaussianMarginalSpec`, [`CertifiedSchurBlock`](file:///home/m0hawk/.t3/worktrees/numenomics/t3-5e1f4df7-174ba8448fca8583/numenomics/crates/numenomics-ir/src/model_graph.rs#L318), `WoodburyLinearBlock`, `UncollapsedGpSpec`, `GpMarginalModel`) + QR rows | One mathematical concept split across 7 paths with inconsistent numerics (`AᵀA` vs QR). |
| **GPs / HMMs / MLPs** | [`extract_gp_kernel`](file:///home/m0hawk/.t3/worktrees/numenomics/t3-5e1f4df7-174ba8448fca8583/numenomics/crates/numenomics-ir/src/stan_mir.rs#L5519), [`Trees::chain`](file:///home/m0hawk/.t3/worktrees/numenomics/t3-5e1f4df7-174ba8448fca8583/numenomics/crates/numenomics-ir/src/program/hmm.rs#L165), ~500-line [`fuse_dense_mlp_layers`](file:///home/m0hawk/.t3/worktrees/numenomics/t3-5e1f4df7-174ba8448fca8583/numenomics/crates/numenomics-ir/src/compiled_density.rs#L862) | Un-marginalizing hand-marginalized HMMs; brittle pattern matching that misses depth-3 or ReLU MLPs. |
| **Transforms & two lifters** | `SupportConstraint` only accepts `f64` constants; parameter-dependent bounds inject fake [`jacobian(name)`](file:///home/m0hawk/.t3/worktrees/numenomics/t3-5e1f4df7-174ba8448fca8583/numenomics/crates/numenomics-ir/src/stan_mir.rs#L2302) factors; two separate MIR lifters (`structure` vs `density_only`); [`ModelGraph`](file:///home/m0hawk/.t3/worktrees/numenomics/t3-5e1f4df7-174ba8448fca8583/numenomics/crates/numenomics-ir/src/model_graph.rs#L463) carries `requires_affine_peel` on 5 structs | Structural and density paths support different models; coordinate frame is tracked via error-prone booleans instead of types. |

> [!NOTE]
> **Simplex Transform Parity Catch:** Current [`schema.rs`](file:///home/m0hawk/.t3/worktrees/numenomics/t3-5e1f4df7-174ba8448fca8583/numenomics/crates/numenomics-ir/src/schema.rs#L203) uses stick-breaking for simplices, whereas modern Stan uses sum-to-zero + softmax. Equal constrained distributions do *not* yield equal unconstrained gradients. Any Stan importer must version-match frontend bijector conventions explicitly.

---

## 4. Core Architecture: `ModelGraph` v2

### 4.1 System Overview

```mermaid
flowchart TD
    DSL["Standalone .num Language (Semantic Owner, v0.1)"] --> Model["Level 1: Model (Immutable Generative Measure)"]
    R["R model({ ... }) Builder (v0.1)"] --> Model
    Py["Python with model(...) Builder (v0.1)"] --> Model
    Stan["Frozen import-stan (stanc --debug-mir, Assumed)"] --> Model
    PyMC["PyMC Symbolic Importer (v0.3)"] --> Model

    Model -->|"condition(data) + Stage 0..6"| Density["Level 2: Density&lt;Frame&gt; + Reconstruction Kernel K"]
    Model -->|"Zero shared kernels"| RefInterp["Reference Interpreter (Referee)"]
    Model -->|"Post-sampling"| GQ["Generated Quantities / Prior-Post Predictive / LOO"]

    Density -->|"Untrusted Optimizer emits"| Cert["Rewrite Certificates"]
    Cert -->|"Every compile"| RustChk["Small Verified Rust Checker (Anneal / Aeneas)"]
    Cert -->|"CI + --certified"| LeanChk["Lean 4 SoundRewrite Replay (pudding)"]

    Density -->|"Pass 7: Lowering + AD + Fusion"| Prog["Level 3: Program (Batched SIMD / ArrayMap / Optional JIT)"]
    Prog --> Seam["Posterior / Evaluator Trait + Advisory Facts + C ABI"]

    Seam --> Cascade["Cascade (Residual Neck-Pencil + Adaptation)"]
    Seam --> Ext["External Samplers (BlackJAX / nutpie / LogDensityProblems.jl)"]

    Cascade --> Recon["Exact Reconstruction K(q, key) + Original Names/Coords"]
    Ext --> Recon
    Recon --> Out["ArviZ / posterior Draws + Diagnostics + explain()"]
```

### 4.2 Three Distinct IR Levels

1. **`Model` (Immutable Generative Measure):** Contains `rv`, `observe`, `plate`, `scan`, `emit`, named dims, and source spans. Never mutated. Prior/posterior predictive checks, generated quantities, and pointwise log-likelihoods (`loo`) *always* compile from `Model` (because sufficient-statistic collapse destroys per-observation terms).
2. **`Density<Frame>` (Typed Measure on State Space + Reconstruction Kernel `K`):**
   - `Frame` is a **type**, never a boolean: `Density<Constrained>` and `Density<Unconstrained>` are distinct types; no function accepts "either."
   - **Types:**
     ```rust
     enum Stage { Static, Data, Param, Draw } // Draw may use RNG; Param may not

     struct Dim { id: DimId, size: Size, kind: DimKind }
     enum DimKind {
         Set,                                   // index value unreadable -> permutation symmetry by typing
         Seq,                                   // ordered -> scan / HMM / state-space allowed
         Nested { parent: DimId, map: IndexMap },
     }

     enum Support {
         Real, Lower(Expr), Upper(Expr), Interval(Expr, Expr),
         Ordered(DimId), Simplex(DimId), ZeroSum(DimId),
         CholCorr(DimId), Spd(DimId), Finite(DimId),
     }

     struct Ty { dtype: Dtype, dims: Vec<DimId>, support: Support, stage: Stage }
     ```
   - **Eight Expression Ops:** `Const/Ref`, `Map(op)` (including guarded `Select`), `Reduce(monoid, dims)`, `Gather(IndexMap)`, `Contract(einsum)`, `LinOp`, `Scan`, `Call(KernelId)`.
     - *Note:* Fused MLP is **not** an IR node—it is a Pass-7 lowering of `Contract → Map → Contract → Reduce`.
   - **Four Factor Kinds:**
     - `Dist { family, value, args, plate, role: Latent | Observed }`
     - `LogQuad { block, P: LinOp, b, c }` — **the single Gaussian normal form.**
     - `Table { finite_vars, logits }` — discrete sum-product.
     - `Potential { expr, scope }` — explicit escape hatch with exact scope and zero structural claims.
   - **Structured Linear-Operator Algebra (`LinOp`):**
     ```text
     LinOp ::= Diag | Dense | Sparse | LowRank(U, D) | Kron | BlockDiag(dim, LinOp)
             | Kernel(k, x) | StateSpace(Seq) | Sum | Scale | Congruence(Aᵀ·A)
     ```
     Regression, random effects, GPs, ICAR, and Kalman models all normalize into `LogQuad`. Dense Cholesky, Schur, Woodbury, and Kalman become **solver choices** for one elimination rule, chosen by cost. Positive definiteness follows algebraically from closure (`Sum`, `Congruence`, positive `Diag`) rather than probing a single point at the origin.
3. **`Program` (Executable Lowering):** Reuses existing [`Program`](file:///home/m0hawk/.t3/worktrees/numenomics/t3-5e1f4df7-174ba8448fca8583/numenomics/crates/numenomics-ir/src/program.rs), [`ArrayMap`](file:///home/m0hawk/.t3/worktrees/numenomics/t3-5e1f4df7-174ba8448fca8583/numenomics/crates/numenomics-ir/src/array_map.rs), and precompiled kernels ([`fused_mlp.rs`](file:///home/m0hawk/.t3/worktrees/numenomics/t3-5e1f4df7-174ba8448fca8583/numenomics/crates/numenomics-ir/src/fused_mlp.rs), [`ode.rs`](file:///home/m0hawk/.t3/worktrees/numenomics/t3-5e1f4df7-174ba8448fca8583/numenomics/crates/numenomics-ir/src/ode.rs), [`plate_batch.rs`](file:///home/m0hawk/.t3/worktrees/numenomics/t3-5e1f4df7-174ba8448fca8583/numenomics/crates/numenomics-ir/src/plate_batch.rs)). Memory layout belongs strictly to `Program`, never `Model` or `Density`.

### 4.3 Fixed Pass Stack & Residual Runtime Composition

Keep pass ordering fixed; let cost models decide only *within* a pass (avoid equality-saturation on Day 1—it trades compile predictability and debuggability away).

| Pass | Transformation | Basis |
| :---: | :--- | :--- |
| **0** | Dim, stage, and support checking; shape-independent CSE | By construction |
| **1** | `Set`-dimension symmetry folding; plate factorization | By construction (typing) |
| **2** | Data-stage evaluation, unique-row and sufficient-statistic reduction | By construction, cost-gated |
| **3** | Finite-discrete elimination (`Table` + `Seq` → exact HMM forward-backward) | By construction, treewidth-gated |
| **4** | `LogQuad` elimination + solver selection (`BlockDiag` / Schur / Woodbury / Kalman / Cholesky) | By construction, fill-in-gated |
| **5** | Non-centering chart `x = μ + σ^α · v` for *surviving* location-scale latents | Edge by construction; **`α` fitted at runtime** |
| **6** | Support bijectors (`Constrained → Unconstrained`), applied **exactly once** | By construction |
| **7** | Reverse-mode AD, plate batching, kernel fusion (MLP/GEMM), SIMD dispatch | Certified lowering |

**Compile-time vs. Cascade runtime division:**
- Eliminate *before* reparameterizing (never non-center a block that collapses analytically).
- Cascade remains essential for: fitting partial non-centering `α`, mass matrices, and step sizes; discovering **likelihood-induced funnels** invisible in the prior graph; handling `Potential` and black-box `Call`s; and navigating multimodal basins or heavy tails.
- **Residual Neck-Pencil:** Change today's all-or-nothing white-box gate so Cascade applies declared compiler charts first, then runs `Neck-Pencil` / subspace-funnel discovery on the *residual* density. Known drivers serve both as priors on the search and as a falsification test of the compiler.

### 4.4 The Rewrite Contract & Pure Oracle Seam

Every exact rewrite carries its proof evidence, reconstruction kernel, and user-facing explanation:

```rust
struct Rewrite<A, B> {
    post: Density<B>,
    reconstruct: Kernel<B, A>, // deterministic map, Gaussian conditional, FFBS, uniform group element
    rule: RuleId,
    evidence: Evidence,        // Proved { theorem, witness } | Tested { suite } | Assumed { by }
    explain: Decision,         // fired / refused, reason, source spans, predicted cost
}
```

Approximations (Laplace, Pathfinder) **never** inhabit `Rewrite`—they produce a `Proposal` that can only enter inference through a mathematically exact correction or initialization step.

At the sampler boundary, keep BlackJAX's functional purity while passing advisory structural metadata without corrupting target semantics:

```rust
trait Posterior {
    fn layout(&self) -> &Layout;                 // original names, dims, coords, frame
    fn evaluator(&self) -> Box<dyn Evaluator>;   // worker-local scratch; no cross-call state
    fn facts(&self) -> &Facts;                   // advisory: plates, sparsity, charts, symmetries
    fn reconstruct(&self, q: &[f64], rng: &mut Substream) -> Result<Draw>;
}

trait Evaluator {
    fn value_grad(&mut self, q: &[f64], g: &mut [f64]) -> Outcome;
    fn capability(&mut self) -> Caps<'_>;        // optional: batch, HVP, factor subset
}

enum Outcome {
    Finite(f64),
    OutsideSupport,
    Fault { site: SourceSpan, kind: FaultKind }, // never silently disguised as -inf
}
```

---

## 5. Surface Language & Developer Experience

### 5.1 Unified Surface Triad: Standalone `.num` + R & Python Builders (All v0.1)

**`.num` owns the semantics; R and Python are thin interactive surfaces over the exact same `Model` AST.** Type checking, rewrites, certificates, and sampling live strictly in Rust. A cross-surface conformance suite enforces that equivalent models written in `.num`, R, and Python produce **byte-identical `Model` IR hashes**—eliminating semantic drift while giving notebook users zero-friction ergonomics and production/paper users portable, modular `.num` files (with `export_num(m)` eject from both R and Python).

**Standalone `.num` Language (Semantic Owner — modules, hygienic submodels, LSP, formatter):**
```text
module hierarchy

model varying_intercept[Group](mu: real) {
    tau: positive ~ exponential(1)
    plate g in Group {
        alpha[g] ~ normal(mu, tau)
    }
    return alpha
}

model schools[School, Obs](
    school: index[School][Obs],
    y: real[Obs]
) {
    mu ~ student_t(4, 0, 5)
    sigma: positive ~ exponential(1)
    a = varying_intercept[School](mu)

    plate i in Obs {
        observe y[i] ~ normal(a[school[i]], sigma)
    }
    emit school_mean = a
}
```
- **Pure, total, statically-staged modeling language:** Supports hygienic modules/imports, reusable submodels, named dimensions, `plate`, `scan`, guarded `select`, `emit`, and registered math primitives—never general-purpose scripting or I/O (data wrangling stays in R/Python).

**R Frontend (v0.1 — `numenomics` on R-universe):**
```r
schools <- model({
  school <- dim_set()
  se[school]    <- data(positive())
  mu            ~ normal(0, 5)
  tau           ~ half_normal(5)
  theta[school] ~ normal(mu, tau)
  y[school]     ~ normal(theta[school], se[school])
})

fit <- condition(schools, y = y, se = se) |> draw()
# export_num(schools) -> emits canonical schools.num
```
- Captures the R expression and emits canonical IR directly (unknown R calls fail with source locations; no R callbacks during density evaluation). Reuses `numenomics-r` (`posterior` draws, `stanfit` conversion, interrupt handling); `brms` routes through frozen `import-stan` initially.

**Python Frontend (v0.1 — `numenomics` PyO3 wheels + `ArviZ`):**
```python
with model(School=J, Obs=N) as m:
    mu    = rv("mu", StudentT(4, 0, 5))
    sigma = rv("sigma", Exponential(1), support=Positive)
    a     = varying_intercept(m, dim=School, mu=mu)
    observe("y", Normal(a[school_idx], sigma), plate=Obs, data=y_obs)
    emit("school_mean", a)
# m.export_num() -> emits canonical schools.num
```

### 5.2 Transparent Optimization (`numenomics explain` & `bisect`)

Users should never wonder why a parameter disappeared or why a pass did *not* fire:

```text
$ numenomics explain schools.num --data schools.json

  10,003 → 3 sampling dimensions  (99.97% reduced)
  [pass 2] sufficient_stats   FIRED   (Obs=50,000 → School=10,000 sufficient stats at data load)
  [pass 4] logquad.eliminate  FIRED   (a.alpha[School], solver=BlockDiag, cert=Proved@a93f1c)
  [pass 5] non_center_chart   SKIPPED (a.alpha already eliminated)
  [pass 6] bijectors          FIRED   (a.tau: Exp, sigma: Exp)
  Execution: CPU · f64 · static batched reverse-AD · conditional reconstruction enabled
```

- `optimize=0..7` runs any prefix of the pass stack.
- `numenomics bisect` automatically runs a binary search over `0..7` against the Reference Interpreter to pinpoint the exact pass causing any numerical discrepancy.

---

## 6. First-Party Formal Math Validation & Host Language

### 6.1 Host Language Decision

| Option | Assessment | Verdict |
| :--- | :--- | :--- |
| **Rust + Lean 4 (`pudding`)** | Mature SIMD/FFI/packaging ecosystem, Mathlib measure theory, ~92k LOC of existing proofs in `pudding` | **Adopt** |
| **`cargo-anneal`** | Alpha (`0.2.0-alpha.19`); profile v1 scalar-only, v2 experimental slices/`Vec`; `f64` currently limited | **Keep** for small certificate checkers & index bounds |
| **Aeneas** | Rust → Lean translation (open float PR) | **Evaluate** alongside Anneal for the certificate checker |
| **Miri** | Catches UB on executed paths (Stacked & Tree Borrows); proves no math | **Keep** in CI for all `unsafe` SIMD/pointer helpers |
| **`Rattle` / `AnTT`** | Unmaintained research preview (Dec 2026), x86-64 Linux only, no glibc, trusts frontend, separate prover world—**but** unique end-to-end real→FP→SIMD→x86 proof story | **Isolated C-ABI leaf-kernel experiment only**, never foundation |
| **`Blood`, `Goose`, `Metal`** | Pre-alpha / wrong domain (Go storage in Rocq) / assembly-level v0.1 | **Reject** (revisit only if mature) |

> [!WARNING]
> **Lean Version Alignment:** `pudding` currently uses Lean 4.37 while upstream `cargo-anneal` pins 4.35. Align these toolchains before trying to compose theorems across both environments.

### 6.2 Five-Layer Verification Architecture

Today `pudding` proves real-arithmetic math about *models* of our engine, while `v06_checkers` verifies integer gate logic over ~700 unverified lines of `certify_schur_block`. In the new PPL, flip the trust boundary: **make the optimizer untrusted and certificate-emitting.**

- **Layer A — One Semantic Theorem (Lean 4):** Give `ModelGraph` v2 a Lean measure denotation. Every exact rewrite instantiates a single interface:
  ```lean
  structure SoundRewrite (μ : Measure X) where
    ν : Measure Y
    K : Kernel Y X
    markov : IsMarkovKernel K
    sound  : ν.bind K = μ
  ```
  Composition is associativity of `bind`; `IsMarkovKernel` automatically preserves normalizing constants (model evidence).
- **Layer B — Per-Model Certificates:** Rules are proved *once* universally. On each compile, the untrusted optimizer emits a tiny witness (rule ID, theorem hash, algebraic PSD derivation, pre/post IR hashes).
  - A **tiny Rust checker** (verified via Anneal or Aeneas) replays every certificate on every compile.
  - Lean replays certificates in CI across the corpus and on demand under `--certified`.
  - Unproved rules are explicitly tagged `Tested`—usable by default, refused under `--certified`.
- **Layer C — Certified Lowering:** Prove generic reverse-AD sweep once given primitive VJP contracts; per-compile checks verify dependency order. Fused kernels (e.g., fused MLP) prove equality to their unfused IR expansion.
- **Layer D — Floating-Point Leaf Contracts:** Each leaf kernel declares domain, special-value behavior, and ULP/error bound. Pilot Lean's `FloatLib` (`interval`/`roundoff` tactics) and `FloatSpec` on `tanh`; until proved, test against MPFR and mark `Tested`.
- **Layer E — End-to-End Referee (The Independent Reference Interpreter):** Build a slow, simple Reference Interpreter directly from `Model` semantics with **zero shared kernels** *before* writing Pass 1. Retain the existing probe + 16-draw audit policy against it, plus Simulation-Based Calibration (SBC). Never present point-sampled audits as uniform TV bounds.

**Honest Certification Claim:** *"This program evaluates the measure denoted by your model, up to the listed leaf floating-point contracts."* (It makes no false claim about MCMC convergence, model adequacy, or `rustc`.)

### 6.3 Strict C-ABI Seam for Optional Verified Leaf Kernels (e.g., `Rattle`)

```c
/* Pure; no allocation, callbacks, or unwinding; non-aliasing caller-owned buffers.
   Preconditions: 32-byte alignment, AVX2+FMA, IEEE-754 round-to-nearest-even. */
int32_t nk_mlp_tanh_v1(const nk_mlp_desc* desc, const double* params,
                       double* value, double* grad, double* scratch, size_t scratch_len);
```

Start leaf experiments on `vmath::tanh`/`exp`, then `dot`/`axpy`, then the `8×4` GEMM microkernel. **Promote a `Rattle` leaf only if** it meets the contract, runs within 5% of the Rust kernel, links reproducibly into a glibc binary, and rebuilds from pinned sources. The Rust kernel always remains the portable fallback.

---

## 7. Execution Tiers & Multi-Language Distribution

### 7.1 Execution Tiers (Zero-LLVM Default)
1. **Tier 1 — Portable Static Reverse-AD (Default):** Precomputed `Program` tape, reusable worker-local scratch, precompiled numerical kernels. Zero compile latency, zero toolchain dependencies.
2. **Tier 2 — CPU SIMD Dispatch (Default):** Runtime AVX2 / AVX-512 / NEON dispatch for fused batched kernels (`plate_batch`, `fused_mlp`, vectorized `vmath`).
3. **Tier 3 — Selective Cranelift JIT (Opt-in / Auto-gated):** Only for hot residual loops with measured interpreter overhead, compiled only when expected remaining evaluations amortize compile time, keyed by compiler/plan/feature hash.
4. **Tier 4 — Optional LLVM AOT:** Only for repeatedly deployed production workloads.
5. **Tier 5 — GPU (v0.3+):** Targeted at large dense BNNs, batched chains, and particle populations (WGPU portable + CUDA/Metal specialized) with explicit precision contracts and CPU fallback.

### 7.2 Multi-Language Integration Matrix

| Surface | Distribution & UX |
| :--- | :--- |
| **Standalone `.num` (v0.1)** | Portable blockless language with hygienic modules/submodels, formatter (`numenomics fmt`), LSP (`numenomics-lsp` for VS Code/Positron/Neovim), and CLI (`check`/`explain`/`sample`/`bisect`/`audit`) |
| **R / `brms` (v0.1)** | Prebuilt binary `numenomics` package via **R-universe** (`model({ ... })` + `.num` loader + `export_num()`, reusing `numenomics-r` `posterior`/`stanfit`/interrupts); initial `brms` via frozen `import-stan`, direct formula lowering later |
| **Python (v0.1)** | Prebuilt `manylinux`/macOS/Windows `numenomics` wheels (`with model(...)` + `.num` loader + `export_num()`), zero-copy NumPy/Arrow buffers, `ArviZ` `InferenceData` output |
| **`.stan` (Frozen Importer)** | Freeze current `stanc --debug-mir` importer behind `import-stan` pinned to **one** `stanc` version (unifying the current 2.39/2.40 test fixtures), emitting IR v2 tagged `Assumed`; zero C++ on supported models, BridgeStan kept as reference oracle; **no `stanli` IR dependency** (`stanli` `capi.h` considered *only* later if R users need an optional no-C++ fallback evaluator for unsupported Stan models) |
| **PyMC (v0.3)** | Symbolic graph import *before* log-density flattening (preserving RVs, transforms, and coords), returning `ArviZ` groups |
| **Julia & Others** | Extend existing versioned C ABI ([`numenomics.h`](file:///home/m0hawk/.t3/worktrees/numenomics/t3-5e1f4df7-174ba8448fca8583/numenomics/bindings/numenomics-ffi/include/numenomics.h)) and [`Numenomics.jl`](file:///home/m0hawk/.t3/worktrees/numenomics/t3-5e1f4df7-174ba8448fca8583/numenomics/bindings/julia/src/Numenomics.jl) + thin `BlackJAX` / `nutpie` / `LogDensityProblems.jl` adapters |
| **Browser** | WASM compiler + Tier-1 portable evaluator + downloadable model artifacts |

---

## 8. Six Day-1 Traps & Non-Negotiable Rules

1. **Bijectors & Jacobians** (*Trap: double/missing Jacobians, parameterization-dependent MAP*): Only a `Bijector` emits a Jacobian (typed field, never `Potential`). `Density<Constrained>` ≠ `Density<Unconstrained>`. Support bounds are `Expr`s from Day 1 with topological ordering. Every bijector ships inverse, log-det, extreme-value round-trip tests, and a Lean lemma.
2. **AD Through Control Flow & ODEs** (*Trap: `0·∞` in untaken branches, warm-start statefulness, wrong adjoints*): Evaluation is a **pure function of `q`** (no warm-starting solvers across calls). No `while` at `Param` stage—use `scan`, guarded `select`, and registered implicit/ODE solvers. Differentiate the actual discretization (record adaptive steps for reverse pass). Solver/tolerance/step-limit are part of the model hash; failures return `Outcome::Fault`.
3. **Discrete Latents** (*Trap: exponential blowup or silent bad Gibbs*): `Finite(dim)` is first-class from Day 1. Eliminate within an explicit treewidth/memory budget or **refuse naming the offending clique**. Reconstruct via `Kernel` (FFBS/conditional sampling). Never silently fall back to Gibbs.
4. **Dimensions & Broadcasting** (*Trap: `(N,)` vs `(N,1)` silent `N×N` likelihood*): Broadcast strictly by `DimId` **identity**, never position or equal length. New dims appear only via `plate` or `expand`. Every `observe` must consume its declared plate dims exactly. Bounds checked once at data load via typed `IndexMap`s.
5. **Post-Rewrite Debugging** (*Trap: vanished parameters, mysterious divergences*): Preserve source spans (union on merge) through every pass. `explain()` logs fired **and** refused passes. Draws, summaries, and divergences report original names/coords. Plans depend only on types, shapes, and declared data facts—never incidental values like `y == 0`. Ship `optimize=0..7` and `bisect()`.
6. **Losing the Referee** (*Trap: silent miscompilation once BridgeStan is gone*): Build the zero-shared-kernel **Reference Interpreter** directly from `Model` semantics *before* implementing Pass 1, and enforce the same probe + draw differential audit against it on every test and `--audit` run.

---

## 9. Bootstrap Blueprint, Gated Roadmap & Decisive Benchmark

### 9.1 Repository Layout & Reuse Policy

Live directly inside the existing **`numenomics/`** Cargo workspace (with Lean 4 proofs in **`pudding/`**) rather than creating a separate repo:

```text
numenomics/
  docs/RFC-000-numenomics-ppl.md
  crates/
    numenomics-syntax/      .num lexer, parser, formatter, spans, hygienic module resolver
    numenomics-model/       ModelGraph v2: Model, Density<Frame>, LinOp, Rewrite
    numenomics-ref/         Zero-shared-kernel Reference Interpreter (the referee)
    numenomics-cert/        Certificate format + small verified Rust checker (Anneal / Aeneas target)
    numenomics-passes/      Fixed pass stack (0..7): symmetry, staging, discrete, LogQuad, charts, AD/fusion
    numenomics-lower/       Lowering to existing Program, ArrayMap, kernels, and Cascade Posterior
    numenomics-runtime/     Data binding, artifact cache, explain(), bisect(), reconstruction
    numenomics-stan-import/ Frozen stanc --debug-mir importer (single pinned stanc, Assumed evidence)
    numenomics-lsp/         Language server (hover dims/supports, inline explain diagnostics)
    numenomics-cli/         numenomics check | fmt | explain | sample | bisect | audit
    ... (existing numenomics-core, numenomics-kernels, numenomics-ir, numenomics-cascade, etc.)
  bindings/
    numenomics-r/           extendr binary package (R-universe), model({ ... }), export_num(), posterior/stanfit
    numenomics-py/          PyO3 wheels, with model(...), export_num(), ArviZ InferenceData
  spec/                     .num grammar, IR semantics, numerical & x86-64 Linux leaf FP contracts
  conformance/              Analytic models, 3-surface IR-hash parity suite, SBC, differential & corrupted-cert tests

pudding/
  lean/src/NumenomicsPPL/   Lean 4 IR v2 denotation + SoundRewrite glue referencing existing pudding lemmas
```

- **Reuse as-is:** `numenomics-kernels`, `Program`, `ArrayMap`, `plate_batch`, `fused_mlp`, `ode`, `wiener`, sparse/Schur/Woodbury numeric solvers, Cascade v0.8+, `pudding` math library.
- **Quarantine:** `stan_mir` → `import-stan` (`Evidence::Assumed`).
- **Do not port:** v1 `ModelGraph` struct, `requires_affine_peel` booleans, 7 parallel Gaussian specs, MIR pattern matchers.

### 9.2 Gated Build Plan (Mapped to v0.1 → v0.3)

| Gate | Release | Scope | Hard Exit Criterion |
| :---: | :---: | :--- | :--- |
| **Gate 1** | v0.1-alpha | IR v2 types, type checker, `.num` parser/printer (with hygienic modules), zero-shared-kernel Reference Interpreter, Lean denotation | Eight schools, horseshoe, GLMM, HMM, GP, and BNN parse and evaluate identically against analytic/reference values. |
| **Gate 2** | v0.1-beta | R `model({ ... })` + Python `with model(...)` builders + `export_num()` + end-to-end `LogQuad` elimination vertical slice (rule, Lean theorem, certificate, Rust checker, reconstruction, `explain()`) | **10,003 → 3 → 10,003** schools demo produces **byte-identical `Model` IR hashes** across `.num`, R, and Python, matches analytic marginal & conditional posteriors and Reference Interpreter, and deterministically rejects a corrupted certificate. |
| **Gate 3** | **v0.1** | Lowering to `numenomics` `Program`/`ArrayMap`/Cascade + R-universe binary package (`posterior`/`stanfit`) + Python PyO3 wheels (`ArviZ`) + CLI + `numenomics-lsp` | Native IR versions of the 37 white-box targets match the Stan-lifted path on log-density and gradient without invoking any MIR recognizer; clean-machine R and Python installs require zero C++. |
| **Gate 4** | **v0.2** | Discrete elimination (HMM), declared charts, `Set` symmetry, MLP lowering fusion; frozen `import-stan` (single pinned `stanc` version) + `brms` path; `.num` standard statistical module library (`gp`, `priors`, `bnn`) | Published coverage report across the 57-target corpus; zero-C++ install and sampling on clean R and Python machines. |
| **Gate 5** | **v0.3** | Residual `Neck-Pencil` on top of declared charts; PyMC symbolic importer; WASM build; measured Cranelift JIT or GPU prototype; optional `stanli` C-API fallback evaluator *only if* R users demand no-C++ unsupported Stan fallback | Second killer workload (fused hierarchical BNN) shows net win over Cascade with structural passes off; zero regression vs. Neck-Pencil alone. |
| **Gate 6** | v0.3+ | Leaf FP proof pilot (`tanh`) on **x86-64 Linux** in Lean (`FloatLib`/`FloatSpec`) and separately in `Rattle` behind the C-ABI seam (non-x86-64 platforms labeled `Tested`) | Reproducible build & benchmark parity (within 5% of Rust) before promoting any `Rattle` leaf. |

> [!CAUTION]
> **Gate 2 Stop Condition:** If Gate 2 requires more trusted code in the certificate checker than the rewrite rule it certifies, stop and redesign the certificate format before adding a second rewrite rule.

### 9.3 Strict Non-Goals Through v0.3
- Full Stan, PyMC, or Julia language compatibility.
- Arbitrary host-language callbacks inside density evaluation.
- General dynamic-trace PPL (unbounded recursion, parameter-dependent allocations).
- Writing a new inference engine, tensor library, or dense BLAS from scratch.
- Mandatory LLVM, mandatory JIT, GPU-first runtime, or silent reduced precision.
- Silently substituting approximate inference (VI/Laplace) for exact rewrites.

### 9.4 The Decisive 3-Way Benchmark
To isolate the value of the new PPL/compiler from Cascade's existing sampler advantage, benchmark three configurations of every model on identical Cascade settings:
1. **Stan / BridgeStan + Cascade** (current baseline).
2. **Native PPL + Cascade (`optimize=0`, structural passes off)** — isolates compilation/AD/staging speed.
3. **Native PPL + Cascade (full passes on)** — isolates exact measure-level elimination, fusion, and symmetry folding.

Report cold-start latency, data-binding time, density+grad latency, memory, reconstruction cost, Bias-ESS/s, and R-hat/divergence quality.

---

## 10. Locked Decisions & Ready-to-Start Checklist

All architectural open questions are now resolved:

| Decision | Locked Choice |
| :--- | :--- |
| **Brand & Extension** | Unified **`numenomics`** platform (R package, Python package, CLI); **`.num`** file extension (`.numen` as zero-collision fallback; **not** `.nn`) |
| **v0.1 Frontends** | **Standalone `.num` (semantic owner, hygienic modules, formatter, LSP) + R `model({ ... })` + Python `with model(...)`** all in v0.1, enforced by byte-identical `Model` IR hash conformance and `export_num()` eject |
| **Stan & `stanli`** | **`stanli` dropped** from core plan; `stanc --debug-mir` frozen behind `numenomics-stan-import` with one pinned `stanc` version and BridgeStan as its reference |
| **Certification Target** | **x86-64 Linux** for `--certified` leaf FP/SIMD contracts (macOS/ARM64/WASM labeled `Tested`); algebraic `SoundRewrite` certificates run identically on all platforms |

**Immediate Day-1 Kickoff:** Commit `numenomics/docs/RFC-000-numenomics-ppl.md`, scaffold the new workspace crates (`numenomics-syntax`, `numenomics-model`, `numenomics-ref`) and `pudding/lean/src/NumenomicsPPL/`, and drive straight to **Gate 1** (six canonical models—eight schools, horseshoe, GLMM, HMM, GP, and BNN—parsing from `.num` and evaluating cleanly in the zero-shared-kernel Reference Interpreter).

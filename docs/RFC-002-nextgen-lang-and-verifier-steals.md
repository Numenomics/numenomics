# RFC-002: Next-Gen Language, Compiler & Verifier Steals (Gate 9 Survey)

> **Status:** Draft addendum to [RFC-000](./RFC-000-numenomics-ppl.md) and [RFC-001](./RFC-001-ecosystem-and-agent-ux.md).
> **Scope:** Grounded technical survey of six 2025–2026 projects mapped to **Numenomics PPL v2** (`numenomics/crates/*` + `pudding/lean/src/NumenomicsPPL/*`).

---

## Executive Matrix

| Project | Stack / Status (2025–2026) | Core Idea | Steal? | Primary Numenomics Target |
| :--- | :--- | :--- | :--- | :--- |
| **[`notrabbits/rattle-couplet`](https://github.com/notrabbits/rattle-couplet)** | Python 3.11+ + Bazel tool over `anthropics/rattle` / AnTT | Contract **uniqueness ("tight vs. loose")** checking + accepted-weakness ledger (`couplet.ledger.json`) | **Yes (high)** | `numenomics-cert`, `numenomics-passes`, `numenomics-cli` (`audit`) |
| **[`lang.foundation`](https://lang.foundation/)** ([`mirkobrombin/foundation-lang`](https://github.com/mirkobrombin/foundation-lang)) | Self-hosted compiler (`foundationc`, v1.5.1+), LLVM + C11 + Forge WIP | Explicit ownership modes + compile-time app contracts (`state_machine`, DI, routes) + single FIR | **Selective** | `numenomics-model`, `numenomics-lower`, `numenomics-lsp` |
| **[`rysana-os/ftlc`](https://github.com/rysana-os/ftlc)** | C23/C++23 compiler (MIT + runtime exception, 2026) | Single-pass whole-program compilation (headers read once, no separate assembler/linker) | **Selective** | `numenomics-lower`, `numenomics-cli` (Tier 2/3 latency) |
| **[`keithadler/tenet`](https://github.com/keithadler/tenet)** (+ `tenet-jvm`) | Independent Lean 4 kernel in C# (.NET) / Java (MIT/Apache-2.0) | Zero-shared-code `lean4export` NDJSON re-checker + rule-by-rule `docs/specification.md` | **Yes (medium)** | `pudding/lean/`, `numenomics-cert` |
| **[`vjeux/slean`](https://github.com/vjeux/slean)** | Pure-Rust drop-in Lean 4 toolchain (single multi-call binary) | Multi-version Lean 4.33–4.37 parity, validated `.slean` cache, Cranelift JIT/AOT, `unsafe-report` | **Yes (high)** | `pudding/lean/`, `numenomics-lower`, CI / `xtask` |
| **[`google/anneal`](https://github.com/google/anneal)** | Rust MIR → Lean 4 verifier (`0.2.0-alpha`, Profile v1/v2) | Structured JSON verification receipts, tiny `trusted/` TCB, AI-agent threat model & sandboxing | **Yes (very high)** | `numenomics-cert`, `numenomics-kernels`, `numenomics-cli` |

---

## 1. `notrabbits/rattle-couplet`

### What it is
An unofficial community utility (`github.com/notrabbits/rattle-couplet`) built on top of Anthropic's **Rattle** research preview (a Rust-like systems language verified by the **AnTT** dependent type theory proof assistant). It requires Python 3.11+ and Bazel/Bazelisk on top of a built Rattle checkout.

Rattle can prove that a function satisfies its `ensures` contract, yet still let a *weak* or vacuous contract pass (allowing multiple distinct outputs for the same input). Couplet checks **contract uniqueness**:
- Classifies each function as **`tight`** (no two distinct outputs satisfy the contract for the same input), **`loose`** (produces an input with competing valid outputs checked by AnTT), or **`unknown`**.
- Supports CLI verbs `couplet check`, `couplet strengthen --ensures '<cond>'`, and `couplet accept <fn> --reason "..."`, plus JSON output for CI.
- Tracks explicitly accepted weak contracts in a persistent **`couplet.ledger.json`** (overrideable via `COUPLET_LEDGER`); if an accepted function's contract later changes, its status flips to **`REVISED`**.

### What to steal / adopt
1. **Uniqueness / non-vacuity checks for certificates & rewrites (`numenomics-cert`, `numenomics-passes`):** Today our Tono checker (`numenomics-cert/src/tono.rs`) verifies that a proof script entails a side-condition (e.g., `1/tau^2 + n_g/sigma^2 > 0`), and `SoundRewrite.lean` proves `ν.bind K = μ`. Neither automatically guards against *weak/degenerate* rewrite specs or passes that emit trivially satisfied obligations (e.g., `Evidence::Assumed` hiding an under-constrained Stan import or a guard that silently narrows support). A Couplet-style `tight` / `loose` / `assumed` audit checks whether each rewrite witness uniquely pins down the eliminated parameter's conditional/marginal parameters (mean, precision, normalizing constant) rather than merely asserting positivity.
2. **Signed-off Assumption Ledger (`numenomics-assumptions.ledger.json`):** Mirror `couplet.ledger.json` for `Evidence::Assumed { by: "stan-import" }` and any unproved/relaxed pass obligations. When a model's canonical SHA-256 hash (`numenomics-model/src/hash.rs`) changes, previously accepted assumptions automatically transition to **`REVISED`** in `numenomics audit --json` and `num_audit` MCP responses, failing CI until re-reviewed or discharged.

### What to skip
- Do **not** adopt Bazel, Python wrapper scripts, or Rattle/AnTT itself. We already have a pure-Rust certificate checker and Lean 4.37 (`SoundRewrite.lean`), which covers measure theory directly—something AnTT does not currently replace for us.

---

## 2. `lang.foundation` (`mirkobrombin/foundation-lang`)

### What it is
**Foundation** is a compiled, self-hosted language (`foundationc`, e.g., v1.5.1+) with explicit ownership modes (plain = read-only borrow, `&` = exclusive mutable borrow, `$` = move) and compile-time checks for application-level contracts (`state_machine`, DI bindings, `@web.Route`) embedded directly in the source grammar. After type and ownership checking, it lowers into a single **Foundation IR (FIR)** carrying typed control flow, ownership transfers, scope cleanup, and suspension semantics. Backends lower from FIR with shared semantics: **LLVM** (default), **C11** (`--backend c`), and an in-development native backend (**Forge**) written in Foundation itself. Release builds bootstrap through a prior SDK via C11 and verify identical C output across stages.

### What to steal / adopt
1. **First-class `state_machine` / contract-graph export (`numenomics-model`, `numenomics-lsp`):** Foundation validates `state_machine` transitions (`on Submit from Draft to Submitted`) directly in the compiler and generates diagrams from the AST. We can apply that exact discipline to **HMM / discrete-state models** (`numenomics-passes/src/hmm_marginal.rs`) and **Cascade stage transitions** (`numenomics-kernels/src/stage.rs`): validate transition-matrix dimensions, absorbing/unreachable states, and guard facts in `numenomics-model/src/check.rs`, and expose AST-derived Mermaid/Graphviz views via `numenomics explain` and `numenomics-lsp`.
2. **Stage-equivalence / dual-backend parity discipline (`numenomics-lower`):** Foundation checks identical semantics across LLVM and C11 lowered from one FIR. We already lower from one `Model` / `Density` plan to both the CPU fused loop and `vec4<u32>` bytecode (`numenomics-lower/src/bytecode.rs`). Formalizing a single differential parity test comparing CPU fused evaluator vs. `vec4<u32>` bytecode interpreter vs. `numenomics-ref` on every model fixture locks down that invariant as backends multiply (e.g., WGSL / optional Tier 3 JIT).
3. **Structured diagnostic excerpts with error codes:** Foundation's diagnostic format (location, error code, descriptive message, context lines, missing-binding hints) aligns with our `N30` guard diagnostics—extending the same crisp template across all `numenomics-model::check` and `numenomics-stan-import` errors keeps both human CLI and agent MCP loops uniform.

### What to skip
- Do **not** adopt Foundation's web/DI/application-contract syntax (`@web.Route`, service containers) or C11-only self-hosting bootstrap—Numenomics is a statistical compiler in Rust, not a general-purpose web framework language.
- Do **not** add LLVM as a default backend (RFC-001 already rejected that to preserve zero-C++-wait sub-10ms UX).

---

## 3. `rysana-os/ftlc`

### What it is
**FTLC** (*Faster Than Light Compiler*, `github.com/rysana-os/ftlc`, MIT License with runtime exception; third-party math routines from LLVM libc / Arm Optimized Routines under Apache-2.0 with LLVM exceptions) is a 2026 C23/C++23 compiler with its own built-in runtime and standard library. It targets **x86-64**, **ARM64**, and **WebAssembly** and includes a browser playground.

Its core bet is eliminating multi-stage pipeline distance: instead of compiling separate translation units, re-parsing headers repeatedly, emitting `.o` files, and invoking external assemblers/linkers, FTLC compiles all supplied sources together (reading each header once) and emits binaries directly—achieving orders-of-magnitude faster clean builds in exchange for dropping legacy C/C++ idioms.

### What to steal / adopt
1. **Zero-pipeline "read once, link never" compilation ethos (`numenomics-lower`, `numenomics-cli`):** This validates and sharpens our existing no-C++/no-linker competitive edge over Stan (`cmdstan`). When importing multi-file Stan/PyMC projects or `.num` modules with shared priors/libraries, parse and intern headers/modules *once* into the canonical `Model` arena (`numenomics-lower/src/arena.rs`) and go straight to `vec4<u32>` bytecode or fused CPU execution with zero intermediate disk serialization or external linker invocation.
2. **In-browser Wasm playground parity:** FTLC ships a browser playground on top of its Wasm target. Pairing `bindings/numenomics-wasm` with the Astro Starlight docs (`site/`) so every Rosetta Stone example executes sub-10ms in-browser with zero install would mirror FTLC's strongest adoption hook.
3. **Runtime-exception licensing awareness (if embedding C math routines):** If we ever consider vendoring external scalar math routines (e.g., for GPU/Wasm parity), notice FTLC's clean split: MIT + explicit runtime exception for generated artifacts, Apache-2.0-with-LLVM-exception for vendored LLVM libc / Arm Optimized Routines.

### What to skip
- Do **not** depend on FTLC as a C23/C++23 backend or compile-time tool for Numenomics. Numenomics deliberately eliminates C/C++ compilation from the hot path, and FTLC's subset restrictions/rapidly evolving internals make it a poor foundation compared to pure Rust + `vec4<u32>` + optional Cranelift/copy-and-patch JIT.

---

## 4. `keithadler/tenet` (and `tenet-jvm`)

### What it is
**Tenet** (`github.com/keithadler/tenet`, MIT/Apache-2.0) is an independent, zero-shared-code implementation of the **Lean 4 kernel** written in C# (.NET), with a dependency-free Java sibling (`keithadler/tenet-jvm`). It consumes NDJSON declaration exports emitted by Lean's official **`lean4export`** tool and re-checks every declaration from scratch: expressions, universe levels, environments, type inference, definitional equality (with failed-check caching and multi-threaded checking), quotients, native literals (`Nat`, `String`), and mutual/nested inductive types (independently checking positivity, universe constraints, and parameter uniformity, and *regenerating its own recursors and computation rules* to compare against the export).

It scales to full libraries (`Init`, `Std`, **Mathlib**), passes tests from the Lean Kernel Arena, and ships a rule-by-rule **`docs/specification.md`** linking every implemented judgment to its upstream Lean counterpart.

### What to steal / adopt
1. **Rule-by-rule kernel specification (`numenomics-cert/docs/specification.md`):** Directly copy Tenet's `docs/specification.md` pattern for `numenomics-cert/src/tono.rs` and `checker.rs`. Map every opcode (`OP_ASSUME`, `OP_FARKAS_COMBINE`, `OP_POS_INV_SQ`, `OP_NONNEG_DIV_SQ`, `OP_ASSERT_GOAL`), every `TonoAtomKind`, and every certificate witness field (`LogQuadBlockDiagWitness`, `NonCenter`, `HmmMarginal`) rule-by-rule to its corresponding lemma in `pudding/lean/src/NumenomicsPPL/{SoundRewrite,IR,LogQuad,NonCenter,HmmMarginal}.lean`.
2. **Independent export re-checking + failed-check caching (`pudding/lean/` CI):** Running `lean4export` on `pudding/lean/` and verifying the NDJSON export with an *independent* checker (either Tenet or `slean`'s `leanchecker`) ensures our `SoundRewrite`, `LogQuad`, `NonCenter`, and `HmmMarginal` proofs aren't silently relying on a single kernel quirk. In addition, Tenet's "regenerate derived rules and compare" discipline mirrors how `numenomics-cert/src/checker.rs` should independently recompute the post-rewrite canonical factor hash rather than trusting pass-supplied summary metadata.
3. **NDJSON plain-text proof export format:** Just as `lean4export` enables multiple independent verifiers (Lean C++, Tenet .NET, Tenet JVM, `slean` Rust), documenting a stable, line-delimited JSON export for `numenomics-cert` bundles lets external tools audit Numenomics rewrite certificates without linking our Rust crates.

### What to skip
- Do **not** add a .NET or Java runtime dependency to Numenomics's default developer loop or CI hot path; keep Tenet strictly as an optional external CI cross-check stage if desired, since Rust-native verification (`numenomics-cert`, `slean`) matches our toolchain better.

---

## 5. `vjeux/slean`

### What it is
**`slean`** (`github.com/vjeux/slean`, by Christopher Chedeau / vjeux) is an experimental, **pure-Rust, drop-in replacement toolchain for Lean 4** packaged as a single multi-call binary replacing `lean`, `lake`, `leanc`, `leanchecker`, `leanexport`, `leanir`, and `repl`—with zero stock-Lean bootstrap dependency. It tracks multiple upstream Lean 4 versions (e.g., v4.33.1 through v4.37.0) and reimplements the parser, environment, elaborator, type-class search, `simp`, `grind`, `bv_decide`, LCNF/IR compiler, bytecode interpreter, **Cranelift JIT/AOT**, Lake, language server, REPL, and kernel.

Notably relevant engineering practices in the repo:
- **Validated binary module cache (`.slean`):** Unlike stock `.olean`, `.slean` structurally validates pointer bounds, object tags, sizes, alignments, and array headers before reading; downloaded archives strip foreign native shared libraries so untrusted native code isn't `dlopen`'d.
- **Cranelift JIT/AOT instead of C toolchain + `dlopen`:** Compiles pure Lean code natively inside Rust for fast, cross-platform execution.
- **RFC-2119 spec-driven design (`specs/`):** Organizes requirements and verification plans into numbered spec directories (`001-compatibility/`, `010-kernel-runtime/`, `020-elaborator-tactics/`).
- **Audited safety gate (`SAFETY.md` + `cargo xtask unsafe-report --check`):** Tracks and enforces minimal, audited `unsafe` usage automatically in CI.

### What to steal / adopt
1. **Structural bounds validation for serialized artifacts (`numenomics-cert`, `numenomics-lower/src/fit.rs`):** Before deserializing or replaying any external `.numfit` artifact, Tono word-array certificate, or `vec4<u32>` bytecode stream, run an upfront structural validator (magic, version, slice bounds, opcode tags, alignment, overflow checks—just like `.slean` validates regions before trusting offsets). Zero-panic, zero-UB parsing of untrusted certificates/fits.
2. **Automated `unsafe` audit gate (`cargo xtask unsafe-report --check`):** Enforce Numenomics's pure-safe-Rust invariant mechanically in CI across all compiler/verifier crates (and flag any future `unsafe` inside `numenomics-kernels` / `numenomics-gpu` with mandatory `SAFETY.md` justifications).
3. **Second-kernel cross-check for `pudding/lean/` (Lean 4.37):** Because `slean` targets Lean 4.33.1–4.37.0 (matching our Lean 4.37 proofs!), we can run `slean`'s `leanchecker` in CI as an independent Rust-native second opinion on `NumenomicsPPL` proofs (note: `slean` itself is experimental and even runs soundness bug bounties, so treat it as a *cross-check*, never a replacement for stock Lean 4.37 yet).
4. **Cranelift as a concrete Tier 3 candidate (`numenomics-lower`):** Rather than rolling a bespoke backend from scratch or depending on LLVM, `slean` proves Cranelift is a mature pure-Rust JIT/AOT path for lowering typed IR (`vec4<u32>` / `Density<Frame>`) without a C toolchain.

### What to skip
- Do **not** migrate `pudding/lean/` development off stock Lean 4.37 onto `slean` yet—`slean` is explicitly experimental and still hardening soundness parity. Wait until it stabilizes, using it only for optional CI cross-checking and design inspiration.
- Do **not** reimplement a Lean elaborator or tactic engine inside Numenomics.

---

## 6. `google/anneal`

### What it is
**Google Anneal** (`github.com/google/anneal`, `0.2.0-alpha`, alpha/Stage 0–1) is an open-source formal verification toolkit for Rust built on **Lean 4**. It aims to verify both `unsafe` Rust blocks and custom functional correctness properties beyond Rust's type system via `cargo anneal verify`.

Key architectural mechanisms:
- **MIR capture:** Captures `rustc`'s Mid-level Intermediate Representation (MIR) alongside compiler flags and target layouts—verifying what the compiler *actually built* rather than surface syntax.
- **Mechanized Lean 4 semantics + `lean-miri` / `MiniRust`:** Lowers MIR to Lean data types with refinement and fault-equivalence proofs against `lean-miri` and `MiniRust`. Supports scoped **Profiles**: **Profile v1** (pointer-free scalar subset) and experimental **Profile v2** (arrays, slices, raw pointers).
- **Decoupled Specs & Structured JSON Receipts:** Specs (`Spec.lean`) and proofs (`Proof.lean`) live separately from Rust source. On completion, Anneal emits a structured **JSON verification receipt** capturing configuration scope, input digests, compiler flags, trust relaxations, and explicitly separating what was **proven**, **assumed**, and **unverified**.
- **Minimal `trusted/` TCB + AI-agent threat model:** Explicitly defends against AI coding agents attempting to "reward-hack" verification exit codes (weakening specs, injecting axioms, or mutating the harness). Isolates proof search from proof checking using Linux sandboxes (`bwrap` or Landlock/seccomp) around a small, auditable `trusted/` core.

### What to steal / adopt
1. **First-class Verification Receipts (`numenomics-cert`, `numenomics-cli`, `num_audit`):** Upgrade `numenomics audit --json` from a pass/fail + digest list to an **Anneal-style structured Verification Receipt** (`receipt_version`, `model_hash`, `compiler_flags`, `profile`, `proven_obligations[]`, `assumed_obligations[]` with source/reason, `unverified_components[]`, `trust_relaxations[]`, and `lean_theorem_refs[]`). Combine with `rattle-couplet`'s ledger (`REVISED` status on hash drift) so humans and AI agents get one honest ledger of *exactly* what is proven vs. assumed.
2. **Scoped Verification Profiles (`numenomics-cert`, `numenomics-kernels`):** Adopt Anneal's **Profile v1 / Profile v2** staging explicitly:
   - *Numenomics Profile v1 (scalar/pure-safe)*: `numenomics-cert/src/tono.rs` arithmetic checker and scalar density/bijector kernels in `numenomics-kernels` (e.g., `philox.rs`, scalar log-prob/grad terms).
   - *Numenomics Profile v2 (slice/index)*: SoA indexers (`soa_index.rs`, `slot_pool.rs`) and fused `vec4<u32>` dispatch loops (`numenomics-lower/src/bytecode.rs`).
3. **Explicit `trusted/` TCB boundary & anti-reward-hacking audit (`numenomics-cert`, CI):** Separate the minimal trusted checking core (`numenomics-cert/src/{tono,checker}.rs` + `pudding/lean/src/NumenomicsPPL/SoundRewrite.lean`) from untrusted pass/search code (`numenomics-passes/*`, `numenomics-stan-import/*`, agent-generated `.num` or `.lean` patches). Add a lightweight pre-flight spec/axiom auditor in CI that rejects `sorry`, `admit`, custom `axiom`, or unlogged `Evidence::Assumed` additions in proof-producing PRs.
4. **Operational constraint (Colab safety):** Per environment policy, **never run `cargo-anneal`, `bwrap`, or `unshare` on Google Colab** (containers lack unprivileged user-namespace containment and trigger automated VM termination/denylisting). Run `cargo-anneal verify` exclusively on **GitHub Actions CI or a real Linux host**.

### What to skip
- Do **not** block Gate 8/9 releases on `google/anneal` proving our entire 20-crate workspace—it is `0.2.0-alpha` and Profile v1 only covers a pointer-free scalar subset. Target small, high-value pure scalar functions in `numenomics-cert` (`TonoLinearFact::is_satisfied_by`, overflow-checked helpers) and `numenomics-kernels` first.

---

## Prioritized Gate 9 Actionable Picks

Ordered by leverage-to-effort ratio for Numenomics PPL v2:

1. **[P0 — Small] Anneal-Style Verification Receipt + Couplet Assumption Ledger (`numenomics-cert`, `numenomics-cli`)**
   - Extend `numenomics audit --json` / MCP `num_audit` to emit a canonical JSON Verification Receipt separating `proven`, `assumed`, and `unverified` obligations alongside `model_hash`, compiler flags, `profile`, and `lean_theorem_refs`.
   - Pair it with an optional `numenomics.ledger.json` (modeled on `couplet.ledger.json`) that records accepted `Evidence::Assumed` entries (e.g., `stan-import`, unproved passes) and automatically flags them `REVISED` whenever the canonical `Model` SHA-256 changes.
   - *Done when:* CI catches unacknowledged assumptions and hash-drifted acceptances with a crisp JSON diff.

2. **[P0 — Small] Tono ↔ Lean Rule-by-Rule `specification.md` + CI Axiom/Unsafe Gates (`numenomics-cert`, CI)**
   - Add `numenomics/crates/numenomics-cert/docs/specification.md` (Tenet pattern) mapping every `OP_*` opcode, `TonoAtomKind`, and witness struct field to its exact Lean 4 theorem in `pudding/lean/src/NumenomicsPPL/`.
   - Add CI checks enforcing: (a) zero `sorry`/`admit`/unapproved `axiom` in `pudding/lean/`, (b) `cargo xtask unsafe-report --check` (the `slean` pattern) verifying zero `unsafe` in compiler/verifier crates, and (c) upfront structural bounds validation on `.numfit`, Tono certificates, and `vec4<u32>` bytecode inputs.
   - *Done when:* Any divergence between Rust checker rules, Lean specs, or `unsafe`/axiom budgets fails CI immediately.

3. **[P1 — Medium] Tightness / Non-Vacuity Audits for Rewrite Witnesses (`numenomics-cert`, `numenomics-passes`)**
   - Adopt `rattle-couplet`'s core insight in `numenomics-cert/src/checker.rs`: prove not only that a pass witness satisfies a positivity guard, but that the replacement marginal/transform factor **uniquely** determines the eliminated variable's distribution parameters (no under-constrained wildcards or dropped support checks) and recompute the canonical post-rewrite factor hash inside the trusted checker (Tenet pattern).
   - *Done when:* Synthetic "weak/vacuous witness" negative unit tests are rejected by `checker.rs` with structured diagnostic codes.

4. **[P1 — Medium] `cargo-anneal` Profile v1 Pilot on Real Linux / GitHub Actions CI (`numenomics-cert`, `numenomics-kernels`)**
   - Wire an opt-in CI job (real Linux runner only—**never Colab**, no `bwrap` on Colab) running `cargo-anneal` (`0.2.0-alpha`) on a tiny, pointer-free scalar slice: e.g., `TonoLinearFact` overflow-checked arithmetic helpers and scalar `numenomics-kernels` primitives (`philox.rs` or scalar log-density checks), publishing the resulting Anneal JSON receipt as a CI artifact alongside our `numenomics-cert` receipt.
   - *Done when:* At least 2–3 trusted scalar functions carry machine-checked `Spec.lean` / `Proof.lean` receipts linked from `numenomics-cert/docs/specification.md`.

5. **[P2 — Medium] Second-Kernel CI Cross-Check (`slean` / `tenet`) + Optional Cranelift Tier 3 Exploration (`pudding/lean/`, `numenomics-lower`)**
   - Add a non-blocking nightly CI job that runs `lean4export` + `tenet` (or `slean`'s `leanchecker`, matching Lean 4.37) over `pudding/lean/src/NumenomicsPPL/` as a zero-shared-code soundness cross-check.
   - Scope a lightweight prototype behind `numenomics-lower`'s existing evaluator trait testing **Cranelift** (the `slean` backend pattern) vs. fused L1-tiled CPU loops vs. `vec4<u32>` bytecode parity (the Foundation single-FIR dual-backend pattern), gated on zero regression in compile+sample latency.
   - *Done when:* Nightly independent kernel check passes green and Tier 3 latency/complexity trade-offs are measured against our sub-10ms Tier 2 baseline.

---

## Addendum (Wave 2 Survey — Dec 2026)

### Wave 1 Items Shipped (Gates 9–11)

Before surveying Wave 2, the following Wave 1 picks from this RFC have shipped:
- **`VerificationReceipt` + NDJSON streaming export:** `numenomics-cert/src/receipt.rs` implements `VerificationReceipt` (`numenomics-receipt/v1`) and `VerificationReceipt::to_ndjson()`, separating `proven`, `assumed`, and `unverified` obligations under a deterministic pure-Rust SHA-256 `receipt_digest`. Exposed via `numenomics audit --receipt` / `--ndjson` and MCP `num_audit`.
- **`AssumptionLedger`:** `numenomics-cert/src/receipt.rs` implements `AssumptionLedger` (`numenomics-ledger/v1`) backed by a deterministic `BTreeMap`, reconciling accepted `Evidence::Assumed` entries and flagging hash drift as `REVISED` via `numenomics audit --ledger <path.json>`.
- **Rule-by-rule `specification.md`:** `numenomics/crates/numenomics-cert/docs/specification.md` documents the `numenomics-cert` TCB rules, `VerificationReceipt`/`AssumptionLedger` contracts, and bounded Tono flat word-array limits.
- **Zero-`unsafe` CI gate:** `numenomics/.github/workflows/ppl-v2-ci.yml` runs the PPL v2 crate test suite including the zero-`unsafe` gate alongside `clippy -D warnings` and `rustfmt --check`.
- **`slean` PR / Lean 4 `main` 2-tier CI split:** Separates fast PR-level `slean` cross-checking from full stock Lean 4 verification on `main`, keeping PR latency low without relaxing stock Lean 4 soundness on the default branch.

### Wave 2 Summary Matrix

| Project | Stack / Focus (Dec 2026) | Headline Result / Idea | Decision | Primary Numenomics Target |
| :--- | :--- | :--- | :--- | :--- |
| **[`kevinheavey/bald`](https://github.com/kevinheavey/bald)** | Pure-Rust incremental linker (+ `bald-wasm`) | `1.60×` vs `mold` (ELF), `4.84×` vs `lld` (WASM), `1.65×` vs Apple `ld`, `2.31×` vs RAD (PE/COFF) | **Adopt directly** | Local dev & CI link loops, `numenomics-wasm` release builds (fallback: `mold`/`lld`) |
| **[`cargopete/bloodrust`](https://github.com/cargopete/bloodrust)** | Extreme-performance Rust stack | Cranelift + `bald`/`mold` dev loop, ThinLTO/PGO/BOLT release, `score --json`, `gate --json`, `card --svg` speedup receipts | **Adopted in Gate 12** | `numenomics bench --card --svg`, PGO + `bald` release tuning notes |
| **[`kovalang.org`](https://kovalang.org/)** | Self-hosted No-GC / No-LLVM native language | 421k LOC in 13s on 1 core, explicit capabilities & call-site mutation/move markers, `kstash` shared cache, `kova doc` | **Adopted in Gate 12** | `numenomics doc [topic]` + MCP `num_doc`; queued `Model::content_hash()` shared cache |
| **`arXiv:2612.41299`** | Quantum complexity paper (Childs & Gilani, Dec 2026) | *A Superquadratic Quantum Speedup in the Random Oracle Model* — $\Omega(T^{2+\delta})$ query lower bound | **Skipped** | Outside classical Bayesian PPL scope |

### 7. `kevinheavey/bald`

A pure-Rust incremental linker covering all four major executable formats with strong measured speedups: **`1.60×` vs `mold` on ELF**, **`4.84×` vs `lld` on WebAssembly**, **`1.65×` vs Apple `ld` on Mach-O**, and **`2.31×` vs RAD on PE/COFF**.

- **Decision — Adopt directly (with fallback):** Use `bald` for local dev link loops and `bald-wasm` specifically for `numenomics-wasm` release builds, falling back gracefully to `mold` or `lld` when `bald` is not installed.
- **CI discipline:** Do **not** add an unpinned external download into `ppl-v2-ci.yml`; keep the optional `bald` / `bald-wasm` recipe documented in workflow comments so CI stays offline-friendly, SHA-pinned, and `zizmor`-clean.

### 8. `cargopete/bloodrust`

An extreme-performance Rust engineering stack pairing a fast dev loop (Cranelift + `bald`/`mold`) with tuned release builds (ThinLTO, PGO, BOLT) and verifiable benchmark workflows (`score --json`, `gate --json`, and `card --svg` speedup receipts).

- **Decision — Adopted in Gate 12:**
  - Ship `numenomics bench --card --svg` emitting verifiable **speedup receipts** that pair `optimize=0` vs `optimize=6` median timings with live `RefInterpreter` parity `PASS`, certificate verification counts, hardware tag, and a reproducible command line.
  - Document the optional PGO + `bald` release build recipe alongside CI workflow comments.
- **What to skip:** Skip Blood C-FFI hot kernels to preserve Numenomics's zero-`unsafe` parity across native Rust, `numenomics-wasm`, Python (PyO3), and R (`extendr`).

### 9. `kovalang.org`

A self-hosted, No-GC, No-LLVM native language targeting fast single-core compile throughput (reported **421k LOC in 13s on 1 core**), explicit capability tracking and call-site mutation/move markers, a content-addressed shared cache (`kstash`), and built-in offline documentation (`kova doc`).

- **Decision — Adopted in Gate 12:**
  - Ship built-in offline **`numenomics doc [topic] [--json]`** and MCP **`num_doc`** so both humans and coding agents can learn `.num` syntax, distributions, passes, diagnostics, workflows, and importers directly from the compiled binary with zero network access.
- **Queued follow-up:** Mirror `kstash` with a **`Model::content_hash()`-keyed shared compile/SBC cache** so repeated `check`/`explain`/`sbc` runs across worktrees and agent sessions reuse verified artifacts safely.
- **What to skip:** Do not adopt Kova itself as an implementation language; Numenomics stays pure Rust to preserve PyO3, `extendr`, and `wasm-bindgen` bindings.

### 10. `arXiv:2612.41299`

*A Superquadratic Quantum Speedup in the Random Oracle Model* (Childs & Gilani, Dec 2026) establishes a quantum query complexity result with an $\Omega(T^{2+\delta})$ lower bound in the random oracle model.

- **Decision — Skipped:** Purely theoretical quantum query complexity outside the scope of classical Bayesian PPL compilation, verification, and MCMC sampling.

---

## Sources
- [`notrabbits/rattle-couplet`](https://github.com/notrabbits/rattle-couplet) (community contract-uniqueness checker for `anthropics/rattle` / AnTT)
- [`lang.foundation`](https://lang.foundation/) / [`mirkobrombin/foundation-lang`](https://github.com/mirkobrombin/foundation-lang)
- [`rysana-os/ftlc`](https://github.com/rysana-os/ftlc) / [rysana.com](https://rysana.com/)
- [`keithadler/tenet`](https://github.com/keithadler/tenet) / [`keithadler/tenet-jvm`](https://github.com/keithadler/tenet-jvm)
- [`vjeux/slean`](https://github.com/vjeux/slean)
- [`google/anneal`](https://github.com/google/anneal)
- [`kevinheavey/bald`](https://github.com/kevinheavey/bald)
- [`cargopete/bloodrust`](https://github.com/cargopete/bloodrust)
- [`kovalang.org`](https://kovalang.org/)
- `arXiv:2612.41299` (*A Superquadratic Quantum Speedup in the Random Oracle Model*, Childs & Gilani, Dec 2026)

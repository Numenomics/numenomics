# RFC-001: Verification Stack, Applied Workflows, Migration Layers, Megakernels & Agent-First UX

> **Status:** Addendum to [RFC-000](./RFC-000-numenomics-ppl.md) (locked in alongside the v0.5 PPL v2 slice).

RFC-000 established Numenomics's core moat: a structure-preserving `.num` language lowering into a 3-level typed IR (`Model → Density<Frame> → Program`) with proof-carrying rewrites and Cascade geometry. This addendum locks in five concrete design decisions governing verification, applied modeling workflows, ecosystem migration, sub-10ms execution, and agent-first tooling.

---

## 1. Next-Gen Verification & Language Validation Stack

We deliberately avoid legacy split-world formal stacks (e.g., Coq + FPTaylor + unverified C glue). Instead, Numenomics uses a unified, Rust-native and Lean 4-native validation pipeline:

| Layer | Tool / Mechanism | What It Guarantees |
| :--- | :--- | :--- |
| **Frontend Static Guards (`N30`)** | Flow-sensitive refinement facts (Lyren-style) inside `numenomics-model::check` | Proves `Seq` lag accesses (e.g., `select(t == 0, pi, trans[z[t - 1]])`) are in bounds without user annotations. Unguarded accesses fail with machine-readable JSON counterexamples (`code: "N30"`, `counterexample`, `missing_fact`). |
| **Certificate Replay** | Tono-style flat word-array replay in `numenomics-cert` | Tiny trusted checker verifying `RewriteCertificate` hashes and structural preconditions on every compile (`--certified` by default). |
| **Mathematical Proofs** | **Lean 4** (`grind`, `bv_decide`, `FloatLib`) | Discharges algebraic measure identities (`ν.bind K = μ`), Jacobian formulas, and finite-precision rounding bounds in a single modern proof assistant. |
| **Rust Implementation Assurance** | **`cargo-anneal`**, **Charon / Aeneas (via Keal)**, **Miri**, and **Soteria Rust** | Connects Lean proofs directly to safe Rust certificate verifiers and checks memory/UB/arithmetic safety of hot kernels with zero `unsafe`. |
| **Zero-Shared-Kernel Differential Oracle** | `numenomics-ref` (`RefInterpreter`) | Independent mathematical referee validating Bayes factorization `log p_joint ≈ log p_marg + log p_cond` (`numenomics audit`, `numenomics bisect`). |

---

## 2. Applied Workflow Primitives

To serve real applied statisticians alongside PPL researchers without abandoning static structure:

- **Truncation & Censoring:** First-class `| trunc(lo, hi)` and `| cens(...)` modifiers lowering directly to numerically stable `lcdf` / `lccdf` primitives (never ad-hoc `target +=` patches that break prior predictive or LOO).
- **Explicit Missing Data (`mi()`):** Missing observations are typed explicitly rather than sentinel-encoded (`NaN` / `-999`), allowing `Model` to promote missing entries cleanly into imputed latents or analytical marginalizations.
- **Persisted `.numfit` Artifacts & Out-of-Sample Prediction:** Serialized fit artifacts bundle the canonical `model_hash`, bound metadata, posterior draws, and `explain()` plan, enabling `predict(fit, newdata)` including unseen hierarchical groups drawn from the exact conditional/prior predictive kernel.
- **Composable Causal Effect Handlers:** ChiRho-inspired `do` / `counterfactual` interventions implemented alongside `PriorPredictive` and `PointwiseLogLik` as pure Blood-style evidence-passing handlers over `&Model` (immutable generative graph).
- **Linear `Prob` vs `Meas` Affinity:** LazyPPL-inspired distinction separating normalized probability measures (`Prob`, valid for forward simulation and predictive checks) from unnormalized measures (`Meas`, permitting potentials and conditioning).
- **Actionable Divergence & Fault Attribution:** Every runtime `Fault` or NUTS divergence maps back to the offending parameter, source span, and pre-rewrite variable name so users never debug opaque unconstrained indices.

---

## 3. Migration Translation Layers

Adoption relies on meeting practitioners where their models already live—with **zero C++ compile wait** and honest provenance:

- **Stan / `brms` Importer (`numenomics-stan-import`):** Consumes pinned `stanc --debug-mir` output, lowers to canonical `Model` IR, and tags imported rewrites with `Evidence::Assumed { by: "stan-import" }` until independently discharged. Includes explicit bijector version parity checks (e.g., modern Stan sum-to-zero simplex vs. stick-breaking).
- **PyMC Symbolic Importer (`from_pymc`):** Lowers PyMC's PyTensor random-variable graph directly to canonical `Model` IR with `export_num()` eject to readable `.num` source.
- **Compete on Native Turf:** Both importers preserve `explain()`, `audit()`, and Cascade sampling so imported Stan/PyMC models run faster without a local C++ toolchain or compilation delay.

---

## 4. Sub-10ms Execution & Megakernels

Numenomics separates semantic compilation from execution tiering:

- **Tier 2 — Fused L1-Tiled CPU Megakernels:** `numenomics-lower` compiles structured plans (e.g., GLMM blocks) into cache-resident fused loops with bump-arena scratch buffers and analytical gradients, targeting sub-10ms end-to-end compile+sample latency on canonical small/medium models.
- **GPU-Ready Compact Bytecode (`vec4<u32>`):** The same lowering emits compact fixed-width `vec4<u32>` instruction streams ready for persistent GPU megakernels (`vnext_soa.rs` / WGSL) without re-parsing or per-model shader archaeology.
- **Future Tier 3 — Copy-and-Patch / `0xtlt/forge` JIT:** An optional, opt-in native codegen backend that plugs behind the existing `Posterior` / `Evaluator` trait without making LLVM a default dependency or altering verified certificates.

---

## 5. Agent-First UX & Astro Starlight Docs

Statistical modeling is increasingly driven jointly by humans and coding/research agents. Every compiler capability is therefore a deterministic, machine-readable primitive:

- **Built-in MCP Server (`numenomics mcp`):** Zero-extra-dependency JSON-RPC 2.0 stdio server (`protocolVersion: "2024-11-05"`) exposing six inline tools requiring no temp files:
  1. `num_check` — validation, canonical SHA-256 hash, and structured `N30` counterexamples.
  2. `num_fmt` — canonical formatting.
  3. `num_explain` — dimension reduction, pass decisions (`fired`/`skipped`/`refused`), and certificate digests.
  4. `num_prior_predictive` — deterministic forward simulation via `PriorPredictive`.
  5. `num_sample` — end-to-end compile, bind, Cascade NUTS sampling, summaries, and timing.
  6. `num_audit` — trusted certificate replay plus differential Bayes-factorization check.
- **`--json` Everywhere:** `check`, `explain`, `sample`, `audit`, and `bisect` all emit structured JSON when passed `--json`, sharing exact backend builders with the MCP server.
- **Astro Starlight Documentation:** Static, fast, versioned docs publishing:
  - `/llms.txt` and `/llms-full.txt` curated indices for LLM ingestion.
  - Raw `.md` mirrors of every reference page.
  - Side-by-side **Stan / PyMC / R / Python → `.num` Rosetta Stone** guides grounded in verified examples.

### 5.1 T3 Code MCP Patterns Adopted (`numenomics mcp`)

To keep agent context windows lean and avoid blocking stdio on long MCMC runs, `numenomics mcp` adopts five core patterns from T3 Code's MCP server:

- **Eager vs. Lazy Tool Discovery:** `tools/list` exposes a compact 6-tool eager core (`num_check`, `num_explain`, `num_sample`, `num_job_status`, `num_tool_search`, `num_tool_call`). Specialized tools (`num_fmt`, `num_prior_predictive`, `num_audit`, `num_import_stan`, `num_job_cancel`, `num_capabilities`) are discovered on demand via `num_tool_search` and invoked via `num_tool_call`, while direct `tools/call` stays enabled for all 12 tools for backward compatibility.
- **Async Sampling Jobs & Wait-with-Timeout:** An in-process thread-safe `JobRegistry` (`std::sync::{Arc, Condvar, Mutex, OnceLock}` + `std::thread::spawn`, zero async runtime dependencies) lets `num_sample` run in `mode: "wait"` (default, up to `timeoutMs <= 45000`; transitions cleanly to `state: "running"` with a `jobId` on timeout without cancelling) or `mode: "async"`.
- **Idempotency & Cancellation:** Repeating `num_sample` with the same `clientRequestId` deduplicates against the existing job instead of launching duplicate chains, and reusing the ID for a different request is an error (the ID is bound to a SHA-256 fingerprint of the request); `num_job_cancel` provides best-effort cancellation.
- **Context-Window Hygiene & `fitPath` Offloading:** Compact summaries and metadata are returned instead of raw draw arrays; optional `fitPath` writes full reconstructed draws to disk. Every response includes a concise `next` hint steering the agent's next step (e.g., `select(t > 0, ...)` guards on `N30`, geometry checks on divergences), and every tool accepts an optional `toolSummary` UI label.
- **Self-Describing Capabilities & Inline Migration:** `num_capabilities` returns supported passes (0–6), distributions, importers, and runtime limits in one small JSON object, and `num_import_stan` translates Stan/`brms` models directly to `.num` + canonical SHA-256 hash tagged `Evidence::Assumed`.

# Numenomics Cascade vNext (v0.3): Architecture Specification

**Status:** Historical v0.3 (`TCE` / IR / PDMP / SBI) design specification referenced by [`Numenomics/pudding` `VNEXT_SPEC_MAPPING.md`](https://github.com/Numenomics/pudding/blob/main/VNEXT_SPEC_MAPPING.md). `numenomics-algo::cascade` (`docs/CASCADE_DESIGN.md`) remains preserved as the v0.2 comparison baseline, and `crates/numenomics-vnext/src/sota/` implements the v0.5.1 `SotaPlan` engine.

---

## Design Overview

Cascade v0.2 wrapped an opaque black-box `GradEvaluator` with heuristic scouting and a six-route pilot gate, often falling back to NUTS after spending thousands of pilot gradients.

Cascade vNext reorganizes the workspace around explicit model structure and budget-derived controls:
1. **Factor-Graph IR (`numenomics-ir`, with `stanc3` MIR lifting and opaque leaf fallback):** Eliminate exact Gaussian, conjugate, sparse-GMRF, and finite-discrete blocks before sampling, hoist constant-basis sufficient statistics ($G = \Phi^\top \Phi, b = \Phi^\top y$), lift domain walls into support charts, and contract nonlinear plates via separable collapse, SoftAbs Implicit Laplace Transport (`ILT`), and parallel Block Conditional SIR.
2. **Two sampling engines and one certified core:**
   - **Ensemble Engine (`TCE`):** Unifies Depth-1 IS ($T = 0$), Waste-Free Tempered SMC ($T \ge 1$), stationary MCMC, and $L$-lag `T0` coupling under two equation-derived controls: thermodynamic temperature count $T$ and free parallel width $W$ (selecting ChEES-HMC at wide $W$ and pooled `BdLr`-NUTS at narrow $W$).
   - **Event Engine (`AutoHorizon-SPDMP`):** Continuous-time Sticky Zig-Zag and Sticky BPS for Dirac spike-and-slab, sparse local factor graphs, subsampling, and barrier hyperplanes using 1D ray Taylor-model thinning bounds.
   - **Certified Core (`CertifiedCore`):** Transport-residual quadratic-Taylor enclosures, verified exterior tail ceilings, and finite-sample Hoeffding bounds when predicted cost $C^* \le B$.
3. **Derived control parameters:** Thresholds (`W`, `d_c`, `K`, `CESS`, warmup length, PDMP window $\Delta$, `FastApprox` discrepancy) come from user tolerances $(\varepsilon, \alpha, B)$, measured device/model costs, or theorem boundaries (§4).
4. **Structured and amortized baselines:** Factor-graph reductions, wall charts, and wide warmup target structured posterior models (with NUTS on BridgeStan as a baseline floor), while `numenomics-sbi` (`CAP` for evaluable-likelihood block amortization and `TailFlow-SBI` for heavy-tailed simulation-based inference) targets amortized and simulator-only tasks.

---

## 1. Post-Mortem of Cascade v0.2

### 1.1 The "Cascade" Illusion & Doc-vs-Code Drift
Under `CascadeConfig::default()` (`crates/numenomics-algo/src/cascade.rs:146-168`) and `select_cascade_route` (`cascade.rs:1228-1253`):
- **Unreachable routes:** `Tier1RadialJetPoU` and `SuwaTodoPool` are retired from automatic routing (`cascade.rs:1222`); `HighDPolicy::default()` is `NutsOnly` (`cascade.rs:99`, skipping Phase 2 completely at $d \ge 256$); `enable_mams_highd`, `enable_walnuts_microstep`, `enable_delayed_acceptance`, and `enable_warmup_funnel` all default to `false`.
- **Self-defeating reset:** Phase 1 (`transform.rs`) burns 2,500–4,500+ gradients probing funnels, basins, and quadratic shears, only for `maybe_do_no_harm_mcmc_transform` (`cascade.rs:3777-3794`) to discard dense whitening and shear whenever the *IS overlap gate* fails—even though a strong HMC preconditioner routinely fails an IS gate at $d = 100$.
- **Silently abandoning mode masses:** If a Tempered SMC pilot is incomplete, v0.2 silently escalates to `FlattenedNuts` (`cascade.rs:7528-7582`), returning a locally mixed chain inside one mode while abandoning the relative mode masses that triggered SMC in the first place.
- **Concrete bugs & dead claims caught in v0.2:**
  - `AffineOperator::Dplr` (`transform.rs:718`) is never constructed ($d > 128$ silently falls back to diagonal scaling); `HessianEvaluator` and `HvpEvaluator` are unused in `transform.rs`.
  - `crown_os.rs:214,271-295` computes analytical tilted integrals for sampling, yet uses a loose corner-box ceiling for `mass_hi` (on $[0,1]$ with $e^{8x}$, acceptance is $1.0$ while the upper bound is $\approx 2{,}981$ for an integral of $372.495$).
  - `cascade.rs:2365` errors on production SMC when $\ge 8$ requested ancestors collapse onto one positive-weight particle; averaging evidence only over non-erroring runs conditions on weights and breaks `T0` unbiasedness.
  - `cascade.rs:2777-2913` ("Christen–Fox delayed acceptance") is gradient-free pCN around one chart center; `polished_inla.rs:444-498` freezes a $\phi$-independent Hessian and runs un-burned IMH from the max-weight outlier; `levy_curl.rs:536-556` uses the same $+hJ$ sign in the reverse MH density; `transform.rs:4439` overwrites saddle-point rejection `converged = false` back to `true`; `cascade_vulkan.rs` uses AoS 1-thread-per-row buffers, a 23-branch software `log_f64`, and a blocking global `Mutex` per HMC step.

### 1.2 What Survives From v0.2 (Preserved & Reused)
- `numenomics-core` soundness primitives: sealed `VerifiedCertificate`, `NormalizationProvenance` gating `can_report_evidence`, `EvalOutcome::OutsideSupport` vs. `OracleError`, and deterministic counter-lane `Philox4x32` substreams (1-vs-$N$-thread bit-identity).
- The single-definition `FlattenedEvaluator` measure contract and the frozen-plan / fresh-production split (preserving unbiased raw $\hat{Z}$).
- `BlockDiagLowRankFisher` (`BdLr`) metric + pooled cross-chain warmup (`nuts.rs`), `cascade_pdmp.rs`'s lazy 4-ary heap Sticky Zig-Zag, Hurwitz-Zeta PSIS $\hat{k}_{\text{safe}}$, waste-free SMC, and `bayes_afl.rs` adversarial fuzzing.

---

## 2. Core Methodological Decisions

1. **Compositional structure:** Composition pays off when Phase A simplifies Phase B's problem (dimension, domain, or conditioning) without Phase B's exactness relying on Phase A's approximation error. Transport and analytic elimination come first, followed by residual enclosures in the reduced core.
2. **Interval arithmetic scope:** Full-space box branch-and-bound scales exponentially above $d \gtrsim 8$ ($p_{\text{acc}} \approx \exp(-d h^2/6) \implies N_{\text{cells}} = \Omega((c\sqrt{d})^d)$), whereas interval enclosures remain practical along (a) **1D ray segments** $x(t) + sv$ ($d_{\text{eff}} = 1$) for PDMP thinning bounds and pole horizons at arbitrary $d$, and (b) **low-dimensional transport residuals** when predicted cost $C^* \le B$.
3. **Particle methods and GPU parallelism:** Fixed-shape transitions run $5\text{--}13\times$ cheaper per step than lockstep NUTS on GPU, while on Bias-ESS per gradient (BlackJAX 1.7.1 tuners), NUTS leads $2\times$ per sampling gradient on Rosenbrock (`2.16` vs `1.06`) and matches on 100D Gaussian (`2.29` vs `1.90`), whereas ChEES-HMC has $10\text{--}43\times$ cheaper warmup and MAMS's default tuner trails by $3\text{--}5\times$. Free parallel width $W$ (not CPU vs. GPU) therefore selects ChEES-HMC vs. NUTS; MAMS stays optional; funnels are handled by coordinate transport.
4. **Analytic elimination and fused kernels:** Elimination order follows fill-in and preserves plate factorization (never collapsing global $\beta$ before independent person blocks in DDM).
5. **Spatial heterogeneity and Certified Core:** No unadjusted state-dependent kernel switching. On disjoint transported-residual strata $\{A_k\}$ with reference masses $Q_k = \varphi(A_k)$, quadratic-Taylor residual bounds $\mathrm{lo}_k \le r(z) \le \mathrm{hi}_k$ ($a_k = Q_k e^{\mathrm{lo}_k}, b_k = Q_k e^{\mathrm{hi}_k}$), and verified exterior ceiling $u_{\text{ext}}$:
   - **All-Events `T1` TV Certificate:** $d_{\mathrm{TV}}(p, g/M) \le \frac{U}{M + U}$ where $M = \sum_k a_k > 0$, $U = u_{\text{ext}} + \sum_k(b_k - a_k)$.
   - **Finite-Sample `T0`/`T1` Variance Certificate (Theorems A & B):** Stratified allocation $n_k \propto b_k - a_k$ with $\Delta = \sum_k(b_k - a_k)$ yields $\mathrm{sd}(\hat{Z}) \le \frac{\Delta}{2\sqrt{n}}$, $\Pr(|\hat{Z} - Z| \ge t) \le 2 e^{-2 n t^2 / \Delta^2}$, exact rejection acceptance $\ge Z/Z_{\mathrm{hi}}$, and cell-local method selection $\arg\min_m \sigma_{m,k}\sqrt{c_{m,k}}$.
   - Multi-solver heterogeneous atlases stay in `harlequin` prototypes; vNext uses one `StateGraph` (MBAR + GLS cycle-residual $\chi^2$).
6. **Discrete & Ordinal Posteriors:** Native IR variable types (`Continuous`, `Constrained`, `Ordinal`, `Categorical`, `DiracAtom`), handled by exact sum-product contraction $\to$ ordered cutpoint prefix integrals $\to$ `CDO-Kinetic` persistent-momentum lattice updates & locally balanced multi-flips inside `TCE` $\to$ Sticky PDMP for spike-and-slab.
7. **Binding Evidence Contract (`T0`–`T5`):** Default `infer(...)` enforces the Polishability Bridge strictly—returning `T0`/`T1`/`T2` or `Incomplete { unresolved_claims }` on budget exhaustion. `FastApproxResult` (`T3`/`T4`, attaching mandatory depth-1 IS weights, estimand-unit discrepancy check, and additive $\mathrm{Var}_q(\log w)$ whenever evaluable) and `SbiAmortizedResult` (`T4`/`T5`, with `LC2ST` & split-conformal coverage) are strictly type-separated explicit opt-ins.

---

## 3. Cascade vNext: 5-Axis Redesign Plan

| Axis | Decisions |
| :--- | :--- |
| **Include** | `numenomics-ir` (Factor-Graph IR, 4 eval semantics, `stanc3` MIR L0/L1/L2 lifter, Stage-0 exact elimination + constant-basis hoisting + wall charts + exact Girsanov Wiener drift collapse); `numenomics-vnext` (`TCE` $T \ge 0$ + Free Width $W$ ChEES/NUTS + `StateGraph` MBAR/$\chi^2$ + `CDO-Kinetic` + SoftAbs `ILT` + Block CSIR + optional `T0` Heng–Jacob coupling + typestate API); `numenomics-cert-pdmp` (`CertifiedCore` + `AutoHorizon-SPDMP` w/ 1D ray Taylor bounds, analytic log-barriers, Ising release clocks, windowed conservative-parallel Sticky Zig-Zag, Sticky BPS); `numenomics-sbi` (`CAP` evaluable-likelihood atomic-block exact amortizer + `TailFlow-SBI` intractable multi-fidelity NPE/NLE + `LC2ST`/conformal + `ExternalProposalAdapter`). |
| **Remove** | Route enum A–F, binary IS pilot gate, `HighDPolicy::NutsOnly`, `d = 256` & dimension cliffs, `maybe_do_no_harm` reset; ~90% of `transform.rs` (3 black-box funnel detectors, QTM shear, `STAGE_BASIN`, origin-reflection hacks, dead `Dplr`); retired standalone `Tier1RadialJetPoU` / `SuwaTodoPool` / pCN "DA" / monolithic 1,050-LOC bridge / chain-rescue teleports; raw-coordinate `crown_os.rs` as general sampler; broken `polished_inla.rs` single-point IMH; Lévy-curl & 3-tier spatial integrator switching; AoS blocking Vulkan loops. *(Preserved intact in v0.2 artifacts for head-to-head benchmarking.)* |
| **Change Logic** | Deterministic structural dispatch (`TCE` vs. `AutoHorizon-SPDMP` vs. `CertifiedCore`) from IR × Device × Claim; continuous $(T, W)$ controls replace routes; pilots tune cost *only within one exactness class*; estimand-driven readout/stopping; factorization-preserving elimination ordering; strict typestate evidence contracts. |
| **Improve Existing** | Fix WALNUTS `OmelyanMn2` & Philox XOR-salt calls; sketched SVD / graph-colored HVP `BdLr`; `#96` proposal recycling; fix `FlattenedEvaluator` `NonFiniteOutput` propagation; real HVP sparse/DPLR whitening; batched 1D radial quadrature in `q0`; SoA persistent GPU loops with `f64` acceptance. |
| **Rescue Unused** | `compiler_reparam.rs` $\to$ `numenomics-ir`; `polished_inla.rs` $\to$ Wall-Chart $\circ$ SoftAbs `ILT` + Block CSIR; `coalescence.rs` $\to$ `TCE` `T0` coupled tail; `crown_os.rs` + `cascade_opt.rs` $\to$ `CertifiedCore` + 1D PDMP ray bounder; `fep_graph.rs` $\to$ `StateGraph`; `cascade_sbi.rs` + `aegis_abi.rs` $\to$ `numenomics-sbi`; `cascade_pdmp.rs` $\to$ `AutoHorizon-SPDMP`; `mams.rs` $\to$ optional experimental kernel slot. |

---

## 4. Zero-Magic-Numbers Control Laws

Every runtime parameter belongs strictly to: **User Price (`P`: $\varepsilon, \alpha, B, M_{\text{mem}}$)**, **Measured Fact (`M`)**, **Theorem Boundary (`T`)**, or **Adaptive Start (`A`)**:

| Former Magic Number | Principled Replacement Law | Class |
| :--- | :--- | :---: |
| **`W >= 32`** (ChEES vs. NUTS) | Measure batch gradient time $c(B)$ under $M_{\text{mem}}$ after data-parallelism; choose kernel minimizing predicted total wall-clock $S_k(B) + n_k \tau_k(B)$ with $\tau_k = c(B)\bar{g}_k(B)/(B\cdot e_k)$ (charging lockstep NUTS $\mathbb{E}[\max_b L_b]$, requiring $B \ge 2(r_{\text{metric}}+2)$ for cross-fold ChEES). | `M, A` |
| **`d_c <= 5–6`** (`CertifiedCore`) | Evaluate root-cell order-$p$ enclosure ($M_p$); minimize $C^*(h) = (R/h)^{d_c} c_{\text{cell}} + (M_p h^p/(2\,p!\,\varepsilon))^2 c_{\text{eval}}$ (optimal enclosure-to-sampling work ratio **$2p : d_c$**). Admit iff $C^* \le \min(B, \widehat{T}_{\text{TCE}})$; refuse and report $C^*$ otherwise. | `P, M` |
| **`K = 16` & `d_b <= 6`** (Block CSIR) | Square-Root Allocation Law: $\rho_1 \approx \frac{1+\chi^2}{K+\chi^2} \implies K_i^* = 1 + \lceil\sqrt{2(1+\hat{\chi}_i^2) C_i}\rceil$ where $C_i = c_\phi / (N c_{\text{block},i})$. Fall back to joint HMC on block $i$ iff SIR cost/refresh exceeds HMC's. | `M` |
| **Tempering `CESS / N`** | Minimize $\text{Work}\times\mathrm{Var}(\log\hat{Z})$ under variance budget $v^* = \alpha\varepsilon^2$: optimal step $u^* \approx \sqrt{2 c_{\text{sync}}/c_{\text{eq}}}$ or thermodynamic depth $T^* \approx \Lambda^2/(v^* W)$ (yielding $T=0$ Depth-1 IS when 1 step meets $v^*$). | `P, M` |
| **`k_hat < 0.5`** (`T=0` & `FastApprox`) | Exact GPD finite-variance boundary $k = \tfrac{1}{2}$ ($\mathbb{E}[W^2] < \infty$). Gate CLT error bars by $k_{\text{UCL}}(\alpha) < \tfrac{1}{2}$ and $1 - 1/\log_{10} S$; evaluate `FastApprox` in estimand units ($|\hat{h}_q - \hat{h}_{\text{IS}}| + z_\alpha \mathrm{MCSE} \le \varepsilon$, `unverifiable` if $\hat{k} \ge \tfrac{1}{2}$) + additive $\mathrm{Var}_q(\log w)$. | `P, T` |
| **Warmup & `R_hat < 1.01`** | Stop warmup at Marchenko–Pastur optimal $n^* = (d_m n_{\text{req}}^2)^{1/3}$ ($n_{\text{req}} = (\sigma/\varepsilon)^2$) or energy drift $\le 1\,\mathrm{SE}$ and metric shift $\le \sqrt{d/N_{\text{win}}}$. Target $\hat{R} \le \sqrt{1 + 1/n_{\text{req}}}$. Stop Pathfinder when ELBO gain $< \sqrt{d/2}$ nats. | `P, T` |
| **`d >= 10^5`** (skip geometry) | Select metric family (none / diag / sparse / DPLR / dense) by symbolic fill-in $\mathrm{nnz}(L)$ and $M_{\text{mem}}$, or skip on local sparse PDMP/chromatic Gibbs. | `M` |
| **PDMP window `0.3` & pole `0.5`** | Tune $\Delta$ online to maximize measured simulated time / wall-second (exact thinning for any predictable $\Delta > 0$). Simulate log-barriers $-n\log g(x)$ analytically ($t = \frac{x}{|v|}(1 - e^{-E/n})$); optimize $h^*$ for non-analytic remainders. | `M, A, T` |
| **SoftAbs `a` & `f32` forces** | SoftAbs eigenvalue floor = IR block prior precision (or whitened Hessian error bound). Allow `f32` forces iff predicted roundoff energy error $<$ tuned integrator energy error (`f64` always for collapsed collinear Cholesky & MH acceptance). | `T, M` |

---

## 5. Co-Built Workspace Crate Layout (Preserving v0.2 Intact)

- `crates/numenomics-ir` — Factor-Graph IR, 4 eval semantics, `stanc3` MIR L0/L1/L2 lifter, Stage-0 exact elimination, constant-basis sufficient-statistic hoisting, domain-wall charts, exact Girsanov Wiener drift collapse.
- `crates/numenomics-vnext` — Ensemble Engine (`TCE`, $T \ge 0$, Free Width $W$ ChEES-HMC & Pooled `BdLr`-NUTS, `StateGraph` MBAR/$\chi^2$, `CDO-Kinetic` + `#12`, `T0` Heng–Jacob coupling), Wall-Chart $\circ$ SoftAbs `ILT` + Block CSIR, `Feynman-PoE-Bridge` learned rung, `MegaKernel Surrogate-SMC` optional DA, strict typestate API.
- `crates/numenomics-cert-pdmp` — `CertifiedCore` (transport-residual quadratic Taylor enclosures, $U/(M+U)$ TV, Theorem-B Hoeffding stratification, $C^*(h) \le B$ admission) + `AutoHorizon-SPDMP` (1D ray Taylor thinning, analytic log-barriers, Ising release clocks, windowed conservative-parallel Sticky Zig-Zag, Sticky BPS).
- `crates/numenomics-sbi` — Simulation-based and amortized inference: `CAP` (evaluable-likelihood 2–4D atomic-block exact-density amortizer + Block CSIR uniform ergodicity + self-distillation) + `TailFlow-SBI` (intractable/multi-fidelity $t_\nu$-base flows + prior-free likelihood-ratio head $r_\omega$ + `LC2ST` & split-conformal coverage) + `ExternalProposalAdapter`.
- `crates/numenomics-algo/src/cascade.rs` — Preserved as the v0.2 comparison baseline.

---

## 6. Release Scoring Contract

1. **Primary Gate:** Paired wall-clock time to worst-parameter standardized error $\varepsilon$ (across means, scales/variances, tail quantiles, ordinal probabilities, and mode weights), reported both with and without compile/training time, counting censored/failed runs, with a no-regression floor vs. `nutpie` on `posteriordb`.
2. **ESS/s Metrics:** Report Ground-Truth Bias-ESS/s ($1 / (b^2 \cdot t_{\text{total}})$ against independent reference moments/quantiles) alongside bulk/tail MinESS/s gated on verified convergence.
3. **Simulator-Only SBI Bar:** Proper log scores and credible-set sharpness at matched finite-sample split-conformal coverage + dataset-local `LC2ST` under identical simulation and compute budgets (in-distribution, prior shift, and misspecification).

---

## 7. Companion `Numenomics/harlequin` Research Issues (`#9`–`#23`)

- **Analytic & discrete primitives:** [#9](https://github.com/Numenomics/harlequin/issues/9) Wiener drift collapse · [#10](https://github.com/Numenomics/harlequin/issues/10) Orbit masses · [#11](https://github.com/Numenomics/harlequin/issues/11) Ordered cutpoint prefix integrals · [#12](https://github.com/Numenomics/harlequin/issues/12) Rhee–Glynn bracket unbiasing · [#13](https://github.com/Numenomics/harlequin/issues/13) Interacting Ising sticky release clocks
- **Transport, ensembles & certificates:** [#14](https://github.com/Numenomics/harlequin/issues/14) Certified Residual Strata (`CRS`) · [#15](https://github.com/Numenomics/harlequin/issues/15) SoftAbs `ILT` + Block CSIR · [#16](https://github.com/Numenomics/harlequin/issues/16) Windowed conservative-parallel sticky Zig-Zag · [#17](https://github.com/Numenomics/harlequin/issues/17) Compositional Amortised Block Proposals (`CAP`) · [#18](https://github.com/Numenomics/harlequin/issues/18) Tempered Coupled Ensemble (`TCE`) & kernel benchmark
- **Flows, PDMPs & bridges:** [#19](https://github.com/Numenomics/harlequin/issues/19) `TailFlow-SBI` · [#20](https://github.com/Numenomics/harlequin/issues/20) `CDO-Kinetic Flow` · [#21](https://github.com/Numenomics/harlequin/issues/21) `MegaKernel Surrogate-SMC` · [#22](https://github.com/Numenomics/harlequin/issues/22) `AutoHorizon-SPDMP` · [#23](https://github.com/Numenomics/harlequin/issues/23) `Feynman-PoE-Bridge`

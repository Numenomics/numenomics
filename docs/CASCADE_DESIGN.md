# Numenomics Cascade v0.2: Architecture Specification

**Status:** Historical Cascade v0.2 design specification (`numenomics_algo::{transform, cascade}`), preserved as the baseline referenced by [`Numenomics/pudding` `SPEC_MAPPING.md`](https://github.com/Numenomics/pudding/blob/main/SPEC_MAPPING.md). For newer engines, see [`CASCADE_VNEXT_DESIGN.md`](CASCADE_VNEXT_DESIGN.md) (v0.3 `TCE`) and `crates/numenomics-vnext/src/sota/` (`SotaPlan` v0.5.1).  
**Repositories:**
- Engine: `Numenomics/numenomics`
- Benchmark arena & Cascade v0.2 contenders: `Numenomics/apin` (`contenders_cascade/`)
- Manuscripts: `Numenomics/papers`
- Interactive 2D WebAssembly visualizer: `Numenomics/harlequin` (`atlas/`, live at <https://atlas.numenomics.com>)

---

## 0. Summary of v0.2 Design Invariants

1. **5-Component Gaussian-Core + Elliptical/Product Cauchy Defensive Mixture $q_0(z)$:**
   - Resolves BOTH high-$d$ Gaussian shell collapse ($d=500$: `0.121 -> 0.563` $\text{ESS}/M$, bounded below by $0.50$ for all $d$!) AND elliptical + independent product heavy tails:
     $$q_0(z) = \sum_{k=1}^K \pi_k \Big[ 0.50\,\mathcal{N}(z; \tilde{\mu}_k, \tilde{L}_k) + 0.25\,t_7(z; \tilde{\mu}_k, 1.15\tilde{L}_k) + 0.15\,t_3(z; \tilde{\mu}_k, 1.5\tilde{L}_k) + 0.05\,t_1^{\text{ell}}(z; \tilde{\mu}_k, 2.0\tilde{L}_k) + 0.05\,t_1^{\text{prod}}(z; \tilde{\mu}_k, 2.0\tilde{L}_k) \Big].$$
   - **Exact $\chi^2$ statement (no overclaiming):** Under $T_{\text{nc}} = T_{\text{qtm}} = \mathrm{Id}$ (affine $T$), $\int p_z^2 / q_0 \, dz < \infty$ holds for (a) locally $L^2$ elliptical tails satisfying $p_z(z) \le C\|z\|^{-(d+\nu)}$ uniformly in direction outside a ball ($\nu > 1/2$, e.g., `exact_student_t_4d`), and (b) independent product tails $\prod_j t_{\nu_j}$ with $\nu_j > 1/2$ per coordinate via the $0.05\,t_1^{\text{prod}}$ component in the pre-rotation frame. On exact $N(0, I_d)$ with matched chart scale, population $\text{ESS}/M \ge 0.50$ for all $d$ (exact provable floor from the $0.50\,\mathcal{N}$ core).
   - **Non-finite & overflow policy:** Compute $\log\sigma_i(\theta_k)$ and $\frac{d}{d\theta_k}\log\sigma_i(\theta_k)$ strictly via overflow-proof `log_add_exp`/`sigmoid` (exact $B_i = 0$ branch, zero `inf/inf = NaN`); evaluate $D T_{\text{nc}}^\top g_\theta$ and $\nabla_u \log|\det DT_{\text{nc}}|$ via reverse-topological VJP sweep. Non-finite $T(z)$ maps to `EvalOutcome::OutsideSupport` ($\log w = -\infty$, counted in `n_nonfinite`) before calling the oracle; any `OracleError` is surfaced immediately, never silently zero-weighted.
2. **Single Coordinate Contract ($K = 1$ vs. $K > 1$) & Purely Relative $\lambda_{\text{safe}}$:**
   - **$K = 1$:** Global affine whitening $u = \mu_1 + S z$ centers the target at $z = 0$ with unit local curvature, so $q_0(z)$ uses standardized $(\tilde{\mu}_1 = 0, \tilde{L}_1 = I)$ (zero double-whitening!).
   - **$K > 1$:** Global $T_{\text{aff}} = \mathrm{Id}$ and $T_{\text{qtm}} = \mathrm{Id}$, while each chart keeps its own $(\mu_k, L_k)$ directly inside $q_0(z)$ (using DPLR factors for $d > 128$).
   - **Purely relative SPD floor:** $\lambda_{\text{safe}} = 10^{-4} \operatorname{med}(\lambda_+)$ (no absolute `1e-2` constant; 100% unit-equivariant).
3. **Mode-Centered, Ridge-Aligned, Low-Rank $T_{\text{qtm}}$ on Post-Affine $U_{\text{free}}$ (Explicitly Reversing v3 Deferral):**
   - Strictly isolated on $U_{\text{free}} = \{1,\dots,d\} \setminus (C \cup P_{\text{scale}} \cup P_{\text{loc}})$, activated ONLY when $K = 1$, converged mode $\|\nabla \tilde{\ell}_u(\mu_1)\|_\infty < 10^{-3} \max(1, \|\nabla \tilde{\ell}_u(\theta^{(0)})\|_\infty)$, $2 \le |U_{\text{free}}| \le 40$, empirical $2\sigma$-vs-$4\sigma$ radial quadratic-decay check inside `STAGE_QTM` does not flag polynomial tails, and score-nonlinearity $\rho_{\text{aff}} > 0.20$.
   - **Applied in post-affine whitened $U_{\text{free}}$ coordinates (where local Hessian is $I$ and mode is $0$):** $T_{\text{qtm}}(z_{\text{free}}) = Q_{\text{free}} S(Q_{\text{free}}^\top z_{\text{free}})$ with $S(v)_c = v_c + \sum_{p < c} q_{cp} v_p^2$ ($p, c$ in the top $r \le 4$ ridge-curved subspace), giving $T_{\text{qtm}}(0) = 0$, $D T_{\text{qtm}}(0) = I$, global bijectivity, exact $\lambda_c \equiv 1$, and $\log|\det D T_{\text{qtm}}| \equiv 0$.
   - **Ridge-aligned $Q_{\text{free}}$ + exact central-diff fit:** Align $Q_{\text{free}}$ to the directional 3rd-order curvature / score-residual subspace, fit $q_{cp} = \frac{1}{2}\partial_{ppc}\tilde{\ell}_z(0)$ via central gradient differences (exact since post-affine Hessian is $I$!), and **accept ONLY if** on fixed held-out physical points $\mathcal{V}$ (evaluating each candidate $T$ at its own preimage $z_T = T^{-1}(x)$, disjoint from `STAGE_GATE_PILOT`, rejecting non-finite or zero baseline), $\rho_{\text{aff}}(T)$ drops by $\ge 25\%$.
4. **Exact Gram-Corrected Reorthogonalized Lanczos DPLR Square-Root Factor ($d > 128$, Gradient-Budget Motivated):**
   - Motivated by the $2d$ gradient evaluation budget (not dense flops).
   - $D$ = positive diagonal precision from scout/L-BFGS (zero extra HVPs!). Run $m = \min(3k, 36)$ double-MGS fully reorthogonalized Lanczos steps on $\tilde{H} = D^{-1/2} H D^{-1/2}$ (keyed by `STAGE_WHITEN`), deflating both upper & lower extremes, retaining only Ritz pairs with **relative residual $\le 10^{-2}$**, and probing the deflated complement independently for bulk precision $b = \max(\theta_{\text{bulk,min}}, \lambda_{\text{safe}})$ (with $\tilde{\lambda}_j \leftarrow \max(\tilde{\lambda}_j, \lambda_{\text{safe}})$).
   - Empirical/probabilistic bulk-spread heuristic: require probed complement bulk spread $\le 2.5$ (noting small Ritz residuals certify only the retained pairs; else clean positive diagonal fallback $S = D^{-1/2}$!).
   - Exact $O(kd)$ whitening operator $S = D^{-1/2}[b^{-1/2} I + \tilde{V}_k(\tilde{\Lambda}_k^{-1/2} - b^{-1/2} I_k)\tilde{V}_k^\top]$ with exact $O(kd)$ inverse and exact $\log|\det S|$ computed from the $k \times k$ Gram-corrected matrix $b^{-1/2} I_k + (\tilde{\Lambda}_k^{-1/2} - b^{-1/2} I_k)\tilde{V}_k^\top \tilde{V}_k$.
5. **Bulletproof Expanding-Window Fisher Metric Adaptation in `nuts.rs`:**
   - Per-chain only (bit-identical across threads!).
   - Stan/`nutpie`-style expanding slow adaptation windows (25–50–100–200 draws, refreshing every $\le 100$ draws, discarding the initial fast transient window, ending with a terminal step-size-only freeze window).
   - Accumulate paired `(z, grad)` **strictly on non-divergent transitions with all-finite gradients**.
   - Require $\ge 10$ distinct draws and strictly positive finite variances; shrink in log-space ($w = n/(n+5)$ toward $0$, regularizing $\tilde{v}_z, \tilde{v}_g$ toward $1.0$); clamp $\log m_j^{-1} \in [-\ln 10^3, +\ln 10^3]$; retain previous valid coordinate on any failure; reset/retune dual-averaging step size $\epsilon$ after each metric installation.
   - Present warmup speed and funnel recovery honestly as **benchmark hypotheses**, and add **`nutpie` with `transform_adapt`** as a 7th Stan benchmark arm!
6. **Disjoint Philox Counter-Lane Seeding & Exact `numenomics` Crate Contracts:**
   - Keep `root_seed` as the Philox key and pack `(stage_tag << 20) | local_id` into the disjoint `chain_id` counter lane of `numenomics_core::rng::Substream` (avoiding 128-to-64-bit truncation loss and preserving Philox's bijective permutation) across the stage tags in `transform.rs` and `cascade.rs`: `STAGE_SCOUT`, `STAGE_FUNNEL`, `STAGE_CHART`, `STAGE_WHITEN`, `STAGE_QTM`, `STAGE_GATE_PILOT`, `STAGE_TIER0_PROD`, `STAGE_TIER1_PILOT`, `STAGE_TIER1_PROD`, `STAGE_SMC_PILOT`, `STAGE_SMC_PROD`, `STAGE_NUTS`, `STAGE_BRIDGE` (plus `STAGE_BASIN` in `transform.rs`).
   - Primary PSIS diagnostic: `numenomics_diag::psis::compute_hz_psis(log_weights, TiedWeightsPolicy::Undefined)` (flagging `TailIndexQuality::Fail` at $\hat{k} \ge 0.7$, keeping raw evidence intact; observation-specific ratios only for LOO).
   - Certified hand-off: Cascade always emits `GuaranteeLevel::Empirical`. The planner routes `GuaranteeLevel::Certified` requests strictly to `numenomics_algo::{crown_os, stein_sos}` verified by `numenomics_core::cert::{CrownOsVerifier, SteinSosVerifier}` ONLY when the caller supplies an eligible `IntervalBoundTarget` (noting `run_crown_os` samples the box-truncated target up to its proposal cap unless support is contained or an exact exterior sampler is supplied, and `run_stein_sos` certifies a supplied observable).
   - Tier-1 `jet_sheaf` reconciliation: match `sample_truncated_t3` (`df = 3.0`, clamping `target_sf` away from `0.0`/`1.0` in `student_t3_isf` so sampling==density parity is exact), using plain i.i.d. rays (or pair-averaged antithetic weights before `compute_hz_psis`).

---

## 1. Core Architecture: `Numenomics Cascade` (`numenomics-algo::{transform, cascade}`)

### 1.1 Exact Single-Definition Measure & Coordinate Convention
Let $\theta \in \mathbb{R}^d$ be unconstrained target coordinates with oracle log-density $\ell_u(\theta)$ and gradient $\nabla_\theta \ell_u(\theta)$.  
Given a frozen $C^2$ bijection $T = T_{\text{nc}} \circ T_{\text{aff}} \circ T_{\text{qtm}}: \mathbb{R}^d \to \mathbb{R}^d$, $z \mapsto \theta = T(z)$, define **once** inside `FlattenedEvaluator<'a, E: GradEvaluator>`:
$$\tilde{\ell}_z(z) := \ell_u(T(z)) + \log|\det D T(z)|, \qquad \nabla_z \tilde{\ell}_z(z) = D T(z)^\top \nabla_\theta \ell_u(T(z)) + \nabla_z \log|\det D T(z)|.$$
Since $\log|\det D T_{\text{qtm}}| \equiv 0$ and $\log|\det D T_{\text{aff}}| = \text{const}$, the only state-dependent Jacobian gradient comes from $\nabla \log|\det D T_{\text{nc}}|$ (computed via reverse-topological VJP sweep with overflow-proof `log_add_exp`/`sigmoid`). Any non-finite $T(z)$ returns `EvalOutcome::OutsideSupport` before calling the oracle; any `OracleError` propagates immediately. Production draws map back via $\theta = T(z)$ and all diagnostics ($\hat{R}$, bulk/tail ESS, divergences) are computed in original $\theta$-space.

### 1.2 Disjoint Philox Counter-Lane Partitioning
Without altering `PhaseDomain`, keep `root_seed` as the Philox key and partition the counter lane via `chain_id = (stage_tag << 20) | local_id` inside `numenomics_core::rng::Substream` across the disjoint stage tags (`STAGE_SCOUT`, `STAGE_FUNNEL`, `STAGE_CHART`, `STAGE_WHITEN`, `STAGE_QTM`, `STAGE_GATE_PILOT`, `STAGE_TIER0_PROD`, `STAGE_TIER1_PILOT`, `STAGE_TIER1_PROD`, `STAGE_SMC_PILOT`, `STAGE_SMC_PROD`, `STAGE_NUTS`, `STAGE_BRIDGE`, and `STAGE_BASIN`).  
Parallel Rayon dispatch in `numenomics-engine::run_cascade_parallel` keys substreams deterministically by particle/chain index, guaranteeing bit-identical outputs across 1 vs. $N$ threads.

### 1.3 Phase 1 — Frozen Geometry Plan (`transform.rs`, WASM-Clean, Eval-Budgeted)

1. **1A. Bounded Typical-Set Scout (`STAGE_SCOUT`):**
   - Launch 2–4 overdispersed starts and run $\le 8$ trust-region-capped ascent steps (never collapsing into a degenerate funnel neck!).
   - Record typical-set center $\theta^{(0)}$ and **unit-equivariant** per-coordinate scale:
     $$s_k = \begin{cases} \operatorname{sd}_{\text{scout}}(\theta_k) & \text{if } \operatorname{sd}_{\text{scout}}(\theta_k) > 0, \\ 1 / \max_m |\partial_k \ell_u(\theta^{(m)})| & \text{else if } \max_m |\partial_k \ell_u(\theta^{(m)})| > 0, \\ \text{skip } k \text{ as probe parent} & \text{otherwise.} \end{cases}$$

2. **1B. Black-Box Scale-Coupling Funnel Pass ($T_{\text{nc}}$, `STAGE_FUNNEL`, Eval-Capped at $\le \min(4d, 256)$ Gradients):**
   - Fast 2-point Rademacher diagonal-Hessian curvature-variance pre-screen (or top-$16$ scout-variance coordinates when $d > 32$, capped at $\le \min(4d, 256)$ total gradient evals — never $O(d^2)$ at $d = 500$!) skips full probing on non-funnel targets (`blr`, `eight_schools_noncentered`).
   - Diagonal precision $P_{ii}(\theta_k)$ is estimated via central finite-difference of $\nabla \ell_u$ (or `HvpEvaluator`/`HessianEvaluator` when advertised) across the physical-unit 5-point stencil $\theta_k(t) = \theta_k^{(0)} + t s_k$, $t \in \{-2,-1,0,+1,+2\}$ (probing only candidate parents passing the pre-screen, capped at top-$8$ parents).
   - Candidate scale edge $k \to i$ passes iff:
     1. Strict 5-point monotonicity of $P_{ii}(\theta_k)$ and $|\log P_{ii}(+2) - \log P_{ii}(-2)| > 1.5$;
     2. **One-sided non-concavity:** $\log P_{ii}(+2) + \log P_{ii}(-2) - 2\log P_{ii}(0) \ge -0.35|\log P_{ii}(+2) - \log P_{ii}(-2)|$;
     3. **Physical-unit fit:** $P_{ii}(\theta_k) \approx A_i e^{-2\alpha_i \theta_k} + B_i$ ($A_i > 0, B_i \ge 0$, $R^2 \ge 0.90$);
     4. **Unit-invariant cycle-free DAG:** Require $s_k|\partial_{\theta_k}\log P_{ii}| > 3 s_i|\partial_{\theta_i}\log P_{kk}|$, sort candidate edges descending by $s_k|\partial_{\theta_k}\log P_{ii}|$, and greedily accept at most one scale parent $p(i)$ per child **only if adding the edge creates no cycle**, then topologically sort.
   - **Laplace-Marginalized Anchor $c_k$:** Maximize $g_k(\theta_k) = \ell_u(\hat{\theta}(\theta_k)) - \frac{1}{2}\sum_{i \in \text{ch}(k)} \log P_{ii}(\theta_k)$ via bounded 1D golden-section/Brent search.
   - **Independent Location-Parent Discovery + Exact Overflow-Proof Precision-Ratio Scale:**
     - Partition into scale-children $C = \{i : p(i) \text{ exists}\}$ and non-children $R = \{1,\dots,d\} \setminus C$. Order all of $R$ strictly before $C$ (and topologically within $C$).
     - At deep-neck stencil point $\theta_{\text{neck}}$, compute $w_{ia} = -H_{ia}(\theta_{\text{neck}})/H_{ii}(\theta_{\text{neck}})$ for $i \in C, a \in R \setminus \{p(i)\}$, admitting location edge $a \to i$ iff $|w_{ia}|(s_a/s_i) > 0.10$:
       $$\hat{\mu}_i(\theta_R) = m_i + \sum_{\substack{a \in R \setminus \{p(i)\} \\ |w_{ia}| s_a / s_i > 0.10}} w_{ia}(\theta_a - \theta_a^*), \qquad \log \sigma_i(\theta_k) = \tfrac{1}{2}\big[\operatorname{logaddexp}(\log A_i - 2\alpha_i c_k, \log B_i) - \operatorname{logaddexp}(\log A_i - 2\alpha_i \theta_k, \log B_i)\big]$$
       (using exact $\log\sigma_i = \alpha_i(\theta_k - c_k)$ when $B_i = 0$), with $\theta_i = \hat{\mu}_i(\theta_R) + \sigma_i(\theta_k) u_i$ and exact bounded derivative $\frac{d}{d\theta_k}\log\sigma_i(\theta_k) = \alpha_i\,\operatorname{sigmoid}(\log A_i - \log B_i - 2\alpha_i\theta_k)$. $DT_{\text{nc}}$ is lower-triangular with strictly positive diagonal $\sigma_i > 0$.

3. **1C. Pulled-Back Charting (`STAGE_CHART`), Whitening (`STAGE_WHITEN`), & Isolated Ridge Shear (`STAGE_QTM`):**
   - Run 2–4 L-BFGS starts on $\tilde{\ell}_u(u) = \ell_u(T_{\text{nc}}(u)) + \log|\det DT_{\text{nc}}(u)|$ (expand up to 12 only on multi-basin or high pilot residual; if unbounded ascent occurs, fall back cleanly to typical-set anchor + diagonal scale and route to NUTS).
   - Merge basins within $d_M < 1.5$ iff 5-point chord valley barrier $\le 0.35$ nats $\to K$ charts $\{\mu_k, L_k\}$.
   - **Metric Whitening ($T_{\text{aff}}$, purely relative $\lambda_{\text{safe}} = 10^{-4}\operatorname{med}(\lambda_+)$):**
     - $d \le 128$: Hessian via `HessianEvaluator`/`HvpEvaluator` when advertised (checking `desc.hessian_source` before labeling exact in provenance!), else central-diff of gradients; conservative over-dispersed SPD eigendecomposition $S = V \Lambda^{-1/2} V^\top$.
     - $d > 128$: Reorthogonalized Lanczos DPLR on $\tilde{H} = D^{-1/2} H D^{-1/2}$ ($D$ from scout/L-BFGS diagonal, $m = \min(3k, 36)$, double-MGS, residual $\le 10^{-2}$, independently probed bulk $b = \max(\theta_{\text{bulk,min}}, \lambda_{\text{safe}})$, empirical bulk-spread heuristic $\le 2.5$ else diagonal $S = D^{-1/2}$), with exact $O(kd)$ square-root $S = D^{-1/2}[b^{-1/2}I + \tilde{V}_k(\tilde{\Lambda}_k^{-1/2} - b^{-1/2}I_k)\tilde{V}_k^\top]$ and exact $k \times k$ Gram-corrected $\log|\det S|$.
   - **Single Coordinate Contract:**
     - If $K = 1$: set global $T_{\text{aff}}(z) = \mu_1 + S z$ and standardized chart $(\tilde{\mu}_1 = 0, \tilde{L}_1 = I)$ in $q_0(z)$.
     - If $K > 1$: set global $T_{\text{aff}} = \mathrm{Id}$, $T_{\text{qtm}} = \mathrm{Id}$, and retain each chart's $(\mu_k, L_k)$ in $q_0(z)$.
   - **Strictly Isolated Mode-Centered Ridge Shear ($T_{\text{qtm}}$, `STAGE_QTM`):**
     - Applied in the post-affine whitened $U_{\text{free}}$ subspace ($w = T_{\text{aff}}(T_{\text{qtm}}(z))$, so local mode is $0$ and local Hessian is $I$!).
     - Define score-nonlinearity $\rho_{\text{aff}}(T) := \operatorname{med}_{x \in \mathcal{V}} \frac{\|\nabla_z \tilde{\ell}_T(z_T) + z_T\|_2}{\|\nabla_z \tilde{\ell}_T(z_T)\|_2 + \|z_T\|_2 + 10^{-12}}$ where each fixed physical validation point $x \in \mathcal{V}$ ($M_{\text{val}} = 32$ points spanning $1\sigma\text{--}3\sigma$ shells, strictly inside `STAGE_QTM`, disjoint from `STAGE_GATE_PILOT`) is evaluated at its candidate-specific preimage $z_T = T^{-1}(x)$.
     - Trigger ONLY if $K = 1$, converged mode, $2 \le |U_{\text{free}}| \le 40$, empirical $2\sigma$-vs-$4\sigma$ radial quadratic-decay check on $U_{\text{free}}$ does not flag polynomial tails ($\Delta\ell / \Delta(r^2)$ drop $\le 50\%$), and $\rho_{\text{aff}}(T_{\text{aff}}) > 0.20$.
     - Align $Q_{\text{free}}$ to the principal directional 3rd-order score-residual subspace (top $r \le 4$ curved modes), fit lower-triangular unit-diagonal shear $S(v)_c = v_c + \sum_{p<c} q_{cp} v_p^2$ via central gradient differences $q_{cp} = \frac{1}{2}\partial_{ppc}\tilde{\ell}_z(0)$ (exact since post-affine Hessian is $I$), and **accept ONLY if** $\rho_{\text{aff}}(T_{\text{aff}} \circ T_{\text{qtm}}) \le 0.75\,\rho_{\text{aff}}(T_{\text{aff}})$ on the exact same physical points $\mathcal{V}$ (rejecting non-finite or zero baseline).
   - **Freeze** $T = T_{\text{nc}} \circ T_{\text{aff}} \circ T_{\text{qtm}}$ and $q_0(z)$:
     $$q_0(z) = \sum_{k=1}^K \pi_k \Big[ 0.50\,\mathcal{N}(\tilde{\mu}_k, \tilde{L}_k) + 0.25\,t_7(\tilde{\mu}_k, 1.15\tilde{L}_k) + 0.15\,t_3(\tilde{\mu}_k, 1.5\tilde{L}_k) + 0.05\,t_1^{\text{ell}}(\tilde{\mu}_k, 2.0\tilde{L}_k) + 0.05\,t_1^{\text{prod}}(\tilde{\mu}_k, 2.0\tilde{L}_k) \Big], \quad \pi_k \ge \frac{0.05}{K}.$$

### 1.4 Phase 2 — Independent Pilot Routing (`STAGE_GATE_PILOT`)
- Draw $M_{\text{gate}} \in [96, 128]$ fresh i.i.d. particles from $q_0(z)$ and compute exact balance MIS weights $\log w_i = \tilde{\ell}_z(z_i) - \log q_0(z_i)$.
- Evaluate **`RoutingGate`** (`GuaranteeLevel::Empirical`) via `numenomics_diag::psis::compute_hz_psis(log_weights, TiedWeightsPolicy::Undefined)`:
  1. $\hat{k} < 0.50$;
  2. $\min(\text{ESS}_{\text{raw}}, \text{ESS}_{\text{smooth}}) / M_{\text{gate}} \ge 0.15$;
  3. **Shift-invariant outer-shell audit** (scale-adaptive $3\sigma, 6\sigma$ shells): $\max_{\text{shell}}[(\tilde{\ell}_z(x) - \log q_0(x)) - \operatorname{med}(\log w_{\text{pilot}})] \le 4.0$ nats.
- Fix $M_{\text{prod}} = \operatorname{clip}(\lceil 1500 / \widehat{\text{eff}}_{\text{pilot}} \rceil, M_{\min}, M_{\max})$ deterministically from pilot statistics BEFORE drawing any production particle (zero post-hoc top-ups).

### 1.5 Phase 3 — Fresh Production Execution (Always Reported, Never Re-Escalated)
- **Route A (`Tier0DefensiveIS`, `STAGE_TIER0_PROD`):** Draw $M_{\text{prod}}$ fresh i.i.d. particles from $q_0(z)$. Compute $\hat{Z}$ strictly from **raw** importance weights ($\mathbb{E}[\hat{Z} \mid q_0] = Z$ when `can_report_evidence(&desc)` holds; never claim $\log\hat{Z}$ unbiased). Always report this batch (downgrade diagnostic label if post-hoc `compute_hz_psis` flags $\hat{k} \ge 0.7$; never re-escalate).
- **Route B (`Tier1RadialJetPoU`, optional when Tier-0 fails with $K = 1$ & localized chart):** Independent `STAGE_TIER1_PILOT` -> fresh `STAGE_TIER1_PROD` using `sample_truncated_t3` (`df = 3.0`, clamping `target_sf` away from `0`/`1` in `student_t3_isf` for exact sampling==density parity), plain i.i.d. rays (or pair-averaged antithetic pair weights before `compute_hz_psis`), and exact PoU weights ($\log w_i = \tilde{\ell}_z + \log \rho_{c_i} - \log \pi_{c_i} - \log q_{c_i}$).
- **Route C (`TemperedSmc`, when $K \ge 2$ or shell audit flagged):**
  - Tune & **freeze** temperature ladder $0 = \beta_0 < \dots < \beta_T = 1$ (Winsorized pilot stats only) and HMC step sizes on demoted pilot (`STAGE_SMC_PILOT`).
  - Launch $N$ **fresh unit-weight particles** from smooth analytic $q_0(z)$ on `STAGE_SMC_PROD`. At step $t = 1,\dots,T$:
    1. Compute $G_i = \exp\big((\beta_t - \beta_{t-1})(\tilde{\ell}_z(z_i) - \log q_0(z_i))\big)$ (with non-finite $\tilde{\ell}_z \mapsto G_i = 0$);
    2. Accumulate $\log \hat{Z} \mathrel{+}= \log\big(\frac{1}{N}\sum_{i=1}^N G_i\big)$ **before** resampling;
    3. Perform full systematic resampling using normalized $G_i$;
    4. Apply $\pi_{\beta_t}$-invariant HMC/MALA mutations using exact log-sum-exp responsibility-weighted $\nabla_z \log q_0(z)$.
- **Route D (`FlattenedNuts`, unimodal fallback, `STAGE_NUTS`):**
  - Run `numenomics_algo::nuts::run_nuts_chain` through `FlattenedEvaluator<E>` (per-chain only for 1-vs-$N$-thread bit-identity!) with overdispersed starts and **expanding-window Fisher position+score diagonal mass-matrix adaptation** (windows 25–50–100–200 refreshing every $\le 100$ draws, discarding initial fast transient, ending with step-size-only freeze window; accumulating `(z, grad)` only on non-divergent finite-gradient steps; requiring $\ge 10$ distinct draws and positive finite moments; log-space shrinkage $n/(n+5)$ toward $0$; $\log m_j^{-1} \in [-\ln 10^3, +\ln 10^3]$; retaining previous valid coordinate on failure; resetting step size $\epsilon$ after each metric installation).
  - Discard warmup; compute $\hat{R}$, bulk/tail ESS, and divergences in original $\theta$-space.
  - Optional split-half Warp-III / Meng-Wong bridge on `STAGE_BRIDGE` when `OutputRequest::AbsoluteEvidence` and `can_report_evidence(&desc)` hold.

### 1.6 Rust Crate Layout & Certified Planner Bridge (`Numenomics/numenomics`)
- `crates/numenomics-algo/src/transform.rs`: `FrozenTransform` (`T_nc o T_aff o T_qtm`), `FlattenedEvaluator<E>`, reorthogonalized Lanczos DPLR (WASM-clean, zero `std::time`, zero OS threads).
- `crates/numenomics-algo/src/jet_sheaf.rs`: Clamp `target_sf` in `student_t3_isf` so `sample_truncated_t3` has exact sampling==density parity.
- `crates/numenomics-algo/src/nuts.rs`: Expanding-window `MetricAdaptation::FisherGeometricMean` + classic Welford position-variance mode for ablation.
- `crates/numenomics-algo/src/cascade.rs`: Thin WASM-clean router returning `CascadeOutcome { result, route, gate, companion_log_evidence, recovered_funnel, n_nonfinite, eval_count }` strictly honoring `can_report_evidence(&desc)` and `GuaranteeLevel::Empirical`.
- `crates/numenomics-engine/src/lib.rs`: `run_cascade_parallel` (Rayon bit-identical 1 vs $N$ threads) + explicit planner routing for `GuaranteeLevel::Certified` requests to `numenomics_algo::{crown_os, stein_sos}` verified by `numenomics_core::cert::{CrownOsVerifier, SteinSosVerifier}` (only when caller supplies an eligible `IntervalBoundTarget`; documenting `crown_os` box-truncation/proposal-cap scope and `stein_sos` observable-bound scope).
- `bindings/numenomics-ffi/src/lib.rs`: `numenomics_run_cascade` C-ABI entrypoint shared with Python/Stan benchmarks.

---

## 2. Cleanly Decoupled Companion Workstreams (`apin/contenders_cascade/`, Zero Referee Edits)

1. **`cascade_sampler.py` + `gpu_cascade.py`:** Thin Python FFI wrapper calling `libnumenomics_ffi.so::numenomics_run_cascade` on CPU + lean $\le 2$-XLA-kernel JAX GPU-T4 Cascade (transparently reporting `gpu_hier_500g_20k`'s diagonal-Laplace reference issue alongside the official unmodified referee score).
2. **`self_play_bayes_afl.py`:** Upgraded Paper 03 `Bayes-AFL` self-play loop (independent oracle gate $\tau_{\text{orc}} = 0.15 < \tau_{\text{err}} = 0.25$, overdispersed init, 2-seed silence-preserving `ddmin`, 3-gen dev AST pool + 1 sequestered final held-out panel).
3. **Standalone Sibling Arena Contenders (`opt`, `audit`, `pde`, `sbi`):** Cleanly separated from `Cascade` core; zero referee edits; zero target fingerprinting; sound 2-ULP-slack Interval B&B + full-covariance CMA-ES (`opt`); whitened studentized multi-scale IMQ-KSD wild-bootstrap `BayesAFLAuditor` subclass (`audit`); general quadratic-probe Riccati + Sobol QMC control-variate Feynman-Kac (`pde`); OT-CFM with declared-only bounds & full-support defensive amortized IS (`sbi`/`amortized`).

---

## 3. Stan Forums Showcase & Twitter Demo Video

- **Title (local draft for Max to post per `AGENTS.md` Rule 2):** *"Can a black-box sampler recover hand non-centering in Stan? Introducing Numenomics Cascade"*
- **Controlled 7-Arm Benchmark Hypothesis Test on Unmodified `eight_schools_centered.stan` (BridgeStan, $R=20$ seeds, exact 1D-quadrature ground truth $P(\tau < 1 \mid y) = 0.199901$, charging scouting + warmup, separating precompiled execution from cold build):**
  1. `Numenomics Cascade` (Full End-to-End) on centered `.stan` (printing recovered $\hat{\alpha}, \hat{c}_k, w_{j,\mu}$),
  2. **Transform Isolation Arm A:** Rust NUTS (Fisher metric) with Cascade's $T_{\text{nc}}$ **ON**,
  3. **Transform Isolation Arm B:** Rust NUTS (Fisher metric) with Cascade's $T_{\text{nc}}$ **OFF**,
  4. `CmdStan` NUTS on centered `.stan`,
  5. `nutpie` NUTS (default diagonal Fisher) on centered `.stan`,
  6. `nutpie` with `transform_adapt` (normalizing-flow adaptation) on centered `.stan`,
  7. **Positive Control:** NUTS on hand-written `eight_schools_noncentered.stan`.
- **Breadth & Honesty Sweep:** All 5 `stan_core` BridgeStan models + `eight_schools_centered` + 1 honest escalation showcase + SBC rank uniformity + full disclosure of any failure/refusal.
- **Twitter Demo Video (28s, 60fps, 1080p MP4 rendered on Colab from real computed trajectories):** Unmodified `eight_schools_centered.stan` (NUTS divergences vs. Cascade black-box flattening into the neck over exact 1D-quadrature contours) + separated multimodal comparison + clean honest benchmark scoreboard.

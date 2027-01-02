# Cascade Engine and Rust Guides

Numenomics exposes its canonical **Cascade** posterior inference engine under `numenomics_engine::cascade` (re-exporting `numenomics-cascade`). Cascade combines a two-layer adaptive MCMC architecture (Layer-1 black-box Adaptive-WALNUTS, `FrozenStudentImh`, `ESS+ASIS`, and fast approximate modes `optimize` / `laplace` / `pathfinder` + Layer-2 always-on white-box `ModelGraph` passes and compiled densities) with formal verification of its core invariants.

## Canonical Cascade Entry Points

| API | Role | Key Types & Notes |
| :--- | :--- | :--- |
| `numenomics_engine::cascade::run_cascade` | Layer-1 black-box sampling | `CascadeConfig`, `OutputContract`, `FnTarget` — Adaptive-WALNUTS, `FrozenStudentImh` heavy-tail fast path, black-box `CondGaussianTransport` / `SubspaceFunnel` / `ChildFunnels` / `NeckPencilTransport`, coordinate symmetry, basin evidence, smooth early exit |
| `numenomics_engine::cascade::run_cascade_with_model` | Layer-2 white-box + Layer-1 sampling | Accepts an optional PPL-agnostic `ModelGraph` (native `.num` `ReducedPosterior` or `stanc3 --debug-mir`), enabling exact AD HVP, Schur/Woodbury collapse, `ESS+ASIS` for uncollapsed GPs, plate-shared metrics, and compiled densities |
| `numenomics_cascade::optimize` / `laplace` / `pathfinder` | Fast inference modes | L-BFGS MAP / penalized MLE (`OptimizeConfig`), Laplace Gaussian approximation at the MAP mode (`LaplaceConfig`), and multi-path Pathfinder with PSIS importance resampling (`PathfinderModeConfig`) |

### Running Cascade

```rust
use numenomics_engine::cascade::target::FnTarget;
use numenomics_engine::cascade::{
    CascadeConfig, OutputContract, run_cascade, run_cascade_with_model,
};
use numenomics_engine::ir::ModelGraph;

let target = FnTarget::new(
    4,
    |x| -0.5 * x.iter().map(|&xi| xi * xi).sum::<f64>(),
    |x, grad| {
        let mut lp = 0.0;
        for (i, &xi) in x.iter().enumerate() {
            lp -= 0.5 * xi * xi;
            grad[i] = -xi;
        }
        lp
    },
);

let cfg = CascadeConfig {
    max_evals: 25_000,
    n_chains: 4,
    draws_per_chain: 500,
    seed: 42,
    output_contract: OutputContract::IndependentBatch,
    ..CascadeConfig::default()
};

// Layer-1 black-box entry point:
let out = run_cascade(&target, &cfg);
assert!(!out.abstained);

// Layer-2 white-box entry point (passes optional PPL-agnostic `ModelGraph`):
let model: Option<ModelGraph> = None;
let out_wb = run_cascade_with_model(&target, model.as_ref(), &cfg);
assert!(!out_wb.abstained);
```

### Explicit `OutputContract` separation

Cascade enforces an explicit contract boundary between sample generation and expectation estimation:

- **`OutputContract::IndependentBatch` (default):** returns fresh MCMC draws or exact conditional-Gaussian lifts only. Antithetic pairs and digital-shift RQMC sequences are statically forbidden (`numenomics_kernels::v06_output_contract_allows_rqmc`) so downstream callers never receive negatively correlated pairs masquerading as i.i.d. draws.
- **`OutputContract::IntegralEstimate`:** unlocks frozen two-round defensive Student-t + Gaussian mixture importance sampling with Owen-scrambled / XOR digital-shift Sobol nets (`R_0 = 8`), antithetic pairs, and replicate MCSE reporting in `out.integral_estimate`.

### Layer-2 always-on white-box `ModelGraph` passes

When a native `.num` model (via `NativeCascadeSession` bridging compiled `ReducedPosterior` directly to Layer-2 `ModelGraph` with exact forward-over-reverse AD Hessian-vector products via `Target::log_density_hvp`, zero `stanc3` required) or a Stan program (`.stan`) / pre-dumped `stanc3 --debug-mir` + data JSON (`ModelGraph::from_stan_mir`) is available, Cascade automatically runs strictly sound structural passes before falling back seamlessly to Layer-1 black-box inference:

- **Pass 0 (Affine peeling):** peels leading `u = A * z + b` transforms, and compositions of them, to restore axis-aligned sparsity.
- **Pass 1 (Structural hierarchical non-centering):** extracts exact lower-triangular scale-location DAG bijections (including Regularized Horseshoe and chained bivariate Cholesky blocks) with exact analytical VJP pullbacks and optional Stage-1 empirical partial non-centering (`alpha_c`). All edges run as one batched program of `v` (`numenomics_ir::FunnelMap`), which computes shared subexpressions once and equal operations as vector loops; that the batches change neither values, gradient nor log-Jacobian is proven in [`StraightLine.lean`](https://github.com/Numenomics/pudding/blob/main/lean/src/Cascade/Transforms/StraightLine.lean).
- **Pass 2 (Certified conditional-Gaussian Schur & Woodbury collapse):** requires zero opaque leaves, verified by `numenomics-kernels`'s Anneal-proved checkers, and eliminates either diagonal/CPR blocks via exact unit-step gradient secant + setup-verified symbolic diagonal precisions (`SchurCollapsedTarget`, 2 metered gradient evaluations per reduced step, 1 per exact lift) or certified `N < P <= 256` regression blocks via exact matrix-determinant/Woodbury marginalization (`WoodburyCollapsedTarget`, 2 metered gradient evaluations per reduced step, 1 per Matheron lift).
- **Plate-shared block metrics:** detects uniform exchangeable plates (`K >= 2`, `4 <= m <= 100`) from `ModelGraph` and fits `D^{1/2} (I_K ⊗ B) D^{1/2}` metrics for `d > 100`.

A target that adds an expression the lifter cannot read keeps the structure of all its other terms: only that term becomes an opaque leaf.

### Fast Inference Modes (`optimize`, `laplace`, `pathfinder`)

Alongside full MCMC sampling (`cascade` and `nuts`), `numenomics-cascade` provides three fast approximate modes behind a unified `InferenceMode` enum (also available via CLI `numenomics optimize` / `laplace` / `pathfinder` / `sample --mode`, Python, R, Julia, and C FFI):

- **`optimize` (`OptimizeConfig`):** L-BFGS mode finding returning the MAP estimate (with the Pass 6 support Jacobian included by default) or the constrained penalized MLE (`jacobian = false`).
- **`laplace` (`LaplaceConfig`):** Gaussian approximation at the MAP mode (unconditionally including the Pass 6 support bijector log-Jacobian), reporting `log_det_cov`, `hessian_method`, `hessian_regularized`, and `laplace_log_z` whenever normalization provenance is `Exact`, optimization converged, and `-H(q*)` is unregularized strictly SPD.
- **`pathfinder` (`PathfinderModeConfig`):** Multi-path L-BFGS variational trajectories with PSIS importance resampling, reporting `pareto_k` and `elbo` diagnostics alongside `numfit/v1` draws.

### `ESS+ASIS` for Uncollapsed Gaussian Processes

When a model contains an uncollapsed latent Gaussian Process (for example, non-Gaussian GP likelihoods such as Poisson or Bernoulli-logit GPs that cannot be marginalized analytically in Pass 4), Cascade can interleave **Elliptical Slice Sampling (ESS)** on the latent GP field with **Ancillarity-Sufficiency Interweaving (ASIS)** hyperparameter updates whenever the sharpness gate (`ess_asis_sharpness_gate_admits`) admits. This preserves exact target invariance while dramatically accelerating mixing across both data-rich and prior-dominated lengthscale/amplitude regimes.

### Compiled density

A model whose source can be lowered completely is sampled on a native density instead of the caller's target (usually Stan's autodiff). `numenomics_ir::CompiledDensity` is a batched reverse-mode program in which Gaussian likelihoods are replaced by exact summaries (cell means, a triangular QR factor), so the cost of a gradient follows the number of coefficients and groups, not the number of observations.

`ModelGraph::compile_density` builds it from the lifted graph, or straight from the model source where the graph is no good starting point: user functions, ordered and Cholesky-correlation parameters, matrix functions (Cholesky factors, symmetric eigendecompositions, products, `gp_exp_quad_cov`), compiled CDFs and special-function reverse-mode AD (including regularized incomplete beta/gamma, normal/Student-t/Cauchy/Weibull/Gamma/Beta CDFs & log-CDFs, `erfc`/`erfcx`, and `log_bessel_i0`), long recurrences, and `integrate_ode_rk45`. The latter repeats Stan's solver step for step, because at the tolerances models use two correct solvers differ by far more than the check below allows. Anything not covered (for example simplex and discrete parameters, or a support that cannot be proved from the structure) is refused with a reason, never approximated, and the run stays on the target.

The target still decides what is sampled:

- **After the run** the compiled value and gradient must match the target at 16 draws of every chain, without exception. The log-densities may differ by at most `1e-4`, up to one additive constant. On any mismatch all draws are discarded, and the run repeats on the target without the lifted graph, because a graph that contradicts the target gives no reliable structure either.
- **Before the run** 8 random points must match as well, so that a wrong density is not sampled in vain. Only here is a mismatch excused if rounding explains it: a wrong lift differs from the target by a smooth function, rounding by erratic amounts. At least 4 points must still match.
- **Values outrank gradients.** If only the gradients differ, finite differences of both log-densities decide which one is right. Stan's gradient of `eigenvectors_sym` is wrong for repeated eigenvalues, for example; a note in the diagnostics reports such cases. This applies only where gradients merely guide proposals. When coordinates were integrated out (Schur or Woodbury collapse), their conditional means come from gradients, so both gradients must agree, to `1e-4` posterior standard deviations.
- **The budget covers everything:** the checks, a discarded run and its repetition. If nothing is left for the repetition, the run abstains.

The rule that releases draws, the choice of the audited draws and the budget arithmetic are proven (`numenomics_kernels::v06_density_gate`). The floating-point comparison behind each verdict is only tested, and an audit cannot see an error in a region that the sampler never visits.

`CascadeDiagnostics::compiled_density_active` says which density was sampled. `total_evals` counts every evaluation, compiled and discarded ones included; `oracle_evals` counts the calls to the target. An external call meter sees only the latter, so evaluation budgets and ESS per evaluation must use `total_evals`.

Set `CascadeConfig::enable_compiled_density = false` or `NUMENOMICS_CASCADE_COMPILED=0` to always sample the target.

### Layer-1 black-box funnels & smooth fast paths

Without a model (and when `whitebox_funnel_edges == 0`, `d <= 64`), `cascade::engine::cond_gaussian` first probes for exponential-precision conditional-Gaussian drivers (`35 + 4d` metered gradient probes) using rank-3 second-difference score-subspace intersection and constructs a bounded exact conditional-Gaussian transport `(t, z)`. When declined, `cascade::engine::subspace_funnel` looks for funnels in the warmup draws and their gradients across three disjoint folds (fit, select, and deployed bounded gate), undoing a funnel only if it narrows the range of scales at least twofold on held-out draws. `enable_funnel = false` switches all of them off.

In higher dimensions (`d > 64`), `cascade::engine::neck_pencil::NeckPencilTransport` recovers multi-driver hierarchical funnels from a two-Hessian generalized-eigenvalue pencil in the prior-dominated neck. Each candidate block is gated by a one-sided neck-mass scaling check `kappa / n < 0.5` (midpoint separation formalized in `Cascade.Transforms.NeckPencil.neckMassRate_midpoint_separation`), which admits genuine scale priors even when strong shrinkage pushes `g'(t) / n < -0.5` while rejecting non-centered likelihood blocks (`kappa / n ≈ 1`), paired with an empirical separability discrepancy guard (`max_neck_mass_sep = 4.0`).

When neither finds a scale shared by several coefficients, `cascade::engine::child_funnels` looks for posteriors in which every coefficient has a scale of its own, such as a regularized horseshoe. It works in any dimension and any rotation, from gradients alone:

1. Four Hessians show whether any precision varies between draws. If not, the search ends there. Twenty more, jointly diagonalized, give the coefficients ("children").
2. Gradients on both sides of 40 draws along each child give its precision and how that depends on every other coordinate, and separate the children from each other. This repeats until the error at the points of the Hessians, which the fit does not see, stops falling.
3. Each child is probed once more deep in its own neck, where its direction shows most precisely.

The transport then divides each child by its scale. It is installed only if it at least halves the spread of the scales at held-out points, and only if there is enough to gain: `p` children whose log-scales have a standard deviation `σ` are about `p σ²` nats away from Gaussians of constant scale, and this has to be at least one. For fewer nats, the gain does not pay for the change of coordinates, which resets the metric and takes a part of warmup: 90 such transports, for one to six children of small networks and hierarchical models, reduced the effective sample size per gradient by 30% for the slowest coordinate and by 20% for the typical one. An installed transport is fitted again later in warmup, when the chains have seen more, unless nothing varies in its coordinates any more. A fit may take at most a quarter of the evaluations and of the time that warmup has left, and of the work it could save. The children have to be clearly narrower than the coordinates that drive them. Otherwise nothing is installed. The mathematics is proven in [`ChildFunnels.lean`](https://github.com/Numenomics/pudding/blob/main/lean/src/Cascade/Transforms/ChildFunnels.lean), and the budget and admission rules are verified with Anneal (`numenomics_kernels::child_funnels`).

On multimodal targets, Phase-0 `scout.basins` (including saved local Cholesky factors) are handed directly to `MultiChartBridge` via `run_cascade_with_seeded_basins_and_plan` without re-running `find_basins()`. On verified smooth targets, Anneal-verified `v06_early_warmup_exit` exits warmup early (~step 256) and `v06_walnuts_smooth_disable` disables WALNUTS micro-stepping in production.

In Cascade, verified elliptical Student-t and multimodal Student-t posteriors (`d <= 96`) route to `CascadeKernel::FrozenStudentImh`: a scale-free two-radius affine radial score probe, multi-shell far-field gradient residual checks, and a held-out 96-draw pilot (`rel_ess >= 0.35`, cold IMH acceptance `>= 0.70`, `max_w / mean_w <= 5.0`, Pareto `k_hat <= 0.50`) admit a frozen `StudentTMixture` proposal before production, which then runs 1-eval cached IMH transitions interleaved with fixed-stride RWMH rescue steps.

### Copies of one basin

Many posteriors come in copies. Exchanging the labels of two mixture components, flipping the sign of a latent factor together with its loadings, or relabelling the hidden units of a network leaves the density as it is. The copies hold equal mass, but no chain crosses between them, and a scout takes them for basins of their own.

After the scout, and before a kernel is chosen, `cascade::engine::coordinate_symmetry` looks for signed permutations of the coordinates that preserve the density. It takes 2 to 4 gradients to see that there are none, unless some coordinates look interchangeable at first, and up to about `40 d` plus two per basin and coordinate to find them. If there are any:

- they are completed to the group that they generate;
- scouted basins that are copies of each other are folded into one, so that a posterior whose only modes are copies is sampled as a unimodal one;
- warmup moves the chains into one copy, so that they share a metric;
- each draw is moved by a symmetry of its own, drawn uniformly from the group, which covers every copy with equal weight.

The last step repairs any imbalance between copies and nothing else (`spread_restores_iff` in [`CoordinateSymmetry.lean`](https://github.com/Numenomics/pudding/blob/main/lean/src/Cascade/Transforms/CoordinateSymmetry.lean)): basins that are no copies of each other have to get the right share of the draws before. A basin with more copies holds more mass, so `MultiChartBridge` gets a chart for every copy (up to 24 in total, and those that the scout saw if there are more), and the masses that place chains count the copies.

Every candidate has to reproduce the density and its gradient at random points around the origin and inside each scouted basin. 64 draws and their images are compared in warmup, and up to 256 at the end. If they disagree, the run starts over without the symmetry. Up to rounding, the Lean file proves what the method rests on, and the integer rule that picks a symmetry is verified with `cargo anneal`.

The search finds a symmetry only if that is a signed permutation of the *unconstrained* coordinates. Exchanging components under a free simplex of three or more weights is not, because the simplex transform is not symmetric. Runs with an evaluation cap skip the search. R-hat and effective sample size of a coordinate that the symmetry moves say nothing about mixing after the draws are spread. Look at functions that it preserves, such as the log density or predictions: `symmetry_rhat` is the largest R-hat of a set of them. `enable_symmetry = false` switches all of this off.

### Choosing between basins

Chains that sit in different basins each look converged, so basins have to be weighed against each other. When the scout sees more than one basin and `d <= 80`, `cascade::engine::basin_explorers` runs a tournament before warmup: short chains start from tempered, dispersed and scouted positions, and those that explore the same basin are weighed together: no barrier separates them, and their draws reach the same log-density. The second condition matters, because a chain that is still climbing, or stuck on a shoulder, often has a clear path to the peak. `cascade::engine::basin_evidence` estimates the log mass of each by bridge sampling. The production chains then start in the remaining basins in proportion to mass. Chains are tested the same way between the warmup stages.

A basin is dropped only if it is provably negligible: the upper bound on its log mass has to lie more than 15 nats below a lower bound on that of the whole posterior, so that it holds at most `3.1e-7` of it. For every candidate mass, a product over the draws has an expectation of at most one if the candidate is right, and by Markov's inequality it is rarely large. Candidates for which it is large are ruled out. This holds at every sample size and for basins of any shape, and needs no variance estimate and no tuned margin. Each decision drops a given basin that is not negligible with probability at most `1e-3` ([`BasinEvidence.lean`](https://github.com/Numenomics/pudding/blob/main/lean/src/Cascade/Transforms/BasinEvidence.lean), `wrong_drop_measure_le`).

The lower bound rests on independent draws from a fitted reference density and assumes nothing about the chains. The upper bound does: it counts a chain's draws by their effective number, as if they were that many independent ones, which simulations support but no theorem covers. The chains need not have mixed. Each is judged on its own and the widest bound counts, because an average over all of their draws would be wrong by an unknown amount if they sit in different parts of the basin. The number of draws, about `d² / 10` per basin, affects only the effort.

A chain that starts far out climbs for a while before it settles. Those draws belong to no basin, and their mean lies in none, so each round drops the older half of a chain as long as its two halves do not move at the same level of log density. That choice looks at the draws, so every cut makes the test that follows stricter by a factor of ten, and the error probabilities of all windows that could have been left still add up to the one above (`selected_window_evidence`).

If the bounds do not settle the matter within the search, the basin stays, and chains are assigned by the estimates. A basin, or a part of one, that no chain entered cannot be weighed. The notes of a run give an estimated bound on the probability that one more start would have found a new one.

Under a time limit, the search may use up the warmup window but no more. The kernel then gets at least two fifths of the time that is left, taken from sampling, to find its step size and metric (`cascade::engine::warmup_split`, verified with Anneal as `numenomics_kernels::warmup_split`). A search that is cut short drops no basin without the evidence above. Its last complete round stands. If that round left a basin without a mass, the chains take turns in all that remain, and if no round was completed, they start in the basins of the scout. The notes of the run say which of these happened and how many basins were left undecided. Runs with an evaluation cap skip the search. If a chain has no step size of its own when the budget ends, the run abstains.

### Tracing a run

`numenomics-worker --trace DIR` (or `NUMENOMICS_CASCADE_TRACE=DIR`) writes the warmup draws, gradients and routing decisions of a run to `DIR`. It does not change the run.

### Coupled burn-in diagnostics

The optional `require_coupled_burnin` flag defaults to `false` in Rust and in the worker's JSON configuration. Setting it to `true` currently returns an abstention before warmup, with no draws. Cascade's production chains start from fitted states and use different transitions from the standalone coupling experiment. A bound for that experiment cannot certify the returned draws.

Use `certify_uncensored_coupled_burnin` with `require = false` to inspect the standalone experiment. The observed meeting times and `empirical_mean_count` describe the simulated pairs. Even a complete batch with a mean count of zero can miss a distant mode. Only a valid caller-supplied domination bound for the same target can support a certificate for the diagnostic kernel. When no certificate is available, `certified` is false, `burn_in` is absent and `tv_upper` is 1.

Older JSON reports keep the observed meeting times. Loading a saved empirical zero can no longer restore a total variation guarantee. Rust callers constructing `CoupledBurnInCertification` or `RunDiagnostics` directly must account for the added fields. Use `..` when matching diagnostic records and `mean_lagged_meeting_count` in place of the deprecated `tv_bound` statistic.

### Worker CLI (`numenomics-worker`)

`numenomics-worker` runs Cascade over `apin` Broker v1/v2 sockets and BridgeStan shared libraries. Use `--release` (`./target/release/numenomics-worker`) for fast local iteration, or `--profile dist` (`./target/dist/numenomics-worker`, `lto = "fat"`, `codegen-units = 1`, `panic = "unwind"`) for benchmark and distribution binaries. Standalone batch CLI/benchmark binaries (`numenomics`, `num_bench`) can additionally opt into `--profile dist-bin` (`panic = "abort"`, never for `numenomics-worker`, `numenomics mcp`, or FFI/Python/R shared libraries) or profile-guided optimization via [`scripts/build_pgo.py`](../scripts/build_pgo.py):

```bash
cargo build --profile dist -p numenomics-engine --bin numenomics-worker

# BridgeStan shared library (pass `--stan-file` for Layer-2 white-box IR)
./target/dist/numenomics-worker \
  --bridgestan-so path/to/model_model.so \
  --stan-file path/to/model.stan \
  --data data.json \
  --max-draws 500 \
  --max-evals 100000 \
  --n-chains 4 \
  --seed 42 \
  --out draws_v2.bin

# APIN broker mode
./target/dist/numenomics-worker --broker-fd 3 --dim 10
```

## Extended Rust examples

Runnable multi-file examples live in the crate `examples/` directories:

- **Custom `SyncOracle` with multi-chain NUTS:** `cargo run -p numenomics-engine --example nuts_custom_oracle` ([source](../crates/numenomics-engine/examples/nuts_custom_oracle.rs))
- **Tour of specialized algorithms (Importance + HZ-PSIS, Jet-Sheaf Atlas, Polished INLA, Coalescence HMC, CROWN-OS\*):** `cargo run -p numenomics-engine --example algorithms_tour` ([source](../crates/numenomics-engine/examples/algorithms_tour.rs))
- **Simulation-based inference (`Prism`) and PFN v2 (`RawPredictivePfn`, `FrozenPfnV2`, `BaggedMartingalePosterior`):** `cargo build --release -p numenomics-sbi --example pfn_v2_worker` ([`numenomics-sbi`](../crates/numenomics-sbi/src/lib.rs))

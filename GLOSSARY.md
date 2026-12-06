# Numenomics

The probabilistic inference domain of `numenomics`: turning statistical models authored in external ecosystems into typed posterior draws, weighted particle sets, unbiased estimates, certified bounds, and finite-sample diagnostics without introducing a new modeling language.

## Language

### Model Representation & Capabilities

**Oracle**:
A mathematical evaluation target defined over a declared coordinate space that supplies log-density values and, optionally, higher-order, batched, pointwise, structural, or generative queries. Baseline Oracles (`LocalOracle`) require only caller-thread execution; `SyncOracle` refines `LocalOracle` for adapters proven safe across OS worker threads.
_Avoid_: Model, target function, likelihood, posterior object

**Capability Tier**:
A formally declared class of mathematical queries an Oracle can answer, such as first-order gradients, Hessian-vector products, batched scalar log-densities, directional or path Taylor jets, pointwise observation scores, split prior/likelihood evaluations, or certified bound enclosures.
_Avoid_: Feature flag, trait level, backend capability

**Execution Affinity**:
The threading contract declared by an Oracle (`CallerThreadOnly`, `AnyThreadSerialized`, or `ConcurrentWorkers`) specifying which OS threads may legally invoke its evaluator.
_Avoid_: Thread safety flag, mutex mode, parallel flag

**Density Semantics**:
The structured provenance record declaring an Oracle's reference measure, coordinate space, normalization provenance (`Exact`, `KnownRelative`, `Unnormalized`, or `Unknown`), and whether the unconstrained change-of-variables log-Jacobian determinant is included.
_Avoid_: Propto flag, target mode, density option

**Parameter Space**:
The paired unconstrained Euclidean space in which inference operates and constrained scientific domain in which results are reported, linked by an invertible diffeomorphism.
_Avoid_: Domain, support, transform space

**Bridge**:
An ecosystem adapter that exposes a statistical model authored in an external language or framework (such as a BridgeStan-compiled Stan library, a `LogDensityProblems.jl` model, or a Python/R callable) as an Oracle without rewriting the model.
_Avoid_: Plugin, connector, frontend, PPL wrapper

**Model Graph**:
A multi-target inference problem whose vertices are distinct Oracles and whose edges carry explicit coordinate correspondences and normalized conditional pseudo-priors for reconciling relative marginal likelihoods across models.
_Avoid_: Model suite, comparison DAG, model registry

### Execution, Precision & Randomness

**Inference Plan**:
An immutable specification pairing an inference algorithm, its required Capability Tiers and Density Semantics, an `ExecutionPrecision`, an `ExecutionTarget`, and a deterministic root seed. Only a validated `ValidatedPlan` produced by `numenomics-core` may execute.
_Avoid_: Job config, sampler settings, run spec

**Execution Target**:
The hardware and concurrency environment chosen to execute an Inference Plan, such as caller-thread CPU, multi-core CPU, browser WebAssembly (`wasm32` with `std`), or a capability-probed GPU device.
_Avoid_: Backend, runtime, compute engine

**Execution Precision**:
The floating-point arithmetic policy governing numerical execution (`Fp64`, `MixedDraftFp64Verify`, or `Fp32Approx`). Execution precision governs rounding and numerical fidelity; it never by itself confers a mathematical certificate.
_Avoid_: Dtype, float mode, exact mode, accuracy setting

**Guarantee Level**:
The epistemic status attached to an Inference Result (`Empirical`, `ExactReplay`, `Certified`, or `Uncertified`), decoupled from `ExecutionPrecision`. `Certified` is issued only by an independent verifier checking explicit mathematical assumptions and replayable proof inputs.
_Avoid_: Exactness flag, verified float, precision level

**Substream**:
A counter-addressable, cryptographically isolated random number sequence deterministically derived from a root seed using `Philox-4x32-10` for a specific phase domain, chain/replicate, step index, and subdraw lane.
_Avoid_: RNG instance, thread seed, random state

**Draft Oracle**:
A frozen surrogate or lower-precision Oracle used strictly to propose candidate moves or trajectories that are verified against an exact target Oracle to preserve target invariance.
_Avoid_: Proxy model, approximate target, fast model

**Coalescence**:
The exact meeting of two coupled Markov chains at identical states in finite random time, yielding signed unbiased finite-time expectation estimates without asymptotic burn-in.
_Avoid_: Coupling convergence, chain merge, mixing

### Outputs, Diagnostics & Certification

**Inference Result**:
The canonical, self-describing result returned by executing a `ValidatedPlan`, carrying immutable provenance, a `GuaranteeLevel`, a payload-appropriate `DiagnosticReport`, and a strictly typed `ResultPayload` (`ChainDraws`, `WeightedParticles`, `SignedUnbiasedEstimate`, `CertifiedBound`, `ModelGraphEvidence`, or `AuditVerdict`).
_Avoid_: Fit object, trace, output blob, generic sample buffer

**Diagnostic Report**:
A structured mathematical summary attached to an Inference Result whose metrics are type-restricted to match the `ResultPayload` (for example, split rank-$\hat{R}$ and uncapped ESS for `ChainDraws`, Tail Concentration Index for `WeightedParticles`, meeting times and censoring status for `SignedUnbiasedEstimate`).
_Avoid_: Summary stats, health check, metrics report

**Tail Concentration Index**:
The estimated Pareto tail shape parameter—distinguishing exact Pareto-oracle concentration bounds from fitted finite-sample diagnostics (`k_2nd`, heuristic `k_safe`, and Fisher buffer) and preserving distinct tied-weight outcomes across consumers.
_Avoid_: k-hat score, PSIS score, weight metric

**Certificate**:
A mathematically verifiable proof artifact emitted by an independent verifier (such as outward-rounded interval coverage for CROWN-OS\* or exact-dyadic PSD Gram verification for Stein-SOS) carrying explicit assumptions, verified bounds, and replayable proof inputs.
_Avoid_: Confidence interval, error bar, credible interval, diagnostic pass

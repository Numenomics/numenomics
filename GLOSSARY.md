# Numenomics

The probabilistic inference domain of `numenomics`: turning statistical models authored in external ecosystems into typed posterior draws, weighted particle sets, unbiased estimates, certified bounds, and finite-sample diagnostics without introducing a new modeling language.

## Language

### Model Representation & Capabilities

**Oracle**:
A mathematical evaluation target represented under the minimal `LocalOracle` base handle (`!Send`, `!Sync` allowed) and split cleanly by mathematical contract into **`DensityOracle`** (supplies `log_density` over a declared coordinate space and reference measure, plus optional higher-order, batched, pointwise, or structural queries), **`SimulatorOracle`** (likelihood-free prior/data simulation and conditioning for Paper 12 / SBI with **no fake `log_density`**), and **`TractableSimulatorOracle`** (implementing both). **`SyncOracle`** refines `DensityOracle` with `Send + Sync` and `WorkerEvaluator: Send + 'static` exclusively for adapters proven safe across OS worker threads.
_Avoid_: Model, target function, likelihood, posterior object

**Capability Tier**:
A formally declared class of mathematical queries an Oracle can answer, such as first-order gradients, Hessian-vector products, batched scalar log-densities, directional or path Taylor jets, pointwise observation scores, split prior/likelihood evaluations, or certified bound enclosures.
_Avoid_: Feature flag, trait level, backend capability

**Execution Affinity**:
The threading contract declared by an Oracle (`CallerThreadOnly`, `AnyThreadSerialized`, or `ConcurrentWorkers`) specifying which OS threads may legally invoke its evaluator and release its context. `CallerThreadOnly` FFI adapters enforce registration-thread OS `ThreadId` identity on both evaluation and release; independent parallel dispatch requires **both** `SyncOracle` **and** `ConcurrentWorkers`.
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

**Inference Plan & Prepared Run**:
An immutable specification pairing an inference algorithm, its required Capability Tiers, `OracleKind`, `ReferenceMeasure`, `DensitySemantics`, `ExecutionPrecision`, and a deterministic root seed. Calling `prepare(oracle, device)` (or `prepare_parallel(oracle, device)`) in `numenomics-core` validates all contracts and binds the actual Oracle reference, probed device handle, and method configuration into an opaque **`PreparedRun`** (or **`PreparedParallelRun`**), making validate-A-run-B mismatches unrepresentable.
_Avoid_: Job config, sampler settings, run spec, unbound validated plan

**Execution Target**:
The hardware and concurrency environment chosen to execute an Inference Plan, such as caller-thread CPU, multi-core CPU, browser WebAssembly (`wasm32` with `std`), or a capability-probed GPU device.
_Avoid_: Backend, runtime, compute engine

**Execution Precision**:
The floating-point arithmetic policy governing numerical execution (`Fp64`, `MixedDraftFp64Verify`, or `Fp32Approx`). Execution precision governs rounding and numerical fidelity; it never by itself confers a mathematical certificate.
_Avoid_: Dtype, float mode, exact mode, accuracy setting

**Guarantee Level**:
The live epistemic status attached to an Inference Result (`Empirical`, `ExactReplay`, `Certified(Box<VerifiedCertificate>)`, or `Uncertified`), decoupled from `ExecutionPrecision`. `VerifiedCertificate` has private fields (including a module-private/`pub(crate)` `CertificateSeal`), exposes **zero** public constructor accepting a boolean/success flag, and does **not** implement `Deserialize`: deserialized bytes always yield an `UnverifiedProofArtifact` that can only promote to `Certified` via the co-located pure-Rust verifiers in `numenomics-core::cert` (`CrownOsVerifier`, `SteinSosVerifier`, `verify_proof_artifact(...)`) after checking the actual target and claimed endpoints.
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
The canonical, private-field, self-describing result returned by executing a `PreparedRun` (or `PreparedParallelRun`), constructed only via checked constructors with read-only getters. Carries immutable provenance, a `GuaranteeLevel`, and a strictly type-paired `ResultPayload` (`ChainDraws`, `WeightedParticles`, `SignedUnbiasedEstimate`, `CertifiedBound`, `ModelGraphEvidence`, or `AuditVerdict`) embedding its matched diagnostics directly inside each variant so impossible payload/diagnostic pairs are unrepresentable.
_Avoid_: Fit object, trace, output blob, generic sample buffer

**Paired Diagnostics**:
The structured mathematical summary embedded directly inside each `ResultPayload` variant (for example, `ChainDiagnostics` with split rank-$\hat{R}$ and uncapped ESS inside `ChainDraws`, `ImportanceDiagnostics` with Tail Concentration Index inside `WeightedParticles`, `CoupledSignedDiagnostics` inside `SignedUnbiasedEstimate`), preventing mismatched payload/diagnostic pairings at the type level.
_Avoid_: Summary stats, health check, untyped metrics report

**Tail Concentration Index**:
The estimated Pareto tail shape parameter—distinguishing exact Pareto-oracle concentration bounds from fitted finite-sample diagnostics (`k_2nd`, heuristic `k_safe`, and Fisher buffer) and preserving distinct tied-weight outcomes across consumers.
_Avoid_: k-hat score, PSIS score, weight metric

**Certificate & Proof Artifact**:
A mathematically verifiable proof split strictly into two types co-located inside `numenomics-core::cert` alongside module-private/`pub(crate)` `CertificateSeal` and the pure-Rust, BLAS-free proof verifiers (`CrownOsVerifier`, `SteinSosVerifier`, `verify_proof_artifact(...)`; optionally re-exported by `numenomics-diag` for ergonomics): **`UnverifiedProofArtifact`** (serializable/deserializable wire representation carrying replayable proof inputs, target digest, and claimed endpoints) and sealed **`VerifiedCertificate`** (non-deserializable proof witness with zero public constructor accepting a boolean/success flag, emitted exclusively by `numenomics-core::cert` verifiers—outward-rounded interval coverage for CROWN-OS\* or exact-dyadic PSD Gram verification for Stein-SOS—after validating against the actual target and claimed endpoints).
_Avoid_: Confidence interval, error bar, credible interval, diagnostic pass

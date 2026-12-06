# Numenomics

The probabilistic inference domain of `numenomics`: turning statistical models authored in external ecosystems into certified posterior draws, marginal likelihoods, and mathematical diagnostics without introducing a new modeling language.

## Language

### Model Representation & Capabilities

**Oracle**:
A mathematical evaluation target defined over an unconstrained Euclidean space that supplies log-density values and, optionally, higher-order, pointwise, structural, or generative queries.
_Avoid_: Model, target function, likelihood, posterior object

**Capability Tier**:
A formally declared class of mathematical queries an Oracle can answer, such as first-order gradients, Hessian-vector products, directional Taylor jets, pointwise observation scores, or certified bound enclosures.
_Avoid_: Feature flag, trait level, backend capability

**Density Semantics**:
The mathematical convention declaring whether an Oracle's log-density retains normalizing constants and the unconstrained change-of-variables Jacobian determinant.
_Avoid_: Propto flag, target mode, density option

**Parameter Space**:
The paired unconstrained Euclidean space in which inference operates and constrained scientific domain in which results are reported, linked by an invertible diffeomorphism.
_Avoid_: Domain, support, transform space

**Bridge**:
An ecosystem adapter that exposes a statistical model authored in an external language or framework as an Oracle without rewriting the model.
_Avoid_: Plugin, connector, frontend, PPL wrapper

**Model Graph**:
A finite graph whose vertices are distinct Oracles and whose edges represent pairwise density-ratio perturbation bridges used to reconcile relative marginal likelihoods across models.
_Avoid_: Model suite, comparison DAG, model registry

### Execution, Precision & Randomness

**Inference Plan**:
An immutable specification pairing an inference algorithm, its required Capability Tiers, a Precision Policy, an Execution Target, and a deterministic root seed.
_Avoid_: Job config, sampler settings, run spec

**Execution Target**:
The hardware and concurrency environment chosen to execute an Inference Plan, such as single-core CPU, multi-core CPU, browser WebAssembly, or a GPU device.
_Avoid_: Backend, runtime, compute engine

**Precision Policy**:
A binding numerical contract governing the minimum floating-point accuracy required for state accumulation, acceptance verification, force evaluation, and bound enclosures.
_Avoid_: Dtype, float mode, accuracy setting

**Substream**:
A counter-addressable, cryptographically isolated random number sequence deterministically derived from a root seed for a specific chain, particle, replicate, or coupled pair.
_Avoid_: RNG instance, thread seed, random state

**Draft Oracle**:
A cheaper or lower-precision surrogate Oracle used strictly to propose candidate moves or trajectories that are verified against an exact Oracle to preserve target invariance.
_Avoid_: Proxy model, approximate target, fast model

**Coalescence**:
The exact meeting of two coupled Markov chains at identical states in finite random time, yielding unbiased finite-time expectation estimates without asymptotic burn-in.
_Avoid_: Coupling convergence, chain merge, mixing

### Outputs, Diagnostics & Certification

**Inference Archive**:
The canonical, self-describing result bundle produced by executing an Inference Plan, containing unconstrained and constrained draws, log-weights or marginal likelihoods, a Diagnostic Certificate, and provenance metadata.
_Avoid_: Fit object, trace, output blob, sample buffer

**Diagnostic Certificate**:
A structured mathematical verdict attached to an Inference Archive summarizing convergence, tail concentration, exactness enclosures, or calibration outcomes alongside explicit failure indicators.
_Avoid_: Summary stats, health check, metrics report

**Tail Concentration Index**:
The estimated Pareto tail shape parameter—including finite-sample debiased and conservative upper-bound forms—indicating whether importance-weighted estimators admit finite variance or cross a finite-sample phase transition.
_Avoid_: k-hat score, PSIS score, weight metric

**Certification Envelope**:
A mathematically sound interval enclosure bounding a posterior expectation or normalizing constant under IEEE-754 arithmetic or convex duality.
_Avoid_: Confidence interval, error bar, credible interval

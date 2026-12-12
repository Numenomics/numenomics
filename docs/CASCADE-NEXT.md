# Cascade vNext experiments

[Production v0.3](CASCADE.md) remains available unchanged. The experimental [cascade-next crate](../crates/cascade-next/src/lib.rs) shares random number generation and linear algebra with the rest of the workspace. It has its own sampler and no dependency on the v0.3 dispatcher. The experiment below tests a choice of coordinates. It leaves the architecture of the eventual sampler open.

## 001 · Does a local quadratic fit pay for itself?

The hypothesis is that a cheap estimate of posterior curvature improves accuracy on elongated targets enough to offset the cost of fitting it. A poor local approximation could hurt on funnels and separated modes. Compare both outcomes on the six public APIN Frontier geometries. Use the same random streams, starting point in transformed coordinates and transition count. Include the fit in wall time and evaluation counts.

**Control.** Start at zero and use the original coordinates.

**Treatment.** At zero estimate the negative derivative of the log density gradient by forward differences with step 0.001 along each axis. Symmetrize it to get H. If H admits a Cholesky factorization H = LLᵀ, use the affine map

    m = H⁻¹ ∇log p(0)
    x = m + L⁻ᵀ z

Fall back to the control if factorization fails or the fitted center has invalid density. This moves the starting point as well as rescaling the proposals. On a Gaussian with positive definite precision this map gives standard normal coordinates in exact arithmetic. For other densities we still evaluate the original target at every proposal. Quadratic fitting costs up to d + 1 additional calls and a dense factorization. It can miss distant modes entirely.

**Common transition.** With probability 1/4 propose an independent standard normal y. Otherwise propose y = z + (2.38/√d) ξ for standard normal ξ. For a fixed affine map T the target in these coordinates is proportional to p(Tz), since the Jacobian is constant. The random walk is symmetric. For the independent move, add (‖y‖² − ‖z‖²)/2 to the log target ratio. In both cases the forward accepted probability flow is

    min(p(Tz) q(y | z), p(Ty) q(z | y)).

This expression is symmetric. The fixed mixture therefore preserves the target under the stated assumptions. The argument says nothing about mixing within a budget. A single chain discards 256 transitions and retains every fourth subsequent state. These choices are experimental defaults.

## Evidence required

Run `cargo test --locked -p cascade-next` for the correlated Gaussian, cost accounting and double-well fallback checks. The [APIN trial](https://github.com/Numenomics/apin/blob/main/docs/cascade-trials.md) runs both arms and v0.3. Only the two experimental arms isolate the coordinate change. v0.3 requires additional internal claims to finish.

Keep per-seed errors, timeouts and Standard passes by budget. Record losses even when the average improves. Before adopting a method, rerun on independent targets with fixed budgets, compare against external implementations and measure time to the same accuracy. For implementation work, compare identical inputs and random streams against a reference before timing. A publication needs a distinct contribution, its assumptions, counterexamples and reproducible comparisons. This first experiment uses established techniques.

## 002 · Can a nearly constant residual save transitions?

With the fitted chart frozen, define r(z) = log p(Tz) + ‖z‖²/2. When r is constant, independent standard normal proposals in z have log acceptance ratio zero. The [Lean argument](https://github.com/Numenomics/pudding/blob/main/lean/CascadeVNext/Refresh.lean) checks the cancellation and a counterexample to inferring a global bound from a finite pilot. The argument concerns the acceptance calculation only.

[`sample_refresh`](../crates/cascade-next/src/lib.rs) probes eight points from a distinct pilot stream. It stops probing on the first failure. If every residual differs from r(0) by less than 10⁻⁵, it starts at the fitted center and uses one independent Metropolis transition per output. Every proposal still faces the density-ratio test. Otherwise it runs experiment 001 unchanged. Budget checks reserve enough work for fallback. The implementation reuses two scratch vectors in both arms. No runtime gain is attributed to that shared change.

**Hypothesis.** Reduce evaluation counts on the Gaussian cases, including fixed-scale Eight Schools. Require no lost accuracy passes relative to the quadratic control at any deadline before advancing. Count the extra probes on difficult cases. Inspect changes against v0.3 separately. Even a perfect pilot fit can miss a remote mode. Acceptance preserves a stationary law under the stated assumptions, while finite output can depend strongly on initialization.

The independent test solves a shifted correlated Gaussian by hand and compares every draw under a common random stream. The quartic test forces fallback and requires the same states as experiment 001.

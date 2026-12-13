# Cascade vNext experiments (archived rounds 001–018)

[Cascade v0.3](CASCADE.md) and [`SotaPlan` v0.5.1](../crates/numenomics-vnext/src/sota/plan.rs) remain separate from these experiments. The experimental [`cascade-next` crate](../crates/cascade-next/src/lib.rs) shares random number generation and linear algebra with the workspace, has no dependency on the `numenomics-vnext` dispatcher, and is retained so archived runs (`001`–`018`) remain replayable.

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

## 003 · Can a fitted map recover curved, heavy-tailed and separated targets?

[`sample_transport`](../crates/cascade-next/src/transport.rs) freezes a proposal before production. It receives a dimension and an oracle for log density and gradients. All fits consume the evaluation budget. It reserves enough calls to run the quadratic control if fitting fails. The pilot checks log weights at 16 proposal draws and another 16 dispersed locations. Only a nearly constant residual qualifies. Several mechanisms can match the pilot. They are tried in this order.

1. Fit experiment 001's affine map and test at one and four times the fitted scale.
2. Fit [a conditional Gaussian](../crates/cascade-next/src/transport/conditional.rs) along an estimated direction. In an orthonormal frame write x = u t + B y. At t equal to −1, 0 and 1, use projected gradient differences to estimate a conditional precision and mean. Fit a quadratic mean m(t), and a precision exp(βt) LLᵀ with a common shape. Fit the marginal log density of t by a quadratic through the three conditional peak heights minus the corresponding log Cholesky determinants. A positive fitted marginal precision gives a mean μ and scale σ.
3. Fit [local modes](../crates/cascade-next/src/transport/radial.rs) by backtracking gradient ascent from zero and 16 diffuse starts. Distinct maxima with positive definite estimated precision contribute Gaussian components with mass proportional to peak density divided by the Cholesky determinant. Use the full mixture in the acceptance calculation. For one mode, estimate a radial exponent from the median projected gradient at nine directions. In mode-whitened coordinates, if log q = −p log(1 + r²/p)/2, the normalized inward slope is b = p/(p + r²). Thus p = r²b/(1−b). A valid p > d gives a Student proposal via a standard normal vector multiplied by √(p/χ²[p−d]). Near Gaussian slopes or invalid exponents leave the component Gaussian.

### Identifying the direction

The gradient of the Laplacian is estimated by summing central second differences of the gradient. For a log density with a quartic term proportional to (uᵀx)⁴ and lower degree terms, the difference of this vector at two locations is parallel to u, unless it vanishes. The vector itself can also reveal a symmetry axis.

For a quadratic plus the product of a quadratic and an exponential of a linear form, the gradient on a line at integer offsets k has the form

    gₖ = a + k b + rᵏ (c + k e + k² f).

Here f is parallel to the exponential's axis. Form Dₖ = gₖ₊₂ − 2gₖ₊₁ + gₖ. Then D₃ − 3rD₂ + 3r²D₁ − r³D₀ = 0. Project D₂ off the span of D₀ and D₁. If the residual h is well resolved, r = ⟨D₃,h⟩ / (3⟨D₂,h⟩). The vector D₂ − 2rD₁ + r²D₀ is proportional to f. A line orthogonal to the axis or linearly dependent differences can defeat this estimate. Each recovered direction must still pass the density checks.

### Correction and limits

For independent normal z, set t = μ + σz₀ and y = m(t) + exp(−βt/2)L⁻ᵀ z₁₋. The block triangular derivative gives

    log q(x) = constant − ‖z‖²/2 + (d−1)βt/2.

The [Lean check](https://github.com/Numenomics/pudding/blob/e35d409/lean/CascadeVNext/RankOne.lean) assumes the diagonal log factors and the change of variables, and verifies their sum and acceptance algebra. The shifted hierarchy test checks that forward and inverse scoring agree and log weights are constant. The Rust implementation uses floating point. The proof covers neither the fitting algorithm nor its numerical accuracy.

Start from a fresh proposal and accept each subsequent proposal with log ratio (log p − log q)(new) − (log p − log q)(current). Generating 128 proposals ahead only groups oracle calls. Acceptance still updates the incumbent in order. With fixed full-support q the resulting Metropolis kernel preserves the target. A finite chain can remain biased. For example, a distant second peak may be absent from every pilot point and effectively unreachable from q. The dispersed checks reduce that risk without bounding it. The fallback can also mix slowly. This is a trajectory experiment with no production convergence or marginal likelihood guarantee.

## 004 · A numerical marginal for conditional Gaussian structure

[`sample_grid`](../crates/cascade-next/src/transport/conditional/grid.rs) tries a numerical marginal between the analytic maps and the radial search. The extra pilot has its own random stream. It screens coordinate directions in dimensions 2 through 32 by testing conditional log weights at two driver values. Oblique drivers, multiple scales and remote modes can defeat this search.

At each grid node t, complete the square on the remaining coordinates to get a conditional mean m(t), precision L(t)L(t)ᵀ and log marginal up to a constant

    h(t) = log p(t, m(t)) − log det L(t).

Locate a peak and bracket both tails at roughly 12 log units below it. On 128 intervals interpolate h linearly. For an interval of width w with endpoint log heights a and b, write δ = |a−b|. Its mass is w exp(max(a,b)) (1−exp(−δ))/δ with the continuous limit at zero. Sample within the interval by inverting the truncated exponential CDF. Continue the edge slopes outwards on both infinite tails. Reject nondecaying endpoints or intervals lost to rounding.

Linearly interpolate m and L, using the boundary values in the tails. A convex combination of lower triangular factors with positive diagonals still has positive diagonals. Sample y = m + L⁻ᵀz. The normalized joint proposal log density is the normalized log marginal plus log det L − ‖z‖²/2 − (d−1)log(2π)/2. This formula applies to the interpolated proposal even when the true conditional law is different. Check the fit on four groups of 16 pilot points before using the same ordered Metropolis correction as experiment 003. A missed peak or a nearly singular precision can still produce misleading finite output.

## 005 · A shared tail exponent across modes

[`sample_mixture`](../crates/cascade-next/src/transport/radial.rs) branches directly from 003. Before forming the local components it starts 16 additional optimizations at pairs of equal and opposite Gaussian offsets about the highest peak found so far. The scalar tail exponent is the upper median of component fits. A failed tail fit counts as infinite power. Very large fitted powers revert to the Gaussian limit.

With common p, each radial kernel in its own whitened coordinates has the same integral. If ℓⱼ is the estimated log peak, mⱼ its location and Lⱼ the Cholesky factor of local precision, choose component j with probability proportional to exp(ℓⱼ)/det Lⱼ. Then

    q(x) ∝ Σⱼ exp(ℓⱼ) (1 + ‖Lⱼᵀ(x−mⱼ)‖² / p)^(−p/2).

Each determinant cancels, including where two components overlap. A unit test checks the overlap with unequal peak heights and curvatures. For component-specific powers the cancellation would need different normalizers. The pilot allows log weight deviations below 2 on diffuse probes and 0.8 in each of three blocks of 16 proposal draws. The kernel still uses the full log sum in every ratio. A common exponent can poorly approximate modes with different tails. The comparison combines discovery, tail fitting and screening. It cannot attribute a gain to a single step.

## 006 · Dispersed probes around the fitted center

[`sample_guarded`](../crates/cascade-next/src/transport.rs) combines the numerical conditional fit with the shared-tail search. It adds 16 pairs of opposite displacements at five times unit scale around the decoded center of a proposed analytical conditional map. It also checks the numerical conditionals at the grid peak and halfway to each edge using 12 opposite pairs at five times conditional scale. Reject a map when the transverse density disagrees with its proposed Gaussian beyond the specified tolerance. The pilot uses original coordinates for the first check and whitened residual coordinates for the second. Both add oracle calls. A sufficiently distant peak can still evade both tests.

## 007 · One coupled final move per incumbent

[`sample_ensemble`](../crates/cascade-next/src/transport/ensemble.rs) runs 006 and retains each incumbent's current log weight. For fitted proposals it then spends one more oracle call per row. Each incumbent gets a separate Metropolis move with its own acceptance uniform. These final moves share randomness with one another. The block is independent of the incumbent trajectory and uses the frozen proposal.

To generate n standard normal vectors in d dimensions, center d independent Gaussian columns of length n and orthonormalize them. For d < n the resulting random frame in the subspace orthogonal to the constant vector has a rotation-invariant distribution in exact arithmetic. Right invariance under orthogonal transformations in d dimensions makes each row direction uniform on the sphere. Normalize each row and give it an independent χ(d) radius. The code uses two Gram–Schmidt passes and falls back to ordinary Gaussian noise on infeasible dimensions, excessive work or numerical degeneracy. A separate random permutation assigns uniform strata to mixture choices and grid intervals.

Each row has the proposal marginal required by its own Metropolis kernel. If its incumbent already has the target law, the updated row also has that law under the stated assumptions. Dependence remains both from the original chain and from the coupled innovations. The rows do not form a sequential Markov trajectory. Interpreting them as independent observations or feeding these innovations to successive moves of a single chain would invalidate the argument. Finite-run bias and the effect on any particular estimand require separate checks. In this variant the accepted count includes the original and final moves.

## 008 · Ranked scalar draws

The ranked variant keeps the final moves from 007 and stratifies a conditional driver or a common radial scale. It samples 32n independent scalars from the required law, sorts them, keeps one uniformly chosen value in each consecutive group of 32 and permutes the n representatives uniformly. The rank at any given row is uniform among the 32n inputs. This preserves the scalar marginal in exact arithmetic. It can still increase the joint discrepancy, as in the [funnel comparison](https://github.com/Numenomics/planning/tree/main/research/cascade-next/008).

## 009 · Separate tail profiles at local maxima

The [local variant](../crates/cascade-next/src/transport/radial.rs) branches from 007. At each detected maximum m use the factorization LLᵀ of its negative log Hessian and write r² = ‖Lᵀ(x−m)‖². For finite p > d the radial kernel and its unit-height integral are

    K(x) = (1 + r²/p)^(−p/2)
    V = (πp)^(d/2) Γ((p−d)/2) / (Γ(p/2) det L).

Changing variables to Lᵀ(x−m) contributes the reciprocal determinant. In polar coordinates, substitute t = r²/p. The radial integral becomes p^(d/2) B(d/2,(p−d)/2)/2. Multiplying by the unit sphere area gives V. As p tends to infinity the kernel is Gaussian and V tends to (2π)^(d/2)/det L.

At each peak the fitter measures the directional gradient attenuation on nine probes as in 005. The implied degrees of freedom are p−d. Use the shared median if the largest estimate is within 20% of the smallest. For a heterogeneous mixture, associate the estimated power with its peak. Unsupported fits and multipeak estimates of p at least 100,000 use the Gaussian limit. The spread test is a heuristic. Overlap between modes can distort the local slopes and the Hessian.

For log peak coefficients hᵢ, select component i with probability proportional to exp(hᵢ) Vᵢ. Use a standard Gaussian direction vector multiplied by √(pᵢ/χ²(pᵢ−d)), then apply the inverse transpose factor and add the center. For Gaussian components omit the scalar. Summing over choices leaves a density proportional to Σ exp(hᵢ) Kᵢ(x). Score every component in the Metropolis ratio even when another component generated the proposal. Dropping the volume from selection would change the relative coefficients if volumes differed. The [Lean check](https://github.com/Numenomics/pudding/blob/75777d3/lean/CascadeVNext/LocalTails.lean) covers this cancellation and a counterexample. A two-dimensional Rust test checks the integral ratio against p/(p−2).

Pilot rejection still falls back to the quadratic chain. A missed peak can pass the checks. The optional `proposal-audit` feature supports replay of the pilot against an external oracle. Its separate diagnostic scores held-out locations even for rejected radial proposals. No diagnostic is consulted by the sampling workers.

## 010 · Looking for a missing peak

[The search pilot](../crates/cascade-next/src/transport/radial/search.rs) runs when the radial fit has one peak in 2 to 128 dimensions. It tries to improve even a fit that passed the parent checks. Both the guided and random variants keep the original fit or fallback if the expansion fails.

Use x = m + L⁻ᵀz around the fitted maximum. The score in z is L⁻¹ times the original gradient. Suppose the transformed density is f(‖z‖²) + h(‖z−δ‖²), with weights absorbed into the profiles. At z = r u, with u a unit vector, differentiation gives

    g = [2 r (f′ + h′) u − 2 h′ δ] / (f + h) = a u + b δ
    t = g − ⟨g,u⟩ u = b (δ − ⟨δ,u⟩ u).

Where t is nonzero, the plane spanned by u and v = t/‖t‖ contains δ. Its orthogonal projector fixes δ. A positive weighted average of these projectors has largest eigenvalue one. Equality in the squared projection norm requires the vector to lie in every plane, so the top direction is unique up to sign only if the intersection is a line. In two dimensions the projector is always the identity. [Lean](https://github.com/Numenomics/pudding/blob/baa81b0/lean/CascadeVNext/PeakDirection.lean) checks the coordinate identity and the weighted sum under the assumed score model. The Rust test uses a known displacement and arbitrary radial contamination.

At each of six radii from √d through 32√d, the pilot draws 16 random directions. It ignores r‖t‖ below 10⁻⁷ and caps the weight at 0.01. Starting with the weighted sum of unit tangents, it applies the projector sum twelve times with normalization. The control computes the same trigger but substitutes a random axis. Both workers scan 29 points from 0.5√d to 64√d on each half-line. Each starts ascent from the largest log target minus log proposal on that half-line. A new peak must be at least one fitted precision unit from the original center. The enlarged proposal uses the local mass calculation from 009 and must pass fresh checks.

Search uses pilot stream 6. It costs at most 390 + 6d additional oracle calls within the shared cap. This counts 96 probes, 59 density values, 144 ascent evaluations, three Hessians, 27 tail probes and 64 checks. Returning to the parent preserves its random stream, though extra calls can reduce the remaining fallback budget. A fitted mixture mode and Hessian need not coincide with a component center and precision. Inaccurate whitening, multiple missing modes, small transverse scores and near-parallel planes can all defeat this search. The pilot cannot rule out a missing peak.

## 011 · Balancing scatter within fitted components

[Scatter](../crates/cascade-next/src/transport/ensemble/scatter.rs) changes the last separate Metropolis proposals after a guided radial fit. The parent still supplies the starting states, the component-choice strata and the pilot. Gaussian chart, conditional, grid and fallback paths keep the parent behavior.

Group the rows by the chosen mixture component. For a group of n rows in dimension d, generate 32n independent radii. Each uses the length of a standard d-dimensional Gaussian times the component's usual scale, including the chi-square draw for a Student profile. Sort the radii, take a uniformly chosen member of each consecutive group of 32 and shuffle the representatives. A fixed row has probability 1/n of each stratum and 1/32 within it. Thus its radius has the original mixture-component law conditional on the assignments.

Start with independent spherical directions at the selected radii. The control keeps those directions. For n > d the candidate applies eight rounds of centered modified Gram–Schmidt on the columns, followed each time by rescaling the rows to their assigned lengths. A degenerate basis during balancing restores the initial directions. Both variants then apply a fresh common orthogonal rotation within each component. The rotation comes from orthonormalizing independent Gaussian columns without centering.

Conditional on every radius and initial direction, Haar rotation sends each fixed direction to the uniform sphere. Thus each lane has the prescribed radial proposal in exact arithmetic. This remains true even if the balancing iteration achieves little. Using a fresh rotation matters because coordinate-ordered Gram–Schmidt can favor some directions. The original component weights, full mixture score and fresh acceptance uniforms give the same one-lane MH update. Dependence remains across lanes. No claim follows about finite-run bias, post-acceptance covariance or effective sample size.

For a centered n by d matrix X with equal scatter in every direction, XᵀX = λI. Write rᵢ for row lengths. Necessarily

    d rᵢ² / Σⱼ rⱼ² ≤ 1 − 1/n.

The left side is a diagonal entry of the projection onto the columns. Their orthogonality to the constant vector gives the bound. [Lean](https://github.com/Numenomics/pudding/blob/33d77c4/lean/CascadeVNext/Scatter.lean) checks the finite sum-of-squares argument. An extreme radius can violate the condition. The tests include an infeasible set of lengths that the sampler must preserve.

Stream 7 supplies the new random variables. The two arms use identical stream positions for each step. The parent is retained above 100,000 rows or when (row count + occupied components × d) × d² exceeds two million. Additional computation uses no target evaluations. Report its time separately from the oracle budget.

## 012 · Limit the influence of extreme lengths on direction fitting

The robust control uses the same component assignments, radii, starting directions and final rotation as 011. For the eight rounds of orthogonalization only, use the smaller of the drawn radius and twice the group's upper median. Restore each sampled radius before rotating. Conditional on the radii, the fitted directions can still depend on the entire block. A fresh common Haar rotation gives each nonzero direction the uniform marginal. This rule does not truncate output tails. It also cannot remove variability in the realized second moment caused by the radii themselves. The Rust test increases one already extreme radius by a factor of 256 and checks that the fitted directions and random stream position stay unchanged.

## 013 · Standalone Hamiltonian trajectories

[The worker](../crates/cascade-next/src/hmc.rs) uses only values and gradients. It starts near the origin without fitting a transport. It is an experiment separate from the router. For 600 requested rows the eight-chain variants spend 19,976 gradient evaluations and the four-chain variant spends 19,972. The budget counts the initial point in each chain and every drift, including padding for already rejected trajectories. The broker processes one batch per drift. The default trait implementation visits rows in order.

During warmup, update log step size using mean Metropolis acceptance probability within each tuning group. Estimate a dense position covariance twice from disjoint windows, shrink off-diagonal entries by n/(n+d) for n observed rows in d dimensions, add a diagonal ridge and factor as LLᵀ. A group is either one chain or all chains. Pooled histories include variation between chains. They may also inflate scales if chains settle in different modes. Step size, metric and grouping are fixed before collecting draws.

In coordinates q = L⁻¹x the log gradient is Lᵀg. With white momentum p and step ε the two half kicks add εLᵀg/2 to p. The intervening drift adds εLp to x. Each operation is a shear of unit volume. Negating momentum at the end gives an involution for fixed trajectory length, including the symmetric displacement guard in [the exact arithmetic proof](https://github.com/Numenomics/pudding/blob/24b3734/lean/CascadeVNext/Leapfrog.lean). The code discards momentum after the accept decision, so the final sign has no effect. Accept with log ratio

    log π(x′) − log π(x) + (‖p‖² − ‖p′‖²)/2.

Generate lengths in pairs (k, 16−k) with k between 4 and 12 and a final 8 for odd counts. This schedule is independent of positions and starts afresh after adaptation. For each fixed schedule the successive kernels preserve the target in exact arithmetic. Neither shared tuning nor a common length schedule gives independent draws from a finite run. A guard hit rejects a trajectory. An invalid broker reply aborts the worker. Scalar replay tests transport of gradient data, not convergence. The time-major output interleaves chains, so reconstruct chain order before using any within-chain diagnostic.

## 014 · Recover a scalar direction before fitting a conditional grid

[The pilot](../crates/cascade-next/src/transport/conditional/normal.rs) sees only the score g. At a fixed anchor x form

    S(v) = (g(x+v) − g(x)) + (g(x−v) − g(x)).

Suppose that, for t = aᵀx, the log density has the form A(t) + b(t)ᵀx − xᵀC(t)x/2 with symmetric C. Along any tangent v satisfying aᵀv = 0 the affine contributions cancel. The score difference is −(vᵀC′(t)v)a. When this signal is nonzero it supplies the normal up to sign. This cannot identify a changing conditional mean with constant precision.

Both variants first test coordinate normals. The extended search then tries at most twelve random planes, alternating the origin and random anchors. Bisect a half circle 52 times on the sign of vᵀS(v). After two normals agree up to sign, check four new random tangents at independent anchors. Require a signal norm of at least 10⁻⁸ and an orthogonal residual at most 10⁻⁸ times its norm. A [Lean counterexample](https://github.com/Numenomics/pudding/blob/abc8205/lean/CascadeVNext/FiberNormal.lean) explains why simply accepting the first root is unsafe. The two-anchor identity there covers one polynomial. Arbitrary smooth densities can pass all finite probes and still have unseen structure.

In dimensions 2 through 32 a confirmed normal goes through the guarded [conditional grid](../crates/cascade-next/src/transport/conditional/grid.rs) from 004 and the 007 coupled Metropolis moves. A declined fit goes to 013 pooled HMC. Both variants use pilot stream 9 with a cap of 12,000 calls after reserving the full HMC cost. Successful grid sampling costs an additional 2n+1 density calls for n rows. For n = 600 this is 1,201. HMC instead costs 19,976 gradients for the same row count. The sampler still reports an error on an invalid broker response. Tests check the polynomial example, a rotated normal, and exact replay and charging under tight pilot budgets. This is a standalone hierarchy experiment without the radial or Gaussian modules.

## 017 · Can a fitted Gaussian shell improve on its pilot?

[The experimental worker](../crates/cascade-next/src/shell.rs) spends the full 013 pooled HMC budget fitting an independent proposal. All three arms use a regularized covariance factor L and mean m from the same pilot. The affine arm draws from this Gaussian. The cloud arm shrinks the pilot positions toward m by a factor √(1 − 0.75²), adds Gaussian noise with factor 0.75 L and scores the **whole** equal-weight mixture. Its cost per draw grows linearly with pilot length.

The conditional arm estimates a driver from the sample mean of z(‖z‖² − d − 2) in whitened coordinates. A reflection H puts the driver first. For independent standard Gaussian a and ξ, a fitted perpendicular vector c and slope g, use

    u = c(a² − 1) + exp(ga − g²) ξ
    x = m + LH(a, u).

Undo the affine map and reflection to recover a. Subtract the shift and divide by the scale to recover ξ. The variable part of the log volume is (d − 1)(ga − g²). Since E[exp(2ga − 2g²)] = 1, the perpendicular covariance is I + 2ccᵀ. A centrally symmetric pilot can have a zero population driver despite strong changes in width. See the [conditional shell analysis](https://github.com/Numenomics/pudding/blob/7d02ebe/CONDITIONAL_SHELLS.md).

Once frozen, each arm scores one fresh initial state and 32 + n independent candidates. Acceptance compares the difference in log target minus log proposal to a fresh log uniform. This yields symmetric accepted flow conditional on the pilot. The initial state comes from the proposal and 32 transitions need not remove its bias. A poor proposal can repeat one state for much of the run. The API returns ordinary post-decision states including repeats. A separate [audit](https://github.com/Numenomics/apin/tree/main/research/shell) uses `shell_plan` to replay decisions and test moment corrections without changing any draws.

## 018 · Reuse the warmup window inside HMC

[The HMC worker](../crates/cascade-next/src/hmc.rs) has two additional
development settings, `Adaptation::Linear` and `Adaptation::Warp`.
Both follow pooled HMC through iteration 192. They fit a fixed
[coordinate map](../crates/cascade-next/src/shell/chart.rs) to the last 80
iterations across eight chains. The first uses the 017 affine factor and
reflection. The second adds the conditional shift and scale.

To enter the new frame, transform each current position by the inverse
and pull back its cached gradient and log density. For k transverse
coordinates, the variable log volume is k g(a − g). Its driver derivative
is k g. The last 45 warmup iterations tune only the step size, starting
from 0.2 with an identity metric. After warmup, integrate in the frozen
coordinates and map retained positions back to the oracle frame. Neither
worker takes additional gradient calls over the pooled run. Invalid
transformed proposals reject the trajectory. A nonfinite physical point
is replaced by a charged dummy evaluation and the result is discarded.

See the [force derivation and assumptions](https://github.com/Numenomics/pudding/blob/main/CASCADE.md)
and [development protocol and outcome](https://github.com/Numenomics/planning/tree/main/research/cascade-next/018).
Unit tests cover an oblique map with a non-diagonal factor, reversal,
fixed gradient use and a symmetric geometry where the driver vanishes.
On the paired Colab panels, `Adaptation::Warp` reduced marginal distance relative to pooled HMC on three of four groups but outperformed the simpler `Adaptation::Linear` control on only one and recovered no centered or two-scale hierarchy pass; the single-driver warp line was retired after round 018 in favor of multi-driver CGTT discovery in `numenomics_vnext::sota`.

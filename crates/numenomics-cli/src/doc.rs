//! Offline, agent-learnable language and toolchain reference (`numenomics doc [topic]`).
//!
//! Inspired by Kova's `kova doc`, this module embeds the complete `.num` syntax,
//! distributions, compiler passes, static diagnostics, CLI workflow, and importer
//! reference directly in the binary so humans and coding agents can learn the
//! language with zero network access.

use numenomics_model::DistFamily;
use serde_json::{Value, json};

/// A single built-in offline documentation topic.
struct DocTopic {
    name: &'static str,
    title: &'static str,
    content: &'static str,
}

const TOPICS: &[DocTopic] = &[
    DocTopic {
        name: "overview",
        title: "Numenomics PPL Overview",
        content: "\
Numenomics PPL compiles blockless `.num` models into certified, collapsed
posteriors using fixed-order rewrite passes (Passes 0-6) and Lean 4 soundness
theorems replayed on every compile.

Available topics:
  overview        This guide, quickstart model, and key CLI verbs
  syntax          Blockless `.num` declarations, modifiers, Tier 2 fns, ODEs
  distributions   All 62 built-in distributions, supports, GP kernels, linalg, ODEs
  passes          Passes 0-6 rewrite pipeline and Lean 4 soundness theorems
  diagnostics     Static error codes N00-N30, N30 proofs, and fix hints
  workflow        CLI commands: check, explain, plan, sample, optimize, laplace,
                  pathfinder, predict, loo, sbc, audit, bench
  importers       Stan / brms, PyMC, NumPyro, and Turing.jl importers

Every command has `--help`; `numenomics --version` prints the version.

Quickstart (`schools.num`):
  module demo.schools

  model schools[School, Obs](school: index[School][Obs], y: real[Obs]) {
      mu ~ normal(0, 5)
      tau: positive ~ half_normal(5)
      sigma: positive ~ exponential(1)
      plate g in School {
          alpha[g] ~ normal(mu, tau)
      }
      plate i in Obs {
          observe y[i] ~ normal(alpha[school[i]], sigma)
      }
      emit school_mean = alpha
  }

Key CLI verbs:
  numenomics doc [topic] [--json]
  numenomics check schools.num --json
  numenomics explain schools.num --data data.json --mermaid
  numenomics plan schools.num --data data.json --format plan|contract|rewrite-pair
  numenomics audit schools.num --data data.json --receipt --ledger num.ledger.json
  numenomics bench schools.num --data data.json --card --svg card.svg
  numenomics optimize schools.num --data data.json
  numenomics laplace schools.num --data data.json --draws 1000 --save-fit lap.numfit
  numenomics pathfinder schools.num --data data.json --draws 1000 --save-fit pf.numfit
  numenomics sample schools.num --data data.json --save-fit schools.numfit
  numenomics loo schools.numfit --data data.json
  numenomics loo-compare m1.numfit m2.numfit --data data.json --names m1,m2
  numenomics priorsense schools.numfit --data data.json --alpha 1.05
  numenomics predict schools.numfit --newdata new.json --kind predict
  numenomics sbc schools.num --data data.json --mode prior|posterior
  numenomics fmt schools.num --check|--write
  numenomics bisect schools.num --data data.json
  numenomics import-stan model.stan -o schools.num --model schools
  numenomics mcp

All `--data` and `--newdata` flags accept JSON, CSV, TSV, and Parquet files.",
    },
    DocTopic {
        name: "syntax",
        title: "Blockless `.num` Syntax",
        content: "\
A `.num` file declares models directly without Stan-style `data`/`parameters`/`model`
blocks. Evaluation stages (`Static < Data < Param < Draw`) are inferred automatically.

Top-level declarations:
  module path.to.mod                  Optional module header
  import path.to.other                Import definitions from another module
  model name[Dims...](data_args...)   Model declaration with dimension & data params

Dimension kinds inside `[Dims...]`:
  School                              Unordered `set` dim (default; index arithmetic forbidden)
  seq Time                            Ordered sequence dim (allows `t - 1` with N30 guards)
  Child: nested(Parent, map_var)      Hierarchical jagged nesting map

Statements inside `model { ... }`:
  mu ~ normal(0, 5)                   Latent parameter prior (default support: `real`)
  tau: positive ~ half_normal(5)      Latent parameter with explicit support constraint
  x = expr                            Whole-tensor deterministic binding (no `h[i] = expr`)
  plate g in School { ... }           Indexed plate block (body must consume `g`)
  observe y[i] ~ normal(mu, sigma)    Likelihood conditioning on Data/Static value
  emit summary = alpha                Generated quantity (`Draw` stage; excluded from density)
  emit y_rep = normal_rng(mu, sigma)  Random draw; `<dist>_rng` is legal only inside `emit`
  potential(v, w) += expr             Unnormalized log-density increment; lists the
                                      parameters that `expr` reads

Likelihood modifiers (`| ...`):
  observe y[i] ~ normal(mu, sigma) | trunc(lo, hi)
  observe y[i] ~ normal(mu, sigma) | cens(lo, hi)
                                      Only `lo < y[i] < hi` is known; `_` leaves a side
                                      open: `cens(y[i], _)` is right-censored at `y[i]`
  y: real[Obs] | mi(is_missing)       Missing-value imputation indicator mask
  observe y[i] ~ normal(mu, sigma) | weight(w[i])

Flow-sensitive sequence guards (`N30`):
  plate t in Time {
      z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
  }

Tier 2 user-defined extensions:
  // A `fn` or `dist` cannot have the name of a built-in one.
  fn soft_clip(x: real, lo: real, hi: real) -> real {
      return select(x < lo, lo, select(x > hi, hi, x))
  }
  dist custom_prior(mu, s) |y| {
      return -0.5 * ((y - mu) / s)^2 - log(s)
  }
  sol = ode_rk45(y0, t0, ts) with |t, y| { ... }   Explicit DOPRI5 solver
  sol = ode_bdf(y0, t0, ts) with |t, y| { ... }    Stiff implicit BDF1–BDF5 solver
  y   = algebra_solver(y_guess) with |y| { ... }   Nonlinear root-finder with exact IFT VJP",
    },
    DocTopic {
        name: "distributions",
        title: "Distributions, Supports, GP Kernels & ODE Solvers",
        content: "\
All 62 built-in `DistFamily` distributions (all 62/62 also provide `<dist>_rng`
random-variate generators usable inside `emit` blocks):

Continuous — unbounded (7):
  normal(mu, sigma)             student_t(nu, mu, sigma)      cauchy(loc, scale)
  laplace(mu, b)                asym_laplace(mu, sigma, p)    logistic(mu, s)
  gumbel(mu, beta)

Continuous — skewed / response-time / circular / extreme (6):
  skew_normal(xi, omega, alpha) exgaussian(mu, sigma, beta)   von_mises(mu, kappa)
  shifted_lognormal(mu, sigma, ndt)
  gen_extreme_value(mu, sigma, xi)
  wiener(alpha, tau, beta, delta)
  wiener_lccdf(y, alpha, tau, beta, delta)   (two-boundary right-censored log-survival; Numenomics extension, distinct from Stan's defective wiener_lccdf_unnorm)

Continuous — positive `(0, +inf)` (11):
  half_normal(sigma)            half_student_t(nu, sigma)     half_cauchy(scale)
  exponential(rate)             gamma(alpha, beta)            inv_gamma(alpha, beta)
  log_normal(mu, sigma)         weibull(alpha, sigma)         scaled_inv_chi_square(nu, s)
  beta_prime(alpha, beta)       frechet(alpha, sigma)

Continuous — positive / unit / bounded (7):
  gompertz(eta, b)              inv_gaussian(mu, lambda)      pareto(m, alpha)
  beta(alpha, beta)             beta_proportion(mu, kappa)    kumaraswamy(a, b)
  uniform(lo, hi)

Discrete — binary & binomial (6):
  bernoulli(p)                  bernoulli_logit(eta)
  binomial(n, p)                binomial_logit(n, eta)
  beta_binomial(n, alpha, beta) beta_binomial_logit(n, eta, phi)

Discrete — counts (8):
  poisson(lambda)               poisson_log(eta)
  neg_binomial_2(mu, phi)       neg_binomial_2_log(eta, phi)
  zero_inflated_poisson(theta, lambda)
  zero_inflated_neg_binomial(theta, mu, phi)
  hurdle_poisson(theta, lambda)
  hurdle_neg_binomial(theta, mu, phi)

Discrete — categorical & multinomial (5):
  categorical(probs)            categorical_logit(logits)
  multinomial(probs)            multinomial_logit(logits)
  dirichlet_multinomial(alpha)

Discrete — ordinal (5):
  ordered_logistic(eta, c)      ordered_probit(eta, c)
  ordered_sratio(eta, c)        ordered_cratio(eta, c)        ordered_acat(eta, c)

Multivariate & constrained (7):
  dirichlet(alpha)              mv_normal(mu, cov)            mv_normal_chol(mu, L)
  mv_normal_prec(mu, P)         mv_student_t(nu, mu, Sigma)   mv_student_t_chol(nu, mu, L)
  lkj_corr_chol(eta)

Support types & data index types:
  real              (-inf, +inf)         positive          sugar for lower(0)
  unit              sugar for interval(0, 1)
  lower(lo)         (lo, +inf)           upper(hi)         (-inf, hi)
  interval(lo, hi)  (lo, hi)             ordered[Dim]      strictly increasing
  positive_ordered[Dim]  0 < x_0 < ...   simplex[Dim]      positive, sum = 1
  zero_sum[Dim]     sum = 0              chol_corr[Dim]    LKJ Cholesky factor
  chol_cov[M, N]    lower-tri Cholesky   spd[Dim]          SPD matrix
  unit_vector[Dim]  ||x||_2 = 1          finite[Dim]       discrete 0..size(Dim)-1
  index[Dim]        data index dtype referencing a declared `Dim`

Structured GP kernel `LinOp` constructors:
  rbf, matern32, matern52, ou (ornstein_uhlenbeck), periodic, linear_kernel, diag, dense, kron

Built-in math, linalg & density (`*_lpdf`) kernels:
  log_add_exp(a, b)             cauchit_inv(x)                hypot(x, y)
  floor(x)                      ceil(x)
  cholesky(A)                   solve_lower(L, b)             lower_self_transpose(L)
  eigenvalues_sym(A)            eigenvectors_sym(A)           log_determinant(A)
  quad_form(A, B)               tcrossprod(A)                 crossprod(A)
  diag_pre_multiply(v, M)       diag_post_multiply(M, v)      trace(A)
  diagonal(A)                   cumulative_sum(v)             variance(x)
  sd(x)
  normal_lpdf(x, mu, sigma)     mv_normal_lpdf(x, mu, Sigma)
  mv_normal_chol_lpdf(x, mu, L) mv_student_t_lpdf(x, nu, mu, Sigma)
  mv_student_t_chol_lpdf(x, nu, mu, L)
  mv_normal_mix_lpdf(x, log_w, mu, Sigma)
  mv_student_t_mix_lpdf(x, log_w, nu, mu, Sigma)

ODE & algebraic solvers:
  Symbolic user RHS: ode_rk45(y0, t0, ts) with |t, y| { ... }           (DOPRI5)
                     ode_rk45_tol(y0, t0, ts, rt, at, ms) with |t, y| { ... }
                     ode_bdf(y0, t0, ts) with |t, y| { ... }            (stiff BDF1–BDF5)
                     ode_bdf_tol(y0, t0, ts, rt, at, ms) with |t, y| { ... }
                     algebra_solver(y_guess[, rt, ft, ms]) with |y| { ... }
                     algebra_solver_newton(y_guess[, rt, ft, ms]) with |y| { ... }
  Built-in kernels:  ode_rk45_lotka_volterra, ode_rk45_sir, ode_rk45_one_comp_mm
                       (y0, t0, ts, theta[, rtol, atol, max_steps]),
                     ode_bdf_two_pool(y0, t0, ts, theta)",
    },
    DocTopic {
        name: "passes",
        title: "Compiler Pass Stack (Passes 0-6) & Lean 4 Theorems",
        content: "\
Passes run in a fixed, deterministic order (`--optimize 0..=7`, default `6`).
Untrusted rewrite passes emit compact structural certificates replayed by
`numenomics-cert::verify_certificate` before any rewrite is marked `Proved`.
Individual passes can be selectively disabled with repeatable `--ablate-pass <name>`
on `explain`, `plan`, `bench`, and `sample`. Declarative `inference-plan/v3` and
`contract-program/v3` plans can be emitted without running MCMC via `numenomics plan`
or `--plan-json`.

  Pass 0  check
          Static DimId, stage, support-acyclicity, plate, and N30 guard checks.
  Pass 1  lower & fp_stabilize (`RULE_FP_STABILIZE`)
          Normalize `.num` AST into canonical immutable `ModelGraph` IR and
          apply certified floating-point stabilization rewrites.
          Theorem: NumenomicsPPL.soundRewrite_expr_congr
  Pass 2  sufficient_stats
          Collapse `Obs -> Group` observations into exact sufficient statistics
          at data-load time (scalar sums/SS and k x k cross-products).
  Pass 3  hmm.forward_marginal (`RULE_HMM_MARGINAL`)
          Exact HMM forward marginalization over discrete `finite[State]` chains
          with FFBS reconstruction kernel.
          Theorem: NumenomicsPPL.hmm_marginal_sound
  Pass 4  logquad.block_diag_eliminate (`RULE_LOGQUAD_BLOCK_DIAG`)
          Analytical 1D LogQuad Gaussian block-diagonal marginalization for
          hierarchical plate intercepts.
          Theorem: NumenomicsPPL.logQuad_blockDiag_sound
  Pass 4  logquad.block_diag_mv_eliminate (`RULE_LOGQUAD_BLOCK_DIAG_MV`)
          Multivariate LogQuad Gaussian marginalization for correlated varying
          slopes (`BlockDiag(k)`).
          Theorem: NumenomicsPPL.logQuad_blockDiag_mv_sound
  Pass 4  logquad.non_centered_block_diag_eliminate (`RULE_LOGQUAD_NC_BLOCK_DIAG`)
          1D non-centered LogQuad Gaussian block-diagonal marginalization.
          Theorem: NumenomicsPPL.logQuad_nonCentered_blockDiag_sound
  Pass 4  logquad.non_centered_block_diag_mv_eliminate (`RULE_LOGQUAD_NC_BLOCK_DIAG_MV`)
          Multivariate `BlockDiag(k)` non-centered LogQuad Gaussian marginalization.
          Theorem: NumenomicsPPL.logQuad_nonCentered_blockDiag_mv_sound
  Pass 4  logquad.multi_obs_block_diag_eliminate (`RULE_LOGQUAD_MULTI_OBS_BLOCK_DIAG`)
          1D multi-observation affine-Gaussian + `Stage::Data` `| mi(mask)`
          block-diagonal marginalization.
          Theorem: NumenomicsPPL.logQuad_multiObsMasked_blockDiag_sound
  Pass 4  pass4.dense_gp_marginal (`RULE_DENSE_GP_MARGINAL`)
          Dense RBF Gaussian Process marginalization (`K = α² R_ℓ(X) + j I`,
          strictly positive scalar `Stage::Data` jitter outside amplitude, 1:1
          scalar `σ`) with non-deduplicating Matheron reconstruction.
          Theorem: NumenomicsPPL.denseGp_sound
  Pass 4  pass4.dynamic_block_marginal (`RULE_DYNAMIC_BLOCK_MARGINAL`)
          Dynamic conditionally Gaussian sparse block marginalization with exact
          Takahashi selected-inverse VJP and conditional reconstruction.
          Component theorems: Cascade.Transforms.DynamicBlock.dynamicBlock_logMarginal_deriv
            (+ TakahashiSelectedInverse.trace_mul_eq_sum_support)
  Pass 4  pass4.kronecker_gp_marginal (`RULE_KRONECKER_GP_MARGINAL`)
          Separable 2D Kronecker GP spectral marginalization (`K_1 ⊗ K_2 + σ² I`)
          over Lean-proved PSD kernels (`Rbf`, `OU`, `Matern32`, `Matern52`,
          1D `Periodic`) with `O(n_1^3 + n_2^3)` spectral conditional redraw.
          Component theorems: NumenomicsPPL.kron_add_noise_quadForm
            (+ kron_add_noise_logDet, kron_add_noise_posDef)
  Pass 4  pass4.conjugate_beta_binomial (`RULE_CONJUGATE_BETA_BINOMIAL`)
          Exact Beta-Binomial conjugate marginalization + Beta conditional redraw.
          Theorem: NumenomicsPPL.betaBinom_plate_fiberwise_sound
            (multi-obs receipts append +trusted:binomial_product_aggregation)
  Pass 4  pass4.conjugate_gamma_poisson (`RULE_CONJUGATE_GAMMA_POISSON`)
          Exact Gamma-Poisson (`NegBin`) conjugate marginalization + Gamma redraw.
          Theorem: NumenomicsPPL.gammaPoisson_prod_fiberwise_sound
            (plated receipts append +trusted:plate_fiberwise_composition)
  Pass 4  pass4.conjugate_dirichlet_multinomial (`RULE_CONJUGATE_DIRICHLET_MULTINOMIAL`)
          Exact Dirichlet-Multinomial conjugate marginalization + Dirichlet redraw.
          Theorem: NumenomicsPPL.dirichletMultinom_logDensity_factorization
            (+trusted:simplex_fiberwise_composition)
  Pass 5  pass5.thin_qr (`RULE_THIN_QR`)
          Automatic Stan-scaled thin-QR design orthogonalization (`X = Q_ast R_ast`,
          `beta = R_ast^{-1} theta`) for ill-conditioned regression blocks.
          Theorem: NumenomicsPPL.thinQR_soundRewrite
  Pass 5  pass5.helmert_intercept_collapse (`RULE_HELMERT_COLLAPSE`)
          Helmert intercept-mean collapse (`mu + u = mu_eff + H v`, `n_groups >= 2`)
          eliminating redundant additive group mean with exact redraw `m | mu_eff`.
          Theorem: NumenomicsPPL.helmert_interceptMean_collapse_fiberwise
  Pass 5  pass5.partial_center (`RULE_PARTIAL_CENTER`)
          Data-informed per-group partial centering (`alpha_g in [0, 1]`,
          `theta[g] = mu + sigma^(alpha_g) z[g]`).
          Theorem: NumenomicsPPL.partialCenter_hierarchical_sound
  Pass 5  non_center_chart (`RULE_NON_CENTER`)
          Automatic Gaussian non-centering chart transform on surviving
          hierarchical funnels (skipped for blocks eliminated in Pass 4).
          Theorem: NumenomicsPPL.nonCenter_sound
  Pass 6  bijectors
          Constrained -> unconstrained support bijectors with exact log-Jacobians
          (verified differentially against the zero-shared-kernel RefInterpreter).

Runtime transport & kernel rules:
  transport.sparse_gaussian (`RULE_TRANSPORT_SPARSE_GAUSSIAN`)
          Cascade.Transforms.SparseGaussian.map_backSolve_joint
  transport.guarded_bym2 (`RULE_TRANSPORT_GUARDED_BYM2`)
          Cascade.Transforms.GuardedTransport.map_guardedSemi_joint
  ESS+ASIS (Elliptical Slice Sampling + Ancillarity-Sufficiency Interweaving)
          Automatically activated in Cascade for uncollapsed Gaussian Process
          posteriors when the sharpness gate admits, alternating centered and
          non-centered latent GP updates with exact elliptical slice transitions.

Inspect pass decisions, plans, and certificates with:
  numenomics explain model.num --data data.json --optimize 6 --mermaid
  numenomics explain model.num --data data.json --ablate-pass thin_qr
  numenomics plan    model.num --data data.json --format plan|contract|rewrite-pair
  numenomics audit   model.num --data data.json --receipt --ndjson",
    },
    DocTopic {
        name: "diagnostics",
        title: "Static Diagnostic Codes (N00-N30)",
        content: "\
Pass 0 and the frontend emit structured codes with 1-based `line:col` positions.
`numenomics check --json` (or MCP `num_check`) reports `code`, `kind`, `message`,
`line`, `col`, `end_line`, `end_col` and `span` for each diagnostic.

  Code  Kind                Cause & fix_hint
  ----  ------------------  ---------------------------------------------------------
  N00   LexError            Invalid token or character. Fix syntax near reported span.
  N01   SyntaxError         Malformed declaration/expression (e.g. `h[i] = expr`).
                            Bind whole-tensor expressions outside `plate` or inline.
  N02   LowerError          Unsupported construct or unresolved import/module path.
  N10   SetIndexRead        Numeric read on a `set` dim index (e.g. `g + 1`, `t == 0`).
                            Declare `seq Dim` if index ordering or arithmetic is used.
  N11   DimMismatch         Strict DimId broadcasting forbids `[A] + [B]` even when
                            equal-sized. Match dim names or use `expand(x, Dim)`.
  N12   ExpectedSeqDim      `scan`/lag operation used on a non-`seq` dimension.
                            Mark the dimension `seq <Name>`.
  N13   InvalidNestedDim    `nested Child in Parent` index map mismatch.
                            Verify child-to-parent mapping dimensions match data.
  N14   StageViolation      Stage order violated (`Static < Data < Param < Draw`).
                            Observe only `Static`/`Data`; keep `Draw` inside `emit`.
  N15   CyclicSupport       Support bound depends cyclically on itself.
                            Break the cycle so bounds depend only on earlier vars.
  N16   PlateMismatch       Factor inside `plate` does not consume enclosing dim index.
                            Index observations/latents (e.g. `observe y[i] ~ ...`).
  N17   TypeMismatch        Wrong dtype (e.g. non-boolean condition in `select`).
                            Use a boolean comparison expression for conditions.
  N18   InvalidDist         Wrong distribution name, arity, or argument support.
                            Run `numenomics doc distributions` to check signatures.
  N20   UnknownRef          Unresolved variable, dimension, or function name.
                            Check spelling and module imports.
  N21   DuplicateName       Duplicate dimension or variable declaration in scope.
                            Rename the conflicting binding.
  N22   InvalidContract     Conflicting axis labels in tensor contraction.
                            Verify contracted dimensions match cleanly.
  N23   InvalidGather       Invalid target dim or index dtype in `x[idx[i]]`.
                            Declare index arrays as `index[TargetDim][ObsDim]`.
  N24   InvalidReduce       Invalid reduction dimension list.
                            Reduce only over dimensions present in the operand.
  N25   InvalidLinOp        Malformed GP kernel or matrix `LinOp` shape.
                            Check covariance/precision dimensions and kernel args.
  N30   UnguardedIndex      Sequence lag (e.g. `z[t - 1]`) lacks a dominating guard.
                            Emits JSON counterexample:
                            {\"status\":\"refused\",\"code\":\"N30\",
                             \"counterexample\":{\"Time\":0},\"missing_fact\":\"1 <= Time\"}
                            Guard with `select(t == 0, init, trans[z[t - 1]])`.",
    },
    DocTopic {
        name: "workflow",
        title: "CLI & Agent Workflow Reference",
        content: "\
End-to-end Bayesian verification workflow (every command supports `--json`;
`--data` and `--newdata` accept JSON, CSV, TSV, and Parquet files):

  1. Validate & format:
       numenomics check model.num [--model M] [--json]
       numenomics fmt <file.num|dir|-> [--check|--write] [--stdin] [--json]

  2. Inspect rewrites, emit declarative plans & ablate passes:
       numenomics explain model.num [--data data.json|csv|tsv|parquet] [--optimize 0..7]
                          [--ablate-pass <name>] [--mermaid] [--plan-json] [--json]
       numenomics plan model.num [--data data.json|csv|tsv|parquet] [--optimize 0..7]
                       [--ablate-pass <name>] [--engine cascade|nuts] [--evidence]
                       [--format plan|contract|rewrite-pair] [--json]

  3. Audit proofs & differential parity:
       numenomics audit model.num --data data.json|csv|tsv|parquet [--receipt] [--ndjson]
                        [--ledger path.json]
       numenomics bisect model.num --data data.json|csv|tsv|parquet [--json]

  4. Benchmark certified speedup receipt:
       numenomics bench model.num --data data.json|csv|tsv|parquet [--ablate-pass <name>]
                        [--iters 200] [--card] [--svg card.svg] [--json]

  5. Fast approximation & full posterior sampling (persist `.numfit`):
       numenomics optimize model.num --data data.json|csv|tsv|parquet [--jacobian|--no-jacobian]
                           [--max-iters 500] [--grad-tol 1e-8] [--seed S] [--json]
       numenomics laplace model.num --data data.json|csv|tsv|parquet [--draws 1000]
                          [--seed S] [--save-fit fit.numfit] [--json]
       numenomics pathfinder model.num --data data.json|csv|tsv|parquet [--paths 4]
                             [--draws 1000] [--seed S] [--save-fit fit.numfit] [--json]
       numenomics sample model.num --data data.json|csv|tsv|parquet
                         [--engine|--mode cascade|nuts|pathfinder|laplace|optimize]
                         [--ablate-pass <name>] [--chains N] [--warmup N] [--draws N]
                         [--seed S] [--save-fit fit.numfit] [--plan-json] [--json]

  6. Posterior prediction (brms-style):
       numenomics predict fit.numfit --newdata new.json|csv|tsv|parquet
                          [--kind linpred|epred|predict]
                          [--allow-new-levels|--no-allow-new-levels] [--seed S] [--json]

  7. Calibration (Simulation-Based Calibration):
       numenomics sbc model.num --data data.json|csv|tsv|parquet [--mode prior|posterior]
                      [--sims N] [--primed bounds.json] [--chains N] [--warmup N]
                      [--draws N] [--seed S] [--cache-dir DIR] [--no-cache] [--json]
       An identical earlier run is answered from disk (`$XDG_CACHE_HOME/numenomics/sbc`, else
       `~/.cache/numenomics/sbc`) and marked `(cached)` / `\"cached\": true`; `--no-cache` recomputes.
       Primed-Prior SBC (2408.06504): `--primed` (MCP `primedBounds`) takes
       {\"tau\": [0.1, 5]} and truncates the prior of `tau` to these bounds, in the simulated
       parameters and in the fitted model alike.

  8. Model criticism & leave-one-out CV:
       numenomics loo fit.numfit --data data.json|csv|tsv|parquet [--json]
       numenomics loo-compare m1.numfit m2.numfit --data data.json|csv|tsv|parquet
                              [--names m1,m2] [--json]
       numenomics priorsense fit.numfit --data data.json|csv|tsv|parquet [--alpha 1.05] [--json]

  9. Serve MCP tools over stdio:
       numenomics mcp",
    },
    DocTopic {
        name: "importers",
        title: "Stan, brms, PyMC, NumPyro & Turing.jl Importers",
        content: "\
Numenomics translates existing Stan, `brms`, PyMC, NumPyro, and Turing.jl models
into canonical `.num` and `ModelGraph` IR with zero C++ or `stanc` dependency.
Imported models are tagged with `Evidence::Assumed` so downstream audits track
translation provenance.

Stan / brms:
  - Rust / native API:  `numenomics_stan_import::import_stan(src, model, module)`
  - CLI:                `numenomics import-stan model.stan [-o|--out out.num] [--model M] [--module P] [--json]`
  - MCP tool:           `num_import_stan` (deferred; discover via `num_tool_search`)
  - R helpers (`brms`): `brms_to_num(fit_or_stan_code, ...)` and `brm_cascade(formula, data, ...)`
  - WASM helper:        `import_stan_to_num(stan_source, ...)`
  - Translates Stan `generated quantities` blocks (including all 62/62 `<dist>_rng`
    calls) directly into `.num` `emit` statements.
  - Recognizes `half_normal`/`half_cauchy` from constrained `T[0, ]` priors,
    varying slopes (`multi_normal_cholesky` / `diag_pre_multiply`), GLMM funnels
    (auto-handled by Pass 4 BlockDiag / Pass 5 partial centering & non-centering),
    `| trunc(lo, hi)`, `| cens(lo, hi)`, `| mi(mask)`, `brms` weighted likelihoods
    (`target += w[n] * dist_lpdf(...)` -> `| weight(w[n])`), and `brms` smooth/AR/
    distributional formula patterns.

PyMC (Python):
  - Helper:             `numenomics.from_pymc(model, ...)`
  - Translates PyMC symbolic graphs into `.num` so models immediately benefit from
    Pass 0 static checks and Pass 3/4/5 structural optimizations.

NumPyro (Python / JAX):
  - Helper:             `numenomics.from_numpyro(model, *args, **kwargs)`
  - Two-pass exact SSA Jaxpr lowering (exact log-density parity or explicit
    `UnsupportedNumPyroModelError`) with extracted data ready for `sample()`.

Turing.jl (Julia):
  - Helper:             `Numenomics.from_turing(model)`
  - Sound-or-raise lowering of Turing.jl / DynamicPPL.jl models into `.num` with
    `MCMCChains.Chains(fit)` / `to_chains(fit)` conversion.

After importing:
  1. Run `numenomics check imported.num` (after `import-stan model.stan -o imported.num`) to verify Pass 0 invariants & N30 guards.
  2. Run `numenomics explain imported.num --data data.json` to inspect eliminations.
  3. Run `numenomics audit imported.num --data data.json --receipt --ledger ledger.json`
     to record `Evidence::Assumed` provenance and verify Bayes factorization.",
    },
];

/// Names of all built-in distributions, read from the `distributions` topic so that the
/// reference and `num_capabilities` cannot disagree.
#[must_use]
pub(crate) fn distribution_names() -> Vec<&'static str> {
    TOPICS
        .iter()
        .filter(|topic| topic.name == "distributions")
        .flat_map(|topic| topic.content.split(|c: char| c.is_whitespace()))
        .filter_map(|word| word.split_once('('))
        .map(|(name, _)| name)
        .filter(|name| DistFamily::from_name(name).is_some())
        .collect()
}

/// Returns the ordered list of valid documentation topic names.
#[must_use]
pub(crate) fn available_topics() -> Vec<&'static str> {
    TOPICS.iter().map(|entry| entry.name).collect()
}

fn lookup_topic(topic: Option<&str>) -> Result<&'static DocTopic, String> {
    let raw = topic.unwrap_or("overview").trim();
    let normalized = if raw.is_empty() {
        "overview".to_owned()
    } else {
        raw.to_ascii_lowercase()
    };
    TOPICS
        .iter()
        .find(|entry| entry.name == normalized)
        .ok_or_else(|| {
            format!(
                "unknown doc topic `{raw}`; available topics: {}",
                available_topics().join(", ")
            )
        })
}

/// Builds the structured JSON payload for `numenomics doc [topic]`.
///
/// # Errors
/// Returns an error listing valid topic names when `topic` is unknown.
pub(crate) fn doc_json(topic: Option<&str>) -> Result<Value, String> {
    let entry = lookup_topic(topic)?;
    Ok(json!({
        "topic": entry.name,
        "available_topics": available_topics(),
        "title": entry.title,
        "content": entry.content,
    }))
}

/// Renders an offline documentation topic as plain text or pretty JSON.
///
/// # Errors
/// Returns an error listing valid topic names when `topic` is unknown, or if
/// JSON serialization fails.
pub(crate) fn render_doc(topic: Option<&str>, as_json: bool) -> Result<String, String> {
    if as_json {
        let payload = doc_json(topic)?;
        return serde_json::to_string_pretty(&payload)
            .map_err(|err| format!("JSON serialization failed: {err}"));
    }
    let entry = lookup_topic(topic)?;
    Ok(format!("# {}\n\n{}\n", entry.title, entry.content))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn distribution_topic_lists_every_family_once() {
        let factor_rs = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../numenomics-model/src/factor.rs"
        );
        let source = std::fs::read_to_string(factor_rs).expect("factor.rs");
        let known: BTreeSet<&str> = source
            .lines()
            .filter_map(|line| {
                line.trim()
                    .strip_prefix('"')?
                    .split_once("\" => Some(Self::")
            })
            .map(|(name, _)| name)
            .filter(|name| DistFamily::from_name(name).is_some())
            .collect();
        let listed = distribution_names();
        assert_eq!(listed.len(), 62);
        assert_eq!(listed.iter().copied().collect::<BTreeSet<_>>(), known);
        let topic = doc_json(Some("distributions")).expect("topic")["content"].to_string();
        assert!(topic.contains(&format!("All {} built-in", listed.len())));
    }

    #[test]
    fn doc_num_snippets_parse_and_check_cleanly() {
        let overview = doc_json(Some("overview")).expect("overview")["content"]
            .as_str()
            .expect("overview str")
            .to_owned();
        let quickstart = overview
            .split("Quickstart (`schools.num`):\n")
            .nth(1)
            .expect("quickstart header")
            .split("\n\nKey CLI verbs:")
            .next()
            .expect("quickstart body");
        let quickstart_src: String = quickstart
            .lines()
            .map(|line| line.strip_prefix("  ").unwrap_or(line))
            .collect::<Vec<_>>()
            .join("\n");
        numenomics_syntax::compile_source(
            &quickstart_src,
            &numenomics_syntax::ModuleRegistry::new(),
            Some("schools"),
        )
        .unwrap_or_else(|e| panic!("overview quickstart failed to compile: {e}\n{quickstart_src}"));

        let syntax = doc_json(Some("syntax")).expect("syntax")["content"]
            .as_str()
            .expect("syntax str")
            .to_owned();
        // Verify old invalid `=` syntax for `fn` and `dist` is gone.
        assert!(
            !syntax.contains(") = select("),
            "stale fn `=` syntax:\n{syntax}"
        );
        assert!(
            !syntax.contains("|y| = "),
            "stale dist `=` syntax:\n{syntax}"
        );

        // Extract the documented `fn soft_clip` and `dist custom_prior` definitions verbatim
        // from `doc("syntax")` and verify they compile inside a `.num` module.
        let tier2 = syntax
            .split("Tier 2 user-defined extensions:\n")
            .nth(1)
            .expect("Tier 2 section");
        let mut fn_and_dist = String::new();
        for line in tier2.lines() {
            let trimmed = line.strip_prefix("  ").unwrap_or(line);
            if trimmed.starts_with("sol =") {
                break;
            }
            fn_and_dist.push_str(trimmed);
            fn_and_dist.push('\n');
        }
        assert!(fn_and_dist.contains("fn soft_clip"), "{fn_and_dist}");
        assert!(fn_and_dist.contains("dist custom_prior"), "{fn_and_dist}");

        let module_src = format!(
            "{fn_and_dist}\nmodel doc_check[Obs](y: real[Obs]) {{\n    mu ~ custom_prior(0, 5)\n    c = soft_clip(mu, -2, 2)\n    plate i in Obs {{\n        observe y[i] ~ normal(c, 1)\n    }}\n}}\n"
        );
        numenomics_syntax::compile_source(
            &module_src,
            &numenomics_syntax::ModuleRegistry::new(),
            Some("doc_check"),
        )
        .unwrap_or_else(|e| panic!("syntax fn/dist snippet failed to compile: {e}\n{module_src}"));

        // Verify the documented `nested` dim declaration syntax compiles cleanly too.
        assert!(syntax.contains("Child: nested(Parent, map_var)"));
        let nested_src = "model nested_doc[Parent, Child: nested(Parent, map_var)](map_var: index[Parent][Child], y: real[Child]) {\n    mu ~ normal(0, 5)\n    plate c in Child {\n        observe y[c] ~ normal(mu, 1)\n    }\n}\n";
        numenomics_syntax::compile_source(
            nested_src,
            &numenomics_syntax::ModuleRegistry::new(),
            Some("nested_doc"),
        )
        .unwrap_or_else(|e| panic!("nested syntax snippet failed to compile: {e}"));
    }
}

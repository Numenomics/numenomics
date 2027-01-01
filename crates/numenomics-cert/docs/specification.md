# `numenomics-cert` Formal Specification

`numenomics-cert` is the minimal Trusted Computing Base (TCB) replay verifier for Numenomics PPL v2 `ModelGraph` rewrites. It is intentionally smaller and simpler than the untrusted optimizer passes in `numenomics-passes`: pure safe Rust (zero `unsafe`), zero floating-point search heuristics, zero external crypto or JSON dependencies, and portable to `wasm32-unknown-unknown`.

## 1. Global Verification Contract & Non-Vacuity

Before dispatching to any rule-specific witness verifier, `verify_certificate(pre, post, cert)` in [`src/checker.rs`](../src/checker.rs) enforces:

1. **Digest Integrity (`CertError::DigestMismatch`)**: `cert.compute_digest() == cert.digest` using domain-separated canonical encoding (`"numenomics.cert.v2"`) and pure-Rust FIPS 180-4 SHA-256 (`numenomics_model::ContentHash::sha256`).
2. **Non-Empty Rule & Theorem (`CertError::VacuousRewrite`)**: Neither `cert.rule_id` nor `cert.theorem` may be empty or whitespace-only.
3. **Model Hash Binding (`CertError::ModelHashMismatch`)**: `pre.model_hash == cert.model_hash` and `post.model_hash == cert.model_hash`.
4. **Density Hash Binding (`CertError::PreDensityHashMismatch`, `CertError::PostDensityHashMismatch`)**: `pre.content_hash() == cert.pre_density_hash` and `post.content_hash() == cert.post_density_hash`.
5. **Non-Vacuous Rewrite (`CertError::VacuousRewrite`)**: `pre.content_hash() != post.content_hash()`. A certificate claiming a rewrite that leaves the constrained density unchanged is rejected.
6. **Constrained Frame Invariant (`CertError::UnexpectedJacobians`)**: `pre.jacobians.is_empty() && post.jacobians.is_empty()`. Support bijector Jacobians belong strictly to `Density<Unconstrained>` (Pass 6) and must never appear in constrained-frame rewrite proofs.
7. **Rule/Theorem Pairing (`CertError::UnknownTheorem`)**: `(cert.rule_id, cert.theorem)` must exactly match the registered pair for the `CertWitness` variant.

Across **all fifteen** witness kinds (covering seventeen certified rule IDs), the verifier also enforces:

- **Frame & Expression Preservation (`ensure_frame_preserved`)**: Every verifier enforces identical `dims`, `data_vars`, and `user_odes`, exact `deterministic_vars` preservation/pruning/binding semantics, and bit-identical pre-existing `post.exprs` nodes with acyclic topological suffix operands (`ensure_exprs_preserved`).
- **Marginal Potential Shell (`extract_raw_marginal_potential`)**: Every Pass 3/4 marginal factor must be an unmodified (`modifier.is_none()`), empty-plate `FactorKind::Potential` with `role == PotentialRole::Raw` and exact sorted, deduplicated `scope` matching the certified variables, calling its canonical kernel with exact witness arguments.
- **Fresh Replacement IDs (`CertError::InvalidPostFactors` / `CertError::InvalidFpStabilize`)**: Elimination and chart-transform witnesses introduce a fresh marginal or replacement factor ID (`marginal_factor_id`, `std_prior_factor_id`, or `marginal_factor`) not already present in `pre.factors`; `fp_stabilize` introduces fresh expression IDs strictly beyond `pre.exprs.len()`.
- **Surviving Structure Preservation**: Every factor in `pre.factors` outside the eliminated/replaced factor IDs appears unchanged in `post.factors`.

## 2. Certified Rule → Witness → Lean 4 Theorem Mapping

| Rule ID (`RULE_*`) | Witness Struct | Checker Preconditions & Non-Vacuity | Lean 4 Theorem (`pudding/lean/src/NumenomicsPPL/`) |
| --- | --- | --- | --- |
| `logquad.block_diag_eliminate` (`RULE_LOGQUAD_BLOCK_DIAG`) | `LogQuadBlockDiagWitness` | `eliminated_var: Real[plate_dim]` with `Support::Real`; `post.state_vars = pre.state_vars \ {eliminated_var}`; unmodified latent `Normal` prior on `alpha[g]` with args `[prior_mean, prior_sd]`; unmodified observed `Normal` likelihood on `y[...]` via `DirectPlate` or `IndexedMap` with `obs_sd`; exhaustiveness (no leak into `prior_mean`, `prior_sd`, `obs_sd`, surviving pre factors, or `marginal_factor_id`); algebraic strict positivity of `prior_sd` and `obs_sd`; Tono Farkas certificate replay of `1/tau^2 + n_g/sigma^2 > 0`; fresh `marginal_factor_id` replacing `{prior, obs}` in `post.factors`. | `NumenomicsPPL.logQuad_blockDiag_sound` in `LogQuad.lean` |
| `logquad.block_diag_mv_eliminate` (`RULE_LOGQUAD_BLOCK_DIAG_MV`) | `LogQuadBlockDiagMvWitness` | Distinct existing `group_dim` and `feature_dim`; `eliminated_var: Real[group_dim, feature_dim]` with `Support::Real`; `post.state_vars = pre.state_vars \ {eliminated_var}`; frame preserved; at least one of `prior_tau_var` or `prior_chol_corr_var` present; typed `prior_mu_var: Real[feature_dim]`, optional `prior_tau_var: Real[feature_dim]` (nonnegative lower support), optional `prior_chol_corr_var: CholCorr/Spd[feature_dim, feature_dim]`, scalar `obs_sigma_var` (nonnegative lower support), data `design_var: Real[obs_dim, feature_dim]`, data `group_map_var: Index(group_dim)[obs_dim]`, data `obs_y_var: Real[obs_dim]`; unmodified latent `MvNormalChol` prior over `[group_dim]`; unmodified observed `Normal` over `[obs_dim]` with `dot(X[i], beta[group[i]])` and algebraically positive `obs_sigma_var`; exhaustiveness (no leak into any other pre factor or any post factor); fresh unmodified empty-plate `Potential` `marginal_factor` calling `RULE_LOGQUAD_BLOCK_DIAG_MV` with certified `[prior_mu, obs_sigma, prior_tau?, prior_chol_corr?]` args replacing `{prior, obs}`; certified `reconstruct_precision` / `reconstruct_linear` calls. | `NumenomicsPPL.logQuad_blockDiag_mv_sound` in `LogQuadMv.lean` |
| `logquad.non_centered_block_diag_eliminate` (`RULE_LOGQUAD_NC_BLOCK_DIAG`) | `LogQuadNonCenteredBlockDiagWitness` | `eliminated_var: Real[plate_dim]` with `Support::Real`; `post.state_vars = pre.state_vars \ {eliminated_var}`; unmodified latent `Normal(0, 1)` prior on `z[g]`; unmodified observed `Normal` likelihood on `y[...]` via `DirectPlate` or `IndexedMap` with affine mean `mu + tau * z[...]` (direct or via deterministic `alpha = mu + tau * z`), plate-free scalar `prior_mean`/`prior_sd` (no positivity needed on `tau` since `1 + tau² W ≥ 1 > 0`), and algebraically positive `obs_sd` passing `classify_obs_scale`; dead deterministic vars cleanly pruned from `post.deterministic_vars` with exhaustiveness across all pre/post factors, deterministics, and support bounds; fresh `marginal_factor_id` replacing `{prior, obs}`; certified `reconstruct_precision` (`KERNEL_LOGQUAD_NC_COND_PREC`) and `reconstruct_linear` (`KERNEL_LOGQUAD_NC_COND_LINEAR`) expressions in `post.exprs` with exact witness args and no leaked refs. | `NumenomicsPPL.logQuad_nonCentered_blockDiag_sound` in `LogQuadNonCentered.lean` |
| `logquad.non_centered_block_diag_mv_eliminate` (`RULE_LOGQUAD_NC_BLOCK_DIAG_MV`) | `LogQuadNonCenteredBlockDiagMvWitness` | `K >= 2` distinct `Real[group_dim]` `Support::Real` latents with unmodified `Normal(0, 1)` priors; unmodified observed `Normal` likelihood on `y[...]` over shared `obs_index` whose additive mean matches `∑ cov_r * (mu_r + tau_r * z_r[...])` with optional `Real[obs_plate]` data covariates, plate-free scalar `mu_r`/`tau_r`, and algebraically positive `obs_sd` passing `classify_obs_scale`; dead deterministic vars cleanly pruned with exhaustiveness across all pre/post factors, deterministics, and support bounds; fresh `marginal_factor_id` replacing `{priors..., obs}`; certified `reconstruct_precision` (`KERNEL_LOGQUAD_NC_MV_COND_PREC`) and `reconstruct_linear` (`KERNEL_LOGQUAD_NC_MV_COND_LINEAR`) expressions in `post.exprs` with exact witness args and no leaked refs. | `NumenomicsPPL.logQuad_nonCentered_blockDiag_mv_sound` in `LogQuadNonCentered.lean` |
| `logquad.multi_obs_block_diag_eliminate` (`RULE_LOGQUAD_MULTI_OBS_BLOCK_DIAG`) | `LogQuadMultiObsBlockDiagWitness` | `eliminated_var: Real[plate_dim]` with `Support::Real`; `post.state_vars = pre.state_vars \ {eliminated_var}`; unchanged `dims`, `data_vars`, and `deterministic_vars`; unmodified latent `Normal(prior_mean, prior_sd)` prior on `alpha[g]` with algebraically positive `prior_sd` and no self-reference or foreign plate index; `M >= 1` distinct observed `Normal` factors on `data_vars` `y_m` via `DirectPlate` or `IndexedMap`, each with at most `DistModifier::Mi(mask)` (no `trunc`/`cens`/`weight`/`Chain`) where `mask` is strictly `Stage::Data` (`Bool`/`Int`, referencing no `state_vars`), verified affine mean `offset ± slope * alpha[idx]` with `offset`/`slope`/`obs_sd`/`mask` free of `eliminated_var` and foreign plate indices, and algebraically positive `obs_sd`; exhaustiveness across all surviving pre factors, deterministics, support bounds, and post marginal/reconstruct expressions; fresh `marginal_factor_id` replacing `{prior, obs_1, ..., obs_M}` with canonical `KERNEL_LOGQUAD_MULTI_OBS_MARGINAL`, `KERNEL_LOGQUAD_MULTI_OBS_COND_PREC`, and `KERNEL_LOGQUAD_MULTI_OBS_COND_LINEAR` calls. | `NumenomicsPPL.logQuad_multiObsMasked_blockDiag_sound` in `LogQuadMultiObsMasked.lean` |
| `non_center_chart` (`RULE_NON_CENTER`) | `NonCenterWitness` | `centered_var: Real[plate_dim]` with `Support::Real`; `non_centered_var` fresh across `pre.{state_vars, data_vars, deterministic_vars}`; unmodified latent `Normal(loc, scale)` prior on `centered_var`; acyclicity (`loc`, `scale` do not reference `centered_var`); algebraic strict positivity of `scale`; `post.state_vars` equals `pre.state_vars` with `centered_var` replaced in-place by `non_centered_var: Real[plate_dim]`; `post.deterministic_vars` preserves `pre.deterministic_vars` and appends `centered_var = loc + scale * non_centered_var`; fresh `std_prior_factor_id` replacing `prior_factor_id` with unmodified latent `Normal(0, 1)` on `non_centered_var`. | `NumenomicsPPL.nonCenter_sound` in `NonCenter.lean` |
| `hmm.forward_marginal` (`RULE_HMM_MARGINAL`) | `HmmMarginalWitness` | `time_dim` has `DimKind::Seq`; `state_dim` exists; `discrete_var: Int[time_dim]` with `Support::Finite(state_dim)`; `post.state_vars = pre.state_vars \ {discrete_var}`; frame preserved; `init_probs_var: Real[state_dim]` (`Simplex`), `trans_var: Real[state_dim, state_dim]` (`Simplex`), supported `emission_family` (`Normal`, `LogNormal`, `Exponential`, `Gamma`, `StudentT`, `Poisson`, `PoissonLog`, `Bernoulli`, `BernoulliLogit`, `Binomial`, `BinomialLogit`, `NegBinomial2`, `NegBinomial2Log`, `Categorical`, `CategoricalLogit`) with typed `emission_args` (at least one `PerState`/`PerStateVec` depending on `z[t]` and algebraic strict positivity on strictly-positive distribution parameters), `obs_var` in `Stage::Data`/`Stage::Static` `data_vars` over `[time_dim]` with family-compatible `dtype`; unmodified latent `Categorical` transition factor over `[time_dim]` with `select(t == 0, pi, trans[z[t - 1]])` (or equivalent `t > 0` / `t != 0` guard); observed emission factor over `[time_dim]` on `obs_var[t]` with at most a single scalar `Stage::Data` `| mi(missing_mask)` modifier; exhaustiveness (no leak into support bounds, deterministics, other pre factors, or any post factor); fresh unmodified empty-plate `Potential` `marginal_factor` (`PotentialRole::Raw`) calling `RULE_HMM_MARGINAL` with exact certified `[init_probs, trans, emission_args..., obs_var, missing_mask?]` args and scope replacing `{transition, emission}`. | `NumenomicsPPL.hmm_marginal_sound` (`HmmMarginal.lean`) & `NumenomicsPPL.hmm_timeVarying_marginal_sound` (`HmmTimeVarying.lean`) |
| `fp_stabilize` (`RULE_FP_STABILIZE`) | `FpStabilizeWitness` | Non-empty list of distinct `FpRewriteSite`s, each introducing a fresh `new_expr` (`>= pre.exprs.len()`) and never rewriting expressions tainted by bitwise `==`/`!=` comparisons; `dims`, `data_vars`, `state_vars`, and `pre.exprs` prefix preserved; every factor and deterministic definition matches in structure with each rewritten pair verified against `FpRewriteRule::match_lhs`/`match_rhs` and unchanged subtrees verified free of unlisted sites. | `NumenomicsPPL.soundRewrite_expr_congr` in `FpRewrite.lean` |
| `pass4.dense_gp_marginal` (`RULE_DENSE_GP_MARGINAL`) | `DenseGpWitness` | `eliminated_var: Real[latent_dim]` with `Support::Real`; `post.state_vars = pre.state_vars \ {eliminated_var}`; unchanged `dims`, `data_vars`, and `deterministic_vars`; unmodified latent `MvNormal(prior_mean, K)` prior on `f` where `K` resolves strictly to top-level `LinOp::Sum([LinOp::Kernel(Rbf, X, [alpha, ell]), LinOp::Diag(j, N)])` (never inside `LinOp::Scale`) with strictly positive scalar `Stage::Data` jitter `j` independent of `theta`, `Stage::Data` `Real[N]` or `Real[N, D]` inputs `X`, and scalar algebraically positive `alpha`, `ell`; unmodified 1-to-1 observed `Normal(f[i], sigma)` on `data_vars` `y: Real[N]` with scalar algebraically positive `sigma` free of `latent_dim` plate indexing; exhaustiveness across all surviving pre factors, deterministics, and support bounds; Tono Farkas certificate replay of `jitter > 0, ell > 0, sigma > 0 |- jitter + 1/ell^2 + 1/sigma^2 > 0`; fresh `marginal_factor_id` calling `KERNEL_DENSE_GP_MARGINAL` and certified `reconstruct_matheron` calling `KERNEL_DENSE_GP_MATHERON` with separate un-folded `jitter_expr` and `obs_sd`. | `NumenomicsPPL.denseGp_sound` in `DenseGp.lean` |
| `pass4.dynamic_block_marginal` (`RULE_DYNAMIC_BLOCK_MARGINAL`) | `DynamicBlockWitness` | One or more `Real` `Support::Real` latent variables (`vars`) with unmodified Gaussian or Markov-chain Gaussian priors and unmodified affine-Gaussian observations over dynamic sparse design structure; `post.state_vars = pre.state_vars \ eliminated_vars`; frame preserved; algebraically positive prior/observation scales; exhaustiveness across surviving pre factors, deterministics, and support bounds; fresh `marginal_factor_id` calling `KERNEL_DYNAMIC_BLOCK_MARGINAL` and certified `reconstruct_expr` calling `KERNEL_DYNAMIC_BLOCK_RECONSTRUCT` with exact Takahashi selected-inverse VJP. | `Cascade.Transforms.DynamicBlock.dynamicBlock_logMarginal_deriv` in `Cascade/Transforms/DynamicBlock.lean` |
| `pass4.kronecker_gp_marginal` (`RULE_KRONECKER_GP_MARGINAL`) | `KroneckerGpWitness` | Separable 2D Kronecker GP covariance `LinOp::Kron(K_1, K_2)` (either latent `f: Real[N1, N2]` with unmodified 2D `Normal(f[i, j], sigma)` observation or direct marginalized `MvNormal(m, kron(K_1, K_2) + diag(sigma^2))`); factor kernels strictly within the Lean-proved PSD family (`Rbf`, `OrnsteinUhlenbeck`, `Matern32`, `Matern52`, and strictly 1D `Periodic`) over `Stage::Data` inputs; algebraically positive plate-free hyperparameters and observation noise `sigma` plus optional strictly positive `Stage::Data` scalar factor jitter; exhaustiveness; fresh `marginal_factor_id` calling `KERNEL_KRONECKER_GP_MARGINAL` and (when latent) certified `reconstruct_expr` calling `KERNEL_KRONECKER_GP_RECONSTRUCT`. | `NumenomicsPPL.kron_add_noise_quadForm` in `KroneckerGpV010.lean` |
| `pass4.conjugate_beta_binomial` (`RULE_CONJUGATE_BETA_BINOMIAL`) | `NonGaussianConjugateWitness` | `eliminated_var: Real` or `Real[G]` with natural unit support `Support::Interval(0, 1)`; `post.state_vars = pre.state_vars \ {eliminated_var}`; unmodified latent `Beta(alpha, beta)` prior with algebraically positive plate-compatible hyperparameters free of `eliminated_var`; one or more unmodified observed `Binomial(n, p)` factors with no extra leaked references or support-bound references; fresh `marginal_factor_id` calling `KERNEL_CONJUGATE_BETA_BINOMIAL_MARGINAL` and certified `reconstruct_expr` calling `KERNEL_CONJUGATE_BETA_BINOMIAL_RECONSTRUCT`. | `NumenomicsPPL.betaBinom_plate_fiberwise_sound` (or `+trusted:binomial_product_aggregation` for multi-obs) in `V010StructuralPasses.lean` |
| `pass4.conjugate_gamma_poisson` (`RULE_CONJUGATE_GAMMA_POISSON`) | `NonGaussianConjugateWitness` | `eliminated_var: Real` or `Real[G]` with natural positive support `Support::Lower(0)`; `post.state_vars = pre.state_vars \ {eliminated_var}`; unmodified latent `Gamma(alpha, beta)` prior with algebraically positive plate-compatible hyperparameters free of `eliminated_var`; one or more unmodified observed `Poisson(e * lambda)` factors (optional nonnegative exposure `e`) with exhaustiveness; fresh `marginal_factor_id` calling `KERNEL_CONJUGATE_GAMMA_POISSON_MARGINAL` and certified `reconstruct_expr` calling `KERNEL_CONJUGATE_GAMMA_POISSON_RECONSTRUCT`. | `NumenomicsPPL.gammaPoisson_prod_fiberwise_sound` (or `+trusted:plate_fiberwise_composition` when plated) in `V010StructuralPasses.lean` |
| `pass4.conjugate_dirichlet_multinomial` (`RULE_CONJUGATE_DIRICHLET_MULTINOMIAL`) | `NonGaussianConjugateWitness` | `eliminated_var: Real[K]` or `Real[G, K]` with `Support::Simplex(K)`; `post.state_vars = pre.state_vars \ {eliminated_var}`; unmodified latent `Dirichlet(alpha)` prior with algebraically positive hyperparameters free of `eliminated_var`; one or more unmodified observed `Multinomial(p)` factors with exhaustiveness; fresh `marginal_factor_id` calling `KERNEL_CONJUGATE_DIRICHLET_MULTINOMIAL_MARGINAL` and certified `reconstruct_expr` calling `KERNEL_CONJUGATE_DIRICHLET_MULTINOMIAL_RECONSTRUCT`. | `NumenomicsPPL.dirichletMultinom_logDensity_factorization+trusted:simplex_fiberwise_composition` in `V010StructuralPasses.lean` |
| `pass5.thin_qr` (`RULE_THIN_QR`) | `ThinQrWitness` | `beta_var: Real[P]` with `Support::Real` replaced in-place by fresh `theta_var: Real[P]` (`Support::Real`); `Stage::Data` design matrix `X: Real[N, P]` (`N >= P >= 1`, `N >= 2` when Stan-scaled `Q_ast = sqrt(N - 1) Q`, `R_ast = R / sqrt(N - 1)`) with nonsingular `R_ast`; `beta_var` enters likelihood strictly through `X * beta` and is bound deterministically as `beta = R_ast^{-1} theta` with exact constant log-Jacobian `-sum_i ln |R_ast[i, i]|` preserved. | `NumenomicsPPL.thinQR_soundRewrite` in `V010StructuralPasses.lean` |
| `pass5.helmert_intercept_collapse` (`RULE_HELMERT_COLLAPSE`) | `HelmertCollapseWitness` | Scalar intercept `mu: Real` (`Normal(mu_0, tau_0)`) and group vector `u: Real[G]` (`Normal(0, sigma)`) entering strictly additively as `mu + u[...]` with no support-bound references or isolated leaks; collapses redundant group mean `m` via orthogonal Helmert zero-sum basis `mu + u = mu_eff + H v`, replacing `mu` with effective intercept `mu_eff ~ Normal(mu_0, sqrt(tau_0^2 + sigma^2 / G))` and `u` with zero-sum `v` plus exact conditional redraw `m | mu_eff`. | `NumenomicsPPL.helmert_interceptMean_collapse_fiberwise` in `V010StructuralPasses.lean` |
| `pass5.helmert_zero_mean` (`RULE_HELMERT_ZERO_MEAN`) | `HelmertZeroMeanWitness` | Group vector `u: Real[K]` (`K >= 2`) with unmodified isotropic zero-mean Gaussian prior `u[k] ~ Normal(0, sigma)` (`sigma` scalar, plate-free, algebraically positive) whose every downstream reference enters strictly via centered `u - mean(u)` with no support-bound or ODE RHS leaks; replaces `u` with zero-sum `u_zs = H v` (`Support::ZeroSum(K)`, `v ~ Normal(0, sigma^2 I_{K-1})`) and independent prior mean redraw `m ~ Normal(0, sigma^2 / K)` (`u = m * 1 + H v`). | `NumenomicsPPL.helmert_isoGaussian_factorization` in `V010StructuralPasses.lean` |
| `pass5.partial_center` (`RULE_PARTIAL_CENTER`) | `PartialCenterWitness` | `centered_var: Real[plate_dim]` (`Support::Real`) with unmodified latent `Normal(loc, scale)` prior (`scale` algebraically positive, acyclic); replaced in-place by fresh `partial_var: Real[plate_dim]` with finite exponents `alpha_g in [0, 1]`, deterministic binding `centered_var[g] = loc + scale^(alpha_g) * partial_var[g]`, and exact partial-centering prior + log-Jacobian `sum_g alpha_g * ln(scale)`. | `NumenomicsPPL.partialCenter_hierarchical_sound` in `V010StructuralPasses.lean` |

### 2.1 Transport Rules (`RULE_TRANSPORT_*`, 2 Constants; 20 Total `RULE_*` Constants)

In addition to the 18 constrained-frame `ModelGraph` rewrite rules above (16 `CertWitness` variants), [`src/cert.rs`](../src/cert.rs) defines 2 runtime transport audit rule identifiers backed by Lean 4 measure-change theorems in `pudding/lean/src/Cascade/Transforms/`:

| Rule ID (`RULE_TRANSPORT_*`) | Scope | Lean 4 Theorems (`pudding/lean/src/Cascade/Transforms/`) |
| --- | --- | --- |
| `transport.sparse_gaussian` (`RULE_TRANSPORT_SPARSE_GAUSSIAN`) | Sparse triangular Gaussian back-solve pushforward `(θ, u) ↦ (θ, L(θ)^{-T} (v(θ) + u))` with log-Jacobian `-∑ ln L_{ii}(θ)` and SV precision positive definiteness. | `Cascade.Transforms.SparseGaussian.map_backSolve_joint` & `svPrecision_posDef` in `SparseGaussian.lean` |
| `transport.guarded_bym2` (`RULE_TRANSPORT_GUARDED_BYM2`) | Guarded semi-BYM2 spatial transport with rank-one soft sum-to-zero root, conditional `θ` elimination, and `Beta(1/2, 1/2)` prior warp. | `Cascade.Transforms.GuardedTransport.{map_guardedSemi_joint, precisionRoot_forward}`, `GuardedRoot.{softSum_rankOne_root, rankOne_core_inv}`, & `PriorWarps.betaHalfWarp_logJacobian` |

### Note on Algebraic Positivity

`is_algebraically_positive(density, expr)` in `src/checker.rs` accepts only:
- Finite strictly positive numeric literals (`Real(v)` with `v > 0.0 && v.is_finite()`, or `Int(v)` with `v > 0`).
- References to variables whose declared `Support` is `Lower(lo)` or `Interval(lo, _)` with finite literal `lo >= 0` (matching constrained positive/nonnegative declarations).
- `Gather` indexing into an expression that is itself algebraically positive.

All other expressions are conservatively rejected with `CertError::UnprovedPositiveDefiniteness`.

## 3. Tono Farkas Positivity Certificate Wire Specification

Tono certificates are flat `i64` word arrays replayed in `O(num_nodes)` time with zero search by `replay_tono_cert(cert, spec)` in [`src/tono.rs`](../src/tono.rs).

### Header & Structural Bounds

| Constant | Value | Meaning |
| --- | --- | --- |
| `TONO_MAGIC` | `0x544F_4E4F_4345_5254` | ASCII `"TONOCERT"` magic word at offset `0`. |
| `TONO_VERSION` | `1` | Encoding version word at offset `1`. |
| `MAX_TONO_WORDS` | `4096` | Upfront maximum slice length checked before header decoding (`TonoError::OversizedPayload`). |
| `MAX_TONO_OPS` | `512` | Upfront maximum `num_nodes` header word checked before allocating the fact table (`TonoError::TooManyOps`). |

Header layout (4 words):

```text
[magic: i64, version: i64, num_vars: i64, num_nodes: i64]
```

### Opcodes & Arithmetic Rules

| Opcode Constant | Value | Operands | Semantics |
| --- | --- | --- | --- |
| `OP_ASSUME` | `1` | `assumption_idx` | Appends `spec.assumptions[assumption_idx]` to the derived fact table. |
| `OP_FARKAS_COMBINE` | `2` | `k, (fact_idx, weight) * k` | Requires `weight >= 0` for every term (`TonoError::NegativeFarkasWeight`). Accumulates `sum_i weight_i * fact_i` using overflow-checked `i64::checked_mul` and `i64::checked_add` (`TonoError::ArithmeticOverflow`). Result is strict (`>`) iff at least one term has `weight > 0 && fact.strict`. |
| `OP_POS_INV_SQ` | `3` | `src_fact_idx, dst_var` | Requires `spec.atom_kinds[dst_var] == InvSq(src_var)` and `facts[src_fact_idx]` entails unit bound `x_{src_var} > 0`. Produces `x_{dst_var} > 0`. |
| `OP_NONNEG_DIV_SQ` | `4` | `num_fact_idx, den_fact_idx, dst_var` | Requires `spec.atom_kinds[dst_var] == NonNegDivSq { num, den }`, `facts[num_fact_idx]` entails `x_{num} >= 0`, and `facts[den_fact_idx]` entails `x_{den} > 0`. Produces `x_{dst_var} >= 0`. |
| `OP_ASSERT_GOAL` | `5` | `fact_idx` | Verifies `facts[fact_idx]` has exact coefficient equality with `spec.goal` and either `derived.rhs > goal.rhs` or `derived.rhs == goal.rhs && (derived.strict || !goal.strict)`. |

After executing exactly `num_nodes` operations, the verifier requires:
- `cursor == cert.len()` (no trailing unconsumed words, `TonoError::TrailingWords`).
- At least one `OP_ASSERT_GOAL` executed successfully (`TonoError::GoalNeverAsserted`).

### Canonical 25-Word Block-Diagonal Precision Certificate

`emit_block_diag_precision_cert()` emits the canonical 25-word proof of:

```text
tau > 0, sigma > 0, n_g >= 0  |-  1/tau^2 + n_g/sigma^2 > 0
```

with atom coordinates `[tau, sigma, n_g, inv_tau_sq, n_g_div_sigma_sq]`:

| Word Offsets | Words | Meaning |
| --- | --- | --- |
| `0..4` | `[TONO_MAGIC, TONO_VERSION, 5, 7]` | Header: 5 atoms, 7 proof nodes. |
| `4..6` | `[OP_ASSUME, 0]` | Fact 0: `tau > 0`. |
| `6..8` | `[OP_ASSUME, 1]` | Fact 1: `sigma > 0`. |
| `8..10` | `[OP_ASSUME, 2]` | Fact 2: `n_g >= 0`. |
| `10..13` | `[OP_POS_INV_SQ, 0, 3]` | Fact 3: `1/tau^2 > 0`. |
| `13..17` | `[OP_NONNEG_DIV_SQ, 2, 1, 4]` | Fact 4: `n_g/sigma^2 >= 0`. |
| `17..23` | `[OP_FARKAS_COMBINE, 2, 3, 1, 4, 1]` | Fact 5: `1 * fact_3 + 1 * fact_4 > 0`. |
| `23..25` | `[OP_ASSERT_GOAL, 5]` | Asserts fact 5 entails `1/tau^2 + n_g/sigma^2 > 0`. |

## 4. Verification Receipts & Assumption Ledger

[`src/receipt.rs`](../src/receipt.rs) provides tamper-evident audit artifacts inspired by Anneal, Tenet, and Couplet:

- **`VerificationReceipt` (`numenomics-receipt/v1`)**: Binds `schema_version`, `model_name`, `model_hash`, `proven` (`ProvenRewriteEntry`), `assumed` (`AssumedEntry`), `unverified` (`UnverifiedEntry`), and `all_certificates_verified` under a deterministic pure-Rust SHA-256 `receipt_digest` (`CanonicalEncoder::new("numenomics.receipt.v1")`).
- **`VerificationReceipt::to_ndjson()`**: Emits a streaming newline-delimited JSON audit log consisting of one `{"kind":"header",...}` line followed by one line per `proven`, `assumed`, and `unverified` entry, escaped per RFC 8259 without external JSON dependencies.
- **`AssumptionLedger` (`numenomics-ledger/v1`)**: Stores tracked assumptions in a deterministic `BTreeMap<String, LedgerEntry>`. Calling `reconcile_ledger(&mut self, receipt)` assigns:
  - `LedgerStatus::New` when an assumption key is first observed.
  - `LedgerStatus::Accepted` when `model_hash`, `by`, and `reason` match the stored record.
  - `LedgerStatus::Revised` when `model_hash`, `by`, or `reason` changed since the prior record, updating the stored hash/metadata to surface silent drift.

## 5. Proved vs. Assumed Trust Boundary

### Proved (Formal Lean 4 Theorems + Replay-Verified Certificates)

Formal verification scope is distinguished explicitly by rule (`ConjugateProofScope` and theorem tags in [`src/cert.rs`](../src/cert.rs)):

- **Full Measure-Theoretic `SoundRewrite` / `FiberwiseSoundRewrite` (`ν.bind K = μ`)**: Proved end-to-end in Lean 4 over Mathlib under `pudding/lean/src/NumenomicsPPL/` for `fp_stabilize`, `hmm.forward_marginal`, all five `logquad.*` rules, `pass4.dense_gp_marginal`, 1-obs-per-coordinate `pass4.conjugate_beta_binomial` (`FiberwiseProved`), scalar `plate_dim.is_none()` `pass4.conjugate_gamma_poisson` (`FiberwiseProved`), `non_center_chart`, `pass5.thin_qr`, `pass5.helmert_intercept_collapse`, and `pass5.partial_center`, plus the 2 runtime transport pushforward theorems (`transport.sparse_gaussian`, `transport.guarded_bym2`) under `Cascade/Transforms/`.
- **Verified Lean 4 Algebraic / Component Identities + Explicit Trusted Composition**:
  - Multi-observation / indexed `pass4.conjugate_beta_binomial` (`+trusted:binomial_product_aggregation`), plated `pass4.conjugate_gamma_poisson` (`+trusted:plate_fiberwise_composition`), and `pass4.conjugate_dirichlet_multinomial` (`+trusted:simplex_fiberwise_composition`) combine verified Lean 4 theorems with explicit trusted composition tags (`AlgebraicIdentityWithTrustedComposition`).
  - `pass4.dynamic_block_marginal` (`Cascade.Transforms.DynamicBlock.dynamicBlock_logMarginal_deriv`, `scaledDesign_precision`, `groupedDesign_precision`, `TakahashiSelectedInverse.trace_mul_eq_sum_support`) and `pass4.kronecker_gp_marginal` (`NumenomicsPPL.kron_add_noise_quadForm`, `kron_add_noise_logDet`, `kron_add_noise_posDef`, `kron_mulVec_eq_matrix_sandwich`) prove the core analytic derivative, spectral quadratic-form/log-det, and positive-definiteness components rather than a single monolithic `SoundRewrite` wrapper.
- Structural integrity, hash binding, non-vacuity, exhaustiveness, fresh factor IDs, and algebraic positivity side-conditions checked on every compile by `verify_certificate`.
- Strict posterior precision side-condition (`1/tau^2 + n_g/sigma^2 > 0`) for scalar block-diagonal Gaussian elimination and strict positivity (`jitter > 0, ell > 0, sigma > 0 |- jitter + 1/ell^2 + 1/sigma^2 > 0`) for dense RBF GP elimination via overflow-checked Tono Farkas replay.

### Assumed (Outside the Formal Proof Chain)

- **`Evidence::Assumed` Subsystems**: External front-end lowerings such as `stan-import` are not proved equivalent to the source program in Lean 4; they must be recorded as `AssumedEntry` values in `VerificationReceipt` and tracked across compiles via `AssumptionLedger`.
- **`Evidence::Tested` Passes**: Rewrites or lowering stages (e.g., Pass 6 bijector Jacobian attachment, Tier 2 fused kernel lowering) validated empirically against the Reference Interpreter rather than by a `RewriteCertificate` are recorded as `UnverifiedEntry` (or refused under `--certified`).
- **Floating-Point Leaf Semantics**: Lean 4 theorems are proved over exact real numbers (`ℝ`) and extended nonnegative reals (`ℝ≥0∞`). IEEE-754 rounding, subnormals, overflow, and cross-platform numerical differences outside x86-64 Linux are outside the formal `SoundRewrite` proofs.
- **Foundational Toolchain**: Soundness relies on the Lean 4 kernel and Mathlib axioms, the Rust compiler (`rustc`), and SHA-256 collision resistance in `numenomics_model::ContentHash::sha256`.

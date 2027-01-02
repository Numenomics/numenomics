//! Canonical proof-carrying rewrite certificate format for `ModelGraph` v2.

use crate::fp::FpRewriteRule;
use numenomics_model::{CanonicalEncoder, ContentHash, DimId, DistFamily, ExprId, FactorId, VarId};
use serde::{Deserialize, Serialize};

/// Canonical rule identifier for Pass 4 block-diagonal Gaussian elimination.
pub const RULE_LOGQUAD_BLOCK_DIAG: &str = "logquad.block_diag_eliminate";

/// Canonical Lean 4 theorem proved in `pudding/lean/src/NumenomicsPPL/LogQuad.lean`.
pub const THEOREM_LOGQUAD_BLOCK_DIAG: &str = "NumenomicsPPL.logQuad_blockDiag_sound";

/// Canonical rule identifier for Pass 5 automatic Gaussian non-centering.
pub const RULE_NON_CENTER: &str = "non_center_chart";

/// Canonical Lean 4 theorem proved in `pudding/lean/src/NumenomicsPPL/NonCenter.lean`.
pub const THEOREM_NON_CENTER: &str = "NumenomicsPPL.nonCenter_sound";

/// Canonical rule identifier for Pass 3 exact HMM forward discrete marginalization.
pub const RULE_HMM_MARGINAL: &str = "hmm.forward_marginal";

/// Canonical Lean 4 theorem proved in `pudding/lean/src/NumenomicsPPL/HmmMarginal.lean`.
pub const THEOREM_HMM_MARGINAL: &str = "NumenomicsPPL.hmm_marginal_sound";

/// Canonical rule identifier for Pass 4 multivariate `BlockDiag(k)` varying-slopes elimination.
pub const RULE_LOGQUAD_BLOCK_DIAG_MV: &str = "logquad.block_diag_mv_eliminate";

/// Canonical Lean 4 theorem proved in `pudding/lean/src/NumenomicsPPL/LogQuadMv.lean`.
pub const THEOREM_LOGQUAD_BLOCK_DIAG_MV: &str = "NumenomicsPPL.logQuad_blockDiag_mv_sound";

/// Canonical rule identifier for Pass 4 1D non-centered block-diagonal Gaussian elimination.
pub const RULE_LOGQUAD_NC_BLOCK_DIAG: &str = "logquad.non_centered_block_diag_eliminate";

/// Canonical Lean 4 theorem proved in `pudding/lean/src/NumenomicsPPL/LogQuadNonCentered.lean`.
pub const THEOREM_LOGQUAD_NC_BLOCK_DIAG: &str = "NumenomicsPPL.logQuad_nonCentered_blockDiag_sound";

/// Canonical rule identifier for Pass 4 multivariate `BlockDiag(k)` non-centered elimination.
pub const RULE_LOGQUAD_NC_BLOCK_DIAG_MV: &str = "logquad.non_centered_block_diag_mv_eliminate";

/// Canonical Lean 4 theorem proved in `pudding/lean/src/NumenomicsPPL/LogQuadNonCentered.lean`.
pub const THEOREM_LOGQUAD_NC_BLOCK_DIAG_MV: &str =
    "NumenomicsPPL.logQuad_nonCentered_blockDiag_mv_sound";

/// Canonical rule identifier for Pass 4 2D non-centered `BlockDiag(M)` Gaussian elimination
/// (`z: real[M, G] ~ normal(0, 1)` with uncorrelated or Cholesky-correlated group effects,
/// fixed-effects offset, per-observation `Stage::Data` covariates, and optional `| mi(mask)`).
pub const RULE_LOGQUAD_NC_2D_BLOCK_DIAG: &str = "logquad.non_centered_2d_block_diag_eliminate";

/// Canonical Lean 4 theorem tag for 2D non-centered `BlockDiag(M)` elimination
/// (`NumenomicsPPL.logQuad_nonCentered_blockDiag_mv_sound` lifted over `M × M` Cholesky
/// factor `L_0`, fixed-effects residual offset, and `Stage::Data` `| mi(mask)`).
pub const THEOREM_LOGQUAD_NC_2D_BLOCK_DIAG: &str =
    "NumenomicsPPL.logQuad_nonCentered_blockDiag_mv_sound";

/// Canonical marginal potential kernel for Pass 4 2D non-centered `BlockDiag(M)` elimination.
pub const KERNEL_LOGQUAD_NC_2D_MARGINAL: &str = "logquad.non_centered_2d_block_diag_marginal";

/// Canonical reconstruction kernel for 2D non-centered `BlockDiag(M)` conditional precision
/// `P_g = I_M + L_0^T (X_g^T W_g X_g) L_0` (strictly SPD `>= I_M`).
pub const KERNEL_LOGQUAD_NC_2D_COND_PREC: &str =
    "logquad.non_centered_2d_block_diag_cond_precision";

/// Canonical reconstruction kernel for 2D non-centered `BlockDiag(M)` conditional linear term
/// `b_g = L_0^T X_g^T W_g (y_g - c_g)`.
pub const KERNEL_LOGQUAD_NC_2D_COND_LINEAR: &str = "logquad.non_centered_2d_block_diag_cond_linear";

/// Canonical rule identifier for Pass 4 1D multi-observation affine-Gaussian + `Stage::Data`
/// `| mi(mask)` block-diagonal elimination.
pub const RULE_LOGQUAD_MULTI_OBS_BLOCK_DIAG: &str = "logquad.multi_obs_block_diag_eliminate";

/// Canonical Lean 4 theorem proved in `pudding/lean/src/NumenomicsPPL/LogQuadMultiObsMasked.lean`.
pub const THEOREM_LOGQUAD_MULTI_OBS_BLOCK_DIAG: &str =
    "NumenomicsPPL.logQuad_multiObsMasked_blockDiag_sound";

/// Canonical marginal potential kernel for Pass 4 multi-observation masked affine-Gaussian
/// elimination.
pub const KERNEL_LOGQUAD_MULTI_OBS_MARGINAL: &str = "logquad.multi_obs_block_diag_marginal";

/// Canonical reconstruction kernel for 1D multi-observation masked conditional precision
/// `Lambda_g = 1/tau_g^2 + sum_{m, i: idx_m(i)=g} w_{m,i} * s_{m,i}^2 / sigma_{m,i}^2`.
pub const KERNEL_LOGQUAD_MULTI_OBS_COND_PREC: &str = "logquad.multi_obs_block_diag_cond_precision";

/// Canonical reconstruction kernel for 1D multi-observation masked conditional linear term
/// `eta_g = mu_g/tau_g^2 + sum_{m, i: idx_m(i)=g} w_{m,i} * s_{m,i} * (y_{m,i} - c_{m,i}) / sigma_{m,i}^2`.
pub const KERNEL_LOGQUAD_MULTI_OBS_COND_LINEAR: &str = "logquad.multi_obs_block_diag_cond_linear";

/// Canonical reconstruction kernel for 1D centered conditional precision
/// `P_g = 1/tau^2 + sum_{i: idx[i]=g} obs_sd_i^{-2}` (strictly `> 0`).
pub const KERNEL_LOGQUAD_COND_PREC: &str = "logquad.block_diag_cond_precision";

/// Canonical reconstruction kernel for 1D centered conditional linear term
/// `b_g = mu/tau^2 + sum_{i: idx[i]=g} y_i / obs_sd_i^2`.
pub const KERNEL_LOGQUAD_COND_LINEAR: &str = "logquad.block_diag_cond_linear";

/// Canonical reconstruction kernel for MV centered conditional precision
/// `P_g = Sigma_0^{-1} + (X_g^T X_g) / sigma^2` (strictly SPD).
pub const KERNEL_LOGQUAD_MV_COND_PREC: &str = "logquad.block_diag_mv_cond_precision";

/// Canonical reconstruction kernel for MV centered conditional linear term
/// `b_g = Sigma_0^{-1} mu + (X_g^T y_g) / sigma^2`.
pub const KERNEL_LOGQUAD_MV_COND_LINEAR: &str = "logquad.block_diag_mv_cond_linear";

/// Canonical reconstruction kernel for 1D non-centered conditional precision
/// `P_g = 1 + tau^2 * sum_{i: idx[i]=g} obs_sd_i^{-2}` (strictly `>= 1` for all real `tau`).
pub const KERNEL_LOGQUAD_NC_COND_PREC: &str = "logquad.non_centered_block_diag_cond_precision";

/// Canonical reconstruction kernel for 1D non-centered conditional linear term
/// `b_g = tau * sum_{i: idx[i]=g} (y_i - mu) / obs_sd_i^2`.
pub const KERNEL_LOGQUAD_NC_COND_LINEAR: &str = "logquad.non_centered_block_diag_cond_linear";

/// Canonical reconstruction kernel for MV non-centered conditional precision
/// `P_g = I_K + L_0^T (X_g^T W_g X_g) L_0` (strictly SPD `>= I_K`).
pub const KERNEL_LOGQUAD_NC_MV_COND_PREC: &str =
    "logquad.non_centered_block_diag_mv_cond_precision";

/// Canonical reconstruction kernel for MV non-centered conditional linear term
/// `b_g = L_0^T X_g^T W_g (y_g - X_g mu)`.
pub const KERNEL_LOGQUAD_NC_MV_COND_LINEAR: &str = "logquad.non_centered_block_diag_mv_cond_linear";

/// Canonical rule identifier for Pass 1 floating-point stabilization.
pub const RULE_FP_STABILIZE: &str = "fp_stabilize";

/// Canonical Lean 4 theorem proved in `pudding/lean/src/NumenomicsPPL/FpRewrite.lean`.
///
/// It lifts a pointwise identity between two factors to the whole density. The identities are the
/// `fp_*` lemmas of the same file, one group per [`FpRewriteRule`].
pub const THEOREM_FP_STABILIZE: &str = "NumenomicsPPL.soundRewrite_expr_congr";

/// Canonical rule identifier for Pass 4 certified dense RBF GP marginalization (`Numenomics/numenomics#186`).
pub const RULE_DENSE_GP_MARGINAL: &str = "pass4.dense_gp_marginal";

/// Canonical Lean 4 theorem proved in `pudding/lean/src/NumenomicsPPL/DenseGp.lean`.
pub const THEOREM_DENSE_GP_MARGINAL: &str = "NumenomicsPPL.denseGp_sound";

/// Canonical marginal potential kernel for Pass 4 certified dense RBF GP marginalization
/// (`y ~ N(m, α² R_ℓ(X) + j I + σ² I)` with strictly positive data-stage scalar jitter `j`).
pub const KERNEL_DENSE_GP_MARGINAL: &str = "dense_gp.rbf_marginal";

/// Canonical reconstruction kernel for Pass 4 non-deduplicating Matheron conditional sampling
/// (`f | y, θ = m + z₁ + K (K + σ² I)⁻¹ (y - m - (z₁ + z₂))`, `K = α² R_ℓ(X) + j I`).
pub const KERNEL_DENSE_GP_MATHERON: &str = "dense_gp.rbf_matheron_reconstruct";

/// Canonical rule / audit identifier for sparse Gaussian triangular transport
/// `(θ, u) ↦ (θ, L(θ)^{-T} (v(θ) + u))`.
pub const RULE_TRANSPORT_SPARSE_GAUSSIAN: &str = "transport.sparse_gaussian";

/// Canonical Lean 4 theorem proved in `pudding/lean/src/Cascade/Transforms/SparseGaussian.lean`
/// for the joint triangular Gaussian back-solve pushforward with log-Jacobian `-∑ ln L_{ii}(θ)`.
pub const THEOREM_TRANSPORT_SPARSE_GAUSSIAN: &str =
    "Cascade.Transforms.SparseGaussian.map_backSolve_joint";

/// Canonical Lean 4 theorem proved in `pudding/lean/src/Cascade/Transforms/SparseGaussian.lean`
/// establishing strict positive definiteness of `Q(θ) = B_φ^T B_φ + σ^2 D` for `|φ| < 1`, `D >= 0`.
pub const THEOREM_SV_PRECISION_POS_DEF: &str =
    "Cascade.Transforms.SparseGaussian.svPrecision_posDef";

/// Canonical rule / audit identifier for Lean-backed `guarded` semi-BYM2 spatial transport.
pub const RULE_TRANSPORT_GUARDED_BYM2: &str = "transport.guarded_bym2";

/// Canonical Lean 4 theorem proved in `pudding/lean/src/Cascade/Transforms/GuardedRoot.lean`
/// factoring `P + κ 1 1^T = R_root R_root^T` with `R_root = L (I + α v v^T)`.
pub const THEOREM_GUARDED_ROOT_SOFT_SUM: &str =
    "Cascade.Transforms.GuardedRoot.softSum_rankOne_root";

/// Canonical Lean 4 theorem proved in `pudding/lean/src/Cascade/Transforms/GuardedRoot.lean`
/// proving `(I + α v v^T)^{-1} = I - (α / sqrt(1 + q)) v v^T`.
pub const THEOREM_GUARDED_ROOT_RANK_ONE_INV: &str =
    "Cascade.Transforms.GuardedRoot.rankOne_core_inv";

/// Canonical Lean 4 theorem proved in `pudding/lean/src/Cascade/Transforms/GuardedTransport.lean`
/// proving `A = (R_root^{-1})^T` satisfies `A A^T = Q^{-1}` and `log |det A| = -1/2 log det Q`.
pub const THEOREM_GUARDED_TRANSPORT_FORWARD: &str =
    "Cascade.Transforms.GuardedTransport.precisionRoot_forward";

/// Canonical Lean 4 theorem proved in `pudding/lean/src/Cascade/Transforms/GuardedTransport.lean`
/// proving the joint semi-BYM2 pushforward with live conditional θ elimination and volume scale.
pub const THEOREM_GUARDED_TRANSPORT_JOINT: &str =
    "Cascade.Transforms.GuardedTransport.map_guardedSemi_joint";

/// Canonical Lean 4 theorem proved in `pudding/lean/src/Cascade/Transforms/PriorWarps.lean`
/// proving `β(1/2, 1/2)` pushforward via `ρ = sin^2(π/2 * Φ(u))`.
pub const THEOREM_PRIOR_WARP_BETA_HALF: &str =
    "Cascade.Transforms.PriorWarps.betaHalfWarp_logJacobian";

/// Canonical rule identifier for Pass 4 dynamic conditionally Gaussian block marginalization
/// (`Numenomics/pudding#153`, `DynamicBlock.lean` + `TakahashiSelectedInverse.lean`).
pub const RULE_DYNAMIC_BLOCK_MARGINAL: &str = "pass4.dynamic_block_marginal";

/// Canonical Lean 4 theorem proved in `pudding/lean/src/Cascade/Transforms/DynamicBlock.lean`
/// establishing the exact envelope + support-restricted trace derivative of `logMarginal`
/// (paired with `TakahashiSelectedInverse.trace_mul_eq_sum_support` and `Normalization.lean`'s
/// `integral_exp_neg_mul_sqn` / `lintegral_comp_affine` for the `(d/2) ln(2π)` Gaussian
/// integral normalization).
pub const THEOREM_DYNAMIC_BLOCK_MARGINAL: &str =
    "Cascade.Transforms.DynamicBlock.dynamicBlock_logMarginal_deriv";

/// Canonical Lean 4 theorem proved in `pudding/lean/src/Cascade/Transforms/DynamicBlock.lean`
/// proving `(I + A^T A).PosDef`.
pub const THEOREM_DYNAMIC_BLOCK_SCALED_PRECISION: &str =
    "Cascade.Transforms.DynamicBlock.scaledDesign_precision";

/// Canonical Lean 4 theorem proved in `pudding/lean/src/Cascade/Transforms/DynamicBlock.lean`
/// proving `(P + ∑_g A_g^T G_g A_g).PosDef` whenever `P.PosDef` and every `G_g.PosSemidef`.
pub const THEOREM_DYNAMIC_BLOCK_GROUPED_PRECISION: &str =
    "Cascade.Transforms.DynamicBlock.groupedDesign_precision";

/// Canonical marginal potential kernel for Pass 4 dynamic sparse Gaussian block elimination.
pub const KERNEL_DYNAMIC_BLOCK_MARGINAL: &str = "dynamic_block.sparse_marginal";

/// Canonical reconstruction kernel for Pass 4 dynamic sparse Gaussian conditional sampling
/// (`L^T x = L^T m + z`, `z ~ N(0, I)`).
pub const KERNEL_DYNAMIC_BLOCK_RECONSTRUCT: &str = "dynamic_block.sparse_reconstruct";

/// Canonical rule identifier for Pass 5 automatic Stan-scaled thin-QR orthogonalization
/// (`X = Q_ast R_ast`, `beta = R_ast^{-1} theta`, `pudding@8c71b251`).
pub const RULE_THIN_QR: &str = "pass5.thin_qr";

/// Canonical Lean 4 theorem proved in `pudding/lean/src/NumenomicsPPL/V010StructuralPasses.lean`.
pub const THEOREM_THIN_QR: &str = "NumenomicsPPL.thinQR_soundRewrite";

/// Canonical rule identifier for Pass 5 Helmert intercept-mean collapse
/// (`mu + u = mu_eff + H v`, `m | mu_eff` exact redraw, `pudding@8c71b251`).
pub const RULE_HELMERT_COLLAPSE: &str = "pass5.helmert_intercept_collapse";

/// Canonical Lean 4 theorem proved in `pudding/lean/src/NumenomicsPPL/V010StructuralPasses.lean`.
pub const THEOREM_HELMERT_COLLAPSE: &str = "NumenomicsPPL.helmert_interceptMean_collapse_fiberwise";

/// Canonical rule identifier for Pass 5 standalone Helmert `u - mean(u)` dead-mean elimination
/// (`u = m * 1 + H v`, `m ~ N(0, sigma^2 / K)` independent redraw, `pudding@8c71b251`).
pub const RULE_HELMERT_ZERO_MEAN: &str = "pass5.helmert_zero_mean";

/// Canonical Lean 4 theorem proved in `pudding/lean/src/NumenomicsPPL/V010StructuralPasses.lean`
/// (`V010StructuralPasses.lean:1358` in `pudding@8c71b251`).
pub const THEOREM_HELMERT_ZERO_MEAN: &str = "NumenomicsPPL.helmert_isoGaussian_factorization";

/// Canonical rule identifier for Pass 5 data-informed partial centering (`alpha_g in [0, 1]`,
/// `theta[g] = mu + sigma^(alpha_g) z[g]`, `pudding@8c71b251`).
pub const RULE_PARTIAL_CENTER: &str = "pass5.partial_center";

/// Canonical Lean 4 theorem proved in `pudding/lean/src/NumenomicsPPL/V010StructuralPasses.lean`.
pub const THEOREM_PARTIAL_CENTER: &str = "NumenomicsPPL.partialCenter_hierarchical_sound";

/// Canonical rule identifier for Pass 4 separable Kronecker 2D GP spectral marginalization
/// (`K_1 ⊗ K_2 + sigma^2 I`, `pudding@8c71b251`).
pub const RULE_KRONECKER_GP_MARGINAL: &str = "pass4.kronecker_gp_marginal";

/// Canonical Lean 4 theorem proved in `pudding/lean/src/NumenomicsPPL/KroneckerGpV010.lean`.
pub const THEOREM_KRONECKER_GP_MARGINAL: &str = "NumenomicsPPL.kron_add_noise_quadForm";

/// Canonical marginal potential kernel for Pass 4 separable Kronecker 2D GP evaluation.
pub const KERNEL_KRONECKER_GP_MARGINAL: &str = "kronecker_gp.marginal";

/// Canonical spectral conditional reconstruction kernel for Pass 4 separable Kronecker 2D GP.
pub const KERNEL_KRONECKER_GP_RECONSTRUCT: &str = "kronecker_gp.reconstruct";

/// Canonical rule identifier for Pass 5 exact 1D/2D circulant-embedding spectral whitening
/// (`Numenomics/pudding@c77722fa`, `V011CirculantSkewT.lean`).
pub const RULE_CIRCULANT_GP_WHITEN: &str = "pass5.circulant_gp_whiten";

/// Canonical Lean 4 theorem proved in `pudding/lean/src/NumenomicsPPL/V011CirculantSkewT.lean`
/// (`Numenomics/pudding@c77722fa`).
pub const THEOREM_CIRCULANT_GP_WHITEN: &str =
    "NumenomicsPPL.V011CirculantSkewT.circulantWhitening_posterior_soundRewrite";

/// Canonical forward spectral whitening kernel for Pass 5 circulant GP whitening
/// (`f = mu + P Q diag(sqrt(lambda)) w`).
pub const KERNEL_CIRCULANT_GP_WHITEN: &str = numenomics_model::CIRCULANT_GP_WHITEN_KERNEL;

/// Canonical rule identifier for Pass 4 exact Beta–Binomial conjugate marginalization
/// (`pudding@8c71b251`: `NumenomicsPPL/V010StructuralPasses.lean` Section 1.1).
pub const RULE_CONJUGATE_BETA_BINOMIAL: &str = "pass4.conjugate_beta_binomial";

/// Canonical Lean 4 theorem proved in `pudding/lean/src/NumenomicsPPL/V010StructuralPasses.lean`
/// (`betaBinom_plate_fiberwise_sound`, line 487) for strictly one Binomial observation per
/// independent Beta coordinate.
pub const THEOREM_CONJUGATE_BETA_BINOMIAL: &str = "NumenomicsPPL.betaBinom_plate_fiberwise_sound";

/// Honest receipt theorem tag for multi-observation / shared / indexed Beta–Binomial elimination:
/// cites `NumenomicsPPL.betaBinom_plate_fiberwise_sound` (`pudding@8c71b251`) together with an
/// explicit trusted composition tag for the product-of-choose-constants sufficient-statistic
/// aggregation across multiple Binomial observations sharing a Beta coordinate.
pub const THEOREM_CONJUGATE_BETA_BINOMIAL_AGGREGATED: &str =
    "NumenomicsPPL.betaBinom_plate_fiberwise_sound+trusted:binomial_product_aggregation";

/// Canonical marginal potential kernel for Pass 4 Beta–Binomial elimination.
pub const KERNEL_CONJUGATE_BETA_BINOMIAL_MARGINAL: &str = "conjugate.beta_binomial_marginal";

/// Canonical reconstruction kernel for Pass 4 Beta–Binomial conditional redraw
/// `p[g] | θ, y ~ Beta(α_g(θ) + ∑ y, β_g(θ) + ∑ (n - y))`.
pub const KERNEL_CONJUGATE_BETA_BINOMIAL_RECONSTRUCT: &str = "conjugate.beta_binomial_reconstruct";

/// Canonical rule identifier for Pass 4 exact Gamma–Poisson (`NegBin`) conjugate marginalization
/// (`pudding@8c71b251`: `NumenomicsPPL/V010StructuralPasses.lean` Section 1.2).
pub const RULE_CONJUGATE_GAMMA_POISSON: &str = "pass4.conjugate_gamma_poisson";

/// Canonical Lean 4 theorem proved in `pudding/lean/src/NumenomicsPPL/V010StructuralPasses.lean`
/// (`gammaPoisson_prod_fiberwise_sound`, line 826) for `k` Poisson observations of a single scalar
/// `λ` (`plate_dim.is_none()`).
pub const THEOREM_CONJUGATE_GAMMA_POISSON: &str = "NumenomicsPPL.gammaPoisson_prod_fiberwise_sound";

/// Honest receipt theorem tag for plated Gamma–Poisson elimination (`plate_dim.is_some()`):
/// cites scalar `NumenomicsPPL.gammaPoisson_prod_fiberwise_sound` (`pudding@8c71b251`) together
/// with an explicit trusted composition tag for independent-coordinate plate fiberwise lifting.
pub const THEOREM_CONJUGATE_GAMMA_POISSON_PLATED: &str =
    "NumenomicsPPL.gammaPoisson_prod_fiberwise_sound+trusted:plate_fiberwise_composition";

/// Canonical marginal potential kernel for Pass 4 Gamma–Poisson elimination.
pub const KERNEL_CONJUGATE_GAMMA_POISSON_MARGINAL: &str = "conjugate.gamma_poisson_marginal";

/// Canonical reconstruction kernel for Pass 4 Gamma–Poisson conditional redraw
/// `λ[g] | θ, y ~ Gamma(α_g(θ) + ∑ y_i, β_g(θ) + ∑ e_i)`.
pub const KERNEL_CONJUGATE_GAMMA_POISSON_RECONSTRUCT: &str = "conjugate.gamma_poisson_reconstruct";

/// Canonical rule identifier for Pass 4 exact Dirichlet–Multinomial conjugate marginalization
/// (`pudding@8c71b251`: `NumenomicsPPL/V010StructuralPasses.lean` Section 1.3).
pub const RULE_CONJUGATE_DIRICHLET_MULTINOMIAL: &str = "pass4.conjugate_dirichlet_multinomial";

/// Lean 4 theorem proved in `pudding/lean/src/NumenomicsPPL/V010StructuralPasses.lean`
/// (`dirichletMultinom_logDensity_factorization`, line 1022) for the pointwise log-density
/// factorization identity.
pub const THEOREM_CONJUGATE_DIRICHLET_MULTINOMIAL_IDENTITY: &str =
    "NumenomicsPPL.dirichletMultinom_logDensity_factorization";

/// Honest receipt theorem tag for Pass 4 Dirichlet–Multinomial elimination: cites the verified
/// Lean 4 pointwise log-density identity `NumenomicsPPL.dirichletMultinom_logDensity_factorization`
/// (`pudding@8c71b251`) together with an explicit trusted composition tag for simplex fiberwise
/// kernel normalization and multi-observation/plate lifting.
pub const THEOREM_CONJUGATE_DIRICHLET_MULTINOMIAL: &str = "NumenomicsPPL.dirichletMultinom_logDensity_factorization+trusted:simplex_fiberwise_composition";

/// Canonical marginal potential kernel for Pass 4 Dirichlet–Multinomial elimination.
pub const KERNEL_CONJUGATE_DIRICHLET_MULTINOMIAL_MARGINAL: &str =
    "conjugate.dirichlet_multinomial_marginal";

/// Canonical reconstruction kernel for Pass 4 Dirichlet–Multinomial conditional redraw
/// `p[g] | θ, y ~ Dirichlet(α_g(θ) + ∑ y)`.
pub const KERNEL_CONJUGATE_DIRICHLET_MULTINOMIAL_RECONSTRUCT: &str =
    "conjugate.dirichlet_multinomial_reconstruct";

/// How observed data indexes into an eliminated Gaussian plate variable `alpha[plate_dim]`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ObsIndexSpec {
    /// Direct 1-to-1 indexing on the same plate: `observe y[g] ~ normal(alpha[g], sigma)`.
    DirectPlate,
    /// Many-to-one hierarchical indexing via a typed `IndexMap`:
    /// `observe y[i] ~ normal(alpha[index_map[i]], sigma)`.
    IndexedMap {
        /// Observation plate dimension (`Obs`).
        obs_dim: DimId,
        /// Validated `Index(plate_dim)[obs_dim]` data variable.
        index_map_var: VarId,
    },
}

impl ObsIndexSpec {
    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        match *self {
            Self::DirectPlate => enc.write_tag(0),
            Self::IndexedMap {
                obs_dim,
                index_map_var,
            } => {
                enc.write_tag(1);
                enc.write_u32(obs_dim.0);
                enc.write_u32(index_map_var.0);
            }
        }
    }
}

/// Witness payload for [`THEOREM_LOGQUAD_BLOCK_DIAG`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogQuadBlockDiagWitness {
    /// Eliminated latent Gaussian vector variable (`alpha[plate_dim]`).
    pub eliminated_var: VarId,
    /// Plate dimension over which `eliminated_var` is conditionally independent.
    pub plate_dim: DimId,
    /// Factor ID of the Gaussian prior `alpha[g] ~ normal(prior_mean, prior_sd)`.
    pub prior_factor_id: FactorId,
    /// Factor ID of the Gaussian observation likelihood `observe y[...] ~ normal(alpha[...], obs_sd)`.
    pub obs_factor_id: FactorId,
    /// Direct plate vs. hierarchical `IndexMap` indexing.
    pub obs_index: ObsIndexSpec,
    /// Prior mean expression `mu`.
    pub prior_mean: ExprId,
    /// Prior standard deviation expression `tau` (must be algebraically strictly positive).
    pub prior_sd: ExprId,
    /// Observed response data variable `y`.
    pub obs_var: VarId,
    /// Observation standard deviation expression `sigma` or `se[g]` (algebraically strictly positive).
    pub obs_sd: ExprId,
    /// Replacement marginal factor ID in the post-rewrite density.
    pub marginal_factor_id: FactorId,
    /// Flat word-array Tono certificate proving strict posterior precision
    /// (`1/tau^2 + n_g/sigma^2 > 0`).
    pub precision_tono_cert: Vec<i64>,
    /// Certified expression in `post.exprs` calling [`KERNEL_LOGQUAD_COND_PREC`].
    pub reconstruct_precision: ExprId,
    /// Certified expression in `post.exprs` calling [`KERNEL_LOGQUAD_COND_LINEAR`].
    pub reconstruct_linear: ExprId,
}

impl LogQuadBlockDiagWitness {
    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_u32(self.eliminated_var.0);
        enc.write_u32(self.plate_dim.0);
        enc.write_u32(self.prior_factor_id.0);
        enc.write_u32(self.obs_factor_id.0);
        self.obs_index.encode_canonical(enc);
        enc.write_u32(self.prior_mean.0);
        enc.write_u32(self.prior_sd.0);
        enc.write_u32(self.obs_var.0);
        enc.write_u32(self.obs_sd.0);
        enc.write_u32(self.marginal_factor_id.0);
        enc.write_slice(&self.precision_tono_cert, |e, &word| e.write_i64(word));
        enc.write_u32(self.reconstruct_precision.0);
        enc.write_u32(self.reconstruct_linear.0);
    }
}

/// Witness payload for [`THEOREM_NON_CENTER`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NonCenterWitness {
    /// Original centered hierarchical latent variable (`theta[plate_dim]`).
    pub centered_var: VarId,
    /// Fresh standardized latent variable (`z[plate_dim] ~ normal(0, 1)`).
    pub non_centered_var: VarId,
    /// Plate dimension over which `centered_var` is independent.
    pub plate_dim: DimId,
    /// Factor ID of the original centered prior `theta[g] ~ normal(loc, scale)`.
    pub prior_factor_id: FactorId,
    /// Factor ID of the replacement standardized prior `z[g] ~ normal(0, 1)`.
    pub std_prior_factor_id: FactorId,
    /// Location expression `mu`.
    pub loc: ExprId,
    /// Scale expression `sigma` (must be algebraically strictly positive).
    pub scale: ExprId,
}

impl NonCenterWitness {
    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_u32(self.centered_var.0);
        enc.write_u32(self.non_centered_var.0);
        enc.write_u32(self.plate_dim.0);
        enc.write_u32(self.prior_factor_id.0);
        enc.write_u32(self.std_prior_factor_id.0);
        enc.write_u32(self.loc.0);
        enc.write_u32(self.scale.0);
    }
}

/// Structural access pattern for one parameter argument of a Pass 3 HMM emission factor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum HmmEmissionArg {
    /// Constant scalar literal (`Literal::Real` or `Literal::Int`) in `pre.exprs`.
    Const(ExprId),
    /// Scalar parameter or data variable (`dims == []`), referenced directly.
    Scalar {
        /// Variable ID in `pre.state_vars` or `pre.data_vars`.
        var: VarId,
    },
    /// Per-state 1D parameter or data variable (`dims == [state_dim]`), indexed as `var[z[t]]`.
    PerState {
        /// Variable ID in `pre.state_vars` or `pre.data_vars`.
        var: VarId,
    },
    /// Per-state 2D vector parameter or data variable (`dims == [state_dim, event_dim]`),
    /// indexed along axis 0 as `var[z[t]]` (e.g. `Categorical` / `CategoricalLogit` emissions).
    PerStateVec {
        /// Variable ID in `pre.state_vars` or `pre.data_vars`.
        var: VarId,
        /// Event / vocabulary dimension (`event_dim`).
        event_dim: DimId,
    },
    /// Per-time 1D `Stage::Data` variable (`dims == [time_dim]`), indexed as `var[t]`
    /// (e.g. trial counts `n[t]` in `Binomial(n[t], p[z[t]])`).
    PerTimeData {
        /// Data variable ID in `pre.data_vars`.
        var: VarId,
    },
}

impl HmmEmissionArg {
    /// Returns the referenced variable ID, or `None` for constant literals.
    #[must_use]
    pub const fn var(&self) -> Option<VarId> {
        match *self {
            Self::Const(_) => None,
            Self::Scalar { var }
            | Self::PerState { var }
            | Self::PerStateVec { var, .. }
            | Self::PerTimeData { var } => Some(var),
        }
    }

    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        match *self {
            Self::Const(expr) => {
                enc.write_tag(0);
                enc.write_u32(expr.0);
            }
            Self::Scalar { var } => {
                enc.write_tag(1);
                enc.write_u32(var.0);
            }
            Self::PerState { var } => {
                enc.write_tag(2);
                enc.write_u32(var.0);
            }
            Self::PerStateVec { var, event_dim } => {
                enc.write_tag(3);
                enc.write_u32(var.0);
                enc.write_u32(event_dim.0);
            }
            Self::PerTimeData { var } => {
                enc.write_tag(4);
                enc.write_u32(var.0);
            }
        }
    }
}

/// Witness payload for [`THEOREM_HMM_MARGINAL`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HmmMarginalWitness {
    /// Eliminated 1D `Finite(state_dim)` latent state sequence (`z[time_dim]`).
    pub discrete_var: VarId,
    /// Ordered sequence dimension (`DimKind::Seq`).
    pub time_dim: DimId,
    /// Discrete state dimension.
    pub state_dim: DimId,
    /// Factor ID of the Markov transition factor `z[t] ~ categorical(select(...))`.
    pub transition_factor: FactorId,
    /// Factor ID of the observed emission factor `observe y[t] ~ family(args...)`.
    pub emission_factor: FactorId,
    /// Emission distribution family (`Normal`, `Poisson`, `Categorical`, `Bernoulli`, etc.).
    pub emission_family: DistFamily,
    /// Initial state distribution variable `pi: simplex[state_dim]`.
    pub init_probs_var: VarId,
    /// Transition matrix variable `trans: simplex[state_dim][state_dim]`.
    pub trans_var: VarId,
    /// Certified parameter arguments of `emission_factor`, in distribution arity order.
    pub emission_args: Vec<HmmEmissionArg>,
    /// Observed response data variable `y[time_dim]` in `data_vars`.
    pub obs_var: VarId,
    /// Optional scalar `Stage::Data` missingness indicator expression from `| mi(mask)`.
    pub missing_mask: Option<ExprId>,
    /// Replacement marginalized HMM likelihood factor ID in `post`.
    pub marginal_factor: FactorId,
}

impl HmmMarginalWitness {
    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_u32(self.discrete_var.0);
        enc.write_u32(self.time_dim.0);
        enc.write_u32(self.state_dim.0);
        enc.write_u32(self.transition_factor.0);
        enc.write_u32(self.emission_factor.0);
        enc.write_str(self.emission_family.as_str());
        enc.write_u32(self.init_probs_var.0);
        enc.write_u32(self.trans_var.0);
        enc.write_slice(&self.emission_args, |e, arg| arg.encode_canonical(e));
        enc.write_u32(self.obs_var.0);
        encode_opt_expr(enc, self.missing_mask);
        enc.write_u32(self.marginal_factor.0);
    }
}

fn encode_opt_var(enc: &mut CanonicalEncoder, opt: Option<VarId>) {
    match opt {
        None => enc.write_tag(0),
        Some(v) => {
            enc.write_tag(1);
            enc.write_u32(v.0);
        }
    }
}

fn encode_opt_expr(enc: &mut CanonicalEncoder, opt: Option<ExprId>) {
    match opt {
        None => enc.write_tag(0),
        Some(e) => {
            enc.write_tag(1);
            enc.write_u32(e.0);
        }
    }
}

/// Witness payload for [`THEOREM_LOGQUAD_BLOCK_DIAG_MV`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogQuadBlockDiagMvWitness {
    /// Eliminated 2D `Real[group_dim, feature_dim]` latent varying-slopes variable.
    pub eliminated_var: VarId,
    /// Group plate dimension (`Group`).
    pub group_dim: DimId,
    /// Feature dimension (`K`).
    pub feature_dim: DimId,
    /// Factor ID of the multivariate Gaussian prior `beta[g] ~ mv_normal_chol(mu, L_cov)`.
    pub prior_factor: FactorId,
    /// Factor ID of the observation factor `observe y[i] ~ normal(dot(X[i], beta[group[i]]), sigma)`.
    pub obs_factor: FactorId,
    /// Replacement marginal factor ID in the post-rewrite density.
    pub marginal_factor: FactorId,
    /// Prior mean vector variable `mu: real[feature_dim]`.
    pub prior_mu_var: VarId,
    /// Optional prior scale vector variable `tau: positive[feature_dim]`.
    pub prior_tau_var: Option<VarId>,
    /// Optional prior Cholesky correlation factor variable `l_omega: chol_corr[feature_dim]`.
    pub prior_chol_corr_var: Option<VarId>,
    /// Observation standard deviation variable `sigma: positive`.
    pub obs_sigma_var: VarId,
    /// Design matrix data variable `X: real[obs_dim, feature_dim]`.
    pub design_var: VarId,
    /// Group index map data variable `group: index[group_dim][obs_dim]`.
    pub group_map_var: VarId,
    /// Observed response data variable `y: real[obs_dim]`.
    pub obs_y_var: VarId,
    /// Certified expression in `post.exprs` calling [`KERNEL_LOGQUAD_MV_COND_PREC`].
    pub reconstruct_precision: ExprId,
    /// Certified expression in `post.exprs` calling [`KERNEL_LOGQUAD_MV_COND_LINEAR`].
    pub reconstruct_linear: ExprId,
}

impl LogQuadBlockDiagMvWitness {
    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_u32(self.eliminated_var.0);
        enc.write_u32(self.group_dim.0);
        enc.write_u32(self.feature_dim.0);
        enc.write_u32(self.prior_factor.0);
        enc.write_u32(self.obs_factor.0);
        enc.write_u32(self.marginal_factor.0);
        enc.write_u32(self.prior_mu_var.0);
        encode_opt_var(enc, self.prior_tau_var);
        encode_opt_var(enc, self.prior_chol_corr_var);
        enc.write_u32(self.obs_sigma_var.0);
        enc.write_u32(self.design_var.0);
        enc.write_u32(self.group_map_var.0);
        enc.write_u32(self.obs_y_var.0);
        enc.write_u32(self.reconstruct_precision.0);
        enc.write_u32(self.reconstruct_linear.0);
    }
}

/// One rewritten expression of an [`FpStabilizeWitness`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FpRewriteSite {
    /// Expression of the pre-rewrite density that matches the left-hand side of `rule`.
    pub old_expr: ExprId,
    /// Fresh expression of the post-rewrite density that matches the right-hand side of `rule`.
    pub new_expr: ExprId,
    /// Identity that relates the two.
    pub rule: FpRewriteRule,
}

/// Witness payload for [`THEOREM_FP_STABILIZE`].
///
/// Lists the rewritten expressions only. Their ancestors, which are copied to refer to the new
/// expressions, are recognized by the checker.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FpStabilizeWitness {
    /// Rewritten expressions, at most one entry per `old_expr`.
    pub sites: Vec<FpRewriteSite>,
}

impl FpStabilizeWitness {
    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_slice(&self.sites, |e, site| {
            e.write_u32(site.old_expr.0);
            e.write_u32(site.new_expr.0);
            site.rule.encode_canonical(e);
        });
    }
}

/// Witness payload for [`THEOREM_LOGQUAD_NC_BLOCK_DIAG`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogQuadNonCenteredBlockDiagWitness {
    /// Eliminated standardized latent variable (`z[plate_dim] ~ normal(0, 1)`).
    pub eliminated_var: VarId,
    /// Plate dimension over which `eliminated_var` is independent.
    pub plate_dim: DimId,
    /// Factor ID of the standard-normal prior `z[g] ~ normal(0, 1)`.
    pub prior_factor_id: FactorId,
    /// Factor ID of the Gaussian observation likelihood `observe y[...] ~ normal(mu + tau * z[...], obs_sd)`.
    pub obs_factor_id: FactorId,
    /// Direct plate vs. hierarchical `IndexMap` indexing.
    pub obs_index: ObsIndexSpec,
    /// Optional scalar location expression `mu` (`None` denotes implicit `0.0`).
    pub prior_mean: Option<ExprId>,
    /// Optional scalar scale expression `tau` (`None` denotes implicit `1.0`; any finite real allowed).
    pub prior_sd: Option<ExprId>,
    /// Observed response data variable `y`.
    pub obs_var: VarId,
    /// Observation standard deviation expression (`sigma`, `se[i]`, or `se[g[i]]`, strictly positive).
    pub obs_sd: ExprId,
    /// Dead deterministic variables depending on `eliminated_var` pruned from `post.deterministic_vars`.
    pub pruned_det_vars: Vec<VarId>,
    /// Replacement marginal factor ID in the post-rewrite density.
    pub marginal_factor_id: FactorId,
    /// Certified expression in `post.exprs` calling [`KERNEL_LOGQUAD_NC_COND_PREC`].
    pub reconstruct_precision: ExprId,
    /// Certified expression in `post.exprs` calling [`KERNEL_LOGQUAD_NC_COND_LINEAR`].
    pub reconstruct_linear: ExprId,
}

impl LogQuadNonCenteredBlockDiagWitness {
    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_u32(self.eliminated_var.0);
        enc.write_u32(self.plate_dim.0);
        enc.write_u32(self.prior_factor_id.0);
        enc.write_u32(self.obs_factor_id.0);
        self.obs_index.encode_canonical(enc);
        encode_opt_expr(enc, self.prior_mean);
        encode_opt_expr(enc, self.prior_sd);
        enc.write_u32(self.obs_var.0);
        enc.write_u32(self.obs_sd.0);
        enc.write_slice(&self.pruned_det_vars, |e, v| e.write_u32(v.0));
        enc.write_u32(self.marginal_factor_id.0);
        enc.write_u32(self.reconstruct_precision.0);
        enc.write_u32(self.reconstruct_linear.0);
    }
}

/// One standardized random-effect component inside [`LogQuadNonCenteredBlockDiagMvWitness`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NonCenteredMvTermWitness {
    /// Eliminated standardized latent variable (`z_r[group_dim] ~ normal(0, 1)`).
    pub eliminated_var: VarId,
    /// Factor ID of the standard-normal prior `z_r[g] ~ normal(0, 1)`.
    pub prior_factor_id: FactorId,
    /// Optional scalar location expression `mu_r` (`None` denotes implicit `0.0`).
    pub prior_mean: Option<ExprId>,
    /// Optional scalar scale expression `tau_r` (`None` denotes implicit `1.0`; any finite real allowed).
    pub prior_sd: Option<ExprId>,
    /// Optional per-observation covariate data variable `x_r: real[obs_dim]` (`None` denotes `1.0`).
    pub covariate_var: Option<VarId>,
}

impl NonCenteredMvTermWitness {
    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_u32(self.eliminated_var.0);
        enc.write_u32(self.prior_factor_id.0);
        encode_opt_expr(enc, self.prior_mean);
        encode_opt_expr(enc, self.prior_sd);
        encode_opt_var(enc, self.covariate_var);
    }
}

/// Witness payload for [`THEOREM_LOGQUAD_NC_BLOCK_DIAG_MV`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogQuadNonCenteredBlockDiagMvWitness {
    /// Coupled standardized group random-effect blocks (`K >= 2`), in additive term order.
    pub terms: Vec<NonCenteredMvTermWitness>,
    /// Shared group plate dimension (`Group`).
    pub group_dim: DimId,
    /// Factor ID of the shared Gaussian observation likelihood.
    pub obs_factor_id: FactorId,
    /// Direct plate vs. hierarchical `IndexMap` indexing shared by all terms.
    pub obs_index: ObsIndexSpec,
    /// Observed response data variable `y`.
    pub obs_var: VarId,
    /// Observation standard deviation expression (`sigma`, `se[i]`, or `se[g[i]]`, strictly positive).
    pub obs_sd: ExprId,
    /// Dead deterministic variables depending on eliminated vars pruned from `post.deterministic_vars`.
    pub pruned_det_vars: Vec<VarId>,
    /// Replacement marginal factor ID in the post-rewrite density.
    pub marginal_factor_id: FactorId,
    /// Certified expression in `post.exprs` calling [`KERNEL_LOGQUAD_NC_MV_COND_PREC`].
    pub reconstruct_precision: ExprId,
    /// Certified expression in `post.exprs` calling [`KERNEL_LOGQUAD_NC_MV_COND_LINEAR`].
    pub reconstruct_linear: ExprId,
}

impl LogQuadNonCenteredBlockDiagMvWitness {
    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_slice(&self.terms, |e, term| term.encode_canonical(e));
        enc.write_u32(self.group_dim.0);
        enc.write_u32(self.obs_factor_id.0);
        self.obs_index.encode_canonical(enc);
        enc.write_u32(self.obs_var.0);
        enc.write_u32(self.obs_sd.0);
        enc.write_slice(&self.pruned_det_vars, |e, v| e.write_u32(v.0));
        enc.write_u32(self.marginal_factor_id.0);
        enc.write_u32(self.reconstruct_precision.0);
        enc.write_u32(self.reconstruct_linear.0);
    }
}

/// How rows of `z: Real[feature_dim, group_dim]` map to per-group random effects
/// `r[:, g] = L_0 z[:, g]` inside [`LogQuadNonCentered2dBlockDiagWitness`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum NonCentered2dCoupling {
    /// Diagonal / uncorrelated scaling: each term scales row `z[row_idx]` by its own `sd_expr`.
    Uncorrelated,
    /// Correlated Cholesky scaling `L_0 = diag(sd_var) @ chol_var` (`feature_dim × feature_dim`).
    Correlated {
        /// Optional scale vector `sd: Real[feature_dim]` in `state_vars` or `data_vars`.
        sd_var: Option<VarId>,
        /// Optional Cholesky / factor matrix `L: Real[feature_dim, feature_dim]` in `state_vars` or `data_vars`.
        chol_var: Option<VarId>,
    },
}

impl NonCentered2dCoupling {
    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        match *self {
            Self::Uncorrelated => enc.write_tag(0),
            Self::Correlated { sd_var, chol_var } => {
                enc.write_tag(1);
                encode_opt_var(enc, sd_var);
                encode_opt_var(enc, chol_var);
            }
        }
    }
}

/// One additive random-effect term inside [`LogQuadNonCentered2dBlockDiagWitness`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NonCentered2dTermWitness {
    /// Constant 0-based feature index along `feature_dim`.
    pub row_idx: usize,
    /// For [`NonCentered2dCoupling::Uncorrelated`]: optional plate-free scalar scale expression
    /// (`None` denotes `1.0`). Always `None` for [`NonCentered2dCoupling::Correlated`].
    pub sd_expr: Option<ExprId>,
    /// Optional per-observation `Stage::Data` covariate `Z_k: Real[obs_dim]` (`None` denotes `1.0`).
    pub covariate_var: Option<VarId>,
    /// When `true`, the term is subtracted (`- r_k[idx] * Z_k[i]`).
    pub negate: bool,
}

impl NonCentered2dTermWitness {
    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_u64(self.row_idx as u64);
        encode_opt_expr(enc, self.sd_expr);
        encode_opt_var(enc, self.covariate_var);
        enc.write_tag(u8::from(self.negate));
    }
}

/// Witness payload for [`THEOREM_LOGQUAD_NC_2D_BLOCK_DIAG`] (`RULE_LOGQUAD_NC_2D_BLOCK_DIAG`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogQuadNonCentered2dBlockDiagWitness {
    /// Eliminated 2D standardized latent variable (`z: Real[feature_dim, group_dim]`).
    pub eliminated_var: VarId,
    /// Feature dimension `M_1` (axis 0 of `eliminated_var`).
    pub feature_dim: DimId,
    /// Group plate dimension `N_1` (axis 1 of `eliminated_var`).
    pub group_dim: DimId,
    /// Factor ID of the 2D standard-normal prior `z[m, g] ~ normal(0, 1)`.
    pub prior_factor_id: FactorId,
    /// Factor ID of the observed Normal likelihood.
    pub obs_factor_id: FactorId,
    /// Direct plate vs. hierarchical `IndexMap` indexing into `group_dim`.
    pub obs_index: ObsIndexSpec,
    /// Observed response data variable `Y: Real[obs_dim]`.
    pub obs_var: VarId,
    /// Optional fixed-effects offset expression `c_i(theta)` (`None` denotes `0.0`).
    pub base_offset: Option<ExprId>,
    /// Observation standard deviation expression (`sigma`, `se[i]`, etc., algebraically positive).
    pub obs_sd: ExprId,
    /// Optional `Stage::Data` missingness indicator expression from `DistModifier::Mi`.
    pub missing_mask: Option<ExprId>,
    /// Uncorrelated vs. Cholesky-correlated coupling across `feature_dim`.
    pub coupling: NonCentered2dCoupling,
    /// Certified additive random-effect terms (`>= 1`).
    pub terms: Vec<NonCentered2dTermWitness>,
    /// Dead deterministic variables depending on `eliminated_var` pruned from `post.deterministic_vars`.
    pub pruned_det_vars: Vec<VarId>,
    /// Replacement marginal factor ID in `post.factors`.
    pub marginal_factor_id: FactorId,
    /// Certified expression in `post.exprs` calling [`KERNEL_LOGQUAD_NC_2D_COND_PREC`].
    pub reconstruct_precision: ExprId,
    /// Certified expression in `post.exprs` calling [`KERNEL_LOGQUAD_NC_2D_COND_LINEAR`].
    pub reconstruct_linear: ExprId,
}

impl LogQuadNonCentered2dBlockDiagWitness {
    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_u32(self.eliminated_var.0);
        enc.write_u32(self.feature_dim.0);
        enc.write_u32(self.group_dim.0);
        enc.write_u32(self.prior_factor_id.0);
        enc.write_u32(self.obs_factor_id.0);
        self.obs_index.encode_canonical(enc);
        enc.write_u32(self.obs_var.0);
        encode_opt_expr(enc, self.base_offset);
        enc.write_u32(self.obs_sd.0);
        encode_opt_expr(enc, self.missing_mask);
        self.coupling.encode_canonical(enc);
        enc.write_slice(&self.terms, |e, term| term.encode_canonical(e));
        enc.write_slice(&self.pruned_det_vars, |e, v| e.write_u32(v.0));
        enc.write_u32(self.marginal_factor_id.0);
        enc.write_u32(self.reconstruct_precision.0);
        enc.write_u32(self.reconstruct_linear.0);
    }
}

/// One certified affine-Gaussian observation factor inside [`LogQuadMultiObsBlockDiagWitness`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MultiObsFactorWitness {
    /// Factor ID of the observed Normal likelihood.
    pub factor_id: FactorId,
    /// Direct plate vs. hierarchical `IndexMap` indexing into `eliminated_var`.
    pub obs_index: ObsIndexSpec,
    /// Observed response data variable `y_m` (`Real[obs_plate]` in `data_vars`).
    pub obs_var: VarId,
    /// Optional affine offset expression `c_{m,i}` (`None` denotes `0.0`).
    pub offset: Option<ExprId>,
    /// Optional affine slope magnitude expression `s_{m,i}` (`None` denotes `1.0`).
    pub slope: Option<ExprId>,
    /// When `true`, the effective affine slope is `-s_{m,i}` (for forms like `a - b * alpha[i]`).
    pub negate_slope: bool,
    /// Observation standard deviation expression `sigma_{m,i}` (algebraically strictly positive).
    pub obs_sd: ExprId,
    /// Optional `Stage::Data` missingness indicator expression from `DistModifier::Mi`.
    pub missing_mask: Option<ExprId>,
}

impl MultiObsFactorWitness {
    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_u32(self.factor_id.0);
        self.obs_index.encode_canonical(enc);
        enc.write_u32(self.obs_var.0);
        encode_opt_expr(enc, self.offset);
        encode_opt_expr(enc, self.slope);
        enc.write_tag(u8::from(self.negate_slope));
        enc.write_u32(self.obs_sd.0);
        encode_opt_expr(enc, self.missing_mask);
    }
}

/// Witness payload for [`THEOREM_LOGQUAD_MULTI_OBS_BLOCK_DIAG`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogQuadMultiObsBlockDiagWitness {
    /// Eliminated latent Gaussian vector variable (`alpha[plate_dim]`).
    pub eliminated_var: VarId,
    /// Plate dimension over which `eliminated_var` is conditionally independent.
    pub plate_dim: DimId,
    /// Factor ID of the Gaussian prior `alpha[g] ~ normal(prior_mean, prior_sd)`.
    pub prior_factor_id: FactorId,
    /// Prior mean expression `mu_g` (scalar or indexed over `plate_dim`, free of `eliminated_var`).
    pub prior_mean: ExprId,
    /// Prior standard deviation expression `tau_g` (algebraically strictly positive).
    pub prior_sd: ExprId,
    /// Optional `Stage::Data` missingness indicator expression on the latent prior factor
    /// (e.g. `Yl[i] ~ normal(mu[i], sigma) | mi(prior_only != 0)`). When `Some`, at least one
    /// observation factor must be an unmasked unit-slope `DirectPlate` factor guaranteeing
    /// strictly positive posterior precision `W_g > 0` even when the prior is masked.
    pub prior_missing_mask: Option<ExprId>,
    /// Certified affine-Gaussian observation factors (`>= 1` distinct factors).
    pub obs_factors: Vec<MultiObsFactorWitness>,
    /// Replacement marginal factor ID in the post-rewrite density.
    pub marginal_factor_id: FactorId,
    /// Certified expression in `post.exprs` calling [`KERNEL_LOGQUAD_MULTI_OBS_COND_PREC`].
    pub reconstruct_precision: ExprId,
    /// Certified expression in `post.exprs` calling [`KERNEL_LOGQUAD_MULTI_OBS_COND_LINEAR`].
    pub reconstruct_linear: ExprId,
}

impl LogQuadMultiObsBlockDiagWitness {
    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_u32(self.eliminated_var.0);
        enc.write_u32(self.plate_dim.0);
        enc.write_u32(self.prior_factor_id.0);
        enc.write_u32(self.prior_mean.0);
        enc.write_u32(self.prior_sd.0);
        encode_opt_expr(enc, self.prior_missing_mask);
        enc.write_slice(&self.obs_factors, |e, f| f.encode_canonical(e));
        enc.write_u32(self.marginal_factor_id.0);
        enc.write_u32(self.reconstruct_precision.0);
        enc.write_u32(self.reconstruct_linear.0);
    }
}

/// Witness payload for [`THEOREM_DENSE_GP_MARGINAL`] (`NumenomicsPPL.denseGp_sound`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DenseGpWitness {
    /// Eliminated unconstrained latent GP vector variable (`f: real[latent_dim]`).
    pub eliminated_var: VarId,
    /// Latent GP dimension `N` (`f: real[N]`, `y: real[N]`, `X: real[N]` or `real[N, D]`).
    pub latent_dim: DimId,
    /// Factor ID of the centered GP prior `f ~ mv_normal(prior_mean, prior_covariance)`.
    pub prior_factor_id: FactorId,
    /// Factor ID of the 1-to-1 scalar Gaussian likelihood `plate i in N { observe y[i] ~ normal(f[i], obs_sd) }`.
    pub obs_factor_id: FactorId,
    /// Prior mean expression `m(θ)` (scalar or `[N]`, free of `eliminated_var` and plates).
    pub prior_mean: ExprId,
    /// Prior covariance expression `K` in `pre.exprs`, resolving to `rbf(X, alpha, ell) + diag(jitter, N)`.
    pub prior_covariance: ExprId,
    /// `Stage::Data` input matrix/vector expression `X` (`real[N]` or `real[N, D]`).
    pub inputs_expr: ExprId,
    /// Scalar RBF amplitude expression `alpha` (algebraically positive, free of `eliminated_var` and plates).
    pub amplitude_expr: ExprId,
    /// Scalar RBF length-scale expression `ell` (algebraically positive, free of `eliminated_var` and plates).
    pub lengthscale_expr: ExprId,
    /// Strictly positive scalar `Stage::Data` jitter expression `j` added strictly outside `alpha^2`.
    pub jitter_expr: ExprId,
    /// Observed response data variable `y: real[N]` in `data_vars`.
    pub obs_var: VarId,
    /// Scalar observation noise standard deviation `sigma` (algebraically positive, free of `eliminated_var` and plates).
    pub obs_sd: ExprId,
    /// Replacement marginal factor ID in `post.factors`.
    pub marginal_factor_id: FactorId,
    /// Flat word-array Tono certificate proving `jitter > 0, ell > 0, sigma > 0 |- jitter + 1/ell^2 + 1/sigma^2 > 0`.
    pub positivity_tono_cert: Vec<i64>,
    /// Certified expression in `post.exprs` calling [`KERNEL_DENSE_GP_MATHERON`].
    pub reconstruct_matheron: ExprId,
}

impl DenseGpWitness {
    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_u32(self.eliminated_var.0);
        enc.write_u32(self.latent_dim.0);
        enc.write_u32(self.prior_factor_id.0);
        enc.write_u32(self.obs_factor_id.0);
        enc.write_u32(self.prior_mean.0);
        enc.write_u32(self.prior_covariance.0);
        enc.write_u32(self.inputs_expr.0);
        enc.write_u32(self.amplitude_expr.0);
        enc.write_u32(self.lengthscale_expr.0);
        enc.write_u32(self.jitter_expr.0);
        enc.write_u32(self.obs_var.0);
        enc.write_u32(self.obs_sd.0);
        enc.write_u32(self.marginal_factor_id.0);
        enc.write_slice(&self.positivity_tono_cert, |e, &word| e.write_i64(word));
        enc.write_u32(self.reconstruct_matheron.0);
    }
}

/// First-order linear-Gaussian Markov prior structure on a 1D `DimKind::Seq` plate:
/// `x[0] ~ normal(init_mean, prior_sd(0))` and
/// `x[t] ~ normal(step_drift(t) + (±step_coef(t)) * x[t - 1], prior_sd(t))` for `t >= 1`.
///
/// The lower-bidiagonal factor `B` (`B_{t,t} = 1`, `B_{t,t-1} = -(±step_coef(t))`) has
/// `det(B) = 1`, so `P(θ) = B^T diag(1 / prior_sd(t)^2) B` is unconditionally SPD for all
/// strictly positive `prior_sd(t) > 0` and all finite `step_coef(t)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DynamicBlockMarkovPrior {
    /// Initial mean expression at `t == 0` (free of all eliminated variables).
    pub init_mean: ExprId,
    /// Optional additive drift expression for `t >= 1` (free of all eliminated variables).
    pub step_drift: Option<ExprId>,
    /// Optional lag-1 AR(1) coefficient multiplying `x[t - 1]` (`None` denotes unit `1.0`).
    pub step_coef: Option<ExprId>,
    /// When `true`, the lag-1 term enters with a minus sign (`-(step_coef) * x[t - 1]`).
    pub negate_coef: bool,
    /// Optional distinct initial standard deviation at `t == 0` (when `None`, `prior_sd` is used
    /// at both `t == 0` and `t >= 1`).
    #[serde(default)]
    pub init_sd: Option<ExprId>,
    /// Optional separate unplated `t == 0` prior factor (e.g. `x[0] ~ normal(mu0, sd0)` or
    /// `potential += normal_lpdf(x[0], mu0, sd0)`) paired with a plated `t > 0` transition factor.
    #[serde(default)]
    pub init_factor_id: Option<FactorId>,
    /// Optional zero-valued `PotentialRole::FlatPrior { target }` marker emitted by `x ~ flat()`.
    #[serde(default)]
    pub flat_prior_factor_id: Option<FactorId>,
}

impl DynamicBlockMarkovPrior {
    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_u32(self.init_mean.0);
        match self.step_drift {
            None => enc.write_tag(0),
            Some(e) => {
                enc.write_tag(1);
                enc.write_u32(e.0);
            }
        }
        match self.step_coef {
            None => enc.write_tag(0),
            Some(e) => {
                enc.write_tag(1);
                enc.write_u32(e.0);
            }
        }
        enc.write_tag(u8::from(self.negate_coef));
        match self.init_sd {
            None => enc.write_tag(0),
            Some(e) => {
                enc.write_tag(1);
                enc.write_u32(e.0);
            }
        }
        match self.init_factor_id {
            None => enc.write_tag(0),
            Some(f) => {
                enc.write_tag(1);
                enc.write_u32(f.0);
            }
        }
        match self.flat_prior_factor_id {
            None => enc.write_tag(0),
            Some(f) => {
                enc.write_tag(1);
                enc.write_u32(f.0);
            }
        }
    }
}

/// One eliminated Gaussian latent variable inside a [`DynamicBlockWitness`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DynamicBlockVarWitness {
    /// Eliminated unconstrained real state variable (`Real` or `Real[plate_dim]`).
    pub var_id: VarId,
    /// Optional 1D plate dimension (`None` for a scalar latent).
    pub plate_dim: Option<DimId>,
    /// Factor ID of the unmodified Gaussian prior `x ~ normal(prior_mean, prior_sd)`.
    pub prior_factor_id: FactorId,
    /// Prior mean expression (free of all eliminated variables unless `markov_prior` is `Some`).
    pub prior_mean: ExprId,
    /// Prior standard deviation expression (free of all eliminated variables, strictly positive).
    pub prior_sd: ExprId,
    /// `true` iff prior is `normal(0, 1)` (`scaledDesign_precision` applies with `P = I`).
    pub is_non_centered: bool,
    /// Optional first-order linear-Gaussian Markov prior on a `DimKind::Seq` plate
    /// (tridiagonal precision `P(θ) = B^T W(θ) B`).
    #[serde(default)]
    pub markov_prior: Option<DynamicBlockMarkovPrior>,
}

impl DynamicBlockVarWitness {
    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_u32(self.var_id.0);
        match self.plate_dim {
            None => enc.write_tag(0),
            Some(d) => {
                enc.write_tag(1);
                enc.write_u32(d.0);
            }
        }
        enc.write_u32(self.prior_factor_id.0);
        enc.write_u32(self.prior_mean.0);
        enc.write_u32(self.prior_sd.0);
        enc.write_tag(u8::from(self.is_non_centered));
        match &self.markov_prior {
            None => enc.write_tag(0),
            Some(mp) => {
                enc.write_tag(1);
                mp.encode_canonical(enc);
            }
        }
    }
}

/// How a linear term inside a [`DynamicBlockObsWitness`] accesses an eliminated variable.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DynamicBlockTermAccess {
    /// Scalar eliminated variable (`plate_dim == None`).
    Scalar,
    /// Direct 1-to-1 plate gather `x[i]` on the observation's plate.
    DirectPlate,
    /// Hierarchical many-to-one gather `x[index_map[i]]`.
    IndexedMap {
        /// Validated `Index(plate_dim)[obs_dim]` data variable.
        index_map_var: VarId,
    },
    /// Matrix-vector row inner product `dot(X[i], s * x)` or `(X @ (s * x))[i]` where
    /// `X: real[obs_dim, plate_dim]` is a data matrix and optional `per_coord_scale` is a
    /// `[plate_dim]` vector expression free of all eliminated variables.
    MatVecDot {
        /// `Stage::Data` design matrix variable `X: real[obs_dim, plate_dim]`.
        design_var: VarId,
        /// Optional per-coordinate dynamic scale vector `s(θ)` of shape `[plate_dim]`.
        per_coord_scale: Option<ExprId>,
    },
}

impl DynamicBlockTermAccess {
    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        match *self {
            Self::Scalar => enc.write_tag(0),
            Self::DirectPlate => enc.write_tag(1),
            Self::IndexedMap { index_map_var } => {
                enc.write_tag(2);
                enc.write_u32(index_map_var.0);
            }
            Self::MatVecDot {
                design_var,
                per_coord_scale,
            } => {
                enc.write_tag(3);
                enc.write_u32(design_var.0);
                match per_coord_scale {
                    None => enc.write_tag(0),
                    Some(e) => {
                        enc.write_tag(1);
                        enc.write_u32(e.0);
                    }
                }
            }
        }
    }
}

/// One additive linear term `±scale(θ) * access(x_k)` in a dynamic Gaussian observation mean.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DynamicBlockLinearTermWitness {
    /// Index into [`DynamicBlockWitness::eliminated_vars`].
    pub var_idx: usize,
    /// Access pattern into that eliminated variable.
    pub access: DynamicBlockTermAccess,
    /// Optional scalar or per-observation dynamic multiplier expression (free of all eliminated vars).
    pub scale: Option<ExprId>,
    /// When `true`, term enters with a minus sign.
    pub negate: bool,
}

impl DynamicBlockLinearTermWitness {
    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_u64(self.var_idx as u64);
        self.access.encode_canonical(enc);
        match self.scale {
            None => enc.write_tag(0),
            Some(e) => {
                enc.write_tag(1);
                enc.write_u32(e.0);
            }
        }
        enc.write_tag(u8::from(self.negate));
    }
}

/// One Gaussian observation factor absorbed into a [`DynamicBlockWitness`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DynamicBlockObsWitness {
    /// Factor ID of the `Observed Normal` likelihood in `pre` (unmodified or single `Stage::Data`
    /// `DistModifier::Mi { is_missing }`).
    pub factor_id: FactorId,
    /// Optional observation plate dimension (`None` for a scalar observation).
    pub obs_dim: Option<DimId>,
    /// Observed response data variable `y` in `pre.data_vars`.
    pub obs_var: VarId,
    /// Observation standard deviation expression `sigma(θ)` (free of all eliminated vars, strictly positive).
    pub obs_sd: ExprId,
    /// Optional additive offset expression `c(θ)` (free of all eliminated vars).
    pub offset: Option<ExprId>,
    /// Additive linear terms in the eliminated variables (`>= 1`).
    pub terms: Vec<DynamicBlockLinearTermWitness>,
    /// Optional `Stage::Data` missingness indicator expression from `DistModifier::Mi`.
    #[serde(default)]
    pub missing_mask: Option<ExprId>,
}

impl DynamicBlockObsWitness {
    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_u32(self.factor_id.0);
        match self.obs_dim {
            None => enc.write_tag(0),
            Some(d) => {
                enc.write_tag(1);
                enc.write_u32(d.0);
            }
        }
        enc.write_u32(self.obs_var.0);
        enc.write_u32(self.obs_sd.0);
        match self.offset {
            None => enc.write_tag(0),
            Some(e) => {
                enc.write_tag(1);
                enc.write_u32(e.0);
            }
        }
        enc.write_slice(&self.terms, |e, t| t.encode_canonical(e));
        match self.missing_mask {
            None => enc.write_tag(0),
            Some(m) => {
                enc.write_tag(1);
                enc.write_u32(m.0);
            }
        }
    }
}

/// Witness payload for [`THEOREM_DYNAMIC_BLOCK_MARGINAL`] (`DynamicBlock.lean` +
/// `TakahashiSelectedInverse.lean`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DynamicBlockWitness {
    /// Eliminated conditionally Gaussian latent variables (`>= 1`).
    pub eliminated_vars: Vec<DynamicBlockVarWitness>,
    /// Absorbed Gaussian observation factors (`>= 1`).
    pub obs_factors: Vec<DynamicBlockObsWitness>,
    /// Deterministic variables depending solely on `eliminated_vars` pruned from `post`.
    pub pruned_det_vars: Vec<VarId>,
    /// Replacement marginal potential factor ID in `post.factors`.
    pub marginal_factor_id: FactorId,
    /// Certified expression in `post.exprs` calling [`KERNEL_DYNAMIC_BLOCK_RECONSTRUCT`].
    pub reconstruct_expr: ExprId,
}

impl DynamicBlockWitness {
    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_slice(&self.eliminated_vars, |e, v| v.encode_canonical(e));
        enc.write_slice(&self.obs_factors, |e, o| o.encode_canonical(e));
        enc.write_slice(&self.pruned_det_vars, |e, v| e.write_u32(v.0));
        enc.write_u32(self.marginal_factor_id.0);
        enc.write_u32(self.reconstruct_expr.0);
    }
}

/// Witness payload for [`THEOREM_THIN_QR`] (`NumenomicsPPL.thinQR_soundRewrite`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThinQrWitness {
    /// Original unconstrained regression coefficient vector `beta: real[pred_dim]`.
    pub beta_var: VarId,
    /// Fresh orthogonalized parameter vector `theta: real[pred_dim]` (`theta = R_ast beta`).
    pub theta_var: VarId,
    /// `Stage::Data` design matrix variable (`data_vars` or parameter-free `deterministic_vars`),
    /// shaped `[obs_dim, pred_dim]` when `!transposed` or `[pred_dim, obs_dim]` when `transposed`.
    pub design_var: VarId,
    /// Observation row dimension `N` (`N >= 2`).
    pub obs_dim: DimId,
    /// Predictor column dimension `P` (`P >= 2`, `N >= P`).
    pub pred_dim: DimId,
    /// `true` iff `design_var` is stored transposed as `[pred_dim, obs_dim]` (e.g. centered
    /// `brms` `Xc` matrices built column-by-column via `scan_all`), so the effective `N x P`
    /// design matrix is `transpose(design_var)`.
    #[serde(default)]
    pub transposed: bool,
    /// Certified expression `thin_qr.q_ast(X_eff)` in `post.exprs`.
    pub q_ast_expr: ExprId,
    /// Certified expression `thin_qr.r_ast_inv(X_eff)` in `post.exprs`.
    pub r_ast_inv_expr: ExprId,
    /// Fresh Jacobian potential factor ID `Potential(thin_qr.log_abs_det_inv(X_eff))` in `post.factors`.
    pub jacobian_factor_id: FactorId,
    /// Rewritten linear-predictor `(pre_expr, post_expr)` pairs (`X_eff @ beta -> Q_ast @ theta`).
    pub rewritten_sites: Vec<(ExprId, ExprId)>,
}

impl ThinQrWitness {
    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_u32(self.beta_var.0);
        enc.write_u32(self.theta_var.0);
        enc.write_u32(self.design_var.0);
        enc.write_u32(self.obs_dim.0);
        enc.write_u32(self.pred_dim.0);
        enc.write_tag(u8::from(self.transposed));
        enc.write_u32(self.q_ast_expr.0);
        enc.write_u32(self.r_ast_inv_expr.0);
        enc.write_u32(self.jacobian_factor_id.0);
        enc.write_slice(&self.rewritten_sites, |e, &(pre_e, post_e)| {
            e.write_u32(pre_e.0);
            e.write_u32(post_e.0);
        });
    }
}

/// Witness payload for [`THEOREM_HELMERT_COLLAPSE`]
/// (`NumenomicsPPL.helmert_interceptMean_collapse_fiberwise`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HelmertCollapseWitness {
    /// Original global intercept variable `mu: real ~ normal(mu_0, tau_0)`.
    pub intercept_var: VarId,
    /// Original group vector variable `u: real[plate_dim] ~ normal(0, sigma)`.
    pub group_var: VarId,
    /// Group plate dimension (`K = G + 1 >= 2`).
    pub plate_dim: DimId,
    /// Fresh effective intercept variable `mu_eff = mu + m`.
    pub mu_eff_var: VarId,
    /// Fresh zero-sum Helmert variable `u_zs: zero_sum[plate_dim] = H v`.
    pub u_zs_var: VarId,
    /// Original Gaussian prior factor on `mu`.
    pub intercept_prior_factor: FactorId,
    /// Original zero-mean Gaussian prior factor on `u`.
    pub group_prior_factor: FactorId,
    /// Prior mean `mu_0` of `mu`.
    pub mu_0: ExprId,
    /// Prior standard deviation `tau_0` of `mu`.
    pub tau_0: ExprId,
    /// Group prior standard deviation `sigma` of `u`.
    pub sigma: ExprId,
    /// Fresh replacement joint collapsed prior factor in `post.factors`.
    pub collapsed_prior_factor: FactorId,
    /// If `true`, `u_zs` is non-centered (`u_zs_scaled = sigma * u_zs`, `u_zs ~ N_G(0, I)`),
    /// eliminating Neal's funnel when `sigma` is a random hierarchical scale parameter.
    pub non_centered_zs: bool,
}

impl HelmertCollapseWitness {
    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_u32(self.intercept_var.0);
        enc.write_u32(self.group_var.0);
        enc.write_u32(self.plate_dim.0);
        enc.write_u32(self.mu_eff_var.0);
        enc.write_u32(self.u_zs_var.0);
        enc.write_u32(self.intercept_prior_factor.0);
        enc.write_u32(self.group_prior_factor.0);
        enc.write_u32(self.mu_0.0);
        enc.write_u32(self.tau_0.0);
        enc.write_u32(self.sigma.0);
        enc.write_u32(self.collapsed_prior_factor.0);
        enc.write_tag(u8::from(self.non_centered_zs));
    }
}

/// Witness payload for [`THEOREM_HELMERT_ZERO_MEAN`]
/// (`NumenomicsPPL.helmert_isoGaussian_factorization`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HelmertZeroMeanWitness {
    /// Original group vector variable `u: real[plate_dim] ~ normal(0, sigma)`.
    pub group_var: VarId,
    /// Group plate dimension (`K = G + 1 >= 2`).
    pub plate_dim: DimId,
    /// Fresh zero-sum Helmert variable `u_zs: zero_sum[plate_dim] = H v`.
    pub u_zs_var: VarId,
    /// Original zero-mean Gaussian prior factor on `u`.
    pub group_prior_factor: FactorId,
    /// Group prior standard deviation `sigma` of `u`.
    pub sigma: ExprId,
    /// Fresh replacement zero-mean Helmert prior factor in `post.factors`.
    pub collapsed_prior_factor: FactorId,
    /// If `true`, `u_zs` is non-centered (`u - mean(u) -> sigma * u_zs`, `u_zs ~ N_G(0, I)`).
    pub non_centered_zs: bool,
}

impl HelmertZeroMeanWitness {
    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_u32(self.group_var.0);
        enc.write_u32(self.plate_dim.0);
        enc.write_u32(self.u_zs_var.0);
        enc.write_u32(self.group_prior_factor.0);
        enc.write_u32(self.sigma.0);
        enc.write_u32(self.collapsed_prior_factor.0);
        enc.write_tag(u8::from(self.non_centered_zs));
    }
}

/// Witness payload for [`THEOREM_PARTIAL_CENTER`]
/// (`NumenomicsPPL.partialCenter_hierarchical_sound`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PartialCenterWitness {
    /// Original centered (or non-centered `z`) hierarchical latent variable.
    pub centered_var: VarId,
    /// Fresh partially centered latent variable `zeta`.
    pub partial_var: VarId,
    /// Plate dimension `G` over which `centered_var` is independent.
    pub plate_dim: DimId,
    /// Factor ID of the original prior (`theta[g] ~ normal(loc, scale)` or `z ~ normal(0, 1)`).
    pub prior_factor_id: FactorId,
    /// Factor ID of the replacement partial-centering prior potential in `post.factors`.
    pub partial_prior_factor_id: FactorId,
    /// Location expression `mu` in `pre.exprs` (`0.0` when `from_non_centered == true`).
    pub loc: ExprId,
    /// Scale expression `sigma` in `pre.exprs` (algebraically strictly positive).
    pub scale: ExprId,
    /// Bit-exact per-group centering exponents `alpha_g in [0, 1]` (length 1 for uniform or `G`).
    pub alpha_bits: Vec<u64>,
    /// When `true`, `pre` starts from non-centered `z ~ normal(0, 1)` (with `r = scale * z`),
    /// so `z[g] = scale^{-(1 - alpha_g)} * zeta[g]` with log-Jacobian `-sum_g (1 - alpha_g) ln(scale)`
    /// and `r[g] = scale^{alpha_g} * zeta[g]`. When `false`, `pre` starts from centered
    /// `theta ~ normal(loc, scale)`.
    #[serde(default)]
    pub from_non_centered: bool,
    /// Optional leading unit dimension `M_1` (must equal `1` at bind time) for 2D `brms`
    /// non-centered latents `z_1[M_1, N_1]`. Must be `None` when `from_non_centered == false`.
    #[serde(default)]
    pub unit_leading_dim: Option<DimId>,
    /// Optional deterministic scaled random-effect variable `r_1_1 = scale * z` (or `scale * z[0]`)
    /// in `pre.deterministic_vars` algebraically simplified in `post` to
    /// `partial_center.fwd(0, scale, partial_var([0]), alpha...)`. Must be `None` when
    /// `from_non_centered == false`.
    #[serde(default)]
    pub scaled_det_var: Option<VarId>,
}

impl PartialCenterWitness {
    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_u32(self.centered_var.0);
        enc.write_u32(self.partial_var.0);
        enc.write_u32(self.plate_dim.0);
        enc.write_u32(self.prior_factor_id.0);
        enc.write_u32(self.partial_prior_factor_id.0);
        enc.write_u32(self.loc.0);
        enc.write_u32(self.scale.0);
        enc.write_slice(&self.alpha_bits, |e, &b| e.write_u64(b));
        enc.write_tag(u8::from(self.from_non_centered));
        match self.unit_leading_dim {
            None => enc.write_tag(0),
            Some(d) => {
                enc.write_tag(1);
                enc.write_u32(d.0);
            }
        }
        match self.scaled_det_var {
            None => enc.write_tag(0),
            Some(v) => {
                enc.write_tag(1);
                enc.write_u32(v.0);
            }
        }
    }
}

/// Witness payload for [`THEOREM_KRONECKER_GP_MARGINAL`] (`KroneckerGpV010.lean`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KroneckerGpWitness {
    /// Eliminated latent 2D GP variable `f: real[dim1, dim2]` (`None` for direct marginalized `y`).
    pub eliminated_var: Option<VarId>,
    /// First grid axis dimension `N1`.
    pub dim1: DimId,
    /// Second grid axis dimension `N2`.
    pub dim2: DimId,
    /// Prior factor ID (`Some` iff `eliminated_var.is_some()`).
    pub prior_factor_id: Option<FactorId>,
    /// Observation factor ID in `pre.factors`.
    pub obs_factor_id: FactorId,
    /// Prior mean expression `m` (scalar or `[dim1, dim2]`).
    pub prior_mean: ExprId,
    /// First axis PSD kernel family (`Rbf`, `Matern32`, `Matern52`, `OrnsteinUhlenbeck`, or 1D `Periodic`).
    pub kernel1: numenomics_model::GpKernel,
    /// First axis `Stage::Data` inputs (`Real[dim1]` or `Real[dim1, D1]`; strictly 1D for `Periodic`).
    pub inputs1: ExprId,
    /// First axis hyperparameter expressions (`[alpha1, ell1]` or `[alpha1, ell1, period1]`).
    pub params1: Vec<ExprId>,
    /// Optional first axis `Stage::Data` positive scalar jitter `j1`.
    pub jitter1: Option<ExprId>,
    /// Second axis PSD kernel family (`Rbf`, `Matern32`, `Matern52`, `OrnsteinUhlenbeck`, or 1D `Periodic`).
    pub kernel2: numenomics_model::GpKernel,
    /// Second axis `Stage::Data` inputs (`Real[dim2]` or `Real[dim2, D2]`; strictly 1D for `Periodic`).
    pub inputs2: ExprId,
    /// Second axis hyperparameter expressions (`[alpha2, ell2]` or `[alpha2, ell2, period2]`).
    pub params2: Vec<ExprId>,
    /// Optional second axis `Stage::Data` positive scalar jitter `j2`.
    pub jitter2: Option<ExprId>,
    /// Observed response variable `y: real[dim1, dim2]` in `pre.data_vars`.
    pub obs_var: VarId,
    /// Observation noise scale `sigma` (algebraically positive scalar).
    pub obs_sd: ExprId,
    /// Replacement marginal potential factor ID in `post.factors`.
    pub marginal_factor_id: FactorId,
    /// Optional certified expression in `post.exprs` calling [`KERNEL_KRONECKER_GP_RECONSTRUCT`].
    pub reconstruct_expr: Option<ExprId>,
}

impl KroneckerGpWitness {
    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        match self.eliminated_var {
            None => enc.write_tag(0),
            Some(v) => {
                enc.write_tag(1);
                enc.write_u32(v.0);
            }
        }
        enc.write_u32(self.dim1.0);
        enc.write_u32(self.dim2.0);
        match self.prior_factor_id {
            None => enc.write_tag(0),
            Some(f) => {
                enc.write_tag(1);
                enc.write_u32(f.0);
            }
        }
        enc.write_u32(self.obs_factor_id.0);
        enc.write_u32(self.prior_mean.0);
        enc.write_tag(gp_kernel_tag(self.kernel1));
        enc.write_u32(self.inputs1.0);
        enc.write_slice(&self.params1, |e, &p| e.write_u32(p.0));
        match self.jitter1 {
            None => enc.write_tag(0),
            Some(j) => {
                enc.write_tag(1);
                enc.write_u32(j.0);
            }
        }
        enc.write_tag(gp_kernel_tag(self.kernel2));
        enc.write_u32(self.inputs2.0);
        enc.write_slice(&self.params2, |e, &p| e.write_u32(p.0));
        match self.jitter2 {
            None => enc.write_tag(0),
            Some(j) => {
                enc.write_tag(1);
                enc.write_u32(j.0);
            }
        }
        enc.write_u32(self.obs_var.0);
        enc.write_u32(self.obs_sd.0);
        enc.write_u32(self.marginal_factor_id.0);
        match self.reconstruct_expr {
            None => enc.write_tag(0),
            Some(e_id) => {
                enc.write_tag(1);
                enc.write_u32(e_id.0);
            }
        }
    }
}

const fn gp_kernel_tag(k: numenomics_model::GpKernel) -> u8 {
    match k {
        numenomics_model::GpKernel::Rbf => 0,
        numenomics_model::GpKernel::Matern32 => 1,
        numenomics_model::GpKernel::Matern52 => 2,
        numenomics_model::GpKernel::Linear => 3,
        numenomics_model::GpKernel::WhiteNoise => 4,
        numenomics_model::GpKernel::OrnsteinUhlenbeck => 5,
        numenomics_model::GpKernel::Periodic => 6,
    }
}

/// Non-Gaussian conjugate pair family certified by `NumenomicsPPL.V010StructuralPasses`
/// (`pudding@8c71b251`, Section 1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConjugateFamily {
    /// `p ~ Beta(α, β)`, `y ~ Binomial(n, p)` → exact `BetaBinomial` marginal + `Beta` redraw.
    BetaBinomial,
    /// `λ ~ Gamma(α, β)`, `y_i ~ Poisson(e_i * λ)` → exact `NegBin` marginal + `Gamma` redraw.
    GammaPoisson,
    /// `p ~ Dirichlet(α)`, `y ~ Multinomial(p)` → exact `DirichletMultinomial` marginal + `Dirichlet` redraw.
    DirichletMultinomial,
}

/// Proof-receipt scope distinguishing 1-for-1 Lean-proved fiberwise soundness from a verified
/// Lean 4 algebraic identity composed with an explicit trusted aggregation/lifting step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConjugateProofScope {
    /// Proved 1-for-1 as a `FiberwiseSoundRewrite` in `pudding@8c71b251`
    /// (`betaBinom_plate_fiberwise_sound` for 1 Binomial obs per independent Beta coordinate, or
    /// `gammaPoisson_prod_fiberwise_sound` for scalar `λ` Gamma–Poisson with `plate_dim.is_none()`).
    FiberwiseProved,
    /// Backed by a verified Lean 4 theorem in `pudding@8c71b251` plus an explicit trusted
    /// composition step (multi-observation Binomial product-of-choose-constants aggregation,
    /// plated Gamma–Poisson independent-coordinate lifting, or Dirichlet–Multinomial simplex
    /// fiberwise kernel normalization / plate lifting).
    AlgebraicIdentityWithTrustedComposition,
}

impl ConjugateFamily {
    /// Canonical Pass 4 rule ID for this conjugate family.
    #[must_use]
    pub const fn rule_id(self) -> &'static str {
        match self {
            Self::BetaBinomial => RULE_CONJUGATE_BETA_BINOMIAL,
            Self::GammaPoisson => RULE_CONJUGATE_GAMMA_POISSON,
            Self::DirichletMultinomial => RULE_CONJUGATE_DIRICHLET_MULTINOMIAL,
        }
    }

    /// Underlying Lean 4 theorem name in `pudding@8c71b251` (`V010StructuralPasses.lean`).
    ///
    /// Callers sealing or verifying a certificate MUST use
    /// [`NonGaussianConjugateWitness::expected_theorem`] rather than this base name so that
    /// multi-observation Beta–Binomial and Dirichlet–Multinomial receipts include their explicit
    /// trusted composition scope tag.
    #[must_use]
    pub const fn lean_base_theorem(self) -> &'static str {
        match self {
            Self::BetaBinomial => THEOREM_CONJUGATE_BETA_BINOMIAL,
            Self::GammaPoisson => THEOREM_CONJUGATE_GAMMA_POISSON,
            Self::DirichletMultinomial => THEOREM_CONJUGATE_DIRICHLET_MULTINOMIAL_IDENTITY,
        }
    }

    /// Canonical marginal potential kernel name.
    #[must_use]
    pub const fn marginal_kernel(self) -> &'static str {
        match self {
            Self::BetaBinomial => KERNEL_CONJUGATE_BETA_BINOMIAL_MARGINAL,
            Self::GammaPoisson => KERNEL_CONJUGATE_GAMMA_POISSON_MARGINAL,
            Self::DirichletMultinomial => KERNEL_CONJUGATE_DIRICHLET_MULTINOMIAL_MARGINAL,
        }
    }

    /// Canonical conditional reconstruction kernel name.
    #[must_use]
    pub const fn reconstruct_kernel(self) -> &'static str {
        match self {
            Self::BetaBinomial => KERNEL_CONJUGATE_BETA_BINOMIAL_RECONSTRUCT,
            Self::GammaPoisson => KERNEL_CONJUGATE_GAMMA_POISSON_RECONSTRUCT,
            Self::DirichletMultinomial => KERNEL_CONJUGATE_DIRICHLET_MULTINOMIAL_RECONSTRUCT,
        }
    }

    /// Posterior conditional distribution family for fiberwise redraw.
    #[must_use]
    pub const fn posterior_dist(self) -> DistFamily {
        match self {
            Self::BetaBinomial => DistFamily::Beta,
            Self::GammaPoisson => DistFamily::Gamma,
            Self::DirichletMultinomial => DistFamily::Dirichlet,
        }
    }

    pub(crate) fn encode_canonical(self, enc: &mut CanonicalEncoder) {
        match self {
            Self::BetaBinomial => enc.write_tag(0),
            Self::GammaPoisson => enc.write_tag(1),
            Self::DirichletMultinomial => enc.write_tag(2),
        }
    }
}

/// How an observed conjugate likelihood factor indexes into the eliminated latent variable.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConjugateObsAccess {
    /// Unplated latent accessed directly (`p` or `λ`), under either a single unplated observation
    /// (`obs_dim: None`) or a plated observation (`obs_dim: Some(d)`) whose items all share the
    /// single latent (e.g. `k`-observation `gammaPoisson_prod_fiberwise_sound`).
    Shared {
        /// Optional observation plate dimension.
        obs_dim: Option<DimId>,
    },
    /// Direct 1-to-1 plated access `p[g]` on the latent variable's own `plate_dim`.
    DirectPlate,
    /// Hierarchical many-to-one access `p[index_map[i]]` via a validated `Index(plate_dim)[obs_dim]`
    /// `Stage::Data` variable.
    IndexedMap {
        /// Observation plate dimension.
        obs_dim: DimId,
        /// Validated `Index(plate_dim)[obs_dim]` data variable.
        index_map_var: VarId,
    },
    /// Single-column unit design projection `(zeros(N) +) X @ b` (or `X[i] @ b` / `b @ X[i]`)
    /// where `plate_dim` (`K`) resolves to `1` and every entry of `Stage::Data` matrix
    /// `design_var` equals `1.0` at bind time, so `(X @ b)[i] == b[0]` for all `i in obs_dim`.
    UnitDesignCol {
        /// Observation plate dimension `N`.
        obs_dim: DimId,
        /// Validated `Stage::Data` 2D design matrix variable `X`.
        design_var: VarId,
        /// `false` for `[obs_dim, plate_dim]`; `true` for transposed `[plate_dim, obs_dim]`.
        transposed: bool,
    },
}

impl ConjugateObsAccess {
    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        match *self {
            Self::Shared { obs_dim } => {
                enc.write_tag(0);
                match obs_dim {
                    None => enc.write_tag(0),
                    Some(d) => {
                        enc.write_tag(1);
                        enc.write_u32(d.0);
                    }
                }
            }
            Self::DirectPlate => enc.write_tag(1),
            Self::IndexedMap {
                obs_dim,
                index_map_var,
            } => {
                enc.write_tag(2);
                enc.write_u32(obs_dim.0);
                enc.write_u32(index_map_var.0);
            }
            Self::UnitDesignCol {
                obs_dim,
                design_var,
                transposed,
            } => {
                enc.write_tag(3);
                enc.write_u32(obs_dim.0);
                enc.write_u32(design_var.0);
                enc.write_tag(u8::from(transposed));
            }
        }
    }
}

/// One absorbed conjugate observation factor inside [`NonGaussianConjugateWitness`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConjugateObsWitness {
    /// Factor ID of the `Observed` likelihood in `pre`.
    pub factor_id: FactorId,
    /// Access pattern into the eliminated latent variable.
    pub access: ConjugateObsAccess,
    /// Observed count data variable `y` (`Stage::Data` in `pre.data_vars`).
    pub obs_var: VarId,
    /// For `BetaBinomial`: trial-count expression `n` (`Stage::Data`/`Static`).
    /// For `GammaPoisson`: optional non-negative exposure expression `e` (`None` denotes `1.0`).
    /// For `DirichletMultinomial`: `None`.
    pub aux_expr: Option<ExprId>,
    /// Optional `Stage::Data` missingness indicator expression from `DistModifier::Mi`.
    #[serde(default)]
    pub missing_mask: Option<ExprId>,
}

impl ConjugateObsWitness {
    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_u32(self.factor_id.0);
        self.access.encode_canonical(enc);
        enc.write_u32(self.obs_var.0);
        encode_opt_expr(enc, self.aux_expr);
        encode_opt_expr(enc, self.missing_mask);
    }
}

/// Witness payload for certified Pass 4 non-Gaussian conjugate marginalization
/// (`NumenomicsPPL.V010StructuralPasses` Section 1, `pudding@8c71b251`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NonGaussianConjugateWitness {
    /// Conjugate pair family (`BetaBinomial`, `GammaPoisson`, or `DirichletMultinomial`).
    pub family: ConjugateFamily,
    /// Eliminated conjugate latent variable (`p` or `λ`).
    pub eliminated_var: VarId,
    /// Optional group plate dimension `G` (`None` for single scalar `Beta`/`Gamma` or single `[K]`
    /// `Dirichlet`; `Some(G)` for plated `Beta[G]`, `Gamma[G]`, or `Dirichlet[G, K]`).
    pub plate_dim: Option<DimId>,
    /// For `DirichletMultinomial`: simplex category dimension `K`. `None` for scalar families.
    pub event_dim: Option<DimId>,
    /// Factor ID of the unmodified `Latent` conjugate prior in `pre`.
    pub prior_factor_id: FactorId,
    /// First prior hyperparameter expression (`α` for Beta, Gamma, or Dirichlet).
    pub prior_param1: ExprId,
    /// Second prior hyperparameter expression (`Some(β)` for Beta/Gamma; `None` for Dirichlet).
    pub prior_param2: Option<ExprId>,
    /// Absorbed conjugate observation factors (`>= 1`).
    pub obs_factors: Vec<ConjugateObsWitness>,
    /// Replacement exact marginal factor ID in `post.factors`.
    pub marginal_factor_id: FactorId,
    /// Certified expression in `post.exprs` calling the conjugate reconstruction kernel.
    pub reconstruct_expr: ExprId,
    /// Dead deterministic wrapper variables (e.g., `mu_2 = mu + X @ b`) pruned from
    /// `post.deterministic_vars` because they referenced `eliminated_var` exclusively for
    /// absorbed conjugate observations.
    #[serde(default)]
    pub pruned_det_vars: Vec<VarId>,
}

impl NonGaussianConjugateWitness {
    /// Returns `true` iff this witness has strictly one unmodified observation factor with a
    /// 1-to-1 correspondence per independent latent coordinate (`Shared { obs_dim: None }` for a
    /// scalar latent, or `DirectPlate` for a plated latent).
    ///
    /// Only 1-obs-per-coordinate Beta–Binomial matches `NumenomicsPPL.betaBinom_plate_fiberwise_sound`
    /// (`V010StructuralPasses.lean:487`) directly without multi-observation Binomial
    /// product-of-choose-constants aggregation.
    #[must_use]
    pub fn is_one_obs_per_latent(&self) -> bool {
        if self.obs_factors.len() != 1 || self.obs_factors[0].missing_mask.is_some() {
            return false;
        }
        matches!(
            (self.plate_dim, &self.obs_factors[0].access),
            (None, ConjugateObsAccess::Shared { obs_dim: None })
                | (Some(_), ConjugateObsAccess::DirectPlate)
        )
    }

    /// Honest proof-receipt scope for this conjugate elimination.
    #[must_use]
    pub fn proof_scope(&self) -> ConjugateProofScope {
        match self.family {
            ConjugateFamily::BetaBinomial => {
                if self.is_one_obs_per_latent() {
                    ConjugateProofScope::FiberwiseProved
                } else {
                    ConjugateProofScope::AlgebraicIdentityWithTrustedComposition
                }
            }
            ConjugateFamily::GammaPoisson => {
                if self.plate_dim.is_none() {
                    ConjugateProofScope::FiberwiseProved
                } else {
                    ConjugateProofScope::AlgebraicIdentityWithTrustedComposition
                }
            }
            ConjugateFamily::DirichletMultinomial => {
                ConjugateProofScope::AlgebraicIdentityWithTrustedComposition
            }
        }
    }

    /// Exact theorem / receipt identifier required by [`crate::verify_certificate`] for this
    /// witness shape.
    #[must_use]
    pub fn expected_theorem(&self) -> &'static str {
        match self.family {
            ConjugateFamily::BetaBinomial => {
                if self.is_one_obs_per_latent() {
                    THEOREM_CONJUGATE_BETA_BINOMIAL
                } else {
                    THEOREM_CONJUGATE_BETA_BINOMIAL_AGGREGATED
                }
            }
            ConjugateFamily::GammaPoisson => {
                if self.plate_dim.is_none() {
                    THEOREM_CONJUGATE_GAMMA_POISSON
                } else {
                    THEOREM_CONJUGATE_GAMMA_POISSON_PLATED
                }
            }
            ConjugateFamily::DirichletMultinomial => THEOREM_CONJUGATE_DIRICHLET_MULTINOMIAL,
        }
    }

    /// Returns a human-readable trusted-composition rationale when [`Self::proof_scope`] is
    /// [`ConjugateProofScope::AlgebraicIdentityWithTrustedComposition`], or `None` when the
    /// rewrite is proved 1-for-1 in Lean 4.
    #[must_use]
    pub fn trusted_composition_note(&self) -> Option<&'static str> {
        match (self.family, self.proof_scope()) {
            (
                ConjugateFamily::BetaBinomial,
                ConjugateProofScope::AlgebraicIdentityWithTrustedComposition,
            ) => Some(
                "Multi-observation/shared Beta-Binomial composes NumenomicsPPL.betaBinom_plate_fiberwise_sound with trusted product-of-choose-constants sufficient-statistic aggregation",
            ),
            (
                ConjugateFamily::GammaPoisson,
                ConjugateProofScope::AlgebraicIdentityWithTrustedComposition,
            ) => Some(
                "Plated Gamma-Poisson composes scalar NumenomicsPPL.gammaPoisson_prod_fiberwise_sound with trusted independent-coordinate plate fiberwise lifting",
            ),
            (
                ConjugateFamily::DirichletMultinomial,
                ConjugateProofScope::AlgebraicIdentityWithTrustedComposition,
            ) => Some(
                "Dirichlet-Multinomial composes pointwise NumenomicsPPL.dirichletMultinom_logDensity_factorization with trusted simplex fiberwise kernel normalization and plate/multi-observation lifting",
            ),
            (_, ConjugateProofScope::FiberwiseProved) => None,
        }
    }

    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        self.family.encode_canonical(enc);
        enc.write_u32(self.eliminated_var.0);
        match self.plate_dim {
            None => enc.write_tag(0),
            Some(d) => {
                enc.write_tag(1);
                enc.write_u32(d.0);
            }
        }
        match self.event_dim {
            None => enc.write_tag(0),
            Some(d) => {
                enc.write_tag(1);
                enc.write_u32(d.0);
            }
        }
        enc.write_u32(self.prior_factor_id.0);
        enc.write_u32(self.prior_param1.0);
        encode_opt_expr(enc, self.prior_param2);
        enc.write_slice(&self.obs_factors, |e, o| o.encode_canonical(e));
        enc.write_u32(self.marginal_factor_id.0);
        enc.write_u32(self.reconstruct_expr.0);
        enc.write_slice(&self.pruned_det_vars, |e, v| e.write_u32(v.0));
    }
}

/// Witness payload for [`THEOREM_CIRCULANT_GP_WHITEN`]
/// (`NumenomicsPPL.V011CirculantSkewT.circulantWhitening_posterior_soundRewrite` /
/// `circulantWhitening2D_cov_parity`, `Numenomics/pudding@c77722fa`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CirculantGpWitness {
    /// Original centered GP latent variable (`f: real[latent_dim] ~ mv_normal(mu, K + j * I)`).
    pub gp_var: VarId,
    /// Fresh whitened standard-normal latent variable (`w: real[embed_dim] ~ normal(0, 1)`).
    pub whitened_var: VarId,
    /// Physical GP grid dimension `D`.
    pub latent_dim: DimId,
    /// Fresh static non-periodic circulant embedding dimension `M` (`Size::Static(M)`),
    /// satisfying `M >= next_power_of_two(2 * (D - 1))` in 1D (or `M = M1 * M2` with
    /// `M_k >= next_power_of_two(2 * (N_k - 1))` per axis in 2D).
    pub embed_dim: DimId,
    /// Concrete physical grid extent along axis 1 (`D` for 1D, `N1` for 2D; must be `>= 2`).
    pub grid_n1: u32,
    /// Concrete physical grid extent along axis 2 (`None` for 1D, `Some(N2)` with `N2 >= 2` for 2D).
    pub grid_n2: Option<u32>,
    /// Embedded power-of-two size along axis 1 (`M` for 1D, `M1` for 2D).
    pub embed_m1: u32,
    /// Embedded power-of-two size along axis 2 (`0` for 1D, `M2 >= 2` for 2D).
    pub embed_m2: u32,
    /// Factor ID of the original centered GP prior `f ~ mv_normal(prior_mean, prior_covariance)`.
    pub prior_factor_id: FactorId,
    /// Factor ID of the replacement standard-normal prior `w[k] ~ normal(0, 1)`.
    pub std_prior_factor_id: FactorId,
    /// Prior mean expression `mu` in `pre.exprs` (scalar or `[latent_dim]`, free of `gp_var`).
    pub prior_mean: ExprId,
    /// Prior covariance expression `K(X; alpha, rho) [+ j * I]` in `pre.exprs`.
    pub prior_covariance: ExprId,
    /// Stationary covariance kernel (`Rbf`, `Matern32`, `Matern52`, `OrnsteinUhlenbeck`, or 1D `Periodic`).
    pub kernel: numenomics_model::GpKernel,
    /// `Stage::Data` input coordinate expression `X` (`Real[latent_dim]` or `Real[latent_dim, col_dim]`).
    pub inputs_expr: ExprId,
    /// Marginal scale expression `alpha` (scalar, plate-free, algebraically positive).
    pub amplitude_expr: ExprId,
    /// Lengthscale expression `rho` (scalar, plate-free, algebraically positive).
    pub lengthscale_expr: ExprId,
    /// Optional period expression (required iff `kernel == GpKernel::Periodic`).
    pub period_expr: Option<ExprId>,
    /// Optional non-negative finite `Stage::Data` scalar jitter expression `j` (`None` denotes `0.0`).
    pub jitter_expr: Option<ExprId>,
}

impl CirculantGpWitness {
    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_u32(self.gp_var.0);
        enc.write_u32(self.whitened_var.0);
        enc.write_u32(self.latent_dim.0);
        enc.write_u32(self.embed_dim.0);
        enc.write_u32(self.grid_n1);
        match self.grid_n2 {
            Some(n2) => {
                enc.write_tag(1);
                enc.write_u32(n2);
            }
            None => enc.write_tag(0),
        }
        enc.write_u32(self.embed_m1);
        enc.write_u32(self.embed_m2);
        enc.write_u32(self.prior_factor_id.0);
        enc.write_u32(self.std_prior_factor_id.0);
        enc.write_u32(self.prior_mean.0);
        enc.write_u32(self.prior_covariance.0);
        enc.write_tag(gp_kernel_tag(self.kernel));
        enc.write_u32(self.inputs_expr.0);
        enc.write_u32(self.amplitude_expr.0);
        enc.write_u32(self.lengthscale_expr.0);
        encode_opt_expr(enc, self.period_expr);
        encode_opt_expr(enc, self.jitter_expr);
    }
}

/// Rule-specific structural witness carried inside a [`RewriteCertificate`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CertWitness {
    /// Block-diagonal Gaussian elimination (`NumenomicsPPL.logQuad_blockDiag_sound`).
    LogQuadBlockDiag(LogQuadBlockDiagWitness),
    /// Automatic Gaussian non-centering (`NumenomicsPPL.nonCenter_sound`).
    NonCenter(NonCenterWitness),
    /// Exact HMM forward discrete marginalization (`NumenomicsPPL.hmm_marginal_sound`).
    HmmMarginal(HmmMarginalWitness),
    /// Multivariate `BlockDiag(k)` varying-slopes elimination
    /// (`NumenomicsPPL.logQuad_blockDiag_mv_sound`).
    LogQuadBlockDiagMv(LogQuadBlockDiagMvWitness),
    /// Floating-point stabilization of expressions (`NumenomicsPPL.soundRewrite_expr_congr`).
    FpStabilize(FpStabilizeWitness),
    /// 1D non-centered block-diagonal Gaussian elimination
    /// (`NumenomicsPPL.logQuad_nonCentered_blockDiag_sound`).
    LogQuadNonCenteredBlockDiag(LogQuadNonCenteredBlockDiagWitness),
    /// Multivariate `BlockDiag(k)` non-centered multi-block Gaussian elimination
    /// (`NumenomicsPPL.logQuad_nonCentered_blockDiag_mv_sound`).
    LogQuadNonCenteredBlockDiagMv(LogQuadNonCenteredBlockDiagMvWitness),
    /// 1D multi-observation affine-Gaussian + `Stage::Data` `| mi(mask)` elimination
    /// (`NumenomicsPPL.logQuad_multiObsMasked_blockDiag_sound`).
    LogQuadMultiObsBlockDiag(LogQuadMultiObsBlockDiagWitness),
    /// Dense RBF GP marginalization + non-deduplicating Matheron reconstruction
    /// (`NumenomicsPPL.denseGp_sound`).
    DenseGp(DenseGpWitness),
    /// Dynamic conditionally Gaussian block marginalization + exact Takahashi VJP
    /// (`Cascade.Transforms.DynamicBlock.dynamicBlock_logMarginal_deriv`).
    DynamicBlock(DynamicBlockWitness),
    /// Non-Gaussian conjugate marginalization + exact conditional redraw
    /// (`NumenomicsPPL.V010StructuralPasses` Section 1).
    NonGaussianConjugate(NonGaussianConjugateWitness),
    /// Automatic Stan-scaled thin-QR orthogonalization (`NumenomicsPPL.thinQR_soundRewrite`).
    ThinQr(ThinQrWitness),
    /// Helmert intercept-mean collapse (`NumenomicsPPL.helmert_interceptMean_collapse_fiberwise`).
    HelmertCollapse(HelmertCollapseWitness),
    /// Continuous per-group partial centering (`NumenomicsPPL.partialCenter_hierarchical_sound`).
    PartialCenter(PartialCenterWitness),
    /// Separable Kronecker 2D GP spectral marginalization (`NumenomicsPPL.kron_add_noise_quadForm`).
    KroneckerGp(KroneckerGpWitness),
    /// Standalone Helmert `u - mean(u)` dead-mean elimination
    /// (`NumenomicsPPL.helmert_isoGaussian_factorization`).
    HelmertZeroMean(HelmertZeroMeanWitness),
    /// Exact 1D/2D circulant-embedding spectral whitening
    /// (`NumenomicsPPL.V011CirculantSkewT.circulantWhitening_posterior_soundRewrite`).
    CirculantGp(CirculantGpWitness),
    /// 2D non-centered `BlockDiag(M)` Gaussian elimination (`z: real[M, G] ~ normal(0, 1)`).
    LogQuadNonCentered2dBlockDiag(LogQuadNonCentered2dBlockDiagWitness),
}

impl CertWitness {
    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        match self {
            Self::LogQuadBlockDiag(w) => {
                enc.write_tag(0);
                w.encode_canonical(enc);
            }
            Self::NonCenter(w) => {
                enc.write_tag(1);
                w.encode_canonical(enc);
            }
            Self::HmmMarginal(w) => {
                enc.write_tag(2);
                w.encode_canonical(enc);
            }
            Self::LogQuadBlockDiagMv(w) => {
                enc.write_tag(3);
                w.encode_canonical(enc);
            }
            Self::FpStabilize(w) => {
                enc.write_tag(4);
                w.encode_canonical(enc);
            }
            Self::LogQuadNonCenteredBlockDiag(w) => {
                enc.write_tag(5);
                w.encode_canonical(enc);
            }
            Self::LogQuadNonCenteredBlockDiagMv(w) => {
                enc.write_tag(6);
                w.encode_canonical(enc);
            }
            Self::LogQuadMultiObsBlockDiag(w) => {
                enc.write_tag(7);
                w.encode_canonical(enc);
            }
            Self::DenseGp(w) => {
                enc.write_tag(8);
                w.encode_canonical(enc);
            }
            Self::DynamicBlock(w) => {
                enc.write_tag(9);
                w.encode_canonical(enc);
            }
            Self::NonGaussianConjugate(w) => {
                enc.write_tag(10);
                w.encode_canonical(enc);
            }
            Self::ThinQr(w) => {
                enc.write_tag(11);
                w.encode_canonical(enc);
            }
            Self::HelmertCollapse(w) => {
                enc.write_tag(12);
                w.encode_canonical(enc);
            }
            Self::PartialCenter(w) => {
                enc.write_tag(13);
                w.encode_canonical(enc);
            }
            Self::KroneckerGp(w) => {
                enc.write_tag(14);
                w.encode_canonical(enc);
            }
            Self::HelmertZeroMean(w) => {
                enc.write_tag(15);
                w.encode_canonical(enc);
            }
            Self::CirculantGp(w) => {
                enc.write_tag(16);
                w.encode_canonical(enc);
            }
            Self::LogQuadNonCentered2dBlockDiag(w) => {
                enc.write_tag(17);
                w.encode_canonical(enc);
            }
        }
    }
}

/// Tamper-evident certificate emitted by the untrusted optimizer and replayed
/// by [`crate::verify_certificate`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RewriteCertificate {
    /// Rewrite rule ID.
    pub rule_id: String,
    /// Qualified Lean 4 theorem name proved in `pudding`.
    pub theorem: String,
    /// Content hash of the originating Level 1 `Model`.
    pub model_hash: ContentHash,
    /// Content hash of the pre-rewrite `Density<Constrained>`.
    pub pre_density_hash: ContentHash,
    /// Content hash of the post-rewrite `Density<Constrained>`.
    pub post_density_hash: ContentHash,
    /// Minimal structural witness checked by the trusted kernel.
    pub witness: CertWitness,
    /// SHA-256 digest binding every field of this certificate.
    pub digest: ContentHash,
}

impl RewriteCertificate {
    /// Creates and cryptographically seals a new [`RewriteCertificate`].
    #[must_use]
    pub fn seal(
        rule_id: impl Into<String>,
        theorem: impl Into<String>,
        model_hash: ContentHash,
        pre_density_hash: ContentHash,
        post_density_hash: ContentHash,
        witness: CertWitness,
    ) -> Self {
        let mut cert = Self {
            rule_id: rule_id.into(),
            theorem: theorem.into(),
            model_hash,
            pre_density_hash,
            post_density_hash,
            witness,
            digest: ContentHash::default(),
        };
        cert.digest = cert.compute_digest();
        cert
    }

    /// Recomputes the canonical SHA-256 digest over all certificate payload fields.
    #[must_use]
    pub fn compute_digest(&self) -> ContentHash {
        let mut enc = CanonicalEncoder::new("numenomics.cert.v2");
        enc.write_str(&self.rule_id);
        enc.write_str(&self.theorem);
        enc.write_slice(&self.model_hash.0, |e, &b| e.write_tag(b));
        enc.write_slice(&self.pre_density_hash.0, |e, &b| e.write_tag(b));
        enc.write_slice(&self.post_density_hash.0, |e, &b| e.write_tag(b));
        self.witness.encode_canonical(&mut enc);
        enc.finish_hash()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hmm_marginal_witness_digest_commits_to_all_emission_fields() {
        let base = HmmMarginalWitness {
            discrete_var: VarId(0),
            time_dim: DimId(0),
            state_dim: DimId(1),
            transition_factor: FactorId(0),
            emission_factor: FactorId(1),
            emission_family: DistFamily::Normal,
            init_probs_var: VarId(1),
            trans_var: VarId(2),
            emission_args: vec![
                HmmEmissionArg::PerState { var: VarId(3) },
                HmmEmissionArg::Scalar { var: VarId(4) },
            ],
            obs_var: VarId(5),
            missing_mask: None,
            marginal_factor: FactorId(2),
        };
        let seal_w = |w: HmmMarginalWitness| {
            RewriteCertificate::seal(
                RULE_HMM_MARGINAL,
                THEOREM_HMM_MARGINAL,
                ContentHash::default(),
                ContentHash::default(),
                ContentHash::default(),
                CertWitness::HmmMarginal(w),
            )
        };
        let c_base = seal_w(base.clone());

        let mut alt_obs = base.clone();
        alt_obs.obs_var = VarId(6);
        assert_ne!(
            c_base.digest,
            seal_w(alt_obs).digest,
            "HmmMarginalWitness.obs_var must be committed in certificate digest"
        );

        let mut alt_family = base.clone();
        alt_family.emission_family = DistFamily::LogNormal;
        assert_ne!(
            c_base.digest,
            seal_w(alt_family).digest,
            "HmmMarginalWitness.emission_family must be committed in certificate digest"
        );

        let mut alt_args = base.clone();
        alt_args.emission_args[1] = HmmEmissionArg::PerState { var: VarId(4) };
        assert_ne!(
            c_base.digest,
            seal_w(alt_args).digest,
            "HmmMarginalWitness.emission_args must be committed in certificate digest"
        );

        let mut alt_mask = base;
        alt_mask.missing_mask = Some(ExprId(9));
        assert_ne!(
            c_base.digest,
            seal_w(alt_mask).digest,
            "HmmMarginalWitness.missing_mask must be committed in certificate digest"
        );
    }
}

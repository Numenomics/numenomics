//! Certified Statistical Fisher Shrinkage, Generalized-Eigenvalue Spectral Damping &
//! Capped Warmup Disagreement Guard (Cascade v0.9.0 Rank #4).
//!
//! Implements the formally verified mathematical contracts in
//! `Numenomics/pudding#152` (`lean/src/Cascade/Metrics/FisherDamping.lean`, 59 audited
//! Lean 4 theorems):
//!
//! 1. **Ledoit-Wolf / Ridge-Shrunk Empirical Fisher SPD Preservation:**
//!    - [`empirical_fisher`] computes `F = (1 / m) ∑_k g_k g_kᵀ` (symmetric, PSD for all
//!      sample counts `m` and dimensions `d`; `empiricalFisher_isHermitian`,
//!      `empiricalFisher_posSemidef`).
//!    - [`shrunk_fisher`] computes `F_α = (1 - α) F + (α τ) I`, which is strictly SPD for
//!      all `α ∈ (0, 1]` and `τ > 0` with quadratic-form floor `α τ ‖x‖₂² ≤ xᵀ F_α x`
//!      (`shrunkFisher_posDef`, `shrunkFisher_quad_lower`), and preserves exact trace
//!      `tr(F_α) = tr(F)` whenever `τ = tr(F) / d` (`shrunkFisher_trace_preserved`).
//!
//! 2. **Clipped Generalized-Eigenvalue Spectral Damping & Congruence Sandwich:**
//!    - [`clamp_eigen`] computes `φ(λ) = max(lo, min(hi, max(λ, 0)^γ)) ∈ [lo, hi]`
//!      (`clampEigen_bounds`, `clampEigen_pos`, `clampEigen_mono`, `clampEigen_one`).
//!    - Given an invertible lower-triangular factor `L` of the base SPD precision metric
//!      `B = L Lᵀ` (`Σ_base⁻¹`) and a symmetric Fisher matrix `F`, [`generalized_damped_metric`]
//!      forms the whitened Fisher pencil `A = L⁻¹ F L⁻ᵀ = Q diag(λ_i) Qᵀ`, damps the
//!      spectrum to `D = Q diag(φ(λ_i)) Qᵀ`, and pulls back
//!      `M_full = L D Lᵀ` with exact inverse `M_full⁻¹ = L⁻ᵀ D⁻¹ L⁻¹`.
//!    - Guarantees (`generalizedDampedMetric_posDef`, `generalizedDampedMetric_quad_sandwich`,
//!      `generalizedDampedMetric_inv_quad_sandwich`, `generalizedDampedMetric_logDet_bounds`,
//!      `generalizedDampedMetric_base_fixedPoint`):
//!      - `lo (xᵀ B x) ≤ xᵀ M_full x ≤ hi (xᵀ B x)` for all `x ∈ ℝᵈ`,
//!      - `hi⁻¹ (xᵀ B⁻¹ x) ≤ xᵀ M_full⁻¹ x ≤ lo⁻¹ (xᵀ B⁻¹ x)` for all `x ∈ ℝᵈ`,
//!      - `log det B + d log lo ≤ log det M_full ≤ log det B + d log hi`,
//!      - `M_full = B` identically when `F = B` and `lo ≤ 1 ≤ hi`.
//!
//! 3. **Capped Warmup Disagreement Guard & Post-Warmup Frozen-Metric Invariance:**
//!    - [`warmup_disagrees`] / [`default_warmup_disagrees`] implement the verified veto
//!      `rhat > rhat_max || scale_ratio > scale_ratio_max` with default thresholds
//!      `(1.03, 1.5)` (`defaultDisagreesRat_eq_true_iff`).
//!    - [`run_capped_warmup_schedule`] executes `base_windows` mandatory adaptation windows
//!      followed by at most `max_extra_windows` disagreement-gated extra windows, guaranteeing
//!      bounded termination (`≤ base_windows + max_extra_windows`), zero overhead when clean
//!      (`extra_windows == 0`), and a permanently frozen SPD metric before production draws
//!      (`warmup_terminates_bounded`, `warmup_no_overhead_when_clean`,
//!      `end_to_end_fisher_damped_warmup_invariant`).

use faer::linalg::matmul::triangular::{self as tri_matmul, BlockStructure};
use faer::linalg::triangular_inverse::invert_lower_triangular as faer_invert_lower;
use faer::{Accum, Mat, MatMut, MatRef, Par};
use numenomics_algo::nuts::{LowRankDiagMetric, MAX_DENSE_SPD_DIM, PooledChainState};
use numenomics_core::simd;

use crate::cascade::engine::coordinate_symmetry::CoordinateSymmetry;
use crate::linalg;

/// Default split-`R̂` threshold for the warmup disagreement guard (`103 / 100` in Lean).
pub const DEFAULT_DISAGREE_RHAT_MAX: f64 = 1.03;

/// Default cross-chain scale-ratio threshold for the warmup disagreement guard (`3 / 2` in Lean).
pub const DEFAULT_DISAGREE_SCALE_RATIO_MAX: f64 = 1.5;

/// Default lower spectral damping clamp `lo` (`1 / 4` in Lean witness).
pub const DEFAULT_DAMPING_LO: f64 = 0.25;

/// Default upper spectral damping clamp `hi` (`4` in Lean witness).
pub const DEFAULT_DAMPING_HI: f64 = 4.0;

/// Default spectral damping exponent `gamma` (`1 / 2` in Lean witness: exact Riemannian
/// geodesic midpoint `B # F` inside `[lo, hi]`).
pub const DEFAULT_DAMPING_GAMMA: f64 = 0.5;

/// Minimum Ledoit-Wolf shrinkage intensity floor ensuring `α > 0` strictly.
pub const DEFAULT_MIN_SHRINKAGE_ALPHA: f64 = 1e-4;

/// Dimension threshold above which [`empirical_fisher`], [`invert_lower_triangular`],
/// [`gram_cct`], and whitened Fisher congruence dispatch to `faer` triangular BLAS-3
/// (`Par::Seq`). Below `64`, scalar loops cost `< 20 µs` and stay bit-identical to the
/// reference path across all low/medium-D targets.
const FAER_FISHER_MIN_DIM: usize = 64;

/// Generalized-eigenvalue threshold above which the Fisher pencil `(F, B)` is inspected
/// for 1D multimodal separation along the top offending eigenvectors.
const PENCIL_MAX_GEN_EIG_THRESH: f64 = 512.0;

/// Fraction of upper-clipped generalized eigenvalues above which the Fisher pencil is
/// unconditionally treated as severely mismatched (`>= 25%` of dimensions saturated).
const PENCIL_HI_CLIPPED_FRAC_THRESH: f64 = 0.25;

/// Otsu 1D 2-means between-class variance ratio (`η²`) threshold separating multimodal
/// projections (`>= 0.85`) from unimodal Gaussian (`≈ 0.64`) or uniform (`≈ 0.75`) ridges.
const PENCIL_BIMODAL_ETA2_THRESH: f64 = 0.85;

/// Interior standardized valley gap (`Δ_gap`) threshold catching separated `>= 3`-mode
/// mixtures where 2-means `η²` can remain below `0.85`.
const PENCIL_INTERIOR_GAP_THRESH: f64 = 0.80;

/// Maximum number of top offending pencil eigenvectors (`λ_i > 512`) projected for the
/// 1D multimodality gate.
const PENCIL_MAX_OFFENDING_EIGVECS: usize = 8;

/// Minimum sample count required to evaluate the trimmed `[5%, 95%]` 1D multimodality gate.
const PENCIL_MIN_SAMPLES: usize = 20;

/// Configuration for certified statistical Fisher shrinkage & generalized-eigenvalue
/// spectral damping (`Cascade.Metrics.FisherDamping`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FisherDampingConfig {
    /// Enable Ledoit-Wolf shrunk empirical Fisher promotion with generalized-eigenvalue
    /// spectral damping on dense-eligible metrics (`2 <= d <= max_dense_dim`).
    pub enabled: bool,
    /// Lower spectral damping clamp `lo` (`0 < lo <= hi`).
    pub lo: f64,
    /// Upper spectral damping clamp `hi` (`0 < lo <= hi`).
    pub hi: f64,
    /// Power-law damping exponent `gamma` (`gamma > 0`; `0.5` = geometric midpoint `B # F`).
    pub gamma: f64,
    /// Strictly positive floor on Ledoit-Wolf shrinkage intensity `alpha in (0, 1]`.
    pub min_alpha: f64,
    /// Strictly positive fallback diagonal target `tau` used only when `trace(F) == 0`.
    pub fallback_tau: f64,
}

impl Default for FisherDampingConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            lo: DEFAULT_DAMPING_LO,
            hi: DEFAULT_DAMPING_HI,
            gamma: DEFAULT_DAMPING_GAMMA,
            min_alpha: DEFAULT_MIN_SHRINKAGE_ALPHA,
            fallback_tau: 1.0,
        }
    }
}

impl FisherDampingConfig {
    /// Disabled baseline configuration (no Fisher spectral damping promotion).
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            lo: DEFAULT_DAMPING_LO,
            hi: DEFAULT_DAMPING_HI,
            gamma: DEFAULT_DAMPING_GAMMA,
            min_alpha: DEFAULT_MIN_SHRINKAGE_ALPHA,
            fallback_tau: 1.0,
        }
    }

    /// Returns `true` iff all numerical bounds satisfy the Lean preconditions
    /// `0 < lo <= hi`, `gamma > 0`, `0 < min_alpha <= 1`, and `fallback_tau > 0`.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.lo.is_finite()
            && self.hi.is_finite()
            && self.gamma.is_finite()
            && self.min_alpha.is_finite()
            && self.fallback_tau.is_finite()
            && self.lo > 0.0
            && self.lo <= self.hi
            && self.gamma > 0.0
            && self.min_alpha > 0.0
            && self.min_alpha <= 1.0
            && self.fallback_tau > 0.0
    }
}

/// Configuration for the capped warmup disagreement guard
/// (`Cascade.Metrics.FisherDamping.defaultDisagreesRat` / `runWarmup`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WarmupDisagreementConfig {
    /// Enable the capped warmup disagreement guard after base adaptation windows.
    pub enabled: bool,
    /// Split-`R̂` threshold above which chains disagree (Lean default `1.03`).
    pub rhat_max: f64,
    /// Cross-chain scale-ratio threshold above which chains disagree (Lean default `1.5`).
    pub scale_ratio_max: f64,
    /// Hard upper bound on extra adaptation windows (`maxExtraWindows` in Lean `runWarmup`).
    pub max_extra_windows: usize,
    /// Transitions per chain executed in each extra adaptation window.
    pub extra_window_steps: usize,
}

impl Default for WarmupDisagreementConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            rhat_max: DEFAULT_DISAGREE_RHAT_MAX,
            scale_ratio_max: DEFAULT_DISAGREE_SCALE_RATIO_MAX,
            max_extra_windows: 2,
            extra_window_steps: 120,
        }
    }
}

impl WarmupDisagreementConfig {
    /// Opt-in capped warmup disagreement guard using the Lean default thresholds
    /// (`rhat > 1.03 || scale_ratio > 1.5`, at most `2` extra windows of `120` steps).
    #[must_use]
    pub const fn enabled() -> Self {
        Self {
            enabled: true,
            rhat_max: DEFAULT_DISAGREE_RHAT_MAX,
            scale_ratio_max: DEFAULT_DISAGREE_SCALE_RATIO_MAX,
            max_extra_windows: 2,
            extra_window_steps: 120,
        }
    }

    /// Disabled warmup disagreement guard (zero extra windows).
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            rhat_max: DEFAULT_DISAGREE_RHAT_MAX,
            scale_ratio_max: DEFAULT_DISAGREE_SCALE_RATIO_MAX,
            max_extra_windows: 0,
            extra_window_steps: 120,
        }
    }
}

/// Result of Ledoit-Wolf / ridge-shrunk empirical Fisher estimation.
#[derive(Clone, Debug, PartialEq)]
pub struct ShrunkFisher {
    /// Row-major `dim x dim` strictly SPD shrunk Fisher matrix `(1 - alpha) F + (alpha * tau) I`.
    pub matrix: Vec<f64>,
    /// Matrix dimension `d`.
    pub dim: usize,
    /// Number of finite gradient samples `m` included in the empirical Fisher average.
    pub n_samples: usize,
    /// Ledoit-Wolf shrinkage intensity `alpha in (0, 1]`.
    pub alpha: f64,
    /// Shrinkage target diagonal scale `tau > 0` (`trace(F) / d` for [`ledoit_wolf_shrunk_fisher`],
    /// or `1.0` for [`ledoit_wolf_shrunk_fisher_to_identity`]).
    pub tau: f64,
    /// Exact trace of the unshrunk empirical Fisher matrix `F`.
    pub raw_trace: f64,
    /// Exact trace of the shrunk Fisher matrix `F_alpha` (equals `raw_trace` when `tau = tr(F) / d`).
    pub shrunk_trace: f64,
}

/// Result of clipped generalized-eigenvalue spectral damping relative to a base precision
/// factor `L` (`B = L Lᵀ`).
#[derive(Clone, Debug, PartialEq)]
pub struct GeneralizedDampedMetric {
    /// Matrix dimension `d`.
    pub dim: usize,
    /// Row-major `d x d` strictly SPD precision metric `M_full = L D Lᵀ`.
    pub precision: Vec<f64>,
    /// Row-major `d x d` strictly SPD inverse-mass metric `M_full⁻¹ = L⁻ᵀ D⁻¹ L⁻¹`.
    pub inv_mass: Vec<f64>,
    /// Raw generalized eigenvalues `λ_i` of the pencil `(F, B)`.
    pub raw_gen_eigs: Vec<f64>,
    /// Clipped damped generalized eigenvalues `φ(λ_i) ∈ [lo, hi]`.
    pub damped_eigs: Vec<f64>,
    /// Exact `log det(B) = 2 ∑_i log L_{ii}`.
    pub log_det_base: f64,
    /// Exact `log det(M_full) = log det(B) + ∑_i log φ(λ_i)`.
    pub log_det_precision: f64,
}

/// Outcome of promoting a [`LowRankDiagMetric`] via shrunk empirical Fisher + generalized
/// spectral damping.
#[derive(Clone, Debug)]
pub struct PromotedFisherMetric {
    /// Promoted strictly SPD [`LowRankDiagMetric`] ready for leapfrog / WALNUTS.
    pub metric: LowRankDiagMetric,
    /// Ledoit-Wolf shrinkage intensity `alpha ∈ (0, 1]` used for the empirical Fisher matrix.
    pub shrinkage_alpha: f64,
    /// Number of valid gradient samples used.
    pub n_samples: usize,
    /// Minimum damped generalized eigenvalue `min_i φ(λ_i) ∈ [lo, hi]`.
    pub min_damped_eig: f64,
    /// Maximum damped generalized eigenvalue `max_i φ(λ_i) ∈ [lo, hi]`.
    pub max_damped_eig: f64,
    /// Maximum raw generalized eigenvalue `max_i λ_i` of the Fisher pencil `(F, B)`.
    pub max_raw_gen_eig: f64,
    /// Fraction of raw generalized eigenvalues whose powered value `λ_i^γ` exceeded `hi`.
    pub hi_clipped_frac: f64,
    /// Maximum Otsu 1D 2-means between-class variance ratio `η² ∈ [0, 1]` across whitened
    /// position projections onto the top `<= 8` offending pencil eigenvectors (`λ_i > 512`),
    /// or `0.0` when no eigenvalue exceeded `512` (or when fitted without position draws).
    pub top_pencil_bimodal_eta2: f64,
    /// Maximum interior standardized valley gap `max_k (z_(k) - z_(k-1)) / sd(z)` (trimmed to
    /// `[5%, 95%]`) across the top `<= 8` offending pencil eigenvectors (`λ_i > 512`), or `0.0`
    /// when no eigenvalue exceeded `512` (or when fitted without position draws).
    pub top_pencil_interior_gap: f64,
    /// Whether the 1D position-projection multimodality gate was actually evaluated (or was
    /// unnecessary because `max_raw_gen_eig <= 512.0`). `false` for gradient-only fits
    /// ([`promote_metric_with_fisher_damping`]) or `n < 20`, causing
    /// [`Self::has_severe_pencil_mismatch`] to fail closed whenever `max_raw_gen_eig > 512.0`.
    pub pencil_multimodality_checked: bool,
}

impl PromotedFisherMetric {
    /// Returns `true` when the dense Fisher pencil `(F, B)` shows severe multimodal or
    /// pervasive curvature mismatch:
    /// - any non-finite diagnostic (fail-closed),
    /// - pervasive upper spectral saturation (`hi_clipped_frac >= 0.25`), or
    /// - an extreme generalized eigenvalue (`max_raw_gen_eig > 512.0`) where either position
    ///   multimodality was not checked (`!pencil_multimodality_checked`, fail-closed) or at
    ///   least one of the top `<= 8` offending pencil eigenvector projections exhibits genuine
    ///   1D multimodality (Otsu 2-means `top_pencil_bimodal_eta2 >= 0.85` or interior
    ///   standardized valley gap `top_pencil_interior_gap >= 0.80`).
    ///
    /// Strictly unimodal curved ridges with a handful of stiff nonlinear coupling directions
    /// (`hi_clipped_frac < 0.25`, unimodal projections with `η² < 0.75` and small interior
    /// gaps) return `false` so dense Fisher damping stays active instead of downgrading to `BdLr`.
    ///
    /// Note: assumes continuous unconstrained posterior coordinates; the `[5%, 95%]` trim window
    /// protects against single-draw tail outliers at the cost of ignoring `< 5%` minority modes,
    /// and inspection is capped at the top 8 offending eigenvectors (`λ_i > 512`).
    #[must_use]
    pub fn has_severe_pencil_mismatch(&self) -> bool {
        !self.max_raw_gen_eig.is_finite()
            || !self.hi_clipped_frac.is_finite()
            || !self.top_pencil_bimodal_eta2.is_finite()
            || !self.top_pencil_interior_gap.is_finite()
            || self.hi_clipped_frac >= PENCIL_HI_CLIPPED_FRAC_THRESH
            || (self.max_raw_gen_eig > PENCIL_MAX_GEN_EIG_THRESH
                && (!self.pencil_multimodality_checked
                    || self.top_pencil_bimodal_eta2 >= PENCIL_BIMODAL_ETA2_THRESH
                    || self.top_pencil_interior_gap >= PENCIL_INTERIOR_GAP_THRESH))
    }
}

/// Compute exact Otsu 1D 2-means between-class variance ratio `η² ∈ [0, 1]` and interior
/// standardized valley gap `Δ_gap = max_k (z_(k) - z_(k-1)) / sd(z)` over trimmed split
/// indices `k ∈ [ceil(0.05 n).max(2), floor(0.95 n).min(n - 2)]`.
///
/// Sorts (`sort_unstable_by`) and normalizes `zs` in place in `O(n log n)` with zero heap
/// allocations and zero `unsafe`. Both statistics are strictly affine-invariant (`z ↦ a z + b`,
/// `a > 0`) and assume continuous unconstrained draws (the `[5%, 95%]` trim rejects tail
/// outliers while leaving `< 5%` minority-mass clusters outside the split range):
/// - Returns `(f64::NAN, f64::NAN)` if any entry is non-finite (fail-closed in
///   [`PromotedFisherMetric::has_severe_pencil_mismatch`]).
/// - Returns `(0.0, 0.0)` for insufficient samples (`n < 20`) or zero-variance inputs.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
pub(crate) fn pencil_1d_multimodality(zs: &mut [f64]) -> (f64, f64) {
    if !simd::all_finite(zs) {
        return (f64::NAN, f64::NAN);
    }
    let n = zs.len();
    if n < PENCIL_MIN_SAMPLES {
        return (0.0, 0.0);
    }

    zs.sort_unstable_by(f64::total_cmp);

    // Affine-normalize into `[-1, 1]` using midpoint and half-span so mean/variance stay
    // immune to overflow and underflow across the full finite `f64` range.
    let z_min = zs[0];
    let z_max = zs[n - 1];
    let mid = 0.5 * z_min + 0.5 * z_max;
    let half_span = 0.5 * z_max - 0.5 * z_min;
    if !mid.is_finite() || !half_span.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    if half_span <= 0.0 {
        return (0.0, 0.0);
    }
    for z in zs.iter_mut() {
        *z = (*z - mid) / half_span;
    }

    let n_f = n as f64;
    let mean: f64 = zs.iter().sum::<f64>() / n_f;
    let mut ss = 0.0_f64;
    let mut total_centered = 0.0_f64;
    for z in zs.iter_mut() {
        *z -= mean;
        total_centered += *z;
        ss += *z * *z;
    }
    let var = ss / n_f;
    if !var.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    if var <= 0.0 {
        return (0.0, 0.0);
    }
    let sd = var.sqrt();

    let k_min = ((0.05 * n_f).ceil() as usize).max(2);
    let k_max = ((0.95 * n_f).floor() as usize).min(n - 2);
    if k_min > k_max {
        return (0.0, 0.0);
    }

    let mut sum_left = 0.0_f64;
    let mut best_eta2 = 0.0_f64;
    let mut best_gap = 0.0_f64;
    for k in 1..=k_max {
        sum_left += zs[k - 1];
        if k < k_min {
            continue;
        }
        let k_f = k as f64;
        let rem_f = (n - k) as f64;
        let p = k_f / n_f;
        let mu_l = sum_left / k_f;
        let mu_r = (total_centered - sum_left) / rem_f;
        let diff = mu_r - mu_l;
        let eta2 = (p * (1.0 - p) * diff * diff) / var;
        if eta2.is_finite() && eta2 > best_eta2 {
            best_eta2 = eta2;
        }
        let gap = (zs[k] - zs[k - 1]) / sd;
        if gap.is_finite() && gap > best_gap {
            best_gap = gap;
        }
    }

    (best_eta2.min(1.0), best_gap)
}

/// Project whitened position draws `u_flat` (`n x dim`, row-major) onto the top
/// `<= PENCIL_MAX_OFFENDING_EIGVECS` offending Fisher-pencil eigenvectors (`λ_k > 512`)
/// and return the maximum `(Otsu η², interior standardized gap)` across them.
///
/// Because `l_prec` (`L_u`) is the lower-triangular Cholesky factor of the whitened
/// position precision `B_u = C_u⁻¹ = L_u L_uᵀ`, whitened position coordinates are
/// `y_t = L_uᵀ u_t` (`Cov(y) = I`), and the Fisher pencil in `y`-space is
/// `A = L_u⁻¹ F_v L_u⁻ᵀ = Q diag(λ) Qᵀ`. The projection of draw `t` onto unit pencil
/// eigenvector `v_k` (column `k` of `Q`) is therefore
/// `z_t = v_kᵀ y_t = v_kᵀ (L_uᵀ u_t) = (L_u v_k)ᵀ u_t`.
fn top_pencil_multimodality(
    raw_gen_eigs: &[f64],
    q: &[f64],
    l_prec: &[f64],
    u_flat: &[f64],
    n: usize,
    dim: usize,
) -> (f64, f64) {
    let mut offending: Vec<(usize, f64)> = raw_gen_eigs
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, lam)| lam > PENCIL_MAX_GEN_EIG_THRESH)
        .collect();
    if offending.is_empty() {
        return (0.0, 0.0);
    }
    offending.sort_by(|a, b| b.1.total_cmp(&a.1));
    offending.truncate(PENCIL_MAX_OFFENDING_EIGVECS);

    let mut w = vec![0.0_f64; dim];
    let mut zs = vec![0.0_f64; n];
    let mut max_eta2 = 0.0_f64;
    let mut max_gap = 0.0_f64;

    for &(col, _) in &offending {
        for i in 0..dim {
            let row = &l_prec[i * dim..=i * dim + i];
            let mut acc = 0.0_f64;
            for (j, &lij) in row.iter().enumerate() {
                acc += lij * q[j * dim + col];
            }
            w[i] = acc;
        }
        for (t, u_row) in u_flat.chunks_exact(dim).enumerate() {
            zs[t] = simd::dot(&w, u_row);
        }
        let (eta2, gap) = pencil_1d_multimodality(&mut zs);
        if !eta2.is_finite() || !gap.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        max_eta2 = max_eta2.max(eta2);
        max_gap = max_gap.max(gap);
    }

    (max_eta2, max_gap)
}

/// Result of executing [`run_capped_warmup_schedule`] (mirrors `WarmupResult` in Lean).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WarmupScheduleResult<H> {
    /// Total adaptation windows executed (`base_windows + extra_windows`).
    pub total_windows: usize,
    /// Extra disagreement-gated adaptation windows executed (`<= max_extra_windows`).
    pub extra_windows: usize,
    /// Final warmup history after termination (frozen before production draws).
    pub final_history: H,
}

/// Cross-chain warmup disagreement diagnostics measured before metric freeze.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WarmupDisagreementMetrics {
    /// Worst split-`R̂` across log-density and parameter coordinates (or symmetry invariants).
    pub max_rhat: f64,
    /// Worst cross-chain scale ratio across chain marginal SDs, step sizes, and metric shift.
    pub scale_ratio: f64,
    /// Split-`R̂` on recent window log-densities.
    pub lp_rhat: f64,
    /// Maximum split-`R̂` across coordinates (or symmetry invariants).
    pub coord_rhat: f64,
    /// Cross-chain geometric-mean marginal SD ratio `exp(max_k log_s_k - min_k log_s_k)`.
    pub chain_sd_ratio: f64,
    /// Cross-chain adapted step-size ratio `max_k(eps_k) / min_k(eps_k)`.
    pub eps_ratio: f64,
    /// Symmetric global scale shift `max(s, 1/s)` from the latest metric update.
    pub metric_shift_ratio: f64,
}

/// Compute symmetric empirical Fisher `F = (1 / m) G^T G` from a contiguous row-major
/// `m x dim` slice of finite vectors using `faer` triangular SYRK (`Par::Seq`) for
/// `dim >= FAER_FISHER_MIN_DIM`, `faer` full matmul for `16 <= dim < FAER_FISHER_MIN_DIM`,
/// and scalar loops for `dim < 16`.
fn empirical_fisher_from_flat(g_flat: &[f64], m: usize, dim: usize) -> Vec<f64> {
    if dim == 0 || m == 0 {
        return vec![0.0_f64; dim * dim];
    }
    let inv_m = (m as f64).recip();
    let mut f = vec![0.0_f64; dim * dim];
    if dim >= FAER_FISHER_MIN_DIM && m >= 16 {
        let g_mat = MatRef::from_row_major_slice(g_flat, m, dim);
        let mut out = Mat::<f64>::zeros(dim, dim);
        tri_matmul::matmul(
            out.as_mut(),
            BlockStructure::TriangularLower,
            Accum::Replace,
            g_mat.transpose(),
            BlockStructure::Rectangular,
            g_mat,
            BlockStructure::Rectangular,
            inv_m,
            Par::Seq,
        );
        simd::vzeroupper();
        for i in 0..dim {
            f[i * dim + i] = out[(i, i)].max(0.0);
            for j in 0..i {
                let v = out[(i, j)];
                f[i * dim + j] = v;
                f[j * dim + i] = v;
            }
        }
    } else if dim >= 16 && m >= 16 {
        let g_mat = MatRef::from_row_major_slice(g_flat, m, dim);
        let mut out = Mat::<f64>::zeros(dim, dim);
        faer::linalg::matmul::matmul(
            out.as_mut(),
            Accum::Replace,
            g_mat.transpose(),
            g_mat,
            inv_m,
            Par::Seq,
        );
        for i in 0..dim {
            f[i * dim + i] = out[(i, i)].max(0.0);
            for j in 0..i {
                let v = 0.5 * (out[(i, j)] + out[(j, i)]);
                f[i * dim + j] = v;
                f[j * dim + i] = v;
            }
        }
    } else {
        for g in g_flat.chunks_exact(dim) {
            for i in 0..dim {
                let gi = g[i];
                let row = i * dim;
                for j in 0..=i {
                    f[row + j] += gi * g[j];
                }
            }
        }
        for i in 0..dim {
            f[i * dim + i] = (f[i * dim + i] * inv_m).max(0.0);
            for j in 0..i {
                let v = f[i * dim + j] * inv_m;
                f[i * dim + j] = v;
                f[j * dim + i] = v;
            }
        }
    }
    f
}

/// Compute the empirical Fisher score-covariance matrix `F = (1 / m) ∑_k g_k g_kᵀ`
/// (`empiricalFisher` in Lean) over all finite `dim`-length gradient vectors.
///
/// Returns `(F, m)` where `F` is row-major `dim x dim`, strictly symmetric, and positive
/// semidefinite (`F == 0` when `m == 0`). Uses strictly sequential `faer` (`Par::Seq`) for
/// `dim >= 16` so serial and parallel builds are bit-identical.
#[must_use]
pub fn empirical_fisher(grads: &[Vec<f64>], dim: usize) -> (Vec<f64>, usize) {
    if dim == 0 {
        return (Vec::new(), 0);
    }
    let valid: Vec<&[f64]> = grads
        .iter()
        .filter(|g| g.len() == dim && simd::all_finite(g))
        .map(Vec::as_slice)
        .collect();
    let m = valid.len();
    if m == 0 {
        return (vec![0.0; dim * dim], 0);
    }
    if dim >= 16 && m >= 16 {
        let mut g_flat = Vec::with_capacity(m * dim);
        for g in &valid {
            g_flat.extend_from_slice(g);
        }
        return (empirical_fisher_from_flat(&g_flat, m, dim), m);
    }
    let inv_m = (m as f64).recip();
    let mut f = vec![0.0_f64; dim * dim];
    for g in &valid {
        for i in 0..dim {
            let gi = g[i];
            let row = i * dim;
            for j in 0..=i {
                f[row + j] += gi * g[j];
            }
        }
    }
    for i in 0..dim {
        f[i * dim + i] = (f[i * dim + i] * inv_m).max(0.0);
        for j in 0..i {
            let v = f[i * dim + j] * inv_m;
            f[i * dim + j] = v;
            f[j * dim + i] = v;
        }
    }
    (f, m)
}

/// Apply Ledoit-Wolf / ridge shrinkage `F_α = (1 - α) F + (α τ) I` (`shrunkFisher` in Lean)
/// to a row-major `dim x dim` symmetric matrix `f`.
///
/// Guarantees:
/// - Exact symmetry (`shrunkFisher_isHermitian`),
/// - Strict SPD with floor `α τ ‖x‖₂² ≤ xᵀ F_α x` when `F` is PSD, `α ∈ (0, 1]`, `τ > 0`
///   (`shrunkFisher_posDef`, `shrunkFisher_quad_lower`),
/// - Exact trace preservation `tr(F_α) = tr(F)` when `τ = tr(F) / d` (`shrunkFisher_trace_preserved`).
///
/// # Panics
/// Panics if `f.len() != dim * dim`, `alpha` is not finite in `(0, 1]`, or `tau` is not finite `> 0`.
#[must_use]
pub fn shrunk_fisher(f: &[f64], dim: usize, alpha: f64, tau: f64) -> Vec<f64> {
    assert_eq!(f.len(), dim * dim, "shrunk_fisher matrix size mismatch");
    assert!(
        alpha.is_finite() && alpha > 0.0 && alpha <= 1.0,
        "shrunk_fisher requires finite alpha in (0, 1], got {alpha}"
    );
    assert!(
        tau.is_finite() && tau > 0.0,
        "shrunk_fisher requires finite tau > 0, got {tau}"
    );
    let keep = 1.0 - alpha;
    let diag_shift = alpha * tau;
    let mut out = vec![0.0_f64; dim * dim];
    for i in 0..dim {
        out[i * dim + i] = keep * f[i * dim + i] + diag_shift;
        for j in 0..i {
            let sym = 0.5 * (f[i * dim + j] + f[j * dim + i]);
            let v = keep * sym;
            out[i * dim + j] = v;
            out[j * dim + i] = v;
        }
    }
    out
}

/// Compute the Ledoit-Wolf optimally shrunk empirical Fisher matrix toward `(tr(F) / d) I`.
///
/// - Selects shrinkage intensity `α ∈ [min_alpha, 1.0]` using the sample-variance-to-target
///   Ledoit-Wolf ratio `φ̂ / γ̂` on outer products `g_k g_kᵀ`, clamped strictly into
///   `[min_alpha.clamp(1e-6, 1.0), 1.0]` so `α ∈ (0, 1]` always holds.
/// - Sets `τ = tr(F) / d` whenever `tr(F) > 0` (preserving `tr(F_α) = tr(F)` identically,
///   `shrunkFisher_trace_preserved`), falling back to `fallback_tau > 0` only when all
///   gradients are zero (`tr(F) == 0`) so the returned matrix is still strictly SPD.
#[must_use]
pub fn ledoit_wolf_shrunk_fisher(
    grads: &[Vec<f64>],
    dim: usize,
    min_alpha: f64,
    fallback_tau: f64,
) -> ShrunkFisher {
    let alpha_floor = if min_alpha.is_finite() {
        min_alpha.clamp(1e-6, 1.0)
    } else {
        DEFAULT_MIN_SHRINKAGE_ALPHA
    };
    let safe_fallback_tau = if fallback_tau.is_finite() && fallback_tau > 0.0 {
        fallback_tau
    } else {
        1.0
    };
    if dim == 0 {
        return ShrunkFisher {
            matrix: Vec::new(),
            dim: 0,
            n_samples: 0,
            alpha: 1.0,
            tau: safe_fallback_tau,
            raw_trace: 0.0,
            shrunk_trace: 0.0,
        };
    }

    let (f, m) = empirical_fisher(grads, dim);
    let raw_trace: f64 = (0..dim).map(|i| f[i * dim + i]).sum();
    let d_f = dim as f64;
    let mean_diag = raw_trace / d_f;

    let alpha = if m <= 1 || !raw_trace.is_finite() || raw_trace <= 0.0 {
        1.0
    } else {
        let m_f = m as f64;
        let norm_f_sq: f64 = f.iter().map(|&v| v * v).sum();
        let mut sum_norm4 = 0.0_f64;
        for g in grads {
            if g.len() == dim && simd::all_finite(g) {
                let n2 = simd::dot(g, g);
                sum_norm4 += n2 * n2;
            }
        }
        // Exact identity: ∑_k ‖g_k g_kᵀ - F‖_F² = ∑_k ‖g_k‖₂⁴ - m ‖F‖_F².
        let phi_hat = ((sum_norm4 / m_f) - norm_f_sq).max(0.0) / m_f;
        let gamma_hat = (norm_f_sq - d_f * mean_diag * mean_diag).max(0.0);
        if !phi_hat.is_finite() || !gamma_hat.is_finite() || gamma_hat <= 1e-30 * norm_f_sq.max(1.0)
        {
            1.0
        } else {
            (phi_hat / gamma_hat).clamp(alpha_floor, 1.0)
        }
    };

    let tau = if mean_diag.is_finite() && mean_diag > 0.0 {
        mean_diag
    } else {
        safe_fallback_tau
    };
    let matrix = shrunk_fisher(&f, dim, alpha, tau);
    let shrunk_trace: f64 = (0..dim).map(|i| matrix[i * dim + i]).sum();

    ShrunkFisher {
        matrix,
        dim,
        n_samples: m,
        alpha,
        tau,
        raw_trace,
        shrunk_trace,
    }
}

/// Compute the Ledoit-Wolf optimally shrunk empirical matrix toward unit identity `I` (`τ = 1.0`).
///
/// Used in `D`-whitened coordinates ([`fit_whitened_fisher_damped_metric`]) where `τ = 1.0`
/// prevents a dominant wide direction (`tr(F) / d ≫ 1` on strongly correlated targets) from
/// burying narrow eigenvalues, while preserving strict SPD (`shrunkFisher_posDef` with `τ = 1 > 0`,
/// quadratic-form floor `α ‖x‖₂² ≤ xᵀ F_α x`). Note that exact trace preservation holds only
/// for `τ = tr(F) / d` ([`ledoit_wolf_shrunk_fisher`]).
#[must_use]
pub fn ledoit_wolf_shrunk_fisher_to_identity(
    grads: &[Vec<f64>],
    dim: usize,
    min_alpha: f64,
) -> ShrunkFisher {
    let alpha_floor = if min_alpha.is_finite() {
        min_alpha.clamp(1e-6, 1.0)
    } else {
        DEFAULT_MIN_SHRINKAGE_ALPHA
    };
    if dim == 0 {
        return ShrunkFisher {
            matrix: Vec::new(),
            dim: 0,
            n_samples: 0,
            alpha: 1.0,
            tau: 1.0,
            raw_trace: 0.0,
            shrunk_trace: 0.0,
        };
    }

    let (f, m) = empirical_fisher(grads, dim);
    let raw_trace: f64 = (0..dim).map(|i| f[i * dim + i]).sum();
    let d_f = dim as f64;

    let alpha = if m <= 1 || !raw_trace.is_finite() || raw_trace <= 0.0 {
        1.0
    } else {
        let m_f = m as f64;
        let norm_f_sq: f64 = f.iter().map(|&v| v * v).sum();
        let mut sum_norm4 = 0.0_f64;
        for g in grads {
            if g.len() == dim && simd::all_finite(g) {
                let n2 = simd::dot(g, g);
                sum_norm4 += n2 * n2;
            }
        }
        // Exact Ledoit-Wolf identities for target `I` (`τ = 1.0`):
        //   ∑_k ‖g_k g_kᵀ - F‖_F² = ∑_k ‖g_k‖₂⁴ - m ‖F‖_F²
        //   ‖F - I‖_F²            = ‖F‖_F² - 2 tr(F) + d
        let phi_hat = ((sum_norm4 / m_f) - norm_f_sq).max(0.0) / m_f;
        let gamma_hat = (norm_f_sq - 2.0 * raw_trace + d_f).max(0.0);
        if !phi_hat.is_finite() || !gamma_hat.is_finite() || gamma_hat <= 1e-30 * norm_f_sq.max(1.0)
        {
            1.0
        } else {
            (phi_hat / gamma_hat).clamp(alpha_floor, 1.0)
        }
    };

    let matrix = shrunk_fisher(&f, dim, alpha, 1.0);
    let shrunk_trace: f64 = (0..dim).map(|i| matrix[i * dim + i]).sum();

    ShrunkFisher {
        matrix,
        dim,
        n_samples: m,
        alpha,
        tau: 1.0,
        raw_trace,
        shrunk_trace,
    }
}

/// Clipped power-law eigenvalue damping map `φ(λ) = max(lo, min(hi, max(λ, 0)^γ))`
/// (`clampEigen` in Lean).
///
/// For `0 < lo <= hi` and `γ >= 0`:
/// - `lo <= clamp_eigen(lo, hi, γ, λ) <= hi` (`clampEigen_bounds`),
/// - strictly positive (`clampEigen_pos`),
/// - monotone in `λ` (`clampEigen_mono`, including `clamp_eigen(..., +∞) == hi`),
/// - `clamp_eigen(lo, hi, γ, 1.0) == 1.0` whenever `lo <= 1.0 <= hi` (`clampEigen_one`).
#[inline]
#[must_use]
pub fn clamp_eigen(lo: f64, hi: f64, gamma: f64, lam: f64) -> f64 {
    if lam.is_nan() || lam <= 0.0 {
        return lo;
    }
    if lam.is_infinite() {
        return hi;
    }
    let powered = lam.powf(gamma);
    if powered.is_finite() {
        powered.min(hi).max(lo)
    } else if lam > 1.0 {
        hi
    } else {
        lo
    }
}

/// Flat-slice counterpart to [`ledoit_wolf_shrunk_fisher_to_identity`] avoiding `m` inner `Vec`
/// allocations for contiguous `m x dim` finite row-major buffers.
fn ledoit_wolf_shrunk_fisher_to_identity_flat(
    g_flat: &[f64],
    m: usize,
    dim: usize,
    min_alpha: f64,
) -> ShrunkFisher {
    let alpha_floor = if min_alpha.is_finite() {
        min_alpha.clamp(1e-6, 1.0)
    } else {
        DEFAULT_MIN_SHRINKAGE_ALPHA
    };
    if dim == 0 {
        return ShrunkFisher {
            matrix: Vec::new(),
            dim: 0,
            n_samples: 0,
            alpha: 1.0,
            tau: 1.0,
            raw_trace: 0.0,
            shrunk_trace: 0.0,
        };
    }

    let f = empirical_fisher_from_flat(g_flat, m, dim);
    let raw_trace: f64 = (0..dim).map(|i| f[i * dim + i]).sum();
    let d_f = dim as f64;

    let alpha = if m <= 1 || !raw_trace.is_finite() || raw_trace <= 0.0 {
        1.0
    } else {
        let m_f = m as f64;
        let norm_f_sq: f64 = f.iter().map(|&v| v * v).sum();
        let mut sum_norm4 = 0.0_f64;
        for row in g_flat.chunks_exact(dim) {
            let n2 = simd::dot(row, row);
            sum_norm4 += n2 * n2;
        }
        let phi_hat = ((sum_norm4 / m_f) - norm_f_sq).max(0.0) / m_f;
        let gamma_hat = (norm_f_sq - 2.0 * raw_trace + d_f).max(0.0);
        if !phi_hat.is_finite() || !gamma_hat.is_finite() || gamma_hat <= 1e-30 * norm_f_sq.max(1.0)
        {
            1.0
        } else {
            (phi_hat / gamma_hat).clamp(alpha_floor, 1.0)
        }
    };

    let matrix = shrunk_fisher(&f, dim, alpha, 1.0);
    let shrunk_trace: f64 = (0..dim).map(|i| matrix[i * dim + i]).sum();

    ShrunkFisher {
        matrix,
        dim,
        n_samples: m,
        alpha,
        tau: 1.0,
        raw_trace,
        shrunk_trace,
    }
}

/// Invert a row-major lower-triangular matrix `L` (`L_{ii} > 0`), returning row-major `L⁻¹`.
fn invert_lower_triangular(l: &[f64], dim: usize) -> Option<Vec<f64>> {
    if dim == 0 || l.len() != dim * dim {
        return None;
    }
    for i in 0..dim {
        let diag = l[i * dim + i];
        if !diag.is_finite() || diag <= 1e-15 {
            return None;
        }
        for j in 0..=i {
            if !l[i * dim + j].is_finite() {
                return None;
            }
        }
    }
    if dim >= FAER_FISHER_MIN_DIM {
        let mut l_inv = vec![0.0_f64; dim * dim];
        faer_invert_lower(
            MatMut::from_row_major_slice_mut(&mut l_inv, dim, dim),
            MatRef::from_row_major_slice(l, dim, dim),
            Par::Seq,
        );
        simd::vzeroupper();
        for i in 0..dim {
            for j in (i + 1)..dim {
                l_inv[i * dim + j] = 0.0;
            }
        }
        return simd::all_finite(&l_inv).then_some(l_inv);
    }
    let mut l_inv = vec![0.0_f64; dim * dim];
    let mut col = vec![0.0_f64; dim];
    for c in 0..dim {
        col.fill(0.0);
        col[c] = 1.0;
        linalg::solve_lower(l, dim, &mut col);
        for r in c..dim {
            let v = col[r];
            if !v.is_finite() {
                return None;
            }
            l_inv[r * dim + c] = v;
        }
    }
    Some(l_inv)
}

/// Multiply two row-major `dim x dim` matrices `C = A * B` sequentially (`Par::Seq`).
fn matmul_sq(a: &[f64], b: &[f64], dim: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; dim * dim];
    if dim >= 16 {
        let a_ref = MatRef::from_row_major_slice(a, dim, dim);
        let b_ref = MatRef::from_row_major_slice(b, dim, dim);
        let mut c_mat = Mat::<f64>::zeros(dim, dim);
        faer::linalg::matmul::matmul(c_mat.as_mut(), Accum::Replace, a_ref, b_ref, 1.0, Par::Seq);
        for i in 0..dim {
            for j in 0..dim {
                out[i * dim + j] = c_mat[(i, j)];
            }
        }
    } else {
        for i in 0..dim {
            for k in 0..dim {
                let aik = a[i * dim + k];
                if aik == 0.0 {
                    continue;
                }
                for j in 0..dim {
                    out[i * dim + j] += aik * b[k * dim + j];
                }
            }
        }
    }
    out
}

/// Compute symmetric Gram matrix `C * Cᵀ` for row-major `dim x dim` matrix `C` (`Par::Seq`).
fn gram_cct(c: &[f64], dim: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; dim * dim];
    if dim >= FAER_FISHER_MIN_DIM {
        let c_ref = MatRef::from_row_major_slice(c, dim, dim);
        let mut g_mat = Mat::<f64>::zeros(dim, dim);
        tri_matmul::matmul(
            g_mat.as_mut(),
            BlockStructure::TriangularLower,
            Accum::Replace,
            c_ref,
            BlockStructure::Rectangular,
            c_ref.transpose(),
            BlockStructure::Rectangular,
            1.0,
            Par::Seq,
        );
        simd::vzeroupper();
        for i in 0..dim {
            out[i * dim + i] = g_mat[(i, i)];
            for j in 0..i {
                let v = g_mat[(i, j)];
                out[i * dim + j] = v;
                out[j * dim + i] = v;
            }
        }
    } else if dim >= 16 {
        let c_ref = MatRef::from_row_major_slice(c, dim, dim);
        let mut g_mat = Mat::<f64>::zeros(dim, dim);
        faer::linalg::matmul::matmul(
            g_mat.as_mut(),
            Accum::Replace,
            c_ref,
            c_ref.transpose(),
            1.0,
            Par::Seq,
        );
        for i in 0..dim {
            out[i * dim + i] = g_mat[(i, i)];
            for j in 0..i {
                let v = 0.5 * (g_mat[(i, j)] + g_mat[(j, i)]);
                out[i * dim + j] = v;
                out[j * dim + i] = v;
            }
        }
    } else {
        for i in 0..dim {
            for j in 0..=i {
                let mut sum = 0.0_f64;
                for k in 0..dim {
                    sum += c[i * dim + k] * c[j * dim + k];
                }
                out[i * dim + j] = sum;
                out[j * dim + i] = sum;
            }
        }
    }
    out
}

/// Shared implementation of [`generalized_damped_metric`] with optional `precision` Gram skip
/// (used by [`fit_whitened_fisher_damped_metric`], which only consumes `inv_mass`, `damped_eigs`,
/// and — only when `max_raw_gen_eig > 512` — the pencil eigenvectors `Q`).
#[allow(clippy::too_many_lines)]
fn generalized_damped_metric_impl(
    base_chol_l: &[f64],
    fisher: &[f64],
    dim: usize,
    lo: f64,
    hi: f64,
    gamma: f64,
    compute_precision: bool,
) -> Option<(GeneralizedDampedMetric, Vec<f64>)> {
    if dim == 0
        || base_chol_l.len() != dim * dim
        || fisher.len() != dim * dim
        || !lo.is_finite()
        || !hi.is_finite()
        || !gamma.is_finite()
        || lo <= 0.0
        || lo > hi
        || gamma < 0.0
        || !simd::all_finite(fisher)
    {
        return None;
    }

    // Extract clean lower-triangular `L` and invert to `L⁻¹`.
    let mut l_clean = vec![0.0_f64; dim * dim];
    let mut log_det_base = 0.0_f64;
    for i in 0..dim {
        let diag = base_chol_l[i * dim + i];
        if !diag.is_finite() || diag <= 1e-15 {
            return None;
        }
        log_det_base += 2.0 * diag.ln();
        for j in 0..=i {
            let v = base_chol_l[i * dim + j];
            if !v.is_finite() {
                return None;
            }
            l_clean[i * dim + j] = v;
        }
    }
    let l_inv = invert_lower_triangular(&l_clean, dim)?;

    // Symmetrize `F` explicitly before whitening.
    let mut f_sym = vec![0.0_f64; dim * dim];
    for i in 0..dim {
        f_sym[i * dim + i] = fisher[i * dim + i];
        for j in 0..i {
            let v = 0.5 * (fisher[i * dim + j] + fisher[j * dim + i]);
            f_sym[i * dim + j] = v;
            f_sym[j * dim + i] = v;
        }
    }

    // Whitened Fisher `A = L⁻¹ F (L⁻¹)ᵀ`.
    let l_inv_t: Vec<f64> = {
        let mut t = vec![0.0_f64; dim * dim];
        for i in 0..dim {
            for j in 0..dim {
                t[j * dim + i] = l_inv[i * dim + j];
            }
        }
        t
    };
    let a = if dim >= FAER_FISHER_MIN_DIM {
        let l_inv_ref = MatRef::from_row_major_slice(&l_inv, dim, dim);
        let f_ref = MatRef::from_row_major_slice(&f_sym, dim, dim);
        let mut tmp = Mat::<f64>::zeros(dim, dim);
        tri_matmul::matmul(
            tmp.as_mut(),
            BlockStructure::Rectangular,
            Accum::Replace,
            l_inv_ref,
            BlockStructure::TriangularLower,
            f_ref,
            BlockStructure::Rectangular,
            1.0,
            Par::Seq,
        );
        let mut a_mat = Mat::<f64>::zeros(dim, dim);
        tri_matmul::matmul(
            a_mat.as_mut(),
            BlockStructure::TriangularLower,
            Accum::Replace,
            tmp.as_ref(),
            BlockStructure::Rectangular,
            l_inv_ref.transpose(),
            BlockStructure::TriangularUpper,
            1.0,
            Par::Seq,
        );
        simd::vzeroupper();
        let mut a_row = vec![0.0_f64; dim * dim];
        for i in 0..dim {
            a_row[i * dim + i] = a_mat[(i, i)];
            for j in 0..i {
                let v = a_mat[(i, j)];
                a_row[i * dim + j] = v;
                a_row[j * dim + i] = v;
            }
        }
        a_row
    } else {
        let tmp = matmul_sq(&l_inv, &f_sym, dim);
        let mut a_row = matmul_sq(&tmp, &l_inv_t, dim);
        for i in 0..dim {
            for j in 0..i {
                let v = 0.5 * (a_row[i * dim + j] + a_row[j * dim + i]);
                a_row[i * dim + j] = v;
                a_row[j * dim + i] = v;
            }
        }
        a_row
    };
    if !simd::all_finite(&a) {
        return None;
    }

    // Symmetric eigendecomposition `A = Q diag(λ) Qᵀ` (eigenvector `k` in column `k` of `Q`).
    let (raw_gen_eigs, q) = linalg::sym_eig(&a, dim);
    if raw_gen_eigs.len() != dim
        || q.len() != dim * dim
        || !simd::all_finite(&raw_gen_eigs)
        || !simd::all_finite(&q)
    {
        return None;
    }

    let mut damped_eigs = Vec::with_capacity(dim);
    let mut sqrt_damped = Vec::with_capacity(dim);
    let mut inv_sqrt_damped = Vec::with_capacity(dim);
    let mut log_det_damped = 0.0_f64;
    for &lam in &raw_gen_eigs {
        let phi = clamp_eigen(lo, hi, gamma, lam);
        if !phi.is_finite() || phi <= 0.0 {
            return None;
        }
        let s = phi.sqrt();
        damped_eigs.push(phi);
        sqrt_damped.push(s);
        inv_sqrt_damped.push(s.recip());
        log_det_damped += phi.ln();
    }

    // Factorized congruence reconstruction:
    // - `C_fwd = L Q diag(φ^{1/2})`  => `M_full    = C_fwd C_fwdᵀ = L D Lᵀ`
    // - `C_inv = L⁻ᵀ Q diag(φ^{-1/2})` => `M_full⁻¹ = C_inv C_invᵀ = L⁻ᵀ D⁻¹ L⁻¹`
    let precision = if compute_precision {
        let mut c_fwd = matmul_sq(&l_clean, &q, dim);
        for i in 0..dim {
            for k in 0..dim {
                c_fwd[i * dim + k] *= sqrt_damped[k];
            }
        }
        let p = gram_cct(&c_fwd, dim);
        if !simd::all_finite(&p) {
            return None;
        }
        p
    } else {
        Vec::new()
    };
    let mut c_inv = matmul_sq(&l_inv_t, &q, dim);
    for i in 0..dim {
        for k in 0..dim {
            c_inv[i * dim + k] *= inv_sqrt_damped[k];
        }
    }
    let inv_mass = gram_cct(&c_inv, dim);
    if !simd::all_finite(&inv_mass) {
        return None;
    }

    Some((
        GeneralizedDampedMetric {
            dim,
            precision,
            inv_mass,
            raw_gen_eigs,
            damped_eigs,
            log_det_base,
            log_det_precision: log_det_base + log_det_damped,
        },
        q,
    ))
}

/// Compute the pulled-back generalized-eigenvalue spectrally damped precision metric
/// `M_full = L * dampedMatrix(L⁻¹ F L⁻ᵀ, lo, hi, γ) * Lᵀ` and its exact inverse
/// `M_full⁻¹ = L⁻ᵀ * dampedMatrixInv(L⁻¹ F L⁻ᵀ, lo, hi, γ) * L⁻¹`
/// (`generalizedDampedMetric` in Lean).
///
/// Arguments:
/// - `base_chol_l`: row-major `dim x dim` invertible lower-triangular Cholesky factor `L`
///   of the base SPD precision metric `B = L Lᵀ` (`L_{ii} > 0`).
/// - `fisher`: row-major `dim x dim` symmetric Fisher matrix `F`.
/// - `lo`, `hi`, `gamma`: spectral damping bounds (`0 < lo <= hi`, `gamma >= 0`).
///
/// Returns `None` if dimensions mismatch, parameters violate preconditions, `L` is singular,
/// or any intermediate value is non-finite.
#[must_use]
pub fn generalized_damped_metric(
    base_chol_l: &[f64],
    fisher: &[f64],
    dim: usize,
    lo: f64,
    hi: f64,
    gamma: f64,
) -> Option<GeneralizedDampedMetric> {
    generalized_damped_metric_impl(base_chol_l, fisher, dim, lo, hi, gamma, true)
        .map(|(damped, _)| damped)
}

/// Extract the row-major lower-triangular Cholesky factor `L` of the base SPD precision
/// matrix `B = M_base = Σ_base⁻¹` (`L Lᵀ = B`) for any [`LowRankDiagMetric`] with
/// `1 <= d <= MAX_DENSE_SPD_DIM`.
#[must_use]
pub fn extract_base_precision_cholesky(base: &LowRankDiagMetric) -> Option<Vec<f64>> {
    let d = base.dim();
    if d == 0 || d > MAX_DENSE_SPD_DIM {
        return None;
    }
    if base.is_diagonal() {
        let mut l = vec![0.0_f64; d * d];
        for (i, &v) in base.inv_mass_diag().iter().enumerate() {
            if !v.is_finite() || v <= 0.0 {
                return None;
            }
            l[i * d + i] = v.sqrt().recip();
        }
        return Some(l);
    }

    // Build `M^{1/2}` columns using `apply_sqrt_mass` (satisfies `M = M^{1/2} (M^{1/2})ᵀ = B`).
    let mut e = vec![0.0_f64; d];
    let mut col = vec![0.0_f64; d];
    let mut m_half = vec![0.0_f64; d * d];
    for j in 0..d {
        e[j] = 1.0;
        base.apply_sqrt_mass(&e, &mut col);
        e[j] = 0.0;
        for i in 0..d {
            if !col[i].is_finite() {
                return None;
            }
            m_half[i * d + j] = col[i];
        }
    }
    let mut b_mat = gram_cct(&m_half, d);
    numenomics_ir::linalg::cholesky_f64(&mut b_mat, d).ok()?;
    for i in 0..d {
        if !b_mat[i * d + i].is_finite() || b_mat[i * d + i] <= 1e-15 {
            return None;
        }
        for j in (i + 1)..d {
            b_mat[i * d + j] = 0.0;
        }
    }
    Some(b_mat)
}

/// Convert a row-major `dim x dim` strictly SPD inverse-mass matrix `Σ = M⁻¹` into a
/// [`LowRankDiagMetric`] (`diagonal` for `dim == 1`, `from_dense_cholesky` for
/// `2 <= dim <= MAX_DENSE_SPD_DIM`).
#[must_use]
pub fn inv_mass_to_low_rank_metric(inv_mass: &[f64], dim: usize) -> Option<LowRankDiagMetric> {
    if dim == 0 || inv_mass.len() != dim * dim || dim > MAX_DENSE_SPD_DIM {
        return None;
    }
    if dim == 1 {
        let v = inv_mass[0];
        return (v.is_finite() && v > 0.0).then(|| LowRankDiagMetric::diagonal(&[v]));
    }
    let mut diag = vec![0.0_f64; dim];
    for i in 0..dim {
        let v = inv_mass[i * dim + i];
        if !v.is_finite() || v <= 0.0 {
            return None;
        }
        diag[i] = v;
    }
    let inv_sqrt: Vec<f64> = diag.iter().map(|v| v.sqrt().recip()).collect();
    let mut corr = vec![0.0_f64; dim * dim];
    for i in 0..dim {
        corr[i * dim + i] = 1.0;
        for j in 0..i {
            let sym = 0.5 * (inv_mass[i * dim + j] + inv_mass[j * dim + i]);
            let v = (sym * inv_sqrt[i] * inv_sqrt[j]).clamp(-0.999_999, 0.999_999);
            if !v.is_finite() {
                return None;
            }
            corr[i * dim + j] = v;
            corr[j * dim + i] = v;
        }
    }
    numenomics_ir::linalg::cholesky_f64(&mut corr, dim).ok()?;
    for i in 0..dim {
        for j in (i + 1)..dim {
            corr[i * dim + j] = 0.0;
        }
    }
    let out = LowRankDiagMetric::from_dense_cholesky(&diag, &corr);
    out.has_dense().then_some(out)
}

/// Promote a base [`LowRankDiagMetric`] using Ledoit-Wolf shrunk empirical Fisher estimation
/// and clipped generalized-eigenvalue spectral damping (`Cascade.Metrics.FisherDamping`).
///
/// Activates for `2 <= dim <= max_dense_dim.min(MAX_DENSE_SPD_DIM)` when `cfg.enabled`,
/// `cfg.is_valid()`, and at least `min_samples` (`16`) finite gradient samples are present.
/// Returns `None` if preconditions are unmet or any factorization fails (caller keeps `base`).
#[must_use]
pub fn promote_metric_with_fisher_damping(
    base: &LowRankDiagMetric,
    grads: &[Vec<f64>],
    cfg: &FisherDampingConfig,
    max_dense_dim: usize,
) -> Option<PromotedFisherMetric> {
    if !cfg.enabled || !cfg.is_valid() {
        return None;
    }
    let dim = base.dim();
    let dense_cap = max_dense_dim.min(MAX_DENSE_SPD_DIM);
    if dim < 2 || dim > dense_cap || grads.len() < 16 {
        return None;
    }

    let shrunk = ledoit_wolf_shrunk_fisher(grads, dim, cfg.min_alpha, cfg.fallback_tau);
    if shrunk.n_samples < 16 || !shrunk.raw_trace.is_finite() || shrunk.raw_trace <= 0.0 {
        return None;
    }

    let l_base = extract_base_precision_cholesky(base)?;
    let damped =
        generalized_damped_metric(&l_base, &shrunk.matrix, dim, cfg.lo, cfg.hi, cfg.gamma)?;

    let mut min_eig = f64::INFINITY;
    let mut max_eig = 0.0_f64;
    let mut max_dev = 0.0_f64;
    for &phi in &damped.damped_eigs {
        min_eig = min_eig.min(phi);
        max_eig = max_eig.max(phi);
        max_dev = max_dev.max((phi - 1.0).abs());
    }

    // Preserve exact diagonal fast path when `base` is diagonal and the whitened Fisher is
    // already numerically indistinguishable from the identity (`F == B` fixed point).
    let metric = if base.is_diagonal() && max_dev < 1e-6 {
        base.clone()
    } else {
        inv_mass_to_low_rank_metric(&damped.inv_mass, dim)?
    };

    let max_raw_gen_eig = damped.raw_gen_eigs.iter().copied().fold(0.0_f64, f64::max);
    let hi_clipped = damped
        .raw_gen_eigs
        .iter()
        .filter(|&&lam| !lam.is_finite() || lam.max(0.0).powf(cfg.gamma) > cfg.hi)
        .count();
    #[allow(clippy::cast_precision_loss)]
    let hi_clipped_frac = hi_clipped as f64 / (dim as f64);

    Some(PromotedFisherMetric {
        metric,
        shrinkage_alpha: shrunk.alpha,
        n_samples: shrunk.n_samples,
        min_damped_eig: min_eig,
        max_damped_eig: max_eig,
        max_raw_gen_eig,
        hi_clipped_frac,
        top_pencil_bimodal_eta2: 0.0,
        top_pencil_interior_gap: 0.0,
        pencil_multimodality_checked: false,
    })
}

/// Fit a scale-equivariant, Ledoit-Wolf shrunk, generalized-eigenvalue spectrally damped
/// dense Fisher metric from paired warmup `(positions, grads)` and diagonal inverse-mass
/// scales `inv_mass_diag` (`D`).
///
/// Works in `D`-whitened coordinates (`u_k = D^{-1/2}(q_k - q̄)`, `v_k = D^{1/2}(g_k - ḡ)`)
/// using unit identity target `τ = 1.0` ([`ledoit_wolf_shrunk_fisher_to_identity`]), which is
/// strictly equivariant under arbitrary diagonal coordinate rescaling and prevents a wide
/// correlated direction (`tr / d ≫ 1`) from burying narrow eigenvalues:
/// 1. Shrinks whitened position covariance `C_u = shrunkFisher(α_u, 1.0, (1/m) ∑ u_k u_kᵀ)`
///    (strictly SPD via `shrunkFisher_posDef` with `τ = 1 > 0`) and sets base precision
///    `B_u = C_u⁻¹ = L_u L_uᵀ`.
/// 2. Shrinks whitened empirical Fisher `F_v = shrunkFisher(α_v, 1.0, (1/m) ∑ v_k v_kᵀ)`
///    (strictly SPD via `shrunkFisher_posDef` with `τ = 1 > 0`).
/// 3. Applies [`generalized_damped_metric`] to `(L_u, F_v)` with `(lo, hi, γ)` (`γ = 0.5`
///    recovers the exact Riemannian geometric mean `C_u # F_v⁻¹` inside `[lo, hi]` without
///    double-counting `F_v`, while clamping generalized Fisher excursions into `[lo, hi]`).
/// 4. Pulls back `M⁻¹ = D^{1/2} M_{u,full}⁻¹ D^{1/2}` (preserving exact primal and inverse
///    Rayleigh sandwiches relative to `B = D^{-1/2} B_u D^{-1/2}` and `Σ_base = D^{1/2} C_u D^{1/2}`).
///
/// Note: exact trace preservation (`shrunkFisher_trace_preserved`) applies specifically to
/// `τ = tr(F) / d` ([`ledoit_wolf_shrunk_fisher`]); this whitened path uses `τ = 1.0`.
///
/// Returns `None` when disabled, invalid config, dimension outside `2..=max_dense_dim.min(MAX_DENSE_SPD_DIM)`,
/// or insufficient finite paired samples (`n < (3 * dim).max(48)`).
#[must_use]
pub fn fit_whitened_fisher_damped_metric(
    positions: &[Vec<f64>],
    grads: &[Vec<f64>],
    inv_mass_diag: &[f64],
    cfg: &FisherDampingConfig,
    max_dense_dim: usize,
) -> Option<PromotedFisherMetric> {
    if !cfg.enabled || !cfg.is_valid() {
        return None;
    }
    let dim = inv_mass_diag.len();
    let dense_cap = max_dense_dim.min(MAX_DENSE_SPD_DIM);
    let min_samples = (3 * dim).max(48);
    if dim < 2 || dim > dense_cap || positions.len() != grads.len() || positions.len() < min_samples
    {
        return None;
    }
    if inv_mass_diag.iter().any(|&v| !v.is_finite() || v <= 0.0) {
        return None;
    }

    let valid_idx: Vec<usize> = (0..positions.len())
        .filter(|&t| {
            positions[t].len() == dim
                && grads[t].len() == dim
                && simd::all_finite(&positions[t])
                && simd::all_finite(&grads[t])
        })
        .collect();
    let n = valid_idx.len();
    if n < min_samples {
        return None;
    }

    // Compute centered & outlier-winsorized whitened samples (matching `nuts.rs`'s
    // `prepare_whitened_history_with_norms` single-spike guard so heavy tails / funnel
    // necks cannot corrupt `trace(F_v)` or `C_u` before exact Lean-contract shrinkage).
    let n_f = n as f64;
    let inv_n = n_f.recip();
    let mut mean_q = vec![0.0_f64; dim];
    let mut mean_g = vec![0.0_f64; dim];
    for &t in &valid_idx {
        for j in 0..dim {
            mean_q[j] += positions[t][j];
            mean_g[j] += grads[t][j];
        }
    }
    for j in 0..dim {
        mean_q[j] *= inv_n;
        mean_g[j] *= inv_n;
    }

    // Detect single-sample dominance (> 50% of total sum-of-squares) on any coordinate of
    // `q` or `g`, and winsorize dominated coordinates to `median ± 6 * MAD_sigma`.
    let spike_thresh = 0.5 * ((n_f - 1.0) / n_f);
    let q_bounds = detect_spike_bounds(positions, &valid_idx, &mean_q, dim, spike_thresh);
    let g_bounds = detect_spike_bounds(grads, &valid_idx, &mean_g, dim, spike_thresh);

    // Recompute means on winsorized coordinates when any coordinate had a spike.
    for j in 0..dim {
        if let Some((lo_b, hi_b)) = q_bounds[j] {
            let mut s = 0.0_f64;
            for &t in &valid_idx {
                s += positions[t][j].clamp(lo_b, hi_b);
            }
            mean_q[j] = s * inv_n;
        }
        if let Some((lo_b, hi_b)) = g_bounds[j] {
            let mut s = 0.0_f64;
            for &t in &valid_idx {
                s += grads[t][j].clamp(lo_b, hi_b);
            }
            mean_g[j] = s * inv_n;
        }
    }

    let sqrt_d: Vec<f64> = inv_mass_diag.iter().map(|v| v.sqrt()).collect();
    let inv_sqrt_d: Vec<f64> = sqrt_d.iter().map(|s| s.recip()).collect();

    let mut u_flat = vec![0.0_f64; n * dim];
    let mut v_flat = vec![0.0_f64; n * dim];
    for (row_idx, &t) in valid_idx.iter().enumerate() {
        let q_row = &positions[t];
        let g_row = &grads[t];
        let u_row = &mut u_flat[row_idx * dim..(row_idx + 1) * dim];
        let v_row = &mut v_flat[row_idx * dim..(row_idx + 1) * dim];
        for j in 0..dim {
            let qj = match q_bounds[j] {
                Some((lo_b, hi_b)) => q_row[j].clamp(lo_b, hi_b),
                None => q_row[j],
            };
            let gj = match g_bounds[j] {
                Some((lo_b, hi_b)) => g_row[j].clamp(lo_b, hi_b),
                None => g_row[j],
            };
            u_row[j] = (qj - mean_q[j]) * inv_sqrt_d[j];
            v_row[j] = (gj - mean_g[j]) * sqrt_d[j];
        }
    }

    // Shrink toward unit identity `τ = 1.0` in `D`-whitened space (`shrunkFisher_posDef`
    // holds for every `τ > 0`): prevents `tr/d ≫ 1` on strongly correlated targets from
    // inflating the narrow eigenvalue, while retaining exact primal/inverse Rayleigh sandwiches.
    let shrunk_u = ledoit_wolf_shrunk_fisher_to_identity_flat(&u_flat, n, dim, cfg.min_alpha);
    let shrunk_v = ledoit_wolf_shrunk_fisher_to_identity_flat(&v_flat, n, dim, cfg.min_alpha);
    if !shrunk_u.raw_trace.is_finite()
        || shrunk_u.raw_trace <= 0.0
        || !shrunk_v.raw_trace.is_finite()
        || shrunk_v.raw_trace <= 0.0
    {
        return None;
    }

    // Factor `C_u = L_cu L_cuᵀ`, invert to `B_u = C_u⁻¹`, and Cholesky-factor `B_u = L_u L_uᵀ`.
    let mut l_cu = shrunk_u.matrix;
    numenomics_ir::linalg::cholesky_f64(&mut l_cu, dim).ok()?;
    for i in 0..dim {
        if !l_cu[i * dim + i].is_finite() || l_cu[i * dim + i] <= 1e-15 {
            return None;
        }
        for j in (i + 1)..dim {
            l_cu[i * dim + j] = 0.0;
        }
    }
    let mut b_u = linalg::chol_inverse(&l_cu, dim);
    numenomics_ir::linalg::cholesky_f64(&mut b_u, dim).ok()?;
    for i in 0..dim {
        if !b_u[i * dim + i].is_finite() || b_u[i * dim + i] <= 1e-15 {
            return None;
        }
        for j in (i + 1)..dim {
            b_u[i * dim + j] = 0.0;
        }
    }

    let (damped, q_pencil) = generalized_damped_metric_impl(
        &b_u,
        &shrunk_v.matrix,
        dim,
        cfg.lo,
        cfg.hi,
        cfg.gamma,
        false,
    )?;

    let mut min_eig = f64::INFINITY;
    let mut max_eig = 0.0_f64;
    for &phi in &damped.damped_eigs {
        min_eig = min_eig.min(phi);
        max_eig = max_eig.max(phi);
    }
    let m_u_inv = damped.inv_mass;

    // Pull back to original coordinates: `M⁻¹ = D^{1/2} M_{u,inv} D^{1/2}`.
    // If `M_{u,inv}` is already close to identity (max eigenvalue deviation < 0.05), keep
    // the zero-overhead diagonal fast path.
    let m_u_eigs = linalg::sym_eigvals(&m_u_inv, dim);
    let max_m_u_dev = m_u_eigs
        .iter()
        .map(|&e| (e - 1.0).abs())
        .fold(0.0_f64, f64::max);
    let metric = if max_m_u_dev.is_finite() && max_m_u_dev < 0.05 {
        LowRankDiagMetric::diagonal(inv_mass_diag)
    } else {
        let mut inv_mass_orig = vec![0.0_f64; dim * dim];
        for i in 0..dim {
            for j in 0..=i {
                let val = sqrt_d[i] * m_u_inv[i * dim + j] * sqrt_d[j];
                inv_mass_orig[i * dim + j] = val;
                inv_mass_orig[j * dim + i] = val;
            }
        }
        inv_mass_to_low_rank_metric(&inv_mass_orig, dim)?
    };

    let max_raw_gen_eig = damped.raw_gen_eigs.iter().copied().fold(0.0_f64, f64::max);
    let hi_clipped = damped
        .raw_gen_eigs
        .iter()
        .filter(|&&lam| !lam.is_finite() || lam.max(0.0).powf(cfg.gamma) > cfg.hi)
        .count();
    #[allow(clippy::cast_precision_loss)]
    let hi_clipped_frac = hi_clipped as f64 / (dim as f64);

    // Zero-overhead gate on normal targets: only project onto top offending pencil
    // eigenvectors when `max_raw_gen_eig > 512.0` to separate genuine multimodal clusters
    // from strictly unimodal curved ridges. If `n < PENCIL_MIN_SAMPLES`, fail closed via
    // `pencil_multimodality_checked = false`.
    let (top_pencil_bimodal_eta2, top_pencil_interior_gap, pencil_multimodality_checked) =
        if max_raw_gen_eig > PENCIL_MAX_GEN_EIG_THRESH {
            if n >= PENCIL_MIN_SAMPLES {
                let (eta2, gap) = top_pencil_multimodality(
                    &damped.raw_gen_eigs,
                    &q_pencil,
                    &b_u,
                    &u_flat,
                    n,
                    dim,
                );
                (eta2, gap, true)
            } else {
                (0.0, 0.0, false)
            }
        } else {
            (0.0, 0.0, true)
        };

    Some(PromotedFisherMetric {
        metric,
        shrinkage_alpha: shrunk_v.alpha,
        n_samples: n,
        min_damped_eig: min_eig,
        max_damped_eig: max_eig,
        max_raw_gen_eig,
        hi_clipped_frac,
        top_pencil_bimodal_eta2,
        top_pencil_interior_gap,
        pencil_multimodality_checked,
    })
}

/// Detect coordinates dominated by a single extreme tail/neck spike (`max_sq > spike_thresh * m2`)
/// and compute robust `[median - 6 * MAD_sigma, median + 6 * MAD_sigma]` winsorization bounds.
fn detect_spike_bounds(
    samples: &[Vec<f64>],
    valid_idx: &[usize],
    means: &[f64],
    dim: usize,
    spike_thresh: f64,
) -> Vec<Option<(f64, f64)>> {
    let n = valid_idx.len();
    let mut m2 = vec![0.0_f64; dim];
    let mut max_sq = vec![0.0_f64; dim];
    for &t in valid_idx {
        let row = &samples[t];
        for j in 0..dim {
            let d = row[j] - means[j];
            let sq = d * d;
            m2[j] += sq;
            if sq > max_sq[j] {
                max_sq[j] = sq;
            }
        }
    }
    let mut bounds = vec![None; dim];
    let mut vals = Vec::new();
    let mut devs = Vec::new();
    for j in 0..dim {
        if means[j].is_finite() && (!m2[j].is_finite() || max_sq[j] > spike_thresh * m2[j]) {
            vals.clear();
            vals.extend(valid_idx.iter().map(|&t| samples[t][j]));
            vals.sort_by(f64::total_cmp);
            let med = if n % 2 == 1 {
                vals[n / 2]
            } else {
                0.5 * (vals[n / 2 - 1] + vals[n / 2])
            };
            devs.clear();
            devs.extend(vals.iter().map(|&x| (x - med).abs()));
            devs.sort_by(f64::total_cmp);
            let mad = if n % 2 == 1 {
                devs[n / 2]
            } else {
                0.5 * (devs[n / 2 - 1] + devs[n / 2])
            };
            let sigma = (1.4826 * mad).max(1e-6);
            if med.is_finite() && sigma.is_finite() {
                bounds[j] = Some((med - 6.0 * sigma, med + 6.0 * sigma));
            }
        }
    }
    bounds
}

/// Warmup disagreement predicate matching `disagrees` / `disagreesRat` in `FisherDamping.lean`:
/// returns `true` when `rhat > rhat_max || scale_ratio > scale_ratio_max` (or if either
/// diagnostic is non-finite, failing safely to disagreement).
#[inline]
#[must_use]
pub fn warmup_disagrees(rhat: f64, rhat_max: f64, scale_ratio: f64, scale_ratio_max: f64) -> bool {
    !(rhat.is_finite()
        && rhat <= rhat_max
        && scale_ratio.is_finite()
        && scale_ratio <= scale_ratio_max)
}

/// Default warmup disagreement predicate matching `defaultDisagreesRat` in `FisherDamping.lean`:
/// `rhat > 1.03 || scale_ratio > 1.5`.
#[inline]
#[must_use]
pub fn default_warmup_disagrees(rhat: f64, scale_ratio: f64) -> bool {
    warmup_disagrees(
        rhat,
        DEFAULT_DISAGREE_RHAT_MAX,
        scale_ratio,
        DEFAULT_DISAGREE_SCALE_RATIO_MAX,
    )
}

/// Capped warmup scheduler matching `runWarmup` in `FisherDamping.lean`:
/// executes `base_windows` mandatory windows, then at most `max_extra_windows` extra windows
/// while `check_disagrees(&hist)` returns `true`.
///
/// Proved invariants (`warmup_total_eq_base_add_extra`, `warmup_extra_le_max`,
/// `warmup_terminates_bounded`, `warmup_no_overhead_when_clean`,
/// `warmup_stops_clean_or_at_cap`):
/// - `result.total_windows == base_windows + result.extra_windows`,
/// - `result.extra_windows <= max_extra_windows`,
/// - `result.total_windows <= base_windows + max_extra_windows`,
/// - zero extra windows when `!check_disagrees` holds after base windows.
pub fn run_capped_warmup_schedule<H, S, C>(
    base_windows: usize,
    max_extra_windows: usize,
    init_hist: H,
    mut step: S,
    mut check_disagrees: C,
) -> WarmupScheduleResult<H>
where
    S: FnMut(usize, H) -> H,
    C: FnMut(&H) -> bool,
{
    let mut hist = init_hist;
    for w in 0..base_windows {
        hist = step(w, hist);
    }
    let mut extra = 0_usize;
    while extra < max_extra_windows && check_disagrees(&hist) {
        hist = step(base_windows + extra, hist);
        extra += 1;
    }
    WarmupScheduleResult {
        total_windows: base_windows + extra,
        extra_windows: extra,
        final_history: hist,
    }
}

/// Sample standard deviation of a slice (`n >= 2`).
fn sample_sd(xs: &[f64]) -> Option<f64> {
    if xs.len() < 2 {
        return None;
    }
    let n_f = xs.len() as f64;
    let mut mean = 0.0_f64;
    for &x in xs {
        if !x.is_finite() {
            return None;
        }
        mean += x;
    }
    mean /= n_f;
    let mut ss = 0.0_f64;
    for &x in xs {
        let d = x - mean;
        ss += d * d;
    }
    let var = ss / (n_f - 1.0);
    (var.is_finite() && var >= 0.0).then(|| var.sqrt())
}

/// Measure cross-chain warmup disagreement diagnostics (`max_rhat`, `scale_ratio`) across
/// active pooled warmup chains before resetting adapters or freezing the final metric.
///
/// Requires `states.len() >= 2` and at least `16` finite draws per chain. Returns `None`
/// when insufficient multi-chain warmup history is available (e.g., single-chain runs or
/// ultra-tight capped budgets).
#[must_use]
pub fn measure_warmup_disagreement(
    states: &[PooledChainState],
    symmetry: Option<&CoordinateSymmetry>,
    metric_shift_ratio: f64,
) -> Option<WarmupDisagreementMetrics> {
    if states.len() < 2 {
        return None;
    }

    // 1. Log-density split-Rhat across chains.
    let lp_min = states.iter().map(|s| s.window_lps.len()).min().unwrap_or(0);
    let lp_rhat = if lp_min >= 16 {
        let lp_tails: Vec<&[f64]> = states
            .iter()
            .map(|s| &s.window_lps[s.window_lps.len() - lp_min..])
            .collect();
        if lp_tails.iter().any(|t| !simd::all_finite(t)) {
            f64::INFINITY
        } else {
            let rh = numenomics_diag::rhat::rank_split_rhat(&lp_tails).value;
            if rh.is_finite() { rh } else { f64::INFINITY }
        }
    } else {
        1.0
    };

    // 2. Coordinate (or symmetry-invariant) split-Rhat and cross-chain geometric-mean SD ratio.
    let min_len = states
        .iter()
        .map(|s| s.adapter_histories().0.len())
        .min()
        .unwrap_or(0);
    if min_len < 16 {
        if lp_min < 16 {
            return None;
        }
        let eps_ratio = cross_chain_eps_ratio(states);
        let shift = sanitize_ratio(metric_shift_ratio);
        return Some(WarmupDisagreementMetrics {
            max_rhat: lp_rhat,
            scale_ratio: eps_ratio.max(shift),
            lp_rhat,
            coord_rhat: 1.0,
            chain_sd_ratio: 1.0,
            eps_ratio,
            metric_shift_ratio: shift,
        });
    }
    let tail_len = {
        let trimmed = min_len.saturating_sub(min_len / 4);
        if trimmed >= 16 { trimmed } else { min_len }
    };
    let chains: Vec<&[Vec<f64>]> = states
        .iter()
        .map(|s| {
            let h = s.adapter_histories().0;
            &h[h.len() - tail_len..]
        })
        .collect();
    let d = chains[0][0].len();
    if d == 0 {
        return None;
    }

    let c = chains.len();
    let mut coord_rhat = 1.0_f64;
    let mut chain_log_sd_sum = vec![0.0_f64; c];
    let mut chain_sd_count = 0_usize;

    let mut process_series = |vals: &[Vec<f64>]| {
        if vals.iter().any(|v| !simd::all_finite(v)) {
            coord_rhat = f64::INFINITY;
            return;
        }
        let refs: Vec<&[f64]> = vals.iter().map(Vec::as_slice).collect();
        let rh = numenomics_diag::rhat::rank_split_rhat(&refs).value;
        if rh.is_finite() {
            coord_rhat = coord_rhat.max(rh);
        } else {
            coord_rhat = f64::INFINITY;
        }
        let mut sds = Vec::with_capacity(c);
        for v in vals {
            match sample_sd(v) {
                Some(sd) if sd > 1e-12 => sds.push(sd),
                _ => return,
            }
        }
        for (k, &sd) in sds.iter().enumerate() {
            chain_log_sd_sum[k] += sd.ln();
        }
        chain_sd_count += 1;
    };

    if let Some(sym) = symmetry {
        let invariants = sym.invariants();
        for inv in &invariants {
            let vals: Vec<Vec<f64>> = chains
                .iter()
                .map(|ch| ch.iter().map(|x| inv(x)).collect())
                .collect();
            process_series(&vals);
        }
    } else {
        for coord in 0..d {
            let vals: Vec<Vec<f64>> = chains
                .iter()
                .map(|ch| ch.iter().map(|x| x[coord]).collect())
                .collect();
            process_series(&vals);
        }
    }

    let chain_sd_ratio = if chain_sd_count > 0 {
        let inv_cnt = (chain_sd_count as f64).recip();
        let mut min_log = f64::INFINITY;
        let mut max_log = f64::NEG_INFINITY;
        for &s in &chain_log_sd_sum {
            let avg = s * inv_cnt;
            min_log = min_log.min(avg);
            max_log = max_log.max(avg);
        }
        (max_log - min_log).clamp(0.0, 20.0).exp()
    } else {
        1.0
    };

    let eps_ratio = cross_chain_eps_ratio(states);
    let shift = sanitize_ratio(metric_shift_ratio);
    let max_rhat = lp_rhat.max(coord_rhat);
    let scale_ratio = chain_sd_ratio.max(eps_ratio).max(shift);

    Some(WarmupDisagreementMetrics {
        max_rhat,
        scale_ratio,
        lp_rhat,
        coord_rhat,
        chain_sd_ratio,
        eps_ratio,
        metric_shift_ratio: shift,
    })
}

fn cross_chain_eps_ratio(states: &[PooledChainState]) -> f64 {
    let mut min_eps = f64::INFINITY;
    let mut max_eps = 0.0_f64;
    for st in states {
        let eps = st.final_step_size();
        if !eps.is_finite() || eps <= 0.0 {
            return f64::INFINITY;
        }
        min_eps = min_eps.min(eps);
        max_eps = max_eps.max(eps);
    }
    if min_eps > 0.0 && max_eps.is_finite() {
        max_eps / min_eps
    } else {
        f64::INFINITY
    }
}

fn sanitize_ratio(r: f64) -> f64 {
    if r.is_finite() && r > 0.0 {
        r.max(r.recip())
    } else {
        f64::INFINITY
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampling::{self, StreamTag};
    use numenomics_core::rng::PhaseDomain;

    fn quad_form(mat: &[f64], dim: usize, x: &[f64]) -> f64 {
        let mut acc = 0.0_f64;
        for i in 0..dim {
            let mut row_dot = 0.0_f64;
            for j in 0..dim {
                row_dot += mat[i * dim + j] * x[j];
            }
            acc += x[i] * row_dot;
        }
        acc
    }

    fn base_metric_from_l(l: &[f64], dim: usize) -> Vec<f64> {
        gram_cct(l, dim)
    }

    fn base_metric_inv_from_l(l: &[f64], dim: usize) -> Vec<f64> {
        let l_inv = invert_lower_triangular(l, dim).expect("L invertible");
        let mut l_inv_t = vec![0.0_f64; dim * dim];
        for i in 0..dim {
            for j in 0..dim {
                l_inv_t[j * dim + i] = l_inv[i * dim + j];
            }
        }
        gram_cct(&l_inv_t, dim)
    }

    fn assert_spd(mat: &[f64], dim: usize, tol: f64) {
        let mut copy = mat.to_vec();
        for i in 0..dim {
            for j in 0..i {
                assert!(
                    (mat[i * dim + j] - mat[j * dim + i]).abs() <= tol,
                    "matrix not symmetric at ({i},{j}): {} vs {}",
                    mat[i * dim + j],
                    mat[j * dim + i]
                );
            }
        }
        numenomics_ir::linalg::cholesky_f64(&mut copy, dim).expect("matrix must be strictly SPD");
        for i in 0..dim {
            assert!(
                copy[i * dim + i] > 0.0 && copy[i * dim + i].is_finite(),
                "non-positive Cholesky pivot at {i}: {}",
                copy[i * dim + i]
            );
        }
    }

    #[test]
    fn lean_witness_1_and_2_singular_fisher_shrunk_and_generalized_damped() {
        // Exact Lean witnesses:
        // witnessGrads2 = [[2, 0], [0, 0]] -> empiricalFisher = [[2, 0], [0, 0]] (rank-1 singular)
        // witnessBaseL2 = [[2, 0], [1, 1]] (det L = 2, det B = 4)
        let grads = vec![vec![2.0, 0.0], vec![0.0, 0.0]];
        let (f_raw, m) = empirical_fisher(&grads, 2);
        assert_eq!(m, 2);
        assert!((f_raw[0] - 2.0).abs() < 1e-14);
        assert!(f_raw[1].abs() < 1e-14);
        assert!(f_raw[2].abs() < 1e-14);
        assert!(f_raw[3].abs() < 1e-14);
        let det_raw = f_raw[0] * f_raw[3] - f_raw[1] * f_raw[2];
        assert!(det_raw.abs() < 1e-14, "empirical Fisher must be singular");

        // Witness 2: alpha = 1/2, tau = 1 -> trace = 2 preserved identically, strictly SPD.
        let f_shrunk = shrunk_fisher(&f_raw, 2, 0.5, 1.0);
        assert_spd(&f_shrunk, 2, 1e-14);
        let tr_raw = f_raw[0] + f_raw[3];
        let tr_shrunk = f_shrunk[0] + f_shrunk[3];
        assert!((tr_shrunk - tr_raw).abs() < 1e-14);

        let l = vec![2.0, 0.0, 1.0, 1.0];
        let b = base_metric_from_l(&l, 2);
        let b_inv = base_metric_inv_from_l(&l, 2);
        let lo = 0.25_f64;
        let hi = 4.0_f64;
        let gamma = 0.5_f64;
        let damped = generalized_damped_metric(&l, &f_shrunk, 2, lo, hi, gamma)
            .expect("generalized damping succeeds");
        assert_spd(&damped.precision, 2, 1e-13);
        assert_spd(&damped.inv_mass, 2, 1e-13);

        // Exact M_full * M_full^{-1} == I.
        let prod = matmul_sq(&damped.precision, &damped.inv_mass, 2);
        for i in 0..2 {
            for j in 0..2 {
                let target = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (prod[i * 2 + j] - target).abs() < 1e-12,
                    "M * M^-1 != I at ({i},{j}): {}",
                    prod[i * 2 + j]
                );
            }
        }

        // Log-det sandwich: log(det B) + 2 log(1/4) <= log(det M) <= log(det B) + 2 log(4).
        let log_det_b = (4.0_f64).ln();
        assert!((damped.log_det_base - log_det_b).abs() < 1e-13);
        assert!(damped.log_det_precision >= log_det_b + 2.0 * lo.ln() - 1e-12);
        assert!(damped.log_det_precision <= log_det_b + 2.0 * hi.ln() + 1e-12);

        // Primal & inverse Rayleigh sandwiches across deterministic probes.
        let mut rng = sampling::stream(152, PhaseDomain::Pilot, 0, StreamTag::Proposal, 1);
        for _ in 0..256 {
            let x = vec![rng.normal_f64(), rng.normal_f64()];
            let q_b = quad_form(&b, 2, &x);
            let q_m = quad_form(&damped.precision, 2, &x);
            assert!(
                q_m >= lo * q_b - 1e-11 * q_b.max(1.0) && q_m <= hi * q_b + 1e-11 * q_b.max(1.0),
                "primal sandwich violated: q_m={q_m}, q_b={q_b}"
            );
            let q_binv = quad_form(&b_inv, 2, &x);
            let q_minv = quad_form(&damped.inv_mass, 2, &x);
            assert!(
                q_minv >= hi.recip() * q_binv - 1e-11 * q_binv.max(1.0)
                    && q_minv <= lo.recip() * q_binv + 1e-11 * q_binv.max(1.0),
                "inverse sandwich violated: q_minv={q_minv}, q_binv={q_binv}"
            );
        }
    }

    #[test]
    fn ledoit_wolf_shrinkage_spd_and_exact_trace_preservation() {
        let mut rng = sampling::stream(904, PhaseDomain::Pilot, 1, StreamTag::Proposal, 2);
        // Test rank-deficient (m < d), small (m = 2), moderate, and high-dim regimes.
        for &(dim, m) in &[(2, 1), (4, 2), (8, 3), (12, 8), (24, 60), (40, 20)] {
            let grads: Vec<Vec<f64>> = (0..m)
                .map(|_| {
                    (0..dim)
                        .map(|j| {
                            let scale = 10.0_f64.powf(-2.0 + 4.0 * (j as f64) / (dim as f64));
                            scale * rng.normal_f64()
                        })
                        .collect()
                })
                .collect();
            let res = ledoit_wolf_shrunk_fisher(&grads, dim, 1e-4, 1.0);
            assert_eq!(res.n_samples, m);
            assert!(res.alpha > 0.0 && res.alpha <= 1.0);
            assert!(res.tau > 0.0);
            assert_spd(&res.matrix, dim, 1e-12);

            // Exact trace preservation (`shrunkFisher_trace_preserved`):
            let rel_err = (res.shrunk_trace - res.raw_trace).abs() / res.raw_trace.max(1e-15);
            assert!(
                rel_err < 1e-12,
                "trace not preserved for dim={dim}, m={m}: raw={}, shrunk={}, rel_err={rel_err}",
                res.raw_trace,
                res.shrunk_trace
            );

            // Explicit quadratic-form lower bound `alpha * tau * ||x||^2 <= x^T F_shrunk x`.
            for _ in 0..32 {
                let x: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
                let x_norm_sq = simd::dot(&x, &x);
                let q = quad_form(&res.matrix, dim, &x);
                let floor = res.alpha * res.tau * x_norm_sq;
                assert!(
                    q >= floor * (1.0 - 1e-11),
                    "quadratic floor violated: q={q} < floor={floor}"
                );
            }
        }

        // Degenerate zero-gradient set: still strictly SPD via fallback_tau > 0.
        let zeros = vec![vec![0.0; 5]; 4];
        let z_res = ledoit_wolf_shrunk_fisher(&zeros, 5, 1e-4, 2.5);
        assert_eq!(z_res.alpha, 1.0);
        assert!((z_res.tau - 2.5).abs() < 1e-14);
        assert_spd(&z_res.matrix, 5, 1e-14);
    }

    #[test]
    fn rayleigh_and_inverse_rayleigh_sandwich_across_random_and_ill_conditioned_probes() {
        let mut rng = sampling::stream(905, PhaseDomain::Pilot, 2, StreamTag::Proposal, 3);
        let lo = 0.25_f64;
        let hi = 4.0_f64;
        let gamma = 0.5_f64;

        for &dim in &[2_usize, 5, 12, 32] {
            // Construct an ill-conditioned non-diagonal lower-triangular base factor `L`.
            let mut l = vec![0.0_f64; dim * dim];
            for i in 0..dim {
                let scale = 10.0_f64.powf(-2.0 + 4.0 * (i as f64) / ((dim - 1).max(1) as f64));
                l[i * dim + i] = scale;
                for j in 0..i {
                    l[i * dim + j] = 0.35 * scale * rng.normal_f64() / (dim as f64).sqrt();
                }
            }
            let b = base_metric_from_l(&l, dim);
            let b_inv = base_metric_inv_from_l(&l, dim);

            // Fixed-point test: F = B => M_full = B identically.
            let fp = generalized_damped_metric(&l, &b, dim, lo, hi, gamma).expect("fixed point");
            let max_fp_err = fp
                .precision
                .iter()
                .zip(b.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let b_max = b.iter().map(|v| v.abs()).fold(1.0_f64, f64::max);
            assert!(
                max_fp_err <= 1e-9 * b_max,
                "fixed point violated for dim={dim}: max_err={max_fp_err}, b_max={b_max}"
            );

            // Extreme ill-conditioned rank-deficient Fisher (kappa > 1e8, m < dim).
            let m_small = (dim / 2).max(2);
            let grads: Vec<Vec<f64>> = (0..m_small)
                .map(|k| {
                    let boost = if k == 0 { 1e4 } else { 1e-3 };
                    (0..dim).map(|_| boost * rng.normal_f64()).collect()
                })
                .collect();
            let shrunk = ledoit_wolf_shrunk_fisher(&grads, dim, 1e-4, 1.0);
            let damped =
                generalized_damped_metric(&l, &shrunk.matrix, dim, lo, hi, gamma).expect("damped");
            assert_spd(&damped.precision, dim, 1e-9 * b_max);
            assert_spd(&damped.inv_mass, dim, 1e-9 * b_max);

            for &phi in &damped.damped_eigs {
                assert!(phi >= lo - 1e-14 && phi <= hi + 1e-14);
            }
            assert!(
                damped.log_det_precision >= damped.log_det_base + (dim as f64) * lo.ln() - 1e-10
            );
            assert!(
                damped.log_det_precision <= damped.log_det_base + (dim as f64) * hi.ln() + 1e-10
            );

            // Verify primal & inverse Rayleigh sandwiches on 64 random probes + coordinate axes.
            for probe_idx in 0..(64 + dim) {
                let mut x = vec![0.0_f64; dim];
                if probe_idx < dim {
                    x[probe_idx] = 1.0;
                } else {
                    for xi in &mut x {
                        *xi = rng.normal_f64();
                    }
                }
                let q_b = quad_form(&b, dim, &x);
                let q_m = quad_form(&damped.precision, dim, &x);
                assert!(
                    q_m >= lo * q_b * (1.0 - 1e-8) && q_m <= hi * q_b * (1.0 + 1e-8),
                    "primal sandwich violated dim={dim}: q_m={q_m}, lo*q_b={}, hi*q_b={}",
                    lo * q_b,
                    hi * q_b
                );
                let q_binv = quad_form(&b_inv, dim, &x);
                let q_minv = quad_form(&damped.inv_mass, dim, &x);
                assert!(
                    q_minv >= hi.recip() * q_binv * (1.0 - 1e-8)
                        && q_minv <= lo.recip() * q_binv * (1.0 + 1e-8),
                    "inverse sandwich violated dim={dim}: q_minv={q_minv}, q_binv={q_binv}"
                );
            }
        }
    }

    #[test]
    fn low_rank_metric_promotion_preserves_inverse_rayleigh_sandwich() {
        let mut rng = sampling::stream(906, PhaseDomain::Pilot, 3, StreamTag::Proposal, 4);
        let dim = 10_usize;
        let base_diag: Vec<f64> = (0..dim)
            .map(|i| 10.0_f64.powf(-1.5 + 3.0 * (i as f64) / ((dim - 1) as f64)))
            .collect();
        let base = LowRankDiagMetric::diagonal(&base_diag);
        let grads: Vec<Vec<f64>> = (0..40)
            .map(|_| {
                let z = rng.normal_f64();
                (0..dim)
                    .map(|j| 0.8 * z + 0.2 * rng.normal_f64() * (j as f64 + 1.0))
                    .collect()
            })
            .collect();
        let cfg = FisherDampingConfig::default();
        let promoted = promote_metric_with_fisher_damping(&base, &grads, &cfg, 100)
            .expect("promotion must succeed");
        assert!(promoted.metric.has_dense());
        assert!(promoted.min_damped_eig >= cfg.lo - 1e-12);
        assert!(promoted.max_damped_eig <= cfg.hi + 1e-12);

        let mut out_base = vec![0.0_f64; dim];
        let mut out_prom = vec![0.0_f64; dim];
        for _ in 0..128 {
            let x: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
            base.apply_inv_mass(&x, &mut out_base);
            promoted.metric.apply_inv_mass(&x, &mut out_prom);
            let q_base = simd::dot(&x, &out_base);
            let q_prom = simd::dot(&x, &out_prom);
            assert!(
                q_prom >= cfg.hi.recip() * q_base * (1.0 - 1e-7)
                    && q_prom <= cfg.lo.recip() * q_base * (1.0 + 1e-7),
                "LowRankDiagMetric inverse sandwich violated: q_prom={q_prom}, q_base={q_base}"
            );
        }
    }

    #[test]
    fn lean_witness_3_capped_warmup_scheduler_clean_vs_adversarial_and_boundaries() {
        // Exact boundary checks for `rhat > 1.03 || scale_ratio > 1.5`:
        assert!(!default_warmup_disagrees(1.01, 1.2));
        assert!(!default_warmup_disagrees(1.03, 1.5));
        assert!(default_warmup_disagrees(1.0301, 1.2));
        assert!(default_warmup_disagrees(1.01, 1.5001));
        assert!(default_warmup_disagrees(1.10, 2.0));
        assert!(default_warmup_disagrees(f64::NAN, 1.0));
        assert!(default_warmup_disagrees(1.0, f64::INFINITY));

        // Clean oracle: 0 extra windows, total = base_windows (3).
        let clean = run_capped_warmup_schedule(
            3,
            2,
            0_usize,
            |w, _| w + 1,
            |_| default_warmup_disagrees(1.01, 1.2),
        );
        assert_eq!(clean.extra_windows, 0);
        assert_eq!(clean.total_windows, 3);
        assert_eq!(clean.final_history, 3);

        // Adversarial always-disagreeing oracle: strictly capped at base + max_extra = 5.
        let adv = run_capped_warmup_schedule(
            3,
            2,
            0_usize,
            |w, _| w + 1,
            |_| default_warmup_disagrees(1.10, 2.0),
        );
        assert_eq!(adv.extra_windows, 2);
        assert_eq!(adv.total_windows, 5);
        assert_eq!(adv.final_history, 5);

        // Recovers after 1 extra window: stops immediately at total = 4.
        let partial = run_capped_warmup_schedule(
            3,
            4,
            0_usize,
            |w, _| w + 1,
            |&h| default_warmup_disagrees(if h < 4 { 1.08 } else { 1.01 }, 1.1),
        );
        assert_eq!(partial.extra_windows, 1);
        assert_eq!(partial.total_windows, 4);
        assert_eq!(partial.final_history, 4);
    }

    #[test]
    fn whitened_fisher_damped_metric_is_scale_equivariant_and_spd() {
        let mut rng = sampling::stream(907, PhaseDomain::Pilot, 4, StreamTag::Proposal, 5);
        let dim = 6_usize;
        let n = 64_usize;
        let base_diag = vec![1.0_f64; dim];
        let mut pos = Vec::with_capacity(n);
        let mut grad = Vec::with_capacity(n);
        for _ in 0..n {
            let z0 = rng.normal_f64();
            let q: Vec<f64> = (0..dim)
                .map(|j| 0.75 * z0 + 0.35 * rng.normal_f64() * (1.0 + 0.2 * j as f64))
                .collect();
            let g: Vec<f64> = (0..dim)
                .map(|j| -q[j] - 0.5 * q[(j + 1) % dim] + 0.1 * rng.normal_f64())
                .collect();
            pos.push(q);
            grad.push(g);
        }
        let cfg = FisherDampingConfig::default();
        let m1 = fit_whitened_fisher_damped_metric(&pos, &grad, &base_diag, &cfg, 100)
            .expect("base whitened fit succeeds");

        // Rescale coordinates by wide factors [1e-3 .. 1e3]: q' = s * q, g' = g / s, D' = s^2 * D.
        let scales: Vec<f64> = (0..dim)
            .map(|j| 10.0_f64.powf(-3.0 + 6.0 * (j as f64) / ((dim - 1) as f64)))
            .collect();
        let scaled_diag: Vec<f64> = scales.iter().map(|s| s * s).collect();
        let scaled_pos: Vec<Vec<f64>> = pos
            .iter()
            .map(|q| q.iter().zip(&scales).map(|(v, s)| v * s).collect())
            .collect();
        let scaled_grad: Vec<Vec<f64>> = grad
            .iter()
            .map(|g| g.iter().zip(&scales).map(|(v, s)| v / s).collect())
            .collect();

        let m2 =
            fit_whitened_fisher_damped_metric(&scaled_pos, &scaled_grad, &scaled_diag, &cfg, 100)
                .expect("scaled whitened fit succeeds");

        // Shrinkage intensity and damped spectrum must be strictly scale-invariant!
        assert!((m1.shrinkage_alpha - m2.shrinkage_alpha).abs() < 1e-11);
        assert!((m1.min_damped_eig - m2.min_damped_eig).abs() < 1e-11);
        assert!((m1.max_damped_eig - m2.max_damped_eig).abs() < 1e-11);

        // Quadratic form equivariance: (S^{-1} x)^T M_2^{-1} (S^{-1} x) == x^T M_1^{-1} x.
        let mut out1 = vec![0.0_f64; dim];
        let mut out2 = vec![0.0_f64; dim];
        for _ in 0..32 {
            let x: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
            let x_inv_s: Vec<f64> = x.iter().zip(&scales).map(|(v, s)| v / s).collect();
            m1.metric.apply_inv_mass(&x, &mut out1);
            m2.metric.apply_inv_mass(&x_inv_s, &mut out2);
            let q1 = simd::dot(&x, &out1);
            let q2 = simd::dot(&x_inv_s, &out2);
            let rel = (q1 - q2).abs() / q1.abs().max(1e-15);
            assert!(rel < 1e-9, "scale equivariance violated: q1={q1}, q2={q2}");
        }
    }

    #[test]
    fn clamp_eigen_infinity_and_identity_shrinkage_invariants() {
        // Monotonicity at +inf / -inf / NaN:
        assert_eq!(clamp_eigen(0.25, 4.0, 0.5, f64::INFINITY), 4.0);
        assert_eq!(clamp_eigen(0.25, 4.0, 0.5, f64::NEG_INFINITY), 0.25);
        assert_eq!(clamp_eigen(0.25, 4.0, 0.5, f64::NAN), 0.25);
        assert_eq!(clamp_eigen(0.25, 4.0, 0.5, 1.0), 1.0);

        // `ledoit_wolf_shrunk_fisher_to_identity` keeps tau == 1.0, strictly SPD,
        // and does not bury narrow eigenvalues when tr(F)/d >> 1.
        let mut rng = sampling::stream(908, PhaseDomain::Pilot, 5, StreamTag::Proposal, 6);
        let grads: Vec<Vec<f64>> = (0..128)
            .map(|_| {
                let z = 100.0 * rng.normal_f64();
                let eps = 0.01 * rng.normal_f64();
                vec![z + eps, z - eps]
            })
            .collect();
        let id_res = ledoit_wolf_shrunk_fisher_to_identity(&grads, 2, 1e-4);
        assert_eq!(id_res.tau, 1.0);
        assert!(id_res.alpha > 0.0 && id_res.alpha <= 1.0);
        assert_spd(&id_res.matrix, 2, 1e-12);
        let eigs = linalg::sym_eigvals(&id_res.matrix, 2);
        let min_eig = eigs.iter().copied().fold(f64::INFINITY, f64::min);
        // Under `tau = tr/d` (~10000), `alpha * tau` would inflate min_eig to O(100);
        // under `tau = 1.0`, min_eig stays tiny (~alpha * 1.0 + 1e-4).
        assert!(
            min_eig < 0.05,
            "tau=1.0 must not bury narrow eigenvalue: min_eig={min_eig}, alpha={}",
            id_res.alpha
        );
    }

    #[test]
    #[should_panic(expected = "shrunk_fisher requires finite alpha in (0, 1]")]
    fn shrunk_fisher_rejects_zero_alpha() {
        let _ = shrunk_fisher(&[1.0, 0.0, 0.0, 1.0], 2, 0.0, 1.0);
    }

    #[test]
    #[should_panic(expected = "shrunk_fisher requires finite alpha in (0, 1]")]
    fn shrunk_fisher_rejects_alpha_above_one() {
        let _ = shrunk_fisher(&[1.0, 0.0, 0.0, 1.0], 2, 1.1, 1.0);
    }

    #[test]
    #[should_panic(expected = "shrunk_fisher requires finite alpha in (0, 1]")]
    fn shrunk_fisher_rejects_nan_alpha() {
        let _ = shrunk_fisher(&[1.0, 0.0, 0.0, 1.0], 2, f64::NAN, 1.0);
    }

    #[test]
    fn high_dim_cholesky_congruence_matches_reference_generalized_damped_metric() {
        // Verify `fit_whitened_fisher_damped_metric` (`faer` SYRK + triangular congruence)
        // matches the reference `generalized_damped_metric(chol(C_u^{-1}), F_v)` contract to
        // `< 1e-10` across `dim = 8` (scalar path) and `dim = 64` (`faer` high-D path), and
        // verify `invert_lower_triangular` and SYRK `empirical_fisher`.
        let cfg = FisherDampingConfig::default();
        for &dim in &[8_usize, 64_usize] {
            let n = 6 * dim;
            let mut rng = sampling::stream(
                0xF15E_0020 + dim as u64,
                PhaseDomain::Pilot,
                dim as u64,
                StreamTag::Proposal,
                7,
            );
            let inv_mass_diag: Vec<f64> = (0..dim).map(|j| 0.5 + 0.1 * ((j % 5) as f64)).collect();
            let mut pos = Vec::with_capacity(n);
            let mut grad = Vec::with_capacity(n);
            for _ in 0..n {
                let z0 = rng.normal_f64();
                let q: Vec<f64> = (0..dim)
                    .map(|_j| 0.4 * z0 + 0.5 * rng.normal_f64())
                    .collect();
                let g: Vec<f64> = (0..dim)
                    .map(|j| -q[j] - 0.25 * q[(j + 1) % dim] + 0.15 * rng.normal_f64())
                    .collect();
                pos.push(q);
                grad.push(g);
            }

            // 1. Verify `empirical_fisher` SYRK vs direct outer-product sum.
            let (f_syrk, m_cnt) = empirical_fisher(&grad, dim);
            assert_eq!(m_cnt, n);
            let mut f_ref = vec![0.0_f64; dim * dim];
            for g in &grad {
                for i in 0..dim {
                    for j in 0..dim {
                        f_ref[i * dim + j] += g[i] * g[j];
                    }
                }
            }
            for v in &mut f_ref {
                *v /= n as f64;
            }
            for k in 0..dim * dim {
                assert!(
                    (f_syrk[k] - f_ref[k]).abs() <= 1e-12 * f_ref[k].abs().max(1.0),
                    "dim={dim}: empirical_fisher SYRK mismatch at {k}: {} vs {}",
                    f_syrk[k],
                    f_ref[k]
                );
            }

            // 2. Verify `invert_lower_triangular` satisfies `L * L^{-1} == I`.
            let shrunk_f = ledoit_wolf_shrunk_fisher_to_identity(&grad, dim, cfg.min_alpha);
            let mut l_f = shrunk_f.matrix.clone();
            numenomics_ir::linalg::cholesky_f64(&mut l_f, dim).unwrap();
            let l_inv = invert_lower_triangular(&l_f, dim).expect("invert_lower_triangular");
            let prod = matmul_sq(&l_f, &l_inv, dim);
            for i in 0..dim {
                for j in 0..dim {
                    let want = if i == j { 1.0 } else { 0.0 };
                    assert!(
                        (prod[i * dim + j] - want).abs() < 1e-11,
                        "dim={dim}: L * L^-1 mismatch at ({i},{j}): {}",
                        prod[i * dim + j]
                    );
                }
            }

            // 3. Verify `fit_whitened_fisher_damped_metric` matches explicit
            //    `generalized_damped_metric(chol(C_u^{-1}), F_v)` reference on random vectors.
            let promoted =
                fit_whitened_fisher_damped_metric(&pos, &grad, &inv_mass_diag, &cfg, 100)
                    .expect("promoted fit");

            // Reference computation via explicit `chol_inverse(C_u) -> chol(B_u) -> generalized_damped_metric`.
            let sqrt_d: Vec<f64> = inv_mass_diag.iter().map(|v| v.sqrt()).collect();
            let inv_sqrt_d: Vec<f64> = sqrt_d.iter().map(|s| s.recip()).collect();
            let mut mean_q = vec![0.0_f64; dim];
            let mut mean_g = vec![0.0_f64; dim];
            for t in 0..n {
                for j in 0..dim {
                    mean_q[j] += pos[t][j] / n as f64;
                    mean_g[j] += grad[t][j] / n as f64;
                }
            }
            let u_rows: Vec<Vec<f64>> = (0..n)
                .map(|t| {
                    (0..dim)
                        .map(|j| (pos[t][j] - mean_q[j]) * inv_sqrt_d[j])
                        .collect()
                })
                .collect();
            let v_rows: Vec<Vec<f64>> = (0..n)
                .map(|t| {
                    (0..dim)
                        .map(|j| (grad[t][j] - mean_g[j]) * sqrt_d[j])
                        .collect()
                })
                .collect();
            let su = ledoit_wolf_shrunk_fisher_to_identity(&u_rows, dim, cfg.min_alpha);
            let sv = ledoit_wolf_shrunk_fisher_to_identity(&v_rows, dim, cfg.min_alpha);
            let mut l_cu = su.matrix.clone();
            numenomics_ir::linalg::cholesky_f64(&mut l_cu, dim).unwrap();
            let mut b_u = linalg::chol_inverse(&l_cu, dim);
            numenomics_ir::linalg::cholesky_f64(&mut b_u, dim).unwrap();
            let ref_damped =
                generalized_damped_metric(&b_u, &sv.matrix, dim, cfg.lo, cfg.hi, cfg.gamma)
                    .expect("reference damped");
            let mut ref_full = vec![0.0_f64; dim * dim];
            for i in 0..dim {
                for j in 0..dim {
                    ref_full[i * dim + j] =
                        sqrt_d[i] * ref_damped.inv_mass[i * dim + j] * sqrt_d[j];
                }
            }

            let mut got_v = vec![0.0_f64; dim];
            for _ in 0..16 {
                let x: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
                promoted.metric.apply_inv_mass(&x, &mut got_v);
                for i in 0..dim {
                    let want = simd::dot(&ref_full[i * dim..(i + 1) * dim], &x);
                    let diff = (got_v[i] - want).abs();
                    assert!(
                        diff <= 1e-10 * want.abs().max(1.0),
                        "dim={dim} coord {i}: Cholesky congruence {} vs ref {} (diff {diff:.3e})",
                        got_v[i],
                        want
                    );
                }
            }
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn pencil_1d_multimodality_separates_unimodal_heavy_tails_from_bimodal_and_trimodal() {
        let mut rng = sampling::stream(0x0750_0001, PhaseDomain::Pilot, 0, StreamTag::Proposal, 1);
        let n = 600_usize;

        // 1. Standard Gaussian: theoretical Otsu η² = 2/π ≈ 0.6366, small gap -> unimodal.
        let mut gauss: Vec<f64> = (0..n).map(|_| rng.normal_f64()).collect();
        let (eta_g, gap_g) = pencil_1d_multimodality(&mut gauss);
        assert!(
            (0.55..0.72).contains(&eta_g) && gap_g < 0.35,
            "Gaussian must stay unimodal (eta2={eta_g:.4}, gap={gap_g:.4})"
        );

        // 2. Uniform(0, 1): theoretical Otsu η² = 3/4 = 0.75, tiny gap -> unimodal.
        let mut unif: Vec<f64> = (0..n).map(|_| rng.uniform_f64()).collect();
        let (eta_u, gap_u) = pencil_1d_multimodality(&mut unif);
        assert!(
            (0.68..0.80).contains(&eta_u) && gap_u < 0.20,
            "Uniform must stay below 0.85/0.80 gate (eta2={eta_u:.4}, gap={gap_u:.4})"
        );

        // 3. Heavy-tailed Student-t(df=3) and skewed LogNormal(0, 1) + extreme single outlier
        //    in the outer 5% tail: MUST NOT trigger false-positive multimodality.
        let mut stud_t3: Vec<f64> = (0..n)
            .map(|_| {
                let z = rng.normal_f64();
                let chi3 = (0..3).map(|_| rng.normal_f64().powi(2)).sum::<f64>();
                z / (chi3 / 3.0).sqrt()
            })
            .collect();
        stud_t3[0] = 500.0; // extreme single-draw 99.8th percentile outlier
        let (eta_t3, gap_t3) = pencil_1d_multimodality(&mut stud_t3);
        assert!(
            eta_t3 < PENCIL_BIMODAL_ETA2_THRESH && gap_t3 < PENCIL_INTERIOR_GAP_THRESH,
            "StudentT(3) + outlier must NOT trigger (eta2={eta_t3:.4}, gap={gap_t3:.4})"
        );

        let mut lognorm: Vec<f64> = (0..n).map(|_| rng.normal_f64().exp()).collect();
        let (eta_ln, gap_ln) = pencil_1d_multimodality(&mut lognorm);
        assert!(
            eta_ln < PENCIL_BIMODAL_ETA2_THRESH && gap_ln < PENCIL_INTERIOR_GAP_THRESH,
            "LogNormal(0, 1) must NOT trigger (eta2={eta_ln:.4}, gap={gap_ln:.4})"
        );

        // 4. 6σ symmetric bimodal: N(-3, 1) + N(+3, 1) -> theoretical η² = 9/10 = 0.90 >= 0.85.
        let mut bi6: Vec<f64> = (0..n)
            .map(|t| (if t < n / 2 { -3.0 } else { 3.0 }) + rng.normal_f64())
            .collect();
        let (eta_bi6, _) = pencil_1d_multimodality(&mut bi6);
        assert!(
            eta_bi6 >= PENCIL_BIMODAL_ETA2_THRESH,
            "6σ bimodal must trip Otsu η² >= 0.85 (got {eta_bi6:.4})"
        );

        // 5. 10σ asymmetric 10/90 bimodal: 90% N(0, 1) + 10% N(10, 1) -> triggered.
        let n_minor = n / 10;
        let mut bi10_asym: Vec<f64> = (0..n)
            .map(|t| (if t < n_minor { 10.0 } else { 0.0 }) + rng.normal_f64())
            .collect();
        let (eta_asym, gap_asym) = pencil_1d_multimodality(&mut bi10_asym);
        assert!(
            eta_asym >= PENCIL_BIMODAL_ETA2_THRESH || gap_asym >= PENCIL_INTERIOR_GAP_THRESH,
            "10σ 10/90 bimodal must trigger (eta2={eta_asym:.4}, gap={gap_asym:.4})"
        );

        // 6. Symmetric 3-mode mixture (separated enough for λ > 512): 2-means η² sits near
        //    0.75 < 0.85, while interior valley gap Δ_gap ≈ 1.15 >= 0.80 catches it cleanly!
        let mut tri: Vec<f64> = (0..n)
            .map(|t| {
                let mu = match t % 3 {
                    0 => -3.0,
                    1 => 0.0,
                    _ => 3.0,
                };
                mu + 0.05 * rng.normal_f64()
            })
            .collect();
        let (eta_tri, gap_tri) = pencil_1d_multimodality(&mut tri);
        assert!(
            eta_tri < PENCIL_BIMODAL_ETA2_THRESH && gap_tri >= PENCIL_INTERIOR_GAP_THRESH,
            "symmetric 3-mode must be caught by interior valley gap (eta2={eta_tri:.4}, gap={gap_tri:.4})"
        );

        // 7. Affine invariance + extreme magnitude safety (no overflow/underflow).
        let mut bi_big: Vec<f64> = (0..n)
            .map(|t| {
                let base = (if t < n / 2 { -3.0 } else { 3.0 }) + 0.1 * rng.normal_f64();
                1e200 * base + 5e200
            })
            .collect();
        let (eta_big, gap_big) = pencil_1d_multimodality(&mut bi_big);
        assert!(
            eta_big.is_finite()
                && eta_big > 0.99
                && gap_big.is_finite()
                && gap_big >= PENCIL_INTERIOR_GAP_THRESH,
            "1e200 scaled bimodal must remain finite and accurate (eta2={eta_big}, gap={gap_big})"
        );

        // 8. Constant, small-n, and non-finite inputs: zero panic, fail-closed on non-finite.
        assert_eq!(pencil_1d_multimodality(&mut []), (0.0, 0.0));
        assert_eq!(pencil_1d_multimodality(&mut [1.0]), (0.0, 0.0));
        let mut small = [0.0; 19];
        for (i, v) in small.iter_mut().enumerate() {
            *v = if i < 10 { -10.0 } else { 10.0 };
        }
        assert_eq!(pencil_1d_multimodality(&mut small), (0.0, 0.0));
        let mut constant = [42.0; 64];
        assert_eq!(pencil_1d_multimodality(&mut constant), (0.0, 0.0));

        let mut with_nan = [1.0; 64];
        with_nan[7] = f64::NAN;
        let (e_nan, g_nan) = pencil_1d_multimodality(&mut with_nan);
        assert!(e_nan.is_nan() && g_nan.is_nan());

        let mut with_inf = [1.0; 64];
        with_inf[3] = f64::INFINITY;
        let (e_inf, g_inf) = pencil_1d_multimodality(&mut with_inf);
        assert!(e_inf.is_nan() && g_inf.is_nan());
    }

    #[test]
    fn whitened_pencil_projection_recovers_sheared_bimodal_direction() {
        // Regression guarding the exact precision-Cholesky duality `w = L_u v_k`:
        // Under strong shear `u_0 = tilde_u_0 + 20 * tilde_u_1`, `u_1 = tilde_u_1`, where
        // `tilde_u_0` is bimodal (`±3`, `σ = 0.05`) and `tilde_u_1 ~ N(0, 1)`, the wrong
        // back-solve `L_u^{-T} v_k` projects onto `u_0` (swamped by `20 * tilde_u_1`, η² ≈ 0.61),
        // whereas `w = L_u v_k` projects onto `tilde_u_0 = u_0 - 20 u_1` (η² > 0.99)!
        let mut rng = sampling::stream(0x0750_0002, PhaseDomain::Pilot, 1, StreamTag::Proposal, 2);
        let dim = 8_usize;
        let n = 400_usize;
        let sigma = 0.05_f64;
        let inv_var = (sigma * sigma).recip();
        let shear = 20.0_f64;
        let mut pos = Vec::with_capacity(n);
        let mut grad = Vec::with_capacity(n);
        for t in 0..n {
            let mu = if t < n / 2 { -3.0 } else { 3.0 };
            let dx0 = sigma * rng.normal_f64();
            let tu0 = mu + dx0;
            let tu1 = rng.normal_f64();
            let mut q = vec![0.0_f64; dim];
            let mut g = vec![0.0_f64; dim];
            q[0] = tu0 + shear * tu1;
            q[1] = tu1;
            let tv0 = -dx0 * inv_var;
            let tv1 = -tu1;
            g[0] = tv0;
            g[1] = -shear * tv0 + tv1;
            for j in 2..dim {
                let z = rng.normal_f64();
                q[j] = z;
                g[j] = -z;
            }
            pos.push(q);
            grad.push(g);
        }
        let diag = vec![1.0_f64; dim];
        let cfg = FisherDampingConfig::default();
        let promoted = fit_whitened_fisher_damped_metric(&pos, &grad, &diag, &cfg, 100)
            .expect("sheared bimodal fit succeeds");
        assert!(
            promoted.max_raw_gen_eig > PENCIL_MAX_GEN_EIG_THRESH,
            "expected max_raw_gen_eig > 512, got {}",
            promoted.max_raw_gen_eig
        );
        assert!(
            promoted.hi_clipped_frac < PENCIL_HI_CLIPPED_FRAC_THRESH,
            "setup precondition: only 1/8 eigenvalues clipped (got {})",
            promoted.hi_clipped_frac
        );
        assert!(
            promoted.top_pencil_bimodal_eta2 > 0.99,
            "w = L_u v_k must recover sheared bimodal direction (got eta2={}, gap={})",
            promoted.top_pencil_bimodal_eta2,
            promoted.top_pencil_interior_gap
        );
        assert!(promoted.pencil_multimodality_checked);
        assert!(promoted.has_severe_pencil_mismatch());
    }

    #[test]
    fn gradient_only_promotion_fails_closed_when_max_raw_gen_eig_exceeds_512() {
        // Gradient-only `promote_metric_with_fisher_damping` has no position draws to evaluate
        // 1D multimodality, so it must set `pencil_multimodality_checked = false` and fail
        // closed (`has_severe_pencil_mismatch() == true`) whenever `max_raw_gen_eig > 512.0`,
        // even when `hi_clipped_frac < 0.25`.
        let dim = 5_usize;
        let base = LowRankDiagMetric::diagonal(&vec![1.0_f64; dim]);
        let g_extreme = vec![1e5_f64.sqrt(), 0.0, 0.0, 0.0, 0.0];
        let grads = vec![g_extreme; 32];
        let cfg = FisherDampingConfig::default();
        let promoted = promote_metric_with_fisher_damping(&base, &grads, &cfg, 100)
            .expect("gradient-only promotion must succeed");
        assert!(
            promoted.max_raw_gen_eig > PENCIL_MAX_GEN_EIG_THRESH,
            "setup precondition: max_raw_gen_eig must exceed 512 (got {})",
            promoted.max_raw_gen_eig
        );
        assert!(
            promoted.hi_clipped_frac < PENCIL_HI_CLIPPED_FRAC_THRESH,
            "setup precondition: only 1/5 eigenvalues clipped (got {})",
            promoted.hi_clipped_frac
        );
        assert!(!promoted.pencil_multimodality_checked);
        assert!(
            promoted.has_severe_pencil_mismatch(),
            "gradient-only promotion with max_raw_gen_eig > 512 must fail closed"
        );

        // When `max_raw_gen_eig <= 512` and `hi_clipped_frac < 0.25`, gradient-only promotion
        // remains clean (not falsely rejected).
        let mut rng = sampling::stream(0x0750_0003, PhaseDomain::Pilot, 2, StreamTag::Proposal, 3);
        let grads_ok: Vec<Vec<f64>> = (0..64)
            .map(|_| (0..dim).map(|_| rng.normal_f64()).collect())
            .collect();
        let promoted_ok = promote_metric_with_fisher_damping(&base, &grads_ok, &cfg, 100)
            .expect("healthy gradient-only promotion must succeed");
        assert!(!promoted_ok.pencil_multimodality_checked);
        assert!(promoted_ok.max_raw_gen_eig <= PENCIL_MAX_GEN_EIG_THRESH);
        assert!(!promoted_ok.has_severe_pencil_mismatch());
    }
}

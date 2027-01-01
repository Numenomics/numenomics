//! Prism 3-way split training, EM log-score stacking, held-out calibration, zero-retrain
//! prior shift, and `ExternalProposalAdapter` integration (`Prism`, `PrismConfig`,
//! `PrismArtifact`, `ConditionedPrism`).

#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::needless_range_loop,
    clippy::cast_precision_loss
)]

use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::special::log_sum_exp;
use numenomics_diag::psis::{TiedWeightsPolicy, compute_hz_psis};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::SbiError;
use crate::adapter::{ExternalProposalAdapter, ProposalContext, ProposalScope};
use crate::calibration::SplitConformalCalibrator;
use crate::nn::{log_pdf_standard_t, sample_categorical, sample_standard_t, shuffle_indices};
use crate::prism::chart_mixture_rqs::{
    ChartMixtureRqs, ChartMixtureRqsConfig, PrismHaarRqs, PrismHaarRqsConfig, PrismLinearGaussian,
    PrismMdn, PrismMdnConfig,
};
use crate::prism::encoder::{ObservationSchema, PrismEncoder, validate_csr_offsets};
use crate::prism::joint_deepsets::{JointSetMafRqs, JointSetMafRqsConfig};
use crate::prism::joint_dense::{JointDenseMafRqs, JointDenseMafRqsConfig};
use crate::prism::local_kde::{LocalBankKde, LocalKdeQuery};
use crate::prism::maf_rqs::{
    MAF_RQS_MAX_AUTO_DIM, MaskedAutoregressiveRqs, MaskedAutoregressiveRqsConfig,
};
use crate::prism::support::{ParamSupport, SupportTransform};

/// Maximum summaries stored in the compact OOD reference bank.
const MAX_OOD_BANK_SIZE: usize = 512;
/// Student-t degrees of freedom for the whitened `u`-space defensive prior floor.
const DEFENSIVE_U_DF: f64 = 5.0;
/// Scale multiplier for the whitened `u`-space defensive prior floor.
const DEFENSIVE_U_SCALE: f64 = 1.5;
/// Minimum held-out selection-split NLL improvement (nats/obs) required for the discrete
/// pairwise-interaction candidate to replace the baseline linear-ridge encoder.
const INTERACTION_MIN_NLL_MARGIN: f64 = 0.02;
/// Minimum paired one-sided z-score (`mean_gain / se_gain`) on the held-out selection split
/// so noise-only and linear controls never flip the untouched baseline encoder.
const INTERACTION_PAIRED_SE_Z: f64 = 1.5;

/// Configuration for fitting a [`PrismArtifact`].
///
/// All fields default cleanly under `serde`, allowing partial JSON overrides via FFI.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
#[allow(clippy::struct_excessive_bools)]
pub struct PrismConfig {
    /// Maximum training epochs per neural head (`None` = budget-adaptive default).
    pub max_epochs: Option<usize>,
    /// Residual MLP hidden width (`None` = budget-adaptive default).
    pub hidden_dim: Option<usize>,
    /// Mini-batch size for neural heads.
    pub batch_size: usize,
    /// Peak `AdamW` learning rate.
    pub learning_rate: f64,
    /// L2 weight decay coefficient.
    pub weight_decay: f64,
    /// Number of mixture components for [`PrismMdn`] (`1..=8`).
    pub mdn_components: usize,
    /// Optional Student-$t$ degrees of freedom for [`PrismMdn`] (`None` = Gaussian).
    pub mdn_df: Option<f64>,
    /// Number of Haar-orthogonal RQS coupling blocks for [`PrismHaarRqs`].
    pub flow_blocks: usize,
    /// Number of spline bins per coordinate for [`PrismHaarRqs`].
    pub flow_bins: usize,
    /// Number of charts `K` for [`ChartMixtureRqs`] (`1..=8`).
    pub cm_charts: usize,
    /// Number of residual Haar-RQS blocks in [`ChartMixtureRqs`].
    pub cm_residual_blocks: usize,
    /// Number of spline bins per coordinate for [`ChartMixtureRqs`].
    pub cm_bins: usize,
    /// Enable [`PrismMdn`] candidate in portfolio.
    pub enable_mdn: bool,
    /// Enable [`PrismHaarRqs`] candidate in portfolio.
    pub enable_haar_rqs: bool,
    /// Enable [`MaskedAutoregressiveRqs`] (MAF-RQS) candidate in portfolio (auto-gated to `d_theta <= 16`).
    pub enable_maf_rqs: bool,
    /// Enable conditional diagonal-GMM base [`MaskedAutoregressiveRqs`] (`MixtureBaseMafRqs`, `K >= 2`).
    pub enable_gmm_maf_rqs: bool,
    /// Number of conditional diagonal-GMM base components for `MixtureBaseMafRqs` (`2..=12`, default `6`).
    pub gmm_maf_components: usize,
    /// Enable end-to-end jointly trained [`JointSetMafRqs`] (`CountAwareDeepSets` + `MAF-RQS`) on
    /// `ExchangeableSet` observations (`2 <= d_theta <= 16`, `n_tr >= 256`).
    pub enable_joint_deepsets: bool,
    /// Number of conditional diagonal-GMM base components for joint encoder flows (`1` = unimodal Student-$t$, `2..=12` = GMM base).
    pub joint_base_components: usize,
    /// Enable [`ChartMixtureRqs`] candidate in portfolio.
    pub enable_cm_rqs: bool,
    /// Enable [`PrismLinearGaussian`] candidate in portfolio.
    pub enable_linear_gaussian: bool,
    /// Enable [`LocalBankKde`] candidate in portfolio.
    pub enable_local_kde: bool,
    /// Minimum mixture weight reserved for the full-support defensive `u`-space prior floor
    /// (`>= 1e-6`, default `1e-4`) so `log_prob` never evaluates to `-inf` inside support.
    pub defensive_prior_floor: f64,
    /// Miscoverage level `alpha in (0, 1)` for held-out split-conformal HPD calibration.
    pub conformal_alpha: f64,
    /// Deterministic Philox root seed.
    pub seed: u64,
}

impl Default for PrismConfig {
    fn default() -> Self {
        Self {
            max_epochs: None,
            hidden_dim: None,
            batch_size: 64,
            learning_rate: 3e-3,
            weight_decay: 1e-3,
            mdn_components: 6,
            mdn_df: None,
            flow_blocks: 8,
            flow_bins: 10,
            cm_charts: 6,
            cm_residual_blocks: 4,
            cm_bins: 10,
            enable_mdn: true,
            enable_haar_rqs: true,
            enable_maf_rqs: true,
            enable_gmm_maf_rqs: true,
            gmm_maf_components: 6,
            enable_joint_deepsets: true,
            joint_base_components: 6,
            enable_cm_rqs: true,
            enable_linear_gaussian: true,
            enable_local_kde: true,
            defensive_prior_floor: 1e-4,
            conformal_alpha: 0.10,
            seed: 42,
        }
    }
}

/// Pre-conditioned per-member summary cache stored inside [`ConditionedPrism`].
#[derive(Clone, Debug)]
enum ConditionedMemberCache {
    None,
    MdnRaw(Vec<f64>),
    MafBaseRaw(Option<Vec<f64>>),
    CmChartRaw(Vec<f64>),
    LinearMean(Vec<f64>),
    LocalKde(LocalKdeQuery),
    JointSummary {
        summary: Vec<f64>,
        base_raw: Option<Vec<f64>>,
    },
}

/// Active density head member inside a stacked [`PrismArtifact`] portfolio.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum PrismMember {
    /// Full-Cholesky conditional Gaussian/Student-$t$ mixture.
    Mdn(PrismMdn),
    /// Multi-block Haar-orthogonal RQS conditional normalizing flow.
    HaarRqs(PrismHaarRqs),
    /// Masked Autoregressive RQS (`MAF-RQS`) conditional normalizing flow (`d_theta <= 16`).
    MafRqs(MaskedAutoregressiveRqs),
    /// End-to-end jointly trained `CountAwareDeepSets` + `MAF-RQS` for `ExchangeableSet`.
    JointSetMafRqs(JointSetMafRqs),
    /// End-to-end jointly trained `DenseEmbeddingNet` + `MAF-RQS` for `DenseVector`.
    JointDenseMafRqs(JointDenseMafRqs),
    /// 2-stage warm-started Conditional Chart-Mixture RQS (`CM-RQS`).
    ChartMixtureRqs(ChartMixtureRqs),
    /// Fast closed-form CV-ridge conditional linear-Gaussian head.
    LinearGaussian(PrismLinearGaussian),
    /// Nonparametric normalized Local-Bank Shrinkage KDE.
    LocalKde(LocalBankKde),
    /// Heavy-tailed full-support Student-t (`df = 5`, `scale = 1.5`) defensive component in `u`-space.
    DefensivePrior {
        /// Whitened `u`-space dimension.
        dim: usize,
        /// Student-$t$ degrees of freedom.
        df: f64,
        /// Isotropic scale factor.
        scale: f64,
    },
}

impl PrismMember {
    /// Human-readable name of this portfolio member.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Mdn(_) => "prism_mdn",
            Self::HaarRqs(_) => "prism_haar_rqs",
            Self::MafRqs(f) => {
                if f.has_gmm_base() {
                    "prism_gmm_maf_rqs"
                } else {
                    "prism_maf_rqs"
                }
            }
            Self::JointSetMafRqs(_) => "joint_deepsets_maf_rqs",
            Self::JointDenseMafRqs(_) => "joint_dense_maf_rqs",
            Self::ChartMixtureRqs(_) => "chart_mixture_rqs",
            Self::LinearGaussian(_) => "prism_linear_gaussian",
            Self::LocalKde(_) => "local_bank_kde",
            Self::DefensivePrior { .. } => "defensive_prior",
        }
    }

    fn prepare_cache(&self, summary: &[f64]) -> ConditionedMemberCache {
        match self {
            Self::Mdn(m) => ConditionedMemberCache::MdnRaw(m.eval_raw(summary)),
            Self::MafRqs(f) => ConditionedMemberCache::MafBaseRaw(f.eval_base_raw(summary)),
            Self::ChartMixtureRqs(cm) => {
                ConditionedMemberCache::CmChartRaw(cm.eval_chart_raw(summary))
            }
            Self::LinearGaussian(lg) => {
                ConditionedMemberCache::LinearMean(lg.predict_mean(summary))
            }
            Self::LocalKde(kde) => ConditionedMemberCache::LocalKde(kde.query(summary)),
            Self::HaarRqs(_)
            | Self::JointSetMafRqs(_)
            | Self::JointDenseMafRqs(_)
            | Self::DefensivePrior { .. } => ConditionedMemberCache::None,
        }
    }

    fn prepare_cache_obs(
        &self,
        summary: &[f64],
        obs: Option<ObsRef<'_>>,
    ) -> ConditionedMemberCache {
        match (self, obs) {
            (Self::JointSetMafRqs(j), Some(ObsRef::Ragged(items, n_items))) => {
                let js = j.build_joint_summary(summary, items, n_items);
                let base_raw = j.eval_base_raw_from_joint(&js);
                ConditionedMemberCache::JointSummary {
                    summary: js,
                    base_raw,
                }
            }
            (Self::JointDenseMafRqs(j), Some(ObsRef::Dense(y))) => {
                let js = j.build_joint_summary(summary, y);
                let base_raw = j.eval_base_raw_from_joint(&js);
                ConditionedMemberCache::JointSummary {
                    summary: js,
                    base_raw,
                }
            }
            _ => self.prepare_cache(summary),
        }
    }

    fn log_prob_u(&self, u: &[f64], summary: &[f64], cache: &ConditionedMemberCache) -> f64 {
        match self {
            Self::Mdn(m) => match cache {
                ConditionedMemberCache::MdnRaw(raw) => m.log_prob_u_from_raw(u, raw),
                _ => m.log_prob_u(u, summary),
            },
            Self::HaarRqs(f) => f.log_prob_u(u, summary),
            Self::MafRqs(f) => f.log_prob_u(u, summary),
            Self::JointSetMafRqs(j) => match cache {
                ConditionedMemberCache::JointSummary { summary: js, .. } => {
                    j.log_prob_u_from_joint(u, js)
                }
                _ => f64::NEG_INFINITY,
            },
            Self::JointDenseMafRqs(j) => match cache {
                ConditionedMemberCache::JointSummary { summary: js, .. } => {
                    j.log_prob_u_from_joint(u, js)
                }
                _ => f64::NEG_INFINITY,
            },
            Self::ChartMixtureRqs(cm) => match cache {
                ConditionedMemberCache::CmChartRaw(raw) => cm.log_prob_u_from_raw(u, summary, raw),
                _ => cm.log_prob_u(u, summary),
            },
            Self::LinearGaussian(lg) => match cache {
                ConditionedMemberCache::LinearMean(mean) => lg.log_prob_u_with_mean(u, mean),
                _ => lg.log_prob_u(u, summary),
            },
            Self::LocalKde(kde) => match cache {
                ConditionedMemberCache::LocalKde(q) => q.log_prob_u(u),
                _ => kde.log_prob_u(u, summary),
            },
            Self::DefensivePrior { dim, df, scale } => {
                let mut scaled = vec![0.0; *dim];
                let inv_s = 1.0 / *scale;
                for j in 0..*dim {
                    scaled[j] = u[j] * inv_s;
                }
                log_pdf_standard_t(&scaled, *df) - (*dim as f64) * scale.ln()
            }
        }
    }

    fn log_prob_u_batch(
        &self,
        us: &[f64],
        d: usize,
        n: usize,
        summary: &[f64],
        cache: &ConditionedMemberCache,
        out: &mut [f64],
    ) {
        if n == 0 {
            return;
        }
        match self {
            Self::HaarRqs(f) => f.log_prob_u_batch(us, summary, n, out),
            Self::MafRqs(f) => f.log_prob_u_batch(us, summary, n, out),
            Self::JointSetMafRqs(j) => match cache {
                ConditionedMemberCache::JointSummary { summary: js, .. } => {
                    j.log_prob_u_batch_from_joint(us, js, n, out);
                }
                _ => out[..n].fill(f64::NEG_INFINITY),
            },
            Self::JointDenseMafRqs(j) => match cache {
                ConditionedMemberCache::JointSummary { summary: js, .. } => {
                    j.log_prob_u_batch_from_joint(us, js, n, out);
                }
                _ => out[..n].fill(f64::NEG_INFINITY),
            },
            Self::ChartMixtureRqs(cm) => match cache {
                ConditionedMemberCache::CmChartRaw(raw) => {
                    cm.log_prob_u_batch_from_raw(us, summary, raw, n, out);
                }
                _ => cm.log_prob_u_batch(us, summary, n, out),
            },
            _ => {
                for i in 0..n {
                    out[i] = self.log_prob_u(&us[i * d..(i + 1) * d], summary, cache);
                }
            }
        }
    }

    fn log_prob_u_pairs_batch(
        &self,
        us: &[f64],
        ss: &[f64],
        d: usize,
        s_dim: usize,
        n: usize,
        out: &mut [f64],
    ) {
        if n == 0 {
            return;
        }
        match self {
            Self::Mdn(m) => m.log_prob_u_pairs_batch(us, ss, n, out),
            Self::HaarRqs(f) => f.log_prob_u_pairs_batch(us, ss, n, out),
            Self::MafRqs(f) => f.log_prob_u_pairs_batch(us, ss, n, out),
            Self::ChartMixtureRqs(cm) => cm.log_prob_u_pairs_batch(us, ss, n, out),
            _ => {
                for i in 0..n {
                    out[i] = self.log_prob_u(
                        &us[i * d..(i + 1) * d],
                        &ss[i * s_dim..(i + 1) * s_dim],
                        &ConditionedMemberCache::None,
                    );
                }
            }
        }
    }

    fn sample_u(
        &self,
        summary: &[f64],
        cache: &ConditionedMemberCache,
        rng: &mut Substream,
    ) -> Vec<f64> {
        match self {
            Self::Mdn(m) => match cache {
                ConditionedMemberCache::MdnRaw(raw) => m.sample_u_from_raw(raw, rng),
                _ => m.sample_u(summary, rng),
            },
            Self::HaarRqs(f) => f.sample_u(summary, rng),
            Self::MafRqs(f) => f.sample_u(summary, rng),
            Self::JointSetMafRqs(j) => match cache {
                ConditionedMemberCache::JointSummary { summary: js, .. } => {
                    j.sample_u_from_joint(js, rng)
                }
                _ => vec![0.0; summary.len().min(1)],
            },
            Self::JointDenseMafRqs(j) => match cache {
                ConditionedMemberCache::JointSummary { summary: js, .. } => {
                    j.sample_u_from_joint(js, rng)
                }
                _ => vec![0.0; summary.len().min(1)],
            },
            Self::ChartMixtureRqs(cm) => match cache {
                ConditionedMemberCache::CmChartRaw(raw) => cm.sample_u_from_raw(summary, raw, rng),
                _ => cm.sample_u(summary, rng),
            },
            Self::LinearGaussian(lg) => match cache {
                ConditionedMemberCache::LinearMean(mean) => lg.sample_u_with_mean(mean, rng),
                _ => lg.sample_u(summary, rng),
            },
            Self::LocalKde(kde) => match cache {
                ConditionedMemberCache::LocalKde(q) => q.sample_u(rng),
                _ => kde.sample_u(summary, rng),
            },
            Self::DefensivePrior { dim, df, scale } => {
                let mut u = vec![0.0; *dim];
                sample_standard_t(*df, rng, &mut u);
                for ui in &mut u {
                    *ui *= *scale;
                }
                u
            }
        }
    }
}

mod ext_f64 {
    use serde::{Deserialize, Deserializer, Serializer, de};

    #[derive(Deserialize)]
    #[serde(untagged)]
    enum ExtF64Repr {
        Num(f64),
        Str(String),
    }

    #[allow(clippy::trivially_copy_pass_by_ref)]
    pub fn serialize<S: Serializer>(val: &f64, s: S) -> Result<S::Ok, S::Error> {
        if val.is_finite() {
            s.serialize_f64(*val)
        } else if val.is_nan() {
            s.serialize_str("nan")
        } else if val.is_sign_positive() {
            s.serialize_str("inf")
        } else {
            s.serialize_str("-inf")
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<f64, D::Error> {
        match ExtF64Repr::deserialize(d)? {
            ExtF64Repr::Num(v) => Ok(v),
            ExtF64Repr::Str(tag) => match tag.as_str() {
                "inf" | "+inf" | "Infinity" | "+Infinity" => Ok(f64::INFINITY),
                "-inf" | "-Infinity" => Ok(f64::NEG_INFINITY),
                "nan" | "NaN" => Ok(f64::NAN),
                other => Err(de::Error::custom(format!(
                    "invalid extended float literal: {other}"
                ))),
            },
        }
    }
}

mod ext_named_f64_vec {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    #[derive(Serialize, Deserialize)]
    struct Entry(String, #[serde(with = "super::ext_f64")] f64);

    pub fn serialize<S: Serializer>(items: &[(String, f64)], s: S) -> Result<S::Ok, S::Error> {
        let wrapped: Vec<Entry> = items.iter().map(|(k, v)| Entry(k.clone(), *v)).collect();
        wrapped.serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<(String, f64)>, D::Error> {
        let wrapped = Vec::<Entry>::deserialize(d)?;
        Ok(wrapped.into_iter().map(|Entry(k, v)| (k, v)).collect())
    }
}

mod ext_f64_vec {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    #[derive(Serialize, Deserialize)]
    #[serde(transparent)]
    struct Item(#[serde(with = "super::ext_f64")] f64);

    pub fn serialize<S: Serializer>(items: &[f64], s: S) -> Result<S::Ok, S::Error> {
        let wrapped: Vec<Item> = items.iter().copied().map(Item).collect();
        wrapped.serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<f64>, D::Error> {
        let wrapped = Vec::<Item>::deserialize(d)?;
        Ok(wrapped.into_iter().map(|Item(v)| v).collect())
    }
}

/// Held-out calibration diagnostics computed strictly on the untouched Calibration split.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PrismCalibrationSummary {
    /// Number of untouched calibration simulations.
    pub n_calibration: usize,
    /// Nominal miscoverage level `alpha`.
    pub conformal_alpha: f64,
    /// Finite-sample split-conformal HPD threshold on `-log q(theta | y)`.
    #[serde(with = "ext_f64")]
    pub conformal_hpd_threshold: f64,
    /// Mean proper log score `E[log q_theta(theta | y)]` on the untouched calibration split.
    #[serde(with = "ext_f64")]
    pub cal_mean_log_prob: f64,
    /// Held-out Energy Score on the untouched calibration split (lower is sharper & better calibrated).
    #[serde(with = "ext_f64")]
    pub cal_energy_score: f64,
    /// Median nearest-neighbor distance in summary space (frozen on the held-out selection split).
    #[serde(with = "ext_f64")]
    pub ood_median_dist: f64,
    /// 95th-percentile nearest-neighbor OOD threshold in summary space (frozen before calibration).
    #[serde(with = "ext_f64")]
    pub ood_q95_threshold: f64,
}

/// Summary of a fitted [`PrismArtifact`] portfolio.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PrismPortfolioSummary {
    /// Total input simulations.
    pub n_total: usize,
    /// Disjoint train split size.
    pub n_train: usize,
    /// Disjoint selection split size (EM stacking).
    pub n_selection: usize,
    /// Disjoint calibration split size (untouched by training & selection).
    pub n_calibration: usize,
    /// Parameter dimension `d_theta`.
    pub d_theta: usize,
    /// Encoded summary dimension `d_s`.
    pub summary_dim: usize,
    /// Names of active stacked members.
    pub active_members: Vec<String>,
    /// Convex stacking weights corresponding to `active_members` (summing to `1.0`).
    pub member_weights: Vec<f64>,
    /// Per-candidate selection-split mean NLL in `theta`-space `(name, nll)`.
    #[serde(with = "ext_named_f64_vec")]
    pub candidate_selection_nlls: Vec<(String, f64)>,
    /// Stacked portfolio selection-split mean NLL in `theta`-space.
    #[serde(with = "ext_f64")]
    pub stacked_selection_nll: f64,
    /// Stacked portfolio selection-split empirical Energy Score (`f64::INFINITY` if not evaluated).
    #[serde(default = "default_pos_inf", with = "ext_f64")]
    pub selection_energy_score: f64,
    /// Candidate heads that failed during training `(name, reason)`.
    #[serde(default)]
    pub failed_candidates: Vec<(String, String)>,
    /// Held-out untouched calibration split report.
    pub calibration: PrismCalibrationSummary,
}

const fn default_pos_inf() -> f64 {
    f64::INFINITY
}

/// Output of zero-retrain prior-shift importance resampling via [`ConditionedPrism::sample_with_prior_shift`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PriorShiftDraws {
    /// Systematic-resampled posterior draws under the new prior (`[n_out][d_theta]`).
    pub draws: Vec<Vec<f64>>,
    /// Raw log importance ratios `log p_new(theta_m) - log p_train(theta_m)` on candidates.
    #[serde(with = "ext_f64_vec")]
    pub candidate_log_ratios: Vec<f64>,
    /// Effective sample size `ESS = 1 / sum w_i^2` of normalized importance weights.
    pub ess: f64,
    /// HZ-PSIS Pareto tail shape `k_hat` (`< 0.5` finite variance, `< 0.7` reliable).
    pub psis_k_hat: Option<f64>,
}

/// Frozen, serializable Prism amortized posterior artifact.
///
/// Implements [`ExternalProposalAdapter`] directly so `Arc<PrismArtifact>` integrates
/// seamlessly with `numenomics_cascade::tce::proposal::ExternalProposal`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PrismArtifact {
    support: SupportTransform,
    encoder: PrismEncoder,
    members: Vec<PrismMember>,
    weights: Vec<f64>,
    log_weights: Vec<f64>,
    /// Compact standardized summary reference bank (`[n_ood_bank, summary_dim]`) for OOD scoring.
    ood_bank_s: Vec<f64>,
    n_ood_bank: usize,
    summary: PrismPortfolioSummary,
}

/// Cached conditioned Prism posterior `q_theta(. | y_obs)` for fast repeated sampling,
/// density evaluation, OOD diagnostics, and zero-retrain prior shift.
#[derive(Clone, Debug)]
pub struct ConditionedPrism<'a> {
    artifact: &'a PrismArtifact,
    summary_s: Vec<f64>,
    member_caches: Vec<ConditionedMemberCache>,
    cond_weights: Vec<f64>,
    cond_log_weights: Vec<f64>,
    ood_distance: f64,
}

/// Entry-point namespace for fitting Prism amortized inference artifacts.
#[derive(Clone, Copy, Debug)]
pub struct Prism;

impl Prism {
    /// Fit a [`PrismArtifact`] on dense observations `train_y [n_total, d_y]` and parameters
    /// `train_theta [n_total, d_theta]` with exact coordinate supports and strict 3-way split.
    ///
    /// # Errors
    /// Returns [`SbiError`] if inputs are too small, mismatched, non-finite, or invalid.
    #[allow(clippy::too_many_lines)]
    pub fn fit_dense(
        train_y: &[f64],
        n_total: usize,
        d_y: usize,
        train_theta: &[f64],
        d_theta: usize,
        supports: Option<Vec<ParamSupport>>,
        config: &PrismConfig,
    ) -> Result<PrismArtifact, SbiError> {
        if d_y == 0 || d_theta == 0 {
            return Err(SbiError::InvalidConfig {
                detail: "d_y and d_theta must be positive".to_owned(),
            });
        }
        let y_len = n_total
            .checked_mul(d_y)
            .ok_or_else(|| SbiError::InvalidConfig {
                detail: "n_total * d_y overflow".to_owned(),
            })?;
        let th_len = n_total
            .checked_mul(d_theta)
            .ok_or_else(|| SbiError::InvalidConfig {
                detail: "n_total * d_theta overflow".to_owned(),
            })?;
        if train_y.len() != y_len {
            return Err(SbiError::DimensionMismatch {
                expected: y_len,
                actual: train_y.len(),
            });
        }
        if train_theta.len() != th_len {
            return Err(SbiError::DimensionMismatch {
                expected: th_len,
                actual: train_theta.len(),
            });
        }
        let supports = supports.unwrap_or_else(|| vec![ParamSupport::Unbounded; d_theta]);
        if supports.len() != d_theta {
            return Err(SbiError::DimensionMismatch {
                expected: d_theta,
                actual: supports.len(),
            });
        }

        let (tr_idx, sel_idx, cal_idx) = build_three_way_split(n_total, config.seed)?;
        let n_tr = tr_idx.len();
        let n_sel = sel_idx.len();
        let n_cal = cal_idx.len();

        let tr_th = gather_rows(train_theta, d_theta, &tr_idx);
        let sel_th = gather_rows(train_theta, d_theta, &sel_idx);
        let cal_th = gather_rows(train_theta, d_theta, &cal_idx);

        let support = SupportTransform::fit(supports, &tr_th, n_tr)?;
        let (tr_u, _) = transform_rows_to_u(&support, &tr_th, n_tr)?;
        let (sel_u, sel_log_jac) = transform_rows_to_u(&support, &sel_th, n_sel)?;

        let tr_y = gather_rows(train_y, d_y, &tr_idx);
        let sel_y = gather_rows(train_y, d_y, &sel_idx);
        let cal_y = gather_rows(train_y, d_y, &cal_idx);
        let (base_encoder, base_tr_s) =
            PrismEncoder::fit_dense_with_train_summaries(&tr_y, n_tr, d_y, &tr_u, d_theta)?;
        let base_sel_s = encode_dense_indexed(&base_encoder, train_y, d_y, &sel_idx)?;

        let dense_ctx = Some((
            ObsSplit::Dense { ys: &tr_y, d_y },
            ObsSplit::Dense { ys: &sel_y, d_y },
        ));
        let cal_dense = Some(ObsSplit::Dense { ys: &cal_y, d_y });

        let base_cand = fit_portfolio_candidate(
            &support,
            &base_encoder,
            &base_tr_s,
            &tr_u,
            n_tr,
            &base_sel_s,
            &sel_u,
            &sel_log_jac,
            n_sel,
            dense_ctx,
            config,
        )?;

        // For high-dimensional all-discrete dense observations (d_y > 16), evaluate a separate
        // train-only pairwise-interaction candidate encoder gated strictly on the 15% selection
        // split with an explicit positive-margin safeguard. Calibration stays untouched.
        let (chosen_encoder, chosen_tr_s, chosen_sel_s, chosen_cand) = if base_encoder
            .is_all_discrete_compressed()
            && let Some(selected) = try_select_discrete_interaction_candidate(
                &support,
                &tr_y,
                n_tr,
                d_y,
                &tr_u,
                d_theta,
                train_y,
                &sel_idx,
                &sel_u,
                &sel_log_jac,
                &base_cand,
                config,
            )? {
            selected
        } else {
            (base_encoder, base_tr_s, base_sel_s, base_cand)
        };

        let cal_s = encode_dense_indexed(&chosen_encoder, train_y, d_y, &cal_idx)?;

        finalize_portfolio_artifact(
            support,
            chosen_encoder,
            &chosen_tr_s,
            n_tr,
            &chosen_sel_s,
            n_sel,
            &cal_s,
            &cal_th,
            n_cal,
            n_total,
            cal_dense,
            chosen_cand,
            config,
        )
    }

    /// Fit a [`PrismArtifact`] on variable-length ragged observations (`ExchangeableSet` or
    /// `Sequence1D`) packed in CSR format (`set_offsets.len() == n_total + 1`).
    ///
    /// # Errors
    /// Returns [`SbiError`] if schema is `DenseVector`, offsets are malformed, or data is insufficient.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn fit_ragged(
        schema: ObservationSchema,
        items_flat: &[f64],
        set_offsets: &[usize],
        train_theta: &[f64],
        d_theta: usize,
        supports: Option<Vec<ParamSupport>>,
        config: &PrismConfig,
    ) -> Result<PrismArtifact, SbiError> {
        Self::fit_ragged_inner(
            schema,
            items_flat,
            set_offsets,
            train_theta,
            d_theta,
            supports,
            config,
            20,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(crate) fn fit_ragged_inner(
        schema: ObservationSchema,
        items_flat: &[f64],
        set_offsets: &[usize],
        train_theta: &[f64],
        d_theta: usize,
        supports: Option<Vec<ParamSupport>>,
        config: &PrismConfig,
        max_extra: usize,
    ) -> Result<PrismArtifact, SbiError> {
        schema.validate()?;
        if matches!(schema, ObservationSchema::DenseVector { .. }) {
            return Err(SbiError::InvalidConfig {
                detail: "use Prism::fit_dense for DenseVector schema".to_owned(),
            });
        }
        if d_theta == 0 {
            return Err(SbiError::InvalidConfig {
                detail: "d_theta must be positive".to_owned(),
            });
        }
        if set_offsets.len() < 2 {
            return Err(SbiError::InsufficientData {
                detail: "set_offsets must have length n_total + 1".to_owned(),
            });
        }
        let n_total = set_offsets.len() - 1;
        let elem_dim = schema.elem_dim();
        validate_csr_offsets(set_offsets, items_flat.len(), elem_dim)?;
        let th_len = n_total
            .checked_mul(d_theta)
            .ok_or_else(|| SbiError::InvalidConfig {
                detail: "n_total * d_theta overflow".to_owned(),
            })?;
        if train_theta.len() != th_len {
            return Err(SbiError::DimensionMismatch {
                expected: th_len,
                actual: train_theta.len(),
            });
        }
        let supports = supports.unwrap_or_else(|| vec![ParamSupport::Unbounded; d_theta]);
        if supports.len() != d_theta {
            return Err(SbiError::DimensionMismatch {
                expected: d_theta,
                actual: supports.len(),
            });
        }

        let (tr_idx, sel_idx, cal_idx) = build_three_way_split(n_total, config.seed)?;
        let n_tr = tr_idx.len();
        let n_sel = sel_idx.len();
        let n_cal = cal_idx.len();

        let tr_th = gather_rows(train_theta, d_theta, &tr_idx);
        let sel_th = gather_rows(train_theta, d_theta, &sel_idx);
        let cal_th = gather_rows(train_theta, d_theta, &cal_idx);

        let support = SupportTransform::fit(supports, &tr_th, n_tr)?;
        let (tr_u, _) = transform_rows_to_u(&support, &tr_th, n_tr)?;
        let (sel_u, sel_log_jac) = transform_rows_to_u(&support, &sel_th, n_sel)?;

        // Repack train-only CSR buffer so encoder sees strictly train split.
        let mut tr_items = Vec::new();
        let mut tr_offsets = Vec::with_capacity(n_tr + 1);
        tr_offsets.push(0);
        for &orig in &tr_idx {
            let s0 = set_offsets[orig];
            let s1 = set_offsets[orig + 1];
            tr_items.extend_from_slice(&items_flat[s0 * elem_dim..s1 * elem_dim]);
            tr_offsets.push(tr_offsets.last().copied().unwrap_or(0) + (s1 - s0));
        }

        let (encoder, tr_s) = PrismEncoder::fit_ragged_with_train_summaries_budget(
            schema,
            &tr_items,
            &tr_offsets,
            &tr_u,
            d_theta,
            config.seed,
            max_extra,
        )?;
        let s_dim = encoder.summary_dim();

        let mut sel_s = vec![0.0; n_sel * s_dim];
        let mut sel_items = Vec::new();
        let mut sel_offsets = Vec::with_capacity(n_sel + 1);
        sel_offsets.push(0);
        for (i, &orig) in sel_idx.iter().enumerate() {
            let s0 = set_offsets[orig];
            let s1 = set_offsets[orig + 1];
            let slice = &items_flat[s0 * elem_dim..s1 * elem_dim];
            encoder.encode_ragged_into(slice, s1 - s0, &mut sel_s[i * s_dim..(i + 1) * s_dim])?;
            sel_items.extend_from_slice(slice);
            sel_offsets.push(sel_offsets.last().copied().unwrap_or(0) + (s1 - s0));
        }
        let mut cal_s = vec![0.0; n_cal * s_dim];
        let mut cal_items = Vec::new();
        let mut cal_offsets = Vec::with_capacity(n_cal + 1);
        cal_offsets.push(0);
        for (i, &orig) in cal_idx.iter().enumerate() {
            let s0 = set_offsets[orig];
            let s1 = set_offsets[orig + 1];
            let slice = &items_flat[s0 * elem_dim..s1 * elem_dim];
            encoder.encode_ragged_into(slice, s1 - s0, &mut cal_s[i * s_dim..(i + 1) * s_dim])?;
            cal_items.extend_from_slice(slice);
            cal_offsets.push(cal_offsets.last().copied().unwrap_or(0) + (s1 - s0));
        }

        let obs_ctx = if matches!(schema, ObservationSchema::ExchangeableSet { .. }) {
            Some((
                ObsSplit::Ragged {
                    items: &tr_items,
                    offsets: &tr_offsets,
                    item_dim: elem_dim,
                },
                ObsSplit::Ragged {
                    items: &sel_items,
                    offsets: &sel_offsets,
                    item_dim: elem_dim,
                },
            ))
        } else {
            None
        };
        let cal_obs = if matches!(schema, ObservationSchema::ExchangeableSet { .. }) {
            Some(ObsSplit::Ragged {
                items: &cal_items,
                offsets: &cal_offsets,
                item_dim: elem_dim,
            })
        } else {
            None
        };

        let selected = fit_portfolio_candidate(
            &support,
            &encoder,
            &tr_s,
            &tr_u,
            n_tr,
            &sel_s,
            &sel_u,
            &sel_log_jac,
            n_sel,
            obs_ctx,
            config,
        )?;

        finalize_portfolio_artifact(
            support, encoder, &tr_s, n_tr, &sel_s, n_sel, &cal_s, &cal_th, n_cal, n_total, cal_obs,
            selected, config,
        )
    }
}

type ThreeWaySplit = (Vec<usize>, Vec<usize>, Vec<usize>);
type BatchSampleResult = (Vec<f64>, Vec<f64>, Vec<f64>);

#[derive(Clone, Copy)]
enum ObsRef<'a> {
    Dense(&'a [f64]),
    Ragged(&'a [f64], usize),
}

#[derive(Clone, Copy)]
enum ObsSplit<'a> {
    Dense {
        ys: &'a [f64],
        d_y: usize,
    },
    Ragged {
        items: &'a [f64],
        offsets: &'a [usize],
        item_dim: usize,
    },
}

impl<'a> ObsSplit<'a> {
    #[inline]
    fn obs(&self, idx: usize) -> ObsRef<'a> {
        match *self {
            Self::Dense { ys, d_y } => ObsRef::Dense(&ys[idx * d_y..(idx + 1) * d_y]),
            Self::Ragged {
                items,
                offsets,
                item_dim,
            } => {
                let s0 = offsets[idx];
                let s1 = offsets[idx + 1];
                ObsRef::Ragged(&items[s0 * item_dim..s1 * item_dim], s1 - s0)
            }
        }
    }
}

/// Deterministic strict 3-way disjoint index partition: 75% Train / 15% Selection / 10% Calibration.
fn build_three_way_split(n_total: usize, seed: u64) -> Result<ThreeWaySplit, SbiError> {
    if n_total < 24 {
        return Err(SbiError::InsufficientData {
            detail: format!(
                "Prism requires at least 24 simulations for 3-way split, got {n_total}"
            ),
        });
    }
    let mut perm: Vec<usize> = (0..n_total).collect();
    let mut rng = Substream::new(seed, PhaseDomain::Pilot, 0x5052_5350, 0);
    shuffle_indices(&mut perm, &mut rng);

    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let (n_sel, n_cal) = if n_total >= 64 {
        let sel = (((n_total as f64) * 0.15).round() as usize).max(8);
        let cal = (((n_total as f64) * 0.10).round() as usize).max(8);
        (sel, cal)
    } else {
        let sel = (((n_total as f64) * 0.15).round() as usize).max(4);
        let cal = (((n_total as f64) * 0.10).round() as usize).max(4);
        (sel, cal)
    };
    let n_tr = n_total - n_sel - n_cal;
    let cal_idx = perm.split_off(n_tr + n_sel);
    let sel_idx = perm.split_off(n_tr);
    Ok((perm, sel_idx, cal_idx))
}

fn gather_rows(data: &[f64], dim: usize, indices: &[usize]) -> Vec<f64> {
    let mut out = Vec::with_capacity(indices.len() * dim);
    for &idx in indices {
        out.extend_from_slice(&data[idx * dim..(idx + 1) * dim]);
    }
    out
}

fn encode_dense_indexed(
    encoder: &PrismEncoder,
    data: &[f64],
    d_y: usize,
    indices: &[usize],
) -> Result<Vec<f64>, SbiError> {
    let s_dim = encoder.summary_dim();
    let mut out = vec![0.0; indices.len() * s_dim];
    for (i, &orig) in indices.iter().enumerate() {
        encoder.encode_dense_into(
            &data[orig * d_y..(orig + 1) * d_y],
            &mut out[i * s_dim..(i + 1) * s_dim],
        )?;
    }
    Ok(out)
}

fn transform_rows_to_u(
    support: &SupportTransform,
    thetas: &[f64],
    n: usize,
) -> Result<(Vec<f64>, Vec<f64>), SbiError> {
    let d = support.dim();
    let mut us = vec![0.0; n * d];
    let mut log_jacs = vec![0.0; n];
    for i in 0..n {
        log_jacs[i] =
            support.theta_to_u(&thetas[i * d..(i + 1) * d], &mut us[i * d..(i + 1) * d])?;
    }
    Ok((us, log_jacs))
}

struct SelectedPortfolioCandidate {
    active_members: Vec<PrismMember>,
    active_weights: Vec<f64>,
    active_names: Vec<String>,
    candidate_selection_nlls: Vec<(String, f64)>,
    nll_opt: f64,
    em_sel_lps: Vec<f64>,
    stacked_selection_nll: f64,
    stacked_sel_lps: Vec<f64>,
    selection_energy_score: f64,
    failed_candidates: Vec<(String, String)>,
}

fn eval_stacked_sel_lps(sel_lps: &[Vec<f64>], weights: &[f64]) -> Vec<f64> {
    let m_tot = sel_lps.len();
    let n_sel = sel_lps.first().map_or(0, Vec::len);
    let log_w: Vec<f64> = weights
        .iter()
        .map(|&v| if v > 0.0 { v.ln() } else { f64::NEG_INFINITY })
        .collect();
    let mut terms = vec![f64::NEG_INFINITY; m_tot];
    let mut out = Vec::with_capacity(n_sel);
    for i in 0..n_sel {
        for m in 0..m_tot {
            terms[m] = if weights[m] > 0.0 {
                log_w[m] + sel_lps[m][i]
            } else {
                f64::NEG_INFINITY
            };
        }
        out.push(log_sum_exp(&terms));
    }
    out
}

fn paired_log_score_clears_margin(base_lps: &[f64], cand_lps: &[f64]) -> bool {
    let n = base_lps.len();
    if n == 0 || cand_lps.len() != n || !cand_lps.iter().all(|v| v.is_finite()) {
        return false;
    }
    if !base_lps.iter().all(|v| v.is_finite()) {
        return true;
    }
    let inv_n = 1.0 / (n as f64);
    let mut sum_d = 0.0;
    for i in 0..n {
        sum_d += cand_lps[i] - base_lps[i];
    }
    let mean_d = sum_d * inv_n;
    if !mean_d.is_finite() || mean_d < INTERACTION_MIN_NLL_MARGIN {
        return false;
    }
    if n < 2 {
        return true;
    }
    let mut var_d = 0.0;
    for i in 0..n {
        let diff = (cand_lps[i] - base_lps[i]) - mean_d;
        var_d += diff * diff;
    }
    let se_d = (var_d / (((n - 1) * n) as f64)).sqrt();
    mean_d > INTERACTION_PAIRED_SE_Z * se_d
}

/// Positive-margin safeguard gating the discrete pairwise-interaction candidate on the untouched
/// 15% selection split. Requires a genuine improvement in both pure EM log-score stacking and the
/// final energy-refined portfolio, exceeding both the absolute nat margin and paired SE threshold.
fn interaction_candidate_clears_margin(
    base: &SelectedPortfolioCandidate,
    cand: &SelectedPortfolioCandidate,
) -> bool {
    if !cand.nll_opt.is_finite() || !cand.stacked_selection_nll.is_finite() {
        return false;
    }
    if !base.nll_opt.is_finite() || !base.stacked_selection_nll.is_finite() {
        return true;
    }
    let em_gain = base.nll_opt - cand.nll_opt;
    let stacked_gain = base.stacked_selection_nll - cand.stacked_selection_nll;
    em_gain >= INTERACTION_MIN_NLL_MARGIN
        && stacked_gain >= INTERACTION_MIN_NLL_MARGIN
        && paired_log_score_clears_margin(&base.em_sel_lps, &cand.em_sel_lps)
        && paired_log_score_clears_margin(&base.stacked_sel_lps, &cand.stacked_sel_lps)
}

/// Fit and selection-gate the discrete pairwise-interaction candidate encoder on `(train, sel)`
/// strictly without touching the calibration split. Returns `Some(...)` only when train-only
/// pair screening finds informative pairs and the resulting portfolio clears the positive-margin
/// safeguard over `base_cand` on the 15% selection split.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn try_select_discrete_interaction_candidate(
    support: &SupportTransform,
    tr_y: &[f64],
    n_tr: usize,
    d_y: usize,
    tr_u: &[f64],
    d_theta: usize,
    train_y: &[f64],
    sel_idx: &[usize],
    sel_u: &[f64],
    sel_log_jac: &[f64],
    base_cand: &SelectedPortfolioCandidate,
    config: &PrismConfig,
) -> Result<Option<(PrismEncoder, Vec<f64>, Vec<f64>, SelectedPortfolioCandidate)>, SbiError> {
    let Some((int_encoder, int_tr_s)) =
        PrismEncoder::fit_dense_discrete_interaction_with_train_summaries(
            tr_y, n_tr, d_y, tr_u, d_theta,
        )?
    else {
        return Ok(None);
    };
    let int_sel_s = encode_dense_indexed(&int_encoder, train_y, d_y, sel_idx)?;
    let int_cand = fit_portfolio_candidate(
        support,
        &int_encoder,
        &int_tr_s,
        tr_u,
        n_tr,
        &int_sel_s,
        sel_u,
        sel_log_jac,
        sel_idx.len(),
        None,
        config,
    )?;
    if interaction_candidate_clears_margin(base_cand, &int_cand) {
        Ok(Some((int_encoder, int_tr_s, int_sel_s, int_cand)))
    } else {
        Ok(None)
    }
}

/// Core 2-split portfolio trainer and EM stacker (strictly Train + Selection; never touches Calibration).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn fit_portfolio_candidate(
    support: &SupportTransform,
    encoder: &PrismEncoder,
    tr_s: &[f64],
    tr_u: &[f64],
    n_tr: usize,
    sel_s: &[f64],
    sel_u: &[f64],
    sel_log_jac: &[f64],
    n_sel: usize,
    obs_ctx: Option<(ObsSplit<'_>, ObsSplit<'_>)>,
    config: &PrismConfig,
) -> Result<SelectedPortfolioCandidate, SbiError> {
    let d_theta = support.dim();
    let s_dim = encoder.summary_dim();

    if !config.conformal_alpha.is_finite()
        || config.conformal_alpha <= 0.0
        || config.conformal_alpha >= 1.0
    {
        return Err(SbiError::InvalidConfig {
            detail: format!(
                "conformal_alpha must lie in (0, 1), got {}",
                config.conformal_alpha
            ),
        });
    }
    let defensive_floor = config.defensive_prior_floor.clamp(1e-6, 0.1);

    // Budget-adaptive neural width, depth, regularization & epochs when omitted.
    let default_hidden = if n_tr < 160 {
        32
    } else if n_tr < 1000 {
        48
    } else if n_tr <= 3000 {
        64
    } else if n_tr <= 10_000 {
        96
    } else {
        128
    };
    let hidden_dim = config.hidden_dim.unwrap_or(default_hidden);
    let eff_weight_decay = if config.hidden_dim.is_none() && n_tr < 1200 {
        config.weight_decay.max(5e-3)
    } else {
        config.weight_decay
    };
    let default_epochs = if n_tr < 160 {
        35
    } else if n_tr < 600 {
        75
    } else if n_tr <= 2500 {
        115
    } else {
        140
    };
    let max_epochs = config.max_epochs.unwrap_or(default_epochs);

    // Fit candidate members strictly on train split (zero peeking at selection or calibration).
    let fit_mdn = || -> Option<Result<PrismMember, String>> {
        if !config.enable_mdn {
            return None;
        }
        let mdn_cfg = PrismMdnConfig {
            n_components: config.mdn_components.clamp(1, 8),
            df: config.mdn_df,
            hidden_dim,
            max_epochs,
            batch_size: config.batch_size,
            learning_rate: config.learning_rate,
            weight_decay: eff_weight_decay,
            seed: config.seed.wrapping_add(101),
        };
        Some(
            PrismMdn::fit(tr_s, tr_u, n_tr, s_dim, d_theta, &mdn_cfg)
                .map(PrismMember::Mdn)
                .map_err(|e| e.to_string()),
        )
    };

    let flow_blocks = if config.hidden_dim.is_none() {
        if n_tr < 160 {
            config.flow_blocks.clamp(1, 3)
        } else if n_tr < 1200 {
            config.flow_blocks.clamp(1, 4)
        } else if n_tr < 4000 {
            config.flow_blocks.clamp(1, 6)
        } else {
            config.flow_blocks.max(1)
        }
    } else {
        config.flow_blocks.max(1)
    };

    let fit_flow = || -> Option<Result<PrismMember, String>> {
        if !config.enable_haar_rqs {
            return None;
        }
        let flow_cfg = PrismHaarRqsConfig {
            n_blocks: flow_blocks,
            n_bins: config.flow_bins.clamp(2, 16),
            bound: 4.5,
            base_df: None,
            hidden_dim,
            max_epochs,
            batch_size: config.batch_size,
            learning_rate: config.learning_rate,
            weight_decay: eff_weight_decay,
            seed: config.seed.wrapping_add(202),
        };
        Some(
            PrismHaarRqs::fit(tr_s, tr_u, n_tr, s_dim, d_theta, &flow_cfg)
                .map(PrismMember::HaarRqs)
                .map_err(|e| e.to_string()),
        )
    };

    let fit_flow_t = || -> Option<Result<PrismMember, String>> {
        if !config.enable_haar_rqs || n_tr < 256 {
            return None;
        }
        let flow_cfg = PrismHaarRqsConfig {
            n_blocks: flow_blocks,
            n_bins: config.flow_bins.clamp(2, 16),
            bound: 5.0,
            base_df: Some(7.0),
            hidden_dim,
            max_epochs,
            batch_size: config.batch_size,
            learning_rate: config.learning_rate,
            weight_decay: eff_weight_decay,
            seed: config.seed.wrapping_add(257),
        };
        Some(
            PrismHaarRqs::fit(tr_s, tr_u, n_tr, s_dim, d_theta, &flow_cfg)
                .map(PrismMember::HaarRqs)
                .map_err(|e| e.to_string()),
        )
    };

    let fit_cm = || -> Option<Result<PrismMember, String>> {
        if !config.enable_cm_rqs {
            return None;
        }
        let cm_charts = if config.hidden_dim.is_none() && n_tr < 1200 {
            config.cm_charts.clamp(2, 4)
        } else {
            config.cm_charts.clamp(1, 8)
        };
        let cm_res_blocks = if config.hidden_dim.is_none() && n_tr < 1200 {
            config.cm_residual_blocks.clamp(1, 2)
        } else {
            config.cm_residual_blocks.max(1)
        };
        let cm_cfg = ChartMixtureRqsConfig {
            n_charts: cm_charts,
            n_residual_blocks: cm_res_blocks,
            n_bins: config.cm_bins.clamp(2, 16),
            bound: 4.5,
            chart_hidden_dim: hidden_dim,
            flow_hidden_dim: (hidden_dim * 3 / 4).max(16),
            max_epochs,
            batch_size: config.batch_size,
            learning_rate: config.learning_rate,
            weight_decay: eff_weight_decay,
            seed: config.seed.wrapping_add(303),
        };
        Some(
            ChartMixtureRqs::fit(tr_s, tr_u, n_tr, s_dim, d_theta, &cm_cfg)
                .map(PrismMember::ChartMixtureRqs)
                .map_err(|e| e.to_string()),
        )
    };

    let fit_maf = || -> Option<Result<PrismMember, String>> {
        if !config.enable_maf_rqs || !(2..=MAF_RQS_MAX_AUTO_DIM).contains(&d_theta) || n_tr < 256 {
            return None;
        }
        let maf_blocks = if n_tr < 160 {
            2
        } else if n_tr < 1200 {
            4
        } else {
            5
        };
        let maf_cfg = MaskedAutoregressiveRqsConfig {
            n_blocks: maf_blocks,
            n_bins: config.flow_bins.clamp(8, 14).max(12),
            bound: 5.0,
            base_df: Some(7.0),
            n_base_components: 1,
            hidden_dim: hidden_dim.max(4 * d_theta),
            max_epochs,
            batch_size: config.batch_size,
            learning_rate: config.learning_rate,
            weight_decay: eff_weight_decay,
            seed: config.seed.wrapping_add(283),
        };
        Some(
            MaskedAutoregressiveRqs::fit(tr_s, tr_u, n_tr, s_dim, d_theta, &maf_cfg)
                .map(PrismMember::MafRqs)
                .map_err(|e| e.to_string()),
        )
    };

    let fit_gmm_maf = || -> Option<Result<PrismMember, String>> {
        if !config.enable_maf_rqs
            || !config.enable_gmm_maf_rqs
            || config.gmm_maf_components < 2
            || !(2..=MAF_RQS_MAX_AUTO_DIM).contains(&d_theta)
            || n_tr < 256
        {
            return None;
        }
        let maf_blocks = if n_tr < 160 {
            2
        } else if n_tr < 1200 {
            4
        } else {
            5
        };
        let gmm_cfg = MaskedAutoregressiveRqsConfig {
            n_blocks: maf_blocks,
            n_bins: config.flow_bins.clamp(8, 14).max(12),
            bound: 5.0,
            base_df: Some(7.0),
            n_base_components: config.gmm_maf_components.clamp(2, 12),
            hidden_dim: hidden_dim.max(4 * d_theta),
            max_epochs,
            batch_size: config.batch_size,
            learning_rate: config.learning_rate,
            weight_decay: eff_weight_decay.max(5e-3),
            seed: config.seed.wrapping_add(289),
        };
        Some(
            MaskedAutoregressiveRqs::fit(tr_s, tr_u, n_tr, s_dim, d_theta, &gmm_cfg)
                .map(PrismMember::MafRqs)
                .map_err(|e| e.to_string()),
        )
    };

    let fit_joint_enc = || -> Option<Result<PrismMember, String>> {
        let (tr_obs, _) = obs_ctx?;
        if !config.enable_joint_deepsets
            || !(2..=MAF_RQS_MAX_AUTO_DIM).contains(&d_theta)
            || n_tr < 256
        {
            return None;
        }
        let j_blocks = if n_tr < 1200 { 4 } else { 5 };
        let joint_k = if config.joint_base_components >= 2 {
            config.joint_base_components.clamp(2, 12)
        } else {
            1
        };
        match tr_obs {
            ObsSplit::Ragged {
                items,
                offsets,
                item_dim,
            } => {
                let ds_cfg = JointSetMafRqsConfig {
                    set_hidden_dim: 24,
                    embed_dim: 16,
                    n_blocks: j_blocks,
                    n_bins: config.flow_bins.clamp(8, 14).max(12),
                    bound: 5.0,
                    base_df: Some(7.0),
                    n_base_components: joint_k,
                    flow_hidden_dim: hidden_dim.max(4 * d_theta),
                    max_epochs: max_epochs.min(95),
                    batch_size: config.batch_size,
                    learning_rate: config.learning_rate,
                    weight_decay: eff_weight_decay,
                    seed: config.seed.wrapping_add(293),
                };
                Some(
                    JointSetMafRqs::fit(
                        items, offsets, item_dim, tr_s, tr_u, n_tr, s_dim, d_theta, &ds_cfg,
                    )
                    .map(PrismMember::JointSetMafRqs)
                    .map_err(|e| e.to_string()),
                )
            }
            ObsSplit::Dense { ys, d_y } => {
                let active_cols = encoder.dense_active_cols();
                let jd_cfg = JointDenseMafRqsConfig {
                    dense_hidden_dim: 32,
                    embed_dim: 16,
                    n_blocks: j_blocks,
                    n_bins: config.flow_bins.clamp(8, 14).max(12),
                    bound: 5.0,
                    base_df: Some(7.0),
                    n_base_components: joint_k,
                    flow_hidden_dim: hidden_dim.max(4 * d_theta),
                    max_epochs: max_epochs.min(95),
                    batch_size: config.batch_size,
                    learning_rate: config.learning_rate,
                    weight_decay: eff_weight_decay.max(5e-3),
                    seed: config.seed.wrapping_add(297),
                };
                Some(
                    JointDenseMafRqs::fit(
                        ys,
                        d_y,
                        active_cols,
                        tr_s,
                        tr_u,
                        n_tr,
                        s_dim,
                        d_theta,
                        &jd_cfg,
                    )
                    .map(PrismMember::JointDenseMafRqs)
                    .map_err(|e| e.to_string()),
                )
            }
        }
    };

    #[cfg(feature = "parallel")]
    let (((mdn_res, flow_t_res), ((maf_res, gmm_maf_res), joint_enc_res)), (flow_res, cm_res)) =
        rayon::join(
            || {
                rayon::join(
                    || rayon::join(fit_mdn, fit_flow_t),
                    || rayon::join(|| rayon::join(fit_maf, fit_gmm_maf), fit_joint_enc),
                )
            },
            || rayon::join(fit_flow, fit_cm),
        );
    #[cfg(not(feature = "parallel"))]
    let (mdn_res, flow_t_res, maf_res, gmm_maf_res, joint_enc_res, flow_res, cm_res) = (
        fit_mdn(),
        fit_flow_t(),
        fit_maf(),
        fit_gmm_maf(),
        fit_joint_enc(),
        fit_flow(),
        fit_cm(),
    );

    let mut candidates: Vec<PrismMember> = Vec::new();
    let mut failed_candidates: Vec<(String, String)> = Vec::new();
    for (label, outcome) in [
        ("prism_mdn", mdn_res),
        ("prism_haar_rqs", flow_res),
        ("prism_haar_rqs_t7", flow_t_res),
        ("prism_maf_rqs", maf_res),
        ("prism_gmm_maf_rqs", gmm_maf_res),
        ("joint_encoder_maf_rqs", joint_enc_res),
        ("chart_mixture_rqs", cm_res),
    ] {
        match outcome {
            Some(Ok(member)) => candidates.push(member),
            Some(Err(err)) => failed_candidates.push((label.to_owned(), err)),
            None => {}
        }
    }

    if config.enable_linear_gaussian {
        match PrismLinearGaussian::fit(tr_s, tr_u, n_tr, s_dim, d_theta) {
            Ok(lg) => candidates.push(PrismMember::LinearGaussian(lg)),
            Err(e) => failed_candidates.push(("prism_linear_gaussian".to_owned(), e.to_string())),
        }
        let lin_prefix = encoder.direct_linear_prefix_dim();
        if lin_prefix > 0 && lin_prefix < s_dim {
            match PrismLinearGaussian::fit_prefix(tr_s, tr_u, n_tr, s_dim, lin_prefix, d_theta) {
                Ok(lg_direct) => candidates.push(PrismMember::LinearGaussian(lg_direct)),
                Err(e) => {
                    failed_candidates.push(("prism_direct_linear".to_owned(), e.to_string()));
                }
            }
        }
    }

    if config.enable_local_kde {
        match LocalBankKde::fit(tr_s, tr_u, n_tr, sel_s, sel_u, n_sel, s_dim, d_theta) {
            Ok(kde) => candidates.push(PrismMember::LocalKde(kde)),
            Err(e) => failed_candidates.push(("local_bank_kde".to_owned(), e.to_string())),
        }
    }

    // Always append full-support whitened u-space defensive Student-t prior component.
    let prior_idx = candidates.len();
    candidates.push(PrismMember::DefensivePrior {
        dim: d_theta,
        df: DEFENSIVE_U_DF,
        scale: DEFENSIVE_U_SCALE,
    });

    // Evaluate [n_candidates, n_sel] exact theta-space log densities on untouched Selection split.
    let m_tot = candidates.len();
    let mut sel_lps = vec![vec![f64::NEG_INFINITY; n_sel]; m_tot];
    let mut candidate_selection_nlls = Vec::with_capacity(m_tot);
    let inv_sel = 1.0 / (n_sel as f64);

    let sel_obs = obs_ctx.map(|(_, s)| s);
    let mut lp_u_buf = vec![0.0; n_sel];
    for (m, member) in candidates.iter().enumerate() {
        match (member, sel_obs) {
            (PrismMember::JointSetMafRqs(j), Some(ObsSplit::Ragged { items, offsets, .. })) => {
                j.log_prob_u_ragged_split(sel_u, sel_s, items, offsets, n_sel, &mut lp_u_buf);
            }
            (PrismMember::JointDenseMafRqs(j), Some(ObsSplit::Dense { ys, .. })) => {
                j.log_prob_u_dense_split(sel_u, sel_s, ys, n_sel, &mut lp_u_buf);
            }
            _ => {
                member.log_prob_u_pairs_batch(sel_u, sel_s, d_theta, s_dim, n_sel, &mut lp_u_buf);
            }
        }
        let mut nll = 0.0;
        let mut all_finite = true;
        for i in 0..n_sel {
            let lp_theta = lp_u_buf[i] + sel_log_jac[i];
            if lp_theta.is_finite() {
                sel_lps[m][i] = lp_theta;
                nll -= lp_theta * inv_sel;
            } else {
                all_finite = false;
                sel_lps[m][i] = f64::NEG_INFINITY;
            }
        }
        candidate_selection_nlls.push((
            member.name().to_owned(),
            if all_finite { nll } else { f64::INFINITY },
        ));
    }

    // 50 monotone EM steps on Selection split with defensive floor & < 1e-2 pruning (drops
    // negligible <1% multi-MB neural heads cleanly without harming held-out NLL), followed by
    // Energy-Score-aligned convex simplex refinement bounded within 0.05 nats of NLL_opt.
    let (w_nll, nll_opt) = em_stack_selection(&sel_lps, prior_idx, defensive_floor, 1e-2);
    let em_sel_lps = eval_stacked_sel_lps(&sel_lps, &w_nll);
    let (raw_weights, stacked_selection_nll, selection_energy_score) =
        refine_weights_energy_constrained(
            &candidates,
            support,
            sel_s,
            sel_u,
            n_sel,
            s_dim,
            d_theta,
            &sel_lps,
            &w_nll,
            nll_opt,
            prior_idx,
            defensive_floor,
            sel_obs,
            config.seed,
        );
    let stacked_sel_lps = eval_stacked_sel_lps(&sel_lps, &raw_weights);

    let mut active_members = Vec::new();
    let mut active_weights = Vec::new();
    let mut active_names = Vec::new();
    for (member, w) in candidates.into_iter().zip(raw_weights) {
        if w > 0.0 {
            active_names.push(member.name().to_owned());
            active_members.push(member);
            active_weights.push(w);
        }
    }

    Ok(SelectedPortfolioCandidate {
        active_members,
        active_weights,
        active_names,
        candidate_selection_nlls,
        nll_opt,
        em_sel_lps,
        stacked_selection_nll,
        stacked_sel_lps,
        selection_energy_score,
        failed_candidates,
    })
}

/// Freeze OOD thresholds on Selection split and calibrate strictly on untouched Calibration split.
#[allow(clippy::too_many_arguments)]
fn finalize_portfolio_artifact(
    support: SupportTransform,
    encoder: PrismEncoder,
    tr_s: &[f64],
    n_tr: usize,
    sel_s: &[f64],
    n_sel: usize,
    cal_s: &[f64],
    cal_th: &[f64],
    n_cal: usize,
    n_total: usize,
    cal_obs: Option<ObsSplit<'_>>,
    selected: SelectedPortfolioCandidate,
    config: &PrismConfig,
) -> Result<PrismArtifact, SbiError> {
    let d_theta = support.dim();
    let s_dim = encoder.summary_dim();
    let SelectedPortfolioCandidate {
        active_members,
        active_weights,
        active_names,
        candidate_selection_nlls,
        stacked_selection_nll,
        selection_energy_score,
        failed_candidates,
        ..
    } = selected;
    let log_weights: Vec<f64> = active_weights.iter().map(|&w| w.ln()).collect();

    // Build compact OOD reference summary bank from train split and freeze OOD threshold
    // strictly on the held-out Selection split before evaluating the untouched Calibration split.
    let (ood_bank_s, n_ood_bank) = build_ood_bank(tr_s, n_tr, s_dim);
    let (ood_median_dist, ood_q95_threshold) =
        estimate_frozen_ood_thresholds(&ood_bank_s, n_ood_bank, sel_s, n_sel, s_dim);

    // Construct artifact with its final frozen OOD rule before evaluating Calibration split.
    let placeholder_cal = PrismCalibrationSummary {
        n_calibration: n_cal,
        conformal_alpha: config.conformal_alpha,
        conformal_hpd_threshold: f64::INFINITY,
        cal_mean_log_prob: f64::NEG_INFINITY,
        cal_energy_score: f64::INFINITY,
        ood_median_dist,
        ood_q95_threshold,
    };
    let mut artifact = PrismArtifact {
        support,
        encoder,
        members: active_members,
        weights: active_weights.clone(),
        log_weights,
        ood_bank_s,
        n_ood_bank,
        summary: PrismPortfolioSummary {
            n_total,
            n_train: n_tr,
            n_selection: n_sel,
            n_calibration: n_cal,
            d_theta,
            summary_dim: s_dim,
            active_members: active_names,
            member_weights: active_weights,
            candidate_selection_nlls,
            stacked_selection_nll,
            selection_energy_score,
            failed_candidates,
            calibration: placeholder_cal,
        },
    };

    // Calibrate strictly on untouched Calibration split.
    let cal_summary = evaluate_calibration_split(
        &artifact,
        cal_s,
        cal_th,
        n_cal,
        cal_obs,
        config.conformal_alpha,
        config.seed,
    )?;
    artifact.summary.calibration = cal_summary;
    Ok(artifact)
}

/// Run 50 monotone EM steps on held-out `[m_tot][n_sel]` log densities, pruning non-defensive
/// members below `min_weight` and enforcing `weights[prior_idx] >= defensive_floor`.
#[allow(clippy::too_many_lines)]
fn em_stack_selection(
    sel_lps: &[Vec<f64>],
    prior_idx: usize,
    defensive_floor: f64,
    min_weight: f64,
) -> (Vec<f64>, f64) {
    let m_tot = sel_lps.len();
    let n_sel = sel_lps.first().map_or(0, Vec::len);
    if m_tot == 0 || n_sel == 0 {
        return (vec![1.0; m_tot], f64::INFINITY);
    }

    let valid: Vec<bool> = sel_lps
        .iter()
        .map(|row| row.iter().all(|v| v.is_finite()))
        .collect();
    let n_valid = valid.iter().filter(|&&ok| ok).count();
    if n_valid == 0 {
        let mut w = vec![0.0; m_tot];
        w[prior_idx] = 1.0;
        return (w, f64::INFINITY);
    }

    let mut w: Vec<f64> = valid
        .iter()
        .map(|&ok| if ok { 1.0 / (n_valid as f64) } else { 0.0 })
        .collect();

    let run_em = |weights: &mut [f64], iters: usize| {
        let mut log_w = vec![f64::NEG_INFINITY; m_tot];
        let mut terms = vec![f64::NEG_INFINITY; m_tot];
        let mut w_new = vec![0.0; m_tot];
        for _ in 0..iters {
            for m in 0..m_tot {
                log_w[m] = if weights[m] > 0.0 {
                    weights[m].ln()
                } else {
                    f64::NEG_INFINITY
                };
            }
            w_new.fill(0.0);
            for i in 0..n_sel {
                for m in 0..m_tot {
                    terms[m] = if weights[m] > 0.0 {
                        log_w[m] + sel_lps[m][i]
                    } else {
                        f64::NEG_INFINITY
                    };
                }
                let lse = log_sum_exp(&terms);
                if lse.is_finite() {
                    for m in 0..m_tot {
                        if weights[m] > 0.0 {
                            w_new[m] += (terms[m] - lse).exp();
                        }
                    }
                }
            }
            let total: f64 = w_new.iter().sum();
            if total > 0.0 && total.is_finite() {
                for m in 0..m_tot {
                    weights[m] = w_new[m] / total;
                }
            }
        }
    };

    run_em(&mut w, 50);

    // Prune negligible non-defensive members below `min_weight` and polish.
    let mut pruned_any = false;
    for m in 0..m_tot {
        if m != prior_idx && w[m] > 0.0 && w[m] < min_weight {
            w[m] = 0.0;
            pruned_any = true;
        }
    }
    if pruned_any {
        let sum_kept: f64 = w.iter().sum();
        if sum_kept > 0.0 {
            for v in &mut w {
                *v /= sum_kept;
            }
            run_em(&mut w, 15);
        }
    }

    // Enforce defensive prior floor `w[prior_idx] >= defensive_floor`.
    let enforce_floor = |weights: &mut [f64]| {
        if weights[prior_idx] < defensive_floor {
            let non_prior_sum: f64 = weights
                .iter()
                .enumerate()
                .filter(|&(m, _)| m != prior_idx)
                .map(|(_, &v)| v)
                .sum();
            if non_prior_sum > 0.0 {
                let scale = (1.0 - defensive_floor) / non_prior_sum;
                for (m, v) in weights.iter_mut().enumerate() {
                    if m != prior_idx {
                        *v *= scale;
                    }
                }
                weights[prior_idx] = defensive_floor;
            } else {
                weights.fill(0.0);
                weights[prior_idx] = 1.0;
            }
        }
        let tot: f64 = weights.iter().sum();
        if tot > 0.0 {
            for v in weights.iter_mut() {
                *v /= tot;
            }
        }
    };
    enforce_floor(&mut w);

    let eval_nll = |weights: &[f64]| -> f64 {
        let inv_n = 1.0 / (n_sel as f64);
        let log_w: Vec<f64> = weights
            .iter()
            .map(|&v| if v > 0.0 { v.ln() } else { f64::NEG_INFINITY })
            .collect();
        let mut terms = vec![f64::NEG_INFINITY; m_tot];
        let mut nll = 0.0;
        for i in 0..n_sel {
            for m in 0..m_tot {
                terms[m] = if weights[m] > 0.0 {
                    log_w[m] + sel_lps[m][i]
                } else {
                    f64::NEG_INFINITY
                };
            }
            nll -= log_sum_exp(&terms) * inv_n;
        }
        nll
    };

    let mut best_nll = eval_nll(&w);
    // Compare against every single valid member (+ defensive floor) so stacking never hurts.
    for m in 0..m_tot {
        if !valid[m] {
            continue;
        }
        let mut single_w = vec![0.0; m_tot];
        single_w[m] = 1.0;
        enforce_floor(&mut single_w);
        let s_nll = eval_nll(&single_w);
        if s_nll.is_finite() && s_nll < best_nll - 1e-12 {
            best_nll = s_nll;
            w = single_w;
        }
    }

    (w, best_nll)
}

/// Refine EM log-score stacking weights `w_nll` on the untouched Selection split by minimizing
/// the exact convex quadratic mixture Energy Score
/// `ES(w) = a^T w - 0.5 * w^T D w + 1e-3 * ||w - w_nll||^2`
/// subject to `w in Delta`, `w[prior_idx] >= defensive_floor`, and `NLL(w) <= nll_opt + 0.05`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn refine_weights_energy_constrained(
    candidates: &[PrismMember],
    support: &SupportTransform,
    sel_s: &[f64],
    sel_u: &[f64],
    n_sel: usize,
    s_dim: usize,
    d_theta: usize,
    sel_lps: &[Vec<f64>],
    w_nll: &[f64],
    nll_opt: f64,
    prior_idx: usize,
    defensive_floor: f64,
    sel_obs: Option<ObsSplit<'_>>,
    seed: u64,
) -> (Vec<f64>, f64, f64) {
    const N_DRAWS_ES: usize = 32;
    const NLL_SLACK: f64 = 0.05;
    let m_tot = candidates.len();
    if m_tot <= 2 || n_sel < 16 || !nll_opt.is_finite() {
        return (w_nll.to_vec(), nll_opt, f64::INFINITY);
    }

    let eval_nll = |weights: &[f64]| -> f64 {
        let inv_n = 1.0 / (n_sel as f64);
        let log_w: Vec<f64> = weights
            .iter()
            .map(|&v| if v > 0.0 { v.ln() } else { f64::NEG_INFINITY })
            .collect();
        let mut terms = vec![f64::NEG_INFINITY; m_tot];
        let mut nll = 0.0;
        for i in 0..n_sel {
            for m in 0..m_tot {
                terms[m] = if weights[m] > 0.0 {
                    log_w[m] + sel_lps[m][i]
                } else {
                    f64::NEG_INFINITY
                };
            }
            nll -= log_sum_exp(&terms) * inv_n;
        }
        nll
    };

    // Eligible candidates: finite selection NLL within 6.0 nats of best individual member, plus prior_idx.
    let inv_sel = 1.0 / (n_sel as f64);
    let mut member_nlls = vec![f64::INFINITY; m_tot];
    let mut best_single_nll = f64::INFINITY;
    for m in 0..m_tot {
        if sel_lps[m].iter().all(|v| v.is_finite()) {
            let mnll: f64 = -sel_lps[m].iter().sum::<f64>() * inv_sel;
            member_nlls[m] = mnll;
            if m != prior_idx && mnll < best_single_nll {
                best_single_nll = mnll;
            }
        }
    }
    // Eligible candidates: strictly members that earned positive EM log-score stacking weight
    // (plus `prior_idx`), so Energy Score refinement rebalances within the log-score-validated
    // support instead of reviving mode-collapsing unimodal heads (`+6 nats` worse!) on multimodal
    // posteriors like 4-mode SLCP.
    let eligible: Vec<bool> = (0..m_tot)
        .map(|m| m == prior_idx || (member_nlls[m].is_finite() && w_nll[m] > 0.0))
        .collect();
    let n_elig_nonprior = eligible
        .iter()
        .enumerate()
        .filter(|&(m, &ok)| m != prior_idx && ok)
        .count();
    if n_elig_nonprior <= 1 {
        return (w_nll.to_vec(), nll_opt, f64::INFINITY);
    }

    let n_eval = n_sel.min(128);
    let inv_eval = 1.0 / (n_eval as f64);
    let mut a_vec = vec![0.0; m_tot];
    let mut d_mat = vec![0.0; m_tot * m_tot];
    let mut th_true = vec![0.0; d_theta];
    let mut draws = vec![vec![0.0; N_DRAWS_ES * d_theta]; m_tot];
    let mut rng = Substream::new(seed, PhaseDomain::Pilot, 0x4553_5354, 0);

    for t in 0..n_eval {
        let idx = (t * n_sel) / n_eval;
        let s_row = &sel_s[idx * s_dim..(idx + 1) * s_dim];
        let u_true = &sel_u[idx * d_theta..(idx + 1) * d_theta];
        if support.u_to_theta(u_true, &mut th_true).is_err() {
            return (w_nll.to_vec(), nll_opt, f64::INFINITY);
        }

        let obs_ref = sel_obs.map(|r| r.obs(idx));
        for m in 0..m_tot {
            if !eligible[m] {
                continue;
            }
            let cache = candidates[m].prepare_cache_obs(s_row, obs_ref);
            let m_draws = &mut draws[m];
            for r in 0..N_DRAWS_ES {
                let u_d = candidates[m].sample_u(s_row, &cache, &mut rng);
                let dst = &mut m_draws[r * d_theta..(r + 1) * d_theta];
                if support.u_to_theta(&u_d, dst).is_err() || !dst.iter().all(|v| v.is_finite()) {
                    return (w_nll.to_vec(), nll_opt, f64::INFINITY);
                }
            }
        }

        let inv_r = 1.0 / (N_DRAWS_ES as f64);
        let inv_self = 1.0 / ((N_DRAWS_ES * (N_DRAWS_ES - 1)) as f64);
        let inv_cross = 1.0 / ((N_DRAWS_ES * N_DRAWS_ES) as f64);

        for m in 0..m_tot {
            if !eligible[m] {
                continue;
            }
            let dm = &draws[m];
            let mut sum_truth = 0.0;
            for r in 0..N_DRAWS_ES {
                let xm = &dm[r * d_theta..(r + 1) * d_theta];
                let mut sq = 0.0;
                for j in 0..d_theta {
                    let diff = xm[j] - th_true[j];
                    sq += diff * diff;
                }
                sum_truth += sq.sqrt();
            }
            a_vec[m] += sum_truth * inv_r * inv_eval;

            // Unbiased U-statistic self-spread for `m == m`.
            let mut sum_self = 0.0;
            for r1 in 0..N_DRAWS_ES {
                let x1 = &dm[r1 * d_theta..(r1 + 1) * d_theta];
                for r2 in (r1 + 1)..N_DRAWS_ES {
                    let x2 = &dm[r2 * d_theta..(r2 + 1) * d_theta];
                    let mut sq = 0.0;
                    for j in 0..d_theta {
                        let diff = x1[j] - x2[j];
                        sq += diff * diff;
                    }
                    sum_self += 2.0 * sq.sqrt();
                }
            }
            d_mat[m * m_tot + m] += sum_self * inv_self * inv_eval;

            for n in (m + 1)..m_tot {
                if !eligible[n] {
                    continue;
                }
                let dn = &draws[n];
                let mut sum_cross = 0.0;
                for r1 in 0..N_DRAWS_ES {
                    let x1 = &dm[r1 * d_theta..(r1 + 1) * d_theta];
                    for r2 in 0..N_DRAWS_ES {
                        let x2 = &dn[r2 * d_theta..(r2 + 1) * d_theta];
                        let mut sq = 0.0;
                        for j in 0..d_theta {
                            let diff = x1[j] - x2[j];
                            sq += diff * diff;
                        }
                        sum_cross += sq.sqrt();
                    }
                }
                let val = sum_cross * inv_cross * inv_eval;
                d_mat[m * m_tot + n] += val;
                d_mat[n * m_tot + m] += val;
            }
        }
    }

    let eval_es = |weights: &[f64]| -> f64 {
        let mut lin = 0.0;
        let mut quad = 0.0;
        for m in 0..m_tot {
            let wm = weights[m];
            if wm == 0.0 {
                continue;
            }
            lin += wm * a_vec[m];
            for n in 0..m_tot {
                quad += wm * weights[n] * d_mat[m * m_tot + n];
            }
        }
        lin - 0.5 * quad
    };

    // Frank-Wolfe minimization of `ES(w) + 1e-3 * ||w - w_nll||^2` over `{w >= 0, sum w = 1, w[prior] >= floor}`.
    let mut w = w_nll.to_vec();
    let reg = 1e-3;
    let mut grad = vec![0.0; m_tot];
    for step in 0..80_usize {
        for m in 0..m_tot {
            if !eligible[m] {
                grad[m] = f64::INFINITY;
                continue;
            }
            let mut dw = 0.0;
            for n in 0..m_tot {
                dw += d_mat[m * m_tot + n] * w[n];
            }
            grad[m] = a_vec[m] - dw + 2.0 * reg * (w[m] - w_nll[m]);
        }
        let mut best_m = prior_idx;
        let mut best_g = f64::INFINITY;
        for m in 0..m_tot {
            if eligible[m] && grad[m] < best_g {
                best_g = grad[m];
                best_m = m;
            }
        }
        // Extreme vertex of `{w >= 0, sum w = 1, w[prior_idx] >= defensive_floor}`:
        let gamma = 2.0 / ((step + 3) as f64);
        for m in 0..m_tot {
            let v_m = if best_m == prior_idx {
                if m == prior_idx { 1.0 } else { 0.0 }
            } else if m == prior_idx {
                defensive_floor
            } else if m == best_m {
                1.0 - defensive_floor
            } else {
                0.0
            };
            w[m] += gamma * (v_m - w[m]);
        }
    }

    // Check single-member vertices too so optimization never misses a corner optimum.
    let mut best_es_cand = w;
    let mut best_obj = eval_es(&best_es_cand)
        + reg
            * best_es_cand
                .iter()
                .zip(w_nll)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>();
    for m in 0..m_tot {
        if m == prior_idx || !eligible[m] {
            continue;
        }
        let mut v = vec![0.0; m_tot];
        v[prior_idx] = defensive_floor;
        v[m] = 1.0 - defensive_floor;
        let obj = eval_es(&v)
            + reg
                * v.iter()
                    .zip(w_nll)
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum::<f64>();
        if obj < best_obj {
            best_obj = obj;
            best_es_cand = v;
        }
    }

    // Enforce NLL(w) <= nll_opt + NLL_SLACK via bisection on `(1 - alpha) * w_nll + alpha * best_es_cand`.
    let mut chosen = if eval_nll(&best_es_cand) <= nll_opt + NLL_SLACK {
        best_es_cand
    } else {
        let mut lo = 0.0_f64;
        let mut hi = 1.0_f64;
        let mut trial = vec![0.0; m_tot];
        for _ in 0..24 {
            let mid = f64::midpoint(lo, hi);
            for m in 0..m_tot {
                trial[m] = (1.0 - mid) * w_nll[m] + mid * best_es_cand[m];
            }
            if eval_nll(&trial) <= nll_opt + NLL_SLACK {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        for m in 0..m_tot {
            trial[m] = (1.0 - lo) * w_nll[m] + lo * best_es_cand[m];
        }
        trial
    };

    // Prune negligible non-prior weights `< 1e-2` and renormalize while preserving `defensive_floor`.
    for m in 0..m_tot {
        if m != prior_idx && chosen[m] < 1e-2 {
            chosen[m] = 0.0;
        }
    }
    if chosen[prior_idx] < defensive_floor {
        chosen[prior_idx] = defensive_floor;
    }
    let non_prior_sum: f64 = chosen
        .iter()
        .enumerate()
        .filter(|&(m, _)| m != prior_idx)
        .map(|(_, &v)| v)
        .sum();
    if non_prior_sum > 0.0 {
        let p_w = chosen[prior_idx].max(defensive_floor);
        let scale = (1.0 - p_w) / non_prior_sum;
        for (m, v) in chosen.iter_mut().enumerate() {
            if m != prior_idx {
                *v *= scale;
            }
        }
        chosen[prior_idx] = p_w;
    } else {
        chosen.fill(0.0);
        chosen[prior_idx] = 1.0;
    }

    let final_nll = eval_nll(&chosen);
    let final_es = eval_es(&chosen);
    if final_nll.is_finite()
        && final_nll <= nll_opt + NLL_SLACK + 1e-6
        && final_es <= eval_es(w_nll)
    {
        (chosen, final_nll, final_es)
    } else {
        (w_nll.to_vec(), nll_opt, eval_es(w_nll))
    }
}

fn build_ood_bank(tr_s: &[f64], n_tr: usize, s_dim: usize) -> (Vec<f64>, usize) {
    if n_tr <= MAX_OOD_BANK_SIZE {
        (tr_s.to_vec(), n_tr)
    } else {
        let mut bank = Vec::with_capacity(MAX_OOD_BANK_SIZE * s_dim);
        for i in 0..MAX_OOD_BANK_SIZE {
            let idx = (i * n_tr) / MAX_OOD_BANK_SIZE;
            bank.extend_from_slice(&tr_s[idx * s_dim..(idx + 1) * s_dim]);
        }
        (bank, MAX_OOD_BANK_SIZE)
    }
}

fn nearest_summary_distance(bank_s: &[f64], n_bank: usize, s_dim: usize, s_obs: &[f64]) -> f64 {
    if n_bank == 0 {
        return 0.0;
    }
    let mut best_sq = f64::INFINITY;
    for i in 0..n_bank {
        let row = &bank_s[i * s_dim..(i + 1) * s_dim];
        let mut sq = 0.0;
        for j in 0..s_dim {
            let d = s_obs[j] - row[j];
            sq += d * d;
        }
        if sq < best_sq {
            best_sq = sq;
        }
    }
    best_sq.max(0.0).sqrt()
}

fn compute_energy_score(draws: &[Vec<f64>], theta_true: &[f64]) -> f64 {
    let m = draws.len();
    if m < 2 {
        return 0.0;
    }
    let d = theta_true.len();
    let mut term1 = 0.0;
    for draw in draws {
        let mut sq = 0.0;
        for j in 0..d {
            let diff = draw[j] - theta_true[j];
            sq += diff * diff;
        }
        term1 += sq.sqrt();
    }
    term1 /= m as f64;

    let mut term2 = 0.0;
    for i in 0..m {
        for j in (i + 1)..m {
            let mut sq = 0.0;
            for c in 0..d {
                let diff = draws[i][c] - draws[j][c];
                sq += diff * diff;
            }
            term2 += sq.sqrt();
        }
    }
    // 2 * sum_{i < j} / (2 * m * (m - 1)) = sum_{i < j} / (m * (m - 1))
    term2 /= (m * (m - 1)) as f64;
    term1 - term2
}

fn estimate_frozen_ood_thresholds(
    ood_bank_s: &[f64],
    n_ood_bank: usize,
    sel_s: &[f64],
    n_sel: usize,
    s_dim: usize,
) -> (f64, f64) {
    if n_ood_bank == 0 || n_sel == 0 {
        return (0.0, f64::INFINITY);
    }
    let mut ood_dists = Vec::with_capacity(n_sel);
    for i in 0..n_sel {
        let s = &sel_s[i * s_dim..(i + 1) * s_dim];
        ood_dists.push(nearest_summary_distance(ood_bank_s, n_ood_bank, s_dim, s));
    }
    ood_dists.sort_by(f64::total_cmp);
    let ood_median_dist = ood_dists[n_sel / 2];
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let q95_idx = ((0.95 * (n_sel as f64)).floor() as usize).min(n_sel.saturating_sub(1));
    let ood_q95_threshold = ood_dists[q95_idx];
    (ood_median_dist, ood_q95_threshold)
}

fn evaluate_calibration_split(
    artifact: &PrismArtifact,
    cal_s: &[f64],
    cal_th: &[f64],
    n_cal: usize,
    cal_obs: Option<ObsSplit<'_>>,
    alpha: f64,
    seed: u64,
) -> Result<PrismCalibrationSummary, SbiError> {
    let s_dim = artifact.encoder.summary_dim();
    let d_theta = artifact.support.dim();
    let mut cal_lps = Vec::with_capacity(n_cal);
    let mut es_sum = 0.0;
    let mut rng = Substream::new(seed, PhaseDomain::Pilot, 0x5052_4341, 0);

    for i in 0..n_cal {
        let s = &cal_s[i * s_dim..(i + 1) * s_dim];
        let th = &cal_th[i * d_theta..(i + 1) * d_theta];
        let obs_ref = cal_obs.map(|r| r.obs(i));
        let cond = artifact.condition_from_summary_and_obs(s.to_vec(), obs_ref);
        let lp = cond.log_prob(th)?;
        cal_lps.push(lp);

        let (draws, _) = cond.sample(16, &mut rng)?;
        es_sum += compute_energy_score(&draws, th);
    }

    let cal = SplitConformalCalibrator::from_log_densities(&cal_lps, alpha)?;
    let cal_sum = cal.summary();

    Ok(PrismCalibrationSummary {
        n_calibration: n_cal,
        conformal_alpha: alpha,
        conformal_hpd_threshold: cal_sum.threshold,
        cal_mean_log_prob: cal_sum.proper_log_score.unwrap_or(f64::NEG_INFINITY),
        cal_energy_score: es_sum / (n_cal.max(1) as f64),
        ood_median_dist: artifact.summary.calibration.ood_median_dist,
        ood_q95_threshold: artifact.summary.calibration.ood_q95_threshold,
    })
}

impl PrismArtifact {
    /// Parameter dimension `d_theta`.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.support.dim()
    }

    /// Observation schema of this artifact.
    #[must_use]
    pub const fn schema(&self) -> &ObservationSchema {
        self.encoder.schema()
    }

    /// Support transform and whitening metadata.
    #[must_use]
    pub const fn support(&self) -> &SupportTransform {
        &self.support
    }

    /// Structure-aware observation encoder.
    #[must_use]
    pub const fn encoder(&self) -> &PrismEncoder {
        &self.encoder
    }

    /// Portfolio training, stacking, and held-out calibration summary.
    #[must_use]
    pub const fn summary(&self) -> &PrismPortfolioSummary {
        &self.summary
    }

    /// Active stacked members.
    #[must_use]
    pub fn members(&self) -> &[PrismMember] {
        &self.members
    }

    /// Convex mixture weights corresponding to [`Self::members`].
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// Log convex mixture weights corresponding to [`Self::members`].
    #[must_use]
    pub fn log_weights(&self) -> &[f64] {
        &self.log_weights
    }

    /// Verify that `members`, `weights`, and `log_weights` have matching non-empty lengths,
    /// `weights` form a valid finite simplex summing to `1.0`, and every `log_weights[i]` is
    /// consistent with `weights[i].ln()` (or `-inf` when `weights[i] == 0.0`).
    ///
    /// # Errors
    /// Returns [`SbiError::InvalidConfig`] on any inconsistency or non-simplex weight vector.
    pub fn validate_weights_consistency(&self) -> Result<(), SbiError> {
        if self.members.is_empty()
            || self.members.len() != self.weights.len()
            || self.log_weights.len() != self.weights.len()
        {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "NUMSBI_INVALID_MEMBERS: mismatched lengths members={}, weights={}, log_weights={}",
                    self.members.len(),
                    self.weights.len(),
                    self.log_weights.len()
                ),
            });
        }
        let mut w_sum = 0.0_f64;
        for (i, (&w, &lw)) in self.weights.iter().zip(self.log_weights.iter()).enumerate() {
            if !w.is_finite() || w < 0.0 {
                return Err(SbiError::InvalidConfig {
                    detail: format!("NUMSBI_NONFINITE_WEIGHT: invalid weight[{i}]={w}"),
                });
            }
            if w > 0.0 {
                let expected_lw = w.ln();
                if !lw.is_finite() || (lw - expected_lw).abs() > 1e-6 {
                    return Err(SbiError::InvalidConfig {
                        detail: format!(
                            "NUMSBI_INCONSISTENT_LOG_WEIGHT: weights[{i}]={w} (ln={expected_lw}) disagrees with log_weights[{i}]={lw}"
                        ),
                    });
                }
            } else if !(lw.is_infinite() && lw.is_sign_negative()) {
                return Err(SbiError::InvalidConfig {
                    detail: format!(
                        "NUMSBI_INCONSISTENT_LOG_WEIGHT: zero weight[{i}] must have log_weight=-inf, got {lw}"
                    ),
                });
            }
            w_sum += w;
        }
        if (w_sum - 1.0).abs() > 1e-6 {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "NUMSBI_UNNORMALIZED_SIMPLEX: weights sum to {w_sum}, expected 1.0"
                ),
            });
        }
        Ok(())
    }

    fn condition_from_summary_and_obs(
        &self,
        summary_s: Vec<f64>,
        obs: Option<ObsRef<'_>>,
    ) -> ConditionedPrism<'_> {
        let member_caches: Vec<ConditionedMemberCache> = self
            .members
            .iter()
            .map(|m| m.prepare_cache_obs(&summary_s, obs))
            .collect();
        let ood_distance = nearest_summary_distance(
            &self.ood_bank_s,
            self.n_ood_bank,
            self.encoder.summary_dim(),
            &summary_s,
        );
        let thresh = self.summary.calibration.ood_q95_threshold;
        let ood_score = if thresh.is_finite() && thresh > 1e-12 {
            ood_distance / thresh
        } else {
            1.0
        };
        let def_idx = self
            .members
            .iter()
            .position(|m| matches!(m, PrismMember::DefensivePrior { .. }));
        let (cond_weights, cond_log_weights) = if let Some(d_idx) = def_idx
            && ood_score > 1.75
        {
            let lambda_ood = 0.35 * (1.0 - (-0.45 * (ood_score - 1.75)).exp());
            let mut cw = Vec::with_capacity(self.weights.len());
            for (m, &w) in self.weights.iter().enumerate() {
                let val = (1.0 - lambda_ood) * w + if m == d_idx { lambda_ood } else { 0.0 };
                cw.push(val);
            }
            let cw_sum: f64 = cw.iter().sum();
            if cw_sum > 0.0 && cw_sum.is_finite() {
                for v in &mut cw {
                    *v /= cw_sum;
                }
            }
            let clw: Vec<f64> = cw.iter().map(|&w| w.ln()).collect();
            (cw, clw)
        } else {
            // Derive log-weights safely if an unvalidated deserialized artifact omitted or
            // corrupted `log_weights`, preventing indexing panics or unnormalized densities.
            let consistent = self.log_weights.len() == self.weights.len()
                && self
                    .weights
                    .iter()
                    .zip(self.log_weights.iter())
                    .all(|(&w, &lw)| {
                        if w > 0.0 {
                            lw.is_finite() && (lw - w.ln()).abs() <= 1e-6
                        } else {
                            lw.is_infinite() && lw.is_sign_negative()
                        }
                    });
            let clw = if consistent {
                self.log_weights.clone()
            } else {
                self.weights
                    .iter()
                    .map(|&w| if w > 0.0 { w.ln() } else { f64::NEG_INFINITY })
                    .collect()
            };
            (self.weights.clone(), clw)
        };
        ConditionedPrism {
            artifact: self,
            summary_s,
            member_caches,
            cond_weights,
            cond_log_weights,
            ood_distance,
        }
    }

    /// Condition this artifact on a single dense observation vector `y_obs`.
    ///
    /// # Errors
    /// Returns [`SbiError`] if schema is not `DenseVector` or dimension mismatches.
    pub fn condition_dense(&self, y_obs: &[f64]) -> Result<ConditionedPrism<'_>, SbiError> {
        let s = self.encoder.encode_dense(y_obs)?;
        Ok(self.condition_from_summary_and_obs(s, Some(ObsRef::Dense(y_obs))))
    }

    /// Condition this artifact on a single variable-length `ExchangeableSet`, `NestedSet`, or
    /// `Sequence1D` observation (`items.len() == n_items * elem_dim`).
    ///
    /// # Errors
    /// Returns [`SbiError`] if schema is `DenseVector`, `n_items == 0`, or dimension mismatches.
    pub fn condition_ragged(
        &self,
        items: &[f64],
        n_items: usize,
    ) -> Result<ConditionedPrism<'_>, SbiError> {
        let s = self.encoder.encode_ragged(items, n_items)?;
        Ok(self.condition_from_summary_and_obs(s, Some(ObsRef::Ragged(items, n_items))))
    }

    /// Batch-sample `n_samples_per_eval` posterior draws for each of `n_eval` dense observations
    /// `eval_y [n_eval, d_y]`. Returns `(samples [n_eval * n_samples * d_theta], log_q [n_eval * n_samples], ood_scores [n_eval])`.
    ///
    /// # Errors
    /// Returns [`SbiError`] on schema or dimension mismatch.
    pub fn sample_dense_batch(
        &self,
        eval_y: &[f64],
        n_eval: usize,
        n_samples_per_eval: usize,
        seed: u64,
    ) -> Result<BatchSampleResult, SbiError> {
        let ObservationSchema::DenseVector { dim: d_y } = *self.schema() else {
            return Err(SbiError::InvalidConfig {
                detail: "sample_dense_batch called on non-DenseVector PrismArtifact".to_owned(),
            });
        };
        if eval_y.len() != n_eval * d_y {
            return Err(SbiError::DimensionMismatch {
                expected: n_eval * d_y,
                actual: eval_y.len(),
            });
        }
        let d_th = self.dim();
        let eval_one = |e: usize| -> Result<(Vec<f64>, Vec<f64>, f64), SbiError> {
            let cond = self.condition_dense(&eval_y[e * d_y..(e + 1) * d_y])?;
            let mut rng = Substream::new(seed, PhaseDomain::Production, 0x5052_5341, e as u64);
            let (draws, lqs) = cond.sample(n_samples_per_eval, &mut rng)?;
            let mut flat = Vec::with_capacity(n_samples_per_eval * d_th);
            for draw in draws {
                flat.extend_from_slice(&draw);
            }
            Ok((flat, lqs, cond.ood_score()))
        };

        #[cfg(feature = "parallel")]
        let per_eval: Vec<(Vec<f64>, Vec<f64>, f64)> = (0..n_eval)
            .into_par_iter()
            .map(eval_one)
            .collect::<Result<Vec<_>, _>>()?;
        #[cfg(not(feature = "parallel"))]
        let per_eval: Vec<(Vec<f64>, Vec<f64>, f64)> =
            (0..n_eval).map(eval_one).collect::<Result<Vec<_>, _>>()?;

        let mut samples = Vec::with_capacity(n_eval * n_samples_per_eval * d_th);
        let mut log_q = Vec::with_capacity(n_eval * n_samples_per_eval);
        let mut ood = Vec::with_capacity(n_eval);
        for (s_e, lq_e, o_e) in per_eval {
            samples.extend_from_slice(&s_e);
            log_q.extend_from_slice(&lq_e);
            ood.push(o_e);
        }
        Ok((samples, log_q, ood))
    }

    /// Batch-sample `n_samples_per_eval` posterior draws for each of `n_eval` ragged observations
    /// packed in CSR format (`set_offsets.len() == n_eval + 1`).
    ///
    /// # Errors
    /// Returns [`SbiError`] on schema or offset mismatch.
    pub fn sample_ragged_batch(
        &self,
        items_flat: &[f64],
        set_offsets: &[usize],
        n_eval: usize,
        n_samples_per_eval: usize,
        seed: u64,
    ) -> Result<BatchSampleResult, SbiError> {
        if matches!(self.schema(), ObservationSchema::DenseVector { .. }) {
            return Err(SbiError::InvalidConfig {
                detail: "sample_ragged_batch called on DenseVector PrismArtifact".to_owned(),
            });
        }
        if set_offsets.len() != n_eval + 1 {
            return Err(SbiError::DimensionMismatch {
                expected: n_eval + 1,
                actual: set_offsets.len(),
            });
        }
        let elem_dim = self.schema().elem_dim();
        validate_csr_offsets(set_offsets, items_flat.len(), elem_dim)?;
        let d_th = self.dim();

        let eval_one = |e: usize| -> Result<(Vec<f64>, Vec<f64>, f64), SbiError> {
            let s0 = set_offsets[e];
            let s1 = set_offsets[e + 1];
            let cond = self.condition_ragged(&items_flat[s0 * elem_dim..s1 * elem_dim], s1 - s0)?;
            let mut rng = Substream::new(seed, PhaseDomain::Production, 0x5052_5342, e as u64);
            let (draws, lqs) = cond.sample(n_samples_per_eval, &mut rng)?;
            let mut flat = Vec::with_capacity(n_samples_per_eval * d_th);
            for draw in draws {
                flat.extend_from_slice(&draw);
            }
            Ok((flat, lqs, cond.ood_score()))
        };

        #[cfg(feature = "parallel")]
        let per_eval: Vec<(Vec<f64>, Vec<f64>, f64)> = (0..n_eval)
            .into_par_iter()
            .map(eval_one)
            .collect::<Result<Vec<_>, _>>()?;
        #[cfg(not(feature = "parallel"))]
        let per_eval: Vec<(Vec<f64>, Vec<f64>, f64)> =
            (0..n_eval).map(eval_one).collect::<Result<Vec<_>, _>>()?;

        let mut samples = Vec::with_capacity(n_eval * n_samples_per_eval * d_th);
        let mut log_q = Vec::with_capacity(n_eval * n_samples_per_eval);
        let mut ood = Vec::with_capacity(n_eval);
        for (s_e, lq_e, o_e) in per_eval {
            samples.extend_from_slice(&s_e);
            log_q.extend_from_slice(&lq_e);
            ood.push(o_e);
        }
        Ok((samples, log_q, ood))
    }

    /// Evaluate exact normalized `log q(theta | y)` at arbitrary caller-supplied `eval_theta`
    /// points `[n_eval, n_points_per_eval, d_theta]` for dense observations `eval_y [n_eval, d_y]`.
    ///
    /// # Errors
    /// Returns [`SbiError`] on schema or dimension mismatch.
    pub fn log_prob_dense_batch(
        &self,
        eval_y: &[f64],
        n_eval: usize,
        eval_theta: &[f64],
        n_points_per_eval: usize,
    ) -> Result<Vec<f64>, SbiError> {
        let ObservationSchema::DenseVector { dim: d_y } = *self.schema() else {
            return Err(SbiError::InvalidConfig {
                detail: "log_prob_dense_batch called on non-DenseVector PrismArtifact".to_owned(),
            });
        };
        let d_th = self.dim();
        let expected_y = n_eval
            .checked_mul(d_y)
            .ok_or_else(|| SbiError::InvalidConfig {
                detail: format!("log_prob_dense_batch size overflow: n_eval={n_eval}, d_y={d_y}"),
            })?;
        if eval_y.len() != expected_y {
            return Err(SbiError::DimensionMismatch {
                expected: expected_y,
                actual: eval_y.len(),
            });
        }
        let total_pts = n_eval
            .checked_mul(n_points_per_eval)
            .ok_or_else(|| SbiError::InvalidConfig {
                detail: format!(
                    "log_prob_dense_batch size overflow: n_eval={n_eval}, n_points_per_eval={n_points_per_eval}"
                ),
            })?;
        let expected_th = total_pts
            .checked_mul(d_th)
            .ok_or_else(|| SbiError::InvalidConfig {
                detail: format!(
                    "log_prob_dense_batch size overflow: total_pts={total_pts}, d_th={d_th}"
                ),
            })?;
        if eval_theta.len() != expected_th {
            return Err(SbiError::DimensionMismatch {
                expected: expected_th,
                actual: eval_theta.len(),
            });
        }

        let eval_one = |e: usize| -> Result<Vec<f64>, SbiError> {
            let cond = self.condition_dense(&eval_y[e * d_y..(e + 1) * d_y])?;
            let base = e * n_points_per_eval * d_th;
            cond.log_prob_batch(
                &eval_theta[base..base + n_points_per_eval * d_th],
                n_points_per_eval,
            )
        };

        #[cfg(feature = "parallel")]
        let rows: Vec<Vec<f64>> = (0..n_eval)
            .into_par_iter()
            .map(eval_one)
            .collect::<Result<Vec<_>, _>>()?;
        #[cfg(not(feature = "parallel"))]
        let rows: Vec<Vec<f64>> = (0..n_eval).map(eval_one).collect::<Result<Vec<_>, _>>()?;

        let mut log_q = Vec::with_capacity(n_eval * n_points_per_eval);
        for row in rows {
            log_q.extend_from_slice(&row);
        }
        Ok(log_q)
    }

    /// Evaluate exact normalized `log q(theta | y)` at arbitrary `eval_theta`
    /// `[n_eval, n_points_per_eval, d_theta]` for ragged CSR observations.
    ///
    /// # Errors
    /// Returns [`SbiError`] on schema or offset mismatch.
    pub fn log_prob_ragged_batch(
        &self,
        items_flat: &[f64],
        set_offsets: &[usize],
        n_eval: usize,
        eval_theta: &[f64],
        n_points_per_eval: usize,
    ) -> Result<Vec<f64>, SbiError> {
        if matches!(self.schema(), ObservationSchema::DenseVector { .. }) {
            return Err(SbiError::InvalidConfig {
                detail: "log_prob_ragged_batch called on DenseVector PrismArtifact".to_owned(),
            });
        }
        let expected_offsets = n_eval
            .checked_add(1)
            .ok_or_else(|| SbiError::InvalidConfig {
                detail: format!("log_prob_ragged_batch size overflow: n_eval={n_eval}"),
            })?;
        if set_offsets.len() != expected_offsets {
            return Err(SbiError::DimensionMismatch {
                expected: expected_offsets,
                actual: set_offsets.len(),
            });
        }
        let elem_dim = self.schema().elem_dim();
        validate_csr_offsets(set_offsets, items_flat.len(), elem_dim)?;
        let d_th = self.dim();
        let total_pts = n_eval
            .checked_mul(n_points_per_eval)
            .ok_or_else(|| SbiError::InvalidConfig {
                detail: format!(
                    "log_prob_ragged_batch size overflow: n_eval={n_eval}, n_points_per_eval={n_points_per_eval}"
                ),
            })?;
        let expected_th = total_pts
            .checked_mul(d_th)
            .ok_or_else(|| SbiError::InvalidConfig {
                detail: format!(
                    "log_prob_ragged_batch size overflow: total_pts={total_pts}, d_th={d_th}"
                ),
            })?;
        if eval_theta.len() != expected_th {
            return Err(SbiError::DimensionMismatch {
                expected: expected_th,
                actual: eval_theta.len(),
            });
        }

        let eval_one = |e: usize| -> Result<Vec<f64>, SbiError> {
            let s0 = set_offsets[e];
            let s1 = set_offsets[e + 1];
            let cond = self.condition_ragged(&items_flat[s0 * elem_dim..s1 * elem_dim], s1 - s0)?;
            let base = e * n_points_per_eval * d_th;
            cond.log_prob_batch(
                &eval_theta[base..base + n_points_per_eval * d_th],
                n_points_per_eval,
            )
        };

        #[cfg(feature = "parallel")]
        let rows: Vec<Vec<f64>> = (0..n_eval)
            .into_par_iter()
            .map(eval_one)
            .collect::<Result<Vec<_>, _>>()?;
        #[cfg(not(feature = "parallel"))]
        let rows: Vec<Vec<f64>> = (0..n_eval).map(eval_one).collect::<Result<Vec<_>, _>>()?;

        let mut log_q = Vec::with_capacity(n_eval * n_points_per_eval);
        for row in rows {
            log_q.extend_from_slice(&row);
        }
        Ok(log_q)
    }
}

impl ConditionedPrism<'_> {
    /// Encoded standardized summary vector `s(y_obs)`.
    #[must_use]
    pub fn summary_vector(&self) -> &[f64] {
        &self.summary_s
    }

    /// Raw Euclidean nearest-neighbor distance from `s(y_obs)` to the training summary bank.
    #[must_use]
    pub const fn ood_distance(&self) -> f64 {
        self.ood_distance
    }

    /// Normalized OOD score `ood_distance / ood_q95_threshold` (`> 1.0` flags potential OOD).
    #[must_use]
    pub fn ood_score(&self) -> f64 {
        let thresh = self.artifact.summary.calibration.ood_q95_threshold;
        if thresh.is_finite() && thresh > 1e-12 {
            self.ood_distance / thresh
        } else {
            self.ood_distance
        }
    }

    /// Whether `y_obs` exceeds the calibration 95th-percentile nearest-neighbor OOD threshold.
    #[must_use]
    pub fn is_ood(&self) -> bool {
        self.ood_distance > self.artifact.summary.calibration.ood_q95_threshold
    }

    /// Check whether `theta` falls inside the finite-sample split-conformal HPD credible region
    /// (`-log q(theta | y_obs) <= conformal_hpd_threshold`).
    ///
    /// # Errors
    /// Propagates dimension mismatch errors from [`Self::log_prob`].
    pub fn in_conformal_hpd_set(&self, theta: &[f64]) -> Result<bool, SbiError> {
        let lp = self.log_prob(theta)?;
        Ok(-lp <= self.artifact.summary.calibration.conformal_hpd_threshold)
    }

    /// Evaluate exact normalized `log q_u(u | y_obs)` under the stacked portfolio in `u`-space.
    #[must_use]
    pub fn log_prob_u(&self, u: &[f64]) -> f64 {
        let mut terms = Vec::with_capacity(self.artifact.members.len());
        for (m, member) in self.artifact.members.iter().enumerate() {
            let lp_m = member.log_prob_u(u, &self.summary_s, &self.member_caches[m]);
            terms.push(self.cond_log_weights[m] + lp_m);
        }
        log_sum_exp(&terms)
    }

    /// Evaluate exact normalized `log q_u(u_i | y_obs)` for `n` points `us: [n, d]` in a single
    /// batched pass across all stacked portfolio members.
    #[must_use]
    pub fn log_prob_u_batch(&self, us: &[f64], n: usize) -> Vec<f64> {
        if n == 0 {
            return Vec::new();
        }
        let d = self.artifact.dim();
        let n_m = self.artifact.members.len();
        let mut member_lps = vec![vec![0.0; n]; n_m];
        for (m, member) in self.artifact.members.iter().enumerate() {
            member.log_prob_u_batch(
                us,
                d,
                n,
                &self.summary_s,
                &self.member_caches[m],
                &mut member_lps[m],
            );
        }
        let mut out = Vec::with_capacity(n);
        let mut terms = vec![0.0; n_m];
        for i in 0..n {
            for m in 0..n_m {
                terms[m] = self.cond_log_weights[m] + member_lps[m][i];
            }
            out.push(log_sum_exp(&terms));
        }
        out
    }

    /// Evaluate exact normalized `log q_theta(theta_i | y_obs)` for `n` points `thetas: [n, d]`.
    ///
    /// # Errors
    /// Returns [`SbiError::DimensionMismatch`] if `thetas.len() != n * dim`.
    pub fn log_prob_batch(&self, thetas: &[f64], n: usize) -> Result<Vec<f64>, SbiError> {
        let d = self.artifact.dim();
        let expected = n.checked_mul(d).ok_or_else(|| SbiError::InvalidConfig {
            detail: format!("log_prob_batch size overflow: n={n}, dim={d}"),
        })?;
        if thetas.len() != expected {
            return Err(SbiError::DimensionMismatch {
                expected,
                actual: thetas.len(),
            });
        }
        if n == 0 {
            return Ok(Vec::new());
        }
        let mut in_indices = Vec::with_capacity(n);
        let mut us = Vec::with_capacity(n * d);
        let mut log_jacs = Vec::with_capacity(n);
        let mut u_tmp = vec![0.0; d];
        for i in 0..n {
            let th = &thetas[i * d..(i + 1) * d];
            if self.artifact.support.is_in_strict_support(th) {
                let (lj, saturated) = self.artifact.support.theta_to_u_checked(th, &mut u_tmp)?;
                if !saturated && lj.is_finite() {
                    in_indices.push(i);
                    us.extend_from_slice(&u_tmp);
                    log_jacs.push(lj);
                }
            }
        }
        let mut out = vec![f64::NEG_INFINITY; n];
        if !in_indices.is_empty() {
            let lp_us = self.log_prob_u_batch(&us, in_indices.len());
            for ((idx, lp_u), lj) in in_indices.into_iter().zip(lp_us).zip(log_jacs) {
                out[idx] = lp_u + lj;
            }
        }
        Ok(out)
    }

    /// Evaluate exact normalized `log q_theta(theta | y_obs)` in original constrained `theta`-space.
    ///
    /// Returns `f64::NEG_INFINITY` for points outside strict parameter support or points that
    /// saturate the support chart's floating-point boundary transform.
    ///
    /// # Errors
    /// Returns [`SbiError::DimensionMismatch`] if `theta.len() != dim`.
    pub fn log_prob(&self, theta: &[f64]) -> Result<f64, SbiError> {
        let d = self.artifact.dim();
        if theta.len() != d {
            return Err(SbiError::DimensionMismatch {
                expected: d,
                actual: theta.len(),
            });
        }
        if !self.artifact.support.is_in_strict_support(theta) {
            return Ok(f64::NEG_INFINITY);
        }
        let mut u = vec![0.0; d];
        let (log_jac, saturated) = self.artifact.support.theta_to_u_checked(theta, &mut u)?;
        if saturated || !log_jac.is_finite() {
            return Ok(f64::NEG_INFINITY);
        }
        Ok(self.log_prob_u(&u) + log_jac)
    }

    /// Draw `n_samples` exact independent posterior samples `theta_m ~ q_theta(. | y_obs)`
    /// together with their exact normalized full-portfolio `log q_theta(theta_m | y_obs)`.
    ///
    /// All draws are guaranteed to lie strictly inside the configured parameter supports.
    ///
    /// # Errors
    /// Propagates transform errors if any non-finite value is produced.
    #[allow(clippy::too_many_lines)]
    pub fn sample(
        &self,
        n_samples: usize,
        rng: &mut Substream,
    ) -> Result<(Vec<Vec<f64>>, Vec<f64>), SbiError> {
        let d = self.artifact.dim();
        if n_samples == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let n_m = self.artifact.members.len();
        let mut us = vec![0.0; n_samples * d];

        // Collect latent draws in exact sequential RNG order, then batch-invert RQS members.
        let mut haar_indices: Vec<Vec<usize>> = vec![Vec::new(); n_m];
        let mut haar_zs: Vec<Vec<f64>> = vec![Vec::new(); n_m];
        let mut maf_indices: Vec<Vec<usize>> = vec![Vec::new(); n_m];
        let mut maf_zs: Vec<Vec<f64>> = vec![Vec::new(); n_m];
        let mut jds_indices: Vec<Vec<usize>> = vec![Vec::new(); n_m];
        let mut jds_zs: Vec<Vec<f64>> = vec![Vec::new(); n_m];
        let mut jdn_indices: Vec<Vec<usize>> = vec![Vec::new(); n_m];
        let mut jdn_zs: Vec<Vec<f64>> = vec![Vec::new(); n_m];
        let mut cm_indices: Vec<Vec<usize>> = vec![Vec::new(); n_m];
        let mut cm_ks: Vec<Vec<usize>> = vec![Vec::new(); n_m];
        let mut cm_zs: Vec<Vec<f64>> = vec![Vec::new(); n_m];

        let mut z_tmp = vec![0.0; d];
        for i in 0..n_samples {
            let m = sample_categorical(&self.cond_weights, rng);
            match &self.artifact.members[m] {
                PrismMember::HaarRqs(f) => {
                    f.sample_base_z(rng, &mut z_tmp);
                    haar_indices[m].push(i);
                    haar_zs[m].extend_from_slice(&z_tmp);
                }
                PrismMember::MafRqs(f) => {
                    let base_raw = match &self.member_caches[m] {
                        ConditionedMemberCache::MafBaseRaw(r) => r.as_deref(),
                        _ => None,
                    };
                    f.sample_base_z_with_raw(base_raw, rng, &mut z_tmp);
                    maf_indices[m].push(i);
                    maf_zs[m].extend_from_slice(&z_tmp);
                }
                PrismMember::JointSetMafRqs(j) => {
                    let base_raw = match &self.member_caches[m] {
                        ConditionedMemberCache::JointSummary { base_raw, .. } => {
                            base_raw.as_deref()
                        }
                        _ => None,
                    };
                    j.sample_base_z_with_raw(base_raw, rng, &mut z_tmp);
                    jds_indices[m].push(i);
                    jds_zs[m].extend_from_slice(&z_tmp);
                }
                PrismMember::JointDenseMafRqs(j) => {
                    let base_raw = match &self.member_caches[m] {
                        ConditionedMemberCache::JointSummary { base_raw, .. } => {
                            base_raw.as_deref()
                        }
                        _ => None,
                    };
                    j.sample_base_z_with_raw(base_raw, rng, &mut z_tmp);
                    jdn_indices[m].push(i);
                    jdn_zs[m].extend_from_slice(&z_tmp);
                }
                PrismMember::ChartMixtureRqs(cm) => {
                    let raw = match &self.member_caches[m] {
                        ConditionedMemberCache::CmChartRaw(r) => r.as_slice(),
                        _ => &[],
                    };
                    if raw.is_empty() {
                        let u = cm.sample_u(&self.summary_s, rng);
                        us[i * d..(i + 1) * d].copy_from_slice(&u);
                    } else {
                        let (probs, k_n) = cm.chart_probs_from_raw(raw);
                        let k = sample_categorical(&probs[..k_n], rng);
                        for zi in &mut z_tmp {
                            *zi = rng.normal_f64();
                        }
                        cm_indices[m].push(i);
                        cm_ks[m].push(k);
                        cm_zs[m].extend_from_slice(&z_tmp);
                    }
                }
                member => {
                    let u = member.sample_u(&self.summary_s, &self.member_caches[m], rng);
                    us[i * d..(i + 1) * d].copy_from_slice(&u);
                }
            }
        }

        for m in 0..n_m {
            if !haar_indices[m].is_empty()
                && let PrismMember::HaarRqs(f) = &self.artifact.members[m]
            {
                let count = haar_indices[m].len();
                let mut u_batch = vec![0.0; count * d];
                f.sample_u_batch_from_z(&haar_zs[m], &self.summary_s, count, &mut u_batch);
                for (pos, &i) in haar_indices[m].iter().enumerate() {
                    us[i * d..(i + 1) * d].copy_from_slice(&u_batch[pos * d..(pos + 1) * d]);
                }
            }
            if !maf_indices[m].is_empty()
                && let PrismMember::MafRqs(f) = &self.artifact.members[m]
            {
                let count = maf_indices[m].len();
                let mut u_batch = vec![0.0; count * d];
                f.sample_u_batch_from_z(&maf_zs[m], &self.summary_s, count, &mut u_batch);
                for (pos, &i) in maf_indices[m].iter().enumerate() {
                    us[i * d..(i + 1) * d].copy_from_slice(&u_batch[pos * d..(pos + 1) * d]);
                }
            }
            if !jds_indices[m].is_empty()
                && let (
                    PrismMember::JointSetMafRqs(j),
                    ConditionedMemberCache::JointSummary { summary: js, .. },
                ) = (&self.artifact.members[m], &self.member_caches[m])
            {
                let count = jds_indices[m].len();
                let mut u_batch = vec![0.0; count * d];
                j.sample_u_batch_from_joint(&jds_zs[m], js, count, &mut u_batch);
                for (pos, &i) in jds_indices[m].iter().enumerate() {
                    us[i * d..(i + 1) * d].copy_from_slice(&u_batch[pos * d..(pos + 1) * d]);
                }
            }
            if !jdn_indices[m].is_empty()
                && let (
                    PrismMember::JointDenseMafRqs(j),
                    ConditionedMemberCache::JointSummary { summary: js, .. },
                ) = (&self.artifact.members[m], &self.member_caches[m])
            {
                let count = jdn_indices[m].len();
                let mut u_batch = vec![0.0; count * d];
                j.sample_u_batch_from_joint(&jdn_zs[m], js, count, &mut u_batch);
                for (pos, &i) in jdn_indices[m].iter().enumerate() {
                    us[i * d..(i + 1) * d].copy_from_slice(&u_batch[pos * d..(pos + 1) * d]);
                }
            }
            if !cm_indices[m].is_empty()
                && let (PrismMember::ChartMixtureRqs(cm), ConditionedMemberCache::CmChartRaw(raw)) =
                    (&self.artifact.members[m], &self.member_caches[m])
            {
                let count = cm_indices[m].len();
                let mut u_batch = vec![0.0; count * d];
                cm.sample_u_batch_from_kz(&cm_ks[m], &cm_zs[m], &self.summary_s, raw, &mut u_batch);
                for (pos, &i) in cm_indices[m].iter().enumerate() {
                    us[i * d..(i + 1) * d].copy_from_slice(&u_batch[pos * d..(pos + 1) * d]);
                }
            }
        }

        let max_sat_retries: usize = 64;
        let mut draws = Vec::with_capacity(n_samples);
        let mut accepted_us = Vec::with_capacity(n_samples * d);
        let mut lj_backs = Vec::with_capacity(n_samples);
        let mut u_roundtrip = vec![0.0; d];
        for i in 0..n_samples {
            let mut u_cur = us[i * d..(i + 1) * d].to_vec();
            let mut theta = vec![0.0; d];
            let mut accepted = None;
            for attempt in 0..=max_sat_retries {
                if attempt > 0 {
                    let m = sample_categorical(&self.cond_weights, rng);
                    u_cur = self.artifact.members[m].sample_u(
                        &self.summary_s,
                        &self.member_caches[m],
                        rng,
                    );
                }
                let (log_det_dtheta_du, sat_fwd) = self
                    .artifact
                    .support
                    .u_to_theta_checked(&u_cur, &mut theta)?;
                if !sat_fwd
                    && log_det_dtheta_du.is_finite()
                    && self.artifact.support.is_in_strict_support(&theta)
                {
                    let (lj_back, sat_back) = self
                        .artifact
                        .support
                        .theta_to_u_checked(&theta, &mut u_roundtrip)?;
                    if !sat_back && lj_back.is_finite() {
                        accepted = Some((theta.clone(), u_roundtrip.clone(), lj_back));
                        break;
                    }
                }
            }
            let (th_ok, u_rt_ok, lj_ok) = accepted.ok_or_else(|| SbiError::NumericalFailure {
                detail: format!(
                    "posterior draw {i} saturated parameter support boundary after {max_sat_retries} retries"
                ),
            })?;
            draws.push(th_ok);
            accepted_us.extend_from_slice(&u_rt_ok);
            lj_backs.push(lj_ok);
        }

        let lp_us = self.log_prob_u_batch(&accepted_us, n_samples);
        let mut log_qs = Vec::with_capacity(n_samples);
        for i in 0..n_samples {
            let lq = lp_us[i] + lj_backs[i];
            if !lq.is_finite() {
                return Err(SbiError::NumericalFailure {
                    detail: format!("non-finite posterior log_prob ({lq}) for sampled draw {i}"),
                });
            }
            log_qs.push(lq);
        }
        Ok((draws, log_qs))
    }

    /// Zero-retrain prior shift via importance reweighting (`log p_new(theta) - log p_train(theta)`),
    /// HZ-PSIS tail diagnostics (`numenomics_diag::psis::compute_hz_psis`), and deterministic
    /// systematic resampling.
    ///
    /// # Errors
    /// Returns [`SbiError`] if `n_candidates == 0`, `n_out == 0`, or no candidate receives finite
    /// importance weight under the new prior.
    pub fn sample_with_prior_shift<FTrain, FNew>(
        &self,
        n_candidates: usize,
        n_out: usize,
        train_prior_log_prob: FTrain,
        new_prior_log_prob: FNew,
        rng: &mut Substream,
    ) -> Result<PriorShiftDraws, SbiError>
    where
        FTrain: Fn(&[f64]) -> f64,
        FNew: Fn(&[f64]) -> f64,
    {
        if n_candidates < 2 || n_out == 0 {
            return Err(SbiError::InvalidConfig {
                detail: "sample_with_prior_shift requires n_candidates >= 2 and n_out >= 1"
                    .to_owned(),
            });
        }
        let (candidates, _) = self.sample(n_candidates, rng)?;
        let mut log_ratios = Vec::with_capacity(n_candidates);
        let mut max_lr = f64::NEG_INFINITY;

        for (idx, th) in candidates.iter().enumerate() {
            let lp_new = new_prior_log_prob(th);
            let lp_tr = train_prior_log_prob(th);
            // Any non-finite `lp_tr` (including `-inf`, even when `lp_new == -inf`) yields an
            // undefined importance ratio `p_new / p_train` and must fail closed.
            if !lp_tr.is_finite()
                || lp_new.is_nan()
                || (lp_new.is_infinite() && lp_new.is_sign_positive())
            {
                return Err(SbiError::NumericalFailure {
                    detail: format!(
                        "invalid prior log density at candidate {idx}: lp_new={lp_new}, lp_train={lp_tr}"
                    ),
                });
            }
            let lr = if lp_new.is_finite() {
                lp_new - lp_tr
            } else {
                f64::NEG_INFINITY
            };
            if lr > max_lr {
                max_lr = lr;
            }
            log_ratios.push(lr);
        }
        if !max_lr.is_finite() {
            return Err(SbiError::NumericalFailure {
                detail: "zero finite importance weights under new prior".to_owned(),
            });
        }

        let mut flat_candidates = Vec::with_capacity(n_candidates * self.artifact.dim());
        for th in &candidates {
            flat_candidates.extend_from_slice(th);
        }
        prior_shift_resample_from_log_ratios(
            &flat_candidates,
            &log_ratios,
            n_candidates,
            self.artifact.dim(),
            n_out,
            rng,
        )
    }
}

/// Zero-retrain HZ-PSIS prior-shift importance resampling from pre-drawn candidate samples
/// `candidates [n_candidates, d_theta]` and precomputed log importance ratios
/// `log_ratios[i] = log p_new(theta_i) - log p_train(theta_i)`.
///
/// # Errors
/// Returns [`SbiError`] on invalid dimensions or if all importance weights are non-finite.
pub fn prior_shift_resample_from_log_ratios(
    candidates: &[f64],
    log_ratios: &[f64],
    n_candidates: usize,
    d_theta: usize,
    n_out: usize,
    rng: &mut Substream,
) -> Result<PriorShiftDraws, SbiError> {
    if n_candidates < 2 || d_theta == 0 || n_out == 0 {
        return Err(SbiError::InvalidConfig {
            detail: "prior_shift_resample_from_log_ratios requires n_candidates >= 2, d_theta >= 1, n_out >= 1".to_owned(),
        });
    }
    let expected = n_candidates
        .checked_mul(d_theta)
        .ok_or_else(|| SbiError::InvalidConfig {
            detail: "n_candidates * d_theta overflow".to_owned(),
        })?;
    if candidates.len() != expected {
        return Err(SbiError::DimensionMismatch {
            expected,
            actual: candidates.len(),
        });
    }
    if log_ratios.len() != n_candidates {
        return Err(SbiError::DimensionMismatch {
            expected: n_candidates,
            actual: log_ratios.len(),
        });
    }
    let mut clean_lr = Vec::with_capacity(n_candidates);
    for (idx, &v) in log_ratios.iter().enumerate() {
        if v.is_nan() || (v.is_infinite() && v.is_sign_positive()) {
            return Err(SbiError::NumericalFailure {
                detail: format!(
                    "invalid log importance ratio {v} at candidate {idx} (expected finite or -inf)"
                ),
            });
        }
        clean_lr.push(v);
    }
    if !clean_lr.iter().any(|v| v.is_finite()) {
        return Err(SbiError::NumericalFailure {
            detail: "zero finite importance weights under new prior".to_owned(),
        });
    }

    let psis = compute_hz_psis(&clean_lr, TiedWeightsPolicy::Undefined);
    let use_log_w: &[f64] = if psis.smoothed_log_weights.len() == n_candidates
        && psis.smoothed_log_weights.iter().any(|v| v.is_finite())
    {
        &psis.smoothed_log_weights
    } else {
        &clean_lr
    };

    let lse = log_sum_exp(use_log_w);
    let mut norm_w = Vec::with_capacity(n_candidates);
    let mut sum_w2 = 0.0;
    for &lw in use_log_w {
        let w = if lw.is_finite() {
            (lw - lse).exp()
        } else {
            0.0
        };
        sum_w2 += w * w;
        norm_w.push(w);
    }
    let ess = if sum_w2 > 0.0 { 1.0 / sum_w2 } else { 0.0 };

    // Deterministic systematic resampling.
    let mut draws = Vec::with_capacity(n_out);
    let u0 = rng.uniform_f64() / (n_out as f64);
    let step = 1.0 / (n_out as f64);
    let mut cdf = norm_w[0];
    let mut idx = 0_usize;
    for j in 0..n_out {
        let target = u0 + (j as f64) * step;
        while target > cdf && idx + 1 < n_candidates {
            idx += 1;
            cdf += norm_w[idx];
        }
        draws.push(candidates[idx * d_theta..(idx + 1) * d_theta].to_vec());
    }

    Ok(PriorShiftDraws {
        draws,
        candidate_log_ratios: clean_lr,
        ess,
        psis_k_hat: psis.k_hat,
    })
}

// ============================================================================
// ExternalProposalAdapter Integration (Seamless DefensiveSbiProposal / TCE Bridge)
// ============================================================================

impl ExternalProposalAdapter for PrismArtifact {
    fn dim(&self) -> usize {
        self.support.dim()
    }

    fn scope(&self) -> ProposalScope {
        ProposalScope::Global
    }

    fn sample(
        &self,
        n: usize,
        context: ProposalContext<'_>,
        rng: &mut Substream,
    ) -> Result<Vec<Vec<f64>>, SbiError> {
        let cond = match *self.schema() {
            ObservationSchema::DenseVector { .. } => self.condition_dense(context.data)?,
            ObservationSchema::ExchangeableSet { item_dim }
            | ObservationSchema::NestedSet { item_dim }
            | ObservationSchema::Sequence1D { channels: item_dim } => {
                if !context.data.len().is_multiple_of(item_dim) || context.data.is_empty() {
                    return Err(SbiError::DimensionMismatch {
                        expected: item_dim,
                        actual: context.data.len(),
                    });
                }
                self.condition_ragged(context.data, context.data.len() / item_dim)?
            }
        };
        let (draws, _) = cond.sample(n, rng)?;
        Ok(draws)
    }

    fn log_prob(&self, theta: &[f64], context: ProposalContext<'_>) -> Option<f64> {
        let cond = match *self.schema() {
            ObservationSchema::DenseVector { .. } => self.condition_dense(context.data).ok()?,
            ObservationSchema::ExchangeableSet { item_dim }
            | ObservationSchema::NestedSet { item_dim }
            | ObservationSchema::Sequence1D { channels: item_dim } => {
                if !context.data.len().is_multiple_of(item_dim) || context.data.is_empty() {
                    return None;
                }
                self.condition_ragged(context.data, context.data.len() / item_dim)
                    .ok()?
            }
        };
        cond.log_prob(theta).ok()
    }

    fn trained_prior_log_prob(&self, _theta: &[f64]) -> Option<f64> {
        None
    }
}

impl ExternalProposalAdapter for ConditionedPrism<'_> {
    fn dim(&self) -> usize {
        self.artifact.dim()
    }

    fn scope(&self) -> ProposalScope {
        ProposalScope::Global
    }

    fn sample(
        &self,
        n: usize,
        _context: ProposalContext<'_>,
        rng: &mut Substream,
    ) -> Result<Vec<Vec<f64>>, SbiError> {
        let (draws, _) = ConditionedPrism::sample(self, n, rng)?;
        Ok(draws)
    }

    fn log_prob(&self, theta: &[f64], _context: ProposalContext<'_>) -> Option<f64> {
        ConditionedPrism::log_prob(self, theta).ok()
    }

    fn trained_prior_log_prob(&self, _theta: &[f64]) -> Option<f64> {
        None
    }
}

#[cfg(test)]
mod discrete_interaction_tests {
    use numenomics_core::rng::{PhaseDomain, Substream};

    use super::*;

    fn fit_baseline_only_dense(
        train_y: &[f64],
        n_total: usize,
        d_y: usize,
        train_theta: &[f64],
        d_theta: usize,
        config: &PrismConfig,
    ) -> PrismArtifact {
        let (tr_idx, sel_idx, cal_idx) =
            build_three_way_split(n_total, config.seed).expect("split");
        let n_tr = tr_idx.len();
        let n_sel = sel_idx.len();
        let n_cal = cal_idx.len();

        let tr_th = gather_rows(train_theta, d_theta, &tr_idx);
        let sel_th = gather_rows(train_theta, d_theta, &sel_idx);
        let cal_th = gather_rows(train_theta, d_theta, &cal_idx);

        let support = SupportTransform::fit(vec![ParamSupport::Unbounded; d_theta], &tr_th, n_tr)
            .expect("support");
        let (tr_u, _) = transform_rows_to_u(&support, &tr_th, n_tr).expect("tr_u");
        let (sel_u, sel_log_jac) = transform_rows_to_u(&support, &sel_th, n_sel).expect("sel_u");
        let tr_y = gather_rows(train_y, d_y, &tr_idx);
        let (encoder, tr_s) =
            PrismEncoder::fit_dense_with_train_summaries(&tr_y, n_tr, d_y, &tr_u, d_theta)
                .expect("base enc");
        let sel_s = encode_dense_indexed(&encoder, train_y, d_y, &sel_idx).expect("sel_s");
        let cal_s = encode_dense_indexed(&encoder, train_y, d_y, &cal_idx).expect("cal_s");
        let cand = fit_portfolio_candidate(
            &support,
            &encoder,
            &tr_s,
            &tr_u,
            n_tr,
            &sel_s,
            &sel_u,
            &sel_log_jac,
            n_sel,
            None,
            config,
        )
        .expect("base cand");
        finalize_portfolio_artifact(
            support, encoder, &tr_s, n_tr, &sel_s, n_sel, &cal_s, &cal_th, n_cal, n_total, None,
            cand, config,
        )
        .expect("base art")
    }

    fn eval_held_out(
        art: &PrismArtifact,
        test_y: &[f64],
        test_th: &[f64],
        n_test: usize,
        d_y: usize,
        d_theta: usize,
        seed: u64,
    ) -> (f64, f64, f64) {
        let mut lp_sum = 0.0;
        let mut es_sum = 0.0;
        let mut cov_hits = 0_usize;
        let mut rng = Substream::new(seed, PhaseDomain::Production, 90, 0);
        for i in 0..n_test {
            let cond = art
                .condition_dense(&test_y[i * d_y..(i + 1) * d_y])
                .expect("cond");
            let th = &test_th[i * d_theta..(i + 1) * d_theta];
            lp_sum += cond.log_prob(th).expect("lp");
            let (draws, _) = cond.sample(16, &mut rng).expect("sample");
            es_sum += compute_energy_score(&draws, th);
            if cond.in_conformal_hpd_set(th).expect("hpd") {
                cov_hits += 1;
            }
        }
        let n_f = n_test as f64;
        (lp_sum / n_f, es_sum / n_f, (cov_hits as f64) / n_f)
    }

    #[test]
    fn discrete_interaction_gating_leaves_calibration_split_strictly_untouched() {
        let n_total = 256;
        let d_y = 24;
        let seed = 7401_u64;
        let mut rng = Substream::new(seed, PhaseDomain::Pilot, 75, 0);
        let mut ys = Vec::with_capacity(n_total * d_y);
        let mut ths = Vec::with_capacity(n_total);
        for _ in 0..n_total {
            let b0: f64 = if rng.uniform_f64() < 0.5 { 1.0 } else { 0.0 };
            let b1: f64 = if rng.uniform_f64() < 0.5 { 1.0 } else { 0.0 };
            ys.push(b0);
            ys.push(b1);
            for _ in 2..d_y {
                ys.push(if rng.uniform_f64() < 0.5 { 1.0 } else { 0.0 });
            }
            let lbl = if (b0 - b1).abs() < 0.5 { 1.0 } else { -1.0 };
            ths.push(lbl + 0.4 * rng.normal_f64());
        }

        let (_, _, cal_idx) = build_three_way_split(n_total, seed).expect("split");
        let mut ys_perturbed = ys.clone();
        let mut ths_perturbed = ths.clone();
        for &c in &cal_idx {
            // Flip bits and perturb theta ONLY on the 10% calibration split.
            ys_perturbed[c * d_y] = 1.0 - ys_perturbed[c * d_y];
            ths_perturbed[c] = -ths_perturbed[c] + 3.0;
        }

        let cfg = PrismConfig {
            max_epochs: Some(12),
            hidden_dim: Some(16),
            batch_size: 32,
            mdn_components: 2,
            flow_blocks: 2,
            cm_charts: 2,
            cm_residual_blocks: 1,
            seed,
            ..PrismConfig::default()
        };
        let art_a = Prism::fit_dense(&ys, n_total, d_y, &ths, 1, None, &cfg).expect("art_a");
        let art_b = Prism::fit_dense(&ys_perturbed, n_total, d_y, &ths_perturbed, 1, None, &cfg)
            .expect("art_b");

        // Interaction candidate must have been chosen on both.
        assert!(art_a.encoder().dense_explicit_pairs().contains(&(0, 1)));
        // Encoder, stacked members, stacking weights, selection NLL, and frozen OOD threshold
        // must be bit-identical despite perturbing the entire calibration split!
        assert_eq!(art_a.encoder(), art_b.encoder());
        assert_eq!(art_a.members(), art_b.members());
        assert_eq!(art_a.weights(), art_b.weights());
        assert_eq!(
            art_a.summary().stacked_selection_nll.to_bits(),
            art_b.summary().stacked_selection_nll.to_bits()
        );
        assert_eq!(
            art_a.summary().calibration.ood_q95_threshold.to_bits(),
            art_b.summary().calibration.ood_q95_threshold.to_bits()
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn paired_baseline_vs_gated_interaction_parity_glm_and_noise_benchmarks() {
        let cfg = PrismConfig {
            max_epochs: Some(18),
            hidden_dim: Some(24),
            batch_size: 32,
            mdn_components: 3,
            flow_blocks: 2,
            cm_charts: 2,
            cm_residual_blocks: 1,
            seed: 7501,
            ..PrismConfig::default()
        };
        let n_total = 320;
        let n_test = 128;
        let sigma = 0.45;

        // 1. 17-bit and 24-bit parity (balanced 4-block and i.i.d.) vs untouched baseline.
        for d_y in [17_usize, 24] {
            for balanced in [true, false] {
                let mut rng = Substream::new(
                    7510 + (d_y as u64) * 10 + u64::from(balanced),
                    PhaseDomain::Pilot,
                    76,
                    0,
                );
                let mut tr_y = Vec::with_capacity(n_total * d_y);
                let mut tr_th = Vec::with_capacity(n_total);
                if balanced {
                    let combos = [(0.0_f64, 0.0_f64), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)];
                    for _ in 0..(n_total / 4) {
                        let nuisance: Vec<f64> = (2..d_y)
                            .map(|_| if rng.uniform_f64() < 0.5 { 1.0 } else { 0.0 })
                            .collect();
                        for &(b0, b1) in &combos {
                            tr_y.push(b0);
                            tr_y.push(b1);
                            tr_y.extend_from_slice(&nuisance);
                            let lbl = if (b0 - b1).abs() < 0.5 { 1.0 } else { -1.0 };
                            tr_th.push(lbl + sigma * rng.normal_f64());
                        }
                    }
                } else {
                    for _ in 0..n_total {
                        let b0: f64 = if rng.uniform_f64() < 0.5 { 1.0 } else { 0.0 };
                        let b1: f64 = if rng.uniform_f64() < 0.5 { 1.0 } else { 0.0 };
                        tr_y.push(b0);
                        tr_y.push(b1);
                        for _ in 2..d_y {
                            tr_y.push(if rng.uniform_f64() < 0.5 { 1.0 } else { 0.0 });
                        }
                        let lbl = if (b0 - b1).abs() < 0.5 { 1.0 } else { -1.0 };
                        tr_th.push(lbl + sigma * rng.normal_f64());
                    }
                }
                let mut te_y = Vec::with_capacity(n_test * d_y);
                let mut te_th = Vec::with_capacity(n_test);
                for _ in 0..n_test {
                    let b0: f64 = if rng.uniform_f64() < 0.5 { 1.0 } else { 0.0 };
                    let b1: f64 = if rng.uniform_f64() < 0.5 { 1.0 } else { 0.0 };
                    te_y.push(b0);
                    te_y.push(b1);
                    for _ in 2..d_y {
                        te_y.push(if rng.uniform_f64() < 0.5 { 1.0 } else { 0.0 });
                    }
                    let lbl = if (b0 - b1).abs() < 0.5 { 1.0 } else { -1.0 };
                    te_th.push(lbl + sigma * rng.normal_f64());
                }

                let base = fit_baseline_only_dense(&tr_y, n_total, d_y, &tr_th, 1, &cfg);
                let gated = Prism::fit_dense(&tr_y, n_total, d_y, &tr_th, 1, None, &cfg)
                    .expect("gated parity");
                let (b_lp, b_es, _b_cov) = eval_held_out(&base, &te_y, &te_th, n_test, d_y, 1, 801);
                let (g_lp, g_es, g_cov) = eval_held_out(&gated, &te_y, &te_th, n_test, d_y, 1, 801);
                assert!(
                    g_lp > b_lp + 0.35,
                    "parity d_y={d_y} balanced={balanced}: gated lp ({g_lp:.4}) must beat base ({b_lp:.4}) by >0.35 nats"
                );
                assert!(
                    g_es < b_es - 0.15,
                    "parity d_y={d_y} balanced={balanced}: gated es ({g_es:.4}) must beat base ({b_es:.4})"
                );
                assert!(
                    g_cov >= 0.75,
                    "parity d_y={d_y} balanced={balanced}: gated conformal coverage too low ({g_cov:.3})"
                );
            }
        }

        // 2. bernoulli_glm_raw (d_y=100, d_theta=10): bit-exact zero regression vs baseline.
        {
            let d_y = 100;
            let d_th = 10;
            let n_glm = 320;
            let mut rng = Substream::new(7590, PhaseDomain::Pilot, 77, 0);
            let mut design = vec![0.0; d_y * d_th];
            for v in &mut design {
                *v = 0.45 * rng.normal_f64();
            }
            let sample_glm = |n: usize, r: &mut Substream| -> (Vec<f64>, Vec<f64>) {
                let mut ys = Vec::with_capacity(n * d_y);
                let mut ths = Vec::with_capacity(n * d_th);
                for _ in 0..n {
                    let mut th = [0.0; 10];
                    for v in &mut th {
                        *v = r.normal_f64();
                    }
                    ths.extend_from_slice(&th);
                    for j in 0..d_y {
                        let mut eta = 0.0;
                        for k in 0..d_th {
                            eta += design[j * d_th + k] * th[k];
                        }
                        let p = 1.0 / (1.0 + (-eta).exp());
                        ys.push(if r.uniform_f64() < p { 1.0 } else { 0.0 });
                    }
                }
                (ys, ths)
            };
            let (tr_y, tr_th) = sample_glm(n_glm, &mut rng);
            let (te_y, te_th) = sample_glm(n_test, &mut rng);
            let base = fit_baseline_only_dense(&tr_y, n_glm, d_y, &tr_th, d_th, &cfg);
            let gated = Prism::fit_dense(&tr_y, n_glm, d_y, &tr_th, d_th, None, &cfg)
                .expect("gated glm100");
            let (b_lp, b_es, b_cov) = eval_held_out(&base, &te_y, &te_th, n_test, d_y, d_th, 802);
            let (g_lp, g_es, g_cov) = eval_held_out(&gated, &te_y, &te_th, n_test, d_y, d_th, 802);
            assert_eq!(
                gated, base,
                "bernoulli_glm_raw must have bit-exact zero regression"
            );
            assert_eq!(g_lp.to_bits(), b_lp.to_bits());
            assert_eq!(g_es.to_bits(), b_es.to_bits());
            assert_eq!(g_cov.to_bits(), b_cov.to_bits());
        }

        // 3. Noise-only discrete control (d_y=24): bit-exact zero regression vs baseline.
        {
            let d_y = 24;
            let mut rng = Substream::new(7599, PhaseDomain::Pilot, 78, 0);
            let mut tr_y = Vec::with_capacity(n_total * d_y);
            let mut tr_th = Vec::with_capacity(n_total);
            for _ in 0..n_total {
                tr_th.push(rng.normal_f64());
                for _ in 0..d_y {
                    tr_y.push(if rng.uniform_f64() < 0.5 { 1.0 } else { 0.0 });
                }
            }
            let mut te_y = Vec::with_capacity(n_test * d_y);
            let mut te_th = Vec::with_capacity(n_test);
            for _ in 0..n_test {
                te_th.push(rng.normal_f64());
                for _ in 0..d_y {
                    te_y.push(if rng.uniform_f64() < 0.5 { 1.0 } else { 0.0 });
                }
            }
            let base = fit_baseline_only_dense(&tr_y, n_total, d_y, &tr_th, 1, &cfg);
            let gated = Prism::fit_dense(&tr_y, n_total, d_y, &tr_th, 1, None, &cfg)
                .expect("gated noise24");
            let (b_lp, b_es, b_cov) = eval_held_out(&base, &te_y, &te_th, n_test, d_y, 1, 803);
            let (g_lp, g_es, g_cov) = eval_held_out(&gated, &te_y, &te_th, n_test, d_y, 1, 803);
            assert_eq!(
                gated, base,
                "noise-only discrete control must not flip baseline"
            );
            assert_eq!(g_lp.to_bits(), b_lp.to_bits());
            assert_eq!(g_es.to_bits(), b_es.to_bits());
            assert_eq!(g_cov.to_bits(), b_cov.to_bits());
        }
    }
}

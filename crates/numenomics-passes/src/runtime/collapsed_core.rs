//! Strictly general structural detection of Pass-4 1D collapsed-core posteriors
//! (and 2D posteriors with a 1D Gaussian-conjugate global location `mu` leaving a 1D
//! non-Gaussian scale core `tau > 0`).
//!
//! Zero model-name or dimension-count heuristics: extraction inspects only the surviving
//! Pass 4 sufficient statistics, surviving scalar bijectors, and surviving scalar prior
//! factors of a [`ReducedPosterior`].

use super::ReducedPosterior;
use super::bijectors::VarBijector;
use super::priors::{PriorKind, ScalarParamRef};
use crate::plan::CoordinateSpace;
use numenomics_model::DistFamily;

/// Structurally extracted Gaussian prior on a conjugate scalar global location `mu`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pass4CollapsedMu {
    /// Unconstrained coordinate index of `mu` in `ReducedPosterior`'s layout.
    pub u_idx: usize,
    /// Constant prior mean `m_0`.
    pub mean: f64,
    /// Constant strictly positive prior standard deviation `s_mu > 0`.
    pub sd: f64,
}

/// Supported positive 1D scale prior families on `tau > 0`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Pass4ScalePrior1D {
    /// `tau ~ half_cauchy(scale)`.
    HalfCauchy {
        /// Positive scale `s > 0`.
        scale: f64,
    },
    /// `tau ~ half_normal(scale)`.
    HalfNormal {
        /// Positive scale `s > 0`.
        scale: f64,
    },
    /// `tau ~ half_student_t(df, scale)` with `df >= 1.0`.
    HalfStudentT {
        /// Degrees of freedom `nu >= 1.0`.
        df: f64,
        /// Positive scale `s > 0`.
        scale: f64,
    },
    /// `tau ~ exponential(rate)`.
    Exponential {
        /// Positive rate `lambda > 0`.
        rate: f64,
    },
}

/// Non-empty group sufficient statistics extracted from a Pass 4 eliminated `BlockSuffStats`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pass4CollapsedGroup {
    /// Weighted observation mean `y_bar_g`.
    pub y_bar: f64,
    /// Total observation precision `W_g = sum s_i^-2 > 0`.
    pub obs_weight: f64,
    /// Number of observations `n_g >= 1` in this group.
    pub count: usize,
    /// Within-group weighted scatter `S_g >= 0`.
    pub scatter: f64,
    /// Sum of log observation scales `D_g = sum ln s_i`.
    pub log_scale_sum: f64,
    /// Exact single-observation scale `sigma_g` when `count == 1 && scatter == 0.0`.
    pub exact_single_sigma: Option<f64>,
}

/// Structurally extracted 1D collapsed-core hierarchical normal specification.
///
/// Represents either:
/// - a 2D reduced posterior `(mu, log_tau)` where `mu` is a 1D Gaussian-conjugate global
///   location analytically marginalized into the 1D `log_tau` / `u = atan(tau / s)` core, or
/// - a 1D reduced posterior `(log_tau,)` with known constant `fixed_mu`.
#[derive(Debug, Clone, PartialEq)]
pub struct Pass4CollapsedCore1D {
    /// Total reduced unconstrained dimension (`1` or `2`).
    pub reduced_dim: usize,
    /// Unconstrained coordinate index of `log_tau` (`q[tau_u_idx] = ln(tau)`).
    pub tau_u_idx: usize,
    /// Optional conjugate Gaussian global location `mu` (`Some` in 2D, `None` in 1D).
    pub mu: Option<Pass4CollapsedMu>,
    /// Fixed location `m_0` (equals `mu.mean` when `mu` is `Some`, or the shared constant
    /// prior mean when `mu` is `None`).
    pub fixed_mu: f64,
    /// Positive scale prior on `tau > 0`.
    pub tau_prior: Pass4ScalePrior1D,
    /// Non-empty group sufficient statistics aggregated across all eliminated Pass 4 blocks.
    pub groups: Vec<Pass4CollapsedGroup>,
}

impl ReducedPosterior {
    /// Structurally detects whether Pass 4 collapsed this posterior to a certified 1D
    /// hierarchical normal scale core (either directly 1D in `tau > 0`, or 2D `(mu, tau)`
    /// with a 1D Gaussian-conjugate global location `mu`).
    ///
    /// Strictly structural: inspects only Pass 4 eliminated `BlockSuffStats`, surviving
    /// scalar bijectors, and surviving scalar constant-hyperparameter priors. Returns `None`
    /// whenever Pass 4 did not fire (e.g. `BlackBox` / `O0`), any improper/unmodeled factor
    /// survives, or hyperparameters are non-constant/invalid.
    #[must_use]
    #[allow(clippy::float_cmp, clippy::cast_precision_loss, clippy::too_many_lines)]
    pub fn extract_collapsed_core_1d(&self) -> Option<Pass4CollapsedCore1D> {
        // Require Pass 4 optimization in unconstrained coordinates with specialized fast path.
        if self.plan.optimize < 4
            || self.plan.coordinates != CoordinateSpace::Unconstrained
            || self.compiled_general.is_some()
        {
            return None;
        }
        // Require at least one eliminated 1D normal block and zero unaccounted surviving blocks.
        if self.blocks.is_empty()
            || !self.iid_normal_obs.is_empty()
            || !self.hmm_blocks.is_empty()
            || !self.mv_blocks.is_empty()
            || !self.nc_mv_blocks.is_empty()
            || !self.dense_gp_blocks.is_empty()
            || !self.nc_blocks.is_empty()
            || !self.nc_obs.is_empty()
        {
            return None;
        }

        // Every surviving state variable must be a scalar (1D constrained, 1D unconstrained).
        if self.storage.is_empty() || self.storage.len() > 2 {
            return None;
        }
        if self.storage.iter().any(|st| st.c_len != 1 || st.u_len != 1) {
            return None;
        }

        // Classify surviving scalar variables strictly by their Pass 6 support bijectors:
        // - exactly one strictly positive variable `tau` (`LowerExp(0.0)`), and
        // - optionally one unconstrained real variable `mu` (`Identity`).
        let mut tau_slot: Option<(usize, usize)> = None;
        let mut mu_slot: Option<(usize, usize)> = None;
        for st in &self.storage {
            match st.bijector {
                VarBijector::LowerExp(0.0) => {
                    if tau_slot.is_some() {
                        return None;
                    }
                    tau_slot = Some((st.c_offset, st.u_offset));
                }
                VarBijector::Identity => {
                    if mu_slot.is_some() {
                        return None;
                    }
                    mu_slot = Some((st.c_offset, st.u_offset));
                }
                _ => return None,
            }
        }
        let (tau_c, tau_u) = tau_slot?;

        // Require exact 1-to-1 proper prior coverage of surviving state variables
        // (automatically rejects improper `flat()` priors or extra/duplicate prior factors).
        if self.priors.len() != self.storage.len() {
            return None;
        }

        let mut mu_prior_spec: Option<Pass4CollapsedMu> = None;
        let mut tau_prior_spec: Option<Pass4ScalePrior1D> = None;

        for pf in &self.priors {
            if pf.c_len != 1 {
                return None;
            }
            let PriorKind::Elementwise(args) = &pf.kind else {
                return None;
            };
            if pf.c_offset == tau_c {
                if tau_prior_spec.is_some() {
                    return None;
                }
                let parsed = match (pf.family, args.as_slice()) {
                    (DistFamily::HalfCauchy, [ScalarParamRef::Const(scale)])
                        if scale.is_finite() && *scale > 0.0 =>
                    {
                        Pass4ScalePrior1D::HalfCauchy { scale: *scale }
                    }
                    (DistFamily::HalfNormal, [ScalarParamRef::Const(scale)])
                        if scale.is_finite() && *scale > 0.0 =>
                    {
                        Pass4ScalePrior1D::HalfNormal { scale: *scale }
                    }
                    (
                        DistFamily::HalfStudentT,
                        [ScalarParamRef::Const(df), ScalarParamRef::Const(scale)],
                    ) if df.is_finite() && *df >= 1.0 && scale.is_finite() && *scale > 0.0 => {
                        Pass4ScalePrior1D::HalfStudentT {
                            df: *df,
                            scale: *scale,
                        }
                    }
                    (DistFamily::Exponential, [ScalarParamRef::Const(rate)])
                        if rate.is_finite() && *rate > 0.0 =>
                    {
                        Pass4ScalePrior1D::Exponential { rate: *rate }
                    }
                    _ => return None,
                };
                tau_prior_spec = Some(parsed);
            } else if let Some((mu_c, mu_u)) = mu_slot
                && pf.c_offset == mu_c
            {
                if mu_prior_spec.is_some() {
                    return None;
                }
                match (pf.family, args.as_slice()) {
                    (
                        DistFamily::Normal,
                        [ScalarParamRef::Const(mean), ScalarParamRef::Const(sd)],
                    ) if mean.is_finite() && sd.is_finite() && *sd > 0.0 => {
                        mu_prior_spec = Some(Pass4CollapsedMu {
                            u_idx: mu_u,
                            mean: *mean,
                            sd: *sd,
                        });
                    }
                    _ => return None,
                }
            } else {
                return None;
            }
        }

        let tau_prior = tau_prior_spec?;
        if mu_slot.is_some() != mu_prior_spec.is_some() {
            return None;
        }

        // Verify every eliminated Pass 4 block connects to `tau_c` (prior_sd), known constant
        // `obs_sd`, and either `mu_c` (in 2D) or a shared constant `fixed_mu` (in 1D).
        let mut fixed_mu_opt: Option<f64> = mu_prior_spec.map(|m| m.mean);
        let mut groups = Vec::new();
        for blk in &self.blocks {
            if !matches!(blk.prior_sd, ScalarParamRef::StateIdx(idx) if idx == tau_c) {
                return None;
            }
            let ScalarParamRef::Const(sigma_const) = blk.obs_sd else {
                return None;
            };
            if !sigma_const.is_finite() || sigma_const <= 0.0 {
                return None;
            }
            match (mu_slot, blk.prior_mean) {
                (Some((mu_c, _)), ScalarParamRef::StateIdx(idx)) if idx == mu_c => {}
                (None, ScalarParamRef::Const(m0)) if m0.is_finite() => match fixed_mu_opt {
                    None => fixed_mu_opt = Some(m0),
                    Some(prev) if prev == m0 => {}
                    Some(_) => return None,
                },
                _ => return None,
            }

            let inv_sig2 = 1.0 / (sigma_const * sigma_const);
            let ln_sig = sigma_const.ln();
            for g in &blk.groups {
                if g.count() == 0 {
                    continue;
                }
                let obs_weight = g.weight() * inv_sig2;
                let scatter = g.scatter() * inv_sig2;
                let log_scale_sum = g.log_scale() + (g.count() as f64) * ln_sig;
                let exact_single_sigma = g.exact_single_sd().map(|s| s * sigma_const);
                if !obs_weight.is_finite()
                    || obs_weight <= 0.0
                    || !scatter.is_finite()
                    || scatter < 0.0
                    || !log_scale_sum.is_finite()
                {
                    return None;
                }
                groups.push(Pass4CollapsedGroup {
                    y_bar: g.y_bar(),
                    obs_weight,
                    count: g.count(),
                    scatter,
                    log_scale_sum,
                    exact_single_sigma,
                });
            }
        }

        if groups.is_empty() {
            return None;
        }
        let fixed_mu = fixed_mu_opt?;

        Some(Pass4CollapsedCore1D {
            reduced_dim: self.layout.total_dim,
            tau_u_idx: tau_u,
            mu: mu_prior_spec,
            fixed_mu,
            tau_prior,
            groups,
        })
    }
}

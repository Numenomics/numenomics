//! Exact parameter support bijections and train-split Cholesky whitening (`ParamSupport`,
//! `SupportTransform`).
//!
//! Maps constrained parameter vectors `theta in Theta` bijectively to unconstrained,
//! zero-mean, unit-covariance coordinates `u in R^d` with exact overflow-safe $C^2$
//! log-Jacobians so every density head in Prism produces 100% in-support draws and
//! exact normalized densities `log q_theta(theta | y)`.

#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::needless_range_loop,
    clippy::cast_precision_loss
)]

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::factor::{
    LltRegularization, cholesky_in_place, cholesky_in_place_scratch,
};
use faer::{Mat, Par, Spec};
use numenomics_core::special::{sigmoid, softplus};
use serde::{Deserialize, Serialize};

use crate::SbiError;

/// Maximum magnitude for inverse logit `w` on `Bounded` supports to avoid float saturation.
const BOUNDED_W_CLAMP: f64 = 36.0;
/// Maximum magnitude for exponential exponent `w` on half-bounded supports to keep `exp(w)` finite
/// (just below IEEE-754 `f64::MAX.ln() ≈ 709.78`).
const HALF_BOUNDED_W_CLAMP: f64 = 700.0;

/// Per-coordinate support constraint for a parameter dimension.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum ParamSupport {
    /// Unconstrained real line `(-inf, +inf)`.
    Unbounded,
    /// Open/closed bounded interval `(lo, hi)` with `lo < hi`.
    Bounded {
        /// Strict lower bound.
        lo: f64,
        /// Strict upper bound (`> lo`).
        hi: f64,
    },
    /// Half-bounded interval `(lo, +inf)`.
    LowerBounded {
        /// Lower bound.
        lo: f64,
    },
    /// Half-bounded interval `(-inf, hi)`.
    UpperBounded {
        /// Upper bound.
        hi: f64,
    },
}

impl ParamSupport {
    /// Validate that bounds are finite and properly ordered.
    ///
    /// # Errors
    /// Returns [`SbiError::InvalidConfig`] if any bound is non-finite or `lo >= hi`.
    pub fn validate(&self) -> Result<(), SbiError> {
        match *self {
            Self::Unbounded => Ok(()),
            Self::Bounded { lo, hi } => {
                if !lo.is_finite() || !hi.is_finite() || lo >= hi {
                    return Err(SbiError::InvalidConfig {
                        detail: format!(
                            "Bounded support requires finite lo < hi, got [{lo}, {hi}]"
                        ),
                    });
                }
                Ok(())
            }
            Self::LowerBounded { lo } => {
                if !lo.is_finite() {
                    return Err(SbiError::InvalidConfig {
                        detail: format!("LowerBounded support requires finite lo, got {lo}"),
                    });
                }
                Ok(())
            }
            Self::UpperBounded { hi } => {
                if !hi.is_finite() {
                    return Err(SbiError::InvalidConfig {
                        detail: format!("UpperBounded support requires finite hi, got {hi}"),
                    });
                }
                Ok(())
            }
        }
    }

    /// Check whether `x` lies strictly inside the continuous density support.
    #[must_use]
    pub fn contains_strict(&self, x: f64) -> bool {
        if !x.is_finite() {
            return false;
        }
        match *self {
            Self::Unbounded => true,
            Self::Bounded { lo, hi } => x > lo && x < hi,
            Self::LowerBounded { lo } => x > lo,
            Self::UpperBounded { hi } => x < hi,
        }
    }

    /// Check whether `x` lies inside the closed support `[lo, hi]` (used for training data checks).
    #[must_use]
    pub fn contains_closed(&self, x: f64) -> bool {
        if !x.is_finite() {
            return false;
        }
        match *self {
            Self::Unbounded => true,
            Self::Bounded { lo, hi } => x >= lo && x <= hi,
            Self::LowerBounded { lo } => x >= lo,
            Self::UpperBounded { hi } => x <= hi,
        }
    }

    /// Forward unconstrained-to-constrained scalar bijection `w -> (theta, log |dtheta / dw|)`.
    #[inline]
    #[must_use]
    pub fn w_to_theta(&self, w: f64) -> (f64, f64) {
        let (theta, ld, _) = self.w_to_theta_checked(w);
        (theta, ld)
    }

    /// Forward unconstrained-to-constrained scalar bijection returning
    /// `(theta, log |dtheta / dw|, saturated_or_endpoint_rounded)`.
    ///
    /// Flags `saturated_or_endpoint_rounded = true` whenever `w` is non-finite, hits/exceeds the
    /// overflow clamp (`BOUNDED_W_CLAMP` / `HALF_BOUNDED_W_CLAMP`), or IEEE-754 rounding collapses
    /// `theta` onto a boundary (`lo` / `hi`), matching `SbiDiffRef.checkSbiScoringContract_rejects_saturation`.
    #[inline]
    #[must_use]
    pub fn w_to_theta_checked(&self, w: f64) -> (f64, f64, bool) {
        match *self {
            Self::Unbounded => (w, 0.0, !w.is_finite()),
            Self::Bounded { lo, hi } => {
                let span = hi - lo;
                let s = sigmoid(w);
                let theta = lo + span * s;
                let log_det = span.ln() - softplus(-w) - softplus(w);
                let sat = !w.is_finite()
                    || w.abs() >= BOUNDED_W_CLAMP
                    || !theta.is_finite()
                    || theta <= lo
                    || theta >= hi;
                (theta, log_det, sat)
            }
            Self::LowerBounded { lo } => {
                let wc = w.clamp(-HALF_BOUNDED_W_CLAMP, HALF_BOUNDED_W_CLAMP);
                let theta = lo + wc.exp();
                let sat = !w.is_finite()
                    || w.abs() >= HALF_BOUNDED_W_CLAMP
                    || !theta.is_finite()
                    || theta <= lo;
                (theta, wc, sat)
            }
            Self::UpperBounded { hi } => {
                let wc = w.clamp(-HALF_BOUNDED_W_CLAMP, HALF_BOUNDED_W_CLAMP);
                let theta = hi - (-wc).exp();
                let sat = !w.is_finite()
                    || w.abs() >= HALF_BOUNDED_W_CLAMP
                    || !theta.is_finite()
                    || theta >= hi;
                (theta, -wc, sat)
            }
        }
    }

    /// Inverse constrained-to-unconstrained scalar bijection `theta -> (w, log |dw / dtheta|)`.
    ///
    /// Exact interior distances are preserved down to the overflow clamps (`BOUNDED_W_CLAMP` /
    /// `HALF_BOUNDED_W_CLAMP`); only actual boundary or out-of-support inputs saturate to the
    /// clamp endpoints so boundary training data never produces `NaN`.
    #[inline]
    #[must_use]
    pub fn theta_to_w(&self, theta: f64) -> (f64, f64) {
        let (w, ld, _) = self.theta_to_w_checked(theta);
        (w, ld)
    }

    /// Inverse constrained-to-unconstrained scalar bijection returning
    /// `(w, log |dw / dtheta|, saturated_or_endpoint_rounded)`.
    #[inline]
    #[must_use]
    pub fn theta_to_w_checked(&self, theta: f64) -> (f64, f64, bool) {
        match *self {
            Self::Unbounded => (theta, 0.0, !theta.is_finite()),
            Self::Bounded { lo, hi } => {
                let span = hi - lo;
                let d_lo = theta - lo;
                let d_hi = hi - theta;
                let (w, sat) = if !theta.is_finite() || d_lo <= 0.0 {
                    (-BOUNDED_W_CLAMP, true)
                } else if d_hi <= 0.0 {
                    (BOUNDED_W_CLAMP, true)
                } else {
                    let raw = (d_lo / d_hi).ln();
                    let clamped = raw.clamp(-BOUNDED_W_CLAMP, BOUNDED_W_CLAMP);
                    (clamped, !raw.is_finite() || raw.abs() >= BOUNDED_W_CLAMP)
                };
                let log_det_dtheta_dw = span.ln() - softplus(-w) - softplus(w);
                (w, -log_det_dtheta_dw, sat)
            }
            Self::LowerBounded { lo } => {
                let dx = theta - lo;
                let (w, sat) = if theta.is_finite() && dx > 0.0 {
                    let raw = dx.ln();
                    let clamped = raw.clamp(-HALF_BOUNDED_W_CLAMP, HALF_BOUNDED_W_CLAMP);
                    (
                        clamped,
                        !raw.is_finite() || raw.abs() >= HALF_BOUNDED_W_CLAMP,
                    )
                } else {
                    (-HALF_BOUNDED_W_CLAMP, true)
                };
                (w, -w, sat)
            }
            Self::UpperBounded { hi } => {
                let dx = hi - theta;
                let (w, sat) = if theta.is_finite() && dx > 0.0 {
                    let raw = -dx.ln();
                    let clamped = raw.clamp(-HALF_BOUNDED_W_CLAMP, HALF_BOUNDED_W_CLAMP);
                    (
                        clamped,
                        !raw.is_finite() || raw.abs() >= HALF_BOUNDED_W_CLAMP,
                    )
                } else {
                    (HALF_BOUNDED_W_CLAMP, true)
                };
                (w, w, sat)
            }
        }
    }
}

/// Exact bijective support transform + train-split shrinkage Cholesky whitening:
///
/// `theta <-> w` (coordinate-wise exact $C^2$ support bijections)
/// `w = mu_w + L_w * u`, `u = L_w^{-1} (w - mu_w)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SupportTransform {
    supports: Vec<ParamSupport>,
    mu_w: Vec<f64>,
    /// Row-major lower-triangular Cholesky factor `L_w` (`[d, d]`) with strictly positive diagonal.
    chol_l: Vec<f64>,
    /// Cached `sum_j ln(L_w[j, j]) = log |det L_w|`.
    log_det_l: f64,
}

impl SupportTransform {
    /// Fit a [`SupportTransform`] strictly on training `theta` rows (`[n_train, d_theta]`).
    ///
    /// Applies shrinkage covariance estimation
    /// `Sigma_w = (1 - gamma) * Cov(w) + gamma * diag(Var(w)) + 1e-8 * I`
    /// with `gamma = (d + 2) / (n_train + d + 2)` and lower-triangular Cholesky factorization
    /// (falling back to diagonal standard deviations if Cholesky fails).
    ///
    /// # Errors
    /// Returns [`SbiError`] on invalid supports, dimension mismatch, insufficient rows, or
    /// non-finite values.
    #[allow(clippy::too_many_lines)]
    pub fn fit(
        supports: Vec<ParamSupport>,
        train_theta: &[f64],
        n_train: usize,
    ) -> Result<Self, SbiError> {
        let d = supports.len();
        if d == 0 {
            return Err(SbiError::InvalidConfig {
                detail: "SupportTransform requires d_theta >= 1".to_owned(),
            });
        }
        if n_train < 2 {
            return Err(SbiError::InsufficientData {
                detail: format!("SupportTransform requires n_train >= 2, got {n_train}"),
            });
        }
        let expected_len = n_train
            .checked_mul(d)
            .ok_or_else(|| SbiError::InvalidConfig {
                detail: "n_train * d_theta overflow".to_owned(),
            })?;
        if train_theta.len() != expected_len {
            return Err(SbiError::DimensionMismatch {
                expected: expected_len,
                actual: train_theta.len(),
            });
        }
        for s in &supports {
            s.validate()?;
        }

        // Map training thetas to unconstrained w-space.
        let mut ws = vec![0.0; n_train * d];
        let mut mu_w = vec![0.0; d];
        for i in 0..n_train {
            let row = &train_theta[i * d..(i + 1) * d];
            let w_row = &mut ws[i * d..(i + 1) * d];
            for j in 0..d {
                let x = row[j];
                if !x.is_finite() {
                    return Err(SbiError::NumericalFailure {
                        detail: format!("non-finite training theta at row {i}, col {j}"),
                    });
                }
                let (wj, _) = supports[j].theta_to_w(x);
                w_row[j] = wj;
                mu_w[j] += wj;
            }
        }
        let inv_n = 1.0 / (n_train as f64);
        for m in &mut mu_w {
            *m *= inv_n;
        }

        // Compute empirical covariance of w.
        let mut cov = vec![0.0; d * d];
        let denom = ((n_train - 1).max(1)) as f64;
        for i in 0..n_train {
            let w_row = &ws[i * d..(i + 1) * d];
            for a in 0..d {
                let da = w_row[a] - mu_w[a];
                for b in 0..=a {
                    let db = w_row[b] - mu_w[b];
                    cov[a * d + b] += da * db;
                }
            }
        }
        for a in 0..d {
            for b in 0..=a {
                let v = cov[a * d + b] / denom;
                cov[a * d + b] = v;
                cov[b * d + a] = v;
            }
        }

        // Shrinkage covariance: (1 - gamma) * S + gamma * diag(S) + 1e-8 * I.
        let gamma = ((d + 2) as f64) / ((n_train + d + 2) as f64);
        let mut sigma_mat = Mat::<f64>::zeros(d, d);
        for a in 0..d {
            for b in 0..d {
                let v = if a == b {
                    cov[a * d + a].max(0.0) + 1e-8
                } else {
                    (1.0 - gamma) * cov[a * d + b]
                };
                sigma_mat[(a, b)] = v;
            }
        }

        let mut chol_l = vec![0.0; d * d];
        let mut log_det_l = 0.0;
        let mut chol_mem = MemBuffer::new(cholesky_in_place_scratch::<f64>(
            d,
            Par::Seq,
            Spec::default(),
        ));
        let chol_ok = if cholesky_in_place(
            sigma_mat.as_mut(),
            LltRegularization::default(),
            Par::Seq,
            MemStack::new(&mut chol_mem),
            Spec::default(),
        )
        .is_ok()
        {
            let l_ref = sigma_mat.as_ref();
            let mut valid = true;
            for i in 0..d {
                let diag = l_ref[(i, i)];
                if !diag.is_finite() || diag <= 1e-12 {
                    valid = false;
                    break;
                }
                log_det_l += diag.ln();
                for j in 0..=i {
                    let val = l_ref[(i, j)];
                    if !val.is_finite() {
                        valid = false;
                        break;
                    }
                    chol_l[i * d + j] = val;
                }
                if !valid {
                    break;
                }
            }
            valid
        } else {
            false
        };

        if !chol_ok {
            chol_l.fill(0.0);
            log_det_l = 0.0;
            for j in 0..d {
                let sd = (cov[j * d + j].max(0.0) + 1e-8).sqrt();
                chol_l[j * d + j] = sd;
                log_det_l += sd.ln();
            }
        }

        Ok(Self {
            supports,
            mu_w,
            chol_l,
            log_det_l,
        })
    }

    /// Parameter dimension `d`.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.supports.len()
    }

    /// Coordinate-wise support constraints.
    #[must_use]
    pub fn supports(&self) -> &[ParamSupport] {
        &self.supports
    }

    /// Mean in unconstrained `w`-space.
    #[must_use]
    pub fn mu_w(&self) -> &[f64] {
        &self.mu_w
    }

    /// Cached `log |det L_w|`.
    #[must_use]
    pub const fn log_det_l(&self) -> f64 {
        self.log_det_l
    }

    /// Check whether `theta` lies strictly inside the density support (returns `false` on
    /// dimension mismatch, non-finite values, or outside-bound coordinates).
    #[must_use]
    pub fn is_in_strict_support(&self, theta: &[f64]) -> bool {
        if theta.len() != self.supports.len() {
            return false;
        }
        self.supports
            .iter()
            .zip(theta.iter())
            .all(|(s, &x)| s.contains_strict(x))
    }

    /// Check whether `theta` lies inside the closed support `[lo, hi]`.
    #[must_use]
    pub fn is_in_closed_support(&self, theta: &[f64]) -> bool {
        if theta.len() != self.supports.len() {
            return false;
        }
        self.supports
            .iter()
            .zip(theta.iter())
            .all(|(s, &x)| s.contains_closed(x))
    }

    /// Transform constrained `theta` into whitened unconstrained `u = L_w^{-1} (w - mu_w)`.
    ///
    /// Returns exact `log |det du/dtheta| = -log |det dtheta/dw| - log |det L_w|`.
    ///
    /// # Errors
    /// Returns [`SbiError::DimensionMismatch`] if slice lengths do not match `self.dim()`,
    /// or [`SbiError::NumericalFailure`] if `theta` contains non-finite values.
    pub fn theta_to_u(&self, theta: &[f64], u_out: &mut [f64]) -> Result<f64, SbiError> {
        self.theta_to_u_checked(theta, u_out).map(|(ld, _)| ld)
    }

    /// Transform constrained `theta` into whitened unconstrained `u = L_w^{-1} (w - mu_w)`,
    /// returning `(log |det du/dtheta|, point_saturated_or_endpoint_rounded)`.
    ///
    /// # Errors
    /// Returns [`SbiError::DimensionMismatch`] if slice lengths do not match `self.dim()`,
    /// or [`SbiError::NumericalFailure`] if `theta` contains non-finite values.
    pub fn theta_to_u_checked(
        &self,
        theta: &[f64],
        u_out: &mut [f64],
    ) -> Result<(f64, bool), SbiError> {
        let d = self.dim();
        if theta.len() != d {
            return Err(SbiError::DimensionMismatch {
                expected: d,
                actual: theta.len(),
            });
        }
        if u_out.len() != d {
            return Err(SbiError::DimensionMismatch {
                expected: d,
                actual: u_out.len(),
            });
        }
        let mut log_det_dw_dtheta = 0.0;
        let mut any_sat = false;
        // Forward substitution solving L_w * u = w - mu_w.
        for i in 0..d {
            let x = theta[i];
            if !x.is_finite() {
                return Err(SbiError::NumericalFailure {
                    detail: format!("non-finite theta[{i}] in theta_to_u"),
                });
            }
            let (wi, ld_i, sat_i) = self.supports[i].theta_to_w_checked(x);
            any_sat |= sat_i;
            log_det_dw_dtheta += ld_i;
            let mut rhs = wi - self.mu_w[i];
            let row_off = i * d;
            for j in 0..i {
                rhs -= self.chol_l[row_off + j] * u_out[j];
            }
            u_out[i] = rhs / self.chol_l[row_off + i];
        }
        Ok((log_det_dw_dtheta - self.log_det_l, any_sat))
    }

    /// Transform whitened unconstrained `u` into constrained `theta = bij(mu_w + L_w * u)`.
    ///
    /// Returns exact `log |det dtheta/du| = log |det dtheta/dw| + log |det L_w|`.
    ///
    /// # Errors
    /// Returns [`SbiError::DimensionMismatch`] if slice lengths do not match `self.dim()`,
    /// or [`SbiError::NumericalFailure`] if `u` contains non-finite values.
    pub fn u_to_theta(&self, u: &[f64], theta_out: &mut [f64]) -> Result<f64, SbiError> {
        self.u_to_theta_checked(u, theta_out).map(|(ld, _)| ld)
    }

    /// Transform whitened unconstrained `u` into constrained `theta = bij(mu_w + L_w * u)`,
    /// returning `(log |det dtheta/du|, point_saturated_or_endpoint_rounded)`.
    ///
    /// # Errors
    /// Returns [`SbiError::DimensionMismatch`] if slice lengths do not match `self.dim()`,
    /// or [`SbiError::NumericalFailure`] if `u` contains non-finite values.
    pub fn u_to_theta_checked(
        &self,
        u: &[f64],
        theta_out: &mut [f64],
    ) -> Result<(f64, bool), SbiError> {
        let d = self.dim();
        if u.len() != d {
            return Err(SbiError::DimensionMismatch {
                expected: d,
                actual: u.len(),
            });
        }
        if theta_out.len() != d {
            return Err(SbiError::DimensionMismatch {
                expected: d,
                actual: theta_out.len(),
            });
        }
        for (i, &ui) in u.iter().enumerate() {
            if !ui.is_finite() {
                return Err(SbiError::NumericalFailure {
                    detail: format!("non-finite u[{i}] in u_to_theta"),
                });
            }
        }
        let mut log_det_dtheta_dw = 0.0;
        let mut any_sat = false;
        for i in 0..d {
            let row_off = i * d;
            let mut wi = self.mu_w[i];
            for j in 0..=i {
                wi += self.chol_l[row_off + j] * u[j];
            }
            let (th_i, ld_i, sat_i) = self.supports[i].w_to_theta_checked(wi);
            any_sat |= sat_i;
            theta_out[i] = th_i;
            log_det_dtheta_dw += ld_i;
        }
        Ok((log_det_dtheta_dw + self.log_det_l, any_sat))
    }
}

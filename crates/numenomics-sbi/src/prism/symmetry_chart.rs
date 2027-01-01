//! Bounded ordered stick-breaking symmetry chart for exchangeable bounded parameter tuples
//! (e.g. `frontier_damped_spectral_24d`'s 4 exchangeable `(c_k, s_k, omega_k, gamma_k)` tuples
//! with `omega_k in (2.0, 18.0)`), matching `NumenomicsPlan.SbiSymmetryChartRef` (Lean 4).
//!
//! Maps strictly ordered bounded coordinates `lo < omega_1 < ... < omega_K < hi` bijectively to
//! unconstrained `z in R^K` via the `K + 1`-gap simplex:
//! - `g = softmax(z_1, ..., z_K, 0)` (with `g_i > 0`, `sum_{i=1}^{K+1} g_i = 1`)
//! - `omega_k = lo + (hi - lo) * sum_{i=1}^k g_i`
//! - Exact log Jacobian determinant: `log |det(d omega / d z)| = K * ln(hi - lo) + sum_{i=1}^{K+1} ln g_i`.
//!
//! Full-space symmetrized density over unordered `K`-tuples:
//! `log q_full(theta) = log q_ordered(sort_tuples(theta)) - ln(K!)`
//! so every member in a stacked portfolio shares the exact same full-space measure!

#![allow(clippy::cast_precision_loss, clippy::needless_range_loop)]

use serde::{Deserialize, Serialize};

use crate::SbiError;

/// Bounded stick-breaking chart over `K` strictly ordered coordinates in `(lo, hi)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BoundedOrderedStickChart {
    /// Number of ordered components `K >= 1`.
    pub k: usize,
    /// Strict lower bound `lo`.
    pub lo: f64,
    /// Strict upper bound `hi > lo`.
    pub hi: f64,
}

impl BoundedOrderedStickChart {
    /// Construct a validated bounded stick-breaking chart.
    ///
    /// # Errors
    /// Returns [`SbiError::InvalidConfig`] if `k == 0` or bounds are invalid/non-finite.
    pub fn new(k: usize, lo: f64, hi: f64) -> Result<Self, SbiError> {
        if k == 0 || !lo.is_finite() || !hi.is_finite() || hi <= lo {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "BoundedOrderedStickChart requires k >= 1 and finite lo < hi, got k={k}, lo={lo}, hi={hi}"
                ),
            });
        }
        Ok(Self { k, lo, hi })
    }

    /// Natural logarithm of `K!` (`ln(K!)`), subtracted from ordered-domain density to obtain the
    /// exact full-space density over unordered exchangeable `K`-tuples.
    #[must_use]
    pub fn log_k_factorial(&self) -> f64 {
        (1..=self.k).map(|i| (i as f64).ln()).sum()
    }

    /// Forward bijection `z in R^K -> (omega in (lo, hi)^K ordered, log |det(d omega / d z)|)`.
    ///
    /// Computes exact log-softmax gaps without artificial clamping, failing closed if extreme
    /// logits cause `f64` rounding to collapse strict ordering or reach an endpoint.
    ///
    /// # Errors
    /// Returns [`SbiError::DimensionMismatch`] if `z.len() != self.k`, or
    /// [`SbiError::NumericalFailure`] if `z` is non-finite or saturates `f64` ordering in `(lo, hi)`.
    pub fn z_to_omega(&self, z: &[f64]) -> Result<(Vec<f64>, f64), SbiError> {
        if z.len() != self.k {
            return Err(SbiError::DimensionMismatch {
                expected: self.k,
                actual: z.len(),
            });
        }
        if !z.iter().all(|v| v.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail: "non-finite logit z in BoundedOrderedStickChart::z_to_omega".to_owned(),
            });
        }
        let max_z = z.iter().copied().fold(0.0_f64, f64::max);
        let mut sum = (-max_z).exp();
        for &zi in z {
            sum += (zi - max_z).exp();
        }
        let lse = max_z + sum.ln();

        let span = self.hi - self.lo;
        let mut omega = Vec::with_capacity(self.k);
        let mut cum = 0.0_f64;
        let mut prev = self.lo;
        let mut sum_ln_g = -lse;
        for &zi in z {
            let ln_gi = zi - lse;
            let gi = ln_gi.exp();
            cum += gi;
            let wi = self.lo + span * cum;
            if !wi.is_finite() || wi <= prev || wi >= self.hi {
                return Err(SbiError::NumericalFailure {
                    detail: format!(
                        "BoundedOrderedStickChart::z_to_omega saturated f64 strict ordering in ({}, {})",
                        self.lo, self.hi
                    ),
                });
            }
            prev = wi;
            omega.push(wi);
            sum_ln_g += ln_gi;
        }

        let log_det = (self.k as f64) * span.ln() + sum_ln_g;
        if !log_det.is_finite() {
            return Err(SbiError::NumericalFailure {
                detail: "non-finite log-determinant in BoundedOrderedStickChart::z_to_omega"
                    .to_owned(),
            });
        }
        Ok((omega, log_det))
    }

    /// Exact inverse bijection `omega (strictly ordered in (lo, hi)) -> (z in R^K, log |det(d z / d omega)|)`.
    ///
    /// # Errors
    /// Returns [`SbiError`] if `omega.len() != self.k`, `omega` violates strict ordering in
    /// `(lo, hi)`, or any normalized gap underflows to non-positive / non-finite log-gap.
    pub fn omega_to_z(&self, omega: &[f64]) -> Result<(Vec<f64>, f64), SbiError> {
        if omega.len() != self.k {
            return Err(SbiError::DimensionMismatch {
                expected: self.k,
                actual: omega.len(),
            });
        }
        let span = self.hi - self.lo;
        let mut gaps = Vec::with_capacity(self.k + 1);
        let mut prev = self.lo;
        for &w in omega {
            if !w.is_finite() || w <= prev || w >= self.hi {
                return Err(SbiError::InvalidConfig {
                    detail: format!(
                        "omega values must be strictly ordered inside ({}, {}), got {omega:?}",
                        self.lo, self.hi
                    ),
                });
            }
            let gap = (w - prev) / span;
            if !gap.is_finite() || gap <= 0.0 {
                return Err(SbiError::NumericalFailure {
                    detail: "underflowed normalized gap in BoundedOrderedStickChart::omega_to_z"
                        .to_owned(),
                });
            }
            gaps.push(gap);
            prev = w;
        }
        let g_last = (self.hi - prev) / span;
        if !g_last.is_finite() || g_last <= 0.0 {
            return Err(SbiError::NumericalFailure {
                detail: "underflowed final gap in BoundedOrderedStickChart::omega_to_z".to_owned(),
            });
        }
        gaps.push(g_last);

        let ln_g_last = g_last.ln();
        let mut z = Vec::with_capacity(self.k);
        let mut sum_ln_g = ln_g_last;
        for &gi in &gaps[..self.k] {
            let ln_gi = gi.ln();
            let zi = ln_gi - ln_g_last;
            if !zi.is_finite() {
                return Err(SbiError::NumericalFailure {
                    detail: "non-finite logit in BoundedOrderedStickChart::omega_to_z".to_owned(),
                });
            }
            z.push(zi);
            sum_ln_g += ln_gi;
        }
        let log_det_inv = -((self.k as f64) * span.ln() + sum_ln_g);
        if !log_det_inv.is_finite() {
            return Err(SbiError::NumericalFailure {
                detail:
                    "non-finite inverse log-determinant in BoundedOrderedStickChart::omega_to_z"
                        .to_owned(),
            });
        }
        Ok((z, log_det_inv))
    }
}

/// Sort `k` exchangeable tuples of stride `tuple_stride` in the leading `k * tuple_stride` slice
/// of `theta` by coordinate `key_offset` inside each tuple, leaving trailing coordinates untouched.
///
/// Returns `(sorted_theta, permutation_indices)`.
///
/// # Errors
/// Returns [`SbiError`] if `k * tuple_stride > theta.len()` or `key_offset >= tuple_stride`.
pub fn sort_exchangeable_tuples(
    theta: &[f64],
    k: usize,
    tuple_stride: usize,
    key_offset: usize,
) -> Result<(Vec<f64>, Vec<usize>), SbiError> {
    if tuple_stride == 0 || key_offset >= tuple_stride || k * tuple_stride > theta.len() {
        return Err(SbiError::InvalidConfig {
            detail: format!(
                "invalid tuple layout: k={k}, stride={tuple_stride}, key_offset={key_offset}, theta_len={}",
                theta.len()
            ),
        });
    }
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&a, &b| {
        let ka = theta[a * tuple_stride + key_offset];
        let kb = theta[b * tuple_stride + key_offset];
        ka.total_cmp(&kb).then_with(|| a.cmp(&b))
    });
    let mut out = theta.to_vec();
    for (dst_slot, &src_slot) in order.iter().enumerate() {
        out[dst_slot * tuple_stride..(dst_slot + 1) * tuple_stride]
            .copy_from_slice(&theta[src_slot * tuple_stride..(src_slot + 1) * tuple_stride]);
    }
    Ok((out, order))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_ordered_stick_chart_roundtrip_and_exact_fd_jacobian() {
        let chart = BoundedOrderedStickChart::new(4, 2.0, 18.0).expect("chart");
        let z = [0.6, -0.4, 0.9, -0.2];
        let (omega, ld_fwd) = chart.z_to_omega(&z).expect("fwd");
        for w in omega.windows(2) {
            assert!(w[0] < w[1], "omega not strictly ordered: {omega:?}");
        }
        assert!(omega[0] > 2.0 && omega[3] < 18.0);

        let (z_rt, ld_inv) = chart.omega_to_z(&omega).expect("inv");
        for j in 0..4 {
            assert!((z[j] - z_rt[j]).abs() < 1e-11, "roundtrip z[{j}]");
        }
        assert!((ld_fwd + ld_inv).abs() < 1e-11, "log_det roundtrip");

        // Exact numerical Jacobian determinant check via 4x4 LU/Gaussian elimination
        let eps = 1e-6;
        let mut jac = [[0.0_f64; 4]; 4];
        for col in 0..4 {
            let mut zp = z;
            let mut zm = z;
            zp[col] += eps;
            zm[col] -= eps;
            let (op, _) = chart.z_to_omega(&zp).unwrap();
            let (om, _) = chart.z_to_omega(&zm).unwrap();
            for row in 0..4 {
                jac[row][col] = (op[row] - om[row]) / (2.0 * eps);
            }
        }
        // Compute determinant of 4x4 matrix
        let mut m = jac;
        let mut det = 1.0_f64;
        for i in 0..4 {
            let mut piv = i;
            for r in (i + 1)..4 {
                if m[r][i].abs() > m[piv][i].abs() {
                    piv = r;
                }
            }
            if piv != i {
                m.swap(i, piv);
                det = -det;
            }
            det *= m[i][i];
            for r in (i + 1)..4 {
                let f = m[r][i] / m[i][i];
                for c in i..4 {
                    m[r][c] -= f * m[i][c];
                }
            }
        }
        let fd_ld = det.abs().ln();
        assert!(
            (fd_ld - ld_fwd).abs() < 1e-7,
            "Jacobian mismatch: analytic={ld_fwd} fd={fd_ld}"
        );
        assert!((chart.log_k_factorial() - 24.0_f64.ln()).abs() < 1e-12);
    }

    #[test]
    fn sort_exchangeable_tuples_preserves_trailing_coords_and_orders_key() {
        // 4 tuples of stride 4 (key at offset 2 = omega) + 8 trailing params (24D spectral layout)
        let mut th = vec![0.0_f64; 24];
        let omegas = [12.0, 4.0, 16.0, 8.0];
        for (k, &om) in omegas.iter().enumerate() {
            th[k * 4] = (k as f64) + 0.1;
            th[k * 4 + 1] = -(k as f64) - 0.2;
            th[k * 4 + 2] = om;
            th[k * 4 + 3] = 0.5 + 0.1 * (k as f64);
        }
        for j in 16..24 {
            th[j] = 100.0 + (j as f64);
        }
        let (sorted, order) = sort_exchangeable_tuples(&th, 4, 4, 2).expect("sort");
        assert_eq!(order, vec![1, 3, 0, 2]);
        assert_eq!(sorted[2], 4.0);
        assert_eq!(sorted[6], 8.0);
        assert_eq!(sorted[10], 12.0);
        assert_eq!(sorted[14], 16.0);
        // Trailing coordinates 16..24 strictly untouched!
        assert_eq!(&sorted[16..24], &th[16..24]);
    }

    #[test]
    fn ordered_stick_chart_rejects_saturated_extreme_logits_and_near_coincident_inputs() {
        let chart = BoundedOrderedStickChart::new(2, 0.0, 1.0).expect("chart");
        // Extreme logits `z = [100.0, 0.0]` would escape `(0, 1)` if floored without renormalization.
        assert!(
            chart.z_to_omega(&[100.0, 0.0]).is_err(),
            "extreme logit saturating upper boundary must fail closed"
        );
        assert!(chart.z_to_omega(&[f64::NAN, 0.0]).is_err());
        assert!(chart.z_to_omega(&[0.0, f64::INFINITY]).is_err());

        // Extreme negative logits saturating lower boundary / ordering must fail closed.
        assert!(chart.z_to_omega(&[-1000.0, -1000.0]).is_err());

        // Non-strict or boundary omega inputs must fail closed.
        assert!(chart.omega_to_z(&[0.0, 0.5]).is_err());
        assert!(chart.omega_to_z(&[0.5, 0.5]).is_err());
        assert!(chart.omega_to_z(&[0.5, 1.0]).is_err());

        // Distinct representable near-coincident points within f64 precision roundtrip accurately.
        let near = [0.25_f64, 0.25 + 1e-12];
        let (z_near, ld_inv) = chart.omega_to_z(&near).expect("near-coincident inv");
        let (w_rt, ld_fwd) = chart.z_to_omega(&z_near).expect("near-coincident fwd");
        assert!(w_rt[0] > 0.0 && w_rt[0] < w_rt[1] && w_rt[1] < 1.0);
        assert!((w_rt[0] - near[0]).abs() < 1e-12 && (w_rt[1] - near[1]).abs() < 1e-12);
        assert!((ld_fwd + ld_inv).abs() < 1e-9);
    }
}

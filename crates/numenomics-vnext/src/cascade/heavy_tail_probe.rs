//! Two-radius affine radial score probe for heavy-tail & elliptical Student-`t` detection.
//!
//! For a `d`-dimensional elliptical Student-`t_nu(m, Sigma)` target, moving along any unit
//! direction `u` in whitened coordinates `x(r) = m + r L u` yields directional radial score
//!
//! ```text
//! s(r) = -(x(r) - m) . grad log pi(x(r)) = p r^2 / (c + r^2),   p = nu + d,
//! ```
//!
//! where the unknown directional scale `c = nu / (u^T L^T Sigma^{-1} L u) > 0` cancels
//! completely between two radii `r_1` and `r_2 = 2 r_1`:
//!
//! ```text
//! p_hat = (r_2^2 - r_1^2) / (r_2^2 / s_2 - r_1^2 / s_1) = 3 s_1 s_2 / (4 s_1 - s_2),
//! nu_hat = p_hat - d.
//! ```
//!
//! * **Doubling guard (`s_2 / s_1 <= 1.35`)**: Gaussian tails give `s_2 / s_1 = 4.0` and
//!   exponential/hyperbolic tails give `s_2 / s_1 >= 2.0`, so both are cleanly rejected.
//! * **Product-`t` trap guard**: a product of `d` independent `t_nu` marginals gives
//!   `p_axis = nu + 1` along coordinate axes versus `p_rand ~ d (nu + 1)` along random
//!   directions. Probing coordinate axes alongside random directions rejects non-elliptical
//!   product-`t` targets before frozen elliptical IMH is ever attempted.

use numenomics_core::rng::Substream;
use numenomics_kernels::heavy_tail::{heavy_tail_route, radial_doubling_is_tail};

use crate::cascade::multichart_tail::ChartScale;
use crate::linalg;
use crate::sampling;
use crate::target::Target;

/// Maximum doubling ratio `s(2 r_1) / s(r_1)` in milli-units (`1350` = `1.35`) admitted as
/// polynomial (Student-`t`-like) decay. Exponential/hyperbolic tails have ratio `>= 2.0`,
/// Gaussian has `4.0`.
const MAX_DOUBLING_RATIO_MILLI: u32 = 1350;

/// Fixed-point quantization scale (`< u32::MAX`) for exact-integer doubling ratio checks.
const DOUBLING_QUANT_SCALE: f64 = 1_000_000_000.0;

/// Maximum estimated degrees of freedom `nu_hat` routed to elliptical Student-`t` IMH.
pub const MAX_ELLIPTICAL_IMH_NU: f64 = 12.0;

/// Conservative safety multiplier applied to `nu_hat` so proposal tails stay heavier than target.
pub const CONSERVATIVE_NU_FACTOR: f64 = 0.95;

/// Result of [`probe_affine_radial_score`].
#[derive(Clone, Debug, PartialEq)]
pub struct HeavyTailProbeResult {
    /// `true` iff the target passed all checks for an elliptical heavy-tailed Student-`t`
    /// (`nu_hat <= 12.0`, doubling guard passed, product-`t` / anisotropy trap guard passed).
    pub is_elliptical_student_t: bool,
    /// `true` iff at least 3 of 4 random directions passed the polynomial-tail doubling guard
    /// (may include non-elliptical heavy tails such as product-`t`).
    pub is_heavy_tailed: bool,
    /// Robust median raw degrees of freedom estimate `nu_hat` across valid directions.
    pub nu_hat: Option<f64>,
    /// Conservative degrees of freedom `0.95 * nu_hat` (capped at `30.0`), or `None` when
    /// `0.95 * nu_hat < 0.5` (avoiding upward clamping that would break the heavier-tail guarantee).
    pub nu_conservative: Option<f64>,
    /// Number of random directions (out of 4) passing the doubling guard.
    pub random_hits: usize,
    /// Number of coordinate-axis directions passing the doubling guard.
    pub axis_hits: usize,
    /// `true` iff the product-`t` / anisotropy guard rejected elliptical classification.
    pub rejected_by_product_t_guard: bool,
}

impl HeavyTailProbeResult {
    /// Negative (non-heavy-tailed) result.
    pub const fn none() -> Self {
        Self {
            is_elliptical_student_t: false,
            is_heavy_tailed: false,
            nu_hat: None,
            nu_conservative: None,
            random_hits: 0,
            axis_hits: 0,
            rejected_by_product_t_guard: false,
        }
    }
}

/// Evaluate directional radial score `s(r) = -(x - m) . grad log pi(x)` at `x = m + r * dir`.
fn radial_score_at(target: &dyn Target, center: &[f64], dir: &[f64], r: f64) -> Option<f64> {
    let d = center.len();
    let mut x = vec![0.0; d];
    let mut dx = vec![0.0; d];
    for i in 0..d {
        let step = r * dir[i];
        dx[i] = step;
        x[i] = center[i] + step;
    }
    let mut grad = vec![0.0; d];
    let lp = target.log_density_grad(&x, &mut grad);
    if !lp.is_finite() || grad.iter().any(|g| !g.is_finite()) {
        return None;
    }
    let s = -linalg::dot(&dx, &grad);
    (s.is_finite() && s > 0.0).then_some(s)
}

/// Probe a single direction `dir = L u` at `(r1, r2 = 2 r1)`.
/// Returns `Some(p_hat)` when `s2 > s1 > 0`, the doubling guard passes, and `p_hat > d` is finite.
fn probe_direction(
    target: &dyn Target,
    center: &[f64],
    dir: &[f64],
    r1: f64,
    r2: f64,
) -> Option<f64> {
    let s1 = radial_score_at(target, center, dir, r1)?;
    let s2 = radial_score_at(target, center, dir, r2)?;
    if !(s1 > 0.0 && s2 > s1) {
        return None;
    }
    let max_s = s1.max(s2);
    if !max_s.is_finite() {
        return None;
    }
    let s1_q = ((s1 / max_s) * DOUBLING_QUANT_SCALE).round() as u32;
    let s2_q = ((s2 / max_s) * DOUBLING_QUANT_SCALE).round() as u32;
    if radial_doubling_is_tail(s1_q, s2_q, MAX_DOUBLING_RATIO_MILLI) != 1 {
        return None;
    }
    let denom = 4.0 * s1 - s2;
    if !denom.is_finite() || denom <= 1e-12 * s1 {
        return None;
    }
    let p_hat = (3.0 * s1 * s2) / denom;
    let d_f = center.len() as f64;
    (p_hat.is_finite() && p_hat > d_f).then_some(p_hat)
}

fn median(values: &mut [f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f64::total_cmp);
    let n = values.len();
    Some(if n % 2 == 1 {
        values[n / 2]
    } else {
        0.5 * (values[n / 2 - 1] + values[n / 2])
    })
}

/// Run the two-radius affine radial score probe around `(center, chol)`.
///
/// Costs at most `32` gradient evaluations (up to `16` for 4 random directions with antipodal
/// `-dir` fallback + up to `16` for `min(d, 4)` coordinate-axis directions with antipodal
/// fallback). The scale provenance `scale` is accepted for API clarity (the two-radius ratio
/// cancels scale automatically).
pub fn probe_affine_radial_score(
    target: &dyn Target,
    center: &[f64],
    chol: &[f64],
    scale: ChartScale,
    rng: &mut Substream,
) -> HeavyTailProbeResult {
    probe_affine_radial_score_at_radius(target, center, chol, scale, None, rng)
}

/// Same as [`probe_affine_radial_score`], with an optional whitened inner radius override `r1`
/// (probing `(r1, 2 * r1)`). Used for multimodal mixtures when a narrower/lighter-tailed basin's
/// default outer radius `2 * r1` crosses into a heavier-tailed neighbor's territory.
pub fn probe_affine_radial_score_at_radius(
    target: &dyn Target,
    center: &[f64],
    chol: &[f64],
    _scale: ChartScale,
    r1_override: Option<f64>,
    rng: &mut Substream,
) -> HeavyTailProbeResult {
    let d = target.dim();
    if d == 0 || center.len() != d || chol.len() != d * d {
        return HeavyTailProbeResult::none();
    }
    let d_f = d as f64;
    // Scale radii by sqrt(d) in whitened coordinates with a small-d floor so that even
    // moderate nu (up to ~12) in low dimension (d = 1..4) lies well into the polynomial tail.
    let default_r1 = 3.0 * d_f.sqrt().max(2.0);
    let r1 = r1_override
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(default_r1);
    let r2 = 2.0 * r1;

    // 1. Probe 4 random unit directions in whitened coordinates (falling back once to the
    //    antipodal direction `-dir` if `+dir` is obstructed by a neighboring mode).
    let mut p_rand = Vec::with_capacity(4);
    let mut random_valid = 0_u32;
    for _ in 0..4 {
        let u = sampling::std_normal_vec(rng, d);
        let nrm = linalg::dot(&u, &u).sqrt();
        if !(nrm.is_finite() && nrm > 0.0) {
            continue;
        }
        random_valid += 1;
        let unit: Vec<f64> = u.iter().map(|v| v / nrm).collect();
        let dir = linalg::mul_lower(chol, d, &unit);
        if let Some(p_hat) = probe_direction(target, center, &dir, r1, r2) {
            p_rand.push(p_hat);
        } else {
            let neg_dir: Vec<f64> = dir.iter().map(|v| -v).collect();
            if let Some(p_hat) = probe_direction(target, center, &neg_dir, r1, r2) {
                p_rand.push(p_hat);
            }
        }
    }
    let random_hits = p_rand.len();

    // 2. Probe up to 4 coordinate-axis directions in whitened coordinates to catch
    //    product-t traps and anisotropic/hybrid tails (skip when d == 1).
    //    If `+e_j` is obstructed (e.g. points toward a neighboring mode in a mixture),
    //    fall back once to `-e_j`.
    let n_axes = if d <= 1 { 0 } else { d.min(4) };
    let mut p_axis = Vec::with_capacity(n_axes);
    for k in 0..n_axes {
        let idx = (k * d) / n_axes;
        let mut unit = vec![0.0; d];
        unit[idx] = 1.0;
        let dir = linalg::mul_lower(chol, d, &unit);
        if let Some(p_hat) = probe_direction(target, center, &dir, r1, r2) {
            p_axis.push(p_hat);
        } else {
            let neg_dir: Vec<f64> = dir.iter().map(|v| -v).collect();
            if let Some(p_hat) = probe_direction(target, center, &neg_dir, r1, r2) {
                p_axis.push(p_hat);
            }
        }
    }
    let axis_hits = p_axis.len();

    let is_heavy_tailed = heavy_tail_route(random_hits as u32, random_valid, 3, 0) == 1;
    if !is_heavy_tailed {
        return HeavyTailProbeResult {
            is_elliptical_student_t: false,
            is_heavy_tailed: false,
            nu_hat: None,
            nu_conservative: None,
            random_hits,
            axis_hits,
            rejected_by_product_t_guard: false,
        };
    }

    let Some(p_rand_med) = median(&mut p_rand.clone()) else {
        return HeavyTailProbeResult::none();
    };

    // Product-t & anisotropy guard (active for d >= 2).
    let mut rejected_by_product_t_guard = false;
    if d >= 2 {
        let min_axis_hits = if d == 2 { 1 } else { 2 };
        if axis_hits < min_axis_hits {
            rejected_by_product_t_guard = true;
        } else {
            let p_axis_min = p_axis.iter().copied().fold(f64::INFINITY, f64::min);
            let p_axis_med = median(&mut p_axis.clone()).unwrap_or(0.0);
            let ratio =
                (p_rand_med / p_axis_med.max(1e-12)).max(p_axis_med / p_rand_med.max(1e-12));
            if p_axis_min <= d_f + 0.25 || ratio > 1.5 {
                rejected_by_product_t_guard = true;
            }
        }
    }

    let mut all_nu: Vec<f64> = p_rand
        .iter()
        .chain(&p_axis)
        .map(|&p| p - d_f)
        .filter(|nu| nu.is_finite() && *nu > 0.0)
        .collect();
    let nu_hat = median(&mut all_nu);
    let nu_conservative = nu_hat.and_then(|nu| {
        let nc = CONSERVATIVE_NU_FACTOR * nu;
        (nc.is_finite() && nc >= 0.5).then_some(nc.min(30.0))
    });
    let is_elliptical_student_t = !rejected_by_product_t_guard
        && nu_hat.is_some_and(|nu| nu > 0.0 && nu <= MAX_ELLIPTICAL_IMH_NU)
        && nu_conservative.is_some();

    HeavyTailProbeResult {
        is_elliptical_student_t,
        is_heavy_tailed,
        nu_hat,
        nu_conservative,
        random_hits,
        axis_hits,
        rejected_by_product_t_guard,
    }
}

#[cfg(test)]
mod tests {
    use numenomics_core::rng::PhaseDomain;

    use super::*;
    use crate::sampling::StreamTag;
    use crate::target::FnTarget;

    fn diag_chol(d: usize, scale: f64) -> Vec<f64> {
        let mut l = vec![0.0; d * d];
        for i in 0..d {
            l[i * d + i] = scale;
        }
        l
    }

    #[test]
    fn probe_recovers_exact_nu_on_elliptical_student_t_regardless_of_scale() {
        for &(d, nu_true) in &[(4usize, 1.5f64), (10usize, 3.0f64), (2usize, 5.0f64)] {
            let target = FnTarget::new(
                d,
                move |x: &[f64]| {
                    let r2: f64 = x.iter().map(|v| v * v).sum();
                    -0.5 * (nu_true + d as f64) * (r2 / nu_true).ln_1p()
                },
                move |x: &[f64], g: &mut [f64]| {
                    let r2: f64 = x.iter().map(|v| v * v).sum();
                    let factor = -(nu_true + d as f64) / (nu_true + r2);
                    for (gi, &xi) in g.iter_mut().zip(x) {
                        *gi = factor * xi;
                    }
                    -0.5 * (nu_true + d as f64) * (r2 / nu_true).ln_1p()
                },
            );
            let laplace_scale = (nu_true / (nu_true + d as f64)).sqrt();
            let mut rng = sampling::stream(42, PhaseDomain::Pilot, 1, StreamTag::Proposal, 0);
            let res = probe_affine_radial_score(
                &target,
                &vec![0.0; d],
                &diag_chol(d, laplace_scale),
                ChartScale::LaplacePrecision,
                &mut rng,
            );
            assert!(
                res.is_elliptical_student_t,
                "d={d}, nu={nu_true}: expected elliptical Student-t, got {res:?}"
            );
            let nu_hat = res.nu_hat.expect("nu_hat");
            assert!(
                (nu_hat - nu_true).abs() < 1e-6,
                "d={d}, nu={nu_true}: got nu_hat={nu_hat}"
            );
        }
    }

    #[test]
    fn probe_rejects_gaussian_hyperbolic_and_product_t_traps() {
        let d = 6_usize;
        // 1. Gaussian
        let gauss = FnTarget::new(
            d,
            |x: &[f64]| -0.5 * x.iter().map(|v| v * v).sum::<f64>(),
            |x: &[f64], g: &mut [f64]| {
                for (gi, &xi) in g.iter_mut().zip(x) {
                    *gi = -xi;
                }
                -0.5 * x.iter().map(|v| v * v).sum::<f64>()
            },
        );
        let mut rng = sampling::stream(7, PhaseDomain::Pilot, 1, StreamTag::Proposal, 0);
        let r_g = probe_affine_radial_score(
            &gauss,
            &vec![0.0; d],
            &diag_chol(d, 1.0),
            ChartScale::LaplacePrecision,
            &mut rng,
        );
        assert!(!r_g.is_heavy_tailed && !r_g.is_elliptical_student_t);

        // 2. Hyperbolic (exponential tail)
        let hyp = FnTarget::new(
            d,
            |x: &[f64]| -(1.0 + x.iter().map(|v| v * v).sum::<f64>()).sqrt(),
            |x: &[f64], g: &mut [f64]| {
                let s = (1.0 + x.iter().map(|v| v * v).sum::<f64>()).sqrt();
                for (gi, &xi) in g.iter_mut().zip(x) {
                    *gi = -xi / s;
                }
                -s
            },
        );
        let mut rng = sampling::stream(7, PhaseDomain::Pilot, 2, StreamTag::Proposal, 0);
        let r_h = probe_affine_radial_score(
            &hyp,
            &vec![0.0; d],
            &diag_chol(d, 1.0),
            ChartScale::LaplacePrecision,
            &mut rng,
        );
        assert!(!r_h.is_heavy_tailed && !r_h.is_elliptical_student_t);

        // 3. Product-t_3 trap
        let nu = 3.0_f64;
        let prod_t = FnTarget::new(
            d,
            move |x: &[f64]| {
                x.iter()
                    .map(|&xi| -0.5 * (nu + 1.0) * (xi * xi / nu).ln_1p())
                    .sum()
            },
            move |x: &[f64], g: &mut [f64]| {
                let mut lp = 0.0;
                for (gi, &xi) in g.iter_mut().zip(x) {
                    lp += -0.5 * (nu + 1.0) * (xi * xi / nu).ln_1p();
                    *gi = -(nu + 1.0) * xi / (nu + xi * xi);
                }
                lp
            },
        );
        let mut rng = sampling::stream(7, PhaseDomain::Pilot, 3, StreamTag::Proposal, 0);
        let r_p = probe_affine_radial_score(
            &prod_t,
            &vec![0.0; d],
            &diag_chol(d, (nu / (nu + 1.0)).sqrt()),
            ChartScale::LaplacePrecision,
            &mut rng,
        );
        assert!(
            !r_p.is_elliptical_student_t,
            "6D product-t must not be classified as elliptical Student-t, got {r_p:?}"
        );

        // 4. 2D Product-t_1 (Cauchy product): random directions pass doubling guard,
        //    so the product-t axis-disagreement guard must explicitly reject it.
        let prod_cauchy_2d = FnTarget::new(
            2,
            |x: &[f64]| x.iter().map(|&xi| -(1.0 + xi * xi).ln()).sum(),
            |x: &[f64], g: &mut [f64]| {
                let mut lp = 0.0;
                for (gi, &xi) in g.iter_mut().zip(x) {
                    lp += -(1.0 + xi * xi).ln();
                    *gi = -2.0 * xi / (1.0 + xi * xi);
                }
                lp
            },
        );
        let mut rng = sampling::stream(7, PhaseDomain::Pilot, 4, StreamTag::Proposal, 0);
        let r_p2 = probe_affine_radial_score(
            &prod_cauchy_2d,
            &[0.0, 0.0],
            &diag_chol(2, (0.5_f64).sqrt()),
            ChartScale::LaplacePrecision,
            &mut rng,
        );
        assert!(
            !r_p2.is_elliptical_student_t && r_p2.rejected_by_product_t_guard,
            "2D product-Cauchy must be rejected by product-t guard, got {r_p2:?}"
        );

        // 5. Ultra-heavy 4D t_0.3: `0.95 * nu_hat < 0.5` must reject instead of clamping up to 0.5.
        let nu_ultra = 0.3_f64;
        let ultra = FnTarget::new(
            4,
            move |x: &[f64]| {
                let r2: f64 = x.iter().map(|v| v * v).sum();
                -0.5 * (nu_ultra + 4.0) * (r2 / nu_ultra).ln_1p()
            },
            move |x: &[f64], g: &mut [f64]| {
                let r2: f64 = x.iter().map(|v| v * v).sum();
                let factor = -(nu_ultra + 4.0) / (nu_ultra + r2);
                for (gi, &xi) in g.iter_mut().zip(x) {
                    *gi = factor * xi;
                }
                -0.5 * (nu_ultra + 4.0) * (r2 / nu_ultra).ln_1p()
            },
        );
        let mut rng = sampling::stream(7, PhaseDomain::Pilot, 5, StreamTag::Proposal, 0);
        let r_u = probe_affine_radial_score(
            &ultra,
            &[0.0; 4],
            &diag_chol(4, (nu_ultra / (nu_ultra + 4.0)).sqrt()),
            ChartScale::LaplacePrecision,
            &mut rng,
        );
        assert!(
            !r_u.is_elliptical_student_t && r_u.nu_conservative.is_none(),
            "4D t_0.3 must be rejected without clamping nu_conservative up to 0.5, got {r_u:?}"
        );
    }
}

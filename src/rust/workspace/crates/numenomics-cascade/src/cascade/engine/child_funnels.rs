//! Black-box transport for posteriors with many children, each on a scale of its own.
//!
//! In a hierarchical model with local scales, such as a regularized horseshoe, every coefficient
//! ("child") is a narrow Gaussian given the other coordinates ("drivers"), and its precision
//! depends on drivers of its own. No single driver or fixed metric undoes that. This module finds
//! the children from gradients alone, in any rotation, and divides each by its scale:
//!
//! 1. Hessians at points of the warmup differ mostly in the precisions of the children. Their
//!    common eigenvectors are the children.
//! 2. Gradients on both sides of a point along child `j` give the precision `w_j` there, and with
//!    the gradient at the point its derivative in *every* driver, for any step size. They also
//!    refine the children, whose first estimates still contain a little of each other.
//! 3. `w_j` is modelled as a constant floor plus an exponential of the drivers.
//! 4. One more probe of each child far down its own neck, where the other children are as wide as
//!    ever, gives its direction with an error inversely proportional to `w_j`.
//!
//! The children have to be clearly narrower than the drivers. Otherwise they are not found.
//!
//! The transport is a bijection with a known log-determinant whatever was fitted, so that a poor
//! fit costs efficiency and never correctness. It is installed only if it at least halves the
//! spread of the scales at points that the fit did not see. The mathematics is proven in
//! [`ChildFunnels.lean`](https://github.com/Numenomics/pudding/blob/main/lean/src/Cascade/Transforms/ChildFunnels.lean),
//! the integer decisions in `numenomics_kernels::child_funnels`.
//!
//! Mild funnels are left alone: a change of coordinates resets the metric and takes a part of
//! warmup. A child whose log-scale is normal with variance `σ²` is `σ²` nats (expected
//! Kullback-Leibler divergence) from the best Gaussian of constant scale, and `p` such children
//! are `p σ²` nats away. The first transport has to be worth at least one nat. On hierarchies like
//! those of the tests, the slowest coordinate gains hardly anything below half a nat, whatever `p`
//! is, and about a quarter at one. On small networks and hierarchical models, transports worth less
//! than one nat reduced the effective sample size per gradient of that coordinate by 30%. Later
//! fits only replace a transport that has passed, and need not pass again.

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::lu::partial_pivoting::factor::{lu_in_place, lu_in_place_scratch};
use faer::linalg::lu::partial_pivoting::inverse::{
    inverse as lu_inverse, inverse_scratch as lu_inverse_scratch,
};
use faer::{Mat, Par, Spec};
use numenomics_core::simd;
use numenomics_core::special::{log_add_exp, sigmoid};
use numenomics_core::stats;
use numenomics_kernels::child_funnels::{
    v06_child_funnels_admit, v06_child_funnels_worthwhile, v06_probe_evals,
};

use crate::linalg;
use crate::par::{par_for_each_mut, par_map};

/// Points at which full Hessians are taken to find the children. Later they check the fit.
const HESSIAN_POINTS: usize = 24;
/// Hessians taken first, to see whether any precision varies at all.
const SCREEN_POINTS: usize = 4;
/// How many falls of the spectrum are tried as the end of the children.
const SPECTRAL_FALLS: usize = 4;
/// Most children looked for. The time to find them grows with the cube of their number.
const MAX_CHILDREN: usize = 512;
/// The same where the number of children is decided. With the right number the first estimates are
/// far purer than with one more or less.
const PURE_COUPLING: f64 = 0.05;
/// Points at which the children are probed.
const PROBE_POINTS: usize = 40;
/// Initial subset of [`PROBE_POINTS`] used in round 0 to screen out clearly non-Gaussian or
/// constant-scale candidate directions before probing all 40 points.
const SCREEN_PROBE_POINTS: usize = 8;
/// Conservative pre-probe lower bound on Hessian log-scale standard deviation (25% below
/// [`MIN_LOG_SCALE_SD`]) to avoid probing directions whose curvature barely varies across the
/// 24 Hessians already computed.
const HESS_PREFILTER_SD: f64 = 0.15;
/// A child whose scale law fails is dropped if its error is this many times the typical one.
/// Before the children are well separated, all laws fail a little.
const OUTLIER: f64 = 4.0;
/// Error of the log-scales below which another round is not worth its gradients.
const GOOD_FIT: f64 = 0.02;
/// Most rounds of probing. Each starts from the children that the last one refined.
const MAX_ROUNDS: usize = 5;
/// Smallest standard deviation of the log-scale of a child. Below it, a constant scale will do.
const MIN_LOG_SCALE_SD: f64 = 0.2;
/// Largest typical third derivative along a child, in units of its precision to the power 3/2.
/// It is zero for a Gaussian. Directions such as a group's log-scale look stiff but fail here.
const MAX_SKEW: f64 = 0.2;
/// How far (in nats of precision) beyond the narrowest scale seen a child is probed again.
const NECK_DEPTHS: [f64; 3] = [4.0, 8.0, 12.0];
/// Largest mean square correlation of two children given everything else.
const MAX_COUPLING: f64 = 0.5;
/// Prior precision of the drivers' share in the direction of a child, in standardized units.
const DUAL_RIDGE: f64 = 20.0;
/// Dimensions of the drivers' space in which the log-precision of one child may vary.
const SLOPE_RANK: usize = 3;
/// How far (in nats of precision) the floor may lie below the smallest precision seen.
const MAX_FLOOR_DROP: f64 = 12.0;

/// `x = offset + D (exp(φ(t)) y) + G t` with `φ_j(t) = -½ ln(exp κ_j + exp(a_j + b_j·t))`.
///
/// `u = (y, t)`: first the children, then the drivers.
#[derive(Clone, Debug)]
pub struct ChildFunnels {
    dim: usize,
    n_children: usize,
    offset: Vec<f64>,
    /// `dim x dim`. Row `k` is the direction in `x` of coordinate `k` of `(s, t)`.
    directions: Vec<f64>,
    /// `dim x dim`. Row `k` is the covector that reads coordinate `k` off `x - offset`.
    covectors: Vec<f64>,
    floor: Vec<f64>,
    intercept: Vec<f64>,
    /// `n_children x (dim - n_children)`.
    slopes: Vec<f64>,
    /// Typical spread of the log-scales at points that the fit did not see.
    spread_before: f64,
    /// What is left of it.
    spread_after: f64,
}

/// Gradient of the target, or `None` outside its support or once the budget is spent.
pub type GradFn<'a> = dyn Fn(&[f64]) -> Option<Vec<f64>> + Sync + 'a;

/// Evaluations that [`ChildFunnels::fit`] typically takes in `dim` dimensions: with half of the
/// directions children, and three rounds. It can take three times as many.
#[must_use]
pub fn fit_evals(dim: usize) -> u64 {
    v06_probe_evals((HESSIAN_POINTS + SCREEN_POINTS) as u64, dim as u64)
        .saturating_add(v06_probe_evals(3 * PROBE_POINTS as u64, dim as u64 / 2))
}

/// A spread in the units of the kernels that compare them.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn thousandths(v: f64) -> u64 {
    (1000.0 * v).round().clamp(0.0, 1e12) as u64
}

/// `-½ ln(exp κ + exp u)` and the share of `exp u` in the sum.
#[inline]
fn log_scale(floor: f64, u: f64) -> (f64, f64) {
    (-0.5 * log_add_exp(floor, u), sigmoid(u - floor))
}

impl ChildFunnels {
    /// Look for children around `points`, which should be draws of the warmup, and fit their
    /// scales. `None` if there are none, if they are not Gaussian given the drivers, if the fit
    /// does not hold at points that it did not see, or if the scales vary too little to be worth
    /// a change of coordinates.
    #[must_use]
    pub fn fit(points: &[Vec<f64>], grad: &GradFn<'_>) -> Option<Self> {
        Search::new(points, grad)?.run(None).filter(|found| {
            let (children, spread) = (found.n_children as u64, thousandths(found.spread_before));
            v06_child_funnels_worthwhile(children, spread) == 1
        })
    }

    /// Fit again around better `points`, starting from the children of this transport. `None` also
    /// if precisions hardly vary in its coordinates, so that there is nothing to gain.
    #[must_use]
    pub fn refit(&self, points: &[Vec<f64>], grad: &GradFn<'_>) -> Option<Self> {
        let search = Search::new(points, grad)?;
        let screen: Option<Vec<Vec<f64>>> = par_map(SCREEN_POINTS, |k| {
            let u = self.inverse(&search.unscaled(&search.hessian_at[k]));
            neg_hessian(&u, &|u| {
                let (mut x, mut g) = (vec![0.0; self.dim], vec![0.0; self.dim]);
                self.forward_into(u, &mut x);
                self.pullback_grad_into(u, &grad(&x)?, &mut g);
                Some(g)
            })
        })
        .into_iter()
        .collect();
        if !precision_varies(&screen?, self.dim) {
            return None;
        }
        search.run(Some(self))
    }

    /// Number of children.
    #[must_use]
    pub fn n_children(&self) -> usize {
        self.n_children
    }

    /// Typical spread of the children's log-scales before and after, at points held out.
    #[must_use]
    pub fn spread(&self) -> (f64, f64) {
        (self.spread_before, self.spread_after)
    }

    /// `x = T(u)`; returns `ln|det DT(u)|` up to a constant.
    pub fn forward_into(&self, u: &[f64], x: &mut [f64]) -> f64 {
        let (d, p) = (self.dim, self.n_children);
        let (y, t) = u.split_at(p);
        let mut log_det = 0.0;
        x.copy_from_slice(&self.offset);
        for j in 0..p {
            let (phi, _) = self.log_scale(j, t);
            log_det += phi;
            simd::axpy(x, phi.exp() * y[j], &self.directions[j * d..(j + 1) * d]);
        }
        for (k, &tk) in t.iter().enumerate() {
            simd::axpy(x, tk, &self.directions[(p + k) * d..(p + k + 1) * d]);
        }
        log_det
    }

    /// `u = T⁻¹(x)`.
    #[must_use]
    pub fn inverse(&self, x: &[f64]) -> Vec<f64> {
        let (d, p) = (self.dim, self.n_children);
        let centered: Vec<f64> = x.iter().zip(&self.offset).map(|(a, b)| a - b).collect();
        let mut u = linalg::matvec(&self.covectors, d, d, &centered);
        let (y, t) = u.split_at_mut(p);
        for (j, yj) in y.iter_mut().enumerate() {
            *yj *= (-self.log_scale(j, t).0).exp();
        }
        u
    }

    /// Gradient of `lp(T(u)) + ln|det DT(u)|` in `u`, given the gradient of `lp` at `T(u)`.
    pub fn pullback_grad_into(&self, u: &[f64], grad_x: &[f64], grad_u: &mut [f64]) {
        let (d, p) = (self.dim, self.n_children);
        let (y, t) = u.split_at(p);
        simd::gemv_row_major(&self.directions, d, d, grad_x, grad_u);
        let (gy, gt) = grad_u.split_at_mut(p);
        for j in 0..p {
            let (phi, share) = self.log_scale(j, t);
            gy[j] *= phi.exp();
            simd::axpy(gt, -0.5 * share * (gy[j] * y[j] + 1.0), self.slope(j));
        }
    }

    fn slope(&self, j: usize) -> &[f64] {
        let q = self.dim - self.n_children;
        &self.slopes[j * q..(j + 1) * q]
    }

    #[inline]
    fn log_scale(&self, j: usize, t: &[f64]) -> (f64, f64) {
        log_scale(
            self.floor[j],
            self.intercept[j] + simd::dot(self.slope(j), t),
        )
    }
}

/// What gradients at `z` and at `z ± h δ_j` say about every child `j`.
struct Probe {
    grad: Vec<f64>,
    /// `w_j`, minus the second derivative of the log-density along child `j`.
    precision: Vec<f64>,
    /// Row `j`: minus the Hessian times `δ_j`.
    curvature: Vec<f64>,
    /// Row `j`: derivative of `ln w_j`.
    dlog_precision: Vec<f64>,
}

/// What a [`Probe`] says about one child.
struct Line {
    precision: f64,
    curvature: Vec<f64>,
    dlog_precision: Vec<f64>,
}

/// Probe of one child where it is narrow.
struct Neck {
    at: Vec<f64>,
    /// Derivative of the log-density along the child.
    score: f64,
    line: Line,
}

/// Standardized coordinates of the drivers, and scale and center of each child in them.
struct Scales {
    driver_cov: Vec<f64>,
    driver_dir: Vec<f64>,
    fits: Vec<(PrecisionFit, f64)>,
}

/// Estimates of the children: covectors `c_j` (rows) and directions `δ_j` (rows) with
/// `c_j · δ_k = [j = k]`.
struct Children {
    n: usize,
    covectors: Vec<f64>,
    directions: Vec<f64>,
}

impl Children {
    fn retain(&mut self, keep: &[bool], d: usize) {
        self.covectors = select_rows(&self.covectors, d, keep);
        self.directions = select_rows(&self.directions, d, keep);
        self.n = keep.iter().filter(|&&k| k).count();
    }

    /// Restore `c_j · δ_k = [j = k]` by recombining the directions.
    fn normalize(&mut self, d: usize) -> Option<()> {
        let p = self.n;
        // Entry (j, k) is δ_j · c_k, so that rows of its inverse recombine the directions.
        let gram = matmul_t(&self.directions, &self.covectors, p, d, p);
        self.directions = matmul(&inverse(gram, p)?, &self.directions, p, p, d);
        Some(())
    }

    /// Covectors (rows) that vanish on all children, and directions dual to them.
    fn drivers(&self, d: usize) -> (Vec<f64>, Vec<f64>) {
        let (p, q) = (self.n, d - self.n);
        let mut unit = self.directions.clone();
        for row in unit.chunks_exact_mut(d) {
            let norm = simd::dot(row, row).sqrt();
            row.iter_mut().for_each(|v| *v /= norm);
        }
        let mut gram = vec![0.0; d * d];
        for row in unit.chunks_exact(d) {
            for (i, &v) in row.iter().enumerate() {
                simd::axpy(&mut gram[i * d..(i + 1) * d], v, row);
            }
        }
        let covectors = eigenvectors(&gram, d).1[p * d..].to_vec();
        // (I - Σ δ_j c_jᵀ) f_k leaves every child in place and moves driver k alone.
        let mut directions = covectors.clone();
        let mixed = matmul_t(&covectors, &self.covectors, q, d, p);
        for (k, row) in directions.chunks_exact_mut(d).enumerate() {
            for j in 0..p {
                simd::axpy(row, -mixed[k * p + j], &self.directions[j * d..(j + 1) * d]);
            }
        }
        (covectors, directions)
    }
}

/// The search works in coordinates `z = (x - mean) / sd` of the draws.
struct Search<'a> {
    d: usize,
    mean: Vec<f64>,
    sd: Vec<f64>,
    /// Disjoint sets of points.
    hessian_at: Vec<Vec<f64>>,
    probe_at: Vec<Vec<f64>>,
    target: &'a GradFn<'a>,
}

impl<'a> Search<'a> {
    #[allow(clippy::cast_precision_loss)]
    fn new(points: &[Vec<f64>], target: &'a GradFn<'a>) -> Option<Self> {
        let d = points.first()?.len();
        // Rejected transitions repeat a point.
        let mut distinct: Vec<&Vec<f64>> = Vec::with_capacity(points.len());
        for x in points {
            if x.iter().all(|v| v.is_finite()) && distinct.last() != Some(&x) {
                distinct.push(x);
            }
        }
        let wanted = HESSIAN_POINTS + PROBE_POINTS;
        if d < 3 || distinct.len() < wanted {
            return None;
        }
        let n = distinct.len() as f64;
        let mut mean = vec![0.0; d];
        for x in &distinct {
            simd::axpy(&mut mean, 1.0 / n, x);
        }
        let mut sd = vec![0.0; d];
        for x in &distinct {
            for i in 0..d {
                sd[i] += (x[i] - mean[i]).powi(2) / n;
            }
        }
        sd.iter_mut().for_each(|v| *v = v.sqrt());
        if !sd.iter().all(|&v| v.is_finite() && v > 0.0) {
            return None;
        }
        let mut hessian_at = Vec::with_capacity(HESSIAN_POINTS);
        let mut probe_at = Vec::with_capacity(PROBE_POINTS);
        for k in 0..wanted {
            let x = distinct[k * distinct.len() / wanted];
            let z = (0..d).map(|i| (x[i] - mean[i]) / sd[i]).collect();
            // Spread both sets evenly over all chains.
            if (k + 1) * HESSIAN_POINTS / wanted > k * HESSIAN_POINTS / wanted {
                hessian_at.push(z);
            } else {
                probe_at.push(z);
            }
        }
        // Consecutive points come from the same chain; the screen needs distant ones.
        let stride = HESSIAN_POINTS / SCREEN_POINTS;
        let hessian_at = (0..HESSIAN_POINTS)
            .map(|k| {
                std::mem::take(&mut hessian_at[k % SCREEN_POINTS * stride + k / SCREEN_POINTS])
            })
            .collect();
        Some(Self {
            d,
            mean,
            sd,
            hessian_at,
            probe_at,
            target,
        })
    }

    /// The point `z` in the coordinates of the target.
    fn unscaled(&self, z: &[f64]) -> Vec<f64> {
        (0..self.d)
            .map(|i| self.mean[i] + self.sd[i] * z[i])
            .collect()
    }

    fn grad(&self, z: &[f64]) -> Option<Vec<f64>> {
        let mut g = (self.target)(&self.unscaled(z))?;
        g.iter_mut().zip(&self.sd).for_each(|(g, s)| *g *= s);
        g.iter().all(|v| v.is_finite()).then_some(g)
    }

    #[allow(clippy::cast_precision_loss)]
    fn run(&self, known: Option<&ChildFunnels>) -> Option<ChildFunnels> {
        let d = self.d;
        let hessians = |at: &[Vec<f64>]| -> Option<Vec<Vec<f64>>> {
            par_map(at.len(), |k| neg_hessian(&at[k], &|z| self.grad(z)))
                .into_iter()
                .collect()
        };
        let (screen, rest) = self.hessian_at.split_at(SCREEN_POINTS);
        let mut hess = hessians(screen)?;
        if known.is_none() && !precision_varies(&hess, d) {
            return None;
        }
        hess.extend(hessians(rest)?);
        let mean_hess = mean_of(&hess);
        let mut children = match known {
            Some(known) => self.with_leftovers(self.standardized_children(known)?, &hess)?,
            None => find_children(&hess, &mean_hess, d)?,
        };

        // Drop candidates whose log-scale barely varies across the 24 Hessians already computed
        // before spending 40-point probe evaluations on them.
        if known.is_none() {
            let keep: Vec<bool> = par_map(children.n, |j| {
                let dir = &children.directions[j * d..(j + 1) * d];
                let mut log_scale = Vec::with_capacity(hess.len());
                for h in &hess {
                    let w = quad_form(h, dir);
                    if !w.is_finite() || w <= 0.0 {
                        return false;
                    }
                    log_scale.push(0.5 * w.ln());
                }
                sd_of(&log_scale) > HESS_PREFILTER_SD
            });
            if keep.iter().any(|&k| !k) {
                children.retain(&keep, d);
                if children.n == 0 || children.n >= d {
                    return None;
                }
                children.normalize(d)?;
            }
        }

        let mut step: Vec<f64> = (0..children.n)
            .map(|j| {
                let dir = &children.directions[j * d..(j + 1) * d];
                median_or_worst(hess.iter().map(|h| quad_form(h, dir)))
            })
            .collect();
        let mut probes = Vec::new();
        let mut error = f64::INFINITY;
        for round in 0..MAX_ROUNDS {
            if round == 0 && known.is_none() && children.n > 8 {
                probes = self.probe_screened(&mut children, &mut step)?;
            } else {
                probes = self.probe(&children, &step)?;
            }
            for gate in [is_funnel_child, is_no_mixture] {
                let keep = gate(&probes, &children, d);
                retain(&mut children, &mut probes, &keep, d)?;
            }
            self.refine(&mut children, &probes)?;
            let scales = self.fit_scales(&children, &probes, &[]);
            let fits = self.check(&children, &scales, &hess);
            let last = std::mem::replace(&mut error, median_or_worst(fits.iter().map(|f| f.1)));
            if round == 0 && known.is_none() {
                // Exact upper bound on `k * median(S)^2` over all non-empty subsets `S` of
                // `children`. Since `v06_child_funnels_worthwhile` requires `>= 1.0`, any
                // candidate set below `0.5` cannot repay further rounds or neck probes.
                let mut sds: Vec<f64> = fits
                    .iter()
                    .map(|f| f.0)
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .collect();
                sds.sort_by(|a, b| b.total_cmp(a));
                let max_subset_score = (1..=sds.len())
                    .map(|k| (k as f64) * sds[(k - 1) / 2].powi(2))
                    .fold(0.0_f64, f64::max);
                if max_subset_score < 0.5 {
                    return None;
                }
            }
            if round > 0 {
                // What a child without a scale law leaks into the others would spoil them too.
                let keep: Vec<bool> = (fits.iter())
                    .map(|f| f.1 < (0.5 * f.0).max(OUTLIER * error))
                    .collect();
                retain(&mut children, &mut probes, &keep, d)?;
            }
            step = (0..children.n)
                .map(|j| median_or_worst(probes.iter().map(|p| p.precision[j])))
                .collect();
            if error < GOOD_FIT || (round > 0 && error > 0.7 * last) {
                break;
            }
        }
        let scales = self.fit_scales(&children, &probes, &[]);
        let necks = self.probe_necks(&mut children, &probes, &scales)?;
        let scales = self.fit_scales(&children, &probes, &necks);
        self.build(&children, scales, &hess)
    }

    /// Spread of the log-scale of each child at the points of the Hessians, which no fit has
    /// seen, before and after.
    fn check(&self, children: &Children, scales: &Scales, hess: &[Vec<f64>]) -> Vec<(f64, f64)> {
        let (d, q) = (self.d, self.d - children.n);
        let t: Vec<Vec<f64>> = (self.hessian_at.iter())
            .map(|z| linalg::matvec(&scales.driver_cov, q, d, z))
            .collect();
        par_map(children.n, |j| {
            let dir = &children.directions[j * d..(j + 1) * d];
            let seen: Vec<f64> = (hess.iter())
                .map(|h| -0.5 * quad_form(h, dir).max(1e-300).ln())
                .collect();
            let error: Vec<f64> = (seen.iter().zip(&t))
                .map(|(s, t)| s - scales.fits[j].0.log_scale(t))
                .collect();
            (sd_of(&seen), rms(&error))
        })
    }

    /// The children of `known` in the coordinates of the search.
    fn standardized_children(&self, known: &ChildFunnels) -> Option<Children> {
        let (d, n) = (self.d, known.n_children);
        let mut covectors = known.covectors[..n * d].to_vec();
        for row in covectors.chunks_exact_mut(d) {
            row.iter_mut().zip(&self.sd).for_each(|(v, s)| *v *= s);
            let norm = simd::dot(row, row).sqrt();
            row.iter_mut().for_each(|v| *v /= norm);
        }
        let mut directions = known.directions[..n * d].to_vec();
        for row in directions.chunks_exact_mut(d) {
            row.iter_mut().zip(&self.sd).for_each(|(v, s)| *v /= s);
        }
        let mut children = Children {
            n,
            covectors,
            directions,
        };
        children.normalize(d)?;
        Some(children)
    }

    /// Add the children that show only now, among the directions so far taken for drivers.
    fn with_leftovers(&self, mut children: Children, hess: &[Vec<f64>]) -> Option<Children> {
        let (d, q) = (self.d, self.d - children.n);
        if q < 3 {
            return Some(children);
        }
        let (cov, dir) = children.drivers(d);
        let among: Vec<Vec<f64>> = par_map(hess.len(), |i| {
            matmul_t(&matmul(&dir, &hess[i], q, d, d), &dir, q, d, q)
        });
        if let Some(mut new) = find_children(&among, &mean_of(&among), q) {
            // Unlike in the first search, there is a good set of children to spoil.
            new.retain(&is_clean(&among, &new, q), q);
            children.n += new.n;
            (children.covectors).extend(matmul(&new.covectors, &cov, new.n, q, d));
            (children.directions).extend(matmul(&new.directions, &dir, new.n, q, d));
            children.normalize(d)?;
        }
        Some(children)
    }

    /// Probe all children at `indices` of `self.probe_at`, with steps of about one conditional sd.
    fn probe_indices(
        &self,
        children: &Children,
        precision: &[f64],
        indices: &[usize],
    ) -> Option<Vec<Probe>> {
        let (d, p) = (self.d, children.n);
        par_map(indices.len(), |idx| {
            let z = &self.probe_at[indices[idx]];
            let grad = self.grad(z)?;
            let mut out = Probe {
                precision: vec![0.0; p],
                curvature: vec![0.0; p * d],
                dlog_precision: vec![0.0; p * d],
                grad,
            };
            for j in 0..p {
                let dir = &children.directions[j * d..(j + 1) * d];
                let h = precision[j].abs().max(1e-12).sqrt().recip();
                let line = self.probe_line(z, &out.grad, dir, h)?;
                out.precision[j] = line.precision;
                out.curvature[j * d..(j + 1) * d].copy_from_slice(&line.curvature);
                out.dlog_precision[j * d..(j + 1) * d].copy_from_slice(&line.dlog_precision);
            }
            Some(out)
        })
        .into_iter()
        .collect()
    }

    /// Probe all children at all probe points, with steps of about one conditional sd.
    fn probe(&self, children: &Children, precision: &[f64]) -> Option<Vec<Probe>> {
        let all: Vec<usize> = (0..self.probe_at.len()).collect();
        self.probe_indices(children, precision, &all)
    }

    /// Two-stage round-0 probe: evaluate [`SCREEN_PROBE_POINTS`] evenly spaced points first,
    /// prune directions that clearly fail Gaussianity or scale variation (with generous margins
    /// around [`MIN_LOG_SCALE_SD`] and [`MAX_SKEW`]), then complete the remaining probe points
    /// only for the surviving directions and return all [`PROBE_POINTS`] in original order.
    fn probe_screened(
        &self,
        children: &mut Children,
        precision: &mut Vec<f64>,
    ) -> Option<Vec<Probe>> {
        let n_pts = self.probe_at.len();
        let d = self.d;
        let mut is_screen = vec![false; n_pts];
        let mut screen_idx = Vec::with_capacity(SCREEN_PROBE_POINTS);
        for k in 0..SCREEN_PROBE_POINTS {
            let idx = k * n_pts / SCREEN_PROBE_POINTS;
            is_screen[idx] = true;
            screen_idx.push(idx);
        }
        let rest_idx: Vec<usize> = (0..n_pts).filter(|&i| !is_screen[i]).collect();

        let mut screen_probes = self.probe_indices(children, precision, &screen_idx)?;
        let keep: Vec<bool> = (0..children.n)
            .map(|j| {
                let w: Vec<f64> = screen_probes.iter().map(|b| b.precision[j]).collect();
                if !w.iter().all(|&w| w.is_finite() && w > 0.0) {
                    return false;
                }
                let log_scale: Vec<f64> = w.iter().map(|w| 0.5 * w.ln()).collect();
                let skew: Vec<f64> = screen_probes
                    .iter()
                    .zip(&w)
                    .map(|(b, w)| {
                        let dir = &children.directions[j * d..(j + 1) * d];
                        (simd::dot(&b.dlog_precision[j * d..(j + 1) * d], dir) / w.sqrt()).abs()
                    })
                    .collect();
                sd_of(&log_scale) > 0.65 * MIN_LOG_SCALE_SD
                    && median_or_worst(skew) < 1.2 * MAX_SKEW
            })
            .collect();
        if keep.iter().any(|&k| !k) {
            retain(children, &mut screen_probes, &keep, d)?;
            *precision = precision
                .iter()
                .zip(&keep)
                .filter_map(|(&p, &k)| k.then_some(p))
                .collect();
        }

        let rest_probes = self.probe_indices(children, precision, &rest_idx)?;
        let mut slots: Vec<Option<Probe>> = (0..n_pts).map(|_| None).collect();
        for (idx, p) in screen_idx.into_iter().zip(screen_probes) {
            slots[idx] = Some(p);
        }
        for (idx, p) in rest_idx.into_iter().zip(rest_probes) {
            slots[idx] = Some(p);
        }
        slots.into_iter().collect()
    }

    /// What the gradients at `z ± h dir` say about the child that `dir` moves.
    fn probe_line(&self, z: &[f64], grad: &[f64], dir: &[f64], h: f64) -> Option<Line> {
        let mut at = z.to_vec();
        simd::axpy(&mut at, h, dir);
        let above = self.grad(&at)?;
        simd::axpy(&mut at, -2.0 * h, dir);
        let below = self.grad(&at)?;
        let curvature: Vec<f64> = (above.iter().zip(&below))
            .map(|(a, b)| (b - a) / (2.0 * h))
            .collect();
        let precision = simd::dot(&curvature, dir);
        let dlog_precision = (0..self.d)
            .map(|k| (2.0 * grad[k] - above[k] - below[k]) / (h * h * precision))
            .collect();
        Some(Line {
            precision,
            curvature,
            dlog_precision,
        })
    }

    /// One step towards the true children: separate them from each other and from the drivers.
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    fn refine(&self, children: &mut Children, probes: &[Probe]) -> Option<()> {
        let (d, p) = (self.d, children.n);
        let q = d - p;
        let n = probes.len();
        let (driver_cov, driver_dir) = children.drivers(d);

        // Precision between estimated children j and k: κ + w_j E_jk + w_k E_kj, to first order.
        let between: Vec<Vec<f64>> = probes
            .iter()
            .map(|b| matmul_t(&b.curvature, &children.directions, p, d, p))
            .collect();
        let leaks = par_map(p, |j| {
            let mut row = vec![(0.0, 0.0); p];
            for (k, out) in row.iter_mut().enumerate().skip(j + 1) {
                let mut rows = [[0.0; 3]; PROBE_POINTS];
                let mut rhs = [0.0; PROBE_POINTS];
                for (i, b) in probes.iter().enumerate() {
                    let (rj, rk) = (b.precision[j].sqrt(), b.precision[k].sqrt());
                    rows[i] = [rj / rk, rk / rj, 1.0 / (rj * rk)];
                    rhs[i] = 0.5 * (between[i][j * p + k] + between[i][k * p + j]) / (rj * rk);
                }
                let scale = (rows.iter().map(|r| r[2] * r[2]).sum::<f64>() / n as f64).sqrt();
                rows.iter_mut().for_each(|r| r[2] /= scale);
                let e = least_squares(&rows, &rhs, 1e-2 * n as f64);
                *out = (e[0], e[1]);
            }
            row
        });
        let mut mix = vec![0.0; p * p];
        for j in 0..p {
            for k in j + 1..p {
                (mix[j * p + k], mix[k * p + j]) = leaks[j][k];
            }
        }
        // (curvature + score · ∇ln w) / w in the drivers, as w grows: the center's drift.
        let drift = par_map(p, |j| {
            let largest = (probes.iter().map(|b| b.precision[j].recip())).fold(0.0, f64::max);
            let (mut s, mut su, mut suu) = (0.0, 0.0, 0.0);
            let (mut sv, mut suv) = (vec![0.0; q], vec![0.0; q]);
            for b in probes {
                let w = b.precision[j];
                let u = w.recip() / largest;
                let weight = (u + 1e-3).powi(-2);
                let score = simd::dot(&b.grad, &children.directions[j * d..(j + 1) * d]);
                let mut v = b.curvature[j * d..(j + 1) * d].to_vec();
                simd::axpy(&mut v, score, &b.dlog_precision[j * d..(j + 1) * d]);
                let v = linalg::matvec(&driver_dir, q, d, &v);
                s += weight;
                su += weight * u;
                suu += weight * u * u;
                simd::axpy(&mut sv, weight / w, &v);
                simd::axpy(&mut suv, weight * u / w, &v);
            }
            suu *= 1.0 + 1e-9;
            let det = s * suu - su * su;
            (0..q)
                .map(|k| (suu * sv[k] - su * suv[k]) / det)
                .collect::<Vec<f64>>()
        });
        let old = children.covectors.clone();
        for j in 0..p {
            let row = &mut children.covectors[j * d..(j + 1) * d];
            for k in 0..p {
                simd::axpy(row, mix[j * p + k], &old[k * d..(k + 1) * d]);
            }
            for k in 0..q {
                simd::axpy(row, drift[j][k], &driver_cov[k * d..(k + 1) * d]);
            }
        }
        children.normalize(d)?;

        // Moving child k must leave all precisions unchanged. What it changes is explained by a
        // share of the drivers in its direction, which is removed.
        let (driver_cov, mut driver_dir) = children.drivers(d);
        for k in 0..q {
            let cov = &driver_cov[k * d..(k + 1) * d];
            let mean = self.probe_at.iter().map(|z| simd::dot(cov, z)).sum::<f64>() / n as f64;
            let var = (self.probe_at.iter())
                .map(|z| (simd::dot(cov, z) - mean).powi(2))
                .sum::<f64>()
                / n as f64;
            let sd = var.sqrt();
            driver_dir[k * d..(k + 1) * d]
                .iter_mut()
                .for_each(|v| *v *= sd);
        }
        let scale: Vec<f64> = (0..p)
            .map(|j| {
                median_or_worst(probes.iter().map(|b| b.precision[j]))
                    .sqrt()
                    .recip()
            })
            .collect();
        // Derivatives of all ln w_j (rows, point by point) along the drivers and along the children.
        let along: Vec<(Vec<f64>, Vec<f64>)> = par_map(n, |i| {
            let g = &probes[i].dlog_precision;
            let mut c = matmul_t(g, &children.directions, p, d, p);
            for row in c.chunks_exact_mut(p) {
                row.iter_mut().zip(&scale).for_each(|(v, s)| *v *= s);
            }
            (matmul_t(g, &driver_dir, p, d, q), c)
        });
        let mut normal = vec![0.0; q * q];
        let mut rhs = vec![0.0; p * q];
        for (t, c) in &along {
            for j in 0..p {
                let row = &t[j * q..(j + 1) * q];
                for (a, &v) in row.iter().enumerate() {
                    simd::axpy(&mut normal[a * q..(a + 1) * q], v, row);
                }
                for k in 0..p {
                    simd::axpy(&mut rhs[k * q..(k + 1) * q], c[j * p + k], row);
                }
            }
        }
        for a in 0..q {
            normal[a * q + a] += DUAL_RIDGE;
        }
        let shares: Option<Vec<Vec<f64>>> = par_map(p, |k| {
            // Its own precision shows the share of child k three times: 3² = 1 + 8, 3 = 1 + 2.
            let mut a = normal.clone();
            let mut b = rhs[k * q..(k + 1) * q].to_vec();
            for (t, c) in &along {
                let row = &t[k * q..(k + 1) * q];
                for (r, &v) in row.iter().enumerate() {
                    simd::axpy(&mut a[r * q..(r + 1) * q], 8.0 * v, row);
                }
                simd::axpy(&mut b, 2.0 * c[k * p + k], row);
            }
            numenomics_ir::linalg::cholesky_f64(&mut a, q).ok()?;
            linalg::chol_solve_in_place(&a, q, &mut b);
            Some(b)
        })
        .into_iter()
        .collect();
        for (k, share) in shares?.iter().enumerate() {
            let row = &mut children.directions[k * d..(k + 1) * d];
            for (a, &v) in share.iter().enumerate() {
                simd::axpy(row, -v / scale[k], &driver_dir[a * d..(a + 1) * d]);
            }
        }
        children.normalize(d)
    }

    /// Probe every child where it is much narrower than at any draw, and replace its covector by
    /// what such probes see: its error is inversely proportional to the precision. Without that, a
    /// chain that enters the neck finds that a little of a wide coordinate is still mixed in.
    #[allow(clippy::cast_precision_loss)]
    fn probe_necks(
        &self,
        children: &mut Children,
        probes: &[Probe],
        scales: &Scales,
    ) -> Option<Vec<Vec<Neck>>> {
        let (d, q) = (self.d, self.d - children.n);
        // Moves of the drivers that narrow one child and leave the others alone, if there are any.
        let p = children.n;
        let slopes: Vec<f64> = (scales.fits.iter())
            .flat_map(|f| f.0.slope.iter().copied())
            .collect();
        let mut gram = matmul_t(&slopes, &slopes, p, q, p);
        let ridge = 1e-3 * (0..p).map(|j| gram[j * p + j]).sum::<f64>() / p as f64;
        (0..p).for_each(|j| gram[j * p + j] += ridge);
        let moves = matmul(&inverse(gram, p)?, &slopes, p, p, q);
        let necks: Vec<Vec<Neck>> = par_map(p, |j| {
            let along = &moves[j * q..(j + 1) * q];
            let dir = &children.directions[j * d..(j + 1) * d];
            let cov = &children.covectors[j * d..(j + 1) * d];
            let (fit, center) = &scales.fits[j];
            let gain = simd::dot(&fit.slope, along);
            // Another child has the same slope, or this one has none.
            if gain < 0.1 {
                return Vec::new();
            }
            let narrowest = (probes.iter().map(|b| b.precision[j].ln())).fold(f64::MIN, f64::max);
            (0..NECK_DEPTHS.len())
                .filter_map(|m| {
                    let from = &self.probe_at[(j + m * probes.len() / 3) % probes.len()];
                    let t = linalg::matvec(&scales.driver_cov, q, d, from);
                    let now = fit.intercept + simd::dot(&fit.slope, &t);
                    let depth = narrowest + NECK_DEPTHS[m];
                    let by = (depth - now) / gain;
                    let mut z = from.clone();
                    for (k, a) in along.iter().enumerate() {
                        simd::axpy(&mut z, by * a, &scales.driver_dir[k * d..(k + 1) * d]);
                    }
                    let off = center - simd::dot(cov, &z);
                    simd::axpy(&mut z, off, dir);
                    let mut grad = self.grad(&z)?;
                    let mut line = self.probe_line(&z, &grad, dir, (-0.5 * depth).exp())?;
                    if line.precision.ln() <= narrowest {
                        return None;
                    }
                    // Exactly at the center, the force of the drivers drops out of the covector.
                    simd::axpy(&mut z, simd::dot(&grad, dir) / line.precision, dir);
                    grad = self.grad(&z)?;
                    line = self.probe_line(&z, &grad, dir, line.precision.sqrt().recip())?;
                    (line.precision.ln() > narrowest).then(|| Neck {
                        score: simd::dot(&grad, dir),
                        at: z,
                        line,
                    })
                })
                .collect()
        });
        for (j, found) in necks.iter().enumerate() {
            let Some(deepest) =
                (found.iter()).max_by(|a, b| a.line.precision.total_cmp(&b.line.precision))
            else {
                continue;
            };
            let row = &mut children.covectors[j * d..(j + 1) * d];
            row.copy_from_slice(&deepest.line.curvature);
            simd::axpy(row, deepest.score, &deepest.line.dlog_precision);
            row.iter_mut().for_each(|v| *v /= deepest.line.precision);
        }
        children.normalize(d)?;
        Some(necks)
    }

    /// Choose coordinates of the drivers and fit scale and center of each child in them.
    #[allow(clippy::cast_precision_loss)]
    fn fit_scales(&self, children: &Children, probes: &[Probe], necks: &[Vec<Neck>]) -> Scales {
        let d = self.d;
        let (p, q) = (children.n, d - children.n);
        let (mut driver_cov, mut driver_dir) = children.drivers(d);
        for k in 0..q {
            let cov = &mut driver_cov[k * d..(k + 1) * d];
            let var = (self.hessian_at.iter())
                .map(|z| simd::dot(cov, z).powi(2))
                .sum::<f64>()
                / self.hessian_at.len() as f64;
            let sd = var.sqrt().max(1e-300);
            cov.iter_mut().for_each(|v| *v /= sd);
            driver_dir[k * d..(k + 1) * d]
                .iter_mut()
                .for_each(|v| *v *= sd);
        }
        let fits = par_map(p, |j| {
            let dir = &children.directions[j * d..(j + 1) * d];
            let cov = &children.covectors[j * d..(j + 1) * d];
            // Point, precision, its derivative and the score of the child.
            let near = probes.iter().zip(&self.probe_at).map(|(b, z)| {
                let dlog = &b.dlog_precision[j * d..(j + 1) * d];
                (z, b.precision[j], dlog, simd::dot(&b.grad, dir))
            });
            let deep = (necks.get(j).into_iter().flatten()).map(|n| {
                (
                    &n.at,
                    n.line.precision,
                    n.line.dlog_precision.as_slice(),
                    n.score,
                )
            });
            let seen: Vec<_> = near.chain(deep).collect();
            let log_w: Vec<f64> = seen.iter().map(|s| s.1.ln()).collect();
            let slopes: Vec<Vec<f64>> = (seen.iter())
                .map(|s| linalg::matvec(&driver_dir, q, d, s.2))
                .collect();
            let t: Vec<Vec<f64>> = (seen.iter())
                .map(|s| linalg::matvec(&driver_cov, q, d, s.0))
                .collect();
            // Regress w s + score on w: the slope is the center where the prior is tight.
            let rows: Vec<[f64; 2]> = (seen.iter())
                .map(|s| [s.1.sqrt(), s.1.sqrt().recip()])
                .collect();
            let rhs: Vec<f64> = (seen.iter())
                .map(|&(z, w, _, score)| (score + w * simd::dot(cov, z)) / w.sqrt())
                .collect();
            let center = least_squares(&rows, &rhs, 0.0)[0];
            (PrecisionFit::new(&log_w, &slopes, &t), center)
        });
        Scales {
            driver_cov,
            driver_dir,
            fits,
        }
    }

    /// Standardize the coordinates and check the result.
    fn build(
        &self,
        children: &Children,
        scales: Scales,
        hess: &[Vec<f64>],
    ) -> Option<ChildFunnels> {
        let (d, p) = (self.d, children.n);
        let q = d - p;
        let spreads = self.check(children, &scales, hess);
        let spread_before = median_or_worst(spreads.iter().map(|s| s.0));
        let spread_after = median_or_worst(spreads.iter().map(|s| s.1));
        if !spread_after.is_finite()
            || v06_child_funnels_admit(
                p as u64,
                d as u64,
                thousandths(spread_before),
                thousandths(spread_after),
            ) == 0
        {
            return None;
        }

        let mut out = ChildFunnels {
            dim: d,
            n_children: p,
            offset: vec![0.0; d],
            directions: [children.directions.as_slice(), &scales.driver_dir].concat(),
            covectors: [children.covectors.as_slice(), &scales.driver_cov].concat(),
            floor: Vec::with_capacity(p),
            intercept: Vec::with_capacity(p),
            slopes: Vec::with_capacity(p * q),
            spread_before,
            spread_after,
        };
        for (j, ((fit, center), (before, after))) in
            scales.fits.into_iter().zip(spreads).enumerate()
        {
            simd::axpy(
                &mut out.offset,
                center,
                &children.directions[j * d..(j + 1) * d],
            );
            // A child whose own fit fails keeps a constant scale.
            let holds = after < before;
            out.floor.push(if holds { fit.floor } else { fit.typical });
            out.intercept.push(if holds {
                fit.intercept
            } else {
                fit.typical - 50.0
            });
            out.slopes
                .extend(fit.slope.iter().map(|b| if holds { *b } else { 0.0 }));
        }
        self.standardize(&mut out, hess)?;

        // Back to the coordinates of the target.
        for row in out.directions.chunks_exact_mut(d) {
            row.iter_mut().zip(&self.sd).for_each(|(v, s)| *v *= s);
        }
        for row in out.covectors.chunks_exact_mut(d) {
            row.iter_mut().zip(&self.sd).for_each(|(v, s)| *v /= s);
        }
        for i in 0..d {
            out.offset[i] = self.mean[i] + self.sd[i] * out.offset[i];
        }
        let holds = self.hessian_at.iter().all(|z| {
            let x = self.unscaled(z);
            let mut back = vec![0.0; d];
            let log_det = out.forward_into(&out.inverse(&x), &mut back);
            log_det.is_finite() && (0..d).all(|i| (back[i] - x[i]).abs() <= 1e-6 * self.sd[i])
        });
        holds.then_some(out)
    }

    /// Rescale the children and recombine the drivers so that the mean Hessian of the transported
    /// density is the identity in either block. Costs no evaluations: around each point whose
    /// Hessian is known, the density is replaced by its second-order expansion.
    fn standardize(&self, out: &mut ChildFunnels, hess: &[Vec<f64>]) -> Option<()> {
        let (d, p) = (self.d, out.n_children);
        let q = d - p;
        let blocks: Option<Vec<(Vec<f64>, Vec<f64>)>> = par_map(hess.len(), |i| {
            let z = &self.hessian_at[i];
            let grad = self.grad(z)?;
            let u = out.inverse(z);
            let (y, t) = u.split_at(p);
            // Rows: derivative of z in each driver.
            let mut jac = out.directions[p * d..].to_vec();
            let mut yy = vec![0.0; p];
            let mut bend = vec![0.0; q * q];
            for j in 0..p {
                let dir = &out.directions[j * d..(j + 1) * d];
                let slope = out.slope(j);
                let (phi, share) = out.log_scale(j, t);
                let scale = phi.exp();
                yy[j] = scale * scale * quad_form(&hess[i], dir);
                let second = -0.5 * share * (1.0 - share);
                let force = simd::dot(&grad, dir) * scale * y[j];
                let c = force * (0.25 * share * share + second) + second;
                for (k, &b) in slope.iter().enumerate() {
                    if b != 0.0 {
                        let row = &mut jac[k * d..(k + 1) * d];
                        simd::axpy(row, -0.5 * share * b * scale * y[j], dir);
                        simd::axpy(&mut bend[k * q..(k + 1) * q], c * b, slope);
                    }
                }
            }
            let hj = matmul(&jac, &hess[i], q, d, d);
            let mut tt = matmul_t(&hj, &jac, q, d, q);
            simd::axpy(&mut tt, -1.0, &bend);
            Some((yy, tt))
        })
        .into_iter()
        .collect();
        let blocks = blocks?;
        let yy = mean_of(&blocks.iter().map(|b| b.0.clone()).collect::<Vec<_>>());
        let tt = mean_of(&blocks.iter().map(|b| b.1.clone()).collect::<Vec<_>>());
        if !yy.iter().chain(&tt).all(|v| v.is_finite()) {
            return None;
        }
        for j in 0..p {
            // Dividing a scale by r adds 2 ln r to both parts of the log-precision.
            let shift = yy[j].clamp(1e-2, 1e2).ln();
            out.floor[j] += shift;
            out.intercept[j] += shift;
        }
        let (vals, vecs) = eigenvectors(&tt, q);
        let mut to_new = vecs.clone();
        let mut from_new = vecs;
        for (k, v) in vals.iter().enumerate() {
            let r = v.abs().max(0.1).sqrt();
            to_new[k * q..(k + 1) * q].iter_mut().for_each(|a| *a *= r);
            from_new[k * q..(k + 1) * q]
                .iter_mut()
                .for_each(|a| *a /= r);
        }
        let covectors = matmul(&to_new, &out.covectors[p * d..], q, q, d);
        let directions = matmul(&from_new, &out.directions[p * d..], q, q, d);
        out.slopes = matmul_t(&out.slopes, &from_new, p, q, q);
        out.covectors[p * d..].copy_from_slice(&covectors);
        out.directions[p * d..].copy_from_slice(&directions);
        Some(())
    }
}

/// Drop children everywhere. `None` if that leaves none, or no drivers.
fn retain(children: &mut Children, probes: &mut [Probe], keep: &[bool], d: usize) -> Option<()> {
    children.retain(keep, d);
    probes.iter_mut().for_each(|b| b.retain(keep, d));
    (0 < children.n && children.n < d).then_some(())
}

impl Probe {
    fn retain(&mut self, keep: &[bool], d: usize) {
        self.precision = select_rows(&self.precision, 1, keep);
        self.curvature = select_rows(&self.curvature, d, keep);
        self.dlog_precision = select_rows(&self.dlog_precision, d, keep);
    }
}

/// Minus the Hessian at `z` by central differences of `grad`, in coordinates of unit scale.
fn neg_hessian(z: &[f64], grad: &impl Fn(&[f64]) -> Option<Vec<f64>>) -> Option<Vec<f64>> {
    const H: f64 = 1e-4;
    let d = z.len();
    let mut h = vec![0.0; d * d];
    let mut at = z.to_vec();
    for i in 0..d {
        at[i] = z[i] + H;
        let above = grad(&at)?;
        at[i] = z[i] - H;
        let below = grad(&at)?;
        at[i] = z[i];
        for j in 0..d {
            let v = (below[j] - above[j]) / (4.0 * H);
            h[i * d + j] += v;
            h[j * d + i] += v;
        }
    }
    Some(h)
}

/// Whether any direction is at least twice as stiff at one point as on average.
fn precision_varies(hess: &[Vec<f64>], d: usize) -> bool {
    let mean = mean_of(hess);
    let (vals, vecs) = eigenvectors(&mean, d);
    let largest = vals[0];
    if !(largest.is_finite() && largest > 0.0) {
        return false;
    }
    let mut whiten = vecs;
    for (row, v) in whiten.chunks_exact_mut(d).zip(&vals) {
        let r = v.abs().max(1e-10 * largest).sqrt();
        row.iter_mut().for_each(|a| *a /= r);
    }
    hess.iter().any(|h| {
        let wh = matmul(&whiten, h, d, d, d);
        let w_h_wt = matmul_t_sym(&wh, &whiten, d, d);
        linalg::sym_eigvals(&w_h_wt, d)
            .into_iter()
            .fold(f64::NEG_INFINITY, f64::max)
            > 2.0
    })
}

/// Which children have a scale that varies, and a density that is Gaussian given the drivers.
fn is_funnel_child(probes: &[Probe], children: &Children, d: usize) -> Vec<bool> {
    (0..children.n)
        .map(|j| {
            let w: Vec<f64> = probes.iter().map(|b| b.precision[j]).collect();
            if !w.iter().all(|&w| w.is_finite() && w > 0.0) {
                return false;
            }
            let log_scale: Vec<f64> = w.iter().map(|w| 0.5 * w.ln()).collect();
            let skew: Vec<f64> = (probes.iter().zip(&w))
                .map(|(b, w)| {
                    let dir = &children.directions[j * d..(j + 1) * d];
                    (simd::dot(&b.dlog_precision[j * d..(j + 1) * d], dir) / w.sqrt()).abs()
                })
                .collect();
            sd_of(&log_scale) > MIN_LOG_SCALE_SD && median_or_worst(skew) < MAX_SKEW
        })
        .collect()
}

/// Which children are not (nearly) a mixture of others. The refinement can remove small shares of
/// other children, but turns a mixture into a copy of one of them.
#[allow(clippy::cast_precision_loss)]
fn is_no_mixture(probes: &[Probe], children: &Children, d: usize) -> Vec<bool> {
    let p = children.n;
    drop_mixtures(
        mean_of(&par_map(probes.len(), |i| {
            let b = &probes[i];
            let between = matmul_t(&b.curvature, &children.directions, p, d, p);
            coupling(between, &b.precision)
        })),
        p,
        MAX_COUPLING,
    )
}

/// Squared correlation of every two children given everything else, from their joint precision.
fn coupling(mut between: Vec<f64>, precision: &[f64]) -> Vec<f64> {
    let p = precision.len();
    for j in 0..p {
        for k in 0..p {
            let v = &mut between[j * p + k];
            *v = if j == k {
                0.0
            } else {
                v.powi(2) / (precision[j] * precision[k])
            };
        }
    }
    between
}

/// Drop the child most coupled to others until no two are coupled strongly.
fn drop_mixtures(mut coupling: Vec<f64>, p: usize, most: f64) -> Vec<bool> {
    let mut keep = vec![true; p];
    loop {
        let largest = |j: usize| {
            coupling[j * p..(j + 1) * p]
                .iter()
                .copied()
                .fold(0.0, f64::max)
        };
        let total = |j: usize| coupling[j * p..(j + 1) * p].iter().sum::<f64>();
        let Some(worst) = (0..p)
            .filter(|&j| largest(j) > most)
            .max_by(|&a, &b| total(a).total_cmp(&total(b)))
        else {
            return keep;
        };
        keep[worst] = false;
        for k in 0..p {
            coupling[worst * p + k] = 0.0;
            coupling[k * p + worst] = 0.0;
        }
    }
}

/// The children in the stiff subspace.
///
/// They end where the spectrum falls steeply, but so does the spectrum where one child is much
/// narrower than the rest, or the coordinates are badly mixed. Of the steepest falls this takes
/// the one with the most children that vary and are no mixtures. The spectrum is that of the
/// geometric mean, because one point at which one child is extremely narrow would dominate the
/// arithmetic mean.
fn find_children(hess: &[Vec<f64>], mean: &[f64], d: usize) -> Option<Children> {
    let logs = par_map(hess.len(), |i| log_abs(&hess[i], d));
    let mut log_vals = linalg::sym_eigvals(&mean_of(&logs), d);
    log_vals.sort_by(|a, b| b.total_cmp(a));
    let fall = |k: usize| log_vals[k - 1] - log_vals[k];
    let mut ends: Vec<usize> = (1..d.min(MAX_CHILDREN + 1)).collect();
    ends.sort_by(|&a, &b| fall(b).total_cmp(&fall(a)));
    ends.truncate(SPECTRAL_FALLS);
    let (raw_vals, raw_vecs) = linalg::sym_eig(mean, d);
    let mut order: Vec<usize> = (0..d).collect();
    order.sort_by(|&i, &j| raw_vals[j].total_cmp(&raw_vals[i]));
    let vals: Vec<f64> = order.iter().map(|&k| raw_vals[k]).collect();
    let mut vecs = Vec::with_capacity(d * d);
    for &k in &order {
        vecs.extend((0..d).map(|i| raw_vecs[i * d + k]));
    }
    let inv_mean = linalg::eig_rebuild(&raw_vals, &raw_vecs, d, |v| {
        v.abs().max(1e-10 * vals[0]).recip()
    });
    let spectrum = (vals, vecs);
    let eval_end = |p: usize| -> Option<(usize, Children)> {
        let children = common_eigenvectors(hess, &spectrum, &inv_mean, p, d)?;
        let clean = is_clean(hess, &children, d);
        Some((clean.iter().filter(|&&c| c).count(), children))
    };
    let mut best = (0, None);
    // Avoid nested Rayon contention and simultaneous multi-MB L3 cache thrashing when any
    // candidate dimension is large: let `common_eigenvectors` / `joint_diagonalize` / `is_clean`
    // parallelize cleanly across the 24 Hessians one candidate at a time.
    let results: Vec<Option<(usize, Children)>> = if ends.iter().any(|&p| p >= 64) {
        ends.iter().map(|&p| eval_end(p)).collect()
    } else {
        par_map(ends.len(), |k| eval_end(ends[k]))
    };
    for found in results.into_iter().flatten() {
        if found.0 > best.0 {
            best = (found.0, Some(found.1));
        }
    }
    best.1
}

/// Which children have a precision that varies between the Hessians and are no mixtures at all.
fn is_clean(hess: &[Vec<f64>], children: &Children, d: usize) -> Vec<bool> {
    let p = children.n;
    let seen: Vec<(Vec<f64>, Vec<f64>)> = par_map(hess.len(), |i| {
        let hd = matmul(&children.directions, &hess[i], p, d, d);
        let between = matmul_t_sym(&hd, &children.directions, p, d);
        // Where a child is no maximum, its coupling comes out infinite.
        let precision: Vec<f64> = (0..p).map(|j| between[j * p + j].max(0.0)).collect();
        (coupling(between, &precision), precision)
    });
    let mean = mean_of(&seen.iter().map(|s| s.0.clone()).collect::<Vec<_>>());
    let pure = drop_mixtures(mean, p, PURE_COUPLING);
    (0..p)
        .map(|j| {
            let log_scale: Vec<f64> = seen.iter().map(|s| 0.5 * s.1[j].ln()).collect();
            pure[j] && sd_of(&log_scale) > MIN_LOG_SCALE_SD
        })
        .collect()
}

/// Screen the `p`-dimensional stiff subspace before `O(p^3)` joint diagonalization,
/// returning `(r, V)` where `V` (`r x p`, orthonormal rows) spans every direction whose
/// whitened curvature varies across the `M` Hessians (rotation-invariant: preserves rotated
/// and anti-correlated funnel subspaces while pruning constant-curvature coordinates).
///
/// Returns `None` only when `mean(raw)` is ill-conditioned (`vals[p - 1] <= 1e-12 * vals[0]`)
/// or `p < 2`, in which case the caller falls back to the unprefiltered path.
#[allow(clippy::cast_precision_loss)]
fn prefilter_varying_subspace(
    raw: &[Vec<f64>],
    vals: &[f64],
    p: usize,
) -> Option<(usize, Vec<f64>)> {
    if p < 2 || raw.is_empty() || vals.len() < p {
        return None;
    }
    if !(vals[0].is_finite() && vals[p - 1] > 1e-12 * vals[0]) {
        return None;
    }
    let inv_sqrt: Vec<f64> = vals[..p].iter().map(|v| v.sqrt().recip()).collect();
    // Exact mean-whitened Hessians `A_i = D^{-1/2} (U H_i U^T) D^{-1/2}` satisfy `mean(A_i) = I_p`
    // with zero trace-normalization leakage from varying children into constant directions.
    let a_mats: Vec<Vec<f64>> = par_map(raw.len(), |i| {
        let src = &raw[i];
        let mut a = vec![0.0_f64; p * p];
        for r in 0..p {
            let sr = inv_sqrt[r];
            let src_row = &src[r * p..(r + 1) * p];
            let dst_row = &mut a[r * p..(r + 1) * p];
            for c in 0..p {
                dst_row[c] = src_row[c] * sr * inv_sqrt[c];
            }
        }
        a
    });
    // Rotation-invariant variation operator `S = (1/M) sum_i (A_i - I_p)^2`.
    // For any constant-curvature direction `u`, `(A_i - I_p) u = 0` so `u^T S u = 0`.
    let sq_devs: Vec<Vec<f64>> = par_map(a_mats.len(), |i| {
        let mut dev = a_mats[i].clone();
        for j in 0..p {
            dev[j * p + j] -= 1.0;
        }
        matmul_t_sym(&dev, &dev, p, p)
    });
    let s_mat = mean_of(&sq_devs);
    let (s_vals, s_vecs) = eigenvectors(&s_mat, p);
    // Conservative variance threshold `(HESS_PREFILTER_SD)^2`: corresponds to
    // `0.5 * sqrt(Var) > 0.5 * HESS_PREFILTER_SD` (2x margin below `HESS_PREFILTER_SD`, catching
    // both anti-correlated degenerate rotated pairs and indefinite points).
    let var_thresh = HESS_PREFILTER_SD * HESS_PREFILTER_SD;
    let mut keep = vec![false; p];
    let mut r = 0_usize;
    for k in 0..p {
        let sv = s_vals[k];
        let passes = if !sv.is_finite() || sv > var_thresh {
            true
        } else if sv > 1e-4 {
            let dir = &s_vecs[k * p..(k + 1) * p];
            let mut log_scale = Vec::with_capacity(a_mats.len());
            let mut non_pos = false;
            for a in &a_mats {
                let w = quad_form(a, dir);
                if !w.is_finite() || w <= 0.0 {
                    non_pos = true;
                    break;
                }
                log_scale.push(0.5 * w.ln());
            }
            non_pos || sd_of(&log_scale) > HESS_PREFILTER_SD
        } else {
            false
        };
        if passes {
            keep[k] = true;
            r += 1;
        }
    }
    let basis = select_rows(&s_vecs, p, &keep);
    Some((r, basis))
}

/// Common eigenvectors of the Hessians in the leading `p` dimensions of the spectrum of their mean.
#[allow(clippy::cast_precision_loss)]
fn common_eigenvectors(
    hess: &[Vec<f64>],
    (vals, vecs): &(Vec<f64>, Vec<f64>),
    inv_mean: &[f64],
    p: usize,
    d: usize,
) -> Option<Children> {
    // The arithmetic mean is a sum over children, so its leading eigenvectors span them.
    let stiff = &vecs[..p * d];
    let raw_proj: Vec<Vec<f64>> = par_map(hess.len(), |i| {
        let uh = matmul(stiff, &hess[i], p, d, d);
        matmul_t_sym(&uh, stiff, p, d)
    });

    // Conservative rotation-invariant prefilter: project onto the varying subspace of dimension
    // `r <= p` BEFORE running `O(r^3)` Jacobi so constant-curvature coordinates are pruned early.
    let (r, mut reduced, proj_lift): (usize, Vec<Vec<f64>>, Option<Vec<f64>>) =
        match prefilter_varying_subspace(&raw_proj, vals, p) {
            Some((0, _)) => return None,
            Some((r, v_mat)) if r < p => {
                // `B_i = V A_i V^T = (V D^{-1/2}) raw_proj[i] (V D^{-1/2})^T`.
                let mut v_d_inv_half = v_mat.clone();
                let inv_sqrt: Vec<f64> = vals[..p].iter().map(|v| v.sqrt().recip()).collect();
                for row in v_d_inv_half.chunks_exact_mut(p) {
                    for (val, &isq) in row.iter_mut().zip(&inv_sqrt) {
                        *val *= isq;
                    }
                }
                let sub: Option<Vec<Vec<f64>>> = par_map(raw_proj.len(), |i| {
                    let vr = matmul(&v_d_inv_half, &raw_proj[i], r, p, p);
                    let mut k = matmul_t_sym(&vr, &v_d_inv_half, r, p);
                    let trace: f64 = (0..r).map(|j| k[j * r + j]).sum();
                    if !trace.is_finite() || trace <= 0.0 {
                        return None;
                    }
                    k.iter_mut().for_each(|v| *v /= trace);
                    Some(k)
                })
                .into_iter()
                .collect();
                (r, sub?, Some(v_mat))
            }
            _ => {
                let full: Option<Vec<Vec<f64>>> = par_map(raw_proj.len(), |i| {
                    let mut k = raw_proj[i].clone();
                    let trace: f64 = (0..p).map(|j| k[j * p + j]).sum();
                    if !trace.is_finite() || trace <= 0.0 {
                        return None;
                    }
                    k.iter_mut().for_each(|v| *v /= trace);
                    Some(k)
                })
                .into_iter()
                .collect();
                (p, full?, None)
            }
        };

    // Whiten by the mean, so that the common eigenvectors are orthogonal.
    let (rv, re) = eigenvectors(&mean_of(&reduced), r);
    if !(rv[0].is_finite() && rv[r - 1] > 0.0) {
        return None;
    }
    let mut whiten = re.clone();
    let mut unwhiten = re;
    for (k, v) in rv.iter().enumerate() {
        let s = v.sqrt();
        whiten[k * r..(k + 1) * r].iter_mut().for_each(|a| *a /= s);
        unwhiten[k * r..(k + 1) * r]
            .iter_mut()
            .for_each(|a| *a *= s);
    }
    reduced = par_map(reduced.len(), |i| {
        let wk = matmul(&whiten, &reduced[i], r, r, r);
        let mut k = matmul_t_sym(&wk, &whiten, r, r);
        let trace: f64 = (0..r).map(|j| k[j * r + j]).sum();
        if !trace.is_finite() || trace <= 0.0 {
            return None;
        }
        k.iter_mut().for_each(|v| *v /= trace);
        Some(k)
    })
    .into_iter()
    .collect::<Option<Vec<_>>>()?;
    let rotation = joint_diagonalize(&mut reduced, r);
    let rot_unwhiten = matmul(&rotation, &unwhiten, r, r, r);
    let mut covectors = if let Some(v_mat) = proj_lift {
        // Lift `(rotation * unwhiten) * V * D^{1/2} * stiff`.
        let mut u_sub = matmul(&rot_unwhiten, &v_mat, r, r, p);
        let sqrt_vals: Vec<f64> = vals[..p].iter().map(|v| v.sqrt()).collect();
        for row in u_sub.chunks_exact_mut(p) {
            for (val, &sq) in row.iter_mut().zip(&sqrt_vals) {
                *val *= sq;
            }
        }
        matmul(&u_sub, stiff, r, p, d)
    } else {
        matmul(&rot_unwhiten, stiff, r, p, d)
    };
    for row in covectors.chunks_exact_mut(d) {
        let norm = simd::dot(row, row).sqrt();
        if !norm.is_finite() || norm <= 0.0 {
            return None;
        }
        row.iter_mut().for_each(|v| *v /= norm);
    }
    // On average the children do not move with the drivers: M⁻¹ Cᵀ (C M⁻¹ Cᵀ)⁻¹.
    let raw = matmul(&covectors, inv_mean, r, d, d);
    let mut children = Children {
        n: r,
        covectors,
        directions: raw,
    };
    children.normalize(d)?;
    (children.directions.iter().all(|v| v.is_finite())).then_some(children)
}

/// `ln |a|` of a symmetric matrix.
fn log_abs(a: &[f64], n: usize) -> Vec<f64> {
    let (vals, vecs) = linalg::sym_eig(a, n);
    let largest = vals.iter().fold(1e-300, |m: f64, v| m.max(v.abs()));
    linalg::eig_rebuild(&vals, &vecs, n, |v| v.abs().max(1e-12 * largest).ln())
}

/// Jacobi rotations that make all `mats` (symmetric, `p x p`) as diagonal as possible at once.
/// Returns the common eigenvectors as rows.
///
/// For `p >= 32`, uses an exact **block-cyclic BLAS-3** Cardoso–Souloumiac schedule: each block
/// pair `(I, J)` (`|I| + |J| <= 64`) extracts the L2-resident principal submatrices across all
/// `mats`, accumulates the exact orthogonal block rotation `Q_IJ` in L1/L2 cache, and updates the
/// off-block panels via a single `faer` BLAS-3 GEMM (`Y = Q_IJ M_{A,C}`, mirroring `Y^T` by
/// symmetry, with `M_{A,A}` already updated in place). For `p < 32`, runs the L1-resident
/// Brent–Luk cyclic schedule directly. Both paths are bit-deterministic across thread counts.
fn joint_diagonalize(mats: &mut [Vec<f64>], p: usize) -> Vec<f64> {
    /// Below this angle a rotation changes less than the refinement that follows.
    const MIN_ANGLE: f64 = 1e-3;
    const SWEEPS: usize = 6;
    let mut basis = vec![0.0; p * p];
    for j in 0..p {
        basis[j * p + j] = 1.0;
    }
    if p < 2 || mats.is_empty() {
        return basis;
    }
    if p >= 32 {
        joint_diagonalize_blocked(mats, &mut basis, p, SWEEPS, MIN_ANGLE);
        return basis;
    }
    let n_slots = p + (p & 1);
    let half = n_slots / 2;
    let mut order: Vec<usize> = (0..n_slots).collect();
    let mut active: Vec<(usize, usize, f64, f64)> = Vec::with_capacity(half);

    for _ in 0..SWEEPS {
        let mut rotated = false;
        for _ in 0..n_slots - 1 {
            active.clear();
            for k in 0..half {
                let u = order[k];
                let v = order[n_slots - 1 - k];
                if u >= p || v >= p {
                    continue;
                }
                let (i, j) = if u < v { (u, v) } else { (v, u) };
                let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
                for m in mats.iter() {
                    let a = m[i * p + i] - m[j * p + j];
                    let b = 2.0 * m[i * p + j];
                    ab += a * b;
                    aa += a * a;
                    bb += b * b;
                }
                let angle = 0.25 * (2.0 * ab).atan2(aa - bb);
                if angle.abs() < MIN_ANGLE {
                    continue;
                }
                let (s, c) = angle.sin_cos();
                active.push((i, j, c, s));
            }
            if !active.is_empty() {
                rotated = true;
                for &(i, j, c, s) in &active {
                    rotate_rows(&mut basis, p, i, j, c, s);
                }
                for m in mats.iter_mut() {
                    for &(i, j, c, s) in &active {
                        rotate_rows(m, p, i, j, c, s);
                    }
                    for row in m.chunks_exact_mut(p) {
                        for &(i, j, c, s) in &active {
                            let (a, b) = (row[i], row[j]);
                            row[i] = c * a + s * b;
                            row[j] = c * b - s * a;
                        }
                    }
                }
            }
            order[1..].rotate_right(1);
        }
        if !rotated {
            break;
        }
    }
    basis
}

/// Apply an exact symmetric Givens similarity `M_k <- G(u,v) M_k G(u,v)^T` across all `n_mats`
/// matrices simultaneously in Structure-of-Arrays layout `sub[(r * m + c) * n_mats + k]`
/// (`u < v < m`). Every row update is a single contiguous SIMD pass over `m * n_mats` elements,
/// avoiding strided column traversals across `n_mats` separate matrices.
#[inline]
fn apply_givens_sym_soa(
    sub: &mut [f64],
    m: usize,
    n_mats: usize,
    u: usize,
    v: usize,
    c: f64,
    s: f64,
) {
    let row_len = m * n_mats;
    // Split `sub` into 5 non-overlapping row bands: [0..u], [u], [u+1..v], [v], [v+1..m].
    let (top, rest) = sub.split_at_mut(u * row_len);
    let (row_u, rest) = rest.split_at_mut(row_len);
    let (mid, rest) = rest.split_at_mut((v - u - 1) * row_len);
    let (row_v, bot) = rest.split_at_mut(row_len);

    // 1. Single contiguous SIMD pass updating rows `u` and `v` across all `m` columns x `n_mats`.
    for (a, b) in row_u.iter_mut().zip(row_v.iter_mut()) {
        let (av, bv) = (*a, *b);
        *a = c * av + s * bv;
        *b = c * bv - s * av;
    }

    // 2. Finish the 2x2 symmetric diagonal block `{u, v} x {u, v}` in place.
    let (u_before_v, u_from_v) = row_u.split_at_mut(v * n_mats);
    let u_uu = &mut u_before_v[u * n_mats..(u + 1) * n_mats];
    let u_uv = &mut u_from_v[..n_mats];
    let (v_before_v, v_from_v) = row_v.split_at_mut(v * n_mats);
    let v_vu = &mut v_before_v[u * n_mats..(u + 1) * n_mats];
    let v_vv = &mut v_from_v[..n_mats];
    for k in 0..n_mats {
        let (r_uu, r_uv, r_vu, r_vv) = (u_uu[k], u_uv[k], v_vu[k], v_vv[k]);
        let new_uv = c * r_uv - s * r_uu;
        u_uu[k] = c * r_uu + s * r_uv;
        u_uv[k] = new_uv;
        v_vu[k] = new_uv;
        v_vv[k] = c * r_vv - s * r_vu;
    }

    // 3. Mirror updated rows `u` and `v` into columns `u` and `v` across the other row bands.
    let u_col_off = u * n_mats;
    let v_col_off = v * n_mats;
    for (col, band_row) in top.chunks_exact_mut(row_len).enumerate() {
        let src_off = col * n_mats;
        band_row[u_col_off..u_col_off + n_mats].copy_from_slice(&row_u[src_off..src_off + n_mats]);
        band_row[v_col_off..v_col_off + n_mats].copy_from_slice(&row_v[src_off..src_off + n_mats]);
    }
    for (idx, band_row) in mid.chunks_exact_mut(row_len).enumerate() {
        let src_off = (u + 1 + idx) * n_mats;
        band_row[u_col_off..u_col_off + n_mats].copy_from_slice(&row_u[src_off..src_off + n_mats]);
        band_row[v_col_off..v_col_off + n_mats].copy_from_slice(&row_v[src_off..src_off + n_mats]);
    }
    for (idx, band_row) in bot.chunks_exact_mut(row_len).enumerate() {
        let src_off = (v + 1 + idx) * n_mats;
        band_row[u_col_off..u_col_off + n_mats].copy_from_slice(&row_u[src_off..src_off + n_mats]);
        band_row[v_col_off..v_col_off + n_mats].copy_from_slice(&row_v[src_off..src_off + n_mats]);
    }
}

/// Exact in-place parallel block-tournament BLAS-3 Cardoso–Souloumiac joint diagonalization for
/// `p >= 32`.
///
/// Each sweep runs `n_slots - 1` Brent–Luk block-tournament rounds over blocks of size `<= 16`
/// (`m <= 32`, L2-resident SoA submatrices). Within each round:
/// 1. All disjoint block pairs `A_q = I_q ∪ J_q` extract their `m_q x m_q` submatrices and
///    compute their exact orthogonal block rotations `Q_q` AND updated diagonal blocks
///    `M'_{A_q, A_q} = Q_q M_{A_q, A_q} Q_q^T` **in parallel** using contiguous SIMD SoA Givens
///    updates (`apply_givens_sym_soa`).
/// 2. Each matrix `M_k` is updated **in place and in parallel across all `mats`** using exact
///    upper-block symmetry (`4 p^3` total flops per sweep, zero `p x p` scratch buffers):
///    - Diagonal blocks `M_{A_q, A_q}` scatter directly from Step 1 (0 GEMM flops).
///    - For each active pair `q`, one BLAS-3 GEMM computes `T_q = Q_q M_{A_q, C_q}` over strictly
///      higher active blocks `r > q` and untouched blocks `U`.
///    - Each upper off-diagonal block `r > q` finishes `M'_{A_q, A_r} = T_{q, r} Q_r^T` via
///      BLAS-3 GEMM and mirrors `(M'_{A_q, A_r})^T` into `M_{A_r, A_q}`.
#[allow(clippy::too_many_lines)]
fn joint_diagonalize_blocked(
    mats: &mut [Vec<f64>],
    basis: &mut [f64],
    p: usize,
    sweeps: usize,
    min_angle: f64,
) {
    const BLOCK_SIZE: usize = 16;
    let mut blocks: Vec<(usize, usize)> = Vec::new();
    let mut start = 0;
    while start < p {
        let end = (start + BLOCK_SIZE).min(p);
        blocks.push((start, end));
        start = end;
    }
    let n_blocks = blocks.len();
    let n_slots = n_blocks + (n_blocks & 1);
    let half_slots = n_slots / 2;
    let max_m = 2 * BLOCK_SIZE;
    let n_mats = mats.len();

    let mut order: Vec<usize> = (0..n_slots).collect();
    let mut block_diag_done = vec![false; n_blocks];
    let mut basis_in = vec![0.0_f64; max_m * p];
    let mut basis_out = vec![0.0_f64; max_m * p];
    // Per-matrix scratch is only `O(max_m * p)` (no `p x p` copy, halving L3 working set).
    let mut panels: Vec<(Vec<f64>, Vec<f64>, Vec<f64>)> = (0..n_mats)
        .map(|_| {
            (
                vec![0.0; max_m * p],
                vec![0.0; max_m * p],
                vec![0.0; max_m * max_m],
            )
        })
        .collect();

    for _ in 0..sweeps {
        let mut rotated_sweep = false;
        block_diag_done.fill(false);

        for _ in 0..(n_slots - 1) {
            let mut round_pairs: Vec<(usize, usize, bool, bool)> = Vec::with_capacity(half_slots);
            let mut unmatched_block: Option<usize> = None;
            for s in 0..half_slots {
                let a = order[s];
                let b = order[n_slots - 1 - s];
                if a < n_blocks && b < n_blocks {
                    let (bi, bj) = if a < b { (a, b) } else { (b, a) };
                    let do_i = !block_diag_done[bi];
                    let do_j = !block_diag_done[bj];
                    block_diag_done[bi] = true;
                    block_diag_done[bj] = true;
                    round_pairs.push((bi, bj, do_i, do_j));
                } else if a < n_blocks {
                    unmatched_block = Some(a);
                } else if b < n_blocks {
                    unmatched_block = Some(b);
                }
            }
            order[1..].rotate_right(1);

            // Step A: Compute orthogonal block rotations `Q_q` and updated diagonal blocks `sub`
            // for all disjoint pairs in parallel.
            let mats_ref: &[Vec<f64>] = mats;
            let blocks_ref: &[(usize, usize)] = &blocks;
            let solve_pair = |q_idx: usize| -> Option<(usize, usize, usize, Vec<f64>, Vec<f64>)> {
                let (bi, bj, do_i, do_j) = round_pairs[q_idx];
                let (s0, e0) = blocks_ref[bi];
                let (s1, e1) = blocks_ref[bj];
                let n0 = e0 - s0;
                let n1 = e1 - s1;
                let m = n0 + n1;
                let mm = m * m;
                let mut sub = vec![0.0_f64; mm * n_mats];

                for (k, mat) in mats_ref.iter().enumerate() {
                    for r in 0..n0 {
                        let src = &mat[(s0 + r) * p..];
                        let row_base = r * m * n_mats + k;
                        for c in 0..n0 {
                            sub[row_base + c * n_mats] = src[s0 + c];
                        }
                        for c in 0..n1 {
                            sub[row_base + (n0 + c) * n_mats] = src[s1 + c];
                        }
                    }
                    for r in 0..n1 {
                        let src = &mat[(s1 + r) * p..];
                        let row_base = (n0 + r) * m * n_mats + k;
                        for c in 0..n0 {
                            sub[row_base + c * n_mats] = src[s0 + c];
                        }
                        for c in 0..n1 {
                            sub[row_base + (n0 + c) * n_mats] = src[s1 + c];
                        }
                    }
                }

                let mut q = vec![0.0_f64; mm];
                for i in 0..m {
                    q[i * m + i] = 1.0;
                }
                let mut block_rotated = false;
                let mut try_pair = |u: usize, v: usize, q: &mut [f64], sub: &mut [f64]| {
                    let uu = (u * m + u) * n_mats;
                    let vv = (v * m + v) * n_mats;
                    let uv = (u * m + v) * n_mats;
                    let suu = &sub[uu..uu + n_mats];
                    let svv = &sub[vv..vv + n_mats];
                    let suv = &sub[uv..uv + n_mats];
                    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
                    for k in 0..n_mats {
                        let a = suu[k] - svv[k];
                        let b = 2.0 * suv[k];
                        ab += a * b;
                        aa += a * a;
                        bb += b * b;
                    }
                    let angle = 0.25 * (2.0 * ab).atan2(aa - bb);
                    if angle.abs() < min_angle {
                        return;
                    }
                    block_rotated = true;
                    let (s, c) = angle.sin_cos();
                    rotate_rows(q, m, u, v, c, s);
                    apply_givens_sym_soa(sub, m, n_mats, u, v, c, s);
                };

                if do_i {
                    for u in 0..n0 {
                        for v in (u + 1)..n0 {
                            try_pair(u, v, &mut q, &mut sub);
                        }
                    }
                }
                if do_j {
                    for u in n0..m {
                        for v in (u + 1)..m {
                            try_pair(u, v, &mut q, &mut sub);
                        }
                    }
                }
                for u in 0..n0 {
                    for v in n0..m {
                        try_pair(u, v, &mut q, &mut sub);
                    }
                }
                block_rotated.then_some((bi, bj, m, q, sub))
            };

            let pair_results: Vec<Option<(usize, usize, usize, Vec<f64>, Vec<f64>)>> =
                if round_pairs.len() >= 2 && p >= 64 {
                    par_map(round_pairs.len(), solve_pair)
                } else {
                    (0..round_pairs.len()).map(solve_pair).collect()
                };

            let active_rotations: Vec<(usize, usize, usize, Vec<f64>, Vec<f64>)> =
                pair_results.into_iter().flatten().collect();
            if active_rotations.is_empty() {
                continue;
            }
            rotated_sweep = true;

            let mut touched = vec![false; n_blocks];
            for &(bi, bj, _, _, _) in &active_rotations {
                touched[bi] = true;
                touched[bj] = true;
            }
            let untouched_blocks: Vec<(usize, usize)> = (0..n_blocks)
                .filter(|&b| !touched[b] || unmatched_block == Some(b))
                .map(|b| blocks[b])
                .collect();

            // Step B1: Update `basis <- Q_round * basis` via BLAS-3 GEMM.
            for &(bi, bj, m, ref q, _) in &active_rotations {
                let (s0, e0) = blocks[bi];
                let (s1, e1) = blocks[bj];
                let n0 = e0 - s0;
                let b_in = &mut basis_in[..m * p];
                let b_out = &mut basis_out[..m * p];
                b_in[..n0 * p].copy_from_slice(&basis[s0 * p..e0 * p]);
                b_in[n0 * p..m * p].copy_from_slice(&basis[s1 * p..e1 * p]);
                faer::linalg::matmul::matmul(
                    faer::MatMut::from_row_major_slice_mut(b_out, m, p),
                    faer::Accum::Replace,
                    faer::MatRef::from_row_major_slice(q, m, m),
                    faer::MatRef::from_row_major_slice(b_in, m, p),
                    1.0,
                    faer::Par::Seq,
                );
                basis[s0 * p..e0 * p].copy_from_slice(&b_out[..n0 * p]);
                basis[s1 * p..e1 * p].copy_from_slice(&b_out[n0 * p..m * p]);
            }

            // Step B2: In-place exact upper-block symmetric congruence across all `mats` in
            // parallel (`4 p^3` flops/sweep, zero `p x p` scratch copy).
            let active_ref = &active_rotations;
            let untouched_ref = &untouched_blocks;
            let k_act = active_ref.len();
            let mut work: Vec<(&mut Vec<f64>, &mut (Vec<f64>, Vec<f64>, Vec<f64>))> =
                mats.iter_mut().zip(panels.iter_mut()).collect();
            let update_one = |k: usize,
                              (mat, (pin, pout, blk_out)): &mut (
                &mut Vec<f64>,
                &mut (Vec<f64>, Vec<f64>, Vec<f64>),
            )| {
                for q_idx in 0..k_act {
                    let (bi, bj, mq, ref qq, ref sub) = active_ref[q_idx];
                    let (s0, e0) = blocks_ref[bi];
                    let (s1, e1) = blocks_ref[bj];
                    let n0 = e0 - s0;
                    let n1 = e1 - s1;

                    // Compute column width `rem = sum_{r > q} m_r + sum_{u in untouched} |u|`.
                    let mut rem = 0_usize;
                    for &(_, _, mr, _, _) in &active_ref[(q_idx + 1)..k_act] {
                        rem += mr;
                    }
                    for &(su, eu) in untouched_ref {
                        rem += eu - su;
                    }

                    if rem > 0 {
                        // Pack `M[A_q, C_q]` into `pin` (`mq x rem`).
                        let pin_s = &mut pin[..mq * rem];
                        let pout_s = &mut pout[..mq * rem];
                        for r_loc in 0..mq {
                            let row_g = if r_loc < n0 {
                                s0 + r_loc
                            } else {
                                s1 + (r_loc - n0)
                            };
                            let src = &mat[row_g * p..];
                            let dst = &mut pin_s[r_loc * rem..];
                            let mut off = 0_usize;
                            for &(ri, rj, _, _, _) in &active_ref[(q_idx + 1)..k_act] {
                                let (rs0, re0) = blocks_ref[ri];
                                let (rs1, re1) = blocks_ref[rj];
                                let rn0 = re0 - rs0;
                                let rn1 = re1 - rs1;
                                dst[off..off + rn0].copy_from_slice(&src[rs0..re0]);
                                off += rn0;
                                dst[off..off + rn1].copy_from_slice(&src[rs1..re1]);
                                off += rn1;
                            }
                            for &(su, eu) in untouched_ref {
                                let len = eu - su;
                                dst[off..off + len].copy_from_slice(&src[su..eu]);
                                off += len;
                            }
                        }

                        // Single BLAS-3 GEMM: `pout_s = Q_q * M[A_q, C_q]` (`mq x rem`).
                        faer::linalg::matmul::matmul(
                            faer::MatMut::from_row_major_slice_mut(pout_s, mq, rem),
                            faer::Accum::Replace,
                            faer::MatRef::from_row_major_slice(qq, mq, mq),
                            faer::MatRef::from_row_major_slice(pin_s, mq, rem),
                            1.0,
                            faer::Par::Seq,
                        );

                        // Finish each upper off-diagonal active block `M'_{A_q, A_r} = T_{q,r} Q_r^T`
                        // and mirror `(M'_{A_q, A_r})^T` into `M_{A_r, A_q}`.
                        let mut off = 0_usize;
                        for &(ri, rj, mr, ref qr, _) in &active_ref[(q_idx + 1)..k_act] {
                            let (rs0, re0) = blocks_ref[ri];
                            let (rs1, re1) = blocks_ref[rj];
                            let rn0 = re0 - rs0;
                            let rn1 = re1 - rs1;
                            let blk = &mut blk_out[..mq * mr];
                            let t_sub = faer::MatRef::from_row_major_slice(pout_s, mq, rem)
                                .subcols(off, mr);
                            let qr_ref = faer::MatRef::from_row_major_slice(qr, mr, mr);
                            faer::linalg::matmul::matmul(
                                faer::MatMut::from_row_major_slice_mut(blk, mq, mr),
                                faer::Accum::Replace,
                                t_sub,
                                qr_ref.transpose(),
                                1.0,
                                faer::Par::Seq,
                            );
                            // Write `M[A_q, A_r] = blk` (contiguous row slices).
                            for r_loc in 0..n0 {
                                let src = &blk[r_loc * mr..];
                                let dst = &mut mat[(s0 + r_loc) * p..];
                                dst[rs0..re0].copy_from_slice(&src[..rn0]);
                                dst[rs1..re1].copy_from_slice(&src[rn0..mr]);
                            }
                            for r_loc in 0..n1 {
                                let src = &blk[(n0 + r_loc) * mr..];
                                let dst = &mut mat[(s1 + r_loc) * p..];
                                dst[rs0..re0].copy_from_slice(&src[..rn0]);
                                dst[rs1..re1].copy_from_slice(&src[rn0..mr]);
                            }
                            // Mirror `M[A_r, A_q] = blk^T`.
                            for c_loc in 0..rn0 {
                                let dst = &mut mat[(rs0 + c_loc) * p..];
                                for r_loc in 0..n0 {
                                    dst[s0 + r_loc] = blk[r_loc * mr + c_loc];
                                }
                                for r_loc in 0..n1 {
                                    dst[s1 + r_loc] = blk[(n0 + r_loc) * mr + c_loc];
                                }
                            }
                            for c_loc in 0..rn1 {
                                let dst = &mut mat[(rs1 + c_loc) * p..];
                                let col = rn0 + c_loc;
                                for r_loc in 0..n0 {
                                    dst[s0 + r_loc] = blk[r_loc * mr + col];
                                }
                                for r_loc in 0..n1 {
                                    dst[s1 + r_loc] = blk[(n0 + r_loc) * mr + col];
                                }
                            }
                            off += mr;
                        }

                        // Untouched blocks have `Q_U = I`: `T_{q, U}` is already `M'[A_q, U]`.
                        for &(su, eu) in untouched_ref {
                            let len = eu - su;
                            for r_loc in 0..n0 {
                                let src = &pout_s[r_loc * rem + off..r_loc * rem + off + len];
                                mat[(s0 + r_loc) * p + su..(s0 + r_loc) * p + eu]
                                    .copy_from_slice(src);
                            }
                            for r_loc in 0..n1 {
                                let src = &pout_s
                                    [(n0 + r_loc) * rem + off..(n0 + r_loc) * rem + off + len];
                                mat[(s1 + r_loc) * p + su..(s1 + r_loc) * p + eu]
                                    .copy_from_slice(src);
                            }
                            for c_loc in 0..len {
                                let dst = &mut mat[(su + c_loc) * p..];
                                let col = off + c_loc;
                                for r_loc in 0..n0 {
                                    dst[s0 + r_loc] = pout_s[r_loc * rem + col];
                                }
                                for r_loc in 0..n1 {
                                    dst[s1 + r_loc] = pout_s[(n0 + r_loc) * rem + col];
                                }
                            }
                            off += len;
                        }
                    }

                    // Scatter updated diagonal block `M'_{A_q, A_q}` directly from Step A's `sub`.
                    for r in 0..n0 {
                        let dst = &mut mat[(s0 + r) * p..];
                        let row_base = r * mq * n_mats + k;
                        for c in 0..n0 {
                            dst[s0 + c] = sub[row_base + c * n_mats];
                        }
                        for c in 0..n1 {
                            dst[s1 + c] = sub[row_base + (n0 + c) * n_mats];
                        }
                    }
                    for r in 0..n1 {
                        let dst = &mut mat[(s1 + r) * p..];
                        let row_base = (n0 + r) * mq * n_mats + k;
                        for c in 0..n0 {
                            dst[s0 + c] = sub[row_base + c * n_mats];
                        }
                        for c in 0..n1 {
                            dst[s1 + c] = sub[row_base + (n0 + c) * n_mats];
                        }
                    }
                }
            };
            if p >= 64 {
                par_for_each_mut(&mut work, update_one);
            } else {
                for (idx, item) in work.iter_mut().enumerate() {
                    update_one(idx, item);
                }
            }
        }
        if !rotated_sweep {
            break;
        }
    }
}

fn rotate_rows(m: &mut [f64], p: usize, i: usize, j: usize, c: f64, s: f64) {
    let (head, tail) = m.split_at_mut(j * p);
    for (a, b) in head[i * p..(i + 1) * p].iter_mut().zip(&mut tail[..p]) {
        (*a, *b) = (c * *a + s * *b, c * *b - s * *a);
    }
}

/// `ln w = ln(exp floor + exp(intercept + slope · t))`, fitted to values and derivatives.
struct PrecisionFit {
    floor: f64,
    intercept: f64,
    slope: Vec<f64>,
    /// Median of the fitted values.
    typical: f64,
}

impl PrecisionFit {
    fn new(log_w: &[f64], slopes: &[Vec<f64>], t: &[Vec<f64>]) -> Self {
        let (n, q) = (log_w.len(), t[0].len());
        // The derivatives span few directions. Work in the leading ones.
        let flat = slopes.concat();
        let (_, left) = eigenvectors(&matmul_t(&flat, &flat, n, q, n), n);
        let mut basis = vec![vec![0.0; q]; SLOPE_RANK];
        for (r, b) in basis.iter_mut().enumerate() {
            for (i, g) in slopes.iter().enumerate() {
                simd::axpy(b, left[r * n + i], g);
            }
            let norm = simd::dot(b, b).sqrt().max(1e-300);
            b.iter_mut().for_each(|v| *v /= norm);
        }
        let project = |v: &Vec<f64>| -> [f64; SLOPE_RANK] {
            std::array::from_fn(|r| simd::dot(&basis[r], v))
        };
        let g: Vec<_> = slopes.iter().map(project).collect();
        let t: Vec<_> = t.iter().map(project).collect();
        let lowest = log_w.iter().copied().fold(f64::INFINITY, f64::min);
        let top = (0..n)
            .max_by(|&a, &b| log_w[a].total_cmp(&log_w[b]))
            .unwrap_or(0);
        let along = |b: &[f64; SLOPE_RANK], t: &[f64; SLOPE_RANK]| simd::dot(b, t);
        let start = |drop: f64| {
            let mut p = [0.0; SLOPE_RANK + 2];
            p[0] = log_w[top] - along(&g[top], &t[top]) - drop;
            p[1..=SLOPE_RANK].copy_from_slice(&g[top]);
            p[SLOPE_RANK + 1] = lowest - 1.0 + drop;
            p
        };
        let (a, b) = (
            fit_floor_exp(start(0.0), log_w, &g, &t, lowest - MAX_FLOOR_DROP),
            fit_floor_exp(start(0.7), log_w, &g, &t, lowest - MAX_FLOOR_DROP),
        );
        let best = if b.1 < a.1 { b.0 } else { a.0 };
        let mut slope = vec![0.0; q];
        for (r, b) in basis.iter().enumerate() {
            simd::axpy(&mut slope, best[1 + r], b);
        }
        Self {
            floor: best[SLOPE_RANK + 1],
            intercept: best[0],
            slope,
            typical: median_or_worst(log_w.iter().copied()),
        }
    }

    fn log_scale(&self, t: &[f64]) -> f64 {
        log_scale(self.floor, self.intercept + simd::dot(&self.slope, t)).0
    }
}

/// Levenberg-Marquardt under a loss that is linear for large residuals.
/// Parameters: intercept, slope, floor. Returns them and the loss.
fn fit_floor_exp(
    mut p: [f64; SLOPE_RANK + 2],
    log_w: &[f64],
    g: &[[f64; SLOPE_RANK]],
    t: &[[f64; SLOPE_RANK]],
    min_floor: f64,
) -> ([f64; SLOPE_RANK + 2], f64) {
    const M: usize = SLOPE_RANK + 2;
    /// Residuals beyond this count linearly.
    const SOFT: f64 = 0.1;
    let evaluate = |p: &[f64; M]| -> (f64, [[f64; M]; M], [f64; M]) {
        let (mut loss, mut jtj, mut jtr) = (0.0, [[0.0; M]; M], [0.0; M]);
        let mut add = |r: f64, jac: &[f64; M]| {
            let z = (1.0 + (r / SOFT).powi(2)).sqrt();
            loss += z - 1.0;
            for a in 0..M {
                jtr[a] += jac[a] * r / z;
                for b in 0..M {
                    jtj[a][b] += jac[a] * jac[b] / z;
                }
            }
        };
        for i in 0..log_w.len() {
            let u = p[0] + simd::dot(&p[1..=SLOPE_RANK], &t[i]);
            let (phi, share) = log_scale(p[M - 1], u);
            let bend = share * (1.0 - share);
            let mut jac = [0.0; M];
            jac[0] = share;
            for r in 0..SLOPE_RANK {
                jac[1 + r] = share * t[i][r];
            }
            jac[M - 1] = 1.0 - share;
            add(-2.0 * phi - log_w[i], &jac);
            for r in 0..SLOPE_RANK {
                let b = p[1 + r];
                jac[0] = bend * b;
                for s in 0..SLOPE_RANK {
                    jac[1 + s] = bend * b * t[i][s] + if r == s { share } else { 0.0 };
                }
                jac[M - 1] = -bend * b;
                add(share * b - g[i][r], &jac);
            }
        }
        (loss, jtj, jtr)
    };
    let (mut loss, mut jtj, mut jtr) = evaluate(&p);
    let mut damping = 1e-3;
    for _ in 0..60 {
        let mut a = jtj;
        for k in 0..M {
            a[k][k] += damping * (jtj[k][k] + 1e-9);
        }
        let mut step = jtr;
        let mut flat = a.concat();
        if numenomics_ir::linalg::cholesky_f64(&mut flat, M).is_err() {
            damping *= 10.0;
            continue;
        }
        linalg::chol_solve_in_place(&flat, M, &mut step);
        let mut next = p;
        for k in 0..M {
            next[k] -= step[k];
        }
        next[M - 1] = next[M - 1].max(min_floor);
        let trial = evaluate(&next);
        if trial.0 < loss {
            let done = loss - trial.0 < 1e-9 * loss;
            p = next;
            (loss, jtj, jtr) = trial;
            damping = (damping * 0.2).max(1e-9);
            if done {
                break;
            }
        } else {
            damping *= 5.0;
            if damping > 1e9 {
                break;
            }
        }
    }
    (p, loss)
}

// Small dense helpers on row-major matrices.

/// `a b` for `a` of `rows x inner` and `b` of `inner x cols`.
fn matmul(a: &[f64], b: &[f64], rows: usize, inner: usize, cols: usize) -> Vec<f64> {
    let mut out = vec![0.0; rows * cols];
    if rows == 0 || inner == 0 || cols == 0 {
        return out;
    }
    if rows.saturating_mul(inner).saturating_mul(cols) >= 4096 {
        let a_ref = faer::MatRef::from_row_major_slice(a, rows, inner);
        let b_ref = faer::MatRef::from_row_major_slice(b, inner, cols);
        let out_mut = faer::MatMut::from_row_major_slice_mut(&mut out, rows, cols);
        faer::linalg::matmul::matmul(
            out_mut,
            faer::Accum::Replace,
            a_ref,
            b_ref,
            1.0,
            faer::Par::Seq,
        );
        simd::vzeroupper();
        return out;
    }
    for (row, ar) in out.chunks_exact_mut(cols).zip(a.chunks_exact(inner)) {
        for (&v, br) in ar.iter().zip(b.chunks_exact(cols)) {
            simd::axpy(row, v, br);
        }
    }
    out
}

/// `a bᵀ` for `a` of `rows x inner` and `b` of `cols x inner`.
fn matmul_t(a: &[f64], b: &[f64], rows: usize, inner: usize, cols: usize) -> Vec<f64> {
    let mut out = vec![0.0; rows * cols];
    if rows == 0 || inner == 0 || cols == 0 {
        return out;
    }
    if rows.saturating_mul(inner).saturating_mul(cols) >= 4096 {
        let a_ref = faer::MatRef::from_row_major_slice(a, rows, inner);
        let b_ref = faer::MatRef::from_row_major_slice(b, cols, inner);
        let out_mut = faer::MatMut::from_row_major_slice_mut(&mut out, rows, cols);
        faer::linalg::matmul::matmul(
            out_mut,
            faer::Accum::Replace,
            a_ref,
            b_ref.transpose(),
            1.0,
            faer::Par::Seq,
        );
        simd::vzeroupper();
        return out;
    }
    for (row, ar) in out.chunks_exact_mut(cols).zip(a.chunks_exact(inner)) {
        simd::gemv_row_major(b, cols, inner, ar, row);
    }
    out
}

/// Symmetric `a bᵀ` (`p x p` output known to be symmetric, e.g. `U H Uᵀ`), computing only the
/// lower triangle via `faer` triangular matmul for `p >= 24` and mirroring to the upper triangle.
fn matmul_t_sym(a: &[f64], b: &[f64], p: usize, inner: usize) -> Vec<f64> {
    if p < 24 || p.saturating_mul(inner).saturating_mul(p) < 4096 {
        return matmul_t(a, b, p, inner, p);
    }
    let mut out = vec![0.0_f64; p * p];
    let a_ref = faer::MatRef::from_row_major_slice(a, p, inner);
    let b_ref = faer::MatRef::from_row_major_slice(b, p, inner);
    let out_mut = faer::MatMut::from_row_major_slice_mut(&mut out, p, p);
    faer::linalg::matmul::triangular::matmul(
        out_mut,
        faer::linalg::matmul::triangular::BlockStructure::TriangularLower,
        faer::Accum::Replace,
        a_ref,
        faer::linalg::matmul::triangular::BlockStructure::Rectangular,
        b_ref.transpose(),
        faer::linalg::matmul::triangular::BlockStructure::Rectangular,
        1.0,
        faer::Par::Seq,
    );
    simd::vzeroupper();
    for i in 0..p {
        for j in 0..i {
            out[j * p + i] = out[i * p + j];
        }
    }
    out
}

#[cfg(test)]
fn transpose(a: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut out = vec![0.0; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            out[j * rows + i] = a[i * cols + j];
        }
    }
    out
}

/// Eigenvalues from the largest down, and the eigenvectors as rows.
fn eigenvectors(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let (vals, vecs) = linalg::sym_eig(a, n);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| vals[j].total_cmp(&vals[i]));
    let mut rows = Vec::with_capacity(n * n);
    for &k in &order {
        rows.extend((0..n).map(|i| vecs[i * n + k]));
    }
    (order.iter().map(|&k| vals[k]).collect(), rows)
}

/// Dense square matrix inverse: `faer` partial-pivoting LU (`Par::Seq`) for `n >= 16`,
/// allocation-free Gauss–Jordan elimination with partial pivoting for tiny matrices.
fn inverse(mut a: Vec<f64>, n: usize) -> Option<Vec<f64>> {
    if n == 0 {
        return Some(Vec::new());
    }
    if n >= 16 {
        if !a.iter().all(|v| v.is_finite()) {
            return None;
        }
        let mut mat = faer::Mat::from_fn(n, n, |i, j| a[i * n + j]);
        let mut perm = vec![0usize; n];
        let mut perm_inv = vec![0usize; n];
        let factor_req = lu_in_place_scratch::<usize, f64>(n, n, Par::Seq, Spec::default());
        let inv_req = lu_inverse_scratch::<usize, f64>(n, Par::Seq);
        let mut mem = MemBuffer::new(factor_req.or(inv_req));
        let (_, row_perm) = lu_in_place(
            mat.as_mut(),
            &mut perm,
            &mut perm_inv,
            Par::Seq,
            MemStack::new(&mut mem),
            Spec::default(),
        );
        for i in 0..n {
            let piv = mat[(i, i)];
            if !piv.is_finite() || piv == 0.0 {
                return None;
            }
        }
        let mut inv_mat = Mat::<f64>::zeros(n, n);
        lu_inverse(
            inv_mat.as_mut(),
            mat.as_ref(),
            mat.as_ref(),
            row_perm,
            Par::Seq,
            MemStack::new(&mut mem),
        );
        let mut inv = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                let v = inv_mat[(i, j)];
                if !v.is_finite() {
                    return None;
                }
                inv[i * n + j] = v;
            }
        }
        return Some(inv);
    }
    let mut inv = vec![0.0; n * n];
    for i in 0..n {
        inv[i * n + i] = 1.0;
    }
    let mut pivot_row = vec![0.0; n];
    let mut factors = vec![0.0; n];
    for c in 0..n {
        let pivot = (c..n).max_by(|&i, &j| a[i * n + c].abs().total_cmp(&a[j * n + c].abs()))?;
        let v = a[pivot * n + c];
        if !(v.is_finite() && v != 0.0) {
            return None;
        }
        for m in [&mut a, &mut inv] {
            for k in 0..n {
                m.swap(c * n + k, pivot * n + k);
            }
            m[c * n..(c + 1) * n].iter_mut().for_each(|x| *x /= v);
        }
        for (r, slot) in factors.iter_mut().enumerate() {
            *slot = if r != c { a[r * n + c] } else { 0.0 };
        }
        for m in [&mut a, &mut inv] {
            pivot_row.copy_from_slice(&m[c * n..(c + 1) * n]);
            for (r, &f) in factors.iter().enumerate() {
                if r != c && f != 0.0 {
                    simd::axpy(&mut m[r * n..(r + 1) * n], -f, &pivot_row);
                }
            }
        }
    }
    Some(inv)
}

/// Ridge regression with few regressors; zero if the regressors are degenerate.
fn least_squares<const K: usize>(rows: &[[f64; K]], rhs: &[f64], ridge: f64) -> [f64; K] {
    let mut a = vec![0.0; K * K];
    let mut b = [0.0; K];
    for (row, y) in rows.iter().zip(rhs) {
        for i in 0..K {
            b[i] += row[i] * y;
            for j in 0..K {
                a[i * K + j] += row[i] * row[j];
            }
        }
    }
    for i in 0..K {
        a[i * K + i] += ridge;
    }
    if numenomics_ir::linalg::cholesky_f64(&mut a, K).is_err() {
        return [0.0; K];
    }
    linalg::chol_solve_in_place(&a, K, &mut b);
    b
}

fn quad_form(a: &[f64], x: &[f64]) -> f64 {
    let n = x.len();
    simd::dot(&linalg::matvec(a, n, n, x), x)
}

#[allow(clippy::cast_precision_loss)]
fn mean_of(items: &[Vec<f64>]) -> Vec<f64> {
    let mut out = vec![0.0; items[0].len()];
    for item in items {
        simd::axpy(&mut out, 1.0 / items.len() as f64, item);
    }
    out
}

fn select_rows(a: &[f64], width: usize, keep: &[bool]) -> Vec<f64> {
    (a.chunks_exact(width).zip(keep))
        .filter(|(_, k)| **k)
        .flat_map(|(row, _)| row.iter().copied())
        .collect()
}

/// Median of `values`, where NaN, a value that could not be computed, counts as `+inf`: it can
/// only make a gate fail. NaN if there are no values.
fn median_or_worst(values: impl IntoIterator<Item = f64>) -> f64 {
    let known = |v: f64| if v.is_nan() { f64::INFINITY } else { v };
    let mut values: Vec<f64> = values.into_iter().map(known).collect();
    stats::median(&mut values).unwrap_or(f64::NAN)
}

#[allow(clippy::cast_precision_loss)]
fn rms(v: &[f64]) -> f64 {
    (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64).sqrt()
}

#[allow(clippy::cast_precision_loss)]
fn sd_of(v: &[f64]) -> f64 {
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    rms(&v.iter().map(|x| x - mean).collect::<Vec<_>>())
}

#[cfg(test)]
mod tests {
    use core::sync::atomic::{AtomicUsize, Ordering};

    use numenomics_core::rng::{PhaseDomain, Substream};

    use super::*;
    use crate::cascade::engine::{CascadeConfig, run_cascade};
    use crate::target::FnTarget;

    /// `s_j ~ N(0, exp 2λ_j)` with `λ_j ~ N(0, 1)`, observed as `m_j ~ N(s_j, 1 / κ)`, next to
    /// `extra` standard normals. The sampler sees `x = A (s, λ, rest)`, where the columns of the
    /// children are short: like shrunken coefficients, they are narrower than their drivers.
    struct Hierarchy {
        p: usize,
        d: usize,
        a: Vec<f64>,
        a_inv: Vec<f64>,
        evals: AtomicUsize,
    }

    const KAPPA: f64 = 0.5;

    impl Hierarchy {
        fn new(p: usize, extra: usize) -> Self {
            let d = 2 * p + extra;
            let mut rng = stream(1);
            // A rotation, by reflections, after stretching every coordinate differently.
            let mut a = vec![0.0; d * d];
            for i in 0..d {
                a[i * d + i] = (0.5 * rng.normal_f64()).exp();
            }
            for _ in 0..d {
                let v: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
                let va = linalg::matvec(&transpose(&a, d, d), d, d, &v);
                let scale = 2.0 / simd::dot(&v, &v);
                for (row, vi) in a.chunks_exact_mut(d).zip(&v) {
                    simd::axpy(row, -scale * vi, &va);
                }
            }
            for row in a.chunks_exact_mut(d) {
                row[..p].iter_mut().for_each(|v| *v *= 0.05);
            }
            let a_inv = inverse(a.clone(), d).unwrap();
            Self {
                p,
                d,
                a,
                a_inv,
                evals: AtomicUsize::new(0),
            }
        }

        fn obs(j: usize) -> f64 {
            [0.0, 1.5, -0.7][j % 3]
        }

        fn log_density(&self, x: &[f64]) -> f64 {
            let v = linalg::matvec(&self.a_inv, self.d, self.d, x);
            let (s, rest) = v.split_at(self.p);
            let children: f64 = (0..self.p)
                .map(|j| {
                    let fit = s[j] - Self::obs(j);
                    0.5 * s[j] * s[j] * (-2.0 * rest[j]).exp() + rest[j] + 0.5 * KAPPA * fit * fit
                })
                .sum();
            -children - 0.5 * simd::dot(rest, rest)
        }

        fn grad(&self, x: &[f64]) -> Vec<f64> {
            self.evals.fetch_add(1, Ordering::Relaxed);
            let (d, p) = (self.d, self.p);
            let v = linalg::matvec(&self.a_inv, d, d, x);
            let mut g = vec![0.0; d];
            for (k, g) in g[p..].iter_mut().enumerate() {
                *g = -v[p + k];
            }
            for j in 0..p {
                let w = (-2.0 * v[p + j]).exp();
                g[j] = -v[j] * w - KAPPA * (v[j] - Self::obs(j));
                g[p + j] += v[j] * v[j] * w - 1.0;
            }
            linalg::matvec(&transpose(&self.a_inv, d, d), d, d, &g)
        }

        /// Close to draws from the posterior; all scales `λ_j` times `width`.
        fn points(&self, n: usize, width: f64, seed: u64) -> Vec<Vec<f64>> {
            let (d, p) = (self.d, self.p);
            let mut rng = stream(seed);
            (0..n)
                .map(|_| {
                    let mut v: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
                    for j in 0..p {
                        v[p + j] *= width;
                        let w = (-2.0 * v[p + j]).exp() + KAPPA;
                        v[j] = KAPPA * Self::obs(j) / w + v[j] / w.sqrt();
                    }
                    linalg::matvec(&self.a, d, d, &v)
                })
                .collect()
        }
    }

    fn stream(seed: u64) -> Substream {
        Substream::new(seed, PhaseDomain::Pilot, 0, 0)
    }

    fn fit(model: &Hierarchy) -> ChildFunnels {
        ChildFunnels::fit(&model.points(400, 1.0, 2), &|x| Some(model.grad(x))).expect("a fit")
    }

    #[test]
    fn finds_every_child_in_any_coordinates() {
        let model = Hierarchy::new(6, 3);
        let found = fit(&model);
        assert_eq!(found.n_children(), 6);
        let (before, after) = found.spread();
        assert!(after < 0.1 * before, "{before} -> {after}");
        let spent = model.evals.load(Ordering::Relaxed) as u64;
        assert!(spent <= fit_evals(model.d), "{spent} evaluations");
        for x in model.points(50, 1.0, 3) {
            let mut back = vec![0.0; model.d];
            found.forward_into(&found.inverse(&x), &mut back);
            for (a, b) in x.iter().zip(&back) {
                assert!((a - b).abs() < 1e-8, "{a} {b}");
            }
        }
    }

    #[test]
    fn children_have_unit_scale_even_deep_in_the_neck() {
        let model = Hierarchy::new(6, 3);
        let found = fit(&model);
        let (d, p) = (model.d, model.p);
        for depth in [0.0, -3.0, -6.0] {
            for j in 0..p {
                let mut v = vec![0.0; d];
                v[p + j] = depth;
                let mut u = found.inverse(&linalg::matvec(&model.a, d, d, &v));
                let pulled = |u: &[f64]| {
                    let (mut x, mut g) = (vec![0.0; d], vec![0.0; d]);
                    found.forward_into(u, &mut x);
                    found.pullback_grad_into(u, &model.grad(&x), &mut g);
                    g
                };
                for k in 0..p {
                    let h = 1e-3;
                    u[k] += h;
                    let above = pulled(&u)[k];
                    u[k] -= 2.0 * h;
                    let below = pulled(&u)[k];
                    u[k] += h;
                    let precision = (below - above) / (2.0 * h);
                    assert!(
                        (0.4..2.5).contains(&precision),
                        "child {k} at depth {depth} of {j}: {precision}"
                    );
                }
            }
        }
    }

    #[test]
    fn pullback_is_the_gradient_of_the_transported_density() {
        let model = Hierarchy::new(4, 2);
        let found = fit(&model);
        let log_density = |u: &[f64]| {
            let mut x = vec![0.0; model.d];
            let log_det = found.forward_into(u, &mut x);
            model.log_density(&x) + log_det
        };
        for x in model.points(5, 1.0, 4) {
            let mut u = found.inverse(&x);
            let mut g = vec![0.0; model.d];
            found.pullback_grad_into(&u, &model.grad(&x), &mut g);
            for (k, &g) in g.iter().enumerate() {
                let (at, h) = (u[k], 1e-5);
                u[k] = at + h;
                let above = log_density(&u);
                u[k] = at - h;
                let below = log_density(&u);
                u[k] = at;
                let slope = (above - below) / (2.0 * h);
                assert!(
                    (g - slope).abs() < 1e-4 * (1.0 + g.abs()),
                    "{k}: {g} {slope}"
                );
            }
        }
    }

    #[test]
    fn refit_finds_children_that_were_missed() {
        let model = Hierarchy::new(6, 3);
        let mut known = fit(&model);
        // Forget the last child: its coordinate becomes one more driver.
        known.n_children = 5;
        let points = model.points(400, 1.0, 5);
        let again = known
            .refit(&points, &|x| Some(model.grad(x)))
            .expect("a fit");
        assert_eq!(again.n_children(), 6);
    }

    #[test]
    fn only_a_refit_undoes_mild_funnels() {
        let model = Hierarchy::new(6, 3);
        let mut known = fit(&model);
        known.n_children = 5;
        let points = model.points(400, 0.55, 5);
        let grad = |x: &[f64]| Some(model.grad(x));
        assert!(ChildFunnels::fit(&points, &grad).is_none());
        let again = known.refit(&points, &grad).expect("a fit");
        let (spread, _) = again.spread();
        assert_eq!(again.n_children(), 6);
        assert!(6.0 * spread * spread < 1.0, "{spread}");
    }

    #[test]
    fn declines_a_gaussian_after_the_screen() {
        let d = 12;
        let evals = AtomicUsize::new(0);
        let mut rng = stream(6);
        let scale = |i: usize| 10f64.powi(i as i32 % 4);
        let points: Vec<Vec<f64>> = (0..200)
            .map(|_| (0..d).map(|i| scale(i) * rng.normal_f64()).collect())
            .collect();
        let found = ChildFunnels::fit(&points, &|x| {
            evals.fetch_add(1, Ordering::Relaxed);
            Some((0..d).map(|i| -x[i] / scale(i).powi(2)).collect())
        });
        assert!(found.is_none());
        assert_eq!(evals.into_inner(), SCREEN_POINTS * 2 * d);
    }

    #[test]
    fn gives_up_when_the_budget_is_spent() {
        let model = Hierarchy::new(6, 3);
        let points = model.points(400, 1.0, 2);
        fit(&model);
        let all = model.evals.swap(0, Ordering::Relaxed);
        for limit in [0, all / 8, all / 2] {
            model.evals.store(0, Ordering::Relaxed);
            let found = ChildFunnels::fit(&points, &|x| {
                (model.evals.load(Ordering::Relaxed) < limit).then(|| model.grad(x))
            });
            assert!(found.is_none(), "limit {limit} of {all}");
        }
    }

    #[test]
    fn faer_matmul_and_inverse_match_reference_across_thresholds() {
        let mut rng = stream(42);
        for &(m, k, n) in &[(7, 5, 6), (24, 20, 18), (40, 36, 32)] {
            let a: Vec<f64> = (0..m * k).map(|_| rng.normal_f64()).collect();
            let b: Vec<f64> = (0..k * n).map(|_| rng.normal_f64()).collect();
            let got = matmul(&a, &b, m, k, n);
            for i in 0..m {
                for j in 0..n {
                    let expected: f64 = (0..k).map(|t| a[i * k + t] * b[t * n + j]).sum();
                    assert!((got[i * n + j] - expected).abs() < 1e-11);
                }
            }
            let bt = transpose(&b, k, n);
            let got_t = matmul_t(&a, &bt, m, k, n);
            for (x, y) in got.iter().zip(&got_t) {
                assert!((x - y).abs() < 1e-11);
            }
        }
        for &n in &[5, 16, 36] {
            let mut a: Vec<f64> = (0..n * n).map(|_| 0.1 * rng.normal_f64()).collect();
            for i in 0..n {
                a[i * n + i] += 3.0;
            }
            let inv = inverse(a.clone(), n).expect("invertible");
            let prod = matmul(&a, &inv, n, n, n);
            for i in 0..n {
                for j in 0..n {
                    let target = if i == j { 1.0 } else { 0.0 };
                    assert!((prod[i * n + j] - target).abs() < 1e-10);
                }
            }
            // Singular matrix must return None on both paths.
            let mut sing = a;
            for j in 0..n {
                sing[j] = 0.0;
            }
            assert!(inverse(sing, n).is_none());
        }
    }

    #[test]
    fn round_robin_joint_diagonalize_recovers_shared_eigenbasis_all_paths() {
        let mut rng = stream(99);
        for &p in &[6_usize, 35, 68] {
            // Random orthogonal Q via Householder reflections.
            let mut q = vec![0.0; p * p];
            for i in 0..p {
                q[i * p + i] = 1.0;
            }
            for _ in 0..p {
                let v: Vec<f64> = (0..p).map(|_| rng.normal_f64()).collect();
                let scale = 2.0 / simd::dot(&v, &v);
                let qv = linalg::matvec(&q, p, p, &v);
                for (row, &qvi) in q.chunks_exact_mut(p).zip(&qv) {
                    simd::axpy(row, -scale * qvi, &v);
                }
            }
            let qt = transpose(&q, p, p);
            let mut mats: Vec<Vec<f64>> = (0..8)
                .map(|m_idx| {
                    let mut qd = q.clone();
                    for j in 0..p {
                        let lam = 0.5 + (((m_idx * 31 + j * 17) % 97) as f64) * 0.07;
                        for i in 0..p {
                            qd[i * p + j] *= lam;
                        }
                    }
                    let mut a = matmul(&qd, &qt, p, p, p);
                    for i in 0..p {
                        for j in 0..i {
                            let avg = 0.5 * (a[i * p + j] + a[j * p + i]);
                            a[i * p + j] = avg;
                            a[j * p + i] = avg;
                        }
                    }
                    a
                })
                .collect();
            let orig = mats.clone();
            let basis = joint_diagonalize(&mut mats, p);
            // Basis must be orthogonal.
            let bbt = matmul_t(&basis, &basis, p, p, p);
            for i in 0..p {
                for j in 0..p {
                    let target = if i == j { 1.0 } else { 0.0 };
                    assert!(
                        (bbt[i * p + j] - target).abs() < 1e-10,
                        "p={p} non-orthogonal at ({i},{j}): {}",
                        bbt[i * p + j]
                    );
                }
            }
            // Transformed matrices must match `basis * orig * basis^T` and be near-diagonal.
            for (k, m_orig) in orig.iter().enumerate() {
                let bm = matmul(&basis, m_orig, p, p, p);
                let diag_m = matmul_t(&bm, &basis, p, p, p);
                let mut off_sq = 0.0;
                let mut diag_sq = 0.0;
                for i in 0..p {
                    for j in 0..p {
                        assert!(
                            (diag_m[i * p + j] - mats[k][i * p + j]).abs() < 1e-8,
                            "p={p} k={k} mismatch at ({i},{j})"
                        );
                        if i == j {
                            diag_sq += diag_m[i * p + j].powi(2);
                        } else {
                            off_sq += diag_m[i * p + j].powi(2);
                        }
                    }
                }
                assert!(
                    off_sq < 1e-4 * diag_sq,
                    "p={p} k={k} off-diagonal residual too large: off_sq={off_sq} diag_sq={diag_sq}"
                );
            }
        }
    }

    #[test]
    fn skewed_non_gaussian_rejects_early_under_fit_budget() {
        // Independent Poisson-log factors `y_j * x_j - exp(x_j) - 0.5 * x_j^2`: Hessian varies
        // strongly (`1 + exp(x_j)`) so the 4-Hessian screen passes, yet third-derivative skew
        // rejects every coordinate during the 8-point round-0 screen without burning 40-point
        // probes across all directions.
        let d = 24;
        let evals = AtomicUsize::new(0);
        let mut rng = stream(77);
        let points: Vec<Vec<f64>> = (0..200)
            .map(|_| (0..d).map(|_| 0.9 * rng.normal_f64()).collect())
            .collect();
        let found = ChildFunnels::fit(&points, &|x| {
            evals.fetch_add(1, Ordering::Relaxed);
            Some(
                x.iter()
                    .enumerate()
                    .map(|(j, &xi)| {
                        let y = 1.0 + (j % 3) as f64;
                        y - xi.clamp(-10.0, 10.0).exp() - xi
                    })
                    .collect(),
            )
        });
        assert!(found.is_none());
        let spent = evals.into_inner() as u64;
        assert!(
            spent < fit_evals(d),
            "skewed non-Gaussian spent {spent} evals (budget estimate {})",
            fit_evals(d)
        );
    }

    /// The whole engine, checked against quadrature of the marginals of the log-scales.
    #[test]
    fn engine_samples_a_scale_for_each_child() {
        let model = Hierarchy::new(40, 3);
        let target = FnTarget::new(
            model.d,
            |x: &[f64]| model.log_density(x),
            |x: &[f64], g: &mut [f64]| {
                g.copy_from_slice(&model.grad(x));
                model.log_density(x)
            },
        );
        let config = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 1000,
            seed: 1,
            ..CascadeConfig::default()
        };
        let out = run_cascade(&target, &config);
        assert!(out.diagnostics.child_funnels == 40, "{:?}", out.diagnostics);
        let draws: Vec<Vec<f64>> = (out.chains.iter().flatten())
            .map(|x| linalg::matvec(&model.a_inv, model.d, model.d, x))
            .collect();
        for j in 0..model.p {
            let (mut mass, mut first, mut second) = (0.0, 0.0, 0.0);
            for k in -800..=800 {
                let l = f64::from(k) / 100.0;
                let var = (2.0 * l).exp() + KAPPA.recip();
                let density = (-0.5 * (l * l + Hierarchy::obs(j).powi(2) / var)).exp() / var.sqrt();
                mass += density;
                first += l * density;
                second += l * l * density;
            }
            let mean = first / mass;
            let sd = (second / mass - mean * mean).sqrt();
            let seen: Vec<f64> = draws.iter().map(|v| v[model.p + j]).collect();
            let seen_mean = seen.iter().sum::<f64>() / seen.len() as f64;
            assert!(
                (seen_mean - mean).abs() < 0.15 * sd,
                "{j}: {seen_mean} {mean}"
            );
            assert!(
                (sd_of(&seen) / sd - 1.0).abs() < 0.1,
                "{j}: {} {sd}",
                sd_of(&seen)
            );
        }
    }

    #[test]
    fn joint_diagonalize_blocked_preserves_orthogonality_congruence_and_determinism() {
        for &p in &[32_usize, 47, 64, 99] {
            let n_mats = 8;
            let mut rng = stream(10_000 + p as u64);
            // Random orthogonal ground-truth basis `Q` via QR of a Gaussian matrix.
            let g_mat = faer::Mat::from_fn(p, p, |_, _| rng.normal_f64());
            let q_faer = g_mat.qr().compute_Q();
            let mut q_true = vec![0.0_f64; p * p];
            for i in 0..p {
                for j in 0..p {
                    q_true[i * p + j] = q_faer[(i, j)];
                }
            }
            // Build `n_mats` commuting symmetric matrices `M_k = Q^T D_k Q` plus tiny noise.
            let mut orig_mats: Vec<Vec<f64>> = Vec::with_capacity(n_mats);
            for _ in 0..n_mats {
                let diag: Vec<f64> = (0..p).map(|_| rng.normal_f64().abs() + 0.5).collect();
                let mut dq = q_true.clone();
                for (i, row) in dq.chunks_exact_mut(p).enumerate() {
                    for v in row.iter_mut() {
                        *v *= diag[i];
                    }
                }
                // `Q^T (D Q)` = `matmul_t(Q^T, ...)` -> build directly via `q_true^T * dq`.
                let mut qt = vec![0.0_f64; p * p];
                for i in 0..p {
                    for j in 0..p {
                        qt[j * p + i] = q_true[i * p + j];
                    }
                }
                let mut m = matmul(&qt, &dq, p, p, p);
                // Symmetrize exactly.
                for i in 0..p {
                    for j in (i + 1)..p {
                        let v = 0.5 * (m[i * p + j] + m[j * p + i]);
                        m[i * p + j] = v;
                        m[j * p + i] = v;
                    }
                }
                orig_mats.push(m);
            }

            let off_diag_norm = |ms: &[Vec<f64>]| -> f64 {
                ms.iter()
                    .map(|m| {
                        let mut s = 0.0;
                        for i in 0..p {
                            for j in 0..p {
                                if i != j {
                                    s += m[i * p + j] * m[i * p + j];
                                }
                            }
                        }
                        s
                    })
                    .sum::<f64>()
                    .sqrt()
            };
            let before_off = off_diag_norm(&orig_mats);

            let mut par_mats = orig_mats.clone();
            let par_basis = joint_diagonalize(&mut par_mats, p);

            let mut ser_mats = orig_mats.clone();
            let ser_basis =
                crate::par::with_serial_execution(|| joint_diagonalize(&mut ser_mats, p));

            // 1. Bit-for-bit determinism across serial and parallel execution.
            assert_eq!(par_basis, ser_basis, "basis must be bit-identical at p={p}");
            assert_eq!(par_mats, ser_mats, "mats must be bit-identical at p={p}");

            // 2. Strict orthogonality `||B B^T - I||_max < 1e-12`.
            let bbt = matmul_t(&par_basis, &par_basis, p, p, p);
            let mut max_orth_err = 0.0_f64;
            for i in 0..p {
                for j in 0..p {
                    let want = if i == j { 1.0 } else { 0.0 };
                    max_orth_err = max_orth_err.max((bbt[i * p + j] - want).abs());
                }
            }
            assert!(
                max_orth_err < 1e-12,
                "orthogonality error {max_orth_err:e} at p={p}"
            );

            // 3. Exact congruence `||B M_orig B^T - M_final||_max < 1e-11` and symmetry.
            for (orig, final_m) in orig_mats.iter().zip(&par_mats) {
                let bm = matmul(&par_basis, orig, p, p, p);
                let bmbt = matmul_t(&bm, &par_basis, p, p, p);
                let mut max_cong_err = 0.0_f64;
                let mut max_sym_err = 0.0_f64;
                for i in 0..p {
                    for j in 0..p {
                        max_cong_err =
                            max_cong_err.max((bmbt[i * p + j] - final_m[i * p + j]).abs());
                        max_sym_err =
                            max_sym_err.max((final_m[i * p + j] - final_m[j * p + i]).abs());
                    }
                }
                assert!(
                    max_cong_err < 1e-11,
                    "congruence error {max_cong_err:e} at p={p}"
                );
                assert!(
                    max_sym_err < 1e-14,
                    "symmetry error {max_sym_err:e} at p={p}"
                );
            }

            // 4. Strong off-diagonal reduction on jointly diagonalizable matrices.
            let after_off = off_diag_norm(&par_mats);
            assert!(
                after_off < 1e-2 * before_off,
                "expected off-diagonal reduction at p={p}: before={before_off:e}, after={after_off:e}"
            );
        }
    }

    #[test]
    fn prefilter_prunes_constant_curvature_and_preserves_rotated_multidriver_funnel_16d() {
        // ---- Part A: Constant-curvature coordinate pruning under dense orthogonal rotation.
        // Embed 8 varying funnel children + 40 constant-curvature coordinates (p = 48) under a
        // dense orthogonal rotation Q, with EQUAL mean precision (= 1.0) across all 48 coords so
        // `mean(H) = I_48` mixes every child across all basis vectors. `prefilter_varying_subspace`
        // must project p = 48 -> r = 8 BEFORE Jacobi and recover all 8 rotated child covectors!
        let n_vary = 8_usize;
        let n_const = 40_usize;
        let p = n_vary + n_const;
        let d = p + 4;
        let mut rng = stream(91_001);
        let q_mat = faer::Mat::from_fn(p, p, |_, _| rng.normal_f64())
            .qr()
            .compute_Q();
        let mut q = vec![0.0_f64; p * p];
        for i in 0..p {
            for j in 0..p {
                q[i * p + j] = q_mat[(i, j)];
            }
        }
        // Build 24 synthetic Hessians in `R^d` whose top-left `p x p` block is
        // `Q diag(w_1(i), ..., w_8(i), 1, ..., 1) Q^T` with `mean_i(w_a(i)) = 1.0`.
        let m = HESSIAN_POINTS;
        let mut weights = vec![vec![1.0_f64; p]; m];
        for a in 0..n_vary {
            let mut raw_w = Vec::with_capacity(m);
            for _ in 0..m {
                raw_w.push((1.2 * rng.normal_f64()).exp());
            }
            let mean_w = raw_w.iter().sum::<f64>() / (m as f64);
            for i in 0..m {
                weights[i][a] = raw_w[i] / mean_w;
            }
        }
        let mut hess_mats: Vec<Vec<f64>> = Vec::with_capacity(m);
        for w in &weights {
            let mut h = vec![0.0_f64; d * d];
            for r in 0..p {
                for c in 0..=r {
                    let mut s = 0.0_f64;
                    for k in 0..p {
                        s += q[r * p + k] * w[k] * q[c * p + k];
                    }
                    h[r * d + c] = s;
                    h[c * d + r] = s;
                }
            }
            for j in p..d {
                h[j * d + j] = 0.05;
            }
            hess_mats.push(h);
        }
        let mean_h = mean_of(&hess_mats);
        let (vals, vecs) = eigenvectors(&mean_h, d);
        let stiff = &vecs[..p * d];
        let raw_proj: Vec<Vec<f64>> = hess_mats
            .iter()
            .map(|h| {
                let uh = matmul(stiff, h, p, d, d);
                matmul_t_sym(&uh, stiff, p, d)
            })
            .collect();
        let (r_kept, _v_mat) =
            prefilter_varying_subspace(&raw_proj, &vals, p).expect("prefilter must succeed");
        assert_eq!(
            r_kept, n_vary,
            "prefilter must prune all {n_const} constant-curvature coords and keep exactly {n_vary}, got {r_kept}"
        );

        let inv_mean = inverse(mean_h, d).expect("SPD mean");
        let children = common_eigenvectors(&hess_mats, &(vals, vecs), &inv_mean, p, d)
            .expect("common_eigenvectors must recover rotated subspace");
        assert_eq!(children.n, n_vary);
        for a in 0..n_vary {
            let mut true_c = vec![0.0_f64; d];
            for r in 0..p {
                true_c[r] = q[r * p + a];
            }
            let best_cos = (0..children.n)
                .map(|j| {
                    let row = &children.covectors[j * d..(j + 1) * d];
                    simd::dot(row, &true_c).abs()
                })
                .fold(0.0_f64, f64::max);
            assert!(
                best_cos > 0.995,
                "rotated child {a} not recovered after prefilter: best_cos={best_cos:.4}"
            );
        }

        // ---- Part B: Rotated multidriver 16D funnel (`val_rotated_multidriver_funnel_16d` idiom)
        // 8 children on 4 independent scale drivers + 4 constant-curvature Gaussian coords (d = 16),
        // with shrunken children (`sigma_j = 0.05 * exp(t_{j/2})`, narrower than drivers) mixed by
        // a dense orthogonal rotation Q.
        let d16 = 16_usize;
        let q16_mat = faer::Mat::from_fn(d16, d16, |_, _| rng.normal_f64())
            .qr()
            .compute_Q();
        let mut q16 = vec![0.0_f64; d16 * d16];
        let mut q16_t = vec![0.0_f64; d16 * d16];
        for i in 0..d16 {
            for j in 0..d16 {
                q16[i * d16 + j] = q16_mat[(i, j)];
                q16_t[j * d16 + i] = q16_mat[(i, j)];
            }
        }
        // Unrotated coordinates u = [y_0..y_7 (8 children), t_0..t_3 (4 drivers), c_0..c_3 (4 const)].
        // Child j depends on driver j / 2: y_j | t_{j/2} ~ N(0, (0.05 * exp(t_{j/2}))^2),
        // t_k ~ N(0, 1), with weak likelihood precision `0.5 / 0.05^2 = 200` on y_j.
        let child_scale = 0.05_f64;
        let inv_s2 = 1.0 / (child_scale * child_scale);
        let grad_rot = |x: &[f64]| -> Option<Vec<f64>> {
            let u = linalg::matvec(&q16_t, d16, d16, x);
            let mut gu = vec![0.0_f64; d16];
            for k in 0..4 {
                let t = u[8 + k];
                let w = (-2.0 * t).exp() * inv_s2;
                if !w.is_finite() {
                    return None;
                }
                let mut gt = -t;
                for sub in 0..2 {
                    let j = 2 * k + sub;
                    let y = u[j];
                    gu[j] = -(w + 0.5 * inv_s2) * y;
                    gt += -1.0 + w * y * y;
                }
                gu[8 + k] = gt;
            }
            for c in 12..16 {
                gu[c] = -u[c];
            }
            let gx = linalg::matvec(&q16, d16, d16, &gu);
            gx.iter().all(|v| v.is_finite()).then_some(gx)
        };
        let mut pts16 = Vec::with_capacity(400);
        for _ in 0..400 {
            let mut u = vec![0.0_f64; d16];
            for k in 0..4 {
                let t = rng.normal_f64();
                let w = (-2.0 * t).exp() * inv_s2;
                let sd = (w + 0.5 * inv_s2).recip().sqrt();
                u[8 + k] = t;
                u[2 * k] = sd * rng.normal_f64();
                u[2 * k + 1] = sd * rng.normal_f64();
            }
            for item in &mut u[12..16] {
                *item = rng.normal_f64();
            }
            pts16.push(linalg::matvec(&q16, d16, d16, &u));
        }
        let fitted = ChildFunnels::fit(&pts16, &grad_rot)
            .expect("ChildFunnels must preserve rotated 16D multidriver funnel");
        assert_eq!(
            fitted.n_children(),
            8,
            "expected all 8 rotated children recovered, got {}",
            fitted.n_children()
        );
        let (before, after) = fitted.spread();
        assert!(
            after < 0.1 * before,
            "expected >10x spread reduction on rotated 16D funnel: before={before:.3}, after={after:.3}"
        );
    }
}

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

use faer::linalg::solvers::DenseSolveCore;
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
        eigenvectors(&matmul_t(&wh, &whiten, d, d, d), d).0[0] > 2.0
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
    let log_vals = eigenvectors(&mean_of(&logs), d).0;
    let fall = |k: usize| log_vals[k - 1] - log_vals[k];
    let mut ends: Vec<usize> = (1..d.min(MAX_CHILDREN + 1)).collect();
    ends.sort_by(|&a, &b| fall(b).total_cmp(&fall(a)));
    ends.truncate(SPECTRAL_FALLS);
    let spectrum = eigenvectors(mean, d);
    let mut best = (0, None);
    for found in par_map(ends.len(), |k| {
        let children = common_eigenvectors(hess, &spectrum, ends[k], d)?;
        let clean = is_clean(hess, &children, d);
        Some((clean.iter().filter(|&&c| c).count(), children))
    })
    .into_iter()
    .flatten()
    {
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
        let between = matmul_t(&hd, &children.directions, p, d, p);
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

/// Common eigenvectors of the Hessians in the leading `p` dimensions of the spectrum of their mean.
#[allow(clippy::cast_precision_loss)]
fn common_eigenvectors(
    hess: &[Vec<f64>],
    (vals, vecs): &(Vec<f64>, Vec<f64>),
    p: usize,
    d: usize,
) -> Option<Children> {
    // The arithmetic mean is a sum over children, so its leading eigenvectors span them.
    let stiff = &vecs[..p * d];
    let mut reduced: Vec<Vec<f64>> = par_map(hess.len(), |i| {
        let uh = matmul(stiff, &hess[i], p, d, d);
        let mut k = matmul_t(&uh, stiff, p, d, p);
        let trace: f64 = (0..p).map(|j| k[j * p + j]).sum();
        k.iter_mut().for_each(|v| *v /= trace);
        k
    });
    // Whiten by the mean, so that the common eigenvectors are orthogonal.
    let (rv, re) = eigenvectors(&mean_of(&reduced), p);
    if !(rv[0].is_finite() && rv[p - 1] > 0.0) {
        return None;
    }
    let mut whiten = re.clone();
    let mut unwhiten = re;
    for (k, v) in rv.iter().enumerate() {
        let r = v.sqrt();
        whiten[k * p..(k + 1) * p].iter_mut().for_each(|a| *a /= r);
        unwhiten[k * p..(k + 1) * p]
            .iter_mut()
            .for_each(|a| *a *= r);
    }
    reduced = par_map(reduced.len(), |i| {
        let wk = matmul(&whiten, &reduced[i], p, p, p);
        let mut k = matmul_t(&wk, &whiten, p, p, p);
        let trace: f64 = (0..p).map(|j| k[j * p + j]).sum();
        k.iter_mut().for_each(|v| *v /= trace);
        k
    });
    let rotation = joint_diagonalize(&mut reduced, p);
    let mut covectors = matmul(&matmul(&rotation, &unwhiten, p, p, p), stiff, p, p, d);
    for row in covectors.chunks_exact_mut(d) {
        let norm = simd::dot(row, row).sqrt();
        row.iter_mut().for_each(|v| *v /= norm);
    }
    // On average the children do not move with the drivers: M⁻¹ Cᵀ (C M⁻¹ Cᵀ)⁻¹.
    let inv_mean = linalg::eig_rebuild(vals, &transpose(vecs, d, d), d, |v| {
        v.abs().max(1e-10 * vals[0]).recip()
    });
    let raw = matmul(&covectors, &inv_mean, p, d, d);
    let mut children = Children {
        n: p,
        covectors,
        directions: raw,
    };
    children.normalize(d)?;
    (children.directions.iter().all(|v| v.is_finite())).then_some(children)
}

/// `ln |a|` of a symmetric matrix.
fn log_abs(a: &[f64], n: usize) -> Vec<f64> {
    let (vals, vecs) = eigenvectors(a, n);
    let largest = vals.iter().fold(1e-300, |m: f64, v| m.max(v.abs()));
    linalg::eig_rebuild(&vals, &transpose(&vecs, n, n), n, |v| {
        v.abs().max(1e-12 * largest).ln()
    })
}

/// Cache-blocked transpose of a `p x p` row-major square matrix `src` into `dst`.
fn transpose_square_into(src: &[f64], dst: &mut [f64], p: usize) {
    const TILE: usize = 16;
    for ii in (0..p).step_by(TILE) {
        let i_end = (ii + TILE).min(p);
        for jj in (0..p).step_by(TILE) {
            let j_end = (jj + TILE).min(p);
            for i in ii..i_end {
                let row_i = &src[i * p..];
                for j in jj..j_end {
                    dst[j * p + i] = row_i[j];
                }
            }
        }
    }
}

/// Jacobi rotations that make all `mats` (symmetric, `p x p`) as diagonal as possible at once.
/// Returns the common eigenvectors as rows.
///
/// Uses a round-robin (Brent–Luk) cyclic schedule so each round applies up to `p / 2` mutually
/// disjoint Givens rotations per matrix. For `p >= 32`, exploits symmetry via
/// `R m R^T = R (R m)^T` using contiguous SIMD-vectorizable row rotations and tiled transposes,
/// and parallelizes across the independent matrices for `p >= 64` (preserving bit-exact
/// determinism because rotation angles and `basis` are updated deterministically in order).
fn joint_diagonalize(mats: &mut [Vec<f64>], p: usize) -> Vec<f64> {
    /// Below this angle a rotation changes less than the refinement that follows.
    const MIN_ANGLE: f64 = 1e-3;
    const SWEEPS: usize = 6;
    let mut basis = vec![0.0; p * p];
    for j in 0..p {
        basis[j * p + j] = 1.0;
    }
    if p < 2 {
        return basis;
    }
    let n_slots = p + (p & 1);
    let half = n_slots / 2;
    let mut order: Vec<usize> = (0..n_slots).collect();
    let mut active: Vec<(usize, usize, f64, f64)> = Vec::with_capacity(half);
    let mut scratches: Vec<Vec<f64>> = if p >= 32 {
        (0..mats.len()).map(|_| vec![0.0; p * p]).collect()
    } else {
        Vec::new()
    };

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
                if p >= 64 {
                    let active_ref = &active;
                    let mut pairs: Vec<(&mut Vec<f64>, &mut Vec<f64>)> =
                        mats.iter_mut().zip(scratches.iter_mut()).collect();
                    par_for_each_mut(&mut pairs, |_, (m, scratch)| {
                        for &(i, j, c, s) in active_ref {
                            rotate_rows(m, p, i, j, c, s);
                        }
                        transpose_square_into(m, scratch, p);
                        for &(i, j, c, s) in active_ref {
                            rotate_rows(scratch, p, i, j, c, s);
                        }
                        core::mem::swap(*m, *scratch);
                    });
                } else if p >= 32 {
                    for (m, scratch) in mats.iter_mut().zip(scratches.iter_mut()) {
                        for &(i, j, c, s) in &active {
                            rotate_rows(m, p, i, j, c, s);
                        }
                        transpose_square_into(m, scratch, p);
                        for &(i, j, c, s) in &active {
                            rotate_rows(scratch, p, i, j, c, s);
                        }
                        core::mem::swap(m, scratch);
                    }
                } else {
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
            }
            order[1..].rotate_right(1);
        }
        if !rotated {
            break;
        }
    }
    basis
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
        return out;
    }
    for (row, ar) in out.chunks_exact_mut(cols).zip(a.chunks_exact(inner)) {
        simd::gemv_row_major(b, cols, inner, ar, row);
    }
    out
}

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
        let mat = faer::Mat::from_fn(n, n, |i, j| a[i * n + j]);
        let lu = mat.partial_piv_lu();
        let u = lu.U();
        for i in 0..n {
            let piv = u[(i, i)];
            if !piv.is_finite() || piv == 0.0 {
                return None;
            }
        }
        let inv_mat = lu.inverse();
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
}

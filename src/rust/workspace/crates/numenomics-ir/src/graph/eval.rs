//! The four evaluation semantics of a [`FactorGraph`] (plus 1D ray jets).

use core::ops::Range;

use super::expr::SlotSource;
use super::{FactorGraph, FactorKind, factor};
use crate::error::{IrError, IrResult};
use crate::interval::{Interval, RayQuantity, RayTaylor1, TaylorJet2};
use crate::planner::gaussian::MarginalAdjoint;
use crate::scalar::{Dual, Jet2, Real};
use crate::schema::{SupportConstraint, VarType};

/// Full slot vector source.
pub(crate) struct VecSource<'a, T> {
    pub(crate) slots: &'a [T],
    pub(crate) disc: &'a [i64],
    pub(crate) graph: &'a FactorGraph,
}

impl<T: Real> SlotSource<T> for VecSource<'_, T> {
    fn slot(&self, s: usize) -> T {
        self.slots[s].clone()
    }
    fn disc(&self, s: usize) -> i64 {
        self.graph.disc_value(self.disc, s)
    }
}

/// `f64` base slots with one block's slots overridden by jets.
struct JetSource<'a> {
    base: &'a [f64],
    range: Range<usize>,
    jets: &'a [Jet2<f64>],
    disc: &'a [i64],
    graph: &'a FactorGraph,
}

impl SlotSource<Jet2<f64>> for JetSource<'_> {
    fn slot(&self, s: usize) -> Jet2<f64> {
        if self.range.contains(&s) {
            self.jets[s - self.range.start]
        } else {
            Jet2::constant(self.base[s])
        }
    }
    fn disc(&self, s: usize) -> i64 {
        self.graph.disc_value(self.disc, s)
    }
}

/// `f64` base slots with the slots of one coordinate's transform overridden by duals.
struct DualSource<'a> {
    base: &'a [f64],
    range: Range<usize>,
    duals: &'a [Dual<f64>],
    disc: &'a [i64],
    graph: &'a FactorGraph,
}

impl SlotSource<Dual<f64>> for DualSource<'_> {
    fn slot(&self, s: usize) -> Dual<f64> {
        if self.range.contains(&s) {
            self.duals[s - self.range.start]
        } else {
            Dual::constant(self.base[s])
        }
    }
    fn disc(&self, s: usize) -> i64 {
        self.graph.disc_value(self.disc, s)
    }
}

/// `true` for transforms acting coordinate-wise (slot `i` depends on coordinate `i` only),
/// so one coordinate's tangent is carried by a single slot.
const fn elementwise(ty: &VarType) -> bool {
    matches!(
        ty,
        VarType::Continuous
            | VarType::DiracAtom { .. }
            | VarType::Constrained(
                SupportConstraint::LowerBound(_)
                    | SupportConstraint::UpperBound(_)
                    | SupportConstraint::Bounded { .. }
            )
    )
}

impl FactorGraph {
    /// Discrete value of discrete slot `s` from the assignment vector.
    pub(crate) fn disc_value(&self, disc: &[i64], s: usize) -> i64 {
        let b = &self.blocks[self.slot_block[s]];
        b.disc_offset
            .and_then(|o| disc.get(o + s - b.con_offset).copied())
            .unwrap_or(i64::MIN)
    }

    fn check_inputs(&self, theta_len: usize, disc: &[i64]) -> IrResult<()> {
        if theta_len != self.n_unc {
            return Err(IrError::DimensionMismatch {
                expected: self.n_unc,
                actual: theta_len,
            });
        }
        if disc.len() != self.n_disc {
            return Err(IrError::DimensionMismatch {
                expected: self.n_disc,
                actual: disc.len(),
            });
        }
        Ok(())
    }

    fn discrete_in_support(&self, disc: &[i64]) -> bool {
        self.blocks.iter().all(|b| {
            b.disc_offset.is_none_or(|o| {
                disc[o..o + b.con_dim]
                    .iter()
                    .all(|&v| b.ty.discrete_in_support(v))
            })
        })
    }

    /// Constrain every block generically; returns `(slots, sum of log-Jacobians)`.
    ///
    /// # Errors
    /// Returns [`IrError::DimensionMismatch`] on bad input lengths.
    pub fn constrain_generic<T: Real>(&self, theta: &[T], disc: &[i64]) -> IrResult<(Vec<T>, T)> {
        self.check_inputs(theta.len(), disc)?;
        let mut slots = vec![T::cst(0.0); self.n_con];
        let mut lj = T::cst(0.0);
        for b in &self.blocks {
            if let Some(o) = b.disc_offset {
                for i in 0..b.con_dim {
                    #[allow(clippy::cast_precision_loss)]
                    let v = disc[o + i] as f64;
                    slots[b.con_offset + i] = T::cst(v);
                }
                continue;
            }
            lj = lj + b.ty.constrain(&theta[b.coords()], &mut slots[b.slots()]);
        }
        Ok((slots, lj))
    }

    fn eval_factor_f64(&self, fi: usize, src: &dyn SlotSource<f64>) -> IrResult<f64> {
        let f = &self.factors[fi];
        if let FactorKind::GaussianMarginal(spec) = &f.kind {
            return crate::planner::gaussian::marginal_log_density_f64_with_fast_path(
                spec,
                self.gaussian_fast_path(fi),
                src,
            );
        }
        factor::log_density(f, src)
    }

    fn sum_factors_f64(&self, slots: &[f64], disc: &[i64], start: f64) -> IrResult<f64> {
        let src = VecSource {
            slots,
            disc,
            graph: self,
        };
        let mut total = start;
        for fi in 0..self.factors.len() {
            total += self.eval_factor_f64(fi, &src)?;
        }
        Ok(total)
    }

    fn eval_factor<T: Real>(&self, fi: usize, src: &dyn SlotSource<T>) -> IrResult<T> {
        let f = &self.factors[fi];
        if let FactorKind::GaussianMarginal(spec) = &f.kind {
            return crate::planner::gaussian::marginal_log_density_with_fast_path(
                spec,
                self.gaussian_fast_path(fi),
                src,
            );
        }
        factor::log_density(f, src)
    }

    fn sum_factors<T: Real>(&self, slots: &[T], disc: &[i64], start: T) -> IrResult<T> {
        let src = VecSource {
            slots,
            disc,
            graph: self,
        };
        let mut total = start;
        for fi in 0..self.factors.len() {
            total = total + self.eval_factor(fi, &src)?;
        }
        Ok(total)
    }

    /// Semantics 1: log-density at unconstrained `theta` (continuous-only graphs).
    ///
    /// Returns `-inf` outside the support; `NaN` signals a numerical fault.
    ///
    /// # Errors
    /// Returns dimension errors or [`IrError::SemanticsUnavailable`] for opaque leaves
    /// without a backend.
    pub fn eval_log_density(&self, theta: &[f64]) -> IrResult<f64> {
        self.eval_log_density_mixed(theta, &[])
    }

    /// Semantics 1 with a discrete assignment.
    ///
    /// # Errors
    /// See [`FactorGraph::eval_log_density`].
    pub fn eval_log_density_mixed(&self, theta: &[f64], disc: &[i64]) -> IrResult<f64> {
        let (slots, lj) = self.constrain_generic(theta, disc)?;
        if !self.discrete_in_support(disc) {
            return Ok(f64::NEG_INFINITY);
        }
        self.sum_factors_f64(&slots, disc, lj)
    }

    /// Log-density restricted to a subset of factors (plus no Jacobian); used by planners.
    ///
    /// # Errors
    /// See [`FactorGraph::eval_log_density`].
    pub fn eval_factor_subset(
        &self,
        theta: &[f64],
        disc: &[i64],
        factors: &[usize],
    ) -> IrResult<f64> {
        let (slots, _) = self.constrain_generic(theta, disc)?;
        let src = VecSource {
            slots: &slots,
            disc,
            graph: self,
        };
        let mut total = 0.0;
        for &f in factors {
            total += self.eval_factor_f64(f, &src)?;
        }
        Ok(total)
    }

    /// Semantics 2: log-density and exact gradient.
    ///
    /// One reverse sweep per factor, so the cost does not grow with the number of coordinates
    /// a factor reads: tape factors go through `factor::reverse_grad` and planner Gaussian
    /// marginals through their analytic adjoint (one `f64` Cholesky per marginal and call).
    /// Factors without a reverse rule use forward mode ([`Dual`]) per coordinate. The value
    /// comes from the same pass. Outside the support (non-finite value) the gradient is zero.
    ///
    /// # Errors
    /// See [`FactorGraph::eval_log_density`]; opaque leaves need a gradient extension.
    pub fn eval_log_density_grad(&self, theta: &[f64], grad: &mut [f64]) -> IrResult<f64> {
        self.eval_log_density_grad_mixed(theta, &[], grad)
    }

    /// Log-density and the partial derivatives for a subset of coordinates only:
    /// `out[i] = d ln p / d theta[coords[i]]` (continuous-only graphs).
    ///
    /// Only the factors touching `coords` are differentiated, so a small block inside a
    /// large graph costs `O(|coords|)` factor-local passes plus one primal sweep.
    ///
    /// # Errors
    /// Returns [`IrError::DimensionMismatch`] if `theta.len() != dim()`,
    /// `out.len() != coords.len()`, or a coordinate is `>= dim()` (reported as
    /// `actual = coord + 1`); otherwise see [`FactorGraph::eval_log_density_grad`].
    pub fn eval_subset_grad_coords(
        &self,
        theta: &[f64],
        coords: &[usize],
        out: &mut [f64],
    ) -> Result<f64, IrError> {
        self.eval_subset_grad_coords_mixed(theta, &[], coords, out)
    }

    /// [`FactorGraph::eval_subset_grad_coords`] with a discrete assignment.
    ///
    /// # Errors
    /// See [`FactorGraph::eval_subset_grad_coords`].
    pub fn eval_subset_grad_coords_mixed(
        &self,
        theta: &[f64],
        disc: &[i64],
        coords: &[usize],
        out: &mut [f64],
    ) -> IrResult<f64> {
        if out.len() != coords.len() {
            return Err(IrError::DimensionMismatch {
                expected: coords.len(),
                actual: out.len(),
            });
        }
        if let Some(&c) = coords.iter().find(|&&c| c >= self.n_unc) {
            return Err(IrError::DimensionMismatch {
                expected: self.n_unc,
                actual: c + 1,
            });
        }
        self.grad_first_order(theta, disc, Some(coords), out)
    }

    /// Block owning unconstrained coordinate `c < n_unc` (blocks are laid out in order).
    fn coord_block(&self, c: usize) -> usize {
        self.blocks
            .partition_point(|b| b.unc_offset + b.unc_dim <= c)
    }

    /// First-order engine shared by the full and subset gradients (`coords = None` means
    /// every coordinate, in order).
    fn grad_first_order(
        &self,
        theta: &[f64],
        disc: &[i64],
        coords: Option<&[usize]>,
        out: &mut [f64],
    ) -> IrResult<f64> {
        let (base, lj) = self.constrain_generic(theta, disc)?;
        if !self.discrete_in_support(disc) {
            out.fill(0.0);
            return Ok(f64::NEG_INFINITY);
        }
        match self.first_order_pass(theta, disc, &base, lj, coords, out) {
            Ok(val) => {
                if !val.is_finite() {
                    out.fill(0.0);
                }
                Ok(val)
            }
            // Value-first contract: outside the support the gradient is zero and
            // derivative-only failures (e.g. a leaf without a gradient) are moot.
            Err(err) => {
                let val = self.sum_factors_f64(&base, disc, lj)?;
                if val.is_finite() {
                    Err(err)
                } else {
                    out.fill(0.0);
                    Ok(val)
                }
            }
        }
    }

    fn first_order_pass(
        &self,
        theta: &[f64],
        disc: &[i64],
        base: &[f64],
        lj: f64,
        coords: Option<&[usize]>,
        out: &mut [f64],
    ) -> IrResult<f64> {
        let n_factors = self.factors.len();
        let mut vals: Vec<Option<f64>> = vec![None; n_factors];
        let f64_src = VecSource {
            slots: base,
            disc,
            graph: self,
        };
        // Reverse sweep, once per factor in factor order (so a subset accumulates the slot
        // adjoints it reads in the same order as the full gradient, bit for bit). Factors
        // without a reverse rule stay in `forward` and are differentiated per coordinate.
        let mut needed = vec![coords.is_none(); n_factors];
        for &j in coords.unwrap_or(&[]) {
            for &fi in &self.coord_factors[j] {
                needed[fi] = true;
            }
        }
        let mut slot_adj = vec![0.0_f64; base.len()];
        let mut forward = vec![false; n_factors];
        let mut adjoints: Vec<Option<MarginalAdjoint>> =
            core::iter::repeat_with(|| None).take(n_factors).collect();
        for (fi, f) in self.factors.iter().enumerate() {
            if !needed[fi] || f.scope.is_empty() {
                continue;
            }
            if let FactorKind::GaussianMarginal(spec) = &f.kind {
                let adj = MarginalAdjoint::new_with_fast_path(
                    spec,
                    self.gaussian_fast_path(fi),
                    &f64_src,
                )?;
                vals[fi] = Some(adj.value);
                // A declined reverse pass leaves `slot_adj` untouched.
                if !adj.try_slot_grads(spec, &f64_src, &mut slot_adj)? {
                    forward[fi] = true;
                    adjoints[fi] = Some(adj);
                }
            } else if let Some(v) = factor::reverse_grad(f, &f64_src, &mut slot_adj)? {
                vals[fi] = Some(v);
            } else {
                forward[fi] = true;
            }
        }
        let any_forward = forward.contains(&true);
        let mut seeds: Vec<Dual<f64>> = Vec::new();
        let mut slots: Vec<Dual<f64>> = Vec::new();
        for (i, o) in out.iter_mut().enumerate() {
            let j = coords.map_or(i, |c| c[i]);
            let b = &self.blocks[self.coord_block(j)];
            let local = j - b.unc_offset;
            let coord_has_forward =
                any_forward && self.coord_factors[j].iter().any(|&fi| forward[fi]);
            // Closed-form VJP for `Ordered` when no factor on `j` needs forward duals:
            // avoids `O(K^2)` `exp` calls across the cutpoint block while staying bit-identical
            // between full and subset gradients.
            if !coord_has_forward
                && matches!(b.ty, VarType::Constrained(SupportConstraint::Ordered))
            {
                let (mut d, t) = if local == 0 {
                    (0.0, 1.0)
                } else {
                    (1.0, theta[j].exp())
                };
                if t != 0.0 {
                    for s in (b.con_offset + local)..(b.con_offset + b.con_dim) {
                        d += slot_adj[s] * t;
                    }
                }
                *o = d;
                continue;
            }
            // Seed the transform: one coordinate for element-wise types, else the block.
            let (range, ljd) = if elementwise(&b.ty) {
                seeds.clear();
                seeds.push(Dual::seed(theta[j], 1.0));
                slots.clear();
                slots.push(Dual::constant(0.0));
                let ljd = b.ty.constrain(&seeds, &mut slots);
                let s = b.con_offset + local;
                (s..s + 1, ljd)
            } else {
                seeds.clear();
                let seed = |k: usize| if k == local { 1.0 } else { 0.0 };
                seeds.extend((0..b.unc_dim).map(|k| Dual::seed(theta[b.unc_offset + k], seed(k))));
                slots.clear();
                slots.resize(b.con_dim, Dual::constant(0.0));
                let ljd = b.ty.constrain(&seeds, &mut slots);
                (b.slots(), ljd)
            };
            let start = range.start;
            let src = DualSource {
                base,
                range: range.clone(),
                duals: &slots,
                disc,
                graph: self,
            };
            let active = |s: usize| range.contains(&s) && slots[s - start].d != 0.0;
            let mut d = ljd.d;
            for s in range.clone() {
                let t = slots[s - start].d;
                if t != 0.0 {
                    d += slot_adj[s] * t;
                }
            }
            if any_forward {
                for &fi in self.coord_factors[j].iter().filter(|&&fi| forward[fi]) {
                    let f = &self.factors[fi];
                    if let (FactorKind::GaussianMarginal(spec), Some(adj)) =
                        (&f.kind, adjoints[fi].as_mut())
                    {
                        d += adj.directional(spec, &src, &active)?;
                    } else {
                        let r = factor::log_density(f, &src)?;
                        if vals[fi].is_none() {
                            vals[fi] = Some(r.v);
                        }
                        d += r.d;
                    }
                }
            }
            *o = d;
        }
        // Same summation order as `sum_factors_f64`: the value matches `eval_log_density`.
        let mut total = lj;
        for (fi, v) in vals.iter().enumerate() {
            total += match v {
                Some(v) => *v,
                None => self.eval_factor_f64(fi, &f64_src)?,
            };
        }
        Ok(total)
    }

    /// Semantics 2 with a discrete assignment.
    ///
    /// # Errors
    /// See [`FactorGraph::eval_log_density_grad`].
    pub fn eval_log_density_grad_mixed(
        &self,
        theta: &[f64],
        disc: &[i64],
        grad: &mut [f64],
    ) -> IrResult<f64> {
        if grad.len() != self.n_unc {
            return Err(IrError::DimensionMismatch {
                expected: self.n_unc,
                actual: grad.len(),
            });
        }
        self.grad_first_order(theta, disc, None, grad)
    }

    /// Semantics 3: value, gradient, and Hessian diagonal (second-order jets).
    ///
    /// # Errors
    /// See [`FactorGraph::eval_log_density`]; opaque leaves need gradient + HVP extensions.
    pub fn eval_taylor_jet(&self, theta: &[f64]) -> IrResult<TaylorJet2> {
        self.taylor_jet_impl(theta, &[])
    }

    /// Semantics 3 with a discrete assignment.
    ///
    /// # Errors
    /// See [`FactorGraph::eval_taylor_jet`].
    pub fn eval_taylor_jet_mixed(&self, theta: &[f64], disc: &[i64]) -> IrResult<TaylorJet2> {
        self.taylor_jet_impl(theta, disc)
    }

    fn taylor_jet_impl(&self, theta: &[f64], disc: &[i64]) -> IrResult<TaylorJet2> {
        let (base, lj0) = self.constrain_generic(theta, disc)?;
        let val = if self.discrete_in_support(disc) {
            self.sum_factors(&base, disc, lj0)?
        } else {
            f64::NEG_INFINITY
        };
        let mut grad = vec![0.0; self.n_unc];
        let mut hess_diag = vec![0.0; self.n_unc];
        if !val.is_finite() {
            return Ok(TaylorJet2 {
                val,
                grad,
                hess_diag,
            });
        }
        let mut y: Vec<Jet2<f64>> = Vec::new();
        let mut x: Vec<Jet2<f64>> = Vec::new();
        for b in &self.blocks {
            if b.unc_dim == 0 {
                continue;
            }
            if elementwise(&b.ty) {
                let mut seed = [Jet2::constant(0.0); 1];
                let mut slot = [Jet2::constant(0.0); 1];
                for local in 0..b.unc_dim {
                    let j = b.unc_offset + local;
                    seed[0] = Jet2::seed(theta[j], 1.0);
                    let lj = b.ty.constrain(&seed, &mut slot);
                    let mut d = lj.d;
                    let mut dd = lj.dd;
                    let s = b.con_offset + local;
                    let src = JetSource {
                        base: &base,
                        range: s..s + 1,
                        jets: &slot,
                        disc,
                        graph: self,
                    };
                    for &f in &self.coord_factors[j] {
                        let r = self.eval_factor(f, &src)?;
                        d += r.d;
                        dd += r.dd;
                    }
                    grad[j] = d;
                    hess_diag[j] = dd;
                }
            } else {
                y.clear();
                y.extend((0..b.unc_dim).map(|i| Jet2::constant(theta[b.unc_offset + i])));
                x.resize(b.con_dim, Jet2::constant(0.0));
                for local in 0..b.unc_dim {
                    let j = b.unc_offset + local;
                    y[local] = Jet2::seed(theta[j], 1.0);
                    let lj = b.ty.constrain(&y, &mut x);
                    y[local] = Jet2::constant(theta[j]);
                    let mut d = lj.d;
                    let mut dd = lj.dd;
                    let src = JetSource {
                        base: &base,
                        range: b.slots(),
                        jets: &x,
                        disc,
                        graph: self,
                    };
                    for &f in &self.coord_factors[j] {
                        let r = self.eval_factor(f, &src)?;
                        d += r.d;
                        dd += r.dd;
                    }
                    grad[j] = d;
                    hess_diag[j] = dd;
                }
            }
        }
        Ok(TaylorJet2 {
            val,
            grad,
            hess_diag,
        })
    }

    /// Semantics 4: sound outward-rounded enclosure of the log-density over a box of
    /// unconstrained coordinates.
    ///
    /// # Errors
    /// Returns [`IrError::SemanticsUnavailable`] if any factor in scope cannot be enclosed
    /// (for example an opaque leaf without an interval extension).
    pub fn eval_interval_enclosure(&self, boxes: &[Interval]) -> IrResult<Interval> {
        self.eval_interval_enclosure_mixed(boxes, &[])
    }

    /// Semantics 4 with a discrete assignment.
    ///
    /// # Errors
    /// See [`FactorGraph::eval_interval_enclosure`].
    pub fn eval_interval_enclosure_mixed(
        &self,
        boxes: &[Interval],
        disc: &[i64],
    ) -> IrResult<Interval> {
        let (slots, lj) = self.constrain_generic(boxes, disc)?;
        if !self.discrete_in_support(disc) {
            return Ok(Interval::point(f64::NEG_INFINITY));
        }
        self.sum_factors(&slots, disc, lj)
    }

    /// Directional second-order jet of the log-density along `x + s v` with `s` ranging
    /// over `s_range` (interval primal, exact tangent `v`).
    ///
    /// # Errors
    /// See [`FactorGraph::eval_interval_enclosure`].
    pub fn eval_ray_jet(
        &self,
        x: &[f64],
        v: &[f64],
        s_range: Interval,
        disc: &[i64],
    ) -> IrResult<Jet2<Interval>> {
        if v.len() != x.len() {
            return Err(IrError::DimensionMismatch {
                expected: x.len(),
                actual: v.len(),
            });
        }
        let theta: Vec<Jet2<Interval>> = x
            .iter()
            .zip(v)
            .map(|(&xi, &vi)| {
                Jet2::seed(
                    Interval::point(xi) + Interval::point(vi) * s_range,
                    Interval::point(vi),
                )
            })
            .collect();
        let (slots, lj) = self.constrain_generic(&theta, disc)?;
        self.sum_factors(&slots, disc, lj)
    }

    /// First-order ray Taylor model of the log-density (or its slope) on `x + s v`,
    /// `s in [0, h]`, with a rigorous remainder.
    ///
    /// # Errors
    /// See [`FactorGraph::eval_interval_enclosure`].
    pub fn ray_taylor1(
        &self,
        x: &[f64],
        v: &[f64],
        h: f64,
        quantity: RayQuantity,
        disc: &[i64],
    ) -> IrResult<RayTaylor1> {
        if !(h >= 0.0) {
            return Err(IrError::InvalidInterval(format!("segment length {h}")));
        }
        let at0 = self.eval_ray_jet(x, v, Interval::point(0.0), disc)?;
        let seg = self.eval_ray_jet(x, v, Interval { lo: 0.0, hi: h }, disc)?;
        Ok(RayTaylor1::from_jets(&at0, &seg, h, quantity))
    }

    /// Partial-derivative dual of the log-density with respect to coordinate
    /// `axis` over the interval box `box_iv`, enclosing `d/d(theta_axis) ln pi(theta)`
    /// uniformly for all `theta in box_iv` (including unbounded rays).
    ///
    /// # Errors
    /// Returns [`IrError::DimensionMismatch`] if `axis >= box_iv.len()`, or propagates
    /// [`FactorGraph::eval_interval_enclosure`] errors.
    pub fn eval_box_axis_jet(&self, box_iv: &[Interval], axis: usize) -> IrResult<Dual<Interval>> {
        if axis >= box_iv.len() {
            return Err(IrError::DimensionMismatch {
                expected: axis + 1,
                actual: box_iv.len(),
            });
        }
        let theta: Vec<Dual<Interval>> = box_iv
            .iter()
            .enumerate()
            .map(|(j, &iv)| Dual::seed(iv, Interval::point(if j == axis { 1.0 } else { 0.0 })))
            .collect();
        let (slots, lj) = self.constrain_generic(&theta, &[])?;
        self.sum_factors(&slots, &[], lj)
    }
}

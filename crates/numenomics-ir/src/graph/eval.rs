//! The four evaluation semantics of a [`FactorGraph`] (plus 1D ray jets).

use core::ops::Range;

use super::expr::SlotSource;
use super::{FactorGraph, factor};
use crate::error::{IrError, IrResult};
use crate::interval::{Interval, RayQuantity, RayTaylor1, TaylorJet2};
use crate::scalar::{Jet2, Real};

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

    fn sum_factors<T: Real>(&self, slots: &[T], disc: &[i64], start: T) -> IrResult<T> {
        let src = VecSource {
            slots,
            disc,
            graph: self,
        };
        let mut total = start;
        for f in &self.factors {
            total = total + factor::log_density(f, &src)?;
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
        self.sum_factors(&slots, disc, lj)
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
            total += factor::log_density(&self.factors[f], &src)?;
        }
        Ok(total)
    }

    /// Semantics 2: log-density and exact gradient (forward-mode jets per coordinate).
    ///
    /// # Errors
    /// See [`FactorGraph::eval_log_density`]; opaque leaves need a gradient extension.
    pub fn eval_log_density_grad(&self, theta: &[f64], grad: &mut [f64]) -> IrResult<f64> {
        self.eval_log_density_grad_mixed(theta, &[], grad)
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
        let jet = self.taylor_jet_impl(theta, disc, false)?;
        grad.copy_from_slice(&jet.grad);
        Ok(jet.val)
    }

    /// Semantics 3: value, gradient, and Hessian diagonal (second-order jets).
    ///
    /// # Errors
    /// See [`FactorGraph::eval_log_density`]; opaque leaves need gradient + HVP extensions.
    pub fn eval_taylor_jet(&self, theta: &[f64]) -> IrResult<TaylorJet2> {
        self.taylor_jet_impl(theta, &[], true)
    }

    /// Semantics 3 with a discrete assignment.
    ///
    /// # Errors
    /// See [`FactorGraph::eval_taylor_jet`].
    pub fn eval_taylor_jet_mixed(&self, theta: &[f64], disc: &[i64]) -> IrResult<TaylorJet2> {
        self.taylor_jet_impl(theta, disc, true)
    }

    fn taylor_jet_impl(&self, theta: &[f64], disc: &[i64], second: bool) -> IrResult<TaylorJet2> {
        let val = self.eval_log_density_mixed(theta, disc)?;
        let mut grad = vec![0.0; self.n_unc];
        let mut hess_diag = vec![0.0; self.n_unc];
        if !val.is_finite() {
            return Ok(TaylorJet2 {
                val,
                grad,
                hess_diag,
            });
        }
        let (base, _) = self.constrain_generic(theta, disc)?;
        for b in &self.blocks {
            if b.unc_dim == 0 {
                continue;
            }
            for local in 0..b.unc_dim {
                let j = b.unc_offset + local;
                let y: Vec<Jet2<f64>> = (0..b.unc_dim)
                    .map(|i| {
                        Jet2::seed(theta[b.unc_offset + i], if i == local { 1.0 } else { 0.0 })
                    })
                    .collect();
                let mut x = vec![Jet2::constant(0.0); b.con_dim];
                let lj = b.ty.constrain(&y, &mut x);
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
                    let r = factor::log_density(&self.factors[f], &src)?;
                    d += r.d;
                    dd += r.dd;
                }
                grad[j] = d;
                if second {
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
}

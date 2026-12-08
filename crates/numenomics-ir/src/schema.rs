//! Typed variable blocks and exact bijective support transforms.
//!
//! Continuous blocks live in an **unconstrained** coordinate vector `theta`; each block maps
//! its unconstrained coordinates to constrained values with an exact log-determinant
//! Jacobian. Discrete blocks (`Ordinal`, `Categorical`) carry no unconstrained coordinates:
//! their values come from a separate integer assignment.

use serde::{Deserialize, Serialize};

use crate::error::{IrError, IrResult};
use crate::scalar::Real;

/// Support constraint of a continuous block.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum SupportConstraint {
    /// `x > lo`: `x = lo + exp(y)`, `log|J| = y`.
    LowerBound(f64),
    /// `x < hi`: `x = hi - exp(y)`, `log|J| = y`.
    UpperBound(f64),
    /// `lo < x < hi`: `x = lo + (hi - lo) sigmoid(y)`,
    /// `log|J| = ln(hi - lo) + ln sigmoid(y) + ln sigmoid(-y)` (stable softplus form).
    Bounded {
        /// Lower bound.
        lo: f64,
        /// Upper bound.
        hi: f64,
    },
    /// Strictly increasing vector: `x_1 = y_1`, `x_k = x_{k-1} + exp(y_k)`.
    Ordered,
    /// Probability simplex of dimension `K` from `K - 1` unconstrained coordinates
    /// (Stan's stick-breaking transform).
    Simplex,
}

/// Type of a variable block.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum VarType {
    /// Unconstrained real.
    Continuous,
    /// Constrained real(s) with an exact bijection to `R^d`.
    Constrained(SupportConstraint),
    /// Integer in `[lo, hi]`.
    Ordinal {
        /// Smallest value.
        lo: i64,
        /// Largest value.
        hi: i64,
    },
    /// Category in `0..k`.
    Categorical {
        /// Number of categories.
        k: usize,
    },
    /// Spike-and-slab coordinate: Lebesgue slab of scale `slab_scale` plus a Dirac atom at 0
    /// (reference measure `Lebesgue + delta_0`, handled by sticky PDMP engines).
    DiracAtom {
        /// Slab scale.
        slab_scale: f64,
    },
}

impl VarType {
    /// `true` for integer-valued blocks.
    #[must_use]
    pub const fn is_discrete(&self) -> bool {
        matches!(self, Self::Ordinal { .. } | Self::Categorical { .. })
    }

    /// `true` when unconstrained coordinate `i` maps to constrained slot `i` alone
    /// (identity or elementwise transforms).
    #[must_use]
    pub const fn is_elementwise(&self) -> bool {
        !matches!(
            self,
            Self::Constrained(SupportConstraint::Ordered | SupportConstraint::Simplex)
        )
    }

    /// `true` for identity-transformed continuous coordinates.
    #[must_use]
    pub const fn is_identity(&self) -> bool {
        matches!(self, Self::Continuous | Self::DiracAtom { .. })
    }

    /// Unconstrained dimension for a block with `con_dim` constrained values.
    #[must_use]
    pub fn unconstrained_dim(&self, con_dim: usize) -> usize {
        match self {
            Self::Ordinal { .. } | Self::Categorical { .. } => 0,
            Self::Constrained(SupportConstraint::Simplex) => con_dim.saturating_sub(1),
            _ => con_dim,
        }
    }

    /// Validate type parameters.
    ///
    /// # Errors
    /// Returns [`IrError::InvalidGraph`] for empty supports or non-finite bounds.
    pub fn validate(&self, con_dim: usize) -> IrResult<()> {
        let bad = |m: String| Err(IrError::InvalidGraph(m));
        match self {
            Self::Constrained(
                SupportConstraint::LowerBound(b) | SupportConstraint::UpperBound(b),
            ) if !b.is_finite() => bad(format!("non-finite bound {b}")),
            Self::Constrained(SupportConstraint::Bounded { lo, hi })
                if !(lo < hi) || !lo.is_finite() || !hi.is_finite() =>
            {
                bad(format!("invalid bounds ({lo}, {hi})"))
            }
            Self::Constrained(SupportConstraint::Simplex) if con_dim < 2 => {
                bad("simplex needs K >= 2".into())
            }
            Self::Ordinal { lo, hi } if lo > hi => bad(format!("empty ordinal range [{lo}, {hi}]")),
            Self::Categorical { k } if *k == 0 => bad("categorical with k = 0".into()),
            Self::DiracAtom { slab_scale } if !(*slab_scale > 0.0) => {
                bad(format!("slab scale {slab_scale}"))
            }
            _ => Ok(()),
        }
    }

    /// Map unconstrained coordinates `y` to constrained values (written to `x`) and return
    /// the exact `log|det J|`.
    ///
    /// # Panics
    /// Never for validated types; slice lengths must match the block dimensions.
    pub fn constrain<T: Real>(&self, y: &[T], x: &mut [T]) -> T {
        match self {
            Self::Continuous | Self::DiracAtom { .. } => {
                x.clone_from_slice(y);
                T::cst(0.0)
            }
            Self::Constrained(c) => constrain_with(c, y, x),
            Self::Ordinal { .. } | Self::Categorical { .. } => T::cst(0.0),
        }
    }

    /// Inverse map (constrained -> unconstrained).
    ///
    /// # Errors
    /// Returns [`IrError::InvalidGraph`] if `x` violates the support.
    pub fn unconstrain(&self, x: &[f64], y: &mut [f64]) -> IrResult<()> {
        match self {
            Self::Continuous | Self::DiracAtom { .. } => {
                y.copy_from_slice(x);
                Ok(())
            }
            Self::Constrained(c) => unconstrain_with(c, x, y),
            Self::Ordinal { .. } | Self::Categorical { .. } => Ok(()),
        }
    }

    /// Check that a discrete value lies in the support.
    #[must_use]
    pub fn discrete_in_support(&self, v: i64) -> bool {
        match self {
            Self::Ordinal { lo, hi } => (*lo..=*hi).contains(&v),
            Self::Categorical { k } => v >= 0 && usize::try_from(v).is_ok_and(|v| v < *k),
            _ => false,
        }
    }
}

fn constrain_with<T: Real>(c: &SupportConstraint, y: &[T], x: &mut [T]) -> T {
    match c {
        SupportConstraint::LowerBound(lo) => {
            let mut lj = T::cst(0.0);
            for (xi, yi) in x.iter_mut().zip(y) {
                *xi = yi.exp().add_f(*lo);
                lj = lj + yi.clone();
            }
            lj
        }
        SupportConstraint::UpperBound(hi) => {
            let mut lj = T::cst(0.0);
            for (xi, yi) in x.iter_mut().zip(y) {
                *xi = T::cst(*hi) - yi.exp();
                lj = lj + yi.clone();
            }
            lj
        }
        SupportConstraint::Bounded { lo, hi } => {
            let width = hi - lo;
            let mut lj = T::cst(0.0);
            for (xi, yi) in x.iter_mut().zip(y) {
                *xi = yi.sigmoid().scale(width).add_f(*lo);
                lj = lj + yi.log_sigmoid() + (-yi.clone()).log_sigmoid() + T::cst(width.ln());
            }
            lj
        }
        SupportConstraint::Ordered => {
            let mut lj = T::cst(0.0);
            for k in 0..y.len() {
                if k == 0 {
                    x[0] = y[0].clone();
                } else {
                    x[k] = x[k - 1].clone() + y[k].exp();
                    lj = lj + y[k].clone();
                }
            }
            lj
        }
        SupportConstraint::Simplex => {
            // Stan stick-breaking: z_k = sigmoid(y_k - ln(K - k)), k = 1..K-1 (1-based).
            let km1 = y.len();
            let kk = km1 + 1;
            let mut stick = T::cst(1.0);
            let mut log_stick = T::cst(0.0);
            let mut lj = T::cst(0.0);
            for k in 0..km1 {
                let shift = ((kk - (k + 1)) as f64).ln();
                let arg = y[k].add_f(-shift);
                let z = arg.sigmoid();
                x[k] = stick.clone() * z;
                lj = lj + arg.log_sigmoid() + (-arg.clone()).log_sigmoid() + log_stick.clone();
                log_stick = log_stick + (-arg.clone()).log_sigmoid();
                stick = stick - x[k].clone();
            }
            x[km1] = log_stick.exp();
            lj
        }
    }
}

fn unconstrain_with(c: &SupportConstraint, x: &[f64], y: &mut [f64]) -> IrResult<()> {
    let bad = |m: String| Err(IrError::InvalidGraph(m));
    match c {
        SupportConstraint::LowerBound(lo) => {
            for (yi, &xi) in y.iter_mut().zip(x) {
                if !(xi > *lo) {
                    return bad(format!("{xi} violates lower bound {lo}"));
                }
                *yi = (xi - lo).ln();
            }
        }
        SupportConstraint::UpperBound(hi) => {
            for (yi, &xi) in y.iter_mut().zip(x) {
                if !(xi < *hi) {
                    return bad(format!("{xi} violates upper bound {hi}"));
                }
                *yi = (hi - xi).ln();
            }
        }
        SupportConstraint::Bounded { lo, hi } => {
            for (yi, &xi) in y.iter_mut().zip(x) {
                if !(xi > *lo && xi < *hi) {
                    return bad(format!("{xi} outside ({lo}, {hi})"));
                }
                let p = (xi - lo) / (hi - lo);
                *yi = p.ln() - (-p).ln_1p();
            }
        }
        SupportConstraint::Ordered => {
            for k in 0..x.len() {
                if k == 0 {
                    y[0] = x[0];
                } else {
                    let d = x[k] - x[k - 1];
                    if !(d > 0.0) {
                        return bad("ordered vector not strictly increasing".into());
                    }
                    y[k] = d.ln();
                }
            }
        }
        SupportConstraint::Simplex => {
            let kk = x.len();
            if x.iter().any(|&p| !(p > 0.0)) || ((x.iter().sum::<f64>() - 1.0).abs() > 1e-9) {
                return bad("not a simplex".into());
            }
            let mut stick = 1.0;
            for k in 0..kk - 1 {
                let z = x[k] / stick;
                let shift = ((kk - (k + 1)) as f64).ln();
                y[k] = z.ln() - (-z).ln_1p() + shift;
                stick -= x[k];
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar::Jet2;

    fn roundtrip(t: &VarType, y: &[f64]) {
        let mut x = vec![
            0.0;
            if matches!(t, VarType::Constrained(SupportConstraint::Simplex)) {
                y.len() + 1
            } else {
                y.len()
            }
        ];
        let _ = t.constrain(y, &mut x);
        let mut y2 = vec![0.0; y.len()];
        t.unconstrain(&x, &mut y2).unwrap();
        for (a, b) in y.iter().zip(&y2) {
            assert!((a - b).abs() < 1e-12, "{t:?}: {a} vs {b}");
        }
    }

    #[test]
    fn transforms_roundtrip() {
        let y = [0.3, -1.2, 2.0];
        for t in [
            VarType::Continuous,
            VarType::Constrained(SupportConstraint::LowerBound(1.5)),
            VarType::Constrained(SupportConstraint::UpperBound(-0.5)),
            VarType::Constrained(SupportConstraint::Bounded { lo: -2.0, hi: 3.0 }),
            VarType::Constrained(SupportConstraint::Ordered),
            VarType::Constrained(SupportConstraint::Simplex),
        ] {
            roundtrip(&t, &y);
        }
    }

    /// Log-det Jacobian equals `ln|det dx/dy|` computed with forward-mode jets.
    #[test]
    fn log_det_jacobian_is_exact() {
        let y = [0.4, -0.7, 1.1];
        for c in [
            SupportConstraint::Ordered,
            SupportConstraint::Bounded { lo: -1.0, hi: 2.0 },
            SupportConstraint::LowerBound(0.0),
        ] {
            let t = VarType::Constrained(c);
            let n = y.len();
            let mut jac = vec![vec![0.0; n]; n];
            for j in 0..n {
                let yj: Vec<Jet2<f64>> = (0..n)
                    .map(|i| Jet2::seed(y[i], if i == j { 1.0 } else { 0.0 }))
                    .collect();
                let mut x = vec![Jet2::constant(0.0); n];
                let _ = t.constrain(&yj, &mut x);
                for i in 0..n {
                    jac[i][j] = x[i].d;
                }
            }
            // Triangular for these transforms: det = product of diagonal.
            let det: f64 = (0..n).map(|i| jac[i][i]).product();
            let mut x = vec![0.0; n];
            let lj = t.constrain(&y, &mut x);
            assert!((det.abs().ln() - lj).abs() < 1e-13);
        }
        // Simplex: K-1 = 3 inputs, use the first K-1 outputs (last is determined).
        let t = VarType::Constrained(SupportConstraint::Simplex);
        let n = y.len();
        let mut jac = vec![vec![0.0; n]; n];
        for j in 0..n {
            let yj: Vec<Jet2<f64>> = (0..n)
                .map(|i| Jet2::seed(y[i], if i == j { 1.0 } else { 0.0 }))
                .collect();
            let mut x = vec![Jet2::constant(0.0); n + 1];
            let _ = t.constrain(&yj, &mut x);
            for i in 0..n {
                jac[i][j] = x[i].d;
            }
        }
        let det: f64 = (0..n).map(|i| jac[i][i]).product();
        let mut x = vec![0.0; n + 1];
        let lj = t.constrain(&y, &mut x);
        assert!((det.abs().ln() - lj).abs() < 1e-13);
        assert!((x.iter().sum::<f64>() - 1.0).abs() < 1e-15);
    }
}

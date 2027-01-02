//! Shared Riemann-bar + two-sided Lomax wing 1D partition grid.
//!
//! Used by [`crate::prism::ArBarLomaxHead`] (active) and by the deprecated
//! `legacy-pfn` module (`crate::pfn::law`).

use serde::{Deserialize, Serialize};

use crate::SbiError;

/// Response domain for a 1D bar-and-wing partition grid.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResponseKind {
    /// Continuous response partitioned into `B` interior bars plus two Lomax tails.
    #[default]
    Continuous,
    /// Binary `{0, 1}` response.
    Bernoulli,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Wing {
    pub(crate) lambda: f64,
    pub(crate) nu: f64,
}

impl Wing {
    pub(crate) fn log_density(self, d: f64) -> f64 {
        self.nu.ln() - self.lambda.ln() - (self.nu + 1.) * (d / self.lambda).ln_1p()
    }

    pub(crate) fn inverse(self, log_survival: f64) -> f64 {
        self.lambda * (-log_survival / self.nu).exp_m1()
    }
}

/// Strictly increasing interior knots plus two-sided Lomax heavy tails.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Grid {
    /// Continuous or Bernoulli response domain.
    pub response_kind: ResponseKind,
    /// Strictly increasing interior bar edges (empty for Bernoulli).
    pub grid_edges: Vec<f64>,
    /// Left Lomax tail scale (`> 0`).
    pub tail_lambda_left: f64,
    /// Right Lomax tail scale (`> 0`).
    pub tail_lambda_right: f64,
    /// Left Lomax tail degrees of freedom (`>= 2`).
    pub tail_nu_left: u32,
    /// Right Lomax tail degrees of freedom (`>= 2`).
    pub tail_nu_right: u32,
}

#[inline]
fn positive(v: f64) -> bool {
    v.is_finite() && v > 0.0
}

#[inline]
fn invalid(detail: &'static str) -> SbiError {
    SbiError::InvalidConfig {
        detail: detail.into(),
    }
}

#[inline]
fn finite(v: f64) -> Result<f64, SbiError> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(SbiError::NumericalFailure {
            detail: "non-finite grid value".into(),
        })
    }
}

impl Grid {
    pub(crate) fn validate(&self) -> Result<(), SbiError> {
        if !positive(self.tail_lambda_left)
            || !positive(self.tail_lambda_right)
            || self.tail_nu_left < 2
            || self.tail_nu_right < 2
            || (self.binary() && !self.grid_edges.is_empty())
            || (!self.binary() && self.grid_edges.len() < 2)
            || self.grid_edges.windows(2).any(|p| !positive(p[1] - p[0]))
        {
            return Err(invalid("invalid response grid"));
        }
        Ok(())
    }

    pub(crate) fn binary(&self) -> bool {
        self.response_kind == ResponseKind::Bernoulli
    }

    pub(crate) fn cells(&self) -> usize {
        if self.binary() {
            2
        } else {
            self.grid_edges.len() + 1
        }
    }

    pub(crate) fn left(&self) -> Wing {
        Wing {
            lambda: self.tail_lambda_left,
            nu: f64::from(self.tail_nu_left),
        }
    }

    pub(crate) fn right(&self) -> Wing {
        Wing {
            lambda: self.tail_lambda_right,
            nu: f64::from(self.tail_nu_right),
        }
    }

    pub(crate) fn lo(&self) -> f64 {
        self.grid_edges[0]
    }

    pub(crate) fn hi(&self) -> f64 {
        self.grid_edges[self.grid_edges.len() - 1]
    }

    pub(crate) fn unit_continuous_cell(&self, x: f64) -> Result<(usize, f64), SbiError> {
        let x = finite(x)?;
        let i = self.grid_edges.partition_point(|&b| b <= x);
        let shape = if i == 0 {
            self.left().log_density(self.lo() - x)
        } else if i == self.grid_edges.len() {
            self.right().log_density(x - self.hi())
        } else {
            -(self.grid_edges[i] - self.grid_edges[i - 1]).ln()
        };
        Ok((i, finite(shape)?))
    }

    pub(crate) fn jitter(&self, i: usize, p: f64) -> f64 {
        if self.binary() {
            #[allow(clippy::cast_precision_loss)]
            {
                i as f64
            }
        } else if i == 0 {
            self.lo() - self.left().inverse(p.ln())
        } else if i == self.grid_edges.len() {
            self.hi() + self.right().inverse((-p).ln_1p())
        } else {
            self.grid_edges[i - 1] + p * (self.grid_edges[i] - self.grid_edges[i - 1])
        }
    }

    /// Validate that this grid represents a continuous Riemann-bar + two-sided Lomax wing law.
    pub(crate) fn validate_continuous(&self) -> Result<(), SbiError> {
        self.validate()?;
        if self.binary() {
            return Err(invalid("expected continuous Riemann-bar + Lomax grid"));
        }
        Ok(())
    }

    /// Total number of partition cells (`B + 2` for continuous grids).
    #[must_use]
    pub(crate) fn n_cells(&self) -> usize {
        self.cells()
    }

    /// Map a unit-scale continuous value `x` to `(cell_idx, log_cell_density)`.
    pub(crate) fn continuous_cell_and_log_density(&self, x: f64) -> Result<(usize, f64), SbiError> {
        if self.binary() {
            return Err(invalid("expected continuous Riemann-bar + Lomax grid"));
        }
        self.unit_continuous_cell(x)
    }

    /// Exact inverse-CDF draw inside cell `cell` given uniform draw `u_unit in (0, 1)`.
    pub(crate) fn sample_continuous_cell(&self, cell: usize, u_unit: f64) -> Result<f64, SbiError> {
        if self.binary() {
            return Err(invalid("expected continuous Riemann-bar + Lomax grid"));
        }
        if cell >= self.cells() {
            return Err(invalid("cell index out of range for Grid"));
        }
        if !u_unit.is_finite() {
            return Err(invalid(
                "non-finite uniform draw for Grid::sample_continuous_cell",
            ));
        }
        let p = u_unit.clamp(1e-12, 1.0 - 1e-12);
        finite(self.jitter(cell, p))
    }
}

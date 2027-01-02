//! Scoring and sampling share one immutable validated integer table.
use super::{
    DYADIC_M, EllipticalMixture, M, PfnConfig, PhaseDomain, ResponseKind, ResponseScale, Result,
    Substream, check_values, dimension, finite, invalid, positive, size, ticket,
};
use numenomics_core::special::log_sum_exp;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq)]
struct Wing {
    lambda: f64,
    nu: f64,
}

impl Wing {
    fn log_density(self, d: f64) -> f64 {
        self.nu.ln() - self.lambda.ln() - (self.nu + 1.) * (d / self.lambda).ln_1p()
    }
    fn survival(self, d: f64) -> f64 {
        (-self.nu * (d / self.lambda).ln_1p()).exp()
    }
    fn inverse(self, log_survival: f64) -> f64 {
        self.lambda * (-log_survival / self.nu).exp_m1()
    }
    fn crps(self, p: f64, x: f64) -> f64 {
        let correction = ((1. - self.nu) * (x / self.lambda).ln_1p()).exp_m1();
        p * p * self.lambda / (2. * self.nu - 1.)
            + x
            + 2. * p * self.lambda * correction / (self.nu - 1.)
    }
    fn moments(self, edge: f64, sign: f64) -> LinearMoments {
        let distance = self.lambda / (self.nu - 1.);
        LinearMoments {
            mean: edge + sign * distance,
            variance: (self.nu > 2.).then(|| distance.powi(2) * self.nu / (self.nu - 2.)),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Grid {
    pub response_kind: ResponseKind,
    pub grid_edges: Vec<f64>,
    pub tail_lambda_left: f64,
    pub tail_lambda_right: f64,
    pub tail_nu_left: u32,
    pub tail_nu_right: u32,
}

impl PfnConfig {
    pub(super) fn grid(&self, kind: ResponseKind) -> Grid {
        let edges = if kind == ResponseKind::Bernoulli {
            vec![]
        } else {
            let step = (self.grid_hi - self.grid_lo) / self.n_interior_bars as f64;
            (0..self.n_interior_bars)
                .map(|i| step.mul_add(i as f64, self.grid_lo))
                .chain([self.grid_hi])
                .collect()
        };
        Grid {
            response_kind: kind,
            grid_edges: edges,
            tail_lambda_left: self.tail_lambda_left,
            tail_lambda_right: self.tail_lambda_right,
            tail_nu_left: self.tail_nu_left,
            tail_nu_right: self.tail_nu_right,
        }
    }
}

impl Grid {
    pub(super) fn validate(&self) -> Result<()> {
        if !positive(self.tail_lambda_left)
            || !positive(self.tail_lambda_right)
            || self.tail_nu_left < 2
            || self.tail_nu_right < 2
            || (self.binary() && !self.grid_edges.is_empty())
            || (!self.binary() && self.grid_edges.len() < 2)
            || self.grid_edges.windows(2).any(|p| !positive(p[1] - p[0]))
        {
            return Err(invalid("invalid PFN response grid"));
        }
        Ok(())
    }
    pub(super) fn binary(&self) -> bool {
        self.response_kind == ResponseKind::Bernoulli
    }
    pub(super) fn cells(&self) -> usize {
        if self.binary() {
            2
        } else {
            self.grid_edges.len() + 1
        }
    }
    fn left(&self) -> Wing {
        Wing {
            lambda: self.tail_lambda_left,
            nu: f64::from(self.tail_nu_left),
        }
    }
    fn right(&self) -> Wing {
        Wing {
            lambda: self.tail_lambda_right,
            nu: f64::from(self.tail_nu_right),
        }
    }
    fn lo(&self) -> f64 {
        self.grid_edges[0]
    }
    fn hi(&self) -> f64 {
        self.grid_edges[self.grid_edges.len() - 1]
    }

    // Includes the raw-unit Jacobian. Knots are owned by the bar on the right.
    pub(super) fn observation(&self, s: ResponseScale, y: f64) -> Result<(usize, f64)> {
        if self.binary() {
            return match y {
                0.0 => Ok((0, 0.)),
                1.0 => Ok((1, 0.)),
                _ => Err(invalid("expected a binary outcome")),
            };
        }
        let x = s.standardize(y)?;
        let i = self.grid_edges.partition_point(|&b| b <= x);
        let shape = if i == 0 {
            self.left().log_density(self.lo() - x)
        } else if i == self.grid_edges.len() {
            self.right().log_density(x - self.hi())
        } else {
            -(self.grid_edges[i] - self.grid_edges[i - 1]).ln()
        };
        Ok((i, finite(shape - s.scale.ln())?))
    }

    fn jitter(&self, i: usize, p: f64) -> f64 {
        if self.binary() {
            i as f64
        } else if i == 0 {
            self.lo() - self.left().inverse(p.ln())
        } else if i == self.grid_edges.len() {
            self.hi() + self.right().inverse((-p).ln_1p())
        } else {
            self.grid_edges[i - 1] + p * (self.grid_edges[i] - self.grid_edges[i - 1])
        }
    }

    /// Validate that this grid represents a continuous Riemann-bar + two-sided Lomax wing law.
    pub(crate) fn validate_continuous(&self) -> Result<()> {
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
    pub(crate) fn continuous_cell_and_log_density(&self, x: f64) -> Result<(usize, f64)> {
        if self.binary() {
            return Err(invalid("expected continuous Riemann-bar + Lomax grid"));
        }
        self.observation(
            ResponseScale {
                shift: 0.0,
                scale: 1.0,
                unit_fallback: false,
            },
            x,
        )
    }

    /// Exact inverse-CDF draw inside cell `cell` given uniform draw `u_unit in (0, 1)`.
    pub(crate) fn sample_continuous_cell(&self, cell: usize, u_unit: f64) -> Result<f64> {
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

    pub(super) fn cell(&self, i: usize) -> LinearMoments {
        if self.binary() {
            LinearMoments {
                mean: i as f64,
                variance: Some(0.),
            }
        } else if i == 0 {
            self.left().moments(self.lo(), -1.)
        } else if i == self.grid_edges.len() {
            self.right().moments(self.hi(), 1.)
        } else {
            let (a, b) = (self.grid_edges[i - 1], self.grid_edges[i]);
            LinearMoments {
                mean: a.midpoint(b),
                variance: Some((b - a).powi(2) / 12.),
            }
        }
    }

    pub(super) fn cell_moments(&self) -> Vec<LinearMoments> {
        (0..self.cells()).map(|i| self.cell(i)).collect()
    }

    fn precompute_cells(&self) -> (Vec<f64>, Vec<f64>, Option<Vec<f64>>, bool) {
        const INV_M: f64 = 1.0 / M;
        let k = self.cells();
        let mut means = Vec::with_capacity(k);
        let mut means_over_m = Vec::with_capacity(k);
        let mut vars = Some(Vec::with_capacity(k));
        let mut max_abs = 0.0_f64;
        for i in 0..k {
            let cell = self.cell(i);
            means.push(cell.mean);
            means_over_m.push(cell.mean * INV_M);
            max_abs = max_abs.max(cell.mean.abs());
            if let Some(ref mut v) = vars {
                if let Some(cv) = cell.variance {
                    v.push(cv);
                    max_abs = max_abs.max(cv.abs());
                } else {
                    vars = None;
                }
            }
        }
        // Safe to factor `INV_M` out of the variance sum without intermediate overflow.
        let can_defer_inv_m = max_abs < 1e130;
        (means, means_over_m, vars, can_defer_inv_m)
    }

    #[allow(clippy::cast_possible_truncation)]
    fn moments_cached(
        cell_means: &[f64],
        cell_means_over_m: &[f64],
        cell_vars: Option<&[f64]>,
        can_defer_inv_m: bool,
        s: ResponseScale,
        counts: &[u64],
    ) -> Result<LinearMoments> {
        const INV_M: f64 = 1.0 / M;
        // Every validated count satisfies 1 <= c <= DYADIC_M = 2^24 < u32::MAX, so
        // `f64::from(c as u32)` is exact and avoids slow u64->f64 conversion on x86-64.
        let (mut m0, mut m1, mut m2, mut m3) = (0.0, 0.0, 0.0, 0.0);
        let (c_chunks, c_rem) = counts.as_chunks::<4>();
        let (cm_chunks, cm_rem) = cell_means_over_m.as_chunks::<4>();
        for (cc, cm) in c_chunks.iter().zip(cm_chunks) {
            m0 += f64::from(cc[0] as u32) * cm[0];
            m1 += f64::from(cc[1] as u32) * cm[1];
            m2 += f64::from(cc[2] as u32) * cm[2];
            m3 += f64::from(cc[3] as u32) * cm[3];
        }
        let mut mean = (m0 + m1) + (m2 + m3);
        for (&n, &cm) in c_rem.iter().zip(cm_rem) {
            mean += f64::from(n as u32) * cm;
        }
        let variance = cell_vars.map(|cv| {
            let (mut v0, mut v1, mut v2, mut v3) = (0.0, 0.0, 0.0, 0.0);
            let (c_chunks, c_rem) = counts.as_chunks::<4>();
            let (cm_chunks, cm_rem) = cell_means.as_chunks::<4>();
            let (cv_chunks, cv_rem) = cv.as_chunks::<4>();
            if can_defer_inv_m {
                for ((cc, cm), cvc) in c_chunks.iter().zip(cm_chunks).zip(cv_chunks) {
                    let d0 = cm[0] - mean;
                    let d1 = cm[1] - mean;
                    let d2 = cm[2] - mean;
                    let d3 = cm[3] - mean;
                    v0 += f64::from(cc[0] as u32) * (cvc[0] + d0 * d0);
                    v1 += f64::from(cc[1] as u32) * (cvc[1] + d1 * d1);
                    v2 += f64::from(cc[2] as u32) * (cvc[2] + d2 * d2);
                    v3 += f64::from(cc[3] as u32) * (cvc[3] + d3 * d3);
                }
                let mut acc = (v0 + v1) + (v2 + v3);
                for ((&n, &cm), &cvar) in c_rem.iter().zip(cm_rem).zip(cv_rem) {
                    let d = cm - mean;
                    acc += f64::from(n as u32) * (cvar + d * d);
                }
                acc * INV_M
            } else {
                for ((cc, cm), cvc) in c_chunks.iter().zip(cm_chunks).zip(cv_chunks) {
                    let d0 = cm[0] - mean;
                    let d1 = cm[1] - mean;
                    let d2 = cm[2] - mean;
                    let d3 = cm[3] - mean;
                    v0 += (f64::from(cc[0] as u32) * INV_M) * (cvc[0] + d0 * d0);
                    v1 += (f64::from(cc[1] as u32) * INV_M) * (cvc[1] + d1 * d1);
                    v2 += (f64::from(cc[2] as u32) * INV_M) * (cvc[2] + d2 * d2);
                    v3 += (f64::from(cc[3] as u32) * INV_M) * (cvc[3] + d3 * d3);
                }
                let mut acc = (v0 + v1) + (v2 + v3);
                for ((&n, &cm), &cvar) in c_rem.iter().zip(cm_rem).zip(cv_rem) {
                    let d = cm - mean;
                    acc += (f64::from(n as u32) * INV_M) * (cvar + d * d);
                }
                acc
            }
        });
        Ok(LinearMoments {
            mean: s.restore(mean)?,
            variance: variance
                .map(|v| finite(v * s.scale * s.scale))
                .transpose()?,
        })
    }
}

/// Portable, untrusted wire format. Validate with [`JointPrediction::from_table`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PredictionTable {
    pub dyadic_m: u64,
    pub n_states: usize,
    pub n_queries: usize,
    pub n_cells: usize,
    pub gate_counts: Vec<u64>,
    pub state_cell_counts: Vec<u64>,
    pub affine_shift: Vec<f64>,
    pub affine_scale: Vec<f64>,
    #[serde(flatten)]
    pub grid: Grid,
    pub unit_fallback: bool,
}

impl PredictionTable {
    fn scale(&self, j: usize) -> ResponseScale {
        ResponseScale {
            shift: self.affine_shift[j],
            scale: self.affine_scale[j],
            unit_fallback: self.unit_fallback,
        }
    }
    fn row(&self, r: usize, j: usize) -> &[u64] {
        let start = (r * self.n_queries + j) * self.n_cells;
        &self.state_cell_counts[start..start + self.n_cells]
    }
}

/// Variance is absent when a positive-mass wing has order two.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinearMoments {
    pub mean: f64,
    pub variance: Option<f64>,
}

#[derive(Clone, Debug)]
pub struct JointPrediction {
    table: PredictionTable,
    conditional: Vec<LinearMoments>,
    events: Vec<Option<u64>>,
    continuous_law: Option<EllipticalMixture>,
}

impl JointPrediction {
    /// # Errors
    /// Checks dimensions, grid, positive counts, exact totals and response scales.
    pub fn from_table(table: PredictionTable) -> Result<Self> {
        let (r, m, k) = (table.n_states, table.n_queries, table.n_cells);
        table.grid.validate()?;
        dimension(table.grid.cells(), k)?;
        dimension(r, table.gate_counts.len())?;
        dimension(m, table.affine_shift.len())?;
        dimension(m, table.affine_scale.len())?;
        dimension(size(size(r, m)?, k)?, table.state_cell_counts.len())?;
        let valid = |counts: &[u64]| {
            let mut total = 0u64;
            let mut or_hi = 0u64;
            let mut min_c = u64::MAX;
            for &c in counts {
                min_c = min_c.min(c);
                or_hi |= c >> 32;
                total = total.wrapping_add(c);
            }
            or_hi == 0 && min_c > 0 && total == DYADIC_M
        };
        if r == 0
            || m == 0
            || table.dyadic_m != DYADIC_M
            || !valid(&table.gate_counts)
            || !table.state_cell_counts.chunks_exact(k).all(valid)
            || table.affine_scale.iter().any(|&v| !positive(v))
            || (table.grid.binary()
                && (table.affine_shift.iter().any(|&x| x != 0.)
                    || table
                        .affine_scale
                        .iter()
                        .any(|x| x.to_bits() != 1f64.to_bits())))
        {
            return Err(invalid("invalid PFN table counts or scale"));
        }
        check_values(&table.affine_shift)?;
        let (cell_means, cell_means_over_m, cell_vars, can_defer_inv_m) =
            table.grid.precompute_cells();
        let cell_vars_slice = cell_vars.as_deref();
        #[cfg(feature = "parallel")]
        let conditional: Vec<LinearMoments> = (0..(r * m))
            .into_par_iter()
            .map(|idx| {
                let state = idx / m;
                let j = idx % m;
                Grid::moments_cached(
                    &cell_means,
                    &cell_means_over_m,
                    cell_vars_slice,
                    can_defer_inv_m,
                    table.scale(j),
                    table.row(state, j),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        #[cfg(not(feature = "parallel"))]
        let conditional: Vec<LinearMoments> = {
            let mut out = Vec::with_capacity(r * m);
            for state in 0..r {
                for j in 0..m {
                    out.push(Grid::moments_cached(
                        &cell_means,
                        &cell_means_over_m,
                        cell_vars_slice,
                        can_defer_inv_m,
                        table.scale(j),
                        table.row(state, j),
                    )?);
                }
            }
            out
        };
        Ok(Self {
            table,
            conditional,
            events: vec![None; m],
            continuous_law: None,
        })
    }

    /// Unquantized joint process, when enabled. Table-only imports omit it.
    #[must_use]
    pub fn continuous_law(&self) -> Option<&EllipticalMixture> {
        self.continuous_law.as_ref()
    }

    pub(super) fn with_process(mut self, law: Option<EllipticalMixture>) -> Self {
        self.continuous_law = law;
        self
    }

    pub(super) fn with_events(mut self, events: Vec<Option<u64>>) -> Self {
        self.events = events;
        self
    }

    #[must_use]
    pub fn table(&self) -> &PredictionTable {
        &self.table
    }

    /// Collapse the state axis exactly with denominator 2^48.
    ///
    /// # Errors
    /// Returns an error for an invalid query index.
    pub fn marginal(&self, j: usize) -> Result<Marginal<'_>> {
        let table = &self.table;
        if j >= table.n_queries {
            return Err(invalid("query index out of bounds"));
        }
        let mut counts = vec![0; table.n_cells];
        for (r, &gate) in table.gate_counts.iter().enumerate() {
            for (dst, &mass) in counts.iter_mut().zip(table.row(r, j)) {
                *dst += gate * mass;
            }
        }
        let mut prefix = vec![0.];
        let mut total = 0;
        for &n in &counts {
            total += n;
            prefix.push(total as f64 / (M * M));
        }
        Ok(Marginal {
            counts,
            prefix,
            grid: &table.grid,
            scale: table.scale(j),
        })
    }

    /// # Errors
    /// Rejects inconsistent, invalid or numerically unrepresentable responses.
    pub fn log_prob(&self, y: &[f64]) -> Result<f64> {
        let table = &self.table;
        dimension(table.n_queries, y.len())?;
        let mut terms: Vec<_> = table
            .gate_counts
            .iter()
            .map(|&a| (a as f64 / M).ln())
            .collect();
        let mut shapes = 0.;
        for (j, &value) in y.iter().enumerate() {
            let (i, shape) = table.grid.observation(table.scale(j), value)?;
            shapes += shape;
            for (r, t) in terms.iter_mut().enumerate() {
                *t += (table.row(r, j)[i] as f64 / M).ln();
            }
        }
        finite(log_sum_exp(&terms) + shapes)
    }

    /// O(states × queries), using cached within-state moments.
    ///
    /// # Errors
    /// Rejects inconsistent or nonfinite weights and arithmetic overflow.
    pub fn linear_moments(&self, a: &[f64]) -> Result<LinearMoments> {
        let t = &self.table;
        dimension(t.n_queries, a.len())?;
        check_values(a)?;
        let mut mean = 0.;
        let mut variance = Some(0.);
        let mut means = Vec::with_capacity(t.n_states);
        for (&gate, row) in t
            .gate_counts
            .iter()
            .zip(self.conditional.chunks_exact(t.n_queries))
        {
            let p = gate as f64 / M;
            let mut location = 0.;
            for (&w, cell) in a.iter().zip(row) {
                if w != 0. {
                    location += w * cell.mean;
                    variance = variance
                        .zip(cell.variance)
                        .map(|(sum, v)| sum + p * w * w * v);
                }
            }
            mean += p * location;
            means.push((p, location));
        }
        for (p, location) in means {
            variance = variance.map(|v| v + p * (location - mean).powi(2));
        }
        Ok(LinearMoments {
            mean: finite(mean)?,
            variance: variance.map(finite).transpose()?,
        })
    }

    /// Draw one state for the whole block and independent conditional tickets
    /// and open jitter for each event.
    ///
    /// # Errors
    /// Returns an error when a sampled response cannot be represented.
    pub fn draw(&self, rng: &mut Substream) -> Result<Vec<f64>> {
        let t = &self.table;
        let r = ticket(&t.gate_counts, rng)?;
        let seed = rng.next_u64();
        self.events
            .iter()
            .enumerate()
            .map(|(j, &event)| {
                let mut stream = Substream::new(
                    seed,
                    PhaseDomain::Resampling,
                    u32::from(event.is_some()),
                    event.unwrap_or(j as u64),
                );
                let i = ticket(t.row(r, j), &mut stream)?;
                t.scale(j).restore(t.grid.jitter(i, stream.uniform_f64()))
            })
            .collect()
    }
}

#[derive(Clone, Debug)]
pub struct Marginal<'a> {
    counts: Vec<u64>,
    prefix: Vec<f64>,
    grid: &'a Grid,
    scale: ResponseScale,
}

impl Marginal<'_> {
    /// Exact numerators over 2^48.
    #[must_use]
    pub fn counts(&self) -> &[u64] {
        &self.counts
    }

    fn mass(&self, i: usize) -> f64 {
        self.counts[i] as f64 / (M * M)
    }

    /// # Errors
    /// Rejects invalid or nonfinite responses.
    pub fn log_prob(&self, y: f64) -> Result<f64> {
        let (i, shape) = self.grid.observation(self.scale, y)?;
        finite(self.mass(i).ln() + shape)
    }

    /// # Errors
    /// Rejects NaN or overflow in response standardization.
    pub fn cdf(&self, y: f64) -> Result<f64> {
        if y.is_infinite() {
            return Ok(f64::from(y.is_sign_positive()));
        }
        let x = self.scale.standardize(y)?;
        let g = self.grid;
        if g.binary() {
            return Ok(if x < 0. {
                0.
            } else if x < 1. {
                self.mass(0)
            } else {
                1.
            });
        }
        let i = g.grid_edges.partition_point(|&b| b <= x);
        if i == 0 {
            return Ok(self.mass(0) * g.left().survival(g.lo() - x));
        }
        if i == g.grid_edges.len() {
            return Ok(1. - self.mass(i) * g.right().survival(x - g.hi()));
        }
        let lo = g.grid_edges[i - 1];
        Ok(self.prefix[i] + self.mass(i) * ((x - lo) / (g.grid_edges[i] - lo)))
    }

    /// # Errors
    /// Requires a probability in [0,1] and a representable open-interval inverse.
    pub fn quantile(&self, p: f64) -> Result<f64> {
        if !(0.0..=1.0).contains(&p) {
            return Err(invalid("invalid probability"));
        }
        let g = self.grid;
        if g.binary() {
            return Ok(f64::from(p > self.mass(0)));
        }
        if p <= 0. {
            return Ok(f64::NEG_INFINITY);
        }
        if p >= 1. {
            return Ok(f64::INFINITY);
        }
        let i = self.prefix.partition_point(|&v| v <= p) - 1;
        let x = if i == 0 {
            g.lo() - g.left().inverse(p.ln() - self.mass(0).ln())
        } else if i == g.grid_edges.len() {
            g.hi() + g.right().inverse((-p).ln_1p() - self.mass(i).ln())
        } else {
            g.jitter(i, (p - self.prefix[i]) / self.mass(i))
        };
        self.scale.restore(x)
    }

    /// Exact integral of squared CDF error on the two wings and linear bars.
    ///
    /// # Errors
    /// Requires a finite response and representable score.
    pub fn crps(&self, y: f64) -> Result<f64> {
        let x = self.scale.standardize(y)?;
        let g = self.grid;
        if g.binary() {
            let p = self.mass(1);
            return finite((1. - p) * x.abs() + p * (1. - x).abs() - p * (1. - p));
        }
        let mut sum = g.left().crps(self.mass(0), (g.lo() - x).max(0.))
            + g.right()
                .crps(self.mass(g.grid_edges.len()), (x - g.hi()).max(0.));
        let piece = |width: f64, v: f64, w: f64| width * (v * v + v * w + w * w) / 3.;
        for (i, pair) in g.grid_edges.windows(2).enumerate() {
            let (lo, hi) = (pair[0], pair[1]);
            let split = x.clamp(lo, hi);
            let (a, b) = (self.prefix[i + 1], self.prefix[i + 2]);
            let mid = a + (b - a) * ((split - lo) / (hi - lo));
            sum += piece(split - lo, a, mid) + piece(hi - split, mid - 1., b - 1.);
        }
        finite(sum * self.scale.scale)
    }
}

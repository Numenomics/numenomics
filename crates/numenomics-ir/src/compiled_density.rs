//! Native log-density and gradient of a fully lifted [`FactorGraph`].
//!
//! [`FactorGraph::eval_log_density_grad`] runs one forward-mode pass per coordinate, which is
//! exact but far too slow to sample with. [`CompiledDensity`] is the sampling path. Compilation
//! happens once and does two things:
//!
//! 1. **Exact likelihood reduction.** Gaussian factors that share a scale are rows of one
//!    residual sum of squares `sum_i (c_i + a_i' z)^2`, where `z` are the nonlinear
//!    subexpressions ("atoms") the residuals are linear in. Rows with equal `a_i` merge into a
//!    mean and a within-cell sum of squares, and any set of rows over few atoms is replaced by
//!    the triangular factor of its QR decomposition. `N` observations therefore cost as much as
//!    the number of distinct cells or atoms, not `N`. The factor is applied as `|R z + q|^2`, so
//!    the reduction does not square the condition number the way a Gram matrix would.
//! 2. **Batched reverse mode.** Everything else becomes one hash-consed program over all factors,
//!    grouped into batches of equal operations that run as array loops (`program.rs`).
//!
//! The result equals [`FactorGraph::eval_log_density`] up to rounding, additive constants
//! included. Graphs with parts the compiler does not cover are refused as a whole, never
//! approximated.

use std::collections::{BTreeMap, HashMap};

use numenomics_core::simd;
use numenomics_core::vmath::{self, Operand};

use crate::array_map::{ArrayMap, ConstMatrix};
use crate::graph::{
    BinOp, Expr, FactorGraph, FactorKind, LinearGaussianSpec, NoiseKind, OffsetKind, TNode, UnOp,
};
use crate::program::{Index, Program, ProgramBuilder, ProgramScratch, Row, arrange, node_id};
use crate::schema::{SupportConstraint, VarType};
use crate::special::{self, HALF_LN_2PI};

/// Largest number of atoms for which rows are reduced by a dense QR decomposition.
const MAX_QR_ATOMS: usize = 512;
/// Largest number of atoms per row for which rows of equal width run side by side.
const MAX_COLUMN_WIDTH: usize = 4;

/// Domain of scales, rates, shapes and positive outcomes.
const POSITIVE: (f64, f64) = (0.0, f64::INFINITY);

/// Elementwise map from an unconstrained coordinate to its constrained slot.
#[derive(Clone, Copy, Debug)]
enum Transform {
    Lower(f64),
    Upper(f64),
    Bounded { lo: f64, width: f64 },
}

impl Transform {
    /// Closed interval of the constrained values.
    fn range(self) -> (f64, f64) {
        match self {
            Self::Lower(lo) => (lo, f64::INFINITY),
            Self::Upper(hi) => (f64::NEG_INFINITY, hi),
            Self::Bounded { lo, width } => (lo, lo + width),
        }
    }

    /// `(x, dx/dy, ln|dx/dy|, d ln|dx/dy| / dy)`.
    #[inline]
    fn apply(self, y: f64) -> (f64, f64, f64, f64) {
        match self {
            Self::Lower(lo) => {
                let e = y.exp();
                (e + lo, e, y, 1.0)
            }
            Self::Upper(hi) => {
                let e = y.exp();
                (hi - e, -e, y, 1.0)
            }
            Self::Bounded { lo, width } => {
                let (s, sm) = (special::sigmoid(y), special::sigmoid(-y));
                let lj = width.ln() - special::softplus(-y) - special::softplus(y);
                (s * width + lo, width * s * sm, lj, sm - s)
            }
        }
    }
}

/// `n` coefficients, stored once if they are all equal.
#[derive(Clone, Debug)]
enum Coefs {
    Same(f64),
    Each(Vec<f64>),
}

impl Coefs {
    #[allow(clippy::float_cmp)] // Only exactly equal coefficients share storage.
    fn new(k: Vec<f64>) -> Self {
        if k.windows(2).all(|w| w[0] == w[1]) {
            Self::Same(k.first().copied().unwrap_or(0.0))
        } else {
            Self::Each(k)
        }
    }

    fn operand(&self) -> Operand<'_> {
        match self {
            Self::Same(k) => Operand::Same(*k),
            Self::Each(k) => Operand::Slice(k),
        }
    }
}

/// `sum_i coef_i z_i` over `n` atoms.
#[derive(Clone, Debug)]
struct LinearTerms {
    n: usize,
    atoms: Index,
    coefs: Coefs,
}

/// `n` residuals `c_i + sum_j coef_ij z_ij` with the same few atoms each, stored by column.
#[derive(Clone, Debug)]
struct ColumnRows {
    c: Vec<f64>,
    columns: Vec<(Index, Coefs)>,
}

/// One residual `c + sum_j coef_j z_j` over many atoms.
#[derive(Clone, Debug)]
struct WideRow {
    c: f64,
    atoms: Index,
    coefs: Vec<f64>,
}

/// Residuals `q + R z` over a dense set of atoms, `R` upper triangular (row-major `p x p`).
#[derive(Clone, Debug)]
struct DenseRows {
    atoms: Index,
    r: Vec<f64>,
    q: Vec<f64>,
}

/// `-n ln sigma - (rss_0 + |residuals|^2) / (2 sigma^2)`; `sigma = 1` without a scale node.
#[derive(Clone, Debug)]
struct Gaussian {
    sigma: Option<u32>,
    n: f64,
    rss_0: f64,
    narrow: Vec<ColumnRows>,
    wide: Vec<WideRow>,
    dense: Vec<DenseRows>,
}

/// Size of a compiled program next to its source graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompiledDensityStats {
    /// Factors in the source graph.
    pub factors: usize,
    /// Scalar operations evaluated per call.
    pub operations: usize,
    /// Gaussian residual rows before reduction.
    pub gaussian_rows: usize,
    /// Gaussian residual rows evaluated per call.
    pub reduced_rows: usize,
}

/// Reusable buffers of [`CompiledDensity`]; one per thread. A buffer fits any density.
#[derive(Clone, Debug, Default)]
pub struct DensityScratch {
    program: ProgramScratch,
    /// Cached `(dx/dy, d ln|dx/dy| / dy)` for each entry of `CompiledDensity::transforms`.
    transform_derivs: Vec<(f64, f64)>,
}

/// Compiled log-density over unconstrained coordinates. See the [module docs](self).
#[derive(Clone, Debug)]
pub struct CompiledDensity {
    dim: usize,
    /// Slots in coordinate order (`slot == coordinate`), overwritten for constrained ones.
    transforms: Vec<(u32, Transform)>,
    program: Program,
    linear: Vec<LinearTerms>,
    gaussians: Vec<Gaussian>,
    offset: f64,
    stats: CompiledDensityStats,
}

impl CompiledDensity {
    /// Compile `graph`.
    ///
    /// # Errors
    /// Returns the reason if some variable type or factor kind is not covered. The graph must
    /// then be evaluated by other means.
    pub fn compile(graph: &FactorGraph) -> Result<Self, String> {
        let mut b = DensityBuilder::new(graph)?;
        for f in graph.factors() {
            // Slots equal coordinates here, checked by `elementwise_transforms`.
            let map = b.program.import(&f.tape)?;
            let args: Vec<u32> = f.args.iter().map(|&a| map[a as usize]).collect();
            b.factor(&f.kind, &args)
                .map_err(|e| format!("factor `{}`: {e}", f.label))?;
        }
        b.finish()
    }

    /// Number of unconstrained coordinates.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Program size.
    #[must_use]
    pub const fn stats(&self) -> CompiledDensityStats {
        self.stats
    }

    /// Log-density at `theta`; `-inf` outside the support or where it is not finite.
    ///
    /// # Panics
    /// Panics if `theta.len() != dim()`.
    #[must_use]
    pub fn log_density(&self, theta: &[f64], scratch: &mut DensityScratch) -> f64 {
        let lj = self.forward::<false>(theta, scratch);
        finite_or_rejected(self.objective::<false>(lj, scratch))
    }

    /// Log-density and gradient at `theta`. Where the value or the gradient is not finite the
    /// result is `-inf` with a zero gradient.
    ///
    /// # Panics
    /// Panics if `theta` or `grad` do not have length `dim()`.
    pub fn log_density_grad(
        &self,
        theta: &[f64],
        grad: &mut [f64],
        scratch: &mut DensityScratch,
    ) -> f64 {
        assert_eq!(grad.len(), self.dim);
        let lj = self.forward::<true>(theta, scratch);
        self.program.clear_adjoints(&mut scratch.program);
        let value = finite_or_rejected(self.objective::<true>(lj, scratch));
        if value == f64::NEG_INFINITY {
            grad.fill(0.0);
            return value;
        }
        self.program.reverse(&mut scratch.program);
        grad.copy_from_slice(&scratch.program.adj[..self.dim]);
        for (&(c, _), &(dx, dlj)) in self.transforms.iter().zip(&scratch.transform_derivs) {
            let c = c as usize;
            grad[c] = grad[c] * dx + dlj;
        }
        if simd::all_finite(grad) {
            value
        } else {
            grad.fill(0.0);
            f64::NEG_INFINITY
        }
    }

    /// Run the program at `theta`; returns the log-Jacobian.
    ///
    /// When `GRAD` is `true`, caches `(dx/dy, d ln|dx/dy| / dy)` for every constrained
    /// coordinate so the reverse pass reuses them without re-evaluating the transforms.
    fn forward<const GRAD: bool>(&self, theta: &[f64], scratch: &mut DensityScratch) -> f64 {
        assert_eq!(theta.len(), self.dim);
        let mut lj = 0.0;
        let derivs = &mut scratch.transform_derivs;
        if GRAD {
            derivs.clear();
            derivs.reserve(self.transforms.len());
        }
        self.program.forward(&mut scratch.program, |slots| {
            slots.copy_from_slice(theta);
            for &(c, t) in &self.transforms {
                let (x, dx, l, dlj) = t.apply(theta[c as usize]);
                slots[c as usize] = x;
                lj += l;
                if GRAD {
                    derivs.push((dx, dlj));
                }
            }
        });
        lj
    }

    /// Sum the objective from the forward values; with `GRAD`, seed the adjoints.
    fn objective<const GRAD: bool>(&self, lj: f64, scratch: &mut DensityScratch) -> f64 {
        let ProgramScratch {
            vals, adj, ta, tb, ..
        } = &mut scratch.program;
        let mut lp = self.offset + lj;
        for t in &self.linear {
            let k = t.coefs.operand();
            lp += vmath::sum_product(t.atoms.slice(vals, t.n, ta), k);
            if GRAD {
                ta.clear();
                ta.resize(t.n, 1.0);
                t.atoms.scatter_add(adj, ta, k);
            }
        }
        for g in &self.gaussians {
            let sigma = g.sigma.map_or(1.0, |s| vals[s as usize]);
            if !(sigma > 0.0) {
                return f64::NEG_INFINITY;
            }
            let prec = 1.0 / (sigma * sigma);
            let mut rss = g.rss_0;
            for rows in &g.narrow {
                rss += rows.accumulate::<GRAD>(prec, vals, adj, ta, tb);
            }
            for row in &g.wide {
                let z = row.atoms.slice(vals, row.coefs.len(), ta);
                let res = row.c + simd::dot(&row.coefs, z);
                rss += res * res;
                if GRAD {
                    row.atoms
                        .scatter_add(adj, &row.coefs, Operand::Same(-prec * res));
                }
            }
            for d in &g.dense {
                rss += d.accumulate::<GRAD>(prec, vals, adj, ta, tb);
            }
            lp -= 0.5 * prec * rss;
            if let Some(s) = g.sigma {
                lp -= g.n * sigma.ln();
                if GRAD {
                    adj[s as usize] += (prec * rss - g.n) / sigma;
                }
            }
        }
        lp
    }
}

impl ColumnRows {
    /// Returns the residual sum of squares; with `GRAD`, adds `-prec` times half its gradient
    /// to the atom adjoints.
    fn accumulate<const GRAD: bool>(
        &self,
        prec: f64,
        vals: &[f64],
        adj: &mut [f64],
        buf: &mut Vec<f64>,
        res: &mut Vec<f64>,
    ) -> f64 {
        let n = self.c.len();
        res.clear();
        res.extend_from_slice(&self.c);
        for (atoms, k) in &self.columns {
            vmath::add_product(res, atoms.slice(vals, n, buf), k.operand());
        }
        let rss = simd::norm_sq(res);
        if GRAD {
            for r in res.iter_mut() {
                *r *= -prec;
            }
            for (atoms, k) in &self.columns {
                atoms.scatter_add(adj, res, k.operand());
            }
        }
        rss
    }
}

impl DenseRows {
    /// Returns `|q + R z|^2`; with `GRAD`, adds `-prec R' (q + R z)` to the atom adjoints.
    fn accumulate<const GRAD: bool>(
        &self,
        prec: f64,
        vals: &[f64],
        adj: &mut [f64],
        z: &mut Vec<f64>,
        back: &mut Vec<f64>,
    ) -> f64 {
        let p = self.q.len();
        let z = self.atoms.slice(vals, p, z);
        back.clear();
        back.resize(p, 0.0);
        let mut rss = 0.0;
        for (i, &q) in self.q.iter().enumerate() {
            let row = &self.r[i * p + i..(i + 1) * p];
            let res = q + simd::dot(row, &z[i..]);
            rss += res * res;
            if GRAD {
                simd::axpy(&mut back[i..], -prec * res, row);
            }
        }
        if GRAD {
            self.atoms.scatter_add(adj, back, Operand::Same(1.0));
        }
        rss
    }
}

/// `ln C(n, y)`.
fn ln_choose(n: f64, y: f64) -> f64 {
    special::lgamma(n + 1.0) - special::lgamma(y + 1.0) - special::lgamma(n - y + 1.0)
}

fn finite_or_rejected(lp: f64) -> f64 {
    if lp.is_finite() {
        lp
    } else {
        f64::NEG_INFINITY
    }
}

/// Transforms of the constrained coordinates. Requires every slot to be a function of the
/// coordinate with the same index.
fn elementwise_transforms(graph: &FactorGraph) -> Result<Vec<(u32, Transform)>, String> {
    let mut out = Vec::new();
    for b in graph.blocks() {
        let transform = match &b.ty {
            VarType::Continuous => None,
            VarType::Constrained(SupportConstraint::LowerBound(lo)) => Some(Transform::Lower(*lo)),
            VarType::Constrained(SupportConstraint::UpperBound(hi)) => Some(Transform::Upper(*hi)),
            VarType::Constrained(SupportConstraint::Bounded { lo, hi }) => {
                Some(Transform::Bounded {
                    lo: *lo,
                    width: hi - lo,
                })
            }
            ty => return Err(format!("variable `{}` has type {ty:?}", b.name)),
        };
        if b.con_offset != b.unc_offset || b.con_dim != b.unc_dim {
            return Err(format!("variable `{}` is not elementwise", b.name));
        }
        if let Some(t) = transform {
            out.extend((b.unc_offset..b.unc_offset + b.unc_dim).map(|c| (node_id(c), t)));
        }
    }
    Ok(out)
}

/// Rows sharing one scale.
#[derive(Clone, Debug, Default)]
struct RowGroup {
    n: f64,
    rows: Vec<Row>,
}

/// Lowers factors into one shared program plus Gaussian rows.
///
/// Values are nodes of the program; [`Self::bind`] turns an expression into one and returns an
/// expression that stands for it.
#[derive(Clone, Debug)]
pub(crate) struct DensityBuilder {
    dim: usize,
    transforms: Vec<(u32, Transform)>,
    program: ProgramBuilder,
    /// Objective terms `coef * node`.
    linear: BTreeMap<u32, f64>,
    /// Gaussian rows by scale node.
    groups: BTreeMap<u32, RowGroup>,
    /// Gaussian rows already divided by their constant scale.
    unit_rows: Vec<Row>,
    /// Deferred `binomial_logit` / `bernoulli_logit` terms `(eta, y, n)` so shared-predictor
    /// GLM rows fuse into one [`ArrayMap::ConstMatMul`].
    logit_rows: Vec<(u32, f64, f64)>,
    offset: f64,
    factors: usize,
}

impl DensityBuilder {
    /// Start a density over the variables of `graph`; its factors are not read.
    ///
    /// # Errors
    /// Returns the reason if some variable is not an elementwise function of its coordinate.
    pub(crate) fn new(graph: &FactorGraph) -> Result<Self, String> {
        let transforms = elementwise_transforms(graph)?;
        let mut slot_ranges = vec![(f64::NEG_INFINITY, f64::INFINITY); graph.dim()];
        for &(c, t) in &transforms {
            slot_ranges[c as usize] = t.range();
        }
        Ok(Self {
            transforms,
            program: ProgramBuilder::new(graph.dim(), slot_ranges),
            ..Self::over_reals(graph.dim())
        })
    }

    /// A builder of values over `n` unbounded inputs.
    pub(crate) fn over_reals(n: usize) -> Self {
        Self {
            dim: n,
            transforms: Vec::new(),
            program: ProgramBuilder::new(n, Vec::new()),
            linear: BTreeMap::new(),
            groups: BTreeMap::new(),
            unit_rows: Vec::new(),
            logit_rows: Vec::new(),
            offset: 0.0,
            factors: 0,
        }
    }

    /// The values computed so far, if no factor was added.
    pub(crate) fn into_program(self) -> Result<ProgramBuilder, String> {
        if self.factors == 0 {
            Ok(self.program)
        } else {
            Err("a factor where only values are expected".into())
        }
    }

    /// Compute `e` once and return an expression that refers to the result.
    pub(crate) fn bind(&mut self, e: &Expr) -> Result<Expr, String> {
        let id = self.program.expr(e)?;
        Ok(self.program.handle(id))
    }

    /// Apply an array operation.
    pub(crate) fn call(&mut self, map: ArrayMap, args: &[Expr]) -> Result<Vec<Expr>, String> {
        let args = self.nodes(args)?;
        let out = self.program.call(map, args);
        Ok(out.into_iter().map(|id| self.program.handle(id)).collect())
    }

    /// Add one factor.
    pub(crate) fn add_factor(&mut self, kind: &FactorKind, args: &[Expr]) -> Result<(), String> {
        let args = self.nodes(args)?;
        self.factor(kind, &args)
    }

    fn nodes(&mut self, exprs: &[Expr]) -> Result<Vec<u32>, String> {
        exprs.iter().map(|e| self.program.expr(e)).collect()
    }

    fn un(&mut self, op: UnOp, a: u32) -> u32 {
        self.program.un(op, a)
    }

    fn bin(&mut self, op: BinOp, a: u32, b: u32) -> u32 {
        self.program.bin(op, a, b)
    }

    /// Add `coef * node` to the objective.
    fn term(&mut self, node: u32, coef: f64) {
        let row = self.program.linearize(&[(node, coef)]);
        self.offset += row.c;
        for (id, k) in row.terms {
            match self.program.node(id) {
                // `k x^2 = -(sqrt(-2k) x)^2 / 2`: one more unit-scale residual.
                TNode::Un(UnOp::Square, x) if k < 0.0 => {
                    let r = self.program.linearize(&[(x, (-2.0 * k).sqrt())]);
                    self.unit_rows.push(r);
                }
                _ => *self.linear.entry(id).or_default() += k,
            }
        }
    }

    /// Add `ln N(r | 0, sigma)` for the residual `row`.
    fn gaussian(&mut self, mut row: Row, sigma: u32) -> Result<(), String> {
        self.offset -= HALF_LN_2PI;
        if let Some(s) = self.program.as_const(sigma) {
            if !(s > 0.0) {
                return Err(format!("constant scale {s}"));
            }
            self.offset -= s.ln();
            row.c /= s;
            for t in &mut row.terms {
                t.1 /= s;
            }
            self.unit_rows.push(row);
        } else {
            let g = self.groups.entry(sigma).or_default();
            g.n += 1.0;
            g.rows.push(row);
        }
        Ok(())
    }

    fn linear_gaussian(&mut self, spec: &LinearGaussianSpec, a: &[u32]) -> Result<(), String> {
        let p = spec.p;
        let n = spec.n;
        if matches!(spec.noise, NoiseKind::PerRowLogVariance) {
            let offset_len = match spec.offset {
                OffsetKind::None => 0,
                OffsetKind::Scalar => 1,
                OffsetKind::PerRow => n,
            };
            let noise_start = p + offset_len;
            let mut x_col_major = vec![0.0; n * p];
            for r in 0..n {
                for j in 0..p {
                    x_col_major[r + n * j] = spec.design[r * p + j];
                }
            }
            let xb = self.program.call(
                ArrayMap::ConstMatMul {
                    m: ConstMatrix::new(n, p, x_col_major),
                    c: 1,
                },
                a[..p].to_vec(),
            );
            for (r, &y) in spec.y.iter().enumerate() {
                let mut mean = xb[r];
                match spec.offset {
                    OffsetKind::None => {}
                    OffsetKind::Scalar => mean = self.bin(BinOp::Add, mean, a[p]),
                    OffsetKind::PerRow => mean = self.bin(BinOp::Add, mean, a[p + r]),
                }
                let yc = self.program.constant(y);
                let res = self.bin(BinOp::Sub, yc, mean);
                let r2 = self.un(UnOp::Square, res);
                let lv = a[noise_start + r];
                let neg_lv = self.un(UnOp::Neg, lv);
                let inv_var = self.un(UnOp::Exp, neg_lv);
                let quad = self.bin(BinOp::Mul, r2, inv_var);
                self.term(quad, -0.5);
                self.term(lv, -0.5);
                self.offset -= HALF_LN_2PI;
            }
            return Ok(());
        }
        let sigma = a[a.len() - 1];
        let mut seeds: Vec<(u32, f64)> = Vec::with_capacity(p + 1);
        for (r, &y) in spec.y.iter().enumerate() {
            seeds.clear();
            seeds.extend((0..p).map(|j| (a[j], -spec.design[r * p + j])));
            match spec.offset {
                OffsetKind::None => {}
                OffsetKind::Scalar => seeds.push((a[p], -1.0)),
                OffsetKind::PerRow => seeds.push((a[p + r], -1.0)),
            }
            let mut row = self.program.linearize(&seeds);
            row.c += y;
            self.gaussian(row, sigma)?;
        }
        Ok(())
    }

    /// Lower one factor. Mirrors `graph::factor::log_density`.
    #[allow(clippy::many_single_char_names)]
    fn factor(&mut self, kind: &FactorKind, a: &[u32]) -> Result<(), String> {
        self.factors += 1;
        match kind {
            FactorKind::Expression => self.term(a[0], 1.0),
            FactorKind::Normal => {
                let row = self.program.linearize(&[(a[0], 1.0), (a[1], -1.0)]);
                self.gaussian(row, a[2])?;
            }
            FactorKind::StdNormal => {
                let one = self.program.constant(1.0);
                let row = self.program.linearize(&[(a[0], 1.0)]);
                self.gaussian(row, one)?;
            }
            FactorKind::LogNormal => {
                self.require(a[0], POSITIVE, "outcome")?;
                let lx = self.un(UnOp::Ln, a[0]);
                self.term(lx, -1.0);
                let row = self.program.linearize(&[(lx, 1.0), (a[1], -1.0)]);
                self.gaussian(row, a[2])?;
            }
            FactorKind::LinearGaussian(spec) => self.linear_gaussian(spec, a)?,
            FactorKind::StudentT => {
                // ln G((v+1)/2) - ln G(v/2) - ln(v pi)/2 - ln s - (v+1)/2 ln(1 + z^2/v)
                let (nu, sigma) = (a[1], a[3]);
                self.require(nu, POSITIVE, "degrees of freedom")?;
                self.require(sigma, POSITIVE, "scale")?;
                let one = self.program.constant(1.0);
                let half = self.program.constant(0.5);
                let nu1 = self.bin(BinOp::Add, nu, one);
                let half_nu1 = self.bin(BinOp::Mul, half, nu1);
                let half_nu = self.bin(BinOp::Mul, half, nu);
                for (x, op, k) in [
                    (half_nu1, UnOp::Lgamma, 1.0),
                    (half_nu, UnOp::Lgamma, -1.0),
                    (nu, UnOp::Ln, -0.5),
                    (sigma, UnOp::Ln, -1.0),
                ] {
                    let t = self.un(op, x);
                    self.term(t, k);
                }
                self.offset -= 0.5 * special::LN_PI;
                let z2 = self.squared_z(a[0], a[2], sigma);
                let ratio = self.bin(BinOp::Div, z2, nu);
                let tail = self.un(UnOp::Ln1p, ratio);
                let t = self.bin(BinOp::Mul, half_nu1, tail);
                self.term(t, -1.0);
            }
            FactorKind::Cauchy => {
                self.require(a[2], POSITIVE, "scale")?;
                self.offset -= special::LN_PI;
                let ls = self.un(UnOp::Ln, a[2]);
                self.term(ls, -1.0);
                let z2 = self.squared_z(a[0], a[1], a[2]);
                let tail = self.un(UnOp::Ln1p, z2);
                self.term(tail, -1.0);
            }
            FactorKind::Gamma => {
                for (x, what) in a.iter().zip(["outcome", "shape", "scale"]) {
                    self.require(*x, POSITIVE, what)?;
                }
                self.shape_scale(a[0], a[1], a[2], 1.0);
                let bx = self.bin(BinOp::Mul, a[2], a[0]);
                self.term(bx, -1.0);
            }
            FactorKind::InvGamma => {
                for (x, what) in a.iter().zip(["outcome", "shape", "scale"]) {
                    self.require(*x, POSITIVE, what)?;
                }
                self.shape_scale(a[0], a[1], a[2], -1.0);
                let bx = self.bin(BinOp::Div, a[2], a[0]);
                self.term(bx, -1.0);
            }
            FactorKind::Beta => {
                let (x, p, q) = (a[0], a[1], a[2]);
                self.require(x, (0.0, 1.0), "outcome")?;
                self.require(p, POSITIVE, "shape")?;
                self.require(q, POSITIVE, "shape")?;
                let one = self.program.constant(1.0);
                let lx = self.un(UnOp::Ln, x);
                let nx = self.un(UnOp::Neg, x);
                let l1x = self.un(UnOp::Ln1p, nx);
                for (shape, l) in [(p, lx), (q, l1x)] {
                    let m1 = self.bin(BinOp::Sub, shape, one);
                    let t = self.bin(BinOp::Mul, m1, l);
                    self.term(t, 1.0);
                }
                let pq = self.bin(BinOp::Add, p, q);
                for (s, k) in [(pq, 1.0), (p, -1.0), (q, -1.0)] {
                    let t = self.un(UnOp::Lgamma, s);
                    self.term(t, k);
                }
            }
            FactorKind::Exponential => {
                self.require(a[0], POSITIVE, "outcome")?;
                self.require(a[1], POSITIVE, "rate")?;
                let ll = self.un(UnOp::Ln, a[1]);
                self.term(ll, 1.0);
                let lx = self.bin(BinOp::Mul, a[1], a[0]);
                self.term(lx, -1.0);
            }
            FactorKind::Poisson { k } => {
                let kf = *k as f64;
                self.require(a[0], POSITIVE, "rate")?;
                self.offset -= special::lgamma(kf + 1.0);
                self.term(a[0], -1.0);
                if *k > 0 {
                    let ll = self.un(UnOp::Ln, a[0]);
                    self.term(ll, kf);
                }
            }
            FactorKind::BernoulliLogit { y } => self.binomial_logit(a[0], f64::from(*y), 1.0),
            FactorKind::BinomialLogit { y, n } => {
                let (yf, nf) = (*y as f64, *n as f64);
                self.offset += ln_choose(nf, yf);
                self.binomial_logit(a[0], yf, nf);
            }
            FactorKind::Binomial { y, n } => {
                let (yf, nf) = (*y as f64, *n as f64);
                self.require(a[0], (0.0, 1.0), "probability")?;
                self.offset += ln_choose(nf, yf);
                if yf > 0.0 {
                    let lp = self.un(UnOp::Ln, a[0]);
                    self.term(lp, yf);
                }
                if yf < nf {
                    let q = self.un(UnOp::Neg, a[0]);
                    let lq = self.un(UnOp::Ln1p, q);
                    self.term(lq, nf - yf);
                }
            }
            FactorKind::LogBarrier { n } => {
                let l = self.un(UnOp::Ln, a[0]);
                self.term(l, *n);
            }
            kind => return Err(format!("kind `{}` is not compiled", kind.name())),
        }
        Ok(())
    }

    /// `y eta - n softplus(eta)`. Deferred to [`Self::lower_logit_rows`] so shared-predictor
    /// GLM rows fuse into one [`ArrayMap::ConstMatMul`] while identical `eta` still share one
    /// softplus.
    fn binomial_logit(&mut self, eta: u32, y: f64, n: f64) {
        self.logit_rows.push((eta, y, n));
    }

    fn lower_logit_rows(&mut self) {
        let rows = core::mem::take(&mut self.logit_rows);
        if rows.is_empty() {
            return;
        }
        // Group linearized rows by their atom support so shared-design GLM predictors
        // (`alpha + X * beta`) become a single `ConstMatMul` call.
        let mut by_support: BTreeMap<Vec<u32>, Vec<(usize, Row)>> = BTreeMap::new();
        for (idx, &(eta, _, _)) in rows.iter().enumerate() {
            let lin = self.program.linearize(&[(eta, 1.0)]);
            let support: Vec<u32> = lin.terms.iter().map(|&(a, _)| a).collect();
            by_support.entry(support).or_default().push((idx, lin));
        }
        for (atoms, group) in by_support {
            let k = atoms.len();
            let nr = group.len();
            if k >= 2 && nr * k >= 64 {
                let mut x_col_major = vec![0.0; nr * k];
                for (r, (_, lin)) in group.iter().enumerate() {
                    for (j, &(_, coef)) in lin.terms.iter().enumerate() {
                        x_col_major[r + nr * j] = coef;
                    }
                }
                let m = ConstMatrix::new(nr, k, x_col_major);
                let out = self.program.call(ArrayMap::ConstMatMul { m, c: 1 }, atoms);
                for ((idx, lin), node) in group.into_iter().zip(out) {
                    let (_, y, n) = rows[idx];
                    let eta = if lin.c == 0.0 {
                        node
                    } else {
                        let c = self.program.constant(lin.c);
                        self.bin(BinOp::Add, node, c)
                    };
                    let s = self.un(UnOp::Softplus, eta);
                    self.term(eta, y);
                    self.term(s, -n);
                }
            } else {
                for (idx, _) in group {
                    let (eta, y, n) = rows[idx];
                    let s = self.un(UnOp::Softplus, eta);
                    self.term(eta, y);
                    self.term(s, -n);
                }
            }
        }
    }

    /// `((x - mu) / sigma)^2`.
    fn squared_z(&mut self, x: u32, mu: u32, sigma: u32) -> u32 {
        let r = self.bin(BinOp::Sub, x, mu);
        let z = self.bin(BinOp::Div, r, sigma);
        self.un(UnOp::Square, z)
    }

    /// `alpha ln beta - ln G(alpha) + (sign alpha - 1) ln x`, shared by the gamma families.
    fn shape_scale(&mut self, x: u32, alpha: u32, beta: u32, sign: f64) {
        let lb = self.un(UnOp::Ln, beta);
        let lx = self.un(UnOp::Ln, x);
        let g = self.un(UnOp::Lgamma, alpha);
        let ab = self.bin(BinOp::Mul, alpha, lb);
        let ax = self.bin(BinOp::Mul, alpha, lx);
        self.term(ab, 1.0);
        self.term(g, -1.0);
        self.term(ax, sign);
        self.term(lx, -1.0);
    }

    /// Require `lo <= node <= hi` to follow from the structure. The density formulas alone do
    /// not reject every point outside the support (`ln x` drops out of `gamma(x | 1, b)`).
    fn require(&mut self, id: u32, (lo, hi): (f64, f64), what: &str) -> Result<(), String> {
        let (l, h) = self.program.range(id);
        if l >= lo && h <= hi {
            Ok(())
        } else {
            Err(format!("{what} is not known to lie in [{lo}, {hi}]"))
        }
    }

    /// Reduce the rows and lay out the program.
    pub(crate) fn finish(mut self) -> Result<CompiledDensity, String> {
        self.lower_logit_rows();
        let mut gaussian_rows = self.unit_rows.len();
        let mut reduced: Vec<(Option<u32>, f64, ReducedRows)> = Vec::new();
        for (sigma, g) in core::mem::take(&mut self.groups) {
            gaussian_rows += g.rows.len();
            if g.rows.len() == 1 {
                // A scale used once (per-observation noise) is cheaper in batched form.
                self.require(sigma, POSITIVE, "scale")?;
                let r = self.program.materialize(&g.rows[0]);
                let z2 = if let TNode::Un(UnOp::Sqrt, variance) = self.program.node(sigma) {
                    let r2 = self.un(UnOp::Square, r);
                    self.bin(BinOp::Div, r2, variance)
                } else {
                    let z = self.bin(BinOp::Div, r, sigma);
                    self.un(UnOp::Square, z)
                };
                *self.linear.entry(z2).or_default() -= 0.5;
                let ls = self.un(UnOp::Ln, sigma);
                self.term(ls, -1.0);
            } else {
                let rows = self.expand_products(g.rows);
                reduced.push((Some(sigma), g.n, reduce_rows(rows)));
            }
        }
        let unit = core::mem::take(&mut self.unit_rows);
        if !unit.is_empty() {
            reduced.push((None, 0.0, reduce_rows(self.expand_products(unit))));
        }
        self.linear.retain(|_, k| *k != 0.0);
        if !self.offset.is_finite() {
            return Err("constant term is not finite".into());
        }

        let mut roots: Vec<u32> = self.linear.keys().copied().collect();
        for (sigma, _, r) in &reduced {
            roots.extend(sigma);
            roots.extend(r.sparse.iter().flat_map(|r| r.terms.iter().map(|t| t.0)));
            roots.extend(r.dense.iter().flat_map(|d| &d.atoms));
        }
        let (program, position) = self.program.finish(&roots);
        let stats = CompiledDensityStats {
            factors: self.factors,
            operations: program.operations(),
            gaussian_rows,
            reduced_rows: reduced
                .iter()
                .map(|(_, _, r)| r.sparse.len() + r.dense.iter().map(|d| d.q.len()).sum::<usize>())
                .sum(),
        };
        let gaussians = reduced
            .into_iter()
            .map(|(sigma, n, r)| Gaussian::new(sigma, n, r, &position))
            .collect();
        let mut terms: Vec<(u32, f64)> = self
            .linear
            .iter()
            .map(|(&i, &k)| (position[i as usize], k))
            .collect();
        terms.sort_unstable_by_key(|t| t.0);
        let atoms = [terms.iter().map(|t| t.0).collect()];
        let (order, segments) = arrange(&atoms);
        let linear = segments
            .into_iter()
            .map(|mut s| LinearTerms {
                n: s.range.len(),
                atoms: s.columns.remove(0),
                coefs: Coefs::new(order[s.range].iter().map(|&i| terms[i].1).collect()),
            })
            .collect();
        Ok(CompiledDensity {
            dim: self.dim,
            transforms: self.transforms,
            program,
            linear,
            gaussians,
            offset: self.offset,
            stats,
        })
    }

    /// Replace entries of products `X v` by their terms in `v` where the rows outnumber the
    /// columns of `X`, so that the reduction can act on them.
    fn expand_products(&self, rows: Vec<Row>) -> Vec<Row> {
        let n = rows.len();
        let expand = |row: Row| {
            let mut seeds: Vec<(u32, f64)> = Vec::new();
            let mut expanded = false;
            for &(id, k) in &row.terms {
                match self.program.output_of(id) {
                    Some((ArrayMap::ConstMatMul { m, c: 1 }, args, i)) if m.cols < n => {
                        seeds.extend(args.iter().zip(m.row(i)).map(|(&a, x)| (a, k * x)));
                        expanded = true;
                    }
                    _ => seeds.push((id, k)),
                }
            }
            if !expanded {
                return row;
            }
            let mut out = self.program.linearize(&seeds);
            out.c += row.c;
            out
        };
        rows.into_iter().map(expand).collect()
    }
}

impl Gaussian {
    fn new(sigma: Option<u32>, n: f64, rows: ReducedRows, position: &[u32]) -> Self {
        let at = |id: u32| position[id as usize];
        let mut wide = Vec::new();
        let mut by_width: BTreeMap<usize, Vec<Row>> = BTreeMap::new();
        for mut row in rows.sparse {
            for t in &mut row.terms {
                t.0 = at(t.0);
            }
            row.terms.sort_unstable_by_key(|t| t.0);
            if row.terms.len() <= MAX_COLUMN_WIDTH {
                by_width.entry(row.terms.len()).or_default().push(row);
            } else {
                let atoms: Vec<u32> = row.terms.iter().map(|t| t.0).collect();
                wide.push(WideRow {
                    c: row.c,
                    atoms: Index::new(&atoms),
                    coefs: row.terms.iter().map(|t| t.1).collect(),
                });
            }
        }
        let mut narrow = Vec::new();
        for (w, rows) in by_width {
            let columns: Vec<Vec<u32>> = (0..w)
                .map(|j| rows.iter().map(|r| r.terms[j].0).collect())
                .collect();
            let (order, segments) = arrange(&columns);
            for s in segments {
                let members = &order[s.range];
                let coefs =
                    |j: usize| Coefs::new(members.iter().map(|&i| rows[i].terms[j].1).collect());
                narrow.push(ColumnRows {
                    c: members.iter().map(|&i| rows[i].c).collect(),
                    columns: s
                        .columns
                        .into_iter()
                        .enumerate()
                        .map(|(j, atoms)| (atoms, coefs(j)))
                        .collect(),
                });
            }
        }
        let dense = rows
            .dense
            .into_iter()
            .map(|d| DenseRows {
                atoms: Index::new(&d.atoms.iter().map(|&a| at(a)).collect::<Vec<u32>>()),
                r: d.r,
                q: d.q,
            })
            .collect();
        Self {
            sigma: sigma.map(at),
            n,
            rss_0: rows.rss_0,
            narrow,
            wide,
            dense,
        }
    }
}

/// Triangular rows over the nodes `atoms`.
struct Triangle {
    atoms: Vec<u32>,
    r: Vec<f64>,
    q: Vec<f64>,
}

/// Rows equivalent to the input: `sum_in r^2 = rss_0 + sum_sparse r^2 + sum_dense |q + R z|^2`
/// for every value of the atoms.
struct ReducedRows {
    rss_0: f64,
    sparse: Vec<Row>,
    dense: Vec<Triangle>,
}

fn reduce_rows(rows: Vec<Row>) -> ReducedRows {
    let (mut rss_0, cells) = merge_equal_slopes(rows);
    let mut by_support: BTreeMap<Vec<u32>, Vec<Row>> = BTreeMap::new();
    for row in cells {
        let support = row.terms.iter().map(|t| t.0).collect();
        by_support.entry(support).or_default().push(row);
    }
    let (mut sparse, mut dense) = (Vec::new(), Vec::new());
    for (atoms, rows) in by_support {
        if atoms.len() <= MAX_QR_ATOMS && rows.len() > atoms.len() + 1 {
            let (d, rest) = triangularize(atoms, &rows);
            dense.push(d);
            rss_0 += rest;
        } else {
            sparse.extend(rows);
        }
    }
    // Rows over differing supports (dummy-coded designs) can still share few atoms overall.
    let mut union: Vec<u32> = dense
        .iter()
        .flat_map(|d| d.atoms.iter().copied())
        .chain(sparse.iter().flat_map(|r| r.terms.iter().map(|t| t.0)))
        .collect();
    union.sort_unstable();
    union.dedup();
    let p = union.len();
    let cost = sparse.iter().map(|r| r.terms.len()).sum::<usize>()
        + dense
            .iter()
            .map(|d| d.atoms.len() * (d.atoms.len() + 1) / 2)
            .sum::<usize>();
    if dense.len() + sparse.len() > 1 && p > 0 && p <= MAX_QR_ATOMS && p * (p + 1) / 2 < cost {
        for d in dense.drain(..) {
            let w = d.atoms.len();
            sparse.extend(d.q.iter().enumerate().map(|(i, &c)| Row {
                c,
                terms: (i..w).map(|j| (d.atoms[j], d.r[i * w + j])).collect(),
            }));
        }
        let (d, rest) = triangularize(union, &sparse);
        rss_0 += rest;
        sparse.clear();
        dense.push(d);
    }
    ReducedRows {
        rss_0,
        sparse,
        dense,
    }
}

/// `n` rows `c_i + m` with a common `m` satisfy
/// `sum (c_i + m)^2 = n (mean(c) + m)^2 + sum (c_i - mean(c))^2`.
/// Returns the summed within-cell squares and one row per cell, in order of first appearance.
fn merge_equal_slopes(rows: Vec<Row>) -> (f64, Vec<Row>) {
    struct Cell {
        row: Row,
        n: f64,
        within: f64,
    }
    let mut index: HashMap<Vec<(u32, u64)>, usize> = HashMap::with_capacity(rows.len());
    let mut cells: Vec<Cell> = Vec::new();
    for row in rows {
        let key = row.terms.iter().map(|&(a, k)| (a, k.to_bits())).collect();
        if let Some(&i) = index.get(&key) {
            // Welford update of the cell mean (held in `row.c`) and squared deviations.
            let cell = &mut cells[i];
            cell.n += 1.0;
            let delta = row.c - cell.row.c;
            cell.row.c += delta / cell.n;
            cell.within += delta * (row.c - cell.row.c);
        } else {
            index.insert(key, cells.len());
            cells.push(Cell {
                row,
                n: 1.0,
                within: 0.0,
            });
        }
    }
    let mut rss_0 = 0.0;
    let mut out = Vec::with_capacity(cells.len());
    for Cell { mut row, n, within } in cells {
        rss_0 += within;
        if row.terms.is_empty() {
            rss_0 += n * row.c * row.c;
            continue;
        }
        let w = n.sqrt();
        row.c *= w;
        for t in &mut row.terms {
            t.1 *= w;
        }
        out.push(row);
    }
    (rss_0, out)
}

/// Householder QR of the rows `[A | c]`. Returns `(R, q)` with
/// `sum_i (c_i + a_i' z)^2 = |q + R z|^2 + rest`.
fn triangularize(atoms: Vec<u32>, rows: &[Row]) -> (Triangle, f64) {
    let p = atoms.len();
    let w = p + 1;
    // Work in chunks appended below the running factor, so memory stays `O(p^2)`.
    let chunk = (4 * w).max(64);
    let mut m: Vec<f64> = Vec::with_capacity((w + chunk) * w);
    for part in rows.chunks(chunk) {
        for row in part {
            let start = m.len();
            m.resize(start + w, 0.0);
            for &(a, k) in &row.terms {
                let j = atoms.binary_search(&a).expect("atom outside the support");
                m[start + j] = k;
            }
            m[start + p] = row.c;
        }
        householder_in_place(&mut m, w);
    }
    let n = m.len() / w;
    let mut r = vec![0.0; p * p];
    let mut q = vec![0.0; p];
    for i in 0..p.min(n) {
        r[i * p + i..(i + 1) * p].copy_from_slice(&m[i * w + i..i * w + p]);
        q[i] = m[i * w + p];
    }
    let rest = if n > p { m[p * w + p] } else { 0.0 };
    (Triangle { atoms, r, q }, rest * rest)
}

/// Replace the row-major matrix `m` with `w` columns by its upper triangular QR factor
/// (at most `w` rows are kept).
fn householder_in_place(m: &mut Vec<f64>, w: usize) {
    let n = m.len() / w;
    let mut dots = vec![0.0; w];
    for k in 0..w.min(n) {
        let scale = (k..n).fold(0.0_f64, |s, i| s.max(m[i * w + k].abs()));
        if scale == 0.0 {
            continue;
        }
        let norm = scale
            * (k..n)
                .map(|i| (m[i * w + k] / scale).powi(2))
                .sum::<f64>()
                .sqrt();
        let head = m[k * w + k];
        let alpha = if head > 0.0 { -norm } else { norm };
        // Reflector v = x - alpha e_1, stored in column k; |v|^2 / 2 = alpha (alpha - head).
        let half_sq = alpha * (alpha - head);
        m[k * w + k] = head - alpha;
        dots[k + 1..].fill(0.0);
        for i in k..n {
            let row = &m[i * w..(i + 1) * w];
            let v = row[k];
            for (d, &x) in dots[k + 1..].iter_mut().zip(&row[k + 1..]) {
                *d += v * x;
            }
        }
        for i in k..n {
            let row = &mut m[i * w..(i + 1) * w];
            let f = row[k] / half_sq;
            for (x, &d) in row[k + 1..].iter_mut().zip(&dots[k + 1..]) {
                *x -= f * d;
            }
            row[k] = 0.0;
        }
        m[k * w + k] = alpha;
    }
    m.truncate(w.min(n) * w);
}

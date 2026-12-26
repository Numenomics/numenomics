//! Ordered-cutpoint prefix integration (Astra A3).
//!
//! When `L >= 2` consecutive interior ordinal categories are empty, the `m = L - 1`
//! cutpoints strictly between them appear in no likelihood term; only their priors and the
//! ordering constraint `lo < s_1 < ... < s_m < hi` remain. The Stage-0 planner eliminates
//! such a run only when every interior cutpoint is **flat** (no prior factor): then the
//! marginal is the closed form `(hi - lo)^m / m!` and restoration draws exact uniform order
//! statistics. A spec with weights (constructed outside the planner) is evaluated
//! numerically — not exactly — via the forward prefix recursion
//!
//! ```text
//! H_0 = 1,   H_j(t) = \int_lo^t w_j(s) H_{j-1}(s) ds,   marginal = H_m(hi),
//! ```
//!
//! evaluated on a piecewise Chebyshev–Lobatto representation with a spectral
//! cumulative-integration matrix (fixed panels: a quadrature error, not round-off).
//! Its backward restoration samples `s_m ~ w_m H_{m-1}` on `(lo, hi)`, then
//! `s_j ~ w_j H_{j-1}` on `(lo, s_{j+1})`, by bisection on the interpolated `H_j`.

use core::f64::consts::PI;
use core::ops::Deref;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, OnceLock};

use serde::{Deserialize, Serialize};

use crate::error::{IrError, IrResult};
use crate::graph::{FactorKind, FactorNode, LocalTape, SlotSource};
use crate::quadrature;
use crate::scalar::Real;
use numenomics_core::rng::Substream;

/// Planner-produced marginal of `m` interior cutpoints.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OrderedPrefixSpec {
    /// Number of integrated cutpoints.
    pub m: usize,
    /// Prior members of each integrated cutpoint (its slot bound to the tape hole).
    pub weights: Vec<Vec<FactorNode>>,
    /// Tape computing the integration bounds.
    pub bound_tape: LocalTape,
    /// Root of the lower bound `lo`.
    pub lo_root: u32,
    /// Root of the upper bound `hi`.
    pub hi_root: u32,
    /// Chebyshev–Lobatto polynomial degree per panel.
    pub degree: usize,
    /// Names of the integrated cutpoints.
    pub names: Vec<String>,
}

/// Chebyshev–Lobatto nodes on `[-1, 1]` (ascending) and the cumulative integration matrix
/// `S[i][k] = \int_{-1}^{x_i} l_k(t) dt` of the Lagrange basis.
#[derive(Clone, Debug)]
pub(crate) struct ChebRule {
    pub(crate) nodes: Vec<f64>,
    pub(crate) bary: Vec<f64>,
    pub(crate) cumint: Vec<f64>,
}

/// Highest polynomial degree served from the lock-free inline `OnceLock` cache.
const INLINE_CHEB_CACHE_MAX_DEG: usize = 64;

static INLINE_CHEB_CACHE: [OnceLock<ChebRule>; INLINE_CHEB_CACHE_MAX_DEG + 1] =
    [const { OnceLock::new() }; INLINE_CHEB_CACHE_MAX_DEG + 1];

static OVERFLOW_CHEB_CACHE: OnceLock<Mutex<BTreeMap<usize, Arc<ChebRule>>>> = OnceLock::new();

/// Borrowed handle to a cached [`ChebRule`].
pub(crate) enum CachedChebRule {
    Static(&'static ChebRule),
    Owned(Arc<ChebRule>),
}

impl Deref for CachedChebRule {
    type Target = ChebRule;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Static(r) => r,
            Self::Owned(r) => r,
        }
    }
}

impl ChebRule {
    /// Cached Chebyshev–Lobatto rule for polynomial degree `n` (lock-free for `n <= 64`,
    /// deterministic, zero `unsafe`, WASM-clean).
    pub(crate) fn cached(n: usize) -> CachedChebRule {
        if let Some(slot) = INLINE_CHEB_CACHE.get(n) {
            return CachedChebRule::Static(slot.get_or_init(|| Self::new(n)));
        }
        let cache = OVERFLOW_CHEB_CACHE.get_or_init(|| Mutex::new(BTreeMap::new()));
        let mut guard = cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let rule = guard
            .entry(n)
            .or_insert_with(|| Arc::new(Self::new(n)))
            .clone();
        CachedChebRule::Owned(rule)
    }

    pub(crate) fn new(n: usize) -> Self {
        #[allow(clippy::cast_precision_loss)]
        let nf = n as f64;
        let nodes: Vec<f64> = (0..=n).map(|k| -((k as f64) * PI / nf).cos()).collect();
        let bary: Vec<f64> = (0..=n)
            .map(|k| {
                let s = if k % 2 == 0 { 1.0 } else { -1.0 };
                if k == 0 || k == n { 0.5 * s } else { s }
            })
            .collect();
        let (gx, gw) = quadrature::gauss_legendre(n + 1);
        let mut cumint = vec![0.0; (n + 1) * (n + 1)];
        let mut basis = vec![0.0; n + 1];
        for i in 0..=n {
            let half = f64::midpoint(nodes[i], 1.0);
            for (t, w) in gx.iter().zip(&gw) {
                let x = -1.0 + half * (1.0 + t);
                lagrange_basis(&nodes, &bary, x, &mut basis);
                for k in 0..=n {
                    cumint[i * (n + 1) + k] += w * half * basis[k];
                }
            }
        }
        Self {
            nodes,
            bary,
            cumint,
        }
    }

    /// Barycentric interpolation of nodal values at `x in [-1, 1]`.
    pub(crate) fn interpolate(&self, vals: &[f64], x: f64) -> f64 {
        let mut num = 0.0;
        let mut den = 0.0;
        for (k, (&xk, &wk)) in self.nodes.iter().zip(&self.bary).enumerate() {
            let d = x - xk;
            if d == 0.0 {
                return vals[k];
            }
            num += wk / d * vals[k];
            den += wk / d;
        }
        num / den
    }
}

// An exact node hit selects the cardinal basis function (barycentric formula is 0/0 there).
#[allow(clippy::float_cmp)]
fn lagrange_basis(nodes: &[f64], bary: &[f64], x: f64, out: &mut [f64]) {
    if let Some(k) = nodes.iter().position(|&xk| xk == x) {
        out.fill(0.0);
        out[k] = 1.0;
        return;
    }
    let mut den = 0.0;
    for (k, (&xk, &wk)) in nodes.iter().zip(bary).enumerate() {
        out[k] = wk / (x - xk);
        den += out[k];
    }
    for o in out.iter_mut() {
        *o /= den;
    }
}

/// Source wrapper exposing the outer slots unchanged.
struct Outer<'a, T>(&'a dyn SlotSource<T>);
impl<T: Real> SlotSource<T> for Outer<'_, T> {
    fn slot(&self, s: usize) -> T {
        self.0.slot(s)
    }
    fn disc(&self, s: usize) -> i64 {
        self.0.disc(s)
    }
}

fn log_weight<T: Real>(members: &[FactorNode], src: &dyn SlotSource<T>, s: &T) -> IrResult<T> {
    let outer = Outer(src);
    let mut total = T::cst(0.0);
    for m in members {
        let vals = m.tape.eval(&outer, Some(s))?;
        total = total + crate::graph::factor_log_density_from_vals(m, &vals, &outer)?;
    }
    Ok(total)
}

/// Panel count: resolve the smallest Normal prior scale with two panels per scale unit.
fn panel_count<T: Real>(spec: &OrderedPrefixSpec, src: &dyn SlotSource<T>, width: f64) -> usize {
    let mut scale = f64::INFINITY;
    for ws in &spec.weights {
        for m in ws {
            if matches!(m.kind, FactorKind::Normal)
                && let Ok(vals) = m.tape.eval(src, Some(&T::cst(0.0)))
            {
                let s = vals[m.args[2] as usize].value().abs();
                if s > 0.0 {
                    scale = scale.min(s);
                }
            }
        }
    }
    if !scale.is_finite() {
        scale = width / 8.0;
    }
    let p = (2.0 * width / scale).ceil();
    if p.is_finite() && p >= 1.0 {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let p = p.min(4096.0) as usize;
        p.max(1)
    } else {
        1
    }
}

/// Forward recursion state: per-level scaled nodal values of `H_j` and the log scales.
pub(crate) struct Prefix<T> {
    pub(crate) lo: T,
    pub(crate) hi: T,
    pub(crate) panels: usize,
    pub(crate) h: Vec<Vec<T>>,
    pub(crate) log_scale: Vec<f64>,
}

pub(crate) fn forward<T: Real>(
    spec: &OrderedPrefixSpec,
    src: &dyn SlotSource<T>,
    rule: &ChebRule,
    record_levels: bool,
) -> IrResult<Prefix<T>> {
    let bvals = spec.bound_tape.eval(src, None)?;
    let lo = bvals[spec.lo_root as usize].clone();
    let hi = bvals[spec.hi_root as usize].clone();
    let width = hi.clone() - lo.clone();
    if !(width.value() > 0.0) {
        return Err(IrError::InvalidGraph(
            "ordered prefix bounds not increasing".into(),
        ));
    }
    let panels = panel_count(spec, src, width.value());
    let n = spec.degree;
    #[allow(clippy::cast_precision_loss)]
    let hp = width / T::cst(panels as f64);
    let mut xs: Vec<T> = Vec::with_capacity(panels * (n + 1));
    for q in 0..panels {
        for &xi in &rule.nodes {
            #[allow(clippy::cast_precision_loss)]
            let off = q as f64 + f64::midpoint(xi, 1.0);
            xs.push(lo.clone() + hp.scale(off));
        }
    }
    let mut prev: Vec<T> = vec![T::cst(1.0); xs.len()];
    let mut levels = if record_levels {
        Vec::with_capacity(spec.m)
    } else {
        Vec::with_capacity(usize::from(spec.m > 0))
    };
    let mut log_scale = Vec::with_capacity(spec.m);
    let mut total_shift = 0.0;
    let last_idx = spec.weights.len().saturating_sub(1);
    for (lvl, members) in spec.weights.iter().enumerate() {
        let lw: Vec<T> = xs
            .iter()
            .map(|x| log_weight(members, src, x))
            .collect::<IrResult<_>>()?;
        let shift = lw
            .iter()
            .zip(&prev)
            .map(|(l, h)| l.value() + h.value().max(f64::MIN_POSITIVE).ln())
            .fold(f64::NEG_INFINITY, f64::max);
        let shift = if shift.is_finite() { shift } else { 0.0 };
        let f: Vec<T> = lw
            .iter()
            .zip(&prev)
            .map(|(l, h)| l.add_f(-shift).exp() * h.clone())
            .collect();
        let mut cur: Vec<T> = Vec::with_capacity(xs.len());
        let mut base = T::cst(0.0);
        let half = hp.scale(0.5);
        for q in 0..panels {
            let fq = &f[q * (n + 1)..(q + 1) * (n + 1)];
            for i in 0..=n {
                let mut acc = T::cst(0.0);
                for (k, fk) in fq.iter().enumerate() {
                    let s = rule.cumint[i * (n + 1) + k];
                    if s != 0.0 {
                        acc = acc + fk.scale(s);
                    }
                }
                cur.push(base.clone() + half.clone() * acc);
            }
            base = cur[cur.len() - 1].clone();
        }
        total_shift += shift;
        log_scale.push(total_shift);
        if record_levels {
            levels.push(cur.clone());
            prev = cur;
        } else if lvl == last_idx {
            levels.push(cur);
            break;
        } else {
            prev = cur;
        }
    }
    Ok(Prefix {
        lo,
        hi,
        panels,
        h: levels,
        log_scale,
    })
}

/// Exact closed-form log-volume `ln((width)^m / m!)` for `m` flat/uniform ordered cutpoints
/// on an interval of length `width > 0` (Lean `OrdinalAndWalls.prefix_uniform`).
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn prefix_uniform_log_volume(width: f64, m: usize) -> f64 {
    let mut ln_fact = 0.0_f64;
    for k in 2..=m {
        ln_fact += (k as f64).ln();
    }
    (m as f64) * width.ln() - ln_fact
}

/// Marginal `ln H_m(hi)`: exact for flat specs (the only ones the planner builds),
/// fixed-panel quadrature otherwise.
///
/// Uses the closed-form `(hi - lo)^m / m!` fast path (`OrdinalAndWalls.prefix_uniform`) when
/// all interior cutpoints have flat/uniform weights, bypassing Chebyshev–Lobatto quadrature.
///
/// # Errors
/// Propagates tape errors and invalid bounds.
pub(crate) fn marginal_log_density<T: Real>(
    spec: &OrderedPrefixSpec,
    src: &dyn SlotSource<T>,
) -> IrResult<T> {
    if spec.weights.iter().all(Vec::is_empty) {
        let bvals = spec.bound_tape.eval(src, None)?;
        let lo = bvals[spec.lo_root as usize].clone();
        let hi = bvals[spec.hi_root as usize].clone();
        let width = hi - lo;
        if !(width.value() > 0.0) {
            return Err(IrError::InvalidGraph(
                "ordered prefix bounds not increasing".into(),
            ));
        }
        let mut ln_fact = 0.0_f64;
        for k in 2..=spec.m {
            #[allow(clippy::cast_precision_loss)]
            {
                ln_fact += (k as f64).ln();
            }
        }
        #[allow(clippy::cast_precision_loss)]
        return Ok(width.ln().scale(spec.m as f64) - T::cst(ln_fact));
    }
    let rule = ChebRule::cached(spec.degree);
    let pre = forward(spec, src, &rule, false)?;
    let last = pre
        .h
        .last()
        .and_then(|v| v.last())
        .cloned()
        .unwrap_or_else(|| T::cst(1.0));
    Ok(last
        .ln()
        .add_f(pre.log_scale.last().copied().unwrap_or(0.0)))
}

fn eval_level(pre: &Prefix<f64>, rule: &ChebRule, level: usize, s: f64) -> f64 {
    let n = rule.nodes.len() - 1;
    let width = pre.hi - pre.lo;
    #[allow(clippy::cast_precision_loss)]
    let pf = pre.panels as f64;
    let u = ((s - pre.lo) / width * pf).clamp(0.0, pf);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let q = (u.floor() as usize).min(pre.panels - 1);
    #[allow(clippy::cast_precision_loss)]
    let x = 2.0 * (u - q as f64) - 1.0;
    rule.interpolate(&pre.h[level][q * (n + 1)..(q + 1) * (n + 1)], x)
}

/// Backward restoration of the integrated cutpoints given the bounds (exact for flat specs,
/// the only ones the planner builds; interpolated CDF inversion otherwise).
///
/// Uses the exact analytic inverse CDF `c_j = lo + (upper - lo) * U^{1/(j+1)}` when all
/// interior cutpoints have flat/uniform weights (`OrdinalAndWalls.prefix_uniform`).
///
/// # Errors
/// Propagates tape errors.
pub fn sample_conditional(
    spec: &OrderedPrefixSpec,
    src: &dyn SlotSource<f64>,
    rng: &mut Substream,
) -> IrResult<Vec<f64>> {
    if spec.weights.iter().all(Vec::is_empty) {
        let bvals = spec.bound_tape.eval(src, None)?;
        let lo = bvals[spec.lo_root as usize];
        let hi = bvals[spec.hi_root as usize];
        if !(hi > lo) {
            return Err(IrError::InvalidGraph(
                "ordered prefix bounds not increasing".into(),
            ));
        }
        let mut out = vec![0.0; spec.m];
        let mut upper = hi;
        for j in (0..spec.m).rev() {
            #[allow(clippy::cast_precision_loss)]
            let exp = 1.0 / ((j + 1) as f64);
            let u = rng.uniform_f64();
            out[j] = lo + (upper - lo) * u.powf(exp);
            upper = out[j];
        }
        return Ok(out);
    }
    let rule = ChebRule::cached(spec.degree);
    let pre = forward(spec, src, &rule, true)?;
    let mut out = vec![0.0; spec.m];
    let mut upper = pre.hi;
    for j in (0..spec.m).rev() {
        let total = eval_level(&pre, &rule, j, upper);
        let target = rng.uniform_f64() * total;
        let (mut a, mut b) = (pre.lo, upper);
        for _ in 0..200 {
            let mid = f64::midpoint(a, b);
            if eval_level(&pre, &rule, j, mid) < target {
                a = mid;
            } else {
                b = mid;
            }
            if b - a <= 1e-15 * (1.0 + mid.abs()) {
                break;
            }
        }
        out[j] = f64::midpoint(a, b);
        upper = out[j];
    }
    Ok(out)
}

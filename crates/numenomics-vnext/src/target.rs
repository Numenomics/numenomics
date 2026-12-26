//! The single target contract of the vNext engines.
//!
//! A [`Target`] is a log-density on unconstrained `R^d` (Lebesgue reference measure) with an
//! exact gradient, evaluable concurrently through `&self`. `-inf` means *outside the
//! support* (a valid zero-density rejection); evaluation faults (`NaN`, IR domain errors)
//! are also reported as `-inf` and counted, so no transition ever accepts a faulty state.
//!
//! Adapters connect every input kind of the dispatcher:
//! * [`GraphTarget`] — a `numenomics-ir` [`FactorGraph`] (the reduced marginal of a
//!   `CompiledModelPlan`), including mixed continuous/discrete graphs via [`MixedTarget`].
//! * [`FnTarget`] — closures (opaque user models, tests).
//! * [`SyncOracleTarget`] — any `numenomics-core` [`SyncOracle`] (e.g. `BridgeStan`).
//! * [`TargetEvaluator`] — the reverse direction, exposing a [`Target`] as a
//!   `numenomics-core` [`GradEvaluator`] so `numenomics-algo` kernels (pooled `BdLr`-NUTS,
//!   MAMS) run unchanged on vNext targets.

use std::any::Any;
use std::cell::RefCell;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use numenomics_algo::transform::{FrozenTransform, TransformWorkspace};
use numenomics_core::oracle::{
    DensityEvaluator, EvalOutcome, GradEvaluator, HvpEvaluator, NormalizationProvenance,
    OracleError, SyncOracle,
};
use numenomics_ir::graph::FactorGraph;
use numenomics_ir::schema::VarType;
use numenomics_ir::{CompiledDensity, DensityScratch};

/// Log-density target on unconstrained coordinates.
pub trait Target: Send + Sync {
    /// Dimension `d`.
    fn dim(&self) -> usize;
    /// `ln p(x)` (`-inf` outside the support or on a fault).
    fn log_density(&self, x: &[f64]) -> f64;
    /// `ln p(x)` and its gradient written to `grad` (`-inf` outside the support).
    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64;
    /// Optional Hessian-vector product `H(x) v` written into `hvp_out`, returning `Some(ln p(x))`
    /// when supported (`None` by default for first-order-only targets).
    fn log_density_hvp(&self, _x: &[f64], _v: &[f64], _hvp_out: &mut [f64]) -> Option<f64> {
        None
    }
    /// Normalization provenance of `ln p` (gates evidence claims).
    fn normalization(&self) -> NormalizationProvenance {
        NormalizationProvenance::Unknown
    }
    /// Coordinate names.
    fn param_names(&self) -> Vec<String> {
        (0..self.dim()).map(|i| format!("x[{}]", i + 1)).collect()
    }
}

impl<T: Target + ?Sized> Target for &T {
    fn dim(&self) -> usize {
        (**self).dim()
    }
    fn log_density(&self, x: &[f64]) -> f64 {
        (**self).log_density(x)
    }
    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        (**self).log_density_grad(x, grad)
    }
    fn log_density_hvp(&self, x: &[f64], v: &[f64], hvp_out: &mut [f64]) -> Option<f64> {
        (**self).log_density_hvp(x, v, hvp_out)
    }
    fn normalization(&self) -> NormalizationProvenance {
        (**self).normalization()
    }
    fn param_names(&self) -> Vec<String> {
        (**self).param_names()
    }
}

impl<T: Target + ?Sized> Target for Arc<T> {
    fn dim(&self) -> usize {
        (**self).dim()
    }
    fn log_density(&self, x: &[f64]) -> f64 {
        (**self).log_density(x)
    }
    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        (**self).log_density_grad(x, grad)
    }
    fn log_density_hvp(&self, x: &[f64], v: &[f64], hvp_out: &mut [f64]) -> Option<f64> {
        (**self).log_density_hvp(x, v, hvp_out)
    }
    fn normalization(&self) -> NormalizationProvenance {
        (**self).normalization()
    }
    fn param_names(&self) -> Vec<String> {
        (**self).param_names()
    }
}

/// Kind of a discrete coordinate of a [`MixedTarget`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiscreteKind {
    /// Ordered integer in `[lo, hi]` (lattice moves with persistent momentum).
    Ordinal {
        /// Smallest value.
        lo: i64,
        /// Largest value.
        hi: i64,
    },
    /// Unordered category in `0..k`.
    Categorical {
        /// Number of categories.
        k: usize,
    },
}

impl DiscreteKind {
    /// Support values.
    pub fn values(&self) -> Vec<i64> {
        match *self {
            Self::Ordinal { lo, hi } => (lo..=hi).collect(),
            Self::Categorical { k } => (0..k as i64).collect(),
        }
    }
}

/// Mixed continuous / discrete target with reference measure Lebesgue x counting.
pub trait MixedTarget: Send + Sync {
    /// Continuous dimension.
    fn n_continuous(&self) -> usize;
    /// Discrete coordinates.
    fn discrete(&self) -> Vec<DiscreteKind>;
    /// `ln p(x, k)`.
    fn log_density_mixed(&self, x: &[f64], k: &[i64]) -> f64;
    /// `ln p(x, k)` with gradient in `x`.
    fn log_density_grad_mixed(&self, x: &[f64], k: &[i64], grad: &mut [f64]) -> f64;
}

/// Thread-safe evaluation counters (gradient and value calls).
#[derive(Debug, Default)]
pub struct EvalCounter {
    values: AtomicU64,
    grads: AtomicU64,
    faults: AtomicU64,
}

impl EvalCounter {
    /// New zeroed counter.
    pub fn new() -> Self {
        Self::default()
    }
    /// Record one value evaluation.
    pub fn value(&self) {
        self.values.fetch_add(1, Ordering::Relaxed);
    }
    /// Record one gradient evaluation.
    pub fn grad(&self) {
        self.grads.fetch_add(1, Ordering::Relaxed);
    }
    /// Charge `n` gradient evaluations performed outside a counted target (e.g. by an
    /// injected device backend) to the budget.
    pub fn add_grads(&self, n: u64) {
        self.grads.fetch_add(n, Ordering::Relaxed);
    }
    /// Record one evaluation fault (NaN / domain error mapped to `-inf`).
    pub fn fault(&self) {
        self.faults.fetch_add(1, Ordering::Relaxed);
    }
    /// Value evaluations so far.
    pub fn n_values(&self) -> u64 {
        self.values.load(Ordering::Relaxed)
    }
    /// Gradient evaluations so far.
    pub fn n_grads(&self) -> u64 {
        self.grads.load(Ordering::Relaxed)
    }
    /// Faults so far.
    pub fn n_faults(&self) -> u64 {
        self.faults.load(Ordering::Relaxed)
    }
    /// Total evaluations (values + gradients) — the unit of `UserContract::budget_evals`.
    pub fn total(&self) -> u64 {
        self.n_values() + self.n_grads()
    }
}

/// A [`Target`] wrapper that counts evaluations against a shared [`EvalCounter`].
pub struct Counted<'a, T: ?Sized> {
    inner: &'a T,
    counter: &'a EvalCounter,
}

impl<T: ?Sized> core::fmt::Debug for Counted<'_, T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Counted")
            .field("counter", &self.counter)
            .finish_non_exhaustive()
    }
}

impl<'a, T: ?Sized> Counted<'a, T> {
    /// Wrap `inner`.
    pub const fn new(inner: &'a T, counter: &'a EvalCounter) -> Self {
        Self { inner, counter }
    }
}

impl<T: MixedTarget + ?Sized> MixedTarget for Counted<'_, T> {
    fn n_continuous(&self) -> usize {
        self.inner.n_continuous()
    }
    fn discrete(&self) -> Vec<DiscreteKind> {
        self.inner.discrete()
    }
    fn log_density_mixed(&self, x: &[f64], k: &[i64]) -> f64 {
        self.counter.value();
        let v = self.inner.log_density_mixed(x, k);
        if v.is_nan() {
            self.counter.fault();
            return f64::NEG_INFINITY;
        }
        v
    }
    fn log_density_grad_mixed(&self, x: &[f64], k: &[i64], grad: &mut [f64]) -> f64 {
        self.counter.grad();
        let v = self.inner.log_density_grad_mixed(x, k, grad);
        if v.is_nan() || (v.is_finite() && grad.iter().any(|g| !g.is_finite())) {
            self.counter.fault();
            return f64::NEG_INFINITY;
        }
        v
    }
}

impl<T: Target + ?Sized> Target for Counted<'_, T> {
    fn dim(&self) -> usize {
        self.inner.dim()
    }
    fn log_density(&self, x: &[f64]) -> f64 {
        self.counter.value();
        let v = self.inner.log_density(x);
        if v.is_nan() {
            self.counter.fault();
            return f64::NEG_INFINITY;
        }
        v
    }
    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        self.counter.grad();
        let v = self.inner.log_density_grad(x, grad);
        if v.is_nan() || (v.is_finite() && grad.iter().any(|g| !g.is_finite())) {
            self.counter.fault();
            return f64::NEG_INFINITY;
        }
        v
    }
    fn log_density_hvp(&self, x: &[f64], v: &[f64], hvp_out: &mut [f64]) -> Option<f64> {
        let lp = self.inner.log_density_hvp(x, v, hvp_out)?;
        // `apin#79` metering rule: 1 HVP = 2 gradient-equivalents.
        self.counter.add_grads(2);
        if lp.is_nan() || (lp.is_finite() && hvp_out.iter().any(|h| !h.is_finite())) {
            self.counter.fault();
            return Some(f64::NEG_INFINITY);
        }
        Some(lp)
    }
    fn normalization(&self) -> NormalizationProvenance {
        self.inner.normalization()
    }
    fn param_names(&self) -> Vec<String> {
        self.inner.param_names()
    }
}

/// Closure-backed target (opaque models and tests).
pub struct FnTarget<F, G> {
    dim: usize,
    f: F,
    g: G,
    normalization: NormalizationProvenance,
}

impl<F, G> core::fmt::Debug for FnTarget<F, G> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("FnTarget")
            .field("dim", &self.dim)
            .finish_non_exhaustive()
    }
}

impl<F, G> FnTarget<F, G>
where
    F: Fn(&[f64]) -> f64 + Send + Sync,
    G: Fn(&[f64], &mut [f64]) -> f64 + Send + Sync,
{
    /// `f(x) = ln p(x)`, `g(x, grad) = ln p(x)` filling `grad`.
    pub const fn new(dim: usize, f: F, g: G) -> Self {
        Self {
            dim,
            f,
            g,
            normalization: NormalizationProvenance::Unknown,
        }
    }

    /// Declare the normalization provenance (e.g. `Exact` for normalized test targets).
    #[must_use]
    pub fn with_normalization(mut self, n: NormalizationProvenance) -> Self {
        self.normalization = n;
        self
    }
}

impl<F, G> Target for FnTarget<F, G>
where
    F: Fn(&[f64]) -> f64 + Send + Sync,
    G: Fn(&[f64], &mut [f64]) -> f64 + Send + Sync,
{
    fn dim(&self) -> usize {
        self.dim
    }
    fn log_density(&self, x: &[f64]) -> f64 {
        let v = (self.f)(x);
        if v.is_nan() { f64::NEG_INFINITY } else { v }
    }
    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let v = (self.g)(x, grad);
        if v.is_nan() { f64::NEG_INFINITY } else { v }
    }
    fn normalization(&self) -> NormalizationProvenance {
        self.normalization.clone()
    }
}

thread_local! {
    static GRAPH_TARGET_SCRATCH: RefCell<DensityScratch> = RefCell::default();
}

#[inline]
fn with_graph_scratch<R>(f: impl FnOnce(&mut DensityScratch) -> R) -> R {
    let mut f = Some(f);
    if let Ok(r) = GRAPH_TARGET_SCRATCH.try_with(|cell| {
        let f = f.take().expect("closure invoked once");
        if let Ok(mut guard) = cell.try_borrow_mut() {
            f(&mut guard)
        } else {
            let mut local = DensityScratch::default();
            f(&mut local)
        }
    }) {
        return r;
    }
    let mut local = DensityScratch::default();
    (f.expect("closure not invoked"))(&mut local)
}

fn compile_continuous(graph: &FactorGraph) -> Option<Arc<CompiledDensity>> {
    if graph.n_discrete() > 0 {
        return None;
    }
    CompiledDensity::compile(graph).ok().map(Arc::new)
}

/// [`FactorGraph`]-backed target.
///
/// Purely continuous graphs supported by [`CompiledDensity`] are compiled once on construction
/// so concurrent [`Target::log_density`] and [`Target::log_density_grad`] calls run batched
/// SIMD reverse-mode / QR-reduced evaluations using per-thread [`DensityScratch`] buffers
/// (with re-entrant local fallback). Discrete graphs, uncovered factor kinds, and non-finite /
/// out-of-support cold-path evaluations fall back identically to [`FactorGraph`].
#[derive(Clone, Debug)]
pub struct GraphTarget {
    graph: Arc<FactorGraph>,
    compiled: Option<Arc<CompiledDensity>>,
    disc: Vec<i64>,
}

impl GraphTarget {
    /// Wrap a graph; remaining discrete variables (if any) are held at the lower end of
    /// their support for the [`Target`] view (use [`MixedTarget`] to sample them).
    pub fn new(graph: Arc<FactorGraph>) -> Self {
        let disc = default_discrete(&graph);
        let compiled = compile_continuous(&graph);
        Self {
            graph,
            compiled,
            disc,
        }
    }

    /// Hold the discrete variables at `disc`.
    #[must_use]
    pub fn with_discrete(mut self, disc: Vec<i64>) -> Self {
        if !disc.is_empty() || self.graph.n_discrete() > 0 {
            self.compiled = None;
        }
        self.disc = disc;
        self
    }

    /// Underlying graph.
    pub fn graph(&self) -> &FactorGraph {
        &self.graph
    }

    /// Shared graph handle.
    pub fn graph_arc(&self) -> Arc<FactorGraph> {
        Arc::clone(&self.graph)
    }

    /// Whether continuous evaluations use the compiled [`CompiledDensity`] fast path.
    #[must_use]
    pub fn is_compiled(&self) -> bool {
        self.compiled.is_some()
    }
}

fn default_discrete(g: &FactorGraph) -> Vec<i64> {
    let mut disc = vec![0; g.n_discrete()];
    for b in g.blocks() {
        if let (Some(o), VarType::Ordinal { lo, .. }) = (b.disc_offset, &b.ty) {
            for d in &mut disc[o..o + b.con_dim] {
                *d = *lo;
            }
        }
    }
    disc
}

fn sanitize(v: &Result<f64, numenomics_ir::IrError>) -> f64 {
    match *v {
        Ok(x) if x.is_nan() || x == f64::INFINITY => f64::NEG_INFINITY,
        Ok(x) => x,
        Err(_) => f64::NEG_INFINITY,
    }
}

impl Target for GraphTarget {
    fn dim(&self) -> usize {
        self.graph.dim()
    }
    fn log_density(&self, x: &[f64]) -> f64 {
        if let Some(compiled) = &self.compiled
            && x.len() == compiled.dim()
        {
            let lp = with_graph_scratch(|scratch| compiled.log_density(x, scratch));
            if lp.is_finite() {
                return lp;
            }
        }
        sanitize(&self.graph.eval_log_density_mixed(x, &self.disc))
    }
    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        if let Some(compiled) = &self.compiled
            && x.len() == compiled.dim()
            && grad.len() == compiled.dim()
        {
            let lp = with_graph_scratch(|scratch| compiled.log_density_grad(x, grad, scratch));
            if lp.is_finite() {
                return lp;
            }
        }
        let v = sanitize(&self.graph.eval_log_density_grad_mixed(x, &self.disc, grad));
        if v.is_finite() && grad.iter().any(|g| !g.is_finite()) {
            return f64::NEG_INFINITY;
        }
        v
    }
    fn normalization(&self) -> NormalizationProvenance {
        if self.graph.has_opaque() {
            NormalizationProvenance::Unknown
        } else {
            NormalizationProvenance::Exact
        }
    }
    fn param_names(&self) -> Vec<String> {
        self.graph.coord_names()
    }
}

impl MixedTarget for GraphTarget {
    fn n_continuous(&self) -> usize {
        self.graph.dim()
    }
    fn discrete(&self) -> Vec<DiscreteKind> {
        let mut out = vec![DiscreteKind::Categorical { k: 1 }; self.graph.n_discrete()];
        for b in self.graph.blocks() {
            if let Some(o) = b.disc_offset {
                let kind = match b.ty {
                    VarType::Ordinal { lo, hi } => DiscreteKind::Ordinal { lo, hi },
                    VarType::Categorical { k } => DiscreteKind::Categorical { k },
                    _ => continue,
                };
                for slot in &mut out[o..o + b.con_dim] {
                    *slot = kind;
                }
            }
        }
        out
    }
    fn log_density_mixed(&self, x: &[f64], k: &[i64]) -> f64 {
        sanitize(&self.graph.eval_log_density_mixed(x, k))
    }
    fn log_density_grad_mixed(&self, x: &[f64], k: &[i64], grad: &mut [f64]) -> f64 {
        if x.is_empty() {
            return self.log_density_mixed(x, k);
        }
        let v = sanitize(&self.graph.eval_log_density_grad_mixed(x, k, grad));
        if v.is_finite() && grad.iter().any(|g| !g.is_finite()) {
            return f64::NEG_INFINITY;
        }
        v
    }
}

/// Exposes a [`Target`] as a `numenomics-core` [`GradEvaluator`] (for `numenomics-algo`).
pub struct TargetEvaluator<'a> {
    target: &'a dyn Target,
}

impl core::fmt::Debug for TargetEvaluator<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("TargetEvaluator")
            .field("dim", &self.target.dim())
            .finish()
    }
}

impl<'a> TargetEvaluator<'a> {
    /// Wrap a target.
    pub const fn new(target: &'a dyn Target) -> Self {
        Self { target }
    }
}

fn outcome(v: f64) -> EvalOutcome<f64> {
    if v.is_finite() {
        EvalOutcome::Finite(v)
    } else {
        EvalOutcome::OutsideSupport
    }
}

impl DensityEvaluator for TargetEvaluator<'_> {
    fn dim(&self) -> usize {
        self.target.dim()
    }
    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        if theta.len() != self.target.dim() {
            return Err(OracleError::DimensionMismatch {
                expected: self.target.dim(),
                actual: theta.len(),
            });
        }
        Ok(outcome(self.target.log_density(theta)))
    }
}

impl GradEvaluator for TargetEvaluator<'_> {
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        if theta.len() != self.target.dim() || grad_out.len() != theta.len() {
            return Err(OracleError::DimensionMismatch {
                expected: self.target.dim(),
                actual: theta.len(),
            });
        }
        Ok(outcome(self.target.log_density_grad(theta, grad_out)))
    }
}

static NEXT_ORACLE_ID: AtomicU64 = AtomicU64::new(1);

const MAX_TLS_ORACLE_CACHE: usize = 16;

thread_local! {
    static TLS_ORACLE_EVALUATORS: RefCell<Vec<(u64, Box<dyn Any>)>> = const { RefCell::new(Vec::new()) };
}

/// Adapter from any `numenomics-core` [`SyncOracle`] to a [`Target`]: worker evaluators are
/// cached in a bounded thread-local LRU slot keyed by a monotonic `oracle_id`, eliminating
/// mutex lock acquisitions on every gradient evaluation (independent parallel dispatch
/// requires `ConcurrentWorkers` affinity, which `SyncOracle` certifies).
pub struct SyncOracleTarget<O: SyncOracle> {
    oracle: O,
    oracle_id: u64,
    dim: usize,
    normalization: NormalizationProvenance,
}

impl<O: SyncOracle> core::fmt::Debug for SyncOracleTarget<O> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SyncOracleTarget")
            .field("oracle_id", &self.oracle_id)
            .field("dim", &self.dim)
            .finish_non_exhaustive()
    }
}

impl<O: SyncOracle> SyncOracleTarget<O> {
    /// Borrow the underlying [`SyncOracle`].
    #[must_use]
    pub const fn oracle(&self) -> &O {
        &self.oracle
    }
}

impl<O> SyncOracleTarget<O>
where
    O: SyncOracle,
    O::WorkerEvaluator: GradEvaluator + Send,
{
    /// Wrap a thread-safe oracle.
    pub fn new(oracle: O) -> Self {
        let d = oracle.descriptor();
        let normalization = d
            .kind
            .density_semantics()
            .map_or(NormalizationProvenance::Unknown, |s| {
                s.normalization.clone()
            });
        Self {
            dim: d.dim,
            oracle_id: NEXT_ORACLE_ID.fetch_add(1, Ordering::Relaxed),
            oracle,
            normalization,
        }
    }

    fn with_eval<R>(&self, f: impl FnOnce(&mut O::WorkerEvaluator) -> R) -> Option<R> {
        let oracle_id = self.oracle_id;
        // Take any cached evaluator out of TLS so the RefCell is never held across user/oracle code.
        let cached = TLS_ORACLE_EVALUATORS.with(|cell| {
            let Ok(mut cache) = cell.try_borrow_mut() else {
                return None;
            };
            let pos = cache.iter().position(|(id, _)| *id == oracle_id)?;
            Some(cache.swap_remove(pos).1)
        });
        let mut boxed: Box<dyn Any> = match cached {
            Some(b) if b.is::<O::WorkerEvaluator>() => b,
            _ => Box::new(self.oracle.spawn_worker_evaluator().ok()?),
        };
        let ev = boxed.downcast_mut::<O::WorkerEvaluator>()?;
        let r = f(ev);
        let _ = TLS_ORACLE_EVALUATORS.try_with(|cell| {
            if let Ok(mut cache) = cell.try_borrow_mut() {
                if let Some(pos) = cache.iter().position(|(id, _)| *id == oracle_id) {
                    cache[pos].1 = boxed;
                } else {
                    if cache.len() >= MAX_TLS_ORACLE_CACHE {
                        cache.remove(0);
                    }
                    cache.push((oracle_id, boxed));
                }
            }
        });
        Some(r)
    }
}

impl<O> Target for SyncOracleTarget<O>
where
    O: SyncOracle,
    O::WorkerEvaluator: GradEvaluator + Send,
{
    fn dim(&self) -> usize {
        self.dim
    }
    fn log_density(&self, x: &[f64]) -> f64 {
        match self.with_eval(|e| e.log_density(x)) {
            Some(Ok(EvalOutcome::Finite(v))) if v.is_finite() => v,
            _ => f64::NEG_INFINITY,
        }
    }
    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        match self.with_eval(|e| e.log_density_grad(x, grad)) {
            Some(Ok(EvalOutcome::Finite(v))) if v.is_finite() => v,
            _ => f64::NEG_INFINITY,
        }
    }
    fn normalization(&self) -> NormalizationProvenance {
        self.normalization.clone()
    }
}

/// Adapter from a `numenomics-core` [`SyncOracle`] whose worker evaluator implements
/// [`GradEvaluator`] + [`HvpEvaluator`] to a [`Target`] with metered Hessian-vector products.
pub struct SyncHvpOracleTarget<O: SyncOracle> {
    inner: SyncOracleTarget<O>,
}

impl<O: SyncOracle> core::fmt::Debug for SyncHvpOracleTarget<O> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SyncHvpOracleTarget")
            .field("dim", &self.inner.dim)
            .finish_non_exhaustive()
    }
}

impl<O> SyncHvpOracleTarget<O>
where
    O: SyncOracle,
    O::WorkerEvaluator: GradEvaluator + HvpEvaluator + Send,
{
    /// Wrap a thread-safe HVP-capable oracle.
    pub fn new(oracle: O) -> Self {
        Self {
            inner: SyncOracleTarget::new(oracle),
        }
    }

    /// Borrow the underlying [`SyncOracle`].
    #[must_use]
    pub const fn oracle(&self) -> &O {
        self.inner.oracle()
    }
}

impl<O> Target for SyncHvpOracleTarget<O>
where
    O: SyncOracle,
    O::WorkerEvaluator: GradEvaluator + HvpEvaluator + Send,
{
    fn dim(&self) -> usize {
        self.inner.dim()
    }
    fn log_density(&self, x: &[f64]) -> f64 {
        self.inner.log_density(x)
    }
    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        self.inner.log_density_grad(x, grad)
    }
    fn log_density_hvp(&self, x: &[f64], v: &[f64], hvp_out: &mut [f64]) -> Option<f64> {
        match self.inner.with_eval(|e| e.log_density_hvp(x, v, hvp_out)) {
            Some(Ok(EvalOutcome::Finite(val)))
                if val.is_finite() && hvp_out.iter().all(|h| h.is_finite()) =>
            {
                Some(val)
            }
            _ => {
                hvp_out.fill(0.0);
                Some(f64::NEG_INFINITY)
            }
        }
    }
    fn normalization(&self) -> NormalizationProvenance {
        self.inner.normalization()
    }
}

/// Fixed-discrete view of a [`MixedTarget`] as a continuous [`Target`].
pub struct Conditioned<'a> {
    inner: &'a dyn MixedTarget,
    disc: Vec<i64>,
}

impl core::fmt::Debug for Conditioned<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Conditioned")
            .field("disc", &self.disc)
            .finish_non_exhaustive()
    }
}

impl<'a> Conditioned<'a> {
    /// Condition on `disc`.
    pub fn new(inner: &'a dyn MixedTarget, disc: Vec<i64>) -> Self {
        Self { inner, disc }
    }
}

impl Target for Conditioned<'_> {
    fn dim(&self) -> usize {
        self.inner.n_continuous()
    }
    fn log_density(&self, x: &[f64]) -> f64 {
        self.inner.log_density_mixed(x, &self.disc)
    }
    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        self.inner.log_density_grad_mixed(x, &self.disc, grad)
    }
}

struct TransformScratch {
    ws: TransformWorkspace,
    g_theta: Vec<f64>,
    x_buf: Vec<f64>,
    g_x: Vec<f64>,
}

/// Pulled-back [`Target`] under a frozen diffeomorphism `theta = T(z)` (optionally
/// composed with an outer [`crate::tce::hier::FunnelTransform`] `F`: `theta = F(T(z))`):
/// `l_tilde(z) = l(F(T(z))) + log|det DF(T(z))| + log|det DT(z)|`.
///
/// Evidence `Z` is invariant under `F o T` by change of variables; output draws in `z`-space
/// are pushed forward to `theta`-space via [`Self::push_forward`].
pub struct TransformedTarget<'a> {
    inner: &'a dyn Target,
    transform: FrozenTransform,
    funnel: Option<crate::tce::hier::FunnelTransform>,
    pool: Mutex<Vec<TransformScratch>>,
}

impl core::fmt::Debug for TransformedTarget<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("TransformedTarget")
            .field("dim", &self.transform.dim)
            .field(
                "funnel_edges",
                &self
                    .funnel
                    .as_ref()
                    .map_or(0, crate::tce::hier::FunnelTransform::n_edges),
            )
            .finish_non_exhaustive()
    }
}

impl<'a> TransformedTarget<'a> {
    /// Wrap `inner` with a frozen `FrozenTransform`.
    pub fn new(inner: &'a dyn Target, transform: FrozenTransform) -> Self {
        Self {
            inner,
            transform,
            funnel: None,
            pool: Mutex::new(Vec::new()),
        }
    }

    /// Wrap `inner` with an outer [`crate::tce::hier::FunnelTransform`] `F` composed with
    /// an inner `FrozenTransform` `T`: `theta = F(T(z))`.
    pub fn with_funnel(
        inner: &'a dyn Target,
        funnel: crate::tce::hier::FunnelTransform,
        transform: FrozenTransform,
    ) -> Self {
        Self {
            inner,
            transform,
            funnel: (funnel.n_edges() > 0).then_some(funnel),
            pool: Mutex::new(Vec::new()),
        }
    }

    /// The frozen transform `T`.
    pub const fn transform(&self) -> &FrozenTransform {
        &self.transform
    }

    /// Optional outer [`crate::tce::hier::FunnelTransform`] `F`.
    pub const fn funnel(&self) -> Option<&crate::tce::hier::FunnelTransform> {
        self.funnel.as_ref()
    }

    /// Push a single `z`-space draw forward to `theta = F(T(z))`.
    pub fn push_forward(&self, z: &[f64]) -> Vec<f64> {
        let u = self.transform.forward(z).0;
        if let Some(ft) = &self.funnel {
            let mut x = vec![0.0_f64; u.len()];
            let _ = ft.forward(&u, &mut x);
            x
        } else {
            u
        }
    }

    /// Push a batch of `z`-space draws forward to `theta = F(T(z))`.
    pub fn push_forward_batch(&self, zs: &[Vec<f64>]) -> Vec<Vec<f64>> {
        self.with_scratch(|sc| {
            zs.iter()
                .map(|z| {
                    let _ = self.transform.forward_into(z, &mut sc.ws);
                    if let Some(ft) = &self.funnel {
                        let _ = ft.forward(sc.ws.theta(), &mut sc.x_buf);
                        sc.x_buf.clone()
                    } else {
                        sc.ws.theta().to_vec()
                    }
                })
                .collect()
        })
    }

    /// Evaluate the pulled-back log-density `l_tilde(z) = l(theta) + log|det DPhi(z)|`
    /// while simultaneously populating the pushed-forward target coordinate
    /// `theta_out = Phi(z)` and the target-space score `grad_theta_out = grad_theta l(theta)`
    /// in a single inner oracle evaluation.
    pub fn eval_pushforward_and_target_grad(
        &self,
        z: &[f64],
        theta_out: &mut Vec<f64>,
        grad_theta_out: &mut Vec<f64>,
    ) -> f64 {
        let d = self.transform.dim;
        theta_out.resize(d, 0.0);
        grad_theta_out.resize(d, 0.0);
        if z.len() != d || !z.iter().all(|v| v.is_finite()) {
            theta_out.fill(0.0);
            grad_theta_out.fill(0.0);
            return f64::NEG_INFINITY;
        }
        self.with_scratch(|sc| {
            let log_det_t = self.transform.forward_into(z, &mut sc.ws);
            if !log_det_t.is_finite() || !sc.ws.theta().iter().all(|v| v.is_finite()) {
                theta_out.fill(0.0);
                grad_theta_out.fill(0.0);
                return f64::NEG_INFINITY;
            }
            let (lp, log_det_f) = if let Some(ft) = &self.funnel {
                let ld_f = ft.forward(sc.ws.theta(), &mut sc.x_buf);
                if !ld_f.is_finite() || !sc.x_buf.iter().all(|v| v.is_finite()) {
                    theta_out.fill(0.0);
                    grad_theta_out.fill(0.0);
                    return f64::NEG_INFINITY;
                }
                theta_out.copy_from_slice(&sc.x_buf);
                let lp = self.inner.log_density_grad(theta_out, grad_theta_out);
                (lp, ld_f)
            } else {
                theta_out.copy_from_slice(sc.ws.theta());
                let lp = self.inner.log_density_grad(theta_out, grad_theta_out);
                (lp, 0.0)
            };
            let total = lp + log_det_t + log_det_f;
            if lp.is_finite() && total.is_finite() && grad_theta_out.iter().all(|g| g.is_finite()) {
                total
            } else {
                grad_theta_out.fill(0.0);
                f64::NEG_INFINITY
            }
        })
    }

    fn with_scratch<R>(&self, f: impl FnOnce(&mut TransformScratch) -> R) -> R {
        let mut sc = self
            .pool
            .lock()
            .ok()
            .and_then(|mut p| p.pop())
            .unwrap_or_else(|| TransformScratch {
                ws: TransformWorkspace::new(&self.transform),
                g_theta: vec![0.0; self.transform.dim],
                x_buf: vec![0.0; self.transform.dim],
                g_x: vec![0.0; self.transform.dim],
            });
        let r = f(&mut sc);
        if let Ok(mut p) = self.pool.lock() {
            p.push(sc);
        }
        r
    }
}

impl Target for TransformedTarget<'_> {
    fn dim(&self) -> usize {
        self.transform.dim
    }

    fn log_density(&self, z: &[f64]) -> f64 {
        let d = self.transform.dim;
        if z.len() != d || !z.iter().all(|v| v.is_finite()) {
            return f64::NEG_INFINITY;
        }
        self.with_scratch(|sc| {
            let log_det_t = self.transform.forward_into(z, &mut sc.ws);
            if !log_det_t.is_finite() || !sc.ws.theta().iter().all(|v| v.is_finite()) {
                return f64::NEG_INFINITY;
            }
            let (lp, log_det_f) = if let Some(ft) = &self.funnel {
                let ld_f = ft.forward(sc.ws.theta(), &mut sc.x_buf);
                if !ld_f.is_finite() || !sc.x_buf.iter().all(|v| v.is_finite()) {
                    return f64::NEG_INFINITY;
                }
                (self.inner.log_density(&sc.x_buf), ld_f)
            } else {
                (self.inner.log_density(sc.ws.theta()), 0.0)
            };
            let total = lp + log_det_t + log_det_f;
            if lp.is_finite() && total.is_finite() {
                total
            } else {
                f64::NEG_INFINITY
            }
        })
    }

    fn log_density_grad(&self, z: &[f64], grad: &mut [f64]) -> f64 {
        let d = self.transform.dim;
        if z.len() != d || grad.len() != d || !z.iter().all(|v| v.is_finite()) {
            grad.fill(0.0);
            return f64::NEG_INFINITY;
        }
        self.with_scratch(|sc| {
            let log_det_t = self.transform.forward_into(z, &mut sc.ws);
            if !log_det_t.is_finite() || !sc.ws.theta().iter().all(|v| v.is_finite()) {
                grad.fill(0.0);
                return f64::NEG_INFINITY;
            }
            let (lp, log_det_f) = if let Some(ft) = &self.funnel {
                let ld_f = ft.forward(sc.ws.theta(), &mut sc.x_buf);
                if !ld_f.is_finite() || !sc.x_buf.iter().all(|v| v.is_finite()) {
                    grad.fill(0.0);
                    return f64::NEG_INFINITY;
                }
                let lp = self.inner.log_density_grad(&sc.x_buf, &mut sc.g_x);
                if !lp.is_finite() || !sc.g_x.iter().all(|g| g.is_finite()) {
                    grad.fill(0.0);
                    return f64::NEG_INFINITY;
                }
                ft.pullback_grad(sc.ws.theta(), &sc.g_x, &mut sc.g_theta);
                (lp, ld_f)
            } else {
                let lp = self.inner.log_density_grad(sc.ws.theta(), &mut sc.g_theta);
                (lp, 0.0)
            };
            if !lp.is_finite() || !sc.g_theta.iter().all(|g| g.is_finite()) {
                grad.fill(0.0);
                return f64::NEG_INFINITY;
            }
            self.transform.vjp_into(z, &sc.g_theta, grad, &mut sc.ws);
            let total = lp + log_det_t + log_det_f;
            if total.is_finite() && grad.iter().all(|g| g.is_finite()) {
                total
            } else {
                grad.fill(0.0);
                f64::NEG_INFINITY
            }
        })
    }

    fn normalization(&self) -> NormalizationProvenance {
        self.inner.normalization()
    }

    fn param_names(&self) -> Vec<String> {
        self.inner.param_names()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use numenomics_ir::graph::{Expr, FactorKind};

    #[test]
    fn graph_target_reentrant_scratch_never_panics() {
        let mut g = FactorGraph::new();
        let x = g.add_block("x", VarType::Continuous, &[2], false).unwrap();
        let args = [g.var(x, 0), g.var(x, 1), Expr::c(1.5)];
        g.add_factor("n", FactorKind::Normal, &args).unwrap();
        let target = GraphTarget::new(Arc::new(g));
        assert!(target.is_compiled());

        let pt = [0.4, -0.7];
        let mut want_grad = [0.0; 2];
        let want_lp = target.log_density_grad(&pt, &mut want_grad);

        // Hold a mutable borrow of GRAPH_TARGET_SCRATCH and invoke GraphTarget re-entrantly.
        with_graph_scratch(|_held| {
            let re_lp = target.log_density(&pt);
            assert_eq!(re_lp.to_bits(), want_lp.to_bits());
            let mut re_grad = [0.0; 2];
            let re_lp_g = target.log_density_grad(&pt, &mut re_grad);
            assert_eq!(re_lp_g.to_bits(), want_lp.to_bits());
            assert_eq!(re_grad[0].to_bits(), want_grad[0].to_bits());
            assert_eq!(re_grad[1].to_bits(), want_grad[1].to_bits());
        });
    }
}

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
use std::sync::atomic::{AtomicU64, Ordering};

use numenomics_core::oracle::{
    DensityEvaluator, EvalOutcome, ExactNorm, ExactNormalized, GradEvaluator, HasNormalization,
    HvpEvaluator, NormGuard, NormTag, NormalizationError, NormalizationProvenance, OracleError,
    SyncOracle, UpToConstant,
};
use numenomics_ir::graph::FactorGraph;
use numenomics_ir::schema::VarType;
use numenomics_ir::{CompiledDensity, DensityScratch};

/// Single-threaded per-chain evaluator bypassing per-call TLS lookups, `RefCell` borrows,
/// and `Box<dyn Any>` downcasts inside tight sampler loops.
pub trait LocalTargetEval {
    /// Parameter dimension `d`.
    fn dim(&self) -> usize;
    /// Evaluate `ln p(x)` (`-inf` outside the support or on a fault).
    fn log_density(&mut self, x: &[f64]) -> f64;
    /// Evaluate `ln p(x)` and write its gradient into `grad`.
    fn log_density_grad(&mut self, x: &[f64], grad: &mut [f64]) -> f64;
}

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
    /// Spawn a dedicated per-chain [`LocalTargetEval`] handle so tight sampler loops bypass
    /// per-evaluation TLS/cache/downcast indirection. Returns `None` when `&self` is already
    /// direct and stateless.
    fn spawn_local_eval(&self) -> Option<Box<dyn LocalTargetEval + '_>> {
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
    /// Optional compiled density handle when the target is backed by a [`CompiledDensity`].
    fn compiled_density(&self) -> Option<&CompiledDensity> {
        None
    }
}

/// Blanket extension trait adding zero-cost normalization typestate boundary helpers to every
/// [`Target`] while keeping [`Target`] `dyn`-compatible.
pub trait TargetNormExt: Target {
    /// Validate once at the runtime boundary that `self.normalization_provenance()` is
    /// [`NormalizationProvenance::Exact`], returning a zero-cost compile-time
    /// [`NormGuard<'_, Self, ExactNorm>`] proof.
    ///
    /// Fails closed for `Unnormalized`, `KnownRelative`, and `Unknown`.
    ///
    /// # Errors
    /// Returns [`NormalizationError::NotExact`] if `self` does not report
    /// [`NormalizationProvenance::Exact`].
    #[inline]
    fn try_exact_norm(&self) -> Result<NormGuard<'_, Self, ExactNorm>, NormalizationError>
    where
        Self: HasNormalization,
    {
        NormGuard::<Self, ExactNorm>::try_exact(self)
    }

    /// Wrap `self` as an up-to-constant target (infallible, zero cost).
    #[inline]
    fn up_to_constant_norm(&self) -> NormGuard<'_, Self, UpToConstant> {
        NormGuard::<Self, UpToConstant>::up_to_constant(self)
    }
}

impl<T: Target + ?Sized> TargetNormExt for T {}

/// Zero-cost `#[repr(transparent)]` adapter exposing any [`Target`] as [`HasNormalization`]
/// for [`NormGuard::try_exact`] boundary validation without relaxing [`Target`]'s
/// `dyn`-compatibility or requiring external `HasNormalization` impls.
#[repr(transparent)]
pub struct TargetNormRef<'a, T: Target + ?Sized>(&'a T);

impl<T: Target + ?Sized> Clone for TargetNormRef<'_, T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: Target + ?Sized> Copy for TargetNormRef<'_, T> {}

impl<T: Target + ?Sized> core::fmt::Debug for TargetNormRef<'_, T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("TargetNormRef")
            .field("dim", &self.0.dim())
            .field("normalization", &self.0.normalization())
            .finish()
    }
}

impl<'a, T: Target + ?Sized> TargetNormRef<'a, T> {
    /// Wrap `&'a T` so its [`Target::normalization`] feeds [`NormGuard::try_exact`] directly.
    #[inline]
    #[must_use]
    pub const fn new(target: &'a T) -> Self {
        Self(target)
    }

    /// Borrow the underlying target reference.
    #[inline]
    #[must_use]
    pub const fn inner(&self) -> &'a T {
        self.0
    }
}

impl<T: Target + ?Sized> HasNormalization for TargetNormRef<'_, T> {
    #[inline]
    fn normalization_provenance(&self) -> NormalizationProvenance {
        self.0.normalization()
    }
}

impl<T: Target + ?Sized> Target for TargetNormRef<'_, T> {
    #[inline]
    fn dim(&self) -> usize {
        self.0.dim()
    }
    #[inline]
    fn log_density(&self, x: &[f64]) -> f64 {
        self.0.log_density(x)
    }
    #[inline]
    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        self.0.log_density_grad(x, grad)
    }
    #[inline]
    fn log_density_hvp(&self, x: &[f64], v: &[f64], hvp_out: &mut [f64]) -> Option<f64> {
        self.0.log_density_hvp(x, v, hvp_out)
    }
    #[inline]
    fn spawn_local_eval(&self) -> Option<Box<dyn LocalTargetEval + '_>> {
        self.0.spawn_local_eval()
    }
    #[inline]
    fn normalization(&self) -> NormalizationProvenance {
        self.0.normalization()
    }
    #[inline]
    fn param_names(&self) -> Vec<String> {
        self.0.param_names()
    }
}

const _: () = {
    assert!(
        core::mem::size_of::<TargetNormRef<'_, GraphTarget>>()
            == core::mem::size_of::<&GraphTarget>()
    );
    assert!(
        core::mem::size_of::<TargetNormRef<'_, dyn Target>>()
            == core::mem::size_of::<&dyn Target>()
    );
};

/// Compile-time marker trait for [`Target`]s whose log-density is structurally guaranteed
/// to include all normalizing constants (`NormalizationProvenance::Exact`).
///
/// Automatically implemented for every [`Target`] that implements the sealed
/// [`ExactNormalized`] trait (such as `NormGuard<'_, T, ExactNorm>`). External targets
/// enter exact paths by implementing [`HasNormalization`] and validating once at the boundary
/// via [`NormGuard::try_exact`].
pub trait ExactNormalizedTarget: Target + ExactNormalized {}

impl<T: Target + ExactNormalized + ?Sized> ExactNormalizedTarget for T {}

impl<T: Target + ?Sized, N: NormTag> Target for NormGuard<'_, T, N> {
    #[inline]
    fn dim(&self) -> usize {
        self.inner().dim()
    }
    #[inline]
    fn log_density(&self, x: &[f64]) -> f64 {
        self.inner().log_density(x)
    }
    #[inline]
    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        self.inner().log_density_grad(x, grad)
    }
    #[inline]
    fn log_density_hvp(&self, x: &[f64], v: &[f64], hvp_out: &mut [f64]) -> Option<f64> {
        self.inner().log_density_hvp(x, v, hvp_out)
    }
    #[inline]
    fn spawn_local_eval(&self) -> Option<Box<dyn LocalTargetEval + '_>> {
        self.inner().spawn_local_eval()
    }
    #[inline]
    fn normalization(&self) -> NormalizationProvenance {
        if N::IS_EXACT {
            NormalizationProvenance::Exact
        } else {
            self.inner().normalization()
        }
    }
    #[inline]
    fn param_names(&self) -> Vec<String> {
        self.inner().param_names()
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
    fn spawn_local_eval(&self) -> Option<Box<dyn LocalTargetEval + '_>> {
        (**self).spawn_local_eval()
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
    fn spawn_local_eval(&self) -> Option<Box<dyn LocalTargetEval + '_>> {
        (**self).spawn_local_eval()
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
        if v.is_nan() || (v.is_finite() && !numenomics_core::simd::all_finite(grad)) {
            self.counter.fault();
            return f64::NEG_INFINITY;
        }
        v
    }
    fn log_density_hvp(&self, x: &[f64], v: &[f64], hvp_out: &mut [f64]) -> Option<f64> {
        let lp = self.inner.log_density_hvp(x, v, hvp_out)?;
        // `apin#79` metering rule: 1 HVP = 2 gradient-equivalents.
        self.counter.add_grads(2);
        if lp.is_nan() || (lp.is_finite() && !numenomics_core::simd::all_finite(hvp_out)) {
            self.counter.fault();
            return Some(f64::NEG_INFINITY);
        }
        Some(lp)
    }
    fn spawn_local_eval(&self) -> Option<Box<dyn LocalTargetEval + '_>> {
        let inner = self.inner.spawn_local_eval()?;
        Some(Box::new(CountedLocalEval {
            inner,
            counter: self.counter,
        }))
    }
    fn normalization(&self) -> NormalizationProvenance {
        self.inner.normalization()
    }
    fn param_names(&self) -> Vec<String> {
        self.inner.param_names()
    }
}

impl<T: Target + ?Sized> HasNormalization for Counted<'_, T> {
    #[inline]
    fn normalization_provenance(&self) -> NormalizationProvenance {
        self.inner.normalization()
    }
}

struct CountedLocalEval<'a> {
    inner: Box<dyn LocalTargetEval + 'a>,
    counter: &'a EvalCounter,
}

impl LocalTargetEval for CountedLocalEval<'_> {
    #[inline]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    #[inline]
    fn log_density(&mut self, x: &[f64]) -> f64 {
        self.counter.value();
        let v = self.inner.log_density(x);
        if v.is_nan() {
            self.counter.fault();
            return f64::NEG_INFINITY;
        }
        v
    }

    #[inline]
    fn log_density_grad(&mut self, x: &[f64], grad: &mut [f64]) -> f64 {
        self.counter.grad();
        let v = self.inner.log_density_grad(x, grad);
        if v.is_nan() || (v.is_finite() && !numenomics_core::simd::all_finite(grad)) {
            self.counter.fault();
            return f64::NEG_INFINITY;
        }
        v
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

impl<F, G> HasNormalization for FnTarget<F, G>
where
    F: Fn(&[f64]) -> f64 + Send + Sync,
    G: Fn(&[f64], &mut [f64]) -> f64 + Send + Sync,
{
    #[inline]
    fn normalization_provenance(&self) -> NormalizationProvenance {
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
        if v.is_finite() && !numenomics_core::simd::all_finite(grad) {
            return f64::NEG_INFINITY;
        }
        v
    }
    fn spawn_local_eval(&self) -> Option<Box<dyn LocalTargetEval + '_>> {
        let compiled = self.compiled.as_deref()?;
        Some(Box::new(GraphLocalEval {
            target: self,
            compiled,
            scratch: DensityScratch::default(),
        }))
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
    fn compiled_density(&self) -> Option<&CompiledDensity> {
        self.compiled.as_deref()
    }
}

impl HasNormalization for GraphTarget {
    #[inline]
    fn normalization_provenance(&self) -> NormalizationProvenance {
        Target::normalization(self)
    }
}

struct GraphLocalEval<'a> {
    target: &'a GraphTarget,
    compiled: &'a CompiledDensity,
    scratch: DensityScratch,
}

impl LocalTargetEval for GraphLocalEval<'_> {
    #[inline]
    fn dim(&self) -> usize {
        self.compiled.dim()
    }

    #[inline]
    fn log_density(&mut self, x: &[f64]) -> f64 {
        if x.len() == self.compiled.dim() {
            let lp = self.compiled.log_density(x, &mut self.scratch);
            if lp.is_finite() {
                return lp;
            }
        }
        sanitize(
            &self
                .target
                .graph
                .eval_log_density_mixed(x, &self.target.disc),
        )
    }

    #[inline]
    fn log_density_grad(&mut self, x: &[f64], grad: &mut [f64]) -> f64 {
        if x.len() == self.compiled.dim() && grad.len() == self.compiled.dim() {
            let lp = self.compiled.log_density_grad(x, grad, &mut self.scratch);
            if lp.is_finite() {
                return lp;
            }
        }
        let v = sanitize(&self.target.graph.eval_log_density_grad_mixed(
            x,
            &self.target.disc,
            grad,
        ));
        if v.is_finite() && !numenomics_core::simd::all_finite(grad) {
            return f64::NEG_INFINITY;
        }
        v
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

#[inline]
fn take_tls_oracle_evaluator(oracle_id: u64) -> Option<Box<dyn Any>> {
    // Take any cached evaluator out of TLS so the RefCell is never held across user/oracle code.
    // Fast-path the LIFO top slot (`cache.last()`) for O(1) zero-scan reuse in the common
    // single-oracle case.
    TLS_ORACLE_EVALUATORS.with(|cell| {
        let Ok(mut cache) = cell.try_borrow_mut() else {
            return None;
        };
        if cache.last().is_some_and(|(id, _)| *id == oracle_id) {
            return cache.pop().map(|(_, ev)| ev);
        }
        let pos = cache.iter().position(|(id, _)| *id == oracle_id)?;
        Some(cache.swap_remove(pos).1)
    })
}

#[inline]
fn return_tls_oracle_evaluator(oracle_id: u64, boxed: Box<dyn Any>) {
    let _ = TLS_ORACLE_EVALUATORS.try_with(|cell| {
        if let Ok(mut cache) = cell.try_borrow_mut() {
            if cache.is_empty() || cache.last().is_none_or(|(id, _)| *id != oracle_id) {
                if let Some(pos) = cache.iter().position(|(id, _)| *id == oracle_id) {
                    cache[pos].1 = boxed;
                } else {
                    if cache.len() >= MAX_TLS_ORACLE_CACHE {
                        cache.remove(0);
                    }
                    cache.push((oracle_id, boxed));
                }
            } else if let Some(last) = cache.last_mut() {
                last.1 = boxed;
            }
        }
    });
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

    #[inline]
    fn with_eval<R>(&self, f: impl FnOnce(&mut O::WorkerEvaluator) -> R) -> Option<R> {
        let oracle_id = self.oracle_id;
        let cached = take_tls_oracle_evaluator(oracle_id);
        let mut boxed: Box<dyn Any> = match cached {
            Some(b) if b.is::<O::WorkerEvaluator>() => b,
            _ => Box::new(self.oracle.spawn_worker_evaluator().ok()?),
        };
        let ev = boxed.downcast_mut::<O::WorkerEvaluator>()?;
        let r = f(ev);
        return_tls_oracle_evaluator(oracle_id, boxed);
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
    fn spawn_local_eval(&self) -> Option<Box<dyn LocalTargetEval + '_>> {
        let ev = match take_tls_oracle_evaluator(self.oracle_id) {
            Some(b) => match b.downcast::<O::WorkerEvaluator>() {
                Ok(ev) => ev,
                Err(_) => Box::new(self.oracle.spawn_worker_evaluator().ok()?),
            },
            None => Box::new(self.oracle.spawn_worker_evaluator().ok()?),
        };
        Some(Box::new(SyncOracleLocalEval {
            ev: Some(ev),
            oracle_id: self.oracle_id,
            dim: self.dim,
            _not_send: core::marker::PhantomData,
        }))
    }
    fn normalization(&self) -> NormalizationProvenance {
        self.normalization.clone()
    }
}

struct SyncOracleLocalEval<E: 'static> {
    ev: Option<Box<E>>,
    oracle_id: u64,
    dim: usize,
    /// Structurally `!Send + !Sync` so `Drop` always returns the evaluator to the creating
    /// thread's [`TLS_ORACLE_EVALUATORS`] slot.
    _not_send: core::marker::PhantomData<*const ()>,
}

impl<E: 'static> Drop for SyncOracleLocalEval<E> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            return;
        }
        if let Some(ev) = self.ev.take() {
            return_tls_oracle_evaluator(self.oracle_id, ev);
        }
    }
}

impl<E: GradEvaluator + 'static> LocalTargetEval for SyncOracleLocalEval<E> {
    #[inline]
    fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    fn log_density(&mut self, x: &[f64]) -> f64 {
        let Some(ev) = self.ev.as_deref_mut() else {
            return f64::NEG_INFINITY;
        };
        match ev.log_density(x) {
            Ok(EvalOutcome::Finite(v)) if v.is_finite() => v,
            _ => f64::NEG_INFINITY,
        }
    }

    #[inline]
    fn log_density_grad(&mut self, x: &[f64], grad: &mut [f64]) -> f64 {
        let Some(ev) = self.ev.as_deref_mut() else {
            return f64::NEG_INFINITY;
        };
        match ev.log_density_grad(x, grad) {
            Ok(EvalOutcome::Finite(v)) if v.is_finite() => v,
            _ => f64::NEG_INFINITY,
        }
    }
}

impl<O: SyncOracle> HasNormalization for SyncOracleTarget<O> {
    #[inline]
    fn normalization_provenance(&self) -> NormalizationProvenance {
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
                if val.is_finite() && numenomics_core::simd::all_finite(hvp_out) =>
            {
                Some(val)
            }
            _ => {
                hvp_out.fill(0.0);
                Some(f64::NEG_INFINITY)
            }
        }
    }
    fn spawn_local_eval(&self) -> Option<Box<dyn LocalTargetEval + '_>> {
        self.inner.spawn_local_eval()
    }
    fn normalization(&self) -> NormalizationProvenance {
        self.inner.normalization()
    }
}

impl<O: SyncOracle> HasNormalization for SyncHvpOracleTarget<O> {
    #[inline]
    fn normalization_provenance(&self) -> NormalizationProvenance {
        self.inner.normalization.clone()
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

impl HasNormalization for Conditioned<'_> {
    #[inline]
    fn normalization_provenance(&self) -> NormalizationProvenance {
        NormalizationProvenance::Unknown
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

        // Dedicated `LocalTargetEval` matches `Target` bit-exactly without TLS contention.
        let mut local = target
            .spawn_local_eval()
            .expect("compiled GraphTarget should spawn local eval");
        assert_eq!(local.dim(), 2);
        assert_eq!(local.log_density(&pt).to_bits(), want_lp.to_bits());
        let mut loc_grad = [0.0; 2];
        let loc_lp = local.log_density_grad(&pt, &mut loc_grad);
        assert_eq!(loc_lp.to_bits(), want_lp.to_bits());
        assert_eq!(loc_grad[0].to_bits(), want_grad[0].to_bits());
        assert_eq!(loc_grad[1].to_bits(), want_grad[1].to_bits());
    }

    #[test]
    fn sync_oracle_target_local_eval_matches_direct_target() {
        let oracle = numenomics_core::golden::StandardNormal::new(5);
        let target = SyncOracleTarget::new(oracle);
        let mut local = target
            .spawn_local_eval()
            .expect("SyncOracleTarget should spawn local eval");
        assert_eq!(local.dim(), 5);

        let pt = [0.3, -1.2, 2.5, -0.4, 0.9];
        let mut g_shared = [0.0; 5];
        let mut g_local = [0.0; 5];
        assert_eq!(
            local.log_density(&pt).to_bits(),
            target.log_density(&pt).to_bits()
        );
        assert_eq!(
            local.log_density_grad(&pt, &mut g_local).to_bits(),
            target.log_density_grad(&pt, &mut g_shared).to_bits()
        );
        assert_eq!(g_local, g_shared);

        // Non-finite input produces -inf identically to `SyncOracleTarget`.
        let bad = [0.3, f64::NAN, 1.0, 0.0, 0.0];
        let mut g_bad_local = [1.0; 5];
        let mut g_bad_shared = [1.0; 5];
        let lp_bad_local = local.log_density_grad(&bad, &mut g_bad_local);
        let lp_bad_shared = target.log_density_grad(&bad, &mut g_bad_shared);
        assert!(lp_bad_local.is_infinite() && lp_bad_local.is_sign_negative());
        assert_eq!(lp_bad_local.to_bits(), lp_bad_shared.to_bits());
    }

    #[test]
    fn sync_oracle_local_eval_reuses_tls_across_multi_window_cascade() {
        use crate::cascade::engine::{CascadeConfig, CascadeKernel, run_cascade};
        use numenomics_core::oracle::{DensityOracle, LocalOracle, OracleDescriptor};
        use std::sync::atomic::AtomicUsize;

        struct CountingSyncOracle {
            inner: numenomics_core::golden::StandardNormal,
            spawns: Arc<AtomicUsize>,
        }

        impl LocalOracle for CountingSyncOracle {
            fn descriptor(&self) -> OracleDescriptor {
                self.inner.descriptor()
            }
        }

        impl DensityOracle for CountingSyncOracle {
            type Evaluator<'a> =
                <numenomics_core::golden::StandardNormal as DensityOracle>::Evaluator<'a>;

            fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError> {
                self.inner.acquire_evaluator()
            }
        }

        impl SyncOracle for CountingSyncOracle {
            type WorkerEvaluator =
                <numenomics_core::golden::StandardNormal as SyncOracle>::WorkerEvaluator;

            fn spawn_worker_evaluator(&self) -> Result<Self::WorkerEvaluator, OracleError> {
                self.spawns.fetch_add(1, Ordering::Relaxed);
                self.inner.spawn_worker_evaluator()
            }
        }

        // 1. Serial multi-window Cascade run (4 chains): must reuse 1 cached TLS evaluator
        // across all init/window/step-refresh/rescue/production stages (no 46x respawn storm).
        let serial_spawns = Arc::new(AtomicUsize::new(0));
        let serial_target = SyncOracleTarget::new(CountingSyncOracle {
            inner: numenomics_core::golden::StandardNormal::new(6),
            spawns: Arc::clone(&serial_spawns),
        });
        let serial_cfg = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 40,
            seed: 101,
            parallel_chains: false,
            force_kernel: Some(CascadeKernel::AdaptiveWalnuts),
            ..CascadeConfig::default()
        };
        let serial_out = run_cascade(&serial_target, &serial_cfg);
        assert!(!serial_out.abstained, "serial run abstained");
        let n_serial = serial_spawns.load(Ordering::Relaxed);
        assert!(
            (1..=2).contains(&n_serial),
            "expected <= 2 worker spawns on serial multi-window Cascade, got {n_serial}"
        );

        // 2. Parallel 4-thread multi-window Cascade run: at most 1 spawn per worker thread
        // plus caller thread (<= 6), never per chain/window (~46).
        #[cfg(feature = "parallel")]
        {
            let par_spawns = Arc::new(AtomicUsize::new(0));
            let par_target = SyncOracleTarget::new(CountingSyncOracle {
                inner: numenomics_core::golden::StandardNormal::new(6),
                spawns: Arc::clone(&par_spawns),
            });
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(4)
                .build()
                .expect("build 4-thread rayon pool");
            let par_cfg = CascadeConfig {
                n_chains: 4,
                draws_per_chain: 40,
                seed: 202,
                parallel_chains: true,
                force_kernel: Some(CascadeKernel::AdaptiveWalnuts),
                ..CascadeConfig::default()
            };
            let par_out = pool.install(|| run_cascade(&par_target, &par_cfg));
            assert!(!par_out.abstained, "parallel run abstained");
            let n_par = par_spawns.load(Ordering::Relaxed);
            assert!(
                (1..=6).contains(&n_par),
                "expected <= 6 worker spawns on 4-thread parallel multi-window Cascade, got {n_par}"
            );
        }
    }
}

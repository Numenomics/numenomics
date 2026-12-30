//! Rust typestate for permanently frozen coordinate transports (`Adapting` → `Frozen`)
//! and exact pulled-back density / `BridgeLogZ` evaluation (`FrozenPullbackTarget`).
//!
//! ### Formal verification
//! Exact invariance of evidence `Z` and Meng–Wong bridge weights under frozen-transport pullback
//! (`z`-coordinates) is formally proved in:
//! - **`Numenomics/pudding#179`** (`GroupWhitening.map_run_base`, `integral_run_eq`,
//!   `bridge_in_frozen_transport_coords`, and `bridge_weight_in_frozen_transport_coords`),
//! - **`Numenomics/pudding#183`** (`ShearTransport.lean`: `TriangularQuadLinearShear`,
//!   `det_fderiv_apply = 1`, `log_abs_det_fderiv_apply = 0`, `MeasurePreserving`, and
//!   `bridge_in_frozen_transport_triShear_comp_run` / `bridge_in_frozen_transport_run_comp_triShear`
//!   / `bridge_in_frozen_transport_shear_comp_run` / `bridge_in_frozen_transport_comp_shear`).
//!
//! ### Compile-time correctness invariants
//! 1. **Frozen-only pullback**: [`TransportPipeline<Adapting>`] ([`AdaptingTransport`]) permits
//!    warmup mutation (`push_funnel`, `set_cond_gaussian`) but does **not** implement
//!    [`FrozenDiffeomorphism`] and therefore **cannot** construct a [`FrozenPullbackTarget`].
//!    Consuming [`AdaptingTransport::freeze`] transitions irreversibly to
//!    [`TransportPipeline<Frozen>`] ([`FrozenTransport`]), which exposes zero `&mut self`
//!    mutation methods and implements [`FrozenDiffeomorphism`].
//! 2. **Mandatory Jacobian determinant**: [`FrozenPullbackTarget`] is the single [`Target`]
//!    adapter for any [`FrozenDiffeomorphism`] (including [`FrozenTransport`] and
//!    [`numenomics_algo::transform::FrozenTransform`]). Its [`Target::log_density`] and
//!    [`Target::log_density_grad`] unconditionally add `log|det J_T(z)|`:
//!    `log p_Z(z) = log p(T(z)) + log|det J_T(z)|`, so exact evidence `Z` is preserved
//!    identically (`∫ p(T(z)) |det J_T(z)| dz = ∫ p(x) dx = Z`) and omitting `log_det` is
//!    impossible at compile time.
//! 3. **Coordinate-frame safety**: [`FrozenPullbackTarget::run_cross_fit_bridge`] accepts only
//!    [`FrozenTransportCoords`], constructible exclusively from production `z`-space draws or
//!    explicit `T^{-1}(x)` inversion, preventing accidental original-coordinate `x` chains from
//!    being evaluated against a pulled-back `z`-space target.

use core::cell::RefCell;
use core::marker::PhantomData;
use core::mem::size_of;
use core::sync::atomic::{AtomicU64, Ordering};

use numenomics_algo::transform::{AffineOperator, FrozenTransform};
use numenomics_core::oracle::{
    ExactNorm, ExactNormalized, HasNormalization, NormGuard, NormTag, NormalizationError,
    NormalizationProvenance, UpToConstant,
};
use numenomics_core::simd;

/// Process-wide monotonic identifier generator tying each [`FrozenTransport`] instance to
/// [`FrozenTransportCoords`] created in its `z`-coordinates.
static NEXT_TRANSPORT_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
fn alloc_transport_id() -> u64 {
    NEXT_TRANSPORT_ID.fetch_add(1, Ordering::Relaxed)
}

use crate::cascade::engine::OutputContract;
use crate::cascade::engine::adaptive_walnuts::ConditionalTransport;
use crate::cascade::engine::child_funnels::ChildFunnels;
use crate::cascade::engine::cond_gaussian::CondGaussianTransport;
use crate::cascade::engine::integral_estimate::{
    ExactIntegralEstimate, IntegralEstimateSummary, RelativeIntegralEstimate,
    run_cross_fit_bridge_core, run_cross_fit_bridge_exact_mapped,
    run_cross_fit_bridge_relative_mapped,
};
use crate::cascade::engine::neck_pencil::NeckPencilTransport;
use crate::cascade::engine::quadratic_shear::QuadraticShearTransport;
use crate::cascade::engine::subspace_funnel::SubspaceFunnel;
use crate::error::VNextError;
use crate::target::Target;

mod sealed {
    pub trait TransportState {}
}

/// Warmup typestate: transport may still be fitted or modified (`&mut self`).
///
/// Intentionally does **not** implement [`FrozenDiffeomorphism`], so constructing a
/// [`FrozenPullbackTarget`] from an [`AdaptingTransport`] is a compile-time error:
///
/// ```compile_fail
/// use numenomics_cascade::cascade::engine::{AdaptingTransport, FrozenPullbackTarget};
/// use numenomics_cascade::target::FnTarget;
///
/// let target = FnTarget::new(2, |x| -0.5 * (x[0] * x[0] + x[1] * x[1]), |x, g| {
///     g[0] = -x[0];
///     g[1] = -x[1];
///     -0.5 * (x[0] * x[0] + x[1] * x[1])
/// });
/// let adapting = AdaptingTransport::new(2);
/// // Compile error: AdaptingTransport does not implement FrozenDiffeomorphism.
/// let _pulled = FrozenPullbackTarget::new(&target, &adapting);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Adapting;
impl sealed::TransportState for Adapting {}

/// Post-warmup immutable typestate: transport is permanently frozen after warmup.
///
/// Exposes zero `&mut self` methods so post-freeze mutation is a compile-time error:
///
/// ```compile_fail
/// use numenomics_cascade::cascade::engine::{AdaptingTransport, SubspaceFunnel};
///
/// let mut frozen = AdaptingTransport::new(2).freeze();
/// // Compile error: no `clear_funnels` method exists on `FrozenTransport`.
/// frozen.clear_funnels();
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Frozen;
impl sealed::TransportState for Frozen {}

/// Permanently frozen global diffeomorphism `T: R^d -> R^d` (`z -> x`) with exact
/// Jacobian log-determinant `log|det J_T(z)|`, exact inverse `T^{-1}`, and pullback VJP.
///
/// Only immutable post-warmup transport types implement this trait ([`FrozenTransport`] and
/// [`numenomics_algo::transform::FrozenTransform`]).
pub trait FrozenDiffeomorphism: Send + Sync {
    /// Coordinate dimension `d`.
    fn dim(&self) -> usize;

    /// Optional per-instance identifier tying [`FrozenTransportCoords`] to this specific frozen
    /// transport (`Some(id)` for [`FrozenTransport`]; `None` for external transforms without an
    /// instance ID).
    #[inline]
    fn transport_id(&self) -> Option<u64> {
        None
    }

    /// Returns `true` iff `T(z) = z` identically (`log|det J_T(z)| = 0`).
    fn is_identity(&self) -> bool;

    /// Forward map `z -> x` written into `x_out`, returning exact `log|det J_T(z)|`.
    fn forward_into(&self, z: &[f64], x_out: &mut [f64]) -> f64;

    /// Forward map `z -> (x, log|det J_T(z)|)`.
    fn forward_with_log_det(&self, z: &[f64]) -> (Vec<f64>, f64) {
        let mut x = vec![0.0_f64; self.dim()];
        let log_det = self.forward_into(z, &mut x);
        (x, log_det)
    }

    /// Exact inverse map `x -> z = T^{-1}(x)`.
    fn inverse(&self, x: &[f64]) -> Vec<f64>;

    /// Exact pullback gradient: given `z` and `grad_x = grad_x log p(T(z))`, writes
    /// `grad_z (log p(T(z)) + log|det J_T(z)|)` into `grad_z_out`.
    fn pullback_grad_into(&self, z: &[f64], grad_x: &[f64], grad_z_out: &mut [f64]);
}

/// Typestate transport pipeline composing an optional outermost [`ConditionalTransport`]
/// (`CondGaussianTransport`, `ChildFunnels`, `NeckPencilTransport`, or `QuadraticShearTransport`)
/// with zero or more inner [`SubspaceFunnel`] layers: `x = T_cg(T_0(T_1(...(z))))`.
#[derive(Clone, Debug)]
pub struct TransportPipeline<S: sealed::TransportState> {
    dim: usize,
    transport_id: u64,
    cond_gaussian: Option<ConditionalTransport>,
    funnels: Vec<SubspaceFunnel>,
    _state: PhantomData<S>,
}

/// Warmup-phase mutable transport pipeline (cannot construct [`FrozenPullbackTarget`]).
pub type AdaptingTransport = TransportPipeline<Adapting>;

/// Permanently frozen post-warmup transport pipeline (implements [`FrozenDiffeomorphism`]).
pub type FrozenTransport = TransportPipeline<Frozen>;

impl TransportPipeline<Adapting> {
    /// Create an empty (identity) warmup transport pipeline for dimension `dim`.
    #[must_use]
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            transport_id: 0,
            cond_gaussian: None,
            funnels: Vec::new(),
            _state: PhantomData,
        }
    }

    /// Wrap warmup components inside the [`Adapting`] state prior to freezing.
    pub(super) fn from_parts(
        dim: usize,
        cond_gaussian: Option<ConditionalTransport>,
        funnels: Vec<SubspaceFunnel>,
    ) -> Self {
        Self {
            dim,
            transport_id: 0,
            cond_gaussian,
            funnels,
            _state: PhantomData,
        }
    }

    /// Coordinate dimension `d`.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Returns `true` iff no transport layer has been installed.
    #[inline]
    #[must_use]
    pub fn is_identity(&self) -> bool {
        self.cond_gaussian.is_none() && self.funnels.is_empty()
    }

    /// Install a [`CondGaussianTransport`] as the outermost layer during warmup.
    pub fn set_cond_gaussian_transport(&mut self, cg: CondGaussianTransport) {
        self.cond_gaussian = Some(ConditionalTransport::OneDriver(Box::new(cg)));
    }

    /// Install a [`ChildFunnels`] transform as the outermost layer during warmup.
    pub fn set_child_funnels(&mut self, cf: ChildFunnels) {
        self.cond_gaussian = Some(ConditionalTransport::ManyChildren(Box::new(cf)));
    }

    /// Install a [`NeckPencilTransport`] as the outermost layer during warmup.
    pub fn set_neck_pencil(&mut self, np: NeckPencilTransport) {
        self.cond_gaussian = Some(ConditionalTransport::NeckPencil(Box::new(np)));
    }

    /// Install a volume-preserving [`QuadraticShearTransport`] (`log|det DT| == 0`,
    /// `Numenomics/pudding#183` `ShearTransport.lean`) as the outermost layer during warmup.
    pub fn set_quadratic_shear(&mut self, qs: QuadraticShearTransport) {
        self.cond_gaussian = Some(ConditionalTransport::QuadraticShear(Box::new(qs)));
    }

    /// Append an inner [`SubspaceFunnel`] layer during warmup.
    pub fn push_funnel(&mut self, funnel: SubspaceFunnel) {
        self.funnels.push(funnel);
    }

    /// Remove all inner [`SubspaceFunnel`] layers during warmup.
    pub fn clear_funnels(&mut self) {
        self.funnels.clear();
    }

    /// Permanently freeze the warmup transport.
    ///
    /// Consumes `self` (`Adapting`) and produces a [`FrozenTransport`] (`Frozen`) with zero
    /// mutation methods, unlocking [`FrozenPullbackTarget`] for production and `BridgeLogZ`.
    #[must_use]
    pub fn freeze(self) -> FrozenTransport {
        TransportPipeline {
            dim: self.dim,
            transport_id: alloc_transport_id(),
            cond_gaussian: self.cond_gaussian,
            funnels: self.funnels,
            _state: PhantomData,
        }
    }
}

/// Fill `points[k] = T_k(points[k + 1])` with `w` below the innermost funnel; returns
/// total `log|det J|` across `funnels`.
pub(crate) fn unflatten_funnels(
    funnels: &[SubspaceFunnel],
    w: &[f64],
    points: &mut [Vec<f64>],
) -> f64 {
    let mut log_det = 0.0;
    for k in (0..funnels.len()).rev() {
        let (outer, inner) = points.split_at_mut(k + 1);
        let from = inner.first().map_or(w, Vec::as_slice);
        log_det += funnels[k].forward_into(from, &mut outer[k]);
    }
    log_det
}

impl TransportPipeline<Frozen> {
    /// Construct a frozen identity transport for dimension `dim`.
    #[must_use]
    pub fn identity(dim: usize) -> Self {
        AdaptingTransport::new(dim).freeze()
    }

    /// Construct a frozen transport from already-fitted [`SubspaceFunnel`] layers.
    #[must_use]
    pub fn from_subspace_funnels(dim: usize, funnels: Vec<SubspaceFunnel>) -> Self {
        AdaptingTransport::from_parts(dim, None, funnels).freeze()
    }

    /// Construct a frozen transport from an already-fitted [`CondGaussianTransport`].
    #[must_use]
    pub fn from_cond_gaussian(dim: usize, cg: CondGaussianTransport) -> Self {
        let mut t = AdaptingTransport::new(dim);
        t.set_cond_gaussian_transport(cg);
        t.freeze()
    }

    /// Construct a frozen transport from an already-fitted [`ChildFunnels`].
    #[must_use]
    pub fn from_child_funnels(dim: usize, cf: ChildFunnels) -> Self {
        let mut t = AdaptingTransport::new(dim);
        t.set_child_funnels(cf);
        t.freeze()
    }

    /// Construct a frozen transport from an already-fitted [`NeckPencilTransport`].
    #[must_use]
    pub fn from_neck_pencil(dim: usize, np: NeckPencilTransport) -> Self {
        let mut t = AdaptingTransport::new(dim);
        t.set_neck_pencil(np);
        t.freeze()
    }

    /// Construct a frozen transport from an already-fitted [`QuadraticShearTransport`]
    /// (`Numenomics/pudding#183` `ShearTransport.lean`).
    #[must_use]
    pub fn from_quadratic_shear(dim: usize, qs: QuadraticShearTransport) -> Self {
        let mut t = AdaptingTransport::new(dim);
        t.set_quadratic_shear(qs);
        t.freeze()
    }

    /// Unique monotonic identifier assigned when this transport was frozen.
    #[inline]
    #[must_use]
    pub const fn transport_id(&self) -> u64 {
        self.transport_id
    }

    /// Borrow the frozen optional conditional transport (immutable).
    #[inline]
    pub(super) fn cond_gaussian(&self) -> Option<&ConditionalTransport> {
        self.cond_gaussian.as_ref()
    }

    /// Borrow the frozen subspace funnel stack (immutable).
    #[inline]
    #[must_use]
    pub fn funnels(&self) -> &[SubspaceFunnel] {
        &self.funnels
    }

    /// Returns `true` iff an outermost conditional-Gaussian / child-funnel / neck-pencil /
    /// quadratic-shear transport is active.
    #[inline]
    #[must_use]
    pub fn has_cond_gaussian(&self) -> bool {
        self.cond_gaussian.is_some()
    }

    /// Returns `true` iff a frozen [`QuadraticShearTransport`] is active as the outermost layer.
    #[inline]
    #[must_use]
    pub fn has_quadratic_shear(&self) -> bool {
        matches!(
            self.cond_gaussian,
            Some(ConditionalTransport::QuadraticShear(_))
        )
    }

    /// Number of active [`SubspaceFunnel`] layers.
    #[inline]
    #[must_use]
    pub fn n_funnels(&self) -> usize {
        self.funnels.len()
    }

    /// Push a `z`-coordinate draw forward into original `x = T(z)` coordinates.
    #[must_use]
    pub fn push_forward_draw(&self, z: &[f64]) -> Vec<f64> {
        if self.is_identity() {
            return z.to_vec();
        }
        let mut x = vec![0.0_f64; self.dim];
        let _ = self.forward_into(z, &mut x);
        x
    }

    /// Certify `z`-space chains drawn directly in this frozen transport's coordinates.
    ///
    /// Returns `None` if any draw has mismatched dimension or non-finite entries.
    pub(crate) fn tag_z_chains(
        &self,
        z_chains: Vec<Vec<Vec<f64>>>,
    ) -> Option<FrozenTransportCoords> {
        FrozenTransportCoords::from_verified_z_chains(self.dim, Some(self.transport_id), z_chains)
    }

    /// Pull original `x`-coordinate chains back into `z = T^{-1}(x)` coordinates.
    ///
    /// Returns `None` if any draw has mismatched dimension or produces a non-finite inverse.
    #[must_use]
    pub fn pull_back_chains(&self, x_chains: &[Vec<Vec<f64>>]) -> Option<FrozenTransportCoords> {
        FrozenTransportCoords::pull_back(self, x_chains)
    }
}

#[derive(Default)]
struct FrozenTransportScratch {
    points: Vec<Vec<f64>>,
    grad_tmp: Vec<f64>,
}

impl FrozenTransportScratch {
    fn prepare_funnels(&mut self, n_funnels: usize, dim: usize) {
        if self.points.len() != n_funnels {
            self.points.resize_with(n_funnels, || vec![0.0_f64; dim]);
        }
        for p in &mut self.points {
            if p.len() != dim {
                p.resize(dim, 0.0);
            }
        }
    }

    fn prepare_grad(&mut self, dim: usize) {
        if self.grad_tmp.len() != dim {
            self.grad_tmp.resize(dim, 0.0);
        }
    }
}

thread_local! {
    static TRANSPORT_SCRATCH: RefCell<FrozenTransportScratch> =
        RefCell::new(FrozenTransportScratch::default());
}

impl FrozenDiffeomorphism for FrozenTransport {
    #[inline]
    fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    fn transport_id(&self) -> Option<u64> {
        Some(self.transport_id)
    }

    #[inline]
    fn is_identity(&self) -> bool {
        self.cond_gaussian.is_none() && self.funnels.is_empty()
    }

    fn forward_into(&self, z: &[f64], x_out: &mut [f64]) -> f64 {
        if self.is_identity() {
            x_out.copy_from_slice(z);
            return 0.0;
        }
        if self.funnels.is_empty() {
            return self
                .cond_gaussian
                .as_ref()
                .map_or(0.0, |cg| cg.forward_into(z, x_out));
        }
        TRANSPORT_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            sc.prepare_funnels(self.funnels.len(), self.dim);
            let mut log_det = unflatten_funnels(&self.funnels, z, &mut sc.points);
            let y = sc.points[0].as_slice();
            if let Some(ref cg) = self.cond_gaussian {
                log_det += cg.forward_into(y, x_out);
            } else {
                x_out.copy_from_slice(y);
            }
            log_det
        })
    }

    fn inverse(&self, x: &[f64]) -> Vec<f64> {
        if self.is_identity() {
            return x.to_vec();
        }
        let mut cur = match &self.cond_gaussian {
            Some(cg) => cg.inverse(x),
            None => x.to_vec(),
        };
        for funnel in &self.funnels {
            cur = funnel.inverse(&cur);
        }
        cur
    }

    fn pullback_grad_into(&self, z: &[f64], grad_x: &[f64], grad_z_out: &mut [f64]) {
        if self.is_identity() {
            grad_z_out.copy_from_slice(grad_x);
            return;
        }
        TRANSPORT_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            sc.prepare_funnels(self.funnels.len(), self.dim);
            sc.prepare_grad(self.dim);
            let _ = unflatten_funnels(&self.funnels, z, &mut sc.points);
            let y = sc.points.first().map_or(z, Vec::as_slice);
            if let Some(ref cg) = self.cond_gaussian {
                cg.pullback_grad_into(y, grad_x, grad_z_out);
            } else {
                grad_z_out.copy_from_slice(grad_x);
            }
            for (k, funnel) in self.funnels.iter().enumerate() {
                sc.grad_tmp.copy_from_slice(grad_z_out);
                let from = sc.points.get(k + 1).map_or(z, Vec::as_slice);
                funnel.pullback_grad_into(from, &sc.grad_tmp, grad_z_out);
            }
        });
    }
}

impl FrozenDiffeomorphism for FrozenTransform {
    #[inline]
    fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    fn is_identity(&self) -> bool {
        self.funnel.is_identity()
            && matches!(self.affine.op, AffineOperator::Identity)
            && self.shear.is_identity()
    }

    fn forward_into(&self, z: &[f64], x_out: &mut [f64]) -> f64 {
        if self.is_identity() {
            x_out.copy_from_slice(z);
            return 0.0;
        }
        let (theta, log_det) = self.forward(z);
        x_out.copy_from_slice(&theta);
        log_det
    }

    fn inverse(&self, x: &[f64]) -> Vec<f64> {
        FrozenTransform::inverse(self, x)
    }

    fn pullback_grad_into(&self, z: &[f64], grad_x: &[f64], grad_z_out: &mut [f64]) {
        if self.is_identity() {
            grad_z_out.copy_from_slice(grad_x);
            return;
        }
        let (_w, u, theta, _log_det) = self.forward_detailed(z);
        let g_z = self.vjp_with_jacobian(z, &u, &theta, grad_x);
        grad_z_out.copy_from_slice(&g_z);
    }
}

/// Chains certified to reside in a frozen transport's `z`-coordinates.
///
/// Prevents coordinate-frame mixups at compile time: [`FrozenPullbackTarget::run_cross_fit_bridge`]
/// accepts `&FrozenTransportCoords`, never raw `&[Vec<Vec<f64>>]` `x`-coordinate chains:
///
/// ```compile_fail
/// use numenomics_cascade::cascade::engine::{
///     FrozenPullbackTarget, FrozenTransport, OutputContract,
/// };
/// use numenomics_cascade::target::FnTarget;
///
/// let target = FnTarget::new(2, |x| -0.5 * (x[0] * x[0] + x[1] * x[1]), |x, g| {
///     g[0] = -x[0];
///     g[1] = -x[1];
///     -0.5 * (x[0] * x[0] + x[1] * x[1])
/// });
/// let tf = FrozenTransport::identity(2);
/// let pulled = FrozenPullbackTarget::new(&target, &tf);
/// let raw_x_chains = vec![vec![vec![0.0, 0.0]; 16]; 2];
/// // Compile error: expected `&FrozenTransportCoords`, found `&Vec<Vec<Vec<f64>>>`.
/// let _ = pulled.run_cross_fit_bridge(&raw_x_chains, OutputContract::IntegralEstimate, 1, 512);
/// ```
#[derive(Clone, Debug)]
pub struct FrozenTransportCoords {
    dim: usize,
    transport_id: Option<u64>,
    chains: Vec<Vec<Vec<f64>>>,
}

impl FrozenTransportCoords {
    /// Coordinate dimension `d`.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Identifier of the frozen transport instance these `z`-coordinates belong to (`None` for
    /// external transforms without a per-instance ID).
    #[inline]
    #[must_use]
    pub const fn transport_id(&self) -> Option<u64> {
        self.transport_id
    }

    /// Borrow the underlying `[C][N][D]` `z`-coordinate chains.
    #[inline]
    #[must_use]
    pub fn as_chains(&self) -> &[Vec<Vec<f64>>] {
        &self.chains
    }

    /// Total number of draws across all chains.
    #[must_use]
    pub fn total_draws(&self) -> usize {
        self.chains.iter().map(Vec::len).sum()
    }

    /// Pull original `x`-coordinate chains back into `z = T^{-1}(x)` coordinates using a
    /// permanently frozen diffeomorphism.
    ///
    /// Returns `None` if any draw has mismatched dimension or produces a non-finite inverse.
    #[must_use]
    pub fn pull_back<F: FrozenDiffeomorphism>(
        transport: &F,
        x_chains: &[Vec<Vec<f64>>],
    ) -> Option<Self> {
        let dim = transport.dim();
        let mut z_chains = Vec::with_capacity(x_chains.len());
        for ch in x_chains {
            let mut z_ch = Vec::with_capacity(ch.len());
            for x in ch {
                if x.len() != dim || !simd::all_finite(x) {
                    return None;
                }
                let z = transport.inverse(x);
                if z.len() != dim || !simd::all_finite(&z) {
                    return None;
                }
                z_ch.push(z);
            }
            z_chains.push(z_ch);
        }
        Some(Self {
            dim,
            transport_id: transport.transport_id(),
            chains: z_chains,
        })
    }

    /// Certify `z`-space chains already produced under a frozen transport of dimension `dim`.
    pub(crate) fn from_verified_z_chains(
        dim: usize,
        transport_id: Option<u64>,
        chains: Vec<Vec<Vec<f64>>>,
    ) -> Option<Self> {
        for ch in &chains {
            for z in ch {
                if z.len() != dim || !simd::all_finite(z) {
                    return None;
                }
            }
        }
        Some(Self {
            dim,
            transport_id,
            chains,
        })
    }
}

/// Exact pulled-back [`Target`] under a permanently frozen diffeomorphism `T: z -> x`,
/// propagating compile-time normalization typestate `N: NormTag` ([`ExactNorm`] vs
/// [`UpToConstant`]):
///
/// `log p_Z(z) = log p(T(z)) + log|det J_T(z)|`
///
/// ### Formal verification (`Numenomics/pudding#179`)
/// Measure invariance and bridge-sampling equivalence in frozen transport `z`-coordinates are
/// machine-checked in Lean 4 (**`Numenomics/pudding#179`**):
/// - `GroupWhitening.map_run_base`
/// - `integral_run_eq`
/// - `bridge_in_frozen_transport_coords`
/// - `bridge_weight_in_frozen_transport_coords`
///
/// ### Compile-time guarantees
/// 1. Constructible **only** from a type implementing [`FrozenDiffeomorphism`] (such as
///    [`FrozenTransport`] or [`numenomics_algo::transform::FrozenTransform`]). Both
///    [`Target::log_density`] and [`Target::log_density_grad`] unconditionally add
///    `log|det J_T(z)|`, so exact evidence `Z` is invariant under change of variables and
///    omitting the Jacobian term is impossible at compile time.
/// 2. `FrozenPullbackTarget<'a, T, F, ExactNorm>` stores a validated
///    `NormGuard<'a, T, ExactNorm>` (0 extra bytes!) and can **only** be constructed from an
///    [`ExactNorm`]-proven target. Calling [`Self::run_cross_fit_bridge_exact`] on a
///    `FrozenPullbackTarget<'_, _, _, UpToConstant>` is rejected at compile time:
///
/// ```compile_fail,E0599
/// use numenomics_cascade::cascade::engine::{
///     FrozenPullbackTarget, FrozenTransport, OutputContract,
/// };
/// use numenomics_cascade::target::FnTarget;
///
/// let target = FnTarget::new(
///     2,
///     |x| -0.5 * (x[0] * x[0] + x[1] * x[1]),
///     |x, g| { g[0] = -x[0]; g[1] = -x[1]; -0.5 * (x[0] * x[0] + x[1] * x[1]) },
/// );
/// let tf = FrozenTransport::identity(2);
/// let pulled = FrozenPullbackTarget::new(&target, &tf); // default N = UpToConstant
/// let x_chains = vec![vec![vec![0.0, 0.0]; 16]; 2];
/// let z_coords = pulled.pull_back_chains(&x_chains).unwrap();
/// // Compile error: `run_cross_fit_bridge_exact` requires `FrozenPullbackTarget<_, _, ExactNorm>`.
/// let _ = pulled.run_cross_fit_bridge_exact(&z_coords, OutputContract::IntegralEstimate, 1, 512);
/// ```
///
/// Constructing `FrozenPullbackTarget<'_, _, _, ExactNorm>` from an [`UpToConstant`]
/// [`NormGuard`] is also a compile-time error:
///
/// ```compile_fail,E0308
/// use numenomics_cascade::cascade::engine::{FrozenPullbackTarget, FrozenTransport};
/// use numenomics_cascade::target::FnTarget;
/// use numenomics_core::oracle::{ExactNorm, NormGuard};
///
/// let target = FnTarget::new(
///     2,
///     |x| -0.5 * (x[0] * x[0] + x[1] * x[1]),
///     |x, g| { g[0] = -x[0]; g[1] = -x[1]; -0.5 * (x[0] * x[0] + x[1] * x[1]) },
/// );
/// let tf = FrozenTransport::identity(2);
/// let rel = NormGuard::up_to_constant(&target);
/// // Compile error: expected `NormGuard<'_, _, ExactNorm>`, found `NormGuard<'_, _, UpToConstant>`.
/// let _pulled: FrozenPullbackTarget<'_, _, _, ExactNorm> =
///     FrozenPullbackTarget::from_norm_guard(rel, &tf);
/// ```
pub struct FrozenPullbackTarget<
    'a,
    T: Target + ?Sized,
    F: FrozenDiffeomorphism,
    N: NormTag = UpToConstant,
> {
    target: NormGuard<'a, T, N>,
    transport: &'a F,
}

impl<T: Target + ?Sized, F: FrozenDiffeomorphism, N: NormTag> HasNormalization
    for FrozenPullbackTarget<'_, T, F, N>
{
    #[inline]
    fn normalization_provenance(&self) -> NormalizationProvenance {
        Target::normalization(self)
    }
}

impl<T: Target + ?Sized, F: FrozenDiffeomorphism, N: NormTag> core::fmt::Debug
    for FrozenPullbackTarget<'_, T, F, N>
{
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("FrozenPullbackTarget")
            .field("dim", &self.target.dim())
            .field("is_identity", &self.transport.is_identity())
            .field("is_exact_tag", &N::IS_EXACT)
            .field("normalization", &self.normalization())
            .finish()
    }
}

impl<'a, T: Target + ?Sized, F: FrozenDiffeomorphism> FrozenPullbackTarget<'a, T, F, UpToConstant> {
    /// Wrap `target` with a permanently frozen diffeomorphism `transport` under default
    /// [`UpToConstant`] typestate (preserves full backwards compatibility).
    ///
    /// # Panics
    /// Panics if `transport.dim() != target.dim()`.
    #[must_use]
    pub fn new(target: &'a T, transport: &'a F) -> Self {
        Self::from_norm_guard(NormGuard::up_to_constant(target), transport)
    }

    /// Fallible constructor returning `None` on dimension mismatch.
    #[must_use]
    pub fn try_new(target: &'a T, transport: &'a F) -> Option<Self> {
        Self::try_from_norm_guard(NormGuard::up_to_constant(target), transport)
    }
}

impl<'a, T: Target + ?Sized, F: FrozenDiffeomorphism> FrozenPullbackTarget<'a, T, F, ExactNorm> {
    /// Validate once at the runtime boundary that `target.normalization_provenance() == Exact`
    /// and wrap `target` with `transport` under [`ExactNorm`] typestate.
    ///
    /// # Errors
    /// Returns [`NormalizationError::NotExact`] if `target` does not report
    /// [`NormalizationProvenance::Exact`].
    ///
    /// # Panics
    /// Panics if `transport.dim() != target.dim()`.
    pub fn try_exact(target: &'a T, transport: &'a F) -> Result<Self, NormalizationError>
    where
        T: HasNormalization,
    {
        let guard = NormGuard::<T, ExactNorm>::try_exact(target)?;
        Ok(Self::from_norm_guard(guard, transport))
    }

    /// Fallible constructor checking both runtime [`NormalizationProvenance::Exact`] and
    /// dimension agreement.
    ///
    /// # Errors
    /// Returns [`VNextError::InvalidInput`] on non-exact provenance or dimension mismatch.
    pub fn try_exact_checked(target: &'a T, transport: &'a F) -> Result<Self, VNextError>
    where
        T: HasNormalization,
    {
        if transport.dim() != target.dim() {
            return Err(VNextError::InvalidInput(format!(
                "FrozenPullbackTarget dimension mismatch: transport={} != target={}",
                transport.dim(),
                target.dim()
            )));
        }
        let guard = NormGuard::<T, ExactNorm>::try_exact(target)
            .map_err(|err| VNextError::InvalidInput(err.to_string()))?;
        Ok(Self {
            target: guard,
            transport,
        })
    }

    /// Infallible zero-cost constructor from a compile-time-proven [`ExactNormalized`] target.
    ///
    /// # Panics
    /// Panics if `transport.dim() != target.dim()`.
    #[must_use]
    pub fn from_exact(target: &'a T, transport: &'a F) -> Self
    where
        T: ExactNormalized,
    {
        Self::from_norm_guard(NormGuard::from_exact(target), transport)
    }

    /// Run compile-time [`ExactNorm`]-bounded cross-fitted 2-fold optimal Meng–Wong bridge
    /// sampling + RQMC integral estimation in frozen transport `z`-coordinates, returning an
    /// [`ExactIntegralEstimate`] (`is_absolute_evidence == true` structurally guaranteed).
    ///
    /// # Errors
    /// Returns [`VNextError::InvalidInput`] on coordinate dimension mismatch, mismatched transport
    /// instance identity, or contract violation, or propagates numerical errors from
    /// [`run_cross_fit_bridge_exact_mapped`].
    pub fn run_cross_fit_bridge_exact(
        &self,
        z_chains: &FrozenTransportCoords,
        contract: OutputContract,
        seed: u64,
        budget: u64,
    ) -> Result<ExactIntegralEstimate, VNextError>
    where
        T: Sync,
    {
        self.check_coords_match(z_chains)?;
        let dim = self.dim();
        run_cross_fit_bridge_core::<Self, _, ExactNorm>(
            self,
            self.target.proof(),
            z_chains.as_chains(),
            contract,
            seed,
            budget,
            dim,
            |z| {
                let x = self.push_forward_draw(z);
                let m2 = x.iter().map(|v| v * v).collect();
                Ok((x, m2))
            },
        )
    }

    /// Run compile-time [`ExactNorm`]-bounded cross-fitted bridge sampling in frozen
    /// `z`-coordinates with a custom moment push-forward, returning [`ExactIntegralEstimate`].
    ///
    /// # Errors
    /// Returns [`VNextError::InvalidInput`] on dimension mismatch, mismatched transport instance
    /// identity, or contract violation, or propagates numerical errors from
    /// [`run_cross_fit_bridge_exact_mapped`].
    pub fn run_cross_fit_bridge_exact_with_moment_map<M>(
        &self,
        z_chains: &FrozenTransportCoords,
        contract: OutputContract,
        seed: u64,
        budget: u64,
        moment_dim: usize,
        map_x_moments: M,
    ) -> Result<ExactIntegralEstimate, VNextError>
    where
        T: Sync,
        M: Fn(&[f64]) -> Result<(Vec<f64>, Vec<f64>), VNextError> + Sync,
    {
        self.check_coords_match(z_chains)?;
        run_cross_fit_bridge_core::<Self, _, ExactNorm>(
            self,
            self.target.proof(),
            z_chains.as_chains(),
            contract,
            seed,
            budget,
            moment_dim,
            |z| {
                let x = self.push_forward_draw(z);
                map_x_moments(&x)
            },
        )
    }
}

impl<'a, T: Target + ?Sized, F: FrozenDiffeomorphism, N: NormTag>
    FrozenPullbackTarget<'a, T, F, N>
{
    /// Wrap a normalization-tagged [`NormGuard<'a, T, N>`] with `transport`, preserving `N`
    /// identically through exact change of variables `log|det J_T(z)|`.
    ///
    /// # Panics
    /// Panics if `transport.dim() != target.dim()`.
    #[must_use]
    pub fn from_norm_guard(target: NormGuard<'a, T, N>, transport: &'a F) -> Self {
        assert_eq!(
            transport.dim(),
            target.dim(),
            "FrozenPullbackTarget dimension mismatch: transport={} != target={}",
            transport.dim(),
            target.dim()
        );
        Self { target, transport }
    }

    /// Fallible constructor preserving `N: NormTag`, returning `None` on dimension mismatch.
    #[must_use]
    pub fn try_from_norm_guard(target: NormGuard<'a, T, N>, transport: &'a F) -> Option<Self> {
        (transport.dim() == target.dim()).then_some(Self { target, transport })
    }

    /// Borrow the underlying normalization-tagged target guard.
    #[inline]
    #[must_use]
    pub const fn norm_guard(&self) -> NormGuard<'a, T, N> {
        self.target
    }

    /// Compile-time constant indicating whether this pullback target carries [`ExactNorm`].
    #[inline]
    #[must_use]
    pub const fn is_exact(&self) -> bool {
        N::IS_EXACT
    }

    /// Soundly weaken this pullback target to [`UpToConstant`] (zero cost).
    #[inline]
    #[must_use]
    pub const fn into_up_to_constant(self) -> FrozenPullbackTarget<'a, T, F, UpToConstant> {
        FrozenPullbackTarget {
            target: self.target.into_up_to_constant(),
            transport: self.transport,
        }
    }

    /// Attempt to lift this pullback target to [`ExactNorm`] via a single runtime provenance
    /// check at the boundary.
    ///
    /// # Errors
    /// Returns [`NormalizationError::NotExact`] if the wrapped target does not report
    /// [`NormalizationProvenance::Exact`].
    #[inline]
    pub fn try_upgrade_exact(
        &self,
    ) -> Result<FrozenPullbackTarget<'a, T, F, ExactNorm>, NormalizationError>
    where
        T: HasNormalization,
    {
        let guard = NormGuard::<T, ExactNorm>::try_exact(self.target.inner())?;
        Ok(FrozenPullbackTarget {
            target: guard,
            transport: self.transport,
        })
    }

    /// Borrow the underlying frozen diffeomorphism.
    #[inline]
    #[must_use]
    pub const fn transport(&self) -> &'a F {
        self.transport
    }

    /// Borrow the underlying original-coordinate target.
    #[inline]
    #[must_use]
    pub const fn inner(&self) -> &'a T {
        self.target.inner()
    }

    /// Push a `z`-coordinate draw forward to original `x = T(z)` coordinates (for moment
    /// reporting only; density evaluation always goes through [`Target::log_density`] with
    /// exact `+ log|det J_T(z)|`).
    #[must_use]
    pub fn push_forward_draw(&self, z: &[f64]) -> Vec<f64> {
        if self.transport.is_identity() {
            return z.to_vec();
        }
        let mut x = vec![0.0_f64; self.transport.dim()];
        let _ = self.transport.forward_into(z, &mut x);
        x
    }

    /// Pull original `x`-coordinate chains back into [`FrozenTransportCoords`] (`z = T^{-1}(x)`).
    #[must_use]
    pub fn pull_back_chains(&self, x_chains: &[Vec<Vec<f64>>]) -> Option<FrozenTransportCoords> {
        FrozenTransportCoords::pull_back(self.transport, x_chains)
    }

    /// Verify that `z_chains` match both the dimension and the transport instance identity of
    /// `self` so coordinates from transport A can never be evaluated against transport B.
    fn check_coords_match(&self, z_chains: &FrozenTransportCoords) -> Result<(), VNextError> {
        let dim = self.dim();
        if z_chains.dim() != dim {
            return Err(VNextError::InvalidInput(format!(
                "FrozenTransportCoords dim {} != FrozenPullbackTarget dim {dim}",
                z_chains.dim()
            )));
        }
        let expected_id = self.transport.transport_id();
        if z_chains.transport_id() != expected_id {
            return Err(VNextError::InvalidInput(format!(
                "FrozenTransportCoords transport_id {:?} does not match FrozenPullbackTarget transport_id {:?}",
                z_chains.transport_id(),
                expected_id
            )));
        }
        Ok(())
    }

    /// Run relative / up-to-constant cross-fitted 2-fold optimal Meng–Wong bridge sampling in
    /// frozen transport `z`-coordinates, returning [`RelativeIntegralEstimate`]
    /// (`is_absolute_evidence == false` structurally guaranteed).
    ///
    /// # Errors
    /// Returns [`VNextError::InvalidInput`] on coordinate dimension mismatch, mismatched transport
    /// instance identity, or contract violation, or propagates numerical errors from
    /// [`run_cross_fit_bridge_relative_mapped`].
    pub fn run_cross_fit_bridge_relative(
        &self,
        z_chains: &FrozenTransportCoords,
        contract: OutputContract,
        seed: u64,
        budget: u64,
    ) -> Result<RelativeIntegralEstimate, VNextError>
    where
        T: Sync,
    {
        self.check_coords_match(z_chains)?;
        let dim = self.dim();
        run_cross_fit_bridge_relative_mapped(
            NormGuard::up_to_constant(self),
            z_chains.as_chains(),
            contract,
            seed,
            budget,
            dim,
            |z| {
                let x = self.push_forward_draw(z);
                let m2 = x.iter().map(|v| v * v).collect();
                Ok((x, m2))
            },
        )
    }

    /// Run relative / up-to-constant cross-fitted bridge sampling in frozen `z`-coordinates with
    /// a custom moment push-forward, returning [`RelativeIntegralEstimate`].
    ///
    /// # Errors
    /// Returns [`VNextError::InvalidInput`] on dimension mismatch, mismatched transport instance
    /// identity, or contract violation, or propagates numerical errors from
    /// [`run_cross_fit_bridge_relative_mapped`].
    pub fn run_cross_fit_bridge_relative_with_moment_map<M>(
        &self,
        z_chains: &FrozenTransportCoords,
        contract: OutputContract,
        seed: u64,
        budget: u64,
        moment_dim: usize,
        map_x_moments: M,
    ) -> Result<RelativeIntegralEstimate, VNextError>
    where
        T: Sync,
        M: Fn(&[f64]) -> Result<(Vec<f64>, Vec<f64>), VNextError> + Sync,
    {
        self.check_coords_match(z_chains)?;
        run_cross_fit_bridge_relative_mapped(
            NormGuard::up_to_constant(self),
            z_chains.as_chains(),
            contract,
            seed,
            budget,
            moment_dim,
            |z| {
                let x = self.push_forward_draw(z);
                map_x_moments(&x)
            },
        )
    }

    /// Run cross-fitted 2-fold optimal Meng–Wong bridge sampling + RQMC integral estimation in
    /// frozen transport `z`-coordinates, evaluating `log p(T(z)) + log|det J_T(z)|` (exact
    /// `log Z` invariance) while pushing first and second moments back to original `x = T(z)`
    /// coordinates.
    ///
    /// Routes through [`Self::try_upgrade_exact`] ONCE at the boundary into
    /// [`FrozenPullbackTarget::run_cross_fit_bridge_exact`] (for `Exact` targets) or
    /// [`Self::run_cross_fit_bridge_relative`] (for non-exact targets).
    ///
    /// # Errors
    /// Returns [`VNextError::InvalidInput`] on coordinate dimension mismatch, mismatched transport
    /// instance identity, or contract violation, or propagates numerical errors from the bridge
    /// estimator.
    pub fn run_cross_fit_bridge(
        &self,
        z_chains: &FrozenTransportCoords,
        contract: OutputContract,
        seed: u64,
        budget: u64,
    ) -> Result<IntegralEstimateSummary, VNextError>
    where
        T: Sync,
    {
        self.check_coords_match(z_chains)?;
        let dim = self.dim();
        if let Ok(exact_self) = NormGuard::<_, ExactNorm>::try_exact(self) {
            run_cross_fit_bridge_exact_mapped(
                exact_self,
                z_chains.as_chains(),
                contract,
                seed,
                budget,
                dim,
                |z| {
                    let x = self.push_forward_draw(z);
                    let m2 = x.iter().map(|v| v * v).collect();
                    Ok((x, m2))
                },
            )
            .map(ExactIntegralEstimate::into_summary)
        } else {
            self.run_cross_fit_bridge_relative(z_chains, contract, seed, budget)
                .map(RelativeIntegralEstimate::into_summary)
        }
    }

    /// Run cross-fitted bridge sampling in frozen `z`-coordinates with a custom moment push-forward
    /// (used when composing an outer white-box diffeomorphism with an inner black-box frozen
    /// transport).
    ///
    /// # Errors
    /// Returns [`VNextError::InvalidInput`] on dimension mismatch, mismatched transport instance
    /// identity, or contract violation, or propagates numerical errors from the bridge estimator.
    pub fn run_cross_fit_bridge_with_moment_map<M>(
        &self,
        z_chains: &FrozenTransportCoords,
        contract: OutputContract,
        seed: u64,
        budget: u64,
        moment_dim: usize,
        map_x_moments: M,
    ) -> Result<IntegralEstimateSummary, VNextError>
    where
        T: Sync,
        M: Fn(&[f64]) -> Result<(Vec<f64>, Vec<f64>), VNextError> + Sync,
    {
        self.check_coords_match(z_chains)?;
        if let Ok(exact_self) = NormGuard::<_, ExactNorm>::try_exact(self) {
            run_cross_fit_bridge_exact_mapped(
                exact_self,
                z_chains.as_chains(),
                contract,
                seed,
                budget,
                moment_dim,
                |z| {
                    let x = self.push_forward_draw(z);
                    map_x_moments(&x)
                },
            )
            .map(ExactIntegralEstimate::into_summary)
        } else {
            self.run_cross_fit_bridge_relative_with_moment_map(
                z_chains,
                contract,
                seed,
                budget,
                moment_dim,
                map_x_moments,
            )
            .map(RelativeIntegralEstimate::into_summary)
        }
    }
}

impl<T: Target + ?Sized, F: FrozenDiffeomorphism, N: NormTag> Target
    for FrozenPullbackTarget<'_, T, F, N>
{
    #[inline]
    fn dim(&self) -> usize {
        self.target.dim()
    }

    fn log_density(&self, z: &[f64]) -> f64 {
        let d = self.target.dim();
        if z.len() != d || !simd::all_finite(z) {
            return f64::NEG_INFINITY;
        }
        if self.transport.is_identity() {
            return self.target.log_density(z);
        }
        // Allocate a stack/heap vector for `x` outside the TLS borrow so `self.target.log_density`
        // may safely re-enter `TRANSPORT_SCRATCH` when `FrozenPullbackTarget` wrappers are nested.
        let mut x = vec![0.0_f64; d];
        let log_det = self.transport.forward_into(z, &mut x);
        if !log_det.is_finite() || !simd::all_finite(&x) {
            return f64::NEG_INFINITY;
        }
        let lp = self.target.log_density(&x);
        let total = lp + log_det;
        if total.is_finite() {
            total
        } else {
            f64::NEG_INFINITY
        }
    }

    fn log_density_grad(&self, z: &[f64], grad: &mut [f64]) -> f64 {
        let d = self.target.dim();
        if z.len() != d || grad.len() != d || !simd::all_finite(z) {
            grad.fill(0.0);
            return f64::NEG_INFINITY;
        }
        if self.transport.is_identity() {
            return self.target.log_density_grad(z, grad);
        }
        let mut x = vec![0.0_f64; d];
        let log_det = self.transport.forward_into(z, &mut x);
        if !log_det.is_finite() || !simd::all_finite(&x) {
            grad.fill(0.0);
            return f64::NEG_INFINITY;
        }
        let mut grad_x = vec![0.0_f64; d];
        let lp = self.target.log_density_grad(&x, &mut grad_x);
        let total = lp + log_det;
        if !total.is_finite() || !simd::all_finite(&grad_x) {
            grad.fill(0.0);
            return f64::NEG_INFINITY;
        }
        self.transport.pullback_grad_into(z, &grad_x, grad);
        if simd::all_finite(grad) {
            total
        } else {
            grad.fill(0.0);
            f64::NEG_INFINITY
        }
    }

    #[inline]
    fn normalization(&self) -> NormalizationProvenance {
        // Exact change of variables `∫ p(T(z)) |det J_T(z)| dz = ∫ p(x) dx = Z` preserves
        // normalization provenance identically.
        if N::IS_EXACT {
            NormalizationProvenance::Exact
        } else {
            self.target.inner().normalization()
        }
    }

    #[inline]
    fn param_names(&self) -> Vec<String> {
        self.target.param_names()
    }
}

// Compile-time zero-overhead layout assertions for `FrozenPullbackTarget` (0 extra bytes).
const _: () = {
    assert!(
        size_of::<FrozenPullbackTarget<'_, crate::target::GraphTarget, FrozenTransport, ExactNorm>>(
        ) == size_of::<(&crate::target::GraphTarget, &FrozenTransport)>()
    );
    assert!(
        size_of::<
            FrozenPullbackTarget<'_, crate::target::GraphTarget, FrozenTransport, UpToConstant>,
        >() == size_of::<(&crate::target::GraphTarget, &FrozenTransport)>()
    );
    assert!(
        size_of::<FrozenPullbackTarget<'_, dyn Target, FrozenTransport, ExactNorm>>()
            == size_of::<(&dyn Target, &FrozenTransport)>()
    );
    assert!(
        size_of::<FrozenPullbackTarget<'_, dyn Target, FrozenTransport, UpToConstant>>()
            == size_of::<(&dyn Target, &FrozenTransport)>()
    );
};

#[cfg(test)]
mod tests {
    use super::*;
    use numenomics_algo::transform::{
        AffineWhitening, FrozenTransform, FunnelChild, FunnelTransform, LocalChart, QuadraticShear,
    };
    use numenomics_core::rng::{PhaseDomain, Substream};
    use numenomics_core::special::HALF_LN_2PI;

    use crate::cascade::engine::integral_estimate::LogZReliability;
    use crate::cascade::engine::subspace_funnel::FunnelBlock;
    use crate::target::FnTarget;

    struct ExactNealFunnel {
        dim: usize,
        sigma_v: f64,
    }

    impl Target for ExactNealFunnel {
        fn dim(&self) -> usize {
            self.dim
        }

        fn log_density(&self, x: &[f64]) -> f64 {
            let v = x[0];
            let lp_v = -HALF_LN_2PI - self.sigma_v.ln() - 0.5 * (v / self.sigma_v).powi(2);
            let n_ch = (self.dim - 1) as f64;
            let inv_var = (-v).exp();
            let sq: f64 = x[1..].iter().map(|xi| xi * xi).sum();
            let lp_x = -n_ch * HALF_LN_2PI - 0.5 * n_ch * v - 0.5 * sq * inv_var;
            lp_v + lp_x
        }

        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let v = x[0];
            let n_ch = (self.dim - 1) as f64;
            let inv_var = (-v).exp();
            let sq: f64 = x[1..].iter().map(|xi| xi * xi).sum();
            grad[0] = -v / (self.sigma_v * self.sigma_v) - 0.5 * n_ch + 0.5 * sq * inv_var;
            for j in 1..self.dim {
                grad[j] = -x[j] * inv_var;
            }
            self.log_density(x)
        }

        fn normalization(&self) -> NormalizationProvenance {
            NormalizationProvenance::Exact
        }
    }

    #[test]
    fn frozen_transport_exact_pullback_density_and_grad_match_finite_diff() {
        let d = 4;
        let target = ExactNealFunnel {
            dim: d,
            sigma_v: 2.0,
        };
        let block = FunnelBlock {
            driver: vec![1.0, 0.0, 0.0, 0.0],
            children: vec![
                vec![0.0, 1.0, 0.0, 0.0],
                vec![0.0, 0.0, 1.0, 0.0],
                vec![0.0, 0.0, 0.0, 1.0],
            ],
            slope: 0.45,
            intercept: 0.1,
        };
        let mut factor = vec![0.0; d * d];
        for i in 0..d {
            factor[i * d + i] = 1.0;
        }
        let funnel = SubspaceFunnel::new(vec![0.2, -0.1, 0.05, 0.15], factor, block)
            .expect("valid subspace funnel");
        let mut adapting = AdaptingTransport::new(d);
        adapting.push_funnel(funnel);
        assert!(!adapting.is_identity());
        let frozen = adapting.freeze();
        let pulled = FrozenPullbackTarget::new(&target, &frozen);

        assert_eq!(pulled.normalization(), NormalizationProvenance::Exact);

        let z = vec![-1.3, 0.7, -0.4, 1.1];
        let (x, log_det) = frozen.forward_with_log_det(&z);
        assert!(
            log_det.abs() > 0.1,
            "expected non-trivial log_det, got {log_det}"
        );
        let z_roundtrip = frozen.inverse(&x);
        for j in 0..d {
            assert!(
                (z_roundtrip[j] - z[j]).abs() < 1e-11,
                "inverse mismatch coord {j}: {} vs {}",
                z_roundtrip[j],
                z[j]
            );
        }

        // Pullback log-density MUST include `+ log_det` exactly.
        let lp_pulled = pulled.log_density(&z);
        let expected = target.log_density(&x) + log_det;
        assert!(
            (lp_pulled - expected).abs() < 1e-12,
            "pullback log_density={lp_pulled} != log_p(T(z)) + log_det={expected}"
        );

        // Gradient must match central finite differences of pulled-back log-density.
        let mut grad = vec![0.0; d];
        let lp_g = pulled.log_density_grad(&z, &mut grad);
        assert!((lp_g - lp_pulled).abs() < 1e-12);
        let eps = 1e-6;
        for j in 0..d {
            let mut zp = z.clone();
            let mut zm = z.clone();
            zp[j] += eps;
            zm[j] -= eps;
            let fd = (pulled.log_density(&zp) - pulled.log_density(&zm)) / (2.0 * eps);
            assert!(
                (grad[j] - fd).abs() < 1e-5 * (1.0 + fd.abs()),
                "grad[{j}]={} != fd={fd}",
                grad[j]
            );
        }
    }

    #[test]
    fn frozen_transform_algo_pullback_preserves_exact_log_z_and_moments() {
        let d = 10;
        let sigma_v = 3.0;
        let target = ExactNealFunnel { dim: d, sigma_v };

        // Construct an exact non-centering `numenomics_algo::transform::FrozenTransform` for
        // the 10D Neal funnel (`v ~ N(0, 3^2)`, `x_i ~ N(0, exp(v))`).
        let children: Vec<FunnelChild> = (1..d)
            .map(|i| FunnelChild {
                child_idx: i,
                parent_idx: 0,
                alpha: 0.5,
                anchor_c: 0.0,
                log_a: 0.0,
                log_b: None,
                fit_r2: 1.0,
                loc_offset: 0.0,
                loc_parents: Vec::new(),
            })
            .collect();
        let funnel_tf = FunnelTransform::from_parts(d, (0..d).collect(), children);
        let mut diag_scale = vec![1.0; d];
        diag_scale[0] = sigma_v;
        let log_det = diag_scale.iter().map(|s| s.ln()).sum::<f64>();
        let affine = AffineWhitening {
            dim: d,
            shift: vec![0.0; d],
            op: AffineOperator::Diagonal {
                scale: diag_scale,
                log_det,
            },
        };
        let chart = LocalChart {
            center: vec![0.0; d],
            scale: AffineWhitening::identity(d),
            weight: 1.0,
            mode_lp: 0.0,
        };
        let frozen_tf = FrozenTransform {
            dim: d,
            funnel: funnel_tf,
            affine,
            shear: QuadraticShear::identity(d),
            charts: vec![chart],
            pathfinder_starts: Vec::new(),
            mode_converged: true,
            phase1_evals: 0,
            phase1_nonfinite: 0,
        };
        frozen_tf.validate().expect("valid FrozenTransform");

        let pulled = FrozenPullbackTarget::new(&target, &frozen_tf);

        // Exact draws in x-space pulled back to z-space via `FrozenTransportCoords`.
        let mut x_chains = Vec::with_capacity(4);
        for c in 0..4_u32 {
            let mut rng = Substream::new(2026, PhaseDomain::Pilot, c, 0);
            let mut ch = Vec::with_capacity(300);
            for _ in 0..300 {
                let v = sigma_v * rng.normal_f64();
                let sd = (0.5 * v).exp();
                let mut x = Vec::with_capacity(d);
                x.push(v);
                for _ in 1..d {
                    x.push(sd * rng.normal_f64());
                }
                ch.push(x);
            }
            x_chains.push(ch);
        }
        let z_coords = pulled
            .pull_back_chains(&x_chains)
            .expect("exact funnel draws pull back cleanly");

        let summary = pulled
            .run_cross_fit_bridge(&z_coords, OutputContract::IntegralEstimate, 77, 4_096)
            .expect("bridge in FrozenTransform coords succeeds");

        assert!(
            summary.log_z_hat.abs() < 0.03,
            "exact log Z = 0.0 must be preserved with tiny error, got {:.5} (mcse={:.5})",
            summary.log_z_hat,
            summary.log_z_mcse
        );
        assert_eq!(summary.log_z_reliability, LogZReliability::Reliable);
        assert_eq!(summary.absolute_log_z_hat, Some(summary.log_z_hat));
        // Second moment of `v` is `sigma_v^2 = 9.0` (mapped back to original x coordinates!).
        assert!(
            (summary.second_moment_estimate[0] - 9.0).abs() < 1.5,
            "mapped E[v^2] should be near 9.0, got {:.3}",
            summary.second_moment_estimate[0]
        );
    }

    #[test]
    fn frozen_transport_coords_rejects_nonfinite_and_dim_mismatch() {
        let target = FnTarget::new(
            2,
            |x| -0.5 * (x[0] * x[0] + x[1] * x[1]),
            |x, g| {
                g[0] = -x[0];
                g[1] = -x[1];
                -0.5 * (x[0] * x[0] + x[1] * x[1])
            },
        );
        let tf3 = FrozenTransport::identity(3);
        assert!(FrozenPullbackTarget::try_new(&target, &tf3).is_none());

        let tf2 = FrozenTransport::identity(2);
        assert!(tf2.pull_back_chains(&[vec![vec![1.0, f64::NAN]]]).is_none());
        assert!(tf2.pull_back_chains(&[vec![vec![1.0, 2.0, 3.0]]]).is_none());
        let ok = tf2
            .pull_back_chains(&[vec![vec![1.0, -2.0]]])
            .expect("valid finite 2D draws");
        assert_eq!(ok.dim(), 2);
        assert_eq!(ok.total_draws(), 1);
        assert_eq!(ok.transport_id(), Some(tf2.transport_id()));
    }

    #[test]
    fn frozen_transport_coords_rejects_mismatched_transport_instance() {
        let target = FnTarget::new(
            2,
            |x| -0.5 * (x[0] * x[0] + x[1] * x[1]),
            |x, g| {
                g[0] = -x[0];
                g[1] = -x[1];
                -0.5 * (x[0] * x[0] + x[1] * x[1])
            },
        );
        let tf_a = FrozenTransport::identity(2);
        let tf_b = FrozenTransport::identity(2);
        assert_ne!(
            tf_a.transport_id(),
            tf_b.transport_id(),
            "independently frozen transports must receive distinct transport IDs"
        );

        let mut x_chains = Vec::with_capacity(2);
        for c in 0..2_u32 {
            let mut rng = Substream::new(505, PhaseDomain::Pilot, c, 0);
            let ch: Vec<Vec<f64>> = (0..32)
                .map(|_| vec![rng.normal_f64(), rng.normal_f64()])
                .collect();
            x_chains.push(ch);
        }

        let coords_a = tf_a.pull_back_chains(&x_chains).expect("coords from tf_a");
        let pulled_a = FrozenPullbackTarget::new(&target, &tf_a);
        let pulled_b = FrozenPullbackTarget::new(&target, &tf_b);

        // Matching transport succeeds.
        assert!(
            pulled_a
                .run_cross_fit_bridge(&coords_a, OutputContract::IntegralEstimate, 7, 512)
                .is_ok()
        );
        // Cloned transport shares the exact same diffeomorphism identity and also succeeds.
        let tf_a_clone = tf_a.clone();
        let pulled_a_clone = FrozenPullbackTarget::new(&target, &tf_a_clone);
        assert!(
            pulled_a_clone
                .run_cross_fit_bridge(&coords_a, OutputContract::IntegralEstimate, 7, 512)
                .is_ok()
        );
        // Mismatched transport B MUST be rejected by `run_cross_fit_bridge` and
        // `run_cross_fit_bridge_with_moment_map`.
        let err_direct = pulled_b
            .run_cross_fit_bridge(&coords_a, OutputContract::IntegralEstimate, 7, 512)
            .expect_err("transport B must reject transport A's z-coords");
        assert!(
            matches!(err_direct, VNextError::InvalidInput(_)),
            "expected InvalidInput, got {err_direct:?}"
        );
        let err_mapped = pulled_b
            .run_cross_fit_bridge_with_moment_map(
                &coords_a,
                OutputContract::IntegralEstimate,
                7,
                512,
                2,
                |x| Ok((x.to_vec(), x.iter().map(|v| v * v).collect())),
            )
            .expect_err("transport B must reject transport A's z-coords in mapped bridge");
        assert!(
            matches!(err_mapped, VNextError::InvalidInput(_)),
            "expected InvalidInput, got {err_mapped:?}"
        );
    }

    #[test]
    fn frozen_transport_quadratic_shear_and_funnel_composition_roundtrip_and_fd_grad_parity() {
        use crate::cascade::engine::quadratic_shear::{QuadLinearTerm, QuadraticShearTransport};

        // Compose outer `QuadraticShearTransport` (`log|det| == 0`, Numenomics/pudding#183)
        // with inner `SubspaceFunnel`: `x = T_shear(T_funnel(z))`.
        let d = 4;
        let target = ExactNealFunnel {
            dim: d,
            sigma_v: 2.0,
        };
        let shear = QuadraticShearTransport::from_triangular_quad_linear(
            d,
            vec![
                QuadLinearTerm {
                    child: 1,
                    parent: 0,
                    quad: 0.35,
                    lin: -0.4,
                },
                QuadLinearTerm {
                    child: 2,
                    parent: 0,
                    quad: -0.2,
                    lin: 0.25,
                },
                QuadLinearTerm {
                    child: 3,
                    parent: 1,
                    quad: 0.15,
                    lin: 0.3,
                },
            ],
        )
        .expect("valid TriangularQuadLinearShear");

        let block = FunnelBlock {
            driver: vec![1.0, 0.0, 0.0, 0.0],
            children: vec![
                vec![0.0, 1.0, 0.0, 0.0],
                vec![0.0, 0.0, 1.0, 0.0],
                vec![0.0, 0.0, 0.0, 1.0],
            ],
            slope: 0.4,
            intercept: 0.05,
        };
        let mut factor = vec![0.0; d * d];
        for i in 0..d {
            factor[i * d + i] = 1.0;
        }
        let funnel = SubspaceFunnel::new(vec![0.15, -0.1, 0.05, 0.2], factor, block)
            .expect("valid SubspaceFunnel");

        let mut adapting = AdaptingTransport::new(d);
        adapting.set_quadratic_shear(shear);
        adapting.push_funnel(funnel);
        let frozen = adapting.freeze();
        assert!(frozen.has_quadratic_shear());
        assert_eq!(frozen.n_funnels(), 1);

        let pulled = FrozenPullbackTarget::new(&target, &frozen);

        // Verify exact inverse roundtrip `< 1e-12` and exact log_det = funnel_log_det + 0.
        let z = vec![-0.8, 0.5, -0.3, 0.6];
        let (x, log_det) = frozen.forward_with_log_det(&z);
        let z_rt = frozen.inverse(&x);
        for j in 0..d {
            assert!(
                (z_rt[j] - z[j]).abs() < 1e-12,
                "composed inverse mismatch at coord {j}: {} vs {}",
                z_rt[j],
                z[j]
            );
        }
        let (x_rt, _) = frozen.forward_with_log_det(&z_rt);
        for j in 0..d {
            assert!(
                (x_rt[j] - x[j]).abs() < 1e-12,
                "composed forward roundtrip mismatch at coord {j}: {} vs {}",
                x_rt[j],
                x[j]
            );
        }

        // Verify exact pullback density and FD gradient parity `< 1e-7`.
        let lp = pulled.log_density(&z);
        let expected_lp = target.log_density(&x) + log_det;
        assert!((lp - expected_lp).abs() < 1e-12);

        let mut grad = vec![0.0; d];
        let lp_g = pulled.log_density_grad(&z, &mut grad);
        assert!((lp_g - lp).abs() < 1e-12);

        let eps = 1e-6;
        for j in 0..d {
            let mut zp = z.clone();
            let mut zm = z.clone();
            zp[j] += eps;
            zm[j] -= eps;
            let fd = (pulled.log_density(&zp) - pulled.log_density(&zm)) / (2.0 * eps);
            assert!(
                (grad[j] - fd).abs() < 1e-7 * (1.0 + fd.abs()),
                "composed grad[{j}]={} != fd={fd}",
                grad[j]
            );
        }
    }

    #[test]
    fn frozen_transport_quadratic_shear_bridge_preserves_exact_log_z_on_rosenbrock() {
        use crate::cascade::engine::quadratic_shear::{QuadLinearTerm, QuadraticShearTransport};

        // Normalized 10D paired Rosenbrock (`exact log Z = 0.0`):
        //   x_{2k} ~ N(1, 0.5),  x_{2k+1} | x_{2k} ~ N(x_{2k}^2, 1/(2b))
        let d = 10;
        let b = 25.0_f64;
        let norm_per_pair = -core::f64::consts::PI.ln() + 0.5 * b.ln();
        let target = FnTarget::new(
            d,
            move |x: &[f64]| {
                let mut lp = 0.0;
                for k in 0..(d / 2) {
                    let a = x[2 * k];
                    let c = x[2 * k + 1];
                    let r1 = 1.0 - a;
                    let r2 = c - a * a;
                    lp += norm_per_pair - r1 * r1 - b * r2 * r2;
                }
                lp
            },
            move |x: &[f64], g: &mut [f64]| {
                let mut lp = 0.0;
                for k in 0..(d / 2) {
                    let a = x[2 * k];
                    let c = x[2 * k + 1];
                    let r1 = 1.0 - a;
                    let r2 = c - a * a;
                    lp += norm_per_pair - r1 * r1 - b * r2 * r2;
                    g[2 * k] = 2.0 * r1 + 4.0 * b * a * r2;
                    g[2 * k + 1] = -2.0 * b * r2;
                }
                lp
            },
        )
        .with_normalization(NormalizationProvenance::Exact);

        // Exact unit-Jacobian shear `x_{2k+1} = z_{2k+1} + z_{2k}^2` (`Numenomics/pudding#183`).
        let terms: Vec<QuadLinearTerm> = (0..(d / 2))
            .map(|k| QuadLinearTerm {
                child: 2 * k + 1,
                parent: 2 * k,
                quad: 1.0,
                lin: 0.0,
            })
            .collect();
        let shear = QuadraticShearTransport::from_triangular_quad_linear(d, terms)
            .expect("valid Rosenbrock shear");
        let frozen = FrozenTransport::from_quadratic_shear(d, shear);
        let pulled = FrozenPullbackTarget::new(&target, &frozen);

        // Exact draws in x-space pulled back to z-space (where target is exact Gaussian!).
        let s0 = (0.5_f64).sqrt();
        let s1 = (0.5 / b).sqrt();
        let mut x_chains = Vec::with_capacity(4);
        for c in 0..4_u32 {
            let mut rng = Substream::new(909, PhaseDomain::Pilot, c, 0);
            let mut ch = Vec::with_capacity(250);
            for _ in 0..250 {
                let mut x = vec![0.0; d];
                for k in 0..(d / 2) {
                    let a = 1.0 + s0 * rng.normal_f64();
                    let y = a * a + s1 * rng.normal_f64();
                    x[2 * k] = a;
                    x[2 * k + 1] = y;
                }
                ch.push(x);
            }
            x_chains.push(ch);
        }
        let z_coords = pulled
            .pull_back_chains(&x_chains)
            .expect("exact Rosenbrock draws pull back cleanly");

        let summary = pulled
            .run_cross_fit_bridge(&z_coords, OutputContract::IntegralEstimate, 42, 4_096)
            .expect("frozen-shear bridge succeeds");
        assert!(
            summary.log_z_hat.abs() < 0.03,
            "exact log Z = 0.0 must be preserved, got {:.5} (mcse={:.5})",
            summary.log_z_hat,
            summary.log_z_mcse
        );
        assert_eq!(summary.log_z_reliability, LogZReliability::Reliable);
        assert_eq!(summary.absolute_log_z_hat, Some(summary.log_z_hat));
    }

    #[test]
    fn frozen_pullback_norm_tag_propagates_exact_and_rejects_unnormalized_fail_closed() {
        use crate::target::SyncOracleTarget;
        use numenomics_core::golden::{Rosenbrock2D, StandardNormal};

        let tf = FrozenTransport::identity(2);

        // 1. Runtime Exact target -> try_exact -> FrozenPullbackTarget<..., ExactNorm> -> exact bridge.
        let exact_fn = FnTarget::new(
            2,
            |x| -2.0 * HALF_LN_2PI - 0.5 * (x[0] * x[0] + x[1] * x[1]),
            |x, g| {
                g[0] = -x[0];
                g[1] = -x[1];
                -2.0 * HALF_LN_2PI - 0.5 * (x[0] * x[0] + x[1] * x[1])
            },
        )
        .with_normalization(NormalizationProvenance::Exact);

        let guard = NormGuard::<_, ExactNorm>::try_exact(&exact_fn)
            .expect("Exact FnTarget lifts to ExactNorm");
        let pulled_exact: FrozenPullbackTarget<'_, _, _, ExactNorm> =
            FrozenPullbackTarget::from_norm_guard(guard, &tf);
        assert!(pulled_exact.is_exact());
        assert_eq!(pulled_exact.normalization(), NormalizationProvenance::Exact);

        let mut x_chains = Vec::with_capacity(4);
        for c in 0..4_u32 {
            let mut rng = Substream::new(313, PhaseDomain::Pilot, c, 0);
            let ch: Vec<Vec<f64>> = (0..120)
                .map(|_| vec![rng.normal_f64(), rng.normal_f64()])
                .collect();
            x_chains.push(ch);
        }
        let z_coords = pulled_exact
            .pull_back_chains(&x_chains)
            .expect("pullback succeeds");

        let exact_est = pulled_exact
            .run_cross_fit_bridge_exact(&z_coords, OutputContract::IntegralEstimate, 42, 2_048)
            .expect("exact bridge on ExactNorm FrozenPullbackTarget succeeds");
        assert!(exact_est.is_exact());
        assert!(exact_est.is_absolute_evidence);
        assert!(exact_est.absolute_evidence().log_z_hat().abs() < 0.05);
        assert_eq!(
            exact_est.absolute_log_z_hat,
            Some(exact_est.absolute_evidence().log_z_hat())
        );

        // 2. Audited exact golden oracle (`StandardNormal`) via `SyncOracleTarget` boundary check.
        let std_normal = SyncOracleTarget::new(StandardNormal::new(2));
        let pulled_golden = FrozenPullbackTarget::try_exact(&std_normal, &tf)
            .expect("StandardNormal SyncOracleTarget lifts to ExactNorm");
        assert!(pulled_golden.is_exact());
        let exact_golden = pulled_golden
            .run_cross_fit_bridge_exact(&z_coords, OutputContract::IntegralEstimate, 42, 2_048)
            .expect("exact bridge on StandardNormal succeeds");
        assert!(exact_golden.is_absolute_evidence);
        assert!(exact_golden.absolute_evidence().log_z_hat().abs() < 0.05);

        // 3. Unnormalized & Unknown targets fail closed on `try_exact` and run relative bridge.
        let unnorm = SyncOracleTarget::new(Rosenbrock2D::default());
        assert_eq!(
            FrozenPullbackTarget::try_exact(&unnorm, &tf).unwrap_err(),
            NormalizationError::NotExact {
                actual: NormalizationProvenance::Unnormalized,
            }
        );

        let unknown = FnTarget::new(
            2,
            |x| -0.5 * (x[0] * x[0] + x[1] * x[1]),
            |x, g| {
                g[0] = -x[0];
                g[1] = -x[1];
                -0.5 * (x[0] * x[0] + x[1] * x[1])
            },
        );
        assert_eq!(
            FrozenPullbackTarget::try_exact(&unknown, &tf).unwrap_err(),
            NormalizationError::NotExact {
                actual: NormalizationProvenance::Unknown,
            }
        );
        let pulled_rel = FrozenPullbackTarget::new(&unknown, &tf);
        assert!(!pulled_rel.is_exact());
        let rel_est = pulled_rel
            .run_cross_fit_bridge_relative(&z_coords, OutputContract::IntegralEstimate, 42, 2_048)
            .expect("relative bridge succeeds");
        assert!(!rel_est.is_exact());
        assert!(!rel_est.is_absolute_evidence);
        assert!(rel_est.absolute_log_z_hat.is_none());
        assert!(!rel_est.relative_log_z().is_exact());
        assert!(rel_est.relative_log_z().log_z_hat().is_finite());
    }
}

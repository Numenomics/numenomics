//! Zero-cost compile-time normalization typestate ([`ExactNorm`] vs [`UpToConstant`]).
//!
//! Enforces at compile time that absolute marginal-likelihood (`log Z`) estimators only
//! accept targets whose normalizing constant has been proven exact — either structurally
//! via [`ExactNormalized`] or once at the runtime boundary via [`NormGuard::try_exact`] /
//! [`NormGuard::try_exact_oracle`] — at **0 bytes and 0 instructions** steady-state cost.
//!
//! # Compile-time invariants
//!
//! 1. **Sealed tag hierarchy**: [`NormTag`] is sealed; only [`ExactNorm`] and
//!    [`UpToConstant`] exist.
//! 2. **Unforgeable guard**: [`NormGuard`] stores private fields behind `#[repr(transparent)]`,
//!    so callers cannot construct `NormGuard<_, ExactNorm>` via struct literals.
//! 3. **Distinct evidence return types**: [`AbsoluteEvidence`] (`TaggedLogZ<ExactNorm>`) and
//!    [`RelativeLogZ`] (`TaggedLogZ<UpToConstant>`) are distinct zero-overhead types.

use core::fmt;
use core::marker::PhantomData;
use core::mem::size_of;
use std::sync::Arc;

use serde::Serialize;
use thiserror::Error;

use crate::oracle::{DensitySemantics, LocalOracle, NormalizationProvenance, OracleDescriptor};

pub(crate) mod sealed {
    /// Unnameable private token ensuring `mint_proof` can never be invoked outside
    /// `numenomics_core::norm`, even via a generic `N: NormTag` supertrait bound.
    #[derive(Clone, Copy, Debug)]
    pub struct ProofMintToken(pub(super) ());

    pub trait NormSealed {
        type Proof: Copy + core::fmt::Debug + Send + Sync + 'static;
        fn mint_proof(_token: ProofMintToken) -> Self::Proof;
    }

    pub trait ExactNormalizedSealed {}
}

/// Unforgeable zero-sized proof witness minted exclusively from a validated
/// [`NormGuard<'_, T, ExactNorm>`].
///
/// Cannot be constructed directly via tuple-struct syntax:
///
/// ```compile_fail,E0423
/// use numenomics_core::oracle::ExactProof;
///
/// // Compile error: tuple struct `ExactProof` has private fields.
/// let _forged = ExactProof(());
/// ```
///
/// Nor can generic code mint `N::Proof` through the [`NormTag`] supertrait without holding a
/// validated [`NormGuard`]:
///
/// ```compile_fail,E0061
/// use numenomics_core::oracle::{ExactNorm, ExactProof, NormTag};
///
/// fn forge<N: NormTag>() -> N::Proof {
///     // Compile error: `mint_proof` requires a module-private token unconstructible outside `norm`.
///     N::mint_proof()
/// }
///
/// let _forged: ExactProof = forge::<ExactNorm>();
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ExactProof(());

/// Sealed zero-sized type marker trait distinguishing compile-time exact-normalized
/// targets ([`ExactNorm`]) from targets known only up to an additive log-constant
/// ([`UpToConstant`]).
///
/// External crates cannot implement `NormTag`:
///
/// ```compile_fail,E0277
/// use numenomics_core::oracle::NormTag;
///
/// #[derive(Clone, Copy)]
/// struct ForgedExact;
///
/// impl NormTag for ForgedExact {
///     const IS_EXACT: bool = true;
/// }
/// ```
pub trait NormTag: sealed::NormSealed + Copy + Send + Sync + 'static {
    /// Compile-time constant: `true` iff this tag is [`ExactNorm`].
    const IS_EXACT: bool;
}

/// Zero-sized typestate marker certifying exact target normalization
/// (`NormalizationProvenance::Exact`).
///
/// Unlocks compile-time absolute evidence (`log Z`) estimation paths.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ExactNorm;

impl sealed::NormSealed for ExactNorm {
    type Proof = ExactProof;

    #[inline]
    fn mint_proof(_token: sealed::ProofMintToken) -> Self::Proof {
        ExactProof(())
    }
}

impl NormTag for ExactNorm {
    const IS_EXACT: bool = true;
}

/// Zero-sized typestate marker for targets known only up to an additive log-constant
/// (`Unnormalized`, `KnownRelative`, or `Unknown`).
///
/// Compatible with MCMC sampling and relative `log Z` estimation, but rejected at
/// compile time by [`ExactNorm`]-bounded absolute evidence APIs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct UpToConstant;

impl sealed::NormSealed for UpToConstant {
    type Proof = ();

    #[inline]
    fn mint_proof(_token: sealed::ProofMintToken) -> Self::Proof {}
}

impl NormTag for UpToConstant {
    const IS_EXACT: bool = false;
}

/// Error returned when a runtime normalization boundary check rejects a target that
/// does not prove [`NormalizationProvenance::Exact`].
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum NormalizationError {
    /// Target reported a non-exact normalization provenance (`Unnormalized`,
    /// `KnownRelative`, or `Unknown`).
    #[error("exact normalization required, but target reported {actual:?}")]
    NotExact {
        /// Actual provenance reported by the target.
        actual: NormalizationProvenance,
    },
    /// Oracle has no density semantics (e.g. `OracleKind::SimulatorOnly`).
    #[error("exact normalization required, but oracle has no density semantics")]
    NoDensitySemantics,
}

/// Density target or oracle that reports its runtime [`NormalizationProvenance`].
pub trait HasNormalization {
    /// Report the epistemic normalization provenance of this target.
    fn normalization_provenance(&self) -> NormalizationProvenance;
}

impl<T: HasNormalization + ?Sized> HasNormalization for &T {
    #[inline]
    fn normalization_provenance(&self) -> NormalizationProvenance {
        (**self).normalization_provenance()
    }
}

impl<T: HasNormalization + ?Sized> HasNormalization for Arc<T> {
    #[inline]
    fn normalization_provenance(&self) -> NormalizationProvenance {
        (**self).normalization_provenance()
    }
}

impl<T: HasNormalization + ?Sized> HasNormalization for Box<T> {
    #[inline]
    fn normalization_provenance(&self) -> NormalizationProvenance {
        (**self).normalization_provenance()
    }
}

impl HasNormalization for DensitySemantics {
    #[inline]
    fn normalization_provenance(&self) -> NormalizationProvenance {
        self.normalization.clone()
    }
}

impl HasNormalization for OracleDescriptor {
    #[inline]
    fn normalization_provenance(&self) -> NormalizationProvenance {
        self.kind
            .density_semantics()
            .map_or(NormalizationProvenance::Unknown, |sem| {
                sem.normalization.clone()
            })
    }
}

/// Sealed compile-time marker trait for audited targets inside `numenomics-core` whose
/// log-density is structurally guaranteed to include all normalizing constants
/// (`NormalizationProvenance::Exact`).
///
/// Unlocks the infallible, zero-cost [`NormGuard::from_exact`] constructor without any
/// runtime provenance check. External crates cannot implement `ExactNormalized` (and must
/// instead validate once at the boundary via [`HasNormalization`] + [`NormGuard::try_exact`]):
///
/// ```compile_fail,E0277
/// use numenomics_core::oracle::{ExactNormalized, HasNormalization, NormalizationProvenance};
///
/// struct DummyTarget;
///
/// impl HasNormalization for DummyTarget {
///     fn normalization_provenance(&self) -> NormalizationProvenance {
///         NormalizationProvenance::Unknown
///     }
/// }
///
/// // Compile error: `ExactNormalized` is sealed and cannot be implemented outside `numenomics-core`.
/// impl ExactNormalized for DummyTarget {}
/// ```
///
/// Unnormalized built-in targets such as [`crate::golden::Rosenbrock2D`] intentionally do
/// **not** implement this trait:
///
/// ```compile_fail,E0277
/// use numenomics_core::golden::Rosenbrock2D;
/// use numenomics_core::oracle::{ExactNorm, NormGuard};
///
/// let target = Rosenbrock2D::default();
/// // Compile error: `Rosenbrock2D` is unnormalized and does not implement `ExactNormalized`.
/// let _guard: NormGuard<'_, _, ExactNorm> = NormGuard::from_exact(&target);
/// ```
pub trait ExactNormalized: HasNormalization + sealed::ExactNormalizedSealed {}

impl<T: ExactNormalized + ?Sized> sealed::ExactNormalizedSealed for &T {}
impl<T: ExactNormalized + ?Sized> ExactNormalized for &T {}
impl<T: ExactNormalized + ?Sized> sealed::ExactNormalizedSealed for Arc<T> {}
impl<T: ExactNormalized + ?Sized> ExactNormalized for Arc<T> {}
impl<T: ExactNormalized + ?Sized> sealed::ExactNormalizedSealed for Box<T> {}
impl<T: ExactNormalized + ?Sized> ExactNormalized for Box<T> {}

/// Zero-cost typestate wrapper pairing a borrowed target `&'a T` with a compile-time
/// normalization tag `N: NormTag` ([`ExactNorm`] or [`UpToConstant`]).
///
/// Layout is guaranteed identical to `&'a T` (`#[repr(transparent)]` + `PhantomData<N>`),
/// adding 0 bytes and 0 instructions on the hot evaluation path. Fields are private so
/// `NormGuard<_, ExactNorm>` can never be forged via struct literals:
///
/// ```compile_fail,E0451
/// use core::marker::PhantomData;
/// use numenomics_core::oracle::{ExactNorm, NormGuard};
///
/// let unit = ();
/// // Compile error: fields `target` and `_tag` of `NormGuard` are private.
/// let _forged = NormGuard {
///     target: &unit,
///     _tag: PhantomData::<ExactNorm>,
/// };
/// ```
///
/// Raw provenance injection is also forbidden from outside `numenomics-core`:
///
/// ```compile_fail,E0624
/// use numenomics_core::oracle::{ExactNorm, NormGuard, NormalizationProvenance};
///
/// let unit = ();
/// // Compile error: `try_exact_from_provenance` is private and cannot be called externally.
/// let _forged = NormGuard::<_, ExactNorm>::try_exact_from_provenance(
///     &unit,
///     NormalizationProvenance::Exact,
/// );
/// ```
#[repr(transparent)]
pub struct NormGuard<'a, T: ?Sized, N: NormTag = UpToConstant> {
    target: &'a T,
    _tag: PhantomData<N>,
}

impl<T: ?Sized, N: NormTag> Clone for NormGuard<'_, T, N> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: ?Sized, N: NormTag> Copy for NormGuard<'_, T, N> {}

impl<T: ?Sized, N: NormTag> fmt::Debug for NormGuard<'_, T, N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NormGuard")
            .field("target_type", &core::any::type_name::<T>())
            .field("is_exact", &N::IS_EXACT)
            .finish()
    }
}

impl<T: HasNormalization + ?Sized> sealed::ExactNormalizedSealed for NormGuard<'_, T, ExactNorm> {}
impl<T: HasNormalization + ?Sized> ExactNormalized for NormGuard<'_, T, ExactNorm> {}

impl<T: HasNormalization + ?Sized, N: NormTag> HasNormalization for NormGuard<'_, T, N> {
    #[inline]
    fn normalization_provenance(&self) -> NormalizationProvenance {
        if N::IS_EXACT {
            NormalizationProvenance::Exact
        } else {
            self.target.normalization_provenance()
        }
    }
}

impl<'a, T: ?Sized, N: NormTag> NormGuard<'a, T, N> {
    /// Borrow the underlying target reference.
    #[inline]
    #[must_use]
    pub const fn inner(&self) -> &'a T {
        self.target
    }

    /// Compile-time constant indicating whether this guard carries [`ExactNorm`].
    #[inline]
    #[must_use]
    pub const fn is_exact(&self) -> bool {
        N::IS_EXACT
    }

    /// Mint the zero-sized proof token corresponding to this guard's normalization tag.
    #[inline]
    #[must_use]
    pub fn proof(&self) -> N::Proof {
        N::mint_proof(sealed::ProofMintToken(()))
    }

    /// Soundly weaken any normalization proof to [`UpToConstant`] (zero cost).
    #[inline]
    #[must_use]
    pub const fn into_up_to_constant(self) -> NormGuard<'a, T, UpToConstant> {
        NormGuard {
            target: self.target,
            _tag: PhantomData,
        }
    }
}

impl<'a, T: ?Sized> NormGuard<'a, T, UpToConstant> {
    /// Wrap any target reference as [`UpToConstant`] (infallible, zero cost).
    #[inline]
    #[must_use]
    pub const fn up_to_constant(target: &'a T) -> Self {
        Self {
            target,
            _tag: PhantomData,
        }
    }
}

impl<'a, T: ?Sized> NormGuard<'a, T, ExactNorm> {
    /// Validate `target.normalization_provenance() == NormalizationProvenance::Exact` ONCE
    /// at the runtime boundary and lift `&'a T` into a zero-cost compile-time [`ExactNorm`]
    /// proof.
    ///
    /// Fails closed for [`NormalizationProvenance::Unnormalized`],
    /// [`NormalizationProvenance::KnownRelative`], and [`NormalizationProvenance::Unknown`].
    ///
    /// # Errors
    /// Returns [`NormalizationError::NotExact`] if `target` does not report
    /// [`NormalizationProvenance::Exact`].
    #[inline]
    pub fn try_exact(target: &'a T) -> Result<Self, NormalizationError>
    where
        T: HasNormalization,
    {
        Self::try_exact_from_provenance(target, target.normalization_provenance())
    }

    /// Validate a [`LocalOracle`]'s descriptor once at the runtime boundary and lift
    /// `&'a T` into a zero-cost compile-time [`ExactNorm`] proof.
    ///
    /// Fails closed for pure simulators (`OracleKind::SimulatorOnly`) and for any density
    /// oracle whose normalization provenance is not [`NormalizationProvenance::Exact`].
    ///
    /// # Errors
    /// Returns [`NormalizationError::NoDensitySemantics`] if the oracle has no density
    /// semantics, or [`NormalizationError::NotExact`] if its normalization is not exact.
    #[inline]
    pub fn try_exact_oracle(oracle: &'a T) -> Result<Self, NormalizationError>
    where
        T: LocalOracle,
    {
        let desc = oracle.descriptor();
        match desc.kind.density_semantics() {
            Some(sem) => Self::try_exact_from_provenance(oracle, sem.normalization.clone()),
            None => Err(NormalizationError::NoDensitySemantics),
        }
    }

    /// Module-private constructor checking an explicit [`NormalizationProvenance`] obtained
    /// strictly from `target` itself (via [`HasNormalization`] or [`LocalOracle`]).
    #[inline]
    fn try_exact_from_provenance(
        target: &'a T,
        provenance: NormalizationProvenance,
    ) -> Result<Self, NormalizationError> {
        match provenance {
            NormalizationProvenance::Exact => Ok(Self {
                target,
                _tag: PhantomData,
            }),
            actual => Err(NormalizationError::NotExact { actual }),
        }
    }

    /// Infallible zero-cost constructor for compile-time-proven [`ExactNormalized`] targets.
    #[inline]
    #[must_use]
    pub const fn from_exact(target: &'a T) -> Self
    where
        T: ExactNormalized,
    {
        Self {
            target,
            _tag: PhantomData,
        }
    }
}

/// Log-integral estimate tagged with its compile-time normalization typestate `N: NormTag`.
///
/// [`AbsoluteEvidence`] (`TaggedLogZ<ExactNorm>`) and [`RelativeLogZ`]
/// (`TaggedLogZ<UpToConstant>`) are distinct types at compile time so callers cannot
/// accidentally pass a relative log-integral where absolute marginal evidence is required:
///
/// ```compile_fail,E0308
/// use numenomics_core::oracle::{AbsoluteEvidence, RelativeLogZ};
///
/// fn require_absolute(_ev: AbsoluteEvidence) {}
///
/// let rel = RelativeLogZ::new(-3.2, 0.05);
/// // Compile error: expected `TaggedLogZ<ExactNorm>`, found `TaggedLogZ<UpToConstant>`.
/// require_absolute(rel);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct TaggedLogZ<N: NormTag> {
    log_z_hat: f64,
    mcse: f64,
    #[serde(skip)]
    _tag: PhantomData<N>,
}

/// Absolute log marginal likelihood `log Z` structurally proven under [`ExactNorm`].
pub type AbsoluteEvidence = TaggedLogZ<ExactNorm>;

/// Relative (up-to-additive-constant) log-integral estimate under [`UpToConstant`].
pub type RelativeLogZ = TaggedLogZ<UpToConstant>;

impl<N: NormTag> TaggedLogZ<N> {
    /// Point estimate of `log Z`.
    #[inline]
    #[must_use]
    pub const fn log_z_hat(self) -> f64 {
        self.log_z_hat
    }

    /// Monte Carlo standard error of `log_z_hat`.
    #[inline]
    #[must_use]
    pub const fn mcse(self) -> f64 {
        self.mcse
    }

    /// Compile-time constant: `true` for [`AbsoluteEvidence`], `false` for [`RelativeLogZ`].
    #[inline]
    #[must_use]
    pub const fn is_exact(self) -> bool {
        N::IS_EXACT
    }

    /// Soundly weaken to a [`RelativeLogZ`] (never the reverse).
    #[inline]
    #[must_use]
    pub const fn into_relative(self) -> RelativeLogZ {
        TaggedLogZ {
            log_z_hat: self.log_z_hat,
            mcse: self.mcse,
            _tag: PhantomData,
        }
    }
}

impl AbsoluteEvidence {
    /// Construct an [`AbsoluteEvidence`] backed by a zero-sized [`ExactProof`] witness.
    #[inline]
    #[must_use]
    pub const fn from_proof(_proof: ExactProof, log_z_hat: f64, mcse: f64) -> Self {
        Self {
            log_z_hat,
            mcse,
            _tag: PhantomData,
        }
    }

    /// Construct an [`AbsoluteEvidence`] backed by a compile-time [`ExactNorm`] guard witness.
    #[inline]
    #[must_use]
    pub const fn from_exact_guard<T: ?Sized>(
        _proof: NormGuard<'_, T, ExactNorm>,
        log_z_hat: f64,
        mcse: f64,
    ) -> Self {
        Self {
            log_z_hat,
            mcse,
            _tag: PhantomData,
        }
    }

    /// Construct an [`AbsoluteEvidence`] backed by a compile-time [`ExactNormalized`] target.
    #[inline]
    #[must_use]
    pub const fn from_exact_target<T: ExactNormalized + ?Sized>(
        _target: &T,
        log_z_hat: f64,
        mcse: f64,
    ) -> Self {
        Self {
            log_z_hat,
            mcse,
            _tag: PhantomData,
        }
    }
}

impl RelativeLogZ {
    /// Construct a relative (up-to-constant) log-integral estimate.
    #[inline]
    #[must_use]
    pub const fn new(log_z_hat: f64, mcse: f64) -> Self {
        Self {
            log_z_hat,
            mcse,
            _tag: PhantomData,
        }
    }
}

// Compile-time zero-overhead layout assertions (0 extra bytes for sized refs, slices, trait objects,
// and tagged evidence wrappers).
const _: () = {
    assert!(size_of::<ExactNorm>() == 0);
    assert!(size_of::<UpToConstant>() == 0);
    assert!(size_of::<ExactProof>() == 0);
    assert!(size_of::<NormGuard<'_, (), ExactNorm>>() == size_of::<&()>());
    assert!(size_of::<NormGuard<'_, (), UpToConstant>>() == size_of::<&()>());
    assert!(size_of::<NormGuard<'_, [f64], ExactNorm>>() == size_of::<&[f64]>());
    assert!(size_of::<NormGuard<'_, [f64], UpToConstant>>() == size_of::<&[f64]>());
    assert!(
        size_of::<NormGuard<'_, dyn HasNormalization, ExactNorm>>()
            == size_of::<&dyn HasNormalization>()
    );
    assert!(
        size_of::<NormGuard<'_, dyn HasNormalization, UpToConstant>>()
            == size_of::<&dyn HasNormalization>()
    );
    assert!(size_of::<AbsoluteEvidence>() == 2 * size_of::<f64>());
    assert!(size_of::<RelativeLogZ>() == 2 * size_of::<f64>());
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::golden::{NealsFunnel, Rosenbrock2D, StandardNormal};
    use crate::oracle::{CapabilitySet, ExecutionAffinity, OracleKind, SimulatorSemantics};

    struct DummySimulator;

    impl LocalOracle for DummySimulator {
        fn descriptor(&self) -> OracleDescriptor {
            OracleDescriptor {
                name: "DummySim".to_owned(),
                dim: 2,
                kind: OracleKind::SimulatorOnly(SimulatorSemantics {
                    param_dim: 2,
                    data_dim: 2,
                    supports_conditioning: false,
                }),
                affinity: ExecutionAffinity::ConcurrentWorkers,
                capabilities: CapabilitySet::SIMULATOR,
                grad_source: None,
                hessian_source: None,
                param_names: Vec::new(),
            }
        }
    }

    struct StubTarget(NormalizationProvenance);

    impl HasNormalization for StubTarget {
        fn normalization_provenance(&self) -> NormalizationProvenance {
            self.0.clone()
        }
    }

    #[test]
    fn norm_guard_zero_cost_layout_and_exact_vs_up_to_constant() {
        const {
            assert!(size_of::<NormGuard<'_, (), ExactNorm>>() == size_of::<&()>());
            assert!(size_of::<NormGuard<'_, (), UpToConstant>>() == size_of::<&()>());
            assert!(
                size_of::<NormGuard<'_, dyn HasNormalization, ExactNorm>>()
                    == size_of::<&dyn HasNormalization>()
            );
        }

        let normal = StandardNormal::new(3);
        let exact_infallible = NormGuard::from_exact(&normal);
        assert!(exact_infallible.is_exact());
        assert_eq!(exact_infallible.inner().dim, 3);
        assert_eq!(
            exact_infallible.normalization_provenance(),
            NormalizationProvenance::Exact
        );

        let exact_runtime = NormGuard::<_, ExactNorm>::try_exact(&normal).expect("exact normal");
        assert!(exact_runtime.is_exact());
        let exact_oracle =
            NormGuard::<_, ExactNorm>::try_exact_oracle(&normal).expect("exact oracle");
        assert!(exact_oracle.is_exact());

        let funnel = NealsFunnel::new(5).expect("valid funnel");
        let funnel_guard = NormGuard::from_exact(&funnel);
        assert!(funnel_guard.is_exact());

        // Weakening ExactNorm -> UpToConstant is always allowed and zero-cost.
        let weakened: NormGuard<'_, StandardNormal, UpToConstant> =
            exact_infallible.into_up_to_constant();
        assert!(!weakened.is_exact());

        let ev = AbsoluteEvidence::from_exact_guard(exact_runtime, -1.5, 0.01);
        assert!(ev.is_exact());
        assert!((ev.log_z_hat() - (-1.5)).abs() < 1e-12);
        assert!((ev.mcse() - 0.01).abs() < 1e-12);
        let rel = ev.into_relative();
        assert!(!rel.is_exact());
        assert!((rel.log_z_hat() - (-1.5)).abs() < 1e-12);
    }

    #[test]
    fn try_exact_rejects_unnormalized_known_relative_unknown_and_simulator() {
        let rosenbrock = Rosenbrock2D::default();
        assert_eq!(
            NormGuard::<_, ExactNorm>::try_exact(&rosenbrock).unwrap_err(),
            NormalizationError::NotExact {
                actual: NormalizationProvenance::Unnormalized,
            }
        );
        assert_eq!(
            NormGuard::<_, ExactNorm>::try_exact_oracle(&rosenbrock).unwrap_err(),
            NormalizationError::NotExact {
                actual: NormalizationProvenance::Unnormalized,
            }
        );
        let rel_guard = NormGuard::<_, UpToConstant>::up_to_constant(&rosenbrock);
        assert!(!rel_guard.is_exact());

        let known_rel = StubTarget(NormalizationProvenance::KnownRelative {
            ref_id: "m0".to_owned(),
        });
        assert_eq!(
            NormGuard::<_, ExactNorm>::try_exact(&known_rel).unwrap_err(),
            NormalizationError::NotExact {
                actual: NormalizationProvenance::KnownRelative {
                    ref_id: "m0".to_owned(),
                },
            }
        );

        let unknown = StubTarget(NormalizationProvenance::Unknown);
        assert_eq!(
            NormGuard::<_, ExactNorm>::try_exact(&unknown).unwrap_err(),
            NormalizationError::NotExact {
                actual: NormalizationProvenance::Unknown,
            }
        );

        let sim = DummySimulator;
        assert_eq!(
            NormGuard::<_, ExactNorm>::try_exact_oracle(&sim).unwrap_err(),
            NormalizationError::NoDensitySemantics
        );
    }
}

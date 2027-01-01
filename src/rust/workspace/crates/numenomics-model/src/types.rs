//! Core type system for `ModelGraph` v2: typed dimensions, stages, supports, and IDs.

use crate::hash::CanonicalEncoder;
use crate::span::SourceSpan;
use serde::{Deserialize, Serialize};
use std::fmt;

/// Unique identity of a named dimension within a [`crate::Model`].
///
/// Broadcasting is strictly by `DimId` identity, never axis position or equal length.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct DimId(pub u32);

/// Unique identity of a variable declaration within a [`crate::Model`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct VarId(pub u32);

/// Unique identity of an expression node in an [`crate::ExprStore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ExprId(pub u32);

/// Unique identity of a factor within a [`crate::Model`] or [`crate::Density`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct FactorId(pub u32);

/// Identifier of a registered primitive kernel callable via [`crate::ExprKind::Call`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct KernelId(pub String);

impl KernelId {
    /// Creates a new kernel identifier.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self(name.into())
    }
}

impl fmt::Display for KernelId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Evaluation stage lattice (`Static < Data < Param < Draw`).
///
/// `Draw` may use RNG (e.g. generated quantities / predictive checks); `Param` may not.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Stage {
    /// Compile-time constant.
    Static = 0,
    /// Known once data is bound; foldable before sampling.
    Data = 1,
    /// Depends on latent model parameters; evaluated inside density/gradient.
    Param = 2,
    /// Post-sampling draw stage (generated quantities, posterior predictive, RNG allowed).
    Draw = 3,
}

impl Stage {
    /// Least upper bound (join) of two stages in the lattice.
    #[must_use]
    pub const fn join(self, other: Self) -> Self {
        if (self as u8) >= (other as u8) {
            self
        } else {
            other
        }
    }

    pub(crate) fn encode_canonical(self, enc: &mut CanonicalEncoder) {
        enc.write_tag(self as u8);
    }
}

/// Scalar element type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Dtype {
    /// Real number (`f64` in numeric evaluation).
    Real,
    /// Signed integer.
    Int,
    /// Boolean truth value.
    Bool,
    /// Validated 0-based index into a specific named dimension `DimId`.
    Index(DimId),
}

impl Dtype {
    pub(crate) fn encode_canonical(self, enc: &mut CanonicalEncoder) {
        match self {
            Self::Real => enc.write_tag(0),
            Self::Int => enc.write_tag(1),
            Self::Bool => enc.write_tag(2),
            Self::Index(dim) => {
                enc.write_tag(3);
                enc.write_u32(dim.0);
            }
        }
    }
}

/// Dimension extent: either statically fixed or dynamically bound at data load.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Size {
    /// Fixed compile-time size.
    Static(usize),
    /// Named size supplied when data is bound (defaults to the dimension's name).
    Dynamic(String),
}

impl Size {
    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        match self {
            Self::Static(n) => {
                enc.write_tag(0);
                enc.write_usize(*n);
            }
            Self::Dynamic(name) => {
                enc.write_tag(1);
                enc.write_str(name);
            }
        }
    }
}

/// Typed index map relating a child dimension to a parent dimension.
///
/// Bounds are validated once at data load.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct IndexMap {
    /// Source (child) dimension.
    pub domain: DimId,
    /// Target (parent) dimension.
    pub codomain: DimId,
    /// Data variable holding the validated `Index(codomain)` array over `[domain]`.
    pub var: VarId,
}

impl IndexMap {
    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_u32(self.domain.0);
        enc.write_u32(self.codomain.0);
        enc.write_u32(self.var.0);
    }
}

/// Structural kind of a named dimension.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DimKind {
    /// Unordered set: index values are unreadable, granting permutation symmetry by typing.
    Set,
    /// Ordered sequence `0..N-1`: supports `Scan`, lag indexing, HMMs, and state-space models.
    Seq,
    /// Hierarchical nesting into a parent dimension via a typed [`IndexMap`].
    Nested {
        /// Parent dimension.
        parent: DimId,
        /// Index map assigning each child element to a parent element.
        map: IndexMap,
    },
}

impl DimKind {
    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        match self {
            Self::Set => enc.write_tag(0),
            Self::Seq => enc.write_tag(1),
            Self::Nested { parent, map } => {
                enc.write_tag(2);
                enc.write_u32(parent.0);
                map.encode_canonical(enc);
            }
        }
    }
}

/// Declaration of a named dimension in a [`crate::Model`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Dim {
    /// Unique identifier within the model.
    pub id: DimId,
    /// Human-readable dimension name.
    pub name: String,
    /// Static or dynamic extent.
    pub size: Size,
    /// Structural kind (`Set`, `Seq`, or `Nested`).
    pub kind: DimKind,
    /// Source span of the dimension declaration.
    pub span: SourceSpan,
}

impl Dim {
    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_u32(self.id.0);
        enc.write_str(&self.name);
        self.size.encode_canonical(enc);
        self.kind.encode_canonical(enc);
    }
}

/// First-class support constraint on a variable or value.
///
/// Bounds are arbitrary IR expressions (`ExprId`) so parameter-dependent bounds
/// are first-class from Day 1 (checked for acyclicity during validation).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Support {
    /// Unconstrained real space `(-∞, +∞)`.
    Real,
    /// Strictly bounded below: `(lo, +∞)`.
    Lower(ExprId),
    /// Strictly bounded above: `(-∞, hi)`.
    Upper(ExprId),
    /// Strictly bounded interval: `(lo, hi)`.
    Interval(ExprId, ExprId),
    /// Strictly increasing vector over `DimId`.
    Ordered(DimId),
    /// Strictly positive increasing vector over `DimId` (`0 < x_0 < x_1 < ...`).
    PositiveOrdered(DimId),
    /// Probability simplex over `DimId` (strictly positive entries summing to `1`).
    Simplex(DimId),
    /// Zero-sum constrained vector over `DimId`.
    ZeroSum(DimId),
    /// Cholesky factor of a correlation matrix over `DimId × DimId`.
    CholCorr(DimId),
    /// Lower-triangular Cholesky covariance factor over `(rows, cols)` with positive diagonal (`cols ≤ rows`).
    CholCov(DimId, DimId),
    /// Symmetric positive-definite matrix over `DimId × DimId`.
    Spd(DimId),
    /// Unit-length vector over `DimId` (`‖x‖₂ = 1`).
    UnitVector(DimId),
    /// Discrete finite latent support taking integer values `0..size(DimId)`.
    Finite(DimId),
}

impl Support {
    /// Collects any `ExprId` bounds referenced by this support.
    #[must_use]
    pub fn bound_exprs(&self) -> Vec<ExprId> {
        match *self {
            Self::Lower(e) | Self::Upper(e) => vec![e],
            Self::Interval(lo, hi) => vec![lo, hi],
            Self::Real
            | Self::Ordered(_)
            | Self::PositiveOrdered(_)
            | Self::Simplex(_)
            | Self::ZeroSum(_)
            | Self::CholCorr(_)
            | Self::CholCov(_, _)
            | Self::Spd(_)
            | Self::UnitVector(_)
            | Self::Finite(_) => Vec::new(),
        }
    }

    /// Returns `true` if this support represents a discrete finite latent.
    #[must_use]
    pub const fn is_finite(&self) -> bool {
        matches!(self, Self::Finite(_))
    }

    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        match *self {
            Self::Real => enc.write_tag(0),
            Self::Lower(e) => {
                enc.write_tag(1);
                enc.write_u32(e.0);
            }
            Self::Upper(e) => {
                enc.write_tag(2);
                enc.write_u32(e.0);
            }
            Self::Interval(lo, hi) => {
                enc.write_tag(3);
                enc.write_u32(lo.0);
                enc.write_u32(hi.0);
            }
            Self::Ordered(d) => {
                enc.write_tag(4);
                enc.write_u32(d.0);
            }
            Self::Simplex(d) => {
                enc.write_tag(5);
                enc.write_u32(d.0);
            }
            Self::ZeroSum(d) => {
                enc.write_tag(6);
                enc.write_u32(d.0);
            }
            Self::CholCorr(d) => {
                enc.write_tag(7);
                enc.write_u32(d.0);
            }
            Self::Spd(d) => {
                enc.write_tag(8);
                enc.write_u32(d.0);
            }
            Self::Finite(d) => {
                enc.write_tag(9);
                enc.write_u32(d.0);
            }
            Self::UnitVector(d) => {
                enc.write_tag(10);
                enc.write_u32(d.0);
            }
            Self::PositiveOrdered(d) => {
                enc.write_tag(11);
                enc.write_u32(d.0);
            }
            Self::CholCov(r, c) => {
                enc.write_tag(12);
                enc.write_u32(r.0);
                enc.write_u32(c.0);
            }
        }
    }
}

/// Complete static type of a variable or expression in `ModelGraph` v2.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Ty {
    /// Element data type.
    pub dtype: Dtype,
    /// Ordered list of named dimension axes (identity-checked, never positional).
    pub dims: Vec<DimId>,
    /// Mathematical support constraint.
    pub support: Support,
    /// Evaluation stage (`Static`, `Data`, `Param`, `Draw`).
    pub stage: Stage,
}

impl Ty {
    /// Convenience constructor for a scalar real type at a given stage.
    #[must_use]
    pub const fn scalar_real(stage: Stage) -> Self {
        Self {
            dtype: Dtype::Real,
            dims: Vec::new(),
            support: Support::Real,
            stage,
        }
    }

    /// Convenience constructor for a scalar integer type at a given stage.
    #[must_use]
    pub const fn scalar_int(stage: Stage) -> Self {
        Self {
            dtype: Dtype::Int,
            dims: Vec::new(),
            support: Support::Real,
            stage,
        }
    }

    /// Convenience constructor for a scalar boolean type at a given stage.
    #[must_use]
    pub const fn scalar_bool(stage: Stage) -> Self {
        Self {
            dtype: Dtype::Bool,
            dims: Vec::new(),
            support: Support::Real,
            stage,
        }
    }

    /// Returns `true` if this value is 0-dimensional (scalar).
    #[must_use]
    pub fn is_scalar(&self) -> bool {
        self.dims.is_empty()
    }

    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        self.dtype.encode_canonical(enc);
        enc.write_slice(&self.dims, |e, d| e.write_u32(d.0));
        self.support.encode_canonical(enc);
        self.stage.encode_canonical(enc);
    }
}

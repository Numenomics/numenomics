//! Level 1 (`Model`: immutable generative measure) and Level 2 (`Density<Frame>`: typed state-space measure).

use crate::expr::ExprStore;
use crate::factor::{BijectorTerm, Factor};
use crate::hash::{CanonicalEncoder, ContentHash};
use crate::span::SourceSpan;
use crate::types::{Dim, DimId, ExprId, FactorId, Ty, VarId};
use serde::{Deserialize, Serialize};
use std::marker::PhantomData;

/// Role of a declared variable inside a [`Model`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VarKind {
    /// External observed or covariate data bound before inference (`Stage::Data`).
    Data,
    /// Latent random variable (`Stage::Param`).
    Param,
    /// Deterministic derived quantity (`Stage::Static | Data | Param`).
    Deterministic,
    /// Internal loop/scan binder (e.g., `Scan` carry variable).
    Local,
}

impl VarKind {
    pub(crate) fn encode_canonical(self, enc: &mut CanonicalEncoder) {
        let tag: u8 = match self {
            Self::Data => 0,
            Self::Param => 1,
            Self::Deterministic => 2,
            Self::Local => 3,
        };
        enc.write_tag(tag);
    }
}

/// Variable declaration inside a [`Model`] or [`Density`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VarDecl {
    /// Unique variable identifier.
    pub id: VarId,
    /// User-facing name (with hygienic submodel prefix if instantiated from a submodel).
    pub name: String,
    /// Variable role.
    pub kind: VarKind,
    /// Static type (dtype, named dims, support, stage).
    pub ty: Ty,
    /// Defining expression for `Deterministic` variables (or `None` for `Data` / `Param` / `Local`).
    pub init: Option<ExprId>,
    /// Whether this variable is a model-local / internal binding (e.g., `.num` `let x = ...` or a
    /// Stan `model {}` / `transformed data` local) that participates in density evaluation and
    /// compiler passes, but is excluded from public posterior draws and summaries.
    #[serde(default)]
    pub internal: bool,
    /// Source provenance span.
    pub span: SourceSpan,
}

impl VarDecl {
    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_u32(self.id.0);
        enc.write_str(&self.name);
        self.kind.encode_canonical(enc);
        self.ty.encode_canonical(enc);
        enc.write_bool(self.init.is_some());
        if let Some(expr) = self.init {
            enc.write_u32(expr.0);
        }
        enc.write_bool(self.internal);
    }
}

/// Post-sampling emitted quantity (`emit name = expr`, always `Stage::Draw` consumer).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmitDecl {
    /// Output variable name in reconstructed draws.
    pub name: String,
    /// Expression evaluated on reconstructed constrained draws.
    pub expr: ExprId,
    /// Static type of the emitted value.
    pub ty: Ty,
    /// Source provenance span.
    pub span: SourceSpan,
}

impl EmitDecl {
    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_str(&self.name);
        enc.write_u32(self.expr.0);
        self.ty.encode_canonical(enc);
    }
}

/// User-defined symbolic ODE right-hand side `dy/dt = rhs(t, y)` stored on [`Model`].
///
/// Referenced via [`crate::ExprKind::Call`] with kernel name
/// `"ode_rk45.user:<id>"` (explicit DOPRI5) or `"ode_bdf.user:<id>"` (stiff TR-BDF2).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UserOdeDef {
    /// Unique identifier within the owning [`Model`].
    pub id: u32,
    /// Local variable bound to the current scalar time `t`.
    pub time_var: VarId,
    /// Local variable bound to the current state vector `y: real[state_dim]`.
    pub state_var: VarId,
    /// Named state dimension matching `y0` and the returned `dy/dt` vector.
    pub state_dim: DimId,
    /// Symbolic RHS expression producing `real[state_dim]`.
    pub rhs: ExprId,
    /// `true` for stiff implicit TR-BDF2 (`ode_bdf`), `false` for explicit DOPRI5 (`ode_rk45`).
    pub stiff: bool,
    /// Source provenance span.
    pub span: SourceSpan,
}

impl UserOdeDef {
    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_u32(self.id);
        enc.write_u32(self.time_var.0);
        enc.write_u32(self.state_var.0);
        enc.write_u32(self.state_dim.0);
        enc.write_u32(self.rhs.0);
        enc.write_bool(self.stiff);
    }
}

/// User-defined symbolic nonlinear algebraic residual `F(y, theta) = 0` stored on [`Model`].
///
/// Referenced via [`crate::ExprKind::Call`] with kernel name `"algebra_solver.user:<id>"`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UserAlgebraDef {
    /// Unique identifier within the owning [`Model`].
    pub id: u32,
    /// Local variable bound to the unknown state vector `y: real[state_dim]`.
    pub state_var: VarId,
    /// Named unknown dimension matching `y_guess` and the returned residual `F(y)`.
    pub state_dim: DimId,
    /// Symbolic residual expression producing `real[state_dim]`.
    pub residual: ExprId,
    /// Source provenance span.
    pub span: SourceSpan,
}

impl UserAlgebraDef {
    pub(crate) fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_u32(self.id);
        enc.write_u32(self.state_var.0);
        enc.write_u32(self.state_dim.0);
        enc.write_u32(self.residual.0);
    }
}

/// Level 1 IR: immutable generative probabilistic model.
///
/// `Model` is never mutated by optimization passes. Prior/posterior predictive
/// checks, generated quantities (`emits`), pointwise log-likelihoods (`loo`),
/// and the zero-shared-kernel Reference Interpreter always compile directly from `Model`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Model {
    /// Model name.
    pub name: String,
    /// Optional owning module path.
    pub module: Option<String>,
    /// Declared named dimensions (`Set`, `Seq`, `Nested`).
    pub dims: Vec<Dim>,
    /// Declared data, parameter, deterministic, and local variables.
    pub vars: Vec<VarDecl>,
    /// Expression DAG arena.
    pub exprs: ExprStore,
    /// Generative and observational factors (`Dist`, `LogQuad`, `Table`, `Potential`).
    pub factors: Vec<Factor>,
    /// Emitted generated quantities.
    pub emits: Vec<EmitDecl>,
    /// User-defined symbolic ODE right-hand sides referenced via `ode_*.user:<id>` calls.
    #[serde(default)]
    pub user_odes: Vec<UserOdeDef>,
    /// User-defined symbolic algebraic systems referenced via `algebra_solver.user:<id>` calls.
    #[serde(default)]
    pub user_algebras: Vec<UserAlgebraDef>,
    /// Source span of the model definition.
    pub span: SourceSpan,
}

impl Model {
    /// Creates an empty [`Model`] shell ready for construction.
    #[must_use]
    pub fn new(name: impl Into<String>, module: Option<String>, span: SourceSpan) -> Self {
        Self {
            name: name.into(),
            module,
            dims: Vec::new(),
            vars: Vec::new(),
            exprs: ExprStore::new(),
            factors: Vec::new(),
            emits: Vec::new(),
            user_odes: Vec::new(),
            user_algebras: Vec::new(),
            span,
        }
    }

    /// Looks up a dimension declaration by [`DimId`].
    #[must_use]
    pub fn dim(&self, id: DimId) -> Option<&Dim> {
        self.dims.get(id.0 as usize)
    }

    /// Looks up a variable declaration by [`VarId`].
    #[must_use]
    pub fn var(&self, id: VarId) -> Option<&VarDecl> {
        self.vars.get(id.0 as usize)
    }

    /// Looks up a variable declaration by name.
    #[must_use]
    pub fn var_by_name(&self, name: &str) -> Option<&VarDecl> {
        self.vars.iter().find(|v| v.name == name)
    }

    /// Looks up a dimension declaration by name.
    #[must_use]
    pub fn dim_by_name(&self, name: &str) -> Option<&Dim> {
        self.dims.iter().find(|d| d.name == name)
    }

    /// Looks up a factor by [`FactorId`].
    #[must_use]
    pub fn factor(&self, id: FactorId) -> Option<&Factor> {
        self.factors.get(id.0 as usize)
    }

    /// Appends a dimension and returns its [`DimId`].
    #[allow(clippy::cast_possible_truncation)]
    pub fn add_dim(
        &mut self,
        name: impl Into<String>,
        size: crate::types::Size,
        kind: crate::types::DimKind,
        span: SourceSpan,
    ) -> DimId {
        let id = DimId(self.dims.len() as u32);
        self.dims.push(Dim {
            id,
            name: name.into(),
            size,
            kind,
            span,
        });
        id
    }

    /// Appends a public variable declaration (`internal = false`) and returns its [`VarId`].
    #[allow(clippy::cast_possible_truncation)]
    pub fn add_var(
        &mut self,
        name: impl Into<String>,
        kind: VarKind,
        ty: Ty,
        init: Option<ExprId>,
        span: SourceSpan,
    ) -> VarId {
        self.add_var_with_internal(name, kind, ty, init, false, span)
    }

    /// Appends a variable declaration with explicit `internal` visibility and returns its [`VarId`].
    #[allow(clippy::cast_possible_truncation)]
    pub fn add_var_with_internal(
        &mut self,
        name: impl Into<String>,
        kind: VarKind,
        ty: Ty,
        init: Option<ExprId>,
        internal: bool,
        span: SourceSpan,
    ) -> VarId {
        let id = VarId(self.vars.len() as u32);
        self.vars.push(VarDecl {
            id,
            name: name.into(),
            kind,
            ty,
            init,
            internal,
            span,
        });
        id
    }

    /// Appends a factor and returns its [`FactorId`].
    #[allow(clippy::cast_possible_truncation)]
    pub fn add_factor(
        &mut self,
        plates: Vec<DimId>,
        kind: crate::factor::FactorKind,
        span: SourceSpan,
    ) -> FactorId {
        self.add_factor_with_modifier(plates, kind, None, span)
    }

    /// Appends a factor with an optional [`crate::factor::DistModifier`] and returns its [`FactorId`].
    #[allow(clippy::cast_possible_truncation)]
    pub fn add_factor_with_modifier(
        &mut self,
        plates: Vec<DimId>,
        kind: crate::factor::FactorKind,
        modifier: Option<crate::factor::DistModifier>,
        span: SourceSpan,
    ) -> FactorId {
        let id = FactorId(self.factors.len() as u32);
        self.factors.push(Factor {
            id,
            plates,
            kind,
            modifier,
            span,
        });
        id
    }

    /// Appends an emitted generated quantity.
    pub fn add_emit(&mut self, name: impl Into<String>, expr: ExprId, ty: Ty, span: SourceSpan) {
        self.emits.push(EmitDecl {
            name: name.into(),
            expr,
            ty,
            span,
        });
    }

    /// Looks up a user-defined symbolic ODE definition by identifier.
    #[must_use]
    pub fn user_ode(&self, id: u32) -> Option<&UserOdeDef> {
        self.user_odes.iter().find(|ode| ode.id == id)
    }

    /// Appends a user-defined symbolic ODE definition and returns its unique `id`.
    #[allow(clippy::cast_possible_truncation)]
    pub fn add_user_ode(
        &mut self,
        time_var: VarId,
        state_var: VarId,
        state_dim: DimId,
        rhs: ExprId,
        stiff: bool,
        span: SourceSpan,
    ) -> u32 {
        let id = self.user_odes.len() as u32;
        self.user_odes.push(UserOdeDef {
            id,
            time_var,
            state_var,
            state_dim,
            rhs,
            stiff,
            span,
        });
        id
    }

    /// Looks up a user-defined symbolic algebraic system definition by identifier.
    #[must_use]
    pub fn user_algebra(&self, id: u32) -> Option<&UserAlgebraDef> {
        self.user_algebras.iter().find(|alg| alg.id == id)
    }

    /// Appends a user-defined symbolic algebraic system definition and returns its unique `id`.
    #[allow(clippy::cast_possible_truncation)]
    pub fn add_user_algebra(
        &mut self,
        state_var: VarId,
        state_dim: DimId,
        residual: ExprId,
        span: SourceSpan,
    ) -> u32 {
        let id = self.user_algebras.len() as u32;
        self.user_algebras.push(UserAlgebraDef {
            id,
            state_var,
            state_dim,
            residual,
            span,
        });
        id
    }

    /// Serializes the model's canonical semantic representation (excluding source spans)
    /// into deterministic bytes.
    #[must_use]
    pub fn canonical_bytes(&self) -> Vec<u8> {
        let mut enc = CanonicalEncoder::new("numenomics.model.v2");
        enc.write_str(&self.name);
        enc.write_bool(self.module.is_some());
        if let Some(module) = &self.module {
            enc.write_str(module);
        }
        enc.write_slice(&self.dims, |e, d| d.encode_canonical(e));
        enc.write_slice(&self.vars, |e, v| v.encode_canonical(e));
        self.exprs.encode_canonical(&mut enc);
        enc.write_slice(&self.factors, |e, f| f.encode_canonical(e));
        enc.write_slice(&self.emits, |e, em| em.encode_canonical(e));
        if !self.user_odes.is_empty() {
            enc.write_tag(0x55);
            enc.write_slice(&self.user_odes, |e, ode| ode.encode_canonical(e));
        }
        if !self.user_algebras.is_empty() {
            enc.write_tag(0x56);
            enc.write_slice(&self.user_algebras, |e, alg| alg.encode_canonical(e));
        }
        enc.into_bytes()
    }

    /// Computes the canonical SHA-256 content hash of this [`Model`].
    ///
    /// Two semantically identical models authored via `.num`, R, or Python
    /// (with different formatting or source spans) produce byte-identical hashes.
    #[must_use]
    pub fn content_hash(&self) -> ContentHash {
        ContentHash::sha256(&self.canonical_bytes())
    }

    /// Lowers this immutable generative [`Model`] into an initial constrained
    /// [`Density<Constrained>`] ready for Passes 1..6.
    #[must_use]
    pub fn to_constrained_density(&self) -> Density<Constrained> {
        let model_hash = self.content_hash();
        let mut data_vars = Vec::new();
        let mut state_vars = Vec::new();
        let mut deterministic_vars = Vec::new();
        for var in &self.vars {
            match var.kind {
                VarKind::Data => data_vars.push(var.clone()),
                VarKind::Param => state_vars.push(var.clone()),
                VarKind::Deterministic => deterministic_vars.push(var.clone()),
                VarKind::Local => {}
            }
        }
        Density {
            model_hash,
            dims: self.dims.clone(),
            data_vars,
            state_vars,
            deterministic_vars,
            exprs: self.exprs.clone(),
            factors: self.factors.clone(),
            jacobians: Vec::new(),
            user_odes: self.user_odes.clone(),
            user_algebras: self.user_algebras.clone(),
            _frame: PhantomData,
        }
    }
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for super::Constrained {}
    impl Sealed for super::Unconstrained {}
}

/// Type-level coordinate frame marker (`Constrained` vs `Unconstrained`).
///
/// Frame is strictly a Rust type, never a runtime boolean (RFC §4.2, §8 Rule 1).
pub trait Frame: sealed::Sealed + Copy + 'static {
    /// Human-readable frame label.
    const NAME: &'static str;
}

/// Constrained model coordinate frame (supports enforced, zero bijector Jacobians).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Constrained;

impl Frame for Constrained {
    const NAME: &'static str = "Constrained";
}

/// Unconstrained sampling coordinate frame (`ℝ^d`, bijector Jacobians attached explicitly).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Unconstrained;

impl Frame for Unconstrained {
    const NAME: &'static str = "Unconstrained";
}

/// Level 2 IR: typed measure on a state space parameterized by coordinate [`Frame`].
///
/// `Density<Constrained>` and `Density<Unconstrained>` are distinct types:
/// Pass 6 (`Constrained -> Unconstrained`) applies support bijectors **exactly once**.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Density<F: Frame> {
    /// Content hash of the originating immutable [`Model`].
    pub model_hash: ContentHash,
    /// Active dimensions.
    pub dims: Vec<Dim>,
    /// Data variables bound before inference.
    pub data_vars: Vec<VarDecl>,
    /// Surviving latent state variables in coordinate frame `F`.
    pub state_vars: Vec<VarDecl>,
    /// Deterministic intermediate variables.
    pub deterministic_vars: Vec<VarDecl>,
    /// Expression DAG arena.
    pub exprs: ExprStore,
    /// Active log-density factors (`Dist`, `LogQuad`, `Table`, `Potential`).
    pub factors: Vec<Factor>,
    /// Typed bijector Jacobian terms (always empty in [`Constrained`], populated in [`Unconstrained`]).
    pub jacobians: Vec<BijectorTerm>,
    /// User-defined symbolic ODE right-hand sides referenced via `ode_*.user:<id>` calls.
    #[serde(default)]
    pub user_odes: Vec<UserOdeDef>,
    /// User-defined symbolic algebraic systems referenced via `algebra_solver.user:<id>` calls.
    #[serde(default)]
    pub user_algebras: Vec<UserAlgebraDef>,
    #[serde(skip)]
    _frame: PhantomData<F>,
}

impl<F: Frame> Density<F> {
    /// Returns the name of the type-level coordinate frame (`"Constrained"` or `"Unconstrained"`).
    #[must_use]
    pub const fn frame_name(&self) -> &'static str {
        F::NAME
    }

    /// Looks up a user-defined symbolic ODE right-hand side by id.
    #[must_use]
    pub fn user_ode(&self, id: u32) -> Option<&UserOdeDef> {
        self.user_odes.iter().find(|ode| ode.id == id)
    }

    /// Looks up a user-defined symbolic algebraic system by id.
    #[must_use]
    pub fn user_algebra(&self, id: u32) -> Option<&UserAlgebraDef> {
        self.user_algebras.iter().find(|alg| alg.id == id)
    }

    /// Computes a canonical SHA-256 content hash of this [`Density`].
    #[must_use]
    pub fn content_hash(&self) -> ContentHash {
        let mut enc = CanonicalEncoder::new("numenomics.density.v2");
        enc.write_str(F::NAME);
        enc.write_slice(&self.model_hash.0, |e, &b| e.write_tag(b));
        enc.write_slice(&self.dims, |e, d| d.encode_canonical(e));
        enc.write_slice(&self.data_vars, |e, v| v.encode_canonical(e));
        enc.write_slice(&self.state_vars, |e, v| v.encode_canonical(e));
        enc.write_slice(&self.deterministic_vars, |e, v| v.encode_canonical(e));
        self.exprs.encode_canonical(&mut enc);
        enc.write_slice(&self.factors, |e, f| f.encode_canonical(e));
        enc.write_slice(&self.jacobians, |e, j| j.encode_canonical(e));
        if !self.user_odes.is_empty() {
            enc.write_tag(0x55);
            enc.write_slice(&self.user_odes, |e, ode| ode.encode_canonical(e));
        }
        if !self.user_algebras.is_empty() {
            enc.write_tag(0x56);
            enc.write_slice(&self.user_algebras, |e, alg| alg.encode_canonical(e));
        }
        enc.finish_hash()
    }
}

impl Density<Constrained> {
    /// Transitions a [`Density<Constrained>`] to [`Density<Unconstrained>`] by
    /// attaching explicit typed [`BijectorTerm`]s (used exclusively by Pass 6).
    #[must_use]
    pub fn into_unconstrained(self, jacobians: Vec<BijectorTerm>) -> Density<Unconstrained> {
        Density {
            model_hash: self.model_hash,
            dims: self.dims,
            data_vars: self.data_vars,
            state_vars: self.state_vars,
            deterministic_vars: self.deterministic_vars,
            exprs: self.exprs,
            factors: self.factors,
            jacobians,
            user_odes: self.user_odes,
            user_algebras: self.user_algebras,
            _frame: PhantomData,
        }
    }
}

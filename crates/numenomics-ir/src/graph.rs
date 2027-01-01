//! Typed factor-graph IR with four evaluation semantics.
//!
//! A [`FactorGraph`] owns typed [`VarBlock`]s (continuous blocks map an unconstrained
//! coordinate vector `theta` to constrained *slots* with an exact log-Jacobian; discrete
//! blocks read an integer assignment) and whitelisted [`FactorNode`]s whose scalar
//! arguments are white-box expressions compiled into per-factor [`LocalTape`]s.
//!
//! Every factor log-density is written once, generically over [`crate::scalar::Real`], which
//! yields the four semantics:
//! [`FactorGraph::eval_log_density`], [`FactorGraph::eval_log_density_grad`],
//! [`FactorGraph::eval_taylor_jet`], and [`FactorGraph::eval_interval_enclosure`]
//! (plus [`FactorGraph::ray_taylor1`] for 1D ray Taylor models).

mod eval;
pub mod expr;
mod factor;
mod structure;

use std::sync::{Arc, OnceLock};

use serde::{Deserialize, Serialize};

pub use expr::{AffineForm, BinOp, Expr, LocalTape, SlotSource, TNode, UnOp};
pub(crate) use factor::log_density_from_vals as factor_log_density_from_vals;
pub use structure::{Coloring, CrossedPlateStructure, HessianSparsity, PlateFamily};

use crate::compiled_density::{CompiledDensity, DensityScratch};
use crate::density_builder::BranchCmp;
use crate::error::{IrError, IrResult};
use crate::interval::Interval;
use crate::planner::discrete::DiscreteMarginalSpec;
use crate::planner::gaussian::{CompiledFastPath, GaussianMarginalSpec};
use crate::planner::ordinal::OrderedPrefixSpec;
use crate::schema::{SupportConstraint, VarType};
use crate::wiener::Boundary;

/// Externally supplied log-density over an explicit variable scope (L0 lifting fallback,
/// `BridgeStan` statements, user callbacks).
pub trait OpaqueDensity: core::fmt::Debug + Send + Sync {
    /// Log-density at the scope values.
    fn log_density(&self, x: &[f64]) -> f64;
    /// Log-density and gradient (written to `grad`), if available.
    fn gradient(&self, x: &[f64], grad: &mut [f64]) -> Option<f64> {
        let _ = (x, grad);
        None
    }
    /// Hessian-vector product `H v` (written to `out`), if available.
    fn hvp(&self, x: &[f64], v: &[f64], out: &mut [f64]) -> Option<()> {
        let _ = (x, v, out);
        None
    }
    /// Sound interval extension over a box, if available.
    fn interval(&self, x: &[Interval]) -> Option<Interval> {
        let _ = x;
        None
    }
}

/// Index of a variable block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct BlockId(pub usize);

/// Index of a factor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct FactorId(pub usize);

/// A typed variable block.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VarBlock {
    /// Name (e.g. `z`).
    pub name: String,
    /// Variable type.
    pub ty: VarType,
    /// Array shape (row-major); `[]` for scalars.
    pub shape: Vec<usize>,
    /// Offset of the first constrained slot.
    pub con_offset: usize,
    /// Number of constrained slots.
    pub con_dim: usize,
    /// Offset of the first unconstrained coordinate.
    pub unc_offset: usize,
    /// Number of unconstrained coordinates.
    pub unc_dim: usize,
    /// Offset into the discrete assignment (discrete blocks only).
    pub disc_offset: Option<usize>,
    /// `true` if the block's extent scales with a data size (plate-replicated latents).
    pub replicated: bool,
    /// Element labels preserved across planner passes (`[]` = default `name[i]` labels).
    #[serde(default)]
    pub labels: Vec<String>,
}

impl VarBlock {
    /// Constrained slot range.
    #[must_use]
    pub const fn slots(&self) -> core::ops::Range<usize> {
        self.con_offset..self.con_offset + self.con_dim
    }

    /// Unconstrained coordinate range.
    #[must_use]
    pub const fn coords(&self) -> core::ops::Range<usize> {
        self.unc_offset..self.unc_offset + self.unc_dim
    }
}

/// A conditionally independent plate: `count` replicated instances sharing `shared_vars`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Plate {
    /// Plate identifier.
    pub id: usize,
    /// Number of instances.
    pub count: usize,
    /// Unconstrained coordinates local to each instance.
    pub local_vars: Vec<Vec<usize>>,
    /// Unconstrained coordinates shared by (adjacent to) the instances.
    pub shared_vars: Vec<usize>,
    /// Factors attached to each instance.
    pub instance_factors: Vec<Vec<usize>>,
}

/// Offset structure of a [`LinearGaussianSpec`] mean.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum OffsetKind {
    /// Mean `A x`.
    None,
    /// Mean `A x + o 1` with one scalar argument `o`.
    Scalar,
    /// Mean `A x + o` with one argument per row.
    PerRow,
}

/// Noise structure of a [`LinearGaussianSpec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum NoiseKind {
    /// Shared standard deviation argument `sigma`.
    SharedSigma,
    /// One log-variance argument per row (heteroscedastic).
    PerRowLogVariance,
}

/// Constant-basis sufficient statistics hoisted once in `f64` (`G = A^T A`, `A^T y`, ...).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HoistedStats {
    /// Gram matrix `A^T A` (`p x p`, row-major).
    pub gram: Vec<f64>,
    /// `A^T y`.
    pub aty: Vec<f64>,
    /// `A^T 1`.
    pub at1: Vec<f64>,
    /// `y^T y`.
    pub yty: f64,
    /// `1^T y`.
    pub sum_y: f64,
}

/// `y ~ N(A x + offset, D)` with data design `A` (`n x p`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LinearGaussianSpec {
    /// Observations (`n`).
    pub y: Vec<f64>,
    /// Design matrix, row-major `n x p`.
    pub design: Vec<f64>,
    /// Rows.
    pub n: usize,
    /// Columns.
    pub p: usize,
    /// Offset structure.
    pub offset: OffsetKind,
    /// Noise structure.
    pub noise: NoiseKind,
    /// Hoisted sufficient statistics (shared-sigma, scalar/none offset only).
    pub hoisted: Option<HoistedStats>,
}

impl LinearGaussianSpec {
    /// Number of tape arguments: `p` (+ offset) (+ noise).
    #[must_use]
    pub const fn n_args(&self) -> usize {
        self.p
            + match self.offset {
                OffsetKind::None => 0,
                OffsetKind::Scalar => 1,
                OffsetKind::PerRow => self.n,
            }
            + match self.noise {
                NoiseKind::SharedSigma => 1,
                NoiseKind::PerRowLogVariance => self.n,
            }
    }

    /// `true` if the constant-basis sufficient statistics can be hoisted.
    #[must_use]
    pub const fn hoistable(&self) -> bool {
        matches!(self.noise, NoiseKind::SharedSigma) && !matches!(self.offset, OffsetKind::PerRow)
    }

    /// Compute and store the hoisted sufficient statistics (`O(n p^2)` once).
    pub fn hoist(&mut self) {
        if !self.hoistable() {
            return;
        }
        let (n, p) = (self.n, self.p);
        let mut gram = vec![0.0; p * p];
        let mut aty = vec![0.0; p];
        let mut at1 = vec![0.0; p];
        for r in 0..n {
            let row = &self.design[r * p..(r + 1) * p];
            for i in 0..p {
                aty[i] += row[i] * self.y[r];
                at1[i] += row[i];
                for j in i..p {
                    gram[i * p + j] += row[i] * row[j];
                }
            }
        }
        for i in 0..p {
            for j in 0..i {
                gram[i * p + j] = gram[j * p + i];
            }
        }
        let yty = self.y.iter().map(|v| v * v).sum();
        let sum_y = self.y.iter().sum();
        self.hoisted = Some(HoistedStats {
            gram,
            aty,
            at1,
            yty,
            sum_y,
        });
    }
}

/// Precision structure of a [`MvnPrecSpec`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum PrecisionKind {
    /// Diagonal precision, one argument per coordinate.
    Diagonal,
    /// `s * Q0` for a constant SPD `Q0` and one scalar argument `s`.
    DenseScaled {
        /// Row-major `d x d` matrix.
        q0: Vec<f64>,
        /// `ln det Q0`.
        log_det_q0: f64,
    },
    /// Intrinsic / rank-deficient positive semi-definite `s * Q0` (`rank <= d`, `det Q0 = 0`,
    /// e.g. RW1 / ICAR / intrinsic GMRF). Valid in Schur marginalization whenever the full
    /// conditional precision `P = s * Q0 + likelihood_prec` is SPD (Lean `SchurHoisting.gaussian_marginal`).
    SemiDefiniteScaled {
        /// Row-major `d x d` positive semi-definite matrix `Q0`.
        q0: Vec<f64>,
        /// Effective rank `r = rank(Q0)` (`<= d`).
        rank: usize,
        /// Log pseudo-determinant `sum_{k=1}^r ln(lambda_k)` of nonzero eigenvalues of `Q0`.
        log_pdet_q0: f64,
    },
}

/// `x ~ N(mean, Q^{-1})` in precision form.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MvnPrecSpec {
    /// Dimension.
    pub d: usize,
    /// Precision structure.
    pub prec: PrecisionKind,
}

/// Discrete scope of a [`FactorKind::FiniteDiscreteTable`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TableSpec {
    /// Discrete constrained slots (row-major table axes).
    pub vars: Vec<usize>,
    /// Cardinalities.
    pub cards: Vec<usize>,
    /// Smallest value of each variable (table index = value - lo).
    pub los: Vec<i64>,
}

impl TableSpec {
    /// Row-major table index of an assignment.
    #[must_use]
    pub fn index(&self, values: &[i64]) -> Option<usize> {
        let mut idx = 0usize;
        for ((&v, &lo), &c) in values.iter().zip(&self.los).zip(&self.cards) {
            let k = usize::try_from(v - lo).ok().filter(|&k| k < c)?;
            idx = idx * c + k;
        }
        Some(idx)
    }

    /// Number of table entries.
    #[must_use]
    pub fn size(&self) -> usize {
        self.cards.iter().product()
    }
}

/// Payload of [`FactorKind::AggregatedCell`]: one template member factor read `count`
/// times (the exact identity `sum_{i in cell} l_i = count * l`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AggregatedCellSpec {
    /// Template member factor (its tape and arguments are the shared log-density).
    pub member: Box<FactorNode>,
    /// Multiplicity of the member in the cell.
    pub count: u64,
}

/// Opaque leaf payload (the callback is not serialized).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct OpaqueLeafSpec {
    /// Human-readable description (e.g. the unsupported Stan statement).
    pub name: String,
    /// Callback; `None` when lifted without a backend (evaluation then errors honestly).
    #[serde(skip)]
    pub handle: Option<Arc<dyn OpaqueDensity>>,
}

/// Pure, immutable, `numenomics-ir`-owned compiled sub-density evaluator (zero `dyn Trait`,
/// zero interior mutability).
///
/// Evaluates `with_factor(u) - base_factor(u)` (or `with_factor(u)` when `base_factor` is
/// `None`), where `u` is a length-`full_dim` unconstrained vector populated at
/// `u[arg_to_slot[i]] = args[i]`.
#[derive(Clone, Debug)]
pub struct CompiledSubDensity {
    with_factor: Arc<CompiledDensity>,
    base_factor: Option<Arc<CompiledDensity>>,
    arg_to_slot: Vec<usize>,
    full_dim: usize,
}

impl CompiledSubDensity {
    /// Construct a validated immutable [`CompiledSubDensity`].
    ///
    /// # Errors
    /// Returns an error string if `with_factor` or `base_factor` dimensions disagree with
    /// `full_dim`, or if any entry of `arg_to_slot` is out of bounds (`>= full_dim`).
    pub fn try_new(
        with_factor: Arc<CompiledDensity>,
        base_factor: Option<Arc<CompiledDensity>>,
        arg_to_slot: Vec<usize>,
        full_dim: usize,
    ) -> Result<Self, String> {
        if with_factor.dim() != full_dim {
            return Err(format!(
                "CompiledSubDensity with_factor dim {} != full_dim {full_dim}",
                with_factor.dim()
            ));
        }
        if let Some(ref base) = base_factor
            && base.dim() != full_dim
        {
            return Err(format!(
                "CompiledSubDensity base_factor dim {} != full_dim {full_dim}",
                base.dim()
            ));
        }
        for &slot in &arg_to_slot {
            if slot >= full_dim {
                return Err(format!(
                    "CompiledSubDensity arg slot {slot} >= full_dim {full_dim}"
                ));
            }
        }
        Ok(Self {
            with_factor,
            base_factor,
            arg_to_slot,
            full_dim,
        })
    }

    /// Expected argument vector length (`arg_to_slot.len()`).
    #[must_use]
    pub fn n_args(&self) -> usize {
        self.arg_to_slot.len()
    }

    /// Target unconstrained coordinate dimension `full_dim`.
    #[must_use]
    pub const fn full_dim(&self) -> usize {
        self.full_dim
    }

    /// Mapping from argument index to slot index in `0..full_dim`.
    #[must_use]
    pub fn arg_to_slot(&self) -> &[usize] {
        &self.arg_to_slot
    }

    /// Primary compiled density containing the factor.
    #[must_use]
    pub fn with_factor(&self) -> &CompiledDensity {
        &self.with_factor
    }

    /// Optional baseline compiled density subtracted from `with_factor` (e.g. Jacobian-only).
    #[must_use]
    pub fn base_factor(&self) -> Option<&CompiledDensity> {
        self.base_factor.as_deref()
    }

    /// Evaluate the exact sub-density at `args` using caller-owned scratch.
    #[must_use]
    pub fn log_density_with_scratch(&self, args: &[f64], sc: &mut DensityScratch) -> f64 {
        if args.len() != self.arg_to_slot.len() {
            return f64::NEG_INFINITY;
        }
        let mut u = vec![0.0_f64; self.full_dim];
        for (&slot, &val) in self.arg_to_slot.iter().zip(args.iter()) {
            if !val.is_finite() {
                return f64::NEG_INFINITY;
            }
            u[slot] = val;
        }
        let lp_with = self.with_factor.log_density(&u, sc);
        if !lp_with.is_finite() {
            return f64::NEG_INFINITY;
        }
        let lp = if let Some(base) = &self.base_factor {
            let lp_base = base.log_density(&u, sc);
            if !lp_base.is_finite() {
                return f64::NEG_INFINITY;
            }
            lp_with - lp_base
        } else {
            lp_with
        };
        if lp.is_finite() {
            lp
        } else {
            f64::NEG_INFINITY
        }
    }

    /// Evaluate the exact sub-density at `args`.
    #[must_use]
    pub fn log_density(&self, args: &[f64]) -> f64 {
        let mut sc = DensityScratch::default();
        self.log_density_with_scratch(args, &mut sc)
    }

    /// Deterministic 64-bit content-only structural fingerprint (zero pointer hashing).
    #[must_use]
    pub fn structural_fingerprint(&self) -> u64 {
        use crate::program::fnv_mix_u64;
        let Self {
            with_factor,
            base_factor,
            arg_to_slot,
            full_dim,
        } = self;
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        fnv_mix_u64(&mut h, *full_dim as u64);
        fnv_mix_u64(&mut h, arg_to_slot.len() as u64);
        for &slot in arg_to_slot {
            fnv_mix_u64(&mut h, slot as u64);
        }
        fnv_mix_u64(&mut h, with_factor.structural_fingerprint());
        match base_factor {
            None => fnv_mix_u64(&mut h, 0),
            Some(base) => {
                fnv_mix_u64(&mut h, 1);
                fnv_mix_u64(&mut h, base.structural_fingerprint());
            }
        }
        h
    }
}

impl OpaqueDensity for CompiledSubDensity {
    fn log_density(&self, x: &[f64]) -> f64 {
        Self::log_density(self, x)
    }

    fn gradient(&self, x: &[f64], grad: &mut [f64]) -> Option<f64> {
        if x.len() != self.arg_to_slot.len() || grad.len() != self.arg_to_slot.len() {
            return None;
        }
        let mut u = vec![0.0_f64; self.full_dim];
        for (&slot, &val) in self.arg_to_slot.iter().zip(x.iter()) {
            if !val.is_finite() {
                return None;
            }
            u[slot] = val;
        }
        let mut sc = DensityScratch::default();
        let mut g_with = vec![0.0_f64; self.full_dim];
        let lp_with = self.with_factor.log_density_grad(&u, &mut g_with, &mut sc);
        if !lp_with.is_finite() {
            return Some(f64::NEG_INFINITY);
        }
        let lp = if let Some(base) = &self.base_factor {
            let mut g_base = vec![0.0_f64; self.full_dim];
            let lp_base = base.log_density_grad(&u, &mut g_base, &mut sc);
            if !lp_base.is_finite() {
                return Some(f64::NEG_INFINITY);
            }
            for (i, &slot) in self.arg_to_slot.iter().enumerate() {
                grad[i] = g_with[slot] - g_base[slot];
            }
            lp_with - lp_base
        } else {
            for (i, &slot) in self.arg_to_slot.iter().enumerate() {
                grad[i] = g_with[slot];
            }
            lp_with
        };
        if lp.is_finite() && grad.iter().all(|v| v.is_finite()) {
            Some(lp)
        } else {
            grad.fill(0.0);
            Some(f64::NEG_INFINITY)
        }
    }
}

/// Payload of [`FactorKind::CondBranchExpression`]: short-circuiting conditional
/// log-density contribution `scale * (if cmp(lhs, rhs) { then_expr } else { else_expr })`.
///
/// `FactorNode::args` layout is `[lhs, rhs, cap_0, ..., cap_{n_captured - 1}]`.
/// Both `then_tape` and `else_tape` are pure straight-line tapes whose `TNode::Slot(j)`
/// refers to captured scalar argument `cap_j` (`0 <= j < n_captured`).
///
/// Unlike [`FactorKind::SelectExpression`], only the taken arm is evaluated, so domain poles
/// in the untaken arm (e.g. `log(-z)` or `1 / z^2` when `z >= -20`) never fault or poison
/// reverse-mode gradients.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CondBranchFactorSpec {
    /// Comparison operator applied to `(lhs, rhs)`.
    pub cmp: BranchCmp,
    /// Constant finite scalar multiplier applied to the taken arm (`1.0` when unweighted).
    pub scale: f64,
    /// Number of captured scalar arguments following `[lhs, rhs]` in `FactorNode::args`.
    pub n_captured: usize,
    /// `then` branch straight-line tape over slots `0..n_captured`.
    pub then_tape: LocalTape,
    /// Root node id in `then_tape`.
    pub then_root: u32,
    /// `else` branch straight-line tape over slots `0..n_captured`.
    pub else_tape: LocalTape,
    /// Root node id in `else_tape`.
    pub else_root: u32,
}

impl CondBranchFactorSpec {
    /// Validate tape bounds, capture slot bounds, absence of holes, and finite scale.
    ///
    /// # Errors
    /// Returns [`IrError::InvalidGraph`] if any structural invariant is violated.
    pub fn validate(&self, label: &str) -> IrResult<()> {
        if 2usize.checked_add(self.n_captured).is_none() {
            return Err(IrError::InvalidGraph(format!(
                "factor `{label}` (cond_branch_expression) n_captured {} overflows arity",
                self.n_captured
            )));
        }
        if !self.scale.is_finite() {
            return Err(IrError::InvalidGraph(format!(
                "factor `{label}` (cond_branch_expression) scale {} is not finite",
                self.scale
            )));
        }
        for (arm_name, tape, root) in [
            ("then", &self.then_tape, self.then_root),
            ("else", &self.else_tape, self.else_root),
        ] {
            if (root as usize) >= tape.nodes.len() {
                return Err(IrError::InvalidGraph(format!(
                    "factor `{label}` (cond_branch_expression) {arm_name}_root {root} >= len {}",
                    tape.nodes.len()
                )));
            }
            for (idx, node) in tape.nodes.iter().enumerate() {
                match *node {
                    TNode::Slot(s) if s >= self.n_captured => {
                        return Err(IrError::InvalidGraph(format!(
                            "factor `{label}` (cond_branch_expression) {arm_name}_tape[{idx}] reads slot {s} >= n_captured {}",
                            self.n_captured
                        )));
                    }
                    TNode::Hole => {
                        return Err(IrError::InvalidGraph(format!(
                            "factor `{label}` (cond_branch_expression) {arm_name}_tape[{idx}] contains unbound Hole"
                        )));
                    }
                    TNode::Un(_, a) if (a as usize) >= idx => {
                        return Err(IrError::InvalidGraph(format!(
                            "factor `{label}` (cond_branch_expression) {arm_name}_tape[{idx}] references non-earlier node {a}"
                        )));
                    }
                    TNode::Bin(_, a, b) if (a as usize) >= idx || (b as usize) >= idx => {
                        return Err(IrError::InvalidGraph(format!(
                            "factor `{label}` (cond_branch_expression) {arm_name}_tape[{idx}] references non-earlier node ({a}, {b})"
                        )));
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }
}

/// Payload of [`FactorKind::CompiledOpaque`]: an immutable compiler-lowered sub-density owned
/// directly by `numenomics-ir` (no external `dyn OpaqueDensity`, no interior mutability).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CompiledOpaqueSpec {
    /// Human-readable factor name (e.g. `"mv_normal"` or `"mv_normal_chol"`).
    pub name: String,
    /// Pure immutable compiled sub-density (`None` after deserialization, which is rejected
    /// by evaluation and ESS+ASIS verification).
    #[serde(skip)]
    eval: Option<CompiledSubDensity>,
}

impl CompiledOpaqueSpec {
    /// Create a [`CompiledOpaqueSpec`] wrapping an immutable [`CompiledSubDensity`].
    #[must_use]
    pub fn new(name: impl Into<String>, eval: CompiledSubDensity) -> Self {
        Self {
            name: name.into(),
            eval: Some(eval),
        }
    }

    /// Read-only access to the immutable [`CompiledSubDensity`] evaluator.
    #[must_use]
    pub const fn eval(&self) -> Option<&CompiledSubDensity> {
        self.eval.as_ref()
    }
}

/// Whitelisted factor kinds (argument layouts documented per variant).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum FactorKind {
    /// `[x, mu, sigma]`.
    Normal,
    /// `[x]`.
    StdNormal,
    /// `[x, nu, mu, sigma]`.
    StudentT,
    /// `[x, alpha, beta]` (rate parametrization).
    Gamma,
    /// `[x, a, b]`.
    Beta,
    /// `[x, mu, sigma]` (Cauchy location-scale).
    Cauchy,
    /// `[x, mu, sigma]` (`ln x ~ N(mu, sigma)`, with the `-ln x` Jacobian).
    LogNormal,
    /// `[x, alpha, beta]` (inverse gamma, scale `beta`).
    InvGamma,
    /// `[x, lambda]` (rate parametrization).
    Exponential,
    /// Observed count `k`; `[lambda]`.
    Poisson {
        /// Observed count.
        k: u64,
    },
    /// Observed count `k`; `[eta]` (log-rate parameterization `k * eta - exp(eta) - lgamma(k + 1)`).
    PoissonLog {
        /// Observed count.
        k: u64,
    },
    /// Observed outcome `y`; `[eta]`.
    BernoulliLogit {
        /// Observed outcome.
        y: bool,
    },
    /// Observed category `k in 1..=n_cat`; `[eta, c_1, ..., c_{n_cat - 1}]`.
    OrderedLogistic {
        /// Observed category (1-based).
        k: usize,
        /// Number of categories.
        n_cat: usize,
    },
    /// Observed category `k in 1..=n_cat`; `[eta, c_1, ..., c_{n_cat - 1}]` (normal CDF links).
    OrderedProbit {
        /// Observed category (1-based).
        k: usize,
        /// Number of categories.
        n_cat: usize,
    },
    /// Observed category `k in 1..=n_cat`; `[p_1, ..., p_{n_cat}]` probability simplex.
    Categorical {
        /// Observed category (1-based).
        k: usize,
        /// Number of categories.
        n_cat: usize,
    },
    /// Observed category `k in 1..=n_cat`; `[eta_1, ..., eta_{n_cat}]` logits.
    CategoricalLogit {
        /// Observed category (1-based).
        k: usize,
        /// Number of categories.
        n_cat: usize,
    },
    /// Observed counts per category; `[p_1, ..., p_K]` probabilities.
    Multinomial {
        /// Observed counts (`sum` is the total `N`).
        counts: Vec<u64>,
    },
    /// Observed counts per category; `[eta_1, ..., eta_K]` logits.
    MultinomialLogit {
        /// Observed counts (`sum` is the total `N`).
        counts: Vec<u64>,
    },
    /// Observed successes `y` of `n` trials; `[p]` success probability.
    Binomial {
        /// Observed successes.
        y: u64,
        /// Number of trials.
        n: u64,
    },
    /// Observed successes `y` of `n` trials; `[eta]` success logit.
    BinomialLogit {
        /// Observed successes.
        y: u64,
        /// Number of trials.
        n: u64,
    },
    /// Exact cell aggregation: `count` copies of one structurally identical member
    /// factor (planner output; coordinates unchanged).
    AggregatedCell(Box<AggregatedCellSpec>),
    /// `[x_1..x_p, offset.., noise..]`, see [`LinearGaussianSpec::n_args`].
    LinearGaussian(Box<LinearGaussianSpec>),
    /// `[x (d), mean (d), precision (d or 1)]`.
    MultiNormalPrec(Box<MvnPrecSpec>),
    /// Observed `rt` at `boundary`; `[a, ndt, w, v]` (exact Navarro–Fuss series).
    WienerFirstPassage {
        /// Response time.
        rt: f64,
        /// Boundary hit.
        boundary: Boundary,
    },
    /// Right-censored two-boundary Wiener first-passage survival `log P(T > rt)`;
    /// `[a, ndt, w, v]` (Lean `NumenomicsPPL.WienerSurvival`).
    WienerSurvival {
        /// Censoring time.
        rt: f64,
    },
    /// Log-potential table over discrete variables; args are the table entries.
    FiniteDiscreteTable(Box<TableSpec>),
    /// Log-barrier `n ln g(x)` (energy `-n ln g`); `[g]`.
    LogBarrier {
        /// Barrier order `n`.
        n: f64,
    },
    /// Opaque density over its explicit argument scope (external `dyn OpaqueDensity` callback).
    OpaqueLeaf(OpaqueLeafSpec),
    /// Pure immutable `numenomics-ir`-owned compiled sub-density over its explicit argument scope
    /// (zero external callbacks, zero interior mutability).
    CompiledOpaque(CompiledOpaqueSpec),
    /// Raw additive log-density term `[value]` (Jacobians, user terms).
    Expression,
    /// Piecewise-constant comparison select `[lhs, rhs, then_val, else_val]` over provably
    /// non-faulting branches; batched into [`crate::array_map::ArrayMap::SelectBatch`] in
    /// [`crate::CompiledDensity`].
    SelectExpression {
        /// Comparison operator applied to `(lhs, rhs)`.
        cmp: BranchCmp,
    },
    /// Exact Gaussian marginal of an eliminated log-quadratic block (planner output).
    GaussianMarginal(Box<GaussianMarginalSpec>),
    /// Exact sum-product marginal of a finite discrete block (planner output).
    DiscreteMarginal(Box<DiscreteMarginalSpec>),
    /// Exact ordered-cutpoint prefix integral (planner output).
    OrderedPrefixMarginal(Box<OrderedPrefixSpec>),
    /// Short-circuiting conditional branch factor `[lhs, rhs, cap_0, ..., cap_{k-1}]`;
    /// batched into [`crate::array_map::ArrayMap::CondBranchBatch`] in
    /// [`crate::CompiledDensity`].
    CondBranchExpression(Box<CondBranchFactorSpec>),
}

impl FactorKind {
    /// Short kind name.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::StdNormal => "std_normal",
            Self::StudentT => "student_t",
            Self::Gamma => "gamma",
            Self::Beta => "beta",
            Self::Cauchy => "cauchy",
            Self::LogNormal => "lognormal",
            Self::InvGamma => "inv_gamma",
            Self::Exponential => "exponential",
            Self::Poisson { .. } => "poisson",
            Self::PoissonLog { .. } => "poisson_log",
            Self::BernoulliLogit { .. } => "bernoulli_logit",
            Self::OrderedLogistic { .. } => "ordered_logistic",
            Self::OrderedProbit { .. } => "ordered_probit",
            Self::Categorical { .. } => "categorical",
            Self::CategoricalLogit { .. } => "categorical_logit",
            Self::Multinomial { .. } => "multinomial",
            Self::MultinomialLogit { .. } => "multinomial_logit",
            Self::Binomial { .. } => "binomial",
            Self::BinomialLogit { .. } => "binomial_logit",
            Self::AggregatedCell(_) => "aggregated_cell",
            Self::LinearGaussian(_) => "linear_gaussian",
            Self::MultiNormalPrec(_) => "multi_normal_prec",
            Self::WienerFirstPassage { .. } => "wiener",
            Self::WienerSurvival { .. } => "wiener_lccdf",
            Self::FiniteDiscreteTable(_) => "finite_discrete_table",
            Self::LogBarrier { .. } => "log_barrier",
            Self::OpaqueLeaf(_) => "opaque_leaf",
            Self::CompiledOpaque(_) => "compiled_opaque",
            Self::Expression => "expression",
            Self::SelectExpression { .. } => "select_expression",
            Self::CondBranchExpression(_) => "cond_branch_expression",
            Self::GaussianMarginal(_) => "gaussian_marginal",
            Self::DiscreteMarginal(_) => "discrete_marginal",
            Self::OrderedPrefixMarginal(_) => "ordered_prefix_marginal",
        }
    }

    /// Required argument count (`None` when free-form).
    #[must_use]
    pub fn expected_args(&self) -> Option<usize> {
        match self {
            Self::Normal
            | Self::Gamma
            | Self::Beta
            | Self::Cauchy
            | Self::LogNormal
            | Self::InvGamma => Some(3),
            Self::Exponential => Some(2),
            Self::StdNormal
            | Self::Poisson { .. }
            | Self::PoissonLog { .. }
            | Self::BernoulliLogit { .. }
            | Self::LogBarrier { .. }
            | Self::Expression
            | Self::Binomial { .. }
            | Self::BinomialLogit { .. } => Some(1),
            Self::StudentT
            | Self::WienerFirstPassage { .. }
            | Self::WienerSurvival { .. }
            | Self::SelectExpression { .. } => Some(4),
            Self::OrderedLogistic { n_cat, .. }
            | Self::OrderedProbit { n_cat, .. }
            | Self::Categorical { n_cat, .. }
            | Self::CategoricalLogit { n_cat, .. } => Some(*n_cat),
            Self::Multinomial { counts } | Self::MultinomialLogit { counts } => Some(counts.len()),
            Self::AggregatedCell(_)
            | Self::GaussianMarginal(_)
            | Self::DiscreteMarginal(_)
            | Self::OrderedPrefixMarginal(_) => Some(0),
            Self::LinearGaussian(s) => Some(s.n_args()),
            Self::MultiNormalPrec(s) => Some(
                2 * s.d
                    + match s.prec {
                        PrecisionKind::Diagonal => s.d,
                        PrecisionKind::DenseScaled { .. }
                        | PrecisionKind::SemiDefiniteScaled { .. } => 1,
                    },
            ),
            Self::FiniteDiscreteTable(t) => Some(t.size()),
            Self::OpaqueLeaf(_) => None,
            Self::CompiledOpaque(s) => s.eval().map(CompiledSubDensity::n_args),
            Self::CondBranchExpression(s) => 2usize.checked_add(s.n_captured),
        }
    }

    /// `true` for planner-produced marginal factors that carry nested member factors.
    #[must_use]
    pub const fn is_marginal(&self) -> bool {
        matches!(
            self,
            Self::GaussianMarginal(_) | Self::DiscreteMarginal(_) | Self::OrderedPrefixMarginal(_)
        )
    }
}

/// A factor: kind, compiled tape, argument roots, referenced slots, and coordinate scope.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FactorNode {
    /// Label (e.g. Stan statement or `wiener[up][17]`).
    pub label: String,
    /// Kind.
    pub kind: FactorKind,
    /// Compiled argument program.
    pub tape: LocalTape,
    /// Root node of each argument.
    pub args: Vec<u32>,
    /// Constrained slots read (including nested members of marginal factors).
    pub slots: Vec<usize>,
    /// Unconstrained coordinates the factor depends on.
    pub scope: Vec<usize>,
}

impl FactorNode {
    /// Compile a factor from expression arguments (slots/scope are filled by the graph).
    ///
    /// # Errors
    /// Returns [`IrError::InvalidGraph`] on an argument-count mismatch.
    pub fn new(label: impl Into<String>, kind: FactorKind, args: &[Expr]) -> IrResult<Self> {
        let label = label.into();
        if let FactorKind::CondBranchExpression(spec) = &kind {
            spec.validate(&label)?;
        }
        if let Some(k) = kind.expected_args()
            && k != args.len()
        {
            return Err(IrError::InvalidGraph(format!(
                "factor `{label}` ({}) expects {k} args, got {}",
                kind.name(),
                args.len()
            )));
        }
        let mut tape = LocalTape::new();
        let roots = tape.push_exprs(args);
        Ok(Self {
            label,
            kind,
            tape,
            args: roots,
            slots: vec![],
            scope: vec![],
        })
    }

    /// Remap slots in place (recursively through marginal members); `None` replaces the
    /// slot by the constant `0` (only valid for slots the factor value does not depend on).
    ///
    /// # Errors
    /// Returns [`IrError::InvalidGraph`] if a discrete table variable is dropped.
    pub fn remap_in_place(&mut self, map: &dyn Fn(usize) -> Option<usize>) -> IrResult<()> {
        self.tape.remap_slots(map);
        match &mut self.kind {
            FactorKind::GaussianMarginal(g) => {
                for m in &mut g.members {
                    m.remap_in_place(map)?;
                }
            }
            FactorKind::DiscreteMarginal(d) => {
                for m in &mut d.tables {
                    m.tape.remap_slots(map);
                }
            }
            FactorKind::OrderedPrefixMarginal(o) => {
                for ws in &mut o.weights {
                    for m in ws {
                        m.remap_in_place(map)?;
                    }
                }
                o.bound_tape.remap_slots(map);
            }
            FactorKind::FiniteDiscreteTable(t) => {
                for v in &mut t.vars {
                    *v = map(*v).ok_or_else(|| {
                        IrError::InvalidGraph(format!("table variable slot {v} dropped"))
                    })?;
                }
            }
            FactorKind::AggregatedCell(a) => {
                a.member.remap_in_place(map)?;
            }
            _ => {}
        }
        Ok(())
    }

    /// Rebuild the factor with slot `s` substituted by `f(s)` (plain factors only).
    ///
    /// # Errors
    /// Returns [`IrError::InvalidGraph`] for marginal factors.
    pub fn substituted(
        &self,
        f: &dyn Fn(usize) -> Expr,
        table_map: &dyn Fn(usize) -> Option<usize>,
    ) -> IrResult<Self> {
        if self.kind.is_marginal() {
            return Err(IrError::InvalidGraph(
                "cannot substitute inside a marginal factor".into(),
            ));
        }
        let (tape, map) = self.tape.rebuild(f);
        let mut out = Self {
            label: self.label.clone(),
            kind: self.kind.clone(),
            tape,
            args: self.args.iter().map(|&a| map[a as usize]).collect(),
            slots: vec![],
            scope: vec![],
        };
        if let FactorKind::FiniteDiscreteTable(t) = &mut out.kind {
            for v in &mut t.vars {
                *v = table_map(*v).ok_or_else(|| {
                    IrError::InvalidGraph(format!("table variable slot {v} dropped"))
                })?;
            }
        }
        if let FactorKind::AggregatedCell(a) = &mut out.kind {
            // The wrapper tape is empty; substitution applies to the member template.
            let member = (*a.member).clone();
            *a.member = member.substituted(f, table_map)?;
        }
        Ok(out)
    }

    /// All slots read by this factor, including nested members.
    #[must_use]
    pub fn all_slots(&self) -> Vec<usize> {
        let mut s = self.tape.slots();
        match &self.kind {
            FactorKind::GaussianMarginal(g) => {
                for m in &g.members {
                    s.extend(m.all_slots());
                }
            }
            FactorKind::DiscreteMarginal(d) => {
                // Table variables are local indices of the contracted block, not graph slots.
                for m in &d.tables {
                    s.extend(m.tape.slots());
                }
            }
            FactorKind::OrderedPrefixMarginal(o) => {
                for ws in &o.weights {
                    for m in ws {
                        s.extend(m.all_slots());
                    }
                }
                s.extend(o.bound_tape.slots());
            }
            FactorKind::FiniteDiscreteTable(t) => s.extend(t.vars.iter().copied()),
            FactorKind::AggregatedCell(a) => s.extend(a.member.all_slots()),
            _ => {}
        }
        s.sort_unstable();
        s.dedup();
        s
    }
}

/// Typed factor graph.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct FactorGraph {
    blocks: Vec<VarBlock>,
    factors: Vec<FactorNode>,
    n_con: usize,
    n_unc: usize,
    n_disc: usize,
    slot_block: Vec<usize>,
    coord_factors: Vec<Vec<usize>>,
    plates: Vec<Plate>,
    /// Per-factor compiled Gaussian marginal fast paths (immutable once populated; cleared
    /// on any `&mut self` mutation of `factors`).
    #[serde(skip)]
    gaussian_cache: OnceLock<Vec<Option<Arc<CompiledFastPath>>>>,
}

impl FactorGraph {
    /// Empty graph.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a typed block with the given shape (`&[]` for a scalar).
    ///
    /// # Errors
    /// Returns [`IrError::InvalidGraph`] for invalid type parameters.
    pub fn add_block(
        &mut self,
        name: impl Into<String>,
        ty: VarType,
        shape: &[usize],
        replicated: bool,
    ) -> IrResult<BlockId> {
        let con_dim: usize = shape.iter().product();
        ty.validate(con_dim)?;
        let unc_dim = ty.unconstrained_dim(con_dim);
        let disc_offset = ty.is_discrete().then_some(self.n_disc);
        let id = self.blocks.len();
        self.blocks.push(VarBlock {
            name: name.into(),
            ty,
            shape: shape.to_vec(),
            con_offset: self.n_con,
            con_dim,
            unc_offset: self.n_unc,
            unc_dim,
            disc_offset,
            replicated,
            labels: Vec::new(),
        });
        self.n_con += con_dim;
        self.n_unc += unc_dim;
        if disc_offset.is_some() {
            self.n_disc += con_dim;
        }
        self.slot_block.extend(core::iter::repeat_n(id, con_dim));
        self.coord_factors
            .extend(core::iter::repeat_n(Vec::new(), unc_dim));
        Ok(BlockId(id))
    }

    /// Slot expression for element `index` (row-major) of a block.
    ///
    /// # Panics
    /// Panics if `index` is out of range.
    #[must_use]
    pub fn var(&self, b: BlockId, index: usize) -> Expr {
        let blk = &self.blocks[b.0];
        assert!(
            index < blk.con_dim,
            "index {index} out of range for block `{}`",
            blk.name
        );
        Expr::Slot(blk.con_offset + index)
    }

    /// Add a factor from expression arguments.
    ///
    /// # Errors
    /// Returns [`IrError::InvalidGraph`] on argument-count or slot-range errors.
    pub fn add_factor(
        &mut self,
        label: impl Into<String>,
        kind: FactorKind,
        args: &[Expr],
    ) -> IrResult<FactorId> {
        let node = FactorNode::new(label, kind, args)?;
        self.add_compiled_factor(node)
    }

    /// Add a pre-compiled factor (slots and scope are recomputed).
    ///
    /// # Errors
    /// Returns [`IrError::InvalidGraph`] if the factor reads an unknown slot.
    pub fn add_compiled_factor(&mut self, mut node: FactorNode) -> IrResult<FactorId> {
        let slots = node.all_slots();
        if let Some(&s) = slots.iter().find(|&&s| s >= self.n_con) {
            return Err(IrError::InvalidGraph(format!(
                "factor `{}` reads unknown slot {s}",
                node.label
            )));
        }
        node.scope = self.scope_of_slots(&slots);
        node.slots = slots;
        let id = self.factors.len();
        for &c in &node.scope {
            self.coord_factors[c].push(id);
        }
        self.factors.push(node);
        self.gaussian_cache = OnceLock::new();
        Ok(FactorId(id))
    }

    /// Unconstrained coordinates that influence the given constrained slots.
    #[must_use]
    pub fn scope_of_slots(&self, slots: &[usize]) -> Vec<usize> {
        let mut scope = Vec::new();
        for &s in slots {
            let b = &self.blocks[self.slot_block[s]];
            let local = s - b.con_offset;
            match &b.ty {
                VarType::Ordinal { .. } | VarType::Categorical { .. } => {}
                VarType::Constrained(SupportConstraint::Ordered) => {
                    scope.extend(b.unc_offset..=b.unc_offset + local);
                }
                VarType::Constrained(SupportConstraint::Simplex) => scope.extend(b.coords()),
                _ => scope.push(b.unc_offset + local),
            }
        }
        scope.sort_unstable();
        scope.dedup();
        scope
    }

    /// Blocks.
    #[must_use]
    pub fn blocks(&self) -> &[VarBlock] {
        &self.blocks
    }

    /// Factors.
    #[must_use]
    pub fn factors(&self) -> &[FactorNode] {
        &self.factors
    }

    /// Mutable factors (planner passes that keep coordinates fixed).
    pub(crate) fn factors_mut(&mut self) -> &mut [FactorNode] {
        self.gaussian_cache = OnceLock::new();
        &mut self.factors
    }

    /// Borrow the precompiled fast path for `GaussianMarginal` factor `factor_idx`, compiling
    /// each Gaussian marginal factor of this immutable graph at most once (zero per-eval
    /// hashing or structural comparison).
    pub(crate) fn gaussian_fast_path(&self, factor_idx: usize) -> Option<&CompiledFastPath> {
        let cache = self.gaussian_cache.get_or_init(|| {
            self.factors
                .iter()
                .map(|f| match &f.kind {
                    FactorKind::GaussianMarginal(spec) => {
                        CompiledFastPath::compile(spec).map(Arc::new)
                    }
                    _ => None,
                })
                .collect()
        });
        cache.get(factor_idx).and_then(|opt| opt.as_deref())
    }

    /// Sample the conditional Gaussian block of factor `factor_idx` using this graph's
    /// precompiled immutable fast path (zero per-draw hashing/equality overhead).
    ///
    /// # Errors
    /// Returns [`IrError::InvalidGraph`] if `factor_idx` is not a [`FactorKind::GaussianMarginal`],
    /// or [`IrError::NotPositiveDefinite`] if the conditional precision is not SPD.
    pub fn sample_gaussian_conditional(
        &self,
        factor_idx: usize,
        src: &dyn SlotSource<f64>,
        rng: &mut numenomics_core::rng::Substream,
    ) -> IrResult<Vec<f64>> {
        let FactorKind::GaussianMarginal(spec) = &self
            .factors
            .get(factor_idx)
            .ok_or_else(|| IrError::InvalidGraph(format!("unknown factor index {factor_idx}")))?
            .kind
        else {
            return Err(IrError::InvalidGraph(format!(
                "factor {factor_idx} is not a GaussianMarginal"
            )));
        };
        crate::planner::gaussian::sample_conditional_with_fast_path(
            spec,
            self.gaussian_fast_path(factor_idx),
            src,
            rng,
        )
    }

    /// Factor by id.
    #[must_use]
    pub fn factor(&self, f: FactorId) -> &FactorNode {
        &self.factors[f.0]
    }

    /// Unconstrained dimension.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.n_unc
    }

    /// Number of constrained slots.
    #[must_use]
    pub const fn n_slots(&self) -> usize {
        self.n_con
    }

    /// Number of discrete slots.
    #[must_use]
    pub const fn n_discrete(&self) -> usize {
        self.n_disc
    }

    /// Block owning a constrained slot.
    #[must_use]
    pub fn block_of_slot(&self, s: usize) -> BlockId {
        BlockId(self.slot_block[s])
    }

    /// Block owning an unconstrained coordinate.
    #[must_use]
    pub fn block_of_coord(&self, c: usize) -> BlockId {
        BlockId(
            self.blocks
                .iter()
                .position(|b| b.coords().contains(&c))
                .unwrap_or(usize::MAX),
        )
    }

    /// Factors touching an unconstrained coordinate.
    #[must_use]
    pub fn factors_of_coord(&self, c: usize) -> &[usize] {
        &self.coord_factors[c]
    }

    /// Detected plates (see [`FactorGraph::detect_plates`]).
    #[must_use]
    pub fn plates(&self) -> &[Plate] {
        &self.plates
    }

    /// Attach explicit element labels to a block (one per constrained slot).
    ///
    /// # Errors
    /// Returns [`IrError::DimensionMismatch`] if the label count differs from the block size.
    pub fn set_labels(&mut self, b: BlockId, labels: Vec<String>) -> IrResult<()> {
        let blk = &mut self.blocks[b.0];
        if labels.len() != blk.con_dim {
            return Err(IrError::DimensionMismatch {
                expected: blk.con_dim,
                actual: labels.len(),
            });
        }
        blk.labels = labels;
        Ok(())
    }

    /// Human-readable constrained-slot names (`block[i]`, or preserved labels).
    #[must_use]
    pub fn slot_names(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(self.n_con);
        for b in &self.blocks {
            for i in 0..b.con_dim {
                if let Some(l) = b.labels.get(i) {
                    out.push(l.clone());
                } else if b.con_dim == 1 && b.shape.is_empty() {
                    out.push(b.name.clone());
                } else {
                    out.push(format!("{}[{}]", b.name, i + 1));
                }
            }
        }
        out
    }

    /// Human-readable coordinate names (`block[i]`, or preserved labels).
    #[must_use]
    pub fn coord_names(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(self.n_unc);
        for b in &self.blocks {
            for i in 0..b.unc_dim {
                if b.unc_dim == b.con_dim && !b.labels.is_empty() {
                    out.push(b.labels[i].clone());
                } else if b.unc_dim == 1 && b.shape.is_empty() {
                    out.push(b.name.clone());
                } else {
                    out.push(format!("{}[{}]", b.name, i + 1));
                }
            }
        }
        out
    }

    /// `true` if any factor in the graph is an opaque factor ([`FactorKind::OpaqueLeaf`] or
    /// [`FactorKind::CompiledOpaque`]).
    #[must_use]
    pub fn has_opaque(&self) -> bool {
        self.factors.iter().any(|f| {
            matches!(
                f.kind,
                FactorKind::OpaqueLeaf(_) | FactorKind::CompiledOpaque(_)
            )
        })
    }

    /// Map constrained values (continuous slots) to unconstrained coordinates.
    ///
    /// # Errors
    /// Returns [`IrError::InvalidGraph`] on support violations or length mismatch.
    pub fn unconstrain(&self, slots: &[f64]) -> IrResult<Vec<f64>> {
        if slots.len() != self.n_con {
            return Err(IrError::DimensionMismatch {
                expected: self.n_con,
                actual: slots.len(),
            });
        }
        let mut theta = vec![0.0; self.n_unc];
        for b in &self.blocks {
            b.ty.unconstrain(&slots[b.slots()], &mut theta[b.coords()])?;
        }
        Ok(theta)
    }
}

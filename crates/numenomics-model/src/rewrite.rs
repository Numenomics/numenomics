//! Certified measure-level rewrites (`Rewrite<A, B>`, `Kernel<B, A>`, `Evidence`, `Decision`).

use crate::expr::LinOp;
use crate::factor::{BijectorTerm, DistFamily};
use crate::hash::ContentHash;
use crate::model::{Density, Frame};
use crate::span::SourceSpan;
use crate::types::{DimId, ExprId, VarId};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::marker::PhantomData;

/// Unique identifier for a compiler rewrite rule (e.g., `"logquad.eliminate"`, `"bijectors.apply"`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct RuleId(pub String);

impl RuleId {
    /// Creates a new rule identifier.
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }
}

impl fmt::Display for RuleId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Verification provenance carried by every exact [`Rewrite`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Evidence {
    /// Formally proved in Lean 4 (`SoundRewrite`) and replay-verified by the certificate checker.
    Proved {
        /// Fully qualified Lean 4 theorem name in `pudding`.
        theorem: String,
        /// SHA-256 digest of the checked witness payload.
        witness_hash: ContentHash,
    },
    /// Validated empirically against the Reference Interpreter / differential suite
    /// (allowed by default, refused under `--certified`).
    Tested {
        /// Name of the validation suite.
        suite: String,
    },
    /// Assumed without formal proof (e.g., frozen `import-stan` front-end lowering).
    Assumed {
        /// Originating subsystem name.
        by: String,
    },
}

/// Concrete Markov reconstruction kernel `K : Y → Measure X` (RFC §4.4, §6.2).
///
/// Every exact rewrite pairs its reduced density `ν` on `Y` with a Markov kernel
/// `K` such that `ν.bind K = μ`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum KernelKind {
    /// Identity Markov kernel `Kernel.id`.
    Identity,
    /// Deterministic measurable map (e.g., non-centering or deterministic elimination).
    Deterministic {
        /// Mapping from reconstructed variable IDs to expressions over the reduced state.
        bindings: Vec<(VarId, ExprId)>,
    },
    /// Exact Gaussian conditional reconstruction `x | rest ~ N(P^{-1} b, P^{-1})`.
    GaussianConditional {
        /// Eliminated Gaussian variable block.
        eliminated: Vec<VarId>,
        /// Conditional precision operator `P`.
        precision: LinOp,
        /// Conditional linear term `b`.
        linear: ExprId,
    },
    /// Exact forward-filtering backward-sampling (FFBS) reconstruction for `Finite(dim)` latents.
    ForwardBackward {
        /// Sequence dimension (`DimKind::Seq`).
        seq_dim: DimId,
        /// Discrete state dimension.
        state_dim: DimId,
        /// Eliminated discrete latent variable.
        eliminated: VarId,
    },
    /// Exact non-deduplicating Matheron conditional reconstruction for a dense GP block
    /// (`NumenomicsPPL.DenseGp.matheron_map`): `f | y, θ = m + z₁ + K (K + σ² I)⁻¹ (y - m - (z₁ + z₂))`.
    DenseGpMatheron {
        /// Latent GP vector dimension `N`.
        latent_dim: DimId,
        /// Eliminated latent GP variable `f`.
        eliminated: VarId,
        /// Certified expression calling `dense_gp.rbf_matheron_reconstruct` in `post.exprs`.
        spec: ExprId,
    },
    /// Exact Gaussian conditional redraw `m | mu_eff` for Helmert intercept-mean collapse
    /// (`NumenomicsPPL.helmert_interceptMean_collapse_fiberwise`).
    HelmertConditional {
        /// Collapsed global intercept variable `mu`.
        intercept: VarId,
        /// Group effect vector `u[plate_dim]`.
        group_var: VarId,
        /// Group plate dimension (`K = G + 1 >= 1`).
        plate_dim: DimId,
        /// Effective intercept state variable `mu_eff = mu + m`.
        mu_eff_var: VarId,
        /// Zero-sum Helmert state variable `u_zs = H * v`.
        u_zs_var: VarId,
    },
    /// Exact independent Gaussian mean redraw `m ~ N(0, sigma^2 / K)` for standalone Helmert
    /// `u - mean(u)` dead-mean elimination (`NumenomicsPPL.helmert_isoGaussian_factorization`).
    HelmertZeroMeanPriorDraw {
        /// Original group effect vector `u[plate_dim]`.
        group_var: VarId,
        /// Group plate dimension (`K = G + 1 >= 2`).
        plate_dim: DimId,
        /// Zero-sum Helmert state variable `u_zs = H * v`.
        u_zs_var: VarId,
    },
    /// Exact spectral Gaussian conditional reconstruction for a separable Kronecker 2D GP block
    /// (`NumenomicsPPL.KroneckerGpV010`).
    KroneckerGpConditional {
        /// First grid axis dimension `N1`.
        dim1: DimId,
        /// Second grid axis dimension `N2`.
        dim2: DimId,
        /// Eliminated latent 2D GP variable `f: real[N1, N2]`.
        eliminated: VarId,
        /// Certified expression calling `kronecker_gp.reconstruct` in `post.exprs`.
        spec: ExprId,
    },
    /// Exact non-Gaussian conjugate conditional reconstruction
    /// (`NumenomicsPPL.V010StructuralPasses` Section 1):
    /// - Beta–Binomial: `p | θ, y ~ Beta(α(θ) + y, β(θ) + (n - y))`
    /// - Gamma–Poisson: `λ | θ, y ~ Gamma(α(θ) + ∑ y_i, β(θ) + ∑ e_i)`
    /// - Dirichlet–Multinomial: `p | θ, y ~ Dirichlet(α(θ) + y)`
    ConjugateConditional {
        /// Eliminated conjugate latent variable.
        eliminated: VarId,
        /// Posterior conditional distribution family (`Beta`, `Gamma`, or `Dirichlet`).
        family: DistFamily,
        /// Certified expression calling the conjugate reconstruction kernel in `post.exprs`.
        spec: ExprId,
    },
    /// Uniform random permutation over a `DimKind::Set` symmetry group.
    UniformGroup {
        /// Symmetric `Set` dimension.
        dim: DimId,
    },
    /// Deterministic inverse bijector mapping `Unconstrained -> Constrained`.
    BijectorInverse {
        /// Bijector transforms in topological order.
        transforms: Vec<BijectorTerm>,
    },
    /// Sequential Markov kernel composition `K_2 ∘ₖ K_1`.
    Sequence(Vec<Self>),
}

/// Typed Markov reconstruction kernel mapping from frame `From` back to frame `To`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Kernel<From: Frame, To: Frame> {
    /// Underlying Markov kernel representation.
    pub kind: KernelKind,
    #[serde(skip)]
    _marker: PhantomData<(From, To)>,
}

impl<F: Frame> Kernel<F, F> {
    /// Identity Markov kernel on frame `F`.
    #[must_use]
    pub const fn identity() -> Self {
        Self {
            kind: KernelKind::Identity,
            _marker: PhantomData,
        }
    }
}

impl<From: Frame, To: Frame> Kernel<From, To> {
    /// Constructs a typed reconstruction kernel from a [`KernelKind`].
    #[must_use]
    pub const fn new(kind: KernelKind) -> Self {
        Self {
            kind,
            _marker: PhantomData,
        }
    }

    /// Composes `self : Kernel<From, To>` with `next : Kernel<To, Next>` into
    /// `Kernel<From, Next>` (corresponding to `SoundRewrite.comp` in Lean 4).
    #[must_use]
    pub fn compose<Next: Frame>(self, next: Kernel<To, Next>) -> Kernel<From, Next> {
        let kind = match (self.kind, next.kind) {
            (KernelKind::Identity, other) | (other, KernelKind::Identity) => other,
            (KernelKind::Sequence(mut a), KernelKind::Sequence(b)) => {
                a.extend(b);
                KernelKind::Sequence(a)
            }
            (KernelKind::Sequence(mut a), b) => {
                a.push(b);
                KernelKind::Sequence(a)
            }
            (a, KernelKind::Sequence(mut b)) => {
                b.insert(0, a);
                KernelKind::Sequence(b)
            }
            (a, b) => KernelKind::Sequence(vec![a, b]),
        };
        Kernel {
            kind,
            _marker: PhantomData,
        }
    }
}

/// Outcome of considering a rewrite pass (`numenomics explain` log).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DecisionStatus {
    /// Rewrite applied cleanly.
    Fired,
    /// Rewrite refused (e.g., treewidth/fill-in budget exceeded or precondition failed).
    Refused,
    /// Rewrite not applicable (e.g., target already eliminated by an earlier pass).
    Skipped,
}

/// User-facing explanation record for `numenomics explain`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Decision {
    /// Fixed pass number (`0..=7`).
    pub pass: u8,
    /// Rule identifier.
    pub rule: RuleId,
    /// Fired, refused, or skipped.
    pub status: DecisionStatus,
    /// Human-readable rationale.
    pub reason: String,
    /// Originating source spans affected by this decision.
    pub spans: Vec<SourceSpan>,
    /// Optional predicted cost metric.
    pub predicted_cost: Option<f64>,
}

/// Exact, proof-carrying rewrite transforming `Density<A>` into `Density<B>`
/// along with its Markov reconstruction kernel `Kernel<B, A>` (RFC §4.4).
///
/// Approximations (Laplace, VI, Pathfinder) **never** inhabit `Rewrite`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Rewrite<A: Frame, B: Frame> {
    /// Resulting reduced/transformed density in frame `B`.
    pub post: Density<B>,
    /// Exact Markov kernel `K : B → Measure A` satisfying `post.bind K = pre`.
    pub reconstruct: Kernel<B, A>,
    /// Rule that produced this rewrite.
    pub rule: RuleId,
    /// Verification provenance (`Proved`, `Tested`, or `Assumed`).
    pub evidence: Evidence,
    /// Explanation log for `numenomics explain`.
    pub explain: Decision,
}

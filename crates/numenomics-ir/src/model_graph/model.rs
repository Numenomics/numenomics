//! Core [`ModelGraph`] container, lifting entry points, fingerprinting, and compilation.

use std::collections::{HashMap, HashSet};
use std::hash::Hasher;
use std::sync::{Arc, Mutex, OnceLock};

use serde::{Deserialize, Serialize};

use crate::compiled_density::CompiledDensity;
use crate::error::IrResult;
use crate::graph::{FactorGraph, FactorKind, FactorNode, OpaqueLeafSpec, Plate, TNode, VarBlock};
use crate::schema::{SupportConstraint, VarType};
use crate::stan_mir::{AffinePeel, LiftLevel, LiftOptions, Prepared};

use super::ess_asis::{
    EssAsisGpSpec, EssAsisLikelihoodSpec, EssAsisPriorParam, EssAsisProvenance,
    tape_nodes_match_remapped, verify_ess_asis_spec_matches_factor_graph,
};
use super::expr::FastHasher;
use super::funnel::extract_funnel_edges;
use super::gp::extract_uncollapsed_gp;
use super::scalar_expr::{
    StructuralFunnelEdge, TapeScratch, apply_funnel_forward, apply_funnel_inverse, apply_funnel_vjp,
};
use super::schur::extract_certified_schur_blocks;
use super::specs::{
    Bym2GuardedTransportSpec, CertifiedSchurBlock, DensityAuditProvenance, SvTridiagTransportSpec,
    UncollapsedGpSpec, WoodburyLinearBlock,
};
use super::woodbury::extract_woodbury_blocks;

/// Mean tape length beyond which a model is compiled from its source instead of its graph.
const MAX_NODES_PER_FACTOR: usize = 64;

/// Lazily compiled source density for [`ModelGraph::compile_density`], deferring unpeeled
/// density lowering until actually requested while preserving `Clone`, `Debug`, `Send`, and `Sync`.
#[derive(Clone)]
struct LazySourceDensity(Arc<LazySourceDensityInner>);

struct LazySourceDensityInner {
    compiled: OnceLock<Result<CompiledDensity, String>>,
    pending: Mutex<Option<Prepared>>,
}

impl LazySourceDensity {
    fn deferred(prepared: Prepared) -> Self {
        Self(Arc::new(LazySourceDensityInner {
            compiled: OnceLock::new(),
            pending: Mutex::new(Some(prepared)),
        }))
    }

    fn precompiled(density: CompiledDensity) -> Self {
        let compiled = OnceLock::new();
        let _ = compiled.set(Ok(density));
        Self(Arc::new(LazySourceDensityInner {
            compiled,
            pending: Mutex::new(None),
        }))
    }

    fn get_or_compile(&self) -> Result<CompiledDensity, String> {
        self.0
            .compiled
            .get_or_init(|| {
                let prepared = self
                    .0
                    .pending
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take();
                match prepared {
                    Some(p) => p.into_density(),
                    None => Err("deferred source density state already consumed".into()),
                }
            })
            .clone()
    }
}

impl std::fmt::Debug for LazySourceDensity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LazySourceDensity")
            .field("compiled", &self.0.compiled.get())
            .finish()
    }
}

/// PPL-agnostic structural model graph consumed by Cascade Layer-2 passes.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelGraph {
    /// Unconstrained parameter dimension.
    pub dim: usize,
    /// Origin PPL identifier (e.g. `"stan"`, `"pymc"`, `"manual"`).
    pub source_ppl: String,
    /// Structural lifting level achieved.
    pub lift_level: LiftLevel,
    /// Leading affine reparameterization `u = A * z + b` peeled by Pass 0, if any.
    pub affine_peel: Option<AffinePeel>,
    /// `true` iff this graph's structural certificates (`funnel_edges`, `schur_blocks`)
    /// are defined in the post-affine-peel frame `u` and must be invalidated if peeling is
    /// disabled or rejected at runtime.
    #[serde(default)]
    pub requires_affine_peel: bool,
    /// Certified structural funnel edges in strict topological order (Kahn's algorithm).
    pub funnel_edges: Vec<StructuralFunnelEdge>,
    /// Astra §2.1 certified Schur elimination blocks.
    pub schur_blocks: Vec<CertifiedSchurBlock>,
    /// Certified Woodbury low-rank conditionally Gaussian regression blocks (`N < P <= 256`).
    #[serde(default)]
    pub woodbury_blocks: Vec<WoodburyLinearBlock>,
    /// Candidate exact uncollapsed-GP marginal collapse specification, if recognized.
    #[serde(default)]
    pub uncollapsed_gp: Option<UncollapsedGpSpec>,
    /// Candidate tridiagonal sparse-Gaussian transport for AR(1) stochastic-volatility latents,
    /// if recognized.
    #[serde(default)]
    pub sv_tridiag_transport: Option<SvTridiagTransportSpec>,
    /// Candidate Lean-backed `guarded` semi-BYM2 spatial transport, if recognized.
    #[serde(default)]
    pub bym2_guarded_transport: Option<Bym2GuardedTransportSpec>,
    /// Candidate uncollapsed latent-Gaussian GP / GMRF block eligible for Layer-2 `ESS + ASIS`
    /// (`NumenomicsPPL.V010EllipticalAsis`, `V010OmelyanSymplectic`), if recognized.
    ///
    /// Sealed private field (read-only via [`Self::ess_asis_gp`]) so external callers cannot
    /// transplant a verified spec onto a mismatched [`ModelGraph`].
    #[serde(default)]
    ess_asis_gp: Option<EssAsisGpSpec>,
    /// `true` if `log_sum_exp` or `log_mix` appeared in the model body.
    pub has_log_sum_exp: bool,
    /// Number of hoistable `LinearGaussian` linear predictors in the graph.
    pub hoisted_linear_predictors: usize,
    /// Underlying typed factor graph.
    pub graph: FactorGraph,
    /// Lazily cached direct compilation outcome of [`Self::graph`] for unpeeled density
    /// evaluation and audit. Deferred via [`OnceLock`] so constructing a [`ModelGraph`]
    /// skips `CompiledDensity::compile` unless the unpeeled density is actually requested.
    #[serde(skip)]
    pub(super) graph_compiled_density: Arc<OnceLock<Result<CompiledDensity, String>>>,
    /// Lazily compiled density from the model source, where [`Self::graph`] is not the
    /// complete density in the original coordinates.
    #[serde(skip)]
    source_density: Option<LazySourceDensity>,
    /// Density compiled directly in post-affine-peel coordinates `u = A * z + b`, when
    /// [`Self::affine_peel`] is `Some`.
    #[serde(skip)]
    peeled_source_density: Option<Result<CompiledDensity, String>>,
    /// `true` iff `peeled_source_density` was compiled directly from [`Self::graph`]
    /// rather than from a separate source-level lift.
    #[serde(skip)]
    peeled_density_from_graph: bool,
}

impl ModelGraph {
    /// Build a [`ModelGraph`] from `stanc3 --debug-mir` text, optional `--info` JSON,
    /// and Stan JSON data, enabling Pass 0 leading affine peeling.
    ///
    /// # Errors
    /// Returns any parse, data, or lifting error from [`crate::stan_mir::lift_stan_mir_with_options`].
    pub fn from_stan_mir(mir: &str, info: Option<&str>, data_json: &str) -> IrResult<Self> {
        let prepared = Prepared::new(mir, data_json)?;
        let lifted = prepared.lift_with_options(
            info,
            LiftOptions {
                peel_leading_affine: true,
            },
        )?;
        let mut mg = Self::from_factor_graph("stan", lifted.graph);
        mg.lift_level = lifted.report.level;
        let has_peel = lifted.affine_peel.is_some();
        mg.affine_peel = lifted.affine_peel;
        mg.requires_affine_peel = has_peel;
        mg.uncollapsed_gp = extract_uncollapsed_gp(&mg.graph, &lifted.uncollapsed_gps, has_peel);
        if has_peel {
            for e in &mut mg.funnel_edges {
                e.requires_affine_peel = true;
            }
            for b in &mut mg.schur_blocks {
                b.requires_affine_peel = true;
            }
            for wb in &mut mg.woodbury_blocks {
                wb.requires_affine_peel = true;
            }
            if let Some(sv) = &mut mg.sv_tridiag_transport {
                sv.requires_affine_peel = true;
            }
            if let Some(bym2) = &mut mg.bym2_guarded_transport {
                bym2.requires_affine_peel = true;
            }
            if let Some(ea) = &mut mg.ess_asis_gp {
                ea.requires_affine_peel = true;
            }
        }
        mg.has_log_sum_exp = lifted.report.has_log_sum_exp;
        if let Some(peel) = &mg.affine_peel {
            let graph_peeled = if compiles_well(&mg.graph) && !mg.graph.factors().is_empty() {
                CompiledDensity::compile(&mg.graph)
            } else {
                Err("graph does not compile directly".into())
            };
            mg.peeled_source_density = Some(if let Ok(density) = graph_peeled {
                mg.peeled_density_from_graph = true;
                Ok(density)
            } else {
                mg.peeled_density_from_graph = false;
                prepared.lift_density_peeled(peel)
            });
        }
        if has_peel || !compiles_well(&mg.graph) {
            mg.source_density = Some(LazySourceDensity::deferred(prepared));
        }
        Ok(mg)
    }

    /// Build a [`ModelGraph`] directly from any lifted [`FactorGraph`] with optional Pass 0
    /// leading affine peel, `has_log_sum_exp` metadata, and a lazy independently lowered
    /// peeled `u`-space density builder (PPL-agnostic entrypoint used by native `.num` and
    /// imported `.stan` frontends).
    ///
    /// **Soundness (non-tautological audit):** never accepts or substitutes a clone of the
    /// unpeeled oracle density when `graph` cannot compile on its own. When `affine_peel` is
    /// `None`, [`Self::compile_density`] compiles strictly from `graph`; if `graph` contains
    /// opaque leaves or fails direct compilation, [`Self::density_audit_provenance`] reports
    /// [`DensityAuditProvenance::Unverified`] and [`Self::compile_density`] returns `Err(...)`.
    ///
    /// When `affine_peel` is `Some`, `graph` MUST already be expressed in post-peel
    /// coordinates `u = A * z + b`; all extracted `funnel_edges`, `schur_blocks`, and
    /// `woodbury_blocks` are marked `requires_affine_peel = true`, and `peeled_source_density`
    /// is populated directly from `graph` whenever `CompiledDensity::compile(&graph)` succeeds
    /// (yielding [`DensityAuditProvenance::DirectFromGraph`] regardless of tape size heuristic),
    /// lazily invoking `build_peeled_source_density` (yielding
    /// [`DensityAuditProvenance::IndependentSourceLift`]) only when `graph` cannot compile on
    /// its own.
    #[must_use]
    pub fn from_lifted_factor_graph(
        source_ppl: impl Into<String>,
        graph: FactorGraph,
        affine_peel: Option<AffinePeel>,
        has_log_sum_exp: bool,
        build_peeled_source_density: impl FnOnce() -> Option<CompiledDensity>,
    ) -> Self {
        let mut mg = Self::from_factor_graph(source_ppl, graph);
        let has_peel = affine_peel.is_some();
        mg.affine_peel = affine_peel;
        mg.requires_affine_peel = has_peel;
        if has_peel {
            for e in &mut mg.funnel_edges {
                e.requires_affine_peel = true;
            }
            for b in &mut mg.schur_blocks {
                b.requires_affine_peel = true;
            }
            for wb in &mut mg.woodbury_blocks {
                wb.requires_affine_peel = true;
            }
            if let Some(sv) = &mut mg.sv_tridiag_transport {
                sv.requires_affine_peel = true;
            }
            if let Some(bym2) = &mut mg.bym2_guarded_transport {
                bym2.requires_affine_peel = true;
            }
            if let Some(ea) = &mut mg.ess_asis_gp {
                ea.requires_affine_peel = true;
            }
        }
        mg.has_log_sum_exp = has_log_sum_exp;
        if has_peel {
            // Determine direct provenance by whether `mg.graph` actually compiles cleanly,
            // NOT by the `MAX_NODES_PER_FACTOR` size heuristic (e.g. `friends_dyadic_network`
            // averages 66 nodes/factor yet compiles and certifies directly from `mg.graph`).
            let graph_peeled = if !mg.graph.factors().is_empty()
                && !mg.graph.has_opaque()
                && mg.graph.blocks().iter().all(|b| b.ty.is_elementwise())
            {
                CompiledDensity::compile(&mg.graph)
            } else {
                Err("lifted FactorGraph does not compile directly in peeled space".into())
            };
            mg.peeled_source_density = Some(if let Ok(density) = graph_peeled {
                mg.peeled_density_from_graph = true;
                Ok(density)
            } else if let Some(density) = build_peeled_source_density() {
                mg.peeled_density_from_graph = false;
                Ok(density)
            } else {
                mg.peeled_density_from_graph = false;
                Err(
                    "lifted FactorGraph cannot compile independently for peeled audit (unverified)"
                        .into(),
                )
            });
        }
        // When `has_peel` is false, leave `mg.graph_compiled_density` uninitialized so
        // `compile_density()` compiles strictly from `mg.graph` lazily on first demand
        // (via `OnceLock`) without any oracle-cloning fallback.
        mg
    }

    /// Build a [`ModelGraph`] directly from any [`FactorGraph`] (PPL-agnostic entrypoint).
    #[must_use]
    pub fn from_factor_graph(source_ppl: impl Into<String>, graph: FactorGraph) -> Self {
        let dim = graph.dim();
        let lift_level = if graph.has_opaque() {
            LiftLevel::L1
        } else {
            LiftLevel::L2
        };
        let funnel_edges = extract_funnel_edges(&graph);
        let schur_blocks = extract_certified_schur_blocks(&graph);
        let woodbury_blocks = extract_woodbury_blocks(&graph);
        let hoisted_linear_predictors = graph
            .factors()
            .iter()
            .filter(|f| matches!(&f.kind, FactorKind::LinearGaussian(lg) if lg.hoistable()))
            .count();
        Self {
            dim,
            source_ppl: source_ppl.into(),
            lift_level,
            affine_peel: None,
            requires_affine_peel: false,
            funnel_edges,
            schur_blocks,
            woodbury_blocks,
            uncollapsed_gp: None,
            sv_tridiag_transport: None,
            bym2_guarded_transport: None,
            ess_asis_gp: None,
            has_log_sum_exp: false,
            hoisted_linear_predictors,
            graph,
            graph_compiled_density: Arc::new(OnceLock::new()),
            source_density: None,
            peeled_source_density: None,
            peeled_density_from_graph: false,
        }
    }

    /// Attach a separately compiled source density override (distinct from [`Self::graph`]).
    #[must_use]
    pub fn with_source_density(mut self, density: CompiledDensity) -> Self {
        self.source_density = Some(LazySourceDensity::precompiled(density));
        self
    }

    /// Return a clone retaining only [`Self::affine_peel`] (with all unverified
    /// [`Self::graph`]-derived structural certificates cleared).
    ///
    /// Used when an independent peeled density passed oracle certification (certifying
    /// `affine_peel`), while `graph` itself was not directly compiled and therefore its
    /// `funnel_edges`, `schur_blocks`, `woodbury_blocks`, and `uncollapsed_gp` must not
    /// activate under strict lift certification.
    #[must_use]
    pub fn peel_only_clone(&self) -> Self {
        let mut stripped = self.clone();
        stripped.funnel_edges.clear();
        stripped.schur_blocks.clear();
        stripped.woodbury_blocks.clear();
        stripped.uncollapsed_gp = None;
        stripped.sv_tridiag_transport = None;
        stripped.bym2_guarded_transport = None;
        stripped.ess_asis_gp = None;
        stripped
    }

    /// Return a clone retaining ONLY certified global diffeomorphism transports
    /// ([`Self::sv_tridiag_transport`] and/or [`Self::bym2_guarded_transport`]), with all
    /// graph-derived collapse/peel/funnel/density-replacement certificates stripped.
    ///
    /// Safe under `require_certified_lift` when `graph` contains opaque leaves because
    /// global diffeomorphism transports wrap the exact oracle target rather than replacing
    /// its log-density. Never retains [`Self::ess_asis_gp`] (which replaces density evaluation).
    #[must_use]
    pub fn global_transport_only_clone(&self) -> Option<Self> {
        if self.requires_affine_peel {
            return None;
        }
        let sv = self
            .sv_tridiag_transport
            .as_ref()
            .filter(|s| !s.requires_affine_peel)
            .cloned();
        let bym2 = self
            .bym2_guarded_transport
            .as_ref()
            .filter(|b| !b.requires_affine_peel)
            .cloned();
        if sv.is_none() && bym2.is_none() {
            return None;
        }
        let mut stripped = self.clone();
        stripped.affine_peel = None;
        stripped.requires_affine_peel = false;
        stripped.funnel_edges.clear();
        stripped.schur_blocks.clear();
        stripped.woodbury_blocks.clear();
        stripped.uncollapsed_gp = None;
        stripped.sv_tridiag_transport = sv;
        stripped.bym2_guarded_transport = bym2;
        stripped.ess_asis_gp = None;
        Some(stripped)
    }

    /// Read-only access to the attached [`EssAsisGpSpec`], if any.
    ///
    /// The field is private so external callers cannot overwrite or cross-attach a verified
    /// spec onto a different [`ModelGraph`]:
    ///
    /// ```compile_fail
    /// use numenomics_ir::{EssAsisGpSpec, ModelGraph};
    /// fn hijack(mg: &mut ModelGraph, spec: EssAsisGpSpec) {
    ///     mg.ess_asis_gp = Some(spec);
    /// }
    /// ```
    #[must_use]
    pub const fn ess_asis_gp(&self) -> Option<&EssAsisGpSpec> {
        self.ess_asis_gp.as_ref()
    }

    /// Remove any attached [`EssAsisGpSpec`].
    pub fn clear_ess_asis_gp(&mut self) {
        self.ess_asis_gp = None;
    }

    /// Attach an unverified [`EssAsisGpSpec`] (always resetting provenance to
    /// [`EssAsisProvenance::Unverified`] and clearing its graph fingerprint).
    pub fn attach_unverified_ess_asis_gp(&mut self, mut spec: EssAsisGpSpec) {
        spec.provenance = EssAsisProvenance::Unverified;
        spec.graph_fingerprint = None;
        self.ess_asis_gp = Some(spec);
    }

    /// Deterministic 64-bit content-only structural fingerprint of this [`ModelGraph`]'s
    /// coordinate space, peel/collapse flags, variable blocks (including `VarBlock.ty`), plates,
    /// and exact `FactorGraph` factor list (including full immutable content hashes of
    /// [`FactorKind::CompiledOpaque`] sub-densities — zero pointer-address hashing).
    ///
    /// Uses exhaustive destructuring on [`ModelGraph`], [`AffinePeel`], [`VarBlock`],
    /// [`VarType`], [`SupportConstraint`], [`Plate`], [`FactorNode`], [`FactorKind`],
    /// [`OpaqueLeafSpec`], and [`CompiledOpaqueSpec`] so adding any future field causes a compile
    /// error unless explicitly accounted for. Any post-verification mutation of `self.graph`,
    /// `self.dim`, `self.affine_peel`, `self.requires_affine_peel`, `self.uncollapsed_gp`,
    /// `VarBlock.ty`, or any factor payload immediately changes this fingerprint and invalidates
    /// [`Self::has_verified_ess_asis_gp`].
    ///
    /// Note: external [`FactorKind::OpaqueLeaf`] callbacks (`Arc<dyn OpaqueDensity>`) cannot be
    /// content-fingerprinted (they could carry interior mutability) and are therefore
    /// unconditionally rejected by [`Self::verify_and_attach_ess_asis_gp`] and
    /// [`Self::has_verified_ess_asis_gp`].
    #[must_use]
    pub fn structural_fingerprint(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        let mix_u64 = |h: &mut u64, v: u64| {
            *h ^= v;
            *h = h.wrapping_mul(0x0100_0000_01b3);
        };
        let mix_bytes = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= u64::from(b);
                *h = h.wrapping_mul(0x0100_0000_01b3);
            }
            mix_u64(h, 0xff);
        };

        // Exhaustive destructuring: adding any field to `ModelGraph` fails compilation until
        // explicitly audited here.
        let Self {
            dim,
            source_ppl: _,
            lift_level: _,
            affine_peel,
            requires_affine_peel,
            funnel_edges: _,
            schur_blocks: _,
            woodbury_blocks: _,
            uncollapsed_gp,
            sv_tridiag_transport: _,
            bym2_guarded_transport: _,
            ess_asis_gp: _,
            has_log_sum_exp,
            hoisted_linear_predictors: _,
            graph,
            graph_compiled_density: _,
            source_density,
            peeled_source_density,
            peeled_density_from_graph,
        } = self;

        mix_u64(&mut h, *dim as u64);
        mix_u64(&mut h, u64::from(*requires_affine_peel));
        mix_u64(&mut h, u64::from(uncollapsed_gp.is_some()));
        mix_u64(&mut h, u64::from(*has_log_sum_exp));
        mix_u64(&mut h, u64::from(source_density.is_some()));
        mix_u64(&mut h, u64::from(peeled_source_density.is_some()));
        mix_u64(&mut h, u64::from(*peeled_density_from_graph));

        match affine_peel {
            None => mix_u64(&mut h, 0),
            Some(peel) => {
                mix_u64(&mut h, 1);
                let AffinePeel {
                    dim: p_dim,
                    matrix_a,
                    matrix_a_inv,
                    shift_b,
                    log_abs_det_a,
                    peeled_var,
                } = peel;
                mix_u64(&mut h, *p_dim as u64);
                mix_u64(&mut h, matrix_a.len() as u64);
                for &v in matrix_a {
                    mix_u64(&mut h, v.to_bits());
                }
                mix_u64(&mut h, matrix_a_inv.len() as u64);
                for &v in matrix_a_inv {
                    mix_u64(&mut h, v.to_bits());
                }
                mix_u64(&mut h, shift_b.len() as u64);
                for &v in shift_b {
                    mix_u64(&mut h, v.to_bits());
                }
                mix_u64(&mut h, log_abs_det_a.to_bits());
                mix_bytes(&mut h, peeled_var.as_bytes());
            }
        }

        mix_u64(&mut h, graph.dim() as u64);
        mix_u64(&mut h, graph.blocks().len() as u64);
        for b in graph.blocks() {
            let VarBlock {
                name,
                ty,
                shape,
                con_offset,
                con_dim,
                unc_offset,
                unc_dim,
                disc_offset,
                replicated,
                labels,
            } = b;
            mix_bytes(&mut h, name.as_bytes());
            match ty {
                VarType::Continuous => mix_u64(&mut h, 1),
                VarType::Constrained(c) => {
                    mix_u64(&mut h, 2);
                    match c {
                        SupportConstraint::LowerBound(lo) => {
                            mix_u64(&mut h, 1);
                            mix_u64(&mut h, lo.to_bits());
                        }
                        SupportConstraint::UpperBound(hi) => {
                            mix_u64(&mut h, 2);
                            mix_u64(&mut h, hi.to_bits());
                        }
                        SupportConstraint::Bounded { lo, hi } => {
                            mix_u64(&mut h, 3);
                            mix_u64(&mut h, lo.to_bits());
                            mix_u64(&mut h, hi.to_bits());
                        }
                        SupportConstraint::Ordered => mix_u64(&mut h, 4),
                        SupportConstraint::Simplex => mix_u64(&mut h, 5),
                    }
                }
                VarType::Ordinal { lo, hi } => {
                    mix_u64(&mut h, 3);
                    mix_u64(&mut h, (*lo).cast_unsigned());
                    mix_u64(&mut h, (*hi).cast_unsigned());
                }
                VarType::Categorical { k } => {
                    mix_u64(&mut h, 4);
                    mix_u64(&mut h, *k as u64);
                }
                VarType::DiracAtom { slab_scale } => {
                    mix_u64(&mut h, 5);
                    mix_u64(&mut h, slab_scale.to_bits());
                }
            }
            mix_u64(&mut h, *con_offset as u64);
            mix_u64(&mut h, *con_dim as u64);
            mix_u64(&mut h, *unc_offset as u64);
            mix_u64(&mut h, *unc_dim as u64);
            mix_u64(&mut h, disc_offset.map_or(u64::MAX, |o| o as u64));
            mix_u64(&mut h, u64::from(*replicated));
            mix_u64(&mut h, shape.len() as u64);
            for &s in shape {
                mix_u64(&mut h, s as u64);
            }
            mix_u64(&mut h, labels.len() as u64);
            for lbl in labels {
                mix_bytes(&mut h, lbl.as_bytes());
            }
        }

        mix_u64(&mut h, graph.plates().len() as u64);
        for p in graph.plates() {
            let Plate {
                id,
                count,
                local_vars,
                shared_vars,
                instance_factors,
            } = p;
            mix_u64(&mut h, *id as u64);
            mix_u64(&mut h, *count as u64);
            mix_u64(&mut h, local_vars.len() as u64);
            for lv in local_vars {
                mix_u64(&mut h, lv.len() as u64);
                for &v in lv {
                    mix_u64(&mut h, v as u64);
                }
            }
            mix_u64(&mut h, shared_vars.len() as u64);
            for &v in shared_vars {
                mix_u64(&mut h, v as u64);
            }
            mix_u64(&mut h, instance_factors.len() as u64);
            for ifs in instance_factors {
                mix_u64(&mut h, ifs.len() as u64);
                for &fi in ifs {
                    mix_u64(&mut h, fi as u64);
                }
            }
        }

        mix_u64(&mut h, graph.factors().len() as u64);
        for f in graph.factors() {
            let FactorNode {
                label,
                kind,
                tape,
                args,
                slots,
                scope,
            } = f;
            mix_bytes(&mut h, label.as_bytes());
            mix_bytes(&mut h, kind.name().as_bytes());
            match kind {
                FactorKind::Normal
                | FactorKind::StdNormal
                | FactorKind::StudentT
                | FactorKind::Gamma
                | FactorKind::Beta
                | FactorKind::Cauchy
                | FactorKind::LogNormal
                | FactorKind::InvGamma
                | FactorKind::Exponential
                | FactorKind::Expression => mix_u64(&mut h, 0),
                FactorKind::OpaqueLeaf(op) => {
                    let OpaqueLeafSpec {
                        name: op_name,
                        handle,
                    } = op;
                    mix_u64(&mut h, 1);
                    mix_bytes(&mut h, op_name.as_bytes());
                    // External `Arc<dyn OpaqueDensity>` callbacks cannot be content-hashed
                    // (and are strictly rejected by `verify_and_attach_ess_asis_gp` /
                    // `has_verified_ess_asis_gp`); never hash pointer addresses.
                    mix_u64(&mut h, u64::from(handle.is_some()));
                }
                FactorKind::CompiledOpaque(op) => {
                    mix_u64(&mut h, 12);
                    mix_bytes(&mut h, op.name.as_bytes());
                    match op.eval() {
                        None => mix_u64(&mut h, 0),
                        Some(ev) => {
                            mix_u64(&mut h, 1);
                            mix_u64(&mut h, ev.structural_fingerprint());
                        }
                    }
                }
                FactorKind::Poisson { k } => {
                    mix_u64(&mut h, 2);
                    mix_u64(&mut h, *k);
                }
                FactorKind::PoissonLog { k } => {
                    mix_u64(&mut h, 13);
                    mix_u64(&mut h, *k);
                }
                FactorKind::BernoulliLogit { y } => {
                    mix_u64(&mut h, 3);
                    mix_u64(&mut h, u64::from(*y));
                }
                FactorKind::OrderedLogistic { k, n_cat }
                | FactorKind::OrderedProbit { k, n_cat }
                | FactorKind::Categorical { k, n_cat }
                | FactorKind::CategoricalLogit { k, n_cat } => {
                    mix_u64(&mut h, 4);
                    mix_u64(&mut h, *k as u64);
                    mix_u64(&mut h, *n_cat as u64);
                }
                FactorKind::Multinomial { counts } | FactorKind::MultinomialLogit { counts } => {
                    mix_u64(&mut h, 5);
                    mix_u64(&mut h, counts.len() as u64);
                    for &c in counts {
                        mix_u64(&mut h, c);
                    }
                }
                FactorKind::Binomial { y, n } | FactorKind::BinomialLogit { y, n } => {
                    mix_u64(&mut h, 6);
                    mix_u64(&mut h, *y);
                    mix_u64(&mut h, *n);
                }
                FactorKind::WienerFirstPassage { rt, boundary } => {
                    mix_u64(&mut h, 7);
                    mix_u64(&mut h, rt.to_bits());
                    mix_u64(&mut h, *boundary as u64);
                }
                FactorKind::WienerSurvival { rt } => {
                    mix_u64(&mut h, 8);
                    mix_u64(&mut h, rt.to_bits());
                }
                FactorKind::LogBarrier { n } => {
                    mix_u64(&mut h, 9);
                    mix_u64(&mut h, n.to_bits());
                }
                FactorKind::SelectExpression { cmp } => {
                    mix_u64(&mut h, 10);
                    mix_u64(&mut h, *cmp as u64);
                }
                FactorKind::CondBranchExpression(spec) => {
                    let crate::graph::CondBranchFactorSpec {
                        cmp,
                        scale,
                        n_captured,
                        then_tape,
                        then_root,
                        else_tape,
                        else_root,
                    } = spec.as_ref();
                    mix_u64(&mut h, 14);
                    mix_u64(&mut h, *cmp as u64);
                    mix_u64(&mut h, scale.to_bits());
                    mix_u64(&mut h, *n_captured as u64);
                    mix_u64(&mut h, u64::from(*then_root));
                    mix_u64(&mut h, u64::from(*else_root));
                    for sub_tape in [then_tape, else_tape] {
                        mix_u64(&mut h, sub_tape.nodes.len() as u64);
                        for node in &sub_tape.nodes {
                            match *node {
                                TNode::Const(c) => {
                                    mix_u64(&mut h, 1);
                                    mix_u64(&mut h, c.to_bits());
                                }
                                TNode::Slot(s) => {
                                    mix_u64(&mut h, 2);
                                    mix_u64(&mut h, s as u64);
                                }
                                TNode::Hole => mix_u64(&mut h, 3),
                                TNode::Un(op, a) => {
                                    mix_u64(&mut h, 4);
                                    let mut oh = FastHasher::default();
                                    std::hash::Hash::hash(&op, &mut oh);
                                    mix_u64(&mut h, oh.finish());
                                    mix_u64(&mut h, u64::from(a));
                                }
                                TNode::Bin(op, a, b) => {
                                    mix_u64(&mut h, 5);
                                    let mut oh = FastHasher::default();
                                    std::hash::Hash::hash(&op, &mut oh);
                                    mix_u64(&mut h, oh.finish());
                                    mix_u64(&mut h, u64::from(a));
                                    mix_u64(&mut h, u64::from(b));
                                }
                            }
                        }
                    }
                }
                FactorKind::AggregatedCell(_)
                | FactorKind::LinearGaussian(_)
                | FactorKind::MultiNormalPrec(_)
                | FactorKind::FiniteDiscreteTable(_)
                | FactorKind::GaussianMarginal(_)
                | FactorKind::DiscreteMarginal(_)
                | FactorKind::OrderedPrefixMarginal(_) => {
                    mix_u64(&mut h, 11);
                    if let Ok(bytes) = serde_json::to_vec(kind) {
                        mix_bytes(&mut h, &bytes);
                    }
                }
            }
            mix_u64(&mut h, slots.len() as u64);
            for &s in slots {
                mix_u64(&mut h, s as u64);
            }
            mix_u64(&mut h, scope.len() as u64);
            for &s in scope {
                mix_u64(&mut h, s as u64);
            }
            mix_u64(&mut h, args.len() as u64);
            for &a in args {
                mix_u64(&mut h, u64::from(a));
            }
            mix_u64(&mut h, tape.nodes.len() as u64);
            for node in &tape.nodes {
                match *node {
                    TNode::Const(c) => {
                        mix_u64(&mut h, 1);
                        mix_u64(&mut h, c.to_bits());
                    }
                    TNode::Slot(s) => {
                        mix_u64(&mut h, 2);
                        mix_u64(&mut h, s as u64);
                    }
                    TNode::Hole => mix_u64(&mut h, 3),
                    TNode::Un(op, a) => {
                        mix_u64(&mut h, 4);
                        let mut oh = FastHasher::default();
                        std::hash::Hash::hash(&op, &mut oh);
                        mix_u64(&mut h, oh.finish());
                        mix_u64(&mut h, u64::from(a));
                    }
                    TNode::Bin(op, a, b) => {
                        mix_u64(&mut h, 5);
                        let mut oh = FastHasher::default();
                        std::hash::Hash::hash(&op, &mut oh);
                        mix_u64(&mut h, oh.finish());
                        mix_u64(&mut h, u64::from(a));
                        mix_u64(&mut h, u64::from(b));
                    }
                }
            }
        }
        h
    }

    /// Returns `true` iff this [`ModelGraph`] carries an [`EssAsisGpSpec`] with
    /// [`EssAsisProvenance::CompilerVerified`] whose bound structural fingerprint still
    /// matches [`Self::structural_fingerprint`], is unpeeled & uncollapsed, and contains
    /// zero external [`FactorKind::OpaqueLeaf`] callbacks.
    #[must_use]
    pub fn has_verified_ess_asis_gp(&self) -> bool {
        self.affine_peel.is_none()
            && !self.requires_affine_peel
            && self.uncollapsed_gp.is_none()
            && !self
                .graph
                .factors()
                .iter()
                .any(|f| matches!(f.kind, FactorKind::OpaqueLeaf(_)))
            && self.ess_asis_gp.as_ref().is_some_and(|spec| {
                spec.is_compiler_verified()
                    && !spec.requires_affine_peel
                    && spec.graph_fingerprint == Some(self.structural_fingerprint())
            })
    }

    /// Structurally AND semantically verify a candidate [`EssAsisGpSpec`] against `self.graph`
    /// and attach it bound to [`Self::structural_fingerprint`]:
    /// 1. Rejects peeled (`affine_peel.is_some()` / `requires_affine_peel`), collapsed
    ///    (`uncollapsed_gp.is_some()`), empty, modifier-bearing, or external-callback-bearing
    ///    graphs (ANY [`FactorKind::OpaqueLeaf`] is unconditionally rejected so external
    ///    `dyn OpaqueDensity` callbacks with potential interior mutability can never enter a
    ///    verified ESS+ASIS graph).
    /// 2. Verifies valid coordinate partition, expression tape slot/root bounds, and bit-for-bit
    ///    `phi_prior_graph` parity against every non-latent factor of `self.graph`.
    /// 3. Verifies exclusive structural coverage of latent-touching factors: exactly one pure
    ///    immutable [`FactorKind::CompiledOpaque`] GP prior (`mv_normal` or `mv_normal_chol`)
    ///    owned by `numenomics-ir`, plus exact observation likelihood factors (`PoissonLog`,
    ///    `BernoulliLogit`, `BinomialLogit`, `StudentT`, `Normal`, etc.) verifying observation
    ///    constants (`k`, `y`, `n`), with zero extra potentials.
    /// 4. Verifies exact **multi-scale numerical equivalence** (offset-independent centered
    ///    tolerance `1e-9`) between `spec`'s joint density and `self.graph`'s direct evaluation
    ///    (compiled non-opaque factors + immutable [`CompiledSubDensity`] evaluators + block
    ///    bijector Jacobians) across small (`|f| <= 0.45`), medium (`|f| ~ 2.5`), wide
    ///    (`|f| ~ 12.0`), and per-coordinate probes.
    ///
    /// # Errors
    /// Returns a human-readable structural or semantic rejection reason if ANY check fails;
    /// `self.ess_asis_gp` is left untouched on error.
    pub fn verify_and_attach_ess_asis_gp(&mut self, mut spec: EssAsisGpSpec) -> Result<(), String> {
        if self.affine_peel.is_some() || self.requires_affine_peel || spec.requires_affine_peel {
            return Err(
                "ESS+ASIS requires an unpeeled ModelGraph (affine_peel must be None)".into(),
            );
        }
        if self.uncollapsed_gp.is_some() {
            return Err("ModelGraph already owns a conjugate UncollapsedGpSpec".into());
        }
        if self.dim != self.graph.dim() {
            return Err(format!(
                "ModelGraph dim {} != FactorGraph dim {}",
                self.dim,
                self.graph.dim()
            ));
        }
        if self.graph.factors().is_empty() {
            return Err("FactorGraph has no factors to structurally verify".into());
        }
        if let Some(op_f) = self
            .graph
            .factors()
            .iter()
            .find(|f| matches!(f.kind, FactorKind::OpaqueLeaf(_)))
        {
            return Err(format!(
                "ModelGraph contains external OpaqueLeaf factor `{}`; verified ESS+ASIS accepts only pure immutable numenomics-ir factors",
                op_f.label
            ));
        }
        if spec.has_unsupported_modifiers {
            return Err("spec reports unsupported distribution modifiers".into());
        }
        if !spec.is_valid_partition(self.dim) {
            return Err("spec coordinates do not partition 0..dim".into());
        }
        if !spec.validate_expr_tapes() {
            return Err("spec scalar expression tapes failed slot/bounds validation".into());
        }
        let compiled_phi = CompiledDensity::compile(&spec.phi_prior_graph)
            .map_err(|e| format!("phi_prior_graph failed compilation: {e}"))?;
        if compiled_phi.dim() != spec.phi_coords.len() {
            return Err(format!(
                "phi_prior_graph dim {} != d_phi {}",
                compiled_phi.dim(),
                spec.phi_coords.len()
            ));
        }

        let latent_set: HashSet<usize> = spec.latent_coords.iter().copied().collect();
        let latent_pos: HashMap<usize, usize> = spec
            .latent_coords
            .iter()
            .enumerate()
            .map(|(i, &c)| (c, i))
            .collect();
        let phi_pos: HashMap<usize, usize> = spec
            .phi_coords
            .iter()
            .enumerate()
            .map(|(k, &c)| (c, k))
            .collect();

        // 1. Verify ALL non-latent factors in `self.graph` match `spec.phi_prior_graph` bit-for-bit.
        let mut phi_graph_factors = Vec::new();
        let mut latent_graph_factors = Vec::new();
        for f in self.graph.factors() {
            if f.scope.iter().any(|c| latent_set.contains(c)) {
                latent_graph_factors.push(f);
            } else {
                phi_graph_factors.push(f);
            }
        }
        if phi_graph_factors.len() != spec.phi_prior_graph.factors().len() {
            return Err(format!(
                "non-latent factor count {} != phi_prior_graph factor count {}",
                phi_graph_factors.len(),
                spec.phi_prior_graph.factors().len()
            ));
        }
        for (gf, pf) in phi_graph_factors
            .iter()
            .zip(spec.phi_prior_graph.factors().iter())
        {
            if matches!(
                gf.kind,
                FactorKind::OpaqueLeaf(_) | FactorKind::CompiledOpaque(_)
            ) {
                return Err(format!(
                    "non-latent factor `{}` is opaque and cannot be verified",
                    gf.label
                ));
            }
            if gf.label != pf.label
                || gf.kind.name() != pf.kind.name()
                || gf.args.len() != pf.args.len()
            {
                return Err(format!(
                    "non-latent factor `{}` does not match phi_prior_graph factor `{}`",
                    gf.label, pf.label
                ));
            }
            for (&ga, &pa) in gf.args.iter().zip(pf.args.iter()) {
                if !tape_nodes_match_remapped(&gf.tape, ga, &pf.tape, pa, &phi_pos) {
                    return Err(format!(
                        "non-latent factor `{}` tape disagrees with phi_prior_graph",
                        gf.label
                    ));
                }
            }
        }

        // 2. Verify ALL latent-touching factors consist strictly of:
        //    - exactly ONE pure immutable `CompiledOpaque` GP prior factor (`mv_normal` or
        //      `mv_normal_chol`) with a live `CompiledSubDensity` covering all `latent_coords`,
        //      AND
        //    - exact non-opaque observation likelihood factors matching `spec.likelihood`
        //      (verifying exact observation constants `k`, `y`, `n`) covering all `latent_coords`,
        //    with ZERO external `OpaqueLeaf` callbacks and ZERO extra latent potentials.
        let expected_prior_opaque = match spec.prior_param {
            EssAsisPriorParam::Covariance => "mv_normal",
            EssAsisPriorParam::Cholesky => "mv_normal_chol",
        };
        let mut prior_count = 0_usize;
        let mut lik_covered = HashSet::with_capacity(spec.n_latent);

        for gf in latent_graph_factors {
            let touched_latent: Vec<usize> = gf
                .scope
                .iter()
                .copied()
                .filter(|c| latent_set.contains(c))
                .collect();

            if let FactorKind::CompiledOpaque(op) = &gf.kind
                && op.name == expected_prior_opaque
            {
                if op.eval().is_none() {
                    return Err(format!(
                        "GP prior compiled-opaque factor `{}` has no evaluator for semantic verification",
                        gf.label
                    ));
                }
                if touched_latent.len() != spec.n_latent {
                    return Err(format!(
                        "GP prior factor `{}` covers {} latent coords, expected {}",
                        gf.label,
                        touched_latent.len(),
                        spec.n_latent
                    ));
                }
                prior_count += 1;
                continue;
            }

            let matched_lik = match &spec.likelihood {
                EssAsisLikelihoodSpec::PoissonLog { counts, .. } => match &gf.kind {
                    FactorKind::PoissonLog { k } => {
                        touched_latent.len() == 1
                            && latent_pos
                                .get(&touched_latent[0])
                                .is_some_and(|&i| (*k as f64).to_bits() == counts[i].to_bits())
                    }
                    _ => false,
                },
                EssAsisLikelihoodSpec::BinomialLogit {
                    successes, trials, ..
                } => match &gf.kind {
                    FactorKind::BinomialLogit { y, n } => {
                        touched_latent.len() == 1
                            && latent_pos.get(&touched_latent[0]).is_some_and(|&i| {
                                (*y as f64).to_bits() == successes[i].to_bits()
                                    && (*n as f64).to_bits() == trials[i].to_bits()
                            })
                    }
                    _ => false,
                },
                EssAsisLikelihoodSpec::BernoulliLogit { y, .. } => match &gf.kind {
                    FactorKind::BernoulliLogit { y: fy } => {
                        touched_latent.len() == 1
                            && latent_pos
                                .get(&touched_latent[0])
                                .is_some_and(|&i| *fy == (y[i].to_bits() == 1.0_f64.to_bits()))
                    }
                    _ => false,
                },
                EssAsisLikelihoodSpec::StudentT { .. } => {
                    matches!(&gf.kind, FactorKind::StudentT)
                }
                EssAsisLikelihoodSpec::Normal { .. } => {
                    matches!(&gf.kind, FactorKind::Normal)
                }
            };
            if !matched_lik {
                return Err(format!(
                    "unexpected or non-evaluable latent factor `{}` ({}) not matched by EssAsisGpSpec",
                    gf.label,
                    gf.kind.name()
                ));
            }
            // Every latent coordinate must be covered at most once by the likelihood
            // (either plated 1-per-site or a single vectorized factor over all N sites).
            if touched_latent.len() != 1 && touched_latent.len() != spec.n_latent {
                return Err(format!(
                    "likelihood factor `{}` touches {} latent coords (expected 1 or {})",
                    gf.label,
                    touched_latent.len(),
                    spec.n_latent
                ));
            }
            for c in touched_latent {
                if !lik_covered.insert(c) {
                    return Err(format!(
                        "duplicate likelihood factor touching latent coordinate {c}"
                    ));
                }
            }
        }

        if prior_count != 1 {
            return Err(format!(
                "expected exactly 1 `{expected_prior_opaque}` prior factor, found {prior_count}"
            ));
        }
        if lik_covered.len() != spec.n_latent {
            return Err(format!(
                "likelihood factors covered {}/{} latent coordinates",
                lik_covered.len(),
                spec.n_latent
            ));
        }

        // 3. Multi-scale numerical semantic equivalence check between `spec` and `self.graph`
        //    (compiled non-opaque factors + immutable `CompiledOpaque` evaluators + block bijectors).
        verify_ess_asis_spec_matches_factor_graph(&self.graph, &spec, &compiled_phi)?;

        let fp = self.structural_fingerprint();
        spec.provenance = EssAsisProvenance::CompilerVerified;
        spec.graph_fingerprint = Some(fp);
        self.ess_asis_gp = Some(spec);
        Ok(())
    }

    /// Return a clone retaining ONLY a compiler-verified [`Self::ess_asis_gp`] specification
    /// ([`EssAsisProvenance::CompilerVerified`]) whose structural fingerprint still matches
    /// this [`ModelGraph`], with all other unverified graph-derived certificates stripped.
    ///
    /// Returns `None` when `ess_asis_gp` is absent, requires an affine peel, lacks
    /// [`EssAsisProvenance::CompilerVerified`], or has an invalid structural fingerprint.
    #[must_use]
    pub fn compiler_verified_ess_asis_only_clone(&self) -> Option<Self> {
        if self.requires_affine_peel || !self.has_verified_ess_asis_gp() {
            return None;
        }
        let ea = self
            .ess_asis_gp
            .as_ref()
            .filter(|e| !e.requires_affine_peel && e.is_compiler_verified())
            .cloned()?;
        let mut stripped = self.clone();
        stripped.affine_peel = None;
        stripped.requires_affine_peel = false;
        stripped.funnel_edges.clear();
        stripped.schur_blocks.clear();
        stripped.woodbury_blocks.clear();
        stripped.uncollapsed_gp = None;
        stripped.sv_tridiag_transport = None;
        stripped.bym2_guarded_transport = None;
        stripped.ess_asis_gp = Some(ea);
        debug_assert!(stripped.has_verified_ess_asis_gp());
        Some(stripped)
    }

    /// Return a clone retaining ONLY a certified global diffeomorphism transport
    /// ([`Self::sv_tridiag_transport`], with all graph-derived collapse/peel/funnel certificates
    /// stripped).
    ///
    /// Safe under `require_certified_lift` when `graph` contains opaque leaves because the
    /// transport is a pure change of variables around the exact oracle target rather than a
    /// replacement density.
    #[must_use]
    pub fn sv_transport_only_clone(&self) -> Option<Self> {
        let sv = self.sv_tridiag_transport.as_ref()?;
        if sv.requires_affine_peel || self.requires_affine_peel {
            return None;
        }
        let mut stripped = self.clone();
        stripped.affine_peel = None;
        stripped.requires_affine_peel = false;
        stripped.funnel_edges.clear();
        stripped.schur_blocks.clear();
        stripped.woodbury_blocks.clear();
        stripped.uncollapsed_gp = None;
        stripped.sv_tridiag_transport = Some(sv.clone());
        stripped.bym2_guarded_transport = None;
        stripped.ess_asis_gp = None;
        Some(stripped)
    }

    /// Audit provenance of the compiled density returned by [`Self::compile_density`]
    /// (`peeled == false`) or [`Self::compile_peeled_density`] (`peeled == true`).
    #[must_use]
    pub fn density_audit_provenance(&self, peeled: bool) -> DensityAuditProvenance {
        if peeled {
            if self.affine_peel.is_none() {
                return DensityAuditProvenance::Unverified;
            }
            match &self.peeled_source_density {
                Some(Ok(_)) if self.peeled_density_from_graph => {
                    DensityAuditProvenance::DirectFromGraph
                }
                Some(Ok(_)) => DensityAuditProvenance::IndependentSourceLift,
                None if !self.graph.factors().is_empty() && !self.graph.has_opaque() => {
                    DensityAuditProvenance::DirectFromGraph
                }
                Some(Err(_)) | None => DensityAuditProvenance::Unverified,
            }
        } else {
            if self.source_density.is_some() {
                return DensityAuditProvenance::IndependentSourceLift;
            }
            if self.requires_affine_peel
                || self.graph.factors().is_empty()
                || self.graph.has_opaque()
                || !self.graph.blocks().iter().all(|b| b.ty.is_elementwise())
            {
                return DensityAuditProvenance::Unverified;
            }
            match self
                .graph_compiled_density
                .get_or_init(|| CompiledDensity::compile(&self.graph))
            {
                Ok(_) => DensityAuditProvenance::DirectFromGraph,
                Err(_) => DensityAuditProvenance::Unverified,
            }
        }
    }

    /// `true` iff [`Self::compile_density`] (for `peeled == false`) or
    /// [`Self::compile_peeled_density`] (for `peeled == true`) compiles directly from
    /// [`Self::graph`] rather than from a separately supplied or source-level density.
    #[must_use]
    pub fn compiled_density_from_graph(&self, peeled: bool) -> bool {
        self.density_audit_provenance(peeled) == DensityAuditProvenance::DirectFromGraph
    }

    /// Compile the model's log-density over its unconstrained coordinates.
    ///
    /// # Errors
    /// Returns the reason if some part of the model is not covered or if the graph is in
    /// post-affine-peel coordinates without an independent unpeeled source density.
    pub fn compile_density(&self) -> Result<CompiledDensity, String> {
        match &self.source_density {
            Some(density) => density.get_or_compile(),
            None if self.requires_affine_peel => Err(
                "unpeeled density unavailable: ModelGraph::graph is in post-affine-peel coordinates"
                    .into(),
            ),
            None => self
                .graph_compiled_density
                .get_or_init(|| {
                    if self.graph.factors().is_empty() {
                        Err("a model without factors".into())
                    } else {
                        CompiledDensity::compile(&self.graph)
                    }
                })
                .clone(),
        }
    }

    /// Compile the model's log-density directly in post-affine-peel coordinates
    /// `u = A * z + b`, omitting the leading `A * z + b` matrix-vector product.
    ///
    /// Returns `None` when [`Self::affine_peel`] is `None`.
    #[must_use]
    pub fn compile_peeled_density(&self) -> Option<Result<CompiledDensity, String>> {
        self.affine_peel.as_ref()?;
        match &self.peeled_source_density {
            Some(density) => Some(density.clone()),
            None if self.graph.factors().is_empty() => Some(Err("a model without factors".into())),
            None => Some(CompiledDensity::compile(&self.graph)),
        }
    }

    /// Apply this graph's certified funnel DAG forward (`v -> u`).
    pub fn funnel_forward(&self, v: &[f64], u: &mut [f64], scratch: &mut TapeScratch) -> f64 {
        apply_funnel_forward(&self.funnel_edges, v, u, scratch)
    }

    /// Apply this graph's certified funnel DAG inversely (`u -> v`).
    pub fn funnel_inverse(&self, u: &[f64], v: &mut [f64], scratch: &mut TapeScratch) -> f64 {
        apply_funnel_inverse(&self.funnel_edges, u, v, scratch)
    }

    /// Compute the exact reverse-topological VJP pullback through this graph's funnel DAG.
    pub fn funnel_vjp(
        &self,
        u: &[f64],
        grad_lp_u: &[f64],
        grad_v: &mut [f64],
        adj_u: &mut [f64],
        scratch: &mut TapeScratch,
    ) {
        apply_funnel_vjp(&self.funnel_edges, u, grad_lp_u, grad_v, adj_u, scratch);
    }
}

/// Whether [`CompiledDensity::compile`] covers `graph` and gives a program about as small as
/// the source. A graph spells out every factor on its own, so quantities that all observations
/// share, such as a trend over time, show as long tapes.
pub(super) fn compiles_well(graph: &FactorGraph) -> bool {
    let nodes: usize = graph.factors().iter().map(|f| f.tape.len()).sum();
    !graph.has_opaque()
        && nodes <= MAX_NODES_PER_FACTOR * graph.factors().len()
        && graph.blocks().iter().all(|b| b.ty.is_elementwise())
}

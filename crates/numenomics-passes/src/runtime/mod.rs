//! Data-load sufficient statistics, fast reduced-space evaluator (`Posterior`/`Evaluator`),
//! and exact Gaussian conditional reconstruction kernel `K(q, seed)` for Gate 2.

pub(crate) mod bijectors;
mod collapsed_core;
mod dense_gp;
mod hmm;
pub mod kronecker_gp;
mod logquad_mv;
mod logquad_scalar;
mod model_graph;
mod non_center;
mod priors;

use crate::helmert_collapse::helmert_conditional_redraw_moments;
use crate::helmert_zero_mean::helmert_zero_mean_prior_sd;
use bijectors::{VarBijector, resolve_var_bijector};
pub use collapsed_core::{
    Pass4CollapsedCore1D, Pass4CollapsedGroup, Pass4CollapsedMu, Pass4ScalePrior1D,
};
use dense_gp::{
    DenseGpBlock, DenseGpMatheronScratch, DenseGpScratch, bind_dense_gp_block,
    dense_gp_block_val_grad, dense_gp_conditional_factor, dense_gp_conditional_moments,
    reconstruct_dense_gp_matheron, reconstruct_dense_gp_matheron_into,
};
use hmm::{
    HmmBlock, HmmScratch, bind_hmm_blocks, ffbs_sample, ffbs_sample_with_scratch,
    hmm_forward_val_grad,
};
pub use hmm::{
    HmmDeletionEvaluator, hmm_pointwise_deletion_log_lik,
    hmm_pointwise_deletion_log_lik_for_elimination, hmm_pointwise_deletion_log_lik_from_emissions,
};
use kronecker_gp::{
    KroneckerGpBlock, KroneckerGpScratch, bind_kronecker_gp_block, kronecker_gp_block_val_grad,
    kronecker_gp_conditional_moments, reconstruct_kronecker_gp_into,
};
use logquad_mv::{
    BlockDiagMvStats, BlockDiagNcMvStats, bind_mv_block, bind_nc_mv_block, mv_block_val_grad,
    mv_conditional_moments, nc_mv_block_val_grad, nc_mv_conditional_moments, reconstruct_mv_block,
    reconstruct_mv_block_into, reconstruct_nc_mv_block, reconstruct_nc_mv_block_into,
};
use logquad_scalar::{
    BlockSuffStats, GroupMarginal, IidNormalObs, bind_1d_blocks, bind_iid_normal_obs_factor,
};
use non_center::{NonCenterBlock, NonCenterObsFactor, bind_nc_obs_factor};
use priors::{
    PriorFactor, PriorKind, ScalarParamRef, certified_marginal_kernels, const_f64,
    extract_plate_gather_var, extract_var_ref, has_scalar_prior, is_fatal_data_bind_error,
    resolve_dirichlet_alpha, resolve_scalar_expr, scalar_prior_val_grad,
};

use crate::lower_density::{
    ConjugateReconBlock, EmitsEvaluator, LoweredDensity, compile_emits_evaluator,
    lower_post_constrained,
};
use crate::plan::{CompiledPlan, CoordinateSpace, resolve_dim_len_checked};
use numenomics_cert::{CertWitness, ConjugateFamily};
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::special::{HALF_LN_2PI, LN_PI, digamma, lgamma, sigmoid, softplus};
use numenomics_ir::sparse_gaussian::SparseGaussianWorkspace;
use numenomics_ir::{CirculantFaultKind, DensityScratch, ProgramScratch};
use numenomics_model::{
    Atom, BijectorKind, DistFamily, Draw, Evaluator, ExprKind, FactorId, FactorKind, Facts,
    FaultKind, Layout, Outcome, Posterior, Support, VarId, VarLayout,
};
use std::collections::{BTreeMap, BTreeSet};

/// Prefix for structured `Facts::notes` entries identifying Pass 5 non-centering auxiliaries.
pub const PASS5_AUX_FACT_PREFIX: &str = "pass5_aux:";

/// Extracts the exact set of Pass 5 non-centering auxiliary variable names recorded in `facts`.
#[must_use]
pub fn pass5_auxiliary_names(facts: &Facts) -> BTreeSet<String> {
    facts
        .notes
        .iter()
        .filter_map(|note| note.strip_prefix(PASS5_AUX_FACT_PREFIX).map(str::to_owned))
        .collect()
}

fn build_posterior_facts(plan: &CompiledPlan, data: &BoundData) -> Facts {
    let mut notes = Vec::with_capacity(
        1 + plan.non_centerings.len()
            + plan.partial_centerings.len()
            + plan.thin_qr_rewrites.len()
            + plan.circulant_gp_rewrites.len()
            + 2 * plan.helmert_collapses.len()
            + plan.helmert_zero_means.len(),
    );
    notes.push(plan.explain(&data.dim_sizes));
    for cg in &plan.circulant_gp_rewrites {
        notes.push(format!("{PASS5_AUX_FACT_PREFIX}{}", cg.whitened_name));
    }
    for nc in &plan.non_centerings {
        notes.push(format!("{PASS5_AUX_FACT_PREFIX}{}", nc.non_centered_name));
    }
    for pc in &plan.partial_centerings {
        notes.push(format!("{PASS5_AUX_FACT_PREFIX}{}", pc.partial_name));
    }
    for qr in &plan.thin_qr_rewrites {
        notes.push(format!("{PASS5_AUX_FACT_PREFIX}{}", qr.theta_name));
    }
    for hc in &plan.helmert_collapses {
        notes.push(format!("{PASS5_AUX_FACT_PREFIX}{}", hc.mu_eff_name));
        notes.push(format!("{PASS5_AUX_FACT_PREFIX}{}", hc.u_zs_name));
    }
    for hz in &plan.helmert_zero_means {
        notes.push(format!("{PASS5_AUX_FACT_PREFIX}{}", hz.u_zs_name));
    }
    Facts {
        plate_count: plan.model.dims.len(),
        has_discrete_latents: false,
        notes,
    }
}

/// Precomputed data-bound representation of one certified Pass 5 Helmert intercept-mean collapse
/// (`mu + u[g] = mu_eff + u_zs[g]`) for exact fiberwise conditional redraw `m | mu_eff`.
#[derive(Debug, Clone)]
struct HelmertBlock {
    intercept_name: String,
    group_name: String,
    group_len: usize,
    mu_eff_offset: usize,
    u_zs_offset: usize,
    mu_0: ScalarParamRef,
    tau_0: ScalarParamRef,
    sigma: ScalarParamRef,
    non_centered_zs: bool,
}

/// Precomputed data-bound representation of one certified Pass 5 standalone Helmert `u - mean(u)`
/// dead-mean elimination (`u = m * 1 + u_zs`, `m ~ N(0, sigma^2 / K)`).
#[derive(Debug, Clone)]
struct HelmertZeroMeanBlock {
    group_name: String,
    group_len: usize,
    u_zs_offset: usize,
    sigma: ScalarParamRef,
    non_centered_zs: bool,
}

impl HelmertZeroMeanBlock {
    fn validate_scale_and_sd_m(&self, theta: &[f64]) -> Result<(f64, f64), String> {
        let sigma = self.sigma.eval(theta);
        if !(sigma > 0.0 && sigma.is_finite()) {
            return Err(format!(
                "Helmert zero-mean prior scale for `{}` must be strictly positive and finite (got {sigma})",
                self.group_name
            ));
        }
        let sd_m = helmert_zero_mean_prior_sd(sigma, self.group_len);
        if !(sd_m > 0.0 && sd_m.is_finite()) {
            return Err(format!(
                "Helmert zero-mean prior mean SD for `{}` must be strictly positive and finite (got {sd_m})",
                self.group_name
            ));
        }
        Ok((sigma, sd_m))
    }
}

/// Bound concrete data for executing a [`CompiledPlan`].
#[derive(Debug, Clone, Default)]
pub struct BoundData {
    /// Concrete sizes of dynamic dimensions.
    pub dim_sizes: BTreeMap<String, usize>,
    /// Real-valued data arrays keyed by variable name.
    pub reals: BTreeMap<String, Vec<f64>>,
    /// Integer / `IndexMap` data arrays keyed by variable name.
    pub ints: BTreeMap<String, Vec<i64>>,
}

impl BoundData {
    /// Creates an empty data bundle.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            dim_sizes: BTreeMap::new(),
            reals: BTreeMap::new(),
            ints: BTreeMap::new(),
        }
    }

    /// Returns `true` iff no dimensions, real data arrays, or integer data arrays are bound.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.dim_sizes.is_empty() && self.reals.is_empty() && self.ints.is_empty()
    }

    /// Binds a dynamic dimension size.
    #[must_use]
    pub fn with_dim(mut self, name: impl Into<String>, size: usize) -> Self {
        self.dim_sizes.insert(name.into(), size);
        self
    }

    /// Binds real data values.
    #[must_use]
    pub fn with_reals(mut self, name: impl Into<String>, vals: Vec<f64>) -> Self {
        self.reals.insert(name.into(), vals);
        self
    }

    /// Binds `usize` `IndexMap` entries.
    #[must_use]
    #[allow(clippy::cast_possible_wrap)]
    pub fn with_indices(mut self, name: impl Into<String>, indices: &[usize]) -> Self {
        self.ints
            .insert(name.into(), indices.iter().map(|&i| i as i64).collect());
        self
    }

    /// Binds integer data values (e.g., binary `0`/`1` or count observations).
    #[must_use]
    pub fn with_ints(mut self, name: impl Into<String>, vals: Vec<i64>) -> Self {
        self.ints.insert(name.into(), vals);
        self
    }
}

/// Mapping between unconstrained sampling coordinates `q` and constrained state `theta`.
#[derive(Debug, Clone)]
struct VarStorage {
    name: String,
    c_offset: usize,
    c_len: usize,
    u_offset: usize,
    u_len: usize,
    bijector: VarBijector,
}

/// Reusable per-thread scratch buffers for zero-allocation flat draw reconstruction via
/// [`ReducedPosterior::reconstruct_flat_into`].
#[derive(Debug, Default, Clone)]
pub struct ReconstructScratch {
    forward_prog: ProgramScratch,
    nc_prog: ProgramScratch,
    multi_obs_prog: ProgramScratch,
    nc_2d_prog: ProgramScratch,
    dynamic_block_prog: ProgramScratch,
    conjugate_prog: ProgramScratch,
    emits_prog: ProgramScratch,
    values: Vec<f64>,
    multi_obs_moments: Vec<f64>,
    nc_2d_params: Vec<f64>,
    nc_2d_eps: Vec<f64>,
    dynamic_block_params: Vec<f64>,
    dynamic_block_z: Vec<f64>,
    dynamic_block_x_perm: Vec<f64>,
    dynamic_block_ws: SparseGaussianWorkspace,
    conjugate_params: Vec<f64>,
    conjugate_log_g: Vec<f64>,
    emits_in: Vec<f64>,
    mv_work: Vec<f64>,
    mv_z: Vec<f64>,
    mv_mu: Vec<f64>,
    mv_tau: Vec<f64>,
    hmm_alpha: Vec<f64>,
    hmm_scratch: Vec<f64>,
    hmm_path: Vec<usize>,
    dense_gp_scratch: DenseGpMatheronScratch,
    kronecker_gp_scratch: KroneckerGpScratch,
}

/// Source specification for one contiguous segment of an original unconstrained parameter vector.
#[derive(Clone, Debug)]
pub enum FlatUncSource {
    /// Copy directly from reduced unconstrained coordinates `q[offset..offset + len]`.
    SurvivingQ {
        /// Start offset inside reduced `q`.
        offset: usize,
        /// Number of scalar elements.
        len: usize,
    },
    /// Copy from a reconstructed real-support variable named `var_name`.
    Reconstructed {
        /// Original parameter name in `Draw::values`.
        var_name: String,
        /// Expected scalar element count.
        len: usize,
    },
}

#[derive(Clone, Debug)]
struct FlatOutputSlot {
    buf_index: usize,
    name: String,
}

#[derive(Clone, Copy, Debug)]
enum CompiledUncCopy {
    FromQ { q_offset: usize, len: usize },
    FromBuf { buf_offset: usize, len: usize },
}

#[derive(Clone, Debug)]
struct CheckedEmitSlice {
    offset: usize,
    len: usize,
    fallback_offset: Option<usize>,
    name: String,
}

/// Precomputed integer-indexed plan for zero-allocation flat draw reconstruction via
/// [`ReducedPosterior::reconstruct_flat_into`].
#[derive(Clone, Debug)]
pub struct FlatReconstructPlan {
    theta_buf_len: usize,
    total_buf_len: usize,
    nc_recon_offset: usize,
    nc_block_offsets: Vec<usize>,
    block_offsets: Vec<usize>,
    multi_obs_offsets: Vec<usize>,
    nc_2d_offsets: Vec<usize>,
    mv_block_offsets: Vec<usize>,
    nc_mv_block_offsets: Vec<usize>,
    dense_gp_block_offsets: Vec<usize>,
    kronecker_gp_block_offsets: Vec<Option<usize>>,
    helmert_block_offsets: Vec<(usize, usize)>,
    helmert_zero_mean_block_offsets: Vec<usize>,
    dynamic_block_offsets: Vec<usize>,
    conjugate_block_offsets: Vec<usize>,
    hmm_block_offsets: Vec<usize>,
    run_emits: bool,
    emits_input_ranges: Vec<(usize, usize)>,
    emits_out_offset: usize,
    checked_emit_slices: Vec<CheckedEmitSlice>,
    output_slots: Vec<FlatOutputSlot>,
    unc_copies: Vec<CompiledUncCopy>,
    unc_dim: usize,
}

impl FlatReconstructPlan {
    /// Number of scalar columns written to `out_row` by [`ReducedPosterior::reconstruct_flat_into`].
    #[must_use]
    pub fn out_dim(&self) -> usize {
        self.output_slots.len()
    }

    /// Number of scalar columns written to `out_unc` by [`Self::copy_unconstrained_into`].
    #[must_use]
    pub const fn unconstrained_dim(&self) -> usize {
        self.unc_dim
    }

    /// Extracts the original unconstrained row into `out_unc` using the values already
    /// populated in `scratch` by [`ReducedPosterior::reconstruct_flat_into`].
    ///
    /// # Errors
    /// Returns an error string if `out_unc.len() != self.unconstrained_dim()`.
    pub fn copy_unconstrained_into(
        &self,
        q: &[f64],
        scratch: &ReconstructScratch,
        out_unc: &mut [f64],
    ) -> Result<(), String> {
        if out_unc.len() != self.unc_dim {
            return Err(format!(
                "unconstrained output row len {} != expected {}",
                out_unc.len(),
                self.unc_dim
            ));
        }
        let mut cursor = 0usize;
        for &copy in &self.unc_copies {
            match copy {
                CompiledUncCopy::FromQ { q_offset, len } => {
                    out_unc[cursor..cursor + len].copy_from_slice(&q[q_offset..q_offset + len]);
                    cursor += len;
                }
                CompiledUncCopy::FromBuf { buf_offset, len } => {
                    out_unc[cursor..cursor + len]
                        .copy_from_slice(&scratch.values[buf_offset..buf_offset + len]);
                    cursor += len;
                }
            }
        }
        Ok(())
    }
}

/// Reusable per-thread scratch buffers for allocation-free evaluation of [`ReducedPosterior`].
#[derive(Debug, Default, Clone)]
pub struct ReducedScratch {
    cd: DensityScratch,
    forward_prog: ProgramScratch,
    dense_gp: DenseGpScratch,
    kronecker_gp: KroneckerGpScratch,
    hmm: HmmScratch,
    theta: Vec<f64>,
    g_theta: Vec<f64>,
    g_u_direct: Vec<f64>,
    g_u_extra: Vec<f64>,
}

/// Data-bound reduced posterior produced by Gate 2 (`10,003 → 3 → 10,003`),
/// Gate 4 Pass 5 automatic non-centering, Gate 7 Pass 3 HMM marginalization,
/// Gate 8 Pass 4 multivariate `BlockDiag(k)` varying-slopes elimination,
/// and general `CompiledDensity` lowering for arbitrary surviving factors and
/// `compile_black_box` (Regime 3) execution.
///
/// Implements [`Posterior`], evaluating the exact reduced marginal log-density
/// (or non-centered joint log-density) and exact analytic gradient, and
/// reconstructing all eliminated or non-centered coordinates via `K(q, seed)`.
#[derive(Debug, Clone)]
pub struct ReducedPosterior {
    plan: CompiledPlan,
    layout: Layout,
    constrained_dim: usize,
    facts: Facts,
    storage: Vec<VarStorage>,
    priors: Vec<PriorFactor>,
    iid_normal_obs: Vec<IidNormalObs>,
    hmm_blocks: Vec<HmmBlock>,
    blocks: Vec<BlockSuffStats>,
    mv_blocks: Vec<BlockDiagMvStats>,
    nc_mv_blocks: Vec<BlockDiagNcMvStats>,
    dense_gp_blocks: Vec<DenseGpBlock>,
    kronecker_gp_blocks: Vec<KroneckerGpBlock>,
    helmert_blocks: Vec<HelmertBlock>,
    helmert_zero_mean_blocks: Vec<HelmertZeroMeanBlock>,
    nc_blocks: Vec<NonCenterBlock>,
    nc_obs: Vec<NonCenterObsFactor>,
    compiled_general: Option<LoweredDensity>,
    emits_eval: Option<EmitsEvaluator>,
}

impl ReducedPosterior {
    /// Binds concrete data to `plan`, computing Pass 2 sufficient statistics once
    /// and validating all `IndexMap` bounds at data load (RFC §8 Rule 4).
    ///
    /// Includes scalar/1D non-SPD `deterministic_vars` in the compiled emits evaluator
    /// (matching Stan `transformed parameters`). Use [`Self::bind_with_stan_tp`] with
    /// `include_stan_tp = false` when only `model.emits` are needed.
    ///
    /// # Errors
    /// Returns an error string if required data bindings are missing, shapes mismatch,
    /// any bijector/support is unsupported, any `IndexMap` entry is out of bounds, or any
    /// surviving factor (or modifier on one) has no evaluator. No factor is ever skipped.
    pub fn bind(plan: CompiledPlan, data: &BoundData) -> Result<Self, String> {
        Self::bind_with_stan_tp(plan, data, true)
    }

    /// Binds concrete data to `plan`, optionally restricting deterministic emit compilation
    /// to `model.emits` (`include_stan_tp = false`) instead of all scalar/1D deterministic
    /// variables (`include_stan_tp = true`).
    ///
    /// # Errors
    /// Returns an error string if required data bindings are missing, shapes mismatch,
    /// any bijector/support is unsupported, any `IndexMap` entry is out of bounds, or any
    /// surviving factor (or modifier on one) has no evaluator. No factor is ever skipped.
    #[allow(clippy::too_many_lines)]
    pub fn bind_with_stan_tp(
        plan: CompiledPlan,
        data: &BoundData,
        include_stan_tp: bool,
    ) -> Result<Self, String> {
        plan.replay_certificates()
            .map_err(|e| format!("certificate replay failed at bind time: {e}"))?;

        let mut certified_pass34_factors: BTreeSet<FactorId> = BTreeSet::new();
        for hmm in &plan.hmm_marginals {
            if let CertWitness::HmmMarginal(w) = &hmm.certificate.witness {
                certified_pass34_factors.insert(w.marginal_factor);
            }
        }
        for elim in &plan.eliminations {
            match &elim.certificate.witness {
                CertWitness::LogQuadBlockDiag(w) => {
                    certified_pass34_factors.insert(w.marginal_factor_id);
                }
                CertWitness::LogQuadNonCenteredBlockDiag(w) => {
                    certified_pass34_factors.insert(w.marginal_factor_id);
                }
                _ => {}
            }
        }
        for elim in &plan.multi_obs_eliminations {
            if let CertWitness::LogQuadMultiObsBlockDiag(w) = &elim.certificate.witness {
                certified_pass34_factors.insert(w.marginal_factor_id);
            }
        }
        for mv in &plan.mv_eliminations {
            if let CertWitness::LogQuadBlockDiagMv(w) = &mv.certificate.witness {
                certified_pass34_factors.insert(w.marginal_factor);
            }
        }
        for nc_mv in &plan.nc_mv_eliminations {
            if let CertWitness::LogQuadNonCenteredBlockDiagMv(w) = &nc_mv.certificate.witness {
                certified_pass34_factors.insert(w.marginal_factor_id);
            }
        }
        for nc_2d in &plan.nc_2d_eliminations {
            if let CertWitness::LogQuadNonCentered2dBlockDiag(w) = &nc_2d.certificate.witness {
                certified_pass34_factors.insert(w.marginal_factor_id);
            }
        }
        for gp in &plan.dense_gp_eliminations {
            if let CertWitness::DenseGp(w) = &gp.certificate.witness {
                certified_pass34_factors.insert(w.marginal_factor_id);
            }
        }
        for kgp in &plan.kronecker_gp_eliminations {
            if let CertWitness::KroneckerGp(w) = &kgp.certificate.witness {
                certified_pass34_factors.insert(w.marginal_factor_id);
            }
        }
        for db in &plan.dynamic_block_eliminations {
            if let CertWitness::DynamicBlock(w) = &db.certificate.witness {
                certified_pass34_factors.insert(w.marginal_factor_id);
            }
        }
        for conj in &plan.conjugate_eliminations {
            if let CertWitness::NonGaussianConjugate(w) = &conj.certificate.witness {
                certified_pass34_factors.insert(w.marginal_factor_id);
            }
        }

        for nc in &plan.non_centerings {
            verify_nc_matches_post_det(&plan.post_constrained, nc)?;
        }

        // Try the zero-overhead specialized fast path first when all deterministics are
        // Pass 5 non-centering bindings; fall back seamlessly to `CompiledDensity` lowering
        // for arbitrary surviving factors, vector/matrix latents, dependent bounds, GPs,
        // scans, ODEs, and `compile_black_box` (Regime 3).
        // Never swallow hard data-validation errors (e.g. non-positive observed scales or
        // invalid count data) into the general fallback.
        let can_try_specialized = plan.post_constrained.deterministic_vars.len()
            == plan.non_centerings.len()
            && plan.multi_obs_eliminations.is_empty()
            && plan.nc_2d_eliminations.is_empty()
            && plan.dynamic_block_eliminations.is_empty()
            && plan.conjugate_eliminations.is_empty()
            && plan.kronecker_gp_eliminations.is_empty()
            && plan.circulant_gp_rewrites.is_empty()
            && plan.thin_qr_rewrites.is_empty()
            && plan.helmert_collapses.is_empty()
            && plan.helmert_zero_means.is_empty()
            && plan.partial_centerings.is_empty();
        if can_try_specialized {
            match Self::bind_specialized(plan.clone(), data) {
                Ok(mut spec) => {
                    spec.emits_eval =
                        compile_emits_evaluator(&spec.plan.model, data, include_stan_tp)?;
                    return Ok(spec);
                }
                Err(err) if is_fatal_data_bind_error(&err) => return Err(err),
                Err(_) => {}
            }
        }

        Self::bind_general(plan, data, &certified_pass34_factors, include_stan_tp)
    }

    #[allow(clippy::too_many_lines)]
    fn bind_general(
        plan: CompiledPlan,
        data: &BoundData,
        certified_pass34_factors: &BTreeSet<FactorId>,
        include_stan_tp: bool,
    ) -> Result<Self, String> {
        let marginal_kernels = certified_marginal_kernels(&plan)?;
        let mut seen_factor_ids = BTreeSet::new();
        let mut seen_marginals = BTreeSet::new();
        for f in &plan.post_constrained.factors {
            if !seen_factor_ids.insert(f.id) {
                return Err(format!(
                    "duplicate factor id {:?} in post_constrained.factors",
                    f.id
                ));
            }
            if let Some(&expected_kernel) = marginal_kernels.get(&f.id) {
                let FactorKind::Potential { expr, .. } = &f.kind else {
                    return Err(format!(
                        "certified marginal factor {:?} must be a Potential, got {}",
                        f.id,
                        factor_kind_name(&f.kind)
                    ));
                };
                if !f.plates.is_empty() || f.modifier.is_some() {
                    return Err(format!(
                        "certified marginal factor {:?} must have empty plates and no modifier",
                        f.id
                    ));
                }
                let matches_kernel = plan.post_constrained.exprs.get(*expr).is_some_and(|node| {
                    matches!(
                        &node.kind,
                        ExprKind::Call { kernel, .. } if kernel.0 == expected_kernel
                    )
                });
                if !matches_kernel {
                    return Err(format!(
                        "certified marginal factor {:?} does not match expected kernel `{expected_kernel}`",
                        f.id
                    ));
                }
                seen_marginals.insert(f.id);
            }
        }
        if seen_marginals.len() != marginal_kernels.len() {
            return Err(format!(
                "missing certified marginal factor(s) in post_constrained.factors (found {}, expected {})",
                seen_marginals.len(),
                marginal_kernels.len()
            ));
        }

        let lowered = lower_post_constrained(&plan, data, certified_pass34_factors)?;
        let unconstrained = plan.coordinates == CoordinateSpace::Unconstrained;

        let mut vars = Vec::with_capacity(lowered.vars.len());
        let mut var_c_offset_map: BTreeMap<VarId, usize> = BTreeMap::new();
        for lv in &lowered.vars {
            var_c_offset_map.insert(lv.id, lv.c_offset);
            vars.push(VarLayout {
                name: lv.name.clone(),
                dims: lv.dims.clone(),
                shape: lv.shape.clone(),
                offset: lv.u_offset,
                len: lv.u_len,
            });
        }
        let constrained_dim = lowered.total_c_dim;
        let layout = Layout {
            vars,
            total_dim: lowered.total_u_dim,
            unconstrained,
        };

        // Pass 5 non-centering reconstruction & Jacobian are compiled directly inside
        // `lowered.nc_recon` (handling both scalar and nested/plate-indexed `loc`/`scale`).
        let nc_blocks = Vec::new();

        // Bind any Pass 3 HMM and Pass 4 1D/MV blocks for hybrid models.
        let hmm_blocks = bind_hmm_blocks(&plan, &var_c_offset_map, data)?;
        let blocks = bind_1d_blocks(&plan, &var_c_offset_map, data)?;
        let mut mv_blocks = Vec::with_capacity(plan.mv_eliminations.len());
        for mv in &plan.mv_eliminations {
            mv_blocks.push(bind_mv_block(mv, &plan, &var_c_offset_map, data)?);
        }
        let mut nc_mv_blocks = Vec::with_capacity(plan.nc_mv_eliminations.len());
        for nc_mv in &plan.nc_mv_eliminations {
            nc_mv_blocks.push(bind_nc_mv_block(nc_mv, &plan, &var_c_offset_map, data)?);
        }
        let mut dense_gp_blocks = Vec::with_capacity(plan.dense_gp_eliminations.len());
        for gp in &plan.dense_gp_eliminations {
            dense_gp_blocks.push(bind_dense_gp_block(gp, &plan, &var_c_offset_map, data)?);
        }
        let mut kronecker_gp_blocks = Vec::with_capacity(plan.kronecker_gp_eliminations.len());
        for kgp in &plan.kronecker_gp_eliminations {
            kronecker_gp_blocks.push(bind_kronecker_gp_block(
                kgp,
                &plan,
                &var_c_offset_map,
                data,
            )?);
        }
        let mut helmert_blocks = Vec::with_capacity(plan.helmert_collapses.len());
        for hc in &plan.helmert_collapses {
            let group_len = resolve_dim_len_checked(&plan.model, hc.plate_dim, &data.dim_sizes)?;
            let &mu_eff_offset = var_c_offset_map
                .get(&hc.mu_eff_var)
                .ok_or_else(|| format!("missing state offset for `{}`", hc.mu_eff_name))?;
            let &u_zs_offset = var_c_offset_map
                .get(&hc.u_zs_var)
                .ok_or_else(|| format!("missing state offset for `{}`", hc.u_zs_name))?;
            let mu_0 = resolve_scalar_expr(&plan, hc.mu_0, &var_c_offset_map, data)?;
            let tau_0 = resolve_scalar_expr(&plan, hc.tau_0, &var_c_offset_map, data)?;
            let sigma = resolve_scalar_expr(&plan, hc.sigma, &var_c_offset_map, data)?;
            helmert_blocks.push(HelmertBlock {
                intercept_name: hc.intercept_name.clone(),
                group_name: hc.group_name.clone(),
                group_len,
                mu_eff_offset,
                u_zs_offset,
                mu_0,
                tau_0,
                sigma,
                non_centered_zs: hc.non_centered_zs,
            });
        }
        let mut helmert_zero_mean_blocks = Vec::with_capacity(plan.helmert_zero_means.len());
        for hz in &plan.helmert_zero_means {
            let group_len = resolve_dim_len_checked(&plan.model, hz.plate_dim, &data.dim_sizes)?;
            if group_len < 2 {
                return Err(format!(
                    "Helmert zero-mean elimination on `{}` requires group dimension `{}` >= 2 (got {group_len}); recompile with data via `compile_plan_with_data` or disable `helmert_zero_mean`",
                    hz.group_name, hz.plate_dim_name
                ));
            }
            let &u_zs_offset = var_c_offset_map
                .get(&hz.u_zs_var)
                .ok_or_else(|| format!("missing state offset for `{}`", hz.u_zs_name))?;
            let sigma = resolve_scalar_expr(&plan, hz.sigma, &var_c_offset_map, data)?;
            helmert_zero_mean_blocks.push(HelmertZeroMeanBlock {
                group_name: hz.group_name.clone(),
                group_len,
                u_zs_offset,
                sigma,
                non_centered_zs: hz.non_centered_zs,
            });
        }

        // Build `storage` for all surviving variables whenever all bijectors have
        // static/data bounds (used by `inverse_transform` and hybrid Pass 3/4 VJP).
        let mut storage = Vec::new();
        let bijector_map: BTreeMap<VarId, &BijectorKind> = plan
            .bijectors
            .iter()
            .map(|bt| (bt.var, &bt.bijector))
            .collect();
        let mut storage_ok = true;
        for (v, lv) in plan.post_constrained.state_vars.iter().zip(&lowered.vars) {
            let bij_res = if !unconstrained {
                Ok(VarBijector::Identity)
            } else if let Some(&bij_kind) = bijector_map.get(&v.id) {
                resolve_var_bijector(&plan, data, v, lv.c_len, bij_kind)
            } else {
                Ok(VarBijector::Identity)
            };
            match bij_res {
                Ok(bijector) => storage.push(VarStorage {
                    name: lv.name.clone(),
                    c_offset: lv.c_offset,
                    c_len: lv.c_len,
                    u_offset: lv.u_offset,
                    u_len: lv.u_len,
                    bijector,
                }),
                Err(e) => {
                    if !hmm_blocks.is_empty()
                        || !blocks.is_empty()
                        || !mv_blocks.is_empty()
                        || !nc_mv_blocks.is_empty()
                        || !dense_gp_blocks.is_empty()
                        || !kronecker_gp_blocks.is_empty()
                    {
                        return Err(e);
                    }
                    storage_ok = false;
                    break;
                }
            }
        }
        if !storage_ok {
            storage.clear();
        }

        let emits_eval = compile_emits_evaluator(&plan.model, data, include_stan_tp)?;
        let facts = build_posterior_facts(&plan, data);

        Ok(Self {
            plan,
            layout,
            constrained_dim,
            facts,
            storage,
            priors: Vec::new(),
            iid_normal_obs: Vec::new(),
            hmm_blocks,
            blocks,
            mv_blocks,
            nc_mv_blocks,
            dense_gp_blocks,
            kronecker_gp_blocks,
            helmert_blocks,
            helmert_zero_mean_blocks,
            nc_blocks,
            nc_obs: Vec::new(),
            compiled_general: Some(lowered),
            emits_eval,
        })
    }

    #[allow(clippy::too_many_lines)]
    fn bind_specialized(plan: CompiledPlan, data: &BoundData) -> Result<Self, String> {
        let mut vars = Vec::new();
        let mut storage = Vec::new();
        let mut var_c_offset_map: BTreeMap<VarId, usize> = BTreeMap::new();
        let mut var_storage_map: BTreeMap<VarId, usize> = BTreeMap::new();
        let mut c_offset = 0usize;
        let mut u_offset = 0usize;

        let nc_z_ids: Vec<VarId> = plan
            .non_centerings
            .iter()
            .map(|nc| nc.non_centered_var)
            .collect();
        let nc_std_prior_ids: Vec<FactorId> = plan
            .non_centerings
            .iter()
            .map(|nc| nc.std_prior_factor_id)
            .collect();

        let unconstrained = plan.coordinates == CoordinateSpace::Unconstrained;
        let bijector_map: BTreeMap<VarId, &BijectorKind> = plan
            .bijectors
            .iter()
            .map(|bt| (bt.var, &bt.bijector))
            .collect();

        for v in &plan.post_constrained.state_vars {
            if matches!(v.ty.support, Support::Finite(_)) {
                return Err(format!(
                    "ReducedPosterior cannot bind un-marginalized discrete finite latent `{}`",
                    v.name
                ));
            }
            let mut shape = Vec::with_capacity(v.ty.dims.len());
            for &d in &v.ty.dims {
                shape.push(resolve_dim_len_checked(&plan.model, d, &data.dim_sizes)?);
            }
            let c_len: usize = shape
                .iter()
                .product::<usize>()
                .max(usize::from(shape.is_empty()));

            let bijector = if !unconstrained || nc_z_ids.contains(&v.id) {
                if c_len != 1 && !nc_z_ids.contains(&v.id) {
                    return Err(format!(
                        "ReducedPosterior does not support unconstrained vector parameter `{}` (len {c_len}) without a Pass 6 bijector",
                        v.name
                    ));
                }
                VarBijector::Identity
            } else if let Some(&bij_kind) = bijector_map.get(&v.id) {
                resolve_var_bijector(&plan, data, v, c_len, bij_kind)?
            } else if matches!(v.ty.support, Support::Real) {
                VarBijector::Identity
            } else {
                return Err(format!(
                    "ReducedPosterior does not yet support bijector for `{}` ({:?})",
                    v.name, v.ty.support
                ));
            };

            let u_len = bijector.unconstrained_len(c_len);
            var_c_offset_map.insert(v.id, c_offset);
            var_storage_map.insert(v.id, storage.len());
            storage.push(VarStorage {
                name: v.name.clone(),
                c_offset,
                c_len,
                u_offset,
                u_len,
                bijector,
            });
            vars.push(VarLayout {
                name: v.name.clone(),
                dims: v.ty.dims.clone(),
                shape,
                offset: u_offset,
                len: u_len,
            });
            c_offset += c_len;
            u_offset += u_len;
        }

        let constrained_dim = c_offset;
        let layout = Layout {
            vars,
            total_dim: u_offset,
            unconstrained,
        };

        // Build Pass 5 non-centered block descriptors
        let mut nc_blocks = Vec::with_capacity(plan.non_centerings.len());
        let mut nc_centered_to_idx: BTreeMap<VarId, usize> = BTreeMap::new();
        for (b_idx, nc) in plan.non_centerings.iter().enumerate() {
            let group_count = resolve_dim_len_checked(&plan.model, nc.plate_dim, &data.dim_sizes)?;
            let z_offset = var_c_offset_map[&nc.non_centered_var];
            let loc = resolve_scalar_expr(&plan, nc.loc, &var_c_offset_map, data)?;
            let scale = resolve_scalar_expr(&plan, nc.scale, &var_c_offset_map, data)?;
            nc_centered_to_idx.insert(nc.centered_var, b_idx);
            nc_blocks.push(NonCenterBlock {
                centered_name: nc.centered_name.clone(),
                z_offset,
                group_count,
                loc,
                scale,
            });
        }

        // Resolve surviving priors and non-centered observation likelihoods
        let mut priors = Vec::new();
        let mut nc_obs = Vec::new();
        let mut iid_normal_obs = Vec::new();
        let marginal_kernels = certified_marginal_kernels(&plan)?;
        let mut seen_factor_ids = BTreeSet::new();
        let mut seen_marginals = BTreeSet::new();
        for f in &plan.post_constrained.factors {
            if !seen_factor_ids.insert(f.id) {
                return Err(format!(
                    "duplicate factor id {:?} in post_constrained.factors",
                    f.id
                ));
            }
            if let Some(modifier) = &f.modifier {
                return Err(format!(
                    "unsupported modifier on surviving factor {:?}: {modifier:?}",
                    f.id
                ));
            }
            // Certified rewrite factors must still match their expected structural shape.
            if let Some(&expected_kernel) = marginal_kernels.get(&f.id) {
                let FactorKind::Potential { expr, .. } = &f.kind else {
                    return Err(format!(
                        "certified marginal factor {:?} must be a Potential, got {}",
                        f.id,
                        factor_kind_name(&f.kind)
                    ));
                };
                if !f.plates.is_empty() {
                    return Err(format!(
                        "certified marginal factor {:?} must have empty plates",
                        f.id
                    ));
                }
                let matches_kernel = plan.post_constrained.exprs.get(*expr).is_some_and(|node| {
                    matches!(
                        &node.kind,
                        ExprKind::Call { kernel, .. } if kernel.0 == expected_kernel
                    )
                });
                if !matches_kernel {
                    return Err(format!(
                        "certified marginal factor {:?} does not match expected kernel `{expected_kernel}`",
                        f.id
                    ));
                }
                seen_marginals.insert(f.id);
                continue;
            }
            if nc_std_prior_ids.contains(&f.id) {
                let is_std_normal_prior = matches!(
                    &f.kind,
                    FactorKind::Dist {
                        family: DistFamily::Normal,
                        role: numenomics_model::FactorRole::Latent,
                        ..
                    }
                );
                if !is_std_normal_prior {
                    return Err(format!(
                        "certified non-centered prior {:?} must be an unmodified Normal prior",
                        f.id
                    ));
                }
                continue;
            }
            let FactorKind::Dist {
                family,
                value,
                args,
                role,
            } = &f.kind
            else {
                return Err(format!(
                    "unsupported surviving {} factor {:?}",
                    factor_kind_name(&f.kind),
                    f.id
                ));
            };
            if args.len() != family.arity() {
                return Err(format!(
                    "`{}` factor {:?} expects {} argument(s), got {}",
                    family.as_str(),
                    f.id,
                    family.arity(),
                    args.len()
                ));
            }
            if *role == numenomics_model::FactorRole::Observed {
                if let Some(obs_factor) = bind_nc_obs_factor(
                    &plan,
                    f,
                    *family,
                    *value,
                    args,
                    &nc_centered_to_idx,
                    &var_c_offset_map,
                    data,
                )? {
                    nc_obs.push(obs_factor);
                    continue;
                }
                if plan.optimize >= 2
                    && let Some(iid_obs) = bind_iid_normal_obs_factor(
                        &plan,
                        f,
                        *family,
                        *value,
                        args,
                        &var_c_offset_map,
                        data,
                    )?
                {
                    iid_normal_obs.push(iid_obs);
                    continue;
                }
                return Err(format!(
                    "unsupported surviving Observed Dist factor {:?}",
                    f.id
                ));
            }
            let vid = match f.plates.as_slice() {
                [] => extract_var_ref(&plan, *value),
                [plate] => extract_plate_gather_var(&plan, *value, *plate),
                _ => None,
            }
            .ok_or_else(|| format!("unsupported non-var surviving Dist factor {:?}", f.id))?;
            let Some(&st_idx) = var_storage_map.get(&vid) else {
                return Err(format!(
                    "surviving factor references unknown state var {vid:?}"
                ));
            };
            let st = &storage[st_idx];
            let kind = match *family {
                DistFamily::Dirichlet => {
                    let alpha_len = match st.bijector {
                        VarBijector::Simplex { dim, .. } => dim,
                        _ => st.c_len,
                    };
                    let alpha = resolve_dirichlet_alpha(&plan, args[0], alpha_len)?;
                    PriorKind::Dirichlet(alpha)
                }
                DistFamily::LkjCorrChol => {
                    let VarBijector::CholCorr { count: 1, dim } = st.bijector else {
                        return Err(format!(
                            "lkj_corr_chol factor {:?} requires unplated CholCorr variable",
                            f.id
                        ));
                    };
                    let eta = const_f64(&plan, args[0])?;
                    if eta <= 0.0 || !eta.is_finite() {
                        return Err(format!(
                            "lkj_corr_chol concentration eta must be > 0, got {eta}"
                        ));
                    }
                    PriorKind::LkjCorrChol { dim, eta }
                }
                family if has_scalar_prior(family) => {
                    let mut resolved_args = Vec::with_capacity(args.len());
                    for &aid in args {
                        resolved_args.push(resolve_scalar_expr(
                            &plan,
                            aid,
                            &var_c_offset_map,
                            data,
                        )?);
                    }
                    PriorKind::Elementwise(resolved_args)
                }
                other => {
                    return Err(format!(
                        "unsupported surviving prior family `{}` in factor {:?}",
                        other.as_str(),
                        f.id
                    ));
                }
            };
            #[allow(clippy::float_cmp)]
            let is_unit_interval = matches!(
                &st.bijector,
                VarBijector::IntervalLogit(lo, hi)
                    if lo.as_scalar() == Some(0.0) && hi.as_scalar() == Some(1.0)
            );
            priors.push(PriorFactor {
                c_offset: st.c_offset,
                c_len: st.c_len,
                u_offset: st.u_offset,
                is_unit_interval,
                family: *family,
                kind,
                span: f.span,
            });
        }
        if seen_marginals.len() != marginal_kernels.len() {
            return Err(format!(
                "missing certified marginal factor(s) in post_constrained.factors (found {}, expected {})",
                seen_marginals.len(),
                marginal_kernels.len()
            ));
        }

        // Bind Pass 3 exact HMM marginalized blocks (forward algorithm + FFBS)
        let hmm_blocks = bind_hmm_blocks(&plan, &var_c_offset_map, data)?;

        // Compute Pass 2 sufficient statistics ONCE for each eliminated BlockDiag block
        let blocks = bind_1d_blocks(&plan, &var_c_offset_map, data)?;

        // Compute Pass 2 k×k sufficient statistics ONCE for each eliminated mv BlockDiag block
        let mut mv_blocks = Vec::with_capacity(plan.mv_eliminations.len());
        for mv in &plan.mv_eliminations {
            mv_blocks.push(bind_mv_block(mv, &plan, &var_c_offset_map, data)?);
        }
        let mut nc_mv_blocks = Vec::with_capacity(plan.nc_mv_eliminations.len());
        for nc_mv in &plan.nc_mv_eliminations {
            nc_mv_blocks.push(bind_nc_mv_block(nc_mv, &plan, &var_c_offset_map, data)?);
        }
        let mut dense_gp_blocks = Vec::with_capacity(plan.dense_gp_eliminations.len());
        for gp in &plan.dense_gp_eliminations {
            dense_gp_blocks.push(bind_dense_gp_block(gp, &plan, &var_c_offset_map, data)?);
        }

        let facts = build_posterior_facts(&plan, data);

        Ok(Self {
            plan,
            layout,
            constrained_dim,
            facts,
            storage,
            priors,
            iid_normal_obs,
            hmm_blocks,
            blocks,
            mv_blocks,
            nc_mv_blocks,
            dense_gp_blocks,
            kronecker_gp_blocks: Vec::new(),
            helmert_blocks: Vec::new(),
            helmert_zero_mean_blocks: Vec::new(),
            nc_blocks,
            nc_obs,
            compiled_general: None,
            emits_eval: None,
        })
    }

    /// Samples exact posterior discrete state sequences `z[0..T]` for all Pass 3
    /// marginalized HMM blocks via Forward-Filtering Backward-Sampling (FFBS).
    ///
    /// # Errors
    /// Returns an error string if `q` has the wrong length or lies outside support.
    pub fn reconstruct_discrete(
        &self,
        q: &[f64],
        seed: u64,
    ) -> Result<BTreeMap<String, Vec<usize>>, String> {
        let (theta, _) = self.unconstrain_to_constrained(q)?;
        self.hmm_blocks
            .iter()
            .enumerate()
            .map(|(idx, hmm)| {
                let mut rng = ReconstructedBlock::HmmPath.stream(seed, idx);
                Ok((
                    hmm.discrete_name.clone(),
                    ffbs_sample(hmm, &theta, &mut rng)?,
                ))
            })
            .collect()
    }

    /// Returns the total dimension in constrained parameter space.
    #[must_use]
    pub const fn constrained_dim(&self) -> usize {
        self.constrained_dim
    }

    /// Transforms an unconstrained coordinate vector `q` into `(constrained_theta, log_abs_det_jacobian)`.
    ///
    /// # Errors
    /// Returns an error string if `q` has the wrong length or contains non-finite values.
    pub fn forward_transform(&self, q: &[f64]) -> Result<(Vec<f64>, f64), String> {
        self.unconstrain_to_constrained(q)
    }

    /// Transforms a constrained parameter vector `theta` back into unconstrained coordinates `q`.
    ///
    /// # Errors
    /// Returns an error string if `theta` has the wrong length or lies outside support.
    pub fn inverse_transform(&self, theta: &[f64]) -> Result<Vec<f64>, String> {
        if theta.len() != self.constrained_dim {
            return Err(format!(
                "expected theta of len {}, got {}",
                self.constrained_dim,
                theta.len()
            ));
        }
        if self.constrained_dim > 0 && self.storage.is_empty() {
            return Err(
                "inverse_transform is not available for parameter-dependent support bounds"
                    .to_owned(),
            );
        }
        let mut q = vec![0.0_f64; self.layout.total_dim];
        for st in &self.storage {
            let x_slice = &theta[st.c_offset..st.c_offset + st.c_len];
            let u_slice = &mut q[st.u_offset..st.u_offset + st.u_len];
            st.bijector.inverse(x_slice, u_slice)?;
        }
        Ok(q)
    }

    /// Computes the total Pass 5 reparameterization log-Jacobian at `q`:
    /// - full non-centering: `+∑ G_k * ln(scale_k)`
    /// - centered partial centering (`from_non_centered == false`): `+∑ alpha_g * ln(scale_g)`
    /// - non-centered partial centering (`from_non_centered == true`): `-∑ (1 - alpha_g) * ln(scale_g)`
    /// - thin-QR orthogonalization: `-∑ ln |R_ast[i, i]|`.
    ///
    /// # Errors
    /// Returns an error string if `q` has wrong length or any scale is non-positive.
    pub fn non_center_jacobian(&self, q: &[f64]) -> Result<f64, String> {
        let (theta, _) = self.unconstrain_to_constrained(q)?;
        if let Some(lowered) = &self.compiled_general {
            return match &lowered.nc_recon {
                Some(nc_recon) => nc_recon.eval_jacobian(&theta),
                None => Ok(0.0),
            };
        }
        let mut jac = 0.0;
        for blk in &self.nc_blocks {
            let scale = blk.scale.eval(&theta);
            if scale <= 0.0 || !scale.is_finite() {
                return Err("non-centered scale must be strictly positive".into());
            }
            #[allow(clippy::cast_precision_loss)]
            let g_f = blk.group_count as f64;
            jac += g_f * scale.ln();
        }
        Ok(jac)
    }

    /// Returns `true` iff any Pass 3 HMM or Pass 4 Gaussian elimination runtime block is active.
    #[must_use]
    pub fn has_pass34_eliminations(&self) -> bool {
        !self.hmm_blocks.is_empty()
            || !self.blocks.is_empty()
            || !self.mv_blocks.is_empty()
            || !self.nc_mv_blocks.is_empty()
            || !self.dense_gp_blocks.is_empty()
            || !self.kronecker_gp_blocks.is_empty()
    }

    /// Returns the direct [`numenomics_ir::CompiledDensity`] when this posterior evaluates
    /// solely through `CompiledDensity` (no Pass 3/4 runtime elimination wrappers).
    #[must_use]
    pub fn direct_compiled_density(&self) -> Option<&numenomics_ir::CompiledDensity> {
        if self.has_pass34_eliminations() {
            return None;
        }
        self.compiled_general
            .as_ref()
            .filter(|l| !l.always_outside_support)
            .map(|l| &l.compiled)
    }

    /// Builds a PPL-agnostic [`numenomics_ir::ModelGraph`] describing this reduced posterior's
    /// exact coordinate space (`mg.dim == self.layout().total_dim`), including Pass 0 leading
    /// affine peeling, Pass 1 funnel edges, Pass 2 Schur / Woodbury blocks, and `has_log_sum_exp`.
    ///
    /// Returns `None` when Pass 3/4 runtime eliminations are present or lifting is inapplicable.
    #[must_use]
    pub fn build_model_graph(
        &self,
        data: &BoundData,
        source_ppl: &str,
    ) -> Option<numenomics_ir::ModelGraph> {
        if self.has_pass34_eliminations() {
            return None;
        }
        model_graph::build_native_model_graph(&self.plan, data, source_ppl, self.layout.total_dim)
    }

    /// Evaluates exact log-density and Hessian-vector product `(log p(q), H(q) v)` using
    /// forward-over-reverse AD when this posterior evaluates directly through `CompiledDensity`
    /// (no Pass 3/4 runtime elimination wrappers). Returns `None` when exact HVP is unavailable
    /// so Cascade falls back cleanly to finite-difference HVPs.
    pub fn eval_hvp(
        &self,
        q: &[f64],
        v: &[f64],
        hvp_out: &mut [f64],
        scratch: &mut ReducedScratch,
    ) -> Option<Outcome> {
        let lowered = self.compiled_general.as_ref()?;
        if self.has_pass34_eliminations() {
            return None;
        }
        let u_dim = self.layout.total_dim;
        if q.len() != u_dim || v.len() != u_dim || hvp_out.len() != u_dim {
            hvp_out.fill(0.0);
            return Some(Outcome::Fault {
                site: self.plan.model.span,
                kind: FaultKind::DimensionMismatch,
                message: format!(
                    "expected len {u_dim}, got ({}, {}, {})",
                    q.len(),
                    v.len(),
                    hvp_out.len()
                ),
            });
        }
        for &xi in q.iter().chain(v.iter()) {
            if !xi.is_finite() {
                hvp_out.fill(0.0);
                return Some(Outcome::Fault {
                    site: self.plan.model.span,
                    kind: if xi.is_nan() {
                        FaultKind::NaN
                    } else {
                        FaultKind::Infinity
                    },
                    message: "non-finite input coordinate or direction".into(),
                });
            }
        }
        if lowered.always_outside_support {
            hvp_out.fill(0.0);
            return Some(Outcome::OutsideSupport);
        }
        let lp = lowered
            .compiled
            .log_density_hvp(q, v, hvp_out, &mut scratch.cd)?;
        if lp == f64::NEG_INFINITY {
            hvp_out.fill(0.0);
            return Some(Outcome::OutsideSupport);
        }
        if !lp.is_finite() || hvp_out.iter().any(|h| !h.is_finite()) {
            hvp_out.fill(0.0);
            return Some(Outcome::Fault {
                site: self.plan.model.span,
                kind: FaultKind::NaN,
                message: "non-finite compiled density or HVP".into(),
            });
        }
        Some(Outcome::Finite(lp))
    }

    /// Returns the underlying [`CompiledPlan`].
    #[must_use]
    pub const fn plan(&self) -> &CompiledPlan {
        &self.plan
    }

    /// Computes exact analytical conditional Gaussian posterior `(mean_g, sd_g)`
    /// for each group in eliminated block `block_idx` given coordinate vector `q`.
    ///
    /// # Errors
    /// Returns an error string if `q` has wrong length or lies outside support.
    pub fn conditional_moments(
        &self,
        q: &[f64],
        block_idx: usize,
    ) -> Result<Vec<(f64, f64)>, String> {
        let (theta, _) = self.unconstrain_to_constrained(q)?;
        self.conditional_moments_from_theta(&theta, block_idx)
    }

    fn conditional_moments_from_theta(
        &self,
        theta: &[f64],
        block_idx: usize,
    ) -> Result<Vec<(f64, f64)>, String> {
        let blk = self
            .blocks
            .get(block_idx)
            .ok_or_else(|| format!("block {block_idx} out of range"))?;
        let (mu, tau, sigma) = blk
            .hyperparameters(theta)
            .filter(|(_, tau, sigma)| tau.is_finite() && sigma.is_finite())
            .ok_or_else(|| "prior and observation sd must be strictly positive".to_owned())?;
        Ok(blk
            .groups
            .iter()
            .map(|g| {
                if blk.is_non_centered {
                    g.conditional_non_centered(mu, tau, sigma)
                } else {
                    g.conditional(mu, tau, sigma)
                }
            })
            .collect())
    }

    /// Computes exact analytical conditional Gaussian posterior `(mean_g, sd_g)`
    /// for each group in multi-observation eliminated block `block_idx` given `q`.
    ///
    /// # Errors
    /// Returns an error string if `q` has wrong length, lies outside support,
    /// or `block_idx` is out of range.
    pub fn conditional_multi_obs_moments(
        &self,
        q: &[f64],
        block_idx: usize,
    ) -> Result<Vec<(f64, f64)>, String> {
        let (theta, _) = self.unconstrain_to_constrained(q)?;
        self.conditional_multi_obs_moments_from_theta(&theta, block_idx)
    }

    fn conditional_multi_obs_moments_from_theta(
        &self,
        theta: &[f64],
        block_idx: usize,
    ) -> Result<Vec<(f64, f64)>, String> {
        let recon = self
            .compiled_general
            .as_ref()
            .and_then(|l| l.multi_obs_recon.as_ref())
            .ok_or_else(|| format!("multi-obs block {block_idx} out of range"))?;
        recon.eval_moments(theta, block_idx)
    }

    /// Evaluates exact conditional posterior `(mean_g, chol_lower_g)` per group for Pass 4 2D
    /// non-centered `BlockDiag(M)` block `block_idx` at unconstrained coordinates `q`.
    ///
    /// Returns `(feature_count, group_count, per_group)` where each group entry is
    /// `(mean: Vec<f64> [len M], chol_lower: Vec<f64> [row-major M × M lower triangular])`
    /// satisfying `C_g C_g^T = P_g >= I_M`.
    ///
    /// # Errors
    /// Returns an error string if `q` has wrong length, lies outside support, or `block_idx` is out of range.
    #[allow(clippy::type_complexity)]
    pub fn conditional_nc_2d_factors(
        &self,
        q: &[f64],
        block_idx: usize,
    ) -> Result<(usize, usize, Vec<(Vec<f64>, Vec<f64>)>), String> {
        let (theta, _) = self.unconstrain_to_constrained(q)?;
        self.conditional_nc_2d_factors_from_theta(&theta, block_idx)
    }

    #[allow(clippy::type_complexity)]
    fn conditional_nc_2d_factors_from_theta(
        &self,
        theta: &[f64],
        block_idx: usize,
    ) -> Result<(usize, usize, Vec<(Vec<f64>, Vec<f64>)>), String> {
        let recon = self
            .compiled_general
            .as_ref()
            .and_then(|l| l.nc_2d_recon.as_ref())
            .ok_or_else(|| format!("nc-2d block {block_idx} out of range"))?;
        let &(ref name, off, m, group_count) = recon
            .blocks
            .get(block_idx)
            .ok_or_else(|| format!("nc-2d block {block_idx} out of range"))?;
        let mut flat = vec![0.0_f64; recon.map.out_dim()];
        let mut prog = ProgramScratch::default();
        recon.eval_flat_with_scratch(theta, &mut flat, &mut prog)?;
        let tri_len = m * (m + 1) / 2;
        let stride = m + tri_len;
        let mut out = Vec::with_capacity(group_count);
        for g in 0..group_count {
            let base = off + g * stride;
            let mean = flat[base..base + m].to_vec();
            let mut chol = vec![0.0_f64; m * m];
            let mut k = base + m;
            for r in 0..m {
                for c in 0..=r {
                    let v = flat[k];
                    k += 1;
                    if !v.is_finite() || (r == c && v <= 0.0) {
                        return Err(format!(
                            "invalid conditional Cholesky factor for `{name}` group {g}: entry ({r},{c})={v}"
                        ));
                    }
                    chol[r * m + c] = v;
                }
            }
            if mean.iter().any(|v| !v.is_finite()) {
                return Err(format!(
                    "non-finite conditional mean for `{name}` group {g}"
                ));
            }
            out.push((mean, chol));
        }
        Ok((m, group_count, out))
    }

    /// Returns the total eliminated latent dimension of dynamic sparse Gaussian block `block_idx`.
    ///
    /// # Errors
    /// Returns an error string if `block_idx` is out of range.
    pub fn dynamic_block_dim(&self, block_idx: usize) -> Result<usize, String> {
        let recon = self
            .compiled_general
            .as_ref()
            .and_then(|l| l.dynamic_block_recon.as_ref())
            .ok_or_else(|| format!("dynamic block {block_idx} out of range"))?;
        recon
            .blocks
            .get(block_idx)
            .map(|b| b.plan.dim())
            .ok_or_else(|| format!("dynamic block {block_idx} out of range"))
    }

    /// Evaluates one exact conditional draw `x | q = m(q) + L(q)^{-T} z` and its exact conditional
    /// log-density `log p(x | q) = -(d/2) ln(2π) + (1/2) log det Q(q) - (1/2) ||z||^2` for
    /// dynamic sparse Gaussian block `block_idx` (used by `numenomics-lower` Bayes-identity audits).
    ///
    /// # Errors
    /// Returns an error string if `q` or `z_std_normal` has the wrong length, `q` lies outside
    /// support, `Q(q)` is not SPD, or `block_idx` is out of range.
    #[allow(clippy::type_complexity)]
    pub fn conditional_dynamic_block_draw_log_density(
        &self,
        q: &[f64],
        block_idx: usize,
        z_std_normal: &[f64],
    ) -> Result<(Vec<(String, Vec<f64>)>, f64), String> {
        let (theta, _) = self.unconstrain_to_constrained(q)?;
        let recon = self
            .compiled_general
            .as_ref()
            .and_then(|l| l.dynamic_block_recon.as_ref())
            .ok_or_else(|| format!("dynamic block {block_idx} out of range"))?;
        let blk = recon
            .blocks
            .get(block_idx)
            .ok_or_else(|| format!("dynamic block {block_idx} out of range"))?;
        let dim = blk.plan.dim();
        if z_std_normal.len() != dim {
            return Err(format!(
                "z_std_normal len {} != dynamic block dim {dim}",
                z_std_normal.len()
            ));
        }
        let mut flat_params = vec![0.0_f64; recon.map.out_dim()];
        let mut prog_scratch = ProgramScratch::default();
        recon.eval_flat_with_scratch(&theta, &mut flat_params, &mut prog_scratch)?;
        let a_nnz = blk.plan.a_nnz();
        let q_lower = &flat_params[blk.q_offset..blk.q_offset + a_nnz];
        let linear_b = &flat_params[blk.b_offset..blk.b_offset + dim];
        let mut ws = SparseGaussianWorkspace::for_plan(&blk.plan);
        let mut x_perm = vec![0.0_f64; dim];
        let Some(log_det) =
            blk.plan
                .sample_conditional(q_lower, linear_b, z_std_normal, &mut ws, &mut x_perm)
        else {
            return Err(format!(
                "dynamic block {block_idx} conditional Cholesky/solve failed"
            ));
        };
        let mut x_orig = vec![0.0_f64; dim];
        for (p, &orig_idx) in blk.perm_fwd.iter().enumerate() {
            x_orig[orig_idx] = x_perm[p];
        }
        let mut log_jac_tau = 0.0_f64;
        if let Some((mu_off, tau_off)) = blk.whitened_affine {
            let mu_slice = &flat_params[mu_off..mu_off + dim];
            let tau_slice = &flat_params[tau_off..tau_off + dim];
            for k in 0..dim {
                let mu_k = mu_slice[k];
                let tau_k = tau_slice[k];
                if !mu_k.is_finite() || !tau_k.is_finite() || tau_k <= 0.0 {
                    return Err(format!(
                        "dynamic block {block_idx} invalid whitened affine params at coord {k}: mu={mu_k}, tau={tau_k}"
                    ));
                }
                x_orig[k] = mu_k + tau_k * x_orig[k];
                log_jac_tau += tau_k.ln();
            }
        }
        let quad: f64 = z_std_normal.iter().map(|&z| z * z).sum();
        #[allow(clippy::cast_precision_loss)]
        let log_cond = -(dim as f64) * HALF_LN_2PI + 0.5 * log_det - 0.5 * quad - log_jac_tau;
        let draws = blk
            .vars
            .iter()
            .map(|(name, off, len)| (name.clone(), x_orig[*off..*off + *len].to_vec()))
            .collect();
        Ok((draws, log_cond))
    }

    /// Evaluates one exact conditional draw `x | q, y` and its exact conditional log-density
    /// `log p(x | q, y)` for Pass 4 non-Gaussian conjugate block `block_idx` (used by
    /// `numenomics-lower` Bayes-identity audits).
    ///
    /// # Errors
    /// Returns an error string if `q` has the wrong length, `q` lies outside support,
    /// `block_idx` is out of range, or posterior hyperparameters are non-positive/non-finite.
    pub fn conditional_conjugate_draw_log_density(
        &self,
        q: &[f64],
        block_idx: usize,
        seed: u64,
    ) -> Result<(String, Vec<f64>, f64), String> {
        let (theta, _) = self.unconstrain_to_constrained(q)?;
        let recon = self
            .compiled_general
            .as_ref()
            .and_then(|l| l.conjugate_recon.as_ref())
            .ok_or_else(|| format!("conjugate block {block_idx} out of range"))?;
        let blk = recon
            .blocks
            .get(block_idx)
            .ok_or_else(|| format!("conjugate block {block_idx} out of range"))?;
        let mut flat_params = vec![0.0_f64; recon.map.out_dim()];
        let mut prog_scratch = ProgramScratch::default();
        recon.eval_flat_with_scratch(&theta, &mut flat_params, &mut prog_scratch)?;
        let len = blk.group_count * blk.event_len;
        let mut out = vec![0.0_f64; len];
        let mut log_buf = vec![0.0_f64; blk.event_len];
        let mut rng = ReconstructedBlock::NonGaussianConjugate.stream(seed, block_idx);
        let log_cond =
            sample_conjugate_block_into(blk, &flat_params, &mut rng, &mut log_buf, &mut out, true)?;
        Ok((blk.eliminated_name.clone(), out, log_cond))
    }

    /// Computes exact analytical conditional multivariate Gaussian posterior `(mean_g, precision_g)`
    /// for each group `g` in eliminated non-centered multi-block `block_idx` given `q`.
    ///
    /// # Errors
    /// Returns an error string if `q` has the wrong length, lies outside support,
    /// or `block_idx` is out of range.
    #[allow(clippy::type_complexity)]
    pub fn conditional_nc_mv_moments(
        &self,
        q: &[f64],
        block_idx: usize,
    ) -> Result<Vec<(Vec<f64>, Vec<f64>)>, String> {
        let (theta, _) = self.unconstrain_to_constrained(q)?;
        let blk = self
            .nc_mv_blocks
            .get(block_idx)
            .ok_or_else(|| format!("nc mv block {block_idx} out of range"))?;
        nc_mv_conditional_moments(blk, &theta)
    }

    /// Computes exact analytical conditional multivariate Gaussian posterior
    /// `(mean_g, precision_g)` for each group `g` in eliminated multivariate block
    /// `block_idx` given unconstrained coordinate vector `q`.
    ///
    /// # Errors
    /// Returns an error string if `q` has the wrong length, lies outside support,
    /// or `block_idx` is out of range.
    #[allow(clippy::type_complexity)]
    pub fn conditional_mv_moments(
        &self,
        q: &[f64],
        block_idx: usize,
    ) -> Result<Vec<(Vec<f64>, Vec<f64>)>, String> {
        let (theta, _) = self.unconstrain_to_constrained(q)?;
        let blk = self
            .mv_blocks
            .get(block_idx)
            .ok_or_else(|| format!("mv block {block_idx} out of range"))?;
        mv_conditional_moments(blk, &theta)
    }

    /// Computes exact analytical conditional posterior `(mu_post, cov_post)` for eliminated
    /// Pass 4 dense RBF GP block `block_idx` given unconstrained coordinate vector `q`,
    /// under the true `K = α² R_ℓ(X) + j I` prior and `S = σ² I` observation noise.
    ///
    /// # Errors
    /// Returns an error string if `q` has the wrong length, lies outside support,
    /// or `block_idx` is out of range.
    pub fn conditional_dense_gp_moments(
        &self,
        q: &[f64],
        block_idx: usize,
    ) -> Result<(Vec<f64>, Vec<f64>), String> {
        let (theta, _) = self.unconstrain_to_constrained(q)?;
        let blk = self
            .dense_gp_blocks
            .get(block_idx)
            .ok_or_else(|| format!("dense GP block {block_idx} out of range"))?;
        dense_gp_conditional_moments(blk, &theta)
    }

    /// Computes cancellation-free QR conditional factor `(mu_post, factor_f, log_det_half)` for
    /// eliminated Pass 4 dense RBF GP block `block_idx` (`F F^T = cov_post`,
    /// `log_det_half = 0.5 * log det(cov_post)`), avoiding squaring the condition number of `K`.
    ///
    /// # Errors
    /// Returns an error string if `q` has the wrong length, lies outside support,
    /// or `block_idx` is out of range.
    pub fn conditional_dense_gp_factor(
        &self,
        q: &[f64],
        block_idx: usize,
    ) -> Result<(Vec<f64>, Vec<f64>, f64), String> {
        let (theta, _) = self.unconstrain_to_constrained(q)?;
        let blk = self
            .dense_gp_blocks
            .get(block_idx)
            .ok_or_else(|| format!("dense GP block {block_idx} out of range"))?;
        dense_gp_conditional_factor(blk, &theta)
    }

    /// Computes exact analytical conditional posterior `(mu_post, cov_post)` for eliminated
    /// Pass 4 latent Kronecker 2D GP block `block_idx` given unconstrained coordinates `q`.
    ///
    /// # Errors
    /// Returns an error string if `q` has the wrong length, lies outside support,
    /// or `block_idx` is out of range.
    pub fn conditional_kronecker_gp_moments(
        &self,
        q: &[f64],
        block_idx: usize,
    ) -> Result<(Vec<f64>, Vec<f64>), String> {
        let (theta, _) = self.unconstrain_to_constrained(q)?;
        let blk = self
            .kronecker_gp_blocks
            .get(block_idx)
            .ok_or_else(|| format!("Kronecker GP block {block_idx} out of range"))?;
        kronecker_gp_conditional_moments(blk, &theta)
    }

    /// Computes exact conditional redraw moments `(mean_m, sd_m, mu_eff, u_zs)` for Pass 5
    /// Helmert intercept-mean collapse block `block_idx` given unconstrained coordinates `q`.
    ///
    /// # Errors
    /// Returns an error string if `q` has the wrong length, lies outside support,
    /// or `block_idx` is out of range.
    pub fn conditional_helmert_moments(
        &self,
        q: &[f64],
        block_idx: usize,
    ) -> Result<(f64, f64, f64, Vec<f64>), String> {
        let (theta, _) = self.unconstrain_to_constrained(q)?;
        let blk = self
            .helmert_blocks
            .get(block_idx)
            .ok_or_else(|| format!("Helmert block {block_idx} out of range"))?;
        let mu_eff = theta[blk.mu_eff_offset];
        let mu_0 = blk.mu_0.eval(&theta);
        let tau_0 = blk.tau_0.eval(&theta);
        let sigma = blk.sigma.eval(&theta);
        if !(tau_0 > 0.0 && tau_0.is_finite() && sigma > 0.0 && sigma.is_finite()) {
            return Err("Helmert collapse prior scales must be strictly positive".into());
        }
        if blk.group_len == 0 {
            return Ok((0.0, 0.0, mu_eff, Vec::new()));
        }
        let scale_u = if blk.non_centered_zs { sigma } else { 1.0 };
        let u_zs: Vec<f64> = theta[blk.u_zs_offset..blk.u_zs_offset + blk.group_len]
            .iter()
            .map(|&v| scale_u * v)
            .collect();
        let (mean_m, sd_m) =
            helmert_conditional_redraw_moments(mu_eff, mu_0, tau_0, sigma, blk.group_len);
        Ok((mean_m, sd_m, mu_eff, u_zs))
    }

    /// Computes exact independent marginal prior standard deviation and scaled contrast vector
    /// `(sd_m, u_zs_scaled)` for Pass 5 standalone Helmert `u - mean(u)` dead-mean block
    /// `block_idx` given unconstrained coordinates `q`.
    ///
    /// # Errors
    /// Returns an error string if `q` has the wrong length, lies outside support,
    /// or `block_idx` is out of range.
    pub fn conditional_helmert_zero_mean_moments(
        &self,
        q: &[f64],
        block_idx: usize,
    ) -> Result<(f64, Vec<f64>), String> {
        let (theta, _) = self.unconstrain_to_constrained(q)?;
        let blk = self
            .helmert_zero_mean_blocks
            .get(block_idx)
            .ok_or_else(|| format!("Helmert zero-mean block {block_idx} out of range"))?;
        let (sigma, sd_m) = blk.validate_scale_and_sd_m(&theta)?;
        let scale_u = if blk.non_centered_zs { sigma } else { 1.0 };
        let u_zs: Vec<f64> = theta[blk.u_zs_offset..blk.u_zs_offset + blk.group_len]
            .iter()
            .map(|&v| scale_u * v)
            .collect();
        Ok((sd_m, u_zs))
    }

    fn unconstrain_to_constrained_into(
        &self,
        q: &[f64],
        out: &mut [f64],
        prog_scratch: &mut ProgramScratch,
    ) -> Result<f64, String> {
        if q.len() != self.layout.total_dim {
            return Err(format!(
                "expected q of len {}, got {}",
                self.layout.total_dim,
                q.len()
            ));
        }
        for &qi in q {
            if !qi.is_finite() {
                return Err("non-finite coordinate in q".into());
            }
        }
        if let Some(lowered) = &self.compiled_general {
            debug_assert_eq!(out.len(), self.constrained_dim + 1);
            lowered.forward_map.eval_with_scratch(q, out, prog_scratch);
            if out.iter().any(|v| !v.is_finite()) {
                return Err("non-finite constrained transform output".into());
            }
            return Ok(out[self.constrained_dim]);
        }
        debug_assert_eq!(out.len(), self.constrained_dim);
        let mut log_jac = 0.0;
        for st in &self.storage {
            let u_slice = &q[st.u_offset..st.u_offset + st.u_len];
            let x_slice = &mut out[st.c_offset..st.c_offset + st.c_len];
            log_jac += st.bijector.forward(u_slice, x_slice)?;
        }
        Ok(log_jac)
    }

    fn unconstrain_to_constrained(&self, q: &[f64]) -> Result<(Vec<f64>, f64), String> {
        let buf_len = if self.compiled_general.is_some() {
            self.constrained_dim + 1
        } else {
            self.constrained_dim
        };
        let mut out = vec![0.0; buf_len];
        let mut scratch = ProgramScratch::default();
        let log_jac = self.unconstrain_to_constrained_into(q, &mut out, &mut scratch)?;
        out.truncate(self.constrained_dim);
        Ok((out, log_jac))
    }

    /// Compiles a zero-allocation, integer-indexed reconstruction plan for the requested
    /// `(var_name, row_major_index)` output slots (and optional original unconstrained slots).
    ///
    /// # Errors
    /// Returns an error string if any requested slot variable is missing or out of bounds.
    #[allow(clippy::too_many_lines)]
    pub fn compile_flat_reconstruct_plan(
        &self,
        slots: &[(&str, usize)],
        unc_sources: &[FlatUncSource],
    ) -> Result<FlatReconstructPlan, String> {
        let theta_buf_len = if self.compiled_general.is_some() {
            self.constrained_dim + 1
        } else {
            self.constrained_dim
        };
        let mut cursor = theta_buf_len;
        let mut var_ranges: BTreeMap<String, (usize, usize)> = BTreeMap::new();

        // 1. Surviving constrained state variables live directly in `values[0..constrained_dim]`.
        if let Some(lowered) = &self.compiled_general {
            for lv in &lowered.vars {
                var_ranges.insert(lv.name.clone(), (lv.c_offset, lv.c_len));
            }
        } else {
            for st in &self.storage {
                var_ranges.insert(st.name.clone(), (st.c_offset, st.c_len));
            }
        }

        // 1b. Pass 5 non-centered blocks.
        let mut nc_recon_offset = 0usize;
        let mut nc_block_offsets = Vec::with_capacity(self.nc_blocks.len());
        if let Some(lowered) = &self.compiled_general {
            if let Some(nc_recon) = &lowered.nc_recon {
                nc_recon_offset = cursor;
                cursor += nc_recon.map.out_dim();
                for (name, off, len) in &nc_recon.slices {
                    var_ranges.insert(name.clone(), (nc_recon_offset + *off, *len));
                }
            }
        } else {
            for blk in &self.nc_blocks {
                let off = cursor;
                cursor += blk.group_count;
                nc_block_offsets.push(off);
                var_ranges.insert(blk.centered_name.clone(), (off, blk.group_count));
            }
        }

        // 2. Pass 4 1D Gaussian blocks.
        let mut block_offsets = Vec::with_capacity(self.blocks.len());
        for blk in &self.blocks {
            let off = cursor;
            let len = blk.groups.len();
            cursor += len;
            block_offsets.push(off);
            var_ranges.insert(blk.eliminated_name.clone(), (off, len));
        }

        // 2m. Pass 4 multi-obs masked blocks.
        let mut multi_obs_offsets = Vec::with_capacity(self.plan.multi_obs_eliminations.len());
        if !self.plan.multi_obs_eliminations.is_empty() {
            let recon = self
                .compiled_general
                .as_ref()
                .and_then(|l| l.multi_obs_recon.as_ref())
                .ok_or_else(|| "missing compiled multi-obs reconstruction evaluator".to_owned())?;
            for (b_idx, elim) in self.plan.multi_obs_eliminations.iter().enumerate() {
                let &(_, _, group_count) = recon
                    .blocks
                    .get(b_idx)
                    .ok_or_else(|| format!("multi-obs block {b_idx} out of range"))?;
                let off = cursor;
                cursor += group_count;
                multi_obs_offsets.push(off);
                var_ranges.insert(elim.eliminated_name.clone(), (off, group_count));
            }
        }

        // 2m2. Pass 4 2D non-centered BlockDiag(M) blocks.
        let mut nc_2d_offsets = Vec::with_capacity(self.plan.nc_2d_eliminations.len());
        if !self.plan.nc_2d_eliminations.is_empty() {
            let recon = self
                .compiled_general
                .as_ref()
                .and_then(|l| l.nc_2d_recon.as_ref())
                .ok_or_else(|| "missing compiled nc-2d reconstruction evaluator".to_owned())?;
            for (b_idx, elim) in self.plan.nc_2d_eliminations.iter().enumerate() {
                let &(_, _, feature_count, group_count) = recon
                    .blocks
                    .get(b_idx)
                    .ok_or_else(|| format!("nc-2d block {b_idx} out of range"))?;
                let off = cursor;
                let len = feature_count * group_count;
                cursor += len;
                nc_2d_offsets.push(off);
                var_ranges.insert(elim.eliminated_name.clone(), (off, len));
            }
        }

        // 2a. Pass 4 MV blocks.
        let mut mv_block_offsets = Vec::with_capacity(self.mv_blocks.len());
        for blk in &self.mv_blocks {
            let off = cursor;
            let len = blk.group_count * blk.feature_dim;
            cursor += len;
            mv_block_offsets.push(off);
            var_ranges.insert(blk.eliminated_name.clone(), (off, len));
        }

        // 2a2. Pass 4 NC-MV blocks.
        let mut nc_mv_block_offsets = Vec::with_capacity(self.nc_mv_blocks.len());
        for blk in &self.nc_mv_blocks {
            let base = cursor;
            let len = blk.group_count * blk.feature_dim;
            cursor += len;
            nc_mv_block_offsets.push(base);
            for (r, name) in blk.eliminated_names.iter().enumerate() {
                var_ranges.insert(name.clone(), (base + r * blk.group_count, blk.group_count));
            }
        }

        // 2a3. Pass 4 certified dense RBF GP blocks (non-deduplicating Matheron reconstruction).
        let mut dense_gp_block_offsets = Vec::with_capacity(self.dense_gp_blocks.len());
        for blk in &self.dense_gp_blocks {
            let off = cursor;
            cursor += blk.n;
            dense_gp_block_offsets.push(off);
            var_ranges.insert(blk.eliminated_name.clone(), (off, blk.n));
        }

        // 2a3b. Pass 4 certified separable Kronecker 2D GP blocks (latent form only).
        let mut kronecker_gp_block_offsets = Vec::with_capacity(self.kronecker_gp_blocks.len());
        for blk in &self.kronecker_gp_blocks {
            if let Some(name) = &blk.eliminated_name {
                let off = cursor;
                let len = blk.axis1.n * blk.axis2.n;
                cursor += len;
                kronecker_gp_block_offsets.push(Some(off));
                var_ranges.insert(name.clone(), (off, len));
            } else {
                kronecker_gp_block_offsets.push(None);
            }
        }

        // 2a3c. Pass 5 certified Helmert intercept-mean collapse blocks (`mu` + `u[K]`).
        let mut helmert_block_offsets = Vec::with_capacity(self.helmert_blocks.len());
        for blk in &self.helmert_blocks {
            let mu_off = cursor;
            cursor += 1;
            let u_off = cursor;
            cursor += blk.group_len;
            helmert_block_offsets.push((mu_off, u_off));
            var_ranges.insert(blk.intercept_name.clone(), (mu_off, 1));
            var_ranges.insert(blk.group_name.clone(), (u_off, blk.group_len));
        }

        // 2a3d. Pass 5 certified standalone Helmert `u - mean(u)` dead-mean blocks (`u[K]`).
        let mut helmert_zero_mean_block_offsets =
            Vec::with_capacity(self.helmert_zero_mean_blocks.len());
        for blk in &self.helmert_zero_mean_blocks {
            let u_off = cursor;
            cursor += blk.group_len;
            helmert_zero_mean_block_offsets.push(u_off);
            var_ranges.insert(blk.group_name.clone(), (u_off, blk.group_len));
        }

        // 2a4. Pass 4 certified dynamic sparse Gaussian blocks (exact L^T triangular solve).
        let mut dynamic_block_offsets =
            Vec::with_capacity(self.plan.dynamic_block_eliminations.len());
        if !self.plan.dynamic_block_eliminations.is_empty() {
            let recon = self
                .compiled_general
                .as_ref()
                .and_then(|l| l.dynamic_block_recon.as_ref())
                .ok_or_else(|| {
                    "missing compiled dynamic block reconstruction evaluator".to_owned()
                })?;
            for (b_idx, blk) in recon.blocks.iter().enumerate() {
                let _ = b_idx;
                let base = cursor;
                let dim = blk.plan.dim();
                cursor += dim;
                dynamic_block_offsets.push(base);
                for (name, v_off, v_len) in &blk.vars {
                    var_ranges.insert(name.clone(), (base + v_off, *v_len));
                }
            }
        }

        // 2a5. Pass 4 certified non-Gaussian conjugate blocks (exact Beta/Gamma/Dirichlet redraw).
        let mut conjugate_block_offsets =
            Vec::with_capacity(self.plan.conjugate_eliminations.len());
        if !self.plan.conjugate_eliminations.is_empty() {
            let recon = self
                .compiled_general
                .as_ref()
                .and_then(|l| l.conjugate_recon.as_ref())
                .ok_or_else(|| "missing compiled conjugate reconstruction evaluator".to_owned())?;
            for blk in &recon.blocks {
                let off = cursor;
                let len = blk.group_count * blk.event_len;
                cursor += len;
                conjugate_block_offsets.push(off);
                var_ranges.insert(blk.eliminated_name.clone(), (off, len));
            }
        }

        // 2b. Pass 3 HMM discrete blocks.
        let mut hmm_block_offsets = Vec::with_capacity(self.hmm_blocks.len());
        for hmm in &self.hmm_blocks {
            let off = cursor;
            cursor += hmm.time_len;
            hmm_block_offsets.push(off);
            var_ranges.insert(hmm.discrete_name.clone(), (off, hmm.time_len));
        }

        // 3. Emits evaluator or Atom::Ref alias fallback.
        let mut run_emits = false;
        let mut emits_input_ranges = Vec::new();
        let mut emits_out_offset = cursor;
        let mut checked_emit_slices = Vec::new();
        if let Some(emits_eval) = &self.emits_eval {
            let requested_names: BTreeSet<&str> = slots
                .iter()
                .map(|(n, _)| *n)
                .chain(unc_sources.iter().filter_map(|s| match s {
                    FlatUncSource::SurvivingQ { .. } => None,
                    FlatUncSource::Reconstructed { var_name, .. } => Some(var_name.as_str()),
                }))
                .collect();
            let any_emit_needed = emits_eval
                .emit_slices
                .iter()
                .any(|(name, _, _)| requested_names.contains(name.as_str()));
            if any_emit_needed {
                run_emits = true;
                emits_input_ranges.reserve(emits_eval.param_order.len());
                for (name, expected_len) in &emits_eval.param_order {
                    let &(src_off, src_len) = var_ranges.get(name).ok_or_else(|| {
                        format!("missing reconstructed parameter `{name}` for emit eval")
                    })?;
                    if src_len != *expected_len {
                        return Err(format!(
                            "reconstructed parameter `{name}` len {src_len} != expected {expected_len}"
                        ));
                    }
                    emits_input_ranges.push((src_off, src_len));
                }
                emits_out_offset = cursor;
                cursor += emits_eval.map.out_dim();
                for (name, off, len) in &emits_eval.emit_slices {
                    let abs_off = emits_out_offset + *off;
                    let prev = var_ranges.insert(name.clone(), (abs_off, *len));
                    if requested_names.contains(name.as_str()) {
                        checked_emit_slices.push(CheckedEmitSlice {
                            offset: abs_off,
                            len: *len,
                            fallback_offset: prev
                                .and_then(|(p_off, p_len)| (p_len == *len).then_some(p_off)),
                            name: name.clone(),
                        });
                    }
                }
            }
        } else {
            for emit in &self.plan.model.emits {
                if let Some(ExprKind::Atom {
                    atom: Atom::Ref(vid),
                    ..
                }) = self.plan.model.exprs.get(emit.expr).map(|n| &n.kind)
                    && let Some(var) = self.plan.model.var(*vid)
                    && let Some(&range) = var_ranges.get(&var.name)
                {
                    var_ranges.insert(emit.name.clone(), range);
                }
            }
        }

        // 4. Resolve output slots to integer buffer indices.
        let mut output_slots = Vec::with_capacity(slots.len());
        for &(var_name, elem_index) in slots {
            let &(base, len) = var_ranges
                .get(var_name)
                .ok_or_else(|| format!("reconstructed draw missing parameter/emit `{var_name}`"))?;
            if elem_index >= len {
                return Err(format!(
                    "reconstructed `{var_name}` len {len} out of bounds at index {elem_index}"
                ));
            }
            output_slots.push(FlatOutputSlot {
                buf_index: base + elem_index,
                name: var_name.to_owned(),
            });
        }

        // 5. Resolve unconstrained extraction instructions.
        let mut unc_copies = Vec::with_capacity(unc_sources.len());
        let mut unc_dim = 0usize;
        for src in unc_sources {
            match src {
                FlatUncSource::SurvivingQ { offset, len } => {
                    unc_copies.push(CompiledUncCopy::FromQ {
                        q_offset: *offset,
                        len: *len,
                    });
                    unc_dim += *len;
                }
                FlatUncSource::Reconstructed { var_name, len } => {
                    let &(base, actual_len) = var_ranges.get(var_name).ok_or_else(|| {
                        format!("reconstructed draw missing real-support parameter `{var_name}`")
                    })?;
                    if actual_len != *len {
                        return Err(format!(
                            "unconstrained slot `{var_name}` len {actual_len} != expected {len}"
                        ));
                    }
                    unc_copies.push(CompiledUncCopy::FromBuf {
                        buf_offset: base,
                        len: *len,
                    });
                    unc_dim += *len;
                }
            }
        }

        Ok(FlatReconstructPlan {
            theta_buf_len,
            total_buf_len: cursor,
            nc_recon_offset,
            nc_block_offsets,
            block_offsets,
            multi_obs_offsets,
            nc_2d_offsets,
            mv_block_offsets,
            nc_mv_block_offsets,
            dense_gp_block_offsets,
            kronecker_gp_block_offsets,
            helmert_block_offsets,
            helmert_zero_mean_block_offsets,
            dynamic_block_offsets,
            conjugate_block_offsets,
            hmm_block_offsets,
            run_emits,
            emits_input_ranges,
            emits_out_offset,
            checked_emit_slices,
            output_slots,
            unc_copies,
            unc_dim,
        })
    }

    /// Reconstructs one draw at unconstrained coordinates `q` directly into `out_row`
    /// using precomputed integer slot indices (`plan`) and reusable `scratch`.
    ///
    /// Performs zero heap allocations per draw in steady state, computes
    /// `unconstrain_to_constrained(q)` once, and produces strictly bit-identical values
    /// to [`Posterior::reconstruct`].
    ///
    /// # Errors
    /// Returns an error string if `q` or `out_row` has wrong length, `q` lies outside support,
    /// or any reconstructed output is non-finite.
    #[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
    pub fn reconstruct_flat_into(
        &self,
        q: &[f64],
        seed: u64,
        plan: &FlatReconstructPlan,
        scratch: &mut ReconstructScratch,
        out_row: &mut [f64],
    ) -> Result<(), String> {
        if out_row.len() != plan.output_slots.len() {
            return Err(format!(
                "flat reconstruct out_row len {} != expected {}",
                out_row.len(),
                plan.output_slots.len()
            ));
        }
        if scratch.values.len() != plan.total_buf_len {
            scratch.values.resize(plan.total_buf_len, 0.0);
        }

        // 1. Transform unconstrained `q` -> constrained surviving `theta` ONCE.
        let _ = self.unconstrain_to_constrained_into(
            q,
            &mut scratch.values[..plan.theta_buf_len],
            &mut scratch.forward_prog,
        )?;

        let (theta_part, rest) = scratch.values.split_at_mut(plan.theta_buf_len);
        let theta = &theta_part[..self.constrained_dim];

        // 1b. Exact deterministic reconstruction for Pass 5 non-centered blocks.
        if let Some(lowered) = &self.compiled_general {
            if let Some(nc_recon) = &lowered.nc_recon {
                let rel = plan.nc_recon_offset - plan.theta_buf_len;
                let out_len = nc_recon.map.out_dim();
                nc_recon.eval_into_with_scratch(
                    theta,
                    &mut rest[rel..rel + out_len],
                    &mut scratch.nc_prog,
                )?;
            }
        } else {
            for (blk, &abs_off) in self.nc_blocks.iter().zip(&plan.nc_block_offsets) {
                let loc = blk.loc.eval(theta);
                let scale = blk.scale.eval(theta);
                let rel = abs_off - plan.theta_buf_len;
                let dst = &mut rest[rel..rel + blk.group_count];
                for (g, d) in dst.iter_mut().enumerate() {
                    *d = loc + scale * theta[blk.z_offset + g];
                }
            }
        }

        // 2. Exact conditional Gaussian reconstruction K(q, seed) for every 1D eliminated block.
        for (b_idx, (blk, &abs_off)) in self.blocks.iter().zip(&plan.block_offsets).enumerate() {
            let mut rng = ReconstructedBlock::Gaussian.stream(seed, b_idx);
            let (mu, tau, sigma) = blk
                .hyperparameters(theta)
                .filter(|(_, tau, sigma)| tau.is_finite() && sigma.is_finite())
                .ok_or_else(|| "prior and observation sd must be strictly positive".to_owned())?;
            let rel = abs_off - plan.theta_buf_len;
            let dst = &mut rest[rel..rel + blk.groups.len()];
            for (g, d) in blk.groups.iter().zip(dst.iter_mut()) {
                let (mean, sd) = if blk.is_non_centered {
                    g.conditional_non_centered(mu, tau, sigma)
                } else {
                    g.conditional(mu, tau, sigma)
                };
                let z = rng.normal_f64();
                *d = mean + sd * z;
            }
        }

        // 2m. Exact conditional Gaussian reconstruction for every multi-obs masked block.
        if !self.plan.multi_obs_eliminations.is_empty() {
            let recon = self
                .compiled_general
                .as_ref()
                .and_then(|l| l.multi_obs_recon.as_ref())
                .ok_or_else(|| "multi-obs block 0 out of range".to_owned())?;
            if scratch.multi_obs_moments.len() != recon.map.out_dim() {
                scratch.multi_obs_moments.resize(recon.map.out_dim(), 0.0);
            }
            recon.eval_flat_with_scratch(
                theta,
                &mut scratch.multi_obs_moments,
                &mut scratch.multi_obs_prog,
            )?;
            for (b_idx, &abs_off) in plan.multi_obs_offsets.iter().enumerate() {
                let &(ref name, m_off, group_count) = recon
                    .blocks
                    .get(b_idx)
                    .ok_or_else(|| format!("multi-obs block {b_idx} out of range"))?;
                let mut rng = ReconstructedBlock::GaussianMultiObs.stream(seed, b_idx);
                let rel = abs_off - plan.theta_buf_len;
                let dst = &mut rest[rel..rel + group_count];
                for (g, d) in dst.iter_mut().enumerate() {
                    let mean = scratch.multi_obs_moments[m_off + 2 * g];
                    let sd = scratch.multi_obs_moments[m_off + 2 * g + 1];
                    if !mean.is_finite() || !sd.is_finite() || sd <= 0.0 {
                        return Err(format!(
                            "invalid conditional moments for `{name}[{g}]`: mean={mean}, sd={sd}"
                        ));
                    }
                    let z = rng.normal_f64();
                    *d = mean + sd * z;
                }
            }
        }

        // 2m2. Exact Cholesky conditional reconstruction for every 2D non-centered BlockDiag(M) block.
        if !self.plan.nc_2d_eliminations.is_empty() {
            let recon = self
                .compiled_general
                .as_ref()
                .and_then(|l| l.nc_2d_recon.as_ref())
                .ok_or_else(|| "nc-2d block 0 out of range".to_owned())?;
            if scratch.nc_2d_params.len() != recon.map.out_dim() {
                scratch.nc_2d_params.resize(recon.map.out_dim(), 0.0);
            }
            recon.eval_flat_with_scratch(
                theta,
                &mut scratch.nc_2d_params,
                &mut scratch.nc_2d_prog,
            )?;
            for (b_idx, &abs_off) in plan.nc_2d_offsets.iter().enumerate() {
                let &(ref name, p_off, m, group_count) = recon
                    .blocks
                    .get(b_idx)
                    .ok_or_else(|| format!("nc-2d block {b_idx} out of range"))?;
                let mut rng = ReconstructedBlock::GaussianNc2d.stream(seed, b_idx);
                let rel = abs_off - plan.theta_buf_len;
                let dst = &mut rest[rel..rel + m * group_count];
                let tri_len = m * (m + 1) / 2;
                let stride = m + tri_len;
                scratch.nc_2d_eps.resize(m, 0.0);
                for g in 0..group_count {
                    let base = p_off + g * stride;
                    let mean_slice = &scratch.nc_2d_params[base..base + m];
                    let chol_packed = &scratch.nc_2d_params[base + m..base + stride];
                    for e in &mut scratch.nc_2d_eps {
                        *e = rng.normal_f64();
                    }
                    // Back-solve `C_g^T delta = eps` in-place (lower-packed `C_g` entry `(r, c)` is at `r*(r+1)/2 + c`).
                    for r in (0..m).rev() {
                        let diag = chol_packed[r * (r + 1) / 2 + r];
                        if !diag.is_finite() || diag <= 0.0 {
                            return Err(format!(
                                "invalid conditional Cholesky diag for `{name}` group {g}: {diag}"
                            ));
                        }
                        let mut rhs = scratch.nc_2d_eps[r];
                        for c in (r + 1)..m {
                            rhs -= chol_packed[c * (c + 1) / 2 + r] * scratch.nc_2d_eps[c];
                        }
                        scratch.nc_2d_eps[r] = rhs / diag;
                    }
                    for r in 0..m {
                        let val = mean_slice[r] + scratch.nc_2d_eps[r];
                        if !val.is_finite() {
                            return Err(format!(
                                "non-finite conditional draw for `{name}[{r}, {g}]`"
                            ));
                        }
                        dst[r * group_count + g] = val;
                    }
                }
            }
        }

        // 2a. Exact Cholesky conditional reconstruction for every multivariate BlockDiag(k) block.
        for (b_idx, (blk, &abs_off)) in self
            .mv_blocks
            .iter()
            .zip(&plan.mv_block_offsets)
            .enumerate()
        {
            let mut rng = ReconstructedBlock::GaussianMv.stream(seed, b_idx);
            let rel = abs_off - plan.theta_buf_len;
            let len = blk.group_count * blk.feature_dim;
            reconstruct_mv_block_into(
                blk,
                theta,
                &mut rng,
                &mut scratch.mv_work,
                &mut scratch.mv_z,
                &mut rest[rel..rel + len],
            )?;
        }

        // 2a2. Exact QR conditional reconstruction for every non-centered multi-block BlockDiag(k).
        for (b_idx, (blk, &abs_off)) in self
            .nc_mv_blocks
            .iter()
            .zip(&plan.nc_mv_block_offsets)
            .enumerate()
        {
            let mut rng = ReconstructedBlock::GaussianNcMv.stream(seed, b_idx);
            let rel = abs_off - plan.theta_buf_len;
            let len = blk.group_count * blk.feature_dim;
            reconstruct_nc_mv_block_into(
                blk,
                theta,
                &mut rng,
                &mut scratch.mv_work,
                &mut scratch.mv_mu,
                &mut scratch.mv_tau,
                &mut scratch.mv_z,
                &mut rest[rel..rel + len],
            )?;
        }

        // 2a3. Exact non-deduplicating Matheron reconstruction for every Pass 4 dense GP block.
        for (b_idx, (blk, &abs_off)) in self
            .dense_gp_blocks
            .iter()
            .zip(&plan.dense_gp_block_offsets)
            .enumerate()
        {
            let mut rng = ReconstructedBlock::DenseGp.stream(seed, b_idx);
            let rel = abs_off - plan.theta_buf_len;
            reconstruct_dense_gp_matheron_into(
                blk,
                theta,
                &mut rng,
                &mut scratch.dense_gp_scratch,
                &mut rest[rel..rel + blk.n],
            )?;
        }

        // 2a3b. Exact spectral conditional reconstruction for every Pass 4 latent Kronecker 2D GP block.
        for (b_idx, (blk, &opt_off)) in self
            .kronecker_gp_blocks
            .iter()
            .zip(&plan.kronecker_gp_block_offsets)
            .enumerate()
        {
            if let Some(abs_off) = opt_off {
                let mut rng = ReconstructedBlock::KroneckerGp.stream(seed, b_idx);
                let rel = abs_off - plan.theta_buf_len;
                let len = blk.axis1.n * blk.axis2.n;
                reconstruct_kronecker_gp_into(
                    blk,
                    theta,
                    &mut rng,
                    &mut scratch.kronecker_gp_scratch,
                    &mut rest[rel..rel + len],
                )?;
            }
        }

        // 2a3c. Exact fiberwise Gaussian conditional redraw `m | mu_eff` for Pass 5 Helmert collapse.
        for (b_idx, (blk, &(mu_abs, u_abs))) in self
            .helmert_blocks
            .iter()
            .zip(&plan.helmert_block_offsets)
            .enumerate()
        {
            let mut rng = ReconstructedBlock::Helmert.stream(seed, b_idx);
            let mu_eff = theta[blk.mu_eff_offset];
            if blk.group_len == 0 {
                rest[mu_abs - plan.theta_buf_len] = mu_eff;
                continue;
            }
            let mu_0 = blk.mu_0.eval(theta);
            let tau_0 = blk.tau_0.eval(theta);
            let sigma = blk.sigma.eval(theta);
            let (mean_m, sd_m) =
                helmert_conditional_redraw_moments(mu_eff, mu_0, tau_0, sigma, blk.group_len);
            let m = mean_m + sd_m * rng.normal_f64();
            rest[mu_abs - plan.theta_buf_len] = mu_eff - m;
            let u_rel = u_abs - plan.theta_buf_len;
            let scale_u = if blk.non_centered_zs { sigma } else { 1.0 };
            for g in 0..blk.group_len {
                rest[u_rel + g] = m + scale_u * theta[blk.u_zs_offset + g];
            }
        }

        // 2a3d. Exact independent Gaussian mean redraw `m ~ N(0, sigma^2 / K)` for Pass 5
        // standalone Helmert `u - mean(u)` dead-mean elimination.
        for (b_idx, (blk, &u_abs)) in self
            .helmert_zero_mean_blocks
            .iter()
            .zip(&plan.helmert_zero_mean_block_offsets)
            .enumerate()
        {
            let mut rng = ReconstructedBlock::HelmertZeroMean.stream(seed, b_idx);
            let (sigma, sd_m) = blk.validate_scale_and_sd_m(theta)?;
            let m = sd_m * rng.normal_f64();
            let u_rel = u_abs - plan.theta_buf_len;
            let scale_u = if blk.non_centered_zs { sigma } else { 1.0 };
            for g in 0..blk.group_len {
                rest[u_rel + g] = m + scale_u * theta[blk.u_zs_offset + g];
            }
        }

        // 2a4. Exact sparse Cholesky L^T conditional reconstruction for every Pass 4 dynamic block.
        if !self.plan.dynamic_block_eliminations.is_empty() {
            let recon = self
                .compiled_general
                .as_ref()
                .and_then(|l| l.dynamic_block_recon.as_ref())
                .ok_or_else(|| "dynamic block 0 out of range".to_owned())?;
            if scratch.dynamic_block_params.len() != recon.map.out_dim() {
                scratch
                    .dynamic_block_params
                    .resize(recon.map.out_dim(), 0.0);
            }
            recon.eval_flat_with_scratch(
                theta,
                &mut scratch.dynamic_block_params,
                &mut scratch.dynamic_block_prog,
            )?;
            for (b_idx, &abs_off) in plan.dynamic_block_offsets.iter().enumerate() {
                let blk = recon
                    .blocks
                    .get(b_idx)
                    .ok_or_else(|| format!("dynamic block {b_idx} out of range"))?;
                let dim = blk.plan.dim();
                if scratch.dynamic_block_z.len() < dim {
                    scratch.dynamic_block_z.resize(dim, 0.0);
                }
                if scratch.dynamic_block_x_perm.len() < dim {
                    scratch.dynamic_block_x_perm.resize(dim, 0.0);
                }
                let mut rng = ReconstructedBlock::DynamicBlock.stream(seed, b_idx);
                for z in &mut scratch.dynamic_block_z[..dim] {
                    *z = rng.normal_f64();
                }
                let rel = abs_off - plan.theta_buf_len;
                recon.sample_block_into(
                    b_idx,
                    &scratch.dynamic_block_params,
                    &scratch.dynamic_block_z[..dim],
                    &mut scratch.dynamic_block_ws,
                    &mut scratch.dynamic_block_x_perm[..dim],
                    &mut rest[rel..rel + dim],
                )?;
            }
        }

        // 2a5. Exact conditional redraw for every Pass 4 non-Gaussian conjugate block.
        if !self.plan.conjugate_eliminations.is_empty() {
            let recon = self
                .compiled_general
                .as_ref()
                .and_then(|l| l.conjugate_recon.as_ref())
                .ok_or_else(|| "conjugate block 0 out of range".to_owned())?;
            if scratch.conjugate_params.len() != recon.map.out_dim() {
                scratch.conjugate_params.resize(recon.map.out_dim(), 0.0);
            }
            recon.eval_flat_with_scratch(
                theta,
                &mut scratch.conjugate_params,
                &mut scratch.conjugate_prog,
            )?;
            for (b_idx, &abs_off) in plan.conjugate_block_offsets.iter().enumerate() {
                let blk = recon
                    .blocks
                    .get(b_idx)
                    .ok_or_else(|| format!("conjugate block {b_idx} out of range"))?;
                if scratch.conjugate_log_g.len() < blk.event_len {
                    scratch.conjugate_log_g.resize(blk.event_len, 0.0);
                }
                let mut rng = ReconstructedBlock::NonGaussianConjugate.stream(seed, b_idx);
                let rel = abs_off - plan.theta_buf_len;
                let len = blk.group_count * blk.event_len;
                let _ = sample_conjugate_block_into(
                    blk,
                    &scratch.conjugate_params,
                    &mut rng,
                    &mut scratch.conjugate_log_g[..blk.event_len],
                    &mut rest[rel..rel + len],
                    false,
                )?;
            }
        }

        // 2b. Exact FFBS discrete state reconstruction for every Pass 3 HMM block.
        for (idx, (hmm, &abs_off)) in self
            .hmm_blocks
            .iter()
            .zip(&plan.hmm_block_offsets)
            .enumerate()
        {
            let mut rng = ReconstructedBlock::HmmPath.stream(seed, idx);
            ffbs_sample_with_scratch(
                hmm,
                theta,
                &mut rng,
                &mut scratch.hmm_alpha,
                &mut scratch.hmm_scratch,
                &mut scratch.hmm_path,
            )?;
            let rel = abs_off - plan.theta_buf_len;
            let dst = &mut rest[rel..rel + hmm.time_len];
            for (d, &s) in dst.iter_mut().zip(&scratch.hmm_path) {
                *d = s as f64;
            }
        }

        // 3. Populate requested deterministic `emit` generated quantities.
        if plan.run_emits
            && let Some(emits_eval) = &self.emits_eval
        {
            scratch.emits_in.clear();
            for &(src_off, len) in &plan.emits_input_ranges {
                scratch
                    .emits_in
                    .extend_from_slice(&scratch.values[src_off..src_off + len]);
            }
            let e_base = plan.emits_out_offset;
            let e_len = emits_eval.map.out_dim();
            emits_eval.eval_flat_with_scratch(
                &scratch.emits_in,
                &mut scratch.values[e_base..e_base + e_len],
                &mut scratch.emits_prog,
            );
            for chk in &plan.checked_emit_slices {
                if !scratch.values[chk.offset..chk.offset + chk.len]
                    .iter()
                    .all(|v| v.is_finite())
                {
                    if let Some(fb) = chk.fallback_offset {
                        scratch.values.copy_within(fb..fb + chk.len, chk.offset);
                    } else {
                        return Err(format!(
                            "reconstructed draw missing parameter/emit `{}`",
                            chk.name
                        ));
                    }
                }
            }
        }

        // 4. Gather flat constrained output row using precomputed integer indices.
        for (dst, slot) in out_row.iter_mut().zip(&plan.output_slots) {
            let v = scratch.values[slot.buf_index];
            if !v.is_finite() {
                return Err(format!(
                    "non-finite reconstructed value for `{}`: {v}",
                    slot.name
                ));
            }
            *dst = v;
        }

        Ok(())
    }

    /// Evaluates log-density only (without computing gradients) using reusable `scratch`.
    pub fn eval_value(&self, q: &[f64], scratch: &mut ReducedScratch) -> Outcome {
        let u_dim = self.layout.total_dim;
        if q.len() != u_dim {
            return Outcome::Fault {
                site: self.plan.model.span,
                kind: FaultKind::DimensionMismatch,
                message: format!("expected len {u_dim}, got {}", q.len()),
            };
        }
        for &qi in q {
            if !qi.is_finite() {
                return Outcome::Fault {
                    site: self.plan.model.span,
                    kind: if qi.is_nan() {
                        FaultKind::NaN
                    } else {
                        FaultKind::Infinity
                    },
                    message: "non-finite input coordinate".into(),
                };
            }
        }
        if let Some(lowered) = &self.compiled_general {
            if lowered.always_outside_support {
                return Outcome::OutsideSupport;
            }
            let mut lp = lowered.compiled.log_density(q, &mut scratch.cd);
            if !lp.is_finite() {
                match lowered.compiled.circulant_fault(&scratch.cd) {
                    Some(CirculantFaultKind::NonPsdEmbedding) => {
                        return Outcome::Fault {
                            site: self.plan.model.span,
                            kind: FaultKind::NonPositiveDefinite,
                            message: "circulant GP embedding is not strictly PSD at sampled hyperparameters for fixed M"
                                .into(),
                        };
                    }
                    Some(CirculantFaultKind::InvalidHyperparams) => {
                        return Outcome::Fault {
                            site: self.plan.model.span,
                            kind: FaultKind::DomainError,
                            message:
                                "circulant GP hyperparameter domain overflow (alpha^2 non-finite)"
                                    .into(),
                        };
                    }
                    None => {}
                }
                return Outcome::OutsideSupport;
            }
            if !self.hmm_blocks.is_empty()
                || !self.blocks.is_empty()
                || !self.mv_blocks.is_empty()
                || !self.nc_mv_blocks.is_empty()
                || !self.dense_gp_blocks.is_empty()
                || !self.kronecker_gp_blocks.is_empty()
            {
                if scratch.theta.len() != self.constrained_dim + 1 {
                    scratch.theta.resize(self.constrained_dim + 1, 0.0);
                }
                if scratch.g_theta.len() != self.constrained_dim {
                    scratch.g_theta.resize(self.constrained_dim, 0.0);
                }
                scratch.g_theta.fill(0.0);
                lowered.forward_map.eval_with_scratch(
                    q,
                    &mut scratch.theta,
                    &mut scratch.forward_prog,
                );
                match self.eval_pass34_blocks(
                    &scratch.theta[..self.constrained_dim],
                    &mut scratch.g_theta,
                    &mut scratch.dense_gp,
                    &mut scratch.kronecker_gp,
                    &mut scratch.hmm,
                ) {
                    Ok(extra) => lp += extra,
                    Err(o) => return o,
                }
            }
            return if lp.is_finite() {
                Outcome::Finite(lp)
            } else {
                Outcome::OutsideSupport
            };
        }
        if scratch.g_u_extra.len() != u_dim {
            scratch.g_u_extra.resize(u_dim, 0.0);
        }
        let mut g_tmp = core::mem::take(&mut scratch.g_u_extra);
        let res = self.eval_value_grad(q, &mut g_tmp, scratch);
        scratch.g_u_extra = g_tmp;
        res
    }

    /// Evaluates log-density and exact analytic gradient using reusable `scratch`, optionally
    /// omitting the Pass 6 support bijector log-Jacobian (`include_jacobian = false` yields the
    /// constrained-space log-density `log p_C(T(q))` for penalized MLE optimization).
    ///
    /// Both static bijectors (`self.storage`) and dynamic-bound bijectors (`forward_map`)
    /// subtract the support log-Jacobian and its gradient via exact analytic differentiation
    /// (`Bijector::vjp` for static bijectors; reverse-mode AD over the compiled `forward_map`
    /// program for dynamic-bound bijectors).
    pub fn eval_value_grad_with_jacobian(
        &self,
        q: &[f64],
        g_out: &mut [f64],
        scratch: &mut ReducedScratch,
        include_jacobian: bool,
    ) -> Outcome {
        let out = self.eval_value_grad(q, g_out, scratch);
        if include_jacobian {
            return out;
        }
        let Outcome::Finite(lp_u) = out else {
            return out;
        };
        let u_dim = self.layout.total_dim;
        if !self.storage.is_empty() {
            let mut log_jac = 0.0_f64;
            let mut x_tmp = vec![0.0_f64; self.constrained_dim];
            let zeros = vec![0.0_f64; self.constrained_dim];
            let mut g_jac = vec![0.0_f64; u_dim];
            for st in &self.storage {
                let u_slice = &q[st.u_offset..st.u_offset + st.u_len];
                let x_slice = &mut x_tmp[st.c_offset..st.c_offset + st.c_len];
                match st.bijector.forward(u_slice, x_slice) {
                    Ok(lj) => log_jac += lj,
                    Err(msg) => {
                        g_out.fill(0.0);
                        return Outcome::Fault {
                            site: self.plan.model.span,
                            kind: FaultKind::DomainError,
                            message: msg,
                        };
                    }
                }
                let zero_x = &zeros[st.c_offset..st.c_offset + st.c_len];
                let jac_u = &mut g_jac[st.u_offset..st.u_offset + st.u_len];
                st.bijector.vjp(u_slice, zero_x, jac_u);
            }
            for (g, &gj) in g_out.iter_mut().zip(&g_jac) {
                *g -= gj;
            }
            let lp_c = lp_u - log_jac;
            if lp_c.is_finite() && g_out.iter().all(|g| g.is_finite()) {
                Outcome::Finite(lp_c)
            } else {
                g_out.fill(0.0);
                Outcome::Fault {
                    site: self.plan.model.span,
                    kind: FaultKind::NaN,
                    message: "non-finite constrained-space density or gradient (jacobian=false)"
                        .into(),
                }
            }
        } else if let Some(lowered) = &self.compiled_general {
            let mut g_jac = vec![0.0_f64; u_dim];
            let mut prog_scratch = ProgramScratch::default();
            let log_jac = lowered.forward_map.eval_output_value_grad_with_scratch(
                self.constrained_dim,
                q,
                &mut g_jac,
                &mut prog_scratch,
            );
            for (g, &gj) in g_out.iter_mut().zip(&g_jac) {
                *g -= gj;
            }
            let lp_c = lp_u - log_jac;
            if lp_c.is_finite() && g_out.iter().all(|g| g.is_finite()) {
                Outcome::Finite(lp_c)
            } else {
                g_out.fill(0.0);
                Outcome::Fault {
                    site: self.plan.model.span,
                    kind: FaultKind::NaN,
                    message: "non-finite constrained-space density or gradient (jacobian=false)"
                        .into(),
                }
            }
        } else {
            Outcome::Finite(lp_u)
        }
    }

    /// Evaluates log-density and exact analytic gradient using reusable `scratch`
    /// (zero heap allocations on the hot path once `scratch` is warmed up).
    #[allow(clippy::too_many_lines)]
    pub fn eval_value_grad(
        &self,
        q: &[f64],
        g_out: &mut [f64],
        scratch: &mut ReducedScratch,
    ) -> Outcome {
        let u_dim = self.layout.total_dim;
        if q.len() != u_dim || g_out.len() != u_dim {
            return Outcome::Fault {
                site: self.plan.model.span,
                kind: FaultKind::DimensionMismatch,
                message: format!("expected len {u_dim}, got ({}, {})", q.len(), g_out.len()),
            };
        }
        for &qi in q {
            if !qi.is_finite() {
                g_out.fill(0.0);
                return Outcome::Fault {
                    site: self.plan.model.span,
                    kind: if qi.is_nan() {
                        FaultKind::NaN
                    } else {
                        FaultKind::Infinity
                    },
                    message: "non-finite input coordinate".into(),
                };
            }
        }
        if let Some(lowered) = &self.compiled_general {
            if lowered.always_outside_support {
                g_out.fill(0.0);
                return Outcome::OutsideSupport;
            }
            let mut lp = lowered.compiled.log_density_grad(q, g_out, &mut scratch.cd);
            if !lp.is_finite() {
                g_out.fill(0.0);
                match lowered.compiled.circulant_fault(&scratch.cd) {
                    Some(CirculantFaultKind::NonPsdEmbedding) => {
                        return Outcome::Fault {
                            site: self.plan.model.span,
                            kind: FaultKind::NonPositiveDefinite,
                            message: "circulant GP embedding is not strictly PSD at sampled hyperparameters for fixed M"
                                .into(),
                        };
                    }
                    Some(CirculantFaultKind::InvalidHyperparams) => {
                        return Outcome::Fault {
                            site: self.plan.model.span,
                            kind: FaultKind::DomainError,
                            message:
                                "circulant GP hyperparameter domain overflow (alpha^2 non-finite)"
                                    .into(),
                        };
                    }
                    None => {}
                }
                return Outcome::OutsideSupport;
            }
            if !self.hmm_blocks.is_empty()
                || !self.blocks.is_empty()
                || !self.mv_blocks.is_empty()
                || !self.nc_mv_blocks.is_empty()
                || !self.dense_gp_blocks.is_empty()
                || !self.kronecker_gp_blocks.is_empty()
            {
                if scratch.theta.len() != self.constrained_dim + 1 {
                    scratch.theta.resize(self.constrained_dim + 1, 0.0);
                }
                if scratch.g_theta.len() != self.constrained_dim {
                    scratch.g_theta.resize(self.constrained_dim, 0.0);
                }
                if scratch.g_u_extra.len() != u_dim {
                    scratch.g_u_extra.resize(u_dim, 0.0);
                }
                scratch.g_theta.fill(0.0);
                lowered.forward_map.eval_with_scratch(
                    q,
                    &mut scratch.theta,
                    &mut scratch.forward_prog,
                );
                match self.eval_pass34_blocks(
                    &scratch.theta[..self.constrained_dim],
                    &mut scratch.g_theta,
                    &mut scratch.dense_gp,
                    &mut scratch.kronecker_gp,
                    &mut scratch.hmm,
                ) {
                    Ok(extra) => lp += extra,
                    Err(o) => {
                        g_out.fill(0.0);
                        return o;
                    }
                }
                for st in &self.storage {
                    let u_slice = &q[st.u_offset..st.u_offset + st.u_len];
                    let grad_x = &scratch.g_theta[st.c_offset..st.c_offset + st.c_len];
                    let grad_u = &mut scratch.g_u_extra[st.u_offset..st.u_offset + st.u_len];
                    st.bijector.vjp_no_jac(u_slice, grad_x, grad_u);
                    for (dst, &add) in g_out[st.u_offset..st.u_offset + st.u_len]
                        .iter_mut()
                        .zip(grad_u.iter())
                    {
                        *dst += add;
                    }
                }
            }
            if !lp.is_finite() || g_out.iter().any(|g| !g.is_finite()) {
                g_out.fill(0.0);
                return Outcome::Fault {
                    site: self.plan.model.span,
                    kind: FaultKind::NaN,
                    message: "non-finite compiled density or gradient".into(),
                };
            }
            return Outcome::Finite(lp);
        }
        self.eval_value_grad_specialized(q, g_out, scratch)
    }

    fn eval_pass34_blocks(
        &self,
        theta: &[f64],
        g_theta: &mut [f64],
        dense_gp_scratch: &mut DenseGpScratch,
        kronecker_gp_scratch: &mut KroneckerGpScratch,
        hmm_scratch: &mut HmmScratch,
    ) -> Result<f64, Outcome> {
        let mut logp = 0.0_f64;
        for hmm in &self.hmm_blocks {
            logp += hmm_forward_val_grad(hmm, theta, g_theta, hmm_scratch)?;
        }
        for blk in &self.blocks {
            let Some((mu, tau, sigma)) = blk.hyperparameters(theta) else {
                return Err(Outcome::OutsideSupport);
            };
            let mut total = GroupMarginal::default();
            for group in &blk.groups {
                let marg = group.marginal(mu, tau, sigma);
                total.logp += marg.logp;
                total.d_mu += marg.d_mu;
                total.d_tau += marg.d_tau;
                total.d_sigma += marg.d_sigma;
            }
            logp += total.logp;
            blk.prior_mean.add_grad(total.d_mu, g_theta);
            blk.prior_sd.add_grad(total.d_tau, g_theta);
            blk.obs_sd.add_grad(total.d_sigma, g_theta);
        }
        for mv in &self.mv_blocks {
            logp += mv_block_val_grad(mv, theta, g_theta, self.plan.model.span)?;
        }
        for nc_mv in &self.nc_mv_blocks {
            logp += nc_mv_block_val_grad(nc_mv, theta, g_theta, self.plan.model.span)?;
        }
        for gp in &self.dense_gp_blocks {
            logp += dense_gp_block_val_grad(
                gp,
                theta,
                g_theta,
                self.plan.model.span,
                dense_gp_scratch,
            )?;
        }
        for kgp in &self.kronecker_gp_blocks {
            logp += kronecker_gp_block_val_grad(
                kgp,
                theta,
                g_theta,
                self.plan.model.span,
                kronecker_gp_scratch,
            )?;
        }
        Ok(logp)
    }

    #[allow(clippy::too_many_lines)]
    fn eval_value_grad_specialized(
        &self,
        q: &[f64],
        g_out: &mut [f64],
        scratch: &mut ReducedScratch,
    ) -> Outcome {
        let u_dim = self.layout.total_dim;
        let c_dim = self.constrained_dim;
        if scratch.theta.len() != c_dim {
            scratch.theta.resize(c_dim, 0.0);
        }
        if scratch.g_theta.len() != c_dim {
            scratch.g_theta.resize(c_dim, 0.0);
        }
        if scratch.g_u_direct.len() != u_dim {
            scratch.g_u_direct.resize(u_dim, 0.0);
        }
        scratch.g_theta.fill(0.0);
        scratch.g_u_direct.fill(0.0);

        let theta = scratch.theta.as_mut_slice();
        let g_theta = scratch.g_theta.as_mut_slice();
        let g_u_direct = scratch.g_u_direct.as_mut_slice();
        let mut logp = 0.0;

        for st in &self.storage {
            let u_slice = &q[st.u_offset..st.u_offset + st.u_len];
            let x_slice = &mut theta[st.c_offset..st.c_offset + st.c_len];
            match st.bijector.forward(u_slice, x_slice) {
                Ok(jac) => logp += jac,
                Err(msg) => {
                    return Outcome::Fault {
                        site: self.plan.model.span,
                        kind: FaultKind::DomainError,
                        message: msg,
                    };
                }
            }
        }

        // 1. Surviving priors (scalar, elementwise broadcast, Dirichlet, LKJ Cholesky)
        // Accumulates exact gradients into BOTH the variable value AND all parameter-dependent args.
        for pr in &self.priors {
            match &pr.kind {
                PriorKind::Elementwise(args) => {
                    for k in 0..pr.c_len {
                        let c_idx = pr.c_offset + k;
                        let x = theta[c_idx];
                        if pr.family == DistFamily::Beta && pr.is_unit_interval {
                            let u_val = q[pr.u_offset + k];
                            let alpha = args[0].eval(theta);
                            let beta = args[1].eval(theta);
                            if alpha <= 0.0 || beta <= 0.0 {
                                return Outcome::OutsideSupport;
                            }
                            // Saturation-safe Beta log-density directly in logit coordinates:
                            // ln x = -softplus(-u), ln(1 - x) = -softplus(u),
                            // and d/du [(a-1) ln x + (b-1) ln(1-x)] = (a-1)*sigmoid(-u) - (b-1)*sigmoid(u).
                            // (The bijector log-Jacobian `ln sigma(u) + ln sigma(-u)` and its
                            // derivative `1 - 2*sigma(u)` are handled by the Pass 6 bijector.)
                            let ln_x = -softplus(-u_val);
                            let ln_1mx = -softplus(u_val);
                            logp += lgamma(alpha + beta) - lgamma(alpha) - lgamma(beta)
                                + (alpha - 1.0) * ln_x
                                + (beta - 1.0) * ln_1mx;
                            g_u_direct[pr.u_offset + k] +=
                                (alpha - 1.0) * sigmoid(-u_val) - (beta - 1.0) * sigmoid(u_val);
                            let dg_ab = digamma(alpha + beta);
                            args[0].add_grad(dg_ab - digamma(alpha) + ln_x, g_theta);
                            args[1].add_grad(dg_ab - digamma(beta) + ln_1mx, g_theta);
                            continue;
                        }
                        match scalar_prior_val_grad(pr.family, x, args, theta, pr.span) {
                            Ok(prior) => {
                                logp += prior.logp;
                                g_theta[c_idx] += prior.d_x;
                                for (&arg, d_arg) in args.iter().zip(prior.d_args) {
                                    arg.add_grad(d_arg, g_theta);
                                }
                            }
                            Err(outcome) => return outcome,
                        }
                    }
                }
                PriorKind::Dirichlet(alpha) => {
                    let dim = alpha.len();
                    if dim == 0 || !pr.c_len.is_multiple_of(dim) {
                        return Outcome::Fault {
                            site: pr.span,
                            kind: FaultKind::DimensionMismatch,
                            message: format!(
                                "Dirichlet storage len {} not divisible by alpha len {dim}",
                                pr.c_len
                            ),
                        };
                    }
                    let rows = pr.c_len / dim;
                    let sum_alpha: f64 = alpha.iter().sum();
                    let log_norm =
                        lgamma(sum_alpha) - alpha.iter().map(|&a| lgamma(a)).sum::<f64>();
                    for row in 0..rows {
                        let row_off = pr.c_offset + row * dim;
                        let x_slice = &theta[row_off..row_off + dim];
                        let mut sum_x = 0.0;
                        for (&xi, &ai) in x_slice.iter().zip(alpha) {
                            if xi <= 0.0 || ai <= 0.0 {
                                return Outcome::OutsideSupport;
                            }
                            sum_x += xi;
                        }
                        if (sum_x - 1.0).abs() > 1e-6 {
                            return Outcome::OutsideSupport;
                        }
                        logp += log_norm;
                        for (k, (&xi, &ai)) in x_slice.iter().zip(alpha).enumerate() {
                            logp += (ai - 1.0) * xi.ln();
                            g_theta[row_off + k] += (ai - 1.0) / xi;
                        }
                    }
                }
                PriorKind::LkjCorrChol { dim, eta } => {
                    // Exact normalized LKJ Cholesky log-density matching numenomics-ref.
                    let mut log_norm = 0.0_f64;
                    #[allow(clippy::cast_precision_loss)]
                    let half_km1_plus_eta = 0.5 * ((*dim - 1) as f64) + *eta;
                    for row in 1..*dim {
                        let diag_idx = pr.c_offset + row * *dim + row;
                        let diag = theta[diag_idx];
                        if diag <= 0.0 {
                            return Outcome::OutsideSupport;
                        }
                        #[allow(clippy::cast_precision_loss)]
                        let row_f = row as f64;
                        #[allow(clippy::cast_precision_loss)]
                        let k_minus_row = (*dim - 1 - row) as f64;
                        log_norm += 0.5 * row_f * LN_PI + lgamma(0.5 * k_minus_row + *eta)
                            - lgamma(half_km1_plus_eta);
                        let exponent = k_minus_row + 2.0 * *eta - 2.0;
                        logp += exponent * diag.ln();
                        g_theta[diag_idx] += exponent / diag;
                    }
                    logp -= log_norm;
                }
            }
        }

        // 2. Pass 5 non-centered standard-normal priors: z[g] ~ normal(0, 1)
        for blk in &self.nc_blocks {
            for g in 0..blk.group_count {
                let zg = theta[blk.z_offset + g];
                logp += -HALF_LN_2PI - 0.5 * zg * zg;
                g_theta[blk.z_offset + g] -= zg;
            }
        }

        // 2b. Surviving observed likelihoods referencing non-centered latents
        for obs in &self.nc_obs {
            match obs.val_grad(&self.nc_blocks[obs.block_idx], theta, g_theta) {
                Some(lik) => logp += lik,
                None => return Outcome::OutsideSupport,
            }
        }

        // 2b2. Surviving iid scalar Normal observations (O(1) centered sufficient stats)
        for obs in &self.iid_normal_obs {
            let mu = obs.mu.eval(theta);
            let sigma = obs.sigma.eval(theta);
            if sigma <= 0.0 {
                return Outcome::OutsideSupport;
            }
            let lik = obs.stats.log_density(mu, sigma);
            logp += lik.logp;
            obs.mu.add_grad(lik.d_mu, g_theta);
            obs.sigma.add_grad(lik.d_sigma, g_theta);
        }

        // 2c–3b. Certified Pass 3 HMM and Pass 4 1D/MV BlockDiag marginal blocks
        match self.eval_pass34_blocks(
            theta,
            g_theta,
            &mut scratch.dense_gp,
            &mut scratch.kronecker_gp,
            &mut scratch.hmm,
        ) {
            Ok(extra) => logp += extra,
            Err(outcome) => return outcome,
        }

        // Reverse-mode pullback from constrained theta to unconstrained q + Jacobian grad
        for st in &self.storage {
            let u_slice = &q[st.u_offset..st.u_offset + st.u_len];
            let grad_x = &g_theta[st.c_offset..st.c_offset + st.c_len];
            let grad_u = &mut g_out[st.u_offset..st.u_offset + st.u_len];
            st.bijector.vjp(u_slice, grad_x, grad_u);
        }
        for (gu, &direct) in g_out.iter_mut().zip(g_u_direct.iter()) {
            *gu += direct;
        }
        for (i, &gi) in g_out.iter().enumerate() {
            if !gi.is_finite() {
                g_out.fill(0.0);
                return Outcome::Fault {
                    site: self.plan.model.span,
                    kind: FaultKind::NaN,
                    message: format!("non-finite gradient at coord {i}"),
                };
            }
        }

        if logp.is_finite() {
            Outcome::Finite(logp)
        } else {
            g_out.fill(0.0);
            Outcome::Fault {
                site: self.plan.model.span,
                kind: if logp.is_nan() {
                    FaultKind::NaN
                } else {
                    FaultKind::Infinity
                },
                message: "non-finite marginal log-density".into(),
            }
        }
    }
}

/// Worker-local stateless evaluator for [`ReducedPosterior`].
#[derive(Debug, Clone)]
pub struct ReducedEvaluator {
    posterior: ReducedPosterior,
    scratch: ReducedScratch,
}

impl Evaluator for ReducedEvaluator {
    fn dim(&self) -> usize {
        self.posterior.layout.total_dim
    }

    fn value_grad(&mut self, q: &[f64], g: &mut [f64]) -> Outcome {
        self.posterior.eval_value_grad(q, g, &mut self.scratch)
    }
}

impl Posterior for ReducedPosterior {
    fn layout(&self) -> &Layout {
        &self.layout
    }

    fn evaluator(&self) -> Box<dyn Evaluator> {
        Box::new(ReducedEvaluator {
            posterior: self.clone(),
            scratch: ReducedScratch::default(),
        })
    }

    fn facts(&self) -> &Facts {
        &self.facts
    }

    #[allow(clippy::too_many_lines)]
    fn reconstruct(&self, q: &[f64], seed: u64) -> Result<Draw, String> {
        let (theta, _) = self.unconstrain_to_constrained(q)?;
        let mut draw = Draw::default();

        // 1. Store surviving constrained state variables under original names
        if let Some(lowered) = &self.compiled_general {
            for lv in &lowered.vars {
                draw.values.insert(
                    lv.name.clone(),
                    theta[lv.c_offset..lv.c_offset + lv.c_len].to_vec(),
                );
            }
        } else {
            for st in &self.storage {
                draw.values.insert(
                    st.name.clone(),
                    theta[st.c_offset..st.c_offset + st.c_len].to_vec(),
                );
            }
        }

        // 1b. Exact deterministic reconstruction for Pass 5 non-centered blocks:
        //     theta[g] = loc + scale * z[g]
        if let Some(lowered) = &self.compiled_general {
            if let Some(nc_recon) = &lowered.nc_recon {
                for (name, vals) in nc_recon.eval_centered(&theta)? {
                    draw.values.insert(name, vals);
                }
            }
        } else {
            for blk in &self.nc_blocks {
                let loc = blk.loc.eval(&theta);
                let scale = blk.scale.eval(&theta);
                let mut vals = Vec::with_capacity(blk.group_count);
                for g in 0..blk.group_count {
                    vals.push(loc + scale * theta[blk.z_offset + g]);
                }
                draw.values.insert(blk.centered_name.clone(), vals);
            }
        }

        // 2. Exact conditional Gaussian reconstruction K(q, seed) for every eliminated block
        for (b_idx, blk) in self.blocks.iter().enumerate() {
            let mut rng = ReconstructedBlock::Gaussian.stream(seed, b_idx);
            let moments = self.conditional_moments_from_theta(&theta, b_idx)?;
            let mut samples = Vec::with_capacity(moments.len());
            for (mean, sd) in moments {
                let z = rng.normal_f64();
                samples.push(mean + sd * z);
            }
            draw.values.insert(blk.eliminated_name.clone(), samples);
        }

        // 2m. Exact conditional Gaussian reconstruction for every multi-obs masked block
        for (b_idx, elim) in self.plan.multi_obs_eliminations.iter().enumerate() {
            let mut rng = ReconstructedBlock::GaussianMultiObs.stream(seed, b_idx);
            let moments = self.conditional_multi_obs_moments_from_theta(&theta, b_idx)?;
            let mut samples = Vec::with_capacity(moments.len());
            for (mean, sd) in moments {
                let z = rng.normal_f64();
                samples.push(mean + sd * z);
            }
            draw.values.insert(elim.eliminated_name.clone(), samples);
        }

        // 2m2. Exact Cholesky conditional reconstruction for every 2D non-centered BlockDiag(M) block
        for (b_idx, elim) in self.plan.nc_2d_eliminations.iter().enumerate() {
            let mut rng = ReconstructedBlock::GaussianNc2d.stream(seed, b_idx);
            let (m, group_count, groups) =
                self.conditional_nc_2d_factors_from_theta(&theta, b_idx)?;
            let mut samples = vec![0.0_f64; m * group_count];
            let mut eps = vec![0.0_f64; m];
            for (g, (mean, chol)) in groups.into_iter().enumerate() {
                for e in &mut eps {
                    *e = rng.normal_f64();
                }
                for r in (0..m).rev() {
                    let mut rhs = eps[r];
                    for c in (r + 1)..m {
                        rhs -= chol[c * m + r] * eps[c];
                    }
                    eps[r] = rhs / chol[r * m + r];
                }
                for r in 0..m {
                    samples[r * group_count + g] = mean[r] + eps[r];
                }
            }
            draw.values.insert(elim.eliminated_name.clone(), samples);
        }

        // 2a. Exact Cholesky conditional reconstruction for every multivariate BlockDiag(k) block
        for (b_idx, blk) in self.mv_blocks.iter().enumerate() {
            let mut rng = ReconstructedBlock::GaussianMv.stream(seed, b_idx);
            let samples = reconstruct_mv_block(blk, &theta, &mut rng)?;
            draw.values.insert(blk.eliminated_name.clone(), samples);
        }

        // 2a2. Exact QR conditional reconstruction for every non-centered multi-block BlockDiag(k) block
        for (b_idx, blk) in self.nc_mv_blocks.iter().enumerate() {
            let mut rng = ReconstructedBlock::GaussianNcMv.stream(seed, b_idx);
            let per_var = reconstruct_nc_mv_block(blk, &theta, &mut rng)?;
            for (name, samples) in blk.eliminated_names.iter().zip(per_var) {
                draw.values.insert(name.clone(), samples);
            }
        }

        // 2a3. Exact non-deduplicating Matheron reconstruction for every Pass 4 dense GP block
        for (b_idx, blk) in self.dense_gp_blocks.iter().enumerate() {
            let mut rng = ReconstructedBlock::DenseGp.stream(seed, b_idx);
            let samples = reconstruct_dense_gp_matheron(blk, &theta, &mut rng)?;
            draw.values.insert(blk.eliminated_name.clone(), samples);
        }

        // 2a3b. Exact spectral conditional reconstruction for every Pass 4 latent Kronecker 2D GP block
        for (b_idx, blk) in self.kronecker_gp_blocks.iter().enumerate() {
            if let Some(name) = &blk.eliminated_name {
                let mut rng = ReconstructedBlock::KroneckerGp.stream(seed, b_idx);
                let mut scratch = KroneckerGpScratch::default();
                let mut samples = vec![0.0_f64; blk.axis1.n * blk.axis2.n];
                reconstruct_kronecker_gp_into(blk, &theta, &mut rng, &mut scratch, &mut samples)?;
                draw.values.insert(name.clone(), samples);
            }
        }

        // 2a3c. Exact fiberwise Gaussian conditional redraw `m | mu_eff` for Pass 5 Helmert collapse
        for (b_idx, blk) in self.helmert_blocks.iter().enumerate() {
            let mut rng = ReconstructedBlock::Helmert.stream(seed, b_idx);
            let mu_eff = theta[blk.mu_eff_offset];
            if blk.group_len == 0 {
                draw.values.insert(blk.intercept_name.clone(), vec![mu_eff]);
                draw.values.insert(blk.group_name.clone(), Vec::new());
                continue;
            }
            let mu_0 = blk.mu_0.eval(&theta);
            let tau_0 = blk.tau_0.eval(&theta);
            let sigma = blk.sigma.eval(&theta);
            let (mean_m, sd_m) =
                helmert_conditional_redraw_moments(mu_eff, mu_0, tau_0, sigma, blk.group_len);
            let m = mean_m + sd_m * rng.normal_f64();
            draw.values
                .insert(blk.intercept_name.clone(), vec![mu_eff - m]);
            let scale_u = if blk.non_centered_zs { sigma } else { 1.0 };
            let u_vals: Vec<f64> = (0..blk.group_len)
                .map(|g| m + scale_u * theta[blk.u_zs_offset + g])
                .collect();
            draw.values.insert(blk.group_name.clone(), u_vals);
        }

        // 2a3d. Exact independent Gaussian mean redraw `m ~ N(0, sigma^2 / K)` for Pass 5
        // standalone Helmert `u - mean(u)` dead-mean elimination
        for (b_idx, blk) in self.helmert_zero_mean_blocks.iter().enumerate() {
            let mut rng = ReconstructedBlock::HelmertZeroMean.stream(seed, b_idx);
            let (sigma, sd_m) = blk.validate_scale_and_sd_m(&theta)?;
            let m = sd_m * rng.normal_f64();
            let scale_u = if blk.non_centered_zs { sigma } else { 1.0 };
            let u_vals: Vec<f64> = (0..blk.group_len)
                .map(|g| m + scale_u * theta[blk.u_zs_offset + g])
                .collect();
            draw.values.insert(blk.group_name.clone(), u_vals);
        }

        // 2a4. Exact sparse Cholesky L^T conditional reconstruction for every Pass 4 dynamic block
        if !self.plan.dynamic_block_eliminations.is_empty() {
            let recon = self
                .compiled_general
                .as_ref()
                .and_then(|l| l.dynamic_block_recon.as_ref())
                .ok_or_else(|| "dynamic block 0 out of range".to_owned())?;
            let mut flat_params = vec![0.0_f64; recon.map.out_dim()];
            let mut prog_scratch = ProgramScratch::default();
            recon.eval_flat_with_scratch(&theta, &mut flat_params, &mut prog_scratch)?;
            let mut ws = SparseGaussianWorkspace::default();
            for (b_idx, blk) in recon.blocks.iter().enumerate() {
                let dim = blk.plan.dim();
                let mut rng = ReconstructedBlock::DynamicBlock.stream(seed, b_idx);
                let z: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
                let mut x_perm = vec![0.0_f64; dim];
                let mut x_orig = vec![0.0_f64; dim];
                recon.sample_block_into(
                    b_idx,
                    &flat_params,
                    &z,
                    &mut ws,
                    &mut x_perm,
                    &mut x_orig,
                )?;
                for (name, v_off, v_len) in &blk.vars {
                    draw.values
                        .insert(name.clone(), x_orig[*v_off..*v_off + *v_len].to_vec());
                }
            }
        }

        // 2a5. Exact conditional redraw for every Pass 4 non-Gaussian conjugate block
        if !self.plan.conjugate_eliminations.is_empty() {
            let recon = self
                .compiled_general
                .as_ref()
                .and_then(|l| l.conjugate_recon.as_ref())
                .ok_or_else(|| "conjugate block 0 out of range".to_owned())?;
            let mut flat_params = vec![0.0_f64; recon.map.out_dim()];
            let mut prog_scratch = ProgramScratch::default();
            recon.eval_flat_with_scratch(&theta, &mut flat_params, &mut prog_scratch)?;
            for (b_idx, blk) in recon.blocks.iter().enumerate() {
                let mut rng = ReconstructedBlock::NonGaussianConjugate.stream(seed, b_idx);
                let len = blk.group_count * blk.event_len;
                let mut out = vec![0.0_f64; len];
                let mut log_buf = vec![0.0_f64; blk.event_len];
                let _ = sample_conjugate_block_into(
                    blk,
                    &flat_params,
                    &mut rng,
                    &mut log_buf,
                    &mut out,
                    false,
                )?;
                draw.values.insert(blk.eliminated_name.clone(), out);
            }
        }

        // 2b. Exact FFBS discrete state reconstruction for every Pass 3 HMM block
        if !self.hmm_blocks.is_empty() {
            for (idx, hmm) in self.hmm_blocks.iter().enumerate() {
                let mut rng = ReconstructedBlock::HmmPath.stream(seed, idx);
                let z_path = ffbs_sample(hmm, &theta, &mut rng)?;
                #[allow(clippy::cast_precision_loss)]
                let z_f64: Vec<f64> = z_path.iter().map(|&s| s as f64).collect();
                draw.discrete.insert(hmm.discrete_name.clone(), z_path);
                draw.values.insert(hmm.discrete_name.clone(), z_f64);
            }
        }

        // 3. Populate ALL `emit` generated quantities (general expressions via compiled
        //    `EmitsEvaluator`, or direct `Atom::Ref` alias fallback).
        if let Some(emits_eval) = &self.emits_eval {
            let emitted = emits_eval.eval(&draw.values)?;
            for (name, vals) in emitted {
                if vals.iter().all(|v| v.is_finite()) {
                    draw.values.insert(name, vals);
                }
            }
        } else {
            for emit in &self.plan.model.emits {
                if let Some(ExprKind::Atom {
                    atom: Atom::Ref(vid),
                    ..
                }) = self.plan.model.exprs.get(emit.expr).map(|n| &n.kind)
                    && let Some(var) = self.plan.model.var(*vid)
                    && let Some(vals) = draw.values.get(&var.name).cloned()
                {
                    draw.values.insert(emit.name.clone(), vals);
                }
            }
        }

        Ok(draw)
    }
}

/// Kinds of eliminated blocks that [`Posterior::reconstruct`] samples back.
///
/// Within a single draw (`seed: u64`), every block draws from a strictly disjoint Philox
/// counter tuple `(seed, PhaseDomain::Reconstruction, chain_id = kind as u32, step_idx = block_idx as u64)`,
/// valid for up to `2^32` 4-word Philox blocks (~`8.5e9` scalar uniforms) per reconstructed block.
#[derive(Debug, Clone, Copy)]
#[repr(u32)]
enum ReconstructedBlock {
    Gaussian = 1,
    GaussianMv = 2,
    HmmPath = 3,
    GaussianNcMv = 4,
    GaussianMultiObs = 5,
    DenseGp = 6,
    DynamicBlock = 7,
    NonGaussianConjugate = 8,
    KroneckerGp = 9,
    Helmert = 10,
    HelmertZeroMean = 11,
    GaussianNc2d = 12,
}

/// Samples `ln(X)` where `X ~ Gamma(shape, rate = 1)` using exact Marsaglia–Tsang for
/// `shape >= 1` and the exact log-space boost `ln(Gamma(shape + 1, 1)) + ln(U) / shape` for
/// `0 < shape < 1`, preventing underflow to `0.0` at tiny shapes.
#[allow(clippy::many_single_char_names)]
fn sample_log_gamma_unit(shape: f64, rng: &mut Substream) -> f64 {
    if shape < 1.0 {
        let log_g = sample_log_gamma_unit(shape + 1.0, rng);
        let u = rng.uniform_f64_half_open().max(f64::MIN_POSITIVE);
        return log_g + u.ln() / shape;
    }
    let d = shape - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let x = rng.normal_f64();
        let v = (1.0 + c * x).powi(3);
        if v <= 0.0 {
            continue;
        }
        let u = rng.uniform_f64_half_open();
        let x2 = x * x;
        if u < 1.0 - 0.0331 * x2 * x2 {
            return (d * v).ln();
        }
        if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
            return (d * v).ln();
        }
    }
}

#[allow(clippy::many_single_char_names)]
fn sample_gamma_exact(shape: f64, rate: f64, rng: &mut Substream) -> f64 {
    if shape >= 1.0 {
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = rng.normal_f64();
            let v = (1.0 + c * x).powi(3);
            if v <= 0.0 {
                continue;
            }
            let u = rng.uniform_f64_half_open();
            let x2 = x * x;
            if u < 1.0 - 0.0331 * x2 * x2 {
                return (d * v / rate).max(f64::MIN_POSITIVE);
            }
            if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
                return (d * v / rate).max(f64::MIN_POSITIVE);
            }
        }
    }
    let log_val = sample_log_gamma_unit(shape, rng) - rate.ln();
    log_val.exp().max(f64::MIN_POSITIVE)
}

#[allow(clippy::too_many_lines)]
fn sample_conjugate_block_into(
    blk: &ConjugateReconBlock,
    flat_params: &[f64],
    rng: &mut Substream,
    log_buf: &mut [f64],
    out: &mut [f64],
    compute_log_density: bool,
) -> Result<f64, String> {
    let mut log_cond = 0.0_f64;
    match blk.family {
        ConjugateFamily::BetaBinomial => {
            for (g, dst) in out.iter_mut().enumerate().take(blk.group_count) {
                let a = flat_params[blk.param_offset + 2 * g];
                let b = flat_params[blk.param_offset + 2 * g + 1];
                if !a.is_finite() || !b.is_finite() || a <= 0.0 || b <= 0.0 {
                    return Err(format!(
                        "invalid Beta-Binomial posterior params for `{}[{g}]`: a={a}, b={b}",
                        blk.eliminated_name
                    ));
                }
                let lg1 = sample_log_gamma_unit(a, rng);
                let lg2 = sample_log_gamma_unit(b, rng);
                let delta = lg1 - lg2;
                let p = sigmoid(delta).clamp(f64::MIN_POSITIVE, 1.0 - 0.5 * f64::EPSILON);
                *dst = p;
                if compute_log_density {
                    let ln_p = p.ln();
                    let ln_1mp = (-p).ln_1p();
                    log_cond += lgamma(a + b) - lgamma(a) - lgamma(b)
                        + (a - 1.0) * ln_p
                        + (b - 1.0) * ln_1mp;
                }
            }
        }
        ConjugateFamily::GammaPoisson => {
            for (g, dst) in out.iter_mut().enumerate().take(blk.group_count) {
                let shape = flat_params[blk.param_offset + 2 * g];
                let rate = flat_params[blk.param_offset + 2 * g + 1];
                if !shape.is_finite() || !rate.is_finite() || shape <= 0.0 || rate <= 0.0 {
                    return Err(format!(
                        "invalid Gamma-Poisson posterior params for `{}[{g}]`: shape={shape}, rate={rate}",
                        blk.eliminated_name
                    ));
                }
                let lam = sample_gamma_exact(shape, rate, rng);
                *dst = lam;
                if compute_log_density {
                    log_cond +=
                        shape * rate.ln() - lgamma(shape) + (shape - 1.0) * lam.ln() - rate * lam;
                }
            }
        }
        ConjugateFamily::DirichletMultinomial => {
            let k_len = blk.event_len;
            for g in 0..blk.group_count {
                let p_off = blk.param_offset + g * k_len;
                let out_off = g * k_len;
                let mut max_lg = f64::NEG_INFINITY;
                let mut sum_alpha = 0.0_f64;
                for k in 0..k_len {
                    let a_k = flat_params[p_off + k];
                    if !a_k.is_finite() || a_k <= 0.0 {
                        return Err(format!(
                            "invalid Dirichlet-Multinomial posterior param for `{}[{g},{k}]`: alpha={a_k}",
                            blk.eliminated_name
                        ));
                    }
                    sum_alpha += a_k;
                    let lg = sample_log_gamma_unit(a_k, rng);
                    log_buf[k] = lg;
                    if lg > max_lg {
                        max_lg = lg;
                    }
                }
                let mut sum_w = 0.0_f64;
                for k in 0..k_len {
                    let w = (log_buf[k] - max_lg).exp();
                    out[out_off + k] = w;
                    sum_w += w;
                }
                if !sum_w.is_finite() || sum_w <= 0.0 {
                    return Err(format!(
                        "Dirichlet-Multinomial redraw normalization failed for `{}[{g}]`",
                        blk.eliminated_name
                    ));
                }
                for k in 0..k_len {
                    out[out_off + k] = (out[out_off + k] / sum_w).max(f64::MIN_POSITIVE);
                }
                if compute_log_density {
                    log_cond += lgamma(sum_alpha);
                    for k in 0..k_len {
                        let a_k = flat_params[p_off + k];
                        log_cond += -lgamma(a_k) + (a_k - 1.0) * out[out_off + k].ln();
                    }
                }
            }
        }
    }
    Ok(log_cond)
}

impl ReconstructedBlock {
    fn stream(self, seed: u64, block_idx: usize) -> Substream {
        Substream::new(
            seed,
            PhaseDomain::Reconstruction,
            self as u32,
            block_idx as u64,
        )
    }
}

/// Seed for [`Posterior::reconstruct`] at retained draw `draw` of chain `chain`.
///
/// Each `(root_seed, chain, draw)` draws a 64-bit collision-resistant seed from its own
/// disjoint Philox substream (`Posterior::reconstruct` accepts a `u64` seed). An arithmetic
/// progression of seeds would instead hand shifted copies of one stream to successive draws.
#[must_use]
pub fn reconstruction_seed(root_seed: u64, chain: u32, draw: u64) -> u64 {
    Substream::new(root_seed, PhaseDomain::Reconstruction, chain, draw).next_u64()
}

const fn factor_kind_name(kind: &FactorKind) -> &'static str {
    match kind {
        FactorKind::Dist { .. } => "Dist",
        FactorKind::LogQuad { .. } => "LogQuad",
        FactorKind::Table { .. } => "Table",
        FactorKind::Potential { .. } => "Potential",
    }
}

fn verify_nc_matches_post_det(
    density: &numenomics_model::Density<numenomics_model::Constrained>,
    nc: &crate::non_center::NonCenterRewrite,
) -> Result<(), String> {
    let CertWitness::NonCenter(w) = &nc.certificate.witness else {
        return Err(format!(
            "non-centered `{}` does not carry a NonCenterWitness",
            nc.centered_name
        ));
    };
    if nc.centered_var != w.centered_var
        || nc.non_centered_var != w.non_centered_var
        || nc.plate_dim != w.plate_dim
        || nc.prior_factor_id != w.prior_factor_id
        || nc.std_prior_factor_id != w.std_prior_factor_id
    {
        return Err(format!(
            "non-centered metadata for `{}` diverges from certified NonCenterWitness",
            nc.centered_name
        ));
    }
    let has_matching_z = density.state_vars.iter().any(|v| {
        v.id == nc.non_centered_var && v.name == nc.non_centered_name && v.ty.dims == [nc.plate_dim]
    });
    if !has_matching_z {
        return Err(format!(
            "non-centered `{}` does not match surviving state var `{}` over {:?}",
            nc.centered_name, nc.non_centered_name, nc.plate_dim
        ));
    }
    let has_std_prior = density
        .factors
        .iter()
        .any(|f| f.id == nc.std_prior_factor_id && f.plates == [nc.plate_dim]);
    if !has_std_prior {
        return Err(format!(
            "non-centered `{}` missing certified standard-normal prior {:?}",
            nc.centered_name, nc.std_prior_factor_id
        ));
    }
    let dv = density
        .deterministic_vars
        .iter()
        .find(|v| v.id == nc.centered_var)
        .ok_or_else(|| {
            format!(
                "missing certified deterministic binding for non-centered `{}`",
                nc.centered_name
            )
        })?;
    if dv.name != nc.centered_name || dv.ty.dims != [nc.plate_dim] {
        return Err(format!(
            "non-centered deterministic `{}` name/dims diverge from metadata",
            nc.centered_name
        ));
    }
    let init = dv.init.ok_or_else(|| {
        format!(
            "non-centered deterministic `{}` missing init expr",
            nc.centered_name
        )
    })?;
    let matches = matches!(
        density.exprs.get(init).map(|n| &n.kind),
        Some(ExprKind::Map {
            op: numenomics_model::MapOp::Add,
            args,
        }) if args.len() == 2
            && args[0] == nc.loc
            && matches!(
                density.exprs.get(args[1]).map(|n| &n.kind),
                Some(ExprKind::Map {
                    op: numenomics_model::MapOp::Mul,
                    args: mul_args,
                }) if mul_args.len() == 2
                    && mul_args[0] == nc.scale
                    && matches!(
                        density.exprs.get(mul_args[1]).map(|n| &n.kind),
                        Some(ExprKind::Atom {
                            atom: Atom::Ref(vid),
                            ..
                        }) if *vid == nc.non_centered_var
                    )
            )
    );
    if !matches {
        return Err(format!(
            "non-centered metadata for `{}` diverges from certified deterministic init",
            nc.centered_name
        ));
    }
    Ok(())
}

#[cfg(test)]
mod helmert_zero_mean_scale_tests {
    use super::*;
    use crate::CompileOptions;
    use numenomics_syntax::{ModuleRegistry, compile_source};

    #[test]
    fn helmert_zero_mean_reconstruction_rejects_zero_negative_and_nan_scale() {
        let src = r"
model hzm_scale_check[K = 4](y: real[K]) {
    sigma: positive ~ half_normal(1.0)
    u: real[K] ~ normal(0.0, sigma)
    u_c = u - mean(u)
    plate k in K {
        observe y[k] ~ normal(u_c[k], 1.0)
    }
}
";
        let reg = ModuleRegistry::new();
        let model = compile_source(src, &reg, None).expect("compile");
        let bound = BoundData::new().with_reals("y", vec![0.3, -0.2, 0.5, -0.6]);
        let plan = crate::compile_plan(&model, CompileOptions::default()).expect("compile_plan");
        assert_eq!(plan.helmert_zero_means.len(), 1);
        let mut post = ReducedPosterior::bind(plan, &bound).expect("bind");
        let flat_plan = post
            .compile_flat_reconstruct_plan(&[("sigma", 0), ("u", 0), ("u_c", 0)], &[])
            .expect("compile flat plan");
        let q_valid = [0.0_f64, 0.1, -0.2, 0.15];

        for bad_sigma in [0.0_f64, -1.0, f64::NAN, f64::INFINITY] {
            post.helmert_zero_mean_blocks[0].sigma = ScalarParamRef::Const(bad_sigma);
            assert!(
                post.conditional_helmert_zero_mean_moments(&q_valid, 0)
                    .is_err(),
                "conditional_helmert_zero_mean_moments MUST reject sigma={bad_sigma}"
            );
            assert!(
                post.reconstruct(&q_valid, 7).is_err(),
                "Posterior::reconstruct MUST reject sigma={bad_sigma}"
            );
            let mut scratch = ReconstructScratch::default();
            let mut out = vec![0.0_f64; flat_plan.out_dim()];
            assert!(
                post.reconstruct_flat_into(&q_valid, 7, &flat_plan, &mut scratch, &mut out)
                    .is_err(),
                "reconstruct_flat_into MUST reject sigma={bad_sigma}"
            );
        }
    }
}

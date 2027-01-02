//! Offline declarative `inference-plan/v3`, `contract-program/v3`, and `check-rewrite`
//! emitter for `.num` models (`--plan-json` / `numenomics plan`).
//!
//! **Zero runtime overhead**: never invoked on the MCMC sampling hot path; compiles the
//! model, replays certificates, audits `#361` normalization provenance, queries the
//! production `CascadeConfig` / `try_count_reduced_coords` planners, and emits strict JSON
//! directly accepted by `Numenomics/pudding`'s Lean 4 `plan_validator`.

use numenomics_cert::{
    CONTRACT_PROGRAM_V3_SCHEMA, ContractProgram, ContractStmt, DeclarativeInferencePlan,
    INFERENCE_PLAN_V3_SCHEMA, PINNED_PUDDING_COMMIT, PlanBasinMode, PlanElimPass, PlanFitScheme,
    PlanNode, PlanNormTag, PlanRewriteWitness, PlanSamplerKernel, PlanScheduleMetadata,
    PlanVarSupport, RewritePlanPair, TransportFamily,
};
use numenomics_core::oracle::NormalizationProvenance;
use numenomics_lower::{
    BasinExplorationSchedule, CascadeConfig, InferenceMode, OutputContract,
    StaticWhiteboxTransport, replay_plan_certificates, try_count_plan_state_coords,
    try_count_reduced_coords, try_count_state_coords,
};
use numenomics_model::{
    Atom, Dim, DimId, ExprId, ExprKind, Model, Posterior, Size, Support, VarDecl, VarId,
};
use numenomics_passes::{
    AblatedPasses, BoundData, CompileOptions, CompiledPlan, CoordinateSpace, ReducedPosterior,
    audit_normalization_provenance, audit_normalization_provenance_with_data, compile_black_box,
    compile_plan, compile_plan_for_data,
};
use std::collections::{BTreeMap, BTreeSet};

/// Output schema format for `numenomics plan`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanOutputFormat {
    /// Declarative 8-op `inference-plan/v3` JSON (`plan_validator check-plan`).
    Plan,
    /// Imperative arena & freeze lifecycle `contract-program/v3` JSON (`plan_validator check-contract`).
    Contract,
    /// Single-file `{ "before": ..., "after": ... }` pair (`plan_validator check-rewrite`).
    RewritePair,
}

impl PlanOutputFormat {
    /// Parses `--format <plan|contract|rewrite-pair>`.
    ///
    /// # Errors
    /// Returns an error if `raw` does not name a supported output schema.
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "plan" | "plan-v3" | "inference-plan" => Ok(Self::Plan),
            "contract" | "contract-v3" | "contract-program" => Ok(Self::Contract),
            "rewrite" | "rewrite-pair" | "pair" => Ok(Self::RewritePair),
            other => Err(format!(
                "unknown `--format` value `{other}` (expected `plan`, `contract`, or `rewrite-pair`)"
            )),
        }
    }
}

/// Configuration for emitting a declarative inference plan without running MCMC.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlanEmitOptions {
    /// Pass stack optimization level (`0..=7`, default `6`).
    pub optimize: u8,
    /// Number of Markov chains declared on `Sample` (`>= 1`, default `4`).
    pub n_chains: usize,
    /// Target MCMC inference engine (`Cascade` or `Nuts`; non-MCMC modes are rejected).
    pub mode: InferenceMode,
    /// Production output contract (`IndependentBatch` default, or `IntegralEstimate` for `BridgeLogZ`).
    pub output_contract: OutputContract,
    /// Optional explicit sampler kernel override.
    pub kernel: Option<PlanSamplerKernel>,
    /// Compiler passes disabled via repeatable `--ablate-pass <name>`.
    pub ablated: AblatedPasses,
}

impl Default for PlanEmitOptions {
    fn default() -> Self {
        Self {
            optimize: 6,
            n_chains: 4,
            mode: InferenceMode::Cascade,
            output_contract: OutputContract::IndependentBatch,
            kernel: None,
            ablated: AblatedPasses::EMPTY,
        }
    }
}

/// Parses `--kernel <hmc|adaptive-walnuts|mams>` for `numenomics plan`.
///
/// # Errors
/// Returns an error if `raw` does not name a supported sampler kernel.
pub fn parse_plan_kernel(raw: &str) -> Result<PlanSamplerKernel, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "hmc" => Ok(PlanSamplerKernel::Hmc),
        "walnuts" | "adaptive-walnuts" | "adaptive_walnuts" | "nuts" => {
            Ok(PlanSamplerKernel::AdaptiveWalnuts)
        }
        "mams" => Ok(PlanSamplerKernel::Mams),
        other => Err(format!(
            "unknown `--kernel` value `{other}` (expected `hmc`, `adaptive-walnuts`, or `mams`)"
        )),
    }
}

/// Parses `--output-contract <independent-batch|integral-estimate>` for `numenomics plan`.
///
/// # Errors
/// Returns an error if `raw` does not name a supported output contract.
pub fn parse_output_contract(raw: &str) -> Result<OutputContract, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "independent-batch" | "independent_batch" | "batch" | "draws" => {
            Ok(OutputContract::IndependentBatch)
        }
        "integral-estimate" | "integral_estimate" | "evidence" | "bridge" => {
            Ok(OutputContract::IntegralEstimate)
        }
        other => Err(format!(
            "unknown `--output-contract` value `{other}` (expected `independent-batch` or `integral-estimate`)"
        )),
    }
}

const fn output_contract_label(contract: OutputContract) -> &'static str {
    match contract {
        OutputContract::IndependentBatch => "IndependentBatch",
        OutputContract::IntegralEstimate => "IntegralEstimate",
    }
}

#[derive(Debug, Clone)]
struct ElimStage {
    pass: PlanElimPass,
    kept_dim: usize,
    var_supports: Vec<PlanVarSupport>,
    support_deps: Vec<Vec<usize>>,
}

struct AnalyzedPlan {
    compiled: CompiledPlan,
    provenance: NormalizationProvenance,
    norm_tag: PlanNormTag,
    orig_constrained_dim: usize,
    reduced_constrained_dim: usize,
    orig_dim: usize,
    target_dim: usize,
    reduced_dim: usize,
    elim_stages: Vec<ElimStage>,
    witnesses: Vec<PlanRewriteWitness>,
    transport_family: Option<TransportFamily>,
    emit_bridge_log_z: bool,
    emit_basin_evidence: bool,
    basin_exploration_conditional: bool,
    kernel: PlanSamplerKernel,
}

fn resolve_dim_len(
    model: &Model,
    post_dims: &[Dim],
    did: DimId,
    var_name: &str,
    dim_sizes: &BTreeMap<String, usize>,
) -> Result<usize, String> {
    let dim = post_dims
        .iter()
        .find(|d| d.id == did)
        .or_else(|| model.dim(did))
        .ok_or_else(|| format!("unknown dimension id {did:?} on parameter `{var_name}`"))?;
    match &dim.size {
        Size::Static(n) => Ok(*n),
        Size::Dynamic(name) => dim_sizes
            .get(name)
            .or_else(|| dim_sizes.get(&dim.name))
            .copied()
            .ok_or_else(|| {
                format!(
                    "parameter `{var_name}` depends on dynamic dimension `{name}`; pass `--data <data.json>` to emit a concrete inference-plan/v3 document"
                )
            }),
    }
}

fn resolve_var_constrained_len(
    model: &Model,
    post_dims: &[Dim],
    var: &VarDecl,
    dim_sizes: &BTreeMap<String, usize>,
) -> Result<usize, String> {
    let mut prod = 1usize;
    for &did in &var.ty.dims {
        let len = resolve_dim_len(model, post_dims, did, &var.name, dim_sizes)?;
        prod = prod
            .checked_mul(len)
            .ok_or_else(|| format!("dimension overflow on parameter `{}`", var.name))?;
    }
    Ok(prod)
}

/// Resolves the sampling coordinate length of `var` faithfully matching Pass 6 bijectors
/// (`try_count_reduced_coords` / `VarBijector::unconstrained_len`), failing closed if a
/// support transform cannot be faithfully represented in `inference-plan/v3` or runtime
/// `ReducedPosterior`.
fn resolve_var_sampling_len(
    model: &Model,
    post_dims: &[Dim],
    var: &VarDecl,
    dim_sizes: &BTreeMap<String, usize>,
    coordinates: CoordinateSpace,
) -> Result<usize, String> {
    let c_len = resolve_var_constrained_len(model, post_dims, var, dim_sizes)?;
    if coordinates != CoordinateSpace::Unconstrained {
        return Ok(c_len);
    }
    match &var.ty.support {
        Support::Real
        | Support::Finite(_)
        | Support::Lower(_)
        | Support::Upper(_)
        | Support::Interval(_, _)
        | Support::Ordered(_)
        | Support::PositiveOrdered(_)
        | Support::UnitVector(_) => Ok(c_len),
        Support::Simplex(dim) => {
            let k = resolve_dim_len(model, post_dims, *dim, &var.name, dim_sizes)?;
            if k < 2 || c_len == 0 || !c_len.is_multiple_of(k) {
                return Err(format!(
                    "parameter `{}` has Simplex(K={k}) with constrained len {c_len}; requires K >= 2 and len % K == 0 for faithful unconstrained representation",
                    var.name
                ));
            }
            Ok((c_len / k) * (k - 1))
        }
        Support::ZeroSum(dim) => {
            let k = resolve_dim_len(model, post_dims, *dim, &var.name, dim_sizes)?;
            if k == 0 && c_len == 0 {
                return Ok(0);
            }
            if k < 1 || c_len == 0 || !c_len.is_multiple_of(k) {
                return Err(format!(
                    "parameter `{}` has ZeroSum(K={k}) with constrained len {c_len}; requires K >= 1 and len % K == 0 for faithful unconstrained representation",
                    var.name
                ));
            }
            Ok((c_len / k) * (k - 1))
        }
        Support::CholCorr(dim) => {
            let k = resolve_dim_len(model, post_dims, *dim, &var.name, dim_sizes)?;
            let kk = k.checked_mul(k).ok_or_else(|| {
                format!("dimension overflow on CholCorr parameter `{}`", var.name)
            })?;
            if k < 2 || c_len == 0 || !c_len.is_multiple_of(kk) {
                return Err(format!(
                    "parameter `{}` has CholCorr(K={k}) with constrained len {c_len}; requires K >= 2 and len % K^2 == 0 for faithful unconstrained representation",
                    var.name
                ));
            }
            Ok((c_len / kk) * (k * (k - 1) / 2))
        }
        Support::CholCov(rows, cols) => {
            let m = resolve_dim_len(model, post_dims, *rows, &var.name, dim_sizes)?;
            let n = resolve_dim_len(model, post_dims, *cols, &var.name, dim_sizes)?;
            let mn = m
                .checked_mul(n)
                .ok_or_else(|| format!("dimension overflow on CholCov parameter `{}`", var.name))?;
            if m == 0 || n == 0 || n > m || c_len == 0 || !c_len.is_multiple_of(mn) {
                return Err(format!(
                    "parameter `{}` has CholCov(M={m}, N={n}) with constrained len {c_len}; requires M >= N >= 1 and len % (M*N) == 0 for faithful unconstrained representation",
                    var.name
                ));
            }
            let u_block = n * (n + 1) / 2 + (m - n) * n;
            Ok((c_len / mn) * u_block)
        }
        Support::Spd(dim) => {
            let d = resolve_dim_len(model, post_dims, *dim, &var.name, dim_sizes)?;
            let dd = d
                .checked_mul(d)
                .ok_or_else(|| format!("dimension overflow on Spd parameter `{}`", var.name))?;
            if d == 0 || c_len == 0 || !c_len.is_multiple_of(dd) {
                return Err(format!(
                    "parameter `{}` has Spd(D={d}) with constrained len {c_len}; requires D >= 1 and len % D^2 == 0 for faithful unconstrained representation",
                    var.name
                ));
            }
            Ok((c_len / dd) * (d * (d + 1) / 2))
        }
    }
}

fn map_support_kind(support: &Support) -> PlanVarSupport {
    match support {
        Support::Real => PlanVarSupport::Real,
        Support::Finite(_) => PlanVarSupport::Discrete,
        Support::Lower(_)
        | Support::Upper(_)
        | Support::Interval(_, _)
        | Support::Ordered(_)
        | Support::PositiveOrdered(_)
        | Support::Simplex(_)
        | Support::ZeroSum(_)
        | Support::CholCorr(_)
        | Support::CholCov(_, _)
        | Support::Spd(_)
        | Support::UnitVector(_) => PlanVarSupport::Bounded,
    }
}

fn collect_expr_var_refs(model: &Model, root: ExprId, out: &mut BTreeSet<VarId>) {
    let mut stack = vec![root];
    let mut visited = BTreeSet::new();
    while let Some(eid) = stack.pop() {
        if !visited.insert(eid) {
            continue;
        }
        let Some(node) = model.exprs.get(eid) else {
            continue;
        };
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                out.insert(*vid);
            }
            ExprKind::Atom { .. } | ExprKind::LinOp(_) => {}
            ExprKind::Map { args, .. } | ExprKind::Call { args, .. } => {
                stack.extend(args.iter().copied());
            }
            ExprKind::Reduce { arg, .. } => stack.push(*arg),
            ExprKind::Gather { source, index, .. } => {
                stack.push(*source);
                stack.push(*index);
            }
            ExprKind::Contract { inputs, .. } => {
                for &(e, _) in inputs {
                    stack.push(e);
                }
            }
            ExprKind::Scan { init, body, .. } => {
                stack.push(*init);
                stack.push(*body);
            }
        }
    }
}

fn map_support_kind_for_plan(var: &VarDecl, conjugate_ids: &BTreeSet<VarId>) -> PlanVarSupport {
    // Locked `pudding@8c71b251` `NumenomicsPlan/Core.lean` defines only `ElimPass = {LogQuad,
    // DenseGp, Hmm, Schur}` and requires `VarSupport::Real` on eliminated coordinates of every
    // non-`Hmm` pass (`elimVarsSupportValid` / `DRIFT_D_BOUNDED_ELIM_SUPPORT`).
    // Certified Pass 4 non-Gaussian conjugate eliminations (natural constrained supports `Unit`,
    // `Positive`, `Simplex(K)`) enter `inference-plan/v3` via their Pass 6 unconstrained sampling
    // coordinate lengths and are projected onto `Eliminate(LogQuad)` with `VarSupport::Real`
    // while recording this projection explicitly in `schedule.assumed`; non-conjugate bounded
    // variables stay `VarSupport::Bounded` so unsound bounded Gaussian elimination is still caught.
    if conjugate_ids.contains(&var.id) {
        return PlanVarSupport::Real;
    }
    map_support_kind(&var.ty.support)
}

/// Build an [`ElimStage`] dropping the contiguous suffix `active_vars[kept_count..]` without
/// permuting any surviving coordinate's index or support.
#[allow(clippy::too_many_arguments)]
fn build_suffix_elim_stage(
    model: &Model,
    post_dims: &[Dim],
    active_vars: &[&VarDecl],
    kept_count: usize,
    conjugate_ids: &BTreeSet<VarId>,
    pass: PlanElimPass,
    dim_sizes: &BTreeMap<String, usize>,
    coordinates: CoordinateSpace,
) -> Result<Option<ElimStage>, String> {
    if kept_count == 0 || kept_count >= active_vars.len() {
        return Ok(None);
    }

    let mut coord_ranges: BTreeMap<VarId, (usize, usize)> = BTreeMap::new();
    let mut var_supports: Vec<PlanVarSupport> = Vec::new();
    let mut kept_dim = 0usize;
    for (idx, v) in active_vars.iter().enumerate() {
        let len = resolve_var_sampling_len(model, post_dims, v, dim_sizes, coordinates)?;
        let start = var_supports.len();
        let sup = map_support_kind_for_plan(v, conjugate_ids);
        for _ in 0..len {
            var_supports.push(sup);
        }
        coord_ranges.insert(v.id, (start, len));
        if idx < kept_count {
            kept_dim += len;
        }
    }
    let total_dim = var_supports.len();
    if kept_dim == 0 || kept_dim >= total_dim {
        return Ok(None);
    }

    // Build exact per-coordinate `support_deps` from `v.ty.support.bound_exprs()`.
    let mut support_deps: Vec<Vec<usize>> = Vec::with_capacity(total_dim);
    for v in active_vars {
        let (_, len) = coord_ranges[&v.id];
        let mut ref_vars = BTreeSet::new();
        for bound_expr in v.ty.support.bound_exprs() {
            collect_expr_var_refs(model, bound_expr, &mut ref_vars);
        }
        let mut dep_coords = Vec::new();
        for rv in ref_vars {
            if let Some(&(r_start, r_len)) = coord_ranges.get(&rv) {
                for c in r_start..r_start + r_len {
                    dep_coords.push(c);
                }
            }
        }
        for _ in 0..len {
            support_deps.push(dep_coords.clone());
        }
    }

    Ok(Some(ElimStage {
        pass,
        kept_dim,
        var_supports,
        support_deps,
    }))
}

fn provenance_label(p: &NormalizationProvenance) -> String {
    match p {
        NormalizationProvenance::Exact => "Exact".to_owned(),
        NormalizationProvenance::Unnormalized => "Unnormalized".to_owned(),
        NormalizationProvenance::KnownRelative { ref_id } => {
            format!("KnownRelative({ref_id})")
        }
        NormalizationProvenance::Unknown => "Unknown".to_owned(),
    }
}

fn validate_emit_options(opts: PlanEmitOptions) -> Result<(), String> {
    if !opts.mode.is_mcmc() {
        return Err(format!(
            "`--plan-json` / `inference-plan/v3` only supports MCMC engines (`cascade`, `nuts`); engine `{}` runs a non-MCMC point/approximate procedure that cannot be represented faithfully as an `inference-plan/v3` sampling DAG",
            opts.mode
        ));
    }
    if opts.mode == InferenceMode::Nuts && opts.output_contract == OutputContract::IntegralEstimate
    {
        return Err(
            "`--engine nuts` does not schedule `BridgeLogZ` / `IntegralEstimate`; use `--engine cascade` for evidence estimation plans"
                .to_owned(),
        );
    }
    if opts.n_chains == 0 {
        return Err("`--chains` must be >= 1 for inference-plan/v3".to_owned());
    }
    if opts.optimize > 7 {
        return Err(format!(
            "`--optimize` must be in 0..=7, got {}",
            opts.optimize
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn analyze_compiled_plan(
    compiled: CompiledPlan,
    bound: Option<&BoundData>,
    opts: PlanEmitOptions,
) -> Result<AnalyzedPlan, String> {
    let (replayed, _) = replay_plan_certificates(&compiled)?;
    let witnesses: Vec<PlanRewriteWitness> = replayed
        .into_iter()
        .map(|step| PlanRewriteWitness {
            pass: step.pass,
            rule: step.rule_id,
            theorem: step.theorem,
            target: step.eliminated,
            cert_digest: step.digest,
            pre_hash: step.pre_hash,
            post_hash: step.post_hash,
        })
        .collect();

    let provenance = bound.map_or_else(
        || audit_normalization_provenance(&compiled.model, false),
        |data| audit_normalization_provenance_with_data(&compiled.model, data, false),
    );
    let norm_tag = PlanNormTag::from_provenance(&provenance);

    let empty_dims = BTreeMap::new();
    let dim_sizes = bound.map_or(&empty_dims, |b| &b.dim_sizes);

    let post_dims = &compiled.post_constrained.dims;

    // Constrained counts via production `try_count_state_coords` / `try_count_plan_state_coords`.
    let mut orig_constrained_dim = 0usize;
    for v in &compiled.pre_density.state_vars {
        orig_constrained_dim = orig_constrained_dim
            .checked_add(resolve_var_constrained_len(
                &compiled.model,
                post_dims,
                v,
                dim_sizes,
            )?)
            .ok_or_else(|| "constrained parameter dimension sum overflow".to_owned())?;
    }
    if let Some(prod_orig_c) =
        try_count_state_coords(&compiled.pre_density.state_vars, &compiled.model, dim_sizes)
        && prod_orig_c != orig_constrained_dim
    {
        return Err(format!(
            "internal dimension mismatch: pre constrained dim {orig_constrained_dim} != try_count_state_coords {prod_orig_c}"
        ));
    }
    let reduced_constrained_dim =
        try_count_plan_state_coords(&compiled, dim_sizes).ok_or_else(|| {
            format!(
                "model `{}` has unresolved dynamic dimensions; pass `--data <data.json>`",
                compiled.model.name
            )
        })?;

    // Unconstrained/sampling pre-elimination dimension matching Pass 6 bijectors.
    let mut orig_dim = 0usize;
    for v in &compiled.pre_density.state_vars {
        orig_dim = orig_dim
            .checked_add(resolve_var_sampling_len(
                &compiled.model,
                post_dims,
                v,
                dim_sizes,
                compiled.coordinates,
            )?)
            .ok_or_else(|| "parameter dimension sum overflow".to_owned())?;
    }
    if orig_dim == 0 {
        return Err(format!(
            "model `{}` has 0 latent parameters; inference-plan/v3 requires dim >= 1",
            compiled.model.name
        ));
    }

    // Fail closed if all latent parameters were eliminated to a 0-D exact closed-form posterior
    // (`run_exact_zero_dim` runs direct evaluation, not a positive-dimension `Sample` DAG).
    if compiled.post_constrained.state_vars.is_empty() {
        return Err(format!(
            "model `{}` eliminates all latent parameters to reduced_dim = 0 (exact closed-form evaluation); inference-plan/v3 requires kept_dim >= 1",
            compiled.model.name
        ));
    }

    // Validate every surviving variable's transform before building elimination stages.
    let mut expected_reduced_dim = 0usize;
    for v in &compiled.post_constrained.state_vars {
        expected_reduced_dim = expected_reduced_dim
            .checked_add(resolve_var_sampling_len(
                &compiled.model,
                post_dims,
                v,
                dim_sizes,
                compiled.coordinates,
            )?)
            .ok_or_else(|| "reduced parameter dimension sum overflow".to_owned())?;
    }

    // Reuse production `try_count_reduced_coords` as the authoritative sampling dimension.
    let reduced_dim = try_count_reduced_coords(&compiled, dim_sizes).ok_or_else(|| {
        format!(
            "model `{}` has unresolved dynamic dimensions for reduced sampling coordinates; pass `--data <data.json>`",
            compiled.model.name
        )
    })?;
    if reduced_dim != expected_reduced_dim {
        return Err(format!(
            "reduced dimension disagreement on `{}`: production try_count_reduced_coords={reduced_dim} != per-variable sampling sum {expected_reduced_dim}",
            compiled.model.name
        ));
    }
    if reduced_dim == 0 {
        return Err(format!(
            "model `{}` has reduced_dim = 0 after Pass 6 bijectors; inference-plan/v3 requires sampling dim >= 1",
            compiled.model.name
        ));
    }

    let conjugate_ids: BTreeSet<VarId> = compiled
        .conjugate_eliminations
        .iter()
        .map(|c| c.eliminated_var)
        .collect();

    // Collect elimination stage specs in pass order:
    //   1. Pass 3 discrete HMM elimination(s)
    //   2. Pass 4 continuous Gaussian (DenseGp, Schur, LogQuad) & non-Gaussian conjugate elimination(s)
    //   3. Pass 5 Helmert intercept-mean collapse(s)
    let mut stage_specs: Vec<(PlanElimPass, BTreeSet<VarId>)> = Vec::new();

    if !compiled.hmm_marginals.is_empty() {
        let hmm_ids: BTreeSet<VarId> = compiled
            .hmm_marginals
            .iter()
            .map(|h| h.discrete_var)
            .collect();
        stage_specs.push((PlanElimPass::Hmm, hmm_ids));
    }

    let mut dense_gp_ids: BTreeSet<VarId> = compiled
        .dense_gp_eliminations
        .iter()
        .map(|g| g.eliminated_var)
        .collect();
    for kgp in &compiled.kronecker_gp_eliminations {
        if let Some(ev) = kgp.eliminated_var {
            dense_gp_ids.insert(ev);
        }
    }
    if !dense_gp_ids.is_empty() {
        stage_specs.push((PlanElimPass::DenseGp, dense_gp_ids));
    }

    let schur_ids: BTreeSet<VarId> = compiled
        .dynamic_block_eliminations
        .iter()
        .flat_map(|db| db.vars.iter().map(|v| v.var_id))
        .collect();
    if !schur_ids.is_empty() {
        stage_specs.push((PlanElimPass::Schur, schur_ids));
    }

    let mut logquad_ids: BTreeSet<VarId> = BTreeSet::new();
    for e in &compiled.eliminations {
        logquad_ids.insert(e.eliminated_var);
    }
    for e in &compiled.multi_obs_eliminations {
        logquad_ids.insert(e.eliminated_var);
    }
    for e in &compiled.mv_eliminations {
        logquad_ids.insert(e.eliminated_var);
    }
    for e in &compiled.nc_mv_eliminations {
        for t in &e.terms {
            logquad_ids.insert(t.eliminated_var);
        }
    }
    for e in &compiled.nc_2d_eliminations {
        logquad_ids.insert(e.eliminated_var);
    }
    if !logquad_ids.is_empty() {
        stage_specs.push((PlanElimPass::LogQuad, logquad_ids));
    }

    if !conjugate_ids.is_empty() {
        stage_specs.push((PlanElimPass::LogQuad, conjugate_ids.clone()));
    }

    if !compiled.helmert_collapses.is_empty()
        && compiled.coordinates == CoordinateSpace::Unconstrained
    {
        let mut hc_intercepts: BTreeSet<VarId> = BTreeSet::new();
        for hc in &compiled.helmert_collapses {
            let group_var = compiled
                .model
                .vars
                .iter()
                .find(|v| v.id == hc.group_var)
                .ok_or_else(|| {
                    format!(
                        "missing Helmert group variable {:?} on `{}`",
                        hc.group_var, compiled.model.name
                    )
                })?;
            if resolve_var_constrained_len(&compiled.model, post_dims, group_var, dim_sizes)? > 0 {
                hc_intercepts.insert(hc.intercept_var);
            }
        }
        if !hc_intercepts.is_empty() {
            stage_specs.push((PlanElimPass::LogQuad, hc_intercepts));
        }
    }

    let mut helmert_zero_mean_vars: BTreeSet<VarId> = BTreeSet::new();
    let mut helmert_zero_mean_dropped = 0usize;
    if !compiled.helmert_zero_means.is_empty()
        && compiled.coordinates == CoordinateSpace::Unconstrained
    {
        for hz in &compiled.helmert_zero_means {
            let group_var = compiled
                .model
                .vars
                .iter()
                .find(|v| v.id == hz.group_var)
                .ok_or_else(|| {
                    format!(
                        "missing Helmert zero-mean group variable {:?} on `{}`",
                        hz.group_var, compiled.model.name
                    )
                })?;
            if resolve_var_constrained_len(&compiled.model, post_dims, group_var, dim_sizes)? > 0 {
                helmert_zero_mean_vars.insert(hz.group_var);
                helmert_zero_mean_dropped += 1;
            }
        }
    }

    // Pass 5 Circulant GP spectral whitening embeds `f: real[D]` into `w: real[M]` (`M >= 2*(D-1)`).
    // Map each rewritten `gp_var` to its surviving `whitened_var` declaration so the DAG's
    // target/elimination coordinate counts match the whitened sampling space `reduced_dim`.
    let circulant_replacements: BTreeMap<VarId, &VarDecl> = compiled
        .circulant_gp_rewrites
        .iter()
        .filter_map(|cg| {
            compiled
                .post_constrained
                .state_vars
                .iter()
                .find(|sv| sv.id == cg.whitened_var)
                .map(|w_decl| (cg.gp_var, w_decl))
        })
        .collect();

    // Pre-order `active_vars` ONCE in canonical suffix-elimination order:
    // `[final_surviving_non_hzm..., final_surviving_hzm..., stage_k_elim..., ..., stage_0_elim...]`
    // so every chained `Eliminate` stage drops a contiguous suffix without permuting any
    // surviving coordinate's index or support.
    let mut stage_elim_vars: Vec<Vec<&VarDecl>> = vec![Vec::new(); stage_specs.len()];
    let mut final_surviving: Vec<&VarDecl> = Vec::new();
    let mut final_surviving_hzm: Vec<&VarDecl> = Vec::new();
    for v in &compiled.pre_density.state_vars {
        if let Some(stage_idx) = stage_specs.iter().position(|(_, ids)| ids.contains(&v.id)) {
            stage_elim_vars[stage_idx].push(v);
        } else if helmert_zero_mean_vars.contains(&v.id) {
            final_surviving_hzm.push(v);
        } else if let Some(&w_decl) = circulant_replacements.get(&v.id) {
            final_surviving.push(w_decl);
        } else {
            final_surviving.push(v);
        }
    }

    let mut active_vars: Vec<&VarDecl> = Vec::with_capacity(compiled.pre_density.state_vars.len());
    active_vars.extend(final_surviving);
    active_vars.extend(final_surviving_hzm);
    for elim_group in stage_elim_vars.iter().rev() {
        active_vars.extend(elim_group.iter().copied());
    }

    let mut target_dim = 0usize;
    for v in &active_vars {
        target_dim = target_dim
            .checked_add(resolve_var_sampling_len(
                &compiled.model,
                post_dims,
                v,
                dim_sizes,
                compiled.coordinates,
            )?)
            .ok_or_else(|| "target parameter dimension sum overflow".to_owned())?;
    }

    let mut elim_stages = Vec::new();
    for ((pass, _), elim_group) in stage_specs.iter().zip(&stage_elim_vars) {
        let elim_count = elim_group.len();
        if elim_count == 0 {
            continue;
        }
        let kept_count = active_vars.len() - elim_count;
        if let Some(stage) = build_suffix_elim_stage(
            &compiled.model,
            post_dims,
            &active_vars,
            kept_count,
            &conjugate_ids,
            *pass,
            dim_sizes,
            compiled.coordinates,
        )? {
            elim_stages.push(stage);
        }
        active_vars.truncate(kept_count);
    }

    if helmert_zero_mean_dropped > 0 {
        // Standalone Helmert `u - mean(u)` dead-mean elimination drops 1 real coordinate (the
        // orthogonal sample mean) per `u` in `final_surviving_hzm`, leaving `K - 1` real contrast
        // coordinates per vector and zero support-bound dependencies on the dropped means.
        let mut coord_ranges: BTreeMap<VarId, (usize, usize)> = BTreeMap::new();
        let mut var_supports: Vec<PlanVarSupport> = Vec::new();
        for v in &active_vars {
            let len = resolve_var_sampling_len(
                &compiled.model,
                post_dims,
                v,
                dim_sizes,
                compiled.coordinates,
            )?;
            let start = var_supports.len();
            let sup = map_support_kind_for_plan(v, &conjugate_ids);
            for _ in 0..len {
                var_supports.push(sup);
            }
            coord_ranges.insert(v.id, (start, len));
        }
        let total_dim = var_supports.len();
        let kept_dim = total_dim.saturating_sub(helmert_zero_mean_dropped);
        if kept_dim > 0 && kept_dim < total_dim {
            let mut support_deps: Vec<Vec<usize>> = Vec::with_capacity(total_dim);
            for v in &active_vars {
                let (_, len) = coord_ranges[&v.id];
                let mut ref_vars = BTreeSet::new();
                for bound_expr in v.ty.support.bound_exprs() {
                    collect_expr_var_refs(&compiled.model, bound_expr, &mut ref_vars);
                }
                let mut dep_coords = Vec::new();
                for rv in ref_vars {
                    if let Some(&(r_start, r_len)) = coord_ranges.get(&rv) {
                        for c in r_start..r_start + r_len {
                            dep_coords.push(c);
                        }
                    }
                }
                for _ in 0..len {
                    support_deps.push(dep_coords.clone());
                }
            }
            elim_stages.push(ElimStage {
                pass: PlanElimPass::LogQuad,
                kept_dim,
                var_supports,
                support_deps,
            });
        }
    }

    let staged_reduced_dim = elim_stages.last().map_or(target_dim, |s| s.kept_dim);
    if staged_reduced_dim != reduced_dim {
        return Err(format!(
            "elimination stage kept_dim ({staged_reduced_dim}) != production try_count_reduced_coords ({reduced_dim}) on `{}`",
            compiled.model.name
        ));
    }

    let eliminated = !elim_stages.is_empty();
    let has_uneliminated_discrete = active_vars
        .iter()
        .any(|v| matches!(v.ty.support, Support::Finite(_)));

    // Derive transport, BridgeLogZ, and BasinEvidence strictly from the production planner
    // (`CascadeConfig` + lifted `ModelGraph` for `Cascade`; direct NUTS with none for `Nuts`).
    let (transport_family, emit_bridge_log_z, emit_basin_evidence, basin_exploration_conditional) =
        match opts.mode {
            InferenceMode::Cascade => {
                let cascade_cfg = CascadeConfig {
                    n_chains: opts.n_chains,
                    output_contract: opts.output_contract,
                    ..CascadeConfig::default()
                };
                let model_graph = if has_uneliminated_discrete {
                    None
                } else {
                    bound.and_then(|data| {
                        ReducedPosterior::bind(compiled.clone(), data)
                            .ok()
                            .and_then(|post| {
                                post.build_model_graph(data, "num")
                                    .filter(|mg| mg.dim == post.layout().total_dim)
                            })
                    })
                };
                let transport = cascade_cfg
                    .planned_static_whitebox_transport(model_graph.as_ref())
                    .map(|t| match t {
                        StaticWhiteboxTransport::GroupWhitening => TransportFamily::GroupWhitening,
                        StaticWhiteboxTransport::AffineWhitening => {
                            TransportFamily::AffineWhitening
                        }
                    });
                let emit_basin = cascade_cfg.schedules_basin_evidence(
                    reduced_dim,
                    eliminated,
                    has_uneliminated_discrete,
                );
                let conditional = emit_basin
                    && matches!(
                        CascadeConfig::basin_exploration_schedule(reduced_dim),
                        BasinExplorationSchedule::ConditionalMultimodal
                    );
                (
                    transport,
                    cascade_cfg.schedules_bridge_log_z(),
                    emit_basin,
                    conditional,
                )
            }
            InferenceMode::Nuts => (None, false, false, false),
            InferenceMode::Optimize | InferenceMode::Laplace | InferenceMode::Pathfinder => {
                unreachable!("validated in validate_emit_options")
            }
        };

    let kernel = opts.kernel.unwrap_or(match opts.mode {
        InferenceMode::Cascade => PlanSamplerKernel::AdaptiveWalnuts,
        InferenceMode::Nuts => PlanSamplerKernel::Hmc,
        InferenceMode::Optimize | InferenceMode::Laplace | InferenceMode::Pathfinder => {
            unreachable!("validated in validate_emit_options")
        }
    });

    Ok(AnalyzedPlan {
        compiled,
        provenance,
        norm_tag,
        orig_constrained_dim,
        reduced_constrained_dim,
        orig_dim,
        target_dim,
        reduced_dim,
        elim_stages,
        witnesses,
        transport_family,
        emit_bridge_log_z,
        emit_basin_evidence,
        basin_exploration_conditional,
        kernel,
    })
}

fn analyze_plan(
    model: &Model,
    bound: Option<&BoundData>,
    opts: PlanEmitOptions,
) -> Result<AnalyzedPlan, String> {
    validate_emit_options(opts)?;
    let compiled = compile_plan_for_data(
        model,
        CompileOptions {
            optimize: opts.optimize,
            certified: true,
            ablated: opts.ablated,
            ..CompileOptions::default()
        },
        bound,
    )
    .map_err(|e| e.to_string())?;
    analyze_compiled_plan(compiled, bound, opts)
}

fn build_schedule_metadata(
    analyzed: &AnalyzedPlan,
    opts: PlanEmitOptions,
    extra_claim: Option<String>,
) -> PlanScheduleMetadata {
    let mut proved = Vec::new();
    for w in &analyzed.witnesses {
        proved.push(format!(
            "pass {} {} ({}) replay-verified against {} (cert={})",
            w.pass,
            w.rule,
            w.target,
            w.theorem,
            &w.cert_digest[..12.min(w.cert_digest.len())]
        ));
    }
    match analyzed.norm_tag {
        PlanNormTag::ExactNorm => proved.push(
            "NormalizationProvenance::Exact certified by audit_normalization_provenance (#361): BridgeLogZ(ExactNorm) eligible for AbsoluteEvidence".to_owned(),
        ),
        PlanNormTag::UpToConstant => proved.push(
            "NormalizationProvenance non-exact (#361): fail-closed to UpToConstant (RelativeLogZ only; AbsoluteEvidence rejected)".to_owned(),
        ),
    }

    let compiler_cert_replay = if analyzed.witnesses.is_empty() {
        "NO_REWRITES".to_owned()
    } else {
        "PASSED".to_owned()
    };

    let mut assumed = vec![
        "Runtime density evaluator faithfully realizes the Level-1 ModelGraph and Pass 6 support bijector Jacobians".to_owned(),
        "Data values satisfy declared supports and IEEE-754 finiteness holds along sampling trajectories".to_owned(),
        "PilotFrozen discipline discards pilot warmup draws prior to frozen production sampling".to_owned(),
    ];
    if !analyzed.compiled.conjugate_eliminations.is_empty() {
        assumed.push(
            "Pass 4 non-Gaussian conjugate eliminations (natural supports Unit/Positive/Simplex) are projected onto inference-plan/v3's Eliminate(LogQuad) wire tag over Pass-6 unconstrained Real coordinate counts matching locked pudding@8c71b251 Core.lean; conjugate-specific soundness preconditions are verified by local numenomics-cert Pass 4 certificate replay recorded in rewrite_witnesses"
                .to_owned(),
        );
    }
    if !analyzed.compiled.circulant_gp_rewrites.is_empty() {
        assumed.push(
            "Pass 5 exact circulant-embedding spectral whitening embeds f[D] into standard-normal w[M] (M >= 2*(D-1)) certified by local numenomics-cert replay (V011CirculantSkewT.circulantWhitening_posterior_soundRewrite); inference-plan/v3 Target dim reflects the whitened sampling space while schedule.original_dim records the pre-whitening model dimension"
                .to_owned(),
        );
    }
    if analyzed.basin_exploration_conditional {
        assumed.push(
            "BasinEvidence for reduced_dim in 81..=128 is conditional at runtime on Phase-0 scout multimodality (skipped with zero exploration overhead when Phase-0 finds a single unimodal basin)"
                .to_owned(),
        );
    }
    if !analyzed.compiled.ablated_passes.is_empty() {
        assumed.push(format!(
            "Ablated compiler passes (--ablate-pass): {}",
            analyzed.compiled.ablated_passes.names().join(", ")
        ));
    }

    let mut claimed_by_optimizer = vec![
        "status=UNVALIDATED: proposed inference-plan/v3 schedule pending external Lean plan_validator check-plan verification".to_owned(),
        "schedule metadata block (uninterpreted by plan_validator check-plan; validated structurally via check-contract / check-trace)".to_owned(),
        format!(
            "Zero runtime overhead: emitted offline from production planner without running MCMC (engine={}, output_contract={}, optimize={}, chains={})",
            opts.mode.as_str(),
            output_contract_label(opts.output_contract),
            opts.optimize,
            opts.n_chains
        ),
        "IEEE-754 floating-point rounding, SIMD/codegen parity, and finite-sample MCMC mixing quality".to_owned(),
    ];
    if let Some(note) = extra_claim {
        claimed_by_optimizer.push(note);
    }

    PlanScheduleMetadata {
        status: "UNVALIDATED".to_owned(),
        compiler_cert_replay,
        pudding_commit: PINNED_PUDDING_COMMIT.to_owned(),
        model: analyzed.compiled.model.name.clone(),
        model_hash: analyzed.compiled.model_hash.to_hex(),
        optimize: opts.optimize,
        engine: opts.mode.as_str().to_owned(),
        output_contract: output_contract_label(opts.output_contract).to_owned(),
        original_constrained_dim: analyzed.orig_constrained_dim,
        reduced_constrained_dim: analyzed.reduced_constrained_dim,
        original_dim: analyzed.orig_dim,
        reduced_dim: analyzed.reduced_dim,
        certificates_verified: analyzed.witnesses.len(),
        norm_tag: analyzed.norm_tag,
        normalization_provenance: provenance_label(&analyzed.provenance),
        evidence_mode: analyzed.norm_tag.evidence_mode().to_owned(),
        rewrite_witnesses: analyzed.witnesses.clone(),
        proved_if_assumptions_hold: proved,
        assumed,
        claimed_by_optimizer,
    }
}

fn build_declarative_plan_from_analyzed(
    analyzed: &AnalyzedPlan,
    opts: PlanEmitOptions,
    extra_claim: Option<String>,
) -> DeclarativeInferencePlan {
    let mut nodes: Vec<PlanNode> = Vec::new();
    nodes.push(PlanNode::Target {
        name: analyzed.compiled.model.name.clone(),
        dim: analyzed.target_dim,
        norm: analyzed.norm_tag,
    });
    let mut cur_measure = 0usize;

    for stage in &analyzed.elim_stages {
        let idx = nodes.len();
        nodes.push(PlanNode::Eliminate {
            measure: cur_measure,
            kept_dim: stage.kept_dim,
            pass: stage.pass,
            var_supports: stage.var_supports.clone(),
            support_deps: stage.support_deps.clone(),
        });
        cur_measure = idx;
    }

    let draws_idx = if let Some(family) = analyzed.transport_family {
        let tr_idx = nodes.len();
        nodes.push(PlanNode::FitTransport {
            measure: cur_measure,
            family,
            frozen: true,
        });
        let pb_idx = nodes.len();
        nodes.push(PlanNode::Pullback {
            measure: cur_measure,
            transport: tr_idx,
            log_det: true,
        });
        let sample_idx = nodes.len();
        nodes.push(PlanNode::Sample {
            measure: pb_idx,
            n_chains: opts.n_chains,
            kernel: analyzed.kernel,
        });
        let push_fwd_idx = nodes.len();
        nodes.push(PlanNode::PushForward {
            draws: sample_idx,
            transport: tr_idx,
        });
        push_fwd_idx
    } else {
        let sample_idx = nodes.len();
        nodes.push(PlanNode::Sample {
            measure: cur_measure,
            n_chains: opts.n_chains,
            kernel: analyzed.kernel,
        });
        sample_idx
    };

    let mut outputs = Vec::new();
    if analyzed.emit_bridge_log_z {
        let bridge_idx = nodes.len();
        nodes.push(PlanNode::BridgeLogZ {
            measure: cur_measure,
            draws: draws_idx,
            norm: analyzed.norm_tag,
        });
        outputs.push(bridge_idx);
    } else {
        outputs.push(draws_idx);
    }

    if analyzed.emit_basin_evidence {
        let basin_idx = nodes.len();
        nodes.push(PlanNode::BasinEvidence {
            measure: cur_measure,
            draws: draws_idx,
            mode: PlanBasinMode::One,
            fit_scheme: PlanFitScheme::PilotFrozen,
        });
        outputs.push(basin_idx);
    }

    let schedule = build_schedule_metadata(analyzed, opts, extra_claim);
    DeclarativeInferencePlan {
        schema: INFERENCE_PLAN_V3_SCHEMA.to_owned(),
        nodes,
        outputs,
        schedule,
    }
}

/// Emits a strict `inference-plan/v3` JSON document directly validated by
/// `plan_validator check-plan`, without executing MCMC.
///
/// # Errors
/// Returns an error if the engine is unsupported, model compilation/certificate replay fails,
/// a support transform is unsupported, or dynamic dimension resolution fails.
pub fn emit_declarative_plan(
    model: &Model,
    bound: Option<&BoundData>,
    opts: PlanEmitOptions,
) -> Result<DeclarativeInferencePlan, String> {
    let analyzed = analyze_plan(model, bound, opts)?;
    Ok(build_declarative_plan_from_analyzed(&analyzed, opts, None))
}

/// Emits a strict `contract-program/v3` imperative freeze & arena lifecycle program
/// directly validated by `plan_validator check-contract`.
///
/// # Errors
/// Returns an error if the engine is unsupported, model compilation/certificate replay fails,
/// a support transform is unsupported, or dynamic dimension resolution fails.
#[allow(clippy::too_many_lines)]
pub fn emit_contract_program(
    model: &Model,
    bound: Option<&BoundData>,
    opts: PlanEmitOptions,
) -> Result<ContractProgram, String> {
    let analyzed = analyze_plan(model, bound, opts)?;
    let mut stmts: Vec<ContractStmt> = Vec::new();
    stmts.push(ContractStmt::DeclareTarget {
        out: "t0".to_owned(),
        name: analyzed.compiled.model.name.clone(),
        dim: analyzed.target_dim,
        norm: analyzed.norm_tag,
    });
    let mut cur_measure = "t0".to_owned();

    for (idx, stage) in analyzed.elim_stages.iter().enumerate() {
        let out = format!("m_elim_{idx}");
        stmts.push(ContractStmt::RunEliminate {
            out: out.clone(),
            measure: cur_measure,
            kept_dim: stage.kept_dim,
            pass: stage.pass,
            var_supports: stage.var_supports.clone(),
            support_deps: stage.support_deps.clone(),
        });
        cur_measure = out;
    }

    let sample_measure = if let Some(family) = analyzed.transport_family {
        stmts.push(ContractStmt::FitTransport {
            out: "tr0".to_owned(),
            measure: cur_measure.clone(),
            family,
        });
        stmts.push(ContractStmt::FreezeTransport {
            transport: "tr0".to_owned(),
        });
        stmts.push(ContractStmt::RunPullback {
            out: "m_pb".to_owned(),
            measure: cur_measure.clone(),
            transport: "tr0".to_owned(),
            log_det: true,
        });
        String::from("m_pb")
    } else {
        cur_measure.clone()
    };

    let buf_len = analyzed.reduced_dim;
    let arena_size = buf_len
        .checked_mul(2)
        .ok_or_else(|| "arena size overflow".to_owned())?;
    stmts.push(ContractStmt::AllocSlice {
        name: "q_buf".to_owned(),
        offset: 0,
        len: buf_len,
    });
    stmts.push(ContractStmt::AllocSlice {
        name: "g_buf".to_owned(),
        offset: buf_len,
        len: buf_len,
    });
    stmts.push(ContractStmt::KernelWrite {
        reads: Vec::new(),
        writes: vec!["q_buf".to_owned()],
    });
    stmts.push(ContractStmt::KernelWrite {
        reads: vec!["q_buf".to_owned()],
        writes: vec!["g_buf".to_owned()],
    });

    let draws_var = if analyzed.transport_family.is_some() {
        stmts.push(ContractStmt::RunSample {
            out: "d_pb".to_owned(),
            measure: sample_measure,
            n_chains: opts.n_chains,
            kernel: analyzed.kernel,
            elide_interior_lp: analyzed.kernel == PlanSamplerKernel::Hmc,
            state_dependent_guard: false,
        });
        stmts.push(ContractStmt::RunPushForward {
            out: "d0".to_owned(),
            draws: "d_pb".to_owned(),
            transport: "tr0".to_owned(),
        });
        "d0".to_owned()
    } else {
        stmts.push(ContractStmt::RunSample {
            out: "d0".to_owned(),
            measure: sample_measure,
            n_chains: opts.n_chains,
            kernel: analyzed.kernel,
            elide_interior_lp: analyzed.kernel == PlanSamplerKernel::Hmc,
            state_dependent_guard: false,
        });
        "d0".to_owned()
    };

    if analyzed.emit_bridge_log_z {
        stmts.push(ContractStmt::RunBridgeLogZ {
            measure: cur_measure.clone(),
            draws: draws_var.clone(),
            norm: analyzed.norm_tag,
        });
    }
    if analyzed.emit_basin_evidence {
        stmts.push(ContractStmt::RunBasinEvidence {
            measure: cur_measure,
            draws: draws_var,
            mode: PlanBasinMode::One,
            fit_scheme: PlanFitScheme::PilotFrozen,
        });
    }
    stmts.push(ContractStmt::FreeSlice {
        name: "g_buf".to_owned(),
    });
    stmts.push(ContractStmt::FreeSlice {
        name: "q_buf".to_owned(),
    });

    Ok(ContractProgram {
        schema: CONTRACT_PROGRAM_V3_SCHEMA.to_owned(),
        arena_size,
        stmts,
    })
}

/// Emits a `{ "before": ..., "after": ... }` rewrite pair comparing an **independently
/// compiled and audited** unoptimized baseline plan against the optimized plan, directly
/// validated by `plan_validator check-rewrite`.
///
/// # Errors
/// Returns an error if the engine is unsupported, model compilation/certificate replay fails,
/// a support transform is unsupported, or dynamic dimension resolution fails.
pub fn emit_rewrite_pair(
    model: &Model,
    bound: Option<&BoundData>,
    opts: PlanEmitOptions,
) -> Result<RewritePlanPair, String> {
    validate_emit_options(opts)?;

    // First analyze the optimized plan to see whether structural elimination fired.
    let initial_after = analyze_plan(model, bound, opts)?;
    let eliminated = !initial_after.elim_stages.is_empty();

    // `Core.lean` `checkRewrite` requires normalized base-space outputs (`baseDraws` or
    // `bridgeLogZ`); across `Eliminate`, reduced-space `Draws` is non-base so rewrite
    // equivalence compares `BridgeLogZ` (`IntegralEstimate`) total-mass invariance.
    let (effective_opts, promoted_for_rewrite) = if eliminated
        && opts.output_contract == OutputContract::IndependentBatch
    {
        if opts.mode == InferenceMode::Nuts {
            return Err(
                    "rewrite-pair equivalence across structural elimination requires `BridgeLogZ` (`--engine cascade --evidence`); `--engine nuts` does not schedule `BridgeLogZ`"
                        .to_owned(),
                );
        }
        (
            PlanEmitOptions {
                output_contract: OutputContract::IntegralEstimate,
                ..opts
            },
            true,
        )
    } else {
        (opts, false)
    };

    let after_analyzed = if promoted_for_rewrite {
        analyze_plan(model, bound, effective_opts)?
    } else {
        initial_after
    };
    let promo_note = promoted_for_rewrite.then(|| {
        "Rewrite pair promoted to IntegralEstimate (BridgeLogZ) to compare total-mass invariance across structural Eliminate passes".to_owned()
    });
    let after =
        build_declarative_plan_from_analyzed(&after_analyzed, effective_opts, promo_note.clone());

    // Compile and audit the unoptimized baseline INDEPENDENTLY (never cloning `after.schedule`
    // or retaining optimized Pass 1/3/4/5 proof claims!). Use `compile_black_box` when `after`
    // runs in Pass 6 unconstrained coordinates so both sides share the exact same root target
    // coordinate space with zero Passes 1..=5 rewrites.
    let baseline_compiled = if after_analyzed.compiled.coordinates == CoordinateSpace::Unconstrained
    {
        compile_black_box(model).map_err(|e| e.to_string())?
    } else {
        compile_plan(
            model,
            CompileOptions {
                optimize: 0,
                certified: true,
                ..CompileOptions::default()
            },
        )
        .map_err(|e| e.to_string())?
    };
    let baseline_opts = PlanEmitOptions {
        optimize: 0,
        ..effective_opts
    };
    let mut baseline_analyzed = analyze_compiled_plan(baseline_compiled, bound, baseline_opts)?;
    // The unoptimized baseline never applies whitebox transports (those are part of the optimized
    // rewrite target), and matches `after`'s `BasinEvidence` output set so `check-rewrite`
    // compares identical requested estimands.
    baseline_analyzed.transport_family = None;
    baseline_analyzed.emit_basin_evidence = after_analyzed.emit_basin_evidence;
    baseline_analyzed.basin_exploration_conditional = after_analyzed.basin_exploration_conditional;

    let before =
        build_declarative_plan_from_analyzed(&baseline_analyzed, baseline_opts, promo_note);

    Ok(RewritePlanPair { before, after })
}

#[cfg(test)]
mod tests {
    use super::*;
    use numenomics_syntax::{ModuleRegistry, compile_source};

    #[test]
    fn multi_stage_conjugate_plus_helmert_preserves_coordinate_supports_without_permutation() {
        // `mu` (Real, eliminated in Stage 2: HelmertCollapse) is declared BEFORE `rate`
        // (Bounded, eliminated in Stage 1: Conjugate), followed by `sigma_u` (Bounded) and `u`
        // (Real[G]). Pre-ordering `active_vars` once in canonical suffix-elimination order keeps
        // every surviving coordinate's index and support identical across chained `Eliminate` stages.
        let src = r"
model all_pv[G, N](g: index[G][N], y: int[N], k_obs: int) {
    mu ~ normal(0, 5)
    rate: positive ~ gamma(2, 1)
    observe k_obs ~ poisson(rate)
    sigma_u: positive ~ half_normal(2)
    u: real[G] ~ normal(0, sigma_u)
    plate i in N {
        observe y[i] ~ poisson_log(mu + u[g[i]])
    }
}
";
        let reg = ModuleRegistry::new();
        let model = compile_source(src, &reg, Some("all_pv")).expect("compile all_pv");
        let bound = BoundData::new()
            .with_dim("G", 3)
            .with_dim("N", 6)
            .with_indices("g", &[0, 0, 1, 1, 2, 2])
            .with_ints("y", vec![1, 2, 0, 3, 2, 1])
            .with_ints("k_obs", vec![4]);
        let opts = PlanEmitOptions::default();

        let analyzed = analyze_plan(&model, Some(&bound), opts).expect("analyze_plan");
        assert!(
            !analyzed.compiled.conjugate_eliminations.is_empty(),
            "expected Conjugate elimination on all_pv"
        );
        assert!(
            !analyzed.compiled.helmert_collapses.is_empty(),
            "expected HelmertCollapse on all_pv"
        );
        assert_eq!(
            analyzed.elim_stages.len(),
            2,
            "expected 2 chained Eliminate stages (Conjugate + Helmert)"
        );
        let stage0 = &analyzed.elim_stages[0];
        let stage1 = &analyzed.elim_stages[1];
        assert_eq!(
            stage1.var_supports.len(),
            stage0.kept_dim,
            "stage 1 input dim must match stage 0 kept_dim"
        );
        assert_eq!(
            stage1.var_supports.as_slice(),
            &stage0.var_supports[..stage0.kept_dim],
            "chained Eliminate stages MUST NOT permute surviving coordinate supports"
        );

        let plan =
            emit_declarative_plan(&model, Some(&bound), opts).expect("emit_declarative_plan");
        let pair = emit_rewrite_pair(&model, Some(&bound), opts).expect("emit_rewrite_pair");

        // Verify serialized JSON structure of chained Eliminate nodes in both `plan` and `pair.after`.
        for doc in [&plan, &pair.after] {
            let val = serde_json::to_value(doc).expect("serialize plan JSON");
            let nodes = val["nodes"].as_array().expect("nodes array");
            let elim_nodes: Vec<&serde_json::Value> = nodes
                .iter()
                .filter(|n| n["op"] == "Eliminate" || n["kind"] == "Eliminate")
                .collect();
            assert_eq!(
                elim_nodes.len(),
                2,
                "expected 2 Eliminate nodes in plan: {val}"
            );
            let s0_sup = elim_nodes[0]["var_supports"]
                .as_array()
                .expect("s0 var_supports");
            let s0_kept = usize::try_from(elim_nodes[0]["kept_dim"].as_u64().expect("s0 kept_dim"))
                .expect("s0 kept_dim fits usize");
            let s1_sup = elim_nodes[1]["var_supports"]
                .as_array()
                .expect("s1 var_supports");
            assert_eq!(s1_sup.as_slice(), &s0_sup[..s0_kept]);
        }
    }

    #[test]
    fn multi_stage_conjugate_plus_helmert_zero_mean_preserves_coordinate_supports() {
        let src = r"
model conj_hzm[T = 6, N](home_idx: index[T][N], y: int[N], k_obs: int) {
    intercept ~ normal(2.0, 1.0)
    rate: positive ~ gamma(2.0, 1.0)
    observe k_obs ~ poisson(rate)
    sd_att: positive ~ half_normal(2.0)
    atts_star: real[T] ~ normal(0.0, sd_att)
    atts = atts_star - mean(atts_star)
    plate i in N {
        observe y[i] ~ poisson_log(intercept + atts[home_idx[i]])
    }
}
";
        let reg = ModuleRegistry::new();
        let model = compile_source(src, &reg, Some("conj_hzm")).expect("compile conj_hzm");
        let bound = BoundData::new()
            .with_dim("T", 6)
            .with_dim("N", 6)
            .with_indices("home_idx", &[0, 1, 2, 3, 4, 5])
            .with_ints("y", vec![8, 5, 11, 7, 9, 6])
            .with_ints("k_obs", vec![4]);
        let opts = PlanEmitOptions::default();

        let analyzed = analyze_plan(&model, Some(&bound), opts).expect("analyze_plan");
        assert_eq!(analyzed.compiled.conjugate_eliminations.len(), 1);
        assert_eq!(analyzed.compiled.helmert_zero_means.len(), 1);
        assert_eq!(analyzed.elim_stages.len(), 2);
        let stage0 = &analyzed.elim_stages[0];
        let stage1 = &analyzed.elim_stages[1];
        assert_eq!(stage0.var_supports.len(), 9); // intercept(1) + rate(1) + sd_att(1) + atts_star(6)
        assert_eq!(stage0.kept_dim, 8);
        assert_eq!(stage1.var_supports.len(), 8);
        assert_eq!(stage1.kept_dim, 7);
        assert_eq!(
            stage1.var_supports.as_slice(),
            &stage0.var_supports[..stage0.kept_dim],
            "chained Conjugate + HelmertZeroMean MUST NOT permute surviving coordinate supports"
        );
        let _plan =
            emit_declarative_plan(&model, Some(&bound), opts).expect("emit_declarative_plan");
        let _pair = emit_rewrite_pair(&model, Some(&bound), opts).expect("emit_rewrite_pair");
    }

    #[test]
    fn pass5_circulant_gp_emits_declarative_plan_and_contract_json() {
        let src = r"
model lgcp_plan_json[N](x: real[N], y: int[N]) {
    beta0 ~ normal(0, 2)
    K = rbf(x, 0.8, 0.25) + diag(1e-6, N)
    f: real[N] ~ mv_normal(zeros(N), K)
    plate i in N {
        observe y[i] ~ poisson_log(beta0 + f[i])
    }
}
";
        let d = 32usize;
        #[allow(clippy::cast_precision_loss)]
        let xs: Vec<f64> = (0..d).map(|i| (i as f64) / ((d - 1) as f64)).collect();
        let ys = vec![2i64; d];
        let reg = ModuleRegistry::new();
        let model = compile_source(src, &reg, Some("lgcp_plan_json")).expect("compile");
        let bound = BoundData::new()
            .with_dim("N", d)
            .with_reals("x", xs)
            .with_ints("y", ys);
        let opts = PlanEmitOptions::default();

        let analyzed = analyze_plan(&model, Some(&bound), opts).expect("analyze_plan");
        assert_eq!(analyzed.compiled.circulant_gp_rewrites.len(), 1);
        let embed_m = analyzed.compiled.circulant_gp_rewrites[0].embed_m1;
        assert!(embed_m >= 64 && embed_m.is_power_of_two());
        let expected_reduced = embed_m + 1;

        let plan =
            emit_declarative_plan(&model, Some(&bound), opts).expect("emit_declarative_plan");
        assert_eq!(plan.schedule.original_dim, 33);
        assert_eq!(plan.schedule.reduced_dim, expected_reduced);
        assert_eq!(plan.schedule.original_constrained_dim, 33);
        assert_eq!(plan.schedule.reduced_constrained_dim, expected_reduced);
        assert_eq!(plan.schedule.certificates_verified, 1);
        assert_eq!(plan.schedule.compiler_cert_replay, "PASSED");
        assert!(
            plan.schedule
                .rewrite_witnesses
                .iter()
                .any(|w| w.pass == 5 && w.rule == numenomics_cert::RULE_CIRCULANT_GP_WHITEN),
            "expected pass5.circulant_gp_whiten witness in plan JSON"
        );
        let json = serde_json::to_value(&plan).expect("serialize plan JSON");
        assert_eq!(json["nodes"][0]["dim"], serde_json::json!(expected_reduced));

        let contract =
            emit_contract_program(&model, Some(&bound), opts).expect("emit_contract_program");
        assert_eq!(contract.arena_size, 2 * expected_reduced);
    }
}

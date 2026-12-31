//! Offline declarative `inference-plan/v3`, `contract-program/v3`, and `check-rewrite`
//! emitter for `.num` models (`--plan-json` / `numenomics plan`).
//!
//! **Zero runtime overhead**: never invoked on the MCMC sampling hot path; compiles the
//! model, replays certificates, audits `#361` normalization provenance, and emits strict
//! JSON directly accepted by `Numenomics/pudding`'s Lean 4 `plan_validator`.

use numenomics_cert::{
    CONTRACT_PROGRAM_V3_SCHEMA, ContractProgram, ContractStmt, DeclarativeInferencePlan,
    INFERENCE_PLAN_V3_SCHEMA, PINNED_PUDDING_COMMIT, PlanBasinMode, PlanElimPass, PlanFitScheme,
    PlanNode, PlanNormTag, PlanRewriteWitness, PlanSamplerKernel, PlanScheduleMetadata,
    PlanVarSupport, RewritePlanPair, TransportFamily,
};
use numenomics_core::oracle::NormalizationProvenance;
use numenomics_lower::{InferenceMode, replay_plan_certificates};
use numenomics_model::{Atom, ExprId, ExprKind, Model, Size, Support, VarDecl, VarId};
use numenomics_passes::{
    BoundData, CompileOptions, CompiledPlan, audit_normalization_provenance,
    audit_normalization_provenance_with_data, compile_plan,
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
    /// Target inference engine (`Cascade` emits frozen transports; `Nuts` samples directly).
    pub mode: InferenceMode,
    /// Optional explicit sampler kernel override.
    pub kernel: Option<PlanSamplerKernel>,
}

impl Default for PlanEmitOptions {
    fn default() -> Self {
        Self {
            optimize: 6,
            n_chains: 4,
            mode: InferenceMode::Cascade,
            kernel: None,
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
    orig_dim: usize,
    reduced_dim: usize,
    elim_stages: Vec<ElimStage>,
    has_uneliminated_discrete: bool,
    witnesses: Vec<PlanRewriteWitness>,
    transport_family: Option<TransportFamily>,
    kernel: PlanSamplerKernel,
}

fn resolve_var_coord_len(
    model: &Model,
    var: &VarDecl,
    dim_sizes: &BTreeMap<String, usize>,
) -> Result<usize, String> {
    let mut prod = 1usize;
    for &did in &var.ty.dims {
        let dim = model
            .dim(did)
            .ok_or_else(|| format!("unknown dimension id {did:?} on parameter `{}`", var.name))?;
        let len = match &dim.size {
            Size::Static(n) => *n,
            Size::Dynamic(name) => *dim_sizes.get(name).ok_or_else(|| {
                format!(
                    "parameter `{}` depends on dynamic dimension `{name}`; pass `--data <data.json>` to emit a concrete inference-plan/v3 document",
                    var.name
                )
            })?,
        };
        prod = prod
            .checked_mul(len)
            .ok_or_else(|| format!("dimension overflow on parameter `{}`", var.name))?;
    }
    Ok(prod)
}

fn map_support_kind(support: &Support) -> PlanVarSupport {
    match support {
        Support::Real => PlanVarSupport::Real,
        Support::Finite(_) => PlanVarSupport::Discrete,
        Support::Lower(_)
        | Support::Upper(_)
        | Support::Interval(_, _)
        | Support::Ordered(_)
        | Support::Simplex(_)
        | Support::ZeroSum(_)
        | Support::CholCorr(_)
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

fn build_elim_stage(
    model: &Model,
    active_vars: &[&VarDecl],
    elim_set: &BTreeSet<VarId>,
    pass: PlanElimPass,
    dim_sizes: &BTreeMap<String, usize>,
) -> Result<Option<(ElimStage, Vec<VarId>)>, String> {
    let mut kept_vars: Vec<&VarDecl> = Vec::new();
    let mut elim_vars: Vec<&VarDecl> = Vec::new();
    for &v in active_vars {
        if elim_set.contains(&v.id) {
            elim_vars.push(v);
        } else {
            kept_vars.push(v);
        }
    }
    if elim_vars.is_empty() || kept_vars.is_empty() {
        return Ok(None);
    }

    // Order coordinates as [kept_prefix..., eliminated_suffix...] to match `Core.lean`.
    let mut ordered_vars: Vec<&VarDecl> = Vec::with_capacity(active_vars.len());
    ordered_vars.extend(kept_vars.iter().copied());
    ordered_vars.extend(elim_vars.iter().copied());

    let mut coord_ranges: BTreeMap<VarId, (usize, usize)> = BTreeMap::new();
    let mut var_supports: Vec<PlanVarSupport> = Vec::new();
    let mut kept_dim = 0usize;
    for (idx, v) in ordered_vars.iter().enumerate() {
        let len = resolve_var_coord_len(model, v, dim_sizes)?;
        let start = var_supports.len();
        let sup = map_support_kind(&v.ty.support);
        for _ in 0..len {
            var_supports.push(sup);
        }
        coord_ranges.insert(v.id, (start, len));
        if idx < kept_vars.len() {
            kept_dim += len;
        }
    }
    let total_dim = var_supports.len();
    if kept_dim == 0 || kept_dim >= total_dim {
        return Ok(None);
    }

    // Build exact per-coordinate `support_deps` from `v.ty.support.bound_exprs()`.
    let mut support_deps: Vec<Vec<usize>> = Vec::with_capacity(total_dim);
    for v in &ordered_vars {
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

    let kept_ids = kept_vars.into_iter().map(|v| v.id).collect();
    Ok(Some((
        ElimStage {
            pass,
            kept_dim,
            var_supports,
            support_deps,
        },
        kept_ids,
    )))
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

#[allow(clippy::too_many_lines)]
fn analyze_plan(
    model: &Model,
    bound: Option<&BoundData>,
    opts: PlanEmitOptions,
) -> Result<AnalyzedPlan, String> {
    if opts.n_chains == 0 {
        return Err("`--chains` must be >= 1 for inference-plan/v3".to_owned());
    }
    if opts.optimize > 7 {
        return Err(format!(
            "`--optimize` must be in 0..=7, got {}",
            opts.optimize
        ));
    }

    let compiled = compile_plan(
        model,
        CompileOptions {
            optimize: opts.optimize,
            certified: true,
            ..CompileOptions::default()
        },
    )
    .map_err(|e| e.to_string())?;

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

    let mut orig_dim = 0usize;
    for v in &compiled.pre_density.state_vars {
        orig_dim = orig_dim
            .checked_add(resolve_var_coord_len(model, v, dim_sizes)?)
            .ok_or_else(|| "parameter dimension sum overflow".to_owned())?;
    }
    if orig_dim == 0 {
        return Err(format!(
            "model `{}` has 0 latent parameters; inference-plan/v3 requires dim >= 1",
            model.name
        ));
    }

    let mut active_vars: Vec<&VarDecl> = compiled.pre_density.state_vars.iter().collect();
    let mut elim_stages = Vec::new();

    // Stage 1: Pass 3 discrete HMM elimination(s), if any.
    if !compiled.hmm_marginals.is_empty() {
        let hmm_ids: BTreeSet<VarId> = compiled
            .hmm_marginals
            .iter()
            .map(|h| h.discrete_var)
            .collect();
        if let Some((stage, kept_ids)) =
            build_elim_stage(model, &active_vars, &hmm_ids, PlanElimPass::Hmm, dim_sizes)?
        {
            elim_stages.push(stage);
            let kept_set: BTreeSet<VarId> = kept_ids.into_iter().collect();
            active_vars.retain(|v| kept_set.contains(&v.id));
        }
    }

    // Stage 2: Pass 4 continuous Gaussian elimination(s), grouped by Lean `ElimPass` tag.
    let dense_gp_ids: BTreeSet<VarId> = compiled
        .dense_gp_eliminations
        .iter()
        .map(|g| g.eliminated_var)
        .collect();
    if let Some((stage, kept_ids)) = build_elim_stage(
        model,
        &active_vars,
        &dense_gp_ids,
        PlanElimPass::DenseGp,
        dim_sizes,
    )? {
        elim_stages.push(stage);
        let kept_set: BTreeSet<VarId> = kept_ids.into_iter().collect();
        active_vars.retain(|v| kept_set.contains(&v.id));
    }

    let schur_ids: BTreeSet<VarId> = compiled
        .dynamic_block_eliminations
        .iter()
        .flat_map(|db| db.vars.iter().map(|v| v.var_id))
        .collect();
    if let Some((stage, kept_ids)) = build_elim_stage(
        model,
        &active_vars,
        &schur_ids,
        PlanElimPass::Schur,
        dim_sizes,
    )? {
        elim_stages.push(stage);
        let kept_set: BTreeSet<VarId> = kept_ids.into_iter().collect();
        active_vars.retain(|v| kept_set.contains(&v.id));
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
    if let Some((stage, kept_ids)) = build_elim_stage(
        model,
        &active_vars,
        &logquad_ids,
        PlanElimPass::LogQuad,
        dim_sizes,
    )? {
        elim_stages.push(stage);
        let kept_set: BTreeSet<VarId> = kept_ids.into_iter().collect();
        active_vars.retain(|v| kept_set.contains(&v.id));
    }

    let reduced_dim = elim_stages.last().map_or(orig_dim, |s| s.kept_dim);
    let has_uneliminated_discrete = active_vars
        .iter()
        .any(|v| matches!(v.ty.support, Support::Finite(_)));

    let transport_family = if opts.mode == InferenceMode::Cascade && !has_uneliminated_discrete {
        Some(if !compiled.non_centerings.is_empty() || reduced_dim >= 3 {
            TransportFamily::GroupWhitening
        } else {
            TransportFamily::AffineWhitening
        })
    } else {
        None
    };

    let kernel = opts.kernel.unwrap_or(PlanSamplerKernel::AdaptiveWalnuts);

    Ok(AnalyzedPlan {
        compiled,
        provenance,
        norm_tag,
        orig_dim,
        reduced_dim,
        elim_stages,
        has_uneliminated_discrete,
        witnesses,
        transport_family,
        kernel,
    })
}

fn build_schedule_metadata(
    analyzed: &AnalyzedPlan,
    opts: PlanEmitOptions,
    eliminated: bool,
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
            "NormalizationProvenance::Exact certified by audit_normalization_provenance (#361): BridgeLogZ(ExactNorm) unlocked for AbsoluteEvidence".to_owned(),
        ),
        PlanNormTag::UpToConstant => proved.push(
            "NormalizationProvenance non-exact (#361): fail-closed to UpToConstant (RelativeLogZ only; AbsoluteEvidence rejected)".to_owned(),
        ),
    }
    if analyzed.transport_family.is_some() {
        proved.push(
            "Frozen transport pullback preserves total mass with log_det=true (NumenomicsPlan.checkPlan_sound)".to_owned(),
        );
    }
    if !eliminated {
        proved.push(
            "BasinEvidence(mode=One, fit_scheme=PilotFrozen) satisfies E-value soundness on un-eliminated target (NumenomicsPlan.checkPlan_basinEvidence_sound)".to_owned(),
        );
    }

    let assumed = vec![
        "Runtime density evaluator faithfully realizes the Level-1 ModelGraph and Pass 6 support bijector Jacobians".to_owned(),
        "Data values satisfy declared supports and IEEE-754 finiteness holds along sampling trajectories".to_owned(),
        "PilotFrozen discipline discards pilot warmup draws prior to frozen production sampling".to_owned(),
    ];

    let claimed_by_optimizer = vec![
        "schedule metadata block (uninterpreted by plan_validator check-plan; validated structurally via check-contract / check-trace)".to_owned(),
        format!(
            "Zero runtime overhead: emitted offline without running MCMC (engine={}, optimize={}, chains={})",
            opts.mode.as_str(),
            opts.optimize,
            opts.n_chains
        ),
        "IEEE-754 floating-point rounding, SIMD/codegen parity, and finite-sample MCMC mixing quality".to_owned(),
    ];

    PlanScheduleMetadata {
        status: "ACCEPTED".to_owned(),
        pudding_commit: PINNED_PUDDING_COMMIT.to_owned(),
        model: analyzed.compiled.model.name.clone(),
        model_hash: analyzed.compiled.model_hash.to_hex(),
        optimize: opts.optimize,
        engine: opts.mode.as_str().to_owned(),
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

/// Emits a strict `inference-plan/v3` JSON document directly validated by
/// `plan_validator check-plan`, without executing MCMC.
///
/// # Errors
/// Returns an error if model compilation, certificate replay, or dynamic dimension resolution fails.
pub fn emit_declarative_plan(
    model: &Model,
    bound: Option<&BoundData>,
    opts: PlanEmitOptions,
) -> Result<DeclarativeInferencePlan, String> {
    let analyzed = analyze_plan(model, bound, opts)?;
    let mut nodes: Vec<PlanNode> = Vec::new();
    nodes.push(PlanNode::Target {
        name: analyzed.compiled.model.name.clone(),
        dim: analyzed.orig_dim,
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
    let eliminated = !analyzed.elim_stages.is_empty();

    if let Some(family) = analyzed.transport_family {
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
        cur_measure = pb_idx;
    }

    let sample_idx = nodes.len();
    nodes.push(PlanNode::Sample {
        measure: cur_measure,
        n_chains: opts.n_chains,
        kernel: analyzed.kernel,
    });

    let bridge_idx = nodes.len();
    nodes.push(PlanNode::BridgeLogZ {
        measure: cur_measure,
        draws: sample_idx,
        norm: analyzed.norm_tag,
    });
    let mut outputs = vec![bridge_idx];

    // `Core.lean` rejects `BasinEvidence` after `Eliminate` (`DRIFT_D_BASIN_AFTER_ELIMINATE`).
    if !eliminated && !analyzed.has_uneliminated_discrete {
        let basin_idx = nodes.len();
        nodes.push(PlanNode::BasinEvidence {
            measure: cur_measure,
            draws: sample_idx,
            mode: PlanBasinMode::One,
            fit_scheme: PlanFitScheme::PilotFrozen,
        });
        outputs.push(basin_idx);
    }

    let schedule = build_schedule_metadata(&analyzed, opts, eliminated);
    Ok(DeclarativeInferencePlan {
        schema: INFERENCE_PLAN_V3_SCHEMA.to_owned(),
        nodes,
        outputs,
        schedule,
    })
}

/// Emits a strict `contract-program/v3` imperative freeze & arena lifecycle program
/// directly validated by `plan_validator check-contract`.
///
/// # Errors
/// Returns an error if model compilation, certificate replay, or dynamic dimension resolution fails.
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
        dim: analyzed.orig_dim,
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
    let eliminated = !analyzed.elim_stages.is_empty();

    if let Some(family) = analyzed.transport_family {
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
            measure: cur_measure,
            transport: "tr0".to_owned(),
            log_det: true,
        });
        cur_measure = String::from("m_pb");
    }

    let buf_len = analyzed.reduced_dim.max(1);
    let arena_size = buf_len * 2;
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

    stmts.push(ContractStmt::RunSample {
        out: "d0".to_owned(),
        measure: cur_measure.clone(),
        n_chains: opts.n_chains,
        kernel: analyzed.kernel,
        elide_interior_lp: analyzed.kernel == PlanSamplerKernel::Hmc,
        state_dependent_guard: false,
    });
    stmts.push(ContractStmt::RunBridgeLogZ {
        measure: cur_measure.clone(),
        draws: "d0".to_owned(),
        norm: analyzed.norm_tag,
    });
    if !eliminated && !analyzed.has_uneliminated_discrete {
        stmts.push(ContractStmt::RunBasinEvidence {
            measure: cur_measure,
            draws: "d0".to_owned(),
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

/// Emits a `{ "before": ..., "after": ... }` rewrite pair comparing the baseline
/// uneliminated/untransformed plan against the optimized plan, directly validated by
/// `plan_validator check-rewrite`.
///
/// # Errors
/// Returns an error if model compilation, certificate replay, or dynamic dimension resolution fails.
pub fn emit_rewrite_pair(
    model: &Model,
    bound: Option<&BoundData>,
    opts: PlanEmitOptions,
) -> Result<RewritePlanPair, String> {
    let analyzed = analyze_plan(model, bound, opts)?;
    let eliminated = !analyzed.elim_stages.is_empty();
    let after = emit_declarative_plan(model, bound, opts)?;

    let mut before_nodes = vec![
        PlanNode::Target {
            name: analyzed.compiled.model.name.clone(),
            dim: analyzed.orig_dim,
            norm: analyzed.norm_tag,
        },
        PlanNode::Sample {
            measure: 0,
            n_chains: opts.n_chains,
            kernel: analyzed.kernel,
        },
        PlanNode::BridgeLogZ {
            measure: 0,
            draws: 1,
            norm: analyzed.norm_tag,
        },
    ];
    let mut before_outputs = vec![2];
    if !eliminated && !analyzed.has_uneliminated_discrete {
        before_nodes.push(PlanNode::BasinEvidence {
            measure: 0,
            draws: 1,
            mode: PlanBasinMode::One,
            fit_scheme: PlanFitScheme::PilotFrozen,
        });
        before_outputs.push(3);
    }

    let mut before_schedule = after.schedule.clone();
    before_schedule.optimize = 0;
    before_schedule.reduced_dim = analyzed.orig_dim;
    before_schedule.certificates_verified = 0;
    before_schedule.rewrite_witnesses.clear();

    let before = DeclarativeInferencePlan {
        schema: INFERENCE_PLAN_V3_SCHEMA.to_owned(),
        nodes: before_nodes,
        outputs: before_outputs,
        schedule: before_schedule,
    };

    Ok(RewritePlanPair { before, after })
}

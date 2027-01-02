//! Shared `.num` compilation, error diagnostics, coordinate counting, decision extraction,
//! verification receipt construction, and Mermaid graph rendering.

use crate::audit::{
    normalize_explain_dim_header, replay_plan_certificates, try_count_reduced_coords,
    try_count_state_coords,
};
use crate::workflow::WorkflowError;
use crate::workflow::data::parse_bound_data;
use core::fmt::Write as _;
use numenomics_cert::{
    ProvenRewriteEntry, RewriteCertificate, UnverifiedEntry, VerificationReceipt,
};
use numenomics_model::{DecisionStatus, Model, Size, VarDecl, VarKind};
use numenomics_passes::{
    BoundData, CompileOptions, CompiledPlan, ReducedPosterior, compile_plan_for_data,
};
use numenomics_syntax::{CompileError, ModuleRegistry, compile_source, format_source};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, VecDeque};

/// Canonical JSON representation of a single compiler pass decision emitted by `explain`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanDecision {
    /// Compiler pass number (`0..=6`).
    pub pass: u8,
    /// Stable rule identifier (e.g. `"pass4.logquad_block_diag"`).
    pub rule: String,
    /// `"fired"`, `"refused"`, or `"skipped"`.
    pub status: &'static str,
    /// Human-readable reason / summary.
    pub reason: String,
    /// Optional predicted cost metric from the pass planner.
    pub predicted_cost: Option<f64>,
    /// 64-hex SHA-256 certificate digest when `status == "fired"` and a certificate was emitted.
    pub certificate_digest: Option<String>,
}

/// Compiled, certificate-verified, and data-bound PPL model ready for sampling or optimization.
#[derive(Debug)]
pub struct CompiledBinding {
    /// Canonically formatted `.num` source text.
    pub canonical_source: String,
    /// Compiled `ModelGraph` v2 IR.
    pub model: Model,
    /// Bound numeric/index data and concrete dimension sizes.
    pub bound: BoundData,
    /// Full 64-hex SHA-256 digest of the compiled model.
    pub model_hash: String,
    /// Normalized `explain()` header + body text.
    pub explain_text: String,
    /// Number of verified rewrite certificates replayed via `numenomics-cert`.
    pub certificates_verified: usize,
    /// Bound unconstrained reduced posterior ready for inference.
    pub posterior: ReducedPosterior,
}

/// Extracts `(stage, diagnostics)` JSON entries from a [`CompileError`], flattening any
/// structured Pass-0 counterexample fields (e.g. `N30` lag-index witnesses) into each diagnostic.
#[must_use]
pub fn compile_error_diagnostics(err: &CompileError) -> (&'static str, Vec<Value>) {
    match err {
        CompileError::Parse(e) => (
            "parse",
            vec![json!({
                "kind": "ParseError",
                "message": e.to_string(),
            })],
        ),
        CompileError::Lower(e) => (
            "lower",
            vec![json!({
                "kind": "LowerError",
                "message": e.to_string(),
            })],
        ),
        CompileError::Check(errs) => {
            let diags = errs
                .iter()
                .map(|e| {
                    let mut entry = json!({
                        "kind": e.kind.to_string(),
                        "span": e.span.to_string(),
                        "message": e.message,
                    });
                    if let (Some(cx_raw), Some(obj)) =
                        (&e.counterexample_json, entry.as_object_mut())
                        && let Ok(cx_val) = serde_json::from_str::<Value>(cx_raw)
                        && let Some(cx_obj) = cx_val.as_object()
                    {
                        for (k, v) in cx_obj {
                            if k != "status" {
                                obj.insert(k.clone(), v.clone());
                            }
                        }
                    }
                    entry
                })
                .collect();
            ("check", diags)
        }
    }
}

/// Formats a [`CompileError`] as the canonical `{ "ok": false, "stage": ..., "diagnostics": [...] }` JSON value.
#[must_use]
pub fn compile_error_json(err: &CompileError) -> Value {
    let (stage, diagnostics) = compile_error_diagnostics(err);
    json!({
        "ok": false,
        "stage": stage,
        "diagnostics": diagnostics,
    })
}

/// Formats a [`CompileError`] as a string preserving any leading diagnostic code (e.g. `N30: ...`).
#[must_use]
pub fn compile_error_message(err: &CompileError) -> String {
    let (_, diagnostics) = compile_error_diagnostics(err);
    match diagnostics.iter().find_map(|d| d["code"].as_str()) {
        Some(code) => format!("{code}: {err}"),
        None => err.to_string(),
    }
}

/// Builds the canonical `check` success summary JSON object for a compiled [`Model`].
#[must_use]
pub fn model_check_summary_json(model: &Model) -> Value {
    let hash = model.content_hash().to_hex();
    let param_count = model
        .vars
        .iter()
        .filter(|v| v.kind == VarKind::Param)
        .count();
    let data_count = model
        .vars
        .iter()
        .filter(|v| v.kind == VarKind::Data)
        .count();
    let det_count = model
        .vars
        .iter()
        .filter(|v| v.kind == VarKind::Deterministic)
        .count();
    let dim_names: Vec<&str> = model.dims.iter().map(|d| d.name.as_str()).collect();
    json!({
        "ok": true,
        "model": model.name,
        "module": model.module,
        "hash": hash,
        "model_hash": hash,
        "dims": dim_names,
        "data_vars": data_count,
        "params": param_count,
        "deterministics": det_count,
        "factors": model.factors.len(),
        "emits": model.emits.len(),
    })
}

/// Produces the normalized `explain()` text with accurate constrained and reduced dimension counts
/// for `bound.dim_sizes`.
#[must_use]
pub fn normalized_explain_text(plan: &CompiledPlan, bound: &BoundData) -> String {
    normalized_explain_text_for_dims(plan, &bound.dim_sizes)
}

/// Produces the normalized `explain()` text with accurate constrained and reduced dimension counts
/// for an arbitrary `dim_sizes` map.
#[must_use]
pub fn normalized_explain_text_for_dims(
    plan: &CompiledPlan,
    dim_sizes: &BTreeMap<String, usize>,
) -> String {
    let orig_dim = try_count_state_coords(&plan.pre_density.state_vars, &plan.model, dim_sizes);
    let reduced_dim = try_count_reduced_coords(plan, dim_sizes);
    normalize_explain_dim_header(&plan.explain(dim_sizes), orig_dim, reduced_dim)
}

fn fill_default_dynamic_dims(
    model: &Model,
    dim_sizes: &BTreeMap<String, usize>,
) -> BTreeMap<String, usize> {
    let mut filled = dim_sizes.clone();
    for d in &model.dims {
        if let Size::Dynamic(dyn_name) = &d.size {
            let val = dim_sizes
                .get(dyn_name)
                .or_else(|| dim_sizes.get(&d.name))
                .copied()
                .unwrap_or(1);
            filled.entry(dyn_name.clone()).or_insert(val);
            filled.entry(d.name.clone()).or_insert(val);
        }
    }
    filled
}

/// Counts total constrained coordinates across `vars` using checked arithmetic, defaulting unbound
/// dynamic dimensions to `1`.
///
/// # Errors
/// Returns an error string if coordinate multiplication or addition overflows `usize`.
pub fn checked_count_state_coords(
    vars: &[VarDecl],
    model: &Model,
    dim_sizes: &BTreeMap<String, usize>,
) -> Result<usize, String> {
    let filled = fill_default_dynamic_dims(model, dim_sizes);
    try_count_state_coords(vars, model, &filled)
        .ok_or_else(|| "parameter coordinate count overflow".to_owned())
}

/// Counts the exact unconstrained sampling dimension of `plan` (accounting for structured
/// bijectors) using checked arithmetic, defaulting unbound dynamic dimensions to `1`.
///
/// # Errors
/// Returns an error string if coordinate multiplication or addition overflows `usize`.
pub fn checked_count_sampling_coords(
    plan: &CompiledPlan,
    dim_sizes: &BTreeMap<String, usize>,
) -> Result<usize, String> {
    let filled = fill_default_dynamic_dims(&plan.model, dim_sizes);
    try_count_reduced_coords(plan, &filled)
        .ok_or_else(|| "sampling coordinate count overflow".to_owned())
}

/// Collects every compiler pass decision on `plan` together with the matching 64-hex certificate
/// digest for every fired certified rewrite.
#[must_use]
pub fn collect_plan_decisions(plan: &CompiledPlan) -> Vec<PlanDecision> {
    let mut cert_digests: BTreeMap<(u8, String), VecDeque<String>> = BTreeMap::new();
    for step in plan.certificate_steps() {
        cert_digests
            .entry((step.pass, step.certificate.rule_id.clone()))
            .or_default()
            .push_back(step.certificate.digest.to_hex());
    }
    plan.decisions
        .iter()
        .map(|d| {
            let status = match d.status {
                DecisionStatus::Fired => "fired",
                DecisionStatus::Refused => "refused",
                DecisionStatus::Skipped => "skipped",
            };
            let rule = d.rule.to_string();
            let certificate_digest = if d.status == DecisionStatus::Fired {
                cert_digests
                    .get_mut(&(d.pass, rule.clone()))
                    .and_then(VecDeque::pop_front)
            } else {
                None
            };
            PlanDecision {
                pass: d.pass,
                rule,
                status,
                reason: d.reason.clone(),
                predicted_cost: d.predicted_cost,
                certificate_digest,
            }
        })
        .collect()
}

/// Returns up to the first 8 characters of a hex digest for compact display labels.
#[must_use]
pub fn short_hex(hex: &str) -> &str {
    if hex.len() > 8 { &hex[..8] } else { hex }
}

fn escape_mermaid_label(raw: &str) -> String {
    raw.replace('"', "'").replace(['\n', '\r'], " ")
}

fn push_mermaid_cert_node(
    out: &mut String,
    prev: &str,
    id: &str,
    title: &str,
    cert: &RewriteCertificate,
) -> String {
    let safe_title = escape_mermaid_label(title);
    let safe_theorem = escape_mermaid_label(&cert.theorem);
    let digest_hex = cert.digest.to_hex();
    let digest = short_hex(&digest_hex);
    let _ = writeln!(
        out,
        "  {id}[\"{safe_title}<br/>{safe_theorem} ({digest})\"]"
    );
    let _ = writeln!(out, "  {prev} --> {id}");
    id.to_owned()
}

#[allow(clippy::too_many_lines)]
fn render_plan_mermaid_body(plan: &CompiledPlan, out: &mut String) -> String {
    let mut prev = String::from("Model");
    let mut step = 0usize;
    let mut push = |prefix: &str, title: String, cert: &RewriteCertificate| {
        step += 1;
        prev = push_mermaid_cert_node(out, &prev, &format!("{prefix}_{step}"), &title, cert);
    };

    for fp in &plan.fp_stabilizations {
        push(
            "P1",
            format!("Pass 1: FP Stabilize {} expr(s)", fp.sites_rewritten),
            &fp.certificate,
        );
    }
    for hmm in &plan.hmm_marginals {
        push(
            "P3",
            format!("Pass 3: HMM Forward {}", hmm.discrete_name),
            &hmm.certificate,
        );
    }
    for elim in &plan.eliminations {
        push(
            "P4",
            format!("Pass 4: LogQuad 1D {}", elim.eliminated_name),
            &elim.certificate,
        );
    }
    for elim in &plan.multi_obs_eliminations {
        push(
            "P4MO",
            format!(
                "Pass 4: LogQuad MultiObs({}) {}",
                elim.obs_factors.len(),
                elim.eliminated_name
            ),
            &elim.certificate,
        );
    }
    for mv in &plan.mv_eliminations {
        push(
            "P4MV",
            format!(
                "Pass 4: BlockDiag({}) {}",
                mv.feature_dim_name, mv.eliminated_name
            ),
            &mv.certificate,
        );
    }
    for nc_mv in &plan.nc_mv_eliminations {
        let names = nc_mv
            .terms
            .iter()
            .map(|t| t.eliminated_name.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        push(
            "P4NCMV",
            format!(
                "Pass 4: NonCentered BlockDiag({}) [{names}]",
                nc_mv.terms.len()
            ),
            &nc_mv.certificate,
        );
    }
    for nc_2d in &plan.nc_2d_eliminations {
        push(
            "P4NC2D",
            format!(
                "Pass 4: NonCentered2D BlockDiag({}) {}",
                nc_2d.feature_dim_name, nc_2d.eliminated_name
            ),
            &nc_2d.certificate,
        );
    }
    for gp in &plan.dense_gp_eliminations {
        push(
            "P4GP",
            format!("Pass 4: DenseGP {}", gp.eliminated_name),
            &gp.certificate,
        );
    }
    for kgp in &plan.kronecker_gp_eliminations {
        let target = kgp
            .eliminated_name
            .as_deref()
            .unwrap_or(kgp.obs_var_name.as_str());
        push(
            "P4KGP",
            format!("Pass 4: KroneckerGP {target}"),
            &kgp.certificate,
        );
    }
    for db in &plan.dynamic_block_eliminations {
        let names = db
            .vars
            .iter()
            .map(|v| v.name.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        push(
            "P4DB",
            format!("Pass 4: DynamicBlock [{names}]"),
            &db.certificate,
        );
    }
    for conj in &plan.conjugate_eliminations {
        push(
            "P4CONJ",
            format!("Pass 4: Conjugate {}", conj.eliminated_name),
            &conj.certificate,
        );
    }
    for cg in &plan.circulant_gp_rewrites {
        push(
            "P5CGP",
            format!("Pass 5: CirculantGP {}", cg.gp_name),
            &cg.certificate,
        );
    }
    for qr in &plan.thin_qr_rewrites {
        push(
            "P5QR",
            format!("Pass 5: ThinQR {}", qr.beta_name),
            &qr.certificate,
        );
    }
    for hc in &plan.helmert_collapses {
        push(
            "P5HC",
            format!(
                "Pass 5: HelmertCollapse {}+{}",
                hc.intercept_name, hc.group_name
            ),
            &hc.certificate,
        );
    }
    for hz in &plan.helmert_zero_means {
        push(
            "P5HZM",
            format!("Pass 5: HelmertZeroMean {}", hz.group_name),
            &hz.certificate,
        );
    }
    for pc in &plan.partial_centerings {
        push(
            "P5PC",
            format!("Pass 5: PartialCenter {}", pc.centered_name),
            &pc.certificate,
        );
    }
    for nc in &plan.non_centerings {
        push(
            "P5",
            format!("Pass 5: NonCenter {}", nc.centered_name),
            &nc.certificate,
        );
    }
    if !plan.bijectors.is_empty() {
        step += 1;
        let id = format!("P6_{step}");
        let _ = writeln!(
            out,
            "  {id}[\"Pass 6: Bijectors ({} transforms)\"]",
            plan.bijectors.len()
        );
        let _ = writeln!(out, "  {prev} --> {id}");
        prev = id;
    }
    prev
}

/// Renders a full Mermaid `flowchart LR` rewrite graph for `plan` (including the final
/// `Reconstruction Kernel K(q, seed)` node, with symbolic fallback when dims are unbound).
#[must_use]
pub fn plan_to_mermaid(plan: &CompiledPlan, dim_sizes: &BTreeMap<String, usize>) -> String {
    let orig_dim = try_count_state_coords(&plan.pre_density.state_vars, &plan.model, dim_sizes);
    let reduced_dim = try_count_reduced_coords(plan, dim_sizes);

    let mut out = String::from("flowchart LR\n");
    let model_label = escape_mermaid_label(&plan.model.name);
    let orig_coords = orig_dim.map_or_else(|| "symbolic".to_owned(), |n| n.to_string());
    let _ = writeln!(out, "  Model[\"{model_label} ({orig_coords} coords)\"]");

    let prev = render_plan_mermaid_body(plan, &mut out);

    let reduced_coords = reduced_dim.map_or_else(|| "symbolic".to_owned(), |n| n.to_string());
    let _ = writeln!(
        out,
        "  Reduced[\"ReducedPosterior ({reduced_coords} coords)\"]"
    );
    let _ = writeln!(out, "  Recon[\"Reconstruction Kernel K(q, seed)\"]");
    let _ = writeln!(out, "  {prev} --> Reduced");
    let _ = writeln!(out, "  Reduced --> Recon");
    out
}

/// Renders a compact Mermaid `flowchart LR` rewrite graph for concrete `(orig_dim, reduced_dim)`
/// counts (used by browser Playground explain views).
#[must_use]
pub fn plan_to_mermaid_compact(plan: &CompiledPlan, orig_dim: usize, reduced_dim: usize) -> String {
    let mut out = String::from("flowchart LR\n");
    let model_label = escape_mermaid_label(&plan.model.name);
    let _ = writeln!(out, "  Model[\"{model_label} ({orig_dim} coords)\"]");

    let prev = render_plan_mermaid_body(plan, &mut out);

    let _ = writeln!(
        out,
        "  Reduced[\"ReducedPosterior ({orig_dim} -> {reduced_dim} coords)\"]"
    );
    let _ = writeln!(out, "  {prev} --> Reduced");
    out
}

/// Replays all rewrite certificates emitted by `plan` and returns them as [`ProvenRewriteEntry`]
/// records suitable for [`build_verification_receipt`].
///
/// # Errors
/// Returns an error string if any certificate fails verification.
pub fn verify_plan_proven_entries(plan: &CompiledPlan) -> Result<Vec<ProvenRewriteEntry>, String> {
    let steps = plan
        .replay_certificates()
        .map_err(|e| format!("certificate verification failed: {e}"))?;
    Ok(steps
        .into_iter()
        .map(|step| ProvenRewriteEntry {
            rule: step.certificate.rule_id.clone(),
            theorem: step.certificate.theorem.clone(),
            cert_digest: step.certificate.digest.to_hex(),
            pre_hash: step.certificate.pre_density_hash.to_hex(),
            post_hash: step.certificate.post_density_hash.to_hex(),
        })
        .collect())
}

/// Builds a [`VerificationReceipt`] from proven certificate entries and any Pass-6 bijector note.
#[must_use]
pub fn build_verification_receipt(
    model_name: &str,
    model_hash: &str,
    proven: Vec<ProvenRewriteEntry>,
    plan: &CompiledPlan,
) -> VerificationReceipt {
    let mut unverified = Vec::new();
    if !plan.bijectors.is_empty() {
        unverified.push(UnverifiedEntry {
            pass: 6,
            rule: "bijectors.apply".to_owned(),
            reason: format!(
                "{} constrained-to-unconstrained transforms",
                plan.bijectors.len()
            ),
        });
    }
    VerificationReceipt::new(model_name, model_hash, proven, Vec::new(), unverified, true)
}

/// Formats, compiles, binds data, runs Passes 0–6, replays all rewrite certificates, and binds a
/// [`ReducedPosterior`] in one canonical step.
///
/// # Errors
/// Returns [`WorkflowError::InvalidInput`] on format, compile, data binding, or posterior-bind
/// errors, and [`WorkflowError::Runtime`] on pass-compilation or certificate-replay errors.
pub fn compile_and_bind(
    source: &str,
    data_json: &str,
    model: Option<&str>,
    compile_opts: CompileOptions,
) -> Result<CompiledBinding, WorkflowError> {
    let canonical_source =
        format_source(source).map_err(|e| WorkflowError::invalid(e.to_string()))?;
    let compiled = compile_source(&canonical_source, &ModuleRegistry::new(), model)
        .map_err(|e| WorkflowError::invalid(e.to_string()))?;
    let bound = parse_bound_data(data_json, &compiled).map_err(WorkflowError::invalid)?;
    let plan = compile_plan_for_data(&compiled, compile_opts, Some(&bound))
        .map_err(|e| WorkflowError::runtime(e.to_string()))?;
    let (certs, _) = replay_plan_certificates(&plan).map_err(WorkflowError::runtime)?;
    let explain_text = normalized_explain_text(&plan, &bound);
    let model_hash = plan.model_hash.to_hex();
    let posterior = ReducedPosterior::bind(plan, &bound).map_err(WorkflowError::invalid)?;
    Ok(CompiledBinding {
        canonical_source,
        model: compiled,
        bound,
        model_hash,
        explain_text,
        certificates_verified: certs.len(),
        posterior,
    })
}

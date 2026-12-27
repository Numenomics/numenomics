//! Stage-0 structural compiler: exact, factorization-preserving elimination.
//!
//! [`compile`] runs a fixed sequence of exact graph-to-graph passes, each recorded with an
//! exact conditional restorer so that [`BackSampler`] maps reduced draws back to the full
//! original parameter vector:
//!
//! 1. **Constant-basis hoisting** — `G = A^T A`, `A^T y`, ... for data-only designs.
//! - **Cell aggregation** — structurally identical trial factors share one weighted
//!   factor (`planner/cell_agg.rs`); coordinates unchanged.
//! 2. **Domain-wall charts** — `ndt_i = min_j rt_ij * sigmoid(h_i)` with exact log-det.
//! 3. **Finite-discrete contraction** — log-domain sum-product + backward sampling.
//! 4. **Ordered cutpoint prefix integration** — empty interior categories (Astra A3).
//! 5. **Log-quadratic block elimination** — Gaussian / Girsanov-Wiener Schur collapse,
//!    refusing any elimination whose fill-in would couple distinct plate instances.
//!
//! Every threshold is a user price ([`PlannerConfig::memory_budget_bytes`]) or a structural
//! fact; there are no tuning constants.

pub mod cell_agg;
pub mod charts;
pub mod discrete;
pub mod gaussian;
pub mod gp_marginal;
pub mod ordinal;
pub mod walls;

use serde::{Deserialize, Serialize};

use crate::error::{IrError, IrResult};
use crate::graph::Expr;
use crate::graph::SlotSource;
use crate::graph::{FactorGraph, FactorKind, Plate};
use crate::schema::{SupportConstraint, VarType};
use numenomics_core::rng::Substream;

pub use walls::{BarrierMeta, ChartStatus, SingularBehaviour, WallChart};

/// Planner configuration: user prices only.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlannerConfig {
    /// Memory price `M_mem` bounding dense blocks (`8 d^2` bytes) and discrete joint tables.
    pub memory_budget_bytes: usize,
    /// Apply exact support charts at Wiener walls.
    pub apply_wall_charts: bool,
    /// Hoist constant-basis sufficient statistics.
    pub hoist_sufficient_statistics: bool,
    /// Contract finite discrete blocks.
    pub contract_discrete: bool,
    /// Integrate interior cutpoints of empty ordinal categories.
    pub integrate_cutpoints: bool,
    /// Eliminate log-quadratic latent blocks.
    pub eliminate_gaussian: bool,
    /// Chebyshev degree per panel for cutpoint prefix integrals (accuracy contract:
    /// spectral convergence; 24 reaches `f64` round-off for Gaussian priors on panels of
    /// half a prior scale).
    pub cutpoint_degree: usize,
    /// Point (in the pass input's unconstrained coordinates) at which conditional
    /// precisions are certified SPD; `None` uses the origin.
    pub reference_point: Option<Vec<f64>>,
}

impl Default for PlannerConfig {
    fn default() -> Self {
        Self {
            memory_budget_bytes: 256 << 20,
            apply_wall_charts: true,
            hoist_sufficient_statistics: true,
            contract_discrete: true,
            integrate_cutpoints: true,
            eliminate_gaussian: true,
            cutpoint_degree: 24,
            reference_point: None,
        }
    }
}

impl PlannerConfig {
    /// Largest dense eliminated block allowed by the memory price.
    #[must_use]
    pub fn max_dense_block(&self) -> usize {
        (self.memory_budget_bytes / 8).isqrt()
    }

    /// Largest discrete joint table allowed by the memory price.
    #[must_use]
    pub const fn discrete_state_budget(&self) -> usize {
        self.memory_budget_bytes / 8
    }
}

/// Category of a planner decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DecisionKind {
    /// Sufficient statistics hoisted.
    Hoisted,
    /// Block eliminated exactly.
    Eliminated,
    /// Elimination refused (reason in detail).
    Refused,
    /// Wall chart applied.
    WallChartApplied,
    /// Differentiable reparameterization chart applied.
    ChartApplied,
    /// Discrete block contracted.
    Contracted,
    /// Cutpoints integrated.
    PrefixIntegrated,
    /// Informational note.
    Info,
}

/// One auditable planner decision.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanDecision {
    /// Category.
    pub kind: DecisionKind,
    /// Subject (block / factor / coordinate names).
    pub subject: String,
    /// Explanation.
    pub detail: String,
}

impl PlanDecision {
    /// Constructor.
    #[must_use]
    pub fn new(kind: DecisionKind, subject: &str, detail: &str) -> Self {
        Self {
            kind,
            subject: subject.into(),
            detail: detail.into(),
        }
    }

    pub(crate) fn info(tag: &str, subject: &str, detail: &str) -> Self {
        Self::new(DecisionKind::Info, subject, &format!("{tag}: {detail}"))
    }
}

/// Exact conditional restoration rule of one pass.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Restorer {
    /// Draw an eliminated Gaussian block from the marginal factor's conditional.
    Gaussian {
        /// Marginal factor index in the pass output graph.
        factor: usize,
        /// Input-graph slots of the block (in elimination order).
        in_slots: Vec<usize>,
    },
    /// Draw a contracted discrete block.
    Discrete {
        /// Marginal factor index in the pass output graph.
        factor: usize,
        /// Input-graph discrete indices of the block.
        in_disc: Vec<usize>,
    },
    /// Draw integrated cutpoints.
    Ordinal {
        /// Marginal factor index in the pass output graph.
        factor: usize,
        /// Input-graph slots of the integrated cutpoints.
        in_slots: Vec<usize>,
    },
    /// Deterministic substitution (support charts): `in_slot = expr(output slots)`.
    Substitution {
        /// Input-graph slot.
        in_slot: usize,
        /// Expression over output-graph slots.
        expr: Expr,
    },
}

/// Coordinate bookkeeping of one pass.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PassRecord {
    /// Pass name.
    pub name: String,
    /// `(output slot, input slot)` for carried-over slots.
    pub slot_map: Vec<(usize, usize)>,
    /// `(output discrete index, input discrete index)` for carried-over discrete values.
    pub disc_map: Vec<(usize, usize)>,
    /// Restorers for eliminated variables.
    pub restorers: Vec<Restorer>,
}

impl PassRecord {
    pub(crate) fn identity(name: &str, g: &FactorGraph) -> Self {
        Self {
            name: name.into(),
            slot_map: (0..g.n_slots()).map(|s| (s, s)).collect(),
            disc_map: (0..g.n_discrete()).map(|d| (d, d)).collect(),
            restorers: vec![],
        }
    }

    pub(crate) fn from_skeleton(
        name: &str,
        sk: &Skeleton,
        input: &FactorGraph,
        restorers: Vec<Restorer>,
    ) -> Self {
        let slot_map = sk
            .slot_map
            .iter()
            .enumerate()
            .filter_map(|(i, o)| o.map(|o| (o, i)))
            .collect();
        let mut disc_map = Vec::new();
        for b in input.blocks() {
            if let Some(o_in) = b.disc_offset {
                for k in 0..b.con_dim {
                    if let Some(out_slot) = sk.slot_map[b.con_offset + k] {
                        let ob = &sk.graph.blocks()[sk.graph.block_of_slot(out_slot).0];
                        if let Some(o_out) = ob.disc_offset {
                            disc_map.push((o_out + out_slot - ob.con_offset, o_in + k));
                        }
                    }
                }
            }
        }
        Self {
            name: name.into(),
            slot_map,
            disc_map,
            restorers,
        }
    }
}

/// Output graph skeleton (blocks only) with the input-to-output slot map.
pub(crate) struct Skeleton {
    pub(crate) graph: FactorGraph,
    pub(crate) slot_map: Vec<Option<usize>>,
}

/// Rebuild the block structure of `input` without the dropped slots.
///
/// # Errors
/// Returns [`IrError::PlannerRefused`] for partial simplex blocks.
pub(crate) fn skeleton(input: &FactorGraph, drop: &dyn Fn(usize) -> bool) -> IrResult<Skeleton> {
    let mut graph = FactorGraph::new();
    let mut slot_map = vec![None; input.n_slots()];
    let names = input.slot_names();
    for b in input.blocks() {
        let kept: Vec<usize> = b.slots().filter(|&s| !drop(s)).collect();
        if kept.is_empty() {
            continue;
        }
        let partial = kept.len() != b.con_dim;
        if partial && matches!(b.ty, VarType::Constrained(SupportConstraint::Simplex)) {
            return Err(IrError::PlannerRefused(format!(
                "partial elimination of simplex `{}`",
                b.name
            )));
        }
        let shape = if partial {
            vec![kept.len()]
        } else {
            b.shape.clone()
        };
        let id = graph.add_block(b.name.clone(), b.ty.clone(), &shape, b.replicated)?;
        if partial || !b.labels.is_empty() {
            graph.set_labels(id, kept.iter().map(|&s| names[s].clone()).collect())?;
        }
        let off = graph.blocks()[id.0].con_offset;
        for (k, &s) in kept.iter().enumerate() {
            slot_map[s] = Some(off + k);
        }
    }
    Ok(Skeleton { graph, slot_map })
}

/// Copy the factors of `input` not listed in `consumed` into the skeleton.
pub(crate) fn copy_factors(
    input: &FactorGraph,
    sk: &mut Skeleton,
    consumed: &[bool],
) -> IrResult<()> {
    let map = sk.slot_map.clone();
    for (fi, f) in input.factors().iter().enumerate() {
        if consumed.get(fi).copied().unwrap_or(false) {
            continue;
        }
        let mut f = f.clone();
        f.remap_in_place(&|s| map[s])?;
        sk.graph.add_compiled_factor(f)?;
    }
    Ok(())
}

/// Dimension summary of a plan.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanSummary {
    /// Original unconstrained dimension.
    pub original_dim: usize,
    /// Reduced (sampled) unconstrained dimension.
    pub reduced_dim: usize,
    /// Original discrete dimension.
    pub original_discrete: usize,
    /// Reduced discrete dimension.
    pub reduced_discrete: usize,
    /// Data rows absorbed into hoisted sufficient statistics.
    pub hoisted_rows: usize,
    /// Effective number of data passes per evaluation for hoisted factors (`1` = O(1) in `N`).
    pub hoisted_effective_rows: usize,
    /// Plate instance counts of the reduced graph.
    pub plate_counts: Vec<usize>,
    /// Per-instance local dimension of each reduced plate.
    pub plate_local_dims: Vec<usize>,
}

/// Serializable output of the Stage-0 compiler.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompiledModelPlan {
    /// `graphs[0]` is the input; `graphs[k + 1]` the output of pass `k`.
    pub graphs: Vec<FactorGraph>,
    /// Pass records.
    pub passes: Vec<PassRecord>,
    /// Auditable decisions.
    pub decisions: Vec<PlanDecision>,
    /// Extracted domain walls.
    pub walls: Vec<WallChart>,
    /// Log-barrier metadata.
    pub barriers: Vec<BarrierMeta>,
    /// Dimension summary.
    pub summary: PlanSummary,
}

impl CompiledModelPlan {
    /// The input graph.
    #[must_use]
    pub fn original(&self) -> &FactorGraph {
        &self.graphs[0]
    }

    /// The reduced marginal graph.
    #[must_use]
    pub fn reduced(&self) -> &FactorGraph {
        self.graphs.last().unwrap_or(&self.graphs[0])
    }

    /// Plates of the reduced graph.
    #[must_use]
    pub fn plates(&self) -> &[Plate] {
        self.reduced().plates()
    }

    /// Density oracle over the reduced marginal (implements `numenomics-core` traits).
    #[must_use]
    pub fn oracle(&self, name: &str) -> crate::oracle::GraphOracle {
        crate::oracle::GraphOracle::new(std::sync::Arc::new(self.reduced().clone()), name)
    }

    /// Exact conditional back-sampler.
    #[must_use]
    pub const fn back_sampler(&self) -> BackSampler<'_> {
        BackSampler { plan: self }
    }

    /// Decisions of a given kind.
    pub fn decisions_of(&self, kind: DecisionKind) -> impl Iterator<Item = &PlanDecision> {
        self.decisions.iter().filter(move |d| d.kind == kind)
    }
}

/// Exact conditional restoration of every eliminated variable.
#[derive(Clone, Copy, Debug)]
pub struct BackSampler<'a> {
    plan: &'a CompiledModelPlan,
}

struct F64Source<'a> {
    slots: &'a [f64],
    disc: &'a [i64],
    graph: &'a FactorGraph,
}

impl SlotSource<f64> for F64Source<'_> {
    fn slot(&self, s: usize) -> f64 {
        self.slots[s]
    }
    fn disc(&self, s: usize) -> i64 {
        self.graph.disc_value(self.disc, s)
    }
}

/// `true` when `ty` maps unconstrained coordinates to constrained slots 1-to-1 elementwise.
const fn is_elementwise_var_type(ty: &VarType) -> bool {
    matches!(
        ty,
        VarType::Continuous
            | VarType::DiracAtom { .. }
            | VarType::Constrained(
                SupportConstraint::LowerBound(_)
                    | SupportConstraint::UpperBound(_)
                    | SupportConstraint::Bounded { .. }
            )
    )
}

/// Reconstruct unconstrained coordinates for `g_in` during back-sampling from `g_out`,
/// copying retained unconstrained coordinates directly from `th_out` (bit-exact, no
/// `constrain -> unconstrain` round-trip!) and unconstraining ONLY newly restored slots.
///
/// # Errors
/// Returns support/dimension errors if any restored slot violates its block's support.
pub fn restore_pass_unconstrained(
    pass: &PassRecord,
    g_out: &FactorGraph,
    g_in: &FactorGraph,
    th_out: &[f64],
    slots_in: &[f64],
) -> IrResult<Vec<f64>> {
    let mut slot_to_out: Vec<Option<usize>> = vec![None; g_in.n_slots()];
    for &(o, i) in &pass.slot_map {
        slot_to_out[i] = Some(o);
    }
    let mut th_in = vec![0.0; g_in.dim()];
    for b_in in g_in.blocks() {
        if b_in.unc_dim == 0 {
            continue;
        }
        // Check whether the entire block was retained intact as one block in `g_out`.
        let full_retained_out = slot_to_out[b_in.con_offset].and_then(|s_out0| {
            let ob_idx = g_out.block_of_slot(s_out0).0;
            let b_out = &g_out.blocks()[ob_idx];
            if s_out0 != b_out.con_offset {
                return None;
            }
            if b_out.con_dim != b_in.con_dim || b_out.unc_dim != b_in.unc_dim || b_out.ty != b_in.ty
            {
                return None;
            }
            let intact = (0..b_in.con_dim)
                .all(|j| slot_to_out[b_in.con_offset + j] == Some(b_out.con_offset + j));
            intact.then_some(b_out)
        });
        if let Some(b_out) = full_retained_out {
            th_in[b_in.coords()].copy_from_slice(&th_out[b_out.coords()]);
            continue;
        }
        // Partial elementwise block: copy retained unconstrained coordinates bit-exact,
        // unconstrain only the newly restored slots.
        if b_in.unc_dim == b_in.con_dim && is_elementwise_var_type(&b_in.ty) {
            for j in 0..b_in.con_dim {
                let s_in = b_in.con_offset + j;
                let c_in = b_in.unc_offset + j;
                if let Some(s_out) = slot_to_out[s_in] {
                    let ob_idx = g_out.block_of_slot(s_out).0;
                    let b_out = &g_out.blocks()[ob_idx];
                    let o_local = s_out - b_out.con_offset;
                    if b_out.unc_dim == b_out.con_dim && b_out.ty == b_in.ty {
                        th_in[c_in] = th_out[b_out.unc_offset + o_local];
                        continue;
                    }
                }
                b_in.ty
                    .unconstrain(&slots_in[s_in..=s_in], &mut th_in[c_in..=c_in])?;
            }
            continue;
        }
        // Fully restored (or non-elementwise partially restored) block.
        b_in.ty
            .unconstrain(&slots_in[b_in.slots()], &mut th_in[b_in.coords()])?;
    }
    Ok(th_in)
}

impl BackSampler<'_> {
    /// Map a reduced draw `(theta, disc)` to an exact joint draw of the original model's
    /// `(theta, disc)`, sampling eliminated blocks from their exact conditionals while
    /// preserving retained unconstrained coordinates bit-exact.
    ///
    /// # Errors
    /// Returns dimension / support errors.
    pub fn sample(
        &self,
        theta: &[f64],
        disc: &[i64],
        rng: &mut Substream,
    ) -> IrResult<(Vec<f64>, Vec<i64>)> {
        let mut th = theta.to_vec();
        let mut ds = disc.to_vec();
        for (k, pass) in self.plan.passes.iter().enumerate().rev() {
            let g_out = &self.plan.graphs[k + 1];
            let g_in = &self.plan.graphs[k];
            let (slots_out, _) = g_out.constrain_generic::<f64>(&th, &ds)?;
            let mut slots_in = vec![0.0; g_in.n_slots()];
            let mut disc_in = vec![0i64; g_in.n_discrete()];
            for &(o, i) in &pass.slot_map {
                slots_in[i] = slots_out[o];
            }
            for &(o, i) in &pass.disc_map {
                disc_in[i] = ds[o];
            }
            let src = F64Source {
                slots: &slots_out,
                disc: &ds,
                graph: g_out,
            };
            for r in &pass.restorers {
                match r {
                    Restorer::Gaussian { factor, in_slots } => {
                        let FactorKind::GaussianMarginal(spec) = &g_out.factors()[*factor].kind
                        else {
                            return Err(IrError::InvalidGraph("restorer/factor mismatch".into()));
                        };
                        let (mean, l) = gaussian::conditional(spec, &src)?;
                        let d = spec.dim;
                        let mut z: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
                        crate::linalg::solve_upper_t(&l, d, &mut z);
                        for (k2, &s) in in_slots.iter().enumerate() {
                            slots_in[s] = mean[k2] + z[k2];
                        }
                    }
                    Restorer::Discrete { factor, in_disc } => {
                        let FactorKind::DiscreteMarginal(spec) = &g_out.factors()[*factor].kind
                        else {
                            return Err(IrError::InvalidGraph("restorer/factor mismatch".into()));
                        };
                        let vals = discrete::sample_conditional(spec, &src, rng)?;
                        for (k2, &di) in in_disc.iter().enumerate() {
                            disc_in[di] = vals[k2];
                        }
                    }
                    Restorer::Ordinal { factor, in_slots } => {
                        let FactorKind::OrderedPrefixMarginal(spec) =
                            &g_out.factors()[*factor].kind
                        else {
                            return Err(IrError::InvalidGraph("restorer/factor mismatch".into()));
                        };
                        let vals = ordinal::sample_conditional(spec, &src, rng)?;
                        for (k2, &s) in in_slots.iter().enumerate() {
                            slots_in[s] = vals[k2];
                        }
                    }
                    Restorer::Substitution { in_slot, expr } => {
                        slots_in[*in_slot] = expr.eval_f64(&|s| slots_out[s]);
                    }
                }
            }
            for b in g_in.blocks() {
                if let Some(o) = b.disc_offset {
                    for k2 in 0..b.con_dim {
                        #[allow(clippy::cast_precision_loss)]
                        let v = disc_in[o + k2] as f64;
                        slots_in[b.con_offset + k2] = v;
                    }
                }
            }
            th = restore_pass_unconstrained(pass, g_out, g_in, &th, &slots_in)?;
            ds = disc_in;
        }
        Ok((th, ds))
    }
}

/// Hoist constant-basis sufficient statistics in place (coordinates unchanged).
///
/// Covers two exact sufficient-statistic reductions:
/// 1. Data-only [`FactorKind::LinearGaussian`] designs (`G = A^T A`, `A^T y`, `A^T 1`, `y^T y`).
/// 2. Per-group / varying-`sigma` Gaussian plates: `m >= 2` [`FactorKind::Normal`] factors with
///    constant observations `y_i` sharing `(mu_g, sigma_g)` collapse via Welford's exact
///    decomposition `sum (y_i - mu_g)^2 = m (bar_y - mu_g)^2 + S_g` into one `Normal` factor at
///    `(bar_y, mu_g, sigma_g / sqrt(m))` plus one `sigma_g`-only residual term.
fn hoist_pass(
    g: &FactorGraph,
    decisions: &mut Vec<PlanDecision>,
) -> IrResult<Option<(FactorGraph, usize)>> {
    use std::collections::BTreeMap;

    use crate::graph::TNode;
    use numenomics_core::special::HALF_LN_2PI;

    let mut out = g.clone();
    let mut rows = 0;
    for f in out.factors_mut() {
        if let FactorKind::LinearGaussian(spec) = &mut f.kind {
            let data_only = true; // designs are data by construction of the IR
            if data_only && spec.hoistable() && spec.hoisted.is_none() {
                spec.hoist();
                rows += spec.n;
                decisions.push(PlanDecision::new(
                    DecisionKind::Hoisted,
                    &f.label,
                    &format!(
                        "G = A^T A ({p}x{p}), A^T y, A^T 1, y^T y hoisted once from n = {n} rows: per-evaluation cost O(p^2), independent of n",
                        p = spec.p,
                        n = spec.n
                    ),
                ));
            }
        }
    }

    // Group constant-outcome Normal factors sharing identical (mu, sigma) expressions.
    let mut normal_groups: BTreeMap<String, Vec<(usize, f64)>> = BTreeMap::new();
    for (i, f) in out.factors().iter().enumerate() {
        if !matches!(f.kind, FactorKind::Normal) {
            continue;
        }
        let TNode::Const(y) = f.tape.nodes[f.args[0] as usize] else {
            continue;
        };
        if !y.is_finite() {
            continue;
        }
        let mu = f.tape.to_expr(f.args[1]);
        let sigma = f.tape.to_expr(f.args[2]);
        let key = format!("{mu:?}|{sigma:?}");
        normal_groups.entry(key).or_default().push((i, y));
    }

    let mut consumed = vec![false; out.factors().len()];
    let mut collapsed: Vec<(usize, usize, f64, f64)> = Vec::new();
    for members in normal_groups.into_values() {
        if members.len() < 2 {
            continue;
        }
        // Welford mean and within-group sum of squared deviations.
        let mut mean = 0.0;
        let mut ss = 0.0;
        for (k, &(fi, y)) in members.iter().enumerate() {
            consumed[fi] = true;
            #[allow(clippy::cast_precision_loss)]
            let kf = (k + 1) as f64;
            let delta = y - mean;
            mean += delta / kf;
            ss += delta * (y - mean);
        }
        collapsed.push((members[0].0, members.len(), mean, ss));
        rows += members.len();
    }

    if collapsed.is_empty() {
        return Ok((rows > 0).then_some((out, rows)));
    }

    let mut sk = skeleton(&out, &|_| false)?;
    copy_factors(&out, &mut sk, &consumed)?;
    for (template_idx, m, mean, ss) in collapsed {
        let template = &out.factors()[template_idx];
        let mu = template.tape.to_expr(template.args[1]);
        let sigma = template.tape.to_expr(template.args[2]);
        #[allow(clippy::cast_precision_loss)]
        let mf = m as f64;
        let label = format!(
            "hoisted_normal[{}]",
            template.label.chars().take(48).collect::<String>()
        );
        // sum_{i=1}^m ln N(y_i | mu, sigma)
        //   = ln N(mean | mu, sigma / sqrt(m))
        //     - (m - 1) ln(sigma) - ss / (2 sigma^2) - (m - 1) HALF_LN_2PI - 0.5 ln(m)
        let scaled_sigma = sigma.clone() / Expr::Const(mf.sqrt());
        sk.graph.add_factor(
            label.clone(),
            FactorKind::Normal,
            &[Expr::Const(mean), mu, scaled_sigma],
        )?;
        let mut rem = Expr::Const(-(mf - 1.0) * HALF_LN_2PI - 0.5 * mf.ln())
            - Expr::Const(mf - 1.0) * sigma.clone().ln();
        if ss > 0.0 {
            rem = rem - Expr::Const(0.5 * ss) / sigma.square();
        }
        sk.graph
            .add_factor(format!("{label}#ss"), FactorKind::Expression, &[rem])?;
        decisions.push(PlanDecision::new(
            DecisionKind::Hoisted,
            &template.label,
            &format!(
                "per-group Gaussian sufficient statistics (n = {m}, mean = {mean:.4}, ss = {ss:.4}) hoisted once: per-evaluation cost O(1), independent of group size"
            ),
        ));
    }
    Ok(Some((sk.graph, rows)))
}

/// Run the Stage-0 compiler.
///
/// # Errors
/// Propagates graph-construction errors from the passes.
pub fn compile(graph: &FactorGraph, cfg: &PlannerConfig) -> IrResult<CompiledModelPlan> {
    let mut graphs = vec![graph.clone()];
    let mut passes = Vec::new();
    let mut decisions = Vec::new();
    let mut hoisted_rows = 0;
    if cfg.hoist_sufficient_statistics
        && let Some((g, rows)) = hoist_pass(graphs.last().unwrap_or(graph), &mut decisions)?
    {
        passes.push(PassRecord::identity("hoist_sufficient_statistics", &g));
        graphs.push(g);
        hoisted_rows = rows;
    }
    if let Some((g, rec)) = cell_agg::pass(graphs.last().unwrap_or(graph), &mut decisions)? {
        graphs.push(g);
        passes.push(rec);
    }
    let wp = walls::pass(
        graphs.last().unwrap_or(graph),
        cfg.apply_wall_charts,
        &mut decisions,
    )?;
    if let Some((g, rec)) = wp.graph {
        graphs.push(g);
        passes.push(rec);
    }
    if cfg.contract_discrete
        && let Some((g, rec)) = discrete_pass(graphs.last().unwrap_or(graph), cfg, &mut decisions)?
    {
        graphs.push(g);
        passes.push(rec);
    }
    if cfg.integrate_cutpoints
        && let Some((g, rec)) = ordinal_pass(graphs.last().unwrap_or(graph), cfg, &mut decisions)?
    {
        graphs.push(g);
        passes.push(rec);
    }
    if cfg.eliminate_gaussian
        && let Some((g, rec)) = gaussian_pass(graphs.last().unwrap_or(graph), cfg, &mut decisions)?
    {
        graphs.push(g);
        passes.push(rec);
    }
    if let Some(last) = graphs.last_mut() {
        last.detect_plates();
    }
    let reduced = graphs.last().unwrap_or(graph);
    let summary = PlanSummary {
        original_dim: graph.dim(),
        reduced_dim: reduced.dim(),
        original_discrete: graph.n_discrete(),
        reduced_discrete: reduced.n_discrete(),
        hoisted_rows,
        hoisted_effective_rows: usize::from(hoisted_rows > 0),
        plate_counts: reduced.plates().iter().map(|p| p.count).collect(),
        plate_local_dims: reduced
            .plates()
            .iter()
            .map(|p| p.local_vars.first().map_or(0, Vec::len))
            .collect(),
    };
    Ok(CompiledModelPlan {
        graphs,
        passes,
        decisions,
        walls: wp.walls,
        barriers: wp.barriers,
        summary,
    })
}

// ---------------------------------------------------------------------------------------
// Pass 3: finite-discrete contraction.
// ---------------------------------------------------------------------------------------

fn discrete_pass(
    g: &FactorGraph,
    cfg: &PlannerConfig,
    decisions: &mut Vec<PlanDecision>,
) -> IrResult<Option<(FactorGraph, PassRecord)>> {
    use std::collections::BTreeMap;
    let n = g.n_slots();
    let mut is_disc = vec![false; n];
    for b in g.blocks() {
        if b.disc_offset.is_some() {
            for s in b.slots() {
                is_disc[s] = true;
            }
        }
    }
    if !is_disc.iter().any(|&d| d) {
        return Ok(None);
    }
    let mut blocked = vec![false; n];
    for f in g.factors() {
        for s in f.tape.slots() {
            if is_disc[s] {
                blocked[s] = true;
            }
        }
        if !matches!(f.kind, FactorKind::FiniteDiscreteTable(_)) {
            for &s in &f.slots {
                if is_disc[s] {
                    blocked[s] = true;
                }
            }
        }
    }
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    let mut tables_of_slot: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (fi, f) in g.factors().iter().enumerate() {
        if let FactorKind::FiniteDiscreteTable(t) = &f.kind {
            for &v in &t.vars {
                tables_of_slot[v].push(fi);
            }
            for w in t.vars.windows(2) {
                let (a, b) = (find(&mut parent, w[0]), find(&mut parent, w[1]));
                if a != b {
                    parent[a] = b;
                }
            }
        }
    }
    let mut comps: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for s in (0..n).filter(|&s| is_disc[s]) {
        let r = find(&mut parent, s);
        comps.entry(r).or_default().push(s);
    }
    let names: Vec<String> = slot_names(g);
    let mut factor_stamp = vec![0usize; g.factors().len()];
    let mut slot_to_local: Vec<Option<usize>> = vec![None; n];
    let mut accepted: Vec<(Vec<usize>, Vec<usize>, discrete::DiscreteMarginalSpec)> = Vec::new();
    for (comp_idx, comp) in comps.into_values().enumerate() {
        let label = comp
            .iter()
            .map(|&s| names[s].clone())
            .collect::<Vec<_>>()
            .join(", ");
        if comp.iter().any(|&s| blocked[s]) {
            decisions.push(PlanDecision::new(
                DecisionKind::Refused,
                &label,
                "discrete variable read outside finite tables",
            ));
            continue;
        }
        let stamp = comp_idx + 1;
        let mut tables: Vec<usize> = Vec::new();
        for (k, &s) in comp.iter().enumerate() {
            slot_to_local[s] = Some(k);
            for &fi in &tables_of_slot[s] {
                if factor_stamp[fi] != stamp {
                    factor_stamp[fi] = stamp;
                    tables.push(fi);
                }
            }
        }
        tables.sort_unstable();
        let mut cards = Vec::with_capacity(comp.len());
        let mut los = Vec::with_capacity(comp.len());
        for &s in &comp {
            let b = &g.blocks()[g.block_of_slot(s).0];
            match b.ty {
                VarType::Ordinal { lo, hi } => {
                    cards.push(usize::try_from(hi - lo + 1).unwrap_or(0));
                    los.push(lo);
                }
                VarType::Categorical { k } => {
                    cards.push(k);
                    los.push(0);
                }
                _ => {}
            }
        }
        let mut specs_tables = Vec::with_capacity(tables.len());
        let mut scopes = Vec::with_capacity(tables.len());
        for &ti in &tables {
            let mut t = g.factors()[ti].clone();
            if let FactorKind::FiniteDiscreteTable(ts) = &mut t.kind {
                ts.vars = ts
                    .vars
                    .iter()
                    .map(|&v| slot_to_local[v].unwrap_or(0))
                    .collect();
                scopes.push(ts.vars.clone());
            }
            specs_tables.push(t);
        }
        for &s in &comp {
            slot_to_local[s] = None;
        }
        let order = discrete::min_fill_order(comp.len(), &scopes);
        let states = discrete::max_clique_states(&cards, &scopes, &order);
        if states > cfg.discrete_state_budget() {
            decisions.push(PlanDecision::new(
                DecisionKind::Refused,
                &label,
                &format!(
                    "largest joint table {states} exceeds memory price {}",
                    cfg.discrete_state_budget()
                ),
            ));
            continue;
        }
        decisions.push(PlanDecision::new(
            DecisionKind::Contracted,
            &label,
            &format!("exact sum-product over {} tables (max joint {states} states), backward sampling restores the block", tables.len()),
        ));
        let spec = discrete::DiscreteMarginalSpec {
            tables: specs_tables,
            cards,
            los,
            order,
            names: comp.iter().map(|&s| names[s].clone()).collect(),
        };
        accepted.push((comp, tables, spec));
    }
    if accepted.is_empty() {
        return Ok(None);
    }
    let mut is_dropped = vec![false; n];
    for a in &accepted {
        for &s in &a.0 {
            is_dropped[s] = true;
        }
    }
    let mut sk = skeleton(g, &|s| is_dropped[s])?;
    let mut consumed = vec![false; g.factors().len()];
    for a in &accepted {
        for &t in &a.1 {
            consumed[t] = true;
        }
    }
    copy_factors(g, &mut sk, &consumed)?;
    let map = sk.slot_map.clone();
    let mut restorers = Vec::new();
    for (comp, _, mut spec) in accepted {
        for t in &mut spec.tables {
            t.tape.remap_slots(&|s| map[s]);
        }
        let label = format!("discrete_marginal({})", spec.names.join(", "));
        let node = crate::graph::FactorNode::new(
            label,
            FactorKind::DiscreteMarginal(Box::new(spec)),
            &[],
        )?;
        let fid = sk.graph.add_compiled_factor(node)?;
        let in_disc = comp
            .iter()
            .map(|&s| {
                let b = &g.blocks()[g.block_of_slot(s).0];
                b.disc_offset.unwrap_or(0) + s - b.con_offset
            })
            .collect();
        restorers.push(Restorer::Discrete {
            factor: fid.0,
            in_disc,
        });
    }
    let rec = PassRecord::from_skeleton("discrete_contraction", &sk, g, restorers);
    Ok(Some((sk.graph, rec)))
}

/// Human-readable names of constrained slots (`block[i]`, or labels preserved across passes).
#[must_use]
pub fn slot_names(g: &FactorGraph) -> Vec<String> {
    g.slot_names()
}

// ---------------------------------------------------------------------------------------
// Pass 4: ordered cutpoint prefix integration.
// ---------------------------------------------------------------------------------------

fn ordinal_pass(
    g: &FactorGraph,
    cfg: &PlannerConfig,
    decisions: &mut Vec<PlanDecision>,
) -> IrResult<Option<(FactorGraph, PassRecord)>> {
    use crate::graph::{LocalTape, TNode};
    let names = slot_names(g);
    let mut drop_slots: Vec<usize> = Vec::new();
    let mut consumed = vec![false; g.factors().len()];
    // (interior slots, lo slot, hi slot, prior factor ids per interior slot)
    let mut runs: Vec<(Vec<usize>, usize, usize, Vec<Vec<usize>>)> = Vec::new();
    for b in g.blocks() {
        if !matches!(b.ty, VarType::Constrained(SupportConstraint::Ordered)) {
            continue;
        }
        let cut: Vec<usize> = b.slots().collect();
        let k_cat = cut.len() + 1;
        let mut counts = vec![0usize; k_cat + 1];
        let mut ok = true;
        let mut any = false;
        let mut priors: Vec<Vec<usize>> = vec![Vec::new(); cut.len()];
        for (fi, f) in g.factors().iter().enumerate() {
            let touches: Vec<usize> = f
                .slots
                .iter()
                .copied()
                .filter(|s| cut.contains(s))
                .collect();
            if touches.is_empty() {
                continue;
            }
            match f.kind {
                FactorKind::OrderedLogistic { k, n_cat } if n_cat == k_cat => {
                    let exact = (1..n_cat)
                        .all(|j| f.tape.nodes[f.args[j] as usize] == TNode::Slot(cut[j - 1]));
                    let eta_free = f.tape.slots_of(f.args[0]).iter().all(|s| !cut.contains(s));
                    if exact && eta_free {
                        counts[k] += 1;
                        any = true;
                    } else {
                        ok = false;
                    }
                }
                _ if touches.len() == 1 => {
                    let j = cut.iter().position(|&c| c == touches[0]).unwrap_or(0);
                    priors[j].push(fi);
                }
                _ => ok = false,
            }
        }
        if !ok || !any {
            continue;
        }
        // Maximal interior runs of empty categories (categories 2..=K-1), length >= 2.
        let mut k = 2;
        while k < k_cat {
            if counts[k] == 0 {
                let start = k;
                while k < k_cat && counts[k] == 0 {
                    k += 1;
                }
                let len = k - start;
                if len >= 2 {
                    // Categories start..start+len-1 empty: cutpoints c_start..c_{start+len-2} interior.
                    let interior: Vec<usize> =
                        (start..start + len - 1).map(|j| cut[j - 1]).collect();
                    let lo = cut[start - 2];
                    let hi = cut[start + len - 2];
                    let pri: Vec<Vec<usize>> = (start..start + len - 1)
                        .map(|j| priors[j - 1].clone())
                        .collect();
                    // Stage 0 is exact: only flat-weight runs integrate in closed form
                    // (`(hi - lo)^m / m!`, `OrdinalAndWalls.prefix_uniform`) with exact
                    // order-statistic restoration. Weighted interior cutpoints would need
                    // panel quadrature and interpolated CDF inversion, so they stay in the
                    // residual graph.
                    if pri.iter().all(Vec::is_empty) {
                        runs.push((interior, lo, hi, pri));
                    }
                }
            } else {
                k += 1;
            }
        }
    }
    if runs.is_empty() {
        return Ok(None);
    }
    for r in &runs {
        drop_slots.extend(r.0.iter().copied());
        for p in &r.3 {
            for &fi in p {
                consumed[fi] = true;
            }
        }
    }
    let mut sk = skeleton(g, &|s| drop_slots.contains(&s))?;
    copy_factors(g, &mut sk, &consumed)?;
    let map = sk.slot_map.clone();
    let mut restorers = Vec::new();
    for (interior, lo, hi, pri) in runs {
        let mut weights = Vec::new();
        for (j, p) in pri.iter().enumerate() {
            let mut ws = Vec::new();
            for &fi in p {
                let mut f = g.factors()[fi].clone();
                f.tape.bind_hole(interior[j]);
                f.remap_in_place(&|s| map[s])?;
                ws.push(f);
            }
            weights.push(ws);
        }
        let mut bound_tape = LocalTape::new();
        let lo_root = bound_tape.push_expr(&Expr::slot(map[lo].unwrap_or(0)));
        let hi_root = bound_tape.push_expr(&Expr::slot(map[hi].unwrap_or(0)));
        let nm: Vec<String> = interior.iter().map(|&s| names[s].clone()).collect();
        decisions.push(PlanDecision::new(
            DecisionKind::PrefixIntegrated,
            &nm.join(", "),
            &format!(
                "{} interior cutpoints of {} consecutive empty categories integrated exactly between {} and {}",
                interior.len(),
                interior.len() + 1,
                names[lo],
                names[hi]
            ),
        ));
        let spec = ordinal::OrderedPrefixSpec {
            m: interior.len(),
            weights,
            bound_tape,
            lo_root,
            hi_root,
            degree: cfg.cutpoint_degree,
            names: nm.clone(),
        };
        let node = crate::graph::FactorNode::new(
            format!("ordered_prefix_marginal({})", nm.join(", ")),
            FactorKind::OrderedPrefixMarginal(Box::new(spec)),
            &[],
        )?;
        let fid = sk.graph.add_compiled_factor(node)?;
        restorers.push(Restorer::Ordinal {
            factor: fid.0,
            in_slots: interior,
        });
    }
    let rec = PassRecord::from_skeleton("ordered_cutpoint_prefix", &sk, g, restorers);
    Ok(Some((sk.graph, rec)))
}

// ---------------------------------------------------------------------------------------
// Pass 5: log-quadratic (Gaussian / Girsanov) block elimination.
// ---------------------------------------------------------------------------------------

#[allow(clippy::too_many_lines)]
fn gaussian_pass(
    g: &FactorGraph,
    cfg: &PlannerConfig,
    decisions: &mut Vec<PlanDecision>,
) -> IrResult<Option<(FactorGraph, PassRecord)>> {
    use std::collections::BTreeMap;
    let n = g.dim();
    let n_slots = g.n_slots();
    let m_factors = g.factors().len();
    let names = g.coord_names();
    let plates = g.compute_plates();
    let mut inst_of: Vec<Option<usize>> = vec![None; n];
    let mut inst_id = 0;
    for p in &plates {
        for local in &p.local_vars {
            for &c in local {
                inst_of[c] = Some(inst_id);
            }
            inst_id += 1;
        }
    }
    // Identity-transformed continuous coordinates and their slots.
    let mut slot_of = vec![usize::MAX; n];
    let mut coord_of_slot: Vec<Option<usize>> = vec![None; n_slots];
    let mut cand = vec![false; n];
    for b in g.blocks() {
        if matches!(b.ty, VarType::Continuous) {
            for i in 0..b.unc_dim {
                let c = b.unc_offset + i;
                cand[c] = true;
                slot_of[c] = b.con_offset + i;
                coord_of_slot[b.con_offset + i] = Some(c);
            }
        }
    }
    let mut inst_stamp = vec![0usize; inst_id];
    let mut inst_stamp_ctr = 0usize;
    // Plate preservation: never eliminate a global coordinate adjacent to >= 2 instances.
    let mut refused: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for c in 0..n {
        if cand[c] && inst_of[c].is_none() {
            inst_stamp_ctr += 1;
            let mut k = 0usize;
            for &f in g.factors_of_coord(c) {
                for &d in &g.factors()[f].scope {
                    if let Some(ii) = inst_of[d]
                        && inst_stamp[ii] != inst_stamp_ctr
                    {
                        inst_stamp[ii] = inst_stamp_ctr;
                        k += 1;
                    }
                }
            }
            if k >= 2 {
                cand[c] = false;
                let blk = g.blocks()[g.block_of_coord(c).0].name.clone();
                let e = refused.entry(blk).or_insert((0, 0));
                e.0 += 1;
                e.1 = e.1.max(k);
            }
        }
    }
    for (blk, (count, k)) in &refused {
        decisions.push(PlanDecision::new(
            DecisionKind::Refused,
            blk,
            &format!("{count} global coordinate(s) kept: eliminating them would couple {k} conditionally independent plate instances (fill-in destroys plate factorization)"),
        ));
    }
    // Worklist-driven fixpoint pruning to the maximal log-quadratic candidate set.
    let mut dropped_reason: BTreeMap<String, String> = BTreeMap::new();
    let mut worklist: Vec<usize> = (0..m_factors).collect();
    let mut next_worklist: Vec<usize> = Vec::new();
    let mut in_next = vec![false; m_factors];
    let mut coord_to_local: Vec<Option<usize>> = vec![None; n];
    let mut wc: Vec<usize> = Vec::new();
    let mut bad: Vec<usize> = Vec::new();
    while !worklist.is_empty() {
        for &fi in &worklist {
            let f = &g.factors()[fi];
            wc.clear();
            wc.extend(f.scope.iter().copied().filter(|&c| cand[c]));
            if wc.is_empty() {
                continue;
            }
            let mut drop_c = |c: usize, why: String, cand: &mut [bool]| {
                cand[c] = false;
                let blk = g.blocks()[g.block_of_coord(c).0].name.clone();
                dropped_reason.entry(blk).or_insert(why);
                for &nf in g.factors_of_coord(c) {
                    if !in_next[nf] {
                        in_next[nf] = true;
                        next_worklist.push(nf);
                    }
                }
            };
            if !gaussian::quadratic_capable(&f.kind) {
                for &c in &wc {
                    drop_c(
                        c,
                        format!(
                            "enters non-Gaussian factor `{}` ({})",
                            f.label,
                            f.kind.name()
                        ),
                        &mut cand,
                    );
                }
                continue;
            }
            for (local_idx, &c) in wc.iter().enumerate() {
                coord_to_local[c] = Some(local_idx);
            }
            let joint_ok = gaussian::member_form(&mut f.clone(), &|s| {
                coord_of_slot[s].and_then(|c| coord_to_local[c])
            })
            .is_some();
            for &c in &wc {
                coord_to_local[c] = None;
            }
            if joint_ok {
                continue;
            }
            bad.clear();
            for &c in &wc {
                coord_to_local[c] = Some(0);
                let ok_single = gaussian::member_form(&mut f.clone(), &|s| {
                    coord_of_slot[s].and_then(|cc| coord_to_local[cc])
                })
                .is_some();
                coord_to_local[c] = None;
                if !ok_single {
                    bad.push(c);
                }
            }
            if bad.is_empty() {
                let c = *wc
                    .iter()
                    .max_by_key(|&&c| (g.factors_of_coord(c).len(), c))
                    .unwrap_or(&wc[0]);
                drop_c(
                    c,
                    format!(
                        "bilinear coupling in `{}`: kept as conditioning variable (larger fill-in)",
                        f.label
                    ),
                    &mut cand,
                );
            } else {
                for &c in &bad {
                    drop_c(c, format!("enters `{}` non-affinely", f.label), &mut cand);
                }
            }
        }
        for &nf in &next_worklist {
            in_next[nf] = false;
        }
        next_worklist.sort_unstable();
        core::mem::swap(&mut worklist, &mut next_worklist);
        next_worklist.clear();
    }
    for (blk, why) in &dropped_reason {
        decisions.push(PlanDecision::info("not_log_quadratic", blk, why));
    }
    // Components.
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    for f in g.factors() {
        wc.clear();
        wc.extend(f.scope.iter().copied().filter(|&c| cand[c]));
        for w in wc.windows(2) {
            let (a, b) = (find(&mut parent, w[0]), find(&mut parent, w[1]));
            if a != b {
                parent[a] = b;
            }
        }
    }
    let mut comps: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for c in (0..n).filter(|&c| cand[c]) {
        let r = find(&mut parent, c);
        comps.entry(r).or_default().push(c);
    }
    let theta_ref = cfg
        .reference_point
        .clone()
        .filter(|r| r.len() == n)
        .unwrap_or_else(|| vec![0.0; n]);
    let ref_slots = g
        .constrain_generic::<f64>(&theta_ref, &vec![0; g.n_discrete()])
        .map(|r| r.0)
        .ok();
    let zeros_disc = vec![0i64; g.n_discrete()];
    let mut factor_stamp = vec![0usize; m_factors];
    let mut slot_to_local: Vec<Option<usize>> = vec![None; n_slots];
    let mut accepted: Vec<(Vec<usize>, Vec<usize>, gaussian::GaussianMarginalSpec)> = Vec::new();
    let mut summary: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for (comp_idx, comp) in comps.into_values().enumerate() {
        let f_stamp = comp_idx + 1;
        let mut members: Vec<usize> = Vec::new();
        for &c in &comp {
            for &fi in g.factors_of_coord(c) {
                if factor_stamp[fi] != f_stamp {
                    factor_stamp[fi] = f_stamp;
                    members.push(fi);
                }
            }
        }
        members.sort_unstable();
        let label = if comp.len() <= 4 {
            comp.iter()
                .map(|&c| names[c].clone())
                .collect::<Vec<_>>()
                .join(", ")
        } else {
            format!(
                "{} .. {} ({} coords)",
                names[comp[0]],
                names[comp[comp.len() - 1]],
                comp.len()
            )
        };
        inst_stamp_ctr += 1;
        let mut fill_inst_count = 0usize;
        for &c in &comp {
            if let Some(ii) = inst_of[c]
                && inst_stamp[ii] != inst_stamp_ctr
            {
                inst_stamp[ii] = inst_stamp_ctr;
                fill_inst_count += 1;
            }
        }
        for &m in &members {
            for &c in &g.factors()[m].scope {
                if let Some(ii) = inst_of[c]
                    && inst_stamp[ii] != inst_stamp_ctr
                {
                    inst_stamp[ii] = inst_stamp_ctr;
                    fill_inst_count += 1;
                }
            }
        }
        if fill_inst_count >= 2 {
            decisions.push(PlanDecision::new(
                DecisionKind::Refused,
                &label,
                &format!("fill-in would couple {fill_inst_count} plate instances"),
            ));
            continue;
        }
        if comp.len() > cfg.max_dense_block() {
            decisions.push(PlanDecision::new(
                DecisionKind::Refused,
                &label,
                &format!(
                    "dense block {} exceeds memory price ({} max)",
                    comp.len(),
                    cfg.max_dense_block()
                ),
            ));
            continue;
        }
        for (local_idx, &c) in comp.iter().enumerate() {
            slot_to_local[slot_of[c]] = Some(local_idx);
        }
        let mut spec_members = Vec::with_capacity(members.len());
        let mut forms = Vec::with_capacity(members.len());
        let mut hoisted = false;
        let mut ok = true;
        for &m in &members {
            let mut node = g.factors()[m].clone();
            match gaussian::member_form(&mut node, &|s| slot_to_local[s]) {
                Some(form) => {
                    if let FactorKind::LinearGaussian(lg) = &node.kind {
                        hoisted |= lg.hoisted.is_some();
                    }
                    spec_members.push(node);
                    forms.push(form);
                }
                None => ok = false,
            }
        }
        for &c in &comp {
            slot_to_local[slot_of[c]] = None;
        }
        if !ok {
            continue;
        }
        let spec = gaussian::GaussianMarginalSpec {
            dim: comp.len(),
            members: spec_members,
            forms,
            names: comp.iter().map(|&c| names[c].clone()).collect(),
            hoisted,
        };
        if let Some(slots) = &ref_slots {
            let src = F64Source {
                slots,
                disc: &zeros_disc,
                graph: g,
            };
            if let Ok(q) = gaussian::assemble(&spec, &src) {
                let mut p = q.p;
                if q.c.is_finite() && crate::linalg::cholesky_f64(&mut p, spec.dim).is_err() {
                    decisions.push(PlanDecision::new(
                        DecisionKind::Refused,
                        &label,
                        "conditional precision not positive definite at the reference point (improper block)",
                    ));
                    continue;
                }
            }
        }
        let blk = g.blocks()[g.block_of_coord(comp[0]).0].name.clone();
        let e = summary.entry(blk).or_insert((0, 0));
        e.0 += 1;
        e.1 += comp.len();
        accepted.push((comp, members, spec));
    }
    for (blk, (blocks, coords)) in &summary {
        decisions.push(PlanDecision::new(
            DecisionKind::Eliminated,
            blk,
            &format!("{coords} coordinate(s) in {blocks} independent block(s) collapsed exactly (Schur complement; exact Gaussian conditional restoration)"),
        ));
    }
    if accepted.is_empty() {
        return Ok(None);
    }
    let mut is_dropped = vec![false; n_slots];
    for a in &accepted {
        for &c in &a.0 {
            is_dropped[slot_of[c]] = true;
        }
    }
    let mut sk = skeleton(g, &|s| is_dropped[s])?;
    let mut consumed = vec![false; g.factors().len()];
    for a in &accepted {
        for &m in &a.1 {
            consumed[m] = true;
        }
    }
    copy_factors(g, &mut sk, &consumed)?;
    let map = sk.slot_map.clone();
    let mut restorers = Vec::new();
    for (comp, _, mut spec) in accepted {
        for m in &mut spec.members {
            m.remap_in_place(&|s| map[s])?;
        }
        let label = format!("gaussian_marginal({})", spec.names.join(", "));
        let node = crate::graph::FactorNode::new(
            label,
            FactorKind::GaussianMarginal(Box::new(spec)),
            &[],
        )?;
        let fid = sk.graph.add_compiled_factor(node)?;
        restorers.push(Restorer::Gaussian {
            factor: fid.0,
            in_slots: comp.iter().map(|&c| slot_of[c]).collect(),
        });
    }
    let rec = PassRecord::from_skeleton("log_quadratic_elimination", &sk, g, restorers);
    Ok(Some((sk.graph, rec)))
}

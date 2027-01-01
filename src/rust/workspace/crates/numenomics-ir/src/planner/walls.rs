//! Domain-wall and singular-set lifting.
//!
//! Every Wiener factor imposes `ndt < rt`; grouping factors by their **structurally equal**
//! `ndt` expression gives one wall per person, `ndt_i < m_i = min_j rt_ij` (the minimum is
//! the exact joint bound only because every member constrains the same quantity; different
//! expressions over the same slots, e.g. `exp(z)` and `exp(z - 2)`, form separate walls, and
//! a coordinate bounded by several walls is not charted). When `ndt_i = exp(c0 + c1 z_i)` for a
//! single plate-local coordinate `z_i`, the planner applies the exact support chart
//!
//! ```text
//! ndt_i = m_i * sigmoid(h_i)   <=>   z_i = (ln m_i + ln sigmoid(h_i) - c0) / c1,
//! ln |dz_i / dh_i| = ln sigmoid(-h_i) - ln |c1|,
//! ```
//!
//! which removes the hard wall from the sampled coordinates. Log-barrier factors are
//! reported as `-n ln g(x)` energy metadata for PDMP engines.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::{PassRecord, PlanDecision, Restorer, skeleton};
use crate::error::IrResult;
use crate::graph::{Expr, FactorGraph, FactorKind, FactorNode, TNode, UnOp};
use crate::schema::VarType;

/// Behaviour of the log-density at a singular set.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum SingularBehaviour {
    /// Wiener wall: `f(t) ~ t^{-3/2} exp(-c / t)` as `t = rt - ndt -> 0+` (density vanishes
    /// faster than any power; energy diverges like `c / t`).
    EssentialExponential,
    /// Log-barrier `n ln g(x)` (energy `-n ln g`).
    LogBarrier {
        /// Barrier order.
        n: f64,
    },
}

/// Status of a wall chart.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ChartStatus {
    /// Chart applied: the wall coordinate was replaced by an unconstrained chart coordinate.
    Applied {
        /// Name of the replaced coordinate.
        replaced: String,
        /// Coordinate name of the chart variable in the output graph.
        chart_coord: String,
    },
    /// Constraint reported only.
    MetadataOnly {
        /// Why the chart was not applied.
        reason: String,
    },
}

/// One extracted domain wall `ndt < min_rt`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WallChart {
    /// Group label.
    pub label: String,
    /// Wall position `m = min_j rt_j`.
    pub min_rt: f64,
    /// Number of trials constrained by this wall.
    pub n_trials: usize,
    /// Slots read by the `ndt` expression (input graph of the wall pass).
    pub ndt_slots: Vec<usize>,
    /// Chart status.
    pub status: ChartStatus,
    /// Local behaviour at the wall.
    pub singularity: SingularBehaviour,
}

/// Log-barrier metadata.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BarrierMeta {
    /// Factor label.
    pub label: String,
    /// Barrier order `n`.
    pub n: f64,
    /// Slots read by `g`.
    pub slots: Vec<usize>,
}

struct Group {
    min_rt: f64,
    n: usize,
    first_factor: usize,
}

struct Chart {
    z_slot: usize,
    min_rt: f64,
    c0: Expr,
    c1: Expr,
}

/// Result of the wall pass.
pub(crate) struct WallPassOutput {
    pub(crate) graph: Option<(FactorGraph, PassRecord)>,
    pub(crate) walls: Vec<WallChart>,
    pub(crate) barriers: Vec<BarrierMeta>,
}

/// Extract walls/barriers and (optionally) apply support charts.
///
/// # Errors
/// Propagates graph construction errors.
pub(crate) fn pass(
    g: &FactorGraph,
    apply: bool,
    decisions: &mut Vec<PlanDecision>,
) -> IrResult<WallPassOutput> {
    let names = g.coord_names();
    // Walls keyed by the slots the `ndt` expression reads, then by the expression itself:
    // `min rt` is shared only among structurally equal `ndt` expressions.
    let mut by_slots: BTreeMap<Vec<usize>, Vec<(Expr, Group)>> = BTreeMap::new();
    let mut barriers = Vec::new();
    for (fi, f) in g.factors().iter().enumerate() {
        match &f.kind {
            FactorKind::WienerFirstPassage { rt, .. } => {
                let ndt = f.tape.to_expr(f.args[1]);
                let walls = by_slots.entry(f.tape.slots_of(f.args[1])).or_default();
                let k = walls
                    .iter()
                    .position(|(x, _)| *x == ndt)
                    .unwrap_or_else(|| {
                        walls.push((
                            ndt,
                            Group {
                                min_rt: f64::INFINITY,
                                n: 0,
                                first_factor: fi,
                            },
                        ));
                        walls.len() - 1
                    });
                let e = &mut walls[k].1;
                e.min_rt = e.min_rt.min(*rt);
                e.n += 1;
            }
            FactorKind::LogBarrier { n } => barriers.push(BarrierMeta {
                label: f.label.clone(),
                n: *n,
                slots: f.tape.slots_of(f.args[0]),
            }),
            _ => {}
        }
    }
    let groups: Vec<(Vec<usize>, Group)> = by_slots
        .into_iter()
        .flat_map(|(key, walls)| walls.into_iter().map(move |(_, grp)| (key.clone(), grp)))
        .collect();
    // Candidate chart coordinate per group.
    let is_local_identity = |s: usize| {
        let b = &g.blocks()[g.block_of_slot(s).0];
        b.replicated && matches!(b.ty, VarType::Continuous)
    };
    let mut candidate: Vec<Option<usize>> = Vec::new();
    let mut use_count: BTreeMap<usize, usize> = BTreeMap::new();
    for (key, _) in &groups {
        let locals: Vec<usize> = key
            .iter()
            .copied()
            .filter(|&s| is_local_identity(s))
            .collect();
        let c = (locals.len() == 1).then(|| locals[0]);
        if let Some(z) = c {
            *use_count.entry(z).or_default() += 1;
        }
        candidate.push(c);
    }
    let mut walls = Vec::new();
    let mut charts: Vec<Chart> = Vec::new();
    let all_z: Vec<usize> = candidate.iter().flatten().copied().collect();
    for ((key, grp), cand) in groups.iter().zip(&candidate) {
        let f = &g.factors()[grp.first_factor];
        let label = format!("wall(ndt[{}] < min rt = {:.6})", f.label, grp.min_rt);
        let mut status = ChartStatus::MetadataOnly {
            reason: "chart disabled".into(),
        };
        if apply {
            status = match chartable(f, *cand, &use_count, &all_z) {
                Ok((z, c0, c1)) => {
                    charts.push(Chart {
                        z_slot: z,
                        min_rt: grp.min_rt,
                        c0,
                        c1,
                    });
                    ChartStatus::Applied {
                        replaced: names[g.scope_of_slots(&[z])[0]].clone(),
                        chart_coord: String::new(),
                    }
                }
                Err(reason) => ChartStatus::MetadataOnly { reason },
            };
        }
        walls.push(WallChart {
            label,
            min_rt: grp.min_rt,
            n_trials: grp.n,
            ndt_slots: key.clone(),
            status,
            singularity: SingularBehaviour::EssentialExponential,
        });
    }
    for b in &barriers {
        decisions.push(PlanDecision::info(
            "log_barrier",
            &b.label,
            &format!("energy -{} ln g(x) reported to PDMP engines", b.n),
        ));
    }
    if charts.is_empty() {
        return Ok(WallPassOutput {
            graph: None,
            walls,
            barriers,
        });
    }
    // Build the charted graph.
    let z_slots: Vec<usize> = charts.iter().map(|c| c.z_slot).collect();
    let mut sk = skeleton(g, &|s| z_slots.contains(&s))?;
    let h_block = sk
        .graph
        .add_block("wall_chart", VarType::Continuous, &[charts.len()], true)?;
    let h_offset = sk.graph.blocks()[h_block.0].con_offset;
    let slot_map = sk.slot_map.clone();
    let remap = |e: &Expr| e.map_slots(&|s| slot_map[s].unwrap_or(usize::MAX));
    let subst: Vec<Expr> = charts
        .iter()
        .enumerate()
        .map(|(k, c)| {
            (Expr::c(c.min_rt.ln()) + Expr::slot(h_offset + k).log_sigmoid() - remap(&c.c0))
                / remap(&c.c1)
        })
        .collect();
    let f_sub = |s: usize| -> Expr {
        if let Some(k) = z_slots.iter().position(|&z| z == s) {
            subst[k].clone()
        } else {
            Expr::Slot(slot_map[s].unwrap_or(usize::MAX))
        }
    };
    for f in g.factors() {
        let nf = f.substituted(&f_sub, &|s| slot_map[s])?;
        sk.graph.add_compiled_factor(nf)?;
    }
    let out_names = sk.graph.coord_names();
    let h_coord0 = sk.graph.blocks()[h_block.0].unc_offset;
    let mut restorers = Vec::new();
    for (k, c) in charts.iter().enumerate() {
        let h = Expr::slot(h_offset + k);
        let jac = (-h).log_sigmoid() - remap(&c.c1).square().ln() * Expr::c(0.5);
        sk.graph.add_compiled_factor(FactorNode::new(
            format!("wall_chart_jacobian[{k}]"),
            FactorKind::Expression,
            &[jac],
        )?)?;
        restorers.push(Restorer::Substitution {
            in_slot: c.z_slot,
            expr: subst[k].clone(),
        });
    }
    let mut k = 0;
    for w in &mut walls {
        if let ChartStatus::Applied {
            replaced,
            chart_coord,
        } = &mut w.status
        {
            chart_coord.clone_from(&out_names[h_coord0 + k]);
            decisions.push(PlanDecision::new(
                super::DecisionKind::WallChartApplied,
                replaced,
                &format!(
                    "ndt = {:.6} * sigmoid({chart_coord}) (exact log-det Jacobian)",
                    w.min_rt
                ),
            ));
            k += 1;
        }
    }
    let record = PassRecord::from_skeleton("wall_charts", &sk, g, restorers);
    Ok(WallPassOutput {
        graph: Some((sk.graph, record)),
        walls,
        barriers,
    })
}

/// Check `ndt = exp(c0 + c1 z)` for a unique plate-local `z`; return `(z, c0, c1)`.
fn chartable(
    f: &FactorNode,
    cand: Option<usize>,
    use_count: &BTreeMap<usize, usize>,
    all_z: &[usize],
) -> Result<(usize, Expr, Expr), String> {
    let z = cand.ok_or("ndt does not depend on exactly one plate-local coordinate")?;
    if use_count.get(&z).copied().unwrap_or(0) != 1 {
        return Err("coordinate shared by several walls".into());
    }
    let root = f.args[1];
    let TNode::Un(UnOp::Exp, inner) = f.tape.nodes[root as usize] else {
        return Err("ndt is not exp(affine)".into());
    };
    let mut tape = f.tape.clone();
    let form = tape
        .affine(inner, &|s| (s == z).then_some(0))
        .ok_or("log ndt is not affine in the wall coordinate")?;
    if form.terms.len() != 1 {
        return Err("log ndt is constant in the wall coordinate".into());
    }
    let c0 = tape.to_expr(form.offset);
    let c1 = tape.to_expr(form.terms[0].1);
    let mut used = Vec::new();
    c0.collect_slots(&mut used);
    c1.collect_slots(&mut used);
    if used.iter().any(|s| all_z.contains(s)) {
        return Err("chart coefficients depend on another wall coordinate".into());
    }
    Ok((z, c0, c1))
}

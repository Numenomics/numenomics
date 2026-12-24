//! Exact differentiable chart passes for Stage-0 and geometry-aware sampling.
//!
//! Each chart pass is an exact diffeomorphism `T^{-1}(u) = x` with analytical
//! `log |det ∂x / ∂u|` factor and exact [`Restorer::Substitution`] back-mapping:
//!
//! 1. **Intercept-collapse chart** (`d_k = c_k - b_0`, inverse `c_k = d_k + b_0`,
//!    unit Jacobian `|det J| = 1`): isolates the ordinal location null direction so `b_0`
//!    becomes prior-only and collapses in Stage-0.
//! 2. **Ratio chart** (`(d', log M) -> (log d', log meta_d')`, inverse
//!    `d' = exp(u_0), log M = u_1 - u_0`, exact triangular Jacobian `log |det J| = u_0`):
//!    decorrelates `(d', log M)` in `hmetad`-style multiplicative ratio models.
//! 3. **CP ↔ NCP analytical partial non-centering chart** (`theta = loc + exp(lambda * s + beta) * u`,
//!    exact triangular Jacobian `log |det J| = lambda * s + beta`): ports v0.2's `lambda*`
//!    partial non-centering rule into the IR.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::{DecisionKind, PassRecord, PlanDecision, Restorer, skeleton};
use crate::error::{IrError, IrResult};
use crate::graph::{BinOp, Expr, FactorGraph, FactorKind, FactorNode, TNode};
use crate::schema::{SupportConstraint, VarType};

/// Specification for the ordinal intercept-collapse chart `d_k = c_k - b_0`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InterceptCollapseSpec {
    /// Slot of the scalar intercept `b_0`.
    pub b0_slot: usize,
    /// Slots of the thresholds/cutpoints `c_0, ..., c_{K-2}`.
    pub c_slots: Vec<usize>,
    /// Name of the output chart block `d`.
    pub block_name: String,
}

/// Specification for the `hmetad` ratio chart `(d', log M) -> (log d', log meta_d')`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RatioChartSpec {
    /// Slot of `d'` (`Continuous` with `d' > 0` or `Positive`).
    pub d_prime_slot: usize,
    /// Slot of `log M` (`Continuous`).
    pub log_m_slot: usize,
    /// Output block name for `log d'`.
    pub log_d_prime_name: String,
    /// Output block name for `log meta_d' = log d' + log M`.
    pub log_meta_d_prime_name: String,
}

/// One child edge in the analytical partial non-centering chart:
/// `theta[child] = loc_offset + loc_weight * u[loc_parent] + exp(lambda * u[scale_parent] + beta_shift) * u[child]`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PartialNonCenterRule {
    /// Slot of the child coordinate `theta`.
    pub child_slot: usize,
    /// Slot of the log-scale parent `s`.
    pub scale_parent_slot: usize,
    /// Partial non-centering exponent `lambda`.
    pub lambda: f64,
    /// Constant shift inside the exponent (`beta_shift`).
    pub beta_shift: f64,
    /// Optional slot of the location parent `mu`.
    pub loc_parent_slot: Option<usize>,
    /// Linear weight on `loc_parent`.
    pub loc_weight: f64,
    /// Constant additive location offset.
    pub loc_offset: f64,
}

/// Specification for a batch of partial non-centering chart edges.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PartialNonCenterSpec {
    /// Non-centering rules to apply simultaneously.
    pub rules: Vec<PartialNonCenterRule>,
    /// Output block name for the non-centered coordinates `u`.
    pub block_name: String,
}

/// Forward intercept-collapse map `d_k = c_k - b_0`.
#[must_use]
pub fn forward_intercept_collapse(c: &[f64], b0: f64) -> Vec<f64> {
    c.iter().map(|&ck| ck - b0).collect()
}

/// Inverse intercept-collapse map `c_k = d_k + b_0`.
#[must_use]
pub fn inverse_intercept_collapse(d: &[f64], b0: f64) -> Vec<f64> {
    d.iter().map(|&dk| dk + b0).collect()
}

/// Forward ratio chart `(d', log M) -> (log d', log meta_d')`.
///
/// # Errors
/// Returns [`IrError::InvalidGraph`] if `!(d_prime > 0.0)` or inputs are non-finite.
pub fn forward_ratio_chart(d_prime: f64, log_m: f64) -> IrResult<(f64, f64)> {
    if !(d_prime > 0.0) || !d_prime.is_finite() || !log_m.is_finite() {
        return Err(IrError::InvalidGraph(
            "ratio chart requires finite d' > 0 and finite log M".into(),
        ));
    }
    let log_d = d_prime.ln();
    Ok((log_d, log_d + log_m))
}

/// Inverse ratio chart `(log d', log meta_d') -> (d', log M)`.
#[must_use]
pub fn inverse_ratio_chart(log_d_prime: f64, log_meta_d_prime: f64) -> (f64, f64) {
    (log_d_prime.exp(), log_meta_d_prime - log_d_prime)
}

/// Forward partial non-centering map:
/// `u = exp(-(lambda * s + beta_shift)) * (theta - loc_offset - loc_weight * mu)`.
#[must_use]
pub fn forward_partial_non_center(
    theta: f64,
    scale_parent: f64,
    loc_parent: Option<f64>,
    rule: &PartialNonCenterRule,
) -> f64 {
    let loc = rule.loc_offset + rule.loc_weight * loc_parent.unwrap_or(0.0);
    let log_scale = rule.lambda * scale_parent + rule.beta_shift;
    (-log_scale).exp() * (theta - loc)
}

/// Inverse partial non-centering map:
/// `theta = loc_offset + loc_weight * mu + exp(lambda * s + beta_shift) * u`.
#[must_use]
pub fn inverse_partial_non_center(
    u: f64,
    scale_parent: f64,
    loc_parent: Option<f64>,
    rule: &PartialNonCenterRule,
) -> f64 {
    let loc = rule.loc_offset + rule.loc_weight * loc_parent.unwrap_or(0.0);
    let log_scale = rule.lambda * scale_parent + rule.beta_shift;
    loc + log_scale.exp() * u
}

/// Apply the intercept-collapse chart `d_k = c_k - b_0` to a [`FactorGraph`].
///
/// The transformation has unit Jacobian (`|det J| = 1`, `log |det J| = 0`), so no
/// Jacobian factor is added. Each `c_k` is replaced by `d_k + b_0` in all factors and
fn tape_node_to_expr(nodes: &[TNode], root: u32, f_sub: &dyn Fn(usize) -> Expr) -> Option<Expr> {
    match nodes[root as usize] {
        TNode::Const(v) => Some(Expr::Const(v)),
        TNode::Slot(s) => Some(f_sub(s)),
        TNode::Hole => None,
        TNode::Un(op, a) => Some(Expr::Un(op, Arc::new(tape_node_to_expr(nodes, a, f_sub)?))),
        TNode::Bin(op, a, b) => Some(Expr::Bin(
            op,
            Arc::new(tape_node_to_expr(nodes, a, f_sub)?),
            Arc::new(tape_node_to_expr(nodes, b, f_sub)?),
        )),
    }
}

/// Strip a single additive occurrence of `target_slot` (`+ target_slot`) from `nodes` rooted at
/// `root`, returning the remaining expression rebuilt through `f_sub`.
fn strip_additive_slot(
    nodes: &[TNode],
    root: u32,
    target_slot: usize,
    f_sub: &dyn Fn(usize) -> Expr,
) -> Option<Expr> {
    match nodes[root as usize] {
        TNode::Slot(s) if s == target_slot => Some(Expr::c(0.0)),
        TNode::Bin(BinOp::Add, a, b) => {
            if let Some(a_rem) = strip_additive_slot(nodes, a, target_slot, f_sub) {
                let b_expr = tape_node_to_expr(nodes, b, f_sub)?;
                Some(a_rem + b_expr)
            } else if let Some(b_rem) = strip_additive_slot(nodes, b, target_slot, f_sub) {
                let a_expr = tape_node_to_expr(nodes, a, f_sub)?;
                Some(a_expr + b_rem)
            } else {
                None
            }
        }
        TNode::Bin(BinOp::Sub, a, b) => {
            let a_rem = strip_additive_slot(nodes, a, target_slot, f_sub)?;
            let b_expr = tape_node_to_expr(nodes, b, f_sub)?;
            Some(a_rem - b_expr)
        }
        _ => None,
    }
}

/// Apply the ordinal intercept-collapse chart `d_k = c_k - b_0` to a [`FactorGraph`],
/// rewriting shift-invariant `OrderedLogistic` factors to cancel `b_0` so Stage-0 can
/// collapse `b_0` analytically, and restoring `c_k = d_k + b_0` via [`Restorer::Substitution`].
///
/// # Errors
/// Returns [`IrError::InvalidGraph`] or [`IrError::PlannerRefused`] if slot indices or
/// block types are invalid.
pub fn apply_intercept_collapse_chart(
    g: &FactorGraph,
    spec: &InterceptCollapseSpec,
    decisions: &mut Vec<PlanDecision>,
) -> IrResult<(FactorGraph, PassRecord)> {
    if spec.c_slots.is_empty() {
        return Err(IrError::InvalidGraph(
            "intercept-collapse chart requires at least one cutpoint slot".into(),
        ));
    }
    if spec.b0_slot >= g.n_slots() {
        return Err(IrError::InvalidGraph(format!(
            "b0_slot {} out of bounds ({})",
            spec.b0_slot,
            g.n_slots()
        )));
    }
    for (i, &s) in spec.c_slots.iter().enumerate() {
        if s >= g.n_slots() {
            return Err(IrError::InvalidGraph(format!(
                "c_slots[{i}] = {s} out of bounds ({})",
                g.n_slots()
            )));
        }
        if s == spec.b0_slot {
            return Err(IrError::InvalidGraph(
                "b0_slot cannot appear in c_slots".into(),
            ));
        }
        if spec.c_slots[..i].contains(&s) {
            return Err(IrError::InvalidGraph(format!(
                "duplicate c_slot {s} in intercept-collapse chart"
            )));
        }
    }

    let first_block = g.block_of_slot(spec.c_slots[0]).0;
    let first_ty = &g.blocks()[first_block].ty;
    let d_ty = match first_ty {
        VarType::Constrained(SupportConstraint::Ordered) => {
            let b = &g.blocks()[first_block];
            let expected: Vec<usize> = b.slots().collect();
            if spec.c_slots != expected {
                return Err(IrError::PlannerRefused(
                    "intercept-collapse on an Ordered block must cover all slots in order".into(),
                ));
            }
            VarType::Constrained(SupportConstraint::Ordered)
        }
        VarType::Continuous => {
            for &s in &spec.c_slots {
                if !matches!(g.blocks()[g.block_of_slot(s).0].ty, VarType::Continuous) {
                    return Err(IrError::PlannerRefused(
                        "mixed variable types in intercept-collapse c_slots".into(),
                    ));
                }
            }
            VarType::Continuous
        }
        _ => {
            return Err(IrError::PlannerRefused(
                "intercept-collapse requires Continuous or Ordered cutpoint slots".into(),
            ));
        }
    };

    let mut sk = skeleton(g, &|s| spec.c_slots.contains(&s))?;
    let d_block = sk
        .graph
        .add_block(&spec.block_name, d_ty, &[spec.c_slots.len()], false)?;
    let d_offset = sk.graph.blocks()[d_block.0].con_offset;
    let slot_map = sk.slot_map.clone();
    let b0_out = slot_map[spec.b0_slot]
        .ok_or_else(|| IrError::InvalidGraph("b0_slot unexpectedly dropped by skeleton".into()))?;

    let subst: Vec<Expr> = (0..spec.c_slots.len())
        .map(|k| Expr::slot(d_offset + k) + Expr::slot(b0_out))
        .collect();
    let f_sub = |s: usize| -> Expr {
        if let Some(k) = spec.c_slots.iter().position(|&c| c == s) {
            subst[k].clone()
        } else {
            Expr::Slot(slot_map[s].unwrap_or(usize::MAX))
        }
    };
    for f in g.factors() {
        // Rewrite shift-invariant OrderedLogistic(eta, c_1..c_{K-1}) when every cutpoint is in
        // `spec.c_slots` and `eta` contains `+ b0`: since `c_k - eta = (d_k + b0) - (r + b0) = d_k - r`,
        // canceling `b0` algebraically removes `b0` from the likelihood scope so Stage-0 can
        // collapse `b0` analytically.
        if let FactorKind::OrderedLogistic { n_cat, .. } = f.kind
            && f.args.len() == n_cat
            && let Some(cut_indices) = (1..n_cat)
                .map(|j| match f.tape.nodes[f.args[j] as usize] {
                    TNode::Slot(s) => spec.c_slots.iter().position(|&c| c == s),
                    _ => None,
                })
                .collect::<Option<Vec<usize>>>()
            && let Some(eta_no_b0) =
                strip_additive_slot(&f.tape.nodes, f.args[0], spec.b0_slot, &f_sub)
        {
            let mut new_args = Vec::with_capacity(n_cat);
            new_args.push(eta_no_b0);
            for k in cut_indices {
                new_args.push(Expr::slot(d_offset + k));
            }
            let nf = FactorNode::new(f.label.clone(), f.kind.clone(), &new_args)?;
            sk.graph.add_compiled_factor(nf)?;
            continue;
        }
        let nf = f.substituted(&f_sub, &|s| slot_map[s])?;
        sk.graph.add_compiled_factor(nf)?;
    }

    let restorers: Vec<Restorer> = spec
        .c_slots
        .iter()
        .enumerate()
        .map(|(k, &in_slot)| Restorer::Substitution {
            in_slot,
            expr: subst[k].clone(),
        })
        .collect();

    decisions.push(PlanDecision::new(
        DecisionKind::ChartApplied,
        &spec.block_name,
        &format!(
            "intercept-collapse d_k = c_k - b0 ({} cutpoints, unit Jacobian)",
            spec.c_slots.len()
        ),
    ));

    let record = PassRecord::from_skeleton("intercept_collapse_chart", &sk, g, restorers);
    Ok((sk.graph, record))
}

/// Apply the `hmetad` ratio chart `(d', log M) -> (log d', log meta_d')` to a [`FactorGraph`].
///
/// Inverse substitution: `d' = exp(u_0)` and `log M = u_1 - u_0`, with exact triangular
/// Jacobian `log |det ∂(d', log M) / ∂(u_0, u_1)| = u_0`.
///
/// # Errors
/// Returns [`IrError::InvalidGraph`] or [`IrError::PlannerRefused`] if slot indices or
/// block types are invalid.
pub fn apply_ratio_chart(
    g: &FactorGraph,
    spec: &RatioChartSpec,
    decisions: &mut Vec<PlanDecision>,
) -> IrResult<(FactorGraph, PassRecord)> {
    if spec.d_prime_slot >= g.n_slots() || spec.log_m_slot >= g.n_slots() {
        return Err(IrError::InvalidGraph(
            "ratio chart slot index out of bounds".into(),
        ));
    }
    if spec.d_prime_slot == spec.log_m_slot {
        return Err(IrError::InvalidGraph(
            "d_prime_slot and log_m_slot must be distinct".into(),
        ));
    }
    let b_d = &g.blocks()[g.block_of_slot(spec.d_prime_slot).0];
    let b_m = &g.blocks()[g.block_of_slot(spec.log_m_slot).0];
    if !matches!(
        b_d.ty,
        VarType::Constrained(SupportConstraint::LowerBound(lo)) if lo == 0.0
    ) || b_d.con_dim != 1
    {
        return Err(IrError::PlannerRefused(
            "ratio chart requires scalar LowerBound(0.0) d' block".into(),
        ));
    }
    if !matches!(b_m.ty, VarType::Continuous) || b_m.con_dim != 1 {
        return Err(IrError::PlannerRefused(
            "ratio chart requires scalar Continuous log M block".into(),
        ));
    }

    let mut sk = skeleton(g, &|s| s == spec.d_prime_slot || s == spec.log_m_slot)?;
    let u0_block = sk
        .graph
        .add_block(&spec.log_d_prime_name, VarType::Continuous, &[], false)?;
    let u1_block =
        sk.graph
            .add_block(&spec.log_meta_d_prime_name, VarType::Continuous, &[], false)?;
    let u0_slot = sk.graph.blocks()[u0_block.0].con_offset;
    let u1_slot = sk.graph.blocks()[u1_block.0].con_offset;
    let slot_map = sk.slot_map.clone();

    let d_subst = Expr::slot(u0_slot).exp();
    let m_subst = Expr::slot(u1_slot) - Expr::slot(u0_slot);
    let f_sub = |s: usize| -> Expr {
        if s == spec.d_prime_slot {
            d_subst.clone()
        } else if s == spec.log_m_slot {
            m_subst.clone()
        } else {
            Expr::Slot(slot_map[s].unwrap_or(usize::MAX))
        }
    };
    for f in g.factors() {
        let nf = f.substituted(&f_sub, &|s| slot_map[s])?;
        sk.graph.add_compiled_factor(nf)?;
    }

    // Exact triangular log-Jacobian: det ∂(exp(u0), u1 - u0) / ∂(u0, u1) = exp(u0).
    sk.graph.add_compiled_factor(FactorNode::new(
        format!(
            "ratio_chart_jacobian[{},{}]",
            spec.log_d_prime_name, spec.log_meta_d_prime_name
        ),
        FactorKind::Expression,
        &[Expr::slot(u0_slot)],
    )?)?;

    let restorers = vec![
        Restorer::Substitution {
            in_slot: spec.d_prime_slot,
            expr: d_subst,
        },
        Restorer::Substitution {
            in_slot: spec.log_m_slot,
            expr: m_subst,
        },
    ];

    decisions.push(PlanDecision::new(
        DecisionKind::ChartApplied,
        &format!(
            "({}, {})",
            spec.log_d_prime_name, spec.log_meta_d_prime_name
        ),
        "ratio chart (d', log M) -> (log d', log meta_d') with exact triangular Jacobian u0",
    ));

    let record = PassRecord::from_skeleton("ratio_chart", &sk, g, restorers);
    Ok((sk.graph, record))
}

/// Apply the CP ↔ NCP analytical partial non-centering chart (`lambda*`) to a [`FactorGraph`].
///
/// Inverse substitution:
/// `theta[k] = loc_offset + loc_weight * mu + exp(lambda * s + beta_shift) * u[k]`
/// with exact triangular log-Jacobian `lambda * s + beta_shift` per child.
///
/// # Errors
/// Returns [`IrError::InvalidGraph`] or [`IrError::PlannerRefused`] if any rule is invalid.
pub fn apply_partial_non_center_chart(
    g: &FactorGraph,
    spec: &PartialNonCenterSpec,
    decisions: &mut Vec<PlanDecision>,
) -> IrResult<(FactorGraph, PassRecord)> {
    if spec.rules.is_empty() {
        return Err(IrError::InvalidGraph(
            "partial non-centering chart requires at least one rule".into(),
        ));
    }
    let mut child_slots = Vec::with_capacity(spec.rules.len());
    for (i, r) in spec.rules.iter().enumerate() {
        if r.child_slot >= g.n_slots() || r.scale_parent_slot >= g.n_slots() {
            return Err(IrError::InvalidGraph(
                "partial non-centering slot index out of bounds".into(),
            ));
        }
        if let Some(lp) = r.loc_parent_slot
            && lp >= g.n_slots()
        {
            return Err(IrError::InvalidGraph(
                "partial non-centering loc_parent_slot out of bounds".into(),
            ));
        }
        if !r.lambda.is_finite()
            || !r.beta_shift.is_finite()
            || !r.loc_weight.is_finite()
            || !r.loc_offset.is_finite()
        {
            return Err(IrError::InvalidGraph(
                "partial non-centering rule parameters must be finite".into(),
            ));
        }
        if child_slots.contains(&r.child_slot) {
            return Err(IrError::InvalidGraph(format!(
                "duplicate child_slot {} at rule {i}",
                r.child_slot
            )));
        }
        if !matches!(
            g.blocks()[g.block_of_slot(r.child_slot).0].ty,
            VarType::Continuous
        ) {
            return Err(IrError::PlannerRefused(
                "partial non-centering chart requires Continuous child slots".into(),
            ));
        }
        child_slots.push(r.child_slot);
    }
    for r in &spec.rules {
        if child_slots.contains(&r.scale_parent_slot)
            || r.loc_parent_slot
                .is_some_and(|lp| child_slots.contains(&lp))
        {
            return Err(IrError::PlannerRefused(
                "partial non-centering parent slot cannot also be a child slot in the same pass"
                    .into(),
            ));
        }
    }

    // Group child slots by their original source block so crossed plate families and
    // replicated/global metadata are preserved (never merged into one component).
    let mut source_blocks: Vec<(usize, Vec<usize>)> = Vec::new();
    for (rule_idx, r) in spec.rules.iter().enumerate() {
        let bid = g.block_of_slot(r.child_slot).0;
        if let Some((_, list)) = source_blocks.iter_mut().find(|(b, _)| *b == bid) {
            list.push(rule_idx);
        } else {
            source_blocks.push((bid, vec![rule_idx]));
        }
    }

    let mut sk = skeleton(g, &|s| child_slots.contains(&s))?;
    let mut u_slot_for_rule = vec![0usize; spec.rules.len()];
    let multi_source = source_blocks.len() > 1;
    for (bid, rule_indices) in &source_blocks {
        let orig = &g.blocks()[*bid];
        let name = if multi_source {
            format!("{}_{}", spec.block_name, orig.name)
        } else {
            spec.block_name.clone()
        };
        let u_block = sk.graph.add_block(
            &name,
            VarType::Continuous,
            &[rule_indices.len()],
            orig.replicated,
        )?;
        let u_offset = sk.graph.blocks()[u_block.0].con_offset;
        for (local_k, &rule_idx) in rule_indices.iter().enumerate() {
            u_slot_for_rule[rule_idx] = u_offset + local_k;
        }
    }
    let slot_map = sk.slot_map.clone();

    let mut subst = Vec::with_capacity(spec.rules.len());
    let mut jacs = Vec::with_capacity(spec.rules.len());
    for (k, r) in spec.rules.iter().enumerate() {
        let s_out = slot_map[r.scale_parent_slot].ok_or_else(|| {
            IrError::InvalidGraph("scale_parent_slot unexpectedly dropped".into())
        })?;
        let log_scale = Expr::c(r.lambda) * Expr::slot(s_out) + Expr::c(r.beta_shift);
        let loc = match r.loc_parent_slot {
            Some(lp) => {
                let lp_out = slot_map[lp].ok_or_else(|| {
                    IrError::InvalidGraph("loc_parent_slot unexpectedly dropped".into())
                })?;
                Expr::c(r.loc_offset) + Expr::c(r.loc_weight) * Expr::slot(lp_out)
            }
            None => Expr::c(r.loc_offset),
        };
        subst.push(loc + log_scale.clone().exp() * Expr::slot(u_slot_for_rule[k]));
        jacs.push(log_scale);
    }

    let f_sub = |s: usize| -> Expr {
        if let Some(k) = child_slots.iter().position(|&c| c == s) {
            subst[k].clone()
        } else {
            Expr::Slot(slot_map[s].unwrap_or(usize::MAX))
        }
    };
    for f in g.factors() {
        let nf = f.substituted(&f_sub, &|s| slot_map[s])?;
        sk.graph.add_compiled_factor(nf)?;
    }

    let mut restorers = Vec::with_capacity(spec.rules.len());
    for (k, r) in spec.rules.iter().enumerate() {
        sk.graph.add_compiled_factor(FactorNode::new(
            format!("pnc_chart_jacobian[{k}]"),
            FactorKind::Expression,
            &[jacs[k].clone()],
        )?)?;
        restorers.push(Restorer::Substitution {
            in_slot: r.child_slot,
            expr: subst[k].clone(),
        });
    }

    decisions.push(PlanDecision::new(
        DecisionKind::ChartApplied,
        &spec.block_name,
        &format!(
            "partial non-centering chart applied to {} children (exact triangular Jacobian)",
            spec.rules.len()
        ),
    ));

    let record = PassRecord::from_skeleton("partial_non_center_chart", &sk, g, restorers);
    Ok((sk.graph, record))
}

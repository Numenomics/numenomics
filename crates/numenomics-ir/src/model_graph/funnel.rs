//! Structural funnel edge extraction and Kahn topological ordering.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::Arc;

use crate::graph::{Expr, FactorGraph, FactorKind, LocalTape, TNode, UnOp};

use super::expr::{
    FastHash, collect_additive, expr_slots, looks_like_data_likelihood_residual,
    probe_phi_finite_with, prove_strictly_negative, prove_strictly_positive, simplify_expr,
    simplify_ln, tape_may_contain_square, tape_root_to_unc_expr,
};
use super::scalar_expr::{CompiledScalarExpr, StructuralFunnelEdge, TapeScratch};

// =======================================================================================
// Funnel extraction
// =======================================================================================

/// Replace every `AssertPosFinite(_)` domain witness in `e` with the `0.0` it evaluates to
/// inside the support, memoizing over shared `Arc<Expr>` nodes so DAGs stay linear-time.
///
/// Sound only for *detecting* a change of coordinates. Anything that evaluates a density,
/// or integrates a coordinate out of one, must keep its witnesses: they define its support.
pub(super) fn strip_guards(e: &Expr) -> Expr {
    fn go(e: &Expr, memo: &mut HashMap<*const Expr, Arc<Expr>, FastHash>) -> Arc<Expr> {
        let key = std::ptr::from_ref(e);
        if let Some(cached) = memo.get(&key) {
            return Arc::clone(cached);
        }
        let res = Arc::new(match e {
            Expr::Un(UnOp::AssertPosFinite, _) => Expr::Const(0.0),
            Expr::Un(op, a) => Expr::Un(*op, go(a, memo)),
            Expr::Bin(op, a, b) => Expr::Bin(*op, go(a, memo), go(b, memo)),
            Expr::Const(_) | Expr::Slot(_) | Expr::Hole => e.clone(),
        });
        memo.insert(key, Arc::clone(&res));
        res
    }
    // Root `e` stays borrowed for the entire call, so every pointer in `memo` remains live.
    let mut memo: HashMap<*const Expr, Arc<Expr>, FastHash> = HashMap::default();
    let arc = go(e, &mut memo);
    drop(memo);
    Arc::try_unwrap(arc).unwrap_or_else(|a| (*a).clone())
}

/// Guard-free, simplified view of a factor argument in unconstrained coordinates.
///
/// Native lowering emits `a / b` as `guard(b) + guard(a / b) + a / b`; left in place, those
/// witnesses hide the affine and square structure funnel detection matches on. Dropping them
/// is sound here because a funnel edge only changes coordinates (with its own Jacobian): the
/// density evaluated through it is still the guarded one. Do NOT use this for Schur or
/// Woodbury certification, which eliminate coordinates from the density itself.
fn funnel_view(graph: &FactorGraph, tape: &LocalTape, root: u32) -> Option<Expr> {
    tape_root_to_unc_expr(graph, tape, root).map(|e| simplify_expr(&strip_guards(&e)))
}

#[derive(Clone, Debug)]
struct CandidateSqTerm {
    neg_two_w: Expr,
    inner: Expr,
}

#[allow(clippy::too_many_lines)]
pub(super) fn extract_funnel_edges(graph: &FactorGraph) -> Vec<StructuralFunnelEdge> {
    let dim = graph.dim();
    let probe_u1: Vec<f64> = (0..dim).map(|i| 0.13 + 0.017 * ((i % 7) as f64)).collect();
    let probe_u2: Vec<f64> = (0..dim).map(|i| -0.21 + 0.023 * ((i % 5) as f64)).collect();
    let mut probe_scratch = TapeScratch::default();

    let mut edges_by_child: BTreeMap<usize, StructuralFunnelEdge> = BTreeMap::new();
    let mut sq_terms: Vec<CandidateSqTerm> = Vec::new();

    // Pass 1: native `FactorKind::Normal` factors.
    for f in graph.factors() {
        match &f.kind {
            FactorKind::Normal if f.args.len() == 3 => {
                let Some(Expr::Slot(c)) = funnel_view(graph, &f.tape, f.args[0]) else {
                    continue;
                };
                if edges_by_child.contains_key(&c) {
                    continue;
                }
                let (Some(mu_s), Some(sig_s)) = (
                    funnel_view(graph, &f.tape, f.args[1]),
                    funnel_view(graph, &f.tape, f.args[2]),
                ) else {
                    continue;
                };
                let phi_s = simplify_ln(&sig_s);
                let mu_deps = expr_slots(&mu_s);
                let phi_deps = expr_slots(&phi_s);
                if phi_deps.is_empty() || phi_deps.contains(&c) || mu_deps.contains(&c) {
                    continue;
                }
                let log_scale_expr = CompiledScalarExpr::from_expr(&phi_s);
                if !probe_phi_finite_with(&log_scale_expr, &probe_u1, &probe_u2, &mut probe_scratch)
                {
                    continue;
                }
                let loc_expr =
                    (mu_s.as_const() != Some(0.0)).then(|| CompiledScalarExpr::from_expr(&mu_s));
                let mut parents: Vec<usize> = phi_deps;
                parents.extend(mu_deps);
                parents.sort_unstable();
                parents.dedup();
                edges_by_child.insert(
                    c,
                    StructuralFunnelEdge {
                        child: c,
                        parents,
                        loc_expr,
                        log_scale_expr,
                        requires_affine_peel: false,
                    },
                );
            }
            FactorKind::Expression if f.args.len() == 1 => {
                if !tape_may_contain_square(&f.tape) {
                    continue;
                }
                let Some(e_u) = funnel_view(graph, &f.tape, f.args[0]) else {
                    continue;
                };
                let mut terms = Vec::new();
                if !collect_additive(&e_u, Expr::c(1.0), &mut terms) {
                    continue;
                }
                for t in terms {
                    if !t.is_sq {
                        continue;
                    }
                    let w = simplify_expr(&t.weight);
                    if !prove_strictly_negative(&w) {
                        continue;
                    }
                    let neg_two_w = simplify_expr(&(Expr::c(-2.0) * w));
                    if !prove_strictly_positive(&neg_two_w) {
                        continue;
                    }
                    sq_terms.push(CandidateSqTerm {
                        neg_two_w,
                        inner: simplify_expr(&t.payload),
                    });
                }
            }
            _ => {}
        }
    }

    // Identify coordinates with an explicit constant-scale prior (e.g. `mu ~ N(0, 2)`) or
    // shared across multiple hierarchical squared terms so they are treated as location
    // parents rather than competing child candidates in `theta_j - mu`.
    let mut const_prior_slots: BTreeSet<usize> = BTreeSet::new();
    for f in graph.factors() {
        match &f.kind {
            FactorKind::Normal if f.args.len() == 3 => {
                if let (Some(Expr::Slot(c)), Some(sig_s)) = (
                    funnel_view(graph, &f.tape, f.args[0]),
                    funnel_view(graph, &f.tape, f.args[2]),
                ) && expr_slots(&sig_s).is_empty()
                {
                    const_prior_slots.insert(c);
                }
            }
            FactorKind::StdNormal if f.args.len() == 1 => {
                if let Some(Expr::Slot(c)) = funnel_view(graph, &f.tape, f.args[0]) {
                    const_prior_slots.insert(c);
                }
            }
            _ => {}
        }
    }
    let mut sq_slot_counts: BTreeMap<usize, usize> = BTreeMap::new();
    let mut single_slot_scale_children: BTreeSet<usize> = BTreeSet::new();
    // Precompute tape + joint affine decomposition once per `CandidateSqTerm` to avoid
    // rebuilding tapes or repeating per-slot `tape.affine` sweeps on wide linear predictors.
    struct JointSqInfo {
        /// `(slot, simplified_coeff, coeff_is_nonzero_sign)`
        terms: Vec<(usize, Expr, bool)>,
        /// Nonzero constant offset forces `looks_like_data_likelihood_residual(&rest)` to be
        /// `true` whenever at least one other nonzero-coefficient slot remains in `rest`.
        offset_nonzero_const: bool,
        nonzero_term_count: usize,
    }
    struct PreparedSqTerm {
        tape: LocalTape,
        root: u32,
        slots: Vec<usize>,
        linear_slots: BTreeSet<usize>,
        joint: Option<JointSqInfo>,
    }
    let mut slot_to_pos: Vec<Option<usize>> = vec![None; dim];
    let mut prepared: Vec<PreparedSqTerm> = Vec::with_capacity(sq_terms.len());
    for st in &sq_terms {
        let slots = expr_slots(&st.inner);
        let w_slots = expr_slots(&st.neg_two_w);
        let mut tape = LocalTape::new();
        let root = tape.push_expr(&st.inner);

        // Single-pass joint affine attempt over all `slots` in `st.inner` (Affine Restriction Lemma).
        for (pos, &s) in slots.iter().enumerate() {
            if s < dim {
                slot_to_pos[s] = Some(pos);
            }
        }
        let mut joint_tape = tape.clone();
        let joint_form = if slots.is_empty() {
            None
        } else {
            joint_tape.affine(root, &|s| slot_to_pos.get(s).copied().flatten())
        };
        for &s in &slots {
            if s < dim {
                slot_to_pos[s] = None;
            }
        }

        let joint = joint_form.map(|jf| {
            let offset_expr = match joint_tape.nodes[jf.offset as usize] {
                TNode::Const(x) => Expr::Const(x),
                _ => simplify_expr(&joint_tape.to_expr(jf.offset)),
            };
            let offset_val = match offset_expr {
                Expr::Const(x) => x,
                _ => offset_expr.eval_f64(&|_| 0.0),
            };
            let offset_nonzero_const = (matches!(offset_expr, Expr::Const(_))
                || expr_slots(&offset_expr).is_empty())
                && offset_val.is_finite()
                && offset_val.abs() > 0.0;
            // Fast path: when offset is a nonzero constant and >= 2 terms have nonzero constant
            // coefficients, every candidate's residual is guaranteed to look like a data
            // likelihood residual, so we can skip building Exprs for the remaining terms.
            if offset_nonzero_const && jf.terms.len() >= 2 {
                let mut nz = 0usize;
                for &(_, cnode) in &jf.terms {
                    let is_nz = match joint_tape.nodes[cnode as usize] {
                        TNode::Const(v) => v != 0.0,
                        _ => simplify_expr(&joint_tape.to_expr(cnode)).as_const() != Some(0.0),
                    };
                    if is_nz {
                        nz += 1;
                        if nz >= 2 {
                            return JointSqInfo {
                                terms: Vec::new(),
                                offset_nonzero_const: true,
                                nonzero_term_count: nz,
                            };
                        }
                    }
                }
            }
            let mut terms = Vec::with_capacity(jf.terms.len());
            let mut nonzero_term_count = 0usize;
            for &(pos, cnode) in &jf.terms {
                let s = slots[pos];
                let (ce, is_nz, ok_sign) = if let TNode::Const(v) = joint_tape.nodes[cnode as usize]
                {
                    let nz = v != 0.0;
                    (Expr::Const(v), nz, v.is_finite() && nz)
                } else {
                    let ce = simplify_expr(&joint_tape.to_expr(cnode));
                    let nz = ce.as_const() != Some(0.0);
                    let ok = nz && (prove_strictly_positive(&ce) || prove_strictly_negative(&ce));
                    (ce, nz, ok)
                };
                if is_nz {
                    nonzero_term_count += 1;
                }
                terms.push((s, ce, ok_sign));
            }
            JointSqInfo {
                terms,
                offset_nonzero_const,
                nonzero_term_count,
            }
        });

        // A single-slot squared term with constant weight and ZERO offset (e.g. `-0.5 * (mu / 2)^2`)
        // marks `mu` as having a constant-scale prior (avoiding data likelihoods like `(theta_j - y_bar_j)^2`).
        if slots.len() == 1 && w_slots.is_empty() {
            let c = slots[0];
            if let Some(j) = &joint {
                if j.terms.len() == 1
                    && expr_slots(&j.terms[0].1).is_empty()
                    && !j.offset_nonzero_const
                    && simplify_expr(&st.inner).eval_f64(&|_| 0.0) == 0.0
                {
                    let mut t = tape.clone();
                    if let Some(form) = t.affine(root, &|s| (s == c).then_some(0))
                        && form.terms.len() == 1
                        && expr_slots(&simplify_expr(&t.to_expr(form.terms[0].1))).is_empty()
                        && simplify_expr(&t.to_expr(form.offset)).as_const() == Some(0.0)
                    {
                        const_prior_slots.insert(c);
                    }
                }
            } else {
                let mut t = tape.clone();
                if let Some(form) = t.affine(root, &|s| (s == c).then_some(0))
                    && form.terms.len() == 1
                    && expr_slots(&simplify_expr(&t.to_expr(form.terms[0].1))).is_empty()
                    && simplify_expr(&t.to_expr(form.offset)).as_const() == Some(0.0)
                {
                    const_prior_slots.insert(c);
                }
            }
        }
        let mut linear_slots = BTreeSet::new();
        // A term with exactly 1 linear slot and a parameter-dependent scale (e.g. `gh / sg`)
        // identifies a genuine marginal child even if a downstream Cholesky term references it.
        let inner_is_data_lik = if let Some(j) = &joint {
            !slots.is_empty() && j.offset_nonzero_const
        } else {
            looks_like_data_likelihood_residual(&st.inner)
        };
        if !inner_is_data_lik {
            if let Some(j) = &joint {
                for &(s, _, _) in &j.terms {
                    linear_slots.insert(s);
                }
            } else {
                for &s in &slots {
                    let mut t = tape.clone();
                    if t.affine(root, &|x| (x == s).then_some(0))
                        .is_some_and(|f| f.terms.len() == 1)
                    {
                        linear_slots.insert(s);
                    }
                }
            }
            if linear_slots.len() == 1 && (!w_slots.is_empty() || slots.len() >= 2) {
                let only = *linear_slots.iter().next().expect("len == 1");
                single_slot_scale_children.insert(only);
            }
            if linear_slots.len() >= 2 {
                for &s in &linear_slots {
                    *sq_slot_counts.entry(s).or_insert(0) += 1;
                }
            }
        }
        prepared.push(PreparedSqTerm {
            tape,
            root,
            slots,
            linear_slots,
            joint,
        });
    }

    // Pass 2a & 2b: Expression squared terms.
    // Pass 2a accepts terms with exactly 1 unclaimed affine candidate slot (treating
    // constant-prior / multi-child shared slots as location parents rather than competing
    // children). Pass 2b then accepts terms whose residual references already-claimed
    // children (e.g., Cholesky dyadic pairs!).
    for allow_claimed_refs in [false, true] {
        for (st, prep) in sq_terms.iter().zip(prepared.iter()) {
            let slots = &prep.slots;
            if slots.is_empty() {
                continue;
            }
            let is_location_parent = |s: usize| -> bool {
                !single_slot_scale_children.contains(&s)
                    && (const_prior_slots.contains(&s)
                        || sq_slot_counts.get(&s).copied().unwrap_or(0) > 1)
            };

            let mut valid_candidates: Vec<(usize, Expr, Expr)> = Vec::new();
            if let Some(j) = &prep.joint {
                // Joint-affine fast path (Affine Restriction Lemma):
                // If offset is a nonzero constant and >= 2 nonzero terms exist, every candidate's
                // residual still has both the nonzero constant and another parameter slot, so
                // `looks_like_data_likelihood_residual(&rest)` is guaranteed true for all slots.
                if j.offset_nonzero_const && j.nonzero_term_count >= 2 {
                    continue;
                }
                // Pre-count non-parent / unclaimed linear slots for O(1) multi-candidate skip.
                let mut non_parent_linear_count = 0usize;
                let mut unclaimed_non_parent_linear_count = 0usize;
                for &(s, ref ce, _) in &j.terms {
                    if ce.as_const() != Some(0.0)
                        && prep.linear_slots.contains(&s)
                        && !is_location_parent(s)
                    {
                        non_parent_linear_count += 1;
                        if !edges_by_child.contains_key(&s) {
                            unclaimed_non_parent_linear_count += 1;
                        }
                    }
                }
                if (!allow_claimed_refs && non_parent_linear_count >= 2)
                    || (allow_claimed_refs && unclaimed_non_parent_linear_count >= 2)
                {
                    continue;
                }
                let mut surviving_c: Option<usize> = None;
                let mut multiple = false;
                for &(c, ref ce, ok_sign) in &j.terms {
                    if !ok_sign || edges_by_child.contains_key(&c) || is_location_parent(c) {
                        continue;
                    }
                    let c_in_lin = ce.as_const() != Some(0.0) && prep.linear_slots.contains(&c);
                    let other_bad = if allow_claimed_refs {
                        unclaimed_non_parent_linear_count > usize::from(c_in_lin)
                    } else {
                        non_parent_linear_count > usize::from(c_in_lin)
                    };
                    if other_bad {
                        continue;
                    }
                    if surviving_c.is_some() {
                        multiple = true;
                        break;
                    }
                    surviving_c = Some(c);
                }
                if multiple {
                    continue;
                }
                if let Some(c) = surviving_c {
                    let mut tape = prep.tape.clone();
                    if let Some(form) = tape.affine(prep.root, &|s| (s == c).then_some(0))
                        && form.terms.len() == 1
                    {
                        let coeff = simplify_expr(&tape.to_expr(form.terms[0].1));
                        let rest = simplify_expr(&tape.to_expr(form.offset));
                        if coeff.as_const() != Some(0.0)
                            && (prove_strictly_positive(&coeff) || prove_strictly_negative(&coeff))
                            && !looks_like_data_likelihood_residual(&rest)
                        {
                            let rest_slots = expr_slots(&rest);
                            let other_conflict = if allow_claimed_refs {
                                rest_slots.iter().any(|&s| {
                                    !edges_by_child.contains_key(&s)
                                        && !is_location_parent(s)
                                        && prep.linear_slots.contains(&s)
                                })
                            } else {
                                rest_slots.iter().any(|&s| {
                                    !is_location_parent(s) && prep.linear_slots.contains(&s)
                                })
                            };
                            if !other_conflict {
                                valid_candidates.push((c, coeff, rest));
                            }
                        }
                    }
                }
            } else {
                for &c in slots {
                    if edges_by_child.contains_key(&c) || is_location_parent(c) {
                        continue;
                    }
                    let mut tape = prep.tape.clone();
                    let root = prep.root;
                    let wi = |s: usize| (s == c).then_some(0);
                    let Some(form) = tape.affine(root, &wi) else {
                        continue;
                    };
                    if form.terms.len() != 1 {
                        continue;
                    }
                    let coeff = simplify_expr(&tape.to_expr(form.terms[0].1));
                    let rest = simplify_expr(&tape.to_expr(form.offset));
                    if coeff.as_const() == Some(0.0) {
                        continue;
                    }
                    if !(prove_strictly_positive(&coeff) || prove_strictly_negative(&coeff)) {
                        continue;
                    }
                    if looks_like_data_likelihood_residual(&rest) {
                        continue;
                    }
                    let rest_slots = expr_slots(&rest);
                    if allow_claimed_refs {
                        let other_unclaimed = rest_slots.iter().any(|&s| {
                            !edges_by_child.contains_key(&s)
                                && !is_location_parent(s)
                                && prep.linear_slots.contains(&s)
                        });
                        if other_unclaimed {
                            continue;
                        }
                    } else {
                        let has_other_candidate = rest_slots
                            .iter()
                            .any(|&s| !is_location_parent(s) && prep.linear_slots.contains(&s));
                        if has_other_candidate {
                            continue;
                        }
                    }
                    valid_candidates.push((c, coeff, rest));
                    if valid_candidates.len() > 1 {
                        break;
                    }
                }
            }
            if valid_candidates.len() != 1 {
                continue;
            }
            let (c, coeff, rest) = valid_candidates.pop().expect("len == 1");
            let abs_coeff = if prove_strictly_positive(&coeff) {
                coeff.clone()
            } else {
                simplify_expr(&-coeff.clone())
            };
            let phi_expr = simplify_expr(
                &(Expr::c(-0.5) * simplify_ln(&st.neg_two_w) - simplify_ln(&abs_coeff)),
            );
            let phi_deps = expr_slots(&phi_expr);
            if phi_deps.is_empty() || phi_deps.contains(&c) {
                continue;
            }
            let log_scale_expr = CompiledScalarExpr::from_expr(&phi_expr);
            if !probe_phi_finite_with(&log_scale_expr, &probe_u1, &probe_u2, &mut probe_scratch) {
                continue;
            }
            let (loc_expr, mu_deps) = if rest.as_const() == Some(0.0) {
                (None, Vec::new())
            } else {
                let mu = simplify_expr(&(-rest / coeff));
                let deps = expr_slots(&mu);
                if deps.contains(&c) {
                    continue;
                }
                (Some(CompiledScalarExpr::from_expr(&mu)), deps)
            };
            let mut parents = phi_deps;
            parents.extend(mu_deps);
            parents.sort_unstable();
            parents.dedup();
            edges_by_child.insert(
                c,
                StructuralFunnelEdge {
                    child: c,
                    parents,
                    loc_expr,
                    log_scale_expr,
                    requires_affine_peel: false,
                },
            );
        }
    }

    // Kahn's algorithm to guarantee a strict topological DAG order (dropping any cycles).
    kahn_topological_sort(&edges_by_child)
}

fn kahn_topological_sort(
    edges_by_child: &BTreeMap<usize, StructuralFunnelEdge>,
) -> Vec<StructuralFunnelEdge> {
    let mut indeg: BTreeMap<usize, usize> = BTreeMap::new();
    let mut dependents: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (&c, e) in edges_by_child {
        let mut d = 0usize;
        for &p in &e.parents {
            if edges_by_child.contains_key(&p) {
                d += 1;
                dependents.entry(p).or_default().push(c);
            }
        }
        indeg.insert(c, d);
    }
    let mut queue: VecDeque<usize> = indeg
        .iter()
        .filter_map(|(&c, &d)| (d == 0).then_some(c))
        .collect();
    let mut ordered = Vec::with_capacity(edges_by_child.len());
    while let Some(c) = queue.pop_front() {
        if let Some(edge) = edges_by_child.get(&c) {
            ordered.push(edge.clone());
        }
        if let Some(deps) = dependents.get(&c) {
            for &child in deps {
                if let Some(d) = indeg.get_mut(&child) {
                    *d -= 1;
                    if *d == 0 {
                        queue.push_back(child);
                    }
                }
            }
        }
    }
    ordered
}

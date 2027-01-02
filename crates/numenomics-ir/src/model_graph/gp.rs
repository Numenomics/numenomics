//! Exact uncollapsed-GP marginal collapse extraction.

use std::collections::{BTreeMap, BTreeSet};

use crate::compiled_density::CompiledDensity;
use crate::graph::{Expr, FactorGraph, FactorKind, LocalTape};
use crate::schema::{SupportConstraint, VarType};
use crate::stan_mir::RawUncollapsedGp;

use super::expr::{expr_slots, simplify_expr, tape_root_to_unc_expr};
use super::scalar_expr::CompiledScalarExpr;
use super::specs::UncollapsedGpSpec;

// =======================================================================================
// Exact uncollapsed-GP marginal collapse extraction
// =======================================================================================

/// Convert an expression over constrained `FactorGraph` slots into an expression over
/// unconstrained `core_coords` (`0..core_pos.len()`). Returns `None` if any slot maps
/// outside `core_pos` or belongs to a non-elementwise transform block.
fn expr_to_unc_core(
    graph: &FactorGraph,
    expr: &Expr,
    core_pos: &BTreeMap<usize, usize>,
) -> Option<Expr> {
    let mut tape = LocalTape::new();
    let root = tape.push_expr(expr);
    let unc = tape_root_to_unc_expr(graph, &tape, root)?;
    let slots = expr_slots(&unc);
    if !slots.iter().all(|c| core_pos.contains_key(c)) {
        return None;
    }
    Some(simplify_expr(&unc.map_slots(&|c| core_pos[&c])))
}

/// Build an [`UncollapsedGpSpec`] from a single raw uncollapsed-GP likelihood candidate,
/// verifying:
/// 1. Every latent `z_gp[i]` is unconstrained continuous and carries exact `StdNormal` prior.
/// 2. No other non-GP factor touches any `z_gp[i]` and no other `OpaqueLeaf` exists.
/// 3. All kernel / mean / noise expressions depend solely on `core_coords`.
/// 4. The residual core prior graph compiles cleanly to a [`CompiledDensity`].
pub(super) fn extract_uncollapsed_gp(
    graph: &FactorGraph,
    raws: &[RawUncollapsedGp],
    requires_affine_peel: bool,
) -> Option<UncollapsedGpSpec> {
    if raws.len() != 1 {
        return None;
    }
    let raw = &raws[0];
    let n = raw.n_obs;
    let dim = graph.dim();
    if !(4..=512).contains(&n)
        || n >= dim
        || raw.z_slots.len() != n
        || raw.sq_dist.len() != n * n
        || raw.diag_jitter.len() != n
        || raw.residual_offset.len() != n
        || raw.opaque_factor_idx >= graph.factors().len()
    {
        return None;
    }
    // Map latent slots `z_slots` to distinct unconstrained continuous coordinates.
    let mut elim_coords = Vec::with_capacity(n);
    let mut elim_set = BTreeSet::new();
    for &s in &raw.z_slots {
        if s >= graph.n_slots() {
            return None;
        }
        let blk = &graph.blocks()[graph.block_of_slot(s).0];
        if !matches!(blk.ty, VarType::Continuous) {
            return None;
        }
        let coord = blk.unc_offset + (s - blk.con_offset);
        if coord >= dim || !elim_set.insert(coord) {
            return None;
        }
        elim_coords.push(coord);
    }
    let core_coords: Vec<usize> = (0..dim).filter(|c| !elim_set.contains(c)).collect();
    if core_coords.is_empty() {
        return None;
    }
    let core_pos: BTreeMap<usize, usize> = core_coords
        .iter()
        .enumerate()
        .map(|(i, &c)| (c, i))
        .collect();

    // Verify exact `StdNormal(z_gp[i])` prior on every eliminated coordinate, and ensure
    // no other factor touches `elim_coords` and no other `OpaqueLeaf` exists.
    let mut std_normal_seen = vec![false; n];
    let mut std_normal_factors = BTreeSet::new();
    let elim_local: BTreeMap<usize, usize> = elim_coords
        .iter()
        .enumerate()
        .map(|(i, &c)| (c, i))
        .collect();

    for (fi, f) in graph.factors().iter().enumerate() {
        if fi == raw.opaque_factor_idx {
            if !matches!(
                f.kind,
                FactorKind::OpaqueLeaf(_) | FactorKind::CompiledOpaque(_)
            ) {
                return None;
            }
            continue;
        }
        if matches!(
            f.kind,
            FactorKind::OpaqueLeaf(_) | FactorKind::CompiledOpaque(_)
        ) {
            return None;
        }
        let touches_elim = f.scope.iter().any(|c| elim_set.contains(c));
        if touches_elim {
            if matches!(f.kind, FactorKind::StdNormal)
                && f.args.len() == 1
                && let Some(Expr::Slot(c)) =
                    tape_root_to_unc_expr(graph, &f.tape, f.args[0]).map(|e| simplify_expr(&e))
                && let Some(&local_i) = elim_local.get(&c)
                && !std_normal_seen[local_i]
            {
                std_normal_seen[local_i] = true;
                std_normal_factors.insert(fi);
            } else {
                return None;
            }
        }
    }
    if std_normal_seen.iter().any(|&seen| !seen) {
        return None;
    }

    // Compile kernel, scaling, offset, and noise expressions in unconstrained `core_coords`.
    let r_scale_expr =
        CompiledScalarExpr::from_expr(&expr_to_unc_core(graph, &raw.r_scale, &core_pos)?);
    let r_rate_expr =
        CompiledScalarExpr::from_expr(&expr_to_unc_core(graph, &raw.r_rate, &core_pos)?);
    let alpha_expr =
        CompiledScalarExpr::from_expr(&expr_to_unc_core(graph, &raw.alpha, &core_pos)?);
    let sigma2_expr =
        CompiledScalarExpr::from_expr(&expr_to_unc_core(graph, &raw.sigma2, &core_pos)?);
    let mut residual_offset_exprs = Vec::with_capacity(n);
    for off in &raw.residual_offset {
        residual_offset_exprs.push(CompiledScalarExpr::from_expr(&expr_to_unc_core(
            graph, off, &core_pos,
        )?));
    }

    // Assemble the core-only prior `FactorGraph` over unconstrained `core_coords` (`0..c`),
    // adding elementwise transform Jacobians for any constrained core parameters.
    let mut core_prior_graph = FactorGraph::new();
    core_prior_graph
        .add_block("u_core", VarType::Continuous, &[core_coords.len()], false)
        .ok()?;
    for (j, &c) in core_coords.iter().enumerate() {
        let blk = &graph.blocks()[graph.block_of_coord(c).0];
        let jac_expr = match blk.ty {
            VarType::Continuous => None,
            VarType::Constrained(
                SupportConstraint::LowerBound(_) | SupportConstraint::UpperBound(_),
            ) => Some(Expr::Slot(j)),
            VarType::Constrained(SupportConstraint::Bounded { lo, hi }) => {
                let width = hi - lo;
                if !(width > 0.0 && width.is_finite()) {
                    return None;
                }
                let y = Expr::Slot(j);
                Some(Expr::c(width.ln()) - (-y.clone()).softplus() - y.softplus())
            }
            _ => return None,
        };
        if let Some(je) = jac_expr {
            core_prior_graph
                .add_factor(format!("core_jacobian[{j}]"), FactorKind::Expression, &[je])
                .ok()?;
        }
    }
    for (fi, f) in graph.factors().iter().enumerate() {
        if fi == raw.opaque_factor_idx || std_normal_factors.contains(&fi) {
            continue;
        }
        let mut mapped_args = Vec::with_capacity(f.args.len());
        for &arg in &f.args {
            let unc = tape_root_to_unc_expr(graph, &f.tape, arg)?;
            let slots = expr_slots(&unc);
            if !slots.iter().all(|c| core_pos.contains_key(c)) {
                return None;
            }
            mapped_args.push(simplify_expr(&unc.map_slots(&|c| core_pos[&c])));
        }
        core_prior_graph
            .add_factor(f.label.clone(), f.kind.clone(), &mapped_args)
            .ok()?;
    }

    // Verify the core prior graph compiles cleanly before advertising the spec.
    if CompiledDensity::compile(&core_prior_graph).is_err() {
        return None;
    }

    Some(UncollapsedGpSpec {
        n_obs: n,
        elim_coords,
        core_coords,
        sq_dist: raw.sq_dist.clone(),
        diag_jitter: raw.diag_jitter.clone(),
        r_scale_expr,
        r_rate_expr,
        alpha_expr,
        residual_offset_exprs,
        sigma2_expr,
        includes_normal_norm: raw.includes_normal_norm,
        core_prior_graph,
        requires_affine_peel,
    })
}

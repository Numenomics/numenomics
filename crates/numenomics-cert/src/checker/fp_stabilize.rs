//! Pass 1 floating-point stabilization (`FpStabilize`) certificate verifier.

use super::frame::{CertError, FrameDetVars, ensure_frame_preserved};
use crate::cert::FpStabilizeWitness;
use crate::fp::{bitwise_eq_tainted_exprs, map_factor_exprs, zip_children, zip_expr_children};
use numenomics_model::{Constrained, Density, ExprId};
use std::collections::BTreeMap;

/// Verifies that `post` is `pre` with the expressions in `w.sites` replaced, and nothing else.
///
/// Walks the pairs `old -> new` that the factors and deterministic definitions put in
/// correspondence. Each pair is one of three: a site, whose two sides must match its rule; the
/// same expression, with no site below it; or a copy of the old node over corresponding children.
pub(super) fn verify_fp_stabilize(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    w: &FpStabilizeWitness,
) -> Result<(), CertError> {
    let invalid = |message: String| CertError::InvalidFpStabilize(message);

    // 1. Every site is listed once and introduces a fresh expression.
    if w.sites.is_empty() {
        return Err(CertError::VacuousRewrite(
            "fp_stabilize witness lists no site".into(),
        ));
    }
    let eq_tainted = bitwise_eq_tainted_exprs(pre);
    let mut sites = BTreeMap::new();
    for site in &w.sites {
        if (site.new_expr.0 as usize) < pre.exprs.len() {
            return Err(invalid(format!("{:?} is not fresh", site.new_expr)));
        }
        if eq_tainted.contains(&site.old_expr) {
            return Err(invalid(format!(
                "{:?} feeds a bitwise equality/inequality comparison and cannot be rewritten",
                site.old_expr
            )));
        }
        if sites.insert(site.old_expr, site).is_some() {
            return Err(invalid(format!("duplicate site {:?}", site.old_expr)));
        }
    }

    // 2. Only expressions change.
    if post.state_vars != pre.state_vars {
        return Err(CertError::SurvivingStateMismatch);
    }
    ensure_frame_preserved(pre, post, FrameDetVars::VerifiedByPass, invalid)?;

    // 3. Factors and deterministic definitions agree up to the expressions they refer to.
    let mut pending = BTreeMap::new();
    if post.factors.len() != pre.factors.len() {
        return Err(CertError::InvalidPostFactors(
            "post.factors count mismatch for fp_stabilize".into(),
        ));
    }
    for (old, new) in pre.factors.iter().zip(&post.factors) {
        let pairs = zip_children(old, new, map_factor_exprs).ok_or_else(|| {
            CertError::InvalidPostFactors(format!("factor {:?} altered by fp_stabilize", old.id))
        })?;
        for (old_expr, new_expr) in pairs {
            relate(&mut pending, old_expr, new_expr)?;
        }
    }
    if post.deterministic_vars.len() != pre.deterministic_vars.len() {
        return Err(invalid("deterministic variable count mismatch".into()));
    }
    for (old, new) in pre.deterministic_vars.iter().zip(&post.deterministic_vars) {
        let mut expected = old.clone();
        expected.init = new.init;
        if expected != *new || old.init.is_some() != new.init.is_some() {
            return Err(invalid(format!(
                "deterministic variable `{}` altered",
                old.name
            )));
        }
        if let (Some(old_expr), Some(new_expr)) = (old.init, new.init) {
            relate(&mut pending, old_expr, new_expr)?;
        }
    }

    // 4. Resolve the pairs from the highest old expression down. Operands precede their node in
    //    the arena, so a pair is complete when it is reached, and the walk terminates.
    while let Some((old, new)) = pending.pop_last() {
        let (Some(old_node), Some(new_node)) = (pre.exprs.get(old), post.exprs.get(new)) else {
            return Err(invalid(format!("dangling pair {old:?} -> {new:?}")));
        };
        let pairs: Vec<(ExprId, ExprId)> = if let Some(site) = sites.remove(&old) {
            if site.new_expr != new {
                return Err(invalid(format!(
                    "{old:?} is replaced by {new:?}, not by its certified {:?}",
                    site.new_expr
                )));
            }
            let lhs = site.rule.match_lhs(pre, old).ok_or_else(|| {
                invalid(format!(
                    "{old:?} does not match the pattern of {:?}",
                    site.rule
                ))
            })?;
            let rhs = site.rule.match_rhs(post, new).ok_or_else(|| {
                invalid(format!("{new:?} is not the replacement of {:?}", site.rule))
            })?;
            lhs.into_iter().zip(rhs).collect()
        } else {
            zip_expr_children(&old_node.kind, &new_node.kind)
                .ok_or_else(|| invalid(format!("{new:?} is not a copy of {old:?}")))?
        };
        for (old_child, new_child) in pairs {
            if old_child >= old {
                return Err(invalid(format!(
                    "{old:?} precedes its operand {old_child:?}"
                )));
            }
            relate(&mut pending, old_child, new_child)?;
        }
    }

    // 5. A site that nothing refers to certifies nothing.
    if let Some(unused) = sites.keys().next() {
        return Err(CertError::VacuousRewrite(format!(
            "no factor or deterministic variable uses the site {unused:?}"
        )));
    }
    Ok(())
}

/// Records that `new` replaces `old`. An expression has one replacement throughout.
fn relate(
    pending: &mut BTreeMap<ExprId, ExprId>,
    old: ExprId,
    new: ExprId,
) -> Result<(), CertError> {
    let known = *pending.entry(old).or_insert(new);
    if known != new {
        return Err(CertError::InvalidFpStabilize(format!(
            "{old:?} is replaced by both {known:?} and {new:?}"
        )));
    }
    Ok(())
}

//! Untrusted Pass 1 discovery of floating-point expressions that overflow or cancel, and their
//! certificate-emitting replacement by stable operators.
//!
//! Wired as Pass 1 in [`compile_plan`](crate::compile_plan) whenever `optimize >= 1` (run to fixed
//! point before Passes 2–6 and replayed by [`CompiledPlan::replay_certificates`](crate::CompiledPlan::replay_certificates)).

use crate::plan::PassError;
use numenomics_cert::fp::{bitwise_eq_tainted_exprs, map_expr_children, map_factor_exprs};
use numenomics_cert::{
    CertWitness, FpRewriteRule, FpRewriteSite, FpStabilizeWitness, RULE_FP_STABILIZE,
    RewriteCertificate, THEOREM_FP_STABILIZE, verify_certificate,
};
use numenomics_model::{
    Constrained, Decision, DecisionStatus, Density, Evidence, ExprId, ExprKind, ExprStore, Kernel,
    MapOp, Rewrite, RuleId, SourceSpan,
};
use std::collections::{BTreeMap, BTreeSet};

/// Certified Pass 1 floating-point stabilization of a density.
#[derive(Debug, Clone)]
pub struct FpStabilizeRewrite {
    /// Exact proof-carrying rewrite (`Density<Constrained> -> Density<Constrained>`).
    pub rewrite: Rewrite<Constrained, Constrained>,
    /// Verified rewrite certificate.
    pub certificate: RewriteCertificate,
    /// Number of expressions replaced, not counting the ancestors copied to refer to them.
    pub sites_rewritten: usize,
}

/// Replaces every unstable pattern of [`FpRewriteRule`] in the factors and deterministic variables
/// of `pre`, or returns `None` if there is none.
///
/// Emits a [`RewriteCertificate`] and replays it through [`verify_certificate`] before returning
/// `Evidence::Proved`. The expressions of `pre` keep their IDs; new ones are appended.
///
/// Patterns are matched in `pre`, so one that only appears through a replacement is left:
/// `log(1 + -sigmoid(x))` becomes `log1p(-sigmoid(x))`, which another call completes. Repeated
/// calls end, because no replacement contains a `log`.
///
/// # Errors
/// Returns [`PassError::Cert`] if the emitted certificate fails trusted replay.
pub fn stabilize_fp_expressions(
    pre: &Density<Constrained>,
) -> Result<Option<FpStabilizeRewrite>, PassError> {
    let Some(plan) = find_matches(pre) else {
        return Ok(None);
    };
    let mut post = pre.clone();
    let (image, sites) = rebuild(&plan, &mut post.exprs);
    let replace = |e: ExprId| image.get(&e).copied().unwrap_or(e);
    for factor in &mut post.factors {
        *factor = map_factor_exprs(factor, &mut |e| replace(e));
    }
    for var in &mut post.deterministic_vars {
        var.init = var.init.map(replace);
    }

    let summary = describe(&sites);
    let spans = sites
        .iter()
        .filter_map(|site| pre.exprs.get(site.old_expr).map(|node| node.span))
        .collect();
    let sites_rewritten = sites.len();
    let certificate = RewriteCertificate::seal(
        RULE_FP_STABILIZE,
        THEOREM_FP_STABILIZE,
        pre.model_hash,
        pre.content_hash(),
        post.content_hash(),
        CertWitness::FpStabilize(FpStabilizeWitness { sites }),
    );
    verify_certificate(pre, &post, &certificate)?;

    let short_hash = &certificate.digest.to_hex()[..6];
    let explain = Decision {
        pass: 1,
        rule: RuleId::new(RULE_FP_STABILIZE),
        status: DecisionStatus::Fired,
        reason: format!("{summary}, cert=Proved@{short_hash}"),
        spans,
        predicted_cost: Some(0.0),
    };
    let rewrite = Rewrite {
        post,
        reconstruct: Kernel::identity(),
        rule: RuleId::new(RULE_FP_STABILIZE),
        evidence: Evidence::Proved {
            theorem: THEOREM_FP_STABILIZE.to_owned(),
            witness_hash: certificate.digest,
        },
        explain,
    };
    Ok(Some(FpStabilizeRewrite {
        rewrite,
        certificate,
        sites_rewritten,
    }))
}

/// A matched rule and its operands in the order of [`FpRewriteRule::match_lhs`].
type Match = (FpRewriteRule, Vec<ExprId>);

/// Lists each node that the factors and deterministic variables need, with the rule that replaces
/// it. Of a matched pattern only the operands are needed, not the nodes between.
///
/// `None` if no rule matches. Also `None` if a node precedes one of its operands, which
/// [`ExprStore::push`] rules out: the walk relies on that order, as does the checker.
fn find_matches(pre: &Density<Constrained>) -> Option<BTreeMap<ExprId, Option<Match>>> {
    let mut pending: BTreeSet<ExprId> = pre
        .deterministic_vars
        .iter()
        .filter_map(|v| v.init)
        .collect();
    for factor in &pre.factors {
        // Visits the expressions; the copy is not needed.
        let _ = map_factor_exprs(factor, &mut |e| {
            pending.insert(e);
            e
        });
    }

    let eq_tainted = bitwise_eq_tainted_exprs(pre);
    let mut plan = BTreeMap::new();
    while let Some(expr) = pending.pop_last() {
        let node = pre.exprs.get(expr)?;
        let matched = if eq_tainted.contains(&expr) {
            None
        } else {
            FpRewriteRule::ALL
                .into_iter()
                .find_map(|rule| Some((rule, rule.match_lhs(pre, expr)?)))
        };
        let mut operands = Vec::new();
        if let Some((_, matched_operands)) = &matched {
            operands.clone_from(matched_operands);
        } else {
            let _ = map_expr_children(&node.kind, &mut |e| {
                operands.push(e);
                e
            });
        }
        if operands.iter().any(|&operand| operand >= expr) {
            return None;
        }
        pending.extend(operands);
        plan.insert(expr, matched);
    }
    plan.values().any(Option::is_some).then_some(plan)
}

/// Appends the replacement of each planned node to `exprs`, operands first. Returns the nodes that
/// changed, with their replacements, and the certified sites among them.
fn rebuild(
    plan: &BTreeMap<ExprId, Option<Match>>,
    exprs: &mut ExprStore,
) -> (BTreeMap<ExprId, ExprId>, Vec<FpRewriteSite>) {
    let mut image = BTreeMap::new();
    let mut sites = Vec::new();
    for (&old_expr, matched) in plan {
        let Some(node) = exprs.get(old_expr).cloned() else {
            continue;
        };
        let replace = |e: ExprId| image.get(&e).copied().unwrap_or(e);
        if let Some((rule, operands)) = matched {
            let operands: Vec<ExprId> = operands.iter().map(|&e| replace(e)).collect();
            let new_expr = push_rhs(exprs, *rule, &operands, node.span);
            sites.push(FpRewriteSite {
                old_expr,
                new_expr,
                rule: *rule,
            });
            image.insert(old_expr, new_expr);
        } else {
            let mut changed = false;
            let kind = map_expr_children(&node.kind, &mut |e| {
                let new = replace(e);
                changed |= new != e;
                new
            });
            if changed {
                image.insert(old_expr, exprs.push(kind, node.span));
            }
        }
    }
    (image, sites)
}

/// Appends the right-hand side of `rule`, the form that [`FpRewriteRule::match_rhs`] accepts.
fn push_rhs(
    exprs: &mut ExprStore,
    rule: FpRewriteRule,
    operands: &[ExprId],
    span: SourceSpan,
) -> ExprId {
    let mut map = |op: MapOp, args: &[ExprId]| {
        exprs.push(
            ExprKind::Map {
                op,
                args: args.to_vec(),
            },
            span,
        )
    };
    match rule {
        FpRewriteRule::LogOneAdd => map(MapOp::Log1p, operands),
        FpRewriteRule::ExpSubOne => map(MapOp::Expm1, operands),
        FpRewriteRule::LogOneAddExp => map(MapOp::Log1pExp, operands),
        FpRewriteRule::LogSigmoid => {
            let neg = map(MapOp::Neg, operands);
            let softplus = map(MapOp::Log1pExp, &[neg]);
            map(MapOp::Neg, &[softplus])
        }
        FpRewriteRule::LogOneSubSigmoid => {
            let softplus = map(MapOp::Log1pExp, operands);
            map(MapOp::Neg, &[softplus])
        }
        FpRewriteRule::LogAddExpSelect => {
            let (a, b) = (operands[0], operands[1]);
            let mut shift = |hi, lo| {
                let difference = map(MapOp::Sub, &[lo, hi]);
                let softplus = map(MapOp::Log1pExp, &[difference]);
                map(MapOp::Add, &[hi, softplus])
            };
            let above = shift(a, b);
            let below = shift(b, a);
            let cond = map(MapOp::Gt, &[a, b]);
            map(MapOp::Select, &[cond, above, below])
        }
        FpRewriteRule::LogDiffExp => map(MapOp::LogDiffExp, operands),
        FpRewriteRule::LogDivOneSub => map(MapOp::Logit, operands),
        FpRewriteRule::CloglogInv => map(MapOp::CloglogInv, operands),
        FpRewriteRule::LogMix => map(MapOp::LogMix, operands),
    }
}

/// Summary such as `2 unstable expressions (log_one_add x1, log_sigmoid x1)`.
fn describe(sites: &[FpRewriteSite]) -> String {
    let mut counts = BTreeMap::new();
    for site in sites {
        *counts.entry(site.rule).or_insert(0_usize) += 1;
    }
    let rules: Vec<String> = counts
        .iter()
        .map(|(rule, count)| format!("{} x{count}", rule.as_str()))
        .collect();
    let noun = if sites.len() == 1 {
        "expression"
    } else {
        "expressions"
    };
    format!("{} unstable {noun} ({})", sites.len(), rules.join(", "))
}

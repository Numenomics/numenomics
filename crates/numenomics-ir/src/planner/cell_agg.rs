//! Exact cell-aggregation hoist: trials whose log-density expression is structurally
//! identical share one factor.
//!
//! Two exact identities are applied, keyed by structural equality of the compiled
//! argument tapes (the same keying discipline as the wall pass in `walls.rs`):
//!
//! * **Identical factors** — `sum_{i in cell} l(x) = n_c * l(x)`, realized as one
//!   [`FactorKind::AggregatedCell`] over a template member with multiplicity `n_c`.
//! * **Same linear predictor, different outcomes** — categorical-logit trials sharing
//!   one logit vector collapse to a single multinomial-logit factor over the cell
//!   counts (and Bernoulli/binomial trials sharing one predictor/probability collapse
//!   to one binomial factor); the multinomial/binomial coefficient difference is kept
//!   as an explicit constant correction factor, so the total log-density and its
//!   gradient are unchanged to round-off.
//!
//! Coordinates are unchanged (identity pass record, no restorers): the pass only
//! reduces the number of per-evaluation factor terms from `O(N_trials)` to `O(#cells)`
//! for replicated trial designs (hmetad-style confidence trials, brms categorical
//! families with repeated covariate patterns).

use std::collections::BTreeMap;

use super::{DecisionKind, PassRecord, PlanDecision, copy_factors, skeleton};
use crate::error::IrResult;
use crate::graph::{AggregatedCellSpec, Expr, FactorGraph, FactorKind, FactorNode};

struct Aggregation {
    /// Template factor index in the input graph.
    template: usize,
    /// Replacement kind, or `None` for an identical-factor cell.
    replacement: Option<FactorKind>,
    /// Optional positive constant scale applied to argument 0 of the replacement (used by
    /// Poisson sum sufficiency: `sum_i Poisson(k_i | lam) = Poisson(K | m * lam) + const`).
    arg0_scale: Option<f64>,
    /// Constant correction keeping the total log-density exact (`0.0` for cells).
    correction: f64,
    /// Multiplicity / trial count of the cell.
    count: u64,
    /// Human-readable detail for the audit decision.
    detail: String,
}

fn tape_key(f: &FactorNode) -> String {
    format!("{:?}|{:?}", f.tape.nodes, f.args)
}

fn kind_key(f: &FactorNode) -> String {
    format!(
        "{}|{:?}|{:?}|{:?}",
        f.kind.name(),
        f.kind,
        f.tape.nodes,
        f.args
    )
}

fn binomial_const(y: u64, n: u64) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let (yf, nf) = (y as f64, n as f64);
    crate::special::lgamma(nf + 1.0)
        - crate::special::lgamma(yf + 1.0)
        - crate::special::lgamma(nf - yf + 1.0)
}

fn multinomial_const(counts: &[u64]) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let total: f64 = counts.iter().sum::<u64>() as f64;
    let mut acc = crate::special::lgamma(total + 1.0);
    for &ci in counts {
        #[allow(clippy::cast_precision_loss)]
        let cf = ci as f64;
        acc -= crate::special::lgamma(cf + 1.0);
    }
    acc
}

/// Kinds eligible for identical-factor cells (no opaque handles, no nested marginals,
/// no data-only designs whose cost is already hoisted).
fn cell_eligible(kind: &FactorKind) -> bool {
    matches!(
        kind,
        FactorKind::Normal
            | FactorKind::StdNormal
            | FactorKind::StudentT
            | FactorKind::Gamma
            | FactorKind::Beta
            | FactorKind::Cauchy
            | FactorKind::LogNormal
            | FactorKind::InvGamma
            | FactorKind::Exponential
            | FactorKind::Poisson { .. }
            | FactorKind::BernoulliLogit { .. }
            | FactorKind::OrderedLogistic { .. }
            | FactorKind::OrderedProbit { .. }
            | FactorKind::Categorical { .. }
            | FactorKind::CategoricalLogit { .. }
            | FactorKind::Multinomial { .. }
            | FactorKind::MultinomialLogit { .. }
            | FactorKind::Binomial { .. }
            | FactorKind::BinomialLogit { .. }
            | FactorKind::LogBarrier { .. }
            | FactorKind::Expression
    )
}

/// Run the cell-aggregation pass. Coordinates are unchanged.
pub(crate) fn pass(
    g: &FactorGraph,
    decisions: &mut Vec<PlanDecision>,
) -> IrResult<Option<(FactorGraph, PassRecord)>> {
    let mut consumed = vec![false; g.factors().len()];
    let mut aggs: Vec<Aggregation> = Vec::new();

    // -- Mode B1: Bernoulli/binomial-logit trials sharing one linear predictor. ------
    let mut bern: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (i, f) in g.factors().iter().enumerate() {
        if matches!(
            f.kind,
            FactorKind::BernoulliLogit { .. } | FactorKind::BinomialLogit { .. }
        ) {
            bern.entry(tape_key(f)).or_default().push(i);
        }
    }
    for members in bern.into_values() {
        if members.len() < 2 {
            continue;
        }
        let (mut y_total, mut n_total, mut const_sum) = (0u64, 0u64, 0.0f64);
        for &i in &members {
            match g.factors()[i].kind {
                FactorKind::BernoulliLogit { y } => {
                    n_total += 1;
                    y_total += u64::from(y);
                }
                FactorKind::BinomialLogit { y, n } => {
                    n_total += n;
                    y_total += y;
                    const_sum += binomial_const(y, n);
                }
                _ => unreachable!("family membership"),
            }
        }
        let correction = const_sum - binomial_const(y_total, n_total);
        for &i in &members {
            consumed[i] = true;
        }
        aggs.push(Aggregation {
            template: members[0],
            replacement: Some(FactorKind::BinomialLogit {
                y: y_total,
                n: n_total,
            }),
            arg0_scale: None,
            correction,
            count: members.len() as u64,
            detail: format!(
                "{} Bernoulli/binomial-logit trials share one linear predictor: collapsed to binomial_logit(y={y_total}, n={n_total})",
                members.len()
            ),
        });
    }

    // -- Mode B2: binomial trials sharing one success probability. -------------------
    let mut binom: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (i, f) in g.factors().iter().enumerate() {
        if matches!(f.kind, FactorKind::Binomial { .. }) {
            binom.entry(tape_key(f)).or_default().push(i);
        }
    }
    for members in binom.into_values() {
        if members.len() < 2 {
            continue;
        }
        let (mut y_total, mut n_total, mut const_sum) = (0u64, 0u64, 0.0f64);
        for &i in &members {
            let FactorKind::Binomial { y, n } = g.factors()[i].kind else {
                unreachable!("family membership")
            };
            n_total += n;
            y_total += y;
            const_sum += binomial_const(y, n);
        }
        let correction = const_sum - binomial_const(y_total, n_total);
        for &i in &members {
            consumed[i] = true;
        }
        aggs.push(Aggregation {
            template: members[0],
            replacement: Some(FactorKind::Binomial {
                y: y_total,
                n: n_total,
            }),
            arg0_scale: None,
            correction,
            count: members.len() as u64,
            detail: format!(
                "{} binomial trials share one probability: collapsed to binomial(y={y_total}, n={n_total})",
                members.len()
            ),
        });
    }

    // -- Mode B3: categorical(-logit) trials sharing one probability/logit vector. --
    let mut cat: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (i, f) in g.factors().iter().enumerate() {
        if matches!(
            f.kind,
            FactorKind::Categorical { .. } | FactorKind::CategoricalLogit { .. }
        ) {
            // Probability and logit families never mix: the tape key is shared, so
            // tag the family in the key.
            let tag = if matches!(f.kind, FactorKind::Categorical { .. }) {
                "p"
            } else {
                "l"
            };
            cat.entry(format!("{tag}|{}", tape_key(f)))
                .or_default()
                .push(i);
        }
    }
    for members in cat.into_values() {
        if members.len() < 2 {
            continue;
        }
        let first = &g.factors()[members[0]];
        let (n_cat, logit) = match first.kind {
            FactorKind::Categorical { n_cat, .. } => (n_cat, false),
            FactorKind::CategoricalLogit { n_cat, .. } => (n_cat, true),
            _ => unreachable!("family membership"),
        };
        let mut counts = vec![0u64; n_cat];
        for &i in &members {
            let (FactorKind::Categorical { k, .. } | FactorKind::CategoricalLogit { k, .. }) =
                g.factors()[i].kind
            else {
                unreachable!("family membership")
            };
            counts[k - 1] += 1;
        }
        let correction = -multinomial_const(&counts);
        for &i in &members {
            consumed[i] = true;
        }
        aggs.push(Aggregation {
            template: members[0],
            replacement: Some(if logit {
                FactorKind::MultinomialLogit {
                    counts: counts.clone(),
                }
            } else {
                FactorKind::Multinomial {
                    counts: counts.clone(),
                }
            }),
            arg0_scale: None,
            correction,
            count: members.len() as u64,
            detail: format!(
                "{} categorical trials share one {} vector over {n_cat} categories: collapsed to a multinomial cell with counts {counts:?}",
                members.len(),
                if logit { "logit" } else { "probability" }
            ),
        });
    }

    // -- Mode B4: Poisson trials sharing one rate expression. ------------------------
    let mut pois: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (i, f) in g.factors().iter().enumerate() {
        if matches!(f.kind, FactorKind::Poisson { .. }) {
            pois.entry(tape_key(f)).or_default().push(i);
        }
    }
    for members in pois.into_values() {
        if members.len() < 2 {
            continue;
        }
        let mut k_total = 0u64;
        let mut const_sum = 0.0f64;
        let mut overflow = false;
        for &i in &members {
            let FactorKind::Poisson { k } = g.factors()[i].kind else {
                unreachable!("family membership")
            };
            let Some(sum) = k_total.checked_add(k) else {
                overflow = true;
                break;
            };
            k_total = sum;
            #[allow(clippy::cast_precision_loss)]
            let kf = k as f64;
            const_sum -= crate::special::lgamma(kf + 1.0);
        }
        if overflow {
            continue;
        }
        let m = members.len() as u64;
        #[allow(clippy::cast_precision_loss)]
        let (kf, mf) = (k_total as f64, m as f64);
        // sum_i [k_i ln(lam) - lam - ln(k_i!)]
        //   = [K ln(m lam) - m lam - ln(K!)] + [ln(K!) - K ln(m) - sum_i ln(k_i!)]
        let correction = if k_total == 0 {
            0.0
        } else {
            crate::special::lgamma(kf + 1.0) - kf * mf.ln() + const_sum
        };
        for &i in &members {
            consumed[i] = true;
        }
        aggs.push(Aggregation {
            template: members[0],
            replacement: Some(FactorKind::Poisson { k: k_total }),
            arg0_scale: Some(mf),
            correction,
            count: m,
            detail: format!(
                "{m} Poisson trials share one rate: collapsed to poisson(k={k_total}, rate={m}*lambda)"
            ),
        });
    }

    // -- Mode A: structurally identical factors (any eligible kind). -----------------
    let mut cells: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (i, f) in g.factors().iter().enumerate() {
        if !consumed[i] && cell_eligible(&f.kind) {
            cells.entry(kind_key(f)).or_default().push(i);
        }
    }
    for members in cells.into_values() {
        if members.len() < 2 {
            continue;
        }
        for &i in &members {
            consumed[i] = true;
        }
        let template = &g.factors()[members[0]];
        aggs.push(Aggregation {
            template: members[0],
            replacement: None,
            arg0_scale: None,
            correction: 0.0,
            count: members.len() as u64,
            detail: format!(
                "{} structurally identical `{}` factors share one cell (multiplicity {}); exact identity sum = n_c * l",
                members.len(),
                template.kind.name(),
                members.len()
            ),
        });
    }

    if aggs.is_empty() {
        return Ok(None);
    }
    let mut sk = skeleton(g, &|_| false)?;
    copy_factors(g, &mut sk, &consumed)?;
    let map = sk.slot_map.clone();
    for agg in &aggs {
        let template = g.factors()[agg.template].clone();
        let label = format!(
            "cell[{}]",
            template.label.chars().take(48).collect::<String>()
        );
        match &agg.replacement {
            None => {
                let mut member = template.clone();
                member.remap_in_place(&|s| map[s])?;
                let node = FactorNode::new(
                    label,
                    FactorKind::AggregatedCell(Box::new(AggregatedCellSpec {
                        member: Box::new(member),
                        count: agg.count,
                    })),
                    &[],
                )?;
                sk.graph.add_compiled_factor(node)?;
            }
            Some(kind) => {
                let mut args: Vec<Expr> = template
                    .args
                    .iter()
                    .map(|&r| template.tape.to_expr(r))
                    .collect();
                if let Some(scale) = agg.arg0_scale {
                    args[0] = Expr::Const(scale) * args[0].clone();
                }
                sk.graph.add_factor(label.clone(), kind.clone(), &args)?;
                if agg.correction != 0.0 {
                    sk.graph.add_factor(
                        format!("{label}#const"),
                        FactorKind::Expression,
                        &[Expr::Const(agg.correction)],
                    )?;
                }
            }
        }
        decisions.push(PlanDecision::new(
            DecisionKind::Hoisted,
            &g.factors()[agg.template].label,
            &agg.detail,
        ));
    }
    let rec = PassRecord::identity("cell_aggregation", &sk.graph);
    Ok(Some((sk.graph, rec)))
}

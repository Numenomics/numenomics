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
                FactorKind::MultinomialLogit { counts: counts.clone() }
            } else {
                FactorKind::Multinomial { counts: counts.clone() }
            }),
            correction,
            count: members.len() as u64,
            detail: format!(
                "{} categorical trials share one {} vector over {n_cat} categories: collapsed to a multinomial cell with counts {counts:?}",
                members.len(),
                if logit { "logit" } else { "probability" }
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
                let args: Vec<Expr> = template
                    .args
                    .iter()
                    .map(|&r| template.tape.to_expr(r))
                    .collect();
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::FactorKind as FK;
    use crate::planner::{PlannerConfig, compile};
    use crate::schema::VarType;

    /// Eight categorical cells (distinct logit triples), 200 trials total.
    fn categorical_model() -> FactorGraph {
        // Deterministic outcome counts per cell summing to 200 trials.
        let counts: [[u64; 3]; 8] = [
            [10, 5, 10],
            [12, 8, 5],
            [0, 20, 5],
            [25, 0, 0],
            [3, 3, 19],
            [7, 7, 11],
            [15, 15, 15],
            [1, 2, 2],
        ];
        assert_eq!(counts.iter().flat_map(|c| c.iter()).sum::<u64>(), 200);
        let mut g = FactorGraph::new();
        let eta = g
            .add_block("eta", VarType::Continuous, &[24], false)
            .unwrap();
        let mut trial = 0usize;
        for (cell, cnts) in counts.iter().enumerate() {
            let args: Vec<Expr> = (0..3).map(|j| g.var(eta, 3 * cell + j)).collect();
            for (kk, &cnt) in cnts.iter().enumerate() {
                for _ in 0..cnt {
                    let member = FactorNode::new(
                        format!("trial{trial}"),
                        FK::CategoricalLogit {
                            k: kk + 1,
                            n_cat: 3,
                        },
                        &args,
                    )
                    .unwrap();
                    g.add_compiled_factor(member).unwrap();
                    trial += 1;
                }
            }
        }
        assert_eq!(trial, 200);
        g
    }

    fn theta24() -> Vec<f64> {
        (0..24).map(|i| -1.2 + 0.17 * f64::from(i)).collect()
    }

    #[test]
    fn cell_aggregation_matches_unaggregated_density_and_gradient() {
        let g = categorical_model();
        assert_eq!(g.factors().len(), 200);
        let theta = theta24();
        let mut grad0 = vec![0.0; 24];
        let dens0 = g.eval_log_density_grad(&theta, &mut grad0).unwrap();

        let plan = compile(&g, &PlannerConfig::default()).unwrap();
        let red = plan.reduced();
        // 200 trials collapse to 8 multinomial cells (+ constant corrections).
        let cells = red
            .factors()
            .iter()
            .filter(|f| matches!(f.kind, FK::MultinomialLogit { .. }))
            .count();
        assert_eq!(
            cells,
            8,
            "factors: {:?}",
            red.factors()
                .iter()
                .map(|f| f.label.clone())
                .collect::<Vec<_>>()
        );
        let mut grad1 = vec![0.0; 24];
        let dens1 = red.eval_log_density_grad(&theta, &mut grad1).unwrap();
        assert!((dens0 - dens1).abs() < 1e-12, "{dens0} vs {dens1}");
        for (a, b) in grad0.iter().zip(&grad1) {
            assert!((a - b).abs() < 1e-12, "grad {a} vs {b}");
        }
        // The pass is recorded and the back-sampler is the identity on coordinates.
        assert!(plan.passes.iter().any(|p| p.name == "cell_aggregation"));
        assert!(
            plan.decisions
                .iter()
                .any(|d| d.subject.contains("trial") && d.detail.contains("multinomial cell")),
            "{:?}",
            plan.decisions
        );
    }

    #[test]
    fn identical_bernoulli_trials_collapse_with_multiplicity() {
        let mut g = FactorGraph::new();
        let eta = g.add_block("eta", VarType::Continuous, &[], false).unwrap();
        for _ in 0..50 {
            g.add_factor("bern", FK::BernoulliLogit { y: true }, &[g.var(eta, 0)])
                .unwrap();
        }
        for _ in 0..30 {
            g.add_factor("bern0", FK::BernoulliLogit { y: false }, &[g.var(eta, 0)])
                .unwrap();
        }
        let theta = [0.37];
        let mut gr0 = [0.0];
        let d0 = g.eval_log_density_grad(&theta, &mut gr0).unwrap();
        let plan = compile(&g, &PlannerConfig::default()).unwrap();
        let red = plan.reduced();
        let agg = red
            .factors()
            .iter()
            .filter(|f| matches!(f.kind, FK::BinomialLogit { y: 50, n: 80 }))
            .count();
        assert_eq!(
            agg,
            1,
            "{:?}",
            red.factors()
                .iter()
                .map(|f| f.label.clone())
                .collect::<Vec<_>>()
        );
        let mut gr1 = [0.0];
        let d1 = red.eval_log_density_grad(&theta, &mut gr1).unwrap();
        assert!((d0 - d1).abs() < 1e-12, "{d0} vs {d1}");
        assert!((gr0[0] - gr1[0]).abs() < 1e-12);
        // Back-sampler round-trips coordinates unchanged.
        let mut rng = numenomics_core::rng::Substream::new(
            7,
            numenomics_core::rng::PhaseDomain::Production,
            0,
            0,
        );
        let (back, _) = plan.back_sampler().sample(&theta, &[], &mut rng).unwrap();
        assert_eq!(back, theta.to_vec());
    }

    #[test]
    fn identical_expression_factors_use_aggregated_cell() {
        let mut g = FactorGraph::new();
        let x = g.add_block("x", VarType::Continuous, &[], false).unwrap();
        for _ in 0..7 {
            g.add_factor("expr", FK::Expression, &[g.var(x, 0).normal_lcdf()])
                .unwrap();
        }
        let theta = [-1.3];
        let d0 = g.eval_log_density(&theta).unwrap();
        let plan = compile(&g, &PlannerConfig::default()).unwrap();
        let red = plan.reduced();
        assert!(
            red.factors()
                .iter()
                .any(|f| matches!(&f.kind, FK::AggregatedCell(spec) if spec.count == 7)),
            "{:?}",
            red.factors()
                .iter()
                .map(|f| f.kind.name())
                .collect::<Vec<_>>()
        );
        let d1 = red.eval_log_density(&theta).unwrap();
        assert!((d0 - d1).abs() < 1e-12, "{d0} vs {d1}");
    }
}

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

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hash, Hasher};

use super::{DecisionKind, PassRecord, PlanDecision, copy_factors, skeleton};
use crate::error::IrResult;
use crate::graph::{AggregatedCellSpec, Expr, FactorGraph, FactorKind, FactorNode, TNode};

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

/// Fast deterministic Fx-style hasher for in-memory structural keys (WASM-clean, zero deps).
#[derive(Default)]
struct FastHasher(u64);

impl FastHasher {
    const K: u64 = 0x517c_c1b7_2722_0a95;

    #[inline]
    fn mix(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(Self::K);
    }
}

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let (chunks, rem) = bytes.as_chunks::<8>();
        for &arr in chunks {
            self.mix(u64::from_ne_bytes(arr));
        }
        if !rem.is_empty() {
            let mut tail = 0u64;
            for (i, &b) in rem.iter().enumerate() {
                tail |= u64::from(b) << (8 * i);
            }
            self.mix(tail);
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.mix(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.mix(i as u64);
    }
}

type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FastHasher>>;

/// Zero-allocation borrowed structural key for a factor's compiled tape and argument roots.
#[derive(Clone, Copy)]
struct TapeKey<'a> {
    nodes: &'a [TNode],
    args: &'a [u32],
}

#[inline]
fn tnode_eq(a: &TNode, b: &TNode) -> bool {
    match (a, b) {
        (TNode::Const(x), TNode::Const(y)) => x.to_bits() == y.to_bits(),
        (TNode::Slot(x), TNode::Slot(y)) => x == y,
        (TNode::Hole, TNode::Hole) => true,
        (TNode::Un(op1, i1), TNode::Un(op2, i2)) => op1 == op2 && i1 == i2,
        (TNode::Bin(op1, a1, b1), TNode::Bin(op2, a2, b2)) => op1 == op2 && a1 == a2 && b1 == b2,
        _ => false,
    }
}

impl PartialEq for TapeKey<'_> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.args == other.args
            && self.nodes.len() == other.nodes.len()
            && self
                .nodes
                .iter()
                .zip(other.nodes)
                .all(|(a, b)| tnode_eq(a, b))
    }
}

impl Eq for TapeKey<'_> {}

impl Hash for TapeKey<'_> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.args.len().hash(state);
        for &a in self.args {
            a.hash(state);
        }
        self.nodes.len().hash(state);
        for n in self.nodes {
            match n {
                TNode::Const(x) => {
                    0u8.hash(state);
                    x.to_bits().hash(state);
                }
                TNode::Slot(s) => {
                    1u8.hash(state);
                    s.hash(state);
                }
                TNode::Hole => {
                    2u8.hash(state);
                }
                TNode::Un(op, i) => {
                    3u8.hash(state);
                    op.hash(state);
                    i.hash(state);
                }
                TNode::Bin(op, a, b) => {
                    4u8.hash(state);
                    op.hash(state);
                    a.hash(state);
                    b.hash(state);
                }
            }
        }
    }
}

/// Borrowed structural key for Mode A (identical eligible factors not covered by Modes B1–B4).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum EligibleKindKey<'a> {
    Normal,
    StdNormal,
    StudentT,
    Gamma,
    Beta,
    Cauchy,
    LogNormal,
    InvGamma,
    Exponential,
    Poisson(u64),
    OrderedLogistic { k: usize, n_cat: usize },
    OrderedProbit { k: usize, n_cat: usize },
    Multinomial(&'a [u64]),
    MultinomialLogit(&'a [u64]),
    LogBarrier(u64),
    Expression,
}

/// Unified single-pass grouping key across Modes B1–B4 and Mode A.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum GroupKey<'a> {
    BernLogit(TapeKey<'a>),
    Binom(TapeKey<'a>),
    Cat {
        logit: bool,
        tape: TapeKey<'a>,
    },
    Pois(TapeKey<'a>),
    Identical {
        kind: EligibleKindKey<'a>,
        tape: TapeKey<'a>,
    },
}

enum GroupAcc {
    BernLogit {
        y_total: u64,
        n_total: u64,
        const_sum: f64,
    },
    Binom {
        y_total: u64,
        n_total: u64,
        const_sum: f64,
    },
    Cat {
        logit: bool,
        counts: Vec<u64>,
    },
    Pois {
        k_total: u64,
        const_sum: f64,
        overflow: bool,
    },
    Identical,
}

struct Group {
    template: usize,
    count: u64,
    acc: GroupAcc,
}

impl Group {
    const fn mode_order(&self) -> u8 {
        match self.acc {
            GroupAcc::BernLogit { .. } => 0,
            GroupAcc::Binom { .. } => 1,
            GroupAcc::Cat { .. } => 2,
            GroupAcc::Pois { .. } => 3,
            GroupAcc::Identical => 4,
        }
    }
}

fn binomial_const(y: u64, n: u64) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let (yf, nf) = (y as f64, n as f64);
    numenomics_core::special::lgamma(nf + 1.0)
        - numenomics_core::special::lgamma(yf + 1.0)
        - numenomics_core::special::lgamma(nf - yf + 1.0)
}

fn multinomial_const(counts: &[u64]) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let total: f64 = counts.iter().sum::<u64>() as f64;
    let mut acc = numenomics_core::special::lgamma(total + 1.0);
    for &ci in counts {
        #[allow(clippy::cast_precision_loss)]
        let cf = ci as f64;
        acc -= numenomics_core::special::lgamma(cf + 1.0);
    }
    acc
}

fn classify_factor(f: &FactorNode) -> Option<GroupKey<'_>> {
    let tape = TapeKey {
        nodes: &f.tape.nodes,
        args: &f.args,
    };
    let kind = match &f.kind {
        FactorKind::BernoulliLogit { .. } | FactorKind::BinomialLogit { .. } => {
            return Some(GroupKey::BernLogit(tape));
        }
        FactorKind::Binomial { .. } => {
            return Some(GroupKey::Binom(tape));
        }
        FactorKind::Categorical { .. } => {
            return Some(GroupKey::Cat { logit: false, tape });
        }
        FactorKind::CategoricalLogit { .. } => {
            return Some(GroupKey::Cat { logit: true, tape });
        }
        FactorKind::Poisson { .. } => {
            return Some(GroupKey::Pois(tape));
        }
        FactorKind::Normal => EligibleKindKey::Normal,
        FactorKind::StdNormal => EligibleKindKey::StdNormal,
        FactorKind::StudentT => EligibleKindKey::StudentT,
        FactorKind::Gamma => EligibleKindKey::Gamma,
        FactorKind::Beta => EligibleKindKey::Beta,
        FactorKind::Cauchy => EligibleKindKey::Cauchy,
        FactorKind::LogNormal => EligibleKindKey::LogNormal,
        FactorKind::InvGamma => EligibleKindKey::InvGamma,
        FactorKind::Exponential => EligibleKindKey::Exponential,
        FactorKind::OrderedLogistic { k, n_cat } => EligibleKindKey::OrderedLogistic {
            k: *k,
            n_cat: *n_cat,
        },
        FactorKind::OrderedProbit { k, n_cat } => EligibleKindKey::OrderedProbit {
            k: *k,
            n_cat: *n_cat,
        },
        FactorKind::Multinomial { counts } => EligibleKindKey::Multinomial(counts),
        FactorKind::MultinomialLogit { counts } => EligibleKindKey::MultinomialLogit(counts),
        FactorKind::LogBarrier { n } => EligibleKindKey::LogBarrier(n.to_bits()),
        FactorKind::Expression => EligibleKindKey::Expression,
        _ => return None,
    };
    Some(GroupKey::Identical { kind, tape })
}

fn new_group_acc(kind: &FactorKind) -> GroupAcc {
    match kind {
        FactorKind::BernoulliLogit { y } => GroupAcc::BernLogit {
            y_total: u64::from(*y),
            n_total: 1,
            const_sum: 0.0,
        },
        FactorKind::BinomialLogit { y, n } => GroupAcc::BernLogit {
            y_total: *y,
            n_total: *n,
            const_sum: binomial_const(*y, *n),
        },
        FactorKind::Binomial { y, n } => GroupAcc::Binom {
            y_total: *y,
            n_total: *n,
            const_sum: binomial_const(*y, *n),
        },
        FactorKind::Categorical { k, n_cat } => {
            let mut counts = vec![0u64; *n_cat];
            counts[*k - 1] = 1;
            GroupAcc::Cat {
                logit: false,
                counts,
            }
        }
        FactorKind::CategoricalLogit { k, n_cat } => {
            let mut counts = vec![0u64; *n_cat];
            counts[*k - 1] = 1;
            GroupAcc::Cat {
                logit: true,
                counts,
            }
        }
        FactorKind::Poisson { k } => {
            #[allow(clippy::cast_precision_loss)]
            let kf = *k as f64;
            GroupAcc::Pois {
                k_total: *k,
                const_sum: -numenomics_core::special::lgamma(kf + 1.0),
                overflow: false,
            }
        }
        _ => GroupAcc::Identical,
    }
}

fn update_group_acc(acc: &mut GroupAcc, kind: &FactorKind) {
    match (acc, kind) {
        (
            GroupAcc::BernLogit {
                y_total, n_total, ..
            },
            FactorKind::BernoulliLogit { y },
        ) => {
            *n_total += 1;
            *y_total += u64::from(*y);
        }
        (
            GroupAcc::BernLogit {
                y_total,
                n_total,
                const_sum,
            },
            FactorKind::BinomialLogit { y, n },
        )
        | (
            GroupAcc::Binom {
                y_total,
                n_total,
                const_sum,
            },
            FactorKind::Binomial { y, n },
        ) => {
            *n_total += *n;
            *y_total += *y;
            *const_sum += binomial_const(*y, *n);
        }
        (
            GroupAcc::Cat { counts, .. },
            FactorKind::Categorical { k, .. } | FactorKind::CategoricalLogit { k, .. },
        ) => {
            counts[*k - 1] += 1;
        }
        (
            GroupAcc::Pois {
                k_total,
                const_sum,
                overflow,
            },
            FactorKind::Poisson { k },
        ) => {
            if !*overflow {
                if let Some(sum) = k_total.checked_add(*k) {
                    *k_total = sum;
                    #[allow(clippy::cast_precision_loss)]
                    let kf = *k as f64;
                    *const_sum -= numenomics_core::special::lgamma(kf + 1.0);
                } else {
                    *overflow = true;
                }
            }
        }
        (GroupAcc::Identical, _) => {}
        _ => unreachable!("family membership"),
    }
}

/// Run the cell-aggregation pass. Coordinates are unchanged.
#[allow(clippy::too_many_lines)]
pub(crate) fn pass(
    g: &FactorGraph,
    decisions: &mut Vec<PlanDecision>,
) -> IrResult<Option<(FactorGraph, PassRecord)>> {
    let factors = g.factors();
    let n_factors = factors.len();
    if n_factors < 2 {
        return Ok(None);
    }

    // Single pass with zero-allocation borrowed structural keys (Lean
    // `IrQuadratureAndIntervalIdentities.groupList_render_eq_groupList_key`).
    const NO_GROUP: usize = usize::MAX;
    let mut factor_group = vec![NO_GROUP; n_factors];
    let mut index_by_key: FastMap<GroupKey<'_>, usize> = FastMap::default();
    let mut groups: Vec<Group> = Vec::new();

    for (i, f) in factors.iter().enumerate() {
        let Some(key) = classify_factor(f) else {
            continue;
        };
        if let Some(&gid) = index_by_key.get(&key) {
            let grp = &mut groups[gid];
            grp.count += 1;
            update_group_acc(&mut grp.acc, &f.kind);
            factor_group[i] = gid;
        } else {
            let gid = groups.len();
            groups.push(Group {
                template: i,
                count: 1,
                acc: new_group_acc(&f.kind),
            });
            index_by_key.insert(key, gid);
            factor_group[i] = gid;
        }
    }

    // Check which groups actually collapse (`count >= 2`, and non-overflowing for Poisson).
    let mut group_active = vec![false; groups.len()];
    let mut has_pois_overflow = false;
    let mut active_gids: Vec<usize> = Vec::new();
    for (gid, grp) in groups.iter().enumerate() {
        if grp.count < 2 {
            continue;
        }
        if matches!(grp.acc, GroupAcc::Pois { overflow: true, .. }) {
            has_pois_overflow = true;
            continue;
        }
        group_active[gid] = true;
        active_gids.push(gid);
    }

    // Deterministic output order: Mode B1, B2, B3, B4, then Mode A; first-seen within each mode.
    active_gids.sort_by_key(|&gid| (groups[gid].mode_order(), gid));

    let mut consumed = vec![false; n_factors];
    for (i, &gid) in factor_group.iter().enumerate() {
        if gid != NO_GROUP && group_active[gid] {
            consumed[i] = true;
        }
    }

    let mut aggs: Vec<Aggregation> = Vec::with_capacity(active_gids.len());
    for gid in active_gids {
        let grp = &groups[gid];
        let count = grp.count;
        match &grp.acc {
            GroupAcc::BernLogit {
                y_total,
                n_total,
                const_sum,
            } => {
                let correction = *const_sum - binomial_const(*y_total, *n_total);
                aggs.push(Aggregation {
                    template: grp.template,
                    replacement: Some(FactorKind::BinomialLogit {
                        y: *y_total,
                        n: *n_total,
                    }),
                    arg0_scale: None,
                    correction,
                    count,
                    detail: format!(
                        "{count} Bernoulli/binomial-logit trials share one linear predictor: collapsed to binomial_logit(y={y_total}, n={n_total})"
                    ),
                });
            }
            GroupAcc::Binom {
                y_total,
                n_total,
                const_sum,
            } => {
                let correction = *const_sum - binomial_const(*y_total, *n_total);
                aggs.push(Aggregation {
                    template: grp.template,
                    replacement: Some(FactorKind::Binomial {
                        y: *y_total,
                        n: *n_total,
                    }),
                    arg0_scale: None,
                    correction,
                    count,
                    detail: format!(
                        "{count} binomial trials share one probability: collapsed to binomial(y={y_total}, n={n_total})"
                    ),
                });
            }
            GroupAcc::Cat { logit, counts } => {
                let n_cat = counts.len();
                let correction = -multinomial_const(counts);
                aggs.push(Aggregation {
                    template: grp.template,
                    replacement: Some(if *logit {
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
                    count,
                    detail: format!(
                        "{count} categorical trials share one {} vector over {n_cat} categories: collapsed to a multinomial cell with counts {counts:?}",
                        if *logit { "logit" } else { "probability" }
                    ),
                });
            }
            GroupAcc::Pois {
                k_total, const_sum, ..
            } => {
                #[allow(clippy::cast_precision_loss)]
                let (kf, mf) = (*k_total as f64, count as f64);
                let correction = if *k_total == 0 {
                    0.0
                } else {
                    numenomics_core::special::lgamma(kf + 1.0) - kf * mf.ln() + *const_sum
                };
                aggs.push(Aggregation {
                    template: grp.template,
                    replacement: Some(FactorKind::Poisson { k: *k_total }),
                    arg0_scale: Some(mf),
                    correction,
                    count,
                    detail: format!(
                        "{count} Poisson trials share one rate: collapsed to poisson(k={k_total}, rate={count}*lambda)"
                    ),
                });
            }
            GroupAcc::Identical => {
                let template = &factors[grp.template];
                aggs.push(Aggregation {
                    template: grp.template,
                    replacement: None,
                    arg0_scale: None,
                    correction: 0.0,
                    count,
                    detail: format!(
                        "{count} structurally identical `{}` factors share one cell (multiplicity {count}); exact identity sum = n_c * l",
                        template.kind.name()
                    ),
                });
            }
        }
    }

    // Rare fallback: if a Poisson sum overflowed `u64`, identical `Poisson { k }` trials
    // in that group can still collapse via Mode A.
    if has_pois_overflow {
        let mut fallback: FastMap<(EligibleKindKey<'_>, TapeKey<'_>), Vec<usize>> =
            FastMap::default();
        let mut order: Vec<(EligibleKindKey<'_>, TapeKey<'_>)> = Vec::new();
        for (i, f) in factors.iter().enumerate() {
            if !consumed[i]
                && let FactorKind::Poisson { k } = f.kind
            {
                let key = (
                    EligibleKindKey::Poisson(k),
                    TapeKey {
                        nodes: &f.tape.nodes,
                        args: &f.args,
                    },
                );
                fallback
                    .entry(key)
                    .or_insert_with(|| {
                        order.push(key);
                        Vec::new()
                    })
                    .push(i);
            }
        }
        for key in order {
            let members = &fallback[&key];
            if members.len() < 2 {
                continue;
            }
            for &i in members {
                consumed[i] = true;
            }
            let template = &factors[members[0]];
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
    }

    if aggs.is_empty() {
        return Ok(None);
    }
    let mut sk = skeleton(g, &|_| false)?;
    copy_factors(g, &mut sk, &consumed)?;
    let map = sk.slot_map.clone();
    for agg in &aggs {
        let template = factors[agg.template].clone();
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
            &factors[agg.template].label,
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

    #[test]
    fn poisson_trials_sharing_one_rate_collapse_exactly() {
        let mut g = FactorGraph::new();
        let eta = g
            .add_block("eta", VarType::Continuous, &[3], false)
            .unwrap();
        // Cell 0: varying nonzero counts; Cell 1: all-zero counts; Cell 2: single trial.
        let cell0_counts = [0u64, 1, 3, 2, 0, 5, 4, 1];
        for (i, &k) in cell0_counts.iter().enumerate() {
            g.add_factor(format!("p0_{i}"), FK::Poisson { k }, &[g.var(eta, 0).exp()])
                .unwrap();
        }
        for i in 0..6 {
            g.add_factor(
                format!("p1_{i}"),
                FK::Poisson { k: 0 },
                &[g.var(eta, 1).exp()],
            )
            .unwrap();
        }
        g.add_factor("p2_0", FK::Poisson { k: 7 }, &[g.var(eta, 2).exp()])
            .unwrap();

        let plan = compile(&g, &PlannerConfig::default()).unwrap();
        let red = plan.reduced();
        let poisson_factors: Vec<u64> = red
            .factors()
            .iter()
            .filter_map(|f| match f.kind {
                FK::Poisson { k } => Some(k),
                _ => None,
            })
            .collect();
        assert_eq!(poisson_factors.len(), 3, "expected 3 collapsed cells");
        assert!(poisson_factors.contains(&16)); // sum(cell0_counts) = 16
        assert!(poisson_factors.contains(&0));
        assert!(poisson_factors.contains(&7));

        let compiled = crate::CompiledDensity::compile(red).unwrap();
        let mut scratch = crate::DensityScratch::default();
        for theta in [[-0.4, 0.2, 1.1], [1.3, -1.5, -0.2], [0.0, 0.0, 0.0]] {
            let mut g0 = [0.0; 3];
            let mut g1 = [0.0; 3];
            let mut gc = [0.0; 3];
            let d0 = g.eval_log_density_grad(&theta, &mut g0).unwrap();
            let d1 = red.eval_log_density_grad(&theta, &mut g1).unwrap();
            let dc = compiled.log_density_grad(&theta, &mut gc, &mut scratch);
            assert!((d0 - d1).abs() < 1e-11 * (1.0 + d0.abs()), "{d0} vs {d1}");
            assert!((d0 - dc).abs() < 1e-11 * (1.0 + d0.abs()), "{d0} vs {dc}");
            for j in 0..3 {
                assert!((g0[j] - g1[j]).abs() < 1e-11 * (1.0 + g0[j].abs()));
                assert!((g0[j] - gc[j]).abs() < 1e-11 * (1.0 + g0[j].abs()));
                // Central finite difference check.
                let eps = 1e-6;
                let mut tp = theta;
                let mut tm = theta;
                tp[j] += eps;
                tm[j] -= eps;
                let fd = (red.eval_log_density(&tp).unwrap() - red.eval_log_density(&tm).unwrap())
                    / (2.0 * eps);
                assert!((g1[j] - fd).abs() < 1e-6 * (1.0 + fd.abs()));
            }
        }
    }
}

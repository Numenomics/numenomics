//! Exact finite-discrete contraction (log-domain sum-product variable elimination) with
//! exact backward conditional restoration (generalized FFBS).

use serde::{Deserialize, Serialize};

use crate::error::{IrError, IrResult};
use crate::graph::{FactorKind, FactorNode, SlotSource};
use crate::scalar::Real;
use crate::special;
use numenomics_core::rng::Substream;

/// Planner-produced marginal of a finite discrete block.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DiscreteMarginalSpec {
    /// Table factors; their `TableSpec::vars` hold **local** variable indices.
    pub tables: Vec<FactorNode>,
    /// Cardinality of each local variable.
    pub cards: Vec<usize>,
    /// Smallest value of each local variable.
    pub los: Vec<i64>,
    /// Elimination order (local indices; min-fill).
    pub order: Vec<usize>,
    /// Variable names.
    pub names: Vec<String>,
}

#[derive(Clone, Debug)]
struct Potential<T> {
    vars: Vec<usize>,
    cards: Vec<usize>,
    vals: Vec<T>,
}

fn assignments(cards: &[usize]) -> usize {
    cards.iter().product()
}

/// Decode a row-major index into per-variable values.
fn decode(mut idx: usize, cards: &[usize], out: &mut [usize]) {
    for k in (0..cards.len()).rev() {
        out[k] = idx % cards[k];
        idx /= cards[k];
    }
}

fn encode(vals: &[usize], cards: &[usize]) -> usize {
    vals.iter().zip(cards).fold(0, |acc, (&v, &c)| acc * c + v)
}

impl<T: Real> Potential<T> {
    fn product(pots: &[&Self], all_cards: &[usize]) -> Self {
        let mut vars: Vec<usize> = pots.iter().flat_map(|p| p.vars.iter().copied()).collect();
        vars.sort_unstable();
        vars.dedup();
        let cards: Vec<usize> = vars.iter().map(|&v| all_cards[v]).collect();
        let n = assignments(&cards);
        let mut vals = Vec::with_capacity(n);
        let mut a = vec![0usize; vars.len()];
        for idx in 0..n {
            decode(idx, &cards, &mut a);
            let mut s = T::cst(0.0);
            for p in pots {
                let sub: Vec<usize> = p
                    .vars
                    .iter()
                    .map(|v| a[vars.binary_search(v).unwrap_or(0)])
                    .collect();
                s = s + p.vals[encode(&sub, &p.cards)].clone();
            }
            vals.push(s);
        }
        Self { vars, cards, vals }
    }

    fn sum_out(&self, x: usize) -> Self {
        let pos = self.vars.iter().position(|&v| v == x).unwrap_or(0);
        let mut vars = self.vars.clone();
        vars.remove(pos);
        let mut cards = self.cards.clone();
        let kx = cards.remove(pos);
        let n = assignments(&cards);
        let mut vals = Vec::with_capacity(n);
        let mut a = vec![0usize; vars.len()];
        let mut full = vec![0usize; self.vars.len()];
        for idx in 0..n {
            decode(idx, &cards, &mut a);
            let mut terms = Vec::with_capacity(kx);
            for xv in 0..kx {
                full[..pos].copy_from_slice(&a[..pos]);
                full[pos] = xv;
                full[pos + 1..].copy_from_slice(&a[pos..]);
                terms.push(self.vals[encode(&full, &self.cards)].clone());
            }
            vals.push(T::logsumexp(&terms));
        }
        Self { vars, cards, vals }
    }
}

fn table_potential<T: Real>(t: &FactorNode, src: &dyn SlotSource<T>) -> IrResult<Potential<T>> {
    let FactorKind::FiniteDiscreteTable(spec) = &t.kind else {
        return Err(IrError::InvalidGraph(
            "discrete marginal member is not a table".into(),
        ));
    };
    let vals = t.tape.eval(src, None)?;
    Ok(Potential {
        vars: spec.vars.clone(),
        cards: spec.cards.clone(),
        vals: t.args.iter().map(|&a| vals[a as usize].clone()).collect(),
    })
}

fn eliminate<T: Real>(
    spec: &DiscreteMarginalSpec,
    src: &dyn SlotSource<T>,
    mut record: Option<&mut Vec<Potential<T>>>,
) -> IrResult<T> {
    let mut pots: Vec<Potential<T>> = spec
        .tables
        .iter()
        .map(|t| table_potential(t, src))
        .collect::<IrResult<_>>()?;
    for &x in &spec.order {
        let (touch, rest): (Vec<Potential<T>>, Vec<Potential<T>>) =
            pots.into_iter().partition(|p| p.vars.contains(&x));
        let refs: Vec<&Potential<T>> = touch.iter().collect();
        let mut joint = Potential::product(&refs, &spec.cards);
        if !joint.vars.contains(&x) {
            // Variable with no table: uniform over its support (counting measure).
            joint = Potential::product(
                &[
                    &joint,
                    &Potential {
                        vars: vec![x],
                        cards: vec![spec.cards[x]],
                        vals: vec![T::cst(0.0); spec.cards[x]],
                    },
                ],
                &spec.cards,
            );
        }
        let msg = joint.sum_out(x);
        if let Some(r) = record.as_deref_mut() {
            r.push(joint);
        }
        pots = rest;
        pots.push(msg);
    }
    let mut total = T::cst(0.0);
    for p in pots {
        total = total + p.vals[0].clone();
    }
    Ok(total)
}

/// Exact marginal `ln sum_{discrete} exp(sum of tables)`.
///
/// # Errors
/// Propagates tape errors.
pub(crate) fn marginal_log_density<T: Real>(
    spec: &DiscreteMarginalSpec,
    src: &dyn SlotSource<T>,
) -> IrResult<T> {
    eliminate(spec, src, None)
}

/// Exact joint draw of the eliminated discrete block given the remaining variables
/// (backward sampling in reverse elimination order). Returns values (`lo`-shifted).
///
/// # Errors
/// Propagates tape errors.
pub fn sample_conditional(
    spec: &DiscreteMarginalSpec,
    src: &dyn SlotSource<f64>,
    rng: &mut Substream,
) -> IrResult<Vec<i64>> {
    let mut joints: Vec<Potential<f64>> = Vec::new();
    eliminate(spec, src, Some(&mut joints))?;
    let mut value: Vec<Option<usize>> = vec![None; spec.cards.len()];
    for (k, &x) in spec.order.iter().enumerate().rev() {
        let j = &joints[k];
        let pos = j.vars.iter().position(|&v| v == x).unwrap_or(0);
        let mut full: Vec<usize> = j.vars.iter().map(|&v| value[v].unwrap_or(0)).collect();
        let logits: Vec<f64> = (0..spec.cards[x])
            .map(|xv| {
                full[pos] = xv;
                j.vals[encode(&full, &j.cards)]
            })
            .collect();
        let lse = special::logsumexp(&logits);
        let u = rng.uniform_f64();
        let mut acc = 0.0;
        let mut pick = logits.len() - 1;
        for (i, l) in logits.iter().enumerate() {
            acc += (l - lse).exp();
            if u < acc {
                pick = i;
                break;
            }
        }
        value[x] = Some(pick);
    }
    Ok(value
        .iter()
        .zip(&spec.los)
        .map(|(v, lo)| lo + i64::try_from(v.unwrap_or(0)).unwrap_or(0))
        .collect())
}

/// Exact single-variable conditional marginals `P(x_k = v | rest)` (forward-backward by
/// brute-force re-elimination with each variable eliminated last).
///
/// # Errors
/// Propagates tape errors.
pub fn conditional_marginals(
    spec: &DiscreteMarginalSpec,
    src: &dyn SlotSource<f64>,
) -> IrResult<Vec<Vec<f64>>> {
    let total = eliminate(spec, src, None)?;
    let mut out = Vec::with_capacity(spec.cards.len());
    for x in 0..spec.cards.len() {
        let mut probs = Vec::with_capacity(spec.cards[x]);
        for v in 0..spec.cards[x] {
            // Clamp x = v by adding a -inf indicator table.
            let mut s2 = spec.clone();
            s2.order.retain(|&y| y != x);
            let mut pots: Vec<Potential<f64>> = s2
                .tables
                .iter()
                .map(|t| table_potential(t, src))
                .collect::<IrResult<_>>()?;
            for p in &mut pots {
                if let Some(pos) = p.vars.iter().position(|&y| y == x) {
                    let mut a = vec![0usize; p.vars.len()];
                    for idx in 0..p.vals.len() {
                        decode(idx, &p.cards, &mut a);
                        if a[pos] != v {
                            p.vals[idx] = f64::NEG_INFINITY;
                        }
                    }
                }
            }
            let mut acc = pots;
            for &y in &s2.order {
                let (touch, rest): (Vec<Potential<f64>>, Vec<Potential<f64>>) =
                    acc.into_iter().partition(|p| p.vars.contains(&y));
                let refs: Vec<&Potential<f64>> = touch.iter().collect();
                let joint = Potential::product(&refs, &spec.cards);
                let msg = if joint.vars.contains(&y) {
                    joint.sum_out(y)
                } else {
                    joint
                };
                acc = rest;
                acc.push(msg);
            }
            let refs: Vec<&Potential<f64>> = acc.iter().collect();
            let last = Potential::product(&refs, &spec.cards);
            let lse = special::logsumexp(&last.vals);
            probs.push((lse - total).exp());
        }
        out.push(probs);
    }
    Ok(out)
}

/// Greedy min-fill elimination order over the interaction graph of the tables.
#[must_use]
pub fn min_fill_order(n_vars: usize, scopes: &[Vec<usize>]) -> Vec<usize> {
    let mut adj: Vec<std::collections::BTreeSet<usize>> =
        vec![std::collections::BTreeSet::new(); n_vars];
    for s in scopes {
        for &a in s {
            for &b in s {
                if a != b {
                    adj[a].insert(b);
                }
            }
        }
    }
    let mut alive = vec![true; n_vars];
    let mut order = Vec::with_capacity(n_vars);
    for _ in 0..n_vars {
        let mut best = (usize::MAX, usize::MAX);
        for v in (0..n_vars).filter(|&v| alive[v]) {
            let nb: Vec<usize> = adj[v].iter().copied().filter(|&u| alive[u]).collect();
            let mut fill = 0;
            for (i, &a) in nb.iter().enumerate() {
                for &b in &nb[i + 1..] {
                    if !adj[a].contains(&b) {
                        fill += 1;
                    }
                }
            }
            if fill < best.0 {
                best = (fill, v);
            }
        }
        let v = best.1;
        let nb: Vec<usize> = adj[v].iter().copied().filter(|&u| alive[u]).collect();
        for &a in &nb {
            for &b in &nb {
                if a != b {
                    adj[a].insert(b);
                }
            }
        }
        alive[v] = false;
        order.push(v);
    }
    order
}

/// Largest intermediate joint table size of an elimination order.
#[must_use]
pub fn max_clique_states(cards: &[usize], scopes: &[Vec<usize>], order: &[usize]) -> usize {
    let mut pots: Vec<Vec<usize>> = scopes.to_vec();
    let mut worst = 1usize;
    for &x in order {
        let (touch, rest): (Vec<Vec<usize>>, Vec<Vec<usize>>) =
            pots.into_iter().partition(|p| p.contains(&x));
        let mut u: Vec<usize> = touch.into_iter().flatten().collect();
        u.push(x);
        u.sort_unstable();
        u.dedup();
        worst = worst.max(
            u.iter()
                .map(|&v| cards[v])
                .fold(1usize, usize::saturating_mul),
        );
        u.retain(|&v| v != x);
        pots = rest;
        pots.push(u);
    }
    worst
}

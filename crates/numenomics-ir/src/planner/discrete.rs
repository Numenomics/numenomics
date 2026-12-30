//! Exact finite-discrete contraction (log-domain sum-product variable elimination) with
//! exact backward conditional restoration (generalized FFBS).

use serde::{Deserialize, Serialize};

use crate::error::{IrError, IrResult};
use crate::graph::{FactorKind, FactorNode, SlotSource};
use crate::scalar::Real;
use numenomics_core::rng::Substream;
use numenomics_core::special;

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

fn encode(vals: &[usize], cards: &[usize]) -> usize {
    vals.iter().zip(cards).fold(0, |acc, (&v, &c)| acc * c + v)
}

impl<T: Real> Potential<T> {
    fn product(pots: &[&Self], all_cards: &[usize]) -> Self {
        if pots.is_empty() {
            return Self {
                vars: Vec::new(),
                cards: Vec::new(),
                vals: vec![T::cst(0.0)],
            };
        }
        let mut vars: Vec<usize> = pots.iter().flat_map(|p| p.vars.iter().copied()).collect();
        vars.sort_unstable();
        vars.dedup();
        if pots.len() == 1 && pots[0].vars == vars {
            return pots[0].clone();
        }
        let cards: Vec<usize> = vars.iter().map(|&v| all_cards[v]).collect();
        let n = assignments(&cards);
        let mut vals = vec![T::cst(0.0); n];
        if n == 0 {
            return Self { vars, cards, vals };
        }
        let n_dims = vars.len();
        let mut a_stack = [0usize; 8];
        let mut s_stack = [0usize; 8];
        let mut a_heap = Vec::new();
        let mut s_heap = Vec::new();
        let (a, strides): (&mut [usize], &mut [usize]) = if n_dims <= 8 {
            (&mut a_stack[..n_dims], &mut s_stack[..n_dims])
        } else {
            a_heap.resize(n_dims, 0);
            s_heap.resize(n_dims, 0);
            (&mut a_heap, &mut s_heap)
        };
        for (pi, p) in pots.iter().enumerate() {
            if p.vars.is_empty() {
                let c = &p.vals[0];
                if pi == 0 {
                    vals.fill(c.clone());
                } else {
                    for out in &mut vals {
                        *out = out.clone() + c.clone();
                    }
                }
                continue;
            }
            if p.vars == vars {
                if pi == 0 {
                    vals.clone_from_slice(&p.vals);
                } else {
                    for (out, v) in vals.iter_mut().zip(&p.vals) {
                        *out = out.clone() + v.clone();
                    }
                }
                continue;
            }
            // Fast broadcast path for a unary potential into a 2-variable clique (chains/trees).
            if n_dims == 2 && p.vars.len() == 1 {
                let (c0, c1) = (cards[0], cards[1]);
                if p.vars[0] == vars[0] {
                    for i in 0..c0 {
                        let pv = &p.vals[i];
                        let row = &mut vals[i * c1..(i + 1) * c1];
                        if pi == 0 {
                            row.fill(pv.clone());
                        } else {
                            for out in row {
                                *out = out.clone() + pv.clone();
                            }
                        }
                    }
                    continue;
                } else if p.vars[0] == vars[1] {
                    for i in 0..c0 {
                        let row = &mut vals[i * c1..(i + 1) * c1];
                        if pi == 0 {
                            row.clone_from_slice(&p.vals);
                        } else {
                            for (out, pv) in row.iter_mut().zip(&p.vals) {
                                *out = out.clone() + pv.clone();
                            }
                        }
                    }
                    continue;
                }
            }
            // Precompute per-joint-variable strides into `p.vals` once (zero inner binary_search
            // or heap allocation).
            strides.fill(0);
            let mut s = 1usize;
            for (&v, &c) in p.vars.iter().zip(&p.cards).rev() {
                if let Ok(j) = vars.binary_search(&v) {
                    strides[j] += s;
                }
                s *= c;
            }
            a.fill(0);
            let mut p_idx = 0usize;
            for out in &mut vals {
                if pi == 0 {
                    *out = p.vals[p_idx].clone();
                } else {
                    *out = out.clone() + p.vals[p_idx].clone();
                }
                for k in (0..n_dims).rev() {
                    a[k] += 1;
                    p_idx += strides[k];
                    if a[k] < cards[k] {
                        break;
                    }
                    p_idx -= a[k] * strides[k];
                    a[k] = 0;
                }
            }
        }
        Self { vars, cards, vals }
    }

    fn sum_out(&self, x: usize) -> Self {
        let Some(pos) = self.vars.iter().position(|&v| v == x) else {
            return self.clone();
        };
        let mut vars = self.vars.clone();
        vars.remove(pos);
        let mut cards = self.cards.clone();
        let kx = cards.remove(pos);
        let outer = assignments(&self.cards[..pos]);
        let inner = assignments(&self.cards[pos + 1..]);
        let mut vals = Vec::with_capacity(outer * inner);
        if inner == 1 {
            for o in 0..outer {
                let start = o * kx;
                vals.push(T::logsumexp(&self.vals[start..start + kx]));
            }
        } else {
            let mut terms = Vec::with_capacity(kx);
            for o in 0..outer {
                let base = o * kx * inner;
                for i in 0..inner {
                    terms.clear();
                    for xv in 0..kx {
                        terms.push(self.vals[base + xv * inner + i].clone());
                    }
                    vals.push(T::logsumexp(&terms));
                }
            }
        }
        Self { vars, cards, vals }
    }
}

impl Potential<f64> {
    /// Marginalize `self` (assumed to have sorted `self.vars`) onto the intersection of
    /// `self.vars` and sorted `target_vars` in a single stride-odometer sweep.
    fn marginalize_to(&self, target_vars: &[usize], all_cards: &[usize]) -> Self {
        let kept: Vec<usize> = self
            .vars
            .iter()
            .copied()
            .filter(|v| target_vars.binary_search(v).is_ok())
            .collect();
        if kept.len() == self.vars.len() {
            return self.clone();
        }
        if kept.is_empty() {
            return Self {
                vars: Vec::new(),
                cards: Vec::new(),
                vals: vec![special::log_sum_exp(&self.vals)],
            };
        }
        if self.vars.len() == kept.len() + 1 {
            let drop_v = self
                .vars
                .iter()
                .copied()
                .find(|v| kept.binary_search(v).is_err())
                .expect("exactly one dropped variable");
            return self.sum_out(drop_v);
        }
        let cards: Vec<usize> = kept.iter().map(|&v| all_cards[v]).collect();
        let n_out = assignments(&cards);
        if n_out == 0 {
            return Self {
                vars: kept,
                cards,
                vals: Vec::new(),
            };
        }
        // Compute row-major strides in the target table.
        let mut out_strides = vec![1usize; kept.len()];
        for k in (0..kept.len().saturating_sub(1)).rev() {
            out_strides[k] = out_strides[k + 1] * cards[k + 1];
        }
        let t_strides: Vec<usize> = self
            .vars
            .iter()
            .map(|v| kept.binary_search(v).map_or(0, |j| out_strides[j]))
            .collect();

        // Pass 1: NaN-propagating maximum per target bucket.
        let mut maxes = vec![f64::NEG_INFINITY; n_out];
        let mut a = vec![0usize; self.vars.len()];
        let mut t_idx = 0usize;
        for &val in &self.vals {
            let m = &mut maxes[t_idx];
            if val.is_nan() || val > *m {
                *m = val;
            }
            for k in (0..self.vars.len()).rev() {
                a[k] += 1;
                t_idx += t_strides[k];
                if a[k] < self.cards[k] {
                    break;
                }
                t_idx -= a[k] * t_strides[k];
                a[k] = 0;
            }
        }

        // Pass 2: shifted sum of exponentials per target bucket.
        let mut sums = vec![0.0_f64; n_out];
        a.fill(0);
        t_idx = 0;
        for &val in &self.vals {
            let m = maxes[t_idx];
            if m.is_finite() {
                sums[t_idx] += (val - m).exp();
            }
            for k in (0..self.vars.len()).rev() {
                a[k] += 1;
                t_idx += t_strides[k];
                if a[k] < self.cards[k] {
                    break;
                }
                t_idx -= a[k] * t_strides[k];
                a[k] = 0;
            }
        }

        let vals: Vec<f64> = maxes
            .iter()
            .zip(&sums)
            .map(|(&m, &s)| if m.is_finite() { m + s.ln() } else { m })
            .collect();
        Self {
            vars: kept,
            cards,
            vals,
        }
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
        if logits.is_empty() || logits.iter().any(|l| l.is_nan()) {
            return Err(IrError::InvalidGraph(format!(
                "discrete conditional sampling for `{}` encountered empty or NaN logits",
                spec.names.get(x).map_or("?", String::as_str)
            )));
        }
        let lse = special::log_sum_exp(&logits);
        if !lse.is_finite() {
            return Err(IrError::InvalidGraph(format!(
                "discrete conditional sampling for `{}` has zero posterior support (all -inf/non-finite logits)",
                spec.names.get(x).map_or("?", String::as_str)
            )));
        }
        let u = rng.uniform_f64();
        let mut acc = 0.0;
        let mut last_positive = None;
        let mut pick = None;
        for (i, &l) in logits.iter().enumerate() {
            if !l.is_finite() {
                continue;
            }
            let p = (l - lse).exp();
            if p <= 0.0 {
                continue;
            }
            last_positive = Some(i);
            acc += p;
            if u < acc {
                pick = Some(i);
                break;
            }
        }
        let chosen = pick.or(last_positive).ok_or_else(|| {
            IrError::InvalidGraph(format!(
                "discrete conditional sampling for `{}` had no positive-weight state",
                spec.names.get(x).map_or("?", String::as_str)
            ))
        })?;
        value[x] = Some(chosen);
    }
    Ok(value
        .iter()
        .zip(&spec.los)
        .map(|(v, lo)| lo + i64::try_from(v.unwrap_or(0)).unwrap_or(0))
        .collect())
}

/// Exact single-variable conditional marginals `P(x_k = v | rest)` via two-pass
/// Shafer–Shenoy sum-product message passing over the elimination clique tree (generalized
/// forward-backward; Lean `IrDiscreteAndJetIdentities.chainNormalizedMarginal_eq`).
///
/// Exact for arbitrary discrete factor graphs (chains, trees, cyclic/loopy graphs,
/// disconnected components, and `-inf` hard constraints) without message division.
///
/// # Errors
/// Propagates tape errors.
pub fn conditional_marginals(
    spec: &DiscreteMarginalSpec,
    src: &dyn SlotSource<f64>,
) -> IrResult<Vec<Vec<f64>>> {
    let n_vars = spec.cards.len();
    if n_vars == 0 {
        return Ok(Vec::new());
    }

    // Validate/complete elimination order so every variable 0..n_vars has a unique position.
    let mut seen = vec![false; n_vars];
    let mut order = Vec::with_capacity(n_vars);
    for &v in &spec.order {
        if v < n_vars && !seen[v] {
            seen[v] = true;
            order.push(v);
        }
    }
    for (v, &is_seen) in seen.iter().enumerate() {
        if !is_seen {
            order.push(v);
        }
    }
    let mut elim_pos = vec![0usize; n_vars];
    for (k, &v) in order.iter().enumerate() {
        elim_pos[v] = k;
    }

    // Evaluate each factor table once and assign it to the earliest eliminated variable in its scope.
    let mut buckets: Vec<Vec<Potential<f64>>> = vec![Vec::new(); n_vars];
    let mut const_log_z = 0.0_f64;
    for t in &spec.tables {
        let p = table_potential(t, src)?;
        if let Some(first_k) = p.vars.iter().map(|&v| elim_pos[v]).min() {
            buckets[first_k].push(p);
        } else {
            const_log_z += p.vals[0];
        }
    }

    // Upward pass (elimination order): build local potentials, clique joints, and upward messages.
    let mut local_phi: Vec<Potential<f64>> = Vec::with_capacity(n_vars);
    let mut joint: Vec<Potential<f64>> = Vec::with_capacity(n_vars);
    let mut up: Vec<Potential<f64>> = Vec::with_capacity(n_vars);
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n_vars];
    let mut root_log_z = 0.0_f64;

    for k in 0..n_vars {
        let x = order[k];
        let bucket_refs: Vec<&Potential<f64>> = buckets[k].iter().collect();
        let mut phi = Potential::product(&bucket_refs, &spec.cards);
        if !phi.vars.contains(&x) && children[k].is_empty() {
            // Variable with no table or incoming child message: uniform over its support.
            let uniform = Potential {
                vars: vec![x],
                cards: vec![spec.cards[x]],
                vals: vec![0.0_f64; spec.cards[x]],
            };
            phi = Potential::product(&[&phi, &uniform], &spec.cards);
        }
        let j = if children[k].is_empty() {
            phi.clone()
        } else {
            let mut refs: Vec<&Potential<f64>> = Vec::with_capacity(1 + children[k].len());
            refs.push(&phi);
            for &c in &children[k] {
                refs.push(&up[c]);
            }
            Potential::product(&refs, &spec.cards)
        };
        let msg = j.sum_out(x);
        if let Some(parent_k) = msg.vars.iter().map(|&v| elim_pos[v]).min() {
            children[parent_k].push(k);
        } else {
            root_log_z += msg.vals[0];
        }
        local_phi.push(phi);
        joint.push(j);
        up.push(msg);
    }

    let total_log_z = const_log_z + root_log_z;

    // Downward pass (reverse elimination order): propagate downward messages without division
    // (Shafer–Shenoy prefix/suffix exclusion) and read each variable's exact marginal.
    let mut down: Vec<Option<Potential<f64>>> = vec![None; n_vars];
    let mut out: Vec<Vec<f64>> = vec![Vec::new(); n_vars];

    for k in (0..n_vars).rev() {
        let x = order[k];
        let log_m = if let Some(d) = &down[k] {
            let belief = Potential::product(&[&joint[k], d], &spec.cards);
            belief.marginalize_to(&[x], &spec.cards)
        } else {
            joint[k].marginalize_to(&[x], &spec.cards)
        };
        if total_log_z.is_finite() {
            let lse = special::log_sum_exp(&log_m.vals);
            out[x] = log_m.vals.iter().map(|&v| (v - lse).exp()).collect();
        } else {
            out[x] = vec![f64::NAN; spec.cards[x]];
        }

        let ch = &children[k];
        if ch.is_empty() {
            continue;
        }
        let base_k = if let Some(d) = &down[k] {
            Potential::product(&[&local_phi[k], d], &spec.cards)
        } else {
            local_phi[k].clone()
        };
        if ch.len() == 1 {
            let c = ch[0];
            down[c] = Some(base_k.marginalize_to(&up[c].vars, &spec.cards));
        } else {
            let m = ch.len();
            let mut pref: Vec<Potential<f64>> = Vec::with_capacity(m);
            pref.push(base_k);
            for i in 0..m - 1 {
                let next = Potential::product(&[&pref[i], &up[ch[i]]], &spec.cards);
                pref.push(next);
            }
            let mut suff: Option<Potential<f64>> = None;
            for i in (0..m).rev() {
                let c = ch[i];
                let excl = if let Some(s) = &suff {
                    Potential::product(&[&pref[i], s], &spec.cards)
                } else {
                    pref[i].clone()
                };
                down[c] = Some(excl.marginalize_to(&up[c].vars, &spec.cards));
                if i > 0 {
                    suff = Some(if let Some(s) = &suff {
                        Potential::product(&[&up[c], s], &spec.cards)
                    } else {
                        up[c].clone()
                    });
                }
            }
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{Expr, LocalTape, TableSpec};
    use numenomics_core::rng::PhaseDomain;

    struct EmptySrc;
    impl SlotSource<f64> for EmptySrc {
        fn slot(&self, _s: usize) -> f64 {
            0.0
        }
        fn disc(&self, _s: usize) -> i64 {
            0
        }
    }

    fn single_var_spec(logits: &[f64]) -> DiscreteMarginalSpec {
        let mut tape = LocalTape::new();
        let exprs: Vec<Expr> = logits.iter().map(|&v| Expr::c(v)).collect();
        let args = tape.push_exprs(&exprs);
        let table = FactorNode {
            label: "t".to_owned(),
            kind: FactorKind::FiniteDiscreteTable(Box::new(TableSpec {
                vars: vec![0],
                cards: vec![logits.len()],
                los: vec![10],
            })),
            tape,
            args,
            slots: Vec::new(),
            scope: Vec::new(),
        };
        DiscreteMarginalSpec {
            tables: vec![table],
            cards: vec![logits.len()],
            los: vec![10],
            order: vec![0],
            names: vec!["z".to_owned()],
        }
    }

    #[test]
    fn sample_conditional_rejects_all_neginf_and_never_picks_neginf_state() {
        let all_neginf = single_var_spec(&[f64::NEG_INFINITY; 3]);
        let mut rng = Substream::new(1, PhaseDomain::Production, 0, 0);
        assert!(
            matches!(
                sample_conditional(&all_neginf, &EmptySrc, &mut rng),
                Err(IrError::InvalidGraph(_))
            ),
            "all -inf logits must fail closed instead of silently picking S-1"
        );

        let with_nan = single_var_spec(&[0.0, f64::NAN, -1.0]);
        assert!(matches!(
            sample_conditional(&with_nan, &EmptySrc, &mut rng),
            Err(IrError::InvalidGraph(_))
        ));

        let single_support = single_var_spec(&[f64::NEG_INFINITY, 0.0, f64::NEG_INFINITY]);
        for seed in 0_u64..64 {
            let mut s_rng = Substream::new(seed, PhaseDomain::Production, 0, 0);
            let draw = sample_conditional(&single_support, &EmptySrc, &mut s_rng)
                .expect("single finite logit must succeed");
            assert_eq!(draw, vec![11], "must always pick the unique finite state");
        }
    }
}

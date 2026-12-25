//! Recognizes the forward recursion of hidden Markov models.
//!
//! Written out over time, the recursion has nothing to batch: each step depends on the one
//! before. A chain is found from its end, `log_sum_exp` over the last forward variables, back to
//! where the recursion starts. Every step has the form
//! `L_(t+1)[j] = log_sum_exp_i (L_t[i] + w_t[i][j])`, and `w_t[i][j]` is split into a term of `i`,
//! a term of `j`, and a rest that is the transition matrix. Emissions may therefore be added
//! inside or outside of the `log_sum_exp`, before or after the transition.

use std::collections::{BTreeMap, HashMap};

use numenomics_core::hmm::{Bundle, MAX_LANES};

mod emission;

use super::{ProgramBuilder, node_id};
use crate::array_map::ArrayMap;
use crate::graph::{BinOp, TNode, UnOp};

/// Sum of nodes, each added (`false`) or subtracted (`true`), in ascending order.
type Sum = Vec<(u32, bool)>;

/// `state + rest`, one term of a `log_sum_exp`.
#[derive(Clone, Debug)]
struct Term {
    state: u32,
    rest: Sum,
}

/// A recursion over `steps` transitions between `k` states.
#[derive(Debug)]
struct Chain {
    end: u32,
    /// Nodes that only the recursion itself may use.
    interior: Vec<u32>,
    init: Vec<Sum>,
    /// Distinct transition matrices by row, in order of their last use.
    matrices: Vec<Vec<Sum>>,
    /// Matrix of each transition, the last one first.
    matrix: Vec<u32>,
    /// Emissions `[t][j]` after transition `t`.
    emissions: Vec<Vec<Sum>>,
}

impl Chain {
    fn states(&self) -> usize {
        self.init.len()
    }

    fn inputs(&self) -> impl Iterator<Item = u32> + '_ {
        let rows = self.matrices.iter().chain(&self.emissions).flatten();
        self.init.iter().chain(rows).flatten().map(|t| t.0)
    }

    /// Whether replacing the recursion saves work.
    fn pays(&self) -> bool {
        self.matrix.len() >= 3
    }
}

/// The `log_sum_exp` trees of a tape.
struct Trees<'a> {
    builder: &'a ProgramBuilder,
    /// Whether a `log_add_exp` node is the root of its tree.
    root: Vec<bool>,
    /// The tree reached from a node by additions alone that has the most trees below it.
    state: Vec<Option<(u32, u32)>>,
}

impl<'a> Trees<'a> {
    fn new(builder: &'a ProgramBuilder, roots: &[u32]) -> Self {
        let nodes = &builder.tape.nodes;
        let n = nodes.len();
        let live = builder.reachable(roots.iter().copied(), |_| false);
        // Uses of each node; one that is not the operand of a `log_add_exp` counts double.
        let mut uses = vec![0_u32; n];
        for &r in roots {
            uses[r as usize] = 2;
        }
        for (i, &node) in nodes.iter().enumerate().filter(|&(i, _)| live[i]) {
            let weight = match node {
                TNode::Bin(BinOp::LogAddExp, ..) => 1,
                _ => 2,
            };
            builder.for_each_operand(node_id(i), |a| {
                uses[a as usize] = uses[a as usize].saturating_add(weight);
            });
        }
        let mut root = vec![false; n];
        let mut state = vec![None; n];
        // Longest chain of trees that ends in or below a node.
        let mut rank = vec![0_u32; n];
        for (i, &node) in nodes.iter().enumerate().filter(|&(i, _)| live[i]) {
            let mut below = 0;
            builder.for_each_operand(node_id(i), |a| below = below.max(rank[a as usize]));
            root[i] = uses[i] > 1 && matches!(node, TNode::Bin(BinOp::LogAddExp, ..));
            rank[i] = below + u32::from(root[i]);
            state[i] = match node {
                _ if root[i] => Some((rank[i], node_id(i))),
                TNode::Bin(BinOp::Sub, a, _) => state[a as usize],
                TNode::Bin(BinOp::Add, a, b) => match (state[a as usize], state[b as usize]) {
                    // Two equally deep ones could both be the state.
                    (Some((p, _)), Some((q, _))) if p == q => None,
                    (a, b) => a.max(b),
                },
                _ => None,
            };
        }
        Self {
            builder,
            root,
            state,
        }
    }

    /// Terms of the tree at `id` from left to right, unless one of them has no state.
    fn terms(&self, id: u32) -> Option<Vec<Term>> {
        let (mut terms, mut stack) = (Vec::new(), vec![id]);
        while let Some(x) = stack.pop() {
            match self.builder.node(x) {
                TNode::Bin(BinOp::LogAddExp, a, b) if x == id || !self.root[x as usize] => {
                    stack.extend([b, a]);
                }
                _ => terms.push(self.term(x)?),
            }
        }
        Some(terms)
    }

    fn term(&self, mut x: u32) -> Option<Term> {
        let (_, state) = self.state[x as usize]?;
        let mut rest = Sum::new();
        while x != state {
            let TNode::Bin(op, a, b) = self.builder.node(x) else {
                return None;
            };
            let (next, other) = if self.state[a as usize].is_some_and(|s| s.1 == state) {
                (a, b)
            } else {
                (b, a)
            };
            rest.push((other, op == BinOp::Sub));
            x = next;
        }
        rest.sort_unstable();
        Some(Term { state, rest })
    }

    /// The states that `columns` have in common and the weights `[j][i]`, if every column has
    /// one term for each.
    fn step(mut columns: Vec<Vec<Term>>) -> Option<(Vec<u32>, Vec<Vec<Sum>>)> {
        for c in &mut columns {
            c.sort_by_key(|t| t.state);
        }
        let states: Vec<u32> = columns.first()?.iter().map(|t| t.state).collect();
        let distinct = states.windows(2).all(|w| w[0] < w[1]);
        let same = |c: &Vec<Term>| c.iter().map(|t| &t.state).eq(&states);
        (distinct && states.len() > 1 && columns.iter().all(same)).then(|| {
            let rests = |c: Vec<Term>| c.into_iter().map(|t| t.rest).collect();
            (states, columns.into_iter().map(rests).collect())
        })
    }

    /// The recursion that ends in the tree at `end`.
    fn chain(&self, end: u32) -> Option<Chain> {
        let mut terms = self.terms(end)?;
        let k = {
            let mut states: Vec<u32> = terms.iter().map(|t| t.state).collect();
            states.sort_unstable();
            states.dedup();
            states.len()
        };
        // Weights of the transitions, the last one first.
        let mut steps: Vec<Vec<Vec<Sum>>> = Vec::new();
        let mut last = vec![Sum::new(); k];
        let mut states;
        if k > 1 && terms.len() == k * k {
            // Without a last emission, the trees of the last step merge with the sum over them.
            let mut columns = Vec::with_capacity(k);
            while !terms.is_empty() {
                let rest = terms.split_off(k);
                columns.push(core::mem::replace(&mut terms, rest));
            }
            let (first, weights) = Self::step(columns)?;
            steps.push(weights);
            states = first;
        } else {
            let (first, mut weights) = Self::step(vec![terms])?;
            last = weights.pop()?;
            states = first;
        }
        let mut interior = Vec::new();
        loop {
            let columns: Option<Vec<_>> = states.iter().map(|&s| self.terms(s)).collect();
            let Some((before, weights)) = columns.and_then(Self::step) else {
                break;
            };
            if before.len() != k {
                break;
            }
            interior.append(&mut states);
            steps.push(weights);
            states = before;
        }
        if steps.is_empty() {
            return None;
        }

        // Split the weights; `after` holds the terms of the states after the transition.
        let mut after = last;
        let (mut matrices, mut matrix, mut emissions) = (Vec::new(), Vec::new(), Vec::new());
        let mut known: HashMap<Vec<Sum>, u32> = HashMap::new();
        for mut w in steps {
            for (j, after) in after.iter_mut().enumerate() {
                let common = common(w[j].iter());
                w[j].iter_mut().for_each(|x| remove(x, &common));
                after.extend(common);
            }
            let before: Vec<Sum> = (0..k)
                .map(|i| {
                    let common = common(w.iter().map(|c| &c[i]));
                    for c in &mut w {
                        remove(&mut c[i], &common);
                    }
                    common
                })
                .collect();
            let by_row: Vec<Sum> = (0..k * k).map(|x| w[x % k][x / k].clone()).collect();
            let m = *known.entry(by_row).or_insert_with_key(|m| {
                matrices.push(m.clone());
                node_id(matrices.len() - 1)
            });
            matrix.push(m);
            emissions.push(core::mem::replace(&mut after, before));
        }
        emissions.reverse();
        let mut init = after;
        for (sum, s) in init.iter_mut().zip(states) {
            sum.push((s, false));
        }
        Some(Chain {
            end,
            interior,
            init,
            matrices,
            matrix,
            emissions,
        })
    }
}

/// Terms that all sums share.
fn common<'a>(mut sums: impl Iterator<Item = &'a Sum>) -> Sum {
    let mut out = sums.next().cloned().unwrap_or_default();
    for s in sums {
        let mut left = s.clone();
        out.retain(|t| {
            let at = left.iter().position(|x| x == t);
            at.map(|at| left.remove(at)).is_some()
        });
    }
    out
}

fn remove(sum: &mut Sum, terms: &Sum) {
    for t in terms {
        if let Some(at) = sum.iter().position(|x| x == t) {
            sum.remove(at);
        }
    }
}

impl ProgramBuilder {
    /// Find the forward recursions of hidden Markov models and compute each by an
    /// [`ArrayMap::Hmm`], several side by side. Returns the replacement of each likelihood.
    pub(super) fn fuse_hmm_pass(&mut self, roots: &[u32]) -> HashMap<u32, u32> {
        let mut replaced = HashMap::new();
        let sums = |n: &&TNode| matches!(n, TNode::Bin(BinOp::LogAddExp, ..));
        if self.tape.nodes.iter().filter(sums).count() < 4 {
            return replaced;
        }
        let trees = Trees::new(self, roots);
        let mut chains: Vec<Chain> = Vec::new();
        let mut taken = vec![false; self.tape.nodes.len()];
        for i in (0..taken.len()).rev() {
            if trees.root[i]
                && !taken[i]
                && let Some(chain) = trees.chain(node_id(i))
                && chain.pays()
                && !chain.interior.iter().any(|&x| taken[x as usize])
            {
                taken[i] = true;
                chain
                    .interior
                    .iter()
                    .for_each(|&x| taken[x as usize] = true);
                chains.push(chain);
            }
        }
        // Forward variables that something else reads as well have to be computed anyway.
        let mut ends = vec![false; taken.len()];
        loop {
            let before = chains.len();
            ends.fill(false);
            for c in &chains {
                ends[c.end as usize] = true;
            }
            let inputs = chains.iter().flat_map(Chain::inputs);
            let used = self.reachable(roots.iter().copied().chain(inputs), |x| ends[x as usize]);
            chains.retain(|c| !c.interior.iter().any(|&x| used[x as usize]));
            if chains.len() == before {
                break;
            }
        }
        if chains.is_empty() {
            return replaced;
        }
        // Chains that feed others cannot run beside them.
        ends.fill(false);
        for c in &chains {
            ends[c.end as usize] = true;
        }
        let mut level = vec![0_u32; ends.len()];
        for i in 0..ends.len() {
            let mut below = 0;
            self.for_each_operand(node_id(i), |a| below = below.max(level[a as usize]));
            level[i] = below + u32::from(ends[i]);
        }
        let mut groups: BTreeMap<(u32, usize), Vec<Chain>> = BTreeMap::new();
        for c in chains {
            let key = (level[c.end as usize], c.states());
            groups.entry(key).or_default().push(c);
        }
        for ((_, k), mut chains) in groups {
            chains.sort_by_key(|c| (core::cmp::Reverse(c.matrix.len()), c.matrices.len(), c.end));
            while !chains.is_empty() {
                // Aligned at their ends, chains of one bundle have to change matrices together.
                let longest = chains[0].matrix.clone();
                let fits = |c: &Chain| longest.starts_with(&c.matrix);
                let fitting = chains.iter().filter(|c| fits(c)).count().min(MAX_LANES);
                let mut open = 1 << fitting.ilog2();
                let (bundle, rest) = chains.into_iter().partition(|c| {
                    let take = open > 0 && fits(c);
                    open -= usize::from(take);
                    take
                });
                chains = rest;
                self.call_hmm(k, &bundle, &mut replaced);
            }
        }
        replaced
    }

    fn call_hmm(&mut self, k: usize, chains: &[Chain], replaced: &mut HashMap<u32, u32>) {
        let mut matrix = chains[0].matrix.clone();
        matrix.reverse();
        let steps = matrix.len();
        let start: Vec<usize> = chains.iter().map(|c| steps - c.matrix.len()).collect();
        let mut args = Vec::new();
        let nothing = Sum::new();
        for i in 0..k {
            for c in chains {
                args.push(self.sum(&c.init[i]));
            }
        }
        for m in 0..chains[0].matrices.len() {
            for ij in 0..k * k {
                for c in chains {
                    let x = c.matrices.get(m).map_or(&nothing, |m| &m[ij]);
                    args.push(self.sum(x));
                }
            }
        }
        let emissions = self.emissions(chains, steps).map(|(emissions, params)| {
            args.extend(params);
            emissions
        });
        if emissions.is_none() {
            for t in 0..steps {
                for j in 0..k {
                    for (c, &s) in chains.iter().zip(&start) {
                        let x = t.checked_sub(s).map_or(&nothing, |t| &c.emissions[t][j]);
                        args.push(self.sum(x));
                    }
                }
            }
        }
        let out = self.call(
            ArrayMap::Hmm(Bundle::new(k, matrix, start, emissions)),
            args,
        );
        replaced.extend(chains.iter().map(|c| c.end).zip(out));
    }

    fn sum(&mut self, terms: &Sum) -> u32 {
        // Start with an added term.
        let first = terms.iter().position(|t| !t.1);
        let Some(first) = first.or_else(|| (!terms.is_empty()).then_some(0)) else {
            return self.constant(0.0);
        };
        let (x, negative) = terms[first];
        let mut acc = if negative { self.un(UnOp::Neg, x) } else { x };
        for (_, &(x, negative)) in terms.iter().enumerate().filter(|&(i, _)| i != first) {
            let op = if negative { BinOp::Sub } else { BinOp::Add };
            acc = self.bin(op, acc, x);
        }
        acc
    }

    fn for_each_operand(&self, id: u32, mut f: impl FnMut(u32)) {
        match self.node(id) {
            TNode::Un(_, a) => f(a),
            TNode::Bin(_, a, b) => [a, b].into_iter().for_each(f),
            node => self.operands(node).iter().copied().for_each(f),
        }
    }

    /// Nodes that `from` depend on, themselves included, without looking behind `stop`.
    fn reachable(&self, from: impl Iterator<Item = u32>, stop: impl Fn(u32) -> bool) -> Vec<bool> {
        let mut seen = vec![false; self.tape.nodes.len()];
        from.for_each(|r| seen[r as usize] = true);
        for i in (0..seen.len()).rev() {
            if seen[i] && !stop(node_id(i)) {
                self.for_each_operand(node_id(i), |a| seen[a as usize] = true);
            }
        }
        seen
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{assert_close, run_program};
    use super::super::{Batch, Op, Program};
    use super::*;

    /// Lanes of every fused bundle.
    fn bundles(p: &Program) -> Vec<usize> {
        let lanes = |b: &Batch| match &b.op {
            Op::Map(m, _) => match &**m {
                ArrayMap::Hmm(b) => Some(b.lanes()),
                _ => None,
            },
            _ => None,
        };
        p.batches.iter().filter_map(lanes).collect()
    }

    /// Ways to write the same recursion.
    #[derive(Clone, Copy, PartialEq)]
    enum EmissionPlacement {
        /// `alpha[j] = emission[j] + log_sum_exp_i (alpha[i] + a[i][j])`.
        Outside,
        /// `alpha[j] = log_sum_exp_i (alpha[i] + a[i][j] + emission[j])`.
        Inside,
        /// `alpha[i]` joins its emission after the transition.
        Before,
    }

    struct Model {
        b: ProgramBuilder,
        x: Vec<f64>,
        /// Log forward variables by time of the last chain written.
        alpha: Vec<Vec<u32>>,
    }

    impl Model {
        fn new() -> Self {
            Self {
                b: ProgramBuilder::new(400, Vec::new()),
                x: (0..400_i32).map(|i| (f64::from(i) * 1.7).sin()).collect(),
                alpha: Vec::new(),
            }
        }

        fn lse(&mut self, terms: &[u32]) -> u32 {
            let mut acc = terms[0];
            for &t in &terms[1..] {
                acc = self.b.bin(BinOp::LogAddExp, acc, t);
            }
            acc
        }

        /// Emission of state `j` at time `t`: a density that ends in a subtraction.
        fn emission(&mut self, seed: usize, t: usize, j: usize) -> u32 {
            #[allow(clippy::cast_precision_loss)]
            let y = self.b.constant((seed * 31 + t * 7) as f64 % 11.0 - 5.0);
            let (mu, scale) = (self.b.slot(j), self.b.slot(20 + j));
            let r = self.b.bin(BinOp::Sub, y, mu);
            let sq = self.b.un(UnOp::Square, r);
            self.b.bin(BinOp::Sub, scale, sq)
        }

        fn chain(
            &mut self,
            k: usize,
            steps: usize,
            seed: usize,
            form: EmissionPlacement,
            matrix: fn(usize) -> usize,
        ) -> u32 {
            let mut alpha: Vec<u32> = (0..k).map(|i| self.b.slot(40 + i + seed % 5)).collect();
            self.alpha = vec![alpha.clone()];
            for t in 0..steps {
                let emission: Vec<u32> = (0..k).map(|j| self.emission(seed, t, j)).collect();
                if form == EmissionPlacement::Before {
                    alpha = (0..k)
                        .map(|i| self.b.bin(BinOp::Add, emission[i], alpha[i]))
                        .collect();
                }
                let mut next = Vec::new();
                for (j, &e) in emission.iter().enumerate() {
                    let mut terms = Vec::new();
                    for (i, &from) in alpha.iter().enumerate() {
                        let a = self.b.slot(60 + (matrix(t) * k + i) * k + j);
                        let mut term = self.b.bin(BinOp::Add, from, a);
                        if form == EmissionPlacement::Inside {
                            term = self.b.bin(BinOp::Add, term, e);
                        }
                        terms.push(term);
                    }
                    let sum = self.lse(&terms);
                    next.push(match form {
                        EmissionPlacement::Outside => self.b.bin(BinOp::Add, e, sum),
                        _ => sum,
                    });
                }
                alpha = next;
                self.alpha.push(alpha.clone());
            }
            self.lse(&alpha)
        }

        /// Checks the fused program against the plain one; returns the bundles.
        fn check(&self, roots: &[u32], what: &str) -> Vec<usize> {
            let (_, want, want_grad) = run_program(self.b.lay_out(roots), roots, &self.x);
            let (program, got, grad) = run_program(self.b.clone().finish(roots), roots, &self.x);
            assert_close(&got, &want, what);
            assert_close(&grad, &want_grad, what);
            bundles(&program)
        }
    }

    #[test]
    fn every_way_to_write_the_recursion_is_fused() {
        for k in [2, 3, 5] {
            for (n, form) in [
                EmissionPlacement::Outside,
                EmissionPlacement::Inside,
                EmissionPlacement::Before,
            ]
            .into_iter()
            .enumerate()
            {
                for (m, matrix) in [|_| 0, |t| t, |t| t % 2].into_iter().enumerate() {
                    let mut model = Model::new();
                    let root = model.chain(k, 9, 1, form, matrix);
                    assert_eq!(
                        model.check(&[root], &format!("k={k} form={n} matrix={m}")),
                        [1]
                    );
                }
            }
        }
    }

    #[test]
    fn chains_of_unequal_length_run_side_by_side() {
        let mut model = Model::new();
        let roots: Vec<u32> = [12, 9, 14, 9, 30, 8, 10]
            .iter()
            .enumerate()
            .map(|(s, &steps)| model.chain(3, steps, s, EmissionPlacement::Outside, |_| 0))
            .collect();
        assert_eq!(model.check(&roots, "constant matrix"), [4, 2, 1]);
    }

    #[test]
    fn a_chain_that_feeds_another_runs_first() {
        let mut model = Model::new();
        let first = model.chain(2, 9, 0, EmissionPlacement::Outside, |_| 0);
        // The likelihood of one chain shifts the first weights of the next.
        let mut alpha: Vec<u32> = (0..2).map(|i| model.b.slot(45 + i)).collect();
        for t in 0..9 {
            alpha = (0..2)
                .map(|j| {
                    let e = model.emission(3, t, j);
                    let e = model.b.bin(BinOp::Mul, e, first);
                    let terms: Vec<u32> = (0..2)
                        .map(|i| {
                            let a = model.b.slot(60 + 2 * i + j);
                            model.b.bin(BinOp::Add, alpha[i], a)
                        })
                        .collect();
                    let sum = model.lse(&terms);
                    model.b.bin(BinOp::Add, e, sum)
                })
                .collect();
        }
        let second = model.lse(&alpha);
        assert_eq!(model.check(&[second], "in sequence"), [1, 1]);
    }

    #[test]
    fn forward_variables_with_other_uses_are_left_alone() {
        // The filtered likelihood of an earlier time is part of the density.
        let mut model = Model::new();
        let root = model.chain(3, 9, 1, EmissionPlacement::Outside, |_| 0);
        let early = model.alpha[5].clone();
        let early = model.lse(&early);
        assert_eq!(
            model.check(&[root, early], "two likelihoods"),
            [] as [usize; 0]
        );
        // One forward variable is.
        let alone = model.alpha[7][1];
        assert_eq!(
            model.check(&[root, alone], "one variable"),
            [] as [usize; 0]
        );
        // A mixture is no chain.
        let mut model = Model::new();
        let terms: Vec<u32> = (0..6).map(|i| model.emission(1, i, i)).collect();
        let (a, b) = (model.lse(&terms[..3]), model.lse(&terms[3..]));
        assert_eq!(model.check(&[a, b], "mixture"), [] as [usize; 0]);
    }

    #[test]
    fn fused_ir_matches_unfused_under_bad_conditioning() {
        let mut model = Model::new();
        let root = model.chain(3, 8, 2, EmissionPlacement::Outside, |_| 0);
        let plain = model.b.lay_out(&[root]);
        let fused = model.b.clone().finish(&[root]);
        assert_eq!(bundles(&fused.0), [1]);

        // Absorbing transition (-inf off-diagonal in row 0) matches unfused IR to machine precision.
        let mut x = model.x.clone();
        x[60 + 1] = f64::NEG_INFINITY;
        x[60 + 2] = f64::NEG_INFINITY;
        let (_, exact_val, exact_grad) = run_program(plain.clone(), &[root], &x);
        let (_, got_abs, grad_abs) = run_program(fused.clone(), &[root], &x);
        assert_close(&got_abs, &exact_val, "absorbing val");
        assert_close(&grad_abs, &exact_grad, "absorbing grad");

        // Severe -1e6 emission shift stays finite and matches within ulp(1e6) (~2e-10).
        for j in 0..3 {
            x[20 + j] -= 1e6;
        }
        let (_, want, want_grad) = run_program(plain.clone(), &[root], &x);
        let (_, got, grad) = run_program(fused.clone(), &[root], &x);
        assert_close(&got, &want, "absorbing + -1e6 shift val");
        assert!((got[0] - (exact_val[0] - 8.0e6)).abs() <= 1e-8);
        for (g, w) in grad.iter().zip(&want_grad) {
            assert!((g - w).abs() <= 1e-8 * (1.0 + w.abs()), "{g} vs {w}");
        }

        // NaN parameter propagates NaN identically in fused and unfused programs.
        let mut bad = model.x.clone();
        bad[0] = f64::NAN;
        let (_, want_nan, _) = run_program(plain, &[root], &bad);
        let (_, got_nan, _) = run_program(fused, &[root], &bad);
        assert!(want_nan[0].is_nan() && got_nan[0].is_nan());
    }
}

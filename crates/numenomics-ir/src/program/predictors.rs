//! Fuse sums that many rows share the shape of, the linear predictors of models with crossed group
//! effects, into [`SparseRows`] operations.
//!
//! A predictor is rewritten in two ways. Columns that together take few distinct values over the
//! rows (`age` with `education`, a state with its region and its covariates) are added up once per
//! *cell*, and the rows look up the sum. Then the rows are sorted by one such block, so that
//! stretches of rows read one value.
//!
//! Neither pays off always: sums can be shared with other parts of the program, and the operands of
//! what reads a predictor can lose their order. So every rewrite is laid out in full, and it is
//! kept only if [`Program::cost`] says that the whole program became cheaper.

use std::collections::{BTreeMap, HashMap};

use super::{Index, Op, Program, ProgramBuilder, node_id};
use crate::array_map::ArrayMap;
use crate::graph::{BinOp, TNode, UnOp};
use crate::sparse_rows::{MIN_STRETCH, SparseRows, cycles};

/// Fewest rows worth an operation of their own.
const MIN_ROWS: usize = 64;
/// Terms per row. Shorter sums gain little next to the time the attempt takes. Longer ones, such as
/// the states of a random walk written as partial sums, are better left as they are.
const TERMS: core::ops::RangeInclusive<usize> = 4..=32;
/// Most groups of rows that are tried; each try lays out the program again.
const MAX_GROUPS: usize = 8;
/// A rewrite has to bring the estimated cost below this share of the present one.
const MIN_GAIN: f64 = 0.95;
/// Most pairs of cells that are looked at to join two blocks.
const MAX_PAIRS: usize = 1 << 24;

/// Sums with equally many terms, none of which depends on another.
struct Predictors {
    ids: Vec<u32>,
    c: Vec<f64>,
    /// Node and coefficient of every row, by term.
    columns: Vec<(Vec<u32>, Vec<f64>)>,
}

/// Columns that are looked up together.
struct Block {
    columns: Vec<usize>,
    /// Cell of each row, numbered by first appearance.
    cell: Vec<u32>,
    cells: usize,
}

impl Program {
    /// Estimated cycles of one evaluation with its gradient, without the elementwise functions,
    /// which cost the same however their operands are arranged.
    fn cost(&self) -> f64 {
        let read = |a: &Index, n: usize| match a {
            Index::List(_) => cycles::INDEXED * n as f64,
            Index::Run(_) | Index::Same(_) => 0.0,
        };
        let batch = |b: &super::Batch| {
            let n = b.n;
            cycles::START
                + match &b.op {
                    Op::Un(_, a) | Op::Tanh(a) => cycles::VECTOR * n as f64 + read(a, n),
                    Op::Bin(_, a, b) => cycles::VECTOR * n as f64 + read(a, n) + read(b, n),
                    Op::Steps(s) => cycles::INDEXED * s.len() as f64,
                    Op::Map(map, a) => {
                        read(a, map.n_in())
                            + match &**map {
                                ArrayMap::SparseRows(rows) => rows.cost(),
                                _ => 0.0,
                            }
                    }
                    Op::Map2(map, a, b) => {
                        let (na, nb) = map.pair_lens().expect("Map2 has pair_lens");
                        read(a, na) + read(b, nb)
                    }
                    Op::CondBranchBatch { cols, n_lanes, .. } => {
                        cols.iter().map(|c| read(c, *n_lanes)).sum()
                    }
                    Op::SelectBatch {
                        lhs,
                        rhs,
                        then_v,
                        else_v,
                        ..
                    } => {
                        cycles::VECTOR * n as f64
                            + read(lhs, n)
                            + read(rhs, n)
                            + read(then_v, n)
                            + read(else_v, n)
                    }
                }
        };
        self.batches.iter().map(batch).sum()
    }
}

impl ProgramBuilder {
    /// [`Self::lay_out`], with linear predictors fused where that makes the program cheaper.
    pub(super) fn lay_out_fused(mut self, roots: &[u32]) -> (Program, Vec<u32>) {
        let mut best = self.lay_out(roots);
        let groups = self.predictors(roots);
        if groups.is_empty() {
            return best;
        }
        let mut cost = best.0.cost();
        let mut fused: HashMap<u32, u32> = HashMap::new();
        for group in &groups {
            let blocks = blocks(group);
            let mut kept = None;
            for sorted in [false, true] {
                let Some(outputs) = self.fuse(group, &blocks, sorted) else {
                    continue;
                };
                let mut replaced = fused.clone();
                replaced.extend(outputs);
                let (next, new_id) = self.substituted(roots, &replaced);
                let next_roots: Vec<u32> = roots.iter().map(|&r| new_id[r as usize]).collect();
                let (program, position) = next.lay_out(&next_roots);
                let next_cost = program.cost();
                if next_cost < MIN_GAIN * cost {
                    let at = |&id: &u32| position.get(id as usize).copied().unwrap_or(u32::MAX);
                    best = (program, new_id.iter().map(at).collect());
                    cost = next_cost;
                    kept = Some(replaced);
                }
            }
            fused = kept.unwrap_or(fused);
        }
        best
    }

    /// Sums that feed something other than a longer sum, largest group first.
    fn predictors(&self, roots: &[u32]) -> Vec<Predictors> {
        let nodes = &self.tape.nodes;
        // Operands of a sum, difference or multiple.
        let linear = |id: usize| match nodes[id] {
            TNode::Un(UnOp::Neg, _) | TNode::Bin(BinOp::Add | BinOp::Sub, ..) => true,
            TNode::Bin(BinOp::Mul, a, b) => {
                self.as_const(a).is_some() || self.as_const(b).is_some()
            }
            TNode::Bin(BinOp::Div, _, b) => self.as_const(b).is_some(),
            _ => false,
        };
        let (mut live, mut top) = (vec![false; nodes.len()], vec![false; nodes.len()]);
        let mut call_live = vec![false; self.calls.len()];
        for &r in roots {
            live[r as usize] = true;
            top[r as usize] = true;
        }
        for i in (0..nodes.len()).rev() {
            if live[i] {
                let inner = linear(i);
                match nodes[i] {
                    TNode::Un(_, a) => {
                        live[a as usize] = true;
                        top[a as usize] |= !inner;
                    }
                    TNode::Bin(_, a, b) => {
                        live[a as usize] = true;
                        top[a as usize] |= !inner;
                        live[b as usize] = true;
                        top[b as usize] |= !inner;
                    }
                    TNode::Slot(s) => {
                        if let Some(c) = self.call_index(s)
                            && !call_live[c]
                        {
                            call_live[c] = true;
                            for &a in &self.calls[c].args {
                                live[a as usize] = true;
                                top[a as usize] = true;
                            }
                        }
                    }
                    TNode::Const(_) | TNode::Hole => {}
                }
            }
        }
        // Upper bound on the terms of each node, and the number of candidates below it on a path:
        // candidates of equal rank do not depend on each other.
        let mut width = vec![1_usize; nodes.len()];
        let mut rank = vec![0_u32; nodes.len()];
        let mut call_rank: Vec<Option<u32>> = vec![None; self.calls.len()];
        let mut groups: BTreeMap<(u32, usize), Vec<(u32, super::Row)>> = BTreeMap::new();
        for i in 0..nodes.len() {
            if !live[i] {
                continue;
            }
            rank[i] = match nodes[i] {
                TNode::Un(_, a) => rank[a as usize],
                TNode::Bin(_, a, b) => rank[a as usize].max(rank[b as usize]),
                TNode::Slot(s) => match self.call_index(s) {
                    None => 0,
                    Some(c) => *call_rank[c].get_or_insert_with(|| {
                        self.calls[c]
                            .args
                            .iter()
                            .map(|&a| rank[a as usize])
                            .max()
                            .unwrap_or(0)
                    }),
                },
                TNode::Const(_) | TNode::Hole => 0,
            };
            if self.as_const(node_id(i)).is_some() {
                width[i] = 0;
            } else if linear(i) {
                width[i] = match nodes[i] {
                    TNode::Un(_, a) => width[a as usize],
                    TNode::Bin(_, a, b) => width[a as usize].saturating_add(width[b as usize]),
                    _ => 1,
                };
                if top[i] && TERMS.contains(&width[i]) {
                    let row = self.linearize(&[(node_id(i), 1.0)]);
                    if TERMS.contains(&row.terms.len()) {
                        let key = (rank[i], row.terms.len());
                        groups.entry(key).or_default().push((node_id(i), row));
                        rank[i] += 1;
                    }
                }
            }
        }
        let mut groups: Vec<_> = groups
            .into_values()
            .filter(|rows| rows.len() >= MIN_ROWS)
            .collect();
        groups.sort_by_key(|rows| core::cmp::Reverse(rows.len() * rows[0].1.terms.len()));
        groups.truncate(MAX_GROUPS);
        let by_column = |rows: Vec<(u32, super::Row)>| Predictors {
            ids: rows.iter().map(|r| r.0).collect(),
            c: rows.iter().map(|r| r.1.c).collect(),
            columns: (0..rows[0].1.terms.len())
                .map(|j| rows.iter().map(|r| r.1.terms[j]).unzip())
                .collect(),
        };
        groups.into_iter().map(by_column).collect()
    }

    /// Add the operations that compute `rows`, sorted by the block with the most cells whose
    /// stretches are long enough. Returns the replacement of each row, or `None` if there is no
    /// such block.
    fn fuse(
        &mut self,
        rows: &Predictors,
        blocks: &[Block],
        sorted: bool,
    ) -> Option<Vec<(u32, u32)>> {
        let n = rows.ids.len();
        let mut order: Vec<usize> = (0..n).collect();
        if sorted {
            let lead = blocks
                .iter()
                .filter(|b| b.cells > 1 && b.cells * MIN_STRETCH <= n)
                .max_by_key(|b| b.cells)?;
            order.sort_by_key(|&i| lead.cell[i]);
        }
        let mut columns: Vec<(Vec<u32>, Vec<f64>)> = Vec::new();
        for block in blocks {
            if let [j] = block.columns[..] {
                let (nodes, coefs) = &rows.columns[j];
                columns.push((nodes.clone(), coefs.clone()));
                continue;
            }
            let mut first = vec![usize::MAX; block.cells];
            for (i, &cell) in block.cell.iter().enumerate().rev() {
                first[cell as usize] = i;
            }
            let of_cells = |&j: &usize| {
                let (nodes, coefs) = &rows.columns[j];
                first.iter().map(|&i| (nodes[i], coefs[i])).unzip()
            };
            let table = block.columns.iter().map(of_cells).collect();
            let sums = self.sparse_rows(vec![0.0; block.cells], table);
            let nodes = block.cell.iter().map(|&cell| sums[cell as usize]);
            columns.push((nodes.collect(), vec![1.0; n]));
        }
        for (nodes, coefs) in &mut columns {
            *nodes = order.iter().map(|&i| nodes[i]).collect();
            *coefs = order.iter().map(|&i| coefs[i]).collect();
        }
        let c = order.iter().map(|&i| rows.c[i]).collect();
        let out = self.sparse_rows(c, columns);
        Some(order.iter().map(|&i| rows.ids[i]).zip(out).collect())
    }

    /// `c_i + sum_j k_ij node_ij` for columns of nodes and coefficients.
    fn sparse_rows(&mut self, c: Vec<f64>, mut columns: Vec<(Vec<u32>, Vec<f64>)>) -> Vec<u32> {
        let mut args: Vec<u32> = columns.iter().flat_map(|c| &c.0).copied().collect();
        args.sort_unstable();
        args.dedup();
        for id in columns.iter_mut().flat_map(|c| &mut c.0) {
            *id = node_id(args.partition_point(|a| a < id));
        }
        let rows = SparseRows::new(args.len(), c, columns);
        self.call(ArrayMap::SparseRows(Box::new(rows)), args)
    }
}

/// Partition the columns into blocks: start with one per column, and join the two that save most
/// as long as the look-up that is saved costs more than adding up the cells of the joint block.
fn blocks(rows: &Predictors) -> Vec<Block> {
    let n = rows.ids.len();
    let mut out: Vec<Block> = rows
        .columns
        .iter()
        .enumerate()
        .map(|(j, (nodes, coefs))| {
            let mut index: HashMap<(u32, u64), u32> = HashMap::new();
            let key = nodes.iter().zip(coefs).map(|(&id, k)| (id, k.to_bits()));
            let cell = key.map(|key| {
                let next = node_id(index.len());
                *index.entry(key).or_insert(next)
            });
            Block {
                columns: vec![j],
                cell: cell.collect(),
                cells: index.len(),
            }
        })
        .collect();
    // Adding up a table takes one indexed term per column and cell.
    let table = |columns: usize, cells: usize| {
        if columns == 1 {
            0.0
        } else {
            cycles::INDEXED * (columns * cells) as f64
        }
    };
    loop {
        let mut best: Option<(f64, usize, usize)> = None;
        for a in 0..out.len() {
            for b in a + 1..out.len() {
                let (x, y) = (&out[a], &out[b]);
                // A table with a cell for every other row is no shortcut.
                let most = n / 2;
                if x.cells.max(y.cells) > most || x.cells.saturating_mul(y.cells) > MAX_PAIRS {
                    continue;
                }
                let cells = joint_cells(x, y);
                let look_up = |b: &Block| {
                    if b.cells == 1 {
                        cycles::VECTOR
                    } else {
                        cycles::INDEXED
                    }
                };
                let gain = look_up(x).min(look_up(y)) * n as f64
                    + table(x.columns.len(), x.cells)
                    + table(y.columns.len(), y.cells)
                    - table(x.columns.len() + y.columns.len(), cells);
                if cells <= most && gain > best.map_or(0.0, |b| b.0) {
                    best = Some((gain, a, b));
                }
            }
        }
        let Some((_, a, b)) = best else {
            return out;
        };
        let y = out.remove(b);
        let x = &mut out[a];
        let mut index: HashMap<(u32, u32), u32> = HashMap::new();
        for (cell, &other) in x.cell.iter_mut().zip(&y.cell) {
            let next = node_id(index.len());
            *cell = *index.entry((*cell, other)).or_insert(next);
        }
        x.cells = index.len();
        x.columns.extend(y.columns);
    }
}

/// Number of pairs of cells that occur together.
fn joint_cells(x: &Block, y: &Block) -> usize {
    let mut seen = vec![0_u64; (x.cells * y.cells).div_ceil(64)];
    for (&a, &b) in x.cell.iter().zip(&y.cell) {
        let pair = a as usize * y.cells + b as usize;
        seen[pair / 64] |= 1 << (pair % 64);
    }
    seen.iter().map(|w| w.count_ones() as usize).sum()
}

#[cfg(test)]
mod tests {
    use super::super::ProgramScratch;
    use super::*;

    /// Pseudo-random level below `n`.
    fn level(i: usize, factor: usize, n: usize) -> usize {
        let mut h = (i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (factor as u64) << 40;
        h = (h ^ (h >> 31)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        usize::try_from((h ^ (h >> 29)) % n as u64).unwrap()
    }

    /// Values and the gradient of `sum_i w_i root_i` of a laid out program.
    fn run((p, position): &(Program, Vec<u32>), roots: &[u32], x: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let mut sc = ProgramScratch::default();
        p.forward(&mut sc, |slots| slots.copy_from_slice(x));
        let at = |&r: &u32| position[r as usize] as usize;
        let values = roots.iter().map(|r| sc.vals[at(r)]).collect();
        p.clear_adjoints(&mut sc);
        for (i, r) in roots.iter().enumerate() {
            sc.adj[at(r)] += 1.0 + (i % 5) as f64;
        }
        p.reverse(&mut sc);
        (values, sc.adj[..x.len()].to_vec())
    }

    fn fused(p: &Program) -> usize {
        let is = |b: &&super::super::Batch| matches!(&b.op, Op::Map(m, _) if matches!(**m, ArrayMap::SparseRows(_)));
        p.batches.iter().filter(is).count()
    }

    /// `n` rows of one intercept, a covariate and one effect per factor, some of them repeated or
    /// with an exact zero. The last level of each factor has no rows.
    fn crossed(
        n: usize,
        factors: &[usize],
        wrap: Option<UnOp>,
    ) -> (ProgramBuilder, Vec<u32>, usize) {
        let dim = 2 + factors.iter().map(|f| f + 1).sum::<usize>();
        let mut b = ProgramBuilder::new(dim, Vec::new());
        let mut roots = Vec::new();
        for i in 0..n {
            let covariate = if i % 3 == 0 { 0.0 } else { (i as f64).sin() };
            let (k, s) = (b.constant(covariate), b.slot(1));
            let term = b.bin(BinOp::Mul, k, s);
            let first = b.slot(0);
            let mut eta = b.bin(BinOp::Add, first, term);
            let mut offset = 2;
            for (f, &levels) in factors.iter().enumerate() {
                let effect = b.slot(offset + level(i, f, levels));
                let op = if f % 3 == 2 { BinOp::Sub } else { BinOp::Add };
                eta = b.bin(op, eta, effect);
                if i % 7 == 0 && f == 0 {
                    eta = b.bin(BinOp::Add, eta, effect);
                }
                offset += levels + 1;
            }
            roots.push(wrap.map_or(eta, |op| b.un(op, eta)));
        }
        (b, roots, dim)
    }

    #[test]
    fn fused_predictors_give_the_values_and_gradient_of_the_chain() {
        for (n, factors, expect) in [
            (3001, &[50, 6, 5, 5, 20][..], true),
            (1022, &[7, 300, 900], true),
            (2000, &[1, 40, 40, 3], true),
            // Too few rows.
            (1, &[3, 4, 5], false),
            (63, &[3, 4, 5], false),
        ] {
            for wrap in [Some(UnOp::Softplus), None] {
                let (b, roots, dim) = crossed(n, factors, wrap);
                let x: Vec<f64> = (0..dim).map(|i| (1.7 * i as f64).sin()).collect();
                let (plain, new) = (b.lay_out(&roots), b.clone().lay_out_fused(&roots));
                let what = format!("n = {n}, {factors:?}, {wrap:?}");
                assert_eq!(fused(&new.0) > 0, expect, "{what}");
                let ((v, g), (w, h)) = (run(&plain, &roots, &x), run(&new, &roots, &x));
                for (i, (a, b)) in v.iter().zip(&w).enumerate() {
                    assert!(
                        (a - b).abs() < 1e-13 * 10.0,
                        "{what}: value {i}, {a} vs {b}"
                    );
                }
                for (i, (a, b)) in g.iter().zip(&h).enumerate() {
                    assert!(
                        (a - b).abs() < 1e-12 * n as f64,
                        "{what}: d {i}, {a} vs {b}"
                    );
                }
                // A level without rows.
                assert_eq!(h[2 + factors[0]].to_bits(), 0.0_f64.to_bits(), "{what}");
            }
        }
    }

    #[test]
    fn a_non_finite_effect_reaches_the_rows_that_read_it() {
        let (b, roots, dim) = crossed(1000, &[30, 5, 6], Some(UnOp::Exp));
        let mut x = vec![0.1; dim];
        x[2 + 4] = f64::NAN;
        let new = b.clone().lay_out_fused(&roots);
        assert!(fused(&new.0) > 0);
        let (v, _) = run(&new, &roots, &x);
        for (i, v) in v.iter().enumerate() {
            assert_eq!(v.is_nan(), level(i, 0, 30) == 4, "row {i}");
        }
    }

    #[test]
    fn sums_that_are_shared_are_left_alone() {
        // Every partial sum is read by another operation, so all of them are needed anyway.
        let n = 400;
        let mut b = ProgramBuilder::new(n, Vec::new());
        let mut roots = Vec::new();
        for i in 0..n {
            let mut sum = b.slot(i);
            for f in 1..5 {
                let a = b.slot(level(i, f, n));
                sum = b.bin(BinOp::Add, sum, a);
                roots.push(b.un(UnOp::Exp, sum));
            }
        }
        assert_eq!(fused(&b.lay_out_fused(&roots).0), 0);
    }

    #[test]
    fn term_count_boundary_1_2_3_do_not_fuse_and_4_fuses() {
        let n = 256;
        let cards = [12usize, 10, 9, 8];
        for k in 1..=4 {
            let mut dim = 0;
            let mut offsets = Vec::with_capacity(k);
            for &c in &cards[..k] {
                offsets.push(dim);
                dim += c;
            }
            let mut b = ProgramBuilder::new(dim, Vec::new());
            let mut roots = Vec::with_capacity(n);
            for i in 0..n {
                let mut eta = b.slot(offsets[0] + level(i, 0, cards[0]));
                for f in 1..k {
                    let term = b.slot(offsets[f] + level(i, f, cards[f]));
                    eta = b.bin(BinOp::Add, eta, term);
                }
                roots.push(b.un(UnOp::Softplus, eta));
            }
            let plain = b.lay_out(&roots);
            let new = b.clone().lay_out_fused(&roots);
            assert_eq!(
                fused(&new.0) > 0,
                k >= 4,
                "k={k} should fuse iff k >= 4 (found {} SparseRows batches)",
                fused(&new.0)
            );

            let x: Vec<f64> = (0..dim).map(|i| 0.2 * (i as f64 * 1.1).sin()).collect();
            let ((v, g), (w, h)) = (run(&plain, &roots, &x), run(&new, &roots, &x));
            for (i, (a, b)) in v.iter().zip(&w).enumerate() {
                assert!((a - b).abs() < 1e-13, "k={k} row {i}: {a} vs {b}");
            }
            for (i, (a, b)) in g.iter().zip(&h).enumerate() {
                assert!((a - b).abs() < 1e-11, "k={k} grad {i}: {a} vs {b}");
            }
            if k == 4 {
                // Verify fused gradient against central finite differences.
                let eps = 1e-6;
                let loss = |pt: &[f64]| -> f64 {
                    let (vals, _) = run(&new, &roots, pt);
                    vals.iter()
                        .enumerate()
                        .map(|(i, &val)| (1.0 + (i % 5) as f64) * val)
                        .sum()
                };
                for p in 0..dim {
                    let mut xp = x.clone();
                    let mut xm = x.clone();
                    xp[p] += eps;
                    xm[p] -= eps;
                    let fd = (loss(&xp) - loss(&xm)) / (2.0 * eps);
                    assert!(
                        (h[p] - fd).abs() < 1e-6 * fd.abs().max(1.0),
                        "k=4 fd[{p}]: {} vs {fd}",
                        h[p]
                    );
                }
            }
        }
    }

    #[test]
    fn zero_negative_weights_duplicate_terms_and_inf_propagation() {
        let n = 300;
        let cards = [10usize, 8, 7, 6, 5];
        let dim: usize = 2 + cards.iter().sum::<usize>();
        let mut b = ProgramBuilder::new(dim, Vec::new());
        let mut roots = Vec::with_capacity(n);
        for i in 0..n {
            // Negative weight via Mul, Div by negative constant, Neg, Sub, duplicate term,
            // and exact cancellation (`t - t`) on every 5th row.
            let c0 = b.constant(-1.5 - 0.01 * i as f64);
            let s0 = b.slot(0);
            let mut eta = b.bin(BinOp::Mul, c0, s0);
            let neg_div = b.constant(-2.0);
            let s1 = b.slot(1);
            let div_term = b.bin(BinOp::Div, s1, neg_div);
            eta = b.bin(BinOp::Add, eta, div_term);

            let mut off = 2;
            for (f, &c) in cards.iter().enumerate() {
                let eff = b.slot(off + level(i, f, c));
                eta = match f % 3 {
                    0 => b.bin(BinOp::Add, eta, eff),
                    1 => b.bin(BinOp::Sub, eta, eff),
                    _ => {
                        let neg = b.un(UnOp::Neg, eff);
                        b.bin(BinOp::Add, eta, neg)
                    }
                };
                // Duplicate term on same row.
                if f == 0 {
                    eta = b.bin(BinOp::Add, eta, eff);
                }
                // Self-cancelling pair (`eff - eff`) on every 5th row.
                if f == 1 && i % 5 == 0 {
                    eta = b.bin(BinOp::Add, eta, eff);
                    eta = b.bin(BinOp::Sub, eta, eff);
                }
                off += c;
            }
            roots.push(b.un(UnOp::Softplus, eta));
        }
        let plain = b.lay_out(&roots);
        let new = b.clone().lay_out_fused(&roots);
        assert!(fused(&new.0) > 0);

        let x: Vec<f64> = (0..dim)
            .map(|i| 0.15 * ((i as f64) * 0.9 - 1.0).cos())
            .collect();
        let ((v, g), (w, h)) = (run(&plain, &roots, &x), run(&new, &roots, &x));
        for (i, (a, b)) in v.iter().zip(&w).enumerate() {
            assert!((a - b).abs() < 1e-12, "row {i}: {a} vs {b}");
        }
        for (i, (a, b)) in g.iter().zip(&h).enumerate() {
            assert!((a - b).abs() < 1e-11, "grad {i}: {a} vs {b}");
        }

        // +Inf on one level of factor 0 reaches only rows reading that level.
        let mut x_inf = x.clone();
        x_inf[2 + 3] = f64::INFINITY;
        let (v_inf, _) = run(&new, &roots, &x_inf);
        for (i, &val) in v_inf.iter().enumerate() {
            assert_eq!(val.is_infinite(), level(i, 0, cards[0]) == 3, "inf row {i}");
        }
    }

    #[test]
    fn large_n_sparse_predictor_matches_unfused_forward_and_vjp() {
        let (b, roots, dim) = crossed(8_000, &[50, 6, 5, 5, 20], Some(UnOp::Softplus));
        let x: Vec<f64> = (0..dim).map(|i| 0.1 * (1.3 * i as f64).sin()).collect();
        let plain = b.lay_out(&roots);
        let new = b.clone().lay_out_fused(&roots);
        assert!(fused(&new.0) > 0);
        let ((v, g), (w, h)) = (run(&plain, &roots, &x), run(&new, &roots, &x));
        for (i, (a, b)) in v.iter().zip(&w).enumerate() {
            assert!((a - b).abs() < 1e-12, "row {i}: {a} vs {b}");
        }
        for (i, (a, b)) in g.iter().zip(&h).enumerate() {
            assert!((a - b).abs() < 1e-10 * 8_000.0, "grad {i}: {a} vs {b}");
        }
    }
}

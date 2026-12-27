//! Signed permutations of the coordinates that leave a density unchanged, found from its gradients.
//!
//! Relabelling the hidden units of a neural network, or flipping the signs of the weights into and
//! out of a `tanh` unit, changes neither the function nor the prior density. Such a posterior
//! has `Π_l M_l! 2^{M_l}` copies of every solution (Wiese et al. 2023), so chains that agree on every
//! prediction can sit far apart, look like basins of their own, and spoil a metric that they
//! share. Knowing the symmetry, chains can be moved into one copy during warmup
//! ([`CoordinateSymmetry::align`]), and the draws spread over all copies afterwards
//! ([`CoordinateSymmetry::spread`]).
//!
//! # Search
//!
//! This is *individualization and refinement*, as in programs for graph automorphisms, with
//! gradients in place of adjacency. A point where coordinates that a symmetry may exchange are equal,
//! and those that it may negate are zero, is fixed by the symmetry, so the gradient there has the
//! same pattern. Coordinates whose gradients differ are therefore told apart, given values of their
//! own, and the step repeats until nothing splits. Then one coordinate is singled out, and so on
//! until all are distinct. Doing that twice with a different choice gives two orderings of the
//! coordinates, and a symmetry has to map one to the other.
//!
//! Nothing here is specific to networks, and the density is only evaluated. The search is a
//! heuristic that may miss symmetries, but it does not invent any: each candidate has to
//! reproduce the density and the gradient at random points.
//!
//! # Why a miss is harmless
//!
//! If `g` preserves the density, `g x` has the law of `x` for every `g` that is chosen without
//! regard to `x`. That holds for any set of verified symmetries, whether or not it is a group.
//!
//! The converse is not: a false symmetry would spoil the draws. Points near the origin cannot
//! expose one that fails only where the density is negligible there, hence the checks inside each
//! basin, and those of the draws at the end ([`CoordinateSymmetry::spread`]).
//!
//! # Why they have to form a group
//!
//! Chains are moved by products of symmetries, so the spread has to reach every product. If it
//! does, it makes up for any imbalance between copies, and for nothing else
//! (`spread_restores_iff`): the mass of basins that are no copies of each other has to be right
//! before. The symmetries found are therefore completed to the group they generate ([`complete`]).
//!
//! # What is proven
//!
//! `CoordinateSymmetry.lean` in `pudding` proves that the steps of the search commute with a
//! symmetry and determine it, that a random point exposes a false candidate, that spreading
//! draws keeps the posterior, and exactly when it restores it. The choice of a symmetry is the
//! integer rule [`symmetry_choice`], verified with `cargo anneal`. What remains is equality up to
//! rounding: the tolerances below are not proven.

use std::collections::{HashSet, VecDeque};
use std::rc::Rc;

use numenomics_algo::nuts::PooledChainState;
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_kernels::coordinate_symmetry::symmetry_choice;
use numenomics_kernels::v06_density_gate::{v06_audit_index, v06_audit_releases};

use crate::cascade::plan::Deadline;
use crate::sampling::{self, StreamTag};

/// Relative difference up to which two gradient entries count as equal.
const SAME: f64 = 1e-9;
/// Relative error allowed when a candidate is verified.
const VERIFIED: f64 = 1e-8;
/// Error allowed in a log density, however large that is. An additive constant means nothing, so
/// it must not buy tolerance: this bounds the error of the odds between a point and its image.
const MAX_ERROR_NATS: f64 = 1e-4;
/// Rounding error of a gradient entry relative to the largest entry.
const ROUNDING: f64 = 1e-12;
/// Probes around the origin at which a candidate has to reproduce density and gradient.
const N_VERIFY: usize = 3;
/// Above this many moves, products of two of them are not tried when chains are aligned.
const MAX_MOVES_WITH_PRODUCTS: usize = 48;
/// Moves tried at most when chains are aligned.
const MAX_MOVES: usize = 4_096;
/// Maximum total Schreier table cells (`sum_l |orbit_l| * d`) materialized in [`complete`].
/// Allows full groups up to `B_200` / `S_280` while aborting cleanly before multi-hundred-MB
/// allocations on `d ~ 1000` exchangeable plates.
const MAX_SCHREIER_CELLS: usize = 8_000_000;
/// Above this many generators of a subgroup, that many random elements stand in for them.
const MAX_CHECKED_GENERATORS: usize = 6;

/// `(g x)_i = ± x_{source_i}`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SignedPermutation {
    source: Vec<usize>,
    negative: Vec<bool>,
}

impl SignedPermutation {
    fn identity(d: usize) -> Self {
        Self {
            source: (0..d).collect(),
            negative: vec![false; d],
        }
    }

    /// Image of a point, or of a gradient: the map is orthogonal, so both move alike.
    pub fn apply(&self, x: &[f64]) -> Vec<f64> {
        self.source
            .iter()
            .zip(&self.negative)
            .map(|(&j, &neg)| if neg { -x[j] } else { x[j] })
            .collect()
    }

    /// Image of a vector of scales, which have no sign.
    pub(crate) fn permute(&self, x: &[f64]) -> Vec<f64> {
        self.source.iter().map(|&j| x[j]).collect()
    }

    /// `self ∘ first`.
    pub(crate) fn after(&self, first: &Self) -> Self {
        Self {
            source: self.source.iter().map(|&j| first.source[j]).collect(),
            negative: self
                .source
                .iter()
                .zip(&self.negative)
                .map(|(&j, &neg)| neg != first.negative[j])
                .collect(),
        }
    }

    pub(crate) fn inverse(&self) -> Self {
        let mut inv = Self::identity(self.source.len());
        for (i, (&j, &neg)) in self.source.iter().zip(&self.negative).enumerate() {
            inv.source[j] = i;
            inv.negative[j] = neg;
        }
        inv
    }

    /// Whether the coordinate `j` stays where it is, with its sign.
    fn fixes(&self, j: usize) -> bool {
        self.source[j] == j && !self.negative[j]
    }

    /// Coordinates that do not stay where they are.
    #[cfg(test)]
    fn support(&self) -> Vec<usize> {
        (0..self.source.len()).filter(|&j| !self.fixes(j)).collect()
    }
}

/// Sparse representation of a non-identity signed permutation: sorted `(i, source_i, neg_i)`
/// for every coordinate `i` that is not fixed (`source_i != i || neg_i`).
type SparseEntries = Vec<(usize, usize, bool)>;

fn sparse_entries(g: &SignedPermutation) -> SparseEntries {
    g.source
        .iter()
        .zip(&g.negative)
        .enumerate()
        .filter_map(|(i, (&s, &neg))| (s != i || neg).then_some((i, s, neg)))
        .collect()
}

/// Exact sparse representation of `c ∘ g ∘ c⁻¹` in `O(|supp(g)| log |supp(g)|)` time, using
/// `c_inv = c.inverse()`.
fn conjugate_sparse(entries: &[(usize, usize, bool)], c_inv: &SignedPermutation) -> SparseEntries {
    let mut out: SparseEntries = entries
        .iter()
        .map(|&(k, m, neg_g)| {
            let i = c_inv.source[k];
            let src = c_inv.source[m];
            let neg = c_inv.negative[k] ^ neg_g ^ c_inv.negative[m];
            (i, src, neg)
        })
        .collect();
    out.sort_unstable_by_key(|e| e.0);
    out
}

/// A symmetry to try when a point is aligned, stored sparsely on its support.
#[derive(Clone, Debug)]
struct Move {
    /// Non-fixed entries `(i, source_i, neg_i)` sorted by `i`.
    entries: SparseEntries,
    /// Number of levels, from the first, whose base point it keeps.
    keeps: usize,
}

impl Move {
    fn from_sparse(entries: SparseEntries, base_pos: &[usize], n_levels: usize) -> Self {
        let keeps = entries
            .iter()
            .map(|&(i, _, _)| base_pos[i])
            .min()
            .unwrap_or(n_levels);
        Self { entries, keeps }
    }

    /// By how much the overlap of `x` with `reference` grows.
    #[inline]
    fn gain(&self, x: &[f64], reference: &[f64]) -> f64 {
        self.entries
            .iter()
            .map(|&(i, src, neg)| {
                let v = x[src];
                (if neg { -v } else { v } - x[i]) * reference[i]
            })
            .sum()
    }

    /// Apply this move in-place to `x` using `scratch`.
    fn apply_in_place(&self, x: &mut [f64], scratch: &mut Vec<f64>) {
        scratch.clear();
        for &(_, src, neg) in &self.entries {
            let v = x[src];
            scratch.push(if neg { -v } else { v });
        }
        for (&(i, _, _), &val) in self.entries.iter().zip(scratch.iter()) {
            x[i] = val;
        }
    }

    /// Replace `total` with `self ∘ total` in-place using `scratch`.
    fn apply_after_in_place(
        &self,
        total: &mut SignedPermutation,
        scratch: &mut Vec<(usize, bool)>,
    ) {
        scratch.clear();
        for &(_, src, neg) in &self.entries {
            scratch.push((total.source[src], neg != total.negative[src]));
        }
        for (&(i, _, _), &(src, neg)) in self.entries.iter().zip(scratch.iter()) {
            total.source[i] = src;
            total.negative[i] = neg;
        }
    }

    #[cfg(test)]
    fn to_perm(&self, d: usize) -> SignedPermutation {
        let mut g = SignedPermutation::identity(d);
        for &(i, src, neg) in &self.entries {
            g.source[i] = src;
            g.negative[i] = neg;
        }
        g
    }
}

/// A coordinate and whether it is negated.
type Literal = (usize, bool);

/// A group of verified symmetries of a density, arranged so that every one of them is the product
/// of one choice per level (or none) in exactly one way.
#[derive(Clone, Debug)]
pub struct CoordinateSymmetry {
    /// The choices of a level move its base point, and keep those of the levels before.
    levels: Vec<Vec<SignedPermutation>>,
    /// Generating set of the group (`O(d)` elements), used for `O(d² · avg_deg)` Reynolds
    /// projection and orbit queries.
    generators: Vec<SignedPermutation>,
    /// What [`Self::align`] tries, sorted by `keeps` descending so `align_from(level, ..)` scans
    /// only a prefix slice.
    moves: Vec<Move>,
}

impl CoordinateSymmetry {
    /// Search the density behind `log_density_grad` for symmetries. `None` if there are none, which
    /// takes a handful of evaluations to see. Otherwise the search stops after about `40 d`.
    ///
    /// `basins` holds the centre and the scales of each basin known. Rounding hides a part of the
    /// density that is small where one looks, so candidates are verified inside each basin too.
    pub fn find(
        d: usize,
        basins: &[(&[f64], &[f64])],
        log_density_grad: impl FnMut(&[f64], &mut [f64]) -> f64,
        rng: &mut Substream,
    ) -> Option<Self> {
        Self::find_with_deadline(d, basins, log_density_grad, rng, None)
    }

    /// Wall-clock-bounded variant of [`Self::find`]. If `deadline` expires during search,
    /// Schreier-Sims completion, or move construction, aborts cleanly and returns `None` (trivial
    /// symmetry, preserving exact target invariance).
    pub fn find_with_deadline(
        d: usize,
        basins: &[(&[f64], &[f64])],
        log_density_grad: impl FnMut(&[f64], &mut [f64]) -> f64,
        rng: &mut Substream,
        deadline: Option<Deadline>,
    ) -> Option<Self> {
        if d == 0 || deadline.is_some_and(|dl| dl.passed()) {
            return None;
        }
        let mut search = Search {
            log_density_grad,
            basins,
            probes: Vec::new(),
            left: 400 + (40 + 2 * basins.len()) * d,
            grad: vec![0.0; d],
            deadline,
        };
        // Signs first. A kink at zero, as in a ReLU, hides them and with them the permutations,
        // which can still be found from a point without zeros.
        let found = match search.generators(vec![0; d], rng) {
            Some(found) if found.all_differ || !found.generators.is_empty() => found,
            _ if deadline.is_some_and(|dl| dl.passed()) => return None,
            _ => search.generators(vec![1; d], rng)?,
        };
        let Found {
            base, generators, ..
        } = found;
        if generators.is_empty() || deadline.is_some_and(|dl| dl.passed()) {
            return None;
        }
        Self::new_with_deadline(&base, generators, rng, deadline)
    }

    /// The group that `generators` generate. `None` if one of its elements keeps every point of
    /// `base` and yet is not the identity. The search has shown that no symmetry does, so then one
    /// of the generators is none.
    #[cfg(test)]
    fn new(
        base: &[usize],
        generators: Vec<SignedPermutation>,
        rng: &mut Substream,
    ) -> Option<Self> {
        Self::new_with_deadline(base, generators, rng, None)
    }

    fn new_with_deadline(
        base: &[usize],
        generators: Vec<SignedPermutation>,
        rng: &mut Substream,
        deadline: Option<Deadline>,
    ) -> Option<Self> {
        let (levels, generators) = complete(base, generators, rng, deadline)?;
        if deadline.is_some_and(|dl| dl.passed()) {
            return None;
        }
        let d = generators.first()?.source.len();
        let mut base_zip = base.iter().zip(&levels).filter(|(_, l)| !l.is_empty());
        let base: Vec<usize> = base_zip.by_ref().map(|(&b, _)| b).collect();
        let levels: Vec<_> = levels.into_iter().filter(|l| !l.is_empty()).collect();

        // Deduplicate non-identity generators (kept as O(d) generating set for Reynolds & orbits).
        let mut unique_gens: Vec<SignedPermutation> = Vec::with_capacity(generators.len());
        let mut seen_gens: HashSet<SparseEntries> = HashSet::new();
        for g in generators {
            let sp = sparse_entries(&g);
            if !sp.is_empty() && seen_gens.insert(sp) {
                unique_gens.push(g);
            }
        }
        if unique_gens.is_empty() {
            return None;
        }

        let n_levels = base.len();
        let mut base_pos = vec![n_levels; d];
        for (l, &b) in base.iter().enumerate() {
            base_pos[b] = l;
        }

        let total_level_elems: usize = levels.iter().map(Vec::len).sum();
        let mut seen: HashSet<SparseEntries> = HashSet::new();
        let mut raw_moves: Vec<SparseEntries> = Vec::new();
        let mut add_sparse = |sp: SparseEntries, raw_moves: &mut Vec<SparseEntries>| -> bool {
            if raw_moves.len() < MAX_MOVES && !sp.is_empty() && seen.insert(sp.clone()) {
                raw_moves.push(sp);
                true
            } else {
                false
            }
        };

        if total_level_elems * 2 <= MAX_MOVES_WITH_PRODUCTS {
            let mut perms: Vec<SignedPermutation> = Vec::new();
            for g in levels.iter().flatten() {
                if add_sparse(sparse_entries(g), &mut raw_moves) {
                    perms.push(g.clone());
                }
                let inv = g.inverse();
                if add_sparse(sparse_entries(&inv), &mut raw_moves) {
                    perms.push(inv);
                }
            }
            if raw_moves.len() <= MAX_MOVES_WITH_PRODUCTS {
                let singles = perms;
                for a in &singles {
                    for b in &singles {
                        add_sparse(sparse_entries(&a.after(b)), &mut raw_moves);
                    }
                }
            }
        } else {
            // Large groups: sparse conjugation BFS seeded with generators (smallest support first),
            // conjugating ONLY by generators whose support overlaps the move's support (disjoint
            // supports commute, so `c g c⁻¹ = g` is a no-op).
            let gen_invs: Vec<SignedPermutation> =
                unique_gens.iter().map(SignedPermutation::inverse).collect();
            let mut touched_by: Vec<Vec<usize>> = vec![Vec::new(); d];
            let mut gen_sparse: Vec<SparseEntries> = Vec::with_capacity(unique_gens.len());
            for (idx, g) in unique_gens.iter().enumerate() {
                let sp = sparse_entries(g);
                for &(k, _, _) in &sp {
                    touched_by[k].push(idx);
                }
                gen_sparse.push(sp);
            }
            // Seed with generators and their inverses, ordered by support size ascending so
            // single-coordinate sign flips and pairwise transpositions are explored first.
            let mut seeds: Vec<SparseEntries> = Vec::with_capacity(unique_gens.len() * 2);
            for (g_sp, inv) in gen_sparse.iter().zip(&gen_invs) {
                seeds.push(g_sp.clone());
                seeds.push(sparse_entries(inv));
            }
            seeds.sort_unstable_by_key(Vec::len);

            let mut queue: VecDeque<SparseEntries> = VecDeque::new();
            for sp in seeds {
                if add_sparse(sp.clone(), &mut raw_moves) {
                    queue.push_back(sp);
                }
            }
            let mut seen_conj_stamp = vec![0_u32; unique_gens.len()];
            let mut stamp = 0_u32;
            let mut steps = 0_usize;
            while let Some(sp) = queue.pop_front() {
                if raw_moves.len() >= MAX_MOVES {
                    break;
                }
                steps += 1;
                if steps.is_multiple_of(64) && deadline.is_some_and(|dl| dl.passed()) {
                    return None;
                }
                stamp = stamp.wrapping_add(1);
                if stamp == 0 {
                    seen_conj_stamp.fill(0);
                    stamp = 1;
                }
                for &(k, _, _) in &sp {
                    for &c_idx in &touched_by[k] {
                        if seen_conj_stamp[c_idx] == stamp {
                            continue;
                        }
                        seen_conj_stamp[c_idx] = stamp;
                        let conj = conjugate_sparse(&sp, &gen_invs[c_idx]);
                        if add_sparse(conj.clone(), &mut raw_moves) {
                            queue.push_back(conj);
                            if raw_moves.len() >= MAX_MOVES {
                                break;
                            }
                        }
                    }
                    if raw_moves.len() >= MAX_MOVES {
                        break;
                    }
                }
            }
        }

        let mut moves: Vec<Move> = raw_moves
            .into_iter()
            .map(|sp| Move::from_sparse(sp, &base_pos, n_levels))
            .collect();
        // Sort by `keeps` descending so `align_from(level, ..)` scans a contiguous prefix.
        moves.sort_unstable_by_key(|a| std::cmp::Reverse(a.keeps));
        Some(Self {
            levels,
            generators: unique_gens,
            moves,
        })
    }

    /// Log of the number of symmetries.
    #[allow(clippy::cast_precision_loss)]
    pub fn ln_order(&self) -> f64 {
        self.levels.iter().map(|l| (l.len() as f64).ln_1p()).sum()
    }

    /// Log of the number of separate copies of the basin around `at`, given a test for whether a
    /// symmetry leaves it in place.
    ///
    /// Those that do are counted level by level (`card_kept_eq`): each level contributes the
    /// choices that, followed by later ones, leave the basin in place. For each choice the test
    /// sees the product that brings `at` closest to itself. A choice that is missed makes the
    /// number of copies too large, never too small.
    #[allow(clippy::cast_precision_loss)]
    pub(crate) fn ln_copies(
        &self,
        at: &[f64],
        mut keeps: impl FnMut(&SignedPermutation) -> bool,
    ) -> f64 {
        let mut count = |level: usize, g: &SignedPermutation| {
            let back = self.align_from(level + 1, at, &g.inverse().apply(at));
            keeps(&back.map_or_else(|| g.clone(), |h| g.after(&h)))
        };
        self.levels
            .iter()
            .enumerate()
            .map(|(l, level)| {
                let kept = level.iter().filter(|g| count(l, g)).count();
                (level.len() as f64).ln_1p() - (kept as f64).ln_1p()
            })
            .sum()
    }

    /// The symmetry that brings `x` closest to `reference`, by local search. `None` if `x` is
    /// already as close as it gets. Closest means of largest overlap (`align_minimises_distance`).
    pub(crate) fn align(&self, x: &[f64], reference: &[f64]) -> Option<SignedPermutation> {
        self.align_from(0, x, reference)
    }

    /// [`Self::align`] with the symmetries that keep the base points of all levels before `level`.
    fn align_from(&self, level: usize, x: &[f64], reference: &[f64]) -> Option<SignedPermutation> {
        let end = self.moves.partition_point(|m| m.keeps >= level);
        let eligible = &self.moves[..end];
        if eligible.is_empty() {
            return None;
        }
        let least = 1e-9 * (sum_sq(x) * sum_sq(reference)).sqrt();
        let mut total: Option<SignedPermutation> = None;
        let mut at = x.to_vec();
        let mut val_scratch: Vec<f64> = Vec::new();
        let mut perm_scratch: Vec<(usize, bool)> = Vec::new();
        // Every step increases the overlap, so no symmetry is visited twice.
        loop {
            let mut best: Option<&Move> = None;
            let mut best_gain = least;
            for m in eligible {
                let gain = m.gain(&at, reference);
                if gain > best_gain {
                    best_gain = gain;
                    best = Some(m);
                }
            }
            let Some(best) = best else {
                return total;
            };
            best.apply_in_place(&mut at, &mut val_scratch);
            let acc = total.get_or_insert_with(|| SignedPermutation::identity(x.len()));
            best.apply_after_in_place(acc, &mut perm_scratch);
        }
    }

    /// `x` moved by a symmetry drawn uniformly: one choice per level (`sum_over_levels`).
    #[allow(clippy::cast_possible_truncation)]
    fn randomize(&self, x: &[f64], rng: &mut Substream) -> Vec<f64> {
        let mut out = x.to_vec();
        for level in self.levels.iter().rev() {
            let pick = symmetry_choice(rng.next_u32(), level.len() as u32 + 1);
            if let Some(g) = pick.checked_sub(1).and_then(|i| level.get(i as usize)) {
                out = g.apply(&out);
            }
        }
        out
    }

    /// Whether symmetries drawn uniformly keep the density of 64 of `draws`. To be asked in
    /// warmup, as a symmetry that the final draws refute costs a whole run.
    #[allow(clippy::cast_possible_truncation)]
    pub(crate) fn holds_at(
        &self,
        draws: &[&Vec<f64>],
        seed: u64,
        log_density: impl Fn(&[f64]) -> f64,
    ) -> bool {
        let n = draws.len() as u64;
        let checked: Vec<&Vec<f64>> = (0..n.min(64))
            .map(|k| draws[v06_audit_index(k, n.min(64), n) as usize])
            .collect();
        let mut rng = sampling::stream(seed, PhaseDomain::Pilot, 0, StreamTag::Coupled, 51_000);
        let moved: Vec<Vec<f64>> = (checked.iter())
            .map(|x| self.randomize(x, &mut rng))
            .collect();
        keeps_density(&checked, &moved.iter().collect::<Vec<_>>(), log_density)
    }

    /// Every element of the group, if there are at most `most`.
    pub fn elements(&self, most: usize) -> Option<Vec<SignedPermutation>> {
        #[allow(clippy::cast_precision_loss)]
        if self.ln_order() > (most as f64).ln() + 1e-9 {
            return None;
        }
        let d = self.generators.first()?.source.len();
        let mut all = vec![SignedPermutation::identity(d)];
        for level in self.levels.iter().rev() {
            let products = level.iter().flat_map(|t| all.iter().map(|g| t.after(g)));
            let products: Vec<_> = products.collect();
            all.extend(products);
        }
        Some(all)
    }

    /// Functions of a point that no symmetry changes: for each set of coordinates that the group
    /// moves into each other, the sum of squares, and the sum if no sign ever changes. Unlike the
    /// coordinates themselves, they show after [`Self::spread`] whether the chains had mixed.
    pub(crate) fn invariants(&self) -> Vec<Box<dyn Fn(&[f64]) -> f64>> {
        let mut invariants: Vec<Box<dyn Fn(&[f64]) -> f64>> = Vec::new();
        for (orbit, signs) in self.orbits() {
            if let Some(signs) = signs {
                let orbit = orbit.clone();
                invariants.push(Box::new(move |x| {
                    orbit.iter().zip(&signs).map(|(&j, s)| s * x[j]).sum()
                }));
            }
            if orbit.len() > 1 || self.generators.iter().any(|g| !g.fixes(orbit[0])) {
                invariants.push(Box::new(move |x| orbit.iter().map(|&j| x[j] * x[j]).sum()));
            }
        }
        invariants
    }

    /// Sets of coordinates that the group moves into each other, with the sign that each has
    /// relative to the first, or `None` if the group negates them in place.
    #[allow(clippy::type_complexity)]
    fn orbits(&self) -> Vec<(Vec<usize>, Option<Vec<f64>>)> {
        let d = self.generators.first().map_or(0, |g| g.source.len());
        if d == 0 {
            return Vec::new();
        }
        let inverses: Vec<SignedPermutation> = self
            .generators
            .iter()
            .map(SignedPermutation::inverse)
            .collect();
        let mut touched_by: Vec<Vec<usize>> = vec![Vec::new(); d];
        for (idx, inv) in inverses.iter().enumerate() {
            for j in 0..d {
                if inv.source[j] != j || inv.negative[j] {
                    touched_by[j].push(idx);
                }
            }
        }
        let mut seen = vec![false; d];
        let mut orbits = Vec::new();
        let mut queue: Vec<Literal> = Vec::new();
        let mut visited = vec![false; 2 * d];
        for j in 0..d {
            if seen[j] {
                continue;
            }
            queue.clear();
            let start = (j, false);
            visited[2 * j] = true;
            queue.push(start);
            let mut head = 0_usize;
            while head < queue.len() {
                let (cur, neg) = queue[head];
                head += 1;
                for &g_idx in &touched_by[cur] {
                    let inv = &inverses[g_idx];
                    let nxt = inv.source[cur];
                    let nneg = neg ^ inv.negative[cur];
                    let slot = 2 * nxt + usize::from(nneg);
                    if !visited[slot] {
                        visited[slot] = true;
                        queue.push((nxt, nneg));
                    }
                }
            }
            let mut signs: Vec<(usize, f64)> = Vec::with_capacity(queue.len());
            let mut flips = false;
            for &(i, negated) in &queue {
                visited[2 * i + usize::from(negated)] = false;
                flips |= core::mem::replace(&mut seen[i], true);
                signs.push((i, if negated { -1.0 } else { 1.0 }));
            }
            signs.sort_by_key(|s| s.0);
            signs.dedup_by_key(|s| s.0);
            let (orbit, signs) = signs.into_iter().unzip();
            orbits.push((orbit, (!flips).then_some(signs)));
        }
        orbits
    }

    /// Move each draw by a symmetry of its own, drawn uniformly. Returns whether that was done: a
    /// sample of the draws has to keep its density.
    ///
    /// The choice does not depend on the draw, so draws from the posterior stay such
    /// (`randomize_law`), and draws that cover only some of the copies, or too much of one, now
    /// cover all alike (`spread_restores_iff`).
    #[allow(clippy::cast_possible_truncation)]
    pub(crate) fn spread(
        &self,
        chains: &mut [Vec<Vec<f64>>],
        seed: u64,
        log_density: impl Fn(&[f64]) -> f64,
    ) -> bool {
        // A symmetry that fails for a share of 2% of the draws passes with probability 0.6%.
        const N_CHECKS: u64 = 256;
        let spread: Vec<Vec<Vec<f64>>> = chains
            .iter()
            .enumerate()
            .map(|(k, chain)| {
                let phase = PhaseDomain::Resampling;
                let mut rng = sampling::stream(seed, phase, k as u64, StreamTag::Resample, 0);
                chain.iter().map(|x| self.randomize(x, &mut rng)).collect()
            })
            .collect();
        let (before, after): (Vec<_>, Vec<_>) = (chains.iter().flatten())
            .zip(spread.iter().flatten())
            .unzip();
        let n = before.len() as u64;
        let (before, after): (Vec<_>, Vec<_>) = (0..n.min(N_CHECKS))
            .map(|k| v06_audit_index(k, n.min(N_CHECKS), n) as usize)
            .map(|i| (before[i], after[i]))
            .unzip();
        let released = keeps_density(&before, &after, log_density);
        if released {
            for (chain, spread) in chains.iter_mut().zip(spread) {
                *chain = spread;
            }
        }
        released
    }

    /// Whether any chain's warmup history crosses between distinct symmetry copies.
    ///
    /// Separated symmetric modes (e.g. a bimodal mixture with high barriers) keep every chain
    /// inside a single copy so this returns `false`, preserving per-copy metric adaptation.
    /// Connected symmetric posteriors (such as `tanh` BNNs linked through zero-weight saddles)
    /// cross between copies during warmup, returning `true`.
    pub(crate) fn has_copy_crossing(&self, states: &[PooledChainState]) -> bool {
        let chains: Vec<&[Vec<f64>]> = states.iter().map(|s| s.adapter_histories().0).collect();
        self.has_copy_crossing_chains(&chains)
    }

    /// Chain-slice variant of [`Self::has_copy_crossing`].
    pub fn has_copy_crossing_chains(&self, chains: &[&[Vec<f64>]]) -> bool {
        const MAX_SAMPLES_PER_CHAIN: usize = 64;
        const MIN_CROSSING_SAMPLES: usize = 2;

        for &chain in chains {
            if chain.len() < 4 {
                continue;
            }
            let sample_count = chain.len().min(MAX_SAMPLES_PER_CHAIN);
            let samples: Vec<&Vec<f64>> = if chain.len() <= sample_count {
                chain.iter().collect()
            } else {
                (0..sample_count)
                    .map(|k| &chain[(k * chain.len()) / sample_count])
                    .collect()
            };
            // Anchor on the largest-norm draw in the chain so the reference sits firmly inside
            // one copy rather than on a zero-weight saddle.
            let Some(&reference) = samples
                .iter()
                .max_by(|a, b| sum_sq(a).total_cmp(&sum_sq(b)))
            else {
                continue;
            };
            if !(sum_sq(reference) > 0.0) {
                continue;
            }
            let mut non_identity = 0_usize;
            for &x in &samples {
                if self.align(x, reference).is_some() {
                    non_identity += 1;
                    if non_identity >= MIN_CROSSING_SAMPLES {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Exact Reynolds projection of a `d × d` row-major symmetric matrix onto the `G`-invariant
    /// subspace: `M_G = (1 / |G|) Σ_{g ∈ G} g M gᵀ`.
    ///
    /// Runs in `O(d² · avg_deg)` via generator-BFS orbit traversal on signed index pairs
    /// `(i, j, ±1)` without enumerating `|G|` or flattening the `O(d²)` Schreier-Sims levels
    /// (proven equivalent to the exact Reynolds average in `CoordinateSymmetry.lean`:
    /// `reynolds_signed_pair_orbit_avg` / `reynolds_signed_pair_zero_of_flip`). Because `M_G` is a
    /// convex combination of orthogonal congruences `g M gᵀ`, if `M` is strictly SPD then `M_G` is
    /// strictly SPD with `λ_min(M) ≤ λ_min(M_G) ≤ λ_max(M_G) ≤ λ_max(M)` and `g M_G gᵀ = M_G` for
    /// every `g ∈ G`.
    #[allow(clippy::cast_precision_loss)]
    pub fn symmetrize_spd(&self, mat: &mut [f64], d: usize) {
        if d == 0 || mat.len() < d * d {
            return;
        }
        // Symmetrize input first to remove any floating-point asymmetry.
        for i in 0..d {
            for j in (i + 1)..d {
                let avg = 0.5 * (mat[i * d + j] + mat[j * d + i]);
                mat[i * d + j] = avg;
                mat[j * d + i] = avg;
            }
        }
        if self.generators.is_empty() || self.generators[0].source.len() != d {
            return;
        }
        let inverses: Vec<SignedPermutation> = self
            .generators
            .iter()
            .map(SignedPermutation::inverse)
            .collect();
        // Only generators that move `a` or `b` can move `(a, b, neg)`; all others act as identity.
        let mut touched_by: Vec<Vec<usize>> = vec![Vec::new(); d];
        for (idx, inv) in inverses.iter().enumerate() {
            for c in 0..d {
                if inv.source[c] != c || inv.negative[c] {
                    touched_by[c].push(idx);
                }
            }
        }

        // Bit 0 (1): pair visited with sign +1; Bit 1 (2): pair visited with sign -1.
        let mut state = vec![0_u8; d * d];
        let mut queue: Vec<(usize, usize, bool)> = Vec::new();
        let mut orbit_pairs: Vec<(usize, usize, bool)> = Vec::new();

        for i in 0..d {
            for j in 0..d {
                let start_idx = i * d + j;
                if state[start_idx] != 0 {
                    continue;
                }
                queue.clear();
                orbit_pairs.clear();
                state[start_idx] = 1;
                queue.push((i, j, false));
                orbit_pairs.push((i, j, false));
                let mut flips = false;
                let mut head = 0_usize;

                while head < queue.len() {
                    let (a, b, neg) = queue[head];
                    head += 1;
                    let mut visit_gen = |inv: &SignedPermutation| {
                        let na = inv.source[a];
                        let nb = inv.source[b];
                        let nneg = neg ^ inv.negative[a] ^ inv.negative[b];
                        let bit = if nneg { 2_u8 } else { 1_u8 };
                        let idx = na * d + nb;
                        if (state[idx] & bit) == 0 {
                            if state[idx] == 0 {
                                orbit_pairs.push((na, nb, nneg));
                            } else {
                                flips = true;
                            }
                            state[idx] |= bit;
                            queue.push((na, nb, nneg));
                        }
                    };
                    for &g_idx in &touched_by[a] {
                        visit_gen(&inverses[g_idx]);
                    }
                    if b != a {
                        for &g_idx in &touched_by[b] {
                            visit_gen(&inverses[g_idx]);
                        }
                    }
                }

                if flips {
                    for &(a, b, _) in &orbit_pairs {
                        mat[a * d + b] = 0.0;
                    }
                } else {
                    let sum: f64 = orbit_pairs
                        .iter()
                        .map(|&(a, b, neg)| {
                            let v = mat[a * d + b];
                            if neg { -v } else { v }
                        })
                        .sum();
                    let avg = sum / (orbit_pairs.len() as f64);
                    for &(a, b, neg) in &orbit_pairs {
                        mat[a * d + b] = if neg { -avg } else { avg };
                    }
                }
            }
        }
    }

    /// Exact Reynolds projection of a diagonal inverse-mass vector onto the `G`-invariant
    /// subspace: averages `diag[j]` over each coordinate orbit.
    #[allow(clippy::cast_precision_loss)]
    pub(crate) fn symmetrize_diag(&self, diag: &mut [f64]) {
        let d = diag.len();
        if d == 0 {
            return;
        }
        for (orbit, _) in self.orbits() {
            if orbit.is_empty() || orbit.iter().any(|&j| j >= d) {
                continue;
            }
            let avg = orbit.iter().map(|&j| diag[j]).sum::<f64>() / (orbit.len() as f64);
            for j in orbit {
                diag[j] = avg;
            }
        }
    }
}

fn sum_sq(x: &[f64]) -> f64 {
    x.iter().map(|v| v * v).sum()
}

/// Class of each coordinate. Coordinates of one class have the same absolute value and are told
/// apart by its sign; class zero holds those that a symmetry may negate in place.
type Classes = Vec<i64>;

/// What one refinement saw, to compare two of them: size and gradient of each class, per step.
type Trace = Vec<(usize, f64)>;

/// Coordinates that no symmetry but the identity keeps, sign included, and the symmetries found.
#[derive(Default)]
struct Found {
    /// All coordinates look different, so there is no symmetry of any kind.
    all_differ: bool,
    base: Vec<usize>,
    generators: Vec<SignedPermutation>,
}

/// A point with its log density and gradient.
type Probe = (Vec<f64>, f64, Vec<f64>);

struct Search<'a, F> {
    log_density_grad: F,
    /// Centre and scales of each basin known.
    basins: &'a [(&'a [f64], &'a [f64])],
    /// Where candidates are verified. Drawn when the first one is.
    probes: Vec<Probe>,
    /// Evaluations left.
    left: usize,
    grad: Vec<f64>,
    deadline: Option<Deadline>,
}

/// Coordinates sorted by what singling them out does.
struct Kinds {
    /// Kind by coordinate, `usize::MAX` if it was resolved already.
    of: Vec<usize>,
    /// Number of coordinates by kind.
    size: Vec<usize>,
    /// By kind, whether it tells other coordinates apart.
    splits: Vec<bool>,
}

/// The coordinates singled out in turn, and what was seen.
struct Path {
    base: Vec<usize>,
    /// Classes before each choice.
    before: Vec<Classes>,
    traces: Vec<Trace>,
    /// Kinds of coordinates known at each choice.
    kinds: Vec<Rc<Kinds>>,
    /// Classes after the last choice: all distinct.
    leaf: Classes,
}

impl<F: FnMut(&[f64], &mut [f64]) -> f64> Search<'_, F> {
    /// Density at `x`, with its gradient in `self.grad`. `None` if out of evaluations, past
    /// deadline, or out of range.
    fn evaluate(&mut self, x: &[f64]) -> Option<f64> {
        if self.deadline.is_some_and(|dl| dl.passed()) {
            return None;
        }
        self.left = self.left.checked_sub(1)?;
        let lp = (self.log_density_grad)(x, &mut self.grad);
        (lp.is_finite() && self.grad.iter().all(|g| g.is_finite())).then_some(lp)
    }

    /// Split classes by the gradient until nothing changes.
    fn refine(&mut self, classes: &mut Classes) -> Option<Trace> {
        let mut trace = Trace::new();
        let mut distinct = count_classes(classes);
        loop {
            let x: Vec<f64> = classes.iter().map(|&c| value(c)).collect();
            self.evaluate(&x)?;
            let top = self.grad.iter().fold(1.0_f64, |m, g| m.max(g.abs()));
            let same = SAME * top;
            // Old class, gradient of the positive sign, coordinate, sign.
            let mut keys: Vec<(i64, f64, usize, i64)> = classes
                .iter()
                .zip(&self.grad)
                .enumerate()
                .map(|(i, (&c, &g))| {
                    let sign = if c != 0 {
                        c.signum()
                    } else if g < 0.0 {
                        -1
                    } else {
                        1
                    };
                    #[allow(clippy::cast_precision_loss)]
                    (c.abs(), g * sign as f64, i, sign)
                })
                .collect();
            keys.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
            let (mut id, mut last) = (0_i64, None::<(i64, f64)>);
            for &(old, g, i, sign) in &keys {
                if old == 0 && g <= same {
                    classes[i] = 0;
                    continue;
                }
                match last {
                    Some((o, h)) if o == old && g - h <= same => {
                        if let Some(t) = trace.last_mut() {
                            t.0 += 1;
                        }
                    }
                    _ => {
                        id += 1;
                        trace.push((1, g));
                    }
                }
                last = Some((old, g));
                classes[i] = sign * id;
            }
            // Separates the steps, and the coordinates that remain at zero have to match too.
            trace.push((classes.iter().filter(|c| **c == 0).count(), top));
            let now = count_classes(classes);
            if now == distinct {
                return Some(trace);
            }
            distinct = now;
        }
    }

    /// Single out one signed coordinate and refine.
    fn single_out(&mut self, classes: &mut Classes, (j, negated): Literal) -> Option<Trace> {
        let fresh = classes.iter().map(|c| c.abs()).max().unwrap_or(0) + 1;
        classes[j] = if negated { -fresh } else { fresh };
        self.refine(classes)
    }

    /// Symmetries that generate all others, as far as they are found. `None` if out of evaluations or
    /// range.
    fn generators(&mut self, start: Classes, rng: &mut Substream) -> Option<Found> {
        let mut root = start;
        self.refine(&mut root)?;
        if unresolved(&root).is_empty() {
            return Some(Found {
                all_differ: true,
                ..Found::default()
            });
        }
        let d = root.len();
        let mut generators: Vec<SignedPermutation> = Vec::new();
        let mut gen_invs: Vec<SignedPermutation> = Vec::new();
        let mut touched_by: Vec<Vec<usize>> = vec![Vec::new(); d];
        let Some(path) = self.descend(&root) else {
            return (!self.deadline.is_some_and(|dl| dl.passed())).then(Found::default);
        };

        // From the last choice up, so that what is known about later ones spares tests.
        let mut in_orbit = vec![false; 2 * d];
        let mut queue: Vec<Literal> = Vec::new();
        for level in (0..path.base.len()).rev() {
            if self.deadline.is_some_and(|dl| dl.passed()) {
                return None;
            }
            let base = path.base[level];
            let before = &path.before[level];
            let kinds = &path.kinds[level].of;
            fill_orbit_literals(
                (base, false),
                &gen_invs,
                &touched_by,
                &mut in_orbit,
                &mut queue,
            );
            let candidates: Vec<Literal> = (0..d)
                .filter(|&j| kinds[j] == kinds[base])
                .flat_map(|j| [(j, false), (j, true)])
                .filter(|&(j, neg)| (if neg { -before[j] } else { before[j] }) == before[base])
                .collect();
            for literal in candidates {
                if in_orbit[2 * literal.0 + usize::from(literal.1)] {
                    continue;
                }
                if self.deadline.is_some_and(|dl| dl.passed()) {
                    return None;
                }
                if self.left == 0 {
                    break;
                }
                if let Some(g) = self.symmetry_to(&path, level, literal, rng) {
                    let g_idx = generators.len();
                    let inv = g.inverse();
                    for j in 0..d {
                        if inv.source[j] != j || inv.negative[j] {
                            touched_by[j].push(g_idx);
                        }
                    }
                    generators.push(g);
                    gen_invs.push(inv);
                    fill_orbit_literals(
                        (base, false),
                        &gen_invs,
                        &touched_by,
                        &mut in_orbit,
                        &mut queue,
                    );
                }
            }
        }
        Some(Found {
            all_differ: false,
            base: path.base,
            generators,
        })
    }

    /// Kind of every unresolved coordinate: two are of one kind if singling out either looks the same.
    fn kinds(&mut self, classes: &Classes) -> Option<Kinds> {
        let before = count_classes(classes).0;
        let mut seen: Vec<Trace> = Vec::new();
        let mut kinds = Kinds {
            of: vec![usize::MAX; classes.len()],
            size: Vec::new(),
            splits: Vec::new(),
        };
        for j in unresolved(classes) {
            let mut probe = classes.clone();
            let trace = self.single_out(&mut probe, (j, false))?;
            let kind = seen.iter().position(|t| same_trace(t, &trace));
            let kind = kind.unwrap_or_else(|| {
                seen.push(trace);
                kinds.size.push(0);
                kinds.splits.push(count_classes(&probe).0 > before + 1);
                seen.len() - 1
            });
            kinds.size[kind] += 1;
            kinds.of[j] = kind;
        }
        Some(kinds)
    }

    /// Single out coordinates until all are distinct. Those that tell others apart come first, and
    /// of these the rarest kind. In a deep network the weights of a layer do nothing until the
    /// layers above are resolved, so the kinds are taken anew once the known ones do nothing.
    fn descend(&mut self, root: &Classes) -> Option<Path> {
        let mut path = Path {
            base: Vec::new(),
            before: Vec::new(),
            traces: Vec::new(),
            kinds: Vec::new(),
            leaf: root.clone(),
        };
        let mut kinds = Rc::new(self.kinds(root)?);
        let mut fresh = true;
        loop {
            let left = unresolved(&path.leaf);
            let Some(&next) = left
                .iter()
                .min_by_key(|&&j| (!kinds.splits[kinds.of[j]], kinds.size[kinds.of[j]], j))
            else {
                return Some(path);
            };
            if !fresh && !kinds.splits[kinds.of[next]] {
                kinds = Rc::new(self.kinds(&path.leaf)?);
                fresh = true;
                continue;
            }
            path.base.push(next);
            path.before.push(path.leaf.clone());
            path.kinds.push(Rc::clone(&kinds));
            let trace = self.single_out(&mut path.leaf, (next, false))?;
            path.traces.push(trace);
            // Where nothing splits, nothing new can be learnt from asking again.
            fresh = !kinds.splits[kinds.of[next]];
        }
    }

    /// A verified symmetry that keeps the choices before `level` in place and maps the one at `level`
    /// to `literal`.
    fn symmetry_to(
        &mut self,
        path: &Path,
        level: usize,
        literal: Literal,
        rng: &mut Substream,
    ) -> Option<SignedPermutation> {
        let mut classes = path.before[level].clone();
        let mut next = literal;
        for m in level..path.base.len() {
            if m > level {
                let (base, wanted) = (path.base[m], path.before[m][path.base[m]]);
                let kinds = &path.kinds[m].of;
                next = core::iter::once(base)
                    .chain((0..classes.len()).filter(|&j| kinds[j] == kinds[base]))
                    .flat_map(|j| [(j, false), (j, true)])
                    .find(|&(j, neg)| (if neg { -classes[j] } else { classes[j] }) == wanted)?;
            }
            let trace = self.single_out(&mut classes, next)?;
            if !same_trace(&trace, &path.traces[m]) {
                return None;
            }
        }
        // Class to signed coordinate. All classes are distinct and nonzero on both sides.
        let d = classes.len();
        let mut holder = vec![usize::MAX; d + 1];
        for (j, c) in classes.iter().enumerate() {
            *holder.get_mut(usize::try_from(c.abs()).ok()?)? = j;
        }
        let mut g = SignedPermutation::identity(d);
        let mut taken = vec![false; d];
        for (i, &c) in path.leaf.iter().enumerate() {
            let j = *holder.get(usize::try_from(c.abs()).ok()?)?;
            if c == 0 || j >= d || core::mem::replace(&mut taken[j], true) {
                return None;
            }
            g.source[j] = i;
            g.negative[j] = c.signum() != classes[j].signum();
        }
        self.verify(&g, rng)?.then_some(g)
    }

    /// Whether `g` keeps density and gradient at every probe. The probes are drawn once, without
    /// regard to any candidate.
    fn verify(&mut self, g: &SignedPermutation, rng: &mut Substream) -> Option<bool> {
        if self.probes.is_empty() {
            self.probes = self.draw_probes(rng)?;
        }
        for k in 0..self.probes.len() {
            let (image, lp, expected) = {
                let (x, lp, grad) = &self.probes[k];
                (g.apply(x), *lp, g.apply(grad))
            };
            let Some(moved) = self.evaluate(&image) else {
                return if self.left == 0 { None } else { Some(false) };
            };
            let rounding = ROUNDING * expected.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            let same_grad = expected
                .iter()
                .zip(&self.grad)
                .all(|(a, b)| (a - b).abs() <= VERIFIED * a.abs().max(1.0) + rounding);
            if !same_grad || !same_density(lp, moved) {
                return Some(false);
            }
        }
        Some(true)
    }

    /// A random point around the origin for each of [`N_VERIFY`] probes, and one in each basin, where
    /// the density is finite.
    fn draw_probes(&mut self, rng: &mut Substream) -> Option<Vec<Probe>> {
        const ATTEMPTS: usize = 20;
        let d = self.grad.len();
        let origin = (vec![0.0; d], vec![1.0; d]);
        let around_origin = core::iter::repeat_n((&origin.0[..], &origin.1[..]), N_VERIFY);
        let mut probes = Vec::new();
        for (centre, scale) in around_origin.chain(self.basins.iter().copied()) {
            let probe = (0..ATTEMPTS).find_map(|k| {
                // Closer to the centre with every failure.
                let shrink = 0.8_f64.powi(i32::try_from(k).unwrap_or(0));
                let around = centre.iter().zip(scale);
                let x: Vec<f64> = around
                    .map(|(m, s)| m + shrink * s * rng.normal_f64())
                    .collect();
                let lp = self.evaluate(&x)?;
                Some((x, lp, self.grad.clone()))
            });
            probes.push(probe?);
        }
        Some(probes)
    }
}

/// Whether each point has the density of its image.
fn keeps_density(
    points: &[&Vec<f64>],
    images: &[&Vec<f64>],
    log_density: impl Fn(&[f64]) -> f64,
) -> bool {
    let confirmed = (points.iter().zip(images))
        .filter(|(x, y)| same_density(log_density(x), log_density(y)))
        .count();
    v06_audit_releases(points.len() as u64, confirmed as u64) == 1
}

/// Whether two log densities agree up to rounding.
fn same_density(a: f64, b: f64) -> bool {
    let allowed = (VERIFIED * a.abs().max(1.0)).min(MAX_ERROR_NATS);
    a.is_finite() && b.is_finite() && (a - b).abs() <= allowed
}

/// Value of a class: between 0.35 and 1.25, different for every class, odd in its sign.
#[allow(clippy::cast_precision_loss)]
fn value(class: i64) -> f64 {
    const GOLDEN: f64 = 0.618_033_988_749_894_9;
    if class == 0 {
        return 0.0;
    }
    let size = 0.35 + 0.9 * (class.abs() as f64 * GOLDEN).fract();
    if class < 0 { -size } else { size }
}

/// Number of classes, with every coordinate that has left class zero counted as progress.
fn count_classes(classes: &Classes) -> (usize, usize) {
    let mut ids: Vec<i64> = classes.iter().map(|c| c.abs()).collect();
    let zeros = ids.iter().filter(|c| **c == 0).count();
    ids.sort_unstable();
    ids.dedup();
    (ids.len(), zeros)
}

/// Coordinates that are at zero or share their class.
fn unresolved(classes: &Classes) -> Vec<usize> {
    let mut size = vec![0_usize; classes.len() + 2];
    let index = |c: i64| usize::try_from(c.abs()).unwrap_or(0);
    for &c in classes {
        size[index(c)] += 1;
    }
    (0..classes.len())
        .filter(|&j| classes[j] == 0 || size[index(classes[j])] > 1)
        .collect()
}

fn same_trace(a: &Trace, b: &Trace) -> bool {
    let top = a.iter().chain(b).fold(1.0_f64, |m, t| m.max(t.1.abs()));
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.0 == y.0 && (x.1 - y.1).abs() <= 1e2 * SAME * top)
}

/// Mark every signed coordinate reachable from `start` under `gen_invs` in `in_orbit`
/// (size `2 * d`), without constructing group-element products.
fn fill_orbit_literals(
    start: Literal,
    gen_invs: &[SignedPermutation],
    touched_by: &[Vec<usize>],
    in_orbit: &mut [bool],
    queue: &mut Vec<Literal>,
) {
    in_orbit.fill(false);
    queue.clear();
    in_orbit[2 * start.0 + usize::from(start.1)] = true;
    queue.push(start);
    let mut head = 0_usize;
    while head < queue.len() {
        let (j, negated) = queue[head];
        head += 1;
        for &g_idx in &touched_by[j] {
            let inv = &gen_invs[g_idx];
            let nxt = inv.source[j];
            let nneg = negated != inv.negative[j];
            let slot = 2 * nxt + usize::from(nneg);
            if !in_orbit[slot] {
                in_orbit[slot] = true;
                queue.push((nxt, nneg));
            }
        }
    }
}

/// Every signed coordinate that products of `generators` map `start` to, each with one such product,
/// together with a `2 * d` lookup table and sparse inverse representations for `O(|supp|)` sifting.
/// `start` comes first. Returns `None` if `deadline` expires.
#[allow(clippy::type_complexity)]
fn orbit_of_indexed(
    start: Literal,
    generators: &[SignedPermutation],
    d: usize,
    deadline: Option<Deadline>,
) -> Option<(
    Vec<(Literal, SignedPermutation)>,
    Vec<u32>,
    Vec<SparseEntries>,
)> {
    let inverses: Vec<SignedPermutation> =
        generators.iter().map(SignedPermutation::inverse).collect();
    let mut touched_by: Vec<Vec<usize>> = vec![Vec::new(); d];
    for (idx, inv) in inverses.iter().enumerate() {
        for j in 0..d {
            if inv.source[j] != j || inv.negative[j] {
                touched_by[j].push(idx);
            }
        }
    }
    let mut orbit = vec![(start, SignedPermutation::identity(d))];
    let mut lookup = vec![u32::MAX; 2 * d];
    lookup[2 * start.0 + usize::from(start.1)] = 0;
    let mut inv_sparse = vec![Vec::new()];
    let mut at = 0_usize;
    while at < orbit.len() {
        if at.is_multiple_of(32) && deadline.is_some_and(|dl| dl.passed()) {
            return None;
        }
        let (j, negated) = orbit[at].0;
        for &g_idx in &touched_by[j] {
            let inv = &inverses[g_idx];
            let image = (inv.source[j], negated != inv.negative[j]);
            let slot = 2 * image.0 + usize::from(image.1);
            if lookup[slot] == u32::MAX {
                let product = generators[g_idx].after(&orbit[at].1);
                let prod_inv_sp = sparse_entries(&product.inverse());
                #[allow(clippy::cast_possible_truncation)]
                let idx = orbit.len() as u32;
                lookup[slot] = idx;
                orbit.push((image, product));
                inv_sparse.push(prod_inv_sp);
            }
        }
        at += 1;
    }
    Some((orbit, lookup, inv_sparse))
}

/// Reusable scratch buffers for zero-allocation Schreier-Sims sifting in [`reduce_fast`].
struct ReduceScratch {
    source: Vec<usize>,
    negative: Vec<bool>,
    pos: Vec<usize>,
    step_buf: Vec<(usize, bool)>,
}

impl ReduceScratch {
    fn new(d: usize) -> Self {
        Self {
            source: vec![0; d],
            negative: vec![false; d],
            pos: vec![0; d],
            step_buf: Vec::new(),
        }
    }

    /// Load `s ∘ t` into `self` and sift through `base[level..]`. Returns `Some(rest)` if the
    /// sifted residual is non-identity, `None` if it reduced completely to the identity.
    fn reduce_product(
        &mut self,
        s: &SignedPermutation,
        t: &SignedPermutation,
        lookups: &[Vec<u32>],
        inv_sparses: &[Vec<SparseEntries>],
        base: &[usize],
    ) -> Option<SignedPermutation> {
        let d = s.source.len();
        for i in 0..d {
            let si = s.source[i];
            let src = t.source[si];
            self.source[i] = src;
            self.negative[i] = s.negative[i] != t.negative[si];
            self.pos[src] = i;
        }
        for ((lookup, inv_sp_list), &b) in lookups.iter().zip(inv_sparses).zip(base) {
            if self.source[b] == b && !self.negative[b] {
                continue;
            }
            let img_coord = self.pos[b];
            let img_neg = self.negative[img_coord];
            let idx = lookup[2 * img_coord + usize::from(img_neg)];
            if idx == u32::MAX {
                break;
            }
            let sp = &inv_sp_list[idx as usize];
            self.step_buf.clear();
            for &(_, src, neg) in sp {
                self.step_buf
                    .push((self.source[src], neg != self.negative[src]));
            }
            for (&(i, _, _), &(src, neg)) in sp.iter().zip(self.step_buf.iter()) {
                self.source[i] = src;
                self.negative[i] = neg;
                self.pos[src] = i;
            }
        }
        let is_id = self
            .source
            .iter()
            .zip(&self.negative)
            .enumerate()
            .all(|(i, (&src, &neg))| src == i && !neg);
        if is_id {
            None
        } else {
            Some(SignedPermutation {
                source: self.source.clone(),
                negative: self.negative.clone(),
            })
        }
    }
}

/// The group that `generators` generate, by one level per point of `base`, and generators to which
/// those of every level are added. An element is the product of one choice per level (the choices
/// of a level lack the identity). `None` if an element other than the identity keeps all of `base`,
/// if `deadline` expires, or if the Schreier table exceeds [`MAX_SCHREIER_CELLS`].
///
/// This is the algorithm of Schreier and Sims. A level holds one element for each image of its base
/// point. If no generator of it leads out of the products of one choice per level, these are the
/// whole group (`closed_products_are_group`). Else the element that is missing keeps the base point,
/// and is added below. Subgroups with many generators are checked with a few random elements in
/// place of these, which may miss a gap. That costs coverage of some copies, and only if the
/// search missed a symmetry before.
#[allow(clippy::type_complexity)]
fn complete(
    base: &[usize],
    mut generators: Vec<SignedPermutation>,
    rng: &mut Substream,
    deadline: Option<Deadline>,
) -> Option<(Vec<Vec<SignedPermutation>>, Vec<SignedPermutation>)> {
    let d = generators.first()?.source.len();
    // The level of an element is the first whose base point it moves.
    let level_of = |g: &SignedPermutation| base.iter().position(|&b| !g.fixes(b));
    let mut orbits: Vec<Vec<(Literal, SignedPermutation)>> = vec![Vec::new(); base.len()];
    let mut lookups: Vec<Vec<u32>> = vec![Vec::new(); base.len()];
    let mut inv_sparses: Vec<Vec<SparseEntries>> = vec![Vec::new(); base.len()];
    let mut scratch = ReduceScratch::new(d);
    let mut total_cells = 0_usize;
    let mut level = base.len();
    'levels: while level > 0 {
        if deadline.is_some_and(|dl| dl.passed()) {
            return None;
        }
        level -= 1;
        let (mut here, mut below) = (Vec::new(), Vec::new());
        for g in &generators {
            match level_of(g)? {
                l if l == level => here.push(g.clone()),
                l if l > level => below.push(g.clone()),
                _ => {}
            }
        }
        let own = here.len();
        here.append(&mut below);
        let prev_cells = orbits[level].len().saturating_mul(d);
        let (orb, lkp, isp) = orbit_of_indexed((base[level], false), &here, d, deadline)?;
        let new_cells = orb.len().saturating_mul(d);
        total_cells = total_cells
            .saturating_sub(prev_cells)
            .saturating_add(new_cells);
        if total_cells > MAX_SCHREIER_CELLS {
            return None;
        }
        orbits[level] = orb;
        lookups[level] = lkp;
        inv_sparses[level] = isp;
        if own == 0 {
            // Nothing moves the base point, so there is nothing to add.
            continue;
        }
        if here.len() - own > MAX_CHECKED_GENERATORS {
            here.truncate(own);
            here.extend((0..MAX_CHECKED_GENERATORS).map(|_| {
                let mut g = SignedPermutation::identity(d);
                for orbit in orbits[level + 1..].iter().rev() {
                    #[allow(clippy::cast_possible_truncation)]
                    let pick = symmetry_choice(rng.next_u32(), orbit.len() as u32);
                    g = orbit[pick as usize].1.after(&g);
                }
                g
            }));
        }
        let mut checks = 0_usize;
        for s in &here {
            for (_, t) in &orbits[level] {
                checks += 1;
                if checks.is_multiple_of(64) && deadline.is_some_and(|dl| dl.passed()) {
                    return None;
                }
                if let Some(rest) = scratch.reduce_product(
                    s,
                    t,
                    &lookups[level..],
                    &inv_sparses[level..],
                    &base[level..],
                ) {
                    level = level_of(&rest)? + 1;
                    generators.push(rest);
                    continue 'levels;
                }
            }
        }
    }
    let levels = orbits
        .into_iter()
        .map(|orbit| orbit.into_iter().skip(1).map(|(_, g)| g).collect())
        .collect();
    Some((levels, generators))
}

#[cfg(test)]
mod tests {
    use super::*;
    use numenomics_core::rng::PhaseDomain;

    fn rng() -> Substream {
        Substream::new(7, PhaseDomain::Pilot, 0, 0)
    }

    /// Regression on `x -> f(x)` for a fully connected network with weights `N(0, 1)`, by finite
    /// differences of nothing: value and gradient are exact.
    struct Net {
        widths: Vec<usize>,
        relu: bool,
        data: Vec<(Vec<f64>, f64)>,
    }

    impl Net {
        fn new(widths: &[usize], relu: bool) -> Self {
            let mut r = rng();
            let data = (0..25)
                .map(|_| {
                    let x: Vec<f64> = (0..widths[0]).map(|_| r.normal_f64()).collect();
                    (x, r.normal_f64())
                })
                .collect();
            Self {
                widths: widths.to_vec(),
                relu,
                data,
            }
        }

        fn dim(&self) -> usize {
            self.widths.windows(2).map(|w| w[1] * (w[0] + 1)).sum()
        }

        fn grad(&self, u: &[f64], g: &mut [f64]) -> f64 {
            let mut lp = -0.5 * sum_sq(u);
            for (gi, ui) in g.iter_mut().zip(u) {
                *gi = -ui;
            }
            for (x, y) in &self.data {
                let mut acts = vec![x.clone()];
                let mut at = 0;
                let mut offsets = Vec::new();
                for (l, w) in self.widths.windows(2).enumerate() {
                    offsets.push(at);
                    let h = &acts[l];
                    let out: Vec<f64> = (0..w[1])
                        .map(|j| {
                            let row = &u[at + j * w[0]..at + (j + 1) * w[0]];
                            let e = u[at + w[1] * w[0] + j]
                                + row.iter().zip(h).map(|(a, b)| a * b).sum::<f64>();
                            match (l + 2 == self.widths.len(), self.relu) {
                                (true, _) => e,
                                (_, true) => e.max(0.0),
                                (_, false) => e.tanh(),
                            }
                        })
                        .collect();
                    acts.push(out);
                    at += w[1] * (w[0] + 1);
                }
                let r = y - acts[acts.len() - 1][0];
                lp -= 0.5 * r * r;
                let mut back = vec![r];
                for l in (0..offsets.len()).rev() {
                    let (n_in, n_out) = (self.widths[l], self.widths[l + 1]);
                    let mut below = vec![0.0; n_in];
                    for j in 0..n_out {
                        for k in 0..n_in {
                            g[offsets[l] + j * n_in + k] += back[j] * acts[l][k];
                            below[k] += back[j] * u[offsets[l] + j * n_in + k];
                        }
                        g[offsets[l] + n_out * n_in + j] += back[j];
                    }
                    for (b, a) in below.iter_mut().zip(&acts[l]) {
                        *b *= if self.relu {
                            f64::from(*a > 0.0)
                        } else {
                            1.0 - a * a
                        };
                    }
                    back = below;
                }
            }
            lp
        }

        fn find(&self) -> (Option<CoordinateSymmetry>, usize) {
            let mut evals = 0;
            let found = CoordinateSymmetry::find(
                self.dim(),
                &[],
                |x, g| {
                    evals += 1;
                    self.grad(x, g)
                },
                &mut rng(),
            );
            (found, evals)
        }
    }

    /// `Π M! 2^M`, without the signs for a ReLU.
    #[allow(clippy::cast_precision_loss)]
    fn ln_order(hidden: &[usize], signs: bool) -> f64 {
        hidden
            .iter()
            .flat_map(|&m| (1..=m).map(move |k| if signs { 2.0 * k as f64 } else { k as f64 }))
            .map(f64::ln)
            .sum()
    }

    #[test]
    fn finds_every_symmetry_of_a_tanh_network() {
        for (widths, max_evals) in [
            (&[1, 3, 1][..], 150),
            (&[12, 3, 1], 400),
            (&[2, 8, 1], 500),
            (&[3, 4, 5, 4, 1], 3000),
        ] {
            let net = Net::new(widths, false);
            let (found, evals) = net.find();
            let hidden = &widths[1..widths.len() - 1];
            let order = found.expect("symmetries").ln_order();
            assert!(
                (order - ln_order(hidden, true)).abs() < 1e-9,
                "{widths:?}: {order}"
            );
            assert!(evals <= max_evals, "{widths:?}: {evals} evaluations");
        }
    }

    #[test]
    fn finds_the_permutations_of_a_relu_network() {
        for widths in [&[2, 5, 1][..], &[2, 3, 4, 1]] {
            let (found, _) = Net::new(widths, true).find();
            let order = found.expect("symmetries").ln_order();
            let expected = ln_order(&widths[1..widths.len() - 1], false);
            assert!((order - expected).abs() < 1e-9, "{widths:?}: {order}");
        }
    }

    #[test]
    fn a_density_without_symmetry_costs_a_handful_of_evaluations() {
        let mut evals = 0;
        let found = CoordinateSymmetry::find(
            50,
            &[],
            |x, g| {
                evals += 1;
                let mut lp = 0.0;
                for (i, (gi, xi)) in g.iter_mut().zip(x).enumerate() {
                    #[allow(clippy::cast_precision_loss)]
                    let m = 1.0 + i as f64;
                    lp -= 0.5 * (xi - m) * (xi - m);
                    *gi = m - xi;
                }
                lp
            },
            &mut rng(),
        );
        assert!(found.is_none());
        assert!(evals <= 3, "{evals}");
    }

    /// Exchangeable in all but one data point: a symmetry of the gradient at special points only.
    #[test]
    fn a_near_symmetry_is_rejected() {
        let mut net = Net::new(&[2, 3, 1], false);
        net.data.truncate(4);
        let d = net.dim();
        let found = CoordinateSymmetry::find(
            d,
            &[],
            |x, g| {
                let lp = net.grad(x, g);
                // Vanishes with its gradient wherever two bias terms agree or are zero.
                let bump = 1e-3 * x[6] * x[6] * x[7] * (x[6] - x[7]);
                g[6] += 1e-3 * x[7] * (3.0 * x[6] * x[6] - 2.0 * x[6] * x[7]);
                g[7] += 1e-3 * x[6] * x[6] * (x[6] - 2.0 * x[7]);
                lp + bump
            },
            &mut rng(),
        );
        let order = found.map_or(0.0, |s| s.ln_order());
        assert!(order < ln_order(&[3], true) - 0.5, "{order}");
    }

    /// `Σ x_i − x_i⁴ / 4`, which any exchange of coordinates preserves, and no change of sign.
    fn exchangeable(x: &[f64], g: &mut [f64]) -> f64 {
        for (g, x) in g.iter_mut().zip(x) {
            *g = 1.0 - x.powi(3);
        }
        x.iter().map(|x| x - 0.25 * x.powi(4)).sum()
    }

    /// Generators from which products are missing are completed to the group they generate.
    #[test]
    fn missing_products_are_completed_to_a_group() {
        // Exchange of the signed coordinates `a` and `b`, among `d`.
        let exchange = |d: usize, a: usize, b: usize, negative: bool| {
            let mut g = SignedPermutation::identity(d);
            g.source.swap(a, b);
            (g.negative[a], g.negative[b]) = (negative, negative);
            g
        };
        let cycle = |d: usize| SignedPermutation {
            source: (0..d).map(|i| (i + 1) % d).collect(),
            negative: vec![false; d],
        };
        let cases = [
            (3, vec![exchange(3, 0, 1, false)], 2),
            (
                3,
                vec![exchange(3, 0, 1, false), exchange(3, 0, 2, false)],
                6,
            ),
            (4, vec![exchange(4, 0, 1, false), cycle(4)], 24),
            (4, vec![cycle(4)], 4),
            (3, vec![exchange(3, 0, 1, true), cycle(3)], 24),
        ];
        for (d, generators, order) in cases {
            let base: Vec<usize> = (0..d).collect();
            let s = CoordinateSymmetry::new(&base, generators, &mut rng()).expect("a group");
            let all = s.elements(1000).expect("few");
            assert_eq!(all.len(), order);
            let set: HashSet<_> = all.iter().cloned().collect();
            assert_eq!(set.len(), all.len());
            for a in &all {
                assert!(all.iter().all(|b| set.contains(&a.after(b))));
            }
            assert!(s.moves.iter().all(|m| set.contains(&m.to_perm(d))));
        }
    }

    /// The probes stay where the density is finite.
    #[test]
    fn symmetries_of_a_bounded_density_are_found() {
        for seed in 0..50 {
            let bounded = |x: &[f64], g: &mut [f64]| {
                if x.iter().any(|v| v.abs() > 2.0) {
                    return f64::NEG_INFINITY;
                }
                exchangeable(x, g)
            };
            let mut rng = Substream::new(seed, PhaseDomain::Pilot, 0, 0);
            let s = CoordinateSymmetry::find(3, &[], bounded, &mut rng).expect("symmetries");
            assert!((s.ln_order() - 6.0_f64.ln()).abs() < 1e-12, "{seed}");
        }
    }

    #[test]
    fn copies_of_a_point_are_counted() {
        let s = CoordinateSymmetry::find(4, &[], exchangeable, &mut rng()).expect("symmetries");
        assert!((s.ln_order() - 24.0_f64.ln()).abs() < 1e-12);
        for (at, copies) in [
            ([1.0, 2.0, 1.0, 1.0], 4.0_f64),
            ([1.0, 2.0, 1.0, 2.0], 6.0),
            ([1.0, 2.0, 3.0, 1.0], 12.0),
            ([1.0, 2.0, 3.0, 4.0], 24.0),
            ([1.0; 4], 1.0),
        ] {
            let found = s.ln_copies(&at, |g| g.apply(&at) == at).exp();
            assert!((found - copies).abs() < 1e-9, "{at:?}: {found}");
        }
    }

    #[test]
    fn invariants_do_not_change() {
        let net = Net::new(&[3, 4, 1], false);
        let symmetry = net.find().0.expect("symmetries");
        let mut r = rng();
        let x: Vec<f64> = (0..net.dim()).map(|_| r.normal_f64()).collect();
        let moved = symmetry.randomize(&x, &mut r);
        assert_ne!(moved, x);
        let invariants = symmetry.invariants();
        // Three sets of weights into the units, their biases and the weights out; the last bias.
        assert_eq!(invariants.len(), 6);
        for f in &invariants {
            assert!((f(&moved) - f(&x)).abs() < 1e-12);
        }
    }

    #[test]
    fn alignment_sorts_exchangeable_coordinates() {
        for d in [5, 20, 64] {
            let s = CoordinateSymmetry::find(d, &[], exchangeable, &mut rng()).expect("symmetries");
            #[allow(clippy::cast_precision_loss)]
            let expected: f64 = (1..=d).map(|k| (k as f64).ln()).sum();
            assert!(
                (s.ln_order() - expected).abs() < 1e-9,
                "{d}: {}",
                s.ln_order()
            );
            let mut r = rng();
            let x: Vec<f64> = (0..d).map(|_| r.normal_f64()).collect();
            let moved = s.randomize(&x, &mut r);
            assert_eq!(s.align(&moved, &x).expect("a move").apply(&moved), x);
        }
    }

    /// An additive constant of the log density has no meaning, so it must not hide a difference.
    #[test]
    fn a_large_constant_does_not_buy_tolerance() {
        assert!(same_density(-3.0, -3.0 + 1e-9));
        assert!(!same_density(-1e9, -1e9 + 2.0));
        assert!(!same_density(f64::NEG_INFINITY, 0.0));
        assert!(!same_density(f64::NEG_INFINITY, f64::NEG_INFINITY));
        assert!(!same_density(f64::NAN, f64::NAN));
    }

    #[test]
    fn moves_keep_the_density_and_alignment_undoes_them() {
        let net = Net::new(&[3, 4, 1], false);
        let symmetry = net.find().0.expect("symmetries");
        let mut r = rng();
        let mut g = vec![0.0; net.dim()];
        for _ in 0..20 {
            let x: Vec<f64> = (0..net.dim()).map(|_| r.normal_f64()).collect();
            let moved = symmetry.randomize(&x, &mut r);
            assert!(same_density(net.grad(&x, &mut g), net.grad(&moved, &mut g)));
            let back = symmetry
                .align(&moved, &x)
                .map_or(moved.clone(), |s| s.apply(&moved));
            let off: f64 = back.iter().zip(&x).map(|(a, b)| (a - b).abs()).sum();
            assert!(off < 1e-9, "{off}");
        }
    }

    /// Each of the `2^3 3!` images of a point is equally likely.
    #[test]
    fn randomize_is_uniform_over_the_copies() {
        let symmetry = Net::new(&[1, 3, 1], false).find().0.expect("symmetries");
        let x: Vec<f64> = (1..=10).map(f64::from).collect();
        let mut counts = std::collections::HashMap::new();
        let mut r = rng();
        for _ in 0..9600 {
            let y = symmetry.randomize(&x, &mut r);
            let key: Vec<i64> = y.iter().map(|v| v.round() as i64).collect();
            *counts.entry(key).or_insert(0_u32) += 1;
        }
        assert_eq!(counts.len(), 48);
        let chi2: f64 = counts
            .values()
            .map(|&n| (f64::from(n) - 200.0).powi(2) / 200.0)
            .sum();
        assert!(chi2 < 90.0, "{chi2}");
    }

    #[test]
    fn has_copy_crossing_distinguishes_connected_from_isolated_chains() {
        let sym = Net::new(&[2, 3, 1], false).find().0.expect("symmetries");
        let mut r = rng();
        let d = 13;
        let base: Vec<f64> = (0..d).map(|i| 1.5 + 0.2 * f64::from(i as u32)).collect();

        // Isolated: two chains, each fluctuating tightly around its own copy.
        let flipped = sym.randomize(&base, &mut r);
        let iso_a: Vec<Vec<f64>> = (0..32)
            .map(|_| base.iter().map(|&v| v + 0.05 * r.normal_f64()).collect())
            .collect();
        let iso_b: Vec<Vec<f64>> = (0..32)
            .map(|_| flipped.iter().map(|&v| v + 0.05 * r.normal_f64()).collect())
            .collect();
        assert!(
            !sym.has_copy_crossing_chains(&[&iso_a, &iso_b]),
            "isolated copies must not trigger copy-crossing"
        );

        // Connected: one chain crosses into another copy mid-window.
        let mut conn = iso_a.clone();
        let other = sym
            .elements(64)
            .expect("48 elements")
            .into_iter()
            .find(|g| !g.support().is_empty())
            .expect("nontrivial symmetry");
        for draw in &mut conn[24..] {
            *draw = other.apply(draw);
        }
        assert!(
            sym.has_copy_crossing_chains(&[&conn, &iso_b]),
            "intra-chain copy crossing must be detected"
        );
    }

    /// Exact equivalence of generator-BFS `symmetrize_spd` vs full-group brute-force Reynolds
    /// average `(1/|G|) Σ_{g ∈ G} g M gᵀ` on non-abelian dihedral, hyperoctahedral (`B_3`, `B_4`),
    /// and wreath-product groups.
    #[test]
    fn generator_bfs_symmetrize_spd_matches_exact_reynolds_on_non_abelian_groups() {
        let swap = |d: usize, a: usize, b: usize, neg: bool| {
            let mut g = SignedPermutation::identity(d);
            g.source.swap(a, b);
            (g.negative[a], g.negative[b]) = (neg, neg);
            g
        };
        let flip = |d: usize, a: usize| {
            let mut g = SignedPermutation::identity(d);
            g.negative[a] = true;
            g
        };
        let cycle = |d: usize| SignedPermutation {
            source: (0..d).map(|i| (i + 1) % d).collect(),
            negative: vec![false; d],
        };
        // Dihedral D_5 on 5 coords: 5-cycle + reflection reversing (1,4) and (2,3).
        let d5_reflect = SignedPermutation {
            source: vec![0, 4, 3, 2, 1],
            negative: vec![false; 5],
        };
        // Signed dihedral on 4 coords (order 16): 4-cycle with 1 sign flip + reflection.
        let d4_signed_rot = SignedPermutation {
            source: vec![1, 2, 3, 0],
            negative: vec![false, false, false, true],
        };
        let d4_reflect = SignedPermutation {
            source: vec![0, 3, 2, 1],
            negative: vec![false, true, false, true],
        };
        // Wreath product S_3 ≀ C_2 on 6 coords (3 blocks of 2 coords, each block can flip or swap).
        let w_swap01 = SignedPermutation {
            source: vec![2, 3, 0, 1, 4, 5],
            negative: vec![false; 6],
        };
        let w_swap12 = SignedPermutation {
            source: vec![0, 1, 4, 5, 2, 3],
            negative: vec![false; 6],
        };
        let w_flip0 = SignedPermutation {
            source: vec![0, 1, 2, 3, 4, 5],
            negative: vec![true, true, false, false, false, false],
        };

        let cases: Vec<(&str, usize, Vec<SignedPermutation>, usize)> = vec![
            ("D_5", 5, vec![cycle(5), d5_reflect], 10),
            ("signed_D_4", 4, vec![d4_signed_rot, d4_reflect], 64),
            (
                "B_3",
                3,
                vec![flip(3, 0), swap(3, 0, 1, false), swap(3, 1, 2, false)],
                48,
            ),
            (
                "B_4",
                4,
                vec![
                    flip(4, 0),
                    swap(4, 0, 1, false),
                    swap(4, 1, 2, false),
                    swap(4, 2, 3, false),
                ],
                384,
            ),
            ("S_3_wreath_C_2", 6, vec![w_swap01, w_swap12, w_flip0], 48),
        ];

        let mut r = rng();
        for (name, d, gens, expected_order) in cases {
            let base: Vec<usize> = (0..d).collect();
            let sym = CoordinateSymmetry::new(&base, gens, &mut r).expect(name);
            let elements = sym.elements(500).expect(name);
            assert_eq!(elements.len(), expected_order, "{name}: wrong group order");

            // Random strictly SPD matrix M = Aᵀ A + 0.5 I.
            let a: Vec<f64> = (0..d * d).map(|_| r.normal_f64()).collect();
            let mut m = vec![0.0_f64; d * d];
            for i in 0..d {
                for j in 0..d {
                    let mut s = if i == j { 0.5 } else { 0.0 };
                    for k in 0..d {
                        s += a[k * d + i] * a[k * d + j];
                    }
                    m[i * d + j] = s;
                }
            }

            let mut m_fast = m.clone();
            sym.symmetrize_spd(&mut m_fast, d);

            // Brute-force exact Reynolds average (1/|G|) Σ_{g ∈ G} g M gᵀ.
            let mut m_exact = vec![0.0_f64; d * d];
            #[allow(clippy::cast_precision_loss)]
            let inv_n = 1.0 / (elements.len() as f64);
            for g in &elements {
                for i in 0..d {
                    let si = g.source[i];
                    let sgn_i = if g.negative[i] { -1.0 } else { 1.0 };
                    for j in 0..d {
                        let sj = g.source[j];
                        let sgn_j = if g.negative[j] { -1.0 } else { 1.0 };
                        m_exact[i * d + j] += inv_n * sgn_i * sgn_j * m[si * d + sj];
                    }
                }
            }

            let max_err = m_fast
                .iter()
                .zip(&m_exact)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_err < 1e-13,
                "{name}: generator-BFS symmetrize_spd differed from exact Reynolds average by {max_err:.3e}"
            );
            let mut chol = m_fast.clone();
            numenomics_ir::linalg::cholesky_f64(&mut chol, d)
                .unwrap_or_else(|_| panic!("{name}: symmetrized matrix must remain strictly SPD"));
        }
    }

    /// False-positive symmetry trap: 19 exchangeable coordinates + 1 broken coordinate whose
    /// asymmetry vanishes near zero; the broken coordinate must not be merged into the symmetry
    /// group.
    #[test]
    fn false_positive_single_broken_coordinate_is_rejected() {
        let d = 20;
        let sym = CoordinateSymmetry::find(
            d,
            &[],
            |x, g| {
                let mut lp = 0.0;
                for (i, (gi, &xi)) in g.iter_mut().zip(x).enumerate() {
                    if i == d - 1 {
                        // Slightly shifted & skewed cubic breaks exchangeability & sign flip.
                        *gi = -xi - 0.15 * xi * xi + 0.08;
                        lp += -0.5 * xi * xi - 0.05 * xi.powi(3) + 0.08 * xi;
                    } else {
                        *gi = -xi;
                        lp -= 0.5 * xi * xi;
                    }
                }
                lp
            },
            &mut rng(),
        )
        .expect("19 exchangeable coordinates still form B_19");
        // Coordinate d - 1 must be fixed by every generator in the group.
        assert!(
            sym.generators.iter().all(|g| g.fixes(d - 1)),
            "broken coordinate must be fixed by every discovered symmetry"
        );
        // Order must be strictly B_19 (not B_20).
        #[allow(clippy::cast_precision_loss)]
        let expected_b19: f64 = (1..=19).map(|k| (2.0 * k as f64).ln()).sum();
        assert!(
            (sym.ln_order() - expected_b19).abs() < 1e-9,
            "expected B_19 ({expected_b19:.3}), got {:.3}",
            sym.ln_order()
        );
    }

    /// Tight wall-clock deadline (`50 ms`) on a `d = 600` exchangeable target must abort cleanly
    /// without hanging.
    #[test]
    fn find_with_deadline_respects_tight_deadline_on_high_dim_exchangeable() {
        let d = 600;
        let clock = crate::cascade::plan::Stopwatch::start();
        let dl = clock.deadline(Some(0.05));
        let found = CoordinateSymmetry::find_with_deadline(d, &[], exchangeable, &mut rng(), dl);
        let elapsed = clock.elapsed();
        assert!(
            elapsed < 1.0,
            "find_with_deadline hung for {elapsed:.3}s past 50ms deadline"
        );
        // Either cleanly aborted (`None`) or finished within deadline.
        if let Some(sym) = found {
            assert!(sym.ln_order() > 0.0);
        }
    }
}

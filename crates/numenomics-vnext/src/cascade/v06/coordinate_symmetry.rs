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

use std::collections::HashSet;
use std::rc::Rc;

use numenomics_algo::nuts::PooledChainState;
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_kernels::coordinate_symmetry::symmetry_choice;
use numenomics_kernels::v06_density_gate::{v06_audit_index, v06_audit_releases};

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
const MAX_MOVES: usize = 20_000;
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

    /// Where the signed coordinate `(j, negated)` goes.
    fn image(&self, (j, negated): Literal) -> Literal {
        let i = self.source.iter().position(|&s| s == j).unwrap_or(j);
        (i, negated != self.negative[i])
    }

    /// Whether the coordinate `j` stays where it is, with its sign.
    fn fixes(&self, j: usize) -> bool {
        self.source[j] == j && !self.negative[j]
    }

    /// Coordinates that do not stay where they are.
    fn support(&self) -> Vec<usize> {
        (0..self.source.len()).filter(|&j| !self.fixes(j)).collect()
    }
}

/// A symmetry to try when a point is aligned.
#[derive(Clone, Debug)]
struct Move {
    g: SignedPermutation,
    /// Coordinates that it changes: few, for most symmetries of large groups.
    support: Vec<usize>,
    /// Number of levels, from the first, whose base point it keeps.
    keeps: usize,
}

impl Move {
    /// By how much the overlap of `x` with `reference` grows.
    fn gain(&self, x: &[f64], reference: &[f64]) -> f64 {
        self.support
            .iter()
            .map(|&i| {
                let v = x[self.g.source[i]];
                (if self.g.negative[i] { -v } else { v } - x[i]) * reference[i]
            })
            .sum()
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
    /// What [`Self::align`] tries.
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
        let mut search = Search {
            log_density_grad,
            basins,
            probes: Vec::new(),
            left: 400 + (40 + 2 * basins.len()) * d,
            grad: vec![0.0; d],
        };
        // Signs first. A kink at zero, as in a ReLU, hides them and with them the permutations,
        // which can still be found from a point without zeros.
        let found = match search.generators(vec![0; d], rng) {
            Some(found) if found.all_differ || !found.generators.is_empty() => found,
            _ => search.generators(vec![1; d], rng)?,
        };
        let Found {
            base, generators, ..
        } = found;
        if generators.is_empty() {
            return None;
        }
        Self::new(&base, generators, rng)
    }

    /// The group that `generators` generate. `None` if one of its elements keeps every point of
    /// `base` and yet is not the identity. The search has shown that no symmetry does, so then one
    /// of the generators is none.
    fn new(
        base: &[usize],
        generators: Vec<SignedPermutation>,
        rng: &mut Substream,
    ) -> Option<Self> {
        let (levels, generators) = complete(base, generators, rng)?;
        let mut base = base.iter().zip(&levels).filter(|(_, l)| !l.is_empty());
        let base: Vec<usize> = base.by_ref().map(|(&b, _)| b).collect();
        let levels: Vec<_> = levels.into_iter().filter(|l| !l.is_empty()).collect();

        let mut seen: HashSet<SignedPermutation> = HashSet::new();
        let mut moves: Vec<SignedPermutation> = Vec::new();
        let mut add = |g: SignedPermutation, moves: &mut Vec<SignedPermutation>| {
            if moves.len() < MAX_MOVES && !g.support().is_empty() && seen.insert(g.clone()) {
                moves.push(g);
            }
        };
        for g in levels.iter().flatten() {
            add(g.clone(), &mut moves);
            add(g.inverse(), &mut moves);
        }
        if moves.len() <= MAX_MOVES_WITH_PRODUCTS {
            let singles = moves.clone();
            for a in &singles {
                for b in &singles {
                    add(a.after(b), &mut moves);
                }
            }
        } else {
            // A conjugate moves as few coordinates as the original: with one exchange of two
            // units come all others, which is what sorting them takes.
            let conjugators: Vec<_> = generators.iter().map(|g| (g, g.inverse())).collect();
            let mut at: Vec<SignedPermutation> = generators.clone();
            while let Some(g) = at.pop() {
                for (c, inverse) in &conjugators {
                    let conjugate = c.after(&g).after(inverse);
                    let before = moves.len();
                    add(conjugate.clone(), &mut moves);
                    if moves.len() > before {
                        at.push(conjugate);
                    }
                }
            }
        }
        let moves = moves
            .into_iter()
            .map(|g| Move {
                support: g.support(),
                keeps: base.iter().take_while(|&&b| g.fixes(b)).count(),
                g,
            })
            .collect();
        Some(Self { levels, moves })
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
        let least = 1e-9 * (sum_sq(x) * sum_sq(reference)).sqrt();
        let mut total: Option<SignedPermutation> = None;
        let mut at = x.to_vec();
        // Every step increases the overlap, so no symmetry is visited twice.
        loop {
            let (best, gain) = self
                .moves
                .iter()
                .filter(|m| m.keeps >= level)
                .map(|m| (&m.g, m.gain(&at, reference)))
                .max_by(|(_, a), (_, b)| a.total_cmp(b))?;
            if !(gain > least) {
                return total;
            }
            at = best.apply(&at);
            total = Some(match total {
                Some(t) => best.after(&t),
                None => best.clone(),
            });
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
        let d = self.moves.first()?.g.source.len();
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
            if orbit.len() > 1 || self.moves.iter().any(|m| m.support.contains(&orbit[0])) {
                invariants.push(Box::new(move |x| orbit.iter().map(|&j| x[j] * x[j]).sum()));
            }
        }
        invariants
    }

    /// Sets of coordinates that the group moves into each other, with the sign that each has
    /// relative to the first, or `None` if the group negates them in place.
    #[allow(clippy::type_complexity)]
    fn orbits(&self) -> Vec<(Vec<usize>, Option<Vec<f64>>)> {
        let generators: Vec<_> = self.levels.iter().flatten().cloned().collect();
        let d = generators.first().map_or(0, |g| g.source.len());
        let mut seen = vec![false; d];
        let mut orbits = Vec::new();
        for j in 0..d {
            if seen[j] {
                continue;
            }
            let images = orbit_of((j, false), &generators, d);
            let mut signs: Vec<(usize, f64)> = Vec::new();
            let mut flips = false;
            for ((i, negated), _) in images {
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
    /// Runs in `O(d² · |generators|)` via orbit traversal on signed index pairs `(i, j, ±1)`
    /// without enumerating `|G|`. Because `M_G` is a convex combination of orthogonal congruences
    /// `g M gᵀ`, if `M` is strictly SPD then `M_G` is strictly SPD with
    /// `λ_min(M) ≤ λ_min(M_G) ≤ λ_max(M_G) ≤ λ_max(M)` and `g M_G gᵀ = M_G` for every `g ∈ G`.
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
        let inverses: Vec<SignedPermutation> = self
            .levels
            .iter()
            .flatten()
            .map(SignedPermutation::inverse)
            .collect();
        if inverses.is_empty() || inverses[0].source.len() != d {
            return;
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
                    for inv in &inverses {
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
    /// Density at `x`, with its gradient in `self.grad`. `None` if out of evaluations or range.
    fn evaluate(&mut self, x: &[f64]) -> Option<f64> {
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
        let mut generators: Vec<SignedPermutation> = Vec::new();
        let Some(path) = self.descend(&root) else {
            return Some(Found::default());
        };

        // From the last choice up, so that what is known about later ones spares tests.
        for level in (0..path.base.len()).rev() {
            let base = path.base[level];
            let before = &path.before[level];
            let kinds = &path.kinds[level].of;
            let mut orbit = orbit_of((base, false), &generators, root.len());
            let candidates: Vec<Literal> = (0..root.len())
                .filter(|&j| kinds[j] == kinds[base])
                .flat_map(|j| [(j, false), (j, true)])
                .filter(|&(j, neg)| (if neg { -before[j] } else { before[j] }) == before[base])
                .collect();
            for literal in candidates {
                if orbit.iter().any(|(l, _)| *l == literal) {
                    continue;
                }
                if self.left == 0 {
                    break;
                }
                if let Some(g) = self.symmetry_to(&path, level, literal, rng) {
                    generators.push(g);
                    orbit = orbit_of((base, false), &generators, root.len());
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

/// Every signed coordinate that products of `generators` map `start` to, each with one such product.
/// `start` comes first.
fn orbit_of(
    start: Literal,
    generators: &[SignedPermutation],
    d: usize,
) -> Vec<(Literal, SignedPermutation)> {
    // The inverse knows where a coordinate goes.
    let inverses: Vec<_> = generators.iter().map(SignedPermutation::inverse).collect();
    let mut orbit = vec![(start, SignedPermutation::identity(d))];
    let mut known = HashSet::from([start]);
    let mut at = 0;
    while at < orbit.len() {
        for (g, inverse) in generators.iter().zip(&inverses) {
            let (j, negated) = orbit[at].0;
            let image = (inverse.source[j], negated != inverse.negative[j]);
            if known.insert(image) {
                let product = g.after(&orbit[at].1);
                orbit.push((image, product));
            }
        }
        at += 1;
    }
    orbit
}

/// The group that `generators` generate, by one level per point of `base`, and generators to which
/// those of every level are added. An element is the product of one choice per level (the choices
/// of a level lack the identity). `None` if an element other than the identity keeps all of `base`.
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
) -> Option<(Vec<Vec<SignedPermutation>>, Vec<SignedPermutation>)> {
    let d = generators.first()?.source.len();
    // The level of an element is the first whose base point it moves.
    let level_of = |g: &SignedPermutation| base.iter().position(|&b| !g.fixes(b));
    let mut orbits: Vec<Vec<(Literal, SignedPermutation)>> = vec![Vec::new(); base.len()];
    let mut level = base.len();
    'levels: while level > 0 {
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
        orbits[level] = orbit_of((base[level], false), &here, d);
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
        for s in &here {
            for (_, t) in &orbits[level] {
                let rest = reduce(s.after(t), &orbits[level..], &base[level..]);
                if rest.support().is_empty() {
                    continue;
                }
                level = level_of(&rest)? + 1;
                generators.push(rest);
                continue 'levels;
            }
        }
    }
    let levels = orbits
        .into_iter()
        .map(|orbit| orbit.into_iter().skip(1).map(|(_, g)| g).collect())
        .collect();
    Some((levels, generators))
}

/// Take from `g` its choice on each level for as long as there is one. The identity is left of an
/// element that is a product of such choices.
fn reduce(
    mut g: SignedPermutation,
    orbits: &[Vec<(Literal, SignedPermutation)>],
    base: &[usize],
) -> SignedPermutation {
    for (orbit, &b) in orbits.iter().zip(base) {
        if g.fixes(b) {
            continue;
        }
        let image = g.image((b, false));
        let Some((_, t)) = orbit.iter().find(|(l, _)| *l == image) else {
            break;
        };
        g = t.inverse().after(&g);
    }
    g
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
            assert!(s.moves.iter().all(|m| set.contains(&m.g)));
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
}

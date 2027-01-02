//! Certified Schur block extraction (Astra §2.1 + Anneal `v06_checkers`) and distance-2
//! CPR coloring.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

use numenomics_kernels::v06_checkers::{
    v06_cpr_color_conflict, v06_ir_pass_admit_structural, v06_schur_block_dims_valid,
};

use crate::graph::{Expr, FactorGraph, FactorKind, LocalTape, PrecisionKind, TNode};
use crate::schema::VarType;

use super::expr::{
    FastHash, collect_additive, expr_slots, prove_strictly_negative, prove_strictly_positive,
    simplify_expr, tape_root_to_unc_expr,
};
use super::scalar_expr::CompiledScalarExpr;
use super::specs::{CertifiedSchurBlock, SymbolicQuadFactor, SymbolicSparsePrec};

/// Default upper bound passed to [`v06_schur_block_dims_valid`].
const DEFAULT_MAX_SCHUR_BLOCK_DIM: u32 = 4096;

// =======================================================================================
// Certified Schur block extraction (Astra §2.1 + Anneal v06_checkers)
// =======================================================================================

struct JointContTerm {
    unc_coord: usize,
    cnode_slots: Vec<usize>,
    cnode_unc_expr: Option<Expr>,
    cnode_strict_sign: bool,
}

struct CachedSqTerm {
    weight_slots: Vec<usize>,
    weight_strictly_neg: bool,
    weight_unc_expr: Option<Expr>,
    payload_tape: LocalTape,
    payload_root: u32,
    /// Present when `payload` is jointly affine in all continuous slots it touches
    /// (Affine Restriction Lemma: restricting to any `W ⊆ Continuous` needs no re-parse).
    joint_cont_affine: Option<Vec<JointContTerm>>,
}

struct CachedNonSqTerm {
    tape: LocalTape,
    root: u32,
    /// `true` if jointly affine in all continuous slots it touches.
    joint_cont_affine: bool,
}

enum ParsedExprFactor {
    TooComplex,
    Parsed {
        sq_terms: Vec<CachedSqTerm>,
        non_sq_terms: Vec<CachedNonSqTerm>,
        /// Continuous unconstrained coordinates appearing in any squared term's weight.
        weight_cont_coords: HashSet<usize, FastHash>,
        /// Inverted index: continuous unconstrained coordinate -> indices into `sq_terms`.
        sq_by_coord: HashMap<usize, Vec<usize>, FastHash>,
        /// Inverted index: continuous unconstrained coordinate -> indices into `non_sq_terms`.
        non_sq_by_coord: HashMap<usize, Vec<usize>, FastHash>,
    },
}

/// Lazy per-factor cache shared across all `certify_schur_block` calls within one
/// `extract_certified_schur_blocks` invocation.
pub(super) struct SchurFactorCache {
    /// For each constrained slot `s`, `Some(unc_coord)` if `s` belongs to a `Continuous` block.
    cont_slot_to_unc: Vec<Option<usize>>,
    /// Lazily parsed `FactorKind::Expression` factors indexed by factor id.
    expr_factors: Vec<Option<ParsedExprFactor>>,
    /// Reusable stamp buffer for gathering touching factors of a candidate block.
    factor_stamp: Vec<usize>,
    factor_stamp_ctr: usize,
    /// Reusable stamp buffer for deduplicating expression terms across multi-coord blocks.
    term_stamp: Vec<usize>,
    term_stamp_ctr: usize,
}

impl SchurFactorCache {
    pub(super) fn new(graph: &FactorGraph) -> Self {
        let mut cont_slot_to_unc = vec![None; graph.n_slots()];
        for b in graph.blocks() {
            if matches!(b.ty, VarType::Continuous) {
                for local in 0..b.con_dim {
                    cont_slot_to_unc[b.con_offset + local] = Some(b.unc_offset + local);
                }
            }
        }
        Self {
            cont_slot_to_unc,
            expr_factors: (0..graph.factors().len()).map(|_| None).collect(),
            factor_stamp: vec![0; graph.factors().len()],
            factor_stamp_ctr: 0,
            term_stamp: Vec::new(),
            term_stamp_ctr: 0,
        }
    }

    fn parse_expr_factor(
        cont_slot_to_unc: &[Option<usize>],
        graph: &FactorGraph,
        fi: usize,
    ) -> ParsedExprFactor {
        let f = &graph.factors()[fi];
        let expr = f.tape.to_expr(f.args[0]);
        let mut terms = Vec::new();
        if !collect_additive(&expr, Expr::c(1.0), &mut terms) {
            return ParsedExprFactor::TooComplex;
        }
        let mut sq_terms = Vec::new();
        let mut non_sq_terms = Vec::new();
        let mut weight_cont_coords: HashSet<usize, FastHash> = HashSet::default();
        let mut sq_by_coord: HashMap<usize, Vec<usize>, FastHash> = HashMap::default();
        let mut non_sq_by_coord: HashMap<usize, Vec<usize>, FastHash> = HashMap::default();
        let mut local_slot_idx: Vec<Option<usize>> = Vec::new();

        for t in terms {
            if t.is_sq {
                let weight_slots = expr_slots(&t.weight);
                for &s in &weight_slots {
                    if let Some(c) = cont_slot_to_unc[s] {
                        weight_cont_coords.insert(c);
                    }
                }
                let inner_slots = expr_slots(&t.payload);
                let mut inner_cont_coords: Vec<usize> = inner_slots
                    .iter()
                    .filter_map(|&s| cont_slot_to_unc[s])
                    .collect();
                inner_cont_coords.sort_unstable();
                inner_cont_coords.dedup();
                if inner_cont_coords.is_empty() {
                    continue;
                }
                let weight_s = simplify_expr(&t.weight);
                let weight_strictly_neg = prove_strictly_negative(&weight_s);
                let weight_unc_expr = {
                    let mut wt = LocalTape::new();
                    let wr = wt.push_expr(&weight_s);
                    tape_root_to_unc_expr(graph, &wt, wr)
                };
                let mut payload_tape = LocalTape::new();
                let payload_root = payload_tape.push_expr(&t.payload);

                // Joint-affine fast path over all continuous slots touched by `t.payload`.
                if local_slot_idx.len() < graph.n_slots() {
                    local_slot_idx.resize(graph.n_slots(), None);
                }
                let mut cont_slots: Vec<(usize, usize)> = Vec::new();
                for &s in &inner_slots {
                    if let Some(c) = cont_slot_to_unc[s] {
                        let idx = cont_slots.len();
                        local_slot_idx[s] = Some(idx);
                        cont_slots.push((s, c));
                    }
                }
                let mut joint_tape = payload_tape.clone();
                let jf = joint_tape.affine(payload_root, &|s| local_slot_idx[s]);
                for &(s, _) in &cont_slots {
                    local_slot_idx[s] = None;
                }
                let joint_cont_affine = jf.map(|form| {
                    form.terms
                        .into_iter()
                        .map(|(idx, cnode)| {
                            let unc_coord = cont_slots[idx].1;
                            if let TNode::Const(v) = joint_tape.nodes[cnode as usize] {
                                return JointContTerm {
                                    unc_coord,
                                    cnode_slots: Vec::new(),
                                    cnode_unc_expr: Some(Expr::Const(v)),
                                    cnode_strict_sign: v.is_finite() && v != 0.0,
                                };
                            }
                            let cnode_slots = joint_tape.slots_of(cnode);
                            let cnode_unc_expr = tape_root_to_unc_expr(graph, &joint_tape, cnode)
                                .map(|e| simplify_expr(&e));
                            let cnode_strict_sign = cnode_unc_expr.as_ref().is_some_and(|ce| {
                                prove_strictly_positive(ce) || prove_strictly_negative(ce)
                            });
                            JointContTerm {
                                unc_coord,
                                cnode_slots,
                                cnode_unc_expr,
                                cnode_strict_sign,
                            }
                        })
                        .collect()
                });

                let tidx = sq_terms.len();
                for c in inner_cont_coords {
                    sq_by_coord.entry(c).or_default().push(tidx);
                }
                sq_terms.push(CachedSqTerm {
                    weight_slots,
                    weight_strictly_neg,
                    weight_unc_expr,
                    payload_tape,
                    payload_root,
                    joint_cont_affine,
                });
            } else {
                let combined = t.weight * t.payload;
                let c_slots = expr_slots(&combined);
                let mut c_cont_coords: Vec<usize> = c_slots
                    .iter()
                    .filter_map(|&s| cont_slot_to_unc[s])
                    .collect();
                c_cont_coords.sort_unstable();
                c_cont_coords.dedup();
                if c_cont_coords.is_empty() {
                    continue;
                }
                let mut tape = LocalTape::new();
                let root = tape.push_expr(&combined);
                if local_slot_idx.len() < graph.n_slots() {
                    local_slot_idx.resize(graph.n_slots(), None);
                }
                let mut cont_slots = Vec::new();
                for &s in &c_slots {
                    if cont_slot_to_unc[s].is_some() {
                        let idx = cont_slots.len();
                        local_slot_idx[s] = Some(idx);
                        cont_slots.push(s);
                    }
                }
                let mut jt = tape.clone();
                let joint_cont_affine = jt.affine(root, &|s| local_slot_idx[s]).is_some();
                for &s in &cont_slots {
                    local_slot_idx[s] = None;
                }
                let tidx = non_sq_terms.len();
                for c in c_cont_coords {
                    non_sq_by_coord.entry(c).or_default().push(tidx);
                }
                non_sq_terms.push(CachedNonSqTerm {
                    tape,
                    root,
                    joint_cont_affine,
                });
            }
        }

        ParsedExprFactor::Parsed {
            sq_terms,
            non_sq_terms,
            weight_cont_coords,
            sq_by_coord,
            non_sq_by_coord,
        }
    }
}

/// Verify in `O(V + E)` that `cpr_colors` has no distance-1 or distance-2 color conflict
/// on a symmetric irreflexive adjacency list `adj`, invoking `v06_cpr_color_conflict` on any
/// closed-neighborhood collision (Lean `IrGraphPlannerIdentities.cpr_dist2_iff_closed_nbhd_nodup`).
#[must_use]
pub fn verify_cpr_coloring(adj: &[Vec<usize>], cpr_colors: &[usize]) -> bool {
    let n = adj.len();
    if cpr_colors.len() != n {
        return false;
    }
    let max_color = cpr_colors.iter().copied().max().map_or(0, |m| m + 1);
    let mut seen_stamp = vec![0usize; max_color];
    let mut seen_vertex = vec![0usize; max_color];
    for (r, nbrs) in adj.iter().enumerate() {
        let stamp = r + 1;
        let cr = cpr_colors[r];
        seen_stamp[cr] = stamp;
        seen_vertex[cr] = r;
        for &u in nbrs {
            if u == r {
                continue;
            }
            let cu = cpr_colors[u];
            if seen_stamp[cu] == stamp {
                let other = seen_vertex[cu];
                if other != u {
                    let (a, b) = if other < u { (other, u) } else { (u, other) };
                    let (Ok(au), Ok(bu), Ok(ca), Ok(cb)) = (
                        u32::try_from(a),
                        u32::try_from(b),
                        u32::try_from(cpr_colors[a]),
                        u32::try_from(cpr_colors[b]),
                    ) else {
                        return false;
                    };
                    if v06_cpr_color_conflict(1, au, bu, ca, cb) != 0 {
                        return false;
                    }
                }
            } else {
                seen_stamp[cu] = stamp;
                seen_vertex[cu] = u;
            }
        }
    }
    true
}

/// Maximum number of distinct upper-triangular base entries stored in [`SparsePrecision`].
const MAX_SYMBOLIC_SPARSE_ENTRIES: usize = 4096;

/// Maximum number of rank-1 quadratic factors stored in [`SymbolicSparsePrec`].
const MAX_SYMBOLIC_RANK1_FACTORS: usize = 4096;

/// Maximum `LinearGaussian` width `p` for symbolic upper-triangular precision assembly
/// (larger `N < P` blocks are handled by `WoodburyLinearBlock`).
const MAX_SYMBOLIC_LINEAR_GAUSSIAN_P: usize = 32;

fn push_unique_schur_block(out: &mut Vec<CertifiedSchurBlock>, block: CertifiedSchurBlock) {
    if !out.iter().any(|b| b.elim_coords == block.elim_coords) {
        out.push(block);
    }
}

/// Extract a maximal independent set of coordinates from a non-diagonal certified block
/// using ascending-degree greedy selection, yielding the largest 1-color diagonal sub-block
/// (e.g. all leaves `theta[1..J]` of a star/arrowhead `[mu, theta[1..J]]`).
fn independent_subblock_coords(block: &CertifiedSchurBlock) -> Vec<usize> {
    let b = block.elim_coords.len();
    let mut adj = vec![Vec::<usize>::new(); b];
    for &(i, j) in &block.support_pairs {
        if i != j {
            adj[i].push(j);
            adj[j].push(i);
        }
    }
    let mut order: Vec<usize> = (0..b).collect();
    order.sort_by_key(|&v| (adj[v].len(), v));
    let mut blocked = vec![false; b];
    let mut chosen = Vec::new();
    for v in order {
        if blocked[v] {
            continue;
        }
        chosen.push(block.elim_coords[v]);
        blocked[v] = true;
        for &nbr in &adj[v] {
            blocked[nbr] = true;
        }
    }
    chosen.sort_unstable();
    chosen
}

pub(super) fn extract_certified_schur_blocks(graph: &FactorGraph) -> Vec<CertifiedSchurBlock> {
    let dim = graph.dim();
    if dim == 0 {
        return Vec::new();
    }
    let mut cache = SchurFactorCache::new(graph);
    // Candidate blocks:
    // 1. Named continuous unconstrained blocks (e.g. `theta[1..8]` in multi-block Stan models),
    //    plus merged arrowhead extensions incorporating jointly Gaussian scalar hyper-means
    //    (e.g. `mu + theta[1..8]`) while retaining the 1-color diagonal sub-block candidate.
    // 2. For single-vector packed models (e.g. salted `vector[D] z` peeled to `u`), discover
    //    both full multi-color Gaussian blocks AND 1-color diagonal sub-block candidates so
    //    `select_schur_block` never loses a feasible 1-color sub-block to a wider block.
    let mut candidates: Vec<(usize, bool, Vec<usize>)> = graph
        .blocks()
        .iter()
        .filter(|b| {
            matches!(b.ty, VarType::Continuous) && b.unc_dim > 0 && (b.replicated || b.unc_dim >= 2)
        })
        .map(|b| (b.unc_dim, b.replicated, b.coords().collect()))
        .collect();
    candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));

    let mut used_coords = vec![false; dim];
    let mut out = Vec::new();
    for (_sz, _rep, elim_coords) in candidates {
        if elim_coords.len() >= dim || elim_coords.iter().any(|&c| used_coords[c]) {
            continue;
        }
        if let Some(block) = certify_schur_block(graph, &elim_coords, &mut cache, true) {
            for &c in &block.elim_coords {
                used_coords[c] = true;
            }
            push_unique_schur_block(&mut out, block);
        }
    }

    // Coordinate-level discovery strictly for single-block packed vector models (`vector[D] z`
    // peeled to `u`), never partially slicing a named multi-block model.
    if out.is_empty() && graph.blocks().len() == 1 && (3..=512).contains(&dim) {
        // Test each continuous coordinate c individually ONCE and cache the certified result
        // (`compute_diag_prec = false` since discovery only inspects eligibility and parent sets).
        let mut quad_singles: Vec<usize> = Vec::new();
        let mut single_prec_parents: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for c in 0..dim {
            if let Some(single) = certify_schur_block(graph, &[c], &mut cache, false) {
                let parent_coords: Vec<usize> = single
                    .prec_parent_core_indices
                    .iter()
                    .map(|&ci| single.core_coords[ci])
                    .collect();
                single_prec_parents.insert(c, parent_coords);
                quad_singles.push(c);
            }
        }
        if quad_singles.len() >= 2 && quad_singles.len() < dim {
            // Try the full quadratic set first. If it certifies as a non-diagonal (multi-color)
            // block, ALSO extract its maximal independent 1-color diagonal sub-block and
            // precision-parent sub-groups so a wider block never shadows a 1-color sub-block.
            let mut full_is_diagonal = false;
            let mut full_certified = false;
            if let Some(block) = certify_schur_block(graph, &quad_singles, &mut cache, true) {
                full_certified = true;
                full_is_diagonal = block.is_diagonal;
                if !block.is_diagonal {
                    let indep = independent_subblock_coords(&block);
                    if indep.len() >= 2
                        && indep.len() < block.elim_coords.len()
                        && let Some(sub) = certify_schur_block(graph, &indep, &mut cache, true)
                    {
                        push_unique_schur_block(&mut out, sub);
                    }
                }
                push_unique_schur_block(&mut out, block);
            }

            if !full_is_diagonal {
                let mut by_prec_parents: BTreeMap<Vec<usize>, Vec<usize>> = BTreeMap::new();
                for &c in &quad_singles {
                    if let Some(parents) = single_prec_parents.get(&c) {
                        by_prec_parents.entry(parents.clone()).or_default().push(c);
                    }
                }
                let mut groups: Vec<Vec<usize>> = by_prec_parents
                    .into_values()
                    .filter(|g| g.len() >= 2 && g.len() < dim)
                    .collect();
                groups.sort_by_key(|g| core::cmp::Reverse(g.len()));
                let mut group_blocks: Vec<CertifiedSchurBlock> = Vec::new();
                let mut group_used = vec![false; dim];
                for group in groups {
                    if group.iter().any(|&c| group_used[c]) {
                        continue;
                    }
                    if let Some(block) = certify_schur_block(graph, &group, &mut cache, true) {
                        for &c in &block.elim_coords {
                            group_used[c] = true;
                        }
                        group_blocks.push(block.clone());
                        push_unique_schur_block(&mut out, block);
                    }
                }

                // When the full quadratic set failed because of a bilinear spoiler (e.g. `bx`
                // multiplying `x_true` in `measerr199`), combine all compatible multi-coord
                // precision-parent groups disjoint from the primary group's precision parents
                // (e.g. `alpha[1..12] + x_true[1..180]`, yielding a diagonal-hub block arrowhead
                // that shrinks `measerr199`'s core from 19D -> 7D while retaining the 1-color
                // `x_true` sub-block candidate).
                if !full_certified && group_blocks.len() >= 2 {
                    let primary = &group_blocks[0];
                    let primary_parents: BTreeSet<usize> = primary
                        .prec_parent_core_indices
                        .iter()
                        .map(|&ci| primary.core_coords[ci])
                        .collect();
                    let mut combined_groups: Vec<usize> = group_blocks
                        .iter()
                        .flat_map(|b| b.elim_coords.iter().copied())
                        .filter(|c| !primary_parents.contains(c))
                        .collect();
                    combined_groups.sort_unstable();
                    combined_groups.dedup();
                    if combined_groups.len() > primary.elim_coords.len()
                        && combined_groups.len() < dim
                        && let Some(merged) =
                            certify_schur_block(graph, &combined_groups, &mut cache, true)
                    {
                        push_unique_schur_block(&mut out, merged);
                    }
                }
            }
        }
    }
    out
}

/// Symbolic precision accumulator collecting both base upper-triangular entries (e.g.
/// hoisted `LinearGaussian` `X^T X / sigma^2`) and unmerged rank-1 quadratic factors
/// `weight(u) * (sum_k coeff_k(u) w_k)^2`.
struct SparsePrecision {
    tape: LocalTape,
    /// Per upper-triangular entry `(i, j)` (`i <= j`), map from tape node id to scalar weight.
    /// Used for diagonal blocks and for non-rank-1 base entries (`LinearGaussian`).
    diag_entries: BTreeMap<(usize, usize), BTreeMap<u32, f64>>,
    base_entries: BTreeMap<(usize, usize), BTreeMap<u32, f64>>,
    rank1_factors: Vec<SymbolicQuadFactor>,
}

impl SparsePrecision {
    fn new() -> Self {
        Self {
            tape: LocalTape::new(),
            diag_entries: BTreeMap::new(),
            base_entries: BTreeMap::new(),
            rank1_factors: Vec::new(),
        }
    }

    fn add_base_weighted(&mut self, i: usize, j: usize, weight: f64, term: &Expr) -> bool {
        if !weight.is_finite() {
            return false;
        }
        if weight == 0.0 {
            return true;
        }
        let key = (i.min(j), i.max(j));
        if !self.base_entries.contains_key(&key)
            && self.base_entries.len() >= MAX_SYMBOLIC_SPARSE_ENTRIES
        {
            return false;
        }
        let id = self.tape.push_expr(&simplify_expr(term));
        *self
            .base_entries
            .entry(key)
            .or_default()
            .entry(id)
            .or_default() += weight;
        if i == j {
            *self
                .diag_entries
                .entry(key)
                .or_default()
                .entry(id)
                .or_default() += weight;
        }
        true
    }

    /// Accumulate a positive-semidefinite rank-1 quadratic factor
    /// `scale * (sum_a c_a w_{k_a})^2`.
    fn add_rank1(&mut self, coeffs: &[(usize, Expr)], scale: &Expr) -> bool {
        if coeffs.is_empty() {
            return true;
        }
        if coeffs.len() == 1 {
            let (k, ref c) = coeffs[0];
            let term = simplify_expr(&(scale.clone() * c.clone().square()));
            let id = self.tape.push_expr(&term);
            *self
                .diag_entries
                .entry((k, k))
                .or_default()
                .entry(id)
                .or_default() += 1.0;
        }
        if self.rank1_factors.len() >= MAX_SYMBOLIC_RANK1_FACTORS {
            return false;
        }
        let weight = CompiledScalarExpr::from_expr(&simplify_expr(scale));
        let terms = coeffs
            .iter()
            .map(|(k, c)| (*k, CompiledScalarExpr::from_expr(&simplify_expr(c))))
            .collect();
        self.rank1_factors
            .push(SymbolicQuadFactor { weight, terms });
        true
    }

    fn build_entry(tape: &LocalTape, counts: &BTreeMap<u32, f64>) -> CompiledScalarExpr {
        let sum = counts.iter().fold(Expr::c(0.0), |acc, (&id, &n)| {
            if n == 0.0 {
                acc
            } else {
                acc + Expr::c(n) * tape.to_expr(id)
            }
        });
        CompiledScalarExpr::from_expr(&simplify_expr(&sum))
    }

    fn finish_diag(self, elim_dim: usize) -> Vec<CompiledScalarExpr> {
        let empty = BTreeMap::new();
        (0..elim_dim)
            .map(|k| {
                let counts = self.diag_entries.get(&(k, k)).unwrap_or(&empty);
                Self::build_entry(&self.tape, counts)
            })
            .collect()
    }

    fn finish_sparse(self) -> SymbolicSparsePrec {
        let base_entries = self
            .base_entries
            .iter()
            .filter_map(|(&(i, j), counts)| {
                if counts.values().all(|&n| n == 0.0) {
                    return None;
                }
                Some((i, j, Self::build_entry(&self.tape, counts)))
            })
            .collect();
        SymbolicSparsePrec {
            base_entries,
            rank1_factors: self.rank1_factors,
        }
    }
}

#[allow(clippy::too_many_lines)]
fn record_spd_expr_clause(
    coeffs: &[(usize, Expr)],
    has_positive_quad_diag: &mut [bool],
    solo_diag_spd: &mut [bool],
    spd_clauses: &mut Vec<Vec<usize>>,
) {
    let mut active = Vec::with_capacity(coeffs.len());
    let mut all_proven_nonzero = true;
    for (k, c) in coeffs {
        if c.as_const() == Some(0.0) {
            continue;
        }
        if prove_strictly_positive(c) || prove_strictly_negative(c) {
            has_positive_quad_diag[*k] = true;
            active.push(*k);
        } else {
            all_proven_nonzero = false;
        }
    }
    if !all_proven_nonzero {
        return;
    }
    active.sort_unstable();
    active.dedup();
    if active.len() == 1 {
        solo_diag_spd[active[0]] = true;
    } else if active.len() >= 2 {
        spd_clauses.push(active);
    }
}

pub(super) fn certify_schur_block(
    graph: &FactorGraph,
    elim_coords: &[usize],
    cache: &mut SchurFactorCache,
    compute_diag_prec: bool,
) -> Option<CertifiedSchurBlock> {
    let dim = graph.dim();
    let elim_dim = elim_coords.len();
    if elim_dim == 0 || elim_dim > dim {
        return None;
    }
    let core_dim = dim - elim_dim;
    let max_block_dim = DEFAULT_MAX_SCHUR_BLOCK_DIM.max(u32::try_from(dim).unwrap_or(u32::MAX));
    if v06_schur_block_dims_valid(
        u32::try_from(dim).ok()?,
        u32::try_from(core_dim).ok()?,
        u32::try_from(elim_dim).ok()?,
        max_block_dim,
    ) != 1
    {
        return None;
    }

    let mut coord_to_local: Vec<Option<usize>> = vec![None; dim];
    for (local, &c) in elim_coords.iter().enumerate() {
        coord_to_local[c] = Some(local);
    }
    let mut core_coords = Vec::with_capacity(core_dim);
    let mut core_pos: Vec<Option<usize>> = vec![None; dim];
    for c in 0..dim {
        if coord_to_local[c].is_none() {
            core_pos[c] = Some(core_coords.len());
            core_coords.push(c);
        }
    }

    let SchurFactorCache {
        cont_slot_to_unc,
        expr_factors,
        factor_stamp,
        factor_stamp_ctr,
        term_stamp,
        term_stamp_ctr,
    } = cache;
    let w_index =
        |s: usize| -> Option<usize> { cont_slot_to_unc[s].and_then(|c| coord_to_local[c]) };
    let is_w = |s: usize| w_index(s).is_some();

    // Gather touching factors in ascending index order via `graph.factors_of_coord`.
    *factor_stamp_ctr += 1;
    let f_stamp = *factor_stamp_ctr;
    let mut touching_factors: Vec<usize> = Vec::new();
    for &c in elim_coords {
        for &fi in graph.factors_of_coord(c) {
            if factor_stamp[fi] != f_stamp {
                factor_stamp[fi] = f_stamp;
                touching_factors.push(fi);
            }
        }
    }
    touching_factors.sort_unstable();

    // Check Astra §2.1: zero opaque factors may touch any coordinate in `elim_coords`.
    let has_opaque_touching = touching_factors.iter().any(|&fi| {
        matches!(
            graph.factors()[fi].kind,
            FactorKind::OpaqueLeaf(_) | FactorKind::CompiledOpaque(_)
        )
    });

    let mut has_structural_cert = true;
    let mut precision_spd_ok = true;
    let mut non_diag_terms_psd = true;
    let mut has_positive_quad_diag = vec![false; elim_dim];
    let mut solo_diag_spd = vec![false; elim_dim];
    let mut spd_clauses: Vec<Vec<usize>> = Vec::new();
    let mut prec_acc = compute_diag_prec.then(SparsePrecision::new);

    // Dense bitmatrix for `elim_dim <= 512`, flat off-diagonal list otherwise.
    let use_bitmat = elim_dim <= 512;
    let words = elim_dim.div_ceil(64);
    let mut support_bits: Vec<u64> = if use_bitmat {
        let mut bits = vec![0u64; elim_dim * words];
        for i in 0..elim_dim {
            bits[i * words + (i >> 6)] |= 1u64 << (i & 63);
        }
        bits
    } else {
        Vec::new()
    };
    let mut clique_mask: Vec<u64> = if use_bitmat {
        vec![0u64; words]
    } else {
        Vec::new()
    };
    let mut support_offdiag: Vec<(usize, usize)> = Vec::new();
    let mut prec_parent_core: BTreeSet<usize> = BTreeSet::new();

    let map_unc_to_core = |u_expr: &Expr| -> Option<Expr> {
        let mut slots = Vec::new();
        u_expr.collect_slots(&mut slots);
        if !slots.iter().all(|&unc| core_pos[unc].is_some()) {
            return None;
        }
        Some(u_expr.map_slots(&|unc| core_pos[unc].expect("checked")))
    };
    let unc_expr_in_core = |tape: &LocalTape, node: u32| -> Option<Expr> {
        let u_expr = tape_root_to_unc_expr(graph, tape, node)?;
        map_unc_to_core(&u_expr)
    };

    let mut add_clique = |local_idxs: &[usize]| {
        if local_idxs.len() <= 1 {
            return;
        }
        if use_bitmat {
            clique_mask.fill(0);
            for &j in local_idxs {
                clique_mask[j >> 6] |= 1u64 << (j & 63);
            }
            for &i in local_idxs {
                let row = &mut support_bits[i * words..(i + 1) * words];
                for (r, &m) in row.iter_mut().zip(clique_mask.iter()) {
                    *r |= m;
                }
            }
        } else {
            for (a, &i) in local_idxs.iter().enumerate() {
                for &j in &local_idxs[a + 1..] {
                    support_offdiag.push((i.min(j), i.max(j)));
                }
            }
        }
    };
    let mut record_prec_parents = |slots: &[usize]| {
        for &s in slots {
            for c in graph.scope_of_slots(&[s]) {
                if let Some(ci) = core_pos[c] {
                    prec_parent_core.insert(ci);
                }
            }
        }
    };

    for &fi in &touching_factors {
        let f = &graph.factors()[fi];
        match &f.kind {
            FactorKind::StdNormal if f.args.len() == 1 => {
                let mut tape = f.tape.clone();
                let Some(form) = tape.affine(f.args[0], &w_index) else {
                    has_structural_cert = false;
                    break;
                };
                let locals: Vec<usize> = form.terms.iter().map(|&(k, _)| k).collect();
                let mut coeffs = Vec::with_capacity(form.terms.len());
                let mut all_coeffs_ok = true;
                for &(k, cnode) in &form.terms {
                    if let Some(ce) = unc_expr_in_core(&tape, cnode) {
                        coeffs.push((k, simplify_expr(&ce)));
                    } else {
                        all_coeffs_ok = false;
                    }
                }
                if all_coeffs_ok {
                    record_spd_expr_clause(
                        &coeffs,
                        &mut has_positive_quad_diag,
                        &mut solo_diag_spd,
                        &mut spd_clauses,
                    );
                    if let Some(acc) = prec_acc.as_mut()
                        && !acc.add_rank1(&coeffs, &Expr::c(1.0))
                    {
                        prec_acc = None;
                    }
                } else {
                    prec_acc = None;
                }
                add_clique(&locals);
                for &(_, cnode) in &form.terms {
                    record_prec_parents(&tape.slots_of(cnode));
                }
            }
            FactorKind::Normal if f.args.len() == 3 => {
                if f.tape.depends_on(f.args[2], &is_w) {
                    has_structural_cert = false;
                    break;
                }
                let mut tape = f.tape.clone();
                let Some(fx) = tape.affine(f.args[0], &w_index) else {
                    has_structural_cert = false;
                    break;
                };
                let Some(fm) = tape.affine(f.args[1], &w_index) else {
                    has_structural_cert = false;
                    break;
                };
                let mut locals: Vec<usize> = fx
                    .terms
                    .iter()
                    .chain(fm.terms.iter())
                    .map(|&(k, _)| k)
                    .collect();
                locals.sort_unstable();
                locals.dedup();
                let sig = unc_expr_in_core(&f.tape, f.args[2]).map(|s| simplify_expr(&s));
                let mut coeffs = Vec::with_capacity(locals.len());
                let mut all_coeffs_ok = sig.is_some();
                for &k in &locals {
                    let cx = fx
                        .terms
                        .iter()
                        .find(|&&(j, _)| j == k)
                        .map(|&(_, n)| unc_expr_in_core(&tape, n));
                    let cm = fm
                        .terms
                        .iter()
                        .find(|&&(j, _)| j == k)
                        .map(|&(_, n)| unc_expr_in_core(&tape, n));
                    let coeff_opt = match (cx, cm) {
                        (Some(Some(a)), Some(Some(b))) => Some(simplify_expr(&(a - b))),
                        (Some(Some(a)), None) => Some(simplify_expr(&a)),
                        (None, Some(Some(b))) => Some(simplify_expr(&-b)),
                        _ => None,
                    };
                    if let Some(ce) = coeff_opt {
                        coeffs.push((k, ce));
                    } else {
                        all_coeffs_ok = false;
                    }
                }
                if all_coeffs_ok && let Some(se_s) = sig {
                    if prove_strictly_positive(&se_s) {
                        record_spd_expr_clause(
                            &coeffs,
                            &mut has_positive_quad_diag,
                            &mut solo_diag_spd,
                            &mut spd_clauses,
                        );
                    }
                    if let Some(acc) = prec_acc.as_mut() {
                        let inv_sig2 = simplify_expr(&(Expr::c(1.0) / se_s.square()));
                        if !acc.add_rank1(&coeffs, &inv_sig2) {
                            prec_acc = None;
                        }
                    }
                } else {
                    prec_acc = None;
                }
                add_clique(&locals);
                for &(_, cnode) in fx.terms.iter().chain(fm.terms.iter()) {
                    record_prec_parents(&tape.slots_of(cnode));
                }
                record_prec_parents(&f.tape.slots_of(f.args[2]));
            }
            FactorKind::LinearGaussian(lg) => {
                let noise_start = lg.p
                    + match lg.offset {
                        crate::graph::OffsetKind::None => 0,
                        crate::graph::OffsetKind::Scalar => 1,
                        crate::graph::OffsetKind::PerRow => lg.n,
                    };
                for &na in &f.args[noise_start..] {
                    if f.tape.depends_on(na, &is_w) {
                        has_structural_cert = false;
                        break;
                    }
                    record_prec_parents(&f.tape.slots_of(na));
                }
                if !has_structural_cert {
                    break;
                }
                let mut locals = Vec::new();
                let mut sym_lg_cols: Option<Vec<Option<(usize, f64)>>> = if lg.p
                    <= MAX_SYMBOLIC_LINEAR_GAUSSIAN_P
                    && matches!(lg.noise, crate::graph::NoiseKind::SharedSigma)
                    && matches!(
                        lg.offset,
                        crate::graph::OffsetKind::None | crate::graph::OffsetKind::Scalar
                    )
                    && lg.design.len() == lg.n * lg.p
                {
                    Some(Vec::with_capacity(noise_start))
                } else {
                    None
                };
                for &xa in &f.args[..noise_start] {
                    let mut tape = f.tape.clone();
                    let Some(form) = tape.affine(xa, &w_index) else {
                        has_structural_cert = false;
                        break;
                    };
                    for &(_, cnode) in &form.terms {
                        record_prec_parents(&tape.slots_of(cnode));
                    }
                    if let Some(cols) = sym_lg_cols.as_mut() {
                        match form.terms.as_slice() {
                            [] => cols.push(None),
                            &[(k, cnode)] => {
                                if let Some(val) = unc_expr_in_core(&tape, cnode)
                                    .and_then(|e| simplify_expr(&e).as_const())
                                {
                                    cols.push(Some((k, val)));
                                } else {
                                    sym_lg_cols = None;
                                }
                            }
                            _ => sym_lg_cols = None,
                        }
                    }
                    locals.extend(form.terms.iter().map(|&(k, _)| k));
                }
                if !has_structural_cert {
                    break;
                }
                if let (Some(cols), Some(sig)) = (
                    sym_lg_cols,
                    unc_expr_in_core(&f.tape, f.args[noise_start]).map(|s| simplify_expr(&s)),
                ) {
                    let sig_pos = prove_strictly_positive(&sig);
                    let mut active_cols: Vec<(usize, f64, Option<usize>)> = Vec::new();
                    for (ci, entry) in cols.iter().enumerate() {
                        if let Some((k, scale)) = *entry {
                            let design_col = if ci < lg.p { Some(ci) } else { None };
                            active_cols.push((k, scale, design_col));
                        }
                    }
                    if sig_pos {
                        let mut by_coord: BTreeMap<usize, Vec<(f64, Option<usize>)>> =
                            BTreeMap::new();
                        for &(ka, sa, ca) in &active_cols {
                            by_coord.entry(ka).or_default().push((sa, ca));
                        }
                        let unique_coords = by_coord.len();
                        for (ka, entries) in by_coord {
                            let mut norm_sq = 0.0_f64;
                            for r in 0..lg.n {
                                let mut row_coeff = 0.0_f64;
                                for &(sa, ca) in &entries {
                                    let xa = ca.map_or(1.0, |c| lg.design[r * lg.p + c]);
                                    row_coeff += sa * xa;
                                }
                                norm_sq += row_coeff * row_coeff;
                            }
                            if norm_sq > 0.0 && norm_sq.is_finite() {
                                has_positive_quad_diag[ka] = true;
                                if unique_coords == 1 {
                                    solo_diag_spd[ka] = true;
                                }
                            }
                        }
                    }
                    if let Some(acc) = prec_acc.as_mut() {
                        let inv_sig2 = simplify_expr(&(Expr::c(1.0) / sig.square()));
                        let mut ok = true;
                        for a in 0..active_cols.len() {
                            let (ka, sa, ca) = active_cols[a];
                            for b in a..active_cols.len() {
                                let (kb, sb, cb) = active_cols[b];
                                let mut dot = 0.0_f64;
                                for r in 0..lg.n {
                                    let xa = ca.map_or(1.0, |c| lg.design[r * lg.p + c]);
                                    let xb = cb.map_or(1.0, |c| lg.design[r * lg.p + c]);
                                    dot += xa * xb;
                                }
                                let weight = dot * sa * sb;
                                if !acc.add_base_weighted(ka, kb, weight, &inv_sig2) {
                                    ok = false;
                                    break;
                                }
                            }
                            if !ok {
                                break;
                            }
                        }
                        if !ok {
                            prec_acc = None;
                        }
                    }
                } else {
                    prec_acc = None;
                }
                locals.sort_unstable();
                locals.dedup();
                add_clique(&locals);
            }
            FactorKind::MultiNormalPrec(mvn) => {
                prec_acc = None;
                let d = mvn.d;
                for &pa in &f.args[2 * d..] {
                    if f.tape.depends_on(pa, &is_w) {
                        has_structural_cert = false;
                        break;
                    }
                    record_prec_parents(&f.tape.slots_of(pa));
                }
                if !has_structural_cert {
                    break;
                }
                let mut locals = Vec::new();
                let mut mvn_diag_nonzero = vec![false; elim_dim];
                let prec_has_pos_diag = matches!(
                    mvn.prec,
                    PrecisionKind::Diagonal | PrecisionKind::DenseScaled { .. }
                );
                for j in 0..d {
                    let mut tape = f.tape.clone();
                    let Some(fx) = tape.affine(f.args[j], &w_index) else {
                        has_structural_cert = false;
                        break;
                    };
                    let Some(fm) = tape.affine(f.args[d + j], &w_index) else {
                        has_structural_cert = false;
                        break;
                    };
                    for &(_, cnode) in fx.terms.iter().chain(fm.terms.iter()) {
                        record_prec_parents(&tape.slots_of(cnode));
                    }
                    let mut comp_locals: Vec<usize> = fx
                        .terms
                        .iter()
                        .chain(fm.terms.iter())
                        .map(|&(k, _)| k)
                        .collect();
                    comp_locals.sort_unstable();
                    comp_locals.dedup();
                    if prec_has_pos_diag {
                        for &k in &comp_locals {
                            let cx = fx
                                .terms
                                .iter()
                                .find(|&&(jj, _)| jj == k)
                                .map(|&(_, n)| unc_expr_in_core(&tape, n));
                            let cm = fm
                                .terms
                                .iter()
                                .find(|&&(jj, _)| jj == k)
                                .map(|&(_, n)| unc_expr_in_core(&tape, n));
                            let coeff_opt = match (cx, cm) {
                                (Some(Some(a)), Some(Some(b))) => Some(simplify_expr(&(a - b))),
                                (Some(Some(a)), None) => Some(simplify_expr(&a)),
                                (None, Some(Some(b))) => Some(simplify_expr(&-b)),
                                _ => None,
                            };
                            if let Some(ce) = coeff_opt
                                && (prove_strictly_positive(&ce) || prove_strictly_negative(&ce))
                            {
                                mvn_diag_nonzero[k] = true;
                            }
                        }
                    }
                    locals.extend(comp_locals);
                }
                if !has_structural_cert {
                    break;
                }
                locals.sort_unstable();
                locals.dedup();
                if locals.len() > 1 || !matches!(mvn.prec, PrecisionKind::Diagonal) {
                    non_diag_terms_psd = false;
                }
                if prec_has_pos_diag {
                    for (k, &ok) in mvn_diag_nonzero.iter().enumerate() {
                        if ok {
                            has_positive_quad_diag[k] = true;
                        }
                    }
                }
                add_clique(&locals);
            }
            FactorKind::Expression if f.args.len() == 1 => {
                if expr_factors[fi].is_none() {
                    expr_factors[fi] = Some(SchurFactorCache::parse_expr_factor(
                        cont_slot_to_unc,
                        graph,
                        fi,
                    ));
                }
                let parsed = expr_factors[fi].as_ref().expect("cached");
                let ParsedExprFactor::Parsed {
                    sq_terms,
                    non_sq_terms,
                    weight_cont_coords,
                    sq_by_coord,
                    non_sq_by_coord,
                } = parsed
                else {
                    has_structural_cert = false;
                    break;
                };

                if elim_coords.iter().any(|c| weight_cont_coords.contains(c)) {
                    has_structural_cert = false;
                    break;
                }

                // Gather indices of squared and non-squared terms touching `elim_coords`.
                let mut active_sq: Vec<usize> = Vec::new();
                let mut active_non_sq: Vec<usize> = Vec::new();
                if elim_dim == 1 {
                    let c = elim_coords[0];
                    if let Some(list) = sq_by_coord.get(&c) {
                        active_sq.extend_from_slice(list);
                    }
                    if let Some(list) = non_sq_by_coord.get(&c) {
                        active_non_sq.extend_from_slice(list);
                    }
                } else {
                    let max_t = sq_terms.len().max(non_sq_terms.len());
                    if term_stamp.len() < max_t {
                        term_stamp.resize(max_t, 0);
                    }
                    *term_stamp_ctr += 1;
                    let ts = *term_stamp_ctr;
                    for &c in elim_coords {
                        if let Some(list) = sq_by_coord.get(&c) {
                            for &ti in list {
                                if term_stamp[ti] != ts {
                                    term_stamp[ti] = ts;
                                    active_sq.push(ti);
                                }
                            }
                        }
                    }
                    active_sq.sort_unstable();

                    *term_stamp_ctr += 1;
                    let ts2 = *term_stamp_ctr;
                    for &c in elim_coords {
                        if let Some(list) = non_sq_by_coord.get(&c) {
                            for &ti in list {
                                if term_stamp[ti] != ts2 {
                                    term_stamp[ti] = ts2;
                                    active_non_sq.push(ti);
                                }
                            }
                        }
                    }
                    active_non_sq.sort_unstable();
                }

                for &ti in &active_sq {
                    let sq = &sq_terms[ti];
                    if !sq.weight_strictly_neg {
                        precision_spd_ok = false;
                    }
                    if let Some(joint_terms) = &sq.joint_cont_affine {
                        let mut locals: Vec<usize> = Vec::new();
                        let mut active_jts: Vec<(usize, &JointContTerm)> = Vec::new();
                        for jt in joint_terms {
                            if let Some(k) = coord_to_local[jt.unc_coord] {
                                locals.push(k);
                                active_jts.push((k, jt));
                                record_prec_parents(&jt.cnode_slots);
                            }
                        }
                        if active_jts.len() == 1
                            && prec_acc.is_none()
                            && solo_diag_spd[active_jts[0].0]
                        {
                            // Already certified solo SPD and symbolic precision expressions
                            // are not needed; avoid redundant `map_unc_to_core` clones.
                        } else {
                            let w_in_core = sq.weight_unc_expr.as_ref().and_then(map_unc_to_core);
                            let mut coeffs: Vec<(usize, Expr)> =
                                Vec::with_capacity(active_jts.len());
                            let mut all_coeffs_ok = w_in_core.is_some();
                            for &(k, jt) in &active_jts {
                                if let Some(ce) =
                                    jt.cnode_unc_expr.as_ref().and_then(map_unc_to_core)
                                {
                                    coeffs.push((k, ce));
                                } else {
                                    all_coeffs_ok = false;
                                }
                            }
                            if all_coeffs_ok && let Some(we) = w_in_core {
                                if sq.weight_strictly_neg {
                                    for &(k, jt) in &active_jts {
                                        if jt.cnode_strict_sign {
                                            has_positive_quad_diag[k] = true;
                                        }
                                    }
                                    if !active_jts.is_empty()
                                        && active_jts.iter().all(|(_, jt)| jt.cnode_strict_sign)
                                    {
                                        let mut clause: Vec<usize> =
                                            active_jts.iter().map(|&(k, _)| k).collect();
                                        clause.sort_unstable();
                                        clause.dedup();
                                        if clause.len() == 1 {
                                            solo_diag_spd[clause[0]] = true;
                                        } else if clause.len() >= 2 {
                                            spd_clauses.push(clause);
                                        }
                                    }
                                }
                                if let Some(acc) = prec_acc.as_mut() {
                                    let neg_two_we = simplify_expr(&(Expr::c(-2.0) * we));
                                    if !acc.add_rank1(&coeffs, &neg_two_we) {
                                        prec_acc = None;
                                    }
                                }
                            } else {
                                prec_acc = None;
                            }
                        }
                        add_clique(&locals);
                        record_prec_parents(&sq.weight_slots);
                    } else {
                        let mut tape = sq.payload_tape.clone();
                        let Some(form) = tape.affine(sq.payload_root, &w_index) else {
                            has_structural_cert = false;
                            break;
                        };
                        let locals: Vec<usize> = form.terms.iter().map(|&(k, _)| k).collect();
                        let w_in_core = sq.weight_unc_expr.as_ref().and_then(map_unc_to_core);
                        let mut coeffs = Vec::with_capacity(form.terms.len());
                        let mut all_coeffs_ok = w_in_core.is_some();
                        for &(k, cnode) in &form.terms {
                            if let Some(ce) = unc_expr_in_core(&tape, cnode) {
                                coeffs.push((k, simplify_expr(&ce)));
                            } else {
                                all_coeffs_ok = false;
                            }
                        }
                        if all_coeffs_ok && let Some(we) = w_in_core {
                            if sq.weight_strictly_neg {
                                record_spd_expr_clause(
                                    &coeffs,
                                    &mut has_positive_quad_diag,
                                    &mut solo_diag_spd,
                                    &mut spd_clauses,
                                );
                            }
                            if let Some(acc) = prec_acc.as_mut() {
                                let neg_two_we = simplify_expr(&(Expr::c(-2.0) * we));
                                if !acc.add_rank1(&coeffs, &neg_two_we) {
                                    prec_acc = None;
                                }
                            }
                        } else {
                            prec_acc = None;
                        }
                        add_clique(&locals);
                        record_prec_parents(&sq.weight_slots);
                        for &(_, cnode) in &form.terms {
                            record_prec_parents(&tape.slots_of(cnode));
                        }
                    }
                }
                if !has_structural_cert {
                    break;
                }
                for &ti in &active_non_sq {
                    let nsq = &non_sq_terms[ti];
                    if nsq.joint_cont_affine {
                        continue;
                    }
                    let mut tape = nsq.tape.clone();
                    if tape.affine(nsq.root, &w_index).is_none() {
                        has_structural_cert = false;
                        break;
                    }
                }
                if !has_structural_cert {
                    break;
                }
            }
            _ => {
                has_structural_cert = false;
                break;
            }
        }
    }

    let support_pairs: Vec<(usize, usize)> = if use_bitmat {
        let mut pairs = Vec::with_capacity(elim_dim);
        for i in 0..elim_dim {
            let row = &support_bits[i * words..(i + 1) * words];
            let start_w = i >> 6;
            for (w_off, &word_raw) in row[start_w..].iter().enumerate() {
                let w = start_w + w_off;
                let mut bits = word_raw;
                if w == start_w {
                    bits &= !0u64 << (i & 63);
                }
                while bits != 0 {
                    let tz = bits.trailing_zeros() as usize;
                    let j = (w << 6) + tz;
                    if j < elim_dim {
                        pairs.push((i, j));
                    }
                    bits &= bits - 1;
                }
            }
        }
        pairs
    } else {
        support_offdiag.reserve(elim_dim);
        for i in 0..elim_dim {
            support_offdiag.push((i, i));
        }
        support_offdiag.sort_unstable();
        support_offdiag.dedup();
        support_offdiag
    };
    let is_diagonal = support_pairs.len() == elim_dim;

    // Separate structural eligibility from established SPD: for diagonal blocks positive
    // quadratic diagonals suffice; for non-diagonal blocks require every off-diagonal term
    // to be provably PSD and every coordinate to be grounded by triangular unit propagation
    // from strictly positive solo diagonal terms through strictly-positive-weight affine
    // clauses with provably nonzero coefficients (generalizing 2-variable edges to full-rank
    // triangular factors such as Thin-QR `R_ast^{-1} @ theta` priors).
    let mut grounded_spd = solo_diag_spd;
    if !is_diagonal && non_diag_terms_psd && !spd_clauses.is_empty() {
        let mut remaining: Vec<usize> = spd_clauses.iter().map(Vec::len).collect();
        let mut coord_to_clauses: Vec<Vec<usize>> = vec![Vec::new(); elim_dim];
        for (ci, clause) in spd_clauses.iter().enumerate() {
            for &k in clause {
                coord_to_clauses[k].push(ci);
            }
        }
        let mut queue: VecDeque<usize> = grounded_spd
            .iter()
            .enumerate()
            .filter_map(|(i, &ok)| ok.then_some(i))
            .collect();
        while let Some(v) = queue.pop_front() {
            for &ci in &coord_to_clauses[v] {
                remaining[ci] = remaining[ci].saturating_sub(1);
                if remaining[ci] == 1
                    && let Some(&u) = spd_clauses[ci].iter().find(|&&k| !grounded_spd[k])
                {
                    grounded_spd[u] = true;
                    queue.push_back(u);
                }
            }
        }
    }
    let precision_spd_certified = precision_spd_ok
        && if is_diagonal {
            has_positive_quad_diag.iter().all(|&ok| ok)
        } else {
            non_diag_terms_psd && grounded_spd.iter().all(|&ok| ok)
        };

    if v06_ir_pass_admit_structural(
        u32::from(has_structural_cert),
        u32::from(has_opaque_touching),
        u32::from(precision_spd_certified),
    ) != 1
    {
        return None;
    }

    let mut adj = vec![Vec::new(); elim_dim];
    for &(a, b) in &support_pairs {
        if a != b {
            adj[a].push(b);
            adj[b].push(a);
        }
    }
    let (cpr_colors, n_colors) = greedy_distance2_coloring(&adj);

    // O(V + E) closed-neighborhood CPR verification (invoking `v06_cpr_color_conflict` on any collision).
    if !verify_cpr_coloring(&adj, &cpr_colors) {
        return None;
    }

    let (diag_prec_exprs, sparse_prec_exprs) = match prec_acc {
        Some(acc) if is_diagonal => (Some(acc.finish_diag(elim_dim)), None),
        Some(acc) => {
            let sp = acc.finish_sparse();
            let mut touched = vec![false; elim_dim];
            for &(r, c, _) in &sp.base_entries {
                if r == c {
                    touched[r] = true;
                }
            }
            for f in &sp.rank1_factors {
                for &(k, _) in &f.terms {
                    touched[k] = true;
                }
            }
            if touched.iter().all(|&ok| ok) {
                (None, Some(sp))
            } else {
                (None, None)
            }
        }
        None => (None, None),
    };

    // Always union core variable dependencies directly from symbolic precision expressions
    // so precision parents can never be silently omitted.
    if let Some(exprs) = &diag_prec_exprs {
        for expr in exprs {
            for &ci in &expr.deps {
                prec_parent_core.insert(ci);
            }
        }
    }
    if let Some(sp) = &sparse_prec_exprs {
        for (_, _, expr) in &sp.base_entries {
            for &ci in &expr.deps {
                prec_parent_core.insert(ci);
            }
        }
        for f in &sp.rank1_factors {
            for &ci in &f.weight.deps {
                prec_parent_core.insert(ci);
            }
            for (_, expr) in &f.terms {
                for &ci in &expr.deps {
                    prec_parent_core.insert(ci);
                }
            }
        }
    }

    Some(CertifiedSchurBlock {
        elim_coords: elim_coords.to_vec(),
        core_coords,
        support_pairs,
        cpr_colors,
        n_colors,
        prec_parent_core_indices: prec_parent_core.into_iter().collect(),
        is_diagonal,
        diag_prec_exprs,
        sparse_prec_exprs,
        requires_affine_peel: false,
        precision_spd_certified,
    })
}

fn greedy_distance2_coloring(adj: &[Vec<usize>]) -> (Vec<usize>, usize) {
    let n = adj.len();
    let mut colors = vec![usize::MAX; n];
    let mut forbidden = vec![usize::MAX; n + 1];
    let mut n_colors = 0;
    for v in 0..n {
        let mut used_forbidden = 0usize;
        for &w in &adj[v] {
            let cw = colors[w];
            if cw != usize::MAX && forbidden[cw] != v {
                forbidden[cw] = v;
                used_forbidden += 1;
            }
        }
        if used_forbidden < n_colors {
            'outer: for &w in &adj[v] {
                for &x in &adj[w] {
                    if x != v {
                        let cx = colors[x];
                        if cx != usize::MAX && forbidden[cx] != v {
                            forbidden[cx] = v;
                            used_forbidden += 1;
                            if used_forbidden == n_colors {
                                break 'outer;
                            }
                        }
                    }
                }
            }
        }
        let c = if used_forbidden == n_colors {
            n_colors
        } else {
            let mut c = 0;
            while c < forbidden.len() && forbidden[c] == v {
                c += 1;
            }
            c
        };
        colors[v] = c;
        n_colors = n_colors.max(c + 1);
    }
    (colors, n_colors)
}

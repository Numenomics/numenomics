//! Structural analysis: exact Hessian sparsity, greedy colorings, plate detection.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use super::{FactorGraph, Plate};
use crate::schema::{SupportConstraint, VarType};

/// A plate family detected for a single replicated [`VarBlock`](super::VarBlock),
/// preserving crossed random-effects structure (e.g. subjects × items).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlateFamily {
    /// Index of the replicated block in `FactorGraph::blocks`.
    pub block_id: usize,
    /// Name of the replicated block.
    pub block_name: String,
    /// Plates within this block (grouped by per-instance coordinate count).
    pub plates: Vec<Plate>,
    /// Indices of other replicated blocks that co-occur with this block in factors.
    pub crossed_with: Vec<usize>,
}

/// Per-replicated-block plate decomposition of a [`FactorGraph`].
///
/// Unlike [`FactorGraph::detect_plates`], which unions all replicated coordinates that
/// co-occur in a factor (collapsing crossed designs into one component), this structure
/// keeps each replicated block's plates separate so its instances are conditionally
/// independent given the other blocks and `global_vars`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CrossedPlateStructure {
    /// One family per replicated block that has at least one unconstrained coordinate.
    pub families: Vec<PlateFamily>,
    /// Global (non-replicated) unconstrained coordinates.
    pub global_vars: Vec<usize>,
}

/// Exact structural Hessian sparsity pattern over unconstrained coordinates.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HessianSparsity {
    /// Dimension.
    pub n: usize,
    /// Sorted off-diagonal neighbours of each coordinate.
    pub adjacency: Vec<Vec<usize>>,
}

/// A vertex coloring of the sparsity graph.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Coloring {
    /// Color of each coordinate.
    pub colors: Vec<usize>,
    /// Number of colors used.
    pub n_colors: usize,
}

impl HessianSparsity {
    /// Number of structural nonzeros (including the diagonal).
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.n + self.adjacency.iter().map(Vec::len).sum::<usize>()
    }

    /// `true` if `(i, j)` is a structural nonzero.
    #[must_use]
    pub fn contains(&self, i: usize, j: usize) -> bool {
        i == j || self.adjacency[i].binary_search(&j).is_ok()
    }

    /// Greedy distance-2 coloring: same-colored columns are structurally orthogonal, so a
    /// Hessian (or Jacobian) is recovered directly from one compressed HVP per color.
    #[must_use]
    pub fn distance2_coloring(&self) -> Coloring {
        let mut colors = vec![usize::MAX; self.n];
        let mut mark = vec![usize::MAX; self.n + 1];
        let mut n_colors = 0;
        for v in 0..self.n {
            for &w in &self.adjacency[v] {
                if colors[w] != usize::MAX {
                    mark[colors[w]] = v;
                }
                for &x in &self.adjacency[w] {
                    if x != v && colors[x] != usize::MAX {
                        mark[colors[x]] = v;
                    }
                }
            }
            let c = mark.iter().position(|&m| m != v).unwrap_or(mark.len());
            colors[v] = c;
            n_colors = n_colors.max(c + 1);
        }
        Coloring { colors, n_colors }
    }

    /// Greedy symmetric **star** coloring (`chromatic_coloring`): a proper coloring in which
    /// every path on four vertices uses at least three colors, enabling direct symmetric
    /// Hessian recovery. Plate-local coordinates can share colors across instances even
    /// when coupled through global coordinates (arrowhead structure).
    #[must_use]
    pub fn chromatic_coloring(&self) -> Coloring {
        use std::collections::HashMap;
        use std::hash::{BuildHasherDefault, Hasher};

        #[derive(Default)]
        struct UsizeHasher(u64);
        impl Hasher for UsizeHasher {
            fn finish(&self) -> u64 {
                self.0 ^ (self.0 >> 32)
            }
            fn write(&mut self, bytes: &[u8]) {
                for &b in bytes {
                    self.write_u64(u64::from(b));
                }
            }
            fn write_u64(&mut self, x: u64) {
                self.0 = (self.0.rotate_left(5) ^ x).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            }
            fn write_usize(&mut self, x: usize) {
                self.write_u64(x as u64);
            }
        }
        type ColorMap = HashMap<usize, u32, BuildHasherDefault<UsizeHasher>>;

        /// Inline-first multiplicity counter for a vertex's already-colored neighbors.
        /// Keeps low-degree vertices (trees, grids, arrowhead leaves) heap-allocation-free
        /// while giving `O(1)` multiplicity lookups for high-degree hubs.
        enum NbrColorCounts {
            Inline { len: u8, entries: [(usize, u32); 4] },
            Map(ColorMap),
        }

        impl Default for NbrColorCounts {
            fn default() -> Self {
                Self::Inline {
                    len: 0,
                    entries: [(0, 0); 4],
                }
            }
        }

        impl NbrColorCounts {
            #[inline]
            fn increment(&mut self, color: usize) {
                match self {
                    Self::Inline { len, entries } => {
                        let n = usize::from(*len);
                        for entry in entries.iter_mut().take(n) {
                            if entry.0 == color {
                                entry.1 += 1;
                                return;
                            }
                        }
                        if n < 4 {
                            entries[n] = (color, 1);
                            *len += 1;
                        } else {
                            let mut map = ColorMap::with_capacity_and_hasher(
                                8,
                                BuildHasherDefault::default(),
                            );
                            for &(k, cnt) in entries.iter() {
                                map.insert(k, cnt);
                            }
                            map.insert(color, 1);
                            *self = Self::Map(map);
                        }
                    }
                    Self::Map(map) => {
                        *map.entry(color).or_insert(0) += 1;
                    }
                }
            }

            #[inline]
            fn count(&self, color: usize) -> u32 {
                match self {
                    Self::Inline { len, entries } => {
                        for &(k, cnt) in entries.iter().take(usize::from(*len)) {
                            if k == color {
                                return cnt;
                            }
                        }
                        0
                    }
                    Self::Map(map) => map.get(&color).copied().unwrap_or(0),
                }
            }
        }

        let n = self.n;
        let adj = &self.adjacency;
        let mut colors = vec![usize::MAX; n];
        let mut forbidden = vec![usize::MAX; n + 1];
        let mut color_stamp = vec![usize::MAX; n + 1];
        let mut color_count = vec![0u32; n + 1];
        let mut nbr_counts: Vec<NbrColorCounts> =
            (0..n).map(|_| NbrColorCounts::default()).collect();
        let mut n_colors = 0;

        for v in 0..n {
            // Distance-1 forbidding + neighbor color multiplicity counting on `adj[v]`.
            for &w in &adj[v] {
                let cw = colors[w];
                if cw != usize::MAX {
                    forbidden[cw] = v;
                    if color_stamp[cw] == v {
                        color_count[cw] += 1;
                    } else {
                        color_stamp[cw] = v;
                        color_count[cw] = 1;
                    }
                }
            }
            for &w in &adj[v] {
                let cw = colors[w];
                if cw == usize::MAX {
                    continue;
                }
                // Endpoint case v - w - x - y with colors (c, a, c, a):
                // by star-coloring multiplicity equivalence, `∃ y ∈ adj[x] \ {w}, colors[y] == cw`
                // iff `nbr_counts[x].count(cw) >= 2`.
                for &x in &adj[w] {
                    let cx = colors[x];
                    if x == v || cx == usize::MAX || forbidden[cx] == v {
                        continue;
                    }
                    if nbr_counts[x].count(cw) >= 2 {
                        forbidden[cx] = v;
                    }
                }
                // Interior case w' - v - w - y with colors (a, c, a, c):
                // scan `adj[w]` at most once per `w ∈ adj[v]` whose color `cw` appears >= 2 times
                // in `adj[v]`.
                if color_count[cw] >= 2 {
                    for &y in &adj[w] {
                        if y != v && colors[y] != usize::MAX {
                            forbidden[colors[y]] = v;
                        }
                    }
                }
            }
            let mut c = 0;
            while c < forbidden.len() && forbidden[c] == v {
                c += 1;
            }
            colors[v] = c;
            n_colors = n_colors.max(c + 1);
            for &u in &adj[v] {
                nbr_counts[u].increment(c);
            }
        }
        Coloring { colors, n_colors }
    }

    /// Verify the star-coloring properties (proper + no bicolored path on four vertices).
    #[must_use]
    pub fn is_star_coloring(&self, c: &Coloring) -> bool {
        let adj = &self.adjacency;
        for v in 0..self.n {
            for &w in &adj[v] {
                if c.colors[v] == c.colors[w] {
                    return false;
                }
                for &x in &adj[w] {
                    if x == v || c.colors[x] != c.colors[v] {
                        continue;
                    }
                    for &y in &adj[x] {
                        if y != w && y != v && c.colors[y] == c.colors[w] {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }

    /// Verify the distance-2 property.
    #[must_use]
    pub fn is_distance2_coloring(&self, c: &Coloring) -> bool {
        let adj = &self.adjacency;
        (0..self.n).all(|v| {
            adj[v].iter().all(|&w| {
                c.colors[v] != c.colors[w]
                    && adj[w].iter().all(|&x| x == v || c.colors[x] != c.colors[v])
            })
        })
    }
}

impl FactorGraph {
    /// Exact structural Hessian sparsity: coordinates interact iff they share a factor scope
    /// or a non-separable log-Jacobian (simplex blocks).
    #[must_use]
    pub fn hessian_sparsity(&self) -> HessianSparsity {
        let n = self.n_unc;
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut clique = |scope: &[usize]| {
            for (a, &i) in scope.iter().enumerate() {
                for &j in &scope[a + 1..] {
                    adj[i].push(j);
                    adj[j].push(i);
                }
            }
        };
        for f in &self.factors {
            clique(&f.scope);
        }
        for b in &self.blocks {
            if matches!(b.ty, VarType::Constrained(SupportConstraint::Simplex)) {
                let coords: Vec<usize> = b.coords().collect();
                clique(&coords);
            }
        }
        for a in &mut adj {
            a.sort_unstable();
            a.dedup();
        }
        HessianSparsity { n, adjacency: adj }
    }

    /// Detect conditionally independent plates: connected components of the replicated-block
    /// coordinates under factor co-occurrence, grouped by instance signature.
    pub fn detect_plates(&mut self) -> &[Plate] {
        self.plates = self.compute_plates();
        &self.plates
    }

    /// Compute plates without mutating or cloning `self`.
    pub(crate) fn compute_plates(&self) -> Vec<Plate> {
        let n = self.n_unc;
        let mut replicated = vec![false; n];
        for b in &self.blocks {
            if b.replicated {
                for c in b.coords() {
                    replicated[c] = true;
                }
            }
        }
        let mut parent: Vec<usize> = (0..n).collect();
        fn find(p: &mut [usize], mut x: usize) -> usize {
            while p[x] != x {
                p[x] = p[p[x]];
                x = p[x];
            }
            x
        }
        for f in &self.factors {
            let local: Vec<usize> = f.scope.iter().copied().filter(|&c| replicated[c]).collect();
            for w in local.windows(2) {
                let (a, b) = (find(&mut parent, w[0]), find(&mut parent, w[1]));
                if a != b {
                    parent[a] = b;
                }
            }
        }
        let mut comps: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for c in (0..n).filter(|&c| replicated[c]) {
            let r = find(&mut parent, c);
            comps.entry(r).or_default().push(c);
        }
        let mut coord_comp = vec![usize::MAX; n];
        let comp_list: Vec<Vec<usize>> = comps.into_values().collect();
        for (k, comp) in comp_list.iter().enumerate() {
            for &c in comp {
                coord_comp[c] = k;
            }
        }
        let mut inst_factors: Vec<Vec<usize>> = vec![Vec::new(); comp_list.len()];
        let mut inst_shared: Vec<Vec<usize>> = vec![Vec::new(); comp_list.len()];
        for (fi, f) in self.factors.iter().enumerate() {
            let mut ks: Vec<usize> = f
                .scope
                .iter()
                .filter(|&&c| replicated[c])
                .map(|&c| coord_comp[c])
                .collect();
            ks.sort_unstable();
            ks.dedup();
            for &k in &ks {
                inst_factors[k].push(fi);
                inst_shared[k].extend(f.scope.iter().copied().filter(|&c| !replicated[c]));
            }
        }
        // Group instances by signature (sizes per block).
        let mut groups: BTreeMap<Vec<(usize, usize)>, Vec<usize>> = BTreeMap::new();
        for (k, comp) in comp_list.iter().enumerate() {
            let mut sig: BTreeMap<usize, usize> = BTreeMap::new();
            for &c in comp {
                *sig.entry(self.block_of_coord(c).0).or_default() += 1;
            }
            groups.entry(sig.into_iter().collect()).or_default().push(k);
        }
        groups
            .into_values()
            .enumerate()
            .map(|(id, ks)| {
                let mut shared: Vec<usize> = ks
                    .iter()
                    .flat_map(|&k| inst_shared[k].iter().copied())
                    .collect();
                shared.sort_unstable();
                shared.dedup();
                Plate {
                    id,
                    count: ks.len(),
                    local_vars: ks.iter().map(|&k| comp_list[k].clone()).collect(),
                    shared_vars: shared,
                    instance_factors: ks.iter().map(|&k| inst_factors[k].clone()).collect(),
                }
            })
            .collect()
    }

    /// Detect per-replicated-block plate families, preserving crossed random-effects
    /// structure (e.g. subject × item) where members of one replicated block are
    /// conditionally independent given the other replicated blocks and global parameters.
    #[must_use]
    pub fn detect_plate_families(&self) -> CrossedPlateStructure {
        let mut global_vars = Vec::new();
        for b in &self.blocks {
            if !b.replicated {
                global_vars.extend(b.coords());
            }
        }
        let mut families = Vec::new();
        for (bi, b) in self.blocks.iter().enumerate() {
            if !b.replicated || b.unc_dim == 0 {
                continue;
            }
            let u0 = b.unc_offset;
            let d = b.unc_dim;
            let mut parent: Vec<usize> = (0..d).collect();
            fn find(p: &mut [usize], mut x: usize) -> usize {
                while p[x] != x {
                    p[x] = p[p[x]];
                    x = p[x];
                }
                x
            }
            if matches!(b.ty, VarType::Constrained(SupportConstraint::Simplex)) {
                for k in 1..d {
                    let (a, c) = (find(&mut parent, 0), find(&mut parent, k));
                    if a != c {
                        parent[a] = c;
                    }
                }
            } else {
                for f in &self.factors {
                    let local: Vec<usize> = f
                        .scope
                        .iter()
                        .copied()
                        .filter(|&c| c >= u0 && c < u0 + d)
                        .map(|c| c - u0)
                        .collect();
                    for w in local.windows(2) {
                        let (a, c) = (find(&mut parent, w[0]), find(&mut parent, w[1]));
                        if a != c {
                            parent[a] = c;
                        }
                    }
                }
            }
            let mut comps: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
            for local_c in 0..d {
                let r = find(&mut parent, local_c);
                comps.entry(r).or_default().push(u0 + local_c);
            }
            let comp_list: Vec<Vec<usize>> = comps.into_values().collect();
            let mut coord_comp = vec![usize::MAX; d];
            for (k, comp) in comp_list.iter().enumerate() {
                for &c in comp {
                    coord_comp[c - u0] = k;
                }
            }
            let mut inst_factors: Vec<Vec<usize>> = vec![Vec::new(); comp_list.len()];
            let mut inst_shared: Vec<Vec<usize>> = vec![Vec::new(); comp_list.len()];
            let mut crossed_blocks = BTreeSet::new();
            for (fi, f) in self.factors.iter().enumerate() {
                let mut ks: Vec<usize> = f
                    .scope
                    .iter()
                    .copied()
                    .filter(|&c| c >= u0 && c < u0 + d)
                    .map(|c| coord_comp[c - u0])
                    .collect();
                if ks.is_empty() {
                    continue;
                }
                ks.sort_unstable();
                ks.dedup();
                for &k in &ks {
                    inst_factors[k].push(fi);
                    for &c in &f.scope {
                        if c < u0 || c >= u0 + d {
                            inst_shared[k].push(c);
                            let bj = self.block_of_coord(c).0;
                            if bj != bi && self.blocks[bj].replicated {
                                crossed_blocks.insert(bj);
                            }
                        }
                    }
                }
            }
            let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
            for (k, comp) in comp_list.iter().enumerate() {
                groups.entry(comp.len()).or_default().push(k);
            }
            let plates = groups
                .into_values()
                .enumerate()
                .map(|(id, ks)| {
                    let mut shared: Vec<usize> = ks
                        .iter()
                        .flat_map(|&k| inst_shared[k].iter().copied())
                        .collect();
                    shared.sort_unstable();
                    shared.dedup();
                    Plate {
                        id,
                        count: ks.len(),
                        local_vars: ks.iter().map(|&k| comp_list[k].clone()).collect(),
                        shared_vars: shared,
                        instance_factors: ks.iter().map(|&k| inst_factors[k].clone()).collect(),
                    }
                })
                .collect();
            families.push(PlateFamily {
                block_id: bi,
                block_name: b.name.clone(),
                plates,
                crossed_with: crossed_blocks.into_iter().collect(),
            });
        }
        CrossedPlateStructure {
            families,
            global_vars,
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::graph::{Expr, FactorGraph, FactorKind, FactorNode};
    use crate::schema::{SupportConstraint, VarType};

    #[test]
    fn crossed_subject_item_plate_families_stay_separate() {
        let mut g = FactorGraph::new();
        let b0 = g.add_block("b0", VarType::Continuous, &[], false).unwrap();
        let tau_u = g
            .add_block(
                "tau_u",
                VarType::Constrained(SupportConstraint::LowerBound(0.0)),
                &[],
                false,
            )
            .unwrap();
        let tau_v = g
            .add_block(
                "tau_v",
                VarType::Constrained(SupportConstraint::LowerBound(0.0)),
                &[],
                false,
            )
            .unwrap();
        let u = g.add_block("u", VarType::Continuous, &[3], true).unwrap();
        let v = g.add_block("v", VarType::Continuous, &[4], true).unwrap();

        let s_b0 = g.blocks()[b0.0].con_offset;
        let s_tu = g.blocks()[tau_u.0].con_offset;
        let s_tv = g.blocks()[tau_v.0].con_offset;
        let s_u = g.blocks()[u.0].con_offset;
        let s_v = g.blocks()[v.0].con_offset;

        for i in 0..3 {
            g.add_factor(
                format!("u_prior[{i}]"),
                FactorKind::Normal,
                &[Expr::slot(s_u + i), Expr::c(0.0), Expr::slot(s_tu)],
            )
            .unwrap();
        }
        for j in 0..4 {
            g.add_factor(
                format!("v_prior[{j}]"),
                FactorKind::Normal,
                &[Expr::slot(s_v + j), Expr::c(0.0), Expr::slot(s_tv)],
            )
            .unwrap();
        }
        for i in 0..3 {
            for j in 0..4 {
                let eta = Expr::slot(s_b0) + Expr::slot(s_u + i) + Expr::slot(s_v + j);
                g.add_compiled_factor(
                    FactorNode::new(
                        format!("obs[{i},{j}]"),
                        FactorKind::Normal,
                        &[Expr::c(0.0), eta, Expr::c(1.0)],
                    )
                    .unwrap(),
                )
                .unwrap();
            }
        }

        // Legacy detect_plates collapses crossed u x v into one giant component.
        let mut g_mut = g.clone();
        let legacy_plates = g_mut.detect_plates();
        assert_eq!(legacy_plates.len(), 1);
        assert_eq!(legacy_plates[0].count, 1);

        // Per-block plate families keep u (3) and v (4) separate.
        let crossed = g.detect_plate_families();
        assert_eq!(crossed.global_vars.len(), 3);
        assert_eq!(crossed.families.len(), 2);

        let fu = &crossed.families[0];
        assert_eq!(fu.block_name, "u");
        assert_eq!(fu.plates.len(), 1);
        assert_eq!(fu.plates[0].count, 3);
        assert_eq!(fu.crossed_with, vec![v.0]);
        for inst_f in &fu.plates[0].instance_factors {
            // 1 prior + 4 item likelihoods
            assert_eq!(inst_f.len(), 5);
        }

        let fv = &crossed.families[1];
        assert_eq!(fv.block_name, "v");
        assert_eq!(fv.plates.len(), 1);
        assert_eq!(fv.plates[0].count, 4);
        assert_eq!(fv.crossed_with, vec![u.0]);
        for inst_f in &fv.plates[0].instance_factors {
            // 1 prior + 3 subject likelihoods
            assert_eq!(inst_f.len(), 4);
        }
    }
}

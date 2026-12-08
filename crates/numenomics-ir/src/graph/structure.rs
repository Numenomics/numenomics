//! Structural analysis: exact Hessian sparsity, greedy colorings, plate detection.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::{FactorGraph, Plate};
use crate::schema::{SupportConstraint, VarType};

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
        let n = self.n;
        let mut colors = vec![usize::MAX; n];
        let mut forbidden = vec![usize::MAX; n + 1];
        let mut n_colors = 0;
        for v in 0..n {
            let adj = &self.adjacency;
            for &w in &adj[v] {
                if colors[w] != usize::MAX {
                    forbidden[colors[w]] = v;
                }
            }
            for &w in &adj[v] {
                let cw = colors[w];
                if cw == usize::MAX {
                    continue;
                }
                // Endpoint case v - w - x - y with colors (c, a, c, a).
                for &x in &adj[w] {
                    let cx = colors[x];
                    if x == v || cx == usize::MAX {
                        continue;
                    }
                    if adj[x].iter().any(|&y| y != w && colors[y] == cw) {
                        forbidden[cx] = v;
                    }
                }
                // Interior case w - v - x - y with colors (a, c, a, c): w and x share a color.
                for &x in &adj[v] {
                    if x != w && colors[x] == cw {
                        for &y in &adj[x] {
                            if y != v && colors[y] != usize::MAX {
                                forbidden[colors[y]] = v;
                            }
                        }
                    }
                }
            }
            let c = forbidden
                .iter()
                .position(|&m| m != v)
                .unwrap_or(forbidden.len());
            colors[v] = c;
            n_colors = n_colors.max(c + 1);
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
        self.plates = groups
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
        &self.plates
    }
}

//! Fast Path D: Dynamic Block-Arrowhead Schur (general dynamically-parameterized blocks).

use std::cell::RefCell;
use std::collections::HashMap;

use numenomics_core::rng::Substream;
use numenomics_core::special::HALF_LN_2PI;

use crate::error::{IrError, IrResult};
use crate::graph::{FactorKind, SlotSource, TNode};
use crate::linalg;
use crate::program::{Program, ProgramBuilder, ProgramScratch};
use crate::scalar::Real;

use super::assemble::{
    GaussianMarginalSpec, MemberForm, QuadSink, ScalarFamily, assemble_into, inv_sigma_fast,
    scale_by_sigma,
};
use super::hoist::{
    EmptySlotSource, FastEval, FastSlotGrads, MAX_ARROWHEAD_BLOCK, MAX_ARROWHEAD_HUB, SlotGradSink,
    find_components_excluding,
};

// ---------------------------------------------------------------------------------------
// Fast Path D: Dynamic Block-Arrowhead Schur (general dynamically-parameterized blocks)
// ---------------------------------------------------------------------------------------

/// Location of an eliminated coordinate inside [`DynamicBlockArrowhead`].
#[derive(Clone, Copy, Debug)]
enum ArrowCoordLoc {
    Leaf { block: usize, local: usize },
    Hub { local: usize },
}

/// Compact arrowhead quadratic accumulator implementing [`QuadSink<T>`]: stores only the
/// `J` leaf blocks `D_j` (`b_j x b_j`), leaf-hub cross blocks `C_j` (`b_j x H`), hub block
/// `P_H` (`H x H`), and linear vectors `(b_leaf, b_hub)`, never allocating a dense `d x d` matrix.
struct ArrowheadQuad<'a, T> {
    h_dim: usize,
    coord_loc: &'a [ArrowCoordLoc],
    leaf_dims: &'a [usize],
    leaf_d_off: &'a [usize],
    leaf_c_off: &'a [usize],
    leaf_b_off: &'a [usize],
    d_mats: Vec<T>,
    c_mats: Vec<T>,
    b_leaves: Vec<T>,
    p_hub: Vec<T>,
    b_hub: Vec<T>,
    c: T,
}

impl<'a, T: Real> ArrowheadQuad<'a, T> {
    fn new(dba: &'a DynamicBlockArrowhead) -> Self {
        Self {
            h_dim: dba.h_dim,
            coord_loc: &dba.coord_loc,
            leaf_dims: &dba.leaf_dims,
            leaf_d_off: &dba.leaf_d_off,
            leaf_c_off: &dba.leaf_c_off,
            leaf_b_off: &dba.leaf_b_off,
            d_mats: vec![T::cst(0.0); dba.total_d_len],
            c_mats: vec![T::cst(0.0); dba.total_c_len],
            b_leaves: vec![T::cst(0.0); dba.total_b_len],
            p_hub: vec![T::cst(0.0); dba.h_dim * dba.h_dim],
            b_hub: vec![T::cst(0.0); dba.h_dim],
            c: T::cst(0.0),
        }
    }
}

impl<T: Real> QuadSink<T> for ArrowheadQuad<'_, T> {
    #[inline]
    fn add_p(&mut self, k: usize, l: usize, x: T) {
        match (self.coord_loc[k], self.coord_loc[l]) {
            (
                ArrowCoordLoc::Leaf {
                    block: b1,
                    local: r1,
                },
                ArrowCoordLoc::Leaf {
                    block: b2,
                    local: r2,
                },
            ) => {
                debug_assert_eq!(b1, b2);
                let bd = self.leaf_dims[b1];
                let idx = self.leaf_d_off[b1] + r1 * bd + r2;
                self.d_mats[idx] = self.d_mats[idx].clone() + x;
            }
            (
                ArrowCoordLoc::Leaf {
                    block: b1,
                    local: r,
                },
                ArrowCoordLoc::Hub { local: h },
            )
            | (
                ArrowCoordLoc::Hub { local: h },
                ArrowCoordLoc::Leaf {
                    block: b1,
                    local: r,
                },
            ) => {
                let idx = self.leaf_c_off[b1] + r * self.h_dim + h;
                self.c_mats[idx] = self.c_mats[idx].clone() + x.scale(0.5);
            }
            (ArrowCoordLoc::Hub { local: h1 }, ArrowCoordLoc::Hub { local: h2 }) => {
                let idx = h1 * self.h_dim + h2;
                self.p_hub[idx] = self.p_hub[idx].clone() + x;
            }
        }
    }

    #[inline]
    fn add_b(&mut self, k: usize, x: T) {
        match self.coord_loc[k] {
            ArrowCoordLoc::Leaf { block, local } => {
                let idx = self.leaf_b_off[block] + local;
                self.b_leaves[idx] = self.b_leaves[idx].clone() + x;
            }
            ArrowCoordLoc::Hub { local } => {
                self.b_hub[local] = self.b_hub[local].clone() + x;
            }
        }
    }

    #[inline]
    fn add_c(&mut self, x: T) {
        self.c = self.c.clone() + x;
    }

    #[inline]
    fn mark_invalid(&mut self) {
        self.c = T::cst(f64::NEG_INFINITY);
    }

    fn add_scalar(&mut self, coefs: &[(usize, T)], r0: &T, alpha: T, beta: &T, gamma: &T) {
        let b_mult = beta.clone() - gamma.clone() * r0.clone();
        for (k, ck) in coefs {
            let gk = gamma.clone() * ck.clone();
            for (l, cl) in coefs {
                self.add_p(*k, *l, gk.clone() * cl.clone());
            }
            self.add_b(*k, b_mult.clone() * ck.clone());
        }
        self.c = self.c.clone() + alpha + beta.clone() * r0.clone()
            - (gamma.clone() * r0.sq()).scale(0.5);
    }
}

/// Compact compiled metadata for one dynamic `Normal`/`StdNormal` member of
/// [`DynamicBlockArrowhead`], with affine terms pre-partitioned into `(leaf, hub)` spans so the
/// forward and reverse assembly loops are completely branchless over term kinds.
#[derive(Clone, Copy, Debug)]
struct CompiledArrowMember {
    /// Value index in [`DynamicBlockArrowhead::program`] for residual offset `r0`.
    r0_val: u32,
    /// Index into [`DynamicBlockArrowhead::unique_sigma_vals`], or `u32::MAX` for `StdNormal`.
    sigma_idx: u32,
    /// Aggregated cell multiplicity (`1.0` for plain factors).
    mult: f64,
    /// Leaf block index touched by this member, or `u32::MAX` if hub-only.
    leaf_block: u32,
    /// Start index in [`DynamicBlockArrowhead::leaf_term_coords`] / `locals` / `vals`.
    leaf_start: u32,
    /// Number of leaf affine terms (`0..=MAX_ARROWHEAD_BLOCK`).
    leaf_len: u16,
    /// Start index in [`DynamicBlockArrowhead::hub_term_coords`] / `locals` / `vals`.
    hub_start: u32,
    /// Number of hub affine terms (`0..=MAX_ARROWHEAD_HUB`).
    hub_len: u16,
}

/// Thread-local reusable buffers for [`DynamicBlockArrowhead`] `f64` primal + adjoint evaluation.
#[derive(Default)]
struct DynamicArrowScratch {
    prog_scratch: ProgramScratch,
    sig_alpha: Vec<f64>,
    sig_s: Vec<f64>,
    sig_inv_s: Vec<f64>,
    sig_d_log_s: Vec<f64>,
    d_mats: Vec<f64>,
    c_mats: Vec<f64>,
    y_mats: Vec<f64>,
    k_mats: Vec<f64>,
    b_leaves: Vec<f64>,
    u_leaves: Vec<f64>,
    p_hub: Vec<f64>,
    s_hub: Vec<f64>,
    b_hub: Vec<f64>,
    sigma_hub: Vec<f64>,
    sigma_jh: Vec<f64>,
    sigma_jj: Vec<f64>,
    w_hub: Vec<f64>,
    w_full: Vec<f64>,
}

const DYN_ARROW_SCRATCH_CAP: usize = 8;

thread_local! {
    static DYN_ARROW_SCRATCH: RefCell<Vec<(u64, DynamicArrowScratch)>> =
        const { RefCell::new(Vec::new()) };
}

#[inline]
fn with_dyn_arrow_scratch<R>(prog_id: u64, f: impl FnOnce(&mut DynamicArrowScratch) -> R) -> R {
    DYN_ARROW_SCRATCH.with(|cell| {
        if let Ok(mut cache) = cell.try_borrow_mut() {
            if let Some(pos) = cache.iter().position(|(id, _)| *id == prog_id) {
                return f(&mut cache[pos].1);
            }
            if cache.len() >= DYN_ARROW_SCRATCH_CAP {
                cache.remove(0);
            }
            cache.push((prog_id, DynamicArrowScratch::default()));
            let last = cache.len() - 1;
            return f(&mut cache[last].1);
        }
        let mut fallback = DynamicArrowScratch::default();
        f(&mut fallback)
    })
}

/// General dynamic block-arrowhead fast path (`J >= 1` disjoint leaf blocks of size `b_j <= 8`
/// plus `H <= 16` hubs, with `H == 0` for small `d <= 8` blocks).
///
/// Compiles all dynamic member tapes once into a single shared hash-consed SIMD [`Program`] with
/// deduplicated scale evaluations, pre-hoists all constant members (such as `StdNormal` priors)
/// into constant arrowhead buffers, and pre-partitions dynamic member terms into `(leaf, hub)`
/// spans for branchless `O(N_members + J (b^3 + b^2 H + b H^2) + H^3)` evaluation.
#[derive(Clone, Debug)]
pub(super) struct DynamicBlockArrowhead {
    spec: GaussianMarginalSpec,
    dim: usize,
    h_dim: usize,
    hub_coords: Vec<usize>,
    leaf_blocks: Vec<Vec<usize>>,
    leaf_dims: Vec<usize>,
    leaf_d_off: Vec<usize>,
    leaf_c_off: Vec<usize>,
    leaf_b_off: Vec<usize>,
    total_d_len: usize,
    total_c_len: usize,
    total_b_len: usize,
    coord_loc: Vec<ArrowCoordLoc>,
    used_slots: Vec<usize>,
    program: Program,
    unique_sigma_vals: Vec<u32>,
    compiled_members: Vec<CompiledArrowMember>,
    leaf_term_coords: Vec<u32>,
    leaf_term_locals: Vec<u16>,
    leaf_term_vals: Vec<u32>,
    hub_term_coords: Vec<u32>,
    hub_term_locals: Vec<u16>,
    hub_term_vals: Vec<u32>,
    /// Pre-hoisted constant member contributions (all `r0`, `sigma`, and `ck` compile-time const).
    const_d_mats: Vec<f64>,
    const_c_mats: Vec<f64>,
    const_b_leaves: Vec<f64>,
    const_p_hub: Vec<f64>,
    const_b_hub: Vec<f64>,
    const_c_scalar: f64,
}

const MAX_DYN_ARROW_DIM: usize = 2048;
const MAX_DYN_ARROW_MEMBERS: usize = 4096;

#[allow(clippy::too_many_lines)]
pub(super) fn try_build_dynamic_block_arrowhead(
    spec: &GaussianMarginalSpec,
) -> Option<DynamicBlockArrowhead> {
    let d = spec.dim;
    if d == 0
        || d > MAX_DYN_ARROW_DIM
        || spec.members.is_empty()
        || spec.members.len() != spec.forms.len()
        || spec.members.len() > MAX_DYN_ARROW_MEMBERS
    {
        return None;
    }

    // Collect eliminated coordinates touched by each member to build static sparsity graph.
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); d];
    let mut member_coords: Vec<Vec<usize>> = Vec::with_capacity(spec.members.len());
    let mut used_slots: Vec<usize> = Vec::new();
    for (m_raw, form) in spec.members.iter().zip(&spec.forms) {
        let m = match &m_raw.kind {
            FactorKind::AggregatedCell(cell) => cell.member.as_ref(),
            _ => m_raw,
        };
        for node in &m.tape.nodes {
            if let TNode::Slot(s) = *node {
                used_slots.push(s);
            }
        }
        let mut coords: Vec<usize> = Vec::new();
        match form {
            MemberForm::Scalar {
                r,
                family: ScalarFamily::Normal | ScalarFamily::StdNormal,
            } => {
                for &(k, _) in &r.terms {
                    coords.push(k);
                }
            }
            // Keep dense LinearGaussian / Mvn / Wiener blocks on their dedicated paths.
            _ => return None,
        }
        coords.sort_unstable();
        coords.dedup();
        for &u in &coords {
            if u >= d {
                return None;
            }
            for &v in &coords {
                if u != v {
                    adj[u].push(v);
                }
            }
        }
        member_coords.push(coords);
    }
    for nbrs in &mut adj {
        nbrs.sort_unstable();
        nbrs.dedup();
    }
    used_slots.sort_unstable();
    used_slots.dedup();
    let mut slot_to_local: HashMap<usize, usize> = HashMap::with_capacity(used_slots.len());
    for (li, &s) in used_slots.iter().enumerate() {
        slot_to_local.insert(s, li);
    }

    let (hub_coords, leaf_blocks) = if d <= MAX_ARROWHEAD_BLOCK {
        (Vec::new(), vec![(0..d).collect::<Vec<usize>>()])
    } else {
        let mut is_hub = vec![false; d];
        let mut hubs = Vec::new();
        for i in 0..d {
            if adj[i].len() > MAX_ARROWHEAD_BLOCK {
                is_hub[i] = true;
                hubs.push(i);
            }
        }
        if hubs.len() > MAX_ARROWHEAD_HUB {
            return None;
        }
        loop {
            let comps = find_components_excluding(&adj, &is_hub);
            let Some(big) = comps.iter().find(|c| c.len() > MAX_ARROWHEAD_BLOCK) else {
                break;
            };
            if hubs.len() >= MAX_ARROWHEAD_HUB {
                return None;
            }
            let mut best_v = None;
            let mut best_deg = 2usize;
            for &u in big {
                let deg = adj[u].iter().filter(|&&v| !is_hub[v]).count();
                if deg > best_deg {
                    best_deg = deg;
                    best_v = Some(u);
                }
            }
            let v = best_v?;
            is_hub[v] = true;
            hubs.push(v);
        }
        hubs.sort_unstable();
        if !hubs.is_empty() && hubs.len() * 3 > d {
            return None;
        }
        let comps = find_components_excluding(&adj, &is_hub);
        if comps.len() < 2 || comps.iter().any(|c| c.len() > MAX_ARROWHEAD_BLOCK) {
            return None;
        }
        (hubs, comps)
    };

    let h_dim = hub_coords.len();
    let mut coord_loc = vec![ArrowCoordLoc::Hub { local: 0 }; d];
    for (hi, &hc) in hub_coords.iter().enumerate() {
        coord_loc[hc] = ArrowCoordLoc::Hub { local: hi };
    }
    let mut leaf_dims = Vec::with_capacity(leaf_blocks.len());
    let mut leaf_d_off = Vec::with_capacity(leaf_blocks.len());
    let mut leaf_c_off = Vec::with_capacity(leaf_blocks.len());
    let mut leaf_b_off = Vec::with_capacity(leaf_blocks.len());
    let mut total_d_len = 0usize;
    let mut total_c_len = 0usize;
    let mut total_b_len = 0usize;
    for (bi, blk) in leaf_blocks.iter().enumerate() {
        let bd = blk.len();
        leaf_dims.push(bd);
        leaf_d_off.push(total_d_len);
        leaf_c_off.push(total_c_len);
        leaf_b_off.push(total_b_len);
        total_d_len = total_d_len.checked_add(bd * bd)?;
        total_c_len = total_c_len.checked_add(bd * h_dim)?;
        total_b_len = total_b_len.checked_add(bd)?;
        for (li, &c) in blk.iter().enumerate() {
            coord_loc[c] = ArrowCoordLoc::Leaf {
                block: bi,
                local: li,
            };
        }
    }

    // Defensive invariant check: no member factor may connect two distinct leaf blocks.
    for coords in &member_coords {
        let mut seen_block: Option<usize> = None;
        for &c in coords {
            if let ArrowCoordLoc::Leaf { block, .. } = coord_loc[c] {
                if let Some(prev) = seen_block
                    && prev != block
                {
                    return None;
                }
                seen_block = Some(block);
            }
        }
    }

    // Pre-hoist compile-time constant members and compile all dynamic member tapes into a single
    // shared hash-consed SIMD Program with terms partitioned into (leaf, hub) spans.
    let mut pb = ProgramBuilder::new(used_slots.len(), Vec::new());
    let mut roots: Vec<u32> = Vec::new();
    let mut unique_sigma_nodes: Vec<u32> = Vec::new();
    let mut sigma_node_to_idx: HashMap<u32, u32> = HashMap::new();
    let mut raw_members: Vec<(u32, u32, f64, u32, u32, u16, u32, u16)> =
        Vec::with_capacity(spec.members.len());
    let mut leaf_term_coords: Vec<u32> = Vec::new();
    let mut leaf_term_locals: Vec<u16> = Vec::new();
    let mut leaf_term_nodes: Vec<u32> = Vec::new();
    let mut hub_term_coords: Vec<u32> = Vec::new();
    let mut hub_term_locals: Vec<u16> = Vec::new();
    let mut hub_term_nodes: Vec<u32> = Vec::new();

    let mut const_d_mats = vec![0.0_f64; total_d_len];
    let mut const_c_mats = vec![0.0_f64; total_c_len];
    let mut const_b_leaves = vec![0.0_f64; total_b_len];
    let mut const_p_hub = vec![0.0_f64; h_dim * h_dim];
    let mut const_b_hub = vec![0.0_f64; h_dim];
    let mut const_c_scalar = 0.0_f64;

    for (m_raw, form) in spec.members.iter().zip(&spec.forms) {
        #[allow(clippy::cast_precision_loss)]
        let (m, mult) = match &m_raw.kind {
            FactorKind::AggregatedCell(cell) => (cell.member.as_ref(), cell.count as f64),
            _ => (m_raw, 1.0),
        };
        let MemberForm::Scalar { r, family } = form else {
            return None;
        };

        // Pre-hoist constant-only members (e.g. `StdNormal` or constant-hyperparam `Normal` priors)
        // directly into the constant arrowhead buffers using standardized `(r_std, c_std)` scale
        // arithmetic so matched extreme scales never underflow `1 / sigma^2`.
        if !m.tape.nodes.iter().any(|n| matches!(n, TNode::Slot(_))) {
            let empty_src = EmptySlotSource;
            if let Ok(cvals) = m.tape.eval(&empty_src, None) {
                let r0 = cvals[r.offset as usize];
                let scale_ok = match family {
                    ScalarFamily::Normal => {
                        let s = cvals[*m.args.get(2)? as usize];
                        if s > 0.0 && s.is_finite() {
                            Some((-s.ln() - HALF_LN_2PI, inv_sigma_fast(s), s))
                        } else {
                            None
                        }
                    }
                    ScalarFamily::StdNormal => Some((-HALF_LN_2PI, 1.0, 1.0)),
                    ScalarFamily::Wiener { .. } => return None,
                };
                if let Some((alpha_u, inv_s, s)) = scale_ok {
                    let alpha = alpha_u * mult;
                    let r_std = scale_by_sigma(r0, inv_s, s);
                    let mut c_std_vals = Vec::with_capacity(r.terms.len());
                    let mut all_ok =
                        alpha.is_finite() && r_std.is_finite() && (r_std * r_std).is_finite();
                    if all_ok {
                        for &(k, ck_node) in &r.terms {
                            let ck_std = scale_by_sigma(cvals[ck_node as usize], inv_s, s);
                            if !ck_std.is_finite() || !(ck_std * ck_std).is_finite() {
                                all_ok = false;
                                break;
                            }
                            c_std_vals.push((k, ck_std));
                        }
                    }
                    if all_ok {
                        let b_mult = -mult * r_std;
                        const_c_scalar += alpha - 0.5 * mult * r_std * r_std;
                        for &(k, ck) in &c_std_vals {
                            let gk = mult * ck;
                            match coord_loc[k] {
                                ArrowCoordLoc::Leaf {
                                    block: b1,
                                    local: r1,
                                } => {
                                    const_b_leaves[leaf_b_off[b1] + r1] += b_mult * ck;
                                    let bd = leaf_dims[b1];
                                    let d_base = leaf_d_off[b1] + r1 * bd;
                                    let c_base = leaf_c_off[b1] + r1 * h_dim;
                                    for &(l, cl) in &c_std_vals {
                                        match coord_loc[l] {
                                            ArrowCoordLoc::Leaf { local: r2, .. } => {
                                                const_d_mats[d_base + r2] += gk * cl;
                                            }
                                            ArrowCoordLoc::Hub { local: h2 } => {
                                                const_c_mats[c_base + h2] += gk * cl;
                                            }
                                        }
                                    }
                                }
                                ArrowCoordLoc::Hub { local: h1 } => {
                                    const_b_hub[h1] += b_mult * ck;
                                    let p_base = h1 * h_dim;
                                    for &(l, cl) in &c_std_vals {
                                        if let ArrowCoordLoc::Hub { local: h2 } = coord_loc[l] {
                                            const_p_hub[p_base + h2] += gk * cl;
                                        }
                                    }
                                }
                            }
                        }
                        continue;
                    }
                }
            }
        }

        let map = pb
            .import_with(&m.tape, |b, s| {
                slot_to_local
                    .get(&s)
                    .map(|&li| b.slot(li))
                    .ok_or_else(|| "missing slot in dynamic block arrowhead".to_owned())
            })
            .ok()?;
        let r0_node = *map.get(r.offset as usize)?;
        roots.push(r0_node);
        let sigma_idx = match family {
            ScalarFamily::Normal => {
                let s_node = *map.get(*m.args.get(2)? as usize)?;
                if let Some(&idx) = sigma_node_to_idx.get(&s_node) {
                    idx
                } else {
                    let idx = u32::try_from(unique_sigma_nodes.len()).ok()?;
                    unique_sigma_nodes.push(s_node);
                    sigma_node_to_idx.insert(s_node, idx);
                    roots.push(s_node);
                    idx
                }
            }
            ScalarFamily::StdNormal => u32::MAX,
            ScalarFamily::Wiener { .. } => return None,
        };
        let leaf_start = u32::try_from(leaf_term_coords.len()).ok()?;
        let hub_start = u32::try_from(hub_term_coords.len()).ok()?;
        let mut leaf_block = u32::MAX;
        for &(k, ck_node) in &r.terms {
            let ck = *map.get(ck_node as usize)?;
            roots.push(ck);
            match coord_loc[k] {
                ArrowCoordLoc::Leaf { block, local } => {
                    let blk_u32 = u32::try_from(block).ok()?;
                    if leaf_block != u32::MAX && leaf_block != blk_u32 {
                        return None;
                    }
                    leaf_block = blk_u32;
                    leaf_term_coords.push(u32::try_from(k).ok()?);
                    leaf_term_locals.push(u16::try_from(local).ok()?);
                    leaf_term_nodes.push(ck);
                }
                ArrowCoordLoc::Hub { local } => {
                    hub_term_coords.push(u32::try_from(k).ok()?);
                    hub_term_locals.push(u16::try_from(local).ok()?);
                    hub_term_nodes.push(ck);
                }
            }
        }
        let leaf_len = u16::try_from(leaf_term_coords.len() - leaf_start as usize).ok()?;
        let hub_len = u16::try_from(hub_term_coords.len() - hub_start as usize).ok()?;
        raw_members.push((
            r0_node, sigma_idx, mult, leaf_block, leaf_start, leaf_len, hub_start, hub_len,
        ));
    }

    let (program, val_pos) = pb.finish(&roots);
    let resolve_val = |node: u32| -> Option<u32> {
        let pos = *val_pos.get(node as usize)?;
        (pos != u32::MAX).then_some(pos)
    };
    let mut unique_sigma_vals = Vec::with_capacity(unique_sigma_nodes.len());
    for &sn in &unique_sigma_nodes {
        unique_sigma_vals.push(resolve_val(sn)?);
    }
    let mut leaf_term_vals = Vec::with_capacity(leaf_term_nodes.len());
    for &tn in &leaf_term_nodes {
        leaf_term_vals.push(resolve_val(tn)?);
    }
    let mut hub_term_vals = Vec::with_capacity(hub_term_nodes.len());
    for &tn in &hub_term_nodes {
        hub_term_vals.push(resolve_val(tn)?);
    }
    let mut compiled_members = Vec::with_capacity(raw_members.len());
    for (r0_node, sigma_idx, mult, leaf_block, leaf_start, leaf_len, hub_start, hub_len) in
        raw_members
    {
        compiled_members.push(CompiledArrowMember {
            r0_val: resolve_val(r0_node)?,
            sigma_idx,
            mult,
            leaf_block,
            leaf_start,
            leaf_len,
            hub_start,
            hub_len,
        });
    }

    Some(DynamicBlockArrowhead {
        spec: spec.clone(),
        dim: d,
        h_dim,
        hub_coords,
        leaf_blocks,
        leaf_dims,
        leaf_d_off,
        leaf_c_off,
        leaf_b_off,
        total_d_len,
        total_c_len,
        total_b_len,
        coord_loc,
        used_slots,
        program,
        unique_sigma_vals,
        compiled_members,
        leaf_term_coords,
        leaf_term_locals,
        leaf_term_vals,
        hub_term_coords,
        hub_term_locals,
        hub_term_vals,
        const_d_mats,
        const_c_mats,
        const_b_leaves,
        const_p_hub,
        const_b_hub,
        const_c_scalar,
    })
}

impl DynamicBlockArrowhead {
    pub(super) fn eval_generic<T: Real>(&self, src: &dyn SlotSource<T>) -> IrResult<FastEval<T>> {
        let mut aq = ArrowheadQuad::<T>::new(self);
        assemble_into(&self.spec, src, None, &mut aq)?;
        if !aq.c.value().is_finite() {
            return Ok(FastEval::Ok(if T::is_enclosure() {
                aq.c
            } else {
                T::cst(f64::NEG_INFINITY)
            }));
        }

        let h = self.h_dim;
        let mut s_hub = aq.p_hub.clone();
        let p_hub_diag_max: Vec<f64> = (0..h)
            .map(|i| aq.p_hub[i * h + i].value().abs().max(1.0))
            .collect();
        let mut b_hub = aq.b_hub;
        let mut log_det = T::cst(0.0);
        let mut quad = T::cst(0.0);

        for bi in 0..self.leaf_blocks.len() {
            let bd = self.leaf_dims[bi];
            let d_off = self.leaf_d_off[bi];
            let b_off = self.leaf_b_off[bi];
            let l_slice = &mut aq.d_mats[d_off..d_off + bd * bd];
            let u_slice = &mut aq.b_leaves[b_off..b_off + bd];
            if bd == 1 {
                let d00 = l_slice[0].clone();
                if !(d00.value() > 0.0 && d00.value().is_finite()) {
                    return Err(IrError::NotPositiveDefinite(
                        "non-positive leaf precision in dynamic block arrowhead".into(),
                    ));
                }
                let l00 = d00.sqrt();
                log_det = log_det + l00.ln().scale(2.0);
                let u0 = u_slice[0].clone() / l00.clone();
                quad = quad + u0.sq();
                if h > 0 {
                    let c_off = self.leaf_c_off[bi];
                    let c_slice = &aq.c_mats[c_off..c_off + h];
                    let mut y = Vec::with_capacity(h);
                    for col in 0..h {
                        let yk = c_slice[col].clone() / l00.clone();
                        b_hub[col] = b_hub[col].clone() - yk.clone() * u0.clone();
                        y.push(yk);
                    }
                    for r in 0..h {
                        for c_idx in 0..=r {
                            let prod = y[r].clone() * y[c_idx].clone();
                            s_hub[r * h + c_idx] = s_hub[r * h + c_idx].clone() - prod.clone();
                            if r != c_idx {
                                s_hub[c_idx * h + r] = s_hub[c_idx * h + r].clone() - prod;
                            }
                        }
                    }
                }
            } else {
                T::cholesky(l_slice, bd)?;
                for r in 0..bd {
                    log_det = log_det + l_slice[r * bd + r].ln().scale(2.0);
                }
                linalg::solve_lower(l_slice, bd, u_slice);
                for u_i in u_slice.iter() {
                    quad = quad + u_i.sq();
                }
                if h > 0 {
                    let c_off = self.leaf_c_off[bi];
                    let c_slice = &aq.c_mats[c_off..c_off + bd * h];
                    let mut y_cols = vec![T::cst(0.0); bd * h];
                    let mut col_buf = vec![T::cst(0.0); bd];
                    for col in 0..h {
                        for r in 0..bd {
                            col_buf[r] = c_slice[r * h + col].clone();
                        }
                        linalg::solve_lower(l_slice, bd, &mut col_buf);
                        let mut dot_u = T::cst(0.0);
                        for r in 0..bd {
                            dot_u = dot_u + col_buf[r].clone() * u_slice[r].clone();
                            y_cols[col * bd + r] = col_buf[r].clone();
                        }
                        b_hub[col] = b_hub[col].clone() - dot_u;
                    }
                    for r in 0..h {
                        for c_idx in 0..=r {
                            let mut s = T::cst(0.0);
                            for k in 0..bd {
                                s = s + y_cols[r * bd + k].clone() * y_cols[c_idx * bd + k].clone();
                            }
                            s_hub[r * h + c_idx] = s_hub[r * h + c_idx].clone() - s.clone();
                            if r != c_idx {
                                s_hub[c_idx * h + r] = s_hub[c_idx * h + r].clone() - s;
                            }
                        }
                    }
                }
            }
        }

        if h > 0 {
            // #391 Schur SPD cancellation guard: fall back cleanly to dense Cholesky if subtraction
            // cancels > 12 digits on any hub diagonal.
            for i in 0..h {
                let dv = s_hub[i * h + i].value();
                if !dv.is_finite() || dv <= 1e-12 * p_hub_diag_max[i] {
                    return Ok(FastEval::Fallback);
                }
            }
            T::cholesky(&mut s_hub, h)?;
            for i in 0..h {
                log_det = log_det + s_hub[i * h + i].ln().scale(2.0);
            }
            linalg::solve_lower(&s_hub, h, &mut b_hub);
            for u_i in &b_hub {
                quad = quad + u_i.sq();
            }
        }

        #[allow(clippy::cast_precision_loss)]
        let log_z =
            aq.c + quad.scale(0.5) + T::cst((self.dim as f64) * HALF_LN_2PI) - log_det.scale(0.5);
        Ok(FastEval::Ok(log_z))
    }

    /// Shared forward pass + range-safe standardized `(r_std, c_std)` arrowhead assembly + leaf
    /// Cholesky + hub Schur complement + `#391` diagonal cancellation guard.
    ///
    /// Used identically by [`Self::eval_val_f64`], [`Self::eval_val_grad_with_scratch`], and
    /// [`Self::sample_conditional_with_scratch`] so density, reverse-mode AD, and conditional
    /// back-sampling share identical scale arithmetic and fail-closed guards (always checked
    /// before consuming any RNG).
    #[allow(clippy::too_many_lines)]
    fn assemble_and_factor_f64<const FOR_REVERSE: bool>(
        &self,
        src: &dyn SlotSource<f64>,
        sc: &mut DynamicArrowScratch,
        err_on_nonpos_sigma: bool,
    ) -> IrResult<FastEval<Option<(f64, f64, f64)>>> {
        let h = self.h_dim;

        self.program
            .forward_mode::<FOR_REVERSE>(&mut sc.prog_scratch, |slots| {
                for (dst, &gs) in slots.iter_mut().zip(&self.used_slots) {
                    *dst = src.slot(gs);
                }
            });
        let vals = &sc.prog_scratch.vals;

        let n_sig = self.unique_sigma_vals.len();
        sc.sig_alpha.resize(n_sig, 0.0);
        sc.sig_s.resize(n_sig, 0.0);
        sc.sig_inv_s.resize(n_sig, 0.0);
        for (si, &s_val) in self.unique_sigma_vals.iter().enumerate() {
            let s = vals[s_val as usize];
            if !(s > 0.0 && s.is_finite()) {
                if err_on_nonpos_sigma {
                    return Err(IrError::NotPositiveDefinite(
                        "non-positive scale in dynamic block arrowhead conditional sample".into(),
                    ));
                }
                return Ok(FastEval::Ok(None));
            }
            sc.sig_s[si] = s;
            sc.sig_inv_s[si] = inv_sigma_fast(s);
            sc.sig_alpha[si] = -s.ln() - HALF_LN_2PI;
        }

        sc.d_mats.resize(self.total_d_len, 0.0);
        sc.d_mats[..self.total_d_len].copy_from_slice(&self.const_d_mats);
        sc.c_mats.resize(self.total_c_len, 0.0);
        sc.c_mats[..self.total_c_len].copy_from_slice(&self.const_c_mats);
        sc.b_leaves.resize(self.total_b_len, 0.0);
        sc.b_leaves[..self.total_b_len].copy_from_slice(&self.const_b_leaves);
        sc.p_hub.resize(h * h, 0.0);
        sc.p_hub[..h * h].copy_from_slice(&self.const_p_hub);
        sc.b_hub.resize(h, 0.0);
        sc.b_hub[..h].copy_from_slice(&self.const_b_hub);

        let mut c_scalar = self.const_c_scalar;
        let mut h_std = [0.0_f64; MAX_ARROWHEAD_HUB];
        let mut l_std = [0.0_f64; MAX_ARROWHEAD_BLOCK];

        for m in &self.compiled_members {
            let (alpha, inv_s, s) = if m.sigma_idx == u32::MAX {
                (-HALF_LN_2PI * m.mult, 1.0, 1.0)
            } else {
                let si = m.sigma_idx as usize;
                (sc.sig_alpha[si] * m.mult, sc.sig_inv_s[si], sc.sig_s[si])
            };
            let r_std = scale_by_sigma(vals[m.r0_val as usize], inv_s, s);
            if !r_std.is_finite() {
                return Ok(FastEval::Fallback);
            }
            let b_mult = -m.mult * r_std;
            c_scalar += alpha - 0.5 * m.mult * r_std * r_std;

            let hl0 = m.hub_start as usize;
            let n_hub = m.hub_len as usize;
            let h_locs = &self.hub_term_locals[hl0..hl0 + n_hub];
            let h_vals = &self.hub_term_vals[hl0..hl0 + n_hub];
            for a in 0..n_hub {
                let cs = scale_by_sigma(vals[h_vals[a] as usize], inv_s, s);
                if !cs.is_finite() {
                    return Ok(FastEval::Fallback);
                }
                h_std[a] = cs;
            }
            for a in 0..n_hub {
                let h1 = h_locs[a] as usize;
                let c1 = h_std[a];
                let g1 = m.mult * c1;
                sc.b_hub[h1] += b_mult * c1;
                let p_row = h1 * h;
                sc.p_hub[p_row + h1] += g1 * c1;
                for b in (a + 1)..n_hub {
                    let h2 = h_locs[b] as usize;
                    let prod = g1 * h_std[b];
                    sc.p_hub[p_row + h2] += prod;
                    sc.p_hub[h2 * h + h1] += prod;
                }
            }

            let ll0 = m.leaf_start as usize;
            let n_leaf = m.leaf_len as usize;
            if n_leaf == 1 {
                let bi = m.leaf_block as usize;
                let r1 = self.leaf_term_locals[ll0] as usize;
                let cl = scale_by_sigma(vals[self.leaf_term_vals[ll0] as usize], inv_s, s);
                if !cl.is_finite() {
                    return Ok(FastEval::Fallback);
                }
                let gl = m.mult * cl;
                let bd = self.leaf_dims[bi];
                sc.b_leaves[self.leaf_b_off[bi] + r1] += b_mult * cl;
                sc.d_mats[self.leaf_d_off[bi] + r1 * bd + r1] += gl * cl;
                if n_hub > 0 {
                    let c_base = self.leaf_c_off[bi] + r1 * h;
                    for a in 0..n_hub {
                        sc.c_mats[c_base + h_locs[a] as usize] += gl * h_std[a];
                    }
                }
            } else if n_leaf > 1 {
                let bi = m.leaf_block as usize;
                let bd = self.leaf_dims[bi];
                let d_off = self.leaf_d_off[bi];
                let c_off = self.leaf_c_off[bi];
                let b_off = self.leaf_b_off[bi];
                let l_locs = &self.leaf_term_locals[ll0..ll0 + n_leaf];
                let l_vals = &self.leaf_term_vals[ll0..ll0 + n_leaf];
                for a in 0..n_leaf {
                    let cs = scale_by_sigma(vals[l_vals[a] as usize], inv_s, s);
                    if !cs.is_finite() {
                        return Ok(FastEval::Fallback);
                    }
                    l_std[a] = cs;
                }
                for a in 0..n_leaf {
                    let r1 = l_locs[a] as usize;
                    let c1 = l_std[a];
                    let g1 = m.mult * c1;
                    sc.b_leaves[b_off + r1] += b_mult * c1;
                    let d_row = d_off + r1 * bd;
                    sc.d_mats[d_row + r1] += g1 * c1;
                    for b in (a + 1)..n_leaf {
                        let r2 = l_locs[b] as usize;
                        let prod = g1 * l_std[b];
                        sc.d_mats[d_row + r2] += prod;
                        sc.d_mats[d_off + r2 * bd + r1] += prod;
                    }
                    if n_hub > 0 {
                        let c_row = c_off + r1 * h;
                        for b in 0..n_hub {
                            sc.c_mats[c_row + h_locs[b] as usize] += g1 * h_std[b];
                        }
                    }
                }
            }
        }

        if !err_on_nonpos_sigma && !c_scalar.is_finite() {
            return Ok(FastEval::Ok(None));
        }

        sc.y_mats.resize(self.total_c_len, 0.0);
        sc.u_leaves.resize(self.total_b_len, 0.0);
        sc.u_leaves[..self.total_b_len].copy_from_slice(&sc.b_leaves[..self.total_b_len]);
        sc.s_hub.resize(h * h, 0.0);
        sc.s_hub[..h * h].copy_from_slice(&sc.p_hub[..h * h]);
        let mut p_hub_diag_max = [1.0_f64; MAX_ARROWHEAD_HUB];
        for i in 0..h {
            p_hub_diag_max[i] = sc.p_hub[i * h + i].abs().max(1.0);
        }

        let mut log_det = 0.0_f64;
        let mut quad = 0.0_f64;
        let mut col_buf = [0.0_f64; MAX_ARROWHEAD_BLOCK];

        for bi in 0..self.leaf_blocks.len() {
            let bd = self.leaf_dims[bi];
            let d_off = self.leaf_d_off[bi];
            let b_off = self.leaf_b_off[bi];
            let l_slice = &mut sc.d_mats[d_off..d_off + bd * bd];
            let u_slice = &mut sc.u_leaves[b_off..b_off + bd];
            if bd == 1 {
                let d00 = l_slice[0];
                if !(d00 > 0.0 && d00.is_finite()) {
                    return Err(IrError::NotPositiveDefinite(
                        "non-positive leaf precision in dynamic block arrowhead".into(),
                    ));
                }
                let l00 = d00.sqrt();
                l_slice[0] = l00;
                let inv_l00 = 1.0 / l00;
                log_det += 2.0 * l00.ln();
                let u0 = u_slice[0] * inv_l00;
                u_slice[0] = u0;
                quad += u0 * u0;
                if h > 0 {
                    let c_off = self.leaf_c_off[bi];
                    let c_slice = &sc.c_mats[c_off..c_off + h];
                    let y_slice = &mut sc.y_mats[c_off..c_off + h];
                    for col in 0..h {
                        let yk = c_slice[col] * inv_l00;
                        y_slice[col] = yk;
                        sc.b_hub[col] -= yk * u0;
                    }
                    for r in 0..h {
                        let yr = y_slice[r];
                        let row_off = r * h;
                        for col in 0..=r {
                            sc.s_hub[row_off + col] -= yr * y_slice[col];
                        }
                    }
                }
            } else {
                let mut d_diag_max = [1.0_f64; MAX_ARROWHEAD_BLOCK];
                for r in 0..bd {
                    d_diag_max[r] = l_slice[r * bd + r].abs().max(1.0);
                }
                if linalg::cholesky_f64(l_slice, bd).is_err() {
                    return Ok(FastEval::Fallback);
                }
                for r in 0..bd {
                    let lr = l_slice[r * bd + r];
                    if !lr.is_finite() || lr * lr <= 1e-12 * d_diag_max[r] {
                        return Ok(FastEval::Fallback);
                    }
                    log_det += 2.0 * lr.ln();
                }
                linalg::solve_lower(l_slice, bd, u_slice);
                for &u_i in u_slice.iter() {
                    quad += u_i * u_i;
                }
                if h > 0 {
                    let c_off = self.leaf_c_off[bi];
                    let c_slice = &sc.c_mats[c_off..c_off + bd * h];
                    let y_slice = &mut sc.y_mats[c_off..c_off + bd * h];
                    for col in 0..h {
                        for r in 0..bd {
                            col_buf[r] = c_slice[r * h + col];
                        }
                        linalg::solve_lower(l_slice, bd, &mut col_buf[..bd]);
                        let mut dot_u = 0.0;
                        for r in 0..bd {
                            let v = col_buf[r];
                            y_slice[r * h + col] = v;
                            dot_u += v * u_slice[r];
                        }
                        sc.b_hub[col] -= dot_u;
                    }
                    for r in 0..h {
                        let row_off = r * h;
                        for col in 0..=r {
                            let mut s_acc = 0.0;
                            for k in 0..bd {
                                s_acc += y_slice[k * h + r] * y_slice[k * h + col];
                            }
                            sc.s_hub[row_off + col] -= s_acc;
                        }
                    }
                }
            }
        }

        if h > 0 {
            // #391 Schur SPD cancellation guard: fall back cleanly before Cholesky or RNG.
            for r in 0..h {
                for col in (r + 1)..h {
                    sc.s_hub[r * h + col] = sc.s_hub[col * h + r];
                }
                let dv = sc.s_hub[r * h + r];
                if !dv.is_finite() || dv <= 1e-12 * p_hub_diag_max[r] {
                    return Ok(FastEval::Fallback);
                }
            }
            if linalg::cholesky_f64(&mut sc.s_hub[..h * h], h).is_err() {
                return Ok(FastEval::Fallback);
            }
            for i in 0..h {
                let lh = sc.s_hub[i * h + i];
                if !lh.is_finite() || lh * lh <= 1e-12 * p_hub_diag_max[i] {
                    return Ok(FastEval::Fallback);
                }
                log_det += 2.0 * lh.ln();
            }
            linalg::solve_lower(&sc.s_hub[..h * h], h, &mut sc.b_hub[..h]);
            for &u_i in &sc.b_hub[..h] {
                quad += u_i * u_i;
            }
        }

        Ok(FastEval::Ok(Some((c_scalar, log_det, quad))))
    }

    /// Value-only `f64` evaluation using the exact same compiled `Program`, pre-hoisted constant
    /// buffers, standardized scale arithmetic, and branchless arrowhead Schur algebra as
    /// [`Self::eval_val_grad_with_scratch`] so `eval_log_density` and `eval_log_density_grad`
    /// are bit-for-bit identical.
    pub(super) fn eval_val_f64(&self, src: &dyn SlotSource<f64>) -> IrResult<FastEval<f64>> {
        with_dyn_arrow_scratch(self.program.id(), |sc| {
            match self.assemble_and_factor_f64::<false>(src, sc, false)? {
                FastEval::Fallback => Ok(FastEval::Fallback),
                FastEval::Ok(None) => Ok(FastEval::Ok(f64::NEG_INFINITY)),
                FastEval::Ok(Some((c_scalar, log_det, quad))) => {
                    #[allow(clippy::cast_precision_loss)]
                    let value =
                        c_scalar + 0.5 * quad + (self.dim as f64) * HALF_LN_2PI - 0.5 * log_det;
                    Ok(FastEval::Ok(value))
                }
            }
        })
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn eval_val_grad(
        &self,
        src: &dyn SlotSource<f64>,
    ) -> IrResult<FastEval<(f64, FastSlotGrads)>> {
        let mut grads = FastSlotGrads::new();
        match self.eval_val_grad_into(src, &mut grads)? {
            FastEval::Ok(v) => Ok(FastEval::Ok((v, grads))),
            FastEval::Fallback => Ok(FastEval::Fallback),
        }
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn eval_val_grad_into<S: SlotGradSink + ?Sized>(
        &self,
        src: &dyn SlotSource<f64>,
        grads: &mut S,
    ) -> IrResult<FastEval<f64>> {
        with_dyn_arrow_scratch(self.program.id(), |sc| {
            self.eval_val_grad_with_scratch(src, sc, grads)
        })
    }

    #[allow(clippy::too_many_lines)]
    fn eval_val_grad_with_scratch<S: SlotGradSink + ?Sized>(
        &self,
        src: &dyn SlotSource<f64>,
        sc: &mut DynamicArrowScratch,
        grads: &mut S,
    ) -> IrResult<FastEval<f64>> {
        let d = self.dim;
        let h = self.h_dim;

        let (c_scalar, log_det, quad) =
            match self.assemble_and_factor_f64::<true>(src, sc, false)? {
                FastEval::Fallback => return Ok(FastEval::Fallback),
                FastEval::Ok(None) => return Ok(FastEval::Ok(f64::NEG_INFINITY)),
                FastEval::Ok(Some(t)) => t,
            };

        sc.w_hub.resize(h, 0.0);
        sc.sigma_hub.resize(h * h, 0.0);
        if h > 0 {
            sc.w_hub[..h].copy_from_slice(&sc.b_hub[..h]);
            linalg::solve_upper_t(&sc.s_hub[..h * h], h, &mut sc.w_hub[..h]);
            linalg::chol_inverse_sym(&sc.s_hub[..h * h], h, &mut sc.sigma_hub[..h * h]);
        }

        #[allow(clippy::cast_precision_loss)]
        let value = c_scalar + 0.5 * quad + (d as f64) * HALF_LN_2PI - 0.5 * log_det;

        // Compute exact conditional mean `w` and Takahashi/Schur selected inverse blocks
        // `(P^{-1})_{HH} = sigma_hub`, `(P^{-1})_{jH} = sigma_jh`, `(P^{-1})_{jj} = sigma_jj`.
        sc.w_full.resize(d, 0.0);
        for (hi, &hc) in self.hub_coords.iter().enumerate() {
            sc.w_full[hc] = sc.w_hub[hi];
        }
        sc.k_mats.resize(self.total_c_len, 0.0);
        sc.sigma_jh.resize(self.total_c_len, 0.0);
        sc.sigma_jj.resize(self.total_d_len, 0.0);
        let mut d_inv_buf = [0.0_f64; MAX_ARROWHEAD_BLOCK * MAX_ARROWHEAD_BLOCK];
        let mut col_buf = [0.0_f64; MAX_ARROWHEAD_BLOCK];

        for bi in 0..self.leaf_blocks.len() {
            let bd = self.leaf_dims[bi];
            let d_off = self.leaf_d_off[bi];
            let b_off = self.leaf_b_off[bi];
            let l_slice = &sc.d_mats[d_off..d_off + bd * bd];
            let u_slice = &sc.u_leaves[b_off..b_off + bd];
            let sjj_slice = &mut sc.sigma_jj[d_off..d_off + bd * bd];
            if bd == 1 {
                let l00 = l_slice[0];
                let inv_l00 = 1.0 / l00;
                let inv_d00 = inv_l00 * inv_l00;
                let mut rhs = u_slice[0];
                let mut extra_var = 0.0;
                if h > 0 {
                    let c_off = self.leaf_c_off[bi];
                    let y_slice = &sc.y_mats[c_off..c_off + h];
                    let k_slice = &mut sc.k_mats[c_off..c_off + h];
                    let sjh_slice = &mut sc.sigma_jh[c_off..c_off + h];
                    for col in 0..h {
                        rhs -= y_slice[col] * sc.w_hub[col];
                        k_slice[col] = y_slice[col] * inv_l00;
                    }
                    for col in 0..h {
                        let sh_col = &sc.sigma_hub[col * h..(col + 1) * h];
                        let mut acc = 0.0;
                        for r in 0..h {
                            acc += k_slice[r] * sh_col[r];
                        }
                        sjh_slice[col] = -acc;
                        extra_var += acc * k_slice[col];
                    }
                }
                sc.w_full[self.leaf_blocks[bi][0]] = rhs * inv_l00;
                sjj_slice[0] = inv_d00 + extra_var;
            } else {
                let mut wj = [0.0_f64; MAX_ARROWHEAD_BLOCK];
                wj[..bd].copy_from_slice(u_slice);
                linalg::chol_inverse_sym(l_slice, bd, &mut d_inv_buf[..bd * bd]);
                sjj_slice.copy_from_slice(&d_inv_buf[..bd * bd]);
                if h > 0 {
                    let c_off = self.leaf_c_off[bi];
                    let y_slice = &sc.y_mats[c_off..c_off + bd * h];
                    let k_slice = &mut sc.k_mats[c_off..c_off + bd * h];
                    let sjh_slice = &mut sc.sigma_jh[c_off..c_off + bd * h];
                    for r in 0..bd {
                        let mut yw = 0.0;
                        for col in 0..h {
                            yw += y_slice[r * h + col] * sc.w_hub[col];
                        }
                        wj[r] -= yw;
                    }
                    for col in 0..h {
                        for r in 0..bd {
                            col_buf[r] = y_slice[r * h + col];
                        }
                        linalg::solve_upper_t(l_slice, bd, &mut col_buf[..bd]);
                        for r in 0..bd {
                            k_slice[r * h + col] = col_buf[r];
                        }
                    }
                    for r in 0..bd {
                        for col in 0..h {
                            let sh_col = &sc.sigma_hub[col * h..(col + 1) * h];
                            let mut acc = 0.0;
                            for p in 0..h {
                                acc += k_slice[r * h + p] * sh_col[p];
                            }
                            sjh_slice[r * h + col] = -acc;
                        }
                    }
                    for r1 in 0..bd {
                        for r2 in 0..=r1 {
                            let mut acc = 0.0;
                            for col in 0..h {
                                acc -= sjh_slice[r1 * h + col] * k_slice[r2 * h + col];
                            }
                            sjj_slice[r1 * bd + r2] += acc;
                            if r1 != r2 {
                                sjj_slice[r2 * bd + r1] += acc;
                            }
                        }
                    }
                }
                linalg::solve_upper_t(l_slice, bd, &mut wj[..bd]);
                for (li, &c) in self.leaf_blocks[bi].iter().enumerate() {
                    sc.w_full[c] = wj[li];
                }
            }
        }

        // Seed standardized Fisher-identity adjoints directly into the shared Program's adjoint
        // buffer, then run ONE SIMD-batched reverse pass back to `used_slots`.
        let n_sig = self.unique_sigma_vals.len();
        self.program.clear_adjoints(&mut sc.prog_scratch);
        sc.sig_d_log_s.resize(n_sig, 0.0);
        sc.sig_d_log_s[..n_sig].fill(0.0);

        let vals = &sc.prog_scratch.vals;
        let adj = &mut sc.prog_scratch.adj;
        let w_full = &sc.w_full[..d];
        let sigma_hub = &sc.sigma_hub[..h * h];
        let sigma_jh = &sc.sigma_jh[..self.total_c_len];
        let sigma_jj = &sc.sigma_jj[..self.total_d_len];
        let leaf_dims = &self.leaf_dims;
        let leaf_d_off = &self.leaf_d_off;
        let leaf_c_off = &self.leaf_c_off;
        let mut h_std = [0.0_f64; MAX_ARROWHEAD_HUB];
        let mut l_std = [0.0_f64; MAX_ARROWHEAD_BLOCK];

        for m in &self.compiled_members {
            let (inv_s, s) = if m.sigma_idx == u32::MAX {
                (1.0, 1.0)
            } else {
                let si = m.sigma_idx as usize;
                (sc.sig_inv_s[si], sc.sig_s[si])
            };
            let r_std = scale_by_sigma(vals[m.r0_val as usize], inv_s, s);
            let ll0 = m.leaf_start as usize;
            let n_leaf = m.leaf_len as usize;
            let hl0 = m.hub_start as usize;
            let n_hub = m.hub_len as usize;
            let h_coords = &self.hub_term_coords[hl0..hl0 + n_hub];
            let h_locs = &self.hub_term_locals[hl0..hl0 + n_hub];
            let h_vals = &self.hub_term_vals[hl0..hl0 + n_hub];

            let mut z_mu = r_std;
            for a in 0..n_hub {
                let cs = scale_by_sigma(vals[h_vals[a] as usize], inv_s, s);
                h_std[a] = cs;
                z_mu += cs * w_full[h_coords[a] as usize];
            }

            let mut q_std = 0.0_f64;
            if n_leaf == 1 {
                let bi = m.leaf_block as usize;
                let r1 = self.leaf_term_locals[ll0] as usize;
                let c_leaf = scale_by_sigma(vals[self.leaf_term_vals[ll0] as usize], inv_s, s);
                let w_leaf = w_full[self.leaf_term_coords[ll0] as usize];
                z_mu += c_leaf * w_leaf;
                let jj_val = sigma_jj[leaf_d_off[bi] + r1 * leaf_dims[bi] + r1];
                let jh_row = leaf_c_off[bi] + r1 * h;
                let mut sc_leaf = jj_val * c_leaf;
                for a in 0..n_hub {
                    let h1 = h_locs[a] as usize;
                    let ch = h_std[a];
                    let sjh_v = sigma_jh[jh_row + h1];
                    sc_leaf += sjh_v * ch;
                    let mut sc_h = sjh_v * c_leaf;
                    let hh_row = h1 * h;
                    for b in 0..n_hub {
                        sc_h += sigma_hub[hh_row + h_locs[b] as usize] * h_std[b];
                    }
                    q_std += ch * sc_h;
                    adj[h_vals[a] as usize] -= m.mult
                        * scale_by_sigma(z_mu * w_full[h_coords[a] as usize] + sc_h, inv_s, s);
                }
                q_std += c_leaf * sc_leaf;
                adj[self.leaf_term_vals[ll0] as usize] -=
                    m.mult * scale_by_sigma(z_mu * w_leaf + sc_leaf, inv_s, s);
            } else if n_leaf == 0 {
                for a in 0..n_hub {
                    let h1 = h_locs[a] as usize;
                    let ch = h_std[a];
                    let hh_row = h1 * h;
                    let mut sc_h = 0.0_f64;
                    for b in 0..n_hub {
                        sc_h += sigma_hub[hh_row + h_locs[b] as usize] * h_std[b];
                    }
                    q_std += ch * sc_h;
                    adj[h_vals[a] as usize] -= m.mult
                        * scale_by_sigma(z_mu * w_full[h_coords[a] as usize] + sc_h, inv_s, s);
                }
            } else {
                let bi = m.leaf_block as usize;
                let bd = leaf_dims[bi];
                let d_off = leaf_d_off[bi];
                let c_off = leaf_c_off[bi];
                let l_coords = &self.leaf_term_coords[ll0..ll0 + n_leaf];
                let l_locs = &self.leaf_term_locals[ll0..ll0 + n_leaf];
                let l_vals = &self.leaf_term_vals[ll0..ll0 + n_leaf];
                for a in 0..n_leaf {
                    let cs = scale_by_sigma(vals[l_vals[a] as usize], inv_s, s);
                    l_std[a] = cs;
                    z_mu += cs * w_full[l_coords[a] as usize];
                }
                for a in 0..n_leaf {
                    let r1 = l_locs[a] as usize;
                    let c1 = l_std[a];
                    let jj_row = d_off + r1 * bd;
                    let jh_row = c_off + r1 * h;
                    let mut sc_l = 0.0_f64;
                    for b in 0..n_leaf {
                        sc_l += sigma_jj[jj_row + l_locs[b] as usize] * l_std[b];
                    }
                    for b in 0..n_hub {
                        sc_l += sigma_jh[jh_row + h_locs[b] as usize] * h_std[b];
                    }
                    q_std += c1 * sc_l;
                    adj[l_vals[a] as usize] -= m.mult
                        * scale_by_sigma(z_mu * w_full[l_coords[a] as usize] + sc_l, inv_s, s);
                }
                for a in 0..n_hub {
                    let h1 = h_locs[a] as usize;
                    let ch = h_std[a];
                    let hh_row = h1 * h;
                    let mut sc_h = 0.0_f64;
                    for b in 0..n_leaf {
                        let r2 = l_locs[b] as usize;
                        sc_h += sigma_jh[c_off + r2 * h + h1] * l_std[b];
                    }
                    for b in 0..n_hub {
                        sc_h += sigma_hub[hh_row + h_locs[b] as usize] * h_std[b];
                    }
                    q_std += ch * sc_h;
                    adj[h_vals[a] as usize] -= m.mult
                        * scale_by_sigma(z_mu * w_full[h_coords[a] as usize] + sc_h, inv_s, s);
                }
            }
            adj[m.r0_val as usize] -= m.mult * scale_by_sigma(z_mu, inv_s, s);
            if m.sigma_idx != u32::MAX {
                let si = m.sigma_idx as usize;
                sc.sig_d_log_s[si] += m.mult * (z_mu * z_mu + q_std - 1.0);
            }
        }

        for (si, &s_val) in self.unique_sigma_vals.iter().enumerate() {
            adj[s_val as usize] +=
                scale_by_sigma(sc.sig_d_log_s[si], sc.sig_inv_s[si], sc.sig_s[si]);
        }

        self.program.reverse(&mut sc.prog_scratch);
        let slot_adjs = &sc.prog_scratch.adj[..self.used_slots.len()];
        for (&gs, &g) in self.used_slots.iter().zip(slot_adjs) {
            grads.add_grad(gs, g);
        }
        Ok(FastEval::Ok(value))
    }

    pub(super) fn sample_conditional(
        &self,
        src: &dyn SlotSource<f64>,
        rng: &mut Substream,
    ) -> IrResult<FastEval<Vec<f64>>> {
        with_dyn_arrow_scratch(self.program.id(), |sc| {
            self.sample_conditional_with_scratch(src, rng, sc)
        })
    }

    #[allow(clippy::too_many_lines)]
    fn sample_conditional_with_scratch(
        &self,
        src: &dyn SlotSource<f64>,
        rng: &mut Substream,
        sc: &mut DynamicArrowScratch,
    ) -> IrResult<FastEval<Vec<f64>>> {
        let d = self.dim;
        let h = self.h_dim;

        // Shared range-safe standardized assembly + leaf Cholesky + #391 hub Schur cancellation
        // guard, all completed BEFORE consuming any RNG.
        match self.assemble_and_factor_f64::<false>(src, sc, true)? {
            FastEval::Fallback => return Ok(FastEval::Fallback),
            FastEval::Ok(None) => {
                return Err(IrError::NotPositiveDefinite(
                    "invalid precision in dynamic block arrowhead conditional sample".into(),
                ));
            }
            FastEval::Ok(Some(_)) => {}
        }

        sc.w_hub.resize(h, 0.0);
        if h > 0 {
            for i in 0..h {
                sc.w_hub[i] = sc.b_hub[i] + rng.normal_f64();
            }
            linalg::solve_upper_t(&sc.s_hub[..h * h], h, &mut sc.w_hub[..h]);
        }

        let mut out = vec![0.0_f64; d];
        for (hi, &hc) in self.hub_coords.iter().enumerate() {
            out[hc] = sc.w_hub[hi];
        }
        for bi in 0..self.leaf_blocks.len() {
            let bd = self.leaf_dims[bi];
            let d_off = self.leaf_d_off[bi];
            let b_off = self.leaf_b_off[bi];
            let l_slice = &sc.d_mats[d_off..d_off + bd * bd];
            let u_slice = &sc.u_leaves[b_off..b_off + bd];
            if bd == 1 {
                let mut rhs = u_slice[0] + rng.normal_f64();
                if h > 0 {
                    let c_off = self.leaf_c_off[bi];
                    let y_slice = &sc.y_mats[c_off..c_off + h];
                    for col in 0..h {
                        rhs -= y_slice[col] * sc.w_hub[col];
                    }
                }
                out[self.leaf_blocks[bi][0]] = rhs / l_slice[0];
            } else {
                let mut rhs = [0.0_f64; MAX_ARROWHEAD_BLOCK];
                for r in 0..bd {
                    let mut v = u_slice[r] + rng.normal_f64();
                    if h > 0 {
                        let c_off = self.leaf_c_off[bi];
                        let y_slice = &sc.y_mats[c_off..c_off + bd * h];
                        for col in 0..h {
                            v -= y_slice[r * h + col] * sc.w_hub[col];
                        }
                    }
                    rhs[r] = v;
                }
                linalg::solve_upper_t(l_slice, bd, &mut rhs[..bd]);
                for (li, &c) in self.leaf_blocks[bi].iter().enumerate() {
                    out[c] = rhs[li];
                }
            }
        }
        Ok(FastEval::Ok(out))
    }
}

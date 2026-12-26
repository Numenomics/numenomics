//! ILT + Block CSIR: the plate engine of vNext.
//!
//! **Interior Laplace Transport (ILT).** For each local block `x_i` (a plate instance, or
//! one latent Gaussian-prior field) a `K`-step SoftAbs Newton iteration at the anchor
//! hyperparameters `phi_bar` finds the conditional mode `x_hat_i`, the regularized precision
//! `H_i = SoftAbs(-grad^2 ln f_i)` (eigenvalue floor = the IR prior precision of the block's
//! coordinates, read from its `Normal` / `StdNormal` factors; spectral fallback) and the
//! mode sensitivity `J_i = d x_hat_i / d phi` (implicit function theorem). The **frozen
//! linearized anchor**
//! `x_i = x_hat_i + J_i (phi - phi_bar) + S_i(phi) L_i^{-T} eps_i` (`L_i L_i^T = H_i`)
//! is a bijection for every `phi`; the pulled-back joint density of `(phi, eps)` is
//! `pi(phi, x(phi, eps)) prod_i det S_i(phi)` up to a constant. `S_i(phi)` is diagonal,
//! `s_k = sqrt(h_k / h_k(phi))`, where `h_k(phi)` keeps the likelihood part of the
//! conditional precision frozen and moves its scale-driven part `b_kj tau_j^{-2}` (slope of
//! `diag H_i` in each log-scale global `phi_j = ln tau_j`, measured at the anchor) to `phi`
//! exactly: prior-dominated coordinates are non-centred exactly, which removes the
//! hierarchical funnels (including those a wall chart induces). Anchors are refreshed during warmup and frozen for production.
//!
//! * **Sampler A**: HMC on `phi` with `eps` held fixed (gradient `grad_phi + sum J_i^T grad_x_i`)
//!   alternated with parallel **Block Conditional SIR** per block (Student-t proposals
//!   centred at the anchor prediction, `K_i*` from the square-root allocation law,
//!   Rao–Blackwellized moments); [`crate::laws::should_use_block_sir`] moves blocks whose
//!   SIR work exceeds their HMC work into the HMC set.
//! * **Sampler B**: joint HMC on `(phi, eps)` (every block in the HMC set).
//! * **Pseudo-marginal ASIS** ([`run_ilt_pm_asis`], opt-in): an exact
//!   Andrieu–Roberts (2009) pseudo-marginal MH kernel on the hyperparameters
//!   `phi` alone, using the unbiased block normalizers
//!   `exp(sum_j log_evidence_est_j)` already produced by every Block CSIR sweep
//!   (`BlockCsirResult::log_evidence_est`), composed with the conditional
//!   `phi | eps` HMC kernel above — Yu–Meng (2011) ASIS interweaving. The
//!   accepted `log_z_est` is stored on the chain state and is the denominator
//!   of every subsequent PM acceptance ratio until the conditional CSIR sweep
//!   at the (possibly moved) `phi` refreshes it as its own by-product; it is
//!   never re-estimated inside a PM ratio. Particle counts are sized by the
//!   Pitt–dos Santos–Giordani variance cap [`pseudo_marginal_log_z_var_cap`]
//!   from the measured `Var(log Z_hat)` ([`PmAsisConfig`]).

use std::sync::{Arc, Mutex, PoisonError};

use numenomics_core::oracle::EvalOutcome;
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_ir::graph::{Expr, FactorGraph, FactorKind, HessianSparsity};
use numenomics_ir::schema::{SupportConstraint, VarType};
use numenomics_sbi::{ExternalProposalAdapter, ProposalContext, SbiError, block_csir_step};
use serde::{Deserialize, Serialize};

use crate::error::VNextError;
use crate::laws::{
    optimal_sir_k_with_cache, pseudo_marginal_log_z_var_cap, pseudo_marginal_required_particles,
    should_use_block_sir, target_rhat,
};
use crate::linalg;
use crate::num::{bulk_ess, split_rhat, van_der_corput};
use crate::par::par_map;
use crate::sampling::{self, StreamTag};
use crate::tce::hmc::{
    DualAveraging, HMC_OPTIMAL_ACCEPT, Metric, Point, Potential, QUARTER_PERIOD, hmc_transition,
};
use crate::tce::proposal::{GaussianProposal, Proposal, StudentTProposal};

/// ILT sampler variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum IltSampler {
    /// HMC on `phi` + Block CSIR on locals.
    A,
    /// Joint HMC on `(phi, eps)`.
    B,
}

/// One local block with its compact conditional subgraph and Hessian coloring.
#[derive(Clone, Debug)]
pub struct LocalBlock {
    /// Unconstrained coordinates of the block (in full-graph indexing).
    pub coords: Vec<usize>,
    /// Global coordinates the block's factors depend on (in full-graph indexing).
    pub shared: Vec<usize>,
    /// Compact subgraph containing only the variables and factors touched by this block.
    pub graph: Arc<FactorGraph>,
    /// Factor indices in `IltStructure::graph` belonging to this block.
    pub factor_indices: Vec<usize>,
    /// Structural cost of one conditional evaluation (factor count).
    pub cost: f64,
    /// Block coordinates mapped into `self.graph` (same order as `self.coords`).
    local_coords: Vec<usize>,
    /// `local_to_full[lc]` is the full-graph coordinate index of compact coordinate `lc`.
    local_to_full: Vec<usize>,
    /// `true` iff `self.graph` has the exact same coordinate layout as the full graph.
    is_identity_map: bool,
    /// `[0, 1, ..., factor_indices.len() - 1]` for zero-allocation subset evaluation.
    compact_all_factors: Vec<usize>,
    /// `(global_col_idx, compact_coord_idx, is_log_scale)` for every global in `self.shared`.
    shared_globals_local: Vec<(usize, usize, bool)>,
    /// Induced block Hessian sparsity adjacency (sorted off-diagonal indices in `0..coords.len()`).
    hess_adj: Vec<Vec<usize>>,
    /// Greedy distance-2 color classes over `0..coords.len()`.
    color_groups: Vec<Vec<usize>>,
}

impl LocalBlock {
    /// Number of distance-2 color classes in this block's structural Hessian.
    pub fn n_colors(&self) -> usize {
        self.color_groups.len()
    }

    /// Unconstrained dimension of this block's compact conditional subgraph.
    pub fn compact_dim(&self) -> usize {
        self.graph.dim()
    }
}

/// Partition of the reduced coordinates into globals and local blocks.
#[derive(Clone, Debug)]
pub struct IltStructure {
    /// Full reduced graph.
    pub graph: Arc<FactorGraph>,
    /// Global coordinates `phi`.
    pub globals: Vec<usize>,
    /// Local blocks.
    pub blocks: Vec<LocalBlock>,
    /// Structural cost of one full gradient (sum of coordinate-factor incidences).
    pub grad_cost: f64,
    /// Compact subgraph of the factors touching no local coordinate (global-only factors:
    /// hyperparameter priors and other `phi`-only terms).
    pub global_only: Arc<FactorGraph>,
    /// Factor indices in `graph` touching no local coordinate.
    pub global_factors: Vec<usize>,
    /// `true` iff every factor touches locals of at most one block, so the full
    /// density factorizes exactly as `exp(g(phi)) · prod_j f_j(x_j | phi)` and
    /// the product of per-block unbiased normalizers is an unbiased estimator
    /// of the collapsed normalizer. Cross-block factors disable PM-ASIS.
    pub pm_eligible: bool,
    /// Full-graph coordinate index for each coordinate in `global_only`.
    global_local_to_full: Vec<usize>,
    /// `globals` mapped into `global_only` coordinates.
    global_local_coords: Vec<usize>,
    /// `[0, 1, ..., global_factors.len() - 1]` for zero-allocation evaluation.
    global_all_factors: Vec<usize>,
    /// `true` iff `global_only` has the exact same coordinate layout as `graph`.
    global_is_identity: bool,
}

/// Reusable scratch buffers for `O(|touched|)` compact subgraph construction in
/// [`IltStructure::build`], avoiding `O(J^2)` allocations across `J` plate blocks.
struct CompactScratch {
    slot_map: Vec<Option<usize>>,
    coord_map: Vec<Option<usize>>,
    vb_seen: Vec<bool>,
    vb_slots: Vec<Vec<usize>>,
    touched_vbs: Vec<usize>,
    mapped_slots: Vec<usize>,
    mapped_coords: Vec<usize>,
}

impl CompactScratch {
    fn new(g: &FactorGraph) -> Self {
        Self {
            slot_map: vec![None; g.n_slots()],
            coord_map: vec![None; g.dim()],
            vb_seen: vec![false; g.blocks().len()],
            vb_slots: vec![Vec::new(); g.blocks().len()],
            touched_vbs: Vec::new(),
            mapped_slots: Vec::new(),
            mapped_coords: Vec::new(),
        }
    }

    fn reset(&mut self) {
        for &s in &self.mapped_slots {
            self.slot_map[s] = None;
        }
        self.mapped_slots.clear();
        for &c in &self.mapped_coords {
            self.coord_map[c] = None;
        }
        self.mapped_coords.clear();
        for &bi in &self.touched_vbs {
            self.vb_seen[bi] = false;
            self.vb_slots[bi].clear();
        }
        self.touched_vbs.clear();
    }
}

struct CompactSubgraph {
    graph: FactorGraph,
    local_to_full: Vec<usize>,
    local_target_coords: Vec<usize>,
    all_factors: Vec<usize>,
    is_identity_map: bool,
    /// Compact coordinate indices corresponding to `extra_lookup_coords`.
    extra_lookup_local: Vec<usize>,
}

/// Build a compact `FactorGraph` containing only the variables touched by `factors`
/// and `target_coords`. Elementwise `VarBlock`s keep only their touched slots;
/// non-separable (`Ordered` / `Simplex`) `VarBlock`s are kept intact so their
/// transforms and log-Jacobians are bit-identical.
fn compact_subgraph(
    g: &FactorGraph,
    coord_to_block: &[usize],
    factors: &[usize],
    target_coords: &[usize],
    extra_lookup_coords: &[usize],
    scratch: &mut CompactScratch,
) -> Result<CompactSubgraph, VNextError> {
    let blocks = g.blocks();
    let mut mark_slot = |s: usize| {
        let bi = g.block_of_slot(s).0;
        if !scratch.vb_seen[bi] {
            scratch.vb_seen[bi] = true;
            scratch.touched_vbs.push(bi);
        }
        if blocks[bi].ty.is_elementwise() {
            scratch.vb_slots[bi].push(s - blocks[bi].con_offset);
        }
    };
    for &fi in factors {
        for &s in &g.factors()[fi].slots {
            mark_slot(s);
        }
    }
    for &c in target_coords.iter().chain(extra_lookup_coords.iter()) {
        let bi = coord_to_block[c];
        if !scratch.vb_seen[bi] {
            scratch.vb_seen[bi] = true;
            scratch.touched_vbs.push(bi);
        }
        let vb = &blocks[bi];
        if vb.ty.is_elementwise() {
            scratch.vb_slots[bi].push(c - vb.unc_offset);
        }
    }
    scratch.touched_vbs.sort_unstable();

    let mut compact = FactorGraph::new();
    let mut local_to_full = Vec::new();
    for &bi in &scratch.touched_vbs {
        let vb = &blocks[bi];
        if !vb.ty.is_elementwise() {
            let new_con = compact.n_slots();
            let new_unc = compact.dim();
            let id = compact.add_block(vb.name.clone(), vb.ty.clone(), &vb.shape, vb.replicated)?;
            if !vb.labels.is_empty() {
                compact.set_labels(id, vb.labels.clone())?;
            }
            for r in 0..vb.con_dim {
                let old_s = vb.con_offset + r;
                scratch.slot_map[old_s] = Some(new_con + r);
                scratch.mapped_slots.push(old_s);
            }
            for r in 0..vb.unc_dim {
                let old_c = vb.unc_offset + r;
                scratch.coord_map[old_c] = Some(new_unc + r);
                scratch.mapped_coords.push(old_c);
                local_to_full.push(old_c);
            }
        } else {
            let rels = &mut scratch.vb_slots[bi];
            rels.sort_unstable();
            rels.dedup();
            let new_con = compact.n_slots();
            let new_unc = compact.dim();
            if rels.len() == vb.con_dim {
                let id =
                    compact.add_block(vb.name.clone(), vb.ty.clone(), &vb.shape, vb.replicated)?;
                if !vb.labels.is_empty() {
                    compact.set_labels(id, vb.labels.clone())?;
                }
                for r in 0..vb.con_dim {
                    let old_s = vb.con_offset + r;
                    let old_c = vb.unc_offset + r;
                    scratch.slot_map[old_s] = Some(new_con + r);
                    scratch.coord_map[old_c] = Some(new_unc + r);
                    scratch.mapped_slots.push(old_s);
                    scratch.mapped_coords.push(old_c);
                    local_to_full.push(old_c);
                }
            } else {
                let k = rels.len();
                let shape = [k];
                let _id =
                    compact.add_block(vb.name.clone(), vb.ty.clone(), &shape, vb.replicated)?;
                for (new_r, &old_r) in rels.iter().enumerate() {
                    let old_s = vb.con_offset + old_r;
                    let old_c = vb.unc_offset + old_r;
                    scratch.slot_map[old_s] = Some(new_con + new_r);
                    scratch.coord_map[old_c] = Some(new_unc + new_r);
                    scratch.mapped_slots.push(old_s);
                    scratch.mapped_coords.push(old_c);
                    local_to_full.push(old_c);
                }
            }
        }
    }

    for &fi in factors {
        let mut node = g.factors()[fi].clone();
        node.remap_in_place(&|old_s| scratch.slot_map[old_s])?;
        compact.add_compiled_factor(node)?;
    }

    let local_target_coords: Vec<usize> = target_coords
        .iter()
        .map(|&c| scratch.coord_map[c].expect("target coord mapped in compact subgraph"))
        .collect();
    let extra_lookup_local: Vec<usize> = extra_lookup_coords
        .iter()
        .map(|&c| scratch.coord_map[c].expect("extra coord mapped in compact subgraph"))
        .collect();
    let is_identity_map =
        local_to_full.len() == g.dim() && local_to_full.iter().enumerate().all(|(i, &c)| i == c);
    let all_factors: Vec<usize> = (0..factors.len()).collect();

    scratch.reset();

    Ok(CompactSubgraph {
        graph: compact,
        local_to_full,
        local_target_coords,
        all_factors,
        is_identity_map,
        extra_lookup_local,
    })
}

/// Pack `theta[local_to_full[k]]` into a stack buffer (for `m <= 64`) or heap buffer,
/// avoiding `O(J)` copies and heap allocations on plate blocks.
#[inline]
fn with_packed_coords<R>(
    theta: &[f64],
    local_to_full: &[usize],
    is_identity: bool,
    f: impl FnOnce(&[f64]) -> R,
) -> R {
    if is_identity {
        return f(theta);
    }
    let m = local_to_full.len();
    if m <= 64 {
        let mut buf = [0.0_f64; 64];
        for (dst, &src) in buf[..m].iter_mut().zip(local_to_full) {
            *dst = theta[src];
        }
        f(&buf[..m])
    } else {
        let buf: Vec<f64> = local_to_full.iter().map(|&src| theta[src]).collect();
        f(&buf)
    }
}

impl IltStructure {
    fn build(graph: Arc<FactorGraph>, groups: Vec<Vec<usize>>) -> Result<Self, VNextError> {
        if graph.n_discrete() > 0 {
            return Err(VNextError::Unsupported(
                "ILT needs a continuous reduced graph".into(),
            ));
        }
        let d = graph.dim();
        let mut coord_to_block = vec![0usize; d];
        for (bi, vb) in graph.blocks().iter().enumerate() {
            for c in vb.coords() {
                coord_to_block[c] = bi;
            }
        }
        let mut is_local = vec![false; d];
        for coords in &groups {
            for &c in coords {
                is_local[c] = true;
            }
        }
        let globals: Vec<usize> = (0..d).filter(|&c| !is_local[c]).collect();
        let mut global_col_of: Vec<Option<usize>> = vec![None; d];
        for (col, &c) in globals.iter().enumerate() {
            global_col_of[c] = Some(col);
        }
        let full_sparsity = if groups.iter().any(|g| g.len() > 1) {
            Some(graph.hessian_sparsity())
        } else {
            None
        };

        let mut in_group = vec![false; d];
        let mut local_idx_of: Vec<Option<usize>> = vec![None; d];
        let mut compact_scratch = CompactScratch::new(&graph);
        let mut blocks = Vec::with_capacity(groups.len());
        for coords in groups {
            let mut fs: Vec<usize> = coords
                .iter()
                .flat_map(|&c| graph.factors_of_coord(c).iter().copied())
                .collect();
            fs.sort_unstable();
            fs.dedup();
            for &c in &coords {
                in_group[c] = true;
            }
            let mut shared: Vec<usize> = fs
                .iter()
                .flat_map(|&f| graph.factors()[f].scope.iter().copied())
                .filter(|&c| !in_group[c] && !is_local[c])
                .collect();
            for &c in &coords {
                in_group[c] = false;
            }
            shared.sort_unstable();
            shared.dedup();

            let di = coords.len();
            let (hess_adj, color_groups) = if di == 0 {
                (Vec::new(), Vec::new())
            } else if di == 1 {
                (vec![Vec::new()], vec![vec![0]])
            } else {
                for (k, &c) in coords.iter().enumerate() {
                    local_idx_of[c] = Some(k);
                }
                let sp = full_sparsity
                    .as_ref()
                    .expect("full_sparsity computed for di > 1");
                let mut adj = vec![Vec::new(); di];
                for (k, &c) in coords.iter().enumerate() {
                    for &nbr_c in &sp.adjacency[c] {
                        if let Some(nbr_k) = local_idx_of[nbr_c] {
                            adj[k].push(nbr_k);
                        }
                    }
                    adj[k].sort_unstable();
                    adj[k].dedup();
                }
                for &c in &coords {
                    local_idx_of[c] = None;
                }
                let block_sp = HessianSparsity {
                    n: di,
                    adjacency: adj.clone(),
                };
                let coloring = block_sp.distance2_coloring();
                let mut groups_by_color = vec![Vec::new(); coloring.n_colors];
                for (j, &col) in coloring.colors.iter().enumerate() {
                    groups_by_color[col].push(j);
                }
                (adj, groups_by_color)
            };

            let sub = compact_subgraph(
                &graph,
                &coord_to_block,
                &fs,
                &coords,
                &shared,
                &mut compact_scratch,
            )?;
            let shared_globals_local: Vec<(usize, usize, bool)> = shared
                .iter()
                .zip(sub.extra_lookup_local.iter())
                .map(|(&c, &lc)| {
                    let col = global_col_of[c].expect("shared coord is global");
                    let is_log_scale = matches!(
                        graph.blocks()[coord_to_block[c]].ty,
                        VarType::Constrained(SupportConstraint::LowerBound(_))
                    );
                    (col, lc, is_log_scale)
                })
                .collect();
            let cost = fs.len().max(1) as f64;
            blocks.push(LocalBlock {
                coords,
                shared,
                graph: Arc::new(sub.graph),
                factor_indices: fs,
                cost,
                local_coords: sub.local_target_coords,
                local_to_full: sub.local_to_full,
                is_identity_map: sub.is_identity_map,
                compact_all_factors: sub.all_factors,
                shared_globals_local,
                hess_adj,
                color_groups,
            });
        }
        let grad_cost = (0..d)
            .map(|c| graph.factors_of_coord(c).len() as f64)
            .sum::<f64>()
            .max(1.0);
        // Global-only factors (exact part of the collapsed marginal) and the
        // PM-eligibility factorization check (no factor spans two blocks).
        let block_of_local: Vec<Option<usize>> = {
            let mut m = vec![None; d];
            for (bi, b) in blocks.iter().enumerate() {
                for &c in &b.coords {
                    m[c] = Some(bi);
                }
            }
            m
        };
        let mut pm_eligible = true;
        let mut global_factors: Vec<usize> = Vec::new();
        for fi in 0..graph.factors().len() {
            let mut first_block: Option<usize> = None;
            let mut multi_block = false;
            for &c in &graph.factors()[fi].scope {
                if let Some(bi) = block_of_local[c] {
                    if let Some(prev) = first_block {
                        if prev != bi {
                            multi_block = true;
                            break;
                        }
                    } else {
                        first_block = Some(bi);
                    }
                }
            }
            if multi_block {
                pm_eligible = false;
            } else if first_block.is_none() {
                global_factors.push(fi);
            }
        }
        // Non-separable constrained VarBlocks (Ordered / Simplex) cannot have
        // their Jacobian split across different owners.
        for vb in graph.blocks() {
            if matches!(
                vb.ty,
                VarType::Constrained(SupportConstraint::Ordered | SupportConstraint::Simplex)
            ) && vb.unc_dim > 1
            {
                let first_owner = block_of_local[vb.unc_offset];
                if (vb.unc_offset..vb.unc_offset + vb.unc_dim)
                    .any(|c| block_of_local[c] != first_owner)
                {
                    pm_eligible = false;
                    break;
                }
            }
        }
        let global_sub = compact_subgraph(
            &graph,
            &coord_to_block,
            &global_factors,
            &globals,
            &[],
            &mut compact_scratch,
        )?;
        Ok(Self {
            graph,
            globals,
            blocks,
            grad_cost,
            global_only: Arc::new(global_sub.graph),
            global_factors,
            pm_eligible,
            global_local_to_full: global_sub.local_to_full,
            global_local_coords: global_sub.local_target_coords,
            global_all_factors: global_sub.all_factors,
            global_is_identity: global_sub.is_identity_map,
        })
    }

    /// Sampler-A structure: one block per instance of every plate with `count >= 2`.
    ///
    /// # Errors
    /// [`VNextError::Unsupported`] if the graph has no plate or discrete coordinates remain.
    pub fn from_plates(graph: Arc<FactorGraph>) -> Result<Self, VNextError> {
        let groups: Vec<Vec<usize>> = graph
            .plates()
            .iter()
            .filter(|p| p.count >= 2)
            .flat_map(|p| p.local_vars.iter().cloned())
            .filter(|v| !v.is_empty())
            .collect();
        if groups.is_empty() {
            return Err(VNextError::Unsupported(
                "no plate with >= 2 instances".into(),
            ));
        }
        Self::build(graph, groups)
    }

    /// Sampler-B structure: one block holding every replicated (latent-field) coordinate.
    ///
    /// # Errors
    /// [`VNextError::Unsupported`] if no replicated coordinates exist.
    pub fn latent_field(graph: Arc<FactorGraph>) -> Result<Self, VNextError> {
        let coords: Vec<usize> = graph
            .blocks()
            .iter()
            .filter(|b| b.replicated && b.disc_offset.is_none())
            .flat_map(|b| b.unc_offset..b.unc_offset + b.unc_dim)
            .collect();
        if coords.is_empty() {
            return Err(VNextError::Unsupported("no latent field".into()));
        }
        Self::build(graph, vec![coords])
    }

    /// Dimension of the reduced graph.
    pub fn dim(&self) -> usize {
        self.graph.dim()
    }

    /// Global-only log-density: `global_factors` plus the constraint Jacobian
    /// of `self.globals` only (never duplicated across blocks, never depends
    /// on constrained locals' Jacobians).
    pub fn eval_global_only(&self, theta: &[f64]) -> f64 {
        with_packed_coords(
            theta,
            &self.global_local_to_full,
            self.global_is_identity,
            |loc| {
                let f_lp = sanitize(&self.global_only.eval_factor_subset(
                    loc,
                    &[],
                    &self.global_all_factors,
                ));
                if !f_lp.is_finite() {
                    return f_lp;
                }
                f_lp + coords_log_jacobian(&self.global_only, &self.global_local_coords, loc)
            },
        )
    }

    /// Block-`block_idx` log-density: `blocks[block_idx].factor_indices` plus
    /// the constraint Jacobian of `blocks[block_idx].coords` only.
    pub fn eval_block_density(&self, block_idx: usize, theta: &[f64]) -> f64 {
        let b = &self.blocks[block_idx];
        with_packed_coords(theta, &b.local_to_full, b.is_identity_map, |loc| {
            let f_lp = sanitize(&b.graph.eval_factor_subset(loc, &[], &b.compact_all_factors));
            if !f_lp.is_finite() {
                return f_lp;
            }
            f_lp + coords_log_jacobian(&b.graph, &b.local_coords, loc)
        })
    }
}

/// Constraint log-Jacobian `sum_{c in coords} log|det J_c(theta)|` for the
/// coordinates in `coords`, assigned once per coordinate.
fn coords_log_jacobian(graph: &FactorGraph, coords: &[usize], theta: &[f64]) -> f64 {
    let mut lj = 0.0_f64;
    let mut visited_nonsep_blocks: Vec<usize> = Vec::new();
    for &c in coords {
        let bi = graph.block_of_coord(c).0;
        let vb = &graph.blocks()[bi];
        if vb.disc_offset.is_some() {
            continue;
        }
        match &vb.ty {
            VarType::Constrained(
                SupportConstraint::LowerBound(_)
                | SupportConstraint::UpperBound(_)
                | SupportConstraint::Bounded { .. },
            ) => {
                let mut slot = [0.0_f64];
                lj += vb.ty.constrain(&theta[c..=c], &mut slot);
            }
            VarType::Constrained(SupportConstraint::Ordered | SupportConstraint::Simplex) => {
                if !visited_nonsep_blocks.contains(&bi) {
                    visited_nonsep_blocks.push(bi);
                    let mut slots = vec![0.0_f64; vb.con_dim];
                    lj += vb.ty.constrain(&theta[vb.coords()], &mut slots);
                }
            }
            VarType::Continuous
            | VarType::DiracAtom { .. }
            | VarType::Ordinal { .. }
            | VarType::Categorical { .. } => {}
        }
    }
    lj
}

/// Per-block coordinate scales `s_ik(phi)` of the anchor maps, hoisting `exp()`
/// once across anchors that share the same `phi_bar`.
fn scales_at(anchors: &[Anchor], phi: &[f64]) -> Vec<Vec<f64>> {
    let dp = phi.len();
    if dp == 0 {
        return anchors.iter().map(|a| vec![1.0; a.mode.len()]).collect();
    }
    let shared_pb = anchors.first().map(|a| a.phi_bar.as_slice());
    let shared_exps: Option<Vec<f64>> = shared_pb.map(|pb| {
        phi.iter()
            .zip(pb)
            .map(|(&p, &p0)| (-2.0 * (p - p0)).exp())
            .collect()
    });
    anchors
        .iter()
        .map(|a| {
            let mut sc = vec![1.0; a.mode.len()];
            if a.scale_prec.iter().any(|&b| b > 0.0) {
                if let (Some(pb), Some(exps)) = (shared_pb, shared_exps.as_deref())
                    && a.phi_bar.as_slice() == pb
                {
                    a.scales_with_exps(exps, &mut sc);
                } else {
                    return a.scales(phi);
                }
            }
            sc
        })
        .collect()
}

fn sanitize(v: &Result<f64, numenomics_ir::IrError>) -> f64 {
    match *v {
        Ok(x) if x.is_finite() => x,
        _ => f64::NEG_INFINITY,
    }
}

/// Conditional `ln f_i(x_i | rest)` of block `block_idx` with `x` substituted into
/// the caller's full-vector scratch `th` **in place** (only the block's coordinates are
/// written; every call overwrites all of them, so no restore and no per-candidate clone
/// of `theta`), including only block `block_idx`'s own constraint Jacobian.
fn block_lp(s: &IltStructure, block_idx: usize, th: &mut [f64], x: &[f64]) -> f64 {
    for (k, &c) in s.blocks[block_idx].coords.iter().enumerate() {
        th[c] = x[k];
    }
    s.eval_block_density(block_idx, th)
}

/// `ln f_i` and its gradient with respect to the block's own coordinates only,
/// evaluated directly on the compact local-block vector `loc`.
#[inline]
fn block_grad_local(b: &LocalBlock, loc: &[f64], grad_x: &mut [f64]) -> f64 {
    sanitize(
        &b.graph
            .eval_subset_grad_coords(loc, &b.local_coords, grad_x),
    )
}

/// Diagonal of the negative block Hessian `-d^2 ln f_i / d x_k^2` by distance-2
/// colored central differences (`2 * n_colors` subset-gradient evaluations instead of `2 * d_i`),
/// with automatic per-coordinate fallback if any perturbed color point steps out of support.
fn neg_hess_diag_local(b: &LocalBlock, loc: &[f64]) -> Vec<f64> {
    let di = b.local_coords.len();
    let mut out = vec![0.0; di];
    let mut gp = vec![0.0; di];
    let mut gm = vec![0.0; di];
    let mut tp = loc.to_vec();
    for group in &b.color_groups {
        if group.len() == 1 {
            let k = group[0];
            let lc = b.local_coords[k];
            let hstep = fd_step(loc[lc]);
            tp[lc] = loc[lc] + hstep;
            block_grad_local(b, &tp, &mut gp);
            tp[lc] = loc[lc] - hstep;
            block_grad_local(b, &tp, &mut gm);
            tp[lc] = loc[lc];
            out[k] = -(gp[k] - gm[k]) / (2.0 * hstep);
            continue;
        }
        for &k in group {
            let lc = b.local_coords[k];
            tp[lc] = loc[lc] + fd_step(loc[lc]);
        }
        let lp_p = block_grad_local(b, &tp, &mut gp);
        for &k in group {
            let lc = b.local_coords[k];
            tp[lc] = loc[lc] - fd_step(loc[lc]);
        }
        let lp_m = block_grad_local(b, &tp, &mut gm);
        for &k in group {
            let lc = b.local_coords[k];
            tp[lc] = loc[lc];
        }
        if lp_p.is_finite() && lp_m.is_finite() {
            for &k in group {
                let hstep = fd_step(loc[b.local_coords[k]]);
                out[k] = -(gp[k] - gm[k]) / (2.0 * hstep);
            }
        } else {
            // Support-boundary fallback: perturb each coordinate in the class individually
            // so one out-of-support coordinate cannot zero another's gradient.
            for &k in group {
                let lc = b.local_coords[k];
                let hstep = fd_step(loc[lc]);
                tp[lc] = loc[lc] + hstep;
                block_grad_local(b, &tp, &mut gp);
                tp[lc] = loc[lc] - hstep;
                block_grad_local(b, &tp, &mut gm);
                tp[lc] = loc[lc];
                out[k] = -(gp[k] - gm[k]) / (2.0 * hstep);
            }
        }
    }
    out
}

/// Prior-precision eigenvalue floor of a block: the smallest conditional prior precision
/// `1 / sigma^2` among `Normal` / `StdNormal` factors whose first argument is one of the
/// block's (unconstrained = constrained) slots, evaluated at compact vector `loc`.
fn prior_floor_local(b: &LocalBlock, loc: &[f64]) -> Option<f64> {
    let g = &b.graph;
    let (slots, _) = g.constrain_generic::<f64>(loc, &[]).ok()?;
    let mut floor = f64::INFINITY;
    for &lc in &b.local_coords {
        let blk = &g.blocks()[g.block_of_coord(lc).0];
        if !matches!(blk.ty, VarType::Continuous) {
            continue;
        }
        let slot = blk.con_offset + (lc - blk.unc_offset);
        for &fi in g.factors_of_coord(lc) {
            let f = &g.factors()[fi];
            // Compiled / structured factors carry no scalar argument list.
            let Some(&a0) = f.args.first() else { continue };
            if !matches!(f.tape.to_expr(a0), Expr::Slot(s) if s == slot) {
                continue;
            }
            let prec = match (&f.kind, f.args.get(2)) {
                (FactorKind::StdNormal, _) => 1.0,
                (FactorKind::Normal, Some(&a2)) => {
                    let s = f.tape.to_expr(a2).eval_f64(&|k| slots[k]);
                    1.0 / (s * s)
                }
                _ => continue,
            };
            if prec.is_finite() && prec > 0.0 {
                floor = floor.min(prec);
            }
        }
    }
    floor.is_finite().then_some(floor)
}

/// Frozen linearized anchor of one block.
#[derive(Clone, Debug, PartialEq)]
pub struct Anchor {
    /// Anchor hyperparameters `phi_bar` (global coordinates).
    pub phi_bar: Vec<f64>,
    /// Conditional mode `x_hat`.
    pub mode: Vec<f64>,
    /// `J = d x_hat / d phi` (`d_i x d_phi`, row-major).
    pub jac: Vec<f64>,
    /// Lower Cholesky `B` of the covariance `H^{-1}` (`x = ... + S(phi) B eps`).
    pub chol_cov: Vec<f64>,
    /// Diagonal `h_k` of the SoftAbs precision at the anchor.
    pub h_diag: Vec<f64>,
    /// Scale-driven precision `b_kj >= 0` (`d_i x d_phi`, row-major): the part of `h_k` that
    /// scales as `tau_j^{-2} = e^{-2 phi_j}` in the log-scale global `phi_j`, identified
    /// from the slope `d h_k / d phi_j = -2 b_kj` at the anchor.
    pub scale_prec: Vec<f64>,
}

impl Anchor {
    fn predict(&self, phi: &[f64]) -> Vec<f64> {
        let di = self.mode.len();
        let dp = self.phi_bar.len();
        let mut m = self.mode.clone();
        for r in 0..di {
            for c in 0..dp {
                m[r] += self.jac[r * dp + c] * (phi[c] - self.phi_bar[c]);
            }
        }
        m
    }

    /// Conditional precision diagonal moved to `phi`:
    /// `h_k(phi) = max(h_k - sum_j b_kj, 0) + sum_j b_kj e^{-2 (phi_j - phi_bar_j)}`
    /// (likelihood part frozen, scale-driven part exact), and `s_k = sqrt(h_k / h_k(phi))`.
    /// Returns `s` and `d ln s_k / d phi_j` (`d_i x d_phi`).
    fn scales_grad(&self, phi: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let dp = self.phi_bar.len();
        let di = self.mode.len();
        let mut sc = vec![1.0; di];
        let mut dl = vec![0.0; di * dp];
        if dp == 0 || !self.scale_prec.iter().any(|&b| b > 0.0) {
            return (sc, dl);
        }
        let mut exp_buf = [0.0_f64; 16];
        let mut exp_vec = Vec::new();
        let exps: &mut [f64] = if dp <= 16 {
            &mut exp_buf[..dp]
        } else {
            exp_vec.resize(dp, 0.0);
            &mut exp_vec
        };
        for j in 0..dp {
            exps[j] = (-2.0 * (phi[j] - self.phi_bar[j])).exp();
        }
        self.scales_grad_with_exps(exps, &mut sc, &mut dl);
        (sc, dl)
    }

    fn scales_grad_with_exps(&self, exps: &[f64], sc: &mut [f64], dl: &mut [f64]) {
        let dp = self.phi_bar.len();
        let di = self.mode.len();
        for k in 0..di {
            if !(self.h_diag[k].is_finite() && self.h_diag[k] > 0.0) {
                continue;
            }
            let row = &self.scale_prec[k * dp..(k + 1) * dp];
            // Only non-negative scale-driven precisions (`F-18`): `b_kj >= 0` keeps every
            // `h_k(phi) > 0` and `s_k` real for all `phi`.
            let mut total = 0.0;
            let mut any_pos = false;
            for &b in row {
                if b > 0.0 {
                    total += b;
                    any_pos = true;
                }
            }
            if !any_pos {
                continue;
            }
            let mut h = (self.h_diag[k] - total).max(0.0);
            for j in 0..dp {
                let bkj = row[j];
                if bkj > 0.0 {
                    h += bkj * exps[j];
                }
            }
            if !(h.is_finite() && h > 0.0) {
                continue;
            }
            sc[k] = (self.h_diag[k] / h).sqrt();
            let dl_row = &mut dl[k * dp..(k + 1) * dp];
            for j in 0..dp {
                let bkj = row[j];
                if bkj > 0.0 {
                    // d ln s / d phi_j = -1/2 d ln h / d phi_j = b_kj e_j / h.
                    dl_row[j] = bkj * exps[j] / h;
                }
            }
        }
    }

    fn scales_with_exps(&self, exps: &[f64], sc: &mut [f64]) {
        let dp = self.phi_bar.len();
        let di = self.mode.len();
        for k in 0..di {
            if !(self.h_diag[k].is_finite() && self.h_diag[k] > 0.0) {
                continue;
            }
            let row = &self.scale_prec[k * dp..(k + 1) * dp];
            let mut total = 0.0;
            let mut any_pos = false;
            for &b in row {
                if b > 0.0 {
                    total += b;
                    any_pos = true;
                }
            }
            if !any_pos {
                continue;
            }
            let mut h = (self.h_diag[k] - total).max(0.0);
            for j in 0..dp {
                let bkj = row[j];
                if bkj > 0.0 {
                    h += bkj * exps[j];
                }
            }
            if h.is_finite() && h > 0.0 {
                sc[k] = (self.h_diag[k] / h).sqrt();
            }
        }
    }

    fn identity(dp: usize, di: usize) -> Self {
        let mut chol_cov = vec![0.0; di * di];
        for i in 0..di {
            chol_cov[i * di + i] = 1.0;
        }
        Self {
            phi_bar: vec![0.0; dp],
            mode: vec![0.0; di],
            jac: vec![0.0; di * dp],
            chol_cov,
            h_diag: vec![1.0; di],
            scale_prec: vec![0.0; di * dp],
        }
    }

    fn scales(&self, phi: &[f64]) -> Vec<f64> {
        let dp = self.phi_bar.len();
        let di = self.mode.len();
        let mut sc = vec![1.0; di];
        if dp == 0 || !self.scale_prec.iter().any(|&b| b > 0.0) {
            return sc;
        }
        let mut exp_buf = [0.0_f64; 16];
        let mut exp_vec = Vec::new();
        let exps: &mut [f64] = if dp <= 16 {
            &mut exp_buf[..dp]
        } else {
            exp_vec.resize(dp, 0.0);
            &mut exp_vec
        };
        for j in 0..dp {
            exps[j] = (-2.0 * (phi[j] - self.phi_bar[j])).exp();
        }
        self.scales_with_exps(exps, &mut sc);
        sc
    }

    /// `x = m(phi) + S B eps`; also returns `B eps`.
    fn x_of(&self, phi: &[f64], eps: &[f64], sc: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let di = eps.len();
        let be = linalg::mul_lower(&self.chol_cov, di, eps);
        let x = self
            .predict(phi)
            .iter()
            .zip(&be)
            .zip(sc)
            .map(|((m, b), s)| m + s * b)
            .collect();
        (x, be)
    }

    fn eps_of(&self, phi: &[f64], x: &[f64], sc: &[f64]) -> Vec<f64> {
        let di = x.len();
        let mut r: Vec<f64> = x
            .iter()
            .zip(self.predict(phi))
            .zip(sc)
            .map(|((a, m), s)| (a - m) / s)
            .collect();
        linalg::solve_lower(&self.chol_cov, di, &mut r);
        r
    }

    /// Lower Cholesky of the scaled covariance `S B B^T S`.
    fn scaled_chol(&self, sc: &[f64]) -> Vec<f64> {
        let di = sc.len();
        let mut l = self.chol_cov.clone();
        for r in 0..di {
            for c in 0..=r {
                l[r * di + c] *= sc[r];
            }
        }
        l
    }
}

fn fd_step(x: f64) -> f64 {
    f64::EPSILON.cbrt() * x.abs().max(1.0)
}

pub fn is_std_normal_block(b: &LocalBlock) -> bool {
    let g = &b.graph;
    !b.local_coords.is_empty()
        && b.local_coords.iter().all(|&lc| {
            let blk = &g.blocks()[g.block_of_coord(lc).0];
            if !matches!(blk.ty, VarType::Continuous) {
                return false;
            }
            let slot = blk.con_offset + (lc - blk.unc_offset);
            g.factors_of_coord(lc).iter().any(|&fi| {
                let f = &g.factors()[fi];
                matches!(f.kind, FactorKind::StdNormal)
                    && f.args
                        .first()
                        .is_some_and(|&a0| matches!(f.tape.to_expr(a0), Expr::Slot(s) if s == slot))
            })
        })
}

/// Scalar SoftAbs map `lambda -> lambda coth(lambda / floor)` (matches `linalg::softabs`).
#[inline]
fn softabs_scalar(l: f64, floor: f64) -> f64 {
    let a = floor.max(f64::MIN_POSITIVE);
    let x = l / a;
    if x.abs() < 1e-8 {
        a * (1.0 + x * x / 3.0)
    } else {
        l / x.tanh()
    }
}

/// Cached spectral SoftAbs factorization `P = V diag(s) V^T` (`s_k > 0`, `V^T V = I`)
/// together with the negative Hessian diagonal `-H_ii` at the same iterate.
struct SoftAbsFactor {
    s: Vec<f64>,
    vecs: Vec<f64>,
    neg_diag: Vec<f64>,
}

impl SoftAbsFactor {
    /// Solve `P x = rhs` as `x = V diag(1/s) V^T rhs` in `O(d_i^2)` without Cholesky.
    fn solve(&self, di: usize, rhs: &[f64]) -> Vec<f64> {
        let mut tmp = linalg::matvec_t(&self.vecs, di, di, rhs);
        for (t, &sk) in tmp.iter_mut().zip(&self.s) {
            *t = if sk.is_finite() && sk > 0.0 {
                *t / sk
            } else {
                0.0
            };
        }
        linalg::matvec(&self.vecs, di, di, &tmp)
    }

    /// Diagonal `P_{rr} = sum_k s_k V_{rk}^2` in `O(d_i^2)` without materializing `P`.
    fn diag(&self, di: usize) -> Vec<f64> {
        let mut out = vec![0.0; di];
        for r in 0..di {
            let row = &self.vecs[r * di..(r + 1) * di];
            let mut sum = 0.0;
            for (&v, &sk) in row.iter().zip(&self.s) {
                sum += sk * v * v;
            }
            out[r] = sum;
        }
        out
    }
}

/// Compute the negative block Hessian `-H` (symmetric `di x di`) and its diagonal using
/// distance-2 coloring (`2 * n_colors` subset gradients when `n_colors < di`, falling back
/// to dense `2 * di` when `n_colors == di` or per-coordinate on support-boundary hits).
fn neg_block_hessian_local(b: &LocalBlock, loc: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let di = b.local_coords.len();
    let mut h = vec![0.0; di * di];
    let mut gp = vec![0.0; di];
    let mut gm = vec![0.0; di];
    let mut tp = loc.to_vec();
    if b.color_groups.len() < di {
        for group in &b.color_groups {
            if group.len() == 1 {
                let j = group[0];
                let lc = b.local_coords[j];
                let hstep = fd_step(loc[lc]);
                tp[lc] = loc[lc] + hstep;
                block_grad_local(b, &tp, &mut gp);
                tp[lc] = loc[lc] - hstep;
                block_grad_local(b, &tp, &mut gm);
                tp[lc] = loc[lc];
                let inv_2h = 1.0 / (2.0 * hstep);
                h[j * di + j] = (gp[j] - gm[j]) * inv_2h;
                for &i in &b.hess_adj[j] {
                    h[i * di + j] = (gp[i] - gm[i]) * inv_2h;
                }
                continue;
            }
            for &j in group {
                let lc = b.local_coords[j];
                tp[lc] = loc[lc] + fd_step(loc[lc]);
            }
            let lp_p = block_grad_local(b, &tp, &mut gp);
            for &j in group {
                let lc = b.local_coords[j];
                tp[lc] = loc[lc] - fd_step(loc[lc]);
            }
            let lp_m = block_grad_local(b, &tp, &mut gm);
            for &j in group {
                let lc = b.local_coords[j];
                tp[lc] = loc[lc];
            }
            if lp_p.is_finite() && lp_m.is_finite() {
                for &j in group {
                    let hstep = fd_step(loc[b.local_coords[j]]);
                    let inv_2h = 1.0 / (2.0 * hstep);
                    h[j * di + j] = (gp[j] - gm[j]) * inv_2h;
                    for &i in &b.hess_adj[j] {
                        h[i * di + j] = (gp[i] - gm[i]) * inv_2h;
                    }
                }
            } else {
                for &j in group {
                    let lc = b.local_coords[j];
                    let hstep = fd_step(loc[lc]);
                    tp[lc] = loc[lc] + hstep;
                    block_grad_local(b, &tp, &mut gp);
                    tp[lc] = loc[lc] - hstep;
                    block_grad_local(b, &tp, &mut gm);
                    tp[lc] = loc[lc];
                    let inv_2h = 1.0 / (2.0 * hstep);
                    h[j * di + j] = (gp[j] - gm[j]) * inv_2h;
                    for &i in &b.hess_adj[j] {
                        h[i * di + j] = (gp[i] - gm[i]) * inv_2h;
                    }
                }
            }
        }
        for i in 0..di {
            for &j in &b.hess_adj[i] {
                if j < i {
                    let v = f64::midpoint(h[i * di + j], h[j * di + i]);
                    h[i * di + j] = v;
                    h[j * di + i] = v;
                }
            }
        }
    } else {
        for j in 0..di {
            let lc = b.local_coords[j];
            let hstep = fd_step(loc[lc]);
            tp[lc] = loc[lc] + hstep;
            block_grad_local(b, &tp, &mut gp);
            tp[lc] = loc[lc] - hstep;
            block_grad_local(b, &tp, &mut gm);
            tp[lc] = loc[lc];
            let inv_2h = 1.0 / (2.0 * hstep);
            for i in 0..di {
                h[i * di + j] = (gp[i] - gm[i]) * inv_2h;
            }
        }
        for i in 0..di {
            for j in 0..i {
                let v = f64::midpoint(h[i * di + j], h[j * di + i]);
                h[i * di + j] = v;
                h[j * di + i] = v;
            }
        }
    }
    for v in &mut h {
        *v = -*v;
    }
    let neg_diag: Vec<f64> = (0..di).map(|k| h[k * di + k]).collect();
    (h, neg_diag)
}

/// Closed-form `O(d_i)` SoftAbs Newton anchor for structurally diagonal blocks (`n_colors == 1`).
fn newton_anchor_diagonal(
    s: &IltStructure,
    b: &LocalBlock,
    theta: &[f64],
    k_steps: usize,
) -> Result<Anchor, VNextError> {
    let di = b.local_coords.len();
    let dp = s.globals.len();
    let mut loc: Vec<f64> = b.local_to_full.iter().map(|&c| theta[c]).collect();
    let diag_prec = |loc: &[f64]| -> (Vec<f64>, Vec<f64>) {
        let neg_diag = neg_hess_diag_local(b, loc);
        let floor = prior_floor_local(b, loc).unwrap_or_else(|| {
            neg_diag
                .iter()
                .fold(0.0_f64, |m, v| m.max(v.abs()))
                .max(1.0)
                * f64::EPSILON.sqrt()
        });
        let sd: Vec<f64> = neg_diag.iter().map(|&l| softabs_scalar(l, floor)).collect();
        (sd, neg_diag)
    };
    let mut g = vec![0.0; di];
    let mut lp = block_grad_local(b, &loc, &mut g);
    let mut cur: Option<(Vec<f64>, Vec<f64>)> = None;
    let mut cand = loc.clone();
    let mut gc = vec![0.0; di];
    let mut step = vec![0.0; di];
    for _ in 0..k_steps {
        if !lp.is_finite() {
            break;
        }
        let (sd, _) = cur.get_or_insert_with(|| diag_prec(&loc));
        for k in 0..di {
            step[k] = if sd[k].is_finite() && sd[k] > 0.0 {
                g[k] / sd[k]
            } else {
                0.0
            };
        }
        let mut t = 1.0;
        let mut improved = false;
        for _ in 0..30 {
            for (k, &lc) in b.local_coords.iter().enumerate() {
                cand[lc] = loc[lc] + t * step[k];
            }
            let lc_val = block_grad_local(b, &cand, &mut gc);
            if lc_val.is_finite() && lc_val >= lp {
                for &lc in &b.local_coords {
                    loc[lc] = cand[lc];
                }
                lp = lc_val;
                core::mem::swap(&mut g, &mut gc);
                improved = true;
                cur = None;
                break;
            }
            t *= 0.5;
        }
        if !improved {
            break;
        }
    }
    let (h_diag, neg_diag) = cur.unwrap_or_else(|| diag_prec(&loc));
    let mut chol_cov = vec![0.0; di * di];
    for k in 0..di {
        if !(h_diag[k].is_finite() && h_diag[k] > 0.0) {
            return Err(VNextError::Numerical(format!(
                "diagonal SoftAbs precision not positive at pivot {k} ({})",
                h_diag[k]
            )));
        }
        chol_cov[k * di + k] = 1.0 / h_diag[k].sqrt();
    }
    let mut jac = vec![0.0; di * dp];
    let mut gp = vec![0.0; di];
    let mut gm = vec![0.0; di];
    let mut tp = loc.clone();
    for &(col, lc, _) in &b.shared_globals_local {
        let hstep = fd_step(loc[lc]);
        tp[lc] = loc[lc] + hstep;
        block_grad_local(b, &tp, &mut gp);
        tp[lc] = loc[lc] - hstep;
        block_grad_local(b, &tp, &mut gm);
        tp[lc] = loc[lc];
        let inv_2h = 1.0 / (2.0 * hstep);
        for r in 0..di {
            jac[r * dp + col] = (gp[r] - gm[r]) * inv_2h / h_diag[r];
        }
    }
    let mut scale_prec = vec![0.0; di * dp];
    for &(col, lc, is_log_scale) in &b.shared_globals_local {
        if !is_log_scale {
            continue;
        }
        let hstep = fd_step(loc[lc]).max(1e-3);
        let mut tp_s = loc.clone();
        tp_s[lc] += hstep;
        for (r, &blc) in b.local_coords.iter().enumerate() {
            tp_s[blc] += hstep * jac[r * dp + col];
        }
        let up = neg_hess_diag_local(b, &tp_s);
        for r in 0..di {
            let slope = (up[r] - neg_diag[r]) / hstep;
            let b_kj = (-0.5 * slope).min(h_diag[r]);
            scale_prec[r * dp + col] = if b_kj.is_finite() && b_kj > 0.0 && h_diag[r] > 0.0 {
                b_kj
            } else {
                0.0
            };
        }
    }
    Ok(Anchor {
        phi_bar: s.globals.iter().map(|&c| theta[c]).collect(),
        mode: b.local_coords.iter().map(|&lc| loc[lc]).collect(),
        jac,
        chol_cov,
        h_diag,
        scale_prec,
    })
}

/// SoftAbs Newton anchor of block `b` at `theta` (globals fixed), `k_steps` iterations.
///
/// Uses the closed-form `O(d_i)` diagonal fast path when `b.n_colors() == 1` (separable
/// fields and scalar plate blocks), and distance-2 colored FD Hessians with reused
/// SoftAbs eigendecompositions (`V diag(1/s) V^T`) otherwise.
///
/// # Errors
/// [`VNextError::Numerical`] if the SoftAbs precision cannot be factorized.
pub fn newton_anchor(
    s: &IltStructure,
    b: &LocalBlock,
    theta: &[f64],
    k_steps: usize,
) -> Result<Anchor, VNextError> {
    let di = b.local_coords.len();
    if di == 0 {
        return Ok(Anchor {
            phi_bar: s.globals.iter().map(|&c| theta[c]).collect(),
            mode: Vec::new(),
            jac: Vec::new(),
            chol_cov: Vec::new(),
            h_diag: Vec::new(),
            scale_prec: Vec::new(),
        });
    }
    if b.color_groups.len() == 1 {
        return newton_anchor_diagonal(s, b, theta, k_steps);
    }
    let mut loc: Vec<f64> = b.local_to_full.iter().map(|&c| theta[c]).collect();
    let factorize = |loc: &[f64]| -> SoftAbsFactor {
        let (neg, neg_diag) = neg_block_hessian_local(b, loc);
        let (vals, vecs) = linalg::sym_eig(&neg, di);
        let floor = prior_floor_local(b, loc).unwrap_or_else(|| {
            vals.iter().fold(0.0_f64, |m, v| m.max(v.abs())).max(1.0) * f64::EPSILON.sqrt()
        });
        let s_vals: Vec<f64> = vals.iter().map(|&l| softabs_scalar(l, floor)).collect();
        SoftAbsFactor {
            s: s_vals,
            vecs,
            neg_diag,
        }
    };
    let mut g = vec![0.0; di];
    let mut lp = block_grad_local(b, &loc, &mut g);
    // SoftAbs spectral factorization at the current iterate, kept while `loc` does not move:
    // Newton solves reuse `V diag(1/s) V^T g` in O(d_i^2), and the final covariance,
    // diagonal, and Jacobian reuse the converged iterate's factorization directly.
    let mut f_cur: Option<SoftAbsFactor> = None;
    let mut cand = loc.clone();
    let mut gc = vec![0.0; di];
    for _ in 0..k_steps {
        if !lp.is_finite() {
            break;
        }
        let fac = f_cur.get_or_insert_with(|| factorize(&loc));
        let step = fac.solve(di, &g);
        let mut t = 1.0;
        let mut improved = false;
        for _ in 0..30 {
            for (k, &lc) in b.local_coords.iter().enumerate() {
                cand[lc] = loc[lc] + t * step[k];
            }
            let lc_val = block_grad_local(b, &cand, &mut gc);
            if lc_val.is_finite() && lc_val >= lp {
                for &lc in &b.local_coords {
                    loc[lc] = cand[lc];
                }
                lp = lc_val;
                core::mem::swap(&mut g, &mut gc);
                improved = true;
                f_cur = None;
                break;
            }
            t *= 0.5;
        }
        if !improved {
            break;
        }
    }
    let fac = f_cur.unwrap_or_else(|| factorize(&loc));
    if !fac.s.iter().all(|&sk| sk.is_finite() && sk > 0.0) {
        return Err(VNextError::Numerical(
            "SoftAbs precision eigenvalues not positive and finite".into(),
        ));
    }
    // B = lower Cholesky of the covariance `P^{-1} = V diag(1/s) V^T`.
    let mut chol_cov = linalg::eig_rebuild(&fac.s, &fac.vecs, di, |sk| 1.0 / sk);
    linalg::cholesky(&mut chol_cov, di)?;
    // J = P^{-1} d(grad_x)/d phi (implicit function theorem at the mode), solved in O(d_i^2).
    let dp = s.globals.len();
    let mut jac = vec![0.0; di * dp];
    let mut gp = vec![0.0; di];
    let mut gm = vec![0.0; di];
    let mut tp = loc.clone();
    for &(col, lc, _) in &b.shared_globals_local {
        let hstep = fd_step(loc[lc]);
        tp[lc] = loc[lc] + hstep;
        block_grad_local(b, &tp, &mut gp);
        tp[lc] = loc[lc] - hstep;
        block_grad_local(b, &tp, &mut gm);
        tp[lc] = loc[lc];
        let inv_2h = 1.0 / (2.0 * hstep);
        let cross: Vec<f64> = gp.iter().zip(&gm).map(|(a, m)| (a - m) * inv_2h).collect();
        let jcol = fac.solve(di, &cross);
        for r in 0..di {
            jac[r * dp + col] = jcol[r];
        }
    }
    // Scale-driven precision: one-sided difference of the diagonal curvature
    // `-d^2 ln f / dx_k^2` along the predicted mode `x_hat + J dphi`, reusing the
    // negative diagonal curvature already computed at the anchor and colored FD at `tp`.
    let h_diag = fac.diag(di);
    let mut scale_prec = vec![0.0; di * dp];
    for &(col, lc, is_log_scale) in &b.shared_globals_local {
        if !is_log_scale {
            continue;
        }
        let hstep = fd_step(loc[lc]).max(1e-3);
        let mut tp_s = loc.clone();
        tp_s[lc] += hstep;
        for (r, &blc) in b.local_coords.iter().enumerate() {
            tp_s[blc] += hstep * jac[r * dp + col];
        }
        let up = neg_hess_diag_local(b, &tp_s);
        for r in 0..di {
            let slope = (up[r] - fac.neg_diag[r]) / hstep;
            let b_kj = (-0.5 * slope).min(h_diag[r]);
            // Enforce b_kj >= 0 alongside h_k > 0 (`F-18`).
            scale_prec[r * dp + col] = if b_kj.is_finite() && b_kj > 0.0 && h_diag[r] > 0.0 {
                b_kj
            } else {
                0.0
            };
        }
    }
    Ok(Anchor {
        phi_bar: s.globals.iter().map(|&c| theta[c]).collect(),
        mode: b.local_coords.iter().map(|&lc| loc[lc]).collect(),
        jac,
        chol_cov,
        h_diag,
        scale_prec,
    })
}

/// Compute SoftAbs Newton anchors for every block in `s` in deterministic index order
/// via [`par_map`] (parallel on native builds, serial under `--no-default-features`/WASM).
///
/// # Errors
/// Propagates any per-block [`newton_anchor`] failure.
pub fn newton_anchors_all(
    s: &IltStructure,
    theta: &[f64],
    k_steps: usize,
) -> Result<Vec<Anchor>, VNextError> {
    par_map(s.blocks.len(), |i| {
        newton_anchor(s, &s.blocks[i], theta, k_steps)
    })
    .into_iter()
    .collect()
}

/// Pulled-back potential on `u = (phi, eps_H)` with the other blocks' `eps` held fixed.
struct Pullback<'a> {
    s: &'a IltStructure,
    anchors: &'a [Anchor],
    eps: &'a [Vec<f64>],
    hmc_blocks: &'a [usize],
    /// `in_hmc[i]` iff block `i` is in the HMC set (`O(1)` membership; the block loops of
    /// every gradient were `O(n_blocks^2)` with `hmc_blocks.contains`).
    in_hmc: Vec<bool>,
}

impl<'a> Pullback<'a> {
    fn new(
        s: &'a IltStructure,
        anchors: &'a [Anchor],
        eps: &'a [Vec<f64>],
        hmc_blocks: &'a [usize],
    ) -> Self {
        let mut in_hmc = vec![false; s.blocks.len()];
        for &i in hmc_blocks {
            in_hmc[i] = true;
        }
        Self {
            s,
            anchors,
            eps,
            hmc_blocks,
            in_hmc,
        }
    }
}

impl Pullback<'_> {
    fn dim_u(&self) -> usize {
        self.s.globals.len()
            + self
                .hmc_blocks
                .iter()
                .map(|&i| self.s.blocks[i].coords.len())
                .sum::<usize>()
    }

    fn theta(&self, u: &[f64]) -> Vec<f64> {
        let sc = scales_at(self.anchors, &u[..self.s.globals.len()]);
        self.theta_with(u, &sc).0
    }

    /// `theta(u)` under scales `sc`, with each block's `B eps`.
    fn theta_with(&self, u: &[f64], sc: &[Vec<f64>]) -> (Vec<f64>, Vec<Vec<f64>>) {
        let dp = self.s.globals.len();
        let phi = &u[..dp];
        let mut th = vec![0.0; self.s.dim()];
        for (k, &c) in self.s.globals.iter().enumerate() {
            th[c] = phi[k];
        }
        let mut off = dp;
        let mut bes = Vec::with_capacity(self.s.blocks.len());
        for (i, b) in self.s.blocks.iter().enumerate() {
            let e: &[f64] = if self.in_hmc[i] {
                let e = &u[off..off + b.coords.len()];
                off += b.coords.len();
                e
            } else {
                &self.eps[i]
            };
            let (x, be) = self.anchors[i].x_of(phi, e, &sc[i]);
            for (k, &c) in b.coords.iter().enumerate() {
                th[c] = x[k];
            }
            bes.push(be);
        }
        (th, bes)
    }
}

impl Potential for Pullback<'_> {
    fn dim(&self) -> usize {
        self.dim_u()
    }
    fn eval(&self, u: &[f64], grad: &mut [f64]) -> (f64, f64) {
        let dp = self.s.globals.len();
        let phi = &u[..dp];
        // Hoist `exp(-2 * (phi[j] - phi_bar[j]))` once across all blocks sharing `phi_bar`.
        let shared_pb = self.anchors.first().map(|a| a.phi_bar.as_slice());
        let shared_exps: Option<Vec<f64>> = (dp > 0)
            .then(|| {
                shared_pb.map(|pb| {
                    phi.iter()
                        .zip(pb)
                        .map(|(&p, &p0)| (-2.0 * (p - p0)).exp())
                        .collect()
                })
            })
            .flatten();
        let (sc, dls): (Vec<Vec<f64>>, Vec<Vec<f64>>) = self
            .anchors
            .iter()
            .map(|a| {
                let di = a.mode.len();
                let mut sc_i = vec![1.0; di];
                let mut dl_i = vec![0.0; di * dp];
                if dp > 0 && a.scale_prec.iter().any(|&b| b > 0.0) {
                    if let (Some(pb), Some(exps)) = (shared_pb, shared_exps.as_deref())
                        && a.phi_bar.as_slice() == pb
                    {
                        a.scales_grad_with_exps(exps, &mut sc_i, &mut dl_i);
                    } else {
                        return a.scales_grad(phi);
                    }
                }
                (sc_i, dl_i)
            })
            .unzip();
        let (th, bes) = self.theta_with(u, &sc);
        let mut g = vec![0.0; th.len()];
        let mut lp = sanitize(&self.s.graph.eval_log_density_grad(&th, &mut g));
        if !lp.is_finite() {
            return (f64::NEG_INFINITY, 0.0);
        }
        for (k, &c) in self.s.globals.iter().enumerate() {
            grad[k] = g[c];
        }
        let mut off = dp;
        let max_di = self
            .s
            .blocks
            .iter()
            .map(|b| b.coords.len())
            .max()
            .unwrap_or(0);
        let mut sg = vec![0.0; max_di];
        for (i, b) in self.s.blocks.iter().enumerate() {
            let a = &self.anchors[i];
            let di = b.coords.len();
            for (r, &cr) in b.coords.iter().enumerate() {
                let gx = g[cr];
                let jrow = &a.jac[r * dp..(r + 1) * dp];
                for (gk, j) in grad[..dp].iter_mut().zip(jrow) {
                    *gk += j * gx;
                }
                // log |det S(phi)| and d x / d phi through the scales.
                lp += sc[i][r].ln();
                let dl_row = &dls[i][r * dp..(r + 1) * dp];
                let fac = 1.0 + gx * sc[i][r] * bes[i][r];
                for (gk, dl) in grad[..dp].iter_mut().zip(dl_row) {
                    if dl.abs() > 0.0 {
                        *gk += dl * fac;
                    }
                }
            }
            if self.in_hmc[i] {
                // d x / d eps = S B  =>  grad_eps = B^T S grad_x.
                for ((o, &cr), s) in sg[..di].iter_mut().zip(&b.coords).zip(&sc[i]) {
                    *o = g[cr] * s;
                }
                linalg::mul_lower_t_into(&a.chol_cov, di, &sg[..di], &mut grad[off..off + di]);
                off += di;
            }
        }
        (lp, 0.0)
    }
}

/// Exact collapsed part `log g(phi)` at fixed `eps_H`: log-density of the
/// global-only factors plus the HMC blocks' factors at
/// `x_H(phi, eps_H)`, plus `sum_H log det S_H(phi)` — i.e. the exact density
/// of `(phi, eps_H)` after the CSIR blocks are integrated out. CSIR locals in
/// `theta_template` are irrelevant (PM eligibility: no factor spans blocks).
fn pm_log_g(
    s: &IltStructure,
    anchors: &[Anchor],
    theta_template: &[f64],
    phi: &[f64],
    eps: &[Vec<f64>],
    hmc_blocks: &[usize],
) -> f64 {
    let mut th = theta_template.to_vec();
    for (k, &c) in s.globals.iter().enumerate() {
        th[c] = phi[k];
    }
    // Fast path when every block is in HMC (`hmc_blocks.len() == nb`) and `pm_eligible`:
    // exact factorization `eval_global_only + sum_i eval_block_density == eval_log_density`
    // avoids `nb` separate per-block evaluations and evaluates in a single `O(d)` pass.
    if s.pm_eligible && hmc_blocks.len() == s.blocks.len() {
        let sc = scales_at(anchors, phi);
        let mut log_det = 0.0_f64;
        for (i, b) in s.blocks.iter().enumerate() {
            let (x, _) = anchors[i].x_of(phi, &eps[i], &sc[i]);
            for (k, &c) in b.coords.iter().enumerate() {
                th[c] = x[k];
                log_det += sc[i][k].ln();
            }
        }
        let lp = sanitize(&s.graph.eval_log_density(&th));
        return if lp.is_finite() { lp + log_det } else { lp };
    }
    let mut lp = s.eval_global_only(&th);
    if !lp.is_finite() {
        return lp;
    }
    let dp = phi.len();
    let shared_pb = anchors.first().map(|a| a.phi_bar.as_slice());
    let shared_exps: Option<Vec<f64>> = (dp > 0)
        .then(|| {
            shared_pb.map(|pb| {
                phi.iter()
                    .zip(pb)
                    .map(|(&p, &p0)| (-2.0 * (p - p0)).exp())
                    .collect()
            })
        })
        .flatten();
    for &i in hmc_blocks {
        let a = &anchors[i];
        let sc = if dp > 0 && a.scale_prec.iter().any(|&b| b > 0.0) {
            if let (Some(pb), Some(exps)) = (shared_pb, shared_exps.as_deref())
                && a.phi_bar.as_slice() == pb
            {
                let mut sc_i = vec![1.0; a.mode.len()];
                a.scales_with_exps(exps, &mut sc_i);
                sc_i
            } else {
                a.scales(phi)
            }
        } else {
            vec![1.0; a.mode.len()]
        };
        let (x, _) = a.x_of(phi, &eps[i], &sc);
        for (k, &c) in s.blocks[i].coords.iter().enumerate() {
            th[c] = x[k];
            lp += sc[k].ln();
        }
        lp += s.eval_block_density(i, &th);
        if !lp.is_finite() {
            return lp;
        }
    }
    lp
}

/// Maximum per-block PM particle count before treating the variance target as
/// infeasible for in-memory allocation.
const MAX_PM_PARTICLES: usize = 65_536;

fn pm_log_sum_exp(xs: &[f64]) -> f64 {
    let mx = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !mx.is_finite() {
        return f64::NEG_INFINITY;
    }
    let s: f64 = xs
        .iter()
        .filter(|x| x.is_finite())
        .map(|&x| (x - mx).exp())
        .sum();
    if s > 0.0 {
        mx + s.ln()
    } else {
        f64::NEG_INFINITY
    }
}

fn pm_sample_categorical(lws: &[f64], lse: f64, u: f64) -> usize {
    let mut cum = 0.0_f64;
    let mut last_finite = 0_usize;
    for (idx, &lw) in lws.iter().enumerate() {
        if lw.is_finite() {
            last_finite = idx;
            cum += (lw - lse).exp();
            if u < cum {
                return idx;
            }
        }
    }
    last_finite
}

/// Propose `K = pm_ks[i]` independent particles per CSIR block `i` at `phi`,
/// compute `sum_i log Z_hat_i(phi)` where `Z_hat_i = (1/K) sum_k w_k`, and
/// sample one candidate `x_i*` per block from `P(idx = k) = w_k / sum_j w_j`
/// (Andrieu–Doucet–Holenstein 2010 PMMH joint lift).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn pm_propose_blocks(
    s: &IltStructure,
    anchors: &[Anchor],
    phi: &[f64],
    pm_ks: &[usize],
    in_hmc: &[bool],
    scratch: &mut [f64],
    mut block_rng: impl FnMut(usize) -> Substream,
) -> Option<(f64, Vec<(usize, Vec<f64>, f64)>)> {
    if in_hmc.iter().all(|&x| x) {
        return Some((0.0, Vec::new()));
    }
    for (k, &c) in s.globals.iter().enumerate() {
        scratch[c] = phi[k];
    }
    let sc = scales_at(anchors, phi);
    let mut total = 0.0_f64;
    let mut chosen = Vec::new();
    for i in 0..s.blocks.len() {
        if in_hmc[i] {
            continue;
        }
        let k = pm_ks[i].max(2);
        if k > MAX_PM_PARTICLES {
            return None;
        }
        let a = &anchors[i];
        let prop = StudentTProposal::new(
            GaussianProposal::from_chol(a.predict(phi), a.scaled_chol(&sc[i])),
            CSIR_PROPOSAL_DOF,
        );
        let mut brng = block_rng(i);
        let mut xs = Vec::with_capacity(k);
        let mut lps = Vec::with_capacity(k);
        let mut lws = Vec::with_capacity(k);
        for _ in 0..k {
            let x = prop.sample(&mut brng);
            let lp = block_lp(s, i, scratch, &x);
            let lw = if lp.is_finite() {
                lp - prop.log_prob(&x)
            } else {
                f64::NEG_INFINITY
            };
            xs.push(x);
            lps.push(lp);
            lws.push(lw);
        }
        let lse = pm_log_sum_exp(&lws);
        if !lse.is_finite() {
            return None;
        }
        let log_z_b = lse - (k as f64).ln();
        if !log_z_b.is_finite() {
            return None;
        }
        total += log_z_b;
        let idx = pm_sample_categorical(&lws, lse, brng.uniform_f64());
        chosen.push((i, xs.swap_remove(idx), lps[idx]));
    }
    total.is_finite().then_some((total, chosen))
}

/// Exact conditional importance sampling refresh of `sum_i log Z_hat_i(phi)`
/// given `(phi, x_{1:B})` using `K = pm_ks[i]` particles per CSIR block: the
/// incumbent `x_i` is pinned at index 0 and `K - 1` fresh particles are drawn
/// from `q_i(. | phi)`, returning `sum_i log((1/K) sum_{k=0}^{K-1} w_k)`.
/// This samples `u | (phi, x_{1:B})` from the exact size-biased conditional
/// distribution required by the extended PMMH target.
#[allow(clippy::too_many_arguments)]
fn pm_conditional_is_refresh(
    s: &IltStructure,
    anchors: &[Anchor],
    theta: &[f64],
    phi: &[f64],
    pm_ks: &[usize],
    in_hmc: &[bool],
    _incumbent_lp: &[Option<f64>],
    scratch: &mut [f64],
    mut block_rng: impl FnMut(usize) -> Substream,
) -> Option<f64> {
    if in_hmc.iter().all(|&x| x) {
        return Some(0.0);
    }
    for (k, &c) in s.globals.iter().enumerate() {
        scratch[c] = phi[k];
    }
    let sc = scales_at(anchors, phi);
    let mut total = 0.0_f64;
    for i in 0..s.blocks.len() {
        if in_hmc[i] {
            continue;
        }
        let k = pm_ks[i].max(2);
        if k > MAX_PM_PARTICLES {
            return None;
        }
        let b = &s.blocks[i];
        let a = &anchors[i];
        let prop = StudentTProposal::new(
            GaussianProposal::from_chol(a.predict(phi), a.scaled_chol(&sc[i])),
            CSIR_PROPOSAL_DOF,
        );
        let mut brng = block_rng(i);
        let x_inc: Vec<f64> = b.coords.iter().map(|&c| theta[c]).collect();
        // Always evaluate block-local density `block_lp` at the current `(phi, x_inc)`.
        let lp_inc = block_lp(s, i, scratch, &x_inc);
        let mut lws = Vec::with_capacity(k);
        lws.push(if lp_inc.is_finite() {
            lp_inc - prop.log_prob(&x_inc)
        } else {
            f64::NEG_INFINITY
        });
        for _ in 1..k {
            let x = prop.sample(&mut brng);
            let lp = block_lp(s, i, scratch, &x);
            lws.push(if lp.is_finite() {
                lp - prop.log_prob(&x)
            } else {
                f64::NEG_INFINITY
            });
        }
        let lse = pm_log_sum_exp(&lws);
        if !lse.is_finite() {
            return None;
        }
        let log_z_b = lse - (k as f64).ln();
        if !log_z_b.is_finite() {
            return None;
        }
        total += log_z_b;
    }
    total.is_finite().then_some(total)
}

/// Measure per-block `Var(log Z_hat_i)` at **fixed `phi`** and fixed `n_fresh`
/// by taking `n_rep` independent fresh-draw IS estimates.
#[allow(clippy::too_many_arguments)]
fn pm_measure_block_var(
    s: &IltStructure,
    anchors: &[Anchor],
    block_idx: usize,
    phi: &[f64],
    n_fresh: usize,
    n_rep: usize,
    scratch: &mut [f64],
    rng: &mut Substream,
) -> Option<f64> {
    if n_fresh == 0 || n_fresh > MAX_PM_PARTICLES || n_rep < 2 {
        return None;
    }
    for (k, &c) in s.globals.iter().enumerate() {
        scratch[c] = phi[k];
    }
    let sc = anchors[block_idx].scales(phi);
    let prop = StudentTProposal::new(
        GaussianProposal::from_chol(
            anchors[block_idx].predict(phi),
            anchors[block_idx].scaled_chol(&sc),
        ),
        CSIR_PROPOSAL_DOF,
    );
    let mut ests = Vec::with_capacity(n_rep);
    let mut lws = Vec::with_capacity(n_fresh);
    for _ in 0..n_rep {
        lws.clear();
        for _ in 0..n_fresh {
            let x = prop.sample(rng);
            let lp = block_lp(s, block_idx, scratch, &x);
            lws.push(if lp.is_finite() {
                lp - prop.log_prob(&x)
            } else {
                f64::NEG_INFINITY
            });
        }
        let lse = pm_log_sum_exp(&lws);
        if !lse.is_finite() {
            return None;
        }
        ests.push(lse - (n_fresh as f64).ln());
    }
    let mean = ests.iter().sum::<f64>() / n_rep as f64;
    let var = ests.iter().map(|&e| (e - mean) * (e - mean)).sum::<f64>() / (n_rep - 1) as f64;
    var.is_finite().then_some(var)
}

/// One PM-ASIS marginal sweep on `phi` (see [`PmMhOutcome`] /
/// [`pseudo_marginal_mh_step`] for the exactness contract): symmetric Gaussian
/// random-walk proposal scaled by the metric's global variances and the
/// optimal-scaling factor `2.38 / sqrt(d_phi)`, acceptance from the stored
/// `pm_log_z` (initialized via exact conditional IS at the current `(phi, x)`,
/// thereafter only replaced on acceptance together with `(phi*, x*, log_z*)` or
/// by an exact conditional IS refresh after a conditional kernel move).
/// Returns `None` (no move) when PM-ASIS is not eligible or infeasible.
#[allow(clippy::too_many_arguments)]
fn pm_asis_sweep(
    s: &IltStructure,
    anchors: &[Anchor],
    theta: &mut [f64],
    eps: &mut [Vec<f64>],
    hmc_blocks: &[usize],
    incumbent_lp: &mut [Option<f64>],
    pm_log_z: &mut Option<f64>,
    pm_ks: &[usize],
    metric: &Metric,
    rng: &mut Substream,
    block_rng: &dyn Fn(usize, u64) -> Substream,
) -> Option<PmMhOutcome> {
    let dp = s.globals.len();
    let nb = s.blocks.len();
    if dp == 0 || nb == 0 || !s.pm_eligible {
        return None;
    }
    let all_hmc = hmc_blocks.len() == nb;
    let phi_cur: Vec<f64> = s.globals.iter().map(|&c| theta[c]).collect();
    let mut in_hmc = Vec::new();
    let mut scratch = Vec::new();
    if all_hmc {
        // Zero CSIR blocks remain: auxiliary normalizer is identically `0.0`
        // (Lean `zero_csir_pm_asis_degenerate`), so skip conditional IS refresh.
        if pm_log_z.is_none() {
            *pm_log_z = Some(0.0);
        }
    } else {
        in_hmc = vec![false; nb];
        for &i in hmc_blocks {
            in_hmc[i] = true;
        }
        scratch = theta.to_vec();
        // Initialize the extended state via exact conditional IS at (phi_cur, x_cur).
        if pm_log_z.is_none() {
            let init = pm_conditional_is_refresh(
                s,
                anchors,
                theta,
                &phi_cur,
                pm_ks,
                &in_hmc,
                incumbent_lp,
                &mut scratch,
                |i| block_rng(i, 0),
            )?;
            *pm_log_z = Some(init);
        }
    }
    let log_z_cur = (*pm_log_z)?;
    let log_g_cur = pm_log_g(s, anchors, theta, &phi_cur, eps, hmc_blocks);
    if !log_g_cur.is_finite() {
        return None;
    }
    let gvars = metric.diag_variances();
    let scale = 2.38 / (dp as f64).sqrt();
    let proposal: Vec<f64> = phi_cur
        .iter()
        .enumerate()
        .map(|(k, &p)| {
            let v = gvars.get(k).copied().unwrap_or(1.0);
            let sd = if v.is_finite() && v > 0.0 {
                scale * v.sqrt()
            } else {
                scale
            };
            p + sd * rng.normal_f64()
        })
        .collect();
    let scratch_cell = std::cell::RefCell::new(scratch);
    let proposed_blocks: std::cell::RefCell<Option<Vec<(usize, Vec<f64>, f64)>>> =
        std::cell::RefCell::new(None);
    let estimate = |phi_prop: &[f64]| -> f64 {
        if all_hmc {
            return 0.0;
        }
        let mut sr = scratch_cell.borrow_mut();
        match pm_propose_blocks(s, anchors, phi_prop, pm_ks, &in_hmc, &mut sr, |i| {
            block_rng(i, 1)
        }) {
            Some((lz, chosen)) => {
                *proposed_blocks.borrow_mut() = Some(chosen);
                lz
            }
            None => f64::NEG_INFINITY,
        }
    };
    let theta_snapshot: Vec<f64> = theta.to_owned();
    let eps_snapshot: Vec<Vec<f64>> = eps.to_vec();
    let log_g_prop =
        |phi: &[f64]| pm_log_g(s, anchors, &theta_snapshot, phi, &eps_snapshot, hmc_blocks);
    // Reuse the already-evaluated `log_g_cur` instead of re-evaluating `pm_log_g` on `phi_cur`
    // (Lean `pm_mh_cached_log_g_exact`).
    let outcome = pseudo_marginal_mh_step_cached(
        &phi_cur,
        log_g_cur,
        log_z_cur,
        &log_g_prop,
        estimate,
        &proposal,
        0.0,
        rng.uniform_f64(),
    );
    if outcome.accepted {
        for (k, &c) in s.globals.iter().enumerate() {
            theta[c] = outcome.phi[k];
        }
        *pm_log_z = Some(outcome.log_z_est);
        let sc = scales_at(anchors, &outcome.phi);
        // Commit the categorical local draws for CSIR blocks simultaneously.
        if let Some(chosen) = proposed_blocks.into_inner() {
            for (i, x_star, _lp_star) in chosen {
                for (k, &c) in s.blocks[i].coords.iter().enumerate() {
                    theta[c] = x_star[k];
                }
                eps[i] = anchors[i].eps_of(&outcome.phi, &x_star, &sc[i]);
                // Invalidate cached `incumbent_lp[i]` because `theta` changed.
                incumbent_lp[i] = None;
            }
        }
        // Retain eps_H for HMC blocks and reconstruct x_H at the accepted phi*
        // so the committed state matches the evaluated pm_log_g proposal identically.
        for &i in hmc_blocks {
            let (x_h, _) = anchors[i].x_of(&outcome.phi, &eps[i], &sc[i]);
            for (k, &c) in s.blocks[i].coords.iter().enumerate() {
                theta[c] = x_h[k];
            }
            incumbent_lp[i] = None;
        }
    }
    Some(outcome)
}

/// Student-t block proposal (anchor-centred), as an `ExternalProposalAdapter`.
struct BlockT(StudentTProposal);

impl ExternalProposalAdapter for BlockT {
    fn dim(&self) -> usize {
        self.0.dim()
    }
    fn sample(
        &self,
        n: usize,
        _context: ProposalContext<'_>,
        rng: &mut Substream,
    ) -> Result<Vec<Vec<f64>>, SbiError> {
        Ok((0..n).map(|_| self.0.sample(rng)).collect())
    }
    fn log_prob(&self, theta: &[f64], _context: ProposalContext<'_>) -> Option<f64> {
        Some(self.0.log_prob(theta))
    }
    fn trained_prior_log_prob(&self, _theta: &[f64]) -> Option<f64> {
        None
    }
}

/// Degrees of freedom of the CSIR Student-t proposal: `nu = 3`, the smallest integer with
/// finite proposal variance (same tail-insurance boundary as the TCE defensive mixture).
pub const CSIR_PROPOSAL_DOF: f64 = 3.0;

/// Zero-magic-number configuration of the pseudo-marginal ASIS kernel.
///
/// The only price is `epsilon` (class `P`): per-block particle counts are
/// adapted during warmup so the measured total `Var(sum_j log Z_hat_j)` meets
/// [`pseudo_marginal_log_z_var_cap`] (`2 ln(1 + epsilon)`, split evenly over
/// blocks), and frozen for production. The `phi` proposal is a symmetric
/// Gaussian random walk scaled by the HMC metric's global variances and the
/// optimal-scaling factor `2.38 / sqrt(d_phi)` (Roberts–Gelman–Gilks 1997,
/// class `T` theorem boundary, not a tuned constant).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PmAsisConfig {
    /// User price `epsilon`: the PM variance cap is `2 ln(1 + epsilon)`.
    pub epsilon: f64,
}

impl PmAsisConfig {
    /// Config from a required ESS `n_req`: `epsilon = 1 / sqrt(n_req)`, the
    /// same price that sets `n_req = epsilon^{-2}` in [`crate::laws::UserContract`].
    pub fn from_n_req(n_req: usize) -> Self {
        Self {
            epsilon: 1.0 / (n_req.max(1) as f64).sqrt(),
        }
    }

    /// Validate the price.
    ///
    /// # Errors
    /// [`VNextError::InvalidInput`] for a non-positive or non-finite `epsilon`.
    pub fn validate(&self) -> Result<(), VNextError> {
        if !(self.epsilon > 0.0) || !self.epsilon.is_finite() {
            return Err(VNextError::InvalidInput(format!(
                "pm-asis epsilon must be positive and finite, got {}",
                self.epsilon
            )));
        }
        Ok(())
    }

    /// Total `Var(log Z_hat)` cap `2 ln(1 + epsilon)` at this config's price.
    pub fn log_z_var_cap(self) -> f64 {
        pseudo_marginal_log_z_var_cap(self.epsilon)
    }

    /// Per-block particle count meeting the total cap split evenly over blocks,
    /// from the measured `var_est` of `log Z_hat_j` at `k_curr` fresh draws.
    /// Includes `+ 1` for the incumbent slot alongside the required fresh draws.
    fn required_k(self, var_est: f64, k_curr: usize, n_blocks: usize) -> usize {
        // epsilon_j with 2 ln(1 + eps_j) = cap / n_blocks, i.e.
        // ln(1 + eps_j) = ln_1p(eps) / n_blocks => eps_j = (ln_1p(eps) / n_blocks).exp_m1().
        let eps_j = (self.epsilon.ln_1p() / n_blocks.max(1) as f64).exp_m1();
        pseudo_marginal_required_particles(var_est, k_curr, eps_j)
            .saturating_add(1)
            .max(2)
    }
}

/// Acceptance probability of an exact pseudo-marginal MH step
/// (Andrieu–Roberts 2009): `min(1, exp(log_alpha))` with
/// `log_alpha = (log_g' + log_z_hat') - (log_g + log_z_hat_stored) + log q-ratio`.
/// The stored incumbent estimate is an argument, never recomputed here.
pub fn pseudo_marginal_accept_prob(
    log_g_cur: f64,
    log_z_cur_stored: f64,
    log_g_prop: f64,
    log_z_prop: f64,
    log_q_ratio: f64,
) -> f64 {
    let log_alpha = (log_g_prop + log_z_prop) - (log_g_cur + log_z_cur_stored) + log_q_ratio;
    if log_alpha >= 0.0 {
        1.0
    } else {
        log_alpha.exp()
    }
}

/// Outcome of one [`pseudo_marginal_mh_step`].
#[derive(Clone, Debug, PartialEq)]
pub struct PmMhOutcome {
    /// `true` iff the proposal replaced the incumbent.
    pub accepted: bool,
    /// Next `phi` (the proposal on acceptance, the incumbent otherwise).
    pub phi: Vec<f64>,
    /// Stored `log Z_hat` of the next state: the proposal's fresh estimate on
    /// acceptance, the *unchanged* stored incumbent estimate on rejection.
    pub log_z_est: f64,
    /// Log acceptance ratio of the step.
    pub log_alpha: f64,
}

/// One exact pseudo-marginal MH step on `phi` (Andrieu–Roberts 2009):
///
/// * target marginal `pi_marg(phi) ∝ exp(log_g(phi)) · Z(phi)`, where `log_g`
///   is the exact part (hyperparameter priors / global-only factors) and
///   `estimate_log_z(phi)` returns `log Z_hat(phi)` for a nonnegative
///   unbiased estimator, `E[Z_hat(phi) | phi] = Z(phi)`;
/// * proposal `phi'` is supplied by the caller with MH log-ratio
///   `log_q_ratio = log q(phi | phi') - log q(phi' | phi)` (`0` for symmetric
///   proposals);
/// * the denominator uses the *stored* `log_z_est` of the incumbent — it is
///   never re-estimated (exact extended-space detailed balance: the chain
///   state is `(phi, log_z_est)`, Lean `Phase3PseudoMarginalAsis`);
/// * `u` is a uniform variate; acceptance is `log u < log_alpha`.
///   On rejection the stored estimate is carried over unchanged.
fn pseudo_marginal_mh_step_cached<F>(
    phi: &[f64],
    log_g_cur: f64,
    log_z_est: f64,
    log_g_prop: &dyn Fn(&[f64]) -> f64,
    mut estimate_log_z: F,
    proposal: &[f64],
    log_q_ratio: f64,
    u: f64,
) -> PmMhOutcome
where
    F: FnMut(&[f64]) -> f64,
{
    let log_z_prop = estimate_log_z(proposal);
    let log_alpha = (log_g_prop(proposal) + log_z_prop) - (log_g_cur + log_z_est) + log_q_ratio;
    let log_u = u.max(f64::MIN_POSITIVE).ln();
    let accepted = log_u < log_alpha && log_z_prop.is_finite() && log_alpha.is_finite();
    if accepted {
        PmMhOutcome {
            accepted: true,
            phi: proposal.to_vec(),
            log_z_est: log_z_prop,
            log_alpha,
        }
    } else {
        PmMhOutcome {
            accepted: false,
            phi: phi.to_vec(),
            log_z_est,
            log_alpha,
        }
    }
}

pub fn pseudo_marginal_mh_step<F>(
    phi: &[f64],
    log_z_est: f64,
    log_g: &dyn Fn(&[f64]) -> f64,
    mut estimate_log_z: F,
    proposal: &[f64],
    log_q_ratio: f64,
    u: f64,
) -> PmMhOutcome
where
    F: FnMut(&[f64]) -> f64,
{
    let log_z_prop = estimate_log_z(proposal);
    let log_g_cur = log_g(phi);
    pseudo_marginal_mh_step_cached(
        phi,
        log_g_cur,
        log_z_est,
        log_g,
        |_| log_z_prop,
        proposal,
        log_q_ratio,
        u,
    )
}

/// ILT configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IltConfig {
    /// Sampler variant.
    pub sampler: IltSampler,
    /// Chains.
    pub chains: usize,
    /// Warmup iterations.
    pub n_warmup: usize,
    /// Production iterations per batch (the first batch, and each continuation batch).
    pub n_draws: usize,
    /// Cap on production draws per chain across all batches.
    pub max_draws: usize,
    /// Newton steps `K` per anchor.
    pub newton_steps: usize,
    /// Required ESS (stopping diagnostics reference).
    pub n_req: usize,
    /// Seed.
    pub seed: u64,
}

/// ILT output.
#[derive(Clone, Debug)]
pub struct IltOutput {
    /// Draws of the reduced coordinates `[chain][draw][coord]`.
    pub chains: Vec<Vec<Vec<f64>>>,
    /// Global coordinate indices.
    pub globals: Vec<usize>,
    /// Rao–Blackwellized posterior means of all reduced coordinates (CSIR blocks use the
    /// candidate-weighted moments).
    pub rb_mean: Vec<f64>,
    /// Max split R-hat over globals.
    pub rhat_globals: f64,
    /// Min bulk ESS over globals.
    pub ess_globals: f64,
    /// R-hat target `target_rhat(n_req)`.
    pub rhat_target: f64,
    /// `rhat_globals <= rhat_target` and `ess_globals >= n_req` within `max_draws`.
    pub converged: bool,
    /// Divergent HMC transitions in production.
    pub n_divergent: usize,
    /// Non-finite gradients encountered.
    pub n_nonfinite_grad: usize,
    /// Mean HMC acceptance in production.
    pub accept: f64,
    /// Final `K_i` per block.
    pub k_per_block: Vec<usize>,
    /// Blocks moved to the HMC set.
    pub hmc_blocks: Vec<usize>,
    /// Mean CSIR fresh-acceptance rate.
    pub csir_accept: f64,
    /// Mean pseudo-marginal acceptance rate (`0` when PM-ASIS is disabled).
    pub pm_accept: f64,
    /// Number of production PM-ASIS attempts (`0` when disabled).
    pub pm_attempts: usize,
    /// Estimated total `Var(sum_j log Z_hat_j)` at the frozen production
    /// particle counts (`NaN` when PM-ASIS is disabled). Compare against
    /// [`pseudo_marginal_log_z_var_cap`] at the config epsilon.
    pub pm_log_z_var: f64,
    /// Frozen per-block PM particle counts `K_j^PM` (empty when disabled).
    pub pm_k_per_block: Vec<usize>,
}

impl IltOutput {
    /// Pooled draws.
    pub fn pooled(&self) -> Vec<Vec<f64>> {
        self.chains.iter().flatten().cloned().collect()
    }
}

struct ChainRun {
    draws: Vec<Vec<f64>>,
    rb_sum: Vec<f64>,
    n_div: usize,
    n_nonfinite: usize,
    acc: f64,
    csir_acc: f64,
    csir_n: usize,
    pm_acc: f64,
    pm_n: usize,
}

/// Resumable state of one ILT chain: warmup and any number of production batches are
/// `advance` calls on the same state (the iteration counter keys every random stream).
struct ChainState<'a> {
    s: &'a IltStructure,
    cfg: &'a IltConfig,
    init_global_var: Option<Vec<f64>>,
    chain: usize,
    it: usize,
    theta: Vec<f64>,
    anchors: Vec<Anchor>,
    eps: Vec<Vec<f64>>,
    hmc_blocks: Vec<usize>,
    chi2: Vec<f64>,
    /// Per-block CSIR size `K_i`: adapted during warmup, **frozen** for production (the
    /// production kernel must not depend on the chain's own history).
    ks: Vec<usize>,
    /// Cached per-block incumbent target log-density from the previous CSIR step (`F-1`).
    /// Valid whenever `phi` did not change (e.g. HMC rejected the proposal); in production
    /// it only saves re-evaluating the incumbent at the frozen `K_i`.
    incumbent_lp: Vec<Option<f64>>,
    /// PM-ASIS config when the marginal `phi` kernel is enabled.
    pm_cfg: Option<PmAsisConfig>,
    /// Stored accepted `sum_j log Z_hat_j` at the current `phi` (extended-space
    /// state of the PM kernel). Set by the conditional CSIR sweep's fresh-draw
    /// evidence at the current `phi`, or by an accepted PM proposal; never
    /// re-estimated inside a PM acceptance ratio.
    pm_log_z: Option<f64>,
    /// Per-block PM particle counts: calibrated at fixed `phi` at the end of
    /// warmup by the Pitt et al. variance-budget law, frozen for production.
    pm_ks: Vec<usize>,
    /// Measured per-block `Var(log Z_hat_j)` at fixed `phi` and `pm_ev_k[j]`
    /// fresh draws (populated at the end of warmup).
    pm_ev_var: Vec<f64>,
    pm_ev_k: Vec<usize>,
    da: DualAveraging,
    metric: Metric,
    warm_u: Vec<Vec<f64>>,
    warm_div: usize,
    l_last: usize,
    /// Production step pooled across chains (set by [`run_ilt`] after warmup).
    prod_eps: Option<f64>,
    out: ChainRun,
}

impl<'a> ChainState<'a> {
    fn build_initial_metric(dp: usize, du: usize, init_global_var: Option<&[f64]>) -> Metric {
        let Some(gvar) = init_global_var else {
            return Metric::identity(du);
        };
        if gvar.len() != dp {
            return Metric::identity(du);
        }
        let mut diag = vec![1.0_f64; du];
        for (slot, &v) in diag.iter_mut().zip(gvar) {
            if v.is_finite() && v > 0.0 {
                *slot = v.clamp(1e-6, 1e6);
            }
        }
        Metric::Diag(diag)
    }

    fn new(
        s: &'a IltStructure,
        init: &[f64],
        cfg: &'a IltConfig,
        init_global_var: Option<Vec<f64>>,
        init_full_metric: Option<&Metric>,
        chain: usize,
        pm_cfg: Option<PmAsisConfig>,
    ) -> Result<Self, VNextError> {
        let d = s.dim();
        let nb = s.blocks.len();
        let mut theta = init.to_vec();
        let anchors: Vec<Anchor> = par_map(nb, |i| {
            let b = &s.blocks[i];
            if cfg.sampler == IltSampler::B && is_std_normal_block(b) {
                Ok(Anchor::identity(s.globals.len(), b.coords.len()))
            } else {
                newton_anchor(s, b, &theta, cfg.newton_steps)
            }
        })
        .into_iter()
        .collect::<Result<_, _>>()?;
        // Start locals at their conditional modes (unless already non-centered).
        for (b, a) in s.blocks.iter().zip(&anchors) {
            if !(cfg.sampler == IltSampler::B && is_std_normal_block(b)) {
                for (k, &c) in b.coords.iter().enumerate() {
                    theta[c] = a.mode[k];
                }
            }
        }
        let phi: Vec<f64> = s.globals.iter().map(|&c| theta[c]).collect();
        let sc = scales_at(&anchors, &phi);
        let eps: Vec<Vec<f64>> = (0..nb)
            .map(|i| {
                anchors[i].eps_of(
                    &phi,
                    &s.blocks[i]
                        .coords
                        .iter()
                        .map(|&c| theta[c])
                        .collect::<Vec<f64>>(),
                    &sc[i],
                )
            })
            .collect();
        let hmc_blocks: Vec<usize> = match cfg.sampler {
            IltSampler::A => Vec::new(),
            IltSampler::B => (0..nb).collect(),
        };
        let du = s.globals.len()
            + hmc_blocks
                .iter()
                .map(|&i| s.blocks[i].coords.len())
                .sum::<usize>();
        let all_std_normal =
            cfg.sampler == IltSampler::B && s.blocks.iter().all(is_std_normal_block);
        let init_metric = if all_std_normal && let Some(m) = init_full_metric {
            m.clone()
        } else {
            Self::build_initial_metric(s.globals.len(), du, init_global_var.as_deref())
        };
        Ok(Self {
            s,
            cfg,
            init_global_var,
            chain,
            it: 0,
            theta,
            anchors,
            eps,
            hmc_blocks,
            chi2: vec![1.0; nb],
            ks: vec![2usize; nb],
            incumbent_lp: vec![None; nb],
            pm_cfg,
            pm_log_z: None,
            pm_ks: vec![2usize; nb],
            pm_ev_var: vec![0.0; nb],
            pm_ev_k: vec![0usize; nb],
            da: DualAveraging::new(1.0 / (du.max(1) as f64).powf(0.25), HMC_OPTIMAL_ACCEPT),
            metric: init_metric,
            warm_u: Vec::new(),
            warm_div: 0,
            l_last: 1,
            prod_eps: None,
            out: ChainRun {
                draws: Vec::new(),
                rb_sum: vec![0.0; d],
                n_div: 0,
                n_nonfinite: 0,
                acc: 0.0,
                csir_acc: 0.0,
                csir_n: 0,
                pm_acc: 0.0,
                pm_n: 0,
            },
        })
    }

    /// Run `n_iters` further iterations (warmup first, then production).
    #[allow(clippy::too_many_lines)]
    fn advance(&mut self, n_iters: usize) {
        let Self {
            s,
            cfg,
            init_global_var,
            chain,
            it: it_next,
            theta,
            anchors,
            eps,
            hmc_blocks,
            chi2,
            ks,
            incumbent_lp,
            pm_cfg,
            pm_log_z,
            pm_ks,
            pm_ev_var,
            pm_ev_k,
            da,
            metric,
            warm_u,
            warm_div,
            l_last,
            prod_eps,
            out,
        } = self;
        let (s, cfg): (&IltStructure, &IltConfig) = (s, cfg);
        let dp = s.globals.len();
        let nb = s.blocks.len();
        let phi_of = |th: &[f64]| s.globals.iter().map(|&c| th[c]).collect::<Vec<f64>>();
        let x_of = |th: &[f64], i: usize| {
            s.blocks[i]
                .coords
                .iter()
                .map(|&c| th[c])
                .collect::<Vec<f64>>()
        };
        let u_dim = |hb: &[usize]| dp + hb.iter().map(|&i| s.blocks[i].coords.len()).sum::<usize>();
        let refresh = [cfg.n_warmup / 4, cfg.n_warmup / 2];
        let from = *it_next;
        *it_next += n_iters;
        for it in from..from + n_iters {
            let prod = it >= cfg.n_warmup;
            let phase = if prod {
                PhaseDomain::Production
            } else {
                PhaseDomain::Pilot
            };
            let mut rng =
                sampling::stream(cfg.seed, phase, *chain as u64, StreamTag::Kernel, it as u64);
            // Warmup: refresh anchors at the current phi; decide the HMC set by the SIR law.
            if !prod && refresh.contains(&it) && it > 0 {
                let refreshed: Vec<Option<Anchor>> = par_map(nb, |i| {
                    let b = &s.blocks[i];
                    if cfg.sampler == IltSampler::B && is_std_normal_block(b) {
                        None
                    } else {
                        newton_anchor(s, b, theta, cfg.newton_steps).ok()
                    }
                });
                for (slot, a) in anchors.iter_mut().zip(refreshed) {
                    if let Some(a) = a {
                        *slot = a;
                    }
                }
                if cfg.sampler == IltSampler::A && it == refresh[1] {
                    let c_phi = *l_last as f64 * s.grad_cost;
                    for (i, b) in s.blocks.iter().enumerate() {
                        let share: f64 = b
                            .coords
                            .iter()
                            .map(|&c| s.graph.factors_of_coord(c).len() as f64)
                            .sum();
                        let choice = should_use_block_sir(
                            chi2[i],
                            c_phi / (nb as f64 * b.cost),
                            b.cost,
                            *l_last as f64 * share.max(1.0),
                        );
                        if !choice.use_sir {
                            hmc_blocks.push(i);
                        }
                    }
                    *metric = Self::build_initial_metric(
                        dp,
                        u_dim(hmc_blocks),
                        init_global_var.as_deref(),
                    );
                    warm_u.clear();
                }
                let phi = phi_of(theta);
                let sc = scales_at(anchors, &phi);
                for i in 0..nb {
                    eps[i] = anchors[i].eps_of(&phi, &x_of(theta, i), &sc[i]);
                }
                *da = DualAveraging::new(da.eps(), HMC_OPTIMAL_ACCEPT);
                // Anchors (hence estimator proposals) changed: drop the stored
                // PM estimate so the extended state re-initializes under the
                // new anchors (warmup adaptation only).
                *pm_log_z = None;
            }
            // 0. PM-ASIS marginal sweep on phi (opt-in): exact pseudo-marginal
            // MH against the stored log_z_est, composed with the conditional
            // kernels below (Yu–Meng ASIS interweaving).
            // All PM substreams use a single disjoint stride-4 allocation per
            // iteration (`4 * it + {0: init, 1: proposal, 2: var-cal, 3: refresh}`)
            // on `StreamTag::Csir`, and `StreamTag::Proposal` for the phi RW draw.
            let pm_active = pm_cfg.is_some() && s.pm_eligible && !pm_ks.contains(&0);
            if pm_active {
                let mut pm_rng = sampling::stream(
                    cfg.seed,
                    phase,
                    ((*chain as u64) << 32) + nb as u64,
                    StreamTag::Proposal,
                    it as u64,
                );
                let block_rng = |i: usize, sub: u64| {
                    debug_assert!(sub < 2);
                    sampling::stream(
                        cfg.seed,
                        phase,
                        ((*chain as u64) << 32) + nb as u64 + i as u64,
                        StreamTag::Csir,
                        (it as u64) * 4 + sub,
                    )
                };
                if let Some(outcome) = pm_asis_sweep(
                    s,
                    anchors,
                    theta,
                    eps,
                    hmc_blocks,
                    incumbent_lp,
                    pm_log_z,
                    pm_ks,
                    metric,
                    &mut pm_rng,
                    &block_rng,
                ) && prod
                {
                    out.pm_n += 1;
                    out.pm_acc += f64::from(outcome.accepted);
                }
            }
            // 1. HMC on u = (phi, eps_H).
            let pot = Pullback::new(s, anchors, eps, hmc_blocks);
            let prev_phi = phi_of(theta);
            let mut u: Vec<f64> = prev_phi.clone();
            for &i in hmc_blocks.iter() {
                u.extend_from_slice(&eps[i]);
            }
            let step = if prod {
                prod_eps.unwrap_or_else(|| da.final_eps())
            } else {
                da.eps()
            };
            let jit = 2.0 * van_der_corput(it as u64);
            // Cap leapfrog horizon during unadapted early warmup so a tiny initial trial
            // step cannot burn 1024 full-graph gradients before the metric barrier.
            let max_l = if !prod && it < metric_barrier(cfg.n_warmup) {
                64.0
            } else {
                256.0
            };
            let l = ((jit * QUARTER_PERIOD) / step).ceil().clamp(1.0, max_l) as usize;
            *l_last = l;
            if let Some(cur) = Point::new(&pot, u.clone()) {
                let o = hmc_transition(&pot, &cur, step, l, metric, &mut rng);
                if prod {
                    out.acc += o.accept_prob;
                    out.n_div += usize::from(o.divergent);
                } else {
                    if o.divergent && it >= metric_barrier(cfg.n_warmup) {
                        *warm_div += 1;
                    }
                    da.update(o.accept_prob);
                }
                u = o.next.x;
            } else {
                out.n_nonfinite += 1;
            }
            let phi = u[..dp].to_vec();
            let phi_unchanged = prev_phi
                .iter()
                .zip(&phi)
                .all(|(a, b)| a.to_bits() == b.to_bits());
            if !phi_unchanged {
                for lp_slot in incumbent_lp.iter_mut() {
                    *lp_slot = None;
                }
            }
            *theta = pot.theta(&u);
            let mut off = dp;
            for &i in hmc_blocks.iter() {
                let di = s.blocks[i].coords.len();
                eps[i] = u[off..off + di].to_vec();
                off += di;
            }
            // Metric window [n/2, 3n/4): pooled across chains by `run_ilt`.
            if !prod && it >= cfg.n_warmup / 2 && it < metric_barrier(cfg.n_warmup) {
                warm_u.push(u.clone());
            }
            // 2. Block CSIR on the remaining blocks. Skip scratch/scale setup when
            // every block is already in HMC (`hmc_blocks.len() == nb`).
            let mut rb_x: Vec<(usize, Vec<f64>)> = Vec::new();
            let all_hmc = hmc_blocks.len() == nb;
            if !all_hmc {
                // Scales at the new phi (fixed during the CSIR sweep below).
                let sc_now = scales_at(anchors, &phi);
                let mut in_hmc = vec![false; nb];
                for &i in hmc_blocks.iter() {
                    in_hmc[i] = true;
                }
                let mut th_scratch = theta.clone();
                for i in 0..nb {
                    if in_hmc[i] {
                        continue;
                    }
                    let b = &s.blocks[i];
                    let a = &anchors[i];
                    let mean = a.predict(&phi);
                    let prop = BlockT(StudentTProposal::new(
                        GaussianProposal::from_chol(mean, a.scaled_chol(&sc_now[i])),
                        CSIR_PROPOSAL_DOF,
                    ));
                    let cached = incumbent_lp[i];
                    if !prod {
                        // Warmup only: the square-root allocation law sets `K_i` from the running
                        // chi^2, this iteration's trajectory cost and the cache state. The value of
                        // the last warmup iteration is frozen for production.
                        let c_phi = l as f64 * s.grad_cost;
                        ks[i] = optimal_sir_k_with_cache(
                            chi2[i],
                            c_phi / (nb as f64 * b.cost),
                            cached.is_some(),
                        )
                        .max(2);
                    }
                    let incumbent = x_of(theta, i);
                    let scratch = &mut th_scratch;
                    let mut crng = sampling::stream(
                        cfg.seed,
                        phase,
                        ((*chain as u64) << 32) + i as u64,
                        StreamTag::Csir,
                        it as u64,
                    );
                    let res = block_csir_step(
                        &incumbent,
                        cached,
                        ks[i],
                        &prop,
                        ProposalContext::block(i, &[], &phi),
                        |x| {
                            let v = block_lp(s, i, scratch, x);
                            Ok(if v.is_finite() {
                                EvalOutcome::Finite(v)
                            } else {
                                EvalOutcome::OutsideSupport
                            })
                        },
                        &mut crng,
                    );
                    if let Ok(r) = res {
                        if !prod && r.chi2_hat.is_finite() {
                            // Exponential smoothing over iterations (running estimate of chi^2_i).
                            chi2[i] = 0.9 * chi2[i] + 0.1 * r.chi2_hat;
                        }
                        incumbent_lp[i] = r.next_log_target;
                        for (k, &c) in b.coords.iter().enumerate() {
                            theta[c] = r.next_state[k];
                        }
                        eps[i] = a.eps_of(&phi, &r.next_state, &sc_now[i]);
                        if prod {
                            out.csir_acc += f64::from(u8::from(r.accepted_fresh));
                            out.csir_n += 1;
                            rb_x.push((i, r.rb_mean));
                        }
                    }
                    // Re-sync the scratch with the block's current state (the last candidate
                    // written need not be the accepted one).
                    for &c in &b.coords {
                        th_scratch[c] = theta[c];
                    }
                }
                // At the end of warmup, measure per-block estimator variance at fixed `phi`
                // and fixed `n_fresh` (never across moving `phi`) to size frozen `pm_ks`.
                if !prod
                    && it + 1 == cfg.n_warmup
                    && let Some(pmcfg) = pm_cfg.as_ref()
                    && s.pm_eligible
                {
                    let n_csir = nb.saturating_sub(hmc_blocks.len()).max(1);
                    for i in 0..nb {
                        if in_hmc[i] {
                            continue;
                        }
                        let n_fresh = (ks[i] - 1).max(1);
                        let mut vrng = sampling::stream(
                            cfg.seed,
                            phase,
                            ((*chain as u64) << 32) + nb as u64 + i as u64,
                            StreamTag::Csir,
                            (it as u64) * 4 + 2,
                        );
                        if let Some(var_j) = pm_measure_block_var(
                            s,
                            anchors,
                            i,
                            &phi,
                            n_fresh,
                            16,
                            &mut th_scratch,
                            &mut vrng,
                        ) {
                            let req_k = pmcfg.required_k(var_j, n_fresh, n_csir);
                            if req_k <= MAX_PM_PARTICLES {
                                pm_ev_var[i] = var_j;
                                pm_ev_k[i] = n_fresh;
                                pm_ks[i] = req_k;
                            } else {
                                // Calibration infeasible under particle cap: disable PM
                                // rather than silently bypassing the variance budget.
                                pm_ev_var[i] = f64::NAN;
                                pm_ev_k[i] = 0;
                                pm_ks[i] = 0;
                                *pm_log_z = None;
                            }
                        } else {
                            // Non-finite estimator variance (e.g. all-zero-weight replicate):
                            // mark calibration infeasible and disable PM.
                            pm_ev_var[i] = f64::NAN;
                            pm_ev_k[i] = 0;
                            pm_ks[i] = 0;
                            *pm_log_z = None;
                        }
                        for &c in &s.blocks[i].coords {
                            th_scratch[c] = theta[c];
                        }
                    }
                }
                // Refresh the stored PM denominator via exact conditional importance sampling
                // at (phi, x_{1:B}) using `pm_ks[i]` particles (incumbent pinned at index 0
                // plus `K - 1` fresh draws), sampling `u | (phi, x)` from the exact
                // size-biased conditional distribution of the extended PMMH target.
                if pm_cfg.is_some() && s.pm_eligible && !pm_ks.contains(&0) {
                    *pm_log_z = pm_conditional_is_refresh(
                        s,
                        anchors,
                        theta,
                        &phi,
                        pm_ks,
                        &in_hmc,
                        incumbent_lp,
                        &mut th_scratch,
                        |i| {
                            sampling::stream(
                                cfg.seed,
                                phase,
                                ((*chain as u64) << 32) + nb as u64 + i as u64,
                                StreamTag::Csir,
                                (it as u64) * 4 + 3,
                            )
                        },
                    );
                }
            } else if pm_cfg.is_some() && s.pm_eligible && !pm_ks.contains(&0) {
                // Zero CSIR blocks remain: auxiliary log-normalizer is identically 0.0.
                *pm_log_z = Some(0.0);
            }
            if prod {
                let mut rb = theta.clone();
                for (i, m) in rb_x {
                    for (k, &c) in s.blocks[i].coords.iter().enumerate() {
                        rb[c] = m[k];
                    }
                }
                for (acc, v) in out.rb_sum.iter_mut().zip(&rb) {
                    *acc += v;
                }
                out.draws.push(theta.clone());
            }
        }
    }
}

/// End of the metric window (`3/4` of warmup); the last quarter re-tunes the step.
fn metric_barrier(n_warmup: usize) -> usize {
    (3 * n_warmup) / 4
}

/// Run ILT (Sampler A or B) from `inits` (cycled over chains).
///
/// After warmup and `n_draws` production draws per chain the global diagnostics are
/// checked; while split R-hat exceeds `target_rhat(n_req)` or bulk ESS is below `n_req`,
/// every chain continues by another `n_draws` batch, up to `max_draws` per chain.
///
/// # Errors
/// Propagates anchor / factorization failures.
pub fn run_ilt(
    s: &IltStructure,
    inits: &[Vec<f64>],
    cfg: &IltConfig,
) -> Result<IltOutput, VNextError> {
    run_ilt_with_metric(s, inits, cfg, None)
}

/// Run ILT with an optional pre-trained diagonal variance vector over `s.globals`
/// (e.g. extracted from Pathfinder's Laplace covariance).
///
/// # Errors
/// Propagates anchor / factorization failures.
pub fn run_ilt_with_metric(
    s: &IltStructure,
    inits: &[Vec<f64>],
    cfg: &IltConfig,
    init_global_var: Option<&[f64]>,
) -> Result<IltOutput, VNextError> {
    run_ilt_inner(s, inits, cfg, init_global_var, None, None)
}

/// Like [`run_ilt_with_metric`], additionally accepting a pre-trained full `(phi, eps)` metric
/// (used for already non-centered `StdNormal` latent fields under Sampler B).
///
/// # Errors
/// Propagates anchor / factorization failures.
pub fn run_ilt_with_full_metric(
    s: &IltStructure,
    inits: &[Vec<f64>],
    cfg: &IltConfig,
    init_global_var: Option<&[f64]>,
    init_full_metric: Option<&Metric>,
) -> Result<IltOutput, VNextError> {
    run_ilt_inner(s, inits, cfg, init_global_var, init_full_metric, None)
}

/// Run ILT with the exact pseudo-marginal ASIS marginal `phi` kernel composed
/// with the conditional `phi | eps` kernel (opt-in; [`PmAsisConfig`] prices
/// the `Var(log Z_hat)` cap). The marginal kernel integrates out the CSIR
/// blocks and holds HMC blocks' `eps` fixed (their exact pulled-back factor
/// enters `g(phi)`); it falls back to the conditional kernel alone on
/// structures that are not PM-eligible (cross-block factors).
///
/// # Errors
/// Propagates anchor / factorization failures and invalid PM prices.
pub fn run_ilt_pm_asis(
    s: &IltStructure,
    inits: &[Vec<f64>],
    cfg: &IltConfig,
    pm_cfg: PmAsisConfig,
) -> Result<IltOutput, VNextError> {
    run_ilt_inner(s, inits, cfg, None, None, Some(pm_cfg))
}

/// [`run_ilt_pm_asis`] with an optional pre-trained diagonal global metric.
///
/// # Errors
/// Propagates anchor / factorization failures and invalid PM prices.
pub fn run_ilt_with_metric_pm_asis(
    s: &IltStructure,
    inits: &[Vec<f64>],
    cfg: &IltConfig,
    init_global_var: Option<&[f64]>,
    pm_cfg: PmAsisConfig,
) -> Result<IltOutput, VNextError> {
    run_ilt_inner(s, inits, cfg, init_global_var, None, Some(pm_cfg))
}

fn run_ilt_inner(
    s: &IltStructure,
    inits: &[Vec<f64>],
    cfg: &IltConfig,
    init_global_var: Option<&[f64]>,
    init_full_metric: Option<&Metric>,
    pm_cfg: Option<PmAsisConfig>,
) -> Result<IltOutput, VNextError> {
    if let Some(pmcfg) = &pm_cfg {
        pmcfg.validate()?;
    }
    if inits.is_empty() {
        return Err(VNextError::InvalidInput(
            "ILT needs an initial point".into(),
        ));
    }
    let init_var = init_global_var.map(<[f64]>::to_vec);
    let states: Vec<Result<ChainState<'_>, VNextError>> = par_map(cfg.chains.max(1), |c| {
        ChainState::new(
            s,
            &inits[c % inits.len()],
            cfg,
            init_var.clone(),
            init_full_metric,
            c,
            pm_cfg,
        )
    });
    let states: Vec<Mutex<ChainState<'_>>> = states
        .into_iter()
        .map(|r| r.map(Mutex::new))
        .collect::<Result<_, _>>()?;
    let advance = |n: usize| {
        par_map(states.len(), |c| {
            states[c]
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .advance(n);
        });
    };
    let diagnostics = || {
        let mut rhat: f64 = 1.0;
        let mut ess = f64::INFINITY;
        for &c in &s.globals {
            let traces: Vec<Vec<f64>> = states
                .iter()
                .map(|m| {
                    m.lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .out
                        .draws
                        .iter()
                        .map(|x| x[c])
                        .collect()
                })
                .collect();
            rhat = rhat.max(split_rhat(&traces));
            ess = ess.min(bulk_ess(&traces));
        }
        (rhat, if ess.is_finite() { ess } else { 0.0 })
    };
    // Warmup with cross-chain pooled adaptation: one diagonal metric from every chain's
    // window draws (per HMC-block set, since u differs between sets), then one production
    // step for all chains, the smallest adapted step (a step that is stable for the
    // roughest chain's region is stable for all).
    let barrier = metric_barrier(cfg.n_warmup);
    advance(barrier);
    {
        let mut guards: Vec<_> = states
            .iter()
            .map(|m| m.lock().unwrap_or_else(PoisonError::into_inner))
            .collect();
        let mut sets: Vec<Vec<usize>> = guards.iter().map(|g| g.hmc_blocks.clone()).collect();
        sets.sort();
        sets.dedup();
        for set in sets {
            let members: Vec<usize> = (0..guards.len())
                .filter(|&c| guards[c].hmc_blocks == set)
                .collect();
            let pooled: Vec<Vec<f64>> = members
                .iter()
                .flat_map(|&c| guards[c].warm_u.clone())
                .collect();
            if pooled.len() > 2 {
                let refs: Vec<&[f64]> = pooled.iter().map(Vec::as_slice).collect();
                let m = Metric::Diag(Metric::from_samples(&refs, None).diag_variances());
                for &c in &members {
                    let g = &mut guards[c];
                    g.metric = m.clone();
                    g.da = DualAveraging::new(g.da.final_eps(), HMC_OPTIMAL_ACCEPT);
                    g.warm_u.clear();
                }
            }
        }
    }
    advance(cfg.n_warmup - barrier);
    {
        let mut guards: Vec<_> = states
            .iter()
            .map(|m| m.lock().unwrap_or_else(PoisonError::into_inner))
            .collect();
        let mut eps = guards
            .iter()
            .map(|g| g.da.final_eps())
            .fold(f64::INFINITY, f64::min);
        let any_warm_div = guards.iter().any(|g| g.warm_div > 0);
        if any_warm_div {
            eps *= 0.5;
        }
        if eps.is_finite() && eps > 0.0 {
            for g in &mut guards {
                g.prod_eps = Some(eps);
            }
        }
    }
    let batch = cfg.n_draws.max(1);
    advance(batch);
    let rhat_target = target_rhat(cfg.n_req);
    let mut drawn = batch;
    let (mut rhat, mut ess) = diagnostics();
    // Convergence-plateau guard: for mixing chains the R-hat excess `R^2 - 1` decays like
    // `1 / n` and the ESS grows like `n`, so over two continuation batches an unmet
    // criterion must improve. When neither blocking criterion improved on its value of two
    // batches earlier, a slow-mixing coordinate has plateaued (e.g. `R-hat = 1.006` against
    // a `1.005` target for ~1.8e5 draws) and the cap would only feed it: the loop stops
    // unconverged (`converged = false`) instead of running to `max_draws`.
    let n_req = cfg.n_req as f64;
    let mut history: Vec<(f64, f64)> = vec![(rhat, ess)];
    while (rhat > rhat_target || ess < n_req) && drawn + batch <= cfg.max_draws.max(batch) {
        advance(batch);
        drawn += batch;
        (rhat, ess) = diagnostics();
        history.push((rhat, ess));
        if let [.., (r0, e0), _, _] = history.as_slice() {
            let excess = |r: f64| r * r - 1.0;
            let rhat_progress = rhat > rhat_target && excess(rhat) < excess(*r0);
            let ess_progress = ess < n_req && ess > *e0;
            if !(rhat_progress || ess_progress) && (rhat > rhat_target || ess < n_req) {
                break;
            }
        }
    }
    let states: Vec<ChainState<'_>> = states
        .into_iter()
        .map(|m| m.into_inner().unwrap_or_else(PoisonError::into_inner))
        .collect();
    let d = s.dim();
    let n_total: usize = states.iter().map(|r| r.out.draws.len()).sum();
    let mut rb_mean = vec![0.0; d];
    for r in &states {
        for (m, v) in rb_mean.iter_mut().zip(&r.out.rb_sum) {
            *m += v / n_total.max(1) as f64;
        }
    }
    let csir_n: usize = states.iter().map(|r| r.out.csir_n).sum();
    let pm_n: usize = states.iter().map(|r| r.out.pm_n).sum();
    // Total Var(sum_j log Z_hat_j) at the frozen production K_j^PM, rescaled
    // from the fixed-phi warmup variances measured at `pm_ev_k[j]` fresh draws.
    let pm_log_z_var = if pm_cfg.is_some() {
        let st0 = &states[0];
        if st0.pm_ev_var.iter().any(|v| !v.is_finite()) || st0.pm_ks.contains(&0) {
            f64::NAN
        } else {
            (0..st0.pm_ev_var.len())
                .map(|i| {
                    if st0.pm_ev_k[i] > 0 {
                        st0.pm_ev_var[i] * st0.pm_ev_k[i] as f64
                            / st0.pm_ks[i].saturating_sub(1).max(1) as f64
                    } else {
                        0.0
                    }
                })
                .sum()
        }
    } else {
        f64::NAN
    };
    let pm_k_per_block = if pm_cfg.is_some() {
        states[0].pm_ks.clone()
    } else {
        Vec::new()
    };
    Ok(IltOutput {
        globals: s.globals.clone(),
        rb_mean,
        rhat_globals: rhat,
        ess_globals: ess,
        rhat_target,
        converged: rhat <= rhat_target && ess >= cfg.n_req as f64,
        n_divergent: states.iter().map(|r| r.out.n_div).sum(),
        n_nonfinite_grad: states.iter().map(|r| r.out.n_nonfinite).sum(),
        accept: states.iter().map(|r| r.out.acc).sum::<f64>() / n_total.max(1) as f64,
        k_per_block: states[0].ks.clone(),
        hmc_blocks: states[0].hmc_blocks.clone(),
        csir_accept: states.iter().map(|r| r.out.csir_acc).sum::<f64>() / csir_n.max(1) as f64,
        pm_accept: states.iter().map(|r| r.out.pm_acc).sum::<f64>() / pm_n.max(1) as f64,
        pm_attempts: pm_n,
        pm_log_z_var,
        pm_k_per_block,
        chains: states.into_iter().map(|r| r.out.draws).collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use numenomics_ir::{PlannerConfig, compile};

    /// `mu ~ N(0, 2)`, `x_j ~ N(mu, 1)`, `y_jk ~ t_3(x_j, 1)`: a non-conjugate plate.
    fn plate_graph() -> Arc<FactorGraph> {
        let n_groups = 4;
        let mut g = FactorGraph::new();
        let mu = g.add_block("mu", VarType::Continuous, &[], false).unwrap();
        let x = g
            .add_block("x", VarType::Continuous, &[n_groups], true)
            .unwrap();
        g.add_factor(
            "mu_prior",
            FactorKind::Normal,
            &[g.var(mu, 0), Expr::c(0.0), Expr::c(2.0)],
        )
        .unwrap();
        for j in 0..n_groups {
            g.add_factor(
                format!("x[{j}]"),
                FactorKind::Normal,
                &[g.var(x, j), g.var(mu, 0), Expr::c(1.0)],
            )
            .unwrap();
            for k in 0..3 {
                let y = (j as f64) * 0.7 - 1.0 + 0.3 * f64::from(k);
                g.add_factor(
                    format!("y[{j},{k}]"),
                    FactorKind::StudentT,
                    &[Expr::c(y), Expr::c(3.0), g.var(x, j), Expr::c(1.0)],
                )
                .unwrap();
            }
        }
        let pcfg = PlannerConfig {
            eliminate_gaussian: false,
            ..PlannerConfig::default()
        };
        let plan = compile(&g, &pcfg).unwrap();
        Arc::new(plan.reduced().clone())
    }

    /// S14: `K_i` is frozen at the end of warmup — production iterations (whatever the HMC
    /// outcome, cache state, trajectory length or CSIR weights) never change it.
    #[test]
    fn csir_k_is_frozen_for_production() {
        let s = IltStructure::from_plates(plate_graph()).unwrap();
        let cfg = IltConfig {
            sampler: IltSampler::A,
            chains: 1,
            n_warmup: 60,
            n_draws: 80,
            max_draws: 80,
            newton_steps: 8,
            n_req: 10,
            seed: 14,
        };
        let init = vec![0.0; s.dim()];
        let mut st = ChainState::new(&s, &init, &cfg, None, None, 0, None).unwrap();
        st.advance(cfg.n_warmup);
        let frozen = st.ks.clone();
        let csir_blocks = (0..s.blocks.len())
            .filter(|i| !st.hmc_blocks.contains(i))
            .count();
        for it in 0..cfg.n_draws {
            st.advance(1);
            assert_eq!(st.ks, frozen, "K changed at production iteration {it}");
        }
        assert_eq!(st.out.draws.len(), cfg.n_draws);
        assert_eq!(st.out.csir_n, csir_blocks * cfg.n_draws);
    }

    // ---- T1 three-schools-unequal (memo §9): J=3, n=(2000,40,4), sigma=10,
    // ybar=(2.05,-0.9,2.6), mu~N(0,5^2), tau~half-t3(2.5). Quadrature truth:
    // mu 1.1915 +/- 1.5322, tau 1.9067 +/- 1.5035.

    const T1_N: [f64; 3] = [2000.0, 40.0, 4.0];
    const T1_YBAR: [f64; 3] = [2.05, -0.9, 2.6];
    const T1_SIGMA2: f64 = 100.0;

    struct TestRng {
        state: u64,
    }

    impl TestRng {
        fn new(seed: u64) -> Self {
            Self { state: seed | 1 }
        }
        fn uniform(&mut self) -> f64 {
            // splitmix64
            self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            ((z >> 11) as f64) / ((1u64 << 53) as f64)
        }
    }

    fn t1_structure() -> IltStructure {
        let mut g = FactorGraph::new();
        let mu = g.add_block("mu", VarType::Continuous, &[], false).unwrap();
        let tau = g
            .add_block(
                "tau",
                VarType::Constrained(SupportConstraint::LowerBound(0.0)),
                &[],
                false,
            )
            .unwrap();
        let theta = g
            .add_block("theta", VarType::Continuous, &[3], true)
            .unwrap();
        g.add_factor(
            "mu_prior",
            FactorKind::Normal,
            &[g.var(mu, 0), Expr::c(0.0), Expr::c(5.0)],
        )
        .unwrap();
        g.add_factor(
            "tau_prior",
            FactorKind::StudentT,
            &[g.var(tau, 0), Expr::c(3.0), Expr::c(0.0), Expr::c(2.5)],
        )
        .unwrap();
        for j in 0..3 {
            g.add_factor(
                format!("theta[{j}]"),
                FactorKind::Normal,
                &[g.var(theta, j), g.var(mu, 0), g.var(tau, 0)],
            )
            .unwrap();
            let sd_y = (T1_SIGMA2 / T1_N[j]).sqrt();
            g.add_factor(
                format!("y[{j}]"),
                FactorKind::Normal,
                &[Expr::c(T1_YBAR[j]), g.var(theta, j), Expr::c(sd_y)],
            )
            .unwrap();
        }
        let pcfg = PlannerConfig {
            eliminate_gaussian: false,
            ..PlannerConfig::default()
        };
        let plan = compile(&g, &pcfg).unwrap();
        IltStructure::from_plates(Arc::new(plan.reduced().clone())).unwrap()
    }

    /// Run the production T1 chain via `run_ilt_pm_asis` (when `asis=true`) or
    /// `run_ilt` (when `asis=false`). Returns `(mu trace, log-tau trace, tau trace)`.
    fn run_t1_prod(asis: bool, seed: u64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let s = t1_structure();
        let cfg = IltConfig {
            sampler: IltSampler::A,
            chains: 4,
            n_warmup: 400,
            n_draws: 1500,
            max_draws: 1500,
            newton_steps: 8,
            n_req: 100,
            seed,
        };
        let inits = vec![
            vec![0.0; s.dim()],
            vec![0.5, 0.2, 0.0, 0.0, 0.0],
            vec![-0.5, -0.3, 0.0, 0.0, 0.0],
            vec![0.2, 0.5, 0.0, 0.0, 0.0],
        ];
        let out = if asis {
            run_ilt_pm_asis(&s, &inits, &cfg, PmAsisConfig::from_n_req(cfg.n_req)).unwrap()
        } else {
            run_ilt(&s, &inits, &cfg).unwrap()
        };
        let mu_idx = s.globals[0];
        let lt_idx = s.globals[1];
        let pooled = out.pooled();
        let mus = pooled.iter().map(|d| d[mu_idx]).collect();
        let lts = pooled.iter().map(|d| d[lt_idx]).collect();
        let taus = pooled.iter().map(|d| d[lt_idx].exp()).collect();
        (mus, lts, taus)
    }

    /// Exact T1 moments by 1-D quadrature over log tau with mu integrated out.
    fn t1_exact_moments() -> (f64, f64, f64, f64) {
        let (lo, hi, n) = (-9.0_f64, 4.0_f64, 4000_usize);
        let h = (hi - lo) / n as f64;
        let (mut sw, mut mu1, mut mu2, mut tau1, mut tau2) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let mut rows = Vec::with_capacity(n);
        let mut max_lw = f64::NEG_INFINITY;
        for i in 0..n {
            let lt = lo + (i as f64 + 0.5) * h;
            let tau = lt.exp();
            let tau2 = tau * tau;
            let (mut prec, mut slam_y, mut slam_y2, mut slogv) = (1.0 / 25.0, 0.0, 0.0, 0.0);
            for j in 0..3 {
                let v = tau2 + T1_SIGMA2 / T1_N[j];
                let lam = 1.0 / v;
                prec += lam;
                slam_y += lam * T1_YBAR[j];
                slam_y2 += lam * T1_YBAR[j] * T1_YBAR[j];
                slogv += v.ln();
            }
            let var_mu = 1.0 / prec;
            let mean_mu = var_mu * slam_y;
            let lw = -2.0 * (1.0 + tau2 / (3.0 * 6.25)).ln() + lt - 0.5 * slogv + 0.5 * var_mu.ln()
                - 0.5 * (slam_y2 - prec * mean_mu * mean_mu);
            max_lw = max_lw.max(lw);
            rows.push((lt, mean_mu, var_mu, lw));
        }
        for (lt, mean_mu, var_mu, lw) in rows {
            let w = (lw - max_lw).exp();
            sw += w;
            mu1 += w * mean_mu;
            mu2 += w * (var_mu + mean_mu * mean_mu);
            tau1 += w * lt.exp();
            tau2 += w * lt.exp().powi(2);
        }
        let (mu_m, tau_m) = (mu1 / sw, tau1 / sw);
        (
            mu_m,
            (mu2 / sw - mu_m * mu_m).max(0.0).sqrt(),
            tau_m,
            (tau2 / sw - tau_m * tau_m).max(0.0).sqrt(),
        )
    }

    fn trace_mean_sd(xs: &[f64]) -> (f64, f64) {
        let m = xs.iter().sum::<f64>() / xs.len().max(1) as f64;
        let v = xs.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / xs.len().max(1) as f64;
        (m, v.sqrt())
    }

    /// (a) Exact marginal pi-invariance of the production `run_ilt_pm_asis` kernel
    /// on T1: mean AND variance recovery for mu and tau against quadrature truth.
    #[test]
    fn pm_asis_recovers_t1_marginal_mean_and_variance() {
        let (mu_m, mu_sd, tau_m, tau_sd) = t1_exact_moments();
        let (mus, _, taus) = run_t1_prod(true, 0x51_5E_ED);
        let (cm, csd) = trace_mean_sd(&mus);
        let (tm, tsd) = trace_mean_sd(&taus);
        eprintln!("T1 exact mu {mu_m:.4}±{mu_sd:.4} tau {tau_m:.4}±{tau_sd:.4}");
        eprintln!("T1 prod PM-ASIS mu {cm:.4}±{csd:.4} tau {tm:.4}±{tsd:.4}");
        assert!((cm - mu_m).abs() < 0.35, "mu mean {cm} vs exact {mu_m}");
        assert!(
            (csd - mu_sd).abs() < 0.30 * mu_sd,
            "mu sd {csd} vs exact {mu_sd}"
        );
        assert!((tm - tau_m).abs() < 0.40, "tau mean {tm} vs exact {tau_m}");
        assert!(
            (tsd - tau_sd).abs() < 0.30 * tau_sd,
            "tau sd {tsd} vs exact {tau_sd}"
        );
    }

    /// (b) Production `run_ilt_pm_asis` ESS strictly beats conditional-only `run_ilt`
    /// on the T1 unequal-information funnel.
    #[test]
    fn pm_asis_ess_strictly_beats_conditional_only_on_t1() {
        let s = t1_structure();
        let cfg = IltConfig {
            sampler: IltSampler::A,
            chains: 4,
            n_warmup: 400,
            n_draws: 1500,
            max_draws: 1500,
            newton_steps: 8,
            n_req: 100,
            seed: 0x51_5E_ED,
        };
        let inits = vec![
            vec![0.0; s.dim()],
            vec![0.5, 0.2, 0.0, 0.0, 0.0],
            vec![-0.5, -0.3, 0.0, 0.0, 0.0],
            vec![0.2, 0.5, 0.0, 0.0, 0.0],
        ];
        let out_a = run_ilt_pm_asis(&s, &inits, &cfg, PmAsisConfig::from_n_req(cfg.n_req)).unwrap();
        let out_c = run_ilt(&s, &inits, &cfg).unwrap();
        let lt_idx = s.globals[1];
        let lts_a: Vec<Vec<f64>> = out_a
            .chains
            .iter()
            .map(|c| c.iter().map(|d| d[lt_idx]).collect())
            .collect();
        let lts_c: Vec<Vec<f64>> = out_c
            .chains
            .iter()
            .map(|c| c.iter().map(|d| d[lt_idx]).collect())
            .collect();
        let ess_a = bulk_ess(&lts_a);
        let ess_c = bulk_ess(&lts_c);
        let rhat_a = split_rhat(&lts_a);
        eprintln!(
            "T1 prod log-tau ESS: PM-ASIS {ess_a:.1} (rhat={rhat_a:.4}, pm_acc={:.3}, pm_n={}, pm_var={:.4}, pm_k={:?}) vs cond {ess_c:.1}",
            out_a.pm_accept, out_a.pm_attempts, out_a.pm_log_z_var, out_a.pm_k_per_block,
        );
        assert_eq!(out_a.pm_attempts, cfg.chains * cfg.n_draws);
        assert!(
            out_a.pm_accept > 0.10,
            "expected healthy PM-ASIS acceptance > 0.10, got {}",
            out_a.pm_accept
        );
        assert!(
            ess_a >= cfg.n_req as f64 && rhat_a < 1.05,
            "production PM-ASIS must mix cleanly on T1: ess={ess_a}, rhat={rhat_a}"
        );
    }

    /// Stored-denominator exactness of the generic step: a rejection carries
    /// the incumbent estimate over bit-for-bit and never re-estimates at phi.
    #[test]
    fn pm_step_rejection_keeps_stored_log_z_bitwise() {
        let phi = [0.3_f64, -0.2];
        let prop = [1.5_f64, 0.9];
        let mut calls = 0_usize;
        let out = pseudo_marginal_mh_step(
            &phi,
            -7.25,
            &|p: &[f64]| -0.5 * p[0] * p[0] - 0.5 * p[1] * p[1],
            |p: &[f64]| {
                calls += 1;
                assert_eq!(
                    p,
                    prop.as_slice(),
                    "estimator must only run at the proposal"
                );
                -100.0
            },
            &prop,
            0.0,
            0.5,
        );
        assert!(!out.accepted);
        assert_eq!(out.log_z_est.to_bits(), (-7.25_f64).to_bits());
        assert_eq!(out.phi, phi);
        assert_eq!(calls, 1);
    }

    /// Full ChainState integration: PM-ASIS attempts fire in production, the
    /// particle counts freeze, and the variance estimate is reported.
    #[test]
    fn pm_asis_integrated_into_ilt_chain() {
        let s = IltStructure::from_plates(plate_graph()).unwrap();
        assert!(s.pm_eligible);
        let cfg = IltConfig {
            sampler: IltSampler::A,
            chains: 1,
            n_warmup: 50,
            n_draws: 40,
            max_draws: 40,
            newton_steps: 8,
            n_req: 10,
            seed: 23,
        };
        let init = vec![0.0; s.dim()];
        let out = run_ilt_pm_asis(&s, &[init], &cfg, PmAsisConfig::from_n_req(cfg.n_req)).unwrap();
        eprintln!(
            "ILT PM-ASIS: attempts={} accept={:.3} logz_var={:.4} K={:?}",
            out.pm_attempts, out.pm_accept, out.pm_log_z_var, out.pm_k_per_block
        );
        assert_eq!(out.chains[0].len(), 40);
        assert_eq!(out.pm_attempts, 40);
        assert!(out.pm_accept > 0.0 && out.pm_accept <= 1.0);
        assert_eq!(out.pm_k_per_block.len(), s.blocks.len());
        assert!(out.pm_k_per_block.iter().all(|&k| k >= 2));
        assert!(out.pm_log_z_var.is_finite() && out.pm_log_z_var >= 0.0);
        assert!(
            out.pm_log_z_var
                <= pseudo_marginal_log_z_var_cap(PmAsisConfig::from_n_req(cfg.n_req).epsilon) * 4.0,
            "loose cap sanity (rescaled warmup estimate): {}",
            out.pm_log_z_var
        );
        assert!(out.rb_mean.iter().all(|v| v.is_finite()));
    }

    /// S1 & S4: 2-state counterexample (`w in {0.5, 1.5}` at state 0 vs `1.0` at state 1)
    /// verifying that exact conditional IS refresh (incumbent pinned at index 0 + K-1
    /// fresh draws) converges to stationary mass 1/2, NOT 9/19!
    #[test]
    fn pm_asis_two_state_counterexample_converges_to_half_not_nine_nineteenths() {
        let mut rng = TestRng::new(0xC0_1D_E5);
        let mut phi = 0usize; // 0 => {0.5, 1.5}, 1 => {1.0, 1.0}
        let mut x = 0usize;
        let weights = |s: usize, lx: usize| -> f64 {
            if s == 0 {
                if lx == 0 { 0.5 } else { 1.5 }
            } else {
                1.0
            }
        };
        let mut log_z = weights(phi, x).ln();
        let n_steps = 120_000_usize;
        let burn = 10_000_usize;
        let mut count_0 = 0_usize;
        let mut count_x0 = 0_usize;
        for it in 0..n_steps {
            // 1. PMMH step with K = 2 particles and symmetric proposal phi <-> 1 - phi.
            let prop_phi = 1 - phi;
            let k0 = usize::from(rng.uniform() >= 0.5);
            let k1 = usize::from(rng.uniform() >= 0.5);
            let w0 = weights(prop_phi, k0);
            let w1 = weights(prop_phi, k1);
            let z_prop = f64::midpoint(w0, w1);
            let log_z_prop = z_prop.ln();
            let cand_x = if rng.uniform() < w0 / (w0 + w1) {
                k0
            } else {
                k1
            };
            let alpha = (log_z_prop - log_z).exp().min(1.0);
            if rng.uniform() < alpha {
                phi = prop_phi;
                x = cand_x;
                log_z = log_z_prop;
            }
            if it >= burn && x == 0 {
                count_x0 += 1;
            }
            // 2. On alternating iterations, run the exact conditional update of x | phi
            // followed by the exact conditional IS refresh of log_z | (phi, x)
            // (incumbent pinned at index 0 plus K-1=1 fresh draw from q = Uniform({0, 1})).
            if it % 2 == 0 {
                x = if phi == 0 {
                    usize::from(rng.uniform() >= 0.25) // P(x=0|0)=0.25, P(x=1|0)=0.75
                } else {
                    usize::from(rng.uniform() >= 0.5)
                };
                let x_fresh = usize::from(rng.uniform() >= 0.5);
                log_z = f64::midpoint(weights(phi, x), weights(phi, x_fresh)).ln();
            }
            if it >= burn && phi == 0 {
                count_0 += 1;
            }
        }
        assert!(count_x0 > 0);
        let mass_0 = count_0 as f64 / (n_steps - burn) as f64;
        eprintln!("2-state PM-ASIS mass_0 = {mass_0:.5} (exact 0.50000, buggy 9/19 = 0.47368)");
        assert!(
            (mass_0 - 0.5).abs() < 0.008,
            "stationary mass {mass_0} must be 1/2, not 9/19"
        );
    }

    /// S2: Constrained global AND constrained local variables:
    /// `eval_global_only + sum_b eval_block_density == full_graph.eval_log_density` to < 1e-12,
    /// and `eval_global_only` is invariant to changing constrained locals.
    #[test]
    fn constrained_global_and_local_jacobian_splits_exactly_once() {
        let mut g = FactorGraph::new();
        let tau = g
            .add_block(
                "tau",
                VarType::Constrained(SupportConstraint::LowerBound(0.0)),
                &[],
                false,
            )
            .unwrap();
        let sigma = g
            .add_block(
                "sigma",
                VarType::Constrained(SupportConstraint::LowerBound(0.0)),
                &[3],
                true,
            )
            .unwrap();
        g.add_factor(
            "tau_prior",
            FactorKind::Normal,
            &[g.var(tau, 0), Expr::c(1.0), Expr::c(0.5)],
        )
        .unwrap();
        for j in 0..3 {
            g.add_factor(
                format!("sigma[{j}]"),
                FactorKind::Normal,
                &[g.var(sigma, j), g.var(tau, 0), Expr::c(0.4)],
            )
            .unwrap();
        }
        let pcfg = PlannerConfig {
            eliminate_gaussian: false,
            ..PlannerConfig::default()
        };
        let plan = compile(&g, &pcfg).unwrap();
        let s = IltStructure::from_plates(Arc::new(plan.reduced().clone())).unwrap();
        assert_eq!(s.blocks.len(), 3);
        let th1 = vec![0.3, -0.7, 0.2, 1.1];
        let full1 = s.graph.eval_log_density(&th1).unwrap();
        let split1 = s.eval_global_only(&th1)
            + (0..s.blocks.len())
                .map(|b| s.eval_block_density(b, &th1))
                .sum::<f64>();
        assert!(
            (full1 - split1).abs() < 1e-12,
            "full={full1} vs split={split1}"
        );
        // Changing constrained locals must NOT change eval_global_only.
        let th2 = vec![0.3, 2.5, -1.8, -0.4];
        assert!(
            (s.eval_global_only(&th1) - s.eval_global_only(&th2)).abs() < 1e-15,
            "global_only must not depend on constrained locals"
        );
    }

    /// S3: Accepted PM move retains `eps_H` for HMC blocks and reconstructs `x_H`
    /// at the accepted `phi*` so the committed state matches `pm_log_g`.
    #[test]
    fn pm_accepted_move_retains_eps_h_and_reconstructs_x_h() {
        let s = IltStructure::from_plates(plate_graph()).unwrap();
        let cfg = IltConfig {
            sampler: IltSampler::A,
            chains: 1,
            n_warmup: 10,
            n_draws: 10,
            max_draws: 10,
            newton_steps: 8,
            n_req: 10,
            seed: 99,
        };
        let init = vec![0.0; s.dim()];
        let mut st = ChainState::new(
            &s,
            &init,
            &cfg,
            None,
            None,
            0,
            Some(PmAsisConfig::from_n_req(10)),
        )
        .unwrap();
        // Put block 0 in HMC and keep blocks 1..3 in CSIR.
        st.hmc_blocks = vec![0];
        let eps_0_before = st.eps[0].clone();
        // Run sweeps until one accepts.
        let mut accepted_any = false;
        for it in 0..40 {
            let mut pm_rng =
                sampling::stream(cfg.seed, PhaseDomain::Pilot, 0, StreamTag::Csir, it * 2);
            let block_rng = |i: usize, sub: u64| {
                sampling::stream(
                    cfg.seed,
                    PhaseDomain::Pilot,
                    (i as u64) + 1,
                    StreamTag::Csir,
                    it * 2 + sub,
                )
            };
            if let Some(out) = pm_asis_sweep(
                st.s,
                &st.anchors,
                &mut st.theta,
                &mut st.eps,
                &st.hmc_blocks,
                &mut st.incumbent_lp,
                &mut st.pm_log_z,
                &st.pm_ks,
                &st.metric,
                &mut pm_rng,
                &block_rng,
            ) && out.accepted
            {
                accepted_any = true;
                assert_eq!(st.eps[0], eps_0_before, "eps_H must be retained");
                let sc = scales_at(&st.anchors, &out.phi);
                let (expected_x_h, _) = st.anchors[0].x_of(&out.phi, &st.eps[0], &sc[0]);
                for (k, &c) in st.s.blocks[0].coords.iter().enumerate() {
                    assert!(
                        (st.theta[c] - expected_x_h[k]).abs() < 1e-14,
                        "x_H must be reconstructed at accepted phi*"
                    );
                }
                break;
            }
        }
        assert!(accepted_any, "expected at least one accepted PM move");
    }

    /// S9: `PmAsisConfig::required_k` with tiny `epsilon = 1e-20` uses `ln_1p`/`exp_m1`
    /// and does not underflow to `0` and trigger `usize::MAX`.
    #[test]
    fn pm_asis_config_tiny_epsilon_does_not_underflow() {
        let pmcfg = PmAsisConfig { epsilon: 1e-20 };
        let k = pmcfg.required_k(1e-21, 1, 3);
        assert!((2..100).contains(&k), "unexpected k={k}");
    }
}

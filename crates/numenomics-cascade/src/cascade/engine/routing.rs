//! Structural block selection, symmetry plate extraction, collapsed draw lifting, and
//! target wrapper helpers shared across Cascade routing stages.

use core::sync::atomic::{AtomicU64, Ordering};

use numenomics_algo::nuts::MAX_DENSE_SPD_DIM;
use numenomics_core::oracle::NormalizationProvenance;
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_ir::{CertifiedSchurBlock, ModelGraph, WoodburyLinearBlock};

use super::config::CascadeConfig;
use super::coordinate_symmetry::CoordinateSymmetry;
use super::schur::MAX_WOODBURY_P_DIM;
use super::scout::DiscoveredBasin;
use super::whitebox::StructuralPulledTarget;
use crate::cascade::plan::EvalBudget;
use crate::par::par_map;
use crate::sampling::{self, StreamTag};
use crate::target::Target;

/// Select the highest-value certified Schur block within `max_colors` (must leave at least
/// 1 core coordinate, eliminate at least 4 coordinates, and eliminate at least half the model
/// dimension so the 2-grad-per-step Schur marginal strictly beats 1-grad non-centering).
///
/// When `max_colors == 1`, strictly restricts to 1-color diagonal blocks. When `max_colors >= 2`,
/// admits both symbolic block-arrowhead/sparse blocks (which evaluate `H_WW(u)` in 0 HVPs) and
/// non-symbolic blocks with `n_colors <= max_colors`, preferring zero-HVP symbolic blocks first
/// and then maximizing eliminated coordinates.
pub(super) fn select_schur_block(
    mg: &ModelGraph,
    max_colors: usize,
) -> Option<&CertifiedSchurBlock> {
    if max_colors == 0 {
        return None;
    }
    mg.schur_blocks
        .iter()
        .filter(|b| {
            let b_dim = b.elim_coords.len();
            let dense_upper = b_dim.saturating_mul(b_dim + 1) / 2;
            let has_symbolic = b.diag_prec_exprs.is_some()
                || (b.sparse_prec_exprs.is_some() && b.support_pairs.len() < dense_upper);
            let color_ok = if max_colors == 1 {
                b.n_colors == 1
            } else if has_symbolic {
                true
            } else {
                b.n_colors <= max_colors
            };
            b.n_colors >= 1
                && color_ok
                && b_dim >= 4
                && b_dim * 2 >= mg.dim
                && !b.core_coords.is_empty()
                && b.prec_parent_core_indices.len() <= 4
        })
        .max_by_key(|b| {
            let has_symbolic = b.diag_prec_exprs.is_some() || b.sparse_prec_exprs.is_some();
            (
                usize::from(has_symbolic),
                b.elim_coords.len(),
                usize::from(b.is_diagonal),
                usize::MAX - b.n_colors,
            )
        })
}

/// Minimum observation count `N` at which Pass-1 [`StructuralPulledTarget`] + `group_whitening`
/// is statically preferred over Pass-2b [`WoodburyCollapsedTarget`] when Pass-1 `funnel_edges`
/// already covers every eliminated regression coordinate (`O(N^2 P + N^3)` dense BLAS per
/// Woodbury evaluation exceeds Pass-1 non-centering at larger `N`).
pub(super) const WOODBURY_FUNNEL_PREFER_PASS1_MIN_N: usize = 32;

/// Purely static graph/dimension check: does Pass-1 `funnel_edges` (when enabled, valid in
/// the current peel frame, and compilable by [`numenomics_ir::FunnelMap::compile`]) already
/// cover every scale-varying eliminable coordinate of `block`?
///
/// Fixed-scale Gaussian coordinates (e.g. an intercept `alpha ~ N(0, 2^2)` whose
/// `prior_var_expr` has `deps.is_empty()`) carry no funnel geometry and require no funnel edge,
/// while requiring `covered_count > 0` ensures pure fixed-scale linear regressions still use
/// Woodbury. Verifying `FunnelMap::compile` matches `StructuralPulledTarget` (`whitebox.rs`)
/// so Woodbury is never skipped when non-triangular/invalid funnel edges would be dropped.
pub(super) fn woodbury_elim_covered_by_pass1_funnels(
    mg: &ModelGraph,
    block: &WoodburyLinearBlock,
    enable_whitebox_funnel: bool,
    has_affine_peel: bool,
) -> bool {
    if !enable_whitebox_funnel || mg.funnel_edges.is_empty() {
        return false;
    }
    let active_edges: Vec<numenomics_ir::StructuralFunnelEdge> = mg
        .funnel_edges
        .iter()
        .filter(|edge| {
            has_affine_peel
                || !(edge.requires_affine_peel
                    || mg.requires_affine_peel
                    || mg.affine_peel.is_some())
        })
        .cloned()
        .collect();
    if active_edges.is_empty() {
        return false;
    }
    let mut covered = vec![false; mg.dim];
    for edge in &active_edges {
        if edge.child < mg.dim {
            covered[edge.child] = true;
        }
    }
    let mut covered_count = 0_usize;
    for (j, &coord) in block.elim_coords.iter().enumerate() {
        if coord >= mg.dim {
            return false;
        }
        if covered[coord] {
            covered_count += 1;
        } else {
            let has_fixed_prior_scale = block
                .prior_var_exprs
                .get(j)
                .is_some_and(|expr| expr.deps.is_empty());
            if !has_fixed_prior_scale {
                return false;
            }
        }
    }
    if covered_count == 0 {
        return false;
    }
    let alpha = vec![1.0; active_edges.len()];
    numenomics_ir::FunnelMap::compile(&active_edges, &alpha, mg.dim).is_ok()
}

/// Select the highest-value certified Woodbury low-rank regression block (`N < P <= 256`).
///
/// Purely static pre-sampling route gate (zero posterior-draw feedback): when Pass-1
/// `funnel_edges` is enabled and already covers all eliminable coordinates with
/// `n_obs >= WOODBURY_FUNNEL_PREFER_PASS1_MIN_N`, statically prefer Pass-1
/// [`StructuralPulledTarget`] + `group_whitening` over Pass-2b Woodbury collapse.
pub(super) fn select_woodbury_block(
    mg: &ModelGraph,
    enable_whitebox_funnel: bool,
    has_affine_peel: bool,
) -> Option<&WoodburyLinearBlock> {
    mg.woodbury_blocks
        .iter()
        .filter(|b| {
            b.n_obs >= 1
                && b.n_obs < b.p_dim
                && b.p_dim >= 4
                && b.p_dim <= MAX_WOODBURY_P_DIM
                && b.elim_coords.len() == b.p_dim
                && !b.core_coords.is_empty()
                && !(b.n_obs >= WOODBURY_FUNNEL_PREFER_PASS1_MIN_N
                    && woodbury_elim_covered_by_pass1_funnels(
                        mg,
                        b,
                        enable_whitebox_funnel,
                        has_affine_peel,
                    ))
        })
        .max_by_key(|b| b.p_dim)
}

/// Target wrapper that checks `is_failed()` around every evaluation and immediately trips
/// `budget.abort()` on any fail-closed stationarity, recovery, or oracle fault so
/// `run_cascade_core` unwinds immediately instead of burning remaining warmup/production draws.
pub(super) struct FailClosedTarget<'a, T: ?Sized, F> {
    inner: &'a T,
    budget: &'a EvalBudget,
    is_failed: F,
}

impl<'a, T: ?Sized, F> FailClosedTarget<'a, T, F> {
    pub(super) fn new(inner: &'a T, budget: &'a EvalBudget, is_failed: F) -> Self {
        Self {
            inner,
            budget,
            is_failed,
        }
    }
}

impl<T: Target + ?Sized, F: Fn() -> bool + Send + Sync> Target for FailClosedTarget<'_, T, F> {
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        if self.budget.is_aborted() || (self.is_failed)() {
            self.budget.abort();
            return f64::NEG_INFINITY;
        }
        let lp = self.inner.log_density(x);
        if (self.is_failed)() {
            self.budget.abort();
            return f64::NEG_INFINITY;
        }
        lp
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        if self.budget.is_aborted() || (self.is_failed)() {
            self.budget.abort();
            grad.fill(0.0);
            return f64::NEG_INFINITY;
        }
        let lp = self.inner.log_density_grad(x, grad);
        if (self.is_failed)() {
            self.budget.abort();
            grad.fill(0.0);
            return f64::NEG_INFINITY;
        }
        lp
    }

    fn log_density_hvp(&self, x: &[f64], v: &[f64], hvp_out: &mut [f64]) -> Option<f64> {
        if self.budget.is_aborted() || (self.is_failed)() {
            self.budget.abort();
            hvp_out.fill(0.0);
            return Some(f64::NEG_INFINITY);
        }
        let lp = self.inner.log_density_hvp(x, v, hvp_out)?;
        if (self.is_failed)() {
            self.budget.abort();
            hvp_out.fill(0.0);
            return Some(f64::NEG_INFINITY);
        }
        Some(lp)
    }

    fn normalization(&self) -> numenomics_core::oracle::NormalizationProvenance {
        self.inner.normalization()
    }

    fn param_names(&self) -> Vec<String> {
        self.inner.param_names()
    }
}

/// Maximum per-unit block size extracted from [`CoordinateSymmetry`] for `PlateShared` metrics.
const MAX_SYM_PLATE_BLOCK_DIM: usize = 128;

/// Decode a [`SignedPermutation`](crate::cascade::engine::coordinate_symmetry::SignedPermutation)
/// into `(source, negative)` via its action on `[1, 2, ..., dim]`.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
pub(crate) fn decode_signed_perm(
    g: &crate::cascade::engine::coordinate_symmetry::SignedPermutation,
    dim: usize,
) -> Option<(Vec<usize>, Vec<bool>)> {
    let probe: Vec<f64> = (1..=dim).map(|k| k as f64).collect();
    let img = g.apply(&probe);
    if img.len() != dim {
        return None;
    }
    let mut source = Vec::with_capacity(dim);
    let mut negative = Vec::with_capacity(dim);
    for &v in &img {
        let idx1 = v.abs().round() as usize;
        if idx1 == 0 || idx1 > dim {
            return None;
        }
        source.push(idx1 - 1);
        negative.push(v < 0.0);
    }
    Some((source, negative))
}

/// Find the minimal-support pure diagonal sign flip in `symmetry` negating coordinate `j`,
/// returning its sorted support `B` (`j in B`), or `None` if no pure sign flip negates `j`.
#[allow(clippy::cast_precision_loss)]
pub(crate) fn minimal_pure_sign_flip_support(
    symmetry: &CoordinateSymmetry,
    dim: usize,
    j: usize,
) -> Option<Vec<usize>> {
    let big = 4.0 * (dim as f64).sqrt().max(4.0);
    let mut x = Vec::with_capacity(dim);
    for i in 0..dim {
        let h = ((i.wrapping_mul(2_654_435_761) >> 16) & 1023) as f64 / 1024.0;
        x.push(1.0 + 3.0 * h);
    }
    let mut reference = x.clone();
    x[j] = big;
    reference[j] = -big;
    let g = symmetry.align(&x, &reference)?;
    let (source, negative) = decode_signed_perm(&g, dim)?;
    if !negative[j] || source.iter().enumerate().any(|(i, &s)| s != i) {
        return None;
    }
    let support: Vec<usize> = negative
        .iter()
        .enumerate()
        .filter_map(|(i, &neg)| neg.then_some(i))
        .collect();
    Some(support)
}

/// Extract the largest exchangeable signed-block family (`H >= 2` disjoint congruent blocks of
/// equal size `2 <= m <= 128`) from a [`CoordinateSymmetry`] group `S_H ⋉ (Z/2)^H`, with every
/// block aligned to the exact same internal coordinate order and uniform block sign.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub(crate) fn select_symmetry_plate_blocks(
    symmetry: &CoordinateSymmetry,
    dim: usize,
) -> Option<Vec<Vec<usize>>> {
    if dim < 4 {
        return None;
    }
    let max_m = MAX_SYM_PLATE_BLOCK_DIM.min(MAX_DENSE_SPD_DIM);
    let mut owner = vec![usize::MAX; dim];
    let mut raw_blocks: Vec<Vec<usize>> = Vec::new();
    let mut overlapped = vec![false; dim];

    for j in 0..dim {
        if owner[j] != usize::MAX || overlapped[j] {
            continue;
        }
        let Some(support) = minimal_pure_sign_flip_support(symmetry, dim, j) else {
            continue;
        };
        if !(2..=max_m).contains(&support.len()) {
            continue;
        }
        if support
            .iter()
            .any(|&i| owner[i] != usize::MAX || overlapped[i])
        {
            for &i in &support {
                overlapped[i] = true;
            }
            continue;
        }
        let blk_id = raw_blocks.len();
        for &i in &support {
            owner[i] = blk_id;
        }
        raw_blocks.push(support);
    }

    let clean_blocks: Vec<Vec<usize>> = raw_blocks
        .into_iter()
        .filter(|blk| blk.iter().all(|&i| !overlapped[i]))
        .collect();
    if clean_blocks.len() < 2 {
        return None;
    }

    let mut orbit_p1: Vec<f64> = (0..dim)
        .map(|i| 2.0 + ((i as f64 + 1.0) * std::f64::consts::GOLDEN_RATIO).sin())
        .collect();
    let mut orbit_p2: Vec<f64> = (0..dim)
        .map(|i| 2.0 + ((i as f64 + 1.0) * core::f64::consts::E).cos())
        .collect();
    symmetry.symmetrize_diag(&mut orbit_p1);
    symmetry.symmetrize_diag(&mut orbit_p2);

    let n_blks = clean_blocks.len();
    let mut grouped = vec![false; n_blks];
    let mut best: Option<(usize, Vec<Vec<usize>>)> = None;
    let big = 4.0 * (dim as f64).sqrt().max(4.0);

    for a in 0..n_blks {
        if grouped[a] {
            continue;
        }
        grouped[a] = true;
        let base = &clean_blocks[a];
        let m = base.len();
        let mut group: Vec<Vec<usize>> = vec![base.clone()];
        let mut in_base = vec![usize::MAX; dim];
        for (pos, &idx) in base.iter().enumerate() {
            in_base[idx] = pos;
        }

        for b in (a + 1)..n_blks {
            if grouped[b] || clean_blocks[b].len() != m {
                continue;
            }
            let cand = &clean_blocks[b];
            let mut aligned: Option<Vec<usize>> = None;
            let mut x = vec![0.0_f64; dim];
            x[base[0]] = big;
            for sign in [1.0_f64, -1.0_f64] {
                let mut reference = vec![0.0_f64; dim];
                for &idx in cand {
                    reference[idx] = sign * big;
                }
                let Some(g) = symmetry.align(&x, &reference) else {
                    continue;
                };
                let Some((source, negative)) = decode_signed_perm(&g, dim) else {
                    continue;
                };
                let mut ordered = vec![usize::MAX; m];
                let mut block_neg: Option<bool> = None;
                let mut ok = true;
                for &dst in cand {
                    let src = source[dst];
                    let pos = in_base[src];
                    if pos == usize::MAX || ordered[pos] != usize::MAX {
                        ok = false;
                        break;
                    }
                    if let Some(prev_neg) = block_neg {
                        if prev_neg != negative[dst] {
                            ok = false;
                            break;
                        }
                    } else {
                        block_neg = Some(negative[dst]);
                    }
                    if (orbit_p1[dst] - orbit_p1[src]).abs() > 1e-10
                        || (orbit_p2[dst] - orbit_p2[src]).abs() > 1e-10
                    {
                        ok = false;
                        break;
                    }
                    ordered[pos] = dst;
                }
                if ok && ordered.iter().all(|&idx| idx != usize::MAX) {
                    aligned = Some(ordered);
                    break;
                }
            }
            if let Some(ordered) = aligned {
                grouped[b] = true;
                group.push(ordered);
            }
        }
        if group.len() >= 2 {
            // `base` is the minimal-support pure sign flip of `base[0]`; no strict non-empty
            // subset `S ⊂ base` can be a pure sign flip (otherwise either `S` or `base \ S`
            // would be a strictly smaller pure sign flip containing `base[0]`).
            let coverage = group.len() * m;
            if best.as_ref().is_none_or(|(c, _)| coverage > *c) {
                best = Some((coverage, group));
            }
        }
    }
    best.map(|(_, blocks)| blocks)
}

/// Detect the largest uniform exchangeable plate (`K >= 2`, `4 <= m <= MAX_DENSE_SPD_DIM`)
/// from `ModelGraph` for plate-shared block metric adaptation (`I_K ⊗ B`).
pub(super) fn select_uniform_plate_blocks(mg: &ModelGraph, dim: usize) -> Option<Vec<Vec<usize>>> {
    let mut best: Option<(usize, Vec<Vec<usize>>)> = None;
    for plate in mg.graph.plates() {
        let k = plate.local_vars.len();
        if k < 2 {
            continue;
        }
        let m = plate.local_vars[0].len();
        if !(4..=MAX_DENSE_SPD_DIM).contains(&m) {
            continue;
        }
        if plate.local_vars.iter().any(|inst| inst.len() != m) {
            continue;
        }
        let mut seen = vec![false; dim];
        let mut disjoint_and_valid = true;
        for inst in &plate.local_vars {
            for &idx in inst {
                if idx >= dim || seen[idx] {
                    disjoint_and_valid = false;
                    break;
                }
                seen[idx] = true;
            }
            if !disjoint_and_valid {
                break;
            }
        }
        if !disjoint_and_valid {
            continue;
        }
        let coverage = k * m;
        if best.as_ref().is_none_or(|(c, _)| coverage > *c) {
            best = Some((coverage, plate.local_vars.clone()));
        }
    }
    best.map(|(_, blocks)| blocks)
}

/// Lift all core draws back into original coordinates using `lift_one`, reserving `lift_cost`
/// atomically against `max_lift_evals` before each lift. Refuses to return any partial batch
/// on reservation shortage, lift failure, or non-finite mapped draw.
pub(super) fn lift_collapsed_chains<F>(
    label: &str,
    lift_one: F,
    peeled: &StructuralPulledTarget<'_, impl Target + ?Sized>,
    core_chains: &[Vec<Vec<f64>>],
    cfg: &CascadeConfig,
    max_lift_evals: u64,
    lift_cost: u64,
) -> Result<Vec<Vec<Vec<f64>>>, String>
where
    F: Fn(&[f64], &mut Substream) -> Option<Vec<f64>> + Sync,
{
    if core_chains.is_empty() {
        return Err(format!("Layer-2 {label} produced no core chains to lift"));
    }
    let lift_budget_left = AtomicU64::new(max_lift_evals);
    let lift_one_chain = |chain_idx: usize, ch: &Vec<Vec<f64>>| {
        let mut rng = sampling::stream(
            cfg.seed,
            PhaseDomain::Production,
            chain_idx as u64,
            StreamTag::BackSample,
            0x5343_4855,
        );
        let mut out_ch = Vec::with_capacity(ch.len());
        let mut failed = 0_usize;
        let mut truncated = 0_usize;
        for u_core in ch {
            let reserved = if max_lift_evals == u64::MAX {
                true
            } else {
                loop {
                    let rem = lift_budget_left.load(Ordering::Relaxed);
                    let Some(next) = rem.checked_sub(lift_cost) else {
                        break false;
                    };
                    if lift_budget_left
                        .compare_exchange_weak(rem, next, Ordering::Relaxed, Ordering::Relaxed)
                        .is_ok()
                    {
                        break true;
                    }
                }
            };
            if !reserved {
                truncated += 1;
                continue;
            }
            if let Some(full_u) = lift_one(u_core, &mut rng) {
                let draw = peeled.push_forward_draw(&full_u);
                if draw.iter().all(|v| v.is_finite()) {
                    out_ch.push(draw);
                } else {
                    failed += 1;
                }
            } else {
                failed += 1;
            }
        }
        (out_ch, ch.len(), failed, truncated)
    };
    let lifted: Vec<(Vec<Vec<f64>>, usize, usize, usize)> = if cfg.parallel_chains {
        par_map(core_chains.len(), |idx| {
            lift_one_chain(idx, &core_chains[idx])
        })
    } else {
        core_chains
            .iter()
            .enumerate()
            .map(|(idx, ch)| lift_one_chain(idx, ch))
            .collect()
    };
    let mut chains = Vec::with_capacity(lifted.len());
    let mut total_core_draws = 0_usize;
    let mut total_lift_failures = 0_usize;
    let mut total_budget_truncated = 0_usize;
    for (out_ch, n_core, failed, truncated) in lifted {
        total_core_draws += n_core;
        total_lift_failures += failed;
        total_budget_truncated += truncated;
        chains.push(out_ch);
    }
    if total_lift_failures > 0 {
        return Err(format!(
            "Layer-2 {label} conditional lift failed on {total_lift_failures} of {total_core_draws} draw(s); refusing to return biased truncated chains"
        ));
    }
    if total_budget_truncated > 0 {
        return Err(format!(
            "Layer-2 {label} conditional lift exhausted evaluation budget ({total_budget_truncated} of {total_core_draws} draw(s) unlifted); refusing to return truncated chains"
        ));
    }
    if chains.is_empty() || chains.iter().any(|ch| ch.len() < 2) {
        return Err(format!(
            "Layer-2 {label} produced fewer than 2 draws per chain"
        ));
    }
    Ok(chains)
}

/// Zero-overhead wrapper allowing immutable `&T` to flow through `run_cascade_core_mut` and
/// `run_adaptive_walnuts_mut`.
pub(in crate::cascade) struct RefTarget<'a, T: ?Sized>(pub(in crate::cascade) &'a T);

impl<T: Target + ?Sized> Target for RefTarget<'_, T> {
    #[inline]
    fn dim(&self) -> usize {
        self.0.dim()
    }
    #[inline]
    fn log_density(&self, x: &[f64]) -> f64 {
        self.0.log_density(x)
    }
    #[inline]
    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        self.0.log_density_grad(x, grad)
    }
    #[inline]
    fn spawn_local_eval(&self) -> Option<Box<dyn crate::target::LocalTargetEval + '_>> {
        self.0.spawn_local_eval()
    }
    #[inline]
    fn normalization(&self) -> NormalizationProvenance {
        self.0.normalization()
    }
    #[inline]
    fn param_names(&self) -> Vec<String> {
        self.0.param_names()
    }
}

/// Largest R-hat of the functions of the draws that no symmetry changes, zero without draws.
pub(super) fn invariant_rhat(symmetry: &CoordinateSymmetry, chains: &[Vec<Vec<f64>>]) -> f64 {
    let invariants = symmetry.invariants();
    let n_chains = chains.len();
    let n_draws = chains.first().map_or(0, Vec::len);
    if invariants.is_empty()
        || n_chains == 0
        || n_draws < 4
        || chains.iter().any(|c| c.len() != n_draws)
    {
        let rhat = |f: &dyn Fn(&[f64]) -> f64| {
            let values: Vec<Vec<f64>> = (chains.iter())
                .map(|c| c.iter().map(|x| f(x)).collect())
                .collect();
            let values: Vec<&[f64]> = values.iter().map(Vec::as_slice).collect();
            numenomics_diag::rhat::rank_split_rhat(&values).value
        };
        return invariants.iter().map(|f| rhat(&**f)).fold(0.0, f64::max);
    }
    let mut ws = numenomics_diag::DiagnosticWorkspace::new(n_chains, n_draws);
    let mut flat = Vec::with_capacity(n_chains * n_draws);
    let mut max_rhat = 0.0_f64;
    for inv in &invariants {
        flat.clear();
        for c in chains {
            for x in c {
                flat.push(inv(x));
            }
        }
        let rh = ws.compute_rhat_contiguous(&flat, n_chains, n_draws).value;
        max_rhat = max_rhat.max(rh);
    }
    max_rhat
}

/// Returns `true` iff `basin.mode` lies close enough to the origin that every signed permutation
/// `g ∈ B_d` maps `mode` within `1e-4` squared diagonal-scale units of `mode` (matching
/// `keeps_basin_for_unfold`), certified by `‖g(m) - m‖² ≤ 4 ‖m‖²` (`signedPerm_displacement_sq_le`
/// in `CoordinateSymmetry.lean`).
pub(in crate::cascade) fn mode_fixed_at_origin(basin: &DiscoveredBasin) -> bool {
    if basin.mode.is_empty() || basin.mode.len() != basin.diag_scale.len() {
        return false;
    }
    let mut min_scale = f64::INFINITY;
    let mut norm_sq = 0.0_f64;
    for (&m, &s) in basin.mode.iter().zip(&basin.diag_scale) {
        if !m.is_finite() || !s.is_finite() || s <= 0.0 {
            return false;
        }
        min_scale = min_scale.min(s);
        norm_sq += m * m;
    }
    let s_min = min_scale.max(1e-9);
    4.0 * norm_sq <= 1e-4 * s_min * s_min
}

pub(super) fn sv_transport_env_enabled() -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    {
        if let Ok(v) = std::env::var("NUMENOMICS_CASCADE_SV_TRANSPORT") {
            let trimmed = v.trim();
            if trimmed == "0"
                || trimmed.eq_ignore_ascii_case("false")
                || trimmed.eq_ignore_ascii_case("off")
            {
                return false;
            }
        }
    }
    true
}

pub(super) fn bym2_transport_env_enabled() -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    {
        if let Ok(v) = std::env::var("NUMENOMICS_CASCADE_BYM2_TRANSPORT") {
            let trimmed = v.trim();
            if trimmed == "0"
                || trimmed.eq_ignore_ascii_case("false")
                || trimmed.eq_ignore_ascii_case("off")
            {
                return false;
            }
        }
    }
    true
}

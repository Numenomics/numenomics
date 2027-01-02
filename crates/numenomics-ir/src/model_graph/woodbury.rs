//! Certified Woodbury low-rank linear-Gaussian regression block extraction (`N < P <= 256`).

use std::collections::{BTreeMap, BTreeSet};

use crate::graph::{BinOp, Expr, FactorGraph, FactorKind, LocalTape, UnOp};
use crate::schema::VarType;

use super::expr::{
    collect_additive, expr_slots, is_sum_node, prove_strictly_negative, prove_strictly_positive,
    simplify_expr, tape_may_contain_square, tape_root_to_unc_expr,
};
use super::scalar_expr::CompiledScalarExpr;
use super::specs::WoodburyLinearBlock;

// =======================================================================================
// Certified Woodbury low-rank linear-Gaussian regression block extraction (N < P <= 256)
// =======================================================================================

/// Maximum eliminated coefficient dimension `P` accepted for Woodbury collapse.
pub(super) const MAX_WOODBURY_P_DIM: usize = 256;

/// Peel strictly nonzero scalar multipliers/divisors out of a squared residual
/// `weight * (payload)^2`, rewriting `w * (num / den)^2 -> (w / den^2) * num^2` and
/// `w * (s * sum)^2 -> (w * s^2) * sum^2`.
fn peel_sq_scale(weight: &Expr, payload: Expr) -> (Expr, Expr) {
    let mut w = simplify_expr(weight);
    let mut p = payload;
    loop {
        match p {
            Expr::Un(UnOp::Neg, inner) => {
                p = (*inner).clone();
            }
            Expr::Bin(BinOp::Div, num, den)
                if prove_strictly_positive(&den) || prove_strictly_negative(&den) =>
            {
                let den_sq = simplify_expr(&(*den).clone().square());
                w = simplify_expr(&(w / den_sq));
                p = (*num).clone();
            }
            Expr::Bin(BinOp::Mul, a, b)
                if is_sum_node(&b)
                    && !is_sum_node(&a)
                    && (prove_strictly_positive(&a) || prove_strictly_negative(&a)) =>
            {
                let a_sq = simplify_expr(&(*a).clone().square());
                w = simplify_expr(&(w * a_sq));
                p = (*b).clone();
            }
            Expr::Bin(BinOp::Mul, a, b)
                if is_sum_node(&a)
                    && !is_sum_node(&b)
                    && (prove_strictly_positive(&b) || prove_strictly_negative(&b)) =>
            {
                let b_sq = simplify_expr(&(*b).clone().square());
                w = simplify_expr(&(w * b_sq));
                p = (*a).clone();
            }
            other => return (w, other),
        }
    }
}

/// Extract constant-coefficient linear occurrences of unconstrained coordinates from `e`,
/// recording any slot that appears nonlinearly or with a non-constant coefficient in
/// `non_linear`.
fn extract_const_linear_terms(
    e: &Expr,
    scale: f64,
    coeffs: &mut BTreeMap<usize, f64>,
    non_linear: &mut BTreeSet<usize>,
) {
    if !scale.is_finite() {
        for s in expr_slots(e) {
            non_linear.insert(s);
        }
        return;
    }
    match e {
        Expr::Const(_) => {}
        Expr::Slot(c) => {
            *coeffs.entry(*c).or_insert(0.0) += scale;
        }
        Expr::Un(UnOp::Neg, a) => extract_const_linear_terms(a, -scale, coeffs, non_linear),
        Expr::Bin(BinOp::Add, a, b) => {
            extract_const_linear_terms(a, scale, coeffs, non_linear);
            extract_const_linear_terms(b, scale, coeffs, non_linear);
        }
        Expr::Bin(BinOp::Sub, a, b) => {
            extract_const_linear_terms(a, scale, coeffs, non_linear);
            extract_const_linear_terms(b, -scale, coeffs, non_linear);
        }
        Expr::Bin(BinOp::Mul, a, b) => {
            if let Some(k) = a.as_const() {
                extract_const_linear_terms(b, scale * k, coeffs, non_linear);
            } else if let Some(k) = b.as_const() {
                extract_const_linear_terms(a, scale * k, coeffs, non_linear);
            } else {
                for s in expr_slots(e) {
                    non_linear.insert(s);
                }
            }
        }
        Expr::Bin(BinOp::Div, a, b) => {
            if let Some(k) = b.as_const()
                && k != 0.0
            {
                extract_const_linear_terms(a, scale / k, coeffs, non_linear);
            } else {
                for s in expr_slots(e) {
                    non_linear.insert(s);
                }
            }
        }
        _ => {
            for s in expr_slots(e) {
                non_linear.insert(s);
            }
        }
    }
}

/// One candidate linear-Gaussian likelihood row extracted from either a `LinearGaussian`
/// factor or a quadratic `Expression` summand (`-0.5 / sigma_i^2 * (r_i)^2`).
struct WoodburyLikRow {
    /// Constant linear coefficients `c -> X_{i, c}` in full unconstrained coordinates.
    coeffs: BTreeMap<usize, f64>,
    /// Observation variance expression `sigma_i^2(u)` in full unconstrained coordinates.
    obs_var_unc: Expr,
}

enum WoodburyLikSource {
    LinearGaussian(usize),
    /// Consumed `(factor_idx -> set of collect_additive term indices)` already accounted
    /// for by the Woodbury likelihood rows.
    ExpressionRows(BTreeMap<usize, BTreeSet<usize>>),
    /// Consumed `FactorKind::Normal` factor indices already accounted for by the Woodbury rows.
    NormalFactors(BTreeSet<usize>),
}

struct WoodburyCandidate {
    source: WoodburyLikSource,
    cand_coords: Vec<usize>,
    rows: Vec<WoodburyLikRow>,
}

/// Verify that `elim_coords` forms a strictly sound Woodbury linear-Gaussian block given
/// `cand`, returning either the built block or the subset of `elim_coords` that violated
/// diagonal Gaussianity / prior requirements (so callers can drop e.g. a non-Gaussian
/// intercept into `core_coords` and retry once).
fn try_verify_woodbury_candidate(
    graph: &FactorGraph,
    cand: &WoodburyCandidate,
    elim_coords: &[usize],
) -> Result<WoodburyLinearBlock, BTreeSet<usize>> {
    let dim = graph.dim();
    let n_obs = cand.rows.len();
    let p_dim = elim_coords.len();
    if n_obs == 0 || n_obs >= p_dim || p_dim > MAX_WOODBURY_P_DIM || p_dim >= dim {
        return Err(BTreeSet::new());
    }
    let elim_set: BTreeSet<usize> = elim_coords.iter().copied().collect();
    if elim_set.len() != p_dim {
        return Err(BTreeSet::new());
    }
    let core_coords: Vec<usize> = (0..dim).filter(|c| !elim_set.contains(c)).collect();
    let core_pos: BTreeMap<usize, usize> = core_coords
        .iter()
        .enumerate()
        .map(|(i, &c)| (c, i))
        .collect();
    let map_unc_to_core = |e: &Expr| -> Option<Expr> {
        let slots = expr_slots(e);
        if !slots.iter().all(|c| core_pos.contains_key(c)) {
            return None;
        }
        Some(e.map_slots(&|c| core_pos[&c]))
    };
    let unc_in_core = |tape: &LocalTape, node: u32| -> Option<Expr> {
        let u = tape_root_to_unc_expr(graph, tape, node)?;
        map_unc_to_core(&u)
    };

    // Every observation variance must be strictly positive and free of `elim_coords`.
    let mut obs_var_core = Vec::with_capacity(n_obs);
    for row in &cand.rows {
        let Some(ov) = map_unc_to_core(&row.obs_var_unc).map(|e| simplify_expr(&e)) else {
            return Err(BTreeSet::new());
        };
        if !prove_strictly_positive(&ov) {
            return Err(BTreeSet::new());
        }
        obs_var_core.push(ov);
    }

    let mut coord_to_local = BTreeMap::new();
    for (local, &c) in elim_coords.iter().enumerate() {
        coord_to_local.insert(c, local);
    }
    let w_index_slot = |s: usize| -> Option<usize> {
        let b = &graph.blocks()[graph.block_of_slot(s).0];
        if !matches!(b.ty, VarType::Continuous) {
            return None;
        }
        let local = s - b.con_offset;
        coord_to_local.get(&(b.unc_offset + local)).copied()
    };
    let is_w_slot = |s: usize| w_index_slot(s).is_some();
    let w_index_unc = |c: usize| -> Option<usize> { coord_to_local.get(&c).copied() };

    let mut prior_prec = vec![Expr::c(0.0); p_dim];
    let mut has_prior = vec![false; p_dim];
    let mut bad_coords: BTreeSet<usize> = BTreeSet::new();

    for (fj, other) in graph.factors().iter().enumerate() {
        let touching: Vec<usize> = other
            .scope
            .iter()
            .copied()
            .filter(|c| elim_set.contains(c))
            .collect();
        if touching.is_empty() {
            continue;
        }
        match &other.kind {
            FactorKind::LinearGaussian(_) => {
                if !matches!(cand.source, WoodburyLikSource::LinearGaussian(fi) if fi == fj) {
                    bad_coords.extend(touching);
                }
            }
            FactorKind::StdNormal if other.args.len() == 1 => {
                let mut tape = other.tape.clone();
                let Some(form) = tape.affine(other.args[0], &w_index_slot) else {
                    bad_coords.extend(touching);
                    continue;
                };
                if form.terms.len() != 1 {
                    bad_coords.extend(touching);
                    continue;
                }
                let (k, cnode) = form.terms[0];
                let Some(ce) = unc_in_core(&tape, cnode).map(|e| simplify_expr(&e)) else {
                    bad_coords.extend(touching);
                    continue;
                };
                if !(prove_strictly_positive(&ce) || prove_strictly_negative(&ce)) {
                    bad_coords.extend(touching);
                    continue;
                }
                prior_prec[k] = simplify_expr(&(prior_prec[k].clone() + ce.square()));
                has_prior[k] = true;
            }
            FactorKind::Normal if other.args.len() == 3 => {
                if matches!(&cand.source, WoodburyLikSource::NormalFactors(set) if set.contains(&fj))
                {
                    continue;
                }
                if other.tape.depends_on(other.args[2], &is_w_slot) {
                    bad_coords.extend(touching);
                    continue;
                }
                let mut tape = other.tape.clone();
                let (Some(fx), Some(fm)) = (
                    tape.affine(other.args[0], &w_index_slot),
                    tape.affine(other.args[1], &w_index_slot),
                ) else {
                    bad_coords.extend(touching);
                    continue;
                };
                let mut locals: Vec<usize> = fx
                    .terms
                    .iter()
                    .chain(fm.terms.iter())
                    .map(|&(k, _)| k)
                    .collect();
                locals.sort_unstable();
                locals.dedup();
                if locals.len() != 1 {
                    bad_coords.extend(touching);
                    continue;
                }
                let k = locals[0];
                let cx = fx
                    .terms
                    .iter()
                    .find(|&&(j, _)| j == k)
                    .map(|&(_, n)| unc_in_core(&tape, n));
                let cm = fm
                    .terms
                    .iter()
                    .find(|&&(j, _)| j == k)
                    .map(|&(_, n)| unc_in_core(&tape, n));
                let coeff = match (cx, cm) {
                    (Some(Some(a)), Some(Some(b))) => simplify_expr(&(a - b)),
                    (Some(Some(a)), None) => simplify_expr(&a),
                    (None, Some(Some(b))) => simplify_expr(&-b),
                    _ => {
                        bad_coords.extend(touching);
                        continue;
                    }
                };
                let Some(sig) = unc_in_core(&other.tape, other.args[2]).map(|e| simplify_expr(&e))
                else {
                    bad_coords.extend(touching);
                    continue;
                };
                if !(prove_strictly_positive(&coeff) || prove_strictly_negative(&coeff))
                    || !prove_strictly_positive(&sig)
                {
                    bad_coords.extend(touching);
                    continue;
                }
                prior_prec[k] = simplify_expr(&(prior_prec[k].clone() + (coeff / sig).square()));
                has_prior[k] = true;
            }
            FactorKind::Expression if other.args.len() == 1 => {
                let Some(e_u) = tape_root_to_unc_expr(graph, &other.tape, other.args[0]) else {
                    bad_coords.extend(touching);
                    continue;
                };
                let mut terms = Vec::new();
                if !collect_additive(&e_u, Expr::c(1.0), &mut terms) {
                    bad_coords.extend(touching);
                    continue;
                }
                let consumed_here = match &cand.source {
                    WoodburyLikSource::ExpressionRows(map) => map.get(&fj),
                    WoodburyLikSource::LinearGaussian(_) | WoodburyLikSource::NormalFactors(_) => {
                        None
                    }
                };
                for (ti, t) in terms.into_iter().enumerate() {
                    if consumed_here.is_some_and(|set| set.contains(&ti)) {
                        continue;
                    }
                    if t.is_sq {
                        let (w_s, payload) = peel_sq_scale(&t.weight, t.payload);
                        let w_slots = expr_slots(&w_s);
                        let p_slots = expr_slots(&payload);
                        let term_elim: Vec<usize> = w_slots
                            .iter()
                            .chain(p_slots.iter())
                            .copied()
                            .filter(|c| elim_set.contains(c))
                            .collect();
                        if term_elim.is_empty() {
                            continue;
                        }
                        if w_slots.iter().any(|c| elim_set.contains(c))
                            || !prove_strictly_negative(&w_s)
                        {
                            bad_coords.extend(term_elim);
                            continue;
                        }
                        let mut tape = LocalTape::new();
                        let root = tape.push_expr(&payload);
                        let Some(form) = tape.affine(root, &w_index_unc) else {
                            bad_coords.extend(term_elim);
                            continue;
                        };
                        if form.terms.len() != 1 {
                            bad_coords.extend(term_elim);
                            continue;
                        }
                        let (k, cnode) = form.terms[0];
                        let ce_unc = simplify_expr(&tape.to_expr(cnode));
                        let (Some(we_core), Some(ce_core)) =
                            (map_unc_to_core(&w_s), map_unc_to_core(&ce_unc))
                        else {
                            bad_coords.extend(term_elim);
                            continue;
                        };
                        let neg_two_w = simplify_expr(&(Expr::c(-2.0) * we_core));
                        if !prove_strictly_positive(&neg_two_w)
                            || !(prove_strictly_positive(&ce_core)
                                || prove_strictly_negative(&ce_core))
                        {
                            bad_coords.extend(term_elim);
                            continue;
                        }
                        let contrib = simplify_expr(&(neg_two_w * ce_core.square()));
                        prior_prec[k] = simplify_expr(&(prior_prec[k].clone() + contrib));
                        has_prior[k] = true;
                    } else {
                        let combined = t.weight * t.payload;
                        let c_slots = expr_slots(&combined);
                        let term_elim: Vec<usize> = c_slots
                            .iter()
                            .copied()
                            .filter(|c| elim_set.contains(c))
                            .collect();
                        if term_elim.is_empty() {
                            continue;
                        }
                        let mut tape = LocalTape::new();
                        let root = tape.push_expr(&combined);
                        if tape.affine(root, &w_index_unc).is_none() {
                            bad_coords.extend(term_elim);
                        }
                    }
                }
            }
            _ => {
                bad_coords.extend(touching);
            }
        }
    }

    for (k, &h) in has_prior.iter().enumerate() {
        if !h || !prove_strictly_positive(&prior_prec[k]) {
            bad_coords.insert(elim_coords[k]);
        }
    }
    if !bad_coords.is_empty() {
        return Err(bad_coords);
    }

    let mut design_x = vec![0.0_f64; n_obs * p_dim];
    for (i, row) in cand.rows.iter().enumerate() {
        for (k, &c) in elim_coords.iter().enumerate() {
            let v = row.coeffs.get(&c).copied().unwrap_or(0.0);
            if !v.is_finite() {
                return Err(BTreeSet::new());
            }
            design_x[i * p_dim + k] = v;
        }
    }
    let prior_var_exprs: Vec<CompiledScalarExpr> = prior_prec
        .into_iter()
        .map(|p| CompiledScalarExpr::from_expr(&simplify_expr(&(Expr::c(1.0) / p))))
        .collect();
    let all_same_obs_var = obs_var_core.windows(2).all(|w| w[0] == w[1]);
    let obs_var_exprs: Vec<CompiledScalarExpr> = if all_same_obs_var {
        vec![CompiledScalarExpr::from_expr(&obs_var_core[0])]
    } else {
        obs_var_core
            .iter()
            .map(CompiledScalarExpr::from_expr)
            .collect()
    };

    Ok(WoodburyLinearBlock {
        elim_coords: elim_coords.to_vec(),
        core_coords,
        n_obs,
        p_dim,
        design_x,
        prior_var_exprs,
        obs_var_exprs,
        requires_affine_peel: false,
    })
}

fn finalize_woodbury_candidate(
    graph: &FactorGraph,
    cand: &WoodburyCandidate,
    used_coords: &mut BTreeSet<usize>,
    out: &mut Vec<WoodburyLinearBlock>,
) {
    let mut elim: Vec<usize> = cand
        .cand_coords
        .iter()
        .copied()
        .filter(|c| !used_coords.contains(c))
        .collect();
    // Allow at most one retry dropping non-Gaussian / prior-less coordinates (e.g. a Cauchy
    // intercept `alpha`) into `core_coords` while keeping the Gaussian regression vector `beta`.
    for attempt in 0..2 {
        if cand.rows.is_empty() || cand.rows.len() >= elim.len() || elim.len() > MAX_WOODBURY_P_DIM
        {
            if attempt == 0 && elim.len() > MAX_WOODBURY_P_DIM {
                // Only proceed if a single-pass check can filter down below MAX_WOODBURY_P_DIM;
                // otherwise bail out.
                return;
            }
            return;
        }
        match try_verify_woodbury_candidate(graph, cand, &elim) {
            Ok(block) => {
                used_coords.extend(block.elim_coords.iter().copied());
                out.push(block);
                return;
            }
            Err(bad) if attempt == 0 && !bad.is_empty() => {
                let prev_len = elim.len();
                elim.retain(|c| !bad.contains(c));
                if elim.len() == prev_len {
                    return;
                }
            }
            Err(_) => return,
        }
    }
}

pub(super) struct ExtractedExprRow {
    pub(super) factor_idx: usize,
    pub(super) term_idx: usize,
    pub(super) obs_var_unc: Expr,
    pub(super) coeffs: BTreeMap<usize, f64>,
    pub(super) forbidden: BTreeSet<usize>,
}

/// Pass 3 helper: scan row-by-row `FactorKind::Normal(y_i, alpha + X_i beta, sigma)`
/// factors for qualifying Woodbury likelihood rows.
///
/// Stops scanning as soon as the count of **qualifying** rows reaches `max_rows`
/// (`min(dim - used_coords.len(), MAX_WOODBURY_P_DIM)`), because a valid Woodbury
/// block requires strictly fewer rows than candidate coordinates (`rows.len() < cand_coords.len()`)
/// and `cand_coords.len() <= MAX_WOODBURY_P_DIM`. Only rows that pass the full
/// qualification predicate count toward `max_rows`, so non-qualifying `Normal` factors
/// can never prematurely suppress a valid block.
///
/// Returns `(rows, factors_scanned)` where `rows` is cleared when early-stopped.
pub(super) fn scan_woodbury_normal_rows(
    graph: &FactorGraph,
    used_coords: &BTreeSet<usize>,
    max_rows: usize,
) -> (Vec<ExtractedExprRow>, usize) {
    let mut normal_rows: Vec<ExtractedExprRow> = Vec::new();
    if max_rows == 0 {
        return (normal_rows, 0);
    }
    let mut factors_scanned = 0_usize;
    for (fi, f) in graph.factors().iter().enumerate() {
        factors_scanned += 1;
        if !matches!(f.kind, FactorKind::Normal) || f.args.len() != 3 || f.scope.len() < 2 {
            continue;
        }
        // Check `x - mu` BEFORE lowering/simplifying `sigma` so heteroscedastic/scan
        // observations with constant `x` and `mu` (e.g. `y[t] ~ normal(0, exp(0.5 * h[t]))`)
        // skip immediately instead of expanding deep `sigma` tapes.
        let (Some(x_u), Some(mu_u)) = (
            tape_root_to_unc_expr(graph, &f.tape, f.args[0]),
            tape_root_to_unc_expr(graph, &f.tape, f.args[1]),
        ) else {
            continue;
        };
        let payload = x_u - mu_u;
        let mut forbidden: BTreeSet<usize> = BTreeSet::new();
        let mut coeffs = BTreeMap::new();
        extract_const_linear_terms(&payload, 1.0, &mut coeffs, &mut forbidden);
        coeffs.retain(|&c, v| {
            !forbidden.contains(&c)
                && !used_coords.contains(&c)
                && matches!(
                    graph.blocks()[graph.block_of_coord(c).0].ty,
                    VarType::Continuous
                )
                && v.is_finite()
                && *v != 0.0
        });
        if coeffs.len() < 2 {
            continue;
        }
        let Some(sig_u) =
            tape_root_to_unc_expr(graph, &f.tape, f.args[2]).map(|e| simplify_expr(&e))
        else {
            continue;
        };
        if !prove_strictly_positive(&sig_u) {
            continue;
        }
        let obs_var_unc = simplify_expr(&sig_u.square());
        forbidden.extend(expr_slots(&obs_var_unc));
        coeffs.retain(|&c, _| !forbidden.contains(&c));
        if coeffs.len() >= 2 {
            normal_rows.push(ExtractedExprRow {
                factor_idx: fi,
                term_idx: 0,
                obs_var_unc,
                coeffs,
                forbidden,
            });
            if normal_rows.len() >= max_rows {
                normal_rows.clear();
                break;
            }
        }
    }
    (normal_rows, factors_scanned)
}

pub(super) fn extract_woodbury_blocks(graph: &FactorGraph) -> Vec<WoodburyLinearBlock> {
    let dim = graph.dim();
    let mut used_coords: BTreeSet<usize> = BTreeSet::new();
    let mut out = Vec::new();

    // Pass 1: native `FactorKind::LinearGaussian` likelihoods.
    for (fi, f) in graph.factors().iter().enumerate() {
        let FactorKind::LinearGaussian(lg) = &f.kind else {
            continue;
        };
        if lg.n == 0
            || lg.n >= lg.p
            || lg.p > MAX_WOODBURY_P_DIM
            || !matches!(lg.noise, crate::graph::NoiseKind::SharedSigma)
            || lg.design.len() != lg.n * lg.p
            || lg.design.iter().any(|x| !x.is_finite())
            || f.args.len() != lg.n_args()
        {
            continue;
        }
        let mut cand_coords = Vec::with_capacity(lg.p);
        let mut elim_set = BTreeSet::new();
        let mut ok_args = true;
        for &arg in &f.args[..lg.p] {
            let Some(Expr::Slot(c)) =
                tape_root_to_unc_expr(graph, &f.tape, arg).map(|e| simplify_expr(&e))
            else {
                ok_args = false;
                break;
            };
            let blk = &graph.blocks()[graph.block_of_coord(c).0];
            if !matches!(blk.ty, VarType::Continuous)
                || used_coords.contains(&c)
                || !elim_set.insert(c)
            {
                ok_args = false;
                break;
            }
            cand_coords.push(c);
        }
        if !ok_args || cand_coords.len() >= dim {
            continue;
        }
        let noise_start = lg.p
            + match lg.offset {
                crate::graph::OffsetKind::None => 0,
                crate::graph::OffsetKind::Scalar => 1,
                crate::graph::OffsetKind::PerRow => lg.n,
            };
        // Offsets and noise must be free of `cand_coords`.
        let mut offset_ok = true;
        for &a in &f.args[lg.p..noise_start] {
            let Some(u) = tape_root_to_unc_expr(graph, &f.tape, a) else {
                offset_ok = false;
                break;
            };
            if expr_slots(&u).iter().any(|c| elim_set.contains(c)) {
                offset_ok = false;
                break;
            }
        }
        if !offset_ok {
            continue;
        }
        let Some(sigma_unc) =
            tape_root_to_unc_expr(graph, &f.tape, f.args[noise_start]).map(|e| simplify_expr(&e))
        else {
            continue;
        };
        if expr_slots(&sigma_unc).iter().any(|c| elim_set.contains(c))
            || !prove_strictly_positive(&sigma_unc)
        {
            continue;
        }
        let obs_var_unc = simplify_expr(&sigma_unc.square());
        let mut rows = Vec::with_capacity(lg.n);
        for i in 0..lg.n {
            let mut coeffs = BTreeMap::new();
            for (k, &c) in cand_coords.iter().enumerate() {
                let v = lg.design[i * lg.p + k];
                if v != 0.0 {
                    coeffs.insert(c, v);
                }
            }
            rows.push(WoodburyLikRow {
                coeffs,
                obs_var_unc: obs_var_unc.clone(),
            });
        }
        let cand = WoodburyCandidate {
            source: WoodburyLikSource::LinearGaussian(fi),
            cand_coords,
            rows,
        };
        finalize_woodbury_candidate(graph, &cand, &mut used_coords, &mut out);
    }

    // Pass 2: hand-written `FactorKind::Expression` Gaussian quadratic likelihoods
    // (e.g. `-0.5 * dot_self(y - (alpha + X * beta)) * exp(-2.0 * log_sigma)` or
    // `-0.5 * dot_self((y - X * beta) / sigma)`), both single-factor (`dot_self`) and
    // multi-factor (`for (i in 1:N) target += -0.5 * square(...)`).
    let mut single_row_pool: Vec<ExtractedExprRow> = Vec::new();
    for (fi, f) in graph.factors().iter().enumerate() {
        if !matches!(f.kind, FactorKind::Expression)
            || f.args.len() != 1
            || f.scope.len() < 2
            || !tape_may_contain_square(&f.tape)
        {
            continue;
        }
        let Some(e_u) = tape_root_to_unc_expr(graph, &f.tape, f.args[0]) else {
            continue;
        };
        let mut terms = Vec::new();
        if !collect_additive(&e_u, Expr::c(1.0), &mut terms) {
            continue;
        }
        let mut factor_rows: Vec<ExtractedExprRow> = Vec::new();
        for (ti, t) in terms.into_iter().enumerate() {
            if !t.is_sq {
                continue;
            }
            let (w_s, payload) = peel_sq_scale(&t.weight, t.payload);
            if !prove_strictly_negative(&w_s) {
                continue;
            }
            let inv_var = simplify_expr(&(Expr::c(-2.0) * w_s));
            if !prove_strictly_positive(&inv_var) {
                continue;
            }
            let obs_var_unc = simplify_expr(&(Expr::c(1.0) / inv_var));
            let mut forbidden: BTreeSet<usize> = expr_slots(&obs_var_unc).into_iter().collect();
            let mut coeffs = BTreeMap::new();
            extract_const_linear_terms(&payload, 1.0, &mut coeffs, &mut forbidden);
            coeffs.retain(|&c, v| {
                !forbidden.contains(&c)
                    && !used_coords.contains(&c)
                    && matches!(
                        graph.blocks()[graph.block_of_coord(c).0].ty,
                        VarType::Continuous
                    )
                    && v.is_finite()
                    && *v != 0.0
            });
            if coeffs.len() >= 2 {
                factor_rows.push(ExtractedExprRow {
                    factor_idx: fi,
                    term_idx: ti,
                    obs_var_unc,
                    coeffs,
                    forbidden,
                });
            }
        }
        if factor_rows.is_empty() {
            continue;
        }
        if factor_rows.len() == 1 {
            single_row_pool.push(factor_rows.pop().expect("len == 1"));
            continue;
        }
        let mut all_forbidden = BTreeSet::new();
        let mut cand_set = BTreeSet::new();
        let mut consumed = BTreeMap::<usize, BTreeSet<usize>>::new();
        let mut rows = Vec::with_capacity(factor_rows.len());
        for r in factor_rows {
            all_forbidden.extend(r.forbidden);
            cand_set.extend(r.coeffs.keys().copied());
            consumed.entry(r.factor_idx).or_default().insert(r.term_idx);
            rows.push(WoodburyLikRow {
                coeffs: r.coeffs,
                obs_var_unc: r.obs_var_unc,
            });
        }
        let cand_coords: Vec<usize> = cand_set
            .into_iter()
            .filter(|c| !all_forbidden.contains(c) && !used_coords.contains(c))
            .collect();
        let cand = WoodburyCandidate {
            source: WoodburyLikSource::ExpressionRows(consumed),
            cand_coords,
            rows,
        };
        finalize_woodbury_candidate(graph, &cand, &mut used_coords, &mut out);
    }

    // Group row-by-row `for (i in 1:N) target += -0.5 * square(...)` expression factors
    // sharing the same candidate regression coordinates.
    if !single_row_pool.is_empty() {
        let mut all_forbidden = BTreeSet::new();
        let mut cand_set = BTreeSet::new();
        let mut consumed = BTreeMap::<usize, BTreeSet<usize>>::new();
        let mut rows = Vec::with_capacity(single_row_pool.len());
        for r in single_row_pool {
            all_forbidden.extend(r.forbidden);
            cand_set.extend(r.coeffs.keys().copied());
            consumed.entry(r.factor_idx).or_default().insert(r.term_idx);
            rows.push(WoodburyLikRow {
                coeffs: r.coeffs,
                obs_var_unc: r.obs_var_unc,
            });
        }
        let cand_coords: Vec<usize> = cand_set
            .into_iter()
            .filter(|c| !all_forbidden.contains(c) && !used_coords.contains(c))
            .collect();
        if rows.len() < cand_coords.len() && cand_coords.len() <= MAX_WOODBURY_P_DIM {
            let cand = WoodburyCandidate {
                source: WoodburyLikSource::ExpressionRows(consumed),
                cand_coords,
                rows,
            };
            finalize_woodbury_candidate(graph, &cand, &mut used_coords, &mut out);
        }
    }

    // Pass 3: row-by-row `FactorKind::Normal(y_i, alpha + X_i beta, sigma)` likelihoods
    // (common in native `.num` plated linear regressions like `friends_horseshoe_sparse`).
    let max_normal_rows = dim
        .saturating_sub(used_coords.len())
        .min(MAX_WOODBURY_P_DIM);
    let (normal_rows, _factors_scanned) =
        scan_woodbury_normal_rows(graph, &used_coords, max_normal_rows);
    if !normal_rows.is_empty() {
        let mut all_forbidden = BTreeSet::new();
        let mut cand_set = BTreeSet::new();
        let mut consumed = BTreeSet::new();
        let mut rows = Vec::with_capacity(normal_rows.len());
        for r in normal_rows {
            all_forbidden.extend(r.forbidden);
            cand_set.extend(r.coeffs.keys().copied());
            consumed.insert(r.factor_idx);
            rows.push(WoodburyLikRow {
                coeffs: r.coeffs,
                obs_var_unc: r.obs_var_unc,
            });
        }
        let cand_coords: Vec<usize> = cand_set
            .into_iter()
            .filter(|c| !all_forbidden.contains(c) && !used_coords.contains(c))
            .collect();
        if rows.len() < cand_coords.len() && cand_coords.len() <= MAX_WOODBURY_P_DIM {
            let cand = WoodburyCandidate {
                source: WoodburyLikSource::NormalFactors(consumed),
                cand_coords,
                rows,
            };
            finalize_woodbury_candidate(graph, &cand, &mut used_coords, &mut out);
        }
    }

    out
}

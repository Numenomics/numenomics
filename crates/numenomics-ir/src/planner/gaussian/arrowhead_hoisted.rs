//! Fast Path B: Pre-Hoisted Block-Arrowhead Schur (`J` blocks `b_j <= 8` + `H <= 16` hubs).

use numenomics_core::rng::Substream;
use numenomics_core::special::HALF_LN_2PI;

use crate::error::{IrError, IrResult};
use crate::graph::SlotSource;
use crate::linalg;
use crate::scalar::Real;

use super::hoist::{
    FastEval, FastScratch, FastSlotGrads, GroupHeader, GroupMat, GroupPrecEval, GroupPrecF64,
    HoistedForm, MAX_ARROWHEAD_BLOCK, MAX_ARROWHEAD_HUB, MAX_FAST_PATH_BYTES, MAX_GROUP_OFFSETS,
    find_components_excluding, with_fast_scratch,
};

// ---------------------------------------------------------------------------------------
// Fast Path B: Pre-Hoisted Block-Arrowhead Schur (`J` blocks `b_j <= 8` + `H <= 16` hubs)
// ---------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct FlatBlockGroup {
    group_idx: usize,
    g_bb_off: usize,
    c_bh_off: usize,
    b_lin_off: usize,
    has_g: bool,
    has_c: bool,
    has_b: bool,
}

#[derive(Clone, Copy, Debug)]
struct FlatBlock {
    coord_off: usize,
    b_dim: usize,
    bg_start: usize,
    bg_end: usize,
}

#[derive(Clone, Debug)]
struct ArrowheadHubGroup {
    group_idx: usize,
    /// `H x H` row-major block `G_{g, H}`.
    g_hh: Vec<f64>,
    /// `(1 + m_g) x H` row-major linear basis `B_{g, H}` (empty if identically zero).
    b_lin: Vec<f64>,
}

#[derive(Clone, Debug)]
pub(super) struct BlockArrowhead {
    dim: usize,
    headers: Vec<GroupHeader>,
    blocks: Vec<FlatBlock>,
    bg_entries: Vec<FlatBlockGroup>,
    block_coords_flat: Vec<usize>,
    g_bb_flat: Vec<f64>,
    c_bh_flat: Vec<f64>,
    b_lin_flat: Vec<f64>,
    /// Original eliminated-coordinate indices belonging to the hub (`H <= 16`).
    hub_coords: Vec<usize>,
    hub_groups: Vec<ArrowheadHubGroup>,
    /// True when every leaf block has `b_dim == 2` and `hub_coords.len() == 2`
    /// (register-unrolled varying-intercept+slope hot path).
    all_b2_h2: bool,
}

#[allow(clippy::too_many_lines)]
pub(super) fn try_build_block_arrowhead(form: &HoistedForm) -> Option<BlockArrowhead> {
    let d = form.dim;
    if d < 2 {
        return None;
    }
    // Build undirected adjacency graph of combined sparsity pattern in O(nnz) across all groups.
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); d];
    let mut coord_groups: Vec<Vec<usize>> = vec![Vec::new(); d];
    for (gi, g) in form.groups.iter().enumerate() {
        match &g.mat {
            GroupMat::Diagonal(diag) => {
                for &(i, _) in diag {
                    coord_groups[i].push(gi);
                }
            }
            GroupMat::Sparse { diag, lower } => {
                for &(i, _) in diag {
                    coord_groups[i].push(gi);
                }
                for &(i, j, _) in lower {
                    adj[i].push(j);
                    adj[j].push(i);
                    coord_groups[i].push(gi);
                    coord_groups[j].push(gi);
                }
            }
            GroupMat::Dense(gram) => {
                for i in 0..d {
                    let mut touched = gram[i * d + i] != 0.0;
                    for j in 0..i {
                        if gram[i * d + j] != 0.0 || gram[j * d + i] != 0.0 {
                            adj[i].push(j);
                            adj[j].push(i);
                            touched = true;
                            coord_groups[j].push(gi);
                        }
                    }
                    if touched {
                        coord_groups[i].push(gi);
                    }
                }
            }
        }
        if !g.lin_basis.is_empty() {
            let n_u = g.header.n_u();
            for k in 0..d {
                if (0..n_u).any(|t| g.lin_basis[t * d + k] != 0.0) {
                    coord_groups[k].push(gi);
                }
            }
        }
    }
    for nbrs in &mut adj {
        nbrs.sort_unstable();
        nbrs.dedup();
    }
    for gs in &mut coord_groups {
        gs.sort_unstable();
        gs.dedup();
    }

    let mut is_hub = vec![false; d];
    let mut hub_coords = Vec::new();
    for i in 0..d {
        if adj[i].len() > MAX_ARROWHEAD_BLOCK {
            is_hub[i] = true;
            hub_coords.push(i);
        }
    }
    if hub_coords.len() > MAX_ARROWHEAD_HUB {
        return None;
    }

    // Greedily peel remaining hub vertices (degree >= 3 in a large component) for small-J models.
    loop {
        let comps = find_components_excluding(&adj, &is_hub);
        let Some(big) = comps.iter().find(|c| c.len() > MAX_ARROWHEAD_BLOCK) else {
            break;
        };
        if hub_coords.len() >= MAX_ARROWHEAD_HUB {
            return None;
        }
        // Pick the vertex in `big` with maximum degree within `big`.
        let mut best_v = None;
        let mut best_deg = 2usize; // must have degree >= 3 to be a hub
        for &u in big {
            let deg = adj[u].iter().filter(|&&v| !is_hub[v]).count();
            if deg > best_deg {
                best_deg = deg;
                best_v = Some(u);
            }
        }
        let v = best_v?;
        is_hub[v] = true;
        hub_coords.push(v);
    }

    hub_coords.sort_unstable();
    let h_dim = hub_coords.len();
    // Ensure hubs are genuinely a minority of coordinates (so dense bipartite graphs like pilots
    // go to Fast Path C Multi-Group rather than peeling half the graph into a hub).
    if h_dim > 0 && h_dim * 3 > d {
        return None;
    }
    let comps = find_components_excluding(&adj, &is_hub);
    if comps.len() < 2 {
        return None;
    }
    if comps.iter().any(|c| c.len() > MAX_ARROWHEAD_BLOCK) {
        return None;
    }

    let headers: Vec<GroupHeader> = form.groups.iter().map(|g| g.header.clone()).collect();
    let mut blocks = Vec::with_capacity(comps.len());
    let mut bg_entries = Vec::new();
    let mut block_coords_flat = Vec::with_capacity(d);
    let mut g_bb_flat = Vec::new();
    let mut c_bh_flat = Vec::new();
    let mut b_lin_flat = Vec::new();
    let mut cand_groups: Vec<usize> = Vec::new();

    for comp in comps {
        let b_dim = comp.len();
        let coord_off = block_coords_flat.len();
        block_coords_flat.extend_from_slice(&comp);
        let bg_start = bg_entries.len();
        cand_groups.clear();
        for &c in &comp {
            cand_groups.extend_from_slice(&coord_groups[c]);
        }
        cand_groups.sort_unstable();
        cand_groups.dedup();
        for &gi in &cand_groups {
            let g = &form.groups[gi];
            let n_u = g.header.n_u();
            let mut has_g = false;
            for r in 0..b_dim {
                let cr = comp[r];
                for c in 0..b_dim {
                    if g.mat.get(d, cr, comp[c]) != 0.0 {
                        has_g = true;
                        break;
                    }
                }
                if has_g {
                    break;
                }
            }
            let mut has_c = false;
            if h_dim > 0 {
                for r in 0..b_dim {
                    let cr = comp[r];
                    for h in 0..h_dim {
                        if g.mat.get(d, cr, hub_coords[h]) != 0.0 {
                            has_c = true;
                            break;
                        }
                    }
                    if has_c {
                        break;
                    }
                }
            }
            let mut has_b = false;
            if !g.lin_basis.is_empty() {
                for t in 0..n_u {
                    for r in 0..b_dim {
                        if g.lin_get(d, t, comp[r]) != 0.0 {
                            has_b = true;
                            break;
                        }
                    }
                    if has_b {
                        break;
                    }
                }
            }
            if has_g || has_c || has_b {
                let g_bb_off = g_bb_flat.len();
                if has_g {
                    for r in 0..b_dim {
                        let cr = comp[r];
                        for c in 0..b_dim {
                            g_bb_flat.push(g.mat.get(d, cr, comp[c]));
                        }
                    }
                }
                let c_bh_off = c_bh_flat.len();
                if has_c {
                    for r in 0..b_dim {
                        let cr = comp[r];
                        for h in 0..h_dim {
                            c_bh_flat.push(g.mat.get(d, cr, hub_coords[h]));
                        }
                    }
                }
                let b_lin_off = b_lin_flat.len();
                if has_b {
                    for t in 0..n_u {
                        for r in 0..b_dim {
                            b_lin_flat.push(g.lin_get(d, t, comp[r]));
                        }
                    }
                }
                bg_entries.push(FlatBlockGroup {
                    group_idx: gi,
                    g_bb_off,
                    c_bh_off,
                    b_lin_off,
                    has_g,
                    has_c,
                    has_b,
                });
            }
        }
        let bg_end = bg_entries.len();
        blocks.push(FlatBlock {
            coord_off,
            b_dim,
            bg_start,
            bg_end,
        });
    }

    let mut hub_groups = Vec::new();
    if h_dim > 0 {
        cand_groups.clear();
        for &hc in &hub_coords {
            cand_groups.extend_from_slice(&coord_groups[hc]);
        }
        cand_groups.sort_unstable();
        cand_groups.dedup();
        for &gi in &cand_groups {
            let g = &form.groups[gi];
            let n_u = g.header.n_u();
            let mut g_hh = vec![0.0; h_dim * h_dim];
            let mut has_g = false;
            for r in 0..h_dim {
                let cr = hub_coords[r];
                for c in 0..h_dim {
                    let v = g.mat.get(d, cr, hub_coords[c]);
                    if v != 0.0 {
                        g_hh[r * h_dim + c] = v;
                        has_g = true;
                    }
                }
            }
            let mut b_lin = Vec::new();
            let mut has_b = false;
            if !g.lin_basis.is_empty() {
                b_lin.resize(n_u * h_dim, 0.0);
                for t in 0..n_u {
                    for r in 0..h_dim {
                        let v = g.lin_get(d, t, hub_coords[r]);
                        if v != 0.0 {
                            b_lin[t * h_dim + r] = v;
                            has_b = true;
                        }
                    }
                }
                if !has_b {
                    b_lin.clear();
                }
            }
            if has_g || has_b {
                hub_groups.push(ArrowheadHubGroup {
                    group_idx: gi,
                    g_hh,
                    b_lin,
                });
            }
        }
    }

    let flat_bytes = (g_bb_flat.len() + c_bh_flat.len() + b_lin_flat.len()) * size_of::<f64>();
    if flat_bytes > MAX_FAST_PATH_BYTES {
        return None;
    }

    let all_b2_h2 = h_dim == 2 && blocks.iter().all(|b| b.b_dim == 2);
    Some(BlockArrowhead {
        dim: d,
        headers,
        blocks,
        bg_entries,
        block_coords_flat,
        g_bb_flat,
        c_bh_flat,
        b_lin_flat,
        hub_coords,
        hub_groups,
        all_b2_h2,
    })
}

/// Tiny inline lower Cholesky (`n <= 16`) on a caller-provided buffer (zero heap alloc).
#[inline]
fn small_cholesky_f64(a: &mut [f64], n: usize) -> IrResult<()> {
    if n == 1 {
        let d0 = a[0];
        if !(d0 > 0.0) || !d0.is_finite() {
            return Err(IrError::NotPositiveDefinite(format!(
                "block pivot 0 = {d0}"
            )));
        }
        a[0] = d0.sqrt();
        return Ok(());
    }
    if n == 2 {
        let d0 = a[0];
        if !(d0 > 0.0) || !d0.is_finite() {
            return Err(IrError::NotPositiveDefinite(format!(
                "block pivot 0 = {d0}"
            )));
        }
        let l00 = d0.sqrt();
        let l10 = a[2] / l00;
        let d1 = a[3] - l10 * l10;
        if !(d1 > 0.0) || !d1.is_finite() {
            return Err(IrError::NotPositiveDefinite(format!(
                "block pivot 1 = {d1}"
            )));
        }
        a[0] = l00;
        a[1] = 0.0;
        a[2] = l10;
        a[3] = d1.sqrt();
        return Ok(());
    }
    linalg::cholesky_f64(a, n)
}

/// Inline lower-triangular solve `L x = b` specialized for `n = 1, 2`.
#[inline]
fn small_solve_lower(l: &[f64], n: usize, b: &mut [f64]) {
    if n == 1 {
        b[0] /= l[0];
        return;
    }
    if n == 2 {
        let x0 = b[0] / l[0];
        b[0] = x0;
        b[1] = (b[1] - l[2] * x0) / l[3];
        return;
    }
    linalg::solve_lower(l, n, b);
}

/// Inline upper-triangular transpose solve `L^T x = b` specialized for `n = 1, 2`.
#[inline]
fn small_solve_upper_t(l: &[f64], n: usize, b: &mut [f64]) {
    if n == 1 {
        b[0] /= l[0];
        return;
    }
    if n == 2 {
        let x1 = b[1] / l[3];
        b[1] = x1;
        b[0] = (b[0] - l[2] * x1) / l[0];
        return;
    }
    linalg::solve_upper_t(l, n, b);
}

/// Tiny symmetric inverse `A^{-1} = L^{-T} L^{-1}` for `n <= 16` on caller buffers.
#[inline]
fn small_chol_inv_sym(l: &[f64], n: usize, out: &mut [f64]) {
    if n == 1 {
        let inv = 1.0 / l[0];
        out[0] = inv * inv;
        return;
    }
    if n == 2 {
        let inv00 = 1.0 / l[0];
        let inv11 = 1.0 / l[3];
        let inv10 = -l[2] * inv00 * inv11;
        out[0] = inv00 * inv00 + inv10 * inv10;
        out[1] = inv10 * inv11;
        out[2] = out[1];
        out[3] = inv11 * inv11;
        return;
    }
    let mut li = [0.0_f64; MAX_ARROWHEAD_HUB * MAX_ARROWHEAD_HUB];
    for j in 0..n {
        li[j * n + j] = 1.0 / l[j * n + j];
        for i in (j + 1)..n {
            let mut s = 0.0;
            for k in j..i {
                s += l[i * n + k] * li[j * n + k];
            }
            li[j * n + i] = -s / l[i * n + i];
        }
    }
    for i in 0..n {
        for j in 0..=i {
            let mut s = 0.0;
            for k in i..n {
                s += li[i * n + k] * li[j * n + k];
            }
            out[i * n + j] = s;
            out[j * n + i] = s;
        }
    }
}

impl BlockArrowhead {
    pub(super) fn eval_generic<T: Real>(&self, src: &dyn SlotSource<T>) -> IrResult<FastEval<T>> {
        let k_groups = self.headers.len();
        let mut taus = Vec::with_capacity(k_groups);
        let mut coefs: Vec<Vec<T>> = Vec::with_capacity(k_groups);
        let mut c = T::cst(0.0);
        for hdr in &self.headers {
            let (tau, ln_norm) = match hdr.prec.eval(src)? {
                GroupPrecEval::Valid { tau, ln_norm } => (tau, ln_norm),
                GroupPrecEval::OverflowOrUnderflow => return Ok(FastEval::Fallback),
                GroupPrecEval::Invalid => return Ok(FastEval::Ok(T::cst(f64::NEG_INFINITY))),
            };
            let u = hdr.eval_u(src)?;
            let Some(rest) = hdr.eval_rest_checked(&tau, &u) else {
                return Ok(FastEval::Fallback);
            };
            c = c + ln_norm + T::cst(hdr.const_alpha) - (tau.clone() * rest).scale(0.5);
            let cu: Vec<T> = u.iter().map(|ut| tau.clone() * ut.clone()).collect();
            taus.push(tau);
            coefs.push(cu);
        }
        if !c.value().is_finite() {
            return Ok(FastEval::Ok(c));
        }

        let h_dim = self.hub_coords.len();
        let mut s_mat = vec![T::cst(0.0); h_dim * h_dim];
        let mut r_vec = vec![T::cst(0.0); h_dim];
        if h_dim > 0 {
            for hg in &self.hub_groups {
                let tau = &taus[hg.group_idx];
                let cu = &coefs[hg.group_idx];
                for i in 0..(h_dim * h_dim) {
                    let v = hg.g_hh[i];
                    if v != 0.0 {
                        s_mat[i] = s_mat[i].clone() + tau.scale(v);
                    }
                }
                if !hg.b_lin.is_empty() {
                    for (t, ct) in cu.iter().enumerate() {
                        for h in 0..h_dim {
                            let v = hg.b_lin[t * h_dim + h];
                            if v != 0.0 {
                                r_vec[h] = r_vec[h].clone() + ct.scale(v);
                            }
                        }
                    }
                }
            }
        }

        let mut quad = T::cst(0.0);
        let mut log_det = T::cst(0.0);

        for blk in &self.blocks {
            let b_dim = blk.b_dim;
            let bb = b_dim * b_dim;
            let bh = b_dim * h_dim;
            let mut p_j = vec![T::cst(0.0); bb];
            let mut b_j = vec![T::cst(0.0); b_dim];
            let mut c_j = vec![T::cst(0.0); bh];
            let mut has_c = false;
            for bg in &self.bg_entries[blk.bg_start..blk.bg_end] {
                let tau = &taus[bg.group_idx];
                let cu = &coefs[bg.group_idx];
                if bg.has_g {
                    let g_bb = &self.g_bb_flat[bg.g_bb_off..bg.g_bb_off + bb];
                    for i in 0..bb {
                        let v = g_bb[i];
                        if v != 0.0 {
                            p_j[i] = p_j[i].clone() + tau.scale(v);
                        }
                    }
                }
                if bg.has_c {
                    has_c = true;
                    let c_bh = &self.c_bh_flat[bg.c_bh_off..bg.c_bh_off + bh];
                    for i in 0..bh {
                        let v = c_bh[i];
                        if v != 0.0 {
                            c_j[i] = c_j[i].clone() + tau.scale(v);
                        }
                    }
                }
                if bg.has_b {
                    let b_lin = &self.b_lin_flat[bg.b_lin_off..];
                    for (t, ct) in cu.iter().enumerate() {
                        for r in 0..b_dim {
                            let v = b_lin[t * b_dim + r];
                            if v != 0.0 {
                                b_j[r] = b_j[r].clone() + ct.scale(v);
                            }
                        }
                    }
                }
            }
            T::cholesky(&mut p_j, b_dim)?;
            log_det = log_det + linalg::chol_log_det(&p_j, b_dim);
            linalg::solve_lower(&p_j, b_dim, &mut b_j);
            for r in 0..b_dim {
                quad = quad + b_j[r].sq();
            }
            if h_dim > 0 && has_c {
                // Solve L_j U_j = C_j column by column.
                let mut u_cols: Vec<Vec<T>> = Vec::with_capacity(h_dim);
                for h in 0..h_dim {
                    let mut col: Vec<T> = (0..b_dim).map(|r| c_j[r * h_dim + h].clone()).collect();
                    linalg::solve_lower(&p_j, b_dim, &mut col);
                    // r_vec[h] -= col . b_j
                    let mut dot_y = T::cst(0.0);
                    for r in 0..b_dim {
                        dot_y = dot_y + col[r].clone() * b_j[r].clone();
                    }
                    r_vec[h] = r_vec[h].clone() - dot_y;
                    u_cols.push(col);
                }
                for h1 in 0..h_dim {
                    for h2 in 0..=h1 {
                        let mut dot = T::cst(0.0);
                        for r in 0..b_dim {
                            dot = dot + u_cols[h1][r].clone() * u_cols[h2][r].clone();
                        }
                        s_mat[h1 * h_dim + h2] = s_mat[h1 * h_dim + h2].clone() - dot.clone();
                        if h1 != h2 {
                            s_mat[h2 * h_dim + h1] = s_mat[h2 * h_dim + h1].clone() - dot;
                        }
                    }
                }
            }
        }

        if h_dim > 0 {
            T::cholesky(&mut s_mat, h_dim)?;
            log_det = log_det + linalg::chol_log_det(&s_mat, h_dim);
            linalg::solve_lower(&s_mat, h_dim, &mut r_vec);
            for h in 0..h_dim {
                quad = quad + r_vec[h].sq();
            }
        }

        #[allow(clippy::cast_precision_loss)]
        let df = self.dim as f64;
        Ok(FastEval::Ok(
            c + quad.scale(0.5) + T::cst(df * HALF_LN_2PI) - log_det.scale(0.5),
        ))
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn eval_val_grad(
        &self,
        src: &dyn SlotSource<f64>,
    ) -> IrResult<FastEval<(f64, FastSlotGrads)>> {
        with_fast_scratch(|scratch| self.eval_val_grad_with_scratch(src, scratch))
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn eval_val_grad_with_scratch(
        &self,
        src: &dyn SlotSource<f64>,
        scratch: &mut FastScratch,
    ) -> IrResult<FastEval<(f64, FastSlotGrads)>> {
        let k_groups = self.headers.len();
        scratch.taus.clear();
        scratch.raws.clear();
        scratch.us.clear();
        scratch.coefs.clear();
        scratch.d_tau.clear();
        scratch.d_tau.resize(k_groups, 0.0);
        scratch.d_u.clear();
        let mut c = 0.0_f64;

        for (gi, hdr) in self.headers.iter().enumerate() {
            let (tau, ln_norm, raw) = match hdr.prec.eval_f64(src)? {
                GroupPrecF64::Valid { tau, ln_norm, raw } => (tau, ln_norm, raw),
                GroupPrecF64::OverflowOrUnderflow => return Ok(FastEval::Fallback),
                GroupPrecF64::Invalid => {
                    return Ok(FastEval::Ok((f64::NEG_INFINITY, FastSlotGrads::new())));
                }
            };
            let mut u_buf = [0.0_f64; MAX_GROUP_OFFSETS + 1];
            let nu = hdr.eval_u_f64_buf(src, &mut u_buf)?;
            let mut qu = [0.0_f64; MAX_GROUP_OFFSETS + 1];
            let Some(rest) = hdr.eval_rest_and_qu_checked_f64_buf(tau, &u_buf[..nu], &mut qu)
            else {
                return Ok(FastEval::Fallback);
            };
            c = c + ln_norm + hdr.const_alpha - (tau * rest) * 0.5;
            scratch.d_tau[gi] -= 0.5 * rest;
            let mut du = [0.0_f64; MAX_GROUP_OFFSETS + 1];
            for t in 1..nu {
                du[t] -= tau * qu[t];
            }
            let mut cu = [0.0_f64; MAX_GROUP_OFFSETS + 1];
            for t in 0..nu {
                cu[t] = tau * u_buf[t];
            }
            scratch.taus.push(tau);
            scratch.raws.push(raw);
            scratch.us.push((u_buf, nu));
            scratch.coefs.push(cu);
            scratch.d_u.push(du);
        }
        if !c.is_finite() {
            return Ok(FastEval::Ok((c, FastSlotGrads::new())));
        }

        let taus = &scratch.taus;
        let us = &scratch.us;
        let coefs = &scratch.coefs;
        let d_tau = &mut scratch.d_tau;
        let d_u = &mut scratch.d_u;

        // Specialized register-unrolled hot path for `b_dim == 2, h_dim == 2`
        // (e.g. varying-intercept + varying-slope hierarchical models).
        if self.all_b2_h2 {
            let mut s00 = 0.0_f64;
            let mut s10 = 0.0_f64;
            let mut s11 = 0.0_f64;
            let mut r0 = 0.0_f64;
            let mut r1 = 0.0_f64;
            for hg in &self.hub_groups {
                let tau = taus[hg.group_idx];
                s00 += tau * hg.g_hh[0];
                s10 += tau * hg.g_hh[2];
                s11 += tau * hg.g_hh[3];
                if !hg.b_lin.is_empty() {
                    let nu = us[hg.group_idx].1;
                    let cu = &coefs[hg.group_idx][..nu];
                    for (t, &ct) in cu.iter().enumerate() {
                        r0 += ct * hg.b_lin[t * 2];
                        r1 += ct * hg.b_lin[t * 2 + 1];
                    }
                }
            }

            scratch.ba_2x2.clear();
            let mut quad = 0.0_f64;
            let mut log_det = 0.0_f64;

            for blk in &self.blocks {
                let mut p00 = 0.0_f64;
                let mut p10 = 0.0_f64;
                let mut p11 = 0.0_f64;
                let mut b0 = 0.0_f64;
                let mut b1 = 0.0_f64;
                let mut c00 = 0.0_f64;
                let mut c01 = 0.0_f64;
                let mut c10 = 0.0_f64;
                let mut c11 = 0.0_f64;
                for bg in &self.bg_entries[blk.bg_start..blk.bg_end] {
                    let tau = taus[bg.group_idx];
                    if bg.has_g {
                        let g = &self.g_bb_flat[bg.g_bb_off..bg.g_bb_off + 4];
                        p00 += tau * g[0];
                        p10 += tau * g[2];
                        p11 += tau * g[3];
                    }
                    if bg.has_c {
                        let ch = &self.c_bh_flat[bg.c_bh_off..bg.c_bh_off + 4];
                        c00 += tau * ch[0];
                        c01 += tau * ch[1];
                        c10 += tau * ch[2];
                        c11 += tau * ch[3];
                    }
                    if bg.has_b {
                        let nu = us[bg.group_idx].1;
                        let cu = &coefs[bg.group_idx][..nu];
                        let bl = &self.b_lin_flat[bg.b_lin_off..];
                        for (t, &ct) in cu.iter().enumerate() {
                            b0 += ct * bl[t * 2];
                            b1 += ct * bl[t * 2 + 1];
                        }
                    }
                }
                if !(p00 > 0.0) || !p00.is_finite() {
                    return Err(IrError::NotPositiveDefinite(format!(
                        "block pivot 0 = {p00}"
                    )));
                }
                let l00 = p00.sqrt();
                let l10 = p10 / l00;
                let d1 = p11 - l10 * l10;
                if !(d1 > 0.0) || !d1.is_finite() {
                    return Err(IrError::NotPositiveDefinite(format!(
                        "block pivot 1 = {d1}"
                    )));
                }
                let l11 = d1.sqrt();
                log_det += (l00.ln() + l11.ln()) * 2.0;

                let y0 = b0 / l00;
                let y1 = (b1 - l10 * y0) / l11;
                quad += y0 * y0;
                quad += y1 * y1;

                let u00 = c00 / l00;
                let u10 = (c10 - l10 * u00) / l11;
                let u01 = c01 / l00;
                let u11 = (c11 - l10 * u01) / l11;
                r0 -= u00 * y0 + u10 * y1;
                r1 -= u01 * y0 + u11 * y1;
                s00 -= u00 * u00 + u10 * u10;
                s10 -= u01 * u00 + u11 * u10;
                s11 -= u01 * u01 + u11 * u11;

                scratch
                    .ba_2x2
                    .push([l00, l10, l11, y0, y1, u00, u01, u10, u11]);
            }

            if !(s00 > 0.0) || !s00.is_finite() {
                return Err(IrError::NotPositiveDefinite(format!("hub pivot 0 = {s00}")));
            }
            let ls00 = s00.sqrt();
            let inv_ls00 = 1.0 / ls00;
            let ls10 = s10 / ls00;
            let ds1 = s11 - ls10 * ls10;
            if !(ds1 > 0.0) || !ds1.is_finite() {
                return Err(IrError::NotPositiveDefinite(format!("hub pivot 1 = {ds1}")));
            }
            let ls11 = ds1.sqrt();
            let inv_ls11 = 1.0 / ls11;
            log_det += (ls00.ln() + ls11.ln()) * 2.0;

            let ry0 = r0 / ls00;
            let ry1 = (r1 - ls10 * ry0) / ls11;
            quad += ry0 * ry0;
            quad += ry1 * ry1;

            let mh1 = ry1 * inv_ls11;
            let mh0 = (ry0 - ls10 * mh1) * inv_ls00;
            let is10 = -ls10 * inv_ls00 * inv_ls11;
            let si00 = inv_ls00 * inv_ls00 + is10 * is10;
            let si10 = is10 * inv_ls11;
            let si11 = inv_ls11 * inv_ls11;

            let hm00 = mh0 * mh0 + si00;
            let hm10 = mh1 * mh0 + si10;
            let hm11 = mh1 * mh1 + si11;
            for hg in &self.hub_groups {
                let gi = hg.group_idx;
                let dot_p = hg.g_hh[0] * hm00 + 2.0 * hg.g_hh[2] * hm10 + hg.g_hh[3] * hm11;
                d_tau[gi] -= 0.5 * dot_p;
                if !hg.b_lin.is_empty() {
                    let tau_g = taus[gi];
                    let (ug, nu) = &us[gi];
                    for t in 0..*nu {
                        let bm = hg.b_lin[t * 2] * mh0 + hg.b_lin[t * 2 + 1] * mh1;
                        d_tau[gi] += ug[t] * bm;
                        if t >= 1 {
                            d_u[gi][t] += tau_g * bm;
                        }
                    }
                }
            }

            for (blk, &[l00, l10, l11, y0, y1, u00, u01, u10, u11]) in
                self.blocks.iter().zip(&scratch.ba_2x2)
            {
                let inv00 = 1.0 / l00;
                let inv11 = 1.0 / l11;
                let inv10 = -l10 * inv00 * inv11;
                let w10 = u10 * inv11;
                let w00 = (u00 - l10 * w10) * inv00;
                let w11 = u11 * inv11;
                let w01 = (u01 - l10 * w11) * inv00;
                let t0 = y0 - (u00 * mh0 + u01 * mh1);
                let t1 = y1 - (u10 * mh0 + u11 * mh1);
                let mj1 = t1 * inv11;
                let mj0 = (t0 - l10 * mj1) * inv00;
                let ws00 = w00 * si00 + w01 * si10;
                let ws01 = w00 * si10 + w01 * si11;
                let ws10 = w10 * si00 + w11 * si10;
                let ws11 = w10 * si10 + w11 * si11;
                let iv00 = inv00 * inv00 + inv10 * inv10 + ws00 * w00 + ws01 * w01;
                let iv10 = inv10 * inv11 + ws10 * w00 + ws11 * w01;
                let iv11 = inv11 * inv11 + ws10 * w10 + ws11 * w11;

                let m00 = mj0 * mj0 + iv00;
                let m10 = mj1 * mj0 + iv10;
                let m11 = mj1 * mj1 + iv11;
                let e00 = mj0 * mh0 - ws00;
                let e01 = mj0 * mh1 - ws01;
                let e10 = mj1 * mh0 - ws10;
                let e11 = mj1 * mh1 - ws11;

                for bg in &self.bg_entries[blk.bg_start..blk.bg_end] {
                    let gi = bg.group_idx;
                    let mut dot_p = 0.0;
                    if bg.has_g {
                        let g = &self.g_bb_flat[bg.g_bb_off..bg.g_bb_off + 4];
                        dot_p += g[0] * m00 + 2.0 * g[2] * m10 + g[3] * m11;
                    }
                    if bg.has_c {
                        let ch = &self.c_bh_flat[bg.c_bh_off..bg.c_bh_off + 4];
                        dot_p += 2.0 * (ch[0] * e00 + ch[1] * e01 + ch[2] * e10 + ch[3] * e11);
                    }
                    d_tau[gi] -= 0.5 * dot_p;
                    if bg.has_b {
                        let bl = &self.b_lin_flat[bg.b_lin_off..];
                        let tau_g = taus[gi];
                        let (ug, nu) = &us[gi];
                        for t in 0..*nu {
                            let bm = bl[t * 2] * mj0 + bl[t * 2 + 1] * mj1;
                            d_tau[gi] += ug[t] * bm;
                            if t >= 1 {
                                d_u[gi][t] += tau_g * bm;
                            }
                        }
                    }
                }
            }

            #[allow(clippy::cast_precision_loss)]
            let df = self.dim as f64;
            let value = c + quad * 0.5 + df * HALF_LN_2PI - log_det * 0.5;
            let mut grads = FastSlotGrads::new();
            for (gi, hdr) in self.headers.iter().enumerate() {
                hdr.prec
                    .backprop_tau(src, scratch.raws[gi], taus[gi], d_tau[gi], &mut grads)?;
                for (idx, expr) in hdr.offsets.iter().enumerate() {
                    expr.reverse_accum(src, d_u[gi][1 + idx], &mut grads)?;
                }
            }
            return Ok(FastEval::Ok((value, grads)));
        }

        let h_dim = self.hub_coords.len();
        let mut s_mat = [0.0_f64; MAX_ARROWHEAD_HUB * MAX_ARROWHEAD_HUB];
        let mut r_vec = [0.0_f64; MAX_ARROWHEAD_HUB];
        if h_dim > 0 {
            for hg in &self.hub_groups {
                let tau = taus[hg.group_idx];
                let nu = us[hg.group_idx].1;
                let cu = &coefs[hg.group_idx][..nu];
                for i in 0..(h_dim * h_dim) {
                    let v = hg.g_hh[i];
                    if v != 0.0 {
                        s_mat[i] += tau * v;
                    }
                }
                if !hg.b_lin.is_empty() {
                    for (t, &ct) in cu.iter().enumerate() {
                        for h in 0..h_dim {
                            let v = hg.b_lin[t * h_dim + h];
                            if v != 0.0 {
                                r_vec[h] += ct * v;
                            }
                        }
                    }
                }
            }
            scratch.ba_l.clear();
            scratch.ba_y.clear();
            scratch.ba_u.clear();
            scratch.ba_meta.clear();
        }

        let mut quad = 0.0_f64;
        let mut log_det = 0.0_f64;
        let mut p_buf = [0.0_f64; MAX_ARROWHEAD_BLOCK * MAX_ARROWHEAD_BLOCK];
        let mut b_buf = [0.0_f64; MAX_ARROWHEAD_BLOCK];
        let mut c_buf = [0.0_f64; MAX_ARROWHEAD_BLOCK * MAX_ARROWHEAD_HUB];
        let mut u_buf = [0.0_f64; MAX_ARROWHEAD_BLOCK * MAX_ARROWHEAD_HUB];
        let mut col_buf = [0.0_f64; MAX_ARROWHEAD_BLOCK];

        for blk in &self.blocks {
            let b_dim = blk.b_dim;
            let bb = b_dim * b_dim;
            let bh = b_dim * h_dim;
            let p_j = &mut p_buf[..bb];
            let b_j = &mut b_buf[..b_dim];
            p_j.fill(0.0);
            b_j.fill(0.0);
            let mut has_c = false;
            if h_dim > 0 {
                c_buf[..bh].fill(0.0);
            }
            for bg in &self.bg_entries[blk.bg_start..blk.bg_end] {
                let tau = taus[bg.group_idx];
                let nu = us[bg.group_idx].1;
                let cu = &coefs[bg.group_idx][..nu];
                if bg.has_g {
                    let g_bb = &self.g_bb_flat[bg.g_bb_off..bg.g_bb_off + bb];
                    for i in 0..bb {
                        let v = g_bb[i];
                        if v != 0.0 {
                            p_j[i] += tau * v;
                        }
                    }
                }
                if bg.has_c {
                    has_c = true;
                    let c_bh = &self.c_bh_flat[bg.c_bh_off..bg.c_bh_off + bh];
                    for i in 0..bh {
                        let v = c_bh[i];
                        if v != 0.0 {
                            c_buf[i] += tau * v;
                        }
                    }
                }
                if bg.has_b {
                    let b_lin = &self.b_lin_flat[bg.b_lin_off..];
                    for (t, &ct) in cu.iter().enumerate() {
                        for r in 0..b_dim {
                            let v = b_lin[t * b_dim + r];
                            if v != 0.0 {
                                b_j[r] += ct * v;
                            }
                        }
                    }
                }
            }

            small_cholesky_f64(p_j, b_dim)?;
            let mut ld_j = 0.0;
            for r in 0..b_dim {
                ld_j += p_j[r * b_dim + r].ln();
            }
            log_det += ld_j * 2.0;
            small_solve_lower(p_j, b_dim, b_j);
            for r in 0..b_dim {
                quad += b_j[r] * b_j[r];
            }

            if h_dim == 0 {
                let mut mu_j = [0.0_f64; MAX_ARROWHEAD_BLOCK];
                mu_j[..b_dim].copy_from_slice(b_j);
                small_solve_upper_t(p_j, b_dim, &mut mu_j[..b_dim]);
                let mut inv_j = [0.0_f64; MAX_ARROWHEAD_BLOCK * MAX_ARROWHEAD_BLOCK];
                small_chol_inv_sym(p_j, b_dim, &mut inv_j[..bb]);
                for bg in &self.bg_entries[blk.bg_start..blk.bg_end] {
                    let gi = bg.group_idx;
                    if bg.has_g {
                        let g_bb = &self.g_bb_flat[bg.g_bb_off..bg.g_bb_off + bb];
                        let mut dot_p = 0.0;
                        for r in 0..b_dim {
                            for c_idx in 0..b_dim {
                                let gval = g_bb[r * b_dim + c_idx];
                                if gval != 0.0 {
                                    dot_p +=
                                        gval * (mu_j[r] * mu_j[c_idx] + inv_j[r * b_dim + c_idx]);
                                }
                            }
                        }
                        d_tau[gi] -= 0.5 * dot_p;
                    }
                    if bg.has_b {
                        let b_lin = &self.b_lin_flat[bg.b_lin_off..];
                        let tau_g = taus[gi];
                        let (ug, nu) = &us[gi];
                        for t in 0..*nu {
                            let mut bm = 0.0;
                            for r in 0..b_dim {
                                bm += b_lin[t * b_dim + r] * mu_j[r];
                            }
                            d_tau[gi] += ug[t] * bm;
                            if t >= 1 {
                                d_u[gi][t] += tau_g * bm;
                            }
                        }
                    }
                }
            } else {
                let l_off = scratch.ba_l.len();
                let y_off = scratch.ba_y.len();
                let u_off = scratch.ba_u.len();
                scratch.ba_l.extend_from_slice(p_j);
                scratch.ba_y.extend_from_slice(b_j);
                if has_c {
                    let u_j = &mut u_buf[..bh];
                    for h in 0..h_dim {
                        for r in 0..b_dim {
                            col_buf[r] = c_buf[r * h_dim + h];
                        }
                        small_solve_lower(p_j, b_dim, &mut col_buf[..b_dim]);
                        let mut dot_y = 0.0;
                        for r in 0..b_dim {
                            u_j[r * h_dim + h] = col_buf[r];
                            dot_y += col_buf[r] * b_j[r];
                        }
                        r_vec[h] -= dot_y;
                    }
                    for h1 in 0..h_dim {
                        for h2 in 0..=h1 {
                            let mut dot = 0.0;
                            for r in 0..b_dim {
                                dot += u_j[r * h_dim + h1] * u_j[r * h_dim + h2];
                            }
                            s_mat[h1 * h_dim + h2] -= dot;
                            if h1 != h2 {
                                s_mat[h2 * h_dim + h1] -= dot;
                            }
                        }
                    }
                    scratch.ba_u.extend_from_slice(u_j);
                }
                scratch.ba_meta.push((l_off, y_off, u_off, has_c));
            }
        }

        if h_dim > 0 {
            let hh = h_dim * h_dim;
            small_cholesky_f64(&mut s_mat[..hh], h_dim)?;
            let mut ld_h = 0.0;
            for h in 0..h_dim {
                ld_h += s_mat[h * h_dim + h].ln();
            }
            log_det += ld_h * 2.0;
            small_solve_lower(&s_mat[..hh], h_dim, &mut r_vec[..h_dim]);
            for h in 0..h_dim {
                quad += r_vec[h] * r_vec[h];
            }

            let mut mu_h = [0.0_f64; MAX_ARROWHEAD_HUB];
            mu_h[..h_dim].copy_from_slice(&r_vec[..h_dim]);
            small_solve_upper_t(&s_mat[..hh], h_dim, &mut mu_h[..h_dim]);
            let mut s_inv = [0.0_f64; MAX_ARROWHEAD_HUB * MAX_ARROWHEAD_HUB];
            small_chol_inv_sym(&s_mat[..hh], h_dim, &mut s_inv[..hh]);

            for hg in &self.hub_groups {
                let gi = hg.group_idx;
                let mut dot_p = 0.0;
                for h1 in 0..h_dim {
                    for h2 in 0..h_dim {
                        let gv = hg.g_hh[h1 * h_dim + h2];
                        if gv != 0.0 {
                            dot_p += gv * (mu_h[h1] * mu_h[h2] + s_inv[h1 * h_dim + h2]);
                        }
                    }
                }
                d_tau[gi] -= 0.5 * dot_p;
                if !hg.b_lin.is_empty() {
                    let tau_g = taus[gi];
                    let (ug, nu) = &us[gi];
                    for t in 0..*nu {
                        let mut bm = 0.0;
                        for h in 0..h_dim {
                            bm += hg.b_lin[t * h_dim + h] * mu_h[h];
                        }
                        d_tau[gi] += ug[t] * bm;
                        if t >= 1 {
                            d_u[gi][t] += tau_g * bm;
                        }
                    }
                }
            }

            let mut inv_j = [0.0_f64; MAX_ARROWHEAD_BLOCK * MAX_ARROWHEAD_BLOCK];
            let mut mu_j = [0.0_f64; MAX_ARROWHEAD_BLOCK];
            let mut w_j = [0.0_f64; MAX_ARROWHEAD_BLOCK * MAX_ARROWHEAD_HUB];
            let mut ws = [0.0_f64; MAX_ARROWHEAD_BLOCK * MAX_ARROWHEAD_HUB];
            let mut sig_jh = [0.0_f64; MAX_ARROWHEAD_BLOCK * MAX_ARROWHEAD_HUB];

            for (blk, &(l_off, y_off, u_off, has_c)) in self.blocks.iter().zip(&scratch.ba_meta) {
                let b_dim = blk.b_dim;
                let bb = b_dim * b_dim;
                let bh = b_dim * h_dim;
                let l_j = &scratch.ba_l[l_off..l_off + bb];
                let y_j = &scratch.ba_y[y_off..y_off + b_dim];
                small_chol_inv_sym(l_j, b_dim, &mut inv_j[..bb]);

                if has_c {
                    let u_j = &scratch.ba_u[u_off..u_off + bh];
                    for h in 0..h_dim {
                        for r in 0..b_dim {
                            col_buf[r] = u_j[r * h_dim + h];
                        }
                        small_solve_upper_t(l_j, b_dim, &mut col_buf[..b_dim]);
                        for r in 0..b_dim {
                            w_j[r * h_dim + h] = col_buf[r];
                        }
                    }
                    for r in 0..b_dim {
                        let mut s = y_j[r];
                        for h in 0..h_dim {
                            s -= u_j[r * h_dim + h] * mu_h[h];
                        }
                        mu_j[r] = s;
                    }
                    small_solve_upper_t(l_j, b_dim, &mut mu_j[..b_dim]);

                    for r in 0..b_dim {
                        for h2 in 0..h_dim {
                            let mut s = 0.0;
                            for h1 in 0..h_dim {
                                s += w_j[r * h_dim + h1] * s_inv[h1 * h_dim + h2];
                            }
                            ws[r * h_dim + h2] = s;
                            sig_jh[r * h_dim + h2] = -s;
                        }
                    }
                    for r1 in 0..b_dim {
                        for r2 in 0..=r1 {
                            let mut s = 0.0;
                            for h in 0..h_dim {
                                s += ws[r1 * h_dim + h] * w_j[r2 * h_dim + h];
                            }
                            inv_j[r1 * b_dim + r2] += s;
                            if r1 != r2 {
                                inv_j[r2 * b_dim + r1] += s;
                            }
                        }
                    }
                } else {
                    mu_j[..b_dim].copy_from_slice(y_j);
                    small_solve_upper_t(l_j, b_dim, &mut mu_j[..b_dim]);
                }

                for bg in &self.bg_entries[blk.bg_start..blk.bg_end] {
                    let gi = bg.group_idx;
                    let mut dot_p = 0.0;
                    if bg.has_g {
                        let g_bb = &self.g_bb_flat[bg.g_bb_off..bg.g_bb_off + bb];
                        for r in 0..b_dim {
                            for c_idx in 0..b_dim {
                                let gv = g_bb[r * b_dim + c_idx];
                                if gv != 0.0 {
                                    dot_p +=
                                        gv * (mu_j[r] * mu_j[c_idx] + inv_j[r * b_dim + c_idx]);
                                }
                            }
                        }
                    }
                    if bg.has_c {
                        let c_bh = &self.c_bh_flat[bg.c_bh_off..bg.c_bh_off + bh];
                        let mut dot_c = 0.0;
                        for r in 0..b_dim {
                            for h in 0..h_dim {
                                let cv = c_bh[r * h_dim + h];
                                if cv != 0.0 {
                                    dot_c += cv * (mu_j[r] * mu_h[h] + sig_jh[r * h_dim + h]);
                                }
                            }
                        }
                        dot_p += 2.0 * dot_c;
                    }
                    d_tau[gi] -= 0.5 * dot_p;
                    if bg.has_b {
                        let b_lin = &self.b_lin_flat[bg.b_lin_off..];
                        let tau_g = taus[gi];
                        let (ug, nu) = &us[gi];
                        for t in 0..*nu {
                            let mut bm = 0.0;
                            for r in 0..b_dim {
                                bm += b_lin[t * b_dim + r] * mu_j[r];
                            }
                            d_tau[gi] += ug[t] * bm;
                            if t >= 1 {
                                d_u[gi][t] += tau_g * bm;
                            }
                        }
                    }
                }
            }
        }

        #[allow(clippy::cast_precision_loss)]
        let df = self.dim as f64;
        let value = c + quad * 0.5 + df * HALF_LN_2PI - log_det * 0.5;

        let mut grads = FastSlotGrads::new();
        for (gi, hdr) in self.headers.iter().enumerate() {
            hdr.prec
                .backprop_tau(src, scratch.raws[gi], taus[gi], d_tau[gi], &mut grads)?;
            for (idx, expr) in hdr.offsets.iter().enumerate() {
                expr.reverse_accum(src, d_u[gi][1 + idx], &mut grads)?;
            }
        }
        Ok(FastEval::Ok((value, grads)))
    }

    /// Exact `O(J b^3 + H^3)` hierarchical block back-sampling:
    /// `w_H ~ N(S^{-1} r, S^{-1})`, then independently `w_j | w_H ~ N(P_j^{-1}(b_j - C_j w_H), P_j^{-1})`.
    #[allow(clippy::too_many_lines)]
    pub(super) fn sample_conditional(
        &self,
        src: &dyn SlotSource<f64>,
        rng: &mut Substream,
    ) -> IrResult<FastEval<Vec<f64>>> {
        with_fast_scratch(|scratch| {
            scratch.taus.clear();
            scratch.us.clear();
            scratch.coefs.clear();
            for hdr in &self.headers {
                let tau = match hdr.prec.eval_f64(src)? {
                    GroupPrecF64::Valid { tau, .. } => tau,
                    GroupPrecF64::OverflowOrUnderflow => return Ok(FastEval::Fallback),
                    GroupPrecF64::Invalid => {
                        return Err(IrError::NotPositiveDefinite(
                            "invalid or non-finite scale in block arrowhead conditional sample"
                                .into(),
                        ));
                    }
                };
                let mut u_buf = [0.0_f64; MAX_GROUP_OFFSETS + 1];
                let nu = hdr.eval_u_f64_buf(src, &mut u_buf)?;
                let mut cu = [0.0_f64; MAX_GROUP_OFFSETS + 1];
                for t in 0..nu {
                    cu[t] = tau * u_buf[t];
                }
                scratch.taus.push(tau);
                scratch.us.push((u_buf, nu));
                scratch.coefs.push(cu);
            }
            if scratch.taus.iter().any(|&t| !(t > 0.0 && t.is_finite())) {
                return Ok(FastEval::Fallback);
            }
            let taus = &scratch.taus;
            let us = &scratch.us;
            let coefs = &scratch.coefs;

            let h_dim = self.hub_coords.len();
            let mut s_mat = [0.0_f64; MAX_ARROWHEAD_HUB * MAX_ARROWHEAD_HUB];
            let mut r_vec = [0.0_f64; MAX_ARROWHEAD_HUB];
            let mut p_hub_diag_max = [1.0_f64; MAX_ARROWHEAD_HUB];
            if h_dim > 0 {
                for hg in &self.hub_groups {
                    let tau = taus[hg.group_idx];
                    let nu = us[hg.group_idx].1;
                    let cu = &coefs[hg.group_idx][..nu];
                    for i in 0..(h_dim * h_dim) {
                        let v = hg.g_hh[i];
                        if v != 0.0 {
                            s_mat[i] += tau * v;
                        }
                    }
                    if !hg.b_lin.is_empty() {
                        for (t, &ct) in cu.iter().enumerate() {
                            for h in 0..h_dim {
                                let v = hg.b_lin[t * h_dim + h];
                                if v != 0.0 {
                                    r_vec[h] += ct * v;
                                }
                            }
                        }
                    }
                }
                for h in 0..h_dim {
                    p_hub_diag_max[h] = s_mat[h * h_dim + h].abs().max(1.0);
                }
                scratch.ba_l.clear();
                scratch.ba_y.clear();
                scratch.ba_u.clear();
                scratch.ba_meta.clear();
            }

            let mut w_out = vec![0.0; self.dim];
            let mut p_buf = [0.0_f64; MAX_ARROWHEAD_BLOCK * MAX_ARROWHEAD_BLOCK];
            let mut b_buf = [0.0_f64; MAX_ARROWHEAD_BLOCK];
            let mut c_buf = [0.0_f64; MAX_ARROWHEAD_BLOCK * MAX_ARROWHEAD_HUB];
            let mut u_buf = [0.0_f64; MAX_ARROWHEAD_BLOCK * MAX_ARROWHEAD_HUB];
            let mut col_buf = [0.0_f64; MAX_ARROWHEAD_BLOCK];

            for blk in &self.blocks {
                let b_dim = blk.b_dim;
                let bb = b_dim * b_dim;
                let bh = b_dim * h_dim;
                let p_j = &mut p_buf[..bb];
                let b_j = &mut b_buf[..b_dim];
                p_j.fill(0.0);
                b_j.fill(0.0);
                let mut has_c = false;
                if h_dim > 0 {
                    c_buf[..bh].fill(0.0);
                }
                for bg in &self.bg_entries[blk.bg_start..blk.bg_end] {
                    let tau = taus[bg.group_idx];
                    let nu = us[bg.group_idx].1;
                    let cu = &coefs[bg.group_idx][..nu];
                    if bg.has_g {
                        let g_bb = &self.g_bb_flat[bg.g_bb_off..bg.g_bb_off + bb];
                        for i in 0..bb {
                            let v = g_bb[i];
                            if v != 0.0 {
                                p_j[i] += tau * v;
                            }
                        }
                    }
                    if bg.has_c {
                        has_c = true;
                        let c_bh = &self.c_bh_flat[bg.c_bh_off..bg.c_bh_off + bh];
                        for i in 0..bh {
                            let v = c_bh[i];
                            if v != 0.0 {
                                c_buf[i] += tau * v;
                            }
                        }
                    }
                    if bg.has_b {
                        let b_lin = &self.b_lin_flat[bg.b_lin_off..];
                        for (t, &ct) in cu.iter().enumerate() {
                            for r in 0..b_dim {
                                let v = b_lin[t * b_dim + r];
                                if v != 0.0 {
                                    b_j[r] += ct * v;
                                }
                            }
                        }
                    }
                }
                small_cholesky_f64(p_j, b_dim)?;
                small_solve_lower(p_j, b_dim, b_j);

                if h_dim == 0 {
                    let mut rhs = [0.0_f64; MAX_ARROWHEAD_BLOCK];
                    for r in 0..b_dim {
                        rhs[r] = b_j[r] + rng.normal_f64();
                    }
                    small_solve_upper_t(p_j, b_dim, &mut rhs[..b_dim]);
                    let coords = &self.block_coords_flat[blk.coord_off..blk.coord_off + b_dim];
                    for (r, &coord) in coords.iter().enumerate() {
                        w_out[coord] = rhs[r];
                    }
                } else {
                    let l_off = scratch.ba_l.len();
                    let y_off = scratch.ba_y.len();
                    let u_off = scratch.ba_u.len();
                    scratch.ba_l.extend_from_slice(p_j);
                    scratch.ba_y.extend_from_slice(b_j);
                    if has_c {
                        let u_j = &mut u_buf[..bh];
                        for h in 0..h_dim {
                            for r in 0..b_dim {
                                col_buf[r] = c_buf[r * h_dim + h];
                            }
                            small_solve_lower(p_j, b_dim, &mut col_buf[..b_dim]);
                            let mut dot_y = 0.0;
                            for r in 0..b_dim {
                                u_j[r * h_dim + h] = col_buf[r];
                                dot_y += col_buf[r] * b_j[r];
                            }
                            r_vec[h] -= dot_y;
                        }
                        for h1 in 0..h_dim {
                            for h2 in 0..=h1 {
                                let mut dot = 0.0;
                                for r in 0..b_dim {
                                    dot += u_j[r * h_dim + h1] * u_j[r * h_dim + h2];
                                }
                                s_mat[h1 * h_dim + h2] -= dot;
                                if h1 != h2 {
                                    s_mat[h2 * h_dim + h1] -= dot;
                                }
                            }
                        }
                        scratch.ba_u.extend_from_slice(u_j);
                    }
                    scratch.ba_meta.push((l_off, y_off, u_off, has_c));
                }
            }

            if h_dim > 0 {
                let hh = h_dim * h_dim;
                // #391 Schur SPD cancellation guard before consuming RNG.
                for h in 0..h_dim {
                    let dv = s_mat[h * h_dim + h];
                    if !dv.is_finite() || dv <= 1e-12 * p_hub_diag_max[h] {
                        return Ok(FastEval::Fallback);
                    }
                }
                if small_cholesky_f64(&mut s_mat[..hh], h_dim).is_err() {
                    return Ok(FastEval::Fallback);
                }
                small_solve_lower(&s_mat[..hh], h_dim, &mut r_vec[..h_dim]);
                let mut w_h = [0.0_f64; MAX_ARROWHEAD_HUB];
                for h in 0..h_dim {
                    w_h[h] = r_vec[h] + rng.normal_f64();
                }
                small_solve_upper_t(&s_mat[..hh], h_dim, &mut w_h[..h_dim]);
                for (h, &coord) in self.hub_coords.iter().enumerate() {
                    w_out[coord] = w_h[h];
                }
                let mut rhs = [0.0_f64; MAX_ARROWHEAD_BLOCK];
                for (blk, &(l_off, y_off, u_off, has_c)) in self.blocks.iter().zip(&scratch.ba_meta)
                {
                    let b_dim = blk.b_dim;
                    let bb = b_dim * b_dim;
                    let bh = b_dim * h_dim;
                    let l_j = &scratch.ba_l[l_off..l_off + bb];
                    let y_j = &scratch.ba_y[y_off..y_off + b_dim];
                    let u_j = if has_c {
                        &scratch.ba_u[u_off..u_off + bh]
                    } else {
                        &[]
                    };
                    for r in 0..b_dim {
                        let mut val = y_j[r] + rng.normal_f64();
                        if has_c {
                            for h in 0..h_dim {
                                val -= u_j[r * h_dim + h] * w_h[h];
                            }
                        }
                        rhs[r] = val;
                    }
                    small_solve_upper_t(l_j, b_dim, &mut rhs[..b_dim]);
                    let coords = &self.block_coords_flat[blk.coord_off..blk.coord_off + b_dim];
                    for (r, &coord) in coords.iter().enumerate() {
                        w_out[coord] = rhs[r];
                    }
                }
            }
            Ok(FastEval::Ok(w_out))
        })
    }
}

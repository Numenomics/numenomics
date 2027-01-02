//! Exact forward-over-reverse Hessian-vector products (`(f(x), H(x) v)`) for [`Program`].
//!
//! Propagates directional tangents `(val, d_val)` through the forward batches and coupled
//! `(adj, d_adj)` pairs back through the reverse pass. Every smooth scalar op, linear/bilinear
//! matrix op, `LogSumExpRows`, `Hypot`, `Recurrence`, `LowerSelfTranspose`, and recursive
//! `CondBranch` / `CondBranchBatch` is differentiated to machine precision. Programs containing
//! unsupported higher-order `ArrayMap` kernels (e.g. `Cholesky`, `Eigen`, `Rk45`) report
//! `supports_hvp() == false` so callers fall back cleanly to finite-difference HVPs.

use numenomics_core::special;
use numenomics_core::{simd, vmath};

use super::{Index, Op, OpKind, Program, madd_fma};
use crate::array_map::{ArrayMap, CondBranch, packed};
use crate::graph::expr::{apply_bin, apply_un, bin_derivatives, un_derivative};
use crate::graph::{BinOp, UnOp};
use crate::scalar::Real;

/// Saved active branch execution state for reverse-mode HVP propagation.
#[derive(Clone, Debug)]
struct BranchHvpFrame {
    /// `Some(true)` = took `then`, `Some(false)` = took `else`, `None` = NaN condition.
    taken: Option<bool>,
    scratch: Box<HvpScratch>,
}

/// Reusable scratch buffers for forward-over-reverse HVP execution on a [`Program`].
#[derive(Clone, Debug, Default)]
pub(crate) struct HvpScratch {
    pub(crate) vals: Vec<f64>,
    pub(crate) d_vals: Vec<f64>,
    pub(crate) adj: Vec<f64>,
    pub(crate) d_adj: Vec<f64>,
    /// Auxiliary primal buffers (e.g. `LogSumExpRows` softmax weights), indexed by `batch.aux`.
    aux: Vec<f64>,
    /// Saved sub-program frames for `CondBranch` / `CondBranchBatch` calls in forward order.
    branch_frames: Vec<BranchHvpFrame>,
    /// Temporary flat buffers for gather/scatter across non-contiguous `Index`es.
    ta: Vec<f64>,
    tb: Vec<f64>,
    tc: Vec<f64>,
    td: Vec<f64>,
    te: Vec<f64>,
    tf: Vec<f64>,
}

impl Program {
    /// Returns `true` iff every operation in this program supports exact forward-over-reverse HVP.
    pub(crate) fn supports_hvp(&self) -> bool {
        self.batches.iter().all(|b| match &b.op {
            Op::Un(..) | Op::Tanh(..) | Op::Bin(..) | Op::Steps(..) | Op::SelectBatch { .. } => {
                true
            }
            Op::CondBranchBatch { branch, .. } => {
                branch.then_prog.supports_hvp() && branch.else_prog.supports_hvp()
            }
            Op::Map(map, _) | Op::Map2(map, _, _) => array_map_supports_hvp(map),
        })
    }

    /// Forward pass computing both primals `vals` and directional tangents `d_vals` along `v`.
    pub(crate) fn forward_hvp(
        &self,
        scratch: &mut HvpScratch,
        slots: impl FnOnce(&mut [f64], &mut [f64]),
    ) {
        scratch.vals.resize(self.n_vals, 0.0);
        scratch.d_vals.resize(self.n_vals, 0.0);
        scratch.aux.resize(self.n_aux, 0.0);
        scratch.branch_frames.clear();
        let c_start = self.n_slots;
        let c_end = c_start + self.constants.len();
        scratch.vals[c_start..c_end].copy_from_slice(&self.constants);
        scratch.d_vals[c_start..c_end].fill(0.0);
        slots(
            &mut scratch.vals[..self.n_slots],
            &mut scratch.d_vals[..self.n_slots],
        );
        self.run_forward_hvp(scratch);
    }

    /// Zero primal and tangent adjoints before seeding the objective.
    pub(crate) fn clear_hvp_adjoints(&self, scratch: &mut HvpScratch) {
        scratch.adj.resize(self.n_vals, 0.0);
        scratch.d_adj.resize(self.n_vals, 0.0);
        scratch.adj.fill(0.0);
        scratch.d_adj.fill(0.0);
    }

    fn run_forward_hvp(&self, sc: &mut HvpScratch) {
        #[cfg(all(
            target_arch = "x86_64",
            any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
        ))]
        if cfg!(all(target_feature = "avx2", target_feature = "fma"))
            || std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
        {
            #[target_feature(enable = "avx2,fma")]
            fn run_avx2(prog: &Program, sc: &mut HvpScratch) {
                prog.run_forward_hvp_impl::<true>(sc);
            }
            // SAFETY: Runtime or compile-time check confirmed AVX2 + FMA.
            unsafe { run_avx2(self, sc) };
            return;
        }
        self.run_forward_hvp_impl::<false>(sc);
    }

    #[allow(clippy::too_many_lines, clippy::inline_always)]
    #[inline(always)]
    fn run_forward_hvp_impl<const FMA: bool>(&self, sc: &mut HvpScratch) {
        for batch in &self.batches {
            let n = batch.n;
            let out_s = batch.out;
            match &batch.op {
                Op::Un(op, a) => {
                    for k in 0..n {
                        let ia = index_pos(a, k);
                        let va = sc.vals[ia];
                        let da = sc.d_vals[ia];
                        if *op == UnOp::AssertPosFinite {
                            let ok = va > 0.0 && va.is_finite();
                            sc.vals[out_s + k] = if ok { 0.0 } else { f64::NAN };
                            sc.d_vals[out_s + k] = if ok && !da.is_nan() { 0.0 } else { f64::NAN };
                        } else {
                            let vi = apply_un(*op, &va);
                            let (d1, _) = un_derivs_1_2(*op, va, vi);
                            sc.vals[out_s + k] = vi;
                            sc.d_vals[out_s + k] = if da == 0.0 { 0.0 } else { d1 * da };
                        }
                    }
                }
                Op::Tanh(a) => {
                    for k in 0..n {
                        let ia = index_pos(a, k);
                        let va = sc.vals[ia];
                        let da = sc.d_vals[ia];
                        let t = va.tanh();
                        sc.vals[out_s + k] = t;
                        sc.d_vals[out_s + k] = if da == 0.0 {
                            0.0
                        } else {
                            madd_fma::<FMA>(-t, t, 1.0) * da
                        };
                    }
                }
                Op::Bin(op, a, b) => {
                    for k in 0..n {
                        let ia = index_pos(a, k);
                        let ib = index_pos(b, k);
                        let (va, da) = (sc.vals[ia], sc.d_vals[ia]);
                        let (vb, db) = (sc.vals[ib], sc.d_vals[ib]);
                        let vi = apply_bin(*op, va, vb);
                        let (p_a, p_b) = bin_derivatives(*op, va, vb);
                        sc.vals[out_s + k] = vi;
                        let mut dv = 0.0;
                        if da != 0.0 {
                            dv += p_a * da;
                        }
                        if db != 0.0 {
                            dv += p_b * db;
                        }
                        sc.d_vals[out_s + k] = dv;
                    }
                }
                Op::Steps(steps) => {
                    for (at, s) in (out_s..).zip(steps) {
                        let ia = s.a as usize;
                        let (va, da) = (sc.vals[ia], sc.d_vals[ia]);
                        match s.op {
                            OpKind::Un(op) => {
                                if op == UnOp::AssertPosFinite {
                                    let ok = va > 0.0 && va.is_finite();
                                    sc.vals[at] = if ok { 0.0 } else { f64::NAN };
                                    sc.d_vals[at] = if ok && !da.is_nan() { 0.0 } else { f64::NAN };
                                } else {
                                    let vi = apply_un(op, &va);
                                    let (d1, _) = un_derivs_1_2(op, va, vi);
                                    sc.vals[at] = vi;
                                    sc.d_vals[at] = if da == 0.0 { 0.0 } else { d1 * da };
                                }
                            }
                            OpKind::Tanh => {
                                let t = va.tanh();
                                sc.vals[at] = t;
                                sc.d_vals[at] = if da == 0.0 {
                                    0.0
                                } else {
                                    madd_fma::<FMA>(-t, t, 1.0) * da
                                };
                            }
                            OpKind::Bin(op) => {
                                let ib = s.b as usize;
                                let (vb, db) = (sc.vals[ib], sc.d_vals[ib]);
                                let vi = apply_bin(op, va, vb);
                                let (p_a, p_b) = bin_derivatives(op, va, vb);
                                sc.vals[at] = vi;
                                let mut dv = 0.0;
                                if da != 0.0 {
                                    dv += p_a * da;
                                }
                                if db != 0.0 {
                                    dv += p_b * db;
                                }
                                sc.d_vals[at] = dv;
                            }
                        }
                    }
                }
                Op::Map(map, args) => {
                    let n_in = map.n_in();
                    let (done_v, rest_v) = sc.vals.split_at_mut(out_s);
                    let (done_dv, rest_dv) = sc.d_vals.split_at_mut(out_s);
                    let x = gather_into(args, done_v, n_in, &mut sc.ta);
                    let dx = gather_into(args, done_dv, n_in, &mut sc.tb);
                    let out = &mut rest_v[..n];
                    let d_out = &mut rest_dv[..n];
                    let work = &mut sc.aux[batch.aux..batch.aux + map.n_work()];
                    array_map_forward_hvp(map, x, dx, out, d_out, work, &mut sc.branch_frames);
                }
                Op::Map2(map, a, b) => {
                    let (na, nb) = map.pair_lens().expect("Map2 requires a pair ArrayMap");
                    let (done_v, rest_v) = sc.vals.split_at_mut(out_s);
                    let (done_dv, rest_dv) = sc.d_vals.split_at_mut(out_s);
                    let xa = gather_into(a, done_v, na, &mut sc.ta);
                    let dxa = gather_into(a, done_dv, na, &mut sc.tb);
                    let xb = gather_into(b, done_v, nb, &mut sc.tc);
                    let dxb = gather_into(b, done_dv, nb, &mut sc.td);
                    let out = &mut rest_v[..n];
                    let d_out = &mut rest_dv[..n];
                    array_map_forward_pair_hvp(map, xa, dxa, xb, dxb, out, d_out);
                }
                Op::SelectBatch {
                    cmp,
                    lhs,
                    rhs,
                    then_v,
                    else_v,
                } => {
                    for l in 0..n {
                        let av = sc.vals[index_pos(lhs, l)];
                        let bv = sc.vals[index_pos(rhs, l)];
                        if av.is_nan() || bv.is_nan() {
                            sc.vals[out_s + l] = f64::NAN;
                            sc.d_vals[out_s + l] = f64::NAN;
                        } else if cmp.eval(av, bv) {
                            let it = index_pos(then_v, l);
                            sc.vals[out_s + l] = sc.vals[it];
                            sc.d_vals[out_s + l] = sc.d_vals[it];
                        } else {
                            let ie = index_pos(else_v, l);
                            sc.vals[out_s + l] = sc.vals[ie];
                            sc.d_vals[out_s + l] = sc.d_vals[ie];
                        }
                    }
                }
                Op::CondBranchBatch {
                    branch,
                    cols,
                    n_lanes,
                } => {
                    let n_cap = branch.n_captured;
                    let n_out = branch.n_out;
                    sc.ta.resize(n_cap, 0.0);
                    sc.tb.resize(n_cap, 0.0);
                    for l in 0..*n_lanes {
                        let lhs = sc.vals[index_pos(&cols[0], l)];
                        let rhs = sc.vals[index_pos(&cols[1], l)];
                        for c in 0..n_cap {
                            let pos = index_pos(&cols[2 + c], l);
                            sc.ta[c] = sc.vals[pos];
                            sc.tb[c] = sc.d_vals[pos];
                        }
                        let frame = run_branch_forward_hvp(
                            branch,
                            lhs,
                            rhs,
                            &sc.ta[..n_cap],
                            &sc.tb[..n_cap],
                        );
                        match frame.taken {
                            None => {
                                for o in 0..n_out {
                                    sc.vals[out_s + o * *n_lanes + l] = f64::NAN;
                                    sc.d_vals[out_s + o * *n_lanes + l] = f64::NAN;
                                }
                            }
                            Some(take_then) => {
                                let out_pos = if take_then {
                                    &branch.then_out
                                } else {
                                    &branch.else_out
                                };
                                for (o, &pos) in out_pos.iter().enumerate() {
                                    sc.vals[out_s + o * *n_lanes + l] =
                                        frame.scratch.vals[pos as usize];
                                    sc.d_vals[out_s + o * *n_lanes + l] =
                                        frame.scratch.d_vals[pos as usize];
                                }
                            }
                        }
                        sc.branch_frames.push(frame);
                    }
                }
            }
        }
    }

    /// Reverse pass propagating coupled `(adj, d_adj)` back to input slots `0..self.n_slots`.
    pub(crate) fn reverse_hvp(&self, sc: &mut HvpScratch) {
        #[cfg(all(
            target_arch = "x86_64",
            any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
        ))]
        if cfg!(all(target_feature = "avx2", target_feature = "fma"))
            || std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
        {
            #[target_feature(enable = "avx2,fma")]
            fn rev_avx2(prog: &Program, sc: &mut HvpScratch) {
                prog.reverse_hvp_impl::<true>(sc);
            }
            // SAFETY: Runtime or compile-time check confirmed AVX2 + FMA.
            unsafe { rev_avx2(self, sc) };
            return;
        }
        self.reverse_hvp_impl::<false>(sc);
    }

    #[allow(clippy::too_many_lines, clippy::inline_always)]
    #[inline(always)]
    fn reverse_hvp_impl<const FMA: bool>(&self, sc: &mut HvpScratch) {
        let mut frame_cursor = sc.branch_frames.len();
        for batch in self.batches.iter().rev() {
            let n = batch.n;
            let out_s = batch.out;
            match &batch.op {
                Op::Un(op, a) => {
                    for k in 0..n {
                        let g = sc.adj[out_s + k];
                        let dg = sc.d_adj[out_s + k];
                        if g == 0.0 && dg == 0.0 {
                            continue;
                        }
                        let ia = index_pos(a, k);
                        let (va, da) = (sc.vals[ia], sc.d_vals[ia]);
                        if *op == UnOp::AssertPosFinite {
                            if !(va > 0.0 && va.is_finite()) || da.is_nan() {
                                sc.d_adj[ia] = f64::NAN;
                            }
                            continue;
                        }
                        let vi = sc.vals[out_s + k];
                        let (d1, d2) = un_derivs_1_2(*op, va, vi);
                        if g == 0.0 {
                            sc.d_adj[ia] += dg * d1;
                        } else {
                            sc.adj[ia] += g * d1;
                            let second = if da == 0.0 { 0.0 } else { g * d2 * da };
                            sc.d_adj[ia] += dg * d1 + second;
                        }
                    }
                }
                Op::Tanh(a) => {
                    for k in 0..n {
                        let g = sc.adj[out_s + k];
                        let dg = sc.d_adj[out_s + k];
                        if g == 0.0 && dg == 0.0 {
                            continue;
                        }
                        let ia = index_pos(a, k);
                        let da = sc.d_vals[ia];
                        let t = sc.vals[out_s + k];
                        let d1 = madd_fma::<FMA>(-t, t, 1.0);
                        if g == 0.0 {
                            sc.d_adj[ia] += dg * d1;
                        } else {
                            sc.adj[ia] += g * d1;
                            let second = if da == 0.0 {
                                0.0
                            } else {
                                g * (-2.0 * t * d1) * da
                            };
                            sc.d_adj[ia] += dg * d1 + second;
                        }
                    }
                }
                Op::Bin(op, a, b) => {
                    for k in 0..n {
                        let g = sc.adj[out_s + k];
                        let dg = sc.d_adj[out_s + k];
                        if g == 0.0 && dg == 0.0 {
                            continue;
                        }
                        let ia = index_pos(a, k);
                        let ib = index_pos(b, k);
                        let (va, da) = (sc.vals[ia], sc.d_vals[ia]);
                        let (vb, db) = (sc.vals[ib], sc.d_vals[ib]);
                        let (fa, fb, faa, fab, fbb) = bin_derivs_1_2_impl::<FMA>(*op, va, vb);
                        if g == 0.0 {
                            sc.d_adj[ia] += dg * fa;
                            sc.d_adj[ib] += dg * fb;
                        } else {
                            sc.adj[ia] += g * fa;
                            sc.adj[ib] += g * fb;
                            let d_fa = (if da == 0.0 { 0.0 } else { faa * da })
                                + (if db == 0.0 { 0.0 } else { fab * db });
                            let d_fb = (if da == 0.0 { 0.0 } else { fab * da })
                                + (if db == 0.0 { 0.0 } else { fbb * db });
                            sc.d_adj[ia] += dg * fa + g * d_fa;
                            sc.d_adj[ib] += dg * fb + g * d_fb;
                        }
                    }
                }
                Op::Steps(steps) => {
                    for (at, s) in (out_s..out_s + n).zip(steps).rev() {
                        let g = sc.adj[at];
                        let dg = sc.d_adj[at];
                        if g == 0.0 && dg == 0.0 {
                            continue;
                        }
                        let ia = s.a as usize;
                        let (va, da) = (sc.vals[ia], sc.d_vals[ia]);
                        match s.op {
                            OpKind::Un(op) => {
                                if op == UnOp::AssertPosFinite {
                                    if !(va > 0.0 && va.is_finite()) || da.is_nan() {
                                        sc.d_adj[ia] = f64::NAN;
                                    }
                                    continue;
                                }
                                let (d1, d2) = un_derivs_1_2(op, va, sc.vals[at]);
                                if g == 0.0 {
                                    sc.d_adj[ia] += dg * d1;
                                } else {
                                    sc.adj[ia] += g * d1;
                                    let second = if da == 0.0 { 0.0 } else { g * d2 * da };
                                    sc.d_adj[ia] += dg * d1 + second;
                                }
                            }
                            OpKind::Tanh => {
                                let t = sc.vals[at];
                                let d1 = madd_fma::<FMA>(-t, t, 1.0);
                                if g == 0.0 {
                                    sc.d_adj[ia] += dg * d1;
                                } else {
                                    sc.adj[ia] += g * d1;
                                    let second = if da == 0.0 {
                                        0.0
                                    } else {
                                        g * (-2.0 * t * d1) * da
                                    };
                                    sc.d_adj[ia] += dg * d1 + second;
                                }
                            }
                            OpKind::Bin(op) => {
                                let ib = s.b as usize;
                                let (vb, db) = (sc.vals[ib], sc.d_vals[ib]);
                                let (fa, fb, faa, fab, fbb) =
                                    bin_derivs_1_2_impl::<FMA>(op, va, vb);
                                if g == 0.0 {
                                    sc.d_adj[ia] += dg * fa;
                                    sc.d_adj[ib] += dg * fb;
                                } else {
                                    sc.adj[ia] += g * fa;
                                    sc.adj[ib] += g * fb;
                                    let d_fa = (if da == 0.0 { 0.0 } else { faa * da })
                                        + (if db == 0.0 { 0.0 } else { fab * db });
                                    let d_fb = (if da == 0.0 { 0.0 } else { fab * da })
                                        + (if db == 0.0 { 0.0 } else { fbb * db });
                                    sc.d_adj[ia] += dg * fa + g * d_fa;
                                    sc.d_adj[ib] += dg * fb + g * d_fb;
                                }
                            }
                        }
                    }
                }
                Op::Map(map, args) => {
                    let n_frames = match &**map {
                        ArrayMap::CondBranch(_) => 1,
                        ArrayMap::CondBranchBatch { n_lanes, .. } => *n_lanes,
                        _ => 0,
                    };
                    frame_cursor -= n_frames;
                    let g_out = &sc.adj[out_s..out_s + n];
                    let dg_out = &sc.d_adj[out_s..out_s + n];
                    if g_out.iter().all(|&v| v == 0.0) && dg_out.iter().all(|&v| v == 0.0) {
                        continue;
                    }
                    let n_in = map.n_in();
                    let x = gather_into(args, &sc.vals, n_in, &mut sc.ta);
                    let dx = gather_into(args, &sc.d_vals, n_in, &mut sc.tb);
                    sc.tc.clear();
                    sc.tc.resize(n_in, 0.0);
                    sc.td.clear();
                    sc.td.resize(n_in, 0.0);
                    let out = &sc.vals[out_s..out_s + n];
                    let d_out = &sc.d_vals[out_s..out_s + n];
                    let work = &sc.aux[batch.aux..batch.aux + map.n_work()];
                    let frames = &mut sc.branch_frames[frame_cursor..frame_cursor + n_frames];
                    array_map_vjp_hvp(
                        map, x, dx, out, d_out, work, g_out, dg_out, &mut sc.tc, &mut sc.td, frames,
                    );
                    scatter_add_slice(args, &mut sc.adj, &sc.tc);
                    scatter_add_slice(args, &mut sc.d_adj, &sc.td);
                }
                Op::Map2(map, a, b) => {
                    let g_out = &sc.adj[out_s..out_s + n];
                    let dg_out = &sc.d_adj[out_s..out_s + n];
                    if g_out.iter().all(|&v| v == 0.0) && dg_out.iter().all(|&v| v == 0.0) {
                        continue;
                    }
                    let (na, nb) = map.pair_lens().expect("Map2 requires a pair ArrayMap");
                    let xa = gather_into(a, &sc.vals, na, &mut sc.ta);
                    let dxa = gather_into(a, &sc.d_vals, na, &mut sc.tb);
                    let xb = gather_into(b, &sc.vals, nb, &mut sc.tc);
                    let dxb = gather_into(b, &sc.d_vals, nb, &mut sc.td);
                    sc.te.clear();
                    sc.te.resize(na + nb, 0.0);
                    sc.tf.clear();
                    sc.tf.resize(na + nb, 0.0);
                    let (ga, gb) = sc.te.split_at_mut(na);
                    let (dga, dgb) = sc.tf.split_at_mut(na);
                    let out = &sc.vals[out_s..out_s + n];
                    let d_out = &sc.d_vals[out_s..out_s + n];
                    array_map_vjp_pair_hvp(
                        map, xa, dxa, xb, dxb, out, d_out, g_out, dg_out, ga, dga, gb, dgb,
                    );
                    scatter_add_slice(a, &mut sc.adj, ga);
                    scatter_add_slice(a, &mut sc.d_adj, dga);
                    scatter_add_slice(b, &mut sc.adj, gb);
                    scatter_add_slice(b, &mut sc.d_adj, dgb);
                }
                Op::SelectBatch {
                    cmp,
                    lhs,
                    rhs,
                    then_v,
                    else_v,
                } => {
                    for l in 0..n {
                        let g = sc.adj[out_s + l];
                        let dg = sc.d_adj[out_s + l];
                        if g == 0.0 && dg == 0.0 {
                            continue;
                        }
                        let av = sc.vals[index_pos(lhs, l)];
                        let bv = sc.vals[index_pos(rhs, l)];
                        if av.is_nan() || bv.is_nan() {
                            let it = index_pos(then_v, l);
                            let ie = index_pos(else_v, l);
                            sc.adj[it] += f64::NAN;
                            sc.d_adj[it] += f64::NAN;
                            sc.adj[ie] += f64::NAN;
                            sc.d_adj[ie] += f64::NAN;
                        } else if cmp.eval(av, bv) {
                            let it = index_pos(then_v, l);
                            sc.adj[it] += g;
                            sc.d_adj[it] += dg;
                        } else {
                            let ie = index_pos(else_v, l);
                            sc.adj[ie] += g;
                            sc.d_adj[ie] += dg;
                        }
                    }
                }
                Op::CondBranchBatch {
                    branch,
                    cols,
                    n_lanes,
                } => {
                    frame_cursor -= *n_lanes;
                    let n_cap = branch.n_captured;
                    let n_out = branch.n_out;
                    sc.ta.resize(n_out, 0.0);
                    sc.tb.resize(n_out, 0.0);
                    sc.tc.resize(n_cap, 0.0);
                    sc.td.resize(n_cap, 0.0);
                    for l in 0..*n_lanes {
                        let mut any_nz = false;
                        for o in 0..n_out {
                            let g = sc.adj[out_s + o * *n_lanes + l];
                            let dg = sc.d_adj[out_s + o * *n_lanes + l];
                            sc.ta[o] = g;
                            sc.tb[o] = dg;
                            any_nz |= g != 0.0 || dg != 0.0;
                        }
                        if !any_nz {
                            continue;
                        }
                        sc.tc[..n_cap].fill(0.0);
                        sc.td[..n_cap].fill(0.0);
                        run_branch_vjp_hvp(
                            branch,
                            &mut sc.branch_frames[frame_cursor + l],
                            &sc.ta[..n_out],
                            &sc.tb[..n_out],
                            &mut sc.tc[..n_cap],
                            &mut sc.td[..n_cap],
                        );
                        for c in 0..n_cap {
                            let pos = index_pos(&cols[2 + c], l);
                            sc.adj[pos] += sc.tc[c];
                            sc.d_adj[pos] += sc.td[c];
                        }
                    }
                }
            }
        }
    }
}

fn array_map_supports_hvp(map: &ArrayMap) -> bool {
    match map {
        ArrayMap::ConstMatMul { .. }
        | ArrayMap::MatMul { .. }
        | ArrayMap::SparseRows(_)
        | ArrayMap::LogSumExpRows { .. }
        | ArrayMap::Hypot
        | ArrayMap::HypotBatch { .. }
        | ArrayMap::SelectBatch { .. }
        | ArrayMap::Recurrence { .. }
        | ArrayMap::LowerSelfTranspose { .. } => true,
        ArrayMap::CondBranch(br) => br.then_prog.supports_hvp() && br.else_prog.supports_hvp(),
        ArrayMap::CondBranchBatch { branch, .. } => {
            branch.then_prog.supports_hvp() && branch.else_prog.supports_hvp()
        }
        ArrayMap::Cholesky { .. }
        | ArrayMap::SolveLower { .. }
        | ArrayMap::SolveLowerMulti { .. }
        | ArrayMap::Eigen { .. }
        | ArrayMap::FusedDenseMlp(_)
        | ArrayMap::Hmm(_)
        | ArrayMap::GaussTransport(_)
        | ArrayMap::GaussMarginal(_)
        | ArrayMap::CirculantWhiten(_)
        | ArrayMap::Rk45(_)
        | ArrayMap::Bdf(_)
        | ArrayMap::AlgebraSolver(_)
        | ArrayMap::GammaP
        | ArrayMap::GammaQ
        | ArrayMap::LogGammaP
        | ArrayMap::LogGammaQ
        | ArrayMap::IncBeta
        | ArrayMap::LogIncBeta
        | ArrayMap::LogIncBetaComp
        | ArrayMap::LogIncBetaRatio
        | ArrayMap::StudentTLccdf
        | ArrayMap::HalfStudentTLcdf
        | ArrayMap::Floor
        | ArrayMap::Ceil => false,
    }
}

#[inline]
fn index_pos(idx: &Index, k: usize) -> usize {
    match idx {
        Index::Run(s) => s + k,
        Index::Same(i) => *i,
        Index::List(ids) => ids[k] as usize,
    }
}

#[inline]
fn gather_into<'a>(idx: &Index, src: &'a [f64], n: usize, buf: &'a mut Vec<f64>) -> &'a [f64] {
    match idx {
        Index::Run(s) => &src[*s..*s + n],
        Index::Same(i) => {
            buf.clear();
            buf.resize(n, src[*i]);
            buf
        }
        Index::List(ids) => {
            buf.clear();
            buf.extend(ids.iter().map(|&i| src[i as usize]));
            buf
        }
    }
}

#[inline]
fn scatter_add_slice(idx: &Index, dst: &mut [f64], src: &[f64]) {
    match idx {
        Index::Run(s) => {
            for (d, &v) in dst[*s..*s + src.len()].iter_mut().zip(src) {
                *d += v;
            }
        }
        Index::Same(i) => {
            dst[*i] += src.iter().sum::<f64>();
        }
        Index::List(ids) => {
            for (&i, &v) in ids.iter().zip(src) {
                dst[i as usize] += v;
            }
        }
    }
}

/// First and second derivatives `(f'(x), f''(x))` of unary op `op` at `x = va` with `vi = op(va)`.
#[inline]
fn un_derivs_1_2(op: UnOp, va: f64, vi: f64) -> (f64, f64) {
    match op {
        UnOp::Neg => (-1.0, 0.0),
        UnOp::Exp => (vi, vi),
        UnOp::Ln => {
            let inv = va.recip();
            (inv, -(inv * inv))
        }
        UnOp::Sqrt => {
            if vi == 0.0 {
                (0.0, 0.0)
            } else {
                let d1 = 0.5 / vi;
                (d1, -0.5 * d1 / va)
            }
        }
        UnOp::Square | UnOp::PowI(2) => (2.0 * va, 2.0),
        UnOp::Recip => {
            let v2 = vi * vi;
            (-v2, 2.0 * v2 * vi)
        }
        UnOp::Abs => {
            if va > 0.0 {
                (1.0, 0.0)
            } else if va < 0.0 {
                (-1.0, 0.0)
            } else if va == 0.0 {
                (0.0, 0.0)
            } else {
                (f64::NAN, f64::NAN)
            }
        }
        UnOp::Sin => (va.cos(), -vi),
        UnOp::Cos => (-va.sin(), -vi),
        UnOp::Atan => {
            let t = (1.0 + va * va).recip();
            (t, -2.0 * va * t * t)
        }
        UnOp::Ln1p => {
            let t = (1.0 + va).recip();
            (t, -(t * t))
        }
        UnOp::Log1pSq => {
            let ax = va.abs();
            if ax > 1.0 {
                let inv = va.recip();
                let r2 = inv * inv;
                let denom = 1.0 + r2;
                let d1 = (2.0 * inv) / denom;
                let d2 = if ax > 1e150 {
                    (-2.0 * inv) * inv
                } else {
                    2.0 * (r2 - 1.0) * r2 / (denom * denom)
                };
                (d1, d2)
            } else {
                let z2 = va * va;
                let denom = 1.0 + z2;
                (2.0 * va / denom, 2.0 * (1.0 - z2) / (denom * denom))
            }
        }
        UnOp::Expm1 => {
            let e = vi + 1.0;
            (e, e)
        }
        UnOp::Softplus => {
            let s = special::sigmoid(va);
            let sm = special::sigmoid(-va);
            (s, s * sm)
        }
        UnOp::Sigmoid => {
            let s = special::sigmoid(va);
            let sm = special::sigmoid(-va);
            let d1 = s * sm;
            (d1, d1 * (sm - s))
        }
        UnOp::LogSigmoid => {
            let s = special::sigmoid(va);
            let sm = special::sigmoid(-va);
            (sm, -(s * sm))
        }
        UnOp::PowI(0) => (0.0, 0.0),
        UnOp::PowI(1) => (1.0, 0.0),
        UnOp::PowI(n) => {
            let nf = f64::from(n);
            (nf * va.powi(n - 1), nf * f64::from(n - 1) * va.powi(n - 2))
        }
        UnOp::Erf => {
            let d1 = core::f64::consts::FRAC_2_SQRT_PI * (-(va * va)).exp();
            (d1, -2.0 * va * d1)
        }
        UnOp::NormalLcdf => {
            let r = un_derivative(UnOp::NormalLcdf, va, vi);
            let d2 = if va < -30.0 {
                let inv_x2 = (va * va).recip();
                // Asymptotic expansion of d^2/dx^2 ln Phi(x) = -1 + 1/x^2 - 6/x^4 + 50/x^6 - ...
                // (avoids catastrophic cancellation in `va + r` for large negative `va`).
                -1.0 + inv_x2 * (1.0 - inv_x2 * (6.0 - 50.0 * inv_x2))
            } else {
                -r * (va + r)
            };
            (r, d2)
        }
        UnOp::NormalLccdf => {
            let r = un_derivative(UnOp::NormalLccdf, va, vi);
            let d2 = if va > 30.0 {
                let inv_x2 = (va * va).recip();
                // By symmetry ln(1 - Phi(x)) = ln Phi(-x), so f''(x) = (ln Phi)''(-x).
                -1.0 + inv_x2 * (1.0 - inv_x2 * (6.0 - 50.0 * inv_x2))
            } else {
                // `r = -phi / (1 - Phi)` is negative; d/dx[-phi/(1-Phi)] = -r * (va + r).
                -r * (va + r)
            };
            (r, d2)
        }
        UnOp::Lgamma => (va.polygamma(0), va.polygamma(1)),
        UnOp::BesselIve(n) => {
            let (_, fp, fpp) = numenomics_core::special::bessel_ive_int_derivs(n, va);
            (fp, fpp)
        }
        UnOp::AssertPosFinite => {
            if va > 0.0 && va.is_finite() {
                (0.0, 0.0)
            } else {
                (f64::NAN, f64::NAN)
            }
        }
    }
}

/// First and second partial derivatives `(f_a, f_b, f_aa, f_ab, f_bb)` of binary op `op`.
#[cfg(test)]
fn bin_derivs_1_2(op: BinOp, a: f64, b: f64) -> (f64, f64, f64, f64, f64) {
    bin_derivs_1_2_impl::<false>(op, a, b)
}

/// First and second partial derivatives `(f_a, f_b, f_aa, f_ab, f_bb)` of binary op `op`.
#[allow(clippy::inline_always)]
#[inline(always)]
fn bin_derivs_1_2_impl<const FMA: bool>(op: BinOp, a: f64, b: f64) -> (f64, f64, f64, f64, f64) {
    match op {
        BinOp::Add => (1.0, 1.0, 0.0, 0.0, 0.0),
        BinOp::Sub => (1.0, -1.0, 0.0, 0.0, 0.0),
        BinOp::Mul => (b, a, 0.0, 1.0, 0.0),
        BinOp::Div => {
            let inv = b.recip();
            let q = a / b;
            let fb = -(q / b);
            let inv2 = inv * inv;
            let fbb = -2.0 * (fb / b);
            (inv, fb, 0.0, -inv2, fbb)
        }
        BinOp::LogAddExp => {
            let (pa, pb) = bin_derivatives(BinOp::LogAddExp, a, b);
            let w = pa * pb;
            (pa, pb, w, -w, w)
        }
        BinOp::LogDiffExp => {
            let (da, db) = bin_derivatives(BinOp::LogDiffExp, a, b);
            let w = da * db;
            (da, db, w, -w, w)
        }
        BinOp::Max | BinOp::Min => {
            let (da, db) = bin_derivatives(op, a, b);
            (da, db, 0.0, 0.0, 0.0)
        }
        BinOp::Log1pSqDiv => {
            if a.is_nan() || b.is_nan() || b <= 0.0 {
                return (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN);
            }
            if b == f64::INFINITY {
                return if a.is_finite() {
                    (0.0, 0.0, 0.0, 0.0, 0.0)
                } else {
                    (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN)
                };
            }
            let s = b.sqrt();
            let ax = a.abs();
            let near_boundary = ax >= 0.5 * s && ax <= 2.0 * s;
            let faa_near = || {
                let biased = (s.to_bits() >> 52) & 0x7ff;
                let scale = f64::from_bits(2046_u64.saturating_sub(biased).clamp(513, 1533) << 52);
                let zs = a * scale;
                let nus = (b * scale) * scale;
                let (diff, denom) = if FMA {
                    ((-zs).mul_add(zs, nus), zs.mul_add(zs, nus))
                } else {
                    // Exact Dekker split of `zs^2 = p_hi + p_lo` avoids cancellation without `libm::fma`.
                    let z_hi = f64::from_bits(zs.to_bits() & !0x07FF_FFFF);
                    let z_lo = zs - z_hi;
                    let p_hi = zs * zs;
                    let p_lo = ((z_hi * z_hi - p_hi) + 2.0 * z_hi * z_lo) + z_lo * z_lo;
                    ((nus - p_hi) - p_lo, p_hi + nus)
                };
                (((2.0 * diff) / (denom * denom)) * scale) * scale
            };
            if ax > s {
                let r = s / a;
                let r2 = r * r;
                let q = 1.0 + r2;
                let q2 = q * q;
                let fa = (2.0 / q) / a;
                let fb = (-1.0 / q) / b;
                let faa = if near_boundary {
                    faa_near()
                } else {
                    ((2.0 * (r2 - 1.0) / q2) / a) / a
                };
                let fab = (((-2.0 / q2) / a) / a) / a;
                let fbb = (((1.0 + 2.0 * r2) / q2) / b) / b;
                (fa, fb, faa, fab, fbb)
            } else {
                let t = a / s;
                let t2 = t * t;
                let p = 1.0 + t2;
                let p2 = p * p;
                let w = a / b;
                let fa = (2.0 * w) / p;
                let fb = -(w / p) * w;
                let faa = if near_boundary {
                    faa_near()
                } else {
                    (2.0 * (1.0 - t2) / p2) / b
                };
                let fab = -((2.0 * w) / p2) / b;
                let fbb = ((w / b) * ((2.0 + t2) / p2)) * w;
                (fa, fb, faa, fab, fbb)
            }
        }
    }
}

fn run_branch_forward_hvp(
    br: &CondBranch,
    lhs: f64,
    rhs: f64,
    cap: &[f64],
    d_cap: &[f64],
) -> BranchHvpFrame {
    if lhs.is_nan() || rhs.is_nan() {
        return BranchHvpFrame {
            taken: None,
            scratch: Box::default(),
        };
    }
    let take_then = br.cmp.eval(lhs, rhs);
    let prog = if take_then {
        &br.then_prog
    } else {
        &br.else_prog
    };
    let mut sub = Box::new(HvpScratch::default());
    prog.forward_hvp(&mut sub, |s, ds| {
        s.copy_from_slice(cap);
        ds.copy_from_slice(d_cap);
    });
    BranchHvpFrame {
        taken: Some(take_then),
        scratch: sub,
    }
}

fn run_branch_vjp_hvp(
    br: &CondBranch,
    frame: &mut BranchHvpFrame,
    g_out: &[f64],
    dg_out: &[f64],
    g_cap: &mut [f64],
    dg_cap: &mut [f64],
) {
    let Some(take_then) = frame.taken else {
        if g_out.iter().any(|&v| v != 0.0) || dg_out.iter().any(|&v| v != 0.0) {
            g_cap.fill(f64::NAN);
            dg_cap.fill(f64::NAN);
        }
        return;
    };
    let (prog, out_pos) = if take_then {
        (&br.then_prog, &br.then_out)
    } else {
        (&br.else_prog, &br.else_out)
    };
    let sub = &mut frame.scratch;
    prog.clear_hvp_adjoints(sub);
    for ((&g, &dg), &pos) in g_out.iter().zip(dg_out).zip(out_pos) {
        sub.adj[pos as usize] += g;
        sub.d_adj[pos as usize] += dg;
    }
    prog.reverse_hvp(sub);
    for (dst, &v) in g_cap.iter_mut().zip(&sub.adj[..br.n_captured]) {
        *dst += v;
    }
    for (dst, &v) in dg_cap.iter_mut().zip(&sub.d_adj[..br.n_captured]) {
        *dst += v;
    }
}

fn hypot_forward_hvp(a: f64, da: f64, b: f64, db: f64) -> (f64, f64) {
    let r = a.hypot(b);
    let m = a.abs().max(b.abs());
    if m == 0.0 {
        return (0.0, 0.0);
    }
    if m.is_finite() {
        let (sa, sb) = (a / m, b / m);
        let sh = sa.hypot(sb);
        (r, (sa / sh) * da + (sb / sh) * db)
    } else {
        (r, f64::NAN)
    }
}

#[allow(clippy::too_many_arguments)]
fn hypot_vjp_hvp(
    a: f64,
    da: f64,
    b: f64,
    db: f64,
    g: f64,
    dg: f64,
    ga: &mut f64,
    dga: &mut f64,
    gb: &mut f64,
    dgb: &mut f64,
) {
    if g == 0.0 && dg == 0.0 {
        return;
    }
    let m = a.abs().max(b.abs());
    if m == 0.0 {
        return;
    }
    if !m.is_finite() {
        *ga += f64::NAN;
        *dga += f64::NAN;
        *gb += f64::NAN;
        *dgb += f64::NAN;
        return;
    }
    let (sa, sb) = (a / m, b / m);
    let sh = sa.hypot(sb);
    let fa = sa / sh;
    let fb = sb / sh;
    if g == 0.0 {
        *dga += dg * fa;
        *dgb += dg * fb;
    } else {
        *ga += g * fa;
        *gb += g * fb;
        let r = m * sh;
        let faa = (fb * fb) / r;
        let fab = -(fa * fb) / r;
        let fbb = (fa * fa) / r;
        *dga += dg * fa + g * (faa * da + fab * db);
        *dgb += dg * fb + g * (fab * da + fbb * db);
    }
}

fn col_major_matmul_add(r: usize, k: usize, c: usize, a: &[f64], b: &[f64], out: &mut [f64]) {
    for col in 0..c {
        let b_col = &b[col * k..(col + 1) * k];
        let o_col = &mut out[col * r..(col + 1) * r];
        for (l, &bl) in b_col.iter().enumerate() {
            if bl != 0.0 {
                simd::axpy(o_col, bl, &a[l * r..(l + 1) * r]);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn col_major_matmul_vjp_add(
    r: usize,
    k: usize,
    c: usize,
    active: [bool; 2],
    a: &[f64],
    b: &[f64],
    g_out: &[f64],
    g_a: &mut [f64],
    g_b: &mut [f64],
) {
    if active[0] {
        for col in 0..c {
            let g_col = &g_out[col * r..(col + 1) * r];
            let b_col = &b[col * k..(col + 1) * k];
            for (l, &bl) in b_col.iter().enumerate() {
                if bl != 0.0 {
                    simd::axpy(&mut g_a[l * r..(l + 1) * r], bl, g_col);
                }
            }
        }
    }
    if active[1] {
        for col in 0..c {
            let g_col = &g_out[col * r..(col + 1) * r];
            let gb_col = &mut g_b[col * k..(col + 1) * k];
            for (l, gb) in gb_col.iter_mut().enumerate() {
                *gb += simd::dot(&a[l * r..(l + 1) * r], g_col);
            }
        }
    }
}

fn array_map_forward_hvp(
    map: &ArrayMap,
    x: &[f64],
    dx: &[f64],
    out: &mut [f64],
    d_out: &mut [f64],
    work: &mut [f64],
    branch_frames: &mut Vec<BranchHvpFrame>,
) {
    if let Some((na, _)) = map.pair_lens() {
        let (a, b) = x.split_at(na);
        let (da, db) = dx.split_at(na);
        array_map_forward_pair_hvp(map, a, da, b, db, out, d_out);
        return;
    }
    match map {
        ArrayMap::ConstMatMul { m, c } => {
            out.fill(0.0);
            d_out.fill(0.0);
            col_major_matmul_add(m.rows, m.cols, *c, m.data(), x, out);
            col_major_matmul_add(m.rows, m.cols, *c, m.data(), dx, d_out);
        }
        ArrayMap::SparseRows(rows) => {
            rows.forward(x, out);
            rows.forward_linear(dx, d_out);
        }
        ArrayMap::Hypot => {
            let (r, dr) = hypot_forward_hvp(x[0], dx[0], x[1], dx[1]);
            out[0] = r;
            d_out[0] = dr;
        }
        ArrayMap::LowerSelfTranspose { n } => {
            for i in 0..*n {
                for j in 0..=i {
                    let (li, lj) = (&x[packed(i, 0)..], &x[packed(j, 0)..]);
                    let (dli, dlj) = (&dx[packed(i, 0)..], &dx[packed(j, 0)..]);
                    out[packed(i, j)] = simd::dot(&li[..=j], &lj[..=j]);
                    d_out[packed(i, j)] =
                        simd::dot(&dli[..=j], &lj[..=j]) + simd::dot(&li[..=j], &dlj[..=j]);
                }
            }
        }
        ArrayMap::LogSumExpRows {
            rows,
            cols,
            col_major,
        } => {
            map.forward(x, out, work);
            if *cols == 0 {
                d_out.fill(0.0);
            } else if *cols == 1 {
                d_out.copy_from_slice(dx);
            } else if *col_major {
                d_out.fill(0.0);
                for j in 0..*cols {
                    let w_col = &work[j * *rows..(j + 1) * *rows];
                    let dx_col = &dx[j * *rows..(j + 1) * *rows];
                    vmath::add_product(d_out, w_col, vmath::Operand::Slice(dx_col));
                }
            } else {
                for r in 0..*rows {
                    let w_row = &work[r * *cols..(r + 1) * *cols];
                    let dx_row = &dx[r * *cols..(r + 1) * *cols];
                    d_out[r] = simd::dot(w_row, dx_row);
                }
            }
        }
        ArrayMap::CondBranch(br) => {
            let frame = run_branch_forward_hvp(br, x[0], x[1], &x[2..], &dx[2..]);
            match frame.taken {
                None => {
                    out.fill(f64::NAN);
                    d_out.fill(f64::NAN);
                }
                Some(take_then) => {
                    let out_pos = if take_then {
                        &br.then_out
                    } else {
                        &br.else_out
                    };
                    for ((o, d_o), &pos) in out.iter_mut().zip(d_out.iter_mut()).zip(out_pos) {
                        *o = frame.scratch.vals[pos as usize];
                        *d_o = frame.scratch.d_vals[pos as usize];
                    }
                }
            }
            branch_frames.push(frame);
        }
        ArrayMap::SelectBatch { cmp, n_lanes } => {
            let n = *n_lanes;
            for l in 0..n {
                let av = x[l];
                let bv = x[n + l];
                if av.is_nan() || bv.is_nan() {
                    out[l] = f64::NAN;
                    d_out[l] = f64::NAN;
                } else if cmp.eval(av, bv) {
                    out[l] = x[2 * n + l];
                    d_out[l] = dx[2 * n + l];
                } else {
                    out[l] = x[3 * n + l];
                    d_out[l] = dx[3 * n + l];
                }
            }
        }
        ArrayMap::CondBranchBatch { branch, n_lanes } => {
            let n_cap = branch.n_captured;
            let n_out = branch.n_out;
            let mut cap = vec![0.0; n_cap];
            let mut d_cap = vec![0.0; n_cap];
            for l in 0..*n_lanes {
                let lhs = x[l];
                let rhs = x[*n_lanes + l];
                for c in 0..n_cap {
                    cap[c] = x[(2 + c) * *n_lanes + l];
                    d_cap[c] = dx[(2 + c) * *n_lanes + l];
                }
                let frame = run_branch_forward_hvp(branch, lhs, rhs, &cap, &d_cap);
                match frame.taken {
                    None => {
                        for o in 0..n_out {
                            out[o * *n_lanes + l] = f64::NAN;
                            d_out[o * *n_lanes + l] = f64::NAN;
                        }
                    }
                    Some(take_then) => {
                        let out_pos = if take_then {
                            &branch.then_out
                        } else {
                            &branch.else_out
                        };
                        for (o, &pos) in out_pos.iter().enumerate() {
                            out[o * *n_lanes + l] = frame.scratch.vals[pos as usize];
                            d_out[o * *n_lanes + l] = frame.scratch.d_vals[pos as usize];
                        }
                    }
                }
                branch_frames.push(frame);
            }
        }
        _ => unreachable!("unsupported ArrayMap passed supports_hvp check"),
    }
}

fn array_map_forward_pair_hvp(
    map: &ArrayMap,
    a: &[f64],
    da: &[f64],
    b: &[f64],
    db: &[f64],
    out: &mut [f64],
    d_out: &mut [f64],
) {
    match map {
        ArrayMap::MatMul { r, k, c, active } => {
            out.fill(0.0);
            d_out.fill(0.0);
            col_major_matmul_add(*r, *k, *c, a, b, out);
            if active[0] {
                col_major_matmul_add(*r, *k, *c, da, b, d_out);
            }
            if active[1] {
                col_major_matmul_add(*r, *k, *c, a, db, d_out);
            }
        }
        ArrayMap::HypotBatch { n } => {
            for i in 0..*n {
                let (r, dr) = hypot_forward_hvp(a[i], da[i], b[i], db[i]);
                out[i] = r;
                d_out[i] = dr;
            }
        }
        ArrayMap::Recurrence { .. } => {
            let (mut last, mut d_last) = (a[0], da[0]);
            let (coef, d_coef) = (a[1], da[1]);
            for (((o, d_o), &ai), &dai) in out.iter_mut().zip(d_out.iter_mut()).zip(b).zip(db) {
                let next_d = dai + d_coef * last + coef * d_last;
                let next = ai + coef * last;
                *o = next;
                *d_o = next_d;
                last = next;
                d_last = next_d;
            }
        }
        _ => unreachable!("unsupported pair ArrayMap passed supports_hvp check"),
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn array_map_vjp_hvp(
    map: &ArrayMap,
    x: &[f64],
    dx: &[f64],
    out: &[f64],
    d_out: &[f64],
    work: &[f64],
    g_out: &[f64],
    dg_out: &[f64],
    g_in: &mut [f64],
    dg_in: &mut [f64],
    frames: &mut [BranchHvpFrame],
) {
    if let Some((na, _)) = map.pair_lens() {
        let (a, b) = x.split_at(na);
        let (da, db) = dx.split_at(na);
        let (ga, gb) = g_in.split_at_mut(na);
        let (dga, dgb) = dg_in.split_at_mut(na);
        array_map_vjp_pair_hvp(
            map, a, da, b, db, out, d_out, g_out, dg_out, ga, dga, gb, dgb,
        );
        return;
    }
    match map {
        ArrayMap::ConstMatMul { m, c } => {
            let mut dummy = vec![0.0; 0];
            col_major_matmul_vjp_add(
                m.rows,
                m.cols,
                *c,
                [false, true],
                m.data(),
                x,
                g_out,
                &mut dummy,
                g_in,
            );
            col_major_matmul_vjp_add(
                m.rows,
                m.cols,
                *c,
                [false, true],
                m.data(),
                x,
                dg_out,
                &mut dummy,
                dg_in,
            );
        }
        ArrayMap::SparseRows(rows) => {
            rows.vjp(g_out, g_in);
            rows.vjp(dg_out, dg_in);
        }
        ArrayMap::Hypot => {
            let (mut g0, mut dg0, mut g1, mut dg1) = (0.0, 0.0, 0.0, 0.0);
            hypot_vjp_hvp(
                x[0], dx[0], x[1], dx[1], g_out[0], dg_out[0], &mut g0, &mut dg0, &mut g1, &mut dg1,
            );
            g_in[0] += g0;
            dg_in[0] += dg0;
            g_in[1] += g1;
            dg_in[1] += dg1;
        }
        ArrayMap::LowerSelfTranspose { n } => {
            for i in 0..*n {
                for j in 0..=i {
                    let g = g_out[packed(i, j)];
                    let dg = dg_out[packed(i, j)];
                    if g == 0.0 && dg == 0.0 {
                        continue;
                    }
                    let (li, lj) = (&x[packed(i, 0)..], &x[packed(j, 0)..]);
                    let (dli, dlj) = (&dx[packed(i, 0)..], &dx[packed(j, 0)..]);
                    let pi = packed(i, 0);
                    let pj = packed(j, 0);
                    for k in 0..=j {
                        g_in[pi + k] += g * lj[k];
                        g_in[pj + k] += g * li[k];
                        dg_in[pi + k] += dg * lj[k] + g * dlj[k];
                        dg_in[pj + k] += dg * li[k] + g * dli[k];
                    }
                }
            }
        }
        ArrayMap::LogSumExpRows {
            rows,
            cols,
            col_major,
        } => {
            if *rows == 0 || *cols == 0 {
                return;
            }
            if *cols == 1 {
                for i in 0..*rows {
                    g_in[i] += g_out[i];
                    dg_in[i] += dg_out[i];
                }
                return;
            }
            if *col_major {
                for j in 0..*cols {
                    let off = j * *rows;
                    for r in 0..*rows {
                        let g = g_out[r];
                        let dg = dg_out[r];
                        if g == 0.0 && dg == 0.0 {
                            continue;
                        }
                        let w = work[off + r];
                        g_in[off + r] += g * w;
                        dg_in[off + r] += dg * w + g * w * (dx[off + r] - d_out[r]);
                    }
                }
            } else {
                for r in 0..*rows {
                    let g = g_out[r];
                    let dg = dg_out[r];
                    if g == 0.0 && dg == 0.0 {
                        continue;
                    }
                    let off = r * *cols;
                    let dlse = d_out[r];
                    for j in 0..*cols {
                        let w = work[off + j];
                        g_in[off + j] += g * w;
                        dg_in[off + j] += dg * w + g * w * (dx[off + j] - dlse);
                    }
                }
            }
        }
        ArrayMap::CondBranch(br) => {
            run_branch_vjp_hvp(
                br,
                &mut frames[0],
                g_out,
                dg_out,
                &mut g_in[2..],
                &mut dg_in[2..],
            );
        }
        ArrayMap::SelectBatch { cmp, n_lanes } => {
            let n = *n_lanes;
            for l in 0..n {
                let g = g_out[l];
                let dg = dg_out[l];
                if g == 0.0 && dg == 0.0 {
                    continue;
                }
                let av = x[l];
                let bv = x[n + l];
                if av.is_nan() || bv.is_nan() {
                    g_in[2 * n + l] += f64::NAN;
                    dg_in[2 * n + l] += f64::NAN;
                    g_in[3 * n + l] += f64::NAN;
                    dg_in[3 * n + l] += f64::NAN;
                } else if cmp.eval(av, bv) {
                    g_in[2 * n + l] += g;
                    dg_in[2 * n + l] += dg;
                } else {
                    g_in[3 * n + l] += g;
                    dg_in[3 * n + l] += dg;
                }
            }
        }
        ArrayMap::CondBranchBatch { branch, n_lanes } => {
            let n_cap = branch.n_captured;
            let n_out = branch.n_out;
            let mut go = vec![0.0; n_out];
            let mut dgo = vec![0.0; n_out];
            let mut gcap = vec![0.0; n_cap];
            let mut dgcap = vec![0.0; n_cap];
            for (l, frame) in frames.iter_mut().enumerate().take(*n_lanes) {
                let mut any_nz = false;
                for o in 0..n_out {
                    go[o] = g_out[o * *n_lanes + l];
                    dgo[o] = dg_out[o * *n_lanes + l];
                    any_nz |= go[o] != 0.0 || dgo[o] != 0.0;
                }
                if !any_nz {
                    continue;
                }
                gcap.fill(0.0);
                dgcap.fill(0.0);
                run_branch_vjp_hvp(branch, frame, &go, &dgo, &mut gcap, &mut dgcap);
                for c in 0..n_cap {
                    g_in[(2 + c) * *n_lanes + l] += gcap[c];
                    dg_in[(2 + c) * *n_lanes + l] += dgcap[c];
                }
            }
        }
        _ => unreachable!("unsupported ArrayMap passed supports_hvp check"),
    }
}

#[allow(clippy::too_many_arguments)]
fn array_map_vjp_pair_hvp(
    map: &ArrayMap,
    a: &[f64],
    da: &[f64],
    b: &[f64],
    db: &[f64],
    out: &[f64],
    d_out: &[f64],
    g_out: &[f64],
    dg_out: &[f64],
    g_a: &mut [f64],
    dg_a: &mut [f64],
    g_b: &mut [f64],
    dg_b: &mut [f64],
) {
    match map {
        ArrayMap::MatMul { r, k, c, active } => {
            col_major_matmul_vjp_add(*r, *k, *c, *active, a, b, g_out, g_a, g_b);
            col_major_matmul_vjp_add(*r, *k, *c, *active, a, b, dg_out, dg_a, dg_b);
            if active[0] && active[1] {
                col_major_matmul_vjp_add(*r, *k, *c, [true, false], a, db, g_out, dg_a, dg_b);
                col_major_matmul_vjp_add(*r, *k, *c, [false, true], da, b, g_out, dg_a, dg_b);
            }
        }
        ArrayMap::HypotBatch { n } => {
            for i in 0..*n {
                hypot_vjp_hvp(
                    a[i],
                    da[i],
                    b[i],
                    db[i],
                    g_out[i],
                    dg_out[i],
                    &mut g_a[i],
                    &mut dg_a[i],
                    &mut g_b[i],
                    &mut dg_b[i],
                );
            }
        }
        ArrayMap::Recurrence { n } => {
            let _ = (b, db);
            let (mut later, mut d_later) = (0.0, 0.0);
            let (mut g_coef, mut dg_coef) = (0.0, 0.0);
            let (coef, d_coef) = (a[1], da[1]);
            for t in (0..*n).rev() {
                let g = g_out[t] + later;
                let dg = dg_out[t] + d_later;
                g_b[t] += g;
                dg_b[t] += dg;
                let (prev, d_prev) = if t == 0 {
                    (a[0], da[0])
                } else {
                    (out[t - 1], d_out[t - 1])
                };
                g_coef += g * prev;
                dg_coef += dg * prev + g * d_prev;
                d_later = d_coef * g + coef * dg;
                later = coef * g;
            }
            g_a[0] += later;
            dg_a[0] += d_later;
            g_a[1] += g_coef;
            dg_a[1] += dg_coef;
        }
        _ => unreachable!("unsupported pair ArrayMap passed supports_hvp check"),
    }
}

#[cfg(test)]
mod ieee754_matrix;

//! Plate-batching for elementwise [`ArrayMap`] calls (`Hypot` and structurally identical
//! [`CondBranch`] calls) and Structure-of-Arrays (`SoA`) lane-vectorized execution of branch
//! sub-programs.
//!
//! Each `CondBranchBatch` partitions its `n_lanes` lanes into `then`, `else`, and `NaN` sets
//! according to the predicate `cmp(lhs[l], rhs[l])`, and executes `then_prog` (respectively
//! `else_prog`) **only** on its active lanes so singularities in the untaken branch never run
//! or poison adjoints. Forward values and auxiliary buffers are written directly into the parent
//! program's `aux` slice in `SoA` layout with zero copy-out/copy-back and zero mutation of any
//! single-lane [`ProgramScratch`](super::ProgramScratch).

use core::cell::RefCell;
use std::collections::{BTreeMap, HashMap};

use numenomics_core::vmath::{self, Operand};

use super::{
    Batch, Index, Op, OpKind, Program, ProgramBuilder, madd_fma, node_id,
    sigmoid_with_subnormal_tail, softplus_with_subnormal_tail, vmath_add_erf_grad_inlined,
    vmath_add_lgamma_grad_inlined, vmath_add_normal_lccdf_grad_inlined,
    vmath_add_normal_lcdf_grad_inlined, vmath_erf_inlined, vmath_exp_inlined, vmath_expm1_inlined,
    vmath_hypot_grad_inlined, vmath_hypot_inlined, vmath_lgamma_inlined, vmath_ln_inlined,
    vmath_ln1p_inlined, vmath_log_add_exp_inlined, vmath_log_diff_exp_inlined,
    vmath_log1p_sq_div_inlined, vmath_log1p_sq_inlined, vmath_normal_lccdf_inlined,
    vmath_normal_lcdf_inlined, vmath_tanh_inlined,
};
use crate::array_map::{ArrayMap, CondBranch};
use crate::graph::expr::{apply_bin, apply_un, bin_derivatives, un_derivative};
use crate::graph::{BinOp, TNode, UnOp};

/// Reusable scratch for lane-vectorized [`CondBranch`] execution. Never stores a
/// `bound_program_id` and never shares state with single-lane [`ProgramScratch`].
#[derive(Clone, Debug, Default)]
pub(super) struct LaneScratch {
    then_lanes: Vec<usize>,
    else_lanes: Vec<usize>,
    adj_soa: Vec<f64>,
    ta: Vec<f64>,
    tb: Vec<f64>,
    tc: Vec<f64>,
    lane_in: Vec<f64>,
    lane_out: Vec<f64>,
    lane_gout: Vec<f64>,
    lane_gin: Vec<f64>,
}

thread_local! {
    static LANE_SCRATCH: RefCell<LaneScratch> = RefCell::new(LaneScratch::default());
}

fn with_lane_scratch<R>(f: impl FnOnce(&mut LaneScratch) -> R) -> R {
    LANE_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            f(&mut guard)
        } else {
            let mut fallback = LaneScratch::default();
            f(&mut fallback)
        }
    })
}

impl Program {
    /// Bit-exact structural equality (ignoring `id`, comparing float constants by bit pattern).
    pub(crate) fn exact_eq(&self, other: &Self) -> bool {
        self.n_slots == other.n_slots
            && self.n_vals == other.n_vals
            && self.n_aux == other.n_aux
            && self.has_select_batch == other.has_select_batch
            && self.hoist_inv_div == other.hoist_inv_div
            && self.constants.len() == other.constants.len()
            && self
                .constants
                .iter()
                .zip(&other.constants)
                .all(|(a, b)| a.to_bits() == b.to_bits())
            && self.batches == other.batches
    }

    /// Number of non-constant value rows (input slots plus computed intermediates).
    pub(crate) const fn n_dynamic(&self) -> usize {
        self.n_vals - self.constants.len()
    }

    /// Map a value position `pos` in `0..self.n_vals` to its `SoA` row in `0..self.n_dynamic()`,
    /// or `None` if `pos` is a program constant.
    #[inline]
    pub(crate) const fn dyn_row(&self, pos: usize) -> Option<usize> {
        let n_const = self.constants.len();
        if pos < self.n_slots {
            Some(pos)
        } else if pos < self.n_slots + n_const {
            None
        } else {
            Some(pos - n_const)
        }
    }

    /// Read position `pos` across `k` lanes from `vals_soa` (or `self.constants`).
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn read_soa<'a>(&self, vals_soa: &'a [f64], k: usize, pos: usize) -> Operand<'a> {
        match self.dyn_row(pos) {
            Some(row) => Operand::Slice(&vals_soa[row * k..(row + 1) * k]),
            None => Operand::Same(self.constants[pos - self.n_slots]),
        }
    }

    /// Read position `pos` across `k` lanes as a slice, materializing constants into `buf`.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn slice_soa<'a>(
        &self,
        vals_soa: &'a [f64],
        k: usize,
        pos: usize,
        buf: &'a mut Vec<f64>,
    ) -> &'a [f64] {
        if let Some(row) = self.dyn_row(pos) {
            &vals_soa[row * k..(row + 1) * k]
        } else {
            buf.clear();
            buf.resize(k, self.constants[pos - self.n_slots]);
            buf
        }
    }

    /// Execute `self` across `k` active lanes in `SoA` layout.
    ///
    /// On entry, `vals_soa[s * k..(s + 1) * k]` holds slot `s` for `s in 0..self.n_slots`,
    /// `vals_soa.len() == self.n_dynamic() * k`, and `aux_soa.len() == self.n_aux * k`.
    #[allow(clippy::inline_always, clippy::too_many_lines)]
    #[inline(always)]
    fn forward_lanes<const FMA: bool>(
        &self,
        k: usize,
        vals_soa: &mut [f64],
        aux_soa: &mut [f64],
        ls: &mut LaneScratch,
    ) {
        debug_assert_eq!(vals_soa.len(), self.n_dynamic() * k);
        debug_assert_eq!(aux_soa.len(), self.n_aux * k);
        for batch in &self.batches {
            match &batch.op {
                Op::Steps(steps) => {
                    for (at, step) in (batch.out..).zip(steps) {
                        let out_row = self.dyn_row(at).expect("computed node is dynamic");
                        let (done, rest) = vals_soa.split_at_mut(out_row * k);
                        let out = &mut rest[..k];
                        self.forward_one_op::<FMA>(
                            step.op,
                            step.a as usize,
                            step.b as usize,
                            None,
                            k,
                            done,
                            out,
                            &mut ls.ta,
                            &mut ls.tb,
                        );
                    }
                }
                Op::Un(op, a) => {
                    let has_aux = matches!(op, UnOp::Softplus | UnOp::Sigmoid);
                    for j in 0..batch.n {
                        let at = batch.out + j;
                        let out_row = self.dyn_row(at).expect("computed node is dynamic");
                        let (done, rest) = vals_soa.split_at_mut(out_row * k);
                        let out = &mut rest[..k];
                        let aux_slice = has_aux
                            .then(|| &mut aux_soa[(batch.aux + j) * k..(batch.aux + j + 1) * k]);
                        self.forward_one_op::<FMA>(
                            OpKind::Un(*op),
                            index_pos(a, j),
                            0,
                            aux_slice,
                            k,
                            done,
                            out,
                            &mut ls.ta,
                            &mut ls.tb,
                        );
                    }
                }
                Op::Tanh(a) => {
                    for j in 0..batch.n {
                        let at = batch.out + j;
                        let out_row = self.dyn_row(at).expect("computed node is dynamic");
                        let (done, rest) = vals_soa.split_at_mut(out_row * k);
                        let out = &mut rest[..k];
                        let x = self.slice_soa(done, k, index_pos(a, j), &mut ls.ta);
                        // SAFETY: `FMA == true` only inside `wide` (`avx2,fma`).
                        unsafe { vmath_tanh_inlined::<FMA>(x, out) };
                    }
                }
                Op::Bin(BinOp::LogAddExp, a, b) => {
                    for j in 0..batch.n {
                        let at = batch.out + j;
                        let out_row = self.dyn_row(at).expect("computed node is dynamic");
                        let (done, rest) = vals_soa.split_at_mut(out_row * k);
                        let out = &mut rest[..k];
                        let xa = self.slice_soa(done, k, index_pos(a, j), &mut ls.ta);
                        let xb = self.slice_soa(done, k, index_pos(b, j), &mut ls.tb);
                        let (da_block, db_block) = aux_soa
                            [batch.aux * k..(batch.aux + 2 * batch.n) * k]
                            .split_at_mut(batch.n * k);
                        // SAFETY: `FMA == true` only inside `wide` (`avx2,fma`).
                        unsafe {
                            vmath_log_add_exp_inlined::<FMA>(
                                xa,
                                xb,
                                out,
                                &mut da_block[j * k..(j + 1) * k],
                                &mut db_block[j * k..(j + 1) * k],
                            );
                        }
                    }
                }
                Op::Bin(op, a, b) => {
                    for j in 0..batch.n {
                        let at = batch.out + j;
                        let out_row = self.dyn_row(at).expect("computed node is dynamic");
                        let (done, rest) = vals_soa.split_at_mut(out_row * k);
                        let out = &mut rest[..k];
                        self.forward_one_op::<FMA>(
                            OpKind::Bin(*op),
                            index_pos(a, j),
                            index_pos(b, j),
                            None,
                            k,
                            done,
                            out,
                            &mut ls.ta,
                            &mut ls.tb,
                        );
                    }
                }
                Op::Map(map, args) => {
                    if matches!(**map, ArrayMap::Hypot) {
                        let out_row = self.dyn_row(batch.out).expect("computed node is dynamic");
                        let (done, rest) = vals_soa.split_at_mut(out_row * k);
                        let out = &mut rest[..k];
                        let xa = self.slice_soa(done, k, index_pos(args, 0), &mut ls.ta);
                        let xb = self.slice_soa(done, k, index_pos(args, 1), &mut ls.tb);
                        // SAFETY: `FMA == true` only inside `wide` (`avx2,fma`).
                        unsafe { vmath_hypot_inlined::<FMA>(xa, xb, out) };
                    } else {
                        self.forward_map_lanes(batch, map, args, None, k, vals_soa, aux_soa, ls);
                    }
                }
                Op::Map2(map, a, b) => {
                    self.forward_map_lanes(batch, map, a, Some(b), k, vals_soa, aux_soa, ls);
                }
                Op::SelectBatch {
                    cmp,
                    lhs,
                    rhs,
                    then_v,
                    else_v,
                } => {
                    let n = batch.n;
                    for j in 0..n {
                        let out_row = self
                            .dyn_row(batch.out + j)
                            .expect("computed node is dynamic");
                        let a_pos = index_pos(lhs, j);
                        let b_pos = index_pos(rhs, j);
                        let t_pos = index_pos(then_v, j);
                        let e_pos = index_pos(else_v, j);
                        for l in 0..k {
                            let av = self.val_at(vals_soa, k, a_pos, l);
                            let bv = self.val_at(vals_soa, k, b_pos, l);
                            vals_soa[out_row * k + l] = if av.is_nan() || bv.is_nan() {
                                f64::NAN
                            } else if cmp.eval(av, bv) {
                                self.val_at(vals_soa, k, t_pos, l)
                            } else {
                                self.val_at(vals_soa, k, e_pos, l)
                            };
                        }
                    }
                }
                Op::CondBranchBatch {
                    branch,
                    cols,
                    n_lanes,
                } => {
                    let nw = branch.batch_work_len(*n_lanes);
                    let n_in = (2 + branch.n_captured) * *n_lanes;
                    let n_out = branch.n_out * *n_lanes;
                    ls.lane_in.resize(n_in, 0.0);
                    ls.lane_out.resize(n_out, 0.0);
                    for l in 0..k {
                        for (c, col) in cols.iter().enumerate() {
                            for inner_l in 0..*n_lanes {
                                let pos = index_pos(col, inner_l);
                                ls.lane_in[c * *n_lanes + inner_l] =
                                    self.val_at(vals_soa, k, pos, l);
                            }
                        }
                        branch.forward_batch_flat(
                            *n_lanes,
                            &ls.lane_in[..n_in],
                            &mut ls.lane_out[..n_out],
                            &mut aux_soa[batch.aux * k + l * nw..batch.aux * k + (l + 1) * nw],
                        );
                        for o in 0..n_out {
                            let row = self
                                .dyn_row(batch.out + o)
                                .expect("computed node is dynamic");
                            vals_soa[row * k + l] = ls.lane_out[o];
                        }
                    }
                }
            }
        }
    }

    /// Returns `true` iff any of the `k` active `SoA` lanes in this sub-program failed an
    /// [`UnOp::AssertPosFinite`] domain guard (recursing into any nested taken sub-programs).
    #[must_use]
    pub(crate) fn has_failed_pos_finite_guard_soa(
        &self,
        k: usize,
        vals_soa: &[f64],
        aux_soa: &[f64],
    ) -> bool {
        if k == 0 {
            return false;
        }
        for b in &self.batches {
            match &b.op {
                Op::Un(UnOp::AssertPosFinite, _) => {
                    for j in 0..b.n {
                        let row = self.dyn_row(b.out + j).expect("computed node is dynamic");
                        if vals_soa[row * k..(row + 1) * k]
                            .iter()
                            .any(|v| !v.is_finite())
                        {
                            return true;
                        }
                    }
                }
                Op::Un(_, _) | Op::Tanh(_) | Op::Bin(_, _, _) | Op::SelectBatch { .. } => {}
                Op::Steps(steps) => {
                    for (j, s) in steps.iter().enumerate() {
                        if matches!(s.op, OpKind::Un(UnOp::AssertPosFinite)) {
                            let row = self.dyn_row(b.out + j).expect("computed node is dynamic");
                            if vals_soa[row * k..(row + 1) * k]
                                .iter()
                                .any(|v| !v.is_finite())
                            {
                                return true;
                            }
                        }
                    }
                }
                Op::Map(map, _) | Op::Map2(map, _, _) => {
                    let nw = map.n_work();
                    for l in 0..k {
                        if map.has_failed_pos_finite_guard(
                            &aux_soa[b.aux * k + l * nw..b.aux * k + (l + 1) * nw],
                        ) {
                            return true;
                        }
                    }
                }
                Op::CondBranchBatch {
                    branch, n_lanes, ..
                } => {
                    let nw = branch.batch_work_len(*n_lanes);
                    for l in 0..k {
                        if branch.has_failed_pos_finite_guard_batch(
                            *n_lanes,
                            &aux_soa[b.aux * k + l * nw..b.aux * k + (l + 1) * nw],
                        ) {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    #[allow(clippy::inline_always, clippy::too_many_arguments)]
    #[inline(always)]
    fn forward_one_op<const FMA: bool>(
        &self,
        op: OpKind,
        a_pos: usize,
        b_pos: usize,
        aux_out: Option<&mut [f64]>,
        k: usize,
        done: &[f64],
        out: &mut [f64],
        ta: &mut Vec<f64>,
        tb: &mut Vec<f64>,
    ) {
        match op {
            OpKind::Un(uop) => {
                let a = self.slice_soa(done, k, a_pos, ta);
                let (x, none) = (Operand::Slice(a), Operand::Same(0.0));
                match uop {
                    UnOp::Exp => {
                        // SAFETY: `FMA == true` only inside `wide` (`avx2,fma`).
                        unsafe { vmath_exp_inlined::<FMA>(a, out) };
                    }
                    UnOp::Ln => {
                        // SAFETY: `FMA == true` only inside `wide` (`avx2,fma`).
                        unsafe { vmath_ln_inlined::<FMA>(a, out) };
                    }
                    UnOp::Ln1p => {
                        // SAFETY: `FMA == true` only inside `wide` (`avx2,fma`).
                        unsafe { vmath_ln1p_inlined::<FMA>(a, out) };
                    }
                    UnOp::Log1pSq => {
                        // SAFETY: `FMA == true` only inside `wide` (`avx2,fma`).
                        unsafe { vmath_log1p_sq_inlined::<FMA>(a, out) };
                    }
                    UnOp::NormalLcdf => {
                        // SAFETY: `FMA == true` only inside `wide` (`avx2,fma`).
                        unsafe { vmath_normal_lcdf_inlined::<FMA>(a, out) };
                    }
                    UnOp::NormalLccdf => {
                        // SAFETY: `FMA == true` only inside `wide` (`avx2,fma`).
                        unsafe { vmath_normal_lccdf_inlined::<FMA>(a, out) };
                    }
                    UnOp::Erf => {
                        // SAFETY: `FMA == true` only inside `wide` (`avx2,fma`).
                        unsafe { vmath_erf_inlined::<FMA>(a, out) };
                    }
                    UnOp::Lgamma => {
                        // SAFETY: `FMA == true` only inside `wide` (`avx2,fma`).
                        unsafe { vmath_lgamma_inlined::<FMA>(a, out) };
                    }
                    UnOp::Expm1 => {
                        // SAFETY: `FMA == true` only inside `wide` (`avx2,fma`).
                        unsafe { vmath_expm1_inlined::<FMA>(a, out) };
                    }
                    UnOp::Softplus => {
                        if let Some(d) = aux_out {
                            softplus_with_subnormal_tail::<FMA>(a, out, d);
                        } else {
                            tb.resize(k, 0.0);
                            softplus_with_subnormal_tail::<FMA>(a, out, tb);
                        }
                    }
                    UnOp::Sigmoid => {
                        if let Some(d) = aux_out {
                            sigmoid_with_subnormal_tail::<FMA>(a, out, d);
                        } else {
                            tb.resize(k, 0.0);
                            sigmoid_with_subnormal_tail::<FMA>(a, out, tb);
                        }
                    }
                    UnOp::Neg => vmath::zip_with_inlined(|v, _| -v, x, none, out),
                    UnOp::Abs => vmath::zip_with_inlined(|v, _| v.abs(), x, none, out),
                    UnOp::Square => vmath::zip_with_inlined(|v, _| v * v, x, none, out),
                    UnOp::Sqrt => vmath::zip_with_inlined(|v, _| v.sqrt(), x, none, out),
                    UnOp::Recip => vmath::zip_with_inlined(|v, _| 1.0 / v, x, none, out),
                    UnOp::AssertPosFinite => vmath::zip_with_inlined(
                        |v, _| {
                            if v > 0.0 && v.is_finite() {
                                0.0
                            } else {
                                f64::NAN
                            }
                        },
                        x,
                        none,
                        out,
                    ),
                    _ => {
                        for (o, xi) in out.iter_mut().zip(a) {
                            *o = apply_un(uop, xi);
                        }
                    }
                }
            }
            OpKind::Tanh => {
                let a = self.slice_soa(done, k, a_pos, ta);
                // SAFETY: `FMA == true` only inside `wide` (`avx2,fma`).
                unsafe { vmath_tanh_inlined::<FMA>(a, out) };
            }
            OpKind::Bin(bop) => {
                let a = self.read_soa(done, k, a_pos);
                let b = self.read_soa(done, k, b_pos);
                match bop {
                    BinOp::Add => vmath::zip_with_inlined(|x, y| x + y, a, b, out),
                    BinOp::Sub => vmath::zip_with_inlined(|x, y| x - y, a, b, out),
                    BinOp::Mul => vmath::zip_with_inlined(|x, y| x * y, a, b, out),
                    BinOp::Div => {
                        if self.hoist_inv_div
                            && let Operand::Same(c) = b
                        {
                            let inv_c = 1.0 / c;
                            if c.is_normal() && inv_c.is_normal() {
                                vmath::zip_with_inlined(
                                    |x, _| x * inv_c,
                                    a,
                                    Operand::Same(0.0),
                                    out,
                                );
                                if inv_c.abs() > 1.0 && !numenomics_core::simd::all_finite(out) {
                                    match a {
                                        Operand::Slice(xs) => {
                                            for (o, &x) in out.iter_mut().zip(xs) {
                                                if o.is_infinite() && x.is_finite() {
                                                    *o = x / c;
                                                }
                                            }
                                        }
                                        Operand::Same(x) => {
                                            if x.is_finite()
                                                && out.first().is_some_and(|o| o.is_infinite())
                                            {
                                                out.fill(x / c);
                                            }
                                        }
                                    }
                                }
                            } else {
                                vmath::zip_with_inlined(|x, y| x / y, a, b, out);
                            }
                        } else {
                            vmath::zip_with_inlined(|x, y| x / y, a, b, out);
                        }
                    }
                    BinOp::Max => vmath::zip_with_inlined(
                        |x, y| {
                            if x.is_nan() || y.is_nan() {
                                f64::NAN
                            } else if x >= y {
                                x
                            } else {
                                y
                            }
                        },
                        a,
                        b,
                        out,
                    ),
                    BinOp::Min => vmath::zip_with_inlined(
                        |x, y| {
                            if x.is_nan() || y.is_nan() {
                                f64::NAN
                            } else if x <= y {
                                x
                            } else {
                                y
                            }
                        },
                        a,
                        b,
                        out,
                    ),
                    BinOp::LogDiffExp => {
                        let xa = self.slice_soa(done, k, a_pos, ta);
                        let xb = self.slice_soa(done, k, b_pos, tb);
                        // SAFETY: `FMA == true` only inside `wide` (`avx2,fma`).
                        unsafe { vmath_log_diff_exp_inlined::<FMA>(xa, xb, out) };
                    }
                    BinOp::LogAddExp => {
                        vmath::zip_with_inlined(|x, y| apply_bin(bop, x, y), a, b, out);
                    }
                    BinOp::Log1pSqDiv => {
                        // SAFETY: `FMA == true` only inside `wide` (`avx2,fma`).
                        unsafe { vmath_log1p_sq_div_inlined::<FMA>(a, b, out) };
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_map_lanes(
        &self,
        batch: &Batch,
        map: &ArrayMap,
        a: &Index,
        b: Option<&Index>,
        k: usize,
        vals_soa: &mut [f64],
        aux_soa: &mut [f64],
        ls: &mut LaneScratch,
    ) {
        let n_in = map.n_in();
        let n_out = map.n_out();
        let nw = map.n_work();
        ls.lane_in.resize(n_in, 0.0);
        ls.lane_out.resize(n_out, 0.0);
        let na = map.pair_lens().map_or(n_in, |(na, _)| na);
        for l in 0..k {
            for j in 0..na {
                ls.lane_in[j] = self.val_at(vals_soa, k, index_pos(a, j), l);
            }
            if let Some(b_idx) = b {
                for j in 0..(n_in - na) {
                    ls.lane_in[na + j] = self.val_at(vals_soa, k, index_pos(b_idx, j), l);
                }
            }
            map.forward(
                &ls.lane_in[..n_in],
                &mut ls.lane_out[..n_out],
                &mut aux_soa[batch.aux * k + l * nw..batch.aux * k + (l + 1) * nw],
            );
            for o in 0..n_out {
                let row = self
                    .dyn_row(batch.out + o)
                    .expect("computed node is dynamic");
                vals_soa[row * k + l] = ls.lane_out[o];
            }
        }
    }

    #[inline]
    fn val_at(&self, vals_soa: &[f64], k: usize, pos: usize, lane: usize) -> f64 {
        match self.dyn_row(pos) {
            Some(row) => vals_soa[row * k + lane],
            None => self.constants[pos - self.n_slots],
        }
    }

    /// Reverse pass matching [`Self::forward_lanes`] across `k` active lanes in `SoA` layout.
    ///
    /// On entry, `adj_soa` has length `self.n_dynamic() * k` with output adjoints seeded.
    /// On exit, `adj_soa[s * k..(s + 1) * k]` holds the accumulated adjoints for slot `s`.
    #[allow(clippy::inline_always, clippy::too_many_lines)]
    #[inline(always)]
    fn reverse_lanes<const FMA: bool, const HAS_SELECT: bool>(
        &self,
        k: usize,
        vals_soa: &[f64],
        aux_soa: &mut [f64],
        adj_soa: &mut [f64],
        ls: &mut LaneScratch,
    ) {
        debug_assert_eq!(vals_soa.len(), self.n_dynamic() * k);
        debug_assert_eq!(aux_soa.len(), self.n_aux * k);
        debug_assert_eq!(adj_soa.len(), self.n_dynamic() * k);
        for batch in self.batches.iter().rev() {
            match &batch.op {
                Op::Steps(steps) => {
                    for (at, step) in (batch.out..batch.out + batch.n).zip(steps).rev() {
                        let out_row = self.dyn_row(at).expect("computed node is dynamic");
                        let (done_adj, rest_adj) = adj_soa.split_at_mut(out_row * k);
                        let g = &rest_adj[..k];
                        if g.iter().all(|&v| v == 0.0) {
                            continue;
                        }
                        let out = &vals_soa[out_row * k..(out_row + 1) * k];
                        self.reverse_one_op::<FMA, HAS_SELECT>(
                            step.op,
                            step.a as usize,
                            step.b as usize,
                            None,
                            k,
                            vals_soa,
                            out,
                            g,
                            done_adj,
                            &mut ls.ta,
                            &mut ls.tb,
                            &mut ls.tc,
                        );
                    }
                }
                Op::Un(op, a) => {
                    let has_aux = matches!(op, UnOp::Softplus | UnOp::Sigmoid);
                    for j in (0..batch.n).rev() {
                        let at = batch.out + j;
                        let out_row = self.dyn_row(at).expect("computed node is dynamic");
                        let (done_adj, rest_adj) = adj_soa.split_at_mut(out_row * k);
                        let g = &rest_adj[..k];
                        if g.iter().all(|&v| v == 0.0) {
                            continue;
                        }
                        let out = &vals_soa[out_row * k..(out_row + 1) * k];
                        let aux_slice =
                            has_aux.then(|| &aux_soa[(batch.aux + j) * k..(batch.aux + j + 1) * k]);
                        self.reverse_one_op::<FMA, HAS_SELECT>(
                            OpKind::Un(*op),
                            index_pos(a, j),
                            0,
                            aux_slice,
                            k,
                            vals_soa,
                            out,
                            g,
                            done_adj,
                            &mut ls.ta,
                            &mut ls.tb,
                            &mut ls.tc,
                        );
                    }
                }
                Op::Tanh(a) => {
                    for j in (0..batch.n).rev() {
                        let at = batch.out + j;
                        let out_row = self.dyn_row(at).expect("computed node is dynamic");
                        let (done_adj, rest_adj) = adj_soa.split_at_mut(out_row * k);
                        let g = &rest_adj[..k];
                        if g.iter().all(|&v| v == 0.0) {
                            continue;
                        }
                        if let Some(a_row) = self.dyn_row(index_pos(a, j)) {
                            let out = &vals_soa[out_row * k..(out_row + 1) * k];
                            let dst = &mut done_adj[a_row * k..(a_row + 1) * k];
                            if HAS_SELECT && !numenomics_core::simd::all_finite(out) {
                                for i in 0..k {
                                    if g[i] != 0.0 {
                                        dst[i] += g[i] * madd_fma::<FMA>(-out[i], out[i], 1.0);
                                    }
                                }
                            } else {
                                vmath::add_tanh_grad_inlined::<FMA>(dst, g, out);
                            }
                        }
                    }
                }
                Op::Bin(BinOp::LogAddExp, a, b) => {
                    let (da_block, db_block) =
                        aux_soa[batch.aux * k..(batch.aux + 2 * batch.n) * k].split_at(batch.n * k);
                    for j in (0..batch.n).rev() {
                        let at = batch.out + j;
                        let out_row = self.dyn_row(at).expect("computed node is dynamic");
                        let (done_adj, rest_adj) = adj_soa.split_at_mut(out_row * k);
                        let g = &rest_adj[..k];
                        if g.iter().all(|&v| v == 0.0) {
                            continue;
                        }
                        if let Some(a_row) = self.dyn_row(index_pos(a, j)) {
                            let da = &da_block[j * k..(j + 1) * k];
                            let dst = &mut done_adj[a_row * k..(a_row + 1) * k];
                            if HAS_SELECT && !numenomics_core::simd::all_finite(da) {
                                add_product_nonzero_g(dst, g, Operand::Slice(da));
                            } else {
                                vmath::add_product_inlined::<FMA>(dst, g, Operand::Slice(da));
                            }
                        }
                        if let Some(b_row) = self.dyn_row(index_pos(b, j)) {
                            let db = &db_block[j * k..(j + 1) * k];
                            let dst = &mut done_adj[b_row * k..(b_row + 1) * k];
                            if HAS_SELECT && !numenomics_core::simd::all_finite(db) {
                                add_product_nonzero_g(dst, g, Operand::Slice(db));
                            } else {
                                vmath::add_product_inlined::<FMA>(dst, g, Operand::Slice(db));
                            }
                        }
                    }
                }
                Op::Bin(op, a, b) => {
                    for j in (0..batch.n).rev() {
                        let at = batch.out + j;
                        let out_row = self.dyn_row(at).expect("computed node is dynamic");
                        let (done_adj, rest_adj) = adj_soa.split_at_mut(out_row * k);
                        let g = &rest_adj[..k];
                        if g.iter().all(|&v| v == 0.0) {
                            continue;
                        }
                        let out = &vals_soa[out_row * k..(out_row + 1) * k];
                        self.reverse_one_op::<FMA, HAS_SELECT>(
                            OpKind::Bin(*op),
                            index_pos(a, j),
                            index_pos(b, j),
                            None,
                            k,
                            vals_soa,
                            out,
                            g,
                            done_adj,
                            &mut ls.ta,
                            &mut ls.tb,
                            &mut ls.tc,
                        );
                    }
                }
                Op::Map(map, args) => {
                    if matches!(**map, ArrayMap::Hypot) {
                        let out_row = self.dyn_row(batch.out).expect("computed node is dynamic");
                        let (done_adj, rest_adj) = adj_soa.split_at_mut(out_row * k);
                        let g = &rest_adj[..k];
                        if g.iter().all(|&v| v == 0.0) {
                            continue;
                        }
                        let out = &vals_soa[out_row * k..(out_row + 1) * k];
                        let a_pos = index_pos(args, 0);
                        let b_pos = index_pos(args, 1);
                        let xa = self.slice_soa(vals_soa, k, a_pos, &mut ls.ta);
                        let xb = self.slice_soa(vals_soa, k, b_pos, &mut ls.tb);
                        ls.tc.clear();
                        ls.tc.resize(2 * k, 0.0);
                        let (ga, gb) = ls.tc.split_at_mut(k);
                        if HAS_SELECT
                            && (!numenomics_core::simd::all_finite(xa)
                                || !numenomics_core::simd::all_finite(xb)
                                || !numenomics_core::simd::all_finite(out))
                        {
                            for i in 0..k {
                                if g[i] != 0.0 && out[i] != 0.0 {
                                    ga[i] = g[i] * (xa[i] / out[i]);
                                    gb[i] = g[i] * (xb[i] / out[i]);
                                }
                            }
                        } else {
                            // SAFETY: `FMA == true` only inside `wide` (`avx2,fma`).
                            unsafe { vmath_hypot_grad_inlined::<FMA>(xa, xb, out, g, ga, gb) };
                        }
                        if let Some(a_row) = self.dyn_row(a_pos) {
                            add_slice_inlined::<FMA>(&mut done_adj[a_row * k..(a_row + 1) * k], ga);
                        }
                        if let Some(b_row) = self.dyn_row(b_pos) {
                            add_slice_inlined::<FMA>(&mut done_adj[b_row * k..(b_row + 1) * k], gb);
                        }
                    } else {
                        self.reverse_map_lanes(
                            batch, map, args, None, k, vals_soa, aux_soa, adj_soa, ls,
                        );
                    }
                }
                Op::Map2(map, a, b) => {
                    self.reverse_map_lanes(
                        batch,
                        map,
                        a,
                        Some(b),
                        k,
                        vals_soa,
                        aux_soa,
                        adj_soa,
                        ls,
                    );
                }
                Op::SelectBatch {
                    cmp,
                    lhs,
                    rhs,
                    then_v,
                    else_v,
                } => {
                    let n = batch.n;
                    for j in 0..n {
                        let out_row = self
                            .dyn_row(batch.out + j)
                            .expect("computed node is dynamic");
                        let a_pos = index_pos(lhs, j);
                        let b_pos = index_pos(rhs, j);
                        let t_row = self.dyn_row(index_pos(then_v, j));
                        let e_row = self.dyn_row(index_pos(else_v, j));
                        if t_row.is_none() && e_row.is_none() {
                            continue;
                        }
                        for l in 0..k {
                            let gi = adj_soa[out_row * k + l];
                            if gi == 0.0 {
                                continue;
                            }
                            let av = self.val_at(vals_soa, k, a_pos, l);
                            let bv = self.val_at(vals_soa, k, b_pos, l);
                            if av.is_nan() || bv.is_nan() {
                                if let Some(tr) = t_row {
                                    adj_soa[tr * k + l] += f64::NAN;
                                }
                                if let Some(er) = e_row {
                                    adj_soa[er * k + l] += f64::NAN;
                                }
                            } else if cmp.eval(av, bv) {
                                if let Some(tr) = t_row {
                                    adj_soa[tr * k + l] += gi;
                                }
                            } else if let Some(er) = e_row {
                                adj_soa[er * k + l] += gi;
                            }
                        }
                    }
                }
                Op::CondBranchBatch {
                    branch,
                    cols,
                    n_lanes,
                } => {
                    let nw = branch.batch_work_len(*n_lanes);
                    let n_in = (2 + branch.n_captured) * *n_lanes;
                    let n_out = branch.n_out * *n_lanes;
                    ls.lane_gout.resize(n_out, 0.0);
                    ls.lane_gin.resize(n_in, 0.0);
                    for l in 0..k {
                        let mut any_nz = false;
                        for o in 0..n_out {
                            let row = self
                                .dyn_row(batch.out + o)
                                .expect("computed node is dynamic");
                            let v = adj_soa[row * k + l];
                            ls.lane_gout[o] = v;
                            any_nz |= v != 0.0;
                        }
                        if !any_nz {
                            continue;
                        }
                        ls.lane_gin[..n_in].fill(0.0);
                        branch.vjp_batch_flat(
                            *n_lanes,
                            &mut aux_soa[batch.aux * k + l * nw..batch.aux * k + (l + 1) * nw],
                            &ls.lane_gout[..n_out],
                            &mut ls.lane_gin[..n_in],
                        );
                        for (c, col) in cols.iter().enumerate().skip(2) {
                            for inner_l in 0..*n_lanes {
                                let pos = index_pos(col, inner_l);
                                if let Some(row) = self.dyn_row(pos) {
                                    adj_soa[row * k + l] += ls.lane_gin[c * *n_lanes + inner_l];
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[allow(
        clippy::inline_always,
        clippy::too_many_arguments,
        clippy::too_many_lines
    )]
    #[inline(always)]
    fn reverse_one_op<const FMA: bool, const HAS_SELECT: bool>(
        &self,
        op: OpKind,
        a_pos: usize,
        b_pos: usize,
        aux_in: Option<&[f64]>,
        k: usize,
        vals_soa: &[f64],
        out: &[f64],
        g: &[f64],
        done_adj: &mut [f64],
        ta: &mut Vec<f64>,
        tb: &mut Vec<f64>,
        tc: &mut Vec<f64>,
    ) {
        let one = Operand::Same(1.0);
        match op {
            OpKind::Un(uop) => {
                let Some(a_row) = self.dyn_row(a_pos) else {
                    return;
                };
                let dst = &mut done_adj[a_row * k..(a_row + 1) * k];
                let xa = &vals_soa[a_row * k..(a_row + 1) * k];
                match uop {
                    UnOp::Exp => {
                        if HAS_SELECT && !numenomics_core::simd::all_finite(out) {
                            add_product_nonzero_g(dst, g, Operand::Slice(out));
                        } else {
                            vmath::add_product_inlined::<FMA>(dst, g, Operand::Slice(out));
                        }
                    }
                    UnOp::Neg => vmath::add_product_inlined::<FMA>(dst, g, Operand::Same(-1.0)),
                    UnOp::Abs => {
                        if HAS_SELECT && !numenomics_core::simd::all_finite(xa) {
                            for i in 0..k {
                                if g[i] != 0.0 {
                                    let x = xa[i];
                                    if x > 0.0 {
                                        dst[i] += g[i];
                                    } else if x < 0.0 {
                                        dst[i] -= g[i];
                                    } else if x.is_nan() {
                                        dst[i] += f64::NAN;
                                    }
                                }
                            }
                        } else {
                            vmath::add_abs_grad_inlined::<FMA>(dst, g, xa);
                        }
                    }
                    UnOp::Square => {
                        if HAS_SELECT && !xa.iter().all(|v| (v + v).is_finite()) {
                            for i in 0..k {
                                if g[i] != 0.0 {
                                    dst[i] += g[i] * (xa[i] + xa[i]);
                                }
                            }
                        } else {
                            vmath::add_square_grad_inlined::<FMA>(dst, g, xa);
                        }
                    }
                    UnOp::Ln => {
                        if HAS_SELECT && !xa.iter().all(|&v| v != 0.0 && v.is_finite()) {
                            for i in 0..k {
                                if g[i] != 0.0 {
                                    dst[i] += g[i] / xa[i];
                                }
                            }
                        } else {
                            vmath::add_ln_grad_inlined::<FMA>(dst, g, xa);
                        }
                    }
                    UnOp::Log1pSq => {
                        if HAS_SELECT && !numenomics_core::simd::all_finite(xa) {
                            for i in 0..k {
                                if g[i] != 0.0 {
                                    dst[i] += g[i] * un_derivative(UnOp::Log1pSq, xa[i], out[i]);
                                }
                            }
                        } else {
                            vmath::add_log1p_sq_grad_inlined::<FMA>(dst, g, xa);
                        }
                    }
                    UnOp::Recip => {
                        if HAS_SELECT && !out.iter().all(|&v| (v * v).is_finite()) {
                            for i in 0..k {
                                if g[i] != 0.0 {
                                    dst[i] -= g[i] * out[i] * out[i];
                                }
                            }
                        } else {
                            vmath::add_recip_grad_inlined::<FMA>(dst, g, out);
                        }
                    }
                    UnOp::Sqrt => {
                        if HAS_SELECT && !out.iter().all(|&v| v != 0.0 && v.is_finite()) {
                            for i in 0..k {
                                if g[i] != 0.0 && out[i] != 0.0 {
                                    dst[i] += (0.5 * g[i]) / out[i];
                                }
                            }
                        } else {
                            vmath::add_sqrt_grad_inlined::<FMA>(dst, g, out);
                        }
                    }
                    UnOp::NormalLcdf => {
                        if HAS_SELECT
                            && (!numenomics_core::simd::all_finite(xa)
                                || !numenomics_core::simd::all_finite(out))
                        {
                            for i in 0..k {
                                if g[i] != 0.0 {
                                    dst[i] += g[i] * un_derivative(UnOp::NormalLcdf, xa[i], out[i]);
                                }
                            }
                        } else {
                            // SAFETY: `FMA == true` only inside `wide` (`avx2,fma`).
                            unsafe { vmath_add_normal_lcdf_grad_inlined::<FMA>(dst, g, xa, out) };
                        }
                    }
                    UnOp::NormalLccdf => {
                        if HAS_SELECT
                            && (!numenomics_core::simd::all_finite(xa)
                                || !numenomics_core::simd::all_finite(out))
                        {
                            for i in 0..k {
                                if g[i] != 0.0 {
                                    dst[i] +=
                                        g[i] * un_derivative(UnOp::NormalLccdf, xa[i], out[i]);
                                }
                            }
                        } else {
                            // SAFETY: `FMA == true` only inside `wide` (`avx2,fma`).
                            unsafe { vmath_add_normal_lccdf_grad_inlined::<FMA>(dst, g, xa, out) };
                        }
                    }
                    UnOp::Erf => {
                        if HAS_SELECT && !numenomics_core::simd::all_finite(xa) {
                            for i in 0..k {
                                if g[i] != 0.0 {
                                    dst[i] += g[i] * un_derivative(UnOp::Erf, xa[i], out[i]);
                                }
                            }
                        } else {
                            // SAFETY: `FMA == true` only inside `wide` (`avx2,fma`).
                            unsafe { vmath_add_erf_grad_inlined::<FMA>(dst, g, xa) };
                        }
                    }
                    UnOp::Lgamma => {
                        if HAS_SELECT && !numenomics_core::simd::all_finite(xa) {
                            for i in 0..k {
                                if g[i] != 0.0 {
                                    dst[i] += g[i] * un_derivative(UnOp::Lgamma, xa[i], out[i]);
                                }
                            }
                        } else {
                            // SAFETY: `FMA == true` only inside `wide` (`avx2,fma`).
                            unsafe { vmath_add_lgamma_grad_inlined::<FMA>(dst, g, xa) };
                        }
                    }
                    UnOp::AssertPosFinite => {
                        if out.iter().any(|v| !v.is_finite()) {
                            tb.clear();
                            tb.extend(xa.iter().zip(out).zip(g).map(|((&x, &v), &gi)| {
                                if gi == 0.0 {
                                    0.0
                                } else {
                                    un_derivative(UnOp::AssertPosFinite, x, v)
                                }
                            }));
                            vmath::add_product_inlined::<FMA>(dst, g, Operand::Slice(tb));
                        }
                    }
                    UnOp::Softplus | UnOp::Sigmoid if aux_in.is_some() => {
                        let aux_s = aux_in.expect("checked");
                        if HAS_SELECT && !numenomics_core::simd::all_finite(aux_s) {
                            add_product_nonzero_g(dst, g, Operand::Slice(aux_s));
                        } else {
                            vmath::add_product_inlined::<FMA>(dst, g, Operand::Slice(aux_s));
                        }
                    }
                    _ => {
                        tb.clear();
                        tb.extend(xa.iter().zip(out).zip(g).map(|((&x, &v), &gi)| {
                            if gi == 0.0 {
                                0.0
                            } else {
                                un_derivative(uop, x, v)
                            }
                        }));
                        vmath::add_product_inlined::<FMA>(dst, g, Operand::Slice(tb));
                    }
                }
            }
            OpKind::Tanh => {
                if let Some(a_row) = self.dyn_row(a_pos) {
                    let dst = &mut done_adj[a_row * k..(a_row + 1) * k];
                    if HAS_SELECT && !numenomics_core::simd::all_finite(out) {
                        for i in 0..k {
                            if g[i] != 0.0 {
                                dst[i] += g[i] * madd_fma::<FMA>(-out[i], out[i], 1.0);
                            }
                        }
                    } else {
                        vmath::add_tanh_grad_inlined::<FMA>(dst, g, out);
                    }
                }
            }
            OpKind::Bin(bop) => match bop {
                BinOp::Add => {
                    if let Some(a_row) = self.dyn_row(a_pos) {
                        add_slice_inlined::<FMA>(&mut done_adj[a_row * k..(a_row + 1) * k], g);
                    }
                    if let Some(b_row) = self.dyn_row(b_pos) {
                        add_slice_inlined::<FMA>(&mut done_adj[b_row * k..(b_row + 1) * k], g);
                    }
                }
                BinOp::Sub => {
                    if let Some(a_row) = self.dyn_row(a_pos) {
                        add_slice_inlined::<FMA>(&mut done_adj[a_row * k..(a_row + 1) * k], g);
                    }
                    if let Some(b_row) = self.dyn_row(b_pos) {
                        vmath::add_product_inlined::<FMA>(
                            &mut done_adj[b_row * k..(b_row + 1) * k],
                            g,
                            Operand::Same(-1.0),
                        );
                    }
                }
                BinOp::Mul => {
                    if let Some(a_row) = self.dyn_row(a_pos) {
                        let rhs = self.read_soa(vals_soa, k, b_pos);
                        let dst = &mut done_adj[a_row * k..(a_row + 1) * k];
                        if HAS_SELECT && !operand_all_finite(rhs) {
                            add_product_nonzero_g(dst, g, rhs);
                        } else {
                            vmath::add_product_inlined::<FMA>(dst, g, rhs);
                        }
                    }
                    if let Some(b_row) = self.dyn_row(b_pos) {
                        let lhs = self.read_soa(vals_soa, k, a_pos);
                        let dst = &mut done_adj[b_row * k..(b_row + 1) * k];
                        if HAS_SELECT && !operand_all_finite(lhs) {
                            add_product_nonzero_g(dst, g, lhs);
                        } else {
                            vmath::add_product_inlined::<FMA>(dst, g, lhs);
                        }
                    }
                }
                BinOp::Div => {
                    let y = self.read_soa(vals_soa, k, b_pos);
                    if HAS_SELECT
                        && (!operand_all_finite(y) || !numenomics_core::simd::all_finite(out))
                    {
                        for i in 0..k {
                            if g[i] == 0.0 {
                                continue;
                            }
                            let yi = match y {
                                Operand::Slice(s) => s[i],
                                Operand::Same(c) => c,
                            };
                            let t = g[i] / yi;
                            if let Some(a_row) = self.dyn_row(a_pos) {
                                done_adj[a_row * k + i] += t;
                            }
                            if let Some(b_row) = self.dyn_row(b_pos) {
                                done_adj[b_row * k + i] -= t * out[i];
                            }
                        }
                        return;
                    }
                    if self.hoist_inv_div
                        && let Operand::Same(yv) = y
                    {
                        let inv_y = 1.0 / yv;
                        if yv.is_normal() && inv_y.is_normal() {
                            if let Some(a_row) = self.dyn_row(a_pos) {
                                let dst = &mut done_adj[a_row * k..(a_row + 1) * k];
                                let lim = f64::MAX / inv_y.abs();
                                if inv_y.abs() <= 1.0
                                    || g.iter().all(|&gi| !gi.is_finite() || gi.abs() < lim)
                                {
                                    vmath::add_product_inlined::<FMA>(dst, g, Operand::Same(inv_y));
                                } else {
                                    for (d, &gi) in dst.iter_mut().zip(g) {
                                        if gi != 0.0 {
                                            *d += gi / yv;
                                        }
                                    }
                                }
                            }
                            return;
                        }
                    }
                    tb.resize(k, 0.0);
                    vmath::zip_with_inlined(
                        |gi, yi| if gi == 0.0 { 0.0 } else { gi / yi },
                        Operand::Slice(g),
                        y,
                        tb,
                    );
                    if let Some(a_row) = self.dyn_row(a_pos) {
                        add_slice_inlined::<FMA>(&mut done_adj[a_row * k..(a_row + 1) * k], tb);
                    }
                    if let Some(b_row) = self.dyn_row(b_pos) {
                        for t in tb.iter_mut() {
                            *t = -*t;
                        }
                        vmath::add_product_inlined::<FMA>(
                            &mut done_adj[b_row * k..(b_row + 1) * k],
                            tb,
                            Operand::Slice(out),
                        );
                    }
                }
                BinOp::Log1pSqDiv => {
                    let a_row = self.dyn_row(a_pos);
                    let b_row = self.dyn_row(b_pos);
                    if a_row.is_none() && b_row.is_none() {
                        return;
                    }
                    let xa = self.read_soa(vals_soa, k, a_pos);
                    let xb = self.read_soa(vals_soa, k, b_pos);
                    if HAS_SELECT {
                        let b_pos_finite = match xb {
                            Operand::Same(v) => v > 0.0 && v.is_finite(),
                            Operand::Slice(s) => s.iter().all(|&v| v > 0.0 && v.is_finite()),
                        };
                        if !operand_all_finite(xa)
                            || !b_pos_finite
                            || !numenomics_core::simd::all_finite(out)
                        {
                            for i in 0..k {
                                if g[i] == 0.0 {
                                    continue;
                                }
                                let ai = match xa {
                                    Operand::Slice(s) => s[i],
                                    Operand::Same(c) => c,
                                };
                                let bi = match xb {
                                    Operand::Slice(s) => s[i],
                                    Operand::Same(c) => c,
                                };
                                let (da, db) = bin_derivatives(BinOp::Log1pSqDiv, ai, bi);
                                if let Some(ar) = a_row {
                                    done_adj[ar * k + i] += g[i] * da;
                                }
                                if let Some(br) = b_row {
                                    done_adj[br * k + i] += g[i] * db;
                                }
                            }
                            return;
                        }
                    }
                    match (a_row, b_row) {
                        (Some(ar), None) => {
                            vmath::add_log1p_sq_div_grad_inlined::<FMA>(
                                Some(&mut done_adj[ar * k..(ar + 1) * k]),
                                None,
                                None,
                                g,
                                xa,
                                xb,
                            );
                        }
                        (None, Some(br)) => {
                            vmath::add_log1p_sq_div_grad_inlined::<FMA>(
                                None,
                                Some(&mut done_adj[br * k..(br + 1) * k]),
                                None,
                                g,
                                xa,
                                xb,
                            );
                        }
                        (Some(ar), Some(br)) => {
                            tb.clear();
                            tb.resize(2 * k, 0.0);
                            let (da, db) = tb.split_at_mut(k);
                            vmath::add_log1p_sq_div_grad_inlined::<FMA>(
                                Some(da),
                                Some(db),
                                None,
                                g,
                                xa,
                                xb,
                            );
                            add_slice_inlined::<FMA>(&mut done_adj[ar * k..(ar + 1) * k], da);
                            add_slice_inlined::<FMA>(&mut done_adj[br * k..(br + 1) * k], db);
                        }
                        (None, None) => {}
                    }
                }
                BinOp::LogAddExp | BinOp::LogDiffExp | BinOp::Max | BinOp::Min => {
                    let xa = self.slice_soa(vals_soa, k, a_pos, ta);
                    let xb = self.slice_soa(vals_soa, k, b_pos, tc);
                    tb.clear();
                    tb.resize(2 * k, 0.0);
                    let (da, db) = tb.split_at_mut(k);
                    for i in 0..k {
                        if g[i] != 0.0 {
                            let (p, q) = bin_derivatives(bop, xa[i], xb[i]);
                            da[i] = g[i] * p;
                            db[i] = g[i] * q;
                        }
                    }
                    if let Some(a_row) = self.dyn_row(a_pos) {
                        vmath::add_product_inlined::<FMA>(
                            &mut done_adj[a_row * k..(a_row + 1) * k],
                            da,
                            one,
                        );
                    }
                    if let Some(b_row) = self.dyn_row(b_pos) {
                        vmath::add_product_inlined::<FMA>(
                            &mut done_adj[b_row * k..(b_row + 1) * k],
                            db,
                            one,
                        );
                    }
                }
            },
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn reverse_map_lanes(
        &self,
        batch: &Batch,
        map: &ArrayMap,
        a: &Index,
        b: Option<&Index>,
        k: usize,
        vals_soa: &[f64],
        aux_soa: &mut [f64],
        adj_soa: &mut [f64],
        ls: &mut LaneScratch,
    ) {
        let n_in = map.n_in();
        let n_out = map.n_out();
        let nw = map.n_work();
        ls.lane_in.resize(n_in, 0.0);
        ls.lane_out.resize(n_out, 0.0);
        ls.lane_gout.resize(n_out, 0.0);
        ls.lane_gin.resize(n_in, 0.0);
        let na = map.pair_lens().map_or(n_in, |(na, _)| na);
        for l in 0..k {
            let mut any_nz = false;
            for o in 0..n_out {
                let row = self
                    .dyn_row(batch.out + o)
                    .expect("computed node is dynamic");
                let v = adj_soa[row * k + l];
                ls.lane_gout[o] = v;
                any_nz |= v != 0.0;
                ls.lane_out[o] = vals_soa[row * k + l];
            }
            if !any_nz {
                continue;
            }
            for j in 0..na {
                ls.lane_in[j] = self.val_at(vals_soa, k, index_pos(a, j), l);
            }
            if let Some(b_idx) = b {
                for j in 0..(n_in - na) {
                    ls.lane_in[na + j] = self.val_at(vals_soa, k, index_pos(b_idx, j), l);
                }
            }
            ls.lane_gin[..n_in].fill(0.0);
            map.vjp(
                &ls.lane_in[..n_in],
                &ls.lane_out[..n_out],
                &mut aux_soa[batch.aux * k + l * nw..batch.aux * k + (l + 1) * nw],
                &mut ls.lane_gout[..n_out],
                &mut ls.lane_gin[..n_in],
            );
            for j in 0..na {
                if let Some(row) = self.dyn_row(index_pos(a, j)) {
                    adj_soa[row * k + l] += ls.lane_gin[j];
                }
            }
            if let Some(b_idx) = b {
                for j in 0..(n_in - na) {
                    if let Some(row) = self.dyn_row(index_pos(b_idx, j)) {
                        adj_soa[row * k + l] += ls.lane_gin[na + j];
                    }
                }
            }
        }
    }
}

impl CondBranch {
    /// Bit-exact structural equality for plate-batch grouping.
    pub(crate) fn exact_eq(&self, other: &Self) -> bool {
        self.cmp == other.cmp
            && self.n_captured == other.n_captured
            && self.n_out == other.n_out
            && self.then_out == other.then_out
            && self.else_out == other.else_out
            && self.then_prog.exact_eq(&other.then_prog)
            && self.else_prog.exact_eq(&other.else_prog)
    }

    /// Length of the `work` buffer needed to evaluate `n_lanes` instances of `self` in `SoA` layout.
    pub(crate) const fn batch_work_len(&self, n_lanes: usize) -> usize {
        let then_stride = self.then_prog.n_dynamic() + self.then_prog.n_aux();
        let else_stride = self.else_prog.n_dynamic() + self.else_prog.n_aux();
        let stride = if then_stride > else_stride {
            then_stride
        } else {
            else_stride
        };
        n_lanes * (1 + stride)
    }

    /// Batched forward pass reading each column through its own [`Index`] (zero-copy for `Run`/`Same`),
    /// compiled for AVX2+FMA when `FMA` is true without bloating `Program::run`.
    ///
    /// # Safety
    /// When `FMA` is `true` on `x86_64`, the caller must have confirmed AVX2 + FMA CPU support.
    pub(super) unsafe fn forward_batch_cols_with_scratch<const FMA: bool>(
        &self,
        cols: &[Index],
        n_lanes: usize,
        done: &[f64],
        out: &mut [f64],
        work: &mut [f64],
        ls: &mut LaneScratch,
    ) {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        if FMA {
            #[target_feature(enable = "avx2,fma")]
            fn wide(
                br: &CondBranch,
                cols: &[Index],
                n_lanes: usize,
                done: &[f64],
                out: &mut [f64],
                work: &mut [f64],
                ls: &mut LaneScratch,
            ) {
                br.forward_batch_cols_inner::<true>(cols, n_lanes, done, out, work, ls);
            }
            // SAFETY: caller only passes `FMA = true` after confirming AVX2 + FMA.
            unsafe { wide(self, cols, n_lanes, done, out, work, ls) };
            return;
        }
        self.forward_batch_cols_inner::<false>(cols, n_lanes, done, out, work, ls);
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn forward_batch_cols_inner<const FMA: bool>(
        &self,
        cols: &[Index],
        n_lanes: usize,
        done: &[f64],
        out: &mut [f64],
        work: &mut [f64],
        ls: &mut LaneScratch,
    ) {
        debug_assert_eq!(cols.len(), 2 + self.n_captured);
        debug_assert_eq!(out.len(), self.n_out * n_lanes);
        debug_assert_eq!(work.len(), self.batch_work_len(n_lanes));
        ls.then_lanes.clear();
        ls.else_lanes.clear();
        let lhs = cols[0].read(done, n_lanes, &mut ls.ta);
        let rhs = cols[1].read(done, n_lanes, &mut ls.tb);
        for l in 0..n_lanes {
            let a = operand_at(lhs, l);
            let b = operand_at(rhs, l);
            if a.is_nan() || b.is_nan() {
                work[l] = -1.0;
                for o in 0..self.n_out {
                    out[o * n_lanes + l] = f64::NAN;
                }
            } else if self.cmp.eval(a, b) {
                work[l] = 1.0;
                ls.then_lanes.push(l);
            } else {
                work[l] = 0.0;
                ls.else_lanes.push(l);
            }
        }
        let (_flags, state) = work.split_at_mut(n_lanes);
        let k_t = ls.then_lanes.len();
        let k_e = ls.else_lanes.len();
        let then_nv = self.then_prog.n_dynamic();
        let then_na = self.then_prog.n_aux();
        let else_nv = self.else_prog.n_dynamic();
        let else_na = self.else_prog.n_aux();
        let (then_state, rest_state) = state.split_at_mut(k_t * (then_nv + then_na));
        let else_state = &mut rest_state[..k_e * (else_nv + else_na)];

        if k_t > 0 {
            let (vals_soa, aux_soa) = then_state.split_at_mut(k_t * then_nv);
            gather_captured_cols(&cols[2..], done, &ls.then_lanes, n_lanes, vals_soa);
            self.then_prog
                .forward_lanes::<FMA>(k_t, vals_soa, aux_soa, ls);
            scatter_outputs(
                &self.then_prog,
                &self.then_out,
                vals_soa,
                &ls.then_lanes,
                n_lanes,
                out,
            );
        }
        if k_e > 0 {
            let (vals_soa, aux_soa) = else_state.split_at_mut(k_e * else_nv);
            gather_captured_cols(&cols[2..], done, &ls.else_lanes, n_lanes, vals_soa);
            self.else_prog
                .forward_lanes::<FMA>(k_e, vals_soa, aux_soa, ls);
            scatter_outputs(
                &self.else_prog,
                &self.else_out,
                vals_soa,
                &ls.else_lanes,
                n_lanes,
                out,
            );
        }
    }

    /// Batched reverse pass accumulating into `done` through per-column [`Index`]es,
    /// compiled for AVX2+FMA when `FMA` is true without bloating `Program::reverse`.
    ///
    /// # Safety
    /// When `FMA` is `true` on `x86_64`, the caller must have confirmed AVX2 + FMA CPU support.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn vjp_batch_cols_with_scratch<const FMA: bool>(
        &self,
        cols: &[Index],
        n_lanes: usize,
        constants: core::ops::Range<usize>,
        done: &mut [f64],
        work: &mut [f64],
        g_out: &[f64],
        ls: &mut LaneScratch,
    ) {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        if FMA {
            #[target_feature(enable = "avx2,fma")]
            #[allow(clippy::too_many_arguments)]
            fn wide(
                br: &CondBranch,
                cols: &[Index],
                n_lanes: usize,
                constants: core::ops::Range<usize>,
                done: &mut [f64],
                work: &mut [f64],
                g_out: &[f64],
                ls: &mut LaneScratch,
            ) {
                br.vjp_batch_cols_inner::<true>(cols, n_lanes, constants, done, work, g_out, ls);
            }
            // SAFETY: caller only passes `FMA = true` after confirming AVX2 + FMA.
            unsafe { wide(self, cols, n_lanes, constants, done, work, g_out, ls) };
            return;
        }
        self.vjp_batch_cols_inner::<false>(cols, n_lanes, constants, done, work, g_out, ls);
    }

    #[allow(clippy::inline_always, clippy::too_many_arguments)]
    #[inline(always)]
    fn vjp_batch_cols_inner<const FMA: bool>(
        &self,
        cols: &[Index],
        n_lanes: usize,
        constants: core::ops::Range<usize>,
        done: &mut [f64],
        work: &mut [f64],
        g_out: &[f64],
        ls: &mut LaneScratch,
    ) {
        if g_out.iter().all(|&g| g == 0.0) {
            return;
        }
        ls.then_lanes.clear();
        ls.else_lanes.clear();
        for (l, &flag) in work[..n_lanes].iter().enumerate() {
            if flag > 0.0 {
                ls.then_lanes.push(l);
            } else if flag == 0.0 {
                ls.else_lanes.push(l);
            } else if (0..self.n_out).any(|o| g_out[o * n_lanes + l] != 0.0) {
                for col in &cols[2..] {
                    if !is_constant_index(col, n_lanes, &constants) {
                        let pos = index_pos(col, l);
                        if !constants.contains(&pos) {
                            done[pos] += f64::NAN;
                        }
                    }
                }
            }
        }
        let (_flags, state) = work.split_at_mut(n_lanes);
        let k_t = ls.then_lanes.len();
        let k_e = ls.else_lanes.len();
        let then_nv = self.then_prog.n_dynamic();
        let then_na = self.then_prog.n_aux();
        let else_nv = self.else_prog.n_dynamic();
        let else_na = self.else_prog.n_aux();
        let (then_state, rest_state) = state.split_at_mut(k_t * (then_nv + then_na));
        let else_state = &mut rest_state[..k_e * (else_nv + else_na)];

        if k_t > 0 {
            let (vals_soa, aux_soa) = then_state.split_at_mut(k_t * then_nv);
            let mut adj_soa = core::mem::take(&mut ls.adj_soa);
            adj_soa.clear();
            adj_soa.resize(k_t * then_nv, 0.0);
            seed_branch_adjoints::<FMA>(
                &self.then_prog,
                &self.then_out,
                &ls.then_lanes,
                n_lanes,
                g_out,
                &mut adj_soa,
            );
            if self.then_prog.has_select_batch {
                self.then_prog
                    .reverse_lanes::<FMA, true>(k_t, vals_soa, aux_soa, &mut adj_soa, ls);
            } else {
                self.then_prog.reverse_lanes::<FMA, false>(
                    k_t,
                    vals_soa,
                    aux_soa,
                    &mut adj_soa,
                    ls,
                );
            }
            scatter_captured_adjoints::<FMA>(
                &cols[2..],
                &constants,
                &ls.then_lanes,
                n_lanes,
                &adj_soa,
                done,
            );
            ls.adj_soa = adj_soa;
        }
        if k_e > 0 {
            let (vals_soa, aux_soa) = else_state.split_at_mut(k_e * else_nv);
            let mut adj_soa = core::mem::take(&mut ls.adj_soa);
            adj_soa.clear();
            adj_soa.resize(k_e * else_nv, 0.0);
            seed_branch_adjoints::<FMA>(
                &self.else_prog,
                &self.else_out,
                &ls.else_lanes,
                n_lanes,
                g_out,
                &mut adj_soa,
            );
            if self.else_prog.has_select_batch {
                self.else_prog
                    .reverse_lanes::<FMA, true>(k_e, vals_soa, aux_soa, &mut adj_soa, ls);
            } else {
                self.else_prog.reverse_lanes::<FMA, false>(
                    k_e,
                    vals_soa,
                    aux_soa,
                    &mut adj_soa,
                    ls,
                );
            }
            scatter_captured_adjoints::<FMA>(
                &cols[2..],
                &constants,
                &ls.else_lanes,
                n_lanes,
                &adj_soa,
                done,
            );
            ls.adj_soa = adj_soa;
        }
    }

    /// Returns `true` iff any taken lane in the last batched `CondBranchBatch` forward pass
    /// failed an [`UnOp::AssertPosFinite`] domain guard (inspecting only taken lanes/arms).
    #[must_use]
    pub(crate) fn has_failed_pos_finite_guard_batch(&self, n_lanes: usize, work: &[f64]) -> bool {
        if n_lanes == 0
            || work.is_empty()
            || work[0].to_bits() == super::COND_BRANCH_ALL_THEN_FAST.to_bits()
        {
            return false;
        }
        let (flags, state) = work.split_at(n_lanes);
        let k_t = flags
            .iter()
            .filter(|&&f| f.to_bits() == 1.0_f64.to_bits())
            .count();
        let k_e = flags
            .iter()
            .filter(|&&f| f.to_bits() == 0.0_f64.to_bits())
            .count();
        let then_nv = self.then_prog.n_dynamic();
        let then_na = self.then_prog.n_aux();
        let else_nv = self.else_prog.n_dynamic();
        let else_na = self.else_prog.n_aux();
        let (then_state, rest_state) = state.split_at(k_t * (then_nv + then_na));
        let else_state = &rest_state[..k_e * (else_nv + else_na)];
        if k_t > 0 {
            let (vals_soa, aux_soa) = then_state.split_at(k_t * then_nv);
            if self
                .then_prog
                .has_failed_pos_finite_guard_soa(k_t, vals_soa, aux_soa)
            {
                return true;
            }
        }
        if k_e > 0 {
            let (vals_soa, aux_soa) = else_state.split_at(k_e * else_nv);
            if self
                .else_prog
                .has_failed_pos_finite_guard_soa(k_e, vals_soa, aux_soa)
            {
                return true;
            }
        }
        false
    }

    /// Flat `SoA` forward entry point for [`ArrayMap::CondBranchBatch::forward`].
    pub(crate) fn forward_batch_flat(
        &self,
        n_lanes: usize,
        x: &[f64],
        out: &mut [f64],
        work: &mut [f64],
    ) {
        let cols: Vec<Index> = (0..2 + self.n_captured)
            .map(|c| Index::Run(c * n_lanes))
            .collect();
        with_lane_scratch(|ls| {
            self.forward_batch_cols_inner::<false>(&cols, n_lanes, x, out, work, ls);
        });
    }

    /// Flat `SoA` reverse entry point for [`ArrayMap::CondBranchBatch::vjp`].
    pub(crate) fn vjp_batch_flat(
        &self,
        n_lanes: usize,
        work: &mut [f64],
        g_out: &[f64],
        g_in: &mut [f64],
    ) {
        let cols: Vec<Index> = (0..2 + self.n_captured)
            .map(|c| Index::Run(c * n_lanes))
            .collect();
        with_lane_scratch(|ls| {
            self.vjp_batch_cols_inner::<false>(&cols, n_lanes, 0..0, g_in, work, g_out, ls);
        });
    }
}

#[inline]
fn index_pos(idx: &Index, j: usize) -> usize {
    match idx {
        Index::Run(s) => s + j,
        Index::Same(i) => *i,
        Index::List(ids) => ids[j] as usize,
    }
}

#[inline]
fn operand_at(op: Operand<'_>, j: usize) -> f64 {
    match op {
        Operand::Slice(s) => s[j],
        Operand::Same(v) => v,
    }
}

#[inline]
fn is_constant_index(idx: &Index, len: usize, constants: &core::ops::Range<usize>) -> bool {
    idx.is_all_constants(len, constants)
}

#[inline]
fn operand_all_finite(op: Operand<'_>) -> bool {
    match op {
        Operand::Same(v) => v.is_finite(),
        Operand::Slice(s) => numenomics_core::simd::all_finite(s),
    }
}

#[inline]
fn add_product_nonzero_g(dst: &mut [f64], g: &[f64], k: Operand<'_>) {
    match k {
        Operand::Slice(ks) => {
            for ((d, &gi), &ki) in dst.iter_mut().zip(g).zip(ks) {
                if gi != 0.0 {
                    *d += gi * ki;
                }
            }
        }
        Operand::Same(kv) => {
            for (d, &gi) in dst.iter_mut().zip(g) {
                if gi != 0.0 {
                    *d += gi * kv;
                }
            }
        }
    }
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn add_slice_inlined<const FMA: bool>(dst: &mut [f64], src: &[f64]) {
    vmath::add_product_inlined::<FMA>(dst, src, Operand::Same(1.0));
}

fn gather_captured_cols(
    cap_cols: &[Index],
    done: &[f64],
    lanes: &[usize],
    n_lanes: usize,
    vals_soa: &mut [f64],
) {
    let k = lanes.len();
    if k == n_lanes {
        for (j, col) in cap_cols.iter().enumerate() {
            let dst = &mut vals_soa[j * k..(j + 1) * k];
            match col {
                Index::Run(s) => dst.copy_from_slice(&done[*s..*s + k]),
                Index::Same(i) => dst.fill(done[*i]),
                Index::List(ids) => {
                    for (d, &id) in dst.iter_mut().zip(ids) {
                        *d = done[id as usize];
                    }
                }
            }
        }
    } else {
        for (j, col) in cap_cols.iter().enumerate() {
            let dst = &mut vals_soa[j * k..(j + 1) * k];
            match col {
                Index::Run(s) => {
                    for (d, &l) in dst.iter_mut().zip(lanes) {
                        *d = done[*s + l];
                    }
                }
                Index::Same(i) => dst.fill(done[*i]),
                Index::List(ids) => {
                    for (d, &l) in dst.iter_mut().zip(lanes) {
                        *d = done[ids[l] as usize];
                    }
                }
            }
        }
    }
}

fn scatter_outputs(
    prog: &Program,
    out_pos: &[u32],
    vals_soa: &[f64],
    lanes: &[usize],
    n_lanes: usize,
    out: &mut [f64],
) {
    let k = lanes.len();
    if k == n_lanes {
        for (o, &pos) in out_pos.iter().enumerate() {
            let dst = &mut out[o * n_lanes..(o + 1) * n_lanes];
            match prog.dyn_row(pos as usize) {
                Some(row) => dst.copy_from_slice(&vals_soa[row * k..(row + 1) * k]),
                None => dst.fill(prog.constants[pos as usize - prog.n_slots]),
            }
        }
    } else {
        for (o, &pos) in out_pos.iter().enumerate() {
            let dst = &mut out[o * n_lanes..(o + 1) * n_lanes];
            if let Some(row) = prog.dyn_row(pos as usize) {
                let src = &vals_soa[row * k..(row + 1) * k];
                for (&l, &v) in lanes.iter().zip(src) {
                    dst[l] = v;
                }
            } else {
                let c = prog.constants[pos as usize - prog.n_slots];
                for &l in lanes {
                    dst[l] = c;
                }
            }
        }
    }
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn seed_branch_adjoints<const FMA: bool>(
    prog: &Program,
    out_pos: &[u32],
    lanes: &[usize],
    n_lanes: usize,
    g_out: &[f64],
    adj_soa: &mut [f64],
) {
    let k = lanes.len();
    if k == n_lanes {
        for (o, &pos) in out_pos.iter().enumerate() {
            if let Some(row) = prog.dyn_row(pos as usize) {
                add_slice_inlined::<FMA>(
                    &mut adj_soa[row * k..(row + 1) * k],
                    &g_out[o * n_lanes..(o + 1) * n_lanes],
                );
            }
        }
    } else {
        for (o, &pos) in out_pos.iter().enumerate() {
            if let Some(row) = prog.dyn_row(pos as usize) {
                let dst = &mut adj_soa[row * k..(row + 1) * k];
                let src = &g_out[o * n_lanes..(o + 1) * n_lanes];
                for (d, &l) in dst.iter_mut().zip(lanes) {
                    *d += src[l];
                }
            }
        }
    }
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn scatter_captured_adjoints<const FMA: bool>(
    cap_cols: &[Index],
    constants: &core::ops::Range<usize>,
    lanes: &[usize],
    n_lanes: usize,
    adj_soa: &[f64],
    done: &mut [f64],
) {
    let k = lanes.len();
    let one = Operand::Same(1.0);
    if k == n_lanes {
        for (j, col) in cap_cols.iter().enumerate() {
            if !is_constant_index(col, n_lanes, constants) {
                col.scatter_add_inlined::<FMA>(done, &adj_soa[j * k..(j + 1) * k], one);
            }
        }
    } else {
        for (j, col) in cap_cols.iter().enumerate() {
            if is_constant_index(col, n_lanes, constants) {
                continue;
            }
            let src = &adj_soa[j * k..(j + 1) * k];
            match col {
                Index::Run(s) => {
                    for (&l, &a) in lanes.iter().zip(src) {
                        done[*s + l] += a;
                    }
                }
                Index::Same(i) => {
                    done[*i] += vmath::sum_product_inlined::<FMA>(src, one);
                }
                Index::List(ids) => {
                    for (&l, &a) in lanes.iter().zip(src) {
                        done[ids[l] as usize] += a;
                    }
                }
            }
        }
    }
}

impl ProgramBuilder {
    /// Fuse mutually independent plate-repeated [`ArrayMap::Hypot`] and structurally identical
    /// [`ArrayMap::CondBranch`] calls into [`ArrayMap::HypotBatch`] and
    /// [`ArrayMap::CondBranchBatch`].
    ///
    /// Calls are ranked by the longest chain of fusible calls strictly below them so all calls
    /// with the same rank are mutually independent, even when their scalar operand trees have
    /// slightly different depths (as in `friends_hmetad_sdt`).
    pub(super) fn fuse_plate_maps_pass(&mut self, roots: &[u32]) -> HashMap<u32, u32> {
        let has_fusable = self.calls.iter().any(|c| {
            matches!(
                &*c.map,
                ArrayMap::Hypot
                    | ArrayMap::CondBranch(_)
                    | ArrayMap::SelectBatch { n_lanes: 1, .. }
            )
        });
        if !has_fusable {
            return HashMap::new();
        }
        let n = self.tape.nodes.len();
        let mut reachable = vec![false; n];
        for &r in roots {
            reachable[r as usize] = true;
        }
        let mut call_outs: Vec<Vec<Option<u32>>> = self
            .calls
            .iter()
            .map(|c| vec![None; c.map.n_out()])
            .collect();
        let mut call_live = vec![false; self.calls.len()];
        for i in (0..n).rev() {
            if !reachable[i] {
                continue;
            }
            match self.tape.nodes[i] {
                TNode::Un(_, a) => reachable[a as usize] = true,
                TNode::Bin(_, a, b) => {
                    reachable[a as usize] = true;
                    reachable[b as usize] = true;
                }
                TNode::Slot(s) => {
                    if let Some(c) = self.call_index(s) {
                        let out_idx = s - self.calls[c].first;
                        call_outs[c][out_idx] = Some(node_id(i));
                        if !call_live[c] {
                            call_live[c] = true;
                            for &a in &self.calls[c].args {
                                reachable[a as usize] = true;
                            }
                        }
                    }
                }
                TNode::Const(_) | TNode::Hole => {}
            }
        }

        let is_fusable_call: Vec<bool> = self
            .calls
            .iter()
            .enumerate()
            .map(|(c, call)| {
                call_live[c]
                    && matches!(
                        &*call.map,
                        ArrayMap::Hypot
                            | ArrayMap::CondBranch(_)
                            | ArrayMap::SelectBatch { n_lanes: 1, .. }
                    )
            })
            .collect();

        // Compute longest chain of fusible calls strictly below every node and call.
        let mut node_rank = vec![0_u32; n];
        let mut node_is_fusable_out = vec![false; n];
        let mut call_rank = vec![0_u32; self.calls.len()];
        let mut call_ranked = vec![false; self.calls.len()];
        for i in 0..n {
            if !reachable[i] {
                continue;
            }
            let dep =
                |id: u32| node_rank[id as usize] + u32::from(node_is_fusable_out[id as usize]);
            match self.tape.nodes[i] {
                TNode::Un(_, a) => node_rank[i] = dep(a),
                TNode::Bin(_, a, b) => node_rank[i] = dep(a).max(dep(b)),
                TNode::Slot(s) => {
                    if let Some(c) = self.call_index(s) {
                        if !call_ranked[c] {
                            call_rank[c] = self.calls[c]
                                .args
                                .iter()
                                .map(|&a| dep(a))
                                .max()
                                .unwrap_or(0);
                            call_ranked[c] = true;
                        }
                        node_rank[i] = call_rank[c];
                        node_is_fusable_out[i] = is_fusable_call[c];
                    }
                }
                TNode::Const(_) | TNode::Hole => {}
            }
        }

        let mut hypot_groups: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        // Per `(rank, cmp)`, scalar `SelectBatch { n_lanes: 1 }` calls fused into one ranged op.
        let mut select_groups: BTreeMap<(u32, crate::array_map::CmpOp), Vec<usize>> =
            BTreeMap::new();
        // Per `(rank, fingerprint)`, distinct structurally-identical CondBranch groups
        // `(template_call, call_indices)`. Hash-bucketing avoids `O(N^2)` linear scans when `N`
        // unfusible CondBranches sit at the same rank.
        let mut branch_groups: BTreeMap<u32, HashMap<u64, Vec<(usize, Vec<usize>)>>> =
            BTreeMap::new();

        for (c, call) in self.calls.iter().enumerate() {
            if !is_fusable_call[c] {
                continue;
            }
            let rank = call_rank[c];
            match &*call.map {
                ArrayMap::Hypot => {
                    hypot_groups.entry(rank).or_default().push(c);
                }
                ArrayMap::SelectBatch { cmp, n_lanes: 1 } => {
                    select_groups.entry((rank, *cmp)).or_default().push(c);
                }
                ArrayMap::CondBranch(br) => {
                    let fp = cond_branch_fingerprint(br);
                    let list = branch_groups
                        .entry(rank)
                        .or_default()
                        .entry(fp)
                        .or_default();
                    if let Some((_, group)) = list.iter_mut().find(|(rep, _)| {
                        matches!(&*self.calls[*rep].map, ArrayMap::CondBranch(r) if r.exact_eq(br))
                    }) {
                        group.push(c);
                    } else {
                        list.push((c, vec![c]));
                    }
                }
                _ => {}
            }
        }

        let mut replaced = HashMap::new();

        // Emit batched Hypot calls.
        for (_, group) in hypot_groups {
            if group.len() < 2 {
                continue;
            }
            let count = group.len();
            let mut args = Vec::with_capacity(2 * count);
            for &c in &group {
                args.push(self.calls[c].args[0]);
            }
            for &c in &group {
                args.push(self.calls[c].args[1]);
            }
            let outs = self.call(ArrayMap::HypotBatch { n: count }, args);
            for (l, &c) in group.iter().enumerate() {
                if let Some(node) = call_outs[c][0] {
                    replaced.insert(node, outs[l]);
                }
            }
        }

        // Emit batched SelectBatch calls.
        for ((_, cmp), group) in select_groups {
            if group.len() < 2 {
                continue;
            }
            let n_lanes = group.len();
            let mut args = Vec::with_capacity(4 * n_lanes);
            for col in 0..4 {
                for &c in &group {
                    args.push(self.calls[c].args[col]);
                }
            }
            let outs = self.call(ArrayMap::SelectBatch { cmp, n_lanes }, args);
            for (l, &c) in group.iter().enumerate() {
                if let Some(node) = call_outs[c][0] {
                    replaced.insert(node, outs[l]);
                }
            }
        }

        // Emit batched CondBranch calls.
        for (_, buckets) in branch_groups {
            for (_, groups) in buckets {
                for (rep, group) in groups {
                    if group.len() < 2 {
                        continue;
                    }
                    let n_lanes = group.len();
                    let ArrayMap::CondBranch(template) = &*self.calls[rep].map else {
                        unreachable!("branch_groups only holds CondBranch calls");
                    };
                    let branch = (**template).clone();
                    let n_cols = 2 + branch.n_captured;
                    let n_out = branch.n_out;
                    let mut args = Vec::with_capacity(n_cols * n_lanes);
                    for col in 0..n_cols {
                        for &c in &group {
                            args.push(self.calls[c].args[col]);
                        }
                    }
                    let outs = self.call(
                        ArrayMap::CondBranchBatch {
                            branch: Box::new(branch),
                            n_lanes,
                        },
                        args,
                    );
                    for (l, &c) in group.iter().enumerate() {
                        for o in 0..n_out {
                            if let Some(node) = call_outs[c][o] {
                                replaced.insert(node, outs[o * n_lanes + l]);
                            }
                        }
                    }
                }
            }
        }

        replaced
    }
}

/// Fast structural hash for bucketing `CondBranch` calls in `O(1)` before exact comparison.
fn cond_branch_fingerprint(br: &CondBranch) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |v: u64| {
        h ^= v;
        h = h.wrapping_mul(0x0100_0000_01b3);
    };
    mix(br.cmp as u64);
    mix(br.n_captured as u64);
    mix(br.n_out as u64);
    mix(br.then_prog.n_vals() as u64);
    mix(br.then_prog.n_aux() as u64);
    mix(br.then_prog.constants.len() as u64);
    for &c in &br.then_prog.constants {
        mix(c.to_bits());
    }
    mix(br.else_prog.n_vals() as u64);
    mix(br.else_prog.n_aux() as u64);
    mix(br.else_prog.constants.len() as u64);
    for &c in &br.else_prog.constants {
        mix(c.to_bits());
    }
    h
}

#[cfg(test)]
#[allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names
)]
mod tests {
    use super::*;
    use crate::array_map::CmpOp;
    use crate::graph::Expr;
    use crate::program::ProgramScratch;

    fn build_branch(
        cmp: CmpOp,
        n_captured: usize,
        then_exprs: &[Expr],
        else_exprs: &[Expr],
    ) -> CondBranch {
        let compile = |exprs: &[Expr]| {
            let mut b = ProgramBuilder::new(n_captured, Vec::new());
            let roots: Vec<u32> = exprs.iter().map(|e| b.expr(e).unwrap()).collect();
            let (prog, pos) = b.finish(&roots);
            let outs: Vec<u32> = roots.iter().map(|&r| pos[r as usize]).collect();
            (prog, outs)
        };
        let (then_prog, then_out) = compile(then_exprs);
        let (else_prog, else_out) = compile(else_exprs);
        CondBranch {
            cmp,
            n_captured,
            n_out: then_out.len(),
            then_prog,
            then_out,
            else_prog,
            else_out,
        }
    }

    fn eval_program_with_grad(
        prog: &Program,
        pos: &[u32],
        roots: &[u32],
        x: &[f64],
        seeds: &[f64],
    ) -> (Vec<f64>, Vec<f64>) {
        let mut sc = ProgramScratch::default();
        prog.forward(&mut sc, |slots| slots.copy_from_slice(x));
        let vals: Vec<f64> = roots
            .iter()
            .map(|&r| sc.vals[pos[r as usize] as usize])
            .collect();
        prog.clear_adjoints(&mut sc);
        for (&r, &w) in roots.iter().zip(seeds) {
            sc.adj[pos[r as usize] as usize] += w;
        }
        prog.reverse(&mut sc);
        (vals, sc.adj[..x.len()].to_vec())
    }

    /// 4th-order Richardson central finite difference of `sum_i seeds[i] * val_i(x)`.
    fn richardson_fd(
        prog: &Program,
        pos: &[u32],
        roots: &[u32],
        x: &[f64],
        seeds: &[f64],
        h: f64,
    ) -> Vec<f64> {
        let mut sc = ProgramScratch::default();
        let eval_sum = |pt: &[f64], sc: &mut ProgramScratch| -> f64 {
            prog.forward(sc, |slots| slots.copy_from_slice(pt));
            roots
                .iter()
                .zip(seeds)
                .map(|(&r, &w)| w * sc.vals[pos[r as usize] as usize])
                .sum()
        };
        let mut pt = x.to_vec();
        (0..x.len())
            .map(|i| {
                let base = x[i];
                pt[i] = base + h;
                let fp1 = eval_sum(&pt, &mut sc);
                pt[i] = base - h;
                let fm1 = eval_sum(&pt, &mut sc);
                pt[i] = base + 2.0 * h;
                let fp2 = eval_sum(&pt, &mut sc);
                pt[i] = base - 2.0 * h;
                let fm2 = eval_sum(&pt, &mut sc);
                pt[i] = base;
                (8.0 * (fp1 - fm1) - (fp2 - fm2)) / (12.0 * h)
            })
            .collect()
    }

    fn assert_rel_close(got: &[f64], want: &[f64], tol: f64, label: &str) {
        assert_eq!(got.len(), want.len(), "{label}: len mismatch");
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            let scale = w.abs().max(1.0);
            assert!(
                (g - w).abs() <= tol * scale,
                "{label}[{i}]: got={g:.16e} vs want={w:.16e} (diff={:.3e})",
                (g - w).abs()
            );
        }
    }

    #[test]
    fn cond_branch_vjp_invalidates_scratch_bound_program_id() {
        // Two single-lane CondBranches whose `then_prog` have identical `n_slots` and `n_vals`
        // (same constant count and op count) but different constants. Previously, `CondBranch::vjp`
        // overwrote `BRANCH_SCRATCH.vals` without clearing `bound_program_id`, causing a
        // subsequent `forward` of the first program to skip reloading its constants.
        let br_a = ArrayMap::CondBranch(Box::new(build_branch(
            CmpOp::Ge,
            1,
            &[Expr::c(3.5) * Expr::Slot(0) + Expr::c(7.0)],
            &[Expr::Slot(0)],
        )));
        let br_b = ArrayMap::CondBranch(Box::new(build_branch(
            CmpOp::Ge,
            1,
            &[Expr::c(-2.0) * Expr::Slot(0) + Expr::c(0.5)],
            &[Expr::Slot(0)],
        )));
        let mut work_a = vec![0.0; br_a.n_work()];
        let mut work_b = vec![0.0; br_b.n_work()];
        let (mut out_a, mut out_b) = ([0.0], [0.0]);
        let (x_a, x_b) = ([1.0, 0.0, 2.0], [1.0, 0.0, 2.0]);

        // 1. Forward A -> binds BRANCH_SCRATCH to br_a.then_prog.
        br_a.forward(&x_a, &mut out_a, &mut work_a);
        assert_rel_close(&out_a, &[14.0], 1e-14, "first forward A");

        // 2. Forward B -> binds BRANCH_SCRATCH to br_b.then_prog.
        br_b.forward(&x_b, &mut out_b, &mut work_b);
        assert_rel_close(&out_b, &[-3.5], 1e-14, "forward B");

        // 3. Forward A again -> re-binds BRANCH_SCRATCH to br_a.then_prog.
        br_a.forward(&x_a, &mut out_a, &mut work_a);
        assert_rel_close(&out_a, &[14.0], 1e-14, "second forward A");

        // 4. VJP B -> restores br_b.then_prog's vals/constants into BRANCH_SCRATCH!
        let (mut g_in_b, mut g_out_b) = ([0.0; 3], [1.0]);
        br_b.vjp(&x_b, &out_b, &mut work_b, &mut g_out_b, &mut g_in_b);
        assert_rel_close(&g_in_b, &[0.0, 0.0, -2.0], 1e-14, "vjp B");

        // 5. Forward A again -> MUST reload br_a's constants (3.5, 7.0), NOT br_b's (-2.0, 0.5)!
        let x_a2 = [1.0, 0.0, 4.0];
        br_a.forward(&x_a2, &mut out_a, &mut work_a);
        assert_rel_close(&out_a, &[21.0], 1e-14, "forward A after vjp B");
    }

    #[test]
    fn plate_batched_cond_branch_and_hypot_match_unbatched_and_richardson_fd() {
        // Mirrors `pk_quad_solve` across S = 10 subjects and 2 chained stages:
        //   disc_s = hypot(b_s, 2 * sqrt(km_v_s * r_s))
        //   out_s  = if b_s >= 0 { (2 * km_v_s * r_s) / (b_s + disc_s + 1e-300) }
        //            else        { 0.5 * (-b_s + disc_s) }
        let br = build_branch(
            CmpOp::Ge,
            4,
            &[(Expr::c(2.0) * Expr::Slot(2) * Expr::Slot(3))
                / (Expr::Slot(0) + Expr::Slot(1) + Expr::c(1e-300))],
            &[Expr::c(0.5) * (-Expr::Slot(0) + Expr::Slot(1))],
        );

        #[cfg(miri)]
        let sizes: &[usize] = &[1, 2, 5, 9];
        #[cfg(not(miri))]
        let sizes: &[usize] = &[1, 2, 3, 7, 8, 9, 10, 15, 16, 17];
        for &n in sizes {
            // Slots: b[0..n], km_v[n..2n], r[2n..3n]
            let n_slots = 3 * n;
            let mut builder = ProgramBuilder::new(n_slots, Vec::new());
            let zero = builder.constant(0.0);
            let two = builder.constant(2.0);
            let mut roots = Vec::with_capacity(n);
            for s in 0..n {
                let b = builder.slot(s);
                let km_v = builder.slot(n + s);
                let r = builder.slot(2 * n + s);
                let kr = builder.bin(BinOp::Mul, km_v, r);
                let sq = builder.un(UnOp::Sqrt, kr);
                let two_sq = builder.bin(BinOp::Mul, two, sq);
                let disc = builder.call(ArrayMap::Hypot, vec![b, two_sq])[0];
                let out = builder.call(
                    ArrayMap::CondBranch(Box::new(br.clone())),
                    vec![b, zero, b, disc, km_v, r],
                )[0];
                roots.push(out);
            }
            let (prog, pos) = builder.finish(&roots);
            if n >= 2 {
                let n_hypot_batch = prog
                    .batches
                    .iter()
                    .filter(|b| matches!(&b.op, Op::Map2(m, _, _) if matches!(**m, ArrayMap::HypotBatch { .. })))
                    .count();
                let n_br_batch = prog
                    .batches
                    .iter()
                    .filter(|b| matches!(&b.op, Op::CondBranchBatch { .. }))
                    .count();
                assert_eq!(n_hypot_batch, 1, "n={n}: expected 1 HypotBatch");
                assert_eq!(n_br_batch, 1, "n={n}: expected 1 CondBranchBatch");
            }

            // Test mixed mask, all-true mask, and all-false mask.
            for mode in ["mixed", "all_true", "all_false"] {
                let mut x = vec![0.0; n_slots];
                for s in 0..n {
                    let b = match mode {
                        "all_true" => 0.35 + 0.17 * s as f64,
                        "all_false" => -0.45 - 0.13 * s as f64,
                        _ => {
                            if s % 2 == 0 {
                                0.25 + 0.19 * s as f64
                            } else {
                                -0.35 - 0.11 * s as f64
                            }
                        }
                    };
                    x[s] = b;
                    x[n + s] = 1.2 + 0.09 * s as f64;
                    x[2 * n + s] = 0.8 + 0.14 * s as f64;
                }
                let seeds: Vec<f64> = (0..n).map(|s| 0.7 + 0.13 * (s as f64).sin()).collect();
                let (got_v, got_g) = eval_program_with_grad(&prog, &pos, &roots, &x, &seeds);

                // Unbatched direct reference.
                let mut ref_v = vec![0.0; n];
                let mut ref_g = vec![0.0; n_slots];
                for s in 0..n {
                    let (b, km_v, r) = (x[s], x[n + s], x[2 * n + s]);
                    let two_sq = 2.0 * (km_v * r).sqrt();
                    let disc = b.hypot(two_sq);
                    let mut work = vec![0.0; ArrayMap::CondBranch(Box::new(br.clone())).n_work()];
                    let mut out = [0.0];
                    let inp = [b, 0.0, b, disc, km_v, r];
                    let map = ArrayMap::CondBranch(Box::new(br.clone()));
                    map.forward(&inp, &mut out, &mut work);
                    ref_v[s] = out[0];
                    let mut g_out = [seeds[s]];
                    let mut g_in = [0.0; 6];
                    map.vjp(&inp, &out, &mut work, &mut g_out, &mut g_in);
                    // Propagate disc = hypot(b, 2*sqrt(km_v*r))
                    let g_disc = g_in[3];
                    let gb_h = g_disc * (b / disc);
                    let g2sq = g_disc * (two_sq / disc);
                    let g_kr = g2sq / (km_v * r).sqrt();
                    ref_g[s] += g_in[2] + gb_h;
                    ref_g[n + s] += g_in[4] + g_kr * r;
                    ref_g[2 * n + s] += g_in[5] + g_kr * km_v;
                }
                assert_rel_close(&got_v, &ref_v, 1e-12, &format!("n={n} {mode} val"));
                assert_rel_close(&got_g, &ref_g, 1e-12, &format!("n={n} {mode} grad"));

                let fd = richardson_fd(&prog, &pos, &roots, &x, &seeds, 1e-4);
                assert_rel_close(&got_g, &fd, 1e-10, &format!("n={n} {mode} fd"));
            }
        }
    }

    #[test]
    fn untaken_branch_singularities_never_fire_and_nan_conditions_isolate_cleanly() {
        // `then` has `ln(x) + 1/x` (singular for x <= 0);
        // `else` has `ln(-x + 1e-12) + sqrt(-x)` (singular for x > 0).
        // With `x > 0`, untaken side is ALWAYS singular on every lane!
        let br = build_branch(
            CmpOp::Gt,
            1,
            &[Expr::Slot(0).ln() + Expr::Slot(0).recip()],
            &[(-Expr::Slot(0) + Expr::c(1e-12)).ln() + (-Expr::Slot(0)).sqrt()],
        );
        let n = 11;
        let mut builder = ProgramBuilder::new(n, Vec::new());
        let zero = builder.constant(0.0);
        let mut roots = Vec::with_capacity(n);
        for i in 0..n {
            let s = builder.slot(i);
            let out = builder.call(ArrayMap::CondBranch(Box::new(br.clone())), vec![s, zero, s])[0];
            roots.push(out);
        }
        let (prog, pos) = builder.finish(&roots);
        assert!(
            prog.batches
                .iter()
                .any(|b| matches!(b.op, Op::CondBranchBatch { n_lanes: 11, .. }))
        );

        // Mixed positive and negative values (including exact 0.0 on the else branch!).
        let x = [2.0, -3.0, 0.5, -1.5, 0.0, 4.2, -0.25, 1.1, -5.0, 0.75, -0.8];
        let seeds = [1.0; 11];
        let (vals, grad) = eval_program_with_grad(&prog, &pos, &roots, &x, &seeds);
        for (i, &xi) in x.iter().enumerate() {
            assert!(vals[i].is_finite(), "vals[{i}] non-finite for x={xi}");
            if xi > 0.0 {
                let wv = xi.ln() + 1.0 / xi;
                let wg = 1.0 / xi - 1.0 / (xi * xi);
                assert_rel_close(&[vals[i]], &[wv], 1e-12, &format!("pos val {i}"));
                assert_rel_close(&[grad[i]], &[wg], 1e-12, &format!("pos grad {i}"));
            } else {
                let wv = (-xi + 1e-12).ln() + (-xi).sqrt();
                assert_rel_close(&[vals[i]], &[wv], 1e-12, &format!("nonpos val {i}"));
                if xi < 0.0 {
                    let wg = -1.0 / (-xi + 1e-12) - 0.5 / (-xi).sqrt();
                    assert_rel_close(&[grad[i]], &[wg], 1e-12, &format!("neg grad {i}"));
                }
            }
        }

        // NaN condition on lane 3: lane 3 becomes NaN, all other lanes remain finite and exact.
        let mut x_nan = x;
        x_nan[3] = f64::NAN;
        let (vals_nan, grad_nan) = eval_program_with_grad(&prog, &pos, &roots, &x_nan, &seeds);
        assert!(vals_nan[3].is_nan());
        assert!(grad_nan[3].is_nan());
        for i in 0..n {
            if i != 3 {
                assert_rel_close(
                    &[vals_nan[i]],
                    &[vals[i]],
                    1e-14,
                    &format!("nan sibling v {i}"),
                );
                assert_rel_close(
                    &[grad_nan[i]],
                    &[grad[i]],
                    1e-14,
                    &format!("nan sibling g {i}"),
                );
            }
        }
    }

    #[test]
    fn exact_boundary_ties_match_all_six_comparison_operators() {
        let ops = [
            (CmpOp::Lt, false),
            (CmpOp::Le, true),
            (CmpOp::Gt, false),
            (CmpOp::Ge, true),
            (CmpOp::Eq, true),
            (CmpOp::Ne, false),
        ];
        for (cmp, tie_takes_then) in ops {
            let br = build_branch(
                cmp,
                1,
                &[Expr::c(2.0) * Expr::Slot(0) + Expr::c(10.0)],
                &[Expr::c(-3.0) * Expr::Slot(0) - Expr::c(5.0)],
            );
            let n = 6;
            let mut builder = ProgramBuilder::new(n, Vec::new());
            let zero = builder.constant(0.0);
            let mut roots = Vec::with_capacity(n);
            for i in 0..n {
                let s = builder.slot(i);
                roots.push(
                    builder.call(ArrayMap::CondBranch(Box::new(br.clone())), vec![s, zero, s])[0],
                );
            }
            let (prog, pos) = builder.finish(&roots);
            // Lanes 0, 3 are exact ties (`cond == 0.0`); others are positive/negative.
            let x = [0.0, 1.5, -2.0, -0.0, 0.25, -0.75];
            let seeds = [1.0; 6];
            let (vals, grad) = eval_program_with_grad(&prog, &pos, &roots, &x, &seeds);
            for (i, &xi) in x.iter().enumerate() {
                let expect_then = if xi == 0.0 {
                    tie_takes_then
                } else {
                    cmp.eval(xi, 0.0)
                };
                let (wv, wg) = if expect_then {
                    (2.0 * xi + 10.0, 2.0)
                } else {
                    (-3.0 * xi - 5.0, -3.0)
                };
                assert_rel_close(&[vals[i]], &[wv], 1e-13, &format!("{cmp:?} tie val {i}"));
                assert_rel_close(&[grad[i]], &[wg], 1e-13, &format!("{cmp:?} tie grad {i}"));
            }
        }
    }

    #[test]
    fn heterogeneous_depth_log_phi_and_nested_branches_fuse_and_match_fd() {
        // Mirrors `friends_hmetad_sdt`: `log_Phi_exact(x)` called on inputs at different scalar
        // depths (rank 0) AND after ternary `lo`/`hi` (rank 1), plus constant/slot outputs and
        // shared/aliased captured inputs (`Index::Same` and repeated `Index::List`).
        let log_phi_br = build_branch(
            CmpOp::Gt,
            1,
            &[Expr::Slot(0).normal_lcdf()],
            &[-Expr::c(0.5) * Expr::Slot(0).square() - (-Expr::Slot(0)).ln()],
        );
        let lo_br = build_branch(CmpOp::Le, 2, &[Expr::Slot(0)], &[-Expr::Slot(1)]);

        let n_slots = 6;
        let mut builder = ProgramBuilder::new(n_slots, Vec::new());
        let neg30 = builder.constant(-30.0);
        let zero = builder.constant(0.0);
        let mut roots = Vec::new();

        // Depth 1 (`slot`), depth 2 (`-slot`), depth 3 (`slot + slot`) — all rank 0!
        for i in 0..n_slots {
            let s = builder.slot(i);
            let ns = builder.un(UnOp::Neg, s);
            let next_s = builder.slot((i + 1) % n_slots);
            let sum = builder.bin(BinOp::Add, s, next_s);
            roots.push(
                builder.call(
                    ArrayMap::CondBranch(Box::new(log_phi_br.clone())),
                    vec![s, neg30, s],
                )[0],
            );
            roots.push(
                builder.call(
                    ArrayMap::CondBranch(Box::new(log_phi_br.clone())),
                    vec![ns, neg30, ns],
                )[0],
            );
            // Rank-0 ternary followed by Rank-1 log_phi_exact!
            let lo = builder.call(
                ArrayMap::CondBranch(Box::new(lo_br.clone())),
                vec![sum, zero, s, next_s],
            )[0];
            roots.push(
                builder.call(
                    ArrayMap::CondBranch(Box::new(log_phi_br.clone())),
                    vec![lo, neg30, lo],
                )[0],
            );
        }
        let (prog, pos) = builder.finish(&roots);
        let branch_batches: Vec<usize> = prog
            .batches
            .iter()
            .filter_map(|b| match b.op {
                Op::CondBranchBatch { n_lanes, .. } => Some(n_lanes),
                _ => None,
            })
            .collect();
        // 12 rank-0 log_phi + 6 rank-0 lo + 6 rank-1 log_phi -> 3 batches (not 24!).
        assert_eq!(branch_batches.len(), 3, "batches={branch_batches:?}");
        assert!(branch_batches.contains(&12));
        assert!(branch_batches.contains(&6));

        // Include one deep-negative value (< -30) to exercise mixed then/else on `log_Phi_exact`.
        let x = [-35.0, -1.2, 0.4, 2.1, -0.7, 1.5];
        let seeds: Vec<f64> = (0..roots.len()).map(|i| 0.5 + 0.1 * i as f64).collect();
        let (vals, grad) = eval_program_with_grad(&prog, &pos, &roots, &x, &seeds);
        assert!(vals.iter().all(|v| v.is_finite()));
        let fd = richardson_fd(&prog, &pos, &roots, &x, &seeds, 1e-3);
        assert_rel_close(&grad, &fd, 1e-10, "hmetad-like rank-fused fd");
    }

    #[test]
    fn multi_output_constant_arm_and_nested_cond_branch_match_fd() {
        // Outer branch returns 2 outputs: one from a nested CondBranch, one constant in `else`.
        let inner = build_branch(
            CmpOp::Gt,
            2,
            &[(Expr::Slot(0) * Expr::Slot(1)).softplus()],
            &[
                (Expr::c(2.0) * (Expr::c(2.0) * Expr::Slot(0)).sigmoid() - Expr::c(1.0))
                    + Expr::Slot(1).sigmoid(),
            ],
        );
        let outer = {
            let mut b_then = ProgramBuilder::new(2, Vec::new());
            let (s0, s1) = (b_then.slot(0), b_then.slot(1));
            let zero = b_then.constant(0.0);
            let nested = b_then.call(
                ArrayMap::CondBranch(Box::new(inner)),
                vec![s1, zero, s0, s1],
            )[0];
            let second = b_then.bin(BinOp::Mul, s0, s0);
            let (then_prog, then_pos) = b_then.finish(&[nested, second]);

            let mut b_else = ProgramBuilder::new(2, Vec::new());
            let c1 = b_else.constant(3.25);
            let s1e = b_else.slot(1);
            let (else_prog, else_pos) = b_else.finish(&[c1, s1e]);

            CondBranch {
                cmp: CmpOp::Ge,
                n_captured: 2,
                n_out: 2,
                then_prog,
                then_out: vec![then_pos[nested as usize], then_pos[second as usize]],
                else_prog,
                else_out: vec![else_pos[c1 as usize], else_pos[s1e as usize]],
            }
        };

        let n = 5;
        let mut builder = ProgramBuilder::new(2 * n, Vec::new());
        let zero = builder.constant(0.0);
        let mut roots = Vec::with_capacity(2 * n);
        for i in 0..n {
            let a = builder.slot(i);
            let b = builder.slot(n + i);
            let outs = builder.call(
                ArrayMap::CondBranch(Box::new(outer.clone())),
                vec![a, zero, a, b],
            );
            roots.extend(outs);
        }
        let (prog, pos) = builder.finish(&roots);
        let x = [1.2, -0.8, 0.5, -1.4, 0.9, 0.7, -0.3, -0.6, 1.1, 0.2];
        let seeds: Vec<f64> = (0..2 * n).map(|i| 0.4 + 0.15 * i as f64).collect();
        let (vals, grad) = eval_program_with_grad(&prog, &pos, &roots, &x, &seeds);
        assert!(vals.iter().all(|v| v.is_finite()));
        let fd = richardson_fd(&prog, &pos, &roots, &x, &seeds, 1e-4);
        assert_rel_close(&grad, &fd, 1e-10, "nested multi-out fd");
    }

    #[test]
    fn fmax_and_fmin_avoid_cancellation_fold_redundant_clamps_and_match_fd() {
        let n = 8;
        let mut b = ProgramBuilder::new(2 * n, Vec::new());
        let eps = b.constant(1e-18);
        let zero = b.constant(0.0);
        let mut roots = Vec::with_capacity(2 * n);
        for i in 0..n {
            let x = b.slot(i);
            let y = b.slot(n + i);
            // `fmax(x, 1e-18)` has lower range 1e-18 >= 0.0, so the outer `fmax(..., 0.0)` folds!
            let clamped = b.bin(BinOp::Max, x, eps);
            let redundant = b.bin(BinOp::Max, clamped, zero);
            assert_eq!(redundant, clamped, "redundant fmax(..., 0.0) should fold");
            roots.push(redundant);
            roots.push(b.bin(BinOp::Min, x, y));
        }
        let (prog, pos) = b.finish(&roots);
        // Large negative values where `0.5 * (x + 1e-18 + |x - 1e-18|)` would cancel to 0.0!
        let x = [
            -10.0, -1.0, 0.5, 2.5, -100.0, 1e-18, 0.0, 3.0, -5.0, 1.0, -0.5, 4.0, -50.0, 0.2, -0.1,
            1.5,
        ];
        let seeds = vec![1.0; 2 * n];
        let (vals, grad) = eval_program_with_grad(&prog, &pos, &roots, &x, &seeds);
        assert_eq!(vals[0], 1e-18, "fmax(-10.0, 1e-18) must not cancel to 0.0");
        assert_eq!(vals[2], 1e-18, "fmax(-1.0, 1e-18) must not cancel to 0.0");
        assert_eq!(vals[8], 1e-18, "fmax(-100.0, 1e-18) must not cancel to 0.0");
        assert_eq!(vals[10], 1e-18, "fmax(1e-18, 1e-18) exact tie");

        // Away from ties, Richardson FD must match to <= 1e-10.
        let x_smooth = [
            -10.0, -1.0, 0.5, 2.5, -100.0, 0.25, -0.3, 3.0, -5.0, 1.0, -0.5, 4.0, -50.0, 0.8, -0.1,
            1.5,
        ];
        let (_, grad_s) = eval_program_with_grad(&prog, &pos, &roots, &x_smooth, &seeds);
        let fd = richardson_fd(&prog, &pos, &roots, &x_smooth, &seeds, 1e-4);
        assert_rel_close(&grad_s, &fd, 1e-10, "fmax/fmin fd");
        assert!(grad.iter().all(|g| g.is_finite()));
    }
}

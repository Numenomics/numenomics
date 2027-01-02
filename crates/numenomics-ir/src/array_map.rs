//! Array-valued operations of a [`Program`](crate::program::Program): matrix factorizations,
//! products and initial value problems, each with its vector-Jacobian product.
//!
//! Matrices are column-major. Symmetric and lower triangular ones are passed as their lower
//! triangle packed by rows, `(i, j)` at [`packed`]`(i, j)`. A map that is undefined at its
//! arguments fills its output with NaN, which makes the density reject the point.

use core::cell::RefCell;
use std::sync::Arc;

use numenomics_core::circulant_gp::{
    CirculantEmbedding1D, CirculantEmbedding2D, CirculantError, CirculantScratch1D,
    CirculantScratch2D, StationaryKernel,
};
use numenomics_core::dense::{gemm_add, symmetric_eigen, transpose};
use numenomics_core::hmm::Bundle;
use numenomics_core::special;
use numenomics_core::vmath::Operand;
use numenomics_core::{simd, vmath};

use crate::algebra_solver::AlgebraSolver;
use crate::fused_mlp::FusedDenseMlp;
use crate::ode::Rk45;
use crate::ode_bdf::Bdf;
use crate::program::{Program, ProgramScratch};
use crate::sparse_gaussian::SparseGaussianPlan;
use crate::sparse_rows::SparseRows;

/// Minimum matrix dimension from which `ArrayMap::Cholesky` uses blocked `faer` LLT + VJP.
#[cfg(feature = "faer")]
const CHOLESKY_FAER_MIN_DIM: usize = 16;

/// Comparison operator for [`CondBranch`] and [`ArrayMap::SelectBatch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum CmpOp {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

impl CmpOp {
    #[inline]
    #[allow(clippy::float_cmp)] // IEEE-754 float equality contract: -0.0 == +0.0, NaN handled by callers.
    pub(crate) fn eval(self, a: f64, b: f64) -> bool {
        match self {
            Self::Lt => a < b,
            Self::Le => a <= b,
            Self::Gt => a > b,
            Self::Ge => a >= b,
            Self::Eq => a == b,
            Self::Ne => a != b,
        }
    }

    pub(crate) const fn invert(self) -> Self {
        match self {
            Self::Lt => Self::Ge,
            Self::Le => Self::Gt,
            Self::Gt => Self::Le,
            Self::Ge => Self::Lt,
            Self::Eq => Self::Ne,
            Self::Ne => Self::Eq,
        }
    }

    /// Returns `true` iff `self.eval(a, b)` is guaranteed true for every `a in [a_lo, a_hi]`
    /// and `b in [b_lo, b_hi]` (assuming finite/non-NaN endpoints).
    #[inline]
    #[allow(clippy::float_cmp)] // Point-interval equality intentionally checks exact endpoint equality.
    pub(crate) fn definitely_true(self, a_lo: f64, a_hi: f64, b_lo: f64, b_hi: f64) -> bool {
        match self {
            Self::Lt => a_hi < b_lo,
            Self::Le => a_hi <= b_lo,
            Self::Gt => a_lo > b_hi,
            Self::Ge => a_lo >= b_hi,
            Self::Eq => a_lo == a_hi && b_lo == b_hi && a_lo == b_lo,
            Self::Ne => a_hi < b_lo || a_lo > b_hi,
        }
    }

    /// Returns `true` iff `self.eval(a, b)` is guaranteed false for every `a in [a_lo, a_hi]`
    /// and `b in [b_lo, b_hi]` (assuming finite/non-NaN endpoints).
    #[inline]
    pub(crate) fn definitely_false(self, a_lo: f64, a_hi: f64, b_lo: f64, b_hi: f64) -> bool {
        self.invert().definitely_true(a_lo, a_hi, b_lo, b_hi)
    }
}

/// Conditional sub-program: evaluates `then_prog` when `cmp(x[0], x[1])` holds, else
/// `else_prog`, on the captured inputs `x[2..]`. Only the active branch executes in forward
/// and reverse mode, so singularities in the untaken branch never execute or poison adjoints.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct CondBranch {
    pub(crate) cmp: CmpOp,
    pub(crate) n_captured: usize,
    pub(crate) n_out: usize,
    pub(crate) then_prog: Program,
    pub(crate) then_out: Vec<u32>,
    pub(crate) else_prog: Program,
    pub(crate) else_out: Vec<u32>,
}

impl CondBranch {
    pub(crate) fn mix_fingerprint(&self, h: &mut u64) {
        use crate::program::fnv_mix_u64;
        let Self {
            cmp,
            n_captured,
            n_out,
            then_prog,
            then_out,
            else_prog,
            else_out,
        } = self;
        fnv_mix_u64(h, *cmp as u64);
        fnv_mix_u64(h, *n_captured as u64);
        fnv_mix_u64(h, *n_out as u64);
        then_prog.mix_fingerprint(h);
        fnv_mix_u64(h, then_out.len() as u64);
        for &o in then_out {
            fnv_mix_u64(h, u64::from(o));
        }
        else_prog.mix_fingerprint(h);
        fnv_mix_u64(h, else_out.len() as u64);
        for &o in else_out {
            fnv_mix_u64(h, u64::from(o));
        }
    }

    /// Returns `true` iff the taken branch sub-program in the last scalar [`ArrayMap::CondBranch`]
    /// forward evaluation had a failed [`UnOp::AssertPosFinite`] domain guard.
    ///
    /// Never inspects the untaken branch (or either branch when the condition operand was `NaN`).
    #[must_use]
    pub(crate) fn has_failed_pos_finite_guard_single(&self, work: &[f64]) -> bool {
        if work.is_empty() {
            return false;
        }
        let prog = if work[0].to_bits() == 1.0_f64.to_bits() {
            &self.then_prog
        } else if work[0].to_bits() == 0.0_f64.to_bits() {
            &self.else_prog
        } else {
            return false;
        };
        let nv = prog.n_vals();
        let na = prog.n_aux();
        prog.has_failed_pos_finite_guard(&work[1..=nv], &work[1 + nv..1 + nv + na])
    }
}

thread_local! {
    static BRANCH_SCRATCH: RefCell<ProgramScratch> = RefCell::new(ProgramScratch::default());
}

fn with_branch_scratch<R>(f: impl FnOnce(&mut ProgramScratch) -> R) -> R {
    BRANCH_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            f(&mut guard)
        } else {
            let mut fallback = ProgramScratch::default();
            f(&mut fallback)
        }
    })
}

#[cfg(feature = "faer")]
mod faer_scratch {
    use core::cell::RefCell;

    use faer::dyn_stack::{MemBuffer, MemStack, StackReq};

    struct Scratch {
        buf: MemBuffer,
        size: usize,
        align: usize,
    }

    thread_local! {
        static SCRATCH: RefCell<Option<Scratch>> = const { RefCell::new(None) };
    }

    pub(super) fn with_stack<R>(req: StackReq, f: impl FnOnce(&mut MemStack) -> R) -> R {
        let mut f = Some(f);
        let reused = SCRATCH.with(|cell| {
            let mut slot = cell.try_borrow_mut().ok()?;
            let fits = slot
                .as_ref()
                .is_some_and(|s| s.size >= req.size_bytes() && s.align >= req.align_bytes());
            if !fits {
                *slot = Some(Scratch {
                    buf: MemBuffer::new(req),
                    size: req.size_bytes(),
                    align: req.align_bytes(),
                });
            }
            let scratch = slot.as_mut()?;
            let f = f.take()?;
            Some(f(MemStack::new(&mut scratch.buf)))
        });
        match (reused, f) {
            (Some(r), _) => r,
            (None, Some(f)) => f(MemStack::new(&mut MemBuffer::new(req))),
            (None, None) => unreachable!("closure consumed without a result"),
        }
    }
}

/// Eigenvalues closer than this, relative to the largest one, count as equal.
const EIGEN_TIE: f64 = 1e-9;

/// Position of entry `(i, j)`, `j <= i`, of a packed lower triangle.
pub(crate) const fn packed(i: usize, j: usize) -> usize {
    i * (i + 1) / 2 + j
}

/// A constant matrix and its transpose, both column-major.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ConstMatrix {
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    x: Vec<f64>,
    xt: Vec<f64>,
}

impl ConstMatrix {
    pub(crate) fn new(rows: usize, cols: usize, x: Vec<f64>) -> Self {
        let mut xt = vec![0.0; x.len()];
        transpose(rows, cols, &x, &mut xt);
        Self { rows, cols, x, xt }
    }

    pub(crate) fn row(&self, i: usize) -> &[f64] {
        &self.xt[i * self.cols..(i + 1) * self.cols]
    }

    pub(crate) fn data(&self) -> &[f64] {
        &self.x
    }

    pub(crate) fn xt_data(&self) -> &[f64] {
        &self.xt
    }

    pub(crate) fn mix_fingerprint(&self, h: &mut u64) {
        use crate::program::fnv_mix_u64;
        let Self {
            rows,
            cols,
            x,
            xt: _,
        } = self;
        fnv_mix_u64(h, *rows as u64);
        fnv_mix_u64(h, *cols as u64);
        fnv_mix_u64(h, x.len() as u64);
        for &v in x {
            fnv_mix_u64(h, v.to_bits());
        }
    }
}

/// Failure kind recorded in `work[0]` when [`ArrayMap::CirculantWhiten`] fails closed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CirculantFaultKind {
    /// Fixed embedding dimension `M` became non-PSD at sampled `(alpha, rho)`.
    NonPsdEmbedding,
    /// Hyperparameters `(alpha, rho)` left their strictly positive finite domain.
    InvalidHyperparams,
}

/// Reusable zero-allocation scratch pool for 1D and 2D circulant GP whitening inside [`ProgramScratch`].
#[derive(Clone, Debug, Default)]
pub(crate) struct CirculantScratchPool {
    scratch_1d: Vec<CirculantScratch1D>,
    scratch_2d: Vec<CirculantScratch2D>,
}

impl CirculantScratchPool {
    pub(crate) fn get_1d(&mut self, embed_size: usize) -> &mut CirculantScratch1D {
        if let Some(pos) = self
            .scratch_1d
            .iter()
            .position(|s| s.embed_size() >= embed_size)
        {
            return &mut self.scratch_1d[pos];
        }
        self.scratch_1d.push(CirculantScratch1D::new(embed_size));
        let last = self.scratch_1d.len() - 1;
        &mut self.scratch_1d[last]
    }

    pub(crate) fn get_2d(&mut self, m1: usize, m2: usize) -> &mut CirculantScratch2D {
        if let Some(pos) = self
            .scratch_2d
            .iter()
            .position(|s| s.embed_dims() == (m1, m2))
        {
            return &mut self.scratch_2d[pos];
        }
        self.scratch_2d.push(CirculantScratch2D::new(m1, m2));
        let last = self.scratch_2d.len() - 1;
        &mut self.scratch_2d[last]
    }
}

/// Immutable compiled 1D or 2D circulant-embedding spectral whitening operator.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum CirculantWhitenOp {
    /// Fixed `Stage::Data` hyperparameters in 1D (`x = w[0..M]`).
    Fixed1D(CirculantEmbedding1D),
    /// Dynamic `Stage::Param` `(alpha, rho)` in 1D (`x = [w[0..M], alpha, rho]`).
    Dynamic1D {
        base: CirculantEmbedding1D,
        nugget: f64,
    },
    /// Fixed `Stage::Data` hyperparameters in 2D (`x = w[0..M1*M2]`).
    Fixed2D(CirculantEmbedding2D),
    /// Dynamic `Stage::Param` `(alpha, rho)` in 2D (`x = [w[0..M1*M2], alpha, rho]`).
    Dynamic2D {
        base: CirculantEmbedding2D,
        nugget: f64,
    },
}

fn mix_stationary_kernel(h: &mut u64, k: StationaryKernel) {
    use crate::program::fnv_mix_u64;
    match k {
        StationaryKernel::Rbf => fnv_mix_u64(h, 0),
        StationaryKernel::Matern32 => fnv_mix_u64(h, 1),
        StationaryKernel::Matern52 => fnv_mix_u64(h, 2),
        StationaryKernel::OrnsteinUhlenbeck => fnv_mix_u64(h, 3),
        StationaryKernel::Periodic { period } => {
            fnv_mix_u64(h, 4);
            fnv_mix_u64(h, period.to_bits());
        }
    }
}

impl CirculantWhitenOp {
    pub(crate) fn mix_fingerprint(&self, h: &mut u64) {
        use crate::program::fnv_mix_u64;
        match self {
            Self::Fixed1D(e) => {
                fnv_mix_u64(h, 1);
                fnv_mix_u64(h, e.dim() as u64);
                fnv_mix_u64(h, e.embed_size() as u64);
                fnv_mix_u64(h, e.spacing().to_bits());
                mix_stationary_kernel(h, e.kernel());
                fnv_mix_u64(h, e.alpha().to_bits());
                fnv_mix_u64(h, e.rho().to_bits());
                fnv_mix_u64(h, e.nugget().to_bits());
                fnv_mix_u64(h, u64::from(e.is_periodic()));
                fnv_mix_u64(h, e.min_eig_tol().to_bits());
            }
            Self::Dynamic1D { base, nugget } => {
                fnv_mix_u64(h, 2);
                fnv_mix_u64(h, base.dim() as u64);
                fnv_mix_u64(h, base.embed_size() as u64);
                fnv_mix_u64(h, base.spacing().to_bits());
                mix_stationary_kernel(h, base.kernel());
                fnv_mix_u64(h, nugget.to_bits());
                fnv_mix_u64(h, u64::from(base.is_periodic()));
                fnv_mix_u64(h, base.min_eig_tol().to_bits());
            }
            Self::Fixed2D(e) => {
                fnv_mix_u64(h, 3);
                fnv_mix_u64(h, e.n1() as u64);
                fnv_mix_u64(h, e.n2() as u64);
                fnv_mix_u64(h, e.m1() as u64);
                fnv_mix_u64(h, e.m2() as u64);
                fnv_mix_u64(h, e.spacing_x().to_bits());
                fnv_mix_u64(h, e.spacing_y().to_bits());
                mix_stationary_kernel(h, e.kernel());
                fnv_mix_u64(h, e.alpha().to_bits());
                fnv_mix_u64(h, e.rho().to_bits());
                fnv_mix_u64(h, e.nugget().to_bits());
                fnv_mix_u64(h, u64::from(e.is_periodic()));
                fnv_mix_u64(h, e.min_eig_tol().to_bits());
            }
            Self::Dynamic2D { base, nugget } => {
                fnv_mix_u64(h, 4);
                fnv_mix_u64(h, base.n1() as u64);
                fnv_mix_u64(h, base.n2() as u64);
                fnv_mix_u64(h, base.m1() as u64);
                fnv_mix_u64(h, base.m2() as u64);
                fnv_mix_u64(h, base.spacing_x().to_bits());
                fnv_mix_u64(h, base.spacing_y().to_bits());
                mix_stationary_kernel(h, base.kernel());
                fnv_mix_u64(h, nugget.to_bits());
                fnv_mix_u64(h, u64::from(base.is_periodic()));
                fnv_mix_u64(h, base.min_eig_tol().to_bits());
            }
        }
    }

    pub(crate) const fn n_in(&self) -> usize {
        match self {
            Self::Fixed1D(e) => e.embed_size(),
            Self::Dynamic1D { base, .. } => base.embed_size() + 2,
            Self::Fixed2D(e) => e.embed_size(),
            Self::Dynamic2D { base, .. } => base.embed_size() + 2,
        }
    }

    pub(crate) const fn n_out(&self) -> usize {
        match self {
            Self::Fixed1D(e) => e.dim(),
            Self::Dynamic1D { base, .. } => base.dim(),
            Self::Fixed2D(e) => e.dim(),
            Self::Dynamic2D { base, .. } => base.dim(),
        }
    }

    pub(crate) const fn n_work(&self) -> usize {
        match self {
            Self::Fixed1D(_) | Self::Fixed2D(_) => 1,
            Self::Dynamic1D { base, .. } => 1 + base.half_spectrum_len(),
            Self::Dynamic2D { base, .. } => 1 + base.half_spectrum_len(),
        }
    }

    pub(crate) fn fault_from_work(work: &[f64]) -> Option<CirculantFaultKind> {
        let flag = *work.first()?;
        if flag.to_bits() == 1.0_f64.to_bits() {
            Some(CirculantFaultKind::NonPsdEmbedding)
        } else if flag.to_bits() == 2.0_f64.to_bits() {
            Some(CirculantFaultKind::InvalidHyperparams)
        } else {
            None
        }
    }

    pub(crate) fn forward_with_pool(
        &self,
        x: &[f64],
        out: &mut [f64],
        work: &mut [f64],
        pool: &mut CirculantScratchPool,
    ) -> bool {
        match self {
            Self::Fixed1D(emb) => {
                work[0] = 0.0;
                let s = pool.get_1d(emb.embed_size());
                emb.forward_into(x, out, s);
                true
            }
            Self::Dynamic1D { base, nugget } => {
                let m = base.embed_size();
                let (w, hp) = x.split_at(m);
                let (alpha, rho) = (hp[0], hp[1]);
                let (flag, sqrt_eigs) = work.split_at_mut(1);
                if !(alpha > 0.0 && alpha.is_finite() && rho > 0.0 && rho.is_finite()) {
                    flag[0] = 3.0;
                    out.fill(f64::NAN);
                    return false;
                }
                let s = pool.get_1d(m);
                match base.eval_sqrt_eigvals_into(alpha, rho, *nugget, sqrt_eigs, s) {
                    Ok(()) => {
                        flag[0] = 0.0;
                        base.forward_with_sqrt_eigs_into(w, sqrt_eigs, out, s);
                        true
                    }
                    Err(CirculantError::EmbeddingNotPsd { .. }) => {
                        flag[0] = 1.0;
                        out.fill(f64::NAN);
                        false
                    }
                    Err(_) => {
                        flag[0] = 2.0;
                        out.fill(f64::NAN);
                        false
                    }
                }
            }
            Self::Fixed2D(emb) => {
                work[0] = 0.0;
                let s = pool.get_2d(emb.m1(), emb.m2());
                emb.forward_into(x, out, s);
                true
            }
            Self::Dynamic2D { base, nugget } => {
                let m = base.embed_size();
                let (w, hp) = x.split_at(m);
                let (alpha, rho) = (hp[0], hp[1]);
                let (flag, sqrt_eigs) = work.split_at_mut(1);
                if !(alpha > 0.0 && alpha.is_finite() && rho > 0.0 && rho.is_finite()) {
                    flag[0] = 3.0;
                    out.fill(f64::NAN);
                    return false;
                }
                let s = pool.get_2d(base.m1(), base.m2());
                match base.eval_sqrt_eigvals_into(alpha, rho, *nugget, sqrt_eigs, s) {
                    Ok(()) => {
                        flag[0] = 0.0;
                        base.forward_with_sqrt_eigs_into(w, sqrt_eigs, out, s);
                        true
                    }
                    Err(CirculantError::EmbeddingNotPsd { .. }) => {
                        flag[0] = 1.0;
                        out.fill(f64::NAN);
                        false
                    }
                    Err(_) => {
                        flag[0] = 2.0;
                        out.fill(f64::NAN);
                        false
                    }
                }
            }
        }
    }

    pub(crate) fn vjp_with_pool(
        &self,
        x: &[f64],
        work: &[f64],
        g_out: &[f64],
        g_in: &mut [f64],
        pool: &mut CirculantScratchPool,
    ) {
        if work.first().is_some_and(|&f| f != 0.0) {
            g_in.fill(f64::NAN);
            return;
        }
        match self {
            Self::Fixed1D(emb) => {
                let s = pool.get_1d(emb.embed_size());
                emb.adjoint_add_with_sqrt_eigs_into(g_out, emb.sqrt_eigvals_rfft(), g_in, s);
            }
            Self::Dynamic1D { base, .. } => {
                let m = base.embed_size();
                let (w, hp) = x.split_at(m);
                let (alpha, rho) = (hp[0], hp[1]);
                let (g_w, g_hp) = g_in.split_at_mut(m);
                let s = pool.get_1d(m);
                let hg = base.adjoint_and_hyperparam_grad_add_with_sqrt_eigs(
                    w,
                    g_out,
                    alpha,
                    rho,
                    &work[1..],
                    g_w,
                    s,
                );
                g_hp[0] += hg.d_alpha;
                g_hp[1] += hg.d_rho;
            }
            Self::Fixed2D(emb) => {
                let s = pool.get_2d(emb.m1(), emb.m2());
                emb.adjoint_add_with_sqrt_eigs_into(g_out, emb.sqrt_eigvals_rfft2(), g_in, s);
            }
            Self::Dynamic2D { base, .. } => {
                let m = base.embed_size();
                let (w, hp) = x.split_at(m);
                let (alpha, rho) = (hp[0], hp[1]);
                let (g_w, g_hp) = g_in.split_at_mut(m);
                let s = pool.get_2d(base.m1(), base.m2());
                let hg = base.adjoint_and_hyperparam_grad_add_with_sqrt_eigs(
                    w,
                    g_out,
                    alpha,
                    rho,
                    &work[1..],
                    g_w,
                    s,
                );
                g_hp[0] += hg.d_alpha;
                g_hp[1] += hg.d_rho;
            }
        }
    }
}

/// See the [module docs](self) for the storage conventions.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum ArrayMap {
    /// `L` with `A = L L'`; packed `A` to packed `L`.
    Cholesky { n: usize },
    /// `L^-1 b`; packed `L`, then `b`.
    SolveLower { n: usize },
    /// `L^-1 B` for `n x n` lower-triangular `L` and `n x rhs` column-major `B`;
    /// packed `L`, then `B` (`n * rhs`).
    SolveLowerMulti { n: usize, rhs: usize },
    /// Overflow/underflow-safe Euclidean hypotenuse `hypot(a, b) = sqrt(a^2 + b^2)`.
    Hypot,
    /// Plate-batched `hypot(a[i], b[i])` for `n` lanes (`a[0..n]`, then `b[0..n]`).
    HypotBatch { n: usize },
    /// Conditional branch: runs only the active sub-program in forward and reverse mode.
    CondBranch(Box<CondBranch>),
    /// Plate-batched conditional branch over `n_lanes` structurally identical calls in `SoA`
    /// layout: inputs `[lhs, rhs, cap_0, ..., cap_{m-1}]` (each of length `n_lanes`), outputs
    /// `[out_0, ..., out_{r-1}]` (each of length `n_lanes`).
    CondBranchBatch {
        branch: Box<CondBranch>,
        n_lanes: usize,
    },
    /// Lane-vectorized straight-line masked select over `n_lanes` lanes in `SoA` layout:
    /// inputs `[lhs[0..n], rhs[0..n], then_v[0..n], else_v[0..n]]`, outputs `[out[0..n]]`.
    /// Only emitted when both branch values are proven non-faulting and overflow-safe on
    /// untaken lanes; `NaN` condition operands produce `NaN` outputs and adjoints.
    SelectBatch { cmp: CmpOp, n_lanes: usize },
    /// Eigenvalues (ascending), then eigenvectors by column, of a packed symmetric matrix.
    ///
    /// The derivative couples each pair of eigenvectors by a difference divided by their
    /// eigenvalue gap. For a numerically repeated eigenvalue that quotient is pure rounding
    /// error, so it is left out. This is exact whenever the parameters do not move `A` within
    /// the repeated eigenspace, as for a smooth kernel plus a constant diagonal.
    Eigen { n: usize },
    /// Packed `L` to packed `L L'`.
    LowerSelfTranspose { n: usize },
    /// `A B` with `A` of shape `r x k` and `B` of shape `k x c`. An argument that is not
    /// `active` is constant, and its derivative is skipped.
    MatMul {
        r: usize,
        k: usize,
        c: usize,
        active: [bool; 2],
    },
    /// `X B` for a constant `X` (`r x k`) and active `B` (`k x c`, `c = 1` for matrix-vector).
    ConstMatMul { m: ConstMatrix, c: usize },
    /// `x_1..x_n` with `x_t = a_t + b x_(t-1)`; arguments `x_0, b, a_1..a_n`.
    Recurrence { n: usize },
    /// Row-wise `log_sum_exp`: `rows x cols` matrix producing `rows` outputs
    /// `lse[i] = m_i + ln(sum_j exp(x[i, j] - m_i))`. When `col_major` is `true`, input and
    /// cached softmax weights are laid out column-major (`entry(i, j)` at `j * rows + i`).
    LogSumExpRows {
        rows: usize,
        cols: usize,
        col_major: bool,
    },
    /// Fused 2-layer tanh MLP (`X * W1 [+ b1] -> tanh -> * W2 [+ b2] -> softmax/logit loss`)
    /// with 24-row L1-resident tiled forward + backward passes.
    FusedDenseMlp(Box<FusedDenseMlp>),
    /// `c_i + sum_j k_ij x[a_ij]` for many rows of a few terms.
    SparseRows(Box<SparseRows>),
    /// Log-likelihoods of a [`Bundle`] of hidden Markov chains.
    Hmm(Bundle),
    /// Exact sparse Gaussian triangular transport `(Q_lower, v, u) -> (x, log_jac)` where
    /// `Q = L L^T`, `x = L^{-T}(v + u)`, and `log_jac = -sum_i ln(L_{ii})`.
    GaussTransport(Arc<SparseGaussianPlan>),
    /// Exact sparse dynamic Gaussian block marginalization `(Q_lower, b) -> log_marginal` where
    /// `log_marginal = 0.5 * b^T Q^{-1} b - 0.5 * log det(Q) + (dim/2) ln(2π)` and reverse-mode
    /// VJP uses `DynamicBlock.dynamicBlock_logMarginal_deriv` + `takahashi_selected_inverse`.
    GaussMarginal(Arc<SparseGaussianPlan>),
    /// Exact 1D/2D circulant-embedding spectral whitening `f = P Q diag(sqrt(lambda)) w`
    /// with exact `O(M log M)` reverse-mode adjoint and hyperparameter VJP.
    CirculantWhiten(Arc<CirculantWhitenOp>),
    /// States at the output times, by time, of an initial value problem.
    Rk45(Box<Rk45>),
    /// Stiff initial value problem integrated by adaptive variable-order BDF1–BDF5 with exact
    /// staggered-corrector forward sensitivities.
    Bdf(Box<Bdf>),
    /// Nonlinear algebraic root-finder `F(y*, theta) = 0` with damped Newton-Raphson + Armijo
    /// line search and exact Implicit Function Theorem reverse-mode VJP.
    AlgebraSolver(Box<AlgebraSolver>),
    /// Regularized lower incomplete gamma `P(a, x)` (`[a, x] -> [P]`).
    GammaP,
    /// Regularized upper incomplete gamma `Q(a, x)` (`[a, x] -> [Q]`).
    GammaQ,
    /// Log regularized lower incomplete gamma `ln P(a, x)` (`[a, x] -> [ln P]`).
    LogGammaP,
    /// Log regularized upper incomplete gamma `ln Q(a, x)` (`[a, x] -> [ln Q]`).
    LogGammaQ,
    /// Regularized incomplete beta `I_x(a, b)` (`[a, b, x] -> [I]`).
    IncBeta,
    /// Log regularized incomplete beta `ln I_x(a, b)` (`[a, b, x] -> [ln I]`).
    LogIncBeta,
    /// Complementary log regularized incomplete beta `ln(1 - I_x(a, b))` (`[a, b, x] -> [ln(1 - I)]`).
    LogIncBetaComp,
    /// Cancellation-free `ln I_{u / (u + v)}(a, b)` (`[a, b, u, v] -> [ln I]`).
    LogIncBetaRatio,
    /// Log complementary CDF `ln P(X > x)` of `student_t(nu, mu, sigma)` (`[x, nu, mu, sigma] -> [lccdf]`).
    StudentTLccdf,
    /// Log CDF `ln P(X <= x)` of `half_student_t(nu, sigma)` (`[x, nu, sigma] -> [lcdf]`).
    HalfStudentTLcdf,
    /// Piecewise-constant integer floor `floor(x)` (`[x] -> [floor(x)]`, zero derivative a.e.).
    Floor,
    /// Piecewise-constant integer ceiling `ceil(x)` (`[x] -> [ceil(x)]`, zero derivative a.e.).
    Ceil,
}

impl ArrayMap {
    /// Returns `true` iff this map holds a conditional sub-program whose taken branch failed an
    /// [`UnOp::AssertPosFinite`] domain guard during the last forward pass.
    ///
    /// Matches [`ArrayMap`] exhaustively so any future subprogram-carrying variant must be
    /// handled explicitly.
    #[must_use]
    pub(crate) fn has_failed_pos_finite_guard(&self, work: &[f64]) -> bool {
        match self {
            Self::CondBranch(br) => br.has_failed_pos_finite_guard_single(work),
            Self::CondBranchBatch { branch, n_lanes } => {
                branch.has_failed_pos_finite_guard_batch(*n_lanes, work)
            }
            Self::Cholesky { .. }
            | Self::SolveLower { .. }
            | Self::SolveLowerMulti { .. }
            | Self::Hypot
            | Self::HypotBatch { .. }
            | Self::SelectBatch { .. }
            | Self::Eigen { .. }
            | Self::LowerSelfTranspose { .. }
            | Self::MatMul { .. }
            | Self::ConstMatMul { .. }
            | Self::Recurrence { .. }
            | Self::LogSumExpRows { .. }
            | Self::FusedDenseMlp(_)
            | Self::SparseRows(_)
            | Self::Hmm(_)
            | Self::GaussTransport(_)
            | Self::GaussMarginal(_)
            | Self::CirculantWhiten(_)
            | Self::Rk45(_)
            | Self::Bdf(_)
            | Self::AlgebraSolver(_)
            | Self::GammaP
            | Self::GammaQ
            | Self::LogGammaP
            | Self::LogGammaQ
            | Self::IncBeta
            | Self::LogIncBeta
            | Self::LogIncBetaComp
            | Self::LogIncBetaRatio
            | Self::StudentTLccdf
            | Self::HalfStudentTLcdf
            | Self::Floor
            | Self::Ceil => false,
        }
    }

    /// Mix all immutable structural content of this [`ArrayMap`] into `h` (zero pointer hashing).
    pub(crate) fn mix_fingerprint(&self, h: &mut u64) {
        use crate::program::{fnv_mix_bytes, fnv_mix_u64};
        match self {
            Self::Cholesky { n } => {
                fnv_mix_u64(h, 1);
                fnv_mix_u64(h, *n as u64);
            }
            Self::SolveLower { n } => {
                fnv_mix_u64(h, 2);
                fnv_mix_u64(h, *n as u64);
            }
            Self::SolveLowerMulti { n, rhs } => {
                fnv_mix_u64(h, 3);
                fnv_mix_u64(h, *n as u64);
                fnv_mix_u64(h, *rhs as u64);
            }
            Self::Hypot => fnv_mix_u64(h, 4),
            Self::HypotBatch { n } => {
                fnv_mix_u64(h, 5);
                fnv_mix_u64(h, *n as u64);
            }
            Self::CondBranch(br) => {
                fnv_mix_u64(h, 6);
                br.mix_fingerprint(h);
            }
            Self::CondBranchBatch { branch, n_lanes } => {
                fnv_mix_u64(h, 7);
                branch.mix_fingerprint(h);
                fnv_mix_u64(h, *n_lanes as u64);
            }
            Self::SelectBatch { cmp, n_lanes } => {
                fnv_mix_u64(h, 8);
                fnv_mix_u64(h, *cmp as u64);
                fnv_mix_u64(h, *n_lanes as u64);
            }
            Self::Eigen { n } => {
                fnv_mix_u64(h, 9);
                fnv_mix_u64(h, *n as u64);
            }
            Self::LowerSelfTranspose { n } => {
                fnv_mix_u64(h, 10);
                fnv_mix_u64(h, *n as u64);
            }
            Self::MatMul { r, k, c, active } => {
                fnv_mix_u64(h, 11);
                fnv_mix_u64(h, *r as u64);
                fnv_mix_u64(h, *k as u64);
                fnv_mix_u64(h, *c as u64);
                fnv_mix_u64(h, u64::from(active[0]));
                fnv_mix_u64(h, u64::from(active[1]));
            }
            Self::ConstMatMul { m, c } => {
                fnv_mix_u64(h, 12);
                m.mix_fingerprint(h);
                fnv_mix_u64(h, *c as u64);
            }
            Self::Recurrence { n } => {
                fnv_mix_u64(h, 13);
                fnv_mix_u64(h, *n as u64);
            }
            Self::LogSumExpRows {
                rows,
                cols,
                col_major,
            } => {
                fnv_mix_u64(h, 14);
                fnv_mix_u64(h, *rows as u64);
                fnv_mix_u64(h, *cols as u64);
                fnv_mix_u64(h, u64::from(*col_major));
            }
            Self::FusedDenseMlp(mlp) => {
                fnv_mix_u64(h, 15);
                mlp.mix_fingerprint(h);
            }
            Self::SparseRows(rows) => {
                fnv_mix_u64(h, 16);
                rows.mix_fingerprint(h);
            }
            Self::Hmm(chains) => {
                fnv_mix_u64(h, 17);
                // `Bundle` contains only pure immutable `usize`/`Vec<u32>`/`Vec<usize>`/`f64`
                // structures with deterministic `Debug` formatting.
                fnv_mix_bytes(h, format!("{chains:?}").as_bytes());
            }
            Self::GaussTransport(plan) => {
                fnv_mix_u64(h, 18);
                plan.mix_fingerprint(h);
            }
            Self::GaussMarginal(plan) => {
                fnv_mix_u64(h, 19);
                plan.mix_fingerprint(h);
            }
            Self::CirculantWhiten(op) => {
                fnv_mix_u64(h, 35);
                op.mix_fingerprint(h);
            }
            Self::Rk45(ode) => {
                fnv_mix_u64(h, 20);
                ode.mix_fingerprint(h);
            }
            Self::Bdf(ode) => {
                fnv_mix_u64(h, 33);
                ode.mix_fingerprint(h);
            }
            Self::AlgebraSolver(alg) => {
                fnv_mix_u64(h, 34);
                alg.mix_fingerprint(h);
            }
            Self::GammaP => fnv_mix_u64(h, 21),
            Self::GammaQ => fnv_mix_u64(h, 22),
            Self::LogGammaP => fnv_mix_u64(h, 23),
            Self::LogGammaQ => fnv_mix_u64(h, 24),
            Self::IncBeta => fnv_mix_u64(h, 25),
            Self::LogIncBeta => fnv_mix_u64(h, 26),
            Self::LogIncBetaComp => fnv_mix_u64(h, 27),
            Self::LogIncBetaRatio => fnv_mix_u64(h, 28),
            Self::StudentTLccdf => fnv_mix_u64(h, 29),
            Self::HalfStudentTLcdf => fnv_mix_u64(h, 30),
            Self::Floor => fnv_mix_u64(h, 31),
            Self::Ceil => fnv_mix_u64(h, 32),
        }
    }

    pub(crate) fn n_in(&self) -> usize {
        match self {
            Self::Cholesky { n } | Self::Eigen { n } | Self::LowerSelfTranspose { n } => {
                packed(*n, 0)
            }
            Self::SolveLower { n } => packed(*n, 0) + *n,
            Self::SolveLowerMulti { n, rhs } => packed(*n, 0) + *n * *rhs,
            Self::Hypot | Self::GammaP | Self::GammaQ | Self::LogGammaP | Self::LogGammaQ => 2,
            Self::HypotBatch { n } => 2 * *n,
            Self::CondBranch(br) => 2 + br.n_captured,
            Self::CondBranchBatch { branch, n_lanes } => (2 + branch.n_captured) * *n_lanes,
            Self::SelectBatch { n_lanes, .. } => 4 * *n_lanes,
            Self::MatMul { r, k, c, .. } => (*r + *c) * *k,
            Self::ConstMatMul { m, c } => m.cols * *c,
            Self::Recurrence { n } => *n + 2,
            Self::LogSumExpRows { rows, cols, .. } => *rows * *cols,
            Self::FusedDenseMlp(mlp) => mlp.n_in(),
            Self::SparseRows(rows) => rows.n_in(),
            Self::Hmm(chains) => chains.n_in(),
            Self::GaussTransport(plan) => plan.a_nnz() + 2 * plan.dim(),
            Self::GaussMarginal(plan) => plan.a_nnz() + plan.dim(),
            Self::CirculantWhiten(op) => op.n_in(),
            Self::Rk45(ode) => ode.n_in(),
            Self::Bdf(ode) => ode.n_in(),
            Self::AlgebraSolver(alg) => alg.n_in(),
            Self::IncBeta | Self::LogIncBeta | Self::LogIncBetaComp | Self::HalfStudentTLcdf => 3,
            Self::LogIncBetaRatio | Self::StudentTLccdf => 4,
            Self::Floor | Self::Ceil => 1,
        }
    }

    pub(crate) fn n_out(&self) -> usize {
        match self {
            Self::Cholesky { n } | Self::LowerSelfTranspose { n } => packed(*n, 0),
            Self::SolveLower { n } | Self::Recurrence { n } | Self::HypotBatch { n } => *n,
            Self::SolveLowerMulti { n, rhs } => *n * *rhs,
            Self::Hypot
            | Self::FusedDenseMlp(_)
            | Self::GaussMarginal(_)
            | Self::GammaP
            | Self::GammaQ
            | Self::LogGammaP
            | Self::LogGammaQ
            | Self::IncBeta
            | Self::LogIncBeta
            | Self::LogIncBetaComp
            | Self::LogIncBetaRatio
            | Self::StudentTLccdf
            | Self::HalfStudentTLcdf
            | Self::Floor
            | Self::Ceil => 1,
            Self::CondBranch(br) => br.n_out,
            Self::CondBranchBatch { branch, n_lanes } => branch.n_out * *n_lanes,
            Self::SelectBatch { n_lanes, .. } => *n_lanes,
            Self::Eigen { n } => *n * (*n + 1),
            Self::MatMul { r, c, .. } => *r * *c,
            Self::ConstMatMul { m, c } => m.rows * *c,
            Self::LogSumExpRows { rows, .. } => *rows,
            Self::SparseRows(rows) => rows.n_out(),
            Self::Hmm(chains) => chains.lanes(),
            Self::GaussTransport(plan) => plan.dim() + 1,
            Self::CirculantWhiten(op) => op.n_out(),
            Self::Rk45(ode) => ode.n_out(),
            Self::Bdf(ode) => ode.n_out(),
            Self::AlgebraSolver(alg) => alg.n_out(),
        }
    }

    /// Length of the buffer that carries intermediate results from [`Self::forward`] to
    /// [`Self::vjp`].
    pub(crate) fn n_work(&self) -> usize {
        match self {
            #[cfg(feature = "faer")]
            Self::Cholesky { n } if *n >= CHOLESKY_FAER_MIN_DIM => 3 * *n * *n,
            #[cfg(feature = "faer")]
            Self::SolveLowerMulti { n, .. } => 2 * *n * *n,
            Self::CondBranch(br) => {
                let then_len = br.then_prog.n_vals() + br.then_prog.n_aux();
                let else_len = br.else_prog.n_vals() + br.else_prog.n_aux();
                1 + if then_len > else_len {
                    then_len
                } else {
                    else_len
                }
            }
            Self::CondBranchBatch { branch, n_lanes } => branch.batch_work_len(*n_lanes),
            Self::Eigen { n } => 3 * *n * *n + 2 * *n,
            #[cfg(feature = "faer")]
            Self::MatMul { .. } => 0,
            #[cfg(not(feature = "faer"))]
            Self::MatMul { r, k, c, .. } => (*r + *c) * *k,
            Self::LogSumExpRows { rows, cols, .. } if *cols >= 2 => *rows * *cols,
            Self::FusedDenseMlp(mlp) => mlp.n_work(),
            Self::Hmm(chains) => chains.n_work(),
            Self::GaussTransport(plan) => 2 * plan.l_nnz() + plan.dim(),
            Self::GaussMarginal(plan) => 2 * plan.l_nnz() + plan.dim(),
            Self::CirculantWhiten(op) => op.n_work(),
            Self::Rk45(ode) => ode.n_work(),
            Self::Bdf(ode) => ode.n_work(),
            Self::AlgebraSolver(alg) => alg.n_work(),
            Self::GammaP | Self::GammaQ | Self::LogGammaP | Self::LogGammaQ => 2,
            Self::IncBeta | Self::LogIncBeta | Self::LogIncBetaComp | Self::HalfStudentTLcdf => 3,
            Self::LogIncBetaRatio | Self::StudentTLccdf => 4,
            _ => 0,
        }
    }

    /// Interval containing output `i` whenever it is not NaN.
    pub(crate) fn range(&self, i: usize) -> (f64, f64) {
        match self {
            // Diagonal entries of a Cholesky factor.
            Self::Cholesky { n } if (0..*n).any(|d| packed(d, d) == i) => (0.0, f64::INFINITY),
            Self::Hypot | Self::HypotBatch { .. } => (0.0, f64::INFINITY),
            Self::GammaP | Self::GammaQ | Self::IncBeta => (0.0, 1.0),
            Self::LogGammaP
            | Self::LogGammaQ
            | Self::LogIncBeta
            | Self::LogIncBetaComp
            | Self::LogIncBetaRatio
            | Self::StudentTLccdf
            | Self::HalfStudentTLcdf => (f64::NEG_INFINITY, 0.0),
            _ => (f64::NEG_INFINITY, f64::INFINITY),
        }
    }

    /// Operand lengths `(n_a, n_b)` for two-operand array maps that can read and accumulate
    /// their two inputs through independent [`Index`](crate::program::Index) slices.
    pub(crate) const fn pair_lens(&self) -> Option<(usize, usize)> {
        match self {
            Self::MatMul { r, k, c, .. } => Some((*r * *k, *k * *c)),
            Self::SolveLower { n } => Some((packed(*n, 0), *n)),
            Self::HypotBatch { n } => Some((*n, *n)),
            Self::Recurrence { n } => Some((2, *n)),
            _ => None,
        }
    }

    /// Which of the two operands of a [`Self::pair_lens`] map receive VJP updates.
    pub(crate) const fn pair_active(&self) -> [bool; 2] {
        match self {
            Self::MatMul { active, .. } => *active,
            _ => [true, true],
        }
    }

    pub(crate) fn forward_pair(&self, a: &[f64], b: &[f64], out: &mut [f64], work: &mut [f64]) {
        let _ = work;
        match self {
            Self::MatMul { r, k, c, .. } => matmul_forward(*r, *k, *c, a, b, out),
            Self::SolveLower { n } => {
                for i in 0..*n {
                    let (z, rest) = out.split_at_mut(i);
                    rest[0] = (b[i] - simd::dot(&a[packed(i, 0)..][..i], z)) / a[packed(i, i)];
                }
            }
            Self::HypotBatch { .. } => vmath::hypot(a, b, out),
            Self::Recurrence { .. } => {
                let mut last = a[0];
                let coef = a[1];
                for (o, &ai) in out.iter_mut().zip(b) {
                    last = ai + coef * last;
                    *o = last;
                }
            }
            _ => unreachable!("forward_pair called on single-operand ArrayMap"),
        }
    }

    /// Two-operand VJP corresponding to [`Self::forward_pair`]: adds the vector-Jacobian
    /// product with `g_out` into `g_a` and `g_b`. `g_out` may be overwritten.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn vjp_pair(
        &self,
        a: &[f64],
        b: &[f64],
        out: &[f64],
        work: &mut [f64],
        g_out: &mut [f64],
        g_a: &mut [f64],
        g_b: &mut [f64],
    ) {
        match self {
            Self::MatMul { r, k, c, active } => {
                matmul_vjp(*r, *k, *c, *active, a, b, work, g_out, g_a, g_b);
            }
            Self::SolveLower { n } => {
                let _ = b;
                for i in (0..*n).rev() {
                    let row = packed(i, 0)..packed(i, i);
                    let g = g_out[i] / a[row.end];
                    g_b[i] += g;
                    simd::axpy(&mut g_out[..i], -g, &a[row.clone()]);
                    simd::axpy(&mut g_a[row.start..=row.end], -g, &out[..=i]);
                }
            }
            Self::HypotBatch { .. } => vmath::hypot_grad(a, b, out, g_out, g_a, g_b),
            Self::Recurrence { n } => {
                let _ = b;
                // `g` is the full adjoint of `x_t`, `later` its part from the later values.
                let (mut later, mut g_coef) = (0.0, 0.0);
                for t in (0..*n).rev() {
                    let g = g_out[t] + later;
                    g_b[t] += g;
                    g_coef += g * if t == 0 { a[0] } else { out[t - 1] };
                    later = a[1] * g;
                }
                g_a[0] += later;
                g_a[1] += g_coef;
            }
            _ => unreachable!("vjp_pair called on single-operand ArrayMap"),
        }
    }

    pub(crate) fn forward(&self, x: &[f64], out: &mut [f64], work: &mut [f64]) {
        self.forward_mode::<true>(x, out, work);
    }

    pub(crate) fn forward_mode<const GRAD: bool>(
        &self,
        x: &[f64],
        out: &mut [f64],
        work: &mut [f64],
    ) {
        if let Some((na, _)) = self.pair_lens() {
            let (a, b) = x.split_at(na);
            self.forward_pair(a, b, out, work);
            return;
        }
        let ok = match self {
            Self::Cholesky { n } => cholesky_dispatch(*n, x, out, work),
            Self::SolveLowerMulti { n, rhs } => {
                solve_lower_multi_forward(*n, *rhs, x, out, work);
                true
            }
            Self::Hypot => {
                out[0] = x[0].hypot(x[1]);
                true
            }
            Self::CondBranch(br) => {
                if x[0].is_nan() || x[1].is_nan() {
                    work[0] = -1.0;
                    false
                } else {
                    let take_then = br.cmp.eval(x[0], x[1]);
                    work[0] = if take_then { 1.0 } else { 0.0 };
                    let (prog, out_pos) = if take_then {
                        (&br.then_prog, &br.then_out)
                    } else {
                        (&br.else_prog, &br.else_out)
                    };
                    with_branch_scratch(|sc| {
                        prog.forward(sc, |slots| slots.copy_from_slice(&x[2..]));
                        for (dst, &pos) in out.iter_mut().zip(out_pos) {
                            *dst = sc.vals[pos as usize];
                        }
                        let nv = prog.n_vals();
                        let na = prog.n_aux();
                        work[1..=nv].copy_from_slice(&sc.vals[..nv]);
                        work[1 + nv..1 + nv + na].copy_from_slice(&sc.aux[..na]);
                    });
                    true
                }
            }
            Self::CondBranchBatch { branch, n_lanes } => {
                branch.forward_batch_flat(*n_lanes, x, out, work);
                true
            }
            Self::SelectBatch { cmp, n_lanes } => {
                let n = *n_lanes;
                let lhs = &x[0..n];
                let rhs = &x[n..2 * n];
                let then_v = &x[2 * n..3 * n];
                let else_v = &x[3 * n..4 * n];
                for l in 0..n {
                    let a = lhs[l];
                    let b = rhs[l];
                    out[l] = if a.is_nan() || b.is_nan() {
                        f64::NAN
                    } else if cmp.eval(a, b) {
                        then_v[l]
                    } else {
                        else_v[l]
                    };
                }
                true
            }
            Self::Eigen { n } => {
                let (w, v) = out.split_at_mut(*n);
                let (full, work) = work.split_at_mut(n * n);
                for i in 0..*n {
                    for j in 0..=i {
                        full[i + n * j] = x[packed(i, j)];
                        full[j + n * i] = x[packed(i, j)];
                    }
                }
                let ok = symmetric_eigen(full, w, v, &mut work[..2 * n]);
                if ok {
                    // Canonical deterministic column-sign convention (shared with `numenomics-ref`):
                    // for each eigenvector column j, pick the smallest row index i whose |v[i, j]|
                    // is within 1e-12 relative tolerance of max_r |v[r, j]|, and negate the column
                    // if v[i, j] < 0.0. For repeated eigenvalues, eigenvectors span a rotationally
                    // non-unique subspace so sign canonicalization alone does not fix basis rotation.
                    for j in 0..*n {
                        let col = &mut v[j * *n..(j + 1) * *n];
                        let max_abs = col.iter().fold(0.0_f64, |acc, &val| acc.max(val.abs()));
                        if max_abs > 0.0 {
                            let thresh = max_abs * (1.0 - 1e-12);
                            if let Some(&pivot) = col.iter().find(|&&val| val.abs() >= thresh)
                                && pivot < 0.0
                            {
                                for entry in col.iter_mut() {
                                    *entry = -*entry;
                                }
                            }
                        }
                    }
                }
                ok
            }
            Self::LowerSelfTranspose { n } => {
                for i in 0..*n {
                    for j in 0..=i {
                        let (li, lj) = (&x[packed(i, 0)..], &x[packed(j, 0)..]);
                        out[packed(i, j)] = simd::dot(&li[..=j], &lj[..=j]);
                    }
                }
                true
            }
            Self::ConstMatMul { m, c } => {
                matmul_forward(m.rows, m.cols, *c, &m.x, x, out);
                true
            }
            Self::LogSumExpRows {
                rows,
                cols,
                col_major,
            } => {
                if *col_major {
                    vmath::log_sum_exp_cols(*rows, *cols, x, out, work);
                } else {
                    log_sum_exp_rows_forward(*rows, *cols, x, out, work);
                }
                true
            }
            Self::FusedDenseMlp(mlp) => {
                mlp.forward::<GRAD>(x, out, work);
                true
            }
            Self::SparseRows(rows) => {
                rows.forward(x, out);
                true
            }
            Self::Hmm(chains) => {
                chains.forward(x, out, work);
                true
            }
            Self::GaussTransport(plan) => {
                let a_nnz = plan.a_nnz();
                let dim = plan.dim();
                let l_nnz = plan.l_nnz();
                let (a_lower, vu) = x.split_at(a_nnz);
                let (v, u) = vu.split_at(dim);
                let (x_out, lj_out) = out.split_at_mut(dim);
                if let Some(log_jac) =
                    plan.transport_forward_into_slices(a_lower, v, u, &mut work[..l_nnz], x_out)
                {
                    lj_out[0] = log_jac;
                    true
                } else {
                    work[..l_nnz].fill(f64::NAN);
                    false
                }
            }
            Self::GaussMarginal(plan) => {
                let a_nnz = plan.a_nnz();
                let dim = plan.dim();
                let l_nnz = plan.l_nnz();
                let (a_lower, linear_h) = x.split_at(a_nnz);
                let (l_vals, rest_work) = work.split_at_mut(l_nnz);
                let (w_star, _) = rest_work.split_at_mut(dim);
                if let Some(lp) =
                    plan.log_marginal_forward_into_slices(a_lower, linear_h, l_vals, w_star)
                {
                    out[0] = lp;
                    true
                } else {
                    l_vals.fill(f64::NAN);
                    w_star.fill(f64::NAN);
                    false
                }
            }
            Self::CirculantWhiten(op) => {
                let mut pool = CirculantScratchPool::default();
                op.forward_with_pool(x, out, work, &mut pool)
            }
            // Always call `ode.solve` (which itself runs state-only integration when
            // `n_sens() == 0`) so `GRAD = false` and `GRAD = true` define the exact same
            // numerical target density and support boundary for mixed-mode callers
            // (teleportation/IMH, MAMS, BridgeLogZ, tempered HMC).
            Self::Rk45(ode) => ode.solve(x, out, work),
            Self::Bdf(ode) => ode.solve(x, out, work),
            Self::AlgebraSolver(alg) => alg.solve(x, out, work),
            Self::GammaP => {
                if GRAD {
                    let (v, da, dx) = special::gamma_p_and_grad(x[0], x[1]);
                    out[0] = v;
                    work[0] = da;
                    work[1] = dx;
                } else {
                    out[0] = special::gamma_p(x[0], x[1]);
                }
                true
            }
            Self::GammaQ => {
                if GRAD {
                    let (v, da, dx) = special::gamma_q_and_grad(x[0], x[1]);
                    out[0] = v;
                    work[0] = da;
                    work[1] = dx;
                } else {
                    out[0] = special::gamma_q(x[0], x[1]);
                }
                true
            }
            Self::LogGammaP => {
                if GRAD {
                    let (v, da, dx) = special::log_gamma_p_and_grad(x[0], x[1]);
                    out[0] = v;
                    work[0] = da;
                    work[1] = dx;
                } else {
                    out[0] = special::log_gamma_p(x[0], x[1]);
                }
                true
            }
            Self::LogGammaQ => {
                if GRAD {
                    let (v, da, dx) = special::log_gamma_q_and_grad(x[0], x[1]);
                    out[0] = v;
                    work[0] = da;
                    work[1] = dx;
                } else {
                    out[0] = special::log_gamma_q(x[0], x[1]);
                }
                true
            }
            Self::IncBeta => {
                if GRAD {
                    let (v, da, db, dx) = special::inc_beta_and_grad(x[0], x[1], x[2]);
                    out[0] = v;
                    work[0] = da;
                    work[1] = db;
                    work[2] = dx;
                } else {
                    out[0] = special::inc_beta(x[0], x[1], x[2]);
                }
                true
            }
            Self::LogIncBeta => {
                if GRAD {
                    let (v, da, db, dx) = special::log_inc_beta_and_grad(x[0], x[1], x[2]);
                    out[0] = v;
                    work[0] = da;
                    work[1] = db;
                    work[2] = dx;
                } else {
                    out[0] = special::log_inc_beta(x[0], x[1], x[2]);
                }
                true
            }
            Self::LogIncBetaComp => {
                if GRAD {
                    let (v, da, db, dx) = special::log_inc_beta_comp_and_grad(x[0], x[1], x[2]);
                    out[0] = v;
                    work[0] = da;
                    work[1] = db;
                    work[2] = dx;
                } else {
                    out[0] = special::log_inc_beta_comp(x[0], x[1], x[2]);
                }
                true
            }
            Self::LogIncBetaRatio => {
                if GRAD {
                    let (v, da, db, du, dv) =
                        special::log_inc_beta_ratio_and_grad(x[0], x[1], x[2], x[3]);
                    out[0] = v;
                    work[0] = da;
                    work[1] = db;
                    work[2] = du;
                    work[3] = dv;
                } else {
                    out[0] = special::log_inc_beta_ratio(x[0], x[1], x[2], x[3]);
                }
                true
            }
            Self::StudentTLccdf => {
                if GRAD {
                    let (v, dx, dnu, dmu, ds) =
                        special::student_t_lccdf_and_grad(x[0], x[1], x[2], x[3]);
                    out[0] = v;
                    work[0] = dx;
                    work[1] = dnu;
                    work[2] = dmu;
                    work[3] = ds;
                } else {
                    out[0] = special::student_t_lccdf(x[0], x[1], x[2], x[3]);
                }
                true
            }
            Self::HalfStudentTLcdf => {
                if GRAD {
                    let (v, dx, dnu, ds) = special::half_student_t_lcdf_and_grad(x[0], x[1], x[2]);
                    out[0] = v;
                    work[0] = dx;
                    work[1] = dnu;
                    work[2] = ds;
                } else {
                    out[0] = special::half_student_t_lcdf(x[0], x[1], x[2]);
                }
                true
            }
            Self::Floor => {
                out[0] = x[0].floor();
                true
            }
            Self::Ceil => {
                out[0] = x[0].ceil();
                true
            }
            Self::SolveLower { .. }
            | Self::HypotBatch { .. }
            | Self::MatMul { .. }
            | Self::Recurrence { .. } => {
                unreachable!("handled by pair_lens above")
            }
        };
        if !ok {
            out.fill(f64::NAN);
        }
    }

    /// Add the vector-Jacobian product with `g_out` to `g_in`, at the arguments, outputs and
    /// work buffer of the last [`Self::forward`]. `g_out` is overwritten.
    pub(crate) fn vjp(
        &self,
        x: &[f64],
        out: &[f64],
        work: &mut [f64],
        g_out: &mut [f64],
        g_in: &mut [f64],
    ) {
        if let Some((na, _)) = self.pair_lens() {
            let (a, b) = x.split_at(na);
            let (g_a, g_b) = g_in.split_at_mut(na);
            self.vjp_pair(a, b, out, work, g_out, g_a, g_b);
            return;
        }
        match self {
            Self::Cholesky { n } => cholesky_vjp_dispatch(*n, out, work, g_out, g_in),
            Self::SolveLowerMulti { n, rhs } => {
                solve_lower_multi_vjp(*n, *rhs, x, out, work, g_out, g_in);
            }
            Self::Hypot => {
                let g = g_out[0];
                if g == 0.0 {
                    return;
                }
                let (a, b) = (x[0], x[1]);
                let m = a.abs().max(b.abs());
                if m == 0.0 {
                    return;
                }
                if m.is_finite() {
                    let (sa, sb) = (a / m, b / m);
                    let sh = sa.hypot(sb);
                    g_in[0] += g * (sa / sh);
                    g_in[1] += g * (sb / sh);
                } else {
                    g_in[0] += f64::NAN;
                    g_in[1] += f64::NAN;
                }
            }
            Self::CondBranch(br) => {
                if work[0] < 0.0 {
                    if g_out.iter().any(|&g| g != 0.0) {
                        for gi in &mut g_in[2..] {
                            *gi += f64::NAN;
                        }
                    }
                    return;
                }
                let take_then = work[0] != 0.0;
                let (prog, out_pos) = if take_then {
                    (&br.then_prog, &br.then_out)
                } else {
                    (&br.else_prog, &br.else_out)
                };
                with_branch_scratch(|sc| {
                    // Restoring `vals` from `work` overwrites the constant region of whichever
                    // program was previously bound; invalidate so the next `prepare` reloads.
                    sc.invalidate_binding();
                    let nv = prog.n_vals();
                    let na = prog.n_aux();
                    if sc.vals.len() < nv {
                        sc.vals.resize(nv, 0.0);
                    }
                    if sc.aux.len() < na {
                        sc.aux.resize(na, 0.0);
                    }
                    sc.vals[..nv].copy_from_slice(&work[1..=nv]);
                    sc.aux[..na].copy_from_slice(&work[1 + nv..1 + nv + na]);
                    prog.clear_adjoints(sc);
                    for (&g, &pos) in g_out.iter().zip(out_pos) {
                        sc.adj[pos as usize] += g;
                    }
                    prog.reverse(sc);
                    for (gi, &a) in g_in[2..].iter_mut().zip(&sc.adj[..br.n_captured]) {
                        *gi += a;
                    }
                });
            }
            Self::CondBranchBatch { branch, n_lanes } => {
                branch.vjp_batch_flat(*n_lanes, work, g_out, g_in);
            }
            Self::SelectBatch { cmp, n_lanes } => {
                let n = *n_lanes;
                let lhs = &x[0..n];
                let rhs = &x[n..2 * n];
                let (_, rest) = g_in.split_at_mut(2 * n);
                let (g_then, g_else) = rest.split_at_mut(n);
                for l in 0..n {
                    let g = g_out[l];
                    if g == 0.0 {
                        continue;
                    }
                    let a = lhs[l];
                    let b = rhs[l];
                    if a.is_nan() || b.is_nan() {
                        g_then[l] += f64::NAN;
                        g_else[l] += f64::NAN;
                    } else if cmp.eval(a, b) {
                        g_then[l] += g;
                    } else {
                        g_else[l] += g;
                    }
                }
            }
            Self::Eigen { n } => eigen_vjp(*n, out, work, g_out, g_in),
            Self::LowerSelfTranspose { n } => {
                for i in 0..*n {
                    for j in 0..=i {
                        let g = g_out[packed(i, j)];
                        let (li, lj) = (&x[packed(i, 0)..], &x[packed(j, 0)..]);
                        simd::axpy(&mut g_in[packed(i, 0)..][..=j], g, &lj[..=j]);
                        simd::axpy(&mut g_in[packed(j, 0)..][..=j], g, &li[..=j]);
                    }
                }
            }
            Self::ConstMatMul { m, c } => const_matmul_vjp(m, *c, g_out, g_in),
            Self::LogSumExpRows {
                rows,
                cols,
                col_major,
            } => {
                if *col_major {
                    log_sum_exp_rows_col_major_vjp(*rows, *cols, work, g_out, g_in);
                } else {
                    log_sum_exp_rows_vjp(*rows, *cols, work, g_out, g_in);
                }
            }
            Self::FusedDenseMlp(_) => FusedDenseMlp::vjp(work, g_out, g_in),
            Self::SparseRows(rows) => rows.vjp(g_out, g_in),
            Self::Hmm(chains) => chains.vjp(x, work, g_out, g_in),
            Self::GaussTransport(plan) => {
                let a_nnz = plan.a_nnz();
                let dim = plan.dim();
                let l_nnz = plan.l_nnz();
                let (l_vals, rest_work) = work.split_at_mut(l_nnz);
                let (s_buf, w_buf) = rest_work.split_at_mut(l_nnz);
                let (x_primal, _) = out.split_at(dim);
                let (g_x, g_lj) = g_out.split_at(dim);
                let (g_a, g_vu) = g_in.split_at_mut(a_nnz);
                let (g_v, g_u) = g_vu.split_at_mut(dim);
                if !plan.transport_vjp_from_l_into_slices(
                    l_vals, x_primal, g_x, g_lj[0], s_buf, w_buf, g_a, g_v, g_u,
                ) {
                    g_in.fill(f64::NAN);
                }
            }
            Self::GaussMarginal(plan) => {
                let a_nnz = plan.a_nnz();
                let dim = plan.dim();
                let l_nnz = plan.l_nnz();
                let (l_vals, rest_work) = work.split_at_mut(l_nnz);
                let (w_star, z_scratch) = rest_work.split_at_mut(dim);
                let (g_a, g_b) = g_in.split_at_mut(a_nnz);
                if !plan.log_marginal_vjp_from_l_into_slices(
                    l_vals,
                    w_star,
                    g_out[0],
                    &mut z_scratch[..l_nnz],
                    g_a,
                    g_b,
                ) {
                    g_in.fill(f64::NAN);
                }
            }
            Self::CirculantWhiten(op) => {
                let mut pool = CirculantScratchPool::default();
                op.vjp_with_pool(x, work, g_out, g_in, &mut pool);
            }
            Self::Rk45(ode) => ode.vjp(work, g_out, g_in),
            Self::Bdf(ode) => ode.vjp(work, g_out, g_in),
            Self::AlgebraSolver(alg) => alg.vjp(work, g_out, g_in),
            Self::GammaP
            | Self::GammaQ
            | Self::LogGammaP
            | Self::LogGammaQ
            | Self::IncBeta
            | Self::LogIncBeta
            | Self::LogIncBetaComp
            | Self::LogIncBetaRatio
            | Self::StudentTLccdf
            | Self::HalfStudentTLcdf => {
                let g = g_out[0];
                if g != 0.0 {
                    for (dst, &d) in g_in.iter_mut().zip(work.iter()) {
                        *dst += g * d;
                    }
                }
            }
            Self::Floor | Self::Ceil => {}
            Self::SolveLower { .. }
            | Self::HypotBatch { .. }
            | Self::MatMul { .. }
            | Self::Recurrence { .. } => {
                unreachable!("handled by pair_lens above")
            }
        }
    }
}

/// Column-major matrix product `out = A B`, `A` of shape `r x k`, `B` of shape `k x c`.
fn matmul_forward(r: usize, k: usize, c: usize, a: &[f64], b: &[f64], out: &mut [f64]) {
    if r == 0 || c == 0 {
        return;
    }
    if k == 0 {
        out.fill(0.0);
        return;
    }
    if r == 1 {
        for (o, col) in out.iter_mut().zip(b.chunks_exact(k)) {
            *o = simd::dot(a, col);
        }
        return;
    }
    if c == 1 {
        out.fill(0.0);
        gemm_add((r, k, 1), a, b, out);
        return;
    }
    #[cfg(feature = "faer")]
    {
        let a_mat = faer::MatRef::from_column_major_slice(a, r, k);
        let b_mat = faer::MatRef::from_column_major_slice(b, k, c);
        let out_mat = faer::MatMut::from_column_major_slice_mut(out, r, c);
        faer::linalg::matmul::matmul(
            out_mat,
            faer::Accum::Replace,
            a_mat,
            b_mat,
            1.0,
            faer::Par::Seq,
        );
        simd::vzeroupper();
    }
    #[cfg(not(feature = "faer"))]
    {
        out.fill(0.0);
        gemm_add((r, k, c), a, b, out);
    }
}

/// Column-major VJP of `out = A B`: `g_a += g_out B'`, `g_b += A' g_out`.
#[allow(clippy::too_many_arguments)]
fn matmul_vjp(
    r: usize,
    k: usize,
    c: usize,
    active: [bool; 2],
    a: &[f64],
    b: &[f64],
    work: &mut [f64],
    g_out: &[f64],
    g_a: &mut [f64],
    g_b: &mut [f64],
) {
    if r == 0 || k == 0 || c == 0 {
        return;
    }
    if c == 1 {
        if active[0] {
            for (col, &bl) in g_a.chunks_exact_mut(r).zip(b) {
                simd::axpy(col, bl, g_out);
            }
        }
        if active[1] {
            for (gb, col) in g_b.iter_mut().zip(a.chunks_exact(r)) {
                *gb += simd::dot(col, g_out);
            }
        }
        return;
    }
    if r == 1 {
        if active[0] {
            for (&gj, col) in g_out.iter().zip(b.chunks_exact(k)) {
                simd::axpy(g_a, gj, col);
            }
        }
        if active[1] {
            for (col, &gj) in g_b.chunks_exact_mut(k).zip(g_out) {
                simd::axpy(col, gj, a);
            }
        }
        return;
    }
    #[cfg(feature = "faer")]
    {
        let _ = work;
        let g_out_mat = faer::MatRef::from_column_major_slice(g_out, r, c);
        if active[0] {
            let b_mat = faer::MatRef::from_column_major_slice(b, k, c);
            let g_a_mat = faer::MatMut::from_column_major_slice_mut(g_a, r, k);
            faer::linalg::matmul::matmul(
                g_a_mat,
                faer::Accum::Add,
                g_out_mat,
                b_mat.transpose(),
                1.0,
                faer::Par::Seq,
            );
        }
        if active[1] {
            let a_mat = faer::MatRef::from_column_major_slice(a, r, k);
            let g_b_mat = faer::MatMut::from_column_major_slice_mut(g_b, k, c);
            faer::linalg::matmul::matmul(
                g_b_mat,
                faer::Accum::Add,
                a_mat.transpose(),
                g_out_mat,
                1.0,
                faer::Par::Seq,
            );
        }
        if active[0] || active[1] {
            simd::vzeroupper();
        }
    }
    #[cfg(not(feature = "faer"))]
    {
        let (at, bt) = work.split_at_mut(r * k);
        if active[0] {
            transpose(k, c, b, bt);
            gemm_add((r, c, k), g_out, bt, g_a);
        }
        if active[1] {
            transpose(r, k, a, at);
            gemm_add((k, r, c), at, g_out, g_b);
        }
    }
}

/// Column-major VJP of `out = X B`: `g_in += X' g_out`.
fn const_matmul_vjp(m: &ConstMatrix, c: usize, g_out: &[f64], g_in: &mut [f64]) {
    if m.rows == 0 || m.cols == 0 || c == 0 {
        return;
    }
    if c == 1 {
        for (gi, col) in g_in.iter_mut().zip(m.x.chunks_exact(m.rows)) {
            *gi += simd::dot(col, g_out);
        }
        return;
    }
    #[cfg(feature = "faer")]
    {
        let x_mat = faer::MatRef::from_column_major_slice(&m.x, m.rows, m.cols);
        let g_out_mat = faer::MatRef::from_column_major_slice(g_out, m.rows, c);
        let g_in_mat = faer::MatMut::from_column_major_slice_mut(g_in, m.cols, c);
        faer::linalg::matmul::matmul(
            g_in_mat,
            faer::Accum::Add,
            x_mat.transpose(),
            g_out_mat,
            1.0,
            faer::Par::Seq,
        );
        simd::vzeroupper();
    }
    #[cfg(not(feature = "faer"))]
    gemm_add((m.cols, m.rows, c), &m.xt, g_out, g_in);
}

#[inline]
fn row_max_nan_propagating(row: &[f64]) -> f64 {
    let mut m = row[0];
    for &v in &row[1..] {
        if v.is_nan() || v > m {
            m = v;
        }
    }
    m
}

/// Row-wise `lse[i] = m_i + ln(sum_j exp(x[i, j] - m_i))` with batched AVX2+FMA `vmath::exp`
/// and `vmath::ln`. Caches normalized softmax weights `exp(x[i, j] - m_i) / sum_i` in `work`
/// so the reverse pass needs zero exponentials (and still uses ~44% less aux memory than
/// `cols - 1` sequential `LogAddExp` passes).
fn log_sum_exp_rows_forward(
    rows: usize,
    cols: usize,
    x: &[f64],
    out: &mut [f64],
    work: &mut [f64],
) {
    if rows == 0 {
        return;
    }
    if cols == 0 {
        out.fill(f64::NEG_INFINITY);
        return;
    }
    if cols == 1 {
        out.copy_from_slice(x);
        return;
    }
    const BUF: usize = 1024;
    let mut shifted = [0.0_f64; BUF];
    if cols <= BUF {
        let rows_per_batch = (BUF / cols).max(1);
        // `cols >= 2` implies `rows_per_batch <= BUF / 2`.
        let mut maxes = [0.0_f64; BUF / 2];
        let mut sums = [0.0_f64; BUF / 2];
        let mut ln_sums = [0.0_f64; BUF / 2];
        for ((row_chunk, out_chunk), work_chunk) in x
            .chunks(rows_per_batch * cols)
            .zip(out.chunks_mut(rows_per_batch))
            .zip(work.chunks_mut(rows_per_batch * cols))
        {
            let nr = out_chunk.len();
            let mut all_finite = true;
            for r in 0..nr {
                let row = &row_chunk[r * cols..(r + 1) * cols];
                let m = row_max_nan_propagating(row);
                maxes[r] = m;
                all_finite &= m.is_finite();
            }
            if all_finite {
                let total = nr * cols;
                for r in 0..nr {
                    let m = maxes[r];
                    let row = &row_chunk[r * cols..(r + 1) * cols];
                    let dst = &mut shifted[r * cols..(r + 1) * cols];
                    for (d, &v) in dst.iter_mut().zip(row) {
                        *d = v - m;
                    }
                }
                vmath::exp(&shifted[..total], &mut work_chunk[..total]);
                for r in 0..nr {
                    let w_row = &mut work_chunk[r * cols..(r + 1) * cols];
                    let sum: f64 = w_row.iter().sum();
                    sums[r] = sum;
                    let inv = 1.0 / sum;
                    for p in w_row {
                        *p *= inv;
                    }
                }
                vmath::ln(&sums[..nr], &mut ln_sums[..nr]);
                for r in 0..nr {
                    out_chunk[r] = maxes[r] + ln_sums[r];
                }
            } else {
                for r in 0..nr {
                    let m = maxes[r];
                    let w_row = &mut work_chunk[r * cols..(r + 1) * cols];
                    if m.is_finite() {
                        let row = &row_chunk[r * cols..(r + 1) * cols];
                        for (d, &v) in shifted[..cols].iter_mut().zip(row) {
                            *d = v - m;
                        }
                        vmath::exp(&shifted[..cols], w_row);
                        let sum: f64 = w_row.iter().sum();
                        let inv = 1.0 / sum;
                        for p in w_row {
                            *p *= inv;
                        }
                        out_chunk[r] = m + sum.ln();
                    } else if m == f64::NEG_INFINITY {
                        w_row.fill(0.0);
                        out_chunk[r] = f64::NEG_INFINITY;
                    } else {
                        w_row.fill(f64::NAN);
                        out_chunk[r] = m;
                    }
                }
            }
        }
    } else {
        for ((row, o), w_row) in x
            .chunks_exact(cols)
            .zip(out.iter_mut())
            .zip(work.chunks_exact_mut(cols))
        {
            let m = row_max_nan_propagating(row);
            if !m.is_finite() {
                if m == f64::NEG_INFINITY {
                    w_row.fill(0.0);
                } else {
                    w_row.fill(f64::NAN);
                }
                *o = m;
                continue;
            }
            let mut sum = 0.0_f64;
            for (chunk, w_chunk) in row.chunks(BUF).zip(w_row.chunks_mut(BUF)) {
                let k = chunk.len();
                for (s, &v) in shifted[..k].iter_mut().zip(chunk) {
                    *s = v - m;
                }
                vmath::exp(&shifted[..k], w_chunk);
                sum += w_chunk.iter().sum::<f64>();
            }
            let inv = 1.0 / sum;
            for p in w_row {
                *p *= inv;
            }
            *o = m + sum.ln();
        }
    }
}

/// Column-major VJP of [`vmath::log_sum_exp_cols`]:
/// `g_in[j * rows + i] += g_out[i] * work[j * rows + i]`.
fn log_sum_exp_rows_col_major_vjp(
    rows: usize,
    cols: usize,
    work: &[f64],
    g_out: &[f64],
    g_in: &mut [f64],
) {
    if rows == 0 || cols == 0 {
        return;
    }
    if cols == 1 {
        for (gi, &go) in g_in.iter_mut().zip(g_out) {
            *gi += go;
        }
        return;
    }
    let first = g_out[0];
    if first != 0.0 && g_out.iter().all(|&g| g.to_bits() == first.to_bits()) {
        for (g_col, w_col) in g_in.chunks_exact_mut(rows).zip(work.chunks_exact(rows)) {
            simd::axpy(g_col, first, w_col);
        }
    } else if g_out.iter().all(|&g| g != 0.0) {
        for (g_col, w_col) in g_in.chunks_exact_mut(rows).zip(work.chunks_exact(rows)) {
            vmath::add_product(g_col, g_out, Operand::Slice(w_col));
        }
    } else {
        for (g_col, w_col) in g_in.chunks_exact_mut(rows).zip(work.chunks_exact(rows)) {
            for ((gi, &go), &p) in g_col.iter_mut().zip(g_out).zip(w_col) {
                if go != 0.0 {
                    *gi += go * p;
                }
            }
        }
    }
}

/// VJP of [`log_sum_exp_rows_forward`]: `g_in[i, j] += g_out[i] * softmax[i, j]`.
fn log_sum_exp_rows_vjp(rows: usize, cols: usize, work: &[f64], g_out: &[f64], g_in: &mut [f64]) {
    if rows == 0 || cols == 0 {
        return;
    }
    if cols == 1 {
        for (gi, &go) in g_in.iter_mut().zip(g_out) {
            *gi += go;
        }
        return;
    }
    if cols >= 16 {
        for ((&g, w_row), g_row) in g_out
            .iter()
            .zip(work.chunks_exact(cols))
            .zip(g_in.chunks_exact_mut(cols))
        {
            if g != 0.0 {
                simd::axpy(g_row, g, w_row);
            }
        }
    } else {
        for ((&g, w_row), g_row) in g_out
            .iter()
            .zip(work.chunks_exact(cols))
            .zip(g_in.chunks_exact_mut(cols))
        {
            if g != 0.0 {
                for (gx, &p) in g_row.iter_mut().zip(w_row) {
                    *gx += g * p;
                }
            }
        }
    }
}

/// Batched lower-triangular solve `L Y = B` (`L` packed `n x n`, `B` column-major `n x rhs`).
fn solve_lower_multi_forward(n: usize, rhs: usize, x: &[f64], out: &mut [f64], work: &mut [f64]) {
    if n == 0 || rhs == 0 {
        return;
    }
    let (l, b) = x.split_at(packed(n, 0));
    #[cfg(feature = "faer")]
    {
        let (l_full, _) = work.split_at_mut(n * n);
        unpack_lower(n, l, l_full);
        out.copy_from_slice(b);
        let l_mat = faer::MatRef::from_column_major_slice(l_full, n, n);
        let rhs_mat = faer::MatMut::from_column_major_slice_mut(out, n, rhs);
        faer::linalg::triangular_solve::solve_lower_triangular_in_place(
            l_mat,
            rhs_mat,
            faer::Par::Seq,
        );
        simd::vzeroupper();
    }
    #[cfg(not(feature = "faer"))]
    {
        let _ = work;
        for (y_col, b_col) in out.chunks_exact_mut(n).zip(b.chunks_exact(n)) {
            for i in 0..n {
                let (z, rest) = y_col.split_at_mut(i);
                rest[0] = (b_col[i] - simd::dot(&l[packed(i, 0)..][..i], z)) / l[packed(i, i)];
            }
        }
    }
}

/// Single-sweep VJP of `L Y = B`: `dB += L^-T dY`, `dL -= tril(dB Y^T)`.
fn solve_lower_multi_vjp(
    n: usize,
    rhs: usize,
    x: &[f64],
    out: &[f64],
    work: &mut [f64],
    g_out: &mut [f64],
    g_in: &mut [f64],
) {
    if n == 0 || rhs == 0 {
        return;
    }
    let n_l = packed(n, 0);
    let (g_l, g_b) = g_in.split_at_mut(n_l);
    #[cfg(feature = "faer")]
    {
        let _ = x;
        let (l_full, dl_full) = work.split_at_mut(n * n);
        // Transpose `L` into `dl_full` so `L^T` has unit column-major row stride for BLAS-3 TRSM.
        transpose(n, n, l_full, dl_full);
        let lt_mat = faer::MatRef::from_column_major_slice(dl_full, n, n);
        // Overwrite `g_out` in-place with `dB = L^-T dY`.
        let db_mat = faer::MatMut::from_column_major_slice_mut(g_out, n, rhs);
        faer::linalg::triangular_solve::solve_upper_triangular_in_place(
            lt_mat,
            db_mat,
            faer::Par::Seq,
        );
        for (gb, &db) in g_b.iter_mut().zip(g_out.iter()) {
            *gb += db;
        }
        // `dl_full = tril(dB * Y^T)` in a single BLAS-3 triangular GEMM.
        let db_ref = faer::MatRef::from_column_major_slice(g_out, n, rhs);
        let y_ref = faer::MatRef::from_column_major_slice(out, n, rhs);
        let dl_mat = faer::MatMut::from_column_major_slice_mut(dl_full, n, n);
        faer::linalg::matmul::triangular::matmul(
            dl_mat,
            faer::linalg::matmul::triangular::BlockStructure::TriangularLower,
            faer::Accum::Replace,
            db_ref,
            faer::linalg::matmul::triangular::BlockStructure::Rectangular,
            y_ref.transpose(),
            faer::linalg::matmul::triangular::BlockStructure::Rectangular,
            1.0,
            faer::Par::Seq,
        );
        simd::vzeroupper();
        for j in 0..n {
            for i in j..n {
                g_l[packed(i, j)] -= dl_full[i + n * j];
            }
        }
    }
    #[cfg(not(feature = "faer"))]
    {
        let _ = work;
        let l = &x[..n_l];
        for ((g_col, y_col), gb_col) in g_out
            .chunks_exact_mut(n)
            .zip(out.chunks_exact(n))
            .zip(g_b.chunks_exact_mut(n))
        {
            for i in (0..n).rev() {
                let row = packed(i, 0)..packed(i, i);
                let g = g_col[i] / l[row.end];
                gb_col[i] += g;
                simd::axpy(&mut g_col[..i], -g, &l[row.clone()]);
                simd::axpy(&mut g_l[row.start..=row.end], -g, &y_col[..=i]);
            }
        }
    }
}

/// Unpack a row-packed lower triangle into a column-major `n x n` buffer (strict upper triangle
/// zeroed).
#[cfg(feature = "faer")]
fn unpack_lower(n: usize, src: &[f64], dst: &mut [f64]) {
    for j in 0..n {
        let col = &mut dst[j * n..(j + 1) * n];
        col[..j].fill(0.0);
        for i in j..n {
            col[i] = src[packed(i, j)];
        }
    }
}

/// Packed Cholesky factor of `a` in `l`; `false` unless `a` is numerically positive definite.
fn cholesky_dispatch(n: usize, a: &[f64], l: &mut [f64], work: &mut [f64]) -> bool {
    #[cfg(feature = "faer")]
    if n >= CHOLESKY_FAER_MIN_DIM {
        return cholesky_faer(n, a, l, work);
    }
    let _ = work;
    l.copy_from_slice(a);
    simd::cholesky_packed_in_place(l, n).is_ok()
}

fn cholesky_vjp_dispatch(n: usize, l: &[f64], work: &mut [f64], g_l: &mut [f64], g_a: &mut [f64]) {
    #[cfg(feature = "faer")]
    if n >= CHOLESKY_FAER_MIN_DIM {
        cholesky_vjp_faer(n, work, g_l, g_a);
        return;
    }
    let _ = work;
    cholesky_vjp(n, l, g_l, g_a);
}

#[cfg(feature = "faer")]
fn cholesky_faer(n: usize, a: &[f64], l: &mut [f64], work: &mut [f64]) -> bool {
    use faer::linalg::cholesky::llt::factor::{
        LltRegularization, cholesky_in_place, cholesky_in_place_scratch,
    };
    use faer::{MatMut, Par, Spec};

    if !simd::all_finite(a) {
        return false;
    }
    let (l_full, _) = work.split_at_mut(n * n);
    unpack_lower(n, a, l_full);
    let req = cholesky_in_place_scratch::<f64>(n, Par::Seq, Spec::default());
    let factored = faer_scratch::with_stack(req, |stack| {
        cholesky_in_place(
            MatMut::from_column_major_slice_mut(&mut *l_full, n, n),
            LltRegularization::default(),
            Par::Seq,
            stack,
            Spec::default(),
        )
    });
    simd::vzeroupper();
    if factored.is_err() {
        return false;
    }
    for j in 0..n {
        let col = &mut l_full[j * n..(j + 1) * n];
        let diag = col[j];
        if !(diag > 0.0) || !diag.is_finite() {
            return false;
        }
        col[..j].fill(0.0);
        for i in j..n {
            let v = col[i];
            if !v.is_finite() {
                return false;
            }
            l[packed(i, j)] = v;
        }
    }
    true
}

/// Blocked reverse-mode Cholesky VJP (Murray / Smith):
/// `P = tril(L^T L_bar)`, `M = Phi(P) + Phi(P)^T`, `W = L^-T M L^-1`;
/// packed gradient is `g_a[i, i] += 0.5 * W[i, i]` and `g_a[i, j] += W[i, j]` (`i > j`).
#[cfg(feature = "faer")]
fn cholesky_vjp_faer(n: usize, work: &mut [f64], g_l: &[f64], g_a: &mut [f64]) {
    use faer::linalg::matmul::triangular::{BlockStructure, matmul};
    use faer::linalg::triangular_solve::solve_upper_triangular_in_place;
    use faer::{Accum, MatMut, MatRef, Par};

    let (l_full, rest) = work.split_at_mut(n * n);
    let (gl_full, w_full) = rest.split_at_mut(n * n);
    unpack_lower(n, g_l, gl_full);

    let l_mat = MatRef::from_column_major_slice(l_full, n, n);
    let gl_mat = MatRef::from_column_major_slice(gl_full, n, n);
    // Compute lower triangle of `P = L^T * L_bar` exploiting upper * lower structure.
    let w_mat = MatMut::from_column_major_slice_mut(w_full, n, n);
    matmul(
        w_mat,
        BlockStructure::TriangularLower,
        Accum::Replace,
        l_mat.transpose(),
        BlockStructure::TriangularUpper,
        gl_mat,
        BlockStructure::TriangularLower,
        1.0,
        Par::Seq,
    );
    // Mirror strict lower triangle into strict upper triangle: `M = Phi(P) + Phi(P)^T`.
    // Diagonal entries are already `P_ii = 2 * Phi(P)_ii`.
    for j in 0..n {
        for i in j + 1..n {
            w_full[j + n * i] = w_full[i + n * j];
        }
    }
    // Transpose `L` into `gl_full` (no longer needed) so `L^T` has unit column-major row stride.
    transpose(n, n, l_full, gl_full);
    let lt_mat = MatRef::from_column_major_slice(gl_full, n, n);
    // Solve `L^T U = M` in place (unit stride on both matrices).
    let w_mat = MatMut::from_column_major_slice_mut(w_full, n, n);
    solve_upper_triangular_in_place(lt_mat, w_mat, Par::Seq);
    // Transpose `U` into `l_full` (no longer needed) so `U^T` has unit column-major row stride.
    transpose(n, n, w_full, l_full);
    // Solve `L^T W^T = U^T` in place (unit stride on both matrices; `W` is symmetric).
    let wt_mat = MatMut::from_column_major_slice_mut(l_full, n, n);
    solve_upper_triangular_in_place(lt_mat, wt_mat, Par::Seq);
    simd::vzeroupper();
    // Accumulate into packed symmetric gradient `g_a`.
    for i in 0..n {
        g_a[packed(i, i)] += 0.5 * l_full[i + n * i];
        for j in 0..i {
            g_a[packed(i, j)] += f64::midpoint(l_full[i + n * j], l_full[j + n * i]);
        }
    }
}

/// Reverse of [`simd::cholesky_packed_in_place`], statement by statement.
fn cholesky_vjp(n: usize, l: &[f64], g_l: &mut [f64], g_a: &mut [f64]) {
    for i in (0..n).rev() {
        let row = &l[packed(i, 0)..=packed(i, i)];
        let (g_above, g_row) = g_l.split_at_mut(packed(i, 0));
        let g = 0.5 * g_row[i] / row[i];
        g_a[packed(i, i)] += g;
        simd::axpy(&mut g_row[..i], -2.0 * g, &row[..i]);
        for j in (0..i).rev() {
            let other = &l[packed(j, 0)..=packed(j, j)];
            let g = g_row[j] / other[j];
            g_a[packed(i, j)] += g;
            simd::axpy(&mut g_row[..j], -g, &other[..j]);
            simd::axpy(&mut g_above[packed(j, 0)..=packed(j, j)], -g, &row[..=j]);
        }
    }
}

/// `dA` changes the eigenvalues by `diag(V' dA V)` and the eigenvectors by `V (F o V' dA V)`
/// with `F_ij = 1 / (w_j - w_i)`, so the adjoint of `A` is `V (diag(g_w) + F o V' g_V) V'`.
fn eigen_vjp(n: usize, out: &[f64], work: &mut [f64], g_out: &[f64], g_in: &mut [f64]) {
    let (w, v) = out.split_at(n);
    let (g_w, g_v) = g_out.split_at(n);
    let (vt, rest) = work.split_at_mut(n * n);
    let (core, rest) = rest.split_at_mut(n * n);
    let left = &mut rest[..n * n];
    transpose(n, n, v, vt);
    core.fill(0.0);
    gemm_add((n, n, n), vt, g_v, core);
    let tie = EIGEN_TIE * w.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    for j in 0..n {
        for i in 0..n {
            let gap = w[j] - w[i];
            let c = &mut core[i + n * j];
            *c = if i == j {
                g_w[i]
            } else if gap.abs() <= tie {
                0.0
            } else {
                *c / gap
            };
        }
    }
    left.fill(0.0);
    gemm_add((n, n, n), v, core, left);
    core.fill(0.0);
    gemm_add((n, n, n), left, vt, core);
    for i in 0..n {
        for j in 0..i {
            g_in[packed(i, j)] += core[i + n * j] + core[j + n * i];
        }
        g_in[packed(i, i)] += core[i + n * i];
    }
}

#[cfg(test)]
mod tests {
    use numenomics_core::rng::{PhaseDomain, Substream};

    use super::*;

    fn normals(n: usize, seed: u64) -> Vec<f64> {
        let mut r = Substream::new(seed, PhaseDomain::Production, 0, 0);
        (0..n).map(|_| r.normal_f64()).collect()
    }

    /// The vector-Jacobian product equals central differences of `g' f(x)`.
    fn check_vjp(map: &ArrayMap, x: &[f64], g: &[f64], tol: f64) {
        assert_eq!((x.len(), g.len()), (map.n_in(), map.n_out()));
        let mut work = vec![0.0; map.n_work()];
        let mut out = vec![0.0; map.n_out()];
        map.forward(x, &mut out, &mut work);
        let base = out.clone();
        let mut f = |x: &[f64]| {
            map.forward(x, &mut out, &mut work);
            if let ArrayMap::Eigen { n } = map {
                // Follow each eigenvector instead of its arbitrary sign.
                for (v, v0) in out[*n..].chunks_mut(*n).zip(base[*n..].chunks(*n)) {
                    let sign = simd::dot(v, v0).signum();
                    for x in v.iter_mut() {
                        *x *= sign;
                    }
                }
            }
            out.iter().zip(g).map(|(a, b)| a * b).sum::<f64>()
        };
        let want: Vec<f64> = (0..x.len())
            .map(|i| {
                let mut at = |h: f64| {
                    let mut y = x.to_vec();
                    y[i] += h;
                    f(&y)
                };
                let h = 1e-3;
                (8.0 * (at(h) - at(-h)) - (at(2.0 * h) - at(-2.0 * h))) / (12.0 * h)
            })
            .collect();
        f(x);
        let mut got = vec![0.0; x.len()];
        map.vjp(x, &out, &mut work, &mut g.to_vec(), &mut got);
        let top = want.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
        for (i, (a, b)) in got.iter().zip(&want).enumerate() {
            assert!((a - b).abs() <= tol * top, "{map:?} d[{i}]: {a} vs {b}");
        }
    }

    /// Packed lower triangle with a dominant positive diagonal.
    fn lower(n: usize, seed: u64) -> Vec<f64> {
        let mut l = normals(packed(n, 0), seed);
        for i in 0..n {
            l[packed(i, i)] = 3.0 + l[packed(i, i)].abs();
        }
        l
    }

    #[test]
    fn vector_jacobian_products_match_finite_differences() {
        let n = 7;
        let l = lower(n, 1);
        let product = ArrayMap::LowerSelfTranspose { n };
        let mut spd = vec![0.0; packed(n, 0)];
        product.forward(&l, &mut spd, &mut []);
        let solve_args = [l.clone(), normals(n, 2)].concat();
        let matmul = |active| ArrayMap::MatMul {
            r: 3,
            k: 4,
            c: 5,
            active,
        };
        let x = ConstMatrix::new(6, 3, normals(18, 3));
        let sparse = SparseRows::new(
            5,
            normals(10, 10),
            vec![
                (vec![0; 10], vec![1.0; 10]),
                ((0_u32..10).map(|i| i % 5).collect(), normals(10, 11)),
                ((0_u32..10).map(|i| (i * 2) % 5).collect(), vec![1.0; 10]),
            ],
        );
        for (map, x) in [
            (product, l),
            (ArrayMap::Cholesky { n }, spd.clone()),
            (ArrayMap::SolveLower { n }, solve_args),
            (ArrayMap::Eigen { n }, spd),
            (matmul([true, true]), normals(32, 4)),
            (ArrayMap::ConstMatMul { m: x.clone(), c: 1 }, normals(3, 5)),
            (ArrayMap::ConstMatMul { m: x, c: 4 }, normals(12, 8)),
            (ArrayMap::Recurrence { n: 9 }, normals(11, 7)),
            (ArrayMap::SparseRows(Box::new(sparse)), normals(5, 12)),
            (ArrayMap::GammaP, vec![3.2, 2.1]),
            (ArrayMap::GammaQ, vec![3.2, 6.5]),
            (ArrayMap::LogGammaP, vec![3.2, 2.1]),
            (ArrayMap::LogGammaQ, vec![3.2, 6.5]),
            (ArrayMap::IncBeta, vec![2.3, 4.1, 0.35]),
            (ArrayMap::LogIncBeta, vec![2.3, 4.1, 0.35]),
            (ArrayMap::LogIncBetaComp, vec![2.3, 4.1, 0.72]),
            (ArrayMap::LogIncBetaRatio, vec![2.3, 4.1, 1.5, 3.2]),
            (ArrayMap::StudentTLccdf, vec![1.7, 3.5, -0.4, 1.3]),
            (ArrayMap::HalfStudentTLcdf, vec![1.7, 3.5, 1.3]),
            (
                {
                    let plan = Arc::new(SparseGaussianPlan::tridiagonal(6).unwrap());
                    ArrayMap::GaussTransport(plan)
                },
                {
                    let plan = SparseGaussianPlan::tridiagonal(6).unwrap();
                    let mut q = vec![0.0; plan.a_nnz()];
                    assert!(crate::sparse_gaussian::sv_precision_fill(
                        &plan,
                        0.85,
                        0.3,
                        &[0.5, 0.2, 0.8, 0.0, 1.1, 0.4],
                        &mut q,
                    ));
                    [q, normals(6, 21), normals(6, 22)].concat()
                },
            ),
            (
                {
                    let pairs = [
                        (0, 0),
                        (1, 1),
                        (2, 2),
                        (3, 3),
                        (4, 4),
                        (5, 5),
                        (4, 0),
                        (4, 1),
                        (5, 2),
                        (5, 3),
                        (5, 4),
                    ];
                    let plan = Arc::new(SparseGaussianPlan::try_new(6, &pairs).unwrap());
                    ArrayMap::GaussMarginal(plan)
                },
                {
                    let pairs = [
                        (0, 0),
                        (1, 1),
                        (2, 2),
                        (3, 3),
                        (4, 4),
                        (5, 5),
                        (4, 0),
                        (4, 1),
                        (5, 2),
                        (5, 3),
                        (5, 4),
                    ];
                    let plan = SparseGaussianPlan::try_new(6, &pairs).unwrap();
                    let mut q = vec![0.0; plan.a_nnz()];
                    for col in 0..6 {
                        let start = plan.a_col_ptr()[col];
                        q[start] = 3.5 + 0.4 * (col as f64);
                        for p in (start + 1)..plan.a_col_ptr()[col + 1] {
                            q[p] = 0.25 * ((p as f64) - 1.5).sin();
                        }
                    }
                    [q, normals(6, 29)].concat()
                },
            ),
        ] {
            check_vjp(&map, &x, &normals(map.n_out(), 6), 1e-7);
        }
        // Constant arguments get no derivative; the other one is unchanged.
        let (x, g) = (normals(32, 4), normals(15, 6));
        let run = |active| {
            let map = matmul(active);
            let (mut out, mut work) = (vec![0.0; 15], vec![0.0; map.n_work()]);
            map.forward(&x, &mut out, &mut work);
            let mut grad = vec![0.0; 32];
            map.vjp(&x, &out, &mut work, &mut g.clone(), &mut grad);
            grad
        };
        let (both, a, b) = (run([true, true]), run([true, false]), run([false, true]));
        assert_eq!(a, [&both[..12], &[0.0; 20]].concat());
        assert_eq!(b, [&[0.0; 12], &both[12..]].concat());
    }

    #[test]
    fn cholesky_and_solve_invert_each_other() {
        let n = 9;
        let (l, z) = (lower(n, 8), normals(n, 9));
        let mut a = vec![0.0; l.len()];
        ArrayMap::LowerSelfTranspose { n }.forward(&l, &mut a, &mut []);
        let mut back = vec![0.0; l.len()];
        ArrayMap::Cholesky { n }.forward(&a, &mut back, &mut []);
        for (x, y) in l.iter().zip(&back) {
            assert!((x - y).abs() < 1e-12);
        }
        let b: Vec<f64> = (0..n)
            .map(|i| (0..=i).map(|j| l[packed(i, j)] * z[j]).sum())
            .collect();
        let mut solved = vec![0.0; n];
        ArrayMap::SolveLower { n }.forward(&[l, b].concat(), &mut solved, &mut []);
        for (x, y) in z.iter().zip(&solved) {
            assert!((x - y).abs() < 1e-12);
        }
        let mut out = [0.0; 3];
        ArrayMap::Cholesky { n: 2 }.forward(&[1.0, 2.0, 1.0], &mut out, &mut []);
        assert!(out.iter().all(|x| x.is_nan()), "indefinite: {out:?}");
    }

    /// `y' (A + I)^-1 y` through the eigendecomposition of `A = u u' + I / 2`, whose
    /// eigenvalue `1 / 2` is repeated, differentiated with respect to `u`.
    #[test]
    fn eigen_derivative_survives_repeated_eigenvalues() {
        let n = 6;
        let mut a = vec![0.0; packed(n, 0)];
        let u = normals(n, 3);
        for i in 0..n {
            for j in 0..=i {
                a[packed(i, j)] = u[i] * u[j] + if i == j { 0.5 } else { 0.0 };
            }
        }
        let y = normals(n, 4);
        let map = ArrayMap::Eigen { n };
        let (mut out, mut work) = (vec![0.0; map.n_out()], vec![0.0; map.n_work()]);
        map.forward(&a, &mut out, &mut work);
        let (w, v) = out.split_at(n);
        // f = sum_k (v_k'y)^2 / (w_k + 1); solution x = (A + I)^-1 y; df/dA = -x x'.
        let mut g = vec![0.0; map.n_out()];
        let mut x = vec![0.0; n];
        for k in 0..n {
            let vk = &v[k * n..][..n];
            let p = simd::dot(vk, &y);
            g[k] = -p * p / (w[k] + 1.0).powi(2);
            for i in 0..n {
                g[n + k * n + i] = 2.0 * p * y[i] / (w[k] + 1.0);
                x[i] += p * vk[i] / (w[k] + 1.0);
            }
        }
        let mut grad = vec![0.0; a.len()];
        map.vjp(&a, &out, &mut work, &mut g, &mut grad);
        for i in 0..n {
            // dA = du u' + u du' reaches each off-diagonal entry once, the diagonal twice.
            let got: f64 = (0..n)
                .map(|j| grad[packed(i.max(j), i.min(j))] * u[j] * if i == j { 2.0 } else { 1.0 })
                .sum();
            let want = -2.0 * x[i] * simd::dot(&x, &u);
            assert!((got - want).abs() < 1e-12, "{i}: {got} vs {want}");
        }
    }

    #[test]
    fn matmul_and_const_matmul_match_naive_and_fd_for_bnn_shapes() {
        for (r, k, c) in [
            (1, 8, 10),
            (8, 6, 1),
            (64, 8, 10),
            (500, 64, 8),
            (16, 16, 16),
        ] {
            let a = normals(r * k, 101);
            let b = normals(k * c, 102);
            let g_out = normals(r * c, 103);
            let x = [a.clone(), b.clone()].concat();

            // Naive column-major reference forward & VJP.
            let mut ref_out = vec![0.0; r * c];
            for j in 0..c {
                for i in 0..r {
                    let mut s = 0.0;
                    for l in 0..k {
                        s += a[i + r * l] * b[l + k * j];
                    }
                    ref_out[i + r * j] = s;
                }
            }
            let mut ref_ga = vec![0.0; r * k];
            let mut ref_gb = vec![0.0; k * c];
            for l in 0..k {
                for i in 0..r {
                    let mut s = 0.0;
                    for j in 0..c {
                        s += g_out[i + r * j] * b[l + k * j];
                    }
                    ref_ga[i + r * l] = s;
                }
            }
            for j in 0..c {
                for l in 0..k {
                    let mut s = 0.0;
                    for i in 0..r {
                        s += a[i + r * l] * g_out[i + r * j];
                    }
                    ref_gb[l + k * j] = s;
                }
            }

            let map = ArrayMap::MatMul {
                r,
                k,
                c,
                active: [true, true],
            };
            let mut out = vec![0.0; r * c];
            let mut work = vec![0.0; map.n_work()];
            map.forward(&x, &mut out, &mut work);
            let top_out = ref_out.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
            for (got, want) in out.iter().zip(&ref_out) {
                assert!(
                    (got - want).abs() <= 1e-12 * top_out,
                    "({r},{k},{c}) fwd: {got} vs {want}"
                );
            }

            // Pre-seed g_in to verify Accum::Add semantics (must accumulate, not overwrite).
            let init = normals(r * k + k * c, 104);
            let mut g_in = init.clone();
            map.vjp(&x, &out, &mut work, &mut g_out.clone(), &mut g_in);
            let top_ga = ref_ga.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
            for i in 0..r * k {
                let got = g_in[i] - init[i];
                assert!(
                    (got - ref_ga[i]).abs() <= 1e-12 * top_ga,
                    "({r},{k},{c}) g_a[{i}]: {got} vs {}",
                    ref_ga[i]
                );
            }
            let top_gb = ref_gb.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
            for i in 0..k * c {
                let got = g_in[r * k + i] - init[r * k + i];
                assert!(
                    (got - ref_gb[i]).abs() <= 1e-12 * top_gb,
                    "({r},{k},{c}) g_b[{i}]: {got} vs {}",
                    ref_gb[i]
                );
            }

            // ConstMatMul parity.
            let cmap = ArrayMap::ConstMatMul {
                m: ConstMatrix::new(r, k, a),
                c,
            };
            let mut cout = vec![0.0; r * c];
            let mut cwork = vec![0.0; cmap.n_work()];
            cmap.forward(&b, &mut cout, &mut cwork);
            for (got, want) in cout.iter().zip(&ref_out) {
                assert!((got - want).abs() <= 1e-12 * top_out);
            }
            let mut cg = init[r * k..].to_vec();
            cmap.vjp(&b, &cout, &mut cwork, &mut g_out.clone(), &mut cg);
            for i in 0..k * c {
                let got = cg[i] - init[r * k + i];
                assert!((got - ref_gb[i]).abs() <= 1e-12 * top_gb);
            }
        }

        // Finite-difference check on rectangular MatMul (12x5 @ 5x7) and vector cases.
        for (r, k, c) in [(1, 5, 6), (6, 5, 1), (12, 5, 7)] {
            let map = ArrayMap::MatMul {
                r,
                k,
                c,
                active: [true, true],
            };
            check_vjp(&map, &normals((r + c) * k, 105), &normals(r * c, 106), 1e-7);
        }
    }

    #[test]
    fn log_sum_exp_rows_matches_sequential_log_add_exp_and_fd() {
        for (rows, cols) in [(500, 10), (4, 1), (4, 2), (4, 3), (3, 300)] {
            let x = normals(rows * cols, 201);
            let g_out = normals(rows, 202);
            let map = ArrayMap::LogSumExpRows {
                rows,
                cols,
                col_major: false,
            };
            let mut out = vec![0.0; rows];
            let mut work = vec![0.0; map.n_work()];
            map.forward(&x, &mut out, &mut work);
            let mut g_in = vec![0.0; rows * cols];
            map.vjp(&x, &out, &mut work, &mut g_out.clone(), &mut g_in);

            // Sequential `log_add_exp` reference per row.
            for r in 0..rows {
                let row = &x[r * cols..(r + 1) * cols];
                let mut acc = row[0];
                for &v in &row[1..] {
                    let (hi, lo) = (acc.max(v), acc.min(v));
                    acc = hi + (lo - hi).exp().ln_1p();
                }
                assert!(
                    (out[r] - acc).abs() <= 1e-13 * (1.0 + acc.abs()),
                    "({rows},{cols}) row {r}: {} vs {acc}",
                    out[r]
                );
                for (j, &v) in row.iter().enumerate() {
                    let want_g = g_out[r] * (v - acc).exp();
                    assert!(
                        (g_in[r * cols + j] - want_g).abs() <= 1e-13 * (1.0 + want_g.abs()),
                        "({rows},{cols}) grad[{r},{j}]: {} vs {want_g}",
                        g_in[r * cols + j]
                    );
                }
            }
        }

        // Extreme shifts [-1000, +1000] and special values (-inf, +inf, NaN).
        let extreme = vec![
            -1000.0,
            -999.5,
            -1001.0, // all very negative
            1000.0,
            999.0,
            1000.5, // all very positive
            -1000.0,
            0.0,
            1000.0, // wide spread
            f64::NEG_INFINITY,
            -5.0,
            f64::NEG_INFINITY, // -inf mixed
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY, // all -inf
        ];
        let map = ArrayMap::LogSumExpRows {
            rows: 5,
            cols: 3,
            col_major: false,
        };
        let mut out = vec![0.0; 5];
        let mut work = vec![0.0; map.n_work()];
        map.forward(&extreme, &mut out, &mut work);
        assert!(
            (out[0] - (-999.5 + (1.0 + (-0.5_f64).exp() + (-1.5_f64).exp()).ln())).abs() < 1e-12
        );
        assert!(
            (out[1] - (1000.5 + (1.0 + (-0.5_f64).exp() + (-1.5_f64).exp()).ln())).abs() < 1e-12
        );
        assert!((out[2] - 1000.0).abs() < 1e-12);
        assert!((out[3] - (-5.0)).abs() < 1e-13);
        assert_eq!(out[4].to_bits(), f64::NEG_INFINITY.to_bits());

        let mut g_in = vec![0.0; 15];
        map.vjp(&extreme, &out, &mut work, &mut [1.0; 5], &mut g_in);
        for r in 0..4 {
            let sum_p: f64 = g_in[r * 3..(r + 1) * 3].iter().sum();
            assert!((sum_p - 1.0).abs() < 1e-13, "row {r} softmax sum={sum_p}");
        }
        assert_eq!(&g_in[12..15], &[0.0, 0.0, 0.0]);

        // Finite-difference check on 12x10 LogSumExpRows.
        check_vjp(
            &ArrayMap::LogSumExpRows {
                rows: 12,
                cols: 10,
                col_major: false,
            },
            &normals(120, 203),
            &normals(12, 204),
            1e-7,
        );
        check_vjp(
            &ArrayMap::LogSumExpRows {
                rows: 12,
                cols: 10,
                col_major: true,
            },
            &normals(120, 203),
            &normals(12, 204),
            1e-7,
        );
    }

    #[test]
    fn blocked_cholesky_and_solve_lower_multi_match_scalar_reference() {
        for &(n, ill_cond) in &[
            (1usize, false),
            (2, false),
            (15, false),
            (16, false),
            (32, false),
            (64, false),
            (133, false),
            (24, true),
        ] {
            let mut l = lower(n, 300 + n as u64);
            if ill_cond {
                // Scale rows by 10^(-3 * i / (n-1)) -> cond(L) ~ 1e3, cond(A) ~ 1e6.
                for i in 0..n {
                    let s = 10.0_f64.powf(-3.0 * i as f64 / (n - 1) as f64);
                    for j in 0..=i {
                        l[packed(i, j)] *= s;
                    }
                }
            }
            let mut spd = vec![0.0; packed(n, 0)];
            ArrayMap::LowerSelfTranspose { n }.forward(&l, &mut spd, &mut []);
            let g_out = normals(packed(n, 0), 400 + n as u64);

            let map = ArrayMap::Cholesky { n };
            let mut out_fast = vec![0.0; map.n_out()];
            let mut work = vec![0.0; map.n_work()];
            map.forward(&spd, &mut out_fast, &mut work);
            let mut ga_fast = vec![0.0; spd.len()];
            map.vjp(&spd, &out_fast, &mut work, &mut g_out.clone(), &mut ga_fast);

            let mut out_ref = vec![0.0; spd.len()];
            out_ref.copy_from_slice(&spd);
            simd::cholesky_packed_in_place(&mut out_ref, n).expect("positive definite");
            let mut ga_ref = vec![0.0; spd.len()];
            cholesky_vjp(n, &out_ref, &mut g_out.clone(), &mut ga_ref);

            let top_l = out_ref.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
            for (i, (a, b)) in out_fast.iter().zip(&out_ref).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-11 * top_l,
                    "chol n={n} L[{i}]: {a} vs {b}"
                );
            }
            let top_g = ga_ref.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
            for (i, (a, b)) in ga_fast.iter().zip(&ga_ref).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-11 * top_g,
                    "chol n={n} dA[{i}]: {a} vs {b}"
                );
            }
        }

        // SolveLowerMulti vs column-by-column SolveLower.
        for &(n, rhs) in &[(1usize, 1usize), (8, 4), (32, 20)] {
            let l = lower(n, 500 + n as u64);
            let b = normals(n * rhs, 600 + rhs as u64);
            let g_out = normals(n * rhs, 700 + rhs as u64);
            let x = [l.clone(), b.clone()].concat();

            let map = ArrayMap::SolveLowerMulti { n, rhs };
            let mut y_fast = vec![0.0; n * rhs];
            let mut work = vec![0.0; map.n_work()];
            map.forward(&x, &mut y_fast, &mut work);
            let mut gx_fast = vec![0.0; x.len()];
            map.vjp(&x, &y_fast, &mut work, &mut g_out.clone(), &mut gx_fast);

            let single = ArrayMap::SolveLower { n };
            let mut y_ref = vec![0.0; n * rhs];
            let mut gx_ref = vec![0.0; x.len()];
            for r in 0..rhs {
                let xr = [&l[..], &b[r * n..(r + 1) * n]].concat();
                let mut yr = vec![0.0; n];
                single.forward(&xr, &mut yr, &mut []);
                y_ref[r * n..(r + 1) * n].copy_from_slice(&yr);
                let mut gxr = vec![0.0; xr.len()];
                single.vjp(
                    &xr,
                    &yr,
                    &mut [],
                    &mut g_out[r * n..(r + 1) * n].to_vec(),
                    &mut gxr,
                );
                for (a, &b) in gx_ref[..l.len()].iter_mut().zip(&gxr[..l.len()]) {
                    *a += b;
                }
                gx_ref[l.len() + r * n..l.len() + (r + 1) * n].copy_from_slice(&gxr[l.len()..]);
            }
            let top_y = y_ref.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
            for (i, (a, b)) in y_fast.iter().zip(&y_ref).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-12 * top_y,
                    "slm({n},{rhs}) Y[{i}]: {a} vs {b}"
                );
            }
            let top_g = gx_ref.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
            for (i, (a, b)) in gx_fast.iter().zip(&gx_ref).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-11 * top_g,
                    "slm({n},{rhs}) g[{i}]: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn floor_and_ceil_vjp_unconditionally_zero_on_nan() {
        for map in [ArrayMap::Floor, ArrayMap::Ceil] {
            let x = [f64::NAN];
            let mut out = [0.0];
            let mut work = [];
            map.forward(&x, &mut out, &mut work);
            assert!(out[0].is_nan());
            let mut g_in = [0.0];
            map.vjp(&x, &out, &mut work, &mut [1.0], &mut g_in);
            assert_eq!(
                g_in[0], 0.0,
                "{map:?} VJP must return 0.0 even on NaN input"
            );
            // Also preserves pre-existing finite accumulator in `g_in`.
            let mut g_acc = [3.5];
            map.vjp(&x, &out, &mut work, &mut [1.0], &mut g_acc);
            assert_eq!(g_acc[0], 3.5);
        }
    }
}

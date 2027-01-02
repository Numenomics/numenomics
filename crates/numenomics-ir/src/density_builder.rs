//! Public builder facade over [`CompiledDensity`] and [`ArrayMap`] for lowering
//! native `ModelGraph` v2 (`numenomics-model`) programs into SIMD-batched
//! reverse-mode autodiff programs without duplicating the autodiff engine.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::algebra_solver::AlgebraSolver;
use crate::array_map::{ArrayMap, CirculantWhitenOp, CmpOp, CondBranch, ConstMatrix, packed};
use crate::compiled_density::{CompiledDensity, DensityBuilder};
use crate::graph::{Expr, FactorKind};
use crate::ode::{JacobianEntry, RhsJacobian, Rk45};
use crate::ode_bdf::Bdf;
use crate::program::{Program, ProgramBuilder, ProgramScratch};
use crate::sparse_gaussian::SparseGaussianPlan;
use numenomics_core::circulant_gp::{CirculantEmbedding1D, CirculantEmbedding2D};

/// Comparison operator for conditional branches in [`NativeDensityBuilder`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum BranchCmp {
    /// `<`
    Lt,
    /// `<=`
    Le,
    /// `>`
    Gt,
    /// `>=`
    Ge,
    /// `==`
    Eq,
    /// `!=`
    Ne,
}

impl From<BranchCmp> for CmpOp {
    fn from(value: BranchCmp) -> Self {
        match value {
            BranchCmp::Lt => Self::Lt,
            BranchCmp::Le => Self::Le,
            BranchCmp::Gt => Self::Gt,
            BranchCmp::Ge => Self::Ge,
            BranchCmp::Eq => Self::Eq,
            BranchCmp::Ne => Self::Ne,
        }
    }
}

/// Position of entry `(i, j)` (`j <= i`) in a row-packed lower-triangular matrix.
#[must_use]
pub const fn packed_lower_idx(i: usize, j: usize) -> usize {
    packed(i, j)
}

/// Compiled pure-Rust vector-valued map `R^{dim} -> R^{out_dim}` (used for fast
/// deterministic / `emit` evaluation during draw reconstruction).
#[derive(Clone, Debug)]
pub struct CompiledVectorMap {
    program: Program,
    outputs: Vec<u32>,
    dim: usize,
}

impl CompiledVectorMap {
    /// Input dimension.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Output dimension.
    #[must_use]
    pub fn out_dim(&self) -> usize {
        self.outputs.len()
    }

    /// Evaluate the vector map at `inputs`, writing results into `out`, reusing `scratch`
    /// to avoid per-call heap allocations.
    ///
    /// # Panics
    /// Panics if `inputs.len() != self.dim()` or `out.len() != self.out_dim()`.
    pub fn eval_with_scratch(&self, inputs: &[f64], out: &mut [f64], scratch: &mut ProgramScratch) {
        assert_eq!(inputs.len(), self.dim);
        assert_eq!(out.len(), self.outputs.len());
        self.program
            .forward_mode::<false>(scratch, |slots| slots.copy_from_slice(inputs));
        for (dst, &pos) in out.iter_mut().zip(&self.outputs) {
            *dst = scratch.vals[pos as usize];
        }
    }

    /// Evaluate a single scalar output `output_idx` and its exact reverse-mode AD gradient
    /// with respect to `inputs`, reusing `scratch`.
    ///
    /// # Panics
    /// Panics if `output_idx >= self.out_dim()`, `inputs.len() != self.dim()`, or
    /// `grad_out.len() != self.dim()`.
    pub fn eval_output_value_grad_with_scratch(
        &self,
        output_idx: usize,
        inputs: &[f64],
        grad_out: &mut [f64],
        scratch: &mut ProgramScratch,
    ) -> f64 {
        assert!(output_idx < self.outputs.len());
        assert_eq!(inputs.len(), self.dim);
        assert_eq!(grad_out.len(), self.dim);
        self.program
            .forward(scratch, |slots| slots.copy_from_slice(inputs));
        let out_pos = self.outputs[output_idx] as usize;
        let val = scratch.vals[out_pos];
        self.program.clear_adjoints(scratch);
        scratch.adj[out_pos] = 1.0;
        self.program.reverse(scratch);
        grad_out.copy_from_slice(&scratch.adj[..self.dim]);
        val
    }

    /// Evaluate the vector map at `inputs`, writing results into `out`, reusing a
    /// thread-local [`ProgramScratch`] to avoid per-call heap allocations in steady state.
    ///
    /// # Panics
    /// Panics if `inputs.len() != self.dim()` or `out.len() != self.out_dim()`.
    pub fn eval(&self, inputs: &[f64], out: &mut [f64]) {
        thread_local! {
            static EVAL_SCRATCH: core::cell::RefCell<ProgramScratch> =
                core::cell::RefCell::new(ProgramScratch::default());
        }
        EVAL_SCRATCH.with(|cell| {
            if let Ok(mut guard) = cell.try_borrow_mut() {
                self.eval_with_scratch(inputs, out, &mut guard);
            } else {
                let mut fallback = ProgramScratch::default();
                self.eval_with_scratch(inputs, out, &mut fallback);
            }
        });
    }
}

/// Compiled ODE right-hand side `f(t, z, theta)` over `1 + n_states + n_params` slots
/// (`[t, z_0..z_{n-1}, theta_0..theta_{p-1}]`), paired with its compiled state derivatives
/// and forward-sensitivity Jacobian strategy (symbolic or exact reverse-mode AD).
#[derive(Clone, Debug)]
pub struct CompiledOdeRhs {
    pub(crate) n_states: usize,
    pub(crate) n_params: usize,
    pub(crate) compiled_active: [bool; 2],
    pub(crate) has_state_jacobian: bool,
    pub(crate) program: Program,
    pub(crate) derivatives: Vec<u32>,
    pub(crate) jacobian: RhsJacobian,
}

/// Compiled nonlinear algebraic residual `F(y, theta)` over `n_unknowns + n_params` slots
/// (`[y_0..y_{n-1}, theta_0..theta_{p-1}]`), paired with its exact Jacobian strategy
/// (`dF/dy` always present; `dF/dtheta` present when `active_params`).
#[derive(Clone, Debug)]
pub struct CompiledAlgSystem {
    pub(crate) n_unknowns: usize,
    pub(crate) n_params: usize,
    pub(crate) compiled_active_params: bool,
    pub(crate) program: Program,
    pub(crate) residuals: Vec<u32>,
    pub(crate) jacobian: RhsJacobian,
}

impl CompiledAlgSystem {
    /// Number of algebraic unknowns `K`.
    #[must_use]
    pub const fn n_unknowns(&self) -> usize {
        self.n_unknowns
    }

    /// Number of captured parameters `P`.
    #[must_use]
    pub const fn n_params(&self) -> usize {
        self.n_params
    }

    /// `true` iff Jacobian evaluation uses compiled symbolic derivatives rather than
    /// exact reverse-mode AD fallback.
    #[must_use]
    pub const fn uses_symbolic_jacobian(&self) -> bool {
        matches!(self.jacobian, RhsJacobian::Symbolic(_))
    }
}

impl CompiledOdeRhs {
    /// Number of state components `n_states`.
    #[must_use]
    pub const fn n_states(&self) -> usize {
        self.n_states
    }

    /// Number of captured ODE parameters `n_params`.
    #[must_use]
    pub const fn n_params(&self) -> usize {
        self.n_params
    }

    /// `true` iff sensitivities use the fast compiled symbolic Jacobian rather than
    /// the general reverse-mode AD fallback.
    #[must_use]
    pub const fn uses_symbolic_jacobian(&self) -> bool {
        matches!(self.jacobian, RhsJacobian::Symbolic(_))
    }
}

/// High-level builder lowering unconstrained expressions, matrix ops, ODEs, and
/// factors into a batched SIMD [`CompiledDensity`].
#[derive(Clone, Debug)]
pub struct NativeDensityBuilder {
    inner: DensityBuilder,
    dim: usize,
}

impl NativeDensityBuilder {
    /// Start a builder over `dim` unconstrained input coordinates (`Expr::slot(0..dim)`).
    #[must_use]
    pub fn over_reals(dim: usize) -> Self {
        Self {
            inner: DensityBuilder::over_reals(dim),
            dim,
        }
    }

    /// Override IR optimization pass flags (e.g. from `--ablate-pass`).
    pub fn set_opt_flags(&mut self, flags: crate::ProgramOptFlags) {
        self.inner.set_opt_flags(flags);
    }

    /// Current IR optimization pass flags configured on this builder.
    #[must_use]
    pub const fn opt_flags(&self) -> crate::ProgramOptFlags {
        self.inner.opt_flags()
    }

    /// Memoize `expr` as a program node and return an [`Expr`] handle referencing it.
    ///
    /// # Errors
    /// Returns an error string if `expr` cannot be lowered into the program.
    pub fn bind(&mut self, expr: &Expr) -> Result<Expr, String> {
        self.inner.bind(expr)
    }

    /// Add one log-density expression term directly (`FactorKind::Expression`).
    ///
    /// # Errors
    /// Returns an error string if `expr` fails lowering.
    pub fn add_log_density(&mut self, expr: &Expr) -> Result<(), String> {
        self.inner
            .add_factor(&FactorKind::Expression, std::slice::from_ref(expr))
    }

    /// Add a structured [`FactorKind`] (such as `Normal`, `StdNormal`, `BernoulliLogit`,
    /// `BinomialLogit`, enabling exact QR Gaussian reduction and `ConstMatMul` GLM fusion).
    ///
    /// # Errors
    /// Returns an error string if the factor or its arguments fail lowering.
    pub fn add_factor(&mut self, kind: &FactorKind, args: &[Expr]) -> Result<(), String> {
        self.inner.add_factor(kind, args)
    }

    /// Returns `true` iff `expr`'s statically propagated IR interval lies in `[0, +inf]`.
    ///
    /// # Errors
    /// Returns an error string if `expr` fails lowering.
    pub fn is_known_nonneg(&mut self, expr: &Expr) -> Result<bool, String> {
        self.inner.is_known_nonneg(expr)
    }

    /// Matches `{a, b} = {c * p, c * (1 - p)}` on the hash-consed program DAG (exact same node
    /// IDs for `c` and `p`), returning `Some(handle(c))` for `Beta` concentration hoisting.
    ///
    /// # Errors
    /// Returns an error string if either expression fails lowering.
    pub fn complement_mul_sum(&mut self, a: &Expr, b: &Expr) -> Result<Option<Expr>, String> {
        self.inner.complement_mul_sum(a, b)
    }

    /// Lower-triangular Cholesky decomposition `A = L L^T` on a row-packed lower triangle.
    ///
    /// # Errors
    /// Returns an error string if argument counts mismatch or lowering fails.
    pub fn cholesky_op(&mut self, n: usize, packed_lower: &[Expr]) -> Result<Vec<Expr>, String> {
        if packed_lower.len() != packed(n, 0) {
            return Err(format!(
                "cholesky_op({n}) expects {} packed entries, got {}",
                packed(n, 0),
                packed_lower.len()
            ));
        }
        self.inner.call(ArrayMap::Cholesky { n }, packed_lower)
    }

    /// Lower-triangular self-transpose product `A = L L^T` from row-packed lower-triangular `L`
    /// to row-packed symmetric `A`.
    ///
    /// # Errors
    /// Returns an error string if argument counts mismatch or lowering fails.
    pub fn lower_self_transpose(
        &mut self,
        n: usize,
        packed_lower: &[Expr],
    ) -> Result<Vec<Expr>, String> {
        if packed_lower.len() != packed(n, 0) {
            return Err(format!(
                "lower_self_transpose({n}) expects {} packed entries, got {}",
                packed(n, 0),
                packed_lower.len()
            ));
        }
        self.inner
            .call(ArrayMap::LowerSelfTranspose { n }, packed_lower)
    }

    /// Symmetric eigendecomposition of a row-packed lower triangle of `A` (`n x n`).
    ///
    /// Returns `(eigenvalues, eigenvectors_col_major)` where `eigenvalues` has length `n`
    /// (ascending) and `eigenvectors_col_major[i + n * j]` is row `i`, column `j`.
    ///
    /// # Errors
    /// Returns an error string if argument counts mismatch or lowering fails.
    pub fn eigen_sym(
        &mut self,
        n: usize,
        packed_lower: &[Expr],
    ) -> Result<(Vec<Expr>, Vec<Expr>), String> {
        if packed_lower.len() != packed(n, 0) {
            return Err(format!(
                "eigen_sym({n}) expects {} packed entries, got {}",
                packed(n, 0),
                packed_lower.len()
            ));
        }
        let mut out = self.inner.call(ArrayMap::Eigen { n }, packed_lower)?;
        let vectors = out.split_off(n);
        Ok((out, vectors))
    }

    /// Solve `L x = b` for `n x n` row-packed lower-triangular `L` and length-`n` vector `b`.
    ///
    /// # Errors
    /// Returns an error string if argument counts mismatch or lowering fails.
    pub fn solve_lower(
        &mut self,
        n: usize,
        packed_l: &[Expr],
        rhs: &[Expr],
    ) -> Result<Vec<Expr>, String> {
        if packed_l.len() != packed(n, 0) || rhs.len() != n {
            return Err(format!(
                "solve_lower({n}) expects ({}, {n}), got ({}, {})",
                packed(n, 0),
                packed_l.len(),
                rhs.len()
            ));
        }
        let mut args = Vec::with_capacity(packed_l.len() + rhs.len());
        args.extend_from_slice(packed_l);
        args.extend_from_slice(rhs);
        self.inner.call(ArrayMap::SolveLower { n }, &args)
    }

    /// Solve `L X = B` for `n x n` row-packed lower-triangular `L` and `n x rhs_cols` column-major `B`.
    ///
    /// # Errors
    /// Returns an error string if argument counts mismatch or lowering fails.
    pub fn solve_lower_multi(
        &mut self,
        n: usize,
        rhs_cols: usize,
        packed_l: &[Expr],
        rhs_col_major: &[Expr],
    ) -> Result<Vec<Expr>, String> {
        if packed_l.len() != packed(n, 0) || rhs_col_major.len() != n * rhs_cols {
            return Err(format!(
                "solve_lower_multi({n}, {rhs_cols}) argument length mismatch"
            ));
        }
        let mut args = Vec::with_capacity(packed_l.len() + rhs_col_major.len());
        args.extend_from_slice(packed_l);
        args.extend_from_slice(rhs_col_major);
        self.inner
            .call(ArrayMap::SolveLowerMulti { n, rhs: rhs_cols }, &args)
    }

    /// Exact sparse Gaussian triangular transport `(Q_lower, v, u) -> (x, log_jac)` where
    /// `Q = L L^T`, `x = L^{-T} (v + u)`, and `log_jac = -sum_i ln(L_{ii})`.
    ///
    /// Returns `(x, log_jac)` with `x.len() == plan.dim()`.
    ///
    /// # Errors
    /// Returns an error string if argument counts do not match `plan`.
    pub fn gauss_transport(
        &mut self,
        plan: Arc<SparseGaussianPlan>,
        q_lower: &[Expr],
        v: &[Expr],
        u: &[Expr],
    ) -> Result<(Vec<Expr>, Expr), String> {
        let a_nnz = plan.a_nnz();
        let dim = plan.dim();
        if q_lower.len() != a_nnz || v.len() != dim || u.len() != dim {
            return Err(format!(
                "gauss_transport(dim={dim}, a_nnz={a_nnz}) expects ({a_nnz}, {dim}, {dim}), got ({}, {}, {})",
                q_lower.len(),
                v.len(),
                u.len()
            ));
        }
        let mut args = Vec::with_capacity(a_nnz + 2 * dim);
        args.extend_from_slice(q_lower);
        args.extend_from_slice(v);
        args.extend_from_slice(u);
        let mut outs = self.inner.call(ArrayMap::GaussTransport(plan), &args)?;
        let log_jac = outs
            .pop()
            .ok_or_else(|| "gauss_transport missing log_jac output".to_owned())?;
        Ok((outs, log_jac))
    }

    /// Exact sparse dynamic Gaussian block marginalization `(Q_lower, b) -> log_marginal` where
    /// `log_marginal = 0.5 * b^T Q^{-1} b - 0.5 * log det(Q) + (dim/2) ln(2π)` and reverse-mode
    /// VJP uses `DynamicBlock.dynamicBlock_logMarginal_deriv` + `takahashi_selected_inverse`.
    ///
    /// # Errors
    /// Returns an error string if argument counts do not match `plan`.
    pub fn gauss_marginal(
        &mut self,
        plan: Arc<SparseGaussianPlan>,
        q_lower: &[Expr],
        b: &[Expr],
    ) -> Result<Expr, String> {
        let a_nnz = plan.a_nnz();
        let dim = plan.dim();
        if q_lower.len() != a_nnz || b.len() != dim {
            return Err(format!(
                "gauss_marginal(dim={dim}, a_nnz={a_nnz}) expects ({a_nnz}, {dim}), got ({}, {})",
                q_lower.len(),
                b.len()
            ));
        }
        let mut args = Vec::with_capacity(a_nnz + dim);
        args.extend_from_slice(q_lower);
        args.extend_from_slice(b);
        let mut outs = self.inner.call(ArrayMap::GaussMarginal(plan), &args)?;
        outs.pop()
            .ok_or_else(|| "gauss_marginal missing scalar output".to_owned())
    }

    /// Exact 1D circulant-embedding spectral whitening `f = P Q diag(sqrt(lambda)) w`
    /// (`O(M log M)` forward + reverse VJP with zero steady-state allocations).
    ///
    /// Pass `dynamic_hp = None` when `(alpha, rho)` are `Stage::Data` (fixed at bind time), or
    /// `Some((alpha_expr, rho_expr, nugget))` when `(alpha, rho)` are sampled parameters.
    ///
    /// # Errors
    /// Returns an error string if `w.len() != emb.embed_size()`.
    pub fn circulant_whiten_1d(
        &mut self,
        emb: CirculantEmbedding1D,
        w: &[Expr],
        dynamic_hp: Option<(&Expr, &Expr, f64)>,
    ) -> Result<Vec<Expr>, String> {
        if w.len() != emb.embed_size() {
            return Err(format!(
                "circulant_whiten_1d expects w len {}, got {}",
                emb.embed_size(),
                w.len()
            ));
        }
        match dynamic_hp {
            None => self.inner.call(
                ArrayMap::CirculantWhiten(Arc::new(CirculantWhitenOp::Fixed1D(emb))),
                w,
            ),
            Some((alpha, rho, nugget)) => {
                let mut args = Vec::with_capacity(w.len() + 2);
                args.extend_from_slice(w);
                args.push(alpha.clone());
                args.push(rho.clone());
                self.inner.call(
                    ArrayMap::CirculantWhiten(Arc::new(CirculantWhitenOp::Dynamic1D {
                        base: emb,
                        nugget,
                    })),
                    &args,
                )
            }
        }
    }

    /// Exact 2D BCCB/BTTB circulant-embedding spectral whitening `f = (P1 ⊗ P2) Q_2D diag(sqrt(lambda)) w`
    /// (`O(M1 M2 log(M1 M2))` forward + reverse VJP with zero steady-state allocations).
    ///
    /// # Errors
    /// Returns an error string if `w.len() != emb.embed_size()`.
    pub fn circulant_whiten_2d(
        &mut self,
        emb: CirculantEmbedding2D,
        w: &[Expr],
        dynamic_hp: Option<(&Expr, &Expr, f64)>,
    ) -> Result<Vec<Expr>, String> {
        if w.len() != emb.embed_size() {
            return Err(format!(
                "circulant_whiten_2d expects w len {}, got {}",
                emb.embed_size(),
                w.len()
            ));
        }
        match dynamic_hp {
            None => self.inner.call(
                ArrayMap::CirculantWhiten(Arc::new(CirculantWhitenOp::Fixed2D(emb))),
                w,
            ),
            Some((alpha, rho, nugget)) => {
                let mut args = Vec::with_capacity(w.len() + 2);
                args.extend_from_slice(w);
                args.push(alpha.clone());
                args.push(rho.clone());
                self.inner.call(
                    ArrayMap::CirculantWhiten(Arc::new(CirculantWhitenOp::Dynamic2D {
                        base: emb,
                        nugget,
                    })),
                    &args,
                )
            }
        }
    }

    /// Constant-matrix product `X B` where `X` is `rows x cols` column-major and `B` is
    /// `cols x rhs_cols` column-major. Returns `rows x rhs_cols` column-major outputs.
    ///
    /// # Errors
    /// Returns an error string if dimensions mismatch or lowering fails.
    pub fn const_mat_mul(
        &mut self,
        rows: usize,
        cols: usize,
        x_col_major: Vec<f64>,
        rhs_cols: usize,
        b_col_major: &[Expr],
    ) -> Result<Vec<Expr>, String> {
        if x_col_major.len() != rows * cols || b_col_major.len() != cols * rhs_cols {
            return Err(format!(
                "const_mat_mul({rows}x{cols} * {cols}x{rhs_cols}) length mismatch"
            ));
        }
        let m = ConstMatrix::new(rows, cols, x_col_major);
        self.inner
            .call(ArrayMap::ConstMatMul { m, c: rhs_cols }, b_col_major)
    }

    /// General matrix product `A B` (`r x k` by `k x c`, both column-major).
    ///
    /// # Errors
    /// Returns an error string if dimensions mismatch or lowering fails.
    pub fn mat_mul(
        &mut self,
        r: usize,
        k: usize,
        c: usize,
        active: [bool; 2],
        a_col_major: &[Expr],
        b_col_major: &[Expr],
    ) -> Result<Vec<Expr>, String> {
        if a_col_major.len() != r * k || b_col_major.len() != k * c {
            return Err(format!("mat_mul({r}x{k} * {k}x{c}) length mismatch"));
        }
        let mut args = Vec::with_capacity(a_col_major.len() + b_col_major.len());
        args.extend_from_slice(a_col_major);
        args.extend_from_slice(b_col_major);
        self.inner.call(ArrayMap::MatMul { r, k, c, active }, &args)
    }

    /// Row-wise `log_sum_exp` over a `rows x cols` matrix.
    ///
    /// # Errors
    /// Returns an error string if length mismatches or lowering fails.
    pub fn log_sum_exp_rows(
        &mut self,
        rows: usize,
        cols: usize,
        col_major: bool,
        values: &[Expr],
    ) -> Result<Vec<Expr>, String> {
        if values.len() != rows * cols {
            return Err(format!(
                "log_sum_exp_rows({rows}x{cols}) expected {}, got {}",
                rows * cols,
                values.len()
            ));
        }
        self.inner.call(
            ArrayMap::LogSumExpRows {
                rows,
                cols,
                col_major,
            },
            values,
        )
    }

    /// Overflow-safe Euclidean hypotenuse `hypot(a, b)`.
    ///
    /// # Errors
    /// Returns an error string if lowering fails.
    pub fn hypot(&mut self, a: Expr, b: Expr) -> Result<Expr, String> {
        let out = self.inner.call(ArrayMap::Hypot, &[a, b])?;
        Ok(out[0].clone())
    }

    /// Regularized lower incomplete gamma `P(a, x)` with exact reverse-mode AD.
    ///
    /// # Errors
    /// Returns an error string if lowering fails.
    pub fn gamma_p(&mut self, a: Expr, x: Expr) -> Result<Expr, String> {
        if let (Some(av), Some(xv)) = (a.as_const(), x.as_const()) {
            return Ok(Expr::c(numenomics_core::special::gamma_p(av, xv)));
        }
        let out = self.inner.call(ArrayMap::GammaP, &[a, x])?;
        Ok(out[0].clone())
    }

    /// Regularized upper incomplete gamma `Q(a, x)` with exact reverse-mode AD.
    ///
    /// # Errors
    /// Returns an error string if lowering fails.
    pub fn gamma_q(&mut self, a: Expr, x: Expr) -> Result<Expr, String> {
        if let (Some(av), Some(xv)) = (a.as_const(), x.as_const()) {
            return Ok(Expr::c(numenomics_core::special::gamma_q(av, xv)));
        }
        let out = self.inner.call(ArrayMap::GammaQ, &[a, x])?;
        Ok(out[0].clone())
    }

    /// Log regularized lower incomplete gamma `ln P(a, x)` with exact reverse-mode AD.
    ///
    /// # Errors
    /// Returns an error string if lowering fails.
    pub fn log_gamma_p(&mut self, a: Expr, x: Expr) -> Result<Expr, String> {
        if let (Some(av), Some(xv)) = (a.as_const(), x.as_const()) {
            return Ok(Expr::c(numenomics_core::special::log_gamma_p(av, xv)));
        }
        let out = self.inner.call(ArrayMap::LogGammaP, &[a, x])?;
        Ok(out[0].clone())
    }

    /// Log regularized upper incomplete gamma `ln Q(a, x)` with exact reverse-mode AD.
    ///
    /// # Errors
    /// Returns an error string if lowering fails.
    pub fn log_gamma_q(&mut self, a: Expr, x: Expr) -> Result<Expr, String> {
        if let (Some(av), Some(xv)) = (a.as_const(), x.as_const()) {
            return Ok(Expr::c(numenomics_core::special::log_gamma_q(av, xv)));
        }
        let out = self.inner.call(ArrayMap::LogGammaQ, &[a, x])?;
        Ok(out[0].clone())
    }

    /// Regularized incomplete beta `I_x(a, b)` with exact reverse-mode AD.
    ///
    /// # Errors
    /// Returns an error string if lowering fails.
    pub fn inc_beta(&mut self, a: Expr, b: Expr, x: Expr) -> Result<Expr, String> {
        if let (Some(av), Some(bv), Some(xv)) = (a.as_const(), b.as_const(), x.as_const()) {
            return Ok(Expr::c(numenomics_core::special::inc_beta(av, bv, xv)));
        }
        let out = self.inner.call(ArrayMap::IncBeta, &[a, b, x])?;
        Ok(out[0].clone())
    }

    /// Log regularized incomplete beta `ln I_x(a, b)` with exact reverse-mode AD.
    ///
    /// # Errors
    /// Returns an error string if lowering fails.
    pub fn log_inc_beta(&mut self, a: Expr, b: Expr, x: Expr) -> Result<Expr, String> {
        if let (Some(av), Some(bv), Some(xv)) = (a.as_const(), b.as_const(), x.as_const()) {
            return Ok(Expr::c(numenomics_core::special::log_inc_beta(av, bv, xv)));
        }
        let out = self.inner.call(ArrayMap::LogIncBeta, &[a, b, x])?;
        Ok(out[0].clone())
    }

    /// Complementary log regularized incomplete beta `ln(1 - I_x(a, b))` with exact reverse-mode AD.
    ///
    /// # Errors
    /// Returns an error string if lowering fails.
    pub fn log_inc_beta_comp(&mut self, a: Expr, b: Expr, x: Expr) -> Result<Expr, String> {
        if let (Some(av), Some(bv), Some(xv)) = (a.as_const(), b.as_const(), x.as_const()) {
            return Ok(Expr::c(numenomics_core::special::log_inc_beta_comp(
                av, bv, xv,
            )));
        }
        let out = self.inner.call(ArrayMap::LogIncBetaComp, &[a, b, x])?;
        Ok(out[0].clone())
    }

    /// Cancellation-free `ln I_{u / (u + v)}(a, b)` with exact reverse-mode AD.
    ///
    /// # Errors
    /// Returns an error string if lowering fails.
    pub fn log_inc_beta_ratio(
        &mut self,
        a: Expr,
        b: Expr,
        u: Expr,
        v: Expr,
    ) -> Result<Expr, String> {
        if let (Some(av), Some(bv), Some(uv), Some(vv)) =
            (a.as_const(), b.as_const(), u.as_const(), v.as_const())
        {
            return Ok(Expr::c(numenomics_core::special::log_inc_beta_ratio(
                av, bv, uv, vv,
            )));
        }
        let out = self.inner.call(ArrayMap::LogIncBetaRatio, &[a, b, u, v])?;
        Ok(out[0].clone())
    }

    /// Log complementary CDF `ln P(X > x)` of `student_t(nu, mu, sigma)` with exact reverse-mode AD.
    ///
    /// # Errors
    /// Returns an error string if lowering fails.
    pub fn student_t_lccdf(
        &mut self,
        x: Expr,
        nu: Expr,
        mu: Expr,
        sigma: Expr,
    ) -> Result<Expr, String> {
        if let (Some(xv), Some(nuv), Some(muv), Some(sv)) =
            (x.as_const(), nu.as_const(), mu.as_const(), sigma.as_const())
        {
            return Ok(Expr::c(numenomics_core::special::student_t_lccdf(
                xv, nuv, muv, sv,
            )));
        }
        let out = self
            .inner
            .call(ArrayMap::StudentTLccdf, &[x, nu, mu, sigma])?;
        Ok(out[0].clone())
    }

    /// Log CDF `ln P(X <= x)` of `half_student_t(nu, sigma)` with exact reverse-mode AD.
    ///
    /// # Errors
    /// Returns an error string if lowering fails.
    pub fn half_student_t_lcdf(&mut self, x: Expr, nu: Expr, sigma: Expr) -> Result<Expr, String> {
        if let (Some(xv), Some(nuv), Some(sv)) = (x.as_const(), nu.as_const(), sigma.as_const()) {
            return Ok(Expr::c(numenomics_core::special::half_student_t_lcdf(
                xv, nuv, sv,
            )));
        }
        let out = self
            .inner
            .call(ArrayMap::HalfStudentTLcdf, &[x, nu, sigma])?;
        Ok(out[0].clone())
    }

    /// Piecewise-constant integer floor `floor(x)` (constant-folded when `x` is constant).
    ///
    /// # Errors
    /// Returns an error string if lowering fails.
    pub fn floor(&mut self, x: Expr) -> Result<Expr, String> {
        if let Some(xv) = x.as_const() {
            return Ok(Expr::c(xv.floor()));
        }
        let out = self.inner.call(ArrayMap::Floor, &[x])?;
        Ok(out[0].clone())
    }

    /// Piecewise-constant integer ceiling `ceil(x)` (constant-folded when `x` is constant).
    ///
    /// # Errors
    /// Returns an error string if lowering fails.
    pub fn ceil(&mut self, x: Expr) -> Result<Expr, String> {
        if let Some(xv) = x.as_const() {
            return Ok(Expr::c(xv.ceil()));
        }
        let out = self.inner.call(ArrayMap::Ceil, &[x])?;
        Ok(out[0].clone())
    }

    /// Lane-vectorized branchless `select(cmp(lhs[i], rhs[i]), then_vals[i], else_vals[i])`
    /// over `n = lhs.len()` lanes.
    ///
    /// Callers MUST ensure both `then_vals` and `else_vals` are non-faulting and finite on
    /// untaken lanes (e.g. via structural safety proof and input masking); whenever that cannot
    /// be proven, fail closed to [`Self::cond_branch`] / [`Self::cond_branch_maps`].
    ///
    /// # Errors
    /// Returns an error string if input slice lengths mismatch or lowering fails.
    pub fn select_batch(
        &mut self,
        cmp: BranchCmp,
        lhs: &[Expr],
        rhs: &[Expr],
        then_vals: &[Expr],
        else_vals: &[Expr],
    ) -> Result<Vec<Expr>, String> {
        let n_lanes = lhs.len();
        if rhs.len() != n_lanes || then_vals.len() != n_lanes || else_vals.len() != n_lanes {
            return Err(format!(
                "select_batch len mismatch: lhs={n_lanes}, rhs={}, then={}, else={}",
                rhs.len(),
                then_vals.len(),
                else_vals.len()
            ));
        }
        if n_lanes == 0 {
            return Ok(Vec::new());
        }
        let mut args = Vec::with_capacity(4 * n_lanes);
        args.extend_from_slice(lhs);
        args.extend_from_slice(rhs);
        args.extend_from_slice(then_vals);
        args.extend_from_slice(else_vals);
        self.inner.call(
            ArrayMap::SelectBatch {
                cmp: cmp.into(),
                n_lanes,
            },
            &args,
        )
    }

    /// Conditional branch executing only the active sub-program in forward and reverse mode.
    ///
    /// `then_outputs` and `else_outputs` are expressions over `Expr::slot(0..captured.len())`.
    ///
    /// # Errors
    /// Returns an error string if branch output lengths mismatch or compilation fails.
    pub fn cond_branch(
        &mut self,
        cmp: BranchCmp,
        lhs: Expr,
        rhs: Expr,
        captured: &[Expr],
        then_outputs: &[Expr],
        else_outputs: &[Expr],
    ) -> Result<Vec<Expr>, String> {
        if then_outputs.len() != else_outputs.len() {
            return Err(format!(
                "cond_branch output len mismatch: then={} vs else={}",
                then_outputs.len(),
                else_outputs.len()
            ));
        }
        let n_cap = captured.len();
        let opt_flags = self.opt_flags();
        let (then_prog, then_out) = compile_subprogram(n_cap, then_outputs, opt_flags)?;
        let (else_prog, else_out) = compile_subprogram(n_cap, else_outputs, opt_flags)?;
        let br = CondBranch {
            cmp: cmp.into(),
            n_captured: n_cap,
            n_out: then_outputs.len(),
            then_prog,
            then_out,
            else_prog,
            else_out,
        };
        let mut args = Vec::with_capacity(2 + n_cap);
        args.push(lhs);
        args.push(rhs);
        args.extend_from_slice(captured);
        self.inner.call(ArrayMap::CondBranch(Box::new(br)), &args)
    }

    /// Conditional branch over two pre-compiled branch sub-programs (`then_map`, `else_map`),
    /// executing only the active sub-program in forward and reverse mode.
    ///
    /// Both maps must have `dim == captured.len()` and identical output lengths.
    ///
    /// # Errors
    /// Returns an error string if input/output dimensions mismatch or lowering fails.
    pub fn cond_branch_maps(
        &mut self,
        cmp: BranchCmp,
        lhs: Expr,
        rhs: Expr,
        captured: &[Expr],
        then_map: CompiledVectorMap,
        else_map: CompiledVectorMap,
    ) -> Result<Vec<Expr>, String> {
        let n_cap = captured.len();
        if then_map.dim != n_cap || else_map.dim != n_cap {
            return Err(format!(
                "cond_branch_maps input dim mismatch: captured={n_cap}, then={}, else={}",
                then_map.dim, else_map.dim
            ));
        }
        if then_map.outputs.len() != else_map.outputs.len() {
            return Err(format!(
                "cond_branch_maps output len mismatch: then={} vs else={}",
                then_map.outputs.len(),
                else_map.outputs.len()
            ));
        }
        let br = CondBranch {
            cmp: cmp.into(),
            n_captured: n_cap,
            n_out: then_map.outputs.len(),
            then_prog: then_map.program,
            then_out: then_map.outputs,
            else_prog: else_map.program,
            else_out: else_map.outputs,
        };
        let mut args = Vec::with_capacity(2 + n_cap);
        args.push(lhs);
        args.push(rhs);
        args.extend_from_slice(captured);
        self.inner.call(ArrayMap::CondBranch(Box::new(br)), &args)
    }

    /// Non-stiff Dormand-Prince RK45 initial-value ODE solver with forward sensitivities,
    /// matching Stan's `integrate_ode_rk45` / Boost.Odeint step-for-step.
    ///
    /// `rhs_exprs` has length `n_states` over slots `[t, z_0..z_{n-1}, theta_0..theta_{p-1}]`.
    /// `jacobian_exprs` contains `(state_idx, arg_idx, d(rhs[state_idx])/d(arg_idx))` where
    /// `arg_idx` indexes `[z_0..z_{n-1}, theta_0..theta_{p-1}]` (0-based, excluding `t`).
    ///
    /// Returns `ts.len() * n_states` outputs ordered by time major (`out[t * n_states + s]`).
    ///
    /// # Errors
    /// Returns an error string if dimensions are invalid or compilation fails.
    #[allow(clippy::too_many_arguments)]
    pub fn rk45(
        &mut self,
        t0: f64,
        ts: Vec<f64>,
        rel_tol: f64,
        abs_tol: f64,
        max_steps: usize,
        z0: &[Expr],
        theta: &[Expr],
        rhs_exprs: &[Expr],
        jacobian_exprs: &[(usize, usize, Expr)],
    ) -> Result<Vec<Expr>, String> {
        let n_states = z0.len();
        let n_params = theta.len();
        if rhs_exprs.len() != n_states {
            return Err(format!(
                "rk45 rhs len {} != n_states {n_states}",
                rhs_exprs.len()
            ));
        }
        let n_slots = 1 + n_states + n_params;
        let mut all_exprs = Vec::with_capacity(rhs_exprs.len() + jacobian_exprs.len());
        all_exprs.extend_from_slice(rhs_exprs);
        for (_, _, je) in jacobian_exprs {
            all_exprs.push(je.clone());
        }
        let (rhs, out_pos) = compile_subprogram(n_slots, &all_exprs, self.opt_flags())?;
        let derivatives = out_pos[..n_states].to_vec();
        let jacobian: Vec<JacobianEntry> = jacobian_exprs
            .iter()
            .enumerate()
            .map(|(idx, &(state, arg, _))| JacobianEntry {
                state,
                arg,
                at: out_pos[n_states + idx],
            })
            .collect();
        let active = [
            z0.iter().any(|e| e.as_const().is_none()),
            theta.iter().any(|e| e.as_const().is_none()),
        ];
        let ode = Rk45 {
            n_states,
            n_params,
            active,
            t0,
            ts,
            rel_tol,
            abs_tol,
            max_steps,
            rhs,
            derivatives,
            jacobian: RhsJacobian::Symbolic(jacobian),
        };
        let mut args = Vec::with_capacity(n_states + n_params);
        args.extend_from_slice(z0);
        args.extend_from_slice(theta);
        self.inner.call(ArrayMap::Rk45(Box::new(ode)), &args)
    }

    /// Non-stiff Dormand-Prince RK45 initial-value ODE solver with forward sensitivities
    /// from a pre-compiled [`CompiledOdeRhs`] (built via [`Self::finish_ode_rhs`]).
    ///
    /// Returns `ts.len() * n_states` outputs ordered by time major (`out[t * n_states + s]`).
    ///
    /// # Errors
    /// Returns an error string if dimensions, times, or tolerances are invalid or compilation fails.
    #[allow(clippy::too_many_arguments)]
    pub fn rk45_compiled(
        &mut self,
        t0: f64,
        ts: Vec<f64>,
        rel_tol: f64,
        abs_tol: f64,
        max_steps: usize,
        z0: &[Expr],
        theta: &[Expr],
        rhs: CompiledOdeRhs,
    ) -> Result<Vec<Expr>, String> {
        let n_states = z0.len();
        let n_params = theta.len();
        if n_states == 0 || rhs.n_states != n_states || rhs.n_params != n_params {
            return Err(format!(
                "rk45_compiled dimension mismatch: z0={n_states}, theta={n_params}, rhs=({}, {})",
                rhs.n_states, rhs.n_params
            ));
        }
        if !t0.is_finite() {
            return Err(format!("rk45_compiled non-finite t0: {t0}"));
        }
        if ts.is_empty() {
            return Err("rk45_compiled time grid ts must be non-empty".to_owned());
        }
        for (i, &t) in ts.iter().enumerate() {
            let prev = if i == 0 { t0 } else { ts[i - 1] };
            let valid_order = if i == 0 { t > prev } else { t >= prev };
            if !(t.is_finite() && valid_order) {
                return Err(format!(
                    "rk45_compiled ts[{i}]={t} must be finite and {} {prev}",
                    if i == 0 {
                        "strictly greater than"
                    } else {
                        "greater than or equal to"
                    }
                ));
            }
        }
        if !rel_tol.is_finite() || rel_tol <= 0.0 {
            return Err(format!(
                "rk45_compiled rel_tol must be finite and > 0, got {rel_tol}"
            ));
        }
        if !abs_tol.is_finite() || abs_tol <= 0.0 {
            return Err(format!(
                "rk45_compiled abs_tol must be finite and > 0, got {abs_tol}"
            ));
        }
        if max_steps == 0 {
            return Err("rk45_compiled max_steps must be >= 1".to_owned());
        }
        let active = [
            z0.iter().any(|e| e.as_const().is_none()),
            theta.iter().any(|e| e.as_const().is_none()),
        ];
        let ode = Rk45 {
            n_states,
            n_params,
            active,
            t0,
            ts,
            rel_tol,
            abs_tol,
            max_steps,
            rhs: rhs.program,
            derivatives: rhs.derivatives,
            jacobian: rhs.jacobian,
        };
        let mut args = Vec::with_capacity(n_states + n_params);
        args.extend_from_slice(z0);
        args.extend_from_slice(theta);
        self.inner.call(ArrayMap::Rk45(Box::new(ode)), &args)
    }

    /// Stiff variable-order BDF1–BDF5 initial-value ODE solver with exact staggered-corrector
    /// forward sensitivities from a pre-compiled [`CompiledOdeRhs`] (built via
    /// [`Self::finish_ode_rhs_bdf`]).
    ///
    /// Returns `ts.len() * n_states` outputs ordered by time major (`out[t * n_states + s]`).
    ///
    /// # Errors
    /// Returns an error string if dimensions, times, or tolerances are invalid or compilation fails.
    #[allow(clippy::too_many_arguments)]
    pub fn bdf_compiled(
        &mut self,
        t0: f64,
        ts: Vec<f64>,
        rel_tol: f64,
        abs_tol: f64,
        max_steps: usize,
        z0: &[Expr],
        theta: &[Expr],
        rhs: CompiledOdeRhs,
    ) -> Result<Vec<Expr>, String> {
        let n_states = z0.len();
        let n_params = theta.len();
        if n_states == 0 || rhs.n_states != n_states || rhs.n_params != n_params {
            return Err(format!(
                "bdf_compiled dimension mismatch: z0={n_states}, theta={n_params}, rhs=({}, {})",
                rhs.n_states, rhs.n_params
            ));
        }
        if !t0.is_finite() {
            return Err(format!("bdf_compiled non-finite t0: {t0}"));
        }
        if ts.is_empty() {
            return Err("bdf_compiled time grid ts must be non-empty".to_owned());
        }
        for (i, &t) in ts.iter().enumerate() {
            let prev = if i == 0 { t0 } else { ts[i - 1] };
            let valid_order = if i == 0 { t > prev } else { t >= prev };
            if !(t.is_finite() && valid_order) {
                return Err(format!(
                    "bdf_compiled ts[{i}]={t} must be finite and {} {prev}",
                    if i == 0 {
                        "strictly greater than"
                    } else {
                        "greater than or equal to"
                    }
                ));
            }
        }
        if !rel_tol.is_finite() || rel_tol <= 0.0 {
            return Err(format!(
                "bdf_compiled rel_tol must be finite and > 0, got {rel_tol}"
            ));
        }
        if !abs_tol.is_finite() || abs_tol <= 0.0 {
            return Err(format!(
                "bdf_compiled abs_tol must be finite and > 0, got {abs_tol}"
            ));
        }
        if max_steps == 0 {
            return Err("bdf_compiled max_steps must be >= 1".to_owned());
        }
        let active = [
            z0.iter().any(|e| e.as_const().is_none()),
            theta.iter().any(|e| e.as_const().is_none()),
        ];
        if !rhs.has_state_jacobian {
            return Err(
                "bdf_compiled requires state Jacobian compiled via finish_ode_rhs_bdf".to_owned(),
            );
        }
        if rhs.compiled_active != active {
            return Err(format!(
                "bdf_compiled active flags mismatch: rhs compiled for {:?}, call has {active:?}",
                rhs.compiled_active
            ));
        }
        let ode = Bdf {
            n_states,
            n_params,
            active,
            t0,
            ts,
            rel_tol,
            abs_tol,
            max_steps,
            rhs: rhs.program,
            derivatives: rhs.derivatives,
            jacobian: rhs.jacobian,
        };
        let mut args = Vec::with_capacity(n_states + n_params);
        args.extend_from_slice(z0);
        args.extend_from_slice(theta);
        self.inner.call(ArrayMap::Bdf(Box::new(ode)), &args)
    }

    /// Nonlinear algebraic root-finder solving `F(y*, theta) = 0` via damped Newton-Raphson +
    /// Armijo backtracking line search with exact Implicit Function Theorem reverse-mode VJP,
    /// from a pre-compiled [`CompiledAlgSystem`] (built via [`Self::finish_algebra_system`]).
    ///
    /// Returns `n_unknowns` outputs `y*`.
    ///
    /// # Errors
    /// Returns an error string if dimensions or tolerances are invalid or compilation fails.
    #[allow(clippy::too_many_arguments)]
    pub fn algebra_solver_compiled(
        &mut self,
        rel_tol: f64,
        f_tol: f64,
        max_steps: usize,
        y_guess: &[Expr],
        theta: &[Expr],
        system: CompiledAlgSystem,
    ) -> Result<Vec<Expr>, String> {
        let n_unknowns = y_guess.len();
        let n_params = theta.len();
        if n_unknowns == 0 || system.n_unknowns != n_unknowns || system.n_params != n_params {
            return Err(format!(
                "algebra_solver_compiled dimension mismatch: y_guess={n_unknowns}, theta={n_params}, system=({}, {})",
                system.n_unknowns, system.n_params
            ));
        }
        if !rel_tol.is_finite() || rel_tol <= 0.0 {
            return Err(format!(
                "algebra_solver_compiled rel_tol must be finite and > 0, got {rel_tol}"
            ));
        }
        if !f_tol.is_finite() || f_tol <= 0.0 {
            return Err(format!(
                "algebra_solver_compiled f_tol must be finite and > 0, got {f_tol}"
            ));
        }
        if max_steps == 0 {
            return Err("algebra_solver_compiled max_steps must be >= 1".to_owned());
        }
        let active_params = theta.iter().any(|e| e.as_const().is_none());
        if system.compiled_active_params != active_params {
            return Err(format!(
                "algebra_solver_compiled active_params mismatch: system compiled for {}, call has {active_params}",
                system.compiled_active_params
            ));
        }
        let alg = AlgebraSolver {
            n_unknowns,
            n_params,
            active_params,
            rel_tol,
            f_tol,
            max_steps,
            system: system.program,
            residuals: system.residuals,
            jacobian: system.jacobian,
        };
        let mut args = Vec::with_capacity(n_unknowns + n_params);
        args.extend_from_slice(y_guess);
        args.extend_from_slice(theta);
        self.inner
            .call(ArrayMap::AlgebraSolver(Box::new(alg)), &args)
    }

    /// Finalize into an executable [`CompiledDensity`].
    ///
    /// # Errors
    /// Returns an error string if finalization fails.
    pub fn finish(self) -> Result<CompiledDensity, String> {
        self.inner.finish()
    }

    /// Finalize a factor-free builder over `1 + n_states + n_params` slots
    /// (`[t, z_0..z_{n-1}, theta_0..theta_{p-1}]`) into a [`CompiledOdeRhs`] for
    /// [`Self::rk45_compiled`].
    ///
    /// Attempts symbolic Jacobian differentiation via `ProgramBuilder::gradient` first for
    /// zero-overhead single-pass sensitivity evaluation, and falls back seamlessly to exact
    /// reverse-mode AD over the RHS program when the RHS contains operations without symbolic
    /// derivatives (e.g., `select`/`CondBranch`, `abs`, `max`/`min`, `mat_mul`, `hypot`).
    ///
    /// # Errors
    /// Returns an error string if dimensions mismatch, any factor was added, or lowering fails.
    pub fn finish_ode_rhs(
        self,
        n_states: usize,
        n_params: usize,
        active: [bool; 2],
        rhs_outputs: &[Expr],
    ) -> Result<CompiledOdeRhs, String> {
        let expected_dim = 1 + n_states + n_params;
        if n_states == 0 || self.dim != expected_dim || rhs_outputs.len() != n_states {
            return Err(format!(
                "finish_ode_rhs dimension mismatch: builder dim={}, expected {expected_dim}, rhs_outputs={} vs n_states={n_states}",
                self.dim,
                rhs_outputs.len()
            ));
        }
        let mut pb = self.inner.into_program()?;
        let mut roots = Vec::with_capacity(n_states);
        for e in rhs_outputs {
            roots.push(pb.expr(e)?);
        }
        if !active[0] && !active[1] {
            let (program, pos) = pb.finish(&roots);
            let derivatives = roots.iter().map(|&r| pos[r as usize]).collect();
            return Ok(CompiledOdeRhs {
                n_states,
                n_params,
                compiled_active: active,
                has_state_jacobian: false,
                program,
                derivatives,
                jacobian: RhsJacobian::Symbolic(Vec::new()),
            });
        }
        let mut sym_pb = pb.clone();
        let args: Vec<u32> = (1..=n_states + n_params).map(|s| sym_pb.slot(s)).collect();
        let mut sym_roots = roots.clone();
        let mut entries = Vec::new();
        let mut sym_ok = true;
        for state in 0..n_states {
            if let Ok(g) = sym_pb.gradient(sym_roots[state], &args) {
                for (arg, d) in g.into_iter().enumerate() {
                    if let Some(d) = d
                        && (arg < n_states || active[1])
                    {
                        entries.push((state, arg));
                        sym_roots.push(d);
                    }
                }
            } else {
                sym_ok = false;
                break;
            }
        }
        if sym_ok {
            let (program, pos) = sym_pb.finish(&sym_roots);
            let derivatives = sym_roots[..n_states]
                .iter()
                .map(|&r| pos[r as usize])
                .collect();
            let jacobian = entries
                .iter()
                .zip(&sym_roots[n_states..])
                .map(|(&(state, arg), &d)| JacobianEntry {
                    state,
                    arg,
                    at: pos[d as usize],
                })
                .collect();
            Ok(CompiledOdeRhs {
                n_states,
                n_params,
                compiled_active: active,
                has_state_jacobian: active[0] || active[1],
                program,
                derivatives,
                jacobian: RhsJacobian::Symbolic(jacobian),
            })
        } else {
            let (program, pos) = pb.finish(&roots);
            let derivatives = roots.iter().map(|&r| pos[r as usize]).collect();
            Ok(CompiledOdeRhs {
                n_states,
                n_params,
                compiled_active: active,
                has_state_jacobian: active[0] || active[1],
                program,
                derivatives,
                jacobian: RhsJacobian::ReverseAd,
            })
        }
    }

    /// Finalize a factor-free builder over `1 + n_states + n_params` slots
    /// (`[t, z_0..z_{n-1}, theta_0..theta_{p-1}]`) into a [`CompiledOdeRhs`] for
    /// [`Self::bdf_compiled`].
    ///
    /// Unlike [`Self::finish_ode_rhs`], this ALWAYS compiles the exact state Jacobian `df/dy`
    /// (needed for implicit Newton iterations even when `active == [false, false]`), plus
    /// `df/dtheta` whenever `active[1]` is true, falling back to exact reverse-mode AD when
    /// symbolic differentiation is unavailable.
    ///
    /// # Errors
    /// Returns an error string if dimensions mismatch, any factor was added, or lowering fails.
    pub fn finish_ode_rhs_bdf(
        self,
        n_states: usize,
        n_params: usize,
        active: [bool; 2],
        rhs_outputs: &[Expr],
    ) -> Result<CompiledOdeRhs, String> {
        let expected_dim = 1 + n_states + n_params;
        if n_states == 0 || self.dim != expected_dim || rhs_outputs.len() != n_states {
            return Err(format!(
                "finish_ode_rhs_bdf dimension mismatch: builder dim={}, expected {expected_dim}, rhs_outputs={} vs n_states={n_states}",
                self.dim,
                rhs_outputs.len()
            ));
        }
        let mut pb = self.inner.into_program()?;
        let mut roots = Vec::with_capacity(n_states);
        for e in rhs_outputs {
            roots.push(pb.expr(e)?);
        }
        let mut sym_pb = pb.clone();
        let n_diff_args = if active[1] {
            n_states + n_params
        } else {
            n_states
        };
        let args: Vec<u32> = (1..=n_diff_args).map(|s| sym_pb.slot(s)).collect();
        let mut sym_roots = roots.clone();
        let mut entries = Vec::new();
        let mut sym_ok = true;
        for state in 0..n_states {
            if let Ok(g) = sym_pb.gradient(sym_roots[state], &args) {
                for (arg, d) in g.into_iter().enumerate() {
                    if let Some(d) = d {
                        entries.push((state, arg));
                        sym_roots.push(d);
                    }
                }
            } else {
                sym_ok = false;
                break;
            }
        }
        if sym_ok {
            let (program, pos) = sym_pb.finish(&sym_roots);
            let derivatives = sym_roots[..n_states]
                .iter()
                .map(|&r| pos[r as usize])
                .collect();
            let jacobian = entries
                .iter()
                .zip(&sym_roots[n_states..])
                .map(|(&(state, arg), &d)| JacobianEntry {
                    state,
                    arg,
                    at: pos[d as usize],
                })
                .collect();
            Ok(CompiledOdeRhs {
                n_states,
                n_params,
                compiled_active: active,
                has_state_jacobian: true,
                program,
                derivatives,
                jacobian: RhsJacobian::Symbolic(jacobian),
            })
        } else {
            let (program, pos) = pb.finish(&roots);
            let derivatives = roots.iter().map(|&r| pos[r as usize]).collect();
            Ok(CompiledOdeRhs {
                n_states,
                n_params,
                compiled_active: active,
                has_state_jacobian: true,
                program,
                derivatives,
                jacobian: RhsJacobian::ReverseAd,
            })
        }
    }

    /// Finalize a factor-free builder over `n_unknowns + n_params` slots
    /// (`[y_0..y_{n-1}, theta_0..theta_{p-1}]`) into a [`CompiledAlgSystem`] for
    /// [`Self::algebra_solver_compiled`].
    ///
    /// Always compiles the exact state Jacobian `dF/dy` (for Newton iterations and IFT LU
    /// factorization) and, when `active_params` is true, compiles `dF/dtheta` (or falls back
    /// to exact single-pass reverse-mode AD).
    ///
    /// # Errors
    /// Returns an error string if dimensions mismatch, any factor was added, or lowering fails.
    pub fn finish_algebra_system(
        self,
        n_unknowns: usize,
        n_params: usize,
        active_params: bool,
        residual_outputs: &[Expr],
    ) -> Result<CompiledAlgSystem, String> {
        let expected_dim = n_unknowns + n_params;
        if n_unknowns == 0 || self.dim != expected_dim || residual_outputs.len() != n_unknowns {
            return Err(format!(
                "finish_algebra_system dimension mismatch: builder dim={}, expected {expected_dim}, outputs={} vs n_unknowns={n_unknowns}",
                self.dim,
                residual_outputs.len()
            ));
        }
        let mut pb = self.inner.into_program()?;
        let mut roots = Vec::with_capacity(n_unknowns);
        for e in residual_outputs {
            roots.push(pb.expr(e)?);
        }
        let mut sym_pb = pb.clone();
        let n_diff_args = if active_params {
            n_unknowns + n_params
        } else {
            n_unknowns
        };
        let args: Vec<u32> = (0..n_diff_args).map(|s| sym_pb.slot(s)).collect();
        let mut sym_roots = roots.clone();
        let mut entries = Vec::new();
        let mut sym_ok = true;
        for row in 0..n_unknowns {
            if let Ok(g) = sym_pb.gradient(sym_roots[row], &args) {
                for (arg, d) in g.into_iter().enumerate() {
                    if let Some(d) = d {
                        entries.push((row, arg));
                        sym_roots.push(d);
                    }
                }
            } else {
                sym_ok = false;
                break;
            }
        }
        if sym_ok {
            let (program, pos) = sym_pb.finish(&sym_roots);
            let residuals = sym_roots[..n_unknowns]
                .iter()
                .map(|&r| pos[r as usize])
                .collect();
            let jacobian = entries
                .iter()
                .zip(&sym_roots[n_unknowns..])
                .map(|(&(state, arg), &d)| JacobianEntry {
                    state,
                    arg,
                    at: pos[d as usize],
                })
                .collect();
            Ok(CompiledAlgSystem {
                n_unknowns,
                n_params,
                compiled_active_params: active_params,
                program,
                residuals,
                jacobian: RhsJacobian::Symbolic(jacobian),
            })
        } else {
            let (program, pos) = pb.finish(&roots);
            let residuals = roots.iter().map(|&r| pos[r as usize]).collect();
            Ok(CompiledAlgSystem {
                n_unknowns,
                n_params,
                compiled_active_params: active_params,
                program,
                residuals,
                jacobian: RhsJacobian::ReverseAd,
            })
        }
    }

    /// Finalize a factor-free builder into a [`CompiledVectorMap`] evaluating `outputs`.
    ///
    /// # Errors
    /// Returns an error string if any factor was added or an expression fails lowering.
    pub fn finish_vector_map(self, outputs: &[Expr]) -> Result<CompiledVectorMap, String> {
        let mut pb = self.inner.into_program()?;
        let mut roots = Vec::with_capacity(outputs.len());
        for e in outputs {
            roots.push(pb.expr(e)?);
        }
        let (program, pos) = pb.finish(&roots);
        let out_pos: Vec<u32> = roots.iter().map(|&r| pos[r as usize]).collect();
        Ok(CompiledVectorMap {
            program,
            outputs: out_pos,
            dim: self.dim,
        })
    }
}

fn compile_subprogram(
    n_slots: usize,
    outputs: &[Expr],
    opt_flags: crate::ProgramOptFlags,
) -> Result<(Program, Vec<u32>), String> {
    let mut pb = ProgramBuilder::new(n_slots, Vec::new());
    pb.set_opt_flags(opt_flags);
    let mut roots = Vec::with_capacity(outputs.len());
    for e in outputs {
        roots.push(pb.expr(e)?);
    }
    let (prog, pos) = pb.finish(&roots);
    let out_pos: Vec<u32> = roots.iter().map(|&r| pos[r as usize]).collect();
    Ok((prog, out_pos))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiled_vector_map_eval_with_scratch_is_bit_identical_across_reuses() {
        let b1 = NativeDensityBuilder::over_reals(3);
        let x0 = Expr::slot(0);
        let x1 = Expr::slot(1);
        let x2 = Expr::slot(2);
        let map1 = b1
            .finish_vector_map(&[
                x0.clone() + x1.clone().exp() * Expr::c(2.5),
                (x2.clone() - x0.clone()) * (x1.clone() + Expr::c(1.25)),
                x0.clone() * x2.clone() + Expr::c(-0.75),
            ])
            .expect("compile map1");

        let b2 = NativeDensityBuilder::over_reals(2);
        let y0 = Expr::slot(0);
        let y1 = Expr::slot(1);
        let map2 = b2
            .finish_vector_map(&[
                y0.clone().exp() + Expr::c(3.0),
                y0.clone() * y1.clone() - Expr::c(4.5),
            ])
            .expect("compile map2");

        let mut scratch = ProgramScratch::default();
        for step in 0..8 {
            let s = f64::from(step) * 0.17 - 0.5;
            let in1 = [s, -0.3 * s + 0.2, 0.8 * s - 0.1];
            let mut ref1 = [0.0; 3];
            let mut fast1 = [0.0; 3];
            map1.eval(&in1, &mut ref1);
            map1.eval_with_scratch(&in1, &mut fast1, &mut scratch);
            for (r, f) in ref1.iter().zip(&fast1) {
                assert_eq!(r.to_bits(), f.to_bits(), "map1 mismatch at step {step}");
            }

            // Reusing the same ProgramScratch on a different CompiledVectorMap must rebind constants.
            let in2 = [s * 0.5, -s + 0.4];
            let mut ref2 = [0.0; 2];
            let mut fast2 = [0.0; 2];
            map2.eval(&in2, &mut ref2);
            map2.eval_with_scratch(&in2, &mut fast2, &mut scratch);
            for (r, f) in ref2.iter().zip(&fast2) {
                assert_eq!(r.to_bits(), f.to_bits(), "map2 mismatch at step {step}");
            }
        }
    }

    #[test]
    fn gauss_transport_compiled_density_fd_parity_and_tiny_sigma() {
        use crate::compiled_density::DensityScratch;
        use crate::sparse_gaussian::SparseGaussianPlan;

        // Build a CompiledDensity using `NativeDensityBuilder::gauss_transport` with
        // Q(phi, sigma) = B_phi^T B_phi + sigma^2 D and shift v = sigma * b_const.
        let t_len = 5usize;
        let plan = Arc::new(SparseGaussianPlan::tridiagonal(t_len).expect("tridiag plan"));
        let obs_prec = [0.5, 0.0, 1.2, 0.4, 0.9];
        let b_const = [0.2, -0.4, 0.7, -0.1, 0.3];

        // Slots: 0 = logit(phi_unit), 1 = log(sigma), 2..2+T = u[0..T].
        let mut b = NativeDensityBuilder::over_reals(2 + t_len);
        let phi = Expr::c(2.0) * Expr::slot(0).sigmoid() - Expr::c(1.0);
        let sigma = Expr::slot(1).exp();
        let sigma2 = sigma.clone() * sigma.clone();
        let phi2 = phi.clone() * phi.clone();

        let mut q_lower = Vec::with_capacity(plan.a_nnz());
        for col in 0..t_len {
            let base = if col == 0 || col + 1 == t_len {
                Expr::c(1.0)
            } else {
                Expr::c(1.0) + phi2.clone()
            };
            q_lower.push(base + sigma2.clone() * Expr::c(obs_prec[col]));
            if col + 1 < t_len {
                q_lower.push(-phi.clone());
            }
        }
        let v_exprs: Vec<Expr> = b_const
            .iter()
            .map(|&bi| sigma.clone() * Expr::c(bi))
            .collect();
        let u_exprs: Vec<Expr> = (0..t_len).map(|i| Expr::slot(2 + i)).collect();

        let (x_out, log_jac) = b
            .gauss_transport(Arc::clone(&plan), &q_lower, &v_exprs, &u_exprs)
            .expect("gauss_transport");
        let mut lp = log_jac;
        for (i, xi) in x_out.iter().enumerate() {
            lp = lp - Expr::c(0.5 + 0.1 * (i as f64)) * xi.clone().square();
        }
        b.add_log_density(&lp).expect("add log_density");
        let density = b.finish().expect("finish compiled density");

        let mut sc = DensityScratch::default();
        for &log_sig in &[-1.1_f64, -40.0_f64] {
            let mut pt = vec![1.6, log_sig, 0.3, -0.5, 0.2, -0.1, 0.4];
            let mut grad = vec![0.0; pt.len()];
            let val = density.log_density_grad(&pt, &mut grad, &mut sc);
            assert!(val.is_finite() && grad.iter().all(|g| g.is_finite()));

            let h = 5e-3;
            for j in 0..pt.len() {
                let x0 = pt[j];
                let mut eval_at = |xj: f64| -> f64 {
                    pt[j] = xj;
                    let v = density.log_density(&pt, &mut sc);
                    pt[j] = x0;
                    v
                };
                let mut fd4 = |s: f64| {
                    (eval_at(x0 - 2.0 * s) - 8.0 * eval_at(x0 - s) + 8.0 * eval_at(x0 + s)
                        - eval_at(x0 + 2.0 * s))
                        / (12.0 * s)
                };
                let fd = (16.0 * fd4(0.5 * h) - fd4(h)) / 15.0;
                assert!(
                    (grad[j] - fd).abs() < 1e-11 * (1.0 + fd.abs()),
                    "log_sig={log_sig} grad[{j}]: got={} fd={fd}",
                    grad[j]
                );
            }
        }
    }

    #[test]
    fn opt_flags_propagate_to_cond_branch_and_rk45_subprograms() {
        use crate::ProgramOptFlags;
        use crate::compiled_density::DensityScratch;

        let flags_on = ProgramOptFlags::default();
        let flags_off = ProgramOptFlags {
            hoist_inv_div: false,
            ..ProgramOptFlags::default()
        };

        // 1. Direct `compile_subprogram` propagation check.
        let sub_expr = [Expr::slot(0) / Expr::c(3.0)];
        let (sub_on, _) = compile_subprogram(1, &sub_expr, flags_on).expect("sub on");
        let (sub_off, _) = compile_subprogram(1, &sub_expr, flags_off).expect("sub off");
        assert!(sub_on.hoist_inv_div);
        assert!(!sub_off.hoist_inv_div);
        assert!(!sub_on.exact_eq(&sub_off));

        // 2. `NativeDensityBuilder::cond_branch` propagates `opt_flags` to `then_prog`/`else_prog`.
        let build_branch = |flags: ProgramOptFlags| {
            let mut b = NativeDensityBuilder::over_reals(2);
            b.set_opt_flags(flags);
            let out = b
                .cond_branch(
                    BranchCmp::Gt,
                    Expr::slot(0),
                    Expr::c(0.0),
                    &[Expr::slot(0), Expr::slot(1)],
                    &[Expr::slot(0) / Expr::c(3.0)],
                    &[Expr::slot(1) / Expr::c(5.0)],
                )
                .expect("cond_branch");
            b.add_log_density(&(-out[0].clone().square()))
                .expect("add lp");
            b.finish().expect("finish branch")
        };
        let br_on = build_branch(flags_on);
        let br_off = build_branch(flags_off);
        assert_ne!(
            br_on.structural_fingerprint(),
            br_off.structural_fingerprint(),
            "cond_branch must propagate hoist_inv_div=false into branch subprograms"
        );
        let mut sc = DensityScratch::default();
        let (v_on, v_off) = (
            br_on.log_density(&[1.5, -0.7], &mut sc),
            br_off.log_density(&[1.5, -0.7], &mut sc),
        );
        assert!((v_on - v_off).abs() < 1e-13);

        // 3. `NativeDensityBuilder::rk45` propagates `opt_flags` to the ODE RHS subprogram.
        let build_rk45 = |flags: ProgramOptFlags| {
            let mut b = NativeDensityBuilder::over_reals(2);
            b.set_opt_flags(flags);
            // Slots in RHS: 0 = t, 1 = z0, 2 = theta0. dy/dt = -(theta0 * y) / 3.0.
            let rhs = [-(Expr::slot(2) * Expr::slot(1)) / Expr::c(3.0)];
            let jac = [
                (0, 0, -Expr::slot(2) / Expr::c(3.0)),
                (0, 1, -Expr::slot(1) / Expr::c(3.0)),
            ];
            let sol = b
                .rk45(
                    0.0,
                    vec![0.5, 1.0],
                    1e-8,
                    1e-10,
                    1000,
                    &[Expr::slot(0)],
                    &[Expr::slot(1)],
                    &rhs,
                    &jac,
                )
                .expect("rk45");
            b.add_log_density(&(-sol[1].clone().square()))
                .expect("add lp");
            b.finish().expect("finish rk45")
        };
        let ode_on = build_rk45(flags_on);
        let ode_off = build_rk45(flags_off);
        assert_ne!(
            ode_on.structural_fingerprint(),
            ode_off.structural_fingerprint(),
            "rk45 must propagate hoist_inv_div=false into its RHS subprogram"
        );
        let (vo_on, vo_off) = (
            ode_on.log_density(&[1.0, 0.4], &mut sc),
            ode_off.log_density(&[1.0, 0.4], &mut sc),
        );
        assert!((vo_on - vo_off).abs() < 1e-12);
    }
}

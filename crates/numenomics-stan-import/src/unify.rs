//! Whole-program dimension unification and static specialization pass over the Stan AST.
//!
//! Runs before lowering so every declaration, expression, plate, and emitted `.num`
//! dimension uses the canonical unified dimensions from the start, without hardcoding
//! any model- or frontend-specific identifier names.

use crate::StanImportError;
use crate::ast::{
    StanBaseType, StanBinOp, StanDecl, StanExpr, StanIndex, StanNum, StanProgram, StanStmt,
    StanType, StanUnOp,
};
use crate::dims::{DimTable, LinearForm};
use crate::dists;
use crate::refusal::Refusal;
use numenomics_model::DistFamily;
use std::collections::BTreeMap;

type Res<T> = Result<T, StanImportError>;

#[derive(Debug, Clone, PartialEq, Eq)]
enum InnerShape {
    Scalar,
    Vector(LinearForm),
    RowVector(LinearForm),
    Matrix(LinearForm, LinearForm),
    /// `to_vector(matrix)` — flattened `[rows, cols]`.
    Flat(LinearForm, LinearForm),
}

impl InnerShape {
    fn dims(&self) -> Vec<LinearForm> {
        match self {
            Self::Scalar => Vec::new(),
            Self::Vector(d) | Self::RowVector(d) => vec![d.clone()],
            Self::Matrix(r, c) | Self::Flat(r, c) => vec![r.clone(), c.clone()],
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum DimShape {
    Known {
        array: Vec<LinearForm>,
        inner: InnerShape,
    },
    Unknown,
}

impl DimShape {
    const fn scalar() -> Self {
        Self::Known {
            array: Vec::new(),
            inner: InnerShape::Scalar,
        }
    }

    const fn vector(d: LinearForm) -> Self {
        Self::Known {
            array: Vec::new(),
            inner: InnerShape::Vector(d),
        }
    }

    const fn row_vector(d: LinearForm) -> Self {
        Self::Known {
            array: Vec::new(),
            inner: InnerShape::RowVector(d),
        }
    }

    const fn matrix(r: LinearForm, c: LinearForm) -> Self {
        Self::Known {
            array: Vec::new(),
            inner: InnerShape::Matrix(r, c),
        }
    }

    fn is_scalar(&self) -> bool {
        matches!(
            self,
            Self::Known {
                array,
                inner: InnerShape::Scalar,
            } if array.is_empty()
        )
    }

    fn is_flat(&self) -> bool {
        matches!(
            self,
            Self::Known {
                array,
                inner: InnerShape::Flat(..),
            } if array.is_empty()
        )
    }

    fn dims(&self) -> Option<Vec<LinearForm>> {
        let Self::Known { array, inner } = self else {
            return None;
        };
        let mut out = array.clone();
        out.extend(inner.dims());
        Some(out)
    }

    fn single_dim(&self) -> Option<LinearForm> {
        let dims = self.dims()?;
        match dims.as_slice() {
            [d] => Some(d.clone()),
            _ => None,
        }
    }

    fn remove_axis(&self, axis: usize) -> Self {
        let Self::Known { array, inner } = self else {
            return Self::Unknown;
        };
        if axis < array.len() {
            let mut next_array = array.clone();
            next_array.remove(axis);
            return Self::Known {
                array: next_array,
                inner: inner.clone(),
            };
        }
        let inner_axis = axis - array.len();
        let next_inner = match (inner, inner_axis) {
            (InnerShape::Vector(_) | InnerShape::RowVector(_), 0) => InnerShape::Scalar,
            (InnerShape::Matrix(_, c), 0) => InnerShape::RowVector(c.clone()),
            (InnerShape::Matrix(r, _), 1) => InnerShape::Vector(r.clone()),
            _ => return Self::Unknown,
        };
        Self::Known {
            array: array.clone(),
            inner: next_inner,
        }
    }

    fn replace_axis(&self, axis: usize, replacement: LinearForm) -> Self {
        let Self::Known { array, inner } = self else {
            return Self::Unknown;
        };
        if axis < array.len() {
            let mut next_array = array.clone();
            next_array[axis] = replacement;
            return Self::Known {
                array: next_array,
                inner: inner.clone(),
            };
        }
        let inner_axis = axis - array.len();
        let next_inner = match (inner, inner_axis) {
            (InnerShape::Vector(_), 0) => InnerShape::Vector(replacement),
            (InnerShape::RowVector(_), 0) => InnerShape::RowVector(replacement),
            (InnerShape::Matrix(_, c), 0) => InnerShape::Matrix(replacement, c.clone()),
            (InnerShape::Matrix(r, _), 1) => InnerShape::Matrix(r.clone(), replacement),
            _ => return Self::Unknown,
        };
        Self::Known {
            array: array.clone(),
            inner: next_inner,
        }
    }

    fn transpose(&self) -> Self {
        let Self::Known { array, inner } = self else {
            return Self::Unknown;
        };
        if !array.is_empty() {
            return Self::Unknown;
        }
        let next_inner = match inner {
            InnerShape::Vector(d) => InnerShape::RowVector(d.clone()),
            InnerShape::RowVector(d) => InnerShape::Vector(d.clone()),
            InnerShape::Matrix(r, c) => InnerShape::Matrix(c.clone(), r.clone()),
            InnerShape::Scalar | InnerShape::Flat(..) => return Self::Unknown,
        };
        Self::Known {
            array: Vec::new(),
            inner: next_inner,
        }
    }
}

struct Unifier<'a> {
    dims: &'a mut DimTable,
    env: BTreeMap<String, DimShape>,
    /// Active `for (var in 1:end)` loop variables mapped to their raw `end` linear form.
    loop_vars: BTreeMap<String, LinearForm>,
    in_transformed_data: bool,
    cond_depth: usize,
}

/// Runs whole-program dimension unification over `program`'s blocks (`data`,
/// `transformed data`, `parameters`, `transformed parameters`, `model`, and
/// `generated quantities`), committing unified equivalence classes and static
/// specializations into `dims`.
pub(crate) fn unify_program(program: &StanProgram, dims: &mut DimTable) -> Res<()> {
    let mut unifier = Unifier {
        dims,
        env: BTreeMap::new(),
        loop_vars: BTreeMap::new(),
        in_transformed_data: false,
        cond_depth: 0,
    };

    for decl in &program.data {
        let shape = unifier.shape_of_type(&decl.ty);
        unifier.env.insert(decl.name.clone(), shape);
    }

    unifier.in_transformed_data = true;
    unifier.stmts(&program.transformed_data)?;
    unifier.in_transformed_data = false;

    for decl in &program.parameters {
        let shape = unifier.shape_of_type(&decl.ty);
        unifier.env.insert(decl.name.clone(), shape);
    }

    unifier.stmts(&program.transformed_parameters)?;
    let pre_model_env = unifier.env.clone();
    unifier.stmts(&program.model)?;
    // Stan `model {}` locals are block-scoped and not visible in `generated quantities {}`.
    unifier.env = pre_model_env;
    unifier.stmts(&program.generated_quantities)?;

    dims.finalize_unifications();
    Ok(())
}

impl Unifier<'_> {
    fn shape_of_type(&self, ty: &StanType) -> DimShape {
        let mut array = Vec::with_capacity(ty.array_dims.len());
        for d in &ty.array_dims {
            let Some(f) = self.dims.raw_form_of(d) else {
                return DimShape::Unknown;
            };
            array.push(f);
        }
        let mut tdims = Vec::with_capacity(ty.type_dims.len());
        for d in &ty.type_dims {
            let Some(f) = self.dims.raw_form_of(d) else {
                return DimShape::Unknown;
            };
            tdims.push(f);
        }
        let inner = match (ty.base, tdims.as_slice()) {
            (StanBaseType::Int | StanBaseType::Real, []) => InnerShape::Scalar,
            (
                StanBaseType::Vector
                | StanBaseType::Simplex
                | StanBaseType::Ordered
                | StanBaseType::PositiveOrdered
                | StanBaseType::SumToZeroVector
                | StanBaseType::UnitVector,
                [d],
            ) => InnerShape::Vector(d.clone()),
            (StanBaseType::RowVector, [d]) => InnerShape::RowVector(d.clone()),
            (StanBaseType::Matrix | StanBaseType::CholeskyFactorCov, [r, c]) => {
                InnerShape::Matrix(r.clone(), c.clone())
            }
            (
                StanBaseType::CholeskyFactorCorr
                | StanBaseType::CovMatrix
                | StanBaseType::CorrMatrix
                | StanBaseType::CholeskyFactorCov,
                [d],
            ) => InnerShape::Matrix(d.clone(), d.clone()),
            _ => return DimShape::Unknown,
        };
        DimShape::Known { array, inner }
    }

    fn unify_pair(&mut self, lhs: &LinearForm, rhs: &LinearForm, line: usize) -> Res<()> {
        self.dims
            .unify_forms(lhs, rhs, true, line)
            .map_err(|r: Refusal| r.at(line))
    }

    fn unify_static_only(&mut self, lhs: &LinearForm, rhs: &LinearForm, line: usize) -> Res<()> {
        self.dims
            .unify_forms(lhs, rhs, false, line)
            .map_err(|r: Refusal| r.at(line))
    }

    fn unify_shapes(&mut self, a: &DimShape, b: &DimShape, line: usize) -> Res<()> {
        if a.is_flat() != b.is_flat() {
            return Ok(());
        }
        let (Some(ad), Some(bd)) = (a.dims(), b.dims()) else {
            return Ok(());
        };
        if ad.len() != bd.len() {
            return Ok(());
        }
        for (x, y) in ad.iter().zip(&bd) {
            self.unify_pair(x, y, line)?;
        }
        Ok(())
    }

    fn unify_elementwise(&mut self, a: &DimShape, b: &DimShape, line: usize) -> Res<DimShape> {
        if a.is_scalar() {
            return Ok(b.clone());
        }
        if b.is_scalar() {
            return Ok(a.clone());
        }
        self.unify_shapes(a, b, line)?;
        if matches!(a, DimShape::Known { .. }) {
            Ok(a.clone())
        } else {
            Ok(b.clone())
        }
    }

    fn stmts(&mut self, stmts: &[StanStmt]) -> Res<()> {
        for stmt in stmts {
            self.stmt(stmt)?;
        }
        Ok(())
    }

    fn scoped_stmts(&mut self, stmts: &[StanStmt]) -> Res<()> {
        let saved_env = self.env.clone();
        let res = self.stmts(stmts);
        self.env = saved_env;
        res
    }

    #[allow(clippy::too_many_lines)]
    fn stmt(&mut self, stmt: &StanStmt) -> Res<()> {
        match stmt {
            StanStmt::Decl(decl) => self.decl(decl),
            StanStmt::Assign {
                target,
                indices,
                value,
                line,
            } => {
                let target_shape = self.env.get(target).cloned().unwrap_or(DimShape::Unknown);
                let lhs_shape = self.apply_indices(None, target_shape, indices, *line)?;
                let rhs_shape = self.expr(value, *line)?;
                self.unify_shapes(&lhs_shape, &rhs_shape, *line)
            }
            StanStmt::VarPlusEq { name, expr, line } => {
                let rhs_shape = self.expr(expr, *line)?;
                let lhs_shape = self.env.get(name).cloned().unwrap_or(DimShape::Unknown);
                if !lhs_shape.is_scalar() && !rhs_shape.is_scalar() {
                    self.unify_shapes(&lhs_shape, &rhs_shape, *line)?;
                }
                Ok(())
            }
            StanStmt::IndexPlusEq {
                target,
                indices,
                value,
                line,
            } => {
                let target_shape = self.env.get(target).cloned().unwrap_or(DimShape::Unknown);
                let lhs_shape = self.apply_indices(None, target_shape, indices, *line)?;
                let rhs_shape = self.expr(value, *line)?;
                if !lhs_shape.is_scalar() && !rhs_shape.is_scalar() {
                    self.unify_shapes(&lhs_shape, &rhs_shape, *line)?;
                }
                Ok(())
            }
            StanStmt::Sample {
                target,
                dist,
                args,
                trunc,
                line,
            } => {
                let t_shape = self.expr(target, *line)?;
                let mut a_shapes = Vec::with_capacity(args.len());
                for arg in args {
                    a_shapes.push(self.expr(arg, *line)?);
                }
                self.unify_distribution(dist, &t_shape, &a_shapes, *line)?;
                if let Some(tr) = trunc {
                    if let Some(lo) = &tr.lower {
                        self.expr(lo, *line)?;
                    }
                    if let Some(hi) = &tr.upper {
                        self.expr(hi, *line)?;
                    }
                }
                Ok(())
            }
            StanStmt::TargetPlusEq { expr, line } | StanStmt::CheckGrainsize { expr, line } => {
                self.expr(expr, *line)?;
                Ok(())
            }
            StanStmt::For {
                var,
                start,
                end,
                body,
                line,
            } => self.for_stmt(var, start, end, body, *line),
            StanStmt::If {
                cond,
                then_body,
                else_body,
                line,
            } => {
                self.expr(cond, *line)?;
                match const_bool_expr(cond) {
                    Some(true) => self.scoped_stmts(then_body),
                    Some(false) => self.scoped_stmts(else_body),
                    None => {
                        self.cond_depth += 1;
                        let r1 = self.scoped_stmts(then_body);
                        let r2 = self.scoped_stmts(else_body);
                        self.cond_depth -= 1;
                        r1.and(r2)
                    }
                }
            }
            StanStmt::Return { .. } | StanStmt::Unsupported { .. } => Ok(()),
        }
    }

    fn decl(&mut self, decl: &StanDecl) -> Res<()> {
        let shape = self.shape_of_type(&decl.ty);
        if let Some(init) = &decl.init {
            let rhs_shape = self.expr(init, decl.line)?;
            self.unify_shapes(&shape, &rhs_shape, decl.line)?;
        }
        self.env.insert(decl.name.clone(), shape);
        Ok(())
    }

    fn for_stmt(
        &mut self,
        var: &str,
        start: &StanExpr,
        end: &StanExpr,
        body: &[StanStmt],
        line: usize,
    ) -> Res<()> {
        self.expr(start, line)?;
        self.expr(end, line)?;

        if let Some(start_val) = literal_int(start) {
            if start_val >= 2
                && self.in_transformed_data
                && self.cond_depth == 0
                && self.loop_vars.is_empty()
                && self.try_record_shifted_container_loop(var, start_val, end, body, line)?
            {
                let saved_env = self.env.clone();
                self.env.insert(var.to_owned(), DimShape::scalar());
                let res = self.stmts(body);
                self.env = saved_env;
                return res;
            }
            if start_val == 1
                && let Some(end_form) = self.dims.raw_form_of(end)
            {
                let saved_env = self.env.clone();
                let saved_loop = self.loop_vars.insert(var.to_owned(), end_form);
                self.env.insert(var.to_owned(), DimShape::scalar());
                let res = self.stmts(body);
                match saved_loop {
                    Some(prev) => {
                        self.loop_vars.insert(var.to_owned(), prev);
                    }
                    None => {
                        self.loop_vars.remove(var);
                    }
                }
                self.env = saved_env;
                return res;
            }
        }

        // General loop (e.g., `for (t in 2:T)` recurrence): still visit body for expressions.
        let saved_env = self.env.clone();
        self.env.insert(var.to_owned(), DimShape::scalar());
        let res = self.stmts(body);
        self.env = saved_env;
        res
    }

    /// Detects an unconditional `transformed data` shifted container-build loop
    /// (`for (i in c:K)` with `c >= 2`, writing `[..., i - (c - 1)]`) and records
    /// `D_target == K - (c - 1)` in `self.dims` for global consistency checking.
    fn try_record_shifted_container_loop(
        &mut self,
        var: &str,
        start_val: i64,
        end: &StanExpr,
        body: &[StanStmt],
        line: usize,
    ) -> Res<bool> {
        if body.is_empty() || start_val < 2 {
            return Ok(false);
        }
        let shift = start_val - 1;
        let Some(end_form) = self.dims.raw_form_of(end) else {
            return Ok(false);
        };
        let Some(expected_len_form) = end_form.add_scaled(&LinearForm::constant(shift), -1) else {
            return Ok(false);
        };
        let matches_shifted = |expr: &StanExpr| -> bool {
            matches!(
                strip_parens(expr),
                StanExpr::Binary {
                    op: StanBinOp::Sub,
                    lhs,
                    rhs,
                } if matches!(strip_parens(lhs), StanExpr::Ident(id) if id == var)
                    && literal_int(rhs) == Some(shift)
            )
        };
        let mut common_dim: Option<LinearForm> = None;
        for stmt in body {
            let StanStmt::Assign {
                target, indices, ..
            } = stmt
            else {
                return Ok(false);
            };
            let Some(dims) = self.env.get(target).and_then(DimShape::dims) else {
                return Ok(false);
            };
            if dims.len() != indices.len() || dims.is_empty() || dims.len() > 2 {
                return Ok(false);
            }
            let mut matched_axis = None;
            for (ax, idx) in indices.iter().enumerate() {
                match idx {
                    StanIndex::At(e) if matches_shifted(e) => {
                        if matched_axis.is_some() {
                            return Ok(false);
                        }
                        matched_axis = Some(ax);
                    }
                    StanIndex::All => {}
                    _ => return Ok(false),
                }
            }
            let Some(axis) = matched_axis else {
                return Ok(false);
            };
            let axis_dim = dims[axis].clone();
            if let Some(prev) = &common_dim {
                if *prev != axis_dim {
                    return Ok(false);
                }
            } else {
                common_dim = Some(axis_dim);
            }
        }
        let Some(target_dim) = common_dim else {
            return Ok(false);
        };
        if let Some(target_var) = target_dim.as_variable()
            && self.dims.is_data_int(target_var)
        {
            self.dims
                .record_affine_constraint(target_var, &expected_len_form, line)
                .map_err(|r| r.at(line))?;
            return Ok(true);
        }
        Ok(false)
    }

    fn is_simple_loop_dim(&self, form: &LinearForm) -> bool {
        form.as_constant().is_some() || form.as_variable().is_some_and(|v| self.dims.is_data_int(v))
    }

    fn apply_indices(
        &mut self,
        base_expr: Option<&StanExpr>,
        base: DimShape,
        indices: &[StanIndex],
        line: usize,
    ) -> Res<DimShape> {
        // Count how many positions in `indices` use each active loop variable so diagonal /
        // multi-axis indexing like `A[n, n]` on a non-square `matrix[N, M]` never falsely
        // unifies `N == M`.
        let mut loop_var_counts: BTreeMap<&str, usize> = BTreeMap::new();
        for index in indices {
            if let StanIndex::At(idx_expr) = index
                && let StanExpr::Ident(v) = strip_parens(idx_expr)
                && self.loop_vars.contains_key(v)
            {
                *loop_var_counts.entry(v.as_str()).or_insert(0) += 1;
            }
        }
        let mut cur = base;
        let mut axis = 0;
        for index in indices {
            match index {
                StanIndex::All => {
                    axis += 1;
                }
                StanIndex::Range { start, end } => {
                    if let Some(s) = start {
                        self.expr(s, line)?;
                    }
                    if let Some(e) = end {
                        self.expr(e, line)?;
                    }
                    let orig_dim = cur.dims().and_then(|d| d.get(axis).cloned());
                    let lo_form = match start {
                        None => Some(LinearForm::constant(1)),
                        Some(s) => self.dims.raw_form_of(s),
                    };
                    let hi_form = match end {
                        None => orig_dim,
                        Some(e) => self.dims.raw_form_of(e),
                    };
                    if let (Some(lo), Some(hi)) = (lo_form, hi_form)
                        && let Some(len) = hi
                            .add_scaled(&lo, -1)
                            .and_then(|d| d.add_scaled(&LinearForm::constant(1), 1))
                    {
                        cur = cur.replace_axis(axis, len);
                    } else {
                        cur = DimShape::Unknown;
                    }
                    axis += 1;
                }
                StanIndex::At(idx_expr) => {
                    let idx_shape = self.expr(idx_expr, line)?;
                    // Only unify a `for (v in 1:D1)` loop variable with a container axis `D2`
                    // when `v` indexes at most one axis of the container (excluding `A[n, n]`
                    // and chained `A[n][n]`) and both `D1` and `D2` are simple data dims or
                    // static literals (excluding valid partial-range indexing like `array[N + 1]`
                    // inside `for (n in 1:N)`).
                    if let StanExpr::Ident(v) = strip_parens(idx_expr)
                        && loop_var_counts.get(v.as_str()) == Some(&1)
                        && !base_expr.is_some_and(|b| expr_already_indexes_with(b, v))
                        && let Some(loop_dim) = self.loop_vars.get(v).cloned()
                        && let Some(axis_dim) = cur.dims().and_then(|d| d.get(axis).cloned())
                        && self.is_simple_loop_dim(&loop_dim)
                        && self.is_simple_loop_dim(&axis_dim)
                    {
                        self.unify_pair(&loop_dim, &axis_dim, line)?;
                    }
                    if idx_shape.is_scalar() {
                        cur = cur.remove_axis(axis);
                    } else if let Some(idx_dim) = idx_shape.single_dim() {
                        cur = cur.replace_axis(axis, idx_dim);
                        axis += 1;
                    } else {
                        cur = DimShape::Unknown;
                    }
                }
            }
        }
        Ok(cur)
    }

    #[allow(clippy::too_many_lines)]
    fn expr(&mut self, expr: &StanExpr, line: usize) -> Res<DimShape> {
        match expr {
            StanExpr::Num(_) => Ok(DimShape::scalar()),
            StanExpr::Paren(inner) | StanExpr::Unary { expr: inner, .. } => self.expr(inner, line),
            StanExpr::Ident(name) => Ok(self.env.get(name).cloned().unwrap_or(DimShape::Unknown)),
            StanExpr::Transpose(inner) => Ok(self.expr(inner, line)?.transpose()),
            StanExpr::Ternary {
                cond,
                then,
                otherwise,
            } => {
                self.expr(cond, line)?;
                let t = self.expr(then, line)?;
                let e = self.expr(otherwise, line)?;
                self.unify_elementwise(&t, &e, line)
            }
            StanExpr::Binary { op, lhs, rhs } => {
                let l = self.expr(lhs, line)?;
                let r = self.expr(rhs, line)?;
                if *op == StanBinOp::Mul {
                    return self.mul_shapes(&l, &r, line);
                }
                self.unify_elementwise(&l, &r, line)
            }
            StanExpr::Index { base, indices } => {
                let base_shape = self.expr(base, line)?;
                self.apply_indices(Some(base), base_shape, indices, line)
            }
            StanExpr::Literal {
                elements,
                bracketed,
            } => {
                if elements.is_empty() {
                    return Ok(DimShape::Unknown);
                }
                let mut elem_shapes = Vec::with_capacity(elements.len());
                for elem in elements {
                    elem_shapes.push(self.expr(elem, line)?);
                }
                let first = elem_shapes[0].clone();
                for other in &elem_shapes[1..] {
                    self.unify_shapes(&first, other, line)?;
                }
                let Ok(len_i64) = i64::try_from(elements.len()) else {
                    return Ok(DimShape::Unknown);
                };
                let len = LinearForm::constant(len_i64);
                if *bracketed {
                    match first {
                        DimShape::Known {
                            array,
                            inner: InnerShape::Scalar,
                        } if array.is_empty() => Ok(DimShape::row_vector(len)),
                        DimShape::Known {
                            array,
                            inner: InnerShape::RowVector(cols),
                        } if array.is_empty() => Ok(DimShape::matrix(len, cols)),
                        _ => Ok(DimShape::Unknown),
                    }
                } else {
                    match first {
                        DimShape::Known { mut array, inner } => {
                            array.insert(0, len);
                            Ok(DimShape::Known { array, inner })
                        }
                        DimShape::Unknown => Ok(DimShape::Unknown),
                    }
                }
            }
            StanExpr::Call { name, args } => self.call_expr(name, args, line),
            StanExpr::DistCall { name, value, args } => {
                let val_shape = self.expr(value, line)?;
                let mut arg_shapes = Vec::with_capacity(args.len());
                for arg in args {
                    arg_shapes.push(self.expr(arg, line)?);
                }
                let base = strip_dist_suffix(name);
                self.unify_distribution(base, &val_shape, &arg_shapes, line)?;
                Ok(DimShape::scalar())
            }
        }
    }

    fn mul_shapes(&mut self, lhs: &DimShape, rhs: &DimShape, line: usize) -> Res<DimShape> {
        if lhs.is_scalar() {
            return Ok(rhs.clone());
        }
        if rhs.is_scalar() {
            return Ok(lhs.clone());
        }
        let (
            DimShape::Known {
                array: la,
                inner: li,
            },
            DimShape::Known {
                array: ra,
                inner: ri,
            },
        ) = (lhs, rhs)
        else {
            return Ok(DimShape::Unknown);
        };
        if !la.is_empty() || !ra.is_empty() {
            return Ok(DimShape::Unknown);
        }
        match (li, ri) {
            (InnerShape::Matrix(r, k1), InnerShape::Matrix(k2, c)) => {
                self.unify_pair(k1, k2, line)?;
                Ok(DimShape::matrix(r.clone(), c.clone()))
            }
            (InnerShape::Matrix(r, k1), InnerShape::Vector(k2)) => {
                self.unify_pair(k1, k2, line)?;
                Ok(DimShape::vector(r.clone()))
            }
            (InnerShape::RowVector(k1), InnerShape::Matrix(k2, c)) => {
                self.unify_pair(k1, k2, line)?;
                Ok(DimShape::row_vector(c.clone()))
            }
            (InnerShape::RowVector(k1), InnerShape::Vector(k2)) => {
                self.unify_pair(k1, k2, line)?;
                Ok(DimShape::scalar())
            }
            (InnerShape::Vector(r), InnerShape::RowVector(c)) => {
                Ok(DimShape::matrix(r.clone(), c.clone()))
            }
            _ => Ok(DimShape::Unknown),
        }
    }

    #[allow(clippy::too_many_lines)]
    fn call_expr(&mut self, name: &str, args: &[StanExpr], line: usize) -> Res<DimShape> {
        let mut shapes = Vec::with_capacity(args.len());
        for arg in args {
            shapes.push(self.expr(arg, line)?);
        }
        match name {
            "transpose" if shapes.len() == 1 => Ok(shapes[0].transpose()),
            "rep_vector" if args.len() == 2 => Ok(self
                .dims
                .raw_form_of(&args[1])
                .map_or(DimShape::Unknown, DimShape::vector)),
            "rep_row_vector" if args.len() == 2 => Ok(self
                .dims
                .raw_form_of(&args[1])
                .map_or(DimShape::Unknown, DimShape::row_vector)),
            "rep_matrix" if args.len() == 3 => {
                match (
                    self.dims.raw_form_of(&args[1]),
                    self.dims.raw_form_of(&args[2]),
                ) {
                    (Some(r), Some(c)) => Ok(DimShape::matrix(r, c)),
                    _ => Ok(DimShape::Unknown),
                }
            }
            "rep_array" if args.len() >= 2 => {
                let mut dims = Vec::with_capacity(args.len() - 1);
                for a in &args[1..] {
                    let Some(f) = self.dims.raw_form_of(a) else {
                        return Ok(DimShape::Unknown);
                    };
                    dims.push(f);
                }
                match &shapes[0] {
                    DimShape::Known { array, inner } => {
                        dims.extend(array.iter().cloned());
                        Ok(DimShape::Known {
                            array: dims,
                            inner: inner.clone(),
                        })
                    }
                    DimShape::Unknown => Ok(DimShape::Unknown),
                }
            }
            "zeros_vector" | "ones_vector" if args.len() == 1 => Ok(self
                .dims
                .raw_form_of(&args[0])
                .map_or(DimShape::Unknown, DimShape::vector)),
            "linspaced_vector" if args.len() == 3 => Ok(self
                .dims
                .raw_form_of(&args[0])
                .map_or(DimShape::Unknown, DimShape::vector)),
            "zeros_row_vector" | "ones_row_vector" if args.len() == 1 => Ok(self
                .dims
                .raw_form_of(&args[0])
                .map_or(DimShape::Unknown, DimShape::row_vector)),
            "diag_matrix" if shapes.len() == 1 => Ok(shapes[0]
                .single_dim()
                .map_or(DimShape::Unknown, |d| DimShape::matrix(d.clone(), d))),
            "diag_pre_multiply" if shapes.len() == 2 => {
                if let (
                    Some(v_dim),
                    DimShape::Known {
                        array,
                        inner: InnerShape::Matrix(r, c),
                    },
                ) = (shapes[0].single_dim(), &shapes[1])
                    && array.is_empty()
                {
                    self.unify_pair(&v_dim, r, line)?;
                    return Ok(DimShape::matrix(r.clone(), c.clone()));
                }
                Ok(DimShape::Unknown)
            }
            "diag_post_multiply" if shapes.len() == 2 => {
                if let (
                    DimShape::Known {
                        array,
                        inner: InnerShape::Matrix(r, c),
                    },
                    Some(v_dim),
                ) = (&shapes[0], shapes[1].single_dim())
                    && array.is_empty()
                {
                    self.unify_pair(c, &v_dim, line)?;
                    return Ok(DimShape::matrix(r.clone(), c.clone()));
                }
                Ok(DimShape::Unknown)
            }
            "add_diag" if shapes.len() == 2 => {
                if let DimShape::Known {
                    array,
                    inner: InnerShape::Matrix(r, c),
                } = &shapes[0]
                    && array.is_empty()
                {
                    self.unify_pair(r, c, line)?;
                    if let Some(v_dim) = shapes[1].single_dim() {
                        self.unify_pair(r, &v_dim, line)?;
                    }
                    return Ok(DimShape::matrix(r.clone(), c.clone()));
                }
                Ok(DimShape::Unknown)
            }
            "dot_product" if shapes.len() == 2 => {
                if let (Some(a), Some(b)) = (shapes[0].single_dim(), shapes[1].single_dim()) {
                    self.unify_pair(&a, &b, line)?;
                }
                Ok(DimShape::scalar())
            }
            "columns_dot_product" if shapes.len() == 2 => {
                self.unify_shapes(&shapes[0], &shapes[1], line)?;
                if let DimShape::Known {
                    array,
                    inner: InnerShape::Matrix(_, c),
                } = &shapes[0]
                    && array.is_empty()
                {
                    return Ok(DimShape::row_vector(c.clone()));
                }
                Ok(DimShape::Unknown)
            }
            "rows_dot_product" if shapes.len() == 2 => {
                self.unify_shapes(&shapes[0], &shapes[1], line)?;
                if let DimShape::Known {
                    array,
                    inner: InnerShape::Matrix(r, _),
                } = &shapes[0]
                    && array.is_empty()
                {
                    return Ok(DimShape::vector(r.clone()));
                }
                Ok(DimShape::Unknown)
            }
            "quad_form" if shapes.len() == 2 => {
                if let DimShape::Known {
                    array,
                    inner: InnerShape::Matrix(r, c),
                } = &shapes[0]
                    && array.is_empty()
                {
                    self.unify_pair(r, c, line)?;
                    match &shapes[1] {
                        DimShape::Known {
                            array: ba,
                            inner: InnerShape::Vector(k),
                        } if ba.is_empty() => {
                            self.unify_pair(r, k, line)?;
                            return Ok(DimShape::scalar());
                        }
                        DimShape::Known {
                            array: ba,
                            inner: InnerShape::Matrix(k, m),
                        } if ba.is_empty() => {
                            self.unify_pair(r, k, line)?;
                            return Ok(DimShape::matrix(m.clone(), m.clone()));
                        }
                        _ => {}
                    }
                }
                Ok(DimShape::Unknown)
            }
            "quad_form_diag" if shapes.len() == 2 => {
                if let (
                    DimShape::Known {
                        array,
                        inner: InnerShape::Matrix(r, c),
                    },
                    Some(v_dim),
                ) = (&shapes[0], shapes[1].single_dim())
                    && array.is_empty()
                {
                    self.unify_pair(r, c, line)?;
                    self.unify_pair(r, &v_dim, line)?;
                    return Ok(DimShape::matrix(r.clone(), c.clone()));
                }
                Ok(DimShape::Unknown)
            }
            "mdivide_left_tri_low" if shapes.len() == 2 => {
                if let DimShape::Known {
                    array,
                    inner: InnerShape::Matrix(r, c),
                } = &shapes[0]
                    && array.is_empty()
                {
                    self.unify_pair(r, c, line)?;
                    if let Some(b_dims) = shapes[1].dims()
                        && let Some(b0) = b_dims.first()
                    {
                        self.unify_pair(r, b0, line)?;
                    }
                    return Ok(shapes[1].clone());
                }
                Ok(DimShape::Unknown)
            }
            "cholesky_decompose"
            | "inverse"
            | "inverse_spd"
            | "multiply_lower_tri_self_transpose"
            | "tcrossprod"
            | "crossprod"
                if shapes.len() == 1 =>
            {
                if let DimShape::Known {
                    array,
                    inner: InnerShape::Matrix(r, c),
                } = &shapes[0]
                    && array.is_empty()
                {
                    return Ok(match name {
                        "tcrossprod" => DimShape::matrix(r.clone(), r.clone()),
                        "crossprod" => DimShape::matrix(c.clone(), c.clone()),
                        _ => {
                            self.unify_pair(r, c, line)?;
                            DimShape::matrix(r.clone(), c.clone())
                        }
                    });
                }
                Ok(DimShape::Unknown)
            }
            "qr_thin_Q" if shapes.len() == 1 => Ok(shapes[0].clone()),
            "qr_thin_R" if shapes.len() == 1 => {
                if let DimShape::Known {
                    array,
                    inner: InnerShape::Matrix(_, c),
                } = &shapes[0]
                    && array.is_empty()
                {
                    return Ok(DimShape::matrix(c.clone(), c.clone()));
                }
                Ok(DimShape::Unknown)
            }
            "to_vector" if shapes.len() == 1 => match &shapes[0] {
                DimShape::Known {
                    array,
                    inner: InnerShape::Matrix(r, c),
                } if array.is_empty() => Ok(DimShape::Known {
                    array: Vec::new(),
                    inner: InnerShape::Flat(r.clone(), c.clone()),
                }),
                other => Ok(other
                    .single_dim()
                    .map_or(DimShape::Unknown, DimShape::vector)),
            },
            "to_row_vector" if shapes.len() == 1 => Ok(shapes[0]
                .single_dim()
                .map_or(DimShape::Unknown, DimShape::row_vector)),
            "to_array_1d" if shapes.len() == 1 => {
                Ok(shapes[0]
                    .single_dim()
                    .map_or(DimShape::Unknown, |d| DimShape::Known {
                        array: vec![d],
                        inner: InnerShape::Scalar,
                    }))
            }
            "diagonal" if shapes.len() == 1 => {
                if let DimShape::Known {
                    array,
                    inner: InnerShape::Matrix(r, c),
                } = &shapes[0]
                    && array.is_empty()
                    && let (Some(nr), Some(nc)) = (self.dims.normalize(r), self.dims.normalize(c))
                    && nr == nc
                {
                    return Ok(DimShape::vector(r.clone()));
                }
                Ok(DimShape::Unknown)
            }
            "gp_exp_quad_cov" | "gp_matern32_cov" | "gp_matern52_cov" | "gp_exponential_cov"
            | "gp_periodic_cov" => {
                if let Some(d0) = shapes.first().and_then(|s| s.dims()?.into_iter().next()) {
                    // 2-input cross-covariance `(x1, x2, sigma, length_scale[, period])` vs 1-input `(x, sigma, ...)`.
                    let second_is_container = shapes.get(1).is_some_and(|s| !s.is_scalar());
                    if second_is_container
                        && let Some(d1) = shapes[1].dims().and_then(|v| v.into_iter().next())
                    {
                        return Ok(DimShape::matrix(d0, d1));
                    }
                    return Ok(DimShape::matrix(d0.clone(), d0));
                }
                Ok(DimShape::Unknown)
            }
            "sum" | "prod" | "mean" | "sd" | "variance" | "min" | "max" | "dot_self" | "rows"
            | "cols" | "num_elements" | "size" | "dims" => Ok(DimShape::scalar()),
            "log_sum_exp" => {
                if shapes.len() == 2 {
                    self.unify_elementwise(&shapes[0], &shapes[1], line)
                } else {
                    Ok(DimShape::scalar())
                }
            }
            "fmin" | "fmax" | "pow" | "hypot" | "log_diff_exp" | "lmultiply" | "fdim"
                if shapes.len() == 2 =>
            {
                self.unify_elementwise(&shapes[0], &shapes[1], line)
            }
            "softmax"
            | "log_softmax"
            | "cumulative_sum"
            | "reverse"
            | "sort_asc"
            | "sort_desc"
            | "exp"
            | "log"
            | "log1p"
            | "expm1"
            | "sqrt"
            | "square"
            | "inv"
            | "inv_sqrt"
            | "fabs"
            | "abs"
            | "sin"
            | "cos"
            | "tan"
            | "tanh"
            | "sinh"
            | "cosh"
            | "asin"
            | "acos"
            | "atan"
            | "inv_logit"
            | "logit"
            | "log_inv_logit"
            | "log1m_inv_logit"
            | "log1m"
            | "log1p_exp"
            | "log1m_exp"
            | "Phi"
            | "Phi_approx"
            | "inv_Phi"
            | "erf"
            | "erfc"
            | "lgamma"
            | "tgamma"
            | "digamma"
            | "floor"
            | "ceil"
            | "round"
            | "cbrt"
            | "cloglog"
            | "inv_cloglog"
            | "step"
            | "modified_bessel_first_kind"
                if shapes.len() == 1 =>
            {
                Ok(shapes[0].clone())
            }
            _ => Ok(DimShape::Unknown),
        }
    }

    fn unify_distribution(
        &mut self,
        dist: &str,
        target: &DimShape,
        args: &[DimShape],
        line: usize,
    ) -> Res<()> {
        if dists::glm_base(dist).is_some() {
            // `*_glm(y | X, alpha, beta[, scale])`
            let y_dim = target.single_dim();
            let x_dims = args.first().and_then(DimShape::dims);
            let alpha_dim = args.get(1).and_then(DimShape::single_dim);
            let beta_dim = args.get(2).and_then(DimShape::single_dim);
            let scale_dim = args.get(3).and_then(DimShape::single_dim);
            if let Some([xr, xc]) = x_dims.as_deref() {
                if let Some(yd) = &y_dim {
                    self.unify_pair(yd, xr, line)?;
                }
                if let Some(ad) = &alpha_dim {
                    self.unify_pair(xr, ad, line)?;
                }
                if let Some(bd) = &beta_dim {
                    self.unify_pair(xc, bd, line)?;
                }
                if let Some(sd) = &scale_dim {
                    self.unify_pair(xr, sd, line)?;
                }
            }
            return Ok(());
        }
        let Some(family) = dists::family(dist) else {
            return Ok(());
        };
        if let DimShape::Known {
            array,
            inner: InnerShape::Flat(tr, tc),
        } = target
            && array.is_empty()
        {
            for arg in args {
                if let DimShape::Known {
                    array: aa,
                    inner: InnerShape::Flat(ar, ac),
                } = arg
                    && aa.is_empty()
                {
                    self.unify_pair(tr, ar, line)?;
                    self.unify_pair(tc, ac, line)?;
                }
            }
            return Ok(());
        }
        let Some(t_dims) = target.dims() else {
            return Ok(());
        };
        let event_rank = family.event_rank();
        let Some(batch) = t_dims.len().checked_sub(event_rank) else {
            return Ok(());
        };
        let batch_dims = &t_dims[..batch];
        let event_dims = &t_dims[batch..];

        for (idx, arg) in args.iter().enumerate() {
            let ar = dists::arg_rank(family, idx);
            let Some(a_dims) = arg.dims() else {
                continue;
            };
            if a_dims.len() == ar + batch {
                for (bd, ad) in batch_dims.iter().zip(&a_dims[..batch]) {
                    self.unify_pair(bd, ad, line)?;
                }
                self.unify_event_dims(family, event_dims, &a_dims[batch..], line)?;
            } else if a_dims.len() == ar {
                self.unify_event_dims(family, event_dims, &a_dims, line)?;
            }
        }
        Ok(())
    }

    fn unify_event_dims(
        &mut self,
        family: DistFamily,
        event_dims: &[LinearForm],
        arg_event_dims: &[LinearForm],
        line: usize,
    ) -> Res<()> {
        if event_dims.is_empty() || arg_event_dims.is_empty() {
            return Ok(());
        }
        match family {
            DistFamily::MvNormal
            | DistFamily::MvNormalChol
            | DistFamily::MvNormalPrec
            | DistFamily::MvStudentT
            | DistFamily::MvStudentTChol
            | DistFamily::Dirichlet
            | DistFamily::DirichletMultinomial
            | DistFamily::Multinomial
            | DistFamily::MultinomialLogit => {
                let d = &event_dims[0];
                for ad in arg_event_dims {
                    self.unify_static_only(d, ad, line)?;
                }
            }
            _ => {}
        }
        Ok(())
    }
}

fn strip_parens(mut expr: &StanExpr) -> &StanExpr {
    while let StanExpr::Paren(inner) = expr {
        expr = inner;
    }
    expr
}

fn expr_already_indexes_with(expr: &StanExpr, loop_var: &str) -> bool {
    match strip_parens(expr) {
        StanExpr::Index { base, indices } => indices.iter().any(|idx| {
            matches!(
                idx,
                StanIndex::At(e) if matches!(strip_parens(e), StanExpr::Ident(id) if id == loop_var)
            )
        }) || expr_already_indexes_with(base, loop_var),
        _ => false,
    }
}

fn literal_int(expr: &StanExpr) -> Option<i64> {
    match strip_parens(expr) {
        StanExpr::Num(StanNum::Int(n)) => Some(*n),
        StanExpr::Unary {
            op: StanUnOp::Neg,
            expr: inner,
        } => literal_int(inner)?.checked_neg(),
        _ => None,
    }
}

fn const_bool_expr(expr: &StanExpr) -> Option<bool> {
    match strip_parens(expr) {
        StanExpr::Num(StanNum::Int(n)) => Some(*n != 0),
        StanExpr::Unary {
            op: StanUnOp::Not,
            expr: inner,
        } => Some(!const_bool_expr(inner)?),
        _ => None,
    }
}

fn strip_dist_suffix(name: &str) -> &str {
    for suffix in [
        "_lpdf", "_lpmf", "_lupdf", "_lupmf", "_lccdf", "_lcdf", "_cdf",
    ] {
        if let Some(base) = name.strip_suffix(suffix) {
            return base;
        }
    }
    name
}

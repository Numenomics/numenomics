//! Scoped translation of Stan expressions into typed [`Expr`]s.

use crate::StanImportError;
use crate::ast::{
    StanBaseType, StanBinOp, StanDecl, StanExpr, StanFnDef, StanFnParam, StanIndex, StanNum,
    StanType, StanUnOp,
};
use crate::brms_helpers::{
    CountKernelKind, GpHelperSpec, VerifiedHelper, ZeroInflatedHurdleSpec, ZeroModelKind,
    ZeroProbLink,
};
use crate::dims::DimTable;
use crate::expr::{
    BinOp, DataPartition, Dim, Expr, Node, Scalar, Shape, Tri, Ty, UserAlgebraNode, UserOdeNode,
};
use crate::functions::{self, SKIPS_NAN};
use crate::range::Need;
use crate::refusal::{Refusal, refuse};
use std::collections::{BTreeMap, BTreeSet};

type Res<T> = Result<T, StanImportError>;

/// Resolved user-defined density function from `functions {}`.
#[derive(Debug, Clone)]
pub(crate) enum UserDensityFn {
    /// Pure straight-line `_lpdf` / `_lpmf` function eligible for general inlining.
    Pure(StanFnDef),
    /// Structurally-verified canonical `brms` `zero_inflated_*` / `hurdle_*` `_lpmf`.
    ZeroInflatedOrHurdle(ZeroInflatedHurdleSpec),
}

/// What a Stan name stands for at the current point of the program.
#[derive(Debug, Clone)]
pub(crate) enum Name {
    Value(Expr),
    /// Declared without a value, at this loop depth.
    Declared {
        ty: Ty,
        depth: usize,
        decl: Box<StanDecl>,
    },
    /// Initial element or slice at `t = 1` assigned before a `for (t in 2:T)` recurrence loop.
    RecurrenceInit {
        ty: Ty,
        decl: Box<StanDecl>,
        init: Expr,
        /// Which axis of `ty` is the recurrence time axis (`0` for 1D `x[t]` or 2D `x[t, k]`, `1` for 2D `x[c, t]`).
        time_axis: usize,
    },
    /// Partial static-channel initialization at `t = 1` (`state[1, 1] = ...; state[1, 2] = ...;`)
    /// before a 2D `for (t in 2:T)` recurrence loop.
    RecurrenceInitPartial {
        ty: Ty,
        decl: Box<StanDecl>,
        time_axis: usize,
        static_len: usize,
        elems: Vec<Option<Expr>>,
    },
    /// Element-by-element construction of a static-sized last axis (`xi[i, 1] = ...; xi[i, 2] = ...;`).
    StaticBuild {
        ty: Ty,
        depth: usize,
        decl: Box<StanDecl>,
        static_len: usize,
        loop_vars: Option<Vec<crate::expr::Plate>>,
        elems: Vec<Option<Expr>>,
    },
    /// `real lprior = 0;` followed only by `lprior += ...`.
    Accumulator,
    /// `int N_k = 0;` awaiting population by a `transformed data` index-partitioning loop.
    PartitionCounterPending,
    /// Populated counter `N_k` from a `transformed data` index-partitioning loop.
    PartitionCounter,
    /// Populated 1D index array `J_k` from a `transformed data` index-partitioning loop.
    PartitionArray {
        partition: DataPartition,
        counter: String,
    },
    /// `matrix[N, L] Err = rep_matrix(0, N, L);` awaiting a lagged-residual AR/ARMA loop.
    LaggedErrInit {
        ty: Ty,
        decl: Box<StanDecl>,
        rows_dim: Dim,
        cols_dim: Dim,
    },
    /// Its definition has no `.num` form; reading it reports why.
    Refused(StanImportError),
}

/// Active lagged residual matrix `Err[n, ...]` carry while translating an AR/ARMA loop step.
#[derive(Debug, Clone)]
pub(crate) struct LaggedErrCarry {
    pub(crate) var: String,
    pub(crate) time_var: String,
    pub(crate) carry_expr: Expr,
    pub(crate) carry_dim: Dim,
}

/// Active recurrence carry binding while translating a 1D or 2D recurrence step.
#[derive(Debug, Clone)]
pub(crate) struct RecurrenceCarry {
    pub(crate) var: String,
    pub(crate) time_var: String,
    /// `None` for 1D scalar recurrence; `Some(axis)` (`0` or `1`) for 2D recurrence.
    pub(crate) time_axis: Option<usize>,
    /// For outer-plate inner-time (`for (c in 1:C) { ... for (t in 2:T) ... }`),
    /// restricts reads of `var` strictly to the same plate variable `c`.
    pub(crate) required_plate_var: Option<String>,
    pub(crate) carry_expr: Expr,
}

pub(crate) struct Translator {
    pub(crate) names: BTreeMap<String, Name>,
    pub(crate) dims: DimTable,
    /// Names from the `functions` block.
    pub(crate) functions: BTreeSet<String>,
    /// Names with multiple definitions in `functions {}` (overloaded; always refused).
    pub(crate) overloaded_functions: BTreeSet<String>,
    /// Pure straight-line user-defined functions eligible for ODE RHS / inlining.
    pub(crate) pure_functions: BTreeMap<String, StanFnDef>,
    /// Structurally-verified canonical `brms` helpers (`zero_inflated_*`, `hurdle_*`, `gp_*`, `mo`).
    pub(crate) verified_helpers: BTreeMap<String, VerifiedHelper>,
    /// Non-fatal translation warnings emitted during expression translation.
    pub(crate) warnings: Vec<String>,
    /// Current pure function inline recursion depth.
    pub(crate) inline_depth: usize,
    /// Active call stack of user-defined functions currently being inlined (cycle detection).
    pub(crate) active_inlines: Vec<String>,
    /// Names whose value was used.
    pub(crate) reads: BTreeSet<String>,
    /// What the expression being translated has to satisfy.
    pub(crate) need: Need,
    /// Active recurrence carry while translating a 1D or 2D recurrence step.
    pub(crate) recurrence_carry: Option<RecurrenceCarry>,
    /// Active lagged residual matrix `Err[n, ...]` carry while translating an AR/ARMA step.
    pub(crate) lagged_err_carry: Option<LaggedErrCarry>,
    /// Active loop-local element override (e.g. `mu[n]` -> `mu_pre_n` inside an AR/ARMA step).
    pub(crate) lagged_step_elem: Option<(String, String, Expr)>,
    /// Sibling recurrence targets already finished inside the same outer `for (c in 1:C)` loop:
    /// maps `var_name -> (plate_var, time_axis)`. Reading a sibling target is only sound at the
    /// exact same plate index `plate_var`.
    pub(crate) outer_plate_siblings: BTreeMap<String, (String, usize)>,
    /// Active loop-local element values `h[t]` for earlier non-recursive helpers in a 1D recurrence.
    pub(crate) recurrence_step_helpers: BTreeMap<String, (String, Expr)>,
    /// Counter for synthetic slice comprehension plate variables (`s_0`, `s_1`, ...).
    pub(crate) slice_counter: usize,
    /// Whether we are currently translating inside Stan's `generated quantities` block.
    pub(crate) in_generated_quantities: bool,
    /// Top-level `generated quantities` variables whose definitions invoke `*_rng`, so later
    /// `emit` expressions fail closed instead of silently drawing independent uncoupled variates.
    pub(crate) rng_gq_vars: BTreeSet<String>,
    /// Loop-local `generated quantities` variables whose definitions invoke `*_rng`.
    /// Each may be substituted at most once; a second read fails closed instead of silently
    /// drawing two independent realizations.
    pub(crate) rng_local_vars: BTreeSet<String>,
    /// Loop-local `generated quantities` RNG variables already substituted once.
    pub(crate) rng_local_consumed: BTreeSet<String>,
}

impl Translator {
    pub(crate) fn expr(&mut self, expr: &StanExpr, line: usize) -> Res<Expr> {
        Ok(self.value(expr, line)?.into_number())
    }

    /// Like `expr`, but a comparison stays a truth value.
    pub(crate) fn condition(&mut self, expr: &StanExpr, line: usize) -> Res<Expr> {
        let cond = self.value(expr, line)?;
        if !cond.ty.is_scalar() {
            return refuse("container as a condition", "Stan conditions are scalars")
                .map_err(|r| r.at(line));
        }
        Ok(cond.into_bool())
    }

    /// Translates what Stan evaluates only for some values of `cond`.
    fn guarded_by<T>(
        &mut self,
        cond: &Expr,
        translate: impl FnOnce(&mut Self) -> Res<T>,
    ) -> Res<T> {
        let outer = self.need;
        if cond.depends_on_param() {
            self.need = Need::Always;
        }
        let result = translate(self);
        self.need = outer;
        result
    }

    /// Stan rejects an index out of bounds. `.num` does too, unless reading the
    /// element removes the index: `rep_vector(x, 3)[i]` is `x`.
    fn check_bounds(&self, base: &Expr, idx: &Expr) -> Result<(), Refusal> {
        if idx.depends_on_param() {
            return refuse(
                "index that depends on parameters",
                "`.num` has no such index; write `cond ? x[1] : x[2]`",
            );
        }
        if self.need == Need::Always
            && !matches!(idx.node, Node::Plate(_))
            && base.any(&|node| matches!(node, Node::Fill(..) | Node::Comp { .. }))
        {
            return refuse(
                "index of a computed container in a conditional",
                "Stan can reject the index for some draws only; use a loop variable, or read the element before the conditional",
            );
        }
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn value(&mut self, expr: &StanExpr, line: usize) -> Res<Expr> {
        let at = |refusal: Refusal| refusal.at(line);
        match expr {
            StanExpr::Num(StanNum::Int(n)) => Ok(Expr::int(*n)),
            StanExpr::Num(StanNum::Float(v)) => Ok(Expr::real(*v)),
            StanExpr::Paren(inner) => self.value(inner, line),
            StanExpr::Ident(name) => self.ident(name, line),
            StanExpr::Unary { op, expr: inner } => Ok(match op {
                StanUnOp::Neg => Expr::neg(self.expr(inner, line)?),
                StanUnOp::Not => Expr::not(self.condition(inner, line)?),
            }),
            StanExpr::Binary {
                op: op @ (StanBinOp::And | StanBinOp::Or),
                lhs,
                rhs,
            } => {
                let lhs = self.condition(lhs, line)?;
                let rhs = self.guarded_by(&lhs, |scope| scope.condition(rhs, line))?;
                binary(*op, lhs, rhs, self.need).map_err(at)
            }
            StanExpr::Binary { op, lhs, rhs } => {
                let (lhs, rhs) = (self.expr(lhs, line)?, self.expr(rhs, line)?);
                binary(*op, lhs, rhs, self.need).map_err(at)
            }
            StanExpr::Transpose(inner) => self.expr(inner, line)?.transpose().map_err(at),
            StanExpr::Ternary {
                cond,
                then,
                otherwise,
            } => {
                let cond = self.condition(cond, line)?;
                let (then, otherwise) = self.guarded_by(&cond, |scope| {
                    Ok((scope.expr(then, line)?, scope.expr(otherwise, line)?))
                })?;
                let args = vec![cond, then, otherwise];
                Expr::map("select", args).map_err(at)
            }
            StanExpr::Index { base, indices } => {
                if let StanExpr::Ident(name) = base.as_ref() {
                    if let Some(lec) = self.lagged_err_carry.clone()
                        && lec.var == *name
                    {
                        return self.translate_lagged_err_index(&lec, indices, line);
                    }
                    if let Some((ref target_var, ref time_var, ref elem_expr)) =
                        self.lagged_step_elem
                        && target_var == name
                    {
                        if let [StanIndex::At(idx)] = indices.as_slice()
                            && is_ident_expr(idx, time_var)
                        {
                            self.reads.insert(name.clone());
                            return Ok(elem_expr.clone());
                        }
                        return refuse(
                            format!("invalid lagged recurrence read of {name}"),
                            format!(
                                "inside a lagged residual recurrence loop, `{name}` may only be read at the current index `{time_var}`"
                            ),
                        )
                        .map_err(at);
                    }
                    if let Some(rc) = self.recurrence_carry.clone()
                        && rc.var == *name
                    {
                        return self.translate_recurrence_carry_index(&rc, indices, line);
                    }
                    let sibling_ok = if let Some((req_plate, sib_time_axis)) =
                        self.outer_plate_siblings.get(name).cloned()
                    {
                        let plate_axis = 1 - sib_time_axis;
                        let same_plate = matches!(
                            indices.get(plate_axis),
                            Some(StanIndex::At(p_idx)) if is_ident_expr(p_idx, &req_plate)
                        );
                        if !same_plate {
                            return refuse(
                                format!("cross-plate recurrence dependency on {name}"),
                                format!(
                                    "an outer-plate recurrence may only read sibling `{name}` at the same plate index `{req_plate}`"
                                ),
                            )
                            .map_err(at);
                        }
                        true
                    } else {
                        false
                    };
                    if sibling_ok {
                        let mut out = self.ident_unchecked(name, line)?.into_number();
                        let mut axis = 0;
                        for index in indices {
                            match index {
                                StanIndex::All => axis += 1,
                                StanIndex::Range { start, end } => {
                                    out = self.slice_axis(
                                        out,
                                        axis,
                                        start.as_ref(),
                                        end.as_ref(),
                                        line,
                                    )?;
                                    axis += 1;
                                }
                                StanIndex::At(idx) => {
                                    let idx = self.expr(idx, line)?;
                                    self.check_bounds(&out, &idx).map_err(at)?;
                                    let keeps_axis = !idx.ty.is_scalar();
                                    out = out.at(axis, idx).map_err(at)?;
                                    axis += usize::from(keeps_axis);
                                }
                            }
                        }
                        return Ok(out);
                    }
                    if let [StanIndex::At(idx)] = indices.as_slice() {
                        if let Some((loop_var, helper_expr)) =
                            self.recurrence_step_helpers.get(name)
                            && is_ident_expr(idx, loop_var)
                        {
                            self.reads.insert(name.clone());
                            return Ok(helper_expr.clone());
                        }
                        if let Some(Name::RecurrenceInit {
                            init, time_axis: 0, ..
                        }) = self.names.get(name)
                            && is_literal_one_expr(idx)
                        {
                            self.reads.insert(name.clone());
                            return Ok(init.clone());
                        }
                    }
                }
                let mut out = self.expr(base, line)?;
                let mut axis = 0;
                for index in indices {
                    match index {
                        StanIndex::All => axis += 1,
                        StanIndex::Range { start, end } => {
                            out = self.slice_axis(out, axis, start.as_ref(), end.as_ref(), line)?;
                            axis += 1;
                        }
                        StanIndex::At(idx) => {
                            if let Some(part_expr) =
                                self.try_partition_slice_index(&out, axis, idx, line)?
                            {
                                out = part_expr;
                                axis += 1;
                                continue;
                            }
                            let idx = self.expr(idx, line)?;
                            self.check_bounds(&out, &idx).map_err(at)?;
                            let keeps_axis = !idx.ty.is_scalar();
                            out = out.at(axis, idx).map_err(at)?;
                            axis += usize::from(keeps_axis);
                        }
                    }
                }
                Ok(out)
            }
            StanExpr::Literal {
                elements,
                bracketed,
            } => self.literal(elements, *bracketed, line),
            StanExpr::Call { name, args } => self.call(name, args, line),
            StanExpr::DistCall { name, value, args } => {
                if (name.ends_with("_lupdf") || name.ends_with("_lupmf"))
                    && self.is_user_defined_density(name)
                {
                    return refuse(
                        format!("{name} inside an expression"),
                        "unnormalized user-defined `_lupdf` / `_lupmf` densities are only supported as `target +=` terms or `~` statements, not inside expressions",
                    )
                    .map_err(at);
                }
                if let Some(user_fn) = self.resolve_user_density_fn(name, false).map_err(at)? {
                    let val = self.expr(value, line)?;
                    let arg_vals = self.exprs(args, line)?;
                    return match user_fn {
                        UserDensityFn::Pure(fn_def) => {
                            let mut all = Vec::with_capacity(1 + arg_vals.len());
                            all.push(val);
                            all.extend(arg_vals);
                            self.inline_pure_fn_evaled(&fn_def, all, line)
                        }
                        UserDensityFn::ZeroInflatedOrHurdle(spec) => {
                            self.lower_zero_inflated_or_hurdle_expr(name, spec, val, arg_vals, line)
                        }
                    };
                }
                self.check_not_user_defined_density(name, line)?;
                if let Some(dist) = name.strip_suffix("_cdf") {
                    let value = self.expr(value, line)?;
                    let args = self.exprs(args, line)?;
                    return functions::cdf(dist, value, args, self.need).map_err(at);
                }
                if let Some(dist) = name.strip_suffix("_lpdf") {
                    let value = self.expr(value, line)?;
                    let args = self.exprs(args, line)?;
                    return functions::lpdf(
                        dist,
                        value,
                        args,
                        self.need,
                        self.in_generated_quantities,
                    )
                    .map_err(at);
                }
                if let Some(dist) = name.strip_suffix("_lpmf") {
                    let value = self.expr(value, line)?;
                    let args = self.exprs(args, line)?;
                    return functions::lpmf(
                        dist,
                        value,
                        args,
                        self.need,
                        false,
                        &self.dims,
                        self.in_generated_quantities,
                    )
                    .map_err(at);
                }
                if let Some(dist) = name.strip_suffix("_lupmf") {
                    let value = self.expr(value, line)?;
                    let args = self.exprs(args, line)?;
                    return functions::lpmf(
                        dist,
                        value,
                        args,
                        self.need,
                        true,
                        &self.dims,
                        self.in_generated_quantities,
                    )
                    .map_err(at);
                }
                if let Some(dist) = name.strip_suffix("_lccdf") {
                    let value = self.expr(value, line)?;
                    let args = self.exprs(args, line)?;
                    return functions::lccdf(dist, value, args, self.need).map_err(at);
                }
                refuse(
                    format!("{name} inside an expression"),
                    "a density is supported as its own `target +=` term, optionally weighted, or as a supported `_lpdf` / `_lpmf` / `_lupmf` expression",
                )
                .map_err(at)
            }
        }
    }

    pub(crate) fn exprs(&mut self, exprs: &[StanExpr], line: usize) -> Res<Vec<Expr>> {
        exprs.iter().map(|e| self.expr(e, line)).collect()
    }

    #[allow(clippy::too_many_lines)]
    fn translate_lagged_err_index(
        &mut self,
        lec: &LaggedErrCarry,
        indices: &[StanIndex],
        line: usize,
    ) -> Res<Expr> {
        let at = |refusal: Refusal| refusal.at(line);
        let invalid = || {
            refuse(
                format!("invalid lagged residual read of {}", lec.var),
                format!(
                    "inside a lagged residual recurrence, `{}` may only be read at the current row `{}` (e.g. `{}[{}, 1:K]`)",
                    lec.var, lec.time_var, lec.var, lec.time_var
                ),
            )
            .map_err(at)
        };
        let row_matches =
            |idx: &StanIndex| matches!(idx, StanIndex::At(e) if is_ident_expr(e, &lec.time_var));
        let row_vec = |expr: Expr, dim: Dim| {
            Expr::new(
                expr.node,
                Ty::new(Scalar::Real, Vec::new(), Shape::RowVector(dim)),
            )
        };
        match indices {
            [row] if row_matches(row) => {
                self.reads.insert(lec.var.clone());
                Ok(row_vec(lec.carry_expr.clone(), lec.carry_dim.clone()))
            }
            [row, StanIndex::All] if row_matches(row) => {
                self.reads.insert(lec.var.clone());
                Ok(row_vec(lec.carry_expr.clone(), lec.carry_dim.clone()))
            }
            [row, StanIndex::Range { start, end }] if row_matches(row) => {
                if let Some(s) = start
                    && !is_literal_one_expr(s)
                {
                    return refuse(
                        format!("lagged residual slice on {} not starting at 1", lec.var),
                        "lagged residual slices must start at 1 (e.g. `Err[n, 1:Kar]`)",
                    )
                    .map_err(at);
                }
                self.reads.insert(lec.var.clone());
                let Some(end_expr) = end else {
                    return Ok(row_vec(lec.carry_expr.clone(), lec.carry_dim.clone()));
                };
                let k_dim = self.dims.resolve(end_expr).map_err(at)?;
                if k_dim == lec.carry_dim {
                    return Ok(row_vec(lec.carry_expr.clone(), lec.carry_dim.clone()));
                }
                let plate = crate::expr::Plate {
                    var: self.fresh_slice_var(),
                    dim: k_dim.clone(),
                };
                let idx = Expr::bin(BinOp::Add, Expr::plate(&plate), Expr::int(0)).map_err(at)?;
                let elem = lec.carry_expr.clone().at(0, idx).map_err(at)?;
                Ok(Expr::new(
                    Node::Comp {
                        vars: vec![plate],
                        body: Box::new(elem),
                    },
                    Ty::new(Scalar::Real, Vec::new(), Shape::RowVector(k_dim)),
                ))
            }
            [row, StanIndex::At(col_expr)] if row_matches(row) => {
                self.reads.insert(lec.var.clone());
                let col = self.expr(col_expr, line)?;
                self.check_bounds(&lec.carry_expr, &col).map_err(at)?;
                lec.carry_expr.clone().at(0, col).map_err(at)
            }
            _ => invalid(),
        }
    }

    fn try_partition_slice_index(
        &mut self,
        base: &Expr,
        axis: usize,
        idx: &StanExpr,
        line: usize,
    ) -> Res<Option<Expr>> {
        let at = |refusal: Refusal| refusal.at(line);
        let mut inner = idx;
        while let StanExpr::Paren(e) = inner {
            inner = e;
        }
        let StanExpr::Index {
            base: idx_base,
            indices: idx_subs,
        } = inner
        else {
            return Ok(None);
        };
        let mut base_unparen = idx_base.as_ref();
        while let StanExpr::Paren(e) = base_unparen {
            base_unparen = e;
        }
        let StanExpr::Ident(arr_name) = base_unparen else {
            return Ok(None);
        };
        let Some(Name::PartitionArray { partition, counter }) = self.names.get(arr_name).cloned()
        else {
            return Ok(None);
        };
        let [StanIndex::Range { start, end }] = idx_subs.as_slice() else {
            return refuse(
                format!("unsupported indexing of data partition array {arr_name}"),
                format!("index `{arr_name}` only as `{arr_name}[1:{counter}]`"),
            )
            .map_err(at);
        };
        if let Some(lo) = start
            && !is_literal_one_expr(lo)
        {
            return refuse(
                format!("data partition slice `{arr_name}[lo:{counter}]` not starting at 1"),
                format!("data partition slices must start at 1 (`{arr_name}[1:{counter}]`)"),
            )
            .map_err(at);
        }
        let Some(hi_expr) = end else {
            return refuse(
                format!("open-ended data partition slice on {arr_name}"),
                format!("slice `{arr_name}` with its paired counter `{arr_name}[1:{counter}]`"),
            )
            .map_err(at);
        };
        if !is_ident_expr(hi_expr, &counter) {
            return refuse(
                format!("mismatched data partition slice on {arr_name}"),
                format!("`{arr_name}` must be sliced with its paired counter `{counter}` (`{arr_name}[1:{counter}]`)"),
            )
            .map_err(at);
        }
        if base.any(&|n| matches!(n, Node::PartitionSlice { .. } | Node::Slice { .. })) {
            return refuse(
                "chained or nested data partition slice",
                "a container cannot combine multiple partition or range slices",
            )
            .map_err(at);
        }
        let dims = base.ty.dims();
        let Some(axis_dim) = dims.get(axis) else {
            return refuse(
                "data partition slice",
                "too many indices for this expression",
            )
            .map_err(at);
        };
        if *axis_dim != partition.dim {
            return refuse(
                format!("mismatched data partition dimension for {arr_name}"),
                format!(
                    "`{arr_name}` partitions dimension `{}` and cannot index dimension `{axis_dim}`",
                    partition.dim
                ),
            )
            .map_err(at);
        }
        self.reads.insert(arr_name.clone());
        self.reads.insert(counter);
        Ok(Some(Expr::new(
            Node::PartitionSlice {
                base: Box::new(base.clone()),
                axis,
                partition,
            },
            base.ty.clone(),
        )))
    }

    #[allow(clippy::too_many_lines)]
    fn translate_recurrence_carry_index(
        &mut self,
        rc: &RecurrenceCarry,
        indices: &[StanIndex],
        line: usize,
    ) -> Res<Expr> {
        let at = |refusal: Refusal| refusal.at(line);
        let invalid_dep = || {
            refuse(
                format!("invalid recurrence dependency on {}", rc.var),
                format!(
                    "each recurrence step may depend only on the previous time step ({} - 1)",
                    rc.time_var
                ),
            )
            .map_err(at)
        };
        let cross_plate = |req: &str| {
            refuse(
                format!("cross-plate recurrence dependency on {}", rc.var),
                format!(
                    "an outer-plate recurrence may only read `{}` at the same plate index `{req}` and previous step `{} - 1`",
                    rc.var, rc.time_var
                ),
            )
            .map_err(at)
        };
        match rc.time_axis {
            None => {
                if let [StanIndex::At(idx)] = indices {
                    if is_lag_one_expr(idx, &rc.time_var) {
                        self.reads.insert(rc.var.clone());
                        return Ok(rc.carry_expr.clone());
                    }
                    if is_literal_one_expr(idx)
                        && let Some(Name::RecurrenceInit { init, .. }) = self.names.get(&rc.var)
                    {
                        self.reads.insert(rc.var.clone());
                        return Ok(init.clone());
                    }
                }
                invalid_dep()
            }
            Some(0) => match indices {
                [StanIndex::At(t_idx)] | [StanIndex::At(t_idx), StanIndex::All]
                    if is_lag_one_expr(t_idx, &rc.time_var) =>
                {
                    if let Some(req) = &rc.required_plate_var {
                        return cross_plate(req);
                    }
                    self.reads.insert(rc.var.clone());
                    Ok(rc.carry_expr.clone())
                }
                [StanIndex::At(t_idx), StanIndex::At(other_idx)]
                    if is_lag_one_expr(t_idx, &rc.time_var) =>
                {
                    if let Some(req) = &rc.required_plate_var
                        && !is_ident_expr(other_idx, req)
                    {
                        return cross_plate(req);
                    }
                    self.reads.insert(rc.var.clone());
                    let other_val = self.expr(other_idx, line)?;
                    self.check_bounds(&rc.carry_expr, &other_val).map_err(at)?;
                    rc.carry_expr.clone().at(0, other_val).map_err(at)
                }
                [StanIndex::At(t_idx), StanIndex::Range { start, end }]
                    if is_lag_one_expr(t_idx, &rc.time_var) =>
                {
                    if let Some(req) = &rc.required_plate_var {
                        return cross_plate(req);
                    }
                    self.reads.insert(rc.var.clone());
                    self.slice_axis(rc.carry_expr.clone(), 0, start.as_ref(), end.as_ref(), line)
                }
                _ => invalid_dep(),
            },
            Some(1) => match indices {
                [StanIndex::All, StanIndex::At(t_idx)] if is_lag_one_expr(t_idx, &rc.time_var) => {
                    if let Some(req) = &rc.required_plate_var {
                        return cross_plate(req);
                    }
                    self.reads.insert(rc.var.clone());
                    Ok(rc.carry_expr.clone())
                }
                [StanIndex::At(other_idx), StanIndex::At(t_idx)]
                    if is_lag_one_expr(t_idx, &rc.time_var) =>
                {
                    if let Some(req) = &rc.required_plate_var
                        && !is_ident_expr(other_idx, req)
                    {
                        return cross_plate(req);
                    }
                    self.reads.insert(rc.var.clone());
                    let other_val = self.expr(other_idx, line)?;
                    self.check_bounds(&rc.carry_expr, &other_val).map_err(at)?;
                    rc.carry_expr.clone().at(0, other_val).map_err(at)
                }
                [StanIndex::Range { start, end }, StanIndex::At(t_idx)]
                    if is_lag_one_expr(t_idx, &rc.time_var) =>
                {
                    if let Some(req) = &rc.required_plate_var {
                        return cross_plate(req);
                    }
                    self.reads.insert(rc.var.clone());
                    self.slice_axis(rc.carry_expr.clone(), 0, start.as_ref(), end.as_ref(), line)
                }
                _ => invalid_dep(),
            },
            Some(_) => invalid_dep(),
        }
    }

    fn ident(&mut self, name: &str, line: usize) -> Res<Expr> {
        if let Some((req_plate, _)) = self.outer_plate_siblings.get(name) {
            return refuse(
                format!("cross-plate recurrence dependency on {name}"),
                format!(
                    "cannot read the full container `{name}` across plates inside the same outer loop; index it at `{req_plate}`"
                ),
            )
            .map_err(|r| r.at(line));
        }
        self.ident_unchecked(name, line)
    }

    fn ident_unchecked(&mut self, name: &str, line: usize) -> Res<Expr> {
        self.reads.insert(name.to_owned());
        if self.in_generated_quantities && self.rng_gq_vars.contains(name) {
            return refuse(
                format!("reuse of random generated quantity `{name}`"),
                "each `.num` `emit` draws independently; compute derived summaries of posterior predictive draws after sampling",
            )
            .map_err(|r| r.at(line));
        }
        if self.in_generated_quantities
            && self.rng_local_vars.contains(name)
            && !self.rng_local_consumed.insert(name.to_owned())
        {
            return refuse(
                format!("reuse of random local variable `{name}`"),
                "a local variable holding a `*_rng` draw cannot be substituted more than once in `.num` `emit`, as each substitution would draw independently",
            )
            .map_err(|r| r.at(line));
        }
        if let Some(lec) = &self.lagged_err_carry
            && lec.var == name
        {
            return refuse(
                format!("invalid lagged residual read of {name}"),
                format!(
                    "cannot read the whole matrix `{name}` inside its own lagged residual recurrence; index it at row `{}`",
                    lec.time_var
                ),
            )
            .map_err(|r| r.at(line));
        }
        if let Some((ref target_var, ref time_var, _)) = self.lagged_step_elem
            && target_var == name
        {
            return refuse(
                format!("invalid lagged recurrence read of {name}"),
                format!(
                    "cannot read the whole vector `{name}` inside its own lagged residual recurrence; index it at `{time_var}`"
                ),
            )
            .map_err(|r| r.at(line));
        }
        if let Some(rc) = &self.recurrence_carry
            && rc.var == name
        {
            return refuse(
                format!("invalid recurrence dependency on {name}"),
                format!(
                    "cannot read the full container `{name}` inside its own recurrence step; index it at `{} - 1`",
                    rc.time_var
                ),
            )
            .map_err(|r| r.at(line));
        }
        match self.names.get(name) {
            Some(Name::Value(value)) => Ok(value.clone()),
            Some(Name::Refused(err)) => Err(err.clone()),
            Some(
                Name::Declared { .. }
                | Name::RecurrenceInit { .. }
                | Name::RecurrenceInitPartial { .. }
                | Name::StaticBuild { .. },
            ) => refuse(
                format!("{name} used before it is assigned"),
                "assign the whole variable once, or every element in one `for` loop",
            )
            .map_err(|r| r.at(line)),
            Some(Name::Accumulator) => refuse(
                format!("reading accumulator {name}"),
                "a `+=` accumulator can only be added to `target`",
            )
            .map_err(|r| r.at(line)),
            Some(Name::PartitionCounterPending | Name::PartitionCounter) => refuse(
                format!("data partition counter {name} used outside partition slice"),
                "a `transformed data` partition counter `N_k` may only appear as the upper bound of its paired index slice `J_k[1:N_k]` in a density statement",
            )
            .map_err(|r| r.at(line)),
            Some(Name::PartitionArray { counter, .. }) => refuse(
                format!("data partition array {name} used outside partition slice"),
                format!(
                    "a `transformed data` partition index array `{name}` may only appear as `expr[{name}[1:{counter}]]` in a density statement"
                ),
            )
            .map_err(|r| r.at(line)),
            Some(Name::LaggedErrInit { .. }) => refuse(
                format!("lagged residual matrix {name} read outside its recurrence loop"),
                "initialize `Err = rep_matrix(0, N, max_lag)` and update it in a `for (n in 1:N)` lagged residual loop",
            )
            .map_err(|r| r.at(line)),
            None => Err(StanImportError::Parse {
                line,
                message: format!("unknown identifier `{name}`"),
            }),
        }
    }

    fn fresh_slice_var(&mut self) -> String {
        loop {
            let candidate = format!("s_{}", self.slice_counter);
            self.slice_counter += 1;
            if !self.names.contains_key(&candidate) {
                return candidate;
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn slice_axis(
        &mut self,
        base: Expr,
        axis: usize,
        start: Option<&StanExpr>,
        end: Option<&StanExpr>,
        line: usize,
    ) -> Res<Expr> {
        let at = |refusal: Refusal| refusal.at(line);
        if base.any(&|n| matches!(n, Node::Slice { axis: a, .. } if *a == axis)) {
            return refuse(
                "chained slice",
                "slicing an already-sliced axis is not supported; combine the bounds into one slice",
            )
            .map_err(at);
        }
        let dims = base.ty.dims();
        let Some(orig_dim) = dims.get(axis).cloned() else {
            return refuse("index range", "too many indices for this expression").map_err(at);
        };
        let lo_expr = start.map(|e| self.expr(e, line)).transpose()?;
        let hi_expr = end.map(|e| self.expr(e, line)).transpose()?;
        for bound in lo_expr.iter().chain(hi_expr.iter()) {
            if !bound.ty.is_scalar() || bound.ty.scalar != Scalar::Int {
                return refuse("index range", "slice bounds must be scalar integers").map_err(at);
            }
            if bound.depends_on_param() {
                return refuse(
                    "index range that depends on parameters",
                    "slice bounds cannot depend on parameters",
                )
                .map_err(at);
            }
        }

        // Direct constant slice of a 1D VecLit.
        if axis == 0
            && let Node::VecLit(ref elems) = base.node
        {
            let lo_c = match &lo_expr {
                Some(e) => match e.node {
                    Node::Int(n) if n >= 1 => Some(n),
                    _ => None,
                },
                None => Some(1),
            };
            let hi_c = match &hi_expr {
                Some(e) => match e.node {
                    Node::Int(n) => Some(n),
                    _ => None,
                },
                None => i64::try_from(elems.len()).ok(),
            };
            if let (Some(lo_v), Some(hi_v)) = (lo_c, hi_c) {
                let lo_u = usize::try_from(lo_v - 1).ok();
                let hi_u = usize::try_from(hi_v).ok();
                let Some((lo_idx, hi_idx)) = lo_u.zip(hi_u) else {
                    return refuse("index range", "slice bounds are out of range for literal")
                        .map_err(at);
                };
                if lo_idx >= hi_idx || hi_idx > elems.len() {
                    return refuse("index range", "slice bounds are out of range for literal")
                        .map_err(at);
                }
                let sliced = elems[lo_idx..hi_idx].to_vec();
                let new_len = i64::try_from(sliced.len()).expect("len fits i64");
                let new_dim = self
                    .dims
                    .resolve(&StanExpr::Num(StanNum::Int(new_len)))
                    .map_err(at)?;
                let new_ty = base.ty.replace_axis(0, &new_dim);
                return Ok(Expr::new(Node::VecLit(sliced), new_ty));
            }
        }

        // Check if `lo` is a constant >= 1 and `hi - lo + 1` matches a static or
        // already-registered dimension (no new unbound derived dimension).
        let lo_form = match start {
            None => Some(crate::dims::LinearForm::constant(1)),
            Some(e) => self.dims.form_of(e),
        };
        let lo_const = lo_form
            .as_ref()
            .and_then(crate::dims::LinearForm::as_constant)
            .filter(|&n| n >= 1);
        let hi_form = match end {
            None => self.dims.dim_form(&orig_dim),
            Some(e) => self.dims.form_of(e),
        };
        if let (Some(lo_c), Some(hi_f)) = (lo_const, hi_form.as_ref())
            && let Some(len_f) = hi_f
                .clone()
                .add_scaled(&crate::dims::LinearForm::constant(lo_c - 1), -1)
            && let Some(mut slice_dim) = self.dims.find_existing_or_static(&len_f).map_err(at)?
        {
            // When the slice is the entire axis (`1:orig_dim`), keep `base` unchanged.
            if lo_c == 1 && slice_dim == orig_dim {
                return Ok(base);
            }
            // Avoid repeating an already-present axis dimension in a multi-dim slice
            // (e.g. `M[1:2, 2:3]` has two length-2 axes; `.num` forbids nested plates over one dim).
            if dims[..axis].contains(&slice_dim)
                && let Some(n) = len_f.as_constant().and_then(|v| usize::try_from(v).ok())
            {
                slice_dim = self.dims.fresh_static(n);
            }
            let slice_ty = base.ty.replace_axis(axis, &slice_dim);
            let plate = crate::expr::Plate {
                var: self.fresh_slice_var(),
                dim: slice_dim,
            };
            // Always emit `p + (lo_c - 1)` as `Bin(Add, Plate(p), Int(shift))` so
            // `render.rs` emits a `Dtype::Int` index (`p + 0` or `p + k`) on `seq orig_dim`.
            let shift = lo_c - 1;
            let idx = Expr::bin(BinOp::Add, Expr::plate(&plate), Expr::int(shift)).map_err(at)?;
            if axis == 0 {
                let body = base.at(0, idx).map_err(at)?;
                return Ok(Expr::new(
                    Node::Comp {
                        vars: vec![plate],
                        body: Box::new(body),
                    },
                    slice_ty,
                ));
            }
            // Multi-dim slice on `axis > 0`: ensure all leading axes 0..axis are in `Comp.vars`.
            let (mut vars, mut body) = match base.node {
                Node::Comp { vars, body } if vars.len() == axis => (vars, *body),
                _ => {
                    let mut lead_vars = Vec::with_capacity(axis);
                    let mut cur = base;
                    for d in &dims[..axis] {
                        let p = crate::expr::Plate {
                            var: self.fresh_slice_var(),
                            dim: d.clone(),
                        };
                        cur = cur.at(0, Expr::plate(&p)).map_err(at)?;
                        lead_vars.push(p);
                    }
                    (lead_vars, cur)
                }
            };
            body = body.at(0, idx).map_err(at)?;
            vars.push(plate);
            return Ok(Expr::new(
                Node::Comp {
                    vars,
                    body: Box::new(body),
                },
                slice_ty,
            ));
        }

        // Otherwise represent as a masked `Node::Slice` over the original axis dim `orig_dim`.
        // Drop a redundant upper bound expression when `end` equals `orig_dim` itself (e.g. `u[2:D]`),
        // while keeping `hi_form` intact for exact slice-length and shift verification.
        let hi_expr = if hi_form
            .as_ref()
            .is_some_and(|hf| self.dims.dim_form(&orig_dim).as_ref() == Some(hf))
        {
            None
        } else {
            hi_expr
        };
        let ty = base.ty.clone();
        Ok(Expr::new(
            Node::Slice {
                base: Box::new(base),
                axis,
                lo: lo_expr.map(Box::new),
                hi: hi_expr.map(Box::new),
                lo_form,
                hi_form,
            },
            ty,
        ))
    }

    fn literal(&mut self, elements: &[StanExpr], bracketed: bool, line: usize) -> Res<Expr> {
        let at = |refusal: Refusal| refusal.at(line);
        if elements.is_empty() {
            return refuse(
                "empty vector literal",
                "`.num` dimensions must be positive; empty literals are only supported in `integrate_ode_rk45` unused data args",
            )
            .map_err(at);
        }
        let values = self.exprs(elements, line)?;
        let len = i64::try_from(values.len()).expect("literal length fits i64");
        let len_dim = self
            .dims
            .resolve(&StanExpr::Num(StanNum::Int(len)))
            .map_err(at)?;
        let first = &values[0];
        for other in &values[1..] {
            if other.ty.dims() != first.ty.dims() {
                return refuse(
                    "heterogeneous vector literal",
                    "all elements of a vector or array literal must have the same shape",
                )
                .map_err(at);
            }
        }
        let scalar = if !bracketed && values.iter().all(|v| v.ty.scalar == Scalar::Int) {
            Scalar::Int
        } else {
            Scalar::Real
        };
        let values = if scalar == Scalar::Real {
            values
                .into_iter()
                .map(|v| v.promote_scalar(Scalar::Real))
                .collect::<Result<Vec<_>, _>>()
                .map_err(at)?
        } else {
            values
        };
        let first = &values[0];
        if bracketed {
            if first.ty.is_scalar() {
                let ty = Ty::new(scalar, Vec::new(), Shape::RowVector(len_dim));
                return Ok(Expr::new(Node::VecLit(values), ty));
            }
            if first.ty.array.is_empty()
                && let Shape::RowVector(cols) = &first.ty.shape
            {
                let cols = cols.clone();
                if values.len() == 1 {
                    let row = values.into_iter().next().expect("len == 1");
                    let expanded = Expr::new(
                        Node::Expand(Box::new(row), len_dim.clone()),
                        Ty::matrix(cols.clone(), len_dim.clone()),
                    );
                    return Ok(Expr::new(
                        Node::Transpose(Box::new(expanded)),
                        Ty::matrix(len_dim, cols),
                    ));
                }
                return Ok(Expr::new(Node::VecLit(values), Ty::matrix(len_dim, cols)));
            }
            return refuse(
                "matrix literal",
                "`[...]` literals support scalars (row vectors) and row vectors (matrices)",
            )
            .map_err(at);
        }
        let mut array = vec![len_dim];
        array.extend(first.ty.array.clone());
        let ty = Ty::new(scalar, array, first.ty.shape.clone());
        Ok(Expr::new(Node::VecLit(values), ty))
    }

    pub(crate) fn check_not_user_defined(&self, name: &str, line: usize) -> Res<()> {
        if self.functions.contains(name) {
            return refuse(
                format!("user-defined function {name}"),
                "write its body inline; the importer does not translate the `functions` block",
            )
            .map_err(|r| r.at(line));
        }
        Ok(())
    }

    pub(crate) fn is_user_defined_density(&self, name: &str) -> bool {
        self.functions.contains(name)
            || canonical_normalized_density_name(name)
                .as_deref()
                .is_some_and(|c| self.functions.contains(c))
    }

    pub(crate) fn check_not_user_defined_density(&self, name: &str, line: usize) -> Res<()> {
        self.check_not_user_defined(name, line)?;
        if let Some(canonical) = canonical_normalized_density_name(name) {
            self.check_not_user_defined(&canonical, line)?;
        }
        Ok(())
    }

    /// Resolves a user-defined `_lpdf`/`_lpmf`/`_lupdf`/`_lupmf` function from `functions {}`,
    /// rejecting overloaded definitions and returning `None` for non-user or unverified helpers.
    ///
    /// When `allow_unnormalized_alias` is `true` (statement-level `target +=` context),
    /// calling `foo_lupdf`/`foo_lupmf` falls back to a defined `foo_lpdf`/`foo_lpmf` per
    /// Stan's probability-function alias rule (callers must still treat the call as
    /// unnormalized so parameter-dependent weights fail closed).
    pub(crate) fn resolve_user_density_fn(
        &self,
        name: &str,
        allow_unnormalized_alias: bool,
    ) -> Result<Option<UserDensityFn>, Refusal> {
        let canonical = allow_unnormalized_alias
            .then(|| canonical_normalized_density_name(name))
            .flatten();
        if self.overloaded_functions.contains(name)
            || canonical
                .as_deref()
                .is_some_and(|c| self.overloaded_functions.contains(c))
            || (self.functions.contains(name)
                && canonical
                    .as_deref()
                    .is_some_and(|c| self.functions.contains(c)))
        {
            return refuse(
                format!("overloaded user-defined function {name}"),
                "the direct Stan importer does not resolve function overloads; give each overload a distinct name",
            );
        }
        if let Some(fn_def) = self.pure_functions.get(name).or_else(|| {
            canonical
                .as_deref()
                .and_then(|c| self.pure_functions.get(c))
        }) {
            return Ok(Some(UserDensityFn::Pure(fn_def.clone())));
        }
        if let Some(VerifiedHelper::ZeroInflatedOrHurdle(spec)) =
            self.verified_helpers.get(name).or_else(|| {
                canonical
                    .as_deref()
                    .and_then(|c| self.verified_helpers.get(c))
            })
        {
            return Ok(Some(UserDensityFn::ZeroInflatedOrHurdle(*spec)));
        }
        Ok(None)
    }

    /// Evaluates a function body in a closed, capture-free Stan function scope containing ONLY
    /// `bindings` (no caller locals, parameters, data, or recurrence/RNG bindings leak in,
    /// and formal parameter reads never pollute caller `self.reads`).
    fn with_closed_fn_scope<T>(
        &mut self,
        bindings: Vec<(String, Name)>,
        f: impl FnOnce(&mut Self) -> Res<T>,
    ) -> Res<T> {
        let saved_names = std::mem::take(&mut self.names);
        let saved_reads = std::mem::take(&mut self.reads);
        let saved_carry = self.recurrence_carry.take();
        let saved_siblings = std::mem::take(&mut self.outer_plate_siblings);
        let saved_helpers = std::mem::take(&mut self.recurrence_step_helpers);
        let saved_rng_gq = std::mem::take(&mut self.rng_gq_vars);
        let saved_rng_local = std::mem::take(&mut self.rng_local_vars);
        let saved_rng_consumed = std::mem::take(&mut self.rng_local_consumed);
        for (k, v) in bindings {
            self.names.insert(k, v);
        }
        let res = f(self);
        self.names = saved_names;
        self.reads = saved_reads;
        self.recurrence_carry = saved_carry;
        self.outer_plate_siblings = saved_siblings;
        self.recurrence_step_helpers = saved_helpers;
        self.rng_gq_vars = saved_rng_gq;
        self.rng_local_vars = saved_rng_local;
        self.rng_local_consumed = saved_rng_consumed;
        res
    }

    #[allow(clippy::too_many_lines)]
    fn call(&mut self, name: &str, args: &[StanExpr], line: usize) -> Res<Expr> {
        if name == "integrate_ode_rk45" {
            return self.integrate_ode_legacy(name, false, args, line);
        }
        if name == "integrate_ode_bdf" {
            return self.integrate_ode_legacy(name, true, args, line);
        }
        if matches!(
            name,
            "ode_bdf" | "ode_bdf_tol" | "ode_rk45" | "ode_rk45_tol"
        ) {
            return self.ode_modern(
                name,
                name.starts_with("ode_bdf"),
                name.ends_with("_tol"),
                args,
                line,
            );
        }
        if matches!(name, "algebra_solver" | "algebra_solver_newton") {
            return self.algebra_solver_stan(name, args, line);
        }
        if self.overloaded_functions.contains(name) {
            return refuse(
                format!("overloaded user-defined function {name}"),
                "the direct Stan importer does not resolve function overloads; give each overload a distinct name",
            )
            .map_err(|r| r.at(line));
        }
        if let Some(fn_def) = self.pure_functions.get(name).cloned() {
            return self.inline_pure_fn(&fn_def, args, line);
        }
        if let Some(helper) = self.verified_helpers.get(name).cloned() {
            return match helper {
                VerifiedHelper::GpKernel(spec) => self.lower_gp_helper(name, spec, args, line),
                VerifiedHelper::Monotonic(_) => self.lower_monotonic_helper(name, args, line),
                VerifiedHelper::ZeroInflatedOrHurdle(_) => refuse(
                    format!("user-defined density function {name}"),
                    "call `_lpmf` helpers with conditioning syntax `target += fn_lpmf(y | ...)`",
                )
                .map_err(|r| r.at(line)),
            };
        }
        self.check_not_user_defined(name, line)?;
        let at = |refusal: Refusal| refusal.at(line);
        // Calls that take sizes rather than values.
        match (name, args) {
            ("rep_vector" | "rep_row_vector" | "rep_array", [value, size]) => {
                let value = self.scalar_fill(name, value, line)?;
                let dim = self.dims.resolve(size).map_err(at)?;
                let ty = match name {
                    "rep_vector" => Ty::vector(dim),
                    "rep_row_vector" => Ty::new(Scalar::Real, Vec::new(), Shape::RowVector(dim)),
                    _ => Ty::new(value.ty.scalar, vec![dim], Shape::Scalar),
                };
                Ok(Expr::fill(value, ty))
            }
            ("rep_matrix", [value, rows, cols]) => {
                let value = self.scalar_fill(name, value, line)?;
                let rows = self.dims.resolve(rows).map_err(at)?;
                let cols = self.dims.resolve(cols).map_err(at)?;
                Ok(Expr::fill(value, Ty::matrix(rows, cols)))
            }
            ("zeros_vector" | "ones_vector", [size]) => {
                let dim = self.dims.resolve(size).map_err(at)?;
                let value = i64::from(name == "ones_vector");
                Ok(Expr::fill(Expr::int(value), Ty::vector(dim)))
            }
            ("identity_matrix", [size]) => {
                let dim = self.dims.resolve(size).map_err(at)?;
                Ok(Expr::diag(Expr::int(1), dim))
            }
            ("lkj_corr_cholesky_rng", [size, eta]) if self.in_generated_quantities => {
                let dim = self.dims.resolve(size).map_err(at)?;
                let eta = self.expr(eta, line)?;
                if !eta.ty.is_scalar() {
                    return refuse(
                        "lkj_corr_cholesky_rng",
                        "expected a scalar concentration `eta`",
                    )
                    .map_err(at);
                }
                Ok(Expr::new(
                    Node::Call("lkj_corr_chol_rng", vec![Expr::dim_size(dim.clone()), eta]),
                    Ty::matrix(dim.clone(), dim),
                ))
            }
            ("rows" | "cols" | "size" | "num_elements", [x]) => {
                let value = self.expr(x, line)?;
                // A masked slice keeps the underlying array's `Ty`, so reporting `ty.dims()`
                // would silently return the full length instead of the slice length.
                if value.any(&|n| matches!(n, Node::Slice { .. })) {
                    return refuse(
                        format!("{name} of a slice"),
                        "pass the slice length as integer data, or use static/declared slice bounds",
                    )
                    .map_err(at);
                }
                // The size alone would lose a rejection inside the argument.
                if !value.is_defined(self.need) {
                    return refuse(
                        format!("{name} of a value that may be undefined"),
                        "Stan evaluates the argument and can reject the draw; use the size variable instead",
                    )
                    .map_err(at);
                }
                let ty = value.ty;
                let sizes = counted_dims(name, &ty).map_err(at)?;
                let mut sizes = sizes.into_iter().map(Expr::dim_size);
                let first = sizes.next().unwrap_or(Expr::int(1));
                sizes
                    .try_fold(first, |acc, size| Expr::bin(BinOp::Mul, acc, size))
                    .map_err(at)
            }
            _ => {
                let args = self.exprs(args, line)?;
                if self.in_generated_quantities && name.ends_with("_rng") {
                    return functions::rng_call(name, args).map_err(at);
                }
                functions::call(name, args, self.need).map_err(at)
            }
        }
    }

    fn inline_pure_fn(&mut self, fn_def: &StanFnDef, args: &[StanExpr], line: usize) -> Res<Expr> {
        let arg_vals = self.exprs(args, line)?;
        self.inline_pure_fn_evaled(fn_def, arg_vals, line)
    }

    pub(crate) fn inline_pure_fn_evaled(
        &mut self,
        fn_def: &StanFnDef,
        arg_vals: Vec<Expr>,
        line: usize,
    ) -> Res<Expr> {
        let at = |r: Refusal| r.at(line);
        if self.active_inlines.contains(&fn_def.name) || self.inline_depth >= 16 {
            return refuse(
                format!("recursive user-defined function {}", fn_def.name),
                "recursive functions cannot be inlined into `.num`",
            )
            .map_err(at);
        }
        if arg_vals.len() != fn_def.params.len() {
            return refuse(
                format!("{} with {} argument(s)", fn_def.name, arg_vals.len()),
                format!("expected {}", fn_def.params.len()),
            )
            .map_err(at);
        }
        let mut bindings = Vec::with_capacity(arg_vals.len());
        for (idx, ((pname, pty), val)) in fn_def.params.iter().zip(arg_vals).enumerate() {
            let v = coerce_fn_arg(&fn_def.name, idx + 1, *pty, val).map_err(at)?;
            bindings.push((pname.clone(), Name::Value(v)));
        }
        let Some(ret_ty) = fn_def.ret_ty else {
            return refuse(
                format!("void user-defined function {}", fn_def.name),
                "a `void` function cannot be used as an expression",
            )
            .map_err(at);
        };
        let mut local_types: BTreeMap<String, StanFnParam> = fn_def
            .params
            .iter()
            .map(|(pname, pty)| (pname.clone(), *pty))
            .collect();
        self.inline_depth += 1;
        self.active_inlines.push(fn_def.name.clone());
        let res = self.with_closed_fn_scope(bindings, |this| {
            for (lname, lty, lexpr) in &fn_def.locals {
                let raw = this.expr(lexpr, fn_def.line)?;
                let target_ty = lty.or_else(|| local_types.get(lname).copied());
                let mut v = match target_ty {
                    Some(ty) => {
                        local_types.insert(lname.clone(), ty);
                        coerce_fn_value(&format!("local `{lname}` in {}", fn_def.name), ty, raw)
                            .map_err(at)?
                    }
                    None => raw,
                };
                // Bind ODE / algebraic solver locals via `Node::Local` so multiple reads
                // (e.g. `y[1, 1]` and `y[1, 2]` in `LV(...)`) share one solver invocation.
                if matches!(v.node, Node::UserOde(_) | Node::UserAlgebra(_)) {
                    let ty = v.ty.clone();
                    v = Expr::new(
                        Node::Local {
                            name: format!("{}_{}", fn_def.name, lname),
                            def: Box::new(v),
                        },
                        ty,
                    );
                }
                this.names.insert(lname.clone(), Name::Value(v));
            }
            let ret_raw = this.expr(&fn_def.ret, fn_def.line)?;
            coerce_fn_value(&format!("return value of {}", fn_def.name), ret_ty, ret_raw)
                .map_err(at)
        });
        self.active_inlines.pop();
        self.inline_depth -= 1;
        res
    }

    /// When a pure `_lpdf`/`_lpmf` wrapper's final `return` is a direct density call
    /// `return inner_lpdf(y_expr | args...);`, evaluates its locals and the returned density
    /// call's operands in a closed scope so the caller can lower it as a declarative `.num`
    /// factor (preserving `observe` / `mv_normal_chol` / `beta_binomial` structure).
    pub(crate) fn eval_pure_fn_to_dist_call(
        &mut self,
        fn_def: &StanFnDef,
        arg_vals: Vec<Expr>,
        line: usize,
    ) -> Res<Option<(String, Expr, Vec<Expr>)>> {
        let StanExpr::DistCall {
            name: inner_name,
            value: inner_val,
            args: inner_args,
        } = strip_parens_expr(&fn_def.ret)
        else {
            return Ok(None);
        };
        let is_density_ret = inner_name.ends_with("_lpdf")
            || inner_name.ends_with("_lpmf")
            || inner_name.ends_with("_lupdf")
            || inner_name.ends_with("_lupmf");
        if !is_density_ret {
            return Ok(None);
        }
        let at = |r: Refusal| r.at(line);
        if self.active_inlines.contains(&fn_def.name) || self.inline_depth >= 16 {
            return refuse(
                format!("recursive user-defined function {}", fn_def.name),
                "recursive functions cannot be inlined into `.num`",
            )
            .map_err(at);
        }
        if arg_vals.len() != fn_def.params.len() {
            return refuse(
                format!("{} with {} argument(s)", fn_def.name, arg_vals.len()),
                format!("expected {}", fn_def.params.len()),
            )
            .map_err(at);
        }
        if fn_def.ret_ty
            != Some(StanFnParam {
                base: StanBaseType::Real,
                array_rank: 0,
            })
        {
            return refuse(
                format!("return type of density function {}", fn_def.name),
                "a user-defined `_lpdf` / `_lpmf` function must return `real`",
            )
            .map_err(at);
        }
        let mut bindings = Vec::with_capacity(arg_vals.len());
        for (idx, ((pname, pty), val)) in fn_def.params.iter().zip(arg_vals).enumerate() {
            let v = coerce_fn_arg(&fn_def.name, idx + 1, *pty, val).map_err(at)?;
            bindings.push((pname.clone(), Name::Value(v)));
        }
        let mut local_types: BTreeMap<String, StanFnParam> = fn_def
            .params
            .iter()
            .map(|(pname, pty)| (pname.clone(), *pty))
            .collect();
        self.inline_depth += 1;
        self.active_inlines.push(fn_def.name.clone());
        let res = self.with_closed_fn_scope(bindings, |this| {
            for (lname, lty, lexpr) in &fn_def.locals {
                let raw = this.expr(lexpr, fn_def.line)?;
                let target_ty = lty.or_else(|| local_types.get(lname).copied());
                let v = match target_ty {
                    Some(ty) => {
                        local_types.insert(lname.clone(), ty);
                        coerce_fn_value(&format!("local `{lname}` in {}", fn_def.name), ty, raw)
                            .map_err(at)?
                    }
                    None => raw,
                };
                this.names.insert(lname.clone(), Name::Value(v));
            }
            let ev_val = this.expr(inner_val, fn_def.line)?;
            let ev_args = this.exprs(inner_args, fn_def.line)?;
            Ok(Some((inner_name.clone(), ev_val, ev_args)))
        });
        self.active_inlines.pop();
        self.inline_depth -= 1;
        res
    }

    /// Lowers a structurally-verified `brms` `gp_exp_quad` (or `gp_matern32`, `gp_matern52`,
    /// `gp_exponential`) helper call to `cholesky(kernel(...) + diag(jitter, N)) @ zgp`.
    #[allow(clippy::too_many_lines)]
    fn lower_gp_helper(
        &mut self,
        fn_name: &str,
        spec: GpHelperSpec,
        args: &[StanExpr],
        line: usize,
    ) -> Res<Expr> {
        let at = |r: Refusal| r.at(line);
        if args.len() != 4 {
            return refuse(
                format!("{fn_name} with {} argument(s)", args.len()),
                "expected 4 arguments `(x, sdgp, lscale, zgp)`",
            )
            .map_err(at);
        }
        let mut arg_vals = self.exprs(args, line)?.into_iter();
        let x = arg_vals.next().expect("x");
        let sdgp = coerce_fn_arg(
            fn_name,
            2,
            StanFnParam {
                base: StanBaseType::Real,
                array_rank: 0,
            },
            arg_vals.next().expect("sdgp"),
        )
        .map_err(at)?;
        let lscale = coerce_fn_arg(
            fn_name,
            3,
            StanFnParam {
                base: StanBaseType::Vector,
                array_rank: 0,
            },
            arg_vals.next().expect("lscale"),
        )
        .map_err(at)?;
        let zgp = coerce_fn_arg(
            fn_name,
            4,
            StanFnParam {
                base: StanBaseType::Vector,
                array_rank: 0,
            },
            arg_vals.next().expect("zgp"),
        )
        .map_err(at)?;

        let [n_dim] = x.ty.array.as_slice() else {
            return refuse(
                format!("argument 1 (`x`) of {fn_name}"),
                "expected a 1D array of GP inputs (`array[N] real` or `array[N] vector[D]`)",
            )
            .map_err(at);
        };
        let n_dim = n_dim.clone();
        if zgp.ty.dims() != [n_dim.clone()] {
            return refuse(
                format!("argument 4 (`zgp`) of {fn_name}"),
                "expected `zgp` to have the same length as `x`",
            )
            .map_err(at);
        }
        let lscale_dims = lscale.ty.dims();
        let [lscale_dim] = lscale_dims.as_slice() else {
            return refuse(
                format!("argument 3 (`lscale`) of {fn_name}"),
                "expected a 1D length-scale vector",
            )
            .map_err(at);
        };
        let lscale_dim = lscale_dim.clone();

        let cov = if self.dims.static_size(&lscale_dim) == Some(1) {
            let l1 = lscale.at(0, Expr::int(1)).map_err(at)?;
            functions::call(spec.cov_stan_name, vec![x, sdgp, l1], self.need).map_err(at)?
        } else if spec.supports_ard
            && spec.cov_stan_name == "gp_exp_quad_cov"
            && let Shape::Vector(feat_dim) | Shape::RowVector(feat_dim) = &x.ty.shape
            && *feat_dim == lscale_dim
        {
            if !sdgp.is_valid_scale(self.need) || !lscale.is_valid_scale(self.need) {
                return refuse(
                    format!("{fn_name} with a possibly negative hyperparameter"),
                    "Stan rejects hyperparameters that are not positive; declare them with `<lower=0>`",
                )
                .map_err(at);
            }
            // Exact ARD squared-exponential identity:
            // `prod_d exp(-0.5 * (x_{i,d} - x_{j,d})^2 / l_d^2) = rbf(x @ diag(inv(l)), sdgp, 1.0)`.
            let feat_dim = feat_dim.clone();
            let x_ty = x.ty.clone();
            let x_mat = Expr::new(x.node, Ty::matrix(n_dim.clone(), feat_dim.clone()));
            let inv_l = Expr::map1("inv", lscale);
            let scaled_mat = Expr::mul(x_mat, Expr::diag(inv_l, feat_dim)).map_err(at)?;
            let x_scaled = Expr::new(scaled_mat.node, x_ty);
            functions::call(
                spec.cov_stan_name,
                vec![x_scaled, sdgp, Expr::real(1.0)],
                self.need,
            )
            .map_err(at)?
        } else {
            return refuse(
                format!("non-isotropic length-scale vector in {fn_name}"),
                "isotropic GPs require `vector[1] lscale`; ARD (`iso = FALSE`) is supported for `gp_exp_quad` when `lscale` shares the input feature dimension `D`",
            )
            .map_err(at);
        };

        let cov_jitter =
            Expr::bin(BinOp::Add, cov, Expr::diag(Expr::real(spec.jitter), n_dim)).map_err(at)?;
        let chol =
            functions::call("cholesky_decompose", vec![cov_jitter], self.need).map_err(at)?;
        Expr::mul(chol, zgp).map_err(at)
    }

    /// Lowers a structurally-verified `brms` `mo(vector scale, int i)` call to an exact
    /// prefix-sum lookup over `cumulative_sum(scale)` scaled by `rows(scale)`.
    fn lower_monotonic_helper(
        &mut self,
        fn_name: &str,
        args: &[StanExpr],
        line: usize,
    ) -> Res<Expr> {
        let at = |r: Refusal| r.at(line);
        if args.len() != 2 {
            return refuse(
                format!("{fn_name} with {} argument(s)", args.len()),
                "expected 2 arguments `(scale, i)`",
            )
            .map_err(at);
        }
        let mut arg_vals = self.exprs(args, line)?.into_iter();
        let scale = coerce_fn_arg(
            fn_name,
            1,
            StanFnParam {
                base: StanBaseType::Vector,
                array_rank: 0,
            },
            arg_vals.next().expect("scale"),
        )
        .map_err(at)?;
        let idx = coerce_fn_arg(
            fn_name,
            2,
            StanFnParam {
                base: StanBaseType::Int,
                array_rank: 0,
            },
            arg_vals.next().expect("i"),
        )
        .map_err(at)?;
        if idx.depends_on_param() {
            return refuse(
                format!("{fn_name} index depending on parameters"),
                "monotonic category indices must be data or constants",
            )
            .map_err(at);
        }
        let scale_dims = scale.ty.dims();
        let [d_dim] = scale_dims.as_slice() else {
            return refuse(fn_name, "expected a 1D simplex/vector `scale`").map_err(at);
        };
        let d_dim = d_dim.clone();
        if let Some(k) = idx.const_int() {
            if k < 0 {
                return refuse(
                    format!("negative index {k} in {fn_name}"),
                    "monotonic index must be in `0..=rows(scale)`",
                )
                .map_err(at);
            }
            if k == 0 {
                return Ok(Expr::real(0.0));
            }
            let csum = functions::call("cumulative_sum", vec![scale], self.need).map_err(at)?;
            let picked = csum.at(0, Expr::int(i64::from(k))).map_err(at)?;
            return Expr::bin(BinOp::Mul, Expr::dim_size(d_dim), picked).map_err(at);
        }
        let csum = functions::call("cumulative_sum", vec![scale], self.need).map_err(at)?;
        let is_zero = Expr::bin(BinOp::Eq, idx.clone(), Expr::int(0)).map_err(at)?;
        // Guard the 1-based lookup index with `select(i == 0, 1, i)` so eager evaluation
        // never gathers at out-of-bounds `-1` when `i == 0`.
        let safe_idx = Expr::map("select", vec![is_zero.clone(), Expr::int(1), idx]).map_err(at)?;
        let picked = csum.at(0, safe_idx).map_err(at)?;
        let scaled = Expr::bin(BinOp::Mul, Expr::dim_size(d_dim), picked).map_err(at)?;
        Expr::map("select", vec![is_zero, Expr::real(0.0), scaled]).map_err(at)
    }

    /// Lowers a structurally-verified `zero_inflated_*` / `hurdle_*` `_lpmf` call in
    /// expression context (e.g., `generated quantities` `log_lik` or `log_mix`).
    #[allow(clippy::too_many_lines)]
    fn lower_zero_inflated_or_hurdle_expr(
        &mut self,
        fn_name: &str,
        spec: ZeroInflatedHurdleSpec,
        y: Expr,
        args: Vec<Expr>,
        line: usize,
    ) -> Res<Expr> {
        let at = |r: Refusal| r.at(line);
        let expected = match spec.count {
            CountKernelKind::Poisson | CountKernelKind::PoissonLog => 2,
            CountKernelKind::NegBin2 | CountKernelKind::NegBin2Log => 3,
        };
        if args.len() != expected {
            return refuse(
                format!("{fn_name} with {} argument(s)", 1 + args.len()),
                format!("expected {} argument(s)", 1 + expected),
            )
            .map_err(at);
        }
        let y = coerce_fn_arg(
            fn_name,
            1,
            StanFnParam {
                base: StanBaseType::Int,
                array_rank: 0,
            },
            y,
        )
        .map_err(at)?;
        let mut coerced = Vec::with_capacity(args.len());
        for (i, a) in args.into_iter().enumerate() {
            coerced.push(
                coerce_fn_arg(
                    fn_name,
                    i + 2,
                    StanFnParam {
                        base: StanBaseType::Real,
                        array_rank: 0,
                    },
                    a,
                )
                .map_err(at)?,
            );
        }
        let prob_arg = coerced.pop().expect("zi/hu arg");
        let bern_dist = match spec.zero_prob {
            ZeroProbLink::Prob => "bernoulli",
            ZeroProbLink::Logit => "bernoulli_logit",
        };
        let count_dist = match spec.count {
            CountKernelKind::Poisson => "poisson",
            CountKernelKind::PoissonLog => "poisson_log",
            CountKernelKind::NegBin2 => "neg_binomial_2",
            CountKernelKind::NegBin2Log => "neg_binomial_2_log",
        };
        let b1 = functions::lpmf(
            bern_dist,
            Expr::int(1),
            vec![prob_arg.clone()],
            self.need,
            false,
            &self.dims,
            self.in_generated_quantities,
        )
        .map_err(at)?;
        let b0 = functions::lpmf(
            bern_dist,
            Expr::int(0),
            vec![prob_arg],
            self.need,
            false,
            &self.dims,
            self.in_generated_quantities,
        )
        .map_err(at)?;
        let count0 = functions::lpmf(
            count_dist,
            Expr::int(0),
            coerced.clone(),
            self.need,
            false,
            &self.dims,
            self.in_generated_quantities,
        )
        .map_err(at)?;
        let count_y = functions::lpmf(
            count_dist,
            y.clone(),
            coerced,
            self.need,
            false,
            &self.dims,
            self.in_generated_quantities,
        )
        .map_err(at)?;
        let is_zero = Expr::bin(BinOp::Eq, y, Expr::int(0)).map_err(at)?;
        match spec.kind {
            ZeroModelKind::ZeroInflated => {
                let zero_branch = Expr::map(
                    "log_add_exp",
                    vec![b1, Expr::bin(BinOp::Add, b0.clone(), count0).map_err(at)?],
                )
                .map_err(at)?;
                let pos_branch = Expr::bin(BinOp::Add, b0, count_y).map_err(at)?;
                Expr::map("select", vec![is_zero, zero_branch, pos_branch]).map_err(at)
            }
            ZeroModelKind::Hurdle => {
                // `log(1 - P(Y = 0)) = log_diff_exp(0.0, log_p0)`.
                let log_1m_p0 =
                    Expr::map("log_diff_exp", vec![Expr::real(0.0), count0]).map_err(at)?;
                let pos_branch = Expr::bin(
                    BinOp::Sub,
                    Expr::bin(BinOp::Add, b0, count_y).map_err(at)?,
                    log_1m_p0,
                )
                .map_err(at)?;
                Expr::map("select", vec![is_zero, b1, pos_branch]).map_err(at)
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn integrate_ode_legacy(
        &mut self,
        call_name: &str,
        stiff: bool,
        args: &[StanExpr],
        line: usize,
    ) -> Res<Expr> {
        let at = |r: Refusal| r.at(line);
        if args.len() != 7 && args.len() != 10 {
            return refuse(
                format!("{call_name} with {} argument(s)", args.len()),
                "expected 7 or 10 arguments: `(ode_fn, y0, t0, ts, theta, x_r, x_i[, rel_tol, abs_tol, max_steps])`",
            )
            .map_err(at);
        }
        let StanExpr::Ident(fn_name) = strip_parens_expr(&args[0]) else {
            return refuse(
                call_name,
                "first argument must be the name of a pure ODE RHS function in `functions {}`",
            )
            .map_err(at);
        };
        if self.overloaded_functions.contains(fn_name) {
            return refuse(
                format!("overloaded ODE RHS function {fn_name}"),
                "the direct Stan importer does not resolve function overloads; give the ODE RHS a unique name",
            )
            .map_err(at);
        }
        let Some(fn_def) = self.pure_functions.get(fn_name).cloned() else {
            return refuse(
                format!("ODE RHS function {fn_name}"),
                "define the ODE RHS as a straight-line pure function in `functions {}`",
            )
            .map_err(at);
        };
        let expected_ode_sig = [
            StanFnParam {
                base: StanBaseType::Real,
                array_rank: 0,
            },
            StanFnParam {
                base: StanBaseType::Real,
                array_rank: 1,
            },
            StanFnParam {
                base: StanBaseType::Real,
                array_rank: 1,
            },
            StanFnParam {
                base: StanBaseType::Real,
                array_rank: 1,
            },
            StanFnParam {
                base: StanBaseType::Int,
                array_rank: 1,
            },
        ];
        if fn_def.params.len() != 5
            || fn_def
                .params
                .iter()
                .zip(expected_ode_sig)
                .any(|((_, pty), exp)| *pty != exp)
        {
            return refuse(
                format!("ODE RHS function {fn_name}"),
                "expected signature `(real t, array[] real y, array[] real theta, array[] real x_r, array[] int x_i)`",
            )
            .map_err(at);
        }
        let y0 = self.expr(&args[1], line)?;
        let t0 = self.expr(&args[2], line)?;
        let ts = self.expr(&args[3], line)?;
        let theta = coerce_fn_value(
            &format!("argument 5 (`theta`) of {call_name}"),
            fn_def.params[2].1,
            self.expr(&args[4], line)?,
        )
        .map_err(at)?;
        let is_empty_data_arg = |e: &StanExpr| -> bool {
            match strip_parens_expr(e) {
                StanExpr::Call { name, args }
                    if name == "rep_array"
                        && args.len() == 2
                        && matches!(strip_parens_expr(&args[1]), StanExpr::Num(n) if n.is_zero()) =>
                {
                    true
                }
                StanExpr::Literal { elements, .. } if elements.is_empty() => true,
                _ => false,
            }
        };
        let x_r = if is_empty_data_arg(&args[5]) {
            None
        } else {
            Some(
                coerce_fn_value(
                    &format!("argument 6 (`x_r`) of {call_name}"),
                    fn_def.params[3].1,
                    self.expr(&args[5], line)?,
                )
                .map_err(at)?,
            )
        };
        let x_i = if is_empty_data_arg(&args[6]) {
            None
        } else {
            Some(
                coerce_fn_value(
                    &format!("argument 7 (`x_i`) of {call_name}"),
                    fn_def.params[4].1,
                    self.expr(&args[6], line)?,
                )
                .map_err(at)?,
            )
        };
        let tols = if args.len() == 10 {
            let mut tol_vec = Vec::with_capacity(3);
            for tol in &args[7..10] {
                let tol_expr = self.expr(tol, line)?;
                if tol_expr.depends_on_param() {
                    return refuse(
                        format!("{call_name} tolerance depending on parameters"),
                        "ODE tolerances must be constants or data",
                    )
                    .map_err(at);
                }
                tol_vec.push(tol_expr);
            }
            if stiff {
                let [rt, at_e, ms]: [Expr; 3] = tol_vec.try_into().expect("checked len 3");
                Some([rt, at_e, ms])
            } else {
                self.warnings.push(format!(
                    "Line {line}: `{call_name}` explicit tolerances (`rel_tol`, `abs_tol`, `max_steps`) are not emitted; `.num` `ode_rk45` uses its built-in DOPRI5 tolerances."
                ));
                None
            }
        } else {
            None
        };
        let y0_dims = y0.ty.dims();
        let ts_dims = ts.ty.dims();
        let ([state_dim], [time_dim]) = (y0_dims.as_slice(), ts_dims.as_slice()) else {
            return refuse(
                format!("{call_name} shapes"),
                "expected 1D initial state `y0` and 1D time grid `ts`",
            )
            .map_err(at);
        };
        if !t0.ty.is_scalar() {
            return refuse(call_name, "initial time `t0` must be a scalar").map_err(at);
        }
        let time_var = format!("t_ode_{}", self.slice_counter);
        let state_var = format!("y_ode_{}", self.slice_counter);
        self.slice_counter += 1;

        let t_expr = Expr::new(
            Node::Var {
                name: time_var.clone(),
                kind: crate::expr::VarKind::Carry { param: false },
                range: crate::range::Range::ALL,
            },
            Ty::scalar(Scalar::Real),
        );
        let state_ty = Ty::new(Scalar::Real, vec![state_dim.clone()], Shape::Scalar);
        let state_expr = Expr::new(
            Node::Var {
                name: state_var.clone(),
                kind: crate::expr::VarKind::Carry { param: true },
                range: crate::range::Range::ALL,
            },
            state_ty.clone(),
        );

        let Some(ode_ret_ty) = fn_def.ret_ty else {
            return refuse(
                format!("void ODE RHS function {fn_name}"),
                "ODE RHS must return `array[] real`",
            )
            .map_err(at);
        };
        let bindings = vec![
            (fn_def.params[0].0.clone(), Name::Value(t_expr)),
            (fn_def.params[1].0.clone(), Name::Value(state_expr.clone())),
            (fn_def.params[2].0.clone(), Name::Value(theta)),
            (
                fn_def.params[3].0.clone(),
                match x_r {
                    Some(v) => Name::Value(v),
                    None => Name::Refused(
                        Refusal::new("empty x_r in ODE RHS", "x_r was passed as empty")
                            .at(fn_def.line),
                    ),
                },
            ),
            (
                fn_def.params[4].0.clone(),
                match x_i {
                    Some(v) => Name::Value(v),
                    None => Name::Refused(
                        Refusal::new("empty x_i in ODE RHS", "x_i was passed as empty")
                            .at(fn_def.line),
                    ),
                },
            ),
        ];
        let mut ode_local_types: BTreeMap<String, StanFnParam> = fn_def
            .params
            .iter()
            .map(|(n, ty)| (n.clone(), *ty))
            .collect();
        let rhs_raw = self.with_closed_fn_scope(bindings, |this| {
            for (lname, lty, lexpr) in &fn_def.locals {
                let raw = this.expr(lexpr, fn_def.line)?;
                let target_ty = lty.or_else(|| ode_local_types.get(lname).copied());
                let v = match target_ty {
                    Some(ty) => {
                        ode_local_types.insert(lname.clone(), ty);
                        coerce_fn_value(&format!("local `{lname}` in {}", fn_def.name), ty, raw)
                            .map_err(at)?
                    }
                    None => raw,
                };
                this.names.insert(lname.clone(), Name::Value(v));
            }
            let ret_expr = this.expr(&fn_def.ret, fn_def.line)?;
            coerce_fn_value(
                &format!("return value of ODE RHS {}", fn_def.name),
                ode_ret_ty,
                ret_expr,
            )
            .map_err(at)
        })?;
        let rhs = match rhs_raw.node {
            Node::VecLit(elems) if rhs_raw.ty.dims() == [state_dim.clone()] => {
                let mut call_args = Vec::with_capacity(elems.len() + 1);
                call_args.push(state_expr);
                call_args.extend(elems);
                Expr::new(Node::Call("vec_like", call_args), state_ty)
            }
            _ if rhs_raw.ty.dims() == [state_dim.clone()] => rhs_raw,
            _ => {
                return refuse(
                    format!("ODE RHS {fn_name} return shape"),
                    "ODE RHS must return a 1D vector/array matching `y0`'s length",
                )
                .map_err(at);
            }
        };
        let out_ty = Ty::new(
            Scalar::Real,
            vec![time_dim.clone(), state_dim.clone()],
            Shape::Scalar,
        );
        Ok(Expr::new(
            Node::UserOde(Box::new(UserOdeNode {
                stiff,
                y0,
                t0,
                ts,
                tols,
                time_var,
                state_var,
                rhs,
            })),
            out_ty,
        ))
    }

    /// Translates Stan's modern 2.24+ variadic ODE interface:
    /// `ode_{rk45,bdf}(ode_fn, y0, t0, ts, ...)` and
    /// `ode_{rk45,bdf}_tol(ode_fn, y0, t0, ts, rel_tol, abs_tol, max_steps, ...)`.
    #[allow(clippy::too_many_lines)]
    fn ode_modern(
        &mut self,
        call_name: &str,
        stiff: bool,
        has_tol: bool,
        args: &[StanExpr],
        line: usize,
    ) -> Res<Expr> {
        let at = |r: Refusal| r.at(line);
        let min_args = if has_tol { 7 } else { 4 };
        if args.len() < min_args {
            return refuse(
                format!("{call_name} with {} argument(s)", args.len()),
                if has_tol {
                    "expected at least 7 arguments: `(ode_fn, y0, t0, ts, rel_tol, abs_tol, max_steps, ...)`"
                } else {
                    "expected at least 4 arguments: `(ode_fn, y0, t0, ts, ...)`"
                },
            )
            .map_err(at);
        }
        let StanExpr::Ident(fn_name) = strip_parens_expr(&args[0]) else {
            return refuse(
                call_name,
                "first argument must be the name of a pure ODE RHS function in `functions {}`",
            )
            .map_err(at);
        };
        if self.overloaded_functions.contains(fn_name) {
            return refuse(
                format!("overloaded ODE RHS function {fn_name}"),
                "the direct Stan importer does not resolve function overloads; give the ODE RHS a unique name",
            )
            .map_err(at);
        }
        let Some(fn_def) = self.pure_functions.get(fn_name).cloned() else {
            return refuse(
                format!("ODE RHS function {fn_name}"),
                "define the ODE RHS as a straight-line pure function in `functions {}`",
            )
            .map_err(at);
        };
        let extra_args = &args[min_args..];
        if fn_def.params.len() != 2 + extra_args.len() {
            return refuse(
                format!("ODE RHS function {fn_name}"),
                format!(
                    "expected {} parameter(s) `(real t, vector y, ...)` matching `{call_name}` call, got {}",
                    2 + extra_args.len(),
                    fn_def.params.len()
                ),
            )
            .map_err(at);
        }
        let p0 = fn_def.params[0].1;
        let p1 = fn_def.params[1].1;
        if p0
            != (StanFnParam {
                base: StanBaseType::Real,
                array_rank: 0,
            })
            || !matches!(
                p1,
                StanFnParam {
                    base: StanBaseType::Vector,
                    array_rank: 0
                } | StanFnParam {
                    base: StanBaseType::Real,
                    array_rank: 1
                }
            )
        {
            return refuse(
                format!("ODE RHS function {fn_name}"),
                "expected first two parameters `(real t, vector y)`",
            )
            .map_err(at);
        }
        let y0 = self.expr(&args[1], line)?;
        let t0 = self.expr(&args[2], line)?;
        let ts = self.expr(&args[3], line)?;
        let tols = if has_tol {
            let mut tol_vec = Vec::with_capacity(3);
            for tol in &args[4..7] {
                let tol_expr = self.expr(tol, line)?;
                if tol_expr.depends_on_param() {
                    return refuse(
                        format!("{call_name} tolerance depending on parameters"),
                        "ODE tolerances must be constants or data",
                    )
                    .map_err(at);
                }
                tol_vec.push(tol_expr);
            }
            let [rt, at_e, ms]: [Expr; 3] = tol_vec.try_into().expect("checked len 3");
            Some([rt, at_e, ms])
        } else {
            None
        };
        let mut bound_extras = Vec::with_capacity(extra_args.len());
        for (idx, extra) in extra_args.iter().enumerate() {
            let (pname, pty) = &fn_def.params[2 + idx];
            let val = coerce_fn_value(
                &format!("extra argument `{pname}` of {call_name}"),
                *pty,
                self.expr(extra, line)?,
            )
            .map_err(at)?;
            bound_extras.push((pname.clone(), val));
        }

        let y0_dims = y0.ty.dims();
        let ts_dims = ts.ty.dims();
        let ([state_dim], [time_dim]) = (y0_dims.as_slice(), ts_dims.as_slice()) else {
            return refuse(
                format!("{call_name} shapes"),
                "expected 1D initial state `y0` and 1D time grid `ts`",
            )
            .map_err(at);
        };
        if !t0.ty.is_scalar() {
            return refuse(call_name, "initial time `t0` must be a scalar").map_err(at);
        }
        let time_var = format!("t_ode_{}", self.slice_counter);
        let state_var = format!("y_ode_{}", self.slice_counter);
        self.slice_counter += 1;

        let t_expr = Expr::new(
            Node::Var {
                name: time_var.clone(),
                kind: crate::expr::VarKind::Carry { param: false },
                range: crate::range::Range::ALL,
            },
            Ty::scalar(Scalar::Real),
        );
        let state_ty = Ty::vector(state_dim.clone());
        let state_expr = Expr::new(
            Node::Var {
                name: state_var.clone(),
                kind: crate::expr::VarKind::Carry { param: true },
                range: crate::range::Range::ALL,
            },
            state_ty.clone(),
        );

        let Some(ode_ret_ty) = fn_def.ret_ty else {
            return refuse(
                format!("void ODE RHS function {fn_name}"),
                "ODE RHS must return `vector`",
            )
            .map_err(at);
        };
        let mut bindings = Vec::with_capacity(2 + bound_extras.len());
        bindings.push((fn_def.params[0].0.clone(), Name::Value(t_expr)));
        bindings.push((fn_def.params[1].0.clone(), Name::Value(state_expr.clone())));
        for (pname, pval) in bound_extras {
            bindings.push((pname, Name::Value(pval)));
        }
        let mut ode_local_types: BTreeMap<String, StanFnParam> = fn_def
            .params
            .iter()
            .map(|(n, ty)| (n.clone(), *ty))
            .collect();
        let rhs_raw = self.with_closed_fn_scope(bindings, |this| {
            for (lname, lty, lexpr) in &fn_def.locals {
                let raw = this.expr(lexpr, fn_def.line)?;
                let target_ty = lty.or_else(|| ode_local_types.get(lname).copied());
                let v = match target_ty {
                    Some(ty) => {
                        ode_local_types.insert(lname.clone(), ty);
                        coerce_fn_value(&format!("local `{lname}` in {}", fn_def.name), ty, raw)
                            .map_err(at)?
                    }
                    None => raw,
                };
                this.names.insert(lname.clone(), Name::Value(v));
            }
            let ret_expr = this.expr(&fn_def.ret, fn_def.line)?;
            coerce_fn_value(
                &format!("return value of ODE RHS {}", fn_def.name),
                ode_ret_ty,
                ret_expr,
            )
            .map_err(at)
        })?;
        let rhs = match rhs_raw.node {
            Node::VecLit(elems) if rhs_raw.ty.dims() == [state_dim.clone()] => {
                let mut call_args = Vec::with_capacity(elems.len() + 1);
                call_args.push(state_expr);
                call_args.extend(elems);
                Expr::new(Node::Call("vec_like", call_args), state_ty)
            }
            _ if rhs_raw.ty.dims() == [state_dim.clone()] => rhs_raw,
            _ => {
                return refuse(
                    format!("ODE RHS {fn_name} return shape"),
                    "ODE RHS must return a 1D vector matching `y0`'s length",
                )
                .map_err(at);
            }
        };
        let out_ty = Ty::new(
            Scalar::Real,
            vec![time_dim.clone()],
            Shape::Vector(state_dim.clone()),
        );
        Ok(Expr::new(
            Node::UserOde(Box::new(UserOdeNode {
                stiff,
                y0,
                t0,
                ts,
                tols,
                time_var,
                state_var,
                rhs,
            })),
            out_ty,
        ))
    }

    /// Translates Stan's `algebra_solver` (Powell hybrid) and `algebra_solver_newton`:
    /// in Stan both functions share the exact 5-arg `(system_fn, y_guess, theta, x_r, x_i)` and
    /// 8-arg `(..., rel_tol, f_tol, max_steps)` overload signatures.
    #[allow(clippy::too_many_lines)]
    fn algebra_solver_stan(
        &mut self,
        call_name: &str,
        args: &[StanExpr],
        line: usize,
    ) -> Res<Expr> {
        let at = |r: Refusal| r.at(line);
        if args.len() != 5 && args.len() != 8 {
            return refuse(
                format!("{call_name} with {} argument(s)", args.len()),
                "expected 5 or 8 arguments: `(system_fn, y_guess, theta, x_r, x_i[, rel_tol, f_tol, max_steps])`",
            )
            .map_err(at);
        }
        let StanExpr::Ident(fn_name) = strip_parens_expr(&args[0]) else {
            return refuse(
                call_name,
                "first argument must be the name of a pure algebraic system function in `functions {}`",
            )
            .map_err(at);
        };
        if self.overloaded_functions.contains(fn_name) {
            return refuse(
                format!("overloaded algebraic system function {fn_name}"),
                "the direct Stan importer does not resolve function overloads; give the system function a unique name",
            )
            .map_err(at);
        }
        let Some(fn_def) = self.pure_functions.get(fn_name).cloned() else {
            return refuse(
                format!("algebraic system function {fn_name}"),
                "define the algebraic system as a straight-line pure function in `functions {}`",
            )
            .map_err(at);
        };
        let expected_sig = [
            StanFnParam {
                base: StanBaseType::Vector,
                array_rank: 0,
            },
            StanFnParam {
                base: StanBaseType::Vector,
                array_rank: 0,
            },
            StanFnParam {
                base: StanBaseType::Real,
                array_rank: 1,
            },
            StanFnParam {
                base: StanBaseType::Int,
                array_rank: 1,
            },
        ];
        if fn_def.params.len() != 4
            || fn_def
                .params
                .iter()
                .zip(expected_sig)
                .any(|((_, pty), exp)| *pty != exp)
        {
            return refuse(
                format!("algebraic system function {fn_name}"),
                "expected signature `(vector y, vector theta, array[] real x_r, array[] int x_i)`",
            )
            .map_err(at);
        }
        let y_guess = self.expr(&args[1], line)?;
        let theta = coerce_fn_value(
            &format!("argument 3 (`theta`) of {call_name}"),
            fn_def.params[1].1,
            self.expr(&args[2], line)?,
        )
        .map_err(at)?;
        let is_empty_data_arg = |e: &StanExpr| -> bool {
            match strip_parens_expr(e) {
                StanExpr::Call { name, args }
                    if name == "rep_array"
                        && args.len() == 2
                        && matches!(strip_parens_expr(&args[1]), StanExpr::Num(n) if n.is_zero()) =>
                {
                    true
                }
                StanExpr::Literal { elements, .. } if elements.is_empty() => true,
                _ => false,
            }
        };
        let x_r = if is_empty_data_arg(&args[3]) {
            None
        } else {
            Some(
                coerce_fn_value(
                    &format!("argument 4 (`x_r`) of {call_name}"),
                    fn_def.params[2].1,
                    self.expr(&args[3], line)?,
                )
                .map_err(at)?,
            )
        };
        let x_i = if is_empty_data_arg(&args[4]) {
            None
        } else {
            Some(
                coerce_fn_value(
                    &format!("argument 5 (`x_i`) of {call_name}"),
                    fn_def.params[3].1,
                    self.expr(&args[4], line)?,
                )
                .map_err(at)?,
            )
        };
        let tols = if args.len() == 8 {
            let mut tol_vec = Vec::with_capacity(3);
            for tol in &args[5..8] {
                let tol_expr = self.expr(tol, line)?;
                if tol_expr.depends_on_param() {
                    return refuse(
                        format!("{call_name} tolerance depending on parameters"),
                        "algebra_solver tolerances must be constants or data",
                    )
                    .map_err(at);
                }
                tol_vec.push(tol_expr);
            }
            let [rt, ft, ms]: [Expr; 3] = tol_vec.try_into().expect("checked len 3");
            Some([rt, ft, ms])
        } else {
            None
        };

        let y_dims = y_guess.ty.dims();
        let [state_dim] = y_dims.as_slice() else {
            return refuse(
                format!("{call_name} shapes"),
                "expected 1D initial guess `y_guess`",
            )
            .map_err(at);
        };
        let state_var = format!("y_alg_{}", self.slice_counter);
        self.slice_counter += 1;

        let state_ty = Ty::vector(state_dim.clone());
        let state_expr = Expr::new(
            Node::Var {
                name: state_var.clone(),
                kind: crate::expr::VarKind::Carry { param: true },
                range: crate::range::Range::ALL,
            },
            state_ty.clone(),
        );

        let Some(alg_ret_ty) = fn_def.ret_ty else {
            return refuse(
                format!("void algebraic system function {fn_name}"),
                "algebraic system function must return `vector`",
            )
            .map_err(at);
        };
        let bindings = vec![
            (fn_def.params[0].0.clone(), Name::Value(state_expr.clone())),
            (fn_def.params[1].0.clone(), Name::Value(theta)),
            (
                fn_def.params[2].0.clone(),
                match x_r {
                    Some(v) => Name::Value(v),
                    None => Name::Refused(
                        Refusal::new("empty x_r in algebra_solver", "x_r was passed as empty")
                            .at(fn_def.line),
                    ),
                },
            ),
            (
                fn_def.params[3].0.clone(),
                match x_i {
                    Some(v) => Name::Value(v),
                    None => Name::Refused(
                        Refusal::new("empty x_i in algebra_solver", "x_i was passed as empty")
                            .at(fn_def.line),
                    ),
                },
            ),
        ];
        let mut alg_local_types: BTreeMap<String, StanFnParam> = fn_def
            .params
            .iter()
            .map(|(n, ty)| (n.clone(), *ty))
            .collect();
        let res_raw = self.with_closed_fn_scope(bindings, |this| {
            for (lname, lty, lexpr) in &fn_def.locals {
                let raw = this.expr(lexpr, fn_def.line)?;
                let target_ty = lty.or_else(|| alg_local_types.get(lname).copied());
                let v = match target_ty {
                    Some(ty) => {
                        alg_local_types.insert(lname.clone(), ty);
                        coerce_fn_value(&format!("local `{lname}` in {}", fn_def.name), ty, raw)
                            .map_err(at)?
                    }
                    None => raw,
                };
                this.names.insert(lname.clone(), Name::Value(v));
            }
            let ret_expr = this.expr(&fn_def.ret, fn_def.line)?;
            coerce_fn_value(
                &format!("return value of algebraic system {}", fn_def.name),
                alg_ret_ty,
                ret_expr,
            )
            .map_err(at)
        })?;
        let residual = match res_raw.node {
            Node::VecLit(elems) if res_raw.ty.dims() == [state_dim.clone()] => {
                let mut call_args = Vec::with_capacity(elems.len() + 1);
                call_args.push(state_expr);
                call_args.extend(elems);
                Expr::new(Node::Call("vec_like", call_args), state_ty.clone())
            }
            _ if res_raw.ty.dims() == [state_dim.clone()] => res_raw,
            _ => {
                return refuse(
                    format!("algebraic system {fn_name} return shape"),
                    "algebraic system must return a 1D vector matching `y_guess`'s length",
                )
                .map_err(at);
            }
        };
        Ok(Expr::new(
            Node::UserAlgebra(Box::new(UserAlgebraNode {
                y_guess,
                tols,
                state_var,
                residual,
            })),
            state_ty,
        ))
    }

    fn scalar_fill(&mut self, name: &str, value: &StanExpr, line: usize) -> Res<Expr> {
        let value = self.expr(value, line)?;
        if value.ty.is_scalar() {
            return Ok(value);
        }
        refuse(name, "only a scalar can be repeated").map_err(|r| r.at(line))
    }

    /// Resolves a declared Stan type to named dimensions.
    pub(crate) fn declared_type(&mut self, decl: &StanDecl) -> Res<Ty> {
        let resolve = |dims: &mut DimTable, sizes: &[StanExpr]| {
            sizes
                .iter()
                .map(|s| dims.resolve(s).map_err(|r| r.at(decl.line)))
                .collect::<Res<Vec<Dim>>>()
        };
        let array = resolve(&mut self.dims, &decl.ty.array_dims)?;
        let sizes = resolve(&mut self.dims, &decl.ty.type_dims)?;
        type_of(&decl.ty, array, &sizes).ok_or_else(|| StanImportError::Parse {
            line: decl.line,
            message: format!("wrong number of sizes on `{}`", decl.name),
        })
    }
}

pub(crate) fn canonical_normalized_density_name(name: &str) -> Option<String> {
    if let Some(stem) = name.strip_suffix("_lupdf") {
        Some(format!("{stem}_lpdf"))
    } else {
        name.strip_suffix("_lupmf")
            .map(|stem| format!("{stem}_lpmf"))
    }
}

/// Validates that call argument `arg` matches the Stan parameter signature `param`
/// and promotes `int` arguments passed to a `real` (or `array[] real`) parameter
/// (preserving Stan's real-division semantics inside the inlined function body).
pub(crate) fn coerce_fn_arg(
    fn_name: &str,
    arg_pos: usize,
    param: StanFnParam,
    arg: Expr,
) -> Result<Expr, Refusal> {
    coerce_fn_value(
        &format!("argument {arg_pos} type mismatch in call to {fn_name}"),
        param,
        arg,
    )
}

fn coerce_fn_value(context: &str, param: StanFnParam, arg: Expr) -> Result<Expr, Refusal> {
    let mismatch = || {
        refuse(
            context.to_owned(),
            "value shape/type must match the declared Stan function type",
        )
    };
    if arg.ty.array.len() != param.array_rank {
        return mismatch();
    }
    match param.base {
        StanBaseType::Int => {
            if !matches!(arg.ty.shape, Shape::Scalar) || arg.ty.scalar != Scalar::Int {
                return mismatch();
            }
            Ok(arg)
        }
        StanBaseType::Real => {
            if !matches!(arg.ty.shape, Shape::Scalar)
                || !matches!(arg.ty.scalar, Scalar::Int | Scalar::Real)
            {
                return mismatch();
            }
            arg.promote_scalar(Scalar::Real)
        }
        StanBaseType::Vector | StanBaseType::SumToZeroVector | StanBaseType::UnitVector => {
            if !matches!(arg.ty.shape, Shape::Vector(_)) {
                return mismatch();
            }
            Ok(arg)
        }
        StanBaseType::RowVector => {
            if !matches!(arg.ty.shape, Shape::RowVector(_)) {
                return mismatch();
            }
            Ok(arg)
        }
        StanBaseType::Matrix
        | StanBaseType::CholeskyFactorCorr
        | StanBaseType::CholeskyFactorCov
        | StanBaseType::CovMatrix
        | StanBaseType::CorrMatrix => {
            if !matches!(arg.ty.shape, Shape::Matrix(..)) {
                return mismatch();
            }
            Ok(arg)
        }
        _ => mismatch(),
    }
}

/// The dimensions whose product is `rows(x)`, `cols(x)`, `size(x)` or
/// `num_elements(x)`.
fn counted_dims(function: &str, ty: &Ty) -> Result<Vec<Dim>, Refusal> {
    if function == "num_elements" || (function == "size" && ty.array.is_empty()) {
        return Ok(ty.dims());
    }
    if function == "size" {
        return Ok(ty.array[..1].to_vec());
    }
    let rows = function == "rows";
    Ok(match &ty.shape {
        _ if !ty.array.is_empty() => {
            return refuse(function, "it applies to vectors and matrices, not arrays");
        }
        Shape::Scalar => return refuse(function, "it applies to vectors and matrices"),
        Shape::Vector(d) if rows => vec![d.clone()],
        Shape::RowVector(d) if !rows => vec![d.clone()],
        Shape::Flat(r, c, _) if rows => vec![r.clone(), c.clone()],
        Shape::Vector(_) | Shape::RowVector(_) | Shape::Flat(..) => Vec::new(),
        Shape::Matrix(r, c) => vec![if rows { r.clone() } else { c.clone() }],
    })
}

fn type_of(ty: &StanType, array: Vec<Dim>, sizes: &[Dim]) -> Option<Ty> {
    let scalar = if ty.base == StanBaseType::Int {
        Scalar::Int
    } else {
        Scalar::Real
    };
    let shape = match (ty.base, sizes) {
        (StanBaseType::Int | StanBaseType::Real, []) => Shape::Scalar,
        (
            StanBaseType::Vector
            | StanBaseType::Simplex
            | StanBaseType::Ordered
            | StanBaseType::PositiveOrdered
            | StanBaseType::SumToZeroVector
            | StanBaseType::UnitVector,
            [d],
        ) => Shape::Vector(d.clone()),
        (StanBaseType::RowVector, [d]) => Shape::RowVector(d.clone()),
        (StanBaseType::Matrix | StanBaseType::CholeskyFactorCov, [r, c]) => {
            Shape::Matrix(r.clone(), c.clone())
        }
        (
            StanBaseType::CholeskyFactorCorr
            | StanBaseType::CovMatrix
            | StanBaseType::CorrMatrix
            | StanBaseType::CholeskyFactorCov,
            [d],
        ) => Shape::Matrix(d.clone(), d.clone()),
        _ => return None,
    };
    let mut out = Ty::new(scalar, array, shape);
    if ty.base == StanBaseType::CholeskyFactorCorr
        || (ty.base == StanBaseType::CholeskyFactorCov
            && (sizes.len() == 1 || (sizes.len() == 2 && sizes[0] == sizes[1])))
    {
        out.tri = Tri::Cholesky;
    }
    if ty.base == StanBaseType::Simplex {
        out.simplex = true;
    }
    if matches!(ty.base, StanBaseType::CovMatrix | StanBaseType::CorrMatrix) {
        out.symmetric = true;
    }
    Some(out)
}

fn strip_parens_expr(mut expr: &StanExpr) -> &StanExpr {
    while let StanExpr::Paren(inner) = expr {
        expr = inner;
    }
    expr
}

fn is_literal_one_expr(expr: &StanExpr) -> bool {
    matches!(strip_parens_expr(expr), StanExpr::Num(n) if n.is_one())
}

fn is_ident_expr(expr: &StanExpr, name: &str) -> bool {
    matches!(strip_parens_expr(expr), StanExpr::Ident(id) if id == name)
}

fn is_lag_one_expr(expr: &StanExpr, loop_var: &str) -> bool {
    matches!(
        strip_parens_expr(expr),
        StanExpr::Binary {
            op: StanBinOp::Sub,
            lhs,
            rhs,
        } if is_ident_expr(lhs, loop_var) && is_literal_one_expr(rhs)
    )
}

fn binary(op: StanBinOp, lhs: Expr, rhs: Expr, need: Need) -> Result<Expr, Refusal> {
    let op = match op {
        StanBinOp::Mul => return Expr::mul(lhs, rhs),
        StanBinOp::Div => return Expr::div(lhs, rhs),
        StanBinOp::IntDiv => return Expr::int_div(&lhs, &rhs),
        StanBinOp::Mod => {
            return refuse(
                "integer arithmetic",
                "`.num` has no `%`; pass the result as data",
            );
        }
        StanBinOp::Pow if !lhs.ty.is_scalar() || !rhs.ty.is_scalar() => {
            return refuse("matrix power", "use `.^` for elementwise powers");
        }
        StanBinOp::Pow | StanBinOp::ElPow => BinOp::Pow,
        StanBinOp::ElMul => BinOp::Mul,
        StanBinOp::ElDiv => BinOp::Div,
        StanBinOp::Add => BinOp::Add,
        StanBinOp::Sub => BinOp::Sub,
        StanBinOp::Eq => BinOp::Eq,
        StanBinOp::Ne => BinOp::Ne,
        StanBinOp::Lt => BinOp::Lt,
        StanBinOp::Le => BinOp::Le,
        StanBinOp::Gt => BinOp::Gt,
        StanBinOp::Ge => BinOp::Ge,
        StanBinOp::And => BinOp::And,
        StanBinOp::Or => BinOp::Or,
    };
    if op.is_comparison() && !(lhs.ty.is_scalar() && rhs.ty.is_scalar()) {
        return refuse("comparison of containers", "Stan compares scalars only");
    }
    if op.is_comparison() && !(lhs.is_defined(need) && rhs.is_defined(need)) {
        return refuse("comparison with a value that may be undefined", SKIPS_NAN);
    }
    Expr::bin(op, lhs, rhs)
}

/// Gives `value` the declared type, checking that the sizes agree.
pub(crate) fn assign(ty: &Ty, value: Expr) -> Result<Expr, Refusal> {
    let mut ty = ty.clone();
    ty.tri = ty.tri.max(value.ty.tri);
    ty.simplex = value.ty.simplex;
    if matches!(value.ty.shape, Shape::Flat(..)) || matches!(value.node, Node::Flat(_)) {
        return refuse(
            "storing to_vector(matrix)",
            "use the matrix directly, or call `to_vector` where the result is used",
        );
    }
    if value.any(&|n| matches!(n, Node::Slice { .. })) {
        return refuse(
            "assigning a masked slice",
            "declare the slice's length as a data dimension or use the slice directly in a sampling/target statement or reduction",
        );
    }
    if ty.dims() != value.ty.dims() {
        return refuse(
            "assignment between sizes",
            format!(
                "declared [{}] but the value is [{}]; use one size variable for both",
                ty.dims().join(", "),
                value.ty.dims().join(", ")
            ),
        );
    }
    Ok(Expr::new(value.node, ty))
}

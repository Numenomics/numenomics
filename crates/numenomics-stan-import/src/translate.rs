//! Scoped translation of Stan expressions into typed [`Expr`]s.

use crate::StanImportError;
use crate::ast::{
    StanBaseType, StanBinOp, StanDecl, StanExpr, StanIndex, StanNum, StanType, StanUnOp,
};
use crate::dims::DimTable;
use crate::expr::{BinOp, Dim, Expr, Node, Scalar, Shape, Tri, Ty};
use crate::functions::{self, SKIPS_NAN};
use crate::range::Need;
use crate::refusal::{Refusal, refuse};
use std::collections::{BTreeMap, BTreeSet};

type Res<T> = Result<T, StanImportError>;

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
    /// First element `x[1]` assigned before a `for (t in 2:T)` recurrence loop.
    RecurrenceInit {
        ty: Ty,
        decl: Box<StanDecl>,
        init: Expr,
    },
    /// `real lprior = 0;` followed only by `lprior += ...`.
    Accumulator,
    /// Its definition has no `.num` form; reading it reports why.
    Refused(StanImportError),
}

pub(crate) struct Translator {
    pub(crate) names: BTreeMap<String, Name>,
    pub(crate) dims: DimTable,
    /// Names from the `functions` block.
    pub(crate) functions: BTreeSet<String>,
    /// Names whose value was used.
    pub(crate) reads: BTreeSet<String>,
    /// What the expression being translated has to satisfy.
    pub(crate) need: Need,
    /// Active `(var_name, loop_var, carry_expr)` while translating a 1D recurrence step.
    pub(crate) recurrence_carry: Option<(String, String, Expr)>,
    /// Active loop-local element values `h[t]` for earlier non-recursive helpers in a 1D recurrence.
    pub(crate) recurrence_step_helpers: BTreeMap<String, (String, Expr)>,
}

impl Translator {
    pub(crate) fn expr(&mut self, expr: &StanExpr, line: usize) -> Res<Expr> {
        Ok(self.value(expr, line)?.into_number())
    }

    /// Like `expr`, but a comparison stays a truth value.
    fn condition(&mut self, expr: &StanExpr, line: usize) -> Res<Expr> {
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
                if let StanExpr::Ident(name) = base.as_ref()
                    && let [StanIndex::At(idx)] = indices.as_slice()
                {
                    if let Some((carry_var, loop_var, carry_expr)) = &self.recurrence_carry
                        && name == carry_var
                        && is_lag_one_expr(idx, loop_var)
                    {
                        self.reads.insert(name.clone());
                        return Ok(carry_expr.clone());
                    }
                    if let Some((loop_var, helper_expr)) = self.recurrence_step_helpers.get(name)
                        && is_ident_expr(idx, loop_var)
                    {
                        self.reads.insert(name.clone());
                        return Ok(helper_expr.clone());
                    }
                    if let Some(Name::RecurrenceInit { init, .. }) = self.names.get(name)
                        && is_literal_one_expr(idx)
                    {
                        self.reads.insert(name.clone());
                        return Ok(init.clone());
                    }
                }
                let mut out = self.expr(base, line)?;
                let mut axis = 0;
                for index in indices {
                    match index {
                        StanIndex::All => axis += 1,
                        StanIndex::Range => {
                            return refuse(
                                "index range",
                                "`.num` has no slices; pass the slice as its own data or parameter",
                            )
                            .map_err(at);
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
                Ok(out)
            }
            StanExpr::Call { name, args } => self.call(name, args, line),
            StanExpr::DistCall { name, value, args } => {
                self.check_not_user_defined(name, line)?;
                if let Some(dist) = name.strip_suffix("_cdf") {
                    let value = self.expr(value, line)?;
                    let args = self.exprs(args, line)?;
                    return functions::cdf(dist, value, args, self.need).map_err(at);
                }
                if let Some(dist) = name.strip_suffix("_lpdf") {
                    let value = self.expr(value, line)?;
                    let args = self.exprs(args, line)?;
                    return functions::lpdf(dist, value, args, self.need).map_err(at);
                }
                refuse(
                    format!("{name} inside an expression"),
                    "a density is supported as its own `target +=` term, optionally weighted, or as a scalar normalized `_lpdf` expression",
                )
                .map_err(at)
            }
        }
    }

    pub(crate) fn exprs(&mut self, exprs: &[StanExpr], line: usize) -> Res<Vec<Expr>> {
        exprs.iter().map(|e| self.expr(e, line)).collect()
    }

    fn ident(&mut self, name: &str, line: usize) -> Res<Expr> {
        self.reads.insert(name.to_owned());
        match self.names.get(name) {
            Some(Name::Value(value)) => Ok(value.clone()),
            Some(Name::Refused(err)) => Err(err.clone()),
            Some(Name::Declared { .. } | Name::RecurrenceInit { .. }) => refuse(
                format!("{name} used before it is assigned"),
                "assign the whole variable once, or every element in one `for` loop",
            )
            .map_err(|r| r.at(line)),
            Some(Name::Accumulator) => refuse(
                format!("reading accumulator {name}"),
                "a `+=` accumulator can only be added to `target`",
            )
            .map_err(|r| r.at(line)),
            None => Err(StanImportError::Parse {
                line,
                message: format!("unknown identifier `{name}`"),
            }),
        }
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

    fn call(&mut self, name: &str, args: &[StanExpr], line: usize) -> Res<Expr> {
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
            ("rows" | "cols" | "size" | "num_elements", [x]) => {
                let value = self.expr(x, line)?;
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
                functions::call(name, args, self.need).map_err(at)
            }
        }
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
        Shape::Flat(r, c) if rows => vec![r.clone(), c.clone()],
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
            | StanBaseType::PositiveOrdered,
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
        || (ty.base == StanBaseType::CholeskyFactorCov && sizes.len() == 1)
    {
        out.tri = Tri::Cholesky;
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
        StanBinOp::Mod | StanBinOp::IntDiv => {
            return refuse(
                "integer arithmetic",
                "`.num` has no `%` or `%/%`; pass the result as data",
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
    if matches!(value.ty.shape, Shape::Flat(..)) || matches!(value.node, Node::Flat(_)) {
        return refuse(
            "storing to_vector(matrix)",
            "use the matrix directly, or call `to_vector` where the result is used",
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

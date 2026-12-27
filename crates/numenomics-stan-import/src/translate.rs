//! Scoped translation of Stan expressions into typed [`Expr`]s.

use crate::StanImportError;
use crate::ast::{
    StanBaseType, StanBinOp, StanDecl, StanExpr, StanIndex, StanNum, StanType, StanUnOp,
};
use crate::dims::DimTable;
use crate::expr::{BinOp, Dim, Expr, Node, Scalar, Shape, Ty};
use crate::functions;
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
}

impl Translator {
    pub(crate) fn expr(&mut self, expr: &StanExpr, line: usize) -> Res<Expr> {
        let at = |refusal: Refusal| refusal.at(line);
        match expr {
            StanExpr::Num(StanNum::Int(n)) => Ok(Expr::int(*n)),
            StanExpr::Num(StanNum::Float(v)) => Ok(Expr::real(*v)),
            StanExpr::Paren(inner) => self.expr(inner, line),
            StanExpr::Ident(name) => self.ident(name, line),
            StanExpr::Unary { op, expr: inner } => {
                let arg = self.expr(inner, line)?;
                Ok(match op {
                    StanUnOp::Neg => Expr::neg(arg),
                    StanUnOp::Not => Expr::not(arg),
                })
            }
            StanExpr::Binary { op, lhs, rhs } => {
                let (lhs, rhs) = (self.expr(lhs, line)?, self.expr(rhs, line)?);
                binary(*op, lhs, rhs).map_err(at)
            }
            StanExpr::Transpose(inner) => self.expr(inner, line)?.transpose().map_err(at),
            StanExpr::Ternary {
                cond,
                then,
                otherwise,
            } => {
                let cond = self.expr(cond, line)?.into_bool();
                let args = vec![cond, self.expr(then, line)?, self.expr(otherwise, line)?];
                Expr::map("select", args).map_err(at)
            }
            StanExpr::Index { base, indices } => {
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
                let Some(dist) = name.strip_suffix("_cdf") else {
                    return refuse(
                        format!("{name} inside an expression"),
                        "a density is supported as its own `target +=` term, optionally weighted; `.num` has no density-valued expressions",
                    )
                    .map_err(at);
                };
                let value = self.expr(value, line)?;
                let args = self.exprs(args, line)?;
                functions::cdf(dist, value, args).map_err(at)
            }
        }
    }

    pub(crate) fn exprs(&mut self, exprs: &[StanExpr], line: usize) -> Res<Vec<Expr>> {
        exprs.iter().map(|e| self.expr(e, line)).collect()
    }

    fn ident(&self, name: &str, line: usize) -> Res<Expr> {
        match self.names.get(name) {
            Some(Name::Value(value)) => Ok(value.clone()),
            Some(Name::Refused(err)) => Err(err.clone()),
            Some(Name::Declared { .. }) => refuse(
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
                let dims = self.expr(x, line)?.ty.dims();
                let sizes: &[Dim] = match name {
                    "cols" => &dims[dims.len().saturating_sub(1)..],
                    "num_elements" => &dims,
                    _ => &dims[..dims.len().min(1)],
                };
                sizes.iter().try_fold(Expr::int(1), |acc, d| {
                    let size = Expr::dim_size(d.clone());
                    if acc.is_literal(1.0) {
                        Ok(size)
                    } else {
                        Expr::bin(BinOp::Mul, acc, size).map_err(at)
                    }
                })
            }
            _ => {
                let args = self.exprs(args, line)?;
                functions::call(name, args).map_err(at)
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
        (StanBaseType::Matrix, [r, c]) => Shape::Matrix(r.clone(), c.clone()),
        (StanBaseType::CholeskyFactorCorr, [d]) => Shape::Matrix(d.clone(), d.clone()),
        _ => return None,
    };
    let mut out = Ty::new(scalar, array, shape);
    out.chol = ty.base == StanBaseType::CholeskyFactorCorr;
    Some(out)
}

fn binary(op: StanBinOp, lhs: Expr, rhs: Expr) -> Result<Expr, Refusal> {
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
    Expr::bin(op, lhs, rhs)
}

/// Gives `value` the declared type, checking that the sizes agree.
pub(crate) fn assign(ty: &Ty, value: Expr) -> Result<Expr, Refusal> {
    let mut ty = ty.clone();
    ty.chol |= value.ty.chol;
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

//! Checks typed expressions against what `.num` can state, and prints them.
//!
//! [`Facts::check`] runs on every expression before anything is printed,
//! because two decisions are global: whether an integer data array is an
//! `index[D]`, and whether a dimension must be `seq`.

use crate::dims::DimTable;
use crate::expr::{BinOp, Dim, Expr, Node, Plate, VarKind};
use crate::range::Need;
use crate::refusal::{Refusal, refuse};
use std::collections::{BTreeMap, BTreeSet};

type Res<T> = Result<T, Refusal>;

/// What the expressions seen so far require from the model header.
#[derive(Debug, Clone, Default)]
pub(crate) struct Facts {
    pub(crate) dims: BTreeSet<Dim>,
    /// Dimensions whose order matters.
    pub(crate) seq: BTreeSet<Dim>,
    /// Integer data used as an index, and the dimension it indexes.
    pub(crate) index_of: BTreeMap<String, Dim>,
    /// Integer data used as a number.
    pub(crate) numbers: BTreeSet<String>,
    /// Smallest value of the loop over a dimension, where a surrounding
    /// `t == 1 ? ... : ...` rules out earlier ones.
    first: BTreeMap<Dim, i64>,
    /// Active enclosing `scan_all` dimensions (`.num` forbids nesting two scans over the same dim).
    scan_dims: BTreeSet<Dim>,
}

/// The integer data variable behind an index expression.
fn int_data(expr: &Expr) -> Option<(&str, &[Option<Expr>])> {
    match &expr.node {
        Node::Var {
            name,
            kind: VarKind::IntData,
            ..
        } => Some((name, &[])),
        Node::Index { base, subs } => match int_data(base) {
            Some((name, [])) => Some((name, subs)),
            _ => None,
        },
        _ => None,
    }
}

/// `a * t + b` as an affine integer expression over a loop variable (`a >= 1`).
pub(crate) fn affine_index(expr: &Expr) -> Option<(&Plate, i64, i64)> {
    match &expr.node {
        Node::Plate(p) => Some((p, 1, 0)),
        Node::Bin(BinOp::Mul, lhs, rhs) => match (&lhs.node, &rhs.node) {
            (Node::Int(a), Node::Plate(p)) | (Node::Plate(p), Node::Int(a)) if *a >= 1 => {
                Some((p, *a, 0))
            }
            _ => None,
        },
        Node::Bin(BinOp::Add, lhs, rhs) => match (affine_index(lhs), &rhs.node) {
            (Some((p, a, b)), Node::Int(c)) => Some((p, a, b.checked_add(*c)?)),
            _ => match (&lhs.node, affine_index(rhs)) {
                (Node::Int(c), Some((p, a, b))) => Some((p, a, b.checked_add(*c)?)),
                _ => None,
            },
        },
        Node::Bin(BinOp::Sub, lhs, rhs) => match (affine_index(lhs), &rhs.node) {
            (Some((p, a, b)), Node::Int(c)) => Some((p, a, b.checked_sub(*c)?)),
            _ => None,
        },
        _ => None,
    }
}

/// `t + c` / `t - c` as a signed offset from a loop variable.
pub(crate) fn lag(expr: &Expr) -> Option<(&Plate, i64)> {
    let (p, a, b) = affine_index(expr)?;
    (a == 1 && !matches!(expr.node, Node::Plate(_))).then_some((p, b))
}

/// A loop condition that sets the first iteration of one branch of a
/// conditional: `t == 1 ? _ : (t >= 2 here)`.
struct Guard<'a> {
    plate: &'a Plate,
    /// Whether the bound holds in the branch where the condition is true.
    when: bool,
    first: i64,
}

impl<'a> Guard<'a> {
    /// `first` is the first iteration that is possible around the conditional.
    fn of(cond: &'a Expr, known: &BTreeMap<Dim, i64>) -> Option<Self> {
        let Node::Bin(op, lhs, rhs) = &cond.node else {
            return None;
        };
        let (op, plate, k) = match (&lhs.node, &rhs.node) {
            (Node::Plate(p), Node::Int(k)) => (*op, p, *k),
            (Node::Int(k), Node::Plate(p)) => {
                let mirrored = match op {
                    BinOp::Lt => BinOp::Gt,
                    BinOp::Le => BinOp::Ge,
                    BinOp::Gt => BinOp::Lt,
                    BinOp::Ge => BinOp::Le,
                    same => *same,
                };
                (mirrored, p, *k)
            }
            _ => return None,
        };
        let now = known.get(&plate.dim).copied().unwrap_or(1);
        let (when, first) = match op {
            // Excluding one iteration helps only if it is the first.
            BinOp::Eq if k == now => (false, k + 1),
            BinOp::Ne if k == now => (true, k + 1),
            BinOp::Gt if k > 0 => (true, k + 1),
            BinOp::Le if k > 0 => (false, k + 1),
            BinOp::Ge if k > 1 => (true, k),
            BinOp::Lt if k > 1 => (false, k),
            _ => return None,
        };
        Some(Self {
            plate,
            when,
            first: first.max(now),
        })
    }
}

impl Facts {
    /// Checks `expr` as a value, recording what it needs.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn check(&mut self, expr: &Expr, dims: &DimTable) -> Res<()> {
        self.dims.extend(expr.ty.dims());
        if let Some((name, subs)) = int_data(expr) {
            self.numbers.insert(name.to_owned());
            if let Node::Index { base, .. } = &expr.node {
                self.check_subscripts(base.ty.dims(), subs, dims)?;
            }
            return Ok(());
        }
        match &expr.node {
            Node::Plate(p) => {
                self.seq.insert(p.dim.clone());
                self.dims.insert(p.dim.clone());
                Ok(())
            }
            Node::DimSize(d) => {
                self.dims.insert(d.clone());
                Ok(())
            }
            Node::Index { base, subs } => {
                self.check(base, dims)?;
                self.check_subscripts(base.ty.dims(), subs, dims)
            }
            Node::Map("select", args)
                if !expr.ty.is_scalar() && !args.iter().all(|a| a.is_defined(Need::Num)) =>
            {
                refuse(
                    "vector conditional with a branch that may be undefined",
                    "`.num` evaluates both branches of a vector `select`; assign the elements in a loop",
                )
            }
            Node::Map("select", args) if let Some(guard) = Guard::of(&args[0], &self.first) => {
                self.check(&args[0], dims)?;
                for (branch, arg) in [(true, &args[1]), (false, &args[2])] {
                    if branch == guard.when {
                        let before = self.first.insert(guard.plate.dim.clone(), guard.first);
                        let result = self.check(arg, dims);
                        match before {
                            Some(first) => self.first.insert(guard.plate.dim.clone(), first),
                            None => self.first.remove(&guard.plate.dim),
                        };
                        result?;
                    } else {
                        self.check(arg, dims)?;
                    }
                }
                Ok(())
            }
            // Bound in front of the statement, outside its conditionals.
            Node::Local { def, .. } => {
                let first = std::mem::take(&mut self.first);
                let result = self.check(def, dims);
                self.first = first;
                result
            }
            Node::Expand(inner, dim) => {
                self.dims.insert(dim.clone());
                self.check(inner, dims)
            }
            Node::VecLit(elems) => {
                if expr.ty.rank() != 1 {
                    return refuse(
                        "multi-dimensional literal",
                        "`.num` materializes 1D vector literals via `vec_like`; pass higher-rank constants as data",
                    );
                }
                for elem in elems {
                    self.check(elem, dims)?;
                }
                Ok(())
            }
            Node::Transpose(inner) | Node::Cholesky(inner) => self.check(inner, dims),
            Node::Call("scatter", args) if args.len() == 3 => {
                self.check(&args[0], dims)?;
                let dim = args[0].ty.dims()[0].clone();
                self.check_index(&args[1], &dim, dims)?;
                self.check(&args[2], dims)
            }
            Node::Flat(_) => refuse(
                "to_vector(matrix)",
                "it is supported as `to_vector(Z) ~ ...` and in the arguments of such a statement",
            ),
            Node::Scan {
                plate,
                init,
                step,
                select_init,
                ..
            } => {
                if self.scan_dims.contains(&plate.dim) {
                    return refuse(
                        format!("nested scan over the same dimension {}", plate.dim),
                        "`.num` forbids nesting two scans over the same dimension; use distinct dimension names for the two axes",
                    );
                }
                self.seq.insert(plate.dim.clone());
                self.dims.insert(plate.dim.clone());
                self.check(init, dims)?;
                let first_iter = if *select_init { 2 } else { 1 };
                let before = self.first.insert(plate.dim.clone(), first_iter);
                self.scan_dims.insert(plate.dim.clone());
                let result = self.check(step, dims);
                self.scan_dims.remove(&plate.dim);
                match before {
                    Some(first) => self.first.insert(plate.dim.clone(), first),
                    None => self.first.remove(&plate.dim),
                };
                result
            }
            Node::UserOde(ode) => {
                self.check(&ode.y0, dims)?;
                self.check(&ode.t0, dims)?;
                self.check(&ode.ts, dims)?;
                if let Some(tol_arr) = &ode.tols {
                    for te in tol_arr {
                        self.check(te, dims)?;
                    }
                }
                self.check(&ode.rhs, dims)
            }
            Node::UserAlgebra(alg) => {
                self.check(&alg.y_guess, dims)?;
                if let Some(tol_arr) = &alg.tols {
                    for te in tol_arr {
                        self.check(te, dims)?;
                    }
                }
                self.check(&alg.residual, dims)
            }
            Node::Comp { .. } => refuse(
                "whole use of a loop-assigned container",
                "its elements have no vectorized `.num` form",
            ),
            Node::Slice { .. } => refuse(
                "index range",
                "this slice cannot be materialized without an explicit dimension; use it in a sampling/target statement or reduction, or declare its size as data",
            ),
            _ => {
                let mut result = Ok(());
                expr.for_children(&mut |child| {
                    if result.is_ok() {
                        result = self.check(child, dims);
                    }
                });
                result
            }
        }
    }

    /// Checks `expr` as a 0-based category outcome over `dim`.
    pub(crate) fn check_category(&mut self, expr: &Expr, dim: &Dim, dims: &DimTable) -> Res<()> {
        self.check_index(expr, dim, dims).map(|_| ())
    }

    /// `.num` resolves `x[a, b]` one index at a time: a typed index picks the
    /// first axis with its dimension, an integer picks the leading axis.
    /// Refuses when that differs from Stan's positional rule.
    fn check_subscripts(
        &mut self,
        mut base_dims: Vec<Dim>,
        subs: &[Option<Expr>],
        dims: &DimTable,
    ) -> Res<()> {
        let mut axis = 0;
        for sub in subs {
            let Some(idx) = sub else {
                axis += 1;
                continue;
            };
            let dim = base_dims[axis].clone();
            let typed = self.check_index(idx, &dim, dims)?;
            let picked = if typed {
                base_dims.iter().position(|d| *d == dim)
            } else {
                Some(0)
            };
            if picked != Some(axis) {
                return refuse(
                    "column index",
                    "`.num` would select a different axis here; use a loop over the rows",
                );
            }
            if let Some(kept) = idx.ty.dims().pop() {
                base_dims[axis] = kept;
                axis += 1;
            } else {
                base_dims.remove(axis);
            }
        }
        Ok(())
    }

    /// Returns whether the index carries its dimension in its `.num` type.
    fn check_index(&mut self, idx: &Expr, dim: &Dim, dims: &DimTable) -> Res<bool> {
        if let Node::Local { def, .. } = &idx.node {
            return self.check_index(def, dim, dims);
        }
        if let Some((name, subs)) = int_data(idx) {
            if let Some(other) = self.index_of.insert(name.to_owned(), dim.clone())
                && other != *dim
            {
                return refuse(
                    format!("index variable {name}"),
                    format!(
                        "it indexes both `{other}` and `{dim}`; pass a separate array for each"
                    ),
                );
            }
            if let Node::Index { base, .. } = &idx.node {
                self.check_subscripts(base.ty.dims(), subs, dims)?;
            }
            return Ok(true);
        }
        match &idx.node {
            Node::Plate(p) if p.dim == *dim => return Ok(true),
            Node::Int(n) => {
                if *n < 1 {
                    return refuse(
                        "out-of-bounds index",
                        format!("Stan indices are 1-based; index {n} must be >= 1"),
                    );
                }
                if let Some(len) = dims.static_size(dim)
                    && usize::try_from(*n).is_ok_and(|pos| pos > len)
                {
                    return refuse(
                        "out-of-bounds index",
                        format!("index {n} exceeds static dimension size {len}"),
                    );
                }
            }
            _ if let Some((plate, a, b)) = affine_index(idx) => {
                let first = self.first.get(&plate.dim).copied().unwrap_or(1);
                if a.saturating_mul(first).saturating_add(b) < 1 {
                    return refuse(
                        "lag before the first element",
                        "guard it with the loop variable, for example `t == 1 ? start : x[t - 1]`",
                    );
                }
                self.seq.insert(plate.dim.clone());
                self.dims.insert(plate.dim.clone());
            }
            Node::Map("select", args)
                if args.len() == 3
                    && idx.ty.is_scalar()
                    && idx.ty.scalar == crate::expr::Scalar::Int
                    && !idx.depends_on_param() =>
            {
                self.check(idx, dims)?;
            }
            _ => {
                return refuse(
                    "index expression",
                    "an index must be a loop variable, a lag or affine index such as `t - 1` or `2 * k - 1`, a literal, or integer data",
                );
            }
        }
        self.seq.insert(dim.clone());
        Ok(false)
    }
}

/// Binding strengths of the `.num` grammar.
mod prec {
    pub(super) const OR: u8 = 1;
    pub(super) const AND: u8 = 3;
    pub(super) const COMPARE: u8 = 5;
    pub(super) const ADD: u8 = 7;
    pub(super) const MUL: u8 = 9;
    pub(super) const MATMUL: u8 = 11;
    pub(super) const NEG: u8 = 13;
    pub(super) const POW: u8 = 15;
    pub(super) const ATOM: u8 = 20;
}

/// A loop-local variable bound in an open plate.
#[derive(Debug)]
pub(crate) struct BoundLocal {
    pub(crate) name: String,
    pub(crate) def: Expr,
    pub(crate) printed: String,
}

/// Prints checked expressions as `.num` text.
#[derive(Debug)]
pub(crate) struct Renderer<'a> {
    pub(crate) dims: &'a DimTable,
    /// Integer data declared as `index[D]`, hence stored 0-based.
    pub(crate) index_types: &'a BTreeMap<String, Dim>,
    pub(crate) locals: Vec<BoundLocal>,
}

impl Renderer<'_> {
    pub(crate) fn value(&self, expr: &Expr) -> String {
        self.print(expr).0
    }

    pub(crate) fn list(&self, exprs: &[Expr]) -> String {
        let items: Vec<String> = exprs.iter().map(|e| self.value(e)).collect();
        items.join(", ")
    }

    fn at_least(&self, expr: &Expr, min: u8) -> String {
        let (text, prec) = self.print(expr);
        if prec < min {
            format!("({text})")
        } else {
            text
        }
    }

    fn infix(&self, lhs: &Expr, op: &str, rhs: &Expr, prec: u8) -> (String, u8) {
        let l = self.at_least(lhs, prec);
        let r = self.at_least(rhs, prec + 1);
        (format!("{l} {op} {r}"), prec)
    }

    #[allow(clippy::too_many_lines)]
    fn print(&self, expr: &Expr) -> (String, u8) {
        let call = |name: &str, args: String| (format!("{name}({args})"), prec::ATOM);
        if let Some((name, _)) = int_data(expr) {
            if self.dims.is_data_dim(name) {
                return call("sum", format!("ones({name})"));
            }
            let raw = self.raw_int_data(expr);
            return if self.index_types.contains_key(name) {
                (format!("{raw} + 1"), prec::ADD)
            } else {
                (raw, prec::ATOM)
            };
        }
        match &expr.node {
            Node::Int(n) => (n.to_string(), prec::ATOM),
            Node::Real(v) => (real_literal(*v), prec::ATOM),
            Node::Var { name, .. } => (name.clone(), prec::ATOM),
            Node::Plate(p) => (format!("{} + 1", p.var), prec::ADD),
            Node::DimSize(d) => match self.dims.static_size(d) {
                Some(n) => (n.to_string(), prec::ATOM),
                None => call("sum", format!("ones({d})")),
            },
            Node::Neg(a) => (format!("-{}", self.at_least(a, prec::NEG)), prec::NEG),
            Node::Not(a) => (format!("!{}", self.at_least(a, prec::NEG)), prec::NEG),
            Node::Bin(op, lhs, rhs) => self.print_bin(*op, lhs, rhs),
            Node::MatMul { lhs, rhs, dot } => {
                if *dot {
                    call("dot", format!("{}, {}", self.value(lhs), self.value(rhs)))
                } else {
                    self.infix(lhs, "@", rhs, prec::MATMUL)
                }
            }
            Node::Call("scatter", args) if args.len() == 3 => call(
                "scatter",
                format!(
                    "{}, {}, {}",
                    self.value(&args[0]),
                    self.index(&args[1]),
                    self.value(&args[2])
                ),
            ),
            Node::Map(op, args) | Node::Call(op, args) | Node::Kernel(op, args) => {
                call(op, self.list(args))
            }
            Node::Transpose(inner) => call("transpose", self.value(inner)),
            Node::Reduce(op, a) | Node::Whole(op, a) => call(op, self.value(a)),
            Node::Fill(value, dims) => {
                let dims_text = dims.join(", ");
                if value.is_literal(0.0) {
                    call("zeros", dims_text)
                } else if value.is_literal(1.0) {
                    call("ones", dims_text)
                } else if dims.len() == 1 {
                    call("expand", format!("{}, {dims_text}", self.value(value)))
                } else {
                    let v = self.at_least(value, prec::MUL);
                    (format!("{v} * ones({dims_text})"), prec::MUL)
                }
            }
            Node::Expand(inner, dim) => call("expand", format!("{}, {dim}", self.value(inner))),
            Node::VecLit(elems) => {
                let dim = &expr.ty.dims()[0];
                call("vec_like", format!("zeros({dim}), {}", self.list(elems)))
            }
            Node::Index { base, subs } => {
                let base = self.at_least(base, prec::ATOM);
                (self.subscripts(base, subs), prec::ATOM)
            }
            Node::Diag(v, dim) => {
                let v_text = self.value(v);
                if v.ty.is_scalar() {
                    call("diag", format!("{v_text}, {dim}"))
                } else {
                    call("diag", v_text)
                }
            }
            Node::Dense(a) => call("dense", self.value(a)),
            Node::Local { name, def } => match self.local(name, def) {
                Some(printed) => (printed.to_owned(), prec::ATOM),
                // Outside the plate that binds it, write the definition out.
                None => self.print(def),
            },
            Node::Scan {
                plate,
                init,
                carry,
                step,
                select_init,
            } => {
                let init_s = self.value(init);
                let step_s = self.value(step);
                let body = if *select_init {
                    let init_branch = if init.ty.is_scalar() {
                        init_s.as_str()
                    } else {
                        carry.as_str()
                    };
                    format!("select({} == 0, {}, {})", plate.var, init_branch, step_s)
                } else {
                    step_s
                };
                (
                    format!(
                        "scan_all {} in {} init {} with |{}| {{ {} }}",
                        plate.var, plate.dim, init_s, carry, body
                    ),
                    prec::ATOM,
                )
            }
            Node::UserOde(ode) => {
                let kw = match (ode.stiff, ode.tols.is_some()) {
                    (true, true) => "ode_bdf_tol",
                    (true, false) => "ode_bdf",
                    (false, true) => "ode_rk45_tol",
                    (false, false) => "ode_rk45",
                };
                let tol_suffix = match &ode.tols {
                    Some([rt, at, ms]) => {
                        format!(
                            ", {}, {}, {}",
                            self.value(rt),
                            self.value(at),
                            self.value(ms)
                        )
                    }
                    None => String::new(),
                };
                (
                    format!(
                        "{kw}({}, {}, {}{tol_suffix}) with |{}, {}| {{ {} }}",
                        self.value(&ode.y0),
                        self.value(&ode.t0),
                        self.value(&ode.ts),
                        ode.time_var,
                        ode.state_var,
                        self.value(&ode.rhs)
                    ),
                    prec::ATOM,
                )
            }
            Node::UserAlgebra(alg) => {
                let tol_suffix = match &alg.tols {
                    Some([rt, ft, ms]) => {
                        format!(
                            ", {}, {}, {}",
                            self.value(rt),
                            self.value(ft),
                            self.value(ms)
                        )
                    }
                    None => String::new(),
                };
                (
                    format!(
                        "algebra_solver({}{tol_suffix}) with |{}| {{ {} }}",
                        self.value(&alg.y_guess),
                        alg.state_var,
                        self.value(&alg.residual)
                    ),
                    prec::ATOM,
                )
            }
            Node::Cholesky(inner) => (format!("cholesky({})", self.value(inner)), prec::ATOM),
            Node::Flat(_) | Node::Comp { .. } | Node::Slice { .. } => {
                unreachable!("`Facts::check` refuses this node: {expr:?}")
            }
        }
    }

    fn print_bin(&self, op: BinOp, lhs: &Expr, rhs: &Expr) -> (String, u8) {
        let (text, prec) = match op {
            BinOp::Add => ("+", prec::ADD),
            BinOp::Sub => ("-", prec::ADD),
            BinOp::Mul => ("*", prec::MUL),
            BinOp::Div => ("/", prec::MUL),
            BinOp::Pow => ("^", prec::POW),
            BinOp::Eq => ("==", prec::COMPARE),
            BinOp::Ne => ("!=", prec::COMPARE),
            BinOp::Lt => ("<", prec::COMPARE),
            BinOp::Le => ("<=", prec::COMPARE),
            BinOp::Gt => (">", prec::COMPARE),
            BinOp::Ge => (">=", prec::COMPARE),
            BinOp::And => ("&&", prec::AND),
            BinOp::Or => ("||", prec::OR),
        };
        // `t == 1` prints as `t == 0`, the form that guards `x[t - 1]`.
        if op.is_comparison() {
            match (&lhs.node, &rhs.node) {
                (Node::Plate(p), Node::Int(k)) => {
                    return (format!("{} {text} {}", p.var, k - 1), prec);
                }
                (Node::Int(k), Node::Plate(p)) => {
                    return (format!("{} {text} {}", k - 1, p.var), prec);
                }
                _ => {}
            }
        }
        if op == BinOp::Pow {
            // Right-associative.
            let l = self.at_least(lhs, prec::POW + 1);
            let r = self.at_least(rhs, prec::POW);
            return (format!("{l} ^ {r}"), prec);
        }
        self.infix(lhs, text, rhs, prec)
    }

    fn local(&self, name: &str, def: &Expr) -> Option<&str> {
        self.locals
            .iter()
            .rev()
            .find(|l| l.name == name && l.def == *def)
            .map(|l| l.printed.as_str())
    }

    /// Prints an `int_data` variable or indexed access verbatim without shifting its value.
    fn raw_int_data(&self, expr: &Expr) -> String {
        match &expr.node {
            Node::Var { name, .. } => name.clone(),
            Node::Index { base, subs } => self.subscripts(self.raw_int_data(base), subs),
            _ => unreachable!("called only on `int_data` expressions"),
        }
    }

    /// Prints `expr` as a 0-based `int` (coercing `index[D]` and plate variables via `+ 0`
    /// so `select(cond, a, b)` branches always share `.num` `Dtype::Int`).
    fn index_as_int(&self, expr: &Expr) -> String {
        if let Some((name, _)) = int_data(expr) {
            let raw = self.raw_int_data(expr);
            return if self.index_types.contains_key(name) {
                format!("{raw} + 0")
            } else {
                format!("{raw} - 1")
            };
        }
        match &expr.node {
            Node::Plate(p) => format!("{} + 0", p.var),
            Node::Local { def, .. } => self.index_as_int(def),
            _ => self.index(expr),
        }
    }

    /// Prints `expr` as a 0-based index.
    pub(crate) fn index(&self, expr: &Expr) -> String {
        if let Some((name, _)) = int_data(expr) {
            let raw = self.raw_int_data(expr);
            return if self.index_types.contains_key(name) {
                raw
            } else {
                format!("{raw} - 1")
            };
        }
        match &expr.node {
            Node::Plate(p) => p.var.clone(),
            Node::Int(n) => (n - 1).to_string(),
            Node::Var { name, .. } => name.clone(),
            Node::Local { def, .. } => self.index(def),
            Node::Index { base, subs } => self.subscripts(self.index(base), subs),
            Node::Map("select", args) if args.len() == 3 => format!(
                "select({}, {}, {})",
                self.value(&args[0]),
                self.index_as_int(&args[1]),
                self.index_as_int(&args[2])
            ),
            _ => {
                if let Some((plate, a, b)) = affine_index(expr) {
                    let var = &plate.var;
                    // Convert 1-based Stan `a * (p_0 + 1) + b` to 0-based `.num`: `a * p_0 + (a + b - 1)`.
                    let c0 = a + b - 1;
                    if a == 1 {
                        match c0 {
                            // Keep `+ 0` explicitly so `Index(other_dim) + 0` has `Dtype::Int`
                            // when indexing across a different `seq` dimension.
                            0 => format!("{var} + 0"),
                            o if o < 0 => format!("{var} - {}", o.unsigned_abs()),
                            o => format!("{var} + {o}"),
                        }
                    } else {
                        match c0 {
                            0 => format!("{a} * {var}"),
                            o if o < 0 => format!("{a} * {var} - {}", o.unsigned_abs()),
                            o => format!("{a} * {var} + {o}"),
                        }
                    }
                } else {
                    format!("{} - 1", self.at_least(expr, prec::ADD))
                }
            }
        }
    }

    fn subscripts(&self, base: String, subs: &[Option<Expr>]) -> String {
        let subs: Vec<String> = subs.iter().flatten().map(|s| self.index(s)).collect();
        if subs.is_empty() {
            base
        } else {
            format!("{base}[{}]", subs.join(", "))
        }
    }
}

/// `.num` needs a digit on both sides of the point, which `Debug` guarantees;
/// integral values print as integers.
fn real_literal(v: f64) -> String {
    if v.fract() == 0.0 && v.abs() < 1e15 {
        format!("{v}")
    } else {
        format!("{v:?}")
    }
}

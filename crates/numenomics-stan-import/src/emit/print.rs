use super::syntax::{is_one, is_zero};
use super::{Density, Emitter, Frame, Leaf, LeafKind, Modifier, Res, Support, collect_names};
use crate::StanImportError;
use crate::ast::{StanBaseType, StanDecl, StanExpr, StanNum};
use crate::dims::{DimAtom, LinearForm};
use crate::expr::{BinOp, Dim, Expr, Node, Plate, Scalar, Shape, Ty};
use crate::order::topological;
use crate::refusal::{Refusal, refuse};
use crate::render::{BoundLocal, Renderer};
use crate::translate::Name;
use numenomics_model::DistFamily;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

impl Emitter {
    // ---- Printing ---------------------------------------------------------

    /// Topological order of the leaves, or the cycle that prevents one.
    fn ordered_leaves(&self) -> Res<Vec<&Leaf>> {
        let definers: BTreeMap<&str, usize> = self
            .leaves
            .iter()
            .enumerate()
            .filter_map(|(i, leaf)| leaf.defines().map(|name| (name, i)))
            .collect();
        let deps: Vec<BTreeSet<usize>> = self
            .leaves
            .iter()
            .map(|leaf| {
                let uses = leaf.uses();
                uses.iter()
                    .filter_map(|n| definers.get(n).copied())
                    .collect()
            })
            .collect();
        match topological(&deps) {
            Ok(order) => Ok(order.into_iter().map(|i| &self.leaves[i]).collect()),
            Err(cycle) => {
                let mut names: Vec<&str> = cycle
                    .iter()
                    .filter_map(|&i| self.leaves[i].defines())
                    .collect();
                names.extend(names.first().copied());
                let line = cycle.iter().map(|&i| self.leaves[i].line).min();
                refuse(
                    format!("cyclic dependency {}", names.join(" -> ")),
                    "each parameter needs a prior that does not depend on itself; factor the joint density, or write the log density of one term as a formula in `target +=`",
                )
                .map_err(|r| r.at(line.unwrap_or(1)))
            }
        }
    }

    /// Removes bindings that neither the density nor an `emit` reads.
    fn drop_unused_bindings(&mut self, emits: &[(String, Expr)]) {
        let is_binding = |leaf: &Leaf| matches!(leaf.kind, LeafKind::Bind { .. });
        let mut live: BTreeSet<String> = BTreeSet::new();
        for (_, value) in emits {
            let mut names = BTreeSet::new();
            collect_names(value, &mut names);
            live.extend(names.into_iter().map(str::to_owned));
        }
        // A binding only reads names that were bound before it.
        for leaf in self.leaves.iter().rev().filter(|l| !is_binding(l)) {
            live.extend(leaf.uses().into_iter().map(str::to_owned));
        }
        for leaf in self.leaves.iter().rev().filter(|l| is_binding(l)) {
            if leaf.defines().is_some_and(|name| live.contains(name)) {
                live.extend(leaf.uses().into_iter().map(str::to_owned));
            }
        }
        self.leaves
            .retain(|leaf| !is_binding(leaf) || leaf.defines().is_some_and(|n| live.contains(n)));
    }

    /// Emits zero-parameter runtime equality guards
    /// `potential() += log(select(sum(ones(D)) == rhs, 1, 0))` for:
    /// 1. used dimensions whose linear form mentions a constant-indexed 1D integer
    ///    data array (such as `knots_1[1]` or `Jmo[1]`),
    /// 2. used derived `max(a, b)` / `min(a, b)` dimensions (such as `max_lag = max(Kar, Kma)`), and
    /// 3. dynamic `data` dimensions unified equal to another canonical `data`
    ///    dimension (`sum(ones(D_alias)) == sum(ones(D_canon))`).
    fn emit_dim_guards(&mut self) -> Res<()> {
        let indexed = self.scope.dims.indexed_guard_entries(&self.facts.dims);
        let extrema = self.scope.dims.extrema_guard_entries(&self.facts.dims);
        let unified = self.scope.dims.unified_data_guard_entries();
        let mut guards = Vec::with_capacity(indexed.len() + extrema.len() + unified.len());
        for (dim_name, form) in indexed {
            let rhs = self.linear_form_expr(&form)?;
            let valid = Expr::bin(BinOp::Eq, Expr::dim_size(dim_name), rhs).map_err(|r| r.at(1))?;
            let indicator = Expr::map("select", vec![valid, Expr::real(1.0), Expr::real(0.0)])
                .map_err(|r| r.at(1))?;
            let guard_expr = Expr::map1("log", indicator);
            self.facts.check(&guard_expr).map_err(|r| r.at(1))?;
            guards.push(self.leaf(Vec::new(), LeafKind::Potential(guard_expr), 1));
        }
        for (dim_name, is_max, lhs_form, rhs_form) in extrema {
            let lhs = self.linear_form_expr(&lhs_form)?;
            let rhs = self.linear_form_expr(&rhs_form)?;
            let cmp = if is_max { BinOp::Ge } else { BinOp::Le };
            let cond = Expr::bin(cmp, lhs.clone(), rhs.clone()).map_err(|r| r.at(1))?;
            let expected = Expr::map("select", vec![cond, lhs, rhs]).map_err(|r| r.at(1))?;
            let valid =
                Expr::bin(BinOp::Eq, Expr::dim_size(dim_name), expected).map_err(|r| r.at(1))?;
            let indicator = Expr::map("select", vec![valid, Expr::real(1.0), Expr::real(0.0)])
                .map_err(|r| r.at(1))?;
            let guard_expr = Expr::map1("log", indicator);
            self.facts.check(&guard_expr).map_err(|r| r.at(1))?;
            guards.push(self.leaf(Vec::new(), LeafKind::Potential(guard_expr), 1));
        }
        for (alias_dim, target_dim) in unified {
            let valid = Expr::bin(
                BinOp::Eq,
                Expr::dim_size(alias_dim),
                Expr::dim_size(target_dim),
            )
            .map_err(|r| r.at(1))?;
            let indicator = Expr::map("select", vec![valid, Expr::real(1.0), Expr::real(0.0)])
                .map_err(|r| r.at(1))?;
            let guard_expr = Expr::map1("log", indicator);
            self.facts.check(&guard_expr).map_err(|r| r.at(1))?;
            guards.push(self.leaf(Vec::new(), LeafKind::Potential(guard_expr), 1));
        }
        if !guards.is_empty() {
            self.leaves.splice(0..0, guards);
        }
        Ok(())
    }

    pub(super) fn linear_form_expr(&self, form: &LinearForm) -> Res<Expr> {
        let at = |r: Refusal| r.at(1);
        let mut acc: Option<Expr> = None;
        let combine = |acc: Option<Expr>, negative: bool, term: Expr| -> Result<Expr, Refusal> {
            match (acc, negative) {
                (None, false) => Ok(term),
                (None, true) => Ok(Expr::neg(term)),
                (Some(prev), false) => Expr::bin(BinOp::Add, prev, term),
                (Some(prev), true) => Expr::bin(BinOp::Sub, prev, term),
            }
        };
        for sign in [1_i64, -1_i64] {
            for (atom, coef) in form.terms().filter(|(_, c)| c.signum() == sign) {
                let base_expr = match atom {
                    DimAtom::Var(name) => match self.scope.names.get(name) {
                        Some(Name::Value(val)) => val.clone(),
                        Some(Name::Refused(err)) => return Err(err.clone()),
                        _ => {
                            return refuse(
                                format!("missing integer data `{name}`"),
                                "size expression references an unavailable data variable",
                            )
                            .map_err(at);
                        }
                    },
                    DimAtom::Indexed { array, index } => {
                        let arr_expr = match self.scope.names.get(array) {
                            Some(Name::Value(val)) => val.clone(),
                            Some(Name::Refused(err)) => return Err(err.clone()),
                            _ => {
                                return refuse(
                                    format!("missing integer data array `{array}`"),
                                    "indexed size references an unavailable data array",
                                )
                                .map_err(at);
                            }
                        };
                        let Ok(idx_i64) = i64::try_from(*index) else {
                            return refuse(
                                format!("indexed size `{array}[{index}]`"),
                                "index exceeds integer range",
                            )
                            .map_err(at);
                        };
                        arr_expr.at(0, Expr::int(idx_i64)).map_err(at)?
                    }
                };
                let Some(mag) = coef.checked_abs() else {
                    return refuse(
                        "size expression overflow",
                        "size coefficient overflowed i64",
                    )
                    .map_err(at);
                };
                let term = if mag == 1 {
                    base_expr
                } else {
                    Expr::bin(BinOp::Mul, Expr::int(mag), base_expr).map_err(at)?
                };
                acc = Some(combine(acc, sign < 0, term).map_err(at)?);
            }
        }
        let c = form.constant_term();
        if c != 0 {
            let Some(mag) = c.checked_abs() else {
                return refuse("size expression overflow", "size constant overflowed i64")
                    .map_err(at);
            };
            acc = Some(combine(acc, c < 0, Expr::int(mag)).map_err(at)?);
        }
        Ok(acc.unwrap_or_else(|| Expr::int(0)))
    }

    pub(super) fn print(
        mut self,
        data: &[(String, StanDecl, Ty)],
        emits: &[(String, Expr)],
        model_name: &str,
        module: Option<&str>,
    ) -> Result<(String, Vec<String>), StanImportError> {
        self.warnings
            .extend(std::mem::take(&mut self.scope.warnings));
        self.drop_unused_bindings(emits);
        // A statement need not mention the dimension it is repeated over.
        for frame in self.leaves.iter().flat_map(|l| &l.frames) {
            self.facts.dims.insert(frame.plate.dim.clone());
        }
        self.emit_dim_guards()?;
        for (name, err) in std::mem::take(&mut self.omitted) {
            self.warnings.push(format!(
                "`{name}` is omitted; the density does not use it ({err})."
            ));
        }
        let mut index_types = self.facts.index_of.clone();
        for (name, dim) in &self.category_dims {
            if !self.facts.numbers.contains(name) {
                index_types
                    .entry(name.clone())
                    .or_insert_with(|| dim.clone());
            }
        }
        let mut fields = Vec::new();
        for (name, decl, ty) in data {
            if self.scope.dims.is_data_dim(name) {
                continue;
            }
            if let Some(dim) = index_types.get(name) {
                self.warnings.push(match self.category_dims.get(name) {
                    Some(upper) => format!(
                        "Index variable `{name}` has Stan 1-based bounds <lower=1, upper={upper}>; emitted as 0-based `index[{dim}]` (subtract 1 when binding data)."
                    ),
                    None => format!(
                        "Integer data `{name}` indexes `{dim}`; emitted as 0-based `index[{dim}]` (subtract 1 when binding data)."
                    ),
                });
            }
            fields.push(format!(
                "{name}: {}",
                data_type(decl, ty, index_types.get(name))
            ));
        }
        let (dims, notes) = self.scope.dims.header(&self.facts.dims, &self.facts.seq);
        self.warnings.extend(notes);

        let mut out = String::new();
        if let Some(module) = module {
            let safe_module = crate::sanitize_module_path(module);
            let _ = writeln!(out, "module {safe_module}\n");
        }
        let _ = write!(out, "model {model_name}");
        if !dims.is_empty() {
            let _ = write!(out, "[{}]", dims.join(", "));
        }
        let _ = writeln!(out, "({}) {{", fields.join(", "));
        let mut body = Body {
            out,
            open: Vec::new(),
            renderer: Renderer {
                dims: &self.scope.dims,
                index_types: &index_types,
                locals: Vec::new(),
            },
            reserved: data
                .iter()
                .map(|(name, ..)| name.as_str())
                .chain(self.leaves.iter().filter_map(Leaf::defines))
                .chain(self.leaves.iter().flat_map(|l| {
                    let plates = l.frames.iter().map(|f| &f.plate);
                    plates.flat_map(|p| [p.var.as_str(), p.dim.as_str()])
                }))
                .collect(),
        };
        for leaf in self.ordered_leaves()? {
            body.leaf(leaf);
        }
        body.close_to(0);
        for (name, value) in emits {
            let text = body.renderer.value(value);
            let _ = writeln!(body.out, "emit {name} = {text}");
        }
        body.out.push_str("}\n");
        Ok((body.out, self.warnings))
    }
}

/// Prints leaves, sharing plates between neighbours from one loop.
struct Body<'a> {
    out: String,
    /// Open plates, each with the number of locals bound before it.
    open: Vec<(Frame, usize)>,
    renderer: Renderer<'a>,
    /// Names that a plate-local binding must not hide.
    reserved: BTreeSet<&'a str>,
}

impl Body<'_> {
    fn close_to(&mut self, depth: usize) {
        while self.open.len() > depth {
            let (_, locals) = self.open.pop().expect("open plate");
            self.renderer.locals.truncate(locals);
            self.out.push_str("}\n");
        }
    }

    fn leaf(&mut self, leaf: &Leaf) {
        let shared = self
            .open
            .iter()
            .zip(&leaf.frames)
            .take_while(|((open, _), frame)| open == *frame)
            .count();
        self.close_to(shared);
        for frame in &leaf.frames[shared..] {
            let Plate { var, dim } = &frame.plate;
            let _ = writeln!(self.out, "plate {var} in {dim} {{");
            self.open.push((frame.clone(), self.renderer.locals.len()));
        }
        for expr in leaf.exprs() {
            self.bind_locals(expr);
        }
        let r = &self.renderer;
        let line = match &leaf.kind {
            LeafKind::Bind { name, value } => format!("{name} = {}", r.value(value)),
            LeafKind::Latent {
                target,
                support,
                density,
                ..
            } => match density {
                Some(density) => format!(
                    "{}{} ~ {}",
                    r.index(target),
                    annotation(r, support, Some(density.family), &target.ty),
                    density_text(r, density)
                ),
                None => format!(
                    "{}{} ~ flat()",
                    r.index(target),
                    annotation(r, support, None, &target.ty),
                ),
            },
            LeafKind::Observe {
                value,
                category,
                density,
            } => {
                let value = if category.is_some() {
                    r.index(value)
                } else {
                    r.value(value)
                };
                format!("observe {value} ~ {}", density_text(r, density))
            }
            LeafKind::Potential(value) => {
                let mut scope = BTreeSet::new();
                collect_names(value, &mut scope);
                let scope: Vec<&str> = scope.into_iter().collect();
                format!("potential({}) += {}", scope.join(", "), r.value(value))
            }
        };
        self.out.push_str(&line);
        self.out.push('\n');
    }

    fn bind_locals(&mut self, expr: &Expr) {
        match &expr.node {
            Node::Local { name, def } => {
                let bound = |l: &BoundLocal| l.name == *name && l.def == **def;
                if self.renderer.locals.iter().any(bound) {
                    return;
                }
                self.bind_locals(def);
                let printed = std::iter::once(name.clone())
                    .chain(
                        (0..=self.renderer.locals.len() + self.reserved.len())
                            .map(|n| format!("{name}_{}", n + 2)),
                    )
                    .find(|c| {
                        !self.reserved.contains(c.as_str())
                            && self.renderer.locals.iter().all(|l| l.printed != *c)
                    })
                    .expect("more candidates than names in scope");
                let text = self.renderer.value(def);
                let _ = writeln!(self.out, "{printed} = {text}");
                self.renderer.locals.push(BoundLocal {
                    name: name.clone(),
                    def: (**def).clone(),
                    printed,
                });
            }
            Node::Index { base, subs } => {
                self.bind_locals(base);
                subs.iter()
                    .flatten()
                    .for_each(|s| self.bind_index_locals(s));
            }
            Node::Scan { init, .. } => {
                // `step` runs inside the `scan_all` binder where its plate index is in scope;
                // do not hoist locals out of `step` into the outer scope.
                self.bind_locals(init);
            }
            Node::UserOde(ode) => {
                // `rhs` runs inside the ODE closure where `|t, y|` are in scope.
                self.bind_locals(&ode.y0);
                self.bind_locals(&ode.t0);
                self.bind_locals(&ode.ts);
                if let Some(tol_arr) = &ode.tols {
                    for te in tol_arr {
                        self.bind_locals(te);
                    }
                }
            }
            Node::UserAlgebra(alg) => {
                // `residual` runs inside the algebra_solver closure where `|y|` is in scope.
                self.bind_locals(&alg.y_guess);
                if let Some(tol_arr) = &alg.tols {
                    for te in tol_arr {
                        self.bind_locals(te);
                    }
                }
            }
            _ => expr.for_children(&mut |child| self.bind_locals(child)),
        }
    }

    /// Indices print their definition, so a local index needs no binding.
    fn bind_index_locals(&mut self, idx: &Expr) {
        match &idx.node {
            Node::Local { def, .. } => self.bind_index_locals(def),
            _ => self.bind_locals(idx),
        }
    }
}

fn annotation(
    r: &Renderer<'_>,
    support: &Support,
    family: Option<DistFamily>,
    event: &Ty,
) -> String {
    let dims = event.dims();
    let base = match support {
        Support::Simplex(d) => return format!(": simplex[{d}]"),
        Support::Ordered(d) => return format!(": ordered[{d}]"),
        Support::PositiveOrdered(d) => return format!(": positive_ordered[{d}]"),
        Support::ZeroSum(d) => return format!(": zero_sum[{d}]"),
        Support::UnitVector(d) => return format!(": unit_vector[{d}]"),
        Support::CholeskyCorr(d) => return format!(": chol_corr[{d}]"),
        Support::CholeskyCov(r, c) => {
            return if r == c {
                format!(": chol_cov[{r}]")
            } else {
                format!(": chol_cov[{r}, {c}]")
            };
        }
        Support::Spd(d) => return format!(": spd[{d}]"),
        Support::Real if dims.is_empty() && family.is_none_or(|f| f.event_rank() == 0) => {
            return String::new();
        }
        Support::Real => "real".to_owned(),
        Support::Positive => "positive".to_owned(),
        Support::Unit => "unit".to_owned(),
        Support::Lower(lo) => format!("lower({})", r.value(lo)),
        Support::Upper(hi) => format!("upper({})", r.value(hi)),
        Support::Interval(lo, hi) => format!("interval({}, {})", r.value(lo), r.value(hi)),
    };
    if dims.is_empty() {
        format!(": {base}")
    } else {
        format!(": {base}[{}]", dims.join(", "))
    }
}

fn density_text(r: &Renderer<'_>, density: &Density) -> String {
    let bounds = |lo: &Option<Expr>, hi: &Option<Expr>| {
        let text = |b: &Option<Expr>| b.as_ref().map_or_else(|| "_".to_owned(), |e| r.value(e));
        format!("{}, {}", text(lo), text(hi))
    };
    let mut out = format!("{}({})", density.family.as_str(), r.list(&density.args));
    if let Some(mi) = &density.mi {
        let _ = write!(out, " | mi({})", r.value(mi));
    }
    match &density.modifier {
        Modifier::None => {}
        Modifier::Weight(w) => {
            let _ = write!(out, " | weight({})", r.value(w));
        }
        Modifier::Trunc(lo, hi) => {
            let _ = write!(out, " | trunc({})", bounds(lo, hi));
        }
        Modifier::Cens(lo, hi) => {
            let _ = write!(out, " | cens({})", bounds(lo, hi));
        }
    }
    out
}

fn data_type(decl: &StanDecl, ty: &Ty, index: Option<&Dim>) -> String {
    let literal = |bound: &Option<StanExpr>| match bound {
        Some(StanExpr::Num(StanNum::Int(n))) => Some(n.to_string()),
        Some(StanExpr::Num(StanNum::Float(v))) => Some(format!("{v:?}")),
        _ => None,
    };
    let bounds = &decl.ty.constraint;
    let (zero, one) = (
        bounds.lower.as_ref().is_some_and(is_zero),
        bounds.upper.as_ref().is_some_and(is_one),
    );
    let (base, dims) = match (&ty.shape, decl.ty.base) {
        (Shape::Vector(d), StanBaseType::Simplex) => (format!("simplex[{d}]"), ty.array.clone()),
        (Shape::Vector(d), StanBaseType::Ordered) => (format!("ordered[{d}]"), ty.array.clone()),
        (Shape::Vector(d), StanBaseType::PositiveOrdered) => {
            (format!("positive_ordered[{d}]"), ty.array.clone())
        }
        (Shape::Vector(d), StanBaseType::SumToZeroVector) => {
            (format!("zero_sum[{d}]"), ty.array.clone())
        }
        (Shape::Vector(d), StanBaseType::UnitVector) => {
            (format!("unit_vector[{d}]"), ty.array.clone())
        }
        (Shape::Matrix(d, _), StanBaseType::CholeskyFactorCorr) => {
            (format!("chol_corr[{d}]"), ty.array.clone())
        }
        (Shape::Matrix(r, c), StanBaseType::CholeskyFactorCov) => {
            let base = if r == c {
                format!("chol_cov[{r}]")
            } else {
                format!("chol_cov[{r}, {c}]")
            };
            (base, ty.array.clone())
        }
        (Shape::Matrix(d, _), StanBaseType::CovMatrix) => (format!("spd[{d}]"), ty.array.clone()),
        _ => {
            let base = match (
                index,
                ty.scalar,
                literal(&bounds.lower),
                literal(&bounds.upper),
            ) {
                (Some(d), ..) => format!("index[{d}]"),
                (None, Scalar::Int, ..) => "int".to_owned(),
                _ if zero && bounds.upper.is_none() => "positive".to_owned(),
                _ if zero && one => "unit".to_owned(),
                (_, _, Some(lo), Some(hi)) => format!("interval({lo}, {hi})"),
                (_, _, Some(lo), None) => format!("lower({lo})"),
                (_, _, None, Some(hi)) => format!("upper({hi})"),
                _ => "real".to_owned(),
            };
            (base, ty.dims())
        }
    };
    if dims.is_empty() {
        base
    } else {
        format!("{base}[{}]", dims.join(", "))
    }
}

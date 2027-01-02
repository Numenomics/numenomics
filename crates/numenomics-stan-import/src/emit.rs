//! Statement lowering: Stan blocks to ordered `.num` statements.
//!
//! See `LOWERING.md` for the specification this module implements.

use crate::StanImportError;
use crate::ast::{
    StanBaseType, StanBinOp, StanConstraint, StanDecl, StanExpr, StanIndex, StanNum, StanProgram,
    StanStmt, StanTrunc, StanUnOp,
};
use crate::dims::DimTable;
use crate::dists::{self, Category};
use crate::expr::{BinOp, Dim, Expr, Node, Plate, Scalar, Shape, Tri, Ty, VarKind};
use crate::functions::NOT_SYMMETRIC;
use crate::order::topological;
use crate::range::{Need, Range};
use crate::refusal::{Refusal, refuse};
use crate::render::{BoundLocal, Facts, Renderer, lag};
use crate::translate::{Name, RecurrenceCarry, Translator, assign};
use numenomics_model::DistFamily;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

type Res<T> = Result<T, StanImportError>;

/// Words the `.num` lexer reserves.
const KEYWORDS: [&str; 21] = [
    "module",
    "import",
    "as",
    "model",
    "fn",
    "dist",
    "plate",
    "in",
    "observe",
    "emit",
    "return",
    "scan",
    "scan_all",
    "init",
    "with",
    "potential",
    "set",
    "seq",
    "nested",
    "true",
    "false",
];

/// Additional `.num` type, builtin, and contextual names avoided as emitted model names.
const EXTRA_RESERVED_MODEL_NAMES: [&str; 10] = [
    "submodel", "let", "select", "if", "else", "real", "int", "bool", "index", "finite",
];

pub(crate) fn is_reserved_model_name(name: &str) -> bool {
    KEYWORDS.contains(&name)
        || EXTRA_RESERVED_MODEL_NAMES.contains(&name)
        || numenomics_syntax::is_builtin_callable_name(name)
}

const CDF_FAMILIES: &str = "`.num` evaluates the CDF of normal, cauchy, double_exponential, logistic, gumbel, exponential, lognormal, weibull, frechet and pareto only";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Block {
    TransformedData,
    TransformedParameters,
    Model,
    GeneratedQuantities,
}

/// A plate opened by one Stan loop or one vectorized statement. Leaves share a
/// `plate` block only when they come from the same loop.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Frame {
    plate: Plate,
    id: usize,
}

/// Constraint on a parameter.
#[derive(Debug, Clone)]
enum Support {
    Real,
    Positive,
    Unit,
    Lower(Expr),
    Upper(Expr),
    Interval(Expr, Expr),
    Simplex(Dim),
    Ordered(Dim),
    PositiveOrdered(Dim),
    ZeroSum(Dim),
    UnitVector(Dim),
    CholeskyCorr(Dim),
    CholeskyCov(Dim, Dim),
    Spd(Dim),
}

impl Support {
    fn range(&self) -> Range {
        match self {
            Self::Real
            | Self::Ordered(_)
            | Self::ZeroSum(_)
            | Self::CholeskyCov(_, _)
            | Self::Spd(_) => Range::ALL,
            Self::Positive | Self::PositiveOrdered(_) => Range::POSITIVE,
            Self::Unit => Range::UNIT,
            Self::Simplex(_) => Range::SIMPLEX,
            Self::CholeskyCorr(_) | Self::UnitVector(_) => Range::closed(-1.0, 1.0),
            Self::Lower(lo) => Range::open(lo.range().lo, f64::INFINITY),
            Self::Upper(hi) => Range::open(f64::NEG_INFINITY, hi.range().hi),
            Self::Interval(lo, hi) => Range::open(lo.range().lo, hi.range().hi),
        }
    }

    const fn intrinsic_rank(&self) -> usize {
        match self {
            Self::Simplex(_)
            | Self::Ordered(_)
            | Self::PositiveOrdered(_)
            | Self::ZeroSum(_)
            | Self::UnitVector(_) => 1,
            Self::CholeskyCorr(_) | Self::CholeskyCov(_, _) | Self::Spd(_) => 2,
            Self::Real
            | Self::Positive
            | Self::Unit
            | Self::Lower(_)
            | Self::Upper(_)
            | Self::Interval(_, _) => 0,
        }
    }

    fn at_plates(&self, target_plates: &[Plate]) -> Result<Self, Refusal> {
        if target_plates.is_empty() {
            return Ok(self.clone());
        }
        Ok(match self {
            Self::Lower(lo) => Self::Lower(lo.clone().at_plates(target_plates)?),
            Self::Upper(hi) => Self::Upper(hi.clone().at_plates(target_plates)?),
            Self::Interval(lo, hi) => Self::Interval(
                lo.clone().at_plates(target_plates)?,
                hi.clone().at_plates(target_plates)?,
            ),
            other => other.clone(),
        })
    }
}

/// `real lp = 0; lp += ...;`, a sum of density terms.
#[derive(Debug, Clone, Default)]
struct Accumulator {
    terms: Vec<Leaf>,
    /// How many of `terms` a `target += lp` has already counted.
    counted: usize,
    line: usize,
}

#[derive(Debug, Clone)]
struct Param {
    name: String,
    ty: Ty,
    support: Support,
    line: usize,
}

#[derive(Debug, Clone, Default)]
enum Modifier {
    #[default]
    None,
    Weight(Expr),
    Trunc(Option<Expr>, Option<Expr>),
    /// `| cens(lower, upper)`.
    Cens(Option<Expr>, Option<Expr>),
}

#[derive(Debug, Clone)]
struct Density {
    family: DistFamily,
    args: Vec<Expr>,
    /// Optional `| mi(is_skipped)` data-constant skip guard (e.g. `if (!prior_only)`).
    mi: Option<Expr>,
    modifier: Modifier,
}

#[derive(Debug, Clone)]
enum LeafKind {
    Bind {
        name: String,
        value: Expr,
    },
    /// Declares a parameter with its prior (`None` for Stan's improper `flat()`).
    Latent {
        name: String,
        target: Expr,
        support: Box<Support>,
        density: Option<Density>,
    },
    Observe {
        value: Expr,
        /// Print `value` as a 0-based category instead of a number.
        category: Option<Dim>,
        density: Density,
    },
    Potential(Expr),
}

/// One `.num` statement and the plates around it.
#[derive(Debug, Clone)]
struct Leaf {
    line: usize,
    frames: Vec<Frame>,
    kind: LeafKind,
}

impl Leaf {
    fn defines(&self) -> Option<&str> {
        match &self.kind {
            LeafKind::Bind { name, .. } | LeafKind::Latent { name, .. } => Some(name),
            LeafKind::Observe { .. } | LeafKind::Potential(_) => None,
        }
    }

    fn exprs(&self) -> Vec<&Expr> {
        let mut out: Vec<&Expr> = Vec::new();
        match &self.kind {
            LeafKind::Bind { value, .. } | LeafKind::Potential(value) => out.push(value),
            LeafKind::Latent {
                support, density, ..
            } => {
                match support.as_ref() {
                    Support::Lower(a) | Support::Upper(a) => out.push(a),
                    Support::Interval(a, b) => out.extend([a, b]),
                    _ => {}
                }
                if let Some(density) = density {
                    out.extend(density.exprs());
                }
            }
            LeafKind::Observe { value, density, .. } => {
                out.push(value);
                out.extend(density.exprs());
            }
        }
        out
    }

    /// Whether `name[t]` depends on itself only through earlier elements such as
    /// `name[t - 1]`, along `axis` of its declaration.
    fn reads_only_earlier(&self, name: &str, target: &[Option<Expr>], axis: usize) -> bool {
        fn earlier(expr: &Expr, name: &str, axis: usize, plate: &str) -> bool {
            let is_own = |e: &Expr| matches!(&e.node, Node::Var { name: n, .. } if n == name);
            if is_own(expr) {
                return false;
            }
            let mut ok = true;
            if let Node::Index { base, subs } = &expr.node
                && is_own(base)
            {
                let sub = subs.get(axis).and_then(Option::as_ref);
                ok = sub
                    .and_then(lag)
                    .is_some_and(|(p, by)| p.var == plate && by < 0);
                for sub in subs.iter().flatten() {
                    ok = ok && earlier(sub, name, axis, plate);
                }
                return ok;
            }
            expr.for_children(&mut |child| ok = ok && earlier(child, name, axis, plate));
            ok
        }
        let Some(Some(Node::Plate(plate))) = target.get(axis).map(|s| s.as_ref().map(|s| &s.node))
        else {
            return false;
        };
        self.exprs()
            .into_iter()
            .all(|expr| earlier(expr, name, axis, &plate.var))
    }

    /// Parameters and top-level bindings this statement reads.
    fn uses(&self) -> BTreeSet<&str> {
        let mut out = BTreeSet::new();
        for expr in self.exprs() {
            collect_names(expr, &mut out);
        }
        if let LeafKind::Latent { name, target, .. } = &self.kind
            && let Node::Index { subs, .. } = &target.node
            && (0..subs.len()).any(|axis| self.reads_only_earlier(name, subs, axis))
        {
            out.remove(name.as_str());
        }
        out
    }
}

impl Density {
    fn exprs(&self) -> impl Iterator<Item = &Expr> {
        let (a, b) = match &self.modifier {
            Modifier::None => (None, None),
            Modifier::Weight(w) => (Some(w), None),
            Modifier::Trunc(lo, hi) | Modifier::Cens(lo, hi) => (lo.as_ref(), hi.as_ref()),
        };
        self.args.iter().chain(self.mi.as_ref()).chain(a).chain(b)
    }
}

fn collect_names<'a>(expr: &'a Expr, out: &mut BTreeSet<&'a str>) {
    if let Node::Var {
        name,
        kind: VarKind::Param | VarKind::Binding { .. },
        ..
    } = &expr.node
    {
        out.insert(name);
    }
    expr.for_children(&mut |child| collect_names(child, out));
}

/// A density term before its plates are known.
struct Factor<'a> {
    target: &'a StanExpr,
    dist: &'a str,
    args: &'a [StanExpr],
    line: usize,
    role: Role<'a>,
}

enum Role<'a> {
    Sample(Option<&'a StanTrunc>),
    /// `target += weight * d_lpdf(...)`; `trunc_zero` attaches `| trunc(0, _)` when paired
    /// with `- k * d_lccdf(0 | ...)` on a positive-support parameter.
    Target(Option<Expr>, bool),
    /// `d_lcdf`: the value is known to be at most `y`.
    AtMost,
    /// `d_lccdf`: the value is known to be at least `y`.
    AtLeast,
}

/// Metadata for a local variable eligible for straight-line SSA reassignment.
#[derive(Debug, Clone)]
struct LocalMeta {
    ty: Ty,
    depth: usize,
    decl: Box<StanDecl>,
    version: usize,
}

struct Emitter {
    scope: Translator,
    block: Block,
    loops: Vec<Frame>,
    next_frame: usize,
    params: Vec<Param>,
    /// Parameters that already have their prior.
    declared: BTreeSet<String>,
    /// Integer data declared `<lower=1, upper=D>`.
    category_dims: BTreeMap<String, Dim>,
    accumulated: BTreeMap<String, Accumulator>,
    /// Variables in scope whose definition may be undefined for some draws.
    partial: Vec<(String, usize)>,
    /// Straight-line reassignable locals tracked for SSA versioning.
    locals_meta: BTreeMap<String, LocalMeta>,
    /// Active data-constant, plate-free `if (cond)` guards enclosing the current statements.
    if_guards: Vec<Expr>,
    /// Scalar real variables declared in `transformed parameters` that accumulate in `model`.
    model_accumulators: BTreeSet<String>,
    leaves: Vec<Leaf>,
    facts: Facts,
    /// Data and parameters, which Stan does not let other names shadow.
    globals: BTreeSet<String>,
    /// Every declared Stan name; generated plate variables avoid them.
    idents: BTreeSet<String>,
    /// Top-level names declared in `generated quantities {}`; `model {}` locals sharing a name
    /// with a `generated quantities` `emit` are disambiguated so `.num` never collides.
    gq_names: BTreeSet<String>,
    /// Local residual bindings `err = y - loc` (parameter-free data `y`) eligible for exact
    /// location-family rewrite `err ~ d(m, ...)` -> `observe y ~ d(loc + m, ...)`.
    residuals: BTreeMap<String, (Expr, Expr)>,
    /// Variables without a `.num` form. Using one is an error, so those left
    /// when the model is complete are unused.
    omitted: Vec<(String, StanImportError)>,
    warnings: Vec<String>,
}

#[allow(clippy::too_many_lines)]
pub(crate) fn emit_num(
    program: &StanProgram,
    model_name: &str,
    module: Option<&str>,
) -> Result<(String, Vec<String>), StanImportError> {
    let (globals, idents) = declared_names(program)?;
    let mut dims = DimTable::new(idents.clone());
    let referenced = referenced_dims(program);
    let is_int = |d: &&StanDecl| d.ty.base == StanBaseType::Int && d.ty.is_scalar();
    for decl in program.data.iter().filter(is_int) {
        if referenced.contains(&decl.name) {
            check_name(&decl.name).map_err(|r| r.at(decl.line))?;
            dims.add_data_dim(&decl.name);
        } else {
            dims.add_int_data(&decl.name);
        }
    }
    let mut declarations = BTreeMap::new();
    for block in statement_blocks(program) {
        for_each_decl(block, &mut |d| {
            *declarations.entry(d.name.as_str()).or_insert(0) += 1;
        });
    }
    for (index, stmt) in program.transformed_data.iter().enumerate() {
        if let StanStmt::Decl(decl) = stmt
            && is_int(&decl)
            && let Some(init) = &decl.init
            // The alias holds everywhere, so the name must mean one value.
            && declarations.get(decl.name.as_str()) == Some(&1)
            && Writes::of(&decl.name, &program.transformed_data[index + 1..]).total() == 0
        {
            dims.add_alias(&decl.name, init);
        }
    }

    let mut model_accumulators = BTreeSet::new();
    for_each_decl(&program.transformed_parameters, &mut |decl| {
        if decl.ty.base == StanBaseType::Real && decl.ty.is_scalar() && !decl.ty.is_constrained() {
            let mw = Writes::of(&decl.name, &program.model);
            if mw.assigned == 0 && mw.index_accumulated == 0 && mw.accumulated > 0 {
                model_accumulators.insert(decl.name.clone());
            }
        }
    });

    let gq_names: BTreeSet<String> = program
        .generated_quantities
        .iter()
        .filter_map(|s| match s {
            StanStmt::Decl(d) => Some(d.name.clone()),
            _ => None,
        })
        .collect();

    let mut emitter = Emitter {
        scope: Translator {
            names: BTreeMap::new(),
            dims,
            functions: program.functions.clone(),
            overloaded_functions: program.overloaded_functions.clone(),
            pure_functions: program.pure_functions.clone(),
            warnings: Vec::new(),
            inline_depth: 0,
            reads: BTreeSet::new(),
            need: Need::EveryDraw,
            recurrence_carry: None,
            outer_plate_siblings: BTreeMap::new(),
            recurrence_step_helpers: BTreeMap::new(),
            slice_counter: 0,
            in_generated_quantities: false,
            rng_gq_vars: BTreeSet::new(),
            rng_local_vars: BTreeSet::new(),
            rng_local_consumed: BTreeSet::new(),
        },
        block: Block::TransformedData,
        loops: Vec::new(),
        next_frame: 0,
        params: Vec::new(),
        declared: BTreeSet::new(),
        category_dims: BTreeMap::new(),
        accumulated: BTreeMap::new(),
        partial: Vec::new(),
        locals_meta: BTreeMap::new(),
        if_guards: Vec::new(),
        model_accumulators,
        leaves: Vec::new(),
        facts: Facts::default(),
        globals,
        idents,
        gq_names,
        residuals: BTreeMap::new(),
        omitted: Vec::new(),
        warnings: Vec::new(),
    };
    let data = emitter.data(&program.data);
    emitter.statements(&program.transformed_data)?;
    let first_param_leaf = emitter.leaves.len();
    for decl in &program.parameters {
        emitter.parameter(decl)?;
    }
    emitter.block = Block::TransformedParameters;
    emitter.statements(&program.transformed_parameters)?;
    let pre_model_names: BTreeSet<String> = emitter.scope.names.keys().cloned().collect();
    emitter.block = Block::Model;
    emitter.statements(&program.model)?;
    emitter.implicit_priors(first_param_leaf)?;
    emitter.check_everything_counted()?;
    // Stan `model {}` locals are block-scoped and not visible in `generated quantities {}`.
    emitter
        .scope
        .names
        .retain(|k, _| pre_model_names.contains(k));
    emitter
        .locals_meta
        .retain(|k, _| pre_model_names.contains(k));
    let emits = emitter.generated_quantities(&program.generated_quantities);
    let safe_name = crate::sanitize_model_name(model_name);
    emitter.print(&data, &emits, &safe_name, module)
}

impl Emitter {
    // ---- Declarations -----------------------------------------------------

    fn data(&mut self, decls: &[StanDecl]) -> Vec<(String, StanDecl, Ty)> {
        let mut out = Vec::new();
        for decl in decls {
            let name = &decl.name;
            let result = check_name(name)
                .map_err(|r| r.at(decl.line))
                .and_then(|()| self.scope.declared_type(decl));
            let ty = match result {
                Ok(ty) => ty,
                Err(err) => {
                    self.omitted.push((name.clone(), err.clone()));
                    self.scope.names.insert(name.clone(), Name::Refused(err));
                    continue;
                }
            };
            self.facts.dims.extend(ty.dims());
            let bounds = &decl.ty.constraint;
            let value = if self.scope.dims.is_data_dim(name) {
                Expr::dim_size(name.clone())
            } else {
                let node = Node::Var {
                    name: name.clone(),
                    kind: if ty.scalar == Scalar::Int {
                        VarKind::IntData
                    } else {
                        VarKind::Data
                    },
                    range: self.declared_range(decl),
                };
                out.push((name.clone(), decl.clone(), ty.clone()));
                Expr::new(node, ty)
            };
            self.scope.names.insert(name.clone(), Name::Value(value));
            if decl.ty.base == StanBaseType::Int
                && bounds.lower.as_ref().is_some_and(is_one)
                && let Some(StanExpr::Ident(upper)) = &bounds.upper
                && self.scope.dims.is_data_dim(upper)
            {
                self.category_dims.insert(name.clone(), upper.clone());
            }
        }
        out
    }

    /// What the declared constraint says about the elements. Bounds that cannot
    /// be read are ignored, which only makes the range wider.
    fn declared_range(&mut self, decl: &StanDecl) -> Range {
        let mut bound = |bound: &Option<StanExpr>| {
            let expr = bound.as_ref()?;
            self.scope.expr(expr, decl.line).ok().map(|e| e.range())
        };
        let lo = bound(&decl.ty.constraint.lower).map_or(f64::NEG_INFINITY, |r| r.lo);
        let hi = bound(&decl.ty.constraint.upper).map_or(f64::INFINITY, |r| r.hi);
        // Data can lie on a bound.
        match decl.ty.base {
            StanBaseType::Simplex => Range::closed(0.0, 1.0),
            StanBaseType::CorrMatrix | StanBaseType::UnitVector => Range::closed(-1.0, 1.0),
            StanBaseType::PositiveOrdered => Range::NONNEGATIVE,
            _ => Range::closed(lo, hi),
        }
    }

    fn parameter(&mut self, decl: &StanDecl) -> Res<()> {
        let at = |r: Refusal| r.at(decl.line);
        check_name(&decl.name).map_err(at)?;
        let ty = self.scope.declared_type(decl)?;
        let support = self.support(decl, &ty)?;
        let StanConstraint {
            offset, multiplier, ..
        } = &decl.ty.constraint;
        if offset.is_some() || multiplier.is_some() {
            self.warnings.push(format!(
                "Line {}: `offset`/`multiplier` on `{}` only rescales Stan's sampler; it does not change the density and is not emitted.",
                decl.line, decl.name
            ));
        }
        for affine in [offset, multiplier].into_iter().flatten() {
            if !self
                .scope
                .expr(affine, decl.line)?
                .is_defined(Need::EveryDraw)
            {
                return refuse(
                    format!(
                        "offset or multiplier of {} that may be undefined",
                        decl.name
                    ),
                    "Stan rejects the draw then; bound the parameters in it",
                )
                .map_err(at);
            }
        }
        if let Some(multiplier) = multiplier
            && !self
                .scope
                .expr(multiplier, decl.line)?
                .is_valid_scale(Need::EveryDraw)
        {
            return refuse(
                format!("multiplier of {} that may be negative", decl.name),
                "Stan rejects a multiplier that is not positive; declare it with `<lower=0>`",
            )
            .map_err(at);
        }
        let node = Node::Var {
            name: decl.name.clone(),
            kind: VarKind::Param,
            range: support.range(),
        };
        self.scope
            .names
            .insert(decl.name.clone(), Name::Value(Expr::new(node, ty.clone())));
        self.params.push(Param {
            name: decl.name.clone(),
            ty,
            support,
            line: decl.line,
        });
        Ok(())
    }

    fn support(&mut self, decl: &StanDecl, ty: &Ty) -> Res<Support> {
        let intrinsic = match &ty.shape {
            Shape::Vector(d) => Some((d.clone(), None)),
            Shape::Matrix(r, c) => Some((r.clone(), Some(c.clone()))),
            _ => None,
        };
        match (decl.ty.base, intrinsic) {
            (StanBaseType::Simplex, Some((d, None))) => return Ok(Support::Simplex(d)),
            (StanBaseType::Ordered, Some((d, None))) => return Ok(Support::Ordered(d)),
            (StanBaseType::PositiveOrdered, Some((d, None))) => {
                return Ok(Support::PositiveOrdered(d));
            }
            (StanBaseType::SumToZeroVector, Some((d, None))) => return Ok(Support::ZeroSum(d)),
            (StanBaseType::UnitVector, Some((d, None))) => return Ok(Support::UnitVector(d)),
            (StanBaseType::CholeskyFactorCorr, Some((d, Some(_)))) => {
                return Ok(Support::CholeskyCorr(d));
            }
            (StanBaseType::CholeskyFactorCov, Some((r, Some(c)))) => {
                return Ok(Support::CholeskyCov(r, c));
            }
            (StanBaseType::CovMatrix, Some((d, Some(_)))) => return Ok(Support::Spd(d)),
            (StanBaseType::CorrMatrix, _) => {
                return refuse(
                    "corr_matrix parameter",
                    "`.num` has no `corr_matrix` parameter bijector; use `cholesky_factor_corr`",
                )
                .map_err(|r| r.at(decl.line));
            }
            _ => {}
        }
        let target_dims = ty.dims();
        let mut bound = |bound: &Option<StanExpr>| -> Res<Option<Expr>> {
            let Some(expr) = bound else {
                return Ok(None);
            };
            let value = self.scope.expr(expr, decl.line)?;
            if !value.ty.is_scalar() && value.ty.dims() != target_dims {
                return refuse(
                    format!("mismatched element-wise bounds on {}", decl.name),
                    "element-wise bounds must be scalar or match the parameter's dimensions",
                )
                .map_err(|r| r.at(decl.line));
            }
            self.facts.check(&value).map_err(|r| r.at(decl.line))?;
            Ok(Some(value))
        };
        let lower = bound(&decl.ty.constraint.lower)?;
        let upper = bound(&decl.ty.constraint.upper)?;
        Ok(match (lower, upper) {
            (None, None) => Support::Real,
            (Some(lo), None) if lo.is_literal(0.0) => Support::Positive,
            (Some(lo), None) => Support::Lower(lo),
            (None, Some(hi)) => Support::Upper(hi),
            (Some(lo), Some(hi)) if lo.is_literal(0.0) && hi.is_literal(1.0) => Support::Unit,
            (Some(lo), Some(hi)) => Support::Interval(lo, hi),
        })
    }

    /// Stan's implicit prior is uniform on the constrained space (`flat()` for
    /// unbounded, half-bounded, ordered, Cholesky, or parameter-dependent bounds).
    fn implicit_priors(&mut self, position: usize) -> Res<()> {
        let mut leaves = Vec::new();
        for param in std::mem::take(&mut self.params) {
            if self.declared.contains(&param.name) {
                continue;
            }
            let explicit_uniform = match &param.support {
                Support::Unit => Some((DistFamily::Uniform, vec![Expr::int(0), Expr::int(1)])),
                Support::Interval(lo, hi) if !lo.depends_on_param() && !hi.depends_on_param() => {
                    Some((DistFamily::Uniform, vec![lo.clone(), hi.clone()]))
                }
                Support::Simplex(d) => Some((
                    DistFamily::Dirichlet,
                    vec![Expr::fill(Expr::int(1), Ty::vector(d.clone()))],
                )),
                _ => None,
            };
            if let Some((family, args)) = explicit_uniform {
                self.warnings.push(format!(
                    "Line {}: `{}` has no prior statement; Stan's implicit uniform prior is emitted as `{}`.",
                    param.line,
                    param.name,
                    family.as_str()
                ));
                let node = Node::Var {
                    name: param.name.clone(),
                    kind: VarKind::Param,
                    range: param.support.range(),
                };
                let target = Expr::new(node, param.ty.clone());
                let density = Density {
                    family,
                    args,
                    mi: None,
                    modifier: Modifier::None,
                };
                leaves.push(self.latent(&param, target, density, param.line)?);
            } else {
                leaves.push(self.latent_flat(&param)?);
            }
        }
        self.leaves.splice(position..position, leaves);
        Ok(())
    }

    fn latent_flat(&mut self, param: &Param) -> Res<Leaf> {
        let at = |r: Refusal| r.at(param.line);
        let name = &param.name;
        self.declared.insert(name.clone());
        self.warnings.push(format!(
            "Line {}: `{name}` has no prior statement; Stan's implicit improper flat prior is emitted as `flat()`.",
            param.line
        ));
        let node = Node::Var {
            name: name.clone(),
            kind: VarKind::Param,
            range: param.support.range(),
        };
        let target = Expr::new(node, param.ty.clone());
        let array_of_intrinsic = param.support.intrinsic_rank() > 0 && !param.ty.array.is_empty();
        let (target, frames) = if array_of_intrinsic {
            let frames = self.batch_frames(&param.ty.array, param.line)?;
            (target.at_plates(&plates(&frames)).map_err(at)?, frames)
        } else {
            (target, Vec::new())
        };
        self.facts.check(&target).map_err(at)?;
        self.facts.dims.extend(param.ty.dims());
        let kind = LeafKind::Latent {
            name: name.clone(),
            target,
            support: Box::new(param.support.clone()),
            density: None,
        };
        Ok(self.leaf(frames, kind, param.line))
    }

    // ---- Statements -------------------------------------------------------

    fn statements(&mut self, stmts: &[StanStmt]) -> Res<()> {
        for (index, stmt) in stmts.iter().enumerate() {
            self.statement(stmt, &stmts[index + 1..])?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn statement(&mut self, stmt: &StanStmt, rest: &[StanStmt]) -> Res<()> {
        match stmt {
            StanStmt::Decl(decl) => self.declaration(decl, rest),
            StanStmt::Assign {
                target,
                indices,
                value,
                line,
            } => self.assignment(target, indices, value, *line, rest),
            StanStmt::VarPlusEq { name, expr, line } => {
                match self.scope.names.get(name).cloned() {
                    Some(Name::Accumulator) => {
                        let terms = self.target_terms(expr, *line)?;
                        let accumulator = self.accumulated.entry(name.clone()).or_default();
                        accumulator.terms.extend(terms);
                        accumulator.line = *line;
                        Ok(())
                    }
                    // The declaration already refused it as reassigned.
                    Some(Name::Refused(_)) => Ok(()),
                    Some(Name::Value(prev))
                        if let Some(meta) = self.locals_meta.get(name).cloned()
                            && meta.depth == self.loops.len() =>
                    {
                        let res = self
                            .scope
                            .expr(expr, *line)
                            .and_then(|rhs| Expr::bin(BinOp::Add, prev, rhs).map_err(|r| r.at(*line)))
                            .and_then(|v| assign(&meta.ty, v).map_err(|r| r.at(*line)))
                            .and_then(|v| {
                                let range = self.enforced_range(&meta.decl, &v)?;
                                Ok((v, range))
                            });
                        match res {
                            Ok((val, range)) => {
                                self.partial.retain(|(n, _)| n != name);
                                let next_ver = meta.version + 1;
                                if let Some(m) = self.locals_meta.get_mut(name) {
                                    m.version = next_ver;
                                }
                                let ssa_name = self.fresh_ssa_name(name, next_ver);
                                self.bind_as(name, &ssa_name, val, range, *line);
                                Ok(())
                            }
                            Err(err) => self.refuse_name(name, err),
                        }
                    }
                    _ => refuse(
                        format!("{name} +="),
                        "only `target +=`, `lprior +=` density accumulators, and initialized local `+=` updates are supported",
                    )
                    .map_err(|r| r.at(*line)),
                }
            }
            StanStmt::IndexPlusEq {
                target,
                indices,
                value,
                line,
            } => self.index_plus_eq(target, indices, value, *line),
            StanStmt::Sample {
                target,
                dist,
                args,
                trunc,
                line,
            } => {
                self.require_model_block("sampling statement", *line)?;
                let leaves = self.factor(Factor {
                    target,
                    dist,
                    args,
                    line: *line,
                    role: Role::Sample(trunc.as_ref()),
                })?;
                self.leaves.extend(leaves);
                Ok(())
            }
            StanStmt::CheckGrainsize { expr, line } => {
                let at = |r: Refusal| r.at(*line);
                let grain = self.scope.expr(expr, *line)?;
                let valid = Expr::bin(BinOp::Gt, grain, Expr::int(0)).map_err(at)?;
                let indicator = Expr::map("select", vec![valid, Expr::real(1.0), Expr::real(0.0)])
                    .map_err(at)?;
                // Guard the input to log, including for eager select backends.
                let checked = if let Some(active) = self.active_guard().map_err(at)? {
                    Expr::map("select", vec![active, indicator, Expr::real(1.0)]).map_err(at)?
                } else {
                    indicator
                };
                let pot = Expr::map1("log", checked);
                self.facts.check(&pot).map_err(at)?;
                let leaf = self.leaf(Vec::new(), LeafKind::Potential(pot), *line);
                self.leaves.push(leaf);
                self.warnings.push(format!("Line {line}: lowered additive reduce_sum over contiguous normal GLM rows to a single observation plate."));
                Ok(())
            }
            StanStmt::TargetPlusEq { expr, line } => {
                self.require_model_block("target +=", *line)?;
                let leaves = self.target_terms(expr, *line)?;
                self.leaves.extend(leaves);
                Ok(())
            }
            StanStmt::For {
                var,
                start,
                end,
                body,
                line,
            } => self.for_loop(var, start, end, body, *line, rest),
            StanStmt::If {
                cond,
                then_body,
                else_body,
                line,
            } => self.if_stmt(cond, then_body, else_body, *line),
            StanStmt::Unsupported {
                construct,
                hint,
                line,
                ..
            } => refuse(*construct, *hint).map_err(|r| r.at(*line)),
        }
    }

    fn active_guard(&self) -> Result<Option<Expr>, Refusal> {
        let mut iter = self.if_guards.iter().cloned();
        let Some(first) = iter.next() else {
            return Ok(None);
        };
        let combined = iter.try_fold(first, |acc, g| Expr::bin(BinOp::And, acc, g))?;
        Ok(Some(combined))
    }

    #[allow(clippy::too_many_lines)]
    fn if_stmt(
        &mut self,
        cond: &StanExpr,
        then_body: &[StanStmt],
        else_body: &[StanStmt],
        line: usize,
    ) -> Res<()> {
        let at = |r: Refusal| r.at(line);
        let cond_expr = self.scope.condition(cond, line)?;
        if cond_expr.depends_on_param() || cond_expr.has_plate() {
            return refuse(
                "if",
                "split the data by case (for censoring: `target += d_lccdf(y_cens | ...)` over the censored rows), use `cond ? a : b` for values, or use `select(cond, a, b)` and `| weight(...)` in `.num`",
            )
            .map_err(at);
        }
        self.facts.check(&cond_expr).map_err(at)?;

        // Compile-time constant `if (1)` / `if (0)`: execute only the taken branch.
        if let Some(const_val) = cond_expr.const_bool() {
            let taken = if const_val { then_body } else { else_body };
            let mut branch_locals = BTreeSet::new();
            for stmt in taken {
                if let StanStmt::Decl(d) = stmt {
                    branch_locals.insert(d.name.clone());
                }
            }
            let res = self.statements(taken);
            for local in &branch_locals {
                self.scope.names.remove(local);
                self.locals_meta.remove(local);
            }
            let (left, kept) = std::mem::take(&mut self.partial)
                .into_iter()
                .partition(|(name, _)| branch_locals.contains(name));
            self.partial = kept;
            res?;
            left.iter().try_for_each(|p| self.check_read(p))?;
            return Ok(());
        }

        let names_before = self.scope.names.clone();
        let meta_before = self.locals_meta.clone();

        let run_branch =
            |this: &mut Self, guard: Expr, body: &[StanStmt]| -> Res<BTreeMap<String, Expr>> {
                let mut branch_locals = BTreeSet::new();
                for stmt in body {
                    if let StanStmt::Decl(d) = stmt {
                        branch_locals.insert(d.name.clone());
                    }
                }
                this.if_guards.push(guard);
                let res = this.statements(body);
                this.if_guards.pop();
                let mut updates = BTreeMap::new();
                if res.is_ok() {
                    for (name, before) in &names_before {
                        if branch_locals.contains(name) {
                            continue;
                        }
                        if let Some(Name::Value(after_val)) = this.scope.names.get(name) {
                            let changed = match before {
                                Name::Value(prev_val) => prev_val != after_val,
                                Name::Declared { .. } => true,
                                _ => false,
                            };
                            if changed {
                                updates.insert(name.clone(), after_val.clone());
                            }
                        }
                    }
                }
                let (left, kept) = std::mem::take(&mut this.partial)
                    .into_iter()
                    .partition(|(name, _)| branch_locals.contains(name));
                this.partial = kept;
                res?;
                left.iter().try_for_each(|p| this.check_read(p))?;
                Ok(updates)
            };

        let then_updates = run_branch(self, cond_expr.clone(), then_body)?;
        self.scope.names = names_before.clone();
        self.locals_meta = meta_before.clone();

        let else_updates = if else_body.is_empty() {
            BTreeMap::new()
        } else {
            let neg_cond = cond_expr.clone().simplify_not();
            let u = run_branch(self, neg_cond, else_body)?;
            self.scope.names = names_before.clone();
            self.locals_meta = meta_before;
            u
        };

        let updated_names: BTreeSet<String> = then_updates
            .keys()
            .chain(else_updates.keys())
            .cloned()
            .collect();
        for name in updated_names {
            let (then_v, else_v) = match (then_updates.get(&name), else_updates.get(&name)) {
                (Some(t), Some(e)) => (t.clone(), e.clone()),
                (Some(t), None) => match names_before.get(&name) {
                    Some(Name::Value(prev)) => (t.clone(), prev.clone()),
                    _ => {
                        return refuse(
                            format!("conditional initialization of {name}"),
                            "initialize the variable before the `if` or assign it in both `if` and `else` branches",
                        )
                        .map_err(at);
                    }
                },
                (None, Some(e)) => match names_before.get(&name) {
                    Some(Name::Value(prev)) => (prev.clone(), e.clone()),
                    _ => {
                        return refuse(
                            format!("conditional initialization of {name}"),
                            "initialize the variable before the `if` or assign it in both `if` and `else` branches",
                        )
                        .map_err(at);
                    }
                },
                (None, None) => unreachable!(),
            };
            let then_v = then_v.lift_comps().map_err(at)?;
            let else_v = else_v.lift_comps().map_err(at)?;
            let merged =
                Expr::map("select", vec![cond_expr.clone(), then_v, else_v]).map_err(at)?;
            let (ty, decl, next_ver) = if let Some(meta) = self.locals_meta.get(&name).cloned() {
                let v = meta.version + 1;
                if let Some(m) = self.locals_meta.get_mut(&name) {
                    m.version = v;
                }
                (meta.ty, meta.decl, Some(v))
            } else if let Some(Name::Declared { ty, decl, .. }) = names_before.get(&name) {
                (ty.clone(), decl.clone(), None)
            } else {
                continue;
            };
            let merged = assign(&ty, merged).map_err(at)?;
            let range = self.enforced_range(&decl, &merged)?;
            if let Some(ver) = next_ver {
                let ssa_name = self.fresh_ssa_name(&name, ver);
                self.bind_as(&name, &ssa_name, merged, range, line);
            } else {
                self.bind(&name, merged, range, line);
            }
        }
        Ok(())
    }

    fn require_model_block(&self, construct: &str, line: usize) -> Res<()> {
        if self.block == Block::Model {
            return Ok(());
        }
        refuse(construct, "it is only valid in the `model` block").map_err(|r| r.at(line))
    }

    fn for_loop(
        &mut self,
        var: &str,
        start: &StanExpr,
        end: &StanExpr,
        body: &[StanStmt],
        line: usize,
        rest: &[StanStmt],
    ) -> Res<()> {
        let at = |r: Refusal| r.at(line);
        if is_two(start)
            && self.loops.is_empty()
            && self.try_recurrence_loop(var, end, body, line)?
        {
            return Ok(());
        }
        if let Some(start_val) = literal_int_index(start).filter(|&v| v >= 2)
            && self.loops.is_empty()
            && self.try_shifted_build_loop(var, start_val, end, body, line)?
        {
            return Ok(());
        }
        if is_one(start) && self.loops.is_empty() {
            if self.try_outer_plate_recurrence_loop(var, end, body, line)? {
                return Ok(());
            }
            if self.try_recurrence_init_loop(var, end, body, line, rest)? {
                return Ok(());
            }
        }
        if !is_one(start) {
            return refuse(
                "for loop starting != 1",
                "only `for (i in 1:Dim)` loops over declared dimensions map directly to `.num` plates",
            )
            .map_err(at);
        }
        check_name(var).map_err(at)?;
        if self.globals.contains(var) || self.is_loop_var(var) {
            return Err(redeclared(var, line));
        }
        if self.scope.dims.is_alias(var) || self.leaves.iter().any(|l| l.defines() == Some(var)) {
            return refuse(
                format!("loop variable named like the variable {var}"),
                "`.num` has one scope for both; rename one of them",
            )
            .map_err(at);
        }
        check_index_plus_eq_loop_reads(body)?;
        let plate = Plate {
            var: var.to_owned(),
            dim: self.scope.dims.resolve(end).map_err(at)?,
        };
        let shadowed = self
            .scope
            .names
            .insert(var.to_owned(), Name::Value(Expr::plate(&plate)));
        let frame = self.new_frame(plate);
        self.loops.push(frame);
        let result = if self.block == Block::GeneratedQuantities {
            for (idx, stmt) in body.iter().enumerate() {
                if let Err(err) = self.statement(stmt, &body[idx + 1..]) {
                    self.taint_written_vars(stmt, &err);
                }
            }
            Ok(())
        } else {
            self.statements(body)
        };
        self.loops.pop();
        let mut locals = BTreeSet::new();
        for_each_decl(body, &mut |d| {
            locals.insert(d.name.clone());
            self.scope.names.remove(&d.name);
            self.locals_meta.remove(&d.name);
            self.scope.rng_local_vars.remove(&d.name);
            self.scope.rng_local_consumed.remove(&d.name);
        });
        let (left, kept) = std::mem::take(&mut self.partial)
            .into_iter()
            .partition(|(name, _)| locals.contains(name));
        self.partial = kept;
        let result = result.and_then(|()| {
            let left: Vec<(String, usize)> = left;
            left.iter().try_for_each(|p| self.check_read(p))
        });
        match shadowed {
            Some(previous) => self.scope.names.insert(var.to_owned(), previous),
            None => self.scope.names.remove(var),
        };
        result
    }

    /// Lowers a shifted `for (i in c:K)` (`c >= 2`) container-build loop where every
    /// statement writes `[..., i - (c - 1)]` (such as `brms`'s `transformed data` centering:
    /// `for (i in 2:K) { means_X[i - 1] = mean(X[, i]); Xc[, i - 1] = X[, i] - means_X[i - 1]; }`).
    #[allow(clippy::too_many_lines)]
    fn try_shifted_build_loop(
        &mut self,
        var: &str,
        start_val: i64,
        end: &StanExpr,
        body: &[StanStmt],
        line: usize,
    ) -> Res<bool> {
        struct ShiftedEntry<'a> {
            name: &'a str,
            axis: usize,
            value: &'a StanExpr,
            line: usize,
            ty: Ty,
            decl: Box<StanDecl>,
        }
        if body.is_empty() || start_val < 2 {
            return Ok(false);
        }
        let shift = start_val - 1;
        let Some(end_form) = self.scope.dims.form_of(end) else {
            return Ok(false);
        };
        let Some(expected_len_form) =
            end_form.add_scaled(&crate::dims::LinearForm::constant(shift), -1)
        else {
            return Ok(false);
        };
        let is_var_minus_shift = |expr: &StanExpr| -> bool {
            matches!(
                strip_parens(expr),
                StanExpr::Binary {
                    op: StanBinOp::Sub,
                    lhs,
                    rhs,
                } if matches!(strip_parens(lhs), StanExpr::Ident(id) if id == var)
                    && literal_int_index(rhs) == Some(shift)
            )
        };
        let mut entries = Vec::with_capacity(body.len());
        let mut seen = BTreeSet::new();
        let mut common_dim: Option<Dim> = None;
        for stmt in body {
            let StanStmt::Assign {
                target,
                indices,
                value,
                line: sline,
            } = stmt
            else {
                return Ok(false);
            };
            if !seen.insert(target.as_str()) {
                return Ok(false);
            }
            let Some(Name::Declared { ty, depth: 0, decl }) = self.scope.names.get(target).cloned()
            else {
                return Ok(false);
            };
            let dims = ty.dims();
            if dims.len() != indices.len() || dims.is_empty() || dims.len() > 2 {
                return Ok(false);
            }
            let mut matched_axis = None;
            for (ax, idx) in indices.iter().enumerate() {
                match idx {
                    StanIndex::At(e) if is_var_minus_shift(e) => {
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
            entries.push(ShiftedEntry {
                name: target.as_str(),
                axis,
                value,
                line: *sline,
                ty,
                decl,
            });
        }
        let Some(target_dim) = common_dim else {
            return Ok(false);
        };
        let Some(target_form) = self.scope.dims.dim_form(&target_dim) else {
            return Ok(false);
        };
        if target_form != expected_len_form {
            // brms can supply Kc as an independent data dimension. Stan's
            // shifted writes cover the uninitialized target exactly iff
            // Kc + shift == K. Check the contract even for prior-only fits.
            let StanExpr::Ident(source_dim) = strip_parens(end) else {
                return Ok(false);
            };
            // Only admit the paired mean/centered-column construction.
            // A standalone shifted vector still requires a static proof.
            let [means, centered] = entries.as_slice() else {
                return Ok(false);
            };
            let column = |e: &StanExpr| match strip_parens(e) {
                StanExpr::Index { base, indices }
                    if matches!(indices.as_slice(),
                        [StanIndex::All, StanIndex::At(StanExpr::Ident(i))] if i == var) =>
                {
                    if let StanExpr::Ident(x) = strip_parens(base) {
                        Some(x.clone())
                    } else {
                        None
                    }
                }
                _ => None,
            };
            let StanExpr::Call { name, args } = strip_parens(means.value) else {
                return Ok(false);
            };
            let StanExpr::Binary {
                op: StanBinOp::Sub,
                lhs,
                rhs,
            } = strip_parens(centered.value)
            else {
                return Ok(false);
            };
            let StanExpr::Index { base, indices } = strip_parens(rhs) else {
                return Ok(false);
            };
            if shift != 1
                || means.ty.rank() != 1
                || centered.axis != 1
                || name != "mean"
                || args.len() != 1
                || column(lhs).is_none()
                || column(lhs) != column(&args[0])
                || !matches!(strip_parens(base), StanExpr::Ident(v) if v == means.name)
                || !matches!(indices.as_slice(), [StanIndex::At(i)] if is_var_minus_shift(i))
                || self.block != Block::TransformedData
                || !self.if_guards.is_empty()
                || !self.scope.dims.is_data_dim(source_dim)
                || !self.scope.dims.is_data_dim(&target_dim)
                || source_dim == &target_dim
            {
                return Ok(false);
            }
            let at = |r: Refusal| r.at(line);
            let extent = Expr::bin(
                BinOp::Add,
                Expr::dim_size(target_dim.clone()),
                Expr::int(shift),
            )
            .map_err(at)?;
            let valid =
                Expr::bin(BinOp::Eq, extent, Expr::dim_size(source_dim.clone())).map_err(at)?;
            let indicator =
                Expr::map("select", vec![valid, Expr::real(1.0), Expr::real(0.0)]).map_err(at)?;
            let guard = self.constant_potential(Expr::map1("log", indicator), line)?;
            self.leaves.push(guard);
            self.warnings.push(format!(
                "Line {line}: bind `{target_dim}` to `{source_dim} - {shift}` for the shifted loop."
            ));
        }
        self.check_recurrence_loop_var(var, line)?;

        let mut shifted_var = format!("{var}_0");
        while self.idents.contains(&shifted_var) || self.globals.contains(&shifted_var) {
            shifted_var.push('_');
        }
        self.idents.insert(shifted_var.clone());
        let plate = Plate {
            var: shifted_var,
            dim: target_dim,
        };
        let shifted_idx =
            Expr::bin(BinOp::Add, Expr::plate(&plate), Expr::int(shift)).map_err(|r| r.at(line))?;
        let shadowed = self
            .scope
            .names
            .insert(var.to_owned(), Name::Value(shifted_idx));

        for entry in entries {
            let at = |r: Refusal| r.at(entry.line);
            let res: Res<(Expr, Range)> = (|| {
                let raw = self.scope.expr(entry.value, entry.line)?;
                let elem_ty = if entry.ty.rank() == 1 || entry.axis == 0 {
                    entry.ty.first_removed()
                } else {
                    Ty::vector(entry.ty.dims()[0].clone())
                };
                let elem_val = assign(&elem_ty, raw).map_err(at)?;
                let mut fresh = self.new_frame(plate.clone());
                let _ = write!(fresh.plate.var, "#{}", fresh.id);
                let renamed = elem_val
                    .replace_plates(&[(plate.clone(), Expr::plate(&fresh.plate))])
                    .map_err(at)?;
                let built = if entry.ty.rank() == 2 && entry.axis == 1 {
                    let comp_ty =
                        Ty::matrix(entry.ty.dims()[1].clone(), entry.ty.dims()[0].clone());
                    let comp = Expr::new(
                        Node::Comp {
                            vars: vec![fresh.plate],
                            body: Box::new(renamed),
                        },
                        comp_ty,
                    );
                    comp.transpose().map_err(at)?
                } else {
                    Expr::new(
                        Node::Comp {
                            vars: vec![fresh.plate],
                            body: Box::new(renamed),
                        },
                        entry.ty.clone(),
                    )
                };
                let range = self.enforced_range(&entry.decl, &built)?;
                Ok((built, range))
            })();
            match res {
                Ok((val, range)) => self.bind(entry.name, val, range, entry.line),
                Err(err) => {
                    match shadowed {
                        Some(previous) => self.scope.names.insert(var.to_owned(), previous),
                        None => self.scope.names.remove(var),
                    };
                    return self.refuse_name(entry.name, err).map(|()| true);
                }
            }
        }

        match shadowed {
            Some(previous) => self.scope.names.insert(var.to_owned(), previous),
            None => self.scope.names.remove(var),
        };
        Ok(true)
    }

    #[allow(clippy::too_many_lines)]
    fn try_recurrence_loop(
        &mut self,
        var: &str,
        end: &StanExpr,
        body: &[StanStmt],
        line: usize,
    ) -> Res<bool> {
        struct RecurrenceEntry<'a> {
            name: &'a str,
            value: &'a StanExpr,
            line: usize,
            ty: Ty,
            decl: Box<StanDecl>,
            init: Expr,
        }
        if body.is_empty() {
            return Ok(false);
        }
        let at = |r: Refusal| r.at(line);
        let Ok(dim) = self.scope.dims.resolve(end) else {
            return Ok(false);
        };

        // Try 2D outer-time recurrence (`state[t] = ...`, `for (k in 1:K) state[t, k] = ...`,
        // or static `state[t, 1] = ...; state[t, 2] = ...;`).
        if self.try_2d_time_recurrence_loop(var, &dim, body, line)? {
            return Ok(true);
        }

        // Every statement in the loop must be `target[var] = value` for a distinct
        // `Name::RecurrenceInit` 1D variable declared over `dim`.
        let mut entries: Vec<RecurrenceEntry<'_>> = Vec::new();
        let mut seen_targets = BTreeSet::new();
        for stmt in body {
            let StanStmt::Assign {
                target,
                indices,
                value,
                line: sline,
            } = stmt
            else {
                return Ok(false);
            };
            let [StanIndex::At(idx)] = indices.as_slice() else {
                return Ok(false);
            };
            if !matches!(strip_parens(idx), StanExpr::Ident(id) if id == var) {
                return Ok(false);
            }
            if !seen_targets.insert(target.as_str()) {
                return Ok(false);
            }
            let Some(Name::RecurrenceInit {
                ty,
                decl,
                init,
                time_axis: 0,
            }) = self.scope.names.get(target)
            else {
                return Ok(false);
            };
            if ty.dims() != [dim.clone()] {
                return Ok(false);
            }
            entries.push(RecurrenceEntry {
                name: target.as_str(),
                value,
                line: *sline,
                ty: ty.clone(),
                decl: decl.clone(),
                init: init.clone(),
            });
        }

        // Identify which recurrence targets are read at `[var - 1]` inside the loop body.
        let mut lagged = BTreeSet::new();
        for entry in &entries {
            collect_lagged_targets(entry.value, var, &seen_targets, &mut lagged);
        }
        if lagged.len() != 1 {
            return Ok(false);
        }
        let state_var = lagged.into_iter().next().expect("len == 1").to_owned();

        check_name(var).map_err(at)?;
        if self.globals.contains(var) || self.is_loop_var(var) {
            return Err(redeclared(var, line));
        }
        if self.scope.dims.is_alias(var) || self.leaves.iter().any(|l| l.defines() == Some(var)) {
            return refuse(
                format!("loop variable named like the variable {var}"),
                "`.num` has one scope for both; rename one of them",
            )
            .map_err(at);
        }

        let plate = Plate {
            var: var.to_owned(),
            dim: dim.clone(),
        };
        let mut carry_name = format!("prev_{state_var}");
        while self.idents.contains(&carry_name) || self.globals.contains(&carry_name) {
            carry_name.push('_');
        }
        self.idents.insert(carry_name.clone());

        let state_entry = entries
            .iter()
            .find(|e| e.name == state_var)
            .expect("state_var in entries");
        let (state_line, state_ty, state_decl, state_init) = (
            state_entry.line,
            state_entry.ty.clone(),
            state_entry.decl.clone(),
            state_entry.init.clone(),
        );
        let state_el_ty = state_ty.first_removed();

        let shadowed = self
            .scope
            .names
            .insert(var.to_owned(), Name::Value(Expr::plate(&plate)));

        // Translate step expressions: first with `param = false`, then re-run with `param = true`
        // if any input depends on parameters so `range.rs` proves definedness conservatively.
        let translate_pass = |this: &mut Self, carry_param: bool| -> Res<Expr> {
            let carry_expr = Expr::new(
                Node::Var {
                    name: carry_name.clone(),
                    kind: VarKind::Carry { param: carry_param },
                    range: Range::ALL,
                },
                state_el_ty.clone(),
            );
            this.scope.recurrence_carry = Some(RecurrenceCarry {
                var: state_var.clone(),
                time_var: var.to_owned(),
                time_axis: None,
                required_plate_var: None,
                carry_expr,
            });
            this.scope.recurrence_step_helpers.clear();
            let mut state_step = None;
            for entry in &entries {
                let raw = this.scope.expr(entry.value, entry.line)?;
                let step = assign(&entry.ty.first_removed(), raw).map_err(|r| r.at(entry.line))?;
                if entry.name == state_var {
                    state_step = Some(step);
                } else {
                    this.scope
                        .recurrence_step_helpers
                        .insert(entry.name.to_owned(), (var.to_owned(), step));
                }
            }
            this.scope.recurrence_carry = None;
            this.scope.recurrence_step_helpers.clear();
            Ok(state_step.expect("state_var translated"))
        };

        let step_result = translate_pass(self, false).and_then(|step| {
            if state_init.depends_on_param() || step.depends_on_param() {
                translate_pass(self, true)
            } else {
                Ok(step)
            }
        });
        let state_step = match step_result {
            Ok(s) => s,
            Err(err) => {
                self.scope.recurrence_carry = None;
                self.scope.recurrence_step_helpers.clear();
                match shadowed {
                    Some(previous) => self.scope.names.insert(var.to_owned(), previous),
                    None => self.scope.names.remove(var),
                };
                return self.refuse_name(&state_var, err).map(|()| true);
            }
        };

        // Check definedness and declared constraints on both base case and inductive step.
        let init_range = self.enforced_range(&state_decl, &state_init);
        let step_range = init_range.and_then(|ir| {
            let sr = self.enforced_range(&state_decl, &state_step)?;
            Ok(ir.join(sr))
        });
        let scan_range = match step_range {
            Ok(r) => r,
            Err(err) => {
                match shadowed {
                    Some(previous) => self.scope.names.insert(var.to_owned(), previous),
                    None => self.scope.names.remove(var),
                };
                return self.refuse_name(&state_var, err).map(|()| true);
            }
        };
        if !state_init.is_defined(Need::EveryDraw) || !state_step.is_defined(Need::EveryDraw) {
            match shadowed {
                Some(previous) => self.scope.names.insert(var.to_owned(), previous),
                None => self.scope.names.remove(var),
            };
            return self
                .refuse_name(
                    &state_var,
                    Refusal::new(
                        format!("recurrence {state_var} that may be undefined"),
                        "both the initial value and recurrence step must be defined for every draw",
                    )
                    .at(state_line),
                )
                .map(|()| true);
        }

        let scan_expr = Expr::new(
            Node::Scan {
                plate: plate.clone(),
                init: Box::new(state_init.clone()),
                carry: carry_name.clone(),
                step: Box::new(state_step.clone()),
                select_init: true,
            },
            state_ty.clone(),
        );
        self.bind(&state_var, scan_expr, scan_range, state_line);

        // If `state_var` is an exact additive data residual `y - loc` (parameter-free data `y`),
        // record `(y, loc)` so `state_var ~ normal(m, s)` lowers cleanly to `observe y ~ normal(loc + m, s)`.
        if let Some(Name::Value(bound_state)) = self.scope.names.get(&state_var).cloned()
            && let Some((data_y, rhs_1, rhs_t)) =
                extract_data_residual(&state_init, &state_step, &plate)
        {
            let lag_idx = Expr::bin(BinOp::Sub, Expr::plate(&plate), Expr::int(1))
                .expect("plate - 1 is scalar");
            if let Ok(state_lag) = bound_state.at(0, lag_idx)
                && let Ok(rhs_t_bound) = replace_carry_with_expr(rhs_t, &carry_name, &state_lag)
                && let Ok(is_first) = Expr::bin(BinOp::Eq, Expr::plate(&plate), Expr::int(1))
                && let Ok(loc_body) = Expr::map("select", vec![is_first, rhs_1, rhs_t_bound])
            {
                let mut fresh = self.new_frame(plate.clone());
                let _ = write!(fresh.plate.var, "#{}", fresh.id);
                if let Ok(renamed) =
                    loc_body.replace_plates(&[(plate.clone(), Expr::plate(&fresh.plate))])
                {
                    let loc_comp = Expr::new(
                        Node::Comp {
                            vars: vec![fresh.plate],
                            body: Box::new(renamed),
                        },
                        state_ty.clone(),
                    );
                    self.residuals.insert(state_var.clone(), (data_y, loc_comp));
                }
            }
        }

        // Now bind any auxiliary non-recursive helpers in the loop using the bound `state_var`.
        for RecurrenceEntry {
            name,
            value,
            line: sline,
            ty,
            decl,
            init,
        } in &entries
        {
            if *name == state_var {
                continue;
            }
            let h_res = self
                .scope
                .expr(value, *sline)
                .and_then(|v| assign(&ty.first_removed(), v).map_err(|r| r.at(*sline)))
                .and_then(|step| {
                    let is_first = Expr::bin(BinOp::Eq, Expr::plate(&plate), Expr::int(1))
                        .map_err(|r| r.at(*sline))?;
                    let body_sel = Expr::map("select", vec![is_first, init.clone(), step.clone()])
                        .map_err(|r| r.at(*sline))?;
                    let r1 = self.enforced_range(decl, init)?;
                    let r2 = self.enforced_range(decl, &step)?;
                    let mut fresh = self.new_frame(plate.clone());
                    let _ = write!(fresh.plate.var, "#{}", fresh.id);
                    let renamed = body_sel
                        .replace_plates(&[(plate.clone(), Expr::plate(&fresh.plate))])
                        .map_err(|r| r.at(*sline))?;
                    let comp = Expr::new(
                        Node::Comp {
                            vars: vec![fresh.plate],
                            body: Box::new(renamed),
                        },
                        ty.clone(),
                    );
                    Ok((comp, r1.join(r2)))
                });
            match h_res {
                Ok((comp, range)) => self.bind(name, comp, range, *sline),
                Err(err) => self.refuse_name(name, err)?,
            }
        }

        match shadowed {
            Some(previous) => self.scope.names.insert(var.to_owned(), previous),
            None => self.scope.names.remove(var),
        };
        Ok(true)
    }

    fn check_recurrence_loop_var(&self, var: &str, line: usize) -> Res<()> {
        let at = |r: Refusal| r.at(line);
        check_name(var).map_err(at)?;
        if self.globals.contains(var) || self.is_loop_var(var) {
            return Err(redeclared(var, line));
        }
        if self.scope.dims.is_alias(var) || self.leaves.iter().any(|l| l.defines() == Some(var)) {
            return refuse(
                format!("loop variable named like the variable {var}"),
                "`.num` has one scope for both; rename one of them",
            )
            .map_err(at);
        }
        Ok(())
    }

    fn fresh_carry_name(&mut self, state_var: &str) -> String {
        let mut carry_name = format!("prev_{state_var}");
        while self.idents.contains(&carry_name) || self.globals.contains(&carry_name) {
            carry_name.push('_');
        }
        self.idents.insert(carry_name.clone());
        carry_name
    }

    /// Translates straight-line local `StanStmt::Decl` bindings (with initializers) inside
    /// a recurrence body, returning saved shadowed entries to restore after the pass.
    fn bind_recurrence_locals(&mut self, decls: &[&StanDecl]) -> Res<Vec<(String, Option<Name>)>> {
        let mut saved = Vec::with_capacity(decls.len());
        for decl in decls {
            let Some(init_expr) = &decl.init else {
                self.restore_names(saved);
                return refuse(
                    format!("uninitialized local `{}` in recurrence", decl.name),
                    "initialize local variables in a recurrence step when declaring them",
                )
                .map_err(|r| r.at(decl.line));
            };
            let ty = match self.scope.declared_type(decl) {
                Ok(t) => t,
                Err(e) => {
                    self.restore_names(saved);
                    return Err(e);
                }
            };
            let val = match self
                .scope
                .expr(init_expr, decl.line)
                .and_then(|v| assign(&ty, v).map_err(|r| r.at(decl.line)))
            {
                Ok(v) => v,
                Err(e) => {
                    self.restore_names(saved);
                    return Err(e);
                }
            };
            if let Err(e) = self.enforced_range(decl, &val) {
                self.restore_names(saved);
                return Err(e);
            }
            let prev = self.scope.names.insert(decl.name.clone(), Name::Value(val));
            saved.push((decl.name.clone(), prev));
        }
        Ok(saved)
    }

    fn restore_names(&mut self, saved: Vec<(String, Option<Name>)>) {
        for (name, prev) in saved.into_iter().rev() {
            match prev {
                Some(v) => {
                    self.scope.names.insert(name, v);
                }
                None => {
                    self.scope.names.remove(&name);
                }
            }
        }
    }

    /// Finalizes a 2D recurrence into a vector-carry `Node::Scan` over `time_plate`
    /// (with carry dim `other_dim`), wrapping in `Node::Transpose` when `time_axis == 1`.
    #[allow(clippy::too_many_arguments)]
    fn finish_2d_recurrence(
        &mut self,
        state_var: &str,
        state_line: usize,
        state_ty: Ty,
        state_decl: &StanDecl,
        time_axis: usize,
        time_plate: Plate,
        other_dim: Dim,
        carry_name: String,
        init_expr: Expr,
        step_expr: Expr,
    ) -> Res<()> {
        let at = |r: Refusal| r.at(state_line);
        let init_lifted = match init_expr.lift_comps().map_err(at) {
            Ok(v) => v,
            Err(err) => return self.refuse_name(state_var, err),
        };
        let step_lifted = match step_expr.lift_comps().map_err(at) {
            Ok(v) => v,
            Err(err) => return self.refuse_name(state_var, err),
        };
        let init_range = self.enforced_range(state_decl, &init_lifted);
        let step_range = init_range.and_then(|ir| {
            let sr = self.enforced_range(state_decl, &step_lifted)?;
            Ok(ir.join(sr))
        });
        let scan_range = match step_range {
            Ok(r) => r,
            Err(err) => return self.refuse_name(state_var, err),
        };
        if !init_lifted.is_defined(Need::EveryDraw) || !step_lifted.is_defined(Need::EveryDraw) {
            return self.refuse_name(
                state_var,
                Refusal::new(
                    format!("recurrence {state_var} that may be undefined"),
                    "both the initial value and recurrence step must be defined for every draw",
                )
                .at(state_line),
            );
        }
        let scan_ty = Ty::matrix(time_plate.dim.clone(), other_dim);
        let scan_expr = Expr::new(
            Node::Scan {
                plate: time_plate,
                init: Box::new(init_lifted),
                carry: carry_name,
                step: Box::new(step_lifted),
                select_init: true,
            },
            scan_ty,
        );
        let bound_expr = if time_axis == 1 {
            Expr::new(Node::Transpose(Box::new(scan_expr)), state_ty)
        } else {
            Expr::new(scan_expr.node, state_ty)
        };
        self.bind(state_var, bound_expr, scan_range, state_line);
        Ok(())
    }

    /// Lowers a 2D outer-time recurrence `for (t in 2:T) { ... }` whose body updates a single
    /// initialized 2D variable via whole-slice assignment (`state[t] = ...`), an inner channel
    /// loop (`for (k in 1:K) state[t, k] = ...`), or static channel assignments (`state[t, 1] = ...; ...`).
    #[allow(clippy::too_many_lines)]
    fn try_2d_time_recurrence_loop(
        &mut self,
        var: &str,
        time_dim: &Dim,
        body: &[StanStmt],
        line: usize,
    ) -> Res<bool> {
        enum Body2D<'a> {
            WholeSlice {
                locals: Vec<&'a StanDecl>,
                value: &'a StanExpr,
                assign_line: usize,
            },
            InnerLoop {
                outer_locals: Vec<&'a StanDecl>,
                inner_var: &'a str,
                inner_end: &'a StanExpr,
                inner_line: usize,
                inner_locals: Vec<&'a StanDecl>,
                value: &'a StanExpr,
                assign_line: usize,
            },
            StaticSlots {
                locals: Vec<&'a StanDecl>,
                slots: Vec<(usize, &'a StanExpr, usize)>,
            },
        }

        // Split leading straight-line local declarations from the update statement(s).
        let mut outer_locals = Vec::new();
        let mut idx = 0;
        while idx < body.len() {
            if let StanStmt::Decl(d) = &body[idx] {
                outer_locals.push(d);
                idx += 1;
            } else {
                break;
            }
        }
        let updates = &body[idx..];
        if updates.is_empty() {
            return Ok(false);
        }

        // Identify the single target variable name referenced by the updates.
        let target_name: &str = match updates {
            [StanStmt::Assign { target, .. }] => target.as_str(),
            [StanStmt::For { body: ibody, .. }] => {
                let Some(StanStmt::Assign { target, .. }) =
                    ibody.iter().find(|s| matches!(s, StanStmt::Assign { .. }))
                else {
                    return Ok(false);
                };
                target.as_str()
            }
            _ => {
                let Some(StanStmt::Assign { target, .. }) = updates.first() else {
                    return Ok(false);
                };
                if !updates
                    .iter()
                    .all(|s| matches!(s, StanStmt::Assign { target: t, .. } if t == target))
                {
                    return Ok(false);
                }
                target.as_str()
            }
        };

        // Fail closed cleanly if static channel initialization at `t = 1` was incomplete.
        if let Some(Name::RecurrenceInitPartial { .. }) = self.scope.names.get(target_name) {
            return refuse(
                format!("incomplete recurrence initialization for {target_name}"),
                "initialize every channel at `t = 1` before the recurrence loop",
            )
            .map_err(|r| r.at(line));
        }

        let Some(Name::RecurrenceInit {
            ty: state_ty,
            decl: state_decl,
            init: state_init,
            time_axis,
        }) = self.scope.names.get(target_name).cloned()
        else {
            return Ok(false);
        };
        let dims = state_ty.dims();
        if dims.len() != 2 || dims[time_axis] != *time_dim {
            return Ok(false);
        }
        let other_dim = dims[1 - time_axis].clone();
        let state_var = target_name.to_owned();

        // Parse the body shape.
        let parsed = match updates {
            [
                StanStmt::Assign {
                    target,
                    indices,
                    value,
                    line: aline,
                },
            ] if target == target_name
                && matches_2d_whole_slice_at_var(indices, var, time_axis) =>
            {
                Body2D::WholeSlice {
                    locals: outer_locals,
                    value,
                    assign_line: *aline,
                }
            }
            [
                StanStmt::For {
                    var: ivar,
                    start: istart,
                    end: iend,
                    body: ibody,
                    line: inner_loop_line,
                },
            ] if is_one(istart) => {
                let mut inner_locals = Vec::new();
                let mut j = 0;
                while j < ibody.len() {
                    if let StanStmt::Decl(d) = &ibody[j] {
                        inner_locals.push(d);
                        j += 1;
                    } else {
                        break;
                    }
                }
                let [
                    StanStmt::Assign {
                        target,
                        indices,
                        value,
                        line: aline,
                    },
                ] = &ibody[j..]
                else {
                    return Ok(false);
                };
                if target != target_name || !matches_2d_elem_at_vars(indices, var, ivar, time_axis)
                {
                    return Ok(false);
                }
                Body2D::InnerLoop {
                    outer_locals,
                    inner_var: ivar.as_str(),
                    inner_end: iend,
                    inner_line: *inner_loop_line,
                    inner_locals,
                    value,
                    assign_line: *aline,
                }
            }
            _ => {
                // Static channel assignments: `state[t, 1] = ...; state[t, 2] = ...; ...`
                let Some(static_len) = self.scope.dims.static_size(&other_dim) else {
                    return Ok(false);
                };
                let mut slots = Vec::with_capacity(updates.len());
                let mut seen = vec![false; static_len];
                for stmt in updates {
                    let StanStmt::Assign {
                        target,
                        indices,
                        value,
                        line: aline,
                    } = stmt
                    else {
                        return Ok(false);
                    };
                    if target != target_name {
                        return Ok(false);
                    }
                    let Some(one_based) = extract_2d_static_slot_at_var(indices, var, time_axis)
                    else {
                        return Ok(false);
                    };
                    let Some(slot) = usize::try_from(one_based - 1)
                        .ok()
                        .filter(|&s| s < static_len)
                    else {
                        return refuse(
                            format!("out-of-bounds channel index in recurrence {state_var}"),
                            "channel index exceeds the declared static size",
                        )
                        .map_err(|r| r.at(*aline));
                    };
                    if seen[slot] {
                        return refuse(
                            format!("duplicate channel assignment in recurrence {state_var}"),
                            "assign each static channel at most once per recurrence step",
                        )
                        .map_err(|r| r.at(*aline));
                    }
                    seen[slot] = true;
                    slots.push((slot, value, *aline));
                }
                if !seen.iter().all(|&s| s) {
                    return refuse(
                        format!("incomplete channel recurrence for {state_var}"),
                        "assign every static channel once inside the recurrence loop",
                    )
                    .map_err(|r| r.at(line));
                }
                Body2D::StaticSlots {
                    locals: outer_locals,
                    slots,
                }
            }
        };

        self.check_recurrence_loop_var(var, line)?;
        let time_plate = Plate {
            var: var.to_owned(),
            dim: time_dim.clone(),
        };
        let carry_name = self.fresh_carry_name(&state_var);
        let carry_ty = Ty::vector(other_dim.clone());
        let elem_ty = state_ty.first_removed().first_removed();

        let shadowed_t = self
            .scope
            .names
            .insert(var.to_owned(), Name::Value(Expr::plate(&time_plate)));

        let translate_pass = |this: &mut Self, carry_param: bool| -> Res<(Expr, usize)> {
            let carry_expr = Expr::new(
                Node::Var {
                    name: carry_name.clone(),
                    kind: VarKind::Carry { param: carry_param },
                    range: Range::ALL,
                },
                carry_ty.clone(),
            );
            this.scope.recurrence_carry = Some(RecurrenceCarry {
                var: state_var.clone(),
                time_var: var.to_owned(),
                time_axis: Some(time_axis),
                required_plate_var: None,
                carry_expr,
            });
            let res = match &parsed {
                Body2D::WholeSlice {
                    locals,
                    value,
                    assign_line,
                } => {
                    let saved_locals = this.bind_recurrence_locals(locals)?;
                    let r = this
                        .scope
                        .expr(value, *assign_line)
                        .and_then(|v| assign(&carry_ty, v).map_err(|e| e.at(*assign_line)))
                        .map(|v| (v, *assign_line));
                    this.restore_names(saved_locals);
                    r
                }
                Body2D::InnerLoop {
                    outer_locals,
                    inner_var,
                    inner_end,
                    inner_line,
                    inner_locals,
                    value,
                    assign_line,
                } => {
                    if *inner_var == var {
                        return Err(redeclared(inner_var, *inner_line));
                    }
                    this.check_recurrence_loop_var(inner_var, *inner_line)?;
                    let idim = this
                        .scope
                        .dims
                        .resolve(inner_end)
                        .map_err(|r| r.at(*inner_line))?;
                    if idim != other_dim {
                        return refuse(
                            "loop over a different size",
                            "the inner recurrence loop must run over the variable's channel dimension",
                        )
                        .map_err(|r| r.at(*inner_line));
                    }
                    let inner_plate = Plate {
                        var: (*inner_var).to_owned(),
                        dim: idim,
                    };
                    let saved_outer = this.bind_recurrence_locals(outer_locals)?;
                    let prev_inner = this.scope.names.insert(
                        (*inner_var).to_owned(),
                        Name::Value(Expr::plate(&inner_plate)),
                    );
                    let r = (|| {
                        let saved_inner = this.bind_recurrence_locals(inner_locals)?;
                        let body_res = this
                            .scope
                            .expr(value, *assign_line)
                            .and_then(|v| assign(&elem_ty, v).map_err(|e| e.at(*assign_line)));
                        this.restore_names(saved_inner);
                        let body = body_res?;
                        let mut fresh = this.new_frame(inner_plate.clone());
                        let _ = write!(fresh.plate.var, "#{}", fresh.id);
                        let renamed = body
                            .replace_plates(&[(inner_plate.clone(), Expr::plate(&fresh.plate))])
                            .map_err(|e| e.at(*assign_line))?;
                        let comp = Expr::new(
                            Node::Comp {
                                vars: vec![fresh.plate],
                                body: Box::new(renamed),
                            },
                            carry_ty.clone(),
                        );
                        Ok((comp, *assign_line))
                    })();
                    this.restore_names(vec![((*inner_var).to_owned(), prev_inner)]);
                    this.restore_names(saved_outer);
                    r
                }
                Body2D::StaticSlots { locals, slots } => {
                    let saved_locals = this.bind_recurrence_locals(locals)?;
                    let r = (|| {
                        let mut ordered = vec![None; slots.len()];
                        let mut first_line = line;
                        for (i, &(slot, value, aline)) in slots.iter().enumerate() {
                            if i == 0 {
                                first_line = aline;
                            }
                            let raw = this.scope.expr(value, aline)?;
                            let val = assign(&elem_ty, raw).map_err(|e| e.at(aline))?;
                            ordered[slot] = Some(val);
                        }
                        let elems: Vec<Expr> = ordered.into_iter().flatten().collect();
                        Ok((Expr::new(Node::VecLit(elems), carry_ty.clone()), first_line))
                    })();
                    this.restore_names(saved_locals);
                    r
                }
            };
            this.scope.recurrence_carry = None;
            res
        };

        let step_result = translate_pass(self, false).and_then(|(step, aline)| {
            if state_init.depends_on_param() || step.depends_on_param() {
                translate_pass(self, true)
            } else {
                Ok((step, aline))
            }
        });
        match shadowed_t {
            Some(previous) => self.scope.names.insert(var.to_owned(), previous),
            None => self.scope.names.remove(var),
        };
        let (state_step, state_line) = match step_result {
            Ok(pair) => pair,
            Err(err) => return self.refuse_name(&state_var, err).map(|()| true),
        };
        self.finish_2d_recurrence(
            &state_var,
            state_line,
            state_ty,
            &state_decl,
            time_axis,
            time_plate,
            other_dim,
            carry_name,
            state_init,
            state_step,
        )?;
        Ok(true)
    }

    /// Lowers an outer-plate, inner-time 2D recurrence:
    /// `for (c in 1:C) { x[c, 1] = init_c; for (t in 2:T) x[c, t] = step(x[c, t - 1]); }`
    /// (and symmetric `x[1, c]` / `x[t, c]`, or separated init followed by `for (c in 1:C) for (t in 2:T) ...`).
    #[allow(clippy::too_many_lines)]
    fn try_outer_plate_recurrence_loop(
        &mut self,
        plate_var: &str,
        plate_end: &StanExpr,
        body: &[StanStmt],
        line: usize,
    ) -> Res<bool> {
        struct OuterTarget<'a> {
            name: &'a str,
            time_axis: usize,
            time_var: &'a str,
            time_end: &'a StanExpr,
            time_line: usize,
            init_rhs: Option<(&'a StanExpr, usize)>,
            inner_locals: Vec<&'a StanDecl>,
            step_rhs: &'a StanExpr,
            step_line: usize,
        }
        if !body
            .iter()
            .any(|s| matches!(s, StanStmt::For { start, .. } if is_two(start)))
        {
            return Ok(false);
        }
        let Ok(other_dim) = self.scope.dims.resolve(plate_end) else {
            return Ok(false);
        };

        // Partition body into optional leading local decls, optional `t = 1` init assigns,
        // and one or more `for (t in 2:T)` recurrence loops.

        let mut outer_locals: Vec<&StanDecl> = Vec::new();
        let mut inits: BTreeMap<&str, (usize, &StanExpr, usize)> = BTreeMap::new();
        let mut targets: Vec<OuterTarget<'_>> = Vec::new();
        let mut seen_step_targets: BTreeSet<&str> = BTreeSet::new();

        for stmt in body {
            match stmt {
                StanStmt::Decl(d) if targets.is_empty() && inits.is_empty() => {
                    outer_locals.push(d);
                }
                StanStmt::Assign {
                    target,
                    indices,
                    value,
                    line: aline,
                } if targets.is_empty() => {
                    let Some(time_axis) = match_2d_init_at_plate(indices, plate_var) else {
                        return Ok(false);
                    };
                    if inits
                        .insert(target.as_str(), (time_axis, value, *aline))
                        .is_some()
                    {
                        return Ok(false);
                    }
                }
                StanStmt::For {
                    var: tvar,
                    start: tstart,
                    end: tend,
                    body: tbody,
                    line: tline,
                } if is_two(tstart) => {
                    let mut inner_locals = Vec::new();
                    let mut j = 0;
                    while j < tbody.len() {
                        if let StanStmt::Decl(d) = &tbody[j] {
                            inner_locals.push(d);
                            j += 1;
                        } else {
                            break;
                        }
                    }
                    let [
                        StanStmt::Assign {
                            target,
                            indices,
                            value,
                            line: sline,
                        },
                    ] = &tbody[j..]
                    else {
                        return Ok(false);
                    };
                    let Some(time_axis) = match_2d_step_at_plate_and_time(indices, plate_var, tvar)
                    else {
                        return Ok(false);
                    };
                    if !seen_step_targets.insert(target.as_str()) {
                        return Ok(false);
                    }
                    let init_rhs = match inits.remove(target.as_str()) {
                        Some((init_axis, init_e, init_l)) if init_axis == time_axis => {
                            Some((init_e, init_l))
                        }
                        Some(_) => return Ok(false),
                        None => None,
                    };
                    targets.push(OuterTarget {
                        name: target.as_str(),
                        time_axis,
                        time_var: tvar.as_str(),
                        time_end: tend,
                        time_line: *tline,
                        init_rhs,
                        inner_locals,
                        step_rhs: value,
                        step_line: *sline,
                    });
                }
                _ => return Ok(false),
            }
        }

        if targets.is_empty() || !inits.is_empty() {
            return Ok(false);
        }

        // Verify every target is a matching 2D `Declared` (if initialized inline) or `RecurrenceInit`.
        for t in &targets {
            match (t.init_rhs.is_some(), self.scope.names.get(t.name)) {
                (true, Some(Name::Declared { ty, depth: 0, .. }))
                    if ty.dims().len() == 2 && ty.dims()[1 - t.time_axis] == other_dim => {}
                (
                    false,
                    Some(Name::RecurrenceInit {
                        ty, time_axis: ta, ..
                    }),
                ) if *ta == t.time_axis
                    && ty.dims().len() == 2
                    && ty.dims()[1 - t.time_axis] == other_dim => {}
                _ => return Ok(false),
            }
        }

        self.check_recurrence_loop_var(plate_var, line)?;
        let outer_plate = Plate {
            var: plate_var.to_owned(),
            dim: other_dim.clone(),
        };
        let carry_ty = Ty::vector(other_dim.clone());

        // Translate all inline `t = 1` initializations BEFORE finishing any `for (t in 2:T)` loop,
        // matching Stan's execution order (so `b[c, 1]` cannot read `a[c, 2]` or `a[C, 1]`).
        let mut prepared = Vec::with_capacity(targets.len());
        let shadowed_c_init = self
            .scope
            .names
            .insert(plate_var.to_owned(), Name::Value(Expr::plate(&outer_plate)));
        for t in targets {
            if t.time_var == plate_var {
                self.restore_names(vec![(plate_var.to_owned(), shadowed_c_init)]);
                return Err(redeclared(t.time_var, t.time_line));
            }
            if let Err(err) = self.check_recurrence_loop_var(t.time_var, t.time_line) {
                self.restore_names(vec![(plate_var.to_owned(), shadowed_c_init)]);
                return Err(err);
            }
            let time_dim = match self
                .scope
                .dims
                .resolve(t.time_end)
                .map_err(|r| r.at(t.time_line))
            {
                Ok(d) => d,
                Err(err) => {
                    self.restore_names(vec![(plate_var.to_owned(), shadowed_c_init)]);
                    return Err(err);
                }
            };
            let (state_ty, state_decl, pre_init) = match self.scope.names.get(t.name).cloned() {
                Some(Name::Declared { ty, decl, .. }) => (ty, decl, None),
                Some(Name::RecurrenceInit { ty, decl, init, .. }) => (ty, decl, Some(init)),
                _ => unreachable!("verified above"),
            };
            if state_ty.dims()[t.time_axis] != time_dim {
                self.restore_names(vec![(plate_var.to_owned(), shadowed_c_init)]);
                return refuse(
                    "loop over a different size",
                    "the recurrence loop must run over the variable's declared time dimension",
                )
                .map_err(|r| r.at(t.time_line));
            }
            let state_var = t.name.to_owned();
            let elem_ty = state_ty.first_removed().first_removed();
            let init_res: Res<Expr> = match (pre_init, t.init_rhs) {
                (Some(init), None) => Ok(init),
                (None, Some((init_e, init_l))) => {
                    let saved_outer = match self.bind_recurrence_locals(&outer_locals) {
                        Ok(s) => s,
                        Err(err) => {
                            self.restore_names(vec![(plate_var.to_owned(), shadowed_c_init)]);
                            return Err(err);
                        }
                    };
                    let r = self
                        .scope
                        .expr(init_e, init_l)
                        .and_then(|v| assign(&elem_ty, v).map_err(|e| e.at(init_l)))
                        .and_then(|body| {
                            let mut fresh = self.new_frame(outer_plate.clone());
                            let _ = write!(fresh.plate.var, "#{}", fresh.id);
                            let renamed = body
                                .replace_plates(&[(outer_plate.clone(), Expr::plate(&fresh.plate))])
                                .map_err(|e| e.at(init_l))?;
                            Ok(Expr::new(
                                Node::Comp {
                                    vars: vec![fresh.plate],
                                    body: Box::new(renamed),
                                },
                                carry_ty.clone(),
                            ))
                        });
                    self.restore_names(saved_outer);
                    r
                }
                _ => unreachable!("verified above"),
            };
            let state_init = match init_res {
                Ok(v) => v,
                Err(err) => {
                    self.restore_names(vec![(plate_var.to_owned(), shadowed_c_init)]);
                    return self.refuse_name(&state_var, err).map(|()| true);
                }
            };
            prepared.push((t, time_dim, state_ty, state_decl, elem_ty, state_init));
        }
        self.restore_names(vec![(plate_var.to_owned(), shadowed_c_init)]);

        // Now translate each inner `for (t in 2:T)` recurrence in order, recording every
        // finished target in `outer_plate_siblings` so later sibling targets in the same
        // outer `for (c in 1:C)` loop can only read it at the exact same plate index `c`.
        let prev_siblings = std::mem::take(&mut self.scope.outer_plate_siblings);
        for (t, time_dim, state_ty, state_decl, elem_ty, state_init) in prepared {
            let state_var = t.name.to_owned();
            let time_plate = Plate {
                var: t.time_var.to_owned(),
                dim: time_dim,
            };
            let carry_name = self.fresh_carry_name(&state_var);

            let shadowed_c = self
                .scope
                .names
                .insert(plate_var.to_owned(), Name::Value(Expr::plate(&outer_plate)));
            let shadowed_t = self
                .scope
                .names
                .insert(t.time_var.to_owned(), Name::Value(Expr::plate(&time_plate)));

            let translate_pass = |this: &mut Self, carry_param: bool| -> Res<Expr> {
                let carry_expr = Expr::new(
                    Node::Var {
                        name: carry_name.clone(),
                        kind: VarKind::Carry { param: carry_param },
                        range: Range::ALL,
                    },
                    carry_ty.clone(),
                );
                this.scope.recurrence_carry = Some(RecurrenceCarry {
                    var: state_var.clone(),
                    time_var: t.time_var.to_owned(),
                    time_axis: Some(t.time_axis),
                    required_plate_var: Some(plate_var.to_owned()),
                    carry_expr,
                });
                let saved_outer = match this.bind_recurrence_locals(&outer_locals) {
                    Ok(s) => s,
                    Err(e) => {
                        this.scope.recurrence_carry = None;
                        return Err(e);
                    }
                };
                let r = (|| {
                    let saved_inner = this.bind_recurrence_locals(&t.inner_locals)?;
                    let step_res = this
                        .scope
                        .expr(t.step_rhs, t.step_line)
                        .and_then(|v| assign(&elem_ty, v).map_err(|e| e.at(t.step_line)));
                    this.restore_names(saved_inner);
                    let body = step_res?;
                    let mut fresh = this.new_frame(outer_plate.clone());
                    let _ = write!(fresh.plate.var, "#{}", fresh.id);
                    let renamed = body
                        .replace_plates(&[(outer_plate.clone(), Expr::plate(&fresh.plate))])
                        .map_err(|e| e.at(t.step_line))?;
                    Ok(Expr::new(
                        Node::Comp {
                            vars: vec![fresh.plate],
                            body: Box::new(renamed),
                        },
                        carry_ty.clone(),
                    ))
                })();
                this.restore_names(saved_outer);
                this.scope.recurrence_carry = None;
                r
            };

            let step_result = translate_pass(self, false).and_then(|step| {
                if state_init.depends_on_param() || step.depends_on_param() {
                    translate_pass(self, true)
                } else {
                    Ok(step)
                }
            });

            self.restore_names(vec![
                (plate_var.to_owned(), shadowed_c),
                (t.time_var.to_owned(), shadowed_t),
            ]);

            let state_step = match step_result {
                Ok(s) => s,
                Err(err) => {
                    self.scope.outer_plate_siblings = prev_siblings;
                    return self.refuse_name(&state_var, err).map(|()| true);
                }
            };
            if let Err(err) = self.finish_2d_recurrence(
                &state_var,
                t.step_line,
                state_ty,
                &state_decl,
                t.time_axis,
                time_plate,
                other_dim.clone(),
                carry_name,
                state_init,
                state_step,
            ) {
                self.scope.outer_plate_siblings = prev_siblings;
                return Err(err);
            }
            self.scope
                .outer_plate_siblings
                .insert(state_var, (plate_var.to_owned(), t.time_axis));
        }
        self.scope.outer_plate_siblings = prev_siblings;
        Ok(true)
    }

    /// Lowers a standalone `for (c in 1:C) { x[c, 1] = ...; }` (or `x[1, k] = ...`)
    /// initialization loop preceding a 2D recurrence loop in `rest`.
    fn try_recurrence_init_loop(
        &mut self,
        plate_var: &str,
        plate_end: &StanExpr,
        body: &[StanStmt],
        line: usize,
        rest: &[StanStmt],
    ) -> Res<bool> {
        if body.is_empty() {
            return Ok(false);
        }
        let Ok(other_dim) = self.scope.dims.resolve(plate_end) else {
            return Ok(false);
        };
        let mut entries = Vec::with_capacity(body.len());
        let mut seen = BTreeSet::new();
        for stmt in body {
            let StanStmt::Assign {
                target,
                indices,
                value,
                line: aline,
            } = stmt
            else {
                return Ok(false);
            };
            let Some(time_axis) = match_2d_init_at_plate(indices, plate_var) else {
                return Ok(false);
            };
            if !seen.insert(target.as_str()) {
                return Ok(false);
            }
            if has_2d_recurrence_loop_for(target, rest) != Some(time_axis) {
                return Ok(false);
            }
            let Some(Name::Declared { ty, depth: 0, decl }) = self.scope.names.get(target).cloned()
            else {
                return Ok(false);
            };
            if ty.dims().len() != 2 || ty.dims()[1 - time_axis] != other_dim {
                return Ok(false);
            }
            entries.push((target.clone(), ty, decl, time_axis, value, *aline));
        }
        self.check_recurrence_loop_var(plate_var, line)?;
        let plate = Plate {
            var: plate_var.to_owned(),
            dim: other_dim.clone(),
        };
        let carry_ty = Ty::vector(other_dim);
        let shadowed = self
            .scope
            .names
            .insert(plate_var.to_owned(), Name::Value(Expr::plate(&plate)));
        for (target, ty, decl, time_axis, value, aline) in entries {
            let elem_ty = ty.first_removed().first_removed();
            let res = self
                .scope
                .expr(value, aline)
                .and_then(|v| assign(&elem_ty, v).map_err(|e| e.at(aline)))
                .and_then(|body| {
                    let mut fresh = self.new_frame(plate.clone());
                    let _ = write!(fresh.plate.var, "#{}", fresh.id);
                    let renamed = body
                        .replace_plates(&[(plate.clone(), Expr::plate(&fresh.plate))])
                        .map_err(|e| e.at(aline))?;
                    Ok(Expr::new(
                        Node::Comp {
                            vars: vec![fresh.plate],
                            body: Box::new(renamed),
                        },
                        carry_ty.clone(),
                    ))
                });
            match res {
                Ok(init) => {
                    self.scope.names.insert(
                        target,
                        Name::RecurrenceInit {
                            ty,
                            decl,
                            init,
                            time_axis,
                        },
                    );
                }
                Err(err) => {
                    self.restore_names(vec![(plate_var.to_owned(), shadowed)]);
                    return self.refuse_name(&target, err).map(|()| true);
                }
            }
        }
        self.restore_names(vec![(plate_var.to_owned(), shadowed)]);
        Ok(true)
    }

    fn is_loop_var(&self, name: &str) -> bool {
        self.loops.iter().any(|f| f.plate.var == name)
    }

    fn new_frame(&mut self, plate: Plate) -> Frame {
        self.next_frame += 1;
        Frame {
            plate,
            id: self.next_frame,
        }
    }

    #[allow(clippy::too_many_lines)]
    fn declaration(&mut self, decl: &StanDecl, rest: &[StanStmt]) -> Res<()> {
        let name = &decl.name;
        if self.is_loop_var(name) {
            return Err(redeclared(name, decl.line));
        }
        let writes = Writes::of(name, rest);
        if let Some(init) = &decl.init
            && self.block == Block::TransformedData
            && self.scope.dims.is_alias(name)
            && writes.total() == 0
        {
            check_name(name).map_err(|r| r.at(decl.line))?;
            // The name may already belong to the dimension it sizes.
            match self.scope.expr(init, decl.line) {
                Ok(value) => {
                    self.scope.names.insert(name.clone(), Name::Value(value));
                }
                Err(err) => self.refuse_name(name, err)?,
            }
            return Ok(());
        }
        if decl.ty.base == StanBaseType::Real
            && decl.ty.is_scalar()
            && !decl.ty.is_constrained()
            && writes.assigned == 0
            && writes.index_accumulated == 0
            && (writes.accumulated > 0
                || (self.block == Block::TransformedParameters
                    && self.model_accumulators.contains(name)))
        {
            self.scope.names.insert(name.clone(), Name::Accumulator);
            let terms = match &decl.init {
                Some(init) => self.target_terms(init, decl.line)?,
                None => Vec::new(),
            };
            let accumulator = Accumulator {
                terms,
                counted: 0,
                line: decl.line,
            };
            if let Some(previous) = self.accumulated.insert(name.clone(), accumulator) {
                check_counted(name, &previous)?;
            }
            return Ok(());
        }
        let is_recurrence = writes.assigned >= 2
            && writes.accumulated == 0
            && writes.index_accumulated == 0
            && !has_unsupported_writes(name, rest)
            && decl.init.is_none()
            && self.loops.is_empty()
            && is_recurrence_in_rest(name, rest);
        let static_build_len = if !is_recurrence
            && decl.init.is_none()
            && writes.accumulated == 0
            && writes.assigned >= 2
            && !has_unsupported_writes(name, rest)
        {
            self.scope.declared_type(decl).ok().and_then(|ty| {
                let last_dim = ty.dims().last()?.clone();
                let k = self.scope.dims.static_size(&last_dim)?;
                (writes.assigned == k && is_static_element_build(name, k, rest)).then_some(k)
            })
        } else {
            None
        };
        let rank_one = decl.ty.array_dims.len() + decl.ty.type_dims.len() == 1;
        let is_ssa_reassign = writes.total() >= 1
            && !has_unsupported_writes(name, rest)
            && all_writes_are_mutable_local(name, rank_one, decl.init.is_some(), rest);
        let is_index_accum = decl.init.is_some()
            && writes.assigned == 0
            && writes.accumulated == 0
            && writes.index_accumulated >= 1
            && !has_unsupported_writes(name, rest);
        if writes.total() + usize::from(decl.init.is_some()) > 1
            && !is_recurrence
            && static_build_len.is_none()
            && !is_ssa_reassign
            && !is_index_accum
        {
            // The construct around the writes explains more than their number.
            for stmt in rest {
                if let StanStmt::Unsupported {
                    construct,
                    hint,
                    body,
                    line,
                } = stmt
                    && Writes::of(name, body).total() > 0
                {
                    return self.refuse_name(name, Refusal::new(*construct, *hint).at(*line));
                }
            }
            let refusal = Refusal::new(
                format!("reassignment of {name}"),
                "`.num` bindings are immutable; write the final value as one expression",
            );
            return self.refuse_name(name, refusal.at(decl.line));
        }
        let ty = check_name(name)
            .map_err(|r| r.at(decl.line))
            .and_then(|()| self.scope.declared_type(decl));
        match ty {
            Ok(ty) => {
                let depth = self.loops.len();
                if is_ssa_reassign || is_index_accum {
                    self.locals_meta.insert(
                        name.clone(),
                        LocalMeta {
                            ty: ty.clone(),
                            depth,
                            decl: Box::new(decl.clone()),
                            version: 0,
                        },
                    );
                } else {
                    self.locals_meta.remove(name);
                }
                let entry = if let Some(static_len) = static_build_len {
                    Name::StaticBuild {
                        ty,
                        depth,
                        decl: Box::new(decl.clone()),
                        static_len,
                        loop_vars: None,
                        elems: vec![None; static_len],
                    }
                } else {
                    Name::Declared {
                        ty,
                        depth,
                        decl: Box::new(decl.clone()),
                    }
                };
                self.scope.names.insert(name.clone(), entry);
            }
            Err(err) => return self.refuse_name(name, err),
        }
        match &decl.init {
            Some(init) => self.assignment(name, &[], init, decl.line, rest),
            None => Ok(()),
        }
    }

    #[allow(clippy::too_many_lines)]
    fn assignment(
        &mut self,
        target: &str,
        indices: &[StanIndex],
        value: &StanExpr,
        line: usize,
        rest: &[StanStmt],
    ) -> Res<()> {
        if self.loops.is_empty()
            && let [StanIndex::At(idx)] = indices
            && is_one(idx)
            && has_recurrence_loop_for(target, rest)
            && let Some(Name::Declared { ty, depth: 0, decl }) =
                self.scope.names.get(target).cloned()
            && ty.dims().len() == 1
        {
            let res = self
                .scope
                .expr(value, line)
                .and_then(|v| assign(&ty.first_removed(), v).map_err(|r| r.at(line)));
            match res {
                Ok(init) => {
                    self.scope.names.insert(
                        target.to_owned(),
                        Name::RecurrenceInit {
                            ty,
                            decl,
                            init,
                            time_axis: 0,
                        },
                    );
                    return Ok(());
                }
                Err(err) => return self.refuse_name(target, err),
            }
        }
        // 2D recurrence whole-slice initialization at `t = 1`:
        // `state[1] = init_vec;`, `state[1, :] = init_vec;`, or `adstock[:, 1] = init_vec;`.
        if self.loops.is_empty()
            && let Some(time_axis) = match_2d_whole_slice_init(indices)
            && has_2d_recurrence_loop_for(target, rest) == Some(time_axis)
            && let Some(Name::Declared { ty, depth: 0, decl }) =
                self.scope.names.get(target).cloned()
            && ty.dims().len() == 2
        {
            let other_dim = ty.dims()[1 - time_axis].clone();
            let carry_ty = Ty::vector(other_dim);
            let res = self
                .scope
                .expr(value, line)
                .and_then(|v| assign(&carry_ty, v).map_err(|r| r.at(line)));
            match res {
                Ok(init) => {
                    self.scope.names.insert(
                        target.to_owned(),
                        Name::RecurrenceInit {
                            ty,
                            decl,
                            init,
                            time_axis,
                        },
                    );
                    return Ok(());
                }
                Err(err) => return self.refuse_name(target, err),
            }
        }
        // 2D recurrence static-channel initialization at `t = 1`:
        // `state[1, 1] = x0; state[1, 2] = y0; state[1, 3] = z0;` (or `[k, 1]`).
        if self.loops.is_empty() {
            let partial_state = match self.scope.names.get(target).cloned() {
                Some(Name::RecurrenceInitPartial {
                    ty,
                    decl,
                    time_axis,
                    static_len,
                    elems,
                }) => Some((ty, decl, time_axis, static_len, elems)),
                Some(Name::Declared { ty, depth: 0, decl })
                    if ty.dims().len() == 2
                        && let Some(time_axis) = has_2d_recurrence_loop_for(target, rest)
                        && let Some(static_len) =
                            self.scope.dims.static_size(&ty.dims()[1 - time_axis])
                        && extract_2d_static_init_slot(indices, time_axis).is_some() =>
                {
                    Some((ty, decl, time_axis, static_len, vec![None; static_len]))
                }
                _ => None,
            };
            if let Some((ty, decl, time_axis, static_len, mut elems)) = partial_state {
                let at = |r: Refusal| r.at(line);
                let res: Res<Option<Expr>> = (|| {
                    let Some(one_based) = extract_2d_static_init_slot(indices, time_axis) else {
                        return refuse(
                            format!("invalid recurrence initialization of {target}"),
                            "initialize every static channel at `t = 1` with a literal 1-based index",
                        )
                        .map_err(at);
                    };
                    let Some(slot) = usize::try_from(one_based - 1)
                        .ok()
                        .filter(|&s| s < static_len)
                    else {
                        return refuse(
                            "out-of-bounds static index",
                            "channel index exceeds the declared static size",
                        )
                        .map_err(at);
                    };
                    if elems[slot].is_some() {
                        return refuse(
                            format!("reassignment of {target}"),
                            "each static channel must be initialized at most once at `t = 1`",
                        )
                        .map_err(at);
                    }
                    let elem_ty = ty.first_removed().first_removed();
                    let raw = self.scope.expr(value, line)?;
                    let val = assign(&elem_ty, raw).map_err(at)?;
                    elems[slot] = Some(val);
                    if elems.iter().all(Option::is_some) {
                        let other_dim = ty.dims()[1 - time_axis].clone();
                        let all_elems: Vec<Expr> = elems.into_iter().flatten().collect();
                        Ok(Some(Expr::new(
                            Node::VecLit(all_elems),
                            Ty::vector(other_dim),
                        )))
                    } else {
                        self.scope.names.insert(
                            target.to_owned(),
                            Name::RecurrenceInitPartial {
                                ty: ty.clone(),
                                decl: decl.clone(),
                                time_axis,
                                static_len,
                                elems,
                            },
                        );
                        Ok(None)
                    }
                })();
                return match res {
                    Ok(Some(init)) => {
                        self.scope.names.insert(
                            target.to_owned(),
                            Name::RecurrenceInit {
                                ty,
                                decl,
                                init,
                                time_axis,
                            },
                        );
                        Ok(())
                    }
                    Ok(None) => Ok(()),
                    Err(err) => self.refuse_name(target, err),
                };
            }
        }
        if let Some(Name::StaticBuild {
            ty,
            depth,
            decl,
            static_len,
            mut loop_vars,
            mut elems,
        }) = self.scope.names.get(target).cloned()
        {
            let at = |r: Refusal| r.at(line);
            let res: Res<Option<(Expr, Range)>> = (|| {
                let Some((last_idx, lead_indices)) = indices.split_last() else {
                    return refuse(
                        "partial or repeated assignment",
                        "assign every static element once",
                    )
                    .map_err(at);
                };
                let StanIndex::At(lit_expr) = last_idx else {
                    return refuse(
                        "partial or repeated assignment",
                        "assign every static element with a literal 1-based index",
                    )
                    .map_err(at);
                };
                let Some(slot_one_based) = literal_int_index(lit_expr) else {
                    return refuse(
                        "partial or repeated assignment",
                        "assign every static element with a literal 1-based index",
                    )
                    .map_err(at);
                };
                let Some(slot) = usize::try_from(slot_one_based - 1)
                    .ok()
                    .filter(|&s| s < static_len)
                else {
                    return refuse("out-of-bounds static index", "index exceeds static size")
                        .map_err(at);
                };
                if elems[slot].is_some() {
                    return refuse(
                        format!("reassignment of {target}"),
                        "each static element must be assigned at most once",
                    )
                    .map_err(at);
                }
                let mut vars = Vec::with_capacity(lead_indices.len());
                for idx in lead_indices {
                    let plate = match idx {
                        StanIndex::At(e) => match self.scope.expr(e, line)?.node {
                            Node::Plate(p) => Some(p),
                            _ => None,
                        },
                        StanIndex::All | StanIndex::Range { .. } => None,
                    };
                    let Some(p) = plate else {
                        return refuse(
                            "partial or repeated assignment",
                            "leading indices of a static element build must be loop variables",
                        )
                        .map_err(at);
                    };
                    vars.push(p);
                }
                let enclosing: BTreeSet<&Plate> =
                    self.loops[depth..].iter().map(|f| &f.plate).collect();
                if vars.len() != enclosing.len()
                    || vars.iter().collect::<BTreeSet<_>>() != enclosing
                {
                    return refuse(
                        "partial or repeated assignment",
                        "all static element assignments must share the same enclosing loops",
                    )
                    .map_err(at);
                }
                let dims = ty.dims();
                if vars.len() + 1 != dims.len() || vars.iter().zip(&dims).any(|(v, d)| v.dim != *d)
                {
                    return refuse(
                        "loop over a different size",
                        "the loop must run over the size the variable is declared with",
                    )
                    .map_err(at);
                }
                if let Some(prev) = &loop_vars
                    && prev != &vars
                {
                    return refuse(
                        "partial or repeated assignment",
                        "all static element assignments must use the same loop order",
                    )
                    .map_err(at);
                }
                loop_vars = Some(vars.clone());
                let mut elem_ty = ty.clone();
                for _ in 0..=vars.len() {
                    elem_ty = elem_ty.first_removed();
                }
                let val = self.scope.expr(value, line)?;
                let val = assign(&elem_ty, val).map_err(at)?;
                elems[slot] = Some(val);

                if elems.iter().all(Option::is_some) {
                    let all_elems: Vec<Expr> = elems.into_iter().flatten().collect();
                    let mut vec_ty = ty.clone();
                    for _ in &vars {
                        vec_ty = vec_ty.first_removed();
                    }
                    let vec_lit = Expr::new(Node::VecLit(all_elems), vec_ty);
                    let built = if vars.is_empty() {
                        vec_lit
                    } else {
                        let mut unique = Vec::new();
                        let mut renames = Vec::new();
                        for plate in vars {
                            let mut fresh = self.new_frame(plate.clone());
                            let _ = write!(fresh.plate.var, "#{}", fresh.id);
                            renames.push((plate, Expr::plate(&fresh.plate)));
                            unique.push(fresh.plate);
                        }
                        Expr::new(
                            Node::Comp {
                                vars: unique,
                                body: Box::new(vec_lit.replace_plates(&renames).map_err(at)?),
                            },
                            ty.clone(),
                        )
                    };
                    let range = self.enforced_range(&decl, &built)?;
                    Ok(Some((built, range)))
                } else {
                    self.scope.names.insert(
                        target.to_owned(),
                        Name::StaticBuild {
                            ty,
                            depth,
                            decl,
                            static_len,
                            loop_vars,
                            elems,
                        },
                    );
                    Ok(None)
                }
            })();
            return match res {
                Ok(Some((built, range))) => {
                    // Bind at the declaration's loop depth (outside the current build loops if declared outside).
                    let saved_loops = self.loops.split_off(depth);
                    self.bind(target, built, range, line);
                    self.loops.extend(saved_loops);
                    Ok(())
                }
                Ok(None) => Ok(()),
                Err(err) => self.refuse_name(target, err),
            };
        }
        if indices.is_empty()
            && matches!(self.scope.names.get(target), Some(Name::Accumulator))
            && let Some(added) = extract_self_add(target, value)
        {
            let terms = self.target_terms(added, line)?;
            let accumulator = self.accumulated.entry(target.to_owned()).or_default();
            accumulator.terms.extend(terms);
            accumulator.line = line;
            return Ok(());
        }
        // Declarative 1D scatter update: `Yl[Jmi] = Ymi;` (or `Yl[k] = val;`) on an initialized
        // 1D local vector/array -> `Yl_2 = scatter(Yl, Jmi, Ymi)`.
        if let [StanIndex::At(idx_stan)] = indices
            && let Some(Name::Value(prev)) = self.scope.names.get(target).cloned()
            && let Some(meta) = self.locals_meta.get(target).cloned()
            && meta.depth == self.loops.len()
            && meta.ty.rank() == 1
        {
            let at = |r: Refusal| r.at(line);
            let res: Res<(Expr, Range)> = (|| {
                let idx = self.scope.expr(idx_stan, line)?;
                if idx.ty.scalar != Scalar::Int || idx.ty.rank() > 1 || idx.depends_on_param() {
                    return refuse(
                        format!("scatter index on {target}"),
                        "scatter indices must be a parameter-free integer or 1D integer data array",
                    )
                    .map_err(at);
                }
                let raw_val = self.scope.expr(value, line)?;
                if raw_val.ty.dims() != idx.ty.dims() {
                    return refuse(
                        format!("scatter value shape on {target}"),
                        "assigned values must match the length of the index array",
                    )
                    .map_err(at);
                }
                let val = raw_val.promote_scalar(meta.ty.scalar).map_err(at)?;
                let scattered =
                    Expr::new(Node::Call("scatter", vec![prev, idx, val]), meta.ty.clone());
                let range = self.enforced_range(&meta.decl, &scattered)?;
                Ok((scattered, range))
            })();
            return match res {
                Ok((scattered, range)) => {
                    self.partial.retain(|(n, _)| n != target);
                    let next_ver = meta.version + 1;
                    if let Some(m) = self.locals_meta.get_mut(target) {
                        m.version = next_ver;
                    }
                    let ssa_name = self.fresh_ssa_name(target, next_ver);
                    self.bind_as(target, &ssa_name, scattered, range, line);
                    Ok(())
                }
                Err(err) => self.refuse_name(target, err),
            };
        }
        if indices.is_empty()
            && matches!(self.scope.names.get(target), Some(Name::Value(_)))
            && let Some(meta) = self.locals_meta.get(target).cloned()
            && meta.depth == self.loops.len()
        {
            let res = self
                .scope
                .expr(value, line)
                .and_then(|v| assign(&meta.ty, v).map_err(|r| r.at(line)))
                .and_then(|v| {
                    let range = self.enforced_range(&meta.decl, &v)?;
                    Ok((v, range))
                });
            return match res {
                Ok((val, range)) => {
                    // If the previous version of `target` was partial and never read before
                    // being overwritten, refuse now rather than letting reads of the new
                    // version hide the unread partial definition.
                    if let Some(pos) = self.partial.iter().rposition(|(n, _)| n == target) {
                        let prev = self.partial.remove(pos);
                        self.check_read(&prev)?;
                    }
                    let next_ver = meta.version + 1;
                    if let Some(m) = self.locals_meta.get_mut(target) {
                        m.version = next_ver;
                    }
                    let ssa_name = self.fresh_ssa_name(target, next_ver);
                    self.bind_as(target, &ssa_name, val, range, line);
                    Ok(())
                }
                Err(err) => self.refuse_name(target, err),
            };
        }
        let result = match self.scope.names.get(target).cloned() {
            Some(Name::Declared { ty, depth, decl }) => self
                .assigned_value(&ty, depth, indices, value, line)
                .and_then(|value| {
                    let range = self.enforced_range(&decl, &value)?;
                    Ok((value, range))
                }),
            Some(Name::Refused(_)) => return Ok(()),
            Some(_) => refuse(
                format!("reassignment of {target}"),
                "`.num` bindings are immutable; write the final value as one expression",
            )
            .map_err(|r| r.at(line)),
            None => Err(StanImportError::Parse {
                line,
                message: format!("assignment to undeclared `{target}`"),
            }),
        };
        match result {
            Ok((value, range)) => {
                self.bind(target, value, range, line);
                Ok(())
            }
            Err(err) => self.refuse_name(target, err),
        }
    }

    /// Lowers `lps[k] += expr;` inside a full loop over an initialized container
    /// (e.g. `vector[K] lps = log_w; for (k in 1:K) lps[k] += ...; target += log_sum_exp(lps);`).
    #[allow(clippy::too_many_lines)]
    fn index_plus_eq(
        &mut self,
        target: &str,
        indices: &[StanIndex],
        value: &StanExpr,
        line: usize,
    ) -> Res<()> {
        let at = |r: Refusal| r.at(line);
        if matches!(self.scope.names.get(target), Some(Name::Refused(_))) {
            return Ok(());
        }
        let res: Res<(Expr, Range)> = (|| {
            if expr_mentions_ident(value, target) {
                return refuse(
                    format!("self-referential indexed += on {target}"),
                    "the right-hand side of `lps[k] += ...` cannot read `lps`",
                )
                .map_err(at);
            }
            let Some(Name::Value(prev)) = self.scope.names.get(target).cloned() else {
                return refuse(
                    format!("indexed += on {target}"),
                    "initialize the container before updating every element once in a full loop",
                )
                .map_err(at);
            };
            let Some(meta) = self.locals_meta.get(target).cloned() else {
                return refuse(
                    format!("indexed += on {target}"),
                    "initialize the local container before updating its elements in a loop",
                )
                .map_err(at);
            };
            let mut vars = Vec::with_capacity(indices.len());
            for index in indices {
                let plate = match index {
                    StanIndex::At(idx) => match self.scope.expr(idx, line)?.node {
                        Node::Plate(p) => Some(p),
                        _ => None,
                    },
                    StanIndex::All | StanIndex::Range { .. } => None,
                };
                vars.push(plate);
            }
            let vars: Option<Vec<Plate>> = vars.into_iter().collect();
            let enclosing: BTreeSet<&Plate> =
                self.loops[meta.depth..].iter().map(|f| &f.plate).collect();
            let covers_loops = |vars: &Vec<Plate>| {
                !vars.is_empty()
                    && vars.len() == enclosing.len()
                    && vars.iter().collect::<BTreeSet<_>>() == enclosing
            };
            let Some(vars) = vars.filter(covers_loops) else {
                return refuse(
                    format!("partial or unlooped indexed += on {target}"),
                    "update every element once in a `for` loop over the container's full size",
                )
                .map_err(at);
            };
            let dims = meta.ty.dims();
            if vars.len() > dims.len() || vars.iter().zip(&dims).any(|(v, d)| v.dim != *d) {
                return refuse(
                    "loop over a different size",
                    "the loop must run over the size the variable is declared with",
                )
                .map_err(at);
            }
            let mut elem_ty = meta.ty.clone();
            for _ in &vars {
                elem_ty = elem_ty.first_removed();
            }
            let prev_base = match prev.node {
                Node::Local { def, .. } => *def,
                _ => prev,
            };
            let prev_elem = prev_base.at_plates(&vars).map_err(at)?;
            let rhs = self.scope.expr(value, line)?;
            let sum = Expr::bin(BinOp::Add, prev_elem, rhs).map_err(at)?;
            let body = assign(&elem_ty, sum).map_err(at)?;
            let mut unique = Vec::with_capacity(vars.len());
            let mut renames = Vec::with_capacity(vars.len());
            for plate in vars {
                let mut fresh = self.new_frame(plate.clone());
                let _ = write!(fresh.plate.var, "#{}", fresh.id);
                renames.push((plate, Expr::plate(&fresh.plate)));
                unique.push(fresh.plate);
            }
            let comp = Expr::new(
                Node::Comp {
                    vars: unique,
                    body: Box::new(body.replace_plates(&renames).map_err(at)?),
                },
                meta.ty.clone(),
            );
            let range = self.enforced_range(&meta.decl, &comp)?;
            Ok((comp, range))
        })();
        match res {
            Ok((comp, range)) => {
                // Previous value was consumed elementwise by the update.
                self.partial.retain(|(n, _)| n != target);
                if let Some(meta) = self.locals_meta.get(target).cloned() {
                    let next_ver = meta.version + 1;
                    if let Some(m) = self.locals_meta.get_mut(target) {
                        m.version = next_ver;
                    }
                    let ssa_name = self.fresh_ssa_name(target, next_ver);
                    self.bind_as(target, &ssa_name, comp, range, line);
                } else {
                    self.bind(target, comp, range, line);
                }
                Ok(())
            }
            Err(err) => self.refuse_name(target, err),
        }
    }

    /// Stan rejects a draw whose transformed parameter violates its declared
    /// constraint. `.num` has no such check, so the constraint must hold for
    /// every draw. Returns the range that the value then has.
    fn enforced_range(&mut self, decl: &StanDecl, value: &Expr) -> Res<Range> {
        let known = value.range();
        if self.block == Block::GeneratedQuantities || !decl.ty.is_constrained() {
            return Ok(known);
        }
        let mut bounds = Vec::new();
        for bound in [&decl.ty.constraint.lower, &decl.ty.constraint.upper] {
            bounds.push(match bound {
                Some(bound) => Some(self.scope.expr(bound, decl.line)?),
                None => None,
            });
        }
        // Without parameters the check has the same result for every draw.
        if !value.depends_on_param() && !bounds.iter().flatten().any(Expr::depends_on_param) {
            return Ok(known.within(self.declared_range(decl)));
        }
        // NaN violates every constraint, so the range alone proves nothing.
        let defined = value.is_defined(Need::EveryDraw)
            && bounds
                .iter()
                .flatten()
                .all(|b| b.is_defined(Need::EveryDraw));
        let upper = bounds.pop().flatten();
        let lower = bounds.pop().flatten();
        let holds = match decl.ty.base {
            StanBaseType::Simplex => is_softmax(value),
            StanBaseType::Ordered
            | StanBaseType::PositiveOrdered
            | StanBaseType::SumToZeroVector
            | StanBaseType::UnitVector
            | StanBaseType::CholeskyFactorCorr
            | StanBaseType::CovMatrix
            | StanBaseType::CorrMatrix
            | StanBaseType::CholeskyFactorCov => false,
            _ => {
                lower.is_none_or(|lo| known.lo >= lo.range().hi)
                    && upper.is_none_or(|hi| known.hi <= hi.range().lo)
            }
        };
        if defined && holds {
            return Ok(known);
        }
        refuse(
            format!("constraint on transformed parameter {}", decl.name),
            "Stan rejects draws that violate it, and `.num` has no such check; remove the constraint if it always holds, or give the parameters bounds that imply it",
        )
        .map_err(|r| r.at(decl.line))
    }

    fn assigned_value(
        &mut self,
        ty: &Ty,
        depth: usize,
        indices: &[StanIndex],
        value: &StanExpr,
        line: usize,
    ) -> Res<Expr> {
        let at = |r: Refusal| r.at(line);
        let mut vars = Vec::new();
        for index in indices {
            let plate = match index {
                StanIndex::At(idx) => match self.scope.expr(idx, line)?.node {
                    Node::Plate(p) => Some(p),
                    _ => None,
                },
                StanIndex::All | StanIndex::Range { .. } => None,
            };
            vars.push(plate);
        }
        let vars: Option<Vec<Plate>> = vars.into_iter().collect();
        let enclosing: BTreeSet<&Plate> = self.loops[depth..].iter().map(|f| &f.plate).collect();
        let covers_loops = |vars: &Vec<Plate>| {
            vars.len() == enclosing.len() && vars.iter().collect::<BTreeSet<_>>() == enclosing
        };
        let Some(vars) = vars.filter(covers_loops) else {
            return refuse(
                "partial or repeated assignment",
                "assign the whole variable once, or every element once in a loop over its full size",
            )
            .map_err(at);
        };
        let dims = ty.dims();
        if vars.len() > dims.len() || vars.iter().zip(&dims).any(|(v, d)| v.dim != *d) {
            return refuse(
                "loop over a different size",
                "the loop must run over the size the variable is declared with",
            )
            .map_err(at);
        }
        let mut element = ty.clone();
        for _ in &vars {
            element = element.first_removed();
        }
        let body = self.scope.expr(value, line)?;
        let body = assign(&element, body).map_err(at)?;
        if vars.is_empty() {
            return Ok(body);
        }
        // Unique names keep nested containers from capturing each other's index.
        let mut unique = Vec::new();
        let mut renames = Vec::new();
        for plate in vars {
            let mut fresh = self.new_frame(plate.clone());
            let _ = write!(fresh.plate.var, "#{}", fresh.id);
            renames.push((plate, Expr::plate(&fresh.plate)));
            unique.push(fresh.plate);
        }
        let node = Node::Comp {
            vars: unique,
            body: Box::new(body.replace_plates(&renames).map_err(at)?),
        };
        Ok(Expr::new(node, ty.clone()))
    }

    /// Records that `name` has no `.num` form; using it is then an error.
    ///
    /// # Errors
    /// Statements that run for every draw may reject it or, in `_lp` functions,
    /// change `target`, so there an unused definition is an error too.
    fn refuse_name(&mut self, name: &str, err: StanImportError) -> Res<()> {
        match self.block {
            Block::TransformedParameters | Block::Model => return Err(err),
            Block::TransformedData => self.omitted.push((name.to_owned(), err.clone())),
            Block::GeneratedQuantities => {}
        }
        self.scope.names.insert(name.to_owned(), Name::Refused(err));
        Ok(())
    }

    /// Makes `name` stand for `value`: as a `.num` binding when it has one,
    /// otherwise by substitution where it is used.
    fn bind(&mut self, name: &str, value: Expr, range: Range, line: usize) {
        self.bind_as(name, name, value, range, line);
    }

    fn fresh_ssa_name(&mut self, base: &str, mut version: usize) -> String {
        loop {
            let candidate = format!("{base}_{}", version + 1);
            if !self.idents.contains(&candidate)
                && !self.globals.contains(&candidate)
                && !self
                    .leaves
                    .iter()
                    .any(|l| l.defines() == Some(candidate.as_str()))
            {
                self.idents.insert(candidate.clone());
                return candidate;
            }
            version += 1;
        }
    }

    /// Binds Stan variable `stan_name` to `value`, emitting any `.num` binding under `emit_name`.
    fn bind_as(
        &mut self,
        stan_name: &str,
        emit_name: &str,
        value: Expr,
        range: Range,
        line: usize,
    ) {
        if self.block != Block::GeneratedQuantities
            && value.depends_on_param()
            && !value.is_defined(Need::EveryDraw)
        {
            // Another loop or an earlier SSA version may have used `stan_name`.
            self.scope.reads.remove(stan_name);
            self.partial.push((stan_name.to_owned(), line));
        }
        let structural = value.is_covariance() || matches!(value.node, Node::Cholesky(_));
        // `.num` evaluates bindings for every draw, needed or not.
        let bound = if structural
            || self.block == Block::GeneratedQuantities
            || !value.is_defined(Need::EveryDraw)
        {
            value
        } else if !self.loops.is_empty() {
            if matches!(value.node, Node::Comp { .. }) {
                value
            } else {
                let ty = value.ty.clone();
                let node = Node::Local {
                    name: emit_name.to_owned(),
                    def: Box::new(value),
                };
                Expr::new(node, ty)
            }
        } else {
            let collides_with_gq = self.block == Block::Model && self.gq_names.contains(emit_name);
            let effective_name = if collides_with_gq
                || (!self.if_guards.is_empty()
                    && self.leaves.iter().any(|l| l.defines() == Some(emit_name)))
            {
                self.fresh_ssa_name(emit_name, 1)
            } else {
                emit_name.to_owned()
            };
            match self.top_level_binding(&effective_name, value.clone(), range, line) {
                Ok(var) => var,
                Err(refusal) => {
                    self.warnings.push(format!(
                        "Line {line}: `{stan_name}` is written out where it is used, not bound: {} ({}).",
                        refusal.construct, refusal.hint
                    ));
                    value
                }
            }
        };
        if self.block == Block::GeneratedQuantities && bound.has_rng() {
            if self.gq_names.contains(stan_name) {
                self.scope.rng_gq_vars.insert(stan_name.to_owned());
            } else {
                self.scope.rng_local_vars.insert(stan_name.to_owned());
                self.scope.rng_local_consumed.remove(stan_name);
            }
        }
        self.scope
            .names
            .insert(stan_name.to_owned(), Name::Value(bound));
    }

    fn top_level_binding(
        &mut self,
        name: &str,
        value: Expr,
        range: Range,
        line: usize,
    ) -> Result<Expr, Refusal> {
        if self.leaves.iter().any(|l| l.defines() == Some(name)) {
            return refuse(
                format!("two variables named {name}"),
                "`.num` has one scope for all bindings; rename one of them",
            );
        }
        let logical = value.ty.clone();
        let mut value = value.lift_comps()?;
        // Named dimensions make a stored transpose unnecessary.
        let transposed = matches!(value.node, Node::Transpose(_));
        if let Node::Transpose(inner) = value.node {
            value = *inner;
        }
        let mut facts = self.facts.clone();
        facts.check(&value)?;
        self.facts = facts;
        let node = Node::Var {
            name: name.to_owned(),
            kind: VarKind::Binding {
                param: value.depends_on_param(),
                defined: value.is_defined(Need::Always),
                symmetric: value.is_symmetric(),
            },
            range,
        };
        let var = Expr::new(node, value.ty.clone());
        self.leaves.push(Leaf {
            line,
            frames: Vec::new(),
            kind: LeafKind::Bind {
                name: name.to_owned(),
                value,
            },
        });
        if !transposed {
            return Ok(var);
        }
        self.warnings.push(format!(
            "Line {line}: `{name}` is stored transposed, with dimensions [{}].",
            var.ty.dims().join(", ")
        ));
        Ok(Expr::new(Node::Transpose(Box::new(var)), logical))
    }

    // ---- Densities --------------------------------------------------------

    /// Lowers the right-hand side of `target +=`.
    #[allow(clippy::too_many_lines)]
    fn target_terms(&mut self, expr: &StanExpr, line: usize) -> Res<Vec<Leaf>> {
        let at = |r: Refusal| r.at(line);
        let mut terms = Vec::new();
        split_sum(expr, false, &mut terms);
        let is_density = |e: &StanExpr| {
            matches!(e, StanExpr::Ident(n) if matches!(self.scope.names.get(n), Some(Name::Accumulator)))
                || split_weight(e).is_some()
        };
        if !terms.iter().any(|(_, term)| is_density(term)) {
            // Splitting would change how a vector sum broadcasts its scalars.
            let value = self.scope.expr(expr, line)?;
            return Ok(self.potential(value, line)?.into_iter().collect());
        }

        // Recognize `brms` truncated positive-support prior normalizers:
        // `d_lpdf(x | [nu,] loc, s) - k * d_lccdf(0 | [nu,] loc, s)` for `student_t`, `normal`, `cauchy`.
        let mut consumed = vec![false; terms.len()];
        let mut trunc_zero_for = vec![false; terms.len()];
        let mut extra_potentials: Vec<Leaf> = Vec::new();

        for (lccdf_idx, (neg, term)) in terms.iter().enumerate() {
            if !*neg {
                continue;
            }
            let Some((k_weights, lccdf_name, lccdf_val, lccdf_args_stan)) = split_weight(term)
            else {
                continue;
            };
            let Some((dist, "lccdf")) = density_name(lccdf_name) else {
                continue;
            };
            if !matches!(dist, "student_t" | "normal" | "cauchy") {
                continue;
            }
            let Ok(val_expr) = self.scope.expr(lccdf_val, line) else {
                continue;
            };
            if !val_expr.is_literal(0.0) {
                continue;
            }
            let Ok(lccdf_args) = self.scope.exprs(lccdf_args_stan, line) else {
                continue;
            };
            let (nu_opt, loc, scale) = match (dist, lccdf_args.as_slice()) {
                ("normal" | "cauchy", [loc, scale]) => (None, loc, scale),
                ("student_t", [nu, loc, scale]) => (Some(nu), loc, scale),
                _ => continue,
            };
            // Restrict strictly to scalar hyperparameters so vectorized `d_lccdf(0 | vec, ...)`
            // (which sums over the vector and is then multiplied by `k`) is never mis-rewritten.
            if !loc.ty.is_scalar()
                || !scale.ty.is_scalar()
                || nu_opt.is_some_and(|nu| !nu.ty.is_scalar())
            {
                continue;
            }
            if !scale.is_valid_scale(self.scope.need)
                || nu_opt.is_some_and(|nu| !nu.is_valid_scale(self.scope.need))
            {
                continue;
            }
            let Ok(k_opt) = self.weight(&k_weights, line) else {
                continue;
            };
            let k_expr = k_opt.unwrap_or_else(|| Expr::int(1));

            // Search for a matching positive-support `d_lpdf`/`d_lupdf(x | ...)` in the same sum.
            let mut matched_pair: Option<(usize, Param, Expr)> = None;
            for (p_idx, (p_neg, p_term)) in terms.iter().enumerate() {
                if *p_neg || consumed[p_idx] || p_idx == lccdf_idx {
                    continue;
                }
                let Some((p_weights, p_name, p_val, p_args_stan)) = split_weight(p_term) else {
                    continue;
                };
                if !p_weights.is_empty() {
                    continue;
                }
                let Some((p_dist, p_suf)) = density_name(p_name) else {
                    continue;
                };
                if p_dist != dist || !matches!(p_suf, "lpdf" | "lupdf") {
                    continue;
                }
                let Ok(p_target) = self.scope.expr(p_val, line) else {
                    continue;
                };
                let Some(param) = self.target_param(&p_target) else {
                    continue;
                };
                if !matches!(param.support, Support::Positive) {
                    continue;
                }
                let Ok(p_args) = self.scope.exprs(p_args_stan, line) else {
                    continue;
                };
                if p_args == lccdf_args {
                    matched_pair = Some((p_idx, param, p_target));
                    break;
                }
            }

            if let Some((p_idx, _param, p_target)) = matched_pair {
                let target_dims = p_target.ty.dims();
                let k_matches_count = k_matches_elem_count(&k_expr, &target_dims, &self.scope.dims);
                if loc.is_literal(0.0) {
                    // `d_lccdf(0 | [nu,] 0, s) == -ln(2)` identically for all valid `nu, s > 0`.
                    // `fold_half` folds `d_lpdf(x | [nu,] 0, s)` into `half_d`, adding `+ N_x * ln(2)`.
                    // Emit exact `(k - N_x) * ln(2)` only when `k` does not statically equal `N_x`.
                    consumed[lccdf_idx] = true;
                    if !k_matches_count {
                        let count_expr = elem_count_expr(&target_dims).map_err(at)?;
                        let diff = Expr::bin(BinOp::Sub, k_expr, count_expr).map_err(at)?;
                        let offset =
                            Expr::bin(BinOp::Mul, diff, Expr::real(std::f64::consts::LN_2))
                                .map_err(at)?;
                        extra_potentials.push(self.constant_potential(offset, line)?);
                    }
                } else if matches!(dist, "normal" | "cauchy") && k_matches_count {
                    // Exact `| trunc(0, _)` handles both constant and parameter-dependent `loc, s`.
                    consumed[lccdf_idx] = true;
                    trunc_zero_for[p_idx] = true;
                } else {
                    // Non-zero location with constant hyperparameters: compute exact `-k * lccdf(0 | ...)`.
                    let lccdf_const = match dist {
                        "normal" => eval_const_real(loc)
                            .zip(eval_const_real(scale))
                            .filter(|&(_, s)| s > 0.0)
                            .map(|(m, s)| numenomics_core::special::normal_lccdf(-m / s)),
                        "cauchy" => eval_const_real(loc)
                            .zip(eval_const_real(scale))
                            .filter(|&(_, s)| s > 0.0)
                            .map(|(m, s)| (s.atan2(-m) / std::f64::consts::PI).ln()),
                        "student_t" => nu_opt
                            .and_then(eval_const_real)
                            .zip(eval_const_real(loc))
                            .zip(eval_const_real(scale))
                            .filter(|&((nu, _), s)| nu > 0.0 && s > 0.0)
                            .map(|((nu, m), s)| {
                                numenomics_core::special::student_t_lccdf(0.0, nu, m, s)
                            }),
                        _ => None,
                    };
                    if let Some(lccdf_val) = lccdf_const.filter(|v| v.is_finite()) {
                        consumed[lccdf_idx] = true;
                        let offset =
                            Expr::bin(BinOp::Mul, k_expr, Expr::real(-lccdf_val)).map_err(at)?;
                        extra_potentials.push(self.constant_potential(offset, line)?);
                    }
                }
            } else if loc.is_literal(0.0) && !k_expr.depends_on_param() {
                // Standalone `- k * d_lccdf(0 | [nu,] 0, s)` with zero location equals constant `+k * ln(2)`
                // independent of `nu` and `s` (even if `nu` or `s` is a parameter).
                consumed[lccdf_idx] = true;
                self.warnings.push(format!(
                    "Line {line}: `{lccdf_name}(0 | ...)` with zero location is constant `-ln(2)` and does not depend on parameters."
                ));
            }
        }

        let mut leaves = Vec::new();
        for (idx, (negative, term)) in terms.into_iter().enumerate() {
            if consumed[idx] {
                continue;
            }
            if let StanExpr::Ident(name) = term
                && matches!(self.scope.names.get(name), Some(Name::Accumulator))
            {
                leaves.extend(self.expand_accumulator(name, negative, line)?);
            } else if let Some((weights, name, value, args)) = split_weight(term) {
                let weight = self.weight(&weights, line)?;
                leaves.extend(self.density_term(
                    negative,
                    weight,
                    trunc_zero_for[idx],
                    name,
                    value,
                    args,
                    line,
                )?);
            } else {
                let mut value = self.scope.expr(term, line)?;
                if !value.ty.is_scalar() {
                    return refuse(
                        "vector added to a density call",
                        "put the vector in its own `target +=` statement",
                    )
                    .map_err(at);
                }
                if negative {
                    value = Expr::neg(value);
                }
                leaves.extend(self.potential(value, line)?);
            }
        }
        leaves.extend(extra_potentials);
        Ok(leaves)
    }

    /// Emits a scalar constant/data potential offset (e.g. exact truncated-prior normalizer),
    /// gated by any enclosing `if` guards.
    fn constant_potential(&mut self, value: Expr, line: usize) -> Res<Leaf> {
        let at = |r: Refusal| r.at(line);
        let value = match self.active_guard().map_err(at)? {
            Some(guard) => Expr::map("select", vec![guard, value, Expr::real(0.0)]).map_err(at)?,
            None => value,
        };
        self.facts.check(&value).map_err(at)?;
        Ok(self.leaf(Vec::new(), LeafKind::Potential(value), line))
    }

    fn expand_accumulator(&mut self, name: &str, negative: bool, line: usize) -> Res<Vec<Leaf>> {
        let at = |r: Refusal| r.at(line);
        if negative || !self.loops.is_empty() {
            return refuse(
                format!("scaled or repeated accumulator {name}"),
                "add the accumulator to `target` once, outside loops",
            )
            .map_err(at);
        }
        let guard = self.active_guard().map_err(at)?;
        let terms = {
            let accumulator = self.accumulated.entry(name.to_owned()).or_default();
            let declares = |leaf: &Leaf| leaf.defines().is_some();
            if accumulator.terms[..accumulator.counted]
                .iter()
                .any(declares)
            {
                return refuse(
                    format!("prior in {name} counted twice"),
                    "`.num` declares each parameter with one prior; add the accumulator to `target` once",
                )
                .map_err(at);
            }
            accumulator.counted = accumulator.terms.len();
            accumulator.terms.clone()
        };
        let Some(guard) = guard else {
            return Ok(terms);
        };
        let mut out = Vec::with_capacity(terms.len());
        for leaf in terms {
            out.extend(self.gate_accumulated_leaf(leaf, &guard, line)?);
        }
        Ok(out)
    }

    /// Applies an active consumption-site `if` guard to a leaf expanded from an accumulator
    /// (e.g. `lprior += ...; if (flag) target += lprior;`).
    fn gate_accumulated_leaf(&mut self, leaf: Leaf, guard: &Expr, line: usize) -> Res<Vec<Leaf>> {
        let at = |r: Refusal| r.at(line);
        match leaf.kind {
            LeafKind::Observe {
                value,
                category,
                mut density,
            } => {
                let skip = guard.clone().simplify_not();
                density.mi = Some(combine_mi(density.mi, skip).map_err(at)?);
                if let Some(mi) = &density.mi {
                    self.facts.check(mi).map_err(at)?;
                }
                Ok(vec![Leaf {
                    kind: LeafKind::Observe {
                        value,
                        category,
                        density,
                    },
                    ..leaf
                }])
            }
            LeafKind::Potential(value) => {
                let gated =
                    Expr::map("select", vec![guard.clone(), value, Expr::real(0.0)]).map_err(at)?;
                self.facts.check(&gated).map_err(at)?;
                Ok(vec![Leaf {
                    kind: LeafKind::Potential(gated),
                    ..leaf
                }])
            }
            LeafKind::Latent {
                name,
                target,
                support,
                density: Some(density),
            } => {
                let lp_expr = self.density_to_lpdf_expr(target, &density).map_err(at)?;
                let gated = Expr::map("select", vec![guard.clone(), lp_expr, Expr::real(0.0)])
                    .map_err(at)?;
                self.facts.check(&gated).map_err(at)?;

                // Declare the parameter unconditionally with `flat()` (0.0 log-density when
                // the consumption guard is false), and attach the guarded prior as a potential.
                let param = self
                    .params
                    .iter()
                    .find(|p| p.name == name)
                    .cloned()
                    .ok_or_else(|| {
                        Refusal::new(
                            format!("conditional prior on {name} in accumulator"),
                            "move the prior inside the `if` block directly",
                        )
                        .at(line)
                    })?;
                let flat_target = Expr::new(
                    Node::Var {
                        name: param.name.clone(),
                        kind: VarKind::Param,
                        range: param.support.range(),
                    },
                    param.ty.clone(),
                );
                let array_of_intrinsic =
                    param.support.intrinsic_rank() > 0 && !param.ty.array.is_empty();
                let (flat_target, flat_frames) = if array_of_intrinsic {
                    let frames = self.batch_frames(&param.ty.array, param.line)?;
                    (flat_target.at_plates(&plates(&frames)).map_err(at)?, frames)
                } else {
                    (flat_target, Vec::new())
                };
                self.facts.check(&flat_target).map_err(at)?;
                self.facts.dims.extend(param.ty.dims());
                let flat_leaf = Leaf {
                    line: param.line,
                    frames: flat_frames,
                    kind: LeafKind::Latent {
                        name,
                        target: flat_target,
                        support,
                        density: None,
                    },
                };
                let pot_leaf = Leaf {
                    line: leaf.line,
                    frames: leaf.frames,
                    kind: LeafKind::Potential(gated),
                };
                Ok(vec![flat_leaf, pot_leaf])
            }
            other => Ok(vec![Leaf {
                kind: other,
                ..leaf
            }]),
        }
    }

    /// Converts a declarative `Density` into its exact normalized `.num` log-density expression
    /// when gating a prior expanded from an accumulator inside a conditional `if` block.
    fn density_to_lpdf_expr(&self, target: Expr, density: &Density) -> Result<Expr, Refusal> {
        if density.mi.is_some()
            || matches!(density.modifier, Modifier::Trunc(..) | Modifier::Cens(..))
        {
            return refuse(
                "truncated or censored prior in conditionally consumed accumulator",
                "put the conditional prior inside the `if` block directly or apply it unconditionally",
            );
        }
        let (stan_dist, lpdf_args, half_offset) = match (density.family, density.args.as_slice()) {
            (DistFamily::Normal, args) => ("normal", args.to_vec(), false),
            (DistFamily::HalfNormal, [s]) => ("normal", vec![Expr::int(0), s.clone()], true),
            (DistFamily::Cauchy, args) => ("cauchy", args.to_vec(), false),
            (DistFamily::HalfCauchy, [s]) => ("cauchy", vec![Expr::int(0), s.clone()], true),
            (DistFamily::StudentT, args) => ("student_t", args.to_vec(), false),
            (DistFamily::HalfStudentT, [nu, s]) => {
                ("student_t", vec![nu.clone(), Expr::int(0), s.clone()], true)
            }
            (DistFamily::Laplace, args) => ("double_exponential", args.to_vec(), false),
            (DistFamily::Logistic, args) => ("logistic", args.to_vec(), false),
            (DistFamily::Gumbel, args) => ("gumbel", args.to_vec(), false),
            (DistFamily::Exponential, args) => ("exponential", args.to_vec(), false),
            (DistFamily::LogNormal, args) => ("lognormal", args.to_vec(), false),
            (DistFamily::Gamma, args) => ("gamma", args.to_vec(), false),
            (DistFamily::InvGamma, args) => ("inv_gamma", args.to_vec(), false),
            (DistFamily::Beta, args) => ("beta", args.to_vec(), false),
            (DistFamily::BetaProportion, args) => ("beta_proportion", args.to_vec(), false),
            (DistFamily::Pareto, args) => ("pareto", args.to_vec(), false),
            (DistFamily::MvNormal, args) => ("multi_normal", args.to_vec(), false),
            (DistFamily::MvNormalChol, args) => ("multi_normal_cholesky", args.to_vec(), false),
            (DistFamily::MvStudentT, args) => ("multi_student_t", args.to_vec(), false),
            (DistFamily::MvStudentTChol, args) => {
                ("multi_student_t_cholesky", args.to_vec(), false)
            }
            _ => {
                return refuse(
                    format!(
                        "conditional `{}` prior in accumulator",
                        density.family.as_str()
                    ),
                    "apply this prior unconditionally or write its log density directly in `target +=`",
                );
            }
        };
        let mut lp = crate::functions::lpdf(stan_dist, target, lpdf_args, self.scope.need, false)?;
        if half_offset {
            lp = Expr::bin(BinOp::Add, lp, Expr::real(std::f64::consts::LN_2))?;
        }
        if let Modifier::Weight(w) = &density.modifier {
            lp = Expr::bin(BinOp::Mul, w.clone(), lp)?;
        }
        Ok(lp)
    }

    /// Every accumulated term must reach `target`, and every definition that
    /// can fail must be read.
    fn check_everything_counted(&self) -> Res<()> {
        for (name, accumulator) in &self.accumulated {
            check_counted(name, accumulator)?;
        }
        self.partial.iter().try_for_each(|p| self.check_read(p))
    }

    /// Dropping an unread definition would drop its effect on invalid draws.
    fn check_read(&self, (name, line): &(String, usize)) -> Res<()> {
        if self.scope.reads.contains(name) {
            return Ok(());
        }
        refuse(
            format!("unused variable {name} that may be undefined"),
            "its definition fails for some draws, and nothing reads it; remove it, or move it to `generated quantities`",
        )
        .map_err(|r| r.at(*line))
    }

    fn weight(&mut self, factors: &[&StanExpr], line: usize) -> Res<Option<Expr>> {
        let at = |r: Refusal| r.at(line);
        let mut weight: Option<Expr> = None;
        for factor in factors {
            let value = self.scope.expr(factor, line)?;
            if !value.ty.is_scalar() {
                return refuse(
                    "vector weight",
                    "write `for (n in 1:N) target += w[n] * d_lpdf(y[n] | ...)`",
                )
                .map_err(at);
            }
            weight = Some(match weight {
                Some(w) => Expr::bin(BinOp::Mul, w, value).map_err(at)?,
                None => value,
            });
        }
        Ok(weight.filter(|w| !w.is_literal(1.0)))
    }

    #[allow(clippy::too_many_arguments)]
    fn density_term(
        &mut self,
        negative: bool,
        weight: Option<Expr>,
        trunc_zero: bool,
        name: &str,
        value: &StanExpr,
        args: &[StanExpr],
        line: usize,
    ) -> Res<Vec<Leaf>> {
        self.scope.check_not_user_defined(name, line)?;
        let (dist, suffix) = density_name(name).expect("`split_weight` found a density");
        let cumulative = matches!(suffix, "lcdf" | "lccdf");
        let unnormalized = matches!(suffix, "lupdf" | "lupmf");
        let refusal = match &weight {
            _ if negative => Some((
                format!("subtracted {name}"),
                "for truncation write `y ~ d(...) T[lower, upper]`",
            )),
            Some(_) if cumulative => Some((
                format!("weighted {name}"),
                "`.num` weights apply to densities, not to CDFs",
            )),
            Some(w) if !w.range().is_nonnegative() => Some((
                format!("weight of {name} that may be negative"),
                "`.num` weights must be nonnegative; declare the weight with `<lower=0>`",
            )),
            Some(w) if unnormalized && w.depends_on_param() => Some((
                format!("{name} with a parameter as weight"),
                "the weight multiplies the constants that Stan drops here; use the normalized density",
            )),
            _ => None,
        };
        if refusal.is_some() || cumulative {
            let mut inputs = vec![self.scope.expr(value, line)?];
            inputs.extend(self.scope.exprs(args, line)?);
            inputs.extend(weight.clone());
            if !inputs.iter().any(Expr::depends_on_param) {
                self.warnings.push(format!(
                    "Line {line}: `{name}(...)` does not depend on parameters; the constant is dropped from `target`."
                ));
                return Ok(Vec::new());
            }
        }
        if let Some((construct, hint)) = refusal {
            return refuse(construct, hint).map_err(|r| r.at(line));
        }
        if unnormalized {
            self.warnings.push(format!(
                "Line {line}: `{name}` drops normalizing constants; emitted as normalized `{dist}` factor."
            ));
        }
        self.warnings.push(format!(
            "Line {line}: translated `target += {dist}` density call to declarative `{dist}` factor."
        ));
        let role = match suffix {
            "lcdf" => Role::AtMost,
            "lccdf" => Role::AtLeast,
            _ => Role::Target(weight, trunc_zero),
        };
        self.factor(Factor {
            target: value,
            dist,
            args,
            line,
            role,
        })
    }

    /// `target += value`, summed over its elements.
    fn potential(&mut self, value: Expr, line: usize) -> Res<Option<Leaf>> {
        let at = |r: Refusal| r.at(line);
        if !value.depends_on_param() {
            if !value.is_literal(0.0) {
                self.warnings.push(format!(
                    "Line {line}: a `target +=` term does not depend on parameters; the constant is dropped."
                ));
            }
            return Ok(None);
        }
        if let Node::VecLit(ref elems) = value.node
            && elems.iter().all(|e| e.ty.is_scalar())
        {
            let mut iter = elems.clone().into_iter();
            let first = iter.next().expect("non-empty literal");
            let sum = iter
                .try_fold(first, |acc, e| Expr::bin(BinOp::Add, acc, e))
                .map_err(at)?;
            let sum = sum.lift_comps().map_err(at)?;
            let sum = match self.active_guard().map_err(at)? {
                Some(guard) => {
                    Expr::map("select", vec![guard, sum, Expr::real(0.0)]).map_err(at)?
                }
                None => sum,
            };
            self.facts.check(&sum).map_err(at)?;
            return Ok(Some(self.leaf(Vec::new(), LeafKind::Potential(sum), line)));
        }
        let (value, slices) = value.unwrap_slices();
        if value.any(&|n| matches!(n, Node::Slice { .. })) {
            return refuse(
                "nested slice in expression",
                "a slice with non-static bounds cannot be nested inside a vectorized `target +=` expression; write an explicit loop or declare the slice length as data",
            )
            .map_err(at);
        }
        let new = self.batch_frames(&value.ty.dims(), line)?;
        let batch_plates = plates(&new);
        let mask = slice_mask(&slices, &batch_plates).map_err(at)?;
        let value = value.at_plates(&batch_plates).map_err(at)?;
        let value = value.lift_comps().map_err(at)?;
        let value = match mask {
            Some(cond) => Expr::map("select", vec![cond, value, Expr::real(0.0)]).map_err(at)?,
            None => value,
        };
        let value = match self.active_guard().map_err(at)? {
            Some(guard) => Expr::map("select", vec![guard, value, Expr::real(0.0)]).map_err(at)?,
            None => value,
        };
        self.facts.check(&value).map_err(at)?;
        Ok(Some(self.leaf(new, LeafKind::Potential(value), line)))
    }

    fn leaf(&self, new: Vec<Frame>, kind: LeafKind, line: usize) -> Leaf {
        let frames = self.loops.iter().cloned().chain(new).collect();
        Leaf { line, frames, kind }
    }

    /// Opens one plate per batch dimension of a vectorized statement.
    fn batch_frames(&mut self, dims: &[Dim], line: usize) -> Res<Vec<Frame>> {
        let mut seen: Vec<Dim> = self.loops.iter().map(|f| f.plate.dim.clone()).collect();
        let mut taken: BTreeSet<String> = self.loops.iter().map(|f| f.plate.var.clone()).collect();
        let mut frames = Vec::new();
        for (position, dim) in dims.iter().enumerate() {
            if seen.contains(dim) {
                return Err(repeated_plate(dim).at(line));
            }
            seen.push(dim.clone());
            let preferred = match dim.as_str() {
                "School" | "Group" => "g",
                "T" | "Time" => "t",
                _ => ["i", "j", "k"][position.min(2)],
            };
            let var = std::iter::once(preferred.to_owned())
                .chain(["i", "j", "k", "l", "m", "n"].map(str::to_owned))
                .chain((0..=self.idents.len() + taken.len()).map(|n| format!("i{n}")))
                .find(|v| !taken.contains(v) && !self.idents.contains(v))
                .expect("more candidates than taken names");
            taken.insert(var.clone());
            let plate = Plate {
                var,
                dim: dim.clone(),
            };
            frames.push(self.new_frame(plate));
        }
        Ok(frames)
    }

    #[allow(clippy::too_many_lines)]
    fn factor(&mut self, factor: Factor<'_>) -> Res<Vec<Leaf>> {
        let Factor {
            target,
            dist: raw_dist,
            args,
            line,
            role,
        } = factor;
        let at = |r: Refusal| r.at(line);
        for suffix in ["lpdf", "lpmf"] {
            self.scope
                .check_not_user_defined(&format!("{raw_dist}_{suffix}"), line)?;
        }
        if let Some(dim) = repeated(self.loops.iter().map(|f| &f.plate.dim)) {
            return Err(repeated_plate(dim).at(line));
        }

        let mut args = self.scope.exprs(args, line)?;
        let mut override_family: Option<DistFamily> = None;
        let dist = match dists::glm_base(raw_dist) {
            Some(base) if args.len() >= 3 => {
                let rest = args.split_off(3);
                let mut head = args.into_iter();
                let (x, alpha, beta) = (head.next(), head.next(), head.next());
                let (Some(x), Some(alpha), Some(beta)) = (x, alpha, beta) else {
                    unreachable!("three arguments")
                };
                let slope = Expr::mul(x, beta).map_err(at)?;
                args = vec![Expr::bin(BinOp::Add, alpha, slope).map_err(at)?];
                args.extend(rest);
                base
            }
            _ if raw_dist == "std_normal" => {
                args = vec![Expr::int(0), Expr::int(1)];
                "normal"
            }
            _ if raw_dist == "chi_square" && args.len() == 1 => {
                let nu = args.pop().expect("1 arg");
                let half_nu = Expr::bin(BinOp::Mul, Expr::real(0.5), nu).map_err(at)?;
                args = vec![half_nu, Expr::real(0.5)];
                "gamma"
            }
            _ if raw_dist == "inv_chi_square" && args.len() == 1 => {
                let nu = args.pop().expect("1 arg");
                let half_nu = Expr::bin(BinOp::Mul, Expr::real(0.5), nu).map_err(at)?;
                args = vec![half_nu, Expr::real(0.5)];
                "inv_gamma"
            }
            _ if raw_dist == "rayleigh" && args.len() == 1 => {
                let sigma = args.pop().expect("1 arg");
                let scale = Expr::bin(BinOp::Mul, Expr::real(std::f64::consts::SQRT_2), sigma)
                    .map_err(at)?;
                args = vec![Expr::real(2.0), scale];
                "weibull"
            }
            _ if raw_dist == "exp_mod_normal" && args.len() == 3 => {
                let mut it = args.into_iter();
                let (mu, sigma, lambda) = (
                    it.next().expect("mu"),
                    it.next().expect("sigma"),
                    it.next().expect("lambda"),
                );
                if !lambda.is_valid_scale(self.scope.need) {
                    return refuse(
                        "exp_mod_normal with possibly non-positive lambda",
                        "Stan rejects `lambda <= 0`; declare it with `<lower=0>`",
                    )
                    .map_err(at);
                }
                args = vec![mu, sigma, Expr::map1("inv", lambda)];
                override_family = Some(DistFamily::ExGaussian);
                "exp_mod_normal"
            }
            _ if raw_dist == "neg_binomial" && args.len() == 2 => {
                let mut it = args.into_iter();
                let (alpha, beta) = (it.next().expect("alpha"), it.next().expect("beta"));
                if !beta.is_valid_scale(self.scope.need) {
                    return refuse(
                        "neg_binomial with possibly non-positive beta",
                        "Stan rejects `beta <= 0`; declare it with `<lower=0>`",
                    )
                    .map_err(at);
                }
                let mu = Expr::real_div(alpha.clone(), beta).map_err(at)?;
                args = vec![mu, alpha];
                "neg_binomial_2"
            }
            _ => raw_dist,
        };
        let Some(mut family) = override_family.or_else(|| dists::family(dist)) else {
            return refuse(
                format!("distribution {raw_dist}"),
                "`.num` has no built-in family with this parameterization; write its log density with `target +=`",
            )
            .map_err(at);
        };
        if args.len() != family.arity() {
            return refuse(
                format!("{raw_dist} with {} argument(s)", args.len()),
                format!("expected {}", family.arity()),
            )
            .map_err(at);
        }
        if family == DistFamily::MvNormal
            && let Some(factor) = cholesky_factor(&args[1])
        {
            family = DistFamily::MvNormalChol;
            args[1] = factor;
        } else if family == DistFamily::MvNormalChol
            && let Node::Cholesky(cov) = &args[1].node
        {
            family = DistFamily::MvNormal;
            args[1] = (**cov).clone();
        } else if family == DistFamily::MvStudentT
            && let Some(factor) = cholesky_factor(&args[2])
        {
            family = DistFamily::MvStudentTChol;
            args[2] = factor;
        } else if family == DistFamily::MvStudentTChol
            && let Node::Cholesky(cov) = &args[2].node
        {
            family = DistFamily::MvStudentT;
            args[2] = (**cov).clone();
        }

        if matches!(family, DistFamily::MvNormal | DistFamily::MvNormalPrec)
            && !args[1].is_symmetric()
        {
            return refuse(format!("covariance of {raw_dist}"), NOT_SYMMETRIC).map_err(at);
        }

        if family == DistFamily::MvNormalChol
            && args[1].depends_on_param()
            && args[1].ty.tri != Tri::Cholesky
        {
            return refuse(
                format!("factor of {raw_dist}"),
                "Stan rejects a factor with entries above the diagonal or a diagonal that is not positive; use a Cholesky factor parameter, `cholesky_decompose`, or one of them scaled by `<lower=0>` values",
            )
            .map_err(at);
        }

        if matches!(family, DistFamily::MvStudentT | DistFamily::MvStudentTChol)
            && !args[0].is_valid_scale(self.scope.need)
        {
            return refuse(
                format!("{raw_dist} with a possibly invalid degrees of freedom"),
                "Stan rejects `nu <= 0`; declare it with `<lower=0>`",
            )
            .map_err(at);
        }

        if family == DistFamily::MvStudentT && !args[2].is_symmetric() {
            return refuse(format!("covariance of {raw_dist}"), NOT_SYMMETRIC).map_err(at);
        }

        if family == DistFamily::MvStudentTChol
            && args[2].depends_on_param()
            && args[2].ty.tri != Tri::Cholesky
        {
            return refuse(
                format!("factor of {raw_dist}"),
                "Stan rejects a factor with entries above the diagonal or a diagonal that is not positive; use a Cholesky factor parameter, `cholesky_decompose`, or one of them scaled by `<lower=0>` values",
            )
            .map_err(at);
        }

        let target_raw = self.scope.expr(target, line)?;
        let (mut target, target_slices) = target_raw.unwrap_slices();
        if target.any(&|n| matches!(n, Node::Slice { .. })) {
            return refuse(
                "nested slice in expression",
                "a slice with non-static bounds cannot be nested inside the LHS of a sampling/target statement; write an explicit loop or declare the slice length as data",
            )
            .map_err(at);
        }
        // Unroll sampling / target density over a 1D literal or index-literal subset
        // (e.g. `theta[{1, 3}] ~ normal(1, 0.5)` or `[a, b]' ~ normal(0, 1)`).
        if let Node::VecLit(elems) = &target.node
            && family.event_rank() == 0
            && elems.iter().all(|e| e.ty.is_scalar())
            && matches!(role, Role::Sample(None) | Role::Target(..))
        {
            let elems = elems.clone();
            let weight = match &role {
                Role::Target(w, _) => w.clone(),
                _ => None,
            };
            if target.depends_on_param() {
                let mut total: Option<Expr> = None;
                for (i, elem) in elems.into_iter().enumerate() {
                    let elem_args = args
                        .iter()
                        .map(|a| {
                            if a.ty.is_scalar() {
                                Ok(a.clone())
                            } else {
                                a.clone()
                                    .at(0, Expr::int(i64::try_from(i + 1).expect("i+1")))
                            }
                        })
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(at)?;
                    let lp = crate::functions::lpdf(dist, elem, elem_args, self.scope.need, false)
                        .map_err(at)?;
                    total = Some(match total {
                        Some(acc) => Expr::bin(BinOp::Add, acc, lp).map_err(at)?,
                        None => lp,
                    });
                }
                let mut lp_expr = total.expect("non-empty literal");
                if let Some(w) = weight {
                    lp_expr = Expr::bin(BinOp::Mul, w, lp_expr).map_err(at)?;
                }
                let lp_expr = lp_expr.lift_comps().map_err(at)?;
                let lp_expr = match self.active_guard().map_err(at)? {
                    Some(guard) => {
                        Expr::map("select", vec![guard, lp_expr, Expr::real(0.0)]).map_err(at)?
                    }
                    None => lp_expr,
                };
                self.facts.check(&lp_expr).map_err(at)?;
                return Ok(vec![self.leaf(
                    Vec::new(),
                    LeafKind::Potential(lp_expr),
                    line,
                )]);
            }
            let mut leaves = Vec::with_capacity(elems.len());
            for (i, elem) in elems.into_iter().enumerate() {
                let elem_args = args
                    .iter()
                    .map(|a| {
                        let v = if a.ty.is_scalar() {
                            a.clone()
                        } else {
                            a.clone()
                                .at(0, Expr::int(i64::try_from(i + 1).expect("i+1")))?
                        };
                        v.lift_comps()
                    })
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(at)?;
                let modifier = match &weight {
                    Some(w) => Modifier::Weight(w.clone()),
                    None => Modifier::None,
                };
                let density = Density {
                    family,
                    args: elem_args,
                    mi: None,
                    modifier,
                };
                leaves.push(self.observe(elem, density, Vec::new(), line)?);
            }
            return Ok(leaves);
        }
        // Exact location-family residual rewrite: `err = y - loc` (data `y`) with `err ~ d(m, ...)`
        // has identical density to `observe y ~ d(loc + m, ...)`.
        if matches!(role, Role::Sample(None))
            && let Node::Var { name, .. } = &target.node
            && let Some((data_y, loc_expr)) = self.residuals.get(name).cloned()
            && let Some(loc_idx) = match family {
                DistFamily::Normal | DistFamily::Cauchy | DistFamily::Laplace => Some(0),
                DistFamily::StudentT => Some(1),
                _ => None,
            }
            && let Some(old_loc) = args.get(loc_idx).cloned()
        {
            target = data_y;
            args[loc_idx] = if old_loc.is_literal(0.0) {
                loc_expr
            } else {
                Expr::bin(BinOp::Add, loc_expr, old_loc).map_err(at)?
            };
        }
        let param = self.target_param(&target);
        // Intrinsic vectors (and rectangular Cholesky factors with distinct row/col dims) are
        // declared whole; `.num` broadcasts a scalar family over them.
        let intrinsic_rank = param
            .as_ref()
            .filter(|p| match &p.support {
                Support::Simplex(_)
                | Support::Ordered(_)
                | Support::PositiveOrdered(_)
                | Support::ZeroSum(_)
                | Support::UnitVector(_) => target.ty.dims().last() == p.ty.dims().last(),
                Support::CholeskyCov(r, c) if r != c => {
                    let td = target.ty.dims();
                    let pd = p.ty.dims();
                    td.len() >= 2 && pd.len() >= 2 && td[td.len() - 2..] == pd[pd.len() - 2..]
                }
                _ => false,
            })
            .map_or(0, |p| p.support.intrinsic_rank());
        let event = family.event_rank().max(intrinsic_rank);
        let Some(batch) = target.ty.rank().checked_sub(event) else {
            return refuse(
                format!("scalar outcome of {raw_dist}"),
                "this distribution needs a vector or matrix outcome",
            )
            .map_err(at);
        };
        let new = self.batch_frames(&target.ty.dims()[..batch], line)?;
        let batch_plates = plates(&new);
        let slice_cond = slice_mask(&target_slices, &batch_plates).map_err(at)?;
        let event_dims = target.ty.dims().split_off(batch);
        let target = target.at_plates(&batch_plates).map_err(at)?;
        let mut drawn = Vec::with_capacity(args.len());
        for (index, arg) in args.into_iter().enumerate() {
            let rank = dists::arg_rank(family, index);
            let (arg_base, arg_slices) = arg.unwrap_slices();
            if arg_base.any(&|n| matches!(n, Node::Slice { .. })) {
                return refuse(
                    "nested slice in expression",
                    "a slice with non-static bounds cannot be nested inside a distribution argument; write an explicit loop or declare the slice length as data",
                )
                .map_err(at);
            }
            let arg = if arg_base.ty.rank() == rank {
                if !arg_slices.is_empty() {
                    return refuse(
                        "index range on event axis",
                        "a slice on a multivariate event axis requires a static or declared dimension",
                    )
                    .map_err(at);
                }
                arg_base
            } else if arg_base.ty.rank() == rank + batch {
                if arg_slices.is_empty() && target_slices.is_empty() {
                    arg_base.at_plates(&batch_plates).map_err(at)?
                } else {
                    index_sliced_arg(
                        arg_base,
                        &arg_slices,
                        &target_slices,
                        &batch_plates,
                        &self.scope.dims,
                    )
                    .map_err(at)?
                }
            } else {
                return refuse(
                    format!("shape of argument {} of {raw_dist}", index + 1),
                    "arguments must be scalar or match the outcome",
                )
                .map_err(at);
            };
            if family.event_rank() > 0 && arg.ty.dims().iter().any(|d| !event_dims.contains(d)) {
                return refuse(
                    format!("size of argument {} of {raw_dist}", index + 1),
                    "it must have the size of the outcome; use one size variable for both",
                )
                .map_err(at);
            }
            let arg = arg.lift_comps().map_err(at)?;
            let arg = if !arg_slices.is_empty()
                && let Some(cond) = &slice_cond
            {
                let dummy = safe_sliced_dist_arg(family, index, raw_dist, &arg).map_err(at)?;
                Expr::map("select", vec![cond.clone(), arg, dummy]).map_err(at)?
            } else {
                arg
            };
            drawn.push(arg);
        }

        let is_target_role = matches!(role, Role::Target(..));
        let modifier = match role {
            Role::Target(_, true) => Modifier::Trunc(Some(Expr::int(0)), None),
            Role::Target(Some(weight), false) => Modifier::Weight(weight),
            Role::Target(None, false) | Role::Sample(None) => Modifier::None,
            Role::Sample(Some(trunc)) => {
                let mut bound = |bound: &Option<StanExpr>| -> Res<Option<Expr>> {
                    let Some(expr) = bound else {
                        return Ok(None);
                    };
                    let value = self.scope.expr(expr, line)?;
                    let value = value.at_plates(&batch_plates).map_err(at)?;
                    if value.ty.is_scalar() {
                        return Ok(Some(value));
                    }
                    refuse("vector truncation bound", "each bound must be a scalar").map_err(at)
                };
                let (lower, upper) = (bound(&trunc.lower)?, bound(&trunc.upper)?);
                if lower.is_none() && upper.is_none() {
                    Modifier::None
                } else {
                    Modifier::Trunc(lower, upper)
                }
            }
            Role::AtMost | Role::AtLeast => {
                if !(dists::has_cdf(family)
                    || (family == DistFamily::Wiener && matches!(role, Role::AtLeast)))
                {
                    return refuse(
                        format!("{raw_dist} CDF that depends on parameters"),
                        CDF_FAMILIES,
                    )
                    .map_err(at);
                }
                if matches!(role, Role::AtMost) {
                    Modifier::Cens(None, Some(target.clone()))
                } else {
                    Modifier::Cens(Some(target.clone()), None)
                }
            }
        };
        let density = Density {
            family,
            args: drawn,
            mi: None,
            modifier,
        };

        if let Some(param) = param
            && self.if_guards.is_empty()
            && slice_cond.is_none()
            && !matches!(density.modifier, Modifier::Cens(..))
        {
            let is_intrinsic_param = param.support.intrinsic_rank() > 0;
            let subs: &[Option<Expr>] = match &target.node {
                Node::Index { subs, .. } => subs,
                _ => &[],
            };
            let mut indexed_vars = BTreeSet::new();
            let leading = subs.iter().take_while(|s| s.is_some()).count();
            let plain_plate_index = subs[..leading].iter().flatten().all(|s| match &s.node {
                Node::Plate(p) => indexed_vars.insert(p.var.clone()),
                _ => false,
            }) && !subs[leading..].iter().any(Option::is_some);
            if plain_plate_index || is_intrinsic_param {
                let mut leaf = self.latent(&param, target, density, line)?;
                leaf.frames.extend(new);
                return Ok(vec![leaf]);
            }
        }
        if target.depends_on_param() {
            if matches!(density.modifier, Modifier::None | Modifier::Weight(_))
                && let Ok(mut lp_expr) = crate::functions::lpdf(
                    dist,
                    target.clone(),
                    density.args.clone(),
                    self.scope.need,
                    false,
                )
            {
                if !is_target_role {
                    self.warnings.push(format!(
                        "Line {line}: sampling statement on a transformed or indexed parameter is emitted as `potential(...) += ...` (exact Stan density without Jacobian adjustment)."
                    ));
                }
                if let Modifier::Weight(w) = density.modifier {
                    lp_expr = Expr::bin(BinOp::Mul, w, lp_expr).map_err(at)?;
                }
                if let Some(cond) = slice_cond {
                    lp_expr =
                        Expr::map("select", vec![cond, lp_expr, Expr::real(0.0)]).map_err(at)?;
                }
                if let Some(guard) = self.active_guard().map_err(at)? {
                    lp_expr =
                        Expr::map("select", vec![guard, lp_expr, Expr::real(0.0)]).map_err(at)?;
                }
                self.facts.check(&lp_expr).map_err(at)?;
                return Ok(vec![self.leaf(new, LeafKind::Potential(lp_expr), line)]);
            }
            return refuse(
                "sampling statement on a transformed parameter",
                "`.num` declares parameters with `~`; put the prior on the parameter itself, or add the log density with `target +=`",
            )
            .map_err(at);
        }
        if let Some(cond) = slice_cond {
            let mut density = density;
            let active_w = match density.modifier {
                Modifier::None => Expr::real(1.0),
                Modifier::Weight(w) => w,
                _ => {
                    return refuse(
                        "truncated or censored slice",
                        "pass the sliced subset as its own data array when combining with truncation or censoring",
                    )
                    .map_err(at);
                }
            };
            density.modifier = Modifier::Weight(
                Expr::map("select", vec![cond.clone(), active_w, Expr::real(0.0)]).map_err(at)?,
            );
            let safe_target =
                safe_sliced_observe_value(target, density.family, &density.args, cond)
                    .map_err(at)?;
            return self
                .observe(safe_target, density, new, line)
                .map(|l| vec![l]);
        }
        self.observe(target, density, new, line).map(|l| vec![l])
    }

    /// The parameter a sampling statement declares, if its target is one.
    fn target_param(&self, target: &Expr) -> Option<Param> {
        let base = match &target.node {
            Node::Flat(inner) => &inner.node,
            node => node,
        };
        let base = match base {
            Node::Index { base, .. } => &base.node,
            Node::Transpose(inner) => &inner.node,
            node => node,
        };
        let Node::Var {
            name,
            kind: VarKind::Param,
            ..
        } = base
        else {
            return None;
        };
        self.params.iter().find(|p| p.name == *name).cloned()
    }

    fn latent(
        &mut self,
        param: &Param,
        target: Expr,
        mut density: Density,
        line: usize,
    ) -> Res<Leaf> {
        let at = |r: Refusal| r.at(line);
        let name = &param.name;
        // An implicit prior arrives as the whole variable.
        let whole = param.support.intrinsic_rank();
        let event = density.family.event_rank().max(whole);
        let (target, implicit) = if matches!(target.node, Node::Var { .. }) {
            let batch = target.ty.rank().saturating_sub(event);
            let frames = self.batch_frames(&target.ty.dims()[..batch], line)?;
            let batch_plates = plates(&frames);
            for (idx, arg) in density.args.iter_mut().enumerate() {
                let rank = dists::arg_rank(density.family, idx);
                if arg.ty.rank() == rank + batch && !batch_plates.is_empty() {
                    let moved = std::mem::replace(arg, Expr::int(0));
                    *arg = moved.at_plates(&batch_plates).map_err(at)?;
                }
            }
            (target.at_plates(&batch_plates).map_err(at)?, frames)
        } else {
            (target, Vec::new())
        };

        if matches!(target.node, Node::Transpose(_)) {
            return refuse(
                format!("transposed parameter {name} in sampling statement"),
                "put the prior on the parameter directly without transposing",
            )
            .map_err(at);
        }
        if !self.declared.insert(name.clone()) {
            return refuse(
                format!("second sampling statement for {name}"),
                "`.num` declares each parameter once; combine the priors, or write the log density of one as a formula in `target +=`",
            )
            .map_err(at);
        }
        // Only loop variables, each once, may index a declaration.
        let subs: &[Option<Expr>] = match &target.node {
            Node::Index { subs, .. } => subs,
            _ => &[],
        };
        let mut indexed = BTreeSet::new();
        let leading = subs.iter().take_while(|s| s.is_some()).count();
        let plain = subs[..leading].iter().flatten().all(|s| match &s.node {
            Node::Plate(p) => indexed.insert(p.var.clone()),
            _ => false,
        });
        let loops_used = self.loops.iter().all(|f| indexed.contains(&f.plate.var));
        if !plain || subs[leading..].iter().any(Option::is_some) {
            return refuse(
                format!("prior on selected elements of {name}"),
                "give the whole parameter one vectorized prior, or declare the elements as separate parameters",
            )
            .map_err(at);
        }
        if !loops_used {
            return refuse(
                format!("prior on {name} repeated by a loop"),
                "move the statement out of the loop",
            )
            .map_err(at);
        }

        let whole = param.support.intrinsic_rank();
        if leading + whole > param.ty.rank() {
            return refuse(
                format!("prior on single elements of {name}"),
                "`.num` declares a constrained vector or matrix as a whole; give it one distribution",
            )
            .map_err(at);
        }

        let target_plates: Vec<Plate> = subs[..leading]
            .iter()
            .flatten()
            .filter_map(|s| match &s.node {
                Node::Plate(p) => Some(p.clone()),
                _ => None,
            })
            .collect();
        let support = param.support.at_plates(&target_plates).map_err(at)?;
        self.fold_half(param, &mut density, line);
        Self::check_truncation(&density).map_err(at)?;
        self.facts.check(&target).map_err(at)?;
        for expr in density.exprs() {
            self.facts.check(expr).map_err(at)?;
        }
        self.facts.dims.extend(param.ty.dims());
        let kind = LeafKind::Latent {
            name: name.clone(),
            target,
            support: Box::new(support),
            density: Some(density),
        };
        Ok(self.leaf(implicit, kind, line))
    }

    /// Truncation divides by a CDF difference, which `.num` must be able to
    /// evaluate exactly like Stan.
    fn check_truncation(density: &Density) -> Result<(), Refusal> {
        let Modifier::Trunc(lower, upper) = &density.modifier else {
            return Ok(());
        };
        let family = density.family;
        if !dists::has_cdf(family) {
            return refuse(format!("truncated {}", family.as_str()), CDF_FAMILIES);
        }
        let mut bounds = lower.iter().chain(upper);
        if dists::has_nonnegative_cdf(family)
            && !bounds.all(|b| b.is_valid_nonnegative(Need::EveryDraw))
        {
            return refuse(
                format!(
                    "truncated {} with a bound that may be negative",
                    family.as_str()
                ),
                "Stan rejects a negative bound here; declare the parameters in it with `<lower=0>`",
            );
        }
        Ok(())
    }

    /// A zero-centered symmetric prior on a positive parameter is the
    /// normalized half distribution, with or without an explicit `T[0, ]`.
    fn fold_half(&mut self, param: &Param, density: &mut Density, line: usize) {
        let foldable = match &density.modifier {
            Modifier::None => true,
            // The half density adds `w * log(2)`, a constant only for a fixed `w`.
            Modifier::Weight(w) => !w.depends_on_param(),
            Modifier::Trunc(Some(lo), None) => lo.is_literal(0.0),
            _ => false,
        };
        let (location, family) = match density.family {
            DistFamily::Normal => (0, DistFamily::HalfNormal),
            DistFamily::Cauchy => (0, DistFamily::HalfCauchy),
            DistFamily::StudentT => (1, DistFamily::HalfStudentT),
            _ => return,
        };
        if !foldable
            || !matches!(param.support, Support::Positive)
            || !density.args[location].is_literal(0.0)
        {
            return;
        }
        let (before, after) = match family {
            DistFamily::HalfNormal => ("normal(0, ...)", "half_normal(...)"),
            DistFamily::HalfCauchy => ("cauchy(0, ...)", "half_cauchy(...)"),
            _ => ("student_t(nu, 0, s)", "half_student_t(nu, s)"),
        };
        self.warnings.push(format!(
            "Line {line}: `{}` has `<lower=0>` with `{before}`; emitted as `{after}`.",
            param.name
        ));
        density.args.remove(location);
        density.family = family;
        if matches!(density.modifier, Modifier::Trunc(..)) {
            density.modifier = Modifier::None;
        }
    }

    fn observe(
        &mut self,
        mut value: Expr,
        mut density: Density,
        new: Vec<Frame>,
        line: usize,
    ) -> Res<Leaf> {
        let at = |r: Refusal| r.at(line);
        if let Some(guard) = self.active_guard().map_err(at)? {
            let skip = guard.simplify_not();
            density.mi = Some(combine_mi(density.mi, skip).map_err(at)?);
        }
        let mut frames = self.loops.iter().chain(&new);
        if let Some(unused) = frames.find(|f| !value.mentions(&f.plate.var)) {
            return refuse(
                format!("likelihood repeated over {}", unused.plate.var),
                "each `.num` plate must index the observed value; move the statement out of the loop, or give the value one entry per iteration",
            )
            .map_err(at);
        }
        Self::check_truncation(&density).map_err(at)?;
        for expr in density.exprs() {
            self.facts.check(expr).map_err(at)?;
        }
        let category = match dists::category(density.family) {
            None => None,
            Some(Category::Nominal) => density.args[0].ty.dims().pop(),
            Some(Category::Ordinal) => {
                let declared = data_name(&value).and_then(|n| self.category_dims.get(n).cloned());
                if declared.is_none() {
                    value = Expr::bin(BinOp::Sub, value, Expr::int(1)).map_err(at)?;
                }
                declared
            }
        };
        match &category {
            Some(dim) => self.facts.check_category(&value, dim).map_err(at)?,
            None => self.facts.check(&value).map_err(at)?,
        }
        let kind = LeafKind::Observe {
            value,
            category,
            density,
        };
        Ok(self.leaf(new, kind, line))
    }

    // ---- Generated quantities ---------------------------------------------

    /// Marks every variable written or mutated inside a rejected `generated quantities`
    /// statement (such as a parameter-dependent `if` or `while`) as `Name::Refused`, so
    /// an earlier initializer binding is never silently emitted as a stale constant.
    fn taint_written_vars(&mut self, stmt: &StanStmt, err: &StanImportError) {
        let mut mutated = BTreeSet::new();
        collect_written_names(stmt, &mut mutated);
        for var in mutated {
            self.scope
                .names
                .insert(var.clone(), Name::Refused(err.clone()));
            self.locals_meta.remove(&var);
            self.scope.rng_gq_vars.remove(&var);
            self.scope.rng_local_vars.remove(&var);
            self.scope.rng_local_consumed.remove(&var);
        }
    }

    /// Generated quantities cannot change the posterior, so one without a
    /// `.num` form is omitted with a warning.
    fn generated_quantities(&mut self, stmts: &[StanStmt]) -> Vec<(String, Expr)> {
        self.block = Block::GeneratedQuantities;
        self.scope.in_generated_quantities = true;
        let mut last_error = None;
        for (index, stmt) in stmts.iter().enumerate() {
            if let Err(err) = self.statement(stmt, &stmts[index + 1..]) {
                self.taint_written_vars(stmt, &err);
                last_error = Some(err);
            }
        }
        let reserved_emit_names: BTreeSet<String> = self
            .globals
            .iter()
            .cloned()
            .chain(
                self.leaves
                    .iter()
                    .filter_map(|l| l.defines().map(str::to_owned)),
            )
            .collect();
        let mut seen_emits = BTreeSet::new();
        let mut emits = Vec::new();
        for stmt in stmts {
            let StanStmt::Decl(decl) = stmt else {
                continue;
            };
            let result = if reserved_emit_names.contains(&decl.name)
                || !seen_emits.insert(decl.name.clone())
            {
                Err(Refusal::new(
                    format!("emit `{}` collides with an existing model variable", decl.name),
                    "`.num` `emit` names must be distinct from data, parameters, and deterministic bindings",
                )
                .at(decl.line))
            } else {
                match self.scope.names.get(&decl.name).cloned() {
                    Some(Name::Value(value)) => {
                        let mut facts = self.facts.clone();
                        value
                            .lift_comps()
                            .and_then(|value| facts.check(&value).map(|()| value))
                            .inspect(|_| self.facts = facts)
                            .map_err(|r| r.at(decl.line))
                    }
                    Some(Name::Refused(err)) => Err(err),
                    _ => Err(last_error.clone().unwrap_or_else(|| {
                        Refusal::new("unassigned variable", "it never receives a value")
                            .at(decl.line)
                    })),
                }
            };
            match result {
                Ok(value) => emits.push((decl.name.clone(), value)),
                Err(err) => self.warnings.push(format!(
                    "Line {}: generated quantity `{}` is omitted; the posterior is unaffected ({err}).",
                    decl.line, decl.name
                )),
            }
        }
        self.scope.in_generated_quantities = false;
        emits
    }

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

    fn print(
        mut self,
        data: &[(String, StanDecl, Ty)],
        emits: &[(String, Expr)],
        model_name: &str,
        module: Option<&str>,
    ) -> Result<(String, Vec<String>), StanImportError> {
        self.warnings
            .extend(std::mem::take(&mut self.scope.warnings));
        self.drop_unused_bindings(emits);
        for (name, err) in std::mem::take(&mut self.omitted) {
            self.warnings.push(format!(
                "`{name}` is omitted; the density does not use it ({err})."
            ));
        }
        // A statement need not mention the dimension it is repeated over.
        for frame in self.leaves.iter().flat_map(|l| &l.frames) {
            self.facts.dims.insert(frame.plate.dim.clone());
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

fn plates(frames: &[Frame]) -> Vec<Plate> {
    frames.iter().map(|f| f.plate.clone()).collect()
}

/// Builds the conjunction of 1-based inclusive slice masks `(p >= lo && p <= hi)`
/// over `batch_plates` for every sliced batch axis.
fn slice_mask(
    slices: &[crate::expr::SliceBound],
    batch_plates: &[Plate],
) -> Result<Option<Expr>, Refusal> {
    let mut cond: Option<Expr> = None;
    for slice in slices {
        let Some(plate) = batch_plates.get(slice.axis) else {
            return refuse(
                "index range on event axis",
                "a slice on a multivariate event axis requires a static or declared dimension",
            );
        };
        let p = Expr::plate(plate);
        let mut push = |clause: Expr| -> Result<(), Refusal> {
            cond = Some(match cond.take() {
                Some(prev) => Expr::bin(BinOp::And, prev, clause)?,
                None => clause,
            });
            Ok(())
        };
        if let Some(lo_expr) = &slice.lo {
            push(Expr::bin(BinOp::Ge, p.clone(), lo_expr.clone())?)?;
        }
        if let Some(hi_expr) = &slice.hi {
            push(Expr::bin(BinOp::Le, p, hi_expr.clone())?)?;
        }
    }
    Ok(cond)
}

/// Indexes a sliced (or unsliced) argument expression in lockstep with a sliced target
/// over `batch_plates`, proving exact equal slice lengths and constant integer shifts.
fn index_sliced_arg(
    base: Expr,
    arg_slices: &[crate::expr::SliceBound],
    target_slices: &[crate::expr::SliceBound],
    batch_plates: &[Plate],
    dims: &DimTable,
) -> Result<Expr, Refusal> {
    let one = crate::dims::LinearForm::constant(1);
    let mut cur = base;
    for (axis, plate) in batch_plates.iter().enumerate() {
        let arg_slice = arg_slices.iter().find(|s| s.axis == axis);
        let tgt_slice = target_slices.iter().find(|s| s.axis == axis);
        if arg_slice.is_none() && tgt_slice.is_none() {
            cur = cur.at(0, Expr::plate(plate))?;
            continue;
        }
        let arg_dims = cur.ty.dims();
        let Some(arg_dim) = arg_dims.first() else {
            return refuse(
                "mismatched slice rank",
                "argument has fewer batch axes than target",
            );
        };
        if arg_dim != &plate.dim {
            return refuse(
                "mismatched slice dimensions",
                format!(
                    "sliced argument over `{arg_dim}` cannot be aligned with sliced target over `{}` without a shared dimension",
                    plate.dim
                ),
            );
        }
        let Some(orig_dim_form) = dims.dim_form(&plate.dim) else {
            return refuse(
                "unverified slice alignment",
                "slice bounds must have exact affine forms over declared dimensions",
            );
        };
        let bound_forms = |slice: Option<&crate::expr::SliceBound>| {
            let lo = match slice {
                Some(s) => s.lo_form.clone()?,
                None => one.clone(),
            };
            let hi = match slice {
                Some(s) => s.hi_form.clone()?,
                None => orig_dim_form.clone(),
            };
            Some((lo, hi))
        };
        let (Some((arg_lo, arg_hi)), Some((tgt_lo, tgt_hi))) =
            (bound_forms(arg_slice), bound_forms(tgt_slice))
        else {
            return refuse(
                "non-affine slice bound",
                "aligned slices require affine bounds over integer data and constants",
            );
        };
        let (Some(lo_shift), Some(hi_shift)) = (
            arg_lo.add_scaled(&tgt_lo, -1),
            arg_hi.add_scaled(&tgt_hi, -1),
        ) else {
            return refuse(
                "slice bound overflow",
                "slice offset overflowed integer arithmetic",
            );
        };
        if lo_shift != hi_shift {
            return refuse(
                "mismatched slice lengths",
                "sliced distribution argument and outcome must have provably equal slice lengths",
            );
        }
        let Some(shift) = lo_shift.as_constant() else {
            return refuse(
                "data-dependent slice offset",
                "cannot align slices with a non-constant shift between their start bounds; write an explicit loop or pass aligned slices",
            );
        };
        let idx = match shift.cmp(&0) {
            std::cmp::Ordering::Equal => Expr::plate(plate),
            std::cmp::Ordering::Greater => {
                Expr::bin(BinOp::Add, Expr::plate(plate), Expr::int(shift))?
            }
            std::cmp::Ordering::Less => {
                if tgt_lo.as_constant().is_none_or(|v| v + shift < 1) {
                    return refuse(
                        "data-dependent shifted slice",
                        "a negatively shifted slice requires a constant lower bound large enough to prove non-negative indices",
                    );
                }
                Expr::bin(
                    BinOp::Sub,
                    Expr::plate(plate),
                    Expr::int(shift.saturating_neg()),
                )?
            }
        };
        cur = cur.at(0, idx)?;
    }
    Ok(cur)
}

/// Returns a domain-valid dummy value for a masked-out sliced distribution argument.
///
/// Outside a slice mask, `.num` still evaluates the distribution kernel before multiplying
/// its log-density by `0.0`, so any parameter position with restricted support (positive
/// scales/rates/shapes, unit-interval probabilities, non-negative trial counts) must receive
/// an in-support dummy rather than `0.0`. Families with coupled or non-scalar argument
/// constraints are refused cleanly.
fn safe_sliced_dist_arg(
    family: DistFamily,
    index: usize,
    raw_dist: &str,
    arg: &Expr,
) -> Result<Expr, Refusal> {
    if !arg.ty.is_scalar() {
        return refuse(
            format!("sliced vector/matrix argument {} of {raw_dist}", index + 1),
            "write an explicit loop or pass the sliced subset as its own data array",
        );
    }
    let dummy = match (family, index) {
        // Unconstrained location, logit, log-rate, or skewness arguments.
        (
            DistFamily::Normal
            | DistFamily::Cauchy
            | DistFamily::Laplace
            | DistFamily::Logistic
            | DistFamily::Gumbel
            | DistFamily::LogNormal
            | DistFamily::ExGaussian
            | DistFamily::VonMises
            | DistFamily::BernoulliLogit
            | DistFamily::PoissonLog
            | DistFamily::NegBinomial2Log
            | DistFamily::OrderedLogistic
            | DistFamily::OrderedProbit,
            0,
        )
        | (DistFamily::StudentT | DistFamily::BinomialLogit, 1)
        | (DistFamily::SkewNormal, 0 | 2) => Expr::real(0.0),
        // Strictly positive scale, rate, shape, degrees-of-freedom, concentration, or dispersion.
        (
            DistFamily::Normal
            | DistFamily::Cauchy
            | DistFamily::Laplace
            | DistFamily::Logistic
            | DistFamily::Gumbel
            | DistFamily::LogNormal
            | DistFamily::BetaProportion
            | DistFamily::SkewNormal
            | DistFamily::VonMises
            | DistFamily::NegBinomial2Log,
            1,
        )
        | (DistFamily::ExGaussian | DistFamily::BetaBinomial, 1 | 2)
        | (DistFamily::StudentT, 0 | 2)
        | (DistFamily::Exponential | DistFamily::Poisson | DistFamily::LkjCorrChol, 0)
        | (
            DistFamily::Gamma
            | DistFamily::InvGamma
            | DistFamily::Beta
            | DistFamily::Weibull
            | DistFamily::Frechet
            | DistFamily::Pareto
            | DistFamily::ScaledInvChiSquare
            | DistFamily::NegBinomial2,
            0 | 1,
        ) => Expr::real(1.0),
        // Open unit-interval probability `(0, 1)`.
        (DistFamily::Bernoulli | DistFamily::BetaProportion, 0) | (DistFamily::Binomial, 1) => {
            Expr::real(0.5)
        }
        // Non-negative integer trial count `n >= 0` (compatible with `x = 0` dummy).
        (DistFamily::Binomial | DistFamily::BinomialLogit | DistFamily::BetaBinomial, 0) => {
            if arg.ty.scalar == Scalar::Int {
                Expr::int(1)
            } else {
                Expr::real(1.0)
            }
        }
        _ => {
            return refuse(
                format!("sliced argument {} of {raw_dist}", index + 1),
                "write an explicit loop or pass the sliced subset as its own data array",
            );
        }
    };
    Ok(dummy)
}

/// Guards masked-out observed data values against domain faults for restricted-support families.
fn safe_sliced_observe_value(
    value: Expr,
    family: DistFamily,
    args: &[Expr],
    cond: Expr,
) -> Result<Expr, Refusal> {
    let safe_dummy = match family {
        DistFamily::Normal
        | DistFamily::Cauchy
        | DistFamily::Laplace
        | DistFamily::Logistic
        | DistFamily::Gumbel
        | DistFamily::StudentT
        | DistFamily::SkewNormal
        | DistFamily::ExGaussian
        | DistFamily::VonMises
        | DistFamily::MvNormal
        | DistFamily::MvNormalChol
        | DistFamily::MvNormalPrec
        | DistFamily::MvStudentT
        | DistFamily::MvStudentTChol => return Ok(value),
        DistFamily::Beta | DistFamily::BetaProportion => Expr::real(0.5),
        DistFamily::LogNormal
        | DistFamily::Exponential
        | DistFamily::Gamma
        | DistFamily::InvGamma
        | DistFamily::Weibull
        | DistFamily::Frechet
        | DistFamily::ScaledInvChiSquare => Expr::real(1.0),
        DistFamily::Pareto => {
            if args.len() != 2 || args[0].depends_on_param() {
                return refuse(
                    "sliced pareto observation with parameter scale",
                    "cannot guard masked-out observations against a parameter-dependent Pareto lower bound; pass the sliced subset as its own data array",
                );
            }
            Expr::bin(BinOp::Add, args[0].clone(), Expr::real(1.0))?
        }
        DistFamily::Bernoulli
        | DistFamily::BernoulliLogit
        | DistFamily::Binomial
        | DistFamily::BinomialLogit
        | DistFamily::BetaBinomial
        | DistFamily::Poisson
        | DistFamily::PoissonLog
        | DistFamily::NegBinomial2
        | DistFamily::NegBinomial2Log => Expr::int(0),
        DistFamily::Uniform => {
            if args.len() != 2 || args[0].depends_on_param() || args[1].depends_on_param() {
                return refuse(
                    "sliced uniform observation with parameter bounds",
                    "cannot guard masked-out observations against parameter-dependent uniform bounds; pass the sliced subset as its own data array",
                );
            }
            let span = Expr::bin(BinOp::Sub, args[1].clone(), args[0].clone())?;
            let half = Expr::bin(BinOp::Mul, Expr::real(0.5), span)?;
            Expr::bin(BinOp::Add, args[0].clone(), half)?
        }
        DistFamily::Wiener => {
            if args.len() != 4 || args[1].depends_on_param() {
                return refuse(
                    "sliced wiener observation with parameter non-decision time",
                    "cannot guard masked-out observations against a parameter-dependent Wiener non-decision time; pass the sliced subset as its own data array",
                );
            }
            Expr::bin(BinOp::Add, args[1].clone(), Expr::real(1.0))?
        }
        _ => {
            return refuse(
                format!("sliced outcome of {}", family.as_str()),
                "pass the sliced subset as its own data array",
            );
        }
    };
    Expr::map("select", vec![cond, value, safe_dummy])
}

fn repeated<'a>(dims: impl Iterator<Item = &'a Dim>) -> Option<&'a Dim> {
    let mut seen = BTreeSet::new();
    dims.into_iter().find(|d| !seen.insert(*d))
}

fn repeated_plate(dim: &Dim) -> Refusal {
    Refusal::new(
        format!("two plates over {dim}"),
        "`.num` cannot nest a dimension in itself; use two size variables, even if they are equal",
    )
}

/// `L` when `cov` is `L * L'` or `lower_self_transpose(L)` for a known Cholesky factor.
fn cholesky_factor(cov: &Expr) -> Option<Expr> {
    if let Node::Call("lower_self_transpose", args) = &cov.node
        && let [lhs] = args.as_slice()
        && lhs.ty.tri == Tri::Cholesky
    {
        return Some(lhs.clone());
    }
    if let Node::MatMul { lhs, rhs, .. } = &cov.node
        && let Node::Transpose(inner) = &rhs.node
        && inner == lhs
        && lhs.ty.tri == Tri::Cholesky
    {
        return Some((**lhs).clone());
    }
    None
}

fn data_name(expr: &Expr) -> Option<&str> {
    match &expr.node {
        Node::Var {
            name,
            kind: VarKind::Data | VarKind::IntData,
            ..
        } => Some(name),
        Node::Index { base, .. } => data_name(base),
        _ => None,
    }
}

fn check_name(name: &str) -> Result<(), Refusal> {
    if KEYWORDS.contains(&name) {
        return refuse(
            format!("name {name}"),
            "it is a `.num` keyword; rename the variable",
        );
    }
    Ok(())
}

// ---- Syntax helpers --------------------------------------------------------

fn is_zero(expr: &StanExpr) -> bool {
    matches!(expr, StanExpr::Num(n) if n.is_zero())
}

fn is_one(expr: &StanExpr) -> bool {
    matches!(strip_parens(expr), StanExpr::Num(n) if n.is_one())
}

fn is_two(expr: &StanExpr) -> bool {
    matches!(strip_parens(expr), StanExpr::Num(StanNum::Int(2)))
}

fn literal_int_index(expr: &StanExpr) -> Option<i64> {
    match strip_parens(expr) {
        StanExpr::Num(StanNum::Int(n)) => Some(*n),
        _ => None,
    }
}

fn has_unsupported_writes(name: &str, stmts: &[StanStmt]) -> bool {
    stmts.iter().any(|stmt| match stmt {
        StanStmt::Unsupported { body, .. } => Writes::of(name, body).total() > 0,
        StanStmt::For { body, .. } => has_unsupported_writes(name, body),
        StanStmt::If {
            then_body,
            else_body,
            ..
        } => has_unsupported_writes(name, then_body) || has_unsupported_writes(name, else_body),
        _ => false,
    })
}

/// Checks whether every write to `name` in `stmts` is a supported SSA local update:
/// - whole-variable assignment (`x = expr`) or whole `x += expr` at the same nesting level
///   (including inside data-constant `if`/`else` branches),
/// - 1D scatter assignment (`x[idx] = val`) when `rank_one && initialized`, or
/// - full-loop indexed additive update (`for (...) x[n] += expr`) when `initialized`.
fn all_writes_are_mutable_local(
    name: &str,
    rank_one: bool,
    initialized: bool,
    stmts: &[StanStmt],
) -> bool {
    for stmt in stmts {
        match stmt {
            StanStmt::Assign {
                target, indices, ..
            } if target == name => {
                let scatter_ok =
                    rank_one && initialized && matches!(indices.as_slice(), [StanIndex::At(_)]);
                if !indices.is_empty() && !scatter_ok {
                    return false;
                }
            }
            StanStmt::VarPlusEq { name: target, .. } if target == name => {
                if !initialized {
                    return false;
                }
            }
            StanStmt::IndexPlusEq { target, .. } if target == name => {
                // `IndexPlusEq` is valid inside a `for` loop, not at top level without a loop.
                return false;
            }
            StanStmt::For { body, .. } => {
                let w = Writes::of(name, body);
                if w.total() > 0
                    && !(initialized
                        && w.assigned == 0
                        && w.accumulated == 0
                        && w.index_accumulated > 0)
                {
                    return false;
                }
            }
            StanStmt::If {
                then_body,
                else_body,
                ..
            } => {
                if !all_writes_are_mutable_local(name, rank_one, initialized, then_body)
                    || !all_writes_are_mutable_local(name, rank_one, initialized, else_body)
                {
                    return false;
                }
            }
            StanStmt::Unsupported { body, .. } if Writes::of(name, body).total() > 0 => {
                return false;
            }
            _ => {}
        }
    }
    true
}

fn combine_mi(existing: Option<Expr>, skip: Expr) -> Result<Expr, Refusal> {
    match existing {
        Some(prev) => Expr::bin(BinOp::Or, prev, skip),
        None => Ok(skip),
    }
}

fn k_matches_elem_count(k: &Expr, target_dims: &[Dim], dims: &DimTable) -> bool {
    match target_dims {
        [] => k.is_literal(1.0),
        [d] => {
            matches!(&k.node, Node::DimSize(kd) if kd == d)
                || dims
                    .static_size(d)
                    .zip(k.const_int().and_then(|v| usize::try_from(v).ok()))
                    .is_some_and(|(s, kv)| s == kv)
        }
        _ => {
            let static_prod = target_dims
                .iter()
                .try_fold(1usize, |acc, d| acc.checked_mul(dims.static_size(d)?));
            static_prod
                .zip(k.const_int().and_then(|v| usize::try_from(v).ok()))
                .is_some_and(|(p, kv)| p == kv)
        }
    }
}

fn elem_count_expr(target_dims: &[Dim]) -> Result<Expr, Refusal> {
    let mut iter = target_dims.iter().cloned().map(Expr::dim_size);
    let Some(first) = iter.next() else {
        return Ok(Expr::int(1));
    };
    iter.try_fold(first, |acc, d| Expr::bin(BinOp::Mul, acc, d))
}

/// Evaluates a compile-time scalar real/int constant expression to `f64`.
fn eval_const_real(expr: &Expr) -> Option<f64> {
    if !expr.ty.is_scalar() {
        return None;
    }
    match &expr.node {
        #[allow(clippy::cast_precision_loss)]
        Node::Int(n) => Some(*n as f64),
        Node::Real(v) => Some(*v),
        Node::Neg(a) => Some(-eval_const_real(a)?),
        Node::Local { def, .. } => eval_const_real(def),
        Node::Bin(op, a, b) => {
            let (x, y) = (eval_const_real(a)?, eval_const_real(b)?);
            let out = match op {
                BinOp::Add => x + y,
                BinOp::Sub => x - y,
                BinOp::Mul => x * y,
                BinOp::Div => x / y,
                BinOp::Pow => x.powf(y),
                _ => return None,
            };
            out.is_finite().then_some(out)
        }
        Node::Map(op, args) if args.len() == 1 => {
            let x = eval_const_real(&args[0])?;
            let out = match *op {
                "sqrt" => x.sqrt(),
                "exp" => x.exp(),
                "log" => x.ln(),
                "abs" => x.abs(),
                "square" => x * x,
                "inv" => 1.0 / x,
                _ => return None,
            };
            out.is_finite().then_some(out)
        }
        _ => None,
    }
}

/// Extracts `rhs` from `name = name + rhs` or `name = rhs + name` (when `rhs` does not mention `name`).
fn extract_self_add<'a>(name: &str, value: &'a StanExpr) -> Option<&'a StanExpr> {
    if let StanExpr::Binary {
        op: StanBinOp::Add,
        lhs,
        rhs,
    } = strip_parens(value)
    {
        if matches!(strip_parens(lhs), StanExpr::Ident(id) if id == name)
            && !expr_mentions_ident(rhs, name)
        {
            return Some(rhs);
        }
        if matches!(strip_parens(rhs), StanExpr::Ident(id) if id == name)
            && !expr_mentions_ident(lhs, name)
        {
            return Some(lhs);
        }
    }
    None
}

fn expr_mentions_ident(expr: &StanExpr, name: &str) -> bool {
    match expr {
        StanExpr::Ident(id) => id == name,
        StanExpr::Num(_) => false,
        StanExpr::Unary { expr, .. } | StanExpr::Paren(expr) | StanExpr::Transpose(expr) => {
            expr_mentions_ident(expr, name)
        }
        StanExpr::Binary { lhs, rhs, .. } => {
            expr_mentions_ident(lhs, name) || expr_mentions_ident(rhs, name)
        }
        StanExpr::Call { args, .. } | StanExpr::Literal { elements: args, .. } => {
            args.iter().any(|a| expr_mentions_ident(a, name))
        }
        StanExpr::DistCall { value, args, .. } => {
            expr_mentions_ident(value, name) || args.iter().any(|a| expr_mentions_ident(a, name))
        }
        StanExpr::Index { base, indices } => {
            expr_mentions_ident(base, name)
                || indices.iter().any(|idx| match idx {
                    StanIndex::At(e) => expr_mentions_ident(e, name),
                    StanIndex::Range { start, end } => {
                        start.as_ref().is_some_and(|e| expr_mentions_ident(e, name))
                            || end.as_ref().is_some_and(|e| expr_mentions_ident(e, name))
                    }
                    StanIndex::All => false,
                })
        }
        StanExpr::Ternary {
            cond,
            then,
            otherwise,
        } => {
            expr_mentions_ident(cond, name)
                || expr_mentions_ident(then, name)
                || expr_mentions_ident(otherwise, name)
        }
    }
}

/// Refuses any loop that updates an outer container `target[k] += ...` while also
/// reading `target` anywhere in the loop body (before or after the update, directly
/// or through locals/other assignments) except as `target[k]` with the exact same
/// loop-variable indices.
fn check_index_plus_eq_loop_reads(body: &[StanStmt]) -> Res<()> {
    let mut local_decls = BTreeSet::new();
    for_each_decl(body, &mut |d| {
        local_decls.insert(d.name.clone());
    });
    let mut updates: Vec<(&str, &[StanIndex], usize)> = Vec::new();
    collect_index_plus_eqs(body, &local_decls, &mut updates);
    for (target, indices, line) in updates {
        let Some(expected_vars) = plain_ident_indices(indices) else {
            return refuse(
                format!("partial or unlooped indexed += on {target}"),
                "update every element once in a `for` loop over the container's full size",
            )
            .map_err(|r| r.at(line));
        };
        if let Some(bad_line) = stmts_have_disallowed_read(body, target, &expected_vars) {
            return refuse(
                format!("reading {target} in a loop that updates {target} with +="),
                "do not read other elements or the whole container inside a loop that updates it with `+=`; read it after the loop finishes",
            )
            .map_err(|r| r.at(bad_line));
        }
    }
    Ok(())
}

fn collect_index_plus_eqs<'a>(
    stmts: &'a [StanStmt],
    local_decls: &BTreeSet<String>,
    out: &mut Vec<(&'a str, &'a [StanIndex], usize)>,
) {
    for stmt in stmts {
        match stmt {
            StanStmt::IndexPlusEq {
                target,
                indices,
                line,
                ..
            } if !local_decls.contains(target) => {
                out.push((target.as_str(), indices.as_slice(), *line));
            }
            StanStmt::For { body, .. } | StanStmt::Unsupported { body, .. } => {
                collect_index_plus_eqs(body, local_decls, out);
            }
            StanStmt::If {
                then_body,
                else_body,
                ..
            } => {
                collect_index_plus_eqs(then_body, local_decls, out);
                collect_index_plus_eqs(else_body, local_decls, out);
            }
            _ => {}
        }
    }
}

fn plain_ident_indices(indices: &[StanIndex]) -> Option<Vec<&str>> {
    if indices.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(indices.len());
    for idx in indices {
        match idx {
            StanIndex::At(e) => match strip_parens(e) {
                StanExpr::Ident(name) => out.push(name.as_str()),
                _ => return None,
            },
            StanIndex::All | StanIndex::Range { .. } => return None,
        }
    }
    Some(out)
}

fn indices_have_disallowed_read(
    indices: &[StanIndex],
    target: &str,
    expected_vars: &[&str],
) -> bool {
    indices.iter().any(|idx| match idx {
        StanIndex::At(e) => expr_has_disallowed_read(e, target, expected_vars),
        StanIndex::Range { start, end } => {
            start
                .as_ref()
                .is_some_and(|e| expr_has_disallowed_read(e, target, expected_vars))
                || end
                    .as_ref()
                    .is_some_and(|e| expr_has_disallowed_read(e, target, expected_vars))
        }
        StanIndex::All => false,
    })
}

fn expr_has_disallowed_read(expr: &StanExpr, target: &str, expected_vars: &[&str]) -> bool {
    match expr {
        StanExpr::Ident(id) => id == target,
        StanExpr::Num(_) => false,
        StanExpr::Unary { expr, .. } | StanExpr::Paren(expr) | StanExpr::Transpose(expr) => {
            expr_has_disallowed_read(expr, target, expected_vars)
        }
        StanExpr::Binary { lhs, rhs, .. } => {
            expr_has_disallowed_read(lhs, target, expected_vars)
                || expr_has_disallowed_read(rhs, target, expected_vars)
        }
        StanExpr::Call { args, .. } | StanExpr::Literal { elements: args, .. } => args
            .iter()
            .any(|a| expr_has_disallowed_read(a, target, expected_vars)),
        StanExpr::DistCall { value, args, .. } => {
            expr_has_disallowed_read(value, target, expected_vars)
                || args
                    .iter()
                    .any(|a| expr_has_disallowed_read(a, target, expected_vars))
        }
        StanExpr::Index { base, indices } => {
            if matches!(strip_parens(base), StanExpr::Ident(id) if id == target) {
                plain_ident_indices(indices).as_deref() != Some(expected_vars)
            } else {
                expr_has_disallowed_read(base, target, expected_vars)
                    || indices_have_disallowed_read(indices, target, expected_vars)
            }
        }
        StanExpr::Ternary {
            cond,
            then,
            otherwise,
        } => {
            expr_has_disallowed_read(cond, target, expected_vars)
                || expr_has_disallowed_read(then, target, expected_vars)
                || expr_has_disallowed_read(otherwise, target, expected_vars)
        }
    }
}

#[allow(clippy::too_many_lines)]
fn stmts_have_disallowed_read(
    stmts: &[StanStmt],
    target: &str,
    expected_vars: &[&str],
) -> Option<usize> {
    for stmt in stmts {
        match stmt {
            StanStmt::Decl(decl) => {
                if decl
                    .init
                    .as_ref()
                    .is_some_and(|e| expr_has_disallowed_read(e, target, expected_vars))
                    || decl
                        .ty
                        .all_dims()
                        .into_iter()
                        .any(|e| expr_has_disallowed_read(e, target, expected_vars))
                    || [&decl.ty.constraint.lower, &decl.ty.constraint.upper]
                        .into_iter()
                        .flatten()
                        .any(|e| expr_has_disallowed_read(e, target, expected_vars))
                {
                    return Some(decl.line);
                }
            }
            StanStmt::Assign {
                indices,
                value,
                line,
                ..
            } => {
                if indices_have_disallowed_read(indices, target, expected_vars)
                    || expr_has_disallowed_read(value, target, expected_vars)
                {
                    return Some(*line);
                }
            }
            StanStmt::Sample {
                target: sample_target,
                args,
                trunc,
                line,
                ..
            } => {
                if expr_has_disallowed_read(sample_target, target, expected_vars)
                    || args
                        .iter()
                        .any(|a| expr_has_disallowed_read(a, target, expected_vars))
                    || trunc.as_ref().is_some_and(|t| {
                        [&t.lower, &t.upper]
                            .into_iter()
                            .flatten()
                            .any(|e| expr_has_disallowed_read(e, target, expected_vars))
                    })
                {
                    return Some(*line);
                }
            }
            StanStmt::CheckGrainsize { expr, line }
            | StanStmt::TargetPlusEq { expr, line }
            | StanStmt::VarPlusEq { expr, line, .. } => {
                if expr_has_disallowed_read(expr, target, expected_vars) {
                    return Some(*line);
                }
            }
            StanStmt::IndexPlusEq {
                target: upd,
                indices,
                value,
                line,
            } => {
                if expr_has_disallowed_read(value, target, expected_vars)
                    || (upd != target
                        && indices_have_disallowed_read(indices, target, expected_vars))
                {
                    return Some(*line);
                }
            }
            StanStmt::For {
                start,
                end,
                body,
                line,
                ..
            } => {
                if expr_has_disallowed_read(start, target, expected_vars)
                    || expr_has_disallowed_read(end, target, expected_vars)
                {
                    return Some(*line);
                }
                if let Some(bad) = stmts_have_disallowed_read(body, target, expected_vars) {
                    return Some(bad);
                }
            }
            StanStmt::If {
                cond,
                then_body,
                else_body,
                line,
            } => {
                if expr_has_disallowed_read(cond, target, expected_vars) {
                    return Some(*line);
                }
                if let Some(bad) = stmts_have_disallowed_read(then_body, target, expected_vars) {
                    return Some(bad);
                }
                if let Some(bad) = stmts_have_disallowed_read(else_body, target, expected_vars) {
                    return Some(bad);
                }
            }
            StanStmt::Unsupported { body, .. } => {
                if let Some(bad) = stmts_have_disallowed_read(body, target, expected_vars) {
                    return Some(bad);
                }
            }
        }
    }
    None
}

/// Checks whether all assignments to `name` in `stmts` write distinct 1-based literal
/// slots `1..=k` on the last index position.
fn is_static_element_build(name: &str, k: usize, stmts: &[StanStmt]) -> bool {
    fn collect(name: &str, stmts: &[StanStmt], seen: &mut BTreeSet<i64>) -> bool {
        for stmt in stmts {
            match stmt {
                StanStmt::Assign {
                    target, indices, ..
                } if target == name => {
                    let Some(StanIndex::At(last)) = indices.last() else {
                        return false;
                    };
                    let Some(n) = literal_int_index(last) else {
                        return false;
                    };
                    if !seen.insert(n) {
                        return false;
                    }
                }
                StanStmt::For { body, .. } => {
                    if !collect(name, body, seen) {
                        return false;
                    }
                }
                StanStmt::If {
                    then_body,
                    else_body,
                    ..
                } if Writes::of(name, then_body).total() + Writes::of(name, else_body).total()
                    > 0 =>
                {
                    return false;
                }
                StanStmt::Unsupported { body, .. } if Writes::of(name, body).total() > 0 => {
                    return false;
                }
                _ => {}
            }
        }
        true
    }
    let mut seen = BTreeSet::new();
    collect(name, stmts, &mut seen)
        && seen.len() == k
        && (1..=i64::try_from(k).expect("k fits i64")).all(|i| seen.contains(&i))
}

fn match_2d_init_at_plate(indices: &[StanIndex], plate_var: &str) -> Option<usize> {
    match indices {
        [StanIndex::At(a), StanIndex::At(b)]
            if matches!(strip_parens(a), StanExpr::Ident(id) if id == plate_var) && is_one(b) =>
        {
            Some(1)
        }
        [StanIndex::At(a), StanIndex::At(b)]
            if is_one(a) && matches!(strip_parens(b), StanExpr::Ident(id) if id == plate_var) =>
        {
            Some(0)
        }
        _ => None,
    }
}

fn match_2d_step_at_plate_and_time(
    indices: &[StanIndex],
    plate_var: &str,
    time_var: &str,
) -> Option<usize> {
    match indices {
        [StanIndex::At(a), StanIndex::At(b)]
            if matches!(strip_parens(a), StanExpr::Ident(id) if id == plate_var)
                && matches!(strip_parens(b), StanExpr::Ident(id) if id == time_var) =>
        {
            Some(1)
        }
        [StanIndex::At(a), StanIndex::At(b)]
            if matches!(strip_parens(a), StanExpr::Ident(id) if id == time_var)
                && matches!(strip_parens(b), StanExpr::Ident(id) if id == plate_var) =>
        {
            Some(0)
        }
        _ => None,
    }
}

fn match_2d_whole_slice_init(indices: &[StanIndex]) -> Option<usize> {
    match indices {
        [StanIndex::At(a)] | [StanIndex::At(a), StanIndex::All] if is_one(a) => Some(0),
        [StanIndex::All, StanIndex::At(b)] if is_one(b) => Some(1),
        _ => None,
    }
}

fn matches_2d_whole_slice_at_var(indices: &[StanIndex], time_var: &str, time_axis: usize) -> bool {
    match (time_axis, indices) {
        (0, [StanIndex::At(a)] | [StanIndex::At(a), StanIndex::All]) => {
            matches!(strip_parens(a), StanExpr::Ident(id) if id == time_var)
        }
        (1, [StanIndex::All, StanIndex::At(b)]) => {
            matches!(strip_parens(b), StanExpr::Ident(id) if id == time_var)
        }
        _ => false,
    }
}

fn matches_2d_elem_at_vars(
    indices: &[StanIndex],
    time_var: &str,
    other_var: &str,
    time_axis: usize,
) -> bool {
    match (time_axis, indices) {
        (0, [StanIndex::At(a), StanIndex::At(b)]) => {
            matches!(strip_parens(a), StanExpr::Ident(id) if id == time_var)
                && matches!(strip_parens(b), StanExpr::Ident(id) if id == other_var)
        }
        (1, [StanIndex::At(a), StanIndex::At(b)]) => {
            matches!(strip_parens(a), StanExpr::Ident(id) if id == other_var)
                && matches!(strip_parens(b), StanExpr::Ident(id) if id == time_var)
        }
        _ => false,
    }
}

fn extract_2d_static_init_slot(indices: &[StanIndex], time_axis: usize) -> Option<i64> {
    match (time_axis, indices) {
        (0, [StanIndex::At(a), StanIndex::At(b)]) if is_one(a) => literal_int_index(b),
        (1, [StanIndex::At(a), StanIndex::At(b)]) if is_one(b) => literal_int_index(a),
        _ => None,
    }
}

fn extract_2d_static_slot_at_var(
    indices: &[StanIndex],
    time_var: &str,
    time_axis: usize,
) -> Option<i64> {
    match (time_axis, indices) {
        (0, [StanIndex::At(a), StanIndex::At(b)]) if matches!(strip_parens(a), StanExpr::Ident(id) if id == time_var) => {
            literal_int_index(b)
        }
        (1, [StanIndex::At(a), StanIndex::At(b)]) if matches!(strip_parens(b), StanExpr::Ident(id) if id == time_var) => {
            literal_int_index(a)
        }
        _ => None,
    }
}

/// If `stmt` is a 2D recurrence loop updating `name`, returns its `time_axis` (`0` or `1`).
fn recurrence_2d_loop_axis(name: &str, stmt: &StanStmt) -> Option<usize> {
    let StanStmt::For {
        var, start, body, ..
    } = stmt
    else {
        return None;
    };
    if is_two(start) {
        let mut saw_axis: Option<usize> = None;
        for s in body {
            match s {
                StanStmt::Assign {
                    target, indices, ..
                } if target == name => {
                    let axis = if matches_2d_whole_slice_at_var(indices, var, 0)
                        || extract_2d_static_slot_at_var(indices, var, 0).is_some()
                    {
                        0
                    } else if matches_2d_whole_slice_at_var(indices, var, 1)
                        || extract_2d_static_slot_at_var(indices, var, 1).is_some()
                    {
                        1
                    } else {
                        return None;
                    };
                    if let Some(prev) = saw_axis
                        && prev != axis
                    {
                        return None;
                    }
                    saw_axis = Some(axis);
                }
                StanStmt::For {
                    var: ivar,
                    start: istart,
                    body: ibody,
                    ..
                } if is_one(istart) => {
                    for is in ibody {
                        if let StanStmt::Assign {
                            target, indices, ..
                        } = is
                            && target == name
                        {
                            let axis = if matches_2d_elem_at_vars(indices, var, ivar, 0) {
                                0
                            } else if matches_2d_elem_at_vars(indices, var, ivar, 1) {
                                1
                            } else {
                                return None;
                            };
                            if let Some(prev) = saw_axis
                                && prev != axis
                            {
                                return None;
                            }
                            saw_axis = Some(axis);
                        }
                    }
                }
                _ => {}
            }
        }
        return saw_axis;
    }
    if is_one(start) {
        let mut saw_axis: Option<usize> = None;
        for s in body {
            if let StanStmt::For {
                var: tvar,
                start: tstart,
                body: tbody,
                ..
            } = s
                && is_two(tstart)
            {
                for ts in tbody {
                    if let StanStmt::Assign {
                        target, indices, ..
                    } = ts
                        && target == name
                    {
                        let axis = match_2d_step_at_plate_and_time(indices, var, tvar)?;
                        if let Some(prev) = saw_axis
                            && prev != axis
                        {
                            return None;
                        }
                        saw_axis = Some(axis);
                    }
                }
            }
        }
        return saw_axis;
    }
    None
}

fn has_2d_recurrence_loop_for(name: &str, rest: &[StanStmt]) -> Option<usize> {
    rest.iter()
        .find_map(|stmt| recurrence_2d_loop_axis(name, stmt))
}

#[allow(clippy::too_many_lines)]
fn is_recurrence_in_rest(name: &str, rest: &[StanStmt]) -> bool {
    // 1. Existing 1D recurrence: `name[1] = ...` followed by `for (t in 2:T) name[t] = ...`
    //    with no other writes to `name`.
    for (idx, stmt) in rest.iter().enumerate() {
        let w = Writes::of(name, std::slice::from_ref(stmt));
        if w.total() == 0 {
            continue;
        }
        // 1D init followed by 1D recurrence loop (exactly 2 total writes).
        if let StanStmt::Assign {
            target, indices, ..
        } = stmt
            && target == name
            && let [StanIndex::At(i)] = indices.as_slice()
            && is_one(i)
            && Writes::of(name, &rest[idx + 1..]).total() == 1
            && has_recurrence_loop_for(name, &rest[idx + 1..])
        {
            return true;
        }
        // 2D combined outer-plate recurrence: single `for (c in 1:C)` containing `name[c, 1]`
        // and `for (t in 2:T) name[c, t]` (or `[1, c]`/`[t, c]`), with no other writes to `name`.
        if let StanStmt::For {
            var: pvar,
            start: pstart,
            body: pbody,
            ..
        } = stmt
            && is_one(pstart)
            && w.assigned == 2
            && Writes::of(name, &rest[idx + 1..]).total() == 0
        {
            let mut init_axis = None;
            let mut step_axis = None;
            for ps in pbody {
                if let StanStmt::Assign {
                    target, indices, ..
                } = ps
                    && target == name
                {
                    init_axis = match_2d_init_at_plate(indices, pvar);
                } else if let StanStmt::For {
                    var: tvar,
                    start: tstart,
                    body: tbody,
                    ..
                } = ps
                    && is_two(tstart)
                {
                    for ts in tbody {
                        if let StanStmt::Assign {
                            target, indices, ..
                        } = ts
                            && target == name
                        {
                            step_axis = match_2d_step_at_plate_and_time(indices, pvar, tvar);
                        }
                    }
                }
            }
            if init_axis.is_some() && init_axis == step_axis {
                return true;
            }
        }
        // 2D separated init(s) followed by a single 2D recurrence loop, with no other writes.
        let Some(time_axis) = has_2d_recurrence_loop_for(name, &rest[idx + 1..]) else {
            return false;
        };
        let mut saw_loop = false;
        for later in &rest[idx..] {
            let lw = Writes::of(name, std::slice::from_ref(later));
            if lw.total() == 0 {
                continue;
            }
            if saw_loop {
                return false;
            }
            if recurrence_2d_loop_axis(name, later) == Some(time_axis) {
                saw_loop = true;
                continue;
            }
            let valid_init = match later {
                StanStmt::Assign {
                    target, indices, ..
                } if target == name => {
                    match_2d_whole_slice_init(indices) == Some(time_axis)
                        || extract_2d_static_init_slot(indices, time_axis).is_some()
                }
                StanStmt::For {
                    var: pvar,
                    start: pstart,
                    body: pbody,
                    ..
                } if is_one(pstart) && lw.assigned == 1 => pbody.iter().any(|ps| {
                    matches!(
                        ps,
                        StanStmt::Assign { target, indices, .. }
                            if target == name && match_2d_init_at_plate(indices, pvar) == Some(time_axis)
                    )
                }),
                _ => false,
            };
            if !valid_init {
                return false;
            }
        }
        return saw_loop;
    }
    false
}

fn has_recurrence_loop_for(name: &str, rest: &[StanStmt]) -> bool {
    rest.iter().any(|stmt| {
        if let StanStmt::For {
            var, start, body, ..
        } = stmt
            && is_two(start)
        {
            body.iter().any(|s| {
                matches!(
                    s,
                    StanStmt::Assign { target, indices, .. }
                        if target == name
                            && matches!(indices.as_slice(), [StanIndex::At(i)] if matches!(strip_parens(i), StanExpr::Ident(id) if id == var))
                )
            })
        } else {
            false
        }
    })
}

fn collect_lagged_targets<'a>(
    expr: &'a StanExpr,
    loop_var: &str,
    candidates: &BTreeSet<&str>,
    out: &mut BTreeSet<&'a str>,
) {
    match expr {
        StanExpr::Index { base, indices } => {
            if let StanExpr::Ident(name) = strip_parens(base)
                && candidates.contains(name.as_str())
                && let [StanIndex::At(idx)] = indices.as_slice()
                && matches!(
                    strip_parens(idx),
                    StanExpr::Binary {
                        op: StanBinOp::Sub,
                        lhs,
                        rhs,
                    } if matches!(strip_parens(lhs), StanExpr::Ident(id) if id == loop_var) && is_one(rhs)
                )
            {
                out.insert(name.as_str());
            }
            collect_lagged_targets(base, loop_var, candidates, out);
            for idx in indices {
                match idx {
                    StanIndex::At(e) => collect_lagged_targets(e, loop_var, candidates, out),
                    StanIndex::Range { start, end } => {
                        if let Some(s) = start {
                            collect_lagged_targets(s, loop_var, candidates, out);
                        }
                        if let Some(e) = end {
                            collect_lagged_targets(e, loop_var, candidates, out);
                        }
                    }
                    StanIndex::All => {}
                }
            }
        }
        StanExpr::Unary { expr: e, .. } | StanExpr::Paren(e) | StanExpr::Transpose(e) => {
            collect_lagged_targets(e, loop_var, candidates, out);
        }
        StanExpr::Binary { lhs, rhs, .. } => {
            collect_lagged_targets(lhs, loop_var, candidates, out);
            collect_lagged_targets(rhs, loop_var, candidates, out);
        }
        StanExpr::Call { args, .. } => {
            for a in args {
                collect_lagged_targets(a, loop_var, candidates, out);
            }
        }
        StanExpr::DistCall { value, args, .. } => {
            collect_lagged_targets(value, loop_var, candidates, out);
            for a in args {
                collect_lagged_targets(a, loop_var, candidates, out);
            }
        }
        StanExpr::Ternary {
            cond,
            then,
            otherwise,
        } => {
            collect_lagged_targets(cond, loop_var, candidates, out);
            collect_lagged_targets(then, loop_var, candidates, out);
            collect_lagged_targets(otherwise, loop_var, candidates, out);
        }
        StanExpr::Literal { elements, .. } => {
            for e in elements {
                collect_lagged_targets(e, loop_var, candidates, out);
            }
        }
        StanExpr::Num(_) | StanExpr::Ident(_) => {}
    }
}

fn extract_data_residual(init: &Expr, step: &Expr, plate: &Plate) -> Option<(Expr, Expr, Expr)> {
    let Node::Bin(BinOp::Sub, lhs_1, rhs_1) = &init.node else {
        return None;
    };
    let Node::Bin(BinOp::Sub, lhs_t, rhs_t) = &step.node else {
        return None;
    };
    let Node::Index {
        base: base_1,
        subs: subs_1,
    } = &lhs_1.node
    else {
        return None;
    };
    let Node::Index {
        base: base_t,
        subs: subs_t,
    } = &lhs_t.node
    else {
        return None;
    };
    if base_1 != base_t || base_1.depends_on_param() || base_1.ty.dims() != [plate.dim.clone()] {
        return None;
    }
    let [Some(idx_1)] = subs_1.as_slice() else {
        return None;
    };
    let [Some(idx_t)] = subs_t.as_slice() else {
        return None;
    };
    if !matches!(idx_1.node, Node::Int(1)) || !matches!(&idx_t.node, Node::Plate(p) if p == plate) {
        return None;
    }
    Some(((**base_1).clone(), (**rhs_1).clone(), (**rhs_t).clone()))
}

fn replace_carry_with_expr(expr: Expr, carry: &str, replacement: &Expr) -> Result<Expr, Refusal> {
    if let Node::Var {
        name,
        kind: VarKind::Carry { .. },
        ..
    } = &expr.node
        && name == carry
    {
        return Ok(replacement.clone());
    }
    expr.map_children(&mut |child| replace_carry_with_expr(child, carry, replacement))
}

fn strip_parens(mut expr: &StanExpr) -> &StanExpr {
    while let StanExpr::Paren(inner) = expr {
        expr = inner;
    }
    expr
}

/// Splits `a + b - c` into signed terms.
fn split_sum<'a>(expr: &'a StanExpr, negative: bool, out: &mut Vec<(bool, &'a StanExpr)>) {
    match strip_parens(expr) {
        StanExpr::Binary {
            op: op @ (StanBinOp::Add | StanBinOp::Sub),
            lhs,
            rhs,
        } => {
            split_sum(lhs, negative, out);
            split_sum(rhs, negative ^ (*op == StanBinOp::Sub), out);
        }
        StanExpr::Unary {
            op: StanUnOp::Neg,
            expr,
        } => split_sum(expr, !negative, out),
        term => out.push((negative, term)),
    }
}

/// Splits `normal_lpdf` into `normal` and `lpdf`.
fn density_name(name: &str) -> Option<(&str, &str)> {
    name.rsplit_once('_').filter(|(_, suffix)| {
        matches!(
            *suffix,
            "lpdf" | "lpmf" | "lupdf" | "lupmf" | "lcdf" | "lccdf"
        )
    })
}

fn check_counted(name: &str, accumulator: &Accumulator) -> Res<()> {
    if accumulator.counted == accumulator.terms.len() {
        return Ok(());
    }
    refuse(
        format!("accumulator {name} that never reaches target"),
        "Stan ignores its terms; remove them, or add `target += ...` after the last one",
    )
    .map_err(|r| r.at(accumulator.line))
}

/// Whether every element is a `softmax`, which is always a simplex.
fn is_softmax(value: &Expr) -> bool {
    match &value.node {
        Node::Whole("softmax", _) => true,
        Node::Local { def: inner, .. } | Node::Comp { body: inner, .. } => is_softmax(inner),
        _ => false,
    }
}

type WeightedDensity<'a> = (Vec<&'a StanExpr>, &'a str, &'a StanExpr, &'a [StanExpr]);

/// Reads `w₁ * w₂ * d_lpdf(y | ...)` as weights and one density call.
fn split_weight(expr: &StanExpr) -> Option<WeightedDensity<'_>> {
    match strip_parens(expr) {
        StanExpr::DistCall { name, value, args } if density_name(name).is_some() => {
            Some((Vec::new(), name, value, args))
        }
        StanExpr::Binary {
            op: StanBinOp::Mul | StanBinOp::ElMul,
            lhs,
            rhs,
        } => {
            let (mut found, weight) = match (split_weight(lhs), split_weight(rhs)) {
                (Some(found), None) => (found, rhs),
                (None, Some(found)) => (found, lhs),
                _ => return None,
            };
            found.0.push(weight);
            Some(found)
        }
        _ => None,
    }
}

/// How often later statements write a variable.
#[derive(Default)]
struct Writes {
    assigned: usize,
    accumulated: usize,
    index_accumulated: usize,
}

impl Writes {
    fn of(name: &str, stmts: &[StanStmt]) -> Self {
        let mut writes = Self::default();
        writes.count(name, stmts);
        writes
    }

    const fn total(&self) -> usize {
        self.assigned + self.accumulated + self.index_accumulated
    }

    fn count(&mut self, name: &str, stmts: &[StanStmt]) {
        for stmt in stmts {
            match stmt {
                StanStmt::Assign {
                    target,
                    indices,
                    value,
                    ..
                } if target == name => {
                    if indices.is_empty() && extract_self_add(name, value).is_some() {
                        self.accumulated += 1;
                    } else {
                        self.assigned += 1;
                    }
                }
                StanStmt::VarPlusEq { name: target, .. } if target == name => {
                    self.accumulated += 1;
                }
                StanStmt::IndexPlusEq { target, .. } if target == name => {
                    self.index_accumulated += 1;
                }
                StanStmt::For { body, .. } | StanStmt::Unsupported { body, .. } => {
                    self.count(name, body);
                }
                StanStmt::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    self.count(name, then_body);
                    self.count(name, else_body);
                }
                _ => {}
            }
        }
    }
}

pub(crate) fn for_each_decl<'a>(stmts: &'a [StanStmt], f: &mut dyn FnMut(&'a StanDecl)) {
    for stmt in stmts {
        match stmt {
            StanStmt::Decl(decl) => f(decl),
            StanStmt::For { body, .. } | StanStmt::Unsupported { body, .. } => {
                for_each_decl(body, f);
            }
            StanStmt::If {
                then_body,
                else_body,
                ..
            } => {
                for_each_decl(then_body, f);
                for_each_decl(else_body, f);
            }
            _ => {}
        }
    }
}

fn collect_written_names(stmt: &StanStmt, out: &mut BTreeSet<String>) {
    match stmt {
        StanStmt::Decl(d) => {
            out.insert(d.name.clone());
        }
        StanStmt::Assign { target, .. } | StanStmt::IndexPlusEq { target, .. } => {
            out.insert(target.clone());
        }
        StanStmt::VarPlusEq { name, .. } => {
            out.insert(name.clone());
        }
        StanStmt::For { body, .. } | StanStmt::Unsupported { body, .. } => {
            for s in body {
                collect_written_names(s, out);
            }
        }
        StanStmt::If {
            then_body,
            else_body,
            ..
        } => {
            for s in then_body.iter().chain(else_body) {
                collect_written_names(s, out);
            }
        }
        StanStmt::Sample { .. }
        | StanStmt::CheckGrainsize { .. }
        | StanStmt::TargetPlusEq { .. } => {}
    }
}

fn statement_blocks(program: &StanProgram) -> [&[StanStmt]; 4] {
    [
        &program.transformed_data,
        &program.transformed_parameters,
        &program.model,
        &program.generated_quantities,
    ]
}

/// Data and parameter names, and all declared names.
pub(crate) fn declared_names(program: &StanProgram) -> Res<(BTreeSet<String>, BTreeSet<String>)> {
    let mut globals = BTreeSet::new();
    for decl in program.data.iter().chain(&program.parameters) {
        if !globals.insert(decl.name.clone()) {
            return Err(redeclared(&decl.name, decl.line));
        }
    }
    let mut names = globals.clone();
    let mut clash = None;
    for block in statement_blocks(program) {
        for_each_decl(block, &mut |d| {
            if globals.contains(&d.name) {
                clash.get_or_insert(d);
            }
            names.insert(d.name.clone());
        });
    }
    match clash {
        Some(decl) => Err(redeclared(&decl.name, decl.line)),
        None => Ok((globals, names)),
    }
}

fn redeclared(name: &str, line: usize) -> StanImportError {
    StanImportError::Parse {
        line,
        message: format!("`{name}` is already declared"),
    }
}

/// Names used directly as a size, a loop bound, or an index upper bound.
fn referenced_dims(program: &StanProgram) -> BTreeSet<String> {
    let mut dims = BTreeSet::new();
    let mut decl = |d: &StanDecl| {
        let index_bound = (d.ty.base == StanBaseType::Int
            && d.ty.constraint.lower.as_ref().is_some_and(is_one))
        .then_some(d.ty.constraint.upper.as_ref())
        .flatten();
        for size in d.ty.all_dims().into_iter().chain(index_bound) {
            if let StanExpr::Ident(name) = size {
                dims.insert(name.clone());
            }
        }
    };
    program
        .data
        .iter()
        .chain(&program.parameters)
        .for_each(&mut decl);
    for block in statement_blocks(program) {
        for_each_decl(block, &mut decl);
    }
    for block in statement_blocks(program) {
        loop_bounds(block, &mut dims);
    }
    dims
}

fn loop_bounds(stmts: &[StanStmt], dims: &mut BTreeSet<String>) {
    for stmt in stmts {
        match stmt {
            StanStmt::For { end, body, .. } => {
                if let StanExpr::Ident(name) = end {
                    dims.insert(name.clone());
                }
                loop_bounds(body, dims);
            }
            StanStmt::If {
                then_body,
                else_body,
                ..
            } => {
                loop_bounds(then_body, dims);
                loop_bounds(else_body, dims);
            }
            StanStmt::Unsupported { body, .. } => loop_bounds(body, dims),
            _ => {}
        }
    }
}

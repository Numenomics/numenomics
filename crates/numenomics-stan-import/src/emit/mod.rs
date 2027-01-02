//! Statement lowering: Stan blocks to ordered `.num` statements.
//!
//! See `LOWERING.md` for the specification this module implements.

mod bindings;
mod decls;
mod densities;
mod gq;
mod print;
mod recurrence;
mod stmts;
mod syntax;

pub(crate) use syntax::{declared_names, for_each_decl};

use self::syntax::{Writes, referenced_dims, statement_blocks};
use crate::StanImportError;
use crate::ast::{StanBaseType, StanDecl, StanExpr, StanProgram, StanStmt, StanTrunc};
use crate::dims::DimTable;
use crate::expr::{Dim, Expr, Node, Plate, Ty, VarKind};
use crate::range::{Need, Range};
use crate::refusal::{Refusal, refuse};
use crate::render::{Facts, lag};
use crate::translate::Translator;
use numenomics_model::DistFamily;
use std::collections::{BTreeMap, BTreeSet};

pub(super) type Res<T> = Result<T, StanImportError>;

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

pub(super) const CDF_FAMILIES: &str = "`.num` evaluates the CDF of normal, cauchy, double_exponential, logistic, gumbel, exponential, lognormal, weibull, frechet and pareto only";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Block {
    TransformedData,
    TransformedParameters,
    Model,
    GeneratedQuantities,
}

/// A plate opened by one Stan loop or one vectorized statement. Leaves share a
/// `plate` block only when they come from the same loop.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Frame {
    pub(super) plate: Plate,
    pub(super) id: usize,
}

/// Constraint on a parameter.
#[derive(Debug, Clone)]
pub(super) enum Support {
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
    pub(super) fn range(&self) -> Range {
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

    pub(super) const fn intrinsic_rank(&self) -> usize {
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

    pub(super) fn at_plates(&self, target_plates: &[Plate]) -> Result<Self, Refusal> {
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
pub(super) struct Accumulator {
    pub(super) terms: Vec<Leaf>,
    /// How many of `terms` a `target += lp` has already counted.
    pub(super) counted: usize,
    pub(super) line: usize,
}

#[derive(Debug, Clone)]
pub(super) struct Param {
    pub(super) name: String,
    pub(super) ty: Ty,
    pub(super) support: Support,
    pub(super) line: usize,
}

#[derive(Debug, Clone, Default)]
pub(super) enum Modifier {
    #[default]
    None,
    Weight(Expr),
    Trunc(Option<Expr>, Option<Expr>),
    /// `| cens(lower, upper)`.
    Cens(Option<Expr>, Option<Expr>),
}

#[derive(Debug, Clone)]
pub(super) struct Density {
    pub(super) family: DistFamily,
    pub(super) args: Vec<Expr>,
    /// Optional `| mi(is_skipped)` data-constant skip guard (e.g. `if (!prior_only)`).
    pub(super) mi: Option<Expr>,
    pub(super) modifier: Modifier,
}

#[derive(Debug, Clone)]
pub(super) enum LeafKind {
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
pub(super) struct Leaf {
    pub(super) line: usize,
    pub(super) frames: Vec<Frame>,
    pub(super) kind: LeafKind,
    /// When this leaf is an unconditional `std_normal` / `normal(0, 1)` potential on a
    /// constant 1-based slice `param[slice_1based, :]` of a 2D `Support::Real` parameter,
    /// records `(param, slice_1based)` so contiguous full-coverage slice priors can be
    /// consolidated into a single declarative 2D `normal(0, 1)` prior.
    pub(super) slice_prior: Option<(String, usize)>,
}

impl Leaf {
    pub(super) fn defines(&self) -> Option<&str> {
        match &self.kind {
            LeafKind::Bind { name, .. } | LeafKind::Latent { name, .. } => Some(name),
            LeafKind::Observe { .. } | LeafKind::Potential(_) => None,
        }
    }

    pub(super) fn exprs(&self) -> Vec<&Expr> {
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
    pub(super) fn uses(&self) -> BTreeSet<&str> {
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
    pub(super) fn exprs(&self) -> impl Iterator<Item = &Expr> {
        let (a, b) = match &self.modifier {
            Modifier::None => (None, None),
            Modifier::Weight(w) => (Some(w), None),
            Modifier::Trunc(lo, hi) | Modifier::Cens(lo, hi) => (lo.as_ref(), hi.as_ref()),
        };
        self.args.iter().chain(self.mi.as_ref()).chain(a).chain(b)
    }
}

pub(super) fn collect_names<'a>(expr: &'a Expr, out: &mut BTreeSet<&'a str>) {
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
pub(super) struct Factor<'a> {
    pub(super) target: &'a StanExpr,
    pub(super) dist: &'a str,
    pub(super) args: &'a [StanExpr],
    pub(super) line: usize,
    pub(super) role: Role<'a>,
}

pub(super) enum TargetMod {
    None,
    Weight(Expr),
    Trunc(Box<(Option<Expr>, Option<Expr>)>),
}

pub(super) enum Role<'a> {
    Sample(Option<&'a StanTrunc>),
    /// `target += [weight *] d_lpdf(...)`; optional `trunc` attaches `| trunc(lo, hi)` when paired
    /// with a matching truncation normalizer (`- k * d_lccdf`, `- k * d_lcdf`, or
    /// `- k * log_diff_exp(d_lcdf, d_lcdf)`) on a parameter whose declared bounds cover `(lo, hi)`.
    /// `paired_half_norm` is `true` when Case A already accounted for `fold_half`'s `+w * N_x * ln(2)`.
    Target {
        modifier: TargetMod,
        paired_half_norm: bool,
    },
    /// `d_lcdf`: the value is known to be at most `y`.
    AtMost,
    /// `d_lccdf`: the value is known to be at least `y`.
    AtLeast,
}

/// Unconsumed `fold_half` credit (`+ w * N_x * ln(2)`) from a positive-support zero-centered prior
/// folded without an in-statement normalizer, reconciled if a later statement supplies a matching
/// `- k * d_lccdf(0 | [nu,] 0, s)`.
#[derive(Debug, Clone)]
pub(super) struct HalfFoldCredit {
    pub(super) dist: &'static str,
    pub(super) args: Vec<Expr>,
    /// Per-iteration `w * N_unlooped` multiplicity inside `loops`.
    pub(super) per_iter_weight_times_count: Expr,
    /// Total outer-scope `w * N_total` multiplicity across all dimensions of the parameter.
    pub(super) total_weight_times_count: Expr,
    pub(super) loops: Vec<Frame>,
    pub(super) accumulator: Option<String>,
    pub(super) guard: Option<Expr>,
}

/// Standalone zero-centered `- k * d_lccdf(0 | [nu,] 0, s)` normalizer already emitted as
/// `+ k * ln(2)`; if a subsequent matching positive-support prior lowers via `latent()` (or a
/// deferred accumulator promotes a matching credit into this scope), `ln(2)` is reconciled so it
/// is never double-counted.
#[derive(Debug, Clone)]
pub(super) struct StandaloneZeroSymNorm {
    pub(super) dist: &'static str,
    pub(super) args: Vec<Expr>,
    pub(super) loops: Vec<Frame>,
    pub(super) accumulator: Option<String>,
    pub(super) guard: Option<Expr>,
}

/// Metadata for a local variable eligible for straight-line SSA reassignment.
#[derive(Debug, Clone)]
pub(super) struct LocalMeta {
    pub(super) ty: Ty,
    pub(super) depth: usize,
    pub(super) decl: Box<StanDecl>,
    pub(super) version: usize,
}

pub(super) struct Emitter {
    pub(super) scope: Translator,
    pub(super) block: Block,
    pub(super) loops: Vec<Frame>,
    pub(super) next_frame: usize,
    pub(super) params: Vec<Param>,
    /// Parameters that already have their prior.
    pub(super) declared: BTreeSet<String>,
    /// Parameters targeted by an unconditional (`if`-free) sampling / `*_lpdf` statement in
    /// `transformed parameters` or `model`, preventing an earlier `if`-guarded sampling statement
    /// from claiming the parameter's primary declaration.
    pub(super) unconditional_prior_params: BTreeSet<String>,
    /// Integer data declared `<lower=1, upper=D>`.
    pub(super) category_dims: BTreeMap<String, Dim>,
    pub(super) accumulated: BTreeMap<String, Accumulator>,
    /// Variables in scope whose definition may be undefined for some draws.
    pub(super) partial: Vec<(String, usize)>,
    /// Straight-line reassignable locals tracked for SSA versioning.
    pub(super) locals_meta: BTreeMap<String, LocalMeta>,
    /// Active data-constant, plate-free `if (cond)` guards enclosing the current statements.
    pub(super) if_guards: Vec<Expr>,
    /// Name of the density accumulator currently being appended to (`lprior += ...`), or `None`.
    pub(super) active_accumulator: Option<String>,
    /// Unconsumed `fold_half` credits reconciled against split-statement `- d_lccdf(0 | 0, s)`.
    pub(super) unconsumed_half_folds: Vec<HalfFoldCredit>,
    /// Standalone `- d_lccdf(0 | 0, s)` normalizers already emitted as `+k * ln(2)`.
    pub(super) standalone_zero_sym_norms: Vec<StandaloneZeroSymNorm>,
    /// Scalar real variables declared in `transformed parameters` that accumulate in `model`.
    pub(super) model_accumulators: BTreeSet<String>,
    pub(super) leaves: Vec<Leaf>,
    pub(super) facts: Facts,
    /// Data and parameters, which Stan does not let other names shadow.
    pub(super) globals: BTreeSet<String>,
    /// Every declared Stan name; generated plate variables avoid them.
    pub(super) idents: BTreeSet<String>,
    /// Top-level names declared in `generated quantities {}`; `model {}` locals sharing a name
    /// with a `generated quantities` `emit` are disambiguated so `.num` never collides.
    pub(super) gq_names: BTreeSet<String>,
    /// Local residual bindings `err = y - loc` (parameter-free data `y`) eligible for exact
    /// location-family rewrite `err ~ d(m, ...)` -> `observe y ~ d(loc + m, ...)`.
    pub(super) residuals: BTreeMap<String, (Expr, Expr)>,
    /// Inferred data dimension equalities (`D_target == LinearForm`) from unconditional
    /// `transformed data` container-build loops, checked for global consistency.
    pub(super) inferred_dim_eqs: BTreeMap<crate::expr::Dim, crate::dims::LinearForm>,
    /// Variables without a `.num` form. Using one is an error, so those left
    /// when the model is complete are unused.
    pub(super) omitted: Vec<(String, StanImportError)>,
    pub(super) warnings: Vec<String>,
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
        let lower = decl
            .ty
            .constraint
            .lower
            .as_ref()
            .and_then(|e| dims.raw_form_of(e))
            .and_then(|f| f.as_constant());
        let upper = decl
            .ty
            .constraint
            .upper
            .as_ref()
            .and_then(|e| dims.raw_form_of(e))
            .and_then(|f| f.as_constant());
        if referenced.contains(&decl.name) {
            check_name(&decl.name).map_err(|r| r.at(decl.line))?;
            dims.add_data_dim_with_bounds(&decl.name, lower, upper);
        } else {
            dims.add_int_data_with_bounds(&decl.name, lower, upper);
        }
    }
    for decl in &program.data {
        if decl.ty.base == StanBaseType::Int
            && decl.ty.type_dims.is_empty()
            && decl.ty.array_dims.len() == 1
        {
            let static_len = dims
                .raw_form_of(&decl.ty.array_dims[0])
                .and_then(|f| f.as_constant());
            dims.add_int_data_array(&decl.name, static_len);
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
    crate::unify::unify_program(program, &mut dims)?;
    let unification_warnings = dims.unification_warnings();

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

    let unconditional_prior_params = collect_unconditional_prior_params(program);
    let verified_helpers = crate::brms_helpers::verify_all(program);
    let mut emitter = Emitter {
        scope: Translator {
            names: BTreeMap::new(),
            dims,
            functions: program.functions.clone(),
            overloaded_functions: program.overloaded_functions.clone(),
            pure_functions: program.pure_functions.clone(),
            verified_helpers,
            warnings: Vec::new(),
            inline_depth: 0,
            active_inlines: Vec::new(),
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
        unconditional_prior_params,
        category_dims: BTreeMap::new(),
        accumulated: BTreeMap::new(),
        partial: Vec::new(),
        locals_meta: BTreeMap::new(),
        if_guards: Vec::new(),
        active_accumulator: None,
        unconsumed_half_folds: Vec::new(),
        standalone_zero_sym_norms: Vec::new(),
        model_accumulators,
        leaves: Vec::new(),
        facts: Facts::default(),
        globals,
        idents,
        gq_names,
        residuals: BTreeMap::new(),
        inferred_dim_eqs: BTreeMap::new(),
        omitted: Vec::new(),
        warnings: unification_warnings,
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
    emitter.consolidate_slice_priors(program, first_param_leaf)?;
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

pub(super) fn plates(frames: &[Frame]) -> Vec<Plate> {
    frames.iter().map(|f| f.plate.clone()).collect()
}

pub(super) fn repeated<'a>(dims: impl Iterator<Item = &'a Dim>) -> Option<&'a Dim> {
    let mut seen = BTreeSet::new();
    dims.into_iter().find(|d| !seen.insert(*d))
}

pub(super) fn check_name(name: &str) -> Result<(), Refusal> {
    if KEYWORDS.contains(&name) {
        return refuse(
            format!("name {name}"),
            "it is a `.num` keyword; rename the variable",
        );
    }
    Ok(())
}

pub(super) fn check_counted(name: &str, accumulator: &Accumulator) -> Res<()> {
    if accumulator.counted == accumulator.terms.len() {
        return Ok(());
    }
    refuse(
        format!("accumulator {name} that never reaches target"),
        "Stan ignores its terms; remove them, or add `target += ...` after the last one",
    )
    .map_err(|r| r.at(accumulator.line))
}

/// Pre-scans `transformed parameters` and `model` for parameter names targeted by an
/// unconditional (outside any `if`) sampling or density statement (`~`, `*_lpdf`, `*_lupdf`,
/// `*_lpmf`, `*_lupmf`). Used so an earlier `if (flag) { x ~ d1; }` followed by an unconditional
/// `x ~ d2;` keeps `x ~ d2` as the primary declaration and emits the guarded branch as a
/// `select`-gated `potential`.
fn collect_unconditional_prior_params(program: &StanProgram) -> BTreeSet<String> {
    fn root_ident(expr: &StanExpr) -> Option<&str> {
        match expr {
            StanExpr::Ident(name) => Some(name.as_str()),
            StanExpr::Paren(inner) | StanExpr::Transpose(inner) => root_ident(inner),
            StanExpr::Index { base, .. } => root_ident(base),
            StanExpr::Call { name, args }
                if matches!(name.as_str(), "to_vector" | "to_row_vector" | "transpose")
                    && args.len() == 1 =>
            {
                root_ident(&args[0])
            }
            _ => None,
        }
    }

    fn is_density_fn(name: &str) -> bool {
        name.ends_with("_lpdf")
            || name.ends_with("_lupdf")
            || name.ends_with("_lpmf")
            || name.ends_with("_lupmf")
    }

    fn scan_expr(expr: &StanExpr, param_names: &BTreeSet<&str>, out: &mut BTreeSet<String>) {
        match expr {
            StanExpr::DistCall { name, value, .. } if is_density_fn(name) => {
                if let Some(id) = root_ident(value)
                    && param_names.contains(id)
                {
                    out.insert(id.to_owned());
                }
            }
            StanExpr::Call { name, args } if is_density_fn(name) && args.len() == 1 => {
                if let Some(id) = root_ident(&args[0])
                    && param_names.contains(id)
                {
                    out.insert(id.to_owned());
                }
            }
            StanExpr::Binary {
                op:
                    crate::ast::StanBinOp::Add | crate::ast::StanBinOp::Sub | crate::ast::StanBinOp::Mul,
                lhs,
                rhs,
            } => {
                scan_expr(lhs, param_names, out);
                scan_expr(rhs, param_names, out);
            }
            StanExpr::Unary { expr: inner, .. } | StanExpr::Paren(inner) => {
                scan_expr(inner, param_names, out);
            }
            _ => {}
        }
    }

    fn scan_stmts(stmts: &[StanStmt], param_names: &BTreeSet<&str>, out: &mut BTreeSet<String>) {
        for stmt in stmts {
            match stmt {
                StanStmt::Sample { target, .. } => {
                    if let Some(id) = root_ident(target)
                        && param_names.contains(id)
                    {
                        out.insert(id.to_owned());
                    }
                }
                StanStmt::TargetPlusEq { expr, .. } | StanStmt::VarPlusEq { expr, .. } => {
                    scan_expr(expr, param_names, out);
                }
                StanStmt::For { body, .. } => scan_stmts(body, param_names, out),
                // Do not descend into `if` / `else`: guarded statements are conditional.
                StanStmt::If { .. }
                | StanStmt::Decl(_)
                | StanStmt::Assign { .. }
                | StanStmt::CheckGrainsize { .. }
                | StanStmt::IndexPlusEq { .. }
                | StanStmt::Return { .. }
                | StanStmt::Unsupported { .. } => {}
            }
        }
    }

    let param_names: BTreeSet<&str> = program.parameters.iter().map(|d| d.name.as_str()).collect();
    let mut out = BTreeSet::new();
    scan_stmts(&program.transformed_parameters, &param_names, &mut out);
    scan_stmts(&program.model, &param_names, &mut out);
    out
}

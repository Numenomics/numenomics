//! Hygienic module/submodel resolver and lowerer from `.num` AST to `numenomics_model::Model`.

use crate::ast::{
    BinOp, DimParamKind, DistCall, DistDef, DistModifierAst, Expr, ExprKind as AstExprKind, FnDef,
    FnStmt, ModelDef, SourceFile, Stmt, SupportSpec, TypeExpr, UnOp,
};
use numenomics_model::{
    ALGEBRA_SOLVER_USER_PREFIX, Atom, Bounds, DensityKernel, DimId, DimKind, DistFamily,
    DistModifier, Dtype, ExprId, ExprKind, FactorKind, FactorRole, GpKernel, IndexMap, KernelId,
    LinOp, LinalgKernel, Literal, MATRIX_INVERSE_KERNEL, MapOp, Model, ODE_BDF_USER_PREFIX,
    ODE_RK45_USER_PREFIX, PotentialRole, QR_THIN_Q_KERNEL, QR_THIN_R_KERNEL, ReduceOp,
    SCATTER_KERNEL, ScanOutput, Size, SourceSpan, Stage, Support, Ty, VEC_LIKE_KERNEL, VarId,
    VarKind, is_ode_kernel, ode_kernel_accepts_tol, parse_user_algebra_kernel,
    parse_user_ode_kernel,
};
use std::collections::{BTreeMap, BTreeSet};
use thiserror::Error;

/// Error during hygienic module resolution or lowering to `ModelGraph` v2 IR.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("lower error at {span}: {message}")]
pub struct LowerError {
    /// Offending AST source span.
    pub span: SourceSpan,
    /// Actionable diagnostic message.
    pub message: String,
}

/// Registry of parsed `.num` modules enabling hygienic cross-module `import` resolution.
#[derive(Debug, Clone, Default)]
pub struct ModuleRegistry {
    modules: BTreeMap<String, SourceFile>,
}

impl ModuleRegistry {
    /// Creates an empty module registry.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            modules: BTreeMap::new(),
        }
    }

    /// Registers a parsed `.num` file under its `module` path (or explicit fallback name).
    pub fn register(&mut self, file: SourceFile) {
        if let Some(m) = &file.module {
            self.modules.insert(m.joined(), file);
        }
    }

    /// Registers a parsed `.num` file under an explicit module path.
    pub fn register_as(&mut self, path: impl Into<String>, file: SourceFile) {
        self.modules.insert(path.into(), file);
    }

    /// Retrieves a module by dotted path.
    #[must_use]
    pub fn get(&self, path: &str) -> Option<&SourceFile> {
        self.modules.get(path)
    }
}

/// Returns `true` if `name` is a built-in `.num` callable function, reduction,
/// kernel constructor, ODE kernel, density kernel, distribution, or `<dist>_rng` draw.
#[must_use]
pub fn is_builtin_callable_name(name: &str) -> bool {
    is_builtin_expr_fn_name(name) || DistFamily::from_name(name).is_some()
}

/// Returns `true` if a call `name(...)` in expression position means a built-in, so that no
/// user `fn` may have this name. Bare distribution names are callable only after `~`.
pub(crate) fn is_builtin_expr_fn_name(name: &str) -> bool {
    matches!(
        name,
        "zeros"
            | "ones"
            | "expand"
            | "sum"
            | "prod"
            | "log_sum_exp"
            | "mean"
            | "max"
            | "min"
            | "dot"
            | "rbf"
            | "matern32"
            | "matern52"
            | "ou"
            | "ornstein_uhlenbeck"
            | "periodic"
            | "linear_kernel"
            | "diag"
            | "dense"
            | "select"
            | "softmax"
            | "pow"
            | "log_add_exp"
            | "log_diff_exp"
            | "log_mix"
            | "exp"
            | "log"
            | "log1p"
            | "sqrt"
            | "abs"
            | "tanh"
            | "sigmoid"
            | "inv_logit"
            | "softplus"
            | "log1p_exp"
            | "logit"
            | "sin"
            | "cos"
            | "atan"
            | "expm1"
            | "lgamma"
            | "normal_cdf"
            | "Phi"
            | "phi_approx"
            | "Phi_approx"
            | "erfcx"
            | "log_bessel_i0"
            | "bessel_ive"
            | "cauchit_inv"
            | "cloglog_inv"
            | "tan_half_inv"
            | "square"
            | "inv"
            | "relu"
            | "hypot"
            | "floor"
            | "ceil"
            | "transpose"
    ) || matches!(
        name,
        VEC_LIKE_KERNEL
            | SCATTER_KERNEL
            | QR_THIN_Q_KERNEL
            | QR_THIN_R_KERNEL
            | MATRIX_INVERSE_KERNEL
    ) || is_ode_kernel(name)
        || DensityKernel::from_name(name).is_some()
        || LinalgKernel::from_name(name).is_some()
        || name
            .strip_suffix("_rng")
            .and_then(DistFamily::from_name)
            .is_some()
}

/// Lowers the named model (or the last `model` in `file` when `entry_model` is `None`)
/// into an immutable [`Model`], resolving any same-file or imported submodels hygienically.
///
/// # Errors
/// Returns [`LowerError`] if any name, module, dimension, distribution, or submodel
/// invocation cannot be resolved.
pub fn lower_file(
    file: &SourceFile,
    registry: &ModuleRegistry,
    entry_model: Option<&str>,
) -> Result<Model, LowerError> {
    let mut seen_models = BTreeSet::new();
    for m in &file.models {
        if !seen_models.insert(m.name.as_str()) {
            return Err(LowerError {
                span: m.span,
                message: format!("duplicate model definition `{}`", m.name),
            });
        }
    }

    let target = match entry_model {
        Some(name) => file
            .models
            .iter()
            .find(|m| m.name == name)
            .ok_or_else(|| LowerError {
                span: file.span,
                message: format!("model `{name}` not found in source file"),
            })?,
        None => file.models.last().ok_or_else(|| LowerError {
            span: file.span,
            message: "source file contains no `model` definitions".into(),
        })?,
    };

    let mut lowerer = Lowerer::new(file, registry)?;
    lowerer.lower_root_model(target)
}

#[derive(Debug, Clone)]
enum MissingMask {
    Var(VarId),
    Expr(ExprId),
    Gather {
        base: Box<Self>,
        dim: DimId,
        axis: usize,
        index: ExprId,
    },
    Or(Box<Self>, Box<Self>),
}

#[derive(Debug, Clone)]
enum Binding {
    Var(VarId),
    Expr {
        id: ExprId,
        missing_mask: Option<MissingMask>,
    },
    PlateIndex(DimId),
    Submodel {
        ret: ExprId,
        members: BTreeMap<String, VarId>,
        missing_mask: Option<MissingMask>,
    },
}

#[derive(Debug, Clone)]
struct Scope {
    prefix: String,
    dims: BTreeMap<String, DimId>,
    /// Unified lexical bindings (variables, inline expressions, submodel instances, and
    /// active plate/scan indices) so inner bindings always shadow outer ones and fresh
    /// callee scopes never inherit caller plate variable names or sibling submodel paths.
    vars: BTreeMap<String, Binding>,
    /// Data/deterministic variables annotated with (or aliased from) `| mi(mask)` mapped
    /// to their boolean mask expression tree.
    missing_masks: BTreeMap<VarId, MissingMask>,
    /// Ordered stack of enclosing plate `DimId`s
    active_plates: Vec<DimId>,
    /// Sequence dimensions of the enclosing `scan`s, outermost first (a subset of
    /// `active_plates`). A `*_rng` call draws anew at each step of these scans only.
    active_scans: Vec<DimId>,
}

impl Scope {
    fn new(prefix: String) -> Self {
        Self {
            prefix,
            dims: BTreeMap::new(),
            vars: BTreeMap::new(),
            missing_masks: BTreeMap::new(),
            active_plates: Vec::new(),
            active_scans: Vec::new(),
        }
    }

    fn qualify(&self, name: &str) -> String {
        if self.prefix.is_empty() {
            name.to_owned()
        } else {
            format!("{}{name}", self.prefix)
        }
    }
}

#[derive(Debug, Clone)]
struct LoweredExpr {
    id: ExprId,
    ty: Ty,
    linop: Option<LinOp>,
    missing_mask: Option<MissingMask>,
}

struct Lowerer<'a> {
    root_file: &'a SourceFile,
    current_file: &'a SourceFile,
    registry: &'a ModuleRegistry,
    /// Map from local/imported alias -> parsed module file
    imported_modules: BTreeMap<String, &'a SourceFile>,
    /// Active `fn` / `dist` inline stack for cycle detection.
    active_fns: Vec<String>,
    /// Active root/submodel stack for recursive submodel cycle detection.
    active_models: Vec<String>,
    model: Model,
    expr_info: Vec<LoweredExpr>,
}

impl<'a> Lowerer<'a> {
    fn new(root_file: &'a SourceFile, registry: &'a ModuleRegistry) -> Result<Self, LowerError> {
        let mut imported_modules = BTreeMap::new();
        for imp in &root_file.imports {
            let full_path = imp.path.joined();
            let target_file = registry.get(&full_path).ok_or_else(|| LowerError {
                span: imp.span,
                message: format!("imported module `{full_path}` not found in registry"),
            })?;
            let alias = imp
                .alias
                .clone()
                .or_else(|| imp.path.segments.last().cloned())
                .unwrap_or_else(|| full_path.clone());
            imported_modules.insert(alias, target_file);
            imported_modules.insert(full_path, target_file);
        }

        let module_name = root_file
            .module
            .as_ref()
            .map(crate::ast::ModulePath::joined);
        Ok(Self {
            root_file,
            current_file: root_file,
            registry,
            imported_modules,
            active_fns: Vec::new(),
            active_models: Vec::new(),
            model: Model::new("", module_name, root_file.span),
            expr_info: Vec::new(),
        })
    }

    fn push_expr(
        &mut self,
        kind: ExprKind,
        ty: Ty,
        linop: Option<LinOp>,
        span: SourceSpan,
    ) -> LoweredExpr {
        let id = self.model.exprs.push(kind, span);
        let info = LoweredExpr {
            id,
            ty,
            linop,
            missing_mask: None,
        };
        self.expr_info.push(info.clone());
        info
    }

    fn validate_unique_model_header(def: &ModelDef, kind: &str) -> Result<(), LowerError> {
        let mut seen_dims = BTreeSet::new();
        for d in &def.dims {
            if !seen_dims.insert(d.name.as_str()) {
                return Err(LowerError {
                    span: d.span,
                    message: format!("duplicate dimension `{}` in {kind} `{}`", d.name, def.name),
                });
            }
        }
        let mut seen_params = BTreeSet::new();
        for p in &def.params {
            if seen_dims.contains(p.name.as_str()) {
                return Err(LowerError {
                    span: p.span,
                    message: format!(
                        "parameter `{}` conflicts with dimension `{}` in {kind} `{}`",
                        p.name, p.name, def.name
                    ),
                });
            }
            if !seen_params.insert(p.name.as_str()) {
                return Err(LowerError {
                    span: p.span,
                    message: format!("duplicate parameter `{}` in {kind} `{}`", p.name, def.name),
                });
            }
        }
        Ok(())
    }

    fn validate_unique_fn_header(fn_def: &FnDef) -> Result<(), LowerError> {
        let mut seen = BTreeSet::new();
        for p in &fn_def.params {
            if !seen.insert(p.name.as_str()) {
                return Err(LowerError {
                    span: p.span,
                    message: format!("duplicate parameter `{}` in `fn {}`", p.name, fn_def.name),
                });
            }
        }
        Ok(())
    }

    fn validate_unique_dist_header(dist_def: &DistDef) -> Result<(), LowerError> {
        let mut seen = BTreeSet::new();
        seen.insert(dist_def.value_var.as_str());
        for p in &dist_def.params {
            if p.name == dist_def.value_var {
                return Err(LowerError {
                    span: p.span,
                    message: format!(
                        "duplicate binder `{}` in `dist {}`: parameter conflicts with observed value `|{}`|",
                        p.name, dist_def.name, dist_def.value_var
                    ),
                });
            }
            if !seen.insert(p.name.as_str()) {
                return Err(LowerError {
                    span: p.span,
                    message: format!(
                        "duplicate parameter `{}` in `dist {}`",
                        p.name, dist_def.name
                    ),
                });
            }
        }
        Ok(())
    }

    fn lower_root_model(&mut self, def: &ModelDef) -> Result<Model, LowerError> {
        Self::validate_unique_model_header(def, "model")?;
        for fn_def in &self.root_file.functions {
            Self::validate_unique_fn_header(fn_def)?;
        }
        for dist_def in &self.root_file.dists {
            Self::validate_unique_dist_header(dist_def)?;
        }
        self.model.name.clone_from(&def.name);
        self.model.span = def.span;

        let mut scope = Scope::new(String::new());

        // Pass 1: register all dimension names (defaulting Nested temporarily to Set until data vars exist)
        let mut deferred_nested: Vec<(DimId, String, String, SourceSpan)> = Vec::new();
        for d in &def.dims {
            let size = match d.static_size {
                Some(n) => Size::Static(n),
                None => Size::Dynamic(d.name.clone()),
            };
            let kind = match &d.kind {
                DimParamKind::Seq => DimKind::Seq,
                DimParamKind::Set | DimParamKind::Nested { .. } => DimKind::Set,
            };
            let dim_id = self.model.add_dim(&d.name, size, kind, d.span);
            scope.dims.insert(d.name.clone(), dim_id);
            if let DimParamKind::Nested { parent, map_var } = &d.kind {
                deferred_nested.push((dim_id, parent.clone(), map_var.clone(), d.span));
            }
        }

        // Pass 2: register data parameters
        let mut deferred_missing: Vec<(VarId, String, SourceSpan)> = Vec::new();
        for param in &def.params {
            let ty = self.lower_type_expr(&param.ty, Stage::Data, &scope)?;
            let var_id = self
                .model
                .add_var(&param.name, VarKind::Data, ty, None, param.span);
            scope.vars.insert(param.name.clone(), Binding::Var(var_id));
            if let Some(mask_name) = &param.missing_mask {
                deferred_missing.push((var_id, mask_name.clone(), param.span));
            }
        }

        // Resolve deferred `| mi(mask)` parameter annotations now that all data vars exist
        for (data_var, mask_name, span) in deferred_missing {
            let mask_var = match scope.vars.get(&mask_name) {
                Some(Binding::Var(vid)) => *vid,
                _ => {
                    return Err(LowerError {
                        span,
                        message: format!(
                            "unknown missingness indicator parameter `{mask_name}` in `mi({mask_name})`"
                        ),
                    });
                }
            };
            scope
                .missing_masks
                .insert(data_var, MissingMask::Var(mask_var));
        }

        // Resolve deferred Nested dim kinds now that both parent dims and map vars exist
        for (dim_id, parent_name, map_var_name, span) in deferred_nested {
            let parent = *scope.dims.get(&parent_name).ok_or_else(|| LowerError {
                span,
                message: format!("unknown parent dimension `{parent_name}` in nested dim"),
            })?;
            let map_var = match scope.vars.get(&map_var_name) {
                Some(Binding::Var(vid)) => *vid,
                _ => {
                    return Err(LowerError {
                        span,
                        message: format!(
                            "unknown index map parameter `{map_var_name}` in nested dim"
                        ),
                    });
                }
            };
            if let Some(dim) = self.model.dims.get_mut(dim_id.0 as usize) {
                dim.kind = DimKind::Nested {
                    parent,
                    map: IndexMap {
                        domain: dim_id,
                        codomain: parent,
                        var: map_var,
                    },
                };
            }
        }

        let root_key = Self::model_key(self.root_file, &def.name);
        self.active_models.push(root_key);
        let result = self.lower_stmts(&def.body, &mut scope);
        self.active_models.pop();
        let _ = result?;
        Ok(self.model.clone())
    }

    fn lower_stmts(
        &mut self,
        stmts: &[Stmt],
        scope: &mut Scope,
    ) -> Result<Option<LoweredExpr>, LowerError> {
        let mut returned = None;
        for stmt in stmts {
            match stmt {
                Stmt::Sample {
                    target,
                    ty,
                    dist,
                    modifiers,
                    span,
                } => {
                    self.lower_sample(target, ty.as_ref(), dist, modifiers, *span, scope)?;
                }
                Stmt::Observe {
                    value,
                    dist,
                    modifiers,
                    span,
                } => {
                    self.lower_observe(value, dist, modifiers, *span, scope)?;
                }
                Stmt::Bind {
                    name,
                    ty,
                    value,
                    is_local,
                    span,
                } => {
                    self.lower_bind(name, ty.as_ref(), value, *is_local, *span, scope)?;
                }
                Stmt::Plate {
                    var,
                    dim,
                    body,
                    span,
                } => {
                    if let Some(sub_ret) = self.lower_plate(var, dim, body, *span, scope)? {
                        returned = Some(sub_ret);
                    }
                }
                Stmt::Emit { name, value, span } => {
                    let val = self.lower_expr(value, scope)?;
                    let mut emit_ty = val.ty.clone();
                    emit_ty.stage = Stage::Draw;
                    let qualified = scope.qualify(name);
                    self.model.add_emit(qualified, val.id, emit_ty, *span);
                }
                Stmt::Return { value, .. } => {
                    let val = self.lower_expr(value, scope)?;
                    returned = Some(val);
                }
                Stmt::Potential {
                    scope: var_names,
                    expr,
                    span,
                } => {
                    let mut scope_ids = Vec::with_capacity(var_names.len());
                    for vn in var_names {
                        match scope.vars.get(vn) {
                            Some(Binding::Var(vid)) => scope_ids.push(*vid),
                            _ => {
                                return Err(LowerError {
                                    span: *span,
                                    message: format!("unknown variable `{vn}` in potential scope"),
                                });
                            }
                        }
                    }
                    let lowered = self.lower_expr(expr, scope)?;
                    self.model.add_factor(
                        scope.active_plates.clone(),
                        FactorKind::Potential {
                            expr: lowered.id,
                            scope: scope_ids,
                            role: PotentialRole::Raw,
                        },
                        *span,
                    );
                }
            }
        }
        Ok(returned)
    }

    fn lower_plate(
        &mut self,
        var: &str,
        dim: &str,
        body: &[Stmt],
        span: SourceSpan,
        scope: &mut Scope,
    ) -> Result<Option<LoweredExpr>, LowerError> {
        let dim_id = *scope.dims.get(dim).ok_or_else(|| LowerError {
            span,
            message: format!("unknown dimension `{dim}` in plate"),
        })?;
        if scope.active_plates.contains(&dim_id) {
            return Err(LowerError {
                span,
                message: format!(
                    "nested `plate {var} in {dim}` cannot reuse already-active dimension `{dim}` \
                     (plate indices are keyed by DimId; declare a distinct dimension such as `{dim}2: set` in the model header, or vectorize)"
                ),
            });
        }
        let prev_vars: BTreeMap<String, Binding> = scope.vars.clone();
        scope
            .vars
            .insert(var.to_owned(), Binding::PlateIndex(dim_id));
        scope.active_plates.push(dim_id);
        let sub_ret = self.lower_stmts(body, scope)?;
        scope.active_plates.pop();
        // Keep `Var` declarations (e.g., plated `alpha[g] ~ ...`) visible outside the
        // plate for downstream `observe`/`emit`, while scoping plate-local `Expr`
        // aliases and `PlateIndex` bindings to the plate body so their `PlateIndex`
        // never escapes.
        scope
            .vars
            .retain(|k, v| matches!(v, Binding::Var(_)) || prev_vars.contains_key(k));
        for (k, v) in prev_vars {
            if !matches!(scope.vars.get(&k), Some(Binding::Var(_))) {
                scope.vars.insert(k, v);
            }
        }
        if let Some(ref ret) = sub_ret
            && self.expr_has_free_plate_index(ret.id, dim_id)
        {
            let ret_span = self.model.exprs.get(ret.id).map_or(span, |n| n.span);
            return Err(LowerError {
                span: ret_span,
                message: format!(
                    "`return` inside `plate {var} in {dim}` cannot escape plate index `{var}` \
                     (dimension `{dim}`) beyond its enclosing plate"
                ),
            });
        }
        Ok(sub_ret)
    }

    fn expr_has_free_plate_index(&self, expr_id: ExprId, target: DimId) -> bool {
        let Some(node) = self.model.exprs.get(expr_id) else {
            return false;
        };
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::PlateIndex(d),
                ..
            } => *d == target,
            ExprKind::Atom { .. } => false,
            ExprKind::Map { args, .. } => args
                .iter()
                .any(|&a| self.expr_has_free_plate_index(a, target)),
            ExprKind::Call { kernel, args } => {
                args.iter()
                    .any(|&a| self.expr_has_free_plate_index(a, target))
                    || parse_user_ode_kernel(&kernel.0).is_some_and(|(_, ode_id)| {
                        self.model
                            .user_odes
                            .get(ode_id as usize)
                            .is_some_and(|ode| self.expr_has_free_plate_index(ode.rhs, target))
                    })
                    || parse_user_algebra_kernel(&kernel.0).is_some_and(|alg_id| {
                        self.model
                            .user_algebras
                            .get(alg_id as usize)
                            .is_some_and(|alg| self.expr_has_free_plate_index(alg.residual, target))
                    })
            }
            ExprKind::Reduce { arg, .. } => self.expr_has_free_plate_index(*arg, target),
            ExprKind::Gather { source, index, .. } => {
                self.expr_has_free_plate_index(*source, target)
                    || self.expr_has_free_plate_index(*index, target)
            }
            ExprKind::Contract { inputs, .. } => inputs
                .iter()
                .any(|(e, _)| self.expr_has_free_plate_index(*e, target)),
            ExprKind::LinOp(op) => self.linop_has_free_plate_index(op, target),
            ExprKind::Scan {
                seq_dim,
                init,
                body,
                ..
            } => {
                self.expr_has_free_plate_index(*init, target)
                    || (*seq_dim != target && self.expr_has_free_plate_index(*body, target))
            }
        }
    }

    fn linop_has_free_plate_index(&self, op: &LinOp, target: DimId) -> bool {
        match op {
            LinOp::BlockDiag { dim, block } => {
                *dim != target && self.linop_has_free_plate_index(block, target)
            }
            LinOp::Kron(a, b) => {
                self.linop_has_free_plate_index(a, target)
                    || self.linop_has_free_plate_index(b, target)
            }
            LinOp::Sum(ops) => ops
                .iter()
                .any(|o| self.linop_has_free_plate_index(o, target)),
            LinOp::Scale { scalar, op } => {
                self.expr_has_free_plate_index(*scalar, target)
                    || self.linop_has_free_plate_index(op, target)
            }
            LinOp::Congruence { design, inner } => {
                self.expr_has_free_plate_index(*design, target)
                    || inner
                        .as_deref()
                        .is_some_and(|m| self.linop_has_free_plate_index(m, target))
            }
            _ => {
                let mut child_exprs = Vec::new();
                op.collect_exprs(&mut child_exprs);
                child_exprs
                    .into_iter()
                    .any(|e| self.expr_has_free_plate_index(e, target))
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn lower_sample(
        &mut self,
        target: &crate::ast::LValue,
        ty_ann: Option<&TypeExpr>,
        dist: &DistCall,
        modifiers: &[DistModifierAst],
        span: SourceSpan,
        scope: &mut Scope,
    ) -> Result<(), LowerError> {
        let is_flat = dist.name == "flat";
        let builtin_family = if is_flat {
            None
        } else {
            DistFamily::from_name(&dist.name)
        };
        let custom_dist = if !is_flat && builtin_family.is_none() {
            self.resolve_dist(&dist.name)
        } else {
            None
        };
        if !is_flat && builtin_family.is_none() && custom_dist.is_none() {
            return Err(LowerError {
                span: dist.span,
                message: format!("unknown distribution `{}`", dist.name),
            });
        }
        if is_flat {
            if !dist.args.is_empty() {
                return Err(LowerError {
                    span: dist.span,
                    message: "`flat()` takes 0 arguments".into(),
                });
            }
            if !modifiers.is_empty() {
                return Err(LowerError {
                    span,
                    message: "`flat()` does not support distribution modifiers".into(),
                });
            }
        }

        // Determine index dims from target[i, j]
        let mut indexed_dims = Vec::with_capacity(target.indices.len());
        for idx_expr in &target.indices {
            if let AstExprKind::Ident(idx_name) = &idx_expr.kind
                && let Some(&Binding::PlateIndex(dim_id)) = scope.vars.get(idx_name)
            {
                indexed_dims.push(dim_id);
                continue;
            }
            return Err(LowerError {
                span: idx_expr.span,
                message: "sample target index must be an active plate variable".into(),
            });
        }

        // Build declared variable Ty: indexed plate dims + explicit type dims
        let (dtype, support, extra_dims) = if let Some(t) = ty_ann {
            let lowered_ty = self.lower_type_expr(t, Stage::Param, scope)?;
            (lowered_ty.dtype, lowered_ty.support, lowered_ty.dims)
        } else {
            (Dtype::Real, Support::Real, Vec::new())
        };

        let mut full_dims = indexed_dims.clone();
        full_dims.extend_from_slice(&extra_dims);

        let var_ty = Ty {
            dtype,
            dims: full_dims.clone(),
            support,
            stage: Stage::Param,
        };

        // Declare variable BEFORE lowering dist.args so self-referential lag indexing
        // like `z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))`
        // resolves `z` cleanly!
        let qualified_name = scope.qualify(&target.name);
        let var_id = self.model.add_var(
            qualified_name,
            VarKind::Param,
            var_ty.clone(),
            None,
            target.span,
        );
        scope.vars.insert(target.name.clone(), Binding::Var(var_id));

        if is_flat {
            let zero_expr = self.push_expr(
                ExprKind::Atom {
                    atom: Atom::Const(Literal::Real(0.0)),
                    dims: Vec::new(),
                },
                Ty::scalar_real(Stage::Static),
                None,
                dist.span,
            );
            self.model.add_factor(
                scope.active_plates.clone(),
                FactorKind::Potential {
                    expr: zero_expr.id,
                    scope: vec![var_id],
                    role: PotentialRole::FlatPrior { target: var_id },
                },
                span,
            );
            return Ok(());
        }

        // Build value expression and factor plates.
        // If `target` is unindexed over extra non-event dims (e.g. `w1: real[In, H] ~ normal(0, 1)`),
        // implicitly lift the remaining non-event dims into factor plates so the factor is cleanly plated.
        let mut plates = scope.active_plates.clone();
        let mut value_expr = self.push_expr(
            ExprKind::Atom {
                atom: Atom::Ref(var_id),
                dims: Vec::new(),
            },
            var_ty,
            None,
            target.span,
        );

        // Gather along explicit target plate indices
        for &d in &indexed_dims {
            let p_idx = self.push_expr(
                ExprKind::Atom {
                    atom: Atom::PlateIndex(d),
                    dims: Vec::new(),
                },
                Ty {
                    dtype: Dtype::Index(d),
                    dims: Vec::new(),
                    support: Support::Real,
                    stage: Stage::Static,
                },
                None,
                target.span,
            );
            value_expr = self.gather_expr(&value_expr, d, 0, &p_idx, target.span);
        }

        // Pre-lower builtin distribution arguments (implicit plates are never in `scope`) so
        // 2D Kronecker `mv_normal(m, kron(K1, K2))` can detect its rank-4 covariance LinOp and
        // preserve event rank 2 instead of lifting the leading grid dimension into a plate.
        let lowered_builtin_args = if builtin_family.is_some() {
            let mut lowered = Vec::with_capacity(dist.args.len());
            for arg in &dist.args {
                lowered.push(self.lower_expr(arg, scope)?);
            }
            Some(lowered)
        } else {
            None
        };

        // Lift any remaining non-event extra_dims into implicit plates (e.g. `w1: real[In, H] ~ normal(0, 1)`).
        // For custom `dist` definitions that index, reduce, or contract their value binder
        // (directly or via helper `fn`s, such as Spatial ICAR `phi: real[Region] ~ icar_prior(tau, node1, node2)`),
        // pass the full unlifted tensor value instead of gathering it down to a scalar.
        // Elementwise custom `dist`s keep `event_rank = 0` so `ordered[K]`/`simplex[K]` still lift cleanly.
        let event_rank = if let Some(family) = builtin_family {
            let is_2d_kron_mv_normal = matches!(
                family,
                DistFamily::MvNormal | DistFamily::MvNormalChol | DistFamily::MvNormalPrec
            ) && value_expr.ty.dims.len() == 2
                && lowered_builtin_args
                    .as_ref()
                    .and_then(|a| a.get(1))
                    .is_some_and(|cov| cov.ty.dims.len() == 4);
            if is_2d_kron_mv_normal {
                2
            } else {
                family.event_rank()
            }
        } else if let Some((_, dist_def, dist_file)) = custom_dist {
            if self.dist_uses_tensor_value(dist_def, dist_file) {
                value_expr.ty.dims.len()
            } else {
                0
            }
        } else {
            0
        };
        let extra_plate_count = value_expr.ty.dims.len().saturating_sub(event_rank);
        let implicit_plate_dims: Vec<DimId> = value_expr.ty.dims[..extra_plate_count].to_vec();
        for d in implicit_plate_dims {
            if plates.contains(&d) {
                let dim_name = self.model.dim(d).map_or("?", |dim| dim.name.as_str());
                let hint = match self.model.var(var_id).map(|v| &v.ty.support) {
                    Some(Support::CholCorr(_)) => {
                        "use a matrix-valued Cholesky correlation prior such as `lkj_corr_chol(eta)`"
                            .to_owned()
                    }
                    Some(Support::CholCov(_, _)) => {
                        "use `flat()` with a `potential(...)` or a matrix-valued distribution instead of scalar implicit plate lifting"
                            .to_owned()
                    }
                    Some(Support::Spd(_)) => {
                        "use a matrix-valued SPD distribution instead of scalar implicit plate lifting"
                            .to_owned()
                    }
                    _ => format!(
                        "declare a distinct dimension such as `{dim_name}2: set`, or use a matrix-valued distribution"
                    ),
                };
                return Err(LowerError {
                    span,
                    message: format!(
                        "implicit plate lifting for `{}` cannot reuse already-active dimension `{dim_name}` \
                         (plate indices are keyed by DimId; {hint})",
                        target.name
                    ),
                });
            }
            plates.push(d);
            let p_idx = self.push_expr(
                ExprKind::Atom {
                    atom: Atom::PlateIndex(d),
                    dims: Vec::new(),
                },
                Ty {
                    dtype: Dtype::Index(d),
                    dims: Vec::new(),
                    support: Support::Real,
                    stage: Stage::Static,
                },
                None,
                target.span,
            );
            value_expr = self.gather_expr(&value_expr, d, 0, &p_idx, target.span);
        }

        if let Some((dist_key, dist_def, dist_file)) = custom_dist {
            self.inline_dist_factor(
                dist_key,
                dist_def,
                dist_file,
                &value_expr,
                &dist.args,
                modifiers,
                plates,
                PotentialRole::Prior {
                    target: var_id,
                    value: value_expr.id,
                },
                span,
                scope,
            )?;
            return Ok(());
        }

        let family = builtin_family.expect("checked above");
        let arg_ids: Vec<ExprId> = lowered_builtin_args
            .expect("pre-lowered above")
            .into_iter()
            .map(|e| e.id)
            .collect();

        let lowered_mod = self.lower_dist_modifiers(modifiers, None, scope)?;
        self.model.add_factor_with_modifier(
            plates,
            FactorKind::Dist {
                family,
                value: value_expr.id,
                args: arg_ids,
                role: FactorRole::Latent,
            },
            lowered_mod,
            span,
        );
        Ok(())
    }

    fn lower_observe(
        &mut self,
        value: &Expr,
        dist: &DistCall,
        modifiers: &[DistModifierAst],
        span: SourceSpan,
        scope: &Scope,
    ) -> Result<(), LowerError> {
        if let Some(family) = DistFamily::from_name(&dist.name) {
            let val = self.lower_expr(value, scope)?;
            let mut arg_ids = Vec::with_capacity(dist.args.len());
            for arg in &dist.args {
                arg_ids.push(self.lower_expr(arg, scope)?.id);
            }
            let auto_mi = if modifiers
                .iter()
                .any(|m| matches!(m, DistModifierAst::Mi { .. }))
            {
                None
            } else {
                self.synthesize_missing_modifier(&val, span)
            };
            let lowered_mod = self.lower_dist_modifiers(modifiers, auto_mi, scope)?;
            self.model.add_factor_with_modifier(
                scope.active_plates.clone(),
                FactorKind::Dist {
                    family,
                    value: val.id,
                    args: arg_ids,
                    role: FactorRole::Observed,
                },
                lowered_mod,
                span,
            );
            return Ok(());
        }

        if let Some((dist_key, dist_def, dist_file)) = self.resolve_dist(&dist.name) {
            let val = self.lower_expr(value, scope)?;
            self.inline_dist_factor(
                dist_key,
                dist_def,
                dist_file,
                &val,
                &dist.args,
                modifiers,
                scope.active_plates.clone(),
                PotentialRole::Observed {
                    is_missing: None,
                    value: Some(val.id),
                },
                span,
                scope,
            )?;
            return Ok(());
        }

        Err(LowerError {
            span: dist.span,
            message: format!("unknown distribution `{}`", dist.name),
        })
    }

    fn lower_dist_modifiers(
        &mut self,
        modifiers: &[DistModifierAst],
        extra: Option<DistModifier>,
        scope: &Scope,
    ) -> Result<Option<DistModifier>, LowerError> {
        let mut ordered: Vec<&DistModifierAst> = modifiers.iter().collect();
        // Lower modifiers in canonical kind order (`Mi`, `Trunc`, `Cens`, `Weight`) so
        // equivalent chains like `| cens | weight` and `| weight | cens` allocate identical
        // `ExprId`s and produce identical `Model::content_hash()` digests.
        ordered.sort_by_key(|m| match m {
            DistModifierAst::Mi { .. } => 0u8,
            DistModifierAst::Trunc { .. } => 1,
            DistModifierAst::Cens { .. } => 2,
            DistModifierAst::Weight(_) => 3,
        });
        let mut lowered = Vec::with_capacity(ordered.len() + usize::from(extra.is_some()));
        if let Some(m) = extra {
            lowered.push(m);
        }
        for m in ordered {
            lowered.push(self.lower_dist_modifier(m, scope)?);
        }
        Ok(DistModifier::from_vec(lowered))
    }

    fn lower_dist_modifier(
        &mut self,
        modifier: &DistModifierAst,
        scope: &Scope,
    ) -> Result<DistModifier, LowerError> {
        match modifier {
            DistModifierAst::Trunc { lo, hi } => {
                let lo_id = match lo {
                    Some(e) => Some(self.lower_expr(e, scope)?.id),
                    None => None,
                };
                let hi_id = match hi {
                    Some(e) => Some(self.lower_expr(e, scope)?.id),
                    None => None,
                };
                Ok(DistModifier::Trunc(Bounds {
                    lo: lo_id,
                    hi: hi_id,
                }))
            }
            DistModifierAst::Cens { lo, hi } => {
                let lo_id = match lo {
                    Some(e) => Some(self.lower_expr(e, scope)?.id),
                    None => None,
                };
                let hi_id = match hi {
                    Some(e) => Some(self.lower_expr(e, scope)?.id),
                    None => None,
                };
                Ok(DistModifier::Cens(Bounds {
                    lo: lo_id,
                    hi: hi_id,
                }))
            }
            DistModifierAst::Mi { is_missing } => {
                let m = self.lower_expr(is_missing, scope)?;
                Ok(DistModifier::Mi { is_missing: m.id })
            }
            DistModifierAst::Weight(w) => {
                let we = self.lower_expr(w, scope)?;
                Ok(DistModifier::Weight(we.id))
            }
        }
    }

    fn materialize_missing_mask(
        &mut self,
        mask: &MissingMask,
        span: SourceSpan,
    ) -> Option<LoweredExpr> {
        match mask {
            MissingMask::Expr(eid) => Some(self.expr_info[eid.0 as usize].clone()),
            MissingMask::Var(mask_vid) => {
                let mask_ty = self.model.var(*mask_vid)?.ty.clone();
                Some(self.push_expr(
                    ExprKind::Atom {
                        atom: Atom::Ref(*mask_vid),
                        dims: Vec::new(),
                    },
                    mask_ty,
                    None,
                    span,
                ))
            }
            MissingMask::Gather {
                base,
                dim,
                axis,
                index,
            } => {
                if let MissingMask::Or(lhs, rhs) = base.as_ref() {
                    let lg = MissingMask::Gather {
                        base: lhs.clone(),
                        dim: *dim,
                        axis: *axis,
                        index: *index,
                    };
                    let rg = MissingMask::Gather {
                        base: rhs.clone(),
                        dim: *dim,
                        axis: *axis,
                        index: *index,
                    };
                    return self.materialize_missing_mask(
                        &MissingMask::Or(Box::new(lg), Box::new(rg)),
                        span,
                    );
                }
                let src = self.materialize_missing_mask(base, span)?;
                if src.ty.dims.iter().filter(|&&d| d == *dim).count() > *axis {
                    let idx_info = self.expr_info[index.0 as usize].clone();
                    Some(self.gather_expr(&src, *dim, *axis, &idx_info, span))
                } else {
                    Some(src)
                }
            }
            MissingMask::Or(lhs, rhs) => {
                let l = self.materialize_missing_mask(lhs, span)?;
                let r = self.materialize_missing_mask(rhs, span)?;
                let dims = if l.ty.dims.is_empty() {
                    r.ty.dims.clone()
                } else {
                    l.ty.dims.clone()
                };
                let ty = Ty {
                    dtype: Dtype::Bool,
                    dims,
                    support: Support::Real,
                    stage: l.ty.stage.join(r.ty.stage),
                };
                Some(self.push_expr(
                    ExprKind::Map {
                        op: MapOp::Or,
                        args: vec![l.id, r.id],
                    },
                    ty,
                    None,
                    span,
                ))
            }
        }
    }

    /// Automatically attaches `DistModifier::Mi` to an `observe` statement when the observed
    /// expression carries a `| mi(mask)` binding from the model or submodel parameter list.
    fn synthesize_missing_modifier(
        &mut self,
        val: &LoweredExpr,
        span: SourceSpan,
    ) -> Option<DistModifier> {
        let mask = val.missing_mask.as_ref()?;
        let materialized = self.materialize_missing_mask(mask, span)?;
        Some(DistModifier::Mi {
            is_missing: materialized.id,
        })
    }

    fn lower_bind(
        &mut self,
        name: &str,
        ty_ann: Option<&TypeExpr>,
        value: &Expr,
        is_local: bool,
        span: SourceSpan,
        scope: &mut Scope,
    ) -> Result<(), LowerError> {
        // Check if RHS is a submodel call (same-file or imported).
        // Unqualified calls without dimension arguments to built-in functions/kernels
        // must never be shadowed by an enclosing or same-file model of the same name.
        if let AstExprKind::Call {
            callee,
            dim_args,
            args,
        } = &value.kind
            && !(callee.len() == 1 && dim_args.is_empty() && is_builtin_callable_name(&callee[0]))
            && let Some((sub_key, sub_def, sub_file)) = self.resolve_submodel(callee)
        {
            let (ret, members) = self.instantiate_submodel(
                name, sub_key, sub_def, sub_file, dim_args, args, span, scope,
            )?;
            scope.vars.insert(
                name.to_owned(),
                Binding::Submodel {
                    ret: ret.id,
                    members,
                    missing_mask: ret.missing_mask,
                },
            );
            return Ok(());
        }

        let lowered = self.lower_expr(value, scope)?;
        if !scope.active_plates.is_empty() {
            scope.vars.insert(
                name.to_owned(),
                Binding::Expr {
                    id: lowered.id,
                    missing_mask: lowered.missing_mask,
                },
            );
            return Ok(());
        }
        let var_ty = if let Some(t) = ty_ann {
            self.lower_type_expr(t, lowered.ty.stage, scope)?
        } else {
            lowered.ty.clone()
        };

        let qualified_name = scope.qualify(name);
        let var_id = self.model.add_var_with_internal(
            qualified_name,
            VarKind::Deterministic,
            var_ty,
            Some(lowered.id),
            is_local,
            span,
        );
        if let Some(mask) = lowered.missing_mask {
            scope.missing_masks.insert(var_id, mask);
        }
        scope.vars.insert(name.to_owned(), Binding::Var(var_id));
        Ok(())
    }

    fn model_key(file: &SourceFile, name: &str) -> String {
        let mod_key = file.module.as_ref().map_or_else(
            || format!("<file:{}>", file.span.file_id.0),
            crate::ast::ModulePath::joined,
        );
        format!("model:{mod_key}::{name}")
    }

    fn resolve_submodel(
        &self,
        callee: &[String],
    ) -> Option<(String, &'a ModelDef, &'a SourceFile)> {
        match callee {
            [name] => {
                if let Some(m) = self.current_file.models.iter().find(|m| m.name == *name) {
                    return Some((
                        Self::model_key(self.current_file, &m.name),
                        m,
                        self.current_file,
                    ));
                }
                if let Some(m) = self.root_file.models.iter().find(|m| m.name == *name) {
                    return Some((Self::model_key(self.root_file, &m.name), m, self.root_file));
                }
                None
            }
            [prefix @ .., name] => {
                let mod_key = prefix.join(".");
                let file = self
                    .imported_modules
                    .get(&mod_key)
                    .copied()
                    .or_else(|| self.registry.get(&mod_key))?;
                let m = file.models.iter().find(|m| m.name == *name)?;
                Some((Self::model_key(file, &m.name), m, file))
            }
            [] => None,
        }
    }

    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    fn instantiate_submodel(
        &mut self,
        binding_name: &str,
        sub_key: String,
        sub_def: &'a ModelDef,
        sub_file: &'a SourceFile,
        dim_args: &[String],
        val_args: &[Expr],
        span: SourceSpan,
        caller_scope: &Scope,
    ) -> Result<(LoweredExpr, BTreeMap<String, VarId>), LowerError> {
        Self::validate_unique_model_header(sub_def, "submodel")?;
        if self.active_models.contains(&sub_key) {
            return Err(LowerError {
                span,
                message: format!(
                    "recursive submodel call cycle detected involving `{}`",
                    sub_def.name
                ),
            });
        }
        if dim_args.len() != sub_def.dims.len() {
            return Err(LowerError {
                span,
                message: format!(
                    "submodel `{}` expects {} dimension arg(s), got {}",
                    sub_def.name,
                    sub_def.dims.len(),
                    dim_args.len()
                ),
            });
        }
        if val_args.len() != sub_def.params.len() {
            return Err(LowerError {
                span,
                message: format!(
                    "submodel `{}` expects {} value arg(s), got {}",
                    sub_def.name,
                    sub_def.params.len(),
                    val_args.len()
                ),
            });
        }

        let mut sub_scope = Scope::new(format!("{}{binding_name}.", caller_scope.prefix));
        // Preserve active plate DimIds for factor plate inheritance and duplicate-DimId
        // rejection, while keeping lexical `vars` empty so caller plate index names never
        // capture submodel parameters or local bindings.
        sub_scope
            .active_plates
            .clone_from(&caller_scope.active_plates);

        for (dim_param, caller_dim_name) in sub_def.dims.iter().zip(dim_args) {
            let dim_id = *caller_scope
                .dims
                .get(caller_dim_name)
                .ok_or_else(|| LowerError {
                    span,
                    message: format!("unknown dimension argument `{caller_dim_name}`"),
                })?;
            sub_scope.dims.insert(dim_param.name.clone(), dim_id);
        }

        let mut deferred_sub_missing: Vec<(String, String, SourceSpan)> = Vec::new();
        for (param_decl, arg_expr) in sub_def.params.iter().zip(val_args) {
            let lowered_arg = self.lower_expr(arg_expr, caller_scope)?;
            sub_scope.vars.insert(
                param_decl.name.clone(),
                Binding::Expr {
                    id: lowered_arg.id,
                    missing_mask: lowered_arg.missing_mask,
                },
            );
            if let Some(mask_name) = &param_decl.missing_mask {
                deferred_sub_missing.push((
                    param_decl.name.clone(),
                    mask_name.clone(),
                    param_decl.span,
                ));
            }
        }
        for (param_name, mask_name, param_span) in deferred_sub_missing {
            let sub_mask = match sub_scope.vars.get(&mask_name) {
                Some(&Binding::Var(vid)) => MissingMask::Var(vid),
                Some(&Binding::Expr { id: eid, .. } | &Binding::Submodel { ret: eid, .. }) => {
                    MissingMask::Expr(eid)
                }
                _ => {
                    return Err(LowerError {
                        span: param_span,
                        message: format!(
                            "unknown missingness indicator parameter `{mask_name}` in `mi({mask_name})`"
                        ),
                    });
                }
            };
            if let Some(Binding::Expr { missing_mask, .. }) = sub_scope.vars.get_mut(&param_name) {
                *missing_mask = Some(match missing_mask.take() {
                    Some(caller_mask) => MissingMask::Or(Box::new(caller_mask), Box::new(sub_mask)),
                    None => sub_mask,
                });
            }
        }

        self.active_models.push(sub_key);
        let prev_file = self.current_file;
        self.current_file = sub_file;
        let lowered_body = self.lower_stmts(&sub_def.body, &mut sub_scope);
        self.current_file = prev_file;
        self.active_models.pop();
        let returned = lowered_body?;
        let ret = returned.ok_or_else(|| LowerError {
            span,
            message: format!(
                "submodel `{}` used in binding `{binding_name}` does not contain a `return` statement",
                sub_def.name
            ),
        })?;

        let mut members = BTreeMap::new();
        for (member_name, binding) in &sub_scope.vars {
            match binding {
                Binding::Var(vid) => {
                    members.insert(member_name.clone(), *vid);
                }
                Binding::Submodel {
                    members: nested, ..
                } => {
                    for (sub_path, vid) in nested {
                        members.insert(format!("{member_name}.{sub_path}"), *vid);
                    }
                }
                Binding::Expr { .. } | Binding::PlateIndex(_) => {}
            }
        }
        Ok((ret, members))
    }

    #[allow(clippy::too_many_lines)]
    fn lower_type_expr(
        &mut self,
        ty: &TypeExpr,
        stage: Stage,
        scope: &Scope,
    ) -> Result<Ty, LowerError> {
        let mut dims = Vec::with_capacity(ty.dims.len() + 2);
        let (dtype, support, intrinsic_dims): (Dtype, Support, Vec<DimId>) = match &ty.support {
            SupportSpec::Real => (Dtype::Real, Support::Real, Vec::new()),
            SupportSpec::Int => (Dtype::Int, Support::Real, Vec::new()),
            SupportSpec::Bool => (Dtype::Bool, Support::Real, Vec::new()),
            SupportSpec::Positive => {
                let zero = self.push_expr(
                    ExprKind::Atom {
                        atom: Atom::Const(Literal::Real(0.0)),
                        dims: Vec::new(),
                    },
                    Ty::scalar_real(Stage::Static),
                    None,
                    ty.span,
                );
                (Dtype::Real, Support::Lower(zero.id), Vec::new())
            }
            SupportSpec::Unit => {
                let zero = self.push_expr(
                    ExprKind::Atom {
                        atom: Atom::Const(Literal::Real(0.0)),
                        dims: Vec::new(),
                    },
                    Ty::scalar_real(Stage::Static),
                    None,
                    ty.span,
                );
                let one = self.push_expr(
                    ExprKind::Atom {
                        atom: Atom::Const(Literal::Real(1.0)),
                        dims: Vec::new(),
                    },
                    Ty::scalar_real(Stage::Static),
                    None,
                    ty.span,
                );
                (Dtype::Real, Support::Interval(zero.id, one.id), Vec::new())
            }
            SupportSpec::Lower(e) => {
                let le = self.lower_expr(e, scope)?;
                (Dtype::Real, Support::Lower(le.id), Vec::new())
            }
            SupportSpec::Upper(e) => {
                let ue = self.lower_expr(e, scope)?;
                (Dtype::Real, Support::Upper(ue.id), Vec::new())
            }
            SupportSpec::Interval(lo, hi) => {
                let l = self.lower_expr(lo, scope)?;
                let h = self.lower_expr(hi, scope)?;
                (Dtype::Real, Support::Interval(l.id, h.id), Vec::new())
            }
            SupportSpec::Ordered(d) => {
                let did = lookup_dim(scope, d, ty.span)?;
                (Dtype::Real, Support::Ordered(did), vec![did])
            }
            SupportSpec::PositiveOrdered(d) => {
                let did = lookup_dim(scope, d, ty.span)?;
                (Dtype::Real, Support::PositiveOrdered(did), vec![did])
            }
            SupportSpec::Simplex(d) => {
                let did = lookup_dim(scope, d, ty.span)?;
                (Dtype::Real, Support::Simplex(did), vec![did])
            }
            SupportSpec::ZeroSum(d) => {
                let did = lookup_dim(scope, d, ty.span)?;
                (Dtype::Real, Support::ZeroSum(did), vec![did])
            }
            SupportSpec::CholCorr(d) => {
                let did = lookup_dim(scope, d, ty.span)?;
                (Dtype::Real, Support::CholCorr(did), vec![did, did])
            }
            SupportSpec::CholCov(r, c) => {
                let rid = lookup_dim(scope, r, ty.span)?;
                let cid = lookup_dim(scope, c, ty.span)?;
                (Dtype::Real, Support::CholCov(rid, cid), vec![rid, cid])
            }
            SupportSpec::Spd(d) => {
                let did = lookup_dim(scope, d, ty.span)?;
                (Dtype::Real, Support::Spd(did), vec![did, did])
            }
            SupportSpec::UnitVector(d) => {
                let did = lookup_dim(scope, d, ty.span)?;
                (Dtype::Real, Support::UnitVector(did), vec![did])
            }
            SupportSpec::Finite(d) => {
                let did = lookup_dim(scope, d, ty.span)?;
                (Dtype::Int, Support::Finite(did), Vec::new())
            }
            SupportSpec::Index(d) => {
                let did = lookup_dim(scope, d, ty.span)?;
                (Dtype::Index(did), Support::Real, Vec::new())
            }
        };

        for d_name in &ty.dims {
            dims.push(lookup_dim(scope, d_name, ty.span)?);
        }
        dims.extend(intrinsic_dims);

        Ok(Ty {
            dtype,
            dims,
            support,
            stage,
        })
    }

    #[allow(clippy::too_many_lines)]
    fn lower_expr(&mut self, expr: &Expr, scope: &Scope) -> Result<LoweredExpr, LowerError> {
        match &expr.kind {
            AstExprKind::Paren(inner) => self.lower_expr(inner, scope),
            AstExprKind::Float(v) => Ok(self.push_expr(
                ExprKind::Atom {
                    atom: Atom::Const(Literal::Real(*v)),
                    dims: Vec::new(),
                },
                Ty::scalar_real(Stage::Static),
                None,
                expr.span,
            )),
            AstExprKind::Int(v) => Ok(self.push_expr(
                ExprKind::Atom {
                    atom: Atom::Const(Literal::Int(*v)),
                    dims: Vec::new(),
                },
                Ty::scalar_int(Stage::Static),
                None,
                expr.span,
            )),
            AstExprKind::Bool(b) => Ok(self.push_expr(
                ExprKind::Atom {
                    atom: Atom::Const(Literal::Bool(*b)),
                    dims: Vec::new(),
                },
                Ty::scalar_bool(Stage::Static),
                None,
                expr.span,
            )),
            AstExprKind::Ident(name) => match scope.vars.get(name) {
                Some(&Binding::PlateIndex(dim_id)) => Ok(self.push_expr(
                    ExprKind::Atom {
                        atom: Atom::PlateIndex(dim_id),
                        dims: Vec::new(),
                    },
                    Ty {
                        dtype: Dtype::Index(dim_id),
                        dims: Vec::new(),
                        support: Support::Real,
                        stage: Stage::Static,
                    },
                    None,
                    expr.span,
                )),
                Some(Binding::Var(vid)) => {
                    let (ty, linop) = self.model.var(*vid).map_or_else(
                        || (Ty::scalar_real(Stage::Static), None),
                        |v| {
                            let lo = if v.kind == VarKind::Deterministic {
                                v.init
                                    .and_then(|eid| self.expr_info.get(eid.0 as usize))
                                    .and_then(|info| info.linop.clone())
                            } else {
                                None
                            };
                            (v.ty.clone(), lo)
                        },
                    );
                    let mut out = self.push_expr(
                        ExprKind::Atom {
                            atom: Atom::Ref(*vid),
                            dims: Vec::new(),
                        },
                        ty,
                        linop,
                        expr.span,
                    );
                    out.missing_mask = scope.missing_masks.get(vid).cloned();
                    Ok(out)
                }
                Some(
                    Binding::Expr {
                        id: eid,
                        missing_mask,
                    }
                    | Binding::Submodel {
                        ret: eid,
                        missing_mask,
                        ..
                    },
                ) => {
                    let mut out = self.expr_info[eid.0 as usize].clone();
                    out.missing_mask.clone_from(missing_mask);
                    Ok(out)
                }
                None => Err(LowerError {
                    span: expr.span,
                    message: format!("unknown identifier `{name}`"),
                }),
            },
            AstExprKind::Path(segs) => {
                let joined = segs.join(".");
                if let [head, rest @ ..] = segs.as_slice()
                    && !rest.is_empty()
                    && let Some(Binding::Submodel { members, .. }) = scope.vars.get(head)
                    && let Some(&vid) = members.get(&rest.join("."))
                {
                    let ty = self
                        .model
                        .var(vid)
                        .map_or_else(|| Ty::scalar_real(Stage::Static), |v| v.ty.clone());
                    return Ok(self.push_expr(
                        ExprKind::Atom {
                            atom: Atom::Ref(vid),
                            dims: Vec::new(),
                        },
                        ty,
                        None,
                        expr.span,
                    ));
                }
                Err(LowerError {
                    span: expr.span,
                    message: format!("unknown path `{joined}`"),
                })
            }
            AstExprKind::Unary { op, expr: inner } => {
                let arg = self.lower_expr(inner, scope)?;
                let map_op = match op {
                    UnOp::Neg => MapOp::Neg,
                    UnOp::Not => MapOp::Not,
                };
                let dtype = if *op == UnOp::Not {
                    Dtype::Bool
                } else {
                    arg.ty.dtype
                };
                let ty = Ty {
                    dtype,
                    dims: arg.ty.dims.clone(),
                    support: Support::Real,
                    stage: arg.ty.stage,
                };
                Ok(self.push_expr(
                    ExprKind::Map {
                        op: map_op,
                        args: vec![arg.id],
                    },
                    ty,
                    None,
                    expr.span,
                ))
            }
            AstExprKind::Binary { op, lhs, rhs } => {
                self.lower_binary(*op, lhs, rhs, expr.span, scope)
            }
            AstExprKind::Index { base, indices } => {
                let mut cur = self.lower_expr(base, scope)?;
                for idx_ast in indices {
                    let idx = self.lower_expr(idx_ast, scope)?;
                    let (target_dim, axis) = select_gather_dim(&cur.ty.dims, &idx.ty, expr.span)?;
                    let base_mask = cur.missing_mask.take();
                    cur = self.gather_expr(&cur, target_dim, axis, &idx, expr.span);
                    cur.missing_mask = base_mask.map(|base| MissingMask::Gather {
                        base: Box::new(base),
                        dim: target_dim,
                        axis,
                        index: idx.id,
                    });
                }
                Ok(cur)
            }
            AstExprKind::Call {
                callee,
                dim_args: _,
                args,
            } => self.lower_call(callee, args, expr.span, scope),
            AstExprKind::Scan {
                var,
                seq_dim,
                init,
                carry,
                body,
                collect_all,
            } => {
                let dim_id = lookup_dim(scope, seq_dim, expr.span)?;
                if scope.active_plates.contains(&dim_id) {
                    return Err(LowerError {
                        span: expr.span,
                        message: format!(
                            "`scan {var} in {seq_dim}` cannot reuse already-active plate/scan dimension `{seq_dim}` \
                             (plate indices are keyed by DimId; declare a distinct sequence dimension or hoist the scan outside the enclosing plate)"
                        ),
                    });
                }
                let init_expr = self.lower_expr(init, scope)?;
                let carry_vid = self.model.add_var(
                    scope.qualify(carry),
                    VarKind::Local,
                    init_expr.ty.clone(),
                    None,
                    expr.span,
                );
                let mut scan_scope = scope.clone();
                scan_scope
                    .vars
                    .insert(var.clone(), Binding::PlateIndex(dim_id));
                scan_scope.active_plates.push(dim_id);
                scan_scope.active_scans.push(dim_id);
                scan_scope
                    .vars
                    .insert(carry.clone(), Binding::Var(carry_vid));

                let body_expr = self.lower_expr(body, &scan_scope)?;
                let output = if *collect_all {
                    ScanOutput::All
                } else {
                    ScanOutput::Final
                };
                let mut out_dims = Vec::new();
                if *collect_all {
                    out_dims.push(dim_id);
                }
                out_dims.extend_from_slice(&init_expr.ty.dims);
                let ty = Ty {
                    dtype: init_expr.ty.dtype,
                    dims: out_dims,
                    support: Support::Real,
                    stage: init_expr.ty.stage.join(body_expr.ty.stage),
                };
                Ok(self.push_expr(
                    ExprKind::Scan {
                        seq_dim: dim_id,
                        init: init_expr.id,
                        carry_var: carry_vid,
                        body: body_expr.id,
                        output,
                    },
                    ty,
                    None,
                    expr.span,
                ))
            }
            AstExprKind::UserOde {
                stiff,
                y0,
                t0,
                ts,
                tols,
                time_var,
                state_var,
                rhs,
            } => self.lower_user_ode(
                *stiff,
                y0,
                t0,
                ts,
                tols.as_ref(),
                time_var,
                state_var,
                rhs,
                expr.span,
                scope,
            ),
            AstExprKind::UserAlgebra {
                y_guess,
                tols,
                state_var,
                residual,
            } => self.lower_user_algebra(
                y_guess,
                tols.as_ref(),
                state_var,
                residual,
                expr.span,
                scope,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_user_ode(
        &mut self,
        stiff: bool,
        y0: &Expr,
        t0: &Expr,
        ts: &Expr,
        tols: Option<&[Box<Expr>; 3]>,
        time_var: &str,
        state_var: &str,
        rhs: &Expr,
        span: SourceSpan,
        scope: &Scope,
    ) -> Result<LoweredExpr, LowerError> {
        let y0_e = self.lower_expr(y0, scope)?;
        let init_time_e = self.lower_expr(t0, scope)?;
        let grid_times_e = self.lower_expr(ts, scope)?;
        let state_dim = *y0_e.ty.dims.first().ok_or_else(|| LowerError {
            span: y0.span,
            message: "user ODE initial state `y0` must be a 1D vector".into(),
        })?;
        let mut args = vec![y0_e.id, init_time_e.id, grid_times_e.id];
        let mut tol_stage = Stage::Static;
        if let Some(tol_exprs) = tols {
            for te in tol_exprs {
                let lowered = self.lower_expr(te, scope)?;
                tol_stage = tol_stage.join(lowered.ty.stage);
                args.push(lowered.id);
            }
        }
        let time_vid = self.model.add_var(
            scope.qualify(&format!("ode_{time_var}")),
            VarKind::Local,
            Ty::scalar_real(Stage::Static),
            None,
            span,
        );
        let state_vid = self.model.add_var(
            scope.qualify(&format!("ode_{state_var}")),
            VarKind::Local,
            Ty {
                dtype: Dtype::Real,
                dims: vec![state_dim],
                support: Support::Real,
                stage: Stage::Static,
            },
            None,
            span,
        );
        let mut rhs_scope = scope.clone();
        rhs_scope
            .vars
            .insert(time_var.to_owned(), Binding::Var(time_vid));
        rhs_scope
            .vars
            .insert(state_var.to_owned(), Binding::Var(state_vid));
        let rhs_e = self.lower_expr(rhs, &rhs_scope)?;
        let ode_id = self
            .model
            .add_user_ode(time_vid, state_vid, state_dim, rhs_e.id, stiff, span);
        let kernel_name = if stiff {
            format!("{ODE_BDF_USER_PREFIX}{ode_id}")
        } else {
            format!("{ODE_RK45_USER_PREFIX}{ode_id}")
        };
        let out_dims = if grid_times_e.ty.dims.len() == 1 && y0_e.ty.dims.len() == 1 {
            vec![grid_times_e.ty.dims[0], y0_e.ty.dims[0]]
        } else {
            Vec::new()
        };
        let stage = y0_e
            .ty
            .stage
            .join(init_time_e.ty.stage)
            .join(grid_times_e.ty.stage)
            .join(tol_stage)
            .join(rhs_e.ty.stage);
        Ok(self.push_expr(
            ExprKind::Call {
                kernel: KernelId::new(kernel_name),
                args,
            },
            Ty {
                dtype: Dtype::Real,
                dims: out_dims,
                support: Support::Real,
                stage,
            },
            None,
            span,
        ))
    }

    fn lower_user_algebra(
        &mut self,
        y_guess: &Expr,
        tols: Option<&[Box<Expr>; 3]>,
        state_var: &str,
        residual: &Expr,
        span: SourceSpan,
        scope: &Scope,
    ) -> Result<LoweredExpr, LowerError> {
        let guess_e = self.lower_expr(y_guess, scope)?;
        let state_dim = *guess_e.ty.dims.first().ok_or_else(|| LowerError {
            span: y_guess.span,
            message: "`algebra_solver` initial guess `y_guess` must be a 1D vector".into(),
        })?;
        let mut args = vec![guess_e.id];
        let mut tol_stage = Stage::Static;
        if let Some(tol_exprs) = tols {
            for te in tol_exprs {
                let lowered = self.lower_expr(te, scope)?;
                tol_stage = tol_stage.join(lowered.ty.stage);
                args.push(lowered.id);
            }
        }
        let state_vid = self.model.add_var(
            scope.qualify(&format!("alg_{state_var}")),
            VarKind::Local,
            Ty {
                dtype: Dtype::Real,
                dims: vec![state_dim],
                support: Support::Real,
                stage: Stage::Static,
            },
            None,
            span,
        );
        let mut res_scope = scope.clone();
        res_scope
            .vars
            .insert(state_var.to_owned(), Binding::Var(state_vid));
        let res_e = self.lower_expr(residual, &res_scope)?;
        let alg_id = self
            .model
            .add_user_algebra(state_vid, state_dim, res_e.id, span);
        let kernel_name = format!("{ALGEBRA_SOLVER_USER_PREFIX}{alg_id}");
        let out_dims = if guess_e.ty.dims.len() == 1 {
            vec![guess_e.ty.dims[0]]
        } else {
            Vec::new()
        };
        let stage = guess_e.ty.stage.join(tol_stage).join(res_e.ty.stage);
        Ok(self.push_expr(
            ExprKind::Call {
                kernel: KernelId::new(kernel_name),
                args,
            },
            Ty {
                dtype: Dtype::Real,
                dims: out_dims,
                support: Support::Real,
                stage,
            },
            None,
            span,
        ))
    }

    #[allow(clippy::too_many_lines)]
    fn lower_binary(
        &mut self,
        op: BinOp,
        lhs_ast: &Expr,
        rhs_ast: &Expr,
        span: SourceSpan,
        scope: &Scope,
    ) -> Result<LoweredExpr, LowerError> {
        let lhs = self.lower_expr(lhs_ast, scope)?;
        let rhs = self.lower_expr(rhs_ast, scope)?;

        // LinOp algebraic composition (`op1 + op2`, `c * op`, `op * c`)
        if op == BinOp::Add
            && let (Some(lo1), Some(lo2)) = (&lhs.linop, &rhs.linop)
        {
            let mut terms = Vec::new();
            match lo1 {
                LinOp::Sum(v) => terms.extend(v.clone()),
                other => terms.push(other.clone()),
            }
            match lo2 {
                LinOp::Sum(v) => terms.extend(v.clone()),
                other => terms.push(other.clone()),
            }
            let sum_op = LinOp::Sum(terms);
            let ty = Ty {
                stage: lhs.ty.stage.join(rhs.ty.stage),
                ..lhs.ty.clone()
            };
            return Ok(self.push_expr(ExprKind::LinOp(sum_op.clone()), ty, Some(sum_op), span));
        }

        if op == BinOp::Mul {
            if let Some(lo) = &rhs.linop
                && lhs.ty.dims.is_empty()
            {
                let scaled = LinOp::Scale {
                    scalar: lhs.id,
                    op: Box::new(lo.clone()),
                };
                let ty = Ty {
                    stage: lhs.ty.stage.join(rhs.ty.stage),
                    ..rhs.ty.clone()
                };
                return Ok(self.push_expr(ExprKind::LinOp(scaled.clone()), ty, Some(scaled), span));
            }
            if let Some(lo) = &lhs.linop
                && rhs.ty.dims.is_empty()
            {
                let scaled = LinOp::Scale {
                    scalar: rhs.id,
                    op: Box::new(lo.clone()),
                };
                let ty = Ty {
                    stage: lhs.ty.stage.join(rhs.ty.stage),
                    ..lhs.ty.clone()
                };
                return Ok(self.push_expr(ExprKind::LinOp(scaled.clone()), ty, Some(scaled), span));
            }
        }

        // Tensor/matrix contraction (`@`)
        if op == BinOp::MatMul {
            return self.lower_matmul(&lhs, &rhs, span);
        }

        let map_op = match op {
            BinOp::Add => MapOp::Add,
            BinOp::Sub => MapOp::Sub,
            BinOp::Mul => MapOp::Mul,
            BinOp::Div => MapOp::Div,
            BinOp::Pow => MapOp::Pow,
            BinOp::Eq => MapOp::Eq,
            BinOp::Ne => MapOp::Ne,
            BinOp::Lt => MapOp::Lt,
            BinOp::Le => MapOp::Le,
            BinOp::Gt => MapOp::Gt,
            BinOp::Ge => MapOp::Ge,
            BinOp::And => MapOp::And,
            BinOp::Or => MapOp::Or,
            BinOp::MatMul => unreachable!(),
        };

        let out_dims = if lhs.ty.dims.is_empty() {
            rhs.ty.dims.clone()
        } else if rhs.ty.dims.is_empty() || lhs.ty.dims == rhs.ty.dims {
            lhs.ty.dims.clone()
        } else if lhs.ty.dims.len() < rhs.ty.dims.len()
            && is_dim_subsequence(&lhs.ty.dims, &rhs.ty.dims)
        {
            rhs.ty.dims.clone()
        } else {
            // Preserve lhs dims; Pass 0 `check_model` will catch any illegal broadcast cleanly.
            lhs.ty.dims.clone()
        };

        let dtype = match map_op {
            MapOp::Eq
            | MapOp::Ne
            | MapOp::Lt
            | MapOp::Le
            | MapOp::Gt
            | MapOp::Ge
            | MapOp::And
            | MapOp::Or => Dtype::Bool,
            MapOp::Add | MapOp::Sub | MapOp::Mul
                if matches!(lhs.ty.dtype, Dtype::Int | Dtype::Index(_))
                    && matches!(rhs.ty.dtype, Dtype::Int | Dtype::Index(_)) =>
            {
                Dtype::Int
            }
            _ => Dtype::Real,
        };

        let ty = Ty {
            dtype,
            dims: out_dims,
            support: Support::Real,
            stage: lhs.ty.stage.join(rhs.ty.stage),
        };
        Ok(self.push_expr(
            ExprKind::Map {
                op: map_op,
                args: vec![lhs.id, rhs.id],
            },
            ty,
            None,
            span,
        ))
    }

    fn lower_matmul(
        &mut self,
        lhs: &LoweredExpr,
        rhs: &LoweredExpr,
        span: SourceSpan,
    ) -> Result<LoweredExpr, LowerError> {
        let (l_labels, r_labels, out_labels, out_dims) =
            match (lhs.ty.dims.len(), rhs.ty.dims.len()) {
                (2, 2) => (
                    vec![0, 1],
                    vec![1, 2],
                    vec![0, 2],
                    vec![lhs.ty.dims[0], rhs.ty.dims[1]],
                ),
                (2, 1) => (vec![0, 1], vec![1], vec![0], vec![lhs.ty.dims[0]]),
                (1, 2) => (vec![0], vec![0, 1], vec![1], vec![rhs.ty.dims[1]]),
                (1, 1) => (vec![0], vec![0], Vec::new(), Vec::new()),
                (lr, rr) => {
                    return Err(LowerError {
                        span,
                        message: format!("`@` requires 1D or 2D operands, got ranks ({lr}, {rr})"),
                    });
                }
            };

        let ty = Ty {
            dtype: Dtype::Real,
            dims: out_dims,
            support: Support::Real,
            stage: lhs.ty.stage.join(rhs.ty.stage),
        };
        Ok(self.push_expr(
            ExprKind::Contract {
                inputs: vec![(lhs.id, l_labels), (rhs.id, r_labels)],
                output: out_labels,
            },
            ty,
            None,
            span,
        ))
    }

    #[allow(clippy::too_many_lines)]
    fn lower_call(
        &mut self,
        callee: &[String],
        args: &[Expr],
        span: SourceSpan,
        scope: &Scope,
    ) -> Result<LoweredExpr, LowerError> {
        let name = if callee.len() == 1 {
            callee[0].as_str()
        } else {
            if let Some((fn_key, fn_def, fn_file)) = self.resolve_fn(callee) {
                return self.inline_fn(fn_key, fn_def, fn_file, args, span, scope);
            }
            return Err(LowerError {
                span,
                message: format!("unknown qualified call `{}`", callee.join(".")),
            });
        };

        // Constant tensor fills: zeros(D1, ...), ones(D1, ...)
        if name == "zeros" || name == "ones" {
            let mut dims = Vec::with_capacity(args.len());
            for a in args {
                dims.push(expect_dim_arg(a, scope)?);
            }
            let val = if name == "zeros" { 0.0 } else { 1.0 };
            let ty = Ty {
                dtype: Dtype::Real,
                dims: dims.clone(),
                support: Support::Real,
                stage: Stage::Static,
            };
            return Ok(self.push_expr(
                ExprKind::Atom {
                    atom: Atom::Fill {
                        value: Literal::Real(val),
                    },
                    dims,
                },
                ty,
                None,
                span,
            ));
        }

        // Explicit dimension broadcast: expand(expr, Dim)
        if name == "expand" {
            if args.len() != 2 {
                return Err(LowerError {
                    span,
                    message: "expand(expr, Dim) expects 2 arguments".into(),
                });
            }
            let inner = self.lower_expr(&args[0], scope)?;
            let dim = expect_dim_arg(&args[1], scope)?;
            let mut dims = inner.ty.dims.clone();
            if !dims.contains(&dim) {
                dims.push(dim);
            }
            let ty = Ty {
                dims,
                ..inner.ty.clone()
            };
            return Ok(self.push_expr(
                ExprKind::Map {
                    op: MapOp::Expand(dim),
                    args: vec![inner.id],
                },
                ty,
                None,
                span,
            ));
        }

        // Reductions: sum/prod/log_sum_exp/mean/max/min(expr, Dim...)
        if let Some(red_op) = match name {
            "sum" => Some(ReduceOp::Sum),
            "prod" => Some(ReduceOp::Prod),
            "log_sum_exp" => Some(ReduceOp::LogSumExp),
            "mean" => Some(ReduceOp::Mean),
            "max" => Some(ReduceOp::Max),
            "min" => Some(ReduceOp::Min),
            _ => None,
        } {
            if args.is_empty() {
                return Err(LowerError {
                    span,
                    message: format!("reduction `{name}` expects at least 1 argument"),
                });
            }
            let inner = self.lower_expr(&args[0], scope)?;
            let red_dims = if args.len() == 1 {
                inner.ty.dims.clone()
            } else {
                let mut ds = Vec::with_capacity(args.len() - 1);
                for a in &args[1..] {
                    ds.push(expect_dim_arg(a, scope)?);
                }
                ds
            };
            let mut out_dims = inner.ty.dims.clone();
            for &d in &red_dims {
                if let Some(pos) = out_dims.iter().position(|&x| x == d) {
                    out_dims.remove(pos);
                }
            }
            let ty = Ty {
                dtype: Dtype::Real,
                dims: out_dims,
                support: Support::Real,
                stage: inner.ty.stage,
            };
            return Ok(self.push_expr(
                ExprKind::Reduce {
                    op: red_op,
                    arg: inner.id,
                    dims: red_dims,
                },
                ty,
                None,
                span,
            ));
        }

        // Dot product shorthand: dot(a, b)
        if name == "dot" {
            if args.len() != 2 {
                return Err(LowerError {
                    span,
                    message: "dot(a, b) expects 2 arguments".into(),
                });
            }
            let a = self.lower_expr(&args[0], scope)?;
            let b = self.lower_expr(&args[1], scope)?;
            return self.lower_matmul(&a, &b, span);
        }

        // 2D matrix transpose: `transpose(M)` via 1-operand Einstein axis swap `[0, 1] -> [1, 0]`
        if name == "transpose" {
            if args.len() != 1 {
                return Err(LowerError {
                    span,
                    message: format!("`transpose` expects 1 matrix argument, got {}", args.len()),
                });
            }
            let inner = self.lower_expr(&args[0], scope)?;
            if inner.ty.dims.len() != 2 {
                return Err(LowerError {
                    span,
                    message: format!(
                        "`transpose` requires a 2D matrix, got rank {}",
                        inner.ty.dims.len()
                    ),
                });
            }
            let ty = Ty {
                dtype: inner.ty.dtype,
                dims: vec![inner.ty.dims[1], inner.ty.dims[0]],
                support: Support::Real,
                stage: inner.ty.stage,
            };
            return Ok(self.push_expr(
                ExprKind::Contract {
                    inputs: vec![(inner.id, vec![0, 1])],
                    output: vec![1, 0],
                },
                ty,
                None,
                span,
            ));
        }

        // Structured LinOp constructors: rbf, matern32, matern52, ou/ornstein_uhlenbeck, periodic, linear_kernel, diag, dense
        if let Some(kernel) = match name {
            "rbf" => Some(GpKernel::Rbf),
            "matern32" => Some(GpKernel::Matern32),
            "matern52" => Some(GpKernel::Matern52),
            "ou" | "ornstein_uhlenbeck" => Some(GpKernel::OrnsteinUhlenbeck),
            "periodic" => Some(GpKernel::Periodic),
            "linear_kernel" => Some(GpKernel::Linear),
            _ => None,
        } {
            let expected = 1 + kernel.param_count();
            if args.len() != expected {
                return Err(LowerError {
                    span,
                    message: format!("`{name}` expects {expected} arguments, got {}", args.len()),
                });
            }
            let inputs = self.lower_expr(&args[0], scope)?;
            let dim = *inputs.ty.dims.first().ok_or_else(|| LowerError {
                span: args[0].span,
                message: format!("`{name}` input `x` must have at least 1 dimension"),
            })?;
            let mut params = Vec::with_capacity(kernel.param_count());
            let mut stage = inputs.ty.stage;
            for p_ast in &args[1..] {
                let p = self.lower_expr(p_ast, scope)?;
                stage = stage.join(p.ty.stage);
                params.push(p.id);
            }
            let linop = LinOp::Kernel {
                dim,
                kernel,
                inputs: inputs.id,
                params,
            };
            let ty = Ty {
                dtype: Dtype::Real,
                dims: vec![dim, dim],
                support: Support::Spd(dim),
                stage,
            };
            return Ok(self.push_expr(ExprKind::LinOp(linop.clone()), ty, Some(linop), span));
        }

        if name == "kron" {
            if args.len() != 2 {
                return Err(LowerError {
                    span,
                    message: format!("`kron(A, B)` expects 2 LinOp arguments, got {}", args.len()),
                });
            }
            let a = self.lower_expr(&args[0], scope)?;
            let b = self.lower_expr(&args[1], scope)?;
            let lo_a = a.linop.ok_or_else(|| LowerError {
                span: args[0].span,
                message: "first argument to `kron(A, B)` must be a structured LinOp".into(),
            })?;
            let lo_b = b.linop.ok_or_else(|| LowerError {
                span: args[1].span,
                message: "second argument to `kron(A, B)` must be a structured LinOp".into(),
            })?;
            if a.ty.dims.len() != 2
                || a.ty.dims[0] != a.ty.dims[1]
                || b.ty.dims.len() != 2
                || b.ty.dims[0] != b.ty.dims[1]
            {
                return Err(LowerError {
                    span,
                    message: format!(
                        "`kron(A, B)` requires two 2D square LinOps, got {:?} and {:?}",
                        a.ty.dims, b.ty.dims
                    ),
                });
            }
            let d1 = a.ty.dims[0];
            let d2 = b.ty.dims[0];
            let linop = LinOp::Kron(Box::new(lo_a), Box::new(lo_b));
            let ty = Ty {
                dtype: Dtype::Real,
                dims: vec![d1, d2, d1, d2],
                support: Support::Real,
                stage: a.ty.stage.join(b.ty.stage),
            };
            return Ok(self.push_expr(ExprKind::LinOp(linop.clone()), ty, Some(linop), span));
        }

        if name == "diag" {
            if let [v_ast, d1_ast, d2_ast] = args {
                let v = self.lower_expr(v_ast, scope)?;
                let d1 = expect_dim_arg(d1_ast, scope)?;
                let d2 = expect_dim_arg(d2_ast, scope)?;
                let one = self.model.exprs.push(
                    ExprKind::Atom {
                        atom: Atom::Const(Literal::Real(1.0)),
                        dims: Vec::new(),
                    },
                    span,
                );
                let linop = LinOp::Kron(
                    Box::new(LinOp::Diag {
                        dim: d1,
                        diag: v.id,
                    }),
                    Box::new(LinOp::Diag { dim: d2, diag: one }),
                );
                let ty = Ty {
                    dtype: Dtype::Real,
                    dims: vec![d1, d2, d1, d2],
                    support: Support::Real,
                    stage: v.ty.stage,
                };
                return Ok(self.push_expr(ExprKind::LinOp(linop.clone()), ty, Some(linop), span));
            }
            let (v, dim) = match args {
                [v_ast] => {
                    let v = self.lower_expr(v_ast, scope)?;
                    let dim = *v.ty.dims.first().ok_or_else(|| LowerError {
                        span,
                        message: "diag(scalar) requires explicit dimension: `diag(scalar, Dim)`"
                            .into(),
                    })?;
                    (v, dim)
                }
                [v_ast, d_ast] => {
                    let v = self.lower_expr(v_ast, scope)?;
                    let dim = expect_dim_arg(d_ast, scope)?;
                    (v, dim)
                }
                _ => {
                    return Err(LowerError {
                        span,
                        message: "diag expects 1 or 2 arguments: `diag(vec)` or `diag(val, Dim)`"
                            .into(),
                    });
                }
            };
            let linop = LinOp::Diag { dim, diag: v.id };
            let ty = Ty {
                dtype: Dtype::Real,
                dims: vec![dim, dim],
                support: Support::Spd(dim),
                stage: v.ty.stage,
            };
            return Ok(self.push_expr(ExprKind::LinOp(linop.clone()), ty, Some(linop), span));
        }

        if name == "dense" {
            if args.len() != 1 {
                return Err(LowerError {
                    span,
                    message: "dense(matrix) expects 1 argument".into(),
                });
            }
            let m = self.lower_expr(&args[0], scope)?;
            let dim = *m.ty.dims.first().ok_or_else(|| LowerError {
                span,
                message: "dense(matrix) requires a 2D square matrix".into(),
            })?;
            let linop = LinOp::Dense { dim, matrix: m.id };
            let ty = Ty {
                dtype: Dtype::Real,
                dims: vec![dim, dim],
                support: Support::Spd(dim),
                stage: m.ty.stage,
            };
            return Ok(self.push_expr(ExprKind::LinOp(linop.clone()), ty, Some(linop), span));
        }

        // Guarded ternary select(cond, then_expr, else_expr)
        if name == "select" {
            if args.len() != 3 {
                return Err(LowerError {
                    span,
                    message: "select(cond, then_expr, else_expr) expects 3 arguments".into(),
                });
            }
            let cond = self.lower_expr(&args[0], scope)?;
            let then_e = self.lower_expr(&args[1], scope)?;
            let else_e = self.lower_expr(&args[2], scope)?;
            let dims = numenomics_model::combine_dims_nary(&[
                &cond.ty.dims,
                &then_e.ty.dims,
                &else_e.ty.dims,
            ])
            .unwrap_or_else(|_| {
                if then_e.ty.dims.is_empty() {
                    else_e.ty.dims.clone()
                } else {
                    then_e.ty.dims.clone()
                }
            });
            let dtype = if then_e.ty.dtype == else_e.ty.dtype
                || then_e.ty.dtype == Dtype::Bool
                || else_e.ty.dtype == Dtype::Bool
            {
                then_e.ty.dtype
            } else if matches!(then_e.ty.dtype, Dtype::Int | Dtype::Index(_))
                && matches!(else_e.ty.dtype, Dtype::Int | Dtype::Index(_))
            {
                Dtype::Int
            } else {
                Dtype::Real
            };
            let ty = Ty {
                dtype,
                dims,
                support: then_e.ty.support.clone(),
                stage: cond.ty.stage.join(then_e.ty.stage).join(else_e.ty.stage),
            };
            return Ok(self.push_expr(
                ExprKind::Map {
                    op: MapOp::Select,
                    args: vec![cond.id, then_e.id, else_e.id],
                },
                ty,
                None,
                span,
            ));
        }

        // Softmax: exp(v - log_sum_exp(v))
        if name == "softmax" {
            return self.lower_softmax(args, span, scope);
        }

        // Binary pow(x, y), log_add_exp(a, b), log_diff_exp(a, b), and ternary log_mix(p, lp1, lp2)
        if name == "pow" {
            return self.lower_nary_map(name, MapOp::Pow, args, span, scope);
        }
        if name == "log_add_exp" {
            return self.lower_nary_map(name, MapOp::LogAddExp, args, span, scope);
        }
        if name == "log_diff_exp" {
            return self.lower_nary_map(name, MapOp::LogDiffExp, args, span, scope);
        }
        if name == "log_mix" {
            return self.lower_nary_map(name, MapOp::LogMix, args, span, scope);
        }
        if name == "hypot" {
            return self.lower_nary_map(name, MapOp::Hypot, args, span, scope);
        }
        if name == "bessel_ive" {
            return self.lower_nary_map(name, MapOp::BesselIve, args, span, scope);
        }

        // Unary pointwise math primitives
        if let Some(map_op) = match name {
            "exp" => Some(MapOp::Exp),
            "log" => Some(MapOp::Log),
            "log1p" => Some(MapOp::Log1p),
            "sqrt" => Some(MapOp::Sqrt),
            "abs" => Some(MapOp::Abs),
            "tanh" => Some(MapOp::Tanh),
            "sigmoid" | "inv_logit" => Some(MapOp::Sigmoid),
            "softplus" => Some(MapOp::Softplus),
            "log1p_exp" => Some(MapOp::Log1pExp),
            "logit" => Some(MapOp::Logit),
            "sin" => Some(MapOp::Sin),
            "cos" => Some(MapOp::Cos),
            "atan" => Some(MapOp::Atan),
            "expm1" => Some(MapOp::Expm1),
            "lgamma" => Some(MapOp::Lgamma),
            "normal_cdf" | "Phi" => Some(MapOp::NormalCdf),
            "phi_approx" | "Phi_approx" => Some(MapOp::PhiApprox),
            "erfcx" => Some(MapOp::Erfcx),
            "log_bessel_i0" => Some(MapOp::LogBesselI0),
            "cauchit_inv" => Some(MapOp::CauchitInv),
            "cloglog_inv" => Some(MapOp::CloglogInv),
            "tan_half_inv" => Some(MapOp::TanHalfInv),
            "square" => Some(MapOp::Square),
            "inv" => Some(MapOp::Inv),
            "relu" => Some(MapOp::Relu),
            "floor" => Some(MapOp::Floor),
            "ceil" => Some(MapOp::Ceil),
            _ => None,
        } {
            if args.len() != 1 {
                return Err(LowerError {
                    span,
                    message: format!("`{name}` expects 1 argument, got {}", args.len()),
                });
            }
            let arg = self.lower_expr(&args[0], scope)?;
            let ty = Ty {
                dtype: Dtype::Real,
                dims: arg.ty.dims.clone(),
                support: Support::Real,
                stage: arg.ty.stage,
            };
            return Ok(self.push_expr(
                ExprKind::Map {
                    op: map_op,
                    args: vec![arg.id],
                },
                ty,
                None,
                span,
            ));
        }

        // Registered ODE solver kernels: `(y0: real[State], t0: real, ts: real[Time], theta: real[Param][, rtol, atol, max_steps]) -> real[Time, State]`
        if is_ode_kernel(name) {
            let accepts_tol = ode_kernel_accepts_tol(name);
            if args.len() != 4 && !(accepts_tol && args.len() == 7) {
                return Err(LowerError {
                    span,
                    message: if accepts_tol {
                        format!(
                            "ODE kernel `{name}` expects 4 or 7 arguments (y0, t0, ts, theta[, rtol, atol, max_steps]), got {}",
                            args.len()
                        )
                    } else {
                        format!(
                            "ODE kernel `{name}` expects 4 arguments (y0, t0, ts, theta), got {}",
                            args.len()
                        )
                    },
                });
            }
            let mut arg_ids = Vec::with_capacity(args.len());
            let mut arg_dims = Vec::with_capacity(args.len());
            let mut stage = Stage::Static;
            for a in args {
                let lowered = self.lower_expr(a, scope)?;
                stage = stage.join(lowered.ty.stage);
                arg_ids.push(lowered.id);
                arg_dims.push(lowered.ty.dims);
            }
            let out_dims = if arg_dims[2].len() == 1 && arg_dims[0].len() == 1 {
                vec![arg_dims[2][0], arg_dims[0][0]]
            } else {
                Vec::new()
            };
            let ty = Ty {
                dtype: Dtype::Real,
                dims: out_dims,
                support: Support::Real,
                stage,
            };
            return Ok(self.push_expr(
                ExprKind::Call {
                    kernel: KernelId::new(name),
                    args: arg_ids,
                },
                ty,
                None,
                span,
            ));
        }

        // Vector-carry helper: `vec_like(template, e0, e1, ...) -> real[Dim]`
        if name == VEC_LIKE_KERNEL {
            if args.len() < 2 {
                return Err(LowerError {
                    span,
                    message: format!(
                        "`{VEC_LIKE_KERNEL}` expects a 1D template vector and at least 1 scalar element"
                    ),
                });
            }
            let mut arg_ids = Vec::with_capacity(args.len());
            let mut stage = Stage::Static;
            let mut out_dims = Vec::new();
            for (i, a) in args.iter().enumerate() {
                let lowered = self.lower_expr(a, scope)?;
                if i == 0 {
                    out_dims.clone_from(&lowered.ty.dims);
                }
                stage = stage.join(lowered.ty.stage);
                arg_ids.push(lowered.id);
            }
            let ty = Ty {
                dtype: Dtype::Real,
                dims: out_dims,
                support: Support::Real,
                stage,
            };
            return Ok(self.push_expr(
                ExprKind::Call {
                    kernel: KernelId::new(VEC_LIKE_KERNEL),
                    args: arg_ids,
                },
                ty,
                None,
                span,
            ));
        }

        // Declarative 1D scatter: `scatter(base: real[N], indices: index[N][K], values: real[K]) -> real[N]`
        if name == SCATTER_KERNEL {
            if args.len() != 3 {
                return Err(LowerError {
                    span,
                    message: format!(
                        "`{SCATTER_KERNEL}` expects 3 arguments (base, indices, values), got {}",
                        args.len()
                    ),
                });
            }
            let base = self.lower_expr(&args[0], scope)?;
            let indices = self.lower_expr(&args[1], scope)?;
            let values = self.lower_expr(&args[2], scope)?;
            let dtype = if base.ty.dtype == Dtype::Int && values.ty.dtype == Dtype::Int {
                Dtype::Int
            } else {
                Dtype::Real
            };
            let ty = Ty {
                dtype,
                dims: base.ty.dims.clone(),
                support: Support::Real,
                stage: base.ty.stage.join(indices.ty.stage).join(values.ty.stage),
            };
            return Ok(self.push_expr(
                ExprKind::Call {
                    kernel: KernelId::new(SCATTER_KERNEL),
                    args: vec![base.id, indices.id, values.id],
                },
                ty,
                None,
                span,
            ));
        }

        // Stage::Data thin QR decomposition and square matrix inverse
        if matches!(
            name,
            QR_THIN_Q_KERNEL | QR_THIN_R_KERNEL | MATRIX_INVERSE_KERNEL
        ) {
            if args.len() != 1 {
                return Err(LowerError {
                    span,
                    message: format!("`{name}` expects 1 matrix argument, got {}", args.len()),
                });
            }
            let mat = self.lower_expr(&args[0], scope)?;
            let out_dims = if mat.ty.dims.len() == 2 {
                if name == QR_THIN_R_KERNEL {
                    vec![mat.ty.dims[1], mat.ty.dims[1]]
                } else {
                    mat.ty.dims.clone()
                }
            } else {
                Vec::new()
            };
            let ty = Ty {
                dtype: Dtype::Real,
                dims: out_dims,
                support: Support::Real,
                stage: mat.ty.stage,
            };
            return Ok(self.push_expr(
                ExprKind::Call {
                    kernel: KernelId::new(name),
                    args: vec![mat.id],
                },
                ty,
                None,
                span,
            ));
        }

        // User-defined pure function (`fn`) call inlining with lexical hygiene
        if let Some((fn_key, fn_def, fn_file)) = self.resolve_fn(callee) {
            return self.inline_fn(fn_key, fn_def, fn_file, args, span, scope);
        }

        // Registered built-in log-density kernels (canonical source of truth: `DensityKernel`)
        if let Some(density) = DensityKernel::from_name(name) {
            if args.len() != density.arity() {
                return Err(LowerError {
                    span,
                    message: format!(
                        "`{name}` expects {} argument(s) {}, got {}",
                        density.arity(),
                        density.signature(),
                        args.len()
                    ),
                });
            }
            let mut arg_ids = Vec::with_capacity(args.len());
            let mut stage = Stage::Static;
            for a in args {
                let lowered = self.lower_expr(a, scope)?;
                stage = stage.join(lowered.ty.stage);
                arg_ids.push(lowered.id);
            }
            return Ok(self.push_expr(
                ExprKind::Call {
                    kernel: KernelId::new(density.as_str()),
                    args: arg_ids,
                },
                Ty::scalar_real(stage),
                None,
                span,
            ));
        }

        // Registered built-in linear-algebra & array kernels (canonical source of truth: `LinalgKernel`)
        if let Some(linalg) = LinalgKernel::from_name(name) {
            if args.len() != linalg.arity() {
                return Err(LowerError {
                    span,
                    message: format!(
                        "`{name}` expects {} argument(s) {}, got {}",
                        linalg.arity(),
                        linalg.signature(),
                        args.len()
                    ),
                });
            }
            let mut arg_ids = Vec::with_capacity(args.len());
            let mut arg_dims_owned = Vec::with_capacity(args.len());
            let mut stage = Stage::Static;
            for a in args {
                let lowered = self.lower_expr(a, scope)?;
                stage = stage.join(lowered.ty.stage);
                arg_ids.push(lowered.id);
                arg_dims_owned.push(lowered.ty.dims);
            }
            let dim_slices: Vec<&[DimId]> = arg_dims_owned.iter().map(Vec::as_slice).collect();
            let out_dims = linalg.infer_dims(&dim_slices).unwrap_or_default();
            return Ok(self.push_expr(
                ExprKind::Call {
                    kernel: KernelId::new(linalg.as_str()),
                    args: arg_ids,
                },
                Ty {
                    dtype: Dtype::Real,
                    dims: out_dims,
                    support: Support::Real,
                    stage,
                },
                None,
                span,
            ));
        }

        // Generated-quantity random draws: `<dist>_rng(args...)` (legal inside `emit`)
        if let Some(family) = name.strip_suffix("_rng").and_then(DistFamily::from_name) {
            if args.len() != family.rng_arity() {
                return Err(LowerError {
                    span,
                    message: format!(
                        "`{name}` expects {} argument(s), got {}",
                        family.rng_arity(),
                        args.len()
                    ),
                });
            }
            let mut arg_ids = Vec::with_capacity(args.len() + scope.active_scans.len());
            let mut arg_tys = Vec::with_capacity(args.len());
            let mut lkj_dim: Option<DimId> = None;
            for (idx, a) in args.iter().enumerate() {
                if family == DistFamily::LkjCorrChol
                    && idx == 0
                    && let AstExprKind::Ident(dim_name) = &a.kind
                    && let Some(&dim_id) = scope.dims.get(dim_name)
                {
                    let ones = self.push_expr(
                        ExprKind::Atom {
                            atom: Atom::Fill {
                                value: Literal::Real(1.0),
                            },
                            dims: vec![dim_id],
                        },
                        Ty {
                            dtype: Dtype::Real,
                            dims: vec![dim_id],
                            support: Support::Real,
                            stage: Stage::Static,
                        },
                        None,
                        a.span,
                    );
                    let size_expr = self.push_expr(
                        ExprKind::Reduce {
                            op: ReduceOp::Sum,
                            arg: ones.id,
                            dims: vec![dim_id],
                        },
                        Ty::scalar_real(Stage::Static),
                        None,
                        a.span,
                    );
                    lkj_dim = Some(dim_id);
                    arg_ids.push(size_expr.id);
                    arg_tys.push(size_expr.ty);
                    continue;
                }
                let lowered = self.lower_expr(a, scope)?;
                if family == DistFamily::LkjCorrChol && idx == 0 {
                    lkj_dim = self.resolve_lkj_rng_dim(lowered.id, a.span);
                }
                arg_ids.push(lowered.id);
                arg_tys.push(lowered.ty);
            }
            // Inlining shares this node with every use of the `fn` parameter or local it is
            // bound to, also inside scans of the callee. The step indices of the scans around
            // the call itself follow the arguments, so that only those scans draw anew.
            for &dim in &scope.active_scans {
                let step = self.push_expr(
                    ExprKind::Atom {
                        atom: Atom::PlateIndex(dim),
                        dims: Vec::new(),
                    },
                    Ty {
                        dtype: Dtype::Index(dim),
                        dims: Vec::new(),
                        support: Support::Real,
                        stage: Stage::Static,
                    },
                    None,
                    span,
                );
                arg_ids.push(step.id);
            }
            let out_dims = if family == DistFamily::LkjCorrChol {
                lkj_dim.map_or_else(Vec::new, |d| vec![d, d])
            } else if family.event_rank() == 1 {
                arg_tys
                    .iter()
                    .find_map(|t| t.dims.first().copied())
                    .into_iter()
                    .collect()
            } else {
                Vec::new()
            };
            let out_ty = Ty {
                dtype: Dtype::Real,
                dims: out_dims,
                support: Support::Real,
                stage: Stage::Draw,
            };
            return Ok(self.push_expr(
                ExprKind::Call {
                    kernel: KernelId::new(name),
                    args: arg_ids,
                },
                out_ty,
                None,
                span,
            ));
        }

        Err(LowerError {
            span,
            message: format!("unknown function `{}`", callee.join(".")),
        })
    }

    /// Resolves the square matrix dimension `DimId` for `lkj_corr_chol_rng(dim_arg, eta)`
    /// from `sum(ones(D))` or a positive integer literal (reusing a matching static dim or
    /// synthesizing a static `Seq` dim so downstream indexing/matmul/reduction ops work).
    fn resolve_lkj_rng_dim(&mut self, dim_arg: ExprId, span: SourceSpan) -> Option<DimId> {
        let kind = self.model.exprs.get(dim_arg)?.kind.clone();
        match kind {
            ExprKind::Reduce {
                op: ReduceOp::Sum,
                arg,
                dims,
            } => {
                if let [d] = dims.as_slice() {
                    return Some(*d);
                }
                if let Some(fill) = self.model.exprs.get(arg)
                    && let ExprKind::Atom {
                        atom: Atom::Fill { .. },
                        dims: fill_dims,
                    } = &fill.kind
                    && let [d] = fill_dims.as_slice()
                {
                    return Some(*d);
                }
                None
            }
            ExprKind::Atom {
                atom: Atom::Const(Literal::Int(n)),
                ..
            } if n >= 1 => {
                let target = usize::try_from(n).ok()?;
                if let Some(d) = self
                    .model
                    .dims
                    .iter()
                    .find(|d| d.size == Size::Static(target) && d.kind == DimKind::Seq)
                    .or_else(|| {
                        self.model
                            .dims
                            .iter()
                            .find(|d| d.size == Size::Static(target))
                    })
                    .map(|d| d.id)
                {
                    return Some(d);
                }
                let name = format!("__lkj_dim_{target}");
                Some(
                    self.model
                        .add_dim(&name, Size::Static(target), DimKind::Seq, span),
                )
            }
            _ => None,
        }
    }

    fn resolve_fn(&self, callee: &[String]) -> Option<(String, &'a FnDef, &'a SourceFile)> {
        self.resolve_fn_in_file(self.current_file, callee)
    }

    fn resolve_fn_in_file(
        &self,
        file: &'a SourceFile,
        callee: &[String],
    ) -> Option<(String, &'a FnDef, &'a SourceFile)> {
        match callee {
            [name] => {
                if let Some(f) = file.functions.iter().find(|f| f.name == *name) {
                    let mod_key = file.module.as_ref().map_or_else(
                        || format!("<file:{}>", file.span.file_id.0),
                        crate::ast::ModulePath::joined,
                    );
                    return Some((format!("fn:{mod_key}::{name}"), f, file));
                }
                if let Some(f) = self.root_file.functions.iter().find(|f| f.name == *name) {
                    let mod_key = self.root_file.module.as_ref().map_or_else(
                        || format!("<file:{}>", self.root_file.span.file_id.0),
                        crate::ast::ModulePath::joined,
                    );
                    return Some((format!("fn:{mod_key}::{name}"), f, self.root_file));
                }
                None
            }
            [prefix @ .., name] => {
                let mod_key = prefix.join(".");
                let target_file = self
                    .imported_modules
                    .get(&mod_key)
                    .copied()
                    .or_else(|| self.registry.get(&mod_key))?;
                let f = target_file.functions.iter().find(|f| f.name == *name)?;
                let canon_mod = target_file
                    .module
                    .as_ref()
                    .map_or(mod_key, crate::ast::ModulePath::joined);
                Some((format!("fn:{canon_mod}::{name}"), f, target_file))
            }
            [] => None,
        }
    }

    fn dist_uses_tensor_value(&self, dist_def: &'a DistDef, dist_file: &'a SourceFile) -> bool {
        let mut initial = BTreeSet::new();
        initial.insert(dist_def.value_var.as_str());
        let mut visited_fns = BTreeSet::new();
        self.fn_body_uses_tensor_value(&dist_def.body, dist_file, &initial, &mut visited_fns)
    }

    fn fn_body_uses_tensor_value(
        &self,
        body: &'a [FnStmt],
        file: &'a SourceFile,
        initial_tensors: &BTreeSet<&'a str>,
        visited_fns: &mut BTreeSet<(String, Vec<bool>)>,
    ) -> bool {
        let mut tensor_names = initial_tensors.clone();
        for stmt in body {
            match stmt {
                FnStmt::Bind { name, value, .. } => {
                    if self.expr_consumes_tensor(value, file, &tensor_names, visited_fns) {
                        return true;
                    }
                    if expr_references_any(value, &tensor_names) {
                        tensor_names.insert(name.as_str());
                    } else {
                        tensor_names.remove(name.as_str());
                    }
                }
                FnStmt::Return { value, .. } | FnStmt::Expr { value, .. } => {
                    if self.expr_consumes_tensor(value, file, &tensor_names, visited_fns) {
                        return true;
                    }
                }
            }
        }
        false
    }

    #[allow(clippy::too_many_lines)]
    fn expr_consumes_tensor(
        &self,
        expr: &'a Expr,
        file: &'a SourceFile,
        tensor_names: &BTreeSet<&'a str>,
        visited_fns: &mut BTreeSet<(String, Vec<bool>)>,
    ) -> bool {
        match &expr.kind {
            AstExprKind::Float(_)
            | AstExprKind::Int(_)
            | AstExprKind::Bool(_)
            | AstExprKind::Ident(_)
            | AstExprKind::Path(_) => false,
            AstExprKind::Unary { expr, .. } | AstExprKind::Paren(expr) => {
                self.expr_consumes_tensor(expr, file, tensor_names, visited_fns)
            }
            AstExprKind::Binary { op, lhs, rhs } => {
                (*op == BinOp::MatMul
                    && (expr_references_any(lhs, tensor_names)
                        || expr_references_any(rhs, tensor_names)))
                    || self.expr_consumes_tensor(lhs, file, tensor_names, visited_fns)
                    || self.expr_consumes_tensor(rhs, file, tensor_names, visited_fns)
            }
            AstExprKind::Index { base, indices } => {
                expr_references_any(base, tensor_names)
                    || self.expr_consumes_tensor(base, file, tensor_names, visited_fns)
                    || indices
                        .iter()
                        .any(|i| self.expr_consumes_tensor(i, file, tensor_names, visited_fns))
            }
            AstExprKind::Call { callee, args, .. } => {
                let is_tensor_op = callee.len() == 1
                    && matches!(
                        callee[0].as_str(),
                        "sum"
                            | "prod"
                            | "mean"
                            | "max"
                            | "min"
                            | "log_sum_exp"
                            | "dot"
                            | "transpose"
                            | "scatter"
                            | "qr_thin_Q"
                            | "qr_thin_R"
                            | "inverse"
                            | "softmax"
                            | "diag"
                            | "dense"
                            | "kron"
                            | "quad_form"
                            | "log_det"
                            | "trace"
                            | "cholesky"
                            | "solve"
                    );
                if is_tensor_op && args.iter().any(|a| expr_references_any(a, tensor_names)) {
                    return true;
                }
                if args
                    .iter()
                    .any(|a| self.expr_consumes_tensor(a, file, tensor_names, visited_fns))
                {
                    return true;
                }
                if let Some((fn_key, fn_def, fn_file)) = self.resolve_fn_in_file(file, callee) {
                    let arg_mask: Vec<bool> = args
                        .iter()
                        .map(|a| expr_references_any(a, tensor_names))
                        .collect();
                    if arg_mask.iter().any(|&b| b) && visited_fns.insert((fn_key, arg_mask.clone()))
                    {
                        let mut callee_tensors = BTreeSet::new();
                        for (param, &is_tensor) in fn_def.params.iter().zip(&arg_mask) {
                            if is_tensor {
                                callee_tensors.insert(param.name.as_str());
                            }
                        }
                        if self.fn_body_uses_tensor_value(
                            &fn_def.body,
                            fn_file,
                            &callee_tensors,
                            visited_fns,
                        ) {
                            return true;
                        }
                    }
                }
                false
            }
            AstExprKind::Scan { init, body, .. } => {
                self.expr_consumes_tensor(init, file, tensor_names, visited_fns)
                    || self.expr_consumes_tensor(body, file, tensor_names, visited_fns)
            }
            AstExprKind::UserOde {
                y0,
                t0,
                ts,
                tols,
                rhs,
                ..
            } => {
                self.expr_consumes_tensor(y0, file, tensor_names, visited_fns)
                    || self.expr_consumes_tensor(t0, file, tensor_names, visited_fns)
                    || self.expr_consumes_tensor(ts, file, tensor_names, visited_fns)
                    || tols.as_ref().is_some_and(|ts_arr| {
                        ts_arr
                            .iter()
                            .any(|e| self.expr_consumes_tensor(e, file, tensor_names, visited_fns))
                    })
                    || self.expr_consumes_tensor(rhs, file, tensor_names, visited_fns)
            }
            AstExprKind::UserAlgebra {
                y_guess,
                tols,
                residual,
                ..
            } => {
                self.expr_consumes_tensor(y_guess, file, tensor_names, visited_fns)
                    || tols.as_ref().is_some_and(|ts_arr| {
                        ts_arr
                            .iter()
                            .any(|e| self.expr_consumes_tensor(e, file, tensor_names, visited_fns))
                    })
                    || self.expr_consumes_tensor(residual, file, tensor_names, visited_fns)
            }
        }
    }

    fn resolve_dist(&self, name: &str) -> Option<(String, &'a DistDef, &'a SourceFile)> {
        let segments: Vec<&str> = name.split('.').collect();
        match segments.as_slice() {
            [dname] => {
                if let Some(d) = self.current_file.dists.iter().find(|d| d.name == *dname) {
                    let mod_key = self.current_file.module.as_ref().map_or_else(
                        || format!("<file:{}>", self.current_file.span.file_id.0),
                        crate::ast::ModulePath::joined,
                    );
                    return Some((format!("dist:{mod_key}::{dname}"), d, self.current_file));
                }
                if let Some(d) = self.root_file.dists.iter().find(|d| d.name == *dname) {
                    let mod_key = self.root_file.module.as_ref().map_or_else(
                        || format!("<file:{}>", self.root_file.span.file_id.0),
                        crate::ast::ModulePath::joined,
                    );
                    return Some((format!("dist:{mod_key}::{dname}"), d, self.root_file));
                }
                None
            }
            [prefix @ .., dname] => {
                let mod_key = prefix.join(".");
                let file = self
                    .imported_modules
                    .get(&mod_key)
                    .copied()
                    .or_else(|| self.registry.get(&mod_key))?;
                let d = file.dists.iter().find(|d| d.name == *dname)?;
                let canon_mod = file
                    .module
                    .as_ref()
                    .map_or(mod_key, crate::ast::ModulePath::joined);
                Some((format!("dist:{canon_mod}::{dname}"), d, file))
            }
            [] => None,
        }
    }

    fn inline_fn(
        &mut self,
        fn_key: String,
        fn_def: &'a FnDef,
        fn_file: &'a SourceFile,
        args: &[Expr],
        span: SourceSpan,
        caller_scope: &Scope,
    ) -> Result<LoweredExpr, LowerError> {
        Self::validate_unique_fn_header(fn_def)?;
        if self.active_fns.contains(&fn_key) {
            return Err(LowerError {
                span,
                message: format!(
                    "recursive `fn` call cycle detected involving `{}`",
                    fn_def.name
                ),
            });
        }
        if args.len() != fn_def.params.len() {
            return Err(LowerError {
                span,
                message: format!(
                    "function `{}` expects {} argument(s), got {}",
                    fn_def.name,
                    fn_def.params.len(),
                    args.len()
                ),
            });
        }
        let mut fn_scope = Scope::new(format!("{}fn_{}.", caller_scope.prefix, fn_def.name));
        fn_scope.dims.clone_from(&caller_scope.dims);
        // Preserve active plate DimIds for duplicate-DimId detection while keeping
        // lexical `vars` empty so caller plate index names never capture `fn` params.
        fn_scope
            .active_plates
            .clone_from(&caller_scope.active_plates);
        fn_scope.active_scans.clone_from(&caller_scope.active_scans);

        for (param, arg_expr) in fn_def.params.iter().zip(args) {
            let lowered_arg = self.lower_expr(arg_expr, caller_scope)?;
            fn_scope.vars.insert(
                param.name.clone(),
                Binding::Expr {
                    id: lowered_arg.id,
                    missing_mask: lowered_arg.missing_mask,
                },
            );
        }

        self.active_fns.push(fn_key);
        let prev_file = self.current_file;
        self.current_file = fn_file;
        let result = self.lower_fn_body(&fn_def.body, &mut fn_scope, span, &fn_def.name);
        self.current_file = prev_file;
        self.active_fns.pop();
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn inline_dist_factor(
        &mut self,
        dist_key: String,
        dist_def: &'a DistDef,
        dist_file: &'a SourceFile,
        value_expr: &LoweredExpr,
        args: &[Expr],
        modifiers: &[DistModifierAst],
        plates: Vec<DimId>,
        mut role: PotentialRole,
        span: SourceSpan,
        caller_scope: &Scope,
    ) -> Result<(), LowerError> {
        Self::validate_unique_dist_header(dist_def)?;
        if self.active_fns.contains(&dist_key) {
            return Err(LowerError {
                span,
                message: format!(
                    "recursive `dist` call cycle detected involving `{}`",
                    dist_def.name
                ),
            });
        }
        if args.len() != dist_def.params.len() {
            return Err(LowerError {
                span,
                message: format!(
                    "custom distribution `{}` expects {} argument(s), got {}",
                    dist_def.name,
                    dist_def.params.len(),
                    args.len()
                ),
            });
        }
        let mut dist_scope = Scope::new(format!("{}dist_{}.", caller_scope.prefix, dist_def.name));
        dist_scope.dims.clone_from(&caller_scope.dims);
        // Preserve active plate DimIds for duplicate-DimId detection while keeping
        // lexical `vars` empty so caller plate index names never capture `dist` params.
        dist_scope.active_plates.clone_from(&plates);
        dist_scope.vars.insert(
            dist_def.value_var.clone(),
            Binding::Expr {
                id: value_expr.id,
                missing_mask: value_expr.missing_mask.clone(),
            },
        );
        for (param, arg_expr) in dist_def.params.iter().zip(args) {
            let lowered_arg = self.lower_expr(arg_expr, caller_scope)?;
            dist_scope.vars.insert(
                param.name.clone(),
                Binding::Expr {
                    id: lowered_arg.id,
                    missing_mask: lowered_arg.missing_mask,
                },
            );
        }

        self.active_fns.push(dist_key);
        let prev_file = self.current_file;
        self.current_file = dist_file;
        let lp_res = self.lower_fn_body(&dist_def.body, &mut dist_scope, span, &dist_def.name);
        self.current_file = prev_file;
        self.active_fns.pop();
        let (lp, mi_expr) =
            self.apply_potential_modifiers(lp_res?, value_expr, modifiers, span, caller_scope)?;
        if let PotentialRole::Observed { is_missing, .. } = &mut role {
            *is_missing = mi_expr;
        }

        let mut scope_set = BTreeSet::new();
        self.collect_expr_var_ids(lp.id, &mut scope_set);
        let scope_ids: Vec<VarId> = scope_set.into_iter().collect();
        self.model.add_factor(
            plates,
            FactorKind::Potential {
                expr: lp.id,
                scope: scope_ids,
                role,
            },
            span,
        );
        Ok(())
    }

    fn apply_potential_modifiers(
        &mut self,
        mut lp: LoweredExpr,
        value_expr: &LoweredExpr,
        modifiers: &[DistModifierAst],
        span: SourceSpan,
        caller_scope: &Scope,
    ) -> Result<(LoweredExpr, Option<ExprId>), LowerError> {
        let mut weight_mod: Option<&Expr> = None;
        let mut mi_mod: Option<ExprId> = None;
        for m in modifiers {
            match m {
                DistModifierAst::Weight(w_ast) => {
                    if weight_mod.is_some() {
                        return Err(LowerError {
                            span,
                            message: "duplicate `weight` modifier on distribution".into(),
                        });
                    }
                    weight_mod = Some(w_ast);
                }
                DistModifierAst::Mi { is_missing } => {
                    if mi_mod.is_some() {
                        return Err(LowerError {
                            span,
                            message: "duplicate `mi` modifier on distribution".into(),
                        });
                    }
                    mi_mod = Some(self.lower_expr(is_missing, caller_scope)?.id);
                }
                DistModifierAst::Trunc { .. } | DistModifierAst::Cens { .. } => {
                    return Err(LowerError {
                        span,
                        message:
                            "`trunc`/`cens` modifiers are not yet supported on custom `dist` definitions"
                                .into(),
                    });
                }
            }
        }
        if mi_mod.is_none()
            && let Some(DistModifier::Mi { is_missing }) =
                self.synthesize_missing_modifier(value_expr, span)
        {
            mi_mod = Some(is_missing);
        }
        if let Some(w_ast) = weight_mod {
            let w = self.lower_expr(w_ast, caller_scope)?;
            let out_ty = Ty {
                dtype: Dtype::Real,
                dims: lp.ty.dims.clone(),
                support: Support::Real,
                stage: w.ty.stage.join(lp.ty.stage),
            };
            lp = self.push_expr(
                ExprKind::Map {
                    op: MapOp::Mul,
                    args: vec![w.id, lp.id],
                },
                out_ty,
                None,
                span,
            );
        }
        if let Some(is_missing) = mi_mod {
            let m_ty = self.expr_info[is_missing.0 as usize].ty.clone();
            let zero = self.push_expr(
                ExprKind::Atom {
                    atom: Atom::Const(Literal::Real(0.0)),
                    dims: Vec::new(),
                },
                Ty::scalar_real(Stage::Static),
                None,
                span,
            );
            let out_ty = Ty {
                stage: m_ty.stage.join(lp.ty.stage),
                ..lp.ty.clone()
            };
            lp = self.push_expr(
                ExprKind::Map {
                    op: MapOp::Select,
                    args: vec![is_missing, zero.id, lp.id],
                },
                out_ty,
                None,
                span,
            );
        }
        Ok((lp, mi_mod))
    }

    fn lower_fn_body(
        &mut self,
        body: &[FnStmt],
        scope: &mut Scope,
        call_span: SourceSpan,
        label: &str,
    ) -> Result<LoweredExpr, LowerError> {
        let mut last_expr = None;
        for stmt in body {
            match stmt {
                FnStmt::Bind { name, value, .. } => {
                    let val = self.lower_expr(value, scope)?;
                    scope.vars.insert(
                        name.clone(),
                        Binding::Expr {
                            id: val.id,
                            missing_mask: val.missing_mask,
                        },
                    );
                }
                FnStmt::Return { value, .. } => {
                    return self.lower_expr(value, scope);
                }
                FnStmt::Expr { value, .. } => {
                    last_expr = Some(self.lower_expr(value, scope)?);
                }
            }
        }
        last_expr.ok_or_else(|| LowerError {
            span: call_span,
            message: format!("body of `{label}` does not produce a return value"),
        })
    }

    fn collect_expr_var_ids(&self, expr_id: ExprId, out: &mut BTreeSet<VarId>) {
        let Some(node) = self.model.exprs.get(expr_id) else {
            return;
        };
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if self
                    .model
                    .var(*vid)
                    .is_some_and(|v| v.kind != VarKind::Local)
                {
                    out.insert(*vid);
                }
            }
            ExprKind::Atom { .. } => {}
            ExprKind::Map { args, .. } | ExprKind::Call { args, .. } => {
                for &a in args {
                    self.collect_expr_var_ids(a, out);
                }
            }
            ExprKind::Reduce { arg, .. } => self.collect_expr_var_ids(*arg, out),
            ExprKind::Gather { source, index, .. } => {
                self.collect_expr_var_ids(*source, out);
                self.collect_expr_var_ids(*index, out);
            }
            ExprKind::Contract { inputs, .. } => {
                for (e, _) in inputs {
                    self.collect_expr_var_ids(*e, out);
                }
            }
            ExprKind::LinOp(op) => {
                let mut child_exprs = Vec::new();
                op.collect_exprs(&mut child_exprs);
                for e in child_exprs {
                    self.collect_expr_var_ids(e, out);
                }
            }
            ExprKind::Scan { init, body, .. } => {
                self.collect_expr_var_ids(*init, out);
                self.collect_expr_var_ids(*body, out);
            }
        }
    }

    fn lower_softmax(
        &mut self,
        args: &[Expr],
        span: SourceSpan,
        scope: &Scope,
    ) -> Result<LoweredExpr, LowerError> {
        if args.len() != 1 {
            return Err(LowerError {
                span,
                message: format!("`softmax` expects 1 argument, got {}", args.len()),
            });
        }
        let v = self.lower_expr(&args[0], scope)?;
        let lse = self.push_expr(
            ExprKind::Reduce {
                op: ReduceOp::LogSumExp,
                arg: v.id,
                dims: v.ty.dims.clone(),
            },
            Ty::scalar_real(v.ty.stage),
            None,
            span,
        );
        let shifted = self.push_expr(
            ExprKind::Map {
                op: MapOp::Sub,
                args: vec![v.id, lse.id],
            },
            Ty {
                dtype: Dtype::Real,
                dims: v.ty.dims.clone(),
                support: Support::Real,
                stage: v.ty.stage,
            },
            None,
            span,
        );
        let out_support = if v.ty.dims.len() == 1 {
            Support::Simplex(v.ty.dims[0])
        } else {
            Support::Real
        };
        Ok(self.push_expr(
            ExprKind::Map {
                op: MapOp::Exp,
                args: vec![shifted.id],
            },
            Ty {
                dtype: Dtype::Real,
                dims: v.ty.dims,
                support: out_support,
                stage: v.ty.stage,
            },
            None,
            span,
        ))
    }

    fn lower_nary_map(
        &mut self,
        name: &str,
        op: MapOp,
        args: &[Expr],
        span: SourceSpan,
        scope: &Scope,
    ) -> Result<LoweredExpr, LowerError> {
        let expected = op.arity();
        if args.len() != expected {
            return Err(LowerError {
                span,
                message: format!("`{name}` expects {expected} arguments, got {}", args.len()),
            });
        }
        let mut arg_ids = Vec::with_capacity(expected);
        let mut stage = Stage::Static;
        let mut out_dims: Vec<DimId> = Vec::new();
        for a in args {
            let lowered = self.lower_expr(a, scope)?;
            stage = stage.join(lowered.ty.stage);
            if !lowered.ty.dims.is_empty()
                && (out_dims.is_empty()
                    || (out_dims.len() < lowered.ty.dims.len()
                        && is_dim_subsequence(&out_dims, &lowered.ty.dims)))
            {
                out_dims.clone_from(&lowered.ty.dims);
            }
            arg_ids.push(lowered.id);
        }
        Ok(self.push_expr(
            ExprKind::Map { op, args: arg_ids },
            Ty {
                dtype: Dtype::Real,
                dims: out_dims,
                support: Support::Real,
                stage,
            },
            None,
            span,
        ))
    }

    fn gather_expr(
        &mut self,
        source: &LoweredExpr,
        dim: DimId,
        axis: usize,
        index: &LoweredExpr,
        span: SourceSpan,
    ) -> LoweredExpr {
        let mut out_dims = source.ty.dims.clone();
        let mut seen = 0usize;
        for (pos, &d) in source.ty.dims.iter().enumerate() {
            if d == dim {
                if seen == axis {
                    out_dims.remove(pos);
                    for (offset, &idx_d) in index.ty.dims.iter().enumerate() {
                        out_dims.insert(pos + offset, idx_d);
                    }
                    break;
                }
                seen += 1;
            }
        }
        let out_support = match &source.ty.support {
            Support::Simplex(sd)
            | Support::Ordered(sd)
            | Support::PositiveOrdered(sd)
            | Support::ZeroSum(sd)
            | Support::UnitVector(sd)
                if out_dims.contains(sd) =>
            {
                source.ty.support.clone()
            }
            Support::CholCorr(sd) | Support::Spd(sd)
                if out_dims.len() >= 2
                    && out_dims[out_dims.len() - 2] == *sd
                    && out_dims[out_dims.len() - 1] == *sd =>
            {
                source.ty.support.clone()
            }
            Support::CholCov(r, c)
                if out_dims.len() >= 2
                    && out_dims[out_dims.len() - 2] == *r
                    && out_dims[out_dims.len() - 1] == *c =>
            {
                source.ty.support.clone()
            }
            Support::Lower(_)
            | Support::Upper(_)
            | Support::Interval(_, _)
            | Support::Finite(_) => source.ty.support.clone(),
            _ => Support::Real,
        };
        let ty = Ty {
            dtype: source.ty.dtype,
            dims: out_dims,
            support: out_support,
            stage: source.ty.stage.join(index.ty.stage),
        };
        self.push_expr(
            ExprKind::Gather {
                source: source.id,
                dim,
                axis,
                index: index.id,
            },
            ty,
            None,
            span,
        )
    }
}

fn lookup_dim(scope: &Scope, name: &str, span: SourceSpan) -> Result<DimId, LowerError> {
    scope.dims.get(name).copied().ok_or_else(|| LowerError {
        span,
        message: format!("unknown dimension `{name}`"),
    })
}

fn expect_dim_arg(expr: &Expr, scope: &Scope) -> Result<DimId, LowerError> {
    if let AstExprKind::Ident(name) = &expr.kind {
        lookup_dim(scope, name, expr.span)
    } else {
        Err(LowerError {
            span: expr.span,
            message: "expected dimension identifier".into(),
        })
    }
}

fn select_gather_dim(
    src_dims: &[DimId],
    idx_ty: &Ty,
    span: SourceSpan,
) -> Result<(DimId, usize), LowerError> {
    if src_dims.is_empty() {
        return Err(LowerError {
            span,
            message: "cannot index into a scalar expression".into(),
        });
    }
    match idx_ty.dtype {
        Dtype::Index(dim) => {
            if src_dims.contains(&dim) {
                Ok((dim, 0))
            } else {
                // Allow Pass 0 `check_model` to report a clean DimMismatch if needed
                Ok((dim, 0))
            }
        }
        Dtype::Int => {
            if let Support::Finite(dim) = idx_ty.support
                && src_dims.contains(&dim)
            {
                return Ok((dim, 0));
            }
            Ok((src_dims[0], 0))
        }
        _ => Ok((src_dims[0], 0)),
    }
}

fn is_dim_subsequence(sub: &[DimId], sup: &[DimId]) -> bool {
    let mut sup_iter = sup.iter();
    sub.iter().all(|d| sup_iter.any(|x| x == d))
}

fn expr_references_any(expr: &Expr, names: &BTreeSet<&str>) -> bool {
    match &expr.kind {
        AstExprKind::Float(_) | AstExprKind::Int(_) | AstExprKind::Bool(_) => false,
        AstExprKind::Ident(id) => names.contains(id.as_str()),
        AstExprKind::Path(segs) => segs.first().is_some_and(|s| names.contains(s.as_str())),
        AstExprKind::Unary { expr, .. } | AstExprKind::Paren(expr) => {
            expr_references_any(expr, names)
        }
        AstExprKind::Binary { lhs, rhs, .. } => {
            expr_references_any(lhs, names) || expr_references_any(rhs, names)
        }
        AstExprKind::Index { base, indices } => {
            expr_references_any(base, names)
                || indices.iter().any(|i| expr_references_any(i, names))
        }
        AstExprKind::Call { args, .. } => args.iter().any(|a| expr_references_any(a, names)),
        AstExprKind::Scan { init, body, .. } => {
            expr_references_any(init, names) || expr_references_any(body, names)
        }
        AstExprKind::UserOde {
            y0,
            t0,
            ts,
            tols,
            rhs,
            ..
        } => {
            expr_references_any(y0, names)
                || expr_references_any(t0, names)
                || expr_references_any(ts, names)
                || tols
                    .as_ref()
                    .is_some_and(|ts_arr| ts_arr.iter().any(|e| expr_references_any(e, names)))
                || expr_references_any(rhs, names)
        }
        AstExprKind::UserAlgebra {
            y_guess,
            tols,
            residual,
            ..
        } => {
            expr_references_any(y_guess, names)
                || tols
                    .as_ref()
                    .is_some_and(|ts_arr| ts_arr.iter().any(|e| expr_references_any(e, names)))
                || expr_references_any(residual, names)
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{ModuleRegistry, compile_source, format_source};
    use numenomics_model::VarKind;

    #[test]
    fn let_local_binding_parses_formats_idempotently_and_marks_internal() {
        let src = r"model local_det[N](x: real[N], y: real[N]) {
    alpha ~ normal(0, 5)
    beta ~ normal(0, 2)
    sigma: positive ~ exponential(1)
    let mu = alpha + beta * x
    slope_twice = 2 * beta
    plate i in N {
        observe y[i] ~ normal(mu[i], sigma)
    }
}
";
        let formatted = format_source(src).expect("format");
        assert!(
            formatted.contains("let mu = alpha + beta * x"),
            "formatted output must keep `let`:\n{formatted}"
        );
        assert!(
            formatted.contains("slope_twice = 2 * beta")
                && !formatted.contains("let slope_twice ="),
            "formatted output must keep public binding without `let`:\n{formatted}"
        );
        assert_eq!(
            format_source(&formatted).expect("reformat"),
            formatted,
            "formatting with `let` must be idempotent"
        );

        let model = compile_source(&formatted, &ModuleRegistry::new(), None).expect("compile");
        let mu = model.var_by_name("mu").expect("mu var");
        assert_eq!(mu.kind, VarKind::Deterministic);
        assert!(mu.internal, "`let mu` must set VarDecl::internal = true");

        let slope_twice = model.var_by_name("slope_twice").expect("slope_twice var");
        assert_eq!(slope_twice.kind, VarKind::Deterministic);
        assert!(
            !slope_twice.internal,
            "public binding must keep VarDecl::internal = false"
        );

        // Changing `let mu` to public `mu` must produce a distinct Model content hash.
        let public_src = formatted.replace("let mu =", "mu =");
        let public_model =
            compile_source(&public_src, &ModuleRegistry::new(), None).expect("compile public");
        assert_ne!(
            model.content_hash(),
            public_model.content_hash(),
            "internal vs public deterministic visibility must be reflected in Model::content_hash()"
        );
    }

    #[test]
    fn contextual_let_still_allows_identifier_named_let() {
        let src = r"model legacy_let() {
    let ~ normal(0, 1)
    emit twice = 2 * let
}
";
        let model = compile_source(src, &ModuleRegistry::new(), None).expect("compile");
        let v = model.var_by_name("let").expect("param named `let`");
        assert_eq!(v.kind, VarKind::Param);
        assert!(!v.internal);
    }
}

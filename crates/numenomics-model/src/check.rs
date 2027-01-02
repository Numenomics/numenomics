//! Pass 0 static verifier: strict dimension, stage, support, and plate checking.
//!
//! Enforces RFC §8 non-negotiable rules at compile time:
//! - Strict `DimId`-identity broadcasting (rejects positional or equal-size mismatches).
//! - Forbids reading numeric index values of `DimKind::Set` dimensions (symmetry by typing).
//! - Requires `DimKind::Seq` for `Scan`.
//! - Requires every `Observed` factor to consume its declared plate dimensions exactly.
//! - Rejects cyclic `Support` bound dependencies and stage violations (`Static < Data < Param < Draw`).

use crate::expr::{
    Atom, CIRCULANT_GP_WHITEN_KERNEL, DensityKernel, ExprKind, ExprStore,
    HELMERT_COLLAPSED_PRIOR_KERNEL, HELMERT_ZERO_MEAN_PRIOR_KERNEL, LinOp, LinalgKernel, Literal,
    MATRIX_INVERSE_KERNEL, MapOp, PARTIAL_CENTER_FWD_KERNEL, PARTIAL_CENTER_PRIOR_KERNEL,
    QR_THIN_Q_KERNEL, QR_THIN_R_KERNEL, SCATTER_KERNEL, ScanOutput, THIN_QR_LOG_ABS_DET_INV_KERNEL,
    THIN_QR_Q_AST_KERNEL, THIN_QR_R_AST_INV_KERNEL, VEC_LIKE_KERNEL, is_ode_kernel,
    ode_kernel_accepts_tol, parse_user_algebra_kernel, parse_user_ode_kernel,
};
use crate::factor::{DistFamily, DistModifier, Factor, FactorKind, FactorRole, PotentialRole};
use crate::model::{Model, VarKind};
use crate::span::SourceSpan;
use crate::types::{DimId, DimKind, Dtype, ExprId, Stage, Support, Ty, VarId};
use std::collections::{BTreeMap, BTreeSet};
use thiserror::Error;

/// Static validation error with exact source provenance.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{kind} at {span}: {message}")]
pub struct CheckError {
    /// Category of static error.
    pub kind: CheckErrorKind,
    /// Source span of the offending IR node.
    pub span: SourceSpan,
    /// Actionable diagnostic message.
    pub message: String,
    /// Optional structured single-line JSON counterexample (e.g. `N30` guard diagnostics).
    pub counterexample_json: Option<String>,
}

impl CheckError {
    /// Formats this diagnostic as single-line `goals.lyr`-style JSON.
    #[must_use]
    pub fn to_json(&self) -> String {
        if let Some(json) = &self.counterexample_json {
            return json.clone();
        }
        format!(
            "{{\"status\":\"refused\",\"kind\":\"{}\",\"message\":\"{}\"}}",
            self.kind,
            escape_json_str(&self.message),
        )
    }
}

/// Classification of static model-checking errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CheckErrorKind {
    /// Referenced `DimId`, `VarId`, or `ExprId` does not exist.
    UnknownRef,
    /// Duplicate dimension or variable name.
    DuplicateName,
    /// Forbidden broadcasting across distinct `DimId`s (even if equal size).
    DimMismatch,
    /// Illegal attempt to read the numeric index of a `DimKind::Set` dimension.
    SetIndexRead,
    /// `Scan` or sequence-only operation applied to a non-`Seq` dimension.
    ExpectedSeqDim,
    /// Nested dimension `IndexMap` mismatch.
    InvalidNestedDim,
    /// Evaluation stage ordering violation (`Static < Data < Param < Draw`).
    StageViolation,
    /// Cyclic dependency among variable `Support` bound expressions.
    CyclicSupport,
    /// Type or dtype mismatch (e.g., non-bool condition in `Select`).
    TypeMismatch,
    /// Distribution arity or argument shape/support mismatch.
    InvalidDist,
    /// `observe` or latent factor failed to consume declared plate dims exactly.
    PlateMismatch,
    /// Invalid `Contract` axis labeling or `DimId` conflict.
    InvalidContract,
    /// Invalid `Gather` target dimension or index type.
    InvalidGather,
    /// Invalid `Reduce` dimension list.
    InvalidReduce,
    /// Invalid `LinOp` shape or dimension specification.
    InvalidLinOp,
    /// Sequence index arithmetic may go negative without a dominating guard fact (`N30`).
    UnguardedIndex,
}

impl std::fmt::Display for CheckErrorKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

/// Verified model wrapper carrying inferred static types for every expression node.
#[derive(Debug, Clone)]
pub struct CheckedModel<'a> {
    model: &'a Model,
    expr_types: Vec<Ty>,
}

impl<'a> CheckedModel<'a> {
    /// Underlying immutable [`Model`].
    #[must_use]
    pub const fn model(&self) -> &'a Model {
        self.model
    }

    /// Inferred static [`Ty`] for an expression node.
    #[must_use]
    pub fn expr_ty(&self, id: ExprId) -> Option<&Ty> {
        self.expr_types.get(id.0 as usize)
    }
}

/// Runs Pass 0 static dim, stage, support, and plate validation on `model`.
///
/// # Errors
/// Returns all detected [`CheckError`] diagnostics if the model violates any
/// static typing, staging, broadcasting, support, or plate invariant.
pub fn check_model(model: &Model) -> Result<CheckedModel<'_>, Vec<CheckError>> {
    let mut checker = Checker::new(model);
    checker.run();
    if checker.errors.is_empty() {
        Ok(CheckedModel {
            model,
            expr_types: checker.expr_types,
        })
    } else {
        Err(checker.errors)
    }
}

struct Checker<'a> {
    model: &'a Model,
    expr_types: Vec<Ty>,
    expr_visited: Vec<bool>,
    expr_in_progress: Vec<bool>,
    /// Flow-sensitive lower-bound refinements `dim >= k` active inside guarded `Select` branches.
    dim_lower_bounds: BTreeMap<DimId, i64>,
    errors: Vec<CheckError>,
}

impl<'a> Checker<'a> {
    fn new(model: &'a Model) -> Self {
        let n = model.exprs.len();
        Self {
            model,
            expr_types: vec![Ty::scalar_real(Stage::Static); n],
            expr_visited: vec![false; n],
            expr_in_progress: vec![false; n],
            dim_lower_bounds: BTreeMap::new(),
            errors: Vec::new(),
        }
    }

    fn err(&mut self, kind: CheckErrorKind, span: SourceSpan, message: impl Into<String>) {
        self.err_with_counterexample(kind, span, message, None);
    }

    fn err_with_counterexample(
        &mut self,
        kind: CheckErrorKind,
        span: SourceSpan,
        message: impl Into<String>,
        counterexample_json: Option<String>,
    ) {
        self.errors.push(CheckError {
            kind,
            span,
            message: message.into(),
            counterexample_json,
        });
    }

    fn dim_lower_bound(&self, dim: DimId, active_plates: &[DimId]) -> Option<i64> {
        if let Some(&refined) = self.dim_lower_bounds.get(&dim) {
            return Some(refined);
        }
        let is_seq = matches!(self.model.dim(dim).map(|d| &d.kind), Some(DimKind::Seq));
        (is_seq && active_plates.contains(&dim)).then_some(0)
    }

    fn run(&mut self) {
        self.check_dims();
        self.check_vars_and_supports();
        self.check_support_acyclicity();
        self.check_factors();
        self.check_emits();
    }

    fn check_dims(&mut self) {
        let mut names = BTreeSet::new();
        for dim in &self.model.dims {
            if !names.insert(dim.name.clone()) {
                self.err(
                    CheckErrorKind::DuplicateName,
                    dim.span,
                    format!("duplicate dimension name `{}`", dim.name),
                );
            }
            if let DimKind::Nested { parent, map } = &dim.kind {
                if self.model.dim(*parent).is_none() {
                    self.err(
                        CheckErrorKind::InvalidNestedDim,
                        dim.span,
                        format!(
                            "nested dim `{}` references unknown parent {:?}",
                            dim.name, parent
                        ),
                    );
                }
                if map.domain != dim.id || map.codomain != *parent {
                    self.err(
                        CheckErrorKind::InvalidNestedDim,
                        dim.span,
                        format!(
                            "nested dim `{}` index map domain/codomain mismatch",
                            dim.name
                        ),
                    );
                }
                match self.model.var(map.var) {
                    None => self.err(
                        CheckErrorKind::UnknownRef,
                        dim.span,
                        format!(
                            "nested dim `{}` references unknown index map var {:?}",
                            dim.name, map.var
                        ),
                    ),
                    Some(v) => {
                        if v.ty.dtype != Dtype::Index(*parent) || v.ty.dims != [dim.id] {
                            self.err(
                                CheckErrorKind::InvalidNestedDim,
                                v.span,
                                format!(
                                    "index map `{}` must have type Index({:?})[{:?}]",
                                    v.name, parent, dim.id
                                ),
                            );
                        }
                    }
                }
            }
        }
    }

    fn check_vars_and_supports(&mut self) {
        let mut names = BTreeSet::new();
        for var in &self.model.vars {
            if var.kind != VarKind::Local && !names.insert(var.name.clone()) {
                self.err(
                    CheckErrorKind::DuplicateName,
                    var.span,
                    format!("duplicate variable name `{}`", var.name),
                );
            }
            for &d in &var.ty.dims {
                if self.model.dim(d).is_none() {
                    self.err(
                        CheckErrorKind::UnknownRef,
                        var.span,
                        format!("variable `{}` references unknown dim {:?}", var.name, d),
                    );
                }
            }
            // Validate declared stage matches VarKind
            match var.kind {
                VarKind::Data if var.ty.stage > Stage::Data => {
                    self.err(
                        CheckErrorKind::StageViolation,
                        var.span,
                        format!(
                            "data variable `{}` cannot have stage {:?}",
                            var.name, var.ty.stage
                        ),
                    );
                }
                VarKind::Param if var.ty.stage != Stage::Param => {
                    self.err(
                        CheckErrorKind::StageViolation,
                        var.span,
                        format!("parameter `{}` must have Param stage", var.name),
                    );
                }
                VarKind::Deterministic if var.ty.stage == Stage::Draw => {
                    self.err(
                        CheckErrorKind::StageViolation,
                        var.span,
                        format!(
                            "deterministic variable `{}` cannot depend on Draw-stage expressions (`*_rng` is only valid inside `emit`)",
                            var.name
                        ),
                    );
                }
                _ => {}
            }
            // Validate support dims and bound expressions
            self.check_support(
                &var.ty.support,
                &var.ty.dims,
                var.ty.stage,
                var.span,
                &var.name,
            );

            // Validate deterministic initializer expression
            if let Some(init_id) = var.init {
                let init_ty = self.infer_expr(init_id, &[], false);
                if init_ty.stage > var.ty.stage {
                    self.err(
                        CheckErrorKind::StageViolation,
                        var.span,
                        format!(
                            "initializer for `{}` has stage {:?}, exceeding declared stage {:?}",
                            var.name, init_ty.stage, var.ty.stage
                        ),
                    );
                }
                if (init_ty.dtype == Dtype::Bool) != (var.ty.dtype == Dtype::Bool) {
                    self.err(
                        CheckErrorKind::TypeMismatch,
                        var.span,
                        format!(
                            "initializer for `{}` has dtype {:?}, incompatible with declared dtype {:?}",
                            var.name, init_ty.dtype, var.ty.dtype
                        ),
                    );
                }
                if !dims_equal(&init_ty.dims, &var.ty.dims) {
                    let msg = if is_transposed_dims(&init_ty.dims, &var.ty.dims) {
                        format!(
                            "transposed initializer dims {:?} do not match declared dims {:?} for `{}`",
                            init_ty.dims, var.ty.dims, var.name
                        )
                    } else {
                        format!(
                            "initializer dims {:?} do not match declared dims {:?} for `{}`",
                            init_ty.dims, var.ty.dims, var.name
                        )
                    };
                    self.err(CheckErrorKind::DimMismatch, var.span, msg);
                }
            }
        }
    }

    fn check_support(
        &mut self,
        support: &Support,
        var_dims: &[DimId],
        var_stage: Stage,
        span: SourceSpan,
        var_name: &str,
    ) {
        match *support {
            Support::Real => {}
            Support::Lower(e) | Support::Upper(e) => {
                self.check_support_bound(e, var_dims, var_stage, span, var_name);
            }
            Support::Interval(lo, hi) => {
                for bound in [lo, hi] {
                    self.check_support_bound(bound, var_dims, var_stage, span, var_name);
                }
            }
            Support::Ordered(d)
            | Support::PositiveOrdered(d)
            | Support::Simplex(d)
            | Support::ZeroSum(d)
            | Support::UnitVector(d) => {
                if self.model.dim(d).is_none() {
                    self.err(
                        CheckErrorKind::UnknownRef,
                        span,
                        format!("support for `{var_name}` references unknown dim {d:?}"),
                    );
                } else if var_dims.last() != Some(&d) {
                    self.err(
                        CheckErrorKind::DimMismatch,
                        span,
                        format!(
                            "support {support:?} for `{var_name}` requires trailing dim {d:?}, got {var_dims:?}"
                        ),
                    );
                }
            }
            Support::CholCorr(d) | Support::Spd(d) => {
                if self.model.dim(d).is_none() {
                    self.err(
                        CheckErrorKind::UnknownRef,
                        span,
                        format!("matrix support for `{var_name}` references unknown dim {d:?}"),
                    );
                } else if var_dims.len() < 2
                    || var_dims[var_dims.len() - 2] != d
                    || var_dims[var_dims.len() - 1] != d
                {
                    self.err(
                        CheckErrorKind::DimMismatch,
                        span,
                        format!(
                            "matrix support {support:?} for `{var_name}` requires trailing dims [{d:?}, {d:?}], got {var_dims:?}"
                        ),
                    );
                }
            }
            Support::CholCov(r, c) => {
                if self.model.dim(r).is_none() || self.model.dim(c).is_none() {
                    self.err(
                        CheckErrorKind::UnknownRef,
                        span,
                        format!(
                            "matrix support for `{var_name}` references unknown dim ({r:?}, {c:?})"
                        ),
                    );
                } else if var_dims.len() < 2
                    || var_dims[var_dims.len() - 2] != r
                    || var_dims[var_dims.len() - 1] != c
                {
                    self.err(
                        CheckErrorKind::DimMismatch,
                        span,
                        format!(
                            "matrix support {support:?} for `{var_name}` requires trailing dims [{r:?}, {c:?}], got {var_dims:?}"
                        ),
                    );
                }
            }
            Support::Finite(d) => {
                if self.model.dim(d).is_none() {
                    self.err(
                        CheckErrorKind::UnknownRef,
                        span,
                        format!("Finite support for `{var_name}` references unknown dim {d:?}"),
                    );
                }
            }
        }
    }

    /// Checks one support bound of `var_name`.
    ///
    /// A bound is one number per element of the variable, so it may index data by the plates the
    /// variable is declared under, as in `x[m]: interval(lo[m], hi[m])`, and must be a scalar
    /// once indexed: `lo[m]` with `lo: real[M, K]` still has an axis `K` and is rejected.
    fn check_support_bound(
        &mut self,
        bound: ExprId,
        var_dims: &[DimId],
        var_stage: Stage,
        span: SourceSpan,
        var_name: &str,
    ) {
        let ty = self.infer_expr(bound, var_dims, false);
        if ty.dtype != Dtype::Real && ty.dtype != Dtype::Int {
            self.err(
                CheckErrorKind::TypeMismatch,
                span,
                format!("support bound for `{var_name}` must be numeric"),
            );
        }
        if ty.stage > var_stage {
            self.err(
                CheckErrorKind::StageViolation,
                span,
                format!("support bound for `{var_name}` exceeds variable stage"),
            );
        }
        if !ty.dims.is_empty() {
            let broadcast_ok =
                combine_dims_strict(&ty.dims, var_dims).is_ok_and(|combined| combined == var_dims);
            if !broadcast_ok {
                let names: Vec<&str> = ty
                    .dims
                    .iter()
                    .map(|&d| self.model.dim(d).map_or("?", |dim| dim.name.as_str()))
                    .collect();
                let message = format!(
                    "support bound for `{var_name}` must be a scalar or broadcastable to variable dims, \
                     but it still has dims [{}]; index every extra one of them",
                    names.join(", ")
                );
                self.err(CheckErrorKind::DimMismatch, span, message);
            }
        }
    }

    /// Ensures parameter-dependent support bounds form a DAG (RFC §8 Rule 1).
    fn check_support_acyclicity(&mut self) {
        let mut deps: BTreeMap<VarId, BTreeSet<VarId>> = BTreeMap::new();
        for var in &self.model.vars {
            let mut referenced = BTreeSet::new();
            for expr_id in var.ty.support.bound_exprs() {
                self.collect_expr_vars(expr_id, &mut referenced);
            }
            deps.insert(var.id, referenced);
        }

        // Standard 3-color DFS cycle detection: 0 = unvisited, 1 = visiting, 2 = done
        let mut state: BTreeMap<VarId, u8> = BTreeMap::new();
        let var_ids: Vec<VarId> = self.model.vars.iter().map(|v| v.id).collect();
        for vid in var_ids {
            if state.get(&vid).copied().unwrap_or(0) == 0 && has_cycle(vid, &deps, &mut state) {
                let span = self
                    .model
                    .var(vid)
                    .map_or(SourceSpan::SYNTHETIC, |v| v.span);
                let name = self.model.var(vid).map_or("?", |v| v.name.as_str());
                self.err(
                    CheckErrorKind::CyclicSupport,
                    span,
                    format!("cyclic support bound dependency involving `{name}`"),
                );
            }
        }
    }

    fn collect_expr_vars(&self, expr_id: ExprId, out: &mut BTreeSet<VarId>) {
        let Some(node) = self.model.exprs.get(expr_id) else {
            return;
        };
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                out.insert(*vid);
            }
            ExprKind::Atom { .. } => {}
            ExprKind::Map { args, .. } | ExprKind::Call { args, .. } => {
                for &a in args {
                    self.collect_expr_vars(a, out);
                }
            }
            ExprKind::Reduce { arg, .. } => self.collect_expr_vars(*arg, out),
            ExprKind::Gather { source, index, .. } => {
                self.collect_expr_vars(*source, out);
                self.collect_expr_vars(*index, out);
            }
            ExprKind::Contract { inputs, .. } => {
                for (e, _) in inputs {
                    self.collect_expr_vars(*e, out);
                }
            }
            ExprKind::LinOp(op) => {
                let mut child_exprs = Vec::new();
                op.collect_exprs(&mut child_exprs);
                for e in child_exprs {
                    self.collect_expr_vars(e, out);
                }
            }
            ExprKind::Scan { init, body, .. } => {
                self.collect_expr_vars(*init, out);
                self.collect_expr_vars(*body, out);
            }
        }
    }

    fn check_factors(&mut self) {
        let mut seen_factor_ids = BTreeSet::new();
        for factor in &self.model.factors {
            if !seen_factor_ids.insert(factor.id) {
                self.err(
                    CheckErrorKind::DuplicateName,
                    factor.span,
                    format!("duplicate factor id {:?}", factor.id),
                );
            }
            let mut seen_plates = BTreeSet::new();
            for &p in &factor.plates {
                if self.model.dim(p).is_none() {
                    self.err(
                        CheckErrorKind::UnknownRef,
                        factor.span,
                        format!("factor {:?} references unknown plate dim {p:?}", factor.id),
                    );
                } else if !seen_plates.insert(p) {
                    let dim_name = self.model.dim(p).map_or("?", |d| d.name.as_str());
                    self.err(
                        CheckErrorKind::PlateMismatch,
                        factor.span,
                        format!(
                            "factor {:?} has duplicate plate dimension `{dim_name}` ({p:?}); nested plates over the same DimId are forbidden because plate indices are keyed by DimId (declare a distinct dimension or vectorize)",
                            factor.id
                        ),
                    );
                }
            }
            self.check_factor(factor);
        }
    }

    fn check_factor(&mut self, factor: &Factor) {
        match &factor.kind {
            FactorKind::Dist {
                family,
                value,
                args,
                role,
            } => {
                self.check_dist_factor(factor, *family, *value, args, *role);
                if let Some(modifier) = &factor.modifier {
                    self.check_dist_modifier(factor, *family, modifier);
                }
            }
            FactorKind::LogQuad {
                block,
                precision,
                linear,
                constant,
            } => self.check_logquad_factor(factor, block, precision, *linear, *constant),
            FactorKind::Table {
                finite_vars,
                logits,
            } => self.check_table_factor(factor, finite_vars, *logits),
            FactorKind::Potential { expr, scope, role } => {
                self.check_potential_factor(factor, *expr, scope, *role);
            }
        }
        if !matches!(factor.kind, FactorKind::Dist { .. })
            && let Some(modifier) = &factor.modifier
        {
            self.err(
                CheckErrorKind::InvalidDist,
                factor.span,
                format!("distribution modifier {modifier:?} is only valid on Dist factors"),
            );
        }
    }

    fn check_potential_factor(
        &mut self,
        factor: &Factor,
        expr: ExprId,
        scope: &[VarId],
        role: PotentialRole,
    ) {
        for &vid in scope {
            if self.model.var(vid).is_none() {
                self.err(
                    CheckErrorKind::UnknownRef,
                    factor.span,
                    format!("Potential scope references unknown variable {vid:?}"),
                );
            }
        }
        let ty = self.infer_expr(expr, &factor.plates, false);
        if ty.stage == Stage::Draw {
            self.err(
                CheckErrorKind::StageViolation,
                factor.span,
                "Potential factor cannot depend on Draw-stage expressions",
            );
        }
        if !ty.dims.is_empty() {
            self.err(
                CheckErrorKind::PlateMismatch,
                factor.span,
                format!(
                    "Potential expr must be scalar within enclosing plates {:?}, got leftover dims {:?} (index all remaining dimensions or reduce with `sum(...)`)",
                    factor.plates, ty.dims
                ),
            );
        }
        if let PotentialRole::Prior { target, .. } | PotentialRole::FlatPrior { target } = role {
            match self.model.var(target) {
                None => {
                    self.err(
                        CheckErrorKind::UnknownRef,
                        factor.span,
                        format!("Potential prior target references unknown variable {target:?}"),
                    );
                }
                Some(v) => {
                    for &p in &factor.plates {
                        if !v.ty.dims.contains(&p) {
                            self.err(
                                CheckErrorKind::PlateMismatch,
                                factor.span,
                                format!(
                                    "latent prior for `{}` does not consume declared plate dim {p:?}",
                                    v.name
                                ),
                            );
                        }
                    }
                }
            }
        }
        if let PotentialRole::Observed { is_missing, value } = role {
            if let Some(miss) = is_missing {
                self.check_mi_indicator(factor, miss);
            }
            if let Some(val_id) = value {
                let val_ty = self.infer_expr(val_id, &factor.plates, false);
                if val_ty.stage > Stage::Data {
                    self.err(
                        CheckErrorKind::StageViolation,
                        factor.span,
                        format!(
                            "observed value in custom distribution must be Static or Data stage, got {:?}",
                            val_ty.stage
                        ),
                    );
                }
                if !factor.plates.is_empty() {
                    let mut consumed = BTreeSet::new();
                    self.collect_plate_uses(val_id, &mut consumed);
                    for &p in &factor.plates {
                        if !consumed.contains(&p) {
                            self.err(
                                CheckErrorKind::PlateMismatch,
                                factor.span,
                                format!(
                                    "observed custom distribution does not consume declared plate dim {p:?}"
                                ),
                            );
                        }
                    }
                }
            }
        }
    }

    fn check_mi_indicator(&mut self, factor: &Factor, is_missing: ExprId) {
        let m_ty = self.infer_expr(is_missing, &factor.plates, false);
        if m_ty.dtype != Dtype::Bool {
            self.err(
                CheckErrorKind::TypeMismatch,
                factor.span,
                format!("`mi` indicator must have dtype Bool, got {:?}", m_ty.dtype),
            );
        }
        if m_ty.stage > Stage::Data {
            self.err(
                CheckErrorKind::StageViolation,
                factor.span,
                format!(
                    "`mi` indicator must be Static or Data stage, got {:?}",
                    m_ty.stage
                ),
            );
        }
        if !m_ty.dims.is_empty() {
            self.err(
                CheckErrorKind::DimMismatch,
                factor.span,
                format!(
                    "`mi` indicator has unconsumed dims {:?} outside plates {:?}",
                    m_ty.dims, factor.plates
                ),
            );
        }
    }

    fn check_logquad_factor(
        &mut self,
        factor: &Factor,
        block: &[VarId],
        precision: &LinOp,
        linear: ExprId,
        constant: ExprId,
    ) {
        for &vid in block {
            if self.model.var(vid).is_none() {
                self.err(
                    CheckErrorKind::UnknownRef,
                    factor.span,
                    format!("LogQuad references unknown variable {vid:?}"),
                );
            }
        }
        self.check_linop(precision, &factor.plates, factor.span);
        let lin_ty = self.infer_expr(linear, &factor.plates, false);
        let const_ty = self.infer_expr(constant, &factor.plates, false);
        if lin_ty.stage == Stage::Draw || const_ty.stage == Stage::Draw {
            self.err(
                CheckErrorKind::StageViolation,
                factor.span,
                "LogQuad factor cannot depend on Draw-stage expressions",
            );
        }
    }

    fn check_table_factor(&mut self, factor: &Factor, finite_vars: &[VarId], logits: ExprId) {
        for &vid in finite_vars {
            match self.model.var(vid) {
                None => self.err(
                    CheckErrorKind::UnknownRef,
                    factor.span,
                    format!("Table references unknown variable {vid:?}"),
                ),
                Some(v) if !v.ty.support.is_finite() => self.err(
                    CheckErrorKind::TypeMismatch,
                    factor.span,
                    format!("Table variable `{}` must have Finite support", v.name),
                ),
                Some(_) => {}
            }
        }
        let ty = self.infer_expr(logits, &factor.plates, false);
        if ty.stage == Stage::Draw {
            self.err(
                CheckErrorKind::StageViolation,
                factor.span,
                "Table logits cannot depend on Draw-stage expressions",
            );
        }
    }

    #[allow(clippy::too_many_lines)]
    fn check_dist_modifier(
        &mut self,
        factor: &Factor,
        family: DistFamily,
        modifier: &DistModifier,
    ) {
        let mut leaves = Vec::new();
        modifier.visit(&mut |m| leaves.push(m));
        if leaves.is_empty() {
            self.err(
                CheckErrorKind::InvalidDist,
                factor.span,
                "empty distribution modifier chain",
            );
            return;
        }
        let (mut has_trunc, mut has_cens, mut has_mi, mut has_weight) =
            (false, false, false, false);
        for leaf in leaves {
            match leaf {
                DistModifier::Trunc(_) => {
                    if has_trunc {
                        self.err(
                            CheckErrorKind::InvalidDist,
                            factor.span,
                            "duplicate `trunc` modifier on distribution",
                        );
                    }
                    has_trunc = true;
                }
                DistModifier::Cens(_) => {
                    if has_cens {
                        self.err(
                            CheckErrorKind::InvalidDist,
                            factor.span,
                            "duplicate `cens` modifier on distribution",
                        );
                    }
                    has_cens = true;
                }
                DistModifier::Mi { .. } => {
                    if has_mi {
                        self.err(
                            CheckErrorKind::InvalidDist,
                            factor.span,
                            "duplicate `mi` modifier on distribution",
                        );
                    }
                    has_mi = true;
                }
                DistModifier::Weight(_) => {
                    if has_weight {
                        self.err(
                            CheckErrorKind::InvalidDist,
                            factor.span,
                            "duplicate `weight` modifier on distribution",
                        );
                    }
                    has_weight = true;
                }
                DistModifier::Chain(_) => unreachable!(),
            }
            self.check_single_dist_modifier(factor, family, leaf);
        }
        if has_trunc && has_cens {
            self.err(
                CheckErrorKind::InvalidDist,
                factor.span,
                "`trunc` and `cens` modifiers cannot be combined on the same factor",
            );
        }
    }

    #[allow(clippy::too_many_lines)]
    fn check_single_dist_modifier(
        &mut self,
        factor: &Factor,
        family: DistFamily,
        modifier: &DistModifier,
    ) {
        match modifier {
            DistModifier::Trunc(bounds) | DistModifier::Cens(bounds) => {
                let label = if matches!(modifier, DistModifier::Trunc(_)) {
                    "trunc"
                } else {
                    "cens"
                };
                if family.event_rank() != 0 {
                    self.err(
                        CheckErrorKind::InvalidDist,
                        factor.span,
                        format!(
                            "`{label}` modifier is only supported on scalar distributions, got `{}`",
                            family.as_str()
                        ),
                    );
                }
                if bounds.lo.is_none() && bounds.hi.is_none() {
                    self.err(
                        CheckErrorKind::InvalidDist,
                        factor.span,
                        format!("`{label}(_, _)` must specify at least one bound"),
                    );
                }
                for b_id in bounds.exprs() {
                    let b_ty = self.infer_expr(b_id, &factor.plates, false);
                    if b_ty.dtype != Dtype::Real && b_ty.dtype != Dtype::Int {
                        self.err(
                            CheckErrorKind::TypeMismatch,
                            factor.span,
                            format!("`{label}` bound must be real or int, got {:?}", b_ty.dtype),
                        );
                    }
                    if b_ty.stage == Stage::Draw {
                        self.err(
                            CheckErrorKind::StageViolation,
                            factor.span,
                            format!("`{label}` bound cannot reference Draw-stage values"),
                        );
                    }
                    if !b_ty.dims.is_empty() {
                        self.err(
                            CheckErrorKind::DimMismatch,
                            factor.span,
                            format!(
                                "`{label}` bound has unconsumed dims {:?} outside plates {:?}",
                                b_ty.dims, factor.plates
                            ),
                        );
                    }
                }
            }
            DistModifier::Mi { is_missing } => self.check_mi_indicator(factor, *is_missing),
            DistModifier::Weight(w) => {
                let w_ty = self.infer_expr(*w, &factor.plates, false);
                if w_ty.dtype != Dtype::Real && w_ty.dtype != Dtype::Int {
                    self.err(
                        CheckErrorKind::TypeMismatch,
                        factor.span,
                        format!("`weight` must be real or int, got {:?}", w_ty.dtype),
                    );
                }
                if w_ty.stage == Stage::Draw {
                    self.err(
                        CheckErrorKind::StageViolation,
                        factor.span,
                        "`weight` cannot reference Draw-stage values",
                    );
                }
                if !w_ty.dims.is_empty() {
                    self.err(
                        CheckErrorKind::DimMismatch,
                        factor.span,
                        format!(
                            "`weight` has unconsumed dims {:?} outside plates {:?}",
                            w_ty.dims, factor.plates
                        ),
                    );
                }
            }
            DistModifier::Chain(_) => unreachable!(),
        }
    }

    #[allow(clippy::too_many_lines)]
    fn check_dist_factor(
        &mut self,
        factor: &Factor,
        family: DistFamily,
        value: ExprId,
        args: &[ExprId],
        role: FactorRole,
    ) {
        if args.len() != family.arity() {
            self.err(
                CheckErrorKind::InvalidDist,
                factor.span,
                format!(
                    "distribution `{}` expects {} argument(s), got {}",
                    family.as_str(),
                    family.arity(),
                    args.len()
                ),
            );
            return;
        }

        let val_ty = self.infer_expr(value, &factor.plates, false);
        let arg_tys: Vec<Ty> = args
            .iter()
            .map(|&a| self.infer_expr(a, &factor.plates, false))
            .collect();

        // Stage checks: Draw stage is forbidden inside density factors
        if val_ty.stage == Stage::Draw || arg_tys.iter().any(|t| t.stage == Stage::Draw) {
            self.err(
                CheckErrorKind::StageViolation,
                factor.span,
                format!(
                    "distribution `{}` cannot reference Draw-stage values",
                    family.as_str()
                ),
            );
        }

        match role {
            FactorRole::Observed => {
                if val_ty.stage > Stage::Data {
                    self.err(
                        CheckErrorKind::StageViolation,
                        factor.span,
                        format!(
                            "observed value in `{}` must be Static or Data stage, got {:?}",
                            family.as_str(),
                            val_ty.stage
                        ),
                    );
                }
            }
            FactorRole::Latent => {
                if val_ty.stage != Stage::Param {
                    self.err(
                        CheckErrorKind::StageViolation,
                        factor.span,
                        format!(
                            "latent value in `{}` must be Param stage, got {:?}",
                            family.as_str(),
                            val_ty.stage
                        ),
                    );
                }
            }
        }

        // Plate consumption check (RFC §8 Rule 4):
        // Inside `plates`, `value` is already evaluated per plate instance (via `PlateIndex`),
        // so `val_ty.dims` must match the distribution's intrinsic event rank directly.
        let expected_event_rank = family.event_rank();
        let allow_2d_kron_mv_normal = matches!(
            family,
            DistFamily::MvNormal | DistFamily::MvNormalChol | DistFamily::MvNormalPrec
        ) && val_ty.dims.len() == 2
            && arg_tys.get(1).is_some_and(|cov_ty| cov_ty.dims.len() == 4);
        if val_ty.dims.len() != expected_event_rank && !allow_2d_kron_mv_normal {
            self.err(
                CheckErrorKind::PlateMismatch,
                factor.span,
                format!(
                    "`{}` ({role:?}) value has event dims {:?} under plates {:?}, expected event rank {}",
                    family.as_str(),
                    val_ty.dims,
                    factor.plates,
                    expected_event_rank
                ),
            );
        }

        // Verify every declared plate is actually consumed by value (both Observed and Latent
        // factors; an unindexed latent prior inside `plate` would silently over-count by |Dim|x).
        if !factor.plates.is_empty() {
            let mut consumed = BTreeSet::new();
            self.collect_plate_uses(value, &mut consumed);
            let role_label = match role {
                FactorRole::Observed => "observed",
                FactorRole::Latent => "latent",
            };
            for &p in &factor.plates {
                if !consumed.contains(&p) {
                    self.err(
                        CheckErrorKind::PlateMismatch,
                        factor.span,
                        format!(
                            "{role_label} `{}` does not consume declared plate dim {:?}",
                            family.as_str(),
                            p
                        ),
                    );
                }
            }
        }

        // Check argument dimensions against distribution event dims
        match family {
            DistFamily::Categorical | DistFamily::CategoricalLogit => {
                if arg_tys[0].dims.len() != 1 {
                    self.err(
                        CheckErrorKind::InvalidDist,
                        factor.span,
                        format!(
                            "`{}` parameter must have 1 category dimension, got {:?}",
                            family.as_str(),
                            arg_tys[0].dims
                        ),
                    );
                }
                if let Support::Finite(fin_dim) = val_ty.support
                    && arg_tys[0].dims.len() == 1
                    && arg_tys[0].dims[0] != fin_dim
                {
                    self.err(
                        CheckErrorKind::DimMismatch,
                        factor.span,
                        format!(
                            "`{}` finite latent dim {:?} does not match category param dim {:?}",
                            family.as_str(),
                            fin_dim,
                            arg_tys[0].dims[0]
                        ),
                    );
                }
            }
            DistFamily::Dirichlet
            | DistFamily::Multinomial
            | DistFamily::MultinomialLogit
            | DistFamily::DirichletMultinomial => {
                if val_ty.dims != arg_tys[0].dims {
                    self.err(
                        CheckErrorKind::DimMismatch,
                        factor.span,
                        format!(
                            "`{}` value event dims {:?} != parameter dims {:?}",
                            family.as_str(),
                            val_ty.dims,
                            arg_tys[0].dims
                        ),
                    );
                }
            }
            DistFamily::OrderedLogistic
            | DistFamily::OrderedProbit
            | DistFamily::OrderedSratio
            | DistFamily::OrderedCratio
            | DistFamily::OrderedAcat => {
                if !arg_tys[0].dims.is_empty() {
                    self.err(
                        CheckErrorKind::DimMismatch,
                        factor.span,
                        format!(
                            "`{}` linear predictor `eta` must be scalar within plates, got {:?}",
                            family.as_str(),
                            arg_tys[0].dims
                        ),
                    );
                }
                if arg_tys[1].dims.len() != 1 {
                    self.err(
                        CheckErrorKind::InvalidDist,
                        factor.span,
                        format!(
                            "`{}` cutpoints `c` must have 1 dimension, got {:?}",
                            family.as_str(),
                            arg_tys[1].dims
                        ),
                    );
                }
            }
            DistFamily::MvNormal | DistFamily::MvNormalChol | DistFamily::MvNormalPrec => {
                if val_ty.dims.len() == 1 {
                    let d = val_ty.dims[0];
                    if !arg_tys[0].dims.is_empty() && arg_tys[0].dims != [d] {
                        self.err(
                            CheckErrorKind::DimMismatch,
                            factor.span,
                            format!(
                                "`{}` mean dims {:?} must be scalar or [{d:?}]",
                                family.as_str(),
                                arg_tys[0].dims
                            ),
                        );
                    }
                    if arg_tys[1].dims != [d, d] {
                        self.err(
                            CheckErrorKind::DimMismatch,
                            factor.span,
                            format!(
                                "`{}` matrix/LinOp dims {:?} must be [{d:?}, {d:?}]",
                                family.as_str(),
                                arg_tys[1].dims
                            ),
                        );
                    }
                } else if val_ty.dims.len() == 2 {
                    let d1 = val_ty.dims[0];
                    let d2 = val_ty.dims[1];
                    if !arg_tys[0].dims.is_empty() && arg_tys[0].dims != [d1, d2] {
                        self.err(
                            CheckErrorKind::DimMismatch,
                            factor.span,
                            format!(
                                "`{}` 2D grid mean dims {:?} must be scalar or [{d1:?}, {d2:?}]",
                                family.as_str(),
                                arg_tys[0].dims
                            ),
                        );
                    }
                    if arg_tys[1].dims != [d1, d2, d1, d2] {
                        self.err(
                            CheckErrorKind::DimMismatch,
                            factor.span,
                            format!(
                                "`{}` 2D grid Kronecker LinOp dims {:?} must be [{d1:?}, {d2:?}, {d1:?}, {d2:?}]",
                                family.as_str(),
                                arg_tys[1].dims
                            ),
                        );
                    }
                }
            }
            DistFamily::MvStudentT | DistFamily::MvStudentTChol => {
                if !arg_tys[0].dims.is_empty() {
                    self.err(
                        CheckErrorKind::DimMismatch,
                        factor.span,
                        format!(
                            "`{}` degrees-of-freedom `nu` must be scalar within plates, got {:?}",
                            family.as_str(),
                            arg_tys[0].dims
                        ),
                    );
                }
                if val_ty.dims.len() == 1 {
                    let d = val_ty.dims[0];
                    if !arg_tys[1].dims.is_empty() && arg_tys[1].dims != [d] {
                        self.err(
                            CheckErrorKind::DimMismatch,
                            factor.span,
                            format!(
                                "`{}` mean dims {:?} must be scalar or [{d:?}]",
                                family.as_str(),
                                arg_tys[1].dims
                            ),
                        );
                    }
                    if arg_tys[2].dims != [d, d] {
                        self.err(
                            CheckErrorKind::DimMismatch,
                            factor.span,
                            format!(
                                "`{}` matrix/LinOp dims {:?} must be [{d:?}, {d:?}]",
                                family.as_str(),
                                arg_tys[2].dims
                            ),
                        );
                    }
                }
            }
            DistFamily::LkjCorrChol => {
                if !arg_tys[0].dims.is_empty() {
                    self.err(
                        CheckErrorKind::DimMismatch,
                        factor.span,
                        "lkj_corr_chol concentration `eta` must be scalar within plates",
                    );
                }
            }
            _ => {
                for (i, arg_ty) in arg_tys.iter().enumerate() {
                    if !arg_ty.dims.is_empty() {
                        self.err(
                            CheckErrorKind::DimMismatch,
                            factor.span,
                            format!(
                                "`{}` arg {i} has unconsumed dims {:?} outside plates {:?}",
                                family.as_str(),
                                arg_ty.dims,
                                factor.plates
                            ),
                        );
                    }
                }
            }
        }
    }

    fn collect_plate_uses(&self, expr_id: ExprId, out: &mut BTreeSet<DimId>) {
        let Some(node) = self.model.exprs.get(expr_id) else {
            return;
        };
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::PlateIndex(d),
                ..
            } => {
                out.insert(*d);
            }
            ExprKind::Atom { .. } => {}
            ExprKind::Map { args, .. } | ExprKind::Call { args, .. } => {
                for &a in args {
                    self.collect_plate_uses(a, out);
                }
            }
            ExprKind::Reduce { arg, .. } => self.collect_plate_uses(*arg, out),
            ExprKind::Gather { source, index, .. } => {
                self.collect_plate_uses(*source, out);
                self.collect_plate_uses(*index, out);
            }
            ExprKind::Contract { inputs, .. } => {
                for (e, _) in inputs {
                    self.collect_plate_uses(*e, out);
                }
            }
            ExprKind::LinOp(op) => {
                let mut child = Vec::new();
                op.collect_exprs(&mut child);
                for e in child {
                    self.collect_plate_uses(e, out);
                }
            }
            ExprKind::Scan {
                seq_dim,
                init,
                body,
                ..
            } => {
                out.insert(*seq_dim);
                self.collect_plate_uses(*init, out);
                self.collect_plate_uses(*body, out);
            }
        }
    }

    fn check_emits(&mut self) {
        let mut names = BTreeSet::new();
        for emit in &self.model.emits {
            // Draws are stored by name, so a shared name would mix two quantities.
            if let Some(var) = self.model.var_by_name(&emit.name) {
                self.err(
                    CheckErrorKind::DuplicateName,
                    emit.span,
                    format!(
                        "emit `{}` has the name of a {} variable; choose another name",
                        emit.name,
                        match var.kind {
                            VarKind::Data => "data",
                            VarKind::Param => "parameter",
                            VarKind::Deterministic | VarKind::Local => "deterministic",
                        }
                    ),
                );
            }
            if !names.insert(emit.name.as_str()) {
                self.err(
                    CheckErrorKind::DuplicateName,
                    emit.span,
                    format!("emit `{}` is defined more than once", emit.name),
                );
            }
            let ty = self.infer_expr(emit.expr, &[], false);
            if (ty.dtype == Dtype::Bool) != (emit.ty.dtype == Dtype::Bool) {
                self.err(
                    CheckErrorKind::TypeMismatch,
                    emit.span,
                    format!(
                        "emit `{}` expression has dtype {:?}, incompatible with declared dtype {:?}",
                        emit.name, ty.dtype, emit.ty.dtype
                    ),
                );
            }
            if !dims_equal(&ty.dims, &emit.ty.dims) {
                self.err(
                    CheckErrorKind::DimMismatch,
                    emit.span,
                    format!(
                        "emit `{}` expression dims {:?} do not match declared dims {:?}",
                        emit.name, ty.dims, emit.ty.dims
                    ),
                );
            }
        }
    }

    /// Infers the static [`Ty`] of `expr_id`.
    ///
    /// `allow_set_plate_index`: `true` ONLY when `expr_id` is the direct index operand
    /// of a `Gather` along the same `Set` dimension (so `alpha[g]` is legal while
    /// reading `g + 1` on a `Set` dim is statically rejected!).
    fn infer_expr(
        &mut self,
        expr_id: ExprId,
        active_plates: &[DimId],
        allow_set_plate_index: bool,
    ) -> Ty {
        let idx = expr_id.0 as usize;
        let Some(node) = self.model.exprs.get(expr_id).cloned() else {
            self.err(
                CheckErrorKind::UnknownRef,
                SourceSpan::SYNTHETIC,
                format!("unknown expression {expr_id:?}"),
            );
            return Ty::scalar_real(Stage::Static);
        };

        if self.expr_in_progress[idx] {
            self.err(
                CheckErrorKind::CyclicSupport,
                node.span,
                format!("cyclic expression graph at {expr_id:?}"),
            );
            return Ty::scalar_real(Stage::Static);
        }

        // Do not return cached results while branch-refined bounds are active, or for
        // PlateIndex (which needs context-sensitive Set-read enforcement).
        if self.expr_visited[idx]
            && self.dim_lower_bounds.is_empty()
            && !matches!(
                node.kind,
                ExprKind::Atom {
                    atom: Atom::PlateIndex(_),
                    ..
                }
            )
        {
            return self.expr_types[idx].clone();
        }

        self.expr_in_progress[idx] = true;
        let ty = match &node.kind {
            ExprKind::Atom { atom, dims } => {
                self.infer_atom(*atom, dims, node.span, active_plates, allow_set_plate_index)
            }
            ExprKind::Map { op, args } => self.infer_map(*op, args, node.span, active_plates),
            ExprKind::Reduce { op: _, arg, dims } => {
                self.infer_reduce(*arg, dims, node.span, active_plates)
            }
            ExprKind::Gather {
                source,
                dim,
                axis,
                index,
            } => self.infer_gather(*source, *dim, *axis, *index, node.span, active_plates),
            ExprKind::Contract { inputs, output } => {
                self.infer_contract(inputs, output, node.span, active_plates)
            }
            ExprKind::LinOp(op) => self.check_linop(op, active_plates, node.span),
            ExprKind::Scan {
                seq_dim,
                init,
                carry_var,
                body,
                output,
            } => self.infer_scan(
                *seq_dim,
                *init,
                *carry_var,
                *body,
                *output,
                node.span,
                active_plates,
            ),
            ExprKind::Call { kernel, args } => {
                self.infer_call(&kernel.0, args, node.span, active_plates)
            }
        };
        self.expr_in_progress[idx] = false;
        if self.dim_lower_bounds.is_empty() {
            self.expr_visited[idx] = true;
        }
        self.expr_types[idx] = ty.clone();
        ty
    }

    fn infer_atom(
        &mut self,
        atom: Atom,
        dims: &[DimId],
        span: SourceSpan,
        active_plates: &[DimId],
        allow_set_plate_index: bool,
    ) -> Ty {
        match atom {
            Atom::Const(lit) => match lit {
                Literal::Real(_) => Ty::scalar_real(Stage::Static),
                Literal::Int(_) => Ty::scalar_int(Stage::Static),
                Literal::Bool(_) => Ty::scalar_bool(Stage::Static),
            },
            Atom::Fill { value } => {
                for &d in dims {
                    if self.model.dim(d).is_none() {
                        self.err(
                            CheckErrorKind::UnknownRef,
                            span,
                            format!("fill references unknown dim {d:?}"),
                        );
                    }
                }
                let dtype = match value {
                    Literal::Real(_) => Dtype::Real,
                    Literal::Int(_) => Dtype::Int,
                    Literal::Bool(_) => Dtype::Bool,
                };
                Ty {
                    dtype,
                    dims: dims.to_vec(),
                    support: Support::Real,
                    stage: Stage::Static,
                }
            }
            Atom::Ref(vid) => {
                if let Some(v) = self.model.var(vid) {
                    v.ty.clone()
                } else {
                    self.err(
                        CheckErrorKind::UnknownRef,
                        span,
                        format!("reference to unknown variable {vid:?}"),
                    );
                    Ty::scalar_real(Stage::Static)
                }
            }
            Atom::PlateIndex(dim) => {
                if !active_plates.contains(&dim) {
                    self.err(
                        CheckErrorKind::PlateMismatch,
                        span,
                        format!("plate index for {dim:?} used outside enclosing plate"),
                    );
                }
                if let Some(d) = self.model.dim(dim) {
                    if matches!(d.kind, DimKind::Set) && !allow_set_plate_index {
                        self.err(
                            CheckErrorKind::SetIndexRead,
                            span,
                            format!(
                                "cannot read numeric index value of Set dimension `{}` (breaks permutation symmetry; declare `seq {}` if order matters)",
                                d.name, d.name
                            ),
                        );
                    }
                } else {
                    self.err(
                        CheckErrorKind::UnknownRef,
                        span,
                        format!("plate index references unknown dim {dim:?}"),
                    );
                }
                Ty {
                    dtype: Dtype::Index(dim),
                    dims: Vec::new(),
                    support: Support::Real,
                    stage: Stage::Static,
                }
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn infer_map(
        &mut self,
        op: MapOp,
        args: &[ExprId],
        span: SourceSpan,
        active_plates: &[DimId],
    ) -> Ty {
        if args.len() != op.arity() {
            self.err(
                CheckErrorKind::TypeMismatch,
                span,
                format!(
                    "MapOp {op:?} expects {} arg(s), got {}",
                    op.arity(),
                    args.len()
                ),
            );
            return Ty::scalar_real(Stage::Static);
        }

        if op == MapOp::Select {
            return self.infer_select(args, span, active_plates);
        }

        let arg_tys: Vec<Ty> = args
            .iter()
            .map(|&a| self.infer_expr(a, active_plates, false))
            .collect();

        let stage = arg_tys
            .iter()
            .fold(Stage::Static, |acc, t| acc.join(t.stage));

        if let MapOp::Expand(new_dim) = op {
            if self.model.dim(new_dim).is_none() {
                self.err(
                    CheckErrorKind::UnknownRef,
                    span,
                    format!("expand references unknown dim {new_dim:?}"),
                );
            }
            let mut dims = arg_tys[0].dims.clone();
            if !dims.contains(&new_dim) {
                dims.push(new_dim);
            }
            return Ty {
                dtype: arg_tys[0].dtype,
                dims,
                support: arg_tys[0].support.clone(),
                stage,
            };
        }

        // Strict DimId-identity broadcasting (RFC §8 Rule 4):
        // Never allow implicit outer products across disjoint non-empty DimId sets,
        // nor implicit zipping of transposed axes!
        let dim_refs: Vec<&[DimId]> = arg_tys.iter().map(|t| t.dims.as_slice()).collect();
        let out_dims = match combine_dims_nary(&dim_refs) {
            Ok(combined) => combined,
            Err(msg) => {
                self.err(
                    CheckErrorKind::DimMismatch,
                    span,
                    format!("MapOp {op:?}: {msg}"),
                );
                arg_tys[0].dims.clone()
            }
        };

        // Validate operand dtypes exhaustively across every MapOp variant.
        let is_numeric = |d: Dtype| matches!(d, Dtype::Real | Dtype::Int | Dtype::Index(_));
        match op {
            MapOp::Not | MapOp::And | MapOp::Or => {
                for (i, t) in arg_tys.iter().enumerate() {
                    if t.dtype != Dtype::Bool {
                        self.err(
                            CheckErrorKind::TypeMismatch,
                            span,
                            format!(
                                "logical MapOp {op:?} argument {i} must be Bool, got {:?}",
                                t.dtype
                            ),
                        );
                    }
                }
            }
            MapOp::Eq | MapOp::Ne => {
                let lhs_bool = arg_tys[0].dtype == Dtype::Bool;
                let rhs_bool = arg_tys[1].dtype == Dtype::Bool;
                if lhs_bool != rhs_bool {
                    self.err(
                        CheckErrorKind::TypeMismatch,
                        span,
                        format!(
                            "equality MapOp {op:?} cannot compare {:?} with {:?}",
                            arg_tys[0].dtype, arg_tys[1].dtype
                        ),
                    );
                }
            }
            MapOp::Lt | MapOp::Le | MapOp::Gt | MapOp::Ge => {
                for (i, t) in arg_tys.iter().enumerate() {
                    if !is_numeric(t.dtype) {
                        self.err(
                            CheckErrorKind::TypeMismatch,
                            span,
                            format!(
                                "ordered comparison MapOp {op:?} argument {i} must be numeric, got {:?}",
                                t.dtype
                            ),
                        );
                    }
                }
            }
            MapOp::Expand(_) | MapOp::Select => unreachable!(),
            MapOp::Neg
            | MapOp::Exp
            | MapOp::Log
            | MapOp::Log1p
            | MapOp::Sqrt
            | MapOp::Abs
            | MapOp::Tanh
            | MapOp::Sigmoid
            | MapOp::Softplus
            | MapOp::Logit
            | MapOp::Sin
            | MapOp::Cos
            | MapOp::Square
            | MapOp::Inv
            | MapOp::Relu
            | MapOp::Add
            | MapOp::Sub
            | MapOp::Mul
            | MapOp::Div
            | MapOp::Pow
            | MapOp::Atan
            | MapOp::Expm1
            | MapOp::Lgamma
            | MapOp::Log1pExp
            | MapOp::NormalCdf
            | MapOp::PhiApprox
            | MapOp::Erfcx
            | MapOp::LogBesselI0
            | MapOp::CauchitInv
            | MapOp::CloglogInv
            | MapOp::TanHalfInv
            | MapOp::LogAddExp
            | MapOp::LogDiffExp
            | MapOp::LogMix
            | MapOp::Hypot
            | MapOp::Floor
            | MapOp::Ceil
            | MapOp::BesselIve => {
                for (i, t) in arg_tys.iter().enumerate() {
                    if !is_numeric(t.dtype) {
                        self.err(
                            CheckErrorKind::TypeMismatch,
                            span,
                            format!(
                                "numeric MapOp {op:?} argument {i} must be numeric (use `select` to convert Bool), got {:?}",
                                t.dtype
                            ),
                        );
                    }
                }
            }
        }

        let dtype = match op {
            MapOp::Lt
            | MapOp::Le
            | MapOp::Gt
            | MapOp::Ge
            | MapOp::Eq
            | MapOp::Ne
            | MapOp::And
            | MapOp::Or
            | MapOp::Not => Dtype::Bool,
            MapOp::Add | MapOp::Sub | MapOp::Mul | MapOp::Neg
                if arg_tys
                    .iter()
                    .all(|t| matches!(t.dtype, Dtype::Int | Dtype::Index(_))) =>
            {
                Dtype::Int
            }
            _ => Dtype::Real,
        };

        Ty {
            dtype,
            dims: out_dims,
            support: Support::Real,
            stage,
        }
    }

    fn infer_call(
        &mut self,
        kernel: &str,
        args: &[ExprId],
        span: SourceSpan,
        active_plates: &[DimId],
    ) -> Ty {
        if let Some(family) = kernel.strip_suffix("_rng").and_then(DistFamily::from_name) {
            return self.infer_rng_call(kernel, family, args, span, active_plates);
        }
        let arg_tys: Vec<Ty> = args
            .iter()
            .map(|&a| self.infer_expr(a, active_plates, false))
            .collect();
        let stage = arg_tys
            .iter()
            .fold(Stage::Static, |acc, t| acc.join(t.stage));

        if is_ode_kernel(kernel) {
            return self.infer_ode_call(kernel, args, &arg_tys, stage, span);
        }
        if let Some((stiff, ode_id)) = parse_user_ode_kernel(kernel) {
            return self.infer_user_ode_call(
                kernel,
                stiff,
                ode_id,
                args,
                &arg_tys,
                stage,
                span,
                active_plates,
            );
        }
        if let Some(alg_id) = parse_user_algebra_kernel(kernel) {
            return self.infer_user_algebra_call(
                kernel,
                alg_id,
                args,
                &arg_tys,
                stage,
                span,
                active_plates,
            );
        }
        if kernel == VEC_LIKE_KERNEL {
            return self.infer_vec_like_call(&arg_tys, stage, span);
        }
        if kernel == SCATTER_KERNEL {
            return self.infer_scatter_call(&arg_tys, stage, span);
        }
        if kernel == QR_THIN_Q_KERNEL
            || kernel == QR_THIN_R_KERNEL
            || kernel == THIN_QR_Q_AST_KERNEL
            || kernel == THIN_QR_R_AST_INV_KERNEL
            || kernel == THIN_QR_LOG_ABS_DET_INV_KERNEL
        {
            return self.infer_qr_thin_call(kernel, &arg_tys, span);
        }
        if kernel == HELMERT_COLLAPSED_PRIOR_KERNEL || kernel == HELMERT_ZERO_MEAN_PRIOR_KERNEL {
            return Ty::scalar_real(stage);
        }
        if kernel == PARTIAL_CENTER_FWD_KERNEL {
            let out_dims = arg_tys.get(2).map_or_else(Vec::new, |t| t.dims.clone());
            return Ty {
                dtype: Dtype::Real,
                dims: out_dims,
                support: Support::Real,
                stage,
            };
        }
        if kernel == PARTIAL_CENTER_PRIOR_KERNEL {
            return Ty::scalar_real(stage);
        }
        if kernel == CIRCULANT_GP_WHITEN_KERNEL {
            let out_dims = arg_tys
                .get(1)
                .and_then(|t| t.dims.first().copied())
                .map_or_else(Vec::new, |d| vec![d]);
            return Ty {
                dtype: Dtype::Real,
                dims: out_dims,
                support: Support::Real,
                stage,
            };
        }
        if kernel == MATRIX_INVERSE_KERNEL {
            return self.infer_matrix_inverse_call(&arg_tys, span);
        }
        if let Some(density) = DensityKernel::from_name(kernel) {
            return self.infer_density_kernel_call(density, &arg_tys, stage, span);
        }
        if let Some(linalg) = LinalgKernel::from_name(kernel) {
            return self.infer_linalg_kernel_call(linalg, &arg_tys, stage, span);
        }
        self.err(
            CheckErrorKind::UnknownRef,
            span,
            format!("unknown function or kernel `{kernel}`"),
        );
        Ty::scalar_real(stage)
    }

    /// Checks `family_rng(args..., steps...)`, where `steps` are the indices of the scans that
    /// draw anew (see [`ExprKind::Call`]).
    fn infer_rng_call(
        &mut self,
        kernel: &str,
        family: DistFamily,
        args: &[ExprId],
        span: SourceSpan,
        active_plates: &[DimId],
    ) -> Ty {
        let (args, steps) = args.split_at(family.rng_arity().min(args.len()));
        let mut arg_tys = Vec::with_capacity(args.len());
        for &a in args {
            arg_tys.push(self.infer_expr(a, active_plates, false));
        }
        let mut n_args = args.len();
        for &step in steps {
            self.infer_expr(step, active_plates, false);
            let is_step = self.model.exprs.get(step).is_some_and(|n| {
                matches!(
                    n.kind,
                    ExprKind::Atom {
                        atom: Atom::PlateIndex(_),
                        ..
                    }
                )
            });
            n_args += usize::from(!is_step);
        }
        if n_args != family.rng_arity() {
            self.err(
                CheckErrorKind::InvalidDist,
                span,
                format!(
                    "`{kernel}` expects {} argument(s), got {n_args}",
                    family.rng_arity()
                ),
            );
        }
        let out_dims = if family == DistFamily::LkjCorrChol {
            args.first()
                .and_then(|&dim_arg| self.resolve_lkj_rng_dim(dim_arg))
                .map_or_else(Vec::new, |d| vec![d, d])
        } else if family.event_rank() == 1 {
            arg_tys
                .iter()
                .find_map(|t| t.dims.first().copied())
                .into_iter()
                .collect()
        } else {
            Vec::new()
        };
        Ty {
            dtype: Dtype::Real,
            dims: out_dims,
            support: Support::Real,
            stage: Stage::Draw,
        }
    }

    fn resolve_lkj_rng_dim(&self, dim_arg: ExprId) -> Option<DimId> {
        let node = self.model.exprs.get(dim_arg)?;
        match &node.kind {
            ExprKind::Reduce {
                op: crate::ReduceOp::Sum,
                arg,
                dims,
            } => {
                if let [d] = dims.as_slice() {
                    return Some(*d);
                }
                if let Some(fill) = self.model.exprs.get(*arg)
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
            } if *n >= 1 => {
                let target = usize::try_from(*n).ok()?;
                self.model
                    .dims
                    .iter()
                    .find(|d| d.size == crate::Size::Static(target) && d.kind == DimKind::Seq)
                    .or_else(|| {
                        self.model
                            .dims
                            .iter()
                            .find(|d| d.size == crate::Size::Static(target))
                    })
                    .map(|d| d.id)
            }
            _ => None,
        }
    }

    #[allow(clippy::too_many_lines)]
    fn infer_density_kernel_call(
        &mut self,
        density: DensityKernel,
        arg_tys: &[Ty],
        stage: Stage,
        span: SourceSpan,
    ) -> Ty {
        let name = density.as_str();
        if arg_tys.len() != density.arity() {
            self.err(
                CheckErrorKind::InvalidDist,
                span,
                format!(
                    "`{name}` expects {} argument(s) {}, got {}",
                    density.arity(),
                    density.signature(),
                    arg_tys.len()
                ),
            );
            return Ty::scalar_real(stage);
        }
        for (i, t) in arg_tys.iter().enumerate() {
            if !matches!(t.dtype, Dtype::Real | Dtype::Int | Dtype::Index(_)) {
                self.err(
                    CheckErrorKind::TypeMismatch,
                    span,
                    format!("`{name}` argument {i} must be numeric, got {:?}", t.dtype),
                );
            }
        }
        match density {
            DensityKernel::NormalLpdf | DensityKernel::WienerLccdf => {
                let mut common_dims: Option<&[DimId]> = None;
                for t in arg_tys {
                    if !t.dims.is_empty() {
                        if let Some(prev) = common_dims {
                            if prev != t.dims.as_slice() {
                                self.err(
                                    CheckErrorKind::DimMismatch,
                                    span,
                                    format!(
                                        "`{name}` argument dims {:?} do not match {:?}",
                                        t.dims, prev
                                    ),
                                );
                            }
                        } else {
                            common_dims = Some(&t.dims);
                        }
                    }
                }
            }
            DensityKernel::MvNormalLpdf | DensityKernel::MvNormalCholLpdf => {
                if arg_tys[0].dims.len() == 1 {
                    let d = arg_tys[0].dims[0];
                    if arg_tys[1].dims != [d] {
                        self.err(
                            CheckErrorKind::DimMismatch,
                            span,
                            format!(
                                "`{name}` expects `mu` with dims [{d:?}], got {:?}",
                                arg_tys[1].dims
                            ),
                        );
                    }
                    if arg_tys[2].dims != [d, d] {
                        self.err(
                            CheckErrorKind::DimMismatch,
                            span,
                            format!(
                                "`{name}` expects 2D matrix with dims [{d:?}, {d:?}], got {:?}",
                                arg_tys[2].dims
                            ),
                        );
                    }
                } else {
                    self.err(
                        CheckErrorKind::DimMismatch,
                        span,
                        format!(
                            "`{name}` expects 1D vector `x`, got dims {:?}",
                            arg_tys[0].dims
                        ),
                    );
                }
            }
            DensityKernel::MvStudentTLpdf | DensityKernel::MvStudentTCholLpdf => {
                if !arg_tys[1].dims.is_empty() {
                    self.err(
                        CheckErrorKind::DimMismatch,
                        span,
                        format!(
                            "`{name}` expects scalar `nu`, got dims {:?}",
                            arg_tys[1].dims
                        ),
                    );
                }
                if arg_tys[0].dims.len() == 1 {
                    let d = arg_tys[0].dims[0];
                    if arg_tys[2].dims != [d] {
                        self.err(
                            CheckErrorKind::DimMismatch,
                            span,
                            format!(
                                "`{name}` expects `mu` with dims [{d:?}], got {:?}",
                                arg_tys[2].dims
                            ),
                        );
                    }
                    if arg_tys[3].dims != [d, d] {
                        self.err(
                            CheckErrorKind::DimMismatch,
                            span,
                            format!(
                                "`{name}` expects matrix with dims [{d:?}, {d:?}], got {:?}",
                                arg_tys[3].dims
                            ),
                        );
                    }
                } else {
                    self.err(
                        CheckErrorKind::DimMismatch,
                        span,
                        format!(
                            "`{name}` expects 1D vector `x`, got dims {:?}",
                            arg_tys[0].dims
                        ),
                    );
                }
            }
            DensityKernel::MvNormalMixLpdf => {
                if arg_tys[0].dims.len() != 1 {
                    self.err(
                        CheckErrorKind::DimMismatch,
                        span,
                        format!(
                            "`{name}` expects 1D vector `x`, got dims {:?}",
                            arg_tys[0].dims
                        ),
                    );
                }
                if arg_tys[1].dims.len() != 1 {
                    self.err(
                        CheckErrorKind::DimMismatch,
                        span,
                        format!(
                            "`{name}` expects 1D vector `log_w`, got dims {:?}",
                            arg_tys[1].dims
                        ),
                    );
                }
                if arg_tys[0].dims.len() == 1 && arg_tys[1].dims.len() == 1 {
                    let d = arg_tys[0].dims[0];
                    let k = arg_tys[1].dims[0];
                    if arg_tys[2].dims != [k, d] {
                        self.err(
                            CheckErrorKind::DimMismatch,
                            span,
                            format!(
                                "`{name}` expects `mu` with dims [{k:?}, {d:?}], got {:?}",
                                arg_tys[2].dims
                            ),
                        );
                    }
                    if arg_tys[3].dims != [d, d] {
                        self.err(
                            CheckErrorKind::DimMismatch,
                            span,
                            format!(
                                "`{name}` expects `Sigma` with dims [{d:?}, {d:?}], got {:?}",
                                arg_tys[3].dims
                            ),
                        );
                    }
                }
            }
            DensityKernel::MvStudentTMixLpdf => {
                if !arg_tys[2].dims.is_empty() {
                    self.err(
                        CheckErrorKind::DimMismatch,
                        span,
                        format!(
                            "`{name}` expects scalar `nu`, got dims {:?}",
                            arg_tys[2].dims
                        ),
                    );
                }
                if arg_tys[0].dims.len() != 1 {
                    self.err(
                        CheckErrorKind::DimMismatch,
                        span,
                        format!(
                            "`{name}` expects 1D vector `x`, got dims {:?}",
                            arg_tys[0].dims
                        ),
                    );
                }
                if arg_tys[1].dims.len() != 1 {
                    self.err(
                        CheckErrorKind::DimMismatch,
                        span,
                        format!(
                            "`{name}` expects 1D vector `log_w`, got dims {:?}",
                            arg_tys[1].dims
                        ),
                    );
                }
                if arg_tys[0].dims.len() == 1 && arg_tys[1].dims.len() == 1 {
                    let d = arg_tys[0].dims[0];
                    let k = arg_tys[1].dims[0];
                    if arg_tys[3].dims != [k, d] {
                        self.err(
                            CheckErrorKind::DimMismatch,
                            span,
                            format!(
                                "`{name}` expects `mu` with dims [{k:?}, {d:?}], got {:?}",
                                arg_tys[3].dims
                            ),
                        );
                    }
                    if arg_tys[4].dims != [d, d] {
                        self.err(
                            CheckErrorKind::DimMismatch,
                            span,
                            format!(
                                "`{name}` expects `Sigma` with dims [{d:?}, {d:?}], got {:?}",
                                arg_tys[4].dims
                            ),
                        );
                    }
                }
            }
        }
        Ty::scalar_real(stage)
    }

    fn infer_linalg_kernel_call(
        &mut self,
        linalg: LinalgKernel,
        arg_tys: &[Ty],
        stage: Stage,
        span: SourceSpan,
    ) -> Ty {
        let name = linalg.as_str();
        for (i, t) in arg_tys.iter().enumerate() {
            if !matches!(t.dtype, Dtype::Real | Dtype::Int | Dtype::Index(_)) {
                self.err(
                    CheckErrorKind::TypeMismatch,
                    span,
                    format!("`{name}` argument {i} must be numeric, got {:?}", t.dtype),
                );
            }
        }
        let dim_slices: Vec<&[DimId]> = arg_tys.iter().map(|t| t.dims.as_slice()).collect();
        let out_dims = match linalg.infer_dims(&dim_slices) {
            Ok(dims) => dims,
            Err(msg) => {
                self.err(CheckErrorKind::DimMismatch, span, msg);
                Vec::new()
            }
        };
        Ty {
            dtype: Dtype::Real,
            dims: out_dims,
            support: Support::Real,
            stage,
        }
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn infer_user_ode_call(
        &mut self,
        kernel: &str,
        stiff: bool,
        ode_id: u32,
        args: &[ExprId],
        arg_tys: &[Ty],
        mut stage: Stage,
        span: SourceSpan,
        active_plates: &[DimId],
    ) -> Ty {
        if arg_tys.len() != 3 && arg_tys.len() != 6 {
            self.err(
                CheckErrorKind::TypeMismatch,
                span,
                format!(
                    "user ODE kernel `{kernel}` expects 3 or 6 arguments (y0, t0, ts[, rtol, atol, max_steps]), got {}",
                    arg_tys.len()
                ),
            );
            return Ty::scalar_real(stage);
        }
        for (i, t) in arg_tys.iter().enumerate() {
            if t.dtype != Dtype::Real && t.dtype != Dtype::Int {
                self.err(
                    CheckErrorKind::TypeMismatch,
                    span,
                    format!(
                        "user ODE kernel `{kernel}` argument {i} must be numeric, got {:?}",
                        t.dtype
                    ),
                );
            }
        }
        if arg_tys[0].dims.len() != 1 {
            self.err(
                CheckErrorKind::DimMismatch,
                span,
                format!(
                    "user ODE kernel `{kernel}` expects 1D initial state y0, got dims {:?}",
                    arg_tys[0].dims
                ),
            );
        }
        if !arg_tys[1].dims.is_empty() {
            self.err(
                CheckErrorKind::DimMismatch,
                span,
                format!(
                    "user ODE kernel `{kernel}` expects scalar t0, got dims {:?}",
                    arg_tys[1].dims
                ),
            );
        }
        if arg_tys[2].dims.len() != 1 {
            self.err(
                CheckErrorKind::DimMismatch,
                span,
                format!(
                    "user ODE kernel `{kernel}` expects 1D time grid ts, got dims {:?}",
                    arg_tys[2].dims
                ),
            );
        }
        if arg_tys.len() == 6 {
            self.check_solver_tolerances(
                kernel,
                args,
                arg_tys,
                3,
                ["rtol", "atol", "max_steps"],
                span,
            );
        }
        let Some(ode) = self.model.user_ode(ode_id).cloned() else {
            self.err(
                CheckErrorKind::UnknownRef,
                span,
                format!("user ODE kernel `{kernel}` references unknown UserOdeDef id {ode_id}"),
            );
            return Ty::scalar_real(stage);
        };
        if ode.stiff != stiff {
            self.err(
                CheckErrorKind::TypeMismatch,
                span,
                format!(
                    "user ODE kernel `{kernel}` stiffness mismatch against UserOdeDef {ode_id}"
                ),
            );
        }
        if arg_tys[0].dims.len() == 1 && arg_tys[0].dims[0] != ode.state_dim {
            self.err(
                CheckErrorKind::DimMismatch,
                span,
                format!(
                    "user ODE kernel `{kernel}` y0 dim {:?} does not match RHS state dim {:?}",
                    arg_tys[0].dims[0], ode.state_dim
                ),
            );
        }
        let rhs_ty = self.infer_expr(ode.rhs, active_plates, false);
        if rhs_ty.dtype != Dtype::Real && rhs_ty.dtype != Dtype::Int {
            self.err(
                CheckErrorKind::TypeMismatch,
                ode.span,
                format!(
                    "user ODE RHS `{kernel}` must be numeric, got {:?}",
                    rhs_ty.dtype
                ),
            );
        }
        if rhs_ty.dims != [ode.state_dim] {
            self.err(
                CheckErrorKind::DimMismatch,
                ode.span,
                format!(
                    "user ODE RHS `{kernel}` must have dims [{:?}], got {:?}",
                    ode.state_dim, rhs_ty.dims
                ),
            );
        }
        stage = stage.join(rhs_ty.stage);
        let out_dims = if arg_tys[2].dims.len() == 1 && arg_tys[0].dims.len() == 1 {
            vec![arg_tys[2].dims[0], arg_tys[0].dims[0]]
        } else {
            Vec::new()
        };
        Ty {
            dtype: Dtype::Real,
            dims: out_dims,
            support: Support::Real,
            stage,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn infer_user_algebra_call(
        &mut self,
        kernel: &str,
        alg_id: u32,
        args: &[ExprId],
        arg_tys: &[Ty],
        mut stage: Stage,
        span: SourceSpan,
        active_plates: &[DimId],
    ) -> Ty {
        if arg_tys.len() != 1 && arg_tys.len() != 4 {
            self.err(
                CheckErrorKind::TypeMismatch,
                span,
                format!(
                    "algebra solver kernel `{kernel}` expects 1 or 4 arguments (y_guess[, rel_tol, f_tol, max_steps]), got {}",
                    arg_tys.len()
                ),
            );
            return Ty::scalar_real(stage);
        }
        for (i, t) in arg_tys.iter().enumerate() {
            if t.dtype != Dtype::Real && t.dtype != Dtype::Int {
                self.err(
                    CheckErrorKind::TypeMismatch,
                    span,
                    format!(
                        "algebra solver kernel `{kernel}` argument {i} must be numeric, got {:?}",
                        t.dtype
                    ),
                );
            }
        }
        if arg_tys[0].dims.len() != 1 {
            self.err(
                CheckErrorKind::DimMismatch,
                span,
                format!(
                    "algebra solver kernel `{kernel}` expects 1D initial guess y_guess, got dims {:?}",
                    arg_tys[0].dims
                ),
            );
        }
        if arg_tys.len() == 4 {
            self.check_solver_tolerances(
                kernel,
                args,
                arg_tys,
                1,
                ["rel_tol", "f_tol", "max_steps"],
                span,
            );
        }
        let Some(alg) = self.model.user_algebra(alg_id).cloned() else {
            self.err(
                CheckErrorKind::UnknownRef,
                span,
                format!(
                    "algebra solver kernel `{kernel}` references unknown UserAlgebraDef id {alg_id}"
                ),
            );
            return Ty::scalar_real(stage);
        };
        if arg_tys[0].dims.len() == 1 && arg_tys[0].dims[0] != alg.state_dim {
            self.err(
                CheckErrorKind::DimMismatch,
                span,
                format!(
                    "algebra solver kernel `{kernel}` y_guess dim {:?} does not match residual state dim {:?}",
                    arg_tys[0].dims[0], alg.state_dim
                ),
            );
        }
        let res_ty = self.infer_expr(alg.residual, active_plates, false);
        if res_ty.dtype != Dtype::Real && res_ty.dtype != Dtype::Int {
            self.err(
                CheckErrorKind::TypeMismatch,
                alg.span,
                format!(
                    "algebra solver residual `{kernel}` must be numeric, got {:?}",
                    res_ty.dtype
                ),
            );
        }
        if res_ty.dims != [alg.state_dim] {
            self.err(
                CheckErrorKind::DimMismatch,
                alg.span,
                format!(
                    "algebra solver residual `{kernel}` must have dims [{:?}], got {:?}",
                    alg.state_dim, res_ty.dims
                ),
            );
        }
        stage = stage.join(res_ty.stage);
        let out_dims = if arg_tys[0].dims.len() == 1 {
            vec![arg_tys[0].dims[0]]
        } else {
            Vec::new()
        };
        Ty {
            dtype: Dtype::Real,
            dims: out_dims,
            support: Support::Real,
            stage,
        }
    }

    fn check_solver_tolerances(
        &mut self,
        kernel: &str,
        args: &[ExprId],
        arg_tys: &[Ty],
        offset: usize,
        labels: [&str; 3],
        span: SourceSpan,
    ) {
        for (i, label) in labels.iter().enumerate() {
            let idx = offset + i;
            if !arg_tys[idx].dims.is_empty() {
                self.err(
                    CheckErrorKind::DimMismatch,
                    span,
                    format!(
                        "solver kernel `{kernel}` expects scalar {label}, got dims {:?}",
                        arg_tys[idx].dims
                    ),
                );
            }
            if arg_tys[idx].stage > Stage::Data {
                self.err(
                    CheckErrorKind::StageViolation,
                    span,
                    format!(
                        "solver kernel `{kernel}` `{label}` must be Stage::Static or Stage::Data, got {:?}",
                        arg_tys[idx].stage
                    ),
                );
            }
            if let Some(val) = self.eval_static_scalar_f64(args[idx], 0) {
                if i < 2 {
                    if !val.is_finite() || val <= 0.0 {
                        self.err(
                            CheckErrorKind::TypeMismatch,
                            span,
                            format!(
                                "solver kernel `{kernel}` `{label}` must be finite and strictly positive, got {val}"
                            ),
                        );
                    }
                } else {
                    let max_safe = f64::from(u32::MAX);
                    if !val.is_finite() || val < 1.0 || val.fract() != 0.0 || val > max_safe {
                        self.err(
                            CheckErrorKind::TypeMismatch,
                            span,
                            format!(
                                "solver kernel `{kernel}` `{label}` must be a positive integer >= 1, got {val}"
                            ),
                        );
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn infer_ode_call(
        &mut self,
        kernel: &str,
        args: &[ExprId],
        arg_tys: &[Ty],
        stage: Stage,
        span: SourceSpan,
    ) -> Ty {
        let accepts_tol = ode_kernel_accepts_tol(kernel);
        if arg_tys.len() != 4 && !(accepts_tol && arg_tys.len() == 7) {
            self.err(
                CheckErrorKind::TypeMismatch,
                span,
                if accepts_tol {
                    format!(
                        "ODE kernel `{kernel}` expects 4 or 7 arguments (y0, t0, ts, theta[, rtol, atol, max_steps]), got {}",
                        arg_tys.len()
                    )
                } else {
                    format!(
                        "ODE kernel `{kernel}` expects 4 arguments (y0, t0, ts, theta), got {}",
                        arg_tys.len()
                    )
                },
            );
            return Ty::scalar_real(stage);
        }
        for (i, t) in arg_tys.iter().enumerate() {
            if t.dtype != Dtype::Real && t.dtype != Dtype::Int {
                self.err(
                    CheckErrorKind::TypeMismatch,
                    span,
                    format!(
                        "ODE kernel `{kernel}` argument {i} must be numeric, got {:?}",
                        t.dtype
                    ),
                );
            }
        }
        if arg_tys[0].dims.len() != 1 {
            self.err(
                CheckErrorKind::DimMismatch,
                span,
                format!(
                    "ODE kernel `{kernel}` expects 1D initial state y0, got dims {:?}",
                    arg_tys[0].dims
                ),
            );
        }
        if !arg_tys[1].dims.is_empty() {
            self.err(
                CheckErrorKind::DimMismatch,
                span,
                format!(
                    "ODE kernel `{kernel}` expects scalar t0, got dims {:?}",
                    arg_tys[1].dims
                ),
            );
        }
        if arg_tys[2].dims.len() != 1 {
            self.err(
                CheckErrorKind::DimMismatch,
                span,
                format!(
                    "ODE kernel `{kernel}` expects 1D time grid ts, got dims {:?}",
                    arg_tys[2].dims
                ),
            );
        }
        if arg_tys[3].dims.len() != 1 {
            self.err(
                CheckErrorKind::DimMismatch,
                span,
                format!(
                    "ODE kernel `{kernel}` expects 1D parameter vector theta, got dims {:?}",
                    arg_tys[3].dims
                ),
            );
        }
        if arg_tys.len() == 7 {
            for (idx, label) in [(4, "rtol"), (5, "atol"), (6, "max_steps")] {
                if !arg_tys[idx].dims.is_empty() {
                    self.err(
                        CheckErrorKind::DimMismatch,
                        span,
                        format!(
                            "ODE kernel `{kernel}` expects scalar {label}, got dims {:?}",
                            arg_tys[idx].dims
                        ),
                    );
                }
                if arg_tys[idx].stage > Stage::Data {
                    self.err(
                        CheckErrorKind::StageViolation,
                        span,
                        format!(
                            "ODE kernel `{kernel}` `{label}` must be Stage::Static or Stage::Data, got {:?}",
                            arg_tys[idx].stage
                        ),
                    );
                }
                if let Some(val) = self.eval_static_scalar_f64(args[idx], 0) {
                    if idx < 6 {
                        if !val.is_finite() || val <= 0.0 {
                            self.err(
                                CheckErrorKind::TypeMismatch,
                                span,
                                format!(
                                    "ODE kernel `{kernel}` `{label}` must be finite and strictly positive, got {val}"
                                ),
                            );
                        }
                    } else {
                        let max_safe = f64::from(u32::MAX);
                        if !val.is_finite() || val < 1.0 || val.fract() != 0.0 || val > max_safe {
                            self.err(
                                CheckErrorKind::TypeMismatch,
                                span,
                                format!(
                                    "ODE kernel `{kernel}` `max_steps` must be a positive integer >= 1, got {val}"
                                ),
                            );
                        }
                    }
                }
            }
        }
        let out_dims = if arg_tys[2].dims.len() == 1 && arg_tys[0].dims.len() == 1 {
            vec![arg_tys[2].dims[0], arg_tys[0].dims[0]]
        } else {
            Vec::new()
        };
        Ty {
            dtype: Dtype::Real,
            dims: out_dims,
            support: Support::Real,
            stage,
        }
    }

    fn eval_static_scalar_f64(&self, id: ExprId, depth: usize) -> Option<f64> {
        if depth > 16 {
            return None;
        }
        match &self.model.exprs.get(id)?.kind {
            ExprKind::Atom { atom, dims } if dims.is_empty() => match *atom {
                Atom::Const(Literal::Real(v)) => Some(v),
                #[allow(clippy::cast_precision_loss)]
                Atom::Const(Literal::Int(i)) => Some(i as f64),
                Atom::Ref(vid) => {
                    let var = self.model.var(vid)?;
                    if var.kind == VarKind::Deterministic && var.ty.stage == Stage::Static {
                        var.init
                            .and_then(|e| self.eval_static_scalar_f64(e, depth + 1))
                    } else {
                        None
                    }
                }
                _ => None,
            },
            ExprKind::Map {
                op: MapOp::Neg,
                args,
            } if args.len() == 1 => self.eval_static_scalar_f64(args[0], depth + 1).map(|v| -v),
            _ => None,
        }
    }

    fn infer_vec_like_call(&mut self, arg_tys: &[Ty], stage: Stage, span: SourceSpan) -> Ty {
        if arg_tys.len() < 2 {
            self.err(
                CheckErrorKind::TypeMismatch,
                span,
                format!(
                    "`{VEC_LIKE_KERNEL}` expects template vector and at least 1 scalar element"
                ),
            );
            return Ty::scalar_real(stage);
        }
        if arg_tys[0].dims.len() != 1 {
            self.err(
                CheckErrorKind::DimMismatch,
                span,
                format!(
                    "`{VEC_LIKE_KERNEL}` template must be 1D, got dims {:?}",
                    arg_tys[0].dims
                ),
            );
            return Ty::scalar_real(stage);
        }
        let dim = arg_tys[0].dims[0];
        let elem_count = arg_tys.len() - 1;
        if let Some(d) = self.model.dim(dim)
            && let crate::types::Size::Static(expected) = d.size
            && elem_count != expected
        {
            self.err(
                CheckErrorKind::DimMismatch,
                span,
                format!(
                    "`{VEC_LIKE_KERNEL}` for static dim `{}` (len {expected}) got {elem_count} element(s)",
                    d.name
                ),
            );
        }
        for (i, t) in arg_tys.iter().enumerate().skip(1) {
            if !t.dims.is_empty() {
                self.err(
                    CheckErrorKind::DimMismatch,
                    span,
                    format!(
                        "`{VEC_LIKE_KERNEL}` element argument {i} must be scalar, got dims {:?}",
                        t.dims
                    ),
                );
            }
            if t.dtype != Dtype::Real && t.dtype != Dtype::Int {
                self.err(
                    CheckErrorKind::TypeMismatch,
                    span,
                    format!(
                        "`{VEC_LIKE_KERNEL}` element argument {i} must be numeric, got {:?}",
                        t.dtype
                    ),
                );
            }
        }
        Ty {
            dtype: Dtype::Real,
            dims: vec![dim],
            support: Support::Real,
            stage,
        }
    }

    #[allow(clippy::too_many_lines)]
    fn infer_scatter_call(&mut self, arg_tys: &[Ty], stage: Stage, span: SourceSpan) -> Ty {
        if arg_tys.len() != 3 {
            self.err(
                CheckErrorKind::TypeMismatch,
                span,
                format!(
                    "`{SCATTER_KERNEL}` expects 3 arguments (base, indices, values), got {}",
                    arg_tys.len()
                ),
            );
            return Ty::scalar_real(stage);
        }
        let base_ty = &arg_tys[0];
        let idx_ty = &arg_tys[1];
        let val_ty = &arg_tys[2];
        if base_ty.dims.len() != 1 {
            self.err(
                CheckErrorKind::DimMismatch,
                span,
                format!(
                    "`{SCATTER_KERNEL}` base must be 1D, got dims {:?}",
                    base_ty.dims
                ),
            );
            return Ty::scalar_real(stage);
        }
        let target_dim = base_ty.dims[0];
        if idx_ty.stage > Stage::Data {
            self.err(
                CheckErrorKind::StageViolation,
                span,
                format!(
                    "`{SCATTER_KERNEL}` indices must be Static or Data stage, got {:?}",
                    idx_ty.stage
                ),
            );
        }
        if idx_ty.dims.len() > 1 {
            self.err(
                CheckErrorKind::DimMismatch,
                span,
                format!(
                    "`{SCATTER_KERNEL}` indices must be scalar or 1D, got dims {:?}",
                    idx_ty.dims
                ),
            );
        }
        match idx_ty.dtype {
            Dtype::Index(d) if d == target_dim => {}
            Dtype::Int => {
                if let Some(dim) = self.model.dim(target_dim)
                    && dim.kind != DimKind::Seq
                {
                    self.err(
                        CheckErrorKind::ExpectedSeqDim,
                        span,
                        format!(
                            "`{SCATTER_KERNEL}` integer index requires seq dim `{}`",
                            dim.name
                        ),
                    );
                }
            }
            other => {
                self.err(
                    CheckErrorKind::TypeMismatch,
                    span,
                    format!(
                        "`{SCATTER_KERNEL}` indices must be index[{target_dim:?}] or int, got {other:?}"
                    ),
                );
            }
        }
        if val_ty.dims != idx_ty.dims {
            self.err(
                CheckErrorKind::DimMismatch,
                span,
                format!(
                    "`{SCATTER_KERNEL}` values dims {:?} must match indices dims {:?}",
                    val_ty.dims, idx_ty.dims
                ),
            );
        }
        if !matches!(base_ty.dtype, Dtype::Real | Dtype::Int) {
            self.err(
                CheckErrorKind::TypeMismatch,
                span,
                format!(
                    "`{SCATTER_KERNEL}` base must be numeric, got {:?}",
                    base_ty.dtype
                ),
            );
        }
        if !matches!(val_ty.dtype, Dtype::Real | Dtype::Int) {
            self.err(
                CheckErrorKind::TypeMismatch,
                span,
                format!(
                    "`{SCATTER_KERNEL}` values must be numeric, got {:?}",
                    val_ty.dtype
                ),
            );
        }
        let dtype = if base_ty.dtype == Dtype::Int && val_ty.dtype == Dtype::Int {
            Dtype::Int
        } else {
            Dtype::Real
        };
        Ty {
            dtype,
            dims: vec![target_dim],
            support: Support::Real,
            stage,
        }
    }

    fn infer_qr_thin_call(&mut self, kernel: &str, arg_tys: &[Ty], span: SourceSpan) -> Ty {
        if arg_tys.len() != 1 {
            self.err(
                CheckErrorKind::TypeMismatch,
                span,
                format!(
                    "`{kernel}` expects 1 matrix argument, got {}",
                    arg_tys.len()
                ),
            );
            return Ty::scalar_real(Stage::Data);
        }
        let mat_ty = &arg_tys[0];
        if mat_ty.stage > Stage::Data {
            self.err(
                CheckErrorKind::StageViolation,
                span,
                format!(
                    "`{kernel}` requires a Static or Data stage matrix, got {:?}",
                    mat_ty.stage
                ),
            );
        }
        if mat_ty.dims.len() != 2 {
            self.err(
                CheckErrorKind::DimMismatch,
                span,
                format!(
                    "`{kernel}` requires a 2D matrix, got dims {:?}",
                    mat_ty.dims
                ),
            );
            return Ty::scalar_real(mat_ty.stage);
        }
        if !matches!(mat_ty.dtype, Dtype::Real | Dtype::Int) {
            self.err(
                CheckErrorKind::TypeMismatch,
                span,
                format!("`{kernel}` matrix must be numeric, got {:?}", mat_ty.dtype),
            );
        }
        let out_dims = if kernel == QR_THIN_Q_KERNEL || kernel == THIN_QR_Q_AST_KERNEL {
            vec![mat_ty.dims[0], mat_ty.dims[1]]
        } else if kernel == THIN_QR_LOG_ABS_DET_INV_KERNEL {
            Vec::new()
        } else {
            vec![mat_ty.dims[1], mat_ty.dims[1]]
        };
        Ty {
            dtype: Dtype::Real,
            dims: out_dims,
            support: Support::Real,
            stage: mat_ty.stage,
        }
    }

    fn infer_matrix_inverse_call(&mut self, arg_tys: &[Ty], span: SourceSpan) -> Ty {
        if arg_tys.len() != 1 {
            self.err(
                CheckErrorKind::TypeMismatch,
                span,
                format!(
                    "`{MATRIX_INVERSE_KERNEL}` expects 1 square matrix argument, got {}",
                    arg_tys.len()
                ),
            );
            return Ty::scalar_real(Stage::Data);
        }
        let mat_ty = &arg_tys[0];
        if mat_ty.stage > Stage::Data {
            self.err(
                CheckErrorKind::StageViolation,
                span,
                format!(
                    "`{MATRIX_INVERSE_KERNEL}` requires a Static or Data stage matrix, got {:?}",
                    mat_ty.stage
                ),
            );
        }
        if mat_ty.dims.len() != 2 || mat_ty.dims[0] != mat_ty.dims[1] {
            self.err(
                CheckErrorKind::DimMismatch,
                span,
                format!(
                    "`{MATRIX_INVERSE_KERNEL}` requires a 2D square matrix, got dims {:?}",
                    mat_ty.dims
                ),
            );
            return Ty::scalar_real(mat_ty.stage);
        }
        if !matches!(mat_ty.dtype, Dtype::Real | Dtype::Int) {
            self.err(
                CheckErrorKind::TypeMismatch,
                span,
                format!(
                    "`{MATRIX_INVERSE_KERNEL}` matrix must be numeric, got {:?}",
                    mat_ty.dtype
                ),
            );
        }
        Ty {
            dtype: Dtype::Real,
            dims: mat_ty.dims.clone(),
            support: Support::Real,
            stage: mat_ty.stage,
        }
    }

    fn infer_select(&mut self, args: &[ExprId], span: SourceSpan, active_plates: &[DimId]) -> Ty {
        let cond_ty = self.infer_expr(args[0], active_plates, false);
        let refinement = self.select_guard_refinement(args[0]);

        let then_ty = if let Some((GuardBranch::Then, dim, min_lb)) = refinement {
            self.infer_expr_refined(args[1], active_plates, dim, min_lb)
        } else {
            self.infer_expr(args[1], active_plates, false)
        };
        let else_ty = if let Some((GuardBranch::Else, dim, min_lb)) = refinement {
            self.infer_expr_refined(args[2], active_plates, dim, min_lb)
        } else {
            self.infer_expr(args[2], active_plates, false)
        };

        let stage = cond_ty.stage.join(then_ty.stage).join(else_ty.stage);
        if cond_ty.dtype != Dtype::Bool {
            self.err(
                CheckErrorKind::TypeMismatch,
                span,
                format!("select condition must be Bool, got {:?}", cond_ty.dtype),
            );
        }
        if (then_ty.dtype == Dtype::Bool) != (else_ty.dtype == Dtype::Bool) {
            self.err(
                CheckErrorKind::TypeMismatch,
                span,
                format!(
                    "select branches must both be Bool or both be numeric, got {:?} and {:?}",
                    then_ty.dtype, else_ty.dtype
                ),
            );
        }
        let out_dims = match combine_dims_nary(&[&cond_ty.dims, &then_ty.dims, &else_ty.dims]) {
            Ok(d) => d,
            Err(msg) => {
                self.err(
                    CheckErrorKind::DimMismatch,
                    span,
                    format!("select operands: {msg}"),
                );
                then_ty.dims.clone()
            }
        };
        let dtype = if then_ty.dtype == else_ty.dtype
            || then_ty.dtype == Dtype::Bool
            || else_ty.dtype == Dtype::Bool
        {
            then_ty.dtype
        } else if matches!(then_ty.dtype, Dtype::Int | Dtype::Index(_))
            && matches!(else_ty.dtype, Dtype::Int | Dtype::Index(_))
        {
            Dtype::Int
        } else {
            Dtype::Real
        };
        Ty {
            dtype,
            dims: out_dims,
            support: Support::Real,
            stage,
        }
    }

    fn infer_expr_refined(
        &mut self,
        expr_id: ExprId,
        active_plates: &[DimId],
        dim: DimId,
        min_lb: i64,
    ) -> Ty {
        let prev = self.dim_lower_bounds.get(&dim).copied();
        let next = prev
            .or_else(|| self.dim_lower_bound(dim, active_plates))
            .map_or(min_lb, |cur| cur.max(min_lb));
        self.dim_lower_bounds.insert(dim, next);
        let ty = self.infer_expr(expr_id, active_plates, false);
        match prev {
            Some(old) => {
                self.dim_lower_bounds.insert(dim, old);
            }
            None => {
                self.dim_lower_bounds.remove(&dim);
            }
        }
        ty
    }

    fn select_guard_refinement(&self, cond: ExprId) -> Option<(GuardBranch, DimId, i64)> {
        let ExprKind::Map { op, args } = &self.model.exprs.get(cond)?.kind else {
            return None;
        };
        if args.len() != 2 {
            return None;
        }
        let lhs = args[0];
        let rhs = args[1];
        match *op {
            MapOp::Eq => {
                let (dim, k) = self
                    .match_plate_index_and_int(lhs, rhs)
                    .or_else(|| self.match_plate_index_and_int(rhs, lhs))?;
                (k >= 0)
                    .then_some(k)
                    .and_then(|v| v.checked_add(1))
                    .map(|min_lb| (GuardBranch::Else, dim, min_lb))
            }
            MapOp::Ne => {
                let (dim, k) = self
                    .match_plate_index_and_int(lhs, rhs)
                    .or_else(|| self.match_plate_index_and_int(rhs, lhs))?;
                (k >= 0)
                    .then_some(k)
                    .and_then(|v| v.checked_add(1))
                    .map(|min_lb| (GuardBranch::Then, dim, min_lb))
            }
            MapOp::Gt => {
                if let Some((dim, k)) = self.match_plate_index_and_int(lhs, rhs) {
                    (k >= 0)
                        .then_some(k)
                        .and_then(|v| v.checked_add(1))
                        .map(|min_lb| (GuardBranch::Then, dim, min_lb))
                } else {
                    let (dim, k) = self.match_plate_index_and_int(rhs, lhs)?;
                    (k >= 1).then_some((GuardBranch::Else, dim, k))
                }
            }
            MapOp::Lt => {
                if let Some((dim, k)) = self.match_plate_index_and_int(rhs, lhs) {
                    (k >= 0)
                        .then_some(k)
                        .and_then(|v| v.checked_add(1))
                        .map(|min_lb| (GuardBranch::Then, dim, min_lb))
                } else {
                    let (dim, k) = self.match_plate_index_and_int(lhs, rhs)?;
                    (k >= 1).then_some((GuardBranch::Else, dim, k))
                }
            }
            MapOp::Ge => {
                if let Some((dim, k)) = self.match_plate_index_and_int(lhs, rhs) {
                    (k >= 1).then_some((GuardBranch::Then, dim, k))
                } else {
                    let (dim, k) = self.match_plate_index_and_int(rhs, lhs)?;
                    (k >= 0)
                        .then_some(k)
                        .and_then(|v| v.checked_add(1))
                        .map(|min_lb| (GuardBranch::Else, dim, min_lb))
                }
            }
            MapOp::Le => {
                if let Some((dim, k)) = self.match_plate_index_and_int(rhs, lhs) {
                    (k >= 1).then_some((GuardBranch::Then, dim, k))
                } else {
                    let (dim, k) = self.match_plate_index_and_int(lhs, rhs)?;
                    (k >= 0)
                        .then_some(k)
                        .and_then(|v| v.checked_add(1))
                        .map(|min_lb| (GuardBranch::Else, dim, min_lb))
                }
            }
            _ => None,
        }
    }

    fn match_plate_index_and_int(
        &self,
        idx_expr: ExprId,
        int_expr: ExprId,
    ) -> Option<(DimId, i64)> {
        let ExprKind::Atom {
            atom: Atom::PlateIndex(dim),
            ..
        } = self.model.exprs.get(idx_expr)?.kind
        else {
            return None;
        };
        let ExprKind::Atom {
            atom: Atom::Const(Literal::Int(k)),
            ..
        } = self.model.exprs.get(int_expr)?.kind
        else {
            return None;
        };
        Some((dim, k))
    }

    fn extract_seq_index_offset(&self, index: ExprId) -> Option<(DimId, i64)> {
        let ExprKind::Map { op, args } = &self.model.exprs.get(index)?.kind else {
            return None;
        };
        if args.len() != 2 {
            return None;
        }
        match *op {
            MapOp::Sub => {
                let (dim, c) = self.match_plate_index_and_int(args[0], args[1])?;
                (c > 0).then_some((dim, c))
            }
            MapOp::Add => {
                let (dim, c) = self
                    .match_plate_index_and_int(args[0], args[1])
                    .or_else(|| self.match_plate_index_and_int(args[1], args[0]))?;
                (c < 0)
                    .then_some(c)
                    .and_then(i64::checked_neg)
                    .map(|offset| (dim, offset))
            }
            _ => None,
        }
    }

    fn check_seq_gather_guard(&mut self, index: ExprId, span: SourceSpan, active_plates: &[DimId]) {
        let Some((idx_dim, offset)) = self.extract_seq_index_offset(index) else {
            return;
        };
        let Some(lb) = self.dim_lower_bound(idx_dim, active_plates) else {
            return;
        };
        if lb.checked_sub(offset).is_some_and(|min_idx| min_idx >= 0) {
            return;
        }
        let dim_name = self
            .model
            .dim(idx_dim)
            .map_or("?", |d| d.name.as_str())
            .to_owned();
        let escaped = escape_json_str(&dim_name);
        let json = format!(
            "{{\"status\":\"refused\",\"code\":\"N30\",\"counterexample\":{{\"{escaped}\":{lb}}},\"missing_fact\":\"{offset} <= {escaped}\"}}"
        );
        self.err_with_counterexample(
            CheckErrorKind::UnguardedIndex,
            span,
            format!(
                "index expression `{dim_name} - {offset}` may be negative (counterexample: `{dim_name} = {lb}`); missing fact `{offset} <= {dim_name}`"
            ),
            Some(json),
        );
    }

    fn infer_reduce(
        &mut self,
        arg: ExprId,
        dims: &[DimId],
        span: SourceSpan,
        active_plates: &[DimId],
    ) -> Ty {
        let arg_ty = self.infer_expr(arg, active_plates, false);
        let mut out_dims = arg_ty.dims.clone();
        for &d in dims {
            if let Some(pos) = out_dims.iter().position(|&x| x == d) {
                out_dims.remove(pos);
            } else {
                self.err(
                    CheckErrorKind::InvalidReduce,
                    span,
                    format!(
                        "cannot reduce over dim {d:?} not present in operand dims {:?}",
                        arg_ty.dims
                    ),
                );
            }
        }
        Ty {
            dtype: Dtype::Real,
            dims: out_dims,
            support: Support::Real,
            stage: arg_ty.stage,
        }
    }

    fn infer_gather(
        &mut self,
        source: ExprId,
        dim: DimId,
        axis: usize,
        index: ExprId,
        span: SourceSpan,
        active_plates: &[DimId],
    ) -> Ty {
        let src_ty = self.infer_expr(source, active_plates, false);
        // Allow PlateIndex(dim) directly when indexing along the matching dim.
        let allow_set = matches!(
            self.model.exprs.get(index).map(|n| &n.kind),
            Some(ExprKind::Atom {
                atom: Atom::PlateIndex(d),
                ..
            }) if *d == dim
        );
        let idx_ty = self.infer_expr(index, active_plates, allow_set);

        // Find the `axis`-th occurrence of `dim` in `src_ty.dims`
        let matching_positions: Vec<usize> = src_ty
            .dims
            .iter()
            .enumerate()
            .filter_map(|(pos, &d)| (d == dim).then_some(pos))
            .collect();
        let Some(&remove_pos) = matching_positions.get(axis) else {
            let src_dim_names: Vec<String> =
                src_ty.dims.iter().map(|&d| self.fmt_dim_name(d)).collect();
            let target_dim = self.fmt_dim_name(dim);
            self.err(
                CheckErrorKind::InvalidGather,
                span,
                format!(
                    "source dims [{}] do not contain dim `{target_dim}` at occurrence {axis}",
                    src_dim_names.join(", ")
                ),
            );
            return Ty::scalar_real(src_ty.stage.join(idx_ty.stage));
        };

        // Validate index type matches `dim`
        let index_valid = match idx_ty.dtype {
            Dtype::Index(idx_dim) => idx_dim == dim,
            Dtype::Int => {
                matches!(idx_ty.support, Support::Finite(f) if f == dim)
                    || matches!(self.model.dim(dim).map(|d| &d.kind), Some(DimKind::Seq))
            }
            _ => false,
        };
        if !index_valid {
            let target_dim = self.fmt_dim_name(dim);
            let idx_dtype = self.fmt_dtype_with_dims(idx_ty.dtype);
            let idx_support = self.fmt_support_with_dims(&idx_ty.support);
            self.err(
                CheckErrorKind::InvalidGather,
                span,
                format!(
                    "cannot index dim `{target_dim}` with index of dtype {idx_dtype} / support {idx_support}"
                ),
            );
        }

        // Flow-sensitive guard check (`N30`) for `Seq` index subtraction like `z[t - 1]`.
        if matches!(self.model.dim(dim).map(|d| &d.kind), Some(DimKind::Seq)) {
            self.check_seq_gather_guard(index, span, active_plates);
        }

        let mut out_dims = Vec::with_capacity(src_ty.dims.len() - 1 + idx_ty.dims.len());
        out_dims.extend_from_slice(&src_ty.dims[..remove_pos]);
        out_dims.extend_from_slice(&idx_ty.dims);
        out_dims.extend_from_slice(&src_ty.dims[remove_pos + 1..]);

        // Preserve element support when slicing an array of simplices / positive reals / matrices
        let out_support = match &src_ty.support {
            Support::Simplex(sd)
            | Support::Ordered(sd)
            | Support::PositiveOrdered(sd)
            | Support::ZeroSum(sd)
            | Support::UnitVector(sd)
                if out_dims.contains(sd) =>
            {
                src_ty.support.clone()
            }
            Support::CholCorr(sd) | Support::Spd(sd)
                if out_dims.len() >= 2
                    && out_dims[out_dims.len() - 2] == *sd
                    && out_dims[out_dims.len() - 1] == *sd =>
            {
                src_ty.support.clone()
            }
            Support::CholCov(r, c)
                if out_dims.len() >= 2
                    && out_dims[out_dims.len() - 2] == *r
                    && out_dims[out_dims.len() - 1] == *c =>
            {
                src_ty.support.clone()
            }
            Support::Lower(_)
            | Support::Upper(_)
            | Support::Interval(_, _)
            | Support::Finite(_) => src_ty.support.clone(),
            _ => Support::Real,
        };

        Ty {
            dtype: src_ty.dtype,
            dims: out_dims,
            support: out_support,
            stage: src_ty.stage.join(idx_ty.stage),
        }
    }

    fn infer_contract(
        &mut self,
        inputs: &[(ExprId, Vec<u8>)],
        output: &[u8],
        span: SourceSpan,
        active_plates: &[DimId],
    ) -> Ty {
        let mut label_dims: BTreeMap<u8, DimId> = BTreeMap::new();
        let mut stage = Stage::Static;

        for (expr_id, labels) in inputs {
            let ty = self.infer_expr(*expr_id, active_plates, false);
            stage = stage.join(ty.stage);
            if labels.len() != ty.dims.len() {
                self.err(
                    CheckErrorKind::InvalidContract,
                    span,
                    format!(
                        "contract operand has {} dims {:?} but {} axis labels",
                        ty.dims.len(),
                        ty.dims,
                        labels.len()
                    ),
                );
                continue;
            }
            for (&label, &dim) in labels.iter().zip(&ty.dims) {
                if let Some(&existing) = label_dims.get(&label) {
                    if existing != dim {
                        self.err(
                            CheckErrorKind::DimMismatch,
                            span,
                            format!(
                                "contract axis label {label} binds incompatible DimIds {existing:?} and {dim:?}"
                            ),
                        );
                    }
                } else {
                    label_dims.insert(label, dim);
                }
            }
        }

        let mut out_dims = Vec::with_capacity(output.len());
        for &label in output {
            if let Some(&dim) = label_dims.get(&label) {
                out_dims.push(dim);
            } else {
                self.err(
                    CheckErrorKind::InvalidContract,
                    span,
                    format!("contract output label {label} does not appear in any input"),
                );
            }
        }

        Ty {
            dtype: Dtype::Real,
            dims: out_dims,
            support: Support::Real,
            stage,
        }
    }

    #[allow(clippy::too_many_lines)]
    fn check_linop(&mut self, op: &LinOp, active_plates: &[DimId], span: SourceSpan) -> Ty {
        match op {
            LinOp::Diag { dim, diag } => {
                let d_ty = self.infer_expr(*diag, active_plates, false);
                if !d_ty.dims.is_empty() && d_ty.dims != [*dim] {
                    self.err(
                        CheckErrorKind::InvalidLinOp,
                        span,
                        format!(
                            "Diag({dim:?}) expects scalar or [{dim:?}], got {:?}",
                            d_ty.dims
                        ),
                    );
                }
                Ty {
                    dtype: Dtype::Real,
                    dims: vec![*dim, *dim],
                    support: Support::Spd(*dim),
                    stage: d_ty.stage,
                }
            }
            LinOp::Dense { dim, matrix } => {
                let m_ty = self.infer_expr(*matrix, active_plates, false);
                if m_ty.dims != [*dim, *dim] {
                    self.err(
                        CheckErrorKind::InvalidLinOp,
                        span,
                        format!(
                            "Dense({dim:?}) expects [{dim:?}, {dim:?}], got {:?}",
                            m_ty.dims
                        ),
                    );
                }
                Ty {
                    dtype: Dtype::Real,
                    dims: vec![*dim, *dim],
                    support: Support::Spd(*dim),
                    stage: m_ty.stage,
                }
            }
            LinOp::Sparse { dim, values, .. } => {
                let v_ty = self.infer_expr(*values, active_plates, false);
                Ty {
                    dtype: Dtype::Real,
                    dims: vec![*dim, *dim],
                    support: Support::Spd(*dim),
                    stage: v_ty.stage,
                }
            }
            LinOp::LowRank { dim, factor, diag } => {
                let f_ty = self.infer_expr(*factor, active_plates, false);
                let d_ty = self.infer_expr(*diag, active_plates, false);
                if f_ty.dims.first().copied() != Some(*dim) || f_ty.dims.len() != 2 {
                    self.err(
                        CheckErrorKind::InvalidLinOp,
                        span,
                        format!(
                            "LowRank factor must have shape [{dim:?}, rank], got {:?}",
                            f_ty.dims
                        ),
                    );
                }
                Ty {
                    dtype: Dtype::Real,
                    dims: vec![*dim, *dim],
                    support: Support::Spd(*dim),
                    stage: f_ty.stage.join(d_ty.stage),
                }
            }
            LinOp::Kron(a, b) => {
                let ta = self.check_linop(a, active_plates, span);
                let tb = self.check_linop(b, active_plates, span);
                let dims = if ta.dims.len() == 2
                    && ta.dims[0] == ta.dims[1]
                    && tb.dims.len() == 2
                    && tb.dims[0] == tb.dims[1]
                {
                    vec![ta.dims[0], tb.dims[0], ta.dims[0], tb.dims[0]]
                } else {
                    self.err(
                        CheckErrorKind::InvalidLinOp,
                        span,
                        format!(
                            "LinOp::Kron expects two 2D square operators, got {:?} and {:?}",
                            ta.dims, tb.dims
                        ),
                    );
                    ta.dims
                };
                Ty {
                    dtype: Dtype::Real,
                    dims,
                    support: Support::Real,
                    stage: ta.stage.join(tb.stage),
                }
            }
            LinOp::BlockDiag { dim, block } => {
                if active_plates.contains(dim) {
                    let dim_name = self.model.dim(*dim).map_or("?", |d| d.name.as_str());
                    self.err(
                        CheckErrorKind::PlateMismatch,
                        span,
                        format!(
                            "BlockDiag dimension `{dim_name}` ({dim:?}) duplicates an already-active plate dimension"
                        ),
                    );
                }
                let mut inner_plates = active_plates.to_vec();
                inner_plates.push(*dim);
                let tb = self.check_linop(block, &inner_plates, span);
                let mut dims = vec![*dim];
                dims.extend(tb.dims);
                Ty {
                    dtype: Dtype::Real,
                    dims,
                    support: Support::Real,
                    stage: tb.stage,
                }
            }
            LinOp::Kernel {
                dim,
                kernel,
                inputs,
                params,
            } => {
                if params.len() != kernel.param_count() {
                    self.err(
                        CheckErrorKind::InvalidLinOp,
                        span,
                        format!(
                            "GP kernel {kernel:?} expects {} params, got {}",
                            kernel.param_count(),
                            params.len()
                        ),
                    );
                }
                let in_ty = self.infer_expr(*inputs, active_plates, false);
                if in_ty.dims.first().copied() != Some(*dim) {
                    self.err(
                        CheckErrorKind::InvalidLinOp,
                        span,
                        format!(
                            "GP kernel {kernel:?} inputs must lead with dim {dim:?}, got {:?}",
                            in_ty.dims
                        ),
                    );
                }
                let mut stage = in_ty.stage;
                for &p in params {
                    let pt = self.infer_expr(p, active_plates, false);
                    stage = stage.join(pt.stage);
                    if !pt.dims.is_empty() {
                        self.err(
                            CheckErrorKind::InvalidLinOp,
                            span,
                            format!("GP kernel {kernel:?} hyperparameters must be scalar"),
                        );
                    }
                }
                Ty {
                    dtype: Dtype::Real,
                    dims: vec![*dim, *dim],
                    support: Support::Spd(*dim),
                    stage,
                }
            }
            LinOp::StateSpace {
                seq_dim,
                transition,
                process_cov,
            } => {
                if !matches!(
                    self.model.dim(*seq_dim).map(|d| &d.kind),
                    Some(DimKind::Seq)
                ) {
                    self.err(
                        CheckErrorKind::ExpectedSeqDim,
                        span,
                        format!("StateSpace requires a Seq dimension, got {seq_dim:?}"),
                    );
                }
                let tt = self.infer_expr(*transition, active_plates, false);
                let qt = self.infer_expr(*process_cov, active_plates, false);
                Ty {
                    dtype: Dtype::Real,
                    dims: vec![*seq_dim, *seq_dim],
                    support: Support::Spd(*seq_dim),
                    stage: tt.stage.join(qt.stage),
                }
            }
            LinOp::Sum(ops) => {
                if ops.is_empty() {
                    self.err(
                        CheckErrorKind::InvalidLinOp,
                        span,
                        "LinOp::Sum cannot be empty",
                    );
                    return Ty::scalar_real(Stage::Static);
                }
                let first = self.check_linop(&ops[0], active_plates, span);
                let mut stage = first.stage;
                for other in ops.iter().skip(1) {
                    let t = self.check_linop(other, active_plates, span);
                    stage = stage.join(t.stage);
                    if t.dims != first.dims {
                        self.err(
                            CheckErrorKind::DimMismatch,
                            span,
                            format!(
                                "LinOp::Sum operand dims {:?} do not match {:?}",
                                t.dims, first.dims
                            ),
                        );
                    }
                }
                Ty { stage, ..first }
            }
            LinOp::Scale { scalar, op } => {
                let st = self.infer_expr(*scalar, active_plates, false);
                if !st.dims.is_empty() {
                    self.err(
                        CheckErrorKind::InvalidLinOp,
                        span,
                        "LinOp::Scale multiplier must be scalar",
                    );
                }
                let ot = self.check_linop(op, active_plates, span);
                Ty {
                    stage: st.stage.join(ot.stage),
                    ..ot
                }
            }
            LinOp::Congruence { design, inner } => {
                let dt = self.infer_expr(*design, active_plates, false);
                let mut stage = dt.stage;
                if dt.dims.len() != 2 {
                    self.err(
                        CheckErrorKind::InvalidLinOp,
                        span,
                        format!("Congruence design matrix must be 2D, got {:?}", dt.dims),
                    );
                    return Ty::scalar_real(stage);
                }
                let row_dim = dt.dims[0];
                let col_dim = dt.dims[1];
                if let Some(m) = inner {
                    let mt = self.check_linop(m, active_plates, span);
                    stage = stage.join(mt.stage);
                    if mt.dims != [row_dim, row_dim] {
                        self.err(
                            CheckErrorKind::DimMismatch,
                            span,
                            format!(
                                "Congruence inner operator dims {:?} must match [{row_dim:?}, {row_dim:?}]",
                                mt.dims
                            ),
                        );
                    }
                }
                Ty {
                    dtype: Dtype::Real,
                    dims: vec![col_dim, col_dim],
                    support: Support::Spd(col_dim),
                    stage,
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn infer_scan(
        &mut self,
        seq_dim: DimId,
        init: ExprId,
        carry_var: VarId,
        body: ExprId,
        output: ScanOutput,
        span: SourceSpan,
        active_plates: &[DimId],
    ) -> Ty {
        match self.model.dim(seq_dim) {
            None => self.err(
                CheckErrorKind::UnknownRef,
                span,
                format!("Scan references unknown dim {seq_dim:?}"),
            ),
            Some(d) if !matches!(d.kind, DimKind::Seq) => self.err(
                CheckErrorKind::ExpectedSeqDim,
                span,
                format!(
                    "Scan requires a Seq dimension, but `{}` is {:?}",
                    d.name, d.kind
                ),
            ),
            Some(_) => {}
        }

        let init_ty = self.infer_expr(init, active_plates, false);
        if let Some(cv) = self.model.var(carry_var)
            && !dims_equal(&cv.ty.dims, &init_ty.dims)
        {
            self.err(
                CheckErrorKind::DimMismatch,
                span,
                format!(
                    "Scan carry `{}` dims {:?} do not match init dims {:?}",
                    cv.name, cv.ty.dims, init_ty.dims
                ),
            );
        }

        let mut scan_plates = active_plates.to_vec();
        scan_plates.push(seq_dim);
        let body_ty = self.infer_expr(body, &scan_plates, false);
        if !dims_equal(&body_ty.dims, &init_ty.dims) {
            self.err(
                CheckErrorKind::DimMismatch,
                span,
                format!(
                    "Scan body dims {:?} must match init carry dims {:?}",
                    body_ty.dims, init_ty.dims
                ),
            );
        }

        let mut out_dims = Vec::new();
        if output == ScanOutput::All {
            out_dims.push(seq_dim);
        }
        out_dims.extend_from_slice(&init_ty.dims);
        Ty {
            dtype: init_ty.dtype,
            dims: out_dims,
            support: Support::Real,
            stage: init_ty.stage.join(body_ty.stage),
        }
    }

    fn fmt_dim_name(&self, dim: DimId) -> String {
        self.model
            .dim(dim)
            .map_or_else(|| format!("{dim:?}"), |d| d.name.clone())
    }

    fn fmt_dtype_with_dims(&self, dtype: Dtype) -> String {
        match dtype {
            Dtype::Real => "real".to_owned(),
            Dtype::Int => "int".to_owned(),
            Dtype::Bool => "bool".to_owned(),
            Dtype::Index(d) => format!("index[{}]", self.fmt_dim_name(d)),
        }
    }

    fn fmt_support_with_dims(&self, support: &Support) -> String {
        match support {
            Support::Finite(d) => format!("finite[{}]", self.fmt_dim_name(*d)),
            Support::Simplex(d) => format!("simplex[{}]", self.fmt_dim_name(*d)),
            Support::Ordered(d) => format!("ordered[{}]", self.fmt_dim_name(*d)),
            Support::PositiveOrdered(d) => format!("positive_ordered[{}]", self.fmt_dim_name(*d)),
            Support::ZeroSum(d) => format!("zero_sum[{}]", self.fmt_dim_name(*d)),
            Support::CholCorr(d) => format!("chol_corr[{}]", self.fmt_dim_name(*d)),
            Support::CholCov(r, c) => {
                if r == c {
                    format!("chol_cov[{}]", self.fmt_dim_name(*r))
                } else {
                    format!(
                        "chol_cov[{}, {}]",
                        self.fmt_dim_name(*r),
                        self.fmt_dim_name(*c)
                    )
                }
            }
            Support::Spd(d) => format!("spd[{}]", self.fmt_dim_name(*d)),
            Support::UnitVector(d) => format!("unit_vector[{}]", self.fmt_dim_name(*d)),
            other => format!("{other:?}"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GuardBranch {
    Then,
    Else,
}

fn escape_json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out
}

fn has_cycle(
    node: VarId,
    deps: &BTreeMap<VarId, BTreeSet<VarId>>,
    state: &mut BTreeMap<VarId, u8>,
) -> bool {
    state.insert(node, 1);
    if let Some(neighbors) = deps.get(&node) {
        for &next in neighbors {
            match state.get(&next).copied().unwrap_or(0) {
                1 => return true,
                0 if has_cycle(next, deps, state) => return true,
                _ => {}
            }
        }
    }
    state.insert(node, 2);
    false
}

/// Checks if two dimension lists have identical named axes in identical order.
fn dims_equal(a: &[DimId], b: &[DimId]) -> bool {
    a == b
}

/// Returns `true` if `a` and `b` have the same length and same set of distinct axes in a
/// different order (i.e. a transpose).
fn is_transposed_dims(a: &[DimId], b: &[DimId]) -> bool {
    if a == b || a.len() != b.len() {
        return false;
    }
    let set_a: BTreeSet<DimId> = a.iter().copied().collect();
    let set_b: BTreeSet<DimId> = b.iter().copied().collect();
    set_a.len() == a.len() && set_a == set_b
}

/// Returns `true` if every `DimId` in `sub` appears in `sup` in the same relative order.
#[must_use]
pub fn is_subsequence(sub: &[DimId], sup: &[DimId]) -> bool {
    let mut sup_iter = sup.iter();
    sub.iter().all(|d| sup_iter.any(|x| x == d))
}

/// Strict `DimId`-identity broadcasting (RFC §8 Rule 4):
/// - Identical dims -> keep
/// - Scalar `[]` with any dims -> take the non-scalar dims
/// - One operand's dim list is a strict order-preserving subsequence of the other's
///   (with distinct axes) -> take the superset
/// - Transposed equal-length dims (e.g., `[A, B]` vs `[B, A]`), out-of-order subsets
///   (e.g., `[B, A]` vs `[A, B, C]`), or disjoint non-empty dims -> REJECT!
///
/// # Errors
/// Returns a diagnostic message describing why `a` and `b` cannot be broadcast.
pub fn combine_dims_strict(a: &[DimId], b: &[DimId]) -> Result<Vec<DimId>, String> {
    if a == b {
        return Ok(a.to_vec());
    }
    if a.is_empty() {
        return Ok(b.to_vec());
    }
    if b.is_empty() {
        return Ok(a.to_vec());
    }
    let set_a: BTreeSet<DimId> = a.iter().copied().collect();
    let set_b: BTreeSet<DimId> = b.iter().copied().collect();
    // If either has duplicate dims (e.g. [N, N]), require exact match or scalar
    if set_a.len() != a.len() || set_b.len() != b.len() {
        return Err(format!(
            "cannot broadcast repeated-axis dims {a:?} with {b:?}; use explicit expand or contract"
        ));
    }
    if a.len() == b.len() {
        if set_a == set_b {
            return Err(format!(
                "transposed dims {a:?} and {b:?} cannot be implicitly zipped; align axes explicitly before combining"
            ));
        }
        return Err(format!(
            "forbidden implicit outer broadcast between distinct dims {a:?} and {b:?} (broadcasting is strictly by DimId identity; use `plate` or `expand`)"
        ));
    }
    if is_subsequence(a, b) {
        return Ok(b.to_vec());
    }
    if is_subsequence(b, a) {
        return Ok(a.to_vec());
    }
    if set_a.is_subset(&set_b) || set_b.is_subset(&set_a) {
        return Err(format!(
            "transposed subset dims {a:?} and {b:?} cannot be implicitly broadcast; shared axes must appear in the same relative order"
        ));
    }
    Err(format!(
        "forbidden implicit outer broadcast between distinct dims {a:?} and {b:?} (broadcasting is strictly by DimId identity; use `plate` or `expand`)"
    ))
}

/// Combines one or more dimension lists under strict order-preserving `DimId` subsequence
/// broadcasting: every operand must be scalar, identical to, or an order-preserving subsequence
/// of a single maximal-rank operand.
///
/// # Errors
/// Returns a diagnostic message if any operand conflicts with the maximal-rank layout.
pub fn combine_dims_nary(dim_lists: &[&[DimId]]) -> Result<Vec<DimId>, String> {
    let Some(max_dims) = dim_lists
        .iter()
        .copied()
        .filter(|d| !d.is_empty())
        .max_by_key(|d| d.len())
    else {
        return Ok(Vec::new());
    };
    for &dims in dim_lists {
        let combined = combine_dims_strict(dims, max_dims)?;
        if combined != max_dims {
            return Err(format!(
                "incompatible dims {dims:?} and {max_dims:?} in broadcast"
            ));
        }
    }
    Ok(max_dims.to_vec())
}

/// Projects a multi-index `var_coords` along `var_dims` into a row-major flat index of a tensor
/// with layout `(bound_dims, bound_shape)`.
///
/// - When `bound_dims` is empty (scalar), returns `0`.
/// - When `bound_dims == var_dims` (including repeated axes such as `[K, K]` or `[G, K, K]`),
///   uses exact positional indexing so repeated dimensions never collapse onto the diagonal.
/// - Otherwise matches `bound_dims` as an ordered subsequence of `var_dims` and rejects any
///   ambiguous broadcast over a repeated dimension.
///
/// # Errors
/// Returns an error string if `bound_dims` is incompatible or ambiguous with respect to `var_dims`.
pub fn project_broadcast_flat_index(
    bound_dims: &[DimId],
    bound_shape: &[usize],
    var_dims: &[DimId],
    var_coords: &[usize],
) -> Result<usize, String> {
    if bound_dims.is_empty() {
        return Ok(0);
    }
    if bound_dims.len() != bound_shape.len() {
        return Err(format!(
            "bound dims len {} != bound shape len {}",
            bound_dims.len(),
            bound_shape.len()
        ));
    }
    if var_dims.len() != var_coords.len() {
        return Err(format!(
            "variable dims len {} != variable coords len {}",
            var_dims.len(),
            var_coords.len()
        ));
    }
    if bound_dims == var_dims {
        let mut flat = 0usize;
        for (&coord, &sz) in var_coords.iter().zip(bound_shape) {
            flat = flat * sz + coord;
        }
        return Ok(flat);
    }
    let mut cursor = 0usize;
    let mut flat = 0usize;
    for (&bd, &sz) in bound_dims.iter().zip(bound_shape) {
        let bound_count = bound_dims.iter().filter(|&&d| d == bd).count();
        let var_count = var_dims.iter().filter(|&&vd| vd == bd).count();
        if bound_count != var_count {
            return Err(format!(
                "ambiguous broadcast of repeated dim {bd:?} from {bound_dims:?} to {var_dims:?}"
            ));
        }
        let rel = var_dims[cursor..]
            .iter()
            .position(|&vd| vd == bd)
            .ok_or_else(|| {
                format!(
                    "support bound dims {bound_dims:?} are not an ordered subset of variable dims {var_dims:?}"
                )
            })?;
        let pos = cursor + rel;
        flat = flat * sz + var_coords[pos];
        cursor = pos + 1;
    }
    Ok(flat)
}

/// Returns `true` if `id` transitively references any [`Atom::PlateIndex`].
#[must_use]
pub fn expr_uses_plate_index(exprs: &ExprStore, id: ExprId) -> bool {
    fn walk(exprs: &ExprStore, id: ExprId, seen: &mut BTreeSet<ExprId>) -> bool {
        if !seen.insert(id) {
            return false;
        }
        let Some(node) = exprs.get(id) else {
            return false;
        };
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::PlateIndex(_),
                ..
            } => true,
            ExprKind::Atom { .. } => false,
            ExprKind::Map { args, .. } | ExprKind::Call { args, .. } => {
                args.iter().any(|&a| walk(exprs, a, seen))
            }
            ExprKind::Reduce { arg, .. } => walk(exprs, *arg, seen),
            ExprKind::Gather { source, index, .. } => {
                walk(exprs, *source, seen) || walk(exprs, *index, seen)
            }
            ExprKind::Contract { inputs, .. } => inputs.iter().any(|&(e, _)| walk(exprs, e, seen)),
            ExprKind::Scan { init, body, .. } => {
                walk(exprs, *init, seen) || walk(exprs, *body, seen)
            }
            ExprKind::LinOp(op) => linop_uses_plate_index(exprs, op, seen),
        }
    }
    fn linop_uses_plate_index(exprs: &ExprStore, op: &LinOp, seen: &mut BTreeSet<ExprId>) -> bool {
        match op {
            LinOp::Diag { diag, .. } => walk(exprs, *diag, seen),
            LinOp::Dense { matrix, .. } => walk(exprs, *matrix, seen),
            LinOp::Sparse { values, .. } => walk(exprs, *values, seen),
            LinOp::LowRank { factor, diag, .. } => {
                walk(exprs, *factor, seen) || walk(exprs, *diag, seen)
            }
            LinOp::Kron(a, b) => {
                linop_uses_plate_index(exprs, a, seen) || linop_uses_plate_index(exprs, b, seen)
            }
            LinOp::BlockDiag { block, .. } => linop_uses_plate_index(exprs, block, seen),
            LinOp::Kernel { inputs, params, .. } => {
                walk(exprs, *inputs, seen) || params.iter().any(|&e| walk(exprs, e, seen))
            }
            LinOp::StateSpace {
                transition,
                process_cov,
                ..
            } => walk(exprs, *transition, seen) || walk(exprs, *process_cov, seen),
            LinOp::Sum(ops) => ops.iter().any(|o| linop_uses_plate_index(exprs, o, seen)),
            LinOp::Scale { scalar, op } => {
                walk(exprs, *scalar, seen) || linop_uses_plate_index(exprs, op, seen)
            }
            LinOp::Congruence { design, inner } => {
                walk(exprs, *design, seen)
                    || inner
                        .as_deref()
                        .is_some_and(|m| linop_uses_plate_index(exprs, m, seen))
            }
        }
    }
    walk(exprs, id, &mut BTreeSet::new())
}

/// Infers the static output dimension list of `expr_id` without evaluating it
/// (used by guarded `select` to preserve RFC §8 Rule 2 short-circuiting while broadcasting
/// the taken branch to the full expression layout).
///
/// # Errors
/// Returns a diagnostic message if `expr_id` references an unknown node/variable or contains
/// an invalid broadcast/gather/contract layout.
#[allow(clippy::too_many_lines)]
pub fn infer_expr_dims<F>(
    exprs: &ExprStore,
    expr_id: ExprId,
    var_dims: &F,
) -> Result<Vec<DimId>, String>
where
    F: Fn(VarId) -> Option<Vec<DimId>>,
{
    fn linop_dims<F>(exprs: &ExprStore, op: &LinOp, var_dims: &F) -> Result<Vec<DimId>, String>
    where
        F: Fn(VarId) -> Option<Vec<DimId>>,
    {
        match op {
            LinOp::Diag { dim, .. }
            | LinOp::Dense { dim, .. }
            | LinOp::Sparse { dim, .. }
            | LinOp::LowRank { dim, .. }
            | LinOp::Kernel { dim, .. } => Ok(vec![*dim, *dim]),
            LinOp::StateSpace { seq_dim, .. } => Ok(vec![*seq_dim, *seq_dim]),
            LinOp::Kron(a, b) => {
                let da = linop_dims(exprs, a, var_dims)?;
                let db = linop_dims(exprs, b, var_dims)?;
                if da.len() == 2 && da[0] == da[1] && db.len() == 2 && db[0] == db[1] {
                    Ok(vec![da[0], db[0], da[0], db[0]])
                } else {
                    Ok(da)
                }
            }
            LinOp::Scale { op: a, .. } => linop_dims(exprs, a, var_dims),
            LinOp::BlockDiag { dim, block } => {
                let mut dims = vec![*dim];
                dims.extend(linop_dims(exprs, block, var_dims)?);
                Ok(dims)
            }
            LinOp::Sum(ops) => {
                let first = ops
                    .first()
                    .ok_or_else(|| "LinOp::Sum cannot be empty".to_owned())?;
                linop_dims(exprs, first, var_dims)
            }
            LinOp::Congruence { design, .. } => {
                let dt = infer_expr_dims(exprs, *design, var_dims)?;
                if dt.len() == 2 {
                    Ok(vec![dt[1], dt[1]])
                } else {
                    Err(format!("Congruence design matrix must be 2D, got {dt:?}"))
                }
            }
        }
    }

    let node = exprs
        .get(expr_id)
        .ok_or_else(|| format!("unknown expr {expr_id:?}"))?;
    match &node.kind {
        ExprKind::Atom { atom, dims } => match *atom {
            Atom::Const(_) | Atom::PlateIndex(_) => Ok(Vec::new()),
            Atom::Fill { .. } => Ok(dims.clone()),
            Atom::Ref(vid) => var_dims(vid)
                .ok_or_else(|| format!("unresolved variable {vid:?} during dim inference")),
        },
        ExprKind::Map { op, args } => {
            if let MapOp::Expand(new_dim) = *op {
                let mut ds = infer_expr_dims(exprs, args[0], var_dims)?;
                if !ds.contains(&new_dim) {
                    ds.push(new_dim);
                }
                return Ok(ds);
            }
            let mut lists = Vec::with_capacity(args.len());
            for &a in args {
                lists.push(infer_expr_dims(exprs, a, var_dims)?);
            }
            let refs: Vec<&[DimId]> = lists.iter().map(Vec::as_slice).collect();
            combine_dims_nary(&refs)
        }
        ExprKind::Reduce { arg, dims, .. } => {
            let mut out = infer_expr_dims(exprs, *arg, var_dims)?;
            for &rd in dims {
                if let Some(pos) = out.iter().position(|&d| d == rd) {
                    out.remove(pos);
                } else {
                    return Err(format!("cannot reduce dim {rd:?} missing from {out:?}"));
                }
            }
            Ok(out)
        }
        ExprKind::Gather {
            source,
            dim,
            axis,
            index,
        } => {
            let src = infer_expr_dims(exprs, *source, var_dims)?;
            let idx = infer_expr_dims(exprs, *index, var_dims)?;
            let remove_pos = src
                .iter()
                .enumerate()
                .filter_map(|(pos, &d)| (d == *dim).then_some(pos))
                .nth(*axis)
                .ok_or_else(|| {
                    format!("gather dim {dim:?} occurrence {axis} missing from {src:?}")
                })?;
            let mut out = Vec::with_capacity(src.len() - 1 + idx.len());
            out.extend_from_slice(&src[..remove_pos]);
            out.extend_from_slice(&idx);
            out.extend_from_slice(&src[remove_pos + 1..]);
            Ok(out)
        }
        ExprKind::Contract { inputs, output } => {
            let mut labels: BTreeMap<u8, DimId> = BTreeMap::new();
            for (eid, lbls) in inputs {
                let dims = infer_expr_dims(exprs, *eid, var_dims)?;
                for (&l, &d) in lbls.iter().zip(&dims) {
                    labels.entry(l).or_insert(d);
                }
            }
            output
                .iter()
                .map(|l| {
                    labels
                        .get(l)
                        .copied()
                        .ok_or_else(|| format!("contract output label {l} missing from inputs"))
                })
                .collect()
        }
        ExprKind::LinOp(lo) => linop_dims(exprs, lo, var_dims),
        ExprKind::Scan {
            seq_dim,
            init,
            output,
            ..
        } => {
            let init_dims = infer_expr_dims(exprs, *init, var_dims)?;
            let mut out = Vec::new();
            if *output == ScanOutput::All {
                out.push(*seq_dim);
            }
            out.extend(init_dims);
            Ok(out)
        }
        ExprKind::Call { kernel, args } => {
            let name = kernel.0.as_str();
            if is_ode_kernel(name) || parse_user_ode_kernel(name).is_some() {
                if args.len() >= 3 {
                    let y0_dims = infer_expr_dims(exprs, args[0], var_dims)?;
                    let ts_dims = infer_expr_dims(exprs, args[2], var_dims)?;
                    if y0_dims.len() == 1 && ts_dims.len() == 1 {
                        return Ok(vec![ts_dims[0], y0_dims[0]]);
                    }
                }
                return Ok(Vec::new());
            }
            if parse_user_algebra_kernel(name).is_some() {
                if let Some(&guess) = args.first() {
                    return infer_expr_dims(exprs, guess, var_dims);
                }
                return Ok(Vec::new());
            }
            if (name == VEC_LIKE_KERNEL || name == SCATTER_KERNEL) && !args.is_empty() {
                return infer_expr_dims(exprs, args[0], var_dims);
            }
            if (name == QR_THIN_Q_KERNEL || name == THIN_QR_Q_AST_KERNEL) && args.len() == 1 {
                return infer_expr_dims(exprs, args[0], var_dims);
            }
            if (name == QR_THIN_R_KERNEL || name == THIN_QR_R_AST_INV_KERNEL) && args.len() == 1 {
                let dims = infer_expr_dims(exprs, args[0], var_dims)?;
                if dims.len() == 2 {
                    return Ok(vec![dims[1], dims[1]]);
                }
            }
            if name == PARTIAL_CENTER_FWD_KERNEL && args.len() >= 4 {
                return infer_expr_dims(exprs, args[2], var_dims);
            }
            if name == CIRCULANT_GP_WHITEN_KERNEL && args.len() >= 10 {
                let x_dims = infer_expr_dims(exprs, args[1], var_dims)?;
                if let Some(&d0) = x_dims.first() {
                    return Ok(vec![d0]);
                }
            }
            if name == MATRIX_INVERSE_KERNEL && args.len() == 1 {
                return infer_expr_dims(exprs, args[0], var_dims);
            }
            if let Some(linalg) = LinalgKernel::from_name(name) {
                let mut arg_dims_owned = Vec::with_capacity(args.len());
                for &a in args {
                    arg_dims_owned.push(infer_expr_dims(exprs, a, var_dims)?);
                }
                let slices: Vec<&[DimId]> = arg_dims_owned.iter().map(Vec::as_slice).collect();
                return linalg.infer_dims(&slices);
            }
            Ok(Vec::new())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Size;

    #[allow(clippy::too_many_lines)]
    fn build_hmm_guard_model(guarded: bool) -> Model {
        let mut m = Model::new("hmm_guard", None, SourceSpan::SYNTHETIC);
        let time = m.add_dim("t", Size::Static(5), DimKind::Seq, SourceSpan::SYNTHETIC);
        let state = m.add_dim(
            "State",
            Size::Static(2),
            DimKind::Set,
            SourceSpan::SYNTHETIC,
        );

        let pi = m.add_var(
            "pi",
            VarKind::Param,
            Ty {
                dtype: Dtype::Real,
                dims: vec![state],
                support: Support::Simplex(state),
                stage: Stage::Param,
            },
            None,
            SourceSpan::SYNTHETIC,
        );
        let trans = m.add_var(
            "trans",
            VarKind::Param,
            Ty {
                dtype: Dtype::Real,
                dims: vec![state, state],
                support: Support::Simplex(state),
                stage: Stage::Param,
            },
            None,
            SourceSpan::SYNTHETIC,
        );
        let z = m.add_var(
            "z",
            VarKind::Param,
            Ty {
                dtype: Dtype::Int,
                dims: vec![time],
                support: Support::Finite(state),
                stage: Stage::Param,
            },
            None,
            SourceSpan::SYNTHETIC,
        );

        let t_idx = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::PlateIndex(time),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        let zero = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Int(0)),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        let one = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Int(1)),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        let z_ref = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(z),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        let z_t = m.exprs.push(
            ExprKind::Gather {
                source: z_ref,
                dim: time,
                axis: 0,
                index: t_idx,
            },
            SourceSpan::SYNTHETIC,
        );
        let t_minus_1 = m.exprs.push(
            ExprKind::Map {
                op: MapOp::Sub,
                args: vec![t_idx, one],
            },
            SourceSpan::SYNTHETIC,
        );
        let z_prev = m.exprs.push(
            ExprKind::Gather {
                source: z_ref,
                dim: time,
                axis: 0,
                index: t_minus_1,
            },
            SourceSpan::SYNTHETIC,
        );
        let trans_ref = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(trans),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        let trans_prev = m.exprs.push(
            ExprKind::Gather {
                source: trans_ref,
                dim: state,
                axis: 0,
                index: z_prev,
            },
            SourceSpan::SYNTHETIC,
        );
        let probs = if guarded {
            let pi_ref = m.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Ref(pi),
                    dims: Vec::new(),
                },
                SourceSpan::SYNTHETIC,
            );
            let cond = m.exprs.push(
                ExprKind::Map {
                    op: MapOp::Eq,
                    args: vec![t_idx, zero],
                },
                SourceSpan::SYNTHETIC,
            );
            m.exprs.push(
                ExprKind::Map {
                    op: MapOp::Select,
                    args: vec![cond, pi_ref, trans_prev],
                },
                SourceSpan::SYNTHETIC,
            )
        } else {
            trans_prev
        };

        m.add_factor(
            vec![time],
            FactorKind::Dist {
                family: DistFamily::Categorical,
                value: z_t,
                args: vec![probs],
                role: FactorRole::Latent,
            },
            SourceSpan::SYNTHETIC,
        );
        m
    }

    #[test]
    fn accepts_guarded_hmm_prev_index_without_annotations() {
        let model = build_hmm_guard_model(true);
        assert!(
            check_model(&model).is_ok(),
            "select(t == 0, pi, trans[z[t - 1]]) must refine t >= 1 in else branch"
        );
    }

    #[test]
    fn rejects_unguarded_hmm_prev_index_with_n30_json() {
        let model = build_hmm_guard_model(false);
        let errs = check_model(&model).expect_err("unguarded z[t - 1] must be refused with N30");
        let n30 = errs
            .iter()
            .find(|e| e.kind == CheckErrorKind::UnguardedIndex)
            .expect("expected UnguardedIndex (N30) error");
        assert_eq!(
            n30.to_json(),
            "{\"status\":\"refused\",\"code\":\"N30\",\"counterexample\":{\"t\":0},\"missing_fact\":\"1 <= t\"}"
        );
    }

    #[allow(clippy::too_many_lines)]
    fn build_ar2_guard_model(guard_kind: &str) -> Model {
        let mut m = Model::new("ar2_guard", None, SourceSpan::SYNTHETIC);
        let time = m.add_dim("t", Size::Static(8), DimKind::Seq, SourceSpan::SYNTHETIC);
        let y = m.add_var(
            "y",
            VarKind::Data,
            Ty {
                dtype: Dtype::Real,
                dims: vec![time],
                support: Support::Real,
                stage: Stage::Data,
            },
            None,
            SourceSpan::SYNTHETIC,
        );
        let t_idx = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::PlateIndex(time),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        let zero_f = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(0.0)),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        let one_f = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(1.0)),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        let one_i = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Int(1)),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        let two_i = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Int(2)),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        let y_ref = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(y),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        let y_t = m.exprs.push(
            ExprKind::Gather {
                source: y_ref,
                dim: time,
                axis: 0,
                index: t_idx,
            },
            SourceSpan::SYNTHETIC,
        );
        let t_m2 = m.exprs.push(
            ExprKind::Map {
                op: MapOp::Sub,
                args: vec![t_idx, two_i],
            },
            SourceSpan::SYNTHETIC,
        );
        let y_m2 = m.exprs.push(
            ExprKind::Gather {
                source: y_ref,
                dim: time,
                axis: 0,
                index: t_m2,
            },
            SourceSpan::SYNTHETIC,
        );
        let mu = match guard_kind {
            "ge2" => {
                let cond = m.exprs.push(
                    ExprKind::Map {
                        op: MapOp::Ge,
                        args: vec![t_idx, two_i],
                    },
                    SourceSpan::SYNTHETIC,
                );
                m.exprs.push(
                    ExprKind::Map {
                        op: MapOp::Select,
                        args: vec![cond, y_m2, zero_f],
                    },
                    SourceSpan::SYNTHETIC,
                )
            }
            "gt1" => {
                let cond = m.exprs.push(
                    ExprKind::Map {
                        op: MapOp::Gt,
                        args: vec![t_idx, one_i],
                    },
                    SourceSpan::SYNTHETIC,
                );
                m.exprs.push(
                    ExprKind::Map {
                        op: MapOp::Select,
                        args: vec![cond, y_m2, zero_f],
                    },
                    SourceSpan::SYNTHETIC,
                )
            }
            "lt2" => {
                let cond = m.exprs.push(
                    ExprKind::Map {
                        op: MapOp::Lt,
                        args: vec![t_idx, two_i],
                    },
                    SourceSpan::SYNTHETIC,
                );
                m.exprs.push(
                    ExprKind::Map {
                        op: MapOp::Select,
                        args: vec![cond, zero_f, y_m2],
                    },
                    SourceSpan::SYNTHETIC,
                )
            }
            "le1" => {
                let cond = m.exprs.push(
                    ExprKind::Map {
                        op: MapOp::Le,
                        args: vec![t_idx, one_i],
                    },
                    SourceSpan::SYNTHETIC,
                );
                m.exprs.push(
                    ExprKind::Map {
                        op: MapOp::Select,
                        args: vec![cond, zero_f, y_m2],
                    },
                    SourceSpan::SYNTHETIC,
                )
            }
            "ge1_bad" => {
                let cond = m.exprs.push(
                    ExprKind::Map {
                        op: MapOp::Ge,
                        args: vec![t_idx, one_i],
                    },
                    SourceSpan::SYNTHETIC,
                );
                m.exprs.push(
                    ExprKind::Map {
                        op: MapOp::Select,
                        args: vec![cond, y_m2, zero_f],
                    },
                    SourceSpan::SYNTHETIC,
                )
            }
            _ => unreachable!(),
        };
        m.add_factor(
            vec![time],
            FactorKind::Dist {
                family: DistFamily::Normal,
                value: y_t,
                args: vec![mu, one_f],
                role: FactorRole::Observed,
            },
            SourceSpan::SYNTHETIC,
        );
        m
    }

    #[test]
    fn accepts_multilag_ar2_guards() {
        for kind in ["ge2", "gt1", "lt2", "le1"] {
            let model = build_ar2_guard_model(kind);
            assert!(
                check_model(&model).is_ok(),
                "expected multi-lag AR(2) guard `{kind}` to pass check_model"
            );
        }
    }

    #[test]
    fn rejects_underguarded_ar2_with_t1_counterexample() {
        let model = build_ar2_guard_model("ge1_bad");
        let errs = check_model(&model).expect_err("select(t >= 1, y[t - 2], 0) must fail N30");
        let n30 = errs
            .iter()
            .find(|e| e.kind == CheckErrorKind::UnguardedIndex)
            .expect("expected UnguardedIndex (N30)");
        assert_eq!(
            n30.to_json(),
            "{\"status\":\"refused\",\"code\":\"N30\",\"counterexample\":{\"t\":1},\"missing_fact\":\"2 <= t\"}"
        );
    }

    fn build_nested_plate_observe_model(same_dim: bool) -> Model {
        let mut m = Model::new("nested_plate_obs", None, SourceSpan::SYNTHETIC);
        let d0 = m.add_dim("J", Size::Static(2), DimKind::Set, SourceSpan::SYNTHETIC);
        let d1 = if same_dim {
            d0
        } else {
            m.add_dim("K", Size::Static(2), DimKind::Set, SourceSpan::SYNTHETIC)
        };
        let y = m.add_var(
            "y",
            VarKind::Data,
            Ty {
                dtype: Dtype::Real,
                dims: vec![d0, d1],
                support: Support::Real,
                stage: Stage::Data,
            },
            None,
            SourceSpan::SYNTHETIC,
        );
        let y_ref = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(y),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        let idx0 = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::PlateIndex(d0),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        let idx1 = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::PlateIndex(d1),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        let y_row = m.exprs.push(
            ExprKind::Gather {
                source: y_ref,
                dim: d0,
                axis: 0,
                index: idx0,
            },
            SourceSpan::SYNTHETIC,
        );
        let y_ij = m.exprs.push(
            ExprKind::Gather {
                source: y_row,
                dim: d1,
                axis: 0,
                index: idx1,
            },
            SourceSpan::SYNTHETIC,
        );
        let zero = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(0.0)),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        let one = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(1.0)),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        m.add_factor(
            vec![d0, d1],
            FactorKind::Dist {
                family: DistFamily::Normal,
                value: y_ij,
                args: vec![zero, one],
                role: FactorRole::Observed,
            },
            SourceSpan::SYNTHETIC,
        );
        m
    }

    #[test]
    fn rejects_programmatic_duplicate_plate_dim_issue_209() {
        let bad = build_nested_plate_observe_model(true);
        let errs =
            check_model(&bad).expect_err("Pass 0 must reject duplicate DimId in factor.plates");
        assert!(
            errs.iter().any(|e| {
                e.kind == CheckErrorKind::PlateMismatch
                    && e.message.contains("duplicate plate dimension")
            }),
            "expected PlateMismatch for duplicate plate dimension, got: {errs:?}"
        );
    }

    #[test]
    fn accepts_programmatic_distinct_nested_plate_dims() {
        let good = build_nested_plate_observe_model(false);
        assert!(
            check_model(&good).is_ok(),
            "Pass 0 must accept distinct nested plate dims [J, K]"
        );
    }

    fn build_plated_potential_model(reduce_leftover: bool, index_a: bool) -> Model {
        let span = SourceSpan::SYNTHETIC;
        let mut model = Model::new("plated_potential", None, span);
        let dim_k = model.add_dim("K", Size::Static(2), DimKind::Set, span);
        let a_dims = if index_a {
            vec![dim_k, dim_k]
        } else {
            vec![dim_k]
        };
        let var_a = model.add_var(
            "a",
            VarKind::Data,
            Ty {
                dtype: Dtype::Real,
                dims: a_dims,
                support: Support::Real,
                stage: Stage::Data,
            },
            None,
            span,
        );
        let var_b = model.add_var(
            "b",
            VarKind::Param,
            Ty::scalar_real(Stage::Param),
            None,
            span,
        );
        let a_ref = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(var_a),
                dims: Vec::new(),
            },
            span,
        );
        let b_ref = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(var_b),
                dims: Vec::new(),
            },
            span,
        );
        let lhs = if index_a {
            let i_idx = model.exprs.push(
                ExprKind::Atom {
                    atom: Atom::PlateIndex(dim_k),
                    dims: Vec::new(),
                },
                span,
            );
            model.exprs.push(
                ExprKind::Gather {
                    source: a_ref,
                    dim: dim_k,
                    axis: 0,
                    index: i_idx,
                },
                span,
            )
        } else {
            a_ref
        };
        let prod = model.exprs.push(
            ExprKind::Map {
                op: MapOp::Mul,
                args: vec![lhs, b_ref],
            },
            span,
        );
        let pot_expr = if reduce_leftover {
            model.exprs.push(
                ExprKind::Reduce {
                    op: crate::expr::ReduceOp::Sum,
                    arg: prod,
                    dims: vec![dim_k],
                },
                span,
            )
        } else {
            prod
        };
        model.add_factor(
            vec![dim_k],
            FactorKind::Potential {
                expr: pot_expr,
                scope: vec![var_b],
                role: PotentialRole::Raw,
            },
            span,
        );
        model
    }

    #[test]
    fn rejects_potential_with_leftover_unplated_axis_issue_213() {
        // 1. `a: real[K, K]`, `plate i in K { potential(b) += a[i] * b }` leaves 1D `[K]`.
        let bad_2d = build_plated_potential_model(false, true);
        let errs_2d = check_model(&bad_2d)
            .expect_err("Pass 0 must reject Potential with leftover unplated axis [K]");
        assert!(
            errs_2d.iter().any(|e| {
                e.kind == CheckErrorKind::PlateMismatch
                    && e.message.contains("Potential expr must be scalar")
            }),
            "expected PlateMismatch for leftover Potential axis, got: {errs_2d:?}"
        );

        // 2. `a: real[K]`, `plate i in K { potential(b) += a * b }` leaves unindexed `[K]`.
        let bad_1d = build_plated_potential_model(false, false);
        let errs_1d = check_model(&bad_1d)
            .expect_err("Pass 0 must reject unindexed vector Potential inside plate");
        assert!(
            errs_1d.iter().any(|e| {
                e.kind == CheckErrorKind::PlateMismatch
                    && e.message.contains("Potential expr must be scalar")
            }),
            "expected PlateMismatch for unindexed vector Potential, got: {errs_1d:?}"
        );
    }

    #[test]
    fn accepts_scalar_potential_inside_plate_after_reduction() {
        let good = build_plated_potential_model(true, true);
        assert!(
            check_model(&good).is_ok(),
            "Pass 0 must accept scalar Potential after `sum(a[i] * b)`"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn invalid_gather_formats_human_readable_dim_names() {
        let mut m = Model::new("gather_names", None, SourceSpan::SYNTHETIC);
        let obs = m.add_dim(
            "Obs",
            Size::Dynamic("Obs".into()),
            DimKind::Set,
            SourceSpan::SYNTHETIC,
        );
        let comp = m.add_dim(
            "Comp",
            Size::Dynamic("Comp".into()),
            DimKind::Set,
            SourceSpan::SYNTHETIC,
        );
        let p_dim = m.add_dim(
            "P",
            Size::Dynamic("P".into()),
            DimKind::Set,
            SourceSpan::SYNTHETIC,
        );
        let y_id = m.add_var(
            "y",
            VarKind::Data,
            Ty {
                dtype: Dtype::Real,
                dims: vec![obs],
                support: Support::Real,
                stage: Stage::Data,
            },
            None,
            SourceSpan::SYNTHETIC,
        );
        let idx_id = m.add_var(
            "comp_idx",
            VarKind::Data,
            Ty {
                dtype: Dtype::Index(comp),
                dims: vec![obs],
                support: Support::Real,
                stage: Stage::Data,
            },
            None,
            SourceSpan::SYNTHETIC,
        );
        let theta_id = m.add_var(
            "theta",
            VarKind::Param,
            Ty {
                dtype: Dtype::Real,
                dims: vec![p_dim],
                support: Support::Real,
                stage: Stage::Param,
            },
            None,
            SourceSpan::SYNTHETIC,
        );
        let i_idx = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::PlateIndex(obs),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        let idx_ref = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(idx_id),
                dims: vec![obs],
            },
            SourceSpan::SYNTHETIC,
        );
        let idx_i = m.exprs.push(
            ExprKind::Gather {
                source: idx_ref,
                dim: obs,
                axis: 0,
                index: i_idx,
            },
            SourceSpan::SYNTHETIC,
        );
        let theta_ref = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(theta_id),
                dims: vec![p_dim],
            },
            SourceSpan::SYNTHETIC,
        );
        // Case 1: wrong index dtype (`index[Comp]` indexing `P`).
        let bad_index_gather = m.exprs.push(
            ExprKind::Gather {
                source: theta_ref,
                dim: p_dim,
                axis: 0,
                index: idx_i,
            },
            SourceSpan::SYNTHETIC,
        );
        // Case 2: source dims `[P]` do not contain dim `Comp`.
        let missing_dim_gather = m.exprs.push(
            ExprKind::Gather {
                source: theta_ref,
                dim: comp,
                axis: 0,
                index: idx_i,
            },
            SourceSpan::SYNTHETIC,
        );
        let y_ref = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(y_id),
                dims: vec![obs],
            },
            SourceSpan::SYNTHETIC,
        );
        let y_i = m.exprs.push(
            ExprKind::Gather {
                source: y_ref,
                dim: obs,
                axis: 0,
                index: i_idx,
            },
            SourceSpan::SYNTHETIC,
        );
        let one = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(1.0)),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        m.add_factor(
            vec![obs],
            FactorKind::Dist {
                family: DistFamily::Normal,
                value: y_i,
                args: vec![bad_index_gather, one],
                role: FactorRole::Observed,
            },
            SourceSpan::SYNTHETIC,
        );
        m.add_factor(
            vec![obs],
            FactorKind::Dist {
                family: DistFamily::Normal,
                value: y_i,
                args: vec![missing_dim_gather, one],
                role: FactorRole::Observed,
            },
            SourceSpan::SYNTHETIC,
        );
        let errs = check_model(&m).expect_err("expected InvalidGather errors");
        let gather_errs: Vec<&str> = errs
            .iter()
            .filter(|e| e.kind == CheckErrorKind::InvalidGather)
            .map(|e| e.message.as_str())
            .collect();
        assert_eq!(gather_errs.len(), 2, "{gather_errs:?}");
        for msg in &gather_errs {
            assert!(
                !msg.contains("DimId("),
                "N23 error must not expose raw DimId: {msg}"
            );
        }
        assert!(
            gather_errs
                .iter()
                .any(|m| m.contains("dim `P`") && m.contains("index[Comp]")),
            "expected human-readable dim names in index mismatch error: {gather_errs:?}"
        );
        assert!(
            gather_errs
                .iter()
                .any(|m| m.contains("source dims [P]") && m.contains("dim `Comp`")),
            "expected human-readable dim names in missing-dim error: {gather_errs:?}"
        );
    }

    #[test]
    fn combine_dims_strict_rejects_transposed_and_out_of_order_subsets() {
        let a = DimId(0);
        let b = DimId(1);
        let c = DimId(2);

        // Transposed equal-length dims must be rejected.
        let err = combine_dims_strict(&[a, b], &[b, a]).expect_err("transposed [A,B] vs [B,A]");
        assert!(
            err.contains("transposed"),
            "expected transposed error, got: {err}"
        );

        // Out-of-order proper subsets must be rejected in both argument orders.
        let err_sub1 =
            combine_dims_strict(&[b, a], &[a, b, c]).expect_err("out-of-order subset [B,A]");
        assert!(
            err_sub1.contains("transposed subset"),
            "expected transposed subset error, got: {err_sub1}"
        );
        let err_sub2 =
            combine_dims_strict(&[a, b, c], &[b, a]).expect_err("out-of-order subset [A,B,C]");
        assert!(
            err_sub2.contains("transposed subset"),
            "expected transposed subset error, got: {err_sub2}"
        );

        // Order-preserving subsequences are accepted in either operand order and preserve superset order.
        assert_eq!(combine_dims_strict(&[a], &[a, b]).unwrap(), vec![a, b]);
        assert_eq!(combine_dims_strict(&[b], &[a, b]).unwrap(), vec![a, b]);
        assert_eq!(combine_dims_strict(&[a, b], &[b]).unwrap(), vec![a, b]);
        assert_eq!(
            combine_dims_strict(&[a, c], &[a, b, c]).unwrap(),
            vec![a, b, c]
        );
        assert_eq!(
            combine_dims_strict(&[a, b, c], &[a, c]).unwrap(),
            vec![a, b, c]
        );

        // Disjoint and repeated-axis mismatches remain rejected.
        assert!(combine_dims_strict(&[a], &[b]).is_err());
        assert!(combine_dims_strict(&[a, a], &[a]).is_err());
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn pass0_rejects_bool_operands_in_numeric_and_ordered_map_ops() {
        let mut m = Model::new("bool_mapop_reject", None, SourceSpan::SYNTHETIC);
        let x = m.add_var(
            "x",
            VarKind::Param,
            Ty::scalar_real(Stage::Param),
            None,
            SourceSpan::SYNTHETIC,
        );
        let x_ref = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(x),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        let one = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Int(1)),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        let two = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Int(2)),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        let cond = m.exprs.push(
            ExprKind::Map {
                op: MapOp::Lt,
                args: vec![one, two],
            },
            SourceSpan::SYNTHETIC,
        );

        // Every numeric MapOp must reject Bool operands.
        let bad_cases = [
            m.exprs.push(
                ExprKind::Map {
                    op: MapOp::LogAddExp,
                    args: vec![cond, x_ref],
                },
                SourceSpan::SYNTHETIC,
            ),
            m.exprs.push(
                ExprKind::Map {
                    op: MapOp::Add,
                    args: vec![cond, x_ref],
                },
                SourceSpan::SYNTHETIC,
            ),
            m.exprs.push(
                ExprKind::Map {
                    op: MapOp::Exp,
                    args: vec![cond],
                },
                SourceSpan::SYNTHETIC,
            ),
            m.exprs.push(
                ExprKind::Map {
                    op: MapOp::Lt,
                    args: vec![cond, x_ref],
                },
                SourceSpan::SYNTHETIC,
            ),
            m.exprs.push(
                ExprKind::Map {
                    op: MapOp::Eq,
                    args: vec![cond, x_ref],
                },
                SourceSpan::SYNTHETIC,
            ),
            m.exprs.push(
                ExprKind::Map {
                    op: MapOp::And,
                    args: vec![cond, x_ref],
                },
                SourceSpan::SYNTHETIC,
            ),
            m.exprs.push(
                ExprKind::Map {
                    op: MapOp::Not,
                    args: vec![x_ref],
                },
                SourceSpan::SYNTHETIC,
            ),
            m.exprs.push(
                ExprKind::Map {
                    op: MapOp::Select,
                    args: vec![cond, cond, x_ref],
                },
                SourceSpan::SYNTHETIC,
            ),
        ];

        for expr in bad_cases {
            m.add_factor(
                Vec::new(),
                FactorKind::Potential {
                    expr,
                    scope: vec![x],
                    role: PotentialRole::Raw,
                },
                SourceSpan::SYNTHETIC,
            );
        }

        let errs = check_model(&m).expect_err("expected TypeMismatch errors for Bool operands");
        let type_errs: Vec<&str> = errs
            .iter()
            .filter(|e| e.kind == CheckErrorKind::TypeMismatch)
            .map(|e| e.message.as_str())
            .collect();
        assert_eq!(
            type_errs.len(),
            bad_cases.len(),
            "expected one TypeMismatch per invalid op, got: {type_errs:?}"
        );
    }

    #[test]
    fn pass0_accepts_select_and_logical_bool_ops() {
        let mut m = Model::new("bool_valid_ops", None, SourceSpan::SYNTHETIC);
        let x = m.add_var(
            "x",
            VarKind::Param,
            Ty::scalar_real(Stage::Param),
            None,
            SourceSpan::SYNTHETIC,
        );
        let x_ref = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(x),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        let one = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(1.0)),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        let two = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(2.0)),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        let c1 = m.exprs.push(
            ExprKind::Map {
                op: MapOp::Lt,
                args: vec![one, two],
            },
            SourceSpan::SYNTHETIC,
        );
        let c2 = m.exprs.push(
            ExprKind::Map {
                op: MapOp::Not,
                args: vec![c1],
            },
            SourceSpan::SYNTHETIC,
        );
        let c3 = m.exprs.push(
            ExprKind::Map {
                op: MapOp::Or,
                args: vec![c1, c2],
            },
            SourceSpan::SYNTHETIC,
        );
        let c4 = m.exprs.push(
            ExprKind::Map {
                op: MapOp::Eq,
                args: vec![c1, c3],
            },
            SourceSpan::SYNTHETIC,
        );
        let c5 = m.exprs.push(
            ExprKind::Map {
                op: MapOp::And,
                args: vec![c3, c4],
            },
            SourceSpan::SYNTHETIC,
        );
        let sel = m.exprs.push(
            ExprKind::Map {
                op: MapOp::Select,
                args: vec![c5, one, x_ref],
            },
            SourceSpan::SYNTHETIC,
        );
        let pot = m.exprs.push(
            ExprKind::Map {
                op: MapOp::LogAddExp,
                args: vec![sel, x_ref],
            },
            SourceSpan::SYNTHETIC,
        );
        m.add_factor(
            Vec::new(),
            FactorKind::Potential {
                expr: pot,
                scope: vec![x],
                role: PotentialRole::Raw,
            },
            SourceSpan::SYNTHETIC,
        );
        check_model(&m).expect("valid Bool logical/equality ops and select bridge must pass");
    }

    #[test]
    fn check_support_rejects_non_trailing_structured_dims_and_accepts_trailing() {
        type SupportCtor = fn(DimId) -> Support;
        type DimsCtor = fn(DimId, DimId) -> Vec<DimId>;
        let s = SourceSpan::SYNTHETIC;
        let build = |name: &str, dims_fn: DimsCtor, make_support: SupportCtor| {
            let mut m = Model::new(name, None, s);
            let k = m.add_dim("K", Size::Static(3), DimKind::Set, s);
            let g = m.add_dim("G", Size::Static(2), DimKind::Set, s);
            m.add_var(
                "x",
                VarKind::Param,
                Ty {
                    dtype: Dtype::Real,
                    dims: dims_fn(k, g),
                    support: make_support(k),
                    stage: Stage::Param,
                },
                None,
                s,
            );
            m
        };

        // 1D structured supports: `[K, G]` (non-trailing `K`) must fail; `[G, K]` must pass.
        let vec_cases: &[(&str, SupportCtor)] = &[
            ("zero_sum", Support::ZeroSum),
            ("simplex", Support::Simplex),
            ("ordered", Support::Ordered),
            ("positive_ordered", Support::PositiveOrdered),
            ("unit_vector", Support::UnitVector),
        ];
        for &(label, make_support) in vec_cases {
            let bad = build(&format!("bad_{label}"), |k, g| vec![k, g], make_support);
            let errs = check_model(&bad)
                .expect_err(&format!("{label} with non-trailing [K, G] must fail"));
            assert!(
                errs.iter().any(|e| e.kind == CheckErrorKind::DimMismatch),
                "{label} non-trailing: expected DimMismatch, got {errs:?}"
            );
            let good = build(&format!("good_{label}"), |k, g| vec![g, k], make_support);
            check_model(&good)
                .unwrap_or_else(|e| panic!("{label} with trailing [G, K] must pass, got {e:?}"));
        }

        // 2D matrix structured supports (`CholCorr`, `Spd`):
        // `[K, K, G]` and `[K, G, K]` must fail; `[G, K, K]` must pass.
        let mat_cases: &[(&str, SupportCtor)] =
            &[("chol_corr", Support::CholCorr), ("spd", Support::Spd)];
        for &(label, make_support) in mat_cases {
            for (tag, dims_fn) in [
                ("K_K_G", (|k, g| vec![k, k, g]) as DimsCtor),
                ("K_G_K", (|k, g| vec![k, g, k]) as DimsCtor),
            ] {
                let bad = build(&format!("bad_{label}_{tag}"), dims_fn, make_support);
                let errs = check_model(&bad)
                    .expect_err(&format!("{label} with non-trailing {tag} must fail"));
                assert!(
                    errs.iter().any(|e| e.kind == CheckErrorKind::DimMismatch),
                    "{label} {tag}: expected DimMismatch, got {errs:?}"
                );
            }
            let good = build(&format!("good_{label}"), |k, g| vec![g, k, k], make_support);
            check_model(&good)
                .unwrap_or_else(|e| panic!("{label} with trailing [G, K, K] must pass, got {e:?}"));
        }
    }
}

//! Canonical `.num` emitter translating parsed Stan / `brms` programs.

use crate::StanImportError;
use crate::ast::{
    StanBaseType, StanBinOp, StanDecl, StanExpr, StanNum, StanProgram, StanStmt, StanTrunc,
    StanType, StanUnOp,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
struct VarInfo {
    ty: StanType,
    is_param: bool,
    is_data: bool,
    dims: Vec<String>,
    /// True when `<lower=0>` (and no upper bound) is declared on this variable.
    is_positive: bool,
    /// True when `<lower=0, upper=1>` is declared on this variable.
    is_unit: bool,
    /// For `int<lower=1, upper=D>` index arrays, holds `D`.
    index_target: Option<String>,
}

#[derive(Clone, Copy)]
struct FactorModifiers<'a> {
    from_target_lpdf: bool,
    trunc: Option<&'a StanTrunc>,
    weight: Option<&'a StanExpr>,
}

struct PendingBinding {
    deps: BTreeSet<String>,
    stmt: StanStmt,
}

struct Emitter {
    vars: BTreeMap<String, VarInfo>,
    dim_names: BTreeSet<String>,
    param_names: BTreeSet<String>,
    emitted_vars: BTreeSet<String>,
    warnings: Vec<String>,
    /// Deferred `lprior += ...` statements (common `brms` pattern).
    accumulators: BTreeMap<String, Vec<(StanExpr, usize)>>,
    /// Deferred `transformed parameters` bindings waiting on parameter declarations in `model`.
    pending_bindings: Vec<PendingBinding>,
    out: Vec<String>,
}

pub(crate) fn emit_num(
    program: &StanProgram,
    model_name: &str,
    module: Option<&str>,
) -> Result<(String, Vec<String>), StanImportError> {
    let mut emitter = Emitter {
        vars: BTreeMap::new(),
        dim_names: BTreeSet::new(),
        param_names: BTreeSet::new(),
        emitted_vars: BTreeSet::new(),
        warnings: Vec::new(),
        accumulators: BTreeMap::new(),
        pending_bindings: Vec::new(),
        out: Vec::new(),
    };

    // Pass 1: Identify all data dimension names (referenced as array/vector/matrix sizes,
    // index upper bounds, or `for (i in 1:Dim)` loop bounds).
    let referenced_dims = collect_referenced_dims(program);

    for decl in &program.data {
        if decl.ty.base == StanBaseType::Int
            && decl.ty.is_scalar()
            && referenced_dims.contains(&decl.name)
        {
            emitter.dim_names.insert(decl.name.clone());
        }
    }

    let mut dim_decls = Vec::new();
    let mut param_decls = Vec::new();

    for decl in &program.data {
        if emitter.dim_names.contains(&decl.name) {
            dim_decls.push(decl.name.clone());
            continue;
        }
        let info = emitter.register_var(decl, false, true)?;
        let ty_str = emitter.format_data_type(&decl.name, &info);
        param_decls.push(format!("{}: {ty_str}", decl.name));
    }

    // Register all model parameters
    for decl in &program.parameters {
        emitter.register_var(decl, true, false)?;
        emitter.param_names.insert(decl.name.clone());
    }

    // Transformed data (simple deterministic bindings)
    for stmt in &program.transformed_data {
        emitter.emit_binding_stmt(stmt, None)?;
    }

    // Transformed parameters (defer bindings referencing un-emitted parameters)
    for stmt in &program.transformed_parameters {
        emitter.emit_or_defer_binding(stmt)?;
    }

    // Model block
    for stmt in &program.model {
        emitter.emit_model_stmt(stmt, None)?;
        emitter.flush_ready_bindings()?;
    }

    // Emit any remaining deferred bindings (e.g. unused transformed parameters)
    let remaining: Vec<PendingBinding> = std::mem::take(&mut emitter.pending_bindings);
    for pending in remaining {
        emitter.emit_binding_stmt(&pending.stmt, None)?;
    }

    // Generated quantities -> `emit name = value`
    for stmt in &program.generated_quantities {
        emitter.emit_gq_stmt(stmt)?;
    }

    let mut buf = String::new();
    if let Some(mod_name) = module {
        let _ = writeln!(buf, "module {mod_name}\n");
    }

    let _ = write!(buf, "model {model_name}");
    if !dim_decls.is_empty() {
        let _ = write!(buf, "[{}]", dim_decls.join(", "));
    }
    buf.push('(');
    if param_decls.len() > 2 {
        buf.push('\n');
        for (idx, p) in param_decls.iter().enumerate() {
            let comma = if idx + 1 < param_decls.len() { "," } else { "" };
            let _ = writeln!(buf, "    {p}{comma}");
        }
    } else {
        buf.push_str(&param_decls.join(", "));
    }
    buf.push_str(") {\n");
    for line in &emitter.out {
        let _ = writeln!(buf, "{line}");
    }
    buf.push_str("}\n");

    Ok((buf, emitter.warnings))
}

impl Emitter {
    fn register_var(
        &mut self,
        decl: &StanDecl,
        is_param: bool,
        is_data: bool,
    ) -> Result<VarInfo, StanImportError> {
        let dims = decl
            .ty
            .all_dims()
            .into_iter()
            .map(|e| match e {
                StanExpr::Ident(s) => Ok(s.clone()),
                _ => Err(StanImportError::Unsupported {
                    line: decl.line,
                    construct: format!("non-identifier dimension on `{}`", decl.name),
                    hint: "declare dimension sizes as named integer variables in `data {}`".into(),
                }),
            })
            .collect::<Result<Vec<_>, _>>()?;

        let lower_is_zero = decl.ty.constraint.lower.as_ref().is_some_and(expr_is_zero);
        let lower_is_one = decl.ty.constraint.lower.as_ref().is_some_and(expr_is_one);
        let upper_is_one = decl.ty.constraint.upper.as_ref().is_some_and(expr_is_one);

        let is_positive = lower_is_zero && decl.ty.constraint.upper.is_none();
        let is_unit = lower_is_zero && upper_is_one;

        let index_target = if is_data && decl.ty.base == StanBaseType::Int && lower_is_one {
            if let Some(StanExpr::Ident(upper_dim)) = &decl.ty.constraint.upper {
                if self.dim_names.contains(upper_dim) {
                    self.warnings.push(format!(
                        "Index variable `{}` has Stan 1-based bounds <lower=1, upper={upper_dim}>; emitted as 0-based `index[{upper_dim}]` (subtract 1 when binding data).",
                        decl.name
                    ));
                    Some(upper_dim.clone())
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let info = VarInfo {
            ty: decl.ty.clone(),
            is_param,
            is_data,
            dims,
            is_positive,
            is_unit,
            index_target,
        };
        self.vars.insert(decl.name.clone(), info.clone());
        Ok(info)
    }

    fn format_data_type(&self, _name: &str, info: &VarInfo) -> String {
        let base = if let Some(target_dim) = &info.index_target {
            format!("index[{target_dim}]")
        } else {
            self.format_support_base(info)
        };
        if info.dims.is_empty()
            || matches!(
                info.ty.base,
                StanBaseType::Simplex
                    | StanBaseType::Ordered
                    | StanBaseType::PositiveOrdered
                    | StanBaseType::CholeskyFactorCorr
            )
        {
            base
        } else {
            format!("{base}[{}]", info.dims.join(", "))
        }
    }

    fn format_support_base(&self, info: &VarInfo) -> String {
        match info.ty.base {
            StanBaseType::Int => "int".into(),
            StanBaseType::Simplex => info
                .dims
                .last()
                .map_or_else(|| "real".into(), |d| format!("simplex[{d}]")),
            StanBaseType::Ordered | StanBaseType::PositiveOrdered => info
                .dims
                .last()
                .map_or_else(|| "real".into(), |d| format!("ordered[{d}]")),
            StanBaseType::CholeskyFactorCorr => info
                .dims
                .last()
                .map_or_else(|| "real".into(), |d| format!("chol_corr[{d}]")),
            _ => {
                if info.is_positive {
                    "positive".into()
                } else if info.is_unit {
                    "unit".into()
                } else if let (Some(lo), Some(hi)) =
                    (&info.ty.constraint.lower, &info.ty.constraint.upper)
                {
                    format!(
                        "interval({}, {})",
                        self.format_raw_expr(lo),
                        self.format_raw_expr(hi)
                    )
                } else if let Some(lo) = &info.ty.constraint.lower {
                    format!("lower({})", self.format_raw_expr(lo))
                } else if let Some(hi) = &info.ty.constraint.upper {
                    format!("upper({})", self.format_raw_expr(hi))
                } else {
                    "real".into()
                }
            }
        }
    }

    fn emit_or_defer_binding(&mut self, stmt: &StanStmt) -> Result<(), StanImportError> {
        let mut refs = BTreeSet::new();
        match stmt {
            StanStmt::Decl(decl) => {
                let _ = self.register_var(decl, false, false)?;
                if let Some(init) = &decl.init {
                    collect_expr_idents(init, &mut refs);
                } else {
                    return Ok(());
                }
            }
            StanStmt::Assign { value, .. } => {
                collect_expr_idents(value, &mut refs);
            }
            StanStmt::For { body, .. } => {
                collect_stmt_idents(body, &mut refs);
            }
            _ => return self.emit_binding_stmt(stmt, None),
        }
        let deps: BTreeSet<String> = refs
            .into_iter()
            .filter(|name| self.param_names.contains(name) && !self.emitted_vars.contains(name))
            .collect();
        if deps.is_empty() {
            self.emit_binding_stmt(stmt, None)
        } else {
            self.pending_bindings.push(PendingBinding {
                deps,
                stmt: stmt.clone(),
            });
            Ok(())
        }
    }

    fn flush_ready_bindings(&mut self) -> Result<(), StanImportError> {
        loop {
            let mut progressed = false;
            let mut still_pending = Vec::new();
            let pending = std::mem::take(&mut self.pending_bindings);
            for item in pending {
                if item.deps.iter().all(|dep| self.emitted_vars.contains(dep)) {
                    self.emit_binding_stmt(&item.stmt, None)?;
                    progressed = true;
                } else {
                    still_pending.push(item);
                }
            }
            self.pending_bindings = still_pending;
            if !progressed {
                break;
            }
        }
        Ok(())
    }

    fn emit_binding_stmt(
        &mut self,
        stmt: &StanStmt,
        active_plate: Option<(&str, &str)>,
    ) -> Result<(), StanImportError> {
        match stmt {
            StanStmt::Decl(decl) => {
                let _ = self.register_var(decl, false, false)?;
                if let Some(init) = &decl.init {
                    let rhs = self.render_expr(init, active_plate, false);
                    let indent = if active_plate.is_some() { "        " } else { "    " };
                    self.out.push(format!("{indent}{} = {rhs}", decl.name));
                    self.emitted_vars.insert(decl.name.clone());
                }
                Ok(())
            }
            StanStmt::Assign {
                target,
                indices,
                value,
                line,
            } => {
                if !indices.is_empty() && active_plate.is_none() {
                    return Err(StanImportError::Unsupported {
                        line: *line,
                        construct: format!("indexed assignment `{target}[...]`"),
                        hint: "indexed assignments outside loops are not supported in declarative `.num`".into(),
                    });
                }
                let rhs = self.render_expr(value, active_plate, false);
                let indent = if active_plate.is_some() { "        " } else { "    " };
                self.out.push(format!("{indent}{target} = {rhs}"));
                self.emitted_vars.insert(target.clone());
                Ok(())
            }
            StanStmt::For {
                var,
                start,
                end,
                body,
                line,
            } => {
                if !expr_is_one(start) {
                    return Err(StanImportError::Unsupported {
                        line: *line,
                        construct: "for loop starting != 1".into(),
                        hint: "only `for (i in 1:Dim)` loops over declared dimensions map directly to `.num` plates".into(),
                    });
                }
                let StanExpr::Ident(dim) = end else {
                    return Err(StanImportError::Unsupported {
                        line: *line,
                        construct: "for loop with non-identifier upper bound".into(),
                        hint: "use a named dimension variable from `data {}` as the loop bound".into(),
                    });
                };
                self.out.push(format!("    plate {var} in {dim} {{"));
                for inner in body {
                    self.emit_model_stmt(inner, Some((var.as_str(), dim.as_str())))?;
                }
                self.out.push("    }".into());
                Ok(())
            }
            other => Err(StanImportError::Unsupported {
                line: stmt_line(other),
                construct: "statement in transformed block".into(),
                hint: "only declarations, bindings, and `for (i in 1:Dim)` loops are supported in transformed blocks".into(),
            }),
        }
    }

    fn emit_model_stmt(
        &mut self,
        stmt: &StanStmt,
        active_plate: Option<(&str, &str)>,
    ) -> Result<(), StanImportError> {
        match stmt {
            StanStmt::Decl(decl) => {
                // Handle brms `real lprior = 0;` accumulator declarations cleanly.
                if decl.ty.is_scalar()
                    && decl.ty.base == StanBaseType::Real
                    && decl.init.as_ref().is_some_and(expr_is_zero)
                {
                    self.accumulators.entry(decl.name.clone()).or_default();
                    return Ok(());
                }
                self.emit_binding_stmt(stmt, active_plate)
            }
            StanStmt::Assign { .. } | StanStmt::For { .. } => {
                self.emit_binding_stmt(stmt, active_plate)
            }
            StanStmt::VarPlusEq { name, expr, line } => {
                if let Some(acc) = self.accumulators.get_mut(name) {
                    acc.push((expr.clone(), *line));
                    Ok(())
                } else {
                    Err(StanImportError::Unsupported {
                        line: *line,
                        construct: format!("{name} +="),
                        hint: "only `target +=` and `lprior +=` density accumulators are supported"
                            .into(),
                    })
                }
            }
            StanStmt::Sample {
                target,
                dist,
                args,
                trunc,
                line,
            } => {
                self.emit_factor(
                    target,
                    dist,
                    args,
                    *line,
                    active_plate,
                    FactorModifiers {
                        from_target_lpdf: false,
                        trunc: trunc.as_ref(),
                        weight: None,
                    },
                );
                Ok(())
            }
            StanStmt::TargetPlusEq { expr, line } => {
                self.emit_target_plus_eq(expr, *line, active_plate)
            }
        }
    }

    fn emit_target_plus_eq(
        &mut self,
        expr: &StanExpr,
        line: usize,
        active_plate: Option<(&str, &str)>,
    ) -> Result<(), StanImportError> {
        // Inline accumulated `lprior += ...` statements when `target += lprior;` appears.
        if let StanExpr::Ident(name) = expr
            && let Some(items) = self.accumulators.remove(name)
        {
            for (acc_expr, acc_line) in items {
                self.emit_target_plus_eq(&acc_expr, acc_line, active_plate)?;
            }
            return Ok(());
        }

        // Handle `target += dist_lpdf(y | args);` / `*_lpmf` (brms style)
        if let StanExpr::DistCall { name, value, args } = strip_parens(expr)
            && let Some((dist, unnormalized)) = strip_lpdf_suffix(name)
        {
            if unnormalized {
                self.warnings.push(format!(
                    "Line {line}: `{name}` drops normalizing constants; emitted as normalized `{dist}` factor."
                ));
            }
            self.emit_factor(
                value,
                dist,
                args,
                line,
                active_plate,
                FactorModifiers {
                    from_target_lpdf: true,
                    trunc: None,
                    weight: None,
                },
            );
            return Ok(());
        }

        // Handle `brms` weighted likelihood: `target += w[n] * normal_lpdf(y[n] | mu[n], sigma);`
        if let Some((weight_expr, name, value, args)) = extract_weighted_dist_call(expr)
            && let Some((dist, unnormalized)) = strip_lpdf_suffix(name)
        {
            if unnormalized {
                self.warnings.push(format!(
                    "Line {line}: `{name}` drops normalizing constants; emitted as normalized `{dist}` factor."
                ));
            }
            self.emit_factor(
                value,
                dist,
                args,
                line,
                active_plate,
                FactorModifiers {
                    from_target_lpdf: true,
                    trunc: None,
                    weight: Some(weight_expr),
                },
            );
            return Ok(());
        }

        Err(StanImportError::Unsupported {
            line,
            construct: "target +=".into(),
            hint: "arbitrary `target +=` expressions are not directly translatable; use `potential(scope) += expr` in `.num`".into(),
        })
    }

    fn emit_factor(
        &mut self,
        target: &StanExpr,
        raw_dist: &str,
        raw_args: &[StanExpr],
        line: usize,
        active_plate: Option<(&str, &str)>,
        mods: FactorModifiers<'_>,
    ) {
        let base_name = base_ident(target);
        let var_info = base_name.and_then(|n| self.vars.get(n)).cloned();
        let is_observed = var_info.as_ref().is_some_and(|v| v.is_data);
        let is_param = var_info.as_ref().is_some_and(|v| v.is_param);

        // Determine if this statement is vectorized over a dimension (outside an explicit `for`).
        let vectorized_dim = if active_plate.is_some() {
            None
        } else {
            Self::infer_vectorized_dim(target, var_info.as_ref(), raw_dist)
        };

        let plate_var_owned = vectorized_dim.as_deref().map(choose_plate_var);
        let effective_plate = match (
            active_plate,
            vectorized_dim.as_deref(),
            plate_var_owned.as_deref(),
        ) {
            (Some(p), _, _) => Some(p),
            (None, Some(dim), Some(var)) => Some((var, dim)),
            _ => None,
        };

        // Map Stan distribution names and detect `<lower=0>` half-normal / half-cauchy / half-student-t.
        let (dist_name, dist_args) = self.normalize_dist(
            base_name,
            var_info.as_ref(),
            raw_dist,
            raw_args,
            line,
            mods.from_target_lpdf,
        );

        let args_str = dist_args
            .iter()
            .map(|a| self.render_expr(a, effective_plate, false))
            .collect::<Vec<_>>()
            .join(", ");

        let target_str = self.render_expr(target, effective_plate, active_plate.is_some());

        let ty_suffix = if is_param {
            var_info
                .as_ref()
                .and_then(|v| {
                    if v.is_positive {
                        Some(": positive")
                    } else if v.is_unit {
                        Some(": unit")
                    } else {
                        None
                    }
                })
                .unwrap_or("")
        } else {
            ""
        };

        // Handle explicit simplex/ordered/chol_corr and plated multivariate vector annotations.
        let owned_ty_ann = if is_param && ty_suffix.is_empty() {
            var_info.as_ref().and_then(|v| match v.ty.base {
                StanBaseType::Simplex => v.dims.last().map(|d| format!(": simplex[{d}]")),
                StanBaseType::Ordered | StanBaseType::PositiveOrdered => {
                    v.dims.last().map(|d| format!(": ordered[{d}]"))
                }
                StanBaseType::CholeskyFactorCorr => {
                    v.dims.last().map(|d| format!(": chol_corr[{d}]"))
                }
                StanBaseType::Vector | StanBaseType::RowVector | StanBaseType::Matrix
                    if matches!(dist_name.as_str(), "mv_normal" | "mv_normal_chol") =>
                {
                    v.dims.last().map(|d| format!(": real[{d}]"))
                }
                _ => None,
            })
        } else {
            None
        };
        let ann = owned_ty_ann.as_deref().unwrap_or(ty_suffix);

        let modifier_suffix = self.format_modifier(effective_plate, mods);

        let stmt_line = if is_observed {
            format!("observe {target_str} ~ {dist_name}({args_str}){modifier_suffix}")
        } else {
            format!("{target_str}{ann} ~ {dist_name}({args_str}){modifier_suffix}")
        };

        if let Some(name) = base_name {
            self.emitted_vars.insert(name.to_owned());
        }

        if let (None, Some(dim), Some(var)) = (active_plate, vectorized_dim, plate_var_owned) {
            self.out.push(format!("    plate {var} in {dim} {{"));
            self.out.push(format!("        {stmt_line}"));
            self.out.push("    }".into());
        } else if active_plate.is_some() {
            self.out.push(format!("        {stmt_line}"));
        } else {
            self.out.push(format!("    {stmt_line}"));
        }
    }

    fn format_modifier(
        &self,
        effective_plate: Option<(&str, &str)>,
        mods: FactorModifiers<'_>,
    ) -> String {
        match (mods.trunc, mods.weight) {
            (Some(t), _) if t.lower.is_some() || t.upper.is_some() => {
                let lo = t.lower.as_ref().map_or_else(
                    || "_".to_owned(),
                    |e| self.render_expr(e, effective_plate, false),
                );
                let hi = t.upper.as_ref().map_or_else(
                    || "_".to_owned(),
                    |e| self.render_expr(e, effective_plate, false),
                );
                format!(" | trunc({lo}, {hi})")
            }
            (_, Some(w)) => {
                let w_str = self.render_expr(w, effective_plate, false);
                format!(" | weight({w_str})")
            }
            _ => String::new(),
        }
    }

    fn normalize_dist(
        &mut self,
        target_name: Option<&str>,
        var_info: Option<&VarInfo>,
        raw_dist: &str,
        raw_args: &[StanExpr],
        line: usize,
        from_target_lpdf: bool,
    ) -> (String, Vec<StanExpr>) {
        if from_target_lpdf {
            self.warnings.push(format!(
                "Line {line}: translated `target += {raw_dist}` density call to declarative `{raw_dist}` factor."
            ));
        }

        let is_positive = var_info.is_some_and(|v| v.is_positive);
        if is_positive {
            let name = target_name.unwrap_or("parameter");
            if raw_dist == "normal" && raw_args.len() == 2 && expr_is_zero(&raw_args[0]) {
                self.warnings.push(format!(
                    "Line {line}: `{name}` has `<lower=0>` with `normal(0, ...)`; emitted as `half_normal(...)`."
                ));
                return ("half_normal".into(), vec![raw_args[1].clone()]);
            }
            if raw_dist == "cauchy" && raw_args.len() == 2 && expr_is_zero(&raw_args[0]) {
                self.warnings.push(format!(
                    "Line {line}: `{name}` has `<lower=0>` with `cauchy(0, ...)`; emitted as `half_cauchy(...)`."
                ));
                return ("half_cauchy".into(), vec![raw_args[1].clone()]);
            }
            if raw_dist == "student_t" && raw_args.len() == 3 && expr_is_zero(&raw_args[1]) {
                self.warnings.push(format!(
                    "Line {line}: `{name}` has `<lower=0>` with `student_t(nu, 0, s)`; emitted as `half_student_t(nu, s)`."
                ));
                return (
                    "half_student_t".into(),
                    vec![raw_args[0].clone(), raw_args[2].clone()],
                );
            }
        }

        let mapped = match raw_dist {
            "normal_id_glm" | "normal" => "normal",
            "exponential" => "exponential",
            "cauchy" => "cauchy",
            "student_t" => "student_t",
            "gamma" => "gamma",
            "inv_gamma" => "inv_gamma",
            "beta" => "beta",
            "uniform" => "uniform",
            "lognormal" | "log_normal" => "log_normal",
            "bernoulli" => "bernoulli",
            "bernoulli_logit" => "bernoulli_logit",
            "binomial" => "binomial",
            "binomial_logit" => "binomial_logit",
            "poisson" => "poisson",
            "poisson_log" => "poisson_log",
            "neg_binomial_2" => "neg_binomial_2",
            "neg_binomial_2_log" => "neg_binomial_2_log",
            "categorical" => "categorical",
            "categorical_logit" => "categorical_logit",
            "dirichlet" => "dirichlet",
            "multi_normal" | "mv_normal" => "mv_normal",
            "multi_normal_cholesky" => "mv_normal_chol",
            "lkj_corr_cholesky" => "lkj_corr_chol",
            other => other,
        };
        (mapped.into(), raw_args.to_vec())
    }

    fn infer_vectorized_dim(
        target: &StanExpr,
        info: Option<&VarInfo>,
        raw_dist: &str,
    ) -> Option<String> {
        if !matches!(target, StanExpr::Ident(_)) {
            return None;
        }
        let v = info?;
        // Vectorized multivariate normal over an outer array dim: `array[G] vector[K] beta; beta ~ multi_normal_cholesky(mu, L);`
        if matches!(
            raw_dist,
            "multi_normal" | "mv_normal" | "multi_normal_cholesky" | "mv_normal_chol"
        ) {
            return (v.dims.len() == 2).then(|| v.dims[0].clone());
        }
        if matches!(
            raw_dist,
            "lkj_corr_cholesky" | "lkj_corr_chol" | "dirichlet"
        ) {
            return (v.dims.len() == 2 && v.ty.array_dims.len() == 1).then(|| v.dims[0].clone());
        }
        // Simplex/ordered/chol_corr vectors are intrinsic events, not plated scalar draws.
        if matches!(
            v.ty.base,
            StanBaseType::Simplex
                | StanBaseType::Ordered
                | StanBaseType::PositiveOrdered
                | StanBaseType::CholeskyFactorCorr
        ) {
            return None;
        }
        (v.dims.len() == 1).then(|| v.dims[0].clone())
    }

    fn emit_gq_stmt(&mut self, stmt: &StanStmt) -> Result<(), StanImportError> {
        match stmt {
            StanStmt::Decl(decl) => {
                if let Some(init) = &decl.init {
                    let rhs = self.render_expr(init, None, false);
                    self.out.push(format!("    emit {} = {rhs}", decl.name));
                }
                Ok(())
            }
            StanStmt::Assign { target, value, .. } => {
                let rhs = self.render_expr(value, None, false);
                self.out.push(format!("    emit {target} = {rhs}"));
                Ok(())
            }
            other => Err(StanImportError::Unsupported {
                line: stmt_line(other),
                construct: "generated quantities statement".into(),
                hint: "only simple declarations/assignments (`emit name = expr`) are supported in `generated quantities`".into(),
            }),
        }
    }

    fn render_expr(
        &self,
        expr: &StanExpr,
        active_plate: Option<(&str, &str)>,
        already_indexed_target: bool,
    ) -> String {
        match expr {
            StanExpr::Num(StanNum::Int(n)) => n.to_string(),
            StanExpr::Num(StanNum::Float(v, raw)) => format_float_literal(*v, raw),
            StanExpr::Ident(name) => {
                if !already_indexed_target
                    && let Some((idx_var, plate_dim)) = active_plate
                    && self.vars.get(name).is_some_and(|v| {
                        v.dims.first().map(String::as_str) == Some(plate_dim) && !v.is_scalar_like()
                    })
                {
                    format!("{name}[{idx_var}]")
                } else {
                    name.clone()
                }
            }
            StanExpr::Unary { op, expr } => {
                let sym = match op {
                    StanUnOp::Neg => "-",
                    StanUnOp::Not => "!",
                };
                format!(
                    "{sym}{}",
                    self.render_expr(expr, active_plate, already_indexed_target)
                )
            }
            StanExpr::Binary { op, lhs, rhs } => {
                let op_str = match op {
                    StanBinOp::Add => "+",
                    StanBinOp::Sub => "-",
                    StanBinOp::Mul => {
                        if self.is_matmul(lhs, rhs) {
                            "@"
                        } else {
                            "*"
                        }
                    }
                    StanBinOp::ElMul => "*",
                    StanBinOp::Div | StanBinOp::ElDiv => "/",
                    StanBinOp::Pow => "^",
                    StanBinOp::Eq => "==",
                    StanBinOp::Ne => "!=",
                    StanBinOp::Lt => "<",
                    StanBinOp::Le => "<=",
                    StanBinOp::Gt => ">",
                    StanBinOp::Ge => ">=",
                    StanBinOp::And => "&&",
                    StanBinOp::Or => "||",
                };
                let l = self.render_expr(lhs, active_plate, false);
                let r = self.render_expr(rhs, active_plate, false);
                format!("{l} {op_str} {r}")
            }
            StanExpr::Index { base, indices } => {
                let base_str = match base.as_ref() {
                    StanExpr::Ident(n) => n.clone(),
                    other => self.render_expr(other, active_plate, false),
                };
                let idx_strs: Vec<String> = indices
                    .iter()
                    .map(|idx| self.render_expr(idx, active_plate, false))
                    .collect();
                format!("{base_str}[{}]", idx_strs.join(", "))
            }
            StanExpr::Call { name, args } => {
                if name == "diag_pre_multiply" && args.len() == 2 {
                    let diag_arg = self.render_expr(&args[0], active_plate, false);
                    let mat_arg = self.render_expr(&args[1], active_plate, false);
                    return format!("diag({diag_arg}) @ {mat_arg}");
                }
                let mapped = match name.as_str() {
                    "inv_logit" => "sigmoid",
                    "dot_product" => "dot",
                    other => other,
                };
                let rendered: Vec<String> = args
                    .iter()
                    .map(|a| self.render_expr(a, active_plate, false))
                    .collect();
                format!("{mapped}({})", rendered.join(", "))
            }
            StanExpr::DistCall { name, value, args } => {
                let v = self.render_expr(value, active_plate, false);
                let rendered: Vec<String> = args
                    .iter()
                    .map(|a| self.render_expr(a, active_plate, false))
                    .collect();
                format!("{name}({v}, {})", rendered.join(", "))
            }
            StanExpr::Paren(inner) => {
                format!("({})", self.render_expr(inner, active_plate, false))
            }
        }
    }

    fn format_raw_expr(&self, expr: &StanExpr) -> String {
        self.render_expr(expr, None, true)
    }

    fn is_matmul(&self, lhs: &StanExpr, rhs: &StanExpr) -> bool {
        let lhs_info = unindexed_rank(lhs, &self.vars);
        let rhs_info = unindexed_rank(rhs, &self.vars);
        matches!(
            (lhs_info, rhs_info),
            (Some((lr, true)), Some((rr, _))) if lr >= 1 && rr >= 1
        )
    }
}

impl VarInfo {
    fn is_scalar_like(&self) -> bool {
        self.dims.is_empty()
    }
}

fn format_float_literal(val: f64, raw: &str) -> String {
    if val.is_finite() && (val - val.trunc()).abs() <= f64::EPSILON && val.abs() < 1e15 {
        #[allow(clippy::cast_possible_truncation)]
        let int_val = val as i64;
        int_val.to_string()
    } else {
        raw.to_owned()
    }
}

fn choose_plate_var(dim: &str) -> String {
    match dim {
        "School" | "Group" => "g".into(),
        "T" | "Time" => "t".into(),
        _ => "i".into(),
    }
}

fn strip_lpdf_suffix(name: &str) -> Option<(&str, bool)> {
    if let Some(stem) = name
        .strip_suffix("_lpdf")
        .or_else(|| name.strip_suffix("_lpmf"))
    {
        Some((stem, false))
    } else if let Some(stem) = name
        .strip_suffix("_lupdf")
        .or_else(|| name.strip_suffix("_lupmf"))
    {
        Some((stem, true))
    } else {
        None
    }
}

fn expr_is_zero(expr: &StanExpr) -> bool {
    matches!(expr, StanExpr::Num(n) if n.is_zero())
}

fn expr_is_one(expr: &StanExpr) -> bool {
    matches!(expr, StanExpr::Num(n) if n.is_one())
}

fn base_ident(expr: &StanExpr) -> Option<&str> {
    match expr {
        StanExpr::Ident(s) => Some(s.as_str()),
        StanExpr::Index { base, .. } => base_ident(base),
        _ => None,
    }
}

fn unindexed_rank(expr: &StanExpr, vars: &BTreeMap<String, VarInfo>) -> Option<(usize, bool)> {
    match expr {
        StanExpr::Ident(s) => {
            let v = vars.get(s)?;
            let mat_or_rv = v.ty.is_matrix() || v.ty.is_row_vector();
            Some((v.dims.len(), mat_or_rv))
        }
        StanExpr::Index { base, indices } => {
            let (base_rank, mat_or_rv) = unindexed_rank(base, vars)?;
            let rem = base_rank.saturating_sub(indices.len());
            Some((rem, mat_or_rv))
        }
        _ => None,
    }
}

fn stmt_line(stmt: &StanStmt) -> usize {
    match stmt {
        StanStmt::Decl(d) => d.line,
        StanStmt::Assign { line, .. }
        | StanStmt::Sample { line, .. }
        | StanStmt::TargetPlusEq { line, .. }
        | StanStmt::VarPlusEq { line, .. }
        | StanStmt::For { line, .. } => *line,
    }
}

fn collect_referenced_dims(program: &StanProgram) -> BTreeSet<String> {
    let mut dims = BTreeSet::new();
    for decl in program.data.iter().chain(&program.parameters) {
        for d in decl.ty.all_dims() {
            if let StanExpr::Ident(name) = d {
                dims.insert(name.clone());
            }
        }
        if let Some(StanExpr::Ident(name)) = &decl.ty.constraint.upper
            && decl.ty.base == StanBaseType::Int
            && decl.ty.constraint.lower.as_ref().is_some_and(expr_is_one)
        {
            dims.insert(name.clone());
        }
    }
    collect_dims_in_stmts(&program.transformed_data, &mut dims);
    collect_dims_in_stmts(&program.transformed_parameters, &mut dims);
    collect_dims_in_stmts(&program.model, &mut dims);
    collect_dims_in_stmts(&program.generated_quantities, &mut dims);
    dims
}

fn strip_parens(mut expr: &StanExpr) -> &StanExpr {
    while let StanExpr::Paren(inner) = expr {
        expr = inner.as_ref();
    }
    expr
}

fn extract_weighted_dist_call(
    expr: &StanExpr,
) -> Option<(&StanExpr, &str, &StanExpr, &[StanExpr])> {
    let StanExpr::Binary {
        op: StanBinOp::Mul | StanBinOp::ElMul,
        lhs,
        rhs,
    } = strip_parens(expr)
    else {
        return None;
    };
    if let StanExpr::DistCall { name, value, args } = strip_parens(rhs.as_ref()) {
        Some((lhs.as_ref(), name.as_str(), value.as_ref(), args.as_slice()))
    } else if let StanExpr::DistCall { name, value, args } = strip_parens(lhs.as_ref()) {
        Some((rhs.as_ref(), name.as_str(), value.as_ref(), args.as_slice()))
    } else {
        None
    }
}

fn collect_expr_idents(expr: &StanExpr, idents: &mut BTreeSet<String>) {
    match expr {
        StanExpr::Num(_) => {}
        StanExpr::Ident(name) => {
            idents.insert(name.clone());
        }
        StanExpr::Unary { expr: inner, .. } | StanExpr::Paren(inner) => {
            collect_expr_idents(inner, idents);
        }
        StanExpr::Binary { lhs, rhs, .. } => {
            collect_expr_idents(lhs, idents);
            collect_expr_idents(rhs, idents);
        }
        StanExpr::Call { args, .. } => {
            for arg in args {
                collect_expr_idents(arg, idents);
            }
        }
        StanExpr::DistCall { value, args, .. } => {
            collect_expr_idents(value, idents);
            for arg in args {
                collect_expr_idents(arg, idents);
            }
        }
        StanExpr::Index { base, indices } => {
            collect_expr_idents(base, idents);
            for idx in indices {
                collect_expr_idents(idx, idents);
            }
        }
    }
}

fn collect_stmt_idents(stmts: &[StanStmt], idents: &mut BTreeSet<String>) {
    for stmt in stmts {
        match stmt {
            StanStmt::Decl(decl) => {
                if let Some(init) = &decl.init {
                    collect_expr_idents(init, idents);
                }
            }
            StanStmt::Assign { value, .. }
            | StanStmt::TargetPlusEq { expr: value, .. }
            | StanStmt::VarPlusEq { expr: value, .. } => {
                collect_expr_idents(value, idents);
            }
            StanStmt::Sample {
                target,
                args,
                trunc,
                ..
            } => {
                collect_expr_idents(target, idents);
                for arg in args {
                    collect_expr_idents(arg, idents);
                }
                if let Some(t) = trunc {
                    if let Some(lo) = &t.lower {
                        collect_expr_idents(lo, idents);
                    }
                    if let Some(hi) = &t.upper {
                        collect_expr_idents(hi, idents);
                    }
                }
            }
            StanStmt::For { body, .. } => {
                collect_stmt_idents(body, idents);
            }
        }
    }
}

fn collect_dims_in_stmts(stmts: &[StanStmt], dims: &mut BTreeSet<String>) {
    for stmt in stmts {
        match stmt {
            StanStmt::Decl(decl) => {
                for d in decl.ty.all_dims() {
                    if let StanExpr::Ident(name) = d {
                        dims.insert(name.clone());
                    }
                }
            }
            StanStmt::For { end, body, .. } => {
                if let StanExpr::Ident(name) = end {
                    dims.insert(name.clone());
                }
                collect_dims_in_stmts(body, dims);
            }
            _ => {}
        }
    }
}

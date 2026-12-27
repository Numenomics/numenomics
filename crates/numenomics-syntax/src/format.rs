//! Canonical deterministic pretty-printer / formatter (`numenomics fmt`).

use crate::ast::{
    DimParam, DimParamKind, DistCall, DistModifierAst, Expr, ExprKind, ImportDecl, LValue,
    ModelDef, ParamDecl, SourceFile, Stmt, SupportSpec, TypeExpr, UnOp,
};
use crate::parser::{ParseError, parse_file};
use numenomics_model::FileId;
use std::fmt::Write;

/// Parses and formats a `.num` source string canonically.
///
/// # Errors
/// Returns [`ParseError`] if `source` does not parse.
pub fn format_source(source: &str) -> Result<String, ParseError> {
    let file = parse_file(source, FileId(0))?;
    Ok(format_file(&file))
}

/// Formats a parsed [`SourceFile`] into canonical `.num` text.
#[must_use]
pub fn format_file(file: &SourceFile) -> String {
    let mut out = String::new();
    let mut need_blank = false;

    if let Some(module) = &file.module {
        let _ = writeln!(out, "module {}", module.joined());
        need_blank = true;
    }

    if !file.imports.is_empty() {
        if need_blank {
            out.push('\n');
        }
        for imp in &file.imports {
            format_import(&mut out, imp);
            out.push('\n');
        }
        need_blank = true;
    }

    for (idx, model) in file.models.iter().enumerate() {
        if idx > 0 || need_blank {
            out.push('\n');
        }
        format_model(&mut out, model);
        out.push('\n');
    }

    out
}

fn format_import(out: &mut String, imp: &ImportDecl) {
    let _ = write!(out, "import {}", imp.path.joined());
    if let Some(alias) = &imp.alias {
        let _ = write!(out, " as {alias}");
    }
}

fn format_model(out: &mut String, model: &ModelDef) {
    let _ = write!(out, "model {}", model.name);
    if !model.dims.is_empty() {
        out.push('[');
        for (i, d) in model.dims.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            format_dim_param(out, d);
        }
        out.push(']');
    }
    out.push('(');
    if model.params.len() > 2 {
        out.push('\n');
        for (i, p) in model.params.iter().enumerate() {
            out.push_str("    ");
            format_param(out, p);
            if i + 1 < model.params.len() {
                out.push(',');
            }
            out.push('\n');
        }
    } else {
        for (i, p) in model.params.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            format_param(out, p);
        }
    }
    out.push_str(") {\n");
    for stmt in &model.body {
        format_stmt(out, stmt, 1);
    }
    out.push('}');
}

fn format_dim_param(out: &mut String, d: &DimParam) {
    match &d.kind {
        DimParamKind::Set => out.push_str(&d.name),
        DimParamKind::Seq => {
            let _ = write!(out, "seq {}", d.name);
        }
        DimParamKind::Nested { parent, map_var } => {
            let _ = write!(out, "{}: nested({parent}, {map_var})", d.name);
        }
    }
    if let Some(n) = d.static_size {
        let _ = write!(out, " = {n}");
    }
}

fn format_param(out: &mut String, p: &ParamDecl) {
    let _ = write!(out, "{}: ", p.name);
    format_type_expr(out, &p.ty);
    if let Some(mask) = &p.missing_mask {
        let _ = write!(out, " | mi({mask})");
    }
}

fn format_type_expr(out: &mut String, ty: &TypeExpr) {
    match &ty.support {
        SupportSpec::Real => out.push_str("real"),
        SupportSpec::Positive => out.push_str("positive"),
        SupportSpec::Unit => out.push_str("unit"),
        SupportSpec::Int => out.push_str("int"),
        SupportSpec::Bool => out.push_str("bool"),
        SupportSpec::Lower(e) => {
            out.push_str("lower(");
            format_expr(out, e);
            out.push(')');
        }
        SupportSpec::Upper(e) => {
            out.push_str("upper(");
            format_expr(out, e);
            out.push(')');
        }
        SupportSpec::Interval(lo, hi) => {
            out.push_str("interval(");
            format_expr(out, lo);
            out.push_str(", ");
            format_expr(out, hi);
            out.push(')');
        }
        SupportSpec::Ordered(d) => {
            let _ = write!(out, "ordered[{d}]");
        }
        SupportSpec::Simplex(d) => {
            let _ = write!(out, "simplex[{d}]");
        }
        SupportSpec::ZeroSum(d) => {
            let _ = write!(out, "zero_sum[{d}]");
        }
        SupportSpec::CholCorr(d) => {
            let _ = write!(out, "chol_corr[{d}]");
        }
        SupportSpec::Spd(d) => {
            let _ = write!(out, "spd[{d}]");
        }
        SupportSpec::UnitVector(d) => {
            let _ = write!(out, "unit_vector[{d}]");
        }
        SupportSpec::Finite(d) => {
            let _ = write!(out, "finite[{d}]");
        }
        SupportSpec::Index(d) => {
            let _ = write!(out, "index[{d}]");
        }
    }
    if !ty.dims.is_empty() {
        out.push('[');
        out.push_str(&ty.dims.join(", "));
        out.push(']');
    }
}

fn push_indent(out: &mut String, indent: usize) {
    for _ in 0..indent {
        out.push_str("    ");
    }
}

fn format_stmt(out: &mut String, stmt: &Stmt, indent: usize) {
    push_indent(out, indent);
    match stmt {
        Stmt::Sample {
            target,
            ty,
            dist,
            modifier,
            ..
        } => {
            format_lvalue(out, target);
            if let Some(t) = ty {
                out.push_str(": ");
                format_type_expr(out, t);
            }
            out.push_str(" ~ ");
            format_dist_call(out, dist);
            if let Some(m) = modifier {
                format_dist_modifier(out, m);
            }
            out.push('\n');
        }
        Stmt::Observe {
            value,
            dist,
            modifier,
            ..
        } => {
            out.push_str("observe ");
            format_expr(out, value);
            out.push_str(" ~ ");
            format_dist_call(out, dist);
            if let Some(m) = modifier {
                format_dist_modifier(out, m);
            }
            out.push('\n');
        }
        Stmt::Bind {
            name, ty, value, ..
        } => {
            out.push_str(name);
            if let Some(t) = ty {
                out.push_str(": ");
                format_type_expr(out, t);
            }
            out.push_str(" = ");
            format_expr(out, value);
            out.push('\n');
        }
        Stmt::Plate { var, dim, body, .. } => {
            let _ = writeln!(out, "plate {var} in {dim} {{");
            for s in body {
                format_stmt(out, s, indent + 1);
            }
            push_indent(out, indent);
            out.push_str("}\n");
        }
        Stmt::Emit { name, value, .. } => {
            let _ = write!(out, "emit {name} = ");
            format_expr(out, value);
            out.push('\n');
        }
        Stmt::Return { value, .. } => {
            out.push_str("return ");
            format_expr(out, value);
            out.push('\n');
        }
        Stmt::Potential { scope, expr, .. } => {
            let _ = write!(out, "potential({}) += ", scope.join(", "));
            format_expr(out, expr);
            out.push('\n');
        }
    }
}

fn format_lvalue(out: &mut String, lv: &LValue) {
    out.push_str(&lv.name);
    if !lv.indices.is_empty() {
        out.push('[');
        for (i, idx) in lv.indices.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            format_expr(out, idx);
        }
        out.push(']');
    }
}

fn format_dist_call(out: &mut String, dist: &DistCall) {
    out.push_str(&dist.name);
    out.push('(');
    for (i, arg) in dist.args.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        format_expr(out, arg);
    }
    out.push(')');
}

fn format_dist_modifier(out: &mut String, modifier: &DistModifierAst) {
    match modifier {
        DistModifierAst::Trunc { lo, hi } => {
            out.push_str(" | trunc(");
            format_opt_bound(out, lo.as_deref());
            out.push_str(", ");
            format_opt_bound(out, hi.as_deref());
            out.push(')');
        }
        DistModifierAst::Cens { lo, hi } => {
            out.push_str(" | cens(");
            format_opt_bound(out, lo.as_deref());
            out.push_str(", ");
            format_opt_bound(out, hi.as_deref());
            out.push(')');
        }
        DistModifierAst::Mi { is_missing } => {
            out.push_str(" | mi(");
            format_expr(out, is_missing);
            out.push(')');
        }
        DistModifierAst::Weight(w) => {
            out.push_str(" | weight(");
            format_expr(out, w);
            out.push(')');
        }
    }
}

fn format_opt_bound(out: &mut String, bound: Option<&Expr>) {
    match bound {
        Some(e) => format_expr(out, e),
        None => out.push('_'),
    }
}

fn format_expr(out: &mut String, expr: &Expr) {
    match &expr.kind {
        ExprKind::Float(v) => {
            let s = format!("{v}");
            if s.contains('.') || s.contains('e') || s.contains('E') {
                out.push_str(&s);
            } else {
                let _ = write!(out, "{s}.0");
            }
        }
        ExprKind::Int(v) => {
            let _ = write!(out, "{v}");
        }
        ExprKind::Bool(b) => {
            out.push_str(if *b { "true" } else { "false" });
        }
        ExprKind::Ident(s) => out.push_str(s),
        ExprKind::Path(segs) => out.push_str(&segs.join(".")),
        ExprKind::Unary { op, expr } => {
            out.push(match op {
                UnOp::Neg => '-',
                UnOp::Not => '!',
            });
            format_expr(out, expr);
        }
        ExprKind::Binary { op, lhs, rhs } => {
            format_expr(out, lhs);
            let _ = write!(out, " {} ", op.as_str());
            format_expr(out, rhs);
        }
        ExprKind::Call {
            callee,
            dim_args,
            args,
        } => {
            out.push_str(&callee.join("."));
            if !dim_args.is_empty() {
                out.push('[');
                out.push_str(&dim_args.join(", "));
                out.push(']');
            }
            out.push('(');
            for (i, arg) in args.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                format_expr(out, arg);
            }
            out.push(')');
        }
        ExprKind::Index { base, indices } => {
            format_expr(out, base);
            out.push('[');
            for (i, idx) in indices.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                format_expr(out, idx);
            }
            out.push(']');
        }
        ExprKind::Scan {
            var,
            seq_dim,
            init,
            carry,
            body,
            collect_all,
        } => {
            let kw = if *collect_all { "scan_all" } else { "scan" };
            let _ = write!(out, "{kw} {var} in {seq_dim} init ");
            format_expr(out, init);
            let _ = write!(out, " with |{carry}| {{ ");
            format_expr(out, body);
            out.push_str(" }");
        }
        ExprKind::Paren(inner) => {
            out.push('(');
            format_expr(out, inner);
            out.push(')');
        }
    }
}

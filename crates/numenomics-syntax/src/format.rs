//! Canonical deterministic pretty-printer / formatter (`numenomics fmt`).

use crate::ast::{
    DimParam, DimParamKind, DistCall, DistDef, DistModifierAst, Expr, ExprKind, FnDef, FnParam,
    FnStmt, ImportDecl, LValue, ModelDef, ParamDecl, SourceFile, Stmt, SupportSpec, TypeExpr, UnOp,
};
use crate::lexer::{Comment, scan_comments};
use crate::parser::{ParseError, parse_file};
use numenomics_model::FileId;
use std::fmt::Write;

/// Parses and formats a `.num` source string canonically, preserving comments idempotently.
///
/// # Errors
/// Returns [`ParseError`] if `source` does not parse.
pub fn format_source(source: &str) -> Result<String, ParseError> {
    let file = parse_file(source, FileId(0))?;
    let comments = scan_comments(source);
    if comments.is_empty() {
        Ok(format_file(&file))
    } else {
        Ok(format_file_with_comments(&file, source, &comments))
    }
}

/// Formats a parsed [`SourceFile`] into canonical `.num` text.
#[must_use]
pub fn format_file(file: &SourceFile) -> String {
    format_file_impl(file, None)
}

fn format_file_with_comments(file: &SourceFile, source: &str, comments: &[Comment]) -> String {
    let mut emitter = CommentEmitter::new(source, comments);
    format_file_impl(file, Some(&mut emitter))
}

struct CommentEmitter<'a> {
    source: &'a str,
    comments: &'a [Comment],
    line_starts: Vec<usize>,
    cursor: usize,
}

impl<'a> CommentEmitter<'a> {
    fn new(source: &'a str, comments: &'a [Comment]) -> Self {
        let mut line_starts = vec![0usize];
        for (idx, &b) in source.as_bytes().iter().enumerate() {
            if b == b'\n' {
                line_starts.push(idx + 1);
            }
        }
        Self {
            source,
            comments,
            line_starts,
            cursor: 0,
        }
    }

    fn line_of_offset(&self, offset: usize) -> usize {
        self.line_starts
            .partition_point(|&s| s <= offset)
            .saturating_sub(1)
    }

    fn find_byte_after(&self, start: u32, end: u32, needle: u8) -> Option<usize> {
        let bytes = self.source.as_bytes();
        let mut pos = (start as usize).min(bytes.len());
        let limit = (end as usize).min(bytes.len());
        while pos < limit {
            let b = bytes[pos];
            if b == b'#' || (b == b'/' && pos + 1 < limit && bytes[pos + 1] == b'/') {
                while pos < limit && bytes[pos] != b'\n' {
                    pos += 1;
                }
                continue;
            }
            if b == b'/' && pos + 1 < limit && bytes[pos + 1] == b'*' {
                pos += 2;
                while pos + 1 < limit {
                    if bytes[pos] == b'*' && bytes[pos + 1] == b'/' {
                        pos += 2;
                        break;
                    }
                    pos += 1;
                }
                continue;
            }
            if b == needle {
                return Some(pos);
            }
            pos += 1;
        }
        None
    }

    fn emit_leading(&mut self, out: &mut String, before_offset: u32, indent: usize) {
        let limit = before_offset as usize;
        while self.cursor < self.comments.len() && self.comments[self.cursor].start < limit {
            push_indent(out, indent);
            out.push_str(&self.comments[self.cursor].text);
            out.push('\n');
            self.cursor += 1;
        }
    }

    fn emit_trailing(&mut self, out: &mut String, end_offset: u32) {
        let target_line = self.line_of_offset(end_offset.saturating_sub(1) as usize);
        while self.cursor < self.comments.len()
            && self.comments[self.cursor].is_trailing_on_code_line
            && self.comments[self.cursor].line == target_line
        {
            out.push_str("  ");
            out.push_str(&self.comments[self.cursor].text);
            self.cursor += 1;
        }
    }

    fn emit_remaining(&mut self, out: &mut String, indent: usize) {
        while self.cursor < self.comments.len() {
            push_indent(out, indent);
            out.push_str(&self.comments[self.cursor].text);
            out.push('\n');
            self.cursor += 1;
        }
    }
}

enum TopItem<'a> {
    Fn(&'a FnDef),
    Dist(&'a DistDef),
    Model(&'a ModelDef),
}

impl TopItem<'_> {
    const fn span_start(&self) -> u32 {
        match self {
            Self::Fn(f) => f.span.start,
            Self::Dist(d) => d.span.start,
            Self::Model(m) => m.span.start,
        }
    }
}

fn format_file_impl(file: &SourceFile, mut ce: Option<&mut CommentEmitter<'_>>) -> String {
    let mut out = String::new();
    let mut need_blank = false;

    if let Some(module) = &file.module {
        if let Some(c) = ce.as_deref_mut() {
            c.emit_leading(&mut out, module.span.start, 0);
        }
        let _ = write!(out, "module {}", module.joined());
        if let Some(c) = ce.as_deref_mut() {
            c.emit_trailing(&mut out, module.span.end);
        }
        out.push('\n');
        need_blank = true;
    }

    if !file.imports.is_empty() {
        if need_blank {
            out.push('\n');
        }
        for imp in &file.imports {
            if let Some(c) = ce.as_deref_mut() {
                c.emit_leading(&mut out, imp.span.start, 0);
            }
            format_import(&mut out, imp);
            if let Some(c) = ce.as_deref_mut() {
                c.emit_trailing(&mut out, imp.span.end);
            }
            out.push('\n');
        }
        need_blank = true;
    }

    let mut items: Vec<TopItem<'_>> =
        Vec::with_capacity(file.functions.len() + file.dists.len() + file.models.len());
    items.extend(file.functions.iter().map(TopItem::Fn));
    items.extend(file.dists.iter().map(TopItem::Dist));
    items.extend(file.models.iter().map(TopItem::Model));
    items.sort_by_key(TopItem::span_start);

    for (idx, item) in items.iter().enumerate() {
        if idx > 0 || need_blank {
            out.push('\n');
        }
        if let Some(c) = ce.as_deref_mut() {
            c.emit_leading(&mut out, item.span_start(), 0);
        }
        match item {
            TopItem::Fn(f) => format_fn(&mut out, f, ce.as_deref_mut()),
            TopItem::Dist(d) => format_dist(&mut out, d, ce.as_deref_mut()),
            TopItem::Model(m) => format_model(&mut out, m, ce.as_deref_mut()),
        }
        out.push('\n');
    }

    if let Some(c) = ce {
        c.emit_remaining(&mut out, 0);
    }

    out
}

fn format_import(out: &mut String, imp: &ImportDecl) {
    let _ = write!(out, "import {}", imp.path.joined());
    if let Some(alias) = &imp.alias {
        let _ = write!(out, " as {alias}");
    }
}

fn format_fn(out: &mut String, func: &FnDef, mut ce: Option<&mut CommentEmitter<'_>>) {
    let _ = write!(out, "fn {}(", func.name);
    format_fn_params(out, &func.params);
    out.push(')');
    if let Some(ret) = &func.return_ty {
        out.push_str(" -> ");
        format_type_expr(out, ret);
    }
    out.push_str(" {");
    if let Some(c) = ce.as_deref_mut()
        && let Some(pos) = c.find_byte_after(func.span.start, func.span.end, b'{')
    {
        #[allow(clippy::cast_possible_truncation)]
        c.emit_trailing(out, (pos + 1) as u32);
    }
    out.push('\n');
    for stmt in &func.body {
        format_fn_stmt(out, stmt, 1, ce.as_deref_mut());
    }
    if let Some(c) = ce.as_deref_mut() {
        c.emit_leading(out, func.span.end.saturating_sub(1), 1);
    }
    out.push('}');
    if let Some(c) = ce {
        c.emit_trailing(out, func.span.end);
    }
}

fn format_dist(out: &mut String, dist: &DistDef, mut ce: Option<&mut CommentEmitter<'_>>) {
    let _ = write!(out, "dist {}(", dist.name);
    format_fn_params(out, &dist.params);
    let _ = write!(out, ") |{}| {{", dist.value_var);
    if let Some(c) = ce.as_deref_mut()
        && let Some(pos) = c.find_byte_after(dist.span.start, dist.span.end, b'{')
    {
        #[allow(clippy::cast_possible_truncation)]
        c.emit_trailing(out, (pos + 1) as u32);
    }
    out.push('\n');
    for stmt in &dist.body {
        format_fn_stmt(out, stmt, 1, ce.as_deref_mut());
    }
    if let Some(c) = ce.as_deref_mut() {
        c.emit_leading(out, dist.span.end.saturating_sub(1), 1);
    }
    out.push('}');
    if let Some(c) = ce {
        c.emit_trailing(out, dist.span.end);
    }
}

fn format_fn_params(out: &mut String, params: &[FnParam]) {
    for (i, p) in params.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(&p.name);
        if let Some(ty) = &p.ty {
            out.push_str(": ");
            format_type_expr(out, ty);
        }
    }
}

fn format_fn_stmt(
    out: &mut String,
    stmt: &FnStmt,
    indent: usize,
    mut ce: Option<&mut CommentEmitter<'_>>,
) {
    let span = match stmt {
        FnStmt::Bind { span, .. } | FnStmt::Return { span, .. } | FnStmt::Expr { span, .. } => {
            *span
        }
    };
    if let Some(c) = ce.as_deref_mut() {
        c.emit_leading(out, span.start, indent);
    }
    push_indent(out, indent);
    match stmt {
        FnStmt::Bind {
            name, ty, value, ..
        } => {
            out.push_str(name);
            if let Some(t) = ty {
                out.push_str(": ");
                format_type_expr(out, t);
            }
            out.push_str(" = ");
            format_expr(out, value);
        }
        FnStmt::Return { value, .. } => {
            out.push_str("return ");
            format_expr(out, value);
        }
        FnStmt::Expr { value, .. } => {
            format_expr(out, value);
        }
    }
    if let Some(c) = ce {
        c.emit_trailing(out, span.end);
    }
    out.push('\n');
}

fn format_model(out: &mut String, model: &ModelDef, mut ce: Option<&mut CommentEmitter<'_>>) {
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
            if let Some(c) = ce.as_deref_mut() {
                c.emit_leading(out, p.span.start, 1);
            }
            out.push_str("    ");
            format_param(out, p);
            if i + 1 < model.params.len() {
                out.push(',');
            }
            if let Some(c) = ce.as_deref_mut() {
                c.emit_trailing(out, p.span.end);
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
    out.push_str(") {");
    if let Some(c) = ce.as_deref_mut()
        && let Some(pos) = c.find_byte_after(model.span.start, model.span.end, b'{')
    {
        #[allow(clippy::cast_possible_truncation)]
        c.emit_trailing(out, (pos + 1) as u32);
    }
    out.push('\n');
    for stmt in &model.body {
        format_stmt(out, stmt, 1, ce.as_deref_mut());
    }
    if let Some(c) = ce.as_deref_mut() {
        c.emit_leading(out, model.span.end.saturating_sub(1), 1);
    }
    out.push('}');
    if let Some(c) = ce {
        c.emit_trailing(out, model.span.end);
    }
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

#[allow(clippy::too_many_lines)]
fn format_stmt(
    out: &mut String,
    stmt: &Stmt,
    indent: usize,
    mut ce: Option<&mut CommentEmitter<'_>>,
) {
    let span = match stmt {
        Stmt::Sample { span, .. }
        | Stmt::Observe { span, .. }
        | Stmt::Bind { span, .. }
        | Stmt::Plate { span, .. }
        | Stmt::Emit { span, .. }
        | Stmt::Return { span, .. }
        | Stmt::Potential { span, .. } => *span,
    };
    if let Some(c) = ce.as_deref_mut() {
        c.emit_leading(out, span.start, indent);
    }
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
            if let Some(c) = ce.as_deref_mut() {
                c.emit_trailing(out, span.end);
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
            if let Some(c) = ce.as_deref_mut() {
                c.emit_trailing(out, span.end);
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
            if let Some(c) = ce.as_deref_mut() {
                c.emit_trailing(out, span.end);
            }
            out.push('\n');
        }
        Stmt::Plate { var, dim, body, .. } => {
            let _ = write!(out, "plate {var} in {dim} {{");
            if let Some(c) = ce.as_deref_mut()
                && let Some(pos) = c.find_byte_after(span.start, span.end, b'{')
            {
                #[allow(clippy::cast_possible_truncation)]
                c.emit_trailing(out, (pos + 1) as u32);
            }
            out.push('\n');
            for s in body {
                format_stmt(out, s, indent + 1, ce.as_deref_mut());
            }
            if let Some(c) = ce.as_deref_mut() {
                c.emit_leading(out, span.end.saturating_sub(1), indent + 1);
            }
            push_indent(out, indent);
            out.push('}');
            if let Some(c) = ce.as_deref_mut() {
                c.emit_trailing(out, span.end);
            }
            out.push('\n');
        }
        Stmt::Emit { name, value, .. } => {
            let _ = write!(out, "emit {name} = ");
            format_expr(out, value);
            if let Some(c) = ce.as_deref_mut() {
                c.emit_trailing(out, span.end);
            }
            out.push('\n');
        }
        Stmt::Return { value, .. } => {
            out.push_str("return ");
            format_expr(out, value);
            if let Some(c) = ce.as_deref_mut() {
                c.emit_trailing(out, span.end);
            }
            out.push('\n');
        }
        Stmt::Potential { scope, expr, .. } => {
            let _ = write!(out, "potential({}) += ", scope.join(", "));
            format_expr(out, expr);
            if let Some(c) = ce {
                c.emit_trailing(out, span.end);
            }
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

#[allow(clippy::too_many_lines)]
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
        ExprKind::UserOde {
            stiff,
            y0,
            t0,
            ts,
            time_var,
            state_var,
            rhs,
        } => {
            let kw = if *stiff { "ode_bdf" } else { "ode_rk45" };
            let _ = write!(out, "{kw}(");
            format_expr(out, y0);
            out.push_str(", ");
            format_expr(out, t0);
            out.push_str(", ");
            format_expr(out, ts);
            let _ = write!(out, ") with |{time_var}, {state_var}| {{ ");
            format_expr(out, rhs);
            out.push_str(" }");
        }
        ExprKind::Paren(inner) => {
            out.push('(');
            format_expr(out, inner);
            out.push(')');
        }
    }
}

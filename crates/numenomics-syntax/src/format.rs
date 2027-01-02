//! Canonical deterministic pretty-printer / formatter (`numenomics fmt`).
//!
//! Applies Wadler/rustfmt-style line-width wrapping at [`MAX_LINE_WIDTH`] (100 columns)
//! for parameter and argument lists across `model`/`submodel` headers (dimension and
//! value parameter lists), `fn` headers, `dist` headers, function/submodel calls
//! (`ExprKind::Call`), distribution calls (`DistCall`), and user-defined ODE calls
//! (`ExprKind::UserOde`). Multi-line lists always emit trailing commas, indent items
//! by 4 spaces, and preserve comments deterministically and idempotently.

use crate::ast::{
    DimParam, DimParamKind, DistCall, DistDef, DistModifierAst, Expr, ExprKind, FnDef, FnParam,
    FnStmt, ImportDecl, LValue, ModelDef, ParamDecl, SourceFile, Stmt, SupportSpec, TypeExpr, UnOp,
};
use crate::lexer::{Comment, scan_comments};
use crate::parser::{ParseError, parse_file};
use numenomics_model::{FileId, SourceSpan};
use std::fmt::Write;

/// Maximum target line width (in Unicode scalar columns) before wrapping
/// parameter and argument lists onto multiple lines.
pub const MAX_LINE_WIDTH: usize = 100;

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
    Formatter::new(None).format_source_file(file)
}

fn format_file_with_comments(file: &SourceFile, source: &str, comments: &[Comment]) -> String {
    Formatter::new(Some(CommentEmitter::new(source, comments))).format_source_file(file)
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

    fn skip_comment_at(&self, pos: usize, limit: usize) -> Option<usize> {
        let bytes = self.source.as_bytes();
        if pos >= limit {
            return None;
        }
        let b = bytes[pos];
        if b == b'#' || (b == b'/' && pos + 1 < limit && bytes[pos + 1] == b'/') {
            let mut p = pos + if b == b'#' { 1 } else { 2 };
            while p < limit && bytes[p] != b'\n' {
                p += 1;
            }
            return Some(p);
        }
        if b == b'/' && pos + 1 < limit && bytes[pos + 1] == b'*' {
            let mut p = pos + 2;
            while p + 1 < limit {
                if bytes[p] == b'*' && bytes[p + 1] == b'/' {
                    return Some(p + 2);
                }
                p += 1;
            }
            return Some(limit);
        }
        None
    }

    fn skip_ws_and_comments(&self, mut pos: usize, limit: usize) -> usize {
        let bytes = self.source.as_bytes();
        let limit = limit.min(bytes.len());
        while pos < limit {
            if bytes[pos].is_ascii_whitespace() {
                pos += 1;
                continue;
            }
            if let Some(next) = self.skip_comment_at(pos, limit) {
                pos = next;
                continue;
            }
            break;
        }
        pos
    }

    fn skip_ident(&self, mut pos: usize, limit: usize) -> usize {
        let bytes = self.source.as_bytes();
        let limit = limit.min(bytes.len());
        while pos < limit && (bytes[pos].is_ascii_alphanumeric() || bytes[pos] == b'_') {
            pos += 1;
        }
        pos
    }

    fn find_byte_after(&self, start: u32, end: u32, needle: u8) -> Option<usize> {
        let bytes = self.source.as_bytes();
        let mut pos = (start as usize).min(bytes.len());
        let limit = (end as usize).min(bytes.len());
        while pos < limit {
            if let Some(next) = self.skip_comment_at(pos, limit) {
                pos = next;
                continue;
            }
            if bytes[pos] == needle {
                return Some(pos);
            }
            pos += 1;
        }
        None
    }

    fn find_matching_delim(&self, open_pos: usize, end: u32, open: u8, close: u8) -> Option<usize> {
        let bytes = self.source.as_bytes();
        let limit = (end as usize).min(bytes.len());
        let mut pos = open_pos.saturating_add(1);
        let mut depth = 1usize;
        while pos < limit {
            if let Some(next) = self.skip_comment_at(pos, limit) {
                pos = next;
                continue;
            }
            let b = bytes[pos];
            if b == open {
                depth += 1;
            } else if b == close {
                depth -= 1;
                if depth == 0 {
                    return Some(pos);
                }
            }
            pos += 1;
        }
        None
    }

    fn find_paren_delims(&self, span: SourceSpan) -> Option<(usize, usize)> {
        let open = self.find_byte_after(span.start, span.end, b'(')?;
        let close = self.find_matching_delim(open, span.end, b'(', b')')?;
        Some((open, close))
    }

    fn find_model_delims(&self, model: &ModelDef) -> ModelDelims {
        let bytes = self.source.as_bytes();
        let limit = (model.span.end as usize).min(bytes.len());
        let mut pos = self.skip_ws_and_comments(model.span.start as usize, limit);
        // Skip `model` keyword and model identifier.
        pos = self.skip_ident(pos, limit);
        pos = self.skip_ws_and_comments(pos, limit);
        pos = self.skip_ident(pos, limit);
        pos = self.skip_ws_and_comments(pos, limit);

        let mut dims = None;
        if pos < limit
            && bytes[pos] == b'['
            && let Some(close) = self.find_matching_delim(pos, model.span.end, b'[', b']')
        {
            dims = Some((pos, close));
            pos = self.skip_ws_and_comments(close + 1, limit);
        }

        let mut params = None;
        if pos < limit
            && bytes[pos] == b'('
            && let Some(close) = self.find_matching_delim(pos, model.span.end, b'(', b')')
        {
            params = Some((pos, close));
            pos = self.skip_ws_and_comments(close + 1, limit);
        }

        let brace = if pos < limit && bytes[pos] == b'{' {
            Some(pos)
        } else {
            #[allow(clippy::cast_possible_truncation)]
            self.find_byte_after(pos as u32, model.span.end, b'{')
        };

        ModelDelims {
            dims,
            params,
            brace,
        }
    }

    fn find_fn_delims(&self, func: &FnDef) -> HeaderDelims {
        let params = self.find_paren_delims(func.span);
        let after_ret = func.return_ty.as_ref().map_or_else(
            || {
                #[allow(clippy::cast_possible_truncation)]
                params.map_or(func.span.start, |(_, c)| (c + 1) as u32)
            },
            |rt| rt.span.end,
        );
        let brace = self.find_byte_after(after_ret, func.span.end, b'{');
        HeaderDelims { params, brace }
    }

    fn find_dist_delims(&self, dist: &DistDef) -> HeaderDelims {
        let params = self.find_paren_delims(dist.span);
        #[allow(clippy::cast_possible_truncation)]
        let after_params = params.map_or(dist.span.start, |(_, c)| (c + 1) as u32);
        let brace = self.find_byte_after(after_params, dist.span.end, b'{');
        HeaderDelims { params, brace }
    }

    fn has_comments_in(&self, start_exclusive: usize, end_exclusive: usize) -> bool {
        self.comments[self.cursor..]
            .iter()
            .take_while(|c| c.start < end_exclusive)
            .any(|c| c.start > start_exclusive)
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

    fn emit_trailing_before(&mut self, out: &mut String, end_offset: u32, max_offset: u32) {
        let target_line = self.line_of_offset(end_offset.saturating_sub(1) as usize);
        let limit = max_offset as usize;
        while self.cursor < self.comments.len()
            && self.comments[self.cursor].start < limit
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

struct ModelDelims {
    dims: Option<(usize, usize)>,
    params: Option<(usize, usize)>,
    brace: Option<usize>,
}

struct HeaderDelims {
    params: Option<(usize, usize)>,
    brace: Option<usize>,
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

struct Formatter<'a> {
    out: String,
    comments: Option<CommentEmitter<'a>>,
}

impl<'a> Formatter<'a> {
    const fn new(comments: Option<CommentEmitter<'a>>) -> Self {
        Self {
            out: String::new(),
            comments,
        }
    }

    fn current_col(&self) -> usize {
        match self.out.rfind('\n') {
            Some(pos) => self.out[pos + 1..].chars().count(),
            None => self.out.chars().count(),
        }
    }

    fn push_indent(&mut self, indent: usize) {
        push_indent(&mut self.out, indent);
    }

    fn has_comments_in(&self, start_exclusive: usize, end_exclusive: usize) -> bool {
        self.comments
            .as_ref()
            .is_some_and(|ce| ce.has_comments_in(start_exclusive, end_exclusive))
    }

    fn emit_leading(&mut self, before_offset: u32, indent: usize) {
        if let Some(ce) = &mut self.comments {
            ce.emit_leading(&mut self.out, before_offset, indent);
        }
    }

    fn emit_trailing_before(&mut self, end_offset: u32, max_offset: u32) {
        if let Some(ce) = &mut self.comments {
            ce.emit_trailing_before(&mut self.out, end_offset, max_offset);
        }
    }

    fn format_source_file(mut self, file: &SourceFile) -> String {
        let mut need_blank = false;

        let mut items: Vec<TopItem<'_>> =
            Vec::with_capacity(file.functions.len() + file.dists.len() + file.models.len());
        items.extend(file.functions.iter().map(TopItem::Fn));
        items.extend(file.dists.iter().map(TopItem::Dist));
        items.extend(file.models.iter().map(TopItem::Model));
        items.sort_by_key(TopItem::span_start);

        let first_top_start = items.first().map_or(u32::MAX, TopItem::span_start);

        if let Some(module) = &file.module {
            self.emit_leading(module.span.start, 0);
            let _ = write!(self.out, "module {}", module.joined());
            let next_start = file
                .imports
                .first()
                .map_or(first_top_start, |imp| imp.span.start);
            self.emit_trailing_before(module.span.end, next_start);
            self.out.push('\n');
            need_blank = true;
        }

        if !file.imports.is_empty() {
            if need_blank {
                self.out.push('\n');
            }
            for (idx, imp) in file.imports.iter().enumerate() {
                self.emit_leading(imp.span.start, 0);
                format_import(&mut self.out, imp);
                let next_start = file
                    .imports
                    .get(idx + 1)
                    .map_or(first_top_start, |next| next.span.start);
                self.emit_trailing_before(imp.span.end, next_start);
                self.out.push('\n');
            }
            need_blank = true;
        }

        for (idx, item) in items.iter().enumerate() {
            if idx > 0 || need_blank {
                self.out.push('\n');
            }
            let next_start = items.get(idx + 1).map_or(u32::MAX, TopItem::span_start);
            self.emit_leading(item.span_start(), 0);
            match item {
                TopItem::Fn(f) => self.format_fn(f, next_start),
                TopItem::Dist(d) => self.format_dist(d, next_start),
                TopItem::Model(m) => self.format_model(m, next_start),
            }
            self.out.push('\n');
        }

        if let Some(ce) = &mut self.comments {
            ce.emit_remaining(&mut self.out, 0);
        }

        self.out
    }

    #[allow(clippy::too_many_arguments)]
    fn format_delimited_list<T>(
        &mut self,
        open: char,
        close: char,
        items: &[T],
        indent: usize,
        trailing_width: usize,
        delim_span: Option<(usize, usize)>,
        item_span: impl Fn(&T) -> SourceSpan,
        format_flat_item: impl Fn(&mut String, &T),
        format_item: impl Fn(&mut Self, &T, usize, usize),
    ) {
        let has_inner_comments = delim_span.is_some_and(|(o, c)| self.has_comments_in(o, c));

        if items.is_empty() && !has_inner_comments {
            self.out.push(open);
            self.out.push(close);
            return;
        }

        if !has_inner_comments {
            let mut flat = String::new();
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    flat.push_str(", ");
                }
                format_flat_item(&mut flat, item);
            }
            let flat_width = flat.chars().count();
            if self.current_col() + 1 + flat_width + 1 + trailing_width <= MAX_LINE_WIDTH {
                self.out.push(open);
                self.out.push_str(&flat);
                self.out.push(close);
                return;
            }
        }

        self.out.push(open);
        if let Some((open_pos, close_pos)) = delim_span {
            let first_boundary = items
                .first()
                .map_or(close_pos, |item| item_span(item).start as usize);
            let open_on_separate_line = self
                .comments
                .as_ref()
                .is_some_and(|ce| ce.line_of_offset(open_pos) != ce.line_of_offset(first_boundary));
            if open_on_separate_line {
                #[allow(clippy::cast_possible_truncation)]
                self.emit_trailing_before((open_pos + 1) as u32, first_boundary as u32);
            }
        }
        self.out.push('\n');

        let item_indent = indent + 1;
        for (i, item) in items.iter().enumerate() {
            let span = item_span(item);
            self.emit_leading(span.start, item_indent);
            self.push_indent(item_indent);
            format_item(self, item, item_indent, 1);
            self.out.push(',');
            let next_boundary = if i + 1 < items.len() {
                item_span(&items[i + 1]).start
            } else {
                #[allow(clippy::cast_possible_truncation)]
                delim_span.map_or(u32::MAX, |(_, c)| c as u32)
            };
            self.emit_trailing_before(span.end, next_boundary);
            self.out.push('\n');
        }

        if let Some((_, close_pos)) = delim_span {
            #[allow(clippy::cast_possible_truncation)]
            self.emit_leading(close_pos as u32, item_indent);
        }
        self.push_indent(indent);
        self.out.push(close);
    }

    fn format_fn(&mut self, func: &FnDef, next_top_start: u32) {
        let delims = self.comments.as_ref().map(|ce| ce.find_fn_delims(func));
        let params_delim = delims.as_ref().and_then(|d| d.params);
        let brace_pos = delims.as_ref().and_then(|d| d.brace);

        let mut suffix_flat = String::new();
        if let Some(ret) = &func.return_ty {
            suffix_flat.push_str(" -> ");
            format_type_expr_flat(&mut suffix_flat, ret);
        }
        suffix_flat.push_str(" {");
        let suffix_width = suffix_flat.chars().count();

        let _ = write!(self.out, "fn {}", func.name);
        self.format_delimited_list(
            '(',
            ')',
            &func.params,
            0,
            suffix_width,
            params_delim,
            |p| p.span,
            format_fn_param_flat,
            Self::format_fn_param,
        );
        if let Some(ret) = &func.return_ty {
            self.out.push_str(" -> ");
            self.format_type_expr(ret, 0, 2);
        }
        self.out.push_str(" {");
        let body_end_limit = func.span.end.saturating_sub(1);
        let first_body_limit = func.body.first().map_or(body_end_limit, fn_stmt_span_start);
        if let Some(pos) = brace_pos {
            #[allow(clippy::cast_possible_truncation)]
            self.emit_trailing_before((pos + 1) as u32, first_body_limit);
        }
        self.out.push('\n');
        for (idx, stmt) in func.body.iter().enumerate() {
            let next_limit = func
                .body
                .get(idx + 1)
                .map_or(body_end_limit, fn_stmt_span_start);
            self.format_fn_stmt(stmt, 1, next_limit);
        }
        self.emit_leading(body_end_limit, 1);
        self.out.push('}');
        self.emit_trailing_before(func.span.end, next_top_start);
    }

    fn format_dist(&mut self, dist: &DistDef, next_top_start: u32) {
        let delims = self.comments.as_ref().map(|ce| ce.find_dist_delims(dist));
        let params_delim = delims.as_ref().and_then(|d| d.params);
        let brace_pos = delims.as_ref().and_then(|d| d.brace);

        let suffix = format!(" |{}| {{", dist.value_var);
        let suffix_width = suffix.chars().count();

        let _ = write!(self.out, "dist {}", dist.name);
        self.format_delimited_list(
            '(',
            ')',
            &dist.params,
            0,
            suffix_width,
            params_delim,
            |p| p.span,
            format_fn_param_flat,
            Self::format_fn_param,
        );
        self.out.push_str(&suffix);
        let body_end_limit = dist.span.end.saturating_sub(1);
        let first_body_limit = dist.body.first().map_or(body_end_limit, fn_stmt_span_start);
        if let Some(pos) = brace_pos {
            #[allow(clippy::cast_possible_truncation)]
            self.emit_trailing_before((pos + 1) as u32, first_body_limit);
        }
        self.out.push('\n');
        for (idx, stmt) in dist.body.iter().enumerate() {
            let next_limit = dist
                .body
                .get(idx + 1)
                .map_or(body_end_limit, fn_stmt_span_start);
            self.format_fn_stmt(stmt, 1, next_limit);
        }
        self.emit_leading(body_end_limit, 1);
        self.out.push('}');
        self.emit_trailing_before(dist.span.end, next_top_start);
    }

    fn format_fn_param(&mut self, p: &FnParam, indent: usize, trailing_width: usize) {
        self.out.push_str(&p.name);
        if let Some(ty) = &p.ty {
            self.out.push_str(": ");
            self.format_type_expr(ty, indent, trailing_width);
        }
    }

    fn format_fn_stmt(&mut self, stmt: &FnStmt, indent: usize, next_limit: u32) {
        let span = fn_stmt_span(stmt);
        self.emit_leading(span.start, indent);
        self.push_indent(indent);
        match stmt {
            FnStmt::Bind {
                name, ty, value, ..
            } => {
                self.out.push_str(name);
                if let Some(t) = ty {
                    self.out.push_str(": ");
                    let val_lead = 3 + leading_unbreakable_width(value, 0);
                    self.format_type_expr(t, indent, val_lead);
                }
                self.out.push_str(" = ");
                self.format_expr(value, indent, 0);
            }
            FnStmt::Return { value, .. } => {
                self.out.push_str("return ");
                self.format_expr(value, indent, 0);
            }
            FnStmt::Expr { value, .. } => {
                self.format_expr(value, indent, 0);
            }
        }
        self.emit_trailing_before(span.end, next_limit);
        self.out.push('\n');
    }

    fn format_model(&mut self, model: &ModelDef, next_top_start: u32) {
        let delims = self.comments.as_ref().map(|ce| ce.find_model_delims(model));
        let dims_delim = delims.as_ref().and_then(|d| d.dims);
        let params_delim = delims.as_ref().and_then(|d| d.params);
        let brace_pos = delims.as_ref().and_then(|d| d.brace);

        let _ = write!(self.out, "model {}", model.name);
        if !model.dims.is_empty() {
            // If params are empty, `() {` (4 chars) must stay on the closing `]` line;
            // otherwise `(` (1 char) starts on the closing `]` line.
            let dims_trailing = if model.params.is_empty() { 4 } else { 1 };
            self.format_delimited_list(
                '[',
                ']',
                &model.dims,
                0,
                dims_trailing,
                dims_delim,
                |d| d.span,
                format_dim_param_flat,
                |this, d, _indent, _trailing| format_dim_param_flat(&mut this.out, d),
            );
        }

        // ` {` (2 chars) follows `)`.
        self.format_delimited_list(
            '(',
            ')',
            &model.params,
            0,
            2,
            params_delim,
            |p| p.span,
            format_param_flat,
            Self::format_param,
        );

        self.out.push_str(" {");
        let body_end_limit = model.span.end.saturating_sub(1);
        let first_body_limit = model.body.first().map_or(body_end_limit, stmt_span_start);
        if let Some(pos) = brace_pos {
            #[allow(clippy::cast_possible_truncation)]
            self.emit_trailing_before((pos + 1) as u32, first_body_limit);
        }
        self.out.push('\n');
        for (idx, stmt) in model.body.iter().enumerate() {
            let next_limit = model
                .body
                .get(idx + 1)
                .map_or(body_end_limit, stmt_span_start);
            self.format_stmt(stmt, 1, next_limit);
        }
        self.emit_leading(body_end_limit, 1);
        self.out.push('}');
        self.emit_trailing_before(model.span.end, next_top_start);
    }

    fn format_param(&mut self, p: &ParamDecl, indent: usize, trailing_width: usize) {
        let _ = write!(self.out, "{}: ", p.name);
        let mask_width = p
            .missing_mask
            .as_ref()
            .map_or(0, |m| " | mi()".len() + m.chars().count());
        self.format_type_expr(&p.ty, indent, mask_width + trailing_width);
        if let Some(mask) = &p.missing_mask {
            let _ = write!(self.out, " | mi({mask})");
        }
    }

    fn format_type_expr(&mut self, ty: &TypeExpr, indent: usize, trailing_width: usize) {
        let dims_width = if ty.dims.is_empty() {
            0
        } else {
            2 + ty.dims.iter().map(|d| d.chars().count()).sum::<usize>()
                + ty.dims.len().saturating_sub(1) * 2
        };
        let support_trailing = dims_width + trailing_width;
        match &ty.support {
            SupportSpec::Real => self.out.push_str("real"),
            SupportSpec::Positive => self.out.push_str("positive"),
            SupportSpec::Unit => self.out.push_str("unit"),
            SupportSpec::Int => self.out.push_str("int"),
            SupportSpec::Bool => self.out.push_str("bool"),
            SupportSpec::Lower(e) => {
                self.out.push_str("lower(");
                self.format_expr(e, indent, 1 + support_trailing);
                self.out.push(')');
            }
            SupportSpec::Upper(e) => {
                self.out.push_str("upper(");
                self.format_expr(e, indent, 1 + support_trailing);
                self.out.push(')');
            }
            SupportSpec::Interval(lo, hi) => {
                self.out.push_str("interval(");
                let hi_lead = 2 + leading_unbreakable_width(hi, 1 + support_trailing);
                self.format_expr(lo, indent, hi_lead);
                self.out.push_str(", ");
                self.format_expr(hi, indent, 1 + support_trailing);
                self.out.push(')');
            }
            SupportSpec::Ordered(d) => {
                let _ = write!(self.out, "ordered[{d}]");
            }
            SupportSpec::PositiveOrdered(d) => {
                let _ = write!(self.out, "positive_ordered[{d}]");
            }
            SupportSpec::Simplex(d) => {
                let _ = write!(self.out, "simplex[{d}]");
            }
            SupportSpec::ZeroSum(d) => {
                let _ = write!(self.out, "zero_sum[{d}]");
            }
            SupportSpec::CholCorr(d) => {
                let _ = write!(self.out, "chol_corr[{d}]");
            }
            SupportSpec::CholCov(r, c) => {
                if r == c {
                    let _ = write!(self.out, "chol_cov[{r}]");
                } else {
                    let _ = write!(self.out, "chol_cov[{r}, {c}]");
                }
            }
            SupportSpec::Spd(d) => {
                let _ = write!(self.out, "spd[{d}]");
            }
            SupportSpec::UnitVector(d) => {
                let _ = write!(self.out, "unit_vector[{d}]");
            }
            SupportSpec::Finite(d) => {
                let _ = write!(self.out, "finite[{d}]");
            }
            SupportSpec::Index(d) => {
                let _ = write!(self.out, "index[{d}]");
            }
        }
        if !ty.dims.is_empty() {
            self.out.push('[');
            self.out.push_str(&ty.dims.join(", "));
            self.out.push(']');
        }
    }

    #[allow(clippy::too_many_lines)]
    fn format_stmt(&mut self, stmt: &Stmt, indent: usize, next_limit: u32) {
        let span = stmt_span(stmt);
        self.emit_leading(span.start, indent);
        self.push_indent(indent);
        match stmt {
            Stmt::Sample {
                target,
                ty,
                dist,
                modifiers,
                ..
            } => {
                self.format_lvalue(target, indent);
                if let Some(t) = ty {
                    self.out.push_str(": ");
                    self.format_type_expr(t, indent, 0);
                }
                self.out.push_str(" ~ ");
                let mod_lead = leading_unbreakable_modifiers_width(modifiers);
                self.format_dist_call(dist, indent, mod_lead);
                self.format_dist_modifiers(modifiers, indent);
                self.emit_trailing_before(span.end, next_limit);
                self.out.push('\n');
            }
            Stmt::Observe {
                value,
                dist,
                modifiers,
                ..
            } => {
                self.out.push_str("observe ");
                let mod_lead = leading_unbreakable_modifiers_width(modifiers);
                let after_val = if dist.args.is_empty() {
                    3 + dist.name.chars().count() + 2 + mod_lead
                } else {
                    3 + dist.name.chars().count() + 1
                };
                self.format_expr(value, indent, after_val);
                self.out.push_str(" ~ ");
                self.format_dist_call(dist, indent, mod_lead);
                self.format_dist_modifiers(modifiers, indent);
                self.emit_trailing_before(span.end, next_limit);
                self.out.push('\n');
            }
            Stmt::Bind {
                name,
                ty,
                value,
                is_local,
                ..
            } => {
                if *is_local {
                    self.out.push_str("let ");
                }
                self.out.push_str(name);
                if let Some(t) = ty {
                    self.out.push_str(": ");
                    let val_lead = 3 + leading_unbreakable_width(value, 0);
                    self.format_type_expr(t, indent, val_lead);
                }
                self.out.push_str(" = ");
                self.format_expr(value, indent, 0);
                self.emit_trailing_before(span.end, next_limit);
                self.out.push('\n');
            }
            Stmt::Plate { var, dim, body, .. } => {
                let _ = write!(self.out, "plate {var} in {dim} {{");
                let brace_pos = self
                    .comments
                    .as_ref()
                    .and_then(|ce| ce.find_byte_after(span.start, span.end, b'{'));
                let body_end_limit = span.end.saturating_sub(1);
                let first_body_limit = body.first().map_or(body_end_limit, stmt_span_start);
                if let Some(pos) = brace_pos {
                    #[allow(clippy::cast_possible_truncation)]
                    self.emit_trailing_before((pos + 1) as u32, first_body_limit);
                }
                self.out.push('\n');
                for (idx, s) in body.iter().enumerate() {
                    let s_next = body.get(idx + 1).map_or(body_end_limit, stmt_span_start);
                    self.format_stmt(s, indent + 1, s_next);
                }
                self.emit_leading(body_end_limit, indent + 1);
                self.push_indent(indent);
                self.out.push('}');
                self.emit_trailing_before(span.end, next_limit);
                self.out.push('\n');
            }
            Stmt::Emit { name, value, .. } => {
                let _ = write!(self.out, "emit {name} = ");
                self.format_expr(value, indent, 0);
                self.emit_trailing_before(span.end, next_limit);
                self.out.push('\n');
            }
            Stmt::Return { value, .. } => {
                self.out.push_str("return ");
                self.format_expr(value, indent, 0);
                self.emit_trailing_before(span.end, next_limit);
                self.out.push('\n');
            }
            Stmt::Potential { scope, expr, .. } => {
                let _ = write!(self.out, "potential({}) += ", scope.join(", "));
                self.format_expr(expr, indent, 0);
                self.emit_trailing_before(span.end, next_limit);
                self.out.push('\n');
            }
        }
    }

    fn format_lvalue(&mut self, lv: &LValue, indent: usize) {
        self.out.push_str(&lv.name);
        if !lv.indices.is_empty() {
            self.out.push('[');
            for (i, idx) in lv.indices.iter().enumerate() {
                if i > 0 {
                    self.out.push_str(", ");
                }
                self.format_expr(idx, indent, 1);
            }
            self.out.push(']');
        }
    }

    fn format_dist_call(&mut self, dist: &DistCall, indent: usize, trailing_width: usize) {
        let delim = self
            .comments
            .as_ref()
            .and_then(|ce| ce.find_paren_delims(dist.span));
        self.out.push_str(&dist.name);
        self.format_delimited_list(
            '(',
            ')',
            &dist.args,
            indent,
            trailing_width,
            delim,
            |arg| arg.span,
            format_expr_flat,
            |this, arg, arg_indent, arg_trailing| {
                this.format_expr(arg, arg_indent, arg_trailing);
            },
        );
    }

    fn format_dist_modifiers(&mut self, modifiers: &[DistModifierAst], indent: usize) {
        for (i, modifier) in modifiers.iter().enumerate() {
            let rest_lead = leading_unbreakable_modifiers_width(&modifiers[i + 1..]);
            self.format_dist_modifier(modifier, indent, rest_lead);
        }
    }

    fn format_dist_modifier(
        &mut self,
        modifier: &DistModifierAst,
        indent: usize,
        trailing_width: usize,
    ) {
        match modifier {
            DistModifierAst::Trunc { lo, hi } => {
                self.out.push_str(" | trunc(");
                let hi_lead = 2 + leading_unbreakable_opt_bound(hi.as_deref(), 1 + trailing_width);
                self.format_opt_bound(lo.as_deref(), indent, hi_lead);
                self.out.push_str(", ");
                self.format_opt_bound(hi.as_deref(), indent, 1 + trailing_width);
                self.out.push(')');
            }
            DistModifierAst::Cens { lo, hi } => {
                self.out.push_str(" | cens(");
                let hi_lead = 2 + leading_unbreakable_opt_bound(hi.as_deref(), 1 + trailing_width);
                self.format_opt_bound(lo.as_deref(), indent, hi_lead);
                self.out.push_str(", ");
                self.format_opt_bound(hi.as_deref(), indent, 1 + trailing_width);
                self.out.push(')');
            }
            DistModifierAst::Mi { is_missing } => {
                self.out.push_str(" | mi(");
                self.format_expr(is_missing, indent, 1 + trailing_width);
                self.out.push(')');
            }
            DistModifierAst::Weight(w) => {
                self.out.push_str(" | weight(");
                self.format_expr(w, indent, 1 + trailing_width);
                self.out.push(')');
            }
        }
    }

    fn format_opt_bound(&mut self, bound: Option<&Expr>, indent: usize, trailing_width: usize) {
        match bound {
            Some(e) => self.format_expr(e, indent, trailing_width),
            None => self.out.push('_'),
        }
    }

    #[allow(clippy::too_many_lines)]
    fn format_expr(&mut self, expr: &Expr, indent: usize, trailing_width: usize) {
        match &expr.kind {
            ExprKind::Float(v) => format_float(&mut self.out, *v),
            ExprKind::Int(v) => {
                let _ = write!(self.out, "{v}");
            }
            ExprKind::Bool(b) => {
                self.out.push_str(if *b { "true" } else { "false" });
            }
            ExprKind::Ident(s) => self.out.push_str(s),
            ExprKind::Path(segs) => self.out.push_str(&segs.join(".")),
            ExprKind::Unary { op, expr: inner } => {
                self.out.push(match op {
                    UnOp::Neg => '-',
                    UnOp::Not => '!',
                });
                self.format_expr(inner, indent, trailing_width);
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let rhs_lead =
                    op.as_str().len() + 2 + leading_unbreakable_width(rhs, trailing_width);
                self.format_expr(lhs, indent, rhs_lead);
                let _ = write!(self.out, " {} ", op.as_str());
                self.format_expr(rhs, indent, trailing_width);
            }
            ExprKind::Call {
                callee,
                dim_args,
                args,
            } => {
                let delim = self
                    .comments
                    .as_ref()
                    .and_then(|ce| ce.find_paren_delims(expr.span));
                self.out.push_str(&callee.join("."));
                if !dim_args.is_empty() {
                    self.out.push('[');
                    self.out.push_str(&dim_args.join(", "));
                    self.out.push(']');
                }
                self.format_delimited_list(
                    '(',
                    ')',
                    args,
                    indent,
                    trailing_width,
                    delim,
                    |arg| arg.span,
                    format_expr_flat,
                    |this, arg, arg_indent, arg_trailing| {
                        this.format_expr(arg, arg_indent, arg_trailing);
                    },
                );
            }
            ExprKind::Index { base, indices } => {
                let idx_lead = 1 + leading_unbreakable_indices_width(indices, trailing_width);
                self.format_expr(base, indent, idx_lead);
                self.out.push('[');
                for (i, idx) in indices.iter().enumerate() {
                    if i > 0 {
                        self.out.push_str(", ");
                    }
                    let rest = if i + 1 < indices.len() {
                        2 + leading_unbreakable_indices_width(&indices[i + 1..], trailing_width)
                    } else {
                        1 + trailing_width
                    };
                    self.format_expr(idx, indent, rest);
                }
                self.out.push(']');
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
                let _ = write!(self.out, "{kw} {var} in {seq_dim} init ");
                let after_init = " with || { ".len()
                    + carry.chars().count()
                    + leading_unbreakable_width(body, 2 + trailing_width);
                self.format_expr(init, indent, after_init);
                let _ = write!(self.out, " with |{carry}| {{ ");
                self.format_expr(body, indent, 2 + trailing_width);
                self.out.push_str(" }");
            }
            ExprKind::UserOde {
                stiff,
                y0,
                t0,
                ts,
                tols,
                time_var,
                state_var,
                rhs,
            } => {
                let kw = match (*stiff, tols.is_some()) {
                    (true, true) => "ode_bdf_tol",
                    (true, false) => "ode_bdf",
                    (false, true) => "ode_rk45_tol",
                    (false, false) => "ode_rk45",
                };
                let delim = self
                    .comments
                    .as_ref()
                    .and_then(|ce| ce.find_paren_delims(expr.span));
                let ode_suffix_lead = " with |, | { ".len()
                    + time_var.chars().count()
                    + state_var.chars().count()
                    + leading_unbreakable_width(rhs, 2 + trailing_width);
                self.out.push_str(kw);
                let mut args: Vec<&Expr> = vec![y0.as_ref(), t0.as_ref(), ts.as_ref()];
                if let Some(tol_arr) = tols {
                    args.extend(tol_arr.iter().map(Box::as_ref));
                }
                self.format_delimited_list(
                    '(',
                    ')',
                    &args,
                    indent,
                    ode_suffix_lead,
                    delim,
                    |arg| arg.span,
                    |buf, arg| format_expr_flat(buf, arg),
                    |this, arg, arg_indent, arg_trailing| {
                        this.format_expr(arg, arg_indent, arg_trailing);
                    },
                );
                let _ = write!(self.out, " with |{time_var}, {state_var}| {{ ");
                self.format_expr(rhs, indent, 2 + trailing_width);
                self.out.push_str(" }");
            }
            ExprKind::UserAlgebra {
                y_guess,
                tols,
                state_var,
                residual,
            } => {
                let delim = self
                    .comments
                    .as_ref()
                    .and_then(|ce| ce.find_paren_delims(expr.span));
                let suffix_lead = " with || { ".len()
                    + state_var.chars().count()
                    + leading_unbreakable_width(residual, 2 + trailing_width);
                self.out.push_str("algebra_solver");
                let mut args: Vec<&Expr> = vec![y_guess.as_ref()];
                if let Some(tol_arr) = tols {
                    args.extend(tol_arr.iter().map(Box::as_ref));
                }
                self.format_delimited_list(
                    '(',
                    ')',
                    &args,
                    indent,
                    suffix_lead,
                    delim,
                    |arg| arg.span,
                    |buf, arg| format_expr_flat(buf, arg),
                    |this, arg, arg_indent, arg_trailing| {
                        this.format_expr(arg, arg_indent, arg_trailing);
                    },
                );
                let _ = write!(self.out, " with |{state_var}| {{ ");
                self.format_expr(residual, indent, 2 + trailing_width);
                self.out.push_str(" }");
            }
            ExprKind::Paren(inner) => {
                self.out.push('(');
                self.format_expr(inner, indent, 1 + trailing_width);
                self.out.push(')');
            }
        }
    }
}

const fn stmt_span(stmt: &Stmt) -> SourceSpan {
    match stmt {
        Stmt::Sample { span, .. }
        | Stmt::Observe { span, .. }
        | Stmt::Bind { span, .. }
        | Stmt::Plate { span, .. }
        | Stmt::Emit { span, .. }
        | Stmt::Return { span, .. }
        | Stmt::Potential { span, .. } => *span,
    }
}

const fn stmt_span_start(stmt: &Stmt) -> u32 {
    stmt_span(stmt).start
}

const fn fn_stmt_span(stmt: &FnStmt) -> SourceSpan {
    match stmt {
        FnStmt::Bind { span, .. } | FnStmt::Return { span, .. } | FnStmt::Expr { span, .. } => {
            *span
        }
    }
}

const fn fn_stmt_span_start(stmt: &FnStmt) -> u32 {
    fn_stmt_span(stmt).start
}

fn push_indent(out: &mut String, indent: usize) {
    for _ in 0..indent {
        out.push_str("    ");
    }
}

fn format_import(out: &mut String, imp: &ImportDecl) {
    let _ = write!(out, "import {}", imp.path.joined());
    if let Some(alias) = &imp.alias {
        let _ = write!(out, " as {alias}");
    }
}

fn format_float(out: &mut String, v: f64) {
    let s = format!("{v}");
    if s.contains('.') || s.contains('e') || s.contains('E') {
        out.push_str(&s);
    } else {
        let _ = write!(out, "{s}.0");
    }
}

fn format_fn_param_flat(out: &mut String, p: &FnParam) {
    out.push_str(&p.name);
    if let Some(ty) = &p.ty {
        out.push_str(": ");
        format_type_expr_flat(out, ty);
    }
}

fn format_dim_param_flat(out: &mut String, d: &DimParam) {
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

fn format_param_flat(out: &mut String, p: &ParamDecl) {
    let _ = write!(out, "{}: ", p.name);
    format_type_expr_flat(out, &p.ty);
    if let Some(mask) = &p.missing_mask {
        let _ = write!(out, " | mi({mask})");
    }
}

fn format_type_expr_flat(out: &mut String, ty: &TypeExpr) {
    match &ty.support {
        SupportSpec::Real => out.push_str("real"),
        SupportSpec::Positive => out.push_str("positive"),
        SupportSpec::Unit => out.push_str("unit"),
        SupportSpec::Int => out.push_str("int"),
        SupportSpec::Bool => out.push_str("bool"),
        SupportSpec::Lower(e) => {
            out.push_str("lower(");
            format_expr_flat(out, e);
            out.push(')');
        }
        SupportSpec::Upper(e) => {
            out.push_str("upper(");
            format_expr_flat(out, e);
            out.push(')');
        }
        SupportSpec::Interval(lo, hi) => {
            out.push_str("interval(");
            format_expr_flat(out, lo);
            out.push_str(", ");
            format_expr_flat(out, hi);
            out.push(')');
        }
        SupportSpec::Ordered(d) => {
            let _ = write!(out, "ordered[{d}]");
        }
        SupportSpec::PositiveOrdered(d) => {
            let _ = write!(out, "positive_ordered[{d}]");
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
        SupportSpec::CholCov(r, c) => {
            if r == c {
                let _ = write!(out, "chol_cov[{r}]");
            } else {
                let _ = write!(out, "chol_cov[{r}, {c}]");
            }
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

#[allow(clippy::too_many_lines)]
fn format_expr_flat(out: &mut String, expr: &Expr) {
    match &expr.kind {
        ExprKind::Float(v) => format_float(out, *v),
        ExprKind::Int(v) => {
            let _ = write!(out, "{v}");
        }
        ExprKind::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        ExprKind::Ident(s) => out.push_str(s),
        ExprKind::Path(segs) => out.push_str(&segs.join(".")),
        ExprKind::Unary { op, expr } => {
            out.push(match op {
                UnOp::Neg => '-',
                UnOp::Not => '!',
            });
            format_expr_flat(out, expr);
        }
        ExprKind::Binary { op, lhs, rhs } => {
            format_expr_flat(out, lhs);
            let _ = write!(out, " {} ", op.as_str());
            format_expr_flat(out, rhs);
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
                format_expr_flat(out, arg);
            }
            out.push(')');
        }
        ExprKind::Index { base, indices } => {
            format_expr_flat(out, base);
            out.push('[');
            for (i, idx) in indices.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                format_expr_flat(out, idx);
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
            format_expr_flat(out, init);
            let _ = write!(out, " with |{carry}| {{ ");
            format_expr_flat(out, body);
            out.push_str(" }");
        }
        ExprKind::UserOde {
            stiff,
            y0,
            t0,
            ts,
            tols,
            time_var,
            state_var,
            rhs,
        } => {
            let kw = match (*stiff, tols.is_some()) {
                (true, true) => "ode_bdf_tol",
                (true, false) => "ode_bdf",
                (false, true) => "ode_rk45_tol",
                (false, false) => "ode_rk45",
            };
            let _ = write!(out, "{kw}(");
            format_expr_flat(out, y0);
            out.push_str(", ");
            format_expr_flat(out, t0);
            out.push_str(", ");
            format_expr_flat(out, ts);
            if let Some(tol_arr) = tols {
                for te in tol_arr {
                    out.push_str(", ");
                    format_expr_flat(out, te);
                }
            }
            let _ = write!(out, ") with |{time_var}, {state_var}| {{ ");
            format_expr_flat(out, rhs);
            out.push_str(" }");
        }
        ExprKind::UserAlgebra {
            y_guess,
            tols,
            state_var,
            residual,
        } => {
            out.push_str("algebra_solver(");
            format_expr_flat(out, y_guess);
            if let Some(tol_arr) = tols {
                for te in tol_arr {
                    out.push_str(", ");
                    format_expr_flat(out, te);
                }
            }
            let _ = write!(out, ") with |{state_var}| {{ ");
            format_expr_flat(out, residual);
            out.push_str(" }");
        }
        ExprKind::Paren(inner) => {
            out.push('(');
            format_expr_flat(out, inner);
            out.push(')');
        }
    }
}

fn flat_expr_width(expr: &Expr) -> usize {
    let mut s = String::new();
    format_expr_flat(&mut s, expr);
    s.chars().count()
}

/// Computes the minimum column width that must follow on the same line starting at
/// `expr` before the first possible line break inside `expr` (or the full flat width
/// plus `trailing_width` if `expr` contains no wrappable argument list).
fn leading_unbreakable_width(expr: &Expr, trailing_width: usize) -> usize {
    match &expr.kind {
        ExprKind::Float(_)
        | ExprKind::Int(_)
        | ExprKind::Bool(_)
        | ExprKind::Ident(_)
        | ExprKind::Path(_) => flat_expr_width(expr) + trailing_width,
        ExprKind::Unary { expr: inner, .. } => 1 + leading_unbreakable_width(inner, trailing_width),
        ExprKind::Paren(inner) => 1 + leading_unbreakable_width(inner, 1 + trailing_width),
        ExprKind::Binary { op, lhs, rhs } => {
            let tail = op.as_str().len() + 2 + leading_unbreakable_width(rhs, trailing_width);
            leading_unbreakable_width(lhs, tail)
        }
        ExprKind::Call {
            callee,
            dim_args,
            args,
        } => {
            if args.is_empty() {
                flat_expr_width(expr) + trailing_width
            } else {
                let mut prefix = callee.iter().map(|s| s.chars().count()).sum::<usize>()
                    + callee.len().saturating_sub(1);
                if !dim_args.is_empty() {
                    prefix += 2
                        + dim_args.iter().map(|d| d.chars().count()).sum::<usize>()
                        + dim_args.len().saturating_sub(1) * 2;
                }
                prefix + 1 // '('
            }
        }
        ExprKind::UserOde { stiff, tols, .. } => match (*stiff, tols.is_some()) {
            (true, true) => "ode_bdf_tol(".len(),
            (true, false) => "ode_bdf(".len(),
            (false, true) => "ode_rk45_tol(".len(),
            (false, false) => "ode_rk45(".len(),
        },
        ExprKind::UserAlgebra { .. } => "algebra_solver(".len(),
        ExprKind::Index { base, indices } => {
            let tail = 1 + leading_unbreakable_indices_width(indices, trailing_width);
            leading_unbreakable_width(base, tail)
        }
        ExprKind::Scan {
            var,
            seq_dim,
            init,
            carry,
            body,
            collect_all,
        } => {
            let kw_len = if *collect_all {
                "scan_all".len()
            } else {
                "scan".len()
            };
            let prefix = kw_len
                + 1
                + var.chars().count()
                + " in ".len()
                + seq_dim.chars().count()
                + " init ".len();
            let after_init = " with || { ".len()
                + carry.chars().count()
                + leading_unbreakable_width(body, 2 + trailing_width);
            prefix + leading_unbreakable_width(init, after_init)
        }
    }
}

fn expr_contains_wrappable_call(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Float(_)
        | ExprKind::Int(_)
        | ExprKind::Bool(_)
        | ExprKind::Ident(_)
        | ExprKind::Path(_) => false,
        ExprKind::Unary { expr: inner, .. } | ExprKind::Paren(inner) => {
            expr_contains_wrappable_call(inner)
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            expr_contains_wrappable_call(lhs) || expr_contains_wrappable_call(rhs)
        }
        ExprKind::Call { args, .. } => !args.is_empty(),
        ExprKind::UserOde { .. } | ExprKind::UserAlgebra { .. } => true,
        ExprKind::Index { base, indices } => {
            expr_contains_wrappable_call(base) || indices.iter().any(expr_contains_wrappable_call)
        }
        ExprKind::Scan { init, body, .. } => {
            expr_contains_wrappable_call(init) || expr_contains_wrappable_call(body)
        }
    }
}

fn leading_unbreakable_indices_width(indices: &[Expr], trailing_width: usize) -> usize {
    let mut width = 0usize;
    for (i, idx) in indices.iter().enumerate() {
        if i > 0 {
            width += 2; // ", "
        }
        if expr_contains_wrappable_call(idx) {
            return width + leading_unbreakable_width(idx, 0);
        }
        width += flat_expr_width(idx);
    }
    width + 1 + trailing_width // ']'
}

fn leading_unbreakable_opt_bound(bound: Option<&Expr>, trailing_width: usize) -> usize {
    match bound {
        Some(e) => leading_unbreakable_width(e, trailing_width),
        None => 1 + trailing_width,
    }
}

fn leading_unbreakable_modifiers_width(modifiers: &[DistModifierAst]) -> usize {
    let mut width = 0usize;
    for modifier in modifiers {
        match modifier {
            DistModifierAst::Trunc { lo, hi } => {
                width += " | trunc(".len();
                if lo.as_deref().is_some_and(expr_contains_wrappable_call) {
                    return width + leading_unbreakable_opt_bound(lo.as_deref(), 0);
                }
                width += lo.as_deref().map_or(1, flat_expr_width) + 2; // ", "
                if hi.as_deref().is_some_and(expr_contains_wrappable_call) {
                    return width + leading_unbreakable_opt_bound(hi.as_deref(), 0);
                }
                width += hi.as_deref().map_or(1, flat_expr_width) + 1; // ")"
            }
            DistModifierAst::Cens { lo, hi } => {
                width += " | cens(".len();
                if lo.as_deref().is_some_and(expr_contains_wrappable_call) {
                    return width + leading_unbreakable_opt_bound(lo.as_deref(), 0);
                }
                width += lo.as_deref().map_or(1, flat_expr_width) + 2;
                if hi.as_deref().is_some_and(expr_contains_wrappable_call) {
                    return width + leading_unbreakable_opt_bound(hi.as_deref(), 0);
                }
                width += hi.as_deref().map_or(1, flat_expr_width) + 1;
            }
            DistModifierAst::Mi { is_missing } => {
                width += " | mi(".len();
                if expr_contains_wrappable_call(is_missing) {
                    return width + leading_unbreakable_width(is_missing, 0);
                }
                width += flat_expr_width(is_missing) + 1;
            }
            DistModifierAst::Weight(w) => {
                width += " | weight(".len();
                if expr_contains_wrappable_call(w) {
                    return width + leading_unbreakable_width(w, 0);
                }
                width += flat_expr_width(w) + 1;
            }
        }
    }
    width
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::{
        DimParam, DistCall, DistDef, DistModifierAst, Expr, ExprKind, FnDef, FnParam, FnStmt,
        ImportDecl, LValue, ModelDef, ModulePath, ParamDecl, SourceFile, Stmt, SupportSpec,
        TypeExpr,
    };
    use std::path::Path;

    fn strip_expr(expr: &mut Expr) {
        expr.span = SourceSpan::SYNTHETIC;
        match &mut expr.kind {
            ExprKind::Float(_)
            | ExprKind::Int(_)
            | ExprKind::Bool(_)
            | ExprKind::Ident(_)
            | ExprKind::Path(_) => {}
            ExprKind::Unary { expr: inner, .. } | ExprKind::Paren(inner) => strip_expr(inner),
            ExprKind::Binary { lhs, rhs, .. } => {
                strip_expr(lhs);
                strip_expr(rhs);
            }
            ExprKind::Call { args, .. } => {
                for arg in args {
                    strip_expr(arg);
                }
            }
            ExprKind::Index { base, indices } => {
                strip_expr(base);
                for idx in indices {
                    strip_expr(idx);
                }
            }
            ExprKind::Scan { init, body, .. } => {
                strip_expr(init);
                strip_expr(body);
            }
            ExprKind::UserOde {
                y0,
                t0,
                ts,
                tols,
                rhs,
                ..
            } => {
                strip_expr(y0);
                strip_expr(t0);
                strip_expr(ts);
                if let Some(tol_arr) = tols {
                    for te in tol_arr {
                        strip_expr(te);
                    }
                }
                strip_expr(rhs);
            }
            ExprKind::UserAlgebra {
                y_guess,
                tols,
                residual,
                ..
            } => {
                strip_expr(y_guess);
                if let Some(tol_arr) = tols {
                    for te in tol_arr {
                        strip_expr(te);
                    }
                }
                strip_expr(residual);
            }
        }
    }

    fn strip_type_expr(ty: &mut TypeExpr) {
        ty.span = SourceSpan::SYNTHETIC;
        match &mut ty.support {
            SupportSpec::Lower(e) | SupportSpec::Upper(e) => strip_expr(e),
            SupportSpec::Interval(lo, hi) => {
                strip_expr(lo);
                strip_expr(hi);
            }
            SupportSpec::Real
            | SupportSpec::Positive
            | SupportSpec::Unit
            | SupportSpec::Ordered(_)
            | SupportSpec::PositiveOrdered(_)
            | SupportSpec::Simplex(_)
            | SupportSpec::ZeroSum(_)
            | SupportSpec::CholCorr(_)
            | SupportSpec::CholCov(_, _)
            | SupportSpec::Spd(_)
            | SupportSpec::UnitVector(_)
            | SupportSpec::Finite(_)
            | SupportSpec::Int
            | SupportSpec::Bool
            | SupportSpec::Index(_) => {}
        }
    }

    fn strip_fn_param(p: &mut FnParam) {
        p.span = SourceSpan::SYNTHETIC;
        if let Some(ty) = &mut p.ty {
            strip_type_expr(ty);
        }
    }

    fn strip_fn_stmt(stmt: &mut FnStmt) {
        match stmt {
            FnStmt::Bind {
                ty, value, span, ..
            } => {
                *span = SourceSpan::SYNTHETIC;
                if let Some(t) = ty {
                    strip_type_expr(t);
                }
                strip_expr(value);
            }
            FnStmt::Return { value, span } | FnStmt::Expr { value, span } => {
                *span = SourceSpan::SYNTHETIC;
                strip_expr(value);
            }
        }
    }

    fn strip_dist_call(dist: &mut DistCall) {
        dist.span = SourceSpan::SYNTHETIC;
        for arg in &mut dist.args {
            strip_expr(arg);
        }
    }

    fn strip_dist_modifier(m: &mut DistModifierAst) {
        match m {
            DistModifierAst::Trunc { lo, hi } | DistModifierAst::Cens { lo, hi } => {
                if let Some(e) = lo {
                    strip_expr(e);
                }
                if let Some(e) = hi {
                    strip_expr(e);
                }
            }
            DistModifierAst::Mi { is_missing } => strip_expr(is_missing),
            DistModifierAst::Weight(w) => strip_expr(w),
        }
    }

    fn strip_lvalue(lv: &mut LValue) {
        lv.span = SourceSpan::SYNTHETIC;
        for idx in &mut lv.indices {
            strip_expr(idx);
        }
    }

    fn strip_stmt(stmt: &mut Stmt) {
        match stmt {
            Stmt::Sample {
                target,
                ty,
                dist,
                modifiers,
                span,
            } => {
                *span = SourceSpan::SYNTHETIC;
                strip_lvalue(target);
                if let Some(t) = ty {
                    strip_type_expr(t);
                }
                strip_dist_call(dist);
                for m in modifiers {
                    strip_dist_modifier(m);
                }
            }
            Stmt::Observe {
                value,
                dist,
                modifiers,
                span,
            } => {
                *span = SourceSpan::SYNTHETIC;
                strip_expr(value);
                strip_dist_call(dist);
                for m in modifiers {
                    strip_dist_modifier(m);
                }
            }
            Stmt::Bind {
                ty, value, span, ..
            } => {
                *span = SourceSpan::SYNTHETIC;
                if let Some(t) = ty {
                    strip_type_expr(t);
                }
                strip_expr(value);
            }
            Stmt::Plate { body, span, .. } => {
                *span = SourceSpan::SYNTHETIC;
                for s in body {
                    strip_stmt(s);
                }
            }
            Stmt::Emit { value, span, .. } | Stmt::Return { value, span } => {
                *span = SourceSpan::SYNTHETIC;
                strip_expr(value);
            }
            Stmt::Potential { expr, span, .. } => {
                *span = SourceSpan::SYNTHETIC;
                strip_expr(expr);
            }
        }
    }

    fn strip_spans(mut file: SourceFile) -> SourceFile {
        file.span = SourceSpan::SYNTHETIC;
        if let Some(ModulePath { span, .. }) = &mut file.module {
            *span = SourceSpan::SYNTHETIC;
        }
        for ImportDecl { path, span, .. } in &mut file.imports {
            path.span = SourceSpan::SYNTHETIC;
            *span = SourceSpan::SYNTHETIC;
        }
        for FnDef {
            params,
            return_ty,
            body,
            span,
            ..
        } in &mut file.functions
        {
            *span = SourceSpan::SYNTHETIC;
            for p in params {
                strip_fn_param(p);
            }
            if let Some(ret) = return_ty {
                strip_type_expr(ret);
            }
            for stmt in body {
                strip_fn_stmt(stmt);
            }
        }
        for DistDef {
            params, body, span, ..
        } in &mut file.dists
        {
            *span = SourceSpan::SYNTHETIC;
            for p in params {
                strip_fn_param(p);
            }
            for stmt in body {
                strip_fn_stmt(stmt);
            }
        }
        for ModelDef {
            dims,
            params,
            body,
            span,
            ..
        } in &mut file.models
        {
            *span = SourceSpan::SYNTHETIC;
            for DimParam { span: dspan, .. } in dims {
                *dspan = SourceSpan::SYNTHETIC;
            }
            for ParamDecl {
                ty, span: pspan, ..
            } in params
            {
                *pspan = SourceSpan::SYNTHETIC;
                strip_type_expr(ty);
            }
            for stmt in body {
                strip_stmt(stmt);
            }
        }
        file
    }

    fn assert_roundtrip(src: &str) -> String {
        let ast_before = parse_file(src, FileId(0))
            .unwrap_or_else(|e| panic!("failed to parse original:\n{src}\nerror: {e}"));
        let fmt1 = format_source(src)
            .unwrap_or_else(|e| panic!("failed to format original:\n{src}\nerror: {e}"));
        let fmt2 = format_source(&fmt1)
            .unwrap_or_else(|e| panic!("failed to reformat output:\n{fmt1}\nerror: {e}"));
        assert_eq!(
            fmt1, fmt2,
            "formatter must be strictly idempotent!\n--- pass 1 ---\n{fmt1}\n--- pass 2 ---\n{fmt2}"
        );
        let ast_after = parse_file(&fmt1, FileId(0))
            .unwrap_or_else(|e| panic!("failed to parse formatted:\n{fmt1}\nerror: {e}"));
        assert_eq!(
            strip_spans(ast_before),
            strip_spans(ast_after),
            "AST mismatch (ignoring spans) after formatting!\n--- input ---\n{src}\n--- formatted ---\n{fmt1}"
        );
        for comment in scan_comments(src) {
            assert!(
                fmt1.contains(&comment.text),
                "comment `{}` was lost!\n--- input ---\n{src}\n--- formatted ---\n{fmt1}",
                comment.text
            );
        }
        fmt1
    }

    #[test]
    fn model_header_boundary_100_vs_101_columns() {
        // Construct a model header whose single-line form is exactly 100 columns.
        // "model m(" (8) + "a: real, " (9) + "<name>: real" + ") {" (3) = 20 + name.len() + 6
        let prefix = "model m(a: real, ";
        let suffix = ": real) {";
        let name_len_100 = MAX_LINE_WIDTH - prefix.len() - suffix.len();
        let name_100 = "b".repeat(name_len_100);
        let src_100 = format!("{prefix}{name_100}{suffix}\n    x ~ normal(0, 1)\n}}\n");
        let first_line_100 = src_100.lines().next().expect("line");
        assert_eq!(first_line_100.chars().count(), MAX_LINE_WIDTH);

        let fmt_100 = assert_roundtrip(&src_100);
        assert_eq!(
            fmt_100, src_100,
            "100-column model header must remain single-line"
        );

        let name_101 = "b".repeat(name_len_100 + 1);
        let src_101 = format!("{prefix}{name_101}{suffix}\n    x ~ normal(0, 1)\n}}\n");
        assert_eq!(
            src_101.lines().next().expect("line").chars().count(),
            MAX_LINE_WIDTH + 1
        );

        let fmt_101 = assert_roundtrip(&src_101);
        let expected_101 = format!(
            "model m(\n    a: real,\n    {name_101}: real,\n) {{\n    x ~ normal(0, 1)\n}}\n"
        );
        assert_eq!(
            fmt_101, expected_101,
            "101-column model header must wrap with trailing comma"
        );
    }

    #[test]
    fn model_short_three_params_stays_single_line_and_unwraps_trailing_comma() {
        let src = "model m[Obs](\n    x: real[Obs],\n    y: real[Obs],\n    z: real,\n) {\n    mu ~ normal(0, 1)\n}\n";
        let fmt = assert_roundtrip(src);
        assert_eq!(
            fmt,
            "model m[Obs](x: real[Obs], y: real[Obs], z: real) {\n    mu ~ normal(0, 1)\n}\n"
        );
    }

    #[test]
    fn model_dims_wrapping_and_params_wrapping() {
        let src = "model hierarchical_panel[School, District: nested(School, school_district_map), State: nested(District, district_state_map), seq Time = 52](y: real[Time]) {\n    mu ~ normal(0, 1)\n}\n";
        let fmt = assert_roundtrip(src);
        let expected = "\
model hierarchical_panel[
    School,
    District: nested(School, school_district_map),
    State: nested(District, district_state_map),
    seq Time = 52,
](y: real[Time]) {
    mu ~ normal(0, 1)
}
";
        assert_eq!(fmt, expected);
    }

    #[test]
    fn fn_header_boundary_100_vs_101_including_return_type() {
        // "fn f(a: real, " (14) + name + ": real) -> real[Obs, K] {" (25) = 39 + name.len()
        let prefix = "fn f(a: real, ";
        let suffix = ": real) -> real[Obs, K] {";
        let name_len = MAX_LINE_WIDTH - prefix.len() - suffix.len();

        let n100 = "p".repeat(name_len);
        let src_100 = format!("{prefix}{n100}{suffix}\n    return a\n}}\n");
        assert_eq!(
            src_100.lines().next().expect("line").chars().count(),
            MAX_LINE_WIDTH
        );
        assert_eq!(assert_roundtrip(&src_100), src_100);

        let n101 = "p".repeat(name_len + 1);
        let src_101 = format!("{prefix}{n101}{suffix}\n    return a\n}}\n");
        assert_eq!(
            src_101.lines().next().expect("line").chars().count(),
            MAX_LINE_WIDTH + 1
        );
        let expected_101 = format!(
            "fn f(\n    a: real,\n    {n101}: real,\n) -> real[Obs, K] {{\n    return a\n}}\n"
        );
        assert_eq!(assert_roundtrip(&src_101), expected_101);
    }

    #[test]
    fn dist_header_boundary_100_vs_101_including_value_binder() {
        let prefix = "dist custom_pdf(mu: real, ";
        let suffix = ": positive) |observation| {";
        let name_len = MAX_LINE_WIDTH - prefix.len() - suffix.len();

        let n100 = "s".repeat(name_len);
        let src_100 =
            format!("{prefix}{n100}{suffix}\n    return -0.5 * observation * observation\n}}\n");
        assert_eq!(
            src_100.lines().next().expect("line").chars().count(),
            MAX_LINE_WIDTH
        );
        assert_eq!(assert_roundtrip(&src_100), src_100);

        let n101 = "s".repeat(name_len + 1);
        let src_101 =
            format!("{prefix}{n101}{suffix}\n    return -0.5 * observation * observation\n}}\n");
        let expected_101 = format!(
            "dist custom_pdf(\n    mu: real,\n    {n101}: positive,\n) |observation| {{\n    return -0.5 * observation * observation\n}}\n"
        );
        assert_eq!(assert_roundtrip(&src_101), expected_101);
    }

    #[test]
    fn call_and_dist_call_wrapping_boundary_and_modifiers() {
        // Function call with dotted path & dim args crossing 100 columns
        let src_call = "\
model m[School, District, Obs](y: real[Obs]) {
    mu = hierarchy.varying_intercept_and_slope[School, District](grand_mean_intercept, grand_mean_slope, school_scale, district_scale)
    observe y[0] ~ normal(mu, 1.0)
}
";
        let fmt_call = assert_roundtrip(src_call);
        let expected_call = "\
model m[School, District, Obs](y: real[Obs]) {
    mu = hierarchy.varying_intercept_and_slope[School, District](
        grand_mean_intercept,
        grand_mean_slope,
        school_scale,
        district_scale,
    )
    observe y[0] ~ normal(mu, 1.0)
}
";
        assert_eq!(fmt_call, expected_call);

        // DistCall wrapped because trailing `| trunc(...) | weight(...)` pushes past 100 cols
        let src_dist = "\
model surv[Obs](y: real[Obs], w: real[Obs]) {
    plate i in Obs {
        observe y[i] ~ student_t(degrees_of_freedom_param, linear_predictor_term[i], observation_scale) | trunc(0.0, 10.0) | weight(w[i])
    }
}
";
        let fmt_dist = assert_roundtrip(src_dist);
        let expected_dist = "\
model surv[Obs](y: real[Obs], w: real[Obs]) {
    plate i in Obs {
        observe y[i] ~ student_t(
            degrees_of_freedom_param,
            linear_predictor_term[i],
            observation_scale,
        ) | trunc(0.0, 10.0) | weight(w[i])
    }
}
";
        assert_eq!(fmt_dist, expected_dist);
    }

    #[test]
    fn nested_calls_wrap_independently_by_remaining_width() {
        // Case 1: outer wraps, inner fits on its own line at indent 2.
        let src_outer_only = "\
model m(a: real) {
    result = outer_combine(first_long_term_name, inner_fn(alpha_param, beta_param, gamma_param), last_long_term_name)
}
";
        let expected_outer_only = "\
model m(a: real) {
    result = outer_combine(
        first_long_term_name,
        inner_fn(alpha_param, beta_param, gamma_param),
        last_long_term_name,
    )
}
";
        assert_eq!(assert_roundtrip(src_outer_only), expected_outer_only);

        // Case 2: both outer and inner exceed 100 cols -> both wrap with clean nested indentation.
        let src_both = "\
model m(a: real) {
    result = outer_combine(first_term, inner_transform(very_long_alpha_parameter_name, very_long_beta_parameter_name, very_long_gamma_parameter_name), last_term)
}
";
        let expected_both = "\
model m(a: real) {
    result = outer_combine(
        first_term,
        inner_transform(
            very_long_alpha_parameter_name,
            very_long_beta_parameter_name,
            very_long_gamma_parameter_name,
        ),
        last_term,
    )
}
";
        assert_eq!(assert_roundtrip(src_both), expected_both);
    }

    #[test]
    fn binary_and_user_ode_trailing_width_wrapping() {
        // `f(...) + 1` where `f(...)` ends at col 99 and `+ 1` pushes to 102 -> wraps `f(...)`.
        let arg = "x".repeat(40);
        let src_bin = format!("model m(a: real) {{\n    z = compute_val({arg}, {arg}) + 1\n}}\n");
        // "    z = compute_val(" (20) + 40 + 2 + 40 + 1 = 103 > 100
        let fmt_bin = assert_roundtrip(&src_bin);
        assert!(
            fmt_bin.contains(&format!(
                "    z = compute_val(\n        {arg},\n        {arg},\n    ) + 1\n"
            )),
            "expected wrapped lhs call before `+ 1`:\n{fmt_bin}"
        );

        // `ode_rk45(y0, t0, ts)` wraps its own args when they overflow 100 cols.
        let src_ode = "\
model m[seq Time, seq State = 2](initial_state_vector: real[State], initial_time_scalar: real, evaluation_time_grid: real[Time]) {
    sol = ode_rk45(initial_state_vector_long_name, initial_time_scalar_long_name, evaluation_time_grid_long_name) with |t, y| { y }
}
";
        let fmt_ode = assert_roundtrip(src_ode);
        assert!(
            fmt_ode.contains(
                "    sol = ode_rk45(\n        initial_state_vector_long_name,\n        initial_time_scalar_long_name,\n        evaluation_time_grid_long_name,\n    ) with |t, y| { y }\n"
            ),
            "expected wrapped ode_rk45 args:\n{fmt_ode}"
        );
    }

    #[test]
    fn comments_inside_and_around_wrapped_lists_are_preserved_idempotently() {
        let src = r"// File doc
fn helper( // fn open
    // leading a
    a: real, // inline a
    b: real # inline b
    // before close fn
) -> real { // fn brace
    // inside fn
    return combine(
        // first arg
        a, // a comment
        inner(
            // inner comment forces both outer and inner to wrap
            a + b,
            b,
        ), // after inner
        // trailing inside combine
    ) // after return
}

dist custom_d(
    // dist param
    mu: real,
    sigma: positive // scale
) |y| {
    return -0.5 * ((y - mu) / sigma)^2
}

model m[
    // dim comment
    Obs,
](
    // param comment
    y: real[Obs], // response
) {
    // single-line long call with trailing comment must NOT steal trailing comment into parens
    v = very_long_function_call_name(first_long_argument_name, second_long_argument_name, third_long_argument_name) // keep outside
    // inline block comments inside call
    w = pair(/* before x */ v, /* mid */ v /* after y */)
    // empty parens with comment
    e = zero_arg(
        /* empty comment */
    )
    // single-line model-like trailing comment on dist call
    z ~ normal(v, 1.0) // after normal
    observe y[0] ~ custom_d(
        // obs arg 1
        v, // mu arg
        1.0, // sigma arg
    ) // after observe
} // after model
";
        let fmt = assert_roundtrip(src);

        // Verify trailing comment on wrapped single-line call stays on the closing `)` line.
        assert!(
            fmt.contains(
                "    v = very_long_function_call_name(\n        first_long_argument_name,\n        second_long_argument_name,\n        third_long_argument_name,\n    )  // keep outside\n"
            ),
            "trailing comment must stay on closing paren:\n{fmt}"
        );

        // Verify nested comment forced both `combine` and `inner` to wrap cleanly.
        assert!(
            fmt.contains(
                "        inner(\n            // inner comment forces both outer and inner to wrap\n            a + b,\n            b,\n        ),  // after inner\n"
            ),
            "nested comment wrapping mismatch:\n{fmt}"
        );

        // Verify empty parens with comment preserved.
        assert!(
            fmt.contains("    e = zero_arg(\n        /* empty comment */\n    )\n"),
            "empty parens comment mismatch:\n{fmt}"
        );
    }

    #[test]
    fn single_line_header_does_not_steal_brace_trailing_comment() {
        let src = "model m(a_long_param: real, b_long_param: real, c_long_param: real, d_long_param: real, e_long_param: real) { // open brace\n    x ~ normal(0, 1)\n}\n";
        let fmt = assert_roundtrip(src);
        assert!(
            fmt.contains(") {  // open brace\n"),
            "brace trailing comment must stay on `) {{` line:\n{fmt}"
        );
        assert!(
            !fmt.contains("a_long_param: real,  // open brace"),
            "brace comment must not be stolen onto first param:\n{fmt}"
        );
    }

    #[test]
    fn unicode_comments_and_empty_parens_with_comments_roundtrip() {
        let src = "model empty_m(\n    // café — α + β ≤ γ\n) {\n    x ~ normal(0.0, 1.0)\n}\n";
        let fmt = assert_roundtrip(src);
        assert_eq!(fmt, src);
    }

    #[test]
    fn call_and_dist_call_exact_boundary_and_single_arg_wrap() {
        // Exact 100 vs 101 boundary on ExprKind::Call
        // "    x = f(a, " (13) + name + ")" (1) = 14 + name.len()
        let n100 = "a".repeat(MAX_LINE_WIDTH - 14);
        let src_100 = format!("model m(a: real) {{\n    x = f(a, {n100})\n}}\n");
        assert_eq!(
            src_100.lines().nth(1).expect("line").chars().count(),
            MAX_LINE_WIDTH
        );
        assert_eq!(assert_roundtrip(&src_100), src_100);

        let n101 = "a".repeat(MAX_LINE_WIDTH - 13);
        let src_101 = format!("model m(a: real) {{\n    x = f(a, {n101})\n}}\n");
        assert_eq!(
            src_101.lines().nth(1).expect("line").chars().count(),
            MAX_LINE_WIDTH + 1
        );
        assert_eq!(
            assert_roundtrip(&src_101),
            format!("model m(a: real) {{\n    x = f(\n        a,\n        {n101},\n    )\n}}\n")
        );

        // Single-argument DistCall overflowing 100 columns wraps with trailing comma
        let single_arg =
            "linear_predictor_term_a + linear_predictor_term_b + linear_predictor_term_c + offset";
        let src_single =
            format!("model m(y: int) {{\n    observe y ~ bernoulli_logit({single_arg})\n}}\n");
        assert!(src_single.lines().nth(1).expect("line").chars().count() > MAX_LINE_WIDTH);
        assert_eq!(
            assert_roundtrip(&src_single),
            format!(
                "model m(y: int) {{\n    observe y ~ bernoulli_logit(\n        {single_arg},\n    )\n}}\n"
            )
        );
    }

    #[test]
    fn multiline_block_comment_user_ode_comment_and_omitted_model_parens() {
        let src = "\
model omitted { // open omitted
    sol = ode_rk45(/* y0 */ y_init, t0, ts) with |t, y| { y }
    z = f(
        a, /* line 1
              line 2 */
        b,
    )
}
";
        let fmt = assert_roundtrip(src);
        assert!(
            fmt.contains("model omitted() {  // open omitted\n"),
            "omitted model parens + brace comment:\n{fmt}"
        );
        assert!(
            fmt.contains("    sol = ode_rk45(\n        /* y0 */\n        y_init,\n        t0,\n        ts,\n    ) with |t, y| { y }\n"),
            "user ode comment wrapping:\n{fmt}"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn deterministic_property_matrix_idempotency_and_ast_equivalence() {
        // Deterministic xorshift64 generator (zero external dev-dependencies).
        struct Rng(u64);
        impl Rng {
            fn next(&mut self) -> u64 {
                let mut x = self.0;
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                self.0 = x;
                x
            }
            fn range(&mut self, upper: usize) -> usize {
                #[allow(clippy::cast_possible_truncation)]
                ((self.next() as usize) % upper)
            }
            fn coin(&mut self, pct: usize) -> bool {
                self.range(100) < pct
            }
        }

        fn make_ident(rng: &mut Rng, prefix: &str, idx: usize) -> String {
            let extra = match rng.range(4) {
                0 => 0,
                1 => 4,
                2 => 14,
                _ => 26,
            };
            format!("{prefix}{idx}_{}", "x".repeat(extra))
        }

        fn gen_expr(rng: &mut Rng, depth: usize, with_comments: bool) -> String {
            if depth == 0 {
                return match rng.range(5) {
                    0 => {
                        let idx = rng.range(6);
                        make_ident(rng, "v", idx)
                    }
                    1 => format!("{}.5", rng.range(20)),
                    2 => format!("{}", rng.range(10)),
                    3 => format!("arr[{}]", rng.range(4)),
                    _ => "true".to_owned(),
                };
            }
            match rng.range(6) {
                0..=2 => {
                    let callee = if rng.coin(35) {
                        let m_idx = rng.range(3);
                        let f_idx = rng.range(5);
                        format!(
                            "{}.{}",
                            make_ident(rng, "m", m_idx),
                            make_ident(rng, "fn_", f_idx)
                        )
                    } else {
                        let c_idx = rng.range(5);
                        make_ident(rng, "call_", c_idx)
                    };
                    let dim_part = if rng.coin(25) { "[D0, D1]" } else { "" };
                    let arity = rng.range(5);
                    let mut parts = Vec::with_capacity(arity);
                    for j in 0..arity {
                        let e = gen_expr(rng, depth - 1, with_comments);
                        if with_comments && rng.coin(20) {
                            parts.push(format!("/* arg{j} */ {e}"));
                        } else {
                            parts.push(e);
                        }
                    }
                    let trailing = if arity > 0 && rng.coin(40) { "," } else { "" };
                    format!("{callee}{dim_part}({}{trailing})", parts.join(", "))
                }
                3 => {
                    let lhs = gen_expr(rng, depth - 1, with_comments);
                    let rhs = gen_expr(rng, depth - 1, with_comments);
                    let op = ["+", "-", "*"][rng.range(3)];
                    format!("({lhs} {op} {rhs})")
                }
                4 => {
                    let base = gen_expr(rng, depth - 1, false);
                    let idx = gen_expr(rng, depth - 1, false);
                    format!("{base}[{idx}]")
                }
                _ => {
                    let l_idx = rng.range(4);
                    make_ident(rng, "leaf_", l_idx)
                }
            }
        }

        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        for case_idx in 0..200 {
            let with_comments = case_idx % 2 == 1;
            let mut src = String::new();
            if rng.coin(50) {
                src.push_str("module prop.test_case\n\n");
            }

            // Optional `fn`
            if rng.coin(60) {
                let n_params = rng.range(6);
                let params: Vec<String> = (0..n_params)
                    .map(|i| {
                        let name = make_ident(&mut rng, "p", i);
                        if rng.coin(70) {
                            format!("{name}: real")
                        } else {
                            name
                        }
                    })
                    .collect();
                let ret = if rng.coin(50) { " -> real" } else { "" };
                let body_expr = gen_expr(&mut rng, 2, with_comments);
                let fn_c = if with_comments && rng.coin(40) {
                    " // fn open"
                } else {
                    ""
                };
                let _ = writeln!(
                    src,
                    "fn helper_{case_idx}({}){ret} {{{fn_c}\n    return {body_expr}\n}}\n",
                    params.join(", ")
                );
            }

            // Optional `dist`
            if rng.coin(50) {
                let n_params = rng.range(5);
                let params: Vec<String> = (0..n_params)
                    .map(|i| format!("{}: real", make_ident(&mut rng, "dp", i)))
                    .collect();
                let body_expr = gen_expr(&mut rng, 2, with_comments);
                let _ = writeln!(
                    src,
                    "dist custom_{case_idx}({}) |y| {{\n    return {body_expr}\n}}\n",
                    params.join(", ")
                );
            }

            // Model with dims, params, sample, bind, plate, observe
            let n_dims = rng.range(4);
            let dims_str = if n_dims > 0 {
                let dims: Vec<String> = (0..n_dims)
                    .map(|i| match rng.range(3) {
                        0 => format!("D{i}"),
                        1 => format!("seq D{i}"),
                        _ => format!("D{i} = {}", 2 + rng.range(16)),
                    })
                    .collect();
                format!("[{}]", dims.join(", "))
            } else {
                String::new()
            };

            let n_params = rng.range(7);
            let params: Vec<String> = (0..n_params)
                .map(|i| {
                    let name = make_ident(&mut rng, "arg", i);
                    let mi = if rng.coin(20) { " | mi(mask)" } else { "" };
                    format!("{name}: real{mi}")
                })
                .collect();
            let trailing_p = if n_params > 0 && rng.coin(50) {
                ","
            } else {
                ""
            };
            let _ = writeln!(
                src,
                "model m_{case_idx}{dims_str}({}{trailing_p}) {{",
                params.join(", ")
            );

            let bind_expr = gen_expr(&mut rng, 3, with_comments);
            let trail_c = if with_comments && rng.coin(50) {
                " // bind comment"
            } else {
                ""
            };
            let _ = writeln!(src, "    b = {bind_expr}{trail_c}");

            let dist_args: Vec<String> = (0..=rng.range(3))
                .map(|_| gen_expr(&mut rng, 2, with_comments))
                .collect();
            let mod_str = match rng.range(4) {
                0 => " | trunc(0.0, 10.0)",
                1 => " | cens(0.0, _) | weight(w)",
                2 => " | mi(is_miss)",
                _ => "",
            };
            let _ = writeln!(src, "    theta ~ normal({}){mod_str}", dist_args.join(", "));
            let _ = writeln!(
                src,
                "    plate i in Obs {{\n        observe y[i] ~ student_t({}){mod_str}\n    }}",
                dist_args.join(", ")
            );
            src.push_str("}\n");

            assert_roundtrip(&src);
        }
    }

    #[test]
    fn existing_repo_num_fixtures_roundtrip_cleanly() {
        let fixtures_dir =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../numenomics-passes/tests/fixtures");
        if !fixtures_dir.is_dir() {
            return;
        }
        let mut num_files = Vec::new();
        for entry in std::fs::read_dir(&fixtures_dir).expect("read fixtures dir") {
            let path = entry.expect("dir entry").path();
            if path.extension().and_then(|e| e.to_str()) == Some("num") {
                num_files.push(path);
            }
        }
        num_files.sort();
        assert!(
            !num_files.is_empty(),
            "expected at least one .num fixture in {}",
            fixtures_dir.display()
        );
        for path in num_files {
            let src = std::fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
            assert_roundtrip(&src);
        }
    }
}

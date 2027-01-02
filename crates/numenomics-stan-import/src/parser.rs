//! Recursive-descent parser for the directly supported Stan / `brms` subset.

use crate::StanImportError;
use crate::ast::{
    LoopHelper, ParsedFn, StanBaseType, StanBinOp, StanConstraint, StanDecl, StanExpr, StanFnDef,
    StanFnParam, StanIndex, StanNum, StanProgram, StanStmt, StanTrunc, StanType, StanUnOp,
};
use crate::lexer::{Token, TokenKind, lex};

/// Maximum allowed nesting depth for recursive Stan expressions, types, and blocks.
const MAX_PARSE_DEPTH: usize = 256;

pub(crate) fn parse_stan(source: &str) -> Result<StanProgram, StanImportError> {
    let tokens = lex(source)?;
    let mut parser = Parser {
        tokens,
        pos: 0,
        depth: 0,
    };
    parser.parse_program()
}

fn has_side_effect_suffix(name: &str) -> bool {
    name.ends_with("_lp") || name.ends_with("_rng")
}

fn has_unsupported_pure_suffix(name: &str) -> bool {
    has_side_effect_suffix(name) || name.ends_with("_lcdf") || name.ends_with("_lccdf")
}

fn expr_has_side_effect(expr: &StanExpr) -> bool {
    match expr {
        StanExpr::Num(_) | StanExpr::Ident(_) => false,
        StanExpr::Unary { expr, .. } | StanExpr::Paren(expr) | StanExpr::Transpose(expr) => {
            expr_has_side_effect(expr)
        }
        StanExpr::Binary { lhs, rhs, .. } => expr_has_side_effect(lhs) || expr_has_side_effect(rhs),
        StanExpr::Ternary {
            cond,
            then,
            otherwise,
        } => {
            expr_has_side_effect(cond)
                || expr_has_side_effect(then)
                || expr_has_side_effect(otherwise)
        }
        StanExpr::Call { name, args } => {
            has_side_effect_suffix(name)
                || name == "target"
                || args.iter().any(expr_has_side_effect)
        }
        StanExpr::DistCall { name, value, args } => {
            has_side_effect_suffix(name)
                || expr_has_side_effect(value)
                || args.iter().any(expr_has_side_effect)
        }
        StanExpr::Index { base, indices } => {
            expr_has_side_effect(base)
                || indices.iter().any(|idx| match idx {
                    StanIndex::At(e) => expr_has_side_effect(e),
                    StanIndex::All => false,
                    StanIndex::Range { start, end } => {
                        start.as_ref().is_some_and(expr_has_side_effect)
                            || end.as_ref().is_some_and(expr_has_side_effect)
                    }
                })
        }
        StanExpr::Literal { elements, .. } => elements.iter().any(expr_has_side_effect),
    }
}

type FnHeader = (Option<StanFnParam>, String, Vec<(String, StanFnParam)>);

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    depth: usize,
}

impl Parser {
    fn with_depth<T>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<T, StanImportError>,
    ) -> Result<T, StanImportError> {
        if self.depth >= MAX_PARSE_DEPTH {
            return Err(StanImportError::Parse {
                line: self.peek().line,
                message: format!("maximum parse nesting depth ({MAX_PARSE_DEPTH}) exceeded"),
            });
        }
        self.depth += 1;
        let res = f(self);
        self.depth -= 1;
        res
    }
    fn peek(&self) -> &Token {
        self.tokens
            .get(self.pos)
            .unwrap_or_else(|| self.tokens.last().expect("lexer always appends Eof"))
    }

    fn peek_at(&self, offset: usize) -> &Token {
        self.tokens
            .get(self.pos + offset)
            .unwrap_or_else(|| self.tokens.last().expect("lexer always appends Eof"))
    }

    fn advance(&mut self) -> Token {
        let tok = self.peek().clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn expect(&mut self, expected: &TokenKind, what: &str) -> Result<Token, StanImportError> {
        if &self.peek().kind == expected {
            Ok(self.advance())
        } else {
            let tok = self.peek();
            Err(StanImportError::Parse {
                line: tok.line,
                message: format!("expected {what}, found {:?}", tok.kind),
            })
        }
    }

    fn expect_ident(&mut self, what: &str) -> Result<(String, usize), StanImportError> {
        if let TokenKind::Ident(_) = &self.peek().kind {
            let tok = self.advance();
            if let TokenKind::Ident(s) = tok.kind {
                Ok((s, tok.line))
            } else {
                unreachable!()
            }
        } else {
            let tok = self.peek();
            Err(StanImportError::Parse {
                line: tok.line,
                message: format!("expected {what}, found {:?}", tok.kind),
            })
        }
    }

    fn match_kind(&mut self, kind: &TokenKind) -> bool {
        if &self.peek().kind == kind {
            self.advance();
            true
        } else {
            false
        }
    }

    fn is_type_start(&self) -> bool {
        matches!(
            &self.peek().kind,
            TokenKind::Ident(s)
                if matches!(
                    s.as_str(),
                    "array"
                        | "int"
                        | "real"
                        | "vector"
                        | "row_vector"
                        | "matrix"
                        | "simplex"
                        | "ordered"
                        | "positive_ordered"
                        | "sum_to_zero_vector"
                        | "unit_vector"
                        | "cholesky_factor_corr"
                        | "cov_matrix"
                        | "corr_matrix"
                        | "cholesky_factor_cov"
                )
        )
    }

    fn parse_program(&mut self) -> Result<StanProgram, StanImportError> {
        let mut program = StanProgram::default();
        let mut saw_block = false;
        while self.peek().kind != TokenKind::Eof {
            saw_block = true;
            let (kw, line) = self.expect_ident("Stan block keyword")?;
            match kw.as_str() {
                "functions" => self.parse_functions(&mut program, line)?,
                "data" => {
                    self.expect(&TokenKind::LBrace, "`{`")?;
                    while self.peek().kind != TokenKind::RBrace {
                        if self.peek().kind == TokenKind::Eof {
                            return Err(StanImportError::Parse {
                                line,
                                message: "unterminated `data` block".into(),
                            });
                        }
                        program.data.push(self.parse_decl()?);
                    }
                    self.expect(&TokenKind::RBrace, "`}`")?;
                }
                "transformed" => {
                    let (sub, sub_line) = self.expect_ident("`data` or `parameters`")?;
                    match sub.as_str() {
                        "data" => {
                            program.transformed_data.extend(self.parse_stmt_block()?);
                        }
                        "parameters" => {
                            program
                                .transformed_parameters
                                .extend(self.parse_stmt_block()?);
                        }
                        other => {
                            return Err(StanImportError::Parse {
                                line: sub_line,
                                message: format!("unexpected block `transformed {other}`"),
                            });
                        }
                    }
                }
                "parameters" => {
                    self.expect(&TokenKind::LBrace, "`{`")?;
                    while self.peek().kind != TokenKind::RBrace {
                        if self.peek().kind == TokenKind::Eof {
                            return Err(StanImportError::Parse {
                                line,
                                message: "unterminated `parameters` block".into(),
                            });
                        }
                        program.parameters.push(self.parse_decl()?);
                    }
                    self.expect(&TokenKind::RBrace, "`}`")?;
                }
                "model" => {
                    program.model.extend(self.parse_stmt_block()?);
                }
                "generated" => {
                    let (sub, sub_line) = self.expect_ident("`quantities`")?;
                    if sub != "quantities" {
                        return Err(StanImportError::Parse {
                            line: sub_line,
                            message: format!(
                                "expected `generated quantities`, found `generated {sub}`"
                            ),
                        });
                    }
                    program
                        .generated_quantities
                        .extend(self.parse_stmt_block()?);
                }
                other => {
                    return Err(StanImportError::Unsupported {
                        line,
                        construct: other.to_owned(),
                        hint: "expected a standard Stan block (`data`, `parameters`, `transformed parameters`, `model`, `generated quantities`)".into(),
                    });
                }
            }
        }
        if !saw_block {
            return Err(StanImportError::Parse {
                line: 1,
                message: "empty Stan program: expected at least one Stan block (`data`, `parameters`, `transformed parameters`, `model`, or `generated quantities`)".into(),
            });
        }
        Ok(program)
    }

    /// Parses the `functions` block, recording every function name in
    /// `program.functions` and storing pure straight-line functions (for
    /// `integrate_ode_rk45` RHS definitions and pure helpers) in
    /// `program.pure_functions`. Functions with side effects, control flow,
    /// `_lp`/`_lpdf`/`_lpmf`/`_rng` suffixes, or unsupported syntax are skipped
    /// cleanly and refused if called outside `generated quantities`.
    #[allow(clippy::too_many_lines)]
    fn parse_functions(
        &mut self,
        program: &mut StanProgram,
        line: usize,
    ) -> Result<(), StanImportError> {
        self.expect(&TokenKind::LBrace, "`{`")?;
        let mut defined_names = std::collections::BTreeSet::new();
        while self.peek().kind != TokenKind::RBrace {
            if self.peek().kind == TokenKind::Eof {
                return Err(StanImportError::Parse {
                    line,
                    message: "unterminated `functions` block".into(),
                });
            }
            if self.match_kind(&TokenKind::Semi) {
                continue;
            }
            let saved = self.pos;
            if let Some(fn_def) = self.try_parse_pure_fn() {
                let name = fn_def.name.clone();
                program.functions.insert(name.clone());
                if !defined_names.insert(name.clone()) {
                    program.overloaded_functions.insert(name.clone());
                    program.pure_functions.remove(&name);
                    program.loop_helpers.remove(&name);
                    program.parsed_functions.remove(&name);
                    continue;
                }
                if !has_unsupported_pure_suffix(&name) {
                    program.pure_functions.insert(name, fn_def);
                }
                continue;
            }
            self.pos = saved;
            if let Some((name, helper)) = self.try_loop_helper() {
                program.functions.insert(name.clone());
                if defined_names.insert(name.clone()) {
                    program.loop_helpers.insert(name, helper);
                } else {
                    program.overloaded_functions.insert(name.clone());
                    program.pure_functions.remove(&name);
                    program.loop_helpers.remove(&name);
                    program.parsed_functions.remove(&name);
                }
                continue;
            }
            self.pos = saved;
            if let Some(parsed_fn) = self.try_parse_structured_fn() {
                let name = parsed_fn.name.clone();
                program.functions.insert(name.clone());
                if !defined_names.insert(name.clone()) {
                    program.overloaded_functions.insert(name.clone());
                    program.pure_functions.remove(&name);
                    program.loop_helpers.remove(&name);
                    program.parsed_functions.remove(&name);
                    continue;
                }
                if !has_side_effect_suffix(&name) {
                    program.parsed_functions.insert(name, parsed_fn);
                }
                continue;
            }
            // Fallback: skip one function declaration or definition and record its name.
            self.pos = saved;
            let mut found_name: Option<String> = None;
            let mut paren_depth = 0usize;
            while !matches!(
                self.peek().kind,
                TokenKind::LBrace | TokenKind::Semi | TokenKind::RBrace | TokenKind::Eof
            ) {
                match &self.peek().kind {
                    TokenKind::LParen => paren_depth += 1,
                    TokenKind::RParen => paren_depth = paren_depth.saturating_sub(1),
                    TokenKind::Ident(name)
                        if paren_depth == 0
                            && name != "tuple"
                            && self.peek_at(1).kind == TokenKind::LParen
                            && found_name.is_none() =>
                    {
                        program.functions.insert(name.clone());
                        found_name = Some(name.clone());
                    }
                    _ => {}
                }
                self.advance();
            }
            match self.peek().kind {
                TokenKind::Semi => {
                    // Forward declaration, not a definition.
                    self.advance();
                }
                TokenKind::LBrace => {
                    if let Some(name) = found_name
                        && !defined_names.insert(name.clone())
                    {
                        program.overloaded_functions.insert(name.clone());
                        program.pure_functions.remove(&name);
                        program.loop_helpers.remove(&name);
                        program.parsed_functions.remove(&name);
                    }
                    self.advance();
                    let mut depth = 1usize;
                    while depth > 0 {
                        match self.advance().kind {
                            TokenKind::LBrace => depth += 1,
                            TokenKind::RBrace => depth -= 1,
                            TokenKind::Eof => {
                                return Err(StanImportError::Parse {
                                    line,
                                    message: "unterminated `functions` block".into(),
                                });
                            }
                            _ => {}
                        }
                    }
                }
                TokenKind::RBrace => break,
                _ => {
                    return Err(StanImportError::Parse {
                        line,
                        message: "unterminated `functions` block".into(),
                    });
                }
            }
        }
        self.expect(&TokenKind::RBrace, "`}`")?;
        Ok(())
    }

    fn parse_fn_param_type(&mut self) -> Option<StanFnParam> {
        if matches!(&self.peek().kind, TokenKind::Ident(s) if s == "data") {
            self.advance();
        }
        let mut array_rank = 0usize;
        if matches!(&self.peek().kind, TokenKind::Ident(s) if s == "array") {
            self.advance();
            if !self.match_kind(&TokenKind::LBracket) {
                return None;
            }
            array_rank = 1;
            while self.match_kind(&TokenKind::Comma) {
                array_rank += 1;
            }
            if !self.match_kind(&TokenKind::RBracket) {
                return None;
            }
        }
        let TokenKind::Ident(base_kw) = self.peek().kind.clone() else {
            return None;
        };
        let base = match base_kw.as_str() {
            "int" => StanBaseType::Int,
            "real" => StanBaseType::Real,
            "vector" => StanBaseType::Vector,
            "row_vector" => StanBaseType::RowVector,
            "matrix" => StanBaseType::Matrix,
            "sum_to_zero_vector" => StanBaseType::SumToZeroVector,
            "unit_vector" => StanBaseType::UnitVector,
            "cholesky_factor_corr" => StanBaseType::CholeskyFactorCorr,
            "cholesky_factor_cov" => StanBaseType::CholeskyFactorCov,
            "cov_matrix" => StanBaseType::CovMatrix,
            "corr_matrix" => StanBaseType::CorrMatrix,
            _ => return None,
        };
        self.advance();
        if self.match_kind(&TokenKind::LBracket) {
            let mut legacy_rank = 1;
            while self.match_kind(&TokenKind::Comma) {
                legacy_rank += 1;
            }
            if !self.match_kind(&TokenKind::RBracket) {
                return None;
            }
            array_rank += legacy_rank;
        }
        Some(StanFnParam { base, array_rank })
    }

    fn fn_header(&mut self) -> Option<FnHeader> {
        let ret_ty = if matches!(&self.peek().kind, TokenKind::Ident(s) if s == "void") {
            self.advance();
            None
        } else {
            Some(self.parse_fn_param_type()?)
        };
        let (name, _) = self.expect_ident("function name").ok()?;
        self.expect(&TokenKind::LParen, "`(`").ok()?;
        let mut params = Vec::new();
        if !self.match_kind(&TokenKind::RParen) {
            loop {
                let param_ty = self.parse_fn_param_type()?;
                let (pname, _) = self.expect_ident("parameter name").ok()?;
                params.push((pname, param_ty));
                if !self.match_kind(&TokenKind::Comma) {
                    break;
                }
            }
            self.expect(&TokenKind::RParen, "`)`").ok()?;
        }
        if self.peek().kind != TokenKind::LBrace {
            return None;
        }
        self.advance();
        Some((ret_ty, name, params))
    }

    fn try_loop_helper(&mut self) -> Option<(String, LoopHelper)> {
        let (ret_ty, name, params) = self.fn_header()?;
        let ret_ty = ret_ty?;
        if !matches!(
            (ret_ty.base, ret_ty.array_rank),
            (StanBaseType::Real, 0) | (StanBaseType::Int, 1)
        ) {
            return None;
        }
        let mut body = Vec::new();
        while !matches!(&self.peek().kind, TokenKind::Ident(s) if s == "return") {
            body.push(self.parse_stmt().ok()?);
        }
        self.advance();
        let result = self.parse_expr(0).ok()?;
        self.expect(&TokenKind::Semi, "`;`").ok()?;
        self.expect(&TokenKind::RBrace, "`}`").ok()?;
        Some((
            name,
            LoopHelper {
                params,
                ret_ty,
                body,
                result,
            },
        ))
    }

    fn try_parse_structured_fn(&mut self) -> Option<ParsedFn> {
        let (ret_ty, name, params) = self.fn_header()?;
        let mut seen_params = std::collections::BTreeSet::new();
        if !params.iter().all(|(p, _)| seen_params.insert(p.as_str())) {
            return None;
        }
        let mut body = Vec::new();
        while self.peek().kind != TokenKind::RBrace {
            if self.peek().kind == TokenKind::Eof {
                return None;
            }
            if self.match_kind(&TokenKind::Semi) {
                continue;
            }
            body.push(self.parse_stmt().ok()?);
        }
        self.expect(&TokenKind::RBrace, "`}`").ok()?;
        Some(ParsedFn {
            name,
            ret_ty,
            params,
            body,
        })
    }

    #[allow(clippy::too_many_lines)]
    fn try_parse_pure_fn(&mut self) -> Option<StanFnDef> {
        let fn_line = self.peek().line;
        let (ret_ty, name, params) = self.fn_header()?;
        let mut seen_params = std::collections::BTreeSet::new();
        if !params.iter().all(|(p, _)| seen_params.insert(p.as_str())) {
            return None;
        }
        let mut locals = Vec::new();
        // Track uninitialized local declarations awaiting a whole assignment `name = expr;`.
        let mut declared_uninit: std::collections::BTreeMap<String, StanFnParam> =
            std::collections::BTreeMap::new();
        // Track uninitialized fixed-size 1D vector/array local builders:
        // `vector[K] z; z[1] = e1; ...; z[K] = eK;` (flushed immediately once complete).
        let mut pending_vecs: std::collections::BTreeMap<
            String,
            (StanFnParam, bool, Vec<Option<StanExpr>>),
        > = std::collections::BTreeMap::new();
        let mut ret = None;
        while self.peek().kind != TokenKind::RBrace {
            if self.peek().kind == TokenKind::Eof {
                return None;
            }
            if self.match_kind(&TokenKind::Semi) {
                continue;
            }
            if matches!(&self.peek().kind, TokenKind::Ident(s) if s == "return") {
                if !pending_vecs.is_empty() {
                    return None;
                }
                self.advance();
                let expr = self.parse_expr(0).ok()?;
                if expr_has_side_effect(&expr) {
                    return None;
                }
                self.expect(&TokenKind::Semi, "`;`").ok()?;
                ret = Some(expr);
                // Must be the final statement in the function body.
                while self.match_kind(&TokenKind::Semi) {}
                if self.peek().kind != TokenKind::RBrace {
                    return None;
                }
                break;
            }
            // Allow straight-line `T name = expr;`, `T name;` followed by `name = expr;`,
            // `name = expr;`, and fixed-size 1D `vector[K] z;` / `array[K] real z;`
            // followed by `z[1] = ...; ...; z[K] = ...;`.
            if self.is_type_start() {
                let decl = self.parse_decl().ok()?;
                if decl.ty.is_constrained() {
                    return None;
                }
                let local_ty = StanFnParam {
                    base: decl.ty.base,
                    array_rank: decl.ty.array_dims.len(),
                };
                if let Some(init) = decl.init {
                    if expr_has_side_effect(&init) {
                        return None;
                    }
                    locals.push((decl.name, Some(local_ty), init));
                } else {
                    declared_uninit.insert(decl.name.clone(), local_ty);
                    // Uninitialized 1D fixed-size `vector[K]` or `array[K] real` may also be
                    // constructed element-by-element before being used.
                    let fixed_1d =
                        if decl.ty.base == StanBaseType::Vector && decl.ty.array_dims.is_empty() {
                            decl.ty.type_dims.first().map(|e| (e, true))
                        } else if decl.ty.base == StanBaseType::Real
                            && decl.ty.array_dims.len() == 1
                            && decl.ty.type_dims.is_empty()
                        {
                            decl.ty.array_dims.first().map(|e| (e, false))
                        } else {
                            None
                        };
                    if let Some((StanExpr::Num(StanNum::Int(k)), is_col_vec)) = fixed_1d
                        && let Ok(k_usize) = usize::try_from(*k)
                        && (1..=256).contains(&k_usize)
                    {
                        pending_vecs.insert(decl.name, (local_ty, is_col_vec, vec![None; k_usize]));
                    }
                }
            } else if let TokenKind::Ident(lhs) = self.peek().kind.clone()
                && self.peek_at(1).kind == TokenKind::Eq
            {
                self.advance();
                self.advance();
                let rhs = self.parse_expr(0).ok()?;
                if expr_has_side_effect(&rhs) {
                    return None;
                }
                self.expect(&TokenKind::Semi, "`;`").ok()?;
                if let Some((_, _, slots)) = pending_vecs.get(&lhs) {
                    if slots.iter().any(Option::is_some) {
                        return None;
                    }
                    pending_vecs.remove(&lhs);
                }
                let ty = declared_uninit.remove(&lhs);
                locals.push((lhs, ty, rhs));
            } else if let TokenKind::Ident(lhs) = self.peek().kind.clone()
                && self.peek_at(1).kind == TokenKind::LBracket
                && pending_vecs.contains_key(&lhs)
            {
                self.advance(); // ident
                self.advance(); // `[`
                let idx_expr = self.parse_expr(0).ok()?;
                self.expect(&TokenKind::RBracket, "`]`").ok()?;
                self.expect(&TokenKind::Eq, "`=`").ok()?;
                let rhs = self.parse_expr(0).ok()?;
                if expr_has_side_effect(&rhs) {
                    return None;
                }
                self.expect(&TokenKind::Semi, "`;`").ok()?;
                let StanExpr::Num(StanNum::Int(idx_1based)) = idx_expr else {
                    return None;
                };
                let idx0 = usize::try_from(idx_1based - 1).ok()?;
                let is_complete = {
                    let (_, _, slots) = pending_vecs.get_mut(&lhs)?;
                    if idx0 >= slots.len() {
                        return None;
                    }
                    slots[idx0] = Some(rhs);
                    slots.iter().all(Option::is_some)
                };
                if is_complete {
                    let (vty, is_col_vec, slots) = pending_vecs.remove(&lhs)?;
                    declared_uninit.remove(&lhs);
                    let mut elems = Vec::with_capacity(slots.len());
                    for slot in slots {
                        elems.push(slot?);
                    }
                    let lit = StanExpr::Literal {
                        elements: elems,
                        bracketed: is_col_vec,
                    };
                    let expr = if is_col_vec {
                        StanExpr::Transpose(Box::new(lit))
                    } else {
                        lit
                    };
                    locals.push((lhs, Some(vty), expr));
                }
            } else {
                return None;
            }
        }
        self.expect(&TokenKind::RBrace, "`}`").ok()?;
        Some(StanFnDef {
            name,
            ret_ty,
            params,
            locals,
            ret: ret?,
            line: fn_line,
        })
    }

    fn parse_stmt_block(&mut self) -> Result<Vec<StanStmt>, StanImportError> {
        self.with_depth(Self::parse_stmt_block_inner)
    }

    fn parse_stmt_block_inner(&mut self) -> Result<Vec<StanStmt>, StanImportError> {
        let open = self.expect(&TokenKind::LBrace, "`{`")?;
        let mut stmts = Vec::new();
        while self.peek().kind != TokenKind::RBrace {
            if self.peek().kind == TokenKind::Eof {
                return Err(StanImportError::Parse {
                    line: open.line,
                    message: "unterminated `{` block".into(),
                });
            }
            if self.peek().kind == TokenKind::LBrace {
                stmts.extend(self.parse_stmt_block()?);
            } else if !self.match_kind(&TokenKind::Semi) {
                stmts.push(self.parse_stmt()?);
            }
        }
        self.expect(&TokenKind::RBrace, "`}`")?;
        Ok(stmts)
    }

    fn parse_decl(&mut self) -> Result<StanDecl, StanImportError> {
        let line = self.peek().line;
        let mut ty = self.parse_type()?;
        let (name, _) = self.expect_ident("variable name")?;

        // Support legacy array declaration syntax: `int<lower=1, upper=School> school[Obs];`
        if self.match_kind(&TokenKind::LBracket) {
            let legacy_dims = self.parse_expr_list(&TokenKind::RBracket)?;
            ty.array_dims.extend(legacy_dims);
        }

        let init = if self.match_kind(&TokenKind::Eq) {
            Some(self.parse_expr(0)?)
        } else {
            None
        };
        self.expect(&TokenKind::Semi, "`;`")?;
        Ok(StanDecl {
            ty,
            name,
            init,
            line,
        })
    }

    fn parse_type(&mut self) -> Result<StanType, StanImportError> {
        self.with_depth(Self::parse_type_inner)
    }

    fn parse_type_inner(&mut self) -> Result<StanType, StanImportError> {
        let mut array_dims = Vec::new();
        let (mut kw, mut line) = self.expect_ident("Stan type")?;
        if kw == "array" {
            self.expect(&TokenKind::LBracket, "`[`")?;
            array_dims = self.parse_expr_list(&TokenKind::RBracket)?;
            (kw, line) = self.expect_ident("array element type")?;
        }

        let base = match kw.as_str() {
            "int" => StanBaseType::Int,
            "real" => StanBaseType::Real,
            "vector" => StanBaseType::Vector,
            "row_vector" => StanBaseType::RowVector,
            "matrix" => StanBaseType::Matrix,
            "simplex" => StanBaseType::Simplex,
            "ordered" => StanBaseType::Ordered,
            "positive_ordered" => StanBaseType::PositiveOrdered,
            "sum_to_zero_vector" => StanBaseType::SumToZeroVector,
            "unit_vector" => StanBaseType::UnitVector,
            "cholesky_factor_corr" => StanBaseType::CholeskyFactorCorr,
            "cov_matrix" => StanBaseType::CovMatrix,
            "corr_matrix" => StanBaseType::CorrMatrix,
            "cholesky_factor_cov" => StanBaseType::CholeskyFactorCov,
            other => {
                return Err(StanImportError::Unsupported {
                    line,
                    construct: other.to_owned(),
                    hint: "use supported scalar/array/vector/matrix/simplex/ordered Stan types or author the model directly in .num".into(),
                });
            }
        };

        let constraint = if self.match_kind(&TokenKind::LAngle) {
            self.parse_constraint()?
        } else {
            StanConstraint::default()
        };

        let type_dims = if self.match_kind(&TokenKind::LBracket) {
            self.parse_expr_list(&TokenKind::RBracket)?
        } else {
            Vec::new()
        };

        Ok(StanType {
            base,
            constraint,
            type_dims,
            array_dims,
        })
    }

    fn parse_constraint(&mut self) -> Result<StanConstraint, StanImportError> {
        let mut constraint = StanConstraint::default();
        loop {
            let (bound, line) = self.expect_ident("constraint name (`lower` or `upper`)")?;
            self.expect(&TokenKind::Eq, "`=`")?;
            let expr = self.parse_constraint_expr()?;
            match bound.as_str() {
                "lower" => constraint.lower = Some(expr),
                "upper" => constraint.upper = Some(expr),
                // These rescale the sampler's unconstrained space, not the density.
                "offset" => constraint.offset = Some(expr),
                "multiplier" => constraint.multiplier = Some(expr),
                other => {
                    return Err(StanImportError::Unsupported {
                        line,
                        construct: format!("constraint {other}"),
                        hint: "only `lower`, `upper`, `offset` and `multiplier` are supported by the direct Stan importer".into(),
                    });
                }
            }
            if !self.match_kind(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RAngle, "`>`")?;
        Ok(constraint)
    }

    /// Parses a bound expression inside `<lower=..., upper=...>`, stopping before `,` and `>`.
    fn parse_constraint_expr(&mut self) -> Result<StanExpr, StanImportError> {
        let mut expr = self.parse_unary_or_primary()?;
        while matches!(
            self.peek().kind,
            TokenKind::Plus | TokenKind::Minus | TokenKind::Star | TokenKind::Slash
        ) {
            let op = match self.advance().kind {
                TokenKind::Plus => StanBinOp::Add,
                TokenKind::Minus => StanBinOp::Sub,
                TokenKind::Star => StanBinOp::Mul,
                TokenKind::Slash => StanBinOp::Div,
                _ => unreachable!(),
            };
            let rhs = self.parse_unary_or_primary()?;
            expr = StanExpr::Binary {
                op,
                lhs: Box::new(expr),
                rhs: Box::new(rhs),
            };
        }
        Ok(expr)
    }

    fn parse_stmt(&mut self) -> Result<StanStmt, StanImportError> {
        self.with_depth(Self::parse_stmt_inner)
    }

    #[allow(clippy::too_many_lines)]
    fn parse_stmt_inner(&mut self) -> Result<StanStmt, StanImportError> {
        if self.is_type_start() {
            return Ok(StanStmt::Decl(self.parse_decl()?));
        }

        if let TokenKind::Ident(kw) = &self.peek().kind {
            let line = self.peek().line;
            match kw.as_str() {
                "while" => {
                    self.advance();
                    self.expect(&TokenKind::LParen, "`(`")?;
                    self.parse_expr(0)?;
                    self.expect(&TokenKind::RParen, "`)`")?;
                    return Ok(StanStmt::Unsupported {
                        construct: "while",
                        hint: "replace `while` loops with bounded `for (i in 1:N)` loops or rewrite in `.num` using `scan`/`plate`",
                        body: self.parse_body()?,
                        line,
                    });
                }
                "if" => {
                    self.advance();
                    self.expect(&TokenKind::LParen, "`(`")?;
                    let cond = self.parse_expr(0)?;
                    self.expect(&TokenKind::RParen, "`)`")?;
                    let then_body = self.parse_body()?;
                    let else_body = if matches!(&self.peek().kind, TokenKind::Ident(s) if s == "else")
                    {
                        self.advance();
                        self.parse_body()?
                    } else {
                        Vec::new()
                    };
                    return Ok(StanStmt::If {
                        cond,
                        then_body,
                        else_body,
                        line,
                    });
                }
                "reject" | "fatal_error" | "print" | "profile" => {
                    let construct = match kw.as_str() {
                        "reject" => "reject",
                        "print" => "print",
                        "profile" => "profile",
                        _ => "fatal_error",
                    };
                    while !matches!(
                        self.peek().kind,
                        TokenKind::Semi | TokenKind::LBrace | TokenKind::Eof
                    ) {
                        self.advance();
                    }
                    let body = if self.peek().kind == TokenKind::LBrace {
                        self.parse_stmt_block()?
                    } else {
                        self.expect(&TokenKind::Semi, "`;`")?;
                        Vec::new()
                    };
                    return Ok(StanStmt::Unsupported {
                        construct,
                        hint: "imperative runtime control/logging statements are not part of declarative `.num` models",
                        body,
                        line,
                    });
                }
                "for" => {
                    self.advance();
                    self.expect(&TokenKind::LParen, "`(`")?;
                    let (var, _) = self.expect_ident("loop index variable")?;
                    let (in_kw, in_line) = self.expect_ident("`in`")?;
                    if in_kw != "in" {
                        return Err(StanImportError::Parse {
                            line: in_line,
                            message: format!("expected `in`, found `{in_kw}`"),
                        });
                    }
                    let start = self.parse_expr(0)?;
                    if self.peek().kind == TokenKind::RParen {
                        return Err(StanImportError::Unsupported {
                            line,
                            construct: "foreach loop".into(),
                            hint: "write the loop as `for (i in 1:N)` and index the container"
                                .into(),
                        });
                    }
                    self.expect(&TokenKind::Colon, "`:`")?;
                    let end = self.parse_expr(0)?;
                    self.expect(&TokenKind::RParen, "`)`")?;
                    let body = self.parse_body()?;
                    return Ok(StanStmt::For {
                        var,
                        start,
                        end,
                        body,
                        line,
                    });
                }
                "target" if self.peek_at(1).kind == TokenKind::PlusEq => {
                    self.advance();
                    self.advance();
                    let expr = self.parse_expr(0)?;
                    self.expect(&TokenKind::Semi, "`;`")?;
                    return Ok(StanStmt::TargetPlusEq { expr, line });
                }
                "return" => {
                    self.advance();
                    let expr = self.parse_expr(0)?;
                    self.expect(&TokenKind::Semi, "`;`")?;
                    return Ok(StanStmt::Return { expr, line });
                }
                _ => {}
            }
        }

        let line = self.peek().line;
        let lhs = self.parse_expr(0)?;

        match self.peek().kind {
            TokenKind::Tilde => {
                self.advance();
                let (dist, _) = self.expect_ident("distribution name")?;
                self.expect(&TokenKind::LParen, "`(`")?;
                let args = self.parse_expr_list(&TokenKind::RParen)?;
                let trunc = self.parse_opt_trunc()?;
                self.expect(&TokenKind::Semi, "`;`")?;
                Ok(StanStmt::Sample {
                    target: lhs,
                    dist,
                    args,
                    trunc,
                    line,
                })
            }
            TokenKind::Eq => {
                self.advance();
                let value = self.parse_expr(0)?;
                self.expect(&TokenKind::Semi, "`;`")?;
                let (target, indices) = match lhs {
                    StanExpr::Ident(name) => (name, Vec::new()),
                    StanExpr::Index { base, indices } => {
                        if let StanExpr::Ident(name) = *base {
                            (name, indices)
                        } else {
                            return Err(StanImportError::Parse {
                                line,
                                message:
                                    "assignment target must be an identifier or indexed identifier"
                                        .into(),
                            });
                        }
                    }
                    _ => {
                        return Err(StanImportError::Parse {
                            line,
                            message: "assignment target must be an identifier".into(),
                        });
                    }
                };
                Ok(StanStmt::Assign {
                    target,
                    indices,
                    value,
                    line,
                })
            }
            TokenKind::PlusEq => {
                self.advance();
                let expr = self.parse_expr(0)?;
                self.expect(&TokenKind::Semi, "`;`")?;
                match lhs {
                    StanExpr::Ident(name) => Ok(StanStmt::VarPlusEq { name, expr, line }),
                    StanExpr::Index { base, indices } => {
                        if let StanExpr::Ident(target) = *base {
                            Ok(StanStmt::IndexPlusEq {
                                target,
                                indices,
                                value: expr,
                                line,
                            })
                        } else {
                            Err(StanImportError::Unsupported {
                                line,
                                construct: "+=".into(),
                                hint: "only `target +=`, scalar accumulator `lprior +=`, and loop-indexed `lps[k] +=` statements are supported".into(),
                            })
                        }
                    }
                    _ => Err(StanImportError::Unsupported {
                        line,
                        construct: "+=".into(),
                        hint: "only `target +=`, scalar accumulator `lprior +=`, and loop-indexed `lps[k] +=` statements are supported".into(),
                    }),
                }
            }
            TokenKind::CompoundAssign(op) => {
                self.advance();
                let rhs = self.parse_expr(0)?;
                self.expect(&TokenKind::Semi, "`;`")?;
                let bin_op = match op {
                    "-=" => StanBinOp::Sub,
                    "*=" => StanBinOp::Mul,
                    "/=" => StanBinOp::Div,
                    ".*=" => StanBinOp::ElMul,
                    "./=" => StanBinOp::ElDiv,
                    _ => unreachable!(),
                };
                let (target, indices) = match &lhs {
                    StanExpr::Ident(name) if name != "target" => (name.clone(), Vec::new()),
                    StanExpr::Index { base, indices } => {
                        if let StanExpr::Ident(name) = base.as_ref()
                            && name != "target"
                        {
                            (name.clone(), indices.clone())
                        } else {
                            return Err(StanImportError::Unsupported {
                                line,
                                construct: op.into(),
                                hint: "compound assignment target must be a variable or indexed variable".into(),
                            });
                        }
                    }
                    _ => {
                        return Err(StanImportError::Unsupported {
                            line,
                            construct: op.into(),
                            hint:
                                "compound assignment target must be a variable or indexed variable"
                                    .into(),
                        });
                    }
                };
                Ok(StanStmt::Assign {
                    target,
                    indices,
                    value: StanExpr::Binary {
                        op: bin_op,
                        lhs: Box::new(lhs),
                        rhs: Box::new(rhs),
                    },
                    line,
                })
            }
            _ => {
                let tok = self.peek();
                Err(StanImportError::Parse {
                    line: tok.line,
                    message: format!("expected `~`, `=`, or `+=`, found {:?}", tok.kind),
                })
            }
        }
    }

    /// A braced block or a single statement.
    fn parse_body(&mut self) -> Result<Vec<StanStmt>, StanImportError> {
        if self.peek().kind == TokenKind::LBrace {
            self.parse_stmt_block()
        } else {
            Ok(vec![self.parse_stmt()?])
        }
    }

    fn parse_opt_trunc(&mut self) -> Result<Option<StanTrunc>, StanImportError> {
        if !(matches!(&self.peek().kind, TokenKind::Ident(s) if s == "T")
            && self.peek_at(1).kind == TokenKind::LBracket)
        {
            return Ok(None);
        }
        self.advance(); // consume `T`
        self.advance(); // consume `[`
        let lower = if self.peek().kind == TokenKind::Comma {
            None
        } else {
            Some(self.parse_expr(0)?)
        };
        self.expect(&TokenKind::Comma, "`,`")?;
        let upper = if self.peek().kind == TokenKind::RBracket {
            None
        } else {
            Some(self.parse_expr(0)?)
        };
        self.expect(&TokenKind::RBracket, "`]`")?;
        Ok(Some(StanTrunc { lower, upper }))
    }

    fn parse_expr_list(&mut self, closing: &TokenKind) -> Result<Vec<StanExpr>, StanImportError> {
        let mut items = Vec::new();
        if &self.peek().kind == closing {
            self.advance();
            return Ok(items);
        }
        loop {
            items.push(self.parse_expr(0)?);
            if !self.match_kind(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(closing, "closing delimiter")?;
        Ok(items)
    }

    fn parse_index_list(&mut self) -> Result<Vec<StanIndex>, StanImportError> {
        let mut items = Vec::new();
        loop {
            let at_end = |kind: &TokenKind| matches!(kind, TokenKind::Comma | TokenKind::RBracket);
            if at_end(&self.peek().kind) {
                items.push(StanIndex::All);
            } else if self.match_kind(&TokenKind::Colon) {
                if at_end(&self.peek().kind) {
                    items.push(StanIndex::All);
                } else {
                    let end = self.parse_expr(0)?;
                    items.push(StanIndex::Range {
                        start: None,
                        end: Some(end),
                    });
                }
            } else {
                let expr = self.parse_expr(0)?;
                if self.match_kind(&TokenKind::Colon) {
                    let end = if at_end(&self.peek().kind) {
                        None
                    } else {
                        Some(self.parse_expr(0)?)
                    };
                    items.push(StanIndex::Range {
                        start: Some(expr),
                        end,
                    });
                } else {
                    items.push(StanIndex::At(expr));
                }
            }
            if !self.match_kind(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RBracket, "`]`")?;
        Ok(items)
    }

    fn parse_expr(&mut self, min_bp: u8) -> Result<StanExpr, StanImportError> {
        self.with_depth(|this| this.parse_expr_inner(min_bp))
    }

    fn parse_expr_inner(&mut self, min_bp: u8) -> Result<StanExpr, StanImportError> {
        let mut lhs = self.parse_unary_or_primary()?;

        while let Some((op, l_bp, r_bp)) = infix_bp(&self.peek().kind) {
            if l_bp < min_bp {
                break;
            }
            self.advance();
            let rhs = self.parse_expr(r_bp)?;
            lhs = StanExpr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }

        if min_bp == 0 && self.match_kind(&TokenKind::Question) {
            let then = self.parse_expr(0)?;
            self.expect(&TokenKind::Colon, "`:`")?;
            let otherwise = self.parse_expr(0)?;
            lhs = StanExpr::Ternary {
                cond: Box::new(lhs),
                then: Box::new(then),
                otherwise: Box::new(otherwise),
            };
        }
        Ok(lhs)
    }

    fn parse_unary_or_primary(&mut self) -> Result<StanExpr, StanImportError> {
        self.with_depth(Self::parse_unary_or_primary_inner)
    }

    fn parse_unary_or_primary_inner(&mut self) -> Result<StanExpr, StanImportError> {
        let expr = match self.peek().kind.clone() {
            TokenKind::Minus => {
                self.advance();
                StanExpr::Unary {
                    op: StanUnOp::Neg,
                    expr: Box::new(self.parse_expr(14)?),
                }
            }
            TokenKind::Bang => {
                self.advance();
                StanExpr::Unary {
                    op: StanUnOp::Not,
                    expr: Box::new(self.parse_expr(14)?),
                }
            }
            TokenKind::Int(n) => {
                self.advance();
                StanExpr::Num(StanNum::Int(n))
            }
            TokenKind::Float(v) => {
                self.advance();
                StanExpr::Num(StanNum::Float(v))
            }
            TokenKind::Ident(name) => {
                let line = self.advance().line;
                if self.match_kind(&TokenKind::LParen) {
                    self.parse_call_args(name, line)?
                } else {
                    StanExpr::Ident(name)
                }
            }
            TokenKind::LParen => {
                self.advance();
                let inner = self.parse_expr(0)?;
                self.expect(&TokenKind::RParen, "`)`")?;
                StanExpr::Paren(Box::new(inner))
            }
            TokenKind::LBracket => {
                self.advance();
                let elements = self.parse_expr_list(&TokenKind::RBracket)?;
                StanExpr::Literal {
                    elements,
                    bracketed: true,
                }
            }
            TokenKind::LBrace => {
                self.advance();
                let elements = self.parse_expr_list(&TokenKind::RBrace)?;
                StanExpr::Literal {
                    elements,
                    bracketed: false,
                }
            }
            _ => {
                let tok = self.peek();
                return Err(StanImportError::Parse {
                    line: tok.line,
                    message: format!("unexpected token {:?} in expression", tok.kind),
                });
            }
        };

        // Postfix indexing `a[i, j]` and transpose `a'`
        let mut cur = expr;
        loop {
            if self.match_kind(&TokenKind::LBracket) {
                cur = StanExpr::Index {
                    base: Box::new(cur),
                    indices: self.parse_index_list()?,
                };
            } else if self.match_kind(&TokenKind::Quote) {
                cur = StanExpr::Transpose(Box::new(cur));
            } else {
                return Ok(cur);
            }
        }
    }

    fn parse_call_args(&mut self, name: String, line: usize) -> Result<StanExpr, StanImportError> {
        if name == "target" {
            return Err(StanImportError::Unsupported {
                line,
                construct: "target()".into(),
                hint: "the accumulated log density cannot be read in `.num`".into(),
            });
        }
        if self.match_kind(&TokenKind::RParen) {
            return Ok(StanExpr::Call {
                name,
                args: Vec::new(),
            });
        }
        let first = self.parse_expr(0)?;
        if self.match_kind(&TokenKind::Bar) {
            let args = self.parse_expr_list(&TokenKind::RParen)?;
            return Ok(StanExpr::DistCall {
                name,
                value: Box::new(first),
                args,
            });
        }
        let mut args = vec![first];
        while self.match_kind(&TokenKind::Comma) {
            args.push(self.parse_expr(0)?);
        }
        self.expect(&TokenKind::RParen, "`)`")?;
        // Pre-2.22 Stan wrote `normal_lpdf(y, mu, sigma)` with a comma.
        if [
            "_lpdf", "_lupdf", "_lpmf", "_lupmf", "_lcdf", "_lccdf", "_cdf",
        ]
        .iter()
        .any(|suffix| name.ends_with(suffix))
        {
            let value = Box::new(args.remove(0));
            return Ok(StanExpr::DistCall { name, value, args });
        }
        Ok(StanExpr::Call { name, args })
    }
}

fn infix_bp(kind: &TokenKind) -> Option<(StanBinOp, u8, u8)> {
    match kind {
        TokenKind::OrOr => Some((StanBinOp::Or, 1, 2)),
        TokenKind::AndAnd => Some((StanBinOp::And, 3, 4)),
        TokenKind::EqEq => Some((StanBinOp::Eq, 5, 6)),
        TokenKind::BangEq => Some((StanBinOp::Ne, 5, 6)),
        TokenKind::LAngle => Some((StanBinOp::Lt, 7, 8)),
        TokenKind::LtEq => Some((StanBinOp::Le, 7, 8)),
        TokenKind::RAngle => Some((StanBinOp::Gt, 7, 8)),
        TokenKind::GtEq => Some((StanBinOp::Ge, 7, 8)),
        TokenKind::Plus => Some((StanBinOp::Add, 9, 10)),
        TokenKind::Minus => Some((StanBinOp::Sub, 9, 10)),
        TokenKind::Star => Some((StanBinOp::Mul, 11, 12)),
        TokenKind::DotStar => Some((StanBinOp::ElMul, 11, 12)),
        TokenKind::Slash => Some((StanBinOp::Div, 11, 12)),
        TokenKind::Percent => Some((StanBinOp::Mod, 11, 12)),
        TokenKind::IntDiv => Some((StanBinOp::IntDiv, 11, 12)),
        TokenKind::DotSlash => Some((StanBinOp::ElDiv, 11, 12)),
        TokenKind::Caret => Some((StanBinOp::Pow, 15, 14)),
        TokenKind::DotCaret => Some((StanBinOp::ElPow, 15, 14)),
        _ => None,
    }
}

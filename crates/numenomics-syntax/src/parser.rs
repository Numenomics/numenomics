//! Recursive-descent parser for `.num` with Pratt expression precedence and full spans.

use crate::ast::{
    BinOp, DimParam, DimParamKind, DistCall, DistDef, DistModifierAst, Expr, ExprKind, FnDef,
    FnParam, FnStmt, ImportDecl, LValue, ModelDef, ModulePath, ParamDecl, SourceFile, Stmt,
    SupportSpec, TypeExpr, UnOp,
};
use crate::lexer::{LexError, Token, TokenKind, lex};
use crate::lower::is_builtin_expr_fn_name;
use numenomics_model::{DistFamily, FileId, SourceSpan};
use thiserror::Error;

/// Syntax error produced during lexing or parsing.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ParseError {
    /// Lexing failure.
    #[error(transparent)]
    Lex(#[from] LexError),
    /// Grammatical syntax error with exact byte span.
    #[error("parse error at {span}: {message}")]
    Syntax {
        /// Offending token span.
        span: SourceSpan,
        /// Actionable error message.
        message: String,
    },
}

/// Maximum allowed nesting depth for recursive expressions, types, and statements.
const MAX_PARSE_DEPTH: usize = 256;

/// Parses a complete `.num` source file into a span-preserving [`SourceFile`] AST.
///
/// # Errors
/// Returns [`ParseError`] on any lexical or syntactic violation.
pub fn parse_file(source: &str, file_id: FileId) -> Result<SourceFile, ParseError> {
    let tokens = lex(source, file_id)?;
    let mut parser = Parser {
        tokens,
        pos: 0,
        depth: 0,
    };
    parser.parse_source_file()
}

/// Error for a definition that every unqualified use would ignore in favour of the built-in.
fn shadows_builtin(span: SourceSpan, keyword: &str, name: &str, what: &str) -> ParseError {
    ParseError::Syntax {
        span,
        message: format!(
            "`{keyword} {name}` has the name of a built-in {what}; choose another name, such as `my_{name}`"
        ),
    }
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    depth: usize,
}

impl Parser {
    fn with_depth<T>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<T, ParseError>,
    ) -> Result<T, ParseError> {
        if self.depth >= MAX_PARSE_DEPTH {
            return Err(ParseError::Syntax {
                span: self.peek().span,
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
            .unwrap_or_else(|| self.tokens.last().expect("EOF token"))
    }

    fn peek_at(&self, offset: usize) -> &Token {
        self.tokens
            .get(self.pos + offset)
            .unwrap_or_else(|| self.tokens.last().expect("EOF token"))
    }

    fn advance(&mut self) -> Token {
        let tok = self.peek().clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn check(&self, expected: &TokenKind) -> bool {
        std::mem::discriminant(&self.peek().kind) == std::mem::discriminant(expected)
    }

    fn eat(&mut self, expected: &TokenKind) -> Option<Token> {
        if self.check(expected) {
            Some(self.advance())
        } else {
            None
        }
    }

    fn expect(&mut self, expected: &TokenKind, label: &str) -> Result<Token, ParseError> {
        if self.check(expected) {
            Ok(self.advance())
        } else {
            let tok = self.peek();
            Err(ParseError::Syntax {
                span: tok.span,
                message: format!("expected {label}, found {:?}", tok.kind),
            })
        }
    }

    fn expect_ident(&mut self, label: &str) -> Result<(String, SourceSpan), ParseError> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Ident(s) => {
                self.advance();
                Ok((s, tok.span))
            }
            _ => Err(ParseError::Syntax {
                span: tok.span,
                message: format!("expected {label}, found {:?}", tok.kind),
            }),
        }
    }

    fn parse_source_file(&mut self) -> Result<SourceFile, ParseError> {
        let start_span = self.peek().span;
        let module = if self.eat(&TokenKind::Module).is_some() {
            Some(self.parse_module_path()?)
        } else {
            None
        };

        let mut imports = Vec::new();
        while self.check(&TokenKind::Import) {
            imports.push(self.parse_import()?);
        }

        let mut functions = Vec::new();
        let mut dists = Vec::new();
        let mut models = Vec::new();
        while !self.check(&TokenKind::Eof) {
            match self.peek().kind {
                TokenKind::Model => models.push(self.parse_model_def()?),
                TokenKind::Fn => functions.push(self.parse_fn_def()?),
                TokenKind::Dist => dists.push(self.parse_dist_def()?),
                _ => {
                    let tok = self.peek();
                    return Err(ParseError::Syntax {
                        span: tok.span,
                        message: format!("expected `model`, `fn`, or `dist`, found {:?}", tok.kind),
                    });
                }
            }
        }

        let end_span = self.peek().span;
        Ok(SourceFile {
            module,
            imports,
            functions,
            dists,
            models,
            span: start_span.merge(end_span),
        })
    }

    fn parse_fn_def(&mut self) -> Result<FnDef, ParseError> {
        let kw = self.expect(&TokenKind::Fn, "`fn`")?;
        let (name, name_span) = self.expect_ident("function name")?;
        if is_builtin_expr_fn_name(&name) {
            return Err(shadows_builtin(name_span, "fn", &name, "function"));
        }
        let params = self.parse_fn_params()?;
        let return_ty = if self.eat(&TokenKind::Arrow).is_some() {
            Some(self.parse_type_expr()?)
        } else {
            None
        };
        self.expect(&TokenKind::LBrace, "`{`")?;
        let body = self.parse_fn_body("fn")?;
        let close = self.expect(&TokenKind::RBrace, "`}`")?;
        Ok(FnDef {
            name,
            params,
            return_ty,
            body,
            span: kw.span.merge(close.span),
        })
    }

    fn parse_dist_def(&mut self) -> Result<DistDef, ParseError> {
        let kw = self.expect(&TokenKind::Dist, "`dist`")?;
        let (name, name_span) = self.expect_ident("distribution name")?;
        if name == "flat" || DistFamily::from_name(&name).is_some() {
            return Err(shadows_builtin(name_span, "dist", &name, "distribution"));
        }
        let params = self.parse_fn_params()?;
        self.expect(&TokenKind::Pipe, "`|`")?;
        let (value_var, _) = self.expect_ident("distribution value binder")?;
        self.expect(&TokenKind::Pipe, "`|`")?;
        self.expect(&TokenKind::LBrace, "`{`")?;
        let body = self.parse_fn_body("dist")?;
        let close = self.expect(&TokenKind::RBrace, "`}`")?;
        Ok(DistDef {
            name,
            params,
            value_var,
            body,
            span: kw.span.merge(close.span),
        })
    }

    fn parse_fn_params(&mut self) -> Result<Vec<FnParam>, ParseError> {
        self.expect(&TokenKind::LParen, "`(`")?;
        let mut params = Vec::new();
        while !self.check(&TokenKind::RParen) && !self.check(&TokenKind::Eof) {
            let (name, start) = self.expect_ident("parameter name")?;
            let (ty, span) = if self.eat(&TokenKind::Colon).is_some() {
                let t = self.parse_type_expr()?;
                let end = t.span;
                (Some(t), start.merge(end))
            } else {
                (None, start)
            };
            params.push(FnParam { name, ty, span });
            if self.eat(&TokenKind::Comma).is_none() {
                break;
            }
        }
        self.expect(&TokenKind::RParen, "`)`")?;
        Ok(params)
    }

    fn parse_fn_body(&mut self, kind_label: &str) -> Result<Vec<FnStmt>, ParseError> {
        let mut body = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            if self.check(&TokenKind::Observe) {
                let tok = self.peek();
                return Err(ParseError::Syntax {
                    span: tok.span,
                    message: format!(
                        "`observe` is not allowed inside a pure `{kind_label}` body; use a `model` submodel instead"
                    ),
                });
            }
            if let Some(kw) = self.eat(&TokenKind::Return) {
                let value = self.parse_expr()?;
                let span = kw.span.merge(value.span);
                body.push(FnStmt::Return { value, span });
            } else if matches!(self.peek().kind, TokenKind::Ident(_))
                && matches!(
                    self.peek_at(1).kind,
                    TokenKind::Eq | TokenKind::Colon | TokenKind::Tilde
                )
            {
                let (name, start) = self.expect_ident("local variable name")?;
                let ty = if self.eat(&TokenKind::Colon).is_some() {
                    Some(self.parse_type_expr()?)
                } else {
                    None
                };
                if self.check(&TokenKind::Tilde) {
                    let tok = self.peek();
                    return Err(ParseError::Syntax {
                        span: tok.span,
                        message: format!(
                            "stochastic sampling `~` is not allowed inside a pure `{kind_label}` body; use a `model` submodel instead"
                        ),
                    });
                }
                self.expect(&TokenKind::Eq, "`=`")?;
                let value = self.parse_expr()?;
                let span = start.merge(value.span);
                body.push(FnStmt::Bind {
                    name,
                    ty,
                    value,
                    span,
                });
            } else {
                let value = self.parse_expr()?;
                if self.check(&TokenKind::Tilde) {
                    let tok = self.peek();
                    return Err(ParseError::Syntax {
                        span: tok.span,
                        message: format!(
                            "stochastic sampling `~` is not allowed inside a pure `{kind_label}` body; use a `model` submodel instead"
                        ),
                    });
                }
                let span = value.span;
                body.push(FnStmt::Expr { value, span });
            }
            let _ = self.eat(&TokenKind::Semicolon);
        }
        Ok(body)
    }

    fn parse_module_path(&mut self) -> Result<ModulePath, ParseError> {
        let (first, mut span) = self.expect_ident("module path")?;
        let mut segments = vec![first];
        while self.eat(&TokenKind::Dot).is_some() {
            let (seg, seg_span) = self.expect_ident("module segment")?;
            span = span.merge(seg_span);
            segments.push(seg);
        }
        Ok(ModulePath { segments, span })
    }

    fn parse_import(&mut self) -> Result<ImportDecl, ParseError> {
        let kw = self.expect(&TokenKind::Import, "`import`")?;
        let path = self.parse_module_path()?;
        let mut span = kw.span.merge(path.span);
        let alias = if self.eat(&TokenKind::As).is_some() {
            let (a, aspan) = self.expect_ident("import alias")?;
            span = span.merge(aspan);
            Some(a)
        } else {
            None
        };
        Ok(ImportDecl { path, alias, span })
    }

    fn parse_model_def(&mut self) -> Result<ModelDef, ParseError> {
        let kw = self.expect(&TokenKind::Model, "`model`")?;
        let (name, _) = self.expect_ident("model name")?;

        let dims = if self.eat(&TokenKind::LBracket).is_some() {
            let mut list = Vec::new();
            while !self.check(&TokenKind::RBracket) && !self.check(&TokenKind::Eof) {
                list.push(self.parse_dim_param()?);
                if self.eat(&TokenKind::Comma).is_none() {
                    break;
                }
            }
            self.expect(&TokenKind::RBracket, "`]`")?;
            list
        } else {
            Vec::new()
        };

        let params = if self.eat(&TokenKind::LParen).is_some() {
            let mut list = Vec::new();
            while !self.check(&TokenKind::RParen) && !self.check(&TokenKind::Eof) {
                list.push(self.parse_param_decl()?);
                if self.eat(&TokenKind::Comma).is_none() {
                    break;
                }
            }
            self.expect(&TokenKind::RParen, "`)`")?;
            list
        } else {
            Vec::new()
        };

        self.expect(&TokenKind::LBrace, "`{`")?;
        let mut body = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            body.push(self.parse_stmt()?);
            let _ = self.eat(&TokenKind::Semicolon);
        }
        let close = self.expect(&TokenKind::RBrace, "`}`")?;

        Ok(ModelDef {
            name,
            dims,
            params,
            body,
            span: kw.span.merge(close.span),
        })
    }

    fn parse_dim_param(&mut self) -> Result<DimParam, ParseError> {
        let start = self.peek().span;
        // Prefix kind modifier: `set D` or `seq D`
        let prefix_kind = if self.eat(&TokenKind::Set).is_some() {
            Some(DimParamKind::Set)
        } else if self.eat(&TokenKind::Seq).is_some() {
            Some(DimParamKind::Seq)
        } else {
            None
        };

        let (name, mut span) = self.expect_ident("dimension name")?;
        span = start.merge(span);

        // Optional suffix `: set | seq | nested(Parent, map_var)`
        let kind = if self.eat(&TokenKind::Colon).is_some() {
            if let Some(t) = self.eat(&TokenKind::Set) {
                span = span.merge(t.span);
                DimParamKind::Set
            } else if let Some(t) = self.eat(&TokenKind::Seq) {
                span = span.merge(t.span);
                DimParamKind::Seq
            } else if self.eat(&TokenKind::Nested).is_some() {
                self.expect(&TokenKind::LParen, "`(`")?;
                let (parent, _) = self.expect_ident("parent dim")?;
                self.expect(&TokenKind::Comma, "`,`")?;
                let (map_var, _) = self.expect_ident("index map variable")?;
                let end = self.expect(&TokenKind::RParen, "`)`")?;
                span = span.merge(end.span);
                DimParamKind::Nested { parent, map_var }
            } else {
                let tok = self.peek();
                return Err(ParseError::Syntax {
                    span: tok.span,
                    message: format!("expected `set`, `seq`, or `nested`, found {:?}", tok.kind),
                });
            }
        } else {
            prefix_kind.unwrap_or(DimParamKind::Set)
        };

        // Optional static size `= 8`
        let static_size = if self.eat(&TokenKind::Eq).is_some() {
            let tok = self.advance();
            match tok.kind {
                TokenKind::Int(n) if n > 0 => {
                    span = span.merge(tok.span);
                    #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
                    Some(n as usize)
                }
                _ => {
                    return Err(ParseError::Syntax {
                        span: tok.span,
                        message: "expected positive integer static dimension size".into(),
                    });
                }
            }
        } else {
            None
        };

        Ok(DimParam {
            name,
            kind,
            static_size,
            span,
        })
    }

    fn parse_param_decl(&mut self) -> Result<ParamDecl, ParseError> {
        let (name, start) = self.expect_ident("parameter name")?;
        self.expect(&TokenKind::Colon, "`:`")?;
        let ty = self.parse_type_expr()?;
        let mut span = start.merge(ty.span);
        let missing_mask = if self.eat(&TokenKind::Pipe).is_some() {
            let (mod_name, mod_span) = self.expect_ident("parameter modifier (`mi`)")?;
            if mod_name != "mi" {
                return Err(ParseError::Syntax {
                    span: mod_span,
                    message: format!("unknown parameter modifier `{mod_name}`; expected `mi`"),
                });
            }
            self.expect(&TokenKind::LParen, "`(`")?;
            let (mask, _) = self.expect_ident("missingness indicator parameter name")?;
            let close = self.expect(&TokenKind::RParen, "`)`")?;
            span = span.merge(close.span);
            Some(mask)
        } else {
            None
        };
        Ok(ParamDecl {
            name,
            ty,
            missing_mask,
            span,
        })
    }

    fn parse_type_expr(&mut self) -> Result<TypeExpr, ParseError> {
        self.with_depth(Self::parse_type_expr_inner)
    }

    fn parse_type_expr_inner(&mut self) -> Result<TypeExpr, ParseError> {
        let (head, mut span) = self.expect_ident("type or support name")?;
        let support = match head.as_str() {
            "real" => SupportSpec::Real,
            "positive" => SupportSpec::Positive,
            "unit" => SupportSpec::Unit,
            "int" => SupportSpec::Int,
            "bool" => SupportSpec::Bool,
            "lower" => {
                self.expect(&TokenKind::LParen, "`(`")?;
                let e = self.parse_expr()?;
                let end = self.expect(&TokenKind::RParen, "`)`")?;
                span = span.merge(end.span);
                SupportSpec::Lower(Box::new(e))
            }
            "upper" => {
                self.expect(&TokenKind::LParen, "`(`")?;
                let e = self.parse_expr()?;
                let end = self.expect(&TokenKind::RParen, "`)`")?;
                span = span.merge(end.span);
                SupportSpec::Upper(Box::new(e))
            }
            "interval" => {
                self.expect(&TokenKind::LParen, "`(`")?;
                let lo = self.parse_expr()?;
                self.expect(&TokenKind::Comma, "`,`")?;
                let hi = self.parse_expr()?;
                let end = self.expect(&TokenKind::RParen, "`)`")?;
                span = span.merge(end.span);
                SupportSpec::Interval(Box::new(lo), Box::new(hi))
            }
            "chol_cov" => {
                self.expect(&TokenKind::LBracket, "`[`")?;
                let (rows, _) = self.expect_ident("dimension name")?;
                let cols = if self.eat(&TokenKind::Comma).is_some() {
                    let (c, _) = self.expect_ident("dimension name")?;
                    c
                } else {
                    rows.clone()
                };
                let end = self.expect(&TokenKind::RBracket, "`]`")?;
                span = span.merge(end.span);
                SupportSpec::CholCov(rows, cols)
            }
            "ordered" | "positive_ordered" | "simplex" | "zero_sum" | "chol_corr" | "spd"
            | "unit_vector" | "finite" | "index" => {
                self.expect(&TokenKind::LBracket, "`[`")?;
                let (dim, _) = self.expect_ident("dimension name")?;
                let end = self.expect(&TokenKind::RBracket, "`]`")?;
                span = span.merge(end.span);
                match head.as_str() {
                    "ordered" => SupportSpec::Ordered(dim),
                    "positive_ordered" => SupportSpec::PositiveOrdered(dim),
                    "simplex" => SupportSpec::Simplex(dim),
                    "zero_sum" => SupportSpec::ZeroSum(dim),
                    "chol_corr" => SupportSpec::CholCorr(dim),
                    "spd" => SupportSpec::Spd(dim),
                    "unit_vector" => SupportSpec::UnitVector(dim),
                    "finite" => SupportSpec::Finite(dim),
                    _ => SupportSpec::Index(dim),
                }
            }
            other => {
                return Err(ParseError::Syntax {
                    span,
                    message: format!("unknown type/support specifier `{other}`"),
                });
            }
        };

        let mut dims = Vec::new();
        if self.eat(&TokenKind::LBracket).is_some() {
            while !self.check(&TokenKind::RBracket) && !self.check(&TokenKind::Eof) {
                let (d, _) = self.expect_ident("dimension name")?;
                dims.push(d);
                if self.eat(&TokenKind::Comma).is_none() {
                    break;
                }
            }
            let end = self.expect(&TokenKind::RBracket, "`]`")?;
            span = span.merge(end.span);
        }

        Ok(TypeExpr {
            support,
            dims,
            span,
        })
    }

    fn parse_stmt(&mut self) -> Result<Stmt, ParseError> {
        self.with_depth(|this| match this.peek().kind {
            TokenKind::Plate => this.parse_plate_stmt(),
            TokenKind::Observe => this.parse_observe_stmt(),
            TokenKind::Emit => this.parse_emit_stmt(),
            TokenKind::Return => this.parse_return_stmt(),
            TokenKind::Potential => this.parse_potential_stmt(),
            TokenKind::Ident(ref s)
                if s == "let" && matches!(this.peek_at(1).kind, TokenKind::Ident(_)) =>
            {
                this.parse_local_bind_stmt()
            }
            TokenKind::Ident(_) => this.parse_sample_or_bind_stmt(),
            _ => {
                let tok = this.peek();
                Err(ParseError::Syntax {
                    span: tok.span,
                    message: format!("unexpected token {:?} at start of statement", tok.kind),
                })
            }
        })
    }

    fn parse_plate_stmt(&mut self) -> Result<Stmt, ParseError> {
        let kw = self.expect(&TokenKind::Plate, "`plate`")?;
        let (var, _) = self.expect_ident("plate loop variable")?;
        self.expect(&TokenKind::In, "`in`")?;
        let (dim, _) = self.expect_ident("plate dimension")?;
        self.expect(&TokenKind::LBrace, "`{`")?;
        let mut body = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            body.push(self.parse_stmt()?);
            let _ = self.eat(&TokenKind::Semicolon);
        }
        let close = self.expect(&TokenKind::RBrace, "`}`")?;
        Ok(Stmt::Plate {
            var,
            dim,
            body,
            span: kw.span.merge(close.span),
        })
    }

    fn parse_observe_stmt(&mut self) -> Result<Stmt, ParseError> {
        let kw = self.expect(&TokenKind::Observe, "`observe`")?;
        let value = self.parse_expr()?;
        self.expect(&TokenKind::Tilde, "`~`")?;
        let dist = self.parse_dist_call()?;
        let (modifiers, mod_end) = self.parse_dist_modifiers()?;
        let span = kw.span.merge(mod_end.unwrap_or(dist.span));
        Ok(Stmt::Observe {
            value,
            dist,
            modifiers,
            span,
        })
    }

    fn parse_dist_modifiers(
        &mut self,
    ) -> Result<(Vec<DistModifierAst>, Option<SourceSpan>), ParseError> {
        let mut modifiers = Vec::new();
        let mut last_end = None;
        while self.eat(&TokenKind::Pipe).is_some() {
            let (name, name_span) =
                self.expect_ident("distribution modifier (`trunc`, `cens`, `mi`, or `weight`)")?;
            self.expect(&TokenKind::LParen, "`(`")?;
            let (modifier, close_span) = match name.as_str() {
                "trunc" => {
                    let lo = self.parse_opt_bound()?;
                    self.expect(&TokenKind::Comma, "`,`")?;
                    let hi = self.parse_opt_bound()?;
                    let close = self.expect(&TokenKind::RParen, "`)`")?;
                    (DistModifierAst::Trunc { lo, hi }, close.span)
                }
                "cens" => {
                    let lo = self.parse_opt_bound()?;
                    self.expect(&TokenKind::Comma, "`,`")?;
                    let hi = self.parse_opt_bound()?;
                    let close = self.expect(&TokenKind::RParen, "`)`")?;
                    (DistModifierAst::Cens { lo, hi }, close.span)
                }
                "mi" => {
                    let is_missing = Box::new(self.parse_expr()?);
                    let close = self.expect(&TokenKind::RParen, "`)`")?;
                    (DistModifierAst::Mi { is_missing }, close.span)
                }
                "weight" => {
                    let w = Box::new(self.parse_expr()?);
                    let close = self.expect(&TokenKind::RParen, "`)`")?;
                    (DistModifierAst::Weight(w), close.span)
                }
                other => {
                    return Err(ParseError::Syntax {
                        span: name_span,
                        message: format!(
                            "unknown distribution modifier `{other}`; expected `trunc`, `cens`, `mi`, or `weight`"
                        ),
                    });
                }
            };
            modifiers.push(modifier);
            last_end = Some(close_span);
        }
        Ok((modifiers, last_end))
    }

    fn parse_opt_bound(&mut self) -> Result<Option<Box<Expr>>, ParseError> {
        if matches!(&self.peek().kind, TokenKind::Ident(s) if s == "_") {
            self.advance();
            Ok(None)
        } else {
            Ok(Some(Box::new(self.parse_expr()?)))
        }
    }

    fn parse_emit_stmt(&mut self) -> Result<Stmt, ParseError> {
        let kw = self.expect(&TokenKind::Emit, "`emit`")?;
        let (name, _) = self.expect_ident("emitted variable name")?;
        self.expect(&TokenKind::Eq, "`=`")?;
        let value = self.parse_expr()?;
        let span = kw.span.merge(value.span);
        Ok(Stmt::Emit { name, value, span })
    }

    fn parse_return_stmt(&mut self) -> Result<Stmt, ParseError> {
        let kw = self.expect(&TokenKind::Return, "`return`")?;
        let value = self.parse_expr()?;
        let span = kw.span.merge(value.span);
        Ok(Stmt::Return { value, span })
    }

    fn parse_potential_stmt(&mut self) -> Result<Stmt, ParseError> {
        let kw = self.expect(&TokenKind::Potential, "`potential`")?;
        let mut scope = Vec::new();
        if self.eat(&TokenKind::LParen).is_some() {
            while !self.check(&TokenKind::RParen) && !self.check(&TokenKind::Eof) {
                let (v, _) = self.expect_ident("scope variable")?;
                scope.push(v);
                if self.eat(&TokenKind::Comma).is_none() {
                    break;
                }
            }
            self.expect(&TokenKind::RParen, "`)`")?;
        }
        self.expect(&TokenKind::PlusEq, "`+=`")?;
        let expr = self.parse_expr()?;
        let span = kw.span.merge(expr.span);
        Ok(Stmt::Potential { scope, expr, span })
    }

    fn parse_local_bind_stmt(&mut self) -> Result<Stmt, ParseError> {
        let (_, kw_span) = self.expect_ident("`let`")?;
        let (name, _) = self.expect_ident("local variable name")?;
        let ty = if self.eat(&TokenKind::Colon).is_some() {
            Some(self.parse_type_expr()?)
        } else {
            None
        };
        self.expect(&TokenKind::Eq, "`=`")?;
        let value = self.parse_expr()?;
        let span = kw_span.merge(value.span);
        Ok(Stmt::Bind {
            name,
            ty,
            value,
            is_local: true,
            span,
        })
    }

    fn parse_sample_or_bind_stmt(&mut self) -> Result<Stmt, ParseError> {
        let (name, start) = self.expect_ident("variable name")?;
        let mut indices = Vec::new();
        let mut lval_span = start;
        if self.eat(&TokenKind::LBracket).is_some() {
            while !self.check(&TokenKind::RBracket) && !self.check(&TokenKind::Eof) {
                indices.push(self.parse_expr()?);
                if self.eat(&TokenKind::Comma).is_none() {
                    break;
                }
            }
            let close = self.expect(&TokenKind::RBracket, "`]`")?;
            lval_span = lval_span.merge(close.span);
        }

        let ty = if self.eat(&TokenKind::Colon).is_some() {
            Some(self.parse_type_expr()?)
        } else {
            None
        };

        if self.eat(&TokenKind::Tilde).is_some() {
            let dist = self.parse_dist_call()?;
            let (modifiers, mod_end) = self.parse_dist_modifiers()?;
            let span = start.merge(mod_end.unwrap_or(dist.span));
            Ok(Stmt::Sample {
                target: LValue {
                    name,
                    indices,
                    span: lval_span,
                },
                ty,
                dist,
                modifiers,
                span,
            })
        } else if self.eat(&TokenKind::Eq).is_some() {
            if !indices.is_empty() {
                return Err(ParseError::Syntax {
                    span: lval_span,
                    message: "indexed deterministic assignment is not supported; use `plate` or tensor expressions".into(),
                });
            }
            let value = self.parse_expr()?;
            let span = start.merge(value.span);
            Ok(Stmt::Bind {
                name,
                ty,
                value,
                is_local: false,
                span,
            })
        } else {
            let tok = self.peek();
            Err(ParseError::Syntax {
                span: tok.span,
                message: format!("expected `~` or `=` after `{name}`, found {:?}", tok.kind),
            })
        }
    }

    fn parse_dist_call(&mut self) -> Result<DistCall, ParseError> {
        let (first, start) = self.expect_ident("distribution name")?;
        let mut segments = vec![first];
        while self.eat(&TokenKind::Dot).is_some() {
            let (seg, _) = self.expect_ident("distribution path segment")?;
            segments.push(seg);
        }
        let name = segments.join(".");
        self.expect(&TokenKind::LParen, "`(`")?;
        let mut args = Vec::new();
        while !self.check(&TokenKind::RParen) && !self.check(&TokenKind::Eof) {
            args.push(self.parse_expr()?);
            if self.eat(&TokenKind::Comma).is_none() {
                break;
            }
        }
        let close = self.expect(&TokenKind::RParen, "`)`")?;
        Ok(DistCall {
            name,
            args,
            span: start.merge(close.span),
        })
    }

    fn parse_expr(&mut self) -> Result<Expr, ParseError> {
        self.parse_bp(0)
    }

    fn parse_bp(&mut self, min_bp: u8) -> Result<Expr, ParseError> {
        self.with_depth(|this| this.parse_bp_inner(min_bp))
    }

    fn parse_bp_inner(&mut self, min_bp: u8) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_prefix()?;

        loop {
            // Postfix indexing: `expr[idx, ...]`
            if self.check(&TokenKind::LBracket) {
                self.advance();
                let mut indices = Vec::new();
                while !self.check(&TokenKind::RBracket) && !self.check(&TokenKind::Eof) {
                    indices.push(self.parse_expr()?);
                    if self.eat(&TokenKind::Comma).is_none() {
                        break;
                    }
                }
                let close = self.expect(&TokenKind::RBracket, "`]`")?;
                let span = lhs.span.merge(close.span);
                lhs = Expr {
                    kind: ExprKind::Index {
                        base: Box::new(lhs),
                        indices,
                    },
                    span,
                };
                continue;
            }

            let Some((op, l_bp, r_bp)) = infix_binding_power(&self.peek().kind) else {
                break;
            };
            if l_bp < min_bp {
                break;
            }
            self.advance();
            let rhs = self.parse_bp(r_bp)?;
            let span = lhs.span.merge(rhs.span);
            lhs = Expr {
                kind: ExprKind::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span,
            };
        }

        Ok(lhs)
    }

    fn parse_prefix(&mut self) -> Result<Expr, ParseError> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Minus => {
                self.advance();
                let inner = self.parse_bp(13)?;
                let span = tok.span.merge(inner.span);
                Ok(Expr {
                    kind: ExprKind::Unary {
                        op: UnOp::Neg,
                        expr: Box::new(inner),
                    },
                    span,
                })
            }
            TokenKind::Bang => {
                self.advance();
                let inner = self.parse_bp(13)?;
                let span = tok.span.merge(inner.span);
                Ok(Expr {
                    kind: ExprKind::Unary {
                        op: UnOp::Not,
                        expr: Box::new(inner),
                    },
                    span,
                })
            }
            TokenKind::Float(v) => {
                self.advance();
                Ok(Expr {
                    kind: ExprKind::Float(v),
                    span: tok.span,
                })
            }
            TokenKind::Int(v) => {
                self.advance();
                Ok(Expr {
                    kind: ExprKind::Int(v),
                    span: tok.span,
                })
            }
            TokenKind::True => {
                self.advance();
                Ok(Expr {
                    kind: ExprKind::Bool(true),
                    span: tok.span,
                })
            }
            TokenKind::False => {
                self.advance();
                Ok(Expr {
                    kind: ExprKind::Bool(false),
                    span: tok.span,
                })
            }
            TokenKind::LParen => {
                self.advance();
                let inner = self.parse_expr()?;
                let close = self.expect(&TokenKind::RParen, "`)`")?;
                Ok(Expr {
                    kind: ExprKind::Paren(Box::new(inner)),
                    span: tok.span.merge(close.span),
                })
            }
            TokenKind::Scan | TokenKind::ScanAll => self.parse_scan_expr(),
            TokenKind::Ident(_) => self.parse_ident_or_call(),
            _ => Err(ParseError::Syntax {
                span: tok.span,
                message: format!("unexpected token {:?} in expression", tok.kind),
            }),
        }
    }

    fn parse_scan_expr(&mut self) -> Result<Expr, ParseError> {
        let kw = self.advance();
        let collect_all = matches!(kw.kind, TokenKind::ScanAll);
        let (var, _) = self.expect_ident("scan step variable")?;
        self.expect(&TokenKind::In, "`in`")?;
        let (seq_dim, _) = self.expect_ident("sequence dimension")?;
        self.expect(&TokenKind::Init, "`init`")?;
        let init = self.parse_expr()?;
        self.expect(&TokenKind::With, "`with`")?;
        self.expect(&TokenKind::Pipe, "`|`")?;
        let (carry, _) = self.expect_ident("carry variable")?;
        self.expect(&TokenKind::Pipe, "`|`")?;
        self.expect(&TokenKind::LBrace, "`{`")?;
        let body = self.parse_expr()?;
        let close = self.expect(&TokenKind::RBrace, "`}`")?;
        Ok(Expr {
            kind: ExprKind::Scan {
                var,
                seq_dim,
                init: Box::new(init),
                carry,
                body: Box::new(body),
                collect_all,
            },
            span: kw.span.merge(close.span),
        })
    }

    #[allow(clippy::too_many_lines)]
    fn parse_ident_or_call(&mut self) -> Result<Expr, ParseError> {
        let (first, mut span) = self.expect_ident("identifier")?;
        let mut path = vec![first];
        while self.eat(&TokenKind::Dot).is_some() {
            let (seg, seg_span) = self.expect_ident("path segment")?;
            span = span.merge(seg_span);
            path.push(seg);
        }

        // Lookahead for submodel call with dim arguments: `foo[D1, D2](...)`
        if self.check(&TokenKind::LBracket) && self.looks_like_dim_call_args() {
            self.advance(); // `[`
            let mut dim_args = Vec::new();
            while !self.check(&TokenKind::RBracket) && !self.check(&TokenKind::Eof) {
                let (d, _) = self.expect_ident("dimension argument")?;
                dim_args.push(d);
                if self.eat(&TokenKind::Comma).is_none() {
                    break;
                }
            }
            self.expect(&TokenKind::RBracket, "`]`")?;
            self.expect(&TokenKind::LParen, "`(`")?;
            let mut args = Vec::new();
            while !self.check(&TokenKind::RParen) && !self.check(&TokenKind::Eof) {
                args.push(self.parse_expr()?);
                if self.eat(&TokenKind::Comma).is_none() {
                    break;
                }
            }
            let close = self.expect(&TokenKind::RParen, "`)`")?;
            return Ok(Expr {
                kind: ExprKind::Call {
                    callee: path,
                    dim_args,
                    args,
                },
                span: span.merge(close.span),
            });
        }

        // Standard function/submodel call: `foo(a, b)` or user-defined ODE `ode_rk45(y0, t0, ts) with |t, y| { ... }`
        if self.eat(&TokenKind::LParen).is_some() {
            let mut args = Vec::new();
            while !self.check(&TokenKind::RParen) && !self.check(&TokenKind::Eof) {
                args.push(self.parse_expr()?);
                if self.eat(&TokenKind::Comma).is_none() {
                    break;
                }
            }
            let close = self.expect(&TokenKind::RParen, "`)`")?;
            if path.len() == 1
                && matches!(
                    path[0].as_str(),
                    "ode_rk45" | "ode_rk45_tol" | "ode_bdf" | "ode_bdf_tol"
                )
                && self.eat(&TokenKind::With).is_some()
            {
                let requires_tol = path[0].ends_with("_tol");
                let valid_arity = if requires_tol {
                    args.len() == 6
                } else {
                    args.len() == 3 || args.len() == 6
                };
                if !valid_arity {
                    return Err(ParseError::Syntax {
                        span: span.merge(close.span),
                        message: if requires_tol {
                            format!(
                                "`{}` with RHS closure expects 6 arguments (y0, t0, ts, rtol, atol, max_steps), got {}",
                                path[0],
                                args.len()
                            )
                        } else {
                            format!(
                                "`{}` with RHS closure expects 3 or 6 arguments (y0, t0, ts[, rtol, atol, max_steps]), got {}",
                                path[0],
                                args.len()
                            )
                        },
                    });
                }
                self.expect(&TokenKind::Pipe, "`|`")?;
                let (time_var, _) = self.expect_ident("ODE time variable")?;
                self.expect(&TokenKind::Comma, "`,`")?;
                let (state_var, _) = self.expect_ident("ODE state variable")?;
                self.expect(&TokenKind::Pipe, "`|`")?;
                self.expect(&TokenKind::LBrace, "`{`")?;
                let rhs = self.parse_expr()?;
                let end = self.expect(&TokenKind::RBrace, "`}`")?;
                let has_tols = args.len() == 6;
                let mut iter = args.into_iter();
                let y0 = Box::new(iter.next().expect("checked len >= 3"));
                let t0 = Box::new(iter.next().expect("checked len >= 3"));
                let ts = Box::new(iter.next().expect("checked len >= 3"));
                let tols = if has_tols {
                    Some([
                        Box::new(iter.next().expect("checked len 6")),
                        Box::new(iter.next().expect("checked len 6")),
                        Box::new(iter.next().expect("checked len 6")),
                    ])
                } else {
                    None
                };
                return Ok(Expr {
                    kind: ExprKind::UserOde {
                        stiff: path[0].starts_with("ode_bdf"),
                        y0,
                        t0,
                        ts,
                        tols,
                        time_var,
                        state_var,
                        rhs: Box::new(rhs),
                    },
                    span: span.merge(end.span),
                });
            }
            if path.len() == 1
                && matches!(path[0].as_str(), "algebra_solver" | "algebra_solver_newton")
                && self.eat(&TokenKind::With).is_some()
            {
                if args.len() != 1 && args.len() != 4 {
                    return Err(ParseError::Syntax {
                        span: span.merge(close.span),
                        message: format!(
                            "`{}` with residual closure expects 1 or 4 arguments (y_guess[, rel_tol, f_tol, max_steps]), got {}",
                            path[0],
                            args.len()
                        ),
                    });
                }
                self.expect(&TokenKind::Pipe, "`|`")?;
                let (state_var, _) = self.expect_ident("algebraic unknown variable")?;
                self.expect(&TokenKind::Pipe, "`|`")?;
                self.expect(&TokenKind::LBrace, "`{`")?;
                let residual = self.parse_expr()?;
                let end = self.expect(&TokenKind::RBrace, "`}`")?;
                let has_tols = args.len() == 4;
                let mut iter = args.into_iter();
                let y_guess = Box::new(iter.next().expect("checked len >= 1"));
                let tols = if has_tols {
                    Some([
                        Box::new(iter.next().expect("checked len 4")),
                        Box::new(iter.next().expect("checked len 4")),
                        Box::new(iter.next().expect("checked len 4")),
                    ])
                } else {
                    None
                };
                return Ok(Expr {
                    kind: ExprKind::UserAlgebra {
                        y_guess,
                        tols,
                        state_var,
                        residual: Box::new(residual),
                    },
                    span: span.merge(end.span),
                });
            }
            return Ok(Expr {
                kind: ExprKind::Call {
                    callee: path,
                    dim_args: Vec::new(),
                    args,
                },
                span: span.merge(close.span),
            });
        }

        let kind = if path.len() == 1 {
            ExprKind::Ident(path.pop().expect("single element"))
        } else {
            ExprKind::Path(path)
        };
        Ok(Expr { kind, span })
    }

    /// Disambiguates `submodel[Dim1, Dim2](args)` from `array[idx]` by checking
    /// whether the matching `]` is immediately followed by `(`.
    fn looks_like_dim_call_args(&self) -> bool {
        let mut offset = 1usize; // skip `[`
        let mut depth = 1usize;
        while depth > 0 {
            match self.peek_at(offset).kind {
                TokenKind::LBracket => depth += 1,
                TokenKind::RBracket => depth -= 1,
                TokenKind::Eof => return false,
                _ => {}
            }
            offset += 1;
        }
        matches!(self.peek_at(offset).kind, TokenKind::LParen)
    }
}

const fn infix_binding_power(kind: &TokenKind) -> Option<(BinOp, u8, u8)> {
    match kind {
        TokenKind::OrOr => Some((BinOp::Or, 1, 2)),
        TokenKind::AndAnd => Some((BinOp::And, 3, 4)),
        TokenKind::EqEq => Some((BinOp::Eq, 5, 6)),
        TokenKind::BangEq => Some((BinOp::Ne, 5, 6)),
        TokenKind::Lt => Some((BinOp::Lt, 5, 6)),
        TokenKind::LtEq => Some((BinOp::Le, 5, 6)),
        TokenKind::Gt => Some((BinOp::Gt, 5, 6)),
        TokenKind::GtEq => Some((BinOp::Ge, 5, 6)),
        TokenKind::Plus => Some((BinOp::Add, 7, 8)),
        TokenKind::Minus => Some((BinOp::Sub, 7, 8)),
        TokenKind::Star => Some((BinOp::Mul, 9, 10)),
        TokenKind::Slash => Some((BinOp::Div, 9, 10)),
        TokenKind::At => Some((BinOp::MatMul, 11, 12)),
        // Right-associative exponentiation
        TokenKind::Caret => Some((BinOp::Pow, 15, 14)),
        _ => None,
    }
}

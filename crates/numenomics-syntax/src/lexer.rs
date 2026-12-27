//! Lexer for the standalone `.num` modeling language with exact byte spans.

use numenomics_model::{FileId, SourceSpan};
use thiserror::Error;

/// Lexer error with exact byte span.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("lex error at {span}: {message}")]
pub struct LexError {
    /// Span where lexing failed.
    pub span: SourceSpan,
    /// Diagnostic message.
    pub message: String,
}

/// Token kinds in `.num` source code.
#[derive(Debug, Clone, PartialEq)]
pub enum TokenKind {
    // Keywords
    Module,
    Import,
    As,
    Model,
    Fn,
    Dist,
    Plate,
    In,
    Observe,
    Emit,
    Return,
    Scan,
    ScanAll,
    Init,
    With,
    Potential,
    Set,
    Seq,
    Nested,
    True,
    False,

    // Identifiers and literals
    Ident(String),
    Int(i64),
    Float(f64),

    // Punctuation & delimiters
    LParen,
    RParen,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
    Comma,
    Colon,
    Dot,
    Pipe,
    Semicolon,

    // Operators
    Arrow,
    Tilde,
    Eq,
    PlusEq,
    At,
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    EqEq,
    BangEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
    AndAnd,
    OrOr,
    Bang,

    // End of file
    Eof,
}

/// Single lexed token paired with its byte-offset [`SourceSpan`].
#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    /// Token variant.
    pub kind: TokenKind,
    /// Byte span in the source file.
    pub span: SourceSpan,
}

/// A source comment extracted alongside lexing for comment-preserving formatting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Comment {
    /// Raw comment text (including `//`, `#`, or `/* ... */` delimiters).
    pub text: String,
    /// 0-based starting line index in the source text.
    pub line: usize,
    /// Byte offset of the first character of the comment.
    pub start: usize,
    /// Byte offset immediately past the end of the comment.
    pub end: usize,
    /// `true` if non-whitespace code precedes this comment on the same line.
    pub is_trailing_on_code_line: bool,
}

/// Scans all `//`, `#`, and `/* ... */` comments in `source` without altering
/// the parser token stream.
#[must_use]
pub fn scan_comments(source: &str) -> Vec<Comment> {
    let bytes = source.as_bytes();
    let len = bytes.len();
    let mut pos = 0usize;
    let mut line = 0usize;
    let mut seen_code_on_line = false;
    let mut comments = Vec::new();

    while pos < len {
        let b = bytes[pos];
        if b == b'\n' {
            pos += 1;
            line += 1;
            seen_code_on_line = false;
            continue;
        }
        if b.is_ascii_whitespace() {
            pos += 1;
            continue;
        }
        // Line comment: // ... or # ...
        if b == b'#' || (b == b'/' && pos + 1 < len && bytes[pos + 1] == b'/') {
            let start = pos;
            pos += if b == b'#' { 1 } else { 2 };
            while pos < len && bytes[pos] != b'\n' {
                pos += 1;
            }
            let mut end = pos;
            if end > start && bytes[end - 1] == b'\r' {
                end -= 1;
            }
            comments.push(Comment {
                text: source[start..end].to_owned(),
                line,
                start,
                end,
                is_trailing_on_code_line: seen_code_on_line,
            });
            continue;
        }
        // Block comment: /* ... */
        if b == b'/' && pos + 1 < len && bytes[pos + 1] == b'*' {
            let start = pos;
            let start_line = line;
            let is_trailing = seen_code_on_line;
            pos += 2;
            while pos + 1 < len {
                if bytes[pos] == b'\n' {
                    line += 1;
                    seen_code_on_line = false;
                }
                if bytes[pos] == b'*' && bytes[pos + 1] == b'/' {
                    pos += 2;
                    break;
                }
                pos += 1;
            }
            comments.push(Comment {
                text: source[start..pos].to_owned(),
                line: start_line,
                start,
                end: pos,
                is_trailing_on_code_line: is_trailing,
            });
            continue;
        }
        seen_code_on_line = true;
        pos += 1;
    }

    comments
}

/// Lexes `.num` source text into a token stream ending with [`TokenKind::Eof`].
///
/// # Errors
/// Returns [`LexError`] on unexpected characters, unterminated block comments,
/// or malformed numeric literals.
#[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
pub fn lex(source: &str, file_id: FileId) -> Result<Vec<Token>, LexError> {
    let bytes = source.as_bytes();
    let len = bytes.len();
    let mut pos = 0usize;
    let mut tokens = Vec::new();

    while pos < len {
        let b = bytes[pos];

        // Whitespace
        if b.is_ascii_whitespace() {
            pos += 1;
            continue;
        }

        // Line comment: // ... or # ...
        if b == b'#' || (b == b'/' && pos + 1 < len && bytes[pos + 1] == b'/') {
            pos += if b == b'#' { 1 } else { 2 };
            while pos < len && bytes[pos] != b'\n' {
                pos += 1;
            }
            continue;
        }

        // Block comment: /* ... */
        if b == b'/' && pos + 1 < len && bytes[pos + 1] == b'*' {
            let start = pos;
            pos += 2;
            let mut closed = false;
            while pos + 1 < len {
                if bytes[pos] == b'*' && bytes[pos + 1] == b'/' {
                    pos += 2;
                    closed = true;
                    break;
                }
                pos += 1;
            }
            if !closed {
                return Err(LexError {
                    span: SourceSpan::new(file_id, start as u32, len as u32),
                    message: "unterminated block comment".into(),
                });
            }
            continue;
        }

        let start = pos;

        // Identifier or keyword
        if b.is_ascii_alphabetic() || b == b'_' {
            pos += 1;
            while pos < len && (bytes[pos].is_ascii_alphanumeric() || bytes[pos] == b'_') {
                pos += 1;
            }
            let text = &source[start..pos];
            let kind = match text {
                "module" => TokenKind::Module,
                "import" => TokenKind::Import,
                "as" => TokenKind::As,
                "model" => TokenKind::Model,
                "fn" => TokenKind::Fn,
                "dist" => TokenKind::Dist,
                "plate" => TokenKind::Plate,
                "in" => TokenKind::In,
                "observe" => TokenKind::Observe,
                "emit" => TokenKind::Emit,
                "return" => TokenKind::Return,
                "scan" => TokenKind::Scan,
                "scan_all" => TokenKind::ScanAll,
                "init" => TokenKind::Init,
                "with" => TokenKind::With,
                "potential" => TokenKind::Potential,
                "set" => TokenKind::Set,
                "seq" => TokenKind::Seq,
                "nested" => TokenKind::Nested,
                "true" => TokenKind::True,
                "false" => TokenKind::False,
                _ => TokenKind::Ident(text.to_owned()),
            };
            tokens.push(Token {
                kind,
                span: SourceSpan::new(file_id, start as u32, pos as u32),
            });
            continue;
        }

        // Numeric literal (int or float with optional scientific exponent)
        if b.is_ascii_digit() {
            pos += 1;
            while pos < len && bytes[pos].is_ascii_digit() {
                pos += 1;
            }
            let mut is_float = false;
            if pos < len && bytes[pos] == b'.' && pos + 1 < len && bytes[pos + 1].is_ascii_digit() {
                is_float = true;
                pos += 1;
                while pos < len && bytes[pos].is_ascii_digit() {
                    pos += 1;
                }
            }
            if pos < len && (bytes[pos] == b'e' || bytes[pos] == b'E') {
                is_float = true;
                pos += 1;
                if pos < len && (bytes[pos] == b'+' || bytes[pos] == b'-') {
                    pos += 1;
                }
                let exp_start = pos;
                while pos < len && bytes[pos].is_ascii_digit() {
                    pos += 1;
                }
                if pos == exp_start {
                    return Err(LexError {
                        span: SourceSpan::new(file_id, start as u32, pos as u32),
                        message: "malformed float exponent".into(),
                    });
                }
            }
            let text = &source[start..pos];
            let span = SourceSpan::new(file_id, start as u32, pos as u32);
            let kind = if is_float {
                let val = text.parse::<f64>().map_err(|e| LexError {
                    span,
                    message: format!("invalid float literal `{text}`: {e}"),
                })?;
                TokenKind::Float(val)
            } else {
                let val = text.parse::<i64>().map_err(|e| LexError {
                    span,
                    message: format!("invalid integer literal `{text}`: {e}"),
                })?;
                TokenKind::Int(val)
            };
            tokens.push(Token { kind, span });
            continue;
        }

        // Two-character operators
        if pos + 1 < len {
            let pair = (b, bytes[pos + 1]);
            let two = match pair {
                (b'-', b'>') => Some(TokenKind::Arrow),
                (b'+', b'=') => Some(TokenKind::PlusEq),
                (b'=', b'=') => Some(TokenKind::EqEq),
                (b'!', b'=') => Some(TokenKind::BangEq),
                (b'<', b'=') => Some(TokenKind::LtEq),
                (b'>', b'=') => Some(TokenKind::GtEq),
                (b'&', b'&') => Some(TokenKind::AndAnd),
                (b'|', b'|') => Some(TokenKind::OrOr),
                _ => None,
            };
            if let Some(kind) = two {
                pos += 2;
                tokens.push(Token {
                    kind,
                    span: SourceSpan::new(file_id, start as u32, pos as u32),
                });
                continue;
            }
        }

        // Single-character punctuation & operators
        let single = match b {
            b'(' => Some(TokenKind::LParen),
            b')' => Some(TokenKind::RParen),
            b'[' => Some(TokenKind::LBracket),
            b']' => Some(TokenKind::RBracket),
            b'{' => Some(TokenKind::LBrace),
            b'}' => Some(TokenKind::RBrace),
            b',' => Some(TokenKind::Comma),
            b':' => Some(TokenKind::Colon),
            b'.' => Some(TokenKind::Dot),
            b'|' => Some(TokenKind::Pipe),
            b';' => Some(TokenKind::Semicolon),
            b'~' => Some(TokenKind::Tilde),
            b'=' => Some(TokenKind::Eq),
            b'@' => Some(TokenKind::At),
            b'+' => Some(TokenKind::Plus),
            b'-' => Some(TokenKind::Minus),
            b'*' => Some(TokenKind::Star),
            b'/' => Some(TokenKind::Slash),
            b'^' => Some(TokenKind::Caret),
            b'<' => Some(TokenKind::Lt),
            b'>' => Some(TokenKind::Gt),
            b'!' => Some(TokenKind::Bang),
            _ => None,
        };
        if let Some(kind) = single {
            pos += 1;
            tokens.push(Token {
                kind,
                span: SourceSpan::new(file_id, start as u32, pos as u32),
            });
            continue;
        }

        let ch = source[pos..].chars().next().unwrap_or('?');
        return Err(LexError {
            span: SourceSpan::new(file_id, start as u32, (pos + ch.len_utf8()) as u32),
            message: format!("unexpected character `{ch}`"),
        });
    }

    tokens.push(Token {
        kind: TokenKind::Eof,
        span: SourceSpan::new(file_id, len as u32, len as u32),
    });
    Ok(tokens)
}

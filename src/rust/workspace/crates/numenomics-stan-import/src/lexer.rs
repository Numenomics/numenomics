//! Minimal Stan lexer supporting comments, literals, identifiers, and operators.

use crate::StanImportError;

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum TokenKind {
    Ident(String),
    Int(i64),
    Float(f64),
    LBrace,
    RBrace,
    LParen,
    RParen,
    LBracket,
    RBracket,
    LAngle,
    RAngle,
    Comma,
    Semi,
    Colon,
    Tilde,
    Bar,
    Eq,
    EqEq,
    BangEq,
    Bang,
    LtEq,
    GtEq,
    AndAnd,
    OrOr,
    Plus,
    PlusEq,
    Minus,
    Star,
    DotStar,
    Slash,
    DotSlash,
    Caret,
    DotCaret,
    /// Postfix transpose `'`.
    Quote,
    Question,
    Percent,
    /// Integer division `%/%`.
    IntDiv,
    /// `*=`, `/=`, `-=`, `.*=`, `./=`.
    CompoundAssign(&'static str),
    /// String literal, only valid in `print`, `reject` and `profile`.
    Str,
    Eof,
}

#[derive(Debug, Clone)]
pub(crate) struct Token {
    pub(crate) kind: TokenKind,
    pub(crate) line: usize,
}

const OPERATORS: [(&str, TokenKind); 16] = [
    (".*=", TokenKind::CompoundAssign(".*=")),
    ("./=", TokenKind::CompoundAssign("./=")),
    ("%/%", TokenKind::IntDiv),
    (".*", TokenKind::DotStar),
    ("./", TokenKind::DotSlash),
    (".^", TokenKind::DotCaret),
    ("+=", TokenKind::PlusEq),
    ("-=", TokenKind::CompoundAssign("-=")),
    ("*=", TokenKind::CompoundAssign("*=")),
    ("/=", TokenKind::CompoundAssign("/=")),
    ("==", TokenKind::EqEq),
    ("!=", TokenKind::BangEq),
    ("<=", TokenKind::LtEq),
    (">=", TokenKind::GtEq),
    ("&&", TokenKind::AndAnd),
    ("||", TokenKind::OrOr),
];

#[allow(clippy::too_many_lines)]
pub(crate) fn lex(source: &str) -> Result<Vec<Token>, StanImportError> {
    let bytes = source.as_bytes();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut tokens = Vec::new();

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\n' {
            line += 1;
            i += 1;
            continue;
        }
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // Line comment `//`
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if source[i..].starts_with("#include") {
            return Err(StanImportError::Unsupported {
                line,
                construct: "#include".into(),
                hint: "inline the included file before importing".into(),
            });
        }
        // Hash comment `#` (legacy Stan)
        if b == b'#' {
            i += 1;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Block comment `/* ... */`
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            let start_line = line;
            i += 2;
            let mut closed = false;
            while i + 1 < bytes.len() {
                if bytes[i] == b'\n' {
                    line += 1;
                }
                if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    i += 2;
                    closed = true;
                    break;
                }
                i += 1;
            }
            if !closed {
                return Err(StanImportError::Parse {
                    line: start_line,
                    message: "unterminated block comment".into(),
                });
            }
            continue;
        }

        // Identifiers
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let ident = source[start..i].to_owned();
            tokens.push(Token {
                kind: TokenKind::Ident(ident),
                line,
            });
            continue;
        }

        // Numbers (int or float, optional scientific notation)
        if b.is_ascii_digit() || (b == b'.' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit())
        {
            let (kind, next_i) = lex_number(source, i, line)?;
            i = next_i;
            tokens.push(Token { kind, line });
            continue;
        }

        if b == b'"' {
            let Some(len) = source[i + 1..].find(['"', '\n']) else {
                return Err(StanImportError::Parse {
                    line,
                    message: "unterminated string literal".into(),
                });
            };
            tokens.push(Token {
                kind: TokenKind::Str,
                line,
            });
            i += len + 2;
            continue;
        }

        // Multi-character operators, longest first
        if let Some((text, kind)) = OPERATORS
            .iter()
            .find(|(text, _)| source[i..].starts_with(text))
        {
            tokens.push(Token {
                kind: kind.clone(),
                line,
            });
            i += text.len();
            continue;
        }

        let single = match b {
            b'{' => TokenKind::LBrace,
            b'}' => TokenKind::RBrace,
            b'(' => TokenKind::LParen,
            b')' => TokenKind::RParen,
            b'[' => TokenKind::LBracket,
            b']' => TokenKind::RBracket,
            b'<' => TokenKind::LAngle,
            b'>' => TokenKind::RAngle,
            b',' => TokenKind::Comma,
            b';' => TokenKind::Semi,
            b':' => TokenKind::Colon,
            b'~' => TokenKind::Tilde,
            b'|' => TokenKind::Bar,
            b'=' => TokenKind::Eq,
            b'!' => TokenKind::Bang,
            b'+' => TokenKind::Plus,
            b'-' => TokenKind::Minus,
            b'*' => TokenKind::Star,
            b'/' => TokenKind::Slash,
            b'^' => TokenKind::Caret,
            b'\'' => TokenKind::Quote,
            b'?' => TokenKind::Question,
            b'%' => TokenKind::Percent,
            _ => {
                let ch = source[i..].chars().next().unwrap_or('?');
                return Err(StanImportError::Parse {
                    line,
                    message: format!("unexpected character `{ch}`"),
                });
            }
        };
        tokens.push(Token { kind: single, line });
        i += 1;
    }

    tokens.push(Token {
        kind: TokenKind::Eof,
        line,
    });
    Ok(tokens)
}

fn lex_number(
    source: &str,
    start: usize,
    line: usize,
) -> Result<(TokenKind, usize), StanImportError> {
    let bytes = source.as_bytes();
    let mut i = start;
    let mut is_float = false;

    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i < bytes.len()
        && bytes[i] == b'.'
        && (i + 1 >= bytes.len() || !matches!(bytes[i + 1], b'*' | b'/' | b'^'))
    {
        is_float = true;
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
    }
    if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
        is_float = true;
        i += 1;
        if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
            i += 1;
        }
        let exp_start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == exp_start {
            return Err(StanImportError::Parse {
                line,
                message: "invalid exponent in floating-point literal".into(),
            });
        }
    }

    let text = &source[start..i];
    if is_float {
        let val = text.parse::<f64>().map_err(|_| StanImportError::Parse {
            line,
            message: format!("invalid float literal `{text}`"),
        })?;
        Ok((TokenKind::Float(val), i))
    } else {
        let val = text.parse::<i64>().map_err(|_| StanImportError::Parse {
            line,
            message: format!("invalid integer literal `{text}`"),
        })?;
        Ok((TokenKind::Int(val), i))
    }
}

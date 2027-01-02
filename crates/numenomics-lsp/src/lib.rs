//! Zero-dependency Language Server Protocol (LSP) server for `.num` models.
//!
//! Provides:
//! - Sub-5ms diagnostics with exact byte-span mapping and structured `N30` JSON counterexamples.
//! - Canonical formatting via [`numenomics_syntax::format_source`].
//! - Rich Markdown hover for dimensions, variables, Pass 4 automatic `LogQuad`/`BlockDiag`
//!   eliminations, and Pass 6 support bijectors.
//! - Clean `Content-Length: N\r\n\r\n` stdio framing loop ([`serve_stdio`]).

#![forbid(unsafe_code)]

use numenomics_model::{
    BijectorKind, CheckError, CheckErrorKind, DimKind, Dtype, FileId, Model, Size, SourceSpan,
    Stage, Support, VarKind, check_model,
};
use numenomics_passes::{CompileOptions, CompiledPlan, ObsIndexSpec, PlanCache};
use numenomics_syntax::{
    LowerError, ModuleRegistry, ParseError, format_source, lower_file, parse_file,
};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::io::{self, BufRead, BufWriter, Write};

const LSP_SOURCE: &str = "numenomics-lsp";
const SEVERITY_ERROR: u32 = 1;
const JSONRPC_PARSE_ERROR: i32 = -32700;
const JSONRPC_INVALID_REQUEST: i32 = -32600;
const JSONRPC_INVALID_PARAMS: i32 = -32602;
const JSONRPC_METHOD_NOT_FOUND: i32 = -32601;
const JSONRPC_INTERNAL_ERROR: i32 = -32603;

/// Maximum accepted LSP `Content-Length` frame size (16 MiB) to prevent OOM aborts.
pub const MAX_LSP_MESSAGE_BYTES: usize = 16 * 1024 * 1024;

/// Stateful, transport-independent LSP server for `.num` documents.
///
/// Use [`LspServer::handle_message`] for deterministic in-process testing or
/// [`serve_stdio`] to run over standard input/output with `Content-Length` framing.
#[derive(Debug, Default)]
pub struct LspServer {
    documents: BTreeMap<String, String>,
    /// Plans behind hovers, so that hovering over an unchanged document compiles it once.
    plans: PlanCache,
    shutdown_requested: bool,
    exit_requested: bool,
}

impl LspServer {
    /// Creates a new LSP server with no open documents.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` after a `shutdown` request has been handled.
    #[must_use]
    pub const fn is_shutdown(&self) -> bool {
        self.shutdown_requested
    }

    /// Returns `true` after an `exit` notification has been handled.
    #[must_use]
    pub const fn should_exit(&self) -> bool {
        self.exit_requested
    }

    /// Returns the LSP-mandated process exit code (`0` when `shutdown` preceded `exit`
    /// or no `exit` notification was received; `1` when `exit` arrived without `shutdown`).
    #[must_use]
    pub const fn exit_code(&self) -> u8 {
        if self.exit_requested && !self.shutdown_requested {
            1
        } else {
            0
        }
    }

    /// Returns the currently tracked source text for `uri`, if open.
    #[must_use]
    pub fn document(&self, uri: &str) -> Option<&str> {
        self.documents.get(uri).map(String::as_str)
    }

    /// Returns the cache of compiled plans that answers hover requests.
    #[must_use]
    pub const fn plan_cache(&self) -> &PlanCache {
        &self.plans
    }

    /// Processes a single incoming JSON-RPC / LSP message and returns zero or more
    /// outgoing responses or notifications.
    pub fn handle_message(&mut self, msg: &Value) -> Vec<Value> {
        let Some(method) = msg.get("method").and_then(Value::as_str) else {
            return Vec::new();
        };
        let id = msg.get("id").cloned();
        let params = msg.get("params");

        match method {
            "initialize" => id.map_or_default(|req_id| vec![handle_initialize(req_id)]),
            "initialized" => Vec::new(),
            "shutdown" => {
                self.shutdown_requested = true;
                id.map_or_default(|req_id| vec![jsonrpc_result(req_id, Value::Null)])
            }
            "exit" => {
                self.exit_requested = true;
                Vec::new()
            }
            "textDocument/didOpen" => self.handle_did_open(params),
            "textDocument/didChange" => self.handle_did_change(params),
            "textDocument/didClose" => self.handle_did_close(params),
            "textDocument/formatting" => {
                id.map_or_default(|req_id| vec![self.handle_formatting(req_id, params)])
            }
            "textDocument/hover" => {
                id.map_or_default(|req_id| vec![self.handle_hover(req_id, params)])
            }
            _ => id.map_or_default(|req_id| {
                vec![jsonrpc_error(
                    req_id,
                    JSONRPC_METHOD_NOT_FOUND,
                    &format!("method not found: {method}"),
                )]
            }),
        }
    }

    fn handle_did_open(&mut self, params: Option<&Value>) -> Vec<Value> {
        let Some(doc) = params.and_then(|p| p.get("textDocument")) else {
            return Vec::new();
        };
        let Some(uri) = doc.get("uri").and_then(Value::as_str) else {
            return Vec::new();
        };
        let Some(text) = doc.get("text").and_then(Value::as_str) else {
            return Vec::new();
        };
        self.documents.insert(uri.to_owned(), text.to_owned());
        vec![publish_diagnostics_notification(uri, text)]
    }

    fn handle_did_change(&mut self, params: Option<&Value>) -> Vec<Value> {
        let Some(params) = params else {
            return Vec::new();
        };
        let Some(uri) = params
            .get("textDocument")
            .and_then(|d| d.get("uri"))
            .and_then(Value::as_str)
        else {
            return Vec::new();
        };
        let Some(text) = params
            .get("contentChanges")
            .and_then(Value::as_array)
            .and_then(|changes| changes.last())
            .and_then(|change| change.get("text"))
            .and_then(Value::as_str)
        else {
            return Vec::new();
        };
        self.documents.insert(uri.to_owned(), text.to_owned());
        vec![publish_diagnostics_notification(uri, text)]
    }

    fn handle_did_close(&mut self, params: Option<&Value>) -> Vec<Value> {
        let Some(uri) = params
            .and_then(|p| p.get("textDocument"))
            .and_then(|d| d.get("uri"))
            .and_then(Value::as_str)
        else {
            return Vec::new();
        };
        self.documents.remove(uri);
        vec![json!({
            "jsonrpc": "2.0",
            "method": "textDocument/publishDiagnostics",
            "params": {
                "uri": uri,
                "diagnostics": [],
            }
        })]
    }

    fn handle_formatting(&self, id: Value, params: Option<&Value>) -> Value {
        let Some(uri) = params
            .and_then(|p| p.get("textDocument"))
            .and_then(|d| d.get("uri"))
            .and_then(Value::as_str)
        else {
            return jsonrpc_error(id, JSONRPC_INVALID_PARAMS, "missing textDocument.uri");
        };
        let Some(text) = self.documents.get(uri) else {
            return jsonrpc_result(id, Value::Array(Vec::new()));
        };

        match format_source(text) {
            Ok(formatted) => {
                if formatted == *text {
                    return jsonrpc_result(id, Value::Array(Vec::new()));
                }
                let end_offset = u32::try_from(text.len()).unwrap_or(u32::MAX);
                let (end_line, end_char) = byte_offset_to_lsp_pos(text, end_offset);
                let edit = json!([{
                    "range": {
                        "start": { "line": 0, "character": 0 },
                        "end": { "line": end_line, "character": end_char },
                    },
                    "newText": formatted,
                }]);
                jsonrpc_result(id, edit)
            }
            Err(err) => jsonrpc_error(id, JSONRPC_INTERNAL_ERROR, &err.to_string()),
        }
    }

    fn handle_hover(&mut self, id: Value, params: Option<&Value>) -> Value {
        let Some(params) = params else {
            return jsonrpc_result(id, Value::Null);
        };
        let Some(uri) = params
            .get("textDocument")
            .and_then(|d| d.get("uri"))
            .and_then(Value::as_str)
        else {
            return jsonrpc_result(id, Value::Null);
        };
        let Some(pos) = params.get("position") else {
            return jsonrpc_result(id, Value::Null);
        };
        let Some(line) = pos.get("line").and_then(Value::as_u64) else {
            return jsonrpc_result(id, Value::Null);
        };
        let Some(character) = pos.get("character").and_then(Value::as_u64) else {
            return jsonrpc_result(id, Value::Null);
        };
        let line = u32::try_from(line).unwrap_or(u32::MAX);
        let character = u32::try_from(character).unwrap_or(u32::MAX);

        let Some(text) = self.documents.get(uri) else {
            return jsonrpc_result(id, Value::Null);
        };
        let Some((ident, dotted)) = ident_at_cursor(text, line, character) else {
            return jsonrpc_result(id, Value::Null);
        };
        let cursor_offset = lsp_pos_to_byte_offset(text, line, character);

        let Some(markdown) = build_hover_markdown(
            &mut self.plans,
            text,
            cursor_offset,
            &ident,
            dotted.as_deref(),
        ) else {
            return jsonrpc_result(id, Value::Null);
        };

        jsonrpc_result(
            id,
            json!({
                "contents": {
                    "kind": "markdown",
                    "value": markdown,
                }
            }),
        )
    }
}

/// Converts a byte offset in `text` to a 0-based LSP `(line, character)` position.
///
/// `character` counts UTF-16 code units as mandated by the LSP specification
/// (identical to byte/char offsets for ASCII `.num` sources). Offsets past the
/// end of `text` clamp cleanly to EOF; offsets inside a multibyte UTF-8 scalar
/// stop at the preceding scalar boundary.
#[must_use]
pub fn byte_offset_to_lsp_pos(text: &str, offset: u32) -> (u32, u32) {
    let target = (offset as usize).min(text.len());
    let mut line: u32 = 0;
    let mut character: u32 = 0;
    let mut iter = text.char_indices().peekable();

    while let Some((byte_idx, ch)) = iter.next() {
        if byte_idx >= target {
            break;
        }
        if ch == '\n' {
            line = line.saturating_add(1);
            character = 0;
        } else if ch == '\r' && iter.peek().is_some_and(|&(_, next)| next == '\n') {
            // Treat CRLF as a single line ending without advancing character.
        } else {
            let units = u32::try_from(ch.len_utf16()).unwrap_or(1);
            character = character.saturating_add(units);
        }
    }

    (line, character)
}

/// Runs the LSP server over standard input and output using standard
/// `Content-Length: N\r\n\r\n` framing.
///
/// # Errors
/// Returns [`io::Error`] on unexpected stdio read/write failures.
pub fn serve_stdio() -> io::Result<()> {
    serve_stdio_exit_code().map(|_| ())
}

/// Runs the LSP server over standard input and output and returns the LSP-mandated
/// exit code (`0` on normal shutdown/EOF, `1` if `exit` arrived without `shutdown`).
///
/// # Errors
/// Returns [`io::Error`] on unexpected stdio read/write failures.
pub fn serve_stdio_exit_code() -> io::Result<u8> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = stdin.lock();
    let mut writer = BufWriter::new(stdout.lock());
    serve_io_with_exit_code(&mut reader, &mut writer)
}

/// Runs the LSP framing loop over arbitrary buffered reader/writer streams.
///
/// Recovers from malformed JSON-RPC payloads by replying with JSON-RPC `-32700`
/// Parse Error and continuing to process subsequent messages, and rejects oversized
/// `Content-Length` headers (`> MAX_LSP_MESSAGE_BYTES`) cleanly with JSON-RPC `-32600`
/// without allocating unbounded memory.
///
/// # Errors
/// Returns [`io::Error`] on underlying transport read/write failures.
pub fn serve_io<R: BufRead, W: Write>(reader: &mut R, writer: &mut W) -> io::Result<()> {
    serve_io_with_exit_code(reader, writer).map(|_| ())
}

/// Runs the LSP framing loop over arbitrary buffered reader/writer streams and returns
/// the LSP-mandated process exit code (`0` after `shutdown` + `exit` or clean EOF,
/// `1` if `exit` was received without a preceding `shutdown` request).
///
/// # Errors
/// Returns [`io::Error`] on underlying transport read/write failures.
pub fn serve_io_with_exit_code<R: BufRead, W: Write>(
    reader: &mut R,
    writer: &mut W,
) -> io::Result<u8> {
    let mut server = LspServer::new();

    loop {
        match read_lsp_frame_outcome(reader)? {
            LspFrameOutcome::Eof => break,
            LspFrameOutcome::Message(msg) => {
                let outgoing = server.handle_message(&msg);
                for reply in &outgoing {
                    write_lsp_frame(writer, reply)?;
                }
                if server.should_exit() {
                    break;
                }
            }
            LspFrameOutcome::ParseError(err_msg) => {
                let reply = jsonrpc_error(Value::Null, JSONRPC_PARSE_ERROR, &err_msg);
                write_lsp_frame(writer, &reply)?;
            }
            LspFrameOutcome::ProtocolError(err_msg) => {
                let reply = jsonrpc_error(Value::Null, JSONRPC_INVALID_REQUEST, &err_msg);
                write_lsp_frame(writer, &reply)?;
                break;
            }
        }
    }

    Ok(server.exit_code())
}

enum LspFrameOutcome {
    Eof,
    Message(Value),
    ParseError(String),
    ProtocolError(String),
}

fn read_lsp_frame_outcome<R: BufRead>(reader: &mut R) -> io::Result<LspFrameOutcome> {
    let mut content_length: Option<usize> = None;
    let mut header_line = String::new();
    let mut saw_any_header = false;

    loop {
        header_line.clear();
        let bytes_read = reader.read_line(&mut header_line)?;
        if bytes_read == 0 {
            if !saw_any_header {
                return Ok(LspFrameOutcome::Eof);
            }
            return Ok(LspFrameOutcome::ProtocolError(
                "EOF while reading LSP headers".into(),
            ));
        }
        let trimmed = header_line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        saw_any_header = true;
        if let Some((name, val)) = trimmed.split_once(':')
            && name.trim().eq_ignore_ascii_case("content-length")
        {
            match val.trim().parse::<usize>() {
                Ok(parsed) => content_length = Some(parsed),
                Err(err) => {
                    return Ok(LspFrameOutcome::ProtocolError(format!(
                        "invalid Content-Length header: {err}"
                    )));
                }
            }
        }
    }

    let Some(len) = content_length else {
        return Ok(LspFrameOutcome::ProtocolError(
            "missing Content-Length header".into(),
        ));
    };
    if len > MAX_LSP_MESSAGE_BYTES {
        return Ok(LspFrameOutcome::ProtocolError(format!(
            "Content-Length {len} exceeds maximum allowed size of {MAX_LSP_MESSAGE_BYTES} bytes"
        )));
    }
    let mut body = vec![0u8; len];
    if let Err(err) = reader.read_exact(&mut body) {
        if err.kind() == io::ErrorKind::UnexpectedEof {
            return Ok(LspFrameOutcome::ProtocolError(
                "unexpected EOF while reading LSP message body".into(),
            ));
        }
        return Err(err);
    }
    match serde_json::from_slice::<Value>(&body) {
        Ok(value) => Ok(LspFrameOutcome::Message(value)),
        Err(err) => Ok(LspFrameOutcome::ParseError(format!(
            "invalid JSON-RPC payload: {err}"
        ))),
    }
}

/// Reads a single `Content-Length`-framed JSON-RPC message from `reader`.
///
/// Returns `Ok(None)` on clean EOF before the next header block.
///
/// # Errors
/// Returns [`io::Error`] on I/O failures, malformed headers, oversized `Content-Length`,
/// or invalid JSON.
pub fn read_lsp_frame<R: BufRead>(reader: &mut R) -> io::Result<Option<Value>> {
    match read_lsp_frame_outcome(reader)? {
        LspFrameOutcome::Eof => Ok(None),
        LspFrameOutcome::Message(value) => Ok(Some(value)),
        LspFrameOutcome::ParseError(msg) | LspFrameOutcome::ProtocolError(msg) => {
            Err(io::Error::new(io::ErrorKind::InvalidData, msg))
        }
    }
}

/// Writes a single JSON-RPC message using `Content-Length: N\r\n\r\n` framing.
///
/// # Errors
/// Returns [`io::Error`] on serialization or write failures.
pub fn write_lsp_frame<W: Write>(writer: &mut W, msg: &Value) -> io::Result<()> {
    let body =
        serde_json::to_vec(msg).map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
    write!(writer, "Content-Length: {}\r\n\r\n", body.len())?;
    writer.write_all(&body)?;
    writer.flush()
}

fn handle_initialize(id: Value) -> Value {
    jsonrpc_result(
        id,
        json!({
            "capabilities": {
                "textDocumentSync": 1,
                "hoverProvider": true,
                "documentFormattingProvider": true,
            },
            "serverInfo": {
                "name": LSP_SOURCE,
                "version": env!("CARGO_PKG_VERSION"),
            }
        }),
    )
}

fn jsonrpc_result(id: Value, result: Value) -> Value {
    let mut map = serde_json::Map::with_capacity(3);
    map.insert("jsonrpc".into(), Value::String("2.0".into()));
    map.insert("id".into(), id);
    map.insert("result".into(), result);
    Value::Object(map)
}

fn jsonrpc_error(id: Value, code: i32, message: &str) -> Value {
    let mut map = serde_json::Map::with_capacity(3);
    map.insert("jsonrpc".into(), Value::String("2.0".into()));
    map.insert("id".into(), id);
    map.insert(
        "error".into(),
        json!({
            "code": code,
            "message": message,
        }),
    );
    Value::Object(map)
}

fn span_to_lsp_range(text: &str, span: SourceSpan) -> Value {
    let (start_line, start_char) = byte_offset_to_lsp_pos(text, span.start);
    let end_offset = span.end.max(span.start);
    let (end_line, end_char) = byte_offset_to_lsp_pos(text, end_offset);
    json!({
        "start": { "line": start_line, "character": start_char },
        "end": { "line": end_line, "character": end_char },
    })
}

fn publish_diagnostics_notification(uri: &str, text: &str) -> Value {
    let diagnostics = collect_diagnostics(text);
    json!({
        "jsonrpc": "2.0",
        "method": "textDocument/publishDiagnostics",
        "params": {
            "uri": uri,
            "diagnostics": diagnostics,
        }
    })
}

fn collect_diagnostics(text: &str) -> Vec<Value> {
    let ast = match parse_file(text, FileId(0)) {
        Ok(ast) => ast,
        Err(err) => return vec![parse_error_diagnostic(text, &err)],
    };
    let registry = ModuleRegistry::new();
    if ast.models.is_empty() {
        return match lower_file(&ast, &registry, None) {
            Ok(_) => Vec::new(),
            Err(err) => vec![lower_error_diagnostic(text, &err)],
        };
    }

    let mut seen_models = BTreeSet::new();
    let mut dup_diags = Vec::new();
    for model_def in &ast.models {
        if !seen_models.insert(model_def.name.as_str()) {
            dup_diags.push(json!({
                "range": span_to_lsp_range(text, model_def.span),
                "severity": SEVERITY_ERROR,
                "code": "N21",
                "source": LSP_SOURCE,
                "message": format!("duplicate model definition `{}`", model_def.name),
            }));
        }
    }
    if !dup_diags.is_empty() {
        return dup_diags;
    }

    let mut all_diags = Vec::new();
    for model_def in &ast.models {
        match lower_file(&ast, &registry, Some(&model_def.name)) {
            Ok(model) => {
                if let Err(errs) = check_model(&model) {
                    all_diags.extend(errs.iter().map(|err| check_error_diagnostic(text, err)));
                }
            }
            Err(err) => all_diags.push(lower_error_diagnostic(text, &err)),
        }
    }
    all_diags
}

fn parse_error_diagnostic(text: &str, err: &ParseError) -> Value {
    let (code, span, message) = match err {
        ParseError::Lex(lex) => ("N00", lex.span, lex.message.as_str()),
        ParseError::Syntax { span, message } => ("N01", *span, message.as_str()),
    };
    json!({
        "range": span_to_lsp_range(text, span),
        "severity": SEVERITY_ERROR,
        "code": code,
        "source": LSP_SOURCE,
        "message": message,
    })
}

fn lower_error_diagnostic(text: &str, err: &LowerError) -> Value {
    json!({
        "range": span_to_lsp_range(text, err.span),
        "severity": SEVERITY_ERROR,
        "code": "N02",
        "source": LSP_SOURCE,
        "message": err.message,
    })
}

fn check_error_diagnostic(text: &str, err: &CheckError) -> Value {
    let mut diag = json!({
        "range": span_to_lsp_range(text, err.span),
        "severity": SEVERITY_ERROR,
        "code": check_error_code(err.kind),
        "source": LSP_SOURCE,
        "message": err.message,
    });
    if let Some(raw_json) = &err.counterexample_json
        && let Some(obj) = diag.as_object_mut()
    {
        let data = serde_json::from_str::<Value>(raw_json)
            .unwrap_or_else(|_| Value::String(raw_json.clone()));
        obj.insert("data".to_owned(), data);
    }
    diag
}

const fn check_error_code(kind: CheckErrorKind) -> &'static str {
    match kind {
        CheckErrorKind::SetIndexRead => "N10",
        CheckErrorKind::DimMismatch => "N11",
        CheckErrorKind::ExpectedSeqDim => "N12",
        CheckErrorKind::InvalidNestedDim => "N13",
        CheckErrorKind::StageViolation => "N14",
        CheckErrorKind::CyclicSupport => "N15",
        CheckErrorKind::PlateMismatch => "N16",
        CheckErrorKind::TypeMismatch => "N17",
        CheckErrorKind::InvalidDist => "N18",
        CheckErrorKind::UnknownRef => "N20",
        CheckErrorKind::DuplicateName => "N21",
        CheckErrorKind::InvalidContract => "N22",
        CheckErrorKind::InvalidGather => "N23",
        CheckErrorKind::InvalidReduce => "N24",
        CheckErrorKind::InvalidLinOp => "N25",
        CheckErrorKind::UnguardedIndex => "N30",
    }
}

fn lsp_pos_to_byte_offset(text: &str, line: u32, character: u32) -> usize {
    let mut cur_line: u32 = 0;
    let mut cur_char: u32 = 0;
    let mut iter = text.char_indices().peekable();

    while let Some((byte_idx, ch)) = iter.next() {
        if cur_line == line && cur_char >= character {
            return byte_idx;
        }
        if ch == '\n' {
            if cur_line == line {
                return byte_idx;
            }
            cur_line = cur_line.saturating_add(1);
            cur_char = 0;
        } else if ch == '\r' && iter.peek().is_some_and(|&(_, next)| next == '\n') {
            if cur_line == line {
                return byte_idx;
            }
        } else {
            let units = u32::try_from(ch.len_utf16()).unwrap_or(1);
            cur_char = cur_char.saturating_add(units);
        }
    }

    text.len()
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn ident_at_cursor(text: &str, line: u32, character: u32) -> Option<(String, Option<String>)> {
    let bytes = text.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let mut offset = lsp_pos_to_byte_offset(text, line, character);
    if offset >= bytes.len() || !is_ident_byte(bytes[offset]) {
        if offset > 0 && is_ident_byte(bytes[offset - 1]) {
            offset -= 1;
        } else {
            return None;
        }
    }

    let mut start = offset;
    while start > 0 && is_ident_byte(bytes[start - 1]) {
        start -= 1;
    }
    let mut end = offset;
    while end < bytes.len() && is_ident_byte(bytes[end]) {
        end += 1;
    }
    let simple = text.get(start..end)?.to_owned();

    // Expand backwards/forwards across `.` separators for hygienic names like `a.alpha`.
    let mut path_start = start;
    while path_start > 1 && bytes[path_start - 1] == b'.' && is_ident_byte(bytes[path_start - 2]) {
        path_start -= 1;
        while path_start > 0 && is_ident_byte(bytes[path_start - 1]) {
            path_start -= 1;
        }
    }
    let mut path_end = end;
    while path_end + 1 < bytes.len()
        && bytes[path_end] == b'.'
        && is_ident_byte(bytes[path_end + 1])
    {
        path_end += 1;
        while path_end < bytes.len() && is_ident_byte(bytes[path_end]) {
            path_end += 1;
        }
    }

    let dotted = (path_start < start || path_end > end)
        .then(|| text.get(path_start..path_end).map(str::to_owned))
        .flatten();
    Some((simple, dotted))
}

fn build_hover_markdown(
    plans: &mut PlanCache,
    text: &str,
    cursor_offset: usize,
    ident: &str,
    dotted: Option<&str>,
) -> Option<String> {
    let ast = parse_file(text, FileId(0)).ok()?;
    let registry = ModuleRegistry::new();
    let enclosing_model = ast
        .models
        .iter()
        .find(|m| {
            (m.span.start as usize) <= cursor_offset && cursor_offset <= (m.span.end as usize)
        })
        .map(|m| m.name.as_str());
    let model = lower_file(&ast, &registry, enclosing_model).ok()?;

    if let Some(dim) = model.dim_by_name(ident) {
        return Some(format_dim_hover(
            &model,
            dim.name.as_str(),
            &dim.kind,
            &dim.size,
        ));
    }

    let var = dotted
        .and_then(|path| model.var_by_name(path))
        .or_else(|| model.var_by_name(ident))?;

    let plan = plans.get_or_compile(&model, CompileOptions::default()).ok();
    Some(format_var_hover(&model, var.id, plan.as_deref()))
}

fn format_dim_hover(model: &Model, name: &str, kind: &DimKind, size: &Size) -> String {
    let kind_str = match kind {
        DimKind::Set => "Set".to_owned(),
        DimKind::Seq => "Seq".to_owned(),
        DimKind::Nested { parent, map } => {
            let parent_name = model.dim(*parent).map_or("?", |d| d.name.as_str());
            let map_name = model.var(map.var).map_or("?", |v| v.name.as_str());
            format!("Nested(parent: `{parent_name}`, map: `{map_name}`)")
        }
    };
    let size_str = match size {
        Size::Static(n) => format!("static {n}"),
        Size::Dynamic(s) => format!("dynamic `{s}`"),
    };
    format!("```num\ndim {name}: {kind_str}\n```\nSize: {size_str}")
}

#[allow(clippy::too_many_lines)]
fn format_var_hover(
    model: &Model,
    var_id: numenomics_model::VarId,
    plan: Option<&CompiledPlan>,
) -> String {
    let Some(var) = model.var(var_id) else {
        return String::new();
    };
    let dtype_str = match var.ty.dtype {
        Dtype::Real => "real".to_owned(),
        Dtype::Int => "int".to_owned(),
        Dtype::Bool => "bool".to_owned(),
        Dtype::Index(dim_id) => {
            let dim_name = model.dim(dim_id).map_or("?", |d| d.name.as_str());
            format!("index[{dim_name}]")
        }
    };
    let dims_str = if var.ty.dims.is_empty() {
        String::new()
    } else {
        let names: Vec<&str> = var
            .ty
            .dims
            .iter()
            .map(|&d| model.dim(d).map_or("?", |dim| dim.name.as_str()))
            .collect();
        format!("[{}]", names.join(", "))
    };
    let support_str = format_support(model, &var.ty.support);
    let stage_str = format_stage(var.ty.stage);
    let role_str = match var.kind {
        VarKind::Data => "data",
        VarKind::Param => "param",
        VarKind::Deterministic => "deterministic",
        VarKind::Local => "local",
    };

    let mut out = format!(
        "```num\nvar {}: {dtype_str}{dims_str}\n```\nsupport: `{support_str}`, stage: `{stage_str}`, role: `{role_str}`",
        var.name
    );

    if let Some(plan) = plan {
        if let Some(hmm) = plan.hmm_marginals.iter().find(|h| h.discrete_var == var.id) {
            let short_hash = &hmm.certificate.digest.to_hex()[..6];
            let _ = write!(
                out,
                "\n\n⚡ Automatically eliminated by Pass 3 (HMM Forward, Proved@{short_hash})\n- Sequence dim: `{}` over discrete states `{}`\n- Exact FFBS conditional reconstruction enabled",
                hmm.time_dim_name, hmm.state_dim_name
            );
        } else if let Some(elim) = plan
            .eliminations
            .iter()
            .find(|e| e.eliminated_var == var.id)
        {
            let short_hash = &elim.certificate.digest.to_hex()[..6];
            let _ = write!(
                out,
                "\n\n⚡ Automatically eliminated by Pass 4 (LogQuad / BlockDiag, Proved@{short_hash})"
            );
            if matches!(elim.obs_index, ObsIndexSpec::IndexedMap { .. }) {
                let _ = write!(
                    out,
                    "\n- Pass 2 sufficient stats: `{}` → `{}`",
                    elim.obs_dim_name, elim.plate_dim_name
                );
            }
            let _ = write!(out, "\n- Exact conditional reconstruction enabled");
        } else if let Some(elim) = plan
            .mv_eliminations
            .iter()
            .find(|e| e.eliminated_var == var.id)
        {
            let short_hash = &elim.certificate.digest.to_hex()[..6];
            let _ = write!(
                out,
                "\n\n⚡ Automatically eliminated by Pass 4 (LogQuad / BlockDiagMv, Proved@{short_hash})\n- Exact conditional reconstruction enabled"
            );
        } else if let Some(elim) = plan
            .multi_obs_eliminations
            .iter()
            .find(|e| e.eliminated_var == var.id)
        {
            let short_hash = &elim.certificate.digest.to_hex()[..6];
            let _ = write!(
                out,
                "\n\n⚡ Automatically eliminated by Pass 4 (LogQuad MultiObs({}), Proved@{short_hash})\n- Exact conditional reconstruction enabled",
                elim.obs_factors.len()
            );
        } else if let Some(elim) = plan
            .nc_2d_eliminations
            .iter()
            .find(|e| e.eliminated_var == var.id)
        {
            let short_hash = &elim.certificate.digest.to_hex()[..6];
            let _ = write!(
                out,
                "\n\n⚡ Automatically eliminated by Pass 4 (LogQuad Nc2d BlockDiag({}), Proved@{short_hash})\n- Exact conditional Cholesky reconstruction enabled",
                elim.feature_dim_name
            );
        } else if let Some(gp) = plan
            .dense_gp_eliminations
            .iter()
            .find(|e| e.eliminated_var == var.id)
        {
            let short_hash = &gp.certificate.digest.to_hex()[..6];
            let _ = write!(
                out,
                "\n\n⚡ Automatically eliminated by Pass 4 (Dense RBF GP, Proved@{short_hash})\n- Non-deduplicating Matheron reconstruction enabled"
            );
        } else if let Some(conj) = plan
            .conjugate_eliminations
            .iter()
            .find(|e| e.eliminated_var == var.id)
        {
            let short_hash = &conj.certificate.digest.to_hex()[..6];
            let _ = write!(
                out,
                "\n\n⚡ Automatically eliminated by Pass 4 ({:?} conjugacy, Proved@{short_hash})\n- Exact conditional reconstruction enabled",
                conj.family
            );
        } else if let Some(bij) = plan.bijectors.iter().find(|b| b.var == var.id) {
            let _ = write!(
                out,
                "\n\nPass 6 bijector: `{}`",
                format_bijector_kind(&bij.bijector)
            );
        }
    }

    out
}

fn format_support(model: &Model, support: &Support) -> String {
    match support {
        Support::Real => "Real".to_owned(),
        Support::Lower(_) => "Lower".to_owned(),
        Support::Upper(_) => "Upper".to_owned(),
        Support::Interval(_, _) => "Interval".to_owned(),
        Support::Ordered(d) => format!(
            "Ordered[{}]",
            model.dim(*d).map_or("?", |x| x.name.as_str())
        ),
        Support::PositiveOrdered(d) => format!(
            "PositiveOrdered[{}]",
            model.dim(*d).map_or("?", |x| x.name.as_str())
        ),
        Support::Simplex(d) => format!(
            "Simplex[{}]",
            model.dim(*d).map_or("?", |x| x.name.as_str())
        ),
        Support::ZeroSum(d) => format!(
            "ZeroSum[{}]",
            model.dim(*d).map_or("?", |x| x.name.as_str())
        ),
        Support::CholCorr(d) => {
            format!(
                "CholCorr[{}]",
                model.dim(*d).map_or("?", |x| x.name.as_str())
            )
        }
        Support::CholCov(r, c) => {
            if r == c {
                format!(
                    "CholCov[{}]",
                    model.dim(*r).map_or("?", |x| x.name.as_str())
                )
            } else {
                format!(
                    "CholCov[{}, {}]",
                    model.dim(*r).map_or("?", |x| x.name.as_str()),
                    model.dim(*c).map_or("?", |x| x.name.as_str())
                )
            }
        }
        Support::Spd(d) => format!("Spd[{}]", model.dim(*d).map_or("?", |x| x.name.as_str())),
        Support::Finite(d) => format!("Finite[{}]", model.dim(*d).map_or("?", |x| x.name.as_str())),
        Support::UnitVector(d) => format!(
            "UnitVector[{}]",
            model.dim(*d).map_or("?", |x| x.name.as_str())
        ),
    }
}

const fn format_stage(stage: Stage) -> &'static str {
    match stage {
        Stage::Static => "Static",
        Stage::Data => "Data",
        Stage::Param => "Param",
        Stage::Draw => "Draw",
    }
}

const fn format_bijector_kind(kind: &BijectorKind) -> &'static str {
    match kind {
        BijectorKind::LowerExp { .. } => "Exp",
        BijectorKind::UpperNegExp { .. } => "NegExp",
        BijectorKind::IntervalLogit { .. } => "Logit",
        BijectorKind::Simplex { .. } => "Simplex",
        BijectorKind::OrderedExp { .. } => "OrderedExp",
        BijectorKind::PositiveOrdered { .. } => "PositiveOrdered",
        BijectorKind::ZeroSum { .. } => "ZeroSum",
        BijectorKind::CholCorr { .. } => "CholCorr",
        BijectorKind::SpdChol { .. } => "SpdChol",
        BijectorKind::Spd { .. } => "Spd",
        BijectorKind::UnitVector { .. } => "UnitVector",
        BijectorKind::Identity => "Id",
    }
}

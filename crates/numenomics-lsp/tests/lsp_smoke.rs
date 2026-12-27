//! Integration smoke tests for `numenomics-lsp`.

use numenomics_lsp::{
    LspServer, MAX_LSP_MESSAGE_BYTES, byte_offset_to_lsp_pos, read_lsp_frame, serve_io,
    write_lsp_frame,
};
use numenomics_syntax::format_source;
use serde_json::{Value, json};
use std::io::Cursor;

const SCHOOLS_URI: &str = "file:///models/schools.num";

const VALID_SCHOOLS: &str = r"model schools[School, Obs](
    school: index[School][Obs],
    y: real[Obs]
) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(5)
    sigma: positive ~ exponential(1)
    plate g in School {
        alpha[g] ~ normal(mu, tau)
    }
    plate i in Obs {
        observe y[i] ~ normal(alpha[school[i]], sigma)
    }
    emit school_mean = alpha
}
";

const UNGUARDED_HMM: &str = r"model bad_hmm[seq Time, State](
    pi: simplex[State],
    trans: simplex[State][State],
    mu: real[State],
    sigma: positive,
    y: real[Time]
) {
    plate t in Time {
        z[t]: finite[State] ~ categorical(trans[z[t - 1]])
        observe y[t] ~ normal(mu[z[t]], sigma)
    }
}
";

fn cursor_on(text: &str, needle: &str) -> (u32, u32) {
    let offset = text
        .find(needle)
        .unwrap_or_else(|| panic!("needle `{needle}` not found"));
    byte_offset_to_lsp_pos(text, u32::try_from(offset).expect("offset fits u32"))
}

fn find_diagnostics(msgs: &[Value]) -> &Vec<Value> {
    let notif = msgs
        .iter()
        .find(|m| {
            m.get("method").and_then(Value::as_str) == Some("textDocument/publishDiagnostics")
        })
        .expect("expected publishDiagnostics notification");
    notif["params"]["diagnostics"]
        .as_array()
        .expect("diagnostics must be array")
}

#[test]
#[allow(clippy::too_many_lines)]
fn lsp_initialize_diagnostics_format_hover_and_shutdown() {
    let mut server = LspServer::new();

    // 1. initialize
    let init_replies = server.handle_message(&json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": { "capabilities": {} }
    }));
    assert_eq!(init_replies.len(), 1);
    let caps = &init_replies[0]["result"]["capabilities"];
    assert_eq!(caps["textDocumentSync"], 1);
    assert_eq!(caps["hoverProvider"], true);
    assert_eq!(caps["documentFormattingProvider"], true);

    // 2. didOpen valid schools -> 0 diagnostics
    let open_replies = server.handle_message(&json!({
        "jsonrpc": "2.0",
        "method": "textDocument/didOpen",
        "params": {
            "textDocument": {
                "uri": SCHOOLS_URI,
                "languageId": "num",
                "version": 1,
                "text": VALID_SCHOOLS,
            }
        }
    }));
    assert!(
        find_diagnostics(&open_replies).is_empty(),
        "valid schools.num must emit 0 diagnostics"
    );

    // 3. hover on `alpha` reports Pass 4 automatic LogQuad / BlockDiag elimination
    let (alpha_line, alpha_char) = cursor_on(VALID_SCHOOLS, "alpha[g]");
    let hover_replies = server.handle_message(&json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "textDocument/hover",
        "params": {
            "textDocument": { "uri": SCHOOLS_URI },
            "position": { "line": alpha_line, "character": alpha_char },
        }
    }));
    assert_eq!(hover_replies.len(), 1);
    let alpha_md = hover_replies[0]["result"]["contents"]["value"]
        .as_str()
        .expect("expected markdown hover for alpha");
    assert!(
        alpha_md.contains("Pass 4")
            && alpha_md.contains("LogQuad")
            && alpha_md.contains("BlockDiag"),
        "expected Pass 4 LogQuad/BlockDiag elimination insight, got:\n{alpha_md}"
    );
    assert!(
        alpha_md.contains("Proved"),
        "expected Proved certificate status, got:\n{alpha_md}"
    );

    // hover on `tau` reports Pass 6 Exp bijector
    let (tau_line, tau_char) = cursor_on(VALID_SCHOOLS, "tau: positive");
    let tau_hover = server.handle_message(&json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "textDocument/hover",
        "params": {
            "textDocument": { "uri": SCHOOLS_URI },
            "position": { "line": tau_line, "character": tau_char },
        }
    }));
    let tau_md = tau_hover[0]["result"]["contents"]["value"]
        .as_str()
        .expect("expected markdown hover for tau");
    assert!(
        tau_md.contains("Pass 6 bijector: `Exp`"),
        "expected Exp bijector hover, got:\n{tau_md}"
    );

    // hover on `School` reports dim metadata
    let (dim_line, dim_char) = cursor_on(VALID_SCHOOLS, "School");
    let dim_hover = server.handle_message(&json!({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "textDocument/hover",
        "params": {
            "textDocument": { "uri": SCHOOLS_URI },
            "position": { "line": dim_line, "character": dim_char },
        }
    }));
    let dim_md = dim_hover[0]["result"]["contents"]["value"]
        .as_str()
        .expect("expected markdown hover for School");
    assert!(
        dim_md.contains("dim School: Set"),
        "expected dim kind hover, got:\n{dim_md}"
    );

    // 4. textDocument/formatting returns a single full-document TextEdit
    let messy = "model schools[School,Obs](school:index[School][Obs],y:real[Obs]){mu~normal(0,5)tau:positive~half_normal(5)}";
    server.handle_message(&json!({
        "jsonrpc": "2.0",
        "method": "textDocument/didChange",
        "params": {
            "textDocument": { "uri": SCHOOLS_URI, "version": 2 },
            "contentChanges": [{ "text": messy }],
        }
    }));
    let fmt_replies = server.handle_message(&json!({
        "jsonrpc": "2.0",
        "id": 5,
        "method": "textDocument/formatting",
        "params": {
            "textDocument": { "uri": SCHOOLS_URI },
            "options": { "tabSize": 4, "insertSpaces": true },
        }
    }));
    let edits = fmt_replies[0]["result"]
        .as_array()
        .expect("formatting result must be array");
    assert_eq!(edits.len(), 1);
    let expected = format_source(messy).expect("canonical format");
    assert_eq!(edits[0]["newText"].as_str(), Some(expected.as_str()));
    assert_eq!(edits[0]["range"]["start"]["line"], 0);
    assert_eq!(edits[0]["range"]["start"]["character"], 0);
    assert_eq!(
        edits[0]["range"]["end"]["character"],
        u32::try_from(messy.len()).expect("len fits u32")
    );

    // 5. didChange introducing unguarded HMM `z[t - 1]` emits N30 diagnostic + counterexample
    let hmm_replies = server.handle_message(&json!({
        "jsonrpc": "2.0",
        "method": "textDocument/didChange",
        "params": {
            "textDocument": { "uri": SCHOOLS_URI, "version": 3 },
            "contentChanges": [{ "text": UNGUARDED_HMM }],
        }
    }));
    let diags = find_diagnostics(&hmm_replies);
    let n30 = diags
        .iter()
        .find(|d| d.get("code").and_then(Value::as_str) == Some("N30"))
        .unwrap_or_else(|| panic!("expected N30 diagnostic, got: {diags:?}"));
    assert_eq!(n30["severity"], 1);
    assert_eq!(n30["data"]["code"], "N30");
    assert_eq!(n30["data"]["counterexample"]["Time"], 0);
    assert_eq!(n30["data"]["missing_fact"], "1 <= Time");

    // 6. shutdown & exit
    let shutdown_replies = server.handle_message(&json!({
        "jsonrpc": "2.0",
        "id": 6,
        "method": "shutdown",
    }));
    assert_eq!(shutdown_replies[0]["result"], Value::Null);
    assert!(server.is_shutdown());

    let exit_replies = server.handle_message(&json!({
        "jsonrpc": "2.0",
        "method": "exit",
    }));
    assert_eq!(exit_replies, Vec::<serde_json::Value>::new());
    assert!(server.should_exit());
}

#[test]
fn lsp_byte_offset_and_stdio_framing_roundtrip() {
    let text = "model m[A] {\n  // é\n  x ~ normal(0, 1)\n}\n";
    let (line, col) =
        byte_offset_to_lsp_pos(text, u32::try_from(text.find("x ~").unwrap()).unwrap());
    assert_eq!((line, col), (2, 2));

    let msg = json!({
        "jsonrpc": "2.0",
        "id": 42,
        "method": "shutdown",
    });
    let mut buf = Vec::new();
    write_lsp_frame(&mut buf, &msg).expect("write frame");
    let mut reader = Cursor::new(buf);
    let decoded = read_lsp_frame(&mut reader)
        .expect("read frame")
        .expect("message present");
    assert_eq!(decoded, msg);
    assert!(read_lsp_frame(&mut reader).expect("eof read").is_none());
}

#[test]
fn lsp_formatting_multiline_unicode_comments_and_idempotence() {
    let mut server = LspServer::new();
    let uri = "file:///models/unicode_fmt.num";
    // Intentional non-canonical spacing + Unicode `→` / `μ` + multi-line comment (no trailing newline).
    let unformatted = "model schools[School,Obs](school:index[School][Obs],y:real[Obs]){\n  // Prior for μ → center\n  mu~normal(0,5)\n  /* block comment: τ → scale */\n  tau:positive~half_normal(5)\n  plate g in School{alpha[g]~normal(mu,tau)}\n  plate i in Obs{observe y[i]~normal(alpha[school[i]],1)}\n} // end μ → Ω";

    let open_replies = server.handle_message(&json!({
        "jsonrpc": "2.0",
        "method": "textDocument/didOpen",
        "params": {
            "textDocument": {
                "uri": uri,
                "languageId": "num",
                "version": 1,
                "text": unformatted,
            }
        }
    }));
    assert!(
        find_diagnostics(&open_replies).is_empty(),
        "valid model with Unicode comments must emit 0 diagnostics"
    );

    let first_fmt = server.handle_message(&json!({
        "jsonrpc": "2.0",
        "id": 10,
        "method": "textDocument/formatting",
        "params": { "textDocument": { "uri": uri } }
    }));
    let first_edits = first_fmt[0]["result"]
        .as_array()
        .expect("formatting edits must be array");
    assert_eq!(first_edits.len(), 1);
    let edit = &first_edits[0];
    let last_line = unformatted.lines().last().expect("last line");
    let expected_end_utf16 = u32::try_from(last_line.encode_utf16().count()).expect("utf16 len");
    let expected_end_line =
        u32::try_from(unformatted.lines().count() - 1).expect("line count fits u32");
    assert_eq!(edit["range"]["start"]["line"], 0);
    assert_eq!(edit["range"]["start"]["character"], 0);
    assert_eq!(edit["range"]["end"]["line"], expected_end_line);
    assert_eq!(edit["range"]["end"]["character"], expected_end_utf16);
    assert_ne!(
        expected_end_utf16,
        u32::try_from(last_line.len()).expect("byte len"),
        "Unicode end character must count UTF-16 code units, not UTF-8 bytes"
    );

    let formatted_once = edit["newText"].as_str().expect("newText string").to_owned();
    assert_eq!(formatted_once, format_source(unformatted).expect("format"));

    // Formatting the canonical output must be idempotent (no-op edit list).
    server.handle_message(&json!({
        "jsonrpc": "2.0",
        "method": "textDocument/didChange",
        "params": {
            "textDocument": { "uri": uri, "version": 2 },
            "contentChanges": [{ "text": formatted_once }],
        }
    }));
    let second_fmt = server.handle_message(&json!({
        "jsonrpc": "2.0",
        "id": 11,
        "method": "textDocument/formatting",
        "params": { "textDocument": { "uri": uri } }
    }));
    let second_edits = second_fmt[0]["result"]
        .as_array()
        .expect("second formatting edits must be array");
    assert!(
        second_edits.is_empty(),
        "second formatting pass must be idempotent no-op, got: {second_edits:?}"
    );
    assert_eq!(
        format_source(&formatted_once).expect("reformat"),
        formatted_once
    );
}

#[test]
fn repeated_hovers_reuse_the_compiled_plan() {
    let mut server = LspServer::new();
    let mut hover = |text: &str, needle: &str| {
        server.handle_message(&json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didChange",
            "params": {
                "textDocument": { "uri": SCHOOLS_URI },
                "contentChanges": [{ "text": text }],
            }
        }));
        let (line, character) = cursor_on(text, needle);
        let replies = server.handle_message(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "textDocument/hover",
            "params": {
                "textDocument": { "uri": SCHOOLS_URI },
                "position": { "line": line, "character": character },
            }
        }));
        let markdown = replies[0]["result"]["contents"]["value"]
            .as_str()
            .expect("hover markdown")
            .to_owned();
        let plans = server.plan_cache();
        (markdown, plans.hits(), plans.misses())
    };

    let (first, hits, misses) = hover(VALID_SCHOOLS, "alpha[g]");
    assert!(
        first.contains("Automatically eliminated by Pass 4"),
        "{first}"
    );
    assert_eq!((hits, misses), (0, 1));

    let (again, hits, misses) = hover(VALID_SCHOOLS, "alpha[g]");
    assert_eq!(again, first);
    assert_eq!((hits, misses), (1, 1));
    let (tau, hits, misses) = hover(VALID_SCHOOLS, "tau:");
    assert!(tau.contains("Pass 6 bijector: `Exp`"), "{tau}");
    assert_eq!((hits, misses), (2, 1));

    // A dimension hover needs no plan, and an edit compiles anew.
    let (_, hits, misses) = hover(VALID_SCHOOLS, "School");
    assert_eq!((hits, misses), (2, 1));
    let edited = VALID_SCHOOLS.replace("normal(0, 5)", "normal(0, 10)");
    let (_, hits, misses) = hover(&edited, "alpha[g]");
    assert_eq!((hits, misses), (2, 2));
}

#[test]
fn lsp_recovers_from_malformed_json_and_rejects_oversized_content_length_issue_252() {
    // 1. Invalid JSON body -> replies with JSON-RPC -32700 and stays alive for subsequent requests.
    let bad_body = b"{not valid json!!!";
    let init = serde_json::to_vec(&json!({
        "jsonrpc": "2.0",
        "id": 7,
        "method": "initialize",
        "params": { "capabilities": {} },
    }))
    .unwrap();
    let exit_msg = serde_json::to_vec(&json!({
        "jsonrpc": "2.0",
        "method": "exit",
    }))
    .unwrap();
    let mut input = Vec::new();
    input.extend_from_slice(format!("Content-Length: {}\r\n\r\n", bad_body.len()).as_bytes());
    input.extend_from_slice(bad_body);
    input.extend_from_slice(format!("Content-Length: {}\r\n\r\n", init.len()).as_bytes());
    input.extend_from_slice(&init);
    input.extend_from_slice(format!("Content-Length: {}\r\n\r\n", exit_msg.len()).as_bytes());
    input.extend_from_slice(&exit_msg);

    let mut out = Vec::new();
    serve_io(&mut Cursor::new(input), &mut out).expect("serve_io must recover from invalid JSON");

    let mut out_reader = Cursor::new(out);
    let first = read_lsp_frame(&mut out_reader)
        .expect("read parse error frame")
        .expect("parse error reply present");
    assert_eq!(first["error"]["code"], -32700);
    assert_eq!(first["id"], Value::Null);

    let second = read_lsp_frame(&mut out_reader)
        .expect("read initialize reply after recovery")
        .expect("initialize reply present");
    assert_eq!(second["id"], 7);
    assert!(second["result"]["capabilities"].is_object());

    // 2. Huge Content-Length -> rejected cleanly with -32600 without allocating 2 GB.
    let huge = format!("Content-Length: {}\r\n\r\n{{}}", MAX_LSP_MESSAGE_BYTES + 1);
    let mut out_huge = Vec::new();
    serve_io(&mut Cursor::new(huge.as_bytes()), &mut out_huge)
        .expect("oversized Content-Length must fail cleanly without OOM");
    let mut huge_reader = Cursor::new(out_huge);
    let err_reply = read_lsp_frame(&mut huge_reader)
        .expect("read protocol error frame")
        .expect("protocol error reply present");
    assert_eq!(err_reply["error"]["code"], -32600);

    // 3. Direct read_lsp_frame rejects huge Content-Length as InvalidData without allocating.
    let mut raw_huge = Cursor::new(b"Content-Length: 2000000000\r\n\r\n{}".as_slice());
    let err = read_lsp_frame(&mut raw_huge).expect_err("must reject 2GB Content-Length");
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);

    // 4. Deeply nested .num source in didOpen returns N01 diagnostic without crashing.
    let deep = format!(
        "model m[A](y: real[A]) {{ mu ~ normal({}0{}, 1)\n plate i in A {{ observe y[i] ~ normal(mu, 1) }} }}",
        "(".repeat(5_000),
        ")".repeat(5_000)
    );
    let mut server = LspServer::new();
    let replies = server.handle_message(&json!({
        "jsonrpc": "2.0",
        "method": "textDocument/didOpen",
        "params": {
            "textDocument": {
                "uri": "file:///models/deep.num",
                "languageId": "num",
                "version": 1,
                "text": deep,
            }
        }
    }));
    let diags = find_diagnostics(&replies);
    assert!(
        diags.iter().any(|d| d["code"] == "N01"),
        "expected N01 diagnostic on 5000 nested parens, got: {diags:?}"
    );
}

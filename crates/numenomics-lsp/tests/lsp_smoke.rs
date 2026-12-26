//! Integration smoke tests for `numenomics-lsp`.

use numenomics_lsp::{LspServer, byte_offset_to_lsp_pos, read_lsp_frame, write_lsp_frame};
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

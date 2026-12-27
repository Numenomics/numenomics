//! Compiler errors located in their source text: stable `N..` code, 1-based `line:col`.

use numenomics_model::{CheckError, CheckErrorKind, SourceSpan};
use numenomics_syntax::{CompileError, ParseError};
use serde_json::{Map, Value, json};

/// One located compiler error.
struct Diagnostic<'a> {
    code: &'static str,
    kind: String,
    span: SourceSpan,
    message: &'a str,
    /// Structured counterexample fields of the check, without its `status`.
    evidence: Map<String, Value>,
}

/// Renders `err` as one `<label>:<line>:<col>: <code> <kind>: <message>` line per diagnostic.
pub(crate) fn render(label: &str, source: &str, err: &CompileError) -> String {
    let (_, diagnostics) = collect(err);
    diagnostics
        .iter()
        .map(|d| {
            let (line, col) = line_col(source, d.span.start as usize);
            format!("{label}:{line}:{col}: {} {}: {}", d.code, d.kind, d.message)
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// The `check --json` failure document: `ok`, `stage`, and located `diagnostics`.
pub(crate) fn to_json(source: &str, err: &CompileError) -> Value {
    let (stage, diagnostics) = collect(err);
    let entries: Vec<Value> = diagnostics
        .into_iter()
        .map(|d| {
            let (line, col) = line_col(source, d.span.start as usize);
            let (end_line, end_col) = line_col(source, d.span.end as usize);
            let mut entry = d.evidence;
            entry.extend([
                ("code".to_owned(), json!(d.code)),
                ("kind".to_owned(), json!(d.kind)),
                ("message".to_owned(), json!(d.message)),
                ("line".to_owned(), json!(line)),
                ("col".to_owned(), json!(col)),
                ("end_line".to_owned(), json!(end_line)),
                ("end_col".to_owned(), json!(end_col)),
                (
                    "span".to_owned(),
                    json!(format!("{line}:{col}-{end_line}:{end_col}")),
                ),
            ]);
            Value::Object(entry)
        })
        .collect();
    json!({ "ok": false, "stage": stage, "diagnostics": entries })
}

fn collect(err: &CompileError) -> (&'static str, Vec<Diagnostic<'_>>) {
    let frontend = |code, kind: &str, span, message| Diagnostic {
        code,
        kind: kind.to_owned(),
        span,
        message,
        evidence: Map::new(),
    };
    match err {
        CompileError::Parse(ParseError::Lex(e)) => (
            "parse",
            vec![frontend("N00", "LexError", e.span, &e.message)],
        ),
        CompileError::Parse(ParseError::Syntax { span, message }) => (
            "parse",
            vec![frontend("N01", "SyntaxError", *span, message)],
        ),
        CompileError::Lower(e) => (
            "lower",
            vec![frontend("N02", "LowerError", e.span, &e.message)],
        ),
        CompileError::Check(errors) => (
            "check",
            errors
                .iter()
                .map(|e| Diagnostic {
                    code: check_code(e.kind),
                    kind: e.kind.to_string(),
                    span: e.span,
                    message: &e.message,
                    evidence: counterexample(e),
                })
                .collect(),
        ),
    }
}

fn counterexample(err: &CheckError) -> Map<String, Value> {
    let raw = err.counterexample_json.as_deref().unwrap_or("{}");
    let mut fields: Map<String, Value> = serde_json::from_str(raw).unwrap_or_default();
    fields.remove("status");
    fields
}

/// Code of each Pass 0 error, as listed by `numenomics doc diagnostics`.
const fn check_code(kind: CheckErrorKind) -> &'static str {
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

/// 1-based line and character column of byte `offset`, clamped to the end of `source`.
fn line_col(source: &str, offset: usize) -> (usize, usize) {
    let head = &source.as_bytes()[..offset.min(source.len())];
    let line_start = head
        .iter()
        .rposition(|&b| b == b'\n')
        .map_or(0, |newline| newline + 1);
    let line = head.split(|&b| b == b'\n').count();
    // Every UTF-8 character has exactly one byte that is not a continuation byte.
    let col = 1 + head[line_start..]
        .iter()
        .filter(|&&b| b & 0xC0 != 0x80)
        .count();
    (line, col)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::doc::doc_json;
    use numenomics_syntax::{ModuleRegistry, compile_source};

    fn first(source: &str) -> Value {
        let err = compile_source(source, &ModuleRegistry::new(), None).expect_err("must fail");
        to_json(source, &err)["diagnostics"][0].clone()
    }

    #[test]
    fn line_col_counts_characters_from_one() {
        let text = "aé\nτb";
        assert_eq!(line_col(text, 0), (1, 1));
        assert_eq!(line_col(text, 3), (1, 3));
        assert_eq!(line_col(text, 4), (2, 1));
        assert_eq!(line_col(text, 6), (2, 2));
        assert_eq!(line_col(text, 999), (2, 3));
    }

    #[test]
    fn every_stage_reports_a_code_and_the_offending_line() {
        let lex = first("model m() {\n    mu ~ normal(0, 1) $\n}\n");
        assert_eq!((&lex["code"], &lex["line"]), (&json!("N00"), &json!(2)));
        assert_eq!(lex["col"], 23, "{lex}");

        let syntax = first("model m() {\n    mu ~ ~ normal(0, 1)\n}\n");
        assert_eq!(syntax["code"], "N01");
        assert_eq!(syntax["line"], 2);

        let lower = first("model m() {\n    mu ~ normal(nope, 1)\n}\n");
        assert_eq!(lower["line"], 2, "{lower}");
        assert!(lower["code"].as_str().is_some_and(|c| c.starts_with('N')));

        let guard = first(
            "model h[seq Time, State](trans: real[State, State], y: real[Time]) {\n    plate t in Time {\n        \
             z[t]: finite[State] ~ categorical_logit(trans[z[t - 1]])\n        observe y[t] ~ normal(0, 1)\n    }\n}\n",
        );
        assert_eq!(guard["code"], "N30", "{guard}");
        assert_eq!(guard["line"], 3);
        assert_eq!(guard["counterexample"]["Time"], 0);
        assert!(guard.get("status").is_none());
    }

    #[test]
    fn check_errors_carry_the_documented_codes() {
        // N10: numeric read of a set index. N11: broadcasting across dims. N16: unused plate.
        let cases = [
            (
                "N10",
                "model m[G](y: real[G]) {\n    mu ~ normal(0, 1)\n    plate g in G {\n        \
                 observe y[g] ~ normal(select(g == 0, mu, 0), 1)\n    }\n}\n",
                4,
            ),
            (
                "N11",
                "model m[A, B](x: real[A], w: real[B]) {\n    mu ~ normal(0, 1)\n    v = x + w\n    \
                 plate a in A {\n        observe x[a] ~ normal(mu, 1)\n    }\n}\n",
                3,
            ),
            (
                "N16",
                "model m[A](y: real) {\n    mu ~ normal(0, 1)\n    plate a in A {\n        \
                 observe y ~ normal(mu, 1)\n    }\n}\n",
                4,
            ),
        ];
        let documented = doc_json(Some("diagnostics")).expect("topic")["content"].to_string();
        for (code, source, line) in cases {
            let got = first(source);
            assert_eq!(got["code"], code, "{got}");
            assert_eq!(got["line"], line, "{got}");
            let kind = got["kind"].as_str().expect("kind");
            let row = documented.find(&format!("{code}   {kind}"));
            assert!(row.is_some(), "{code} {kind} is not in `doc diagnostics`");
        }
    }

    #[test]
    fn rendered_text_points_at_the_source() {
        let source = "model m() {\n    mu ~ normal(nope, 1)\n}\n";
        let err = compile_source(source, &ModuleRegistry::new(), None).expect_err("must fail");
        let text = render("m.num", source, &err);
        assert!(text.starts_with("m.num:2:"), "{text}");
        assert!(!text.contains("file#0"), "{text}");
    }
}

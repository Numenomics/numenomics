//! Thin stdio binary wrapper invoking [`numenomics_lsp::serve_stdio`].

#![forbid(unsafe_code)]

use std::process::ExitCode;

fn main() -> ExitCode {
    match numenomics_lsp::serve_stdio() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("numenomics-lsp: {err}");
            ExitCode::FAILURE
        }
    }
}

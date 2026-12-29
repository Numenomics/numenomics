//! Thin stdio binary wrapper invoking [`numenomics_lsp::serve_stdio_exit_code`].

#![forbid(unsafe_code)]

use std::process::ExitCode;

fn print_help() {
    println!(
        "numenomics-lsp {}\n\
         Language Server Protocol (LSP) server for Numenomics `.num` models over stdio.\n\n\
         USAGE:\n\
         \x20   numenomics-lsp [OPTIONS]\n\n\
         OPTIONS:\n\
         \x20   -h, --help       Print help information\n\
         \x20   -V, --version    Print version information",
        env!("CARGO_PKG_VERSION")
    );
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [] => {}
        [flag] if flag == "--help" || flag == "-h" => {
            print_help();
            return ExitCode::SUCCESS;
        }
        [flag] if flag == "--version" || flag == "-V" => {
            println!("numenomics-lsp {}", env!("CARGO_PKG_VERSION"));
            return ExitCode::SUCCESS;
        }
        other => {
            eprintln!(
                "numenomics-lsp: unexpected argument(s): {} (run `numenomics-lsp --help` for usage)",
                other.join(" ")
            );
            return ExitCode::FAILURE;
        }
    }

    match numenomics_lsp::serve_stdio_exit_code() {
        Ok(0) => ExitCode::SUCCESS,
        Ok(code) => ExitCode::from(code),
        Err(err) => {
            eprintln!("numenomics-lsp: {err}");
            ExitCode::FAILURE
        }
    }
}

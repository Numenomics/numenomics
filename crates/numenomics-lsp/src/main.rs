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
         \x20       --stdio                     Communicate over standard input/output (default)\n\
         \x20       --clientProcessId <PID>     Optional parent LSP client process ID (accepted for compatibility)\n\
         \x20   -h, --help                      Print help information\n\
         \x20   -V, --version                   Print version information",
        env!("CARGO_PKG_VERSION")
    );
}

enum CliAction {
    Serve,
    Exit(ExitCode),
}

fn parse_cli_args(args: &[String]) -> CliAction {
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => {
                print_help();
                return CliAction::Exit(ExitCode::SUCCESS);
            }
            "--version" | "-V" => {
                println!("numenomics-lsp {}", env!("CARGO_PKG_VERSION"));
                return CliAction::Exit(ExitCode::SUCCESS);
            }
            "--stdio" => {
                i += 1;
            }
            "--clientProcessId" => {
                let Some(pid) = args.get(i + 1) else {
                    eprintln!("numenomics-lsp: missing value for `--clientProcessId`");
                    return CliAction::Exit(ExitCode::FAILURE);
                };
                if pid.is_empty() || pid.starts_with('-') {
                    eprintln!("numenomics-lsp: invalid value `{pid}` for `--clientProcessId`");
                    return CliAction::Exit(ExitCode::FAILURE);
                }
                i += 2;
            }
            arg if arg.starts_with("--clientProcessId=") => {
                let pid = &arg["--clientProcessId=".len()..];
                if pid.is_empty() {
                    eprintln!("numenomics-lsp: missing value for `--clientProcessId=`");
                    return CliAction::Exit(ExitCode::FAILURE);
                }
                i += 1;
            }
            other => {
                eprintln!(
                    "numenomics-lsp: unexpected argument `{other}` (run `numenomics-lsp --help` for usage)"
                );
                return CliAction::Exit(ExitCode::FAILURE);
            }
        }
    }
    CliAction::Serve
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let CliAction::Exit(code) = parse_cli_args(&args) {
        return code;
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

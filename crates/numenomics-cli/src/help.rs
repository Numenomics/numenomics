//! `--help` text: one table drives the overview and every `numenomics <command> --help`.

use std::fmt::Write as _;

struct CommandHelp {
    name: &'static str,
    about: &'static str,
    /// Everything after the command name.
    synopsis: &'static str,
    options: &'static [(&'static str, &'static str)],
}

const JSON: (&str, &str) = ("--json", "Print one JSON document");
const MODEL: (&str, &str) = ("--model <name>", "Entry model when the file has several");
const DATA: (&str, &str) = (
    "--data <data.json|csv|tsv|parquet>",
    "Dimension sizes and data values (JSON, CSV, TSV, or Parquet)",
);
const CHAINS: (&str, &str) = ("--chains <N>", "Number of Markov chains");
const WARMUP: (&str, &str) = ("--warmup <N>", "Warmup iterations per chain");
const DRAWS: (&str, &str) = ("--draws <N>", "Draws per chain after warmup");
const SEED: (&str, &str) = ("--seed <S>", "Random seed");
const ABLATE_PASS: (&str, &str) = (
    "--ablate-pass <name>",
    "Disable a named compiler pass (repeatable; valid: fp_stabilize, hmm, logquad, dense_gp, kronecker_gp, dynamic_block, markov, conjugate, thin_qr, helmert_collapse, helmert_zero_mean, partial_center, non_center, affine_peel, hoist_inv_div, sparse_rows, batched_mv_normal, check_elision)",
);

const COMMANDS: &[CommandHelp] = &[
    CommandHelp {
        name: "doc",
        about: "Print the built-in language and toolchain reference",
        synopsis: "[topic] [--json]",
        options: &[JSON],
    },
    CommandHelp {
        name: "check",
        about: "Parse a model and run the static checks",
        synopsis: "<file.num> [--model <name>] [--json]",
        options: &[MODEL, JSON],
    },
    CommandHelp {
        name: "fmt",
        about: "Format `.num` source",
        synopsis: "<file.num|dir|->... [--stdin] [--check] [--write] [--json]",
        options: &[
            ("--stdin", "Read source from standard input (same as `-`)"),
            (
                "--check",
                "Fail if any file is not formatted; write nothing",
            ),
            ("--write", "Rewrite files in place"),
            JSON,
        ],
    },
    CommandHelp {
        name: "explain",
        about: "Show which rewrite passes fire, and why",
        synopsis: "<file.num> [--model <name>] [--data <data.json|csv|tsv|parquet>] [--optimize <0..7>] [--ablate-pass <name>] [--mermaid] [--plan-json] [--json]",
        options: &[
            MODEL,
            DATA,
            ("--optimize <0..7>", "Last pass to run (default 6)"),
            ABLATE_PASS,
            ("--mermaid", "Print a Mermaid flowchart of the rewrites"),
            (
                "--plan-json",
                "Emit a Lean plan_validator inference-plan/v3 JSON document without running MCMC",
            ),
            JSON,
        ],
    },
    CommandHelp {
        name: "plan",
        about: "Emit a declarative inference-plan/v3 or contract-program/v3 JSON plan (0 ns runtime cost)",
        synopsis: "<file.num> [--model <name>] [--data <data.json|csv|tsv|parquet>] [--optimize <0..7>] [--ablate-pass <name>] [--chains N] [--engine cascade|nuts] [--mode cascade|nuts] [--output-contract independent-batch|integral-estimate] [--evidence] [--kernel hmc|adaptive-walnuts|mams] [--format plan|contract|rewrite-pair] [--contract] [--rewrite-pair] [--json]",
        options: &[
            MODEL,
            DATA,
            ("--optimize <0..7>", "Last pass to run (default 6)"),
            ABLATE_PASS,
            CHAINS,
            (
                "--engine <mode>",
                "Target engine: cascade (default) or nuts",
            ),
            ("--mode <mode>", "Alias for --engine"),
            (
                "--output-contract <c>",
                "Output contract: independent-batch (default) or integral-estimate",
            ),
            (
                "--evidence",
                "Shorthand for --output-contract integral-estimate (emits BridgeLogZ)",
            ),
            (
                "--kernel <kind>",
                "Sampler kernel tag: hmc, adaptive-walnuts (default), or mams",
            ),
            (
                "--format <fmt>",
                "Output schema: plan (default), contract, or rewrite-pair",
            ),
            ("--contract", "Shorthand for --format contract"),
            ("--rewrite-pair", "Shorthand for --format rewrite-pair"),
            JSON,
        ],
    },
    CommandHelp {
        name: "bench",
        about: "Time gradients before and after the certified rewrites",
        synopsis: "<file.num> --data <data.json|csv|tsv|parquet> [--model <name>] [--ablate-pass <name>] [--iters N] [--card] [--svg <path>] [--json]",
        options: &[
            DATA,
            MODEL,
            ABLATE_PASS,
            ("--iters <N>", "Timed gradient evaluations (default 200)"),
            ("--card", "Print the receipt card (default)"),
            ("--svg <path>", "Also write the card as SVG"),
            JSON,
        ],
    },
    CommandHelp {
        name: "sample",
        about: "Draw from the posterior (Cascade by default)",
        synopsis: "<file.num> --data <data.json|csv|tsv|parquet> [--model <name>] [--ablate-pass <name>] [--engine cascade|nuts|pathfinder|laplace|optimize] [--mode cascade|nuts|pathfinder|laplace|optimize] [--chains N] [--warmup N] [--draws N] [--target-ess N] [--target-ess-mode discard-and-double|independent-pilot|bounded-geometric] [--topology auto|single-chain|lockstep-w4|gpu-many-chain] [--seed S] [--save-fit <path.numfit>] [--plan-json] [--json]",
        options: &[
            DATA,
            MODEL,
            ABLATE_PASS,
            (
                "--engine <mode>",
                "Inference engine: cascade (default), nuts, pathfinder, laplace, or optimize",
            ),
            (
                "--mode <mode>",
                "Alias for --engine (cascade, nuts, pathfinder, laplace, optimize)",
            ),
            CHAINS,
            WARMUP,
            DRAWS,
            (
                "--target-ess <N>",
                "Enable zero-bias adaptive-horizon sampling targeting min ESS >= N (>= 100, e.g. 400)",
            ),
            (
                "--target-ess-mode <mode>",
                "Extension mode for --target-ess: discard-and-double (default), independent-pilot, or bounded-geometric",
            ),
            (
                "--topology <topo>",
                "Execution topology for --target-ess: auto (default), single-chain, lockstep-w4, or gpu-many-chain",
            ),
            SEED,
            (
                "--save-fit <path.numfit>",
                "Save all draws for loo, priorsense and predict",
            ),
            (
                "--plan-json",
                "Emit a Lean plan_validator inference-plan/v3 JSON document without running MCMC",
            ),
            JSON,
        ],
    },
    CommandHelp {
        name: "optimize",
        about: "Compute MAP / penalized-MLE point estimate via L-BFGS",
        synopsis: "<file.num> --data <data.json|csv|tsv|parquet> [--model <name>] [--jacobian|--no-jacobian] [--max-iters N] [--grad-tol TOL] [--seed S] [--json]",
        options: &[
            DATA,
            MODEL,
            (
                "--jacobian",
                "Include Pass 6 support Jacobian for unconstrained MAP mode (default)",
            ),
            (
                "--no-jacobian",
                "Omit Pass 6 support Jacobian for constrained penalized MLE",
            ),
            ("--max-iters <N>", "Maximum L-BFGS iterations (default 500)"),
            (
                "--grad-tol <TOL>",
                "Gradient norm convergence tolerance (default 1e-8)",
            ),
            SEED,
            JSON,
        ],
    },
    CommandHelp {
        name: "laplace",
        about: "Compute Laplace Gaussian approximation at the MAP mode",
        synopsis: "<file.num> --data <data.json|csv|tsv|parquet> [--model <name>] [--draws N] [--max-iters N] [--grad-tol TOL] [--seed S] [--save-fit <path.numfit>] [--json]",
        options: &[
            DATA,
            MODEL,
            ("--draws <N>", "Number of Gaussian draws (default 1000)"),
            ("--max-iters <N>", "Maximum L-BFGS iterations (default 500)"),
            (
                "--grad-tol <TOL>",
                "Gradient norm convergence tolerance (default 1e-8)",
            ),
            SEED,
            (
                "--save-fit <path.numfit>",
                "Save Laplace draws as a .numfit artifact",
            ),
            JSON,
        ],
    },
    CommandHelp {
        name: "pathfinder",
        about: "Run multi-path Pathfinder with PSIS importance resampling",
        synopsis: "<file.num> --data <data.json|csv|tsv|parquet> [--model <name>] [--paths N] [--draws N] [--draws-per-path N] [--max-evals-per-path N] [--seed S] [--save-fit <path.numfit>] [--json]",
        options: &[
            DATA,
            MODEL,
            (
                "--paths <N>",
                "Number of independent Pathfinder paths (default 4)",
            ),
            (
                "--draws <N>",
                "Number of PSIS-resampled draws (default 1000)",
            ),
            (
                "--draws-per-path <N>",
                "Candidate draws per path before PSIS (default auto)",
            ),
            (
                "--max-evals-per-path <N>",
                "Evaluation budget per path (default auto)",
            ),
            SEED,
            (
                "--save-fit <path.numfit>",
                "Save Pathfinder draws as a .numfit artifact",
            ),
            JSON,
        ],
    },
    CommandHelp {
        name: "predict",
        about: "Predict new data from a saved fit",
        synopsis: "<fit.numfit> --newdata <data.json|csv|tsv|parquet> [--kind linpred|epred|predict] [--allow-new-levels|--no-allow-new-levels] [--seed S] [--json]",
        options: &[
            (
                "--newdata <data.json|csv|tsv|parquet>",
                "Dimension sizes and covariates to predict at (JSON, CSV, TSV, or Parquet)",
            ),
            ("--kind <kind>", "linpred, epred, or predict (default)"),
            (
                "--allow-new-levels",
                "Draw effects of unseen groups from their prior (default)",
            ),
            ("--no-allow-new-levels", "Fail on unseen groups"),
            SEED,
            JSON,
        ],
    },
    CommandHelp {
        name: "loo",
        about: "Estimate out-of-sample fit with PSIS-LOO and WAIC",
        synopsis: "<fit.numfit> --data <data.json|csv|tsv|parquet> [--json]",
        options: &[DATA, JSON],
    },
    CommandHelp {
        name: "loo-compare",
        about: "Compare fitted models by PSIS-LOO ELPD and stacking weights",
        synopsis: "<fit1.numfit> <fit2.numfit>... [--data <data.json|csv|tsv|parquet>] [--names <a,b,...>] [--loos <loos.json>] [--json]",
        options: &[
            DATA,
            (
                "--names <a,b,...>",
                "Comma-separated labels matching the positional inputs",
            ),
            (
                "--loos <loos.json>",
                "Compare precomputed named LOO results from one JSON object",
            ),
            JSON,
        ],
    },
    CommandHelp {
        name: "priorsense",
        about: "Test how sensitive the posterior is to prior and likelihood",
        synopsis: "<fit.numfit> --data <data.json|csv|tsv|parquet> [--alpha 1.05] [--json]",
        options: &[
            DATA,
            (
                "--alpha <a>",
                "Power-scaling exponent, above 1 (default 1.05)",
            ),
            JSON,
        ],
    },
    CommandHelp {
        name: "sbc",
        about: "Check calibration of the sampler by simulation",
        synopsis: "<file.num> --data <data.json|csv|tsv|parquet> [--model <name>] [--mode prior|posterior] [--primed <bounds.json>] [--sims N] [--chains N] [--warmup N] [--draws N] [--seed S] [--cache-dir <dir>] [--no-cache] [--json]",
        options: &[
            DATA,
            MODEL,
            (
                "--mode <mode>",
                "prior (default), or posterior around the observed data",
            ),
            ("--posterior", "Same as `--mode posterior`"),
            (
                "--primed <bounds.json>",
                "Truncate the priors to {\"param\": [lo, hi]} (prior mode)",
            ),
            ("--sims <N>", "Number of simulations (default 24)"),
            CHAINS,
            WARMUP,
            DRAWS,
            SEED,
            (
                "--cache-dir <dir>",
                "Report cache (default $XDG_CACHE_HOME/numenomics/sbc, else ~/.cache/numenomics/sbc)",
            ),
            (
                "--no-cache",
                "Recompute, and neither read nor write the cache",
            ),
            JSON,
        ],
    },
    CommandHelp {
        name: "audit",
        about: "Replay certificates and compare densities with the reference interpreter",
        synopsis: "<file.num> --data <data.json|csv|tsv|parquet> [--model <name>] [--receipt] [--ndjson] [--ledger <path.json>] [--json]",
        options: &[
            DATA,
            MODEL,
            ("--receipt", "Print the verification receipt"),
            ("--ndjson", "Print the receipt as newline-delimited JSON"),
            (
                "--ledger <path.json>",
                "Reconcile assumptions with a ledger file",
            ),
            JSON,
        ],
    },
    CommandHelp {
        name: "bisect",
        about: "Audit every optimization level and name the first bad pass",
        synopsis: "<file.num> --data <data.json|csv|tsv|parquet> [--model <name>] [--json]",
        options: &[DATA, MODEL, JSON],
    },
    CommandHelp {
        name: "import-stan",
        about: "Translate Stan or brms source to `.num`",
        synopsis: "<file.stan> [-o|--out <file.num>] [--model <name>] [--module <name>] [--json]",
        options: &[
            (
                "-o, --out <file.num>",
                "Write translated `.num` source to a file (default stdout)",
            ),
            (
                "--model <name>",
                "Name of the new model (default imported_model)",
            ),
            ("--module <name>", "Module header of the new file"),
            JSON,
        ],
    },
    CommandHelp {
        name: "sbi",
        about: "Simulation-based inference (`fit`, `verify`, `sample`, `log-prob`, `compare`, `diagnose`, `verify-policy`, `escalate`)",
        synopsis: "<fit|verify|sample|log-prob|compare|diagnose|verify-policy|escalate> [--data <path.json>] [--artifact <model.numsbi.json>] [--policy <policy.json>] [--input <inputs.json>] [--obs <obs.json>] [--theta <theta.json>] [--out <path>] [--schema <dense|set|nested-set|sequence>] [--draws <N>] [--prior-shift <ratios.json>] [--alpha-ood <A>] [--epochs <N>] [--hidden <N>] [--batch-size <N>] [--model-id <id>] [--artifact-id <id>] [--simulator-version <ver>] [--seed <S>] [--json]",
        options: &[
            (
                "--data <path.json>",
                "Training dataset (`sbi fit`) or candidate models dataset (`sbi compare`)",
            ),
            (
                "--artifact <path>",
                "Path to a `.numsbi/v1` artifact (also accepted positionally)",
            ),
            (
                "--policy <path>",
                "Path to an `sbi-policy/v1` descriptor for `sbi verify-policy` (also positional)",
            ),
            (
                "--input <path>",
                "Path to escalation inputs JSON for `sbi escalate` (also positional)",
            ),
            ("--obs <obs.json>", "Observed dataset `y` JSON file"),
            (
                "--theta <theta.json>",
                "Query parameter vector or batch for `sbi log-prob`",
            ),
            (
                "-o, --out <path>",
                "Output path for `.numsbi/v1` artifact (`fit`) or CSV/JSON draws (`sample`)",
            ),
            (
                "--schema <kind>",
                "Observation schema: dense, set, nested-set, or sequence",
            ),
            ("--draws <N>", "Number of posterior draws (default 1000)"),
            (
                "--prior-shift <path>",
                "JSON `{candidates, log_ratios}` for HZ-PSIS prior-shift resampling",
            ),
            (
                "--alpha-ood <A>",
                "Conformal all-OOD significance level in [0, 1) (default 0.05)",
            ),
            ("--epochs <N>", "Maximum neural training epochs override"),
            ("--hidden <N>", "Hidden layer width override"),
            ("--batch-size <N>", "Mini-batch size override"),
            (
                "--model-id <id>",
                "Model identifier recorded in `.numsbi/v1` provenance",
            ),
            (
                "--artifact-id <id>",
                "Artifact identifier recorded in `.numsbi/v1` provenance",
            ),
            (
                "--simulator-version <ver>",
                "Simulator version recorded in `.numsbi/v1` provenance",
            ),
            SEED,
            JSON,
        ],
    },
    CommandHelp {
        name: "mcp",
        about: "Serve JSON-RPC 2.0 MCP tools over stdio",
        synopsis: "",
        options: &[],
    },
];

/// Help for all commands.
pub(crate) fn overview() -> String {
    let mut out = String::from(
        "numenomics — unified CLI for the Numenomics PPL\n\n\
         USAGE:\n    numenomics <COMMAND> [OPTIONS]\n\nCOMMANDS:\n",
    );
    for command in COMMANDS {
        let _ = writeln!(out, "    {:<12}{}", command.name, command.about);
    }
    out.push_str(
        "\nOPTIONS:\n    -h, --help      Print help; `numenomics <COMMAND> --help` lists its options\n    \
         -V, --version   Print the version\n\nSYNOPSIS:\n",
    );
    for command in COMMANDS {
        let _ = writeln!(
            out,
            "{}",
            format!("    numenomics {} {}", command.name, command.synopsis).trim_end()
        );
    }
    out
}

/// Help for one command, or `None` if there is no command `name`.
pub(crate) fn command(name: &str) -> Option<String> {
    let entry = COMMANDS.iter().find(|c| c.name == name)?;
    let mut out = format!("{}\n\nUSAGE:\n", entry.about);
    let _ = writeln!(
        out,
        "{}",
        format!("    numenomics {name} {}", entry.synopsis).trim_end()
    );
    out.push_str("\nOPTIONS:\n");
    for (flag, about) in entry
        .options
        .iter()
        .chain(&[("-h, --help", "Print this help")])
    {
        let _ = writeln!(out, "    {flag:<26}{about}");
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_synopsis_flag_is_described() {
        for entry in COMMANDS {
            let help = command(entry.name).expect("listed command");
            let options = help.split("OPTIONS:").nth(1).expect("options section");
            for flag in entry
                .synopsis
                .split(|c: char| !(c.is_ascii_alphanumeric() || c == '-'))
                .filter(|word| word.starts_with("--"))
            {
                assert!(options.contains(flag), "{} {flag}", entry.name);
            }
        }
    }
}

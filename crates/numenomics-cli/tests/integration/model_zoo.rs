//! `audit`, `bisect`, `bench` and `sample` over models that need every rewrite pass, and the
//! text, JSON and MCP contracts of the command line around them.

use numenomics_cli::mcp::handle_jsonrpc_request;
use numenomics_cli::run_cli;
use serde_json::{Value, json};
use std::fs;
use std::path::PathBuf;

/// Pass 5: one observation per school with known, unsigned standard errors.
const SCHOOLS: &str = "model schools[School](y: real[School], sigma: real[School]) {
    mu ~ normal(0, 5)
    tau: positive ~ half_cauchy(5)
    plate j in School {
        theta[j] ~ normal(mu, tau)
        observe y[j] ~ normal(theta[j], sigma[j])
    }
    emit yrep = normal_rng(theta, sigma)
}
";

/// Pass 3, with `simplex` and `ordered` state.
const HMM: &str = "model hmm[seq Time, State](y: real[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
    }
    mu: ordered[State] ~ normal(0, 5)
    sigma: positive ~ exponential(1)
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ normal(mu[z[t]], sigma)
    }
}
";

/// Pass 5 below a non-Gaussian likelihood.
const POISSON: &str = "model pois[R, N](r: index[R][N], y: int[N]) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(2)
    plate g in R {
        a[g] ~ normal(mu, tau)
    }
    plate i in N {
        observe y[i] ~ poisson_log(a[r[i]])
    }
    emit p_center = sigmoid(mu)
}
";

/// Pass 4 `BlockDiag(k)`, with `chol_corr` state.
const SLOPES: &str = "model slopes[G, K, N](x: real[N, K], g: index[G][N], y: real[N]) {
    mu: real[K] ~ normal(0, 5)
    tau: positive[K] ~ half_normal(2)
    l_omega: chol_corr[K] ~ lkj_corr_chol(2)
    sigma: positive ~ half_normal(2)
    l_cov = diag(tau) @ l_omega
    plate h in G {
        beta[h]: real[K] ~ mv_normal_chol(mu, l_cov)
    }
    plate i in N {
        observe y[i] ~ normal(dot(x[i], beta[g[i]]), sigma)
    }
}
";

fn schools_data() -> Value {
    json!({
        "dims": { "School": 8 },
        "y": [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0],
        "sigma": [15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0]
    })
}

fn zoo() -> Vec<(&'static str, &'static str, Value)> {
    vec![
        ("schools", SCHOOLS, schools_data()),
        (
            "hmm",
            HMM,
            json!({
                "dims": { "Time": 9, "State": 3 },
                "y": [-2.0, -1.7, 0.2, 0.1, 2.1, 1.9, 2.3, -1.8, 0.4]
            }),
        ),
        (
            "pois",
            POISSON,
            json!({
                "dims": { "R": 3, "N": 6 },
                "r": [0, 0, 1, 1, 2, 2],
                "y": [1, 0, 3, 2, 6, 4]
            }),
        ),
        (
            "slopes",
            SLOPES,
            json!({
                "dims": { "G": 2, "K": 3, "N": 5 },
                "x": [1.0, 0.2, -0.4, 1.0, -0.7, 0.3, 1.0, 1.1, 0.9, 1.0, 0.1, -1.2, 1.0, 0.5, 0.0],
                "g": [0, 0, 1, 1, 1],
                "y": [0.3, -0.9, 1.8, 0.2, 0.7]
            }),
        ),
    ]
}

/// A scratch directory holding `model.num` and `data.json`, removed on drop.
struct Case {
    dir: PathBuf,
}

impl Case {
    fn new(label: &str, source: &str, data: &Value) -> Self {
        let dir = std::env::temp_dir().join(format!("num_zoo_{label}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create dir");
        let case = Self { dir };
        case.write("model.num", source);
        case.write("data.json", &data.to_string());
        case
    }

    fn write(&self, name: &str, text: &str) {
        fs::write(self.dir.join(name), text).expect("write");
    }

    /// Runs `line`; `@name` stands for a file in the directory.
    fn run(&self, line: &str) -> Result<String, String> {
        let args: Vec<String> = line
            .split_whitespace()
            .map(|word| {
                word.strip_prefix('@').map_or_else(
                    || word.to_owned(),
                    |name| self.dir.join(name).display().to_string(),
                )
            })
            .collect();
        run_cli(&args)
    }

    fn json(&self, line: &str) -> Value {
        let text = self.run(line).unwrap_or_else(|e| panic!("{line}: {e}"));
        assert!(text.ends_with("}\n"), "{line}: no trailing newline");
        serde_json::from_str(&text).expect("JSON")
    }
}

impl Drop for Case {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn call_tool(name: &str, arguments: &Value) -> (Value, bool) {
    let request = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": { "name": name, "arguments": arguments }
    });
    let text = handle_jsonrpc_request(&request.to_string()).expect("response");
    let response: Value = serde_json::from_str(&text).expect("JSON");
    let result = &response["result"];
    (
        result["structuredContent"].clone(),
        result["isError"].as_bool().expect("isError"),
    )
}

#[test]
fn audit_and_bisect_accept_every_rewrite_pass() {
    for (name, source, data) in zoo() {
        let case = Case::new(&format!("audit_{name}"), source, &data);
        let audit = case.json("audit @model.num --data @data.json --json");
        assert_eq!(audit["ok"], true, "{name}");
        assert_eq!(audit["certificates_verified"], 1, "{name}");
        assert!(
            audit["max_diff"].as_f64().expect("max_diff") < 1e-11,
            "{name}: {audit}"
        );

        let bisect = case.json("bisect @model.num --data @data.json --json");
        assert_eq!(bisect["clean"], true, "{name}: {bisect}");
        assert_eq!(bisect["skipped"], json!([]), "{name}: {bisect}");
        let modes: Vec<&str> = bisect["passes"]
            .as_array()
            .expect("passes")
            .iter()
            .map(|p| p["mode"].as_str().expect("mode"))
            .collect();
        assert_eq!((modes[0], modes[6]), ("identity", "direct"), "{name}");
        assert!(modes.contains(&"charted"), "{name}: {modes:?}");
    }
}

#[test]
fn bench_reports_a_ratio_for_hierarchical_models() {
    // `positive` standard errors let Pass 4 eliminate the school effects.
    let source = SCHOOLS.replace("sigma: real[School]", "sigma: positive[School]");
    let case = Case::new("bench", &source, &schools_data());
    let card = case.json("bench @model.num --data @data.json --iters 5 --json");
    assert_eq!(
        (&card["before_dim"], &card["after_dim"]),
        (&json!(10), &json!(2))
    );
    assert!(card["speedup"].as_f64().is_some_and(|x| x > 0.0), "{card}");
    // General CompiledDensity lowering lets `optimize=0` bind centered hierarchical models directly.
    assert_eq!(card["baseline"], "optimize=0");
    assert_eq!(card["same_density"], false);

    let non_marg = Case::new("bench_non_marg", SCHOOLS, &schools_data());
    let non_marg_card = non_marg.json("bench @model.num --data @data.json --iters 5 --json");
    assert_eq!(
        (&non_marg_card["before_dim"], &non_marg_card["after_dim"]),
        (&json!(10), &json!(10))
    );
    assert_eq!(non_marg_card["baseline"], "optimize=0");
    assert!(
        non_marg_card["speedup"].as_f64().is_some_and(|x| x > 0.0),
        "{non_marg_card}"
    );
}

#[test]
fn sample_json_is_complete_and_the_table_says_what_it_hides() {
    let schools: Vec<f64> = (0..30).map(f64::from).collect();
    let data = json!({ "dims": { "School": 30 }, "y": schools, "sigma": vec![9.0; 30] });
    let case = Case::new("sample", SCHOOLS, &data);
    let flags = "--chains 2 --warmup 60 --draws 40 --seed 3";
    let doc = case.json(&format!(
        "sample @model.num --data @data.json {flags} --save-fit @fit.numfit --json"
    ));
    let names: Vec<&str> = doc["summaries"]
        .as_array()
        .expect("summaries")
        .iter()
        .map(|s| s["name"].as_str().expect("name"))
        .collect();
    // mu, tau, theta[30], yrep[30] (Pass 5 internal `theta_z[30]` is hidden from public draws/summaries).
    assert_eq!(names.len(), 62, "{names:?}");
    assert!(
        names.iter().all(|n| !n.starts_with("theta_z")),
        "Pass 5 internal theta_z leaked into summaries: {names:?}"
    );
    for expected in ["theta[29]", "yrep[0]", "yrep[29]"] {
        assert!(names.contains(&expected), "{expected}");
    }
    for field in ["mean", "sd", "q05", "q50", "q95"] {
        assert!(doc["summaries"][5][field].is_f64(), "{field}");
    }
    let fit: Value =
        serde_json::from_str(&fs::read_to_string(case.dir.join("fit.numfit")).expect("fit"))
            .expect("fit JSON");
    assert_eq!(fit["summaries"].as_array().map(Vec::len), Some(62));

    let table = case
        .run(&format!("sample @model.num --data @data.json {flags}"))
        .expect("sample");
    assert!(table.contains("... (22 more of 62 parameters"), "{table}");

    for line in [
        "loo @fit.numfit --data @data.json",
        "priorsense @fit.numfit --data @data.json",
        "predict @fit.numfit --newdata @data.json",
    ] {
        case.run(line).unwrap_or_else(|e| panic!("{line}: {e}"));
    }
}

#[test]
fn version_and_help_need_no_arguments() {
    let case = Case::new("help", SCHOOLS, &json!({}));
    let version = format!("numenomics {}\n", env!("CARGO_PKG_VERSION"));
    for line in ["--version", "-V", "version"] {
        assert_eq!(case.run(line).as_deref(), Ok(version.as_str()));
    }
    let overview = case.run("--help").expect("help");
    for command in [
        "doc",
        "check",
        "fmt",
        "explain",
        "bench",
        "sample",
        "predict",
        "loo",
        "loo-compare",
        "priorsense",
        "sbc",
        "audit",
        "bisect",
        "import-stan",
        "mcp",
    ] {
        assert!(
            overview.contains(&format!("numenomics {command}")),
            "{command}"
        );
        let help = case
            .run(&format!("{command} --help"))
            .expect("command help");
        assert!(help.contains(&format!("numenomics {command}")), "{help}");
        assert!(help.contains("OPTIONS:") && help.ends_with('\n'), "{help}");
        assert_eq!(case.run(&format!("help {command}")), Ok(help));
    }
    assert!(
        case.run("sbc --help")
            .expect("sbc")
            .contains("--primed <bounds.json>")
    );
    assert!(case.run("nope --help").is_err());
}

#[test]
fn json_documents_end_with_a_newline() {
    let case = Case::new("newline", SCHOOLS, &schools_data());
    for line in [
        "check @model.num --json",
        "audit @model.num --data @data.json --receipt",
        "explain @model.num --data @data.json --json",
        "fmt @model.num --json",
        "doc syntax --json",
    ] {
        case.json(line);
    }
}

#[test]
fn check_locates_errors_by_line_and_column() {
    let source = "model m[A](y: real) {\n    mu ~ normal(0, 1)\n    plate a in A {\n        observe y ~ normal(mu, 1)\n    }\n}\n";
    let case = Case::new("diag", source, &json!({}));
    let text = case.run("check @model.num --json").expect_err("N16");
    let doc: Value = serde_json::from_str(&text).expect("JSON");
    let diag = &doc["diagnostics"][0];
    assert_eq!(diag["code"], "N16");
    assert_eq!(
        (&diag["line"], &diag["col"]),
        (&json!(4), &json!(9)),
        "{diag}"
    );
    let human = case.run("check @model.num").expect_err("N16");
    assert!(
        human.contains("model.num:4:9: N16 PlateMismatch"),
        "{human}"
    );
}

#[test]
fn per_element_interval_bounds_pass_the_static_check() {
    let source = "model iv[M](lo: real[M], hi: real[M], y: real[M]) {\n    mu ~ normal(0, 1)\n    plate m in M {\n        \
        x[m]: interval(lo[m], hi[m]) ~ uniform(lo[m], hi[m])\n        observe y[m] ~ normal(mu + x[m], 1)\n    }\n}\n";
    let case = Case::new("interval", source, &json!({}));
    assert_eq!(case.json("check @model.num --json")["ok"], true);

    // `lo[m]` keeps the axis `K`, so it is no number.
    case.write(
        "wide.num",
        &source.replace("iv[M](lo: real[M]", "iv[M, K](lo: real[M, K]"),
    );
    let err = case.run("check @wide.num --json").expect_err("extra axis");
    let doc: Value = serde_json::from_str(&err).expect("JSON");
    let message = doc["diagnostics"].to_string();
    assert!(
        message.contains("must be a scalar") && message.contains("[K]"),
        "{message}"
    );
}

#[test]
fn emit_names_must_be_new() {
    for name in ["mu", "y", "twice"] {
        let source = format!(
            "model m[N](y: real[N]) {{\n    mu ~ normal(0, 1)\n    other ~ normal(10, 0.1)\n    \
             plate i in N {{\n        observe y[i] ~ normal(mu, 1)\n    }}\n    \
             emit twice = 2 * mu\n    emit {name} = other\n}}\n"
        );
        let case = Case::new("emit_name", &source, &json!({}));
        let err = case.run("check @model.num").expect_err(name);
        assert!(err.contains(&format!("emit `{name}`")), "{err}");
    }
}

#[test]
fn bisect_fails_on_data_the_model_cannot_evaluate() {
    let mut data = schools_data();
    data["sigma"][2] = json!(-16.0);
    for source in [
        SCHOOLS.to_owned(),
        SCHOOLS.replace("sigma: real[School]", "sigma: positive[School]"),
    ] {
        let case = Case::new("bisect_bad", &source, &data);
        for flags in ["", "--json"] {
            let err = case
                .run(&format!("bisect @model.num --data @data.json {flags}"))
                .expect_err("negative scale");
            assert!(
                err.contains("cannot evaluate `schools`") && err.contains("sigma"),
                "{err}"
            );
        }
    }

    let (_, source, mut data) = zoo().swap_remove(2);
    data["y"][0] = json!(-1);
    let case = Case::new("bisect_count", source, &data);
    let err = case
        .run("bisect @model.num --data @data.json")
        .expect_err("negative count");
    assert!(err.contains("cannot evaluate"), "{err}");
}

#[test]
fn sbc_reads_primed_bounds_from_a_file() {
    let source = "model m[N](y: real[N]) {\n    mu ~ normal(0, 1)\n    plate i in N {\n        observe y[i] ~ normal(mu, 1)\n    }\n}\n";
    let case = Case::new(
        "primed",
        source,
        &json!({ "dims": { "N": 4 }, "y": [0.1, 0.2, 0.0, 0.4] }),
    );
    case.write("bounds.json", r#"{ "mu": [-0.5, 0.5] }"#);
    let flags = "--data @data.json --sims 12 --draws 40 --warmup 40 --json";
    let run = |extra: &str| -> Value {
        let out = case.run(&format!("sbc @model.num --no-cache {flags} {extra}"));
        serde_json::from_str(&out.unwrap_or_else(|report| report)).expect("report")
    };
    let rate = |doc: &Value| doc["primed_acceptance_rate"].as_f64().expect("rate");
    assert!((rate(&run("")) - 1.0).abs() < 1e-12);
    let primed = rate(&run("--primed @bounds.json"));
    assert!(
        primed > 0.1 && primed < 0.8,
        "P(|mu| < 0.5) = 0.38, got {primed}"
    );

    case.write("bad.json", r#"{ "mu": [2, 1] }"#);
    let err = case
        .run("sbc @model.num --no-cache --data @data.json --primed @bad.json")
        .expect_err("inverted bounds");
    assert!(err.contains("`--primed` bounds of `mu`"), "{err}");
    let err = case
        .run("sbc @model.num --no-cache --data @data.json --mode posterior --primed @bounds.json")
        .expect_err("posterior mode");
    assert!(err.contains("prior SBC mode"), "{err}");
}

#[test]
fn posterior_sbc_runs_when_observations_share_the_latent_plate() {
    let case = Case::new("psbc", SCHOOLS, &schools_data());
    let text = case
        .run("sbc @model.num --no-cache --data @data.json --mode posterior --sims 8 --draws 40 --warmup 80 --json")
        .unwrap_or_else(|report| report);
    let doc: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{e}: {text}"));
    assert_eq!(
        (&doc["n_sims"], &doc["n_failed_sims"]),
        (&json!(8), &json!(0))
    );
}

const STAN: &str = "data {
  int<lower=0> N;
  vector[N] y;
}
parameters {
  real mu;
  real<lower=0> sigma;
}
model {
  mu ~ normal(0, 5);
  sigma ~ exponential(1);
  y ~ normal(mu, sigma);
}
";

#[test]
fn import_stan_writes_a_model_that_checks() {
    let case = Case::new("stan", SCHOOLS, &json!({}));
    case.write("m.stan", STAN);
    let doc = case.json("import-stan @m.stan --model plain --module demo.plain --json");
    assert_eq!((&doc["ok"], &doc["model"]), (&json!(true), &json!("plain")));
    assert_eq!(doc["module"], "demo.plain");
    assert!(doc["evidence"].to_string().contains("Assumed"), "{doc}");

    let source = case
        .run("import-stan @m.stan --model plain --module demo.plain")
        .expect("text");
    case.write("plain.num", &source);
    let checked = case.json("check @plain.num --json");
    assert_eq!(checked["model"], "plain");
    assert_eq!(checked["model_hash"], doc["model_hash"]);

    let written_short = case
        .run("import-stan @m.stan -o @out/short.num --model plain --module demo.plain")
        .expect("import-stan -o");
    assert!(written_short.contains("Wrote plain"), "{written_short}");
    assert_eq!(
        fs::read_to_string(case.dir.join("out/short.num")).expect("read -o file"),
        source
    );
    let checked_short = case.json("check @out/short.num --json");
    assert_eq!(checked_short["model_hash"], doc["model_hash"]);

    let written_long_json = case
        .json("import-stan @m.stan --out @out/long.num --model plain --module demo.plain --json");
    assert_eq!(written_long_json["ok"], true);
    assert_eq!(written_long_json["model"], "plain");
    assert_eq!(
        written_long_json["out"],
        case.dir.join("out/long.num").display().to_string()
    );
    assert_eq!(
        fs::read_to_string(case.dir.join("out/long.num")).expect("read --out file"),
        source
    );

    // Exercise atomic_write::replace() on a bare relative filename in an isolated subprocess cwd.
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_numenomics"))
        .current_dir(&case.dir)
        .args([
            "import-stan",
            "m.stan",
            "-o",
            "bare.num",
            "--model",
            "plain",
            "--module",
            "demo.plain",
        ])
        .output()
        .expect("spawn numenomics binary");
    assert!(
        output.status.success(),
        "bare relative -o failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        fs::read_to_string(case.dir.join("bare.num")).expect("read bare -o file"),
        source
    );

    let default = case.json("import-stan @m.stan --json");
    assert_eq!(default["model"], "imported_model");
    let (tool, _) = call_tool("num_import_stan", &json!({ "source": STAN }));
    assert_eq!(tool["num_source"], default["num_source"]);

    case.write("bad.stan", "data { oops }");
    let err = case.run("import-stan @bad.stan").expect_err("bad Stan");
    assert!(err.contains("bad.stan"), "{err}");
    assert!(case.run("import-stan").is_err());
}

#[test]
fn mcp_explain_and_audit_report_ok() {
    let args = json!({ "source": SCHOOLS, "data": schools_data() });
    for tool in ["num_explain", "num_audit"] {
        let (doc, is_error) = call_tool(tool, &args);
        assert!(!is_error, "{tool}: {doc}");
        assert_eq!(doc["ok"], true, "{tool}");
    }
}

#[test]
fn mcp_guard_hint_is_itself_a_valid_guard() {
    let unguarded = HMM.replace("select(t == 0, pi, trans[z[t - 1]])", "trans[z[t - 1]]");
    let (doc, is_error) = call_tool("num_check", &json!({ "source": unguarded }));
    assert!(is_error);
    assert_eq!(doc["diagnostics"][0]["code"], "N30", "{doc}");
    let next = doc["next"].as_str().expect("next");
    let guard = "select(t == 0, init, trans[z[t - 1]])";
    assert!(next.contains(guard), "{next}");
    let fixed = unguarded.replace("trans[z[t - 1]]", &guard.replace("init", "pi"));
    let (doc, is_error) = call_tool("num_check", &json!({ "source": fixed }));
    assert!(!is_error, "{doc}");
}

#[test]
fn mcp_sample_hint_reports_poor_convergence() {
    let run = |warmup: u64, draws: u64| {
        let (doc, is_error) = call_tool(
            "num_sample",
            &json!({
                "source": POISSON,
                "data": { "dims": { "R": 3, "N": 6 }, "r": [0, 0, 1, 1, 2, 2], "y": [1, 0, 3, 2, 6, 4] },
                "chains": 4, "warmup": warmup, "draws": draws, "seed": 5
            }),
        );
        assert!(!is_error, "{doc}");
        doc
    };
    let short = run(1, 8);
    let next = short["next"].as_str().expect("next");
    assert!(next.starts_with("Do not use this fit"), "{next}");
    assert!(
        next.contains("R-hat") && next.contains("bulk ESS"),
        "{next}"
    );
}

#[test]
fn mcp_capabilities_match_what_the_server_offers() {
    let (caps, _) = call_tool("num_capabilities", &json!({}));
    let dists = caps["distributions"].as_array().expect("distributions");
    assert_eq!(dists.len(), 62);
    assert!(dists.contains(&json!("pareto")));
    assert!(dists.contains(&json!("neg_binomial_2")));
    assert_eq!(caps["importers"], json!(["stan", "brms"]));
    assert!(caps["limits"].get("maxSummaries").is_none());
}

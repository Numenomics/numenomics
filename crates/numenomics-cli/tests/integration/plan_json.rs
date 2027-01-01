//! Integration tests for `--plan-json` and `numenomics plan` (`inference-plan/v3`,
//! `contract-program/v3`, and `check-rewrite` pairs).

use numenomics_cert::{
    CONTRACT_PROGRAM_V3_SCHEMA, ContractProgram, DeclarativeInferencePlan,
    INFERENCE_PLAN_V3_SCHEMA, PINNED_PUDDING_COMMIT, PlanNode, PlanNormTag, PlanSamplerKernel,
    RewritePlanPair,
};
use numenomics_cli::run_cli;
use numenomics_lower::{parse_bound_data_value, try_count_reduced_coords};
use numenomics_passes::{CompileOptions, compile_plan};
use numenomics_syntax::{ModuleRegistry, compile_source};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "numenomics_plan_json_{prefix}_{}_{id}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn write(&self, name: &str, content: &str) -> PathBuf {
        let path = self.0.join(name);
        fs::write(&path, content).expect("write temp file");
        path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn s(args: &[&str]) -> Vec<String> {
    args.iter().map(|a| (*a).to_owned()).collect()
}

#[test]
fn plan_subcommand_and_flags_emit_strict_inference_plan_v3_without_mcmc() {
    let dir = TempDir::new("conjugate");
    let model_path = dir.write(
        "conjugate.num",
        r"
model conjugate[Group, Obs](group: index[Group][Obs], y: real[Obs]) {
    mu: real ~ normal(0.0, 5.0)
    plate g in Group {
        theta[g]: real ~ normal(mu, 1.0)
    }
    plate i in Obs {
        observe y[i] ~ normal(theta[group[i]], 1.0)
    }
}
",
    );
    let data_path = dir.write(
        "data.json",
        &json!({
            "Group": 3,
            "Obs": 4,
            "group": [0, 0, 1, 2],
            "y": [1.0, 1.2, -0.5, 0.8]
        })
        .to_string(),
    );
    let model_s = model_path.to_str().expect("utf8");
    let data_s = data_path.to_str().expect("utf8");

    let plan_out =
        run_cli(&s(&["plan", model_s, "--data", data_s, "--json"])).expect("numenomics plan");
    let explain_out = run_cli(&s(&["explain", model_s, "--data", data_s, "--plan-json"]))
        .expect("numenomics explain --plan-json");
    let sample_out = run_cli(&s(&["sample", model_s, "--data", data_s, "--plan-json"]))
        .expect("numenomics sample --plan-json");
    assert_eq!(plan_out, explain_out);
    assert_eq!(plan_out, sample_out);

    // Strict root key check matching Lean `parsePlanJson` (`deny_unknown_fields`).
    let raw: Value = serde_json::from_str(&plan_out).expect("valid JSON");
    let root_keys: BTreeSet<&str> = raw
        .as_object()
        .expect("root object")
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(
        root_keys,
        BTreeSet::from(["schema", "nodes", "outputs", "schedule"])
    );

    let parsed: DeclarativeInferencePlan =
        serde_json::from_str(&plan_out).expect("deserialize DeclarativeInferencePlan");
    assert_eq!(parsed.schema, INFERENCE_PLAN_V3_SCHEMA);
    // Regression for P1 #2: emitted plans MUST NOT claim external validator "ACCEPTED" before
    // `plan_validator` has run; compiler certificate replay is reported separately.
    assert_eq!(parsed.schedule.status, "UNVALIDATED");
    assert_ne!(parsed.schedule.status, "ACCEPTED");
    assert_ne!(parsed.schedule.status, "VERIFIED");
    assert_eq!(parsed.schedule.compiler_cert_replay, "PASSED");
    assert_eq!(parsed.schedule.output_contract, "IndependentBatch");
    assert_eq!(parsed.schedule.pudding_commit, PINNED_PUDDING_COMMIT);
    assert_eq!(parsed.schedule.norm_tag, PlanNormTag::ExactNorm);
    assert_eq!(parsed.schedule.evidence_mode, "AbsoluteEvidence");
    assert_eq!(parsed.schedule.original_constrained_dim, 4);
    assert_eq!(parsed.schedule.reduced_constrained_dim, 1);
    assert_eq!(parsed.schedule.original_dim, 4);
    assert_eq!(parsed.schedule.reduced_dim, 1);
    assert_ne!(parsed.schedule.rewrite_witnesses.len(), 0);
    assert_ne!(parsed.schedule.proved_if_assumptions_hold.len(), 0);
    assert_ne!(parsed.schedule.assumed.len(), 0);
    assert_ne!(parsed.schedule.claimed_by_optimizer.len(), 0);
    assert!(
        parsed
            .nodes
            .iter()
            .any(|n| matches!(n, PlanNode::Eliminate { kept_dim: 1, .. }))
    );
    // Default IndependentBatch MUST NOT invent BridgeLogZ or transports on eliminated conjugate model.
    assert!(
        !parsed
            .nodes
            .iter()
            .any(|n| matches!(n, PlanNode::BridgeLogZ { .. }))
    );

    // Contract and rewrite-pair formats also deserialize strictly.
    let contract_out = run_cli(&s(&["plan", model_s, "--data", data_s, "--contract"]))
        .expect("numenomics plan --contract");
    let contract: ContractProgram =
        serde_json::from_str(&contract_out).expect("deserialize ContractProgram");
    assert_eq!(contract.schema, CONTRACT_PROGRAM_V3_SCHEMA);
    assert_ne!(contract.stmts.len(), 0);

    let pair_out = run_cli(&s(&["plan", model_s, "--data", data_s, "--rewrite-pair"]))
        .expect("numenomics plan --rewrite-pair");
    let pair: RewritePlanPair =
        serde_json::from_str(&pair_out).expect("deserialize RewritePlanPair");
    assert_eq!(pair.before.schema, INFERENCE_PLAN_V3_SCHEMA);
    assert_eq!(pair.after.schema, INFERENCE_PLAN_V3_SCHEMA);
    assert_eq!(pair.before.schedule.status, "UNVALIDATED");
    assert_eq!(pair.before.schedule.compiler_cert_replay, "NO_REWRITES");
    assert_eq!(pair.before.schedule.certificates_verified, 0);
    assert_eq!(pair.before.schedule.rewrite_witnesses.len(), 0);
}

#[test]
fn plan_json_enforces_exact_norm_vs_up_to_constant_and_static_model_without_data() {
    let dir = TempDir::new("norm_contract");
    let trunc_path = dir.write(
        "trunc.num",
        r"
model trunc_static {
    mu: real ~ normal(0.0, 5.0)
    x: real ~ normal(mu, 1.0) | trunc(0.0, 10.0)
}
",
    );
    let exact_path = dir.write(
        "exact.num",
        r"
model exact_static {
    mu: real ~ normal(0.0, 5.0)
    sigma: positive ~ half_normal(2.0)
}
",
    );

    // Static-dim models work cleanly with `sample --plan-json` without `--data`.
    let trunc_sample_json = run_cli(&s(&[
        "sample",
        trunc_path.to_str().expect("utf8"),
        "--plan-json",
    ]))
    .expect("sample --plan-json on static truncated model");
    let trunc_sample_plan: DeclarativeInferencePlan =
        serde_json::from_str(&trunc_sample_json).expect("deserialize trunc sample plan");
    assert_eq!(trunc_sample_plan.schedule.status, "UNVALIDATED");
    assert_eq!(
        trunc_sample_plan.schedule.norm_tag,
        PlanNormTag::UpToConstant
    );
    assert_eq!(trunc_sample_plan.schedule.evidence_mode, "RelativeLogZ");
    assert_eq!(
        trunc_sample_plan.schedule.output_contract,
        "IndependentBatch"
    );
    assert!(
        !trunc_sample_plan
            .nodes
            .iter()
            .any(|n| matches!(n, PlanNode::BridgeLogZ { .. })),
        "IndependentBatch sample --plan-json must not invent BridgeLogZ"
    );

    // Requesting IntegralEstimate (`--evidence`) emits BridgeLogZ gated by #361 provenance.
    let trunc_ev_json = run_cli(&s(&[
        "plan",
        trunc_path.to_str().expect("utf8"),
        "--evidence",
    ]))
    .expect("plan --evidence on static truncated model");
    let trunc_ev_plan: DeclarativeInferencePlan =
        serde_json::from_str(&trunc_ev_json).expect("deserialize trunc evidence plan");
    assert_eq!(trunc_ev_plan.schedule.output_contract, "IntegralEstimate");
    assert!(trunc_ev_plan.nodes.iter().any(|n| matches!(
        n,
        PlanNode::BridgeLogZ {
            norm: PlanNormTag::UpToConstant,
            ..
        }
    )));

    let exact_ev_json = run_cli(&s(&[
        "plan",
        exact_path.to_str().expect("utf8"),
        "--evidence",
    ]))
    .expect("plan --evidence on static exact model");
    let exact_plan: DeclarativeInferencePlan =
        serde_json::from_str(&exact_ev_json).expect("deserialize exact plan");
    assert_eq!(exact_plan.schedule.norm_tag, PlanNormTag::ExactNorm);
    assert_eq!(exact_plan.schedule.evidence_mode, "AbsoluteEvidence");
    assert!(exact_plan.nodes.iter().any(|n| matches!(
        n,
        PlanNode::BridgeLogZ {
            norm: PlanNormTag::ExactNorm,
            ..
        }
    )));
    assert!(
        exact_plan
            .nodes
            .iter()
            .any(|n| matches!(n, PlanNode::BasinEvidence { .. }))
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn plan_json_rejects_non_mcmc_engines_and_nuts_omits_cascade_extras() {
    let dir = TempDir::new("engines");
    let model_path = dir.write(
        "simple.num",
        r"
model simple_static {
    mu: real ~ normal(0.0, 5.0)
    sigma: positive ~ half_normal(2.0)
}
",
    );
    let model_s = model_path.to_str().expect("utf8");

    // Regression for P1 #2: non-MCMC engines MUST be rejected instead of inventing a 4-chain
    // AdaptiveWalnuts + BridgeLogZ + BasinEvidence plan.
    for engine in ["optimize", "laplace", "pathfinder"] {
        let err = run_cli(&s(&["sample", model_s, "--engine", engine, "--plan-json"]))
            .expect_err(&format!("sample --engine {engine} --plan-json must fail"));
        assert!(
            err.contains("only supports MCMC engines"),
            "unexpected error for sample --engine {engine}: {err}"
        );

        let err2 = run_cli(&s(&["plan", model_s, "--engine", engine]))
            .expect_err(&format!("plan --engine {engine} must fail"));
        assert!(
            err2.contains("only supports MCMC engines"),
            "unexpected error for plan --engine {engine}: {err2}"
        );
    }

    // Plain `--engine nuts` emits ONLY Target + Sample (no transport, no BridgeLogZ, no BasinEvidence).
    let nuts_out = run_cli(&s(&["plan", model_s, "--engine", "nuts", "--chains", "2"]))
        .expect("plan --engine nuts");
    let nuts_plan: DeclarativeInferencePlan =
        serde_json::from_str(&nuts_out).expect("deserialize nuts plan");
    assert_eq!(nuts_plan.schedule.engine, "nuts");
    assert_eq!(nuts_plan.nodes.len(), 2);
    assert!(matches!(nuts_plan.nodes[0], PlanNode::Target { .. }));
    assert!(matches!(
        nuts_plan.nodes[1],
        PlanNode::Sample {
            n_chains: 2,
            kernel: PlanSamplerKernel::Hmc,
            ..
        }
    ));
    assert!(
        !nuts_plan.nodes.iter().any(|n| matches!(
            n,
            PlanNode::FitTransport { .. }
                | PlanNode::Pullback { .. }
                | PlanNode::BridgeLogZ { .. }
                | PlanNode::BasinEvidence { .. }
        )),
        "nuts plan must not invent Cascade transports or evidence nodes"
    );

    // High-D BasinEvidence plan eligibility matches runtime exactly:
    // - `81..=128` (`MAX_MULTIMODAL_EXPLORED_DIM`): emits `BasinEvidence` and explicitly
    //   documents the Phase-0 scout multimodality runtime guard in `schedule.assumed`.
    // - `> 128`: Cascade never runs multi-basin exploration, so must NOT emit `BasinEvidence`.
    let hi_dim_path = dir.write(
        "hi_dim_test.num",
        r"
model hi_dim_test[D] {
    x: real[D] ~ normal(0.0, 1.0)
}
",
    );
    let hi_dim_100_data = dir.write("hi_dim_100.json", r#"{"D": 100}"#);
    let hi_dim_100_out = run_cli(&s(&[
        "plan",
        hi_dim_path.to_str().expect("utf8"),
        "--data",
        hi_dim_100_data.to_str().expect("utf8"),
        "--engine",
        "cascade",
    ]))
    .expect("plan --engine cascade on 100-D model");
    let hi_dim_100_plan: DeclarativeInferencePlan =
        serde_json::from_str(&hi_dim_100_out).expect("deserialize 100-D plan");
    assert_eq!(hi_dim_100_plan.schedule.reduced_dim, 100);
    assert!(matches!(
        hi_dim_100_plan
            .nodes
            .iter()
            .find(|n| matches!(n, PlanNode::Sample { .. })),
        Some(PlanNode::Sample {
            kernel: PlanSamplerKernel::AdaptiveWalnuts,
            ..
        })
    ));
    assert!(
        hi_dim_100_plan
            .nodes
            .iter()
            .any(|n| matches!(n, PlanNode::BasinEvidence { .. })),
        "100-D is within MAX_MULTIMODAL_EXPLORED_DIM (128), so static plan must authorize BasinEvidence"
    );
    assert!(
        hi_dim_100_plan
            .schedule
            .assumed
            .iter()
            .any(|a| a.contains("81..=128") && a.contains("Phase-0")),
        "100-D plan must document the Phase-0 multimodality runtime guard in schedule.assumed"
    );

    let hi_dim_150_data = dir.write("hi_dim_150.json", r#"{"D": 150}"#);
    let hi_dim_150_out = run_cli(&s(&[
        "plan",
        hi_dim_path.to_str().expect("utf8"),
        "--data",
        hi_dim_150_data.to_str().expect("utf8"),
        "--engine",
        "cascade",
    ]))
    .expect("plan --engine cascade on 150-D model");
    let hi_dim_150_plan: DeclarativeInferencePlan =
        serde_json::from_str(&hi_dim_150_out).expect("deserialize 150-D plan");
    assert_eq!(hi_dim_150_plan.schedule.reduced_dim, 150);
    assert!(
        !hi_dim_150_plan
            .nodes
            .iter()
            .any(|n| matches!(n, PlanNode::BasinEvidence { .. })),
        "Cascade never runs basin exploration for dim > MAX_MULTIMODAL_EXPLORED_DIM (128), so 150-D must not emit BasinEvidence"
    );
}

#[test]
fn simplex_k_reduced_dim_matches_production_try_count_reduced_coords() {
    let dir = TempDir::new("simplex");
    let src = r"
model simplex_model[K] {
    p: simplex[K] ~ dirichlet(ones(K))
}
";
    let model_path = dir.write("simplex.num", src);
    let data = json!({ "K": 4 });
    let data_path = dir.write("data.json", &data.to_string());

    let model =
        compile_source(src, &ModuleRegistry::new(), Some("simplex_model")).expect("compile");
    let bound = parse_bound_data_value(&data, &model).expect("bind");
    let compiled = compile_plan(&model, CompileOptions::default()).expect("compile_plan");
    let prod_reduced =
        try_count_reduced_coords(&compiled, &bound.dim_sizes).expect("prod reduced coords");
    assert_eq!(
        prod_reduced, 3,
        "Simplex(4) has K-1 = 3 unconstrained coords"
    );

    let plan_out = run_cli(&s(&[
        "plan",
        model_path.to_str().expect("utf8"),
        "--data",
        data_path.to_str().expect("utf8"),
    ]))
    .expect("plan on Simplex(4)");
    let plan: DeclarativeInferencePlan = serde_json::from_str(&plan_out).expect("deserialize");
    assert_eq!(plan.schedule.original_constrained_dim, 4);
    assert_eq!(plan.schedule.reduced_constrained_dim, 4);
    assert_eq!(plan.schedule.original_dim, 3);
    assert_eq!(plan.schedule.reduced_dim, prod_reduced);
    assert!(matches!(plan.nodes[0], PlanNode::Target { dim: 3, .. }));

    // Contract arena also sizes q_buf/g_buf to K-1 = 3 unconstrained coordinates.
    let contract_out = run_cli(&s(&[
        "plan",
        model_path.to_str().expect("utf8"),
        "--data",
        data_path.to_str().expect("utf8"),
        "--contract",
    ]))
    .expect("contract on Simplex(4)");
    let contract: ContractProgram = serde_json::from_str(&contract_out).expect("deserialize");
    assert_eq!(contract.arena_size, 6);

    // Degenerate Simplex(K=1) (0 unconstrained DOF) must fail closed.
    let bad_data = dir.write("bad_data.json", &json!({ "K": 1 }).to_string());
    let err = run_cli(&s(&[
        "plan",
        model_path.to_str().expect("utf8"),
        "--data",
        bad_data.to_str().expect("utf8"),
    ]))
    .expect_err("Simplex(1) must fail closed");
    assert!(
        err.contains("Simplex(K=1)"),
        "expected Simplex(K=1) failure, got: {err}"
    );
}

#[test]
fn rewrite_pair_baseline_audits_independently_without_optimized_proof_claims() {
    let dir = TempDir::new("hmm_rewrite");
    let src = r"
model hmm_discrete_elim[seq Time, State](y: real[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        mu[s]: real ~ normal(0.0, 5.0)
        sigma[s]: positive ~ exponential(1.0)
    }
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ normal(mu[z[t]], sigma[z[t]])
    }
}
";
    let data = json!({
        "Time": 4,
        "State": 2,
        "y": [-1.2, -0.8, 1.5, 1.9]
    });
    let model_path = dir.write("hmm.num", src);
    let data_path = dir.write("data.json", &data.to_string());

    let model =
        compile_source(src, &ModuleRegistry::new(), Some("hmm_discrete_elim")).expect("compile");
    let bound = parse_bound_data_value(&data, &model).expect("bind");
    let compiled = compile_plan(&model, CompileOptions::default()).expect("compile_plan");
    let prod_reduced =
        try_count_reduced_coords(&compiled, &bound.dim_sizes).expect("prod reduced coords");
    assert_eq!(
        prod_reduced, 7,
        "pi(1) + trans(2) + mu(2) + sigma(2) = 7 unconstrained coords"
    );

    let pair_out = run_cli(&s(&[
        "plan",
        model_path.to_str().expect("utf8"),
        "--data",
        data_path.to_str().expect("utf8"),
        "--rewrite-pair",
    ]))
    .expect("plan --rewrite-pair on hmm_discrete_elim");
    let pair: RewritePlanPair = serde_json::from_str(&pair_out).expect("deserialize");

    // P1 #4: reduced_dim matches production `try_count_reduced_coords` (7), while constrained dims
    // (14 -> 10) are preserved faithfully in separate metadata fields.
    assert_eq!(pair.after.schedule.original_constrained_dim, 14);
    assert_eq!(pair.after.schedule.reduced_constrained_dim, 10);
    assert_eq!(pair.after.schedule.original_dim, 11);
    assert_eq!(pair.after.schedule.reduced_dim, 7);
    assert_eq!(pair.before.schedule.original_dim, 11);
    assert_eq!(pair.before.schedule.reduced_dim, 11);

    // P2 #5: baseline `before` MUST NOT retain any Pass 3 / HMM / elimination proof claims!
    assert_eq!(pair.before.schedule.optimize, 0);
    assert_eq!(pair.before.schedule.certificates_verified, 0);
    assert_eq!(pair.before.schedule.compiler_cert_replay, "NO_REWRITES");
    assert_eq!(pair.before.schedule.rewrite_witnesses.len(), 0);
    for claim in &pair.before.schedule.proved_if_assumptions_hold {
        let lc = claim.to_ascii_lowercase();
        assert!(
            !lc.contains("pass 3") && !lc.contains("hmm") && !lc.contains("eliminat"),
            "baseline proved_if_assumptions_hold must not retain eliminated-pass proof claim: {claim}"
        );
    }

    // Meanwhile `after` DOES record its replay-verified Pass 3 HMM proof.
    assert!(pair.after.schedule.certificates_verified >= 1);
    assert_eq!(pair.after.schedule.compiler_cert_replay, "PASSED");
    assert!(
        pair.after
            .schedule
            .proved_if_assumptions_hold
            .iter()
            .any(|c| c.to_ascii_lowercase().contains("pass 3")
                && c.to_ascii_lowercase().contains("hmm")),
        "optimized after plan must retain Pass 3 HMM proof claim"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn plan_json_handles_non_gaussian_conjugate_eliminations() {
    struct ConjugateCase<'a> {
        name: &'a str,
        src: &'a str,
        data: Value,
        expected_rule: &'a str,
        orig_constrained_dim: usize,
        reduced_constrained_dim: usize,
        orig_dim: usize,
        reduced_dim: usize,
    }

    let cases = [
        ConjugateCase {
            name: "beta_binomial_conjugate",
            src: r"
model beta_binomial_conjugate[Group](n: int[Group], y: int[Group]) {
    alpha: positive ~ gamma(2.0, 1.0)
    beta: positive ~ gamma(2.0, 1.0)
    plate g in Group {
        p[g]: unit ~ beta(alpha, beta)
        observe y[g] ~ binomial(n[g], p[g])
    }
}
",
            data: json!({
                "Group": 4,
                "n": [10, 12, 8, 15],
                "y": [3, 7, 2, 9]
            }),
            expected_rule: "pass4.conjugate_beta_binomial",
            orig_constrained_dim: 6,
            reduced_constrained_dim: 2,
            orig_dim: 6,
            reduced_dim: 2,
        },
        ConjugateCase {
            name: "gamma_poisson_conjugate",
            src: r"
model gamma_poisson_conjugate[Group](y: int[Group]) {
    alpha: positive ~ gamma(2.0, 1.0)
    beta: positive ~ gamma(2.0, 1.0)
    plate g in Group {
        lam[g]: positive ~ gamma(alpha, beta)
        observe y[g] ~ poisson(lam[g])
    }
}
",
            data: json!({
                "Group": 4,
                "y": [2, 5, 0, 7]
            }),
            expected_rule: "pass4.conjugate_gamma_poisson",
            orig_constrained_dim: 6,
            reduced_constrained_dim: 2,
            orig_dim: 6,
            reduced_dim: 2,
        },
        ConjugateCase {
            name: "dirichlet_multinomial_conjugate",
            src: r"
model dirichlet_multinomial_conjugate[Group, K = 4](y: int[Group, K]) {
    plate k in K {
        alpha[k]: positive ~ gamma(2.0, 1.0)
    }
    plate g in Group {
        p[g]: simplex[K] ~ dirichlet(alpha)
        observe y[g] ~ multinomial(p[g])
    }
}
",
            data: json!({
                "Group": 3,
                "y": [[2, 3, 1, 4], [0, 5, 2, 1], [4, 1, 3, 2]]
            }),
            expected_rule: "pass4.conjugate_dirichlet_multinomial",
            orig_constrained_dim: 16,
            reduced_constrained_dim: 4,
            orig_dim: 13,
            reduced_dim: 4,
        },
    ];

    for tc in &cases {
        let dir = TempDir::new(tc.name);
        let model_path = dir.write(&format!("{}.num", tc.name), tc.src);
        let data_path = dir.write("data.json", &tc.data.to_string());
        let model_s = model_path.to_str().expect("utf8");
        let data_s = data_path.to_str().expect("utf8");

        let model = compile_source(tc.src, &ModuleRegistry::new(), Some(tc.name))
            .unwrap_or_else(|e| panic!("{}: compile failed: {e}", tc.name));
        let bound = parse_bound_data_value(&tc.data, &model)
            .unwrap_or_else(|e| panic!("{}: bind failed: {e}", tc.name));
        let compiled = compile_plan(&model, CompileOptions::default())
            .unwrap_or_else(|e| panic!("{}: compile_plan failed: {e}", tc.name));
        assert_eq!(
            compiled.conjugate_eliminations.len(),
            1,
            "{}: expected 1 conjugate elimination",
            tc.name
        );
        assert_eq!(
            try_count_reduced_coords(&compiled, &bound.dim_sizes),
            Some(tc.reduced_dim),
            "{}: production reduced dim mismatch",
            tc.name
        );

        let plan_out = run_cli(&s(&["plan", model_s, "--data", data_s, "--json"]))
            .unwrap_or_else(|e| panic!("{}: numenomics plan --json failed: {e}", tc.name));
        let parsed: DeclarativeInferencePlan =
            serde_json::from_str(&plan_out).expect("deserialize DeclarativeInferencePlan");
        assert_eq!(parsed.schema, INFERENCE_PLAN_V3_SCHEMA);
        assert_eq!(parsed.schedule.status, "UNVALIDATED");
        assert_eq!(parsed.schedule.compiler_cert_replay, "PASSED");
        assert_eq!(parsed.schedule.pudding_commit, PINNED_PUDDING_COMMIT);
        assert_eq!(parsed.schedule.norm_tag, PlanNormTag::ExactNorm);
        assert_eq!(
            parsed.schedule.original_constrained_dim,
            tc.orig_constrained_dim
        );
        assert_eq!(
            parsed.schedule.reduced_constrained_dim,
            tc.reduced_constrained_dim
        );
        assert_eq!(parsed.schedule.original_dim, tc.orig_dim);
        assert_eq!(parsed.schedule.reduced_dim, tc.reduced_dim);
        assert!(
            parsed.nodes.iter().any(|n| matches!(
                n,
                PlanNode::Eliminate { kept_dim, .. } if *kept_dim == tc.reduced_dim
            )),
            "{}: missing Eliminate node with kept_dim={}",
            tc.name,
            tc.reduced_dim
        );
        assert!(
            parsed
                .schedule
                .rewrite_witnesses
                .iter()
                .any(|w| w.rule == tc.expected_rule),
            "{}: missing witness for rule {}",
            tc.name,
            tc.expected_rule
        );
        // `plan_emit.rs` MUST NOT falsely claim `plan_validator check-structural` ran during CLI emission;
        // instead it records the locked Core.lean schema projection honestly in `schedule.assumed`.
        assert!(
            !parsed
                .schedule
                .claimed_by_optimizer
                .iter()
                .chain(&parsed.schedule.proved_if_assumptions_hold)
                .any(|s| s.contains("check-structural")),
            "{}: schedule must not falsely claim check-structural was executed",
            tc.name
        );
        assert!(
            parsed
                .schedule
                .assumed
                .iter()
                .any(|s| s.contains("non-Gaussian conjugate eliminations")),
            "{}: schedule.assumed must document the Core.lean conjugate projection",
            tc.name
        );

        let contract_out = run_cli(&s(&["plan", model_s, "--data", data_s, "--contract"]))
            .unwrap_or_else(|e| panic!("{}: numenomics plan --contract failed: {e}", tc.name));
        let contract: ContractProgram =
            serde_json::from_str(&contract_out).expect("deserialize ContractProgram");
        assert_eq!(contract.schema, CONTRACT_PROGRAM_V3_SCHEMA);

        let pair_out = run_cli(&s(&["plan", model_s, "--data", data_s, "--rewrite-pair"]))
            .unwrap_or_else(|e| panic!("{}: numenomics plan --rewrite-pair failed: {e}", tc.name));
        let pair: RewritePlanPair =
            serde_json::from_str(&pair_out).expect("deserialize RewritePlanPair");
        assert_eq!(pair.before.schedule.original_dim, tc.orig_dim);
        assert_eq!(pair.after.schedule.reduced_dim, tc.reduced_dim);
        assert_eq!(pair.before.schedule.rewrite_witnesses.len(), 0);
    }
}

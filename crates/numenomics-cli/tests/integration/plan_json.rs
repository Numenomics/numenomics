//! Integration tests for `--plan-json` and `numenomics plan` (`inference-plan/v3`,
//! `contract-program/v3`, and `check-rewrite` pairs).

use numenomics_cert::{
    CONTRACT_PROGRAM_V3_SCHEMA, ContractProgram, DeclarativeInferencePlan,
    INFERENCE_PLAN_V3_SCHEMA, PINNED_PUDDING_COMMIT, PlanNode, PlanNormTag, RewritePlanPair,
};
use numenomics_cli::run_cli;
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
    assert_eq!(parsed.schedule.status, "ACCEPTED");
    assert_ne!(parsed.schedule.status, "VERIFIED");
    assert_eq!(parsed.schedule.pudding_commit, PINNED_PUDDING_COMMIT);
    assert_eq!(parsed.schedule.norm_tag, PlanNormTag::ExactNorm);
    assert_eq!(parsed.schedule.evidence_mode, "AbsoluteEvidence");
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
    let trunc_json = run_cli(&s(&[
        "sample",
        trunc_path.to_str().expect("utf8"),
        "--plan-json",
    ]))
    .expect("sample --plan-json on static truncated model");
    let trunc_plan: DeclarativeInferencePlan =
        serde_json::from_str(&trunc_json).expect("deserialize trunc plan");
    assert_eq!(trunc_plan.schedule.norm_tag, PlanNormTag::UpToConstant);
    assert_eq!(trunc_plan.schedule.evidence_mode, "RelativeLogZ");
    assert!(trunc_plan.nodes.iter().any(|n| matches!(
        n,
        PlanNode::BridgeLogZ {
            norm: PlanNormTag::UpToConstant,
            ..
        }
    )));

    let exact_json = run_cli(&s(&["plan", exact_path.to_str().expect("utf8"), "--json"]))
        .expect("plan --json on static exact model");
    let exact_plan: DeclarativeInferencePlan =
        serde_json::from_str(&exact_json).expect("deserialize exact plan");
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

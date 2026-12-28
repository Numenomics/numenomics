//! Layer 1: Grammar-directed differential AST/IR property fuzzer and structural
//! complexity / linearity guards.
//!
//! Runs both direct `Model`-API IR DAG fuzzing and end-to-end `.num` source fuzzing
//! against 4 universal oracles (no panic, Compiled ↔ Reference parity for raw and
//! Pass 1–5 optimized/certified plans, exact HVP parity, and structural linearity guards).
//!
//! Default case count is 500 (250 Model-API + 250 `.num`) for fast CI (< 5–10s),
//! overridable via `NUMENOMICS_FUZZ_CASES` (e.g. `NUMENOMICS_FUZZ_CASES=2000`).

mod guards;
mod model_gen;
mod num_gen;
mod oracle;

use oracle::{SplitMix64, fuzz_cases_per_suite, verify_model_all_oracles};

#[test]
fn fuzz_direct_model_api_ir_dags() {
    let cases = fuzz_cases_per_suite();
    let mut tested_valid = 0usize;
    let mut tested_rejected = 0usize;
    for i in 0..cases {
        let seed = 0x51A7_C0DE_0000_0001_u64.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9));
        let mut rng = SplitMix64::new(seed);
        let generated = model_gen::generate_model_case(&mut rng, i);
        let outcome = verify_model_all_oracles(
            seed,
            &generated.label,
            &generated.model,
            &generated.bound,
            &generated.data_env,
        );
        if outcome.passed_check {
            tested_valid += 1;
        } else {
            tested_rejected += 1;
        }
    }
    assert!(tested_valid > 0, "expected valid Model-API fuzz cases");
    assert!(
        tested_rejected > 0,
        "expected Pass 0 rejected Model-API fuzz cases"
    );
}

#[test]
fn fuzz_num_source_end_to_end() {
    let cases = fuzz_cases_per_suite();
    let mut compiled_ok = 0usize;
    let mut rejected = 0usize;
    let reg = numenomics_syntax::ModuleRegistry::new();
    for i in 0..cases {
        let seed = 0xD1FF_F055_0000_0001_u64.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9));
        let mut rng = SplitMix64::new(seed);
        let generated = num_gen::generate_num_case(&mut rng, i);
        match numenomics_syntax::compile_source(&generated.source, &reg, Some("fuzz_model")) {
            Ok(model) => {
                let label = format!("{}\n--- SOURCE ---\n{}", generated.label, generated.source);
                let res = verify_model_all_oracles(
                    seed,
                    &label,
                    &model,
                    &generated.bound,
                    &generated.data_env,
                );
                if res.passed_check {
                    compiled_ok += 1;
                } else {
                    rejected += 1;
                }
            }
            Err(_) => {
                rejected += 1;
            }
        }
    }
    assert!(compiled_ok > 0, "expected valid .num fuzz cases");
    assert!(rejected > 0, "expected rejected .num fuzz cases");
}

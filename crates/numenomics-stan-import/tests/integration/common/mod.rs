//! Shared harness: imports must stand on their own and keep the Stan density.
#![allow(dead_code)] // Each test binary uses its own part.

use numenomics_model::Outcome;
use numenomics_passes::{
    BoundData, CompileOptions, ReducedPosterior, ReducedScratch, compile_plan,
};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_stan_import::{ImportedStan, StanImportError, import_stan};
use numenomics_syntax::{ModuleRegistry, compile_source, format_source};

/// Imports `stan` and checks that the emitted text stands on its own: it is
/// canonical, parses, type-checks and compiles to a plan.
#[track_caller]
pub fn import(stan: &str) -> ImportedStan {
    let imported = import_stan(stan, "m", None).unwrap_or_else(|e| panic!("{e}\n{stan}"));
    let num = &imported.num_source;
    assert_eq!(&format_source(num).expect("emitted .num parses"), num);
    compile_source(num, &ModuleRegistry::new(), Some("m")).expect("emitted .num type-checks");
    compile_plan(&imported.model, CompileOptions::default())
        .unwrap_or_else(|e| panic!("{e}\n{num}"));
    imported
}

/// Imports a statement list over the given declarations.
#[track_caller]
pub fn import_model(data: &str, parameters: &str, model: &str) -> ImportedStan {
    import(&format!(
        "data {{ {data} }} parameters {{ {parameters} }} model {{ {model} }}"
    ))
}

#[track_caller]
pub fn refused(stan: &str) -> (String, usize, String) {
    match import_stan(stan, "m", None) {
        Err(StanImportError::Unsupported {
            construct,
            line,
            hint,
        }) => {
            assert!(line > 0 && !hint.is_empty(), "{construct}: {line}, {hint}");
            (construct, line, hint)
        }
        other => panic!("expected Unsupported, got {other:#?}\n{stan}"),
    }
}

#[track_caller]
pub fn log_density(imported: &ImportedStan, data: &DataEnv, params: &ParamEnv) -> f64 {
    match RefInterpreter::new(&imported.model).eval_log_density(data, params) {
        Outcome::Finite(v) => v,
        other => panic!("{other:?}\n{}", imported.num_source),
    }
}

/// Checks `imported - stan` is the same constant at every point.
#[track_caller]
pub fn assert_same_density(imported: &ImportedStan, data: &DataEnv, points: &[(ParamEnv, f64)]) {
    assert!(points.len() >= 2, "one point cannot show a difference");
    let offsets: Vec<f64> = points
        .iter()
        .map(|(params, stan)| log_density(imported, data, params) - stan)
        .collect();
    for offset in &offsets {
        assert!(
            (offset - offsets[0]).abs() < 1e-8,
            "offsets differ: {offsets:?}\n{}",
            imported.num_source
        );
    }
}

pub fn warns(imported: &ImportedStan, needle: &str) -> bool {
    imported.warnings.iter().any(|w| w.contains(needle))
}

/// Verifies `CompiledDensity` (`ReducedPosterior`) density parity against `RefInterpreter`
/// and exact reverse-mode AD gradient parity against central finite differences on unconstrained `q`.
#[track_caller]
pub fn assert_compiled_parity(
    imported: &ImportedStan,
    ref_data: &DataEnv,
    bound_data: &BoundData,
    param_name: &str,
    points: &[Vec<f64>],
    expected_logp: impl Fn(&[f64]) -> f64,
) {
    assert!(points.len() >= 2, "need at least 2 points to verify parity");
    let plan = compile_plan(&imported.model, CompileOptions::default())
        .unwrap_or_else(|e| panic!("compile_plan failed: {e}\n{}", imported.num_source));
    let post = ReducedPosterior::bind(plan, bound_data).unwrap_or_else(|e| {
        panic!(
            "ReducedPosterior::bind failed: {e}\n{}",
            imported.num_source
        )
    });
    let mut scratch = ReducedScratch::default();
    let mut offsets = Vec::with_capacity(points.len());
    let h = 1e-6_f64;

    for q in points {
        let mut grad = vec![0.0_f64; q.len()];
        let compiled_lp = match post.eval_value_grad(q, &mut grad, &mut scratch) {
            Outcome::Finite(v) => v,
            other => panic!(
                "CompiledDensity eval_value_grad failed: {other:?}\n{}",
                imported.num_source
            ),
        };
        let params = ParamEnv::new().with_reals(param_name, q.clone());
        let ref_lp = log_density(imported, ref_data, &params);
        assert!(
            (compiled_lp - ref_lp).abs() < 1e-10 * (1.0 + ref_lp.abs()),
            "CompiledDensity ({compiled_lp}) != RefInterpreter ({ref_lp})\n{}",
            imported.num_source
        );
        let analytical_lp = expected_logp(q);
        offsets.push(compiled_lp - analytical_lp);

        // Verify exact AD gradient against central finite differences of the analytical target.
        for j in 0..q.len() {
            let mut qp = q.clone();
            let mut qm = q.clone();
            qp[j] += h;
            qm[j] -= h;
            let fd_analytical = (expected_logp(&qp) - expected_logp(&qm)) / (2.0 * h);
            let lp_p = match post.eval_value(&qp, &mut scratch) {
                Outcome::Finite(v) => v,
                other => panic!("CompiledDensity +h eval failed: {other:?}"),
            };
            let lp_m = match post.eval_value(&qm, &mut scratch) {
                Outcome::Finite(v) => v,
                other => panic!("CompiledDensity -h eval failed: {other:?}"),
            };
            let fd_compiled = (lp_p - lp_m) / (2.0 * h);
            let scale = 1.0 + fd_analytical.abs();
            assert!(
                (grad[j] - fd_analytical).abs() < 1e-5 * scale,
                "AD grad[{j}]={} != analytical FD {} (compiled FD {})\n{}",
                grad[j],
                fd_analytical,
                fd_compiled,
                imported.num_source
            );
            assert!(
                (grad[j] - fd_compiled).abs() < 1e-5 * scale,
                "AD grad[{j}]={} != compiled FD {}\n{}",
                grad[j],
                fd_compiled,
                imported.num_source
            );
        }
    }
    for offset in &offsets {
        assert!(
            (offset - offsets[0]).abs() < 1e-8 * (1.0 + offsets[0].abs()),
            "analytical log-density offsets differ: {offsets:?}\n{}",
            imported.num_source
        );
    }
}

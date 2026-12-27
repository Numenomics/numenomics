//! Shared harness: imports must stand on their own and keep the Stan density.
#![allow(dead_code)] // Each test binary uses its own part.

use numenomics_model::Outcome;
use numenomics_passes::{CompileOptions, compile_plan};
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

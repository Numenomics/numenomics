//! Shared integration test helpers for `numenomics-ref`.

use numenomics_model::{Model, Outcome, check_model};
use numenomics_syntax::{ModuleRegistry, compile_source, format_source};
use std::f64::consts::TAU;

#[track_caller]
pub fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{label}: actual={actual:.15e}, expected={expected:.15e}, diff={diff:.3e} > tol={tol:.3e}"
    );
}

#[track_caller]
pub fn expect_finite(outcome: Outcome, label: &str) -> f64 {
    match outcome {
        Outcome::Finite(v) => v,
        other => panic!("{label}: expected Outcome::Finite, got {other:?}"),
    }
}

#[track_caller]
pub fn check_roundtrip_and_compile_with_registry(
    src: &str,
    registry: &ModuleRegistry,
    entry: Option<&str>,
) -> Model {
    let label = entry.unwrap_or("<default>");
    let m1 = compile_source(src, registry, entry)
        .unwrap_or_else(|e| panic!("failed to compile `{label}`: {e}"));
    let fmt1 = format_source(src).unwrap_or_else(|e| panic!("failed to format `{label}`: {e}"));
    let fmt2 = format_source(&fmt1).unwrap_or_else(|e| panic!("failed to reformat `{label}`: {e}"));
    assert_eq!(fmt1, fmt2, "formatter not idempotent on `{label}`");

    let m2 = compile_source(&fmt1, registry, entry)
        .unwrap_or_else(|e| panic!("failed to compile formatted `{label}`: {e}"));
    assert_eq!(
        m1.content_hash(),
        m2.content_hash(),
        "formatted round-trip changed canonical Model IR hash on `{label}`"
    );
    assert!(check_model(&m1).is_ok(), "Pass 0 check failed on `{label}`");
    m1
}

#[track_caller]
pub fn check_roundtrip_and_compile(src: &str, entry: &str) -> Model {
    check_roundtrip_and_compile_with_registry(src, &ModuleRegistry::new(), Some(entry))
}

pub fn normal_logpdf(x: f64, mu: f64, sigma: f64) -> f64 {
    let z = (x - mu) / sigma;
    -0.5 * TAU.ln() - sigma.ln() - 0.5 * z * z
}

pub fn exp_logpdf(x: f64, rate: f64) -> f64 {
    rate.ln() - rate * x
}

/// Exact matrix exponential `exp(dt * A) * y0` for a 2x2 matrix `[a00, a01, a10, a11]`
/// with distinct real eigenvalues.
pub fn exact_linear2_exp(mat: [f64; 4], y0: [f64; 2], dt: f64) -> [f64; 2] {
    let [a00, a01, a10, a11] = mat;
    let trace = a00 + a11;
    let disc = ((a00 - a11).powi(2) + 4.0 * a01 * a10).sqrt();
    let l1 = f64::midpoint(trace, disc);
    let l2 = 0.5 * (trace - disc);
    let e1 = (l1 * dt).exp();
    let e2 = (l2 * dt).exp();
    let c0 = (l1 * e2 - l2 * e1) / (l1 - l2);
    let c1 = (e1 - e2) / (l1 - l2);
    [
        (c0 + c1 * a00) * y0[0] + (c1 * a01) * y0[1],
        (c1 * a10) * y0[0] + (c0 + c1 * a11) * y0[1],
    ]
}

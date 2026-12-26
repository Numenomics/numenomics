//! Shared helpers for the vNext integration tests.
#![allow(
    dead_code,
    clippy::cast_precision_loss,
    clippy::missing_panics_doc,
    clippy::must_use_candidate
)]

use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_vnext::{HardwareProfile, UserContract};

/// Test sizes scale with the build profile: small in debug, larger in release.
pub const RELEASE: bool = !cfg!(debug_assertions);

pub fn rng(seed: u64) -> Substream {
    Substream::new(seed, PhaseDomain::Production, 0, 0)
}

/// A 2-core CPU profile (the Colab VM) with up to 16 lanes.
pub fn hardware() -> HardwareProfile {
    HardwareProfile::multicore(1e-5, 2, 16, 1 << 16)
}

/// Contract with `epsilon` chosen by profile (release: 0.1 => `n_req = 100`).
pub fn contract(seed: u64) -> UserContract {
    UserContract {
        epsilon: if RELEASE { 0.1 } else { 0.2 },
        seed,
        ..UserContract::default()
    }
}

pub fn fixture(rel: &str) -> String {
    let path = format!(
        "{}/../numenomics-ir/tests/fixtures/{rel}",
        env!("CARGO_MANIFEST_DIR")
    );
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
}

pub fn mean_sd(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let m = xs.iter().sum::<f64>() / n;
    let v = xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
    (m, v.sqrt())
}

pub fn corr(a: &[f64], b: &[f64]) -> f64 {
    let (ma, sa) = mean_sd(a);
    let (mb, sb) = mean_sd(b);
    let n = a.len() as f64;
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - ma) * (y - mb))
        .sum::<f64>()
        / ((n - 1.0) * sa * sb)
}

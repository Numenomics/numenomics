//! Win #41 regression tests: warmup-split budget between basin search and kernel adaptation
//! on time-capped runs (`numenomics_kernels::warmup_split` + `cascade::v06::warmup_split`).

use std::time::Duration;

use numenomics_vnext::cascade::v06::{V06Kernel, V06RunConfig, run_cascade_v06};
use numenomics_vnext::target::Target;

/// Two separated Gaussian basins with an optional per-evaluation delay so basin search hits
/// tight wall-clock deadlines cleanly in tests.
struct SlowBimodalTarget {
    d: usize,
    sep: f64,
    delay: Duration,
}

impl SlowBimodalTarget {
    fn log_add_exp(a: f64, b: f64) -> f64 {
        let m = a.max(b);
        if m.is_infinite() {
            m
        } else {
            m + ((a - m).exp() + (b - m).exp()).ln()
        }
    }
}

impl Target for SlowBimodalTarget {
    fn dim(&self) -> usize {
        self.d
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        if !self.delay.is_zero() {
            std::thread::sleep(self.delay);
        }
        let rest: f64 = x[1..].iter().map(|v| -0.5 * v * v).sum();
        let a = -0.5 * (x[0] + self.sep).powi(2) + rest;
        let b = -0.5 * (x[0] - self.sep).powi(2) + rest;
        Self::log_add_exp(a, b)
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        if !self.delay.is_zero() {
            std::thread::sleep(self.delay);
        }
        let rest: f64 = x[1..].iter().map(|v| -0.5 * v * v).sum();
        let a = -0.5 * (x[0] + self.sep).powi(2) + rest;
        let b = -0.5 * (x[0] - self.sep).powi(2) + rest;
        let total = Self::log_add_exp(a, b);
        let wa = (a - total).exp();
        let wb = (b - total).exp();
        grad[0] = wa * (-(x[0] + self.sep)) + wb * (-(x[0] - self.sep));
        for j in 1..self.d {
            grad[j] = -x[j];
        }
        total
    }
}

fn fnv1a_bits(xs: &[f64]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &x in xs {
        for b in x.to_bits().to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

fn base_cfg() -> V06RunConfig {
    V06RunConfig {
        max_evals: 0,
        max_seconds: None,
        n_chains: 4,
        draws_per_chain: 40,
        seed: 41,
        parallel_chains: false,
        force_kernel: Some(V06Kernel::AdaptiveWalnuts),
        enable_symmetry: false,
        ..V06RunConfig::default()
    }
}

/// Tight `max_seconds` on a slow multimodal target: search stays bounded, no undecided basin
/// is dropped, kernel warmup still adapts a clean step size, and production avoids abstention.
#[test]
fn tight_max_seconds_reserves_kernel_warmup_and_avoids_abstention() {
    let target = SlowBimodalTarget {
        d: 6,
        sep: 3.5,
        delay: Duration::from_micros(80),
    };
    let cfg = V06RunConfig {
        max_seconds: Some(0.9),
        warmup_frac: 0.25,
        draws_per_chain: 80,
        parallel_chains: true,
        ..base_cfg()
    };
    let out = run_cascade_v06(&target, &cfg);
    assert!(!out.abstained, "{:?}", out.abstain_reason);
    assert!(out.draws_per_chain() >= 2);
    assert!(out.diagnostics.step_size > 0.05 && out.diagnostics.step_size.is_finite());
    assert!(out.flat_draws().iter().all(|v| v.is_finite()));
    if let Some(note) = out
        .diagnostics
        .notes
        .iter()
        .find(|n| n.starts_with("Basin search:"))
        && note.contains("the budget ended")
    {
        assert!(
            note.contains("none of which was dropped")
                || note.contains("the chains start in the basins of the scout"),
            "cut-short search must not drop undecided basins: {note}"
        );
    }
    assert!(out.diagnostics.total_seconds < 2.5);
}

/// Unconstrained run (`max_seconds = None`, `max_evals = 0`) is bit-identical across repeated
/// runs and between serial and parallel execution, and never cuts basin search short.
#[test]
fn unconstrained_run_max_seconds_none_is_bit_identical() {
    let target = SlowBimodalTarget {
        d: 4,
        sep: 3.0,
        delay: Duration::ZERO,
    };
    let cfg = V06RunConfig {
        seed: 7,
        ..base_cfg()
    };
    let s1 = run_cascade_v06(&target, &cfg);
    let s2 = run_cascade_v06(&target, &cfg);
    let par = run_cascade_v06(
        &target,
        &V06RunConfig {
            parallel_chains: true,
            ..cfg
        },
    );
    assert!(!s1.abstained, "{:?}", s1.abstain_reason);
    assert_eq!(s1.draws_per_chain(), 40);
    assert_eq!(fnv1a_bits(&s1.flat_draws()), fnv1a_bits(&s2.flat_draws()));
    assert_eq!(fnv1a_bits(&s1.flat_draws()), fnv1a_bits(&par.flat_draws()));
    assert!(
        s1.diagnostics
            .notes
            .iter()
            .all(|n| !n.contains("the budget ended"))
    );
}

/// Finite `max_evals` cap strictly respects `total_evals <= max_evals` and skips basin search.
#[test]
fn finite_max_evals_cap_skips_search_and_respects_hard_cap() {
    let target = SlowBimodalTarget {
        d: 4,
        sep: 3.0,
        delay: Duration::ZERO,
    };
    let cfg = V06RunConfig {
        max_evals: 6_000,
        n_chains: 2,
        seed: 13,
        ..base_cfg()
    };
    let out = run_cascade_v06(&target, &cfg);
    assert!(out.diagnostics.total_evals <= 6_000);
    assert_eq!(out.diagnostics.n_basin_explorers, 0);
    assert!(!out.abstained, "{:?}", out.abstain_reason);
    assert!(out.flat_draws().iter().all(|v| v.is_finite()));
}

/// Tiny wall-clock budget (`max_seconds = Some(0.01)`) abstains cleanly without panicking;
/// non-positive and NaN budgets are ignored cleanly without panicking.
#[test]
fn tiny_and_degenerate_max_seconds_never_panic() {
    let slow = SlowBimodalTarget {
        d: 4,
        sep: 3.0,
        delay: Duration::from_millis(4),
    };
    let out = run_cascade_v06(
        &slow,
        &V06RunConfig {
            max_seconds: Some(0.01),
            n_chains: 2,
            draws_per_chain: 20,
            seed: 99,
            ..base_cfg()
        },
    );
    assert!(out.abstained && out.abstain_reason.is_some());
    assert!(out.diagnostics.total_seconds < 1.5);

    let fast = SlowBimodalTarget {
        d: 2,
        sep: 1.0,
        delay: Duration::ZERO,
    };
    for bad in [0.0, -1.0, f64::NAN] {
        let r = run_cascade_v06(
            &fast,
            &V06RunConfig {
                max_evals: 2_000,
                max_seconds: Some(bad),
                n_chains: 2,
                draws_per_chain: 10,
                seed: 5,
                ..base_cfg()
            },
        );
        assert!(r.diagnostics.total_evals <= 2_000);
        assert!(!r.abstained, "bad={bad}: {:?}", r.abstain_reason);
    }
}

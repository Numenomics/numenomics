//! Benchmarks and adversarial ("bad condition") regression tests for Win #18:
//! - `BudgetedTarget` & `ChainBudgetGuard` chunked-lease hard-cap + adaptive deadline stride
//! - `tce::pathfinder` compact L-BFGS + zero-solve ELBO + 1-shot direct-Cholesky certify
//! - `engine::basin_evidence` (internal unit tests live in `basin_evidence.rs`)

#![allow(clippy::cast_precision_loss)]

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};

use numenomics_cascade::cascade::plan::{BudgetedTarget, ChainBudgetGuard, EvalBudget, Stopwatch};
use numenomics_cascade::target::{FnTarget, Target};
use numenomics_cascade::tce::pathfinder::{PathfinderConfig, multipath_basins, pathfinder};
use numenomics_core::special::{HALF_LN_2PI, log_sum_exp as logsumexp};

/// Deterministic orthogonal Householder reflection `H = I - 2 u u^T` for rotating test targets.
fn householder_vec(d: usize) -> Vec<f64> {
    let mut u: Vec<f64> = (0..d)
        .map(|i| ((i as f64 + 1.0) * std::f64::consts::GOLDEN_RATIO).sin())
        .collect();
    let norm = u.iter().map(|v| v * v).sum::<f64>().sqrt();
    for v in &mut u {
        *v /= norm;
    }
    u
}

fn reflect(u: &[f64], x: &[f64], out: &mut [f64]) {
    let dot: f64 = u.iter().zip(x).map(|(a, b)| a * b).sum();
    let s = 2.0 * dot;
    for ((o, &xi), &ui) in out.iter_mut().zip(x).zip(u) {
        *o = xi - s * ui;
    }
}

/// Rotated anisotropic Gaussian in `d` dimensions with condition number `100` (eigenvalues
/// geometrically spaced from `0.1` to `10.0`) and non-zero mean.
fn rotated_gaussian(d: usize) -> impl Target {
    let u = householder_vec(d);
    let prec: Vec<f64> = (0..d)
        .map(|i| {
            let t = if d <= 1 {
                0.0
            } else {
                i as f64 / (d - 1) as f64
            };
            10.0_f64.powf(-1.0 + 2.0 * t)
        })
        .collect();
    let shift: Vec<f64> = (0..d).map(|i| 0.5 * ((i as f64) * 0.7).cos()).collect();
    let u2 = u.clone();
    let prec2 = prec.clone();
    let shift2 = shift.clone();
    FnTarget::new(
        d,
        move |x: &[f64]| {
            let mut z = vec![0.0; d];
            let mut dx = vec![0.0; d];
            for i in 0..d {
                dx[i] = x[i] - shift[i];
            }
            reflect(&u, &dx, &mut z);
            -0.5 * z
                .iter()
                .zip(&prec)
                .map(|(zi, pi)| pi * zi * zi)
                .sum::<f64>()
        },
        move |x: &[f64], g: &mut [f64]| {
            let mut z = vec![0.0; d];
            let mut dx = vec![0.0; d];
            for i in 0..d {
                dx[i] = x[i] - shift2[i];
            }
            reflect(&u2, &dx, &mut z);
            let mut gz = vec![0.0; d];
            let mut lp = 0.0;
            for i in 0..d {
                lp -= 0.5 * prec2[i] * z[i] * z[i];
                gz[i] = -prec2[i] * z[i];
            }
            reflect(&u2, &gz, g);
            lp
        },
    )
}

/// Coupled `d`-dimensional Rosenbrock (`d` even):
/// `ln p(x) = -sum_{k=0}^{d/2-1} [ (1 - x_{2k})^2 + b (x_{2k+1} - x_{2k}^2)^2 ]`.
fn rosenbrock_b(d: usize, b: f64) -> impl Target {
    let pairs = d / 2;
    FnTarget::new(
        d,
        move |x: &[f64]| {
            let mut lp = 0.0;
            for k in 0..pairs {
                let a = x[2 * k];
                let c = x[2 * k + 1];
                let r1 = 1.0 - a;
                let r2 = c - a * a;
                lp -= r1 * r1 + b * r2 * r2;
            }
            lp
        },
        move |x: &[f64], g: &mut [f64]| {
            g.fill(0.0);
            let mut lp = 0.0;
            for k in 0..pairs {
                let a = x[2 * k];
                let c = x[2 * k + 1];
                let r1 = 1.0 - a;
                let r2 = c - a * a;
                lp -= r1 * r1 + b * r2 * r2;
                g[2 * k] = 2.0 * r1 + 4.0 * b * a * r2;
                g[2 * k + 1] = -2.0 * b * r2;
            }
            lp
        },
    )
}

/// Rotated mild Neal's funnel in `d` dimensions: `v ~ N(0, 1.5^2)`, `u_i | v ~ N(0, exp(v))`.
fn rotated_funnel(d: usize) -> impl Target {
    let u = householder_vec(d);
    let u2 = u.clone();
    FnTarget::new(
        d,
        move |x: &[f64]| {
            let mut z = vec![0.0; d];
            reflect(&u, x, &mut z);
            let v = z[0];
            let inv_var = (-v).exp();
            if !inv_var.is_finite() {
                return f64::NEG_INFINITY;
            }
            let sum_sq: f64 = z[1..].iter().map(|w| w * w).sum();
            -0.5 * v * v / 2.25 - 0.5 * (d - 1) as f64 * v - 0.5 * inv_var * sum_sq
        },
        move |x: &[f64], g: &mut [f64]| {
            let mut z = vec![0.0; d];
            reflect(&u2, x, &mut z);
            let v = z[0];
            let inv_var = (-v).exp();
            if !inv_var.is_finite() {
                g.fill(0.0);
                return f64::NEG_INFINITY;
            }
            let sum_sq: f64 = z[1..].iter().map(|w| w * w).sum();
            let mut gz = vec![0.0; d];
            gz[0] = -v / 2.25 - 0.5 * (d - 1) as f64 + 0.5 * inv_var * sum_sq;
            for i in 1..d {
                gz[i] = -inv_var * z[i];
            }
            reflect(&u2, &gz, g);
            -0.5 * v * v / 2.25 - 0.5 * (d - 1) as f64 * v - 0.5 * inv_var * sum_sq
        },
    )
}

// ==========================================================================================
// Bad-Condition Permanent Tests: BudgetedTarget & ChainBudgetGuard
// ==========================================================================================

/// Adversarial 16-thread stress test on tight caps (`1, 5, 17, 100, 1000`):
/// verifies hard-cap soundness (`actual_target_evals <= cap` and `budget.used() <= cap` ALWAYS)
/// for BOTH `BudgetedTarget` (`Sync`) and `ChainBudgetGuard` (per-chain `!Sync`), including
/// shared-guard contention and mixed `log_density` / `log_density_grad` / `log_density_hvp`.
#[test]
fn budgeted_target_and_chain_guard_hard_cap_16_thread_stress() {
    for &cap in &[1_u64, 5, 17, 100, 1000] {
        // 1. Per-thread `BudgetedTarget` racing on shared `EvalBudget`.
        let actual_calls = AtomicU64::new(0);
        let target = FnTarget::new(
            4,
            |x: &[f64]| {
                actual_calls.fetch_add(1, Ordering::Relaxed);
                -0.5 * x.iter().map(|v| v * v).sum::<f64>()
            },
            |x: &[f64], g: &mut [f64]| {
                actual_calls.fetch_add(1, Ordering::Relaxed);
                for (gi, &xi) in g.iter_mut().zip(x) {
                    *gi = -xi;
                }
                -0.5 * x.iter().map(|v| v * v).sum::<f64>()
            },
        );
        let budget = EvalBudget::new(cap);
        let accepted = AtomicU64::new(0);
        let (target_ref, budget_ref, accepted_ref) = (&target, &budget, &accepted);
        std::thread::scope(|s| {
            for t in 0..16 {
                s.spawn(move || {
                    let guard = BudgetedTarget::new(target_ref, budget_ref, cap, u64::MAX, None);
                    let mut g = [0.0; 4];
                    let x = [f64::from(t) * 0.01; 4];
                    for k in 0..(cap + 64) {
                        let lp = if k % 2 == 0 {
                            guard.log_density(&x)
                        } else {
                            guard.log_density_grad(&x, &mut g)
                        };
                        if lp.is_finite() {
                            accepted_ref.fetch_add(1, Ordering::Relaxed);
                        } else {
                            break;
                        }
                    }
                });
            }
        });
        let real = actual_calls.load(Ordering::Relaxed);
        let acc = accepted.load(Ordering::Relaxed);
        assert!(
            real <= cap && acc == real && budget.used() == real && budget.used() <= cap,
            "BudgetedTarget cap={cap}: real={real}, acc={acc}, budget.used()={}",
            budget.used()
        );

        // 2. Per-thread `ChainBudgetGuard` racing on shared `EvalBudget`.
        let actual_calls2 = AtomicU64::new(0);
        let target2 = FnTarget::new(
            4,
            |x: &[f64]| {
                actual_calls2.fetch_add(1, Ordering::Relaxed);
                -0.5 * x.iter().map(|v| v * v).sum::<f64>()
            },
            |x: &[f64], g: &mut [f64]| {
                actual_calls2.fetch_add(1, Ordering::Relaxed);
                for (gi, &xi) in g.iter_mut().zip(x) {
                    *gi = -xi;
                }
                -0.5 * x.iter().map(|v| v * v).sum::<f64>()
            },
        );
        let budget2 = EvalBudget::new(cap);
        let accepted2 = AtomicU64::new(0);
        let (target_ref2, budget_ref2, accepted_ref2) = (&target2, &budget2, &accepted2);
        std::thread::scope(|s| {
            for t in 0..16 {
                s.spawn(move || {
                    let guard =
                        ChainBudgetGuard::new(target_ref2, budget_ref2, cap, u64::MAX, None);
                    let mut g = [0.0; 4];
                    let x = [f64::from(t) * 0.01; 4];
                    for k in 0..(cap + 64) {
                        let lp = if k % 2 == 0 {
                            guard.log_density(&x)
                        } else {
                            guard.log_density_grad(&x, &mut g)
                        };
                        if lp.is_finite() {
                            accepted_ref2.fetch_add(1, Ordering::Relaxed);
                        } else {
                            break;
                        }
                    }
                });
            }
        });
        let real2 = actual_calls2.load(Ordering::Relaxed);
        let acc2 = accepted2.load(Ordering::Relaxed);
        assert!(
            real2 <= cap && acc2 == real2 && budget2.used() == real2 && budget2.used() <= cap,
            "ChainBudgetGuard cap={cap}: real={real2}, acc={acc2}, budget.used()={}",
            budget2.used()
        );
    }
}

/// Unused leased evaluations are accurately refunded on `flush()` and `Drop` so sequential
/// stages see the exact remaining budget (zero leaked evaluations), and unsupported HVPs
/// refund cleanly.
#[test]
fn budgeted_target_and_chain_guard_refund_leases_across_sequential_stages() {
    let target = FnTarget::new(
        2,
        |x: &[f64]| -0.5 * (x[0] * x[0] + x[1] * x[1]),
        |x: &[f64], g: &mut [f64]| {
            g[0] = -x[0];
            g[1] = -x[1];
            -0.5 * (x[0] * x[0] + x[1] * x[1])
        },
    );
    let cap = 2_000_u64;
    let budget = EvalBudget::new(cap);

    // Stage 1: BudgetedTarget takes 3 evals (triggering a chunk lease > 3), then flushes.
    {
        let g1 = BudgetedTarget::new(&target, &budget, cap, 500, None);
        for _ in 0..3 {
            assert!(g1.log_density(&[0.0, 0.0]).is_finite());
        }
        assert_eq!(g1.used(), 3);
        // Unsupported HVP must refund cleanly (`FnTarget` returns `None`).
        let mut hv = [0.0; 2];
        assert!(
            g1.log_density_hvp(&[0.0, 0.0], &[1.0, 0.0], &mut hv)
                .is_none()
        );
        assert_eq!(g1.used(), 3);
        g1.flush();
        assert_eq!(budget.used(), 3);
        assert_eq!(budget.remaining(), cap - 3);
        // Take 5 more and let `Drop` refund the rest.
        for _ in 0..5 {
            assert!(g1.log_density(&[0.0, 0.0]).is_finite());
        }
        assert_eq!(g1.used(), 8);
    }
    assert_eq!(budget.used(), 8);
    assert_eq!(budget.remaining(), cap - 8);

    // Stage 2: ChainBudgetGuard takes 7 evals + unsupported HVP, flushes, takes 4 more, drops.
    {
        let g2 = ChainBudgetGuard::new(&target, &budget, cap, 500, None);
        for _ in 0..7 {
            assert!(g2.log_density(&[0.0, 0.0]).is_finite());
        }
        let mut hv = [0.0; 2];
        assert!(
            g2.log_density_hvp(&[0.0, 0.0], &[1.0, 0.0], &mut hv)
                .is_none()
        );
        assert_eq!(g2.used(), 7);
        g2.flush();
        assert_eq!(budget.used(), 15);
        for _ in 0..4 {
            assert!(g2.log_density(&[0.0, 0.0]).is_finite());
        }
        assert_eq!(g2.used(), 11);
    }
    assert_eq!(budget.used(), 19);
    assert_eq!(budget.remaining(), cap - 19);

    // Stage 3: Tight local_cap + tight remaining budget consumes the exact remainder.
    {
        let g3 = BudgetedTarget::new(&target, &budget, cap, 10, None);
        let mut ok = 0_u64;
        for _ in 0..20 {
            if g3.log_density(&[0.0, 0.0]).is_finite() {
                ok += 1;
            }
        }
        assert_eq!(ok, 10);
        assert!(g3.exhausted());
        assert_eq!(g3.used(), 10);
    }
    assert_eq!(budget.used(), 29);
}

/// Wall-clock deadline (`max_seconds = Some(0.01)`) stops cleanly with bounded overshoot on
/// BOTH slow targets (`> 20 µs/eval`, forcing stride `1`) and fast targets.
#[test]
fn adaptive_deadline_stops_cleanly_on_slow_and_fast_targets() {
    // 1. Slow target (~1.5 ms per eval, well above 20 µs threshold -> stride must stay 1).
    let slow = FnTarget::new(
        2,
        |x: &[f64]| {
            std::thread::sleep(Duration::from_micros(1500));
            -0.5 * (x[0] * x[0] + x[1] * x[1])
        },
        |x: &[f64], g: &mut [f64]| {
            std::thread::sleep(Duration::from_micros(1500));
            g[0] = -x[0];
            g[1] = -x[1];
            -0.5 * (x[0] * x[0] + x[1] * x[1])
        },
    );
    for use_chain_guard in [false, true] {
        let budget = EvalBudget::new(100_000);
        let sw = Stopwatch::start();
        let dl = sw.deadline(Some(0.01)); // 10 ms
        let t0 = Instant::now();
        if use_chain_guard {
            let guard = ChainBudgetGuard::new(&slow, &budget, 100_000, u64::MAX, dl);
            for _ in 0..500 {
                if !guard.log_density(&[0.0, 0.0]).is_finite() {
                    break;
                }
            }
            assert!(guard.exhausted());
            assert!(
                guard.used() <= 12,
                "slow target ran too many evals: {}",
                guard.used()
            );
        } else {
            let guard = BudgetedTarget::new(&slow, &budget, 100_000, u64::MAX, dl);
            for _ in 0..500 {
                if !guard.log_density(&[0.0, 0.0]).is_finite() {
                    break;
                }
            }
            assert!(guard.exhausted());
            assert!(
                guard.used() <= 12,
                "slow target ran too many evals: {}",
                guard.used()
            );
        }
        assert!(
            t0.elapsed() < Duration::from_millis(80),
            "slow target overshot 10 ms deadline excessively: {:?}",
            t0.elapsed()
        );
    }

    // 2. Fast target (~20 ns per eval) stops promptly after 10 ms deadline with exact refund.
    let fast = FnTarget::new(
        2,
        |x: &[f64]| -0.5 * (x[0] * x[0] + x[1] * x[1]),
        |x: &[f64], g: &mut [f64]| {
            g[0] = -x[0];
            g[1] = -x[1];
            -0.5 * (x[0] * x[0] + x[1] * x[1])
        },
    );
    let budget = EvalBudget::new(u64::MAX - 1);
    let sw = Stopwatch::start();
    let dl = sw.deadline(Some(0.01));
    let t0 = Instant::now();
    let used = {
        let guard = BudgetedTarget::new(&fast, &budget, u64::MAX - 1, u64::MAX, dl);
        while guard.log_density(&[0.1, -0.2]).is_finite() {}
        assert!(guard.exhausted());
        guard.used()
    };
    assert_eq!(budget.used(), used, "Drop must refund exact unspent lease");
    assert!(
        t0.elapsed() < Duration::from_millis(100),
        "fast target overshot 10 ms deadline: {:?}",
        t0.elapsed()
    );
}

/// P1 #1 regression: unsupported `log_density_hvp` refunds must NEVER bypass deadline polling
/// on capped `BudgetedTarget`, capped `ChainBudgetGuard`, or uncapped `ChainBudgetGuard`
/// (both when the deadline is already expired and when it expires after fast-stride warmup).
#[test]
fn expired_deadline_stops_repeated_unsupported_hvp_on_capped_and_uncapped_guards() {
    let target = FnTarget::new(
        2,
        |x: &[f64]| -0.5 * (x[0] * x[0] + x[1] * x[1]),
        |x: &[f64], g: &mut [f64]| {
            g[0] = -x[0];
            g[1] = -x[1];
            -0.5 * (x[0] * x[0] + x[1] * x[1])
        },
    );
    let x = [0.25, -0.5];
    let v = [1.0, 0.0];

    for warm_up_stride in [false, true] {
        // (a) Capped `BudgetedTarget`
        let sw = Stopwatch::start();
        let dl = sw.deadline(Some(0.004));
        let budget = EvalBudget::new(10_000);
        let guard = BudgetedTarget::new(&target, &budget, 10_000, u64::MAX, dl);
        if warm_up_stride {
            for _ in 0..40 {
                let _ = guard.log_density(&x);
            }
        }
        std::thread::sleep(Duration::from_millis(10));
        let mut hv = [0.0; 2];
        let mut refused = false;
        for _ in 0..64 {
            if let Some(lp) = guard.log_density_hvp(&x, &v, &mut hv) {
                assert_eq!(lp, f64::NEG_INFINITY);
                refused = true;
                break;
            }
        }
        assert!(
            refused && guard.exhausted(),
            "capped BudgetedTarget bypassed expired deadline on unsupported HVP (warm={warm_up_stride})"
        );

        // (b) Capped `ChainBudgetGuard`
        let sw2 = Stopwatch::start();
        let dl2 = sw2.deadline(Some(0.004));
        let budget2 = EvalBudget::new(10_000);
        let cguard = ChainBudgetGuard::new(&target, &budget2, 10_000, u64::MAX, dl2);
        if warm_up_stride {
            for _ in 0..40 {
                let _ = cguard.log_density(&x);
            }
        }
        std::thread::sleep(Duration::from_millis(10));
        let mut refused2 = false;
        for _ in 0..64 {
            if let Some(lp) = cguard.log_density_hvp(&x, &v, &mut hv) {
                assert_eq!(lp, f64::NEG_INFINITY);
                refused2 = true;
                break;
            }
        }
        assert!(
            refused2 && cguard.exhausted(),
            "capped ChainBudgetGuard bypassed expired deadline on unsupported HVP (warm={warm_up_stride})"
        );

        // (c) Uncapped `ChainBudgetGuard`
        let sw3 = Stopwatch::start();
        let dl3 = sw3.deadline(Some(0.004));
        let budget3 = EvalBudget::new(u64::MAX);
        let uguard = ChainBudgetGuard::new(&target, &budget3, u64::MAX, u64::MAX, dl3);
        if warm_up_stride {
            for _ in 0..40 {
                let _ = uguard.log_density(&x);
            }
        }
        std::thread::sleep(Duration::from_millis(10));
        let mut refused3 = false;
        for _ in 0..64 {
            if let Some(lp) = uguard.log_density_hvp(&x, &v, &mut hv) {
                assert_eq!(lp, f64::NEG_INFINITY);
                refused3 = true;
                break;
            }
        }
        assert!(
            refused3 && uguard.exhausted(),
            "uncapped ChainBudgetGuard bypassed expired deadline on unsupported HVP (warm={warm_up_stride})"
        );
    }
}

/// P1 #2 & P2 #9 regression: true contention on a SINGLE shared `Arc<BudgetedTarget>` with
/// finite `local_cap = 100`, shared `cap = 1600`, and 4 barrier-synchronized threads MUST
/// complete all 100 evaluations without premature exhaustion and report exact `used()`.
#[test]
fn shared_arc_budgeted_target_finite_local_cap_no_premature_exhaustion() {
    for _trial in 0..16 {
        let actual_calls = AtomicU64::new(0);
        let target = FnTarget::new(
            2,
            |x: &[f64]| {
                actual_calls.fetch_add(1, Ordering::Relaxed);
                -0.5 * (x[0] * x[0] + x[1] * x[1])
            },
            |x: &[f64], g: &mut [f64]| {
                actual_calls.fetch_add(1, Ordering::Relaxed);
                g[0] = -x[0];
                g[1] = -x[1];
                -0.5 * (x[0] * x[0] + x[1] * x[1])
            },
        );
        let budget = EvalBudget::new(1_600);
        let guard = Arc::new(BudgetedTarget::new(&target, &budget, 1_600, 100, None));
        let barrier = Arc::new(Barrier::new(4));
        let accepted = AtomicU64::new(0);
        std::thread::scope(|s| {
            for _ in 0..4 {
                let g = Arc::clone(&guard);
                let b = Arc::clone(&barrier);
                let acc = &accepted;
                s.spawn(move || {
                    b.wait();
                    for _ in 0..120 {
                        let lp = g.log_density(&[0.1, -0.2]);
                        assert!(g.used() <= 100, "used() exceeded local_cap: {}", g.used());
                        if lp.is_finite() {
                            acc.fetch_add(1, Ordering::Relaxed);
                        } else {
                            break;
                        }
                    }
                });
            }
        });
        assert_eq!(
            accepted.load(Ordering::Relaxed),
            100,
            "premature exhaustion on shared Arc<BudgetedTarget>"
        );
        assert_eq!(actual_calls.load(Ordering::Relaxed), 100);
        assert_eq!(guard.used(), 100);
        assert!(guard.exhausted());
        drop(guard);
        assert_eq!(budget.used(), 100);
    }
}

/// P1 #3 regression: barrier-controlled parallel chains with `local_cap = per_chain_evals`
/// cannot starve a sibling chain even when one chain holds its guard alive past completion.
#[test]
fn parallel_chain_guards_with_per_chain_local_cap_cannot_starve_sibling() {
    let target = FnTarget::new(
        2,
        |x: &[f64]| -0.5 * (x[0] * x[0] + x[1] * x[1]),
        |x: &[f64], g: &mut [f64]| {
            g[0] = -x[0];
            g[1] = -x[1];
            -0.5 * (x[0] * x[0] + x[1] * x[1])
        },
    );
    let cap = 1_000_u64;
    let per_chain = cap / 2;
    let budget = EvalBudget::new(cap);
    let first_done = Barrier::new(2);
    let second_done = Barrier::new(2);
    let (target_ref, budget_ref, first_barrier, second_barrier) =
        (&target, &budget, &first_done, &second_done);
    std::thread::scope(|s| {
        s.spawn(move || {
            let guard = BudgetedTarget::new(target_ref, budget_ref, cap, per_chain, None);
            for _ in 0..per_chain {
                assert!(guard.log_density(&[0.0, 0.0]).is_finite());
            }
            // Hold `guard` alive while Chain B runs its full `per_chain` allocation.
            first_barrier.wait();
            second_barrier.wait();
            assert_eq!(guard.used(), per_chain);
        });
        s.spawn(move || {
            first_barrier.wait();
            let guard = BudgetedTarget::new(target_ref, budget_ref, cap, per_chain, None);
            let mut ok = 0_u64;
            for _ in 0..per_chain {
                if guard.log_density(&[0.0, 0.0]).is_finite() {
                    ok += 1;
                }
            }
            second_barrier.wait();
            assert_eq!(ok, per_chain, "sibling chain starved by live guard lease");
            assert!(!guard.exhausted());
        });
    });
    assert_eq!(budget.used(), cap);
}

/// P2 #9 regression: mixed supported HVP (charges 2 evals) and unsupported HVP (refunds 2
/// evals) across capped and uncapped `BudgetedTarget` and `ChainBudgetGuard`, including
/// tight-remainder refusal when only 1 eval remains.
#[test]
fn mixed_supported_and_unsupported_hvp_metering_for_both_guards() {
    struct HvpQuadratic {
        hvp_calls: AtomicU64,
        val_calls: AtomicU64,
    }
    impl Target for HvpQuadratic {
        fn dim(&self) -> usize {
            2
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            self.val_calls.fetch_add(1, Ordering::Relaxed);
            -0.5 * (x[0] * x[0] + x[1] * x[1])
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            self.val_calls.fetch_add(1, Ordering::Relaxed);
            grad[0] = -x[0];
            grad[1] = -x[1];
            -0.5 * (x[0] * x[0] + x[1] * x[1])
        }
        fn log_density_hvp(&self, x: &[f64], v: &[f64], hvp_out: &mut [f64]) -> Option<f64> {
            self.hvp_calls.fetch_add(1, Ordering::Relaxed);
            hvp_out[0] = -v[0];
            hvp_out[1] = -v[1];
            Some(-0.5 * (x[0] * x[0] + x[1] * x[1]))
        }
    }

    let unsupported = FnTarget::new(
        2,
        |x: &[f64]| -0.5 * (x[0] * x[0] + x[1] * x[1]),
        |x: &[f64], g: &mut [f64]| {
            g[0] = -x[0];
            g[1] = -x[1];
            -0.5 * (x[0] * x[0] + x[1] * x[1])
        },
    );
    let x = [0.5, -0.5];
    let v = [1.0, 2.0];
    let mut hv = [0.0; 2];

    for &cap in &[5_u64, u64::MAX] {
        // 1. Supported HVP on `BudgetedTarget`
        let quad = HvpQuadratic {
            hvp_calls: AtomicU64::new(0),
            val_calls: AtomicU64::new(0),
        };
        let budget = EvalBudget::new(cap);
        {
            let g = BudgetedTarget::new(&quad, &budget, cap, 5, None);
            assert!(g.log_density(&x).is_finite()); // 1
            assert!(g.log_density_hvp(&x, &v, &mut hv).unwrap().is_finite()); // +2 = 3
            assert_eq!(hv, [-1.0, -2.0]);
            assert!(g.log_density_hvp(&x, &v, &mut hv).unwrap().is_finite()); // +2 = 5
            assert_eq!(g.used(), 5);
            // Next HVP exceeds local_cap=5 -> refused with Some(-inf)
            assert_eq!(g.log_density_hvp(&x, &v, &mut hv), Some(f64::NEG_INFINITY));
            assert!(g.exhausted());
            assert_eq!(g.used(), 5);
        }
        assert_eq!(quad.val_calls.load(Ordering::Relaxed), 1);
        assert_eq!(quad.hvp_calls.load(Ordering::Relaxed), 2);
        assert_eq!(budget.used(), 5);

        // 2. Supported HVP on `ChainBudgetGuard` (also check remainder 1 < 2 refuses HVP)
        let quad2 = HvpQuadratic {
            hvp_calls: AtomicU64::new(0),
            val_calls: AtomicU64::new(0),
        };
        let budget2 = EvalBudget::new(cap);
        {
            let g = ChainBudgetGuard::new(&quad2, &budget2, cap, 4, None);
            assert!(g.log_density(&x).is_finite()); // 1
            assert!(g.log_density_hvp(&x, &v, &mut hv).unwrap().is_finite()); // +2 = 3
            assert_eq!(g.used(), 3);
            // Only 1 eval left (< 2 needed for HVP) -> must refuse cleanly
            assert_eq!(g.log_density_hvp(&x, &v, &mut hv), Some(f64::NEG_INFINITY));
            assert!(g.exhausted());
            assert_eq!(g.used(), 3);
        }
        assert_eq!(quad2.val_calls.load(Ordering::Relaxed), 1);
        assert_eq!(quad2.hvp_calls.load(Ordering::Relaxed), 1);
        assert_eq!(budget2.used(), 3);

        // 3. Unsupported HVP interleaved with `log_density` refunds cleanly for both guards
        let budget3 = EvalBudget::new(cap);
        {
            let g = BudgetedTarget::new(&unsupported, &budget3, cap, 5, None);
            assert!(g.log_density(&x).is_finite());
            assert!(g.log_density_hvp(&x, &v, &mut hv).is_none());
            assert!(g.log_density(&x).is_finite());
            assert_eq!(g.used(), 2);
        }
        assert_eq!(budget3.used(), 2);

        let budget4 = EvalBudget::new(cap);
        {
            let g = ChainBudgetGuard::new(&unsupported, &budget4, cap, 5, None);
            assert!(g.log_density(&x).is_finite());
            assert!(g.log_density_hvp(&x, &v, &mut hv).is_none());
            assert!(g.log_density(&x).is_finite());
            assert_eq!(g.used(), 2);
        }
        assert_eq!(budget4.used(), 2);
    }
}

/// P2 #9 regression: panicking mid-lease inside `inner` unwinds and runs `Drop::drop` on
/// both `BudgetedTarget` and `ChainBudgetGuard`, refunding every unspent leased evaluation.
#[test]
fn catch_unwind_refunds_unspent_partial_lease_for_both_guards() {
    for use_chain_guard in [false, true] {
        let calls = AtomicU64::new(0);
        let panicking = FnTarget::new(
            2,
            |x: &[f64]| {
                let c = calls.fetch_add(1, Ordering::Relaxed) + 1;
                assert!(c != 4, "deliberate panic on eval 4");
                -0.5 * (x[0] * x[0] + x[1] * x[1])
            },
            |x: &[f64], g: &mut [f64]| {
                g[0] = -x[0];
                g[1] = -x[1];
                -0.5 * (x[0] * x[0] + x[1] * x[1])
            },
        );
        let budget = EvalBudget::new(10_000);
        let res = catch_unwind(AssertUnwindSafe(|| {
            if use_chain_guard {
                let guard = ChainBudgetGuard::new(&panicking, &budget, 10_000, u64::MAX, None);
                for _ in 0..10 {
                    let _ = guard.log_density(&[0.1, 0.2]);
                }
            } else {
                let guard = BudgetedTarget::new(&panicking, &budget, 10_000, u64::MAX, None);
                for _ in 0..10 {
                    let _ = guard.log_density(&[0.1, 0.2]);
                }
            }
        }));
        assert!(res.is_err(), "expected deliberate panic on eval 4");
        assert_eq!(calls.load(Ordering::Relaxed), 4);
        assert_eq!(
            budget.used(),
            4,
            "Drop after unwind leaked unspent lease (chain_guard={use_chain_guard}): budget.used()={}",
            budget.used()
        );
    }
}

// ==========================================================================================
// Bad-Condition Permanent Tests: Pathfinder
// ==========================================================================================

/// Saddle point / indefinite Hessian: starting directly at the exact saddle `(0, 0, ...)` of
/// a symmetric bimodal Gaussian mixture must trigger the `sym_eig` fallback (when direct
/// Cholesky fails on `-H`) and escape cleanly into a certified local maximum.
#[test]
fn pathfinder_bad_condition_saddle_sym_eig_fallback_escapes_cleanly() {
    let d = 6;
    let shift = 3.5;
    let lp = move |x: &[f64]| {
        let rest: f64 = x[1..].iter().map(|v| v * v).sum();
        let a = -0.5 * ((x[0] - shift).powi(2) + rest) + 0.5_f64.ln() - d as f64 * HALF_LN_2PI;
        let b = -0.5 * ((x[0] + shift).powi(2) + rest) + 0.5_f64.ln() - d as f64 * HALF_LN_2PI;
        logsumexp(&[a, b])
    };
    let t = FnTarget::new(d, lp, move |x: &[f64], g: &mut [f64]| {
        let rest: f64 = x[1..].iter().map(|v| v * v).sum();
        let a = -0.5 * ((x[0] - shift).powi(2) + rest) + 0.5_f64.ln() - d as f64 * HALF_LN_2PI;
        let b = -0.5 * ((x[0] + shift).powi(2) + rest) + 0.5_f64.ln() - d as f64 * HALF_LN_2PI;
        let l = logsumexp(&[a, b]);
        let wa = (a - l).exp();
        let wb = (b - l).exp();
        g[0] = -(wa * (x[0] - shift) + wb * (x[0] + shift));
        for i in 1..d {
            g[i] = -x[i];
        }
        l
    });
    let cfg = PathfinderConfig::new(10_000, 11, 0.05);
    let pf = pathfinder(&t, Some(&vec![0.0; d]), &cfg).unwrap();
    assert!(pf.saddle_escapes >= 1, "expected saddle escape: {pf:?}");
    assert!(
        pf.laplace.is_some(),
        "expected certified maximum after escape"
    );
    assert!(
        (pf.mode[0].abs() - shift).abs() < 0.05,
        "did not reach either mode: {:?}",
        pf.mode
    );
}

/// Non-quadratic curved Rosenbrock (`D = 2, 16, 32`), `D = 1` scalar target, and
/// zero-curvature / flat direction (`ln p(x) = -0.5 x_0^2`, flat in `x_1`) must all return
/// finite, well-formed Gaussian proposals without panicking or diverging.
#[test]
fn pathfinder_bad_conditions_rosenbrock_1d_and_flat_direction() {
    // 1. Curved Rosenbrock in D = 2, 16, 32 (b = 10 so debug runs stay fast < 1s).
    for &d in &[2_usize, 16, 32] {
        let t = rosenbrock_b(d, 10.0);
        let init: Vec<f64> = (0..d)
            .map(|i| if i % 2 == 0 { -0.5 } else { 0.5 })
            .collect();
        let pf = pathfinder(&t, Some(&init), &PathfinderConfig::new(10_000, 19, 0.05)).unwrap();
        assert!(pf.elbo.is_finite(), "Rosenbrock D={d} non-finite ELBO");
        assert!(
            pf.laplace.is_some(),
            "Rosenbrock D={d} failed to certify mode: {:?}",
            pf.mode
        );
        for &m in &pf.mode {
            assert!(
                (m - 1.0).abs() < 1e-2,
                "Rosenbrock D={d} mode off: {:?}",
                pf.mode
            );
        }
    }

    // 2. 1D scalar target `N(3.0, 0.5^2)`.
    let t1 = FnTarget::new(
        1,
        |x: &[f64]| -2.0 * (x[0] - 3.0).powi(2),
        |x: &[f64], g: &mut [f64]| {
            g[0] = -4.0 * (x[0] - 3.0);
            -2.0 * (x[0] - 3.0).powi(2)
        },
    );
    let pf1 = pathfinder(&t1, Some(&[-2.0]), &PathfinderConfig::new(2_000, 3, 0.05)).unwrap();
    assert!((pf1.mode[0] - 3.0).abs() < 1e-3, "1D mode: {:?}", pf1.mode);
    assert!(pf1.laplace.is_some());
    assert!((pf1.laplace.as_ref().unwrap().cov()[0] - 0.25).abs() < 1e-3);

    // 3. Zero-curvature / flat direction (`ln p(x) = -0.5 x_0^2 + 0 * x_1`):
    //    `-H` is positive semidefinite (rank 1, zero eigenvalue along `x_1`). Direct Cholesky
    //    fails, `sym_eig` sees `l_min == 0`, and Pathfinder must return a finite Gaussian.
    let flat = FnTarget::new(
        2,
        |x: &[f64]| -0.5 * x[0] * x[0],
        |x: &[f64], g: &mut [f64]| {
            g[0] = -x[0];
            g[1] = 0.0;
            -0.5 * x[0] * x[0]
        },
    );
    let pff = pathfinder(
        &flat,
        Some(&[2.5, 1.0]),
        &PathfinderConfig::new(2_000, 5, 0.05),
    )
    .unwrap();
    assert!(pff.elbo.is_finite(), "flat target non-finite ELBO");
    assert!(
        pff.mode[0].abs() < 1e-2,
        "flat target x_0 mode: {:?}",
        pff.mode
    );
    assert!(pff.q.chol.iter().all(|v| v.is_finite()));

    // 4. `multipath_basins` regression on 2D multimodal target (2 well-separated modes).
    let bimodal = FnTarget::new(
        2,
        |x: &[f64]| {
            let a = -0.5 * ((x[0] - 4.0).powi(2) + x[1].powi(2));
            let b = -0.5 * ((x[0] + 4.0).powi(2) + x[1].powi(2));
            logsumexp(&[a, b])
        },
        |x: &[f64], g: &mut [f64]| {
            let a = -0.5 * ((x[0] - 4.0).powi(2) + x[1].powi(2));
            let b = -0.5 * ((x[0] + 4.0).powi(2) + x[1].powi(2));
            let l = logsumexp(&[a, b]);
            let wa = (a - l).exp();
            let wb = (b - l).exp();
            g[0] = -(wa * (x[0] - 4.0) + wb * (x[0] + 4.0));
            g[1] = -x[1];
            l
        },
    );
    let mp = multipath_basins(
        &bimodal,
        None,
        &PathfinderConfig::new(10_000, 7, 0.05),
        0.05,
    )
    .unwrap();
    assert_eq!(mp.basins.len(), 2, "expected 2 basins, got {:?}", mp.hits);
}

// ==========================================================================================
// Release Benchmarks (Before vs After)
// ==========================================================================================

#[test]
#[ignore = "manual release benchmark for Win #18"]
#[allow(clippy::too_many_lines)]
fn bench_win18_budget_and_pathfinder() {
    // --- 1. BudgetedTarget & ChainBudgetGuard benchmark (10D cheap quadratic target) ---
    let cheap10 = FnTarget::new(
        10,
        |x: &[f64]| -0.5 * x.iter().map(|v| v * v).sum::<f64>(),
        |x: &[f64], g: &mut [f64]| {
            let mut s = 0.0;
            for (gi, &xi) in g.iter_mut().zip(x) {
                *gi = -xi;
                s += xi * xi;
            }
            -0.5 * s
        },
    );
    let x10 = [0.25_f64; 10];
    let evals_per_thread = 100_000_u64;
    for &threads in &[1_usize, 4, 8, 16] {
        for with_deadline in [false, true] {
            let cap = evals_per_thread * threads as u64 + 10_000;
            let budget = EvalBudget::new(cap);
            let sw = Stopwatch::start();
            let dl = with_deadline.then(|| sw.deadline(Some(60.0)).unwrap());
            let total_done = AtomicU64::new(0);
            let t0 = Instant::now();
            std::thread::scope(|s| {
                for _ in 0..threads {
                    s.spawn(|| {
                        let guard = BudgetedTarget::new(&cheap10, &budget, cap, u64::MAX, dl);
                        let mut acc = 0.0;
                        let mut g = [0.0; 10];
                        for _ in 0..evals_per_thread {
                            acc += guard.log_density_grad(&x10, &mut g);
                        }
                        std::hint::black_box(acc);
                        total_done.fetch_add(guard.used(), Ordering::Relaxed);
                    });
                }
            });
            let dt = t0.elapsed();
            let total = total_done.load(Ordering::Relaxed);
            let ns_per_eval = dt.as_nanos() as f64 / evals_per_thread as f64;
            println!(
                "BENCH BudgetedTarget   threads={threads:2} dl={with_deadline:5} ns/eval/thread={ns_per_eval:7.2} total_ms={:.2} used={}",
                dt.as_secs_f64() * 1e3,
                budget.used()
            );
            assert_eq!(total, evals_per_thread * threads as u64);
            assert_eq!(budget.used(), total);

            // Same workload with per-chain non-Sync `ChainBudgetGuard` (zero per-eval atomics).
            let budget2 = EvalBudget::new(cap);
            let sw2 = Stopwatch::start();
            let dl2 = with_deadline.then(|| sw2.deadline(Some(60.0)).unwrap());
            let total_done2 = AtomicU64::new(0);
            let t1 = Instant::now();
            std::thread::scope(|s| {
                for _ in 0..threads {
                    s.spawn(|| {
                        let guard = ChainBudgetGuard::new(&cheap10, &budget2, cap, u64::MAX, dl2);
                        let mut acc = 0.0;
                        let mut g = [0.0; 10];
                        for _ in 0..evals_per_thread {
                            acc += guard.log_density_grad(&x10, &mut g);
                        }
                        std::hint::black_box(acc);
                        total_done2.fetch_add(guard.used(), Ordering::Relaxed);
                    });
                }
            });
            let dt2 = t1.elapsed();
            let total2 = total_done2.load(Ordering::Relaxed);
            let ns_per_eval2 = dt2.as_nanos() as f64 / evals_per_thread as f64;
            println!(
                "BENCH ChainBudgetGuard threads={threads:2} dl={with_deadline:5} ns/eval/thread={ns_per_eval2:7.2} total_ms={:.2} used={}",
                dt2.as_secs_f64() * 1e3,
                budget2.used()
            );
            assert_eq!(total2, evals_per_thread * threads as u64);
            assert_eq!(budget2.used(), total2);
        }
    }

    // --- 2. Pathfinder benchmarks ---
    {
        let tw = rotated_gaussian(32);
        let _ = pathfinder(&tw, None, &PathfinderConfig::new(5_000, 1, 0.05));
    }
    for &d in &[100_usize, 200] {
        let t = rotated_gaussian(d);
        let init: Vec<f64> = (0..d)
            .map(|i| if i % 2 == 0 { 2.0 } else { -1.5 })
            .collect();
        let cfg = PathfinderConfig::new(50_000, 42, 0.05);
        let t0 = Instant::now();
        let pf = pathfinder(&t, Some(&init), &cfg).unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        println!(
            "BENCH Pathfinder RotGauss D={d:3}: wall={ms:8.2} ms  evals={:5}  iters={:3}  elbo={:10.3}  laplace={}",
            pf.n_evals,
            pf.iterations,
            pf.elbo,
            pf.laplace.is_some()
        );
    }

    for &d in &[32_usize, 64] {
        let t = rosenbrock_b(d, 10.0);
        let init: Vec<f64> = (0..d)
            .map(|i| if i % 2 == 0 { -0.5 } else { 0.5 })
            .collect();
        let cfg = PathfinderConfig::new(50_000, 42, 0.05);
        let t0 = Instant::now();
        let pf = pathfinder(&t, Some(&init), &cfg).unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        println!(
            "BENCH Pathfinder Rosenbrock(b=10) D={d:2}: wall={ms:8.2} ms  evals={:5}  iters={:3}  elbo={:10.3}  laplace={}",
            pf.n_evals,
            pf.iterations,
            pf.elbo,
            pf.laplace.is_some()
        );
    }

    {
        let d = 100;
        let t = rotated_funnel(d);
        let cfg = PathfinderConfig::new(15_000, 7, 0.05);
        let t0 = Instant::now();
        let mp = multipath_basins(&t, None, &cfg, 0.05).unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        println!(
            "BENCH MultipathBasins RotFunnel D={d}: wall={ms:8.2} ms  evals={:5}  basins={}  launches={}  best_elbo={:10.3}",
            mp.n_evals,
            mp.basins.len(),
            mp.launches,
            mp.basins[0].elbo
        );
    }
}

/// Fail-closed check: once `EvalBudget::abort()` trips, a `LocalBudgetGuard` holding an active
/// chunk lease must immediately stop granting evaluations and refund its unspent lease on drop.
#[test]
fn local_budget_guard_respects_abort_mid_lease() {
    use numenomics_cascade::cascade::plan::LocalBudgetGuard;

    let calls = AtomicU64::new(0);
    let target = FnTarget::new(
        3,
        |x: &[f64]| {
            calls.fetch_add(1, Ordering::Relaxed);
            -0.5 * x.iter().map(|v| v * v).sum::<f64>()
        },
        |x: &[f64], g: &mut [f64]| {
            calls.fetch_add(1, Ordering::Relaxed);
            for (gi, &xi) in g.iter_mut().zip(x) {
                *gi = -xi;
            }
            -0.5 * x.iter().map(|v| v * v).sum::<f64>()
        },
    );
    let budget = EvalBudget::new(10_000);
    {
        let guard = LocalBudgetGuard::new(&target, &budget, 10_000, u64::MAX, None);
        // Take a few evals so `guard` holds a non-empty chunk lease (> 1 remaining).
        assert!(guard.take());
        assert!(guard.take());
        assert!(!guard.exhausted());

        // Abort the shared budget externally; guard must fail closed immediately.
        budget.abort();
        assert!(guard.exhausted());
        assert!(!guard.take());
        let lp = guard.log_density(&[0.1, 0.2, 0.3]);
        assert!(lp.is_infinite() && lp.is_sign_negative());
        assert_eq!(calls.load(Ordering::Relaxed), 0);
        assert_eq!(guard.used(), 2);
    }
    // Unspent lease refunded accurately on drop.
    assert_eq!(budget.used(), 2);
}

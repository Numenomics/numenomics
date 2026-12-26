//! Adversarial and determinism tests for Win #42:
//! parallel chains for non-threaded oracles when pure-Rust `CompiledDensity` is active.

use std::collections::HashSet;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::thread::{self, ThreadId};

use numenomics_ir::ModelGraph;
use numenomics_ir::graph::{Expr, FactorGraph, FactorKind};
use numenomics_ir::schema::VarType;
use numenomics_vnext::cascade::v06::{V06RunConfig, run_cascade_v06_with_model};
use numenomics_vnext::target::Target;

/// 6D hierarchical funnel: `x_0 ~ normal(3, 1)`, `x_{1..5} ~ normal(0, exp(x_0 / 6))`.
/// Non-quadratic (exercises full `AdaptiveWalnuts`, never the constant-Hessian shortcut) and
/// cleanly liftable to a pure-Rust `CompiledDensity`.
fn funnel_graph(mean0: f64) -> FactorGraph {
    let mut g = FactorGraph::new();
    let x = g.add_block("x", VarType::Continuous, &[6], false).unwrap();
    let args = [g.var(x, 0), Expr::c(mean0), Expr::c(1.0)];
    g.add_factor("x0", FactorKind::Normal, &args).unwrap();
    for j in 1..6 {
        let scale = (g.var(x, 0) * Expr::c(1.0 / 6.0)).exp();
        let args = [g.var(x, j), Expr::c(0.0), scale];
        g.add_factor(format!("x{j}"), FactorKind::Normal, &args)
            .unwrap();
    }
    g
}

/// Oracle simulating a strictly non-`STAN_THREADS` shared library: panics immediately if two
/// threads ever overlap inside `log_density`, `log_density_grad`, or `log_density_hvp`.
struct StrictNonThreadedTarget {
    dim: usize,
    graph: FactorGraph,
    /// Optional discrepancy added for `x[0] > defect_knot` (forces audit failure when `knot`
    /// lies in the posterior mode away from origin probes, or certification failure when
    /// `knot` is negative/small).
    defect_knot: Option<f64>,
    defect_weight: f64,
    in_flight: AtomicUsize,
    max_concurrent: AtomicUsize,
    total_calls: AtomicU64,
    threads: Mutex<HashSet<ThreadId>>,
}

impl StrictNonThreadedTarget {
    fn new(dim: usize, graph: FactorGraph) -> Self {
        Self {
            dim,
            graph,
            defect_knot: None,
            defect_weight: 0.0,
            in_flight: AtomicUsize::new(0),
            max_concurrent: AtomicUsize::new(0),
            total_calls: AtomicU64::new(0),
            threads: Mutex::new(HashSet::new()),
        }
    }

    fn with_defect(mut self, knot: f64, weight: f64) -> Self {
        self.defect_knot = Some(knot);
        self.defect_weight = weight;
        self
    }

    fn enter(&self) {
        let active = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.max_concurrent.fetch_max(active, Ordering::SeqCst);
        assert_eq!(
            active, 1,
            "DATA RACE: concurrent entry into StrictNonThreadedTarget (in_flight={active})"
        );
        self.total_calls.fetch_add(1, Ordering::Relaxed);
        if let Ok(mut set) = self.threads.lock() {
            set.insert(thread::current().id());
        }
        // Widen any race window if two threads ever tried to enter simultaneously.
        thread::yield_now();
    }

    fn leave(&self) {
        self.in_flight.fetch_sub(1, Ordering::SeqCst);
    }

    fn max_concurrent(&self) -> usize {
        self.max_concurrent.load(Ordering::SeqCst)
    }

    fn total_calls(&self) -> u64 {
        self.total_calls.load(Ordering::Relaxed)
    }

    fn unique_thread_count(&self) -> usize {
        self.threads.lock().expect("thread set lock").len()
    }
}

impl Target for StrictNonThreadedTarget {
    fn dim(&self) -> usize {
        self.dim
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        self.enter();
        let mut g = vec![0.0; x.len()];
        let mut lp = self.graph.eval_log_density_grad(x, &mut g).unwrap();
        if let Some(knot) = self.defect_knot {
            let excess = (x[0] - knot).max(0.0);
            lp -= self.defect_weight * excess * excess;
        }
        self.leave();
        lp
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        self.enter();
        let mut lp = self.graph.eval_log_density_grad(x, grad).unwrap();
        if let Some(knot) = self.defect_knot {
            let excess = (x[0] - knot).max(0.0);
            lp -= self.defect_weight * excess * excess;
            grad[0] -= 2.0 * self.defect_weight * excess;
        }
        self.leave();
        lp
    }

    fn log_density_hvp(&self, _x: &[f64], _v: &[f64], _hvp_out: &mut [f64]) -> Option<f64> {
        self.enter();
        self.leave();
        None
    }
}

fn draw_bits(draws: &[f64]) -> Vec<u64> {
    draws.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn effective_parallel_chains_truth_table_and_backward_compat() {
    let default_cfg = V06RunConfig::default();
    assert!(default_cfg.parallel_chains);
    assert!(
        !default_cfg.parallel_chains_when_compiled,
        "default must be false for backward compatibility"
    );

    let serial_legacy = V06RunConfig {
        parallel_chains: false,
        ..V06RunConfig::default()
    };
    assert!(!serial_legacy.effective_parallel_chains(false));
    assert!(!serial_legacy.effective_parallel_chains(true));

    let opt_in = V06RunConfig {
        parallel_chains: false,
        parallel_chains_when_compiled: true,
        ..V06RunConfig::default()
    };
    assert!(!opt_in.effective_parallel_chains(false));
    assert!(opt_in.effective_parallel_chains(true));

    let always_par = V06RunConfig {
        parallel_chains: true,
        parallel_chains_when_compiled: false,
        ..V06RunConfig::default()
    };
    assert!(always_par.effective_parallel_chains(false));
    assert!(always_par.effective_parallel_chains(true));
}

#[test]
fn compiled_parallel_chains_zero_oracle_concurrency_and_bit_identical() {
    let g = funnel_graph(3.0);
    let mg = ModelGraph::from_factor_graph("stan", g.clone());

    let oracle_serial = StrictNonThreadedTarget::new(6, g.clone());
    let cfg_serial = V06RunConfig {
        n_chains: 4,
        draws_per_chain: 40,
        seed: 2026,
        parallel_chains: false,
        parallel_chains_when_compiled: false,
        enable_whitebox_schur: false,
        ..V06RunConfig::default()
    };
    let out_serial = run_cascade_v06_with_model(&oracle_serial, Some(&mg), &cfg_serial);
    assert!(
        !out_serial.abstained,
        "serial run abstained: {:?}",
        out_serial.abstain_reason
    );
    assert!(out_serial.diagnostics.compiled_density_active);

    let oracle_par = StrictNonThreadedTarget::new(6, g);
    let cfg_par = V06RunConfig {
        parallel_chains_when_compiled: true,
        ..cfg_serial
    };
    let out_par = run_cascade_v06_with_model(&oracle_par, Some(&mg), &cfg_par);
    assert!(
        !out_par.abstained,
        "compiled-parallel run abstained: {:?}",
        out_par.abstain_reason
    );
    assert!(out_par.diagnostics.compiled_density_active);

    // Zero concurrent oracle calls; all oracle probes ran sequentially on the calling thread.
    assert_eq!(oracle_par.max_concurrent(), 1);
    assert_eq!(oracle_par.unique_thread_count(), 1);
    assert!(
        oracle_par.total_calls() < out_par.diagnostics.total_evals / 4,
        "expected almost all evaluations on pure-Rust CompiledDensity, got oracle={} total={}",
        oracle_par.total_calls(),
        out_par.diagnostics.total_evals
    );

    // Bit-identical draws and evaluation counts vs serial.
    assert_eq!(out_par.n_chains(), out_serial.n_chains());
    assert_eq!(out_par.draws_per_chain(), out_serial.draws_per_chain());
    assert_eq!(
        draw_bits(&out_par.flat_draws()),
        draw_bits(&out_serial.flat_draws()),
        "compiled-parallel draws must be bit-identical to serial draws"
    );
    assert_eq!(
        out_par.diagnostics.total_evals,
        out_serial.diagnostics.total_evals
    );
    assert_eq!(
        out_par.diagnostics.oracle_evals,
        out_serial.diagnostics.oracle_evals
    );
}

#[test]
fn uncertified_fallback_stays_strictly_serial_with_zero_concurrent_oracle_calls() {
    // Mismatching ModelGraph (wrong mean: -3.0 vs +3.0) fails certification at origin probes
    // and must fall back cleanly to serial execution on StrictNonThreadedTarget.
    let true_graph = funnel_graph(3.0);
    let wrong_mg = ModelGraph::from_factor_graph("stan", funnel_graph(-3.0));

    let oracle_serial = StrictNonThreadedTarget::new(6, true_graph.clone());
    let cfg_serial = V06RunConfig {
        n_chains: 4,
        draws_per_chain: 25,
        seed: 42,
        parallel_chains: false,
        parallel_chains_when_compiled: false,
        // `ChildFunnels::fit` unconditionally invokes `par_map` regardless of `parallel_chains`;
        // disable black-box funnel discovery here so `StrictNonThreadedTarget` strictly verifies
        // serial scout + chain execution on uncertified fallback.
        enable_funnel: false,
        enable_whitebox_schur: false,
        ..V06RunConfig::default()
    };
    let out_serial = run_cascade_v06_with_model(&oracle_serial, Some(&wrong_mg), &cfg_serial);
    assert!(!out_serial.abstained);
    assert!(!out_serial.diagnostics.compiled_density_active);

    let oracle_fallback = StrictNonThreadedTarget::new(6, true_graph);
    let cfg_fallback = V06RunConfig {
        parallel_chains_when_compiled: true,
        ..cfg_serial
    };
    let out_fallback = run_cascade_v06_with_model(&oracle_fallback, Some(&wrong_mg), &cfg_fallback);
    assert!(!out_fallback.abstained);
    assert!(!out_fallback.diagnostics.compiled_density_active);
    assert_eq!(oracle_fallback.max_concurrent(), 1);
    assert_eq!(
        oracle_fallback.unique_thread_count(),
        1,
        "uncertified fallback must execute strictly on the calling thread"
    );
    assert_eq!(
        draw_bits(&out_fallback.flat_draws()),
        draw_bits(&out_serial.flat_draws())
    );
}

#[test]
fn audit_failure_fallback_stays_strictly_serial_with_zero_concurrent_oracle_calls() {
    // Posterior mode lives around x_0 = 8.0, far from origin certification probes (scales 0.1..2.0).
    // A defect starting at knot = 6.5 lets certification PASS (compiled parallel chains run!),
    // then forces post-sampling audit to REJECT the compiled draws and fall back serially to the
    // non-threaded oracle.
    let lifted_graph = funnel_graph(8.0);
    let mg = ModelGraph::from_factor_graph("stan", lifted_graph.clone());

    let oracle = StrictNonThreadedTarget::new(6, lifted_graph).with_defect(6.5, 5.0);
    let cfg = V06RunConfig {
        n_chains: 4,
        draws_per_chain: 25,
        seed: 77,
        parallel_chains: false,
        parallel_chains_when_compiled: true,
        // Keep black-box fallback strictly single-threaded without `ChildFunnels::fit`'s
        // unconditional `par_map`.
        enable_funnel: false,
        enable_whitebox_schur: false,
        ..V06RunConfig::default()
    };
    let out = run_cascade_v06_with_model(&oracle, Some(&mg), &cfg);
    assert!(
        !out.abstained,
        "audit-failure fallback abstained: {:?}",
        out.abstain_reason
    );
    assert!(
        !out.diagnostics.compiled_density_active,
        "compiled density must be rejected after audit failure"
    );
    assert!(
        out.diagnostics
            .notes
            .iter()
            .any(|n| n.contains("Compiled density discarded after sampling")),
        "expected audit-rejection note, got: {:?}",
        out.diagnostics.notes
    );
    assert_eq!(oracle.max_concurrent(), 1);
    assert_eq!(
        oracle.unique_thread_count(),
        1,
        "audit and post-audit fallback must stay strictly single-threaded"
    );
}

#[test]
fn no_model_graph_stays_strictly_serial_when_parallel_chains_is_false() {
    let g = funnel_graph(2.0);
    let oracle = StrictNonThreadedTarget::new(6, g);
    let cfg = V06RunConfig {
        n_chains: 4,
        draws_per_chain: 25,
        seed: 99,
        parallel_chains: false,
        parallel_chains_when_compiled: true,
        enable_funnel: false,
        ..V06RunConfig::default()
    };
    let out = run_cascade_v06_with_model(&oracle, None, &cfg);
    assert!(!out.abstained);
    assert!(!out.diagnostics.compiled_density_active);
    assert_eq!(oracle.max_concurrent(), 1);
    assert_eq!(oracle.unique_thread_count(), 1);
}

fn fnv1a_draws(draws: &[f64]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &x in draws {
        for b in x.to_bits().to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

/// Pure-Rust benchmark of `StrictNonThreadedTarget` on a 64D hierarchical funnel (4 & 8 chains).
/// Run with `cargo test --release -p numenomics-vnext --test integration win42_compiled_parallel_chains::-- --ignored --nocapture`.
#[test]
#[ignore = "timing benchmark; run explicitly under --release"]
fn bench_win42_strict_nonthreaded_compiled_parallel() {
    let dim = 64_usize;
    let mut g = FactorGraph::new();
    let x = g
        .add_block("x", VarType::Continuous, &[dim], false)
        .unwrap();
    let args = [g.var(x, 0), Expr::c(0.0), Expr::c(1.0)];
    g.add_factor("x0", FactorKind::Normal, &args).unwrap();
    for j in 1..dim {
        let scale = (g.var(x, 0) * Expr::c(0.25)).exp();
        let args = [g.var(x, j), Expr::c(0.0), scale];
        g.add_factor(format!("x{j}"), FactorKind::Normal, &args)
            .unwrap();
    }
    let mg = ModelGraph::from_factor_graph("stan", g.clone());

    for n_chains in [4_usize, 8_usize] {
        let base_cfg = V06RunConfig {
            n_chains,
            draws_per_chain: 2000,
            seed: 2026,
            parallel_chains: false,
            parallel_chains_when_compiled: false,
            enable_whitebox_schur: false,
            ..V06RunConfig::default()
        };
        let par_cfg = V06RunConfig {
            parallel_chains_when_compiled: true,
            ..base_cfg.clone()
        };

        let oracle_ser = StrictNonThreadedTarget::new(dim, g.clone());
        let t0 = std::time::Instant::now();
        let out_ser = run_cascade_v06_with_model(&oracle_ser, Some(&mg), &base_cfg);
        let dt_ser = t0.elapsed().as_secs_f64();

        let oracle_par = StrictNonThreadedTarget::new(dim, g.clone());
        let t1 = std::time::Instant::now();
        let out_par = run_cascade_v06_with_model(&oracle_par, Some(&mg), &par_cfg);
        let dt_par = t1.elapsed().as_secs_f64();

        assert!(!out_ser.abstained && !out_par.abstained);
        assert!(out_ser.diagnostics.compiled_density_active);
        assert!(out_par.diagnostics.compiled_density_active);
        assert_eq!(oracle_par.max_concurrent(), 1);
        assert_eq!(oracle_par.unique_thread_count(), 1);

        let h_ser = fnv1a_draws(&out_ser.flat_draws());
        let h_par = fnv1a_draws(&out_par.flat_draws());
        assert_eq!(h_ser, h_par, "bit-identical draw hash mismatch");
        assert_eq!(
            draw_bits(&out_ser.flat_draws()),
            draw_bits(&out_par.flat_draws())
        );

        println!(
            "StrictNonThreadedTarget 64D funnel | chains={n_chains} | before(serial)={dt_ser:.3}s | after(compiled_par)={dt_par:.3}s | speedup={:.2}x | total_evals={} | oracle_evals={} | fnv1a={h_par:#018x}",
            dt_ser / dt_par,
            out_par.diagnostics.total_evals,
            out_par.diagnostics.oracle_evals,
        );
    }
}

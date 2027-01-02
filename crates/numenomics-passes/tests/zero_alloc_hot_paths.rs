//! Dedicated `GlobalAlloc` counting-allocator integration test binary guarding
//! against steady-state heap allocations on hot inner loops (`Numenomics/numenomics#334`):
//!
//! 1. Pass 4 `DenseGpBlock` marginal log-density + exact analytic gradient evaluation
//!    (`ReducedPosterior::eval_value_grad`, both specialized and general-lowered paths,
//!    across `n < 32` SIMD fallback and `n >= 32` `faer` blocked LLT + symmetric inverse,
//!    uniform grids with duplicate distances and general non-uniform inputs, plus the
//!    tiny-jitter SPD guard and `reconstruct_flat_into` Matheron conditional reconstruction).
//! 2. Steady-state NUTS and WALNUTS transitions (`nuts_transition`, `leapfrog_step_in_place`,
//!    `omelyan_mn2_step_in_place`) on both synthetic quadratic targets and end-to-end
//!    `ReducedPosterior` (`DenseGpBlock`) targets.
//! 3. Plated non-Normal & `Stage::Data` compiled density evaluations.
//! 4. Pass 3 marginalized HMM (`hmm_forward_val_grad` via `ReducedPosterior::eval_value_grad`
//!    and `eval_value`) across `T = 1`, `T > 1`, specialized & hybrid general-lowered paths,
//!    and tiny-`sd` unscaled fallback, preserving `#345` `OutsideSupport` guards.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;

use numenomics_algo::nuts::{
    LowRankDiagMetric, NutsConfig, SymplecticIntegrator,
    run_nuts_chain_with_pretrained_metric_until,
};
use numenomics_core::oracle::{DensityEvaluator, EvalOutcome, GradEvaluator, OracleError};
use numenomics_model::{Model, Outcome, Posterior};
use numenomics_passes::{
    BoundData, CompileOptions, ReconstructScratch, ReducedPosterior, ReducedScratch, compile_plan,
};
use numenomics_syntax::{ModuleRegistry, compile_source};

/// Thread-scoped counting wrapper around [`System`].
///
/// Uses `const`-initialized ELF thread-local `Cell`s (no `Drop`, zero heap allocations)
/// so parallel tests inside this binary never interfere with one another's counts.
struct CountingAllocator;

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<u64> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<u64> = const { Cell::new(0) };
}

#[inline]
fn record_alloc(bytes: usize) {
    let _ = TRACKING.try_with(|tracking| {
        if tracking.get() {
            let _ = ALLOC_COUNT.try_with(|c| c.set(c.get().saturating_add(1)));
            let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().saturating_add(bytes as u64)));
        }
    });
}

// SAFETY: Delegates every allocation primitive directly to `std::alloc::System` with
// identical layout/pointer preconditions and only updates non-allocating `const` TLS counters.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: Preconditions forwarded verbatim from `GlobalAlloc::alloc`.
        let ptr = unsafe { System.alloc(layout) };
        record_alloc(layout.size());
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: Preconditions forwarded verbatim from `GlobalAlloc::alloc_zeroed`.
        let ptr = unsafe { System.alloc_zeroed(layout) };
        record_alloc(layout.size());
        ptr
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: Preconditions forwarded verbatim from `GlobalAlloc::realloc`.
        let out = unsafe { System.realloc(ptr, layout, new_size) };
        record_alloc(new_size);
        out
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Preconditions forwarded verbatim from `GlobalAlloc::dealloc`.
        unsafe { System.dealloc(ptr, layout) };
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct AllocStats {
    count: u64,
    bytes: u64,
}

struct TrackingGuard;

impl TrackingGuard {
    fn start() -> Self {
        ALLOC_COUNT.with(|c| c.set(0));
        ALLOC_BYTES.with(|b| b.set(0));
        TRACKING.with(|t| t.set(true));
        Self
    }

    fn finish(self) -> AllocStats {
        drop(self);
        AllocStats {
            count: ALLOC_COUNT.with(Cell::get),
            bytes: ALLOC_BYTES.with(Cell::get),
        }
    }
}

impl Drop for TrackingGuard {
    fn drop(&mut self) {
        TRACKING.with(|t| t.set(false));
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, AllocStats) {
    let guard = TrackingGuard::start();
    let res = f();
    let stats = guard.finish();
    (res, stats)
}

fn parse_model(src: &str, name: &str) -> Model {
    compile_source(src, &ModuleRegistry::new(), Some(name))
        .unwrap_or_else(|e| panic!("failed to compile `{name}`: {e:?}"))
}

#[allow(clippy::cast_precision_loss)]
fn build_dense_gp_posterior(
    n: usize,
    grid: bool,
    jitter: f64,
    general_hybrid: bool,
) -> ReducedPosterior {
    let src = if general_hybrid {
        // Extra Student-t prior on a scalar parameter routes through `bind_general`
        // (`compiled_general = Some(lowered)`), testing `forward_map.eval_with_scratch`
        // + `dense_gp_block_val_grad` end-to-end.
        format!(
            r"
model dense_gp_hybrid[N](x: real[N], y: real[N]) {{
    mu0: real ~ student_t(4.0, 0.0, 1.0)
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    k_cov = rbf(x, alpha, ell) + diag({jitter}, N)
    f: real[N] ~ mv_normal(mu0, k_cov)
    plate i in N {{
        observe y[i] ~ normal(f[i], sigma)
    }}
}}
"
        )
    } else {
        format!(
            r"
model dense_gp_bench[N](x: real[N], y: real[N]) {{
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    k_cov = rbf(x, alpha, ell) + diag({jitter}, N)
    f: real[N] ~ mv_normal(zeros(N), k_cov)
    plate i in N {{
        observe y[i] ~ normal(f[i], sigma)
    }}
}}
"
        )
    };
    let entry = if general_hybrid {
        "dense_gp_hybrid"
    } else {
        "dense_gp_bench"
    };
    let model = parse_model(&src, entry);
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile dense GP plan");
    assert_eq!(plan.dense_gp_eliminations.len(), 1);

    let inputs: Vec<f64> = if grid {
        let denom = (n.saturating_sub(1)).max(1) as f64;
        (0..n).map(|i| -2.0 + 4.0 * (i as f64) / denom).collect()
    } else {
        (0..n)
            .map(|i| {
                let t = i as f64;
                0.07 * t + 0.31 * (0.43 * t).sin() + 0.13 * (0.19 * t * t).cos()
            })
            .collect()
    };
    let obs_y: Vec<f64> = inputs
        .iter()
        .enumerate()
        .map(|(i, &x)| (1.1 * x).sin() + 0.15 * ((i as f64) * 1.7).cos())
        .collect();

    let bound = BoundData::new()
        .with_dim("N", n)
        .with_reals("x", inputs)
        .with_reals("y", obs_y);
    ReducedPosterior::bind(plan, &bound).expect("bind dense GP posterior")
}

/// Zero-alloc `GradEvaluator` adapter around `ReducedPosterior` + `ReducedScratch`.
struct ReducedGradAdapter<'a> {
    posterior: &'a ReducedPosterior,
    scratch: ReducedScratch,
    eval_calls: u64,
}

impl<'a> ReducedGradAdapter<'a> {
    fn new(posterior: &'a ReducedPosterior) -> Self {
        Self {
            posterior,
            scratch: ReducedScratch::default(),
            eval_calls: 0,
        }
    }
}

impl DensityEvaluator for ReducedGradAdapter<'_> {
    fn dim(&self) -> usize {
        self.posterior.layout().total_dim
    }

    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        match self.posterior.eval_value(theta, &mut self.scratch) {
            Outcome::Finite(lp) => Ok(EvalOutcome::Finite(lp)),
            Outcome::OutsideSupport => Ok(EvalOutcome::OutsideSupport),
            Outcome::Fault { message, .. } => Err(OracleError::BackendFailure { message }),
        }
    }
}

impl GradEvaluator for ReducedGradAdapter<'_> {
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        self.eval_calls += 1;
        match self
            .posterior
            .eval_value_grad(theta, grad_out, &mut self.scratch)
        {
            Outcome::Finite(lp) => Ok(EvalOutcome::Finite(lp)),
            Outcome::OutsideSupport => Ok(EvalOutcome::OutsideSupport),
            Outcome::Fault { message, .. } => Err(OracleError::BackendFailure { message }),
        }
    }
}

/// Smooth correlated quadratic target (`0` heap allocations) for testing NUTS / WALNUTS
/// integrator and transition allocation discipline in isolation.
struct CorrelatedQuadratic {
    dim: usize,
    inv_scales: Vec<f64>,
    eval_calls: u64,
}

impl CorrelatedQuadratic {
    #[allow(clippy::cast_precision_loss)]
    fn new(dim: usize) -> Self {
        let inv_scales = (0..dim)
            .map(|i| 0.5 + 3.5 * ((i as f64) / (dim.max(1) as f64)))
            .collect();
        Self {
            dim,
            inv_scales,
            eval_calls: 0,
        }
    }
}

impl DensityEvaluator for CorrelatedQuadratic {
    fn dim(&self) -> usize {
        self.dim
    }

    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        let mut lp = 0.0_f64;
        for i in 0..self.dim {
            let x = theta[i];
            lp -= 0.5 * self.inv_scales[i] * x * x;
            if i + 1 < self.dim {
                let d = theta[i + 1] - 0.35 * x;
                lp -= 0.25 * d * d;
            }
        }
        Ok(EvalOutcome::Finite(lp))
    }
}

impl GradEvaluator for CorrelatedQuadratic {
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        self.eval_calls += 1;
        grad_out.fill(0.0);
        let mut lp = 0.0_f64;
        for i in 0..self.dim {
            let x = theta[i];
            let s = self.inv_scales[i];
            lp -= 0.5 * s * x * x;
            grad_out[i] -= s * x;
            if i + 1 < self.dim {
                let d = theta[i + 1] - 0.35 * x;
                lp -= 0.25 * d * d;
                grad_out[i + 1] -= 0.5 * d;
                grad_out[i] += 0.5 * 0.35 * d;
            }
        }
        Ok(EvalOutcome::Finite(lp))
    }
}

#[test]
fn counting_allocator_detects_heap_allocation() {
    let (_, stats) = measure_allocs(|| {
        let v = vec![1.0_f64; 64];
        black_box(v)
    });
    assert!(
        stats.count >= 1 && stats.bytes >= 64 * 8,
        "counting allocator failed to observe Vec allocation: {stats:?}"
    );
}

#[test]
fn dense_gp_val_grad_steady_state_is_zero_alloc_and_fd_accurate() {
    // Cover SIMD fallback (`n = 16`), faer threshold (`n = 32`), medium (`n = 64`), and
    // larger (`n = 128`), on both uniform grids (deduplicated distances) and irregular inputs,
    // plus both specialized and general-lowered hybrid paths.
    let configs = [
        (16_usize, true, 1e-6_f64, false),
        (16, false, 1e-6, true),
        (32, true, 1e-6, false),
        (32, false, 1e-6, true),
        (64, true, 1e-6, false),
        (64, false, 1e-6, false),
        (128, true, 1e-6, false),
        (128, false, 1e-6, false),
        // Tiny-jitter SPD guard (`jitter < n * alpha^2 * 1e-8`) must also stay zero-alloc!
        (32, true, 1e-9, false),
    ];

    for (n, grid, jitter, hybrid) in configs {
        let posterior = build_dense_gp_posterior(n, grid, jitter, hybrid);
        let dim = posterior.layout().total_dim;
        let q_base: Vec<f64> = if hybrid {
            vec![0.15, 0.25_f64, -0.15_f64, -0.8_f64]
        } else {
            vec![0.25_f64, -0.15_f64, -0.8_f64]
        };
        assert_eq!(q_base.len(), dim);

        let mut scratch = ReducedScratch::default();
        let mut grad = vec![0.0_f64; dim];

        // Warmup 2 calls (`eval_value_grad` + `eval_value`) so `ReducedScratch` and
        // thread-local `faer` `MemBuffer` reach high-water mark.
        for _ in 0..2 {
            let lp = posterior
                .eval_value_grad(&q_base, &mut grad, &mut scratch)
                .as_finite()
                .expect("finite warmup lp");
            let lp_val = posterior
                .eval_value(&q_base, &mut scratch)
                .as_finite()
                .expect("finite warmup eval_value");
            assert!((lp - lp_val).abs() < 1e-12);
        }

        // Steady-state `eval_value_grad` and `eval_value` MUST perform strictly ZERO heap allocations!
        let mut q = q_base.clone();
        let (_, stats) = measure_allocs(|| {
            let mut acc = 0.0_f64;
            for iter in 0..25_u32 {
                let delta = 0.01 * f64::from(iter % 5);
                q[dim - 3] = q_base[dim - 3] + delta;
                q[dim - 2] = q_base[dim - 2] - 0.5 * delta;
                let lp = posterior
                    .eval_value_grad(&q, &mut grad, &mut scratch)
                    .as_finite()
                    .expect("finite steady-state lp");
                let lp_val = posterior
                    .eval_value(&q, &mut scratch)
                    .as_finite()
                    .expect("finite steady-state eval_value");
                acc += lp + lp_val + grad[0];
            }
            black_box(acc)
        });
        assert_eq!(
            stats.count, 0,
            "dense_gp_block_val_grad allocated in steady state (n={n}, grid={grid}, jitter={jitter:e}, hybrid={hybrid}): {stats:?}"
        );
        assert_eq!(stats.bytes, 0);

        // Exact central finite-difference gradient parity (< 1e-8).
        let _ = posterior
            .eval_value_grad(&q_base, &mut grad, &mut scratch)
            .as_finite()
            .expect("finite base lp");
        let h = 1e-5_f64;
        let mut g_tmp = vec![0.0_f64; dim];
        for idx in 0..dim {
            let mut qp = q_base.clone();
            let mut qm = q_base.clone();
            qp[idx] += h;
            qm[idx] -= h;
            let lp_p = posterior
                .eval_value_grad(&qp, &mut g_tmp, &mut scratch)
                .as_finite()
                .expect("finite +h");
            let lp_m = posterior
                .eval_value_grad(&qm, &mut g_tmp, &mut scratch)
                .as_finite()
                .expect("finite -h");
            let fd = (lp_p - lp_m) / (2.0 * h);
            let err = (grad[idx] - fd).abs();
            let tol = 1e-8 * fd.abs().max(1.0);
            assert!(
                err < tol,
                "FD gradient mismatch at n={n}, grid={grid}, hybrid={hybrid}, coord={idx}: analytic={:.12}, fd={:.12}, err={err:.3e}",
                grad[idx],
                fd
            );
        }
    }
}

#[test]
fn dense_gp_reconstruct_flat_into_steady_state_is_zero_alloc() {
    for n in [16_usize, 32, 64] {
        let posterior = build_dense_gp_posterior(n, true, 1e-6, false);
        let q = [0.2_f64, -0.1, -0.7];
        let slots: Vec<(&str, usize)> = (0..n).map(|i| ("f", i)).collect();
        let plan = posterior
            .compile_flat_reconstruct_plan(&slots, &[])
            .expect("compile flat plan");
        let mut scratch = ReconstructScratch::default();
        let mut out_row = vec![0.0_f64; n];

        // Warmup 2 draws.
        for seed in 1..=2_u64 {
            posterior
                .reconstruct_flat_into(&q, seed, &plan, &mut scratch, &mut out_row)
                .expect("warmup reconstruct");
        }

        // Steady-state flat Matheron reconstruction must perform ZERO heap allocations.
        let (_, stats) = measure_allocs(|| {
            let mut acc = 0.0_f64;
            for seed in 10..30_u64 {
                posterior
                    .reconstruct_flat_into(&q, seed, &plan, &mut scratch, &mut out_row)
                    .expect("steady-state reconstruct");
                acc += out_row[0];
            }
            black_box(acc)
        });
        assert_eq!(
            stats.count, 0,
            "reconstruct_flat_into allocated in steady state (n={n}): {stats:?}"
        );
    }
}

#[test]
fn nuts_and_walnuts_steady_state_transitions_are_zero_alloc() {
    // Exercise steady-state `nuts_transition` + `leapfrog_step_in_place` and `omelyan_mn2_step_in_place`
    // across plain NUTS and WALNUTS micro-stepping.
    let cases = [
        ("nuts_leapfrog", SymplecticIntegrator::Leapfrog, false),
        ("nuts_omelyan", SymplecticIntegrator::OmelyanMn2, false),
        ("walnuts_leapfrog", SymplecticIntegrator::Leapfrog, true),
        ("walnuts_omelyan", SymplecticIntegrator::OmelyanMn2, true),
    ];

    for (label, integrator, enable_walnuts) in cases {
        let dim = 12_usize;
        let mut eval = CorrelatedQuadratic::new(dim);
        let metric = LowRankDiagMetric::diagonal(&vec![1.0_f64; dim]);
        let initial_theta = vec![0.25_f64; dim];
        let config = NutsConfig {
            max_tree_depth: 4,
            integrator,
            enable_walnuts_microstep: enable_walnuts,
            walnuts_always_in_production: enable_walnuts,
            walnuts_delta_h: 0.05, // Small tolerance so WALNUTS micro-stepping actively fires
            walnuts_max_halvings: 3,
            ..NutsConfig::default()
        };

        // Run enough warmup steps so `OrbitPool` reaches its steady-state watermark for `max_tree_depth = 4`,
        // then start counting allocations from production step 1 onward (after `draws`/`energies` prealloc
        // and the first production step).
        let n_draws = 60_usize;
        let mut prod_seen = 0_usize;
        let mut active_guard: Option<TrackingGuard> = None;
        let mut measured = AllocStats::default();

        let out = run_nuts_chain_with_pretrained_metric_until(
            &mut eval,
            &initial_theta,
            metric,
            0.35,
            40,
            n_draws,
            &config,
            2026_0334,
            0,
            || false,
            |is_prod, _divergent| {
                if !is_prod {
                    return;
                }
                prod_seen += 1;
                if prod_seen == 10 {
                    active_guard = Some(TrackingGuard::start());
                } else if prod_seen == n_draws
                    && let Some(guard) = active_guard.take()
                {
                    measured = guard.finish();
                }
            },
        )
        .expect("NUTS chain succeeded");

        assert_eq!(out.draws.len(), n_draws * dim);
        assert!(eval.eval_calls > 200, "{label}: expected >200 grad evals");
        assert_eq!(
            measured.count, 0,
            "{label}: steady-state NUTS/WALNUTS transitions allocated: {measured:?}"
        );
        assert_eq!(measured.bytes, 0);
    }
}

#[test]
fn end_to_end_nuts_on_dense_gp_steady_state_is_zero_alloc() {
    // Full end-to-end zero-allocation guardrail: steady-state WALNUTS transitions driving
    // `ReducedPosterior::eval_value_grad` (`DenseGpBlock` with `n = 64` -> `faer` blocked LLT
    // + symmetric inverse + deduplicated `vmath::exp`).
    let posterior = build_dense_gp_posterior(64, true, 1e-6, false);
    let mut eval = ReducedGradAdapter::new(&posterior);
    let dim = eval.dim();
    let metric = LowRankDiagMetric::diagonal(&vec![1.0_f64; dim]);
    let initial_theta = vec![0.1_f64, -0.1, -0.6];
    let config = NutsConfig {
        max_tree_depth: 4,
        integrator: SymplecticIntegrator::Leapfrog,
        enable_walnuts_microstep: true,
        walnuts_always_in_production: true,
        walnuts_delta_h: 0.25,
        walnuts_max_halvings: 2,
        ..NutsConfig::default()
    };

    let n_draws = 40_usize;
    let mut prod_seen = 0_usize;
    let mut active_guard: Option<TrackingGuard> = None;
    let mut measured = AllocStats::default();

    let out = run_nuts_chain_with_pretrained_metric_until(
        &mut eval,
        &initial_theta,
        metric,
        0.25,
        25,
        n_draws,
        &config,
        2026_0335,
        0,
        || false,
        |is_prod, _divergent| {
            if !is_prod {
                return;
            }
            prod_seen += 1;
            if prod_seen == 5 {
                active_guard = Some(TrackingGuard::start());
            } else if prod_seen == n_draws
                && let Some(guard) = active_guard.take()
            {
                measured = guard.finish();
            }
        },
    )
    .expect("end-to-end DenseGP NUTS succeeded");

    assert_eq!(out.draws.len(), n_draws * dim);
    assert!(eval.eval_calls > 100);
    assert_eq!(
        measured.count, 0,
        "end-to-end DenseGP(n=64) + WALNUTS allocated in steady state: {measured:?}"
    );
    assert_eq!(measured.bytes, 0);
}

#[test]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn plated_non_normal_and_stage_data_eval_steady_state_is_zero_alloc() {
    let n = 500_usize;
    let x: Vec<f64> = (0..n)
        .map(|i| -1.5 + 3.0 * (i as f64) / ((n - 1) as f64))
        .collect();
    let y_counts: Vec<i64> = (0..n)
        .map(|i| i64::try_from((i * 7 + 3) % 15).expect("fits i64"))
        .collect();
    let y_pos: Vec<f64> = (0..n)
        .map(|i| 0.25 + 3.5 * ((i as f64) * 0.618_033_988_75).fract())
        .collect();
    let y_unit: Vec<f64> = (0..n)
        .map(|i| 0.05 + 0.90 * ((i as f64) * 0.618_033_988_75 + 0.13).fract())
        .collect();
    let y_real: Vec<f64> = (0..n)
        .map(|i| -2.0 + 4.0 * ((i as f64) * 0.618_033_988_75 + 0.27).fract())
        .collect();

    let cases: Vec<(&str, &str, BoundData, Vec<f64>)> = vec![
        (
            "poisson_glm",
            r"
model poisson_glm[N](x: real[N], y: int[N]) {
    a ~ normal(0, 5)
    b ~ normal(0, 5)
    plate i in N { observe y[i] ~ poisson(exp(a + b * x[i])) }
}
",
            BoundData::new()
                .with_dim("N", n)
                .with_reals("x", x.clone())
                .with_ints("y", y_counts.clone()),
            vec![0.4, 0.25],
        ),
        (
            "gamma_reg",
            r"
model gamma_reg[N](x: real[N], y: real[N]) {
    a ~ normal(0, 5)
    b ~ normal(0, 5)
    shape: positive ~ exponential(1)
    plate i in N { observe y[i] ~ gamma(shape, shape * exp(-(a + b * x[i]))) }
}
",
            BoundData::new()
                .with_dim("N", n)
                .with_reals("x", x.clone())
                .with_reals("y", y_pos.clone()),
            vec![0.3, -0.2, 0.6],
        ),
        (
            "beta_reg",
            r"
model beta_reg[N](x: real[N], y: real[N]) {
    a ~ normal(0, 5)
    b ~ normal(0, 5)
    phi: positive ~ exponential(1)
    plate i in N {
        mu_i = inv_logit(a + b * x[i])
        observe y[i] ~ beta(phi * mu_i, phi * (1 - mu_i))
    }
}
",
            BoundData::new()
                .with_dim("N", n)
                .with_reals("x", x.clone())
                .with_reals("y", y_unit),
            vec![0.1, 0.4, 1.0],
        ),
        (
            "student_t_reg",
            r"
model student_t_reg[N](x: real[N], y: real[N]) {
    a ~ normal(0, 5)
    b ~ normal(0, 5)
    sigma: positive ~ exponential(1)
    nu: positive ~ gamma(2, 0.1)
    plate i in N { observe y[i] ~ student_t(nu, a + b * x[i], sigma) }
}
",
            BoundData::new()
                .with_dim("N", n)
                .with_reals("x", x.clone())
                .with_reals("y", y_real.clone()),
            vec![0.2, 0.3, -0.2, 1.4],
        ),
        (
            "neg_binom2_log",
            r"
model neg_binom2_log[N](x: real[N], y: int[N]) {
    a ~ normal(0, 5)
    b ~ normal(0, 5)
    phi: positive ~ exponential(1)
    plate i in N { observe y[i] ~ neg_binomial_2_log(a + b * x[i], phi) }
}
",
            BoundData::new()
                .with_dim("N", n)
                .with_reals("x", x.clone())
                .with_ints("y", y_counts.clone()),
            vec![0.7, 0.2, 0.5],
        ),
        (
            "cauchy_reg",
            r"
model cauchy_reg[N](x: real[N], y: real[N]) {
    a ~ normal(0, 5)
    b ~ normal(0, 5)
    sigma: positive ~ exponential(1)
    plate i in N { observe y[i] ~ cauchy(a + b * x[i], sigma) }
}
",
            BoundData::new()
                .with_dim("N", n)
                .with_reals("x", x.clone())
                .with_reals("y", y_real.clone()),
            vec![0.2, 0.3, -0.2],
        ),
        (
            "lognormal_reg",
            r"
model lognormal_reg[N](x: real[N], y: real[N]) {
    a ~ normal(0, 5)
    b ~ normal(0, 5)
    sigma: positive ~ exponential(1)
    plate i in N { observe y[i] ~ log_normal(a + b * x[i], sigma) }
}
",
            BoundData::new()
                .with_dim("N", n)
                .with_reals("x", x.clone())
                .with_reals("y", y_pos),
            vec![0.1, 0.2, -0.3],
        ),
        (
            "binomial_logit_reg",
            r"
model binomial_logit_reg[N](x: real[N], trials: int[N], y: int[N]) {
    a ~ normal(0, 5)
    b ~ normal(0, 5)
    plate i in N { observe y[i] ~ binomial_logit(trials[i], a + b * x[i]) }
}
",
            BoundData::new()
                .with_dim("N", n)
                .with_reals("x", x)
                .with_ints("trials", vec![20_i64; n])
                .with_ints("y", y_counts),
            vec![-0.2, 0.4],
        ),
    ];

    for (name, src, bound, q_base) in cases {
        let model = parse_model(src, name);
        let plan = compile_plan(&model, CompileOptions::default()).expect("compile plan");
        let posterior = ReducedPosterior::bind(plan, &bound).expect("bind posterior");
        let dim = posterior.layout().total_dim;
        let mut grad = vec![0.0_f64; dim];
        let mut scratch = ReducedScratch::default();

        // Warmup so scratch buffers reach steady-state capacity.
        for _ in 0..2 {
            assert!(
                posterior
                    .eval_value_grad(&q_base, &mut grad, &mut scratch)
                    .as_finite()
                    .is_some(),
                "{name}: warmup eval_value_grad non-finite"
            );
            assert!(
                posterior
                    .eval_value(&q_base, &mut scratch)
                    .as_finite()
                    .is_some(),
                "{name}: warmup eval_value non-finite"
            );
        }

        let mut q = q_base.clone();
        let (_, stats) = measure_allocs(|| {
            let mut acc = 0.0_f64;
            for iter in 0..30_u32 {
                q[0] = q_base[0] + 0.01 * f64::from(iter % 5);
                let lp = posterior
                    .eval_value_grad(&q, &mut grad, &mut scratch)
                    .as_finite()
                    .expect("finite steady-state lp");
                let lp_val = posterior
                    .eval_value(&q, &mut scratch)
                    .as_finite()
                    .expect("finite steady-state eval_value");
                acc += lp + lp_val + grad[0];
            }
            black_box(acc)
        });
        assert_eq!(
            stats.count, 0,
            "{name}: steady-state plated eval allocated: {stats:?}"
        );
        assert_eq!(stats.bytes, 0);
    }
}

#[test]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn chol_corr_vjp_and_radon_varying_slopes_steady_state_is_zero_alloc() {
    // 1. Standalone `chol_corr[K] ~ lkj_corr_chol(2.0)` across K = 2, 4, 8, 32 (exact stack
    //    buffer boundary: 0/0 allocs) plus K = 33, 64 (heap fallback boundary) verifying FD parity.
    let lkj_src = r"
model lkj_only[K]() {
    l_omega: chol_corr[K] ~ lkj_corr_chol(2.0)
}
";
    let lkj_model = parse_model(lkj_src, "lkj_only");
    for k in [2_usize, 4, 8, 32] {
        let plan = compile_plan(&lkj_model, CompileOptions::default()).expect("compile lkj");
        let bound = BoundData::new().with_dim("K", k);
        let posterior = ReducedPosterior::bind(plan, &bound).expect("bind lkj");
        let dim = posterior.layout().total_dim;
        let q_base: Vec<f64> = (0..dim).map(|i| 0.05 * (((i % 11) as f64) - 5.0)).collect();
        let mut grad = vec![0.0_f64; dim];
        let mut scratch = ReducedScratch::default();

        for _ in 0..2 {
            let lp = posterior
                .eval_value_grad(&q_base, &mut grad, &mut scratch)
                .as_finite()
                .expect("lkj warmup eval_value_grad non-finite");
            let lp_v = posterior
                .eval_value(&q_base, &mut scratch)
                .as_finite()
                .expect("lkj warmup eval_value non-finite");
            assert!((lp - lp_v).abs() < 1e-12, "lkj K={k}: {lp} vs {lp_v}");
        }

        let mut q = q_base.clone();
        let (_, stats) = measure_allocs(|| {
            let mut acc = 0.0_f64;
            for iter in 0..20_u32 {
                q[0] = q_base[0] + 0.01 * f64::from(iter % 5);
                let lp = posterior
                    .eval_value_grad(&q, &mut grad, &mut scratch)
                    .as_finite()
                    .expect("finite lkj lp");
                let lp_val = posterior
                    .eval_value(&q, &mut scratch)
                    .as_finite()
                    .expect("finite lkj eval_value");
                acc += lp + lp_val + grad[0];
            }
            black_box(acc)
        });
        assert_eq!(
            stats.count, 0,
            "lkj_corr_chol(K={k}) chol_corr_vjp allocated in steady state: {stats:?}"
        );
        assert_eq!(stats.bytes, 0);
    }

    // P2.6: Verify exact `chol_corr_vjp` FD gradient parity across stack-buffer boundary (`K = 32`)
    // and heap-fallback sizes (`K = 33`, `K = 64`), sampling representative early/middle/tail coords.
    for k in [32_usize, 33, 64] {
        let plan = compile_plan(&lkj_model, CompileOptions::default()).expect("compile lkj");
        let bound = BoundData::new().with_dim("K", k);
        let posterior = ReducedPosterior::bind(plan, &bound).expect("bind lkj");
        let dim = posterior.layout().total_dim;
        let q_base: Vec<f64> = (0..dim).map(|i| 0.02 * (((i % 13) as f64) - 6.0)).collect();
        let mut grad = vec![0.0_f64; dim];
        let mut scratch = ReducedScratch::default();
        let _ = posterior
            .eval_value_grad(&q_base, &mut grad, &mut scratch)
            .as_finite()
            .expect("finite lkj base");
        let h = 1e-6_f64;
        let mut g_tmp = vec![0.0_f64; dim];
        let probe_coords = [0, 1, dim / 4, dim / 2, dim - 2, dim - 1];
        for idx in probe_coords {
            let mut qp = q_base.clone();
            let mut qm = q_base.clone();
            qp[idx] += h;
            qm[idx] -= h;
            let lp_p = posterior
                .eval_value_grad(&qp, &mut g_tmp, &mut scratch)
                .as_finite()
                .expect("finite +h");
            let lp_m = posterior
                .eval_value_grad(&qm, &mut g_tmp, &mut scratch)
                .as_finite()
                .expect("finite -h");
            let fd = (lp_p - lp_m) / (2.0 * h);
            let err = (grad[idx] - fd).abs();
            let tol = 1e-6 * fd.abs().max(1.0);
            assert!(
                err < tol,
                "chol_corr_vjp FD mismatch K={k} coord={idx}: analytic={:.12} fd={:.12} err={err:.3e}",
                grad[idx],
                fd
            );
        }
    }

    // 2. Canonical `radon_varying_slopes` (`BlockDiag(K)` Pass 4 + `chol_corr[K]` bijector):
    //    must perform strictly 0/0 steady-state allocations and preserve exact FD gradient parity.
    let radon_src = r"
model varying_slopes[Group, K, Obs](
    X: real[Obs, K],
    group: index[Group][Obs],
    y: real[Obs]
) {
    mu: real[K] ~ normal(0, 5)
    tau: positive[K] ~ half_normal(2)
    l_omega: chol_corr[K] ~ lkj_corr_chol(2)
    sigma: positive ~ half_normal(2)
    l_cov = diag(tau) @ l_omega
    plate g in Group {
        beta[g]: real[K] ~ mv_normal_chol(mu, l_cov)
    }
    plate i in Obs {
        observe y[i] ~ normal(dot(X[i], beta[group[i]]), sigma)
    }
}
";
    let radon_model = parse_model(radon_src, "varying_slopes");
    let plan = compile_plan(&radon_model, CompileOptions::default()).expect("compile radon");
    assert_eq!(plan.mv_eliminations.len(), 1);
    let n_groups = 20_usize;
    let k = 2_usize;
    let n_obs = 200_usize;
    let mut x_flat = Vec::with_capacity(n_obs * k);
    let mut group_idx = Vec::with_capacity(n_obs);
    let mut y = Vec::with_capacity(n_obs);
    for i in 0..n_obs {
        let g = i % n_groups;
        let xi = ((i as f64) * 0.618_033_988_75).fract() * 2.0 - 1.0;
        x_flat.push(1.0);
        x_flat.push(xi);
        group_idx.push(g);
        y.push(1.2 + 0.3 * ((g as f64) - 9.5) * 0.1 - 0.5 * xi + 0.2 * ((i as f64) * 1.3).sin());
    }
    let bound = BoundData::new()
        .with_dim("Group", n_groups)
        .with_dim("K", k)
        .with_dim("Obs", n_obs)
        .with_reals("X", x_flat)
        .with_indices("group", &group_idx)
        .with_reals("y", y);
    let posterior = ReducedPosterior::bind(plan, &bound).expect("bind radon");
    let dim = posterior.layout().total_dim;
    let q_base: Vec<f64> = (0..dim).map(|i| 0.15 * ((i as f64) - 1.5)).collect();
    let mut grad = vec![0.0_f64; dim];
    let mut scratch = ReducedScratch::default();

    for _ in 0..2 {
        let lp = posterior
            .eval_value_grad(&q_base, &mut grad, &mut scratch)
            .as_finite()
            .expect("finite radon warmup lp");
        let lp_v = posterior
            .eval_value(&q_base, &mut scratch)
            .as_finite()
            .expect("finite radon warmup eval_value");
        assert!((lp - lp_v).abs() < 1e-12);
    }

    let mut q = q_base.clone();
    let (_, stats) = measure_allocs(|| {
        let mut acc = 0.0_f64;
        for iter in 0..50_u32 {
            q[0] = q_base[0] + 0.01 * f64::from(iter % 5);
            let lp = posterior
                .eval_value_grad(&q, &mut grad, &mut scratch)
                .as_finite()
                .expect("finite radon steady-state lp");
            let lp_val = posterior
                .eval_value(&q, &mut scratch)
                .as_finite()
                .expect("finite radon steady-state eval_value");
            acc += lp + lp_val + grad[0];
        }
        black_box(acc)
    });
    assert_eq!(
        stats.count, 0,
        "radon_varying_slopes allocated in steady state: {stats:?}"
    );
    assert_eq!(stats.bytes, 0);

    // Exact central FD gradient parity on `radon_varying_slopes` (verifying `chol_corr_vjp`).
    let _ = posterior
        .eval_value_grad(&q_base, &mut grad, &mut scratch)
        .as_finite()
        .expect("finite radon base");
    let h = 1e-5_f64;
    let mut g_tmp = vec![0.0_f64; dim];
    for idx in 0..dim {
        let mut qp = q_base.clone();
        let mut qm = q_base.clone();
        qp[idx] += h;
        qm[idx] -= h;
        let lp_p = posterior
            .eval_value_grad(&qp, &mut g_tmp, &mut scratch)
            .as_finite()
            .expect("finite +h");
        let lp_m = posterior
            .eval_value_grad(&qm, &mut g_tmp, &mut scratch)
            .as_finite()
            .expect("finite -h");
        let fd = (lp_p - lp_m) / (2.0 * h);
        let err = (grad[idx] - fd).abs();
        let tol = 1e-7 * fd.abs().max(1.0);
        assert!(
            err < tol,
            "radon_varying_slopes FD mismatch coord={idx}: analytic={:.12} fd={:.12} err={err:.3e}",
            grad[idx],
            fd
        );
    }
}

#[test]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn hmm_forward_val_grad_steady_state_is_zero_alloc_and_preserves_outside_support() {
    let specialized_src = r"
model hmm_spec[seq Time, State](y: real[Time]) {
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
    // Adding a Student-t prior routes through `bind_general` (`compiled_general = Some`),
    // exercising `eval_pass34_blocks` on the general-lowered hybrid path as well.
    let hybrid_src = r"
model hmm_hybrid[seq Time, State](y: real[Time]) {
    extra: real ~ student_t(4.0, 0.0, 1.0)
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
    let m_spec = parse_model(specialized_src, "hmm_spec");
    let m_hyb = parse_model(hybrid_src, "hmm_hybrid");

    // Cover T = 1 (single-step non-Bundle path), small, prime, and medium shapes across both
    // specialized and hybrid general-lowered paths.
    let cases = [
        ("spec_t1_s2", &m_spec, 1_usize, 2_usize),
        ("spec_t16_s2", &m_spec, 16, 2),
        ("spec_t53_s3", &m_spec, 53, 3),
        ("spec_t200_s4", &m_spec, 200, 4),
        ("hybrid_t1_s2", &m_hyb, 1, 2),
        ("hybrid_t53_s3", &m_hyb, 53, 3),
    ];

    for (label, model, t_len, s_len) in cases {
        let plan = compile_plan(model, CompileOptions::default()).expect("compile HMM plan");
        assert_eq!(plan.hmm_marginals.len(), 1, "{label}: expected 1 HMM block");
        let y: Vec<f64> = (0..t_len)
            .map(|t| (t as f64 * 0.37).sin() * 2.0 + ((t % s_len) as f64) - 0.5)
            .collect();
        let bound = BoundData::new()
            .with_dim("Time", t_len)
            .with_dim("State", s_len)
            .with_reals("y", y);
        let posterior = ReducedPosterior::bind(plan, &bound).expect("bind HMM posterior");
        let dim = posterior.layout().total_dim;
        let q_base: Vec<f64> = (0..dim).map(|i| 0.1 * ((i as f64) - 1.0)).collect();
        let mut grad = vec![0.0_f64; dim];
        let mut scratch = ReducedScratch::default();

        // Warmup so `ReducedScratch.hmm` reaches high-water mark.
        for _ in 0..2 {
            let lp = posterior
                .eval_value_grad(&q_base, &mut grad, &mut scratch)
                .as_finite()
                .expect("finite warmup HMM lp");
            let lp_v = posterior
                .eval_value(&q_base, &mut scratch)
                .as_finite()
                .expect("finite warmup HMM eval_value");
            assert!((lp - lp_v).abs() < 1e-12, "{label}: {lp} vs {lp_v}");
        }

        // Steady-state HMM evaluation MUST perform strictly ZERO heap allocations.
        let mut q = q_base.clone();
        let (_, stats) = measure_allocs(|| {
            let mut acc = 0.0_f64;
            for iter in 0..30_u32 {
                q[0] = q_base[0] + 0.01 * f64::from(iter % 5);
                let lp = posterior
                    .eval_value_grad(&q, &mut grad, &mut scratch)
                    .as_finite()
                    .expect("finite steady-state HMM lp");
                let lp_v = posterior
                    .eval_value(&q, &mut scratch)
                    .as_finite()
                    .expect("finite steady-state HMM eval_value");
                acc += lp + lp_v + grad[0];
            }
            black_box(acc)
        });
        assert_eq!(
            stats.count, 0,
            "{label}: steady-state HMM eval allocated: {stats:?}"
        );
        assert_eq!(stats.bytes, 0);

        // Exact central finite-difference gradient parity (< 1e-7).
        let _ = posterior
            .eval_value_grad(&q_base, &mut grad, &mut scratch)
            .as_finite()
            .expect("finite base HMM lp");
        let h = 1e-5_f64;
        let mut g_tmp = vec![0.0_f64; dim];
        for idx in 0..dim {
            let mut qp = q_base.clone();
            let mut qm = q_base.clone();
            qp[idx] += h;
            qm[idx] -= h;
            let lp_p = posterior
                .eval_value_grad(&qp, &mut g_tmp, &mut scratch)
                .as_finite()
                .expect("finite +h");
            let lp_m = posterior
                .eval_value_grad(&qm, &mut g_tmp, &mut scratch)
                .as_finite()
                .expect("finite -h");
            let fd = (lp_p - lp_m) / (2.0 * h);
            let err = (grad[idx] - fd).abs();
            let tol = 1e-7 * fd.abs().max(1.0);
            assert!(
                err < tol,
                "{label} FD mismatch coord={idx}: analytic={:.12} fd={:.12} err={err:.3e}",
                grad[idx],
                fd
            );
        }
    }

    // Also verify the tiny-sd unscaled fallback (`sd = 6e-155` -> `1/sd^2 = inf`) is zero-alloc
    // in steady state, and that #345's non-finite `log_z` -> `OutsideSupport` guards hold on
    // both `T = 1` and `T > 1`.
    {
        // Tiny-sd unscaled fallback (`y[t] == mu[s] == 0.0`, `sigma[s] = 6e-155`).
        let plan = compile_plan(&m_spec, CompileOptions::default()).expect("plan tiny_sd");
        assert_eq!(plan.hmm_marginals.len(), 1);
        let bound = BoundData::new()
            .with_dim("Time", 4)
            .with_dim("State", 2)
            .with_reals("y", vec![0.0; 4]);
        let posterior = ReducedPosterior::bind(plan, &bound).expect("bind tiny_sd");
        let dim = posterior.layout().total_dim;
        let mut q = vec![0.0_f64; dim];
        // Set `sigma[0..2]` unconstrained coordinates (`LowerExp(0)`) to `ln(6e-155)`.
        let sigma_slot = posterior
            .layout()
            .vars
            .iter()
            .find(|s| s.name == "sigma")
            .expect("sigma slot");
        for i in 0..sigma_slot.len {
            q[sigma_slot.offset + i] = 6e-155_f64.ln();
        }
        let mut grad = vec![0.0_f64; dim];
        let mut scratch = ReducedScratch::default();
        assert!(
            posterior
                .eval_value_grad(&q, &mut grad, &mut scratch)
                .as_finite()
                .is_some(),
            "tiny-sd fallback must return finite lp when y == mu"
        );
        let ((), stats) = measure_allocs(|| {
            for _ in 0..10 {
                let lp = posterior
                    .eval_value_grad(&q, &mut grad, &mut scratch)
                    .as_finite()
                    .expect("finite tiny_sd");
                black_box(lp);
            }
        });
        assert_eq!(
            stats.count, 0,
            "tiny-sd HMM fallback allocated in steady state: {stats:?}"
        );
    }

    // #345 OutsideSupport guard on T = 1 and T = 3 zero-density observations.
    for t_len in [1_usize, 3] {
        let plan = compile_plan(&m_spec, CompileOptions::default()).expect("plan oos");
        assert_eq!(plan.hmm_marginals.len(), 1);
        let bound = BoundData::new()
            .with_dim("Time", t_len)
            .with_dim("State", 2)
            .with_reals("y", vec![1e200; t_len]);
        let posterior = ReducedPosterior::bind(plan, &bound).expect("bind oos");
        let dim = posterior.layout().total_dim;
        let q = vec![0.0_f64; dim];
        let mut grad = vec![0.0_f64; dim];
        let mut scratch = ReducedScratch::default();
        assert_eq!(
            posterior.eval_value_grad(&q, &mut grad, &mut scratch),
            Outcome::OutsideSupport,
            "T={t_len} zero-density HMM must return OutsideSupport"
        );
        assert!(grad.iter().all(|g| g.is_finite()));
    }
}

#[test]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn non_normal_hmm_val_grad_steady_state_is_zero_alloc_and_preserves_outside_support() {
    let poisson_mi_src = r"
model coal_hmm[seq Time, State](y: real[Time], is_missing: bool[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        rate[s]: positive ~ exponential(1.0)
    }
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ poisson(rate[z[t]]) | mi(is_missing[t])
    }
}
";
    let categorical_src = r"
model cat_hmm[seq Time, State, Vocab](y: int[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        emit_p[s]: simplex[Vocab] ~ dirichlet(ones(Vocab))
    }
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ categorical(emit_p[z[t]])
    }
}
";
    let categorical_logit_src = r"
model cat_logit_hmm[seq Time, State, Vocab](y: int[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        plate v in Vocab {
            logits[s, v]: real ~ normal(0.0, 2.0)
        }
    }
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ categorical_logit(logits[z[t]])
    }
}
";
    let bernoulli_logit_src = r"
model bern_logit_hmm[seq Time, State](y: int[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        eta[s]: real ~ normal(0.0, 2.0)
    }
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ bernoulli_logit(eta[z[t]])
    }
}
";
    let gamma_src = r"
model gamma_hmm[seq Time, State](y: real[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        alpha[s]: positive ~ exponential(1.0)
        beta[s]: positive ~ exponential(1.0)
    }
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ gamma(alpha[z[t]], beta[z[t]])
    }
}
";
    let nb2_log_src = r"
model nb2_log_hmm[seq Time, State](y: int[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        eta[s]: real ~ normal(0.0, 2.0)
    }
    phi: positive ~ exponential(0.5)
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ neg_binomial_2_log(eta[z[t]], phi)
    }
}
";

    let m_pois = parse_model(poisson_mi_src, "coal_hmm");
    let m_cat = parse_model(categorical_src, "cat_hmm");
    let m_cat_logit = parse_model(categorical_logit_src, "cat_logit_hmm");
    let m_bern = parse_model(bernoulli_logit_src, "bern_logit_hmm");
    let m_gamma = parse_model(gamma_src, "gamma_hmm");
    let m_nb2 = parse_model(nb2_log_src, "nb2_log_hmm");

    let mut cases: Vec<(&str, &Model, BoundData)> = Vec::new();
    for &(t_len, s_len) in &[(1_usize, 2_usize), (16, 2), (111, 2)] {
        let mut y: Vec<f64> = (0..t_len).map(|t| ((t * 3 + 1) % 6) as f64).collect();
        let mut miss = vec![0_i64; t_len];
        if t_len >= 10 {
            y[3] = f64::NAN;
            miss[3] = 1;
            y[t_len - 3] = f64::NAN;
            miss[t_len - 3] = 1;
        }
        cases.push((
            if t_len == 1 {
                "poisson_mi_t1"
            } else if t_len == 16 {
                "poisson_mi_t16"
            } else {
                "poisson_mi_t111"
            },
            &m_pois,
            BoundData::new()
                .with_dim("Time", t_len)
                .with_dim("State", s_len)
                .with_reals("y", y)
                .with_ints("is_missing", miss),
        ));
    }
    for &(t_len, s_len, v_len) in &[(1_usize, 3_usize, 10_usize), (53, 3, 10)] {
        let y: Vec<i64> = (0..t_len)
            .map(|t| i64::try_from((t * 7 + 2) % v_len).expect("fits i64"))
            .collect();
        cases.push((
            if t_len == 1 {
                "cat_k3_v10_t1"
            } else {
                "cat_k3_v10_t53"
            },
            &m_cat,
            BoundData::new()
                .with_dim("Time", t_len)
                .with_dim("State", s_len)
                .with_dim("Vocab", v_len)
                .with_ints("y", y),
        ));
    }
    {
        let y: Vec<i64> = (0..53_usize)
            .map(|t| i64::try_from((t * 5 + 1) % 10).expect("fits i64"))
            .collect();
        cases.push((
            "cat_logit_k3_v10_t53",
            &m_cat_logit,
            BoundData::new()
                .with_dim("Time", 53)
                .with_dim("State", 3)
                .with_dim("Vocab", 10)
                .with_ints("y", y),
        ));
    }
    for &(t_len, s_len) in &[(1_usize, 2_usize), (200, 3)] {
        let y: Vec<i64> = (0..t_len)
            .map(|t| i64::try_from((t * 3 + 1) % 2).expect("fits i64"))
            .collect();
        cases.push((
            if t_len == 1 {
                "bern_logit_t1"
            } else {
                "bern_logit_t200_s3"
            },
            &m_bern,
            BoundData::new()
                .with_dim("Time", t_len)
                .with_dim("State", s_len)
                .with_ints("y", y),
        ));
    }
    {
        let y_pos: Vec<f64> = (0..53_usize)
            .map(|t| 0.3 + 2.5 * ((t as f64) * 0.618_033_988_75).fract())
            .collect();
        cases.push((
            "gamma_t53_s3",
            &m_gamma,
            BoundData::new()
                .with_dim("Time", 53)
                .with_dim("State", 3)
                .with_reals("y", y_pos),
        ));
    }
    {
        let y_cnt: Vec<i64> = (0..53_usize)
            .map(|t| i64::try_from((t * 5 + 2) % 9).expect("fits i64"))
            .collect();
        cases.push((
            "nb2_log_t53_s3",
            &m_nb2,
            BoundData::new()
                .with_dim("Time", 53)
                .with_dim("State", 3)
                .with_ints("y", y_cnt),
        ));
    }

    for (label, model, bound) in cases {
        let plan = compile_plan(model, CompileOptions::default()).expect("compile plan");
        assert_eq!(plan.hmm_marginals.len(), 1, "{label}: Pass 3 must fire");
        let posterior = ReducedPosterior::bind(plan, &bound).expect("bind posterior");
        let dim = posterior.layout().total_dim;
        let q_base: Vec<f64> = (0..dim).map(|i| 0.08 * (((i % 7) as f64) - 3.0)).collect();
        let mut grad = vec![0.0_f64; dim];
        let mut scratch = ReducedScratch::default();

        // Warmup so `ReducedScratch.hmm` reaches high-water mark.
        for _ in 0..2 {
            let lp = posterior
                .eval_value_grad(&q_base, &mut grad, &mut scratch)
                .as_finite()
                .expect("finite warmup non-normal HMM lp");
            let lp_v = posterior
                .eval_value(&q_base, &mut scratch)
                .as_finite()
                .expect("finite warmup non-normal HMM eval_value");
            assert!((lp - lp_v).abs() < 1e-12, "{label}: {lp} vs {lp_v}");
        }

        // Steady-state MUST perform strictly ZERO heap allocations!
        let mut q = q_base.clone();
        let (_, stats) = measure_allocs(|| {
            let mut acc = 0.0_f64;
            for iter in 0..30_u32 {
                q[0] = q_base[0] + 0.01 * f64::from(iter % 5);
                let lp = posterior
                    .eval_value_grad(&q, &mut grad, &mut scratch)
                    .as_finite()
                    .expect("finite steady-state non-normal HMM lp");
                let lp_v = posterior
                    .eval_value(&q, &mut scratch)
                    .as_finite()
                    .expect("finite steady-state non-normal HMM eval_value");
                acc += lp + lp_v + grad[0];
            }
            black_box(acc)
        });
        assert_eq!(
            stats.count, 0,
            "{label}: steady-state non-Normal HMM eval allocated: {stats:?}"
        );
        assert_eq!(stats.bytes, 0);
    }

    // #345 OutsideSupport guard on T = 1 and T = 3 non-Normal HMMs (invalid unmasked obs).
    for t_len in [1_usize, 3] {
        let plan = compile_plan(&m_cat, CompileOptions::default()).expect("plan oos cat");
        assert_eq!(plan.hmm_marginals.len(), 1);
        let bound = BoundData::new()
            .with_dim("Time", t_len)
            .with_dim("State", 2)
            .with_dim("Vocab", 4)
            .with_ints("y", vec![99; t_len]);
        let posterior = ReducedPosterior::bind(plan, &bound).expect("bind oos cat");
        let dim = posterior.layout().total_dim;
        let q = vec![0.0_f64; dim];
        let mut grad = vec![0.0_f64; dim];
        let mut scratch = ReducedScratch::default();
        assert_eq!(
            posterior.eval_value_grad(&q, &mut grad, &mut scratch),
            Outcome::OutsideSupport,
            "T={t_len} out-of-range Categorical HMM must return OutsideSupport"
        );
        assert!(grad.iter().all(|g| g.is_finite()));
    }
}

#[test]
#[ignore = "multi-shape release throughput benchmark (run with --release -- --ignored --nocapture)"]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn bench_non_normal_hmm_multi_shape_zero_alloc_throughput() {
    use std::time::Instant;

    let poisson_src = r"
model coal_hmm[seq Time, State](y: real[Time], is_missing: bool[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        rate[s]: positive ~ exponential(1.0)
    }
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ poisson(rate[z[t]]) | mi(is_missing[t])
    }
}
";
    let cat_src = r"
model cat_hmm[seq Time, State, Vocab](y: int[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        emit_p[s]: simplex[Vocab] ~ dirichlet(ones(Vocab))
    }
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ categorical(emit_p[z[t]])
    }
}
";
    let bern_src = r"
model bern_logit_hmm[seq Time, State](y: int[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        eta[s]: real ~ normal(0.0, 2.0)
    }
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ bernoulli_logit(eta[z[t]])
    }
}
";

    let m_pois = parse_model(poisson_src, "coal_hmm");
    let m_cat = parse_model(cat_src, "cat_hmm");
    let m_bern = parse_model(bern_src, "bern_logit_hmm");

    let t_shapes = [16_usize, 53, 111, 200];
    let s_shapes = [2_usize, 3, 5];
    let iters = 5_000_usize;

    for &(family, model) in &[
        ("poisson_mi", &m_pois),
        ("categorical_v10", &m_cat),
        ("bernoulli_logit", &m_bern),
    ] {
        for &t_len in &t_shapes {
            for &s_len in &s_shapes {
                let plan = compile_plan(model, CompileOptions::default()).expect("compile plan");
                assert_eq!(plan.hmm_marginals.len(), 1);
                let bound = match family {
                    "poisson_mi" => {
                        let mut y: Vec<f64> =
                            (0..t_len).map(|t| ((t * 3 + 1) % 6) as f64).collect();
                        let mut miss = vec![0_i64; t_len];
                        y[3] = f64::NAN;
                        miss[3] = 1;
                        y[t_len - 3] = f64::NAN;
                        miss[t_len - 3] = 1;
                        BoundData::new()
                            .with_dim("Time", t_len)
                            .with_dim("State", s_len)
                            .with_reals("y", y)
                            .with_ints("is_missing", miss)
                    }
                    "categorical_v10" => {
                        let y: Vec<i64> = (0..t_len)
                            .map(|t| i64::try_from((t * 7 + 2) % 10).expect("fits i64"))
                            .collect();
                        BoundData::new()
                            .with_dim("Time", t_len)
                            .with_dim("State", s_len)
                            .with_dim("Vocab", 10)
                            .with_ints("y", y)
                    }
                    _ => {
                        let y: Vec<i64> = (0..t_len)
                            .map(|t| i64::try_from((t * 3 + 1) % 2).expect("fits i64"))
                            .collect();
                        BoundData::new()
                            .with_dim("Time", t_len)
                            .with_dim("State", s_len)
                            .with_ints("y", y)
                    }
                };
                let posterior = ReducedPosterior::bind(plan, &bound).expect("bind posterior");
                let dim = posterior.layout().total_dim;
                let q: Vec<f64> = (0..dim).map(|i| 0.05 * (((i % 5) as f64) - 2.0)).collect();
                let mut grad = vec![0.0_f64; dim];
                let mut scratch = ReducedScratch::default();

                // Warmup
                for _ in 0..50 {
                    black_box(
                        posterior
                            .eval_value_grad(&q, &mut grad, &mut scratch)
                            .as_finite()
                            .expect("finite warmup"),
                    );
                }

                // Zero-alloc check
                let (_, stats) = measure_allocs(|| {
                    let mut acc = 0.0_f64;
                    for _ in 0..100 {
                        let lp = posterior
                            .eval_value_grad(&q, &mut grad, &mut scratch)
                            .as_finite()
                            .expect("finite");
                        acc += lp + grad[0];
                    }
                    black_box(acc)
                });
                assert_eq!(
                    stats.count, 0,
                    "{family} T={t_len} S={s_len} allocated: {stats:?}"
                );

                // Timed throughput
                let start = Instant::now();
                let mut acc = 0.0_f64;
                for _ in 0..iters {
                    let lp = posterior
                        .eval_value_grad(black_box(&q), &mut grad, &mut scratch)
                        .as_finite()
                        .expect("finite");
                    acc += lp + grad[0];
                }
                black_box(acc);
                let us_per_eval = start.elapsed().as_secs_f64() * 1e6 / (iters as f64);
                println!(
                    "BENCH {family:<16} T={t_len:>3} S={s_len} dim={dim:>2}: {us_per_eval:6.2} us/eval (allocs=0)"
                );
            }
        }
    }
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn plated_dyn_select_ranged_lowering_zero_alloc_hot_path() {
    let src = r"
model plated_dyn_select[N](x: real[N], y: real[N]) {
    a ~ normal(0, 2)
    b ~ normal(0, 2)
    log_s ~ normal(0, 1)
    s = exp(log_s)
    plate i in N {
        r = (y[i] - (a + b * x[i])) / s
        potential(a, b, log_s) += select(
            r > 0.0,
            -0.5 * r * r - log_s,
            -1.5 * (log1p(exp(-r)) - 0.6931471805599453 + 0.5 * r) - 0.5 * r * r - log_s
        )
    }
}
";
    let model = parse_model(src, "plated_dyn_select");
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile plan");

    for n in [32_usize, 512, 2048] {
        let x: Vec<f64> = (0..n)
            .map(|i| -1.5 + 3.0 * (i as f64) / ((n - 1) as f64))
            .collect();
        let y: Vec<f64> = (0..n)
            .map(|i| 0.3 - 0.4 * x[i] + if i % 2 == 0 { 0.7 } else { -0.8 })
            .collect();
        let bound = BoundData::new()
            .with_dim("N", n)
            .with_reals("x", x)
            .with_reals("y", y);
        let posterior = ReducedPosterior::bind(plan.clone(), &bound).expect("bind posterior");
        let mg = posterior
            .build_model_graph(&bound, "num")
            .expect("expected ModelGraph for plated_dyn_select");
        let compiled = mg
            .compile_density()
            .expect("ModelGraph::compile_density must succeed");

        let q_base = [0.25_f64, -0.35, 0.15];
        let mut grad = [0.0_f64; 3];
        let mut r_scratch = ReducedScratch::default();
        let mut cd_scratch = numenomics_ir::DensityScratch::default();

        // Warmup both ReducedPosterior and CompiledDensity scratches.
        for _ in 0..4 {
            let lp_r = posterior
                .eval_value_grad(&q_base, &mut grad, &mut r_scratch)
                .as_finite()
                .expect("finite warmup red");
            let lp_c = compiled.log_density_grad(&q_base, &mut grad, &mut cd_scratch);
            assert!((lp_r - lp_c).abs() < 1e-12, "N={n}: {lp_r} vs {lp_c}");
        }

        // Steady-state ReducedPosterior MUST allocate 0 bytes!
        let mut q = q_base;
        let (_, red_stats) = measure_allocs(|| {
            let mut acc = 0.0_f64;
            for iter in 0..40_u32 {
                q[0] = q_base[0] + 0.01 * f64::from(iter % 5);
                let lp = posterior
                    .eval_value_grad(black_box(&q), &mut grad, &mut r_scratch)
                    .as_finite()
                    .expect("finite red");
                let lp_v = posterior
                    .eval_value(black_box(&q), &mut r_scratch)
                    .as_finite()
                    .expect("finite red val");
                acc += lp + lp_v + grad[0];
            }
            black_box(acc)
        });
        assert_eq!(
            red_stats.count, 0,
            "plated_dyn_select N={n} ReducedPosterior allocated: {red_stats:?}"
        );
        assert_eq!(
            red_stats.bytes, 0,
            "plated_dyn_select N={n} ReducedPosterior allocated bytes: {red_stats:?}"
        );

        // Steady-state ModelGraph CompiledDensity MUST allocate 0 bytes!
        let (_, cd_stats) = measure_allocs(|| {
            let mut acc = 0.0_f64;
            for iter in 0..40_u32 {
                q[0] = q_base[0] + 0.01 * f64::from(iter % 5);
                let lp = compiled.log_density_grad(black_box(&q), &mut grad, &mut cd_scratch);
                let lp_v = compiled.log_density(black_box(&q), &mut cd_scratch);
                acc += lp + lp_v + grad[0];
            }
            black_box(acc)
        });
        assert_eq!(
            cd_stats.count, 0,
            "plated_dyn_select N={n} CompiledDensity allocated: {cd_stats:?}"
        );
        assert_eq!(
            cd_stats.bytes, 0,
            "plated_dyn_select N={n} CompiledDensity allocated bytes: {cd_stats:?}"
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn circulant_gp_1d_and_2d_zero_alloc_hot_path() {
    use numenomics_passes::compile_plan_with_data;

    let cases: Vec<(&str, &str, BoundData)> = vec![
        (
            "1d_fixed",
            r"
model cgp_1d_fixed[N](x: real[N], y: int[N]) {
    beta0 ~ normal(0, 2)
    K = rbf(x, 0.8, 0.25) + diag(1e-6, N)
    f: real[N] ~ mv_normal(zeros(N), K)
    plate i in N { observe y[i] ~ poisson_log(beta0 + f[i]) }
}
",
            BoundData::new()
                .with_dim("N", 32)
                .with_reals("x", (0..32_u32).map(|i| f64::from(i) / 31.0).collect())
                .with_ints("y", vec![2i64; 32]),
        ),
        (
            "1d_sampled",
            r"
model cgp_1d_sampled[N](x: real[N], y: int[N]) {
    beta0 ~ normal(0, 2)
    alpha: positive ~ half_normal(1.0)
    rho: positive ~ half_normal(1.0)
    K = matern32(x, alpha, rho) + diag(1e-6, N)
    f: real[N] ~ mv_normal(zeros(N), K)
    plate i in N { observe y[i] ~ poisson_log(beta0 + f[i]) }
}
",
            BoundData::new()
                .with_dim("N", 32)
                .with_reals("x", (0..32_u32).map(|i| f64::from(i) / 31.0).collect())
                .with_ints("y", vec![2i64; 32]),
        ),
        (
            "2d_sampled",
            r"
model cgp_2d_sampled[N, D = 2](x: real[N, D], y: int[N]) {
    beta0 ~ normal(0, 2)
    alpha: positive ~ half_normal(1.0)
    rho: positive ~ half_normal(1.0)
    K = matern52(x, alpha, rho) + diag(1e-6, N)
    f: real[N] ~ mv_normal(zeros(N), K)
    plate i in N { observe y[i] ~ poisson_log(beta0 + f[i]) }
}
",
            {
                let mut coords = Vec::with_capacity(128);
                for i in 0..8_u32 {
                    for j in 0..8_u32 {
                        coords.push(f64::from(i) / 7.0);
                        coords.push(f64::from(j) / 7.0);
                    }
                }
                BoundData::new()
                    .with_dim("N", 64)
                    .with_dim("D", 2)
                    .with_reals("x", coords)
                    .with_ints("y", vec![2i64; 64])
            },
        ),
    ];

    for (label, src, bound) in cases {
        let model = compile_source(src, &ModuleRegistry::new(), None).expect("compile");
        let plan = compile_plan_with_data(&model, CompileOptions::default(), &bound).expect("plan");
        assert_eq!(plan.circulant_gp_rewrites.len(), 1, "{label}");
        let posterior = ReducedPosterior::bind(plan, &bound).expect("bind");
        let dim = posterior.layout().total_dim;
        let q_base: Vec<f64> = (0..dim)
            .map(|i| 0.05 * (f64::from(u32::try_from(i % 7).expect("mod 7")) - 3.0))
            .collect();
        let mut grad = vec![0.0_f64; dim];
        let mut scratch = ReducedScratch::default();

        // Warm up scratch once.
        let _ = posterior
            .eval_value_grad(&q_base, &mut grad, &mut scratch)
            .as_finite()
            .expect("warmup vg");
        let _ = posterior
            .eval_value(&q_base, &mut scratch)
            .as_finite()
            .expect("warmup v");

        let mut q = q_base.clone();
        let (_, stats) = measure_allocs(|| {
            let mut acc = 0.0_f64;
            for iter in 0..30_u32 {
                q[0] = q_base[0] + 0.01 * f64::from(iter % 5);
                let lp = posterior
                    .eval_value_grad(black_box(&q), &mut grad, &mut scratch)
                    .as_finite()
                    .expect("finite vg");
                let lp_v = posterior
                    .eval_value(black_box(&q), &mut scratch)
                    .as_finite()
                    .expect("finite v");
                acc += lp + lp_v + grad[0];
            }
            black_box(acc)
        });
        assert_eq!(
            stats.count, 0,
            "circulant GP `{label}` steady-state eval allocated: {stats:?}"
        );
        assert_eq!(
            stats.bytes, 0,
            "circulant GP `{label}` steady-state eval allocated bytes: {stats:?}"
        );
    }
}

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
                .with_reals("y", y_pos),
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
                .with_reals("y", y_real),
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
                .with_reals("x", x)
                .with_ints("y", y_counts),
            vec![0.7, 0.2, 0.5],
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

//! Dedicated `GlobalAlloc` counting-allocator test verifying strictly ZERO steady-state heap
//! allocations on warm `HoistedMultiGroup` `eval_val_f64` and `eval_val_grad_into` paths
//! (including packed `Rank1Batch` with shared CSE'd `LocalTape`, `ExpAffine` and `PerRow` noise
//! scales, shared `coord_scales`, dynamic offsets, and `d >= 48` `faer` triangular inverse).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;

use numenomics_ir::compiled_density::{CompiledDensity, DensityScratch};
use numenomics_ir::graph::{Expr, FactorGraph, FactorKind};
use numenomics_ir::planner::{self, PlannerConfig, gaussian::fast_path_kind};
use numenomics_ir::schema::{SupportConstraint, VarType};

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

// SAFETY: Delegates directly to `std::alloc::System` with identical preconditions and updates
// only `const`-initialized thread-local counters.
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

#[allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]
fn build_reduced_heteroscedastic_graph(
    d: usize,
    r: usize,
    use_exp_sigma: bool,
) -> (FactorGraph, Vec<f64>) {
    let mut fg = FactorGraph::new();
    let w = fg.add_block("w", VarType::Continuous, &[d], false).unwrap();
    let alpha_f = fg
        .add_block(
            "alpha_f",
            VarType::Constrained(SupportConstraint::LowerBound(0.0)),
            &[],
            false,
        )
        .unwrap();
    let ell_f = fg
        .add_block(
            "ell_f",
            VarType::Constrained(SupportConstraint::LowerBound(0.0)),
            &[],
            false,
        )
        .unwrap();
    let mu_0 = fg
        .add_block("mu_0", VarType::Continuous, &[], false)
        .unwrap();
    let beta_off = fg
        .add_block("beta_off", VarType::Continuous, &[], false)
        .unwrap();
    let ls0 = fg
        .add_block("ls0", VarType::Continuous, &[], false)
        .unwrap();
    let ls1 = fg
        .add_block("ls1", VarType::Continuous, &[], false)
        .unwrap();

    for k in 0..d {
        fg.add_factor(format!("pw_{k}"), FactorKind::StdNormal, &[fg.var(w, k)])
            .unwrap();
    }
    for (name, blk) in [
        ("p_a", alpha_f),
        ("p_l", ell_f),
        ("p_m", mu_0),
        ("p_b", beta_off),
        ("p_0", ls0),
        ("p_1", ls1),
    ] {
        fg.add_factor(
            name,
            FactorKind::StudentT,
            &[fg.var(blk, 0), Expr::c(3.0), Expr::c(0.0), Expr::c(2.0)],
        )
        .unwrap();
    }

    let half_l = 1.5_f64;
    let sqrt_2pi = (2.0 * core::f64::consts::PI).sqrt();
    let inv_sqrt_l = half_l.recip().sqrt();
    let a_e = fg.var(alpha_f, 0);
    let ell_e = fg.var(ell_f, 0);
    let mu0_e = fg.var(mu_0, 0);
    let beta_e = fg.var(beta_off, 0);
    let ls0_e = fg.var(ls0, 0);
    let ls1_e = fg.var(ls1, 0);

    let s_exprs: Vec<Expr> = (0..d)
        .map(|k| {
            let omega = core::f64::consts::PI * ((k + 1) as f64) / (2.0 * half_l);
            let sd = Expr::c(sqrt_2pi)
                * ell_e.clone()
                * (Expr::c(-0.5 * omega * omega) * ell_e.clone().square()).exp();
            a_e.clone() * sd.sqrt()
        })
        .collect();

    for i in 0..r {
        let x = -1.0 + 2.0 * (i as f64) / ((r.saturating_sub(1)).max(1) as f64);
        let y = (1.5 * x).sin() + 0.25 * x;
        let mut loc = mu0_e.clone() + Expr::c(x) * beta_e.clone();
        for (k, s_k) in s_exprs.iter().enumerate() {
            let omega = core::f64::consts::PI * ((k + 1) as f64) / (2.0 * half_l);
            let phi_ik = inv_sqrt_l * (omega * (x + half_l)).sin();
            loc = loc + (Expr::c(phi_ik) * s_k.clone()) * fg.var(w, k);
        }
        let lin = ls0_e.clone() + Expr::c(x) * ls1_e.clone();
        let sigma_i = if use_exp_sigma {
            lin.exp()
        } else {
            lin.softplus() + Expr::c(0.05)
        };
        fg.add_factor(
            format!("obs_{i}"),
            FactorKind::Normal,
            &[Expr::c(y), loc, sigma_i],
        )
        .unwrap();
    }

    let plan = planner::compile(&fg, &PlannerConfig::default()).unwrap();
    let red = plan.reduced().clone();
    let spec = red
        .factors()
        .iter()
        .find_map(|f| match &f.kind {
            FactorKind::GaussianMarginal(s) => Some(s.as_ref()),
            _ => None,
        })
        .expect("GaussianMarginal");
    assert_eq!(fast_path_kind(spec), Some("multigroup_hoisted"));
    let theta = vec![0.2, -0.5, 0.15, -0.3, -1.0, 0.35];
    (red, theta)
}

#[test]
fn hoisted_multigroup_rank1_steady_state_is_strictly_zero_alloc() {
    let cases = [
        ("d25_r200_exp_affine", 25usize, 200usize, true),
        ("d16_r60_softplus_per_row", 16, 60, false),
        ("d50_r80_faer_large_d", 50, 80, true),
    ];

    for (label, d, r, use_exp) in cases {
        let (red, theta_base) = build_reduced_heteroscedastic_graph(d, r, use_exp);
        let compiled = CompiledDensity::compile_non_gaussian_marginals(&red)
            .expect("compile_non_gaussian_marginals");
        let gm_indices: Vec<usize> = red
            .factors()
            .iter()
            .enumerate()
            .filter_map(|(i, f)| matches!(f.kind, FactorKind::GaussianMarginal(_)).then_some(i))
            .collect();
        assert_eq!(gm_indices.len(), 1);
        let mut scratch = DensityScratch::default();
        let mut grad = vec![0.0_f64; theta_base.len()];

        // Warm up `DensityScratch`, thread-local `FastScratch`, and `faer` scratch buffers.
        for _ in 0..3 {
            let lp_v = compiled
                .eval_log_density_with_gaussian_marginals(
                    &red,
                    &gm_indices,
                    &theta_base,
                    &mut scratch,
                )
                .expect("warmup val");
            let lp_g = compiled
                .eval_log_density_grad_with_gaussian_marginals(
                    &red,
                    &gm_indices,
                    &theta_base,
                    &mut grad,
                    &mut scratch,
                )
                .expect("warmup grad");
            assert!(lp_v.is_finite());
            assert_eq!(
                lp_v.to_bits(),
                lp_g.to_bits(),
                "{label}: val vs grad bit-identity"
            );
        }

        // Steady-state evaluations MUST perform strictly ZERO heap allocations!
        let mut theta = theta_base.clone();
        let (_, stats) = measure_allocs(|| {
            let mut acc = 0.0_f64;
            for iter in 0..40_u32 {
                theta[0] = theta_base[0] + 0.01 * f64::from(iter % 5);
                theta[4] = theta_base[4] - 0.02 * f64::from(iter % 4);
                let lp_v = compiled
                    .eval_log_density_with_gaussian_marginals(
                        &red,
                        &gm_indices,
                        &theta,
                        &mut scratch,
                    )
                    .expect("steady val");
                let lp_g = compiled
                    .eval_log_density_grad_with_gaussian_marginals(
                        &red,
                        &gm_indices,
                        &theta,
                        &mut grad,
                        &mut scratch,
                    )
                    .expect("steady grad");
                assert_eq!(lp_v.to_bits(), lp_g.to_bits());
                acc += lp_v + grad[0];
            }
            black_box(acc)
        });
        assert_eq!(
            stats.count, 0,
            "{label}: steady-state HoistedMultiGroup allocated on heap: {stats:?}"
        );
        assert_eq!(
            stats.bytes, 0,
            "{label}: steady-state allocated bytes: {stats:?}"
        );
    }
}

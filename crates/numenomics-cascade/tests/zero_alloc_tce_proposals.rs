//! Dedicated `GlobalAlloc` counting-allocator integration test binary guarding
//! against steady-state heap allocations in TCE proposal evaluations (`Numenomics/numenomics#334`):
//!
//! - `GaussianProposal::{log_prob, log_prob_grad}` across `d <= 64` (stack) and `d > 64` (pool)
//! - `StudentTProposal::{log_prob, log_prob_grad}` across `d <= 64` and `d > 64`
//! - `MixtureProposal::{log_prob, log_prob_grad}` (including nested mixtures and `K > 64`)
//! - `Tempered::eval` driving a `MixtureProposal` reference density.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;

use numenomics_cascade::target::Target;
use numenomics_cascade::tce::hmc::{Potential, Tempered};
use numenomics_cascade::tce::proposal::{
    GaussianProposal, MixtureProposal, Proposal, StudentTProposal,
};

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
// only `const`-initialized non-allocating thread-local counters.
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

#[allow(clippy::cast_precision_loss)]
fn make_chol(d: usize, seed: f64) -> Vec<f64> {
    let mut l = vec![0.0_f64; d * d];
    for i in 0..d {
        l[i * d + i] = 1.0 + 0.1 * ((i as f64 + seed).sin().abs());
        for j in 0..i {
            l[i * d + j] =
                0.05 * ((i as f64 * 0.7 + j as f64 * 1.3 + seed).cos()) / (d as f64).sqrt();
        }
    }
    l
}

/// Zero-alloc quadratic target for testing `Tempered::eval` end-to-end.
struct ZeroAllocQuadTarget {
    dim: usize,
}

impl Target for ZeroAllocQuadTarget {
    fn dim(&self) -> usize {
        self.dim
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        -0.5 * x.iter().map(|v| v * v).sum::<f64>()
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let mut s = 0.0;
        for (g, &xi) in grad.iter_mut().zip(x) {
            *g = -xi;
            s += xi * xi;
        }
        -0.5 * s
    }
}

#[test]
fn counting_allocator_detects_heap_allocation() {
    let (_, stats) = measure_allocs(|| black_box(vec![1.0_f64; 32]));
    assert!(stats.count >= 1 && stats.bytes >= 32 * 8);
}

#[test]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn tce_proposals_and_tempered_eval_steady_state_are_zero_alloc_and_fd_accurate() {
    // Cover small (4), prime (17), exact stack threshold (64), and heap-pool path (128).
    for &d in &[4_usize, 17, 64, 128] {
        let mean: Vec<f64> = (0..d).map(|i| 0.1 * (i as f64)).collect();
        let x: Vec<f64> = (0..d).map(|i| -0.2 + 0.13 * (i as f64)).collect();

        let gauss = GaussianProposal::from_chol(mean.clone(), make_chol(d, 0.1));
        let studt = StudentTProposal::new(gauss.clone(), 3.0);

        let inner_mix = MixtureProposal::new(
            vec![
                Box::new(GaussianProposal::from_chol(mean.clone(), make_chol(d, 0.1))),
                Box::new(GaussianProposal::from_chol(
                    mean.iter().map(|v| v + 0.4).collect(),
                    make_chol(d, 1.1),
                )),
            ],
            &[0.6, 0.4],
        )
        .expect("inner mix");

        // Nested mixture containing both a sub-mixture and a defensive Student-t tail.
        let nested_mix = MixtureProposal::defensive_mixture(
            vec![
                Box::new(inner_mix),
                Box::new(GaussianProposal::from_chol(
                    mean.iter().map(|v| v - 0.5).collect(),
                    make_chol(d, 2.2),
                )),
            ],
            &[0.7, 0.3],
            Box::new(StudentTProposal::new(
                GaussianProposal::from_chol(mean.clone(), make_chol(d, 3.3)),
                3.0,
            )),
            0.1,
        )
        .expect("nested mix");

        let proposals: [(&str, &dyn Proposal); 3] = [
            ("gaussian", &gauss),
            ("student_t", &studt),
            ("nested_mixture", &nested_mix),
        ];

        let mut grad = vec![0.0_f64; d];
        for (name, prop) in proposals {
            // Warmup TLS scratch pool (no-op for d <= 64).
            let lp0 = prop.log_prob(&x);
            let lp_with_grad = prop.log_prob_grad(&x, &mut grad);
            assert!(
                (lp0 - lp_with_grad).abs() < 1e-12 * (1.0 + lp0.abs()),
                "{name} d={d}: log_prob ({lp0}) != log_prob_grad ({lp_with_grad})"
            );

            // Steady-state `log_prob` and `log_prob_grad` MUST perform ZERO heap allocations.
            let (_, stats) = measure_allocs(|| {
                let mut acc = 0.0_f64;
                for _ in 0..25 {
                    acc += prop.log_prob(black_box(&x));
                    acc += prop.log_prob_grad(black_box(&x), &mut grad);
                    acc += grad[0];
                }
                black_box(acc)
            });
            assert_eq!(
                stats.count, 0,
                "{name} d={d}: steady-state proposal eval allocated: {stats:?}"
            );
            assert_eq!(stats.bytes, 0);

            // Central FD gradient check on sample coordinates.
            let _ = prop.log_prob_grad(&x, &mut grad);
            let h = 1e-6_f64;
            let mut xp = x.clone();
            for idx in [0, d / 2, d - 1] {
                xp[idx] = x[idx] + h;
                let fp = prop.log_prob(&xp);
                xp[idx] = x[idx] - h;
                let fm = prop.log_prob(&xp);
                xp[idx] = x[idx];
                let fd = (fp - fm) / (2.0 * h);
                let err = (grad[idx] - fd).abs();
                let tol = 1e-7 * fd.abs().max(1.0);
                assert!(
                    err < tol,
                    "{name} d={d} coord={idx}: analytic={:.12} fd={:.12} err={err:.3e}",
                    grad[idx],
                    fd
                );
            }
        }

        // End-to-end `Tempered::eval` with `nested_mix` reference density must also be zero-alloc.
        let target = ZeroAllocQuadTarget { dim: d };
        let tempered = Tempered {
            target: &target,
            q0: &nested_mix,
            beta: 0.4,
        };
        let _ = tempered.eval(&x, &mut grad);
        let (_, t_stats) = measure_allocs(|| {
            let mut acc = 0.0_f64;
            for _ in 0..25 {
                let (lp, aux) = tempered.eval(black_box(&x), &mut grad);
                acc += lp + aux + grad[0];
            }
            black_box(acc)
        });
        assert_eq!(
            t_stats.count, 0,
            "Tempered::eval d={d}: steady-state allocated: {t_stats:?}"
        );
    }

    // Large component count (`K = 72 > STACK_SCRATCH_LEN = 64`) must also stay zero-alloc.
    let d = 8_usize;
    let k = 72_usize;
    let comps: Vec<Box<dyn Proposal>> = (0..k)
        .map(|i| {
            let m = vec![0.05 * (i as f64); d];
            Box::new(GaussianProposal::isotropic(m, 1.0)) as Box<dyn Proposal>
        })
        .collect();
    let weights = vec![1.0_f64; k];
    let big_mix = MixtureProposal::new(comps, &weights).expect("big mix");
    let x = vec![0.5_f64; d];
    let mut grad = vec![0.0_f64; d];
    let _ = big_mix.log_prob(&x);
    let _ = big_mix.log_prob_grad(&x, &mut grad);
    let (_, stats) = measure_allocs(|| {
        let mut acc = 0.0_f64;
        for _ in 0..20 {
            acc += big_mix.log_prob(black_box(&x));
            acc += big_mix.log_prob_grad(black_box(&x), &mut grad);
        }
        black_box(acc)
    });
    assert_eq!(
        stats.count, 0,
        "big mixture (K={k}) allocated in steady state: {stats:?}"
    );
}

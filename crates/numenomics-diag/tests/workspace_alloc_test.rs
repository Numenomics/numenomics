//! Global-allocator verification that `DiagnosticWorkspace` performs zero steady-state heap
//! allocations per parameter, plus a `P = 500, C = 4, N = 1000` before-vs-after micro-benchmark.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_diag::DiagnosticWorkspace;
use numenomics_diag::ess::bulk_tail_ess;
use numenomics_diag::rhat::{rank_split_rhat, rank_split_rhat_and_bulk_ess};

struct CountingAlloc;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

// SAFETY: Delegates directly to `std::alloc::System` without invoking any allocating operations.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Forwarding directly to `System::alloc` with caller's valid `layout`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Forwarding directly to `System::dealloc` with caller's matching `ptr`/`layout`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Forwarding directly to `System::realloc` with caller's valid arguments.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn count_allocs<T>(f: impl FnOnce() -> T) -> (T, usize) {
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);
    let out = f();
    TRACKING.store(false, Ordering::SeqCst);
    let n = ALLOC_COUNT.load(Ordering::SeqCst);
    (out, n)
}

fn gen_param_archive(n_params: usize, n_chains: usize, n_draws: usize, seed: u64) -> Vec<f64> {
    let mut out = vec![0.0; n_params * n_chains * n_draws];
    for p in 0..n_params {
        for c in 0..n_chains {
            #[allow(clippy::cast_possible_truncation)]
            let mut rng = Substream::new(seed, PhaseDomain::Production, c as u32, p as u64);
            let base = (p * n_chains + c) * n_draws;
            rng.fill_normal_f64(&mut out[base..base + n_draws]);
        }
    }
    out
}

fn verify_zero_steady_state_allocations_even_and_odd() {
    for n_draws in [1000_usize, 1001_usize] {
        let n_chains = 4_usize;
        let n_params = 16_usize;
        let archive = gen_param_archive(n_params, n_chains, n_draws, 2026);
        let stride = n_chains * n_draws;

        // Pre-warmed via `DiagnosticWorkspace::new`: zero allocations even on the first call.
        let mut ws = DiagnosticWorkspace::new(n_chains, n_draws);
        assert_eq!(ws.fft_len(), (2 * (n_draws / 2)).next_power_of_two());

        let (sum_contig, contig_allocs) = count_allocs(|| {
            let mut acc = 0.0;
            for p in 0..n_params {
                let d = ws.compute_contiguous(
                    &archive[p * stride..(p + 1) * stride],
                    n_chains,
                    n_draws,
                );
                acc += d.rhat.value + d.ess_bulk + d.ess_tail + d.mcse;
            }
            acc
        });
        assert!(sum_contig.is_finite());
        assert_eq!(
            contig_allocs, 0,
            "compute_contiguous(n_draws={n_draws}) performed {contig_allocs} heap allocations"
        );

        // Pre-built `&[&[f64]]` slice array with `ws.compute`: also zero allocations.
        let param_slices: Vec<Vec<&[f64]>> = (0..n_params)
            .map(|p| {
                (0..n_chains)
                    .map(|c| {
                        let start = p * stride + c * n_draws;
                        &archive[start..start + n_draws]
                    })
                    .collect()
            })
            .collect();

        let (sum_slices, slice_allocs) = count_allocs(|| {
            let mut acc = 0.0;
            for slices in &param_slices {
                let d = ws.compute(slices);
                acc += d.rhat.value + d.ess_bulk + d.ess_tail + d.mcse;
            }
            acc
        });
        assert!(sum_slices.is_finite());
        assert_eq!(
            slice_allocs, 0,
            "compute(n_draws={n_draws}) performed {slice_allocs} heap allocations"
        );

        // Default-constructed workspace: warms up on param 0, then zero allocations on params 1..P.
        let mut lazy_ws = DiagnosticWorkspace::default();
        let _ = lazy_ws.compute_contiguous(&archive[0..stride], n_chains, n_draws);
        let (_, steady_allocs) = count_allocs(|| {
            let mut acc = 0.0;
            for p in 1..n_params {
                let d = lazy_ws.compute_contiguous(
                    &archive[p * stride..(p + 1) * stride],
                    n_chains,
                    n_draws,
                );
                acc += d.ess_bulk;
            }
            acc
        });
        assert_eq!(
            steady_allocs, 0,
            "lazy workspace steady-state(n_draws={n_draws}) allocated {steady_allocs} times"
        );
    }
}

fn verify_rhat_and_bulk_ess_zero_alloc_and_parity() {
    for n_draws in [1000_usize, 1001_usize] {
        let n_chains = 4_usize;
        let n_params = 16_usize;
        let archive = gen_param_archive(n_params, n_chains, n_draws, 2026);
        let stride = n_chains * n_draws;
        let param_slices: Vec<Vec<&[f64]>> = (0..n_params)
            .map(|p| {
                (0..n_chains)
                    .map(|c| {
                        let start = p * stride + c * n_draws;
                        &archive[start..start + n_draws]
                    })
                    .collect()
            })
            .collect();
        let mut ws = DiagnosticWorkspace::new(n_chains, n_draws);

        let mut rhat_bulk_out = Vec::with_capacity(n_params);
        let ((), rhat_bulk_allocs) = count_allocs(|| {
            for p in 0..n_params {
                rhat_bulk_out.push(ws.compute_rhat_and_bulk_ess_contiguous(
                    &archive[p * stride..(p + 1) * stride],
                    n_chains,
                    n_draws,
                ));
            }
        });
        assert_eq!(
            rhat_bulk_allocs, 0,
            "compute_rhat_and_bulk_ess_contiguous(n_draws={n_draws}) allocated {rhat_bulk_allocs} times"
        );

        let mut rhat_only_out = Vec::with_capacity(n_params);
        let ((), rhat_only_allocs) = count_allocs(|| {
            for p in 0..n_params {
                rhat_only_out.push(ws.compute_rhat_contiguous(
                    &archive[p * stride..(p + 1) * stride],
                    n_chains,
                    n_draws,
                ));
            }
        });
        assert_eq!(
            rhat_only_allocs, 0,
            "compute_rhat_contiguous(n_draws={n_draws}) allocated {rhat_only_allocs} times"
        );

        for p in 0..n_params {
            let (want_rh, want_bulk) = rank_split_rhat_and_bulk_ess(&param_slices[p]);
            let want_rh_only = rank_split_rhat(&param_slices[p]);
            let (got_rh, got_bulk) = rhat_bulk_out[p];
            let got_rh_only = rhat_only_out[p];
            assert_eq!(got_rh.value.to_bits(), want_rh.value.to_bits());
            assert_eq!(got_bulk.to_bits(), want_bulk.to_bits());
            assert_eq!(got_rh_only.value.to_bits(), want_rh_only.value.to_bits());
        }
    }
}

#[allow(clippy::cast_precision_loss)]
fn verify_microbench_p500_c4_n1000() {
    let n_params = 500_usize;
    let n_chains = 4_usize;
    let n_draws = 1_000_usize;
    let stride = n_chains * n_draws;
    let archive = gen_param_archive(n_params, n_chains, n_draws, 334);

    // Baseline ("before"): separate `rank_split_rhat` + `bulk_tail_ess` + MCSE per parameter.
    let mut baseline_out = Vec::with_capacity(n_params);
    let t0 = Instant::now();
    let ((), before_allocs) = count_allocs(|| {
        for p in 0..n_params {
            let param_base = p * stride;
            let chain_slices: Vec<&[f64]> = (0..n_chains)
                .map(|c| &archive[param_base + c * n_draws..param_base + (c + 1) * n_draws])
                .collect();
            let rhat = rank_split_rhat(&chain_slices);
            let ess = bulk_tail_ess(&chain_slices);
            let param_all = &archive[param_base..param_base + stride];
            let total_n = param_all.len() as f64;
            let mean = param_all.iter().sum::<f64>() / total_n;
            let var = param_all
                .iter()
                .map(|&x| (x - mean) * (x - mean))
                .sum::<f64>()
                / (total_n - 1.0);
            let mcse = if ess.ess_bulk > 0.0 && ess.ess_bulk.is_finite() {
                var.sqrt() / ess.ess_bulk.sqrt()
            } else {
                f64::NAN
            };
            baseline_out.push((rhat.value, ess.ess_bulk, ess.ess_tail, mcse));
        }
    });
    let before_ms = t0.elapsed().as_secs_f64() * 1e3;

    // Fused ("after"): pre-allocated `DiagnosticWorkspace::new` reused across all P parameters.
    let mut ws = DiagnosticWorkspace::new(n_chains, n_draws);
    let mut fused_out = Vec::with_capacity(n_params);
    let t1 = Instant::now();
    let ((), after_allocs) = count_allocs(|| {
        for p in 0..n_params {
            let param_base = p * stride;
            let d =
                ws.compute_contiguous(&archive[param_base..param_base + stride], n_chains, n_draws);
            fused_out.push((d.rhat.value, d.ess_bulk, d.ess_tail, d.mcse));
        }
    });
    let after_ms = t1.elapsed().as_secs_f64() * 1e3;

    assert_eq!(after_allocs, 0, "expected 0 steady-state allocations");
    assert!(
        before_allocs > n_params * 10,
        "expected baseline to perform many heap allocations, got {before_allocs}"
    );
    for (p, (&(r0, b0, t0_v, m0), &(r1, b1, t1_v, m1))) in
        baseline_out.iter().zip(&fused_out).enumerate()
    {
        assert_eq!(r0.to_bits(), r1.to_bits(), "param {p}: rhat mismatch");
        assert_eq!(b0.to_bits(), b1.to_bits(), "param {p}: ess_bulk mismatch");
        assert_eq!(
            t0_v.to_bits(),
            t1_v.to_bits(),
            "param {p}: ess_tail mismatch"
        );
        assert_eq!(m0.to_bits(), m1.to_bits(), "param {p}: mcse mismatch");
    }

    eprintln!(
        "[microbench P={n_params} C={n_chains} N={n_draws}] before={before_ms:.2}ms ({before_allocs} allocs) -> after={after_ms:.2}ms ({after_allocs} steady-state allocs), speedup={:.2}x",
        before_ms / after_ms
    );
}

// Single test entry point in this integration binary guarantees no concurrent test thread can
// allocate while `TRACKING` is enabled.
#[test]
fn diagnostic_workspace_zero_alloc_and_microbench() {
    verify_zero_steady_state_allocations_even_and_odd();
    verify_rhat_and_bulk_ess_zero_alloc_and_parity();
    verify_microbench_p500_c4_n1000();
}

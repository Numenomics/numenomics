//! Multi-seed sampling parity test for Track 1b:
//! verifies that a Stan-MIR-lifted multiclass tanh softmax BNN compiled with the tiled
//! `FusedDenseMlp` kernel matches an independent pure-Rust un-fused reference target both
//! pointwise (`<= 1e-12`) and in 6-seed `run_cascade_v06` posterior sampling (ESS, R-hat,
//! divergences, and symmetry-invariant posterior moments).

#![allow(
    clippy::cast_precision_loss,
    clippy::items_after_statements,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines
)]

use core::cell::RefCell;

use numenomics_core::oracle::NormalizationProvenance;
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_diag::ess::bulk_tail_ess;
use numenomics_diag::rhat::rank_split_rhat;
use numenomics_ir::{CompiledDensity, DensityScratch, ModelGraph};
use numenomics_vnext::cascade::v06::{V06RunConfig, run_cascade_v06};
use numenomics_vnext::target::Target;

const SMALL_BNN_MIR: &str = include_str!("../fixtures/small_bnn.mir");

struct CompiledWrapper(CompiledDensity);

thread_local! {
    static TEST_SCRATCH: RefCell<DensityScratch> = RefCell::default();
}

impl Target for CompiledWrapper {
    fn dim(&self) -> usize {
        self.0.dim()
    }

    fn log_density(&self, theta: &[f64]) -> f64 {
        TEST_SCRATCH.with(|sc| self.0.log_density(theta, &mut sc.borrow_mut()))
    }

    fn log_density_grad(&self, theta: &[f64], grad: &mut [f64]) -> f64 {
        TEST_SCRATCH.with(|sc| self.0.log_density_grad(theta, grad, &mut sc.borrow_mut()))
    }

    fn normalization(&self) -> NormalizationProvenance {
        NormalizationProvenance::Unnormalized
    }
}

/// Independent pure-Rust reference for the exact same multiclass tanh softmax BNN.
struct ReferenceSoftmaxBnn {
    n: usize,
    d_in: usize,
    h: usize,
    c: usize,
    x_row_major: Vec<f64>,
    y: Vec<usize>,
}

impl ReferenceSoftmaxBnn {
    fn dim_total(&self) -> usize {
        self.d_in * self.h + self.h + self.h * self.c + self.c
    }

    fn split<'a>(&self, u: &'a [f64]) -> (&'a [f64], &'a [f64], &'a [f64], &'a [f64]) {
        let n_w1 = self.d_in * self.h;
        let n_w2 = self.h * self.c;
        let (w1, rest) = u.split_at(n_w1);
        let (b1, rest) = rest.split_at(self.h);
        let (w2, b2) = rest.split_at(n_w2);
        (w1, b1, w2, b2)
    }
}

impl Target for ReferenceSoftmaxBnn {
    fn dim(&self) -> usize {
        self.dim_total()
    }

    fn log_density(&self, u: &[f64]) -> f64 {
        let mut g = vec![0.0; self.dim()];
        self.log_density_grad(u, &mut g)
    }

    fn log_density_grad(&self, u: &[f64], grad: &mut [f64]) -> f64 {
        let half_ln_2pi = 0.5 * core::f64::consts::TAU.ln();
        let (w1, b1, w2, b2) = self.split(u);
        grad.fill(0.0);
        let mut lp = -(self.dim() as f64) * half_ln_2pi;
        for (i, &x) in u.iter().enumerate() {
            lp -= 0.5 * x * x;
            grad[i] = -x;
        }
        let n_w1 = self.d_in * self.h;
        let n_w2 = self.h * self.c;
        let (g_w1, rest) = grad.split_at_mut(n_w1);
        let (g_b1, rest) = rest.split_at_mut(self.h);
        let (g_w2, g_b2) = rest.split_at_mut(n_w2);

        let mut act = vec![0.0; self.h];
        let mut logits = vec![0.0; self.c];
        for i in 0..self.n {
            let xi = &self.x_row_major[i * self.d_in..(i + 1) * self.d_in];
            for j in 0..self.h {
                let mut pre = b1[j];
                for k in 0..self.d_in {
                    // Stan column-major `matrix[D_in, H]`: W1[k, j] at `k + d_in * j`.
                    pre += xi[k] * w1[k + self.d_in * j];
                }
                act[j] = pre.tanh();
            }
            for l in 0..self.c {
                let mut z = b2[l];
                for j in 0..self.h {
                    z += act[j] * w2[j + self.h * l];
                }
                logits[l] = z;
            }
            let m = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = logits.iter().map(|&v| (v - m).exp()).collect();
            let sum: f64 = exps.iter().sum();
            let lse = m + sum.ln();
            let yi = self.y[i];
            lp += logits[yi] - lse;

            let mut dact = vec![0.0; self.h];
            for l in 0..self.c {
                let dl = if l == yi { 1.0 } else { 0.0 } - exps[l] / sum;
                g_b2[l] += dl;
                for j in 0..self.h {
                    g_w2[j + self.h * l] += act[j] * dl;
                    dact[j] += dl * w2[j + self.h * l];
                }
            }
            for j in 0..self.h {
                let dpre = dact[j] * (1.0 - act[j] * act[j]);
                g_b1[j] += dpre;
                for k in 0..self.d_in {
                    g_w1[k + self.d_in * j] += xi[k] * dpre;
                }
            }
        }
        lp
    }
}

fn build_test_bnn() -> (CompiledWrapper, ReferenceSoftmaxBnn) {
    // Choose `N = 60, D_in = 10, H = 2, C = 4` so mean tape length per factor exceeds
    // `MAX_NODES_PER_FACTOR` (64) and `ModelGraph` compiles via `lift_density` (the exact path
    // taken by `friends_digits_bnn` / `friends_breast_cancer_bnn`), triggering `FusedDenseMlp`.
    let (n, d_in, h, c) = (60_usize, 10_usize, 2_usize, 4_usize);
    let mut rng = Substream::new(2026, PhaseDomain::Pilot, 0, 0);
    let x_rows: Vec<Vec<f64>> = (0..n)
        .map(|_| (0..d_in).map(|_| 0.7 * rng.normal_f64()).collect())
        .collect();
    let y_zero: Vec<usize> = (0..n).map(|i| (i * 2 + 1) % c).collect();
    let y_stan: Vec<usize> = y_zero.iter().map(|&v| v + 1).collect();

    let data_json = serde_json::json!({
        "N": n,
        "D_in": d_in,
        "H": h,
        "C": c,
        "X": x_rows,
        "y": y_stan,
    })
    .to_string();

    let mg = ModelGraph::from_stan_mir(SMALL_BNN_MIR, None, &data_json)
        .expect("small_bnn.mir should lift cleanly");
    let compiled = mg
        .compile_density()
        .expect("small_bnn should compile with FusedDenseMlp");
    // Fused MLP reduces all N*(H+C) matrix+tanh+lse ops to 1 scalar output op!
    assert!(
        compiled.stats().operations <= 4,
        "expected FusedDenseMlp to fuse BNN operations, got stats={:?}",
        compiled.stats()
    );

    let x_row_major: Vec<f64> = x_rows.into_iter().flatten().collect();
    let reference = ReferenceSoftmaxBnn {
        n,
        d_in,
        h,
        c,
        x_row_major,
        y: y_zero,
    };
    (CompiledWrapper(compiled), reference)
}

#[test]
fn fused_bnn_six_seed_sampling_parity_matches_reference() {
    let (fused, reference) = build_test_bnn();
    assert_eq!(fused.dim(), reference.dim());
    let d = fused.dim();

    // 1. Exact pointwise parity (<= 1e-12) across 12 random parameter vectors.
    let mut rng = Substream::new(77, PhaseDomain::Production, 0, 0);
    for pt_idx in 0..12 {
        let u: Vec<f64> = (0..d).map(|_| 0.8 * rng.normal_f64()).collect();
        let (mut gf, mut gr) = (vec![0.0; d], vec![0.0; d]);
        let lpf = fused.log_density_grad(&u, &mut gf);
        let lpr = reference.log_density_grad(&u, &mut gr);
        assert!(
            (lpf - lpr).abs() <= 1e-12 * lpr.abs().max(1.0),
            "pt {pt_idx}: lp {lpf} vs {lpr}"
        );
        let top = gr.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
        for (k, (&a, &b)) in gf.iter().zip(&gr).enumerate() {
            assert!(
                (a - b).abs() <= 1e-12 * top,
                "pt {pt_idx} grad[{k}]: {a} vs {b}"
            );
        }
    }

    fn summarize<T: Target + Sync>(target: &T) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let n_w1 = 10 * 2;
        let n_b1 = 2;
        let n_w2 = 2 * 4;
        let b2_off = n_w1 + n_b1 + n_w2;

        let mut rhats = Vec::new();
        let mut esss = Vec::new();
        // 6 symmetry-invariant moments: E[||W1||^2], E[||W2||^2], E[b2[0..3]], E[log_density]
        let mut sums = vec![0.0_f64; 6];
        let mut total = 0_usize;
        for seed in 1_u64..=6 {
            let cfg = V06RunConfig {
                seed,
                n_chains: 4,
                draws_per_chain: 300,
                parallel_chains: true,
                enable_symmetry: true,
                ..V06RunConfig::default()
            };
            let out = run_cascade_v06(target, &cfg);
            assert!(
                out.abstain_reason.is_none(),
                "seed {seed} abstained: {:?}",
                out.abstain_reason
            );
            assert_eq!(out.diagnostics.n_divergent, 0, "seed {seed} diverged");

            // Compute rank-split R-hat and bulk ESS on the 6 symmetry-invariant functionals.
            let mut max_inv_rhat = out.diagnostics.symmetry_rhat;
            let mut min_inv_ess = f64::INFINITY;
            let n_ch = out.chains.len();
            let mut inv_chains: Vec<Vec<Vec<f64>>> = vec![vec![Vec::new(); n_ch]; 6];
            for (c_idx, ch) in out.chains.iter().enumerate() {
                for draw in ch {
                    let w1_sq: f64 = draw[..n_w1].iter().map(|v| v * v).sum();
                    let w2_sq: f64 = draw[n_w1 + n_b1..b2_off].iter().map(|v| v * v).sum();
                    let vals = [
                        w1_sq,
                        w2_sq,
                        draw[b2_off],
                        draw[b2_off + 1],
                        draw[b2_off + 2],
                        target.log_density(draw),
                    ];
                    for (m, &val) in vals.iter().enumerate() {
                        sums[m] += val;
                        inv_chains[m][c_idx].push(val);
                    }
                    total += 1;
                }
            }
            for chs in &inv_chains {
                let slices: Vec<&[f64]> = chs.iter().map(Vec::as_slice).collect();
                max_inv_rhat = max_inv_rhat.max(rank_split_rhat(&slices).value);
                min_inv_ess = min_inv_ess.min(bulk_tail_ess(&slices).ess_bulk);
            }
            rhats.push(max_inv_rhat);
            esss.push(min_inv_ess);
        }
        let means: Vec<f64> = sums.into_iter().map(|s| s / total as f64).collect();
        (rhats, esss, means)
    }

    let (rhats_f, ess_f, means_f) = summarize(&fused);
    let (rhats_r, ess_r, means_r) = summarize(&reference);

    for seed_i in 0..6 {
        assert!(
            rhats_f[seed_i] <= 1.05 && rhats_r[seed_i] <= 1.05,
            "seed {}: rhat fused={:.4} ref={:.4}",
            seed_i + 1,
            rhats_f[seed_i],
            rhats_r[seed_i]
        );
        assert!(
            ess_f[seed_i] >= 100.0 && ess_r[seed_i] >= 100.0,
            "seed {}: ess fused={:.1} ref={:.1}",
            seed_i + 1,
            ess_f[seed_i],
            ess_r[seed_i]
        );
    }

    // Pooled 6-seed moments (7200 draws) must agree tightly between fused and reference.
    for (idx, (&mf, &mr)) in means_f.iter().zip(&means_r).enumerate() {
        let tol = 0.25 * mr.abs().max(1.0);
        assert!(
            (mf - mr).abs() <= tol,
            "moment[{idx}] mismatch: fused={mf:.4} vs ref={mr:.4} (tol={tol:.4})"
        );
    }
}

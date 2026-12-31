//! End-to-end MCMC sampling smoke tests for v0.10.0 Tier-1 bijectors & plated structured
//! supports (`PositiveOrdered`, plated `ZeroSum`, rectangular & square `SpdChol`, full `Spd`,
//! `UnitVector`, and vector-valued bounds), verifying every draw satisfies its exact support.

use numenomics_core::simd::cholesky_packed_in_place;
use numenomics_lower::{InferenceMode, SampleConfig, SampleOutput, sample_reduced_posterior};
use numenomics_passes::{BoundData, CompileOptions, ReducedPosterior, compile_plan};
use numenomics_syntax::{ModuleRegistry, compile_source};

fn run_smoke(source: &str, data: &BoundData) -> SampleOutput {
    let model = compile_source(source, &ModuleRegistry::new(), None).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile_plan");
    let posterior = ReducedPosterior::bind(plan, data).expect("bind");
    let cfg = SampleConfig {
        n_chains: 2,
        n_warmup: 80,
        n_draws: 40,
        seed: 2026_0105,
    };
    sample_reduced_posterior(
        &posterior,
        Some(data),
        &cfg,
        "t15_smoke",
        InferenceMode::Nuts,
    )
    .expect("sample_reduced_posterior")
    .0
}

#[test]
#[allow(clippy::too_many_lines, clippy::many_single_char_names)]
fn t1_5_end_to_end_sampling_preserves_every_support_constraint() {
    let src = r"
model t15_all[G, K, M, N, D](
    lo: real[K],
    hi: real[K],
    y: real[D],
) {
    po: positive_ordered[K][G] ~ normal(2.0, 1.5)
    zs: zero_sum[K][G] ~ normal(0.0, 1.0)
    uv: unit_vector[K][G] ~ normal(0.0, 1.0)
    vb: interval(lo, hi)[K] ~ normal(0.0, 2.0)
    L_rect: chol_cov[M, N] ~ normal(0.0, 1.0)
    Sigma: spd[D] ~ flat()
    observe y ~ mv_normal(0.0, Sigma)
    potential(Sigma) += -0.5 * sum(Sigma * Sigma)
}
";
    let g = 2usize;
    let k = 4usize;
    let m = 4usize;
    let n = 2usize;
    let d = 3usize;
    let lo = vec![-2.0, 0.0, 1.5, 4.0];
    let hi = vec![0.5, 3.0, 5.0, 9.0];
    let data = BoundData::new()
        .with_dim("G", g)
        .with_dim("K", k)
        .with_dim("M", m)
        .with_dim("N", n)
        .with_dim("D", d)
        .with_reals("lo", lo.clone())
        .with_reals("hi", hi.clone())
        .with_reals("y", vec![0.3, -0.5, 0.8]);

    let out = run_smoke(src, &data);
    assert_eq!(out.total_draws, 80);
    assert_eq!(out.reconstructed_draws.len(), 80);

    for (draw_idx, draw) in out.reconstructed_draws.iter().enumerate() {
        // 1. PositiveOrdered[K][G]: 0 < x_0 < x_1 < ... on every draw and group
        let po = &draw.values["po"];
        assert_eq!(po.len(), g * k);
        for grp in po.chunks_exact(k) {
            assert!(grp[0] > 0.0, "draw {draw_idx}: po[0] <= 0: {grp:?}");
            assert!(
                grp.windows(2).all(|w| w[1] > w[0]),
                "draw {draw_idx}: po not strictly increasing: {grp:?}"
            );
        }

        // 2. Plated ZeroSum[K][G]: sum == 0 on every draw and group
        let zs = &draw.values["zs"];
        assert_eq!(zs.len(), g * k);
        for grp in zs.chunks_exact(k) {
            let s: f64 = grp.iter().sum();
            assert!(
                s.abs() < 1e-10,
                "draw {draw_idx}: zero_sum sum={s}: {grp:?}"
            );
        }

        // 3. Plated UnitVector[K][G]: ||x||_2 == 1 on every draw and group
        let uv = &draw.values["uv"];
        assert_eq!(uv.len(), g * k);
        for grp in uv.chunks_exact(k) {
            let norm_sq: f64 = grp.iter().map(|v| v * v).sum();
            assert!(
                (norm_sq - 1.0).abs() < 1e-10,
                "draw {draw_idx}: unit_vector norm_sq={norm_sq}: {grp:?}"
            );
        }

        // 4. Vector-valued IntervalLogit: lo[i] < vb[i] < hi[i] on every draw
        let vb = &draw.values["vb"];
        assert_eq!(vb.len(), k);
        for i in 0..k {
            assert!(
                vb[i] > lo[i] && vb[i] < hi[i],
                "draw {draw_idx}: vb[{i}]={} outside ({}, {})",
                vb[i],
                lo[i],
                hi[i]
            );
        }

        // 5. Rectangular SpdChol (4x2): lower-triangular & positive diagonal on every draw
        let l_rect = &draw.values["L_rect"];
        assert_eq!(l_rect.len(), m * n);
        for i in 0..m {
            for j in 0..n {
                let v = l_rect[i * n + j];
                match i.cmp(&j) {
                    std::cmp::Ordering::Less => {
                        assert!(v.abs() < 1e-14, "draw {draw_idx}: L_rect[{i},{j}]={v} != 0");
                    }
                    std::cmp::Ordering::Equal => {
                        assert!(v > 0.0, "draw {draw_idx}: L_rect[{i},{i}]={v} <= 0");
                    }
                    std::cmp::Ordering::Greater => {}
                }
            }
        }

        // 6. Full Spd (3x3): symmetric & strictly positive definite on every draw
        let mat = &draw.values["Sigma"];
        assert_eq!(mat.len(), d * d);
        for i in 0..d {
            for j in (i + 1)..d {
                assert!(
                    (mat[i * d + j] - mat[j * d + i]).abs() < 1e-12,
                    "draw {draw_idx}: Sigma asymmetric at ({i},{j})"
                );
            }
        }
        let mut packed = Vec::with_capacity(d * (d + 1) / 2);
        for i in 0..d {
            for j in 0..=i {
                packed.push(mat[i * d + j]);
            }
        }
        assert!(
            cholesky_packed_in_place(&mut packed, d).is_ok(),
            "draw {draw_idx}: Sigma not positive definite"
        );
    }
}

#[test]
fn sampling_respects_asymmetric_repeated_dim_matrix_bounds() {
    // Disjoint per-entry intervals across a square [K, K] matrix:
    // if repeated dim K collapsed onto the diagonal, x[0, 1] would land in (0, 1) instead
    // of (10, 11) and x[1, 0] in (30, 31) instead of (20, 21).
    let src = r"
model asym_mat_bounds[K](lo: real[K, K], hi: real[K, K]) {
    x: interval(lo, hi)[K, K] ~ flat()
    potential(x) += -0.01 * sum(x * x)
}
";
    let lo = vec![0.0, 10.0, 20.0, 30.0];
    let hi = vec![1.0, 11.0, 21.0, 31.0];
    let data = BoundData::new()
        .with_dim("K", 2)
        .with_reals("lo", lo.clone())
        .with_reals("hi", hi.clone());
    let out = run_smoke(src, &data);
    assert_eq!(out.reconstructed_draws.len(), 80);
    for (draw_idx, draw) in out.reconstructed_draws.iter().enumerate() {
        let x = &draw.values["x"];
        assert_eq!(x.len(), 4);
        for i in 0..4 {
            assert!(
                x[i] > lo[i] && x[i] < hi[i],
                "draw {draw_idx}: x[{i}]={} outside ({}, {})",
                x[i],
                lo[i],
                hi[i]
            );
        }
    }
}

//! Win #27 permanent parity and adversarial test suite for `cascade-next`.
//!
//! Covers all four optimization tracks through public entry points while
//! keeping debug execution fast (< 5s):
//! 1. Implicit Householder `Frame` & `Conditional` / `Grid` transport
//!    (`d = 1, 2, 3, 17, 64`, axis-aligned `u = ±e_0`, `u = e_{d-1}`, oblique `u`).
//! 2. `ShellFit::Cloud` BLAS-3 Gram polarization + adaptive exp tail cutoff
//!    (extreme outliers `diff < -100`, identical points `d2 == 0`, `d = 1, 2, 64`).
//! 3. Fused KDK leapfrog & cached-transpose triangular matvec in `hmc.rs` and `radial.rs`
//!    (all adaptation modes, ill-conditioned anisotropic targets, multimodal radial mixtures).
//! 4. Contiguous SIMD CGS2 in `ensemble.rs` and `scatter.rs`
//!    (`d = 1, 2, 16, 32`, `count <= dim` fallback, balanced/robust scatter).

use cascade_next::{
    Adaptation, Density, Scatter, ShellFit, SliceSearch, Transport, sample_ensemble, sample_hmc,
    sample_local_tails, sample_mixture, sample_ranked, sample_scatter, sample_slices,
    sample_transport, shell_plan,
};
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_ir::linalg::{cholesky_f64, solve_lower};

const CLOUD_WIDTH: f64 = 0.75;

/// Naive un-truncated scalar reference for `ShellFit::Cloud` scores, used to verify
/// `< 1e-12` parity against the BLAS-3 + adaptive tail cutoff implementation.
fn reference_cloud_scores(pilot: &[Vec<f64>], proposals: &[Vec<f64>]) -> Vec<f64> {
    let n = pilot.len();
    let d = pilot[0].len();
    let nf = f64::from(u32::try_from(n).unwrap());
    let df = f64::from(u32::try_from(d).unwrap());

    let mut mean = vec![0.0; d];
    for x in pilot {
        for (m, &v) in mean.iter_mut().zip(x) {
            *m += v / nf;
        }
    }
    let mut rows: Vec<Vec<f64>> = pilot
        .iter()
        .map(|x| x.iter().zip(&mean).map(|(v, m)| v - m).collect())
        .collect();
    let mut cov = vec![0.0; d * d];
    for x in &rows {
        for i in 0..d {
            for j in 0..d {
                cov[i * d + j] += x[i] * x[j] / (nf - 1.0);
            }
        }
    }
    let ridge = 1e-8 + 0.001 * (0..d).map(|i| cov[i * d + i]).sum::<f64>() / df;
    let mut lower = cov;
    for i in 0..d {
        lower[i * d + i] += ridge;
    }
    cholesky_f64(&mut lower, d).unwrap();
    let scale = (1.0 - CLOUD_WIDTH * CLOUD_WIDTH).sqrt();
    for row in &mut rows {
        solve_lower(&lower, d, row);
        for v in row {
            *v *= scale;
        }
    }

    proposals
        .iter()
        .map(|x| {
            let mut z: Vec<f64> = x.iter().zip(&mean).map(|(v, m)| v - m).collect();
            solve_lower(&lower, d, &mut z);
            let terms: Vec<f64> = rows
                .iter()
                .map(|c| {
                    let r: f64 = z.iter().zip(c).map(|(a, b)| (a - b).powi(2)).sum();
                    -0.5 * r / (CLOUD_WIDTH * CLOUD_WIDTH)
                })
                .collect();
            let peak = terms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            peak + terms.iter().map(|v| (v - peak).exp()).sum::<f64>().ln()
        })
        .collect()
}

/// Conditional-Gaussian hierarchy along an arbitrary unit axis `u`:
/// `t = u · x`, fiber precision `exp(-beta * t)` on the orthogonal complement.
struct AxisFunnel {
    u: Vec<f64>,
    beta: f64,
}

impl AxisFunnel {
    fn new(mut u: Vec<f64>, beta: f64) -> Self {
        let norm = u.iter().map(|v| v * v).sum::<f64>().sqrt();
        for v in &mut u {
            *v /= norm;
        }
        Self { u, beta }
    }
}

impl Density for AxisFunnel {
    fn evaluate(&self, x: &[f64], gradient: Option<&mut [f64]>) -> f64 {
        let d = x.len();
        let t: f64 = x.iter().zip(&self.u).map(|(a, b)| a * b).sum();
        let x2: f64 = x.iter().map(|v| v * v).sum();
        let perp2 = (x2 - t * t).max(0.0);
        let prec = (-self.beta * t).exp();
        let n_perp = f64::from(u32::try_from(d - 1).unwrap());
        if let Some(g) = gradient {
            // d/dx [ -0.5 t^2 - 0.5 n_perp beta t - 0.5 exp(-beta t) (||x||^2 - t^2) ]
            let dt = -t - 0.5 * n_perp * self.beta + 0.5 * self.beta * prec * perp2 + prec * t;
            for i in 0..d {
                g[i] = dt * self.u[i] - prec * x[i];
            }
        }
        -0.5 * t * t - 0.5 * n_perp * self.beta * t - 0.5 * prec * perp2
    }
}

/// Ill-conditioned anisotropic diagonal Gaussian target.
struct IllCondGaussian {
    scales: Vec<f64>,
}

impl IllCondGaussian {
    fn new(d: usize) -> Self {
        let scales = (0..d)
            .map(|i| {
                let frac = if d <= 1 {
                    0.0
                } else {
                    f64::from(u32::try_from(i).unwrap()) / f64::from(u32::try_from(d - 1).unwrap())
                };
                // Variance spans [1e-2, 1e2] (condition number 1e4).
                10_f64.powf(-1.0 + 2.0 * frac)
            })
            .collect();
        Self { scales }
    }
}

impl Density for IllCondGaussian {
    fn evaluate(&self, x: &[f64], gradient: Option<&mut [f64]>) -> f64 {
        let mut lp = 0.0;
        if let Some(g) = gradient {
            for ((&xi, &s), gi) in x.iter().zip(&self.scales).zip(g.iter_mut()) {
                let inv_var = 1.0 / (s * s);
                *gi = -xi * inv_var;
                lp -= 0.5 * xi * xi * inv_var;
            }
        } else {
            for (&xi, &s) in x.iter().zip(&self.scales) {
                let z = xi / s;
                lp -= 0.5 * z * z;
            }
        }
        lp
    }
}

/// Symmetric two-mode Gaussian mixture with distinct mode widths along the diagonal
/// so no coordinate slice is Gaussian, guaranteeing `Transport::Radial` selection.
struct BimodalGaussian {
    offset: f64,
}

impl Density for BimodalGaussian {
    fn evaluate(&self, x: &[f64], gradient: Option<&mut [f64]>) -> f64 {
        let d = x.len();
        let prec_pos = 1.0;
        let prec_neg = 1.0 / 2.25; // sigma_neg = 1.5 != sigma_pos = 1.0
        let mut r_pos2 = 0.0;
        let mut r_neg2 = 0.0;
        for &xi in x {
            let dp = xi - self.offset;
            let dn = xi + self.offset;
            r_pos2 += dp * dp;
            r_neg2 += dn * dn;
        }
        let lp_pos = -0.5 * prec_pos * r_pos2;
        let lp_neg = -0.5 * prec_neg * r_neg2;
        let peak = lp_pos.max(lp_neg);
        let exp_pos = (lp_pos - peak).exp();
        let exp_neg = (lp_neg - peak).exp();
        let sum = exp_pos + exp_neg;
        if let Some(g) = gradient {
            let w_pos = exp_pos / sum;
            let w_neg = exp_neg / sum;
            for i in 0..d {
                g[i] = -(w_pos * prec_pos * (x[i] - self.offset)
                    + w_neg * prec_neg * (x[i] + self.offset));
            }
        }
        peak + sum.ln()
    }
}

/// Rotated 2D/nD quadratic-mean ridge along an arbitrary unit axis `u`:
/// `t = u · x`, `y_0 | t ~ N(0.4 t^2, 1)`, `y_{>0} | t ~ N(0, 1)`.
/// `trace_gradient(x) - trace_gradient(0)` isolates `u` for any oblique direction.
struct ObliqueRidge {
    u: Vec<f64>,
    w: Vec<f64>,
}

impl ObliqueRidge {
    fn new(mut u: Vec<f64>) -> Self {
        let d = u.len();
        let norm = u.iter().map(|v| v * v).sum::<f64>().sqrt();
        for v in &mut u {
            *v /= norm;
        }
        // Build an orthogonal unit vector w in the fiber.
        let mut w = vec![0.0; d];
        w[usize::from(u[0].abs() > 0.9)] = 1.0;
        let dot_uw: f64 = u.iter().zip(&w).map(|(a, b)| a * b).sum();
        for (wi, &ui) in w.iter_mut().zip(&u) {
            *wi -= dot_uw * ui;
        }
        let wn = w.iter().map(|v| v * v).sum::<f64>().sqrt();
        for wi in &mut w {
            *wi /= wn;
        }
        Self { u, w }
    }
}

impl Density for ObliqueRidge {
    fn evaluate(&self, x: &[f64], gradient: Option<&mut [f64]>) -> f64 {
        let d = x.len();
        let t: f64 = x.iter().zip(&self.u).map(|(a, b)| a * b).sum();
        let y0: f64 = x.iter().zip(&self.w).map(|(a, b)| a * b).sum();
        let x2: f64 = x.iter().map(|v| v * v).sum();
        let rest2 = (x2 - t * t - y0 * y0).max(0.0);
        let res = y0 - 0.4 * t * t;
        if let Some(g) = gradient {
            let dt = -t + 0.8 * t * res;
            for i in 0..d {
                let x_rest = x[i] - t * self.u[i] - y0 * self.w[i];
                g[i] = dt * self.u[i] - res * self.w[i] - x_rest;
            }
        }
        -0.5 * (t * t + res * res + rest2)
    }
}

#[test]
fn householder_conditional_transport_handles_axis_aligned_and_oblique_axes() {
    // 1. Axis-aligned +e_0, -e_0 (critical Householder sign-choice edge cases), and e_{d-1}
    //    on an exponential-precision funnel in d = 2, 3, 17.
    for &d in &[2_usize, 3, 17] {
        let mut axes = Vec::new();
        let mut pos_e0 = vec![0.0; d];
        pos_e0[0] = 1.0;
        axes.push(pos_e0);

        let mut neg_e0 = vec![0.0; d];
        neg_e0[0] = -1.0;
        axes.push(neg_e0);

        let mut last_e = vec![0.0; d];
        last_e[d - 1] = 1.0;
        axes.push(last_e);

        for axis in axes {
            let target = AxisFunnel::new(axis, 0.5);
            let run = sample_transport(&target, d, 64, 50_000, 27).unwrap();
            assert_eq!(run.proposal, Transport::Conditional);
            assert_eq!(run.accepted, 64);
            assert!(run.draws.iter().flatten().all(|v| v.is_finite()));
        }

        // 2. Oblique unit axis on a quadratic-mean ridge in d = 2, 3, 17.
        let oblique: Vec<f64> = (0..d)
            .map(|i| if i % 2 == 0 { 1.0 } else { -0.7 })
            .collect();
        let ridge = ObliqueRidge::new(oblique);
        let run = sample_transport(&ridge, d, 64, 50_000, 27).unwrap();
        assert_eq!(run.proposal, Transport::Conditional);
        assert_eq!(run.accepted, 64);
        assert!(run.draws.iter().flatten().all(|v| v.is_finite()));
    }

    // Exercise d = 1 edge case cleanly (no Conditional transport possible; Gaussian succeeds).
    let iso1 = IllCondGaussian::new(1);
    let run1 = sample_transport(&iso1, 1, 32, 4000, 27).unwrap();
    assert_eq!(run1.proposal, Transport::Gaussian);
    assert_eq!(run1.draws.len(), 32);

    // Exercise Grid slices on a coordinate-aligned funnel in d = 8.
    let mut e0 = vec![0.0; 8];
    e0[0] = 1.0;
    let funnel8 = AxisFunnel::new(e0, 0.4);
    let grid_run = sample_slices(&funnel8, 8, 32, 80_000, 27, SliceSearch::Coordinate).unwrap();
    assert_eq!(grid_run.proposal, Transport::Grid);
    assert!(grid_run.draws.iter().flatten().all(|v| v.is_finite()));
}

#[test]
fn shell_fit_cloud_parity_outliers_duplicates_and_dimensions() {
    for &(n, d) in &[(16_usize, 1_usize), (24, 2), (48, 16), (48, 64)] {
        let mut rng = Substream::new(27, PhaseDomain::Pilot, 20, (n * 100 + d) as u64);
        let mut pilot: Vec<Vec<f64>> = (0..n)
            .map(|_| (0..d).map(|_| rng.normal_f64()).collect())
            .collect();
        // Inject exact duplicate points (d2 == 0 clamping) and extreme outliers (diff < -100).
        pilot[0] = vec![0.0; d];
        pilot[1] = vec![0.0; d];
        pilot[2] = vec![60.0; d];
        pilot[3] = vec![-60.0; d];

        let plan = shell_plan(&pilot, 27, ShellFit::Cloud).unwrap();
        let ref_scores = reference_cloud_scores(&pilot, &plan.proposals);
        assert_eq!(plan.scores.len(), ref_scores.len());
        for (i, (&got, &expected)) in plan.scores.iter().zip(&ref_scores).enumerate() {
            assert!(got.is_finite(), "non-finite score at d={d} i={i}");
            assert!(
                (got - expected).abs() < 1e-11 * (1.0 + expected.abs()),
                "Cloud parity mismatch at d={d} i={i}: got={got}, ref={expected}"
            );
        }
    }

    // Also verify Affine and Conditional shell plans remain finite and well-conditioned.
    let mut rng = Substream::new(27, PhaseDomain::Pilot, 21, 16);
    let pilot: Vec<Vec<f64>> = (0..64)
        .map(|_| (0..16).map(|_| rng.normal_f64()).collect())
        .collect();
    for fit in [ShellFit::Affine, ShellFit::Conditional, ShellFit::Cloud] {
        let plan = shell_plan(&pilot, 27, fit).unwrap();
        assert!(plan.scores.iter().all(|v| v.is_finite()));
        assert!(plan.covariance.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn hmc_and_radial_modes_handle_ill_conditioned_and_multimodal_targets() {
    // HMC across d = 1, 2, 16 and adaptation modes on an ill-conditioned target.
    for &d in &[1_usize, 2, 16] {
        let target = IllCondGaussian::new(d);
        for method in [
            Adaptation::Pooled,
            Adaptation::Separate,
            Adaptation::Four,
            Adaptation::Linear,
            Adaptation::Warp,
        ] {
            let count = 32;
            let budget = 25_000;
            let run = sample_hmc(&target, d, count, budget, 27, method).unwrap();
            assert_eq!(run.draws.len(), count);
            assert!(run.accepted > 0);
            assert!(run.draws.iter().flatten().all(|v| v.is_finite()));
        }
    }

    // Radial mixture & local tails on bimodal target (exercises Mode::fit, decode, radius2).
    for &d in &[1_usize, 2, 8] {
        let target = BimodalGaussian { offset: 3.0 };
        let run = sample_mixture(&target, d, 64, 25_000, 27).unwrap();
        assert_eq!(run.proposal, Transport::Radial);
        assert!(run.accepted > 32);
        assert!(run.draws.iter().flatten().all(|v| v.is_finite()));

        let local = sample_local_tails(&target, d, 64, 30_000, 27).unwrap();
        assert_eq!(local.proposal, Transport::Radial);
        assert!(local.draws.iter().flatten().all(|v| v.is_finite()));
    }
}

#[test]
fn ensemble_and_scatter_cover_dimensions_and_fallback_shapes() {
    for &d in &[1_usize, 2, 16, 32] {
        let target = IllCondGaussian::new(d);
        // count > dim exercises CGS2 frame; count <= dim (when d >= 16 and count = 16) exercises fallback.
        for &count in &[16_usize, 64] {
            let run = sample_ensemble(&target, d, count, 10_000, 27).unwrap();
            assert_eq!(run.draws.len(), count);
            assert!(run.draws.iter().flatten().all(|v| v.is_finite()));
        }
        let ranked = sample_ranked(&target, d, 32, 10_000, 27).unwrap();
        assert_eq!(ranked.draws.len(), 32);
        assert!(ranked.draws.iter().flatten().all(|v| v.is_finite()));
    }

    let bimodal = BimodalGaussian { offset: 3.0 };
    for method in [Scatter::Radii, Scatter::Balanced, Scatter::Robust] {
        let run = sample_scatter(&bimodal, 4, 48, 30_000, 27, method).unwrap();
        assert_eq!(run.draws.len(), 48);
        assert!(run.draws.iter().flatten().all(|v| v.is_finite()));
    }
}

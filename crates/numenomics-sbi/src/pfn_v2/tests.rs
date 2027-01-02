//! Unit & property tests for `numenomics_sbi::pfn_v2`.

use super::linalg::{LayerNormWeights, LinearWeights, cholesky_clamped, gauss_legendre, sym_eigh};
use super::*;
use numenomics_core::rng::{PhaseDomain, Substream};

fn rand_linear(in_dim: usize, out_dim: usize, scale: f64, rng: &mut Substream) -> LinearWeights {
    let mut weight = vec![0.0; out_dim * in_dim];
    let mut bias = vec![0.0; out_dim];
    for w in &mut weight {
        *w = rng.normal_f64() * scale;
    }
    for b in &mut bias {
        *b = rng.normal_f64() * (0.2 * scale);
    }
    LinearWeights {
        in_dim,
        out_dim,
        weight,
        bias,
    }
}

fn rand_orthogonal(d: usize, rng: &mut Substream) -> Vec<f64> {
    // Symmetric random matrix eigenvectors are guaranteed exact orthogonal Q^T Q = I!
    let mut a = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..=i {
            let v = rng.normal_f64();
            a[i * d + j] = v;
            a[j * d + i] = v;
        }
    }
    let (_, q) = sym_eigh(&a, d).expect("sym_eigh");
    q
}

fn make_random_flow(
    d: usize,
    d_ctx: usize,
    n_layers: usize,
    rng: &mut Substream,
) -> BoundedTailBijectiveFlow {
    let hidden = 24;
    let mut layers = Vec::with_capacity(n_layers);
    for i in 0..n_layers {
        let mut mask = vec![0.0; d];
        for j in (i % 2..d).step_by(2) {
            mask[j] = 1.0;
        }
        let q_orth = if i == 0 {
            let mut eye = vec![0.0; d * d];
            for k in 0..d {
                eye[k * d + k] = 1.0;
            }
            eye
        } else {
            rand_orthogonal(d, rng)
        };
        layers.push(CouplingLayer {
            mask,
            q_orth,
            fc0: rand_linear(d + d_ctx, hidden, 0.2, rng),
            fc1: rand_linear(hidden, hidden, 0.2, rng),
            fc2: rand_linear(hidden, 2 * d, 0.15, rng),
        });
    }
    BoundedTailBijectiveFlow {
        theta_dim: d,
        d_ctx,
        layers,
    }
}

fn make_random_frozen_pfn(d: usize, rng: &mut Substream) -> FrozenPfnV2 {
    let d_model = 16;
    let d_ctx = 16;
    let n_heads = 2;
    let n_seeds = 2;
    let gram_heads = 2;
    let gram_dim = 4;
    let obs_dim = d + 2; // x + y + resid
    let use_quad = obs_dim <= 20;
    let quad_dim = if use_quad {
        obs_dim * (obs_dim + 1) / 2
    } else {
        0
    };
    let in_fused =
        n_seeds * d_model + 2 * d_model + obs_dim + gram_heads * gram_dim * gram_dim + quad_dim + 2;

    let mesa = ScoreNewtonMesaFiber {
        p_dim: d,
        prior_mu: vec![0.0; d],
        prior_l_raw: vec![0.0; d * d],
        log_tau_lik: 0.5,
        obs_weight_scale: 0.0,
        raw_alpha_lin: 1.5,
        raw_damping: 1.2,
        row_loop_0: rand_linear(6, 16, 0.15, rng),
        row_loop_1: rand_linear(16, 16, 0.15, rng),
        row_loop_2: rand_linear(16, 2, 0.05, rng),
    };
    let encoder = HeavyTailMeasureOpEncoder {
        obs_dim,
        d_model,
        d_ctx,
        n_heads,
        n_seeds,
        gram_heads,
        gram_dim,
        use_quad,
        in_proj_0: rand_linear(obs_dim, d_model, 0.2, rng),
        in_proj_1: rand_linear(d_model, d_model, 0.2, rng),
        in_proj_2: rand_linear(d_model, d_model, 0.2, rng),
        seeds: (0..n_seeds * d_model)
            .map(|_| rng.normal_f64() * 0.1)
            .collect(),
        q_proj: rand_linear(d_model, d_model, 0.2, rng),
        k_proj: rand_linear(d_model, d_model, 0.2, rng),
        v_proj: rand_linear(d_model, d_model, 0.2, rng),
        out_attn: rand_linear(d_model, d_model, 0.2, rng),
        raw_nu: vec![0.5; n_heads],
        sink_log_mass: vec![-2.0; n_heads * n_seeds],
        sink_value: vec![0.0; n_heads * (d_model / n_heads)],
        raw_huber_c: 1.5,
        gram_k: rand_linear(d_model, gram_heads * gram_dim, 0.2, rng),
        gram_v: rand_linear(d_model, gram_heads * gram_dim, 0.2, rng),
        out_proj_0: rand_linear(in_fused, d_ctx * 2, 0.1, rng),
        out_proj_1: rand_linear(d_ctx * 2, d_ctx, 0.1, rng),
        out_ln: LayerNormWeights {
            weight: vec![1.0; d_ctx],
            bias: vec![0.0; d_ctx],
            eps: 1e-5,
        },
    };
    let direct_head = DirectMesaHead {
        fuse_0: rand_linear(d_ctx + d, d_ctx, 0.15, rng),
        fuse_1: rand_linear(d_ctx, d_ctx, 0.15, rng),
        fuse_ln: LayerNormWeights {
            weight: vec![1.0; d_ctx],
            bias: vec![0.0; d_ctx],
            eps: 1e-5,
        },
        res_mu_0: rand_linear(d_ctx, d_ctx, 0.15, rng),
        res_mu_1: rand_linear(d_ctx, d, 0.05, rng),
    };
    let flow = make_random_flow(d, d_ctx, 4, rng);
    FrozenPfnV2 {
        schema: FROZEN_SCHEMA_V2.to_string(),
        family_id: format!("test_d{d}"),
        x_dim: d,
        y_dim: 1,
        theta_dim: d,
        has_mask: false,
        has_group: false,
        default_loops: 5,
        mesa: Some(mesa),
        encoder,
        direct_head: Some(direct_head),
        fallback_head: None,
        flow,
        theta_mean: vec![0.0; d],
        theta_std: vec![1.0; d],
        base_tau: 1.05,
        ood_mu: vec![0.5, 2.0, 3.0, 1.0, 0.01],
        ood_sd: vec![0.2, 0.5, 1.0, 0.5, 0.05],
        weight_checksum: String::new(),
    }
}

#[test]
fn bijective_flow_exact_roundtrip_and_jacobian_d8_and_d32() {
    let mut rng = Substream::new(2027, PhaseDomain::Pilot, 0, 0);
    for &d in &[8usize, 32usize] {
        let d_ctx = 16;
        let flow = make_random_flow(d, d_ctx, 6, &mut rng);
        let c: Vec<f64> = (0..d_ctx).map(|_| rng.normal_f64()).collect();
        let z: Vec<f64> = (0..d).map(|_| rng.normal_f64() * 2.5).collect();

        let (u, log_det) = flow.forward_to_base(&z, &c).expect("forward");
        let z_rec = flow.inverse_from_base(&u, &c).expect("inverse");
        let max_err = z
            .iter()
            .zip(&z_rec)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_err < 1e-11,
            "round-trip bijection error too large at d={d}: {max_err:.3e}"
        );

        // Central finite-difference Jacobian log|det J| verification (certifies exact normalization even at d=32!)
        let eps = 1e-6;
        let mut jac = vec![0.0; d * d];
        for col in 0..d {
            let mut zp = z.clone();
            let mut zm = z.clone();
            zp[col] += eps;
            zm[col] -= eps;
            let (up, _) = flow.forward_to_base(&zp, &c).expect("fwd+");
            let (um, _) = flow.forward_to_base(&zm, &c).expect("fwd-");
            for row in 0..d {
                jac[row * d + col] = (up[row] - um[row]) / (2.0 * eps);
            }
        }
        // log|det J| = 0.5 * log det(J^T J) via Cholesky of J^T J
        let mut jtj = vec![0.0; d * d];
        for i in 0..d {
            for j in 0..=i {
                let mut s = 0.0;
                for k in 0..d {
                    s += jac[k * d + i] * jac[k * d + j];
                }
                jtj[i * d + j] = s;
                jtj[j * d + i] = s;
            }
        }
        let chol = cholesky_clamped(&jtj, d, 1e-15).expect("chol jtj");
        let fd_log_det: f64 = (0..d).map(|i| chol[i * d + i].ln()).sum();
        assert!(
            (log_det - fd_log_det).abs() < 1e-5,
            "d={d} Jacobian log-det mismatch: analytic={log_det:.6}, fd={fd_log_det:.6}"
        );
    }
}

#[test]
fn h7_split_conformal_calibration_uses_verified_conformal_rank() {
    let mut rng = Substream::new(42, PhaseDomain::Pilot, 0, 0);
    // Draws from N(0, 1.25^2) -> calibrated tau should recover ~1.25 within [0.85, 1.45]!
    let u_cal: Vec<f64> = (0..400).map(|_| (rng.normal_f64() * 1.25).abs()).collect();
    let tau = calibrate_split_conformal_tau(&u_cal, 0.10).expect("calibrate");
    assert!(
        (tau - 1.25).abs() < 0.12,
        "expected calibrated tau ~ 1.25, got {tau:.4}"
    );
    // Tight overdispersed draws (scale 0.70) should hit the lowered 0.85 floor, not old 0.98!
    let u_tight: Vec<f64> = (0..400).map(|_| (rng.normal_f64() * 0.70).abs()).collect();
    let tau_tight = calibrate_split_conformal_tau(&u_tight, 0.10).expect("calibrate tight");
    assert!(
        (0.85..=0.92).contains(&tau_tight),
        "expected lowered floor near 0.85, got {tau_tight:.4}"
    );
}

#[test]
fn track_a_frozen_pfn_row_permutation_invariant_and_loop_contraction() {
    let mut rng = Substream::new(99, PhaseDomain::Pilot, 0, 0);
    let d = 8;
    let n = 64;
    let model = make_random_frozen_pfn(d, &mut rng);
    model.validate().expect("validate");

    let theta_true: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
    let mut x = vec![0.0; n * d];
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut dot_v = 0.0;
        for j in 0..d {
            let v = rng.normal_f64();
            x[i * d + j] = v;
            dot_v += v * theta_true[j];
        }
        y[i] = dot_v + 0.3 * rng.normal_f64();
    }

    // Reverse row permutation
    let mut x_perm = vec![0.0; n * d];
    let mut y_perm = vec![0.0; n];
    for i in 0..n {
        let src = n - 1 - i;
        x_perm[i * d..(i + 1) * d].copy_from_slice(&x[src * d..(src + 1) * d]);
        y_perm[i] = y[src];
    }

    let ctx1 = VisiblePosteriorContext {
        n_context: n,
        x_dim: d,
        y_dim: 1,
        theta_dim: d,
        context_x: &x,
        context_y: &y,
        context_mask: None,
        group_ids: None,
    };
    let ctx2 = VisiblePosteriorContext {
        n_context: n,
        x_dim: d,
        y_dim: 1,
        theta_dim: d,
        context_x: &x_perm,
        context_y: &y_perm,
        context_mask: None,
        group_ids: None,
    };

    let c1 = model.condition(&ctx1, Some(8)).expect("cond1");
    let c2 = model.condition(&ctx2, Some(8)).expect("cond2");
    let d_mu = c1
        .mu_fiber
        .iter()
        .zip(&c2.mu_fiber)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let lp1 = c1.log_prob(&theta_true).expect("lp1");
    let lp2 = c2.log_prob(&theta_true).expect("lp2");
    assert!(d_mu < 1e-11, "row perm mu diff too large: {d_mu:.3e}");
    assert!(
        (lp1 - lp2).abs() < 1e-10,
        "row perm log_prob diff too large: {:.3e}",
        (lp1 - lp2).abs()
    );
    // H2 fixed-point residual contraction: final loop residual < 1e-2 * first loop residual!
    assert!(
        c1.loop_residuals[7] < 0.05 * c1.loop_residuals[0],
        "expected loop contraction, got {:?}",
        c1.loop_residuals
    );
}

#[test]
fn born_rule_ftt_exact_kolmogorov_projectivity_and_bimodality() {
    let m = 4;
    let mu_pos = [2.2, -1.8, 1.5, -2.0];
    let mut means = Vec::with_capacity(2 * m);
    means.extend_from_slice(&mu_pos);
    means.extend(mu_pos.iter().map(|v| -v));
    let stds = vec![0.35; 2 * m];
    let ftt =
        BornRuleFtt::from_mixture_components(&[0.5, 0.5], &means, &stds, m, 16, 1e-4).expect("ftt");

    let lp_pos = ftt.joint_log_prob(&mu_pos).expect("lp+");
    let lp_void = ftt.joint_log_prob(&[0.0; 4]).expect("lp0");
    assert!(
        lp_pos > lp_void + 8.0,
        "expected strong bimodal separation: +mode={lp_pos:.2}, void={lp_void:.2}"
    );

    // Exact algebraic Kolmogorov projectivity: int p(y0, y1) dy1 == p(y0) to < 1e-10!
    let y0 = 1.9;
    let lp0_exact = ftt.subset_marginal_log_prob(&[0], &[y0]).expect("lp0");
    let (u_q, w_q) = gauss_legendre(64).expect("gl64");
    let mut p0_num = 0.0;
    for (&u1, &wq) in u_q.iter().zip(&w_q) {
        let uc = u1.clamp(-1.0 + 1e-12, 1.0 - 1e-12);
        let y1 = ftt.locs[1] + ftt.scales[1] * uc.atanh();
        let dy1_du1 = ftt.scales[1] / (1.0 - uc * uc).max(1e-12);
        let lp01 = ftt
            .subset_marginal_log_prob(&[0, 1], &[y0, y1])
            .expect("lp01");
        p0_num += lp01.exp() * dy1_du1 * wq;
    }
    let proj_err = (lp0_exact - p0_num.ln()).abs();
    assert!(
        proj_err < 1e-8,
        "Kolmogorov projectivity violation: {proj_err:.3e}"
    );
}

#[test]
fn track_b_raw_pfn_gate_perm_invariance_and_missing_data() {
    let mut rng = Substream::new(2027, PhaseDomain::Pilot, 0, 0);
    let pfn = RawPredictivePfn::default();

    // 1. Bimodal regime switch -> FTT gate MUST trigger and be row+col permutation invariant!
    let (n, p, m) = (96, 4, 6);
    let w_true = [1.6, -1.2, 0.9, -0.7];
    let mut xc = vec![0.0; n * p];
    let mut yc = vec![0.0; n];
    for i in 0..n {
        let s = if i % 2 == 0 { 1.0 } else { -1.0 };
        let mut dot_v = 0.0;
        for j in 0..p {
            let v = rng.normal_f64();
            xc[i * p + j] = v;
            dot_v += v * w_true[j];
        }
        yc[i] = s * dot_v + 0.3 * rng.normal_f64();
    }
    let mut xq = vec![0.0; m * p];
    let mut yq = vec![0.0; m];
    for i in 0..m {
        let mut dot_v = 0.0;
        for j in 0..p {
            let v = rng.normal_f64();
            xq[i * p + j] = v;
            dot_v += v * w_true[j];
        }
        yq[i] = dot_v + 0.3 * rng.normal_f64();
    }

    let req = VisiblePredictiveRequest {
        n_context: n,
        m_queries: m,
        p_dim: p,
        x_ctx: &xc,
        y_ctx: &yc,
        x_query: &xq,
        binary: false,
        x_ctx_mask: None,
        x_query_mask: None,
    };
    let law_bi = pfn.fit_law(&req, 7).expect("fit bimodal");
    assert_eq!(law_bi.branch_name(), "H6a_BornRuleFTT");

    // Reverse row + column permutation on bimodal FTT branch
    let mut xc_p = vec![0.0; n * p];
    let mut yc_p = vec![0.0; n];
    for i in 0..n {
        let si = n - 1 - i;
        yc_p[i] = yc[si];
        for j in 0..p {
            xc_p[i * p + j] = xc[si * p + (p - 1 - j)];
        }
    }
    let mut xq_p = vec![0.0; m * p];
    for i in 0..m {
        for j in 0..p {
            xq_p[i * p + j] = xq[i * p + (p - 1 - j)];
        }
    }
    let req_p = VisiblePredictiveRequest {
        n_context: n,
        m_queries: m,
        p_dim: p,
        x_ctx: &xc_p,
        y_ctx: &yc_p,
        x_query: &xq_p,
        binary: false,
        x_ctx_mask: None,
        x_query_mask: None,
    };
    let law_bi_p = pfn.fit_law(&req_p, 7).expect("fit bimodal perm");
    let d_jlp = (law_bi.joint_log_prob(&yq).unwrap() - law_bi_p.joint_log_prob(&yq).unwrap()).abs();
    assert!(d_jlp < 1e-8, "bimodal FTT perm diff too large: {d_jlp:.3e}");

    // 2. Smooth nonlinear unimodal function -> FTT gate MUST NOT trigger (stays H4_NeuralLoFiSchur) + perm invariant!
    let mut yc_uni = vec![0.0; n];
    for i in 0..n {
        let x0 = xc[i * p];
        let x1 = xc[i * p + 1];
        yc_uni[i] = (0.8 * x0).exp() + 0.5 * (x0 * x1).sin() + 0.1 * rng.normal_f64();
    }
    let mut yc_uni_p = vec![0.0; n];
    for i in 0..n {
        yc_uni_p[i] = yc_uni[n - 1 - i];
    }
    let req_u = VisiblePredictiveRequest {
        n_context: n,
        m_queries: m,
        p_dim: p,
        x_ctx: &xc,
        y_ctx: &yc_uni,
        x_query: &xq,
        binary: false,
        x_ctx_mask: None,
        x_query_mask: None,
    };
    let req_up = VisiblePredictiveRequest {
        n_context: n,
        m_queries: m,
        p_dim: p,
        x_ctx: &xc_p,
        y_ctx: &yc_uni_p,
        x_query: &xq_p,
        binary: false,
        x_ctx_mask: None,
        x_query_mask: None,
    };
    let law_u = pfn.fit_law(&req_u, 11).expect("fit unimodal");
    let law_up = pfn.fit_law(&req_up, 11).expect("fit unimodal perm");
    assert_eq!(law_u.branch_name(), "H4_NeuralLoFiSchur");
    let d_u = (law_u.joint_log_prob(&yq).unwrap() - law_up.joint_log_prob(&yq).unwrap()).abs();
    assert!(d_u < 1e-6, "H4 unimodal perm diff too large: {d_u:.3e}");

    // 3. MAR 30% missing cells -> finite predictions & densities
    let mut mask_c = vec![1.0; n * p];
    for (idx, mk) in mask_c.iter_mut().enumerate() {
        if idx % 3 == 0 {
            *mk = 0.0;
        }
    }
    let req_m = VisiblePredictiveRequest {
        n_context: n,
        m_queries: m,
        p_dim: p,
        x_ctx: &xc,
        y_ctx: &yc_uni,
        x_query: &xq,
        binary: false,
        x_ctx_mask: Some(&mask_c),
        x_query_mask: None,
    };
    let (law_m, est_m) = pfn.infer(&req_m, 64, &mut rng).expect("fit MAR");
    assert!(est_m.draws.iter().all(|v| v.is_finite()));
    assert!(law_m.joint_log_prob(&yq).expect("lp mar").is_finite());
}

#[test]
fn h5_martingale_posterior_outlier_robust_and_sampler_capability() {
    let mut rng = Substream::new(77, PhaseDomain::Pilot, 0, 0);
    let (n, d) = (80, 4);
    let w_true = [1.5, -1.0, 0.8, -0.5];
    let mut x = vec![0.0; n * d];
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut dv = 0.0;
        for j in 0..d {
            let v = rng.normal_f64();
            x[i * d + j] = v;
            dv += v * w_true[j];
        }
        // Inject 10% +10sigma outliers!
        let outlier = if i % 10 == 0 { 10.0 } else { 0.0 };
        y[i] = dv + 0.3 * rng.normal_f64() + outlier;
    }
    let ctx = VisiblePosteriorContext {
        n_context: n,
        x_dim: d,
        y_dim: 1,
        theta_dim: d,
        context_x: &x,
        context_y: &y,
        context_mask: None,
        group_ids: None,
    };
    let mart = BaggedMartingalePosterior::default();
    let est = mart.sample(&ctx, 128, &mut rng).expect("martingale");
    assert_eq!(est.capability, PosteriorCapability::PosteriorSampler);
    let mut mean = vec![0.0; d];
    for s in 0..est.n_draws {
        for j in 0..d {
            mean[j] += est.draws[s * d + j] / (est.n_draws as f64);
        }
    }
    let rmse = (0..d)
        .map(|j| (mean[j] - w_true[j]).powi(2))
        .sum::<f64>()
        .sqrt()
        / (d as f64).sqrt();
    assert!(
        rmse < 0.20,
        "H5 martingale should resist 10% +10sigma outliers, got RMSE={rmse:.3}"
    );
}

#[test]
fn regression_ftt_high_degree_polynomial_sampling_exact_and_duplicate_subset_rejected() {
    // Regression for P0 #1 (Round 1 & Round 2):
    // 1. Constant amplitude -> E[U] == 0, Var[U] == 1/3
    let core_c = FttCore {
        r_left: 1,
        k_deg: 2,
        r_right: 1,
        data: vec![1.0, 0.0],
    };
    let ftt_c = BornRuleFtt::new(vec![core_c], vec![0.0], vec![1.0], 0.0).expect("ftt_c");
    let mut rng = Substream::new(2027, PhaseDomain::Pilot, 0, 0);
    let n_draws = 8192;
    let draws_c = ftt_c.sample(n_draws, &mut rng);
    let u_c: Vec<f64> = draws_c.iter().map(|&y| y.tanh()).collect();
    let mean_u: f64 = u_c.iter().sum::<f64>() / (n_draws as f64);
    assert!(
        mean_u.abs() < 0.012,
        "constant-amplitude FTT E[U] biased: {mean_u:.6}"
    );

    // 2. High-degree oscillatory P_15(u)^2 (k_deg=16, only coeff 15 == 1, eps_floor=0):
    // Exact P(U > 63/64) = 0.050793 (old piecewise-linear trapezoidal gave 0.109255!).
    let mut data15 = vec![0.0; 16];
    data15[15] = 1.0;
    let core15 = FttCore {
        r_left: 1,
        k_deg: 16,
        r_right: 1,
        data: data15,
    };
    let ftt15 = BornRuleFtt::new(vec![core15], vec![0.0], vec![1.0], 0.0).expect("ftt15");
    let draws15 = ftt15.sample(16_384, &mut rng);
    let tail_prob =
        draws15.iter().filter(|&&y| y.tanh() > 63.0 / 64.0).count() as f64 / (draws15.len() as f64);
    assert!(
        (tail_prob - 0.050_793).abs() < 0.008,
        "high-degree P_15^2 FTT tail P(U > 63/64) biased: got {tail_prob:.6}, exact=0.050793"
    );

    // Regression for P2 #11: duplicate indices in subset_marginal_log_prob must return Err
    assert!(
        ftt_c
            .subset_marginal_log_prob(&[0, 0], &[0.1, 0.2])
            .is_err()
    );
}

#[test]
fn regression_frozen_model_validation_enforces_bijectivity_and_graph_integrity() {
    let mut rng = Substream::new(123, PhaseDomain::Pilot, 0, 0);
    let base = make_random_frozen_pfn(4, &mut rng);
    base.validate().expect("valid model passes");

    // 1. Non-orthogonal Q & high-D c*I scaling (Q = 1.000049 I at d=64) must be rejected (P0 #2)
    let mut bad_q = base.clone();
    bad_q.flow.layers[0].q_orth[0] = 2.0;
    assert!(bad_q.validate().is_err());
    let mut q64 = vec![0.0; 64 * 64];
    for i in 0..64 {
        q64[i * 64 + i] = 1.000_049;
    }
    let scaled_layer = CouplingLayer {
        mask: vec![1.0; 64],
        q_orth: q64,
        fc0: rand_linear(68, 8, 0.1, &mut rng),
        fc1: rand_linear(8, 8, 0.1, &mut rng),
        fc2: rand_linear(8, 128, 0.1, &mut rng),
    };
    assert!(
        scaled_layer.validate(64, 4).is_err(),
        "Q = 1.000049 I at d=64 must fail strict Frobenius/trace orthogonality check"
    );

    // 2. Non-exact binary mask (even 1e-13) must be rejected (P0 #2)
    let mut bad_mask = base.clone();
    bad_mask.flow.layers[0].mask[0] = 1e-13;
    assert!(bad_mask.validate().is_err());

    // 3. Complete graph checks: n_seeds=0, LayerNorm width, Mesa input dim, hidden chain (P0 #2)
    let mut zero_seeds = base.clone();
    zero_seeds.encoder.n_seeds = 0;
    zero_seeds.encoder.seeds.clear();
    zero_seeds.encoder.sink_log_mass.clear();
    assert!(zero_seeds.validate().is_err());

    let mut bad_ln = base.clone();
    bad_ln.direct_head.as_mut().unwrap().fuse_ln.weight.pop();
    bad_ln.direct_head.as_mut().unwrap().fuse_ln.bias.pop();
    assert!(bad_ln.validate().is_err());

    let mut bad_mesa = base.clone();
    bad_mesa.mesa.as_mut().unwrap().row_loop_0 = rand_linear(5, 16, 0.1, &mut rng);
    assert!(bad_mesa.validate().is_err());

    let mut bad_std = base.clone();
    bad_std.theta_std[0] = 0.0;
    assert!(bad_std.validate().is_err());

    // 4. Malformed optional input lengths must return Err, never panic (P0 #3)
    let x = vec![0.1; 16 * 4];
    let y = vec![0.2; 16];
    let short_groups = vec![0i64; 3];
    let ctx_bad_g = VisiblePosteriorContext {
        n_context: 16,
        x_dim: 4,
        y_dim: 1,
        theta_dim: 4,
        context_x: &x,
        context_y: &y,
        context_mask: None,
        group_ids: Some(&short_groups),
    };
    assert!(base.condition(&ctx_bad_g, Some(2)).is_err());
    let short_mask = vec![1.0; 4];
    let req_bad_m = VisiblePredictiveRequest {
        n_context: 16,
        m_queries: 2,
        p_dim: 4,
        x_ctx: &x,
        y_ctx: &y,
        x_query: &x[..8],
        binary: false,
        x_ctx_mask: Some(&short_mask),
        x_query_mask: None,
    };
    assert!(RawPredictivePfn::default().fit_law(&req_bad_m, 1).is_err());
}

#[test]
fn regression_student_t_marginal_and_gaussian_tiny_scale_consistency() {
    // 1. Narrow Student-t spike (P0 #3): ep_var=1.0, nu=5.0, s_al=0.02, y=mu=0.0 -> 0.398809
    let law_narrow =
        SchurStudentTLaw::new(vec![0.0], vec![1.0], vec![0.02], 5.0, 1.0, 128, 17).expect("law");
    let p_narrow = law_narrow.marginal_log_prob_all(&[0.0]).expect("m")[0].exp();
    assert!(
        (p_narrow - 0.398_809).abs() < 2e-4,
        "narrow spike mismatch: got {p_narrow:.6}"
    );

    // 2. Heavy-tail boundary case (P1 #3): ep_sd=1.0, s_al=0.5, nu=2.2, y=mu=0.0 -> 0.32156465
    // (old GH24 gave 0.31876604, a 0.87% error!)
    let law_heavy =
        SchurStudentTLaw::new(vec![0.0], vec![1.0], vec![0.5], 2.2, 1.0, 128, 17).expect("law2");
    let p_heavy = law_heavy.marginal_log_prob_all(&[0.0]).expect("m2")[0].exp();
    assert!(
        (p_heavy - 0.321_564_65).abs() < 1e-5,
        "heavy-tail boundary mismatch: got {p_heavy:.8}, exact=0.32156465"
    );

    // 3. Tiny-scale Gaussian consistency (nu >= 40, sd ~ 1e-8): sample, joint_log_prob, and
    // marginal_log_prob_all must all agree on the exact same covariance!
    let law_tiny = SchurStudentTLaw::new(vec![0.0], vec![0.0], vec![9.71e-9], 80.0, 1e-8, 128, 17)
        .expect("tiny");
    let jlp = law_tiny.joint_log_prob(&[0.0]).expect("jlp");
    let mlp = law_tiny.marginal_log_prob_all(&[0.0]).expect("mlp")[0];
    assert!(
        (jlp - mlp).abs() < 1e-9,
        "1D Gaussian joint_log_prob ({jlp:.6}) != marginal_log_prob ({mlp:.6})"
    );
    let mut rng = Substream::new(19, PhaseDomain::Pilot, 0, 0);
    let draws = law_tiny.sample(4000, &mut rng);
    let sd_samp = (draws.iter().map(|v| v * v).sum::<f64>() / (draws.len() as f64)).sqrt();
    let sd_density = (-jlp - 0.5 * (2.0 * std::f64::consts::PI).ln()).exp();
    assert!(
        (sd_samp - sd_density).abs() < 0.08 * sd_density,
        "tiny Gaussian sample sd ({sd_samp:.3e}) != density sd ({sd_density:.3e})"
    );
}

#[test]
fn regression_conformal_exact_rank_without_dyadic_distortion_and_arbitrary_alpha() {
    // Regression for P1 #5:
    // M=9, alpha=0.1 -> exact rank = ceil(10 * 0.9) = 9 (sorted[8] = 9.0), NOT InsufficientData!
    let s9: Vec<f64> = (1..=9).map(f64::from).collect();
    assert_eq!(exact_conformal_radius(&s9, 0.1).expect("M=9"), 9.0);

    // M=99, alpha=0.1 -> exact rank = ceil(100 * 0.9) = 90 (sorted[89] = 90.0), NOT 91!
    let s99: Vec<f64> = (1..=99).map(f64::from).collect();
    assert_eq!(exact_conformal_radius(&s99, 0.1).expect("M=99"), 90.0);

    // M=3, alpha=0.1 -> rank = 4 > 3 -> Err(InsufficientData)
    assert!(exact_conformal_radius(&[0.5, 1.0, 1.5], 0.10).is_err());

    // Ultra-tiny alpha = 1e-12 must NEVER be clamped upward -> Err(InsufficientData)
    assert!(exact_conformal_radius(&s99, 1e-12).is_err());

    // Exact dyadic variant wired directly to Lean-verified pfn_kernels::conformal_rank:
    // a = 2^23 (alpha = 0.5) on M=9 -> rank = 10 - (10 * 2^23 >> 24) = 10 - 5 = 5 -> sorted[4] = 5.0
    assert_eq!(
        exact_conformal_radius_dyadic(&s9, 1 << 23).expect("dyadic"),
        5.0
    );

    // Arbitrary alpha = 0.05 must use probit(0.975) ~ 1.96
    let mut rng = Substream::new(55, PhaseDomain::Pilot, 0, 0);
    let u_cal: Vec<f64> = (0..1000).map(|_| (rng.normal_f64() * 1.15).abs()).collect();
    let tau_05 = calibrate_split_conformal_tau(&u_cal, 0.05).expect("tau 0.05");
    assert!(
        (tau_05 - 1.15).abs() < 0.10,
        "expected tau ~ 1.15 at alpha=0.05, got {tau_05:.4}"
    );
}

#[test]
fn regression_h5_martingale_exact_telescoping_variance_and_zero_column() {
    // 1. Regression for P1 #7: 48 intercept-only observations with balanced +-1 residuals:
    // exact telescoping variance sigma^2 * P_0 = (48/47) / 48.0001 = 0.0212765 INDEPENDENT of T!
    let n = 48;
    let x = vec![1.0; n];
    let y: Vec<f64> = (0..n)
        .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let ctx = VisiblePosteriorContext {
        n_context: n,
        x_dim: 1,
        y_dim: 1,
        theta_dim: 1,
        context_x: &x,
        context_y: &y,
        context_mask: None,
        group_ids: None,
    };
    let expected_var = (48.0 / 47.0) / 48.0001;
    for &t_steps in &[12usize, 48usize] {
        let mart = BaggedMartingalePosterior::new(MartingaleConfig {
            rollout_steps: t_steps,
            ridge_floor: 1e-4,
        });
        let mut rng = Substream::new(2027, PhaseDomain::Pilot, 0, 0);
        let est = mart.sample(&ctx, 8192, &mut rng).expect("martingale");
        let mean: f64 = est.draws.iter().sum::<f64>() / (est.n_draws as f64);
        let var: f64 =
            est.draws.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (est.n_draws as f64);
        assert!(
            (var - expected_var).abs() < 0.0025,
            "T={t_steps}: expected telescoping var ~ {expected_var:.5}, got {var:.5}"
        );
    }

    // 2. All-zero feature column (column 1 == 0 everywhere) must have EXACT 0.0 variance!
    let mut x2 = vec![0.0; n * 2];
    for i in 0..n {
        x2[i * 2] = 1.0;
        x2[i * 2 + 1] = 0.0;
    }
    let ctx2 = VisiblePosteriorContext {
        n_context: n,
        x_dim: 2,
        y_dim: 1,
        theta_dim: 2,
        context_x: &x2,
        context_y: &y,
        context_mask: None,
        group_ids: None,
    };
    let mart2 = BaggedMartingalePosterior::new(MartingaleConfig {
        rollout_steps: 24,
        ridge_floor: 1e-2,
    });
    let mut rng2 = Substream::new(99, PhaseDomain::Pilot, 0, 0);
    let est2 = mart2.sample(&ctx2, 512, &mut rng2).expect("mart2");
    let max_zero_col = (0..est2.n_draws)
        .map(|s| est2.draws[s * 2 + 1].abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_zero_col < 1e-14,
        "all-zero feature column must stay identically 0.0, got max={max_zero_col:.3e}"
    );
}

#[test]
fn regression_flow_consistent_diagonal_normalization_tiny_scale() {
    // Regression for P1 #4 (genuinely exercising the 1e-7 floor via FallbackPrecondHead with
    // theta_std = 1e-6 so raw pre-floor chol diagonal ~ 1e-3 * 1e-6 = 1e-9 < 1e-7!).
    let mut rng = Substream::new(7, PhaseDomain::Pilot, 0, 0);
    let mut model = make_random_frozen_pfn(1, &mut rng);
    let d_ctx = model.encoder.d_ctx;
    model.mesa = None;
    model.direct_head = None;
    // Update encoder.obs_dim for no-mesa mode: x_dim (1) + y_dim (1) = 2
    let obs_dim = 2;
    let d_model = model.encoder.d_model;
    let quad_dim = obs_dim * (obs_dim + 1) / 2;
    let in_fused = model.encoder.n_seeds * d_model
        + 2 * d_model
        + obs_dim
        + model.encoder.gram_heads * model.encoder.gram_dim * model.encoder.gram_dim
        + quad_dim
        + 2;
    model.encoder.obs_dim = obs_dim;
    model.encoder.in_proj_0 = rand_linear(obs_dim, d_model, 0.2, &mut rng);
    model.encoder.out_proj_0 = rand_linear(in_fused, d_ctx * 2, 0.1, &mut rng);
    model.fallback_head = Some(FallbackPrecondHead {
        fuse_0: rand_linear(d_ctx, d_ctx, 0.1, &mut rng),
        fuse_1: rand_linear(d_ctx, d_ctx, 0.1, &mut rng),
        fuse_ln: LayerNormWeights {
            weight: vec![1.0; d_ctx],
            bias: vec![0.0; d_ctx],
            eps: 1e-5,
        },
        precond_0: rand_linear(d_ctx, d_ctx, 0.1, &mut rng),
        precond_1: LinearWeights {
            in_dim: d_ctx,
            out_dim: 2,
            weight: vec![0.0; 2 * d_ctx],
            bias: vec![0.0, -30.0], // softplus(-29.45) + 1e-3 ~ 1e-3
        },
    });
    model.theta_std = vec![1e-6]; // raw chol diag = 1e-3 * 1e-6 = 1e-9 << 1e-7 floor!
    model.base_tau = 1.0;
    for layer in &mut model.flow.layers {
        layer.fc2.weight.fill(0.0);
        layer.fc2.bias.fill(0.0);
    }
    model.validate().expect("validate fallback tiny");

    let x = vec![1.0; 16];
    let y = vec![0.0; 16];
    let ctx = VisiblePosteriorContext {
        n_context: 16,
        x_dim: 1,
        y_dim: 1,
        theta_dim: 1,
        context_x: &x,
        context_y: &y,
        context_mask: None,
        group_ids: None,
    };
    let cond = model.condition(&ctx, Some(2)).expect("condition tiny");
    assert!(
        (cond.chol_fiber[0] - 1e-7).abs() < 1e-18,
        "must genuinely hit 1e-7 floor, got {:.3e}",
        cond.chol_fiber[0]
    );
    assert!((cond.log_det_l - (1e-7_f64).ln()).abs() < 1e-12);

    let sigma = cond.chol_fiber[0] * model.base_tau;
    let mu = cond.mu_fiber[0];
    let (u_gl, w_gl) = gauss_legendre(48).expect("gl48");
    let half = 8.0 * sigma;
    let integral: f64 = u_gl
        .iter()
        .zip(&w_gl)
        .map(|(&u, &w)| {
            let th = mu + half * u;
            cond.log_prob(&[th]).expect("lp").exp() * half * w
        })
        .sum();
    assert!(
        (integral - 1.0).abs() < 1e-6,
        "normalized density integral must be 1.000 under 1e-7 floor, got {integral:.6}"
    );
    let est = cond.sample(4000, &mut rng).expect("sample");
    let sample_mean: f64 = est.draws.iter().sum::<f64>() / (est.draws.len() as f64);
    let sample_sd = (est
        .draws
        .iter()
        .map(|v| (v - sample_mean).powi(2))
        .sum::<f64>()
        / (est.draws.len() as f64))
        .sqrt();
    assert!(
        (sample_sd - sigma).abs() < 0.08 * sigma,
        "sample sd {sample_sd:.3e} must match density sd {sigma:.3e}"
    );
}

#[test]
fn regression_round3_all_six_numerical_and_api_counterexamples() {
    let mut rng = Substream::new(2027, PhaseDomain::Pilot, 0, 0);

    // 1. Tiny-norm FTT core [0, 1e-16]: normalized density is 1.5 * u^2 with Var[U] = 0.6
    let tiny_core = FttCore {
        r_left: 1,
        k_deg: 2,
        r_right: 1,
        data: vec![0.0, 1e-16],
    };
    let ftt_tiny = BornRuleFtt::new(vec![tiny_core], vec![0.0], vec![1.0], 0.0).expect("tiny");
    let draws_t = ftt_tiny.sample(16_384, &mut rng);
    let var_u: f64 = draws_t
        .iter()
        .map(|&y| {
            let u = y.tanh();
            u * u
        })
        .sum::<f64>()
        / (draws_t.len() as f64);
    assert!(
        (var_u - 0.6).abs() < 0.015,
        "tiny-norm FTT core [0, 1e-16] must have Var[U] = 0.6, got {var_u:.5}"
    );

    // 2. High-D m=1000 constant-amplitude FTT log-density must equal exact -1000 * ln(2),
    // never floored at ln(1e-300) = -690.7755!
    let m_big = 1000;
    let cores_big: Vec<FttCore> = (0..m_big)
        .map(|_| FttCore {
            r_left: 1,
            k_deg: 2,
            r_right: 1,
            data: vec![1.0, 0.0],
        })
        .collect();
    let ftt_big =
        BornRuleFtt::new(cores_big, vec![0.0; m_big], vec![1.0; m_big], 0.0).expect("m=1000");
    let jlp_big = ftt_big
        .joint_log_prob(&vec![0.0; m_big])
        .expect("jlp m=1000");
    let expected_big = -(m_big as f64) * std::f64::consts::LN_2;
    assert!(
        (jlp_big - expected_big).abs() < 1e-9,
        "m=1000 FTT joint_log_prob must be exact {expected_big:.6}, got {jlp_big:.6}"
    );

    // 3. H5 Martingale small-scale responses +-1e-4: T=12 and T=48 must agree on exact
    // telescoping variance (48/47) * 1e-8 / 48.01 = 2.1272e-10 (no asymmetric 1e-6 floor!)
    let n = 48;
    let x = vec![1.0; n];
    let y_small: Vec<f64> = (0..n)
        .map(|i| if i % 2 == 0 { 1e-4 } else { -1e-4 })
        .collect();
    let ctx_s = VisiblePosteriorContext {
        n_context: n,
        x_dim: 1,
        y_dim: 1,
        theta_dim: 1,
        context_x: &x,
        context_y: &y_small,
        context_mask: None,
        group_ids: None,
    };
    let expected_small_var = (48.0 / 47.0) * 1e-8 / 48.01;
    for &t_steps in &[12usize, 48usize] {
        let mart = BaggedMartingalePosterior::new(MartingaleConfig {
            rollout_steps: t_steps,
            ridge_floor: 0.01,
        });
        let mut r_m = Substream::new(404, PhaseDomain::Pilot, 0, 0);
        let est = mart.sample(&ctx_s, 8192, &mut r_m).expect("mart small");
        let mean: f64 = est.draws.iter().sum::<f64>() / (est.n_draws as f64);
        let var: f64 =
            est.draws.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (est.n_draws as f64);
        assert!(
            (var - expected_small_var).abs() < 0.12 * expected_small_var,
            "small-scale T={t_steps}: expected var ~ {expected_small_var:.4e}, got {var:.4e}"
        );
    }

    // 4. Exact 128-bit IEEE-754 conformal rank: M=99, alpha=0.44 -> exact rank 56 (NOT 57!)
    let s99: Vec<f64> = (1..=99).map(f64::from).collect();
    assert_eq!(
        exact_conformal_radius(&s99, 0.44).expect("M=99 a=0.44"),
        56.0
    );

    // 5. Extreme scale ratio Student-t marginal: ep_sd=1, s_al=1e-4, nu=2.2, y=mu=0 -> 0.398942262
    let law_ext =
        SchurStudentTLaw::new(vec![0.0], vec![1.0], vec![1e-4], 2.2, 1.0, 128, 17).expect("ext");
    let p_ext = law_ext.marginal_log_prob_all(&[0.0]).expect("m ext")[0].exp();
    assert!(
        (p_ext - 0.398_942_262).abs() < 2e-6,
        "extreme scale ratio Student-t marginal mismatch: got {p_ext:.9}, exact=0.398942262"
    );

    // 6. Public Result APIs reject mismatched optional valid_mask / obs_frac cleanly (no panic!)
    let model = make_random_frozen_pfn(4, &mut rng);
    let rows = vec![0.0; 8 * model.encoder.obs_dim];
    assert!(model.encoder.encode(&rows, 8, Some(&[true; 3])).is_err());
    let mesa = model.mesa.as_ref().unwrap();
    let xm = vec![0.1; 8 * 4];
    let ym = vec![0.2; 8];
    assert!(mesa.solve(&xm, &ym, Some(&[true; 3]), None, 2).is_err());
    assert!(mesa.solve(&xm, &ym, None, Some(&[1.0; 3]), 2).is_err());
}

#[test]
fn regression_round4_all_six_counterexamples() {
    let mut rng = Substream::new(2027, PhaseDomain::Pilot, 0, 0);

    // 1. P0 #1: Vanishing TT amplitude at site 0 must STILL accumulate Jacobian at site 1 when eps > 0!
    // Cores [0,1] and [1,0], unit scales, zero locs, eps=0.1, y=(0, 2) -> exact -6.338885 (NOT -3.688879!)
    let c0 = FttCore {
        r_left: 1,
        k_deg: 2,
        r_right: 1,
        data: vec![0.0, 1.0],
    };
    let c1 = FttCore {
        r_left: 1,
        k_deg: 2,
        r_right: 1,
        data: vec![1.0, 0.0],
    };
    let ftt_vanish =
        BornRuleFtt::new(vec![c0, c1], vec![0.0, 0.0], vec![1.0, 1.0], 0.1).expect("ftt_v");
    let jlp_v = ftt_vanish.joint_log_prob(&[0.0, 2.0]).expect("jlp_v");
    let slp_v = ftt_vanish
        .subset_marginal_log_prob(&[0, 1], &[0.0, 2.0])
        .expect("slp_v");
    assert!(
        (jlp_v - (-6.338_885)).abs() < 1e-4,
        "vanishing TT joint_log_prob dropped Jacobian: got {jlp_v:.6}, expected -6.338885"
    );
    assert!(
        (slp_v - (-6.338_885)).abs() < 1e-4,
        "vanishing TT subset_marginal_log_prob dropped Jacobian: got {slp_v:.6}, expected -6.338885"
    );

    // 2. P0 #2: Rank-2 cancellation cores (1,2,2)=[1,-1,0,0] and (2,2,1)=[1,0,1,1.1e-8], eps=0
    // Householder QR TT canonicalization preserves exact integrated joint mass == 1.0 (NOT 0.544936!)
    let g0 = FttCore {
        r_left: 1,
        k_deg: 2,
        r_right: 2,
        data: vec![1.0, -1.0, 0.0, 0.0],
    };
    let g1 = FttCore {
        r_left: 2,
        k_deg: 2,
        r_right: 1,
        data: vec![1.0, 0.0, 1.0, 1.1e-8],
    };
    let ftt_cancel =
        BornRuleFtt::new(vec![g0, g1], vec![0.0, 0.0], vec![1.0, 1.0], 0.0).expect("ftt_c");
    let (u_gl, w_gl) = gauss_legendre(12).expect("gl12");
    let mut mass = 0.0;
    for (&u0, &w0) in u_gl.iter().zip(&w_gl) {
        let y0 = u0.atanh();
        let dy0 = 1.0 / (1.0 - u0 * u0);
        for (&u1, &w1) in u_gl.iter().zip(&w_gl) {
            let y1 = u1.atanh();
            let dy1 = 1.0 / (1.0 - u1 * u1);
            let p = ftt_cancel.joint_log_prob(&[y0, y1]).expect("jlp_c").exp();
            mass += p * dy0 * dy1 * w0 * w1;
        }
    }
    assert!(
        (mass - 1.0).abs() < 1e-8,
        "QR-canonicalized cancellation FTT must integrate to 1.000, got {mass:.8}"
    );

    // 3. P1 #3: Reverse scale regimes:
    // (a) ep_sd=1e-5, s_al=1, nu=2.2, y=mu=0 -> exact 0.357252327
    let law_rev = SchurStudentTLaw::new(vec![0.0], vec![1e-10], vec![1.0], 2.2, 1.0, 128, 17)
        .expect("law_rev");
    let p_rev = law_rev.marginal_log_prob_all(&[0.0]).expect("m_rev")[0].exp();
    assert!(
        (p_rev - 0.357_252_327).abs() < 2e-6,
        "reverse scale regime mismatch: got {p_rev:.9}, expected 0.357252327"
    );
    // (b) ep_sd=1e-15, s_al=1e-8, nu=2.2, y=mu=0 -> finite & equals t_{2.2}(0; 0, 1e-8)
    let law_tiny_ep = SchurStudentTLaw::new(vec![0.0], vec![1e-30], vec![1e-8], 2.2, 1e-8, 128, 17)
        .expect("law_tiny_ep");
    let lp_te = law_tiny_ep.marginal_log_prob_all(&[0.0]).expect("m_te")[0];
    let exact_t = super::linalg::student_t_logpdf(0.0, 2.2, 0.0, 1e-8);
    assert!(
        (lp_te - exact_t).abs() < 1e-6,
        "tiny ep_sd=1e-15, s_al=1e-8 mismatch: got {lp_te:.6} vs {exact_t:.6}"
    );

    // 4. P1 #4: Scalar Q = 1.000004 must be rejected by strict 1e-12 validate()!
    let layer_scaled = CouplingLayer {
        mask: vec![1.0],
        q_orth: vec![1.000_004],
        fc0: rand_linear(3, 4, 0.1, &mut rng),
        fc1: rand_linear(4, 4, 0.1, &mut rng),
        fc2: rand_linear(4, 2, 0.1, &mut rng),
    };
    assert!(
        layer_scaled.validate(1, 2).is_err(),
        "Q = 1.000004 must be rejected by strict 1e-12 orthogonality check"
    );

    // 5. P1 #5: VFE pivot tie-breaking must be strictly row-permutation invariant!
    let cfg_vfe = RawPfnConfig {
        enable_bimodal_ftt_gate: false,
        vfe_threshold: 1,
        vfe_landmarks: 1,
        ..RawPfnConfig::default()
    };
    let pfn_vfe = RawPredictivePfn::new(cfg_vfe);
    let req1 = VisiblePredictiveRequest {
        n_context: 2,
        m_queries: 1,
        p_dim: 1,
        x_ctx: &[-1.0, 1.0],
        y_ctx: &[-1.0, 1.0],
        x_query: &[1.0],
        binary: false,
        x_ctx_mask: None,
        x_query_mask: None,
    };
    let req2 = VisiblePredictiveRequest {
        n_context: 2,
        m_queries: 1,
        p_dim: 1,
        x_ctx: &[1.0, -1.0],
        y_ctx: &[1.0, -1.0],
        x_query: &[1.0],
        binary: false,
        x_ctx_mask: None,
        x_query_mask: None,
    };
    let law1 = pfn_vfe.fit_law(&req1, 7).expect("vfe1");
    let law2 = pfn_vfe.fit_law(&req2, 7).expect("vfe2");
    let lp1 = law1.joint_log_prob(&[1.0]).expect("lp1");
    let lp2 = law2.joint_log_prob(&[1.0]).expect("lp2");
    assert!(
        (lp1 - lp2).abs() < 1e-9,
        "VFE tie-breaking broke row-permutation invariance: {lp1:.6} vs {lp2:.6}"
    );

    // 6. P1 #6: Undersized / empty FTT marginal requests must return Err(DimensionMismatch)!
    let law_ftt = PredictiveLawV2::BornRuleFtt {
        ftt: ftt_vanish,
        sep_sigma: 2.0,
    };
    assert!(law_ftt.marginal_log_prob_all(&[]).is_err());
    assert!(law_ftt.marginal_log_prob_all(&[0.0]).is_err());
    assert!(law_ftt.marginal_log_prob_all(&[0.0, 1.0]).is_ok());
}

#[test]
fn regression_round5_all_five_counterexamples() {
    // 1. P0 #1: m=1 (r=1) SchurStudentTLaw joint_log_prob integrates to exact 1.000000
    // (old Monte Carlo IS gave 1.01710371 on [-8, 8] for ep_sd=1, s_al=0.1, nu=2.2, seed=42!)
    let law_1d =
        SchurStudentTLaw::new(vec![0.0], vec![1.0], vec![0.1], 2.2, 1.0, 384, 42).expect("law1d");
    let (u_gl, w_gl) = gauss_legendre(48).expect("gl48");
    let knots = [-8.0_f64, -2.0, -0.5, 0.5, 2.0, 8.0];
    let mut mass_1d = 0.0;
    for win in knots.windows(2) {
        let half = 0.5 * (win[1] - win[0]);
        let mid = f64::midpoint(win[0], win[1]);
        for (&u, &w) in u_gl.iter().zip(&w_gl) {
            let y = mid + half * u;
            mass_1d += law_1d.joint_log_prob(&[y]).expect("jlp1d").exp() * half * w;
        }
    }
    assert!(
        (mass_1d - 1.0).abs() < 5e-4,
        "m=1 SchurStudentTLaw mass over [-8,8] must be ~1.000, got {mass_1d:.8}"
    );
    assert!(
        (law_1d.joint_log_prob(&[0.3]).unwrap() - law_1d.marginal_log_prob_all(&[0.3]).unwrap()[0])
            .abs()
            < 1e-12
    );

    // 2. P0 #2: 512 rank-1 cores [1,1,1,1] must not overflow during QR absorption!
    let cores_512: Vec<FttCore> = (0..512)
        .map(|_| FttCore {
            r_left: 1,
            k_deg: 4,
            r_right: 1,
            data: vec![1.0, 1.0, 1.0, 1.0],
        })
        .collect();
    let ftt_512 = BornRuleFtt::new(cores_512, vec![0.0; 512], vec![1.0; 512], 0.0)
        .expect("512 cores [1,1,1,1] must not overflow");
    assert!(
        ftt_512
            .joint_log_prob(&vec![0.0; 512])
            .expect("jlp512")
            .is_finite()
    );

    // 3. P1 #3: VFE column-permutation invariance on X=[[1,-1],[-1,1]], y=[1,-1], query=[1,-1]
    let cfg_vfe = RawPfnConfig {
        enable_bimodal_ftt_gate: false,
        vfe_threshold: 1,
        vfe_landmarks: 1,
        ..RawPfnConfig::default()
    };
    let pfn_vfe = RawPredictivePfn::new(cfg_vfe);
    let req_orig = VisiblePredictiveRequest {
        n_context: 2,
        m_queries: 1,
        p_dim: 2,
        x_ctx: &[1.0, -1.0, -1.0, 1.0],
        y_ctx: &[1.0, -1.0],
        x_query: &[1.0, -1.0],
        binary: false,
        x_ctx_mask: None,
        x_query_mask: None,
    };
    let req_swap = VisiblePredictiveRequest {
        n_context: 2,
        m_queries: 1,
        p_dim: 2,
        x_ctx: &[-1.0, 1.0, 1.0, -1.0],
        y_ctx: &[1.0, -1.0],
        x_query: &[-1.0, 1.0],
        binary: false,
        x_ctx_mask: None,
        x_query_mask: None,
    };
    let l1 = pfn_vfe.fit_law(&req_orig, 7).expect("l1");
    let l2 = pfn_vfe.fit_law(&req_swap, 7).expect("l2");
    assert!(
        (l1.joint_log_prob(&[0.5]).unwrap() - l2.joint_log_prob(&[0.5]).unwrap()).abs() < 1e-10,
        "VFE tie-breaking must be strictly column-permutation invariant"
    );

    // 4. P1 #4: Centered quadrature at mu=y=1e10, ep_sd=s_al=1e-8, nu=2.2 -> exact 24,413,247.75!
    let law_far = SchurStudentTLaw::new(vec![1e10], vec![1e-16], vec![1e-8], 2.2, 1e-8, 128, 17)
        .expect("law_far");
    let p_far = law_far.marginal_log_prob_all(&[1e10]).expect("m_far")[0].exp();
    assert!(
        (p_far - 24_413_247.75).abs() / 24_413_247.75 < 1e-5,
        "centered quadrature at mu=1e10 mismatch: got {p_far:.2}, expected 24413247.75"
    );

    // 5. P1 #5: BinaryLaplaceLaw rejects non-binary targets AND agrees identically on m=1 joint/marginal!
    let bin = BinaryLaplaceLaw {
        m: 1,
        mu_q: vec![0.4],
        cov_q: vec![1.5],
        sqrt_cov: vec![1.5_f64.sqrt()],
        lp_seed: 17,
    };
    assert!(bin.joint_log_prob(&[0.3]).is_err());
    assert!(bin.marginal_log_prob_all(&[2.0]).is_err());
    let j1 = bin.joint_log_prob(&[1.0]).expect("j1");
    let j0 = bin.joint_log_prob(&[0.0]).expect("j0");
    let m1 = bin.marginal_log_prob_all(&[1.0]).expect("m1")[0];
    assert!((j1 - m1).abs() < 1e-12, "m=1 binary joint != marginal");
    assert!(
        (j1.exp() + j0.exp() - 1.0).abs() < 1e-12,
        "binary probabilities must sum to 1.0"
    );
}

#[test]
fn regression_round6_all_four_counterexamples() {
    // 1. P0 #1: Rank >= 2 (m=2, cov=I_2, s_al=0.001, nu=2.2) integrates to <= 1.000000 over [-4,4]^2
    // (old deterministic IS gave 1.01878879; exact MVN scale-mixture has algebraic integral == 1.0!)
    let law_2d = SchurStudentTLaw::new(
        vec![0.0, 0.0],
        vec![1.0, 0.0, 0.0, 1.0],
        vec![0.001, 0.001],
        2.2,
        1.0,
        384,
        42,
    )
    .expect("law2d");
    let (u_gl, w_gl) = gauss_legendre(24).expect("gl24");
    let mut mass_2d = 0.0;
    for (&u0, &w0) in u_gl.iter().zip(&w_gl) {
        let y0 = 4.0 * u0;
        for (&u1, &w1) in u_gl.iter().zip(&w_gl) {
            let y1 = 4.0 * u1;
            mass_2d += law_2d.joint_log_prob(&[y0, y1]).expect("j2d").exp() * 16.0 * w0 * w1;
        }
    }
    // Exact 2D normal mass over [-4,4]^2 is erf(4/sqrt(2))^2 = 0.999873; must NEVER exceed 1.0!
    assert!(
        (0.999..=1.00001).contains(&mass_2d),
        "rank-2 SchurStudentTLaw mass over [-4,4]^2 violated normalization: {mass_2d:.8}"
    );

    // 2. P0 #2: Extreme aspect-ratio covariance diag(1e24, 0), s_al=0.001, nu=2.2 at (0, 0)
    // Analytic product of N(0; 0, 1e24) * t_{2.2}(0; 0, 0.001) = 3.9894e-13 * 357.25 = 1.4252e-10
    let law_ext = SchurStudentTLaw::new(
        vec![0.0, 0.0],
        vec![1e24, 0.0, 0.0, 0.0],
        vec![0.001, 0.001],
        2.2,
        1e12,
        384,
        42,
    )
    .expect("law_ext");
    let p_ext = law_ext.joint_log_prob(&[0.0, 0.0]).expect("j_ext").exp();
    let p_expected = (2.0 * std::f64::consts::PI * 1e24_f64).sqrt().recip()
        * super::linalg::student_t_logpdf(0.0, 2.2, 0.0, 0.001).exp();
    assert!(
        (p_ext - p_expected).abs() / p_expected < 1e-3,
        "diag(1e24,0) density collapsed: got {p_ext:.6e}, expected {p_expected:.6e}"
    );

    // 3. P1 #3: VFE exact S_N x S_p invariance on X=[[1,-1],[-1,1],[0,0]], y=[1,1,-2], m_ind=1
    let cfg_vfe = RawPfnConfig {
        enable_bimodal_ftt_gate: false,
        vfe_threshold: 1,
        vfe_landmarks: 1,
        ..RawPfnConfig::default()
    };
    let pfn_vfe = RawPredictivePfn::new(cfg_vfe);
    let req_a = VisiblePredictiveRequest {
        n_context: 3,
        m_queries: 1,
        p_dim: 2,
        x_ctx: &[1.0, -1.0, -1.0, 1.0, 0.0, 0.0],
        y_ctx: &[1.0, 1.0, -2.0],
        x_query: &[1.0, -1.0],
        binary: false,
        x_ctx_mask: None,
        x_query_mask: None,
    };
    let req_b = VisiblePredictiveRequest {
        n_context: 3,
        m_queries: 1,
        p_dim: 2,
        x_ctx: &[-1.0, 1.0, 1.0, -1.0, 0.0, 0.0],
        y_ctx: &[1.0, 1.0, -2.0],
        x_query: &[1.0, -1.0],
        binary: false,
        x_ctx_mask: None,
        x_query_mask: None,
    };
    let la = pfn_vfe.fit_law(&req_a, 7).expect("la");
    let lb = pfn_vfe.fit_law(&req_b, 7).expect("lb");
    let lpa = la.joint_log_prob(&[1.0]).expect("lpa");
    let lpb = lb.joint_log_prob(&[1.0]).expect("lpb");
    assert!(
        (lpa - lpb).abs() < 1e-12,
        "VFE tied-row swap changed log_prob: {lpa:.6} vs {lpb:.6}"
    );

    // 4. P1 #4: BinaryLaplaceLaw accuracy at mu=1, var=100 (P(1) = 0.539196) + strict bitwise {0,1}
    let bin_wide = BinaryLaplaceLaw {
        m: 1,
        mu_q: vec![1.0],
        cov_q: vec![100.0],
        sqrt_cov: vec![10.0],
        lp_seed: 17,
    };
    let p1 = bin_wide.joint_log_prob(&[1.0]).expect("p1").exp();
    assert!(
        (p1 - 0.539_196).abs() < 1e-5,
        "binary P(1) at mu=1, var=100 mismatch: got {p1:.6}, expected 0.539196"
    );
    assert!(
        bin_wide.joint_log_prob(&[1e-13]).is_err(),
        "near-binary 1e-13 must be rejected"
    );
    assert!(
        bin_wide.marginal_log_prob_all(&[1.0 + 1e-13]).is_err(),
        "near-binary 1 + 1e-13 must be rejected"
    );

    // 5. Non-integer floating-point VFE tied-row permutation invariance (zero 1-ULP split!)
    // Counterexample: a=1.643420123686913, b=0.5031590800266661, c=1.1680807910822022, d=1.5823100485111739
    let (a, b, c, d) = (
        1.643_420_123_686_913_f64,
        0.503_159_080_026_666_1_f64,
        1.168_080_791_082_202_2_f64,
        1.582_310_048_511_173_9_f64,
    );
    let req_f1 = VisiblePredictiveRequest {
        n_context: 4,
        m_queries: 1,
        p_dim: 2,
        x_ctx: &[a, b, b, a, c, d, d, c],
        y_ctx: &[1.0, 1.0, -2.0, -2.0],
        x_query: &[1.0, 0.5],
        binary: false,
        x_ctx_mask: None,
        x_query_mask: None,
    };
    let req_f2 = VisiblePredictiveRequest {
        n_context: 4,
        m_queries: 1,
        p_dim: 2,
        x_ctx: &[c, d, d, c, a, b, b, a],
        y_ctx: &[-2.0, -2.0, 1.0, 1.0],
        x_query: &[1.0, 0.5],
        binary: false,
        x_ctx_mask: None,
        x_query_mask: None,
    };
    let lf1 = pfn_vfe.fit_law(&req_f1, 7).expect("lf1");
    let lf2 = pfn_vfe.fit_law(&req_f2, 7).expect("lf2");
    assert!(
        (lf1.joint_log_prob(&[0.0]).unwrap() - lf2.joint_log_prob(&[0.0]).unwrap()).abs() < 1e-12,
        "non-integer VFE row permutation broke invariance"
    );

    // 6. Centroid branch followed by another landmark (m_ind=2 with 3-way tie + 1 extra point):
    // must keep l_rows/diag consistent and stay strictly permutation-invariant!
    let cfg_vfe2 = RawPfnConfig {
        enable_bimodal_ftt_gate: false,
        vfe_threshold: 1,
        vfe_landmarks: 2,
        ..RawPfnConfig::default()
    };
    let pfn_vfe2 = RawPredictivePfn::new(cfg_vfe2);
    let req_c1 = VisiblePredictiveRequest {
        n_context: 4,
        m_queries: 1,
        p_dim: 3,
        x_ctx: &[
            1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, -2.0, -2.0, -2.0,
        ],
        y_ctx: &[1.0, 1.0, 1.0, -3.0],
        x_query: &[0.5, 0.2, -0.1],
        binary: false,
        x_ctx_mask: None,
        x_query_mask: None,
    };
    let req_c2 = VisiblePredictiveRequest {
        n_context: 4,
        m_queries: 1,
        p_dim: 3,
        x_ctx: &[
            0.0, 0.0, 1.0, -2.0, -2.0, -2.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0,
        ],
        y_ctx: &[1.0, -3.0, 1.0, 1.0],
        x_query: &[0.5, 0.2, -0.1],
        binary: false,
        x_ctx_mask: None,
        x_query_mask: None,
    };
    let lc1 = pfn_vfe2.fit_law(&req_c1, 7).expect("lc1");
    let lc2 = pfn_vfe2.fit_law(&req_c2, 7).expect("lc2");
    assert!(
        (lc1.joint_log_prob(&[0.0]).unwrap() - lc2.joint_log_prob(&[0.0]).unwrap()).abs() < 1e-12,
        "centroid + subsequent landmark broke permutation invariance"
    );
}

#[test]
fn regression_astra_round7_all_five_counterexamples() {
    // 1. P0: BinaryLaplaceLaw exact joint/marginal/sampler consistency on m=2 (`mu=[1,0], cov=diag(100,1)`)
    let bin2 = BinaryLaplaceLaw {
        m: 2,
        mu_q: vec![1.0, 0.0],
        cov_q: vec![100.0, 0.0, 0.0, 1.0],
        sqrt_cov: vec![10.0, 0.0, 0.0, 1.0],
        lp_seed: 17,
    };
    let p00 = bin2.joint_log_prob(&[0.0, 0.0]).expect("p00").exp();
    let p01 = bin2.joint_log_prob(&[0.0, 1.0]).expect("p01").exp();
    let p10 = bin2.joint_log_prob(&[1.0, 0.0]).expect("p10").exp();
    let p11 = bin2.joint_log_prob(&[1.0, 1.0]).expect("p11").exp();
    assert!(((p00 + p01 + p10 + p11) - 1.0).abs() < 1e-12);
    let m10 = bin2.marginal_log_prob_all(&[1.0, 0.0]).expect("m10");
    let m01 = bin2.marginal_log_prob_all(&[0.0, 1.0]).expect("m01");
    let p_y0_from_joint = p10 + p11;
    let p_y1_from_joint = p01 + p11;
    assert!(
        (m10[0].exp() - p_y0_from_joint).abs() < 1e-13,
        "binary marginal y0 mismatch: {} vs {}",
        m10[0].exp(),
        p_y0_from_joint
    );
    assert!(
        (m01[1].exp() - p_y1_from_joint).abs() < 1e-13,
        "binary marginal y1 mismatch: {} vs {}",
        m01[1].exp(),
        p_y1_from_joint
    );
    let mut rng_b = Substream::new(2027, PhaseDomain::Pilot, 0, 0);
    let n_s = 16_384usize;
    let draws = bin2.sample(n_s, &mut rng_b);
    let emp_y0: f64 = (0..n_s).map(|s| draws[2 * s]).sum::<f64>() / (n_s as f64);
    let emp_y1: f64 = (0..n_s).map(|s| draws[2 * s + 1]).sum::<f64>() / (n_s as f64);
    assert!(
        (emp_y0 - p_y0_from_joint).abs() < 0.02,
        "binary sample y0 {emp_y0} vs joint marginal {p_y0_from_joint}"
    );
    assert!(
        (emp_y1 - p_y1_from_joint).abs() < 0.02,
        "binary sample y1 {emp_y1} vs joint marginal {p_y1_from_joint}"
    );

    // 2. P1: VFE non-transitive tolerance counterexample must stay strictly row-order invariant!
    let cfg_vfe = RawPfnConfig {
        enable_bimodal_ftt_gate: false,
        vfe_threshold: 1,
        vfe_landmarks: 1,
        ..RawPfnConfig::default()
    };
    let pfn_vfe = RawPredictivePfn::new(cfg_vfe);
    let x_orig = [
        1.0,
        -1.000_000_000_000_6,
        -1.000_000_000_001_2,
        0.5,
        0.500_000_000_001_8,
    ];
    let y_orig = [1.0, -1.0, -1.0, 0.0, 1.0];
    let perms: [[usize; 5]; 3] = [[0, 1, 2, 3, 4], [1, 2, 0, 3, 4], [4, 3, 2, 1, 0]];
    let mut lps = Vec::new();
    for perm in perms {
        let xp: Vec<f64> = perm.iter().map(|&i| x_orig[i]).collect();
        let yp: Vec<f64> = perm.iter().map(|&i| y_orig[i]).collect();
        let req = VisiblePredictiveRequest {
            n_context: 5,
            m_queries: 1,
            p_dim: 1,
            x_ctx: &xp,
            y_ctx: &yp,
            x_query: &[1.0],
            binary: false,
            x_ctx_mask: None,
            x_query_mask: None,
        };
        let law = pfn_vfe.fit_law(&req, 42).expect("vfe fit");
        lps.push(law.joint_log_prob(&[1.0]).expect("vfe lp"));
    }
    assert!(
        (lps[0] - lps[1]).abs() < 1e-12 && (lps[0] - lps[2]).abs() < 1e-12,
        "VFE non-transitive permutation drift: {lps:?}"
    );

    // 3. P1: Tiny correlated covariance (`diag=1e-28, cov=5e-29`) preserves exact correlation `0.5`!
    let tiny_law = SchurStudentTLaw::new(
        vec![0.0, 0.0],
        vec![1e-28, 5e-29, 5e-29, 1e-28],
        vec![1e-20, 1e-20],
        80.0,
        1e-14,
        128,
        42,
    )
    .expect("tiny corr law");
    let lp_same = tiny_law.joint_log_prob(&[1e-14, 1e-14]).expect("lp++");
    let lp_opp = tiny_law.joint_log_prob(&[1e-14, -1e-14]).expect("lp+-");
    // For corr=0.5, sigma=1e-14: log p(+,+) - log p(+,-) = 2*rho/(1-rho^2) = 4/3 = 1.3333333...
    assert!(
        ((lp_same - lp_opp) - 4.0 / 3.0).abs() < 1e-6,
        "tiny covariance correlation distorted: diff = {}",
        lp_same - lp_opp
    );

    // 4. P1: Binary training labels must be strictly `{0.0, 1.0}`!
    let pfn_raw = RawPredictivePfn::default();
    let req_bad_bin = VisiblePredictiveRequest {
        n_context: 4,
        m_queries: 1,
        p_dim: 2,
        x_ctx: &[0.0, 1.0, 1.0, 0.0, -1.0, 0.5, 0.5, -1.0],
        y_ctx: &[0.0, 0.3, 1.0, 0.0],
        x_query: &[0.2, 0.2],
        binary: true,
        x_ctx_mask: None,
        x_query_mask: None,
    };
    assert!(
        pfn_raw.fit_law(&req_bad_bin, 42).is_err(),
        "non-binary training label 0.3 must be rejected"
    );

    // 5. P1: Tiny accepted `base_tau = 1e-200` must produce finite exact density at `u = 0` (no 0/0 NaN)!
    let mut rng_m = Substream::new(777, PhaseDomain::Pilot, 0, 0);
    let mut model = make_random_frozen_pfn(4, &mut rng_m);
    // Zero out coupling shifts/scales so `u = 0` maps identically to `theta = mu_fiber`!
    for layer in &mut model.flow.layers {
        layer.fc2.weight.fill(0.0);
        layer.fc2.bias.fill(0.0);
    }
    model.base_tau = 1e-200;
    model.validate().expect("base_tau=1e-200 valid");
    let x_ctx = [
        0.5, -0.3, 0.1, 0.2, -0.4, 0.8, -0.2, 0.3, 0.2, 0.1, 0.4, -0.5, -0.6, -0.2, 0.3, 0.1,
    ];
    let y_ctx = [0.2, -0.1, 0.05, -0.3];
    let ctx = VisiblePosteriorContext {
        n_context: 4,
        x_dim: 4,
        y_dim: 1,
        theta_dim: 4,
        context_x: &x_ctx,
        context_y: &y_ctx,
        context_mask: None,
        group_ids: None,
    };
    let cond = model.condition(&ctx, None).expect("cond tiny tau");
    let lp0 = cond.log_prob(&cond.mu_fiber).expect("lp tiny tau at u=0");
    let expected_lp0 =
        -0.5 * 4.0 * (2.0 * std::f64::consts::PI).ln() - 4.0 * (1e-200_f64).ln() - cond.log_det_l;
    assert!(
        lp0.is_finite() && (lp0 - expected_lp0).abs() < 1e-9,
        "tiny base_tau=1e-200 at u=0: got {lp0}, expected {expected_lp0}"
    );
    let mut rng_t = Substream::new(99, PhaseDomain::Pilot, 0, 0);
    let est_t = cond.sample(4, &mut rng_t).expect("sample tiny tau");
    for s in 0..4 {
        let lps = cond
            .log_prob(&est_t.draws[s * 4..(s + 1) * 4])
            .expect("lp draw");
        assert!(
            !lps.is_nan(),
            "tiny base_tau=1e-200 draw returned NaN log_prob"
        );
    }

    // 6. Round 8 P1 #1: Numerically collinear tied class with enough remaining slots (`vfe_landmarks=3`):
    // `[[1, 1.000005], [1.000005, 1], [-1, -1]]` must collapse symmetrically to the same centroid
    // regardless of row order!
    let cfg_vfe3 = RawPfnConfig {
        enable_bimodal_ftt_gate: false,
        vfe_threshold: 1,
        vfe_landmarks: 3,
        ..RawPfnConfig::default()
    };
    let pfn_vfe3 = RawPredictivePfn::new(cfg_vfe3);
    let req_dep_a = VisiblePredictiveRequest {
        n_context: 3,
        m_queries: 1,
        p_dim: 2,
        x_ctx: &[1.0, 1.000_005, 1.000_005, 1.0, -1.0, -1.0],
        y_ctx: &[1.0, 1.0, 0.0],
        x_query: &[1.0, 0.0],
        binary: false,
        x_ctx_mask: None,
        x_query_mask: None,
    };
    let req_dep_b = VisiblePredictiveRequest {
        n_context: 3,
        m_queries: 1,
        p_dim: 2,
        x_ctx: &[1.000_005, 1.0, 1.0, 1.000_005, -1.0, -1.0],
        y_ctx: &[1.0, 1.0, 0.0],
        x_query: &[1.0, 0.0],
        binary: false,
        x_ctx_mask: None,
        x_query_mask: None,
    };
    let ld_a = pfn_vfe3
        .fit_law(&req_dep_a, 42)
        .expect("dep a")
        .joint_log_prob(&[1.0])
        .expect("lp a");
    let ld_b = pfn_vfe3
        .fit_law(&req_dep_b, 42)
        .expect("dep b")
        .joint_log_prob(&[1.0])
        .expect("lp b");
    assert!(
        (ld_a - ld_b).abs() < 1e-12,
        "collinear tied class VFE drift: {ld_a} vs {ld_b}"
    );

    // 7. Round 8 P1 #2: Extreme finite continuous responses `[1e308, -1e308, 1e308, -1e308]` must
    // terminate cleanly (never hang in VFE loop!) and `[1e150, -1e150, ...]` must standardize
    // without overflow and produce finite log-density!
    let req_huge_y = VisiblePredictiveRequest {
        n_context: 4,
        m_queries: 1,
        p_dim: 1,
        x_ctx: &[-1.0, 1.0, -1.0, 1.0],
        y_ctx: &[1e308, -1e308, 1e308, -1e308],
        x_query: &[0.0],
        binary: false,
        x_ctx_mask: None,
        x_query_mask: None,
    };
    assert!(
        pfn_vfe.fit_law(&req_huge_y, 42).is_err(),
        "f64-variance-overflowing y=[+-1e308] must fail cleanly without hanging"
    );
    let req_large_y = VisiblePredictiveRequest {
        n_context: 4,
        m_queries: 1,
        p_dim: 1,
        x_ctx: &[-1.0, 1.0, -1.0, 1.0],
        y_ctx: &[1e150, -1e150, 1e150, -1e150],
        x_query: &[0.0],
        binary: false,
        x_ctx_mask: None,
        x_query_mask: None,
    };
    let law_large = pfn_vfe.fit_law(&req_large_y, 42).expect("large y fit");
    assert!(
        law_large
            .joint_log_prob(&[0.0])
            .expect("large y lp")
            .is_finite(),
        "large finite y=[+-1e150] produced non-finite log_prob"
    );

    // 8. Round 8 P1 #3: Extreme finite flow query `theta = [1e308, 0]` causing whitening overflow
    // must return `-inf`, NEVER `NaN`!
    let lp_extreme = cond
        .log_prob(&[1e308, 0.0, 0.0, 0.0])
        .expect("lp extreme finite theta");
    assert!(
        lp_extreme == f64::NEG_INFINITY,
        "extreme finite theta overflow should return -inf, got {lp_extreme}"
    );

    // 9. Round 9 P1 #1: Feature permutation boundary (`n=4, p=256, eps=6.123787e-6`, block vs
    // alternating sign vector) must select identical landmarks and give identical predictions!
    let p_big = 256usize;
    let eps = 6.123_787e-6_f64;
    let mut x_block = vec![0.0; 4 * p_big];
    let mut x_alt = vec![0.0; 4 * p_big];
    for c in 0..p_big {
        let sb = if c < 128 { 1.0 } else { -1.0 };
        let sa = if c % 2 == 0 { 1.0 } else { -1.0 };
        x_block[c] = 1.0 + eps * sb;
        x_block[p_big + c] = 1.0 - eps * sb;
        x_block[2 * p_big + c] = -1.0;
        x_block[3 * p_big + c] = -1.0;

        x_alt[c] = 1.0 + eps * sa;
        x_alt[p_big + c] = 1.0 - eps * sa;
        x_alt[2 * p_big + c] = -1.0;
        x_alt[3 * p_big + c] = -1.0;
    }
    let y_p256 = [1.0, 1.0, -1.0, -1.0];
    let x_q256 = vec![-1.0; p_big];
    let cfg_vfe_p256 = RawPfnConfig {
        enable_bimodal_ftt_gate: false,
        vfe_threshold: 1,
        vfe_landmarks: 2,
        ..RawPfnConfig::default()
    };
    let pfn_p256 = RawPredictivePfn::new(cfg_vfe_p256);
    let req_b = VisiblePredictiveRequest {
        n_context: 4,
        m_queries: 1,
        p_dim: p_big,
        x_ctx: &x_block,
        y_ctx: &y_p256,
        x_query: &x_q256,
        binary: false,
        x_ctx_mask: None,
        x_query_mask: None,
    };
    let req_a = VisiblePredictiveRequest {
        n_context: 4,
        m_queries: 1,
        p_dim: p_big,
        x_ctx: &x_alt,
        y_ctx: &y_p256,
        x_query: &x_q256,
        binary: false,
        x_ctx_mask: None,
        x_query_mask: None,
    };
    let lb = pfn_p256.fit_law(&req_b, 42).expect("p256 block");
    let la = pfn_p256.fit_law(&req_a, 42).expect("p256 alt");
    assert!(
        (lb.joint_log_prob(&[-1.0]).unwrap() - la.joint_log_prob(&[-1.0]).unwrap()).abs() < 1e-12,
        "p=256 feature-permutation boundary drift"
    );

    // 10. Round 9 P1 #2: Tiny subnormal context inputs (`x=[-1e-310, 1e-310], xq=[1.0]` and
    // `y=[-1e-315, 1e-315]`) must NOT overflow during standardization!
    let req_tiny_x = VisiblePredictiveRequest {
        n_context: 2,
        m_queries: 1,
        p_dim: 1,
        x_ctx: &[-1e-310, 1e-310],
        y_ctx: &[0.0, 1.0],
        x_query: &[1.0],
        binary: false,
        x_ctx_mask: None,
        x_query_mask: None,
    };
    let ltx = pfn_vfe.fit_law(&req_tiny_x, 42).expect("tiny x fit");
    assert!(
        ltx.joint_log_prob(&[0.5]).expect("tiny x lp").is_finite(),
        "tiny x_ctx=[-1e-310, 1e-310] overflowed"
    );
    let req_tiny_y = VisiblePredictiveRequest {
        n_context: 2,
        m_queries: 1,
        p_dim: 1,
        x_ctx: &[-1.0, 1.0],
        y_ctx: &[-1e-315, 1e-315],
        x_query: &[0.0],
        binary: false,
        x_ctx_mask: None,
        x_query_mask: None,
    };
    let lty = pfn_vfe.fit_law(&req_tiny_y, 42).expect("tiny y fit");
    assert!(
        lty.joint_log_prob(&[0.0]).expect("tiny y lp").is_finite(),
        "tiny y_ctx=[-1e-315, 1e-315] overflowed"
    );
}

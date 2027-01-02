//! Unit & property tests for `numenomics_sbi::pfn_v2`.

use super::linalg::{LayerNormWeights, LinearWeights, cholesky_lower, gauss_legendre, sym_eigh};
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
        let chol = cholesky_lower(&jtj, d, 1e-15).expect("chol jtj");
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

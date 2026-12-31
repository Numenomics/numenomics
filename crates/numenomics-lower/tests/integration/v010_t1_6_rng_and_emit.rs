//! Empirical moment/KS parity tests, `audit_plan` checks, and end-to-end `emit` / `predict`
//! verification for all v0.10.0 T1.6 distribution families.

#![allow(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::many_single_char_names
)]

use numenomics_lower::{
    NumFit, PredictData, PredictKind, PriorPredictive, SampleConfig, attach_emits, audit_plan,
    predict_by_observable, sample_posterior,
};
use numenomics_passes::{BoundData, CompileOptions, ReducedPosterior, compile_plan};
use numenomics_ref::DataEnv;
use numenomics_syntax::{ModuleRegistry, compile_source};

#[test]
fn t1_6_rng_empirical_moments_and_ks_parity() {
    let src = r"
model t1_6_prior[D](
    mu_v: real[D],
    Sigma: real[D, D],
    L_mat: real[D, D],
    y_zip: int,
    y_zinb: int,
    y_hp: int,
    y_hp_tiny: int,
    y_hnb: int,
    y_hnb_tiny: int
) {
    x_bp: unit ~ beta_proportion(0.35, 10.0)
    x_log ~ logistic(1.25, 0.8)
    x_gum ~ gumbel(-0.5, 1.4)
    x_par: lower(2.0) ~ pareto(2.0, 4.0)
    x_mvt: real[D] ~ mv_student_t(6.0, mu_v, Sigma)
    x_mvtc: real[D] ~ mv_student_t_chol(6.0, mu_v, L_mat)
    observe y_zip ~ zero_inflated_poisson(0.3, 2.5)
    observe y_zinb ~ zero_inflated_neg_binomial(0.25, 4.0, 2.0)
    observe y_hp ~ hurdle_poisson(0.35, 2.0)
    observe y_hp_tiny ~ hurdle_poisson(0.35, 1e-6)
    observe y_hnb ~ hurdle_neg_binomial(0.3, 3.5, 2.0)
    observe y_hnb_tiny ~ hurdle_neg_binomial(0.3, 1e-4, 2.0)
}
";
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some("t1_6_prior")).expect("compile");
    let l = vec![1.5, 0.0, 0.4, 1.2];
    let sigma = vec![
        l[0] * l[0],
        l[0] * l[2],
        l[2] * l[0],
        l[2] * l[2] + l[3] * l[3],
    ];
    let data = DataEnv::new()
        .with_dim("D", 2)
        .with_reals("mu_v", vec![0.5, -1.0])
        .with_reals("Sigma", sigma.clone())
        .with_reals("L_mat", l.clone())
        .with_ints("y_zip", vec![1])
        .with_ints("y_zinb", vec![1])
        .with_ints("y_hp", vec![1])
        .with_ints("y_hp_tiny", vec![1])
        .with_ints("y_hnb", vec![1])
        .with_ints("y_hnb_tiny", vec![1]);

    // Also run `audit_plan` on this joint model to verify compiled vs ref + FD gradient parity!
    let bound = BoundData::new()
        .with_dim("D", 2)
        .with_reals("mu_v", vec![0.5, -1.0])
        .with_reals("Sigma", sigma.clone())
        .with_reals("L_mat", l)
        .with_ints("y_zip", vec![1])
        .with_ints("y_zinb", vec![1])
        .with_ints("y_hp", vec![1])
        .with_ints("y_hp_tiny", vec![1])
        .with_ints("y_hnb", vec![1])
        .with_ints("y_hnb_tiny", vec![1]);
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    let report = audit_plan(&plan, &bound).expect("audit_plan");
    assert!(
        report.passed && report.max_diff < 1e-10,
        "audit_plan failed: {report:?}"
    );

    let n = 4_000usize;
    let mut bp = Vec::with_capacity(n);
    let mut log_d = Vec::with_capacity(n);
    let mut gum_d = Vec::with_capacity(n);
    let mut par_d = Vec::with_capacity(n);
    let mut mvt_col0 = Vec::with_capacity(n);
    let mut mvt_col1 = Vec::with_capacity(n);
    let mut chol_col0 = Vec::with_capacity(n);
    let mut chol_col1 = Vec::with_capacity(n);
    let mut zip = Vec::with_capacity(n);
    let mut zinb = Vec::with_capacity(n);
    let mut hp = Vec::with_capacity(n);
    let mut hp_tiny = Vec::with_capacity(n);
    let mut hnb = Vec::with_capacity(n);
    let mut hnb_tiny = Vec::with_capacity(n);

    for i in 0..n {
        let draw = PriorPredictive
            .sample(&model, &data, 2_026_106 + i as u64)
            .unwrap_or_else(|e| panic!("prior draw {i} failed: {e}"));
        bp.push(draw.params.reals["x_bp"][0]);
        log_d.push(draw.params.reals["x_log"][0]);
        gum_d.push(draw.params.reals["x_gum"][0]);
        par_d.push(draw.params.reals["x_par"][0]);
        mvt_col0.push(draw.params.reals["x_mvt"][0]);
        mvt_col1.push(draw.params.reals["x_mvt"][1]);
        chol_col0.push(draw.params.reals["x_mvtc"][0]);
        chol_col1.push(draw.params.reals["x_mvtc"][1]);
        zip.push(draw.y_sim["y_zip"][0]);
        zinb.push(draw.y_sim["y_zinb"][0]);
        hp.push(draw.y_sim["y_hp"][0]);
        hp_tiny.push(draw.y_sim["y_hp_tiny"][0]);
        hnb.push(draw.y_sim["y_hnb"][0]);
        hnb_tiny.push(draw.y_sim["y_hnb_tiny"][0]);
    }

    let mean_var = |xs: &[f64]| -> (f64, f64) {
        let m = xs.iter().sum::<f64>() / xs.len() as f64;
        let v = xs.iter().map(|&x| (x - m) * (x - m)).sum::<f64>() / (xs.len() - 1) as f64;
        (m, v)
    };

    // 1. BetaProportion(0.35, 10.0): mean = 0.35, var = 0.35*0.65 / 11.0.
    assert!(bp.iter().all(|&x| x > 0.0 && x < 1.0));
    let (m, v) = mean_var(&bp);
    assert!((m - 0.35).abs() < 0.015, "bp mean={m}");
    assert!((v - 0.35 * 0.65 / 11.0).abs() < 0.005, "bp var={v}");

    // 2. Logistic(1.25, 0.8): mean = 1.25, var = (pi^2 / 3) * 0.8^2, KS against exact sigmoid CDF.
    let (m, v) = mean_var(&log_d);
    let exp_v = std::f64::consts::PI * std::f64::consts::PI / 3.0 * 0.64;
    assert!((m - 1.25).abs() < 0.08, "logistic mean={m}");
    assert!((v - exp_v).abs() < 0.25, "logistic var={v} vs {exp_v}");
    log_d.sort_by(f64::total_cmp);
    let ks_log = log_d
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            let cdf = 1.0 / (1.0 + (-(x - 1.25) / 0.8).exp());
            let emp = (i as f64 + 0.5) / n as f64;
            (cdf - emp).abs()
        })
        .fold(0.0_f64, f64::max);
    assert!(ks_log < 0.03, "logistic KS={ks_log}");

    // 3. Gumbel(-0.5, 1.4): mean = -0.5 + gamma*1.4, var = (pi^2 / 6) * 1.4^2, KS against exp(-exp(-z)).
    let (m, v) = mean_var(&gum_d);
    let exp_m = -0.5 + std::f64::consts::EULER_GAMMA * 1.4;
    let exp_v = std::f64::consts::PI * std::f64::consts::PI / 6.0 * 1.96;
    assert!((m - exp_m).abs() < 0.1, "gumbel mean={m} vs {exp_m}");
    assert!((v - exp_v).abs() < 0.35, "gumbel var={v} vs {exp_v}");
    gum_d.sort_by(f64::total_cmp);
    let ks_gum = gum_d
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            let cdf = (-(-((x + 0.5) / 1.4)).exp()).exp();
            let emp = (i as f64 + 0.5) / n as f64;
            (cdf - emp).abs()
        })
        .fold(0.0_f64, f64::max);
    assert!(ks_gum < 0.03, "gumbel KS={ks_gum}");

    // 4. Pareto(2.0, 4.0): support [2, +inf), mean = 4*2/3 = 8/3, KS against 1 - (2/x)^4.
    assert!(par_d.iter().all(|&x| x >= 2.0));
    let (m, _) = mean_var(&par_d);
    assert!((m - 8.0 / 3.0).abs() < 0.08, "pareto mean={m}");
    par_d.sort_by(f64::total_cmp);
    let ks_par = par_d
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            let cdf = 1.0 - (2.0 / x).powf(4.0);
            let emp = (i as f64 + 0.5) / n as f64;
            (cdf - emp).abs()
        })
        .fold(0.0_f64, f64::max);
    assert!(ks_par < 0.03, "pareto KS={ks_par}");

    // 5. MvStudentT & MvStudentTChol (nu=6): mean = [0.5, -1.0], cov = (6/4) * Sigma.
    for (label, xs0, xs1) in [
        ("x_mvt", &mvt_col0, &mvt_col1),
        ("x_mvtc", &chol_col0, &chol_col1),
    ] {
        let (m0, v0) = mean_var(xs0);
        let (m1, v1) = mean_var(xs1);
        let cov01 = xs0
            .iter()
            .zip(xs1)
            .map(|(&a, &b)| (a - m0) * (b - m1))
            .sum::<f64>()
            / (n - 1) as f64;
        assert!((m0 - 0.5).abs() < 0.12, "{label} m0={m0}");
        assert!((m1 + 1.0).abs() < 0.12, "{label} m1={m1}");
        assert!((v0 - 1.5 * sigma[0]).abs() < 0.45, "{label} v0={v0}");
        assert!((v1 - 1.5 * sigma[3]).abs() < 0.45, "{label} v1={v1}");
        assert!(
            (cov01 - 1.5 * sigma[1]).abs() < 0.3,
            "{label} cov01={cov01}"
        );
    }

    // 6. Zero-inflated & Hurdle discrete RNGs: mean & exact zero-rate checks (including tiny rates!).
    let zip_p0 = zip.iter().filter(|&&x| x == 0.0).count() as f64 / n as f64;
    let exp_zip_p0 = 0.3 + 0.7 * (-2.5_f64).exp();
    assert!((zip_p0 - exp_zip_p0).abs() < 0.03, "zip p0={zip_p0}");
    assert!((mean_var(&zip).0 - 0.7 * 2.5).abs() < 0.1, "zip mean");

    let zinb_p0 = zinb.iter().filter(|&&x| x == 0.0).count() as f64 / n as f64;
    let exp_zinb_p0 = 0.25 + 0.75 * (2.0_f64 / 6.0).powi(2);
    assert!((zinb_p0 - exp_zinb_p0).abs() < 0.03, "zinb p0={zinb_p0}");
    assert!((mean_var(&zinb).0 - 0.75 * 4.0).abs() < 0.2, "zinb mean");

    let hp_p0 = hp.iter().filter(|&&x| x == 0.0).count() as f64 / n as f64;
    let exp_hp_mean = 0.65 * 2.0 / (1.0 - (-2.0_f64).exp());
    assert!((hp_p0 - 0.35).abs() < 0.03, "hp p0={hp_p0}");
    assert!(
        (mean_var(&hp).0 - exp_hp_mean).abs() < 0.1,
        "hp mean={} vs {exp_hp_mean}",
        mean_var(&hp).0
    );

    // Tiny-rate hurdle_poisson(0.35, 1e-6): positive draws should be >= 1 without looping!
    let hp_tiny_p0 = hp_tiny.iter().filter(|&&x| x == 0.0).count() as f64 / n as f64;
    assert!((hp_tiny_p0 - 0.35).abs() < 0.03, "hp_tiny p0={hp_tiny_p0}");
    assert!(hp_tiny.iter().all(|&x| x == 0.0 || x >= 1.0));

    let hnb_p0 = hnb.iter().filter(|&&x| x == 0.0).count() as f64 / n as f64;
    let p0_nb = (2.0_f64 / 5.5).powi(2);
    let exp_hnb_mean = 0.7 * 3.5 / (1.0 - p0_nb);
    assert!((hnb_p0 - 0.3).abs() < 0.03, "hnb p0={hnb_p0}");
    assert!(
        (mean_var(&hnb).0 - exp_hnb_mean).abs() < 0.25,
        "hnb mean={} vs {exp_hnb_mean}",
        mean_var(&hnb).0
    );

    let hnb_tiny_p0 = hnb_tiny.iter().filter(|&&x| x == 0.0).count() as f64 / n as f64;
    assert!(
        (hnb_tiny_p0 - 0.3).abs() < 0.03,
        "hnb_tiny p0={hnb_tiny_p0}"
    );
    assert!(hnb_tiny.iter().all(|&x| x == 0.0 || x >= 1.0));
}

#[test]
fn t1_6_emit_and_predict_end_to_end() {
    let src = r"
model hurdle_ppc[N, D](y: int[N], mu_v: real[D], L_mat: real[D, D]) {
    theta: unit ~ beta(2.0, 2.0)
    lam: positive ~ gamma(2.0, 1.0)
    plate i in N {
        observe y[i] ~ hurdle_poisson(theta, lam)
    }
    emit y_rep = hurdle_poisson_rng(theta, lam)
    emit zip_rep = zero_inflated_poisson_rng(theta, lam)
    emit zinb_rep = zero_inflated_neg_binomial_rng(theta, lam, 2.0)
    emit hnb_rep = hurdle_neg_binomial_rng(theta, lam, 2.0)
    emit l_rep = logistic_rng(0.0, 1.0)
    emit g_rep = gumbel_rng(0.0, 1.0)
    emit bp_rep = beta_proportion_rng(theta, 10.0)
    emit mvt_rep = mv_student_t_chol_rng(5.0, mu_v, L_mat)
}
";
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some("hurdle_ppc")).expect("compile");
    let data = BoundData::new()
        .with_dim("N", 6)
        .with_dim("D", 2)
        .with_ints("y", vec![0, 0, 1, 2, 3, 1])
        .with_reals("mu_v", vec![0.0, 1.0])
        .with_reals("L_mat", vec![1.0, 0.0, 0.3, 0.9]);
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    let post = ReducedPosterior::bind(plan, &data).expect("bind");
    let cfg = SampleConfig {
        n_chains: 1,
        n_warmup: 40,
        n_draws: 30,
        seed: 716,
    };
    let mut out = sample_posterior(&post, &cfg, "hurdle_ppc").expect("sample");
    let warns = attach_emits(&model, &data, &cfg, &mut out).expect("attach_emits");
    assert!(warns.is_empty(), "unexpected emit warnings: {warns:?}");
    let fit = NumFit::from_sample_result(
        "hurdle_ppc",
        model.content_hash().to_string(),
        src,
        data.dim_sizes.clone(),
        "test",
        0,
        &cfg,
        &out,
    )
    .expect("NumFit");
    let mut newdata = PredictData::default();
    newdata.dims.insert("N".to_owned(), 6);
    newdata.dims.insert("D".to_owned(), 2);
    newdata.reals.insert("mu_v".to_owned(), vec![0.0, 1.0]);
    newdata
        .reals
        .insert("L_mat".to_owned(), vec![1.0, 0.0, 0.3, 0.9]);
    for kind in [
        PredictKind::Predict,
        PredictKind::Epred,
        PredictKind::Linpred,
    ] {
        let preds = predict_by_observable(&fit, &newdata, kind, 999).expect("predict");
        assert_eq!(preds.len(), 1);
        assert!(preds[0].draws.iter().flatten().all(|v| v.is_finite()));
    }
}

#[test]
fn t1_6_hurdle_neg_binomial_heavy_tail_and_tiny_mean_regressions() {
    // Regression for Astra P1 #1:
    // 1. Heavy-tail moderate-p(0) regime (mu=1e6, phi=0.01 => p(0) ~= 0.8318):
    //    must NOT truncate at 100001 and must produce heavy-tail draws well past 100001.
    // 2. Tiny-mean light-tail regime (mu=1e-6, phi=1.0 => p(0) ~= 0.999999):
    //    positive draws must stay exact near 1.0 without stalling.
    // 3. Heavy-tail high-p(0) regime (mu=1e4, phi=0.005 => p(0) ~= 0.930 > 0.9, q > 0.9):
    //    exact 3-region Gamma-mixture branch must reproduce heavy tail without truncation.
    let src = r"
model hnb_reg(y_heavy: int, y_tiny: int, y_ultra: int) {
    x ~ normal(0.0, 1.0)
    observe y_heavy ~ hurdle_neg_binomial(0.05, 1000000.0, 0.01)
    observe y_tiny ~ hurdle_neg_binomial(0.2, 0.000001, 1.0)
    observe y_ultra ~ hurdle_neg_binomial(0.05, 10000.0, 0.005)
}
";
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some("hnb_reg")).expect("compile");
    let data = DataEnv::new()
        .with_ints("y_heavy", vec![1])
        .with_ints("y_tiny", vec![1])
        .with_ints("y_ultra", vec![1]);

    let n = 2_000usize;
    let mut heavy_pos = Vec::with_capacity(n);
    let mut tiny_pos = Vec::with_capacity(n);
    let mut ultra_pos = Vec::with_capacity(n);
    for i in 0..n {
        let draw = PriorPredictive
            .sample(&model, &data, 9_900_000 + i as u64)
            .unwrap_or_else(|e| panic!("draw {i} failed: {e}"));
        let h = draw.y_sim["y_heavy"][0];
        let t = draw.y_sim["y_tiny"][0];
        let u = draw.y_sim["y_ultra"][0];
        if h > 0.0 {
            heavy_pos.push(h);
        }
        if t > 0.0 {
            tiny_pos.push(t);
        }
        if u > 0.0 {
            ultra_pos.push(u);
        }
    }

    // 1. mu=1e6, phi=0.01: zero artificial spike at 100001, >20% of positive draws exceed 100001!
    let at_100001 = heavy_pos
        .iter()
        .filter(|&&v| (v - 100_001.0).abs() < 0.5)
        .count();
    let above_100001 = heavy_pos.iter().filter(|&&v| v > 100_001.0).count();
    assert!(
        at_100001 <= 2,
        "artificial truncation spike at 100001: {at_100001} / {}",
        heavy_pos.len()
    );
    assert!(
        above_100001 as f64 / heavy_pos.len() as f64 > 0.20,
        "expected >20% of positive draws above 100001, got {above_100001} / {}",
        heavy_pos.len()
    );

    // 2. mu=1e-6, phi=1.0: positive draws concentrated at 1.0.
    assert!(tiny_pos.len() > 100, "tiny_pos len={}", tiny_pos.len());
    assert!(tiny_pos.iter().all(|&v| v >= 1.0 && v.fract() == 0.0));
    let tiny_mean = tiny_pos.iter().sum::<f64>() / tiny_pos.len() as f64;
    assert!(
        (tiny_mean - 1.0).abs() < 0.02,
        "tiny hurdle NB positive mean={tiny_mean}"
    );

    // 3. mu=1e4, phi=0.005 (Branch C: p(0) > 0.9, q > 0.9): exact heavy tail above 100_001!
    let ultra_above_100k = ultra_pos.iter().filter(|&&v| v > 100_001.0).count();
    let ultra_at_100001 = ultra_pos
        .iter()
        .filter(|&&v| (v - 100_001.0).abs() < 0.5)
        .count();
    assert!(
        ultra_at_100001 <= 2,
        "ultra branch spike at 100001: {ultra_at_100001}"
    );
    assert!(
        ultra_above_100k > 50,
        "expected heavy tail draws > 100001 in Branch C, got {ultra_above_100k} / {}",
        ultra_pos.len()
    );
    // Theoretical E[Y | Y >= 1] = mu / (1 - p(0)) ~= 1e4 / (1 - exp(-0.005 * ln(1 + 2e6))) ~= 142,870.
    let ultra_mean = ultra_pos.iter().sum::<f64>() / ultra_pos.len() as f64;
    assert!(
        ultra_mean > 60_000.0 && ultra_mean < 300_000.0,
        "Branch C positive mean={ultra_mean} out of expected heavy-tail range"
    );
}

#[test]
fn t1_6_neg_binomial_huge_phi_overflow_regression() {
    // Regression for Astra R2 P1 #1:
    // At `mu = 0.5, phi = 1e308`, `phi / mu` overflows to +inf; NB2 / ZINB / Hurdle-NB RNGs
    // must succeed with finite draws matching the exact Poisson(0.5) / zero-truncated Poisson(0.5)
    // moments.
    let src = r"
model nb_huge_phi(y_nb: int, y_zinb: int, y_hnb: int) {
    x ~ normal(0.0, 1.0)
    observe y_nb ~ neg_binomial_2(0.5, 1e308)
    observe y_zinb ~ zero_inflated_neg_binomial(0.25, 0.5, 1e308)
    observe y_hnb ~ hurdle_neg_binomial(0.25, 0.5, 1e308)
}
";
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some("nb_huge_phi")).expect("compile");
    let data = DataEnv::new()
        .with_ints("y_nb", vec![0])
        .with_ints("y_zinb", vec![0])
        .with_ints("y_hnb", vec![1]);

    let n = 3_000usize;
    let mut nb_draws = Vec::with_capacity(n);
    let mut zinb_draws = Vec::with_capacity(n);
    let mut hnb_draws = Vec::with_capacity(n);
    let mut hnb_pos = Vec::with_capacity(n);
    for i in 0..n {
        let draw = PriorPredictive
            .sample(&model, &data, 30_800_000 + i as u64)
            .unwrap_or_else(|e| panic!("huge-phi draw {i} failed: {e}"));
        let nb = draw.y_sim["y_nb"][0];
        let zi = draw.y_sim["y_zinb"][0];
        let hn = draw.y_sim["y_hnb"][0];
        assert!(nb.is_finite() && nb >= 0.0 && nb.fract() == 0.0);
        assert!(zi.is_finite() && zi >= 0.0 && zi.fract() == 0.0);
        assert!(hn.is_finite() && hn >= 0.0 && hn.fract() == 0.0);
        nb_draws.push(nb);
        zinb_draws.push(zi);
        hnb_draws.push(hn);
        if hn > 0.0 {
            hnb_pos.push(hn);
        }
    }

    let mean = |xs: &[f64]| xs.iter().sum::<f64>() / xs.len() as f64;
    let var = |xs: &[f64], m: f64| {
        xs.iter().map(|&x| (x - m) * (x - m)).sum::<f64>() / (xs.len() - 1) as f64
    };

    // NB2(0.5, 1e308) == Poisson(0.5): mean = 0.5, var = 0.5, P(Y = 0) = exp(-0.5) ~= 0.6065.
    let nb_m = mean(&nb_draws);
    let nb_v = var(&nb_draws, nb_m);
    let nb_p0 = nb_draws.iter().filter(|&&x| x == 0.0).count() as f64 / n as f64;
    assert!((nb_m - 0.5).abs() < 0.04, "nb huge-phi mean={nb_m}");
    assert!((nb_v - 0.5).abs() < 0.06, "nb huge-phi var={nb_v}");
    assert!(
        (nb_p0 - (-0.5_f64).exp()).abs() < 0.03,
        "nb huge-phi p0={nb_p0}"
    );

    // ZINB(0.25, 0.5, 1e308) == ZIP(0.25, 0.5): mean = 0.75 * 0.5 = 0.375,
    // P(Y = 0) = 0.25 + 0.75 * exp(-0.5) ~= 0.7049.
    let zi_m = mean(&zinb_draws);
    let zi_p0 = zinb_draws.iter().filter(|&&x| x == 0.0).count() as f64 / n as f64;
    assert!((zi_m - 0.375).abs() < 0.04, "zinb huge-phi mean={zi_m}");
    assert!(
        (zi_p0 - (0.25 + 0.75 * (-0.5_f64).exp())).abs() < 0.03,
        "zinb huge-phi p0={zi_p0}"
    );

    // Hurdle-NB(0.25, 0.5, 1e308) == Hurdle-Poisson(0.25, 0.5):
    // P(Y = 0) = 0.25, E[Y | Y >= 1] = 0.5 / (1 - exp(-0.5)) ~= 1.2707.
    let hn_p0 = hnb_draws.iter().filter(|&&x| x == 0.0).count() as f64 / n as f64;
    let hn_pos_m = mean(&hnb_pos);
    let exp_pos_m = 0.5 / -(-0.5_f64).exp_m1();
    assert!((hn_p0 - 0.25).abs() < 0.03, "hnb huge-phi p0={hn_p0}");
    assert!(
        (hn_pos_m - exp_pos_m).abs() < 0.05,
        "hnb huge-phi pos mean={hn_pos_m} vs {exp_pos_m}"
    );

    // Astra R3 P1 regression: `mu = 1e-310, phi = 1e15` where `mu / phi` underflows to 0
    // must keep `phi * q = mu / (1 + mu / phi)` non-zero and draw exact `1` for positive branch.
    let src_underflow = r"
model hnb_subnormal_mu(y_hnb: int) {
    x ~ normal(0.0, 1.0)
    observe y_hnb ~ hurdle_neg_binomial(0.01, 1e-310, 1e15)
}
";
    let model_u = compile_source(src_underflow, &reg, Some("hnb_subnormal_mu")).expect("compile");
    let data_u = DataEnv::new().with_ints("y_hnb", vec![1]);
    let mut pos_count = 0usize;
    for i in 0..200usize {
        let draw = PriorPredictive
            .sample(&model_u, &data_u, 31_000_000 + i as u64)
            .unwrap_or_else(|e| panic!("subnormal-mu hurdle_nb draw {i} failed: {e}"));
        let y = draw.y_sim["y_hnb"][0];
        let is_one = y.to_bits() == 1.0_f64.to_bits();
        assert!(y == 0.0 || is_one, "expected 0 or 1, got {y}");
        if is_one {
            pos_count += 1;
        }
    }
    assert!(pos_count > 180, "expected ~99% ones, got {pos_count}/200");
}

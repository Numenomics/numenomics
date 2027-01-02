//! Win #32 permanent parity and adversarial bad-condition tests for:
//! - PFN `nonlinear::ar` (exact sufficient statistics + analytic Hessian vs naive FD reference)
//! - PFN `nonlinear::media` (hoisted seasonality/adstock + loss-only quadrature)
//! - `adapter::StudentTDefensiveProposal` (cached `log_norm` & `inv_scale` + 4-way unroll)
//! - `pfn::law::JointPrediction::from_table` (precomputed cell moments & validated counts)

#![allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]

use core::f64::consts::PI;
#[cfg(feature = "legacy-pfn")]
use core::f64::consts::TAU;

#[cfg(feature = "legacy-pfn")]
use faer::{Mat, Side};
#[cfg(feature = "legacy-pfn")]
use numenomics_core::rng::{PhaseDomain, Substream};
#[cfg(feature = "legacy-pfn")]
#[allow(deprecated)]
use numenomics_sbi::pfn::{
    Context, DYADIC_M, DeFinettiEpistemicPFN, FrozenPfn, Grid, JointPrediction, PfnConfig, PfnMode,
    PredictionTable, Query, ResponseKind, VisibleSpec,
};
use numenomics_sbi::{
    ExternalProposalAdapter, ProposalContext, ProposalScope, StudentTDefensiveProposal,
};

#[cfg(feature = "legacy-pfn")]
const HALF_LN_2PI: f64 = 0.918_938_533_204_672_8;

#[cfg(feature = "legacy-pfn")]
#[allow(deprecated)]
fn analytic_frozen_pfn() -> FrozenPfn {
    let mut rng = Substream::new(0x32_1000, PhaseDomain::Pilot, 0, 0);
    DeFinettiEpistemicPFN::new(
        PfnConfig {
            mode: PfnMode::Analytic,
            ..PfnConfig::default()
        },
        &mut rng,
    )
    .expect("construct analytic PFN")
    .freeze()
    .expect("freeze PFN")
}

#[cfg(feature = "legacy-pfn")]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[cfg(feature = "legacy-pfn")]
fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[cfg(feature = "legacy-pfn")]
fn softplus(x: f64) -> f64 {
    if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

#[cfg(feature = "legacy-pfn")]
fn log_sum_exp(xs: &[f64]) -> f64 {
    let m = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !m.is_finite() {
        return m;
    }
    m + xs.iter().map(|&x| (x - m).exp()).sum::<f64>().ln()
}

fn ln_gamma_ref(x: f64) -> f64 {
    libm::lgamma(x)
}

/// Independent naive O(n*d) AR(1) objective matching the original pre-Win32 formulation.
#[cfg(feature = "legacy-pfn")]
#[allow(deprecated)]
fn naive_ar_objective(c: &Context, s: &VisibleSpec, simplex: bool, z: &[f64]) -> (f64, Vec<f64>) {
    let rho_index = s.feature_dim - usize::from(simplex);
    let mut beta = z[..rho_index].to_vec();
    if simplex {
        beta.push(0.0);
        let norm = log_sum_exp(&beta[1..]);
        for b in &mut beta[1..] {
            *b = (*b - norm).exp();
        }
    }
    let rho = 0.2 + 0.65 * sigmoid(z[rho_index]);
    let sd = s.known_noise_sd.unwrap_or_else(|| z[rho_index + 1].exp());
    let var = sd * sd;
    let mut grad = vec![0.0; z.len()];
    let mut db = vec![0.0; beta.len()];
    let mut energy = 0.0;
    let mut drho = 0.0;
    let mut previous = 0.0;
    let n = c.outcomes.len() as f64;
    for (i, (x, &y)) in c.features.iter().zip(&c.outcomes).enumerate() {
        let error = y - dot(x, &beta);
        if i == 0 {
            energy = (1.0 - rho * rho) * error * error;
            drho = -rho * error * error;
            for (g, a) in db.iter_mut().zip(x) {
                *g = -(1.0 - rho * rho) * error * a;
            }
        } else {
            let v = error - rho * previous;
            energy += v * v;
            drho -= v * previous;
            for ((g, a), b) in db.iter_mut().zip(x).zip(&c.features[i - 1]) {
                *g -= v * (a - rho * b);
            }
        }
        previous = error;
    }
    let mut loss =
        n * (HALF_LN_2PI + 0.5 * var.ln()) - 0.5 * (-rho * rho).ln_1p() + 0.5 * energy / var;
    let free = if simplex { 1 } else { beta.len() };
    let prior_scale = if s.known_noise_sd.is_some() { var } else { 1.0 };
    for i in 0..free {
        let p = s.prior_precision_diag.get(i).copied().unwrap_or(1.0) / prior_scale;
        let e = beta[i] - s.prior_mean.get(i).copied().unwrap_or(0.0);
        loss += HALF_LN_2PI + 0.5 * (p * e * e - p.ln());
        grad[i] = db[i] / var + p * e;
    }
    if simplex {
        let k = (beta.len() - 1) as f64;
        loss -= ln_gamma_ref(k) + beta[1..].iter().map(|b| b.ln()).sum::<f64>();
        let avg = dot(&db[1..], &beta[1..]);
        for i in 1..rho_index {
            grad[i] = beta[i] * (db[i] - avg) / var + k * beta[i] - 1.0;
        }
    }
    let i = rho_index;
    let p = sigmoid(z[i]);
    loss += softplus(z[i]) + softplus(-z[i]);
    grad[i] = (drho / var + rho / (1.0 - rho * rho)) * 0.65 * p * (1.0 - p) + 2.0 * p - 1.0;
    if s.known_noise_sd.is_none() {
        let (a, b) = (s.nig_a0, s.nig_b0);
        loss += ln_gamma_ref(a) - a * b.ln() - 2f64.ln() + 2.0 * a * z[i + 1] + b / var;
        grad[i + 1] = n + 2.0 * a - (energy + 2.0 * b) / var;
    }
    (loss, grad)
}

#[cfg(feature = "legacy-pfn")]
fn backsolve(lower: &Mat<f64>, rhs: &[f64]) -> Vec<f64> {
    let mut out = rhs.to_vec();
    for i in (0..out.len()).rev() {
        let mut value = rhs[i];
        for j in i + 1..out.len() {
            value -= lower[(j, i)] * out[j];
        }
        out[i] = value / lower[(i, i)];
    }
    out
}

#[cfg(feature = "legacy-pfn")]
fn whiten(lower: &Mat<f64>, rhs: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; rhs.len()];
    for i in 0..rhs.len() {
        let mut value = rhs[i];
        for j in 0..i {
            value -= lower[(i, j)] * out[j];
        }
        out[i] = value / lower[(i, i)];
    }
    out
}

/// Independent reference Laplace-quadrature predictive mean & variance using FD Hessian.
#[cfg(feature = "legacy-pfn")]
#[allow(deprecated)]
fn reference_ar_predict_moments(
    c: &Context,
    s: &VisibleSpec,
    simplex: bool,
    q: &Query,
) -> (f64, f64) {
    let rho_index = s.feature_dim - usize::from(simplex);
    let mut z = vec![0.0; rho_index + 1];
    if s.known_noise_sd.is_none() {
        let ms = dot(&c.outcomes, &c.outcomes) / c.outcomes.len() as f64;
        z.push(0.5 * ms.max(1e-4).ln());
    }
    let fd_derivs = |pt: &[f64]| {
        let (loss, g) = naive_ar_objective(c, s, simplex, pt);
        let mut h = Mat::<f64>::zeros(pt.len(), pt.len());
        let mut off = pt.to_vec();
        for j in 0..pt.len() {
            let step = 1e-5 * (1.0 + pt[j].abs());
            off[j] = pt[j] + step;
            let up = naive_ar_objective(c, s, simplex, &off).1;
            off[j] = pt[j] - step;
            let down = naive_ar_objective(c, s, simplex, &off).1;
            off[j] = pt[j];
            for i in 0..pt.len() {
                h[(i, j)] = (up[i] - down[i]) / (2.0 * step);
            }
        }
        (loss, g, h)
    };
    let (mut val, mut grad, mut hess) = fd_derivs(&z);
    for _ in 0..40 {
        if dot(&grad, &grad) < 1e-18 {
            break;
        }
        let mut damping = 0.0;
        let lower = loop {
            let mut h = hess.clone();
            for i in 0..z.len() {
                h[(i, i)] += damping;
            }
            if let Ok(chol) = h.llt(Side::Lower) {
                break chol.L().to_owned();
            }
            damping = if damping == 0.0 { 1e-6 } else { damping * 10.0 };
        };
        let dir = backsolve(&lower, &whiten(&lower, &grad));
        let descent = dot(&dir, &grad);
        if descent <= 1e-14 * (1.0 + val.abs()) {
            break;
        }
        let mut rate = 1.0;
        loop {
            let next: Vec<f64> = z.iter().zip(&dir).map(|(a, b)| a - rate * b).collect();
            let trial = fd_derivs(&next);
            if trial.0.is_finite() && trial.0 <= val - 1e-4 * rate * descent {
                z = next;
                (val, grad, hess) = trial;
                break;
            }
            rate *= 0.5;
        }
    }
    let lower = hess
        .llt(Side::Lower)
        .expect("FD hessian LLT")
        .L()
        .to_owned();
    let log_det: f64 = 2.0 * (0..z.len()).map(|i| lower[(i, i)].ln()).sum::<f64>();
    let pairs = 12usize;
    let volume = z.len() as f64 * HALF_LN_2PI - 0.5 * log_det - ((2 * pairs) as f64).ln();
    let mut rng = Substream::new(0x4c41_504c, PhaseDomain::Pilot, 0, 0);
    let n_last = c.outcomes.len() - 1;
    let last_t = c.timestamps.get(n_last).copied().unwrap_or(n_last as f64);
    let lead = (q.timestamp - last_t).max(1.0);
    let mut log_w = Vec::with_capacity(2 * pairs);
    let mut means = Vec::with_capacity(2 * pairs);
    let mut vars = Vec::with_capacity(2 * pairs);
    for _ in 0..pairs {
        let xi: Vec<f64> = (0..z.len()).map(|_| rng.normal_f64()).collect();
        let delta = backsolve(&lower, &xi);
        let log_prop = -0.5 * dot(&xi, &xi) - volume;
        for sign in [-1.0, 1.0] {
            let pt: Vec<f64> = z.iter().zip(&delta).map(|(a, b)| a + sign * b).collect();
            let loss = naive_ar_objective(c, s, simplex, &pt).0;
            let mut beta = pt[..rho_index].to_vec();
            if simplex {
                beta.push(0.0);
                let norm = log_sum_exp(&beta[1..]);
                for b in &mut beta[1..] {
                    *b = (*b - norm).exp();
                }
            }
            let rho = 0.2 + 0.65 * sigmoid(pt[rho_index]);
            let sd = s.known_noise_sd.unwrap_or_else(|| pt[rho_index + 1].exp());
            let variance = sd * sd;
            let res = c.outcomes[n_last] - dot(&c.features[n_last], &beta);
            log_w.push(-loss - log_prop);
            means.push(dot(&q.features, &beta) + rho.powf(lead) * res);
            let cov = variance * (1.0 - rho.powf(2.0 * lead)) / (1.0 - rho * rho);
            vars.push(cov);
        }
    }
    let norm = log_sum_exp(&log_w);
    let weights: Vec<f64> = log_w.iter().map(|&w| (w - norm).exp()).collect();
    let mean: f64 = weights.iter().zip(&means).map(|(w, m)| w * m).sum();
    let var: f64 = weights
        .iter()
        .zip(&means)
        .zip(&vars)
        .map(|((w, m), v)| w * (v + (m - mean).powi(2)))
        .sum();
    (mean, var)
}

#[cfg(feature = "legacy-pfn")]
#[allow(deprecated)]
#[test]
fn ar_end_to_end_condition_and_predict_parity_across_bad_conditions() {
    let frozen = analytic_frozen_pfn();
    let mut rng = Substream::new(0x32_A801, PhaseDomain::Pilot, 0, 0);

    // Grid over n in {1, 2, 3, 17, 100}, d in {1, 2, 8}, unconstrained & simplex_donors.
    for &(n, d, simplex, known_sd) in &[
        (1, 1, false, Some(0.3)),
        (1, 2, true, Some(0.3)),
        (2, 1, false, None),
        (2, 2, true, None),
        (2, 8, false, Some(0.25)),
        (3, 2, false, None),
        (3, 8, true, Some(0.4)),
        (17, 1, false, None),
        (17, 2, true, None),
        (17, 8, false, None),
        (17, 8, true, None),
        (100, 8, false, None),
        (100, 8, true, Some(0.2)),
    ] {
        let mut c = Context::default();
        for i in 0..n {
            let mut row = Vec::with_capacity(d);
            row.push(1.0);
            for _ in 1..d {
                row.push(rng.normal_f64());
            }
            c.features.push(row);
            c.outcomes.push(0.4 + 0.3 * rng.normal_f64());
            c.timestamps.push(f64::from(i));
        }
        let s = VisibleSpec {
            feature_dim: d,
            residual_ar1: true,
            known_noise_sd: known_sd,
            effect_constraint: if simplex {
                Some("simplex_donors".to_owned())
            } else {
                None
            },
            ..VisibleSpec::default()
        };
        let mut q = Query::new(
            (0..d)
                .map(|j| if j == 0 { 1.0 } else { 0.1 * j as f64 })
                .collect(),
        );
        q.timestamp = f64::from(n);

        let cond = frozen.condition(&c, &s).expect("condition AR");
        let pred = cond.predict(std::slice::from_ref(&q)).expect("predict AR");
        let law = pred.continuous_law().expect("continuous law");
        let got_mean: f64 = law
            .log_weights
            .iter()
            .zip(&law.means)
            .map(|(w, m)| w.exp() * m[0])
            .sum();
        let got_var: f64 = law
            .log_weights
            .iter()
            .enumerate()
            .map(|(h, w)| {
                let scatter = dot(&law.factors[h][0], &law.factors[h][0]) + law.diag_var[h][0];
                w.exp() * (scatter + (law.means[h][0] - got_mean).powi(2))
            })
            .sum();

        let (ref_mean, ref_var) = reference_ar_predict_moments(&c, &s, simplex, &q);
        assert!(
            (got_mean - ref_mean).abs() <= 1e-6 * (1.0 + ref_mean.abs()),
            "AR mean mismatch n={n} d={d} simplex={simplex}: {got_mean} vs {ref_mean}"
        );
        assert!(
            (got_var - ref_var).abs() <= 1e-6 * (1.0 + ref_var.abs()),
            "AR var mismatch n={n} d={d} simplex={simplex}: {got_var} vs {ref_var}"
        );
    }

    // Collinear X and all-zero X adversarial designs must still match reference cleanly.
    for &(label, zero_x) in &[("collinear", false), ("zero_x", true)] {
        let n = 17;
        let d = 4;
        let mut c = Context::default();
        for i in 0..n {
            let t = f64::from(i) * 0.15;
            let row = if zero_x {
                vec![0.0; d]
            } else {
                vec![1.0, t, 2.0 * t, -0.5 * t]
            };
            c.features.push(row);
            c.outcomes.push(0.2 + 0.5 * t.sin());
            c.timestamps.push(f64::from(i));
        }
        for &simplex in &[false, true] {
            let s = VisibleSpec {
                feature_dim: d,
                residual_ar1: true,
                effect_constraint: if simplex {
                    Some("simplex_donors".to_owned())
                } else {
                    None
                },
                ..VisibleSpec::default()
            };
            let mut q = Query::new(if zero_x {
                vec![0.0; d]
            } else {
                vec![1.0, 0.5, 1.0, -0.25]
            });
            q.timestamp = f64::from(n);
            let pred = frozen
                .condition(&c, &s)
                .expect("adversarial AR condition")
                .predict(std::slice::from_ref(&q))
                .expect("adversarial AR predict");
            let law = pred.continuous_law().expect("law");
            let got_mean: f64 = law
                .log_weights
                .iter()
                .zip(&law.means)
                .map(|(w, m)| w.exp() * m[0])
                .sum();
            let got_var: f64 = law
                .log_weights
                .iter()
                .enumerate()
                .map(|(h, w)| {
                    let scatter = dot(&law.factors[h][0], &law.factors[h][0]) + law.diag_var[h][0];
                    w.exp() * (scatter + (law.means[h][0] - got_mean).powi(2))
                })
                .sum();
            let (ref_mean, ref_var) = reference_ar_predict_moments(&c, &s, simplex, &q);
            assert!(
                (got_mean - ref_mean).abs() <= 1e-6 * (1.0 + ref_mean.abs()),
                "{label} simplex={simplex} mean: {got_mean} vs {ref_mean}"
            );
            assert!(
                (got_var - ref_var).abs() <= 1e-6 * (1.0 + ref_var.abs()),
                "{label} simplex={simplex} var: {got_var} vs {ref_var}"
            );
        }
    }
}

#[cfg(feature = "legacy-pfn")]
#[allow(deprecated)]
#[test]
fn media_condition_and_predict_parity_small_zero_spend_and_extreme() {
    let frozen = analytic_frozen_pfn();

    for &(n, zero_spend, amp_scale) in &[
        (1, false, 1.0),
        (5, false, 1.0),
        (5, true, 1.0),
        (52, false, 1.0),
        (52, false, 15.0),
    ] {
        let mut c = Context::default();
        for i in 0..n {
            let t = i as f64;
            let len = if n == 5 { (i % 3) + 1 } else { 4 };
            let mut w = Vec::with_capacity(len);
            for lag in 0..len {
                let (s0, s1) = if zero_spend {
                    (0.0, 0.0)
                } else {
                    (
                        (0.6 + 0.4 * (TAU * (t + lag as f64) / 12.0).sin()).max(0.0),
                        (0.8 + 0.3 * (TAU * (t + lag as f64) / 26.0).cos()).max(0.0),
                    )
                };
                w.push(vec![s0, s1]);
            }
            c.features.push(vec![1.0]);
            c.timestamps.push(t);
            c.lag_windows.push(w);
            c.outcomes.push(amp_scale * (0.5 + 0.2 * (t / 10.0).sin()));
        }
        let s = VisibleSpec {
            feature_dim: 1,
            effect_constraint: Some("positive_media".to_owned()),
            known_noise_sd: Some(0.15),
            ..VisibleSpec::default()
        };
        let cond = frozen.condition(&c, &s).expect("condition media");
        let q = Query {
            timestamp: n as f64,
            lag_windows: vec![vec![1.0, 1.0], vec![0.5, 0.5]],
            policy_lag_windows: vec![vec![1.5, 1.0], vec![0.5, 0.5]],
            ..Query::new(vec![1.0])
        };
        let pred = cond.predict(&[q]).expect("predict media");
        let law = pred.continuous_law().expect("media continuous law");
        assert_eq!(law.means.len(), 32);
        let weight_sum: f64 = law.log_weights.iter().map(|w| w.exp()).sum();
        assert!((weight_sum - 1.0).abs() <= 1e-12);
        let lm = pred.linear_moments(&[1.0]).expect("media moments");
        assert!(lm.mean.is_finite());
        assert!(lm.variance.expect("finite var") >= 0.0225 - 1e-12);
    }
}

fn naive_student_t_log_prob(mean: &[f64], scale: &[f64], df: f64, theta: &[f64]) -> f64 {
    let d_f = mean.len() as f64;
    let mut sq_mahal = 0.0;
    let mut log_det = 0.0;
    for j in 0..mean.len() {
        let z = (theta[j] - mean[j]) / scale[j];
        sq_mahal += z * z;
        log_det += scale[j].ln();
    }
    let log_norm = ln_gamma_ref(df.midpoint(d_f))
        - ln_gamma_ref(0.5 * df)
        - 0.5 * d_f * (df * PI).ln()
        - log_det;
    log_norm - df.midpoint(d_f) * (sq_mahal / df).ln_1p()
}

#[test]
fn adapter_student_t_cached_log_prob_parity_and_bad_conditions() {
    for &d in &[1usize, 7, 8, 32, 33, 128] {
        for &nu in &[1.5, 3.0, 50.0] {
            for &(scale_base, label) in &[
                (1.0, "unit"),
                (1e-150, "tiny"),
                (1e-315, "subnormal"),
                (1e150, "huge"),
            ] {
                let mean: Vec<f64> = (0..d)
                    .map(|i| {
                        if scale_base > 1e50 || scale_base < 1e-50 {
                            0.0
                        } else {
                            -0.4 + 0.07 * (i % 11) as f64
                        }
                    })
                    .collect();
                let scale: Vec<f64> = (0..d)
                    .map(|i| scale_base * (1.0 + 0.1 * (i % 5) as f64))
                    .collect();
                let prop = StudentTDefensiveProposal::new(
                    mean.clone(),
                    scale.clone(),
                    nu,
                    ProposalScope::Global,
                )
                .expect("valid Student-t proposal");

                let theta: Vec<f64> = (0..d)
                    .map(|i| mean[i] + scale[i] * (0.3 * (i as f64).sin()))
                    .collect();
                let got = prop.eval_log_prob(&theta).expect("finite log prob");
                let expected = naive_student_t_log_prob(&mean, &scale, nu, &theta);
                assert!(
                    (got - expected).abs() <= 1e-13 * (1.0 + expected.abs()),
                    "Student-t parity d={d} nu={nu} {label}: {got} vs {expected}"
                );

                // Verify trait dispatch and serde roundtrip (including legacy JSON without caches).
                let via_trait = prop
                    .log_prob(&theta, ProposalContext::global(&[]))
                    .expect("trait log_prob");
                assert_eq!(got.to_bits(), via_trait.to_bits());

                if d <= 8 && label == "unit" {
                    let json = serde_json::to_string(&prop).expect("serialize");
                    assert!(!json.contains("inv_scale"));
                    assert!(!json.contains("log_norm"));
                    let restored: StudentTDefensiveProposal =
                        serde_json::from_str(&json).expect("deserialize");
                    assert_eq!(prop, restored);
                    assert_eq!(
                        restored.eval_log_prob(&theta).unwrap().to_bits(),
                        got.to_bits()
                    );
                }
            }
        }
    }

    // Adversarial inputs: NaN, +/-Inf, dimension mismatch.
    let prop = StudentTDefensiveProposal::isotropic(8, 1.5, 3.0, ProposalScope::Global).unwrap();
    assert!(prop.eval_log_prob(&[0.0; 7]).is_none());
    let mut with_nan = [0.0; 8];
    with_nan[5] = f64::NAN;
    assert!(prop.eval_log_prob(&with_nan).is_none());
    let mut with_inf = [0.0; 8];
    with_inf[3] = f64::INFINITY;
    assert!(prop.eval_log_prob(&with_inf).is_none());
    let mut with_neg_inf = [0.0; 8];
    with_neg_inf[7] = f64::NEG_INFINITY;
    assert!(prop.eval_log_prob(&with_neg_inf).is_none());
}

#[cfg(feature = "legacy-pfn")]
#[allow(deprecated)]
fn naive_table_linear_moments(table: &PredictionTable, a: &[f64]) -> (f64, Option<f64>) {
    let m_f = DYADIC_M as f64;
    let cell_info = |i: usize| -> (f64, Option<f64>) {
        if table.grid.response_kind == ResponseKind::Bernoulli {
            return (i as f64, Some(0.0));
        }
        if i == 0 {
            let nu = f64::from(table.grid.tail_nu_left);
            let dist = table.grid.tail_lambda_left / (nu - 1.0);
            let v = (nu > 2.0).then_some(dist * dist * nu / (nu - 2.0));
            (table.grid.grid_edges[0] - dist, v)
        } else if i == table.grid.grid_edges.len() {
            let nu = f64::from(table.grid.tail_nu_right);
            let dist = table.grid.tail_lambda_right / (nu - 1.0);
            let v = (nu > 2.0).then_some(dist * dist * nu / (nu - 2.0));
            (
                table.grid.grid_edges[table.grid.grid_edges.len() - 1] + dist,
                v,
            )
        } else {
            let lo = table.grid.grid_edges[i - 1];
            let hi = table.grid.grid_edges[i];
            (lo.midpoint(hi), Some((hi - lo).powi(2) / 12.0))
        }
    };

    let mut mean = 0.0;
    let mut variance = Some(0.0);
    let mut state_locs = Vec::with_capacity(table.n_states);
    for r in 0..table.n_states {
        let p = table.gate_counts[r] as f64 / m_f;
        let mut loc = 0.0;
        for (j, &w) in a.iter().enumerate() {
            if w == 0.0 {
                continue;
            }
            let start = (r * table.n_queries + j) * table.n_cells;
            let row = &table.state_cell_counts[start..start + table.n_cells];
            let mu_std: f64 = row
                .iter()
                .enumerate()
                .map(|(i, &c)| cell_info(i).0 * (c as f64 / m_f))
                .sum();
            let var_std = row.iter().enumerate().try_fold(0.0, |acc, (i, &c)| {
                let (cm, cv) = cell_info(i);
                Some(acc + (c as f64 / m_f) * (cv? + (cm - mu_std).powi(2)))
            });
            let mu_raw = table.affine_shift[j] + table.affine_scale[j] * mu_std;
            let var_raw = var_std.map(|v| v * table.affine_scale[j] * table.affine_scale[j]);
            loc += w * mu_raw;
            variance = variance.zip(var_raw).map(|(s, v)| s + p * w * w * v);
        }
        mean += p * loc;
        state_locs.push((p, loc));
    }
    for (p, loc) in state_locs {
        variance = variance.map(|v| v + p * (loc - mean).powi(2));
    }
    (mean, variance)
}

#[cfg(feature = "legacy-pfn")]
#[allow(deprecated)]
#[test]
fn law_from_table_parity_across_grid_sizes_and_degenerate_weights() {
    for &r in &[1usize, 8, 32] {
        for &m in &[1usize, 8, 32] {
            for &(k, degenerate, nu_right) in &[
                (10usize, false, 3u32),
                (34usize, true, 3u32),
                (10usize, true, 2u32),
            ] {
                let n_bars = k - 2;
                let step = 8.0 / n_bars as f64;
                let grid_edges: Vec<f64> = (0..=n_bars).map(|i| -4.0 + step * i as f64).collect();
                let mut gate_counts = if degenerate {
                    let mut g = vec![1u64; r];
                    g[0] = DYADIC_M - (r as u64 - 1);
                    g
                } else {
                    let mut g = vec![DYADIC_M / r as u64; r];
                    let rem = DYADIC_M - g.iter().sum::<u64>();
                    g[0] += rem;
                    g
                };
                if r == 1 {
                    gate_counts[0] = DYADIC_M;
                }

                let mut state_cell_counts = Vec::with_capacity(r * m * k);
                for state in 0..r {
                    for j in 0..m {
                        let mut row = if degenerate {
                            let mut v = vec![1u64; k];
                            let peak = (state + 3 * j) % k;
                            v[peak] = DYADIC_M - (k as u64 - 1);
                            v
                        } else {
                            let base = DYADIC_M / k as u64;
                            let mut v = vec![base; k];
                            v[(state + j) % k] += DYADIC_M - base * k as u64;
                            v
                        };
                        state_cell_counts.append(&mut row);
                    }
                }

                let table = PredictionTable {
                    dyadic_m: DYADIC_M,
                    n_states: r,
                    n_queries: m,
                    n_cells: k,
                    gate_counts,
                    state_cell_counts,
                    affine_shift: (0..m).map(|j| -1.5 + 0.25 * j as f64).collect(),
                    affine_scale: (0..m).map(|j| 0.5 + 0.1 * j as f64).collect(),
                    grid: Grid {
                        response_kind: ResponseKind::Continuous,
                        grid_edges,
                        tail_lambda_left: 1.2,
                        tail_lambda_right: 0.9,
                        tail_nu_left: 3,
                        tail_nu_right: nu_right,
                    },
                    unit_fallback: false,
                };
                let weights: Vec<f64> = (0..m)
                    .map(|j| {
                        if j % 2 == 0 {
                            1.0 / m as f64
                        } else {
                            -0.5 / m as f64
                        }
                    })
                    .collect();
                let (ref_mean, ref_var) = naive_table_linear_moments(&table, &weights);
                let pred = JointPrediction::from_table(table).expect("valid table");
                let got = pred.linear_moments(&weights).expect("linear moments");
                assert!(
                    (got.mean - ref_mean).abs() <= 1e-13 * (1.0 + ref_mean.abs()),
                    "law mean mismatch r={r} m={m} k={k} deg={degenerate}: {} vs {ref_mean}",
                    got.mean
                );
                match (got.variance, ref_var) {
                    (Some(gv), Some(rv)) => {
                        assert!(
                            (gv - rv).abs() <= 1e-13 * (1.0 + rv.abs()),
                            "law var mismatch r={r} m={m} k={k} deg={degenerate}: {gv} vs {rv}"
                        );
                    }
                    (None, None) => {}
                    other => panic!("variance presence mismatch: {other:?}"),
                }
            }
        }
    }

    // Invalid tables (zero count, u64 overflow wrap, wrong sum) must be rejected.
    let valid_grid = Grid {
        response_kind: ResponseKind::Bernoulli,
        grid_edges: vec![],
        tail_lambda_left: 1.0,
        tail_lambda_right: 1.0,
        tail_nu_left: 3,
        tail_nu_right: 3,
    };
    for bad_counts in [
        vec![0, DYADIC_M],
        vec![u64::MAX, DYADIC_M + 1],
        vec![1, DYADIC_M],
    ] {
        let bad = PredictionTable {
            dyadic_m: DYADIC_M,
            n_states: 1,
            n_queries: 1,
            n_cells: 2,
            gate_counts: vec![DYADIC_M],
            state_cell_counts: bad_counts,
            affine_shift: vec![0.0],
            affine_scale: vec![1.0],
            grid: valid_grid.clone(),
            unit_fallback: false,
        };
        assert!(JointPrediction::from_table(bad).is_err());
    }
}

//! Stage-0 exact elimination: hoisting + Schur collapse (Birthdays-style), heteroscedastic
//! GP (Motorcycle-style), ordered-cutpoint prefix integration, finite-discrete contraction.

#![allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    clippy::unreadable_literal,
    clippy::float_cmp
)]

use super::common;
use common::{assert_rel, check_gradient, ln_normal, mvn_logpdf_zero_mean, rng, spd_inverse};
use numenomics_ir::graph::{
    Expr, FactorGraph, FactorKind, LinearGaussianSpec, NoiseKind, OffsetKind, TableSpec,
};
use numenomics_ir::planner::{CompiledModelPlan, DecisionKind, PlannerConfig, compile};
use numenomics_ir::schema::{SupportConstraint, VarType};
use numenomics_ir::special;

struct Src<'a>(&'a [f64]);

impl numenomics_ir::graph::SlotSource<f64> for Src<'_> {
    fn slot(&self, s: usize) -> f64 {
        self.0[s]
    }
    fn disc(&self, _: usize) -> i64 {
        0
    }
}

const HALF_LN_2PI: f64 = 0.918_938_533_204_672_8;

// ------------------------------------------------------------------------------------
// Birthdays-style: y ~ N(Phi w, sigma), w_k ~ N(0, phi)
// ------------------------------------------------------------------------------------

struct Birthdays {
    graph: FactorGraph,
    phi_design: Vec<f64>,
    y: Vec<f64>,
    n: usize,
    p: usize,
}

fn birthdays() -> Birthdays {
    let (n, p) = (40, 8);
    let mut design = vec![0.0; n * p];
    for r in 0..n {
        #[allow(clippy::cast_precision_loss)]
        let x = r as f64 / n as f64;
        design[r * p] = 1.0;
        design[r * p + 1] = x;
        // Near-collinear with column 1: strong posterior anti-correlation of w_1, w_2.
        design[r * p + 2] = x + 0.05 * (7.0 * x).sin();
        for k in 3..p {
            #[allow(clippy::cast_precision_loss)]
            let kf = k as f64;
            design[r * p + k] = (kf * std::f64::consts::PI * x).cos();
        }
    }
    let mut g = rng(11);
    let y: Vec<f64> = (0..n)
        .map(|r| {
            #[allow(clippy::cast_precision_loss)]
            let x = r as f64 / n as f64;
            (3.0 * x).sin() + 0.3 * g.normal_f64()
        })
        .collect();
    let mut graph = FactorGraph::new();
    let phi = graph
        .add_block(
            "phi",
            VarType::Constrained(SupportConstraint::LowerBound(0.0)),
            &[],
            false,
        )
        .unwrap();
    let sigma = graph
        .add_block(
            "sigma",
            VarType::Constrained(SupportConstraint::LowerBound(0.0)),
            &[],
            false,
        )
        .unwrap();
    let w = graph
        .add_block("w", VarType::Continuous, &[p], false)
        .unwrap();
    graph
        .add_factor(
            "phi_prior",
            FactorKind::Normal,
            &[graph.var(phi, 0), Expr::c(0.0), Expr::c(1.0)],
        )
        .unwrap();
    graph
        .add_factor(
            "sigma_prior",
            FactorKind::Normal,
            &[graph.var(sigma, 0), Expr::c(0.0), Expr::c(1.0)],
        )
        .unwrap();
    for k in 0..p {
        graph
            .add_factor(
                format!("w_prior[{k}]"),
                FactorKind::Normal,
                &[graph.var(w, k), Expr::c(0.0), graph.var(phi, 0)],
            )
            .unwrap();
    }
    let mut args: Vec<Expr> = (0..p).map(|k| graph.var(w, k)).collect();
    args.push(graph.var(sigma, 0));
    let spec = LinearGaussianSpec {
        y: y.clone(),
        design: design.clone(),
        n,
        p,
        offset: OffsetKind::None,
        noise: NoiseKind::SharedSigma,
        hoisted: None,
    };
    graph
        .add_factor("y", FactorKind::LinearGaussian(Box::new(spec)), &args)
        .unwrap();
    Birthdays {
        graph,
        phi_design: design,
        y,
        n,
        p,
    }
}

fn birthdays_dense_marginal(b: &Birthdays, theta: &[f64]) -> f64 {
    let (phi, sigma) = (theta[0].exp(), theta[1].exp());
    let (n, p) = (b.n, b.p);
    let mut s = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut acc = 0.0;
            for k in 0..p {
                acc += b.phi_design[i * p + k] * b.phi_design[j * p + k];
            }
            s[i * n + j] = phi * phi * acc + if i == j { sigma * sigma } else { 0.0 };
        }
    }
    mvn_logpdf_zero_mean(&b.y, &s)
        + ln_normal(phi, 0.0, 1.0)
        + ln_normal(sigma, 0.0, 1.0)
        + theta[0]
        + theta[1]
}

#[test]
fn birthdays_hoisting_and_schur_collapse_equal_dense_marginal() {
    let b = birthdays();
    let plan = compile(&b.graph, &PlannerConfig::default()).unwrap();
    assert_eq!(plan.decisions_of(DecisionKind::Hoisted).count(), 1);
    assert_eq!(plan.decisions_of(DecisionKind::Eliminated).count(), 1);
    assert_eq!(plan.summary.reduced_dim, 2);
    assert_eq!(plan.summary.hoisted_rows, b.n);
    let unhoisted = compile(
        &b.graph,
        &PlannerConfig {
            hoist_sufficient_statistics: false,
            ..PlannerConfig::default()
        },
    )
    .unwrap();
    for theta in [[0.0, 0.0], [-0.7, -1.2], [0.9, -2.0], [1.5, 0.4]] {
        let reference = birthdays_dense_marginal(&b, &theta);
        let lp = plan.reduced().eval_log_density(&theta).unwrap();
        assert_rel(lp, reference, 1e-11, "hoisted Schur marginal");
        let lp2 = unhoisted.reduced().eval_log_density(&theta).unwrap();
        assert_rel(lp2, reference, 1e-11, "row-loop Schur marginal");
        let mut grad = vec![0.0; 2];
        plan.reduced()
            .eval_log_density_grad(&theta, &mut grad)
            .unwrap();
        check_gradient(
            &|t| plan.reduced().eval_log_density(t).unwrap(),
            &grad,
            &theta,
            1e-6,
        );
    }
}

#[test]
fn birthdays_back_sampling_recovers_exact_conditional_with_anticorrelation() {
    let b = birthdays();
    let plan = compile(&b.graph, &PlannerConfig::default()).unwrap();
    let theta = [-0.3f64, -1.1];
    let (phi, sigma) = (theta[0].exp(), theta[1].exp());
    let (n, p) = (b.n, b.p);
    // Exact conditional precision P = Phi^T Phi / s^2 + I / phi^2, mean P^-1 Phi^T y / s^2.
    let mut prec = vec![0.0; p * p];
    let mut rhs = vec![0.0; p];
    for i in 0..p {
        for j in 0..p {
            let mut acc = 0.0;
            for r in 0..n {
                acc += b.phi_design[r * p + i] * b.phi_design[r * p + j];
            }
            prec[i * p + j] = acc / (sigma * sigma) + if i == j { 1.0 / (phi * phi) } else { 0.0 };
        }
        rhs[i] = (0..n)
            .map(|r| b.phi_design[r * p + i] * b.y[r])
            .sum::<f64>()
            / (sigma * sigma);
    }
    let cov = spd_inverse(&prec, p);
    let mean: Vec<f64> = (0..p)
        .map(|i| (0..p).map(|j| cov[i * p + j] * rhs[j]).sum())
        .collect();
    // Exact conditional from the plan (no Monte Carlo).
    let FactorKind::GaussianMarginal(spec) = &plan
        .reduced()
        .factors()
        .iter()
        .find(|f| matches!(f.kind, FactorKind::GaussianMarginal(_)))
        .unwrap()
        .kind
    else {
        unreachable!()
    };
    let slots = plan
        .reduced()
        .constrain_generic::<f64>(&theta, &[])
        .unwrap()
        .0;
    let (m_plan, _) = numenomics_ir::planner::gaussian::conditional(spec, &Src(&slots)).unwrap();
    let c_plan =
        numenomics_ir::planner::gaussian::conditional_covariance(spec, &Src(&slots)).unwrap();
    for i in 0..p {
        assert_rel(m_plan[i], mean[i], 1e-11, "conditional mean");
        for j in 0..p {
            assert!(
                (c_plan[i * p + j] - cov[i * p + j]).abs() <= 1e-11 * cov[i * p + i].abs().max(1.0),
                "covariance {i},{j}"
            );
        }
    }
    let rho12 = cov[p + 2] / (cov[p + 1] * cov[2 * p + 2]).sqrt();
    assert!(
        rho12 < -0.9,
        "design induces anti-correlation, rho = {rho12}"
    );
    // Monte Carlo back-sampling.
    let sampler = plan.back_sampler();
    let mut r = rng(7);
    let s = 20_000;
    let w0 = b.graph.blocks()[2].unc_offset;
    let mut sum = vec![0.0; p];
    let mut sum2 = vec![0.0; p * p];
    for _ in 0..s {
        let (full, _) = sampler.sample(&theta, &[], &mut r).unwrap();
        assert!((full[0] - theta[0]).abs() == 0.0 && (full[1] - theta[1]).abs() == 0.0);
        for i in 0..p {
            sum[i] += full[w0 + i];
            for j in 0..p {
                sum2[i * p + j] += full[w0 + i] * full[w0 + j];
            }
        }
    }
    #[allow(clippy::cast_precision_loss)]
    let sf = f64::from(s);
    for i in 0..p {
        let m = sum[i] / sf;
        let se = (cov[i * p + i] / sf).sqrt();
        assert!(
            (m - mean[i]).abs() < 5.0 * se,
            "mean {i}: {m} vs {}",
            mean[i]
        );
        for j in 0..p {
            let c = sum2[i * p + j] / sf - m * (sum[j] / sf);
            let se = ((cov[i * p + i] * cov[j * p + j] + cov[i * p + j].powi(2)) / sf).sqrt();
            assert!(
                (c - cov[i * p + j]).abs() < 5.0 * se,
                "cov {i},{j}: {c} vs {}",
                cov[i * p + j]
            );
        }
    }
    let emp_rho = (sum2[p + 2] / sf - sum[1] * sum[2] / (sf * sf))
        / ((sum2[p + 1] / sf - (sum[1] / sf).powi(2))
            * (sum2[2 * p + 2] / sf - (sum[2] / sf).powi(2)))
        .sqrt();
    assert!(
        (emp_rho - rho12).abs() < 0.01,
        "empirical anti-correlation {emp_rho} vs {rho12}"
    );
}

#[test]
fn plan_serializes_and_round_trips() {
    let b = birthdays();
    let plan = compile(&b.graph, &PlannerConfig::default()).unwrap();
    let json = serde_json::to_string(&plan).unwrap();
    let back: CompiledModelPlan = serde_json::from_str(&json).unwrap();
    let theta = [0.2, -0.8];
    assert_rel(
        back.reduced().eval_log_density(&theta).unwrap(),
        plan.reduced().eval_log_density(&theta).unwrap(),
        1e-15,
        "round trip",
    );
    assert_eq!(back.summary, plan.summary);
}

// ------------------------------------------------------------------------------------
// Motorcycle-style: y ~ N(Phi_f f, exp(Phi_g g / 2)), f, g ~ N(0, 1)
// ------------------------------------------------------------------------------------

#[test]
fn motorcycle_collapses_mean_gp_exactly_and_keeps_noise_gp() {
    let (n, pf, pg) = (30, 5, 3);
    let mut df = vec![0.0; n * pf];
    let mut dg = vec![0.0; n * pg];
    let mut g = rng(5);
    let mut y = vec![0.0; n];
    for r in 0..n {
        #[allow(clippy::cast_precision_loss)]
        let x = r as f64 / n as f64;
        for k in 0..pf {
            #[allow(clippy::cast_precision_loss)]
            let kf = k as f64;
            df[r * pf + k] = (kf * std::f64::consts::PI * x).cos();
        }
        for k in 0..pg {
            #[allow(clippy::cast_precision_loss)]
            let kf = k as f64;
            dg[r * pg + k] = (kf * std::f64::consts::PI * x).cos() * 0.7;
        }
        y[r] = (6.0 * x).sin() * (1.0 + x) + (0.2 + x) * g.normal_f64();
    }
    let mut graph = FactorGraph::new();
    let f = graph
        .add_block("f", VarType::Continuous, &[pf], false)
        .unwrap();
    let gb = graph
        .add_block("g", VarType::Continuous, &[pg], false)
        .unwrap();
    for k in 0..pf {
        graph
            .add_factor(
                format!("f_prior[{k}]"),
                FactorKind::StdNormal,
                &[graph.var(f, k)],
            )
            .unwrap();
    }
    for k in 0..pg {
        graph
            .add_factor(
                format!("g_prior[{k}]"),
                FactorKind::StdNormal,
                &[graph.var(gb, k)],
            )
            .unwrap();
    }
    let mut args: Vec<Expr> = (0..pf).map(|k| graph.var(f, k)).collect();
    for r in 0..n {
        let lv = (0..pg).fold(Expr::c(0.0), |acc, k| {
            acc + Expr::c(dg[r * pg + k]) * graph.var(gb, k)
        });
        args.push(lv);
    }
    let spec = LinearGaussianSpec {
        y: y.clone(),
        design: df.clone(),
        n,
        p: pf,
        offset: OffsetKind::None,
        noise: NoiseKind::PerRowLogVariance,
        hoisted: None,
    };
    graph
        .add_factor("y", FactorKind::LinearGaussian(Box::new(spec)), &args)
        .unwrap();
    let plan = compile(&graph, &PlannerConfig::default()).unwrap();
    assert!(
        plan.decisions_of(DecisionKind::Eliminated)
            .any(|d| d.subject == "f"),
        "{:#?}",
        plan.decisions
    );
    assert!(
        !plan
            .decisions_of(DecisionKind::Eliminated)
            .any(|d| d.subject == "g")
    );
    assert_eq!(
        plan.decisions_of(DecisionKind::Hoisted).count(),
        0,
        "per-row noise is not hoistable"
    );
    assert_eq!(plan.reduced().dim(), pg);
    for theta in [[0.0, 0.0, 0.0], [0.4, -0.3, 0.8], [-1.0, 0.5, -0.2]] {
        let mut s = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                s[i * n + j] = (0..pf).map(|k| df[i * pf + k] * df[j * pf + k]).sum();
            }
            let lv: f64 = (0..pg).map(|k| dg[i * pg + k] * theta[k]).sum();
            s[i * n + i] += lv.exp();
        }
        let reference = mvn_logpdf_zero_mean(&y, &s)
            + theta.iter().map(|&t| ln_normal(t, 0.0, 1.0)).sum::<f64>();
        assert_rel(
            plan.reduced().eval_log_density(&theta).unwrap(),
            reference,
            1e-11,
            "motorcycle marginal",
        );
        let mut grad = vec![0.0; pg];
        plan.reduced()
            .eval_log_density_grad(&theta, &mut grad)
            .unwrap();
        check_gradient(
            &|t| plan.reduced().eval_log_density(t).unwrap(),
            &grad,
            &theta,
            1e-6,
        );
    }
}

// ------------------------------------------------------------------------------------
// Ordered cutpoints with three consecutive empty interior categories (weighted priors)
// ------------------------------------------------------------------------------------

struct Ordinal {
    graph: FactorGraph,
    mu: Vec<f64>,
    s: f64,
}

fn ordinal_model() -> Ordinal {
    let k_cat = 7;
    let mu: Vec<f64> = (1..k_cat)
        .map(|j| f64::from(u32::try_from(j).unwrap()) - 3.5)
        .collect();
    let s = 1.5;
    let mut g = FactorGraph::new();
    let beta = g
        .add_block("beta", VarType::Continuous, &[], false)
        .unwrap();
    let c = g
        .add_block(
            "c",
            VarType::Constrained(SupportConstraint::Ordered),
            &[k_cat - 1],
            false,
        )
        .unwrap();
    g.add_factor(
        "beta_prior",
        FactorKind::Normal,
        &[g.var(beta, 0), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();
    for j in 0..k_cat - 1 {
        g.add_factor(
            format!("c_prior[{j}]"),
            FactorKind::Normal,
            &[g.var(c, j), Expr::c(mu[j]), Expr::c(s)],
        )
        .unwrap();
    }
    // Observations in categories 1, 2, 6, 7 only (3, 4, 5 empty).
    let obs = [
        (1, -1.0),
        (1, -0.5),
        (1, 0.2),
        (1, -1.4),
        (2, 0.0),
        (2, 0.3),
        (2, -0.2),
        (6, 0.9),
        (6, 1.4),
        (6, 0.5),
        (7, 2.0),
        (7, 1.1),
        (7, 1.7),
        (7, 0.8),
    ];
    for (i, &(k, x)) in obs.iter().enumerate() {
        let mut args = vec![Expr::c(x) * g.var(beta, 0)];
        args.extend((0..k_cat - 1).map(|j| g.var(c, j)));
        g.add_factor(
            format!("y[{i}]"),
            FactorKind::OrderedLogistic { k, n_cat: k_cat },
            &args,
        )
        .unwrap();
    }
    Ordinal { graph: g, mu, s }
}

/// S16: interior cutpoints with Normal priors have no closed-form prefix marginal; the exact
/// Stage-0 planner leaves them in the residual graph instead of claiming an exact
/// elimination through fixed-panel quadrature and interpolated CDF inversion.
#[test]
fn weighted_cutpoints_stay_in_the_residual_graph() {
    let o = ordinal_model();
    let plan = compile(&o.graph, &PlannerConfig::default()).unwrap();
    assert_eq!(
        plan.decisions_of(DecisionKind::PrefixIntegrated).count(),
        0,
        "{:#?}",
        plan.decisions
    );
    let red = plan.reduced();
    assert_eq!(red.dim(), 1 + o.mu.len(), "every cutpoint kept");
    assert!(
        !red.factors()
            .iter()
            .any(|f| matches!(f.kind, FactorKind::OrderedPrefixMarginal(_)))
    );
    // Nothing was integrated: the residual density is the model density, exactly.
    for theta in [
        [0.3, -1.2, 0.1, 0.4, 0.2, 0.9, -0.4],
        [0.0, -2.0, 0.5, -0.3, 0.1, 1.2, 0.0],
    ] {
        let lp_model = o.graph.eval_log_density(&theta).unwrap();
        let lp_red = red.eval_log_density(&theta).unwrap();
        assert!(
            (lp_model - lp_red).abs() <= 1e-12 * lp_model.abs().max(1.0),
            "{lp_model} vs {lp_red} (prior scale {})",
            o.s
        );
    }
}

// ------------------------------------------------------------------------------------
// Finite-discrete HMM contraction with FFBS restoration
// ------------------------------------------------------------------------------------

fn normal_lpdf_expr(y: f64, mu: Expr, sigma: Expr) -> Expr {
    let z = (Expr::c(y) - mu) / sigma.clone();
    Expr::c(-0.5) * z.square() - sigma.ln() - Expr::c(HALF_LN_2PI)
}

#[test]
fn hmm_contraction_matches_enumeration_and_ffbs_frequencies() {
    let t_len = 6;
    let ys = [-0.8, -1.1, 0.9, 1.3, 1.0, -0.6];
    let mut g = FactorGraph::new();
    let mu = g.add_block("mu", VarType::Continuous, &[2], false).unwrap();
    let sigma = g
        .add_block(
            "sigma",
            VarType::Constrained(SupportConstraint::LowerBound(0.0)),
            &[],
            false,
        )
        .unwrap();
    let z = g
        .add_block("z", VarType::Categorical { k: 2 }, &[t_len], true)
        .unwrap();
    let zs = g.blocks()[z.0].con_offset;
    g.add_factor(
        "mu_prior[0]",
        FactorKind::Normal,
        &[g.var(mu, 0), Expr::c(-1.0), Expr::c(2.0)],
    )
    .unwrap();
    g.add_factor(
        "mu_prior[1]",
        FactorKind::Normal,
        &[g.var(mu, 1), Expr::c(1.0), Expr::c(2.0)],
    )
    .unwrap();
    g.add_factor(
        "sigma_prior",
        FactorKind::Normal,
        &[g.var(sigma, 0), Expr::c(1.0), Expr::c(0.5)],
    )
    .unwrap();
    let table = |vars: Vec<usize>| {
        Box::new(TableSpec {
            cards: vec![2; vars.len()],
            los: vec![0; vars.len()],
            vars,
        })
    };
    g.add_factor(
        "init",
        FactorKind::FiniteDiscreteTable(table(vec![zs])),
        &[Expr::c(0.6f64.ln()), Expr::c(0.4f64.ln())],
    )
    .unwrap();
    let a = [[0.85f64, 0.15], [0.25, 0.75]];
    for t in 1..t_len {
        let entries: Vec<Expr> = [a[0][0], a[0][1], a[1][0], a[1][1]]
            .iter()
            .map(|p| Expr::c(p.ln()))
            .collect();
        g.add_factor(
            format!("trans[{t}]"),
            FactorKind::FiniteDiscreteTable(table(vec![zs + t - 1, zs + t])),
            &entries,
        )
        .unwrap();
    }
    for (t, &y) in ys.iter().enumerate() {
        let entries = vec![
            normal_lpdf_expr(y, g.var(mu, 0), g.var(sigma, 0)),
            normal_lpdf_expr(y, g.var(mu, 1), g.var(sigma, 0)),
        ];
        g.add_factor(
            format!("emit[{t}]"),
            FactorKind::FiniteDiscreteTable(table(vec![zs + t])),
            &entries,
        )
        .unwrap();
    }
    let plan = compile(&g, &PlannerConfig::default()).unwrap();
    assert_eq!(
        plan.decisions_of(DecisionKind::Contracted).count(),
        1,
        "{:#?}",
        plan.decisions
    );
    let red = plan.reduced();
    assert_eq!(red.n_discrete(), 0);
    assert_eq!(red.dim(), 3);
    let theta = [-0.9, 1.1, -0.4];
    let mut joint = Vec::new();
    for code in 0..(1 << t_len) {
        let d: Vec<i64> = (0..t_len).map(|t| i64::from((code >> t) & 1)).collect();
        joint.push(g.eval_log_density_mixed(&theta, &d).unwrap());
    }
    let lz = special::logsumexp(&joint);
    assert_rel(
        red.eval_log_density(&theta).unwrap(),
        lz,
        1e-12,
        "HMM marginal",
    );
    let mut grad = vec![0.0; 3];
    red.eval_log_density_grad(&theta, &mut grad).unwrap();
    check_gradient(&|t| red.eval_log_density(t).unwrap(), &grad, &theta, 1e-6);
    // Exact marginals vs FFBS frequencies.
    let exact: Vec<f64> = (0..t_len)
        .map(|t| {
            (0..(1 << t_len))
                .filter(|c| (c >> t) & 1 == 1)
                .map(|c| (joint[c] - lz).exp())
                .sum()
        })
        .collect();
    let sampler = plan.back_sampler();
    let mut r = rng(9);
    let ns = 20_000;
    let mut counts = vec![0u32; t_len];
    let mut pair = 0u32;
    for _ in 0..ns {
        let (full, disc) = sampler.sample(&theta, &[], &mut r).unwrap();
        assert_eq!(full.len(), 3);
        for t in 0..t_len {
            counts[t] += u32::try_from(disc[t]).unwrap();
        }
        pair += u32::from(disc[2] == 1 && disc[3] == 1);
    }
    let nf = f64::from(ns);
    for t in 0..t_len {
        let p = exact[t];
        let ph = f64::from(counts[t]) / nf;
        assert!(
            (ph - p).abs() < 5.0 * (p * (1.0 - p) / nf).sqrt() + 1e-12,
            "P(z_{t}=1): {ph} vs {p}"
        );
    }
    let pp: f64 = (0..(1 << t_len))
        .filter(|c| (c >> 2) & 3 == 3)
        .map(|c| (joint[c] - lz).exp())
        .sum();
    let ph = f64::from(pair) / nf;
    assert!(
        (ph - pp).abs() < 5.0 * (pp * (1.0 - pp) / nf).sqrt(),
        "joint pair {ph} vs {pp}"
    );
}

// ------------------------------------------------------------------------------------
// Semi-definite / improper Q >= 0 Schur marginalization (RW1 / ICAR prior)
// ------------------------------------------------------------------------------------

#[test]
fn semidefinite_rw1_prior_schur_marginal_matches_exact() {
    use numenomics_ir::graph::{MvnPrecSpec, PrecisionKind};

    // 3-node RW1 intrinsic GMRF: Q0 = [[1,-1,0],[-1,2,-1],[0,-1,1]] (rank 2, det = 0).
    // Nonzero eigenvalues of Q0 are 1 and 3, so log_pdet_q0 = ln(3).
    // Combined with y_i ~ N(w_i, sigma^2), full conditional precision P = s*Q0 + sigma^{-2}*I is SPD!
    let q0 = vec![1.0, -1.0, 0.0, -1.0, 2.0, -1.0, 0.0, -1.0, 1.0];
    let log_pdet_q0 = 3.0_f64.ln();
    let ys = [1.2, -0.3, 0.8];

    let mut g = FactorGraph::new();
    let s_blk = g
        .add_block(
            "s",
            VarType::Constrained(SupportConstraint::LowerBound(0.0)),
            &[],
            false,
        )
        .unwrap();
    let sig_blk = g
        .add_block(
            "sigma",
            VarType::Constrained(SupportConstraint::LowerBound(0.0)),
            &[],
            false,
        )
        .unwrap();
    let w_blk = g.add_block("w", VarType::Continuous, &[3], true).unwrap();

    // Prior on s and sigma
    g.add_factor(
        "s_prior",
        FactorKind::Normal,
        &[g.var(s_blk, 0), Expr::c(2.0), Expr::c(1.0)],
    )
    .unwrap();
    g.add_factor(
        "sig_prior",
        FactorKind::Normal,
        &[g.var(sig_blk, 0), Expr::c(1.0), Expr::c(0.5)],
    )
    .unwrap();

    // Intrinsic RW1 prior on w (det Q0 == 0!)
    let mut args = vec![g.var(w_blk, 0), g.var(w_blk, 1), g.var(w_blk, 2)];
    args.extend([Expr::c(0.0), Expr::c(0.0), Expr::c(0.0)]);
    args.push(g.var(s_blk, 0));
    g.add_factor(
        "rw1_prior",
        FactorKind::MultiNormalPrec(Box::new(MvnPrecSpec {
            d: 3,
            prec: PrecisionKind::SemiDefiniteScaled {
                q0: q0.clone(),
                rank: 2,
                log_pdet_q0,
            },
        })),
        &args,
    )
    .unwrap();

    for (i, &yi) in ys.iter().enumerate() {
        g.add_factor(
            format!("lik[{i}]"),
            FactorKind::Normal,
            &[Expr::c(yi), g.var(w_blk, i), g.var(sig_blk, 0)],
        )
        .unwrap();
    }

    let plan = compile(&g, &PlannerConfig::default()).expect("compile rw1");
    assert_eq!(plan.reduced().dim(), 2, "w should be eliminated by Schur");

    // Evaluate at s = exp(0.4), sigma = exp(-0.2)
    let x_red = [0.4_f64, -0.2_f64];
    let lp_red = plan
        .reduced()
        .eval_log_density(&x_red)
        .expect("eval reduced");

    // Verify exact Laplace identity: log p(s, sigma, w*) - log N(w* | mu, P^{-1}) == lp_red
    let s_val = x_red[0].exp();
    let sig_val = x_red[1].exp();
    let inv_sig2 = 1.0 / (sig_val * sig_val);
    let mut p = q0.iter().map(|&v| s_val * v).collect::<Vec<f64>>();
    for i in 0..3 {
        p[i * 3 + i] += inv_sig2;
    }
    let mut l = p.clone();
    numenomics_ir::linalg::cholesky_f64(&mut l, 3).expect("P is SPD");
    let b: Vec<f64> = ys.iter().map(|&y| y * inv_sig2).collect();
    let mut mu = b;
    numenomics_ir::linalg::solve_lower(&l, 3, &mut mu);
    numenomics_ir::linalg::solve_upper_t(&l, 3, &mut mu);

    let full_x = vec![x_red[0], x_red[1], mu[0], mu[1], mu[2]];
    let lp_full = g.eval_log_density(&full_x).expect("eval full");
    // At w = mu, log N(mu | mu, P^{-1}) = 0.5 * log det P - 3 * HALF_LN_2PI
    let log_det_p = numenomics_ir::linalg::chol_log_det(&l, 3);
    let expected_red = lp_full - (0.5 * log_det_p - 3.0 * HALF_LN_2PI);
    assert!(
        (lp_red - expected_red).abs() < 1e-11,
        "RW1 Schur marginal mismatch: {lp_red} vs {expected_red}"
    );
}

// ------------------------------------------------------------------------------------
// Flat-ordinal prefix_uniform fast path (Lean `OrdinalAndWalls.prefix_uniform`)
// ------------------------------------------------------------------------------------

#[test]
fn flat_ordinal_prefix_uniform_fast_path_exact() {
    use numenomics_ir::planner::ordinal::prefix_uniform_log_volume;

    // 6 ordered cutpoints (7 categories) with observations ONLY in categories 1 and 7,
    // and NO prior factors on interior cutpoints c[1..=4] (flat/uniform prior on [c0, c5]).
    let mut g = FactorGraph::new();
    let c = g
        .add_block(
            "c",
            VarType::Constrained(SupportConstraint::Ordered),
            &[6],
            false,
        )
        .unwrap();
    g.add_factor(
        "c0_prior",
        FactorKind::Normal,
        &[g.var(c, 0), Expr::c(-2.0), Expr::c(0.5)],
    )
    .unwrap();
    g.add_factor(
        "c5_prior",
        FactorKind::Normal,
        &[g.var(c, 5), Expr::c(3.0), Expr::c(0.5)],
    )
    .unwrap();
    for (i, &k) in [1_usize, 7_usize].iter().enumerate() {
        let mut args = vec![Expr::c(0.0)];
        args.extend((0..6).map(|j| g.var(c, j)));
        g.add_factor(
            format!("y[{i}]"),
            FactorKind::OrderedLogistic { k, n_cat: 7 },
            &args,
        )
        .unwrap();
    }

    let plan = compile(&g, &PlannerConfig::default()).expect("compile flat ordinal");
    assert_eq!(
        plan.decisions_of(DecisionKind::PrefixIntegrated).count(),
        1,
        "interior cutpoints should be prefix-integrated"
    );
    // Endpoints c[0] and c[5] remain (2 coords), interior 4 cutpoints eliminated!
    assert_eq!(plan.reduced().dim(), 2);

    // Check marginal matches exact (hi - lo)^4 / 4!
    let x_red = [-1.5_f64, 4.0_f64.ln()]; // lo = -1.5, hi = -1.5 + 4.0 = 2.5 => width = 4.0
    let fid = plan
        .reduced()
        .factors()
        .iter()
        .position(|f| matches!(f.kind, FactorKind::OrderedPrefixMarginal(_)))
        .expect("ordered prefix factor");
    let prefix_lp = plan
        .reduced()
        .eval_factor_subset(&x_red, &[], &[fid])
        .expect("eval prefix factor");
    let expected_vol = prefix_uniform_log_volume(4.0, 4);
    assert!(
        (prefix_lp - expected_vol).abs() < 1e-13,
        "flat ordinal prefix_lp={prefix_lp} vs exact {expected_vol}"
    );
    assert!((expected_vol - (4.0_f64.powi(4) / 24.0).ln()).abs() < 1e-14);

    // Sample conditional interior cutpoints and verify strict ordering & exact Beta means!
    let sampler = plan.back_sampler();
    let mut r = rng(2026);
    let n_draws = 4000;
    let mut means = [0.0_f64; 4];
    for _ in 0..n_draws {
        let (full, _) = sampler.sample(&x_red, &[], &mut r).expect("restore");
        let (con, _) = g.constrain_generic::<f64>(&full, &[]).expect("constrain");
        for j in 0..5 {
            assert!(
                con[j] < con[j + 1],
                "cutpoints not strictly ordered: {con:?}"
            );
        }
        for j in 0..4 {
            means[j] += con[j + 1];
        }
    }
    let nf = f64::from(n_draws);
    let lo = -1.5_f64;
    let width = 4.0_f64;
    for j in 0..4 {
        let emp = means[j] / nf;
        let exact = lo + width * f64::from(u32::try_from(j + 1).unwrap()) / 5.0;
        assert!(
            (emp - exact).abs() < 0.05,
            "flat ordinal mean[{j}]: emp={emp}, exact={exact}"
        );
    }
}

// ------------------------------------------------------------------------------------
// Wiener walls: min rt is shared only by structurally equal ndt expressions (S15)
// ------------------------------------------------------------------------------------

#[test]
fn wiener_walls_share_min_rt_only_for_equal_ndt_expressions() {
    use numenomics_ir::planner::ChartStatus;
    use numenomics_ir::wiener::Boundary;

    let mut g = FactorGraph::new();
    let z = g.add_block("z", VarType::Continuous, &[2], true).unwrap();
    let zs = g.blocks()[z.0].con_offset;
    for i in 0..2 {
        g.add_factor(
            format!("z_prior[{i}]"),
            FactorKind::Normal,
            &[g.var(z, i), Expr::c(-1.0), Expr::c(1.0)],
        )
        .unwrap();
    }
    let wiener = |g: &mut FactorGraph, label: &str, rt: f64, ndt: Expr| {
        g.add_factor(
            label,
            FactorKind::WienerFirstPassage {
                rt,
                boundary: Boundary::Upper,
            },
            &[Expr::c(1.0), ndt, Expr::c(0.5), Expr::c(0.3)],
        )
        .unwrap();
    };
    // Person 0: `exp(z0) < 2` and `exp(z0 - 2) < 1`, i.e. z0 < ln 2 (the second is looser).
    // Sharing `min rt = 1` across them would chart `exp(z0) < 1` and cut z0 in (0, ln 2).
    let (z0, z1) = (g.var(z, 0), g.var(z, 1));
    wiener(&mut g, "w0a", 2.0, z0.clone().exp());
    wiener(&mut g, "w0b", 1.0, (z0 - Expr::c(2.0)).exp());
    // Person 1: one expression, two trials -> one wall at min rt = 1.2, charted.
    wiener(&mut g, "w1a", 1.5, z1.clone().exp());
    wiener(&mut g, "w1b", 1.2, z1.exp());

    let plan = compile(&g, &PlannerConfig::default()).unwrap();
    let walls_of = |slot: usize| {
        plan.walls
            .iter()
            .filter(|w| w.ndt_slots == vec![slot])
            .collect::<Vec<_>>()
    };
    let w0 = walls_of(zs);
    assert_eq!(w0.len(), 2, "{:#?}", plan.walls);
    let mut rts: Vec<f64> = w0.iter().map(|w| w.min_rt).collect();
    rts.sort_by(f64::total_cmp);
    assert_eq!(rts, vec![1.0, 2.0]);
    assert!(
        w0.iter()
            .all(|w| matches!(w.status, ChartStatus::MetadataOnly { .. })),
        "a coordinate bounded by two different walls must not be charted: {w0:#?}"
    );
    let w1 = walls_of(zs + 1);
    assert_eq!(w1.len(), 1);
    assert_eq!(w1[0].min_rt, 1.2);
    assert_eq!(w1[0].n_trials, 2);
    assert!(matches!(w1[0].status, ChartStatus::Applied { .. }));
    // z0 = ln 1.5 satisfies both person-0 constraints and keeps finite density: it is still
    // a free coordinate of the reduced graph (no chart cut it away).
    let red = plan.reduced();
    let names = red.coord_names();
    assert_eq!(red.dim(), 2, "{names:?}");
    assert_eq!(
        names.iter().filter(|n| n.starts_with("wall_chart")).count(),
        1,
        "only person 1 is charted: {names:?}"
    );
    let lp = g.eval_log_density(&[1.5f64.ln(), 0.0]).unwrap();
    assert!(lp.is_finite(), "valid point has finite density: {lp}");
}

#[test]
fn per_group_varying_sigma_gaussian_plate_hoists_and_collapses_exactly() {
    use numenomics_ir::{CompiledDensity, DensityScratch};

    let groups = 5usize;
    let group_sizes = [20usize, 35, 15, 40, 25];
    let total_obs: usize = group_sizes.iter().sum();
    let mut r = rng(2026);

    let mut g = FactorGraph::new();
    let mu = g
        .add_block("mu", VarType::Continuous, &[groups], false)
        .unwrap();
    let sigma = g
        .add_block(
            "sigma",
            VarType::Constrained(SupportConstraint::LowerBound(0.0)),
            &[groups],
            false,
        )
        .unwrap();
    for j in 0..groups {
        g.add_factor(
            format!("mu_prior[{j}]"),
            FactorKind::Normal,
            &[g.var(mu, j), Expr::c(0.0), Expr::c(2.0)],
        )
        .unwrap();
        g.add_factor(
            format!("sigma_prior[{j}]"),
            FactorKind::LogNormal,
            &[g.var(sigma, j), Expr::c(0.0), Expr::c(0.5)],
        )
        .unwrap();
        for k in 0..group_sizes[j] {
            let y = 0.5 * j as f64 + 1.3 * r.normal_f64();
            g.add_factor(
                format!("y[{j},{k}]"),
                FactorKind::Normal,
                &[Expr::c(y), g.var(mu, j), g.var(sigma, j)],
            )
            .unwrap();
        }
    }

    // 1. Hoisting alone (no Schur collapse) reduces O(N) Normal factors to O(G) and matches
    //    unhoisted density, gradient, finite differences, and CompiledDensity to < 1e-11.
    let hoist_only = compile(
        &g,
        &PlannerConfig {
            eliminate_gaussian: false,
            ..PlannerConfig::default()
        },
    )
    .unwrap();
    assert_eq!(hoist_only.summary.hoisted_rows, total_obs);
    assert_eq!(
        hoist_only.decisions_of(DecisionKind::Hoisted).count(),
        groups
    );
    let red = hoist_only.reduced();
    // 5 mu priors + 5 sigma priors + 5 hoisted Normal + 5 ss Expression = 20 (vs 145 original).
    assert_eq!(red.factors().len(), 4 * groups);

    let compiled = CompiledDensity::compile(red).unwrap();
    let mut scratch = DensityScratch::default();
    let d = g.dim();
    for scale in [0.2, 0.7, 1.3] {
        let theta: Vec<f64> = (0..d).map(|i| scale * (0.4 * i as f64 - 0.8)).collect();
        let mut g0 = vec![0.0; d];
        let mut g1 = vec![0.0; d];
        let mut gc = vec![0.0; d];
        let d0 = g.eval_log_density_grad(&theta, &mut g0).unwrap();
        let d1 = red.eval_log_density_grad(&theta, &mut g1).unwrap();
        let dc = compiled.log_density_grad(&theta, &mut gc, &mut scratch);
        assert_rel(d1, d0, 1e-11, "hoisted per-group Normal density");
        assert_rel(dc, d0, 1e-11, "compiled hoisted per-group Normal density");
        for i in 0..d {
            assert_rel(g1[i], g0[i], 1e-11, "hoisted per-group Normal grad");
            assert_rel(
                gc[i],
                g0[i],
                1e-11,
                "compiled hoisted per-group Normal grad",
            );
        }
        check_gradient(&|t| red.eval_log_density(t).unwrap(), &g1, &theta, 1e-6);
    }

    // 2. Full Stage-0 compile still eliminates `mu` via Schur collapse after hoisting.
    let full = compile(&g, &PlannerConfig::default()).unwrap();
    let full_unhoisted = compile(
        &g,
        &PlannerConfig {
            hoist_sufficient_statistics: false,
            ..PlannerConfig::default()
        },
    )
    .unwrap();
    assert_eq!(full.summary.reduced_dim, groups);
    assert_eq!(full_unhoisted.summary.reduced_dim, groups);
    for theta in [vec![0.0; groups], vec![-0.4, 0.2, 0.7, -0.9, 0.1]] {
        let lp_h = full.reduced().eval_log_density(&theta).unwrap();
        let lp_u = full_unhoisted.reduced().eval_log_density(&theta).unwrap();
        assert_rel(lp_h, lp_u, 1e-11, "hoisted vs unhoisted Schur marginal");
    }
}

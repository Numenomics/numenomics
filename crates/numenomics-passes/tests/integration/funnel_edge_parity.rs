//! Native `.num` lowering must expose the same funnel edges as an unguarded white-box lift.
//!
//! `fixtures/friends_dyadic_network.{num,stan}` are the two bake-off sources of one model;
//! the `.mir` is `stanc 2.40 --debug-mir` of the `.stan`, re-wrapped to shorten it. Stan MIR
//! lifts `a / b` as a bare quotient, native lowering adds domain guards around it.

use numenomics_ir::model_graph::TapeScratch;
use numenomics_ir::{AffinePeel, DensityScratch, ModelGraph};
use numenomics_model::Outcome;
use numenomics_passes::{
    BoundData, CompileOptions, ReducedPosterior, ReducedScratch, compile_plan,
};
use numenomics_syntax::{ModuleRegistry, compile_source};

const DYADIC_NUM: &str = include_str!("../fixtures/friends_dyadic_network.num");
const DYADIC_MIR: &str = include_str!("../fixtures/friends_dyadic_network.mir");

fn bind(src: &str, name: &str, data: &BoundData) -> ReducedPosterior {
    let model = compile_source(src, &ModuleRegistry::new(), Some(name)).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    ReducedPosterior::bind(plan, data).expect("bind")
}

fn native_graph(src: &str, name: &str, data: &BoundData) -> ModelGraph {
    bind(src, name, data)
        .build_model_graph(data, "num")
        .expect("native ModelGraph")
}

#[test]
#[allow(clippy::cast_precision_loss, clippy::cast_possible_wrap)]
fn friends_dyadic_network_native_edges_match_whitebox() {
    const H: usize = 13;
    const K: usize = H * (H - 1) / 2;
    const D: usize = 6 + 2 * H + 2 * K;

    // Any invertible peel does; the funnel lives in `u = A z + b`.
    let mut a = vec![0.0; D * D];
    for i in 0..D {
        a[i * D + i] = 1.2 + 0.05 * (i % 5) as f64;
        if i + 1 < D {
            a[(i + 1) * D + i] = 0.15;
            a[i * D + i + 1] = 0.07;
        }
    }
    let b: Vec<f64> = (0..D).map(|i| -0.25 + 0.1 * (i % 4) as f64).collect();
    let log_det = AffinePeel::new(a.clone(), b.clone(), D, "u")
        .expect("invertible")
        .log_abs_det_a;
    let (hh_a, hh_b): (Vec<i64>, Vec<i64>) = (1..=H as i64)
        .flat_map(|i| (i + 1..=H as i64).map(move |j| (i, j)))
        .unzip();
    let y_ab: Vec<i64> = (0..K as i64).map(|k| (k * 7) % 5).collect();
    let y_ba: Vec<i64> = (0..K as i64).map(|k| (k * 3) % 4).collect();

    let rows: Vec<&[f64]> = a.chunks(D).collect();
    let json = format!(
        r#"{{"D":{D},"H":{H},"K":{K},"A":{rows:?},"b":{b:?},"log_abs_det_A":{log_det:?},
            "hh_a":{hh_a:?},"hh_b":{hh_b:?},"y_ab":{y_ab:?},"y_ba":{y_ba:?}}}"#
    );
    let whitebox = ModelGraph::from_stan_mir(DYADIC_MIR, None, &json).expect("Stan MIR lift");
    let data = BoundData::new()
        .with_dim("D", D)
        .with_reals("A", a)
        .with_reals("b", b)
        .with_reals("log_abs_det_A", vec![log_det])
        .with_ints("hh_a", hh_a)
        .with_ints("hh_b", hh_b)
        .with_ints("y_ab", y_ab)
        .with_ints("y_ba", y_ba);
    let native = native_graph(DYADIC_NUM, "friends_dyadic_network", &data);

    assert_eq!((native.dim, whitebox.dim), (D, D));
    assert_eq!(whitebox.funnel_edges.len(), 2 * H + 2 * K);
    assert_eq!(native.funnel_edges.len(), 182);

    let u: Vec<f64> = (0..D).map(|i| 0.3 * (i as f64 * 0.7).sin()).collect();
    let mut sc = TapeScratch::default();
    for (n, w) in native.funnel_edges.iter().zip(&whitebox.funnel_edges) {
        assert_eq!((n.child, &n.parents), (w.child, &w.parents));
        assert!(n.requires_affine_peel);
        let (xn, ln) = n.forward_scalar(&u, 0.7, &mut sc);
        let (xw, lw) = w.forward_scalar(&u, 0.7, &mut sc);
        assert!(
            (xn - xw).abs() < 1e-12 && (ln - lw).abs() < 1e-12,
            "child {}: ({xn}, {ln}) vs ({xw}, {lw})",
            n.child
        );
    }

    let lp = |mg: &ModelGraph| {
        mg.compile_peeled_density()
            .expect("peeled")
            .expect("compiles")
            .log_density(&u, &mut DensityScratch::default())
    };
    let (lp_native, lp_whitebox) = (lp(&native), lp(&whitebox));
    assert!(
        (lp_native - lp_whitebox).abs() < 1e-9 * lp_whitebox.abs().max(1.0),
        "{lp_native} vs {lp_whitebox}"
    );
}

/// Division-centered and guard-free spellings of `theta_j ~ N(mu, exp(log_tau) / 2)`.
#[test]
fn division_centered_funnels_match_guard_free_spelling() {
    let model = |prior: &str| {
        format!(
            r"
model divided[seq J = 5](y: real[J]) {{
    mu: real ~ normal(0, 2)
    log_tau: real ~ normal(0, 1)
    theta: real[J] ~ flat()
    plate j in J {{
        potential(theta) += {prior} + normal_lpdf(y[j], theta[j], 1.5)
    }}
}}
"
        )
    };
    let data = BoundData::new().with_reals("y", vec![0.3, -1.1, 0.8, 2.0, -0.4]);
    let edges = |prior: &str| native_graph(&model(prior), "divided", &data).funnel_edges;
    let u = [0.4, -0.6, 0.1, 0.2, 0.3, 0.4, 0.5];
    let mut sc = TapeScratch::default();

    let reference = edges("normal_lpdf(theta[j], mu, 0.5 * exp(log_tau))");
    assert_eq!(reference.len(), 5);
    for prior in [
        "normal_lpdf(theta[j], mu, exp(log_tau) / 2.0)",
        "normal_lpdf(theta[j], (2.0 * mu) / 2.0, exp(log_tau) / 2.0)",
        "(-0.5 * square((theta[j] - mu) / (0.5 * exp(log_tau))) - log_tau)",
        "(-0.5 * square((theta[j] - mu) / exp(log_tau) / 0.5) - log_tau)",
    ] {
        let got = edges(prior);
        assert_eq!(got.len(), reference.len(), "{prior}");
        for (g, r) in got.iter().zip(&reference) {
            assert_eq!((g.child, &g.parents), (r.child, &r.parents), "{prior}");
            let (xg, lg) = g.forward_scalar(&u, 0.7, &mut sc);
            let (xr, lr) = r.forward_scalar(&u, 0.7, &mut sc);
            assert!(
                (xg - xr).abs() < 1e-12 && (lg - lr).abs() < 1e-12,
                "{prior}: ({xg}, {lg}) vs ({xr}, {lr})"
            );
        }
    }
}

/// Finding the funnel must not widen the support of the density evaluated through it.
#[test]
fn native_division_guard_still_bounds_the_density() {
    let src = r"
model overflow[](y: real) {
    log_sd: real ~ normal(0, 1)
    x: real ~ flat()
    potential(x, log_sd) += -0.5 * square(x / exp(log_sd)) - log_sd
}
";
    let data = BoundData::new().with_reals("y", vec![0.0]);
    let post = bind(src, "overflow", &data);
    let mg = post.build_model_graph(&data, "num").expect("ModelGraph");
    assert_eq!(mg.funnel_edges.len(), 1);

    let density = mg.compile_density().expect("compiles");
    let mut cd = DensityScratch::default();
    let mut rs = ReducedScratch::default();
    assert!(density.log_density(&[0.4, 1.0], &mut cd).is_finite());
    assert!(matches!(
        post.eval_value(&[0.4, 1.0], &mut rs),
        Outcome::Finite(_)
    ));

    // `x / inf == 0`, so without the guard every term here would be finite.
    assert!(!density.log_density(&[800.0, 1.0], &mut cd).is_finite());
    assert!(!matches!(
        post.eval_value(&[800.0, 1.0], &mut rs),
        Outcome::Finite(_)
    ));
}

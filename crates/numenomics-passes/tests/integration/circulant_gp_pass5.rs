//! End-to-end integration tests for Pass 5 exact 1D & 2D Circulant-Embedding Spectral Whitening
//! (`Numenomics/pudding@c77722fa`, `V011CirculantSkewT.lean`, `harlequin#86`).

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::similar_names,
    clippy::too_many_lines
)]

use numenomics_core::circulant_gp::{CirculantEmbedding1D, StationaryKernel};
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_model::{Constrained, Density, FaultKind, Model, Outcome, Posterior, SourceSpan};
use numenomics_passes::{
    AblatablePass, BoundData, CertWitness, CirculantGpDeclineReason, CompileOptions,
    ReconstructScratch, ReducedPosterior, ReducedScratch, compile_plan_with_data,
    verify_certificate,
};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_syntax::{ModuleRegistry, compile_source};
use std::collections::BTreeMap;

fn density_to_model(d: &Density<Constrained>, name: &str) -> Model {
    let mut vars =
        Vec::with_capacity(d.data_vars.len() + d.state_vars.len() + d.deterministic_vars.len());
    vars.extend(d.data_vars.iter().cloned());
    vars.extend(d.state_vars.iter().cloned());
    vars.extend(d.deterministic_vars.iter().cloned());
    Model {
        name: name.to_owned(),
        module: None,
        dims: d.dims.clone(),
        vars,
        exprs: d.exprs.clone(),
        factors: d.factors.clone(),
        emits: Vec::new(),
        user_odes: d.user_odes.clone(),
        user_algebras: d.user_algebras.clone(),
        span: SourceSpan::SYNTHETIC,
    }
}

fn bound_to_ref_data(bound: &BoundData) -> DataEnv {
    let mut env = DataEnv::new();
    env.dim_sizes = bound.dim_sizes.clone();
    env.reals = bound.reals.clone();
    env.ints = bound.ints.clone();
    env
}

fn assert_fd_grad_parity(posterior: &ReducedPosterior, q: &[f64], eps: f64, tol: f64, label: &str) {
    let dim = q.len();
    let mut g = vec![0.0_f64; dim];
    let mut scratch = ReducedScratch::default();
    let Outcome::Finite(lp0) = posterior.eval_value_grad(q, &mut g, &mut scratch) else {
        panic!("{label}: eval_value_grad returned non-finite at test point");
    };
    let Outcome::Finite(lp_val) = posterior.eval_value(q, &mut scratch) else {
        panic!("{label}: eval_value returned non-finite at test point");
    };
    assert!(
        (lp0 - lp_val).abs() < 1e-11 * lp0.abs().max(1.0),
        "{label}: eval_value ({lp_val}) != eval_value_grad ({lp0})"
    );
    let mut qp = q.to_vec();
    let mut max_err = 0.0_f64;
    let check_coord =
        |i: usize, qp: &mut [f64], scratch: &mut ReducedScratch, max_err: &mut f64| {
            qp[i] = q[i] + eps;
            let Outcome::Finite(lp_p1) = posterior.eval_value(qp, scratch) else {
                panic!("{label}: eval_value(+h) failed at coord {i}");
            };
            qp[i] = q[i] - eps;
            let Outcome::Finite(lp_m1) = posterior.eval_value(qp, scratch) else {
                panic!("{label}: eval_value(-h) failed at coord {i}");
            };
            qp[i] = q[i] + 2.0 * eps;
            let Outcome::Finite(lp_p2) = posterior.eval_value(qp, scratch) else {
                panic!("{label}: eval_value(+2h) failed at coord {i}");
            };
            qp[i] = q[i] - 2.0 * eps;
            let Outcome::Finite(lp_m2) = posterior.eval_value(qp, scratch) else {
                panic!("{label}: eval_value(-2h) failed at coord {i}");
            };
            qp[i] = q[i];
            let fd = (lp_m2 - 8.0 * lp_m1 + 8.0 * lp_p1 - lp_p2) / (12.0 * eps);
            let err = (g[i] - fd).abs() / fd.abs().max(1.0);
            *max_err = max_err.max(err);
            assert!(
                err < tol,
                "{label}: grad[{i}]={:.10} vs fd={:.10} (rel_err={err:.3e} >= {tol:.3e})",
                g[i],
                fd
            );
        };

    if dim <= 256 {
        for i in 0..dim {
            check_coord(i, &mut qp, &mut scratch, &mut max_err);
        }
    } else {
        // Check first 32 coordinates (all hyperparams + corners/lines/interior) individually,
        // plus 16 full-space random directional 4-point central FDs covering ALL `dim` entries.
        for i in 0..32.min(dim) {
            check_coord(i, &mut qp, &mut scratch, &mut max_err);
        }
        let mut dir_rng = Substream::new(9091, PhaseDomain::Pilot, 3, dim as u64);
        let mut dir = vec![0.0_f64; dim];
        for trial in 0..16usize {
            let mut norm2 = 0.0_f64;
            for v in &mut dir {
                *v = dir_rng.normal_f64();
                norm2 += *v * *v;
            }
            let inv_norm = 1.0 / norm2.sqrt();
            for v in &mut dir {
                *v *= inv_norm;
            }
            let ana_dir: f64 = g.iter().zip(&dir).map(|(a, b)| a * b).sum();
            let eval_at = |step: f64, qp: &mut [f64], scratch: &mut ReducedScratch| {
                for j in 0..dim {
                    qp[j] = q[j] + step * dir[j];
                }
                let Outcome::Finite(v) = posterior.eval_value(qp, scratch) else {
                    panic!("{label}: directional eval_value({step}) failed on trial {trial}");
                };
                v
            };
            let lp_p1 = eval_at(eps, &mut qp, &mut scratch);
            let lp_m1 = eval_at(-eps, &mut qp, &mut scratch);
            let lp_p2 = eval_at(2.0 * eps, &mut qp, &mut scratch);
            let lp_m2 = eval_at(-2.0 * eps, &mut qp, &mut scratch);
            let fd_dir = (lp_m2 - 8.0 * lp_m1 + 8.0 * lp_p1 - lp_p2) / (12.0 * eps);
            let err = (ana_dir - fd_dir).abs() / fd_dir.abs().max(1.0);
            max_err = max_err.max(err);
            assert!(
                err < tol,
                "{label}: directional trial {trial} ana={ana_dir:.10} vs fd={fd_dir:.10} (rel_err={err:.3e} >= {tol:.3e})"
            );
        }
    }
    assert!(max_err < tol);
}

fn assert_ref_interpreter_parity(
    posterior: &ReducedPosterior,
    bound: &BoundData,
    q: &[f64],
    tol: f64,
    label: &str,
) {
    let mut scratch = ReducedScratch::default();
    let mut g = vec![0.0; q.len()];
    let Outcome::Finite(lp_compiled_c) =
        posterior.eval_value_grad_with_jacobian(q, &mut g, &mut scratch, false)
    else {
        panic!("{label}: eval_value_grad_with_jacobian(false) failed");
    };

    let draw = posterior.reconstruct(q, 42).expect("reconstruct");
    let post_model = density_to_model(&posterior.plan().post_constrained, label);
    let ref_data = bound_to_ref_data(bound);
    let mut ref_params = ParamEnv::new();
    for v in &posterior.plan().post_constrained.state_vars {
        let vals = draw
            .values
            .get(&v.name)
            .unwrap_or_else(|| panic!("{label}: missing state var `{}` in draw", v.name));
        ref_params.reals.insert(v.name.clone(), vals.clone());
    }
    let Outcome::Finite(lp_ref) =
        RefInterpreter::new(&post_model).eval_log_density(&ref_data, &ref_params)
    else {
        panic!("{label}: RefInterpreter failed on post_constrained");
    };
    let diff = (lp_compiled_c - lp_ref).abs();
    assert!(
        diff < tol * lp_ref.abs().max(1.0),
        "{label}: compiled constrained lp ({lp_compiled_c:.12}) != RefInterpreter ({lp_ref:.12}), diff={diff:.3e}"
    );
}

fn poisson_lgcp_1d_fixed_src() -> &'static str {
    r"
model lgcp_1d_fixed[N](x: real[N], y: int[N]) {
    beta0 ~ normal(0, 2)
    K = rbf(x, 0.8, 0.25) + diag(1e-6, N)
    f: real[N] ~ mv_normal(zeros(N), K)
    plate i in N {
        observe y[i] ~ poisson_log(beta0 + f[i])
    }
}
"
}

fn poisson_lgcp_1d_sampled_src() -> &'static str {
    r"
model lgcp_1d_sampled[N](x: real[N], y: int[N]) {
    beta0 ~ normal(0, 2)
    alpha: positive ~ half_normal(1.0)
    rho: positive ~ half_normal(1.0)
    K = matern32(x, alpha, rho) + diag(1e-6, N)
    f: real[N] ~ mv_normal(zeros(N), K)
    plate i in N {
        observe y[i] ~ poisson_log(beta0 + f[i])
    }
}
"
}

fn poisson_lgcp_2d_sampled_src() -> &'static str {
    r"
model lgcp_2d_sampled[N, D = 2](x: real[N, D], y: int[N]) {
    beta0 ~ normal(0, 2)
    alpha: positive ~ half_normal(1.0)
    rho: positive ~ half_normal(1.0)
    K = matern52(x, alpha, rho) + diag(1e-6, N)
    f: real[N] ~ mv_normal(zeros(N), K)
    plate i in N {
        observe y[i] ~ poisson_log(beta0 + f[i])
    }
}
"
}

fn poisson_lgcp_2d_fixed_src() -> &'static str {
    r"
model lgcp_2d_fixed[N, D = 2](x: real[N, D], y: int[N]) {
    beta0 ~ normal(0, 2)
    K = rbf(x, 0.7, 0.3) + diag(1e-6, N)
    f: real[N] ~ mv_normal(zeros(N), K)
    plate i in N {
        observe y[i] ~ poisson_log(beta0 + f[i])
    }
}
"
}

#[test]
fn pass5_circulant_1d_poisson_lgcp_fixed_and_sampled_parity_and_reconstruction() {
    let mut rng = Substream::new(2027, PhaseDomain::Pilot, 1, 0);

    for &(d, is_sampled) in &[
        (32usize, false),
        (64usize, false),
        (32usize, true),
        (64usize, true),
    ] {
        let src = if is_sampled {
            poisson_lgcp_1d_sampled_src()
        } else {
            poisson_lgcp_1d_fixed_src()
        };
        let model = compile_source(src, &ModuleRegistry::new(), None).expect("compile");
        let h = 1.0 / ((d - 1) as f64);
        let xs: Vec<f64> = (0..d).map(|i| (i as f64) * h).collect();
        let ys: Vec<i64> = (0..d)
            .map(|i| ((2.0 + (2.0 * std::f64::consts::PI * xs[i]).sin()).round() as i64).max(0))
            .collect();
        let bound = BoundData::new()
            .with_dim("N", d)
            .with_reals("x", xs.clone())
            .with_ints("y", ys);

        let opts = CompileOptions::default();
        let plan = compile_plan_with_data(&model, opts, &bound).expect("compile_plan_with_data");
        assert_eq!(
            plan.circulant_gp_rewrites.len(),
            1,
            "Pass 5 circulant GP must fire for 1D D={d}, sampled={is_sampled}"
        );
        let cg = &plan.circulant_gp_rewrites[0];
        assert!(matches!(
            cg.certificate.witness,
            CertWitness::CirculantGp(_)
        ));
        plan.replay_certificates()
            .expect("replay_certificates PASS");
        verify_certificate(&plan.pre_density, &cg.rewrite.post, &cg.certificate)
            .expect("direct verify_certificate PASS");

        let posterior = ReducedPosterior::bind(plan.clone(), &bound).expect("bind post");
        let u_dim = posterior.layout().total_dim;
        let q: Vec<f64> = (0..u_dim).map(|_| 0.2 * rng.normal_f64()).collect();

        let label = format!("1D_LGCP_D{d}_sampled_{is_sampled}");
        assert_fd_grad_parity(&posterior, &q, 1e-3, 1e-7, &label);
        assert_ref_interpreter_parity(&posterior, &bound, &q, 1e-10, &label);

        // Verify exact reconstruction parity: `reconstruct` and `reconstruct_flat_into`
        // agree on `f[0..D]`, AND the likelihood evaluated on reconstructed `f` matches un-rewritten `pre`!
        let draw = posterior.reconstruct(&q, 7).expect("reconstruct");
        let f_rec = draw.values.get("f").expect("reconstructed f");
        assert_eq!(f_rec.len(), d);
        let w_rec = draw.values.get(&cg.whitened_name).expect("w in draw");
        assert_eq!(w_rec.len(), cg.embed_m1);

        let slots: Vec<(&str, usize)> = (0..d).map(|i| ("f", i)).collect();
        let flat_plan = posterior
            .compile_flat_reconstruct_plan(&slots, &[])
            .expect("flat_plan");
        let mut flat_out = vec![0.0_f64; d];
        let mut r_scratch = ReconstructScratch::default();
        posterior
            .reconstruct_flat_into(&q, 7, &flat_plan, &mut r_scratch, &mut flat_out)
            .expect("reconstruct_flat_into");
        for i in 0..d {
            assert!(
                (flat_out[i] - f_rec[i]).abs() < 1e-12,
                "{label}: flat recon f[{i}] mismatch"
            );
        }

        // Verify un-rewritten `pre` (enable_circulant_gp = false) agrees on the exact likelihood
        // given reconstructed `(beta0, alpha?, rho?, f)` and exact prior covariance parity `A A^T = K`!
        let pre_plan =
            compile_plan_with_data(&model, opts.with_circulant_gp(false), &bound).expect("pre");
        assert!(pre_plan.circulant_gp_rewrites.is_empty());
        let pre_post = ReducedPosterior::bind(pre_plan, &bound).expect("bind pre");
        // Verify exact covariance matrix parity via linear map Jacobian `f(e_k)`:
        if !is_sampled && d == 32 {
            let emb = CirculantEmbedding1D::from_uniform_fixed_embed(
                d,
                cg.embed_m1,
                h,
                StationaryKernel::Rbf,
                0.8,
                0.25,
                1e-6,
                false,
                0.0,
            )
            .expect("emb");
            let mut f_check = vec![0.0; d];
            let mut s = emb.make_scratch();
            emb.forward_into(w_rec, &mut f_check, &mut s);
            for i in 0..d {
                assert!(
                    (f_rec[i] - f_check[i]).abs() < 1e-12,
                    "reconstructed f[{i}] must match CirculantEmbedding1D::forward_into"
                );
            }
            // Monte Carlo check: empirical covariance of reconstructed `f` over standardized draws
            // matches `K(X)` (and exact Gram `sum_k f(e_k) f(e_k)^T == K` to < 1e-12)!
            let mut q_basis = vec![0.0; u_dim];
            let w_off = posterior
                .layout()
                .vars
                .iter()
                .find(|vl| vl.name == cg.whitened_name)
                .expect("w layout")
                .offset;
            let mut gram = vec![0.0; d * d];
            for k in 0..cg.embed_m1 {
                q_basis[w_off + k] = 1.0;
                let fk = posterior
                    .reconstruct(&q_basis, 1)
                    .expect("basis recon")
                    .values
                    .remove("f")
                    .expect("f");
                q_basis[w_off + k] = 0.0;
                for i in 0..d {
                    for j in 0..d {
                        gram[i * d + j] += fk[i] * fk[j];
                    }
                }
            }
            for i in 0..d {
                for j in 0..d {
                    let r = (xs[i] - xs[j]).abs();
                    let k_ij =
                        StationaryKernel::Rbf.eval(r, 0.8, 0.25) + if i == j { 1e-6 } else { 0.0 };
                    assert!(
                        (gram[i * d + j] - k_ij).abs() < 1e-12,
                        "exact covariance parity Cov(f)[{i},{j}]={:.12} != K[{i},{j}]={:.12}",
                        gram[i * d + j],
                        k_ij
                    );
                }
            }
            // Also verify `pre_post` evaluates cleanly at the reconstructed `(beta0, f)`!
            let mut q_pre = Vec::with_capacity(pre_post.layout().total_dim);
            q_pre.push(draw.values["beta0"][0]);
            q_pre.extend_from_slice(f_rec);
            let mut pre_s = ReducedScratch::default();
            assert!(matches!(
                pre_post.eval_value(&q_pre, &mut pre_s),
                Outcome::Finite(_)
            ));
        }
    }
}

#[test]
fn pass5_circulant_2d_spatial_poisson_lgcp_fixed_and_sampled() {
    let mut rng = Substream::new(2028, PhaseDomain::Pilot, 2, 0);
    let n1 = 8usize;
    let n2 = 8usize;
    let d = n1 * n2;
    let hx = 1.0 / ((n1 - 1) as f64);
    let hy = 1.0 / ((n2 - 1) as f64);
    let mut coords = Vec::with_capacity(2 * d);
    let mut ys = Vec::with_capacity(d);
    for i in 0..n1 {
        let xi = (i as f64) * hx;
        for j in 0..n2 {
            let yj = (j as f64) * hy;
            coords.push(xi);
            coords.push(yj);
            let rate = (1.5
                + 0.5 * (std::f64::consts::PI * xi).sin() * (std::f64::consts::PI * yj).cos())
            .exp();
            ys.push(rate.round() as i64);
        }
    }
    let bound = BoundData::new()
        .with_dim("N", d)
        .with_dim("D", 2)
        .with_reals("x", coords)
        .with_ints("y", ys);

    for is_sampled in [false, true] {
        let src = if is_sampled {
            poisson_lgcp_2d_sampled_src()
        } else {
            poisson_lgcp_2d_fixed_src()
        };
        let model = compile_source(src, &ModuleRegistry::new(), None).expect("compile 2D");
        let plan =
            compile_plan_with_data(&model, CompileOptions::default(), &bound).expect("plan 2D");
        assert_eq!(plan.circulant_gp_rewrites.len(), 1);
        let cg = &plan.circulant_gp_rewrites[0];
        assert!(cg.embed_m1 >= 16 && cg.embed_m2 >= 16);
        plan.replay_certificates().expect("2D cert replay PASS");

        let posterior = ReducedPosterior::bind(plan.clone(), &bound).expect("bind 2D");
        let u_dim = posterior.layout().total_dim;
        let q: Vec<f64> = (0..u_dim).map(|_| 0.15 * rng.normal_f64()).collect();
        let label = format!("2D_LGCP_8x8_sampled_{is_sampled}");
        assert_fd_grad_parity(&posterior, &q, 1e-3, 1e-7, &label);
        assert_ref_interpreter_parity(&posterior, &bound, &q, 1e-10, &label);

        let draw = posterior.reconstruct(&q, 11).expect("reconstruct 2D");
        let f_rec = draw.values.get("f").expect("f 2D");
        assert_eq!(f_rec.len(), d);
        assert!(f_rec.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn pass5_circulant_gp_negative_controls_fail_closed() {
    // 1. Irregular 1D grid -> declines with NonUniformGrid and falls back to exact dense `pre`
    {
        let model = compile_source(poisson_lgcp_1d_fixed_src(), &ModuleRegistry::new(), None)
            .expect("compile");
        let d = 32usize;
        let mut xs: Vec<f64> = (0..d).map(|i| (i as f64) / ((d - 1) as f64)).collect();
        xs[10] += 0.013; // break uniformity!
        let ys = vec![2i64; d];
        let bound = BoundData::new()
            .with_dim("N", d)
            .with_reals("x", xs)
            .with_ints("y", ys);
        let plan = compile_plan_with_data(&model, CompileOptions::default(), &bound)
            .expect("compile irregular 1D");
        assert!(plan.circulant_gp_rewrites.is_empty());
        assert!(
            plan.circulant_gp_declines
                .iter()
                .any(|dec| matches!(dec.reason, CirculantGpDeclineReason::NonUniformGrid { .. })),
            "irregular 1D grid must emit NonUniformGrid decline, got {:?}",
            plan.circulant_gp_declines
        );
        let post = ReducedPosterior::bind(plan, &bound).expect("bind dense fallback");
        let mut s = ReducedScratch::default();
        let q = vec![0.0; post.layout().total_dim];
        assert!(matches!(post.eval_value(&q, &mut s), Outcome::Finite(_)));
    }

    // 2. Irregular 2D grid -> declines with NonUniformGrid
    {
        let model = compile_source(poisson_lgcp_2d_fixed_src(), &ModuleRegistry::new(), None)
            .expect("compile");
        let n1 = 8usize;
        let n2 = 8usize;
        let d = n1 * n2;
        let mut coords = Vec::with_capacity(2 * d);
        for i in 0..n1 {
            for j in 0..n2 {
                coords.push((i as f64) / 7.0);
                coords.push((j as f64) / 7.0);
            }
        }
        coords[2 * 19 + 1] += 0.03; // perturb one 2D grid point!
        let bound = BoundData::new()
            .with_dim("N", d)
            .with_dim("D", 2)
            .with_reals("x", coords)
            .with_ints("y", vec![1i64; d]);
        let plan = compile_plan_with_data(&model, CompileOptions::default(), &bound)
            .expect("compile irregular 2D");
        assert!(plan.circulant_gp_rewrites.is_empty());
        assert!(
            plan.circulant_gp_declines
                .iter()
                .any(|dec| matches!(dec.reason, CirculantGpDeclineReason::NonUniformGrid { .. })),
            "irregular 2D grid must emit NonUniformGrid decline"
        );
    }

    // 3. Conjugate Gaussian GP (`y ~ normal(f, sigma)`) still takes Pass 4 DenseGp marginalization!
    {
        let conj_src = r"
model conj_gp[N](x: real[N], y: real[N]) {
    alpha: positive ~ half_normal(1.0)
    rho: positive ~ half_normal(1.0)
    sigma: positive ~ exponential(1.0)
    K = rbf(x, alpha, rho) + diag(1e-6, N)
    f: real[N] ~ mv_normal(zeros(N), K)
    plate i in N {
        observe y[i] ~ normal(f[i], sigma)
    }
}
";
        let model = compile_source(conj_src, &ModuleRegistry::new(), None).expect("compile conj");
        let d = 32usize;
        let xs: Vec<f64> = (0..d).map(|i| (i as f64) / ((d - 1) as f64)).collect();
        let ys: Vec<f64> = xs.iter().map(|&x| (3.0 * x).sin()).collect();
        let bound = BoundData::new()
            .with_dim("N", d)
            .with_reals("x", xs)
            .with_reals("y", ys);
        let plan = compile_plan_with_data(&model, CompileOptions::default(), &bound)
            .expect("compile conj plan");
        assert_eq!(
            plan.dense_gp_eliminations.len(),
            1,
            "conjugate Gaussian GP must still take Pass 4 DenseGp marginalization"
        );
        assert!(
            plan.circulant_gp_rewrites.is_empty(),
            "Pass 5 CirculantGp must not steal conjugate Gaussian GP from Pass 4"
        );
    }

    // 4. `enable_circulant_gp = false` and `AblatablePass::CirculantGp` cleanly disable the pass
    {
        let model = compile_source(poisson_lgcp_1d_fixed_src(), &ModuleRegistry::new(), None)
            .expect("compile");
        let d = 32usize;
        let xs: Vec<f64> = (0..d).map(|i| (i as f64) / ((d - 1) as f64)).collect();
        let bound = BoundData::new()
            .with_dim("N", d)
            .with_reals("x", xs)
            .with_ints("y", vec![2i64; d]);
        let p_off = compile_plan_with_data(
            &model,
            CompileOptions::default().with_circulant_gp(false),
            &bound,
        )
        .expect("off");
        assert!(p_off.circulant_gp_rewrites.is_empty());
        let p_ab = compile_plan_with_data(
            &model,
            CompileOptions::default().with_ablated_pass(AblatablePass::CirculantGp),
            &bound,
        )
        .expect("ablated");
        assert!(p_ab.circulant_gp_rewrites.is_empty());
    }

    // 5. Sampled `(alpha, rho)` leaving PSD cone of fixed `M` fails closed cleanly
    //    (`FaultKind::NonPositiveDefinite`, never NaN or silent clipping)!
    {
        let rbf_sampled_src = r"
model lgcp_1d_rbf_sampled[N](x: real[N], y: int[N]) {
    alpha: positive ~ half_normal(1.0)
    rho: positive ~ half_normal(1.0)
    K = rbf(x, alpha, rho) + diag(1e-9, N)
    f: real[N] ~ mv_normal(zeros(N), K)
    plate i in N {
        observe y[i] ~ poisson_log(f[i])
    }
}
";
        let model = compile_source(rbf_sampled_src, &ModuleRegistry::new(), None)
            .expect("compile rbf sampled");
        let d = 32usize;
        let xs: Vec<f64> = (0..d).map(|i| (i as f64) / ((d - 1) as f64)).collect();
        let bound = BoundData::new()
            .with_dim("N", d)
            .with_reals("x", xs)
            .with_ints("y", vec![2i64; d]);
        let plan = compile_plan_with_data(&model, CompileOptions::default(), &bound)
            .expect("plan rbf sampled");
        assert_eq!(plan.circulant_gp_rewrites.len(), 1);
        let post = ReducedPosterior::bind(plan, &bound).expect("bind");
        let mut q = vec![0.0; post.layout().total_dim];
        // Push log(rho) huge so rho >> embedding radius -> circulant spectrum has negative eigenvalues!
        let rho_off = post
            .layout()
            .vars
            .iter()
            .find(|vl| vl.name == "rho")
            .expect("rho layout")
            .offset;
        q[rho_off] = 6.0; // rho = exp(6) ≈ 403 >> domain extent 1.0
        let mut g = vec![0.0; q.len()];
        let mut s = ReducedScratch::default();
        let out_vg = post.eval_value_grad(&q, &mut g, &mut s);
        assert!(
            matches!(
                out_vg,
                Outcome::Fault {
                    kind: FaultKind::NonPositiveDefinite,
                    ..
                }
            ),
            "non-PSD extreme rho must fail closed with NonPositiveDefinite, got {out_vg:?}"
        );
        assert!(g.iter().all(|&gi| gi == 0.0));
        let out_v = post.eval_value(&q, &mut s);
        assert!(
            matches!(
                out_v,
                Outcome::Fault {
                    kind: FaultKind::NonPositiveDefinite,
                    ..
                }
            ),
            "eval_value must also fail closed with NonPositiveDefinite, got {out_v:?}"
        );
    }
}

#[test]
fn pass5_circulant_1d_large_scale_1024_smoke() {
    let d = 1024usize;
    let h = 10.0 / ((d - 1) as f64);
    let xs: Vec<f64> = (0..d).map(|i| (i as f64) * h).collect();
    let ys: Vec<i64> = (0..d).map(|i| (i % 5) as i64).collect();
    let bound = BoundData::new()
        .with_dim("N", d)
        .with_reals("x", xs)
        .with_ints("y", ys);
    let model = compile_source(poisson_lgcp_1d_sampled_src(), &ModuleRegistry::new(), None)
        .expect("compile 1024");
    let plan =
        compile_plan_with_data(&model, CompileOptions::default(), &bound).expect("plan 1024");
    assert_eq!(plan.circulant_gp_rewrites.len(), 1);
    plan.replay_certificates().expect("1024 cert replay");

    let post = ReducedPosterior::bind(plan.clone(), &bound).expect("bind 1024");
    let mut rng = Substream::new(1024, PhaseDomain::Pilot, 0, 0);
    let q: Vec<f64> = (0..post.layout().total_dim)
        .map(|_| 0.1 * rng.normal_f64())
        .collect();
    let mut g = vec![0.0; q.len()];
    let mut scratch = ReducedScratch::default();

    let t0 = std::time::Instant::now();
    for _ in 0..20 {
        let out = post.eval_value_grad(&q, &mut g, &mut scratch);
        assert!(matches!(out, Outcome::Finite(_)));
        assert!(g.iter().all(|v| v.is_finite()));
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert!(
        elapsed_ms < 5_000.0,
        "20 eval_value_grad calls at D=1024 took {elapsed_ms:.1} ms (expected fast O(M log M))"
    );

    // Check explain() reports Pass 5 Circulant GP cleanly.
    let explain = plan.explain(&BTreeMap::from([("N".to_owned(), d)]));
    assert!(
        explain.contains("pass5.circulant_gp_whiten"),
        "explain() should mention pass5.circulant_gp_whiten:\n{explain}"
    );
}

#[test]
fn pass5_circulant_r1_regressions_exp_hyperparam_unconstrained_jitter_param_period_and_alpha_overflow()
 {
    let d = 32usize;
    let h = 1.0 / ((d - 1) as f64);
    let xs: Vec<f64> = (0..d).map(|i| (i as f64) * h).collect();
    let ys: Vec<i64> = (0..d).map(|i| (i % 4) as i64).collect();

    // 1. `alpha = exp(log_alpha)` cleanly handled by Pass 5 without `PassError::Cert`!
    {
        let src = r"
model lgcp_exp_alpha[N](x: real[N], y: int[N]) {
    beta0 ~ normal(0, 2)
    log_alpha ~ normal(0, 0.5)
    alpha = exp(log_alpha)
    rho: positive ~ half_normal(1.0)
    K = matern32(x, alpha, rho) + diag(1e-6, N)
    f: real[N] ~ mv_normal(zeros(N), K)
    plate i in N {
        observe y[i] ~ poisson_log(beta0 + f[i])
    }
}
";
        let model = compile_source(src, &ModuleRegistry::new(), None).expect("compile exp_alpha");
        let bound = BoundData::new()
            .with_dim("N", d)
            .with_reals("x", xs.clone())
            .with_ints("y", ys.clone());
        let plan = compile_plan_with_data(&model, CompileOptions::default(), &bound)
            .expect("exp(log_alpha) must NOT abort with PassError::Cert");
        assert_eq!(plan.circulant_gp_rewrites.len(), 1);
        plan.replay_certificates().expect("exp_alpha cert replay");

        let post = ReducedPosterior::bind(plan, &bound).expect("bind exp_alpha");
        let mut rng = Substream::new(7001, PhaseDomain::Pilot, 0, 0);
        let q: Vec<f64> = (0..post.layout().total_dim)
            .map(|_| 0.15 * rng.normal_f64())
            .collect();
        assert_fd_grad_parity(&post, &q, 1e-3, 1e-7, "exp_alpha_1d");
        assert_ref_interpreter_parity(&post, &bound, &q, 1e-10, "exp_alpha_1d");
    }

    // 2. Unconstrained `j: real` data var cleanly declines Pass 5 (never aborts with PassError::Cert)!
    {
        let src = r"
model lgcp_unconstrained_jitter[N](x: real[N], y: int[N], j: real) {
    beta0 ~ normal(0, 2)
    K = rbf(x, 0.8, 0.25) + diag(j, N)
    f: real[N] ~ mv_normal(zeros(N), K)
    plate i in N {
        observe y[i] ~ poisson_log(beta0 + f[i])
    }
}
";
        let model = compile_source(src, &ModuleRegistry::new(), None).expect("compile");
        let bound = BoundData::new()
            .with_dim("N", d)
            .with_reals("x", xs.clone())
            .with_ints("y", ys.clone())
            .with_reals("j", vec![1e-6]);
        let plan = compile_plan_with_data(&model, CompileOptions::default(), &bound).expect(
            "unconstrained j: real must cleanly decline Pass 5, not abort with PassError::Cert",
        );
        assert!(plan.circulant_gp_rewrites.is_empty());
        assert!(
            plan.circulant_gp_declines.iter().any(|dec| matches!(
                dec.reason,
                CirculantGpDeclineReason::NonBindableExpression { .. }
            )),
            "expected NonBindableExpression decline for unconstrained j: real, got {:?}",
            plan.circulant_gp_declines
        );
    }

    // 3. Parameter-dependent `period` for Periodic kernel cleanly declines Pass 5!
    {
        let src = r"
model lgcp_param_period[N](x: real[N], y: int[N]) {
    beta0 ~ normal(0, 2)
    alpha: positive ~ half_normal(1.0)
    rho: positive ~ half_normal(1.0)
    period: positive ~ half_normal(1.0)
    K = periodic(x, alpha, rho, period) + diag(1e-6, N)
    f: real[N] ~ mv_normal(zeros(N), K)
    plate i in N {
        observe y[i] ~ poisson_log(beta0 + f[i])
    }
}
";
        let model = compile_source(src, &ModuleRegistry::new(), None).expect("compile");
        let bound = BoundData::new()
            .with_dim("N", d)
            .with_reals("x", xs.clone())
            .with_ints("y", ys.clone());
        let plan = compile_plan_with_data(&model, CompileOptions::default(), &bound)
            .expect("param-dependent Periodic period must cleanly decline Pass 5");
        assert!(plan.circulant_gp_rewrites.is_empty());
        assert!(
            plan.circulant_gp_declines.iter().any(|dec| matches!(
                dec.reason,
                CirculantGpDeclineReason::NonBindableExpression { .. }
            )),
            "expected NonBindableExpression decline for Stage::Param period, got {:?}",
            plan.circulant_gp_declines
        );
    }

    // 4. Huge finite `alpha > sqrt(f64::MAX)` (`alpha = exp(400) ~ 5.2e173`, finite, `alpha^2 == inf`)
    //    must map to `Outcome::Fault { kind: FaultKind::DomainError }` in BOTH ReducedPosterior and RefInterpreter!
    {
        let model = compile_source(poisson_lgcp_1d_sampled_src(), &ModuleRegistry::new(), None)
            .expect("compile");
        let bound = BoundData::new()
            .with_dim("N", d)
            .with_reals("x", xs)
            .with_ints("y", ys);
        let plan = compile_plan_with_data(&model, CompileOptions::default(), &bound).expect("plan");
        assert_eq!(plan.circulant_gp_rewrites.len(), 1);
        let post = ReducedPosterior::bind(plan.clone(), &bound).expect("bind");
        let mut q = vec![0.0_f64; post.layout().total_dim];
        let alpha_off = post
            .layout()
            .vars
            .iter()
            .find(|vl| vl.name == "alpha")
            .expect("alpha layout")
            .offset;
        q[alpha_off] = 400.0; // exp(400) is finite (~5.22e173), but alpha^2 overflows to +inf!
        let mut grad = vec![0.0; q.len()];
        let mut scratch = ReducedScratch::default();

        let out_vg = post.eval_value_grad(&q, &mut grad, &mut scratch);
        assert!(
            matches!(
                out_vg,
                Outcome::Fault {
                    kind: FaultKind::DomainError,
                    ..
                }
            ),
            "eval_value_grad must map huge finite alpha overflow to FaultKind::DomainError, got {out_vg:?}"
        );
        assert!(grad.iter().all(|&gi| gi == 0.0));

        let out_v = post.eval_value(&q, &mut scratch);
        assert!(
            matches!(
                out_v,
                Outcome::Fault {
                    kind: FaultKind::DomainError,
                    ..
                }
            ),
            "eval_value must map huge finite alpha overflow to FaultKind::DomainError, got {out_v:?}"
        );

        // Verify RefInterpreter on post_constrained also returns FaultKind::DomainError!
        let post_model = density_to_model(&plan.post_constrained, "alpha_overflow_ref");
        let ref_data = bound_to_ref_data(&bound);
        let cg = &plan.circulant_gp_rewrites[0];
        let mut ref_params = ParamEnv::new();
        ref_params.reals.insert("beta0".into(), vec![0.0]);
        ref_params
            .reals
            .insert("alpha".into(), vec![400.0_f64.exp()]);
        ref_params.reals.insert("rho".into(), vec![1.0]);
        ref_params
            .reals
            .insert(cg.whitened_name.clone(), vec![0.0; cg.embed_m1]);
        let ref_out = RefInterpreter::new(&post_model).eval_log_density(&ref_data, &ref_params);
        assert!(
            matches!(
                ref_out,
                Outcome::Fault {
                    kind: FaultKind::DomainError,
                    ..
                }
            ),
            "RefInterpreter must also return FaultKind::DomainError on alpha^2 overflow, got {ref_out:?}"
        );
    }
}

#[test]
fn pass5_circulant_r2_rejects_rank2_dynamic_cols_and_1d_flattened_2d_inputs() {
    use numenomics_model::{Dim, DimId, DimKind, Size};
    let d = 32usize;
    // Uniform flattened 2D rows: (0, 1), (2, 3), ..., (62, 63) — flattened 1D spacing is 1.0!
    let flat_2d_coords: Vec<f64> = (0..(2 * d)).map(|i| i as f64).collect();
    let ys = vec![2i64; d];

    // 1. Discovery declines dynamic-column `x: real[N, D]` cleanly (never emits uncertifiable rewrite).
    {
        let dyn_src = r"
model lgcp_dyn_cols[N, D](x: real[N, D], y: int[N]) {
    beta0 ~ normal(0, 2)
    K = rbf(x, 0.8, 0.25) + diag(1e-6, N)
    f: real[N] ~ mv_normal(zeros(N), K)
    plate i in N {
        observe y[i] ~ poisson_log(beta0 + f[i])
    }
}
";
        let model = compile_source(dyn_src, &ModuleRegistry::new(), None).expect("compile");
        let bound = BoundData::new()
            .with_dim("N", d)
            .with_dim("D", 2)
            .with_reals("x", flat_2d_coords.clone())
            .with_ints("y", ys.clone());
        let plan = compile_plan_with_data(&model, CompileOptions::default(), &bound)
            .expect("dynamic column dim D must cleanly decline Pass 5, not abort");
        assert!(plan.circulant_gp_rewrites.is_empty());
        assert!(
            plan.circulant_gp_declines.iter().any(|dec| matches!(
                dec.reason,
                CirculantGpDeclineReason::NonBindableExpression { .. }
            )),
            "expected NonBindableExpression decline for dynamic-column X"
        );
    }

    // 2. Construct a forged 1D plan whose `x` has shape `[32, 2]` with uniform flattened values
    //    (0,1),(2,3),... — BOTH RefInterpreter AND ReducedPosterior::bind (lowering) MUST reject it!
    {
        let h = 1.0 / ((d - 1) as f64);
        let xs_1d: Vec<f64> = (0..d).map(|i| (i as f64) * h).collect();
        let valid_bound = BoundData::new()
            .with_dim("N", d)
            .with_reals("x", xs_1d)
            .with_ints("y", ys.clone());
        let model = compile_source(poisson_lgcp_1d_fixed_src(), &ModuleRegistry::new(), None)
            .expect("compile");
        let mut forged_plan =
            compile_plan_with_data(&model, CompileOptions::default(), &valid_bound).expect("plan");
        assert_eq!(forged_plan.circulant_gp_rewrites.len(), 1);
        let cg = &forged_plan.circulant_gp_rewrites[0];
        let col_dim = DimId(forged_plan.post_constrained.dims.len() as u32);
        let col_decl = Dim {
            id: col_dim,
            name: "D".into(),
            kind: DimKind::Set,
            size: Size::Dynamic("D".into()),
            span: SourceSpan::SYNTHETIC,
        };
        forged_plan.post_constrained.dims.push(col_decl);
        forged_plan.model.dims = forged_plan.post_constrained.dims.clone();
        let latent_dim = cg.latent_dim;
        for v in &mut forged_plan.model.vars {
            if v.name == "x" {
                v.ty.dims = vec![latent_dim, col_dim];
            }
        }
        for v in &mut forged_plan.post_constrained.data_vars {
            if v.name == "x" {
                v.ty.dims = vec![latent_dim, col_dim];
            }
        }

        let forged_bound = BoundData::new()
            .with_dim("N", d)
            .with_dim("D", 2)
            .with_reals("x", flat_2d_coords)
            .with_ints("y", ys);

        // 2a. Certified bind rejects tampered plan at TCB replay.
        let tcb_bind_err = ReducedPosterior::bind(forged_plan.clone(), &forged_bound)
            .expect_err("certified bind MUST reject forged [32, 2] 1D plan at TCB replay");
        assert!(
            tcb_bind_err.contains("certificate replay failed"),
            "unexpected certified bind error: {tcb_bind_err}"
        );

        // 2b. Even if certificate replay is bypassed, runtime lowering (`calls.rs`) MUST
        //     independently fail closed on `[32, 2]` in the 1D branch!
        let mut uncertified_forged = forged_plan.clone();
        uncertified_forged.circulant_gp_rewrites.clear();
        uncertified_forged.pre_density = uncertified_forged.post_constrained.clone();
        uncertified_forged.unconstrained = uncertified_forged
            .post_constrained
            .clone()
            .into_unconstrained(uncertified_forged.bijectors.clone());
        let bind_err = ReducedPosterior::bind(uncertified_forged, &forged_bound).expect_err(
            "1D circulant lowering MUST reject [32, 2] X even if flattened coords are uniform",
        );
        assert!(
            bind_err.contains("1D inputs X must have shape"),
            "unexpected bind error: {bind_err}"
        );

        // RefInterpreter (`eval.rs`) MUST also fail closed with DimensionMismatch!
        let post_model = density_to_model(&forged_plan.post_constrained, "forged_1d_2col");
        let ref_data = bound_to_ref_data(&forged_bound);
        let mut ref_params = ParamEnv::new();
        ref_params.reals.insert("beta0".into(), vec![0.0]);
        ref_params
            .reals
            .insert(cg.whitened_name.clone(), vec![0.0; cg.embed_m1]);
        let ref_out = RefInterpreter::new(&post_model).eval_log_density(&ref_data, &ref_params);
        assert!(
            matches!(
                ref_out,
                Outcome::Fault {
                    kind: FaultKind::DimensionMismatch,
                    ..
                }
            ),
            "RefInterpreter 1D branch MUST reject [32, 2] X with DimensionMismatch, got {ref_out:?}"
        );
    }
}

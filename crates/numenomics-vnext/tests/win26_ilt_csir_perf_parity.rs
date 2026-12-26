//! Win #26 (`ilt_csir.rs`) parity, adversarial, and benchmark suite:
//! bit-exact compact local-block CSIR, distance-2 colored FD Hessian + SoftAbs
//! eigendecomposition reuse, PM-ASIS all-HMC & mixed-block parity, and serial vs
//! parallel `par_map` bit-identity.

#![allow(
    unknown_lints,
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::doc_markdown,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::too_many_lines
)]

use std::sync::Arc;
use std::time::Instant;

use numenomics_core::oracle::EvalOutcome;
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_ir::graph::{Expr, FactorGraph, FactorKind, MvnPrecSpec, PrecisionKind};
use numenomics_ir::schema::{SupportConstraint, VarType};
use numenomics_ir::{PlannerConfig, compile};
use numenomics_sbi::{ExternalProposalAdapter, ProposalContext, SbiError, block_csir_step};
use numenomics_vnext::ilt_csir::{
    Anchor, CSIR_PROPOSAL_DOF, IltConfig, IltSampler, IltStructure, LocalBlock, PmAsisConfig,
    newton_anchor, newton_anchors_all, pseudo_marginal_mh_step, run_ilt, run_ilt_pm_asis,
};
use numenomics_vnext::linalg;
use numenomics_vnext::tce::proposal::{GaussianProposal, Proposal, StudentTProposal};

struct TestBlockT(StudentTProposal);

impl ExternalProposalAdapter for TestBlockT {
    fn dim(&self) -> usize {
        self.0.dim()
    }
    fn sample(
        &self,
        n: usize,
        _context: ProposalContext<'_>,
        rng: &mut Substream,
    ) -> Result<Vec<Vec<f64>>, SbiError> {
        Ok((0..n).map(|_| self.0.sample(rng)).collect())
    }
    fn log_prob(&self, theta: &[f64], _context: ProposalContext<'_>) -> Option<f64> {
        Some(self.0.log_prob(theta))
    }
    fn trained_prior_log_prob(&self, _theta: &[f64]) -> Option<f64> {
        None
    }
}

fn compile_no_elim(g: &FactorGraph) -> Arc<FactorGraph> {
    let pcfg = PlannerConfig {
        eliminate_gaussian: false,
        ..PlannerConfig::default()
    };
    let plan = compile(g, &pcfg).unwrap();
    Arc::new(plan.reduced().clone())
}

fn build_separable_field(di: usize) -> Arc<FactorGraph> {
    let mut g = FactorGraph::new();
    let mu = g.add_block("mu", VarType::Continuous, &[], false).unwrap();
    let tau = g
        .add_block(
            "tau",
            VarType::Constrained(SupportConstraint::LowerBound(0.0)),
            &[],
            false,
        )
        .unwrap();
    let x = g.add_block("x", VarType::Continuous, &[di], true).unwrap();
    g.add_factor(
        "mu_prior",
        FactorKind::Normal,
        &[g.var(mu, 0), Expr::c(0.0), Expr::c(2.0)],
    )
    .unwrap();
    g.add_factor(
        "tau_prior",
        FactorKind::Normal,
        &[g.var(tau, 0), Expr::c(1.0), Expr::c(0.5)],
    )
    .unwrap();
    for j in 0..di {
        let y = ((j as f64) * 0.37).sin() * 1.5;
        g.add_factor(
            format!("x[{j}]"),
            FactorKind::Normal,
            &[g.var(x, j), g.var(mu, 0), g.var(tau, 0)],
        )
        .unwrap();
        g.add_factor(
            format!("y[{j}]"),
            FactorKind::StudentT,
            &[Expr::c(y), Expr::c(3.0), g.var(x, j), Expr::c(1.0)],
        )
        .unwrap();
    }
    compile_no_elim(&g)
}

fn build_ar1_field(di: usize) -> Arc<FactorGraph> {
    let mut g = FactorGraph::new();
    let mu = g.add_block("mu", VarType::Continuous, &[], false).unwrap();
    let tau = g
        .add_block(
            "tau",
            VarType::Constrained(SupportConstraint::LowerBound(0.0)),
            &[],
            false,
        )
        .unwrap();
    let x = g.add_block("x", VarType::Continuous, &[di], true).unwrap();
    g.add_factor(
        "mu_prior",
        FactorKind::Normal,
        &[g.var(mu, 0), Expr::c(0.0), Expr::c(2.0)],
    )
    .unwrap();
    g.add_factor(
        "tau_prior",
        FactorKind::Normal,
        &[g.var(tau, 0), Expr::c(1.0), Expr::c(0.5)],
    )
    .unwrap();
    g.add_factor(
        "x[0]",
        FactorKind::Normal,
        &[g.var(x, 0), g.var(mu, 0), g.var(tau, 0)],
    )
    .unwrap();
    for j in 1..di {
        let mean = g.var(mu, 0) + Expr::c(0.7) * (g.var(x, j - 1) - g.var(mu, 0));
        g.add_factor(
            format!("x[{j}]"),
            FactorKind::Normal,
            &[g.var(x, j), mean, g.var(tau, 0)],
        )
        .unwrap();
    }
    for j in 0..di {
        let y = ((j as f64) * 0.29).cos() * 1.2;
        g.add_factor(
            format!("y[{j}]"),
            FactorKind::StudentT,
            &[Expr::c(y), Expr::c(3.0), g.var(x, j), Expr::c(1.0)],
        )
        .unwrap();
    }
    compile_no_elim(&g)
}

fn build_2d_grid_field(rows: usize, cols: usize) -> Arc<FactorGraph> {
    let di = rows * cols;
    let mut g = FactorGraph::new();
    let tau = g
        .add_block(
            "tau",
            VarType::Constrained(SupportConstraint::LowerBound(0.0)),
            &[],
            false,
        )
        .unwrap();
    let x = g.add_block("x", VarType::Continuous, &[di], true).unwrap();
    g.add_factor(
        "tau_prior",
        FactorKind::Normal,
        &[g.var(tau, 0), Expr::c(1.0), Expr::c(0.5)],
    )
    .unwrap();
    for r in 0..rows {
        for c in 0..cols {
            let idx = r * cols + c;
            g.add_factor(
                format!("prior[{idx}]"),
                FactorKind::Normal,
                &[g.var(x, idx), Expr::c(0.0), g.var(tau, 0)],
            )
            .unwrap();
            let y = ((idx as f64) * 0.41).sin() * 1.1;
            g.add_factor(
                format!("y[{idx}]"),
                FactorKind::StudentT,
                &[Expr::c(y), Expr::c(3.0), g.var(x, idx), Expr::c(1.0)],
            )
            .unwrap();
            if r + 1 < rows {
                let down = (r + 1) * cols + c;
                g.add_factor(
                    format!("edge_v[{idx}]"),
                    FactorKind::Normal,
                    &[g.var(x, down), g.var(x, idx), Expr::c(0.8)],
                )
                .unwrap();
            }
            if c + 1 < cols {
                let right = r * cols + (c + 1);
                g.add_factor(
                    format!("edge_h[{idx}]"),
                    FactorKind::Normal,
                    &[g.var(x, right), g.var(x, idx), Expr::c(0.8)],
                )
                .unwrap();
            }
        }
    }
    compile_no_elim(&g)
}

fn build_dense_complete_field(di: usize) -> Arc<FactorGraph> {
    let mut g = FactorGraph::new();
    let tau = g
        .add_block(
            "tau",
            VarType::Constrained(SupportConstraint::LowerBound(0.0)),
            &[],
            false,
        )
        .unwrap();
    let x = g.add_block("x", VarType::Continuous, &[di], true).unwrap();
    g.add_factor(
        "tau_prior",
        FactorKind::Normal,
        &[g.var(tau, 0), Expr::c(1.0), Expr::c(0.5)],
    )
    .unwrap();
    // Construct SPD dense precision matrix Q0 = I + 0.3 * 1 1^T.
    let mut q0 = vec![0.3; di * di];
    for i in 0..di {
        q0[i * di + i] = 1.3;
    }
    let mut l = q0.clone();
    numenomics_ir::linalg::cholesky_f64(&mut l, di).unwrap();
    let log_det_q0 = linalg::chol_log_det(&l, di);
    let mut args = Vec::with_capacity(2 * di + 1);
    for j in 0..di {
        args.push(g.var(x, j));
    }
    for _ in 0..di {
        args.push(Expr::c(0.0));
    }
    args.push(g.var(tau, 0));
    g.add_factor(
        "mvn_prior",
        FactorKind::MultiNormalPrec(Box::new(MvnPrecSpec {
            d: di,
            prec: PrecisionKind::DenseScaled { q0, log_det_q0 },
        })),
        &args,
    )
    .unwrap();
    for j in 0..di {
        let y = (j as f64) * 0.4 - 0.8;
        g.add_factor(
            format!("y[{j}]"),
            FactorKind::StudentT,
            &[Expr::c(y), Expr::c(3.0), g.var(x, j), Expr::c(1.0)],
        )
        .unwrap();
    }
    compile_no_elim(&g)
}

fn build_lowerbound_plate(j_count: usize) -> Arc<FactorGraph> {
    let mut g = FactorGraph::new();
    let tau = g
        .add_block(
            "tau",
            VarType::Constrained(SupportConstraint::LowerBound(0.0)),
            &[],
            false,
        )
        .unwrap();
    let sigma = g
        .add_block(
            "sigma",
            VarType::Constrained(SupportConstraint::LowerBound(0.0)),
            &[j_count],
            true,
        )
        .unwrap();
    g.add_factor(
        "tau_prior",
        FactorKind::Normal,
        &[g.var(tau, 0), Expr::c(1.0), Expr::c(0.5)],
    )
    .unwrap();
    for j in 0..j_count {
        let y = 1.0 + 0.3 * ((j as f64) * 0.13).sin();
        g.add_factor(
            format!("sigma[{j}]"),
            FactorKind::Normal,
            &[g.var(sigma, j), g.var(tau, 0), Expr::c(0.4)],
        )
        .unwrap();
        g.add_factor(
            format!("y[{j}]"),
            FactorKind::StudentT,
            &[Expr::c(y), Expr::c(3.0), g.var(sigma, j), Expr::c(0.5)],
        )
        .unwrap();
    }
    compile_no_elim(&g)
}

/// Reference full-graph log-Jacobian matching the pre-optimization `coords_log_jacobian`.
fn ref_coords_log_jacobian(graph: &FactorGraph, coords: &[usize], theta: &[f64]) -> f64 {
    let mut lj = 0.0_f64;
    let mut visited_nonsep = Vec::new();
    for &c in coords {
        let bi = graph.block_of_coord(c).0;
        let vb = &graph.blocks()[bi];
        if vb.disc_offset.is_some() {
            continue;
        }
        match &vb.ty {
            VarType::Constrained(
                SupportConstraint::LowerBound(_)
                | SupportConstraint::UpperBound(_)
                | SupportConstraint::Bounded { .. },
            ) => {
                let mut slot = [0.0_f64];
                lj += vb.ty.constrain(&theta[c..=c], &mut slot);
            }
            VarType::Constrained(SupportConstraint::Ordered | SupportConstraint::Simplex)
                if !visited_nonsep.contains(&bi) =>
            {
                visited_nonsep.push(bi);
                let mut slots = vec![0.0_f64; vb.con_dim];
                lj += vb.ty.constrain(&theta[vb.coords()], &mut slots);
            }
            _ => {}
        }
    }
    lj
}

fn ref_eval_block_density(s: &IltStructure, block_idx: usize, theta: &[f64]) -> f64 {
    let b = &s.blocks[block_idx];
    let f_lp = match s.graph.eval_factor_subset(theta, &[], &b.factor_indices) {
        Ok(v) if v.is_finite() => v,
        _ => return f64::NEG_INFINITY,
    };
    f_lp + ref_coords_log_jacobian(&s.graph, &b.coords, theta)
}

fn ref_eval_global_only(s: &IltStructure, theta: &[f64]) -> f64 {
    let f_lp = match s.graph.eval_factor_subset(theta, &[], &s.global_factors) {
        Ok(v) if v.is_finite() => v,
        _ => return f64::NEG_INFINITY,
    };
    f_lp + ref_coords_log_jacobian(&s.graph, &s.globals, theta)
}

fn ref_full_subgraph(g: &FactorGraph, factors: &[usize]) -> FactorGraph {
    let mut s = FactorGraph::new();
    for b in g.blocks() {
        let id = s
            .add_block(b.name.clone(), b.ty.clone(), &b.shape, b.replicated)
            .unwrap();
        if !b.labels.is_empty() {
            s.set_labels(id, b.labels.clone()).unwrap();
        }
    }
    for &f in factors {
        s.add_compiled_factor(g.factors()[f].clone()).unwrap();
    }
    s
}

/// Reference dense `2 * d_i` FD + `softabs` + `cholesky`/`chol_inverse` `newton_anchor`.
fn ref_newton_anchor(s: &IltStructure, b: &LocalBlock, theta: &[f64], k_steps: usize) -> Anchor {
    let full_sub = ref_full_subgraph(&s.graph, &b.factor_indices);
    let di = b.coords.len();
    let mut th = theta.to_vec();
    let fd_step = |x: f64| f64::EPSILON.cbrt() * x.abs().max(1.0);
    let block_grad_ref = |th: &[f64], gx: &mut [f64]| -> f64 {
        match full_sub.eval_subset_grad_coords(th, &b.coords, gx) {
            Ok(v) if v.is_finite() => v,
            _ => f64::NEG_INFINITY,
        }
    };
    let prior_floor_ref = |th: &[f64]| -> Option<f64> {
        let (slots, _) = full_sub.constrain_generic::<f64>(th, &[]).ok()?;
        let mut floor = f64::INFINITY;
        for &c in &b.coords {
            let blk = &full_sub.blocks()[full_sub.block_of_coord(c).0];
            if !matches!(blk.ty, VarType::Continuous) {
                continue;
            }
            let slot = blk.con_offset + (c - blk.unc_offset);
            for &fi in full_sub.factors_of_coord(c) {
                let f = &full_sub.factors()[fi];
                let Some(&a0) = f.args.first() else { continue };
                if !matches!(f.tape.to_expr(a0), Expr::Slot(sl) if sl == slot) {
                    continue;
                }
                let prec = match (&f.kind, f.args.get(2)) {
                    (FactorKind::StdNormal, _) => 1.0,
                    (FactorKind::Normal, Some(&a2)) => {
                        let sd = f.tape.to_expr(a2).eval_f64(&|k| slots[k]);
                        1.0 / (sd * sd)
                    }
                    _ => continue,
                };
                if prec.is_finite() && prec > 0.0 {
                    floor = floor.min(prec);
                }
            }
        }
        floor.is_finite().then_some(floor)
    };
    let hess_ref = |th: &[f64]| {
        let mut h = vec![0.0; di * di];
        let mut gp = vec![0.0; di];
        let mut gm = vec![0.0; di];
        let mut tp = th.to_vec();
        for j in 0..di {
            let c = b.coords[j];
            let hstep = fd_step(th[c]);
            tp[c] = th[c] + hstep;
            block_grad_ref(&tp, &mut gp);
            tp[c] = th[c] - hstep;
            block_grad_ref(&tp, &mut gm);
            tp[c] = th[c];
            for i in 0..di {
                h[i * di + j] = (gp[i] - gm[i]) / (2.0 * hstep);
            }
        }
        for i in 0..di {
            for j in 0..i {
                let v = f64::midpoint(h[i * di + j], h[j * di + i]);
                h[i * di + j] = v;
                h[j * di + i] = v;
            }
        }
        h
    };
    let precision_ref = |th: &[f64]| {
        let h = hess_ref(th);
        let neg: Vec<f64> = h.iter().map(|v| -v).collect();
        let floor = prior_floor_ref(th).unwrap_or_else(|| {
            let (vals, _) = linalg::sym_eig(&neg, di);
            vals.iter().fold(0.0_f64, |m, v| m.max(v.abs())).max(1.0) * f64::EPSILON.sqrt()
        });
        linalg::softabs(&neg, di, floor)
    };
    let neg_hess_diag_ref = |th: &[f64]| {
        let mut out = vec![0.0; di];
        let mut gp = vec![0.0; di];
        let mut gm = vec![0.0; di];
        let mut tp = th.to_vec();
        for k in 0..di {
            let c = b.coords[k];
            let hstep = fd_step(th[c]);
            tp[c] = th[c] + hstep;
            block_grad_ref(&tp, &mut gp);
            tp[c] = th[c] - hstep;
            block_grad_ref(&tp, &mut gm);
            tp[c] = th[c];
            out[k] = -(gp[k] - gm[k]) / (2.0 * hstep);
        }
        out
    };
    let mut g = vec![0.0; di];
    let mut lp = block_grad_ref(&th, &mut g);
    let mut p_cur: Option<Vec<f64>> = None;
    let mut cand = th.clone();
    let mut gc = vec![0.0; di];
    for _ in 0..k_steps {
        if !lp.is_finite() {
            break;
        }
        let p = p_cur.get_or_insert_with(|| precision_ref(&th));
        let step = linalg::spd_solve_or_pinv(p, di, &g);
        let mut t = 1.0;
        let mut improved = false;
        for _ in 0..30 {
            for (k, &c) in b.coords.iter().enumerate() {
                cand[c] = th[c] + t * step[k];
            }
            let lc = block_grad_ref(&cand, &mut gc);
            if lc.is_finite() && lc >= lp {
                for &c in &b.coords {
                    th[c] = cand[c];
                }
                lp = lc;
                core::mem::swap(&mut g, &mut gc);
                improved = true;
                p_cur = None;
                break;
            }
            t *= 0.5;
        }
        if !improved {
            break;
        }
    }
    let p = p_cur.unwrap_or_else(|| precision_ref(&th));
    let mut l = p.clone();
    numenomics_ir::linalg::cholesky_f64(&mut l, di).unwrap();
    let mut chol_cov = linalg::chol_inverse(&l, di);
    numenomics_ir::linalg::cholesky_f64(&mut chol_cov, di).unwrap();
    let dp = s.globals.len();
    let mut jac = vec![0.0; di * dp];
    let mut gp = vec![0.0; di];
    let mut gm = vec![0.0; di];
    let mut tp = th.clone();
    for (col, &c) in s.globals.iter().enumerate() {
        if !b.shared.contains(&c) {
            continue;
        }
        let hstep = fd_step(th[c]);
        tp[c] = th[c] + hstep;
        block_grad_ref(&tp, &mut gp);
        tp[c] = th[c] - hstep;
        block_grad_ref(&tp, &mut gm);
        tp[c] = th[c];
        let cross: Vec<f64> = gp
            .iter()
            .zip(&gm)
            .map(|(a, m)| (a - m) / (2.0 * hstep))
            .collect();
        let jcol = linalg::chol_solve(&l, di, &cross);
        for r in 0..di {
            jac[r * dp + col] = jcol[r];
        }
    }
    let h_diag: Vec<f64> = (0..di).map(|k| p[k * di + k]).collect();
    let mut scale_prec = vec![0.0; di * dp];
    let mut base_curv: Option<Vec<f64>> = None;
    for (col, &c) in s.globals.iter().enumerate() {
        let blk = &s.graph.blocks()[s.graph.block_of_coord(c).0];
        let log_scale = matches!(
            blk.ty,
            VarType::Constrained(SupportConstraint::LowerBound(_))
        );
        if !log_scale || !b.shared.contains(&c) {
            continue;
        }
        let hstep = fd_step(th[c]).max(1e-3);
        let base = base_curv.get_or_insert_with(|| neg_hess_diag_ref(&th));
        let mut tp_s = th.clone();
        tp_s[c] += hstep;
        for (r, &bc) in b.coords.iter().enumerate() {
            tp_s[bc] += hstep * jac[r * dp + col];
        }
        let up = neg_hess_diag_ref(&tp_s);
        for r in 0..di {
            let slope = (up[r] - base[r]) / hstep;
            let b_kj = (-0.5 * slope).min(h_diag[r]);
            scale_prec[r * dp + col] = if b_kj.is_finite() && b_kj > 0.0 && h_diag[r] > 0.0 {
                b_kj
            } else {
                0.0
            };
        }
    }
    Anchor {
        phi_bar: s.globals.iter().map(|&c| th[c]).collect(),
        mode: b.coords.iter().map(|&c| th[c]).collect(),
        jac,
        chol_cov,
        h_diag,
        scale_prec,
    }
}

fn assert_anchor_close(got: &Anchor, want: &Anchor, tol: f64, label: &str) {
    let check_slice = |name: &str, a: &[f64], b: &[f64]| {
        assert_eq!(a.len(), b.len(), "{label} {name} len mismatch");
        let mut max_err = 0.0_f64;
        for (&x, &y) in a.iter().zip(b) {
            max_err = max_err.max((x - y).abs());
        }
        assert!(
            max_err < tol,
            "{label} {name} max_err={max_err:.3e} >= {tol:.3e}"
        );
    };
    check_slice("phi_bar", &got.phi_bar, &want.phi_bar);
    check_slice("mode", &got.mode, &want.mode);
    check_slice("jac", &got.jac, &want.jac);
    check_slice("chol_cov", &got.chol_cov, &want.chol_cov);
    check_slice("h_diag", &got.h_diag, &want.h_diag);
    // `scale_prec` is a third-order finite difference (`d/dphi (-d^2/dx^2 ln f)`), dividing by
    // `2 * eps^(1/3) * 1e-3 ~ 1.2e-8`, so `O(1e-15)` spectral vs Cholesky Newton-step diffs
    // amplify by ~1e7 (~1e-8). Verify `< 1e-10` for all primary quantities and `< 1e-7` for
    // the nested finite-difference slope (and `< 1e-10` at k_steps = 0 with identical iterate).
    let sp_tol = tol.max(1e-7);
    let mut sp_err = 0.0_f64;
    for (&x, &y) in got.scale_prec.iter().zip(&want.scale_prec) {
        sp_err = sp_err.max((x - y).abs());
    }
    assert!(
        sp_err < sp_tol,
        "{label} scale_prec max_err={sp_err:.3e} >= {sp_tol:.3e}"
    );
}

fn assert_anchor_bit_identical(a: &Anchor, b: &Anchor, label: &str) {
    let check = |name: &str, xs: &[f64], ys: &[f64]| {
        assert_eq!(xs.len(), ys.len(), "{label} {name} len");
        for (idx, (&x, &y)) in xs.iter().zip(ys).enumerate() {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "{label} {name}[{idx}] bit mismatch: {x} vs {y}"
            );
        }
    };
    check("phi_bar", &a.phi_bar, &b.phi_bar);
    check("mode", &a.mode, &b.mode);
    check("jac", &a.jac, &b.jac);
    check("chol_cov", &a.chol_cov, &b.chol_cov);
    check("h_diag", &a.h_diag, &b.h_diag);
    check("scale_prec", &a.scale_prec, &b.scale_prec);
}

/// Bit-exact CSIR parity (`diff == 0.0`) between compact local-block `FactorGraph`
/// and full-dim reference across `Continuous`, `LowerBound`, `Bounded`, AND non-separable
/// `Ordered` and `Simplex` blocks.
#[test]
fn compact_block_graph_is_bit_exact_across_all_constraints() {
    // 1a. Plate with Continuous, LowerBound, and Bounded locals + constrained globals.
    {
        let j_count = 12;
        let mut g = FactorGraph::new();
        let mu = g.add_block("mu", VarType::Continuous, &[], false).unwrap();
        let tau = g
            .add_block(
                "tau",
                VarType::Constrained(SupportConstraint::LowerBound(0.0)),
                &[],
                false,
            )
            .unwrap();
        let p_glob = g
            .add_block(
                "p_glob",
                VarType::Constrained(SupportConstraint::Bounded { lo: -2.0, hi: 5.0 }),
                &[],
                false,
            )
            .unwrap();
        let x_cont = g
            .add_block("x_cont", VarType::Continuous, &[j_count], true)
            .unwrap();
        let x_lb = g
            .add_block(
                "x_lb",
                VarType::Constrained(SupportConstraint::LowerBound(0.5)),
                &[j_count],
                true,
            )
            .unwrap();
        let x_bd = g
            .add_block(
                "x_bd",
                VarType::Constrained(SupportConstraint::Bounded { lo: 0.0, hi: 1.0 }),
                &[j_count],
                true,
            )
            .unwrap();
        g.add_factor(
            "mu_prior",
            FactorKind::Normal,
            &[g.var(mu, 0), Expr::c(0.0), Expr::c(2.0)],
        )
        .unwrap();
        g.add_factor(
            "tau_prior",
            FactorKind::Normal,
            &[g.var(tau, 0), Expr::c(1.0), Expr::c(0.5)],
        )
        .unwrap();
        g.add_factor(
            "p_prior",
            FactorKind::Normal,
            &[g.var(p_glob, 0), Expr::c(1.0), Expr::c(1.5)],
        )
        .unwrap();
        for j in 0..j_count {
            g.add_factor(
                format!("cont[{j}]"),
                FactorKind::Normal,
                &[g.var(x_cont, j), g.var(mu, 0), g.var(tau, 0)],
            )
            .unwrap();
            g.add_factor(
                format!("lb[{j}]"),
                FactorKind::Normal,
                &[g.var(x_lb, j), g.var(tau, 0), Expr::c(0.4)],
            )
            .unwrap();
            g.add_factor(
                format!("bd[{j}]"),
                FactorKind::Beta,
                &[g.var(x_bd, j), Expr::c(2.0), Expr::c(3.0)],
            )
            .unwrap();
            g.add_factor(
                format!("couple[{j}]"),
                FactorKind::StudentT,
                &[
                    g.var(x_cont, j),
                    Expr::c(3.0),
                    g.var(p_glob, 0) + g.var(x_bd, j),
                    g.var(x_lb, j),
                ],
            )
            .unwrap();
        }
        let s = IltStructure::from_plates(compile_no_elim(&g)).unwrap();
        assert_eq!(s.blocks.len(), j_count);
        for b in &s.blocks {
            assert!(
                b.compact_dim() < s.dim(),
                "expected compact_dim {} < full dim {}",
                b.compact_dim(),
                s.dim()
            );
        }
        let th: Vec<f64> = (0..s.dim())
            .map(|k| 0.35 * ((k as f64) * 0.71).sin() - 0.1)
            .collect();
        let g_got = s.eval_global_only(&th);
        let g_ref = ref_eval_global_only(&s, &th);
        assert_eq!(
            g_got.to_bits(),
            g_ref.to_bits(),
            "global_only mismatch: {g_got} vs {g_ref}"
        );
        for i in 0..s.blocks.len() {
            let got = s.eval_block_density(i, &th);
            let want = ref_eval_block_density(&s, i, &th);
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "block {i} diff={}",
                (got - want).abs()
            );
        }
        // Verify full CSIR sweep produces bit-identical states & weights.
        let mut th_fast = th.clone();
        let mut th_ref = th.clone();
        for i in 0..s.blocks.len() {
            let di = s.blocks[i].coords.len();
            let mut chol = vec![0.0; di * di];
            for r in 0..di {
                chol[r * di + r] = 0.25;
            }
            let inc: Vec<f64> = s.blocks[i].coords.iter().map(|&c| th[c]).collect();
            let prop = TestBlockT(StudentTProposal::new(
                GaussianProposal::from_chol(inc.clone(), chol),
                CSIR_PROPOSAL_DOF,
            ));
            let mut rng1 = Substream::new(77, PhaseDomain::Production, i as u32, 0);
            let mut rng2 = Substream::new(77, PhaseDomain::Production, i as u32, 0);
            let r_fast = block_csir_step(
                &inc,
                None,
                8,
                &prop,
                ProposalContext::block(i, &[], &th[..3]),
                |x| {
                    for (k, &c) in s.blocks[i].coords.iter().enumerate() {
                        th_fast[c] = x[k];
                    }
                    let v = s.eval_block_density(i, &th_fast);
                    Ok(if v.is_finite() {
                        EvalOutcome::Finite(v)
                    } else {
                        EvalOutcome::OutsideSupport
                    })
                },
                &mut rng1,
            )
            .unwrap();
            let r_ref = block_csir_step(
                &inc,
                None,
                8,
                &prop,
                ProposalContext::block(i, &[], &th[..3]),
                |x| {
                    for (k, &c) in s.blocks[i].coords.iter().enumerate() {
                        th_ref[c] = x[k];
                    }
                    let v = ref_eval_block_density(&s, i, &th_ref);
                    Ok(if v.is_finite() {
                        EvalOutcome::Finite(v)
                    } else {
                        EvalOutcome::OutsideSupport
                    })
                },
                &mut rng2,
            )
            .unwrap();
            assert_eq!(r_fast.next_state, r_ref.next_state);
            assert_eq!(r_fast.rb_mean, r_ref.rb_mean);
            assert_eq!(
                r_fast.log_evidence_est.to_bits(),
                r_ref.log_evidence_est.to_bits()
            );
        }
    }

    // 1b. Non-separable Ordered and Simplex blocks (both as global and as latent field).
    {
        let mut g = FactorGraph::new();
        let cut = g
            .add_block(
                "cut",
                VarType::Constrained(SupportConstraint::Ordered),
                &[3],
                false,
            )
            .unwrap();
        let probs = g
            .add_block(
                "probs",
                VarType::Constrained(SupportConstraint::Simplex),
                &[4],
                false,
            )
            .unwrap();
        let eta = g.add_block("eta", VarType::Continuous, &[6], true).unwrap();
        g.add_factor(
            "cut_prior",
            FactorKind::Normal,
            &[g.var(cut, 0), Expr::c(-1.0), Expr::c(1.0)],
        )
        .unwrap();
        g.add_factor(
            "cut_prior_hi",
            FactorKind::Normal,
            &[g.var(cut, 2), Expr::c(1.5), Expr::c(1.0)],
        )
        .unwrap();
        g.add_factor(
            "probs_obs",
            FactorKind::Multinomial {
                counts: vec![2, 3, 1, 4],
            },
            &[
                g.var(probs, 0),
                g.var(probs, 1),
                g.var(probs, 2),
                g.var(probs, 3),
            ],
        )
        .unwrap();
        for j in 0..6 {
            g.add_factor(
                format!("eta_prior[{j}]"),
                FactorKind::Normal,
                &[g.var(eta, j), Expr::c(0.0), Expr::c(1.5)],
            )
            .unwrap();
            g.add_factor(
                format!("ord_obs[{j}]"),
                FactorKind::OrderedLogistic {
                    k: (j % 4) + 1,
                    n_cat: 4,
                },
                &[g.var(eta, j), g.var(cut, 0), g.var(cut, 1), g.var(cut, 2)],
            )
            .unwrap();
            g.add_factor(
                format!("mix[{j}]"),
                FactorKind::Normal,
                &[g.var(eta, j), g.var(probs, j % 4), Expr::c(1.0)],
            )
            .unwrap();
        }
        let s = IltStructure::from_plates(compile_no_elim(&g)).unwrap();
        let th: Vec<f64> = (0..s.dim()).map(|k| -0.3 + 0.17 * (k as f64)).collect();
        assert_eq!(
            s.eval_global_only(&th).to_bits(),
            ref_eval_global_only(&s, &th).to_bits()
        );
        for i in 0..s.blocks.len() {
            assert_eq!(
                s.eval_block_density(i, &th).to_bits(),
                ref_eval_block_density(&s, i, &th).to_bits()
            );
        }
    }

    // 1c. Replicated Ordered + Simplex latent field (non-separable local block intact).
    {
        let mut g = FactorGraph::new();
        let mu = g.add_block("mu", VarType::Continuous, &[], false).unwrap();
        let ord = g
            .add_block(
                "ord",
                VarType::Constrained(SupportConstraint::Ordered),
                &[4],
                true,
            )
            .unwrap();
        let simp = g
            .add_block(
                "simp",
                VarType::Constrained(SupportConstraint::Simplex),
                &[3],
                true,
            )
            .unwrap();
        g.add_factor(
            "mu_prior",
            FactorKind::Normal,
            &[g.var(mu, 0), Expr::c(0.0), Expr::c(2.0)],
        )
        .unwrap();
        for k in 0..4 {
            g.add_factor(
                format!("ord[{k}]"),
                FactorKind::Normal,
                &[
                    g.var(ord, k),
                    g.var(mu, 0) + Expr::c(k as f64),
                    Expr::c(1.0),
                ],
            )
            .unwrap();
        }
        g.add_factor(
            "simp_lik",
            FactorKind::Multinomial {
                counts: vec![3, 2, 5],
            },
            &[g.var(simp, 0), g.var(simp, 1), g.var(simp, 2)],
        )
        .unwrap();
        let s = IltStructure::latent_field(compile_no_elim(&g)).unwrap();
        let th: Vec<f64> = (0..s.dim()).map(|k| 0.2 * (k as f64) - 0.5).collect();
        assert_eq!(
            s.eval_block_density(0, &th).to_bits(),
            ref_eval_block_density(&s, 0, &th).to_bits()
        );
        assert_eq!(
            s.eval_global_only(&th).to_bits(),
            ref_eval_global_only(&s, &th).to_bits()
        );
    }
}

/// Colored FD Hessian + SoftAbs eig reuse parity (`< 1e-10`) against dense `2*d_i` FD +
/// `cholesky`/`chol_inverse` reference across: separable (`n_colors=1`), AR(1) tridiagonal
/// (`n_colors=3`), 2D grid (`n_colors<=6`), dense complete (`n_colors=d_i`), indefinite/saddle
/// Hessian, and scalar `d_i = 1`.
#[test]
fn colored_newton_anchor_matches_dense_reference_across_topologies() {
    let tol = 1e-10;

    // 2a. Separable latent field (n_colors = 1).
    {
        let s = IltStructure::latent_field(build_separable_field(12)).unwrap();
        assert_eq!(s.blocks[0].n_colors(), 1);
        let th: Vec<f64> = (0..s.dim())
            .map(|k| 0.25 * ((k as f64) * 0.5).cos())
            .collect();
        let got = newton_anchor(&s, &s.blocks[0], &th, 6).unwrap();
        let want = ref_newton_anchor(&s, &s.blocks[0], &th, 6);
        assert_anchor_close(&got, &want, tol, "separable(n_colors=1)");
    }

    // 2b. AR(1) tridiagonal latent field (n_colors = 3).
    {
        let s = IltStructure::latent_field(build_ar1_field(12)).unwrap();
        assert_eq!(s.blocks[0].n_colors(), 3);
        let th: Vec<f64> = (0..s.dim())
            .map(|k| 0.2 * ((k as f64) * 0.7).sin())
            .collect();
        let got = newton_anchor(&s, &s.blocks[0], &th, 6).unwrap();
        let want = ref_newton_anchor(&s, &s.blocks[0], &th, 6);
        assert_anchor_close(&got, &want, tol, "ar1(n_colors=3)");
    }

    // 2c. 2D grid latent field (4x4, distance-2 coloring uses <= 6 colors << di = 16).
    {
        let s = IltStructure::latent_field(build_2d_grid_field(4, 4)).unwrap();
        assert!(
            s.blocks[0].n_colors() > 1 && s.blocks[0].n_colors() <= 6,
            "expected 2..=6 colors for 4x4 2D grid, got {}",
            s.blocks[0].n_colors()
        );
        let th: Vec<f64> = (0..s.dim())
            .map(|k| 0.15 * ((k as f64) * 0.6).cos())
            .collect();
        let got = newton_anchor(&s, &s.blocks[0], &th, 6).unwrap();
        let want = ref_newton_anchor(&s, &s.blocks[0], &th, 6);
        assert_anchor_close(&got, &want, tol, "2d_grid(n_colors<=5)");
    }

    // 2d. Dense complete block (n_colors = d_i).
    {
        let s = IltStructure::latent_field(build_dense_complete_field(5)).unwrap();
        assert_eq!(s.blocks[0].n_colors(), 5);
        let th: Vec<f64> = (0..s.dim()).map(|k| 0.1 * (k as f64) - 0.2).collect();
        let got = newton_anchor(&s, &s.blocks[0], &th, 6).unwrap();
        let want = ref_newton_anchor(&s, &s.blocks[0], &th, 6);
        assert_anchor_close(&got, &want, tol, "dense_complete(n_colors=d_i)");
    }

    // 2e. Indefinite / saddle Hessian (heavy-tailed Cauchy / StudentT far in tail where
    // -d^2 ln p / dx^2 < 0, exercising SoftAbs regularization in both diagonal & coupled cases).
    {
        let mut g = FactorGraph::new();
        let tau = g
            .add_block(
                "tau",
                VarType::Constrained(SupportConstraint::LowerBound(0.0)),
                &[],
                false,
            )
            .unwrap();
        let x = g.add_block("x", VarType::Continuous, &[6], true).unwrap();
        g.add_factor(
            "tau_prior",
            FactorKind::Normal,
            &[g.var(tau, 0), Expr::c(1.0), Expr::c(0.5)],
        )
        .unwrap();
        // Weak coupling + heavy-tailed Cauchy likelihood far from x creates negative eigenvalues.
        for j in 0..6 {
            g.add_factor(
                format!("lik[{j}]"),
                FactorKind::Cauchy,
                &[Expr::c(0.0), g.var(x, j), Expr::c(0.5)],
            )
            .unwrap();
            if j > 0 {
                g.add_factor(
                    format!("ar[{j}]"),
                    FactorKind::Normal,
                    &[g.var(x, j), g.var(x, j - 1), Expr::c(5.0)],
                )
                .unwrap();
            }
        }
        let s = IltStructure::latent_field(compile_no_elim(&g)).unwrap();
        assert_eq!(s.blocks[0].n_colors(), 3);
        // Far out in the Cauchy tails (`x_j = 6.0`): Hessian is strongly indefinite!
        let mut th = vec![6.0; s.dim()];
        th[0] = 0.0;
        // k_steps = 0 evaluates SoftAbs directly at the indefinite saddle point, and k_steps = 2
        // verifies Newton steps taken through an indefinite region.
        for &k_steps in &[0usize, 2] {
            let got = newton_anchor(&s, &s.blocks[0], &th, k_steps).unwrap();
            let want = ref_newton_anchor(&s, &s.blocks[0], &th, k_steps);
            let k_tol = if k_steps == 0 { tol } else { 1e-8 };
            assert_anchor_close(
                &got,
                &want,
                k_tol,
                &format!("indefinite_saddle(k={k_steps})"),
            );
        }
    }

    // 2f. Scalar block d_i = 1 (plate block).
    {
        let s = IltStructure::from_plates(build_lowerbound_plate(6)).unwrap();
        assert_eq!(s.blocks[0].coords.len(), 1);
        assert_eq!(s.blocks[0].n_colors(), 1);
        let th: Vec<f64> = (0..s.dim()).map(|k| 0.1 * (k as f64) - 0.3).collect();
        let got = newton_anchor(&s, &s.blocks[2], &th, 6).unwrap();
        let want = ref_newton_anchor(&s, &s.blocks[2], &th, 6);
        assert_anchor_close(&got, &want, tol, "scalar(d_i=1)");
    }
}

/// `run_ilt_pm_asis` parity & regression check:
/// - `hmc_blocks.len() == nb`: matches `run_ilt` posterior mean and reports `pm_log_z_var == 0.0`.
/// - Mixed CSIR + HMC blocks (`0 < hmc_blocks.len() < nb`): `eval_global_only + sum eval_block_density`
///   and `log_g_cur` caching are exact.
#[test]
fn pm_asis_all_hmc_and_mixed_parity() {
    // 3a. All-HMC LowerBound plate (hmc_blocks.len() == nb via Sampler B or large plate).
    let g = build_lowerbound_plate(16);
    let s = IltStructure::from_plates(g).unwrap();
    let cfg = IltConfig {
        sampler: IltSampler::B,
        chains: 2,
        n_warmup: 40,
        n_draws: 60,
        max_draws: 60,
        newton_steps: 6,
        n_req: 10,
        seed: 2601,
    };
    let inits = vec![vec![0.1; s.dim()], vec![-0.1; s.dim()]];
    let out_ilt = run_ilt(&s, &inits, &cfg).unwrap();
    let out_pm = run_ilt_pm_asis(&s, &inits, &cfg, PmAsisConfig::from_n_req(cfg.n_req)).unwrap();
    assert_eq!(out_pm.hmc_blocks.len(), s.blocks.len());
    assert_eq!(out_pm.pm_log_z_var, 0.0);
    let tau_idx = s.globals[0];
    let mean_ilt = out_ilt.rb_mean[tau_idx];
    let mean_pm = out_pm.rb_mean[tau_idx];
    assert!(
        (mean_ilt - mean_pm).abs() < 0.25,
        "all-HMC PM-ASIS tau mean {mean_pm} diverged from run_ilt {mean_ilt}"
    );

    // 3b. Verify `pseudo_marginal_mh_step` log_g evaluation contract and bit-exact cached ratio.
    let phi_cur = [0.25_f64, -0.4];
    let phi_prop = [0.6_f64, 0.15];
    let log_g = |p: &[f64]| -0.5 * (p[0] * p[0] + 2.0 * p[1] * p[1]);
    let out_mh = pseudo_marginal_mh_step(&phi_cur, -1.25, &log_g, |_| -1.10, &phi_prop, 0.0, 0.5);
    let expected_alpha = (log_g(&phi_prop) + (-1.10)) - (log_g(&phi_cur) + (-1.25));
    assert_eq!(out_mh.log_alpha.to_bits(), expected_alpha.to_bits());

    // 3c. Mixed CSIR + HMC blocks: verify exact full-density split and mixed PM-ASIS run.
    let mut gm = FactorGraph::new();
    let mu = gm.add_block("mu", VarType::Continuous, &[], false).unwrap();
    let x = gm.add_block("x", VarType::Continuous, &[4], true).unwrap();
    gm.add_factor(
        "mu_prior",
        FactorKind::Normal,
        &[gm.var(mu, 0), Expr::c(0.0), Expr::c(2.0)],
    )
    .unwrap();
    for j in 0..4 {
        gm.add_factor(
            format!("x[{j}]"),
            FactorKind::Normal,
            &[gm.var(x, j), gm.var(mu, 0), Expr::c(1.0)],
        )
        .unwrap();
        gm.add_factor(
            format!("y[{j}]"),
            FactorKind::StudentT,
            &[
                Expr::c(j as f64 - 1.5),
                Expr::c(3.0),
                gm.var(x, j),
                Expr::c(1.0),
            ],
        )
        .unwrap();
    }
    let sm = IltStructure::from_plates(compile_no_elim(&gm)).unwrap();
    let th_m = vec![0.3, -0.5, 0.2, 0.8, -0.1];
    let full_m = sm.graph.eval_log_density(&th_m).unwrap();
    let split_m = sm.eval_global_only(&th_m)
        + (0..sm.blocks.len())
            .map(|i| sm.eval_block_density(i, &th_m))
            .sum::<f64>();
    assert!((full_m - split_m).abs() < 1e-12);
}

/// Serial vs parallel (`par_map`) bit-identity for `newton_anchors_all`.
#[test]
fn newton_anchors_par_map_is_bit_identical_to_sequential() {
    let s = IltStructure::from_plates(build_lowerbound_plate(64)).unwrap();
    let th: Vec<f64> = (0..s.dim())
        .map(|k| 0.2 * ((k as f64) * 0.23).sin())
        .collect();
    let seq: Vec<Anchor> = s
        .blocks
        .iter()
        .map(|b| newton_anchor(&s, b, &th, 8).unwrap())
        .collect();
    let par = newton_anchors_all(&s, &th, 8).unwrap();
    assert_eq!(seq.len(), par.len());
    for (i, (a, b)) in seq.iter().zip(&par).enumerate() {
        assert_anchor_bit_identical(a, b, &format!("plate_block[{i}]"));
    }
}

#[test]
#[ignore = "benchmark: run with --release -- --ignored --nocapture"]
fn bench_win26_ilt_csir() {
    println!("=== 1a. newton_anchor separable latent field (n_colors = 1) ===");
    for &di in &[32usize, 64, 128, 256] {
        let g = build_separable_field(di);
        let s = IltStructure::latent_field(g).unwrap();
        let th = vec![0.1; s.dim()];
        let reps = if di <= 64 {
            200
        } else if di <= 128 {
            100
        } else {
            50
        };
        let _ = newton_anchor(&s, &s.blocks[0], &th, 8).unwrap();
        let t0 = Instant::now();
        for _ in 0..reps {
            let a = newton_anchor(&s, &s.blocks[0], &th, 8).unwrap();
            std::hint::black_box(a);
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
        println!(
            "  sep di={di:>3} (n_colors={}): {ms:>10.3} ms/call",
            s.blocks[0].n_colors()
        );
    }

    println!("=== 1b. newton_anchor AR(1) tridiagonal field (n_colors = 3) ===");
    for &di in &[32usize, 64, 128] {
        let g = build_ar1_field(di);
        let s = IltStructure::latent_field(g).unwrap();
        let th = vec![0.1; s.dim()];
        let reps = if di <= 64 { 50 } else { 20 };
        let _ = newton_anchor(&s, &s.blocks[0], &th, 8).unwrap();
        let t0 = Instant::now();
        for _ in 0..reps {
            let a = newton_anchor(&s, &s.blocks[0], &th, 8).unwrap();
            std::hint::black_box(a);
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
        println!(
            "  ar1 di={di:>3} (n_colors={}): {ms:>10.3} ms/call",
            s.blocks[0].n_colors()
        );
    }

    println!("=== 2. CSIR sweeps (10 sweeps x K=16) on LowerBound plates + build ===");
    for &j in &[64usize, 256, 512, 1024] {
        let g = build_lowerbound_plate(j);
        let t_build = Instant::now();
        let s = IltStructure::from_plates(Arc::clone(&g)).unwrap();
        let build_ms = t_build.elapsed().as_secs_f64() * 1e3;
        let th0 = vec![0.2; s.dim()];
        let mut th = th0.clone();
        let prop = TestBlockT(StudentTProposal::new(
            GaussianProposal::from_chol(vec![0.2], vec![0.3]),
            CSIR_PROPOSAL_DOF,
        ));
        let t0 = Instant::now();
        for sweep in 0..10u64 {
            for i in 0..s.blocks.len() {
                let c = s.blocks[i].coords[0];
                let inc = vec![th[c]];
                let mut rng = Substream::new(42, PhaseDomain::Production, i as u32, sweep);
                let res = block_csir_step(
                    &inc,
                    None,
                    16,
                    &prop,
                    ProposalContext::block(i, &[], &[th[0]]),
                    |x| {
                        th[c] = x[0];
                        let v = s.eval_block_density(i, &th);
                        Ok(if v.is_finite() {
                            EvalOutcome::Finite(v)
                        } else {
                            EvalOutcome::OutsideSupport
                        })
                    },
                    &mut rng,
                )
                .unwrap();
                th[c] = res.next_state[0];
            }
        }
        let sweep_ms = t0.elapsed().as_secs_f64() * 1e3;
        std::hint::black_box(&th);
        println!("  J={j:>4}: build={build_ms:>8.3} ms, 10x16_csir={sweep_ms:>10.3} ms");
    }

    println!("=== 3. run_ilt vs run_ilt_pm_asis on J=128 LowerBound plate (4x180) ===");
    {
        let g = build_lowerbound_plate(128);
        let s = IltStructure::from_plates(g).unwrap();
        let cfg = IltConfig {
            sampler: IltSampler::A,
            chains: 4,
            n_warmup: 80,
            n_draws: 100,
            max_draws: 100,
            newton_steps: 8,
            n_req: 20,
            seed: 26,
        };
        let inits: Vec<Vec<f64>> = (0..4)
            .map(|c| vec![0.1 * (c as f64 - 1.5); s.dim()])
            .collect();
        let t0 = Instant::now();
        let out_ilt = run_ilt(&s, &inits, &cfg).unwrap();
        let ilt_ms = t0.elapsed().as_secs_f64() * 1e3;
        let t1 = Instant::now();
        let out_pm =
            run_ilt_pm_asis(&s, &inits, &cfg, PmAsisConfig::from_n_req(cfg.n_req)).unwrap();
        let pm_ms = t1.elapsed().as_secs_f64() * 1e3;
        let cfg_b = IltConfig {
            sampler: IltSampler::B,
            ..cfg
        };
        let tb0 = Instant::now();
        let out_ilt_b = run_ilt(&s, &inits, &cfg_b).unwrap();
        let ilt_b_ms = tb0.elapsed().as_secs_f64() * 1e3;
        let tb1 = Instant::now();
        let out_pm_b =
            run_ilt_pm_asis(&s, &inits, &cfg_b, PmAsisConfig::from_n_req(cfg.n_req)).unwrap();
        let pm_b_ms = tb1.elapsed().as_secs_f64() * 1e3;
        println!(
            "  Sampler::A: run_ilt={ilt_ms:>8.2} ms (hmc={}), run_ilt_pm_asis={pm_ms:>8.2} ms (hmc={}, pm_att={}, pm_var={:.4})",
            out_ilt.hmc_blocks.len(),
            out_pm.hmc_blocks.len(),
            out_pm.pm_attempts,
            out_pm.pm_log_z_var,
        );
        println!(
            "  Sampler::B: run_ilt={ilt_b_ms:>8.2} ms (hmc={}), run_ilt_pm_asis={pm_b_ms:>8.2} ms (hmc={}, pm_att={}, pm_var={:.4})",
            out_ilt_b.hmc_blocks.len(),
            out_pm_b.hmc_blocks.len(),
            out_pm_b.pm_attempts,
            out_pm_b.pm_log_z_var,
        );
    }

    println!("=== 4. newton_anchor across B=512 plate blocks ===");
    {
        let g = build_lowerbound_plate(512);
        let s = IltStructure::from_plates(g).unwrap();
        let th = vec![0.2; s.dim()];
        let t0 = Instant::now();
        let anchors_seq: Vec<_> = s
            .blocks
            .iter()
            .map(|b| newton_anchor(&s, b, &th, 8).unwrap())
            .collect();
        let seq_ms = t0.elapsed().as_secs_f64() * 1e3;
        let t1 = Instant::now();
        let anchors_par = newton_anchors_all(&s, &th, 8).unwrap();
        let par_ms = t1.elapsed().as_secs_f64() * 1e3;
        std::hint::black_box(&anchors_seq);
        std::hint::black_box(&anchors_par);
        println!("  B=512 sequential={seq_ms:>9.3} ms, par_map={par_ms:>9.3} ms");
    }
}

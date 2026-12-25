//! Win #22: permanent parity, adversarial/bad-condition tests, and `#[ignore]` release benchmarks
//! for `numenomics-ir` lifting, Stage-0 Gaussian/discrete planner, partial non-centering chart,
//! and Hessian star coloring.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines
)]

use std::collections::BTreeSet;
use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

use numenomics_core::rng::Substream;
use numenomics_ir::graph::{
    BinOp, Coloring, Expr, FactorGraph, FactorKind, HessianSparsity, LocalTape, OpaqueLeafSpec,
    SlotSource, TableSpec,
};
use numenomics_ir::model_graph::{ModelGraph, TapeScratch, verify_cpr_coloring};
use numenomics_ir::planner::charts::{
    PartialNonCenterRule, PartialNonCenterSpec, apply_partial_non_center_chart,
};
use numenomics_ir::planner::{DecisionKind, PlannerConfig, compile};
use numenomics_ir::schema::{SupportConstraint, VarType};
use numenomics_ir::stan_mir::{LiftOptions, lift_stan_mir_with_options};

const RELEASE: bool = !cfg!(debug_assertions);

struct SliceSource<'a>(&'a [f64]);

impl SlotSource<f64> for SliceSource<'_> {
    fn slot(&self, s: usize) -> f64 {
        self.0[s]
    }
    fn disc(&self, _s: usize) -> i64 {
        0
    }
}

/// Exact original naive greedy star-coloring algorithm used as the bit-exact reference oracle.
fn naive_chromatic_coloring(sp: &HessianSparsity) -> Coloring {
    let n = sp.n;
    let adj = &sp.adjacency;
    let mut colors = vec![usize::MAX; n];
    let mut forbidden = vec![usize::MAX; n + 1];
    let mut n_colors = 0;
    for v in 0..n {
        for &w in &adj[v] {
            if colors[w] != usize::MAX {
                forbidden[colors[w]] = v;
            }
        }
        for &w in &adj[v] {
            let cw = colors[w];
            if cw == usize::MAX {
                continue;
            }
            for &x in &adj[w] {
                let cx = colors[x];
                if x == v || cx == usize::MAX {
                    continue;
                }
                if adj[x].iter().any(|&y| y != w && colors[y] == cw) {
                    forbidden[cx] = v;
                }
            }
            for &x in &adj[v] {
                if x != w && colors[x] == cw {
                    for &y in &adj[x] {
                        if y != v && colors[y] != usize::MAX {
                            forbidden[colors[y]] = v;
                        }
                    }
                }
            }
        }
        let c = forbidden
            .iter()
            .position(|&m| m != v)
            .unwrap_or(forbidden.len());
        colors[v] = c;
        n_colors = n_colors.max(c + 1);
    }
    Coloring { colors, n_colors }
}

/// Exact naive `O(V^2 d log d)` CPR conflict checker reference oracle.
fn naive_cpr_coloring_valid(adj: &[Vec<usize>], cpr_colors: &[usize]) -> bool {
    let n = adj.len();
    if cpr_colors.len() != n {
        return false;
    }
    for a in 0..n {
        for b in (a + 1)..n {
            let direct = adj[a].binary_search(&b).is_ok();
            let shared_row = direct
                || adj[a]
                    .iter()
                    .any(|&r| r != b && adj[b].binary_search(&r).is_ok());
            if shared_row && cpr_colors[a] == cpr_colors[b] {
                return false;
            }
        }
    }
    true
}

fn build_ar1_tridiag_graph(v: usize) -> FactorGraph {
    let mut g = FactorGraph::new();
    let sigma = g
        .add_block(
            "sigma",
            VarType::Constrained(SupportConstraint::LowerBound(0.0)),
            &[],
            false,
        )
        .unwrap();
    let x = g.add_block("x", VarType::Continuous, &[v], true).unwrap();
    let s_sig = g.blocks()[sigma.0].con_offset;
    let s_x = g.blocks()[x.0].con_offset;

    g.add_factor(
        "sigma_prior",
        FactorKind::Normal,
        &[Expr::slot(s_sig), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();
    for i in 0..v {
        g.add_factor(
            format!("obs[{i}]"),
            FactorKind::Normal,
            &[Expr::slot(s_x + i), Expr::c(0.0), Expr::slot(s_sig)],
        )
        .unwrap();
    }
    for i in 0..v.saturating_sub(1) {
        g.add_factor(
            format!("ar1[{i}]"),
            FactorKind::Normal,
            &[Expr::slot(s_x + i + 1), Expr::slot(s_x + i), Expr::c(1.0)],
        )
        .unwrap();
    }
    g
}

fn build_wide_linpred_tape(k: usize) -> (LocalTape, u32) {
    let mut expr = Expr::c(0.5);
    for i in 0..k {
        let coeff = Expr::slot(k + (i % 5));
        expr = expr + coeff * Expr::slot(i);
    }
    let mut tape = LocalTape::new();
    let root = tape.push_expr(&expr);
    (tape, root)
}

fn build_wide_linpred_graph(k: usize, n_obs: usize) -> FactorGraph {
    let mut g = FactorGraph::new();
    let tau = g
        .add_block(
            "tau",
            VarType::Constrained(SupportConstraint::LowerBound(0.0)),
            &[],
            false,
        )
        .unwrap();
    let beta = g
        .add_block("beta", VarType::Continuous, &[k], true)
        .unwrap();
    let s_tau = g.blocks()[tau.0].con_offset;
    let s_beta = g.blocks()[beta.0].con_offset;

    for i in 0..k {
        g.add_factor(
            format!("prior[{i}]"),
            FactorKind::Normal,
            &[Expr::slot(s_beta + i), Expr::c(0.0), Expr::slot(s_tau)],
        )
        .unwrap();
    }
    for r in 0..n_obs {
        let mut eta = Expr::c(0.1 * (r as f64));
        for i in 0..k {
            let x_ri = (((r * 13 + i * 7) % 19) as f64 - 9.0) * 0.1;
            eta = eta + Expr::c(x_ri) * Expr::slot(s_beta + i);
        }
        let quad = Expr::c(-0.5) * eta.square();
        g.add_factor(format!("lik[{r}]"), FactorKind::Expression, &[quad])
            .unwrap();
    }
    g
}

fn build_hierarchical_normal(groups: usize, obs_per_group: usize) -> FactorGraph {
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
    let theta = g
        .add_block("theta", VarType::Continuous, &[groups], true)
        .unwrap();
    let s_mu = g.blocks()[mu.0].con_offset;
    let s_tau = g.blocks()[tau.0].con_offset;
    let s_th = g.blocks()[theta.0].con_offset;

    g.add_factor(
        "mu_prior",
        FactorKind::Normal,
        &[Expr::slot(s_mu), Expr::c(0.0), Expr::c(5.0)],
    )
    .unwrap();
    g.add_factor(
        "tau_prior",
        FactorKind::Normal,
        &[Expr::slot(s_tau), Expr::c(0.0), Expr::c(2.0)],
    )
    .unwrap();
    for j in 0..groups {
        g.add_factor(
            format!("th_prior[{j}]"),
            FactorKind::Normal,
            &[Expr::slot(s_th + j), Expr::slot(s_mu), Expr::slot(s_tau)],
        )
        .unwrap();
        for o in 0..obs_per_group {
            let y = ((j * 7 + o * 3) % 11) as f64 * 0.25 - 1.0;
            g.add_factor(
                format!("y[{j},{o}]"),
                FactorKind::Normal,
                &[Expr::c(y), Expr::slot(s_th + j), Expr::c(1.0)],
            )
            .unwrap();
        }
    }
    g
}

fn build_arrowhead_sparsity(n_local: usize) -> HessianSparsity {
    let n = n_local + 2;
    let g0 = n_local;
    let g1 = n_local + 1;
    let mut adj = vec![Vec::new(); n];
    for i in 0..n_local {
        adj[i].push(g0);
        adj[i].push(g1);
        adj[g0].push(i);
        adj[g1].push(i);
    }
    adj[g0].push(g1);
    adj[g1].push(g0);
    HessianSparsity { n, adjacency: adj }
}

fn make_sparsity_from_edges(n: usize, edges: &[(usize, usize)]) -> HessianSparsity {
    let mut adj = vec![Vec::new(); n];
    for &(u, v) in edges {
        if u != v {
            adj[u].push(v);
            adj[v].push(u);
        }
    }
    for nbrs in &mut adj {
        nbrs.sort_unstable();
        nbrs.dedup();
    }
    HessianSparsity { n, adjacency: adj }
}

// =======================================================================================
// 1. `model_graph` & `expr` adversarial & parity tests
// =======================================================================================

#[test]
fn shared_dag_diamond_expr_depth25_completes_linearly() {
    // Depth-25 diamond DAG has 2^25 (~33.5M) tree paths but only 26 DAG nodes.
    // Without memoization in `simplify_expr`, `prove_sign`, and `LocalTape::push_expr`,
    // this explodes exponentially.
    let mut g = FactorGraph::new();
    let s = g.add_block("s", VarType::Continuous, &[], false).unwrap();
    let y = g.add_block("y", VarType::Continuous, &[], false).unwrap();
    let s0 = g.blocks()[s.0].con_offset;
    let s1 = g.blocks()[y.0].con_offset;

    let mut cur = Arc::new(Expr::slot(s0).exp());
    for _ in 0..25 {
        cur = Arc::new(Expr::Bin(BinOp::Add, Arc::clone(&cur), Arc::clone(&cur)));
    }
    let scale = Expr::Bin(BinOp::Mul, Arc::new(Expr::c(2.0_f64.powi(-25))), cur);
    g.add_factor("s_prior", FactorKind::StdNormal, &[Expr::slot(s0)])
        .unwrap();
    g.add_factor(
        "diamond_funnel",
        FactorKind::Normal,
        &[Expr::slot(s1), Expr::c(0.0), scale],
    )
    .unwrap();

    let mg = ModelGraph::from_factor_graph("test", g);
    assert_eq!(mg.funnel_edges.len(), 1);
    assert_eq!(mg.funnel_edges[0].child, 1);
    assert_eq!(mg.funnel_edges[0].parents, vec![0]);

    let mut scratch = TapeScratch::default();
    let mut u = vec![0.0; 2];
    let log_det = mg.funnel_forward(&[0.7, -1.2], &mut u, &mut scratch);
    assert!((log_det - 0.7).abs() < 1e-11, "log_det={log_det}");
    assert!((u[1] - (-1.2 * 0.7_f64.exp())).abs() < 1e-11);
}

#[test]
fn model_graph_non_affine_multi_parent_nonlinear_and_schur_blocks() {
    // 1. Nonlinear / non-affine expression factor must NOT be falsely admitted as funnel or Schur.
    let mut g_nonlin = FactorGraph::new();
    let a = g_nonlin
        .add_block("a", VarType::Continuous, &[], false)
        .unwrap();
    let b = g_nonlin
        .add_block("b", VarType::Continuous, &[3], true)
        .unwrap();
    let sa = g_nonlin.blocks()[a.0].con_offset;
    let sb = g_nonlin.blocks()[b.0].con_offset;
    g_nonlin
        .add_factor("a_prior", FactorKind::StdNormal, &[Expr::slot(sa)])
        .unwrap();
    for i in 0..3 {
        let nonlin =
            Expr::c(-0.5) * (Expr::slot(sb + i).apply(numenomics_ir::graph::UnOp::Sin)).square();
        g_nonlin
            .add_factor(format!("nonlin[{i}]"), FactorKind::Expression, &[nonlin])
            .unwrap();
    }
    let mg_nonlin = ModelGraph::from_factor_graph("test", g_nonlin);
    assert!(mg_nonlin.funnel_edges.is_empty());
    assert_eq!(mg_nonlin.schur_blocks.len(), 0);

    // 2. Multi-parent funnel with both location and scale parents + VJP roundtrip check.
    let mut g_mp = FactorGraph::new();
    let p = g_mp
        .add_block("p", VarType::Continuous, &[4], false)
        .unwrap();
    let child = g_mp
        .add_block("c", VarType::Continuous, &[], false)
        .unwrap();
    let sp = g_mp.blocks()[p.0].con_offset;
    let sc = g_mp.blocks()[child.0].con_offset;
    for i in 0..4 {
        g_mp.add_factor(
            format!("p_prior[{i}]"),
            FactorKind::StdNormal,
            &[Expr::slot(sp + i)],
        )
        .unwrap();
    }
    let mu_expr = Expr::slot(sp) + Expr::c(2.0) * Expr::slot(sp + 1);
    let sig_expr = (Expr::slot(sp + 2) + Expr::c(0.5) * Expr::slot(sp + 3)).exp();
    g_mp.add_factor(
        "mp_funnel",
        FactorKind::Normal,
        &[Expr::slot(sc), mu_expr, sig_expr],
    )
    .unwrap();
    let mg_mp = ModelGraph::from_factor_graph("test", g_mp);
    assert_eq!(mg_mp.funnel_edges.len(), 1);
    assert_eq!(mg_mp.funnel_edges[0].child, 4);
    assert_eq!(mg_mp.funnel_edges[0].parents, vec![0, 1, 2, 3]);
    let v = vec![0.2, -0.3, 0.4, -0.5, 1.1];
    let mut u = vec![0.0; 5];
    let mut v_back = vec![0.0; 5];
    let mut scratch = TapeScratch::default();
    let ld_fwd = mg_mp.funnel_forward(&v, &mut u, &mut scratch);
    let ld_inv = mg_mp.funnel_inverse(&u, &mut v_back, &mut scratch);
    assert!((ld_fwd - ld_inv).abs() < 1e-13);
    for (a, b) in v.iter().zip(&v_back) {
        assert!((a - b).abs() < 1e-12);
    }

    // 3. Disconnected Schur blocks (two independent continuous blocks) + OpaqueLeaf rejection.
    let mut g_disc = FactorGraph::new();
    let sig = g_disc
        .add_block(
            "sig",
            VarType::Constrained(SupportConstraint::LowerBound(0.0)),
            &[],
            false,
        )
        .unwrap();
    let blk1 = g_disc
        .add_block("blk1", VarType::Continuous, &[4], true)
        .unwrap();
    let blk2 = g_disc
        .add_block("blk2", VarType::Continuous, &[3], true)
        .unwrap();
    let blk_opaque = g_disc
        .add_block("blk_op", VarType::Continuous, &[2], true)
        .unwrap();
    let s_sig = g_disc.blocks()[sig.0].con_offset;
    let s_b1 = g_disc.blocks()[blk1.0].con_offset;
    let s_b2 = g_disc.blocks()[blk2.0].con_offset;
    let s_op = g_disc.blocks()[blk_opaque.0].con_offset;
    for i in 0..4 {
        g_disc
            .add_factor(
                format!("b1[{i}]"),
                FactorKind::Normal,
                &[Expr::slot(s_b1 + i), Expr::c(0.0), Expr::slot(s_sig)],
            )
            .unwrap();
    }
    for i in 0..3 {
        let q = Expr::c(-0.5) * (Expr::slot(s_b2 + i) - Expr::c(0.25 * (i as f64))).square();
        g_disc
            .add_factor(format!("b2[{i}]"), FactorKind::Expression, &[q])
            .unwrap();
    }
    for i in 0..2 {
        g_disc
            .add_factor(
                format!("op_prior[{i}]"),
                FactorKind::StdNormal,
                &[Expr::slot(s_op + i)],
            )
            .unwrap();
    }
    g_disc
        .add_factor(
            "opaque_touch",
            FactorKind::OpaqueLeaf(OpaqueLeafSpec {
                name: "blackbox".into(),
                handle: None,
            }),
            &[Expr::slot(s_op)],
        )
        .unwrap();
    let mg_disc = ModelGraph::from_factor_graph("test", g_disc);
    // blk1 and blk2 must be certified; blk_op must be rejected due to OpaqueLeaf!
    assert_eq!(mg_disc.schur_blocks.len(), 2);
    let elim_union: BTreeSet<usize> = mg_disc
        .schur_blocks
        .iter()
        .flat_map(|b| b.elim_coords.iter().copied())
        .collect();
    assert_eq!(elim_union.len(), 7);
    assert!(!elim_union.contains(&8));
    assert!(!elim_union.contains(&9));

    // 4. Single-block packed model with bilinear coupling (`bx * x_true[i]`):
    // coordinate-level discovery must separate `x_true` from `bx` via precision parents.
    let mut g_packed = FactorGraph::new();
    // u[0] = log_sx, u[1] = bx, u[2..8] = x_true[0..6]
    let u_blk = g_packed
        .add_block("u", VarType::Continuous, &[8], false)
        .unwrap();
    let su = g_packed.blocks()[u_blk.0].con_offset;
    g_packed
        .add_factor("log_sx_prior", FactorKind::StdNormal, &[Expr::slot(su)])
        .unwrap();
    g_packed
        .add_factor("bx_prior", FactorKind::StdNormal, &[Expr::slot(su + 1)])
        .unwrap();
    for i in 0..6 {
        let prior_x = Expr::c(-0.5)
            * (Expr::slot(su + 2 + i)).square()
            * (Expr::c(-2.0) * Expr::slot(su)).exp();
        let lik_y = Expr::c(-0.5)
            * (Expr::c(0.5 + 0.1 * (i as f64)) - Expr::slot(su + 1) * Expr::slot(su + 2 + i))
                .square();
        g_packed
            .add_factor(format!("x_prior[{i}]"), FactorKind::Expression, &[prior_x])
            .unwrap();
        g_packed
            .add_factor(format!("y_lik[{i}]"), FactorKind::Expression, &[lik_y])
            .unwrap();
    }
    let mg_packed = ModelGraph::from_factor_graph("test", g_packed);
    assert_eq!(mg_packed.schur_blocks.len(), 1);
    assert_eq!(
        mg_packed.schur_blocks[0].elim_coords,
        vec![2, 3, 4, 5, 6, 7]
    );
    assert!(mg_packed.schur_blocks[0].is_diagonal);
}

#[test]
fn cpr_coloring_rejects_distance1_and_distance2_conflicts_and_matches_naive() {
    let n = if RELEASE { 120 } else { 24 };
    // Build a path graph P_n (edges (i, i+1)): valid distance-2 coloring is i % 3.
    let edges: Vec<(usize, usize)> = (0..n - 1).map(|i| (i, i + 1)).collect();
    let sp = make_sparsity_from_edges(n, &edges);
    let valid_colors: Vec<usize> = (0..n).map(|i| i % 3).collect();
    assert!(verify_cpr_coloring(&sp.adjacency, &valid_colors));
    assert!(naive_cpr_coloring_valid(&sp.adjacency, &valid_colors));

    // Deliberate distance-1 conflict: vertices 4 and 5 share an edge and get the same color.
    let mut dist1_bad = valid_colors.clone();
    dist1_bad[5] = dist1_bad[4];
    assert!(!verify_cpr_coloring(&sp.adjacency, &dist1_bad));
    assert!(!naive_cpr_coloring_valid(&sp.adjacency, &dist1_bad));

    // Deliberate distance-2 conflict: vertices 4 and 6 share neighbor 5 (not adjacent) and same color.
    let mut dist2_bad = valid_colors.clone();
    dist2_bad[6] = dist2_bad[4];
    assert!(!verify_cpr_coloring(&sp.adjacency, &dist2_bad));
    assert!(!naive_cpr_coloring_valid(&sp.adjacency, &dist2_bad));

    // Distance-3 same color (vertices 4 and 7) is NOT a conflict!
    assert_eq!(valid_colors[4], valid_colors[7]);
    assert!(verify_cpr_coloring(&sp.adjacency, &valid_colors));

    // Random graphs + random colorings: exact equivalence with naive O(V^2 d log d) oracle.
    let mut seed = 0x517c_c1b7_2722_0a95_u64;
    let mut next_u64 = || -> u64 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for _ in 0..30 {
        let m = 12 + (next_u64() as usize % 15);
        let mut r_edges = Vec::new();
        for i in 0..m {
            for j in (i + 1)..m {
                if (next_u64() % 100) < 20 {
                    r_edges.push((i, j));
                }
            }
        }
        let g = make_sparsity_from_edges(m, &r_edges);
        let d2 = g.distance2_coloring();
        assert!(verify_cpr_coloring(&g.adjacency, &d2.colors));
        assert!(naive_cpr_coloring_valid(&g.adjacency, &d2.colors));

        // Corrupt a random vertex's color and verify exact agreement.
        let mut bad = d2.colors.clone();
        let idx = (next_u64() as usize) % m;
        bad[idx] = (next_u64() as usize) % d2.n_colors.max(1);
        assert_eq!(
            verify_cpr_coloring(&g.adjacency, &bad),
            naive_cpr_coloring_valid(&g.adjacency, &bad)
        );
    }
}

#[test]
fn local_tape_affine_dead_nodes_and_wide_150_term_combine_parity() {
    // 1. Dead unreachable nonlinear nodes must NOT poison an affine root.
    let mut tape = LocalTape::new();
    let _dead_sin = tape.push_expr(&Expr::slot(0).apply(numenomics_ir::graph::UnOp::Sin));
    let _dead_prod = tape.push_expr(&(Expr::slot(0) * Expr::slot(1)));
    let live = Expr::c(3.0) * Expr::slot(0) - Expr::slot(2) * Expr::slot(1) + Expr::c(7.5);
    let root = tape.push_expr(&live);
    let form = tape
        .affine(root, &|s| match s {
            0 => Some(0),
            1 => Some(1),
            _ => None,
        })
        .expect("live root is affine despite dead nonlinear nodes");
    let vals = tape.eval(&SliceSource(&[1.25, -2.5, 4.0]), None).unwrap();
    let recon = vals[form.offset as usize]
        + form
            .terms
            .iter()
            .map(|&(k, c)| vals[c as usize] * [1.25, -2.5][k])
            .sum::<f64>();
    assert!((recon - vals[root as usize]).abs() < 1e-13);

    // 2. Wide 150-term linear combinations: left-associated, right-associated, and balanced tree,
    //    including repeated slots, subtractions, and W-free scaling.
    let k = 150usize;
    let w_vals: Vec<f64> = (0..k).map(|i| ((i as f64) * 0.37).sin()).collect();
    let c_vals: Vec<f64> = (0..8_i32).map(|i| 0.5 + 0.3 * f64::from(i)).collect();
    let mut all_slots = w_vals.clone();
    all_slots.extend_from_slice(&c_vals);

    let term_expr = |i: usize| -> Expr {
        let coef = Expr::slot(k + (i % 8)) * Expr::c(1.0 + 0.01 * (i as f64));
        if i.is_multiple_of(3) {
            -(coef * Expr::slot(i))
        } else {
            coef * Expr::slot(i)
        }
    };

    // Left-associated + repeated slot accumulation.
    let mut left_expr = Expr::c(1.25) + Expr::slot(k);
    for i in 0..k {
        left_expr = left_expr + term_expr(i);
    }
    left_expr = left_expr + Expr::c(2.5) * Expr::slot(0) - Expr::c(1.5) * Expr::slot(k - 1);

    // Right-associated.
    let mut right_expr = Expr::c(-0.75);
    for i in (0..k).rev() {
        right_expr = term_expr(i) + right_expr;
    }

    // Balanced tree.
    let mut layer: Vec<Expr> = (0..k).map(term_expr).collect();
    while layer.len() > 1 {
        let mut next = Vec::with_capacity(layer.len().div_ceil(2));
        let mut it = layer.into_iter();
        while let Some(a) = it.next() {
            if let Some(b) = it.next() {
                next.push(a + b);
            } else {
                next.push(a);
            }
        }
        layer = next;
    }
    let bal_expr = Expr::slot(k + 1).exp() * layer.pop().unwrap() + Expr::c(0.4);

    for (name, expr) in [
        ("left", left_expr),
        ("right", right_expr),
        ("balanced", bal_expr),
    ] {
        let mut t = LocalTape::new();
        let r = t.push_expr(&expr);
        let af = t
            .affine(r, &|s| (s < k).then_some(s))
            .unwrap_or_else(|| panic!("{name} must be affine"));
        assert_eq!(af.terms.len(), k, "{name} should have all {k} terms");
        // Verify offset and coefficients are W-free.
        assert!(t.slots_of(af.offset).iter().all(|&s| s >= k));
        for &(_, cnode) in &af.terms {
            assert!(t.slots_of(cnode).iter().all(|&s| s >= k));
        }
        let v = t.eval(&SliceSource(&all_slots), None).unwrap();
        let recon = v[af.offset as usize]
            + af.terms
                .iter()
                .map(|&(idx, c)| v[c as usize] * w_vals[idx])
                .sum::<f64>();
        assert!(
            (recon - v[r as usize]).abs() < 1e-10,
            "{name}: recon={recon} vs direct={}",
            v[r as usize]
        );
    }

    // 3. Non-affine expressions must return None.
    for bad in [
        Expr::slot(0) * Expr::slot(1),
        Expr::slot(0).exp(),
        Expr::c(1.0) / Expr::slot(0),
        Expr::slot(0).log_add_exp(Expr::c(0.0)),
    ] {
        let mut t = LocalTape::new();
        let r = t.push_expr(&bad);
        assert!(t.affine(r, &|s| (s < 2).then_some(s)).is_none());
    }
}

// =======================================================================================
// 2. `planner` & `charts` adversarial & parity tests
// =======================================================================================

#[test]
fn planner_hierarchical_normal_exact_marginal_and_backsampler() {
    let groups = if RELEASE { 500 } else { 200 };
    let g = build_hierarchical_normal(groups, 5);
    let cfg = PlannerConfig {
        hoist_sufficient_statistics: false,
        ..PlannerConfig::default()
    };
    let plan = compile(&g, &cfg).unwrap();
    assert_eq!(plan.summary.original_dim, groups + 2);
    assert_eq!(plan.summary.reduced_dim, 2);

    // Verify exact marginal log-density at a nontrivial point (mu, log_tau) against closed form.
    let mu = 0.35_f64;
    let log_tau = -0.2_f64;
    let tau = log_tau.exp();
    let reduced_lp = plan.reduced().eval_log_density(&[mu, log_tau]).unwrap();

    // Closed-form marginal: for each group j, y_{j,o} ~ N(theta_j, 1), theta_j ~ N(mu, tau)
    // => joint marginal of (y_{j,0..5}) is N(mu * 1, I + tau^2 1 1^T).
    let half_ln_2pi = 0.5 * (2.0 * std::f64::consts::PI).ln();
    let mut expected_lp = -0.5 * (mu / 5.0).powi(2) - 5.0_f64.ln() - half_ln_2pi
        + (-0.5 * (tau / 2.0).powi(2) - 2.0_f64.ln() - half_ln_2pi + log_tau);
    for j in 0..groups {
        let ys: Vec<f64> = (0..5)
            .map(|o| ((j * 7 + o * 3) % 11) as f64 * 0.25 - 1.0)
            .collect();
        let n = 5.0;
        let ybar = ys.iter().sum::<f64>() / n;
        let ss: f64 = ys.iter().map(|y| (y - ybar).powi(2)).sum();
        let p = n + 1.0 / (tau * tau);
        // Log marginal = sum ln N(y_o | ybar, 1) ... exact Gaussian integral over theta_j:
        let b = n * ybar + mu / (tau * tau);
        let c_quad = -0.5 * (ss + n * ybar * ybar)
            - 0.5 * mu * mu / (tau * tau)
            - n * half_ln_2pi
            - tau.ln()
            - half_ln_2pi;
        expected_lp += c_quad + 0.5 * b * b / p + half_ln_2pi - 0.5 * p.ln();
    }
    assert!(
        (reduced_lp - expected_lp).abs() < 1e-8,
        "reduced_lp={reduced_lp} vs expected_lp={expected_lp}"
    );

    // BackSampler restores full parameter vector with finite density.
    let mut rng = Substream::from_phase_key([7, 11], 0, 0);
    let (full_th, full_disc) = plan
        .back_sampler()
        .sample(&[mu, log_tau], &[], &mut rng)
        .unwrap();
    assert_eq!(full_th.len(), groups + 2);
    assert_eq!(full_disc.len(), 0);
    assert!(g.eval_log_density(&full_th).unwrap().is_finite());
}

#[test]
fn planner_mixed_gaussian_nongaussian_discrete_worklist_cascading_and_empty() {
    // 1. Empty graph.
    let empty = FactorGraph::new();
    let plan_empty = compile(&empty, &PlannerConfig::default()).unwrap();
    assert_eq!(plan_empty.summary.original_dim, 0);
    assert_eq!(plan_empty.summary.reduced_dim, 0);

    // 2. Mixed graph exercising:
    //    - non-Gaussian drop (x0 in StudentT)
    //    - bilinear coupling drop (x1 * x2 in Normal, higher-degree x1 dropped, x2 eliminated!)
    //    - non-affine drop (x4 in exp(x4) scale of Normal(x3, 0, exp(x4)), x4 dropped, x3 eliminated!)
    //    - disconnected improper coord (x5 with no prior -> refused as improper!)
    //    - contractable discrete chain (z0 - z1 - z2) AND blocked discrete var (z_bad read in Normal)
    let mut g = FactorGraph::new();
    let x = g.add_block("x", VarType::Continuous, &[6], false).unwrap();
    let z = g
        .add_block("z", VarType::Categorical { k: 3 }, &[3], false)
        .unwrap();
    let z_bad = g
        .add_block("z_bad", VarType::Categorical { k: 2 }, &[], false)
        .unwrap();
    let sx = g.blocks()[x.0].con_offset;
    let sz = g.blocks()[z.0].con_offset;
    let sz_bad = g.blocks()[z_bad.0].con_offset;

    // x0: StudentT -> non-Gaussian drop.
    g.add_factor(
        "x0_t",
        FactorKind::StudentT,
        &[Expr::slot(sx), Expr::c(3.0), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();
    // x1, x2: both have StdNormal priors; x1 also has extra coupling with x0 so deg(x1) > deg(x2);
    // bilinear factor Normal(0, x1 * x2, 1) drops x1 and leaves x2 eliminable!
    g.add_factor("x1_p", FactorKind::StdNormal, &[Expr::slot(sx + 1)])
        .unwrap();
    g.add_factor("x2_p", FactorKind::StdNormal, &[Expr::slot(sx + 2)])
        .unwrap();
    g.add_factor(
        "x1_x0",
        FactorKind::Normal,
        &[Expr::slot(sx + 1), Expr::slot(sx), Expr::c(1.0)],
    )
    .unwrap();
    g.add_factor(
        "bilinear",
        FactorKind::Normal,
        &[
            Expr::c(0.5),
            Expr::slot(sx + 1) * Expr::slot(sx + 2),
            Expr::c(1.0),
        ],
    )
    .unwrap();
    // x3, x4: x4 enters scale exp(x4) non-affinely -> x4 dropped, x3 eliminated!
    g.add_factor("x4_p", FactorKind::StdNormal, &[Expr::slot(sx + 4)])
        .unwrap();
    g.add_factor(
        "x3_hier",
        FactorKind::Normal,
        &[Expr::slot(sx + 3), Expr::c(0.0), Expr::slot(sx + 4).exp()],
    )
    .unwrap();
    // x5 has zero factors -> improper precision (0), must be refused, not eliminated.
    // Discrete chain z0-z1, z1-z2 (contractable).
    let pair_entries: Vec<Expr> = (0..9_i32)
        .map(|idx| Expr::c(-0.2 * (f64::from(idx / 3) - f64::from(idx % 3)).abs()))
        .collect();
    g.add_factor(
        "tab01",
        FactorKind::FiniteDiscreteTable(Box::new(TableSpec {
            vars: vec![sz, sz + 1],
            cards: vec![3, 3],
            los: vec![0, 0],
        })),
        &pair_entries,
    )
    .unwrap();
    g.add_factor(
        "tab12",
        FactorKind::FiniteDiscreteTable(Box::new(TableSpec {
            vars: vec![sz + 1, sz + 2],
            cards: vec![3, 3],
            los: vec![0, 0],
        })),
        &pair_entries,
    )
    .unwrap();
    // Blocked discrete slot z_bad read inside a Normal factor.
    g.add_factor(
        "z_bad_read",
        FactorKind::Normal,
        &[Expr::slot(sx), Expr::slot(sz_bad), Expr::c(1.0)],
    )
    .unwrap();

    // Verify brute-force component gathering parity against `factors_of_coord`.
    for c in 0..g.dim() {
        let via_index: Vec<usize> = g.factors_of_coord(c).to_vec();
        let via_scan: Vec<usize> = g
            .factors()
            .iter()
            .enumerate()
            .filter(|(_, f)| f.scope.contains(&c))
            .map(|(i, _)| i)
            .collect();
        assert_eq!(via_index, via_scan, "index mismatch on coord {c}");
    }

    let cfg = PlannerConfig {
        hoist_sufficient_statistics: false,
        ..PlannerConfig::default()
    };
    let plan = compile(&g, &cfg).unwrap();
    // x2 and x3 eliminated (2 continuous dims removed: 6 -> 4);
    // z[0..3] contracted (3 discrete dims removed: 4 -> 1).
    assert_eq!(plan.summary.original_dim, 6);
    assert_eq!(plan.summary.reduced_dim, 4);
    assert_eq!(plan.summary.original_discrete, 4);
    assert_eq!(plan.summary.reduced_discrete, 1);
    assert_eq!(plan.decisions_of(DecisionKind::Contracted).count(), 1);
    assert!(plan.decisions_of(DecisionKind::Eliminated).count() >= 1);
}

#[test]
fn partial_non_center_chart_disjoint_blocks_and_error_cases() {
    let mut g = FactorGraph::new();
    let mu = g.add_block("mu", VarType::Continuous, &[], false).unwrap();
    let log_tau = g
        .add_block("log_tau", VarType::Continuous, &[], false)
        .unwrap();
    let u = g.add_block("u", VarType::Continuous, &[8], true).unwrap();
    let v = g.add_block("v", VarType::Continuous, &[6], true).unwrap();
    let s_mu = g.blocks()[mu.0].con_offset;
    let s_lt = g.blocks()[log_tau.0].con_offset;
    let s_u = g.blocks()[u.0].con_offset;
    let s_v = g.blocks()[v.0].con_offset;

    g.add_factor("mu_p", FactorKind::StdNormal, &[Expr::slot(s_mu)])
        .unwrap();
    g.add_factor("lt_p", FactorKind::StdNormal, &[Expr::slot(s_lt)])
        .unwrap();
    for i in 0..8 {
        g.add_factor(
            format!("u_p[{i}]"),
            FactorKind::Normal,
            &[
                Expr::slot(s_u + i),
                Expr::slot(s_mu),
                Expr::slot(s_lt).exp(),
            ],
        )
        .unwrap();
    }
    for j in 0..6 {
        g.add_factor(
            format!("v_p[{j}]"),
            FactorKind::Normal,
            &[Expr::slot(s_v + j), Expr::c(0.0), Expr::slot(s_lt).exp()],
        )
        .unwrap();
    }

    // Disjoint child slots across two source blocks u and v.
    let mut rules = Vec::new();
    for i in 0..8 {
        rules.push(PartialNonCenterRule {
            child_slot: s_u + i,
            scale_parent_slot: s_lt,
            lambda: 0.75,
            beta_shift: 0.1,
            loc_parent_slot: Some(s_mu),
            loc_weight: 1.0,
            loc_offset: 0.0,
        });
    }
    for j in 0..6 {
        rules.push(PartialNonCenterRule {
            child_slot: s_v + j,
            scale_parent_slot: s_lt,
            lambda: 0.5,
            beta_shift: -0.2,
            loc_parent_slot: None,
            loc_weight: 0.0,
            loc_offset: 0.3,
        });
    }
    let spec = PartialNonCenterSpec {
        rules: rules.clone(),
        block_name: "pnc".into(),
    };
    let mut decisions = Vec::new();
    let (g_chart, _rec) = apply_partial_non_center_chart(&g, &spec, &mut decisions).unwrap();
    assert_eq!(g_chart.dim(), g.dim());
    // Must preserve separate replicated blocks (`pnc_u` and `pnc_v`).
    assert_eq!(g_chart.blocks().len(), 4);

    // Density invariance check: lp_chart(z_chart) == lp_orig(theta(z_chart)) + sum log_scale.
    let z_chart: Vec<f64> = (0..g.dim()).map(|i| 0.15 * (i as f64) - 0.6).collect();
    let lp_chart = g_chart.eval_log_density(&z_chart).unwrap();
    let mut th_orig = vec![0.0; g.dim()];
    th_orig[0] = z_chart[0];
    th_orig[1] = z_chart[1];
    let mut log_jac = 0.0;
    for (k, r) in rules.iter().enumerate() {
        let log_s = r.lambda * z_chart[1] + r.beta_shift;
        let loc = r.loc_offset + r.loc_weight * r.loc_parent_slot.map_or(0.0, |_| z_chart[0]);
        th_orig[2 + k] = loc + log_s.exp() * z_chart[2 + k];
        log_jac += log_s;
    }
    let lp_orig = g.eval_log_density(&th_orig).unwrap();
    assert!(
        (lp_chart - (lp_orig + log_jac)).abs() < 1e-11,
        "lp_chart={lp_chart} vs lp_orig+log_jac={}",
        lp_orig + log_jac
    );

    // Bad conditions:
    // (a) duplicate child_slot
    let dup_spec = PartialNonCenterSpec {
        rules: vec![rules[0].clone(), rules[0].clone()],
        block_name: "dup".into(),
    };
    assert!(apply_partial_non_center_chart(&g, &dup_spec, &mut Vec::new()).is_err());

    // (b) parent slot also listed as child slot (overlapping child/parent)
    let mut overlap = rules[0].clone();
    overlap.child_slot = s_lt;
    overlap.scale_parent_slot = s_mu;
    let overlap_spec = PartialNonCenterSpec {
        rules: vec![rules[0].clone(), overlap],
        block_name: "ov".into(),
    };
    assert!(apply_partial_non_center_chart(&g, &overlap_spec, &mut Vec::new()).is_err());

    // (c) empty rules
    assert!(
        apply_partial_non_center_chart(
            &g,
            &PartialNonCenterSpec {
                rules: vec![],
                block_name: "empty".into()
            },
            &mut Vec::new()
        )
        .is_err()
    );
}

// =======================================================================================
// 3. `chromatic_coloring` bit-exact parity tests
// =======================================================================================

#[test]
fn chromatic_coloring_bit_exact_parity_across_graph_families() {
    let assert_exact = |name: &str, sp: &HessianSparsity| {
        let got = sp.chromatic_coloring();
        let expected = naive_chromatic_coloring(sp);
        assert_eq!(got, expected, "bit-exact coloring mismatch on {name}");
        assert!(
            sp.is_star_coloring(&got),
            "not a valid star coloring on {name}"
        );
    };

    // Empty and singleton graphs.
    assert_exact("empty", &make_sparsity_from_edges(0, &[]));
    assert_exact("singleton", &make_sparsity_from_edges(1, &[]));

    // Complete graphs K_2..=K_8.
    for k in 2..=8 {
        let mut edges = Vec::new();
        for i in 0..k {
            for j in (i + 1)..k {
                edges.push((i, j));
            }
        }
        assert_exact(&format!("K_{k}"), &make_sparsity_from_edges(k, &edges));
    }

    // Cycles C_5..=C_8.
    for m in 5..=8 {
        let edges: Vec<(usize, usize)> = (0..m).map(|i| (i, (i + 1) % m)).collect();
        assert_exact(&format!("C_{m}"), &make_sparsity_from_edges(m, &edges));
    }

    // Arrowhead graphs (hubs last AND hubs first).
    let arrow_sizes: &[usize] = if RELEASE {
        &[1, 5, 25, 100, 500]
    } else {
        &[1, 5, 25, 80]
    };
    for &n_loc in arrow_sizes {
        let sp = build_arrowhead_sparsity(n_loc);
        assert_exact(&format!("arrowhead_last_{n_loc}"), &sp);
        let mut edges_first = vec![(0, 1)];
        for i in 2..(n_loc + 2) {
            edges_first.push((0, i));
            edges_first.push((1, i));
        }
        assert_exact(
            &format!("arrowhead_first_{n_loc}"),
            &make_sparsity_from_edges(n_loc + 2, &edges_first),
        );
    }

    // 2D grids.
    for &(rows, cols) in &[(3usize, 3usize), (4, 5), (6, 6)] {
        let mut edges = Vec::new();
        for r in 0..rows {
            for c in 0..cols {
                let id = r * cols + c;
                if r + 1 < rows {
                    edges.push((id, (r + 1) * cols + c));
                }
                if c + 1 < cols {
                    edges.push((id, r * cols + c + 1));
                }
            }
        }
        assert_exact(
            &format!("grid_{rows}x{cols}"),
            &make_sparsity_from_edges(rows * cols, &edges),
        );
    }

    // Trees: star tree, complete binary tree, caterpillar.
    let star_edges: Vec<(usize, usize)> = (1..25).map(|i| (0, i)).collect();
    assert_exact("star_tree", &make_sparsity_from_edges(25, &star_edges));
    let mut bin_tree = Vec::new();
    for i in 0..31 {
        if 2 * i + 1 < 31 {
            bin_tree.push((i, 2 * i + 1));
        }
        if 2 * i + 2 < 31 {
            bin_tree.push((i, 2 * i + 2));
        }
    }
    assert_exact("binary_tree", &make_sparsity_from_edges(31, &bin_tree));

    // Disconnected union of K_4 + C_5 + isolated vertices + mini arrowhead.
    let mut disc_edges = Vec::new();
    for i in 0..4 {
        for j in (i + 1)..4 {
            disc_edges.push((i, j));
        }
    }
    for i in 0..5 {
        disc_edges.push((4 + i, 4 + ((i + 1) % 5)));
    }
    // Vertices 9, 10 isolated; 11..18 mini arrowhead with hubs 17, 18.
    disc_edges.push((17, 18));
    for i in 11..17 {
        disc_edges.push((i, 17));
        disc_edges.push((i, 18));
    }
    assert_exact(
        "disconnected_mix",
        &make_sparsity_from_edges(19, &disc_edges),
    );

    // Deterministic random sparse graphs across densities and sizes.
    let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next_u64 = || -> u64 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let n_trials = if RELEASE { 40 } else { 20 };
    for t in 0..n_trials {
        let n = 10 + (next_u64() as usize % 45);
        let pct = 8 + (t % 5) * 9;
        let mut edges = Vec::new();
        for i in 0..n {
            for j in (i + 1)..n {
                if (next_u64() % 100) < pct as u64 {
                    edges.push((i, j));
                }
            }
        }
        assert_exact(
            &format!("random_{t}_n{n}_p{pct}"),
            &make_sparsity_from_edges(n, &edges),
        );
    }
}

// =======================================================================================
// 4. Manual `--release` benchmark suite (`-- --ignored --nocapture`)
// =======================================================================================

fn median_ms(mut f: impl FnMut(), warmup: usize, iters: usize) -> f64 {
    for _ in 0..warmup {
        f();
    }
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        times.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

#[test]
#[ignore = "manual release benchmark for Win #22"]
fn bench_win22_suite() {
    println!("=== 1. Real Stan Corpus Models (ModelGraph::from_factor_graph) ===");
    let home = std::env::var("HOME").unwrap_or_default();
    let stanc = format!("{home}/.bridgestan/bridgestan-2.9.0/bin/stanc");
    let corpus_dir = format!("{home}/.cache/10wh/corpus");
    if std::path::Path::new(&stanc).exists() && std::path::Path::new(&corpus_dir).exists() {
        let models = [
            "horseshoe244",
            "measerr199",
            "bnn_digits612",
            "bnn_cancer259",
            "mrp95",
            "dyadic188",
        ];
        for m in models {
            let stan_path = format!("{corpus_dir}/{m}/model.stan");
            let data_path = format!("{corpus_dir}/{m}/data.json");
            if !std::path::Path::new(&stan_path).exists() {
                continue;
            }
            let data = std::fs::read_to_string(&data_path).unwrap();
            let out = std::process::Command::new(&stanc)
                .args(["--debug-mir", &stan_path])
                .output()
                .unwrap();
            assert!(out.status.success(), "stanc failed on {m}");
            let mir = String::from_utf8(out.stdout).unwrap();
            let lifted = lift_stan_mir_with_options(
                &mir,
                None,
                &data,
                LiftOptions {
                    peel_leading_affine: true,
                },
            )
            .unwrap();
            let graph = lifted.graph;
            let mut funnel_cnt = 0;
            let mut schur_cnt = 0;
            let mut schur_elim = 0;
            let mut wb_cnt = 0;
            let ms = median_ms(
                || {
                    let mg = ModelGraph::from_factor_graph("stan", graph.clone());
                    funnel_cnt = mg.funnel_edges.len();
                    schur_cnt = mg.schur_blocks.len();
                    schur_elim = mg.schur_blocks.iter().map(|b| b.elim_coords.len()).sum();
                    wb_cnt = mg.woodbury_blocks.len();
                    black_box(mg);
                },
                1,
                5,
            );
            println!(
                "corpus {m:16} from_factor_graph={ms:8.2} ms  funnels={funnel_cnt} schur={schur_cnt}(elim={schur_elim}) wb={wb_cnt}"
            );
        }
    }

    println!(
        "\n=== 2. AR(1) Tridiagonal Schur Block (full from_factor_graph & isolated CPR check) ==="
    );
    for &v in &[500usize, 1000, 2000, 4000] {
        let g = build_ar1_tridiag_graph(v);
        let mut n_schur = 0;
        let mut n_colors = 0;
        let iters = if v <= 1000 { 5 } else { 3 };
        let ms = median_ms(
            || {
                let mg = ModelGraph::from_factor_graph("bench", g.clone());
                n_schur = mg.schur_blocks.len();
                n_colors = mg.schur_blocks.first().map_or(0, |b| b.n_colors);
                black_box(mg);
            },
            1,
            iters,
        );
        let edges: Vec<(usize, usize)> = (0..v - 1).map(|i| (i, i + 1)).collect();
        let sp = make_sparsity_from_edges(v, &edges);
        let colors: Vec<usize> = (0..v).map(|i| i % 3).collect();
        let ms_cpr_naive = median_ms(
            || {
                assert!(black_box(naive_cpr_coloring_valid(&sp.adjacency, &colors)));
            },
            1,
            3,
        );
        let ms_cpr_fast = median_ms(
            || {
                assert!(black_box(verify_cpr_coloring(&sp.adjacency, &colors)));
            },
            3,
            9,
        );
        println!(
            "ar1 V={v:4}  from_factor_graph={ms:8.3} ms  schur={n_schur} colors={n_colors}  cpr_check: naive={ms_cpr_naive:7.3} ms vs fast={ms_cpr_fast:6.4} ms ({:.0}x)",
            ms_cpr_naive / ms_cpr_fast.max(1e-9)
        );
    }

    println!("\n=== 3. Wide Linear Predictor (LocalTape::affine + from_factor_graph) ===");
    for &k in &[100usize, 200, 250] {
        let (tape, root) = build_wide_linpred_tape(k);
        let ms_aff = median_ms(
            || {
                let mut t = tape.clone();
                let form = t.affine(root, &|s| (s < k).then_some(s));
                black_box(form);
            },
            2,
            7,
        );
        let g = build_wide_linpred_graph(k, 20);
        let ms_mg = median_ms(
            || {
                let mg = ModelGraph::from_factor_graph("bench", g.clone());
                black_box(mg);
            },
            1,
            3,
        );
        println!(
            "wide_linpred K={k:3}  affine={ms_aff:7.3} ms  from_factor_graph(20 obs)={ms_mg:8.3} ms"
        );
    }

    println!("\n=== 4. Stage-0 planner::compile (Hierarchical Normal, hoist=false) ===");
    for &groups in &[500usize, 1000, 2000, 4000] {
        let g = build_hierarchical_normal(groups, 5);
        let cfg = PlannerConfig {
            hoist_sufficient_statistics: false,
            ..PlannerConfig::default()
        };
        let mut red_dim = 0;
        let iters = if groups <= 1000 { 5 } else { 3 };
        let ms = median_ms(
            || {
                let plan = compile(&g, &cfg).unwrap();
                red_dim = plan.summary.reduced_dim;
                black_box(plan);
            },
            1,
            iters,
        );
        println!("planner G={groups:4}  compile={ms:9.3} ms  reduced_dim={red_dim}");
    }

    println!("\n=== 5. charts::apply_partial_non_center_chart (G=4000) ===");
    {
        let groups = 4000usize;
        let g = build_hierarchical_normal(groups, 5);
        let s_mu = g.blocks()[0].con_offset;
        let s_tau = g.blocks()[1].con_offset;
        let s_th = g.blocks()[2].con_offset;
        let rules: Vec<PartialNonCenterRule> = (0..groups)
            .map(|j| PartialNonCenterRule {
                child_slot: s_th + j,
                scale_parent_slot: s_tau,
                lambda: 0.5,
                beta_shift: 0.0,
                loc_parent_slot: Some(s_mu),
                loc_weight: 1.0,
                loc_offset: 0.0,
            })
            .collect();
        let spec = PartialNonCenterSpec {
            rules,
            block_name: "theta_pnc".into(),
        };
        let ms = median_ms(
            || {
                let mut dec = Vec::new();
                let res = apply_partial_non_center_chart(&g, &spec, &mut dec).unwrap();
                black_box(res);
            },
            1,
            3,
        );
        println!("pnc_chart G={groups:4}  apply_partial_non_center_chart={ms:9.3} ms");
    }

    println!("\n=== 6. HessianSparsity::chromatic_coloring (Arrowhead) ===");
    for &n_local in &[500usize, 1000, 2000, 4000] {
        let sp = build_arrowhead_sparsity(n_local);
        let mut nc = 0;
        let ms = median_ms(
            || {
                let c = sp.chromatic_coloring();
                nc = c.n_colors;
                black_box(c);
            },
            2,
            7,
        );
        println!("arrowhead N={n_local:4}  chromatic_coloring={ms:9.3} ms  n_colors={nc}");
    }
}

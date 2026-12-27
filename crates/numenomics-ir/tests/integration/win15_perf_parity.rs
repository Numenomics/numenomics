//! Exact-math parity tests, bad-condition tests, and release microbenchmarks for 10WH Win #15:
//! - `planner::discrete::{conditional_marginals, Potential::product}`
//! - `graph::eval::FactorGraph::eval_taylor_jet`
//! - `planner::ordinal` cached `ChebRule`
//! - `ode::Rk45` (`epidemic` + `lotka_volterra`)

#![allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    clippy::float_cmp
)]

use crate::common::{fixture, rng};
use numenomics_core::special;
use numenomics_ir::graph::{
    Expr, FactorGraph, FactorKind, FactorNode, LocalTape, SlotSource, TableSpec, UnOp,
};
use numenomics_ir::planner::discrete::{
    DiscreteMarginalSpec, conditional_marginals, min_fill_order,
};
use numenomics_ir::planner::ordinal::{OrderedPrefixSpec, sample_conditional as sample_ordinal};
use numenomics_ir::schema::{SupportConstraint, VarType};
use numenomics_ir::{DensityScratch, ModelGraph};
use serde_json::Value;

struct SliceSrc<'a>(&'a [f64]);

impl SlotSource<f64> for SliceSrc<'_> {
    fn slot(&self, s: usize) -> f64 {
        self.0[s]
    }
    fn disc(&self, _: usize) -> i64 {
        0
    }
}

fn make_table(label: &str, vars: Vec<usize>, cards: Vec<usize>, vals: &[f64]) -> FactorNode {
    let los = vec![0; vars.len()];
    let exprs: Vec<Expr> = vals.iter().map(|&v| Expr::c(v)).collect();
    FactorNode::new(
        label,
        FactorKind::FiniteDiscreteTable(Box::new(TableSpec { vars, cards, los })),
        &exprs,
    )
    .unwrap()
}

/// Exact brute-force enumeration over all `prod(cards)` assignments for small graphs.
fn brute_force_marginals(
    spec: &DiscreteMarginalSpec,
    src: &dyn SlotSource<f64>,
) -> (f64, Vec<Vec<f64>>) {
    let n_vars = spec.cards.len();
    let total_states: usize = spec.cards.iter().product();
    let evaluated: Vec<(Vec<usize>, Vec<usize>, Vec<f64>)> = spec
        .tables
        .iter()
        .map(|t| {
            let FactorKind::FiniteDiscreteTable(ts) = &t.kind else {
                panic!("expected table");
            };
            let vals = t.tape.eval(src, None).unwrap();
            let entries: Vec<f64> = t.args.iter().map(|&a| vals[a as usize]).collect();
            (ts.vars.clone(), ts.cards.clone(), entries)
        })
        .collect();

    let mut log_weights = Vec::with_capacity(total_states);
    let mut assign = vec![0usize; n_vars];
    for mut idx in 0..total_states {
        for k in (0..n_vars).rev() {
            assign[k] = idx % spec.cards[k];
            idx /= spec.cards[k];
        }
        let mut w = 0.0_f64;
        for (vars, cards, entries) in &evaluated {
            let mut e_idx = 0usize;
            for (&v, &c) in vars.iter().zip(cards) {
                e_idx = e_idx * c + assign[v];
            }
            w += entries[e_idx];
        }
        log_weights.push(w);
    }
    let log_z = special::log_sum_exp(&log_weights);
    let mut marg: Vec<Vec<Vec<f64>>> = spec.cards.iter().map(|&c| vec![Vec::new(); c]).collect();
    for (idx, &w) in log_weights.iter().enumerate() {
        let mut tmp = idx;
        for k in (0..n_vars).rev() {
            assign[k] = tmp % spec.cards[k];
            tmp /= spec.cards[k];
        }
        for k in 0..n_vars {
            marg[k][assign[k]].push(w);
        }
    }
    let probs = marg
        .into_iter()
        .map(|per_val| {
            per_val
                .into_iter()
                .map(|ws| (special::log_sum_exp(&ws) - log_z).exp())
                .collect()
        })
        .collect();
    (log_z, probs)
}

/// Independent textbook forward-backward for a chain (unary + adjacent binary tables).
fn reference_chain_fb(unary: &[Vec<f64>], trans: &[Vec<f64>], k: usize) -> Vec<Vec<f64>> {
    let t_len = unary.len();
    let mut alpha = vec![vec![f64::NEG_INFINITY; k]; t_len];
    alpha[0].copy_from_slice(&unary[0]);
    for t in 1..t_len {
        for s in 0..k {
            let terms: Vec<f64> = (0..k)
                .map(|sp| alpha[t - 1][sp] + trans[t - 1][sp * k + s])
                .collect();
            alpha[t][s] = unary[t][s] + special::log_sum_exp(&terms);
        }
    }
    let mut beta = vec![vec![0.0_f64; k]; t_len];
    for t in (0..t_len.saturating_sub(1)).rev() {
        for s in 0..k {
            let terms: Vec<f64> = (0..k)
                .map(|sn| trans[t][s * k + sn] + unary[t + 1][sn] + beta[t + 1][sn])
                .collect();
            beta[t][s] = special::log_sum_exp(&terms);
        }
    }
    (0..t_len)
        .map(|t| {
            let log_m: Vec<f64> = (0..k).map(|s| alpha[t][s] + beta[t][s]).collect();
            let lse = special::log_sum_exp(&log_m);
            log_m.into_iter().map(|v| (v - lse).exp()).collect()
        })
        .collect()
}

fn build_hmm_spec(t_len: usize, k_states: usize, seed: u64) -> DiscreteMarginalSpec {
    let mut r = rng(seed);
    let mut tables = Vec::new();
    let mut scopes = Vec::new();
    for t in 0..t_len {
        let entries: Vec<f64> = (0..k_states).map(|_| 0.7 * r.normal_f64()).collect();
        tables.push(make_table(
            &format!("emit[{t}]"),
            vec![t],
            vec![k_states],
            &entries,
        ));
        scopes.push(vec![t]);
    }
    for t in 0..t_len.saturating_sub(1) {
        let entries: Vec<f64> = (0..k_states * k_states)
            .map(|idx| {
                let i = idx / k_states;
                let j = idx % k_states;
                let diag = if i == j { 0.8 } else { -0.4 };
                diag + 0.3 * r.normal_f64()
            })
            .collect();
        tables.push(make_table(
            &format!("trans[{t}]"),
            vec![t, t + 1],
            vec![k_states, k_states],
            &entries,
        ));
        scopes.push(vec![t, t + 1]);
    }
    let cards = vec![k_states; t_len];
    let los = vec![0; t_len];
    let order = min_fill_order(t_len, &scopes);
    let names = (0..t_len).map(|t| format!("z[{t}]")).collect();
    DiscreteMarginalSpec {
        tables,
        cards,
        los,
        order,
        names,
    }
}

fn assert_marginals_close(got: &[Vec<f64>], want: &[Vec<f64>], tol: f64, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: var count mismatch");
    for (x, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(g.len(), w.len(), "{label}: card mismatch at x={x}");
        let sum: f64 = g.iter().sum();
        assert!(
            (sum - 1.0).abs() < tol,
            "{label}: probabilities at x={x} sum to {sum}"
        );
        for (v, (&gp, &wp)) in g.iter().zip(w).enumerate() {
            assert!(
                (gp - wp).abs() < tol,
                "{label}: x={x} v={v}: got={gp:.15} want={wp:.15} diff={:e}",
                (gp - wp).abs()
            );
        }
    }
}

// ------------------------------------------------------------------------------------
// 1. discrete.rs parity & bad-condition tests
// ------------------------------------------------------------------------------------

#[test]
fn discrete_conditional_marginals_chains_parity() {
    let src = SliceSrc(&[]);
    // Small chains verified against exact brute-force enumeration.
    for &(t_len, k_states) in &[(1usize, 3usize), (2, 4), (6, 3)] {
        let spec = build_hmm_spec(t_len, k_states, 700 + t_len as u64);
        let got = conditional_marginals(&spec, &src).unwrap();
        let (want_z, want) = brute_force_marginals(&spec, &src);
        assert_marginals_close(&got, &want, 1e-12, &format!("chain T={t_len} K={k_states}"));
        let mut g = FactorGraph::new();
        g.add_factor("m", FactorKind::DiscreteMarginal(Box::new(spec)), &[])
            .unwrap();
        let got_z = g.eval_log_density(&[]).unwrap();
        assert!((got_z - want_z).abs() < 1e-12);
    }

    // Longer chains (T=15, 30) verified against independent textbook forward-backward.
    for &(t_len, k_states) in &[(15usize, 4usize), (30, 4)] {
        let mut r = rng(800 + t_len as u64);
        let unary: Vec<Vec<f64>> = (0..t_len)
            .map(|_| (0..k_states).map(|_| 0.9 * r.normal_f64()).collect())
            .collect();
        let trans: Vec<Vec<f64>> = (0..t_len - 1)
            .map(|_| {
                (0..k_states * k_states)
                    .map(|_| 0.5 * r.normal_f64())
                    .collect()
            })
            .collect();
        let mut tables = Vec::new();
        let mut scopes = Vec::new();
        for t in 0..t_len {
            tables.push(make_table(
                &format!("u[{t}]"),
                vec![t],
                vec![k_states],
                &unary[t],
            ));
            scopes.push(vec![t]);
        }
        for t in 0..t_len - 1 {
            tables.push(make_table(
                &format!("p[{t}]"),
                vec![t, t + 1],
                vec![k_states, k_states],
                &trans[t],
            ));
            scopes.push(vec![t, t + 1]);
        }
        let spec = DiscreteMarginalSpec {
            tables,
            cards: vec![k_states; t_len],
            los: vec![0; t_len],
            order: min_fill_order(t_len, &scopes),
            names: (0..t_len).map(|t| format!("z[{t}]")).collect(),
        };
        let got = conditional_marginals(&spec, &src).unwrap();
        let want = reference_chain_fb(&unary, &trans, k_states);
        assert_marginals_close(
            &got,
            &want,
            1e-12,
            &format!("long chain T={t_len} K={k_states}"),
        );
    }
}

#[test]
fn discrete_conditional_marginals_branching_trees_and_cyclic_loopy_graphs() {
    let src = SliceSrc(&[]);
    let mut r = rng(901);

    // 1. Branching tree (7 nodes, mixed cardinalities [2, 3, 2, 3, 2, 2, 3]) + unsorted table vars.
    let tree_cards = vec![2, 3, 2, 3, 2, 2, 3];
    let tree_edges = [(0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)];
    let mut tables = Vec::new();
    let mut scopes = Vec::new();
    for (v, &c) in tree_cards.iter().enumerate() {
        let vals: Vec<f64> = (0..c).map(|_| r.normal_f64()).collect();
        tables.push(make_table(&format!("u[{v}]"), vec![v], vec![c], &vals));
        scopes.push(vec![v]);
    }
    for (idx, &(a, b)) in tree_edges.iter().enumerate() {
        let (v0, v1) = if idx % 2 == 1 { (b, a) } else { (a, b) }; // test reversed var order!
        let vals: Vec<f64> = (0..tree_cards[v0] * tree_cards[v1])
            .map(|_| 0.8 * r.normal_f64())
            .collect();
        tables.push(make_table(
            &format!("e[{idx}]"),
            vec![v0, v1],
            vec![tree_cards[v0], tree_cards[v1]],
            &vals,
        ));
        scopes.push(vec![v0, v1]);
    }
    let tree_spec = DiscreteMarginalSpec {
        tables,
        cards: tree_cards.clone(),
        los: vec![0; tree_cards.len()],
        order: min_fill_order(tree_cards.len(), &scopes),
        names: (0..tree_cards.len()).map(|i| format!("t[{i}]")).collect(),
    };
    let got_tree = conditional_marginals(&tree_spec, &src).unwrap();
    let (_, want_tree) = brute_force_marginals(&tree_spec, &src);
    assert_marginals_close(&got_tree, &want_tree, 1e-12, "branching tree");

    // 2. Cyclic / loopy 2x3 grid (6 nodes, two 4-cycles + a ternary factor on a triangle).
    let grid_cards = vec![2, 3, 2, 2, 3, 2];
    let grid_edges = [(0, 1), (1, 2), (3, 4), (4, 5), (0, 3), (1, 4), (2, 5)];
    let mut g_tables = Vec::new();
    let mut g_scopes = Vec::new();
    for (v, &c) in grid_cards.iter().enumerate() {
        let vals: Vec<f64> = (0..c).map(|_| 0.7 * r.normal_f64()).collect();
        g_tables.push(make_table(&format!("gu[{v}]"), vec![v], vec![c], &vals));
        g_scopes.push(vec![v]);
    }
    for (idx, &(a, b)) in grid_edges.iter().enumerate() {
        let vals: Vec<f64> = (0..grid_cards[a] * grid_cards[b])
            .map(|_| 0.6 * r.normal_f64())
            .collect();
        g_tables.push(make_table(
            &format!("ge[{idx}]"),
            vec![a, b],
            vec![grid_cards[a], grid_cards[b]],
            &vals,
        ));
        g_scopes.push(vec![a, b]);
    }
    // Add a ternary factor over (0, 1, 4) creating a triangle inside the grid.
    let tri_vals: Vec<f64> = (0..grid_cards[0] * grid_cards[1] * grid_cards[4])
        .map(|_| 0.5 * r.normal_f64())
        .collect();
    g_tables.push(make_table(
        "tri",
        vec![4, 0, 1], // unsorted 3-way scope!
        vec![grid_cards[4], grid_cards[0], grid_cards[1]],
        &tri_vals,
    ));
    g_scopes.push(vec![4, 0, 1]);
    let grid_spec = DiscreteMarginalSpec {
        tables: g_tables,
        cards: grid_cards.clone(),
        los: vec![0; grid_cards.len()],
        order: min_fill_order(grid_cards.len(), &g_scopes),
        names: (0..grid_cards.len()).map(|i| format!("g[{i}]")).collect(),
    };
    let got_grid = conditional_marginals(&grid_spec, &src).unwrap();
    let (_, want_grid) = brute_force_marginals(&grid_spec, &src);
    assert_marginals_close(&got_grid, &want_grid, 1e-12, "cyclic 2x3 grid + ternary");
}

#[test]
fn discrete_conditional_marginals_bad_conditions() {
    let src = SliceSrc(&[]);
    let inf = f64::NEG_INFINITY;

    // 1. Hard constraints (-inf transitions & zero-probability states) on a branching + loopy graph.
    let cards = vec![3, 3, 3, 3];
    let tables = vec![
        make_table("u0", vec![0], vec![3], &[0.2, inf, -0.5]),
        make_table(
            "e01",
            vec![0, 1],
            vec![3, 3],
            &[0.1, inf, 0.3, inf, 0.0, inf, inf, 0.4, -0.2],
        ),
        make_table(
            "e12",
            vec![1, 2],
            vec![3, 3],
            &[inf, 0.5, 0.2, 0.1, inf, 0.0, 0.3, 0.2, inf],
        ),
        make_table(
            "e23",
            vec![2, 3],
            vec![3, 3],
            &[0.0, inf, 0.1, 0.2, 0.3, inf, inf, -0.1, 0.4],
        ),
        make_table(
            "e03",
            vec![0, 3],
            vec![3, 3],
            &[0.5, 0.0, inf, 0.0, 0.0, 0.0, inf, 0.2, 0.1],
        ),
    ];
    let scopes = vec![vec![0], vec![0, 1], vec![1, 2], vec![2, 3], vec![0, 3]];
    let hard_spec = DiscreteMarginalSpec {
        tables,
        cards: cards.clone(),
        los: vec![0; 4],
        order: min_fill_order(4, &scopes),
        names: (0..4).map(|i| format!("h[{i}]")).collect(),
    };
    let got_hard = conditional_marginals(&hard_spec, &src).unwrap();
    let (_, want_hard) = brute_force_marginals(&hard_spec, &src);
    assert_marginals_close(&got_hard, &want_hard, 1e-12, "hard -inf constraints");
    assert_eq!(
        got_hard[0][1], 0.0,
        "forbidden state must have exact 0.0 prob"
    );

    // 2. Extreme shifts (+500 / -500) testing overflow/underflow safety.
    for shift in [500.0_f64, -500.0_f64] {
        let tables = vec![
            make_table(
                "u0",
                vec![0],
                vec![3],
                &[shift + 0.1, shift - 0.3, shift + 0.7],
            ),
            make_table(
                "e01",
                vec![0, 1],
                vec![3, 2],
                &[
                    shift,
                    shift + 0.5,
                    shift - 0.2,
                    shift + 0.4,
                    shift + 0.9,
                    shift - 0.1,
                ],
            ),
            make_table("u1", vec![1], vec![2], &[shift - 0.4, shift + 0.2]),
        ];
        let spec = DiscreteMarginalSpec {
            tables,
            cards: vec![3, 2],
            los: vec![0, 0],
            order: vec![0, 1],
            names: vec!["a".into(), "b".into()],
        };
        let got = conditional_marginals(&spec, &src).unwrap();
        let (_, want) = brute_force_marginals(&spec, &src);
        assert_marginals_close(&got, &want, 1e-12, &format!("extreme shift {shift}"));
    }

    // 3. Disconnected components + K=1 single-state variable + unconstrained variable (no table).
    let disc_cards = vec![2, 2, 1, 3, 2]; // (0-1) comp 1, (2) K=1, (3) unconstrained, (4) unary only
    let disc_tables = vec![
        make_table("e01", vec![0, 1], vec![2, 2], &[0.3, -0.7, 0.5, 0.1]),
        make_table("u2", vec![2], vec![1], &[-1.2]),
        make_table("u4", vec![4], vec![2], &[0.4, -0.6]),
    ];
    let disc_scopes = vec![vec![0, 1], vec![2], vec![4]];
    let disc_spec = DiscreteMarginalSpec {
        tables: disc_tables,
        cards: disc_cards.clone(),
        los: vec![0; 5],
        order: min_fill_order(5, &disc_scopes),
        names: (0..5).map(|i| format!("d[{i}]")).collect(),
    };
    let got_disc = conditional_marginals(&disc_spec, &src).unwrap();
    let (_, want_disc) = brute_force_marginals(&disc_spec, &src);
    assert_marginals_close(
        &got_disc,
        &want_disc,
        1e-12,
        "disconnected + K=1 + unconstrained",
    );
    assert!((got_disc[2][0] - 1.0).abs() < 1e-15);
    for &p in &got_disc[3] {
        assert!((p - 1.0 / 3.0).abs() < 1e-14);
    }

    // 4. All-impossible (-inf everywhere) returns NaN cleanly without panic.
    let imp_spec = DiscreteMarginalSpec {
        tables: vec![make_table("imp", vec![0], vec![2], &[inf, inf])],
        cards: vec![2],
        los: vec![0],
        order: vec![0],
        names: vec!["x".into()],
    };
    let got_imp = conditional_marginals(&imp_spec, &src).unwrap();
    assert!(got_imp[0].iter().all(|v| v.is_nan()));
}

// ------------------------------------------------------------------------------------
// 2. graph/eval.rs (`eval_taylor_jet`) parity & bad-condition tests
// ------------------------------------------------------------------------------------

#[test]
fn taylor_jet_all_var_types_and_extremes_match_reference() {
    let mut g = FactorGraph::new();
    let cont = g
        .add_block("cont", VarType::Continuous, &[4], false)
        .unwrap();
    let dirac = g
        .add_block("dirac", VarType::DiracAtom { slab_scale: 1.5 }, &[2], false)
        .unwrap();
    let lb = g
        .add_block(
            "lb",
            VarType::Constrained(SupportConstraint::LowerBound(-2.5)),
            &[5],
            false,
        )
        .unwrap();
    let ub = g
        .add_block(
            "ub",
            VarType::Constrained(SupportConstraint::UpperBound(4.0)),
            &[3],
            false,
        )
        .unwrap();
    let bnd = g
        .add_block(
            "bnd",
            VarType::Constrained(SupportConstraint::Bounded { lo: -1.5, hi: 3.5 }),
            &[4],
            false,
        )
        .unwrap();
    let ord = g
        .add_block(
            "ord",
            VarType::Constrained(SupportConstraint::Ordered),
            &[4],
            false,
        )
        .unwrap();
    let smx = g
        .add_block(
            "smx",
            VarType::Constrained(SupportConstraint::Simplex),
            &[4],
            false,
        )
        .unwrap();
    let d_ord = g
        .add_block("d_ord", VarType::Ordinal { lo: 1, hi: 3 }, &[1], true)
        .unwrap();
    let d_cat = g
        .add_block("d_cat", VarType::Categorical { k: 3 }, &[1], true)
        .unwrap();

    // Couple every block into smooth nonlinear factors.
    for i in 0..4 {
        g.add_factor(
            format!("c[{i}]"),
            FactorKind::Normal,
            &[g.var(cont, i), g.var(bnd, i), Expr::c(1.3)],
        )
        .unwrap();
    }
    for i in 0..2 {
        g.add_factor(
            format!("dr[{i}]"),
            FactorKind::StudentT,
            &[g.var(dirac, i), Expr::c(3.0), Expr::c(0.2), Expr::c(1.1)],
        )
        .unwrap();
    }
    for i in 0..5 {
        g.add_factor(
            format!("lb[{i}]"),
            FactorKind::Normal,
            &[g.var(lb, i), Expr::c(0.5), Expr::c(1.2)],
        )
        .unwrap();
    }
    for i in 0..3 {
        g.add_factor(
            format!("ub[{i}]"),
            FactorKind::Normal,
            &[g.var(ub, i), Expr::c(1.0), Expr::c(0.9)],
        )
        .unwrap();
    }
    g.add_factor(
        "ol",
        FactorKind::OrderedLogistic { k: 2, n_cat: 5 },
        &[
            g.var(cont, 0),
            g.var(ord, 0),
            g.var(ord, 1),
            g.var(ord, 2),
            g.var(ord, 3),
        ],
    )
    .unwrap();
    g.add_factor(
        "ord_prior",
        FactorKind::Normal,
        &[g.var(ord, 2), g.var(d_ord, 0), Expr::c(2.0)],
    )
    .unwrap();
    g.add_factor(
        "smx_expr",
        FactorKind::Expression,
        &[g.var(smx, 0).ln() * Expr::c(1.5)
            + g.var(smx, 1).ln() * Expr::c(2.0)
            + g.var(smx, 2).ln() * Expr::c(0.8)
            + g.var(smx, 3).ln() * Expr::c(1.2)
            + (g.var(cont, 1) * g.var(d_cat, 0)).apply(UnOp::Sin)],
    )
    .unwrap();

    let d = g.dim();
    let mut r = rng(1234);
    let disc = [2i64, 1i64];

    // Check normal-scale and extreme-value points against first-order exact grad and central-FD Hessian diagonal.
    for &scale in &[0.4_f64, 1.5, 4.0] {
        let theta: Vec<f64> = (0..d).map(|_| scale * r.normal_f64()).collect();
        let jet = g.eval_taylor_jet_mixed(&theta, &disc).unwrap();
        assert!(jet.val.is_finite(), "scale={scale}: non-finite val");
        let mut grad_ref = vec![0.0; d];
        let val_ref = g
            .eval_log_density_grad_mixed(&theta, &disc, &mut grad_ref)
            .unwrap();
        assert!((jet.val - val_ref).abs() < 1e-12 * (1.0 + val_ref.abs()));
        for i in 0..d {
            assert!(
                (jet.grad[i] - grad_ref[i]).abs() < 1e-11 * (1.0 + grad_ref[i].abs()),
                "scale={scale} grad[{i}]: {} vs {}",
                jet.grad[i],
                grad_ref[i]
            );
            // Central difference of exact gradient gives ~1e-9 accuracy on Hessian diagonal!
            let h = 1e-5;
            let mut tp = theta.clone();
            let mut tm = theta.clone();
            tp[i] += h;
            tm[i] -= h;
            let mut gp = vec![0.0; d];
            let mut gm = vec![0.0; d];
            g.eval_log_density_grad_mixed(&tp, &disc, &mut gp).unwrap();
            g.eval_log_density_grad_mixed(&tm, &disc, &mut gm).unwrap();
            let h_fd = (gp[i] - gm[i]) / (2.0 * h);
            assert!(
                (jet.hess_diag[i] - h_fd).abs() < 1e-5 * (1.0 + h_fd.abs()),
                "scale={scale} hess_diag[{i}]: {} vs {h_fd}",
                jet.hess_diag[i]
            );
        }
    }

    // Out-of-support discrete assignment must return -inf with zero grad and hess_diag.
    let theta = vec![0.1; d];
    let bad = g.eval_taylor_jet_mixed(&theta, &[99, 1]).unwrap();
    assert_eq!(bad.val, f64::NEG_INFINITY);
    assert!(bad.grad.iter().all(|&v| v == 0.0));
    assert!(bad.hess_diag.iter().all(|&v| v == 0.0));
}

#[test]
fn taylor_jet_large_elementwise_block_matches_closed_form() {
    let d = 64usize;
    let g = build_lower_bound_graph(d);
    let mut r = rng(5678);
    let theta: Vec<f64> = (0..d).map(|_| 0.8 * r.normal_f64()).collect();
    let jet = g.eval_taylor_jet(&theta).unwrap();

    // For x_i = exp(y_i), factor Normal(x_i | mu=1, sigma=0.5) + log|J| = y_i:
    // f(y_i) = -0.5 * ((e^{y_i} - 1)/0.5)^2 + y_i + const
    // f'(y_i) = -4 * e^{y_i} * (e^{y_i} - 1) + 1
    // f''(y_i) = -4 * e^{y_i} * (2 e^{y_i} - 1)
    for (i, &y) in theta.iter().enumerate() {
        let e = y.exp();
        let want_g = -4.0 * e * (e - 1.0) + 1.0;
        let want_h = -4.0 * e * (2.0 * e - 1.0);
        assert!(
            (jet.grad[i] - want_g).abs() < 1e-12 * (1.0 + want_g.abs()),
            "grad[{i}]: {} vs {want_g}",
            jet.grad[i]
        );
        assert!(
            (jet.hess_diag[i] - want_h).abs() < 1e-12 * (1.0 + want_h.abs()),
            "hess_diag[{i}]: {} vs {want_h}",
            jet.hess_diag[i]
        );
    }
}

// ------------------------------------------------------------------------------------
// 3. planner/ordinal.rs cached ChebRule parity, concurrency & boundary tests
// ------------------------------------------------------------------------------------

#[test]
fn ordinal_cached_cheb_rule_degrees_concurrency_and_boundaries() {
    // Test multiple degrees including inline cache (<=64) and overflow cache (>64: 72).
    let degrees = [4usize, 12, 24, 32, 72];
    let theta = [-1.5_f64, 2.5_f64];

    // Reference: high-degree (deg=48) evaluation for weighted m=2 Normal(0, 1.5) cutpoints.
    let ref_g = build_weighted_ordinal_graph(2, 48, 1.5);
    let ref_val = ref_g.eval_log_density(&theta).unwrap();

    let mut baselines = Vec::new();
    for &deg in &degrees {
        let g = build_weighted_ordinal_graph(2, deg, 1.5);
        let v1 = g.eval_log_density(&theta).unwrap();
        let v2 = g.eval_log_density(&theta).unwrap();
        assert_eq!(
            v1.to_bits(),
            v2.to_bits(),
            "cached eval must be bit-identical"
        );
        if deg >= 12 {
            assert!(
                (v1 - ref_val).abs() < 1e-12,
                "deg={deg}: {v1} vs ref={ref_val}"
            );
        }
        baselines.push((deg, v1));
    }

    // Multi-threaded concurrent access across all degrees (including cold/warm overflow cache).
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for tid in 0..8usize {
            let baselines_ref = &baselines;
            handles.push(s.spawn(move || {
                for &(deg, want) in baselines_ref {
                    let g = build_weighted_ordinal_graph(2, deg, 1.5);
                    for _ in 0..5 {
                        let got = g.eval_log_density(&theta).unwrap();
                        assert_eq!(
                            got.to_bits(),
                            want.to_bits(),
                            "thread {tid} deg={deg}: {got} vs {want}"
                        );
                    }
                    // Also exercise sample_conditional concurrently.
                    let FactorKind::OrderedPrefixMarginal(spec) = &g.factors()[0].kind else {
                        unreachable!();
                    };
                    let mut r = rng(1000 + tid as u64 + deg as u64);
                    let draw = sample_ordinal(spec, &SliceSrc(&theta), &mut r).unwrap();
                    assert_eq!(draw.len(), 2);
                    assert!(theta[0] < draw[0] && draw[0] < draw[1] && draw[1] < theta[1]);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    });

    // Boundary & extreme cutpoint tests:
    let g24 = build_weighted_ordinal_graph(3, 24, 1.0);
    // Very narrow interval (width = 1e-6)
    let v_narrow = g24.eval_log_density(&[0.0, 1e-6]).unwrap();
    assert!(v_narrow.is_finite(), "narrow interval: {v_narrow}");
    // Wide interval (width = 20.0)
    let v_wide = g24.eval_log_density(&[-10.0, 10.0]).unwrap();
    assert!(v_wide.is_finite(), "wide interval: {v_wide}");
    // Far-shifted interval [10.0, 12.0] (deep tail of Normal(0, 1))
    let v_tail = g24.eval_log_density(&[10.0, 12.0]).unwrap();
    assert!(v_tail.is_finite(), "far tail interval: {v_tail}");
    // Invalid non-increasing bounds must return Err
    assert!(g24.eval_log_density(&[2.0, 2.0]).is_err());
    assert!(g24.eval_log_density(&[3.0, 1.0]).is_err());
}

fn build_lower_bound_graph(d: usize) -> FactorGraph {
    let mut g = FactorGraph::new();
    let x = g
        .add_block(
            "x",
            VarType::Constrained(SupportConstraint::LowerBound(0.0)),
            &[d],
            false,
        )
        .unwrap();
    for i in 0..d {
        g.add_factor(
            format!("f[{i}]"),
            FactorKind::Normal,
            &[g.var(x, i), Expr::c(1.0), Expr::c(0.5)],
        )
        .unwrap();
    }
    g
}

fn build_weighted_ordinal_graph(m: usize, degree: usize, sigma: f64) -> FactorGraph {
    let mut g = FactorGraph::new();
    let bounds = g
        .add_block("bounds", VarType::Continuous, &[2], false)
        .unwrap();
    let mut bound_tape = LocalTape::new();
    let lo_root = bound_tape.push_expr(&g.var(bounds, 0));
    let hi_root = bound_tape.push_expr(&g.var(bounds, 1));
    let mut weights = Vec::with_capacity(m);
    for j in 0..m {
        let mut node = FactorNode::new(
            format!("w[{j}]"),
            FactorKind::Normal,
            &[Expr::Hole, Expr::c(0.0), Expr::c(sigma)],
        )
        .unwrap();
        node.scope.clear();
        weights.push(vec![node]);
    }
    let spec = OrderedPrefixSpec {
        m,
        weights,
        bound_tape,
        lo_root,
        hi_root,
        degree,
        names: (0..m).map(|j| format!("c[{j}]")).collect(),
    };
    g.add_factor(
        "ord_prefix",
        FactorKind::OrderedPrefixMarginal(Box::new(spec)),
        &[],
    )
    .unwrap();
    g
}

/// Run with:
/// `flock ~/.cache/10wh/timing.lock cargo test --release -p numenomics-ir --test integration win15_perf_parity::bench_win15_targets -- --ignored --nocapture`
#[test]
#[ignore = "microbenchmark"]
fn bench_win15_targets() {
    use std::hint::black_box;
    use std::time::Instant;

    let src = SliceSrc(&[]);

    // 1. discrete::conditional_marginals + marginal_log_density (Potential::product)
    for &(t_len, k_states, iters) in &[
        (10usize, 4usize, 1_000usize),
        (30, 4, 500),
        (50, 4, 200),
        (30, 8, 200),
    ] {
        let spec = build_hmm_spec(t_len, k_states, 101);
        let mut g = FactorGraph::new();
        g.add_factor(
            "disc_marg",
            FactorKind::DiscreteMarginal(Box::new(spec.clone())),
            &[],
        )
        .unwrap();
        black_box(g.eval_log_density(&[]).unwrap());
        black_box(conditional_marginals(&spec, &src).unwrap());

        let m_iters = (iters * 2).max(400);
        let t0 = Instant::now();
        for _ in 0..m_iters {
            black_box(g.eval_log_density(&[]).unwrap());
        }
        let marg_us = t0.elapsed().as_secs_f64() * 1e6 / m_iters as f64;

        let t1 = Instant::now();
        for _ in 0..iters {
            black_box(conditional_marginals(&spec, &src).unwrap());
        }
        let cond_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
        eprintln!(
            "discrete T={t_len:2} K={k_states}: marginal={marg_us:8.2} us  conditional_marginals={cond_us:10.2} us"
        );
    }

    // 2. FactorGraph::eval_taylor_jet on LowerBound(0) block
    for &(d, iters) in &[(50usize, 1_000usize), (100, 1_000), (250, 500), (500, 200)] {
        let g = build_lower_bound_graph(d);
        let mut r = rng(202);
        let theta: Vec<f64> = (0..d).map(|_| 0.3 * r.normal_f64()).collect();
        black_box(g.eval_taylor_jet(&theta).unwrap());
        let t0 = Instant::now();
        for _ in 0..iters {
            black_box(g.eval_taylor_jet(&theta).unwrap());
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        eprintln!("taylor_jet LowerBound(0) D={d:3}: {us:9.2} us");
    }

    // 3. ordinal::marginal_log_density (weighted m=3, deg=24, panels=1 and panels=8)
    for &(label, sigma, iters) in &[
        ("panels=1", 10.0_f64, 2_000usize),
        ("panels=8", 1.0_f64, 500usize),
    ] {
        let g = build_weighted_ordinal_graph(3, 24, sigma);
        let theta = [-2.0_f64, 2.0_f64];
        black_box(g.eval_log_density(&theta).unwrap());
        let t0 = Instant::now();
        for _ in 0..iters {
            black_box(g.eval_log_density(&theta).unwrap());
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        eprintln!("ordinal weighted m=3 deg=24 {label}: {us:8.2} us");
    }

    // 4. ode::Rk45 via epidemic.mir (CompiledDensity)
    let mir = fixture("stan_density/epidemic.mir");
    let json: Value = serde_json::from_str(&fixture("stan_density/epidemic.json")).unwrap();
    let model = ModelGraph::from_stan_mir(&mir, None, &json["data"].to_string()).unwrap();
    let density = model.compile_density().unwrap();
    let pt: Vec<f64> = json["points"][0]["x"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let mut scratch = DensityScratch::default();
    let mut grad = vec![0.0; density.dim()];
    black_box(density.log_density_grad(&pt, &mut grad, &mut scratch));
    let ode_iters = 500usize;
    let t0 = Instant::now();
    for _ in 0..ode_iters {
        black_box(density.log_density_grad(&pt, &mut grad, &mut scratch));
    }
    let ode_grad_us = t0.elapsed().as_secs_f64() * 1e6 / ode_iters as f64;
    let t1 = Instant::now();
    for _ in 0..ode_iters {
        black_box(density.log_density(&pt, &mut scratch));
    }
    let ode_val_us = t1.elapsed().as_secs_f64() * 1e6 / ode_iters as f64;
    eprintln!(
        "ode epidemic.mir: log_density_grad={ode_grad_us:8.2} us  log_density={ode_val_us:8.2} us"
    );
}

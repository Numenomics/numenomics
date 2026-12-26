//! Regression tests for Win #52 (`vmath::tanh` / `sigmoid`, dual-`Index` `Op::Map2`, and
//! vectorized `Program::reverse` unary adjoints) exercised through the public IR surface.

use numenomics_ir::graph::Expr;
use numenomics_ir::{CompiledScalarExpr, ExprBatch, ExprBatchScratch};

#[test]
fn expr_batch_specialized_unaries_and_large_sigmoid_match_exact_gradients() {
    let dim = 24;
    let mut exprs = Vec::new();
    for i in 0..dim {
        let a = Expr::slot(i);
        let b = Expr::slot((i * 5 + 3) % dim);
        let e = a.clone().square()
            + a.clone().ln()
            + a.clone().recip()
            + a.clone().sqrt()
            + a.sigmoid()
            + b.clone().square()
            + (Expr::c(2.0) * (Expr::c(2.0) * (b - Expr::c(1.0))).sigmoid() - Expr::c(1.0));
        exprs.push(CompiledScalarExpr::from_expr(&e));
    }
    let batch = ExprBatch::compile(exprs.iter(), dim).unwrap();
    #[allow(clippy::cast_precision_loss)]
    let u: Vec<f64> = (0..dim).map(|i| 0.4 + 0.15 * i as f64).collect();
    #[allow(clippy::cast_precision_loss)]
    let seeds: Vec<f64> = (0..dim).map(|i| 0.5 + 0.1 * (i % 5) as f64).collect();
    let mut sc = ExprBatchScratch::default();
    let mut out = vec![0.0; dim];
    batch.eval(&u, &mut out, &mut sc);
    let mut grad = vec![0.0; dim];
    batch.accumulate_vjp(&seeds, &mut grad, &mut sc);

    let h = 1e-6;
    let eval_dot = |pt: &[f64]| -> f64 {
        let mut s = ExprBatchScratch::default();
        let mut o = vec![0.0; dim];
        batch.eval(pt, &mut o, &mut s);
        o.iter().zip(&seeds).map(|(a, b)| a * b).sum()
    };
    for i in 0..dim {
        let (mut up, mut um) = (u.clone(), u.clone());
        up[i] += h;
        um[i] -= h;
        let fd = (eval_dot(&up) - eval_dot(&um)) / (2.0 * h);
        assert!(
            (grad[i] - fd).abs() <= 1e-8 * fd.abs().max(1.0),
            "dim {i}: got {} vs fd {fd}",
            grad[i]
        );
    }

    // Large-argument sigmoid must preserve non-zero cancellation-free derivative.
    let sig_exprs: Vec<CompiledScalarExpr> = (0..8)
        .map(|i| CompiledScalarExpr::from_expr(&Expr::slot(i).sigmoid()))
        .collect();
    let sig_batch = ExprBatch::compile(sig_exprs.iter(), 8).unwrap();
    let big_u: [f64; 8] = [-40.0, -25.0, -10.0, 0.0, 10.0, 25.0, 35.0, 40.0];
    let mut sig_out = [0.0; 8];
    let mut sig_grad = [0.0; 8];
    sig_batch.eval(&big_u, &mut sig_out, &mut sc);
    sig_batch.accumulate_vjp(&[1.0; 8], &mut sig_grad, &mut sc);
    for (i, (&x, &g)) in big_u.iter().zip(&sig_grad).enumerate() {
        let e = (-x.abs()).exp();
        let want = e / ((1.0 + e) * (1.0 + e));
        assert!(
            (g - want).abs() <= 2e-15 * want,
            "sigmoid grad[{i}] at x={x}: {g:e} vs {want:e}"
        );
        assert!(g > 0.0);
    }
}

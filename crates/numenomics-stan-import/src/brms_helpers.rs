//! Structurally-verified recognition of canonical `brms` `functions {}` helpers.
//!
//! Every helper is verified against its exact Stan parameter signature AND AST body
//! semantics (plus shadow checks on all built-in functions referenced in the body).
//! Name-only matching is strictly forbidden: a custom body under a colliding name
//! fails verification and falls through to normal refusal.

use crate::ast::{
    ParsedFn, StanBaseType, StanBinOp, StanDecl, StanExpr, StanFnParam, StanIndex, StanNum,
    StanProgram, StanStmt, StanUnOp,
};
use std::collections::{BTreeMap, BTreeSet};

/// Verified zero-inflated vs. hurdle count family semantics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ZeroModelKind {
    ZeroInflated,
    Hurdle,
}

/// Verified count kernel and link parameterization inside a zero-inflated/hurdle helper.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CountKernelKind {
    Poisson,
    PoissonLog,
    NegBin2,
    NegBin2Log,
}

/// Verified zero-probability link parameterization (`bernoulli_lpmf` vs. `bernoulli_logit_lpmf`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ZeroProbLink {
    Prob,
    Logit,
}

/// Verified `brms` zero-inflated / hurdle `_lpmf` specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ZeroInflatedHurdleSpec {
    pub(crate) kind: ZeroModelKind,
    pub(crate) count: CountKernelKind,
    pub(crate) zero_prob: ZeroProbLink,
}

/// Verified `brms` Gaussian process helper (`gp_exp_quad`, `gp_matern32`, `gp_matern52`,
/// `gp_exponential`, legacy `gp`) with exact diagonal jitter extracted from the Stan body.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GpHelperSpec {
    /// Canonical Stan covariance built-in name (e.g. `"gp_exp_quad_cov"`).
    pub(crate) cov_stan_name: &'static str,
    /// Strictly positive diagonal jitter literal extracted from the Stan body (e.g. `1e-12`).
    pub(crate) jitter: f64,
    /// Whether the Stan body includes the `else` ARD product branch for `rows(lscale) > 1`.
    pub(crate) supports_ard: bool,
}

/// Verified `brms` monotonic predictor helper `mo(vector scale, int i)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MonotonicSpec;

/// Structurally-verified canonical `brms` helper semantics.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum VerifiedHelper {
    ZeroInflatedOrHurdle(ZeroInflatedHurdleSpec),
    GpKernel(GpHelperSpec),
    Monotonic(MonotonicSpec),
}

/// Verifies all non-overloaded structured functions in `program.parsed_functions`.
pub(crate) fn verify_all(program: &StanProgram) -> BTreeMap<String, VerifiedHelper> {
    let mut out = BTreeMap::new();
    for (name, parsed_fn) in &program.parsed_functions {
        if program.overloaded_functions.contains(name) {
            continue;
        }
        if let Some(spec) = try_verify_zero_inflated_or_hurdle(parsed_fn, &program.functions) {
            out.insert(name.clone(), VerifiedHelper::ZeroInflatedOrHurdle(spec));
        } else if let Some(spec) = try_verify_gp_helper(parsed_fn, &program.functions) {
            out.insert(name.clone(), VerifiedHelper::GpKernel(spec));
        } else if let Some(spec) = try_verify_monotonic(parsed_fn, &program.functions) {
            out.insert(name.clone(), VerifiedHelper::Monotonic(spec));
        }
    }
    out
}

const fn param(base: StanBaseType, array_rank: usize) -> StanFnParam {
    StanFnParam { base, array_rank }
}

fn strip_parens(mut expr: &StanExpr) -> &StanExpr {
    while let StanExpr::Paren(inner) = expr {
        expr = inner;
    }
    expr
}

fn ident(expr: &StanExpr) -> Option<&str> {
    match strip_parens(expr) {
        StanExpr::Ident(s) => Some(s.as_str()),
        _ => None,
    }
}

fn is_int(expr: &StanExpr, expected: i64) -> bool {
    matches!(strip_parens(expr), StanExpr::Num(StanNum::Int(n)) if *n == expected)
}

fn is_zero_num(expr: &StanExpr) -> bool {
    matches!(strip_parens(expr), StanExpr::Num(n) if n.is_zero())
}

fn is_one_num(expr: &StanExpr) -> bool {
    matches!(strip_parens(expr), StanExpr::Num(n) if n.is_one())
}

fn pos_literal_f64(expr: &StanExpr) -> Option<f64> {
    let v = match strip_parens(expr) {
        StanExpr::Num(StanNum::Float(v)) => *v,
        #[allow(clippy::cast_precision_loss)]
        StanExpr::Num(StanNum::Int(n)) => *n as f64,
        _ => return None,
    };
    (v.is_finite() && v > 0.0).then_some(v)
}

fn is_eq_int(cond: &StanExpr, var: &str, k: i64) -> bool {
    let StanExpr::Binary {
        op: StanBinOp::Eq,
        lhs,
        rhs,
    } = strip_parens(cond)
    else {
        return false;
    };
    (ident(lhs) == Some(var) && is_int(rhs, k)) || (is_int(lhs, k) && ident(rhs) == Some(var))
}

fn single_return(stmts: &[StanStmt]) -> Option<&StanExpr> {
    match stmts {
        [StanStmt::Return { expr, .. }] => Some(expr),
        _ => None,
    }
}

fn not_shadowed(defined_fns: &BTreeSet<String>, builtin: &str) -> bool {
    !defined_fns.contains(builtin)
}

fn match_bernoulli(
    expr: &StanExpr,
    outcome: i64,
    prob_param: &str,
    defined_fns: &BTreeSet<String>,
) -> Option<ZeroProbLink> {
    let StanExpr::DistCall { name, value, args } = strip_parens(expr) else {
        return None;
    };
    let link = match name.as_str() {
        "bernoulli_lpmf" => ZeroProbLink::Prob,
        "bernoulli_logit_lpmf" => ZeroProbLink::Logit,
        _ => return None,
    };
    if !not_shadowed(defined_fns, name) {
        return None;
    }
    if !is_int(value, outcome) {
        return None;
    }
    match args.as_slice() {
        [p] if ident(p) == Some(prob_param) => Some(link),
        _ => None,
    }
}

fn match_count_dist(
    expr: &StanExpr,
    expect_zero_outcome: bool,
    y_param: &str,
    count_params: &[&str],
    defined_fns: &BTreeSet<String>,
) -> Option<CountKernelKind> {
    let StanExpr::DistCall { name, value, args } = strip_parens(expr) else {
        return None;
    };
    if !not_shadowed(defined_fns, name) {
        return None;
    }
    let outcome_ok = if expect_zero_outcome {
        is_int(value, 0)
    } else {
        ident(value) == Some(y_param)
    };
    if !outcome_ok {
        return None;
    }
    match (name.as_str(), count_params, args.as_slice()) {
        ("poisson_lpmf", [lam], [a]) if ident(a) == Some(*lam) => Some(CountKernelKind::Poisson),
        ("poisson_log_lpmf", [eta], [a]) if ident(a) == Some(*eta) => {
            Some(CountKernelKind::PoissonLog)
        }
        ("neg_binomial_2_lpmf", [mu, phi], [a, b])
            if ident(a) == Some(*mu) && ident(b) == Some(*phi) =>
        {
            Some(CountKernelKind::NegBin2)
        }
        ("neg_binomial_2_log_lpmf", [eta, phi], [a, b])
            if ident(a) == Some(*eta) && ident(b) == Some(*phi) =>
        {
            Some(CountKernelKind::NegBin2Log)
        }
        _ => None,
    }
}

fn match_bern0_plus_count(
    expr: &StanExpr,
    expect_zero_outcome: bool,
    y_param: &str,
    count_params: &[&str],
    prob_param: &str,
    defined_fns: &BTreeSet<String>,
) -> Option<(ZeroProbLink, CountKernelKind)> {
    let StanExpr::Binary {
        op: StanBinOp::Add,
        lhs,
        rhs,
    } = strip_parens(expr)
    else {
        return None;
    };
    if let (Some(link), Some(count)) = (
        match_bernoulli(lhs, 0, prob_param, defined_fns),
        match_count_dist(rhs, expect_zero_outcome, y_param, count_params, defined_fns),
    ) {
        return Some((link, count));
    }
    if let (Some(link), Some(count)) = (
        match_bernoulli(rhs, 0, prob_param, defined_fns),
        match_count_dist(lhs, expect_zero_outcome, y_param, count_params, defined_fns),
    ) {
        return Some((link, count));
    }
    None
}

fn is_exp_of(expr: &StanExpr, var: &str, defined_fns: &BTreeSet<String>) -> bool {
    matches!(
        strip_parens(expr),
        StanExpr::Call { name, args }
            if name == "exp"
                && not_shadowed(defined_fns, "exp")
                && matches!(args.as_slice(), [a] if ident(a) == Some(var))
    )
}

fn match_hurdle_trunc(
    expr: &StanExpr,
    count: CountKernelKind,
    count_params: &[&str],
    defined_fns: &BTreeSet<String>,
) -> bool {
    match (count, count_params, strip_parens(expr)) {
        (CountKernelKind::Poisson, [lam], StanExpr::Call { name, args })
            if name == "log1m_exp" && not_shadowed(defined_fns, "log1m_exp") =>
        {
            matches!(
                args.as_slice(),
                [a] if matches!(
                    strip_parens(a),
                    StanExpr::Unary { op: StanUnOp::Neg, expr: inner } if ident(inner) == Some(*lam)
                )
            )
        }
        (CountKernelKind::PoissonLog, [eta], StanExpr::Call { name, args })
            if name == "log1m_exp" && not_shadowed(defined_fns, "log1m_exp") =>
        {
            matches!(
                args.as_slice(),
                [a] if matches!(
                    strip_parens(a),
                    StanExpr::Unary { op: StanUnOp::Neg, expr: inner }
                        if is_exp_of(inner, eta, defined_fns)
                )
            )
        }
        (
            CountKernelKind::NegBin2 | CountKernelKind::NegBin2Log,
            [loc, phi],
            StanExpr::Call { name, args },
        ) if name == "log1m" && not_shadowed(defined_fns, "log1m") => {
            let [arg] = args.as_slice() else {
                return false;
            };
            let StanExpr::Binary {
                op: StanBinOp::Pow,
                lhs,
                rhs,
            } = strip_parens(arg)
            else {
                return false;
            };
            if ident(rhs) != Some(*phi) {
                return false;
            }
            let StanExpr::Binary {
                op: StanBinOp::Div,
                lhs: num,
                rhs: den,
            } = strip_parens(lhs)
            else {
                return false;
            };
            if ident(num) != Some(*phi) {
                return false;
            }
            let StanExpr::Binary {
                op: StanBinOp::Add,
                lhs: d1,
                rhs: d2,
            } = strip_parens(den)
            else {
                return false;
            };
            let is_mu = |e: &StanExpr| match count {
                CountKernelKind::NegBin2 => ident(e) == Some(*loc),
                CountKernelKind::NegBin2Log => is_exp_of(e, loc, defined_fns),
                _ => false,
            };
            (is_mu(d1) && ident(d2) == Some(*phi)) || (ident(d1) == Some(*phi) && is_mu(d2))
        }
        (
            CountKernelKind::NegBin2 | CountKernelKind::NegBin2Log,
            [loc, phi],
            StanExpr::Call { name, args },
        ) if name == "log1m_exp" && not_shadowed(defined_fns, "log1m_exp") => {
            matches!(
                args.as_slice(),
                [a] if match_count_dist(a, true, "", &[loc, phi], defined_fns) == Some(count)
            )
        }
        _ => false,
    }
}

/// Structurally verifies canonical `brms` `zero_inflated_*_lpmf` and `hurdle_*_lpmf` functions.
fn try_verify_zero_inflated_or_hurdle(
    f: &ParsedFn,
    defined_fns: &BTreeSet<String>,
) -> Option<ZeroInflatedHurdleSpec> {
    if !f.name.ends_with("_lpmf") || f.ret_ty != Some(param(StanBaseType::Real, 0)) {
        return None;
    }
    let (y_param, count_params, prob_param): (&str, Vec<&str>, &str) = match f.params.as_slice() {
        [(y, ty0), (p1, ty1), (z, ty2)]
            if *ty0 == param(StanBaseType::Int, 0)
                && *ty1 == param(StanBaseType::Real, 0)
                && *ty2 == param(StanBaseType::Real, 0) =>
        {
            (y.as_str(), vec![p1.as_str()], z.as_str())
        }
        [(y, ty0), (p1, ty1), (p2, ty2), (z, ty3)]
            if *ty0 == param(StanBaseType::Int, 0)
                && *ty1 == param(StanBaseType::Real, 0)
                && *ty2 == param(StanBaseType::Real, 0)
                && *ty3 == param(StanBaseType::Real, 0) =>
        {
            (y.as_str(), vec![p1.as_str(), p2.as_str()], z.as_str())
        }
        _ => return None,
    };

    let [
        StanStmt::If {
            cond,
            then_body,
            else_body,
            ..
        },
    ] = f.body.as_slice()
    else {
        return None;
    };
    if !is_eq_int(cond, y_param, 0) {
        return None;
    }
    let zero_ret = single_return(then_body)?;
    let pos_ret = single_return(else_body)?;

    // Zero-inflated branch: `log_sum_exp(bernoulli[_logit]_lpmf(1 | zi), bernoulli[_logit]_lpmf(0 | zi) + count(0 | ...))`
    if let StanExpr::Call { name, args } = strip_parens(zero_ret)
        && name == "log_sum_exp"
        && not_shadowed(defined_fns, "log_sum_exp")
        && let [a, b] = args.as_slice()
    {
        let matched = if let (Some(link1), Some((link2, count0))) = (
            match_bernoulli(a, 1, prob_param, defined_fns),
            match_bern0_plus_count(b, true, y_param, &count_params, prob_param, defined_fns),
        ) {
            (link1 == link2).then_some((link1, count0))
        } else if let (Some(link1), Some((link2, count0))) = (
            match_bernoulli(b, 1, prob_param, defined_fns),
            match_bern0_plus_count(a, true, y_param, &count_params, prob_param, defined_fns),
        ) {
            (link1 == link2).then_some((link1, count0))
        } else {
            None
        };
        if let Some((link, count)) = matched
            && match_bern0_plus_count(
                pos_ret,
                false,
                y_param,
                &count_params,
                prob_param,
                defined_fns,
            ) == Some((link, count))
        {
            return Some(ZeroInflatedHurdleSpec {
                kind: ZeroModelKind::ZeroInflated,
                count,
                zero_prob: link,
            });
        }
        return None;
    }

    // Hurdle branch: `bernoulli[_logit]_lpmf(1 | hu)` when `y == 0`,
    // `bernoulli[_logit]_lpmf(0 | hu) + count(y | ...) - trunc` when `y > 0`.
    if let Some(link) = match_bernoulli(zero_ret, 1, prob_param, defined_fns)
        && let StanExpr::Binary {
            op: StanBinOp::Sub,
            lhs,
            rhs,
        } = strip_parens(pos_ret)
        && let Some((pos_link, count)) =
            match_bern0_plus_count(lhs, false, y_param, &count_params, prob_param, defined_fns)
        && pos_link == link
        && match_hurdle_trunc(rhs, count, &count_params, defined_fns)
    {
        return Some(ZeroInflatedHurdleSpec {
            kind: ZeroModelKind::Hurdle,
            count,
            zero_prob: link,
        });
    }

    None
}

fn canonical_gp_cov_name(name: &str) -> Option<&'static str> {
    match name {
        "gp_exp_quad_cov" | "cov_exp_quad" => Some("gp_exp_quad_cov"),
        "gp_matern32_cov" => Some("gp_matern32_cov"),
        "gp_matern52_cov" => Some("gp_matern52_cov"),
        "gp_exponential_cov" => Some("gp_exponential_cov"),
        _ => None,
    }
}

fn is_scalar_int_decl(decl: &StanDecl) -> bool {
    decl.ty.base == StanBaseType::Int && decl.ty.is_scalar() && !decl.ty.is_constrained()
}

fn is_1arg_call(
    expr: &StanExpr,
    fn_name: &str,
    arg_name: &str,
    defined_fns: &BTreeSet<String>,
) -> bool {
    matches!(
        strip_parens(expr),
        StanExpr::Call { name, args }
            if name == fn_name
                && not_shadowed(defined_fns, fn_name)
                && matches!(args.as_slice(), [a] if ident(a) == Some(arg_name))
    )
}

fn is_indexed_at_int(expr: &StanExpr, base_var: &str, idx_val: i64) -> bool {
    matches!(
        strip_parens(expr),
        StanExpr::Index { base, indices }
            if ident(base) == Some(base_var)
                && matches!(indices.as_slice(), [StanIndex::At(i)] if is_int(i, idx_val))
    )
}

fn is_indexed_at_var(expr: &StanExpr, base_var: &str, idx_var: &str) -> bool {
    matches!(
        strip_parens(expr),
        StanExpr::Index { base, indices }
            if ident(base) == Some(base_var)
                && matches!(indices.as_slice(), [StanIndex::At(i)] if ident(i) == Some(idx_var))
    )
}

fn is_col_slice_int(expr: &StanExpr, base_var: &str, col: i64) -> bool {
    matches!(
        strip_parens(expr),
        StanExpr::Index { base, indices }
            if ident(base) == Some(base_var)
                && matches!(indices.as_slice(), [StanIndex::All, StanIndex::At(c)] if is_int(c, col))
    )
}

fn is_col_slice_var(expr: &StanExpr, base_var: &str, col_var: &str) -> bool {
    matches!(
        strip_parens(expr),
        StanExpr::Index { base, indices }
            if ident(base) == Some(base_var)
                && matches!(indices.as_slice(), [StanIndex::All, StanIndex::At(c)] if ident(c) == Some(col_var))
    )
}

fn match_jitter_stmt(
    stmt: &StanStmt,
    cov_var: &str,
    n_var: &str,
    defined_fns: &BTreeSet<String>,
) -> Option<f64> {
    match stmt {
        // `for (n in 1:N) { cov[n, n] += 1e-12; }` or `cov[n, n] = cov[n, n] + 1e-12;`
        StanStmt::For {
            var,
            start,
            end,
            body,
            ..
        } if is_int(start, 1) && ident(end) == Some(n_var) => {
            if var == cov_var || var == n_var {
                return None;
            }
            match body.as_slice() {
                [
                    StanStmt::IndexPlusEq {
                        target,
                        indices,
                        value,
                        ..
                    },
                ] if target == cov_var
                    && matches!(
                        indices.as_slice(),
                        [StanIndex::At(r), StanIndex::At(c)]
                            if ident(r) == Some(var.as_str()) && ident(c) == Some(var.as_str())
                    ) =>
                {
                    pos_literal_f64(value)
                }
                [
                    StanStmt::Assign {
                        target,
                        indices,
                        value,
                        ..
                    },
                ] if target == cov_var
                    && matches!(
                        indices.as_slice(),
                        [StanIndex::At(r), StanIndex::At(c)]
                            if ident(r) == Some(var.as_str()) && ident(c) == Some(var.as_str())
                    ) =>
                {
                    let StanExpr::Binary {
                        op: StanBinOp::Add,
                        lhs,
                        rhs,
                    } = strip_parens(value)
                    else {
                        return None;
                    };
                    let is_cov_diag = |e: &StanExpr| {
                        matches!(
                            strip_parens(e),
                            StanExpr::Index { base, indices }
                                if ident(base) == Some(cov_var)
                                    && matches!(
                                        indices.as_slice(),
                                        [StanIndex::At(r), StanIndex::At(c)]
                                            if ident(r) == Some(var.as_str())
                                                && ident(c) == Some(var.as_str())
                                    )
                        )
                    };
                    if is_cov_diag(lhs) {
                        pos_literal_f64(rhs)
                    } else if is_cov_diag(rhs) {
                        pos_literal_f64(lhs)
                    } else {
                        None
                    }
                }
                _ => None,
            }
        }
        // `cov = add_diag(cov, 1e-12);`
        StanStmt::Assign {
            target,
            indices,
            value,
            ..
        } if target == cov_var && indices.is_empty() => {
            let StanExpr::Call { name, args } = strip_parens(value) else {
                return None;
            };
            if name != "add_diag" || !not_shadowed(defined_fns, "add_diag") {
                return None;
            }
            match args.as_slice() {
                [k, j] if ident(k) == Some(cov_var) => pos_literal_f64(j),
                _ => None,
            }
        }
        _ => None,
    }
}

fn match_chol_mul_zgp(
    stmt: &StanStmt,
    cov_var: &str,
    zgp_param: &str,
    defined_fns: &BTreeSet<String>,
) -> bool {
    let StanStmt::Return { expr, .. } = stmt else {
        return false;
    };
    let StanExpr::Binary {
        op: StanBinOp::Mul,
        lhs,
        rhs,
    } = strip_parens(expr)
    else {
        return false;
    };
    ident(rhs) == Some(zgp_param) && is_1arg_call(lhs, "cholesky_decompose", cov_var, defined_fns)
}

/// Structurally verifies canonical `brms` `gp_exp_quad` (and `gp_matern32`, `gp_matern52`,
/// `gp_exponential`, legacy `gp`) functions.
#[allow(clippy::too_many_lines)]
fn try_verify_gp_helper(f: &ParsedFn, defined_fns: &BTreeSet<String>) -> Option<GpHelperSpec> {
    if f.ret_ty != Some(param(StanBaseType::Vector, 0)) {
        return None;
    }
    let [(x_p, tx), (sdgp_p, tsd), (ls_p, tls), (zgp_p, tz)] = f.params.as_slice() else {
        return None;
    };
    let x_ok = tx.array_rank == 1
        && matches!(
            tx.base,
            StanBaseType::Vector | StanBaseType::RowVector | StanBaseType::Real
        );
    if !x_ok
        || *tsd != param(StanBaseType::Real, 0)
        || *tls != param(StanBaseType::Vector, 0)
        || *tz != param(StanBaseType::Vector, 0)
    {
        return None;
    }

    // Form 1: Full canonical `brms` GP helper with isotropic `if (Dls == 1)` and ARD `else`:
    //   int Dls = rows(lscale);
    //   int N = size(x);
    //   matrix[N, N] cov;
    //   if (Dls == 1) { cov = gp_*_cov(x, sdgp, lscale[1]); }
    //   else { cov = gp_*_cov(x[, 1], sdgp, lscale[1]); for (d in 2:Dls) cov = cov .* gp_*_cov(x[, d], 1, lscale[d]); }
    //   for (n in 1:N) cov[n, n] += jitter;
    //   return cholesky_decompose(cov) * zgp;
    if let [
        StanStmt::Decl(dls_decl),
        StanStmt::Decl(n_decl),
        StanStmt::Decl(cov_decl),
        StanStmt::If {
            cond,
            then_body,
            else_body,
            ..
        },
        jitter_stmt,
        ret_stmt,
    ] = f.body.as_slice()
    {
        if !is_scalar_int_decl(dls_decl)
            || !is_scalar_int_decl(n_decl)
            || !is_1arg_call(dls_decl.init.as_ref()?, "rows", ls_p, defined_fns)
            || !is_1arg_call(n_decl.init.as_ref()?, "size", x_p, defined_fns)
        {
            return None;
        }
        let dls_var = dls_decl.name.as_str();
        let n_var = n_decl.name.as_str();
        let cov_var = cov_decl.name.as_str();
        let mut distinct =
            BTreeSet::from([x_p.as_str(), sdgp_p.as_str(), ls_p.as_str(), zgp_p.as_str()]);
        if !distinct.insert(dls_var) || !distinct.insert(n_var) || !distinct.insert(cov_var) {
            return None;
        }
        if cov_decl.ty.base != StanBaseType::Matrix
            || !cov_decl.ty.array_dims.is_empty()
            || cov_decl.ty.is_constrained()
            || cov_decl.init.is_some()
            || !matches!(
                cov_decl.ty.type_dims.as_slice(),
                [r, c] if ident(r) == Some(n_var) && ident(c) == Some(n_var)
            )
        {
            return None;
        }
        if !is_eq_int(cond, dls_var, 1) {
            return None;
        }
        // `then` branch: `cov = gp_*_cov(x, sdgp, lscale[1]);`
        let [
            StanStmt::Assign {
                target: t_cov,
                indices: t_idx,
                value: t_val,
                ..
            },
        ] = then_body.as_slice()
        else {
            return None;
        };
        if t_cov != cov_var || !t_idx.is_empty() {
            return None;
        }
        let StanExpr::Call {
            name: raw_cov_fn,
            args: t_args,
        } = strip_parens(t_val)
        else {
            return None;
        };
        let cov_stan_name = canonical_gp_cov_name(raw_cov_fn)?;
        if !not_shadowed(defined_fns, raw_cov_fn) {
            return None;
        }
        let [tx_a, tsd_a, tls_a] = t_args.as_slice() else {
            return None;
        };
        if ident(tx_a) != Some(x_p.as_str())
            || ident(tsd_a) != Some(sdgp_p.as_str())
            || !is_indexed_at_int(tls_a, ls_p, 1)
        {
            return None;
        }

        // `else` branch:
        //   cov = gp_*_cov(x[, 1], sdgp, lscale[1]);
        //   for (d in 2:Dls) { cov = cov .* gp_*_cov(x[, d], 1, lscale[d]); }
        let [
            StanStmt::Assign {
                target: e_cov,
                indices: e_idx,
                value: e_val,
                ..
            },
            StanStmt::For {
                var: d_var,
                start: d_start,
                end: d_end,
                body: d_body,
                ..
            },
        ] = else_body.as_slice()
        else {
            return None;
        };
        if e_cov != cov_var
            || !e_idx.is_empty()
            || !is_int(d_start, 2)
            || ident(d_end) != Some(dls_var)
            || distinct.contains(d_var.as_str())
        {
            return None;
        }
        let StanExpr::Call {
            name: e_cov_fn,
            args: e_args,
        } = strip_parens(e_val)
        else {
            return None;
        };
        if canonical_gp_cov_name(e_cov_fn) != Some(cov_stan_name)
            || !not_shadowed(defined_fns, e_cov_fn)
        {
            return None;
        }
        let [ex_a, esd_a, els_a] = e_args.as_slice() else {
            return None;
        };
        if !is_col_slice_int(ex_a, x_p, 1)
            || ident(esd_a) != Some(sdgp_p.as_str())
            || !is_indexed_at_int(els_a, ls_p, 1)
        {
            return None;
        }
        let [
            StanStmt::Assign {
                target: l_cov,
                indices: l_idx,
                value: l_val,
                ..
            },
        ] = d_body.as_slice()
        else {
            return None;
        };
        if l_cov != cov_var || !l_idx.is_empty() {
            return None;
        }
        let StanExpr::Binary {
            op: StanBinOp::ElMul,
            lhs: mul_l,
            rhs: mul_r,
        } = strip_parens(l_val)
        else {
            return None;
        };
        let other_factor = if ident(mul_l) == Some(cov_var) {
            mul_r
        } else if ident(mul_r) == Some(cov_var) {
            mul_l
        } else {
            return None;
        };
        let StanExpr::Call {
            name: l_cov_fn,
            args: l_args,
        } = strip_parens(other_factor)
        else {
            return None;
        };
        if canonical_gp_cov_name(l_cov_fn) != Some(cov_stan_name)
            || !not_shadowed(defined_fns, l_cov_fn)
        {
            return None;
        }
        let [lx_a, lsd_a, lls_a] = l_args.as_slice() else {
            return None;
        };
        if !is_col_slice_var(lx_a, x_p, d_var)
            || !is_one_num(lsd_a)
            || !is_indexed_at_var(lls_a, ls_p, d_var)
        {
            return None;
        }

        let jitter = match_jitter_stmt(jitter_stmt, cov_var, n_var, defined_fns)?;
        if !match_chol_mul_zgp(ret_stmt, cov_var, zgp_p, defined_fns) {
            return None;
        }
        return Some(GpHelperSpec {
            cov_stan_name,
            jitter,
            supports_ard: true,
        });
    }

    // Form 2: Simplified isotropic-only GP helper:
    //   int N = size(x);
    //   matrix[N, N] cov = gp_*_cov(x, sdgp, lscale[1]);
    //   for (n in 1:N) cov[n, n] += jitter;
    //   return cholesky_decompose(cov) * zgp;
    if let [
        StanStmt::Decl(n_decl),
        StanStmt::Decl(cov_decl),
        jitter_stmt,
        ret_stmt,
    ] = f.body.as_slice()
    {
        if !is_scalar_int_decl(n_decl)
            || !is_1arg_call(n_decl.init.as_ref()?, "size", x_p, defined_fns)
        {
            return None;
        }
        let n_var = n_decl.name.as_str();
        let cov_var = cov_decl.name.as_str();
        let mut distinct =
            BTreeSet::from([x_p.as_str(), sdgp_p.as_str(), ls_p.as_str(), zgp_p.as_str()]);
        if !distinct.insert(n_var) || !distinct.insert(cov_var) {
            return None;
        }
        if cov_decl.ty.base != StanBaseType::Matrix
            || !cov_decl.ty.array_dims.is_empty()
            || cov_decl.ty.is_constrained()
            || !matches!(
                cov_decl.ty.type_dims.as_slice(),
                [r, c] if ident(r) == Some(n_var) && ident(c) == Some(n_var)
            )
        {
            return None;
        }
        let StanExpr::Call {
            name: raw_cov_fn,
            args: c_args,
        } = strip_parens(cov_decl.init.as_ref()?)
        else {
            return None;
        };
        let cov_stan_name = canonical_gp_cov_name(raw_cov_fn)?;
        if !not_shadowed(defined_fns, raw_cov_fn) {
            return None;
        }
        let [cx_a, csd_a, cls_a] = c_args.as_slice() else {
            return None;
        };
        if ident(cx_a) != Some(x_p.as_str())
            || ident(csd_a) != Some(sdgp_p.as_str())
            || !is_indexed_at_int(cls_a, ls_p, 1)
        {
            return None;
        }
        let jitter = match_jitter_stmt(jitter_stmt, cov_var, n_var, defined_fns)?;
        if !match_chol_mul_zgp(ret_stmt, cov_var, zgp_p, defined_fns) {
            return None;
        }
        return Some(GpHelperSpec {
            cov_stan_name,
            jitter,
            supports_ard: false,
        });
    }

    None
}

/// Structurally verifies canonical `brms` `real mo(vector scale, int i)`:
/// ```stan
/// real mo(vector scale, int i) {
///   if (i == 0) {
///     return 0;
///   } else {
///     return rows(scale) * sum(scale[1:i]);
///   }
/// }
/// ```
fn try_verify_monotonic(f: &ParsedFn, defined_fns: &BTreeSet<String>) -> Option<MonotonicSpec> {
    if f.ret_ty != Some(param(StanBaseType::Real, 0)) {
        return None;
    }
    let [(scale_p, ts), (i_p, ti)] = f.params.as_slice() else {
        return None;
    };
    if *ts != param(StanBaseType::Vector, 0) || *ti != param(StanBaseType::Int, 0) {
        return None;
    }
    let [
        StanStmt::If {
            cond,
            then_body,
            else_body,
            ..
        },
    ] = f.body.as_slice()
    else {
        return None;
    };
    if !is_eq_int(cond, i_p, 0) {
        return None;
    }
    let zero_ret = single_return(then_body)?;
    if !is_zero_num(zero_ret) {
        return None;
    }
    let pos_ret = single_return(else_body)?;
    let StanExpr::Binary {
        op: StanBinOp::Mul,
        lhs,
        rhs,
    } = strip_parens(pos_ret)
    else {
        return None;
    };
    let is_rows = |e: &StanExpr| is_1arg_call(e, "rows", scale_p, defined_fns);
    let is_prefix_sum = |e: &StanExpr| {
        matches!(
            strip_parens(e),
            StanExpr::Call { name, args }
                if name == "sum"
                    && not_shadowed(defined_fns, "sum")
                    && matches!(
                        args.as_slice(),
                        [a] if matches!(
                            strip_parens(a),
                            StanExpr::Index { base, indices }
                                if ident(base) == Some(scale_p.as_str())
                                    && matches!(
                                        indices.as_slice(),
                                        [StanIndex::Range { start: Some(lo), end: Some(hi) }]
                                            if is_int(lo, 1) && ident(hi) == Some(i_p.as_str())
                                    )
                        )
                    )
        )
    };
    if (is_rows(lhs) && is_prefix_sum(rhs)) || (is_prefix_sum(lhs) && is_rows(rhs)) {
        Some(MonotonicSpec)
    } else {
        None
    }
}

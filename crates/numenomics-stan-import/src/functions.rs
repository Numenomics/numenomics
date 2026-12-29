//! Stan math functions with an exact `.num` form.

use crate::expr::{BinOp, Dim, Expr, Node, Scalar, Shape, Tri, Ty};
use crate::range::Need;
use crate::refusal::{Refusal, refuse};

type Res<T> = Result<T, Refusal>;

/// Lowers a call whose arguments are all values (no sizes).
#[allow(clippy::too_many_lines)]
pub(crate) fn call(name: &str, args: Vec<Expr>, need: Need) -> Res<Expr> {
    if let Some(op) = pointwise(name) {
        let [x] = take(name, args)?;
        if op == "lgamma" && !x.is_valid_nonnegative(need) {
            return refuse(
                "lgamma of a possibly negative value",
                "`.num` defines `lgamma` for positive arguments only; give the parameter a `<lower=0>` bound",
            );
        }
        return Ok(Expr::map1(op, x));
    }
    if let Some(kernel) = covariance_function(name) {
        return covariance(name, kernel, args, need);
    }
    match name {
        "fabs" => {
            let [x] = take(name, args)?;
            let mut out = Expr::map1("abs", x);
            out.ty.scalar = Scalar::Real;
            Ok(out)
        }
        "log1m" => {
            let [x] = take(name, args)?;
            Ok(Expr::map1("log1p", Expr::neg(x)))
        }
        "log1m_exp" => {
            let [x] = take(name, args)?;
            Ok(Expr::map1("log", Expr::neg(Expr::map1("expm1", x))))
        }
        "log_inv_logit" => {
            let [x] = take(name, args)?;
            Ok(Expr::neg(Expr::map1("log1p_exp", Expr::neg(x))))
        }
        "log1m_inv_logit" => {
            let [x] = take(name, args)?;
            Ok(Expr::neg(Expr::map1("log1p_exp", x)))
        }
        "inv_sqrt" => {
            let [x] = take(name, args)?;
            Ok(Expr::map1("inv", Expr::map1("sqrt", x)))
        }
        "inv_square" => {
            let [x] = take(name, args)?;
            Ok(Expr::map1("inv", Expr::map1("square", x)))
        }
        "tan" => {
            let [x] = take(name, args)?;
            Expr::bin(
                BinOp::Div,
                Expr::map1("sin", x.clone()),
                Expr::map1("cos", x),
            )
        }
        "asin" => {
            // asin(x) = atan(x / sqrt(1 - x²))
            let [x] = take(name, args)?;
            let cos = Expr::bin(BinOp::Sub, Expr::int(1), Expr::map1("square", x.clone()))?;
            let tan = Expr::bin(BinOp::Div, x, Expr::map1("sqrt", cos))?;
            Ok(Expr::map1("atan", tan))
        }
        "pow" => {
            let [x, y] = take(name, args)?;
            Expr::bin(BinOp::Pow, x, y)
        }
        "fmin" | "fmax" => {
            let [a, b] = take(name, args)?;
            if !(a.is_defined(need) && b.is_defined(need)) {
                return refuse(name, SKIPS_NAN);
            }
            let op = if name == "fmin" { BinOp::Lt } else { BinOp::Gt };
            let first = Expr::bin(op, a.clone(), b.clone())?;
            let mut out = Expr::map("select", vec![first, a, b])?;
            out.ty.scalar = Scalar::Real;
            Ok(out)
        }
        "log_diff_exp" => {
            let [a, b] = take(name, args)?;
            Expr::map("log_diff_exp", vec![a, b])
        }
        "log_mix" => {
            let [p, a, b] = take(name, args)?;
            if (p.depends_on_param() || need == Need::Always) && !p.range().is_probability() {
                return refuse(
                    "log_mix with an unbounded weight",
                    "Stan rejects a weight outside [0, 1]; declare it with `<lower=0, upper=1>`",
                );
            }
            Expr::map("log_mix", vec![p, a, b])
        }
        "log_sum_exp" if args.len() == 2 => {
            let [a, b] = take(name, args)?;
            Expr::map("log_add_exp", vec![a, b])
        }
        "log_sum_exp" => {
            let [x] = take(name, args)?;
            if x.ty.is_scalar() {
                return Ok(x);
            }
            let x = untransposed(x);
            if let Node::VecLit(elems) = x.node {
                let mut iter = elems.into_iter();
                let first = iter.next().expect("non-empty literal");
                return iter.try_fold(first, |acc, e| Expr::map("log_add_exp", vec![acc, e]));
            }
            if let Some(mix) = try_mv_mixture(&x) {
                return Ok(mix);
            }
            Ok(Expr::reduce("log_sum_exp", x))
        }
        "sum" | "prod" | "mean" | "max" | "min" => {
            let [x] = take(name, args)?;
            if x.ty.is_scalar() {
                return Ok(x);
            }
            if matches!(name, "max" | "min") && !x.is_defined(need) {
                return refuse(name, SKIPS_NAN);
            }
            let x = untransposed(x);
            if matches!(x.node, Node::Slice { .. }) && matches!(name, "sum" | "prod" | "mean") {
                return reduce_masked_slice(name, x);
            }
            if let Node::VecLit(elems) = &x.node
                && elems.iter().all(|e| e.ty.is_scalar())
            {
                let scalar = x.ty.scalar;
                let elems = elems.clone();
                match name {
                    "sum" => {
                        let mut iter = elems.into_iter();
                        let first = iter.next().expect("non-empty literal");
                        let total = iter.try_fold(first, |acc, e| Expr::bin(BinOp::Add, acc, e))?;
                        return total.promote_scalar(scalar);
                    }
                    "prod" => {
                        let mut iter = elems.into_iter();
                        let first = iter.next().expect("non-empty literal");
                        let product =
                            iter.try_fold(first, |acc, e| Expr::bin(BinOp::Mul, acc, e))?;
                        return product.promote_scalar(scalar);
                    }
                    "mean" => {
                        #[allow(clippy::cast_precision_loss)]
                        let n = elems.len() as f64;
                        let mut iter = elems.into_iter();
                        let first = iter.next().expect("non-empty literal");
                        let total = iter.try_fold(first, |acc, e| Expr::bin(BinOp::Add, acc, e))?;
                        return Expr::bin(BinOp::Div, total, Expr::real(n));
                    }
                    _ => {}
                }
            }
            let op = REDUCTIONS.iter().find(|op| **op == name);
            Ok(Expr::reduce(op.expect("listed reduction"), x))
        }
        "variance" | "sd" => {
            let [x] = take(name, args)?;
            let x = untransposed(x);
            let variance = variance(name, x)?;
            Ok(if name == "sd" {
                Expr::map1("sqrt", variance)
            } else {
                variance
            })
        }
        "dot_product" => {
            let [a, b] = take(name, args)?;
            Expr::dot_node(a, b)
        }
        "dot_self" => {
            let [x] = take(name, args)?;
            Ok(Expr::reduce("sum", Expr::map1("square", x)))
        }
        "softmax" => {
            let [x] = take(name, args)?;
            let ty = x.ty.clone();
            Ok(Expr::new(Node::Whole("softmax", Box::new(x)), ty))
        }
        "log_softmax" => {
            let [x] = take(name, args)?;
            Expr::bin(BinOp::Sub, x.clone(), Expr::reduce("log_sum_exp", x))
        }
        "to_vector" => {
            let [x] = take(name, args)?;
            x.flattened()
        }
        "to_row_vector" => {
            let [x] = take(name, args)?;
            one_axis(name, x, |d| {
                Ty::new(Scalar::Real, Vec::new(), Shape::RowVector(d))
            })
        }
        "to_array_1d" => {
            let [x] = take(name, args)?;
            let scalar = x.ty.scalar;
            one_axis(name, x, |d| Ty::new(scalar, vec![d], Shape::Scalar))
        }
        "diag_matrix" => {
            let [v] = take(name, args)?;
            let dim = only_dim(name, &v)?;
            Ok(Expr::diag(v, dim))
        }
        "diag_pre_multiply" => {
            let [v, m] = take(name, args)?;
            let dim = only_dim(name, &v)?;
            Expr::mul(Expr::diag(v, dim), m)
        }
        "diag_post_multiply" => {
            let [m, v] = take(name, args)?;
            let dim = only_dim(name, &v)?;
            Expr::mul(m, Expr::diag(v, dim))
        }
        "add_diag" => {
            let [k, v] = take(name, args)?;
            let dim = match k.ty.dims().as_slice() {
                [r, c] if r == c => r.clone(),
                _ => return refuse(name, "the first argument must be a square matrix"),
            };
            Expr::bin(BinOp::Add, k, Expr::diag(v, dim))
        }
        "cholesky_decompose" => {
            let [k] = take(name, args)?;
            if !k.is_symmetric() {
                return refuse(name, NOT_SYMMETRIC);
            }
            let mut ty = k.ty.clone();
            ty.tri = Tri::Cholesky;
            Ok(Expr::new(Node::Cholesky(Box::new(k)), ty))
        }
        "multiply_lower_tri_self_transpose" | "tcrossprod" => {
            let [l] = take(name, args)?;
            if name != "tcrossprod" && l.ty.tri == Tri::General {
                return refuse(
                    name,
                    "Stan ignores the entries above the diagonal, so the argument must be a known lower-triangular matrix such as a Cholesky factor",
                );
            }
            Expr::mul(l.clone(), l.transpose()?)
        }
        "pi" => Ok(Expr::real(std::f64::consts::PI)),
        "e" => Ok(Expr::real(std::f64::consts::E)),
        "log2" if args.is_empty() => Ok(Expr::real(std::f64::consts::LN_2)),
        "log2" => {
            let [x] = take(name, args)?;
            Expr::bin(
                BinOp::Div,
                Expr::map1("log", x),
                Expr::real(std::f64::consts::LN_2),
            )
        }
        "log10" if args.is_empty() => Ok(Expr::real(std::f64::consts::LN_10)),
        "log10" => {
            let [x] = take(name, args)?;
            Expr::bin(
                BinOp::Div,
                Expr::map1("log", x),
                Expr::real(std::f64::consts::LN_10),
            )
        }
        _ if name.ends_with("_rng") => refuse(
            name,
            "random draws are not part of a `.num` model; use posterior predictive sampling instead",
        ),
        _ => refuse(
            format!("function {name}"),
            "it has no exact `.num` form; compute it outside the model, or write it with supported functions",
        ),
    }
}

/// Hint for a covariance matrix whose symmetry Stan would have to check.
pub(crate) const NOT_SYMMETRIC: &str = "Stan rejects a covariance matrix that is not symmetric; build it from `gp_*_cov`, `diag_matrix` or a Cholesky factor";

/// These functions and comparisons can turn NaN into a number.
pub(crate) const SKIPS_NAN: &str = "Stan can ignore an undefined operand here, where `.num` rejects the draw; bound the parameters so that every operand is defined";

const REDUCTIONS: [&str; 6] = ["sum", "prod", "mean", "max", "min", "log_sum_exp"];

/// Elementwise functions that exist under a `.num` name.
fn pointwise(name: &str) -> Option<&'static str> {
    Some(match name {
        "exp" => "exp",
        "log" => "log",
        "log1p" => "log1p",
        "sqrt" => "sqrt",
        "abs" => "abs",
        "tanh" => "tanh",
        "sin" => "sin",
        "cos" => "cos",
        "atan" => "atan",
        "expm1" => "expm1",
        "lgamma" => "lgamma",
        "square" => "square",
        "inv" => "inv",
        "logit" => "logit",
        "inv_logit" => "sigmoid",
        "log1p_exp" => "log1p_exp",
        "Phi" => "Phi",
        "Phi_approx" => "phi_approx",
        "inv_cloglog" => "cloglog_inv",
        _ => return None,
    })
}

/// Covariance functions as `(.num name, parameter count)`.
fn covariance_function(name: &str) -> Option<(&'static str, usize)> {
    Some(match name {
        "gp_exp_quad_cov" | "cov_exp_quad" => ("rbf", 2),
        "gp_matern32_cov" => ("matern32", 2),
        "gp_matern52_cov" => ("matern52", 2),
        "gp_exponential_cov" => ("ou", 2),
        "gp_periodic_cov" => ("periodic", 3),
        _ => return None,
    })
}

fn covariance(
    name: &str,
    (kernel, params): (&'static str, usize),
    args: Vec<Expr>,
    need: Need,
) -> Res<Expr> {
    if args.len() != params + 1 {
        return refuse(
            format!("cross-covariance {name}"),
            "`.num` covariance functions take one set of inputs",
        );
    }
    let inputs_ok = matches!(
        (args[0].ty.array.len(), &args[0].ty.shape),
        (1, Shape::Scalar | Shape::Vector(_) | Shape::RowVector(_))
    );
    if !inputs_ok || args[1..].iter().any(|p| !p.ty.is_scalar()) {
        return refuse(
            name,
            "expected an array of inputs and scalar hyperparameters",
        );
    }
    if !args[1..].iter().all(|a| a.is_valid_scale(need)) {
        return refuse(
            format!("{name} with a possibly negative hyperparameter"),
            "Stan rejects hyperparameters that are not positive; declare them with `<lower=0>`",
        );
    }
    let dim = args[0].ty.array[0].clone();
    Ok(Expr::new(
        Node::Kernel(kernel, args),
        Ty::matrix(dim.clone(), dim),
    ))
}

/// Scalar CDF values `d_cdf(x | args)` on their support.
pub(crate) fn cdf(dist: &str, mut x: Expr, args: Vec<Expr>, need: Need) -> Res<Expr> {
    // Stan promotes integer arguments to real.
    x.ty.scalar = Scalar::Real;
    let name = format!("{dist}_cdf");
    if !x.ty.is_scalar() || args.iter().any(|a| !a.ty.is_scalar()) {
        return refuse(name, "only the scalar form is supported");
    }
    // Stan rejects the draw; the formulas below would not.
    let invalid = match dist {
        "normal" => args.get(1).is_some_and(|sigma| !sigma.is_valid_scale(need)),
        "exponential" | "rayleigh" => {
            !x.is_valid_nonnegative(need) || args.first().is_some_and(|a| !a.is_valid_scale(need))
        }
        _ => false,
    };
    if invalid {
        return refuse(
            format!("{name} with a possibly invalid argument"),
            "Stan rejects a negative scale, rate or outcome; declare the parameters with `<lower=0>`",
        );
    }
    let one_minus_exp = |exponent: Expr| Expr::neg(Expr::map1("expm1", exponent));
    match dist {
        "std_normal" => {
            let [] = take(&name, args)?;
            Ok(Expr::map1("Phi", x))
        }
        "normal" => {
            let [mu, sigma] = take(&name, args)?;
            let centered = Expr::bin(BinOp::Sub, x, mu)?;
            Ok(Expr::map1("Phi", Expr::bin(BinOp::Div, centered, sigma)?))
        }
        "exponential" => {
            let [rate] = take(&name, args)?;
            Ok(one_minus_exp(Expr::bin(BinOp::Mul, Expr::neg(rate), x)?))
        }
        "rayleigh" => {
            let [sigma] = take(&name, args)?;
            let z = Expr::bin(BinOp::Div, x, sigma)?;
            let half = Expr::neg(Expr::real(0.5));
            Ok(one_minus_exp(Expr::bin(
                BinOp::Mul,
                half,
                Expr::map1("square", z),
            )?))
        }
        _ => refuse(
            name,
            "only normal, exponential and Rayleigh CDFs have an exact `.num` form",
        ),
    }
}

/// Normalized log-CCDF values `d_lccdf(x | args)` inside expressions (such as
/// `log_mix` or `log_sum_exp` right-censored + lapse mixtures), lowered to `.num`
/// built-in survival kernels (`wiener_lccdf`).
///
/// Note: `wiener_lccdf(y | alpha, tau, beta, delta)` is a Numenomics two-boundary
/// survival extension (`log(1 - F_upper(y) - F_lower(y))`), distinct from Stan's
/// defective `wiener_lccdf_unnorm` (which remains rejected).
pub(crate) fn lccdf(dist: &str, mut x: Expr, args: Vec<Expr>, _need: Need) -> Res<Expr> {
    x.ty.scalar = Scalar::Real;
    let name = format!("{dist}_lccdf");
    match dist {
        "wiener" => {
            let [alpha, tau, beta, delta] = take(&name, args)?;
            if !x.ty.is_scalar()
                || !alpha.ty.is_scalar()
                || !tau.ty.is_scalar()
                || !beta.ty.is_scalar()
                || !delta.ty.is_scalar()
            {
                return refuse(
                    name,
                    "only scalar `wiener_lccdf` is supported inside an expression; loop over rows or use `target += wiener_lccdf(...)`",
                );
            }
            Ok(Expr::new(
                Node::Call("wiener_lccdf", vec![x, alpha, tau, beta, delta]),
                Ty::scalar(Scalar::Real),
            ))
        }
        _ => refuse(
            format!("{name} inside an expression"),
            "use `target += d_lccdf(y | ...)` as its own statement, or `wiener_lccdf(y | alpha, tau, beta, delta)` inside an expression",
        ),
    }
}

/// Normalized log-density values `d_lpdf(x | args)` inside expressions (such as
/// `log_mix` or `log_sum_exp` mixture accumulators), lowered to exact `.num`
/// expressions or built-in `.num` density kernels (`mv_normal_lpdf`,
/// `mv_normal_chol_lpdf`, `mv_student_t_lpdf`) with normalizing constants
/// preserved and Stan's argument domain constraints proven by `range.rs`.
#[allow(clippy::too_many_lines)]
pub(crate) fn lpdf(dist: &str, mut x: Expr, args: Vec<Expr>, need: Need) -> Res<Expr> {
    x.ty.scalar = Scalar::Real;
    let name = format!("{dist}_lpdf");
    match dist {
        "multi_normal" => {
            let [mu, cov] = take(&name, args)?;
            return mv_normal_lpdf(&name, x, mu, cov);
        }
        "multi_normal_cholesky" => {
            let [mu, factor] = take(&name, args)?;
            return mv_normal_chol_lpdf(&name, x, mu, factor);
        }
        "multi_student_t" => {
            let [nu, mu, cov] = take(&name, args)?;
            return mv_student_t_lpdf(&name, x, nu, mu, cov, need);
        }
        "multi_student_t_cholesky" => {
            let [nu, mu, factor] = take(&name, args)?;
            return mv_student_t_chol_lpdf(&name, x, nu, mu, factor, need);
        }
        _ => {}
    }
    if !x.ty.is_scalar() || args.iter().any(|a| !a.ty.is_scalar()) {
        return refuse(
            format!("{name} inside an expression"),
            "only scalar or single-event multivariate normalized `_lpdf` forms are supported inside an expression",
        );
    }
    let half_ln_2pi = Expr::real(0.5 * (2.0 * std::f64::consts::PI).ln());
    let ln_pi = Expr::real(std::f64::consts::PI.ln());
    let ln_2 = Expr::real(std::f64::consts::LN_2);
    let invalid_domain = || {
        refuse(
            format!("{name} with a possibly invalid argument"),
            "Stan rejects a non-positive scale/rate or out-of-support outcome; declare the parameters with `<lower=0>`",
        )
    };
    match dist {
        "std_normal" => {
            let [] = take(&name, args)?;
            let quad = Expr::bin(BinOp::Mul, Expr::real(0.5), Expr::map1("square", x))?;
            Expr::bin(BinOp::Sub, Expr::neg(half_ln_2pi), quad)
        }
        "normal" => {
            let [mu, sigma] = take(&name, args)?;
            if !sigma.is_valid_scale(need) {
                return invalid_domain();
            }
            let z = Expr::bin(BinOp::Div, Expr::bin(BinOp::Sub, x, mu)?, sigma.clone())?;
            let head = Expr::bin(BinOp::Sub, Expr::neg(half_ln_2pi), Expr::map1("log", sigma))?;
            let quad = Expr::bin(BinOp::Mul, Expr::real(0.5), Expr::map1("square", z))?;
            Expr::bin(BinOp::Sub, head, quad)
        }
        "cauchy" => {
            let [loc, scale] = take(&name, args)?;
            if !scale.is_valid_scale(need) {
                return invalid_domain();
            }
            let z = Expr::bin(BinOp::Div, Expr::bin(BinOp::Sub, x, loc)?, scale.clone())?;
            let head = Expr::bin(BinOp::Sub, Expr::neg(ln_pi), Expr::map1("log", scale))?;
            let tail = Expr::map1("log1p", Expr::map1("square", z));
            Expr::bin(BinOp::Sub, head, tail)
        }
        "double_exponential" => {
            let [mu, sigma] = take(&name, args)?;
            if !sigma.is_valid_scale(need) {
                return invalid_domain();
            }
            let head = Expr::bin(
                BinOp::Sub,
                Expr::neg(ln_2),
                Expr::map1("log", sigma.clone()),
            )?;
            let abs_z = Expr::bin(
                BinOp::Div,
                Expr::map1("abs", Expr::bin(BinOp::Sub, x, mu)?),
                sigma,
            )?;
            Expr::bin(BinOp::Sub, head, abs_z)
        }
        "exponential" => {
            let [rate] = take(&name, args)?;
            // Even for fixed/data `x`, `x < 0` returns `LOG_ZERO` in Stan (leaving e.g. `log_mix`
            // finite) rather than rejecting the draw, so `range.rs` must prove `x >= 0`.
            if !x.range().is_nonnegative() || !rate.is_valid_scale(need) {
                return invalid_domain();
            }
            let term = Expr::bin(BinOp::Mul, rate.clone(), x)?;
            Expr::bin(BinOp::Sub, Expr::map1("log", rate), term)
        }
        "lognormal" => {
            let [mu, sigma] = take(&name, args)?;
            // Even for fixed/data `x`, `x <= 0` returns `LOG_ZERO` in Stan rather than rejecting,
            // while `.num` faults on `log(0)`; require strictly positive `x > 0`.
            if !x.range().is_positive() || !sigma.is_valid_scale(need) {
                return invalid_domain();
            }
            let log_x = Expr::map1("log", x);
            let z = Expr::bin(
                BinOp::Div,
                Expr::bin(BinOp::Sub, log_x.clone(), mu)?,
                sigma.clone(),
            )?;
            let head = Expr::bin(BinOp::Sub, Expr::neg(half_ln_2pi), Expr::map1("log", sigma))?;
            let head = Expr::bin(BinOp::Sub, head, log_x)?;
            let quad = Expr::bin(BinOp::Mul, Expr::real(0.5), Expr::map1("square", z))?;
            Expr::bin(BinOp::Sub, head, quad)
        }
        "student_t" => {
            let [nu, mu, sigma] = take(&name, args)?;
            if !nu.is_valid_scale(need) || !sigma.is_valid_scale(need) {
                return invalid_domain();
            }
            let half = Expr::real(0.5);
            let half_nu = Expr::bin(BinOp::Mul, half.clone(), nu.clone())?;
            let half_nu_p1 = Expr::bin(
                BinOp::Mul,
                half.clone(),
                Expr::bin(BinOp::Add, nu.clone(), Expr::int(1))?,
            )?;
            let z = Expr::bin(BinOp::Div, Expr::bin(BinOp::Sub, x, mu)?, sigma.clone())?;
            let head = Expr::bin(
                BinOp::Sub,
                Expr::map1("lgamma", half_nu_p1.clone()),
                Expr::map1("lgamma", half_nu),
            )?;
            let norm = Expr::bin(
                BinOp::Add,
                Expr::bin(
                    BinOp::Mul,
                    half,
                    Expr::map1(
                        "log",
                        Expr::bin(BinOp::Mul, nu.clone(), Expr::real(std::f64::consts::PI))?,
                    ),
                )?,
                Expr::map1("log", sigma),
            )?;
            let quad = Expr::bin(
                BinOp::Mul,
                half_nu_p1,
                Expr::map1("log1p", Expr::bin(BinOp::Div, Expr::map1("square", z), nu)?),
            )?;
            Expr::bin(BinOp::Sub, Expr::bin(BinOp::Sub, head, norm)?, quad)
        }
        "gamma" => {
            let [alpha, beta] = take(&name, args)?;
            if !x.range().is_positive() || !alpha.is_valid_scale(need) || !beta.is_valid_scale(need)
            {
                return invalid_domain();
            }
            let t1 = Expr::bin(BinOp::Mul, alpha.clone(), Expr::map1("log", beta.clone()))?;
            let t2 = Expr::map1("lgamma", alpha.clone());
            let t3 = Expr::bin(
                BinOp::Mul,
                Expr::bin(BinOp::Sub, alpha, Expr::int(1))?,
                Expr::map1("log", x.clone()),
            )?;
            let t4 = Expr::bin(BinOp::Mul, beta, x)?;
            Expr::bin(
                BinOp::Sub,
                Expr::bin(BinOp::Add, Expr::bin(BinOp::Sub, t1, t2)?, t3)?,
                t4,
            )
        }
        "inv_gamma" => {
            let [alpha, beta] = take(&name, args)?;
            if !x.range().is_positive() || !alpha.is_valid_scale(need) || !beta.is_valid_scale(need)
            {
                return invalid_domain();
            }
            let t1 = Expr::bin(BinOp::Mul, alpha.clone(), Expr::map1("log", beta.clone()))?;
            let t2 = Expr::map1("lgamma", alpha.clone());
            let t3 = Expr::bin(
                BinOp::Mul,
                Expr::bin(BinOp::Add, alpha, Expr::int(1))?,
                Expr::map1("log", x.clone()),
            )?;
            let t4 = Expr::bin(BinOp::Div, beta, x)?;
            Expr::bin(
                BinOp::Sub,
                Expr::bin(BinOp::Sub, Expr::bin(BinOp::Sub, t1, t2)?, t3)?,
                t4,
            )
        }
        "beta" => {
            let [alpha, beta] = take(&name, args)?;
            if !x.range().is_positive()
                || !crate::range::Range::closed(1.0, 1.0).is_above(x.range())
                || !alpha.is_valid_scale(need)
                || !beta.is_valid_scale(need)
            {
                return invalid_domain();
            }
            let sum_ab = Expr::bin(BinOp::Add, alpha.clone(), beta.clone())?;
            let norm = Expr::bin(
                BinOp::Sub,
                Expr::map1("lgamma", sum_ab),
                Expr::bin(
                    BinOp::Add,
                    Expr::map1("lgamma", alpha.clone()),
                    Expr::map1("lgamma", beta.clone()),
                )?,
            )?;
            let t1 = Expr::bin(
                BinOp::Mul,
                Expr::bin(BinOp::Sub, alpha, Expr::int(1))?,
                Expr::map1("log", x.clone()),
            )?;
            let t2 = Expr::bin(
                BinOp::Mul,
                Expr::bin(BinOp::Sub, beta, Expr::int(1))?,
                Expr::map1("log1p", Expr::neg(x)),
            )?;
            Expr::bin(BinOp::Add, Expr::bin(BinOp::Add, norm, t1)?, t2)
        }
        _ => refuse(
            format!("{name} inside an expression"),
            "a density is supported as its own `target +=` term, or as a supported normalized `_lpdf` expression",
        ),
    }
}

fn variance(name: &str, x: Expr) -> Res<Expr> {
    if x.ty.is_scalar() {
        return refuse(name, "the argument must be a vector, matrix or array");
    }
    let count =
        x.ty.dims()
            .into_iter()
            .map(Expr::dim_size)
            .reduce(|a, b| Expr::bin(BinOp::Mul, a, b).expect("scalars multiply"))
            .expect("nonscalar");
    let centered = Expr::bin(BinOp::Sub, x.clone(), Expr::reduce("mean", x))?;
    let squares = Expr::reduce("sum", Expr::map1("square", centered));
    // One value has variance 0 in Stan: divide its zero sum by 1, not by 0.
    let several = Expr::bin(BinOp::Gt, count.clone(), Expr::int(1))?;
    let degrees = Expr::bin(BinOp::Sub, count, Expr::int(1))?;
    let mut divisor = Expr::map("select", vec![several, degrees, Expr::int(1)])?;
    divisor.ty.scalar = Scalar::Real;
    Expr::bin(BinOp::Div, squares, divisor)
}

/// A reduction over every element ignores orientation.
fn untransposed(x: Expr) -> Expr {
    match x.node {
        Node::Transpose(inner) | Node::Flat(inner) => *inner,
        _ => x,
    }
}

fn only_dim(name: &str, x: &Expr) -> Res<Dim> {
    match x.ty.dims().as_slice() {
        [d] => Ok(d.clone()),
        _ => refuse(name, "expected a vector"),
    }
}

fn one_axis(name: &str, x: Expr, ty: impl FnOnce(Dim) -> Ty) -> Res<Expr> {
    let dim = only_dim(name, &x)?;
    Ok(Expr::new(x.node, ty(dim)))
}

fn take<const N: usize>(name: &str, args: Vec<Expr>) -> Res<[Expr; N]> {
    let got = args.len();
    args.try_into().or_else(|_| {
        refuse(
            format!("{name} with {got} argument(s)"),
            format!("expected {N} argument(s)"),
        )
    })
}

fn check_mv_dims(name: &str, x: &Expr, mu: &Expr, mat: &Expr) -> Res<()> {
    let (xd, md, cd) = (x.ty.dims(), mu.ty.dims(), mat.ty.dims());
    if xd.len() != 1 || md.len() != 1 || cd.len() != 2 {
        return refuse(
            format!("{name} inside an expression"),
            "expected 1D vector outcome and location with a 2D square matrix",
        );
    }
    if xd[0] != md[0] || cd[0] != xd[0] || cd[1] != xd[0] {
        return refuse(
            format!("mismatched sizes in {name}"),
            "outcome, location and matrix dimensions must match; use one size variable for all",
        );
    }
    Ok(())
}

fn mv_normal_lpdf(name: &str, x: Expr, mu: Expr, cov: Expr) -> Res<Expr> {
    check_mv_dims(name, &x, &mu, &cov)?;
    if !cov.is_symmetric() {
        return refuse(format!("covariance of {name}"), NOT_SYMMETRIC);
    }
    if let Node::MatMul { lhs, rhs, .. } = &cov.node
        && let Node::Transpose(inner) = &rhs.node
        && inner == lhs
        && lhs.ty.tri == Tri::Cholesky
    {
        return Ok(Expr::new(
            Node::Call("mv_normal_chol_lpdf", vec![x, mu, (**lhs).clone()]),
            Ty::scalar(Scalar::Real),
        ));
    }
    Ok(Expr::new(
        Node::Call("mv_normal_lpdf", vec![x, mu, cov]),
        Ty::scalar(Scalar::Real),
    ))
}

fn mv_normal_chol_lpdf(name: &str, x: Expr, mu: Expr, factor: Expr) -> Res<Expr> {
    check_mv_dims(name, &x, &mu, &factor)?;
    if let Node::Cholesky(cov) = factor.node {
        return Ok(Expr::new(
            Node::Call("mv_normal_lpdf", vec![x, mu, *cov]),
            Ty::scalar(Scalar::Real),
        ));
    }
    if factor.depends_on_param() && factor.ty.tri != Tri::Cholesky {
        return refuse(
            format!("factor of {name}"),
            "Stan rejects a factor with entries above the diagonal or a diagonal that is not positive; use a Cholesky factor parameter, `cholesky_decompose`, or one of them scaled by `<lower=0>` values",
        );
    }
    Ok(Expr::new(
        Node::Call("mv_normal_chol_lpdf", vec![x, mu, factor]),
        Ty::scalar(Scalar::Real),
    ))
}

fn mv_student_t_lpdf(name: &str, x: Expr, nu: Expr, mu: Expr, cov: Expr, need: Need) -> Res<Expr> {
    if !nu.ty.is_scalar() || !nu.is_valid_scale(need) {
        return refuse(
            format!("{name} with a possibly invalid degrees of freedom"),
            "Stan rejects `nu <= 0`; declare it with `<lower=0>`",
        );
    }
    check_mv_dims(name, &x, &mu, &cov)?;
    if !cov.is_symmetric() {
        return refuse(format!("covariance of {name}"), NOT_SYMMETRIC);
    }
    if let Node::MatMul { lhs, rhs, .. } = &cov.node
        && let Node::Transpose(inner) = &rhs.node
        && inner == lhs
        && lhs.ty.tri == Tri::Cholesky
    {
        return mv_student_t_chol_lpdf(name, x, nu, mu, (**lhs).clone(), need);
    }
    Ok(Expr::new(
        Node::Call("mv_student_t_lpdf", vec![x, nu, mu, cov]),
        Ty::scalar(Scalar::Real),
    ))
}

fn mv_student_t_chol_lpdf(
    name: &str,
    x: Expr,
    nu: Expr,
    mu: Expr,
    factor: Expr,
    need: Need,
) -> Res<Expr> {
    if !nu.ty.is_scalar() || !nu.is_valid_scale(need) {
        return refuse(
            format!("{name} with a possibly invalid degrees of freedom"),
            "Stan rejects `nu <= 0`; declare it with `<lower=0>`",
        );
    }
    check_mv_dims(name, &x, &mu, &factor)?;
    if let Node::Cholesky(cov) = factor.node {
        return mv_student_t_lpdf(name, x, nu, mu, *cov, need);
    }
    if factor.depends_on_param() && factor.ty.tri != Tri::Cholesky {
        return refuse(
            format!("factor of {name}"),
            "Stan rejects a factor with entries above the diagonal or a diagonal that is not positive; use a Cholesky factor parameter, `cholesky_decompose`, or one of them scaled by `<lower=0>` values",
        );
    }
    // Exact identity via `mv_normal_chol_lpdf`:
    //   lp_y = mv_normal_chol_lpdf(x, mu, L)        = -(D/2) log(2*pi) - log|L| - q/2
    //   lp_0 = mv_normal_chol_lpdf(0, 0, L)         = -(D/2) log(2*pi) - log|L|
    //   q    = max(0, -2 * (lp_y - lp_0))           = (x - mu)' (L L')^{-1} (x - mu)
    //   log p(x | nu, mu, L) = lgamma((nu+D)/2) - lgamma(nu/2)
    //                          + (D/2) log(2 / nu) + lp_0
    //                          - ((nu+D)/2) log1p(q / nu).
    let dim = x.ty.dims()[0].clone();
    let d_real = Expr::bin(BinOp::Mul, Expr::real(1.0), Expr::dim_size(dim.clone()))?;
    let zeros = Expr::fill(Expr::real(0.0), Ty::vector(dim));
    let lp_y = Expr::new(
        Node::Call("mv_normal_chol_lpdf", vec![x, mu, factor.clone()]),
        Ty::scalar(Scalar::Real),
    );
    let lp_0 = Expr::new(
        Node::Call("mv_normal_chol_lpdf", vec![zeros.clone(), zeros, factor]),
        Ty::scalar(Scalar::Real),
    );
    let q_raw = Expr::bin(
        BinOp::Mul,
        Expr::real(-2.0),
        Expr::bin(BinOp::Sub, lp_y, lp_0.clone())?,
    )?;
    let q_pos = Expr::bin(BinOp::Gt, q_raw.clone(), Expr::real(0.0))?;
    let q = Expr::map("select", vec![q_pos, q_raw, Expr::real(0.0)])?;
    let half = Expr::real(0.5);
    let half_nu = Expr::bin(BinOp::Mul, half.clone(), nu.clone())?;
    let half_nu_p_d = Expr::bin(
        BinOp::Mul,
        half.clone(),
        Expr::bin(BinOp::Add, nu.clone(), d_real.clone())?,
    )?;
    let half_d = Expr::bin(BinOp::Mul, half, d_real)?;
    let gamma_diff = Expr::bin(
        BinOp::Sub,
        Expr::map1("lgamma", half_nu_p_d.clone()),
        Expr::map1("lgamma", half_nu),
    )?;
    let scale_term = Expr::bin(
        BinOp::Mul,
        half_d,
        Expr::map1("log", Expr::bin(BinOp::Div, Expr::real(2.0), nu.clone())?),
    )?;
    let head = Expr::bin(
        BinOp::Add,
        Expr::bin(BinOp::Add, gamma_diff, scale_term)?,
        lp_0,
    )?;
    let quad_term = Expr::bin(
        BinOp::Mul,
        half_nu_p_d,
        Expr::map1("log1p", Expr::bin(BinOp::Div, q, nu)?),
    )?;
    Expr::bin(BinOp::Sub, head, quad_term)
}

/// Peels additive terms around a single `mv_normal_lpdf` / `mv_student_t_lpdf` call,
/// unwrapping `Node::Local` bindings so loop-local component expressions fuse cleanly.
fn peel_mv_density_term(expr: &Expr) -> Option<(Option<Expr>, &Expr)> {
    match &expr.node {
        Node::Local { def, .. } => peel_mv_density_term(def),
        Node::Call("mv_normal_lpdf" | "mv_student_t_lpdf", _) => Some((None, expr)),
        Node::Bin(BinOp::Add, lhs, rhs) => {
            if let Some((w_r, call)) = peel_mv_density_term(rhs) {
                let w = match w_r {
                    Some(w) => Expr::bin(BinOp::Add, (**lhs).clone(), w).ok()?,
                    None => (**lhs).clone(),
                };
                return Some((Some(w), call));
            }
            if let Some((w_l, call)) = peel_mv_density_term(lhs) {
                let w = match w_l {
                    Some(w) => Expr::bin(BinOp::Add, w, (**rhs).clone()).ok()?,
                    None => (**rhs).clone(),
                };
                return Some((Some(w), call));
            }
            None
        }
        _ => None,
    }
}

/// Recognizes `log_sum_exp(lps)` built in a 1D loop `for (k in 1:K) lps[k] = log_w[k] + mv_*_lpdf(...)`
/// and lowers it directly to `.num`'s `mv_normal_mix_lpdf` / `mv_student_t_mix_lpdf` kernels.
fn try_mv_mixture(x: &Expr) -> Option<Expr> {
    let Node::Comp { vars, body } = &x.node else {
        return None;
    };
    let [plate] = vars.as_slice() else {
        return None;
    };
    let (log_w_elem, density_call) = peel_mv_density_term(body)?;
    let log_w = match log_w_elem {
        Some(w) if w.mentions(&plate.var) => w.lift_over(plate).ok()?,
        Some(w) if w.ty.is_scalar() => Expr::fill(w, Ty::vector(plate.dim.clone())),
        None => Expr::fill(Expr::real(0.0), Ty::vector(plate.dim.clone())),
        _ => return None,
    };
    if log_w.ty.dims() != [plate.dim.clone()] {
        return None;
    }
    match &density_call.node {
        Node::Call("mv_normal_lpdf", args) if args.len() == 3 => {
            let (u, mu_k, cov) = (&args[0], &args[1], &args[2]);
            if u.mentions(&plate.var) || cov.mentions(&plate.var) || !mu_k.mentions(&plate.var) {
                return None;
            }
            let mu = mu_k.clone().lift_over(plate).ok()?;
            if mu.ty.dims() != [plate.dim.clone(), u.ty.dims()[0].clone()] {
                return None;
            }
            Some(Expr::new(
                Node::Call(
                    "mv_normal_mix_lpdf",
                    vec![u.clone(), log_w, mu, cov.clone()],
                ),
                Ty::scalar(Scalar::Real),
            ))
        }
        Node::Call("mv_student_t_lpdf", args) if args.len() == 4 => {
            let (u, nu, mu_k, cov) = (&args[0], &args[1], &args[2], &args[3]);
            if u.mentions(&plate.var)
                || nu.mentions(&plate.var)
                || cov.mentions(&plate.var)
                || !mu_k.mentions(&plate.var)
            {
                return None;
            }
            let mu = mu_k.clone().lift_over(plate).ok()?;
            if mu.ty.dims() != [plate.dim.clone(), u.ty.dims()[0].clone()] {
                return None;
            }
            Some(Expr::new(
                Node::Call(
                    "mv_student_t_mix_lpdf",
                    vec![u.clone(), log_w, nu.clone(), mu, cov.clone()],
                ),
                Ty::scalar(Scalar::Real),
            ))
        }
        _ => None,
    }
}

/// Lowers `sum`/`prod`/`mean` over a 1D masked [`Node::Slice`] using `scan_all`
/// with a `select` mask over the original axis dimension.
fn reduce_masked_slice(op: &str, x: Expr) -> Res<Expr> {
    let ty = x.ty.clone();
    let (base, slices) = x.unwrap_slices();
    if base.any(&|n| matches!(n, Node::Slice { .. })) {
        return refuse(
            format!("{op} of nested slice"),
            "slices must appear at the top level of `sum`/`prod`/`mean`",
        );
    }
    let dims = base.ty.dims();
    let [dim] = dims.as_slice() else {
        return refuse(
            format!("{op} of multi-dimensional slice"),
            "use a loop or static slice bounds for multi-dimensional reductions",
        );
    };
    let plate = crate::expr::Plate {
        var: "s_red".to_owned(),
        dim: dim.clone(),
    };
    let p = Expr::plate(&plate);
    let mut cond: Option<Expr> = None;
    for slice in slices {
        if slice.axis != 0 {
            return refuse(format!("{op} of slice"), "invalid slice axis");
        }
        let mut push = |clause: Expr| -> Res<()> {
            cond = Some(match cond.take() {
                Some(prev) => Expr::bin(BinOp::And, prev, clause)?,
                None => clause,
            });
            Ok(())
        };
        if let Some(lo_e) = slice.lo {
            push(Expr::bin(BinOp::Ge, p.clone(), lo_e)?)?;
        }
        if let Some(hi_e) = slice.hi {
            push(Expr::bin(BinOp::Le, p.clone(), hi_e)?)?;
        }
    }
    let Some(cond) = cond else {
        return Ok(Expr::reduce(
            REDUCTIONS.iter().copied().find(|r| *r == op).expect("op"),
            base,
        ));
    };
    let elem = base.at(0, p)?;
    let neutral = if op == "prod" {
        Expr::real(1.0)
    } else {
        Expr::real(0.0)
    };
    let masked = Expr::map("select", vec![cond.clone(), elem, neutral.clone()])?;
    let vec_scan = Expr::new(
        Node::Scan {
            plate: plate.clone(),
            init: Box::new(neutral),
            carry: "s_acc".to_owned(),
            step: Box::new(masked),
            select_init: false,
        },
        ty.clone(),
    );
    match op {
        "sum" => Ok(Expr::reduce("sum", vec_scan)),
        "prod" => Ok(Expr::reduce("prod", vec_scan)),
        "mean" => {
            let count_scan = Expr::new(
                Node::Scan {
                    plate,
                    init: Box::new(Expr::real(0.0)),
                    carry: "s_cnt".to_owned(),
                    step: Box::new(Expr::map(
                        "select",
                        vec![cond, Expr::real(1.0), Expr::real(0.0)],
                    )?),
                    select_init: false,
                },
                ty,
            );
            Expr::bin(
                BinOp::Div,
                Expr::reduce("sum", vec_scan),
                Expr::reduce("sum", count_scan),
            )
        }
        _ => unreachable!(),
    }
}

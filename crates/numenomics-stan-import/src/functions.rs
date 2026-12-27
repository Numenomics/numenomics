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
            Expr::map("select", vec![first, a, b])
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
            // a + log(1 + exp(b - a))
            let [a, b] = take(name, args)?;
            let diff = Expr::bin(BinOp::Sub, b, a.clone())?;
            Expr::bin(BinOp::Add, a, Expr::map1("log1p_exp", diff))
        }
        "sum" | "prod" | "mean" | "max" | "min" | "log_sum_exp" => {
            let [x] = take(name, args)?;
            if x.ty.is_scalar() {
                return Ok(x);
            }
            if matches!(name, "max" | "min") && !x.is_defined(need) {
                return refuse(name, SKIPS_NAN);
            }
            let op = REDUCTIONS.iter().find(|op| **op == name);
            Ok(Expr::reduce(op.expect("listed reduction"), untransposed(x)))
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
        "abs" | "fabs" => "abs",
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

/// Scalar normalized log-density values `d_lpdf(x | args)` inside expressions (such as
/// `log_mix`), lowered to exact closed-form `.num` expressions with normalizing constants
/// preserved and Stan's argument domain constraints proven by `range.rs`.
pub(crate) fn lpdf(dist: &str, mut x: Expr, args: Vec<Expr>, need: Need) -> Res<Expr> {
    x.ty.scalar = Scalar::Real;
    let name = format!("{dist}_lpdf");
    if !x.ty.is_scalar() || args.iter().any(|a| !a.ty.is_scalar()) {
        return refuse(
            format!("{name} inside an expression"),
            "only the scalar normalized form is supported inside an expression",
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
        _ => refuse(
            format!("{name} inside an expression"),
            "a density is supported as its own `target +=` term, or as a scalar `normal`/`std_normal`/`cauchy`/`double_exponential`/`exponential`/`lognormal` `_lpdf` expression",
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

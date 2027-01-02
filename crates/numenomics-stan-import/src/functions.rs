//! Stan math functions with an exact `.num` form.

use crate::dims::DimTable;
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
        "hypot" => {
            let [a, b] = take(name, args)?;
            Expr::map("hypot", vec![a, b])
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
            if matches!(name, "max" | "min") && args.len() == 2 {
                let [a, b] = take(name, args)?;
                if !a.ty.is_scalar()
                    || !b.ty.is_scalar()
                    || a.ty.scalar == Scalar::Real
                    || b.ty.scalar == Scalar::Real
                {
                    return refuse(
                        format!("{name} with 2 non-integer arguments"),
                        "2-argument Stan `max(a, b)` / `min(a, b)` applies to scalar integers; use `fmax` / `fmin` for reals",
                    );
                }
                if !a.is_defined(need) || !b.is_defined(need) {
                    return refuse(name, SKIPS_NAN);
                }
                if let (Some(av), Some(bv)) = (a.const_int(), b.const_int()) {
                    let out = if name == "max" {
                        av.max(bv)
                    } else {
                        av.min(bv)
                    };
                    return Ok(Expr::int(i64::from(out)));
                }
                let cmp = if name == "max" { BinOp::Ge } else { BinOp::Le };
                let cond = Expr::bin(cmp, a.clone(), b.clone())?;
                return Expr::map("select", vec![cond, a, b]);
            }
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
            if x.ty.is_scalar() {
                return refuse(name, "the argument must be a vector, matrix or array");
            }
            if !matches!(x.node, Node::Slice { .. } | Node::VecLit(_)) {
                let kernel = if name == "sd" { "sd" } else { "variance" };
                return Ok(Expr::new(
                    Node::Call(kernel, vec![x]),
                    Ty::scalar(Scalar::Real),
                ));
            }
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
            let mut ty = x.ty.clone();
            ty.simplex = true;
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
        "transpose" => {
            let [x] = take(name, args)?;
            x.transpose()
        }
        "qr_thin_Q" | "qr_thin_R" => {
            let [x] = take(name, args)?;
            if x.depends_on_param() {
                return refuse(
                    format!("{name} on a parameter-dependent matrix"),
                    "`qr_thin_Q` and `qr_thin_R` are supported on data / `transformed data` matrices only",
                );
            }
            let (rows, cols) = match (x.ty.array.as_slice(), &x.ty.shape) {
                ([], Shape::Matrix(r, c)) => (r.clone(), c.clone()),
                _ => return refuse(name, "expected a 2D matrix argument"),
            };
            let (kernel, out_ty) = if name == "qr_thin_Q" {
                ("qr_thin_Q", Ty::matrix(rows, cols))
            } else {
                ("qr_thin_R", Ty::matrix(cols.clone(), cols))
            };
            Ok(Expr::new(Node::Call(kernel, vec![x]), out_ty))
        }
        "inverse" => {
            let [x] = take(name, args)?;
            if x.depends_on_param() {
                return refuse(
                    "inverse on a parameter-dependent matrix",
                    "`inverse` is supported on data / `transformed data` square matrices only",
                );
            }
            let dim = match (x.ty.array.as_slice(), &x.ty.shape) {
                ([], Shape::Matrix(r, c)) if r == c => r.clone(),
                _ => return refuse(name, "expected a square 2D matrix argument"),
            };
            Ok(Expr::new(
                Node::Call("inverse", vec![x]),
                Ty::matrix(dim.clone(), dim),
            ))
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
        "mdivide_left_tri_low" => {
            let [l, b] = take(name, args)?;
            let dim = match (l.ty.array.as_slice(), &l.ty.shape) {
                ([], Shape::Matrix(r, c)) if r == c => r.clone(),
                _ => return refuse(name, "the first argument must be a square 2D matrix"),
            };
            let out_ty = match (b.ty.array.as_slice(), &b.ty.shape) {
                ([], Shape::Vector(d)) if *d == dim => Ty::vector(dim),
                ([], Shape::Matrix(r, c)) if *r == dim => Ty::matrix(r.clone(), c.clone()),
                _ => {
                    return refuse(
                        name,
                        "the second argument must be a vector or matrix whose rows match `L`",
                    );
                }
            };
            Ok(Expr::new(Node::Call("solve_lower", vec![l, b]), out_ty))
        }
        "multiply_lower_tri_self_transpose" => {
            let [l] = take(name, args)?;
            if l.ty.tri == Tri::General {
                return refuse(
                    name,
                    "Stan ignores the entries above the diagonal, so the argument must be a known lower-triangular matrix such as a Cholesky factor",
                );
            }
            let dim = match (l.ty.array.as_slice(), &l.ty.shape) {
                ([], Shape::Matrix(r, c)) if r == c => r.clone(),
                _ => return refuse(name, "expected a square lower-triangular matrix"),
            };
            Ok(Expr::new(
                Node::Call("lower_self_transpose", vec![l]),
                Ty::matrix(dim.clone(), dim),
            ))
        }
        "tcrossprod" => {
            let [a] = take(name, args)?;
            let rows = match (a.ty.array.as_slice(), &a.ty.shape) {
                ([], Shape::Matrix(r, _)) => r.clone(),
                _ => return refuse(name, "expected a 2D matrix argument"),
            };
            Ok(Expr::new(
                Node::Call("tcrossprod", vec![a]),
                Ty::matrix(rows.clone(), rows),
            ))
        }
        "crossprod" => {
            let [a] = take(name, args)?;
            let cols = match (a.ty.array.as_slice(), &a.ty.shape) {
                ([], Shape::Matrix(_, c)) => c.clone(),
                _ => return refuse(name, "expected a 2D matrix argument"),
            };
            Ok(Expr::new(
                Node::Call("crossprod", vec![a]),
                Ty::matrix(cols.clone(), cols),
            ))
        }
        "quad_form" | "quad_form_sym" => {
            let [a, b] = take(name, args)?;
            if name == "quad_form_sym" && !a.is_symmetric() {
                return refuse(name, NOT_SYMMETRIC);
            }
            let dim = match (a.ty.array.as_slice(), &a.ty.shape) {
                ([], Shape::Matrix(r, c)) if r == c => r.clone(),
                _ => return refuse(name, "the first argument must be a square 2D matrix"),
            };
            let out_ty = match (b.ty.array.as_slice(), &b.ty.shape) {
                ([], Shape::Vector(d)) if *d == dim => Ty::scalar(Scalar::Real),
                ([], Shape::Matrix(r, c)) if *r == dim => Ty::matrix(c.clone(), c.clone()),
                _ => {
                    return refuse(
                        name,
                        "the second argument must be a vector or matrix whose rows match `A`",
                    );
                }
            };
            Ok(Expr::new(Node::Call("quad_form", vec![a, b]), out_ty))
        }
        "trace" => {
            let [a] = take(name, args)?;
            match (a.ty.array.as_slice(), &a.ty.shape) {
                ([], Shape::Matrix(r, c)) if r == c => Ok(Expr::new(
                    Node::Call("trace", vec![a]),
                    Ty::scalar(Scalar::Real),
                )),
                _ => refuse(name, "expected a square 2D matrix argument"),
            }
        }
        "diagonal" => {
            let [a] = take(name, args)?;
            let dim = match (a.ty.array.as_slice(), &a.ty.shape) {
                ([], Shape::Matrix(r, c)) if r == c => r.clone(),
                _ => return refuse(name, "expected a square 2D matrix argument"),
            };
            Ok(Expr::new(Node::Call("diagonal", vec![a]), Ty::vector(dim)))
        }
        "cumulative_sum" => {
            let [x] = take(name, args)?;
            let dim = only_dim(name, &x)?;
            let mut ty = x.ty.clone();
            ty.scalar = Scalar::Real;
            ty.tri = Tri::General;
            ty.simplex = false;
            let _ = dim;
            Ok(Expr::new(Node::Call("cumulative_sum", vec![x]), ty))
        }
        "log_determinant_spd" => {
            let [a] = take(name, args)?;
            if !a.is_symmetric() {
                return refuse(name, NOT_SYMMETRIC);
            }
            match (a.ty.array.as_slice(), &a.ty.shape) {
                ([], Shape::Matrix(r, c)) if r == c => Ok(Expr::new(
                    Node::Call("log_determinant", vec![a]),
                    Ty::scalar(Scalar::Real),
                )),
                _ => refuse(name, "expected a square 2D matrix argument"),
            }
        }
        "eigenvalues_sym" => {
            let [a] = take(name, args)?;
            if !a.is_symmetric() {
                return refuse(name, NOT_SYMMETRIC);
            }
            let dim = match (a.ty.array.as_slice(), &a.ty.shape) {
                ([], Shape::Matrix(r, c)) if r == c => r.clone(),
                _ => return refuse(name, "expected a square 2D matrix argument"),
            };
            Ok(Expr::new(
                Node::Call("eigenvalues_sym", vec![a]),
                Ty::vector(dim),
            ))
        }
        "eigenvectors_sym" => {
            let [a] = take(name, args)?;
            if !a.is_symmetric() {
                return refuse(name, NOT_SYMMETRIC);
            }
            let dim = match (a.ty.array.as_slice(), &a.ty.shape) {
                ([], Shape::Matrix(r, c)) if r == c => r.clone(),
                _ => return refuse(name, "expected a square 2D matrix argument"),
            };
            Ok(Expr::new(
                Node::Call("eigenvectors_sym", vec![a]),
                Ty::matrix(dim.clone(), dim),
            ))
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
            "random draws are only permitted inside `generated quantities`",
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
        "floor" => "floor",
        "ceil" => "ceil",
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
        "normal" | "logistic" | "gumbel" => {
            args.get(1).is_some_and(|sigma| !sigma.is_valid_scale(need))
        }
        "exponential" | "rayleigh" => {
            !x.is_valid_nonnegative(need) || args.first().is_some_and(|a| !a.is_valid_scale(need))
        }
        "pareto" => {
            !x.is_valid_nonnegative(need)
                || args.first().is_some_and(|m| !m.is_valid_scale(need))
                || args.get(1).is_some_and(|a| !a.is_valid_scale(need))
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
        "logistic" => {
            let [mu, s] = take(&name, args)?;
            let z = Expr::real_div(Expr::bin(BinOp::Sub, x, mu)?, s)?;
            Ok(Expr::map1("sigmoid", z))
        }
        "gumbel" => {
            let [mu, beta] = take(&name, args)?;
            let z = Expr::real_div(Expr::bin(BinOp::Sub, x, mu)?, beta)?;
            Ok(Expr::map1(
                "exp",
                Expr::neg(Expr::map1("exp", Expr::neg(z))),
            ))
        }
        "pareto" => {
            let [m, alpha] = take(&name, args)?;
            let cond = Expr::bin(BinOp::Le, x.clone(), m.clone())?;
            let x_gt_m = Expr::bin(BinOp::Gt, x.clone(), m.clone())?;
            let x_lt_2m = Expr::bin(
                BinOp::Lt,
                x.clone(),
                Expr::bin(BinOp::Mul, Expr::real(2.0), m.clone())?,
            )?;
            let delta = Expr::real_div(Expr::bin(BinOp::Sub, x.clone(), m.clone())?, m.clone())?;
            let safe_delta = Expr::map("select", vec![x_gt_m.clone(), delta, Expr::real(0.0)])?;
            let near = Expr::map1("log1p", safe_delta);
            let safe_x = Expr::map("select", vec![x_gt_m, x, m.clone()])?;
            let far = Expr::bin(BinOp::Sub, Expr::map1("log", safe_x), Expr::map1("log", m))?;
            let log_ratio = Expr::map("select", vec![x_lt_2m, near, far])?;
            let cdf_val = Expr::neg(Expr::map1(
                "expm1",
                Expr::neg(Expr::bin(BinOp::Mul, alpha, log_ratio)?),
            ));
            Expr::map("select", vec![cond, Expr::real(0.0), cdf_val])
        }
        _ => refuse(
            name,
            "only normal, logistic, gumbel, exponential, pareto and Rayleigh CDFs have an exact `.num` form",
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

/// Lowers a Stan `<dist>_rng(...)` call inside `generated quantities` to `.num`'s
/// declarative `<family>_rng(...)` `emit` kernel, preserving exact Stan parameterization
/// and 1-based category numbering for categorical / ordered draws.
#[allow(clippy::too_many_lines)]
pub(crate) fn rng_call(name: &str, args: Vec<Expr>) -> Res<Expr> {
    use numenomics_model::DistFamily as F;
    if name == "std_normal_rng" {
        let [] = take(name, args)?;
        return Ok(Expr::new(
            Node::Call("normal_rng", vec![Expr::real(0.0), Expr::real(1.0)]),
            Ty::scalar(Scalar::Real),
        ));
    }
    if name == "exp_mod_normal_rng" {
        let [mu, sigma, lambda] = take(name, args)?;
        let beta = Expr::map1("inv", lambda);
        let out_ty = scalar_or_shared_vec_ty(name, &[&mu, &sigma, &beta], Scalar::Real)?;
        return Ok(Expr::new(
            Node::Call("exgaussian_rng", vec![mu, sigma, beta]),
            out_ty,
        ));
    }
    if name == "chi_square_rng" {
        let [nu] = take(name, args)?;
        let half_nu = Expr::bin(BinOp::Mul, Expr::real(0.5), nu)?;
        let out_ty = scalar_or_shared_vec_ty(name, &[&half_nu], Scalar::Real)?;
        return Ok(Expr::new(
            Node::Call("gamma_rng", vec![half_nu, Expr::real(0.5)]),
            out_ty,
        ));
    }
    if name == "inv_chi_square_rng" {
        let [nu] = take(name, args)?;
        let half_nu = Expr::bin(BinOp::Mul, Expr::real(0.5), nu)?;
        let out_ty = scalar_or_shared_vec_ty(name, &[&half_nu], Scalar::Real)?;
        return Ok(Expr::new(
            Node::Call("inv_gamma_rng", vec![half_nu, Expr::real(0.5)]),
            out_ty,
        ));
    }
    if name == "rayleigh_rng" {
        let [sigma] = take(name, args)?;
        let scale = Expr::bin(BinOp::Mul, Expr::real(std::f64::consts::SQRT_2), sigma)?;
        let out_ty = scalar_or_shared_vec_ty(name, &[&scale], Scalar::Real)?;
        return Ok(Expr::new(
            Node::Call("weibull_rng", vec![Expr::real(2.0), scale]),
            out_ty,
        ));
    }
    if name == "neg_binomial_rng" {
        let [alpha, beta] = take(name, args)?;
        let mu = Expr::real_div(alpha.clone(), beta)?;
        let out_ty = scalar_or_shared_vec_ty(name, &[&mu, &alpha], Scalar::Int)?;
        return Ok(Expr::new(
            Node::Call("neg_binomial_2_rng", vec![mu, alpha]),
            out_ty,
        ));
    }

    let Some(base) = name.strip_suffix("_rng") else {
        return refuse(name, "expected a `*_rng` function call");
    };
    let Some(family) = crate::dists::family(base) else {
        return refuse(
            name,
            "this Stan `*_rng` family has no direct `.num` equivalent; compute it after sampling or use `predict`",
        );
    };
    let kernel: &'static str = rng_kernel_name(family);
    let expected = family.rng_arity();
    if args.len() != expected {
        return refuse(
            format!("{name} with {} argument(s)", args.len()),
            format!("expected {expected} argument(s)"),
        );
    }

    match family {
        F::Categorical | F::CategoricalLogit => {
            let [param] = take(name, args)?;
            if param.ty.dims().len() != 1 {
                return refuse(name, "expected a 1D probability/logit vector");
            }
            let draw = Expr::new(Node::Call(kernel, vec![param]), Ty::scalar(Scalar::Int));
            // Stan's `categorical*_rng` returns 1..K while `.num` returns 0..K-1.
            Expr::bin(BinOp::Add, draw, Expr::int(1))
        }
        F::OrderedLogistic
        | F::OrderedProbit
        | F::OrderedSratio
        | F::OrderedCratio
        | F::OrderedAcat => {
            let [eta, cuts] = take(name, args)?;
            if !eta.ty.is_scalar() || cuts.ty.dims().len() != 1 {
                return refuse(name, "expected a scalar predictor and 1D cutpoints vector");
            }
            let draw = Expr::new(Node::Call(kernel, vec![eta, cuts]), Ty::scalar(Scalar::Int));
            // Stan's `ordered_*_rng` returns 1..K while `.num` returns 0..K-1.
            Expr::bin(BinOp::Add, draw, Expr::int(1))
        }
        F::Dirichlet => {
            let [alpha] = take(name, args)?;
            let dim = only_dim(name, &alpha)?;
            Ok(Expr::new(Node::Call(kernel, vec![alpha]), Ty::vector(dim)))
        }
        F::Multinomial | F::MultinomialLogit | F::DirichletMultinomial => {
            let [param, n] = take(name, args)?;
            let dim = only_dim(name, &param)?;
            if !n.ty.is_scalar() {
                return refuse(name, "expected a scalar trial count `N`");
            }
            Ok(Expr::new(
                Node::Call(kernel, vec![param, n]),
                Ty::new(Scalar::Int, vec![dim], Shape::Scalar),
            ))
        }
        F::MvNormal | F::MvNormalChol | F::MvNormalPrec => {
            let [mu, mat] = take(name, args)?;
            let dim = match (mu.ty.dims().as_slice(), mat.ty.dims().as_slice()) {
                ([d], [r, c]) if d == r && d == c => d.clone(),
                ([], [r, c]) if r == c => r.clone(),
                _ => {
                    return refuse(
                        name,
                        "expected a vector (or scalar) mean and matching square matrix",
                    );
                }
            };
            Ok(Expr::new(
                Node::Call(kernel, vec![mu, mat]),
                Ty::vector(dim),
            ))
        }
        F::MvStudentT | F::MvStudentTChol => {
            let [nu, mu, mat] = take(name, args)?;
            if !nu.ty.is_scalar() {
                return refuse(name, "expected scalar degrees of freedom `nu`");
            }
            let dim = match (mu.ty.dims().as_slice(), mat.ty.dims().as_slice()) {
                ([d], [r, c]) if d == r && d == c => d.clone(),
                ([], [r, c]) if r == c => r.clone(),
                _ => {
                    return refuse(
                        name,
                        "expected scalar `nu`, vector (or scalar) mean, and matching square matrix",
                    );
                }
            };
            Ok(Expr::new(
                Node::Call(kernel, vec![nu, mu, mat]),
                Ty::vector(dim),
            ))
        }
        F::LkjCorrChol => refuse(
            name,
            "use `lkj_corr_cholesky_rng(K, eta)` with a declared dimension `K`",
        ),
        _ => {
            let scalar = if family.is_discrete() {
                Scalar::Int
            } else {
                Scalar::Real
            };
            let refs: Vec<&Expr> = args.iter().collect();
            let out_ty = scalar_or_shared_vec_ty(name, &refs, scalar)?;
            Ok(Expr::new(Node::Call(kernel, args), out_ty))
        }
    }
}

fn scalar_or_shared_vec_ty(name: &str, args: &[&Expr], scalar: Scalar) -> Res<Ty> {
    let mut vec_ty: Option<Ty> = None;
    for a in args {
        if a.ty.is_scalar() {
            continue;
        }
        if a.ty.rank() > 1 {
            return refuse(
                name,
                "vectorized `*_rng` supports scalar or 1D arguments; use a `for` loop for higher ranks",
            );
        }
        match &vec_ty {
            None => {
                let mut ty = a.ty.clone();
                ty.scalar = scalar;
                ty.tri = Tri::General;
                ty.simplex = false;
                vec_ty = Some(ty);
            }
            Some(existing) if existing.dims() == a.ty.dims() => {}
            Some(_) => {
                return refuse(
                    format!("mismatched sizes in {name}"),
                    "all non-scalar arguments must share the same dimension",
                );
            }
        }
    }
    Ok(vec_ty.unwrap_or_else(|| Ty::scalar(scalar)))
}

/// Static `.num` kernel identifier for every [`numenomics_model::DistFamily`] `<family>_rng`.
const fn rng_kernel_name(family: numenomics_model::DistFamily) -> &'static str {
    use numenomics_model::DistFamily as F;
    match family {
        F::Normal => "normal_rng",
        F::HalfNormal => "half_normal_rng",
        F::StudentT => "student_t_rng",
        F::HalfStudentT => "half_student_t_rng",
        F::Cauchy => "cauchy_rng",
        F::HalfCauchy => "half_cauchy_rng",
        F::Exponential => "exponential_rng",
        F::Gamma => "gamma_rng",
        F::InvGamma => "inv_gamma_rng",
        F::Beta => "beta_rng",
        F::Uniform => "uniform_rng",
        F::LogNormal => "log_normal_rng",
        F::Bernoulli => "bernoulli_rng",
        F::BernoulliLogit => "bernoulli_logit_rng",
        F::Binomial => "binomial_rng",
        F::BinomialLogit => "binomial_logit_rng",
        F::Poisson => "poisson_rng",
        F::PoissonLog => "poisson_log_rng",
        F::Categorical => "categorical_rng",
        F::CategoricalLogit => "categorical_logit_rng",
        F::Dirichlet => "dirichlet_rng",
        F::MvNormal => "mv_normal_rng",
        F::MvNormalChol => "mv_normal_chol_rng",
        F::MvNormalPrec => "mv_normal_prec_rng",
        F::LkjCorrChol => "lkj_corr_chol_rng",
        F::Weibull => "weibull_rng",
        F::ScaledInvChiSquare => "scaled_inv_chi_square_rng",
        F::NegBinomial2 => "neg_binomial_2_rng",
        F::NegBinomial2Log => "neg_binomial_2_log_rng",
        F::BetaBinomial => "beta_binomial_rng",
        F::BetaBinomialLogit => "beta_binomial_logit_rng",
        F::Multinomial => "multinomial_rng",
        F::MultinomialLogit => "multinomial_logit_rng",
        F::OrderedLogistic => "ordered_logistic_rng",
        F::OrderedProbit => "ordered_probit_rng",
        F::BetaPrime => "beta_prime_rng",
        F::Laplace => "laplace_rng",
        F::Kumaraswamy => "kumaraswamy_rng",
        F::Frechet => "frechet_rng",
        F::Gompertz => "gompertz_rng",
        F::SkewNormal => "skew_normal_rng",
        F::ShiftedLogNormal => "shifted_lognormal_rng",
        F::ExGaussian => "exgaussian_rng",
        F::AsymLaplace => "asym_laplace_rng",
        F::InvGaussian => "inv_gaussian_rng",
        F::GenExtremeValue => "gen_extreme_value_rng",
        F::DirichletMultinomial => "dirichlet_multinomial_rng",
        F::VonMises => "von_mises_rng",
        F::OrderedSratio => "ordered_sratio_rng",
        F::OrderedCratio => "ordered_cratio_rng",
        F::OrderedAcat => "ordered_acat_rng",
        F::Wiener => "wiener_rng",
        F::Pareto => "pareto_rng",
        F::MvStudentT => "mv_student_t_rng",
        F::MvStudentTChol => "mv_student_t_chol_rng",
        F::BetaProportion => "beta_proportion_rng",
        F::Logistic => "logistic_rng",
        F::Gumbel => "gumbel_rng",
        F::ZeroInflatedPoisson => "zero_inflated_poisson_rng",
        F::ZeroInflatedNegBinomial => "zero_inflated_neg_binomial_rng",
        F::HurdlePoisson => "hurdle_poisson_rng",
        F::HurdleNegBinomial => "hurdle_neg_binomial_rng",
    }
}

/// Normalized log-density values `d_lpdf(x | args)` inside expressions (such as
/// `log_mix` or `log_sum_exp` mixture accumulators, or `log_lik` in `generated quantities`),
/// lowered to exact `.num` expressions or built-in `.num` density kernels (`mv_normal_lpdf`,
/// `mv_normal_chol_lpdf`, `mv_student_t_lpdf`) with normalizing constants
/// preserved and Stan's argument domain constraints proven by `range.rs`.
#[allow(clippy::too_many_lines)]
pub(crate) fn lpdf(dist: &str, mut x: Expr, args: Vec<Expr>, need: Need, in_gq: bool) -> Res<Expr> {
    x.ty.scalar = Scalar::Real;
    let name = format!("{dist}_lpdf");
    if dist == "normal_id_glm" {
        let [x_mat, alpha, beta, sigma] = take(&name, args)?;
        let eta = Expr::bin(BinOp::Add, alpha, Expr::mul(x_mat, beta)?)?;
        return lpdf("normal", x, vec![eta, sigma], need, in_gq);
    }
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
        "dirichlet" => {
            let [alpha] = take(&name, args)?;
            return dirichlet_lpdf(&name, x, alpha, need, in_gq);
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
            if !rate.is_valid_scale(need) {
                return invalid_domain();
            }
            let proven = x.range().is_nonnegative();
            if !proven && !in_gq {
                return invalid_domain();
            }
            let term = Expr::bin(BinOp::Mul, rate.clone(), x.clone())?;
            let density = Expr::bin(BinOp::Sub, Expr::map1("log", rate), term)?;
            if proven {
                Ok(density)
            } else {
                guard_gq_support(Expr::bin(BinOp::Ge, x, Expr::real(0.0))?, density)
            }
        }
        "lognormal" => {
            let [mu, sigma] = take(&name, args)?;
            if !sigma.is_valid_scale(need) {
                return invalid_domain();
            }
            let proven = x.range().is_positive();
            if !proven && !in_gq {
                return invalid_domain();
            }
            let log_x = Expr::map1("log", x.clone());
            let z = Expr::bin(
                BinOp::Div,
                Expr::bin(BinOp::Sub, log_x.clone(), mu)?,
                sigma.clone(),
            )?;
            let head = Expr::bin(BinOp::Sub, Expr::neg(half_ln_2pi), Expr::map1("log", sigma))?;
            let head = Expr::bin(BinOp::Sub, head, log_x)?;
            let quad = Expr::bin(BinOp::Mul, Expr::real(0.5), Expr::map1("square", z))?;
            let density = Expr::bin(BinOp::Sub, head, quad)?;
            if proven {
                Ok(density)
            } else {
                guard_gq_support(Expr::bin(BinOp::Gt, x, Expr::real(0.0))?, density)
            }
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
            if !alpha.is_valid_scale(need) || !beta.is_valid_scale(need) {
                return invalid_domain();
            }
            let proven = x.range().is_positive();
            if !proven && !in_gq {
                return invalid_domain();
            }
            let t1 = Expr::bin(BinOp::Mul, alpha.clone(), Expr::map1("log", beta.clone()))?;
            let t2 = Expr::map1("lgamma", alpha.clone());
            let t3 = Expr::bin(
                BinOp::Mul,
                Expr::bin(BinOp::Sub, alpha, Expr::int(1))?,
                Expr::map1("log", x.clone()),
            )?;
            let t4 = Expr::bin(BinOp::Mul, beta, x.clone())?;
            let density = Expr::bin(
                BinOp::Sub,
                Expr::bin(BinOp::Add, Expr::bin(BinOp::Sub, t1, t2)?, t3)?,
                t4,
            )?;
            if proven {
                Ok(density)
            } else {
                guard_gq_support(Expr::bin(BinOp::Gt, x, Expr::real(0.0))?, density)
            }
        }
        "inv_gamma" => {
            let [alpha, beta] = take(&name, args)?;
            if !alpha.is_valid_scale(need) || !beta.is_valid_scale(need) {
                return invalid_domain();
            }
            let proven = x.range().is_positive();
            if !proven && !in_gq {
                return invalid_domain();
            }
            let t1 = Expr::bin(BinOp::Mul, alpha.clone(), Expr::map1("log", beta.clone()))?;
            let t2 = Expr::map1("lgamma", alpha.clone());
            let t3 = Expr::bin(
                BinOp::Mul,
                Expr::bin(BinOp::Add, alpha, Expr::int(1))?,
                Expr::map1("log", x.clone()),
            )?;
            let t4 = Expr::bin(BinOp::Div, beta, x.clone())?;
            let density = Expr::bin(
                BinOp::Sub,
                Expr::bin(BinOp::Sub, Expr::bin(BinOp::Sub, t1, t2)?, t3)?,
                t4,
            )?;
            if proven {
                Ok(density)
            } else {
                guard_gq_support(Expr::bin(BinOp::Gt, x, Expr::real(0.0))?, density)
            }
        }
        "scaled_inv_chi_square" => {
            let [nu, s] = take(&name, args)?;
            if !nu.is_valid_scale(need) || !s.is_valid_scale(need) {
                return invalid_domain();
            }
            let proven = x.range().is_positive();
            if !proven && !in_gq {
                return invalid_domain();
            }
            let half_nu = Expr::bin(BinOp::Mul, Expr::real(0.5), nu.clone())?;
            let t1 = Expr::bin(
                BinOp::Mul,
                half_nu.clone(),
                Expr::map1("log", half_nu.clone()),
            )?;
            let t2 = Expr::map1("lgamma", half_nu.clone());
            let t3 = Expr::bin(BinOp::Mul, nu.clone(), Expr::map1("log", s.clone()))?;
            let t4 = Expr::bin(
                BinOp::Mul,
                Expr::bin(BinOp::Add, half_nu, Expr::int(1))?,
                Expr::map1("log", x.clone()),
            )?;
            let t5 = Expr::bin(
                BinOp::Div,
                Expr::bin(
                    BinOp::Mul,
                    Expr::bin(BinOp::Mul, Expr::real(0.5), nu)?,
                    Expr::map1("square", s),
                )?,
                x.clone(),
            )?;
            let density = Expr::bin(
                BinOp::Sub,
                Expr::bin(
                    BinOp::Sub,
                    Expr::bin(BinOp::Add, Expr::bin(BinOp::Sub, t1, t2)?, t3)?,
                    t4,
                )?,
                t5,
            )?;
            if proven {
                Ok(density)
            } else {
                guard_gq_support(Expr::bin(BinOp::Gt, x, Expr::real(0.0))?, density)
            }
        }
        "beta" => {
            let [alpha, beta] = take(&name, args)?;
            if !alpha.is_valid_scale(need) || !beta.is_valid_scale(need) {
                return invalid_domain();
            }
            let proven = x.range().is_positive()
                && crate::range::Range::closed(1.0, 1.0).is_above(x.range());
            if !proven && !in_gq {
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
                Expr::map1("log1p", Expr::neg(x.clone())),
            )?;
            let density = Expr::bin(BinOp::Add, Expr::bin(BinOp::Add, norm, t1)?, t2)?;
            if proven {
                Ok(density)
            } else {
                let cond = Expr::bin(
                    BinOp::And,
                    Expr::bin(BinOp::Gt, x.clone(), Expr::real(0.0))?,
                    Expr::bin(BinOp::Lt, x, Expr::real(1.0))?,
                )?;
                guard_gq_support(cond, density)
            }
        }
        "beta_proportion" => {
            let [mu, kappa] = take(&name, args)?;
            let mu_ok = mu.range().is_positive()
                && crate::range::Range::closed(1.0, 1.0).is_above(mu.range());
            if (!mu_ok && (mu.depends_on_param() || need == Need::Always))
                || !kappa.is_valid_scale(need)
            {
                return invalid_domain();
            }
            let proven = x.range().is_positive()
                && crate::range::Range::closed(1.0, 1.0).is_above(x.range());
            if !proven && !in_gq {
                return invalid_domain();
            }
            let alpha = Expr::bin(BinOp::Mul, mu.clone(), kappa.clone())?;
            let one_minus_mu = Expr::bin(BinOp::Sub, Expr::real(1.0), mu)?;
            let beta = Expr::bin(BinOp::Mul, one_minus_mu, kappa.clone())?;
            let norm = Expr::bin(
                BinOp::Sub,
                Expr::map1("lgamma", kappa),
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
                Expr::map1("log1p", Expr::neg(x.clone())),
            )?;
            let density = Expr::bin(BinOp::Add, Expr::bin(BinOp::Add, norm, t1)?, t2)?;
            if proven {
                Ok(density)
            } else {
                let cond = Expr::bin(
                    BinOp::And,
                    Expr::bin(BinOp::Gt, x.clone(), Expr::real(0.0))?,
                    Expr::bin(BinOp::Lt, x, Expr::real(1.0))?,
                )?;
                guard_gq_support(cond, density)
            }
        }
        "logistic" => {
            let [mu, s] = take(&name, args)?;
            if !s.is_valid_scale(need) {
                return invalid_domain();
            }
            let az = Expr::map1(
                "abs",
                Expr::real_div(Expr::bin(BinOp::Sub, x, mu)?, s.clone())?,
            );
            let head = Expr::bin(BinOp::Sub, Expr::neg(Expr::map1("log", s)), az.clone())?;
            let tail = Expr::bin(
                BinOp::Mul,
                Expr::real(2.0),
                Expr::map1("log1p_exp", Expr::neg(az)),
            )?;
            Expr::bin(BinOp::Sub, head, tail)
        }
        "gumbel" => {
            let [mu, beta] = take(&name, args)?;
            if !beta.is_valid_scale(need) {
                return invalid_domain();
            }
            let z = Expr::real_div(Expr::bin(BinOp::Sub, x, mu)?, beta.clone())?;
            let sum_z = Expr::bin(BinOp::Add, z.clone(), Expr::map1("exp", Expr::neg(z)))?;
            Expr::bin(BinOp::Sub, Expr::neg(sum_z), Expr::map1("log", beta))
        }
        "chi_square" => {
            let [nu] = take(&name, args)?;
            let half_nu = Expr::bin(BinOp::Mul, Expr::real(0.5), nu)?;
            lpdf("gamma", x, vec![half_nu, Expr::real(0.5)], need, in_gq)
        }
        "inv_chi_square" => {
            let [nu] = take(&name, args)?;
            let half_nu = Expr::bin(BinOp::Mul, Expr::real(0.5), nu)?;
            lpdf("inv_gamma", x, vec![half_nu, Expr::real(0.5)], need, in_gq)
        }
        "rayleigh" => {
            let [sigma] = take(&name, args)?;
            let scale = Expr::bin(BinOp::Mul, Expr::real(std::f64::consts::SQRT_2), sigma)?;
            lpdf("weibull", x, vec![Expr::real(2.0), scale], need, in_gq)
        }
        "skew_normal" => {
            let [xi, omega, alpha] = take(&name, args)?;
            if !omega.is_valid_scale(need) {
                return invalid_domain();
            }
            let z = Expr::real_div(Expr::bin(BinOp::Sub, x, xi)?, omega.clone())?;
            let norm_head = Expr::bin(
                BinOp::Sub,
                Expr::bin(BinOp::Sub, ln_2, half_ln_2pi)?,
                Expr::map1("log", omega),
            )?;
            let quad = Expr::bin(BinOp::Mul, Expr::real(0.5), Expr::map1("square", z.clone()))?;
            let log_phi = Expr::map1("log", Expr::map1("Phi", Expr::bin(BinOp::Mul, alpha, z)?));
            Expr::bin(BinOp::Add, Expr::bin(BinOp::Sub, norm_head, quad)?, log_phi)
        }
        "von_mises" => {
            let [mu, kappa] = take(&name, args)?;
            if !kappa.is_valid_scale(need) {
                return invalid_domain();
            }
            let cos_diff = Expr::map1("cos", Expr::bin(BinOp::Sub, x, mu)?);
            let t1 = Expr::bin(BinOp::Mul, kappa.clone(), cos_diff)?;
            let t2 = Expr::bin(
                BinOp::Add,
                Expr::real((2.0 * std::f64::consts::PI).ln()),
                Expr::map1("log_bessel_i0", kappa),
            )?;
            Expr::bin(BinOp::Sub, t1, t2)
        }
        "exp_mod_normal" => {
            let [mu, sigma, lambda] = take(&name, args)?;
            if !sigma.is_valid_scale(need) || !lambda.is_valid_scale(need) {
                return invalid_domain();
            }
            // Sign-dependent tail-stable ex-Gaussian / exp_mod_normal formulation
            // (`z = (x - mu) / sigma`, `k = sigma * lambda`, `u = (k - z) / sqrt(2)`):
            //   u >= 0: ln(lambda) - ln(2) - 0.5*z^2 + ln(erfcx(u))
            //   u <  0: ln(lambda) + k*(0.5*k - z) + ln(Phi(z - k))  (Phi(z - k) > 0.5, overflow-free)
            let z = Expr::real_div(Expr::bin(BinOp::Sub, x, mu)?, sigma.clone())?;
            let k = Expr::bin(BinOp::Mul, sigma, lambda.clone())?;
            let u = Expr::bin(
                BinOp::Mul,
                Expr::bin(BinOp::Sub, k.clone(), z.clone())?,
                Expr::real(std::f64::consts::FRAC_1_SQRT_2),
            )?;
            let u_ge_0 = Expr::bin(BinOp::Ge, u.clone(), Expr::real(0.0))?;
            let u_nonneg = Expr::map("select", vec![u_ge_0.clone(), u, Expr::real(0.0)])?;
            let log_lam = Expr::map1("log", lambda);
            let pos_head = Expr::bin(BinOp::Sub, log_lam.clone(), ln_2)?;
            let quad = Expr::bin(BinOp::Mul, Expr::real(0.5), Expr::map1("square", z.clone()))?;
            let pos_lp = Expr::bin(
                BinOp::Add,
                Expr::bin(BinOp::Sub, pos_head, quad)?,
                Expr::map1("log", Expr::map1("erfcx", u_nonneg)),
            )?;
            let z_minus_k = Expr::bin(BinOp::Sub, z.clone(), k.clone())?;
            let z_minus_k_pos =
                Expr::map("select", vec![u_ge_0.clone(), Expr::real(0.0), z_minus_k])?;
            let half_k_minus_z = Expr::bin(
                BinOp::Sub,
                Expr::bin(BinOp::Mul, Expr::real(0.5), k.clone())?,
                z,
            )?;
            let neg_lp = Expr::bin(
                BinOp::Add,
                Expr::bin(
                    BinOp::Add,
                    log_lam,
                    Expr::bin(BinOp::Mul, k, half_k_minus_z)?,
                )?,
                Expr::map1("log", Expr::map1("Phi", z_minus_k_pos)),
            )?;
            Expr::map("select", vec![u_ge_0, pos_lp, neg_lp])
        }
        "weibull" => {
            let [alpha, sigma] = take(&name, args)?;
            if !alpha.is_valid_scale(need) || !sigma.is_valid_scale(need) {
                return invalid_domain();
            }
            let proven = x.range().is_positive();
            if !proven && !in_gq {
                return invalid_domain();
            }
            let r = Expr::real_div(x.clone(), sigma.clone())?;
            let head = Expr::bin(
                BinOp::Sub,
                Expr::map1("log", alpha.clone()),
                Expr::map1("log", sigma),
            )?;
            let mid = Expr::bin(
                BinOp::Mul,
                Expr::bin(BinOp::Sub, alpha.clone(), Expr::int(1))?,
                Expr::map1("log", r.clone()),
            )?;
            let tail = Expr::bin(BinOp::Pow, r, alpha)?;
            let density = Expr::bin(BinOp::Sub, Expr::bin(BinOp::Add, head, mid)?, tail)?;
            if proven {
                Ok(density)
            } else {
                guard_gq_support(Expr::bin(BinOp::Gt, x, Expr::real(0.0))?, density)
            }
        }
        "frechet" => {
            let [alpha, sigma] = take(&name, args)?;
            if !alpha.is_valid_scale(need) || !sigma.is_valid_scale(need) {
                return invalid_domain();
            }
            let proven = x.range().is_positive();
            if !proven && !in_gq {
                return invalid_domain();
            }
            let r = Expr::real_div(x.clone(), sigma.clone())?;
            let head = Expr::bin(
                BinOp::Sub,
                Expr::map1("log", alpha.clone()),
                Expr::map1("log", sigma),
            )?;
            let mid = Expr::bin(
                BinOp::Mul,
                Expr::bin(BinOp::Add, alpha.clone(), Expr::int(1))?,
                Expr::map1("log", r.clone()),
            )?;
            let tail = Expr::bin(BinOp::Pow, r, Expr::neg(alpha))?;
            let density = Expr::bin(BinOp::Sub, Expr::bin(BinOp::Sub, head, mid)?, tail)?;
            if proven {
                Ok(density)
            } else {
                guard_gq_support(Expr::bin(BinOp::Gt, x, Expr::real(0.0))?, density)
            }
        }
        "pareto" => {
            let [m, alpha] = take(&name, args)?;
            if !m.is_valid_scale(need) || !alpha.is_valid_scale(need) {
                return invalid_domain();
            }
            let proven = x.range().is_positive() && x.range().is_above(m.range());
            if !proven && !in_gq {
                return invalid_domain();
            }
            // Cancellation-free `ln(alpha) - ln(m) - (alpha + 1) * ln(x / m)` using
            // `log1p((x - m) / m)` when `x < 2 * m`.
            let x_ge_m = Expr::bin(BinOp::Ge, x.clone(), m.clone())?;
            let x_lt_2m = Expr::bin(
                BinOp::Lt,
                x.clone(),
                Expr::bin(BinOp::Mul, Expr::real(2.0), m.clone())?,
            )?;
            let delta = Expr::real_div(Expr::bin(BinOp::Sub, x.clone(), m.clone())?, m.clone())?;
            let safe_delta = Expr::map("select", vec![x_ge_m.clone(), delta, Expr::real(0.0)])?;
            let near = Expr::map1("log1p", safe_delta);
            let safe_x = Expr::map("select", vec![x_ge_m.clone(), x, m.clone()])?;
            let log_m = Expr::map1("log", m);
            let far = Expr::bin(BinOp::Sub, Expr::map1("log", safe_x), log_m.clone())?;
            let log_ratio = Expr::map("select", vec![x_lt_2m, near, far])?;
            let head = Expr::bin(BinOp::Sub, Expr::map1("log", alpha.clone()), log_m)?;
            let tail = Expr::bin(
                BinOp::Mul,
                Expr::bin(BinOp::Add, alpha, Expr::real(1.0))?,
                log_ratio,
            )?;
            let density = Expr::bin(BinOp::Sub, head, tail)?;
            if proven {
                Ok(density)
            } else {
                guard_gq_support(x_ge_m, density)
            }
        }
        "uniform" => {
            let [a, b] = take(&name, args)?;
            let diff = Expr::bin(BinOp::Sub, b.clone(), a.clone())?;
            if !diff.is_valid_scale(need) {
                return invalid_domain();
            }
            let proven = x.range().lo >= a.range().hi && x.range().hi <= b.range().lo;
            if !proven && !in_gq {
                return invalid_domain();
            }
            let density = Expr::neg(Expr::map1("log", diff));
            if proven {
                Ok(density)
            } else {
                let cond = Expr::bin(
                    BinOp::And,
                    Expr::bin(BinOp::Ge, x.clone(), a)?,
                    Expr::bin(BinOp::Le, x, b)?,
                )?;
                guard_gq_support(cond, density)
            }
        }
        _ => refuse(
            format!("{name} inside an expression"),
            "a density is supported as its own `target +=` term, or as a supported normalized `_lpdf` expression",
        ),
    }
}

/// Discrete log-probability-mass values `d_lpmf(k | args)` and unnormalized
/// `d_lupmf(k | args)` inside expressions (such as marginalized discrete
/// `log_sum_exp` / `log_mix` accumulators), lowered to exact `.num` expressions
/// matching Stan Math's exact `include_summand` normalization rules, cancellation-free
/// NB2 identities, boundary guards (`0 * log(0)`), and structural simplex/domain proofs.
#[allow(clippy::too_many_lines)]
pub(crate) fn lpmf(
    dist: &str,
    x: Expr,
    args: Vec<Expr>,
    need: Need,
    unnormalized: bool,
    dims: &DimTable,
    in_gq: bool,
) -> Res<Expr> {
    let suffix = if unnormalized { "lupmf" } else { "lpmf" };
    let name = format!("{dist}_{suffix}");
    if x.ty.scalar != Scalar::Int {
        return refuse(
            format!("{name} with a non-integer outcome"),
            "discrete `_lpmf` / `_lupmf` outcomes must be `int` or `array[] int`",
        );
    }

    match dist {
        "bernoulli_logit_glm" => {
            let [x_mat, alpha, beta] = take(&name, args)?;
            let eta = Expr::bin(BinOp::Add, alpha, Expr::mul(x_mat, beta)?)?;
            return lpmf(
                "bernoulli_logit",
                x,
                vec![eta],
                need,
                unnormalized,
                dims,
                in_gq,
            );
        }
        "poisson_log_glm" => {
            let [x_mat, alpha, beta] = take(&name, args)?;
            let eta = Expr::bin(BinOp::Add, alpha, Expr::mul(x_mat, beta)?)?;
            return lpmf("poisson_log", x, vec![eta], need, unnormalized, dims, in_gq);
        }
        "neg_binomial_2_log_glm" => {
            let [x_mat, alpha, beta, phi] = take(&name, args)?;
            let eta = Expr::bin(BinOp::Add, alpha, Expr::mul(x_mat, beta)?)?;
            return lpmf(
                "neg_binomial_2_log",
                x,
                vec![eta, phi],
                need,
                unnormalized,
                dims,
                in_gq,
            );
        }
        "neg_binomial" => {
            let [alpha, beta] = take(&name, args)?;
            if !beta.is_valid_scale(need) {
                return refuse(
                    format!("{name} with possibly non-positive beta"),
                    "Stan rejects `beta <= 0` in `neg_binomial`; declare it with `<lower=0>`",
                );
            }
            let mu = Expr::real_div(alpha.clone(), beta)?;
            return lpmf(
                "neg_binomial_2",
                x,
                vec![mu, alpha],
                need,
                unnormalized,
                dims,
                in_gq,
            );
        }
        "categorical" | "categorical_logit" => {
            let [param] = take(&name, args)?;
            return categorical_lpmf(
                &name,
                dist == "categorical_logit",
                x,
                param,
                need,
                unnormalized,
                dims,
            );
        }
        "multinomial" | "multinomial_logit" => {
            let [param] = take(&name, args)?;
            return multinomial_lpmf(
                &name,
                dist == "multinomial_logit",
                x,
                param,
                need,
                unnormalized,
                in_gq,
            );
        }
        "dirichlet_multinomial" => {
            let [alpha] = take(&name, args)?;
            return dirichlet_multinomial_lpmf(&name, x, alpha, need, unnormalized, in_gq);
        }
        _ => {}
    }

    if x.ty.rank() > 1 || args.iter().any(|a| a.ty.rank() > 1) {
        return refuse(
            format!("{name} inside an expression"),
            "only scalar and 1D vectorized discrete `_lpmf` / `_lupmf` forms are supported inside an expression",
        );
    }

    // Support 1D masked slices on the outcome (e.g. `poisson_lpmf(D[1:s] | rate)`)
    // when all distribution parameters are scalar.
    let (x, x_slices) = x.unwrap_slices();
    if x.any(&|n| matches!(n, Node::Slice { .. }))
        || args
            .iter()
            .any(|a| a.any(&|n| matches!(n, Node::Slice { .. })))
    {
        return refuse(
            format!("{name} of a nested or parameter slice"),
            "slices in `_lpmf` / `_lupmf` must be a top-level 1D outcome slice with scalar parameters, or written as an explicit loop",
        );
    }
    if !x_slices.is_empty() && args.iter().any(|a| !a.ty.is_scalar()) {
        return refuse(
            format!("{name} of a sliced outcome with vector parameters"),
            "write an explicit loop when slicing both outcome and parameter vectors",
        );
    }

    let x_const = x.const_int();
    let x_range = x.range();
    let x_int = x.clone();
    let mut x_real = x;
    x_real.ty.scalar = Scalar::Real;

    let valid_pos = |e: &Expr| e.is_valid_scale(need) && e.range().hi > 0.0;
    let valid_nonneg = |e: &Expr| {
        if e.depends_on_param() || need == Need::Always {
            e.range().is_nonnegative()
        } else {
            e.range().lo >= 0.0
        }
    };
    let invalid_domain = |hint: &str| {
        Refusal::new(
            format!("{name} with a possibly invalid argument"),
            hint.to_owned(),
        )
    };
    let check_prob = |p: &Expr, needs_log_p: bool, needs_log1m_p: bool| -> Res<()> {
        let r = p.range();
        if p.depends_on_param() || need == Need::Always {
            if !r.is_probability() {
                return Err(invalid_domain(
                    "Stan rejects a probability outside [0, 1]; declare it with `<lower=0, upper=1>`",
                ));
            }
            if needs_log_p && !r.is_positive() {
                return Err(invalid_domain(
                    "probability may equal 0 where `log(p)` is required; declare it with `<lower=0, upper=1>`",
                ));
            }
            if needs_log1m_p && !crate::range::Range::closed(1.0, 1.0).is_above(r) {
                return Err(invalid_domain(
                    "probability may equal 1 where `log1m(p)` is required; declare it with `<lower=0, upper=1>`",
                ));
            }
        } else {
            if r.hi < 0.0 || r.lo > 1.0 || r.lo < 0.0 || r.hi > 1.0 {
                return Err(invalid_domain("probability is outside [0, 1]"));
            }
            if needs_log_p && r.hi <= 0.0 {
                return Err(invalid_domain(
                    "probability is non-positive where `log(p)` is required (`LOG_ZERO` in Stan)",
                ));
            }
            if needs_log1m_p && r.lo >= 1.0 {
                return Err(invalid_domain(
                    "probability is >= 1 where `log1m(p)` is required (`LOG_ZERO` in Stan)",
                ));
            }
        }
        Ok(())
    };

    let elem_lp = match dist {
        "poisson" => {
            let [lam] = take(&name, args)?;
            if !x_range.is_nonnegative() {
                return Err(invalid_domain(
                    "Stan rejects negative Poisson counts; declare count outcomes with `<lower=0>`",
                ));
            }
            if !valid_nonneg(&lam) {
                return Err(invalid_domain(
                    "Stan rejects negative Poisson rate; declare it with `<lower=0>`",
                ));
            }
            let needs_log_lam = x_range.hi > 0.0;
            if needs_log_lam && !valid_pos(&lam) {
                return Err(invalid_domain(
                    "Stan rejects non-positive Poisson rate where count > 0; declare it with `<lower=0>`",
                ));
            }
            check_const_zero_log_pairs(&name, &x_int, &lam, |k, l| k > 0 && l <= 0.0)?;
            // Stan Math `poisson_lpmf`: `if (!include_summand<propto, T_rate>::value) return 0.0;`
            if unnormalized && !lam.depends_on_param() {
                return Ok(Expr::real(0.0));
            }
            if x_const == Some(0) {
                Expr::neg(lam)
            } else {
                // Guard `log(lam)` with `select(k == 0, 1.0, lam)` so `k == 0, lam == 0`
                // never computes `0 * log(0) = NaN` in forward or reverse AD.
                let is_zero = Expr::bin(BinOp::Eq, x_int, Expr::int(0))?;
                let safe_lam = Expr::map("select", vec![is_zero, Expr::real(1.0), lam.clone()])?;
                let core = Expr::bin(
                    BinOp::Sub,
                    Expr::bin(BinOp::Mul, x_real.clone(), Expr::map1("log", safe_lam))?,
                    lam,
                )?;
                if unnormalized {
                    core
                } else {
                    let lg = Expr::map1("lgamma", Expr::bin(BinOp::Add, x_real, Expr::int(1))?);
                    Expr::bin(BinOp::Sub, core, lg)?
                }
            }
        }
        "poisson_log" => {
            let [alpha] = take(&name, args)?;
            if !x_range.is_nonnegative() {
                return Err(invalid_domain(
                    "Stan rejects negative Poisson counts; declare count outcomes with `<lower=0>`",
                ));
            }
            if unnormalized && !alpha.depends_on_param() {
                return Ok(Expr::real(0.0));
            }
            if x_const == Some(0) {
                Expr::neg(Expr::map1("exp", alpha))
            } else {
                let core = Expr::bin(
                    BinOp::Sub,
                    Expr::bin(BinOp::Mul, x_real.clone(), alpha.clone())?,
                    Expr::map1("exp", alpha),
                )?;
                if unnormalized {
                    core
                } else {
                    let lg = Expr::map1("lgamma", Expr::bin(BinOp::Add, x_real, Expr::int(1))?);
                    Expr::bin(BinOp::Sub, core, lg)?
                }
            }
        }
        "bernoulli" => {
            let [p] = take(&name, args)?;
            if !x_range.is_probability() {
                return Err(invalid_domain(
                    "Stan rejects Bernoulli outcomes outside {0, 1}; declare them with `<lower=0, upper=1>`",
                ));
            }
            let needs_log_p = x_range.hi > 0.0;
            let needs_log1m_p = x_range.lo < 1.0;
            check_prob(&p, needs_log_p, needs_log1m_p)?;
            check_const_zero_log_pairs(&name, &x_int, &p, |y, pv| {
                (y == 1 && pv <= 0.0) || (y == 0 && pv >= 1.0)
            })?;
            if unnormalized && !p.depends_on_param() {
                return Ok(Expr::real(0.0));
            }
            match x_const {
                Some(1) => Expr::map1("log", p),
                Some(0) => Expr::map1("log1p", Expr::neg(p)),
                _ => {
                    // Guard both log inputs BEFORE `log`/`log1p` so boundary arrays like
                    // `bernoulli_lpmf([0, 1] | [0.0, 1.0])` evaluate to exact `0.0` without
                    // `0 * log(0)` NaNs in value or reverse-mode AD!
                    let is_one = Expr::bin(BinOp::Eq, x_int, Expr::int(1))?;
                    let safe_p =
                        Expr::map("select", vec![is_one.clone(), p.clone(), Expr::real(1.0)])?;
                    let safe_q = Expr::map("select", vec![is_one, Expr::real(0.0), p])?;
                    Expr::bin(
                        BinOp::Add,
                        Expr::map1("log", safe_p),
                        Expr::map1("log1p", Expr::neg(safe_q)),
                    )?
                }
            }
        }
        "bernoulli_logit" => {
            let [alpha] = take(&name, args)?;
            if !x_range.is_probability() {
                return Err(invalid_domain(
                    "Stan rejects Bernoulli outcomes outside {0, 1}; declare them with `<lower=0, upper=1>`",
                ));
            }
            if unnormalized && !alpha.depends_on_param() {
                return Ok(Expr::real(0.0));
            }
            match x_const {
                Some(1) => Expr::neg(Expr::map1("log1p_exp", Expr::neg(alpha))),
                Some(0) => Expr::neg(Expr::map1("log1p_exp", alpha)),
                _ => {
                    let is_one = Expr::bin(BinOp::Eq, x_int, Expr::int(1))?;
                    let lp1 = Expr::neg(Expr::map1("log1p_exp", Expr::neg(alpha.clone())));
                    let lp0 = Expr::neg(Expr::map1("log1p_exp", alpha));
                    Expr::map("select", vec![is_one, lp1, lp0])?
                }
            }
        }
        "binomial" => {
            let [n, p] = take(&name, args)?;
            if n.ty.scalar != Scalar::Int {
                return refuse(
                    format!("{name} with non-integer trials"),
                    "binomial trial counts `N` must be `int` or `array[] int`",
                );
            }
            let n_const = n.const_int();
            let n_range = n.range();
            if !x_range.is_nonnegative() || !n_range.is_nonnegative() || x_range.lo > n_range.hi {
                return Err(invalid_domain(
                    "Stan requires `0 <= k <= N` for binomial counts; declare count outcomes and trials with `<lower=0>`",
                ));
            }
            check_const_binomial_bounds(&name, &x_int, &n)?;
            let needs_log_p = x_range.hi > 0.0;
            // When `p` is fixed/data (non-param) under `Need::EveryDraw` and `n` can be 0
            // at runtime (e.g. `binomial_lpmf(0 | n, 1.0)` with `n = 0`), only require
            // `p < 1` statically if `n > k` is guaranteed; otherwise runtime `select(n == 0, 0.0, p)`
            // handles `n == 0` cleanly and faults on `log1p(-1.0)` if `n > 0`.
            let needs_log1m_p = if !p.depends_on_param() && need == Need::EveryDraw {
                n_range.lo > x_range.hi
            } else {
                !(x_const.is_some() && x_const == n_const)
            };
            check_prob(&p, needs_log_p, needs_log1m_p)?;
            check_const_binomial_prob_pairs(&name, &x_int, &n, &p)?;
            if unnormalized && !p.depends_on_param() {
                return Ok(Expr::real(0.0));
            }
            let n_int = n.clone();
            let mut n_real = n;
            n_real.ty.scalar = Scalar::Real;
            if x_const == Some(0) && n_const == Some(0) {
                Expr::real(0.0)
            } else if x_const == Some(0) {
                // Guard `log1p(-p)` when runtime `n == 0` so `binomial_lpmf(0 | 0, 1.0) == 0.0`
                // with exact zero gradient instead of `0 * log(0) = NaN`.
                let n_is_zero = Expr::bin(BinOp::Eq, n_int, Expr::int(0))?;
                let safe_q = Expr::map("select", vec![n_is_zero, Expr::real(0.0), p])?;
                Expr::bin(BinOp::Mul, n_real, Expr::map1("log1p", Expr::neg(safe_q)))?
            } else if x_const.is_some() && x_const == n_const {
                Expr::bin(BinOp::Mul, n_real, Expr::map1("log", p))?
            } else {
                // Guard both `log(p)` (when `k == 0`) and `log1p(-p)` (when `k == n`)
                // so boundary data (`k = 0, p = 0` or `k = n, p = 1`) never triggers `0 * log(0)`.
                let is_zero = Expr::bin(BinOp::Eq, x_int.clone(), Expr::int(0))?;
                let is_full = Expr::bin(BinOp::Eq, x_int, n_int)?;
                let safe_p = Expr::map("select", vec![is_zero, Expr::real(1.0), p.clone()])?;
                let safe_q = Expr::map("select", vec![is_full, Expr::real(0.0), p])?;
                let n_minus_k = Expr::bin(BinOp::Sub, n_real.clone(), x_real.clone())?;
                let t1 = Expr::bin(BinOp::Mul, x_real.clone(), Expr::map1("log", safe_p))?;
                let t2 = Expr::bin(
                    BinOp::Mul,
                    n_minus_k.clone(),
                    Expr::map1("log1p", Expr::neg(safe_q)),
                )?;
                let core = Expr::bin(BinOp::Add, t1, t2)?;
                if unnormalized {
                    core
                } else {
                    let lc = binomial_lchoose(n_real, x_real, n_minus_k)?;
                    Expr::bin(BinOp::Add, lc, core)?
                }
            }
        }
        "binomial_logit" => {
            let [n, alpha] = take(&name, args)?;
            if n.ty.scalar != Scalar::Int {
                return refuse(
                    format!("{name} with non-integer trials"),
                    "binomial trial counts `N` must be `int` or `array[] int`",
                );
            }
            let n_const = n.const_int();
            let n_range = n.range();
            if !x_range.is_nonnegative() || !n_range.is_nonnegative() || x_range.lo > n_range.hi {
                return Err(invalid_domain(
                    "Stan requires `0 <= k <= N` for binomial counts; declare count outcomes and trials with `<lower=0>`",
                ));
            }
            check_const_binomial_bounds(&name, &x_int, &n)?;
            if unnormalized && !alpha.depends_on_param() {
                return Ok(Expr::real(0.0));
            }
            let mut n_real = n;
            n_real.ty.scalar = Scalar::Real;
            if x_const == Some(0) && n_const == Some(0) {
                Expr::real(0.0)
            } else if x_const == Some(0) {
                Expr::bin(
                    BinOp::Mul,
                    n_real,
                    Expr::neg(Expr::map1("log1p_exp", alpha)),
                )?
            } else if x_const.is_some() && x_const == n_const {
                Expr::bin(
                    BinOp::Mul,
                    n_real,
                    Expr::neg(Expr::map1("log1p_exp", Expr::neg(alpha))),
                )?
            } else {
                let n_minus_k = Expr::bin(BinOp::Sub, n_real.clone(), x_real.clone())?;
                let t1 = Expr::bin(
                    BinOp::Mul,
                    x_real.clone(),
                    Expr::neg(Expr::map1("log1p_exp", Expr::neg(alpha.clone()))),
                )?;
                let t2 = Expr::bin(
                    BinOp::Mul,
                    n_minus_k.clone(),
                    Expr::neg(Expr::map1("log1p_exp", alpha)),
                )?;
                let core = Expr::bin(BinOp::Add, t1, t2)?;
                if unnormalized {
                    core
                } else {
                    let lc = binomial_lchoose(n_real, x_real, n_minus_k)?;
                    Expr::bin(BinOp::Add, lc, core)?
                }
            }
        }
        "neg_binomial_2" => {
            let [mu, phi] = take(&name, args)?;
            if !x_range.is_nonnegative() {
                return Err(invalid_domain(
                    "Stan rejects negative `neg_binomial_2` counts; declare count outcomes with `<lower=0>`",
                ));
            }
            if !valid_nonneg(&mu) || !valid_pos(&phi) {
                return Err(invalid_domain(
                    "Stan rejects negative `mu` or non-positive `phi` in `neg_binomial_2`; declare them with `<lower=0>`",
                ));
            }
            let needs_pos_mu = x_range.hi > 0.0;
            if needs_pos_mu && !valid_pos(&mu) {
                return Err(invalid_domain(
                    "Stan rejects non-positive `mu` in `neg_binomial_2` where count > 0; declare it with `<lower=0>`",
                ));
            }
            check_const_zero_log_pairs(&name, &x_int, &mu, |k, m| k > 0 && m <= 0.0)?;
            // Exact Stan Math `neg_binomial_2_lpmf.hpp` `include_summand` rules:
            //   inc_mu  = include_summand<propto, T_location>
            //   inc_phi = include_summand<propto, T_precision>
            //   - `binomial_coefficient_log(k + phi - 1, k)` is included iff `inc_phi`.
            //   - `phi * log(phi) - phi * log(mu + phi) = -phi * log1p(mu / phi)` is retained
            //     whenever either `inc_mu` or `inc_phi` holds (matching Stan Math 1-for-1 and
            //     staying cancellation-free at large `phi`).
            let inc_mu = !unnormalized || mu.depends_on_param();
            let inc_phi = !unnormalized || phi.depends_on_param();
            if !inc_mu && !inc_phi {
                return Ok(Expr::real(0.0));
            }
            // Cancellation-free `phi * (log(phi) - log(mu + phi)) = -phi * log1p(mu / phi)`.
            let neg_phi_log1p = Expr::neg(Expr::bin(
                BinOp::Mul,
                phi.clone(),
                Expr::map1("log1p", Expr::bin(BinOp::Div, mu.clone(), phi.clone())?),
            )?);
            if x_const == Some(0) {
                neg_phi_log1p
            } else {
                let is_zero = Expr::bin(BinOp::Eq, x_int, Expr::int(0))?;
                let safe_mu = Expr::map("select", vec![is_zero, Expr::real(1.0), mu.clone()])?;
                match (inc_mu, inc_phi) {
                    (true, true) => {
                        let binom = nb2_binom_coeff(&x_real, &phi)?;
                        // Cancellation-free: `-k * log1p(phi / mu) - phi * log1p(mu / phi)`.
                        let t1 = Expr::neg(Expr::bin(
                            BinOp::Mul,
                            x_real,
                            Expr::map1("log1p", Expr::bin(BinOp::Div, phi, safe_mu)?),
                        )?);
                        Expr::bin(BinOp::Add, Expr::bin(BinOp::Add, binom, t1)?, neg_phi_log1p)?
                    }
                    (false, true) => {
                        // Stan drops `k * log(mu)`, retains `binom + phi * log(phi) - (k + phi) * log(mu + phi)`
                        // = `binom - phi * log1p(mu / phi) - k * log(mu + phi)`.
                        let binom = nb2_binom_coeff(&x_real, &phi)?;
                        let t_k = Expr::neg(Expr::bin(
                            BinOp::Mul,
                            x_real,
                            Expr::map1("log", Expr::bin(BinOp::Add, mu, phi)?),
                        )?);
                        Expr::bin(
                            BinOp::Add,
                            Expr::bin(BinOp::Add, binom, neg_phi_log1p)?,
                            t_k,
                        )?
                    }
                    (true, false) => {
                        // Stan drops `binom`, retains `k * log(mu) + phi * log(phi) - (k + phi) * log(mu + phi)`
                        // = `-k * log1p(phi / mu) - phi * log1p(mu / phi)`.
                        let t1 = Expr::neg(Expr::bin(
                            BinOp::Mul,
                            x_real,
                            Expr::map1("log1p", Expr::bin(BinOp::Div, phi, safe_mu)?),
                        )?);
                        Expr::bin(BinOp::Add, t1, neg_phi_log1p)?
                    }
                    (false, false) => unreachable!("handled above"),
                }
            }
        }
        "neg_binomial_2_log" => {
            let [eta, phi] = take(&name, args)?;
            if !x_range.is_nonnegative() {
                return Err(invalid_domain(
                    "Stan rejects negative `neg_binomial_2_log` counts; declare count outcomes with `<lower=0>`",
                ));
            }
            if !valid_pos(&phi) {
                return Err(invalid_domain(
                    "Stan rejects non-positive `phi` in `neg_binomial_2_log`; declare it with `<lower=0>`",
                ));
            }
            // Exact Stan Math `neg_binomial_2_log_lpmf.hpp` `include_summand` rules:
            //   - `binomial_coefficient_log(k + phi - 1, k)` is included iff `inc_phi`.
            //   - `-phi * log1p_exp(eta - log(phi))` is retained whenever `inc_eta || inc_phi`.
            let inc_eta = !unnormalized || eta.depends_on_param();
            let inc_phi = !unnormalized || phi.depends_on_param();
            if !inc_eta && !inc_phi {
                return Ok(Expr::real(0.0));
            }
            let log_phi = Expr::map1("log", phi.clone());
            // Cancellation-free: `phi * (log(phi) - log_add_exp(eta, log(phi))) = -phi * log1p_exp(eta - log(phi))`.
            let neg_phi_sp = Expr::neg(Expr::bin(
                BinOp::Mul,
                phi.clone(),
                Expr::map1(
                    "log1p_exp",
                    Expr::bin(BinOp::Sub, eta.clone(), log_phi.clone())?,
                ),
            )?);
            if x_const == Some(0) {
                neg_phi_sp
            } else {
                match (inc_eta, inc_phi) {
                    (true, true) => {
                        let binom = nb2_binom_coeff(&x_real, &phi)?;
                        // Cancellation-free: `-k * log1p_exp(log(phi) - eta) - phi * log1p_exp(eta - log(phi))`.
                        let t1 = Expr::neg(Expr::bin(
                            BinOp::Mul,
                            x_real,
                            Expr::map1("log1p_exp", Expr::bin(BinOp::Sub, log_phi, eta)?),
                        )?);
                        Expr::bin(BinOp::Add, Expr::bin(BinOp::Add, binom, t1)?, neg_phi_sp)?
                    }
                    (false, true) => {
                        // Stan drops `k * eta`, retains `binom + phi * log(phi) - (k + phi) * log_add_exp(eta, log(phi))`
                        // = `binom - phi * log1p_exp(eta - log(phi)) - k * log_add_exp(eta, log(phi))`.
                        let binom = nb2_binom_coeff(&x_real, &phi)?;
                        let lse = Expr::map("log_add_exp", vec![eta, log_phi])?;
                        let t_k = Expr::neg(Expr::bin(BinOp::Mul, x_real, lse)?);
                        Expr::bin(BinOp::Add, Expr::bin(BinOp::Add, binom, neg_phi_sp)?, t_k)?
                    }
                    (true, false) => {
                        // Stan drops `binom`, retains `k * eta + phi * log(phi) - (k + phi) * log_add_exp(eta, log(phi))`
                        // = `-k * log1p_exp(log(phi) - eta) - phi * log1p_exp(eta - log(phi))`.
                        let t1 = Expr::neg(Expr::bin(
                            BinOp::Mul,
                            x_real,
                            Expr::map1("log1p_exp", Expr::bin(BinOp::Sub, log_phi, eta)?),
                        )?);
                        Expr::bin(BinOp::Add, t1, neg_phi_sp)?
                    }
                    (false, false) => unreachable!("handled above"),
                }
            }
        }
        "beta_binomial" => {
            let [n_arg, alpha, beta] = take(&name, args)?;
            if n_arg.ty.scalar != Scalar::Int {
                return Err(invalid_domain(
                    "Stan requires integer trial counts `N` in `beta_binomial`",
                ));
            }
            let proven = x_range.is_nonnegative()
                && n_arg.range().is_nonnegative()
                && x_range.hi <= n_arg.range().lo;
            if !in_gq && (!x_range.is_nonnegative() || !n_arg.range().is_nonnegative()) {
                return Err(invalid_domain(
                    "Stan rejects negative counts in `beta_binomial`; declare them with `<lower=0>`",
                ));
            }
            if !valid_pos(&alpha) || !valid_pos(&beta) {
                return Err(invalid_domain(
                    "Stan rejects non-positive `alpha` or `beta` in `beta_binomial`; declare them with `<lower=0>`",
                ));
            }
            let n_int = n_arg.clone();
            let mut n_real = n_arg;
            n_real.ty.scalar = Scalar::Real;
            let n_minus_k = Expr::bin(BinOp::Sub, n_real.clone(), x_real.clone())?;
            let ab = Expr::bin(BinOp::Add, alpha.clone(), beta.clone())?;
            let lg_k_a = Expr::map1(
                "lgamma",
                Expr::bin(BinOp::Add, x_real.clone(), alpha.clone())?,
            );
            let lg_nk_b = Expr::map1(
                "lgamma",
                Expr::bin(BinOp::Add, n_minus_k.clone(), beta.clone())?,
            );
            let lg_n_ab = Expr::map1("lgamma", Expr::bin(BinOp::Add, n_real.clone(), ab.clone())?);
            let lg_sum = Expr::map1("lgamma", ab);
            let lg_alpha = Expr::map1("lgamma", alpha);
            let lg_beta = Expr::map1("lgamma", beta);
            let core = Expr::bin(
                BinOp::Sub,
                Expr::bin(
                    BinOp::Sub,
                    Expr::bin(
                        BinOp::Add,
                        Expr::bin(BinOp::Sub, Expr::bin(BinOp::Add, lg_k_a, lg_nk_b)?, lg_n_ab)?,
                        lg_sum,
                    )?,
                    lg_alpha,
                )?,
                lg_beta,
            )?;
            let density = if unnormalized {
                core
            } else {
                let lc = binomial_lchoose(n_real, x_real, n_minus_k)?;
                Expr::bin(BinOp::Add, lc, core)?
            };
            if !in_gq || proven {
                density
            } else if density.ty.is_scalar() {
                let nonneg = Expr::bin(
                    BinOp::And,
                    Expr::bin(BinOp::Ge, n_int.clone(), Expr::int(0))?,
                    Expr::bin(BinOp::Ge, x_int.clone(), Expr::int(0))?,
                )?;
                let in_bounds = Expr::bin(BinOp::And, nonneg, Expr::bin(BinOp::Le, x_int, n_int)?)?;
                guard_gq_support(in_bounds, density)?
            } else {
                return Err(invalid_domain(
                    "unproven vectorized `beta_binomial` bounds; write an explicit loop or declare `<lower=0>` bounds",
                ));
            }
        }
        _ => {
            return refuse(
                format!("{name} inside an expression"),
                "a discrete density is supported as its own `target +=` term, or as a supported `_lpmf` / `_lupmf` expression",
            );
        }
    };

    if !x_slices.is_empty() {
        let mut sliced = elem_lp;
        for slice in x_slices.into_iter().rev() {
            let ty = sliced.ty.clone();
            sliced = Expr::new(
                Node::Slice {
                    base: Box::new(sliced),
                    axis: slice.axis,
                    lo: slice.lo.map(Box::new),
                    hi: slice.hi.map(Box::new),
                    lo_form: slice.lo_form,
                    hi_form: slice.hi_form,
                },
                ty,
            );
        }
        return reduce_masked_slice("sum", sliced);
    }

    if elem_lp.ty.is_scalar() {
        Ok(elem_lp)
    } else {
        Ok(Expr::reduce("sum", elem_lp))
    }
}

/// Cancellation-free `binomial_coefficient_log(k + phi - 1, k) = lgamma(k + phi) - lgamma(phi) - lgamma(k + 1)`.
///
/// At large `phi` (e.g. `phi = 1e16`), `k + phi == phi` in f64 so naive `lgamma(k + phi) - lgamma(phi)`
/// collapses to `0.0` instead of `k * log(phi)`. When `phi > 1e6 * (k + 1)`, the exact rising-factorial
/// expansion `k * log(phi) + k*(k - 1)/(2*phi) - k*(k - 1)*(2*k - 1)/(12*phi^2)` has remainder
/// `< (k/12) * (k/phi)^3 < 1e-19 * k` (below f64 precision) and exact derivative wrt `phi`.
fn nb2_binom_coeff(k: &Expr, phi: &Expr) -> Res<Expr> {
    let needs_safe_phi = !(phi.range().is_positive() || (k.ty.is_scalar() && phi.ty.is_scalar()));
    let (phi_exact, phi_asymp) = if needs_safe_phi {
        // Keep true positive `phi` down to `1e-300` in the exact `lgamma` branch (so tiny valid
        // `phi = 1e-150` is preserved verbatim), while clamping the asymptotic branch (only active
        // for `phi > 1e6 * (k + 1)`) at `1.0` so `square(phi_asymp)` never underflows in `range.rs`.
        let tiny = Expr::real(1e-300);
        let gt_tiny = Expr::bin(BinOp::Gt, phi.clone(), tiny.clone())?;
        let exact_p = Expr::map("select", vec![gt_tiny, phi.clone(), tiny])?;
        let one = Expr::real(1.0);
        let gt_one = Expr::bin(BinOp::Gt, phi.clone(), one.clone())?;
        let asymp_p = Expr::map("select", vec![gt_one, phi.clone(), one])?;
        (exact_p, asymp_p)
    } else {
        (phi.clone(), phi.clone())
    };

    let g_k_phi = Expr::map1(
        "lgamma",
        Expr::bin(BinOp::Add, k.clone(), phi_exact.clone())?,
    );
    let g_k1 = Expr::map1("lgamma", Expr::bin(BinOp::Add, k.clone(), Expr::int(1))?);
    let g_phi = Expr::map1("lgamma", phi_exact);
    let exact_rising = Expr::bin(BinOp::Sub, g_k_phi, g_phi)?;

    let k_minus_1 = Expr::bin(BinOp::Sub, k.clone(), Expr::real(1.0))?;
    let k_km1 = Expr::bin(BinOp::Mul, k.clone(), k_minus_1)?;
    let two_k_m1 = Expr::bin(
        BinOp::Sub,
        Expr::bin(BinOp::Mul, Expr::real(2.0), k.clone())?,
        Expr::real(1.0),
    )?;
    let term0 = Expr::bin(BinOp::Mul, k.clone(), Expr::map1("log", phi_asymp.clone()))?;
    let term1 = Expr::bin(
        BinOp::Div,
        k_km1.clone(),
        Expr::bin(BinOp::Mul, Expr::real(2.0), phi_asymp.clone())?,
    )?;
    let term2 = Expr::bin(
        BinOp::Div,
        Expr::bin(BinOp::Mul, k_km1, two_k_m1)?,
        Expr::bin(
            BinOp::Mul,
            Expr::real(12.0),
            Expr::map1("square", phi_asymp),
        )?,
    )?;
    let asymp_rising = Expr::bin(BinOp::Sub, Expr::bin(BinOp::Add, term0, term1)?, term2)?;

    let thresh = Expr::bin(
        BinOp::Mul,
        Expr::real(1e6),
        Expr::bin(BinOp::Add, k.clone(), Expr::real(1.0))?,
    )?;
    let use_asymp = Expr::bin(BinOp::Gt, phi.clone(), thresh)?;
    let rising = Expr::map("select", vec![use_asymp, asymp_rising, exact_rising])?;
    let binom = Expr::bin(BinOp::Sub, rising, g_k1)?;
    if needs_safe_phi {
        // Preserve runtime `phi > 0` domain fault outside the vector `select`.
        let phi_guard = Expr::bin(BinOp::Mul, Expr::real(0.0), Expr::map1("log", phi.clone()))?;
        Expr::bin(BinOp::Add, binom, phi_guard)
    } else {
        Ok(binom)
    }
}

fn const_int_elems(e: &Expr) -> Option<Vec<i32>> {
    if let Some(v) = e.const_int() {
        return Some(vec![v]);
    }
    if let Node::VecLit(elems) = &e.node {
        return elems.iter().map(Expr::const_int).collect();
    }
    None
}

fn const_real_elems(e: &Expr) -> Option<Vec<f64>> {
    if let Some(v) = e.literal() {
        return Some(vec![v]);
    }
    if let Node::VecLit(elems) = &e.node {
        return elems.iter().map(Expr::literal).collect();
    }
    None
}

fn check_const_zero_log_pairs(
    name: &str,
    k_expr: &Expr,
    p_expr: &Expr,
    bad: impl Fn(i32, f64) -> bool,
) -> Res<()> {
    let (Some(ks), Some(ps)) = (const_int_elems(k_expr), const_real_elems(p_expr)) else {
        return Ok(());
    };
    let len = ks.len().max(ps.len());
    if (ks.len() != 1 && ks.len() != len) || (ps.len() != 1 && ps.len() != len) {
        return Ok(());
    }
    for i in 0..len {
        let k = ks[if ks.len() == 1 { 0 } else { i }];
        let p = ps[if ps.len() == 1 { 0 } else { i }];
        if bad(k, p) {
            return refuse(
                format!("{name} with an out-of-support boundary pair"),
                "this outcome/parameter combination evaluates to `LOG_ZERO` (`-inf`) in Stan, which `.num` cannot represent",
            );
        }
    }
    Ok(())
}

fn check_const_binomial_bounds(name: &str, k_expr: &Expr, n_expr: &Expr) -> Res<()> {
    let (Some(ks), Some(ns)) = (const_int_elems(k_expr), const_int_elems(n_expr)) else {
        return Ok(());
    };
    let len = ks.len().max(ns.len());
    if (ks.len() != 1 && ks.len() != len) || (ns.len() != 1 && ns.len() != len) {
        return Ok(());
    }
    for i in 0..len {
        let k = ks[if ks.len() == 1 { 0 } else { i }];
        let n = ns[if ns.len() == 1 { 0 } else { i }];
        if k < 0 || n < 0 || k > n {
            return refuse(
                format!("{name} with out-of-support counts (`k > N` or negative)"),
                "Stan requires `0 <= k <= N` for every binomial element",
            );
        }
    }
    Ok(())
}

fn check_const_binomial_prob_pairs(
    name: &str,
    k_expr: &Expr,
    n_expr: &Expr,
    p_expr: &Expr,
) -> Res<()> {
    let (Some(ks), Some(ns), Some(ps)) = (
        const_int_elems(k_expr),
        const_int_elems(n_expr),
        const_real_elems(p_expr),
    ) else {
        return Ok(());
    };
    let len = ks.len().max(ns.len()).max(ps.len());
    if (ks.len() != 1 && ks.len() != len)
        || (ns.len() != 1 && ns.len() != len)
        || (ps.len() != 1 && ps.len() != len)
    {
        return Ok(());
    }
    for i in 0..len {
        let k = ks[if ks.len() == 1 { 0 } else { i }];
        let n = ns[if ns.len() == 1 { 0 } else { i }];
        let p = ps[if ps.len() == 1 { 0 } else { i }];
        if (k > 0 && p <= 0.0) || (k < n && p >= 1.0) {
            return refuse(
                format!("{name} with an out-of-support boundary pair"),
                "this binomial count/probability combination evaluates to `LOG_ZERO` (`-inf`) in Stan",
            );
        }
    }
    Ok(())
}

fn binomial_lchoose(n: Expr, k: Expr, n_minus_k: Expr) -> Res<Expr> {
    let lg_total = Expr::map1("lgamma", Expr::bin(BinOp::Add, n, Expr::int(1))?);
    let lg_succ = Expr::map1("lgamma", Expr::bin(BinOp::Add, k, Expr::int(1))?);
    let lg_fail = Expr::map1("lgamma", Expr::bin(BinOp::Add, n_minus_k, Expr::int(1))?);
    Expr::bin(
        BinOp::Sub,
        Expr::bin(BinOp::Sub, lg_total, lg_succ)?,
        lg_fail,
    )
}

/// Structural simplex provenance: only accepts vectors declared as `simplex[K]`
/// (including `array[...] simplex[K]` indexed down to the simplex vector),
/// `softmax(...)` outputs, or explicit constant vector literals with nonnegative
/// entries summing to `1`. Never trusts elementwise `Range::SIMPLEX` (which
/// `rep_vector(theta[1], 3)` would inherit despite summing to `3 * theta[1] != 1`).
fn is_valid_simplex(theta: &Expr) -> bool {
    if let Node::Local { def, .. } = &theta.node {
        return is_valid_simplex(def);
    }
    if theta.ty.simplex && theta.ty.array.is_empty() && matches!(theta.ty.shape, Shape::Vector(_)) {
        return true;
    }
    if let Node::VecLit(elems) = &theta.node
        && elems.iter().all(|e| e.literal().is_some())
    {
        let vals: Vec<f64> = elems.iter().filter_map(Expr::literal).collect();
        let sum: f64 = vals.iter().sum();
        return !vals.is_empty()
            && vals
                .iter()
                .all(|&v| v.is_finite() && (0.0..=1.0).contains(&v))
            && (sum - 1.0).abs() <= 1e-6;
    }
    false
}

fn categorical_lpmf(
    name: &str,
    logit: bool,
    x: Expr,
    param: Expr,
    _need: Need,
    unnormalized: bool,
    dims: &DimTable,
) -> Res<Expr> {
    if param.ty.dims().len() != 1 {
        return refuse(
            format!("{name} with non-vector parameter"),
            "categorical parameter must be a 1D vector",
        );
    }
    if x.ty.rank() > 1 {
        return refuse(
            format!("{name} inside an expression"),
            "only scalar or 1D array outcomes are supported for categorical `_lpmf` / `_lupmf`",
        );
    }
    let (x, x_slices) = x.unwrap_slices();
    if x.any(&|n| matches!(n, Node::Slice { .. }))
        || param.any(&|n| matches!(n, Node::Slice { .. }))
    {
        return refuse(
            format!("{name} of a nested or parameter slice"),
            "write an explicit loop over the sliced outcomes",
        );
    }
    let k_dim = &param.ty.dims()[0];
    let k_static = dims.static_size(k_dim);
    if let Some(ks) = const_int_elems(&x) {
        for k in ks {
            if k < 1 || k_static.is_some_and(|km| usize::try_from(k).is_ok_and(|u| u > km)) {
                return refuse(
                    format!("{name} with an out-of-support category"),
                    "Stan categorical outcomes are 1-based integers in `1..K`",
                );
            }
            if !logit
                && let Some(ps) = const_real_elems(&param)
                && let Ok(idx) = usize::try_from(k - 1)
                && ps.get(idx).is_some_and(|&pv| pv <= 0.0)
            {
                return refuse(
                    format!("{name} selecting a zero-probability category"),
                    "selecting a zero-probability category evaluates to `LOG_ZERO` (`-inf`) in Stan",
                );
            }
        }
    } else if x.range().hi < 1.0 {
        return refuse(
            format!("{name} with an out-of-support category"),
            "Stan categorical outcomes are 1-based integers in `1..K`",
        );
    }
    if !logit && !is_valid_simplex(&param) {
        return refuse(
            format!("{name} with a parameter that may not be a simplex"),
            "Stan requires a simplex probability vector; declare it as `simplex[K]`, use `softmax(...)`, or use `categorical_logit_lpmf`",
        );
    }
    if unnormalized && !param.depends_on_param() {
        return Ok(Expr::real(0.0));
    }
    let elem_lp = if logit {
        let lse = Expr::reduce("log_sum_exp", param.clone());
        let picked = param.at(0, x)?;
        Expr::bin(BinOp::Sub, picked, lse)?
    } else {
        let picked = param.at(0, x)?;
        Expr::map1("log", picked)
    };
    if !x_slices.is_empty() {
        let mut sliced = elem_lp;
        for slice in x_slices.into_iter().rev() {
            let ty = sliced.ty.clone();
            sliced = Expr::new(
                Node::Slice {
                    base: Box::new(sliced),
                    axis: slice.axis,
                    lo: slice.lo.map(Box::new),
                    hi: slice.hi.map(Box::new),
                    lo_form: slice.lo_form,
                    hi_form: slice.hi_form,
                },
                ty,
            );
        }
        return reduce_masked_slice("sum", sliced);
    }
    if elem_lp.ty.is_scalar() {
        Ok(elem_lp)
    } else {
        Ok(Expr::reduce("sum", elem_lp))
    }
}

fn multinomial_lpmf(
    name: &str,
    logit: bool,
    x: Expr,
    param: Expr,
    _need: Need,
    unnormalized: bool,
    in_gq: bool,
) -> Res<Expr> {
    if x.ty.dims().len() != 1 || x.ty.dims() != param.ty.dims() {
        return refuse(
            format!("{name} with mismatched dimensions"),
            "multinomial outcomes and probabilities must be 1D vectors of the same size",
        );
    }
    let nonneg_proven = x.range().is_nonnegative();
    if !nonneg_proven && !in_gq {
        return refuse(
            format!("{name} with possibly negative counts"),
            "Stan rejects negative multinomial counts; declare them with `<lower=0>`",
        );
    }
    if !logit && !is_valid_simplex(&param) {
        return refuse(
            format!("{name} with a parameter that may not be a simplex"),
            "Stan requires a simplex probability vector; declare it as `simplex[K]`, use `softmax(...)`, or use `multinomial_logit_lpmf`",
        );
    }
    if !logit {
        check_const_zero_log_pairs(name, &x, &param, |k, p| k > 0 && p <= 0.0)?;
    }
    if unnormalized && !param.depends_on_param() {
        return Ok(Expr::real(0.0));
    }
    let x_int = x.clone();
    let mut x_real = x;
    x_real.ty.scalar = Scalar::Real;
    let log_probs = if logit {
        let lse = Expr::reduce("log_sum_exp", param.clone());
        Expr::bin(BinOp::Sub, param, lse)?
    } else {
        // Guard `log(theta)` with `select(y == 0, 1.0, theta)` so zero-count categories
        // with `theta[k] == 0` evaluate `0 * log(1.0) = 0.0` without `0 * log(0)` NaNs!
        let is_zero = Expr::bin(BinOp::Eq, x_int.clone(), Expr::int(0))?;
        let safe_theta = Expr::map("select", vec![is_zero, Expr::real(1.0), param])?;
        Expr::map1("log", safe_theta)
    };
    let core = Expr::reduce("sum", Expr::bin(BinOp::Mul, x_real.clone(), log_probs)?);
    let density = if unnormalized {
        core
    } else {
        let total = Expr::reduce("sum", x_real.clone());
        let lg_total = Expr::map1("lgamma", Expr::bin(BinOp::Add, total, Expr::int(1))?);
        let lg_each = Expr::reduce(
            "sum",
            Expr::map1("lgamma", Expr::bin(BinOp::Add, x_real, Expr::int(1))?),
        );
        let norm = Expr::bin(BinOp::Sub, lg_total, lg_each)?;
        Expr::bin(BinOp::Add, norm, core)?
    };
    if nonneg_proven {
        Ok(density)
    } else {
        guard_gq_support(
            Expr::bin(BinOp::Ge, Expr::reduce("min", x_int), Expr::int(0))?,
            density,
        )
    }
}

fn dirichlet_lpdf(name: &str, x: Expr, alpha: Expr, need: Need, in_gq: bool) -> Res<Expr> {
    if x.ty.dims().len() != 1 || x.ty.dims() != alpha.ty.dims() {
        return refuse(
            format!("{name} with mismatched dimensions"),
            "dirichlet outcome and concentration must be 1D vectors of the same size",
        );
    }
    let simplex_proven = is_valid_simplex(&x);
    if !simplex_proven && !in_gq {
        return refuse(
            format!("{name} with an outcome that may not be a simplex"),
            "Stan requires a simplex outcome in `dirichlet_lpdf`; declare it as `simplex[K]`",
        );
    }
    if !alpha.is_valid_scale(need) {
        return refuse(
            format!("{name} with a possibly non-positive concentration"),
            "Stan rejects non-positive `alpha` in `dirichlet_lpdf`; declare it with `<lower=0>`",
        );
    }
    let norm = Expr::bin(
        BinOp::Sub,
        Expr::map1("lgamma", Expr::reduce("sum", alpha.clone())),
        Expr::reduce("sum", Expr::map1("lgamma", alpha.clone())),
    )?;
    let core = Expr::reduce(
        "sum",
        Expr::bin(
            BinOp::Mul,
            Expr::bin(BinOp::Sub, alpha, Expr::int(1))?,
            Expr::map1("log", x.clone()),
        )?,
    );
    let density = Expr::bin(BinOp::Add, norm, core)?;
    if simplex_proven {
        Ok(density)
    } else {
        let pos = Expr::bin(BinOp::Gt, Expr::reduce("min", x.clone()), Expr::real(0.0))?;
        let unit_sum = Expr::bin(
            BinOp::Le,
            Expr::map1(
                "abs",
                Expr::bin(BinOp::Sub, Expr::reduce("sum", x), Expr::real(1.0))?,
            ),
            Expr::real(1e-6),
        )?;
        guard_gq_support(Expr::bin(BinOp::And, pos, unit_sum)?, density)
    }
}

fn dirichlet_multinomial_lpmf(
    name: &str,
    x: Expr,
    alpha: Expr,
    need: Need,
    unnormalized: bool,
    in_gq: bool,
) -> Res<Expr> {
    if x.ty.dims().len() != 1 || x.ty.dims() != alpha.ty.dims() {
        return refuse(
            format!("{name} with mismatched dimensions"),
            "dirichlet_multinomial counts and concentrations must be 1D vectors of the same size",
        );
    }
    let nonneg_proven = x.range().is_nonnegative();
    if !nonneg_proven && !in_gq {
        return refuse(
            format!("{name} with possibly negative counts"),
            "Stan rejects negative counts in `dirichlet_multinomial`; declare them with `<lower=0>`",
        );
    }
    if !alpha.is_valid_scale(need) {
        return refuse(
            format!("{name} with a possibly non-positive concentration"),
            "Stan rejects non-positive `alpha` in `dirichlet_multinomial`; declare it with `<lower=0>`",
        );
    }
    let x_int = x.clone();
    let mut x_real = x;
    x_real.ty.scalar = Scalar::Real;
    let total_n = Expr::reduce("sum", x_real.clone());
    let total_a = Expr::reduce("sum", alpha.clone());
    let term_a = Expr::reduce(
        "sum",
        Expr::bin(
            BinOp::Sub,
            Expr::map1(
                "lgamma",
                Expr::bin(BinOp::Add, x_real.clone(), alpha.clone())?,
            ),
            Expr::map1("lgamma", alpha),
        )?,
    );
    let term_norm_a = Expr::bin(
        BinOp::Sub,
        Expr::map1("lgamma", total_a.clone()),
        Expr::map1("lgamma", Expr::bin(BinOp::Add, total_n.clone(), total_a)?),
    )?;
    let core = Expr::bin(BinOp::Add, term_a, term_norm_a)?;
    let density = if unnormalized {
        core
    } else {
        let lg_n = Expr::map1("lgamma", Expr::bin(BinOp::Add, total_n, Expr::int(1))?);
        let lg_each = Expr::reduce(
            "sum",
            Expr::map1("lgamma", Expr::bin(BinOp::Add, x_real, Expr::int(1))?),
        );
        let multinom_coeff = Expr::bin(BinOp::Sub, lg_n, lg_each)?;
        Expr::bin(BinOp::Add, multinom_coeff, core)?
    };
    if nonneg_proven {
        Ok(density)
    } else {
        guard_gq_support(
            Expr::bin(BinOp::Ge, Expr::reduce("min", x_int), Expr::int(0))?,
            density,
        )
    }
}

/// Guards a `generated quantities` density expression with an exact runtime support predicate.
///
/// When `in_support` holds, `.num`'s short-circuiting `select` evaluates only `density`; when
/// `in_support` is false, it takes `log_diff_exp(0.0, 0.0)` (`-inf` / `FaultKind::Infinity`)
/// instead of silently emitting a bogus finite value outside the distribution's support.
fn guard_gq_support(in_support: Expr, density: Expr) -> Res<Expr> {
    let neg_inf = Expr::map("log_diff_exp", vec![Expr::real(0.0), Expr::real(0.0)])?;
    Expr::map("select", vec![in_support, density, neg_inf])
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
    Ok(Expr::new(
        Node::Call("mv_student_t_chol_lpdf", vec![x, nu, mu, factor]),
        Ty::scalar(Scalar::Real),
    ))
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

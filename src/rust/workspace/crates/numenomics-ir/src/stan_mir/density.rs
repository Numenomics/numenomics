//! What only a density lift ([`lift_density`](super::lift_density)) lowers: operations and
//! parameter transforms whose results are numbers to compute, not structure to analyse.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::Arc;

use crate::array_map::{ArrayMap, CmpOp, CondBranch, ConstMatrix, packed};
use crate::compiled_density::DensityBuilder;
use crate::graph::{Expr, FactorKind, UnOp};
use crate::ode::{JacobianEntry, RhsJacobian, Rk45};
use crate::program::ProgramBuilder;

use super::{
    Element, Exec, IrError, IrResult, Kind, Scope, Sexp, Tensor, UserFnEntry, Val, bcast,
    glm_check, glm_eta, glm_shape, log_add_exp, stanlib, sum_e, transpose, unsupported,
};

/// Matrix products with fewer scalar multiplications are expanded, which batches them with
/// equal operations elsewhere.
const MIN_PRODUCT: usize = 64;
/// Up to this dimension a multivariate normal is written out as conditional normals, which
/// batches over many small observations.
const MAX_CONDITIONALS: usize = 8;
/// Up to this dimension `Curved::Simplex` is lowered inline into structural `FactorGraph`
/// expressions (exact Stan 2.37+ ILR). Larger simplexes (`K > MAX_STRUCTURAL_SIMPLEX`) fall
/// back in structural mode to a compact `SupportConstraint::Simplex` block (opaque
/// for arrays) so per-element factors never replicate an `O(K)` log-sum-exp DAG.
/// Density-only lowering (`Prepared::into_density`) stays uncapped.
pub(super) const MAX_STRUCTURAL_SIMPLEX: usize = 64;

/// Structural equality over two `Expr` slices with `Arc::ptr_eq` fast path and iterative
/// DAG memoization (`O(|DAG|)` instead of cubic/quadratic unmemoized tree comparison on
/// shared structural expressions such as `Curved::Simplex` transforms).
#[allow(clippy::float_cmp)]
fn expr_slice_same_dag(a: &[Expr], b: &[Expr]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut seen: HashSet<(*const Expr, *const Expr)> = HashSet::new();
    let mut stack: Vec<(&Expr, &Expr)> = Vec::new();
    for (ea, eb) in a.iter().zip(b) {
        match (ea, eb) {
            (Expr::Slot(x), Expr::Slot(y)) => {
                if x != y {
                    return false;
                }
            }
            (Expr::Const(x), Expr::Const(y)) => {
                if x != y {
                    return false;
                }
            }
            (Expr::Hole, Expr::Hole) => {}
            (Expr::Un(op1, x), Expr::Un(op2, y)) => {
                if op1 != op2 {
                    return false;
                }
                if !Arc::ptr_eq(x, y) {
                    stack.push((x, y));
                }
            }
            (Expr::Bin(op1, x1, y1), Expr::Bin(op2, x2, y2)) => {
                if op1 != op2 {
                    return false;
                }
                if !Arc::ptr_eq(x1, x2) {
                    stack.push((x1, x2));
                }
                if !Arc::ptr_eq(y1, y2) {
                    stack.push((y1, y2));
                }
            }
            _ => return false,
        }
    }
    while let Some((ea, eb)) = stack.pop() {
        let pair = (std::ptr::from_ref(ea), std::ptr::from_ref(eb));
        if !seen.insert(pair) {
            continue;
        }
        match (ea, eb) {
            (Expr::Slot(x), Expr::Slot(y)) if x == y => {}
            (Expr::Const(x), Expr::Const(y)) if x == y => {}
            (Expr::Hole, Expr::Hole) => {}
            (Expr::Un(op1, x), Expr::Un(op2, y)) if op1 == op2 => {
                if !Arc::ptr_eq(x, y) {
                    stack.push((x, y));
                }
            }
            (Expr::Bin(op1, x1, y1), Expr::Bin(op2, x2, y2)) if op1 == op2 => {
                if !Arc::ptr_eq(x1, x2) {
                    stack.push((x1, x2));
                }
                if !Arc::ptr_eq(y1, y2) {
                    stack.push((y1, y2));
                }
            }
            _ => return false,
        }
    }
    true
}

/// Parameter transforms that mix coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Curved {
    Ordered,
    Simplex,
    CholeskyCorr,
}

impl Curved {
    pub(super) fn of(transform: &Sexp) -> Option<Self> {
        match transform.atom()? {
            "Ordered" => Some(Self::Ordered),
            "Simplex" => Some(Self::Simplex),
            "CholeskyCorr" => Some(Self::CholeskyCorr),
            _ => None,
        }
    }

    pub(super) fn unconstrained_len(self, kind: Kind, shape: &[usize]) -> IrResult<usize> {
        match (self, kind) {
            (Self::Ordered, Kind::Vector | Kind::Array(_)) => Ok(shape.iter().product()),
            (Self::Simplex, Kind::Vector) if matches!(shape, [k] if *k > 0) => Ok(shape[0] - 1),
            (Self::Simplex, Kind::Array(Element::Vector))
                if let Some((&k, outer)) = shape.split_last()
                    && !outer.is_empty()
                    && k > 0 =>
            {
                Ok(outer.iter().product::<usize>() * (k - 1))
            }
            (Self::CholeskyCorr, Kind::Matrix) if shape[0] == shape[1] => {
                Ok(shape[0] * shape[0].saturating_sub(1) / 2)
            }
            _ => Err(unsupported(format!("{self:?} on {kind:?} {shape:?}"))),
        }
    }
}

/// Side length of a square matrix.
fn square_side(t: &Tensor, what: &str) -> IrResult<usize> {
    if t.kind == Kind::Matrix && t.shape[0] == t.shape[1] {
        Ok(t.shape[0])
    } else {
        Err(unsupported(format!(
            "{what} of a {:?} {:?}",
            t.kind, t.shape
        )))
    }
}

/// Packed lower triangle of a matrix that is symmetric by construction.
fn symmetric(t: &Tensor, what: &str) -> IrResult<(usize, Vec<Expr>)> {
    let n = square_side(t, what)?;
    let mut lower = Vec::with_capacity(packed(n, 0));
    for i in 0..n {
        for j in 0..=i {
            // Equal values are the same node, so this sees through different spellings.
            if t.data[i + n * j] != t.data[j + n * i] {
                return Err(unsupported(format!(
                    "{what} of a matrix not known to be symmetric"
                )));
            }
            lower.push(t.data[i + n * j].clone());
        }
    }
    Ok((n, lower))
}

/// The `n x n` matrix whose entry `(i, j)` is `f(i, j)`.
fn matrix(n: usize, f: impl Fn(usize, usize) -> Expr) -> Tensor {
    Tensor {
        kind: Kind::Matrix,
        shape: vec![n, n],
        data: (0..n * n).map(|k| f(k % n, k / n)).collect(),
        int: false,
    }
}

fn is_const(t: &Tensor) -> bool {
    t.data.iter().all(|e| e.as_const().is_some())
}

impl Exec {
    pub(super) fn builder(&mut self) -> IrResult<&mut DensityBuilder> {
        self.density
            .as_mut()
            .ok_or_else(|| unsupported("a value before the parameters are known"))
    }

    /// In a density lift, compute every element now and refer to the results.
    pub(super) fn settle(&mut self, mut t: Tensor) -> IrResult<Tensor> {
        if let Some(density) = &mut self.density {
            for e in &mut t.data {
                if matches!(e, Expr::Un(..) | Expr::Bin(..)) {
                    *e = density.bind(e).map_err(unsupported)?;
                }
            }
        }
        Ok(t)
    }

    fn call(&mut self, map: ArrayMap, args: &[Expr]) -> IrResult<Vec<Expr>> {
        self.builder()?.call(map, args).map_err(unsupported)
    }

    fn expression_factor(&mut self, label: String, e: Expr) -> IrResult<()> {
        self.add_factor(label, FactorKind::Expression, &[e])
    }

    /// Intern `e` into [`DensityBuilder`] during a density lift, or keep it as an
    /// `Arc`-shared [`Expr`] during a structural lift.
    fn bind_expr(&mut self, e: &Expr) -> IrResult<Expr> {
        if let Some(density) = &mut self.density {
            density.bind(e).map_err(unsupported)
        } else {
            Ok(e.clone())
        }
    }

    /// Constrained value of a [`Curved`] parameter from its unconstrained coordinates; adds
    /// the log-Jacobian to the density. These are Stan's definitions of the transforms.
    pub(super) fn constrain(&mut self, name: &str, c: Curved, raw: Tensor) -> IrResult<Tensor> {
        let mut log_jacobian = Vec::new();
        let value = match c {
            Curved::Ordered => {
                // x_0 = y_0, x_k = x_(k-1) + exp(y_k).
                let k = *raw.shape.last().unwrap_or(&1);
                let mut data = raw.data.clone();
                for i in (0..data.len()).filter(|i| i % k != 0) {
                    log_jacobian.push(raw.data[i].clone());
                    let step = raw.data[i].clone().exp();
                    data[i] = self.bind_expr(&(data[i - 1].clone() + step))?;
                }
                Tensor { data, ..raw }
            }
            Curved::Simplex => {
                // Stan reads K-1 contiguous coordinates per simplex in array order.
                // Keep independent Jacobian factors so slices retain their own scopes.
                let (&k, outer) = raw.shape.split_last().expect("validated simplex shape");
                let count = outer.iter().product::<usize>();
                let mut data = Vec::with_capacity(count * k);
                let width = k - 1;
                for i in 0..count {
                    // K=1 has an empty input slice for every array element.
                    let (phi, jac) = self.simplex(&raw.data[i * width..(i + 1) * width])?;
                    data.extend(phi);
                    let label = if outer.is_empty() {
                        format!("jacobian({name})")
                    } else {
                        format!("jacobian({name})[{}]", i + 1)
                    };
                    self.expression_factor(label, jac)?;
                }
                return Ok(Tensor { data, ..raw });
            }
            Curved::CholeskyCorr => {
                // Row i is z_i0, z_i1 s_i1, .., s_ii with z = tanh(y) and s_ij^2 the product of
                // 1 - z_ik^2 over k < j. In terms of l = ln(1 - z^2) all scales are exp(sum l / 2),
                // whose logarithms need no further evaluation.
                let n = raw.shape[0];
                let mut lower = vec![Expr::c(0.0); n * n];
                let mut y = raw.data.into_iter();
                for i in 0..n {
                    let mut half_log_scale = Expr::c(0.0);
                    for j in 0..i {
                        let two_y = Expr::c(2.0) * y.next().expect("one coordinate per entry");
                        let z = Expr::c(2.0) * two_y.clone().sigmoid() - Expr::c(1.0);
                        let half_l = Expr::c(core::f64::consts::LN_2)
                            + Expr::c(0.5) * two_y.clone()
                            - two_y.softplus();
                        let half_l = self.bind_expr(&half_l)?;
                        let entry = z * half_log_scale.clone().exp();
                        lower[i + n * j] = self.bind_expr(&entry)?;
                        // d z / d y = 1 - z^2, and entries (i, k) for k > j scale by s_{ik},
                        // so total weight on half_l_{ij} across row i is 2 + (i - 1 - j) = i - j + 1.
                        #[allow(clippy::cast_precision_loss)]
                        let jac_weight = (i - j + 1) as f64;
                        log_jacobian.push(Expr::c(jac_weight) * half_l.clone());
                        half_log_scale = self.bind_expr(&(half_log_scale + half_l))?;
                    }
                    lower[i + n * i] = self.bind_expr(&half_log_scale.exp())?;
                }
                matrix(n, |i, j| lower[i + n * j].clone())
            }
        };
        self.expression_factor(format!("jacobian({name})"), sum_e(log_jacobian))?;
        Ok(value)
    }

    /// Stan 2.37+ inverse isometric log ratio transform (used in both density and
    /// structural lifts so `ModelGraph::graph` matches BridgeStan/Stan 2.37+ exactly).
    #[allow(clippy::cast_precision_loss)]
    fn simplex(&mut self, raw: &[Expr]) -> IrResult<(Vec<Expr>, Expr)> {
        let k = raw.len() + 1;
        // Helmert basis: column i has i equal positive entries followed by
        // -i times that entry. Reverse suffix sums apply it in linear time.
        let mut logits = vec![Expr::c(0.0); k];
        let mut suffix = Expr::c(0.0);
        for i in (1..k).rev() {
            let n = i as f64;
            let w = raw[i - 1].clone() * Expr::c((n * (n + 1.0)).sqrt().recip());
            logits[i] = suffix.clone() - Expr::c(n) * w.clone();
            suffix = self.bind_expr(&(suffix + w))?;
        }
        logits[0] = suffix;
        let lse = logits.iter().cloned().reduce(log_add_exp).expect("K >= 1");
        let lse = self.bind_expr(&lse)?;
        // sum(logits) = 0. Keep the constant for exact Jacobian parity.
        let jac = Expr::c(0.5 * (k as f64).ln()) - Expr::c(k as f64) * lse.clone();
        let mut logs = Vec::with_capacity(k);
        let mut data = Vec::with_capacity(k);
        for z in logits {
            let lp = self.bind_expr(&(z - lse.clone()))?;
            data.push(self.bind_expr(&lp.clone().exp())?);
            logs.push(lp);
        }
        self.simplex_logs.push((data.clone(), logs));
        Ok((data, jac))
    }

    /// Apply a Stan library function to white-box arguments.
    #[allow(clippy::too_many_lines)]
    pub(super) fn density_function(&mut self, name: &str, v: &[Tensor]) -> IrResult<Tensor> {
        match (name, v) {
            ("Times__", [a, b]) if !a.is_scalar() && !b.is_scalar() => {
                if let Some(product) = self.large_product(a, b)? {
                    return Ok(product);
                }
            }
            ("cholesky_decompose", [a]) => {
                let (n, lower) = symmetric(a, name)?;
                if is_const(a) {
                    let mut out: Vec<f64> = lower
                        .iter()
                        .map(|e| e.as_const().unwrap_or(f64::NAN))
                        .collect();
                    if numenomics_core::simd::cholesky_packed_in_place(&mut out, n).is_err() {
                        out.fill(f64::NAN);
                    }
                    return Ok(matrix(n, |i, j| {
                        if j <= i {
                            Expr::c(out[packed(i, j)])
                        } else {
                            Expr::c(0.0)
                        }
                    }));
                }
                let l = self.call(ArrayMap::Cholesky { n }, &lower)?;
                return Ok(matrix(n, |i, j| {
                    if j <= i {
                        l[packed(i, j)].clone()
                    } else {
                        Expr::c(0.0)
                    }
                }));
            }
            ("mdivide_left_tri_low", [l, b]) => {
                let n = square_side(l, name)?;
                let mut args: Vec<Expr> = (0..n)
                    .flat_map(|i| (0..=i).map(move |j| l.data[i + n * j].clone()))
                    .collect();
                match b.kind {
                    Kind::Vector if b.numel() == n => {
                        args.extend(b.data.iter().cloned());
                        let out = self.call(ArrayMap::SolveLower { n }, &args)?;
                        return Ok(Tensor::vector(Kind::Vector, out, false));
                    }
                    Kind::Matrix if b.shape[0] == n => {
                        let c = b.shape[1];
                        args.extend(b.data.iter().cloned());
                        let out = if c == 1 {
                            self.call(ArrayMap::SolveLower { n }, &args)?
                        } else {
                            self.call(ArrayMap::SolveLowerMulti { n, rhs: c }, &args)?
                        };
                        return Ok(Tensor {
                            kind: Kind::Matrix,
                            shape: vec![n, c],
                            data: out,
                            int: false,
                        });
                    }
                    _ => {
                        return Err(IrError::Data(format!(
                            "{name}: incompatible rhs {:?} {:?}",
                            b.kind, b.shape
                        )));
                    }
                }
            }
            ("hypot", [a, b]) => {
                return self.density_hypot(a, b);
            }
            ("softmax" | "log_softmax", [x]) => {
                if x.numel() == 0 {
                    return Err(unsupported(format!("{name} of an empty container")));
                }
                let lse = x
                    .data
                    .iter()
                    .cloned()
                    .reduce(log_add_exp)
                    .expect("non-empty");
                let lse = self.builder()?.bind(&lse).map_err(unsupported)?;
                let mut data = Vec::with_capacity(x.numel());
                for xi in &x.data {
                    let diff = xi.clone() - lse.clone();
                    let val = if name == "softmax" { diff.exp() } else { diff };
                    data.push(self.builder()?.bind(&val).map_err(unsupported)?);
                }
                return Ok(Tensor::vector(Kind::Vector, data, false));
            }
            ("quad_form" | "quad_form_sym", [a, b]) => {
                let n = square_side(a, name)?;
                match b.kind {
                    Kind::Vector if b.numel() == n => {
                        let ab = self.density_function("Times__", &[a.clone(), b.clone()])?;
                        let dot = sum_e(
                            (0..n).map(|i| super::mul_e(b.data[i].clone(), ab.data[i].clone())),
                        );
                        let dot = self.builder()?.bind(&dot).map_err(unsupported)?;
                        return Ok(Tensor::scalar(dot, false));
                    }
                    Kind::Matrix if b.shape[0] == n => {
                        let ab = self.density_function("Times__", &[a.clone(), b.clone()])?;
                        let bt = transpose(b)?;
                        return self.density_function("Times__", &[bt, ab]);
                    }
                    _ => {
                        return Err(IrError::Data(format!(
                            "{name}: incompatible shapes {:?} and {:?}",
                            a.shape, b.shape
                        )));
                    }
                }
            }
            ("multi_normal_cholesky_lpdf" | "multi_normal_cholesky_lupdf", [y, mu, l]) => {
                let lp = self.multi_normal_cholesky_lpdf(y, mu, l)?;
                return Ok(Tensor::scalar(lp, false));
            }
            ("multi_normal_lpdf" | "multi_normal_lupdf", [y, mu, sigma]) => {
                let l = self.density_function("cholesky_decompose", std::slice::from_ref(sigma))?;
                let lp = self.multi_normal_cholesky_lpdf(y, mu, &l)?;
                return Ok(Tensor::scalar(lp, false));
            }
            ("multi_student_t_lpdf" | "multi_student_t_lupdf", [y, nu, mu, sigma]) => {
                let lp = self.multi_student_t_lpdf(y, nu, mu, sigma)?;
                return Ok(Tensor::scalar(lp, false));
            }
            ("bernoulli_logit_glm_lpmf" | "bernoulli_logit_glm_lupmf", [y, x, alpha, beta]) => {
                let lp = self.bernoulli_logit_glm_expr(y, x, alpha, beta)?;
                return Ok(Tensor::scalar(lp, false));
            }
            ("poisson_log_glm_lpmf" | "poisson_log_glm_lupmf", [y, x, alpha, beta]) => {
                let lp = self.poisson_log_glm_expr(y, x, alpha, beta)?;
                return Ok(Tensor::scalar(lp, false));
            }
            (
                "neg_binomial_2_log_glm_lpmf" | "neg_binomial_2_log_glm_lupmf",
                [y, x, alpha, beta, phi],
            ) => {
                let lp = self.neg_binomial_2_log_glm_expr(y, x, alpha, beta, phi)?;
                return Ok(Tensor::scalar(lp, false));
            }
            ("multiply_lower_tri_self_transpose", [l]) => {
                let n = square_side(l, name)?;
                let lower: Vec<Expr> = (0..n)
                    .flat_map(|i| (0..=i).map(move |j| l.data[i + n * j].clone()))
                    .collect();
                let a = self.call(ArrayMap::LowerSelfTranspose { n }, &lower)?;
                return Ok(matrix(n, |i, j| a[packed(i.max(j), i.min(j))].clone()));
            }
            ("eigenvalues_sym" | "eigenvectors_sym", [a]) => {
                let (n, lower) = symmetric(a, name)?;
                let mut out = self.call(ArrayMap::Eigen { n }, &lower)?;
                let vectors = out.split_off(n);
                return Ok(if name == "eigenvalues_sym" {
                    Tensor::vector(Kind::Vector, out, false)
                } else {
                    matrix(n, |i, j| vectors[i + n * j].clone())
                });
            }
            ("gp_exp_quad_cov", [x, alpha, rho]) if alpha.is_scalar() && rho.is_scalar() => {
                return self.gp_exp_quad_cov(x, &alpha.data[0], &rho.data[0]);
            }
            ("diag_matrix", [d]) => {
                return Ok(matrix(d.numel(), |i, j| {
                    if i == j {
                        d.data[i].clone()
                    } else {
                        Expr::c(0.0)
                    }
                }));
            }
            _ => {}
        }
        let out = stanlib(name, v)?;
        self.settle(out)
    }

    /// `alpha^2 exp(-|x_i - x_j|^2 / (2 rho^2))`.
    fn gp_exp_quad_cov(&mut self, x: &Tensor, alpha: &Expr, rho: &Expr) -> IrResult<Tensor> {
        let points = x.consts()?;
        let n = x.shape.first().copied().unwrap_or(0);
        let d = points.len().checked_div(n).unwrap_or(0);
        let variance = alpha.clone().square();
        let rate = Expr::c(-0.5) / rho.clone().square();
        let mut entries = Vec::with_capacity(packed(n, 0));
        for i in 0..n {
            for j in 0..=i {
                let (p, q) = (&points[i * d..][..d], &points[j * d..][..d]);
                let sq: f64 = p.iter().zip(q).map(|(a, b)| (a - b) * (a - b)).sum();
                let e = if sq == 0.0 {
                    variance.clone()
                } else {
                    variance.clone() * (rate.clone() * Expr::c(sq)).exp()
                };
                entries.push(self.builder()?.bind(&e).map_err(unsupported)?);
            }
        }
        Ok(matrix(n, |i, j| {
            entries[packed(i.max(j), i.min(j))].clone()
        }))
    }

    /// `A B` as one array operation, or `None` if it is small, constant or sparse.
    fn large_product(&mut self, a: &Tensor, b: &Tensor) -> IrResult<Option<Tensor>> {
        let (r, k) = match a.kind {
            Kind::Matrix => (a.shape[0], a.shape[1]),
            Kind::RowVector => (1, a.numel()),
            _ => return Ok(None),
        };
        let c = match b.kind {
            Kind::Matrix if b.shape[0] == k => b.shape[1],
            Kind::Vector if b.numel() == k => 1,
            _ => return Ok(None),
        };
        let zeros = |t: &Tensor| t.data.iter().filter(|e| e.as_const() == Some(0.0)).count();
        let active = [!is_const(a), !is_const(b)];
        let sparse = 2 * zeros(a) > a.numel() || 2 * zeros(b) > b.numel();
        if r * k * c < MIN_PRODUCT || sparse || active == [false, false] {
            return Ok(None);
        }
        let data = if active[0] {
            let args = [&a.data[..], &b.data].concat();
            self.call(ArrayMap::MatMul { r, k, c, active }, &args)?
        } else {
            let x = ConstMatrix::new(r, k, a.consts()?);
            self.call(ArrayMap::ConstMatMul { m: x, c }, &b.data)?
        };
        let (kind, shape) = match (a.kind, b.kind) {
            (Kind::Matrix, Kind::Matrix) => (Kind::Matrix, vec![r, c]),
            (Kind::Matrix, _) => (Kind::Vector, vec![r]),
            (_, Kind::Matrix) => (Kind::RowVector, vec![c]),
            _ => (Kind::Scalar, vec![]),
        };
        Ok(Some(Tensor {
            kind,
            shape,
            data,
            int: false,
        }))
    }

    /// Elementwise overflow/underflow-safe `hypot(a, b)`.
    fn density_hypot(&mut self, a: &Tensor, b: &Tensor) -> IrResult<Tensor> {
        let (kind, shape, n) = match (a.is_scalar(), b.is_scalar()) {
            (true, true) => (Kind::Scalar, vec![], 1),
            (true, false) => (b.kind, b.shape.clone(), b.numel()),
            (false, true) => (a.kind, a.shape.clone(), a.numel()),
            (false, false) => {
                if a.shape != b.shape {
                    return Err(unsupported(format!(
                        "hypot shape mismatch {:?} vs {:?}",
                        a.shape, b.shape
                    )));
                }
                (a.kind, a.shape.clone(), a.numel())
            }
        };
        let mut data = Vec::with_capacity(n);
        for i in 0..n {
            let (ea, eb) = (bcast(a, i), bcast(b, i));
            let val = if let (Some(ca), Some(cb)) = (ea.as_const(), eb.as_const()) {
                Expr::c(ca.hypot(cb))
            } else {
                self.call(ArrayMap::Hypot, &[ea, eb])?.pop().expect("1 out")
            };
            data.push(val);
        }
        Ok(Tensor {
            kind,
            shape,
            data,
            int: false,
        })
    }

    /// Compute the GLM linear predictor `alpha + X * beta` as `n` expressions.
    /// In density-lift mode with `k >= 1` and (`n * k >= MIN_PRODUCT` or `k >= 2`), uses a
    /// single [`ArrayMap::ConstMatMul`] (for constant `X`) or [`ArrayMap::MatMul`] (for active
    /// `X`) instead of `n * k` scalar multiplication/addition nodes.
    pub(super) fn glm_etas(
        &mut self,
        x: &Tensor,
        n: usize,
        alpha: &Tensor,
        beta: &Tensor,
    ) -> IrResult<Vec<Expr>> {
        let k = beta.numel();
        if self.density.is_some() && k > 0 && (n * k >= MIN_PRODUCT || k >= 2) {
            let xb = if let Ok(xs) = x.consts() {
                let m = ConstMatrix::new(n, k, xs);
                Some(self.call(ArrayMap::ConstMatMul { m, c: 1 }, &beta.data)?)
            } else if n * k >= MIN_PRODUCT {
                let args = [&x.data[..], &beta.data].concat();
                Some(self.call(
                    ArrayMap::MatMul {
                        r: n,
                        k,
                        c: 1,
                        active: [true, !is_const(beta)],
                    },
                    &args,
                )?)
            } else {
                None
            };
            if let Some(xb) = xb {
                let mut etas = Vec::with_capacity(n);
                for (r, xbr) in xb.into_iter().enumerate() {
                    let a = bcast(alpha, r);
                    let eta = if a.as_const() == Some(0.0) {
                        xbr
                    } else {
                        a + xbr
                    };
                    etas.push(eta);
                }
                return Ok(etas);
            }
        }
        Ok((0..n).map(|r| glm_eta(x, n, alpha, beta, r)).collect())
    }

    fn bernoulli_logit_glm_expr(
        &mut self,
        y: &Tensor,
        x: &Tensor,
        alpha: &Tensor,
        beta: &Tensor,
    ) -> IrResult<Expr> {
        let (n, k) = glm_shape(x)?;
        glm_check("bernoulli_logit_glm", n, k, y, alpha, beta)?;
        let ys = y.consts()?;
        let etas = self.glm_etas(x, n, alpha, beta)?;
        let mut terms = Vec::with_capacity(n);
        for (r, eta) in etas.into_iter().enumerate() {
            let yr = ys[if ys.len() == 1 { 0 } else { r }];
            let success = (yr - 1.0).abs() == 0.0;
            if !(success || yr == 0.0) {
                return Err(IrError::Data(format!(
                    "bernoulli_logit_glm outcome {yr} outside {{0, 1}}"
                )));
            }
            let term = if success {
                eta.clone() - eta.softplus()
            } else {
                -eta.softplus()
            };
            terms.push(self.builder()?.bind(&term).map_err(unsupported)?);
        }
        self.builder()?.bind(&sum_e(terms)).map_err(unsupported)
    }

    fn poisson_log_glm_expr(
        &mut self,
        y: &Tensor,
        x: &Tensor,
        alpha: &Tensor,
        beta: &Tensor,
    ) -> IrResult<Expr> {
        let (n, k) = glm_shape(x)?;
        glm_check("poisson_log_glm", n, k, y, alpha, beta)?;
        let ys = y.consts()?;
        let etas = self.glm_etas(x, n, alpha, beta)?;
        let mut terms = Vec::with_capacity(n);
        for (r, eta) in etas.into_iter().enumerate() {
            let yr = ys[if ys.len() == 1 { 0 } else { r }];
            if yr < 0.0 || yr.fract().abs() > 0.0 {
                return Err(IrError::Data(format!("poisson_log_glm count {yr}")));
            }
            let c = Expr::c(-numenomics_core::special::lgamma(yr + 1.0));
            let term = if yr > 0.0 {
                Expr::c(yr) * eta.clone() - eta.exp() + c
            } else {
                -eta.exp() + c
            };
            terms.push(self.builder()?.bind(&term).map_err(unsupported)?);
        }
        self.builder()?.bind(&sum_e(terms)).map_err(unsupported)
    }

    fn neg_binomial_2_log_glm_expr(
        &mut self,
        y: &Tensor,
        x: &Tensor,
        alpha: &Tensor,
        beta: &Tensor,
        phi: &Tensor,
    ) -> IrResult<Expr> {
        let (n, k) = glm_shape(x)?;
        glm_check("neg_binomial_2_log_glm", n, k, y, alpha, beta)?;
        if phi.numel() != 1 && phi.numel() != n {
            return Err(IrError::Data(format!(
                "neg_binomial_2_log_glm: phi size {} vs {n}",
                phi.numel()
            )));
        }
        let ys = y.consts()?;
        let etas = self.glm_etas(x, n, alpha, beta)?;
        let mut terms = Vec::with_capacity(n);
        for (r, eta) in etas.into_iter().enumerate() {
            let yr = ys[if ys.len() == 1 { 0 } else { r }];
            if yr < 0.0 || yr.fract().abs() > 0.0 {
                return Err(IrError::Data(format!("neg_binomial_2_log_glm count {yr}")));
            }
            let ph = bcast(phi, r);
            let term = super::neg_binomial_2_log_term(yr, eta, ph);
            terms.push(self.builder()?.bind(&term).map_err(unsupported)?);
        }
        self.builder()?.bind(&sum_e(terms)).map_err(unsupported)
    }

    /// Helper: solve `L Z = Y - Mu` across `rows` columns of dimension `n`, returning
    /// `(n, rows, z_flat, log_det_L)`.
    fn mvn_cholesky_whiten(
        &mut self,
        d: &str,
        y: &Tensor,
        mu: &Tensor,
        l: &Tensor,
    ) -> IrResult<(usize, usize, Vec<Expr>, Expr)> {
        let n = square_side(l, d)?;
        if n == 0 || !y.numel().is_multiple_of(n) || !mu.numel().is_multiple_of(n) {
            return Err(IrError::Data(format!("{d}: argument sizes do not match")));
        }
        let rows = y.numel().max(mu.numel()) / n;
        if [y, mu]
            .iter()
            .any(|t| t.numel() != n && t.numel() != n * rows)
        {
            return Err(IrError::Data(format!("{d}: argument sizes do not match")));
        }
        let at_l = |i: usize, j: usize| l.data[i + n * j].clone();
        let mut args: Vec<Expr> = (0..n)
            .flat_map(|i| (0..=i).map(move |j| (i, j)))
            .map(|(i, j)| at_l(i, j))
            .collect();
        for r in 0..rows {
            for i in 0..n {
                let yi = y.data[(r * n + i) % y.numel()].clone();
                let mi = mu.data[(r * n + i) % mu.numel()].clone();
                args.push(yi - mi);
            }
        }
        let z = if rows == 1 {
            self.call(ArrayMap::SolveLower { n }, &args)?
        } else {
            self.call(ArrayMap::SolveLowerMulti { n, rhs: rows }, &args)?
        };
        let log_det = sum_e((0..n).map(|i| at_l(i, i).ln()));
        let log_det = self.builder()?.bind(&log_det).map_err(unsupported)?;
        Ok((n, rows, z, log_det))
    }

    /// Expression-valued `multi_normal_cholesky_lpdf(y | mu, L)` with all constants included.
    fn multi_normal_cholesky_lpdf(
        &mut self,
        y: &Tensor,
        mu: &Tensor,
        l: &Tensor,
    ) -> IrResult<Expr> {
        let (n, rows, z, log_det) = self.mvn_cholesky_whiten("multi_normal_cholesky", y, mu, l)?;
        let quad = sum_e(z.into_iter().map(Expr::square));
        #[allow(clippy::cast_precision_loss)]
        let r_f = rows as f64;
        #[allow(clippy::cast_precision_loss)]
        let n_f = n as f64;
        let lp = Expr::c(-0.5) * quad
            - Expr::c(r_f) * log_det
            - Expr::c(r_f * n_f * numenomics_core::special::HALF_LN_2PI);
        self.builder()?.bind(&lp).map_err(unsupported)
    }

    /// Expression-valued `multi_student_t_lpdf(y | nu, mu, Sigma)` with all constants included.
    fn multi_student_t_lpdf(
        &mut self,
        y: &Tensor,
        nu: &Tensor,
        mu: &Tensor,
        sigma: &Tensor,
    ) -> IrResult<Expr> {
        if !nu.is_scalar() {
            return Err(IrError::Data("multi_student_t: nu must be a scalar".into()));
        }
        let l = self.density_function("cholesky_decompose", std::slice::from_ref(sigma))?;
        let (n, rows, z, log_det) = self.mvn_cholesky_whiten("multi_student_t", y, mu, &l)?;
        #[allow(clippy::cast_precision_loss)]
        let n_f = n as f64;
        let nu_e = nu.data[0].clone();
        let half_nu = Expr::c(0.5) * nu_e.clone();
        let half_nu_n = Expr::c(0.5) * (nu_e.clone() + Expr::c(n_f));
        let base = half_nu_n.clone().apply(UnOp::Lgamma)
            - half_nu.apply(UnOp::Lgamma)
            - Expr::c(0.5 * n_f) * (Expr::c(core::f64::consts::PI) * nu_e.clone()).ln()
            - log_det;
        let base = self.builder()?.bind(&base).map_err(unsupported)?;
        let mut terms = Vec::with_capacity(rows);
        for r in 0..rows {
            let quad = sum_e(z[r * n..(r + 1) * n].iter().cloned().map(Expr::square));
            let tail = (quad / nu_e.clone()).apply(UnOp::Ln1p);
            let row_lp = base.clone() - half_nu_n.clone() * tail;
            terms.push(self.builder()?.bind(&row_lp).map_err(unsupported)?);
        }
        self.builder()?.bind(&sum_e(terms)).map_err(unsupported)
    }

    /// Lower a multivariate density. Returns `false` if `d` is not one of them.
    pub(super) fn density_distribution(
        &mut self,
        d: &str,
        v: &[Tensor],
        index: usize,
    ) -> IrResult<bool> {
        match (d, v) {
            ("dirichlet", [phi, alpha]) => {
                // With data-only concentrations, Stan's propto drops the normalizer.
                let alpha = alpha.consts()?;
                if alpha.len() != phi.numel() || alpha.iter().any(|&a| !a.is_finite() || a <= 0.0) {
                    return Err(IrError::Data("invalid Dirichlet concentrations".into()));
                }
                let (_, logs) = self
                    .simplex_logs
                    .iter()
                    .find(|(p, _)| expr_slice_same_dag(p, &phi.data))
                    .ok_or_else(|| unsupported("Dirichlet on a non-parameter simplex"))?;
                let lp = sum_e(
                    alpha
                        .into_iter()
                        .zip(logs)
                        .map(|(a, x)| super::mul_e(Expr::c(a - 1.0), x.clone())),
                );
                self.expression_factor(format!("{d}#{index}"), lp)?;
                Ok(true)
            }
            ("multi_normal_cholesky", [y, mu, l]) => {
                let n = square_side(l, d)?;
                if n == 0 || !y.numel().is_multiple_of(n) || !mu.numel().is_multiple_of(n) {
                    return Err(IrError::Data(format!("{d}: argument sizes do not match")));
                }
                let rows = y.numel().max(mu.numel()) / n;
                if [y, mu]
                    .iter()
                    .any(|t| t.numel() != n && t.numel() != n * rows)
                {
                    return Err(IrError::Data(format!("{d}: argument sizes do not match")));
                }
                if !self.density_only && n > MAX_CONDITIONALS {
                    return Err(unsupported(format!(
                        "{d} of dimension {n} exceeds structural conditional limit {MAX_CONDITIONALS}"
                    )));
                }
                if rows > 1 && n > MAX_CONDITIONALS {
                    let (_, _, zs, log_det) = self.mvn_cholesky_whiten(d, y, mu, l)?;
                    let label = format!("{d}#{index}");
                    for z in zs {
                        self.add_factor(label.clone(), FactorKind::StdNormal, &[z])?;
                    }
                    #[allow(clippy::cast_precision_loss)]
                    self.expression_factor(label, Expr::c(-(rows as f64)) * log_det)?;
                    return Ok(true);
                }
                for r in 0..rows {
                    let at = |t: &Tensor, i: usize| t.data[(r * n + i) % t.numel()].clone();
                    let label = format!("{d}#{index}[{}]", r + 1);
                    let y: Vec<Expr> = (0..n).map(|i| at(y, i)).collect();
                    let mu: Vec<Expr> = (0..n).map(|i| at(mu, i)).collect();
                    self.normal_cholesky(&label, &y, &mu, l)?;
                }
                Ok(true)
            }
            ("multi_normal", [y, mu, sigma]) if self.density_only => {
                let l = self.density_function("cholesky_decompose", std::slice::from_ref(sigma))?;
                self.density_distribution(
                    "multi_normal_cholesky",
                    &[y.clone(), mu.clone(), l],
                    index,
                )
            }
            ("multi_student_t", [y, nu, mu, sigma]) if self.density_only => {
                let lp = self.multi_student_t_lpdf(y, nu, mu, sigma)?;
                self.expression_factor(format!("{d}#{index}"), lp)?;
                Ok(true)
            }
            ("lkj_corr_cholesky", [l, eta]) => {
                // Up to a constant for a constant shape, which `propto` drops as well.
                let n = square_side(l, d)?;
                let eta = eta.as_const()?;
                if !eta.is_finite() || eta <= 0.0 {
                    return Err(IrError::Data("invalid LKJ shape parameter".into()));
                }
                #[allow(clippy::cast_precision_loss)]
                let terms = (1..n).map(|k| {
                    let power = (n - 1 - k) as f64 + 2.0 * eta - 2.0;
                    Expr::c(power) * l.data[k + n * k].clone().ln()
                });
                self.expression_factor(format!("{d}#{index}"), sum_e(terms))?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    /// `y ~ multi_normal_cholesky(mu, L)`: `z = L^-1 (y - mu)` is standard normal.
    fn normal_cholesky(
        &mut self,
        label: &str,
        y: &[Expr],
        mu: &[Expr],
        l: &Tensor,
    ) -> IrResult<()> {
        let n = y.len();
        let at = |i: usize, j: usize| l.data[i + n * j].clone();
        if n <= MAX_CONDITIONALS {
            // y_i | y_0..y_(i-1) ~ normal(mu_i + sum_(j<i) L_ij z_j, L_ii).
            let mut z: Vec<Expr> = Vec::with_capacity(n);
            for i in 0..n {
                let shift = sum_e((0..i).map(|j| super::mul_e(at(i, j), z[j].clone())));
                let mean = self.bind_expr(&(mu[i].clone() + shift))?;
                let args = [y[i].clone(), mean.clone(), at(i, i)];
                self.add_factor(label.to_string(), FactorKind::Normal, &args)?;
                if i + 1 < n {
                    let scaled = (y[i].clone() - mean) / at(i, i);
                    z.push(self.bind_expr(&scaled)?);
                }
            }
            return Ok(());
        }
        let mut args: Vec<Expr> = (0..n)
            .flat_map(|i| (0..=i).map(move |j| (i, j)))
            .map(|(i, j)| at(i, j))
            .collect();
        args.extend(y.iter().zip(mu).map(|(y, m)| y.clone() - m.clone()));
        for z in self.call(ArrayMap::SolveLower { n }, &args)? {
            self.add_factor(label.to_string(), FactorKind::StdNormal, &[z])?;
        }
        let log_det = sum_e((0..n).map(|i| at(i, i).ln()));
        self.expression_factor(label.to_string(), -log_det)
    }

    /// `integrate_ode_rk45(f, z0, t0, ts, theta, x_r, x_i[, rel_tol, abs_tol, max_steps])`.
    pub(super) fn integrate_ode(&mut self, args: &[Sexp]) -> IrResult<Tensor> {
        let what = "integrate_ode_rk45";
        let f = args.first().filter(|f| f.head() == Some("Var"));
        let f = f.and_then(|f| f.list()?.get(1)?.atom());
        let f = f.ok_or_else(|| unsupported(format!("{what}: function argument")))?;
        let v = args[1..]
            .iter()
            .map(|a| self.eval(a))
            .collect::<IrResult<Vec<_>>>()?;
        if v.len() != 6 && v.len() != 9 {
            return Err(unsupported(format!("{what} with {} arguments", args.len())));
        }
        let (z0, theta) = (&v[0], &v[3]);
        let (t0, ts) = (v[1].as_const()?, v[2].consts()?);
        let tolerance = |i: usize, default: f64| v.get(i).map_or(Ok(default), Tensor::as_const);
        let (rel_tol, abs_tol) = (tolerance(6, 1e-6)?, tolerance(7, 1e-6)?);
        let max_steps = tolerance(8, 1e6)?;
        let ordered = ts.first().is_some_and(|&t| t0 < t) && ts.windows(2).all(|w| w[0] <= w[1]);
        if z0.numel() == 0 || !ordered || !(rel_tol > 0.0 && abs_tol > 0.0 && max_steps >= 1.0) {
            return Err(IrError::Data(format!(
                "{what}: invalid times or tolerances"
            )));
        }
        let (n, p) = (z0.numel(), theta.numel());
        let (rhs, derivatives, jacobian) = self.right_hand_side(f, n, p, &v[4], &v[5])?;
        let shape = vec![ts.len(), n];
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let ode = Rk45 {
            n_states: n,
            n_params: p,
            active: [!is_const(z0), !is_const(theta)],
            t0,
            ts,
            rel_tol,
            abs_tol,
            max_steps: max_steps as usize,
            rhs,
            derivatives,
            jacobian: RhsJacobian::Symbolic(jacobian),
        };
        let args = [&z0.data[..], &theta.data].concat();
        Ok(Tensor {
            kind: Kind::Array(Element::Scalar),
            shape,
            data: self.call(ArrayMap::Rk45(Box::new(ode)), &args)?,
            int: false,
        })
    }

    /// Compile the user function `f(t, z, theta, x_r, x_i)` and its Jacobian in `z` and
    /// `theta` as a program of its own, with the slots `t, z, theta`.
    fn right_hand_side(
        &mut self,
        f: &str,
        n: usize,
        p: usize,
        x_r: &Tensor,
        x_i: &Tensor,
    ) -> IrResult<(crate::program::Program, Vec<u32>, Vec<JacobianEntry>)> {
        let Some(UserFnEntry::Unique(uf)) = self.user_fns.get(f).cloned() else {
            return Err(unsupported(format!("`{f}` is not one user function")));
        };
        let slots = |range: core::ops::Range<usize>| {
            Tensor::vector(
                Kind::Array(Element::Scalar),
                range.map(Expr::Slot).collect(),
                false,
            )
        };
        let args = vec![
            Tensor::scalar(Expr::Slot(0), false),
            slots(1..1 + n),
            slots(1 + n..1 + n + p),
            x_r.clone(),
            x_i.clone(),
        ];
        let inner = DensityBuilder::over_reals(1 + n + p);
        let outer = self.density.replace(inner);
        let value = self.call_user_function(f, uf, args);
        let inner = std::mem::replace(&mut self.density, outer);
        let value = value?;
        if value.numel() != n {
            return Err(IrError::Data(format!(
                "`{f}` returns {} of {n} states",
                value.numel()
            )));
        }
        let mut program: ProgramBuilder = inner
            .ok_or_else(|| unsupported("a value before the parameters are known"))?
            .into_program()
            .map_err(unsupported)?;
        let arguments: Vec<u32> = (1..=n + p).map(|s| program.slot(s)).collect();
        let mut roots = Vec::new();
        for e in &value.data {
            roots.push(program.expr(e).map_err(unsupported)?);
        }
        let mut entries = Vec::new();
        for state in 0..n {
            let g = program
                .gradient(roots[state], &arguments)
                .map_err(unsupported)?;
            for (arg, d) in g.into_iter().enumerate() {
                if let Some(d) = d {
                    entries.push((state, arg));
                    roots.push(d);
                }
            }
        }
        let (program, position) = program.finish(&roots);
        let at = |id: u32| position[id as usize];
        let jacobian = entries.iter().zip(&roots[n..]).map(|(&(state, arg), &d)| {
            let at = at(d);
            JacobianEntry { state, arg, at }
        });
        let jacobian = jacobian.collect();
        let derivatives = roots[..n].iter().map(|&r| at(r)).collect();
        Ok((program, derivatives, jacobian))
    }

    /// Evaluate a comparison condition: either a static boolean or a dynamic `(cmp, lhs, rhs)`
    /// pair in density-lift mode.
    pub(super) fn eval_cond(&mut self, cond: &Sexp) -> IrResult<CondEval> {
        if self.density.is_some()
            && let Some((cmp, a, b)) = parse_cmp_sexp(cond)
        {
            let va = self.eval(a)?;
            let vb = self.eval(b)?;
            if va.is_scalar() && vb.is_scalar() {
                if let (Some(ca), Some(cb)) = (va.data[0].as_const(), vb.data[0].as_const()) {
                    return Ok(CondEval::Static(cmp.eval(ca, cb)));
                }
                return Ok(CondEval::Dynamic(
                    cmp,
                    va.data[0].clone(),
                    vb.data[0].clone(),
                ));
            }
        }
        let c = self.eval(cond)?;
        let c = c
            .as_const()
            .map_err(|_| unsupported("parameter-dependent branch"))?;
        Ok(CondEval::Static(c.abs() > 0.0))
    }

    /// Lower a parameter-dependent ternary `cond ? then_e : else_e` into an
    /// [`ArrayMap::CondBranch`] so only the active branch runs in forward and reverse mode.
    pub(super) fn density_ternary(
        &mut self,
        cmp: CmpOp,
        lhs: Expr,
        rhs: Expr,
        then_e: &Sexp,
        else_e: &Sexp,
    ) -> IrResult<Tensor> {
        let mut names = BTreeSet::new();
        collect_branch_vars(then_e, &mut names);
        collect_branch_vars(else_e, &mut names);
        let (child_scope, captured) = self.capture_scope(&names);
        let n_captured = captured.len();
        let (then_prog, then_out, then_kind, then_shape) =
            self.compile_branch_expr(child_scope.clone(), n_captured, then_e)?;
        let (else_prog, else_out, else_kind, else_shape) =
            self.compile_branch_expr(child_scope, n_captured, else_e)?;
        if then_kind != else_kind || then_shape != else_shape {
            return Err(unsupported(
                "ternary branches have different types or shapes",
            ));
        }
        let n_out = then_out.len();
        let mut args = Vec::with_capacity(2 + n_captured);
        args.push(lhs);
        args.push(rhs);
        args.extend(captured);
        let data = self.call(
            ArrayMap::CondBranch(Box::new(CondBranch {
                cmp,
                n_captured,
                n_out,
                then_prog,
                then_out,
                else_prog,
                else_out,
            })),
            &args,
        )?;
        Ok(Tensor {
            kind: then_kind,
            shape: then_shape,
            data,
            int: false,
        })
    }

    /// Lower a parameter-dependent `IfElse` inside a pure user function (`self.in_user_fn`)
    /// together with its continuation statements `rest` into an [`ArrayMap::CondBranch`]
    /// returning the function's result.
    pub(super) fn try_exec_dynamic_if(
        &mut self,
        if_stmt: &Sexp,
        rest: &[Sexp],
    ) -> IrResult<Option<()>> {
        let l = if_stmt.list().unwrap_or(&[]);
        let cond_sexp = l.get(1).ok_or_else(|| unsupported("IfElse"))?;
        let then_stmt = l.get(2).ok_or_else(|| unsupported("IfElse"))?;
        let else_stmt = l.get(3).and_then(Sexp::list).and_then(<[Sexp]>::first);
        let (cmp, lhs, rhs) = match self.eval_cond(cond_sexp)? {
            CondEval::Static(take_then) => {
                if take_then {
                    self.exec(then_stmt)?;
                } else if let Some(e) = else_stmt {
                    self.exec(e)?;
                }
                // Signal caller that we executed the static IfElse itself (continue with `rest`).
                return Ok(None);
            }
            CondEval::Dynamic(cmp, lhs, rhs) => (cmp, lhs, rhs),
        };
        let mut names = BTreeSet::new();
        collect_branch_vars(then_stmt, &mut names);
        if let Some(e) = else_stmt {
            collect_branch_vars(e, &mut names);
        }
        for s in rest {
            collect_branch_vars(s, &mut names);
        }
        let (child_scope, captured) = self.capture_scope(&names);
        let n_captured = captured.len();
        let mut then_stmts: Vec<&Sexp> = Vec::with_capacity(1 + rest.len());
        then_stmts.push(then_stmt);
        then_stmts.extend(rest.iter());
        let mut else_stmts: Vec<&Sexp> =
            Vec::with_capacity(usize::from(else_stmt.is_some()) + rest.len());
        if let Some(e) = else_stmt {
            else_stmts.push(e);
        }
        else_stmts.extend(rest.iter());

        let (then_prog, then_out, then_kind, then_shape) =
            self.compile_branch_stmts(child_scope.clone(), n_captured, &then_stmts)?;
        let (else_prog, else_out, else_kind, else_shape) =
            self.compile_branch_stmts(child_scope, n_captured, &else_stmts)?;
        if then_kind != else_kind || then_shape != else_shape {
            return Err(unsupported(
                "if/else branches return different types or shapes",
            ));
        }
        let n_out = then_out.len();
        let mut args = Vec::with_capacity(2 + n_captured);
        args.push(lhs);
        args.push(rhs);
        args.extend(captured);
        let data = self.call(
            ArrayMap::CondBranch(Box::new(CondBranch {
                cmp,
                n_captured,
                n_out,
                then_prog,
                then_out,
                else_prog,
                else_out,
            })),
            &args,
        )?;
        self.return_val = Some(Tensor {
            kind: then_kind,
            shape: then_shape,
            data,
            int: false,
        });
        Ok(Some(()))
    }

    fn capture_scope(&self, names: &BTreeSet<String>) -> (Scope, Vec<Expr>) {
        let mut child_scope: Scope = BTreeMap::new();
        let mut captured: Vec<Expr> = Vec::new();
        for name in names {
            if let Some(Val::T(t)) = self.lookup(name) {
                let mut data = Vec::with_capacity(t.data.len());
                for e in &t.data {
                    if e.as_const().is_some() {
                        data.push(e.clone());
                    } else {
                        let slot = captured.len();
                        captured.push(e.clone());
                        data.push(Expr::Slot(slot));
                    }
                }
                child_scope.insert(
                    name.clone(),
                    Val::T(Tensor {
                        kind: t.kind,
                        shape: t.shape.clone(),
                        data,
                        int: t.int,
                    })
                    .into(),
                );
            }
        }
        (child_scope, captured)
    }

    fn compile_branch_expr(
        &mut self,
        child_scope: Scope,
        n_captured: usize,
        expr: &Sexp,
    ) -> IrResult<(crate::program::Program, Vec<u32>, Kind, Vec<usize>)> {
        let saved_scopes = std::mem::replace(&mut self.scopes, vec![child_scope]);
        let saved_density = self.density.replace(DensityBuilder::over_reals(n_captured));
        let val = self.eval(expr);
        let inner = std::mem::replace(&mut self.density, saved_density);
        self.scopes = saved_scopes;
        let val = val?;
        finish_branch_program(inner, val)
    }

    fn compile_branch_stmts(
        &mut self,
        child_scope: Scope,
        n_captured: usize,
        stmts: &[&Sexp],
    ) -> IrResult<(crate::program::Program, Vec<u32>, Kind, Vec<usize>)> {
        let saved_scopes = std::mem::replace(&mut self.scopes, vec![child_scope]);
        let saved_density = self.density.replace(DensityBuilder::over_reals(n_captured));
        let saved_ret = self.return_val.take();
        let mut res = Ok(());
        let owned: Vec<Sexp> = stmts.iter().map(|s| (*s).clone()).collect();
        let list = Sexp::List(owned);
        res = res.and_then(|()| self.exec_block(&list));
        let ret = std::mem::replace(&mut self.return_val, saved_ret);
        let inner = std::mem::replace(&mut self.density, saved_density);
        self.scopes = saved_scopes;
        res?;
        let val = ret.ok_or_else(|| {
            unsupported("parameter-dependent branch in user function did not return")
        })?;
        finish_branch_program(inner, val)
    }
}

pub(super) enum CondEval {
    Static(bool),
    Dynamic(CmpOp, Expr, Expr),
}

fn finish_branch_program(
    inner: Option<DensityBuilder>,
    val: Tensor,
) -> IrResult<(crate::program::Program, Vec<u32>, Kind, Vec<usize>)> {
    let mut program: ProgramBuilder = inner
        .ok_or_else(|| unsupported("branch without density builder"))?
        .into_program()
        .map_err(unsupported)?;
    let mut roots = Vec::with_capacity(val.data.len());
    for e in &val.data {
        roots.push(program.expr(e).map_err(unsupported)?);
    }
    let (prog, pos) = program.finish(&roots);
    let out_pos: Vec<u32> = roots.iter().map(|&r| pos[r as usize]).collect();
    Ok((prog, out_pos, val.kind, val.shape))
}

fn parse_cmp_sexp(e: &Sexp) -> Option<(CmpOp, &Sexp, &Sexp)> {
    let mut cur = e;
    while cur.head() == Some("Promotion") {
        cur = cur.list()?.get(1)?;
    }
    let l = cur.list()?;
    if cur.head() != Some("FunApp") {
        return None;
    }
    let f = l.get(1)?;
    if f.head() != Some("StanLib") {
        return None;
    }
    let op_name = f.list()?.get(1)?.atom()?;
    let args = l.get(2)?.list()?;
    if op_name == "PNot__" && args.len() == 1 {
        let (cmp, a, b) = parse_cmp_sexp(&args[0])?;
        return Some((cmp.invert(), a, b));
    }
    if args.len() != 2 {
        return None;
    }
    let cmp = match op_name {
        "Less__" => CmpOp::Lt,
        "Leq__" => CmpOp::Le,
        "Greater__" => CmpOp::Gt,
        "Geq__" => CmpOp::Ge,
        "Equals__" => CmpOp::Eq,
        "NEquals__" => CmpOp::Ne,
        _ => return None,
    };
    Some((cmp, &args[0], &args[1]))
}

fn collect_branch_vars(e: &Sexp, out: &mut BTreeSet<String>) {
    let mut stack = vec![e];
    while let Some(x) = stack.pop() {
        let Some(l) = x.list() else { continue };
        if l.len() == 2
            && matches!(l[0].atom(), Some("Var" | "LVariable"))
            && let Some(n) = l[1].atom()
        {
            out.insert(n.to_string());
        }
        stack.extend(l.iter());
    }
}

//! What only a density lift ([`lift_density`](super::lift_density)) lowers: operations and
//! parameter transforms whose results are numbers to compute, not structure to analyse.

use crate::array_map::{ArrayMap, ConstMatrix, packed};
use crate::compiled_density::DensityBuilder;
use crate::graph::{Expr, FactorKind};
use crate::ode::{JacobianEntry, Rk45};
use crate::program::ProgramBuilder;

use super::{
    Exec, IrError, IrResult, Kind, Sexp, Tensor, UserFnEntry, stanlib, sum_e, unsupported,
};

/// Matrix products with fewer scalar multiplications are expanded, which batches them with
/// equal operations elsewhere.
const MIN_PRODUCT: usize = 64;
/// Up to this dimension a multivariate normal is written out as conditional normals, which
/// batches over many small observations.
const MAX_CONDITIONALS: usize = 8;

/// Parameter transforms that mix coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Curved {
    Ordered,
    CholeskyCorr,
}

impl Curved {
    pub(super) fn of(transform: &Sexp) -> Option<Self> {
        match transform.atom()? {
            "Ordered" => Some(Self::Ordered),
            "CholeskyCorr" => Some(Self::CholeskyCorr),
            _ => None,
        }
    }

    pub(super) fn unconstrained_len(self, kind: Kind, shape: &[usize]) -> IrResult<usize> {
        match (self, kind) {
            (Self::Ordered, Kind::Vector | Kind::Array) => Ok(shape.iter().product()),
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
                    data[i] = self
                        .builder()?
                        .bind(&(data[i - 1].clone() + step))
                        .map_err(unsupported)?;
                }
                Tensor { data, ..raw }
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
                        let b = self.builder()?;
                        let half_l = b.bind(&half_l).map_err(unsupported)?;
                        let entry = z * half_log_scale.clone().exp();
                        lower[i + n * j] = b.bind(&entry).map_err(unsupported)?;
                        // d z / d y = 1 - z^2, and the entry scales by s_ij.
                        log_jacobian.push(Expr::c(2.0) * half_l.clone());
                        log_jacobian.push(half_log_scale.clone());
                        half_log_scale = b.bind(&(half_log_scale + half_l)).map_err(unsupported)?;
                    }
                    lower[i + n * i] = self
                        .builder()?
                        .bind(&half_log_scale.exp())
                        .map_err(unsupported)?;
                }
                matrix(n, |i, j| lower[i + n * j].clone())
            }
        };
        self.expression_factor(format!("jacobian({name})"), sum_e(log_jacobian))?;
        Ok(value)
    }

    /// Apply a Stan library function to white-box arguments.
    pub(super) fn density_function(&mut self, name: &str, v: &[Tensor]) -> IrResult<Tensor> {
        match (name, v) {
            ("Times__", [a, b]) if !a.is_scalar() && !b.is_scalar() => {
                if let Some(product) = self.large_product(a, b)? {
                    return Ok(product);
                }
            }
            ("cholesky_decompose", [a]) => {
                let (n, lower) = symmetric(a, name)?;
                let l = self.call(ArrayMap::Cholesky { n }, &lower)?;
                return Ok(matrix(n, |i, j| {
                    if j <= i {
                        l[packed(i, j)].clone()
                    } else {
                        Expr::c(0.0)
                    }
                }));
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
        let data = if c == 1 && !active[0] {
            let x = ConstMatrix::new(r, k, a.consts()?);
            self.call(ArrayMap::ConstMatVec(x), &b.data)?
        } else {
            let args = [&a.data[..], &b.data].concat();
            self.call(ArrayMap::MatMul { r, k, c, active }, &args)?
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

    /// Lower a matrix-variate density. Returns `false` if `d` is not one of them.
    pub(super) fn density_distribution(
        &mut self,
        d: &str,
        v: &[Tensor],
        index: usize,
    ) -> IrResult<bool> {
        match (d, v) {
            ("multi_normal_cholesky", [y, mu, l]) => {
                let n = square_side(l, d)?;
                if n == 0 || y.numel() % n != 0 || mu.numel() % n != 0 {
                    return Err(IrError::Data(format!("{d}: argument sizes do not match")));
                }
                let rows = y.numel().max(mu.numel()) / n;
                if [y, mu]
                    .iter()
                    .any(|t| t.numel() != n && t.numel() != n * rows)
                {
                    return Err(IrError::Data(format!("{d}: argument sizes do not match")));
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
            ("lkj_corr_cholesky", [l, eta]) => {
                // Up to a constant for a constant shape, which `propto` drops as well.
                let n = square_side(l, d)?;
                let eta = eta.as_const()?;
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
                let mean = self
                    .builder()?
                    .bind(&(mu[i].clone() + shift))
                    .map_err(unsupported)?;
                let args = [y[i].clone(), mean.clone(), at(i, i)];
                self.add_factor(label.to_string(), FactorKind::Normal, &args)?;
                if i + 1 < n {
                    let scaled = (y[i].clone() - mean) / at(i, i);
                    z.push(self.builder()?.bind(&scaled).map_err(unsupported)?);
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
            jacobian,
        };
        let args = [&z0.data[..], &theta.data].concat();
        Ok(Tensor {
            kind: Kind::Array,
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
            Tensor::vector(Kind::Array, range.map(Expr::Slot).collect(), false)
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
}

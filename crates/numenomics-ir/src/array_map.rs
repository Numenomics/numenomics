//! Array-valued operations of a [`Program`](crate::program::Program): matrix factorizations,
//! products and initial value problems, each with its vector-Jacobian product.
//!
//! Matrices are column-major. Symmetric and lower triangular ones are passed as their lower
//! triangle packed by rows, `(i, j)` at [`packed`]`(i, j)`. A map that is undefined at its
//! arguments fills its output with NaN, which makes the density reject the point.

use numenomics_core::dense::{gemm_add, symmetric_eigen, transpose};
use numenomics_core::simd;

use crate::ode::Rk45;

/// Eigenvalues closer than this, relative to the largest one, count as equal.
const EIGEN_TIE: f64 = 1e-9;

/// Position of entry `(i, j)`, `j <= i`, of a packed lower triangle.
pub(crate) const fn packed(i: usize, j: usize) -> usize {
    i * (i + 1) / 2 + j
}

/// A constant matrix and its transpose, both column-major.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ConstMatrix {
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    x: Vec<f64>,
    xt: Vec<f64>,
}

impl ConstMatrix {
    pub(crate) fn new(rows: usize, cols: usize, x: Vec<f64>) -> Self {
        let mut xt = vec![0.0; x.len()];
        transpose(rows, cols, &x, &mut xt);
        Self { rows, cols, x, xt }
    }

    pub(crate) fn row(&self, i: usize) -> &[f64] {
        &self.xt[i * self.cols..(i + 1) * self.cols]
    }
}

/// See the [module docs](self) for the storage conventions.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum ArrayMap {
    /// `L` with `A = L L'`; packed `A` to packed `L`.
    Cholesky { n: usize },
    /// `L^-1 b`; packed `L`, then `b`.
    SolveLower { n: usize },
    /// Eigenvalues (ascending), then eigenvectors by column, of a packed symmetric matrix.
    ///
    /// The derivative couples each pair of eigenvectors by a difference divided by their
    /// eigenvalue gap. For a numerically repeated eigenvalue that quotient is pure rounding
    /// error, so it is left out. This is exact whenever the parameters do not move `A` within
    /// the repeated eigenspace, as for a smooth kernel plus a constant diagonal.
    Eigen { n: usize },
    /// Packed `L` to packed `L L'`.
    LowerSelfTranspose { n: usize },
    /// `A B` with `A` of shape `r x k` and `B` of shape `k x c`. An argument that is not
    /// `active` is constant, and its derivative is skipped.
    MatMul {
        r: usize,
        k: usize,
        c: usize,
        active: [bool; 2],
    },
    /// `X B` for a constant `X` (`r x k`) and active `B` (`k x c`, `c = 1` for matrix-vector).
    ConstMatMul { m: ConstMatrix, c: usize },
    /// `x_1..x_n` with `x_t = a_t + b x_(t-1)`; arguments `x_0, b, a_1..a_n`.
    Recurrence { n: usize },
    /// States at the output times, by time, of an initial value problem.
    Rk45(Box<Rk45>),
}

impl ArrayMap {
    pub(crate) const fn n_in(&self) -> usize {
        match self {
            Self::Cholesky { n } | Self::Eigen { n } | Self::LowerSelfTranspose { n } => {
                packed(*n, 0)
            }
            Self::SolveLower { n } => packed(*n, 0) + *n,
            Self::MatMul { r, k, c, .. } => (*r + *c) * *k,
            Self::ConstMatMul { m, c } => m.cols * *c,
            Self::Recurrence { n } => *n + 2,
            Self::Rk45(ode) => ode.n_in(),
        }
    }

    pub(crate) const fn n_out(&self) -> usize {
        match self {
            Self::Cholesky { n } | Self::LowerSelfTranspose { n } => packed(*n, 0),
            Self::SolveLower { n } | Self::Recurrence { n } => *n,
            Self::Eigen { n } => *n * (*n + 1),
            Self::MatMul { r, c, .. } => *r * *c,
            Self::ConstMatMul { m, c } => m.rows * *c,
            Self::Rk45(ode) => ode.n_out(),
        }
    }

    /// Length of the buffer that carries intermediate results from [`Self::forward`] to
    /// [`Self::vjp`].
    pub(crate) const fn n_work(&self) -> usize {
        match self {
            Self::Eigen { n } => 3 * *n * *n + 2 * *n,
            Self::MatMul { r, k, c, .. } => (*r + *c) * *k,
            Self::Rk45(ode) => ode.n_work(),
            _ => 0,
        }
    }

    /// Interval containing output `i` whenever it is not NaN.
    pub(crate) fn range(&self, i: usize) -> (f64, f64) {
        match self {
            // Diagonal entries of a Cholesky factor.
            Self::Cholesky { n } if (0..*n).any(|d| packed(d, d) == i) => (0.0, f64::INFINITY),
            _ => (f64::NEG_INFINITY, f64::INFINITY),
        }
    }

    pub(crate) fn forward(&self, x: &[f64], out: &mut [f64], work: &mut [f64]) {
        let ok = match self {
            Self::Cholesky { n } => cholesky(*n, x, out),
            Self::SolveLower { n } => {
                let (l, b) = x.split_at(packed(*n, 0));
                for i in 0..*n {
                    let (z, rest) = out.split_at_mut(i);
                    rest[0] = (b[i] - simd::dot(&l[packed(i, 0)..][..i], z)) / l[packed(i, i)];
                }
                true
            }
            Self::Eigen { n } => {
                let (w, v) = out.split_at_mut(*n);
                let (full, work) = work.split_at_mut(n * n);
                for i in 0..*n {
                    for j in 0..=i {
                        full[i + n * j] = x[packed(i, j)];
                        full[j + n * i] = x[packed(i, j)];
                    }
                }
                symmetric_eigen(full, w, v, &mut work[..2 * n])
            }
            Self::LowerSelfTranspose { n } => {
                for i in 0..*n {
                    for j in 0..=i {
                        let (li, lj) = (&x[packed(i, 0)..], &x[packed(j, 0)..]);
                        out[packed(i, j)] = simd::dot(&li[..=j], &lj[..=j]);
                    }
                }
                true
            }
            Self::MatMul { r, k, c, .. } => {
                let (a, b) = x.split_at(r * k);
                out.fill(0.0);
                gemm_add((*r, *k, *c), a, b, out);
                true
            }
            Self::ConstMatMul { m, c } => {
                out.fill(0.0);
                gemm_add((m.rows, m.cols, *c), &m.x, x, out);
                true
            }
            Self::Recurrence { .. } => {
                let mut last = x[0];
                for (o, a) in out.iter_mut().zip(&x[2..]) {
                    last = a + x[1] * last;
                    *o = last;
                }
                true
            }
            Self::Rk45(ode) => ode.solve(x, out, work),
        };
        if !ok {
            out.fill(f64::NAN);
        }
    }

    /// Add the vector-Jacobian product with `g_out` to `g_in`, at the arguments, outputs and
    /// work buffer of the last [`Self::forward`]. `g_out` is overwritten.
    pub(crate) fn vjp(
        &self,
        x: &[f64],
        out: &[f64],
        work: &mut [f64],
        g_out: &mut [f64],
        g_in: &mut [f64],
    ) {
        match self {
            Self::Cholesky { n } => cholesky_vjp(*n, out, g_out, g_in),
            Self::SolveLower { n } => {
                let l = &x[..packed(*n, 0)];
                let (g_l, g_b) = g_in.split_at_mut(l.len());
                for i in (0..*n).rev() {
                    let row = packed(i, 0)..packed(i, i);
                    let g = g_out[i] / l[row.end];
                    g_b[i] += g;
                    simd::axpy(&mut g_out[..i], -g, &l[row.clone()]);
                    simd::axpy(&mut g_l[row.start..=row.end], -g, &out[..=i]);
                }
            }
            Self::Eigen { n } => eigen_vjp(*n, out, work, g_out, g_in),
            Self::LowerSelfTranspose { n } => {
                for i in 0..*n {
                    for j in 0..=i {
                        let g = g_out[packed(i, j)];
                        let (li, lj) = (&x[packed(i, 0)..], &x[packed(j, 0)..]);
                        simd::axpy(&mut g_in[packed(i, 0)..][..=j], g, &lj[..=j]);
                        simd::axpy(&mut g_in[packed(j, 0)..][..=j], g, &li[..=j]);
                    }
                }
            }
            Self::MatMul { r, k, c, active } => {
                let (r, k, c) = (*r, *k, *c);
                let (a, b) = x.split_at(r * k);
                let (g_a, g_b) = g_in.split_at_mut(r * k);
                let (at, bt) = work.split_at_mut(r * k);
                if active[0] {
                    transpose(k, c, b, bt);
                    gemm_add((r, c, k), g_out, bt, g_a);
                }
                if active[1] {
                    transpose(r, k, a, at);
                    gemm_add((k, r, c), at, g_out, g_b);
                }
            }
            Self::ConstMatMul { m, c } => gemm_add((m.cols, m.rows, *c), &m.xt, g_out, g_in),
            Self::Recurrence { n } => {
                // `g` is the full adjoint of `x_t`, `later` its part from the later values.
                let (mut later, mut g_b) = (0.0, 0.0);
                for t in (0..*n).rev() {
                    let g = g_out[t] + later;
                    g_in[t + 2] += g;
                    g_b += g * if t == 0 { x[0] } else { out[t - 1] };
                    later = x[1] * g;
                }
                g_in[0] += later;
                g_in[1] += g_b;
            }
            Self::Rk45(ode) => ode.vjp(work, g_out, g_in),
        }
    }
}

/// Returns `false` unless the matrix is numerically positive definite.
fn cholesky(n: usize, a: &[f64], l: &mut [f64]) -> bool {
    for i in 0..n {
        let (above, row) = l.split_at_mut(packed(i, 0));
        for j in 0..i {
            let (done, rest) = row.split_at_mut(j);
            let other = &above[packed(j, 0)..];
            rest[0] = (a[packed(i, j)] - simd::dot(done, &other[..j])) / other[j];
        }
        let pivot = a[packed(i, i)] - simd::norm_sq(&row[..i]);
        if !(pivot > 0.0) {
            return false;
        }
        row[i] = pivot.sqrt();
    }
    true
}

/// Reverse of [`cholesky`], statement by statement.
fn cholesky_vjp(n: usize, l: &[f64], g_l: &mut [f64], g_a: &mut [f64]) {
    for i in (0..n).rev() {
        let row = &l[packed(i, 0)..=packed(i, i)];
        let (g_above, g_row) = g_l.split_at_mut(packed(i, 0));
        let g = 0.5 * g_row[i] / row[i];
        g_a[packed(i, i)] += g;
        simd::axpy(&mut g_row[..i], -2.0 * g, &row[..i]);
        for j in (0..i).rev() {
            let other = &l[packed(j, 0)..=packed(j, j)];
            let g = g_row[j] / other[j];
            g_a[packed(i, j)] += g;
            simd::axpy(&mut g_row[..j], -g, &other[..j]);
            simd::axpy(&mut g_above[packed(j, 0)..=packed(j, j)], -g, &row[..=j]);
        }
    }
}

/// `dA` changes the eigenvalues by `diag(V' dA V)` and the eigenvectors by `V (F o V' dA V)`
/// with `F_ij = 1 / (w_j - w_i)`, so the adjoint of `A` is `V (diag(g_w) + F o V' g_V) V'`.
fn eigen_vjp(n: usize, out: &[f64], work: &mut [f64], g_out: &[f64], g_in: &mut [f64]) {
    let (w, v) = out.split_at(n);
    let (g_w, g_v) = g_out.split_at(n);
    let (vt, rest) = work.split_at_mut(n * n);
    let (core, rest) = rest.split_at_mut(n * n);
    let left = &mut rest[..n * n];
    transpose(n, n, v, vt);
    core.fill(0.0);
    gemm_add((n, n, n), vt, g_v, core);
    let tie = EIGEN_TIE * w.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    for j in 0..n {
        for i in 0..n {
            let gap = w[j] - w[i];
            let c = &mut core[i + n * j];
            *c = if i == j {
                g_w[i]
            } else if gap.abs() <= tie {
                0.0
            } else {
                *c / gap
            };
        }
    }
    left.fill(0.0);
    gemm_add((n, n, n), v, core, left);
    core.fill(0.0);
    gemm_add((n, n, n), left, vt, core);
    for i in 0..n {
        for j in 0..i {
            g_in[packed(i, j)] += core[i + n * j] + core[j + n * i];
        }
        g_in[packed(i, i)] += core[i + n * i];
    }
}

#[cfg(test)]
mod tests {
    use numenomics_core::rng::{PhaseDomain, Substream};

    use super::*;

    fn normals(n: usize, seed: u64) -> Vec<f64> {
        let mut r = Substream::new(seed, PhaseDomain::Production, 0, 0);
        (0..n).map(|_| r.normal_f64()).collect()
    }

    /// The vector-Jacobian product equals central differences of `g' f(x)`.
    fn check_vjp(map: &ArrayMap, x: &[f64], g: &[f64], tol: f64) {
        assert_eq!((x.len(), g.len()), (map.n_in(), map.n_out()));
        let mut work = vec![0.0; map.n_work()];
        let mut out = vec![0.0; map.n_out()];
        map.forward(x, &mut out, &mut work);
        let base = out.clone();
        let mut f = |x: &[f64]| {
            map.forward(x, &mut out, &mut work);
            if let ArrayMap::Eigen { n } = map {
                // Follow each eigenvector instead of its arbitrary sign.
                for (v, v0) in out[*n..].chunks_mut(*n).zip(base[*n..].chunks(*n)) {
                    let sign = simd::dot(v, v0).signum();
                    for x in v.iter_mut() {
                        *x *= sign;
                    }
                }
            }
            out.iter().zip(g).map(|(a, b)| a * b).sum::<f64>()
        };
        let want: Vec<f64> = (0..x.len())
            .map(|i| {
                let mut at = |h: f64| {
                    let mut y = x.to_vec();
                    y[i] += h;
                    f(&y)
                };
                let h = 1e-3;
                (8.0 * (at(h) - at(-h)) - (at(2.0 * h) - at(-2.0 * h))) / (12.0 * h)
            })
            .collect();
        f(x);
        let mut got = vec![0.0; x.len()];
        map.vjp(x, &out, &mut work, &mut g.to_vec(), &mut got);
        let top = want.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
        for (i, (a, b)) in got.iter().zip(&want).enumerate() {
            assert!((a - b).abs() <= tol * top, "{map:?} d[{i}]: {a} vs {b}");
        }
    }

    /// Packed lower triangle with a dominant positive diagonal.
    fn lower(n: usize, seed: u64) -> Vec<f64> {
        let mut l = normals(packed(n, 0), seed);
        for i in 0..n {
            l[packed(i, i)] = 3.0 + l[packed(i, i)].abs();
        }
        l
    }

    #[test]
    fn vector_jacobian_products_match_finite_differences() {
        let n = 7;
        let l = lower(n, 1);
        let product = ArrayMap::LowerSelfTranspose { n };
        let mut spd = vec![0.0; packed(n, 0)];
        product.forward(&l, &mut spd, &mut []);
        let solve_args = [l.clone(), normals(n, 2)].concat();
        let matmul = |active| ArrayMap::MatMul {
            r: 3,
            k: 4,
            c: 5,
            active,
        };
        let x = ConstMatrix::new(6, 3, normals(18, 3));
        for (map, x) in [
            (product, l),
            (ArrayMap::Cholesky { n }, spd.clone()),
            (ArrayMap::SolveLower { n }, solve_args),
            (ArrayMap::Eigen { n }, spd),
            (matmul([true, true]), normals(32, 4)),
            (ArrayMap::ConstMatMul { m: x.clone(), c: 1 }, normals(3, 5)),
            (ArrayMap::ConstMatMul { m: x, c: 4 }, normals(12, 8)),
            (ArrayMap::Recurrence { n: 9 }, normals(11, 7)),
        ] {
            check_vjp(&map, &x, &normals(map.n_out(), 6), 1e-7);
        }
        // Constant arguments get no derivative; the other one is unchanged.
        let (x, g) = (normals(32, 4), normals(15, 6));
        let run = |active| {
            let map = matmul(active);
            let (mut out, mut work) = (vec![0.0; 15], vec![0.0; map.n_work()]);
            map.forward(&x, &mut out, &mut work);
            let mut grad = vec![0.0; 32];
            map.vjp(&x, &out, &mut work, &mut g.clone(), &mut grad);
            grad
        };
        let (both, a, b) = (run([true, true]), run([true, false]), run([false, true]));
        assert_eq!(a, [&both[..12], &[0.0; 20]].concat());
        assert_eq!(b, [&[0.0; 12], &both[12..]].concat());
    }

    #[test]
    fn cholesky_and_solve_invert_each_other() {
        let n = 9;
        let (l, z) = (lower(n, 8), normals(n, 9));
        let mut a = vec![0.0; l.len()];
        ArrayMap::LowerSelfTranspose { n }.forward(&l, &mut a, &mut []);
        let mut back = vec![0.0; l.len()];
        ArrayMap::Cholesky { n }.forward(&a, &mut back, &mut []);
        for (x, y) in l.iter().zip(&back) {
            assert!((x - y).abs() < 1e-12);
        }
        let b: Vec<f64> = (0..n)
            .map(|i| (0..=i).map(|j| l[packed(i, j)] * z[j]).sum())
            .collect();
        let mut solved = vec![0.0; n];
        ArrayMap::SolveLower { n }.forward(&[l, b].concat(), &mut solved, &mut []);
        for (x, y) in z.iter().zip(&solved) {
            assert!((x - y).abs() < 1e-12);
        }
        let mut out = [0.0; 3];
        ArrayMap::Cholesky { n: 2 }.forward(&[1.0, 2.0, 1.0], &mut out, &mut []);
        assert!(out.iter().all(|x| x.is_nan()), "indefinite: {out:?}");
    }

    /// `y' (A + I)^-1 y` through the eigendecomposition of `A = u u' + I / 2`, whose
    /// eigenvalue `1 / 2` is repeated, differentiated with respect to `u`.
    #[test]
    fn eigen_derivative_survives_repeated_eigenvalues() {
        let n = 6;
        let mut a = vec![0.0; packed(n, 0)];
        let u = normals(n, 3);
        for i in 0..n {
            for j in 0..=i {
                a[packed(i, j)] = u[i] * u[j] + if i == j { 0.5 } else { 0.0 };
            }
        }
        let y = normals(n, 4);
        let map = ArrayMap::Eigen { n };
        let (mut out, mut work) = (vec![0.0; map.n_out()], vec![0.0; map.n_work()]);
        map.forward(&a, &mut out, &mut work);
        let (w, v) = out.split_at(n);
        // f = sum_k (v_k'y)^2 / (w_k + 1); solution x = (A + I)^-1 y; df/dA = -x x'.
        let mut g = vec![0.0; map.n_out()];
        let mut x = vec![0.0; n];
        for k in 0..n {
            let vk = &v[k * n..][..n];
            let p = simd::dot(vk, &y);
            g[k] = -p * p / (w[k] + 1.0).powi(2);
            for i in 0..n {
                g[n + k * n + i] = 2.0 * p * y[i] / (w[k] + 1.0);
                x[i] += p * vk[i] / (w[k] + 1.0);
            }
        }
        let mut grad = vec![0.0; a.len()];
        map.vjp(&a, &out, &mut work, &mut g, &mut grad);
        for i in 0..n {
            // dA = du u' + u du' reaches each off-diagonal entry once, the diagonal twice.
            let got: f64 = (0..n)
                .map(|j| grad[packed(i.max(j), i.min(j))] * u[j] * if i == j { 2.0 } else { 1.0 })
                .sum();
            let want = -2.0 * x[i] * simd::dot(&x, &u);
            assert!((got - want).abs() < 1e-12, "{i}: {got} vs {want}");
        }
    }
}

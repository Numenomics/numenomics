//! Array-valued operations of a [`Program`](crate::program::Program): matrix factorizations,
//! products and initial value problems, each with its vector-Jacobian product.
//!
//! Matrices are column-major. Symmetric and lower triangular ones are passed as their lower
//! triangle packed by rows, `(i, j)` at [`packed`]`(i, j)`. A map that is undefined at its
//! arguments fills its output with NaN, which makes the density reject the point.

use numenomics_core::dense::{gemm_add, symmetric_eigen, transpose};
use numenomics_core::{simd, vmath};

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
    /// Row-wise `log_sum_exp`: `rows` contiguous rows of length `cols`, producing `rows`
    /// outputs `lse[i] = m_i + ln(sum_j exp(x[i, j] - m_i))`.
    LogSumExpRows { rows: usize, cols: usize },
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
            Self::LogSumExpRows { rows, cols } => *rows * *cols,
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
            Self::LogSumExpRows { rows, .. } => *rows,
            Self::Rk45(ode) => ode.n_out(),
        }
    }

    /// Length of the buffer that carries intermediate results from [`Self::forward`] to
    /// [`Self::vjp`].
    pub(crate) const fn n_work(&self) -> usize {
        match self {
            Self::Eigen { n } => 3 * *n * *n + 2 * *n,
            #[cfg(feature = "faer")]
            Self::MatMul { .. } => 0,
            #[cfg(not(feature = "faer"))]
            Self::MatMul { r, k, c, .. } => (*r + *c) * *k,
            Self::LogSumExpRows { rows, cols } if *cols >= 2 => *rows * *cols,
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
                matmul_forward(*r, *k, *c, a, b, out);
                true
            }
            Self::ConstMatMul { m, c } => {
                matmul_forward(m.rows, m.cols, *c, &m.x, x, out);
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
            Self::LogSumExpRows { rows, cols } => {
                log_sum_exp_rows_forward(*rows, *cols, x, out, work);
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
                matmul_vjp(r, k, c, *active, a, b, work, g_out, g_a, g_b);
            }
            Self::ConstMatMul { m, c } => const_matmul_vjp(m, *c, g_out, g_in),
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
            Self::LogSumExpRows { rows, cols } => {
                log_sum_exp_rows_vjp(*rows, *cols, work, g_out, g_in);
            }
            Self::Rk45(ode) => ode.vjp(work, g_out, g_in),
        }
    }
}

/// Column-major matrix product `out = A B`, `A` of shape `r x k`, `B` of shape `k x c`.
fn matmul_forward(r: usize, k: usize, c: usize, a: &[f64], b: &[f64], out: &mut [f64]) {
    if r == 0 || c == 0 {
        return;
    }
    if k == 0 {
        out.fill(0.0);
        return;
    }
    if r == 1 {
        for (o, col) in out.iter_mut().zip(b.chunks_exact(k)) {
            *o = simd::dot(a, col);
        }
        return;
    }
    if c == 1 {
        out.fill(0.0);
        gemm_add((r, k, 1), a, b, out);
        return;
    }
    #[cfg(feature = "faer")]
    {
        let a_mat = faer::MatRef::from_column_major_slice(a, r, k);
        let b_mat = faer::MatRef::from_column_major_slice(b, k, c);
        let out_mat = faer::MatMut::from_column_major_slice_mut(out, r, c);
        faer::linalg::matmul::matmul(
            out_mat,
            faer::Accum::Replace,
            a_mat,
            b_mat,
            1.0,
            faer::Par::Seq,
        );
    }
    #[cfg(not(feature = "faer"))]
    {
        out.fill(0.0);
        gemm_add((r, k, c), a, b, out);
    }
}

/// Column-major VJP of `out = A B`: `g_a += g_out B'`, `g_b += A' g_out`.
#[allow(clippy::too_many_arguments)]
fn matmul_vjp(
    r: usize,
    k: usize,
    c: usize,
    active: [bool; 2],
    a: &[f64],
    b: &[f64],
    work: &mut [f64],
    g_out: &[f64],
    g_a: &mut [f64],
    g_b: &mut [f64],
) {
    if r == 0 || k == 0 || c == 0 {
        return;
    }
    if c == 1 {
        if active[0] {
            for (col, &bl) in g_a.chunks_exact_mut(r).zip(b) {
                simd::axpy(col, bl, g_out);
            }
        }
        if active[1] {
            for (gb, col) in g_b.iter_mut().zip(a.chunks_exact(r)) {
                *gb += simd::dot(col, g_out);
            }
        }
        return;
    }
    if r == 1 {
        if active[0] {
            for (&gj, col) in g_out.iter().zip(b.chunks_exact(k)) {
                simd::axpy(g_a, gj, col);
            }
        }
        if active[1] {
            for (col, &gj) in g_b.chunks_exact_mut(k).zip(g_out) {
                simd::axpy(col, gj, a);
            }
        }
        return;
    }
    #[cfg(feature = "faer")]
    {
        let _ = work;
        let g_out_mat = faer::MatRef::from_column_major_slice(g_out, r, c);
        if active[0] {
            let b_mat = faer::MatRef::from_column_major_slice(b, k, c);
            let g_a_mat = faer::MatMut::from_column_major_slice_mut(g_a, r, k);
            faer::linalg::matmul::matmul(
                g_a_mat,
                faer::Accum::Add,
                g_out_mat,
                b_mat.transpose(),
                1.0,
                faer::Par::Seq,
            );
        }
        if active[1] {
            let a_mat = faer::MatRef::from_column_major_slice(a, r, k);
            let g_b_mat = faer::MatMut::from_column_major_slice_mut(g_b, k, c);
            faer::linalg::matmul::matmul(
                g_b_mat,
                faer::Accum::Add,
                a_mat.transpose(),
                g_out_mat,
                1.0,
                faer::Par::Seq,
            );
        }
    }
    #[cfg(not(feature = "faer"))]
    {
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
}

/// Column-major VJP of `out = X B`: `g_in += X' g_out`.
fn const_matmul_vjp(m: &ConstMatrix, c: usize, g_out: &[f64], g_in: &mut [f64]) {
    if m.rows == 0 || m.cols == 0 || c == 0 {
        return;
    }
    if c == 1 {
        for (gi, col) in g_in.iter_mut().zip(m.x.chunks_exact(m.rows)) {
            *gi += simd::dot(col, g_out);
        }
        return;
    }
    #[cfg(feature = "faer")]
    {
        let x_mat = faer::MatRef::from_column_major_slice(&m.x, m.rows, m.cols);
        let g_out_mat = faer::MatRef::from_column_major_slice(g_out, m.rows, c);
        let g_in_mat = faer::MatMut::from_column_major_slice_mut(g_in, m.cols, c);
        faer::linalg::matmul::matmul(
            g_in_mat,
            faer::Accum::Add,
            x_mat.transpose(),
            g_out_mat,
            1.0,
            faer::Par::Seq,
        );
    }
    #[cfg(not(feature = "faer"))]
    gemm_add((m.cols, m.rows, c), &m.xt, g_out, g_in);
}

#[inline]
fn row_max_nan_propagating(row: &[f64]) -> f64 {
    let mut m = row[0];
    for &v in &row[1..] {
        if v.is_nan() || v > m {
            m = v;
        }
    }
    m
}

/// Row-wise `lse[i] = m_i + ln(sum_j exp(x[i, j] - m_i))` with batched AVX2+FMA `vmath::exp`
/// and `vmath::ln`. Caches normalized softmax weights `exp(x[i, j] - m_i) / sum_i` in `work`
/// so the reverse pass needs zero exponentials (and still uses ~44% less aux memory than
/// `cols - 1` sequential `LogAddExp` passes).
fn log_sum_exp_rows_forward(
    rows: usize,
    cols: usize,
    x: &[f64],
    out: &mut [f64],
    work: &mut [f64],
) {
    if rows == 0 {
        return;
    }
    if cols == 0 {
        out.fill(f64::NEG_INFINITY);
        return;
    }
    if cols == 1 {
        out.copy_from_slice(x);
        return;
    }
    const BUF: usize = 1024;
    let mut shifted = [0.0_f64; BUF];
    if cols <= BUF {
        let rows_per_batch = (BUF / cols).max(1);
        // `cols >= 2` implies `rows_per_batch <= BUF / 2`.
        let mut maxes = [0.0_f64; BUF / 2];
        let mut sums = [0.0_f64; BUF / 2];
        let mut ln_sums = [0.0_f64; BUF / 2];
        for ((row_chunk, out_chunk), work_chunk) in x
            .chunks(rows_per_batch * cols)
            .zip(out.chunks_mut(rows_per_batch))
            .zip(work.chunks_mut(rows_per_batch * cols))
        {
            let nr = out_chunk.len();
            let mut all_finite = true;
            for r in 0..nr {
                let row = &row_chunk[r * cols..(r + 1) * cols];
                let m = row_max_nan_propagating(row);
                maxes[r] = m;
                all_finite &= m.is_finite();
            }
            if all_finite {
                let total = nr * cols;
                for r in 0..nr {
                    let m = maxes[r];
                    let row = &row_chunk[r * cols..(r + 1) * cols];
                    let dst = &mut shifted[r * cols..(r + 1) * cols];
                    for (d, &v) in dst.iter_mut().zip(row) {
                        *d = v - m;
                    }
                }
                vmath::exp(&shifted[..total], &mut work_chunk[..total]);
                for r in 0..nr {
                    let w_row = &mut work_chunk[r * cols..(r + 1) * cols];
                    let sum: f64 = w_row.iter().sum();
                    sums[r] = sum;
                    let inv = 1.0 / sum;
                    for p in w_row {
                        *p *= inv;
                    }
                }
                vmath::ln(&sums[..nr], &mut ln_sums[..nr]);
                for r in 0..nr {
                    out_chunk[r] = maxes[r] + ln_sums[r];
                }
            } else {
                for r in 0..nr {
                    let m = maxes[r];
                    let w_row = &mut work_chunk[r * cols..(r + 1) * cols];
                    if m.is_finite() {
                        let row = &row_chunk[r * cols..(r + 1) * cols];
                        for (d, &v) in shifted[..cols].iter_mut().zip(row) {
                            *d = v - m;
                        }
                        vmath::exp(&shifted[..cols], w_row);
                        let sum: f64 = w_row.iter().sum();
                        let inv = 1.0 / sum;
                        for p in w_row {
                            *p *= inv;
                        }
                        out_chunk[r] = m + sum.ln();
                    } else if m == f64::NEG_INFINITY {
                        w_row.fill(0.0);
                        out_chunk[r] = f64::NEG_INFINITY;
                    } else {
                        w_row.fill(f64::NAN);
                        out_chunk[r] = m;
                    }
                }
            }
        }
    } else {
        for ((row, o), w_row) in x
            .chunks_exact(cols)
            .zip(out.iter_mut())
            .zip(work.chunks_exact_mut(cols))
        {
            let m = row_max_nan_propagating(row);
            if !m.is_finite() {
                if m == f64::NEG_INFINITY {
                    w_row.fill(0.0);
                } else {
                    w_row.fill(f64::NAN);
                }
                *o = m;
                continue;
            }
            let mut sum = 0.0_f64;
            for (chunk, w_chunk) in row.chunks(BUF).zip(w_row.chunks_mut(BUF)) {
                let k = chunk.len();
                for (s, &v) in shifted[..k].iter_mut().zip(chunk) {
                    *s = v - m;
                }
                vmath::exp(&shifted[..k], w_chunk);
                sum += w_chunk.iter().sum::<f64>();
            }
            let inv = 1.0 / sum;
            for p in w_row {
                *p *= inv;
            }
            *o = m + sum.ln();
        }
    }
}

/// VJP of [`log_sum_exp_rows_forward`]: `g_in[i, j] += g_out[i] * softmax[i, j]`.
fn log_sum_exp_rows_vjp(rows: usize, cols: usize, work: &[f64], g_out: &[f64], g_in: &mut [f64]) {
    if rows == 0 || cols == 0 {
        return;
    }
    if cols == 1 {
        for (gi, &go) in g_in.iter_mut().zip(g_out) {
            *gi += go;
        }
        return;
    }
    if cols >= 16 {
        for ((&g, w_row), g_row) in g_out
            .iter()
            .zip(work.chunks_exact(cols))
            .zip(g_in.chunks_exact_mut(cols))
        {
            if g != 0.0 {
                simd::axpy(g_row, g, w_row);
            }
        }
    } else {
        for ((&g, w_row), g_row) in g_out
            .iter()
            .zip(work.chunks_exact(cols))
            .zip(g_in.chunks_exact_mut(cols))
        {
            if g != 0.0 {
                for (gx, &p) in g_row.iter_mut().zip(w_row) {
                    *gx += g * p;
                }
            }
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

//! Emissions that are sums of weighted squares of functions linear in the data.

use crate::vmath::madd;

/// Entries that are computed together.
const N: usize = 4;

/// Maximum number of linear-form columns kept in stack registers across rows.
const STACK_COLS: usize = 4;

/// `intercept[w] + offset[r][w] + sum_m columns[m][r][w] slope_m[w]` for every row `r` and entry
/// `w` of a row; the intercept and the slopes are parameters.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Form {
    /// By row; `None` if zero.
    pub offset: Option<Vec<f64>>,
    /// Each by row.
    pub columns: Vec<Vec<f64>>,
}

/// Log densities `linear + sum_q weight_q square_q^2`, by row, where every entry of a row has
/// parameters of its own.
///
/// This covers normal emissions whose mean is linear in the data, such as autoregressions, and
/// exponential families whose parameters do not change over time.
///
/// The arguments are, each with one value per entry of a row: intercept and slopes of the linear
/// form, then weight, intercept and slopes of each square.
#[derive(Clone, Debug, PartialEq)]
pub struct Emissions {
    rows: usize,
    width: usize,
    linear: Form,
    squares: Vec<Form>,
}

impl Emissions {
    /// Describe emissions of `rows` rows of `width` entries.
    ///
    /// # Panics
    /// Panics if some data has a different length.
    #[must_use]
    pub fn new(rows: usize, width: usize, linear: Form, squares: Vec<Form>) -> Self {
        for f in squares.iter().chain([&linear]) {
            let mut data = f.columns.iter().chain(&f.offset);
            assert!(data.all(|x| x.len() == rows * width));
        }
        Self {
            rows,
            width,
            linear,
            squares,
        }
    }

    pub(super) const fn shape(&self) -> (usize, usize) {
        (self.rows, self.width)
    }

    pub(super) const fn n_in(&self) -> usize {
        let mut n = 1 + self.linear.columns.len();
        let mut q = 0;
        while q < self.squares.len() {
            n += 2 + self.squares.as_slice()[q].columns.len();
            q += 1;
        }
        n * self.width
    }

    /// The values of the squared forms are kept.
    pub(super) const fn n_work(&self) -> usize {
        self.squares.len() * self.rows * self.width
    }

    #[inline(always)]
    pub(super) fn forward<const FMA: bool>(&self, x: &[f64], out: &mut [f64], work: &mut [f64]) {
        let w = self.width;
        let whole = w - w % N;
        for at in (0..whole).step_by(N) {
            self.forward_chunk::<FMA, N>(x, out, work, at);
        }
        for at in whole..w {
            self.forward_chunk::<FMA, 1>(x, out, work, at);
        }
    }

    /// Evaluates `N` adjacent entries across all rows, keeping their parameters in registers.
    #[inline(always)]
    fn forward_chunk<const FMA: bool, const N: usize>(
        &self,
        x: &[f64],
        out: &mut [f64],
        work: &mut [f64],
        at: usize,
    ) {
        let w = self.width;
        let size = self.rows * w;
        // Fast path for a single Gaussian/AR(1) square with constant linear intercept.
        if self.linear.offset.is_none()
            && self.linear.columns.is_empty()
            && self.squares.len() == 1
            && self.squares[0].columns.len() <= STACK_COLS
        {
            let form = &self.squares[0];
            let lin_int = load::<N>(x, at);
            let weight = load::<N>(x, w + at);
            let sq_int = load::<N>(x, 2 * w + at);
            let ncols = form.columns.len();
            let mut slopes = [[0.0; N]; STACK_COLS];
            for (m, slope) in slopes.iter_mut().enumerate().take(ncols) {
                *slope = load::<N>(x, (3 + m) * w + at);
            }
            for r in 0..self.rows {
                let n = r * w + at;
                let mut v = sq_int;
                if let Some(offset) = &form.offset {
                    let c = load::<N>(offset, n);
                    for i in 0..N {
                        v[i] += c[i];
                    }
                }
                for m in 0..ncols {
                    let c = load::<N>(&form.columns[m], n);
                    for i in 0..N {
                        v[i] = madd::<FMA>(c[i], slopes[m][i], v[i]);
                    }
                }
                let sum: [f64; N] =
                    core::array::from_fn(|i| madd::<FMA>(weight[i] * v[i], v[i], lin_int[i]));
                work[n..][..N].copy_from_slice(&v);
                out[n..][..N].copy_from_slice(&sum);
            }
            return;
        }

        self.linear
            .eval_rows::<FMA, N>(x, self.rows, w, at, |n, v| {
                out[n..][..N].copy_from_slice(&v);
            });
        let mut param = (1 + self.linear.columns.len()) * w;
        for (q, form) in self.squares.iter().enumerate() {
            let weight = load::<N>(x, param + at);
            param += w;
            let q_off = q * size;
            form.eval_rows::<FMA, N>(&x[param..], self.rows, w, at, |n, v| {
                work[q_off + n..][..N].copy_from_slice(&v);
                let dst = &mut out[n..][..N];
                for i in 0..N {
                    dst[i] = madd::<FMA>(weight[i] * v[i], v[i], dst[i]);
                }
            });
            param += (1 + form.columns.len()) * w;
        }
    }

    /// Adds the vector-Jacobian product with `g` to `g_in`.
    #[inline(always)]
    pub(super) fn vjp<const FMA: bool>(
        &self,
        x: &[f64],
        work: &[f64],
        g: &[f64],
        g_in: &mut [f64],
    ) {
        let w = self.width;
        let whole = w - w % N;
        for at in (0..whole).step_by(N) {
            self.vjp_chunk::<FMA, N>(x, work, g, g_in, at);
        }
        for at in whole..w {
            self.vjp_chunk::<FMA, 1>(x, work, g, g_in, at);
        }
    }

    /// Accumulates gradients for `N` adjacent entries across all rows in registers, writing `g_in`
    /// once per parameter.
    #[inline(always)]
    fn vjp_chunk<const FMA: bool, const N: usize>(
        &self,
        x: &[f64],
        work: &[f64],
        g: &[f64],
        g_in: &mut [f64],
        at: usize,
    ) {
        let w = self.width;
        let size = self.rows * w;
        // Fast path for a single Gaussian/AR(1) square with constant linear intercept.
        if self.linear.columns.is_empty()
            && self.squares.len() == 1
            && self.squares[0].columns.len() <= STACK_COLS
        {
            let form = &self.squares[0];
            let weight = load::<N>(x, w + at);
            let two_w: [f64; N] = core::array::from_fn(|i| 2.0 * weight[i]);
            let ncols = form.columns.len();
            let mut g_linear = [0.0; N];
            let mut g_weight = [0.0; N];
            let mut g_int = [0.0; N];
            let mut g_slopes = [[0.0; N]; STACK_COLS];
            for r in 0..self.rows {
                let n = r * w + at;
                let gr = load::<N>(g, n);
                let v = load::<N>(work, n);
                for i in 0..N {
                    g_linear[i] += gr[i];
                    let gv = gr[i] * v[i];
                    g_weight[i] = madd::<FMA>(gv, v[i], g_weight[i]);
                    let d = gv * two_w[i];
                    g_int[i] += d;
                    for m in 0..ncols {
                        g_slopes[m][i] = madd::<FMA>(d, form.columns[m][n + i], g_slopes[m][i]);
                    }
                }
            }
            add_into(&mut g_in[at..][..N], g_linear);
            add_into(&mut g_in[w + at..][..N], g_weight);
            add_into(&mut g_in[2 * w + at..][..N], g_int);
            for m in 0..ncols {
                add_into(&mut g_in[(3 + m) * w + at..][..N], g_slopes[m]);
            }
            return;
        }

        self.linear
            .add_vjp_rows::<FMA, N>(g, g_in, self.rows, w, at);
        let mut param = (1 + self.linear.columns.len()) * w;
        for (q, form) in self.squares.iter().enumerate() {
            let weight = load::<N>(x, param + at);
            let two_w: [f64; N] = core::array::from_fn(|i| 2.0 * weight[i]);
            let q_off = q * size;
            let mut g_weight = [0.0; N];
            let mut g_int = [0.0; N];
            let ncols = form.columns.len();
            if ncols <= STACK_COLS {
                let mut g_slopes = [[0.0; N]; STACK_COLS];
                for r in 0..self.rows {
                    let n = r * w + at;
                    let gr = load::<N>(g, n);
                    let v = load::<N>(work, q_off + n);
                    for i in 0..N {
                        let gv = gr[i] * v[i];
                        g_weight[i] = madd::<FMA>(gv, v[i], g_weight[i]);
                        let d = gv * two_w[i];
                        g_int[i] += d;
                        for m in 0..ncols {
                            g_slopes[m][i] = madd::<FMA>(d, form.columns[m][n + i], g_slopes[m][i]);
                        }
                    }
                }
                add_into(&mut g_in[param + at..][..N], g_weight);
                param += w;
                add_into(&mut g_in[param + at..][..N], g_int);
                for m in 0..ncols {
                    add_into(&mut g_in[param + (m + 1) * w + at..][..N], g_slopes[m]);
                }
            } else {
                for r in 0..self.rows {
                    let n = r * w + at;
                    let gr = load::<N>(g, n);
                    let v = load::<N>(work, q_off + n);
                    let gv: [f64; N] = core::array::from_fn(|i| gr[i] * v[i]);
                    for i in 0..N {
                        g_weight[i] = madd::<FMA>(gv[i], v[i], g_weight[i]);
                    }
                    let d: [f64; N] = core::array::from_fn(|i| gv[i] * two_w[i]);
                    for i in 0..N {
                        g_int[i] += d[i];
                    }
                    for (m, col) in form.columns.iter().enumerate() {
                        add_product::<FMA, N>(
                            &mut g_in[param + w..],
                            (m + 1) * w + at,
                            d,
                            load(col, n),
                        );
                    }
                }
                add_into(&mut g_in[param + at..][..N], g_weight);
                param += w;
                add_into(&mut g_in[param + at..][..N], g_int);
            }
            param += (1 + ncols) * w;
        }
    }
}

impl Form {
    #[inline(always)]
    fn eval_rows<const FMA: bool, const N: usize>(
        &self,
        param: &[f64],
        rows: usize,
        width: usize,
        at: usize,
        mut emit: impl FnMut(usize, [f64; N]),
    ) {
        let intercept = load::<N>(param, at);
        let ncols = self.columns.len();
        if ncols <= STACK_COLS {
            let mut slopes = [[0.0; N]; STACK_COLS];
            for (m, slope) in slopes.iter_mut().enumerate().take(ncols) {
                *slope = load::<N>(param, (m + 1) * width + at);
            }
            for r in 0..rows {
                let n = r * width + at;
                let mut v = intercept;
                if let Some(offset) = &self.offset {
                    let c = load::<N>(offset, n);
                    for i in 0..N {
                        v[i] += c[i];
                    }
                }
                for m in 0..ncols {
                    let c = load::<N>(&self.columns[m], n);
                    for i in 0..N {
                        v[i] = madd::<FMA>(c[i], slopes[m][i], v[i]);
                    }
                }
                emit(n, v);
            }
        } else {
            for r in 0..rows {
                let n = r * width + at;
                let mut v = intercept;
                if let Some(offset) = &self.offset {
                    let c = load::<N>(offset, n);
                    for i in 0..N {
                        v[i] += c[i];
                    }
                }
                for (m, column) in self.columns.iter().enumerate() {
                    let c = load::<N>(column, n);
                    let k = load::<N>(param, (m + 1) * width + at);
                    for i in 0..N {
                        v[i] = madd::<FMA>(c[i], k[i], v[i]);
                    }
                }
                emit(n, v);
            }
        }
    }

    #[inline(always)]
    fn add_vjp_rows<const FMA: bool, const N: usize>(
        &self,
        g: &[f64],
        g_param: &mut [f64],
        rows: usize,
        width: usize,
        at: usize,
    ) {
        let mut g_int = [0.0; N];
        let ncols = self.columns.len();
        if ncols <= STACK_COLS {
            let mut g_slopes = [[0.0; N]; STACK_COLS];
            for r in 0..rows {
                let n = r * width + at;
                let gr = load::<N>(g, n);
                for i in 0..N {
                    g_int[i] += gr[i];
                    for m in 0..ncols {
                        g_slopes[m][i] = madd::<FMA>(gr[i], self.columns[m][n + i], g_slopes[m][i]);
                    }
                }
            }
            add_into(&mut g_param[at..][..N], g_int);
            for m in 0..ncols {
                add_into(&mut g_param[(m + 1) * width + at..][..N], g_slopes[m]);
            }
        } else {
            for r in 0..rows {
                let n = r * width + at;
                let gr = load::<N>(g, n);
                for i in 0..N {
                    g_int[i] += gr[i];
                }
                for (m, column) in self.columns.iter().enumerate() {
                    add_product::<FMA, N>(g_param, (m + 1) * width + at, gr, load(column, n));
                }
            }
            add_into(&mut g_param[at..][..N], g_int);
        }
    }
}

#[inline(always)]
fn load<const N: usize>(x: &[f64], at: usize) -> [f64; N] {
    let mut v = [0.0; N];
    v.copy_from_slice(&x[at..at + N]);
    v
}

#[inline(always)]
fn add_into<const N: usize>(dst: &mut [f64], src: [f64; N]) {
    for (d, s) in dst.iter_mut().zip(src) {
        *d += s;
    }
}

/// `x[at + i] += a[i] b[i]`.
#[inline(always)]
fn add_product<const FMA: bool, const N: usize>(
    x: &mut [f64],
    at: usize,
    a: [f64; N],
    b: [f64; N],
) {
    for ((x, a), b) in x[at..][..N].iter_mut().zip(a).zip(b) {
        *x = madd::<FMA>(a, b, *x);
    }
}

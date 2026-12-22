//! Dense kernels for the small matrices inside statistical models (a few to a few hundred rows):
//! matrix products and the symmetric eigendecomposition.
//!
//! Matrices are column-major. As in [`vmath`](crate::vmath), each kernel is compiled a second
//! time for AVX2 + FMA and selected at runtime on `x86_64`.

#![allow(clippy::inline_always, clippy::many_single_char_names)]

use crate::vmath::madd;

/// Run `$imp::<FMA>(args)` in the widest build the CPU supports.
macro_rules! widest {
    ($imp:ident($($arg:ident: $ty:ty),*) $(-> $ret:ty)?) => {{
        #[cfg(target_arch = "x86_64")]
        {
            #[target_feature(enable = "avx2,fma")]
            fn wide($($arg: $ty),*) $(-> $ret)? {
                $imp::<true>($($arg),*)
            }
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                // SAFETY: AVX2 and FMA were just detected on this CPU.
                return unsafe { wide($($arg),*) };
            }
        }
        $imp::<false>($($arg),*)
    }};
}

/// `out += A B` for `A` of shape `r x k` and `B` of shape `k x c`.
///
/// # Panics
/// Panics if a slice does not match its shape.
pub fn gemm_add((r, k, c): (usize, usize, usize), a: &[f64], b: &[f64], out: &mut [f64]) {
    assert_eq!((a.len(), b.len(), out.len()), (r * k, k * c, r * c));
    if r == 0 || k == 0 {
        return;
    }
    widest!(gemm_loop(r: usize, k: usize, a: &[f64], b: &[f64], out: &mut [f64]));
}

#[inline(always)]
fn gemm_loop<const FMA: bool>(r: usize, k: usize, a: &[f64], b: &[f64], out: &mut [f64]) {
    for (out, b) in out.chunks_exact_mut(r).zip(b.chunks_exact(k)) {
        // Four columns per pass keep `out` in registers for most of the arithmetic.
        let (b4, b1) = b.as_chunks::<4>();
        let (a4, a1) = a.split_at(4 * r * b4.len());
        for (a, &[p, q, s, t]) in a4.chunks_exact(4 * r).zip(b4) {
            let (a0, a) = a.split_at(r);
            let (a1, a) = a.split_at(r);
            let (a2, a3) = a.split_at(r);
            for ((((o, &x), &y), &z), &w) in out.iter_mut().zip(a0).zip(a1).zip(a2).zip(a3) {
                let v = madd::<FMA>(x, p, *o);
                let v = madd::<FMA>(y, q, v);
                let v = madd::<FMA>(z, s, v);
                *o = madd::<FMA>(w, t, v);
            }
        }
        for (a, &p) in a1.chunks_exact(r).zip(b1) {
            axpy::<FMA>(out, p, a);
        }
    }
}

/// Write the transpose of the `r x c` matrix `a` to `out`.
///
/// # Panics
/// Panics if a slice does not have `r * c` elements.
pub fn transpose(r: usize, c: usize, a: &[f64], out: &mut [f64]) {
    assert_eq!((a.len(), out.len()), (r * c, r * c));
    for (j, col) in a.chunks_exact(r.max(1)).enumerate() {
        for (i, &x) in col.iter().enumerate() {
            out[j + c * i] = x;
        }
    }
}

/// Eigendecomposition `A = V diag(w) V'` of a symmetric `n x n` matrix, eigenvalues ascending.
///
/// `a` holds the full matrix and is destroyed; the eigenvectors are the columns of `v`. The
/// sign of an eigenvector, and the basis of a repeated eigenvalue, are arbitrary. Returns
/// `false`, with unspecified outputs, if the matrix is not finite or the iteration stalls.
///
/// # Panics
/// Panics if `a` or `v` do not have `n * n` elements, `w` not `n`, or `work` not `2 * n`.
pub fn symmetric_eigen(a: &mut [f64], w: &mut [f64], v: &mut [f64], work: &mut [f64]) -> bool {
    let n = w.len();
    assert_eq!((a.len(), v.len(), work.len()), (n * n, n * n, 2 * n));
    widest!(eigen_loop(a: &mut [f64], w: &mut [f64], v: &mut [f64], work: &mut [f64]) -> bool)
}

#[inline(always)]
fn dot<const FMA: bool>(a: &[f64], b: &[f64]) -> f64 {
    let ((a4, a1), (b4, b1)) = (a.as_chunks::<4>(), b.as_chunks::<4>());
    let mut acc = [0.0; 4];
    for (x, y) in a4.iter().zip(b4) {
        for l in 0..4 {
            acc[l] = madd::<FMA>(x[l], y[l], acc[l]);
        }
    }
    let tail: f64 = a1.iter().zip(b1).map(|(x, y)| x * y).sum();
    acc.iter().sum::<f64>() + tail
}

#[inline(always)]
fn axpy<const FMA: bool>(dst: &mut [f64], k: f64, x: &[f64]) {
    for (d, &x) in dst.iter_mut().zip(x) {
        *d = madd::<FMA>(x, k, *d);
    }
}

#[inline(always)]
fn eigen_loop<const FMA: bool>(
    a: &mut [f64],
    d: &mut [f64],
    v: &mut [f64],
    work: &mut [f64],
) -> bool {
    let n = d.len();
    // A scaled matrix cannot overflow in the squared norms below.
    let scale = a.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    if !a.iter().all(|x| x.is_finite()) {
        return false;
    }
    v.fill(0.0);
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    if scale == 0.0 {
        d.fill(0.0);
        return true;
    }
    for x in a.iter_mut() {
        *x /= scale;
    }
    let (e, tau) = work.split_at_mut(n);
    tridiagonalize::<FMA>(a, d, e, tau);
    // Accumulate the reflectors, last one first, so each acts on the trailing block only.
    for k in (0..n.saturating_sub(2)).rev() {
        let h = &a[k * n + k + 1..(k + 1) * n];
        for col in v.chunks_exact_mut(n).skip(k + 1) {
            let col = &mut col[k + 1..];
            axpy::<FMA>(col, -tau[k] * dot::<FMA>(h, col), h);
        }
    }
    if !implicit_ql::<FMA>(d, e, v) {
        return false;
    }
    for x in d.iter_mut() {
        *x *= scale;
    }
    // Selection sort: `n` column swaps at most.
    for i in 0..n {
        let k = (i..n).fold(i, |k, j| if d[j] < d[k] { j } else { k });
        if k != i {
            d.swap(i, k);
            let (left, right) = v.split_at_mut(k * n);
            left[i * n..(i + 1) * n].swap_with_slice(&mut right[..n]);
        }
    }
    true
}

/// Reduce the symmetric `a` to tridiagonal form with diagonal `d` and off-diagonal
/// `e[..n - 1]`. Reflector `k` is `I - tau[k] h h'` with `h` left in column `k` below the
/// diagonal.
#[inline(always)]
fn tridiagonalize<const FMA: bool>(a: &mut [f64], d: &mut [f64], e: &mut [f64], tau: &mut [f64]) {
    let n = d.len();
    e.fill(0.0);
    for k in 0..n {
        d[k] = a[k * n + k];
        if k + 2 > n {
            break;
        }
        let (done, rest) = a.split_at_mut((k + 1) * n);
        let h = &mut done[k * n + k + 1..];
        let head = h[0];
        let tail_sq = dot::<FMA>(&h[1..], &h[1..]);
        if tail_sq == 0.0 {
            (e[k], tau[k]) = (head, 0.0);
            continue;
        }
        let norm = (head * head + tail_sq).sqrt();
        let alpha = if head > 0.0 { -norm } else { norm };
        h[0] = head - alpha;
        e[k] = alpha;
        tau[k] = 1.0 / (alpha * (alpha - head));
        // p = tau A h and w = p - (tau p'h / 2) h turn the update into A -= h w' + w h'.
        let m = n - k - 1;
        let p = &mut d[k + 1..];
        p.fill(0.0);
        for (j, &hj) in h.iter().enumerate() {
            axpy::<FMA>(p, tau[k] * hj, &rest[j * n + k + 1..][..m]);
        }
        let shift = -0.5 * tau[k] * dot::<FMA>(p, h);
        axpy::<FMA>(p, shift, h);
        for j in 0..m {
            let col = &mut rest[j * n + k + 1..][..m];
            let (pj, hj) = (p[j], h[j]);
            for ((x, &hi), &pi) in col.iter_mut().zip(&*h).zip(&*p) {
                *x = madd::<FMA>(-hj, pi, madd::<FMA>(-pj, hi, *x));
            }
        }
    }
}

/// Diagonalize the tridiagonal `(d, e)` by implicitly shifted QL, applying the rotations to
/// the columns of `v`. Returns `false` if an eigenvalue does not converge.
#[inline(always)]
fn implicit_ql<const FMA: bool>(d: &mut [f64], e: &mut [f64], v: &mut [f64]) -> bool {
    const MAX_SWEEPS: usize = 60;
    let n = d.len();
    for l in 0..n {
        let mut sweeps = 0;
        loop {
            let small = |m: usize| e[m].abs() <= f64::EPSILON * (d[m].abs() + d[m + 1].abs());
            let m = (l..n - 1).find(|&m| small(m)).unwrap_or(n - 1);
            if m == l {
                break;
            }
            sweeps += 1;
            if sweeps > MAX_SWEEPS {
                return false;
            }
            // Wilkinson shift from the leading 2 x 2 block.
            let g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let r = (g * g + 1.0).sqrt();
            let mut g = d[m] - d[l] + e[l] / (g + if g >= 0.0 { r } else { -r });
            let (mut s, mut c, mut p) = (1.0, 1.0, 0.0);
            let mut split = false;
            for i in (l..m).rev() {
                let (f, b) = (s * e[i], c * e[i]);
                let r = (f * f + g * g).sqrt();
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    split = true;
                    break;
                }
                let inv = 1.0 / r;
                (s, c) = (f * inv, g * inv);
                let g0 = d[i + 1] - p;
                let r = (d[i] - g0) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g0 + p;
                g = c * r - b;
                let (left, right) = v.split_at_mut((i + 1) * n);
                for (x, y) in left[i * n..].iter_mut().zip(&mut right[..n]) {
                    let (vx, vy) = (*x, *y);
                    *y = madd::<FMA>(s, vx, c * vy);
                    *x = madd::<FMA>(c, vx, -s * vy);
                }
            }
            if !split {
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic entries in `(-1, 1)`.
    fn noise(n: usize, seed: u64) -> Vec<f64> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                #[allow(clippy::cast_precision_loss)]
                let x = (s >> 11) as f64;
                x / 4_503_599_627_370_496.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn products_match_the_definition_for_every_shape() {
        for (r, k, c) in [
            (1, 1, 1),
            (3, 4, 2),
            (5, 7, 3),
            (9, 9, 9),
            (4, 0, 2),
            (0, 3, 2),
        ] {
            let (a, b) = (noise(r * k, 1), noise(k * c, 2));
            let start = noise(r * c, 3);
            let (mut wide, mut portable) = (start.clone(), start.clone());
            gemm_add((r, k, c), &a, &b, &mut wide);
            if r > 0 && k > 0 {
                gemm_loop::<false>(r, k, &a, &b, &mut portable);
            }
            for j in 0..c {
                for i in 0..r {
                    let dot: f64 = (0..k).map(|l| a[i + r * l] * b[l + k * j]).sum();
                    for got in [wide[i + r * j], portable[i + r * j]] {
                        assert!((got - start[i + r * j] - dot).abs() < 1e-14);
                    }
                }
            }
        }
    }

    fn check_eigen(n: usize, a: &[f64]) {
        let top = a.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        for wide in [true, false] {
            let (mut w, mut v, mut work) = (vec![0.0; n], vec![0.0; n * n], vec![0.0; 2 * n]);
            let mut m = a.to_vec();
            assert!(if wide {
                symmetric_eigen(&mut m, &mut w, &mut v, &mut work)
            } else {
                eigen_loop::<false>(&mut m, &mut w, &mut v, &mut work)
            });
            assert!(w.windows(2).all(|p| p[0] <= p[1]), "{w:?}");
            for i in 0..n {
                for j in 0..n {
                    let (vi, vj) = (&v[i * n..][..n], &v[j * n..][..n]);
                    let ortho = vi.iter().zip(vj).map(|(x, y)| x * y).sum::<f64>();
                    let unit = if i == j { 1.0 } else { 0.0 };
                    assert!((ortho - unit).abs() < 1e-13, "n={n} {ortho}");
                    let back: f64 = (0..n).map(|k| v[i + n * k] * w[k] * v[j + n * k]).sum();
                    assert!((back - a[i + n * j]).abs() <= 1e-13 * top, "n={n}");
                }
            }
        }
    }

    #[test]
    fn eigendecomposition_reconstructs_the_matrix() {
        for n in [1, 2, 3, 5, 12, 31] {
            let x = noise(n * n, 9);
            let sym: Vec<f64> = (0..n * n)
                .map(|i| 1e3 * (x[i] + x[(i % n) * n + i / n]))
                .collect();
            check_eigen(n, &sym);
        }
    }

    #[test]
    fn eigendecomposition_handles_repeated_and_tiny_eigenvalues() {
        let n = 12;
        check_eigen(n, &vec![0.0; n * n]);
        check_eigen(n, &vec![1e-200; n * n]);
        // A Gaussian kernel: most eigenvalues agree to rounding with the diagonal shift.
        let kernel: Vec<f64> = (0..n * n)
            .map(|i| {
                #[allow(clippy::cast_precision_loss)]
                let d = (i % n) as f64 - (i / n) as f64;
                (-0.01 * d * d).exp() + if d == 0.0 { 1e-5 } else { 0.0 }
            })
            .collect();
        check_eigen(n, &kernel);
        let mut m = vec![f64::NAN; 4];
        assert!(!symmetric_eigen(
            &mut m,
            &mut [0.0; 2],
            &mut [0.0; 4],
            &mut [0.0; 4]
        ));
    }

    #[test]
    fn transpose_swaps_rows_and_columns() {
        let a = noise(6, 4);
        let mut t = vec![0.0; 6];
        transpose(2, 3, &a, &mut t);
        for i in 0..2 {
            for j in 0..3 {
                assert_eq!(t[j + 3 * i].to_bits(), a[i + 2 * j].to_bits());
            }
        }
    }
}

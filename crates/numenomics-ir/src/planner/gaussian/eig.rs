//! Symmetric eigendecomposition (`faer` when enabled, pure-Rust Householder + QL otherwise).

// ---------------------------------------------------------------------------------------
// Symmetric eigendecomposition (faer Par::Seq when enabled, pure-Rust Householder+QL else)
// ---------------------------------------------------------------------------------------

/// Compute `A = Q diag(lam) Q^T` for symmetric `d x d` row-major `a`.
/// Returns `(lam, q_row_major)` where column `k` of `Q` (`q[i * d + k]`) is the eigenvector
/// for `lam[k]`.
pub(super) fn symmetric_evd(a: &[f64], d: usize) -> Option<(Vec<f64>, Vec<f64>)> {
    if d == 0 {
        return Some((Vec::new(), Vec::new()));
    }
    if d == 1 {
        return Some((vec![a[0]], vec![1.0]));
    }
    #[cfg(feature = "faer")]
    {
        use faer::diag::Diag;
        use faer::dyn_stack::{MemBuffer, MemStack};
        use faer::linalg::evd::{ComputeEigenvectors, self_adjoint_evd, self_adjoint_evd_scratch};
        use faer::{Mat, MatRef, Par, Spec};

        // `a` is symmetric, so column-major view of row-major slice equals `a`.
        let a_ref = MatRef::from_column_major_slice(a, d, d);
        let mut u = Mat::<f64>::zeros(d, d);
        let mut s = Diag::<f64>::zeros(d);
        let req =
            self_adjoint_evd_scratch::<f64>(d, ComputeEigenvectors::Yes, Par::Seq, Spec::default());
        let mut mem = MemBuffer::new(req);
        self_adjoint_evd(
            a_ref,
            s.as_mut(),
            Some(u.as_mut()),
            Par::Seq,
            MemStack::new(&mut mem),
            Spec::default(),
        )
        .ok()?;
        let lam: Vec<f64> = (0..d).map(|k| s[k]).collect();
        let mut q = vec![0.0; d * d];
        for i in 0..d {
            for k in 0..d {
                q[i * d + k] = u[(i, k)];
            }
        }
        Some((lam, q))
    }
    #[cfg(not(feature = "faer"))]
    {
        symmetric_evd_householder_ql(a, d)
    }
}

/// Pure-Rust `O(d^3)` Householder tridiagonalization (`tred2`) + implicit QL with Wilkinson
/// shift (`tql2`). Zero `unsafe`, WASM-clean, deterministic.
#[cfg(not(feature = "faer"))]
#[allow(clippy::too_many_lines)]
fn symmetric_evd_householder_ql(a: &[f64], d: usize) -> Option<(Vec<f64>, Vec<f64>)> {
    let mut z = a.to_vec();
    let mut diag = vec![0.0; d];
    let mut sub = vec![0.0; d];

    // Step 1: Householder reduction to symmetric tridiagonal form (`tred2`).
    for i in (1..d).rev() {
        let l = i - 1;
        let mut h = 0.0;
        let mut scale = 0.0;
        if l > 0 {
            for k in 0..=l {
                scale += z[i * d + k].abs();
            }
            if scale == 0.0 {
                sub[i] = z[i * d + l];
            } else {
                for k in 0..=l {
                    z[i * d + k] /= scale;
                    h += z[i * d + k] * z[i * d + k];
                }
                let f = z[i * d + l];
                let g = if f >= 0.0 { -h.sqrt() } else { h.sqrt() };
                sub[i] = scale * g;
                h -= f * g;
                z[i * d + l] = f - g;
                let mut f_acc = 0.0;
                for j in 0..=l {
                    z[j * d + i] = z[i * d + j] / h;
                    let mut g_acc = 0.0;
                    for k in 0..=j {
                        g_acc += z[j * d + k] * z[i * d + k];
                    }
                    for k in (j + 1)..=l {
                        g_acc += z[k * d + j] * z[i * d + k];
                    }
                    sub[j] = g_acc / h;
                    f_acc += sub[j] * z[i * d + j];
                }
                let hh = f_acc / (h + h);
                for j in 0..=l {
                    let f = z[i * d + j];
                    let g = sub[j] - hh * f;
                    sub[j] = g;
                    for k in 0..=j {
                        z[j * d + k] -= f * sub[k] + g * z[i * d + k];
                    }
                }
            }
        } else {
            sub[i] = z[i * d + l];
        }
        diag[i] = h;
    }
    diag[0] = 0.0;
    sub[0] = 0.0;
    // Accumulate orthogonal Householder reflectors into `z`.
    for i in 0..d {
        if diag[i] != 0.0 {
            for j in 0..i {
                let mut g = 0.0;
                for k in 0..i {
                    g += z[i * d + k] * z[k * d + j];
                }
                for k in 0..i {
                    z[k * d + j] -= g * z[k * d + i];
                }
            }
        }
        diag[i] = z[i * d + i];
        z[i * d + i] = 1.0;
        for j in 0..i {
            z[j * d + i] = 0.0;
            z[i * d + j] = 0.0;
        }
    }

    // Step 2: Implicit QL with Wilkinson shift (`tql2`).
    for i in 1..d {
        sub[i - 1] = sub[i];
    }
    sub[d - 1] = 0.0;

    for l in 0..d {
        let mut iter = 0usize;
        loop {
            let mut m = l;
            while m + 1 < d {
                let dd = diag[m].abs() + diag[m + 1].abs();
                if sub[m].abs() <= f64::EPSILON * dd {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            iter += 1;
            if iter > 60 {
                return None;
            }
            let mut g = (diag[l + 1] - diag[l]) / (2.0 * sub[l]);
            let r = g.hypot(1.0);
            g = diag[m] - diag[l] + sub[l] / (g + r.copysign(g));
            let mut s = 1.0;
            let mut c = 1.0;
            let mut p = 0.0;
            for i in (l..m).rev() {
                let f = s * sub[i];
                let b = c * sub[i];
                let r = f.hypot(g);
                sub[i + 1] = r;
                if r == 0.0 {
                    diag[i + 1] -= p;
                    sub[m] = 0.0;
                    break;
                }
                s = f / r;
                c = g / r;
                g = diag[i + 1] - p;
                let r2 = (diag[i] - g) * s + 2.0 * c * b;
                p = s * r2;
                diag[i + 1] = g + p;
                g = c * r2 - b;
                for k in 0..d {
                    let fk = z[k * d + i + 1];
                    z[k * d + i + 1] = s * z[k * d + i] + c * fk;
                    z[k * d + i] = c * z[k * d + i] - s * fk;
                }
            }
            diag[l] -= p;
            sub[l] = g;
            sub[m] = 0.0;
        }
    }
    Some((diag, z))
}

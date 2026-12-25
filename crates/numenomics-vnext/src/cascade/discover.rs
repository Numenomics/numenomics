//! **M1b** — rotation-equivariant staged discovery of the driver subspace of a conditionally
//! independent hierarchy (`MultiDriverCgtt.lean`, Sections 3–4).
//!
//! The model class: in some orthogonal frame `(W_a, F = W_b Q)` the fiber coordinates
//! `y = F^T x` are conditionally independent given the drivers `a = W_a^T x`. Then every
//! Hessian `H(x)` has a **diagonal** transverse block `F^T H(x) F`
//! (`hessian_commutator_transverse_block_of_diagonal`): the transverse blocks of all anchors
//! commute and are diagonalized by one fixed `Q`. Centered Gaussian fibers
//! (`gaussFiberGradY_second_diff_zero`) and non-Gaussian GLMM fibers both satisfy it.
//!
//! * **Stage 0** (`<= 32` gradient evaluations): central-difference Hessian–vector products
//!   along four probes at `x0` and three offsets. A relative variation below
//!   `stage0_rel_tol` means a constant Hessian (a Gaussian): return
//!   [`MultiDriverCgtt::identity`] (`r = 0`).
//! * **Stage 1** (anchors): Lanczos on Richardson finite-difference Hessian–vector products
//!   from `grad(x0)` gives an equivariant orthonormal basis `B` and `H(x0)`; the anchors are
//!   `x0 ± t_k q_k` along the leading Lanczos vectors and their Hessians are assembled from
//!   HVPs along the same `B` (never along coordinate axes, whose truncation errors would break
//!   equivariance). The family is
//!   `{H_0 / ||H_0||} ∪ {(H_k - H_0) / ||H_k - H_0||}`. In 2D the same probes give
//!   the cubic directional derivative, whose zeros are candidate Gaussian fibers.
//! * **Stage 2** (frame): for `r = 0, 1, ...`, Levenberg–Marquardt on the orthogonal group
//!   (Cayley retraction, sparse Jacobian) minimizes the off-diagonal energy of the transverse
//!   blocks over the full frame `V = [W_a, F]` — Grassmann refinement of `W_a` and the pooled
//!   Jacobi diagonalization giving `Q` happen jointly. Hubs grow greedily; the first `r` whose
//!   normalized residual is below `exact_tol` wins. Hub↔fiber swaps then pick, among exact
//!   solutions, the one with the least hub–fiber coupling energy: a centered Gaussian group
//!   admits two exact splittings (`mu` or the group mean as the driver) and the model's own
//!   driver is the one that couples least.
//! * **Fit and certification**: per fiber child a robust (Huber IRLS) two-branch fit of the
//!   log-precision `ln(-f_j^T H f_j)` and of the conditional mean
//!   `y_j + g_j / lambda_j`, then held-out commuting and pulled-back fiber gradient checks.

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::lu::partial_pivoting::factor::{lu_in_place, lu_in_place_scratch};
use faer::linalg::lu::partial_pivoting::solve::{
    solve_in_place as lu_solve_in_place, solve_in_place_scratch as lu_solve_in_place_scratch,
};
use faer::linalg::matmul::matmul as faer_matmul;
use faer::{Accum, Mat, MatMut, MatRef, Par, Spec};

use crate::cascade::cgtt::{
    CgttChild, CgttTarget, MultiDriverCgtt, SCORE_CLAMP, logaddexp, sigmoid,
};
use crate::error::VNextError;
use crate::linalg;
use crate::par::par_map;
use crate::target::Target;

/// Discovery settings.
#[derive(Clone, Debug, PartialEq)]
pub struct DiscoveryConfig {
    /// Stage-0 decline threshold on the relative HVP variation.
    pub stage0_rel_tol: f64,
    /// Length of the three Stage-0 anchor offsets.
    pub stage0_offset: f64,
    /// Finite-difference step for Hessian–vector products (scaled by `1 + |x|_2 / sqrt(d)`).
    pub fd_step: f64,
    /// Lanczos directions spanning the anchors (`2 n + 1` anchors).
    pub n_lanczos: usize,
    /// Anchor offset in curvature units: `t_k = min(anchor_step / sqrt|q^T H q|, anchor_cap)`.
    pub anchor_step: f64,
    /// Cap on the anchor offset length.
    pub anchor_cap: f64,
    /// Largest driver rank tried (default `min(d / 2, 6)`, capped at 3 above 12D).
    pub max_rank: Option<usize>,
    /// Normalized commuting residual below which a splitting is exact.
    pub exact_tol: f64,
    /// Fallback: smallest rank whose residual is below this is returned uncertified.
    pub approx_tol: f64,
    /// Levenberg–Marquardt iterations when screening a candidate hub.
    pub lm_screen_iters: usize,
    /// Levenberg–Marquardt iterations of a full refinement.
    pub lm_full_iters: usize,
    /// Screened candidates refined fully per greedy step.
    pub top_candidates: usize,
    /// Hub↔fiber swaps refined per swap round.
    pub swap_candidates: usize,
    /// Held-out certification threshold on the commuting residual.
    pub certify_tol: f64,
    /// Seed of the Stage-0 probes.
    pub seed: u64,
}

impl Default for DiscoveryConfig {
    fn default() -> Self {
        Self {
            stage0_rel_tol: 1e-6,
            stage0_offset: 1.0,
            fd_step: 1e-3,
            n_lanczos: 8,
            anchor_step: 2.0,
            anchor_cap: 2.0,
            max_rank: None,
            exact_tol: 1e-16,
            approx_tol: 1e-4,
            lm_screen_iters: 6,
            lm_full_iters: 60,
            top_candidates: 2,
            swap_candidates: 6,
            certify_tol: 1e-10,
            seed: 0x0D15_C0DE,
        }
    }
}

/// Outcome of [`discover_conditional_subspace`].
#[derive(Clone, Debug)]
pub struct DiscoveryReport {
    /// Fitted CGTT (identity when Stage 0 declines).
    pub map: MultiDriverCgtt,
    /// Driver rank `r`.
    pub rank: usize,
    /// Driver projector `P = W_a W_a^T` (`d x d`, row-major).
    pub driver_projector: Vec<f64>,
    /// `true` when Stage 0 declined (constant Hessian).
    pub declined_at_stage0: bool,
    /// Gradient evaluations spent by Stage 0.
    pub stage0_grad_evals: usize,
    /// Relative Hessian variation measured by Stage 0.
    pub stage0_relative_variation: f64,
    /// Total gradient evaluations.
    pub grad_evals: usize,
    /// Normalized commuting residual of the selected splitting on the fit anchors.
    pub commuting_residual: f64,
    /// Same residual on held-out anchors.
    pub heldout_residual: f64,
    /// Stage 0 declined or an exact splitting passed held-out and fiber score checks.
    pub certified: bool,
}

struct Counter<'a> {
    target: &'a dyn Target,
    n: usize,
}

impl Counter<'_> {
    fn grad(&mut self, x: &[f64]) -> Result<Vec<f64>, VNextError> {
        self.n += 1;
        let mut g = vec![0.0; x.len()];
        let lp = self.target.log_density_grad(x, &mut g);
        if !lp.is_finite() || g.iter().any(|v| !v.is_finite()) {
            return Err(VNextError::Numerical(
                "subspace discovery evaluated the target outside its support".into(),
            ));
        }
        Ok(g)
    }

    fn pair(&mut self, x: &[f64], v: &[f64], eps: f64) -> Result<(Vec<f64>, Vec<f64>), VNextError> {
        let xp: Vec<f64> = x.iter().zip(v).map(|(a, b)| a + eps * b).collect();
        let xm: Vec<f64> = x.iter().zip(v).map(|(a, b)| a - eps * b).collect();
        Ok((self.grad(&xp)?, self.grad(&xm)?))
    }

    fn hvp(&mut self, x: &[f64], v: &[f64], eps: f64) -> Result<Vec<f64>, VNextError> {
        let (gp, gm) = self.pair(x, v, eps)?;
        Ok(gp
            .iter()
            .zip(&gm)
            .map(|(a, b)| (a - b) / (2.0 * eps))
            .collect())
    }

    /// Richardson-extrapolated Hessian–vector product (`4` gradients).
    fn hvp_richardson(&mut self, x: &[f64], v: &[f64], h: f64) -> Result<Vec<f64>, VNextError> {
        self.richardson(x, v, h, None)
    }

    // The same four gradients also give D²g[v,v] when the center gradient is known.
    fn richardson(
        &mut self,
        x: &[f64],
        v: &[f64],
        h: f64,
        second: Option<(&[f64], &mut [f64])>,
    ) -> Result<Vec<f64>, VNextError> {
        let (p, m) = self.pair(x, v, h)?;
        let (ph, mh) = self.pair(x, v, 0.5 * h)?;
        if let Some((g, out)) = second {
            for i in 0..x.len() {
                let full = (p[i] - g[i]) + (m[i] - g[i]);
                let half = (ph[i] - g[i]) + (mh[i] - g[i]);
                out[i] = (16.0 * half - full) / (3.0 * h * h);
            }
        }
        Ok((0..x.len())
            .map(|i| (4.0 * ((ph[i] - mh[i]) / h) - (p[i] - m[i]) / (2.0 * h)) / 3.0)
            .collect())
    }

    /// Symmetrized Richardson Hessian assembled from HVPs along the orthonormal `basis`
    /// (`4 d` gradients): `H = sym(sum_j (H b_j) b_j^T)`. With an equivariant basis the result
    /// is rotation-equivariant to rounding — coordinate-axis differences are not.
    fn hessian_in_basis(
        &mut self,
        x: &[f64],
        basis: &[Vec<f64>],
        step: f64,
    ) -> Result<Vec<f64>, VNextError> {
        let d = x.len();
        let h = fd_scale(x, step);
        let mut hm = vec![0.0; d * d];
        for b in basis {
            let hb = self.hvp_richardson(x, b, h)?;
            for r in 0..d {
                for c in 0..d {
                    hm[r * d + c] += hb[r] * b[c];
                }
            }
        }
        symmetrize(&mut hm, d);
        Ok(hm)
    }

    /// Equivariant orthonormal basis and `H(x0)`: Lanczos on finite-difference HVPs started
    /// from `seeds[0]` (the gradient), restarted from the next seed on breakdown, completed by
    /// coordinate axes only if every seed is exhausted. Also retain the binary cubic in 2D.
    fn krylov_basis_and_hessian(
        &mut self,
        x0: &[f64],
        seeds: &[Vec<f64>],
        step: f64,
    ) -> Result<(Vec<Vec<f64>>, Vec<f64>, [f64; 4]), VNextError> {
        let d = x0.len();
        let h = fd_scale(x0, step);
        let mut basis: Vec<Vec<f64>> = Vec::with_capacity(d);
        let mut hb: Vec<Vec<f64>> = Vec::with_capacity(d);
        let mut second = [[0.0; 2]; 2];
        let mut seed_iter = seeds.iter();
        let mut axis = 0;
        let mut next: Option<Vec<f64>> = None;
        while basis.len() < d {
            let cand = match next.take() {
                Some(v) => v,
                None => match seed_iter.next() {
                    Some(v) => v.clone(),
                    None => {
                        let mut e = vec![0.0; d];
                        e[axis] = 1.0;
                        axis += 1;
                        e
                    }
                },
            };
            let scale = norm(&cand);
            let mut q = cand;
            for _ in 0..2 {
                for p in &basis {
                    let c = dot(p, &q);
                    for i in 0..d {
                        q[i] -= c * p[i];
                    }
                }
            }
            let n = norm(&q);
            if !(n > 1e-8 * scale) || !(scale > 0.0) {
                continue;
            }
            q.iter_mut().for_each(|x| *x /= n);
            let out = if d == 2 {
                Some((seeds[0].as_slice(), second[basis.len()].as_mut_slice()))
            } else {
                None
            };
            let hq = self.richardson(x0, &q, h, out)?;
            next = Some(hq.clone());
            basis.push(q);
            hb.push(hq);
        }
        let mut hm = vec![0.0; d * d];
        for (b, hq) in basis.iter().zip(&hb) {
            for r in 0..d {
                for c in 0..d {
                    hm[r * d + c] += hq[r] * b[c];
                }
            }
        }
        symmetrize(&mut hm, d);
        let cubic = if d == 2 {
            [
                dot(&basis[0], &second[0]),
                3.0 * dot(&basis[1], &second[0]),
                3.0 * dot(&basis[0], &second[1]),
                dot(&basis[1], &second[1]),
            ]
        } else {
            [0.0; 4]
        };
        Ok((basis, hm, cubic))
    }
}

/// Rotation-invariant finite-difference step `step * (1 + ||x||_2 / sqrt(d))`.
fn fd_scale(x: &[f64], step: f64) -> f64 {
    step * (1.0 + norm(x) / (x.len().max(1) as f64).sqrt())
}

fn symmetrize(hm: &mut [f64], d: usize) {
    for r in 0..d {
        for c in r + 1..d {
            let s = 0.5 * (hm[r * d + c] + hm[c * d + r]);
            hm[r * d + c] = s;
            hm[c * d + r] = s;
        }
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

fn frob(m: &[f64]) -> f64 {
    norm(m)
}

/// Seeded unit probe (Stage 0 only; the decision is a scalar, so coordinate-dependence is
/// harmless).
fn probe(seed: u64, k: u64, d: usize) -> Vec<f64> {
    let mut r = crate::sampling::stream(
        seed,
        numenomics_core::rng::PhaseDomain::Pilot,
        k,
        crate::sampling::StreamTag::Fit,
        0,
    );
    let v = crate::sampling::std_normal_vec(&mut r, d);
    let n = norm(&v);
    v.iter().map(|x| x / n).collect()
}

/// Sorted (ascending) symmetric eigendecomposition; eigenvectors as columns (row-major).
fn eig_sorted(a: &[f64], d: usize) -> (Vec<f64>, Vec<f64>) {
    let (vals, vecs) = linalg::sym_eig(a, d);
    let mut idx: Vec<usize> = (0..d).collect();
    idx.sort_by(|&i, &j| vals[i].total_cmp(&vals[j]));
    let mut v = vec![0.0; d * d];
    for (new, &old) in idx.iter().enumerate() {
        for r in 0..d {
            v[r * d + new] = vecs[r * d + old];
        }
    }
    (idx.iter().map(|&i| vals[i]).collect(), v)
}

/// `M = V^T H V` (row-major) writing into preallocated scratch buffers via `faer` `Par::Seq`.
fn congruence_into(h: &[f64], v: &[f64], d: usize, hv: &mut [f64], m: &mut [f64]) {
    if d == 0 {
        return;
    }
    let h_ref = MatRef::from_row_major_slice(h, d, d);
    let v_ref = MatRef::from_row_major_slice(v, d, d);
    faer_matmul(
        MatMut::from_row_major_slice_mut(hv, d, d),
        Accum::Replace,
        h_ref,
        v_ref,
        1.0,
        Par::Seq,
    );
    faer_matmul(
        MatMut::from_row_major_slice_mut(m, d, d),
        Accum::Replace,
        v_ref.transpose(),
        MatRef::from_row_major_slice(hv, d, d),
        1.0,
        Par::Seq,
    );
}

/// Off-diagonal Frobenius energy on the fiber index subset `fib` across transformed family `ms`.
fn fiber_off_cost(ms: &[Vec<f64>], fib: &[usize], d: usize) -> f64 {
    let mut c = 0.0;
    for m in ms {
        for (a, &i) in fib.iter().enumerate() {
            for &j in &fib[a + 1..] {
                let v = m[i * d + j];
                c += v * v;
            }
        }
    }
    c
}

/// Apply Givens rotation `(c, s)` to columns `(i, j)` of `v` and symmetrically to rows/cols
/// `(i, j)` of every `m` in `ms`, preserving `m = v^T h v` identically.
fn apply_givens_pair(
    v: &mut [f64],
    ms: &mut [Vec<f64>],
    d: usize,
    i: usize,
    j: usize,
    c: f64,
    s: f64,
) {
    for row in v.chunks_exact_mut(d) {
        let (a, b) = (row[i], row[j]);
        row[i] = c * a + s * b;
        row[j] = -s * a + c * b;
    }
    let (lo, hi) = if i < j { (i, j) } else { (j, i) };
    let (c_r, s_r) = if i < j { (c, s) } else { (c, -s) };
    for m in ms.iter_mut() {
        let (head, tail) = m.split_at_mut(hi * d);
        let row_lo = &mut head[lo * d..(lo + 1) * d];
        let row_hi = &mut tail[..d];
        for (a, b) in row_lo.iter_mut().zip(row_hi.iter_mut()) {
            let (av, bv) = (*a, *b);
            *a = c_r * av + s_r * bv;
            *b = -s_r * av + c_r * bv;
        }
        for row in m.chunks_exact_mut(d) {
            let (a, b) = (row[i], row[j]);
            row[i] = c * a + s * b;
            row[j] = -s * a + c * b;
        }
    }
}

/// Cardoso–Souloumiac Jacobi joint-diagonalization sweeps on index subset `fib`.
fn jacobi_fiber_sweeps<F: Fn() -> bool>(
    v: &mut [f64],
    ms: &mut [Vec<f64>],
    fib: &[usize],
    d: usize,
    sweeps: usize,
    tol: f64,
    min_angle: f64,
    cancel: &F,
) -> f64 {
    let mut cost = fiber_off_cost(ms, fib, d);
    for _ in 0..sweeps {
        if cost <= tol || cancel() {
            break;
        }
        let mut max_angle = 0.0_f64;
        for (ai, &i) in fib.iter().enumerate() {
            for &j in &fib[ai + 1..] {
                let (mut g11, mut g22, mut g12) = (0.0, 0.0, 0.0);
                for m in ms.iter() {
                    let a = m[i * d + i] - m[j * d + j];
                    let b = 2.0 * m[i * d + j];
                    g11 += a * a;
                    g22 += b * b;
                    g12 += a * b;
                }
                let angle = 0.25 * (2.0 * g12).atan2(g11 - g22);
                let abs_a = angle.abs();
                if abs_a >= min_angle {
                    if abs_a > max_angle {
                        max_angle = abs_a;
                    }
                    let (s, c) = angle.sin_cos();
                    apply_givens_pair(v, ms, d, i, j, c, s);
                }
            }
        }
        cost = fiber_off_cost(ms, fib, d);
        if max_angle < min_angle {
            break;
        }
    }
    cost
}

/// Joint off-diagonal fit of the transverse blocks over the orthogonal frame `V`.
struct FrameProblem<'a> {
    family: &'a [Vec<f64>],
    d: usize,
}

impl FrameProblem<'_> {
    fn fiber(&self, hubs: &[usize]) -> Vec<usize> {
        (0..self.d).filter(|i| !hubs.contains(i)).collect()
    }

    fn family_congruence(&self, v: &[f64]) -> Vec<Vec<f64>> {
        let d = self.d;
        let mut hv = vec![0.0; d * d];
        self.family
            .iter()
            .map(|h| {
                let mut m = vec![0.0; d * d];
                congruence_into(h, v, d, &mut hv, &mut m);
                m
            })
            .collect()
    }

    fn cost(&self, v: &[f64], hubs: &[usize]) -> f64 {
        let fib = self.fiber(hubs);
        let ms = self.family_congruence(v);
        fiber_off_cost(&ms, &fib, self.d)
    }

    /// Hub–fiber coupling energy `sum_k ||W_a^T H_k F||_F^2`.
    fn coupling(&self, v: &[f64], hubs: &[usize]) -> f64 {
        let fib = self.fiber(hubs);
        let d = self.d;
        let ms = self.family_congruence(v);
        let mut c = 0.0;
        for m in &ms {
            for &a in hubs {
                for &j in &fib {
                    c += m[a * d + j] * m[a * d + j];
                }
            }
        }
        c
    }

    /// Joint off-diagonal minimization on `V exp(Omega)`:
    /// * For `r = 0`, runs `O(K d^3)` Cardoso–Souloumiac Jacobi joint diagonalization.
    /// * For `r >= 1`, warmstarts the fiber block with 2 Jacobi sweeps and runs exact
    ///   `(r*m) x (r*m)` Schur-complement Levenberg–Marquardt (`DiscoverAndPoeIdentities.schur_diagonal_block_system_iff`),
    ///   with automatic fallback to full-Jacobian LM if Schur conditioning stalls on a full refinement.
    #[allow(clippy::too_many_lines)]
    fn refine<F: Fn() -> bool>(
        &self,
        v0: &[f64],
        hubs: &[usize],
        iters: usize,
        tol: f64,
        cancel: &F,
    ) -> (Vec<f64>, f64) {
        let d = self.d;
        let fib = self.fiber(hubs);
        let r = hubs.len();
        let m = fib.len();
        let mut v = v0.to_vec();
        if m <= 1 {
            return (v, 0.0);
        }
        let mut ms = self.family_congruence(&v);

        // r = 0: pure Cardoso-Souloumiac Jacobi joint diagonalization in O(K d^3).
        if r == 0 {
            let max_sweeps = iters.max(20);
            jacobi_fiber_sweeps(&mut v, &mut ms, &fib, d, max_sweeps, tol, 1e-13, cancel);
            orthonormalize_columns(&mut v, d);
            let ms_exact = self.family_congruence(&v);
            let cost = fiber_off_cost(&ms_exact, &fib, d);
            return (v, cost);
        }

        // r >= 1: warmstart fiber block with 2 Jacobi sweeps so M_FF is nearly diagonal.
        let mut cost = jacobi_fiber_sweeps(&mut v, &mut ms, &fib, d, 2, tol, 1e-12, cancel);
        if cost <= tol || cancel() {
            orthonormalize_columns(&mut v, d);
            let ms_exact = self.family_congruence(&v);
            let c_exact = fiber_off_cost(&ms_exact, &fib, d);
            return (v, c_exact);
        }

        let nu = r * m;
        let nf = m * (m - 1) / 2;
        let mut lambda = 1e-3;
        let mut h11 = vec![0.0; nu * nu];
        let mut r1 = vec![0.0; nu];
        let mut d22 = vec![0.0; nf];
        let mut r2 = vec![0.0; nf];
        // For each fiber pair `pair = (ai, aj)`: `c_ai[pair * r + hi] = H12[(hi*m + ai), pair]`
        // and `c_aj[pair * r + hi] = H12[(hi*m + aj), pair]`.
        let mut c_ai = vec![0.0; nf * r];
        let mut c_aj = vec![0.0; nf * r];
        let mut schur_mat = vec![0.0; nu * nu];
        let mut schur_rhs = vec![0.0; nu];
        let mut omega = vec![0.0; d * d];
        let mut hv_buf = vec![0.0; d * d];
        let mut msn: Vec<Vec<f64>> = (0..self.family.len()).map(|_| vec![0.0; d * d]).collect();

        let mut iters_done = 0usize;
        let mut schur_ill_conditioned = false;
        for iter in 0..iters {
            if cost <= tol || cancel() {
                break;
            }
            iters_done = iter + 1;
            h11.fill(0.0);
            r1.fill(0.0);
            d22.fill(0.0);
            r2.fill(0.0);
            c_ai.fill(0.0);
            c_aj.fill(0.0);

            let mut pair = 0usize;
            for (ai, &i) in fib.iter().enumerate() {
                for (aj_off, &j) in fib[ai + 1..].iter().enumerate() {
                    let aj = ai + 1 + aj_off;
                    let base = pair * r;
                    for mat in &ms {
                        let res = mat[i * d + j];
                        let diff = mat[i * d + i] - mat[j * d + j];
                        d22[pair] += diff * diff;
                        r2[pair] += diff * res;
                        for (hi, &h) in hubs.iter().enumerate() {
                            let m_ih = mat[i * d + h];
                            let m_jh = mat[j * d + h];
                            let idx_aj = hi * m + aj;
                            let idx_ai = hi * m + ai;
                            r1[idx_aj] += m_ih * res;
                            r1[idx_ai] += m_jh * res;
                            c_aj[base + hi] += m_ih * diff;
                            c_ai[base + hi] += m_jh * diff;
                            for (hi2, &h2) in hubs.iter().enumerate() {
                                let m_ih2 = mat[i * d + h2];
                                let m_jh2 = mat[j * d + h2];
                                let idx2_aj = hi2 * m + aj;
                                let idx2_ai = hi2 * m + ai;
                                h11[idx_aj * nu + idx2_aj] += m_ih * m_ih2;
                                h11[idx_ai * nu + idx2_ai] += m_jh * m_jh2;
                                h11[idx_aj * nu + idx2_ai] += m_ih * m_jh2;
                                h11[idx_ai * nu + idx2_aj] += m_jh * m_ih2;
                            }
                        }
                    }
                    pair += 1;
                }
            }

            let mut improved = false;
            let mut chol_ever_ok = false;
            while lambda < 1e12 {
                if cancel() {
                    break;
                }
                schur_mat.copy_from_slice(&h11);
                for p in 0..nu {
                    schur_mat[p * nu + p] += lambda * (h11[p * nu + p] + 1e-14);
                    schur_rhs[p] = -r1[p];
                }

                // Analytically eliminate diagonal fiber-fiber block D_22 in O(r^2 m^2).
                let mut pair_idx = 0usize;
                for ai in 0..m {
                    for aj in (ai + 1)..m {
                        let d_raw = d22[pair_idx];
                        if d_raw > 0.0 {
                            let d_lam = d_raw + lambda * (d_raw + 1e-14);
                            let inv_d = 1.0 / d_lam;
                            let rhs_scale = r2[pair_idx] * inv_d;
                            let base = pair_idx * r;
                            for hi in 0..r {
                                let vaj = c_aj[base + hi];
                                let vai = c_ai[base + hi];
                                let idx_aj = hi * m + aj;
                                let idx_ai = hi * m + ai;
                                schur_rhs[idx_aj] += rhs_scale * vaj;
                                schur_rhs[idx_ai] += rhs_scale * vai;
                                for hi2 in 0..r {
                                    let vaj2 = c_aj[base + hi2];
                                    let vai2 = c_ai[base + hi2];
                                    let idx2_aj = hi2 * m + aj;
                                    let idx2_ai = hi2 * m + ai;
                                    schur_mat[idx_aj * nu + idx2_aj] -= inv_d * vaj * vaj2;
                                    schur_mat[idx_ai * nu + idx2_ai] -= inv_d * vai * vai2;
                                    schur_mat[idx_aj * nu + idx2_ai] -= inv_d * vaj * vai2;
                                    schur_mat[idx_ai * nu + idx2_aj] -= inv_d * vai * vaj2;
                                }
                            }
                        }
                        pair_idx += 1;
                    }
                }

                if linalg::cholesky(&mut schur_mat, nu).is_err() {
                    lambda *= 4.0;
                    continue;
                }
                let u = linalg::chol_solve(&schur_mat, nu, &schur_rhs);
                if u.iter().any(|x| !x.is_finite()) {
                    lambda *= 4.0;
                    continue;
                }
                chol_ever_ok = true;

                // Exact back-substitution for fiber-fiber angles w_ij.
                omega.fill(0.0);
                for (hi, &h) in hubs.iter().enumerate() {
                    for (fi, &f) in fib.iter().enumerate() {
                        let val = u[hi * m + fi];
                        omega[h * d + f] = val;
                        omega[f * d + h] = -val;
                    }
                }
                let mut pair_idx = 0usize;
                for (ai, &i) in fib.iter().enumerate() {
                    for (aj_off, &j) in fib[ai + 1..].iter().enumerate() {
                        let aj = ai + 1 + aj_off;
                        let d_raw = d22[pair_idx];
                        if d_raw > 0.0 {
                            let d_lam = d_raw + lambda * (d_raw + 1e-14);
                            let base = pair_idx * r;
                            let mut h21_u = 0.0;
                            for hi in 0..r {
                                h21_u += c_aj[base + hi] * u[hi * m + aj]
                                    + c_ai[base + hi] * u[hi * m + ai];
                            }
                            let w_ij = (-r2[pair_idx] - h21_u) / d_lam;
                            omega[i * d + j] = w_ij;
                            omega[j * d + i] = -w_ij;
                        }
                        pair_idx += 1;
                    }
                }

                let vn = retract(&v, &omega, d);
                for (h_mat, m_dst) in self.family.iter().zip(&mut msn) {
                    congruence_into(h_mat, &vn, d, &mut hv_buf, m_dst);
                }
                let cn = fiber_off_cost(&msn, &fib, d);
                if cn < cost {
                    v = vn;
                    core::mem::swap(&mut ms, &mut msn);
                    cost = cn;
                    lambda = (lambda / 5.0).max(1e-15);
                    improved = true;
                    break;
                }
                lambda *= 4.0;
            }
            if !improved {
                if !chol_ever_ok {
                    schur_ill_conditioned = true;
                }
                break;
            }
            if cost > tol {
                cost = jacobi_fiber_sweeps(&mut v, &mut ms, &fib, d, 1, tol, 1e-11, cancel);
            }
        }

        // Automatic fallback to full-Jacobian LM only if Schur conditioning failed (never on
        // well-conditioned local minima of non-exact candidate hub splittings).
        if schur_ill_conditioned && cost > tol && iters > 10 && !cancel() {
            let rem = iters.saturating_sub(iters_done).max(10);
            return self.refine_full_lm(&v, hubs, rem, tol, cancel);
        }

        orthonormalize_columns(&mut v, d);
        let ms_exact = self.family_congruence(&v);
        let c_exact = fiber_off_cost(&ms_exact, &fib, d);
        (v, c_exact)
    }

    /// Full-Jacobian Levenberg–Marquardt fallback on `V exp(Omega)`.
    fn refine_full_lm<F: Fn() -> bool>(
        &self,
        v0: &[f64],
        hubs: &[usize],
        iters: usize,
        tol: f64,
        cancel: &F,
    ) -> (Vec<f64>, f64) {
        let d = self.d;
        let fib = self.fiber(hubs);
        let mut pidx = vec![usize::MAX; d * d];
        let mut np = 0;
        for a in 0..d {
            for b in a + 1..d {
                if !(hubs.contains(&a) && hubs.contains(&b)) {
                    pidx[a * d + b] = np;
                    np += 1;
                }
            }
        }
        let mut v = v0.to_vec();
        let mut ms = self.family_congruence(&v);
        let mut cost = fiber_off_cost(&ms, &fib, d);
        let mut lambda = 1e-3;
        let mut jtj = vec![0.0; np * np];
        let mut jtr = vec![0.0; np];
        let mut row: Vec<(usize, f64)> = Vec::with_capacity(2 * d);
        for _ in 0..iters {
            if cost <= tol || cancel() {
                break;
            }
            jtj.fill(0.0);
            jtr.fill(0.0);
            for m in &ms {
                for (ai, &i) in fib.iter().enumerate() {
                    for &j in &fib[ai + 1..] {
                        let r = m[i * d + j];
                        row.clear();
                        let mut push = |a: usize, b: usize| {
                            let p = pidx[a * d + b];
                            if p == usize::MAX {
                                return;
                            }
                            let mut g = 0.0;
                            if j == b {
                                g += m[i * d + a];
                            }
                            if j == a {
                                g -= m[i * d + b];
                            }
                            if i == a {
                                g -= m[b * d + j];
                            }
                            if i == b {
                                g += m[a * d + j];
                            }
                            if g != 0.0 {
                                row.push((p, g));
                            }
                        };
                        for l in 0..d {
                            if l != i {
                                push(i.min(l), i.max(l));
                            }
                            if l != j && l != i {
                                push(j.min(l), j.max(l));
                            }
                        }
                        for &(p, gp) in &row {
                            jtr[p] += gp * r;
                            for &(q, gq) in &row {
                                jtj[p * np + q] += gp * gq;
                            }
                        }
                    }
                }
            }
            let mut improved = false;
            while lambda < 1e12 {
                if cancel() {
                    break;
                }
                let mut a = jtj.clone();
                for p in 0..np {
                    a[p * np + p] += lambda * (jtj[p * np + p] + 1e-14);
                }
                if linalg::cholesky(&mut a, np).is_err() {
                    lambda *= 4.0;
                    continue;
                }
                let neg: Vec<f64> = jtr.iter().map(|x| -x).collect();
                let step = linalg::chol_solve(&a, np, &neg);
                let mut omega = vec![0.0; d * d];
                for a_ in 0..d {
                    for b in a_ + 1..d {
                        let p = pidx[a_ * d + b];
                        if p != usize::MAX {
                            omega[a_ * d + b] = step[p];
                            omega[b * d + a_] = -step[p];
                        }
                    }
                }
                let vn = retract(&v, &omega, d);
                let msn = self.family_congruence(&vn);
                let cn = fiber_off_cost(&msn, &fib, d);
                if cn < cost {
                    v = vn;
                    ms = msn;
                    cost = cn;
                    lambda = (lambda / 5.0).max(1e-15);
                    improved = true;
                    break;
                }
                lambda *= 4.0;
            }
            if !improved {
                break;
            }
        }
        (v, cost)
    }
}

/// `V (I - Omega/2)^{-1} (I + Omega/2)` via `faer` `Par::Seq` partial-pivoting LU + GEMM,
/// followed by modified Gram–Schmidt.
fn retract(v: &[f64], omega: &[f64], d: usize) -> Vec<f64> {
    if d == 0 {
        return Vec::new();
    }
    let mut a = Mat::<f64>::from_fn(d, d, |i, j| {
        let e = if i == j { 1.0 } else { 0.0 };
        e - 0.5 * omega[i * d + j]
    });
    let mut b = Mat::<f64>::from_fn(d, d, |i, j| {
        let e = if i == j { 1.0 } else { 0.0 };
        e + 0.5 * omega[i * d + j]
    });
    let mut perm_fwd = vec![0usize; d];
    let mut perm_inv = vec![0usize; d];
    let mut factor_mem = MemBuffer::new(lu_in_place_scratch::<usize, f64>(
        d,
        d,
        Par::Seq,
        Spec::default(),
    ));
    let (_, perm) = lu_in_place(
        a.as_mut(),
        &mut perm_fwd,
        &mut perm_inv,
        Par::Seq,
        MemStack::new(&mut factor_mem),
        Spec::default(),
    );
    let mut solve_mem = MemBuffer::new(lu_solve_in_place_scratch::<usize, f64>(d, d, Par::Seq));
    lu_solve_in_place(
        a.as_ref(),
        a.as_ref(),
        perm,
        b.as_mut(),
        Par::Seq,
        MemStack::new(&mut solve_mem),
    );
    let mut out = vec![0.0; d * d];
    faer_matmul(
        MatMut::from_row_major_slice_mut(&mut out, d, d),
        Accum::Replace,
        MatRef::from_row_major_slice(v, d, d),
        b.as_ref(),
        1.0,
        Par::Seq,
    );
    orthonormalize_columns(&mut out, d);
    out
}

fn orthonormalize_columns(v: &mut [f64], d: usize) {
    for j in 0..d {
        for _ in 0..2 {
            for k in 0..j {
                let c: f64 = (0..d).map(|i| v[i * d + k] * v[i * d + j]).sum();
                for i in 0..d {
                    v[i * d + j] -= c * v[i * d + k];
                }
            }
        }
        let n = (0..d)
            .map(|i| v[i * d + j] * v[i * d + j])
            .sum::<f64>()
            .sqrt();
        for i in 0..d {
            v[i * d + j] /= n;
        }
    }
}

/// Greedy hub growth from the current frame; returns `(hubs, V, cost)` of the first exact
/// rank, or the best attempt per rank.
fn grow_hubs<F: Fn() -> bool>(
    problem: &FrameProblem<'_>,
    v0: Vec<f64>,
    r_max: usize,
    cfg: &DiscoveryConfig,
    scale: f64,
    cancel: &F,
) -> Vec<(Vec<usize>, Vec<f64>, f64)> {
    let d = problem.d;
    let tol = cfg.exact_tol * scale;
    let (v, c0) = problem.refine(&v0, &[], cfg.lm_full_iters, tol, cancel);
    let mut path = vec![(Vec::new(), v, c0)];
    // Joint diagonalization alone cannot certify a constant Hessian.
    if cancel() || (c0 <= tol && problem.family.len() == 1) {
        return path;
    }
    for _ in 1..=r_max {
        if cancel() {
            break;
        }
        let (hubs, v, _) = path.last().cloned().expect("non-empty path");
        let candidates: Vec<usize> = (0..d).filter(|c| !hubs.contains(c)).collect();
        if candidates.is_empty() || cancel() {
            break;
        }
        let mut screened: Vec<(f64, usize, Vec<f64>)> = par_map(candidates.len(), |idx| {
            let c = candidates[idx];
            let mut h = hubs.clone();
            h.push(c);
            let (vc, cc) = problem.refine(&v, &h, cfg.lm_screen_iters, tol, &|| false);
            (cc, c, vc)
        });
        if screened.is_empty() || cancel() {
            break;
        }
        screened.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut best: Option<(f64, f64, Vec<usize>, Vec<f64>)> = None;
        for (_, c, vc) in screened.into_iter().take(cfg.top_candidates.max(1)) {
            if cancel() {
                break;
            }
            let mut h = hubs.clone();
            h.push(c);
            let (vf, cf) = problem.refine(&vc, &h, cfg.lm_full_iters, tol, cancel);
            let exact = cf <= tol;
            let key = if exact {
                problem.coupling(&vf, &h)
            } else {
                f64::INFINITY
            };
            let better = match &best {
                None => true,
                Some((bc, bk, _, _)) => {
                    let best_exact = *bc <= tol;
                    match (exact, best_exact) {
                        (true, true) => key < *bk,
                        (true, false) => true,
                        (false, true) => false,
                        (false, false) => cf < *bc,
                    }
                }
            };
            if better {
                best = Some((cf, key, h, vf));
            }
        }
        let Some((cf, _, h, vf)) = best else {
            break;
        };
        let exact = cf <= tol;
        path.push((h, vf, cf));
        if exact || cancel() {
            break;
        }
    }
    path
}

/// Among exact splittings reachable by single hub↔fiber swaps, descend to the least
/// hub–fiber coupling energy.
fn swap_refine<F: Fn() -> bool>(
    problem: &FrameProblem<'_>,
    mut v: Vec<f64>,
    mut hubs: Vec<usize>,
    cfg: &DiscoveryConfig,
    scale: f64,
    cancel: &F,
) -> (Vec<f64>, Vec<usize>, f64) {
    let tol = cfg.exact_tol * scale;
    let mut best_coupling = problem.coupling(&v, &hubs);
    let mut best_cost = problem.cost(&v, &hubs);
    for _round in 0..(2 * problem.d) {
        if cancel() {
            break;
        }
        let fib = problem.fiber(&hubs);
        let ms = problem.family_congruence(&v);
        let mut trials: Vec<(f64, Vec<usize>)> = Vec::new();
        for (hi, _) in hubs.iter().enumerate() {
            for &f in &fib {
                let mut h = hubs.clone();
                h[hi] = f;
                let h_fib = problem.fiber(&h);
                trials.push((fiber_off_cost(&ms, &h_fib, problem.d), h));
            }
        }
        trials.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut moved = false;
        for (_, h) in trials.into_iter().take(cfg.swap_candidates) {
            if cancel() {
                break;
            }
            let (vn, cn) = problem.refine(&v, &h, cfg.lm_full_iters, tol, cancel);
            if cn <= tol {
                let cp = problem.coupling(&vn, &h);
                if cp < best_coupling * (1.0 - 1e-9) {
                    v = vn;
                    hubs = h;
                    best_coupling = cp;
                    best_cost = cn;
                    moved = true;
                    break;
                }
            }
        }
        if !moved || cancel() {
            break;
        }
    }
    (v, hubs, best_cost)
}

/// Robust two-branch fit of `ell(a) = logaddexp(alpha + beta.a, gamma + delta.a)` and of the
/// gated mean `m(a) = m0 + s(a) (c - m0)` to anchor data.
fn fit_child(
    a_pts: &[Vec<f64>],
    ell: &[f64],
    mean: &[f64],
    r: usize,
    mean_slope: &mut [f64],
) -> CgttChild {
    let k = a_pts.len();
    let np = 2 * (r + 1);
    // Fit a single affine log precision before introducing a second branch.
    let design: Vec<_> = a_pts
        .iter()
        .map(|a| {
            let mut row = vec![1.0];
            row.extend_from_slice(a);
            row
        })
        .collect();
    let lin = ridge_ls(&design, ell, 1e-8);
    let max_lin_err = a_pts
        .iter()
        .zip(ell)
        .map(|(a, &y)| (lin[0] + dot(&lin[1..], a) - y).abs())
        .fold(0.0_f64, f64::max);
    let mean_bar = mean.iter().sum::<f64>() / k.max(1) as f64;
    let max_mean_err = mean
        .iter()
        .map(|&m| (m - mean_bar).abs())
        .fold(0.0_f64, f64::max);
    // After an oblique affine reparameterization even an originally
    // centered Gaussian fiber can have a driver-dependent linear mean.
    // Accept a shear only for an accurate fit in conditional SD units.
    let mut intercept = mean_bar;
    let mut affine_mean = max_mean_err <= 1e-2;
    if max_lin_err <= 1e-2 && !affine_mean {
        let fit = ridge_ls(&design, mean, 1e-10);
        if fit.iter().all(|v| v.is_finite())
            && design
                .iter()
                .zip(mean)
                .zip(ell)
                .all(|((row, y), l)| (dot(row, &fit) - y).abs() * (0.5 * l).exp() < 1e-4)
        {
            intercept = fit[0];
            mean_slope.copy_from_slice(&fit[1..]);
            affine_mean = true;
        }
    }
    if max_lin_err <= 1e-2 && affine_mean {
        // Equal branches preserve the affine slope beyond the anchors at the funnel mouth.
        let half = core::f64::consts::LN_2;
        return CgttChild {
            alpha: lin[0] - half,
            beta: lin[1..].to_vec(),
            gamma: lin[0] - half,
            delta: lin[1..].to_vec(),
            c: intercept,
            m0: intercept,
        };
    }
    let floor = ell.iter().copied().fold(f64::INFINITY, f64::min) - 12.0;
    let mut theta = vec![0.0; np];
    theta[..=r].copy_from_slice(&lin);
    theta[r + 1] = floor;
    let eval = |th: &[f64], a: &[f64]| -> (f64, Vec<f64>) {
        let u = (th[0] + dot(&th[1..=r], a)).clamp(-SCORE_CLAMP, SCORE_CLAMP);
        let v = (th[r + 1] + dot(&th[r + 2..], a)).clamp(-SCORE_CLAMP, SCORE_CLAMP);
        let s = sigmoid(v - u);
        let mut jac = vec![0.0; np];
        jac[0] = 1.0 - s;
        jac[r + 1] = s;
        for q in 0..r {
            jac[1 + q] = (1.0 - s) * a[q];
            jac[r + 2 + q] = s * a[q];
        }
        (logaddexp(u, v), jac)
    };
    let objective = |th: &[f64]| -> f64 {
        a_pts
            .iter()
            .zip(ell)
            .map(|(a, y)| (eval(th, a).0 - y).powi(2))
            .sum::<f64>()
            + 1e-8
                * (th[1..=r].iter().map(|x| x * x).sum::<f64>()
                    + th[r + 2..].iter().map(|x| x * x).sum::<f64>())
    };
    let mut lambda = 1e-3;
    let mut obj = objective(&theta);
    for _ in 0..50 {
        // Huber IRLS weights from the current residuals.
        let res: Vec<f64> = a_pts
            .iter()
            .zip(ell)
            .map(|(a, y)| eval(&theta, a).0 - y)
            .collect();
        let mut absr: Vec<f64> = res.iter().map(|x| x.abs()).collect();
        absr.sort_by(f64::total_cmp);
        let mad = absr[k / 2].max(1e-12);
        let delta = 1.345 * 1.4826 * mad;
        let mut jtj = vec![0.0; np * np];
        let mut jtr = vec![0.0; np];
        for (a, &rr) in a_pts.iter().zip(&res) {
            let w = if rr.abs() <= delta {
                1.0
            } else {
                delta / rr.abs()
            };
            let (_, jac) = eval(&theta, a);
            for p in 0..np {
                jtr[p] += w * jac[p] * rr;
                for q in 0..np {
                    jtj[p * np + q] += w * jac[p] * jac[q];
                }
            }
        }
        let mut accepted = false;
        while lambda < 1e10 {
            let mut m = jtj.clone();
            for p in 0..np {
                m[p * np + p] += lambda * (jtj[p * np + p] + 1e-8);
            }
            if linalg::cholesky(&mut m, np).is_err() {
                lambda *= 4.0;
                continue;
            }
            let neg: Vec<f64> = jtr.iter().map(|x| -x).collect();
            let step = linalg::chol_solve(&m, np, &neg);
            let cand: Vec<f64> = theta.iter().zip(&step).map(|(a, b)| a + b).collect();
            let oc = objective(&cand);
            if oc < obj {
                theta = cand;
                obj = oc;
                lambda = (lambda / 5.0).max(1e-12);
                accepted = true;
                break;
            }
            lambda *= 4.0;
        }
        if !accepted {
            break;
        }
    }
    // Mean: linear in (m0, c) given the gate s(a).
    let rows: Vec<Vec<f64>> = a_pts
        .iter()
        .map(|a| {
            let u = (theta[0] + dot(&theta[1..=r], a)).clamp(-SCORE_CLAMP, SCORE_CLAMP);
            let v = (theta[r + 1] + dot(&theta[r + 2..], a)).clamp(-SCORE_CLAMP, SCORE_CLAMP);
            let s = sigmoid(v - u);
            vec![1.0 - s, s]
        })
        .collect();
    let mc = ridge_ls(&rows, mean, 1e-6);
    CgttChild {
        alpha: theta[0],
        beta: theta[1..=r].to_vec(),
        gamma: theta[r + 1],
        delta: theta[r + 2..].to_vec(),
        c: mc[1],
        m0: mc[0],
    }
}

/// Ridge least squares `argmin ||X b - y||^2 + rho ||b||^2 tr(X^T X) / p`.
fn ridge_ls(x: &[Vec<f64>], y: &[f64], rho: f64) -> Vec<f64> {
    let p = x.first().map_or(0, Vec::len);
    let mut a = vec![0.0; p * p];
    let mut b = vec![0.0; p];
    for (row, &yi) in x.iter().zip(y) {
        for i in 0..p {
            b[i] += row[i] * yi;
            for j in 0..p {
                a[i * p + j] += row[i] * row[j];
            }
        }
    }
    let tr = (0..p).map(|i| a[i * p + i]).sum::<f64>() / p.max(1) as f64;
    for i in 0..p {
        a[i * p + i] += rho * tr.max(1e-12);
    }
    if linalg::cholesky(&mut a, p).is_err() {
        return vec![0.0; p];
    }
    linalg::chol_solve(&a, p, &b)
}

/// Keep the same nontrivial curvature changes for fitting and held-out checks.
fn normalized_change(h0: &[f64], n0: f64, h: &[f64]) -> Option<Vec<f64>> {
    let mut diff: Vec<f64> = h.iter().zip(h0).map(|(a, b)| a - b).collect();
    let n = frob(&diff);
    if n > 1e-12 * n0 {
        for x in &mut diff {
            *x /= n;
        }
        Some(diff)
    } else {
        None
    }
}

/// If the fiber blocks of two Hessians commute, the fiber block of
/// their commutator has rank at most 2r (two products through the hubs).
/// The hub rows and columns add at most 2r more. Test this necessary
/// condition before the much more expensive frame optimization. Singular
/// values give the same screen in every orthogonal coordinate system.
fn incompatible_curvatures(a: &[f64], b: &[f64], d: usize, rank: usize) -> bool {
    if 4 * rank >= d {
        return false;
    }
    let mut comm = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..i {
            let v = dot(&a[i * d..(i + 1) * d], &b[j * d..(j + 1) * d])
                - dot(&a[j * d..(j + 1) * d], &b[i * d..(i + 1) * d]);
            comm[i * d + j] = v;
            comm[j * d + i] = -v;
        }
    }
    // Eigenvalues of C C^T are squared singular values. The Hessians
    // are normalized, so ignore values near the finite-difference floor.
    let mut gram = vec![0.0; d * d];
    for (i, u) in comm.chunks_exact(d).enumerate() {
        for (j, v) in comm.chunks_exact(d).enumerate().take(i + 1) {
            gram[i * d + j] = dot(u, v);
            gram[j * d + i] = gram[i * d + j];
        }
    }
    let (values, _) = linalg::sym_eig(&gram, d);
    values.iter().filter(|&&s| s > 1e-14).count() > 4 * rank
}

/// Discover the driver subspace of `target` around the typical point `x0` and fit a
/// [`MultiDriverCgtt`].
///
/// `x0` should lie in the typical set (a Pathfinder mean, a warmup draw): the anchors spread
/// from it in curvature units.
///
/// # Errors
/// [`VNextError::InvalidInput`] on a dimension mismatch; [`VNextError::Numerical`] when an
/// anchor leaves the support.
pub fn discover_conditional_subspace(
    target: &dyn Target,
    x0: &[f64],
    cfg: &DiscoveryConfig,
) -> Result<DiscoveryReport, VNextError> {
    discover_conditional_subspace_with_cancel(target, x0, cfg, || false)
}

/// Cancellable variant of [`discover_conditional_subspace`]: polls `cancel()` across Stage-1
/// anchors, Stage-2 `SO(d)` Levenberg–Marquardt iterations, hub growth, hub↔fiber swaps, and
/// held-out fiber verification. When cancelled before an exact certified splitting is found,
/// returns a clean identity [`DiscoveryReport`] with `rank = 0` and `certified = false`.
///
/// # Errors
/// [`VNextError::InvalidInput`] on a dimension mismatch; [`VNextError::Numerical`] when an
/// anchor leaves the support.
pub fn discover_conditional_subspace_with_cancel<F: Fn() -> bool>(
    target: &dyn Target,
    x0: &[f64],
    cfg: &DiscoveryConfig,
    cancel: F,
) -> Result<DiscoveryReport, VNextError> {
    let d = target.dim();
    if x0.len() != d || d == 0 {
        return Err(VNextError::InvalidInput(
            "x0 length must equal the target dimension".into(),
        ));
    }
    let cancelled_report =
        |grad_evals: usize, stage0_grad_evals: usize, stage0_relative_variation: f64| {
            DiscoveryReport {
                map: MultiDriverCgtt::identity(d),
                rank: 0,
                driver_projector: vec![0.0; d * d],
                declined_at_stage0: false,
                stage0_grad_evals,
                stage0_relative_variation,
                grad_evals,
                commuting_residual: f64::INFINITY,
                heldout_residual: 0.0,
                certified: false,
            }
        };
    if cancel() {
        return Ok(cancelled_report(0, 0, 0.0));
    }
    let mut ctr = Counter { target, n: 0 };

    // ---------------- Stage 0: constant-Hessian decline gate (<= 32 gradients). -------------
    let probes: Vec<Vec<f64>> = (0..4).map(|k| probe(cfg.seed, k, d)).collect();
    let offsets: Vec<Vec<f64>> = (4..7).map(|k| probe(cfg.seed, k, d)).collect();
    let mut base_hv = Vec::with_capacity(4);
    let eps0 = fd_scale(x0, cfg.fd_step);
    for v in &probes {
        base_hv.push(ctr.hvp(x0, v, eps0)?);
    }
    let base_norm = base_hv.iter().map(|h| norm(h)).fold(0.0_f64, f64::max);
    let mut variation = 0.0_f64;
    for off in &offsets {
        let xa: Vec<f64> = x0
            .iter()
            .zip(off)
            .map(|(a, b)| a + cfg.stage0_offset * b)
            .collect();
        let eps = fd_scale(&xa, cfg.fd_step);
        for (v, hb) in probes.iter().zip(&base_hv) {
            let hv = ctr.hvp(&xa, v, eps)?;
            let diff: Vec<f64> = hv.iter().zip(hb).map(|(a, b)| a - b).collect();
            variation = variation.max(norm(&diff));
        }
    }
    let rel_variation = if base_norm > 0.0 {
        variation / base_norm
    } else {
        variation
    };
    let stage0_evals = ctr.n;
    if rel_variation < cfg.stage0_rel_tol {
        return Ok(DiscoveryReport {
            map: MultiDriverCgtt::identity(d),
            rank: 0,
            driver_projector: vec![0.0; d * d],
            declined_at_stage0: true,
            stage0_grad_evals: stage0_evals,
            stage0_relative_variation: rel_variation,
            grad_evals: ctr.n,
            commuting_residual: 0.0,
            heldout_residual: 0.0,
            certified: true,
        });
    }
    if cancel() {
        return Ok(cancelled_report(ctr.n, stage0_evals, rel_variation));
    }

    // ---------------- Stage 1: equivariant anchors and Hessians. ----------------------------
    let g0 = ctr.grad(x0)?;
    // Lanczos seeds: the gradient, then the Stage-0 offset gradients' differences (all
    // equivariant up to the seeded probes, which only matter after a Krylov breakdown).
    let mut seeds = vec![g0.clone()];
    seeds.extend(base_hv.iter().cloned());
    let (basis, h0, cubic) = ctr.krylov_basis_and_hessian(x0, &seeds, cfg.fd_step)?;
    let dirs: Vec<Vec<f64>> = basis.iter().take(cfg.n_lanczos.min(d)).cloned().collect();
    let mut anchors: Vec<Vec<f64>> = vec![x0.to_vec()];
    for q in &dirs {
        let curv = dot(q, &linalg::matvec(&h0, d, d, q)).abs().max(1e-12);
        let t = (cfg.anchor_step / curv.sqrt()).min(cfg.anchor_cap);
        anchors.push(x0.iter().zip(q).map(|(a, b)| a + t * b).collect());
        anchors.push(x0.iter().zip(q).map(|(a, b)| a - t * b).collect());
    }
    let default_rank = (d / 2).min(if d > 12 { 3 } else { 6 });
    let r_max = cfg
        .max_rank
        .unwrap_or(default_rank)
        .min(d.saturating_sub(1));
    let n0 = frob(&h0).max(f64::MIN_POSITIVE);
    let mut fam = vec![h0.iter().map(|x| x / n0).collect::<Vec<f64>>()];
    let mut hessians = Vec::with_capacity(anchors.len() - 1);
    for a in &anchors[1..] {
        if cancel() {
            return Ok(cancelled_report(ctr.n, stage0_evals, rel_variation));
        }
        let h = ctr.hessian_in_basis(a, &basis, cfg.fd_step)?;
        if let Some(change) = normalized_change(&h0, n0, &h) {
            // Later anchors cannot repair an incompatible adjacent pair. Screen
            // as soon as both are available, skipping negligible changes as before.
            if d > 12 && incompatible_curvatures(&fam[fam.len() - 1], &change, d, r_max) {
                return Ok(cancelled_report(ctr.n, stage0_evals, rel_variation));
            }
            fam.push(change);
        }
        hessians.push(h);
    }
    if cancel()
        || (d > 12
            && hessians.iter().all(|h| {
                let diff = h.iter().zip(&h0).map(|(x, y)| (x - y).powi(2)).sum::<f64>();
                diff < 1e-6 * dot(&h0, &h0)
            }))
    {
        return Ok(cancelled_report(ctr.n, stage0_evals, rel_variation));
    }
    let fam_scale = fam.len() as f64;
    let problem = FrameProblem { family: &fam, d };

    // ---------------- Stage 2: hubs, frame, swaps. ------------------------------------------
    let mut sum = vec![0.0; d * d];
    for h in &fam {
        for (s, v) in sum.iter_mut().zip(h) {
            *s += v;
        }
    }
    let (_, v_init) = eig_sorted(&sum, d);
    let mut report = DiscoveryReport {
        map: MultiDriverCgtt::identity(d),
        rank: 0,
        driver_projector: vec![0.0; d * d],
        declined_at_stage0: false,
        stage0_grad_evals: stage0_evals,
        stage0_relative_variation: rel_variation,
        grad_evals: ctr.n,
        commuting_residual: f64::INFINITY,
        heldout_residual: 0.0,
        certified: false,
    };
    if d == 2 && r_max == 1 {
        let frames = planar_frames(&basis, cubic, &v_init, &h0);
        let data = AnchorData::new(&mut ctr, anchors, h0, hessians, g0)?;
        let mut best = f64::INFINITY;
        for v in frames {
            if cancel() {
                break;
            }
            let Ok(fit) = data.fit(&v, &[0], &[1]) else {
                continue;
            };
            if !fit.matches_anchors || !fit.span.is_finite() || fit.span < 0.25 {
                continue;
            }
            if let Some(err) = verify_pulled_back_fibers(&mut ctr, &fit.map, &fit.drivers, &cancel)
            {
                if err < best {
                    best = err;
                    report.driver_projector = fit.map.driver_projector();
                    report.map = fit.map;
                    report.rank = 1;
                    report.certified = true;
                }
            }
        }
        if !report.certified && cancel() {
            return Ok(cancelled_report(ctr.n, stage0_evals, rel_variation));
        }
        report.commuting_residual = 0.0; // No off-diagonal pairs in a scalar fiber.
        report.grad_evals = ctr.n;
        return Ok(report);
    }
    let path = grow_hubs(&problem, v_init, r_max, cfg, fam_scale, &cancel);
    let tol = cfg.exact_tol * fam_scale;
    let exact = path.iter().skip(1).find(|p| p.2 <= tol).cloned();
    if cancel() && exact.is_none() {
        return Ok(cancelled_report(ctr.n, stage0_evals, rel_variation));
    }
    let (mut v, mut hubs, mut cost, certified_exact) = match exact {
        Some((h, v, c)) => (v, h, c, true),
        None => match path
            .iter()
            .skip(1)
            .find(|p| p.2 <= cfg.approx_tol * fam_scale)
            .cloned()
        {
            Some((h, v, c)) => (v, h, c, false),
            None => {
                let mut eye = vec![0.0; d * d];
                for i in 0..d {
                    eye[i * d + i] = 1.0;
                }
                (eye, Vec::new(), f64::INFINITY, false)
            }
        },
    };
    if certified_exact && !hubs.is_empty() && !cancel() {
        let (vs, hs, cs) = swap_refine(&problem, v, hubs, cfg, fam_scale, &cancel);
        v = vs;
        hubs = hs;
        cost = cs;
    }
    if cost.is_finite() && !cancel() {
        // Polish to the floating-point floor: the searches stop at `exact_tol`, where the
        // frame is only accurate to `sqrt(exact_tol)`; the rotation-equivariance contract
        // needs the converged optimum, not the first point under the threshold.
        let (vp, cp) = problem.refine(&v, &hubs, cfg.lm_full_iters, 0.0, &cancel);
        v = vp;
        cost = cp;
    }
    if cancel() && !certified_exact {
        return Ok(cancelled_report(ctr.n, stage0_evals, rel_variation));
    }
    let r = hubs.len();
    let fib = problem.fiber(&hubs);
    let m = d - r;

    // ---------------- Held-out certification on midpoint anchors. ----------------------------
    let mut heldout = 0.0;
    if r > 0 && anchors.len() >= 5 {
        let mids = [
            anchors[1]
                .iter()
                .zip(&anchors[3])
                .map(|(a, b)| 0.5 * (a + b))
                .collect::<Vec<f64>>(),
            anchors[2]
                .iter()
                .zip(&anchors[4])
                .map(|(a, b)| 0.5 * (a + b))
                .collect::<Vec<f64>>(),
        ];
        let mut hfam = vec![fam[0].clone()];
        for x in &mids {
            if cancel() {
                return Ok(cancelled_report(ctr.n, stage0_evals, rel_variation));
            }
            let h = ctr.hessian_in_basis(x, &basis, cfg.fd_step)?;
            if let Some(change) = normalized_change(&h0, n0, &h) {
                hfam.push(change);
            }
        }
        let hp = FrameProblem { family: &hfam, d };
        heldout = hp.cost(&v, &hubs) / hfam.len() as f64;
    }
    // Midpoints stay in the first two Krylov directions. Radial coupling can be
    // invisible there, so also probe both signs of an oblique fiber direction.
    if r > 0 && m >= 2 {
        let f_cols: Vec<Vec<f64>> = fib
            .iter()
            .map(|&f| (0..d).map(|i| v[i * d + f]).collect())
            .collect();
        let u_fib: Vec<f64> = (0..d)
            .map(|i| f_cols.iter().map(|f| f[i]).sum::<f64>() / (m as f64).sqrt())
            .collect();
        let curv_fib = dot(&u_fib, &linalg::matvec(&h0, d, d, &u_fib))
            .abs()
            .max(1e-12);
        let t_fib = (cfg.anchor_step / curv_fib.sqrt()).min(cfg.anchor_cap);
        let mut b0_frob2 = 0.0;
        for fj in &f_cols {
            let hfj = linalg::matvec(&h0, d, d, fj);
            for fi in &f_cols {
                b0_frob2 += dot(fi, &hfj).powi(2);
            }
        }
        for sign in [1.0, -1.0] {
            if cancel() {
                return Ok(cancelled_report(ctr.n, stage0_evals, rel_variation));
            }
            let x_fib: Vec<f64> = x0
                .iter()
                .zip(&u_fib)
                .map(|(a, b)| a + sign * t_fib * b)
                .collect();
            let h_fd = fd_scale(&x_fib, cfg.fd_step);
            let mut block = vec![0.0; m * m];
            for (j, fj) in f_cols.iter().enumerate() {
                if cancel() {
                    return Ok(cancelled_report(ctr.n, stage0_evals, rel_variation));
                }
                let hv = ctr.hvp_richardson(&x_fib, fj, h_fd)?;
                for i in 0..m {
                    block[i * m + j] = dot(&f_cols[i], &hv);
                }
            }
            let mut off = 0.0;
            let mut tot = b0_frob2;
            for a in 0..m {
                for b in a..m {
                    let s = 0.5 * (block[a * m + b] + block[b * m + a]);
                    if a == b {
                        tot += s * s;
                    } else {
                        tot += 2.0 * s * s;
                        off += s * s;
                    }
                }
            }
            if tot > 0.0 {
                heldout = heldout.max(off / tot);
            }
        }
    }
    report.commuting_residual = cost / fam_scale;
    report.heldout_residual = heldout;
    if r > 0 {
        if cancel() {
            return Ok(cancelled_report(ctr.n, stage0_evals, rel_variation));
        }
        let data = AnchorData::new(&mut ctr, anchors, h0, hessians, g0)?;
        let fit = data.fit(&v, &hubs, &fib)?;
        if cancel() {
            return Ok(cancelled_report(ctr.n, stage0_evals, rel_variation));
        }
        report.certified = certified_exact
            && heldout <= cfg.certify_tol
            && fit.matches_anchors
            && fit.span.is_finite()
            && fit.span >= 0.20
            && verify_pulled_back_fibers(&mut ctr, &fit.map, &fit.drivers, &cancel).is_some();
        if !report.certified && cancel() {
            return Ok(cancelled_report(ctr.n, stage0_evals, rel_variation));
        }
        report.driver_projector = fit.map.driver_projector();
        report.map = fit.map;
        report.rank = r;
    }
    report.grad_evals = ctr.n;
    Ok(report)
}

struct AnchorFit {
    map: MultiDriverCgtt,
    drivers: Vec<Vec<f64>>,
    span: f64,
    matches_anchors: bool,
}

struct AnchorData {
    anchors: Vec<Vec<f64>>,
    hessians: Vec<Vec<f64>>,
    grads: Vec<Vec<f64>>,
}

impl AnchorData {
    fn new(
        ctr: &mut Counter<'_>,
        anchors: Vec<Vec<f64>>,
        h0: Vec<f64>,
        mut hessians: Vec<Vec<f64>>,
        g0: Vec<f64>,
    ) -> Result<Self, VNextError> {
        hessians.insert(0, h0);
        let mut grads = vec![g0];
        for a in &anchors[1..] {
            grads.push(ctr.grad(a)?);
        }
        Ok(Self {
            anchors,
            hessians,
            grads,
        })
    }

    // A standard normal fiber has score -eps, independent of the driver law.
    // Allow scale error to grow with |eps|, but check the center separately below.
    fn scores_match(&self, map: &MultiDriverCgtt) -> bool {
        self.anchors.iter().zip(&self.grads).all(|(z, g)| {
            let latent = map.inverse_latent(z);
            let grad = map.pullback_grad_latent(&latent, g);
            (map.rank()..map.dim()).all(|j| {
                let eps = latent[j];
                (grad[j] + eps).abs() <= 0.25 + 0.30 * eps.abs()
            })
        })
    }

    fn fit(&self, v: &[f64], hubs: &[usize], fib: &[usize]) -> Result<AnchorFit, VNextError> {
        let anchors = &self.anchors;
        let (r, m) = (hubs.len(), fib.len());
        let d = r + m;
        let mut w_a = vec![0.0; d * r];
        let mut w_b = vec![0.0; d * m];
        for i in 0..d {
            for (k, &h) in hubs.iter().enumerate() {
                w_a[i * r + k] = v[i * d + h];
            }
            for (j, &f) in fib.iter().enumerate() {
                w_b[i * m + j] = v[i * d + f];
            }
        }
        let a_pts: Vec<Vec<f64>> = anchors
            .iter()
            .map(|x| {
                (0..r)
                    .map(|k| (0..d).map(|i| w_a[i * r + k] * x[i]).sum())
                    .collect()
            })
            .collect();
        let mut span = 0.0_f64;
        let mut children = Vec::with_capacity(m);
        let mut slopes = vec![0.0; m * r];
        let mut local = Vec::with_capacity(m);
        let mut positive = true;
        for j in 0..m {
            let f: Vec<f64> = (0..d).map(|i| w_b[i * m + j]).collect();
            let mut ell = Vec::with_capacity(anchors.len());
            let mut mean = Vec::with_capacity(anchors.len());
            for ((x, h), g) in anchors.iter().zip(&self.hessians).zip(&self.grads) {
                let lam = -dot(&f, &linalg::matvec(h, d, d, &f));
                positive &= lam > 1e-12;
                let lam = lam.max(1e-12);
                ell.push(lam.ln());
                mean.push(dot(&f, x) + dot(&f, g) / lam);
            }
            let lo = ell.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = ell.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            span = span.max(hi - lo);
            children.push(fit_child(
                &a_pts,
                &ell,
                &mean,
                r,
                &mut slopes[j * r..(j + 1) * r],
            ));
            local.push((mean, ell));
        }
        let mut q = vec![0.0; m * m];
        for j in 0..m {
            q[j * m + j] = 1.0;
        }
        let map = MultiDriverCgtt::new(d, r, w_a, w_b, q, children)?.with_mean_slopes(slopes);
        // Reuse the Newton centers and log precisions from the fit. A periodic
        // center can agree at symmetric probes while missing the fit anchors.
        let matches_anchors = positive
            && self.scores_match(&map)
            && local.iter().enumerate().all(|(j, (mean, ell))| {
                a_pts.iter().enumerate().all(|(i, a)| {
                    let (mu, log_precision) = map.child_mean_log_precision(j, a);
                    (mu - mean[i]).abs() * (0.5 * ell[i]).exp() <= 0.35
                        && (log_precision - ell[i]).abs() <= 0.45
                })
            });
        Ok(AnchorFit {
            map,
            drivers: a_pts,
            span,
            matches_anchors,
        })
    }
}

/// Isolate the roots on [-1,1] between derivative zeros. Checking the extrema
/// themselves also captures double roots, which have no change of sign.
fn cubic_roots(coeff: [f64; 4]) -> Vec<f64> {
    let scale = coeff.iter().map(|x| x.abs()).fold(0.0, f64::max);
    if scale == 0.0 || !scale.is_finite() {
        return Vec::new();
    }
    let [a, b, c, d] = coeff.map(|x| x / scale);
    let eval = |x: f64| ((d * x + c) * x + b) * x + a;
    let mut cuts = vec![-1.0, 1.0];
    let disc = c * c - 3.0 * d * b;
    if disc >= 0.0 {
        let q = -c - disc.sqrt().copysign(c);
        for x in [q / (3.0 * d), b / q] {
            if x.abs() < 1.0 {
                cuts.push(x);
            }
        }
        // When c = b = 0 the only stationary point is zero.
        if q == 0.0 {
            cuts.push(0.0);
        }
    }
    cuts.sort_by(f64::total_cmp);
    let mut roots: Vec<_> = cuts
        .iter()
        .copied()
        .filter(|&x| eval(x).abs() <= 1e-14)
        .collect();
    for pair in cuts.windows(2) {
        let (mut lo, mut hi) = (pair[0], pair[1]);
        let left = eval(lo);
        if left * eval(hi) >= 0.0 {
            continue;
        }
        for _ in 0..55 {
            let mid = 0.5 * (lo + hi);
            if left * eval(mid) > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        roots.push(0.5 * (lo + hi));
    }
    roots
}

/// D³ log p[f,f,f] vanishes for a Gaussian fiber. Use both projective
/// charts so vertical roots and small leading coefficients are harmless.
fn planar_frames(basis: &[Vec<f64>], cubic: [f64; 4], init: &[f64], h0: &[f64]) -> Vec<Vec<f64>> {
    let mut frames: Vec<Vec<f64>> = Vec::new();
    let mut add = |x: f64, y: f64| {
        let n = x.hypot(y);
        let (x, y) = (x / n, y / n);
        if !frames.iter().any(|v| (x * v[1] + y * v[3]).abs() > 0.9999) {
            frames.push(vec![-y, x, x, y]);
        }
    };
    let mut reversed = cubic;
    reversed.reverse();
    for (swap, coeff) in [(false, cubic), (true, reversed)] {
        for t in cubic_roots(coeff) {
            let (c, s) = if swap { (t, 1.0) } else { (1.0, t) };
            add(
                c * basis[0][0] + s * basis[1][0],
                c * basis[0][1] + s * basis[1][1],
            );
        }
    }
    for v in [init, &eig_sorted(h0, 2).1] {
        add(v[0], v[2]);
        add(v[1], v[3]);
    }
    frames
}

/// Probe the *fitted* pullback at and beyond its anchors. For standard normal
/// fibers the score at zero vanishes and the score along u is exactly -t u.
fn verify_pulled_back_fibers<F: Fn() -> bool>(
    ctr: &mut Counter<'_>,
    map: &MultiDriverCgtt,
    a_pts: &[Vec<f64>],
    cancel: &F,
) -> Option<f64> {
    let pulled = CgttTarget::new(ctr.target, map).ok()?;
    let r = map.rank();
    let m = map.dim() - r;
    let u = 1.0 / (m as f64).sqrt();
    // The first anchor is x0, and the driver slice of inverse_latent is W_a^T x0.
    let a0 = &a_pts[0];
    let mut tests = vec![a0.clone()];
    for k in 0..r.min(2) {
        let span = a_pts
            .iter()
            .map(|a| (a[k] - a0[k]).abs())
            .fold(0.0, f64::max);
        // Break the symmetry when both endpoints land near periodic zeroes.
        let delta = (1.25 * span).max(0.5);
        for offset in [-1.0, 1.0, 0.37] {
            let mut a = a0.clone();
            a[k] += offset * delta;
            tests.push(a);
        }
    }
    let mut worst = 0.0_f64;
    for mut z in tests {
        if cancel() {
            return None;
        }
        let mut score = |t: f64| {
            z.truncate(r);
            z.resize(map.dim(), t * u);
            ctr.n += 1;
            let mut g = vec![0.0; map.dim()];
            let lp = pulled.log_density_grad(&z, &mut g);
            (lp.is_finite() && g.iter().all(|v| v.is_finite())).then_some(g)
        };
        let (g0, gp, gm) = (score(0.0)?, score(1.5)?, score(-1.5)?);
        let mut precision = 0.0;
        for j in r..map.dim() {
            let center = g0[j].abs();
            let linearity = (gp[j] + gm[j] - 2.0 * g0[j]).abs() / 3.0;
            if center > 0.25 || !(linearity <= 0.20) {
                return None;
            }
            worst = worst.max(center).max(linearity);
            precision += u * (gm[j] - gp[j]) / 3.0;
        }
        let err = (precision - 1.0_f64).abs();
        if !(0.65..=1.45).contains(&precision) || err > 0.40 {
            return None;
        }
        worst = worst.max(err);
    }
    Some(worst)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn affine_fiber_shear_preserves_inverse_and_pullback() {
        let anchors = vec![vec![-1.0], vec![0.0], vec![1.0]];
        let mut slope = vec![0.0];
        let child = fit_child(&anchors, &[1., 0., -1.], &[-1., 1., 3.], 1, &mut slope);
        let map = MultiDriverCgtt::new(2, 1, vec![1., 0.], vec![0., 1.], vec![1.], vec![child])
            .unwrap()
            .with_mean_slopes(slope);
        assert!((map.mean_slopes()[0] - 2.0).abs() < 1e-8);
        let x = [0.8, -0.5];
        let (z, log_det) = map.forward_latent(&x);
        assert!((z[1] - (1.0 + 2.0 * x[0] + x[1] * (0.5 * x[0]).exp())).abs() < 1e-7);
        assert!((log_det - 0.5 * x[0]).abs() < 1e-7);
        let back = map.inverse_latent(&z);
        assert!(back.iter().zip(x).all(|(a, b)| (a - b).abs() < 1e-12));
        let grad = map.pullback_grad_latent(&x, &[-z[0], -z[1]]);
        let value = |x: &[f64]| {
            let (z, lad) = map.forward_latent(x);
            lad - 0.5 * dot(&z, &z)
        };
        for j in 0..2 {
            let mut plus = x;
            let mut minus = x;
            plus[j] += 1e-5;
            minus[j] -= 1e-5;
            assert!((grad[j] - (value(&plus) - value(&minus)) / 2e-5).abs() < 1e-8);
        }
    }

    #[test]
    fn frame_problem_refine_r0_jacobi_and_r1_degenerate_fiber_eigenvalues() {
        // Build a random orthogonal rotation Q (d = 8).
        let d = 8;
        let mut q = vec![0.0; d * d];
        for j in 0..d {
            let mut v = probe(12345, j as u64, d);
            for _ in 0..2 {
                for k in 0..j {
                    let c: f64 = (0..d).map(|i| q[i * d + k] * v[i]).sum();
                    for i in 0..d {
                        v[i] -= c * q[i * d + k];
                    }
                }
            }
            let n = norm(&v);
            for i in 0..d {
                q[i * d + j] = v[i] / n;
            }
        }
        let mut eye = vec![0.0; d * d];
        for i in 0..d {
            eye[i * d + i] = 1.0;
        }

        // Case 1: r = 0 (commuting family diagonalized by Q) -> Cardoso-Souloumiac Jacobi.
        let fam_r0: Vec<Vec<f64>> = (0..5)
            .map(|k| {
                let mut diag = vec![0.0; d * d];
                for i in 0..d {
                    diag[i * d + i] = 1.0 + (((i + 1) * (k + 2)) % 11) as f64 * 0.3;
                }
                let mut hv = vec![0.0; d * d];
                let mut m = vec![0.0; d * d];
                congruence_into(&diag, &q, d, &mut hv, &mut m);
                m
            })
            .collect();
        let prob_r0 = FrameProblem { family: &fam_r0, d };
        let (v0, c0) = prob_r0.refine(&eye, &[], 40, 1e-22, &|| false);
        assert!(v0.iter().all(|x| x.is_finite()));
        assert!(c0 < 1e-20, "r=0 Jacobi residual too large: {c0:.3e}");

        // Case 2: r = 1 with DEGENERATE fiber eigenvalues (a_ff == 0 across all k) and
        // non-zero hub-fiber coupling -> Schur complement must handle D_22 == 0 cleanly!
        let fam_r1: Vec<Vec<f64>> = (0..6)
            .map(|k| {
                let mut h_loc = vec![0.0; d * d];
                let fib_eig = 0.5 + 0.4 * (k as f64);
                h_loc[0] = 2.0 + 0.3 * (k as f64);
                for i in 1..d {
                    h_loc[i * d + i] = fib_eig;
                    let cpl = 0.25 * ((i as f64) * 0.7 + (k as f64) * 0.3).sin();
                    h_loc[i] = cpl;
                    h_loc[i * d] = cpl;
                }
                let mut hv = vec![0.0; d * d];
                let mut m = vec![0.0; d * d];
                congruence_into(&h_loc, &q, d, &mut hv, &mut m);
                m
            })
            .collect();
        let prob_r1 = FrameProblem { family: &fam_r1, d };
        let (v1, c1) = prob_r1.refine(&eye, &[0], 60, 1e-20, &|| false);
        assert!(v1.iter().all(|x| x.is_finite()));
        assert!(
            c1 < 1e-18,
            "r=1 degenerate-fiber Schur residual too large: {c1:.3e}"
        );
    }
}

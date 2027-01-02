//! Euclidean mass-matrix representations (`LowRankDiagMetric`, `DenseSpdFactor`, `SpdBlock`,
//! `PlateSharedBlockMetric`) and zero-allocation hot-path linear algebra (`apply_inv_mass`,
//! `apply_whiten_*`, `kinetic_energy`, `sample_momentum`).

use faer::linalg::matmul::triangular::{self as tri_matmul, BlockStructure};
use faer::linalg::triangular_solve::solve_lower_triangular_in_place;
use faer::{MatMut, MatRef, Par};
use numenomics_core::rng::Substream;
use numenomics_core::simd;

use super::warmup::{INV_MASS_MAX, INV_MASS_MIN};
use super::{all_finite, finite_zero, norm_sq_slice};

/// Maximum number of low-rank basis directions stored by [`LowRankDiagMetric`].
pub(super) const MAX_LOW_RANK_DIRECTIONS: usize = 48;

/// Cap on fitted low-rank directions during Fisher subspace adaptation.
pub(super) const FIT_MAX_LOW_RANK_DIRECTIONS: usize = 16;

/// Lower eigenvalue clamp `lambda_min` for Fisher-coherent low-rank / block metric adjustments.
pub(super) const LOW_RANK_EIG_MIN: f64 = 0.01;

/// Upper eigenvalue clamp `lambda_max` for Fisher-coherent low-rank / block metric adjustments.
pub(super) const LOW_RANK_EIG_MAX: f64 = 100.0;

/// L1-resident tile length (`256 * 8 B = 2 KiB`) used to fuse low-rank basis projections,
/// linear combinations, and diagonal scaling without re-streaming length-`d` vectors.
pub(super) const LR_TILE: usize = 256;

/// Maximum coordinate block size `b` in a block-diagonal SPD metric factor (`BdLr`).
pub(super) const MAX_SPD_BLOCK_SIZE: usize = 12;

/// Maximum parameter dimension `d` supported by [`DenseSpdFactor`].
pub const MAX_DENSE_SPD_DIM: usize = 200;

/// Cap on global low-rank residual directions in `BlockDiagLowRankFisher` (`BdLr`).
pub(super) const BDLR_MAX_LOW_RANK_DIRECTIONS: usize = 8;

/// Full dense SPD factor (`2 <= d <= MAX_DENSE_SPD_DIM`) in diagonal-whitened coordinates.
///
/// Represents `A = L L^T` where:
/// - `chol_inv_mass` stores the row-major `d x d` lower-triangular Cholesky factor `L`
///   (`L_{ij} = 0` for `j > i`, `L_{ii} > 0`), and
/// - `chol_mass` stores the row-major `d x d` upper-triangular inverse transpose `R = L^{-T}`
///   (`R_{ij} = 0` for `j < i`) so `A^{-1} = R R^T`, `R^T = L^{-1}`, and all `O(d^2)`
///   triangular matvecs execute using stack buffers with zero heap allocations per step.
#[derive(Clone, Debug, PartialEq)]
pub struct DenseSpdFactor {
    dim: usize,
    pub(super) chol_inv_mass: Vec<f64>,
    chol_inv_mass_t: Vec<f64>,
    pub(super) chol_mass: Vec<f64>,
}

impl DenseSpdFactor {
    /// Construct a [`DenseSpdFactor`] from dimension `dim` (`2 <= dim <= MAX_DENSE_SPD_DIM`)
    /// and a row-major `dim x dim` lower-triangular Cholesky factor `L` (`A = L L^T`),
    /// computing `chol_mass = L^{-T}`.
    ///
    /// Returns `None` if `dim` is out of range, `chol_inv_mass.len() != dim * dim`,
    /// or `L` is non-finite / singular.
    #[must_use]
    pub fn from_lower_cholesky(dim: usize, chol_inv_mass: &[f64]) -> Option<Self> {
        if !(2..=MAX_DENSE_SPD_DIM).contains(&dim) || chol_inv_mass.len() != dim * dim {
            return None;
        }
        if !all_finite(chol_inv_mass) {
            return None;
        }
        let mut l_clean = vec![0.0_f64; dim * dim];
        let mut l_trans = vec![0.0_f64; dim * dim];
        for i in 0..dim {
            let diag = chol_inv_mass[i * dim + i];
            if !diag.is_finite() || diag <= 1e-12 {
                return None;
            }
            for j in 0..=i {
                let v = chol_inv_mass[i * dim + j];
                l_clean[i * dim + j] = v;
                l_trans[j * dim + i] = v;
            }
        }
        // Invert lower-triangular L -> L^{-1} via faer blocked triangular solve (Par::Seq).
        // `l_trans` is row-major L^T, i.e., column-major L with unit-stride columns.
        // Solving L * X = I into column-major `chol_mass` writes X[(i, j)] = (L^{-1})_{ij}
        // at `chol_mass[j * dim + i] = (L^{-T})_{ji}`, yielding row-major R = L^{-T} in place.
        let mut chol_mass = vec![0.0_f64; dim * dim];
        for i in 0..dim {
            chol_mass[i * dim + i] = 1.0;
        }
        solve_lower_triangular_in_place(
            MatRef::from_column_major_slice(&l_trans, dim, dim),
            MatMut::from_column_major_slice_mut(&mut chol_mass, dim, dim),
            Par::Seq,
        );
        simd::vzeroupper();
        if !all_finite(&chol_mass) {
            return None;
        }
        Some(Self {
            dim,
            chol_inv_mass: l_clean,
            chol_inv_mass_t: l_trans,
            chol_mass,
        })
    }

    /// Factor dimension `d`.
    #[inline]
    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Row-major `d x d` lower-triangular Cholesky factor `L` (`A = L L^T`).
    #[inline]
    #[must_use]
    pub fn chol_inv_mass(&self) -> &[f64] {
        &self.chol_inv_mass
    }

    /// Row-major `d x d` upper-triangular inverse-transpose factor `R = L^{-T}` (`A^{-1} = R R^T`).
    #[inline]
    #[must_use]
    pub fn chol_mass(&self) -> &[f64] {
        &self.chol_mass
    }

    /// Exact `ln det(A) = 2 * sum_i ln(L_{ii})`.
    #[inline]
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn log_det_inv_mass(&self) -> f64 {
        let d = self.dim;
        let mut acc = 0.0_f64;
        for i in 0..d {
            acc += self.chol_inv_mass[i * d + i].ln();
        }
        2.0 * acc
    }

    /// In-place `v <- L * v` using a stack buffer and 4-row SIMD lower-triangular matvec.
    #[inline]
    fn apply_l_in_place(&self, v: &mut [f64]) {
        let d = self.dim;
        assert_eq!(v.len(), d);
        let mut x = [0.0_f64; MAX_DENSE_SPD_DIM];
        x[..d].copy_from_slice(v);
        simd::lower_tri_matvec(&self.chol_inv_mass, d, &x[..d], v);
    }

    /// In-place `v <- L^T * v` using pre-transposed upper-triangular `L^T` and 4-row SIMD matvec.
    #[inline]
    pub(super) fn apply_lt_in_place(&self, v: &mut [f64]) {
        let d = self.dim;
        assert_eq!(v.len(), d);
        let mut x = [0.0_f64; MAX_DENSE_SPD_DIM];
        x[..d].copy_from_slice(v);
        simd::upper_tri_matvec(&self.chol_inv_mass_t, d, &x[..d], v);
    }

    /// In-place `v <- R * v = L^{-T} * v` using 4-row SIMD upper-triangular matvec.
    #[inline]
    fn apply_r_in_place(&self, v: &mut [f64]) {
        let d = self.dim;
        assert_eq!(v.len(), d);
        let mut x = [0.0_f64; MAX_DENSE_SPD_DIM];
        x[..d].copy_from_slice(v);
        simd::upper_tri_matvec(&self.chol_mass, d, &x[..d], v);
    }

    /// In-place `v <- R^T * v = L^{-1} * v` using a stack buffer and unit-stride row-major axpy.
    #[inline]
    pub(super) fn apply_rt_in_place(&self, v: &mut [f64]) {
        let d = self.dim;
        assert_eq!(v.len(), d);
        let mut x = [0.0_f64; MAX_DENSE_SPD_DIM];
        x[..d].copy_from_slice(v);
        v.fill(0.0);
        for (j, &xj) in x[..d].iter().enumerate() {
            let row = j * d;
            axpy_slice(&mut v[j..d], xj, &self.chol_mass[row + j..row + d]);
        }
    }
}

/// Small dense SPD block factor (`2 <= b <= 12`) in diagonal-whitened coordinates.
///
/// Represents `M_block^{-1} = L L^T` on the disjoint coordinate subset `indices`, where:
/// - `chol_inv_mass` stores the row-major `b x b` lower-triangular Cholesky factor `L`
///   (`L_{ij} = 0` for `j > i`, `L_{ii} > 0`), and
/// - `chol_mass` stores the row-major `b x b` upper-triangular inverse transpose `R = L^{-T}`
///   (`R_{ij} = 0` for `j < i`) so `M_block = R R^T`, `R^T = L^{-1}`, and all `O(b^2)`
///   block matvecs (`L`, `L^T`, `L^{-T}`, `L^{-1}`) execute with zero heap allocations.
#[derive(Clone, Debug, PartialEq)]
pub struct SpdBlock {
    /// Distinct parameter indices belonging to this block (`2 <= len <= 12`).
    pub indices: Vec<usize>,
    /// Row-major `b x b` lower-triangular Cholesky factor `L` (`M_block^{-1} = L L^T`).
    pub chol_inv_mass: Vec<f64>,
    /// Row-major `b x b` upper-triangular factor `R = L^{-T}` (`M_block = R R^T`).
    pub chol_mass: Vec<f64>,
}

impl SpdBlock {
    /// Construct an [`SpdBlock`] from coordinate indices and a row-major `b x b`
    /// lower-triangular Cholesky factor `L` (`M_block^{-1} = L L^T`), automatically
    /// computing `chol_mass = L^{-T}`.
    ///
    /// Returns `None` if `indices.len()` is outside `2..=12`, `chol_inv_mass.len() != b * b`,
    /// or `L` is non-finite / singular.
    #[must_use]
    pub fn from_lower_cholesky(indices: Vec<usize>, chol_inv_mass: &[f64]) -> Option<Self> {
        let b = indices.len();
        if !(2..=MAX_SPD_BLOCK_SIZE).contains(&b) || chol_inv_mass.len() != b * b {
            return None;
        }
        if !all_finite(chol_inv_mass) {
            return None;
        }
        let mut l_clean = vec![0.0_f64; b * b];
        for i in 0..b {
            let diag = chol_inv_mass[i * b + i];
            if !diag.is_finite() || diag <= 1e-12 {
                return None;
            }
            for j in 0..=i {
                l_clean[i * b + j] = chol_inv_mass[i * b + j];
            }
        }
        // Invert lower-triangular L -> L^{-1}, then transpose to upper-triangular R = L^{-T}.
        let mut l_inv = vec![0.0_f64; b * b];
        for i in 0..b {
            let inv_d = l_clean[i * b + i].recip();
            l_inv[i * b + i] = inv_d;
            for j in 0..i {
                let mut sum = 0.0_f64;
                for k in j..i {
                    sum += l_clean[i * b + k] * l_inv[k * b + j];
                }
                l_inv[i * b + j] = -sum * inv_d;
            }
        }
        if !all_finite(&l_inv) {
            return None;
        }
        let mut chol_mass = vec![0.0_f64; b * b];
        for i in 0..b {
            for j in 0..=i {
                chol_mass[j * b + i] = l_inv[i * b + j];
            }
        }
        Some(Self {
            indices,
            chol_inv_mass: l_clean,
            chol_mass,
        })
    }

    /// Block dimension `b`.
    #[inline]
    #[must_use]
    pub fn block_dim(&self) -> usize {
        self.indices.len()
    }

    /// Exact `ln det(M_block^{-1}) = 2 * sum_i ln(L_{ii})`.
    #[inline]
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn log_det_inv_mass(&self) -> f64 {
        let b = self.indices.len();
        let mut acc = 0.0_f64;
        for i in 0..b {
            acc += self.chol_inv_mass[i * b + i].ln();
        }
        2.0 * acc
    }

    /// In-place `v[B] <- L * v[B]`.
    #[inline]
    fn apply_l_in_place(&self, v: &mut [f64]) {
        let b = self.indices.len();
        let mut x = [0.0_f64; MAX_SPD_BLOCK_SIZE];
        for (r, &idx) in self.indices.iter().enumerate() {
            x[r] = v[idx];
        }
        for i in 0..b {
            let row = i * b;
            let mut sum = 0.0_f64;
            for (j, &xj) in x.iter().enumerate().take(i + 1) {
                sum += self.chol_inv_mass[row + j] * xj;
            }
            v[self.indices[i]] = sum;
        }
    }

    /// Fused in-place block inverse-mass application on `out[B] = D_B^{1/2} L_B L_B^T D_B^{1/2} p[B]`.
    #[inline]
    fn apply_inv_mass_into(&self, p: &[f64], scales: &[f64], out: &mut [f64]) {
        let b = self.indices.len();
        let mut x = [0.0_f64; MAX_SPD_BLOCK_SIZE];
        let mut t = [0.0_f64; MAX_SPD_BLOCK_SIZE];
        for (r, &idx) in self.indices.iter().enumerate() {
            x[r] = scales[idx] * p[idx];
        }
        // t = L^T * x (row-wise axpy over row-major L)
        for (j, &xj) in x.iter().enumerate().take(b) {
            let row = j * b;
            for (ti, &lji) in t.iter_mut().take(j + 1).zip(&self.chol_inv_mass[row..]) {
                *ti += lji * xj;
            }
        }
        // out[idx] = s[idx] * (L * t)[i]
        for (i, &idx) in self.indices.iter().enumerate() {
            let row = i * b;
            let mut sum = 0.0_f64;
            for (&lij, &tj) in self.chol_inv_mass[row..=(row + i)].iter().zip(&t) {
                sum += lij * tj;
            }
            out[idx] = scales[idx] * sum;
        }
    }

    /// In-place `v[B] <- L^T * v[B]`.
    #[inline]
    pub(super) fn apply_lt_in_place(&self, v: &mut [f64]) {
        let b = self.indices.len();
        let mut x = [0.0_f64; MAX_SPD_BLOCK_SIZE];
        let mut y = [0.0_f64; MAX_SPD_BLOCK_SIZE];
        for (r, &idx) in self.indices.iter().enumerate() {
            x[r] = v[idx];
        }
        for (j, &xj) in x.iter().enumerate().take(b) {
            let row = j * b;
            for (yi, &lji) in y.iter_mut().take(j + 1).zip(&self.chol_inv_mass[row..]) {
                *yi += lji * xj;
            }
        }
        for (i, &idx) in self.indices.iter().enumerate() {
            v[idx] = y[i];
        }
    }

    /// In-place `v[B] <- L^{-T} * v[B]` (`chol_mass * v[B]`).
    #[inline]
    fn apply_r_in_place(&self, v: &mut [f64]) {
        let b = self.indices.len();
        let mut x = [0.0_f64; MAX_SPD_BLOCK_SIZE];
        for (r, &idx) in self.indices.iter().enumerate() {
            x[r] = v[idx];
        }
        for i in 0..b {
            let row = i * b;
            let mut sum = 0.0_f64;
            for (j, &xj) in x.iter().enumerate().take(b).skip(i) {
                sum += self.chol_mass[row + j] * xj;
            }
            v[self.indices[i]] = sum;
        }
    }

    /// In-place `v[B] <- L^{-1} * v[B]` (`chol_mass^T * v[B]`).
    #[inline]
    pub(super) fn apply_rt_in_place(&self, v: &mut [f64]) {
        let b = self.indices.len();
        let mut x = [0.0_f64; MAX_SPD_BLOCK_SIZE];
        for (r, &idx) in self.indices.iter().enumerate() {
            x[r] = v[idx];
        }
        for i in 0..b {
            let mut sum = 0.0_f64;
            for (j, &xj) in x.iter().enumerate().take(i + 1) {
                sum += self.chol_mass[j * b + i] * xj;
            }
            v[self.indices[i]] = sum;
        }
    }
}

/// Plate-shared block-diagonal SPD factor (`I_K ⊗ B`) in diagonal-whitened coordinates.
///
/// Pools `K * n` whitened samples from `K` exchangeable coordinate blocks of equal size `m`
/// (e.g. `K = 8` BNN hidden units of size `m = 30`) into a SINGLE regularized `m × m` SPD
/// Fisher geometric-mean block `B = L L^T`, applied identically to every plate unit in
/// `O(K m^2)` time with zero heap allocations on the hot path.
#[derive(Clone, Debug, PartialEq)]
pub struct PlateSharedBlockMetric {
    /// `K` disjoint coordinate blocks, each of length `block_dim`.
    block_indices: Vec<Vec<usize>>,
    /// Equal block size `m` (`2 <= m <= MAX_DENSE_SPD_DIM`).
    block_dim: usize,
    /// Shared row-major `m × m` lower-triangular Cholesky factor `L` (`B = L L^T`).
    chol_inv_mass: Vec<f64>,
    /// Pre-transposed row-major `m × m` upper-triangular factor `L^T`.
    chol_inv_mass_t: Vec<f64>,
    /// Shared row-major `m × m` upper-triangular inverse transpose `R = L^{-T}` (`B^{-1} = R R^T`).
    chol_mass: Vec<f64>,
    /// Precomputed row-major symmetric `B = L L^T` for single-pass `apply_inv_mass`.
    inv_mass_block: Vec<f64>,
}

impl PlateSharedBlockMetric {
    /// Construct from disjoint equal-length `block_indices` and a row-major `m × m`
    /// lower-triangular Cholesky factor `L` (`B = L L^T`).
    #[must_use]
    pub fn from_lower_cholesky(
        dim: usize,
        block_indices: Vec<Vec<usize>>,
        chol_inv_mass: &[f64],
    ) -> Option<Self> {
        let k_blocks = block_indices.len();
        if k_blocks == 0 {
            return None;
        }
        let m = block_indices[0].len();
        if !(2..=MAX_DENSE_SPD_DIM).contains(&m) || chol_inv_mass.len() != m * m {
            return None;
        }
        let mut used = vec![false; dim];
        for blk in &block_indices {
            if blk.len() != m {
                return None;
            }
            for &idx in blk {
                if idx >= dim || used[idx] {
                    return None;
                }
                used[idx] = true;
            }
        }
        let df = DenseSpdFactor::from_lower_cholesky(m, chol_inv_mass)?;
        let inv_mass_block = lower_tri_gram_from_col_major(&df.chol_inv_mass_t, m);
        Some(Self {
            block_indices,
            block_dim: m,
            chol_inv_mass: df.chol_inv_mass,
            chol_inv_mass_t: df.chol_inv_mass_t,
            chol_mass: df.chol_mass,
            inv_mass_block,
        })
    }

    /// Number of exchangeable plate units `K`.
    #[inline]
    #[must_use]
    pub fn num_units(&self) -> usize {
        self.block_indices.len()
    }

    /// Block dimension `m` per plate unit.
    #[inline]
    #[must_use]
    pub const fn block_dim(&self) -> usize {
        self.block_dim
    }

    /// Exact `ln det(I_K ⊗ B) = K * 2 * sum_i ln(L_{ii})`.
    #[inline]
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn log_det_inv_mass(&self) -> f64 {
        let m = self.block_dim;
        let mut acc = 0.0_f64;
        for i in 0..m {
            acc += self.chol_inv_mass[i * m + i].ln();
        }
        (self.block_indices.len() as f64) * 2.0 * acc
    }

    #[inline]
    fn apply_block_l_in_place(&self, v: &mut [f64]) {
        let m = self.block_dim;
        let mut x = [0.0_f64; MAX_DENSE_SPD_DIM];
        let mut y = [0.0_f64; MAX_DENSE_SPD_DIM];
        for blk in &self.block_indices {
            for (r, &idx) in blk.iter().enumerate() {
                x[r] = v[idx];
            }
            simd::lower_tri_matvec(&self.chol_inv_mass, m, &x[..m], &mut y[..m]);
            for (r, &idx) in blk.iter().enumerate() {
                v[idx] = y[r];
            }
        }
    }

    #[inline]
    fn apply_block_lt_in_place(&self, v: &mut [f64]) {
        let m = self.block_dim;
        let mut x = [0.0_f64; MAX_DENSE_SPD_DIM];
        let mut y = [0.0_f64; MAX_DENSE_SPD_DIM];
        for blk in &self.block_indices {
            for (r, &idx) in blk.iter().enumerate() {
                x[r] = v[idx];
            }
            simd::upper_tri_matvec(&self.chol_inv_mass_t, m, &x[..m], &mut y[..m]);
            for (r, &idx) in blk.iter().enumerate() {
                v[idx] = y[r];
            }
        }
    }

    #[inline]
    fn apply_block_r_in_place(&self, v: &mut [f64]) {
        let m = self.block_dim;
        let mut x = [0.0_f64; MAX_DENSE_SPD_DIM];
        let mut y = [0.0_f64; MAX_DENSE_SPD_DIM];
        for blk in &self.block_indices {
            for (r, &idx) in blk.iter().enumerate() {
                x[r] = v[idx];
            }
            simd::upper_tri_matvec(&self.chol_mass, m, &x[..m], &mut y[..m]);
            for (r, &idx) in blk.iter().enumerate() {
                v[idx] = y[r];
            }
        }
    }

    #[inline]
    fn apply_block_rt_in_place(&self, v: &mut [f64]) {
        let m = self.block_dim;
        let mut x = [0.0_f64; MAX_DENSE_SPD_DIM];
        let mut y = [0.0_f64; MAX_DENSE_SPD_DIM];
        for blk in &self.block_indices {
            for (r, &idx) in blk.iter().enumerate() {
                x[r] = v[idx];
            }
            y[..m].fill(0.0);
            for (j, &xj) in x[..m].iter().enumerate() {
                let row = j * m;
                axpy_slice(&mut y[j..m], xj, &self.chol_mass[row + j..row + m]);
            }
            for (r, &idx) in blk.iter().enumerate() {
                v[idx] = y[r];
            }
        }
    }

    #[inline]
    pub(super) fn apply_inv_mass_scaled(&self, p: &[f64], scales: &[f64], out: &mut [f64]) {
        let m = self.block_dim;
        let mut x = [0.0_f64; MAX_DENSE_SPD_DIM];
        let mut y = [0.0_f64; MAX_DENSE_SPD_DIM];
        for (i, (&si, &pi)) in scales.iter().zip(p).enumerate() {
            out[i] = si * si * pi;
        }
        for blk in &self.block_indices {
            for (r, &idx) in blk.iter().enumerate() {
                x[r] = scales[idx] * p[idx];
            }
            simd::gemv_row_major(&self.inv_mass_block, m, m, &x[..m], &mut y[..m]);
            for (r, &idx) in blk.iter().enumerate() {
                out[idx] = scales[idx] * y[r];
            }
        }
    }

    #[inline]
    fn kinetic_energy_delta(&self, p: &[f64], scales: &[f64]) -> f64 {
        let m = self.block_dim;
        let mut d_p = [0.0_f64; MAX_DENSE_SPD_DIM];
        let mut lt_p = [0.0_f64; MAX_DENSE_SPD_DIM];
        let mut delta = 0.0_f64;
        for blk in &self.block_indices {
            let mut old_sq = 0.0_f64;
            for (r, &idx) in blk.iter().enumerate() {
                let sp = scales[idx] * p[idx];
                d_p[r] = sp;
                old_sq += sp * sp;
            }
            simd::upper_tri_matvec(&self.chol_inv_mass_t, m, &d_p[..m], &mut lt_p[..m]);
            let new_sq = simd::norm_sq(&lt_p[..m]);
            delta += new_sq - old_sq;
        }
        delta
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct DenseMetricCache {
    factor: DenseSpdFactor,
    /// Precomputed row-major symmetric `M^{-1} = D^{1/2} L L^T D^{1/2}`.
    pub(super) inv_mass_full: Vec<f64>,
    /// Precomputed row-major upper-triangular `U = L^T D^{1/2}`.
    lt_scaled: Vec<f64>,
}

/// Diagonal-plus-block-diagonal-plus-low-rank (`BdLr`) Euclidean metric (`O(k d + sum b^2)` per
/// step, zero `O(d^2)` matrices).
///
/// Represents the exact whitening factor `S = D^{1/2} L_blk C_lr`, where:
/// - `D = diag(inv_mass_diag)` has strictly positive entries,
/// - `L_blk` is block-diagonal lower-triangular (`L_B` on disjoint small blocks `b <= 12`, `I` elsewhere),
/// - `C_lr = I + sum_{m=0}^{k-1} (lambda_m^{1/2} - 1) u_m u_m^T` with orthonormal `{u_m}`.
///
/// Hence:
/// - `M^{-1} = S S^T = D^{1/2} L_blk (I + sum_m (lambda_m - 1) u_m u_m^T) L_blk^T D^{1/2}`
/// - `M^{1/2} = S^{-T} = D^{-1/2} L_blk^{-T} (I + sum_m (lambda_m^{-1/2} - 1) u_m u_m^T)`
///
/// Because `M = M^{1/2} (M^{1/2})^T` and `(M^{1/2})^T M^{-1} M^{1/2} = I`, drawing
/// `z ~ N(0, I)` and setting `p = M^{1/2} z` yields exact `p ~ N(0, M)` with kinetic
/// energy `0.5 * p^T M^{-1} p = 0.5 * ||z||^2`.
#[derive(Clone, Debug, PartialEq)]
pub struct LowRankDiagMetric {
    /// Diagonal inverse mass `D` (strictly positive).
    pub(super) inv_mass_diag: Vec<f64>,
    /// Optional boxed full dense SPD factor + fused `M^{-1}` / `L^T D^{1/2}` caches
    /// (`d <= MAX_DENSE_SPD_DIM`). Boxed so diagonal/BdLr metrics stay compact.
    pub(super) dense: Option<Box<DenseMetricCache>>,
    /// Optional boxed plate-shared block-diagonal SPD factor (`I_K ⊗ B`).
    pub(super) plate: Option<Box<PlateSharedBlockMetric>>,
    /// Optional disjoint small SPD blocks (`b <= 12`) applied in diagonal-whitened coordinates.
    pub(super) blocks: Vec<SpdBlock>,
    /// Up to `k <= 16` orthonormal rank-1 directions `u_m` in block-whitened coordinates.
    pub(super) basis: Vec<Vec<f64>>,
    /// Bounded eigenvalue adjustments `lambda_m - 1.0` (`lambda_m in [0.05, 20.0]`).
    pub(super) eig_delta: Vec<f64>,
    /// Flat row-major `[k * d]` contiguous copy of `basis` for cache-local SIMD hot paths.
    pub(super) basis_flat: Vec<f64>,
    /// Precomputed `D^{1/2}` (`inv_mass_diag[i].sqrt()`).
    pub(super) sqrt_inv_mass: Vec<f64>,
    /// Precomputed `D^{-1/2}` (`inv_mass_diag[i].sqrt().recip()`).
    pub(super) sqrt_mass: Vec<f64>,
    /// Precomputed `lambda_m^{-1/2} - 1.0` for `O(k d)` momentum sampling and inverse whitening.
    pub(super) inv_sqrt_eig_delta: Vec<f64>,
    /// Precomputed `lambda_m^{1/2} - 1.0` for `O(k d)` forward whitening (`S_lr`) and force pullback (`S_lr^T`).
    pub(super) sqrt_eig_delta: Vec<f64>,
}

impl LowRankDiagMetric {
    /// Construct a purely diagonal metric (`k = 0`, zero blocks) from `inv_mass_diag`.
    #[must_use]
    pub fn diagonal(inv_mass_diag: &[f64]) -> Self {
        let mut clean = Vec::with_capacity(inv_mass_diag.len());
        let mut sqrt_inv_mass = Vec::with_capacity(inv_mass_diag.len());
        let mut sqrt_mass = Vec::with_capacity(inv_mass_diag.len());
        for &v in inv_mass_diag {
            let safe = if v.is_finite() && v > 0.0 {
                v.clamp(INV_MASS_MIN, INV_MASS_MAX)
            } else {
                1.0
            };
            let s = safe.sqrt();
            clean.push(safe);
            sqrt_inv_mass.push(s);
            sqrt_mass.push(s.recip());
        }
        Self {
            inv_mass_diag: clean,
            dense: None,
            plate: None,
            blocks: Vec::new(),
            basis: Vec::new(),
            eig_delta: Vec::new(),
            basis_flat: Vec::new(),
            sqrt_inv_mass,
            sqrt_mass,
            inv_sqrt_eig_delta: Vec::new(),
            sqrt_eig_delta: Vec::new(),
        }
    }

    /// Precompute fused dense matrices `lt_scaled = L^T D^{1/2}` and
    /// `inv_mass_full = D^{1/2} L L^T D^{1/2}` so hot-path `apply_inv_mass`,
    /// `kinetic_energy`, and `no_u_turn_rho` execute in a single SIMD pass.
    pub(super) fn install_dense(&mut self, df: DenseSpdFactor) {
        let d = df.dim;
        let s = &self.sqrt_inv_mass[..d];
        let mut lt_scaled = vec![0.0_f64; d * d];
        for i in 0..d {
            let row = i * d;
            for j in i..d {
                lt_scaled[row + j] = df.chol_inv_mass_t[row + j] * s[j];
            }
        }
        // `lt_scaled` is row-major L^T D^{1/2}, so viewed column-major it is D^{1/2} L
        // (lower triangular with unit-stride columns). Its Gram matrix is D^{1/2} L L^T D^{1/2}.
        let m_inv = lower_tri_gram_from_col_major(&lt_scaled, d);
        self.dense = Some(Box::new(DenseMetricCache {
            factor: df,
            inv_mass_full: m_inv,
            lt_scaled,
        }));
    }

    /// Construct a purely diagonal metric (`k = 0`, zero blocks) from whitening scales `s_j`,
    /// setting `inv_mass_diag[j] = scales[j] * scales[j]`.
    #[must_use]
    pub fn from_diag_scales(scales: &[f64]) -> Self {
        let min_s = INV_MASS_MIN.sqrt();
        let max_s = INV_MASS_MAX.sqrt();
        let mut clean = Vec::with_capacity(scales.len());
        let mut sqrt_inv_mass = Vec::with_capacity(scales.len());
        let mut sqrt_mass = Vec::with_capacity(scales.len());
        for &s in scales {
            let safe_s = if s.is_finite() && s > 0.0 {
                s.clamp(min_s, max_s)
            } else {
                1.0
            };
            clean.push(safe_s * safe_s);
            sqrt_inv_mass.push(safe_s);
            sqrt_mass.push(safe_s.recip());
        }
        Self {
            inv_mass_diag: clean,
            dense: None,
            plate: None,
            blocks: Vec::new(),
            basis: Vec::new(),
            eig_delta: Vec::new(),
            basis_flat: Vec::new(),
            sqrt_inv_mass,
            sqrt_mass,
            inv_sqrt_eig_delta: Vec::new(),
            sqrt_eig_delta: Vec::new(),
        }
    }

    /// Construct a metric carrying a frozen plate-shared block-diagonal SPD factor
    /// (`M^{-1} = D^{1/2} (I_K ⊗ B) D^{1/2}` where `B = L L^T`).
    ///
    /// Falls back to [`Self::diagonal`] if validation or Cholesky inversion fails.
    #[must_use]
    pub fn from_plate_shared_blocks(
        inv_mass_diag: &[f64],
        block_indices: Vec<Vec<usize>>,
        chol_block: &[f64],
    ) -> Self {
        let mut metric = Self::diagonal(inv_mass_diag);
        if let Some(plate) = PlateSharedBlockMetric::from_lower_cholesky(
            inv_mass_diag.len(),
            block_indices,
            chol_block,
        ) {
            metric.plate = Some(Box::new(plate));
        }
        metric
    }

    /// Construct a metric carrying a full dense SPD factor (`M^{-1} = D^{1/2} L L^T D^{1/2}`)
    /// from diagonal inverse mass entries and a row-major lower-triangular Cholesky factor `L`.
    ///
    /// Falls back to [`Self::diagonal`] if [`DenseSpdFactor::from_lower_cholesky`] fails.
    #[must_use]
    pub fn from_dense_cholesky(inv_mass_diag: &[f64], chol_inv_mass: &[f64]) -> Self {
        let mut metric = Self::diagonal(inv_mass_diag);
        if let Some(df) = DenseSpdFactor::from_lower_cholesky(inv_mass_diag.len(), chol_inv_mass) {
            metric.install_dense(df);
        }
        metric
    }

    /// Construct a [`LowRankDiagMetric`] from diagonal entries, whitened basis directions,
    /// and eigenvalue adjustments `lambda_m - 1.0`, sanitizing bounds and enforcing exact
    /// basis orthonormality (`k <= 16`, `lambda_m in [0.05, 20.0]`).
    #[must_use]
    pub fn from_parts(inv_mass_diag: &[f64], basis: Vec<Vec<f64>>, eig_delta: &[f64]) -> Self {
        Self::from_parts_with_blocks(inv_mass_diag, Vec::new(), basis, eig_delta)
    }

    /// Construct a block-diagonal + low-rank (`BdLr`) [`LowRankDiagMetric`] from diagonal entries,
    /// disjoint [`SpdBlock`]s, block-whitened basis directions, and eigenvalue adjustments
    /// `lambda_m - 1.0`, sanitizing bounds, enforcing block disjointness, and orthonormalizing
    /// the low-rank basis.
    #[must_use]
    pub fn from_parts_with_blocks(
        inv_mass_diag: &[f64],
        blocks: Vec<SpdBlock>,
        basis: Vec<Vec<f64>>,
        eig_delta: &[f64],
    ) -> Self {
        let dim = inv_mass_diag.len();
        let mut metric = Self::diagonal(inv_mass_diag);

        if !blocks.is_empty() {
            let mut used = vec![false; dim];
            let mut clean_blocks = Vec::with_capacity(blocks.len());
            for blk in blocks {
                let b = blk.indices.len();
                if !(2..=MAX_SPD_BLOCK_SIZE).contains(&b)
                    || blk.chol_inv_mass.len() != b * b
                    || blk.chol_mass.len() != b * b
                {
                    continue;
                }
                let mut indices_ok = true;
                let mut local_seen = [usize::MAX; MAX_SPD_BLOCK_SIZE];
                for (r, &idx) in blk.indices.iter().enumerate() {
                    if idx >= dim || used[idx] || local_seen[..r].contains(&idx) {
                        indices_ok = false;
                        break;
                    }
                    local_seen[r] = idx;
                }
                if !indices_ok {
                    continue;
                }
                if let Some(clean_blk) =
                    SpdBlock::from_lower_cholesky(blk.indices, &blk.chol_inv_mass)
                {
                    for &idx in &clean_blk.indices {
                        used[idx] = true;
                    }
                    clean_blocks.push(clean_blk);
                }
            }
            metric.blocks = clean_blocks;
        }

        let max_k = basis
            .len()
            .min(eig_delta.len())
            .min(MAX_LOW_RANK_DIRECTIONS)
            .min(dim);
        if max_k == 0 {
            return metric;
        }

        let mut clean_basis: Vec<Vec<f64>> = Vec::with_capacity(max_k);
        let mut clean_delta: Vec<f64> = Vec::with_capacity(max_k);
        let mut clean_inv_sqrt: Vec<f64> = Vec::with_capacity(max_k);
        let mut clean_sqrt: Vec<f64> = Vec::with_capacity(max_k);

        for (u_raw, &delta_raw) in basis.into_iter().zip(eig_delta.iter()).take(max_k) {
            if u_raw.len() != dim || !delta_raw.is_finite() || !all_finite(&u_raw) {
                continue;
            }
            let mut u = u_raw;
            // Double modified Gram-Schmidt against accepted basis vectors.
            for _pass in 0..2 {
                for prev in &clean_basis {
                    let proj = simd::dot(&u, prev);
                    axpy_slice(&mut u, -proj, prev);
                }
            }
            let norm = norm_sq_slice(&u).sqrt();
            if !norm.is_finite() || norm <= 1e-6 {
                continue;
            }
            let inv_norm = norm.recip();
            for ui in &mut u {
                *ui *= inv_norm;
            }
            let lam = (1.0 + delta_raw).clamp(LOW_RANK_EIG_MIN, LOW_RANK_EIG_MAX);
            let sqrt_lam = lam.sqrt();
            clean_basis.push(u);
            clean_delta.push(lam - 1.0);
            clean_inv_sqrt.push(sqrt_lam.recip() - 1.0);
            clean_sqrt.push(sqrt_lam - 1.0);
        }

        let mut basis_flat = Vec::with_capacity(clean_basis.len() * dim);
        for u in &clean_basis {
            basis_flat.extend_from_slice(u);
        }

        metric.basis = clean_basis;
        metric.basis_flat = basis_flat;
        metric.eig_delta = clean_delta;
        metric.inv_sqrt_eig_delta = clean_inv_sqrt;
        metric.sqrt_eig_delta = clean_sqrt;
        metric
    }

    /// Update diagonal entries in-place and clear any low-rank basis terms.
    ///
    /// # Panics
    /// Panics if `inv_mass_diag.len() != self.dim()`.
    pub fn update_diagonal(&mut self, inv_mass_diag: &[f64]) {
        assert_eq!(self.inv_mass_diag.len(), inv_mass_diag.len());
        for (((dst_d, dst_s), dst_m), &v) in self
            .inv_mass_diag
            .iter_mut()
            .zip(self.sqrt_inv_mass.iter_mut())
            .zip(self.sqrt_mass.iter_mut())
            .zip(inv_mass_diag.iter())
        {
            let safe = if v.is_finite() && v > 0.0 {
                v.clamp(INV_MASS_MIN, INV_MASS_MAX)
            } else {
                1.0
            };
            let s = safe.sqrt();
            *dst_d = safe;
            *dst_s = s;
            *dst_m = s.recip();
        }
        self.dense = None;
        self.plate = None;
        self.blocks.clear();
        self.basis.clear();
        self.basis_flat.clear();
        self.eig_delta.clear();
        self.inv_sqrt_eig_delta.clear();
        self.sqrt_eig_delta.clear();
    }

    /// Parameter dimension `d`.
    #[inline]
    #[must_use]
    pub fn dim(&self) -> usize {
        self.inv_mass_diag.len()
    }

    /// Read-only view of the strictly positive diagonal inverse mass `D`.
    #[inline]
    #[must_use]
    pub fn inv_mass_diag(&self) -> &[f64] {
        &self.inv_mass_diag
    }

    /// Read-only view of the active disjoint SPD blocks (`b <= 12`).
    #[inline]
    #[must_use]
    pub fn blocks(&self) -> &[SpdBlock] {
        &self.blocks
    }

    /// Number of active disjoint SPD blocks.
    #[inline]
    #[must_use]
    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Read-only view of the orthonormal whitened low-rank basis directions `{u_m}`.
    #[inline]
    #[must_use]
    pub fn basis(&self) -> &[Vec<f64>] {
        &self.basis
    }

    /// Read-only view of the bounded eigenvalue adjustments `lambda_m - 1.0`.
    #[inline]
    #[must_use]
    pub fn eig_delta(&self) -> &[f64] {
        &self.eig_delta
    }

    /// Diagonal whitening scales `D^{1/2}` (`inv_mass_diag[j].sqrt()`).
    #[inline]
    #[must_use]
    pub fn diag_scales(&self) -> &[f64] {
        &self.sqrt_inv_mass
    }

    /// Returns `true` when a full dense SPD factor is active.
    #[inline]
    #[must_use]
    pub fn has_dense(&self) -> bool {
        self.dense.is_some()
    }

    /// Returns `true` when a plate-shared block-diagonal SPD factor (`I_K ⊗ B`) is active.
    #[inline]
    #[must_use]
    pub fn has_plate(&self) -> bool {
        self.plate.is_some()
    }

    /// Returns `true` when neither a dense factor, plate-shared factor, SPD blocks, nor low-rank directions are active
    /// (purely diagonal fast path).
    #[inline]
    #[must_use]
    pub fn is_diagonal(&self) -> bool {
        self.basis.is_empty()
            && self.blocks.is_empty()
            && self.dense.is_none()
            && self.plate.is_none()
    }

    /// Number of active low-rank directions `k` (`0 <= k <= 16`).
    #[inline]
    #[must_use]
    pub fn rank(&self) -> usize {
        self.basis.len()
    }

    /// Exact `ln det(M^{-1}) = sum_i ln(D_ii) + ln det(A_dense) + ln det(I_K ⊗ B) + sum_B 2 * sum_r ln(L_{B,rr}) + sum_m ln(lambda_m)`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn log_det_inv_mass(&self) -> f64 {
        let diag_log: f64 = self.inv_mass_diag.iter().map(|&v| v.ln()).sum();
        let dense_log: f64 = self
            .dense
            .as_ref()
            .map_or(0.0, |c| c.factor.log_det_inv_mass());
        let plate_log: f64 = self.plate.as_ref().map_or(0.0, |p| p.log_det_inv_mass());
        let blk_log: f64 = self.blocks.iter().map(SpdBlock::log_det_inv_mass).sum();
        let lr_log: f64 = self.eig_delta.iter().map(|&d| (1.0 + d).ln()).sum();
        diag_log + dense_log + plate_log + blk_log + lr_log
    }

    /// Compute `out = M^{-1} p` in `O(k d + sum b^2)` time with zero heap allocations.
    ///
    /// # Panics
    /// Panics if `p.len() != self.dim()` or `out.len() != self.dim()`.
    #[inline]
    #[allow(clippy::too_many_lines)]
    pub fn apply_inv_mass(&self, p: &[f64], out: &mut [f64]) {
        let n = self.inv_mass_diag.len();
        assert_eq!(p.len(), n);
        assert_eq!(out.len(), n);

        if let Some(dc) = &self.dense {
            simd::gemv_row_major(&dc.inv_mass_full, n, n, p, out);
            return;
        }

        if let Some(pl) = &self.plate {
            pl.apply_inv_mass_scaled(p, &self.sqrt_inv_mass[..n], out);
            return;
        }

        if self.blocks.is_empty() && self.basis.is_empty() {
            let diag = &self.inv_mass_diag[..n];
            let p = &p[..n];
            let out = &mut out[..n];
            for i in 0..n {
                out[i] = diag[i] * p[i];
            }
            return;
        }

        if !self.blocks.is_empty() {
            let k = self.basis.len();
            if k == 0 {
                let diag = &self.inv_mass_diag[..n];
                let s = &self.sqrt_inv_mass[..n];
                for i in 0..n {
                    out[i] = diag[i] * p[i];
                }
                for blk in &self.blocks {
                    blk.apply_inv_mass_into(p, s, out);
                }
                return;
            }
            let s = &self.sqrt_inv_mass[..n];
            let p = &p[..n];
            let out = &mut out[..n];
            for i in 0..n {
                out[i] = s[i] * p[i];
            }
            for blk in &self.blocks {
                blk.apply_lt_in_place(out);
            }
            let basis_flat = &self.basis_flat[..k * n];
            let eig_delta = &self.eig_delta[..k];
            let mut proj = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
            simd::gemv_row_major(basis_flat, k, n, out, &mut proj[..k]);
            let mut coeff = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
            for m in 0..k {
                coeff[m] = eig_delta[m] * proj[m];
            }
            simd::gemv_t_accum_strided(basis_flat, k, n, n, &coeff[..k], out);
            for blk in &self.blocks {
                blk.apply_l_in_place(out);
            }
            for i in 0..n {
                out[i] *= s[i];
            }
            return;
        }

        let k = self.basis.len();
        let s = &self.sqrt_inv_mass[..n];
        let p = &p[..n];
        let out = &mut out[..n];
        let basis_flat = &self.basis_flat[..k * n];
        let eig_delta = &self.eig_delta[..k];

        if n <= LR_TILE {
            for i in 0..n {
                out[i] = s[i] * p[i];
            }
            let mut proj = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
            simd::gemv_row_major(basis_flat, k, n, out, &mut proj[..k]);
            let mut coeff = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
            for m in 0..k {
                coeff[m] = eig_delta[m] * proj[m];
            }
            simd::gemv_t_accum_strided(basis_flat, k, n, n, &coeff[..k], out);
            for i in 0..n {
                out[i] *= s[i];
            }
            return;
        }

        let mut proj = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
        let mut w_buf = [0.0_f64; LR_TILE];
        let mut start = 0;
        while start < n {
            let end = (start + LR_TILE).min(n);
            let len = end - start;
            let w_blk = &mut w_buf[..len];
            let s_blk = &s[start..end];
            let p_blk = &p[start..end];
            for j in 0..len {
                w_blk[j] = s_blk[j] * p_blk[j];
            }
            simd::gemv_row_major_accum_strided(
                &basis_flat[start..],
                k,
                len,
                n,
                w_blk,
                &mut proj[..k],
            );
            start = end;
        }

        let mut coeff = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
        for m in 0..k {
            coeff[m] = eig_delta[m] * proj[m];
        }

        let mut start = 0;
        while start < n {
            let end = (start + LR_TILE).min(n);
            let len = end - start;
            let acc_blk = &mut w_buf[..len];
            let s_blk = &s[start..end];
            let p_blk = &p[start..end];
            for j in 0..len {
                acc_blk[j] = s_blk[j] * p_blk[j];
            }
            simd::gemv_t_accum_strided(&basis_flat[start..], k, len, n, &coeff[..k], acc_blk);
            let out_blk = &mut out[start..end];
            for j in 0..len {
                out_blk[j] = s_blk[j] * acc_blk[j];
            }
            start = end;
        }
    }

    /// Compute `out = M^{1/2} z = D^{-1/2} L_blk^{-T} (I + sum_m (lambda_m^{-1/2} - 1) u_m u_m^T) z`
    /// in `O(k d + sum b^2)` time with zero heap allocations.
    ///
    /// # Panics
    /// Panics if `z.len() != self.dim()` or `out.len() != self.dim()`.
    #[inline]
    pub fn apply_sqrt_mass(&self, z: &[f64], out: &mut [f64]) {
        if let Some(dc) = &self.dense {
            let n = self.sqrt_mass.len();
            assert_eq!(z.len(), n);
            assert_eq!(out.len(), n);
            out.copy_from_slice(z);
            dc.factor.apply_r_in_place(out);
            for (dst, &sm) in out.iter_mut().zip(&self.sqrt_mass) {
                *dst *= sm;
            }
            return;
        }
        if let Some(pl) = &self.plate {
            let n = self.sqrt_mass.len();
            assert_eq!(z.len(), n);
            assert_eq!(out.len(), n);
            out.copy_from_slice(z);
            pl.apply_block_r_in_place(out);
            for (dst, &sm) in out.iter_mut().zip(&self.sqrt_mass) {
                *dst *= sm;
            }
            return;
        }
        if self.blocks.is_empty() {
            apply_lr_left_scaled(
                z,
                &self.sqrt_mass,
                &self.basis_flat,
                &self.inv_sqrt_eig_delta,
                out,
            );
            return;
        }
        let n = self.sqrt_mass.len();
        assert_eq!(z.len(), n);
        assert_eq!(out.len(), n);
        out.copy_from_slice(z);
        let k = self.basis.len();
        if k > 0 {
            let basis_flat = &self.basis_flat[..k * n];
            let mut proj = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
            for m in 0..k {
                proj[m] = simd::dot(&basis_flat[m * n..(m + 1) * n], z);
            }
            for m in 0..k {
                axpy_slice(
                    out,
                    self.inv_sqrt_eig_delta[m] * proj[m],
                    &basis_flat[m * n..(m + 1) * n],
                );
            }
        }
        for blk in &self.blocks {
            blk.apply_r_in_place(out);
        }
        for (dst, &sm) in out.iter_mut().zip(&self.sqrt_mass) {
            *dst *= sm;
        }
    }

    /// Compute `out = (M^{1/2})^T v = (I + sum_m (lambda_m^{-1/2} - 1) u_m u_m^T) L_blk^{-1} D^{-1/2} v`
    /// in `O(k d + sum b^2)` time with zero heap allocations.
    ///
    /// # Panics
    /// Panics if `v.len() != self.dim()` or `out.len() != self.dim()`.
    #[inline]
    pub fn apply_sqrt_mass_transpose(&self, v: &[f64], out: &mut [f64]) {
        if let Some(dc) = &self.dense {
            let n = self.sqrt_mass.len();
            assert_eq!(v.len(), n);
            assert_eq!(out.len(), n);
            for i in 0..n {
                out[i] = self.sqrt_mass[i] * v[i];
            }
            dc.factor.apply_rt_in_place(out);
            return;
        }
        if let Some(pl) = &self.plate {
            let n = self.sqrt_mass.len();
            assert_eq!(v.len(), n);
            assert_eq!(out.len(), n);
            for i in 0..n {
                out[i] = self.sqrt_mass[i] * v[i];
            }
            pl.apply_block_rt_in_place(out);
            return;
        }
        if self.blocks.is_empty() {
            apply_lr_right_scaled(
                v,
                &self.sqrt_mass,
                &self.basis_flat,
                &self.inv_sqrt_eig_delta,
                out,
            );
            return;
        }
        let n = self.sqrt_mass.len();
        assert_eq!(v.len(), n);
        assert_eq!(out.len(), n);
        for i in 0..n {
            out[i] = self.sqrt_mass[i] * v[i];
        }
        for blk in &self.blocks {
            blk.apply_rt_in_place(out);
        }
        let k = self.basis.len();
        if k > 0 {
            let basis_flat = &self.basis_flat[..k * n];
            let mut proj = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
            for m in 0..k {
                proj[m] = simd::dot(&basis_flat[m * n..(m + 1) * n], out);
            }
            for m in 0..k {
                axpy_slice(
                    out,
                    self.inv_sqrt_eig_delta[m] * proj[m],
                    &basis_flat[m * n..(m + 1) * n],
                );
            }
        }
    }

    /// Compute `out = S x = D^{1/2} L_blk (I + sum_m (lambda_m^{1/2} - 1) u_m u_m^T) x`
    /// in `O(k d + sum b^2)` time with zero heap allocations.
    ///
    /// Exact inverse of [`Self::apply_sqrt_mass_transpose`] (`S^{-1}`).
    ///
    /// # Panics
    /// Panics if `x.len() != self.dim()` or `out.len() != self.dim()`.
    #[inline]
    pub fn apply_whiten_forward(&self, x: &[f64], out: &mut [f64]) {
        if let Some(dc) = &self.dense {
            let n = self.sqrt_inv_mass.len();
            assert_eq!(x.len(), n);
            assert_eq!(out.len(), n);
            out.copy_from_slice(x);
            dc.factor.apply_l_in_place(out);
            for (dst, &s) in out.iter_mut().zip(&self.sqrt_inv_mass) {
                *dst *= s;
            }
            return;
        }
        if let Some(pl) = &self.plate {
            let n = self.sqrt_inv_mass.len();
            assert_eq!(x.len(), n);
            assert_eq!(out.len(), n);
            out.copy_from_slice(x);
            pl.apply_block_l_in_place(out);
            for (dst, &s) in out.iter_mut().zip(&self.sqrt_inv_mass) {
                *dst *= s;
            }
            return;
        }
        if self.blocks.is_empty() {
            apply_lr_left_scaled(
                x,
                &self.sqrt_inv_mass,
                &self.basis_flat,
                &self.sqrt_eig_delta,
                out,
            );
            return;
        }
        let n = self.sqrt_inv_mass.len();
        assert_eq!(x.len(), n);
        assert_eq!(out.len(), n);
        out.copy_from_slice(x);
        let k = self.basis.len();
        if k > 0 {
            let basis_flat = &self.basis_flat[..k * n];
            let mut proj = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
            for m in 0..k {
                proj[m] = simd::dot(&basis_flat[m * n..(m + 1) * n], x);
            }
            for m in 0..k {
                axpy_slice(
                    out,
                    self.sqrt_eig_delta[m] * proj[m],
                    &basis_flat[m * n..(m + 1) * n],
                );
            }
        }
        for blk in &self.blocks {
            blk.apply_l_in_place(out);
        }
        for (dst, &s) in out.iter_mut().zip(&self.sqrt_inv_mass) {
            *dst *= s;
        }
    }

    /// Compute `out = S^T grad_theta = (I + sum_m (lambda_m^{1/2} - 1) u_m u_m^T) L_blk^T D^{1/2} grad_theta`
    /// in `O(k d + sum b^2)` time with zero heap allocations.
    ///
    /// # Panics
    /// Panics if `grad_theta.len() != self.dim()` or `out.len() != self.dim()`.
    #[inline]
    pub fn apply_whiten_force(&self, grad_theta: &[f64], out: &mut [f64]) {
        if let Some(dc) = &self.dense {
            let n = self.sqrt_inv_mass.len();
            assert_eq!(grad_theta.len(), n);
            assert_eq!(out.len(), n);
            for i in 0..n {
                out[i] = self.sqrt_inv_mass[i] * grad_theta[i];
            }
            dc.factor.apply_lt_in_place(out);
            return;
        }
        if let Some(pl) = &self.plate {
            let n = self.sqrt_inv_mass.len();
            assert_eq!(grad_theta.len(), n);
            assert_eq!(out.len(), n);
            for i in 0..n {
                out[i] = self.sqrt_inv_mass[i] * grad_theta[i];
            }
            pl.apply_block_lt_in_place(out);
            return;
        }
        if self.blocks.is_empty() {
            apply_lr_right_scaled(
                grad_theta,
                &self.sqrt_inv_mass,
                &self.basis_flat,
                &self.sqrt_eig_delta,
                out,
            );
            return;
        }
        let n = self.sqrt_inv_mass.len();
        assert_eq!(grad_theta.len(), n);
        assert_eq!(out.len(), n);
        for i in 0..n {
            out[i] = self.sqrt_inv_mass[i] * grad_theta[i];
        }
        for blk in &self.blocks {
            blk.apply_lt_in_place(out);
        }
        let k = self.basis.len();
        if k > 0 {
            let basis_flat = &self.basis_flat[..k * n];
            let mut proj = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
            for m in 0..k {
                proj[m] = simd::dot(&basis_flat[m * n..(m + 1) * n], out);
            }
            for m in 0..k {
                axpy_slice(
                    out,
                    self.sqrt_eig_delta[m] * proj[m],
                    &basis_flat[m * n..(m + 1) * n],
                );
            }
        }
    }

    /// Fused `x[i] += drift * u[i]`, `theta_out = S_lr x`, and finiteness check of `theta_out`.
    ///
    /// Returns `true` iff every element of `theta_out` is finite.
    #[inline]
    pub(crate) fn drift_and_whiten_forward(
        &self,
        x: &mut [f64],
        u: &[f64],
        drift: f64,
        theta_out: &mut [f64],
    ) -> bool {
        let dim = self.sqrt_inv_mass.len();
        assert_eq!(x.len(), dim);
        assert_eq!(u.len(), dim);
        assert_eq!(theta_out.len(), dim);
        let scales = &self.sqrt_inv_mass[..dim];
        let x = &mut x[..dim];
        let u = &u[..dim];
        let theta_out = &mut theta_out[..dim];

        if self.dense.is_some() || self.plate.is_some() || !self.blocks.is_empty() {
            for i in 0..dim {
                x[i] += drift * u[i];
            }
            self.apply_whiten_forward(x, theta_out);
            return all_finite(theta_out);
        }

        if self.basis.is_empty() {
            let mut n0 = 0.0_f64;
            let mut n1 = 0.0_f64;
            let mut n2 = 0.0_f64;
            let mut n3 = 0.0_f64;
            let (x_chunks, x_rem) = x.as_chunks_mut::<4>();
            let (u_chunks, u_rem) = u.as_chunks::<4>();
            let (s_chunks, s_rem) = scales.as_chunks::<4>();
            let (t_chunks, t_rem) = theta_out.as_chunks_mut::<4>();
            for (((xx, xu), xs), xt) in x_chunks
                .iter_mut()
                .zip(u_chunks)
                .zip(s_chunks)
                .zip(t_chunks.iter_mut())
            {
                let x0 = xx[0] + drift * xu[0];
                let x1 = xx[1] + drift * xu[1];
                let x2 = xx[2] + drift * xu[2];
                let x3 = xx[3] + drift * xu[3];
                xx[0] = x0;
                xx[1] = x1;
                xx[2] = x2;
                xx[3] = x3;
                let t0 = xs[0] * x0;
                let t1 = xs[1] * x1;
                let t2 = xs[2] * x2;
                let t3 = xs[3] * x3;
                xt[0] = t0;
                xt[1] = t1;
                xt[2] = t2;
                xt[3] = t3;
                n0 += finite_zero(t0);
                n1 += finite_zero(t1);
                n2 += finite_zero(t2);
                n3 += finite_zero(t3);
            }
            let mut nt = 0.0_f64;
            for (((xi, &ui), &si), ti) in
                x_rem.iter_mut().zip(u_rem).zip(s_rem).zip(t_rem.iter_mut())
            {
                let xv = *xi + drift * ui;
                *xi = xv;
                let tv = si * xv;
                *ti = tv;
                nt += finite_zero(tv);
            }
            return (((n0 + n1) + (n2 + n3)) + nt).is_finite();
        }

        let rank = self.basis.len();
        let basis_flat = &self.basis_flat[..rank * dim];
        let eig_coeff = &self.sqrt_eig_delta[..rank];

        // Pass 1 (tiled): update x += drift * u while dotting against all k basis vectors in L1.
        let mut proj = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
        let mut start = 0;
        while start < dim {
            let end = (start + LR_TILE).min(dim);
            let len = end - start;
            let x_blk = &mut x[start..end];
            let u_blk = &u[start..end];
            for j in 0..len {
                x_blk[j] += drift * u_blk[j];
            }
            for m in 0..rank {
                proj[m] += simd::dot(&basis_flat[m * dim + start..m * dim + end], x_blk);
            }
            start = end;
        }

        let mut coeff = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
        for m in 0..rank {
            coeff[m] = eig_coeff[m] * proj[m];
        }

        // Pass 2 (tiled): assemble theta_out = scales * (x + sum_m coeff[m] u_m) and check finiteness.
        finish_lr_left_scaled_checked(x, scales, basis_flat, &coeff[..rank], theta_out)
    }

    /// Fused `x_out[i] = x_src[i] + drift * u[i]`, `theta_out = S_lr x_out`, and finiteness check.
    ///
    /// Eliminates the initial `x_prop.copy_from_slice(&x_cur)` copy at the start of a trajectory.
    #[inline]
    pub(crate) fn init_drift_and_whiten_forward(
        &self,
        x_src: &[f64],
        u: &[f64],
        drift: f64,
        x_out: &mut [f64],
        theta_out: &mut [f64],
    ) -> bool {
        let dim = self.sqrt_inv_mass.len();
        assert_eq!(x_src.len(), dim);
        assert_eq!(u.len(), dim);
        assert_eq!(x_out.len(), dim);
        assert_eq!(theta_out.len(), dim);
        let scales = &self.sqrt_inv_mass[..dim];
        let x_src = &x_src[..dim];
        let u = &u[..dim];
        let x_out = &mut x_out[..dim];
        let theta_out = &mut theta_out[..dim];

        if self.dense.is_some() || self.plate.is_some() || !self.blocks.is_empty() {
            for i in 0..dim {
                x_out[i] = x_src[i] + drift * u[i];
            }
            self.apply_whiten_forward(x_out, theta_out);
            return all_finite(theta_out);
        }

        if self.basis.is_empty() {
            let mut n0 = 0.0_f64;
            let mut n1 = 0.0_f64;
            let mut n2 = 0.0_f64;
            let mut n3 = 0.0_f64;
            let (src_chunks, src_rem) = x_src.as_chunks::<4>();
            let (u_chunks, u_rem) = u.as_chunks::<4>();
            let (s_chunks, s_rem) = scales.as_chunks::<4>();
            let (x_chunks, x_rem) = x_out.as_chunks_mut::<4>();
            let (t_chunks, t_rem) = theta_out.as_chunks_mut::<4>();
            for ((((x0s, xu), xs), xx), xt) in src_chunks
                .iter()
                .zip(u_chunks)
                .zip(s_chunks)
                .zip(x_chunks.iter_mut())
                .zip(t_chunks.iter_mut())
            {
                let x0 = x0s[0] + drift * xu[0];
                let x1 = x0s[1] + drift * xu[1];
                let x2 = x0s[2] + drift * xu[2];
                let x3 = x0s[3] + drift * xu[3];
                xx[0] = x0;
                xx[1] = x1;
                xx[2] = x2;
                xx[3] = x3;
                let t0 = xs[0] * x0;
                let t1 = xs[1] * x1;
                let t2 = xs[2] * x2;
                let t3 = xs[3] * x3;
                xt[0] = t0;
                xt[1] = t1;
                xt[2] = t2;
                xt[3] = t3;
                n0 += finite_zero(t0);
                n1 += finite_zero(t1);
                n2 += finite_zero(t2);
                n3 += finite_zero(t3);
            }
            let mut nt = 0.0_f64;
            for ((((&x0i, &ui), &si), xi), ti) in src_rem
                .iter()
                .zip(u_rem)
                .zip(s_rem)
                .zip(x_rem.iter_mut())
                .zip(t_rem.iter_mut())
            {
                let xv = x0i + drift * ui;
                *xi = xv;
                let tv = si * xv;
                *ti = tv;
                nt += finite_zero(tv);
            }
            return (((n0 + n1) + (n2 + n3)) + nt).is_finite();
        }

        let rank = self.basis.len();
        let basis_flat = &self.basis_flat[..rank * dim];
        let eig_coeff = &self.sqrt_eig_delta[..rank];

        let mut proj = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
        let mut start = 0;
        while start < dim {
            let end = (start + LR_TILE).min(dim);
            let len = end - start;
            let src_blk = &x_src[start..end];
            let u_blk = &u[start..end];
            let x_blk = &mut x_out[start..end];
            for j in 0..len {
                x_blk[j] = src_blk[j] + drift * u_blk[j];
            }
            for m in 0..rank {
                proj[m] += simd::dot(&basis_flat[m * dim + start..m * dim + end], x_blk);
            }
            start = end;
        }

        let mut coeff = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
        for m in 0..rank {
            coeff[m] = eig_coeff[m] * proj[m];
        }

        finish_lr_left_scaled_checked(x_out, scales, basis_flat, &coeff[..rank], theta_out)
    }

    /// Fused gradient finiteness check + `force_out = S_lr^T grad_theta` + `(||force_out||^2, <force_out, u>)`.
    ///
    /// Returns `(grad_all_finite, force_sq, dot_force_u)`.
    #[inline]
    #[allow(clippy::too_many_lines)]
    pub(crate) fn whiten_force_with_stats(
        &self,
        grad_theta: &[f64],
        vel: &[f64],
        force_out: &mut [f64],
    ) -> (bool, f64, f64) {
        let dim = self.sqrt_inv_mass.len();
        assert_eq!(grad_theta.len(), dim);
        assert_eq!(vel.len(), dim);
        assert_eq!(force_out.len(), dim);
        let scales = &self.sqrt_inv_mass[..dim];
        let grads = &grad_theta[..dim];
        let vel = &vel[..dim];
        let force = &mut force_out[..dim];

        if self.dense.is_some() || self.plate.is_some() || !self.blocks.is_empty() {
            if !all_finite(grads) {
                return (false, 0.0, 0.0);
            }
            self.apply_whiten_force(grads, force);
            let (force_sq, dot_fu) = simd::norm_sq_and_dot(force, vel);
            return (true, force_sq, dot_fu);
        }

        if self.basis.is_empty() {
            if dim < 16 {
                let mut nan_acc = 0.0_f64;
                let mut force_sq = 0.0_f64;
                let mut dot_fu = 0.0_f64;
                for i in 0..dim {
                    let gi = grads[i];
                    nan_acc += finite_zero(gi);
                    let fv = scales[i] * gi;
                    force[i] = fv;
                    force_sq += fv * fv;
                    dot_fu += fv * vel[i];
                }
                return (nan_acc.is_finite(), force_sq, dot_fu);
            }
            let mut n0 = 0.0_f64;
            let mut n1 = 0.0_f64;
            let mut n2 = 0.0_f64;
            let mut n3 = 0.0_f64;
            let mut fsq0 = 0.0_f64;
            let mut fsq1 = 0.0_f64;
            let mut fsq2 = 0.0_f64;
            let mut fsq3 = 0.0_f64;
            let mut dfu0 = 0.0_f64;
            let mut dfu1 = 0.0_f64;
            let mut dfu2 = 0.0_f64;
            let mut dfu3 = 0.0_f64;
            let (s_chunks, s_rem) = scales.as_chunks::<4>();
            let (g_chunks, g_rem) = grads.as_chunks::<4>();
            let (u_chunks, u_rem) = vel.as_chunks::<4>();
            let (f_chunks, f_rem) = force.as_chunks_mut::<4>();
            for (((xs, xg), xu), xf) in s_chunks
                .iter()
                .zip(g_chunks)
                .zip(u_chunks)
                .zip(f_chunks.iter_mut())
            {
                let g0 = xg[0];
                let g1 = xg[1];
                let g2 = xg[2];
                let g3 = xg[3];
                n0 += finite_zero(g0);
                n1 += finite_zero(g1);
                n2 += finite_zero(g2);
                n3 += finite_zero(g3);
                let f0 = xs[0] * g0;
                let f1 = xs[1] * g1;
                let f2 = xs[2] * g2;
                let f3 = xs[3] * g3;
                xf[0] = f0;
                xf[1] = f1;
                xf[2] = f2;
                xf[3] = f3;
                fsq0 += f0 * f0;
                fsq1 += f1 * f1;
                fsq2 += f2 * f2;
                fsq3 += f3 * f3;
                dfu0 += f0 * xu[0];
                dfu1 += f1 * xu[1];
                dfu2 += f2 * xu[2];
                dfu3 += f3 * xu[3];
            }
            let mut nt = 0.0_f64;
            let mut fsq_t = 0.0_f64;
            let mut dfu_t = 0.0_f64;
            for (((&si, &gi), &ui), fi) in s_rem.iter().zip(g_rem).zip(u_rem).zip(f_rem.iter_mut())
            {
                nt += finite_zero(gi);
                let fv = si * gi;
                *fi = fv;
                fsq_t += fv * fv;
                dfu_t += fv * ui;
            }
            let grad_ok = (((n0 + n1) + (n2 + n3)) + nt).is_finite();
            let force_sq = ((fsq0 + fsq1) + (fsq2 + fsq3)) + fsq_t;
            let dot_fu = ((dfu0 + dfu1) + (dfu2 + dfu3)) + dfu_t;
            return (grad_ok, force_sq, dot_fu);
        }

        let rank = self.basis.len();
        let basis_flat = &self.basis_flat[..rank * dim];
        let eig_coeff = &self.sqrt_eig_delta[..rank];

        if dim <= LR_TILE {
            let mut nan_acc = 0.0_f64;
            for i in 0..dim {
                let gi = grads[i];
                nan_acc += finite_zero(gi);
                force[i] = scales[i] * gi;
            }
            if !nan_acc.is_finite() {
                return (false, 0.0, 0.0);
            }
            let mut proj = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
            for m in 0..rank {
                proj[m] = simd::dot(&basis_flat[m * dim..(m + 1) * dim], force);
            }
            for m in 0..rank {
                axpy_slice(
                    force,
                    eig_coeff[m] * proj[m],
                    &basis_flat[m * dim..(m + 1) * dim],
                );
            }
            let (force_sq, dot_fu) = simd::norm_sq_and_dot(force, vel);
            return (true, force_sq, dot_fu);
        }

        let mut proj = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
        let mut w_buf = [0.0_f64; LR_TILE];
        let mut n0 = 0.0_f64;
        let mut n1 = 0.0_f64;
        let mut n2 = 0.0_f64;
        let mut n3 = 0.0_f64;
        let mut nt = 0.0_f64;
        let mut start = 0;
        while start < dim {
            let end = (start + LR_TILE).min(dim);
            let len = end - start;
            let w_blk = &mut w_buf[..len];
            let s_blk = &scales[start..end];
            let g_blk = &grads[start..end];
            let (s_chunks, s_rem) = s_blk.as_chunks::<4>();
            let (g_chunks, g_rem) = g_blk.as_chunks::<4>();
            let (w_chunks, w_rem) = w_blk.as_chunks_mut::<4>();
            for ((xs, xg), xw) in s_chunks.iter().zip(g_chunks).zip(w_chunks.iter_mut()) {
                n0 += finite_zero(xg[0]);
                n1 += finite_zero(xg[1]);
                n2 += finite_zero(xg[2]);
                n3 += finite_zero(xg[3]);
                xw[0] = xs[0] * xg[0];
                xw[1] = xs[1] * xg[1];
                xw[2] = xs[2] * xg[2];
                xw[3] = xs[3] * xg[3];
            }
            for ((&si, &gi), wi) in s_rem.iter().zip(g_rem).zip(w_rem.iter_mut()) {
                nt += finite_zero(gi);
                *wi = si * gi;
            }
            for m in 0..rank {
                proj[m] += simd::dot(&basis_flat[m * dim + start..m * dim + end], w_blk);
            }
            start = end;
        }

        if !(((n0 + n1) + (n2 + n3)) + nt).is_finite() {
            return (false, 0.0, 0.0);
        }

        let mut coeff = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
        for m in 0..rank {
            coeff[m] = eig_coeff[m] * proj[m];
        }

        let mut force_sq = 0.0_f64;
        let mut dot_fu = 0.0_f64;
        let mut start = 0;
        while start < dim {
            let end = (start + LR_TILE).min(dim);
            let len = end - start;
            let acc_blk = &mut w_buf[..len];
            let s_blk = &scales[start..end];
            let g_blk = &grads[start..end];
            for j in 0..len {
                acc_blk[j] = s_blk[j] * g_blk[j];
            }
            for m in 0..rank {
                axpy_slice(
                    acc_blk,
                    coeff[m],
                    &basis_flat[m * dim + start..m * dim + end],
                );
            }
            let f_blk = &mut force[start..end];
            let u_blk = &vel[start..end];
            f_blk.copy_from_slice(acc_blk);
            let (blk_sq, blk_dot) = simd::norm_sq_and_dot(acc_blk, u_blk);
            force_sq += blk_sq;
            dot_fu += blk_dot;
            start = end;
        }
        (true, force_sq, dot_fu)
    }

    /// Exact kinetic energy `0.5 * p^T M^{-1} p` in `O(k d)` time with zero heap allocations.
    ///
    /// # Panics
    /// Panics if `p.len() != self.dim()`.
    #[inline]
    #[allow(clippy::too_many_lines)]
    #[must_use]
    pub fn kinetic_energy(&self, p: &[f64]) -> f64 {
        let n = self.inv_mass_diag.len();
        assert_eq!(p.len(), n);
        let p = &p[..n];

        if let Some(dc) = &self.dense {
            return 0.5 * simd::upper_tri_matvec_norm_sq(&dc.lt_scaled, n, p);
        }

        if let Some(pl) = &self.plate {
            let base = simd::weighted_norm_sq(&self.inv_mass_diag, p);
            return f64::midpoint(base, pl.kinetic_energy_delta(p, &self.sqrt_inv_mass[..n]));
        }

        if self.blocks.is_empty() && self.basis.is_empty() {
            return 0.5 * simd::weighted_norm_sq(&self.inv_mass_diag, p);
        }

        let k = self.basis.len();
        let s = &self.sqrt_inv_mass[..n];
        if k == 0 {
            let mut base = simd::weighted_norm_sq(&self.inv_mass_diag, p);
            for blk in &self.blocks {
                let blk_len = blk.indices.len();
                let mut d_p = [0.0_f64; MAX_SPD_BLOCK_SIZE];
                let mut lt_p = [0.0_f64; MAX_SPD_BLOCK_SIZE];
                let mut old_sq = 0.0_f64;
                for (r, &idx) in blk.indices.iter().enumerate() {
                    let scaled_p = s[idx] * p[idx];
                    d_p[r] = scaled_p;
                    old_sq += scaled_p * scaled_p;
                }
                for (j, &dpj) in d_p.iter().enumerate().take(blk_len) {
                    let row = j * blk_len;
                    for (lt_i, &lji) in lt_p.iter_mut().take(j + 1).zip(&blk.chol_inv_mass[row..]) {
                        *lt_i += lji * dpj;
                    }
                }
                let mut new_sq = 0.0_f64;
                for &v in &lt_p[..blk_len] {
                    new_sq += v * v;
                }
                base += new_sq - old_sq;
            }
            return 0.5 * base;
        }

        let basis_flat = &self.basis_flat[..k * n];
        let mut base = 0.0_f64;
        let mut proj = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
        let mut w_buf = [0.0_f64; LR_TILE];
        let mut start = 0;
        while start < n {
            let end = (start + LR_TILE).min(n);
            let len = end - start;
            let w_blk = &mut w_buf[..len];
            let s_blk = &s[start..end];
            let p_blk = &p[start..end];
            for j in 0..len {
                w_blk[j] = s_blk[j] * p_blk[j];
            }
            base += simd::norm_sq(w_blk);
            simd::gemv_row_major_accum_strided(
                &basis_flat[start..],
                k,
                len,
                n,
                w_blk,
                &mut proj[..k],
            );
            start = end;
        }
        if !self.blocks.is_empty() {
            for blk in &self.blocks {
                let blk_len = blk.indices.len();
                let mut d_p = [0.0_f64; MAX_SPD_BLOCK_SIZE];
                let mut lt_p = [0.0_f64; MAX_SPD_BLOCK_SIZE];
                let mut old_sq = 0.0_f64;
                for (r, &idx) in blk.indices.iter().enumerate() {
                    let scaled_p = s[idx] * p[idx];
                    d_p[r] = scaled_p;
                    old_sq += scaled_p * scaled_p;
                }
                for (j, &dpj) in d_p.iter().enumerate().take(blk_len) {
                    let row = j * blk_len;
                    for (lt_i, &lji) in lt_p.iter_mut().take(j + 1).zip(&blk.chol_inv_mass[row..]) {
                        *lt_i += lji * dpj;
                    }
                }
                let mut new_sq = 0.0_f64;
                for &v in &lt_p[..blk_len] {
                    new_sq += v * v;
                }
                base += new_sq - old_sq;
                for m in 0..k {
                    let u_m = &basis_flat[m * n..(m + 1) * n];
                    let mut delta_proj = 0.0_f64;
                    for (r, &idx) in blk.indices.iter().enumerate() {
                        delta_proj += u_m[idx] * (lt_p[r] - d_p[r]);
                    }
                    proj[m] += delta_proj;
                }
            }
        }
        let lr: f64 = proj
            .iter()
            .zip(self.eig_delta.iter())
            .map(|(&p_m, &delta_m)| delta_m * p_m * p_m)
            .sum();
        f64::midpoint(base, lr)
    }

    /// Sample exact momentum `p ~ N(0, M)` via `p = M^{1/2} z`, `z ~ N(0, I)`, in `O(k d + sum b^2)`
    /// time with zero heap allocations.
    ///
    /// # Panics
    /// Panics if `out.len() != self.dim()`.
    #[inline]
    pub fn sample_momentum(&self, rng: &mut Substream, out: &mut [f64]) {
        let n = self.sqrt_mass.len();
        assert_eq!(out.len(), n);
        let sqrt_mass = &self.sqrt_mass[..n];
        let out = &mut out[..n];

        if let Some(dc) = &self.dense {
            rng.fill_normal_f64(out);
            dc.factor.apply_r_in_place(out);
            simd::mul_in_place(out, sqrt_mass);
            return;
        }

        if let Some(pl) = &self.plate {
            rng.fill_normal_f64(out);
            pl.apply_block_r_in_place(out);
            simd::mul_in_place(out, sqrt_mass);
            return;
        }

        if self.blocks.is_empty() && self.basis.is_empty() {
            // Keep scalar `rng.normal_f64()` here so diagonal NUTS momentum draws stay 100%
            // bit-exact across AVX2+FMA and portable/non-FMA CPUs (avoiding the ~3e-15 AVX2
            // Box-Muller shift relative to `main` that perturbs chaotic funnel warmup seeds).
            for (dst, &sm) in out.iter_mut().zip(sqrt_mass) {
                *dst = rng.normal_f64() * sm;
            }
            return;
        }

        if !self.blocks.is_empty() {
            rng.fill_normal_f64(out);
            let k = self.basis.len();
            if k > 0 {
                let basis_flat = &self.basis_flat[..k * n];
                let mut proj = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
                for m in 0..k {
                    proj[m] = simd::dot(&basis_flat[m * n..(m + 1) * n], out);
                }
                for m in 0..k {
                    axpy_slice(
                        out,
                        self.inv_sqrt_eig_delta[m] * proj[m],
                        &basis_flat[m * n..(m + 1) * n],
                    );
                }
            }
            for blk in &self.blocks {
                blk.apply_r_in_place(out);
            }
            simd::mul_in_place(out, sqrt_mass);
            return;
        }

        let k = self.basis.len();
        let basis_flat = &self.basis_flat[..k * n];
        let eig_coeff = &self.inv_sqrt_eig_delta[..k];

        // Generate z ~ N(0, I) in exact 0..n RNG order, accumulating low-rank projections while
        // each tile is hot in L1 cache.
        let mut proj = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
        let mut start = 0;
        while start < n {
            let end = (start + LR_TILE).min(n);
            let len = end - start;
            let out_blk = &mut out[start..end];
            rng.fill_normal_f64(out_blk);
            simd::gemv_row_major_accum_strided(
                &basis_flat[start..],
                k,
                len,
                n,
                out_blk,
                &mut proj[..k],
            );
            start = end;
        }

        let mut coeff = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
        for m in 0..k {
            coeff[m] = eig_coeff[m] * proj[m];
        }

        let mut acc = [0.0_f64; LR_TILE];
        let mut start = 0;
        while start < n {
            let end = (start + LR_TILE).min(n);
            let len = end - start;
            let acc_blk = &mut acc[..len];
            let out_blk = &mut out[start..end];
            let sm_blk = &sqrt_mass[start..end];
            acc_blk.copy_from_slice(out_blk);
            simd::gemv_t_accum_strided(&basis_flat[start..], k, len, n, &coeff[..k], acc_blk);
            for j in 0..len {
                out_blk[j] = acc_blk[j] * sm_blk[j];
            }
            start = end;
        }
    }
}

/// Compute symmetric `L L^T` into a row-major `d x d` vector given column-major lower-triangular `L`
/// (equivalently row-major `L^T`), using `faer`'s blocked triangular SYRK (`Par::Seq`).
fn lower_tri_gram_from_col_major(l_col_major: &[f64], d: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; d * d];
    let l_view = MatRef::from_column_major_slice(l_col_major, d, d);
    tri_matmul::matmul(
        MatMut::from_column_major_slice_mut(&mut out, d, d),
        BlockStructure::TriangularLower,
        faer::Accum::Replace,
        l_view,
        BlockStructure::TriangularLower,
        l_view.transpose(),
        BlockStructure::TriangularUpper,
        1.0,
        Par::Seq,
    );
    simd::vzeroupper();
    // Mirror the computed lower triangle into the upper triangle (symmetric -> row == col major).
    for j in 0..d {
        for i in (j + 1)..d {
            out[i * d + j] = out[j * d + i];
        }
    }
    out
}

/// SIMD `dst[i] += coeff * src[i]` kernel.
#[inline]
pub(super) fn axpy_slice(dst: &mut [f64], coeff: f64, src: &[f64]) {
    simd::axpy(dst, coeff, src);
}

/// Shared tiled kernel for `out = diag_scale * (I + sum_m eig_coeff[m] u_m u_m^T) x`.
#[inline]
fn apply_lr_left_scaled(
    x: &[f64],
    diag_scale: &[f64],
    basis_flat: &[f64],
    eig_coeff: &[f64],
    out: &mut [f64],
) {
    let n = diag_scale.len();
    assert_eq!(x.len(), n);
    assert_eq!(out.len(), n);
    let x = &x[..n];
    let diag_scale = &diag_scale[..n];
    let out = &mut out[..n];

    let k = eig_coeff.len();
    if k == 0 {
        for i in 0..n {
            out[i] = diag_scale[i] * x[i];
        }
        return;
    }

    assert_eq!(basis_flat.len(), k * n);
    let mut proj = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
    let mut start = 0;
    while start < n {
        let end = (start + LR_TILE).min(n);
        let len = end - start;
        let x_blk = &x[start..end];
        simd::gemv_row_major_accum_strided(&basis_flat[start..], k, len, n, x_blk, &mut proj[..k]);
        start = end;
    }

    let mut coeff = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
    for m in 0..k {
        coeff[m] = eig_coeff[m] * proj[m];
    }

    let mut acc = [0.0_f64; LR_TILE];
    let mut start = 0;
    while start < n {
        let end = (start + LR_TILE).min(n);
        let len = end - start;
        let acc_blk = &mut acc[..len];
        acc_blk.copy_from_slice(&x[start..end]);
        simd::gemv_t_accum_strided(&basis_flat[start..], k, len, n, &coeff[..k], acc_blk);
        let scale_blk = &diag_scale[start..end];
        let out_blk = &mut out[start..end];
        for j in 0..len {
            out_blk[j] = scale_blk[j] * acc_blk[j];
        }
        start = end;
    }
}

/// Second pass of left-scaled low-rank whitening with fused 4-way finiteness check on `out`.
#[inline]
fn finish_lr_left_scaled_checked(
    x: &[f64],
    diag_scale: &[f64],
    basis_flat: &[f64],
    coeff: &[f64],
    out: &mut [f64],
) -> bool {
    let n = x.len();
    let k = coeff.len();
    let mut acc = [0.0_f64; LR_TILE];
    let mut n0 = 0.0_f64;
    let mut n1 = 0.0_f64;
    let mut n2 = 0.0_f64;
    let mut n3 = 0.0_f64;
    let mut nt = 0.0_f64;
    let mut start = 0;
    while start < n {
        let end = (start + LR_TILE).min(n);
        let len = end - start;
        let acc_blk = &mut acc[..len];
        acc_blk.copy_from_slice(&x[start..end]);
        for m in 0..k {
            axpy_slice(acc_blk, coeff[m], &basis_flat[m * n + start..m * n + end]);
        }
        let scale_blk = &diag_scale[start..end];
        let out_blk = &mut out[start..end];
        let (s_chunks, s_rem) = scale_blk.as_chunks::<4>();
        let (a_chunks, a_rem) = acc_blk.as_chunks::<4>();
        let (o_chunks, o_rem) = out_blk.as_chunks_mut::<4>();
        for ((xs, xa), xo) in s_chunks.iter().zip(a_chunks).zip(o_chunks.iter_mut()) {
            let t0 = xs[0] * xa[0];
            let t1 = xs[1] * xa[1];
            let t2 = xs[2] * xa[2];
            let t3 = xs[3] * xa[3];
            xo[0] = t0;
            xo[1] = t1;
            xo[2] = t2;
            xo[3] = t3;
            n0 += finite_zero(t0);
            n1 += finite_zero(t1);
            n2 += finite_zero(t2);
            n3 += finite_zero(t3);
        }
        for ((&si, &ai), oi) in s_rem.iter().zip(a_rem).zip(o_rem.iter_mut()) {
            let tv = si * ai;
            *oi = tv;
            nt += finite_zero(tv);
        }
        start = end;
    }
    (((n0 + n1) + (n2 + n3)) + nt).is_finite()
}

/// Shared tiled kernel for `out = (I + sum_m eig_coeff[m] u_m u_m^T) (diag_scale * v)`.
#[inline]
fn apply_lr_right_scaled(
    v: &[f64],
    diag_scale: &[f64],
    basis_flat: &[f64],
    eig_coeff: &[f64],
    out: &mut [f64],
) {
    let n = diag_scale.len();
    assert_eq!(v.len(), n);
    assert_eq!(out.len(), n);
    let v = &v[..n];
    let diag_scale = &diag_scale[..n];
    let out = &mut out[..n];

    let k = eig_coeff.len();
    if k == 0 {
        for i in 0..n {
            out[i] = diag_scale[i] * v[i];
        }
        return;
    }

    assert_eq!(basis_flat.len(), k * n);
    if n <= LR_TILE {
        for i in 0..n {
            out[i] = diag_scale[i] * v[i];
        }
        let mut proj = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
        simd::gemv_row_major(basis_flat, k, n, out, &mut proj[..k]);
        let mut coeff = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
        for m in 0..k {
            coeff[m] = eig_coeff[m] * proj[m];
        }
        simd::gemv_t_accum_strided(basis_flat, k, n, n, &coeff[..k], out);
        return;
    }

    let mut proj = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
    let mut w_buf = [0.0_f64; LR_TILE];
    let mut start = 0;
    while start < n {
        let end = (start + LR_TILE).min(n);
        let len = end - start;
        let w_blk = &mut w_buf[..len];
        let s_blk = &diag_scale[start..end];
        let v_blk = &v[start..end];
        for j in 0..len {
            w_blk[j] = s_blk[j] * v_blk[j];
        }
        simd::gemv_row_major_accum_strided(&basis_flat[start..], k, len, n, w_blk, &mut proj[..k]);
        start = end;
    }

    let mut coeff = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
    for m in 0..k {
        coeff[m] = eig_coeff[m] * proj[m];
    }

    let mut start = 0;
    while start < n {
        let end = (start + LR_TILE).min(n);
        let len = end - start;
        let acc_blk = &mut w_buf[..len];
        let s_blk = &diag_scale[start..end];
        let v_blk = &v[start..end];
        for j in 0..len {
            acc_blk[j] = s_blk[j] * v_blk[j];
        }
        simd::gemv_t_accum_strided(&basis_flat[start..], k, len, n, &coeff[..k], acc_blk);
        out[start..end].copy_from_slice(acc_blk);
        start = end;
    }
}

/// Geometric-mean step-size rescaling factor across a metric update:
/// `exp(mean(0.5 * (ln(old_inv_mass_i) - ln(new_inv_mass_i))))` generalized via
/// `exp(0.5 * (ln det(M_old^{-1}) - ln det(M_new^{-1})) / d)`.
#[allow(clippy::cast_precision_loss)]
#[inline]
#[must_use]
pub fn metric_scale_ratio(old_log_det: f64, new_log_det: f64, dim: usize) -> f64 {
    if dim == 0 || !old_log_det.is_finite() || !new_log_det.is_finite() {
        return 1.0;
    }
    let mean_half_diff = (0.5 * (old_log_det - new_log_det) / (dim as f64)).clamp(-10.0, 10.0);
    mean_half_diff.exp()
}

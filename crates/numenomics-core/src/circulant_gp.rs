//! Exact 1D and 2D circulant-embedding spectral whitening and periodic FAHMC.
//!
//! Pure-Rust, zero-`unsafe`, zero-dependency, zero-steady-state-allocation implementation
//! of Wood–Chan / Dietrich–Newsam Toeplitz-to-circulant (1D) and BTTB-to-BCCB (2D)
//! Gaussian-process spectral whitening, exact `O(M log M)` reverse-mode hyperparameter
//! gradients, and periodic Lattice-QCD Fourier-accelerated HMC (FAHMC) preconditioning.
//!
//! Formally verified algebraic, measure-theoretic (`SoundRewrite`), and negative-control
//! contracts live in `Numenomics/pudding@9e06b892`
//! (`lean/src/NumenomicsPPL/V011CirculantSkewT.lean`, Section 1):
//!
//! - Exact orthogonal real Fourier packing `Q` (`Q^T Q = I_M`), so `w ~ N(0, I_M)` maps
//!   via `f = P Q diag(sqrt(lambda)) w` with exact covariance `Cov(f) = P C P^T = K`
//!   (`circulantWhiteningMap_cov_parity`, `circulantWhitening_posterior_soundRewrite`).
//! - Exact adjoint pullback `⟨f(w), g⟩ = ⟨w, adj(g)⟩` (`circulantWhiteningMap_adjoint`,
//!   `circulantWhitening2D_adjoint`).
//! - Fail-closed structural guards: irregular grids are rejected (`NonUniformGrid`,
//!   matching `nonToeplitz_not_circulant_embeddable`), negative circulant eigenvalues are
//!   never silently clipped (`EmbeddingNotPsd`), and diagonal FAHMC preconditioning is
//!   gated to exact periodic embeddings `M == D` (`PeriodicOnly`, matching
//!   `periodicWhitening_gram_diagonal`, `fahmc_mass_congruence`, and
//!   `paddedWhitening_gram_not_diagonal`).

#![forbid(unsafe_code)]

use core::f64::consts::{FRAC_1_SQRT_2, PI, SQRT_2, TAU};
use core::fmt;
use core::ops::{Add, Mul, Sub};

/// Maximum permitted power-of-two circulant embedding dimension along a single axis
/// (`1 << 20 = 1,048,576`), enforced in both the TCB verifier and fixed-embedding constructors
/// so untrusted witnesses cannot trigger arbitrary OOM allocations.
pub const MAX_CIRCULANT_EMBED_AXIS: usize = 1 << 20;

/// Maximum permitted total circulant embedding size (`M` in 1D, `M1 * M2` in 2D;
/// `1 << 22 = 4,194,304`), enforced in both the TCB verifier and fixed-embedding constructors.
pub const MAX_CIRCULANT_EMBED_TOTAL: usize = 1 << 22;

/// Error returned when a grid, kernel, parameter, or circulant embedding violates
/// exact mathematical preconditions.
#[derive(Debug, Clone, PartialEq)]
pub enum CirculantError {
    /// Grid coordinates are empty, too short, non-finite, non-increasing, or non-uniform
    /// (Toeplitz-to-circulant embedding requires strictly uniform spacing).
    NonUniformGrid {
        /// Human-readable diagnostic describing the violation.
        detail: String,
    },
    /// A numeric or structural parameter is invalid (non-finite, non-positive, etc.).
    InvalidParameter {
        /// Parameter name.
        name: &'static str,
        /// Human-readable diagnostic.
        detail: String,
    },
    /// Circulant embedding failed to achieve strictly positive eigenvalues
    /// (`min_k lambda[k] > min_eig_tol`) within `max_embed_dim`.
    /// Negative eigenvalues are never silently truncated or clipped.
    EmbeddingNotPsd {
        /// Final total embedding dimension tested (`M` in 1D, `M1 * M2` in 2D).
        embed_size: usize,
        /// Minimum observed circulant eigenvalue.
        min_eig: f64,
    },
    /// Periodic lattice embedding requires power-of-two grid dimension `>= 2` along each axis.
    PeriodicRequiresPowerOfTwo {
        /// Offending grid dimension.
        dim: usize,
    },
    /// Exact diagonal k-space FAHMC preconditioning (`M_w = I + h_bar * diag(lambda)`)
    /// is only valid for embeddings constructed in periodic mode (`is_periodic() == true`).
    /// Non-periodic / padded embeddings (`M > D`) break Gram diagonality (`A^T A` is non-diagonal;
    /// see `paddedWhitening_gram_not_diagonal`).
    PeriodicOnly,
    /// The `Periodic` 1D kernel is not supported on 2D isotropic Euclidean grids.
    UnsupportedKernelFor2D,
    /// A caller-supplied slice does not match the expected dimension.
    DimensionMismatch {
        /// Expected slice length.
        expected: usize,
        /// Actual slice length provided.
        actual: usize,
    },
}

impl fmt::Display for CirculantError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonUniformGrid { detail } => write!(f, "non-uniform grid: {detail}"),
            Self::InvalidParameter { name, detail } => {
                write!(f, "invalid parameter `{name}`: {detail}")
            }
            Self::EmbeddingNotPsd {
                embed_size,
                min_eig,
            } => write!(
                f,
                "circulant embedding of size {embed_size} is not strictly PSD (min eigenvalue = {min_eig:.6e})"
            ),
            Self::PeriodicRequiresPowerOfTwo { dim } => write!(
                f,
                "periodic circulant embedding requires a power-of-two grid size >= 2, got {dim}"
            ),
            Self::PeriodicOnly => write!(
                f,
                "exact diagonal FAHMC k-space mass matrix requires a periodic embedding (M == D); padded embeddings have a non-diagonal Gram matrix"
            ),
            Self::UnsupportedKernelFor2D => write!(
                f,
                "Periodic kernel is 1D-only and is not supported for 2D circulant embeddings"
            ),
            Self::DimensionMismatch { expected, actual } => {
                write!(f, "dimension mismatch: expected {expected}, got {actual}")
            }
        }
    }
}

impl std::error::Error for CirculantError {}

// ---------------------------------------------------------------------------
// Complex64 & Pure-Rust Radix-2 FFT + Real-to-Half-Complex FFT
// ---------------------------------------------------------------------------

/// Minimal value-type complex number (`f64`) for pure-Rust FFT operations.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Complex64 {
    /// Real part.
    pub re: f64,
    /// Imaginary part.
    pub im: f64,
}

impl Complex64 {
    /// Additive identity `0 + 0i`.
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };

    /// Construct `re + im * i`.
    #[inline]
    #[must_use]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    /// Complex conjugate `re - im * i`.
    #[inline]
    #[must_use]
    pub const fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    /// Scale both components by a real scalar.
    #[inline]
    #[must_use]
    pub fn scale(self, s: f64) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }
}

impl Add for Complex64 {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}

impl Sub for Complex64 {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}

impl Mul for Complex64 {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
}

/// Precomputed power-of-two radix-2 Cooley–Tukey complex FFT plan.
///
/// Stores bit-reversal indices and contiguous per-stage twiddle factors (`W_{2*half}^j`)
/// so forward and inverse transforms run in-place with zero heap allocations.
/// Supports any power-of-two `n >= 1` (`n == 1` is handled trivially).
#[derive(Debug, Clone, PartialEq)]
pub struct Radix2Plan {
    n: usize,
    bit_rev: Vec<usize>,
    /// Contiguous stage twiddles: for stage half-width `half = 1, 2, ..., n/2`,
    /// `twiddles[(half - 1)..(2 * half - 1)]` holds `exp(-i * pi * j / half)` for `j in 0..half`.
    twiddles: Vec<Complex64>,
    inv_n: f64,
    inv_sqrt_n: f64,
}

impl Radix2Plan {
    /// Construct a radix-2 FFT plan for a power-of-two length `n >= 1`.
    ///
    /// # Errors
    /// Returns [`CirculantError::InvalidParameter`] if `n == 0` or `n` is not a power of two.
    #[allow(clippy::cast_precision_loss)]
    pub fn new(n: usize) -> Result<Self, CirculantError> {
        if n == 0 || !n.is_power_of_two() {
            return Err(CirculantError::InvalidParameter {
                name: "n",
                detail: format!("FFT length must be a power of two >= 1, got {n}"),
            });
        }
        let log_n = n.trailing_zeros();
        let mut bit_rev = vec![0usize; n];
        if log_n > 0 {
            let shift = usize::BITS - log_n;
            for (i, dst) in bit_rev.iter_mut().enumerate() {
                *dst = i.reverse_bits() >> shift;
            }
        }
        let mut twiddles = Vec::with_capacity(n.saturating_sub(1));
        let mut half = 1usize;
        while half < n {
            let step = -PI / (half as f64);
            for j in 0..half {
                let angle = step * (j as f64);
                let (s, c) = angle.sin_cos();
                twiddles.push(Complex64::new(c, s));
            }
            half <<= 1;
        }
        let n_f = n as f64;
        Ok(Self {
            n,
            bit_rev,
            twiddles,
            inv_n: 1.0 / n_f,
            inv_sqrt_n: 1.0 / n_f.sqrt(),
        })
    }

    /// Transform length `n`.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.n
    }

    /// Returns `true` only if `n == 0` (always `false` for constructed plans).
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Unnormalized forward DFT in-place: `X[k] = sum_j x[j] exp(-2*pi*i*k*j / n)`.
    ///
    /// # Panics
    /// Panics if `buf.len() != self.len()`.
    pub fn fft_in_place(&self, buf: &mut [Complex64]) {
        assert_eq!(
            buf.len(),
            self.n,
            "Radix2Plan::fft_in_place length mismatch"
        );
        self.transform_core::<false>(buf);
    }

    /// Unnormalized inverse DFT in-place: `x[j] = sum_k X[k] exp(+2*pi*i*k*j / n)`.
    ///
    /// # Panics
    /// Panics if `buf.len() != self.len()`.
    pub fn ifft_unnorm_in_place(&self, buf: &mut [Complex64]) {
        assert_eq!(
            buf.len(),
            self.n,
            "Radix2Plan::ifft_unnorm_in_place length mismatch"
        );
        self.transform_core::<true>(buf);
    }

    /// Standard (`1 / n`) inverse DFT in-place.
    ///
    /// # Panics
    /// Panics if `buf.len() != self.len()`.
    pub fn ifft_in_place(&self, buf: &mut [Complex64]) {
        self.ifft_unnorm_in_place(buf);
        let scale = self.inv_n;
        for z in buf.iter_mut() {
            *z = z.scale(scale);
        }
    }

    /// Unitary (`1 / sqrt(n)`) forward DFT in-place.
    ///
    /// # Panics
    /// Panics if `buf.len() != self.len()`.
    pub fn fft_ortho_in_place(&self, buf: &mut [Complex64]) {
        self.fft_in_place(buf);
        let scale = self.inv_sqrt_n;
        for z in buf.iter_mut() {
            *z = z.scale(scale);
        }
    }

    /// Unitary (`1 / sqrt(n)`) inverse DFT in-place.
    ///
    /// # Panics
    /// Panics if `buf.len() != self.len()`.
    pub fn ifft_ortho_in_place(&self, buf: &mut [Complex64]) {
        self.ifft_unnorm_in_place(buf);
        let scale = self.inv_sqrt_n;
        for z in buf.iter_mut() {
            *z = z.scale(scale);
        }
    }

    fn transform_core<const INVERSE: bool>(&self, buf: &mut [Complex64]) {
        let n = self.n;
        if n <= 1 {
            return;
        }
        // Bit-reversal permutation.
        for (i, &rev) in self.bit_rev.iter().enumerate() {
            if i < rev {
                buf.swap(i, rev);
            }
        }
        // Iterative decimation-in-time radix-2 butterflies.
        let mut half = 1usize;
        while half < n {
            let step = half << 1;
            let tw_stage = &self.twiddles[(half - 1)..(step - 1)];
            let mut base = 0usize;
            while base < n {
                for (j, &tw_raw) in tw_stage.iter().enumerate() {
                    let tw = if INVERSE { tw_raw.conj() } else { tw_raw };
                    let idx_even = base + j;
                    let idx_odd = idx_even + half;
                    let u = buf[idx_even];
                    let v = tw * buf[idx_odd];
                    buf[idx_even] = u + v;
                    buf[idx_odd] = u - v;
                }
                base += step;
            }
            half = step;
        }
    }
}

/// Precomputed real-to-half-complex power-of-two FFT plan (`rfft` / `irfft`).
///
/// Exploits real-input symmetry via an `M/2`-point complex [`Radix2Plan`], halving
/// arithmetic and scratch memory relative to a full complex FFT of length `M`.
/// Supports any power-of-two `m >= 1` (`m == 1` is handled trivially).
#[derive(Debug, Clone, PartialEq)]
pub struct RealFftPlan {
    m: usize,
    half_plan: Radix2Plan,
    /// `W_m^k = exp(-2*pi*i*k / m)` for `k in 0..=(m/4)`.
    rfft_twiddles: Vec<Complex64>,
    inv_m: f64,
    inv_sqrt_m: f64,
}

impl RealFftPlan {
    /// Construct a real FFT plan for power-of-two length `m >= 1`.
    ///
    /// # Errors
    /// Returns [`CirculantError::InvalidParameter`] if `m == 0` or `m` is not a power of two.
    #[allow(clippy::cast_precision_loss)]
    pub fn new(m: usize) -> Result<Self, CirculantError> {
        if m == 0 || !m.is_power_of_two() {
            return Err(CirculantError::InvalidParameter {
                name: "m",
                detail: format!("Real FFT length must be a power of two >= 1, got {m}"),
            });
        }
        let half = (m / 2).max(1);
        let half_plan = Radix2Plan::new(half)?;
        let q = m / 4;
        let mut rfft_twiddles = Vec::with_capacity(q + 1);
        let step = -TAU / (m as f64);
        for k in 0..=q {
            let angle = step * (k as f64);
            let (s, c) = angle.sin_cos();
            rfft_twiddles.push(Complex64::new(c, s));
        }
        let m_f = m as f64;
        Ok(Self {
            m,
            half_plan,
            rfft_twiddles,
            inv_m: 1.0 / m_f,
            inv_sqrt_m: 1.0 / m_f.sqrt(),
        })
    }

    /// Real transform length `M`.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.m
    }

    /// Returns `true` only if `m == 0` (always `false` for constructed plans).
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.m == 0
    }

    /// Length of the half-complex spectrum `M/2 + 1`.
    #[inline]
    #[must_use]
    pub const fn half_spectrum_len(&self) -> usize {
        self.m / 2 + 1
    }

    /// Required complex scratch length (`(M / 2).max(1)`).
    #[inline]
    #[must_use]
    pub const fn work_len(&self) -> usize {
        self.half_plan.len()
    }

    /// Unnormalized forward `rfft` of a real slice `input` (`input.len() <= M`, implicitly
    /// zero-padded to `M`), writing `M/2 + 1` half-complex bins to `out` with zero allocations.
    ///
    /// # Panics
    /// Panics if `input.len() > self.len()`, `out.len() != self.half_spectrum_len()`,
    /// or `work.len() < self.work_len()`.
    pub fn rfft_zero_padded_into(
        &self,
        input: &[f64],
        out: &mut [Complex64],
        work: &mut [Complex64],
    ) {
        let len = self.m;
        assert!(
            input.len() <= len,
            "rfft input length {} exceeds plan length {len}",
            input.len()
        );
        assert_eq!(out.len(), self.half_spectrum_len());
        assert!(
            work.len() >= self.work_len(),
            "rfft work buffer length {} < required {}",
            work.len(),
            self.work_len()
        );
        if len == 1 {
            out[0] = Complex64::new(input.first().copied().unwrap_or(0.0), 0.0);
            return;
        }
        let half = len / 2;
        let half_buf = &mut work[..half];
        let input_len = input.len();
        let pairs = input_len / 2;
        for idx in 0..pairs {
            half_buf[idx] = Complex64::new(input[2 * idx], input[2 * idx + 1]);
        }
        if input_len % 2 == 1 {
            half_buf[pairs] = Complex64::new(input[2 * pairs], 0.0);
            for slot in &mut half_buf[(pairs + 1)..half] {
                *slot = Complex64::ZERO;
            }
        } else {
            for slot in &mut half_buf[pairs..half] {
                *slot = Complex64::ZERO;
            }
        }

        self.half_plan.fft_in_place(half_buf);

        out[0] = Complex64::new(half_buf[0].re + half_buf[0].im, 0.0);
        out[half] = Complex64::new(half_buf[0].re - half_buf[0].im, 0.0);
        if half >= 2 {
            let quarter = half / 2;
            for k in 1..quarter {
                let zk = half_buf[k];
                let zmk = half_buf[half - k];
                let even = Complex64::new(f64::midpoint(zk.re, zmk.re), 0.5 * (zk.im - zmk.im));
                let odd = Complex64::new(f64::midpoint(zk.im, zmk.im), -0.5 * (zk.re - zmk.re));
                let prod = self.rfft_twiddles[k] * odd;
                out[k] = Complex64::new(even.re + prod.re, even.im + prod.im);
                out[half - k] = Complex64::new(even.re - prod.re, -(even.im - prod.im));
            }
            let zq = half_buf[quarter];
            out[quarter] = Complex64::new(zq.re, -zq.im);
        }
    }

    /// Unnormalized forward `rfft` of a length-`M` real slice.
    ///
    /// # Panics
    /// Panics if `input.len() != self.len()`, `out.len() != self.half_spectrum_len()`,
    /// or `work.len() < self.work_len()`.
    pub fn rfft_into(&self, input: &[f64], out: &mut [Complex64], work: &mut [Complex64]) {
        assert_eq!(input.len(), self.m);
        self.rfft_zero_padded_into(input, out, work);
    }

    /// Unitary (`1 / sqrt(M)`) forward `rfft` of a zero-padded real slice (`input.len() <= M`).
    ///
    /// # Panics
    /// Panics if `input.len() > self.len()`, `out.len() != self.half_spectrum_len()`,
    /// or `work.len() < self.work_len()`.
    pub fn rfft_ortho_zero_padded_into(
        &self,
        input: &[f64],
        out: &mut [Complex64],
        work: &mut [Complex64],
    ) {
        self.rfft_zero_padded_into(input, out, work);
        let scale = self.inv_sqrt_m;
        for z in out.iter_mut() {
            *z = z.scale(scale);
        }
    }

    /// Inverse real FFT of half-complex `spec` (`M/2 + 1` bins) scaled by `scale`,
    /// writing the first `out.len() <= M` real outputs with zero allocations.
    ///
    /// Pass `scale = 1.0 / M` for standard `irfft`, `1.0 / sqrt(M)` for unitary `irfft_ortho`,
    /// or `1.0` for the exact unnormalized inverse sum `sum_{k=0}^{M-1} X[k] exp(+2*pi*i*k*n/M)`.
    ///
    /// # Panics
    /// Panics if `spec.len() != self.half_spectrum_len()`, `out.len() > self.len()`,
    /// or `work.len() < self.work_len()`.
    pub fn irfft_scaled_into(
        &self,
        spec: &[Complex64],
        scale: f64,
        out: &mut [f64],
        work: &mut [Complex64],
    ) {
        let len = self.m;
        assert_eq!(spec.len(), self.half_spectrum_len());
        assert!(
            out.len() <= len,
            "irfft output length {} exceeds plan length {len}",
            out.len()
        );
        assert!(
            work.len() >= self.work_len(),
            "irfft work buffer length {} < required {}",
            work.len(),
            self.work_len()
        );
        if len == 1 {
            if let Some(first) = out.first_mut() {
                *first = spec[0].re * scale;
            }
            return;
        }
        let half = len / 2;
        let half_buf = &mut work[..half];
        let x0 = spec[0].re;
        let xh = spec[half].re;
        half_buf[0] = Complex64::new(x0 + xh, x0 - xh);
        if half >= 2 {
            let quarter = half / 2;
            for k in 1..quarter {
                let xk = spec[k];
                let xmk = spec[half - k];
                let sum_pair = Complex64::new(xk.re + xmk.re, xk.im - xmk.im);
                let diff_pair = Complex64::new(xk.re - xmk.re, xk.im + xmk.im);
                let rot_diff = self.rfft_twiddles[k].conj() * diff_pair;
                half_buf[k] = Complex64::new(sum_pair.re - rot_diff.im, sum_pair.im + rot_diff.re);
                half_buf[half - k] =
                    Complex64::new(sum_pair.re + rot_diff.im, -sum_pair.im + rot_diff.re);
            }
            let xq = spec[quarter];
            half_buf[quarter] = Complex64::new(2.0 * xq.re, -2.0 * xq.im);
        }

        self.half_plan.ifft_unnorm_in_place(half_buf);

        let out_len = out.len();
        let pairs = out_len / 2;
        for idx in 0..pairs {
            out[2 * idx] = half_buf[idx].re * scale;
            out[2 * idx + 1] = half_buf[idx].im * scale;
        }
        if out_len % 2 == 1 {
            out[2 * pairs] = half_buf[pairs].re * scale;
        }
    }

    /// Standard (`1 / M`) inverse real FFT into `out` (`out.len() <= M`).
    ///
    /// # Panics
    /// Panics if slice lengths violate [`Self::irfft_scaled_into`] preconditions.
    pub fn irfft_into(&self, spec: &[Complex64], out: &mut [f64], work: &mut [Complex64]) {
        self.irfft_scaled_into(spec, self.inv_m, out, work);
    }

    /// Unitary (`1 / sqrt(M)`) inverse real FFT into `out` (`out.len() <= M`).
    ///
    /// # Panics
    /// Panics if slice lengths violate [`Self::irfft_scaled_into`] preconditions.
    pub fn irfft_ortho_into(&self, spec: &[Complex64], out: &mut [f64], work: &mut [Complex64]) {
        self.irfft_scaled_into(spec, self.inv_sqrt_m, out, work);
    }

    /// Apply the orthogonal real Fourier analysis map `Q^T x = pack(rfft_ortho(x))`.
    ///
    /// # Panics
    /// Panics if `x.len() != M`, `out.len() != M`, `spec.len() < M/2 + 1`, or `work.len() < work_len`.
    pub fn apply_real_fourier_analysis(
        &self,
        x: &[f64],
        out: &mut [f64],
        spec: &mut [Complex64],
        work: &mut [Complex64],
    ) {
        assert_eq!(x.len(), self.m);
        assert_eq!(out.len(), self.m);
        let spec_slice = &mut spec[..self.half_spectrum_len()];
        self.rfft_ortho_zero_padded_into(x, spec_slice, work);
        pack_rfft_1d(spec_slice, self.m, out);
    }

    /// Apply the orthogonal real Fourier synthesis map `Q w = irfft_ortho(unpack(w))`.
    ///
    /// # Panics
    /// Panics if `w.len() != M`, `out.len() != M`, `spec.len() < M/2 + 1`, or `work.len() < work_len`.
    pub fn apply_real_fourier_synthesis(
        &self,
        w: &[f64],
        out: &mut [f64],
        spec: &mut [Complex64],
        work: &mut [Complex64],
    ) {
        assert_eq!(w.len(), self.m);
        assert_eq!(out.len(), self.m);
        let spec_slice = &mut spec[..self.half_spectrum_len()];
        unpack_rfft_1d(w, self.m, spec_slice);
        self.irfft_ortho_into(spec_slice, out, work);
    }
}

// ---------------------------------------------------------------------------
// Unitary Real Fourier Packing (1D & 2D Orthogonal Maps R^M <-> rfft)
// ---------------------------------------------------------------------------

/// Pack a unitary 1D `rfft` half-spectrum (`M/2 + 1` complex bins) into `M` real
/// orthogonal coordinates `w`:
/// - `w[0] = spec[0].re` (DC)
/// - `w[M/2] = spec[M/2].re` (Nyquist, for even `M >= 2`)
/// - `w[k] = sqrt(2) * spec[k].re` and `w[M/2 + k] = sqrt(2) * spec[k].im` for `1 <= k < M/2`.
///
/// Preserves the Euclidean norm identically: `||pack(rfft_ortho(x))||_2 == ||x||_2`.
///
/// # Panics
/// Panics if `m == 0`, `m > 1 && m % 2 != 0`, `spec.len() != m / 2 + 1`, or `out.len() != m`.
pub fn pack_rfft_1d(spec: &[Complex64], m: usize, out: &mut [f64]) {
    assert!(m >= 1 && (m == 1 || m % 2 == 0));
    assert_eq!(spec.len(), m / 2 + 1);
    assert_eq!(out.len(), m);
    if m == 1 {
        out[0] = spec[0].re;
        return;
    }
    let half = m / 2;
    out[0] = spec[0].re;
    out[half] = spec[half].re;
    for k in 1..half {
        out[k] = spec[k].re * SQRT_2;
        out[half + k] = spec[k].im * SQRT_2;
    }
}

/// Inverse of [`pack_rfft_1d`]: unpack `M` real orthogonal coordinates into a
/// unitary 1D `rfft` half-spectrum (`M/2 + 1` complex bins).
///
/// # Panics
/// Panics if `m == 0`, `m > 1 && m % 2 != 0`, `w.len() != m`, or `spec.len() != m / 2 + 1`.
pub fn unpack_rfft_1d(w: &[f64], m: usize, spec: &mut [Complex64]) {
    assert!(m >= 1 && (m == 1 || m % 2 == 0));
    assert_eq!(w.len(), m);
    assert_eq!(spec.len(), m / 2 + 1);
    if m == 1 {
        spec[0] = Complex64::new(w[0], 0.0);
        return;
    }
    let half = m / 2;
    spec[0] = Complex64::new(w[0], 0.0);
    spec[half] = Complex64::new(w[half], 0.0);
    for k in 1..half {
        spec[k] = Complex64::new(w[k] * FRAC_1_SQRT_2, w[half + k] * FRAC_1_SQRT_2);
    }
}

/// Pack a unitary 2D `rfft2` half-spectrum (row-major `(m1, m2/2 + 1)`) into `m1 * m2`
/// real orthogonal coordinates for even `m1 >= 2, m2 >= 2`.
///
/// Layout:
/// - `out[0..4]`: four purely real corners `(0,0), (m1/2,0), (0,m2/2), (m1/2,m2/2)`.
/// - Conjugate-paired vertical lines `col in {0, m2/2}`, `1 <= i < m1/2` (Re block then Im block, scaled by `sqrt(2)`).
/// - Interior columns `0 <= i < m1`, `1 <= j < m2/2` (Re block then Im block, scaled by `sqrt(2)`).
///
/// # Panics
/// Panics if `m1 < 2`, `m2 < 2`, either is odd, `spec.len() != m1 * (m2 / 2 + 1)`, or `out.len() != m1 * m2`.
pub fn pack_rfft_2d(spec: &[Complex64], m1: usize, m2: usize, out: &mut [f64]) {
    assert!(m1 >= 2 && m1 % 2 == 0 && m2 >= 2 && m2 % 2 == 0);
    let h1 = m1 / 2;
    let h2 = m2 / 2;
    let stride = h2 + 1;
    assert_eq!(spec.len(), m1 * stride);
    assert_eq!(out.len(), m1 * m2);

    out[0] = spec[0].re;
    out[1] = spec[h1 * stride].re;
    out[2] = spec[h2].re;
    out[3] = spec[h1 * stride + h2].re;
    let mut pos = 4usize;

    for col in [0usize, h2] {
        for i in 1..h1 {
            out[pos] = spec[i * stride + col].re * SQRT_2;
            pos += 1;
        }
        for i in 1..h1 {
            out[pos] = spec[i * stride + col].im * SQRT_2;
            pos += 1;
        }
    }

    for i in 0..m1 {
        let row = i * stride;
        for j in 1..h2 {
            out[pos] = spec[row + j].re * SQRT_2;
            pos += 1;
        }
    }
    for i in 0..m1 {
        let row = i * stride;
        for j in 1..h2 {
            out[pos] = spec[row + j].im * SQRT_2;
            pos += 1;
        }
    }
    debug_assert_eq!(pos, m1 * m2);
}

/// Accumulating variant of [`pack_rfft_2d`]: adds the packed 2D half-spectrum into `out`
/// (`out[idx] += packed[idx]`) with zero heap allocations.
fn pack_rfft_2d_add(spec: &[Complex64], m1: usize, m2: usize, out: &mut [f64]) {
    assert!(m1 >= 2 && m1 % 2 == 0 && m2 >= 2 && m2 % 2 == 0);
    let h1 = m1 / 2;
    let h2 = m2 / 2;
    let stride = h2 + 1;
    assert_eq!(spec.len(), m1 * stride);
    assert_eq!(out.len(), m1 * m2);

    out[0] += spec[0].re;
    out[1] += spec[h1 * stride].re;
    out[2] += spec[h2].re;
    out[3] += spec[h1 * stride + h2].re;
    let mut pos = 4usize;

    for col in [0usize, h2] {
        for i in 1..h1 {
            out[pos] += spec[i * stride + col].re * SQRT_2;
            pos += 1;
        }
        for i in 1..h1 {
            out[pos] += spec[i * stride + col].im * SQRT_2;
            pos += 1;
        }
    }

    for i in 0..m1 {
        let row = i * stride;
        for j in 1..h2 {
            out[pos] += spec[row + j].re * SQRT_2;
            pos += 1;
        }
    }
    for i in 0..m1 {
        let row = i * stride;
        for j in 1..h2 {
            out[pos] += spec[row + j].im * SQRT_2;
            pos += 1;
        }
    }
    debug_assert_eq!(pos, m1 * m2);
}

/// Inverse of [`pack_rfft_2d`]: unpack `m1 * m2` real orthogonal coordinates into a
/// Hermitian-symmetric 2D `rfft2` half-spectrum (row-major `(m1, m2/2 + 1)`).
///
/// # Panics
/// Panics if `m1 < 2`, `m2 < 2`, either is odd, `w.len() != m1 * m2`, or `spec.len() != m1 * (m2 / 2 + 1)`.
pub fn unpack_rfft_2d(w: &[f64], m1: usize, m2: usize, spec: &mut [Complex64]) {
    assert!(m1 >= 2 && m1 % 2 == 0 && m2 >= 2 && m2 % 2 == 0);
    let h1 = m1 / 2;
    let h2 = m2 / 2;
    let stride = h2 + 1;
    assert_eq!(w.len(), m1 * m2);
    assert_eq!(spec.len(), m1 * stride);

    spec[0] = Complex64::new(w[0], 0.0);
    spec[h1 * stride] = Complex64::new(w[1], 0.0);
    spec[h2] = Complex64::new(w[2], 0.0);
    spec[h1 * stride + h2] = Complex64::new(w[3], 0.0);
    let mut pos = 4usize;

    let n_line = h1 - 1;
    for col in [0usize, h2] {
        let re_start = pos;
        let im_start = pos + n_line;
        for k in 0..n_line {
            let i = k + 1;
            let z = Complex64::new(
                w[re_start + k] * FRAC_1_SQRT_2,
                w[im_start + k] * FRAC_1_SQRT_2,
            );
            spec[i * stride + col] = z;
            spec[(m1 - i) * stride + col] = z.conj();
        }
        pos += 2 * n_line;
    }

    let n_int = m1 * (h2 - 1);
    let re_start = pos;
    let im_start = pos + n_int;
    let mut idx = 0usize;
    for i in 0..m1 {
        let row = i * stride;
        for j in 1..h2 {
            spec[row + j] = Complex64::new(
                w[re_start + idx] * FRAC_1_SQRT_2,
                w[im_start + idx] * FRAC_1_SQRT_2,
            );
            idx += 1;
        }
    }
    debug_assert_eq!(im_start + n_int, m1 * m2);
}

fn pack_eigvals_1d(eigvals_rfft: &[f64], m: usize, out: &mut [f64]) {
    if m == 1 {
        out[0] = eigvals_rfft[0];
        return;
    }
    let half = m / 2;
    out[0] = eigvals_rfft[0];
    out[half] = eigvals_rfft[half];
    for k in 1..half {
        let lam = eigvals_rfft[k];
        out[k] = lam;
        out[half + k] = lam;
    }
}

fn pack_eigvals_2d(eigvals_rfft2: &[f64], m1: usize, m2: usize, out: &mut [f64]) {
    let h1 = m1 / 2;
    let h2 = m2 / 2;
    let stride = h2 + 1;
    out[0] = eigvals_rfft2[0];
    out[1] = eigvals_rfft2[h1 * stride];
    out[2] = eigvals_rfft2[h2];
    out[3] = eigvals_rfft2[h1 * stride + h2];
    let mut pos = 4usize;

    for col in [0usize, h2] {
        for i in 1..h1 {
            out[pos] = eigvals_rfft2[i * stride + col];
            pos += 1;
        }
        for i in 1..h1 {
            out[pos] = eigvals_rfft2[i * stride + col];
            pos += 1;
        }
    }
    for _pass in 0..2 {
        for i in 0..m1 {
            let row = i * stride;
            for j in 1..h2 {
                out[pos] = eigvals_rfft2[row + j];
                pos += 1;
            }
        }
    }
    debug_assert_eq!(pos, m1 * m2);
}

// ---------------------------------------------------------------------------
// Stationary Kernel Family & Exact Analytic Derivatives
// ---------------------------------------------------------------------------

/// Stationary isotropic GP covariance kernel parameterized by marginal standard
/// deviation `alpha > 0` (variance `alpha^2`) and lengthscale `rho > 0`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StationaryKernel {
    /// Squared-exponential (RBF) kernel: `alpha^2 * exp(-0.5 * (r / rho)^2)`.
    Rbf,
    /// Matérn-3/2 kernel: `alpha^2 * (1 + sqrt(3)*r/rho) * exp(-sqrt(3)*r/rho)`.
    Matern32,
    /// Matérn-5/2 kernel: `alpha^2 * (1 + sqrt(5)*r/rho + 5*(r/rho)^2 / 3) * exp(-sqrt(5)*r/rho)`.
    Matern52,
    /// Ornstein–Uhlenbeck / Matérn-1/2 kernel: `alpha^2 * exp(-r / rho)`.
    OrnsteinUhlenbeck,
    /// 1D periodic kernel: `alpha^2 * exp(-2 * sin^2(pi * r / period) / rho^2)`.
    Periodic {
        /// Strictly positive period.
        period: f64,
    },
}

/// Kernel value and exact analytic partial derivatives `(k(r), dk/d(alpha), dk/d(rho))`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KernelEval {
    /// Covariance value `k(r; alpha, rho)`.
    pub value: f64,
    /// Partial derivative `dk(r) / d(alpha)`.
    pub d_alpha: f64,
    /// Partial derivative `dk(r) / d(rho)`.
    pub d_rho: f64,
}

impl StationaryKernel {
    /// Validate kernel-specific parameters (such as `period > 0` for [`Self::Periodic`]).
    ///
    /// # Errors
    /// Returns [`CirculantError::InvalidParameter`] if a kernel parameter is invalid.
    pub fn validate(self) -> Result<(), CirculantError> {
        if let Self::Periodic { period } = self
            && (!period.is_finite() || period <= 0.0)
        {
            return Err(CirculantError::InvalidParameter {
                name: "period",
                detail: format!("periodic kernel period must be finite and > 0, got {period}"),
            });
        }
        Ok(())
    }

    /// Evaluate `k(r; alpha, rho)` at Euclidean lag `r >= 0`.
    #[inline]
    #[must_use]
    pub fn eval(self, r: f64, alpha: f64, rho: f64) -> f64 {
        let a2 = alpha * alpha;
        let phi = match self {
            Self::Rbf => {
                let u = r / rho;
                (-0.5 * u * u).exp()
            }
            Self::Matern32 => {
                const SQRT_3: f64 = 1.732_050_807_568_877_2;
                let s = SQRT_3 * r / rho;
                let exp_neg_s = (-s).exp();
                if exp_neg_s == 0.0 {
                    0.0
                } else {
                    (1.0 + s) * exp_neg_s
                }
            }
            Self::Matern52 => {
                const SQRT_5: f64 = 2.236_067_977_499_79;
                let s = SQRT_5 * r / rho;
                let exp_neg_s = (-s).exp();
                if exp_neg_s == 0.0 {
                    0.0
                } else {
                    (1.0 + s + (s * s) / 3.0) * exp_neg_s
                }
            }
            Self::OrnsteinUhlenbeck => (-r / rho).exp(),
            Self::Periodic { period } => {
                let frac = r.rem_euclid(period) / period;
                let s = (PI * frac).sin();
                if s == 0.0 {
                    1.0
                } else {
                    let u = s / rho;
                    let arg = 2.0 * u * u;
                    if arg.is_finite() { (-arg).exp() } else { 0.0 }
                }
            }
        };
        if phi == 0.0 { 0.0 } else { a2 * phi }
    }

    /// Evaluate `(k(r), dk/d(alpha), dk/d(rho))` at Euclidean lag `r >= 0`.
    #[inline]
    #[must_use]
    pub fn eval_with_derivs(self, r: f64, alpha: f64, rho: f64) -> KernelEval {
        let a2 = alpha * alpha;
        let two_a = 2.0 * alpha;
        let (phi, d_phi_num) = match self {
            Self::Rbf => {
                let u = r / rho;
                let u2 = u * u;
                let phi = (-0.5 * u2).exp();
                if phi == 0.0 {
                    (0.0, 0.0)
                } else {
                    (phi, u2 * phi)
                }
            }
            Self::Matern32 => {
                const SQRT_3: f64 = 1.732_050_807_568_877_2;
                let s = SQRT_3 * r / rho;
                let exp_neg_s = (-s).exp();
                if exp_neg_s == 0.0 {
                    (0.0, 0.0)
                } else {
                    let phi = (1.0 + s) * exp_neg_s;
                    let d_num = if phi == 0.0 { 0.0 } else { (s * s) * exp_neg_s };
                    (phi, d_num)
                }
            }
            Self::Matern52 => {
                const SQRT_5: f64 = 2.236_067_977_499_79;
                let s = SQRT_5 * r / rho;
                let exp_neg_s = (-s).exp();
                if exp_neg_s == 0.0 {
                    (0.0, 0.0)
                } else {
                    let s2 = s * s;
                    let phi = (1.0 + s + s2 / 3.0) * exp_neg_s;
                    let d_num = if phi == 0.0 {
                        0.0
                    } else {
                        (s2 * (1.0 + s) / 3.0) * exp_neg_s
                    };
                    (phi, d_num)
                }
            }
            Self::OrnsteinUhlenbeck => {
                let u = r / rho;
                let phi = (-u).exp();
                if phi == 0.0 {
                    (0.0, 0.0)
                } else {
                    (phi, u * phi)
                }
            }
            Self::Periodic { period } => {
                let frac = r.rem_euclid(period) / period;
                let s = (PI * frac).sin();
                if s == 0.0 {
                    (1.0, 0.0)
                } else {
                    let u = s / rho;
                    let arg = 2.0 * u * u;
                    if arg.is_finite() {
                        let phi = (-arg).exp();
                        if phi == 0.0 {
                            (0.0, 0.0)
                        } else {
                            (phi, 2.0 * arg * phi)
                        }
                    } else {
                        (0.0, 0.0)
                    }
                }
            }
        };
        let d_rho = if d_phi_num == 0.0 || alpha == 0.0 {
            0.0
        } else {
            let d_phi = d_phi_num / rho;
            if a2 > 0.0 && d_phi.is_finite() {
                a2 * d_phi
            } else {
                // Rescaled order avoids `0.0 * inf = NaN` when `alpha * alpha` underflows
                // and avoids spurious overflow when `d_phi_num / rho` overflows while
                // `alpha^2 / rho` is finite.
                let scale = (alpha / rho) * alpha;
                if scale == 0.0 { 0.0 } else { scale * d_phi_num }
            }
        };
        KernelEval {
            value: if phi == 0.0 { 0.0 } else { a2 * phi },
            d_alpha: if phi == 0.0 { 0.0 } else { two_a * phi },
            d_rho,
        }
    }
}

fn validate_hyperparams(
    kernel: StationaryKernel,
    alpha: f64,
    rho: f64,
    nugget: f64,
) -> Result<(), CirculantError> {
    kernel.validate()?;
    if !alpha.is_finite() || alpha <= 0.0 || !(alpha * alpha).is_finite() {
        return Err(CirculantError::InvalidParameter {
            name: "alpha",
            detail: format!(
                "marginal scale alpha must be finite, > 0, and have finite alpha^2, got {alpha}"
            ),
        });
    }
    if !rho.is_finite() || rho <= 0.0 {
        return Err(CirculantError::InvalidParameter {
            name: "rho",
            detail: format!("lengthscale rho must be finite and > 0, got {rho}"),
        });
    }
    if !nugget.is_finite() || nugget < 0.0 {
        return Err(CirculantError::InvalidParameter {
            name: "nugget",
            detail: format!("diagonal nugget must be finite and >= 0, got {nugget}"),
        });
    }
    Ok(())
}

fn checked_toeplitz_min_embed(dim: usize) -> Result<usize, CirculantError> {
    dim.checked_sub(1)
        .and_then(|d| d.checked_mul(2))
        .and_then(usize::checked_next_power_of_two)
        .ok_or_else(|| CirculantError::InvalidParameter {
            name: "dim",
            detail: format!("minimum Toeplitz embedding size overflows usize for dim={dim}"),
        })
}

fn checked_2d_sizes(m1: usize, m2: usize) -> Result<(usize, usize), CirculantError> {
    let total = m1
        .checked_mul(m2)
        .ok_or_else(|| CirculantError::InvalidParameter {
            name: "max_embed_dim",
            detail: format!("2D embedding size {m1} * {m2} overflows usize"),
        })?;
    let spec_len = m1
        .checked_mul(m2 / 2 + 1)
        .ok_or_else(|| CirculantError::InvalidParameter {
            name: "max_embed_dim",
            detail: format!("2D spectrum size {m1} * {} overflows usize", m2 / 2 + 1),
        })?;
    Ok((total, spec_len))
}

// ---------------------------------------------------------------------------
// Strict Uniform-Grid Validation (Fail-Closed Negative Control)
// ---------------------------------------------------------------------------

/// Verify that 1D coordinates `coords` are finite, strictly increasing, length `>= 2`,
/// and strictly uniform within `|dx_i - h| <= atol + rtol * |h|`. Returns spacing `h > 0`.
///
/// # Errors
/// - [`CirculantError::InvalidParameter`] if `rtol` or `atol` is negative or non-finite.
/// - [`CirculantError::NonUniformGrid`] if `coords.len() < 2`, any entry is non-finite,
///   any step is non-positive/non-finite, or any spacing deviates beyond tolerance.
pub fn validate_uniform_grid_1d(
    coords: &[f64],
    rtol: f64,
    atol: f64,
) -> Result<f64, CirculantError> {
    if !rtol.is_finite() || rtol < 0.0 {
        return Err(CirculantError::InvalidParameter {
            name: "rtol",
            detail: format!("grid rtol must be finite and >= 0, got {rtol}"),
        });
    }
    if !atol.is_finite() || atol < 0.0 {
        return Err(CirculantError::InvalidParameter {
            name: "atol",
            detail: format!("grid atol must be finite and >= 0, got {atol}"),
        });
    }
    if coords.len() < 2 {
        return Err(CirculantError::NonUniformGrid {
            detail: format!("expected at least 2 grid coordinates, got {}", coords.len()),
        });
    }
    for (idx, &x) in coords.iter().enumerate() {
        if !x.is_finite() {
            return Err(CirculantError::NonUniformGrid {
                detail: format!("non-finite coordinate at index {idx}: {x}"),
            });
        }
    }
    let h = coords[1] - coords[0];
    if !h.is_finite() || h <= 0.0 {
        return Err(CirculantError::NonUniformGrid {
            detail: format!("coordinates must be strictly increasing; initial step is {h}"),
        });
    }
    let tol = atol + rtol * h.abs();
    for i in 1..(coords.len() - 1) {
        let dx = coords[i + 1] - coords[i];
        if !dx.is_finite() || dx <= 0.0 {
            return Err(CirculantError::NonUniformGrid {
                detail: format!(
                    "coordinates must be strictly increasing; step at index {i} is {dx}"
                ),
            });
        }
        let dev = (dx - h).abs();
        if dev > tol {
            return Err(CirculantError::NonUniformGrid {
                detail: format!(
                    "irregular 1D grid at index {i}: step {dx:.6e} deviates from h={h:.6e} by {dev:.3e} > tol={tol:.3e}"
                ),
            });
        }
    }
    Ok(h)
}

/// Verify that 2D tensor-grid axes `(x_coords, y_coords)` are each strictly uniform and
/// increasing. Returns `(hx, hy)`.
///
/// # Errors
/// Propagates any [`CirculantError`] from [`validate_uniform_grid_1d`].
pub fn validate_uniform_grid_2d(
    x_coords: &[f64],
    y_coords: &[f64],
    rtol: f64,
    atol: f64,
) -> Result<(f64, f64), CirculantError> {
    let hx = validate_uniform_grid_1d(x_coords, rtol, atol)?;
    let hy = validate_uniform_grid_1d(y_coords, rtol, atol)?;
    Ok((hx, hy))
}

/// Detect and strictly validate a row-major 2D uniform tensor grid stored as a flattened
/// `[D, 2]` coordinate table (`coords.len() == 2 * D`, row `r = i * n2 + j` holds `(x_i, y_j)`).
///
/// Returns `(n1, n2, hx, hy)` with `n1 >= 2`, `n2 >= 2`, `n1 * n2 == D`, and strictly uniform
/// increasing axes validated by [`validate_uniform_grid_2d`].
///
/// # Errors
/// - [`CirculantError::InvalidParameter`] if `rtol` or `atol` is negative or non-finite.
/// - [`CirculantError::NonUniformGrid`] if `coords` has odd length, fewer than 4 points,
///   non-finite entries, non-rectangular structure, permuted rows, or irregular axis spacing.
pub fn detect_uniform_grid_2d_row_major(
    coords: &[f64],
    rtol: f64,
    atol: f64,
) -> Result<(usize, usize, f64, f64), CirculantError> {
    if !rtol.is_finite() || rtol < 0.0 {
        return Err(CirculantError::InvalidParameter {
            name: "rtol",
            detail: format!("grid rtol must be finite and >= 0, got {rtol}"),
        });
    }
    if !atol.is_finite() || atol < 0.0 {
        return Err(CirculantError::InvalidParameter {
            name: "atol",
            detail: format!("grid atol must be finite and >= 0, got {atol}"),
        });
    }
    if coords.len() < 8 || !coords.len().is_multiple_of(2) {
        return Err(CirculantError::NonUniformGrid {
            detail: format!(
                "expected even flattened [D, 2] 2D grid with D >= 4, got {} floats",
                coords.len()
            ),
        });
    }
    for (idx, &v) in coords.iter().enumerate() {
        if !v.is_finite() {
            return Err(CirculantError::NonUniformGrid {
                detail: format!("non-finite 2D grid coordinate at flat index {idx}: {v}"),
            });
        }
    }
    let d = coords.len() / 2;
    let x0 = coords[0];
    let x0_tol = atol + rtol * x0.abs().max(1.0);
    let mut n2 = 1usize;
    while n2 < d && (coords[2 * n2] - x0).abs() <= x0_tol {
        n2 += 1;
    }
    if n2 < 2 || !d.is_multiple_of(n2) {
        return Err(CirculantError::NonUniformGrid {
            detail: format!(
                "2D coordinates of length {d} do not form a row-major tensor grid (leading constant-x run len = {n2})"
            ),
        });
    }
    let n1 = d / n2;
    if n1 < 2 {
        return Err(CirculantError::NonUniformGrid {
            detail: format!("2D tensor grid requires n1 >= 2 and n2 >= 2, got ({n1}, {n2})"),
        });
    }
    let mut x_axis = Vec::with_capacity(n1);
    for i in 0..n1 {
        x_axis.push(coords[2 * (i * n2)]);
    }
    let mut y_axis = Vec::with_capacity(n2);
    for j in 0..n2 {
        y_axis.push(coords[2 * j + 1]);
    }
    let (hx, hy) = validate_uniform_grid_2d(&x_axis, &y_axis, rtol, atol)?;
    let tol_x = atol + rtol * hx.abs();
    let tol_y = atol + rtol * hy.abs();
    for (i, &xi) in x_axis.iter().enumerate() {
        for (j, &yj) in y_axis.iter().enumerate() {
            let row = i * n2 + j;
            let cx = coords[2 * row];
            let cy = coords[2 * row + 1];
            if (cx - xi).abs() > tol_x || (cy - yj).abs() > tol_y {
                return Err(CirculantError::NonUniformGrid {
                    detail: format!(
                        "2D grid entry ({i}, {j}) = ({cx:.6e}, {cy:.6e}) deviates from tensor product ({xi:.6e}, {yj:.6e})"
                    ),
                });
            }
        }
    }
    Ok((n1, n2, hx, hy))
}

// ---------------------------------------------------------------------------
// Configuration & Reverse-Mode Hyperparameter Gradient Result
// ---------------------------------------------------------------------------

/// Configuration for 1D and 2D circulant embeddings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CirculantConfig {
    /// If `true`, constructs an exact periodic lattice embedding with `M == D`
    /// (requires power-of-two grid dimension `>= 2` along each axis).
    /// If `false`, pads to `M >= (2 * (D - 1)).next_power_of_two()` and doubles `M`
    /// automatically until all eigenvalues exceed `min_eig_tol` (up to `max_embed_dim`).
    pub periodic: bool,
    /// Maximum embedding size per axis (`M <= max_embed_dim` in 1D;
    /// `M1 <= max_embed_dim && M2 <= max_embed_dim` in 2D).
    pub max_embed_dim: usize,
    /// Strict positivity floor required for every circulant eigenvalue (`lambda[k] > min_eig_tol`).
    pub min_eig_tol: f64,
    /// Relative tolerance for uniform-grid validation.
    pub grid_rtol: f64,
    /// Absolute tolerance for uniform-grid validation.
    pub grid_atol: f64,
}

impl Default for CirculantConfig {
    fn default() -> Self {
        Self {
            periodic: false,
            max_embed_dim: 1 << 18,
            min_eig_tol: 0.0,
            grid_rtol: 1e-7,
            grid_atol: 1e-10,
        }
    }
}

impl CirculantConfig {
    /// Non-periodic Wood–Chan Toeplitz embedding configuration with default tolerances.
    #[must_use]
    pub fn non_periodic() -> Self {
        Self::default()
    }

    /// Exact periodic lattice (`M == D`) embedding configuration with default tolerances.
    #[must_use]
    pub fn periodic() -> Self {
        Self {
            periodic: true,
            ..Self::default()
        }
    }

    /// Override maximum per-axis embedding dimension.
    #[must_use]
    pub const fn with_max_embed_dim(mut self, max_embed_dim: usize) -> Self {
        self.max_embed_dim = max_embed_dim;
        self
    }

    /// Override minimum eigenvalue strict positivity floor (`lambda[k] > min_eig_tol`).
    #[must_use]
    pub const fn with_min_eig_tol(mut self, min_eig_tol: f64) -> Self {
        self.min_eig_tol = min_eig_tol;
        self
    }

    /// Override uniform-grid validation tolerances.
    #[must_use]
    pub const fn with_grid_tol(mut self, rtol: f64, atol: f64) -> Self {
        self.grid_rtol = rtol;
        self.grid_atol = atol;
        self
    }

    fn validate(self) -> Result<(), CirculantError> {
        if self.max_embed_dim < 2 {
            return Err(CirculantError::InvalidParameter {
                name: "max_embed_dim",
                detail: format!("max_embed_dim must be >= 2, got {}", self.max_embed_dim),
            });
        }
        if !self.min_eig_tol.is_finite() || self.min_eig_tol < 0.0 {
            return Err(CirculantError::InvalidParameter {
                name: "min_eig_tol",
                detail: format!(
                    "min_eig_tol must be finite and >= 0, got {}",
                    self.min_eig_tol
                ),
            });
        }
        if !self.grid_rtol.is_finite() || self.grid_rtol < 0.0 {
            return Err(CirculantError::InvalidParameter {
                name: "grid_rtol",
                detail: format!("grid_rtol must be finite and >= 0, got {}", self.grid_rtol),
            });
        }
        if !self.grid_atol.is_finite() || self.grid_atol < 0.0 {
            return Err(CirculantError::InvalidParameter {
                name: "grid_atol",
                detail: format!("grid_atol must be finite and >= 0, got {}", self.grid_atol),
            });
        }
        Ok(())
    }
}

/// Exact reverse-mode gradients of a scalar loss `L(f(w; alpha, rho, nugget))`
/// with respect to stationary GP hyperparameters.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct HyperparamGrad {
    /// Partial derivative `dL / d(alpha)`.
    pub d_alpha: f64,
    /// Partial derivative `dL / d(rho)`.
    pub d_rho: f64,
    /// Partial derivative `dL / d(nugget)`.
    pub d_nugget: f64,
}

// ---------------------------------------------------------------------------
// 1D Circulant Embedding & Reusable Scratch Buffer
// ---------------------------------------------------------------------------

/// Reusable zero-allocation scratch workspace for [`CirculantEmbedding1D`].
#[derive(Debug, Clone)]
pub struct CirculantScratch1D {
    embed_size: usize,
    buf_real: Vec<f64>,
    buf_half: Vec<Complex64>,
    buf_fft: Vec<Complex64>,
}

impl CirculantScratch1D {
    /// Allocate a scratch workspace sized for a 1D embedding of size `embed_size` (power of two `>= 2`).
    ///
    /// # Panics
    /// Panics if `embed_size < 2` or is not a power of two.
    #[must_use]
    pub fn new(embed_size: usize) -> Self {
        assert!(
            embed_size >= 2 && embed_size.is_power_of_two(),
            "CirculantScratch1D requires power-of-two embed_size >= 2, got {embed_size}"
        );
        Self {
            embed_size,
            buf_real: vec![0.0; embed_size],
            buf_half: vec![Complex64::ZERO; embed_size / 2 + 1],
            buf_fft: vec![Complex64::ZERO; embed_size / 2],
        }
    }

    /// Embedding size `M` this scratch buffer is allocated for.
    #[inline]
    #[must_use]
    pub const fn embed_size(&self) -> usize {
        self.embed_size
    }

    #[cfg(test)]
    fn buffer_ptrs(&self) -> (*const f64, *const Complex64, *const Complex64) {
        (
            self.buf_real.as_ptr(),
            self.buf_half.as_ptr(),
            self.buf_fft.as_ptr(),
        )
    }
}

/// Exact 1D Toeplitz-to-circulant spectral whitening operator on a uniform grid.
///
/// Represents `f = P Q diag(sqrt(lambda)) w` where `w ~ N(0, I_M)` lives in unitary
/// real Fourier coordinates, `Q^T Q = I_M`, and `Cov(f) = P C P^T = K` holds identically
/// to machine precision.
#[derive(Debug, Clone, PartialEq)]
pub struct CirculantEmbedding1D {
    dim: usize,
    embed_size: usize,
    spacing: f64,
    kernel: StationaryKernel,
    alpha: f64,
    rho: f64,
    nugget: f64,
    periodic: bool,
    min_eig_tol: f64,
    plan: RealFftPlan,
    eigvals_rfft: Vec<f64>,
    sqrt_eigvals_rfft: Vec<f64>,
    eigvals_packed: Vec<f64>,
}

impl CirculantEmbedding1D {
    /// Validate that `coords` is a strictly uniform 1D grid and construct an exact PSD
    /// 1D circulant embedding.
    ///
    /// # Errors
    /// Returns [`CirculantError`] on invalid grid, invalid parameters, non-power-of-two
    /// periodic grid, or failure to obtain a strictly PSD embedding within `max_embed_dim`.
    pub fn from_grid(
        coords: &[f64],
        kernel: StationaryKernel,
        alpha: f64,
        rho: f64,
        nugget: f64,
        config: CirculantConfig,
    ) -> Result<Self, CirculantError> {
        let spacing = validate_uniform_grid_1d(coords, config.grid_rtol, config.grid_atol)?;
        Self::from_uniform(coords.len(), spacing, kernel, alpha, rho, nugget, config)
    }

    /// Construct an exact PSD 1D circulant embedding directly from `(dim, spacing)`.
    ///
    /// # Errors
    /// Returns [`CirculantError`] on invalid dimensions/parameters or failure to achieve
    /// a strictly PSD embedding within `max_embed_dim`.
    pub fn from_uniform(
        dim: usize,
        spacing: f64,
        kernel: StationaryKernel,
        alpha: f64,
        rho: f64,
        nugget: f64,
        config: CirculantConfig,
    ) -> Result<Self, CirculantError> {
        let (m_init, max_m) =
            validate_1d_setup_and_init_dim(dim, spacing, kernel, alpha, rho, nugget, config)?;

        let mut m = m_init;
        loop {
            let plan = RealFftPlan::new(m)?;
            let mut scratch = CirculantScratch1D::new(m);
            let min_eig = compute_first_row_and_eigs_1d(
                &plan,
                spacing,
                kernel,
                alpha,
                rho,
                nugget,
                &mut scratch,
            );
            if min_eig.is_finite() && min_eig > config.min_eig_tol {
                let half_len = m / 2 + 1;
                let mut eigvals_rfft = vec![0.0; half_len];
                let mut sqrt_eigvals_rfft = vec![0.0; half_len];
                for k in 0..half_len {
                    let lam = scratch.buf_half[k].re;
                    eigvals_rfft[k] = lam;
                    sqrt_eigvals_rfft[k] = lam.sqrt();
                }
                let mut eigvals_packed = vec![0.0; m];
                pack_eigvals_1d(&eigvals_rfft, m, &mut eigvals_packed);
                return Ok(Self {
                    dim,
                    embed_size: m,
                    spacing,
                    kernel,
                    alpha,
                    rho,
                    nugget,
                    periodic: config.periodic,
                    min_eig_tol: config.min_eig_tol,
                    plan,
                    eigvals_rfft,
                    sqrt_eigvals_rfft,
                    eigvals_packed,
                });
            }
            if config.periodic {
                return Err(CirculantError::EmbeddingNotPsd {
                    embed_size: m,
                    min_eig,
                });
            }
            match m.checked_mul(2) {
                Some(next_m) if next_m <= max_m => m = next_m,
                _ => {
                    return Err(CirculantError::EmbeddingNotPsd {
                        embed_size: m,
                        min_eig,
                    });
                }
            }
        }
    }

    /// Physical GP grid dimension `D`.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Circulant embedding dimension `M >= D` (power of two).
    #[inline]
    #[must_use]
    pub const fn embed_size(&self) -> usize {
        self.embed_size
    }

    /// Uniform grid spacing `h > 0`.
    #[inline]
    #[must_use]
    pub const fn spacing(&self) -> f64 {
        self.spacing
    }

    /// Stationary kernel family.
    #[inline]
    #[must_use]
    pub const fn kernel(&self) -> StationaryKernel {
        self.kernel
    }

    /// Current marginal scale `alpha > 0`.
    #[inline]
    #[must_use]
    pub const fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Current lengthscale `rho > 0`.
    #[inline]
    #[must_use]
    pub const fn rho(&self) -> f64 {
        self.rho
    }

    /// Current additive diagonal nugget `>= 0`.
    #[inline]
    #[must_use]
    pub const fn nugget(&self) -> f64 {
        self.nugget
    }

    /// Returns `true` iff this embedding was constructed in periodic mode
    /// (`config.periodic == true` with `M == D`).
    ///
    /// Note that a non-periodic `D == 2` embedding (`M == 2`) has `is_periodic() == false`.
    #[inline]
    #[must_use]
    pub const fn is_periodic(&self) -> bool {
        self.periodic && self.embed_size == self.dim
    }

    /// Strict positivity floor enforced on circulant eigenvalues.
    #[inline]
    #[must_use]
    pub const fn min_eig_tol(&self) -> f64 {
        self.min_eig_tol
    }

    /// Circulant eigenvalues aligned with packed real Fourier coordinates `w` (length `M`).
    #[inline]
    #[must_use]
    pub fn eigvals_packed(&self) -> &[f64] {
        &self.eigvals_packed
    }

    /// Minimum circulant eigenvalue across all modes.
    #[must_use]
    pub fn min_eigval(&self) -> f64 {
        self.eigvals_rfft
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
    }

    /// Allocate a reusable zero-allocation scratch workspace matching this embedding.
    #[must_use]
    pub fn make_scratch(&self) -> CirculantScratch1D {
        CirculantScratch1D::new(self.embed_size)
    }

    /// Construct a 1D circulant embedding at an explicit power-of-two `embed_size >= dim`.
    ///
    /// Unlike [`Self::from_uniform`], this never doubles `embed_size`: it fails closed with
    /// [`CirculantError::EmbeddingNotPsd`] if the requested fixed `embed_size` is not strictly PSD.
    ///
    /// # Errors
    /// Returns [`CirculantError`] on invalid dimensions, parameters, or non-PSD spectrum.
    #[allow(clippy::too_many_arguments)]
    pub fn from_uniform_fixed_embed(
        dim: usize,
        embed_size: usize,
        spacing: f64,
        kernel: StationaryKernel,
        alpha: f64,
        rho: f64,
        nugget: f64,
        periodic: bool,
        min_eig_tol: f64,
    ) -> Result<Self, CirculantError> {
        if embed_size > MAX_CIRCULANT_EMBED_AXIS || embed_size > MAX_CIRCULANT_EMBED_TOTAL {
            return Err(CirculantError::InvalidParameter {
                name: "embed_size",
                detail: format!(
                    "fixed 1D embed_size {embed_size} exceeds safety cap (axis <= {MAX_CIRCULANT_EMBED_AXIS}, total <= {MAX_CIRCULANT_EMBED_TOTAL})"
                ),
            });
        }
        let config = CirculantConfig {
            periodic,
            max_embed_dim: embed_size,
            min_eig_tol,
            ..CirculantConfig::default()
        };
        let (min_m, _) =
            validate_1d_setup_and_init_dim(dim, spacing, kernel, alpha, rho, nugget, config)?;
        if embed_size < min_m || !embed_size.is_power_of_two() {
            return Err(CirculantError::InvalidParameter {
                name: "embed_size",
                detail: format!(
                    "fixed 1D embed_size must be power of two >= {min_m}, got {embed_size}"
                ),
            });
        }
        let plan = RealFftPlan::new(embed_size)?;
        let mut scratch = CirculantScratch1D::new(embed_size);
        let min_eig =
            compute_first_row_and_eigs_1d(&plan, spacing, kernel, alpha, rho, nugget, &mut scratch);
        if !min_eig.is_finite() || min_eig <= min_eig_tol {
            return Err(CirculantError::EmbeddingNotPsd {
                embed_size,
                min_eig,
            });
        }
        let half_len = embed_size / 2 + 1;
        let mut eigvals_rfft = vec![0.0; half_len];
        let mut sqrt_eigvals_rfft = vec![0.0; half_len];
        for k in 0..half_len {
            let lam = scratch.buf_half[k].re;
            eigvals_rfft[k] = lam;
            sqrt_eigvals_rfft[k] = lam.sqrt();
        }
        let mut eigvals_packed = vec![0.0; embed_size];
        pack_eigvals_1d(&eigvals_rfft, embed_size, &mut eigvals_packed);
        Ok(Self {
            dim,
            embed_size,
            spacing,
            kernel,
            alpha,
            rho,
            nugget,
            periodic,
            min_eig_tol,
            plan,
            eigvals_rfft,
            sqrt_eigvals_rfft,
            eigvals_packed,
        })
    }

    /// Length of the half-complex spectrum `M/2 + 1`.
    #[inline]
    #[must_use]
    pub const fn half_spectrum_len(&self) -> usize {
        self.embed_size / 2 + 1
    }

    /// Precomputed `sqrt(lambda)` in half-complex `rfft` layout (length `M/2 + 1`).
    #[inline]
    #[must_use]
    pub fn sqrt_eigvals_rfft(&self) -> &[f64] {
        &self.sqrt_eigvals_rfft
    }

    /// Evaluate `sqrt(lambda)` for `(alpha, rho, nugget)` at the fixed embedding size `M`
    /// into `sqrt_eigs_out` (`M/2 + 1`) without mutating `self` and with zero heap allocations.
    ///
    /// # Errors
    /// - [`CirculantError::InvalidParameter`] if `(alpha, rho, nugget)` are invalid.
    /// - [`CirculantError::EmbeddingNotPsd`] if any eigenvalue is `<= self.min_eig_tol()`.
    ///
    /// # Panics
    /// Panics if `sqrt_eigs_out.len() != self.half_spectrum_len()` or `scratch.embed_size() < self.embed_size()`.
    pub fn eval_sqrt_eigvals_into(
        &self,
        alpha: f64,
        rho: f64,
        nugget: f64,
        sqrt_eigs_out: &mut [f64],
        scratch: &mut CirculantScratch1D,
    ) -> Result<(), CirculantError> {
        validate_hyperparams(self.kernel, alpha, rho, nugget)?;
        let m = self.embed_size;
        let half_len = m / 2 + 1;
        assert_eq!(sqrt_eigs_out.len(), half_len);
        assert!(scratch.embed_size >= m);

        let min_eig = compute_first_row_and_eigs_1d(
            &self.plan,
            self.spacing,
            self.kernel,
            alpha,
            rho,
            nugget,
            scratch,
        );
        if !min_eig.is_finite() || min_eig <= self.min_eig_tol {
            return Err(CirculantError::EmbeddingNotPsd {
                embed_size: m,
                min_eig,
            });
        }
        for (dst, z) in sqrt_eigs_out
            .iter_mut()
            .zip(scratch.buf_half[..half_len].iter())
        {
            *dst = z.re.sqrt();
        }
        Ok(())
    }

    /// Forward spectral whitening `f = P Q diag(sqrt_eigs) w` using an external `sqrt_eigs` slice
    /// (`M/2 + 1`), with zero heap allocations.
    ///
    /// # Panics
    /// Panics on mismatched lengths.
    pub fn forward_with_sqrt_eigs_into(
        &self,
        w: &[f64],
        sqrt_eigs: &[f64],
        f_out: &mut [f64],
        scratch: &mut CirculantScratch1D,
    ) {
        let m = self.embed_size;
        let half = m / 2;
        assert_eq!(w.len(), m, "w length mismatch");
        assert_eq!(sqrt_eigs.len(), half + 1, "sqrt_eigs length mismatch");
        assert_eq!(f_out.len(), self.dim, "f_out length mismatch");
        assert!(scratch.embed_size >= m);

        let spec = &mut scratch.buf_half[..=half];
        spec[0] = Complex64::new(w[0] * sqrt_eigs[0], 0.0);
        spec[half] = Complex64::new(w[half] * sqrt_eigs[half], 0.0);
        for k in 1..half {
            let s = sqrt_eigs[k] * FRAC_1_SQRT_2;
            spec[k] = Complex64::new(w[k] * s, w[half + k] * s);
        }
        self.plan
            .irfft_ortho_into(spec, f_out, &mut scratch.buf_fft);
    }

    /// Accumulating adjoint `grad_w_out += diag(sqrt_eigs) Q^T P^T grad_f` in 1 `rfft`
    /// with zero heap allocations.
    ///
    /// # Panics
    /// Panics on mismatched lengths.
    pub fn adjoint_add_with_sqrt_eigs_into(
        &self,
        grad_f: &[f64],
        sqrt_eigs: &[f64],
        grad_w_out: &mut [f64],
        scratch: &mut CirculantScratch1D,
    ) {
        let m = self.embed_size;
        let half = m / 2;
        assert_eq!(grad_f.len(), self.dim, "grad_f length mismatch");
        assert_eq!(sqrt_eigs.len(), half + 1, "sqrt_eigs length mismatch");
        assert_eq!(grad_w_out.len(), m, "grad_w_out length mismatch");
        assert!(scratch.embed_size >= m);

        let spec = &mut scratch.buf_half[..=half];
        self.plan
            .rfft_ortho_zero_padded_into(grad_f, spec, &mut scratch.buf_fft);

        grad_w_out[0] += spec[0].re * sqrt_eigs[0];
        grad_w_out[half] += spec[half].re * sqrt_eigs[half];
        for k in 1..half {
            let s = sqrt_eigs[k] * SQRT_2;
            grad_w_out[k] += spec[k].re * s;
            grad_w_out[half + k] += spec[k].im * s;
        }
    }

    /// Fused accumulating adjoint (`grad_w_out += ...`) and exact `O(M log M)` hyperparameter
    /// gradient `(d_alpha, d_rho, d_nugget)` sharing a single forward `rfft(grad_f)` (2 FFTs total:
    /// 1 `rfft` + 1 `irfft`) with zero heap allocations.
    ///
    /// # Panics
    /// Panics on mismatched lengths.
    #[allow(clippy::cast_precision_loss, clippy::too_many_arguments)]
    #[must_use]
    pub fn adjoint_and_hyperparam_grad_add_with_sqrt_eigs(
        &self,
        w: &[f64],
        grad_f: &[f64],
        alpha: f64,
        rho: f64,
        sqrt_eigs: &[f64],
        grad_w_out: &mut [f64],
        scratch: &mut CirculantScratch1D,
    ) -> HyperparamGrad {
        let m = self.embed_size;
        let half = m / 2;
        assert_eq!(w.len(), m, "w length mismatch");
        assert_eq!(grad_f.len(), self.dim, "grad_f length mismatch");
        assert_eq!(sqrt_eigs.len(), half + 1, "sqrt_eigs length mismatch");
        assert_eq!(grad_w_out.len(), m, "grad_w_out length mismatch");
        assert!(scratch.embed_size >= m);

        // 1. Single rfft_ortho(P^T grad_f)
        let spec = &mut scratch.buf_half[..=half];
        self.plan
            .rfft_ortho_zero_padded_into(grad_f, spec, &mut scratch.buf_fft);

        // 2. Accumulate grad_w AND overwrite spec in-place with mu[k].
        let inv_2_sqrt2 = 0.5 * FRAC_1_SQRT_2;
        let g0 = spec[0].re;
        grad_w_out[0] += g0 * sqrt_eigs[0];
        spec[0] = Complex64::new(0.5 * w[0] * g0 / sqrt_eigs[0], 0.0);

        let gh = spec[half].re;
        grad_w_out[half] += gh * sqrt_eigs[half];
        spec[half] = Complex64::new(0.5 * w[half] * gh / sqrt_eigs[half], 0.0);

        for k in 1..half {
            let gk = spec[k];
            let s = sqrt_eigs[k];
            let s_rt2 = s * SQRT_2;
            grad_w_out[k] += gk.re * s_rt2;
            grad_w_out[half + k] += gk.im * s_rt2;
            let re_prod = w[k] * gk.re + w[half + k] * gk.im;
            spec[k] = Complex64::new(re_prod * inv_2_sqrt2 / s, 0.0);
        }

        // 3. Unnormalized irfft -> grad_c
        let grad_c = &mut scratch.buf_real[..m];
        self.plan
            .irfft_scaled_into(spec, 1.0, grad_c, &mut scratch.buf_fft);

        // 4. Pull back through first circulant row.
        let d_nugget = grad_c[0];
        let k0 = self.kernel.eval_with_derivs(0.0, alpha, rho);
        let mut d_alpha = grad_c[0] * k0.d_alpha;
        let mut d_rho = grad_c[0] * k0.d_rho;

        let kh = self
            .kernel
            .eval_with_derivs((half as f64) * self.spacing, alpha, rho);
        d_alpha += grad_c[half] * kh.d_alpha;
        d_rho += grad_c[half] * kh.d_rho;

        for j in 1..half {
            let r = (j as f64) * self.spacing;
            let kj = self.kernel.eval_with_derivs(r, alpha, rho);
            let g_pair = grad_c[j] + grad_c[m - j];
            d_alpha += g_pair * kj.d_alpha;
            d_rho += g_pair * kj.d_rho;
        }

        HyperparamGrad {
            d_alpha,
            d_rho,
            d_nugget,
        }
    }

    /// Forward spectral whitening map `f = P Q diag(sqrt(lambda)) w` in 1 `irfft`
    /// with zero heap allocations.
    ///
    /// # Panics
    /// Panics if `w.len() != self.embed_size()`, `f_out.len() != self.dim()`, or
    /// `scratch.embed_size() < self.embed_size()`.
    pub fn forward_into(&self, w: &[f64], f_out: &mut [f64], scratch: &mut CirculantScratch1D) {
        let m = self.embed_size;
        let half = m / 2;
        assert_eq!(w.len(), m, "w length mismatch");
        assert_eq!(f_out.len(), self.dim, "f_out length mismatch");
        assert!(
            scratch.embed_size >= m,
            "scratch embed_size {} < required {m}",
            scratch.embed_size
        );

        let spec = &mut scratch.buf_half[..=half];
        spec[0] = Complex64::new(w[0] * self.sqrt_eigvals_rfft[0], 0.0);
        spec[half] = Complex64::new(w[half] * self.sqrt_eigvals_rfft[half], 0.0);
        for k in 1..half {
            let s = self.sqrt_eigvals_rfft[k] * FRAC_1_SQRT_2;
            spec[k] = Complex64::new(w[k] * s, w[half + k] * s);
        }
        self.plan
            .irfft_ortho_into(spec, f_out, &mut scratch.buf_fft);
    }

    /// Exact adjoint of [`Self::forward_into`]: `grad_w = diag(sqrt(lambda)) Q^T P^T grad_f`
    /// in 1 `rfft` with zero heap allocations.
    ///
    /// # Panics
    /// Panics if `grad_f.len() != self.dim()`, `grad_w_out.len() != self.embed_size()`, or
    /// `scratch.embed_size() < self.embed_size()`.
    pub fn adjoint_into(
        &self,
        grad_f: &[f64],
        grad_w_out: &mut [f64],
        scratch: &mut CirculantScratch1D,
    ) {
        let m = self.embed_size;
        let half = m / 2;
        assert_eq!(grad_f.len(), self.dim, "grad_f length mismatch");
        assert_eq!(grad_w_out.len(), m, "grad_w_out length mismatch");
        assert!(
            scratch.embed_size >= m,
            "scratch embed_size {} < required {m}",
            scratch.embed_size
        );

        let spec = &mut scratch.buf_half[..=half];
        self.plan
            .rfft_ortho_zero_padded_into(grad_f, spec, &mut scratch.buf_fft);

        grad_w_out[0] = spec[0].re * self.sqrt_eigvals_rfft[0];
        grad_w_out[half] = spec[half].re * self.sqrt_eigvals_rfft[half];
        for k in 1..half {
            let s = self.sqrt_eigvals_rfft[k] * SQRT_2;
            grad_w_out[k] = spec[k].re * s;
            grad_w_out[half + k] = spec[k].im * s;
        }
    }

    /// Exact prior covariance matrix-vector product `out = K v = P C P^T v`
    /// in 1 `rfft` + 1 `irfft` with zero heap allocations.
    ///
    /// # Panics
    /// Panics if `v.len() != self.dim()`, `out.len() != self.dim()`, or
    /// `scratch.embed_size() < self.embed_size()`.
    pub fn cov_matvec_into(&self, v: &[f64], out: &mut [f64], scratch: &mut CirculantScratch1D) {
        let m = self.embed_size;
        let half = m / 2;
        assert_eq!(v.len(), self.dim, "v length mismatch");
        assert_eq!(out.len(), self.dim, "out length mismatch");
        assert!(
            scratch.embed_size >= m,
            "scratch embed_size {} < required {m}",
            scratch.embed_size
        );

        let spec = &mut scratch.buf_half[..=half];
        self.plan
            .rfft_zero_padded_into(v, spec, &mut scratch.buf_fft);
        for (z, &lam) in spec.iter_mut().zip(self.eigvals_rfft.iter()) {
            *z = z.scale(lam);
        }
        self.plan.irfft_into(spec, out, &mut scratch.buf_fft);
    }

    /// Exact `O(M log M)` reverse-mode gradient `(d_alpha, d_rho, d_nugget)` of a scalar loss
    /// `L(f(w; alpha, rho, nugget))` given `w` and upstream gradient `grad_f = dL/df`,
    /// with zero heap allocations.
    ///
    /// # Panics
    /// Panics if `w.len() != self.embed_size()`, `grad_f.len() != self.dim()`, or
    /// `scratch.embed_size() < self.embed_size()`.
    #[allow(clippy::cast_precision_loss)]
    #[must_use]
    pub fn hyperparam_grad(
        &self,
        w: &[f64],
        grad_f: &[f64],
        scratch: &mut CirculantScratch1D,
    ) -> HyperparamGrad {
        let m = self.embed_size;
        let half = m / 2;
        assert_eq!(w.len(), m, "w length mismatch");
        assert_eq!(grad_f.len(), self.dim, "grad_f length mismatch");
        assert!(
            scratch.embed_size >= m,
            "scratch embed_size {} < required {m}",
            scratch.embed_size
        );

        // 1. G_hat = rfft_ortho(P^T grad_f)
        let spec = &mut scratch.buf_half[..=half];
        self.plan
            .rfft_ortho_zero_padded_into(grad_f, spec, &mut scratch.buf_fft);

        // 2. mu[k] = Re(W_hat[k] * conj(G_hat[k])) / (2 * sqrt(lambda[k]))
        //    For 1 <= k < M/2, W_hat[k] = (w[k] + i*w[half + k]) / sqrt(2), so the
        //    extra 1 / sqrt(2) factor yields 1 / (2 * sqrt(2) * sqrt(lambda[k])).
        let inv_2_sqrt2 = 0.5 * FRAC_1_SQRT_2;
        spec[0] = Complex64::new(0.5 * w[0] * spec[0].re / self.sqrt_eigvals_rfft[0], 0.0);
        spec[half] = Complex64::new(
            0.5 * w[half] * spec[half].re / self.sqrt_eigvals_rfft[half],
            0.0,
        );
        for k in 1..half {
            let re_prod = w[k] * spec[k].re + w[half + k] * spec[k].im;
            spec[k] = Complex64::new(re_prod * inv_2_sqrt2 / self.sqrt_eigvals_rfft[k], 0.0);
        }

        // 3. grad_c[j] = sum_{k=0}^{M-1} mu[k] exp(+2*pi*i*k*j / M)  (unnormalized irfft)
        let grad_c = &mut scratch.buf_real[..m];
        self.plan
            .irfft_scaled_into(spec, 1.0, grad_c, &mut scratch.buf_fft);

        // 4. Pull back through first circulant row c[j] = k(min(j, M - j) * h) + delta_{j,0} * nugget.
        let d_nugget = grad_c[0];
        let k0 = self.kernel.eval_with_derivs(0.0, self.alpha, self.rho);
        let mut d_alpha = grad_c[0] * k0.d_alpha;
        let mut d_rho = grad_c[0] * k0.d_rho;

        let kh = self
            .kernel
            .eval_with_derivs((half as f64) * self.spacing, self.alpha, self.rho);
        d_alpha += grad_c[half] * kh.d_alpha;
        d_rho += grad_c[half] * kh.d_rho;

        for j in 1..half {
            let r = (j as f64) * self.spacing;
            let kj = self.kernel.eval_with_derivs(r, self.alpha, self.rho);
            let g_pair = grad_c[j] + grad_c[m - j];
            d_alpha += g_pair * kj.d_alpha;
            d_rho += g_pair * kj.d_rho;
        }

        HyperparamGrad {
            d_alpha,
            d_rho,
            d_nugget,
        }
    }

    /// Recompute circulant eigenvalues and square roots in-place for new hyperparameters
    /// `(alpha, rho, nugget)` at the fixed embedding size `M`, with zero heap allocations.
    ///
    /// Strong exception safety: if the fixed `M` fails to be strictly PSD
    /// (`min_k lambda[k] <= min_eig_tol`), returns [`CirculantError::EmbeddingNotPsd`]
    /// without mutating `self`.
    ///
    /// # Errors
    /// - [`CirculantError::InvalidParameter`] if `alpha`, `rho`, or `nugget` is invalid.
    /// - [`CirculantError::EmbeddingNotPsd`] if any new eigenvalue is `<= self.min_eig_tol()`.
    ///
    /// # Panics
    /// Panics if `scratch.embed_size() < self.embed_size()`.
    pub fn update_hyperparams(
        &mut self,
        alpha: f64,
        rho: f64,
        nugget: f64,
        scratch: &mut CirculantScratch1D,
    ) -> Result<(), CirculantError> {
        validate_hyperparams(self.kernel, alpha, rho, nugget)?;
        let m = self.embed_size;
        assert!(
            scratch.embed_size >= m,
            "scratch embed_size {} < required {m}",
            scratch.embed_size
        );

        let min_eig = compute_first_row_and_eigs_1d(
            &self.plan,
            self.spacing,
            self.kernel,
            alpha,
            rho,
            nugget,
            scratch,
        );
        if !min_eig.is_finite() || min_eig <= self.min_eig_tol {
            return Err(CirculantError::EmbeddingNotPsd {
                embed_size: m,
                min_eig,
            });
        }

        let half_len = m / 2 + 1;
        for k in 0..half_len {
            let lam = scratch.buf_half[k].re;
            self.eigvals_rfft[k] = lam;
            self.sqrt_eigvals_rfft[k] = lam.sqrt();
        }
        pack_eigvals_1d(&self.eigvals_rfft, m, &mut self.eigvals_packed);
        self.alpha = alpha;
        self.rho = rho;
        self.nugget = nugget;
        Ok(())
    }

    /// Write the exact diagonal Fourier-accelerated HMC (FAHMC) mass matrix
    /// `m_w(k) = 1.0 + h_bar * lambda(k)` in whitened Fourier coordinates `w` into `out`
    /// with zero heap allocations.
    ///
    /// Matches `V011CirculantSkewT.lean` (`fahmcFourierMass`, `fahmc_mass_congruence`):
    /// under `f = A w = Q diag(sqrt(lambda)) w`, the field-space mass matrix
    /// `M_f = C^{-1} + h_bar * I` pulls back identically to `A^T M_f A = I + h_bar * diag(lambda)`.
    ///
    /// # Errors
    /// - [`CirculantError::PeriodicOnly`] whenever [`Self::is_periodic`] is `false`
    ///   (i.e. constructed with `config.periodic == false`, including non-periodic `D == 2`
    ///   and any padded `M > D` embedding); see `paddedWhitening_gram_not_diagonal` and
    ///   `harlequin#86`.
    /// - [`CirculantError::InvalidParameter`] if `h_bar` is negative or non-finite.
    /// - [`CirculantError::DimensionMismatch`] if `out.len() != self.embed_size()`.
    pub fn fahmc_kspace_mass_diag(
        &self,
        h_bar: f64,
        out: &mut [f64],
    ) -> Result<(), CirculantError> {
        if !self.is_periodic() {
            return Err(CirculantError::PeriodicOnly);
        }
        self.fahmc_kspace_mass_diag_unchecked(h_bar, out)
    }

    /// Unchecked variant of [`Self::fahmc_kspace_mass_diag`] that writes
    /// `1.0 + h_bar * lambda(k)` even on padded embeddings (`M > D`).
    ///
    /// Note: on padded embeddings (`M > D`), `A^T A` is non-diagonal, so this diagonal
    /// mass matrix is only a heuristic approximation rather than the exact congruence
    /// `A^T (C^{-1} + h_bar * I) A`.
    ///
    /// # Errors
    /// - [`CirculantError::InvalidParameter`] if `h_bar` is negative or non-finite.
    /// - [`CirculantError::DimensionMismatch`] if `out.len() != self.embed_size()`.
    pub fn fahmc_kspace_mass_diag_unchecked(
        &self,
        h_bar: f64,
        out: &mut [f64],
    ) -> Result<(), CirculantError> {
        validate_hbar_and_len(h_bar, self.embed_size, out.len())?;
        for (dst, &lam) in out.iter_mut().zip(self.eigvals_packed.iter()) {
            *dst = 1.0 + h_bar * lam;
        }
        Ok(())
    }

    /// Write the exact diagonal inverse FAHMC mass matrix
    /// `m_w(k)^{-1} = 1.0 / (1.0 + h_bar * lambda(k))` (`fahmcFourierMass_inv`) into `out`.
    ///
    /// # Errors
    /// - [`CirculantError::PeriodicOnly`] whenever [`Self::is_periodic`] is `false`
    ///   (including non-periodic `D == 2` and any padded `M > D` embedding).
    /// - [`CirculantError::InvalidParameter`] if `h_bar` is negative or non-finite.
    /// - [`CirculantError::DimensionMismatch`] if `out.len() != self.embed_size()`.
    pub fn fahmc_kspace_inv_mass_diag(
        &self,
        h_bar: f64,
        out: &mut [f64],
    ) -> Result<(), CirculantError> {
        if !self.is_periodic() {
            return Err(CirculantError::PeriodicOnly);
        }
        self.fahmc_kspace_inv_mass_diag_unchecked(h_bar, out)
    }

    /// Unchecked variant of [`Self::fahmc_kspace_inv_mass_diag`] that allows padded embeddings.
    ///
    /// # Errors
    /// - [`CirculantError::InvalidParameter`] if `h_bar` is negative or non-finite.
    /// - [`CirculantError::DimensionMismatch`] if `out.len() != self.embed_size()`.
    pub fn fahmc_kspace_inv_mass_diag_unchecked(
        &self,
        h_bar: f64,
        out: &mut [f64],
    ) -> Result<(), CirculantError> {
        validate_hbar_and_len(h_bar, self.embed_size, out.len())?;
        for (dst, &lam) in out.iter_mut().zip(self.eigvals_packed.iter()) {
            *dst = 1.0 / (1.0 + h_bar * lam);
        }
        Ok(())
    }
}

#[allow(clippy::cast_precision_loss)]
fn validate_1d_setup_and_init_dim(
    dim: usize,
    spacing: f64,
    kernel: StationaryKernel,
    alpha: f64,
    rho: f64,
    nugget: f64,
    config: CirculantConfig,
) -> Result<(usize, usize), CirculantError> {
    config.validate()?;
    validate_hyperparams(kernel, alpha, rho, nugget)?;
    if dim < 2 {
        return Err(CirculantError::NonUniformGrid {
            detail: format!("expected grid dimension >= 2, got {dim}"),
        });
    }
    if !spacing.is_finite() || spacing <= 0.0 {
        return Err(CirculantError::InvalidParameter {
            name: "spacing",
            detail: format!("grid spacing must be finite and > 0, got {spacing}"),
        });
    }

    if config.periodic {
        if !dim.is_power_of_two() {
            return Err(CirculantError::PeriodicRequiresPowerOfTwo { dim });
        }
        if dim > config.max_embed_dim {
            return Err(CirculantError::InvalidParameter {
                name: "max_embed_dim",
                detail: format!(
                    "max_embed_dim ({}) is smaller than periodic embedding size {dim}",
                    config.max_embed_dim
                ),
            });
        }
        if let StationaryKernel::Periodic { period } = kernel {
            let circumference = (dim as f64) * spacing;
            let ratio = circumference / period;
            let k = ratio.round();
            let tol = config.grid_atol + config.grid_rtol * k;
            if !ratio.is_finite() || k < 1.0 || (ratio - k).abs() > tol {
                return Err(CirculantError::InvalidParameter {
                    name: "period",
                    detail: format!(
                        "periodic lattice circumference D*h={circumference:.6e} must be a positive integer multiple of period={period:.6e} (ratio={ratio:.6e})"
                    ),
                });
            }
        }
        Ok((dim, dim))
    } else {
        let min_m = checked_toeplitz_min_embed(dim)?;
        if min_m > config.max_embed_dim {
            return Err(CirculantError::InvalidParameter {
                name: "max_embed_dim",
                detail: format!(
                    "max_embed_dim ({}) is smaller than minimum Toeplitz embedding size {min_m} for dim={dim}",
                    config.max_embed_dim
                ),
            });
        }
        Ok((min_m, config.max_embed_dim))
    }
}

#[allow(clippy::cast_precision_loss)]
fn compute_first_row_and_eigs_1d(
    plan: &RealFftPlan,
    spacing: f64,
    kernel: StationaryKernel,
    alpha: f64,
    rho: f64,
    nugget: f64,
    scratch: &mut CirculantScratch1D,
) -> f64 {
    let m = plan.len();
    let half = m / 2;
    let first_row = &mut scratch.buf_real[..m];
    first_row[0] = kernel.eval(0.0, alpha, rho) + nugget;
    first_row[half] = kernel.eval((half as f64) * spacing, alpha, rho);
    for j in 1..half {
        let val = kernel.eval((j as f64) * spacing, alpha, rho);
        first_row[j] = val;
        first_row[m - j] = val;
    }

    let spec = &mut scratch.buf_half[..=half];
    plan.rfft_into(first_row, spec, &mut scratch.buf_fft);

    let mut min_eig = f64::INFINITY;
    for z in spec.iter() {
        let lam = z.re;
        if !lam.is_finite() {
            return f64::NAN;
        }
        if lam < min_eig {
            min_eig = lam;
        }
    }
    min_eig
}

fn validate_hbar_and_len(h_bar: f64, expected: usize, actual: usize) -> Result<(), CirculantError> {
    if !h_bar.is_finite() || h_bar < 0.0 {
        return Err(CirculantError::InvalidParameter {
            name: "h_bar",
            detail: format!(
                "FAHMC likelihood curvature h_bar must be finite and >= 0, got {h_bar}"
            ),
        });
    }
    if actual != expected {
        return Err(CirculantError::DimensionMismatch { expected, actual });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 2D BCCB / BTTB Circulant Embedding & Reusable Scratch Buffer
// ---------------------------------------------------------------------------

/// Reusable zero-allocation scratch workspace for [`CirculantEmbedding2D`].
#[derive(Debug, Clone)]
pub struct CirculantScratch2D {
    m1: usize,
    m2: usize,
    buf_spec: Vec<Complex64>,
    buf_col: Vec<Complex64>,
    buf_row_fft: Vec<Complex64>,
    buf_real: Vec<f64>,
}

impl CirculantScratch2D {
    /// Allocate a scratch workspace for a 2D embedding of grid size `(m1, m2)` (both powers of two `>= 2`).
    ///
    /// # Panics
    /// Panics if `m1 < 2`, `m2 < 2`, or either is not a power of two.
    #[must_use]
    pub fn new(m1: usize, m2: usize) -> Self {
        assert!(
            m1 >= 2 && m1.is_power_of_two() && m2 >= 2 && m2.is_power_of_two(),
            "CirculantScratch2D requires power-of-two (m1, m2) >= 2, got ({m1}, {m2})"
        );
        let h2 = m2 / 2;
        let total = m1
            .checked_mul(m2)
            .expect("CirculantScratch2D total size m1 * m2 overflows usize");
        let spec_len = m1
            .checked_mul(h2 + 1)
            .expect("CirculantScratch2D spectrum size m1 * (m2 / 2 + 1) overflows usize");
        Self {
            m1,
            m2,
            buf_spec: vec![Complex64::ZERO; spec_len],
            buf_col: vec![Complex64::ZERO; m1],
            buf_row_fft: vec![Complex64::ZERO; h2],
            buf_real: vec![0.0; total],
        }
    }

    /// Embedded grid dimensions `(m1, m2)` this scratch buffer is allocated for.
    #[inline]
    #[must_use]
    pub const fn embed_dims(&self) -> (usize, usize) {
        (self.m1, self.m2)
    }

    #[cfg(test)]
    fn buffer_ptrs(
        &self,
    ) -> (
        *const Complex64,
        *const Complex64,
        *const Complex64,
        *const f64,
    ) {
        (
            self.buf_spec.as_ptr(),
            self.buf_col.as_ptr(),
            self.buf_row_fft.as_ptr(),
            self.buf_real.as_ptr(),
        )
    }
}

/// Exact 2D BTTB-to-BCCB spectral whitening operator on a uniform `(n1, n2)` tensor grid
/// (row-major indexing `idx = i * n2 + j`).
#[derive(Debug, Clone, PartialEq)]
pub struct CirculantEmbedding2D {
    n1: usize,
    n2: usize,
    m1: usize,
    m2: usize,
    hx: f64,
    hy: f64,
    kernel: StationaryKernel,
    alpha: f64,
    rho: f64,
    nugget: f64,
    periodic: bool,
    min_eig_tol: f64,
    plan_col: Radix2Plan,
    plan_row: RealFftPlan,
    inv_m12: f64,
    inv_sqrt_m12: f64,
    eigvals_rfft2: Vec<f64>,
    sqrt_eigvals_rfft2: Vec<f64>,
    eigvals_packed: Vec<f64>,
}

impl CirculantEmbedding2D {
    /// Validate uniform 2D axes `(x_coords, y_coords)` and construct an exact PSD
    /// 2D BCCB circulant embedding.
    ///
    /// # Errors
    /// Returns [`CirculantError`] on irregular grids, `Periodic` kernel, invalid parameters,
    /// non-power-of-two periodic axes, or failure to achieve strict PSD within `max_embed_dim`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_grid(
        x_coords: &[f64],
        y_coords: &[f64],
        kernel: StationaryKernel,
        alpha: f64,
        rho: f64,
        nugget: f64,
        config: CirculantConfig,
    ) -> Result<Self, CirculantError> {
        let (hx, hy) =
            validate_uniform_grid_2d(x_coords, y_coords, config.grid_rtol, config.grid_atol)?;
        Self::from_uniform(
            x_coords.len(),
            y_coords.len(),
            hx,
            hy,
            kernel,
            alpha,
            rho,
            nugget,
            config,
        )
    }

    /// Construct an exact PSD 2D BCCB circulant embedding directly from `(n1, n2, hx, hy)`.
    ///
    /// # Errors
    /// Returns [`CirculantError`] on unsupported kernel (`Periodic`), invalid dimensions or
    /// parameters, or failure to obtain a strictly PSD embedding within `max_embed_dim`.
    #[allow(clippy::too_many_arguments, clippy::cast_precision_loss)]
    pub fn from_uniform(
        n1: usize,
        n2: usize,
        hx: f64,
        hy: f64,
        kernel: StationaryKernel,
        alpha: f64,
        rho: f64,
        nugget: f64,
        config: CirculantConfig,
    ) -> Result<Self, CirculantError> {
        let (mut m1, mut m2) =
            validate_2d_setup_and_init_dims(n1, n2, hx, hy, kernel, alpha, rho, nugget, config)?;

        loop {
            let (total_size, spec_len) = checked_2d_sizes(m1, m2)?;
            let plan_col = Radix2Plan::new(m1)?;
            let plan_row = RealFftPlan::new(m2)?;
            let mut scratch = CirculantScratch2D::new(m1, m2);
            let min_eig = compute_first_block_and_eigs_2d(
                &plan_col,
                &plan_row,
                hx,
                hy,
                kernel,
                alpha,
                rho,
                nugget,
                &mut scratch,
            );
            if min_eig.is_finite() && min_eig > config.min_eig_tol {
                let mut eigvals_rfft2 = vec![0.0; spec_len];
                let mut sqrt_eigvals_rfft2 = vec![0.0; spec_len];
                for k in 0..spec_len {
                    let lam = scratch.buf_spec[k].re;
                    eigvals_rfft2[k] = lam;
                    sqrt_eigvals_rfft2[k] = lam.sqrt();
                }
                let mut eigvals_packed = vec![0.0; total_size];
                pack_eigvals_2d(&eigvals_rfft2, m1, m2, &mut eigvals_packed);
                let m12_f = total_size as f64;
                return Ok(Self {
                    n1,
                    n2,
                    m1,
                    m2,
                    hx,
                    hy,
                    kernel,
                    alpha,
                    rho,
                    nugget,
                    periodic: config.periodic,
                    min_eig_tol: config.min_eig_tol,
                    plan_col,
                    plan_row,
                    inv_m12: 1.0 / m12_f,
                    inv_sqrt_m12: 1.0 / m12_f.sqrt(),
                    eigvals_rfft2,
                    sqrt_eigvals_rfft2,
                    eigvals_packed,
                });
            }
            if config.periodic {
                return Err(CirculantError::EmbeddingNotPsd {
                    embed_size: total_size,
                    min_eig,
                });
            }
            match (m1.checked_mul(2), m2.checked_mul(2)) {
                (Some(next_m1), Some(next_m2))
                    if next_m1 <= config.max_embed_dim
                        && next_m2 <= config.max_embed_dim
                        && checked_2d_sizes(next_m1, next_m2).is_ok() =>
                {
                    m1 = next_m1;
                    m2 = next_m2;
                }
                _ => {
                    return Err(CirculantError::EmbeddingNotPsd {
                        embed_size: total_size,
                        min_eig,
                    });
                }
            }
        }
    }

    /// Physical grid rows `n1`.
    #[inline]
    #[must_use]
    pub const fn n1(&self) -> usize {
        self.n1
    }

    /// Physical grid columns `n2`.
    #[inline]
    #[must_use]
    pub const fn n2(&self) -> usize {
        self.n2
    }

    /// Total physical GP dimension `D = n1 * n2`.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.n1 * self.n2
    }

    /// Embedded grid rows `m1` (power of two).
    #[inline]
    #[must_use]
    pub const fn m1(&self) -> usize {
        self.m1
    }

    /// Embedded grid columns `m2` (power of two).
    #[inline]
    #[must_use]
    pub const fn m2(&self) -> usize {
        self.m2
    }

    /// Total embedded dimension `M1 * M2`.
    #[inline]
    #[must_use]
    pub const fn embed_size(&self) -> usize {
        self.m1 * self.m2
    }

    /// Uniform x-axis spacing `hx > 0`.
    #[inline]
    #[must_use]
    pub const fn spacing_x(&self) -> f64 {
        self.hx
    }

    /// Uniform y-axis spacing `hy > 0`.
    #[inline]
    #[must_use]
    pub const fn spacing_y(&self) -> f64 {
        self.hy
    }

    /// Stationary kernel family.
    #[inline]
    #[must_use]
    pub const fn kernel(&self) -> StationaryKernel {
        self.kernel
    }

    /// Current marginal scale `alpha > 0`.
    #[inline]
    #[must_use]
    pub const fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Current lengthscale `rho > 0`.
    #[inline]
    #[must_use]
    pub const fn rho(&self) -> f64 {
        self.rho
    }

    /// Current additive diagonal nugget `>= 0`.
    #[inline]
    #[must_use]
    pub const fn nugget(&self) -> f64 {
        self.nugget
    }

    /// Returns `true` iff this embedding was constructed in periodic mode
    /// (`config.periodic == true` with `m1 == n1 && m2 == n2`).
    ///
    /// Note that a non-periodic `2x2` embedding (`m1 == 2, m2 == 2`) has `is_periodic() == false`.
    #[inline]
    #[must_use]
    pub const fn is_periodic(&self) -> bool {
        self.periodic && self.m1 == self.n1 && self.m2 == self.n2
    }

    /// Strict positivity floor enforced on circulant eigenvalues.
    #[inline]
    #[must_use]
    pub const fn min_eig_tol(&self) -> f64 {
        self.min_eig_tol
    }

    /// Packed 2D circulant eigenvalues aligned with `w` (length `m1 * m2`).
    #[inline]
    #[must_use]
    pub fn eigvals_packed(&self) -> &[f64] {
        &self.eigvals_packed
    }

    /// Minimum circulant eigenvalue across all 2D modes.
    #[must_use]
    pub fn min_eigval(&self) -> f64 {
        self.eigvals_rfft2
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
    }

    /// Allocate a reusable zero-allocation scratch workspace matching this 2D embedding.
    #[must_use]
    pub fn make_scratch(&self) -> CirculantScratch2D {
        CirculantScratch2D::new(self.m1, self.m2)
    }

    /// Construct a 2D circulant embedding at explicit power-of-two `(m1, m2)` without doubling.
    ///
    /// # Errors
    /// Returns [`CirculantError`] on invalid dimensions, unsupported kernel, invalid parameters,
    /// or non-PSD spectrum at the requested fixed `(m1, m2)`.
    #[allow(clippy::too_many_arguments, clippy::cast_precision_loss)]
    pub fn from_uniform_fixed_embed(
        n1: usize,
        n2: usize,
        m1: usize,
        m2: usize,
        hx: f64,
        hy: f64,
        kernel: StationaryKernel,
        alpha: f64,
        rho: f64,
        nugget: f64,
        periodic: bool,
        min_eig_tol: f64,
    ) -> Result<Self, CirculantError> {
        if m1 > MAX_CIRCULANT_EMBED_AXIS || m2 > MAX_CIRCULANT_EMBED_AXIS {
            return Err(CirculantError::InvalidParameter {
                name: "embed_dims",
                detail: format!(
                    "fixed 2D embed dims ({m1}, {m2}) exceed per-axis safety cap {MAX_CIRCULANT_EMBED_AXIS}"
                ),
            });
        }
        let (total_size_cap_check, _) = checked_2d_sizes(m1, m2)?;
        if total_size_cap_check > MAX_CIRCULANT_EMBED_TOTAL {
            return Err(CirculantError::InvalidParameter {
                name: "embed_dims",
                detail: format!(
                    "fixed 2D total embed size {total_size_cap_check} exceeds safety cap {MAX_CIRCULANT_EMBED_TOTAL}"
                ),
            });
        }
        let config = CirculantConfig {
            periodic,
            max_embed_dim: m1.max(m2),
            min_eig_tol,
            ..CirculantConfig::default()
        };
        let (min_m1, min_m2) =
            validate_2d_setup_and_init_dims(n1, n2, hx, hy, kernel, alpha, rho, nugget, config)?;
        if m1 < min_m1 || !m1.is_power_of_two() || m2 < min_m2 || !m2.is_power_of_two() {
            return Err(CirculantError::InvalidParameter {
                name: "embed_dims",
                detail: format!(
                    "fixed 2D embed dims must be powers of two >= ({min_m1}, {min_m2}), got ({m1}, {m2})"
                ),
            });
        }
        let (total_size, spec_len) = checked_2d_sizes(m1, m2)?;
        let plan_col = Radix2Plan::new(m1)?;
        let plan_row = RealFftPlan::new(m2)?;
        let mut scratch = CirculantScratch2D::new(m1, m2);
        let min_eig = compute_first_block_and_eigs_2d(
            &plan_col,
            &plan_row,
            hx,
            hy,
            kernel,
            alpha,
            rho,
            nugget,
            &mut scratch,
        );
        if !min_eig.is_finite() || min_eig <= min_eig_tol {
            return Err(CirculantError::EmbeddingNotPsd {
                embed_size: total_size,
                min_eig,
            });
        }
        let mut eigvals_rfft2 = vec![0.0; spec_len];
        let mut sqrt_eigvals_rfft2 = vec![0.0; spec_len];
        for k in 0..spec_len {
            let lam = scratch.buf_spec[k].re;
            eigvals_rfft2[k] = lam;
            sqrt_eigvals_rfft2[k] = lam.sqrt();
        }
        let mut eigvals_packed = vec![0.0; total_size];
        pack_eigvals_2d(&eigvals_rfft2, m1, m2, &mut eigvals_packed);
        let m12_f = total_size as f64;
        Ok(Self {
            n1,
            n2,
            m1,
            m2,
            hx,
            hy,
            kernel,
            alpha,
            rho,
            nugget,
            periodic,
            min_eig_tol,
            plan_col,
            plan_row,
            inv_m12: 1.0 / m12_f,
            inv_sqrt_m12: 1.0 / m12_f.sqrt(),
            eigvals_rfft2,
            sqrt_eigvals_rfft2,
            eigvals_packed,
        })
    }

    /// Length of the 2D half-complex spectrum `m1 * (m2 / 2 + 1)`.
    #[inline]
    #[must_use]
    pub const fn half_spectrum_len(&self) -> usize {
        self.m1 * (self.m2 / 2 + 1)
    }

    /// Precomputed 2D `sqrt(lambda)` in row-major `rfft2` layout (`m1 * (m2 / 2 + 1)`).
    #[inline]
    #[must_use]
    pub fn sqrt_eigvals_rfft2(&self) -> &[f64] {
        &self.sqrt_eigvals_rfft2
    }

    /// Evaluate 2D `sqrt(lambda)` for `(alpha, rho, nugget)` at fixed `(m1, m2)` into
    /// `sqrt_eigs_out` without mutating `self` and with zero heap allocations.
    ///
    /// # Errors
    /// - [`CirculantError::InvalidParameter`] if `(alpha, rho, nugget)` are invalid.
    /// - [`CirculantError::EmbeddingNotPsd`] if any eigenvalue is `<= self.min_eig_tol()`.
    ///
    /// # Panics
    /// Panics on mismatched lengths or scratch dims.
    pub fn eval_sqrt_eigvals_into(
        &self,
        alpha: f64,
        rho: f64,
        nugget: f64,
        sqrt_eigs_out: &mut [f64],
        scratch: &mut CirculantScratch2D,
    ) -> Result<(), CirculantError> {
        validate_hyperparams(self.kernel, alpha, rho, nugget)?;
        let (m1, m2) = (self.m1, self.m2);
        let spec_len = m1 * (m2 / 2 + 1);
        assert_eq!(sqrt_eigs_out.len(), spec_len);
        assert_eq!(scratch.embed_dims(), (m1, m2));

        let min_eig = compute_first_block_and_eigs_2d(
            &self.plan_col,
            &self.plan_row,
            self.hx,
            self.hy,
            self.kernel,
            alpha,
            rho,
            nugget,
            scratch,
        );
        if !min_eig.is_finite() || min_eig <= self.min_eig_tol {
            return Err(CirculantError::EmbeddingNotPsd {
                embed_size: m1 * m2,
                min_eig,
            });
        }
        for (dst, z) in sqrt_eigs_out.iter_mut().zip(scratch.buf_spec.iter()) {
            *dst = z.re.sqrt();
        }
        Ok(())
    }

    /// Forward 2D spectral whitening using an external `sqrt_eigs` slice (`m1 * (m2 / 2 + 1)`)
    /// with zero heap allocations.
    ///
    /// # Panics
    /// Panics on mismatched lengths or scratch dims.
    pub fn forward_with_sqrt_eigs_into(
        &self,
        w: &[f64],
        sqrt_eigs: &[f64],
        f_out: &mut [f64],
        scratch: &mut CirculantScratch2D,
    ) {
        let (m1, m2) = (self.m1, self.m2);
        let stride = m2 / 2 + 1;
        assert_eq!(w.len(), m1 * m2, "w length mismatch");
        assert_eq!(sqrt_eigs.len(), m1 * stride, "sqrt_eigs length mismatch");
        assert_eq!(f_out.len(), self.dim(), "f_out length mismatch");
        assert_eq!(scratch.embed_dims(), (m1, m2));

        unpack_rfft_2d(w, m1, m2, &mut scratch.buf_spec);
        for (z, &s) in scratch.buf_spec.iter_mut().zip(sqrt_eigs.iter()) {
            *z = z.scale(s);
        }
        col_ifft_unnorm_2d(
            &self.plan_col,
            m1,
            stride,
            &mut scratch.buf_spec,
            &mut scratch.buf_col,
        );
        let scale = self.inv_sqrt_m12;
        for i in 0..self.n1 {
            let row_spec = &scratch.buf_spec[(i * stride)..((i + 1) * stride)];
            let row_out = &mut f_out[(i * self.n2)..((i + 1) * self.n2)];
            self.plan_row
                .irfft_scaled_into(row_spec, scale, row_out, &mut scratch.buf_row_fft);
        }
    }

    /// Accumulating 2D adjoint `grad_w_out += ...` in 1 `rfft2` with zero heap allocations.
    ///
    /// # Panics
    /// Panics on mismatched lengths or scratch dims.
    pub fn adjoint_add_with_sqrt_eigs_into(
        &self,
        grad_f: &[f64],
        sqrt_eigs: &[f64],
        grad_w_out: &mut [f64],
        scratch: &mut CirculantScratch2D,
    ) {
        let (m1, m2) = (self.m1, self.m2);
        let stride = m2 / 2 + 1;
        assert_eq!(grad_f.len(), self.dim(), "grad_f length mismatch");
        assert_eq!(sqrt_eigs.len(), m1 * stride, "sqrt_eigs length mismatch");
        assert_eq!(grad_w_out.len(), m1 * m2, "grad_w_out length mismatch");
        assert_eq!(scratch.embed_dims(), (m1, m2));

        rfft2_zero_padded_scaled(
            &self.plan_col,
            &self.plan_row,
            self.n1,
            self.n2,
            m1,
            stride,
            grad_f,
            self.inv_sqrt_m12,
            &mut scratch.buf_spec,
            &mut scratch.buf_col,
            &mut scratch.buf_row_fft,
        );
        for (z, &s) in scratch.buf_spec.iter_mut().zip(sqrt_eigs.iter()) {
            *z = z.scale(s);
        }
        pack_rfft_2d_add(&scratch.buf_spec, m1, m2, grad_w_out);
    }

    /// Fused accumulating 2D adjoint (`grad_w_out += ...`) and exact `O(M1 M2 log(M1 M2))`
    /// hyperparameter gradient sharing a single forward `rfft2(grad_f)` with zero allocations.
    ///
    /// # Panics
    /// Panics on mismatched lengths or scratch dims.
    #[allow(clippy::cast_precision_loss, clippy::too_many_arguments)]
    #[must_use]
    pub fn adjoint_and_hyperparam_grad_add_with_sqrt_eigs(
        &self,
        w: &[f64],
        grad_f: &[f64],
        alpha: f64,
        rho: f64,
        sqrt_eigs: &[f64],
        grad_w_out: &mut [f64],
        scratch: &mut CirculantScratch2D,
    ) -> HyperparamGrad {
        let (m1, m2) = (self.m1, self.m2);
        let h1 = m1 / 2;
        let h2 = m2 / 2;
        let stride = h2 + 1;
        assert_eq!(w.len(), m1 * m2, "w length mismatch");
        assert_eq!(grad_f.len(), self.dim(), "grad_f length mismatch");
        assert_eq!(sqrt_eigs.len(), m1 * stride, "sqrt_eigs length mismatch");
        assert_eq!(grad_w_out.len(), m1 * m2, "grad_w_out length mismatch");
        assert_eq!(scratch.embed_dims(), (m1, m2));

        // 1. Single rfft2_ortho(pad(grad_f)) into buf_spec.
        rfft2_zero_padded_scaled(
            &self.plan_col,
            &self.plan_row,
            self.n1,
            self.n2,
            m1,
            stride,
            grad_f,
            self.inv_sqrt_m12,
            &mut scratch.buf_spec,
            &mut scratch.buf_col,
            &mut scratch.buf_row_fft,
        );

        // 2. Simultaneously accumulate grad_w_out += sqrt_eigs * pack(G_hat) AND replace
        //    buf_spec in-place with mu[k1, k2] = Re(W_hat * conj(G_hat)) / (2 * sqrt_eigs).
        let spec = &mut scratch.buf_spec;
        let inv_2_sqrt2 = 0.5 * FRAC_1_SQRT_2;

        // 4 purely real corners.
        let c_idx = [0usize, h1 * stride, h2, h1 * stride + h2];
        for (p, &idx) in c_idx.iter().enumerate() {
            let g_re = spec[idx].re;
            let s = sqrt_eigs[idx];
            grad_w_out[p] += g_re * s;
            spec[idx] = Complex64::new(0.5 * w[p] * g_re / s, 0.0);
        }

        // 2 vertical conjugate-paired lines col in {0, h2}, 1 <= i < h1.
        let mut pos = 4usize;
        let n_line = h1 - 1;
        for col in [0usize, h2] {
            let re_start = pos;
            let im_start = pos + n_line;
            for k in 0..n_line {
                let i = k + 1;
                let idx = i * stride + col;
                let g = spec[idx];
                let s = sqrt_eigs[idx];
                let s_rt2 = s * SQRT_2;
                grad_w_out[re_start + k] += g.re * s_rt2;
                grad_w_out[im_start + k] += g.im * s_rt2;
                let mu = (w[re_start + k] * g.re + w[im_start + k] * g.im) * inv_2_sqrt2 / s;
                let mu_c = Complex64::new(mu, 0.0);
                spec[idx] = mu_c;
                spec[(m1 - i) * stride + col] = mu_c;
            }
            pos += 2 * n_line;
        }

        // Interior columns 0 <= i < m1, 1 <= j < h2.
        let n_int = m1 * (h2 - 1);
        let re_start = pos;
        let im_start = pos + n_int;
        let mut flat = 0usize;
        for i in 0..m1 {
            let row = i * stride;
            for j in 1..h2 {
                let idx = row + j;
                let g = spec[idx];
                let s = sqrt_eigs[idx];
                let s_rt2 = s * SQRT_2;
                grad_w_out[re_start + flat] += g.re * s_rt2;
                grad_w_out[im_start + flat] += g.im * s_rt2;
                let mu = (w[re_start + flat] * g.re + w[im_start + flat] * g.im) * inv_2_sqrt2 / s;
                spec[idx] = Complex64::new(mu, 0.0);
                flat += 1;
            }
        }

        // 3. Unnormalized 2D inverse real FFT -> grad_c[i, j] in buf_real.
        col_ifft_unnorm_2d(
            &self.plan_col,
            m1,
            stride,
            &mut scratch.buf_spec,
            &mut scratch.buf_col,
        );
        for i in 0..m1 {
            let row_spec = &scratch.buf_spec[(i * stride)..((i + 1) * stride)];
            let row_real = &mut scratch.buf_real[(i * m2)..((i + 1) * m2)];
            self.plan_row
                .irfft_scaled_into(row_spec, 1.0, row_real, &mut scratch.buf_row_fft);
        }

        // 4. Accumulate exact hyperparameter gradients.
        accumulate_2d_hyperparam_grad(
            &scratch.buf_real,
            m1,
            m2,
            self.hx,
            self.hy,
            self.kernel,
            alpha,
            rho,
        )
    }

    /// Forward 2D spectral whitening map `f = (P1 ⊗ P2) Q_2D diag(sqrt(lambda)) w`
    /// (flattened row-major `n1 * n2`) in 1 `irfft2` with zero heap allocations.
    ///
    /// # Panics
    /// Panics if `w.len() != self.embed_size()`, `f_out.len() != self.dim()`, or
    /// `scratch.embed_dims() != (self.m1(), self.m2())`.
    pub fn forward_into(&self, w: &[f64], f_out: &mut [f64], scratch: &mut CirculantScratch2D) {
        let (m1, m2) = (self.m1, self.m2);
        let stride = m2 / 2 + 1;
        assert_eq!(w.len(), m1 * m2, "w length mismatch");
        assert_eq!(f_out.len(), self.dim(), "f_out length mismatch");
        assert_eq!(
            scratch.embed_dims(),
            (m1, m2),
            "scratch dims mismatch: expected ({m1}, {m2}), got {:?}",
            scratch.embed_dims()
        );

        // 1. Unpack w into 2D half-spectrum and scale by sqrt(lambda).
        unpack_rfft_2d(w, m1, m2, &mut scratch.buf_spec);
        for (z, &s) in scratch
            .buf_spec
            .iter_mut()
            .zip(self.sqrt_eigvals_rfft2.iter())
        {
            *z = z.scale(s);
        }

        // 2. Inverse column FFTs across all half-spectrum columns 0..=m2/2.
        col_ifft_unnorm_2d(
            &self.plan_col,
            m1,
            stride,
            &mut scratch.buf_spec,
            &mut scratch.buf_col,
        );

        // 3. Inverse row RFFTs only for the n1 cropped physical rows, scaled by 1/sqrt(m1*m2).
        let scale = self.inv_sqrt_m12;
        for i in 0..self.n1 {
            let row_spec = &scratch.buf_spec[(i * stride)..((i + 1) * stride)];
            let row_out = &mut f_out[(i * self.n2)..((i + 1) * self.n2)];
            self.plan_row
                .irfft_scaled_into(row_spec, scale, row_out, &mut scratch.buf_row_fft);
        }
    }

    /// Exact adjoint of [`Self::forward_into`]: maps `grad_f` (`n1 * n2`) to `grad_w_out` (`m1 * m2`)
    /// in 1 `rfft2` with zero heap allocations.
    ///
    /// # Panics
    /// Panics if `grad_f.len() != self.dim()`, `grad_w_out.len() != self.embed_size()`, or
    /// `scratch.embed_dims() != (self.m1(), self.m2())`.
    pub fn adjoint_into(
        &self,
        grad_f: &[f64],
        grad_w_out: &mut [f64],
        scratch: &mut CirculantScratch2D,
    ) {
        let (m1, m2) = (self.m1, self.m2);
        let stride = m2 / 2 + 1;
        assert_eq!(grad_f.len(), self.dim(), "grad_f length mismatch");
        assert_eq!(grad_w_out.len(), m1 * m2, "grad_w_out length mismatch");
        assert_eq!(
            scratch.embed_dims(),
            (m1, m2),
            "scratch dims mismatch: expected ({m1}, {m2}), got {:?}",
            scratch.embed_dims()
        );

        // 1. rfft2_ortho of zero-padded grad_f into buf_spec.
        rfft2_zero_padded_scaled(
            &self.plan_col,
            &self.plan_row,
            self.n1,
            self.n2,
            m1,
            stride,
            grad_f,
            self.inv_sqrt_m12,
            &mut scratch.buf_spec,
            &mut scratch.buf_col,
            &mut scratch.buf_row_fft,
        );

        // 2. Multiply by sqrt(lambda) and pack into real orthogonal coordinates.
        for (z, &s) in scratch
            .buf_spec
            .iter_mut()
            .zip(self.sqrt_eigvals_rfft2.iter())
        {
            *z = z.scale(s);
        }
        pack_rfft_2d(&scratch.buf_spec, m1, m2, grad_w_out);
    }

    /// Exact 2D prior covariance matrix-vector product `out = K v` (`n1 * n2`)
    /// in 1 `rfft2` + 1 `irfft2` with zero heap allocations.
    ///
    /// # Panics
    /// Panics if `v.len() != self.dim()`, `out.len() != self.dim()`, or
    /// `scratch.embed_dims() != (self.m1(), self.m2())`.
    pub fn cov_matvec_into(&self, v: &[f64], out: &mut [f64], scratch: &mut CirculantScratch2D) {
        let (m1, m2) = (self.m1, self.m2);
        let stride = m2 / 2 + 1;
        assert_eq!(v.len(), self.dim(), "v length mismatch");
        assert_eq!(out.len(), self.dim(), "out length mismatch");
        assert_eq!(
            scratch.embed_dims(),
            (m1, m2),
            "scratch dims mismatch: expected ({m1}, {m2}), got {:?}",
            scratch.embed_dims()
        );

        rfft2_zero_padded_scaled(
            &self.plan_col,
            &self.plan_row,
            self.n1,
            self.n2,
            m1,
            stride,
            v,
            1.0,
            &mut scratch.buf_spec,
            &mut scratch.buf_col,
            &mut scratch.buf_row_fft,
        );

        for (z, &lam) in scratch.buf_spec.iter_mut().zip(self.eigvals_rfft2.iter()) {
            *z = z.scale(lam);
        }

        col_ifft_unnorm_2d(
            &self.plan_col,
            m1,
            stride,
            &mut scratch.buf_spec,
            &mut scratch.buf_col,
        );

        let scale = self.inv_m12;
        for i in 0..self.n1 {
            let row_spec = &scratch.buf_spec[(i * stride)..((i + 1) * stride)];
            let row_out = &mut out[(i * self.n2)..((i + 1) * self.n2)];
            self.plan_row
                .irfft_scaled_into(row_spec, scale, row_out, &mut scratch.buf_row_fft);
        }
    }

    /// Exact `O(M1 M2 log(M1 M2))` reverse-mode gradient `(d_alpha, d_rho, d_nugget)` of a
    /// scalar loss `L(f(w; alpha, rho, nugget))` with zero heap allocations.
    ///
    /// # Panics
    /// Panics if `w.len() != self.embed_size()`, `grad_f.len() != self.dim()`, or
    /// `scratch.embed_dims() != (self.m1(), self.m2())`.
    #[allow(clippy::cast_precision_loss)]
    #[must_use]
    pub fn hyperparam_grad(
        &self,
        w: &[f64],
        grad_f: &[f64],
        scratch: &mut CirculantScratch2D,
    ) -> HyperparamGrad {
        let (m1, m2) = (self.m1, self.m2);
        let h1 = m1 / 2;
        let h2 = m2 / 2;
        let stride = h2 + 1;
        assert_eq!(w.len(), m1 * m2, "w length mismatch");
        assert_eq!(grad_f.len(), self.dim(), "grad_f length mismatch");
        assert_eq!(
            scratch.embed_dims(),
            (m1, m2),
            "scratch dims mismatch: expected ({m1}, {m2}), got {:?}",
            scratch.embed_dims()
        );

        // 1. G_hat = rfft2_ortho(pad(grad_f)) into buf_spec.
        rfft2_zero_padded_scaled(
            &self.plan_col,
            &self.plan_row,
            self.n1,
            self.n2,
            m1,
            stride,
            grad_f,
            self.inv_sqrt_m12,
            &mut scratch.buf_spec,
            &mut scratch.buf_col,
            &mut scratch.buf_row_fft,
        );

        // 2. Replace buf_spec in-place with real mu[k1, k2] = Re(W_hat * conj(G_hat)) / (2 * sqrt(lambda)).
        let spec = &mut scratch.buf_spec;
        let sqrt_lam = &self.sqrt_eigvals_rfft2;
        let inv_2_sqrt2 = 0.5 * FRAC_1_SQRT_2;

        // 4 purely real corners.
        let c_idx = [0usize, h1 * stride, h2, h1 * stride + h2];
        for (p, &idx) in c_idx.iter().enumerate() {
            spec[idx] = Complex64::new(0.5 * w[p] * spec[idx].re / sqrt_lam[idx], 0.0);
        }

        // 2 vertical conjugate-paired lines col in {0, h2}, 1 <= i < h1.
        let mut pos = 4usize;
        let n_line = h1 - 1;
        for col in [0usize, h2] {
            let re_start = pos;
            let im_start = pos + n_line;
            for k in 0..n_line {
                let i = k + 1;
                let idx = i * stride + col;
                let g = spec[idx];
                let mu =
                    (w[re_start + k] * g.re + w[im_start + k] * g.im) * inv_2_sqrt2 / sqrt_lam[idx];
                let mu_c = Complex64::new(mu, 0.0);
                spec[idx] = mu_c;
                spec[(m1 - i) * stride + col] = mu_c;
            }
            pos += 2 * n_line;
        }

        // Interior columns 0 <= i < m1, 1 <= j < h2.
        let n_int = m1 * (h2 - 1);
        let re_start = pos;
        let im_start = pos + n_int;
        let mut flat = 0usize;
        for i in 0..m1 {
            let row = i * stride;
            for j in 1..h2 {
                let idx = row + j;
                let g = spec[idx];
                let mu = (w[re_start + flat] * g.re + w[im_start + flat] * g.im) * inv_2_sqrt2
                    / sqrt_lam[idx];
                spec[idx] = Complex64::new(mu, 0.0);
                flat += 1;
            }
        }

        // 3. Unnormalized 2D inverse real FFT -> grad_c[i, j] in buf_real.
        col_ifft_unnorm_2d(
            &self.plan_col,
            m1,
            stride,
            &mut scratch.buf_spec,
            &mut scratch.buf_col,
        );
        for i in 0..m1 {
            let row_spec = &scratch.buf_spec[(i * stride)..((i + 1) * stride)];
            let row_real = &mut scratch.buf_real[(i * m2)..((i + 1) * m2)];
            self.plan_row
                .irfft_scaled_into(row_spec, 1.0, row_real, &mut scratch.buf_row_fft);
        }

        // 4. Accumulate exact gradients using quadrant lag symmetry while summing all
        //    distinct reflected grad_c entries (grad_c is centrally symmetric, not necessarily
        //    4-way reflection symmetric for arbitrary w).
        accumulate_2d_hyperparam_grad(
            &scratch.buf_real,
            m1,
            m2,
            self.hx,
            self.hy,
            self.kernel,
            self.alpha,
            self.rho,
        )
    }

    /// Recompute 2D BCCB eigenvalues and square roots in-place for new `(alpha, rho, nugget)`
    /// at the fixed embedding grid `(m1, m2)`, with zero heap allocations.
    ///
    /// Strong exception safety: if any eigenvalue is `<= self.min_eig_tol()`, returns
    /// [`CirculantError::EmbeddingNotPsd`] without mutating `self`.
    ///
    /// # Errors
    /// - [`CirculantError::InvalidParameter`] if `alpha`, `rho`, or `nugget` is invalid.
    /// - [`CirculantError::EmbeddingNotPsd`] if any new eigenvalue is `<= self.min_eig_tol()`.
    ///
    /// # Panics
    /// Panics if `scratch.embed_dims() != (self.m1(), self.m2())`.
    pub fn update_hyperparams(
        &mut self,
        alpha: f64,
        rho: f64,
        nugget: f64,
        scratch: &mut CirculantScratch2D,
    ) -> Result<(), CirculantError> {
        validate_hyperparams(self.kernel, alpha, rho, nugget)?;
        let (m1, m2) = (self.m1, self.m2);
        assert_eq!(
            scratch.embed_dims(),
            (m1, m2),
            "scratch dims mismatch: expected ({m1}, {m2}), got {:?}",
            scratch.embed_dims()
        );

        let min_eig = compute_first_block_and_eigs_2d(
            &self.plan_col,
            &self.plan_row,
            self.hx,
            self.hy,
            self.kernel,
            alpha,
            rho,
            nugget,
            scratch,
        );
        if !min_eig.is_finite() || min_eig <= self.min_eig_tol {
            return Err(CirculantError::EmbeddingNotPsd {
                embed_size: m1 * m2,
                min_eig,
            });
        }

        let spec_len = m1 * (m2 / 2 + 1);
        for k in 0..spec_len {
            let lam = scratch.buf_spec[k].re;
            self.eigvals_rfft2[k] = lam;
            self.sqrt_eigvals_rfft2[k] = lam.sqrt();
        }
        pack_eigvals_2d(&self.eigvals_rfft2, m1, m2, &mut self.eigvals_packed);
        self.alpha = alpha;
        self.rho = rho;
        self.nugget = nugget;
        Ok(())
    }

    /// Write the exact diagonal 2D FAHMC mass matrix `m_w(k) = 1.0 + h_bar * lambda(k)`
    /// into `out` (`m1 * m2`) with zero heap allocations.
    ///
    /// # Errors
    /// - [`CirculantError::PeriodicOnly`] whenever [`Self::is_periodic`] is `false`
    ///   (i.e. constructed with `config.periodic == false`, including non-periodic `2x2`
    ///   and any padded `m1 > n1 || m2 > n2` embedding).
    /// - [`CirculantError::InvalidParameter`] if `h_bar` is negative or non-finite.
    /// - [`CirculantError::DimensionMismatch`] if `out.len() != self.embed_size()`.
    pub fn fahmc_kspace_mass_diag(
        &self,
        h_bar: f64,
        out: &mut [f64],
    ) -> Result<(), CirculantError> {
        if !self.is_periodic() {
            return Err(CirculantError::PeriodicOnly);
        }
        self.fahmc_kspace_mass_diag_unchecked(h_bar, out)
    }

    /// Unchecked variant of [`Self::fahmc_kspace_mass_diag`] that allows padded embeddings.
    ///
    /// # Errors
    /// - [`CirculantError::InvalidParameter`] if `h_bar` is negative or non-finite.
    /// - [`CirculantError::DimensionMismatch`] if `out.len() != self.embed_size()`.
    pub fn fahmc_kspace_mass_diag_unchecked(
        &self,
        h_bar: f64,
        out: &mut [f64],
    ) -> Result<(), CirculantError> {
        validate_hbar_and_len(h_bar, self.embed_size(), out.len())?;
        for (dst, &lam) in out.iter_mut().zip(self.eigvals_packed.iter()) {
            *dst = 1.0 + h_bar * lam;
        }
        Ok(())
    }

    /// Write the exact diagonal 2D inverse FAHMC mass matrix
    /// `m_w(k)^{-1} = 1.0 / (1.0 + h_bar * lambda(k))` into `out`.
    ///
    /// # Errors
    /// - [`CirculantError::PeriodicOnly`] whenever [`Self::is_periodic`] is `false`
    ///   (including non-periodic `2x2` and any padded `m1 > n1 || m2 > n2` embedding).
    /// - [`CirculantError::InvalidParameter`] if `h_bar` is negative or non-finite.
    /// - [`CirculantError::DimensionMismatch`] if `out.len() != self.embed_size()`.
    pub fn fahmc_kspace_inv_mass_diag(
        &self,
        h_bar: f64,
        out: &mut [f64],
    ) -> Result<(), CirculantError> {
        if !self.is_periodic() {
            return Err(CirculantError::PeriodicOnly);
        }
        self.fahmc_kspace_inv_mass_diag_unchecked(h_bar, out)
    }

    /// Unchecked variant of [`Self::fahmc_kspace_inv_mass_diag`] that allows padded embeddings.
    ///
    /// # Errors
    /// - [`CirculantError::InvalidParameter`] if `h_bar` is negative or non-finite.
    /// - [`CirculantError::DimensionMismatch`] if `out.len() != self.embed_size()`.
    pub fn fahmc_kspace_inv_mass_diag_unchecked(
        &self,
        h_bar: f64,
        out: &mut [f64],
    ) -> Result<(), CirculantError> {
        validate_hbar_and_len(h_bar, self.embed_size(), out.len())?;
        for (dst, &lam) in out.iter_mut().zip(self.eigvals_packed.iter()) {
            *dst = 1.0 / (1.0 + h_bar * lam);
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_2d_setup_and_init_dims(
    n1: usize,
    n2: usize,
    hx: f64,
    hy: f64,
    kernel: StationaryKernel,
    alpha: f64,
    rho: f64,
    nugget: f64,
    config: CirculantConfig,
) -> Result<(usize, usize), CirculantError> {
    config.validate()?;
    if matches!(kernel, StationaryKernel::Periodic { .. }) {
        return Err(CirculantError::UnsupportedKernelFor2D);
    }
    validate_hyperparams(kernel, alpha, rho, nugget)?;
    if n1 < 2 || n2 < 2 {
        return Err(CirculantError::NonUniformGrid {
            detail: format!("expected 2D grid dimensions >= 2 along each axis, got ({n1}, {n2})"),
        });
    }
    if !hx.is_finite() || hx <= 0.0 {
        return Err(CirculantError::InvalidParameter {
            name: "hx",
            detail: format!("x spacing must be finite and > 0, got {hx}"),
        });
    }
    if !hy.is_finite() || hy <= 0.0 {
        return Err(CirculantError::InvalidParameter {
            name: "hy",
            detail: format!("y spacing must be finite and > 0, got {hy}"),
        });
    }

    if config.periodic {
        if !n1.is_power_of_two() {
            return Err(CirculantError::PeriodicRequiresPowerOfTwo { dim: n1 });
        }
        if !n2.is_power_of_two() {
            return Err(CirculantError::PeriodicRequiresPowerOfTwo { dim: n2 });
        }
        if n1 > config.max_embed_dim || n2 > config.max_embed_dim {
            return Err(CirculantError::InvalidParameter {
                name: "max_embed_dim",
                detail: format!(
                    "max_embed_dim ({}) is smaller than periodic 2D embedding size ({n1}, {n2})",
                    config.max_embed_dim
                ),
            });
        }
        checked_2d_sizes(n1, n2)?;
        Ok((n1, n2))
    } else {
        let min_m1 = checked_toeplitz_min_embed(n1)?;
        let min_m2 = checked_toeplitz_min_embed(n2)?;
        if min_m1 > config.max_embed_dim || min_m2 > config.max_embed_dim {
            return Err(CirculantError::InvalidParameter {
                name: "max_embed_dim",
                detail: format!(
                    "max_embed_dim ({}) is smaller than minimum 2D Toeplitz embedding size ({min_m1}, {min_m2}) for ({n1}, {n2})",
                    config.max_embed_dim
                ),
            });
        }
        checked_2d_sizes(min_m1, min_m2)?;
        Ok((min_m1, min_m2))
    }
}

#[allow(clippy::too_many_arguments, clippy::cast_precision_loss)]
fn accumulate_2d_hyperparam_grad(
    grad_c: &[f64],
    m1: usize,
    m2: usize,
    hx: f64,
    hy: f64,
    kernel: StationaryKernel,
    alpha: f64,
    rho: f64,
) -> HyperparamGrad {
    let h1 = m1 / 2;
    let h2 = m2 / 2;
    let d_nugget = grad_c[0];
    let mut d_alpha = 0.0;
    let mut d_rho = 0.0;

    for i in 0..=h1 {
        let dx = (i as f64) * hx;
        let dx2 = dx * dx;
        let i_has_mirror = i != 0 && i != h1;
        let row_pos = i * m2;
        let row_mirror = if i_has_mirror { (m1 - i) * m2 } else { 0 };
        for j in 0..=h2 {
            let dy = (j as f64) * hy;
            let r = (dx2 + dy * dy).sqrt();
            let ke = kernel.eval_with_derivs(r, alpha, rho);
            let j_has_mirror = j != 0 && j != h2;
            let g_sum = match (i_has_mirror, j_has_mirror) {
                (false, false) => grad_c[row_pos + j],
                (false, true) => grad_c[row_pos + j] + grad_c[row_pos + (m2 - j)],
                (true, false) => grad_c[row_pos + j] + grad_c[row_mirror + j],
                (true, true) => {
                    grad_c[row_pos + j]
                        + grad_c[row_pos + (m2 - j)]
                        + grad_c[row_mirror + j]
                        + grad_c[row_mirror + (m2 - j)]
                }
            };
            d_alpha += g_sum * ke.d_alpha;
            d_rho += g_sum * ke.d_rho;
        }
    }

    HyperparamGrad {
        d_alpha,
        d_rho,
        d_nugget,
    }
}

fn col_fft_unnorm_2d(
    plan_col: &Radix2Plan,
    m1: usize,
    stride: usize,
    buf_spec: &mut [Complex64],
    buf_col: &mut [Complex64],
    scale: f64,
) {
    let apply_scale = (scale - 1.0).abs() > 0.0;
    for j in 0..stride {
        for i in 0..m1 {
            buf_col[i] = buf_spec[i * stride + j];
        }
        plan_col.fft_in_place(buf_col);
        if apply_scale {
            for i in 0..m1 {
                buf_spec[i * stride + j] = buf_col[i].scale(scale);
            }
        } else {
            for i in 0..m1 {
                buf_spec[i * stride + j] = buf_col[i];
            }
        }
    }
}

fn col_ifft_unnorm_2d(
    plan_col: &Radix2Plan,
    m1: usize,
    stride: usize,
    buf_spec: &mut [Complex64],
    buf_col: &mut [Complex64],
) {
    for j in 0..stride {
        for i in 0..m1 {
            buf_col[i] = buf_spec[i * stride + j];
        }
        plan_col.ifft_unnorm_in_place(buf_col);
        for i in 0..m1 {
            buf_spec[i * stride + j] = buf_col[i];
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn rfft2_zero_padded_scaled(
    plan_col: &Radix2Plan,
    plan_row: &RealFftPlan,
    n1: usize,
    n2: usize,
    m1: usize,
    stride: usize,
    input: &[f64],
    scale: f64,
    buf_spec: &mut [Complex64],
    buf_col: &mut [Complex64],
    buf_row_fft: &mut [Complex64],
) {
    for i in 0..n1 {
        let row_in = &input[(i * n2)..((i + 1) * n2)];
        let row_spec = &mut buf_spec[(i * stride)..((i + 1) * stride)];
        plan_row.rfft_zero_padded_into(row_in, row_spec, buf_row_fft);
    }
    for slot in &mut buf_spec[(n1 * stride)..(m1 * stride)] {
        *slot = Complex64::ZERO;
    }
    col_fft_unnorm_2d(plan_col, m1, stride, buf_spec, buf_col, scale);
}

#[allow(clippy::too_many_arguments, clippy::cast_precision_loss)]
fn compute_first_block_and_eigs_2d(
    plan_col: &Radix2Plan,
    plan_row: &RealFftPlan,
    hx: f64,
    hy: f64,
    kernel: StationaryKernel,
    alpha: f64,
    rho: f64,
    nugget: f64,
    scratch: &mut CirculantScratch2D,
) -> f64 {
    let m1 = plan_col.len();
    let m2 = plan_row.len();
    let h1 = m1 / 2;
    let h2 = m2 / 2;
    let stride = h2 + 1;

    // Populate first BCCB block row-by-row using even symmetry in both axes,
    // running row rfft on unique rows 0..=h1 and mirroring rows (m1 - i) directly in frequency space.
    for i in 0..=h1 {
        let dx = (i as f64) * hx;
        let dx2 = dx * dx;
        let row_real = &mut scratch.buf_real[..m2];
        row_real[0] = kernel.eval(dx, alpha, rho) + if i == 0 { nugget } else { 0.0 };
        row_real[h2] = kernel.eval((dx2 + ((h2 as f64) * hy).powi(2)).sqrt(), alpha, rho);
        for j in 1..h2 {
            let dy = (j as f64) * hy;
            let val = kernel.eval((dx2 + dy * dy).sqrt(), alpha, rho);
            row_real[j] = val;
            row_real[m2 - j] = val;
        }
        let row_spec = &mut scratch.buf_spec[(i * stride)..((i + 1) * stride)];
        plan_row.rfft_into(row_real, row_spec, &mut scratch.buf_row_fft);
    }
    for i in 1..h1 {
        let src_start = i * stride;
        let dst_start = (m1 - i) * stride;
        for j in 0..stride {
            scratch.buf_spec[dst_start + j] = scratch.buf_spec[src_start + j];
        }
    }

    col_fft_unnorm_2d(
        plan_col,
        m1,
        stride,
        &mut scratch.buf_spec,
        &mut scratch.buf_col,
        1.0,
    );

    let mut min_eig = f64::INFINITY;
    for z in &scratch.buf_spec {
        let lam = z.re;
        if !lam.is_finite() {
            return f64::NAN;
        }
        if lam < min_eig {
            min_eig = lam;
        }
    }
    min_eig
}

// ---------------------------------------------------------------------------
// Comprehensive Unit Tests & Formal Negative Controls
// ---------------------------------------------------------------------------

#[cfg(test)]
#[allow(clippy::cast_precision_loss, clippy::similar_names)]
mod tests {
    use super::*;
    use crate::rng::{PhaseDomain, Substream};
    use crate::simd::dot as simd_dot;

    fn uniform_coords(n: usize, start: f64, spacing: f64) -> Vec<f64> {
        (0..n).map(|i| start + (i as f64) * spacing).collect()
    }

    fn dense_cov_1d(
        coords: &[f64],
        kernel: StationaryKernel,
        alpha: f64,
        rho: f64,
        nugget: f64,
        periodic: bool,
    ) -> Vec<f64> {
        let d = coords.len();
        let h = coords[1] - coords[0];
        let mut cov = vec![0.0; d * d];
        for i in 0..d {
            for j in 0..d {
                let lag = if periodic {
                    let diff = i.abs_diff(j);
                    diff.min(d - diff) as f64 * h
                } else {
                    (coords[i] - coords[j]).abs()
                };
                let mut val = kernel.eval(lag, alpha, rho);
                if i == j {
                    val += nugget;
                }
                cov[i * d + j] = val;
            }
        }
        cov
    }

    fn dense_cov_2d(
        x_coords: &[f64],
        y_coords: &[f64],
        kernel: StationaryKernel,
        alpha: f64,
        rho: f64,
        nugget: f64,
        periodic: bool,
    ) -> Vec<f64> {
        let n1 = x_coords.len();
        let n2 = y_coords.len();
        let hx = x_coords[1] - x_coords[0];
        let hy = y_coords[1] - y_coords[0];
        let d = n1 * n2;
        let mut cov = vec![0.0; d * d];
        for i1 in 0..n1 {
            for j1 in 0..n2 {
                let r1 = i1 * n2 + j1;
                for i2 in 0..n1 {
                    let dx = if periodic {
                        let diff = i1.abs_diff(i2);
                        diff.min(n1 - diff) as f64 * hx
                    } else {
                        (x_coords[i1] - x_coords[i2]).abs()
                    };
                    for j2 in 0..n2 {
                        let dy = if periodic {
                            let diff = j1.abs_diff(j2);
                            diff.min(n2 - diff) as f64 * hy
                        } else {
                            (y_coords[j1] - y_coords[j2]).abs()
                        };
                        let r2 = i2 * n2 + j2;
                        let mut val = kernel.eval((dx * dx + dy * dy).sqrt(), alpha, rho);
                        if r1 == r2 {
                            val += nugget;
                        }
                        cov[r1 * d + r2] = val;
                    }
                }
            }
        }
        cov
    }

    #[test]
    fn radix2_and_real_fft_handle_size_one_and_roundtrip() {
        // Trivial size 1
        let p1 = Radix2Plan::new(1).expect("n=1");
        let mut b1 = [Complex64::new(3.5, -1.25)];
        p1.fft_ortho_in_place(&mut b1);
        assert!((b1[0].re - 3.5).abs() < 1e-15 && (b1[0].im + 1.25).abs() < 1e-15);
        p1.ifft_ortho_in_place(&mut b1);
        assert!((b1[0].re - 3.5).abs() < 1e-15 && (b1[0].im + 1.25).abs() < 1e-15);

        let rp1 = RealFftPlan::new(1).expect("m=1");
        let mut spec1 = [Complex64::ZERO; 1];
        let mut work1 = [Complex64::ZERO; 1];
        let mut out1 = [0.0; 1];
        rp1.rfft_ortho_zero_padded_into(&[2.75], &mut spec1, &mut work1);
        rp1.irfft_ortho_into(&spec1, &mut out1, &mut work1);
        assert!((out1[0] - 2.75).abs() < 1e-15);

        // Compare RealFftPlan against direct complex Radix2Plan for M in [2, 4, 8, 16, 64]
        let mut rng = Substream::new(11, PhaseDomain::Pilot, 1, 0);
        for &m in &[2usize, 4, 8, 16, 64] {
            let x: Vec<f64> = (0..m).map(|_| rng.normal_f64()).collect();
            let cplan = Radix2Plan::new(m).expect("cplan");
            let rplan = RealFftPlan::new(m).expect("rplan");

            let mut cbuf: Vec<Complex64> = x.iter().map(|&v| Complex64::new(v, 0.0)).collect();
            cplan.fft_in_place(&mut cbuf);

            let mut rspec = vec![Complex64::ZERO; m / 2 + 1];
            let mut work = vec![Complex64::ZERO; rplan.work_len()];
            rplan.rfft_into(&x, &mut rspec, &mut work);

            for k in 0..=(m / 2) {
                assert!(
                    (rspec[k].re - cbuf[k].re).abs() < 1e-13
                        && (rspec[k].im - cbuf[k].im).abs() < 1e-13,
                    "m={m} bin={k}: rfft={:?} vs fft={:?}",
                    rspec[k],
                    cbuf[k]
                );
            }

            let mut recon = vec![0.0; m];
            rplan.irfft_into(&rspec, &mut recon, &mut work);
            for i in 0..m {
                assert!(
                    (recon[i] - x[i]).abs() < 1e-13,
                    "m={m} idx={i}: recon={} vs x={}",
                    recon[i],
                    x[i]
                );
            }
        }
    }

    #[test]
    fn orthogonal_real_fourier_packing_1d_and_2d() {
        // 1D: Q^T Q = I_M to < 1e-13 for M = 8, 16, 64
        for &m in &[8usize, 16, 64] {
            let plan = RealFftPlan::new(m).expect("plan");
            let mut spec = vec![Complex64::ZERO; m / 2 + 1];
            let mut work = vec![Complex64::ZERO; plan.work_len()];
            // Materialize Q where column j is Q e_j = irfft_ortho(unpack(e_j)).
            let mut q = vec![0.0; m * m];
            let mut ej = vec![0.0; m];
            let mut col = vec![0.0; m];
            for j in 0..m {
                ej[j] = 1.0;
                plan.apply_real_fourier_synthesis(&ej, &mut col, &mut spec, &mut work);
                for i in 0..m {
                    q[i * m + j] = col[i];
                }
                ej[j] = 0.0;
            }
            let mut max_err = 0.0_f64;
            for a in 0..m {
                for b in 0..m {
                    let mut ip = 0.0;
                    for i in 0..m {
                        ip += q[i * m + a] * q[i * m + b];
                    }
                    let want = if a == b { 1.0 } else { 0.0 };
                    max_err = max_err.max((ip - want).abs());
                }
            }
            assert!(
                max_err < 1e-13,
                "1D Q^T Q orthogonality error {max_err:.3e} >= 1e-13 for M={m}"
            );

            // Also verify analysis is exact transpose / inverse of synthesis.
            let mut rng = Substream::new(
                22,
                PhaseDomain::Pilot,
                u32::try_from(m).expect("small m"),
                0,
            );
            let w: Vec<f64> = (0..m).map(|_| rng.normal_f64()).collect();
            let mut x = vec![0.0; m];
            let mut w_back = vec![0.0; m];
            plan.apply_real_fourier_synthesis(&w, &mut x, &mut spec, &mut work);
            plan.apply_real_fourier_analysis(&x, &mut w_back, &mut spec, &mut work);
            let norm_w = simd_dot(&w, &w).sqrt();
            let norm_x = simd_dot(&x, &x).sqrt();
            assert!((norm_w - norm_x).abs() < 1e-13 * norm_w);
            for k in 0..m {
                assert!((w_back[k] - w[k]).abs() < 1e-13);
            }
        }

        // 2D: Q_2D^T Q_2D = I_{M1*M2} to < 1e-13 for 8x8 and 16x8
        for &(m1, m2) in &[(8usize, 8usize), (16, 8)] {
            let plan_col = Radix2Plan::new(m1).expect("col");
            let plan_row = RealFftPlan::new(m2).expect("row");
            let stride = m2 / 2 + 1;
            let n = m1 * m2;
            let inv_sqrt = 1.0 / (n as f64).sqrt();
            let mut spec = vec![Complex64::ZERO; m1 * stride];
            let mut buf_col = vec![Complex64::ZERO; m1];
            let mut buf_row = vec![Complex64::ZERO; plan_row.work_len()];

            let mut q = vec![0.0; n * n];
            let mut ej = vec![0.0; n];
            let mut col_out = vec![0.0; n];
            for j in 0..n {
                ej[j] = 1.0;
                unpack_rfft_2d(&ej, m1, m2, &mut spec);
                col_ifft_unnorm_2d(&plan_col, m1, stride, &mut spec, &mut buf_col);
                for i in 0..m1 {
                    let row_spec = &spec[(i * stride)..((i + 1) * stride)];
                    let row_dst = &mut col_out[(i * m2)..((i + 1) * m2)];
                    plan_row.irfft_scaled_into(row_spec, inv_sqrt, row_dst, &mut buf_row);
                }
                for i in 0..n {
                    q[i * n + j] = col_out[i];
                }
                ej[j] = 0.0;
            }
            let mut max_err = 0.0_f64;
            for a in 0..n {
                for b in 0..n {
                    let mut ip = 0.0;
                    for i in 0..n {
                        ip += q[i * n + a] * q[i * n + b];
                    }
                    let want = if a == b { 1.0 } else { 0.0 };
                    max_err = max_err.max((ip - want).abs());
                }
            }
            assert!(
                max_err < 1e-13,
                "2D Q^T Q orthogonality error {max_err:.3e} >= 1e-13 for {m1}x{m2}"
            );
        }
    }

    #[test]
    fn covariance_parity_and_adjoint_1d_all_kernels() {
        let kernels = [
            StationaryKernel::Rbf,
            StationaryKernel::Matern32,
            StationaryKernel::Matern52,
            StationaryKernel::OrnsteinUhlenbeck,
            StationaryKernel::Periodic { period: 3.2 },
        ];
        let mut rng = Substream::new(33, PhaseDomain::Pilot, 1, 0);

        for &dim in &[17usize, 32, 65] {
            let spacing = 0.1;
            let coords = uniform_coords(dim, -0.5, spacing);
            for &kernel in &kernels {
                let alpha = 1.35;
                let rho = 0.65;
                let nugget = 1e-3;
                let cfg = if matches!(kernel, StationaryKernel::Periodic { .. }) && dim == 32 {
                    // Exact periodic lattice with period = 32 * 0.1 = 3.2
                    CirculantConfig::periodic()
                } else {
                    CirculantConfig::non_periodic()
                };
                let emb = CirculantEmbedding1D::from_grid(&coords, kernel, alpha, rho, nugget, cfg)
                    .expect("1D embedding");
                let mut scratch = emb.make_scratch();
                let k_dense = dense_cov_1d(&coords, kernel, alpha, rho, nugget, cfg.periodic);

                // 1. Exact covariance parity via Gram J J^T (probing every basis vector of w).
                let embed_size = emb.embed_size();
                let mut jac = vec![0.0; dim * embed_size];
                let mut e_k = vec![0.0; embed_size];
                let mut f_col = vec![0.0; dim];
                for k in 0..embed_size {
                    e_k[k] = 1.0;
                    emb.forward_into(&e_k, &mut f_col, &mut scratch);
                    for i in 0..dim {
                        jac[i * embed_size + k] = f_col[i];
                    }
                    e_k[k] = 0.0;
                }
                let mut max_gram_err = 0.0_f64;
                for i in 0..dim {
                    for j in 0..dim {
                        let gram_ij = simd_dot(
                            &jac[(i * embed_size)..((i + 1) * embed_size)],
                            &jac[(j * embed_size)..((j + 1) * embed_size)],
                        );
                        max_gram_err = max_gram_err.max((gram_ij - k_dense[i * dim + j]).abs());
                    }
                }
                assert!(
                    max_gram_err < 1e-12,
                    "1D J J^T covariance mismatch {max_gram_err:.3e} for d={dim}, kernel={kernel:?}"
                );

                // 2. Exact cov_matvec_into parity against dense K v.
                let vec_v: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
                let mut kv_fft = vec![0.0; dim];
                emb.cov_matvec_into(&vec_v, &mut kv_fft, &mut scratch);
                let mut max_mv_err = 0.0_f64;
                for i in 0..dim {
                    let kv_dense = simd_dot(&k_dense[(i * dim)..((i + 1) * dim)], &vec_v);
                    max_mv_err = max_mv_err.max((kv_fft[i] - kv_dense).abs());
                }
                assert!(
                    max_mv_err < 1e-12,
                    "1D cov_matvec mismatch {max_mv_err:.3e} for d={dim}, kernel={kernel:?}"
                );

                // 3. Exact adjoint inner-product identity <f(w), g> == <w, adj(g)>.
                let vec_w: Vec<f64> = (0..embed_size).map(|_| rng.normal_f64()).collect();
                let vec_g: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
                let mut f_w = vec![0.0; dim];
                let mut adj_g = vec![0.0; embed_size];
                emb.forward_into(&vec_w, &mut f_w, &mut scratch);
                emb.adjoint_into(&vec_g, &mut adj_g, &mut scratch);
                let lhs = simd_dot(&f_w, &vec_g);
                let rhs = simd_dot(&vec_w, &adj_g);
                assert!(
                    (lhs - rhs).abs() < 1e-12,
                    "1D adjoint mismatch |{lhs} - {rhs}| for d={dim}, kernel={kernel:?}"
                );
            }
        }
    }

    #[test]
    fn covariance_parity_and_adjoint_2d_all_kernels() {
        let kernels = [
            StationaryKernel::Rbf,
            StationaryKernel::Matern32,
            StationaryKernel::Matern52,
            StationaryKernel::OrnsteinUhlenbeck,
        ];
        let mut rng = Substream::new(44, PhaseDomain::Pilot, 2, 0);

        for &(n1, n2, periodic) in &[(8usize, 8usize, false), (8, 8, true), (9, 7, false)] {
            let xs = uniform_coords(n1, 0.0, 0.25);
            let ys = uniform_coords(n2, -1.0, 0.35);
            let dim = n1 * n2;
            let cfg = if periodic {
                CirculantConfig::periodic()
            } else {
                CirculantConfig::non_periodic()
            };

            for &kernel in &kernels {
                let alpha = 1.2;
                let rho = if periodic { 0.3 } else { 0.7 };
                let nugget = 2e-3;
                let emb =
                    CirculantEmbedding2D::from_grid(&xs, &ys, kernel, alpha, rho, nugget, cfg)
                        .expect("2D embedding");
                let mut scratch = emb.make_scratch();
                let k_dense = dense_cov_2d(&xs, &ys, kernel, alpha, rho, nugget, periodic);

                // 1. Exact J J^T == K_dense
                let embed_size = emb.embed_size();
                let mut jac = vec![0.0; dim * embed_size];
                let mut e_k = vec![0.0; embed_size];
                let mut f_col = vec![0.0; dim];
                for k in 0..embed_size {
                    e_k[k] = 1.0;
                    emb.forward_into(&e_k, &mut f_col, &mut scratch);
                    for i in 0..dim {
                        jac[i * embed_size + k] = f_col[i];
                    }
                    e_k[k] = 0.0;
                }
                let mut max_gram_err = 0.0_f64;
                for i in 0..dim {
                    for j in 0..dim {
                        let gram_ij = simd_dot(
                            &jac[(i * embed_size)..((i + 1) * embed_size)],
                            &jac[(j * embed_size)..((j + 1) * embed_size)],
                        );
                        max_gram_err = max_gram_err.max((gram_ij - k_dense[i * dim + j]).abs());
                    }
                }
                assert!(
                    max_gram_err < 1e-12,
                    "2D J J^T mismatch {max_gram_err:.3e} for ({n1}x{n2}, periodic={periodic}, {kernel:?})"
                );

                // 2. Exact cov_matvec_into
                let vec_v: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
                let mut kv_fft = vec![0.0; dim];
                emb.cov_matvec_into(&vec_v, &mut kv_fft, &mut scratch);
                let mut max_mv_err = 0.0_f64;
                for i in 0..dim {
                    let kv_dense = simd_dot(&k_dense[(i * dim)..((i + 1) * dim)], &vec_v);
                    max_mv_err = max_mv_err.max((kv_fft[i] - kv_dense).abs());
                }
                assert!(
                    max_mv_err < 1e-12,
                    "2D cov_matvec mismatch {max_mv_err:.3e} for ({n1}x{n2}, periodic={periodic}, {kernel:?})"
                );

                // 3. Exact adjoint identity
                let vec_w: Vec<f64> = (0..embed_size).map(|_| rng.normal_f64()).collect();
                let vec_g: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
                let mut f_w = vec![0.0; dim];
                let mut adj_g = vec![0.0; embed_size];
                emb.forward_into(&vec_w, &mut f_w, &mut scratch);
                emb.adjoint_into(&vec_g, &mut adj_g, &mut scratch);
                let lhs = simd_dot(&f_w, &vec_g);
                let rhs = simd_dot(&vec_w, &adj_g);
                assert!(
                    (lhs - rhs).abs() < 1e-12,
                    "2D adjoint mismatch |{lhs} - {rhs}| for ({n1}x{n2}, periodic={periodic}, {kernel:?})"
                );
            }
        }

        // Guard Periodic kernel in 2D
        let xs = uniform_coords(8, 0.0, 0.2);
        let ys = uniform_coords(8, 0.0, 0.2);
        let err = CirculantEmbedding2D::from_grid(
            &xs,
            &ys,
            StationaryKernel::Periodic { period: 1.6 },
            1.0,
            0.5,
            1e-3,
            CirculantConfig::non_periodic(),
        )
        .unwrap_err();
        assert_eq!(err, CirculantError::UnsupportedKernelFor2D);
    }

    #[test]
    fn hyperparam_grad_central_fd_parity_1d() {
        let eps = 1e-5;
        let mut rng = Substream::new(55, PhaseDomain::Pilot, 3, 0);

        // 1D: non-power-of-two D=19 (plus RBF case that triggers automatic M doubling!)
        let cases_1d = [
            (19usize, 0.1, StationaryKernel::Rbf, 1.4, 1.5, 1e-4, false),
            (19, 0.15, StationaryKernel::Matern32, 0.9, 0.8, 5e-3, false),
            (19, 0.15, StationaryKernel::Matern52, 1.7, 0.9, 2e-3, false),
            (
                19,
                0.2,
                StationaryKernel::OrnsteinUhlenbeck,
                1.1,
                0.6,
                1e-2,
                false,
            ),
            (
                16,
                0.2,
                StationaryKernel::Periodic { period: 3.2 },
                1.3,
                0.75,
                5e-3,
                true,
            ),
        ];

        for &(dim, spacing, kernel, alpha, rho, nugget, periodic) in &cases_1d {
            let coords = uniform_coords(dim, 0.0, spacing);
            let cfg = if periodic {
                CirculantConfig::periodic()
            } else {
                CirculantConfig::non_periodic()
            };
            let mut emb = CirculantEmbedding1D::from_grid(&coords, kernel, alpha, rho, nugget, cfg)
                .expect("1D emb");
            if matches!(kernel, StationaryKernel::Rbf) {
                assert!(
                    emb.embed_size() > (2 * (dim - 1)).next_power_of_two(),
                    "expected RBF with rho=1.5 on D=19, h=0.1 to trigger M doubling, got M={}",
                    emb.embed_size()
                );
            }
            let embed_size = emb.embed_size();
            let mut scratch = emb.make_scratch();
            let vec_w: Vec<f64> = (0..embed_size).map(|_| rng.normal_f64()).collect();
            let target: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
            let mut f_buf = vec![0.0; dim];

            let eval_loss =
                |e: &CirculantEmbedding1D, s: &mut CirculantScratch1D, fb: &mut [f64]| -> f64 {
                    e.forward_into(&vec_w, fb, s);
                    fb.iter()
                        .zip(target.iter())
                        .map(|(&fi, &ti)| 0.5 * (fi - ti).powi(2) + 0.1 * fi.sin())
                        .sum()
                };

            emb.forward_into(&vec_w, &mut f_buf, &mut scratch);
            let grad_f: Vec<f64> = f_buf
                .iter()
                .zip(target.iter())
                .map(|(&fi, &ti)| (fi - ti) + 0.1 * fi.cos())
                .collect();
            let g_ana = emb.hyperparam_grad(&vec_w, &grad_f, &mut scratch);

            emb.update_hyperparams(alpha + eps, rho, nugget, &mut scratch)
                .expect("alpha+");
            let lp = eval_loss(&emb, &mut scratch, &mut f_buf);
            emb.update_hyperparams(alpha - eps, rho, nugget, &mut scratch)
                .expect("alpha-");
            let lm = eval_loss(&emb, &mut scratch, &mut f_buf);
            let fd_alpha = (lp - lm) / (2.0 * eps);

            emb.update_hyperparams(alpha, rho + eps, nugget, &mut scratch)
                .expect("rho+");
            let lp = eval_loss(&emb, &mut scratch, &mut f_buf);
            emb.update_hyperparams(alpha, rho - eps, nugget, &mut scratch)
                .expect("rho-");
            let lm = eval_loss(&emb, &mut scratch, &mut f_buf);
            let fd_rho = (lp - lm) / (2.0 * eps);

            let eps_nug = nugget * 3e-4;
            emb.update_hyperparams(alpha, rho, nugget + eps_nug, &mut scratch)
                .expect("nugget+");
            let lp = eval_loss(&emb, &mut scratch, &mut f_buf);
            emb.update_hyperparams(alpha, rho, nugget - eps_nug, &mut scratch)
                .expect("nugget-");
            let lm = eval_loss(&emb, &mut scratch, &mut f_buf);
            let fd_nugget = (lp - lm) / (2.0 * eps_nug);

            let tol = 1e-7;
            assert!(
                (g_ana.d_alpha - fd_alpha).abs() < tol * fd_alpha.abs().max(1.0),
                "1D d_alpha mismatch for {kernel:?}: ana={} fd={fd_alpha}",
                g_ana.d_alpha
            );
            assert!(
                (g_ana.d_rho - fd_rho).abs() < tol * fd_rho.abs().max(1.0),
                "1D d_rho mismatch for {kernel:?}: ana={} fd={fd_rho}",
                g_ana.d_rho
            );
            assert!(
                (g_ana.d_nugget - fd_nugget).abs() < tol * fd_nugget.abs().max(1.0),
                "1D d_nugget mismatch for {kernel:?}: ana={} fd={fd_nugget}",
                g_ana.d_nugget
            );
        }
    }

    #[test]
    fn hyperparam_grad_central_fd_parity_2d() {
        let eps = 1e-5;
        let mut rng = Substream::new(56, PhaseDomain::Pilot, 3, 1);
        let kernels_2d = [
            StationaryKernel::Rbf,
            StationaryKernel::Matern32,
            StationaryKernel::Matern52,
            StationaryKernel::OrnsteinUhlenbeck,
        ];
        for &(n1, n2, periodic) in &[(7usize, 5usize, false), (8, 8, true)] {
            let xs = uniform_coords(n1, 0.0, 0.25);
            let ys = uniform_coords(n2, 0.0, 0.3);
            let dim = n1 * n2;
            let cfg = if periodic {
                CirculantConfig::periodic()
            } else {
                CirculantConfig::non_periodic()
            };
            for &kernel in &kernels_2d {
                let alpha = 1.25;
                let rho = if periodic { 0.28 } else { 0.85 };
                let nugget = 5e-3;
                let mut emb =
                    CirculantEmbedding2D::from_grid(&xs, &ys, kernel, alpha, rho, nugget, cfg)
                        .expect("2D emb");
                let embed_size = emb.embed_size();
                let mut scratch = emb.make_scratch();
                let vec_w: Vec<f64> = (0..embed_size).map(|_| rng.normal_f64()).collect();
                let target: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
                let mut f_buf = vec![0.0; dim];

                let eval_loss =
                    |e: &CirculantEmbedding2D, s: &mut CirculantScratch2D, fb: &mut [f64]| -> f64 {
                        e.forward_into(&vec_w, fb, s);
                        fb.iter()
                            .zip(target.iter())
                            .map(|(&fi, &ti)| 0.5 * (fi - ti).powi(2) + 0.1 * fi.sin())
                            .sum()
                    };

                emb.forward_into(&vec_w, &mut f_buf, &mut scratch);
                let grad_f: Vec<f64> = f_buf
                    .iter()
                    .zip(target.iter())
                    .map(|(&fi, &ti)| (fi - ti) + 0.1 * fi.cos())
                    .collect();
                let g_ana = emb.hyperparam_grad(&vec_w, &grad_f, &mut scratch);

                emb.update_hyperparams(alpha + eps, rho, nugget, &mut scratch)
                    .expect("2D alpha+");
                let lp = eval_loss(&emb, &mut scratch, &mut f_buf);
                emb.update_hyperparams(alpha - eps, rho, nugget, &mut scratch)
                    .expect("2D alpha-");
                let lm = eval_loss(&emb, &mut scratch, &mut f_buf);
                let fd_alpha = (lp - lm) / (2.0 * eps);

                emb.update_hyperparams(alpha, rho + eps, nugget, &mut scratch)
                    .expect("2D rho+");
                let lp = eval_loss(&emb, &mut scratch, &mut f_buf);
                emb.update_hyperparams(alpha, rho - eps, nugget, &mut scratch)
                    .expect("2D rho-");
                let lm = eval_loss(&emb, &mut scratch, &mut f_buf);
                let fd_rho = (lp - lm) / (2.0 * eps);

                let eps_nug = nugget * 3e-4;
                emb.update_hyperparams(alpha, rho, nugget + eps_nug, &mut scratch)
                    .expect("2D nugget+");
                let lp = eval_loss(&emb, &mut scratch, &mut f_buf);
                emb.update_hyperparams(alpha, rho, nugget - eps_nug, &mut scratch)
                    .expect("2D nugget-");
                let lm = eval_loss(&emb, &mut scratch, &mut f_buf);
                let fd_nugget = (lp - lm) / (2.0 * eps_nug);

                let tol = 1e-7;
                assert!(
                    (g_ana.d_alpha - fd_alpha).abs() < tol * fd_alpha.abs().max(1.0),
                    "2D d_alpha mismatch ({n1}x{n2}, periodic={periodic}, {kernel:?}): ana={} fd={fd_alpha}",
                    g_ana.d_alpha
                );
                assert!(
                    (g_ana.d_rho - fd_rho).abs() < tol * fd_rho.abs().max(1.0),
                    "2D d_rho mismatch ({n1}x{n2}, periodic={periodic}, {kernel:?}): ana={} fd={fd_rho}",
                    g_ana.d_rho
                );
                assert!(
                    (g_ana.d_nugget - fd_nugget).abs() < tol * fd_nugget.abs().max(1.0),
                    "2D d_nugget mismatch ({n1}x{n2}, periodic={periodic}, {kernel:?}): ana={} fd={fd_nugget}",
                    g_ana.d_nugget
                );
            }
        }
    }

    #[test]
    fn negative_controls_grid_and_psd_guard() {
        // 1. Irregular 1D and 2D grids rejected with NonUniformGrid
        assert!(matches!(
            validate_uniform_grid_1d(&[], 1e-7, 1e-10),
            Err(CirculantError::NonUniformGrid { .. })
        ));
        assert!(matches!(
            validate_uniform_grid_1d(&[0.0], 1e-7, 1e-10),
            Err(CirculantError::NonUniformGrid { .. })
        ));
        assert!(matches!(
            validate_uniform_grid_1d(&[0.0, 1.0, 2.5], 1e-7, 1e-10),
            Err(CirculantError::NonUniformGrid { .. })
        ));
        assert!(matches!(
            validate_uniform_grid_1d(&[0.0, 1.0, 0.5], 1e-7, 1e-10),
            Err(CirculantError::NonUniformGrid { .. })
        ));
        assert!(matches!(
            validate_uniform_grid_1d(&[0.0, f64::NAN, 2.0], 1e-7, 1e-10),
            Err(CirculantError::NonUniformGrid { .. })
        ));
        assert!(matches!(
            validate_uniform_grid_2d(&[0.0, 1.0, 2.0], &[0.0, 1.0, 2.2], 1e-7, 1e-10),
            Err(CirculantError::NonUniformGrid { .. })
        ));

        // 2. Un-embeddable small max_embed_dim fails closed with EmbeddingNotPsd (never clips!)
        let xs = uniform_coords(16, 0.0, 0.1);
        let err = CirculantEmbedding1D::from_grid(
            &xs,
            StationaryKernel::Rbf,
            1.0,
            2.0,
            0.0,
            CirculantConfig::non_periodic().with_max_embed_dim(32),
        )
        .unwrap_err();
        match err {
            CirculantError::EmbeddingNotPsd {
                embed_size,
                min_eig,
            } => {
                assert_eq!(embed_size, 32);
                assert!(
                    min_eig <= 0.0,
                    "expected non-positive min_eig, got {min_eig}"
                );
            }
            other => panic!("expected EmbeddingNotPsd, got {other:?}"),
        }

        // Strong exception safety of update_hyperparams on EmbeddingNotPsd:
        let mut emb_fixed = CirculantEmbedding1D::from_grid(
            &xs,
            StationaryKernel::Rbf,
            1.0,
            0.25,
            1e-3,
            CirculantConfig::non_periodic().with_max_embed_dim(32),
        )
        .expect("initial PSD at M=32");
        let mut scratch_fixed = emb_fixed.make_scratch();
        let prev_eigs = emb_fixed.eigvals_packed().to_vec();
        let upd_err = emb_fixed
            .update_hyperparams(1.0, 2.0, 0.0, &mut scratch_fixed)
            .unwrap_err();
        assert!(matches!(upd_err, CirculantError::EmbeddingNotPsd { .. }));
        assert_eq!(emb_fixed.eigvals_packed(), prev_eigs.as_slice());
        assert!((emb_fixed.rho() - 0.25).abs() < 1e-15);

        // 2D periodic gate check
        let xs6 = uniform_coords(6, 0.0, 0.25);
        let ys6 = uniform_coords(6, 0.0, 0.25);
        let emb2_pad = CirculantEmbedding2D::from_grid(
            &xs6,
            &ys6,
            StationaryKernel::Matern32,
            1.0,
            0.5,
            1e-2,
            CirculantConfig::non_periodic(),
        )
        .expect("2D padded");
        let mut mass2 = vec![0.0; emb2_pad.embed_size()];
        assert_eq!(
            emb2_pad.fahmc_kspace_mass_diag(1.0, &mut mass2),
            Err(CirculantError::PeriodicOnly)
        );
        emb2_pad
            .fahmc_kspace_mass_diag_unchecked(1.0, &mut mass2)
            .expect("2D unchecked");
    }

    #[test]
    fn negative_control_padded_gram_not_diagonal() {
        // Padded M > D Gram matrix A^T A is NON-diagonal
        // (Lean: paddedWhitening_gram_not_diagonal)
        let coords_pad = uniform_coords(6, 0.0, 0.25);
        let emb_pad = CirculantEmbedding1D::from_grid(
            &coords_pad,
            StationaryKernel::Matern32,
            1.0,
            0.6,
            1e-2,
            CirculantConfig::non_periodic(),
        )
        .expect("padded");
        assert!(emb_pad.embed_size() > emb_pad.dim());
        let mut mass_buf = vec![0.0; emb_pad.embed_size()];
        assert_eq!(
            emb_pad.fahmc_kspace_mass_diag(1.5, &mut mass_buf),
            Err(CirculantError::PeriodicOnly)
        );
        let (d_p, m_p) = (emb_pad.dim(), emb_pad.embed_size());
        let mut s_pad = emb_pad.make_scratch();
        let mut a_pad = vec![0.0; d_p * m_p];
        let mut e_k = vec![0.0; m_p];
        let mut col = vec![0.0; d_p];
        for k in 0..m_p {
            e_k[k] = 1.0;
            emb_pad.forward_into(&e_k, &mut col, &mut s_pad);
            for i in 0..d_p {
                a_pad[i * m_p + k] = col[i];
            }
            e_k[k] = 0.0;
        }
        let mut max_off_pad = 0.0_f64;
        for row_idx in 0..m_p {
            for col_idx in 0..m_p {
                if row_idx == col_idx {
                    continue;
                }
                let mut entry = 0.0;
                for i in 0..d_p {
                    entry += a_pad[i * m_p + row_idx] * a_pad[i * m_p + col_idx];
                }
                max_off_pad = max_off_pad.max(entry.abs());
            }
        }
        assert!(
            max_off_pad > 1e-2,
            "padded M > D Gram A^T A must be non-diagonal, max off-diag = {max_off_pad:.3e}"
        );
    }

    #[test]
    fn periodic_gram_diagonal_and_fahmc_mass_congruence() {
        // Periodic M == D: exact diagonal Gram A^T A = diag(lambda) AND exact FAHMC
        // congruence A^T (Q^T diag(1/lambda + h_bar) Q) A = diag(1 + h_bar * lambda)
        // (Lean: periodicWhitening_gram_diagonal & fahmc_mass_congruence)
        let d_per = 16usize;
        let coords_per = uniform_coords(d_per, 0.0, 0.25);
        let emb_per = CirculantEmbedding1D::from_grid(
            &coords_per,
            StationaryKernel::Matern52,
            1.3,
            0.4,
            5e-3,
            CirculantConfig::periodic(),
        )
        .expect("periodic");
        assert!(emb_per.is_periodic());
        let h_bar = 2.75;
        let mut mass_diag = vec![0.0; d_per];
        let mut inv_mass_diag = vec![0.0; d_per];
        emb_per
            .fahmc_kspace_mass_diag(h_bar, &mut mass_diag)
            .expect("fahmc diag");
        emb_per
            .fahmc_kspace_inv_mass_diag(h_bar, &mut inv_mass_diag)
            .expect("fahmc inv diag");
        for k in 0..d_per {
            assert!((mass_diag[k] * inv_mass_diag[k] - 1.0).abs() < 1e-14);
        }

        let plan = RealFftPlan::new(d_per).expect("plan");
        let mut spec = vec![Complex64::ZERO; d_per / 2 + 1];
        let mut work = vec![Complex64::ZERO; plan.work_len()];
        let mut s_per = emb_per.make_scratch();

        let mut q_py = vec![0.0; d_per * d_per];
        let mut a_per = vec![0.0; d_per * d_per];
        let mut basis = vec![0.0; d_per];
        let mut out_v = vec![0.0; d_per];
        for j in 0..d_per {
            basis[j] = 1.0;
            plan.apply_real_fourier_analysis(&basis, &mut out_v, &mut spec, &mut work);
            for i in 0..d_per {
                q_py[i * d_per + j] = out_v[i];
            }
            emb_per.forward_into(&basis, &mut out_v, &mut s_per);
            for i in 0..d_per {
                a_per[i * d_per + j] = out_v[i];
            }
            basis[j] = 0.0;
        }

        let lam = emb_per.eigvals_packed();
        let gram = mat_mul_at_b(&a_per, &a_per, d_per);
        let max_gram_diag_err = max_diag_deviation(&gram, lam, d_per);
        assert!(
            max_gram_diag_err < 1e-12,
            "periodic A^T A != diag(lambda): max err = {max_gram_diag_err:.3e}"
        );

        // Explicit M_f = Q_py^T diag(1/lambda + h_bar) Q_py (= C^{-1} + h_bar * I)
        let mut scaled_q = vec![0.0; d_per * d_per];
        for k in 0..d_per {
            let weight = 1.0 / lam[k] + h_bar;
            for j in 0..d_per {
                scaled_q[k * d_per + j] = weight * q_py[k * d_per + j];
            }
        }
        let m_f = mat_mul_at_b(&q_py, &scaled_q, d_per);
        let mut mf_a = vec![0.0; d_per * d_per];
        for i in 0..d_per {
            for j in 0..d_per {
                mf_a[i * d_per + j] = (0..d_per)
                    .map(|k| m_f[i * d_per + k] * a_per[k * d_per + j])
                    .sum();
            }
        }
        let cong = mat_mul_at_b(&a_per, &mf_a, d_per);
        let max_cong_err = max_diag_deviation(&cong, &mass_diag, d_per);
        assert!(
            max_cong_err < 1e-12,
            "fahmc_mass_congruence error {max_cong_err:.3e} >= 1e-12"
        );
    }

    fn mat_mul_at_b(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
        let mut out = vec![0.0; n * n];
        for row in 0..n {
            for col in 0..n {
                out[row * n + col] = (0..n).map(|i| a[i * n + row] * b[i * n + col]).sum();
            }
        }
        out
    }

    fn max_diag_deviation(mat: &[f64], diag: &[f64], n: usize) -> f64 {
        let mut max_err = 0.0_f64;
        for row in 0..n {
            for col in 0..n {
                let want = if row == col { diag[row] } else { 0.0 };
                max_err = max_err.max((mat[row * n + col] - want).abs());
            }
        }
        max_err
    }

    #[test]
    fn scale_and_zero_reallocation_smoke_1d_4096_and_2d_64x64() {
        let mut rng = Substream::new(99, PhaseDomain::Pilot, 4, 0);

        // 1D D = 4096
        let d1 = 4096usize;
        let coords1 = uniform_coords(d1, 0.0, 0.02);
        let mut emb1 = CirculantEmbedding1D::from_grid(
            &coords1,
            StationaryKernel::Matern52,
            1.1,
            0.5,
            1e-4,
            CirculantConfig::non_periodic(),
        )
        .expect("4096 1D emb");
        let m1 = emb1.embed_size();
        let mut scratch1 = emb1.make_scratch();
        let ptrs1_before = scratch1.buffer_ptrs();

        let w1: Vec<f64> = (0..m1).map(|_| rng.normal_f64()).collect();
        let g1: Vec<f64> = (0..d1).map(|_| rng.normal_f64()).collect();
        let mut f1 = vec![0.0; d1];
        let mut gw1 = vec![0.0; m1];
        let mut kv1 = vec![0.0; d1];

        emb1.forward_into(&w1, &mut f1, &mut scratch1);
        emb1.adjoint_into(&g1, &mut gw1, &mut scratch1);
        emb1.cov_matvec_into(&g1, &mut kv1, &mut scratch1);
        let hg1 = emb1.hyperparam_grad(&w1, &g1, &mut scratch1);
        emb1.update_hyperparams(1.2, 0.55, 2e-4, &mut scratch1)
            .expect("1D update");

        assert_eq!(scratch1.buffer_ptrs(), ptrs1_before);
        let lhs1 = simd_dot(&f1, &g1);
        let rhs1 = simd_dot(&w1, &gw1);
        assert!((lhs1 - rhs1).abs() < 1e-10 * lhs1.abs().max(1.0));
        assert!(hg1.d_alpha.is_finite() && hg1.d_rho.is_finite() && hg1.d_nugget.is_finite());

        // 2D 64x64 (D = 4096)
        let n = 64usize;
        let xs = uniform_coords(n, 0.0, 0.1);
        let ys = uniform_coords(n, 0.0, 0.1);
        let mut emb2 = CirculantEmbedding2D::from_grid(
            &xs,
            &ys,
            StationaryKernel::Matern32,
            1.0,
            0.6,
            1e-3,
            CirculantConfig::non_periodic(),
        )
        .expect("64x64 2D emb");
        let m2 = emb2.embed_size();
        let d2 = emb2.dim();
        let mut scratch2 = emb2.make_scratch();
        let ptrs2_before = scratch2.buffer_ptrs();

        let w2: Vec<f64> = (0..m2).map(|_| rng.normal_f64()).collect();
        let g2: Vec<f64> = (0..d2).map(|_| rng.normal_f64()).collect();
        let mut f2 = vec![0.0; d2];
        let mut gw2 = vec![0.0; m2];
        let mut kv2 = vec![0.0; d2];

        emb2.forward_into(&w2, &mut f2, &mut scratch2);
        emb2.adjoint_into(&g2, &mut gw2, &mut scratch2);
        emb2.cov_matvec_into(&g2, &mut kv2, &mut scratch2);
        let hg2 = emb2.hyperparam_grad(&w2, &g2, &mut scratch2);
        emb2.update_hyperparams(1.15, 0.65, 2e-3, &mut scratch2)
            .expect("2D update");

        assert_eq!(scratch2.buffer_ptrs(), ptrs2_before);
        let lhs2 = simd_dot(&f2, &g2);
        let rhs2 = simd_dot(&w2, &gw2);
        assert!((lhs2 - rhs2).abs() < 1e-10 * lhs2.abs().max(1.0));
        assert!(hg2.d_alpha.is_finite() && hg2.d_rho.is_finite() && hg2.d_nugget.is_finite());
    }

    #[test]
    fn periodic_kernel_commensurability_and_alpha_overflow_guard() {
        let coords = uniform_coords(8, 0.0, 0.1);
        let mut rng = Substream::new(101, PhaseDomain::Pilot, 5, 0);

        // Non-commensurate period (D * h = 0.8, period = 1.0) must fail closed in periodic mode.
        let err = CirculantEmbedding1D::from_grid(
            &coords,
            StationaryKernel::Periodic { period: 1.0 },
            1.2,
            0.7,
            1e-3,
            CirculantConfig::periodic(),
        )
        .unwrap_err();
        assert!(
            matches!(err, CirculantError::InvalidParameter { name: "period", .. }),
            "expected InvalidParameter(period), got {err:?}"
        );

        // Commensurate periods (0.8 = D*h / 1, 0.4 = D*h / 2) succeed with < 1e-12 covariance parity.
        for &period in &[0.8, 0.4] {
            let kernel = StationaryKernel::Periodic { period };
            let alpha = 1.2;
            let rho = 0.7;
            let nugget = 1e-3;
            let emb = CirculantEmbedding1D::from_grid(
                &coords,
                kernel,
                alpha,
                rho,
                nugget,
                CirculantConfig::periodic(),
            )
            .expect("commensurate periodic kernel");
            assert!(emb.is_periodic());
            let mut scratch = emb.make_scratch();
            let k_dense = dense_cov_1d(&coords, kernel, alpha, rho, nugget, true);
            let dim = emb.dim();

            let mut jac = vec![0.0; dim * dim];
            let mut basis = vec![0.0; dim];
            let mut col = vec![0.0; dim];
            for k in 0..dim {
                basis[k] = 1.0;
                emb.forward_into(&basis, &mut col, &mut scratch);
                for i in 0..dim {
                    jac[i * dim + k] = col[i];
                }
                basis[k] = 0.0;
            }
            for i in 0..dim {
                for j in 0..dim {
                    let gram_ij = simd_dot(
                        &jac[(i * dim)..((i + 1) * dim)],
                        &jac[(j * dim)..((j + 1) * dim)],
                    );
                    assert!(
                        (gram_ij - k_dense[i * dim + j]).abs() < 1e-12,
                        "period={period} cov parity mismatch at ({i},{j})"
                    );
                }
            }
            let vec_v: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
            let mut kv_fft = vec![0.0; dim];
            emb.cov_matvec_into(&vec_v, &mut kv_fft, &mut scratch);
            for i in 0..dim {
                let kv_dense = simd_dot(&k_dense[(i * dim)..((i + 1) * dim)], &vec_v);
                assert!((kv_fft[i] - kv_dense).abs() < 1e-12);
            }
        }

        // Extreme alpha = 1e308 overflows alpha^2 -> must return InvalidParameter cleanly.
        let alpha_err = CirculantEmbedding1D::from_uniform(
            8,
            0.1,
            StationaryKernel::Matern32,
            1e308,
            0.5,
            1e-3,
            CirculantConfig::non_periodic(),
        )
        .unwrap_err();
        assert!(matches!(
            alpha_err,
            CirculantError::InvalidParameter { name: "alpha", .. }
        ));
        let mut emb_ok = CirculantEmbedding1D::from_uniform(
            8,
            0.1,
            StationaryKernel::Matern32,
            1.0,
            0.5,
            1e-3,
            CirculantConfig::non_periodic(),
        )
        .expect("ok");
        let mut scratch_ok = emb_ok.make_scratch();
        let upd_err = emb_ok
            .update_hyperparams(1e308, 0.5, 1e-3, &mut scratch_ok)
            .unwrap_err();
        assert!(matches!(
            upd_err,
            CirculantError::InvalidParameter { name: "alpha", .. }
        ));
    }

    #[test]
    fn periodic_max_embed_dim_and_usize_overflow_guards() {
        // Periodic 1D exceeding max_embed_dim fails closed.
        let err_1d = CirculantEmbedding1D::from_uniform(
            16,
            0.25,
            StationaryKernel::Matern32,
            1.0,
            0.4,
            1e-3,
            CirculantConfig::periodic().with_max_embed_dim(8),
        )
        .unwrap_err();
        assert!(matches!(
            err_1d,
            CirculantError::InvalidParameter {
                name: "max_embed_dim",
                ..
            }
        ));

        // Periodic 2D exceeding max_embed_dim fails closed.
        let err_2d = CirculantEmbedding2D::from_uniform(
            8,
            8,
            0.25,
            0.25,
            StationaryKernel::Matern32,
            1.0,
            0.3,
            1e-3,
            CirculantConfig::periodic().with_max_embed_dim(4),
        )
        .unwrap_err();
        assert!(matches!(
            err_2d,
            CirculantError::InvalidParameter {
                name: "max_embed_dim",
                ..
            }
        ));

        // Overflowing dim = usize::MAX / 2 must return Err without panicking.
        let ov_1d = CirculantEmbedding1D::from_uniform(
            usize::MAX / 2,
            0.1,
            StationaryKernel::Matern32,
            1.0,
            0.5,
            1e-3,
            CirculantConfig::non_periodic(),
        )
        .unwrap_err();
        assert!(matches!(ov_1d, CirculantError::InvalidParameter { .. }));

        let ov_2d = CirculantEmbedding2D::from_uniform(
            usize::MAX / 2,
            4,
            0.1,
            0.1,
            StationaryKernel::Matern32,
            1.0,
            0.5,
            1e-3,
            CirculantConfig::non_periodic(),
        )
        .unwrap_err();
        assert!(matches!(ov_2d, CirculantError::InvalidParameter { .. }));
    }

    #[test]
    fn rfft_arbitrary_zero_padded_input_lengths() {
        let mut rng = Substream::new(102, PhaseDomain::Pilot, 6, 0);
        for &m in &[1usize, 2, 4, 8] {
            let plan = RealFftPlan::new(m).expect("plan");
            let mut spec = vec![Complex64::ZERO; plan.half_spectrum_len()];
            let mut work = vec![Complex64::ZERO; plan.work_len()];
            let mut recon = vec![0.0; m];

            for input_len in 0..=m {
                let input: Vec<f64> = (0..input_len).map(|_| rng.normal_f64()).collect();
                plan.rfft_zero_padded_into(&input, &mut spec, &mut work);

                // Compare against direct O(M^2) DFT of zero-padded input.
                for (k, &bin) in spec.iter().enumerate() {
                    let mut ref_re = 0.0;
                    let mut ref_im = 0.0;
                    for (n, &xn) in input.iter().enumerate() {
                        let angle = -TAU * ((k * n) as f64) / (m as f64);
                        let (s, c) = angle.sin_cos();
                        ref_re += xn * c;
                        ref_im += xn * s;
                    }
                    assert!(
                        (bin.re - ref_re).abs() < 1e-13 && (bin.im - ref_im).abs() < 1e-13,
                        "m={m} input_len={input_len} bin={k}: got {bin:?} vs ({ref_re}, {ref_im})"
                    );
                }

                // Inverse recovers exact zero-padded signal.
                plan.irfft_into(&spec, &mut recon, &mut work);
                for (n, &val) in recon.iter().enumerate() {
                    let expected = input.get(n).copied().unwrap_or(0.0);
                    assert!(
                        (val - expected).abs() < 1e-13,
                        "m={m} input_len={input_len} idx={n}: recon={val} vs {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn small_dim_1d_and_2d_embeddings_parity_and_fd_grads() {
        let mut rng = Substream::new(103, PhaseDomain::Pilot, 7, 0);
        let eps = 1e-5;

        // 1D D = 2, M = 2 (both non-periodic and periodic)
        let coords2 = uniform_coords(2, 0.0, 0.35);
        for periodic in [false, true] {
            let cfg = if periodic {
                CirculantConfig::periodic()
            } else {
                CirculantConfig::non_periodic()
            };
            let (alpha, rho, nugget) = (1.3, 0.5, 2e-3);
            let mut emb = CirculantEmbedding1D::from_grid(
                &coords2,
                StationaryKernel::Matern32,
                alpha,
                rho,
                nugget,
                cfg,
            )
            .expect("1D D=2");
            assert_eq!(emb.embed_size(), 2);
            assert_eq!(emb.is_periodic(), periodic);
            let mut mass = [0.0; 2];
            if periodic {
                emb.fahmc_kspace_mass_diag(1.5, &mut mass)
                    .expect("periodic D=2 fahmc");
            } else {
                assert_eq!(
                    emb.fahmc_kspace_mass_diag(1.5, &mut mass),
                    Err(CirculantError::PeriodicOnly)
                );
            }
            verify_1d_small_parity_and_fd(&mut emb, &coords2, eps, &mut rng);
        }

        // 2D small grids: 2x2 (non-periodic & periodic), 2x4 (non-periodic & periodic), 3x2 (non-periodic)
        for &(n1, n2, periodic) in &[
            (2usize, 2usize, false),
            (2, 2, true),
            (2, 4, false),
            (2, 4, true),
            (3, 2, false),
        ] {
            let xs = uniform_coords(n1, 0.0, 0.4);
            let ys = uniform_coords(n2, 0.0, 0.35);
            let cfg = if periodic {
                CirculantConfig::periodic()
            } else {
                CirculantConfig::non_periodic()
            };
            let mut emb = CirculantEmbedding2D::from_grid(
                &xs,
                &ys,
                StationaryKernel::Matern52,
                1.2,
                0.3,
                5e-3,
                cfg,
            )
            .expect("small 2D");
            assert_eq!(emb.is_periodic(), periodic);
            verify_2d_small_parity_and_fd(&mut emb, &xs, &ys, eps, &mut rng);
        }
    }

    fn verify_1d_small_parity_and_fd(
        emb: &mut CirculantEmbedding1D,
        coords: &[f64],
        eps: f64,
        rng: &mut Substream,
    ) {
        let (dim, embed_size) = (emb.dim(), emb.embed_size());
        let (alpha, rho, nugget) = (emb.alpha(), emb.rho(), emb.nugget());
        let mut scratch = emb.make_scratch();
        let k_dense = dense_cov_1d(coords, emb.kernel(), alpha, rho, nugget, emb.is_periodic());
        let mut jac = vec![0.0; dim * embed_size];
        let mut basis = vec![0.0; embed_size];
        let mut col = vec![0.0; dim];
        for k in 0..embed_size {
            basis[k] = 1.0;
            emb.forward_into(&basis, &mut col, &mut scratch);
            for i in 0..dim {
                jac[i * embed_size + k] = col[i];
            }
            basis[k] = 0.0;
        }
        for i in 0..dim {
            for j in 0..dim {
                let g_ij = simd_dot(
                    &jac[(i * embed_size)..((i + 1) * embed_size)],
                    &jac[(j * embed_size)..((j + 1) * embed_size)],
                );
                assert!((g_ij - k_dense[i * dim + j]).abs() < 1e-12);
            }
        }
        let vec_w: Vec<f64> = (0..embed_size).map(|_| rng.normal_f64()).collect();
        let vec_g: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
        let mut f_w = vec![0.0; dim];
        let mut adj_g = vec![0.0; embed_size];
        emb.forward_into(&vec_w, &mut f_w, &mut scratch);
        emb.adjoint_into(&vec_g, &mut adj_g, &mut scratch);
        assert!((simd_dot(&f_w, &vec_g) - simd_dot(&vec_w, &adj_g)).abs() < 1e-12);

        let g_ana = emb.hyperparam_grad(&vec_w, &vec_g, &mut scratch);
        let mut f_tmp = vec![0.0; dim];
        let eps_nug = nugget * 3e-4;
        for (ana, (ap, rp, np), (am, rm, nm), step) in [
            (
                g_ana.d_alpha,
                (alpha + eps, rho, nugget),
                (alpha - eps, rho, nugget),
                eps,
            ),
            (
                g_ana.d_rho,
                (alpha, rho + eps, nugget),
                (alpha, rho - eps, nugget),
                eps,
            ),
            (
                g_ana.d_nugget,
                (alpha, rho, nugget + eps_nug),
                (alpha, rho, nugget - eps_nug),
                eps_nug,
            ),
        ] {
            emb.update_hyperparams(ap, rp, np, &mut scratch)
                .expect("1D+");
            emb.forward_into(&vec_w, &mut f_tmp, &mut scratch);
            let lp = simd_dot(&f_tmp, &vec_g);
            emb.update_hyperparams(am, rm, nm, &mut scratch)
                .expect("1D-");
            emb.forward_into(&vec_w, &mut f_tmp, &mut scratch);
            let lm = simd_dot(&f_tmp, &vec_g);
            let fd = (lp - lm) / (2.0 * step);
            assert!((ana - fd).abs() < 1e-7 * fd.abs().max(1.0));
        }
        emb.update_hyperparams(alpha, rho, nugget, &mut scratch)
            .expect("restore");
    }

    fn verify_2d_small_parity_and_fd(
        emb: &mut CirculantEmbedding2D,
        xs: &[f64],
        ys: &[f64],
        eps: f64,
        rng: &mut Substream,
    ) {
        let (dim, embed_size) = (emb.dim(), emb.embed_size());
        let (alpha, rho, nugget) = (emb.alpha(), emb.rho(), emb.nugget());
        let mut scratch = emb.make_scratch();
        let k_dense = dense_cov_2d(xs, ys, emb.kernel(), alpha, rho, nugget, emb.is_periodic());
        let mut jac = vec![0.0; dim * embed_size];
        let mut basis = vec![0.0; embed_size];
        let mut col = vec![0.0; dim];
        for k in 0..embed_size {
            basis[k] = 1.0;
            emb.forward_into(&basis, &mut col, &mut scratch);
            for i in 0..dim {
                jac[i * embed_size + k] = col[i];
            }
            basis[k] = 0.0;
        }
        for i in 0..dim {
            for j in 0..dim {
                let g_ij = simd_dot(
                    &jac[(i * embed_size)..((i + 1) * embed_size)],
                    &jac[(j * embed_size)..((j + 1) * embed_size)],
                );
                assert!((g_ij - k_dense[i * dim + j]).abs() < 1e-12);
            }
        }
        let vec_v: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
        let mut kv_fft = vec![0.0; dim];
        emb.cov_matvec_into(&vec_v, &mut kv_fft, &mut scratch);
        for i in 0..dim {
            let kv_dense = simd_dot(&k_dense[(i * dim)..((i + 1) * dim)], &vec_v);
            assert!((kv_fft[i] - kv_dense).abs() < 1e-12);
        }

        let vec_w: Vec<f64> = (0..embed_size).map(|_| rng.normal_f64()).collect();
        let vec_g: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
        let mut f_w = vec![0.0; dim];
        let mut adj_g = vec![0.0; embed_size];
        emb.forward_into(&vec_w, &mut f_w, &mut scratch);
        emb.adjoint_into(&vec_g, &mut adj_g, &mut scratch);
        assert!((simd_dot(&f_w, &vec_g) - simd_dot(&vec_w, &adj_g)).abs() < 1e-12);

        let g_ana = emb.hyperparam_grad(&vec_w, &vec_g, &mut scratch);
        let mut f_tmp = vec![0.0; dim];
        let eps_nug = nugget * 3e-4;
        for (ana, (ap, rp, np), (am, rm, nm), step) in [
            (
                g_ana.d_alpha,
                (alpha + eps, rho, nugget),
                (alpha - eps, rho, nugget),
                eps,
            ),
            (
                g_ana.d_rho,
                (alpha, rho + eps, nugget),
                (alpha, rho - eps, nugget),
                eps,
            ),
            (
                g_ana.d_nugget,
                (alpha, rho, nugget + eps_nug),
                (alpha, rho, nugget - eps_nug),
                eps_nug,
            ),
        ] {
            emb.update_hyperparams(ap, rp, np, &mut scratch)
                .expect("2D+");
            emb.forward_into(&vec_w, &mut f_tmp, &mut scratch);
            let lp = simd_dot(&f_tmp, &vec_g);
            emb.update_hyperparams(am, rm, nm, &mut scratch)
                .expect("2D-");
            emb.forward_into(&vec_w, &mut f_tmp, &mut scratch);
            let lm = simd_dot(&f_tmp, &vec_g);
            let fd = (lp - lm) / (2.0 * step);
            assert!((ana - fd).abs() < 1e-7 * fd.abs().max(1.0));
        }
        emb.update_hyperparams(alpha, rho, nugget, &mut scratch)
            .expect("restore");
    }

    #[test]
    fn stationary_kernel_eval_and_derivs_zero_underflow_never_produces_nan() {
        // P1-4 regression: all 5 StationaryKernel arms must short-circuit zero exponential
        // underflow (`phi == 0.0` / `exp(-s) == 0.0`) so `(+inf) * 0.0 = NaN` cannot occur in
        // `value`, `d_alpha`, or `d_rho` at large `r / rho` or tiny `rho`.
        let kernels = [
            StationaryKernel::Rbf,
            StationaryKernel::Matern32,
            StationaryKernel::Matern52,
            StationaryKernel::OrnsteinUhlenbeck,
            StationaryKernel::Periodic { period: 2.0 },
        ];
        // Include lags that are non-multiples of `period = 2.0` so `sin(pi * r / period) != 0`,
        // plus extreme `r / rho` ratios that overflow `u^2`, `s^2`, `u / rho`, and `1 / rho^2`.
        let extreme_cases = [
            (0.5_f64, 1.5_f64, 1e-200_f64),
            (1e10_f64, 1.5_f64, 1e-160_f64),
            (1e200_f64, 1.5_f64, 1e-200_f64),
            (1e160_f64, 1.5_f64, 1.0_f64),
            (0.5_f64, 1e200_f64, 1e-200_f64),
        ];
        for kernel in kernels {
            for &(r, alpha, rho) in &extreme_cases {
                let v = kernel.eval(r, alpha, rho);
                let ke = kernel.eval_with_derivs(r, alpha, rho);
                assert!(
                    !v.is_nan(),
                    "{kernel:?} eval({r:e}, {alpha:e}, {rho:e}) returned NaN"
                );
                assert!(
                    !ke.value.is_nan() && !ke.d_alpha.is_nan() && !ke.d_rho.is_nan(),
                    "{kernel:?} eval_with_derivs({r:e}, {alpha:e}, {rho:e}) returned NaN: {ke:?}"
                );
                // When `r = 0.5, rho = 1e-200` (all 5 kernels underflow exp to 0.0), exact 0.0.
                if (r - 0.5).abs() < 1e-12 && rho <= 1e-200 {
                    assert_eq!(v, 0.0, "{kernel:?} expected exact 0.0 value");
                    assert_eq!(ke.value, 0.0, "{kernel:?} expected exact 0.0 ke.value");
                    assert_eq!(ke.d_alpha, 0.0, "{kernel:?} expected exact 0.0 ke.d_alpha");
                    assert_eq!(ke.d_rho, 0.0, "{kernel:?} expected exact 0.0 ke.d_rho");
                }
            }
            // Normal finite regime must still agree with central finite differences.
            let (r, alpha, rho) = (0.7_f64, 1.3_f64, 0.8_f64);
            let ke = kernel.eval_with_derivs(r, alpha, rho);
            assert!((ke.value - kernel.eval(r, alpha, rho)).abs() < 1e-15);
            let eps = 1e-6;
            let fd_alpha =
                (kernel.eval(r, alpha + eps, rho) - kernel.eval(r, alpha - eps, rho)) / (2.0 * eps);
            let fd_rho =
                (kernel.eval(r, alpha, rho + eps) - kernel.eval(r, alpha, rho - eps)) / (2.0 * eps);
            assert!(
                (ke.d_alpha - fd_alpha).abs() < 1e-7,
                "{kernel:?} d_alpha mismatch: {} vs {fd_alpha}",
                ke.d_alpha
            );
            assert!(
                (ke.d_rho - fd_rho).abs() < 1e-7,
                "{kernel:?} d_rho mismatch: {} vs {fd_rho}",
                ke.d_rho
            );
        }

        // Periodic edge cases: `rho*rho` underflow at `r = 0.0` (`0.0 / 0.0 = NaN` if unguarded)
        // and `PI * r` overflow at `r = 1e308` (`sin(inf) = NaN` without modulo reduction).
        let p1 = StationaryKernel::Periodic { period: 1.0 };
        let v_zero_tiny_rho = p1.eval(0.0, 1.0, 1e-200);
        let ke_zero_tiny_rho = p1.eval_with_derivs(0.0, 1.0, 1e-200);
        assert_eq!(v_zero_tiny_rho, 1.0);
        assert_eq!(ke_zero_tiny_rho.value, 1.0);
        assert_eq!(ke_zero_tiny_rho.d_alpha, 2.0);
        assert_eq!(ke_zero_tiny_rho.d_rho, 0.0);

        let v_huge_r = p1.eval(1e308, 1.0, 1.0);
        let ke_huge_r = p1.eval_with_derivs(1e308, 1.0, 1.0);
        assert!(v_huge_r.is_finite());
        assert_eq!(v_huge_r, 1.0);
        assert_eq!(ke_huge_r.value, 1.0);
        assert_eq!(ke_huge_r.d_alpha, 2.0);
        assert_eq!(ke_huge_r.d_rho, 0.0);

        let p_tiny = StationaryKernel::Periodic { period: 1e-308 };
        let v_tiny_p = p_tiny.eval(1e308, 1.0, 1.0);
        let ke_tiny_p = p_tiny.eval_with_derivs(1e308, 1.0, 1.0);
        assert!(v_tiny_p.is_finite(), "expected finite eval, got {v_tiny_p}");
        assert!(
            ke_tiny_p.value.is_finite()
                && ke_tiny_p.d_alpha.is_finite()
                && ke_tiny_p.d_rho.is_finite(),
            "expected finite eval_with_derivs for tiny period, got {ke_tiny_p:?}"
        );
    }

    #[test]
    fn stationary_kernel_eval_with_derivs_tiny_alpha_and_rho_avoids_zero_times_inf() {
        // Tiny `alpha = 1e-200` (`a2 = alpha * alpha == 0.0`) paired with subnormal `rho = 1e-320`
        // (`d_phi_num / rho == +inf`): rescaled `(alpha / rho) * alpha * d_phi_num` avoids
        // `0.0 * inf = NaN` across all 5 kernel arms and returns exact finite non-negative `d_rho`.
        let tiny_kernels = [
            StationaryKernel::Rbf,
            StationaryKernel::Matern32,
            StationaryKernel::Matern52,
            StationaryKernel::OrnsteinUhlenbeck,
            StationaryKernel::Periodic { period: 1.0 },
        ];
        for kernel in tiny_kernels {
            let ke = kernel.eval_with_derivs(1e-320, 1e-200, 1e-320);
            assert!(
                ke.value.is_finite() && ke.value >= 0.0,
                "{kernel:?} tiny-alpha/rho value invalid: {ke:?}"
            );
            assert!(
                ke.d_alpha.is_finite() && ke.d_alpha >= 0.0,
                "{kernel:?} tiny-alpha/rho d_alpha invalid: {ke:?}"
            );
            assert!(
                ke.d_rho.is_finite() && ke.d_rho >= 0.0,
                "{kernel:?} tiny-alpha/rho d_rho invalid: {ke:?}"
            );
        }
        let ke_rbf_tiny = StationaryKernel::Rbf.eval_with_derivs(1e-320, 1e-200, 1e-320);
        let expected_rbf_d_rho = ((1e-200_f64 / 1e-320_f64) * 1e-200_f64) * (-0.5_f64).exp();
        assert!(
            (ke_rbf_tiny.d_rho - expected_rbf_d_rho).abs() <= 1e-12 * expected_rbf_d_rho,
            "Rbf tiny-alpha/rho d_rho mismatch: {} vs {expected_rbf_d_rho}",
            ke_rbf_tiny.d_rho
        );
        let ke_per_tiny =
            StationaryKernel::Periodic { period: 1.0 }.eval_with_derivs(1e-320, 1e-200, 1e-320);
        assert!(
            ke_per_tiny.d_rho.is_finite() && ke_per_tiny.d_rho > 0.0,
            "Periodic tiny-alpha/rho expected finite positive d_rho, got {ke_per_tiny:?}"
        );
    }
}

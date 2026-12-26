//! Rank 1 — exact symmetry-quotiented fundamental-domain inference.
//!
//! A finite group `G` of signed block-permutations acts on `R^d`. When the target
//! density `pi` is provably `G`-invariant, `R^d` (up to measure-zero chamber walls)
//! is the disjoint union of the `|G|` images of one fundamental domain
//! `F` (the canonical chamber), and sampling can be done exactly on the single
//! chamber `F` — which is unimodal up to genuine (non-symmetry) multimodality —
//! followed by an independent uniform pushforward `g_i ~ Unif(G)` per draw.
//! The pushforward restores `pi` *exactly* on the full space (pudding
//! `Phase3SymmetryNrpt.fundamental_domain_pushforward_exact`), and for every
//! `G`-invariant observable the pushforward adds exactly zero variance.
//!
//! Supported groups act on `H` contiguous blocks of equal length (hidden units
//! of a 1-hidden-layer network, mixture components, …) plus an untouched
//! remainder tail:
//! * [`SymmetryKind::SignFlipBlocks`] — per-block sign flips `u_h -> -u_h`
//!   (exact for odd-activation MLPs: flip `(w_in[h], b_in[h], w_out[:, h])`).
//! * [`SymmetryKind::PermutationBlocks`] — per-block permutations (identical
//!   hidden units / mixture components).
//! * [`SymmetryKind::Hyperoctahedral`] — the composed group
//!   `B_H = S_H ⋉ {±1}^H` (exact for 1-hidden-layer `tanh` MLPs).
//!
//! Every group element is a signed permutation, hence a linear isometry with
//! `|det J| = 1`: canonicalization, reflection, and pushforward are all exactly
//! measure preserving, and no Jacobian correction ever appears. There are no
//! tuned thresholds: the invariance tolerance is the first-order summation
//! error bound `(d + 1) * eps * max(1, |log pi|)`, invariance is checked on the
//! group's generators (sign flips and adjacent transpositions generate `G`)
//! at the supplied point *and* at seeded nondegenerate perturbations of it
//! (a supplied point on a fixed-point wall, e.g. `theta = 0` for a sign
//! flip, cannot by itself witness asymmetry), together with gradient
//! equivariance `grad(g.theta) == g.grad(theta)`. This runtime audit is a
//! **finite diagnostic, not a proof of global symmetry**: it can only refuse
//! a declared group that fails at the probed points, never certify
//! invariance everywhere. The chamber density is `|G| * pi` on `F` with
//! `log |G|` computed in closed form (see [`FundamentalDomainTarget`] for the
//! chamber-restricted semantics and [`FoldedDomainTarget`] for the folded
//! extension used as a leapfrog potential).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use numenomics_core::rng::{PhaseDomain, Substream};

use crate::error::VNextError;
use crate::laws::{KernelCostModel, optimal_warmup_length, select_width_and_kernel};
use crate::sampling::{StreamTag, stream};
use crate::target::Target;
use crate::tce::hmc::{DualAveraging, HMC_OPTIMAL_ACCEPT, MAX_ENERGY_ERROR};
use crate::tce::pathfinder::{
    PathfinderConfig, PathfinderResult, basin_mixture, multipath_basins, same_basin,
};
use crate::tce::proposal::{GaussianProposal, Proposal};
use crate::tce::stationary::{Convergence, convergence};
use crate::tce::{TceConfig, TceOutput, run_tce};

/// Shared strict evaluation-budget counter for the quotient drivers:
/// every value/gradient call on the wrapped target first reserves one
/// unit against `budget` (atomic CAS, so parallel chains can never
/// jointly overshoot); a call that cannot reserve returns `-inf`
/// without touching the inner target. The counter therefore equals the
/// number of inner-target calls actually made, across *all* phases
/// (invariance audit, reference fitting, warmup, production), and the
/// total never exceeds `budget`.
struct SharedBudgetTarget<'a> {
    inner: &'a dyn Target,
    used: &'a AtomicU64,
    budget: u64,
}

impl<'a> SharedBudgetTarget<'a> {
    fn new(inner: &'a dyn Target, used: &'a AtomicU64, budget: u64) -> Self {
        Self {
            inner,
            used,
            budget,
        }
    }

    fn used(&self) -> u64 {
        self.used.load(Ordering::Relaxed)
    }

    fn exhausted(&self) -> bool {
        self.used() >= self.budget
    }

    /// Reserve one evaluation; `false` when the budget is spent.
    fn try_take(&self) -> bool {
        let mut cur = self.used.load(Ordering::Relaxed);
        while cur < self.budget {
            match self.used.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return true,
                Err(next) => cur = next,
            }
        }
        false
    }
}

impl Target for SharedBudgetTarget<'_> {
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        if x.len() != self.inner.dim() || !self.try_take() {
            return f64::NEG_INFINITY;
        }
        let v = self.inner.log_density(x);
        if v.is_nan() { f64::NEG_INFINITY } else { v }
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        if x.len() != self.inner.dim() || grad.len() != x.len() || !self.try_take() {
            return f64::NEG_INFINITY;
        }
        let v = self.inner.log_density_grad(x, grad);
        if v.is_nan() || (v.is_finite() && grad.iter().any(|g| !g.is_finite())) {
            f64::NEG_INFINITY
        } else {
            v
        }
    }

    fn normalization(&self) -> numenomics_core::oracle::NormalizationProvenance {
        self.inner.normalization()
    }

    fn param_names(&self) -> Vec<String> {
        self.inner.param_names()
    }
}

/// Errors raised by the symmetry machinery.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum SymmetryError {
    /// Block layout does not fit the declared dimension.
    #[error("symmetry layout: {0}")]
    Layout(&'static str),
    /// A point or group element has the wrong length.
    #[error("symmetry dimension: expected {expected}, got {actual}")]
    Dimension {
        /// Expected length.
        expected: usize,
        /// Actual length.
        actual: usize,
    },
    /// A coordinate is NaN, so no canonical chamber exists.
    #[error("symmetry: NaN coordinate at index {0}")]
    NanCoordinate(usize),
    /// `pi` failed the runtime invariance check; the declared group is refused.
    #[error(
        "symmetry invariance refused: max |log pi(g.theta) - log pi(theta)| = {violation} \
         exceeds tolerance {tolerance} over {n_checked} group elements"
    )]
    InvarianceViolated {
        /// Largest observed violation.
        violation: f64,
        /// Derived tolerance that was exceeded.
        tolerance: f64,
        /// Number of group elements checked.
        n_checked: usize,
    },
    /// `pi` passed the density audit but its gradient is not equivariant:
    /// `grad(g.theta) != g.grad(theta)` at some probed point.
    #[error(
        "symmetry gradient-equivariance refused: max |grad(g.theta) - g.grad(theta)| = {violation} \
         exceeds tolerance {tolerance} over {n_checked} group elements"
    )]
    GradientInvarianceViolated {
        /// Largest observed gradient violation (sup-norm over coordinates).
        violation: f64,
        /// Derived tolerance that was exceeded.
        tolerance: f64,
        /// Number of group elements checked.
        n_checked: usize,
    },
}

/// Which signed-permutation group acts on the blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SymmetryKind {
    /// Per-block sign flips only: `{-1, +1}^H`.
    SignFlipBlocks,
    /// Per-block permutations only: `S_H`.
    PermutationBlocks,
    /// Composed hyperoctahedral group `S_H ⋉ {±1}^H` (`H! * 2^H` elements).
    Hyperoctahedral,
}

/// A signed block-permutation group element: block `i` of the image is
/// `signs[i] * (block perm[i])` of the source, remainder coordinates fixed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupElement {
    signs: Vec<i8>,
    perm: Vec<usize>,
}

impl GroupElement {
    /// Per-output-block signs (`+1` / `-1`).
    pub fn signs(&self) -> &[i8] {
        &self.signs
    }
    /// Source block index placed at each output position.
    pub fn perm(&self) -> &[usize] {
        &self.perm
    }
    /// Inverse element: applying `self` then `inverse` is the identity.
    #[must_use]
    pub fn inverse(&self) -> Self {
        let h = self.perm.len();
        let mut inv_signs = vec![1i8; h];
        let mut inv_perm = vec![0usize; h];
        for i in 0..h {
            inv_perm[self.perm[i]] = i;
            inv_signs[self.perm[i]] = self.signs[i];
        }
        Self {
            signs: inv_signs,
            perm: inv_perm,
        }
    }
    /// Whether this element is the identity.
    pub fn is_identity(&self) -> bool {
        self.signs.iter().all(|&s| s == 1) && self.perm.iter().enumerate().all(|(i, &p)| p == i)
    }
}

/// A finite signed block-permutation group on `R^dim`: `n_blocks` contiguous
/// blocks of length `block_dim`, with the remaining `dim - n_blocks*block_dim`
/// coordinates ("remainder", e.g. output-layer biases) fixed pointwise.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SymmetryGroup {
    dim: usize,
    block_dim: usize,
    n_blocks: usize,
    kind: SymmetryKind,
}

impl SymmetryGroup {
    /// Declared group; validates the block layout fits `dim`.
    ///
    /// # Errors
    ///
    /// Returns an error on invalid dimensions, layout, or non-finite inputs (see the error type).
    pub fn new(
        dim: usize,
        block_dim: usize,
        n_blocks: usize,
        kind: SymmetryKind,
    ) -> Result<Self, SymmetryError> {
        if block_dim == 0 || n_blocks == 0 {
            return Err(SymmetryError::Layout(
                "need block_dim >= 1 and n_blocks >= 1",
            ));
        }
        if n_blocks
            .checked_mul(block_dim)
            .is_none_or(|covered| covered > dim)
        {
            return Err(SymmetryError::Layout("n_blocks * block_dim exceeds dim"));
        }
        Ok(Self {
            dim,
            block_dim,
            n_blocks,
            kind,
        })
    }

    /// Sign-flip group `{-1,+1}^H` on `H` blocks of length `block_dim`.
    ///
    /// # Errors
    ///
    /// Returns an error on invalid dimensions, layout, or non-finite inputs (see the error type).
    pub fn sign_flip_blocks(
        dim: usize,
        block_dim: usize,
        n_blocks: usize,
    ) -> Result<Self, SymmetryError> {
        Self::new(dim, block_dim, n_blocks, SymmetryKind::SignFlipBlocks)
    }

    /// Permutation group `S_H` on `H` blocks of length `block_dim`.
    ///
    /// # Errors
    ///
    /// Returns an error on invalid dimensions, layout, or non-finite inputs (see the error type).
    pub fn permutation_blocks(
        dim: usize,
        block_dim: usize,
        n_blocks: usize,
    ) -> Result<Self, SymmetryError> {
        Self::new(dim, block_dim, n_blocks, SymmetryKind::PermutationBlocks)
    }

    /// Hyperoctahedral group `B_H = S_H ⋉ {±1}^H` on `H` blocks.
    ///
    /// # Errors
    ///
    /// Returns an error on invalid dimensions, layout, or non-finite inputs (see the error type).
    pub fn hyperoctahedral(
        dim: usize,
        block_dim: usize,
        n_blocks: usize,
    ) -> Result<Self, SymmetryError> {
        Self::new(dim, block_dim, n_blocks, SymmetryKind::Hyperoctahedral)
    }

    /// Ambient dimension.
    pub const fn dim(&self) -> usize {
        self.dim
    }
    /// Block length.
    pub const fn block_dim(&self) -> usize {
        self.block_dim
    }
    /// Number of blocks `H`.
    pub const fn n_blocks(&self) -> usize {
        self.n_blocks
    }
    /// Group kind.
    pub const fn kind(&self) -> SymmetryKind {
        self.kind
    }
    /// Whether sign flips are part of the group.
    pub const fn allows_signs(&self) -> bool {
        matches!(
            self.kind,
            SymmetryKind::SignFlipBlocks | SymmetryKind::Hyperoctahedral
        )
    }
    /// Whether block permutations are part of the group.
    pub const fn allows_permutation(&self) -> bool {
        matches!(
            self.kind,
            SymmetryKind::PermutationBlocks | SymmetryKind::Hyperoctahedral
        )
    }
    /// `ln |G|`: `H ln 2` for signs plus `ln(H!)` for permutations.
    pub fn log_order(&self) -> f64 {
        let mut v = 0.0;
        if self.allows_signs() {
            v += self.n_blocks as f64 * std::f64::consts::LN_2;
        }
        if self.allows_permutation() {
            v += (2..=self.n_blocks).map(|k| (k as f64).ln()).sum::<f64>();
        }
        v
    }
    /// Remainder coordinates count (`dim - H * block_dim`).
    pub const fn remainder_dim(&self) -> usize {
        self.dim - self.n_blocks * self.block_dim
    }

    /// Project a diagonal inverse mass onto the `G`-invariant diagonal
    /// metrics by averaging within each orbit of `G` on coordinates:
    /// when permutations are in the group, the entry for slot `j` of a
    /// block is identical across all `H` blocks (the arithmetic mean
    /// over the orbit, preserving positivity); remainder coordinates
    /// are fixed by every element and keep their own entry. Sign flips
    /// alone never move a coordinate, and every diagonal metric
    /// commutes with them (`S diag(m) Sᵀ = diag(m)` for diagonal `S`
    /// with `±1` entries), so no averaging is needed for sign-only
    /// groups.
    ///
    /// A reflected leapfrog step is reversible only when the inverse
    /// mass commutes with `G` (`G M⁻¹ Gᵀ = M⁻¹`): reflecting `(q, p)`
    /// across a permutation wall conjugates the drift by the wall's
    /// signed permutation, which undoes a non-invariant drift. The
    /// projection above is the averaged (hence invariant) metric.
    ///
    /// # Errors
    ///
    /// Returns an error on invalid dimensions, layout, or non-finite inputs (see the error type).
    pub fn invariant_inv_mass(&self, inv_mass: &[f64]) -> Result<Vec<f64>, SymmetryError> {
        if inv_mass.len() != self.dim {
            return Err(SymmetryError::Dimension {
                expected: self.dim,
                actual: inv_mass.len(),
            });
        }
        if !self.allows_permutation() {
            return Ok(inv_mass.to_vec());
        }
        let b = self.block_dim;
        let mut out = inv_mass.to_vec();
        for j in 0..b {
            let mean: f64 =
                (0..self.n_blocks).map(|h| inv_mass[h * b + j]).sum::<f64>() / self.n_blocks as f64;
            for h in 0..self.n_blocks {
                out[h * b + j] = mean;
            }
        }
        Ok(out)
    }

    /// The identity element.
    pub fn identity(&self) -> GroupElement {
        GroupElement {
            signs: vec![1; self.n_blocks],
            perm: (0..self.n_blocks).collect(),
        }
    }

    ///
    /// # Errors
    ///
    /// Returns an error on invalid dimensions, layout, or non-finite inputs (see the error type).
    fn check_point(&self, theta: &[f64]) -> Result<(), SymmetryError> {
        if theta.len() != self.dim {
            return Err(SymmetryError::Dimension {
                expected: self.dim,
                actual: theta.len(),
            });
        }
        if let Some(i) = theta.iter().position(|x| x.is_nan()) {
            return Err(SymmetryError::NanCoordinate(i));
        }
        Ok(())
    }

    ///
    /// # Errors
    ///
    /// Returns an error on invalid dimensions, layout, or non-finite inputs (see the error type).
    fn check_element(&self, g: &GroupElement) -> Result<(), SymmetryError> {
        if g.signs.len() != self.n_blocks || g.perm.len() != self.n_blocks {
            return Err(SymmetryError::Dimension {
                expected: self.n_blocks,
                actual: g.perm.len(),
            });
        }
        if g.signs.iter().any(|&s| s != 1 && s != -1) {
            return Err(SymmetryError::Layout("signs must be +1 or -1"));
        }
        let mut seen = vec![false; self.n_blocks];
        for &p in &g.perm {
            if p >= self.n_blocks || seen[p] {
                return Err(SymmetryError::Layout("perm is not a permutation of blocks"));
            }
            seen[p] = true;
        }
        Ok(())
    }

    /// Apply a pre-validated `(signs, perm)` signed permutation to `theta`.
    fn apply_slices(
        &self,
        theta: &[f64],
        signs: &[i8],
        perm: &[usize],
    ) -> Result<Vec<f64>, SymmetryError> {
        self.check_point(theta)?;
        let b = self.block_dim;
        let mut out = vec![0.0; self.dim];
        for i in 0..self.n_blocks {
            let s = f64::from(signs[i]);
            let src = perm[i] * b;
            out[i * b..(i + 1) * b]
                .iter_mut()
                .zip(&theta[src..src + b])
                .for_each(|(o, &x)| *o = s * x);
        }
        let covered = self.n_blocks * b;
        out[covered..].copy_from_slice(&theta[covered..]);
        Ok(out)
    }

    /// Apply `g` to `theta`: signed block permutation, remainder fixed.
    /// `|det J| = 1` exactly (signs and shuffling are exact in floating point).
    ///
    /// # Errors
    ///
    /// Returns an error on invalid dimensions, layout, or non-finite inputs (see the error type).
    pub fn apply(&self, theta: &[f64], g: &GroupElement) -> Result<Vec<f64>, SymmetryError> {
        self.check_point(theta)?;
        self.check_element(g)?;
        self.apply_slices(theta, &g.signs, &g.perm)
    }

    /// Fill caller-provided `signs` and `perm` buffers (each of length `n_blocks`)
    /// with a uniform random group element from `rng` (zero heap allocation).
    fn random_element_into(&self, rng: &mut Substream, signs: &mut [i8], perm: &mut [usize]) {
        let h = self.n_blocks;
        if self.allows_signs() {
            for s in signs.iter_mut() {
                *s = if rng.uniform_f64_half_open() < 0.5 {
                    -1
                } else {
                    1
                };
            }
        } else {
            signs.fill(1);
        }
        for (i, slot) in perm.iter_mut().enumerate() {
            *slot = i;
        }
        if self.allows_permutation() {
            for i in (1..h).rev() {
                let j = bounded_uniform(rng, (i + 1) as u64) as usize;
                perm.swap(i, j);
            }
        }
    }

    /// Uniform random group element from `rng` (Fisher–Yates over blocks
    /// with exact `u64` Lemire bounded draws, fair sign coins, restricted to
    /// the declared kind).
    pub fn random_element(&self, rng: &mut Substream) -> GroupElement {
        let h = self.n_blocks;
        let signs = if self.allows_signs() {
            (0..h)
                .map(|_| {
                    if rng.uniform_f64_half_open() < 0.5 {
                        -1
                    } else {
                        1
                    }
                })
                .collect()
        } else {
            vec![1; h]
        };
        let mut perm: Vec<usize> = (0..h).collect();
        if self.allows_permutation() {
            for i in (1..h).rev() {
                // Exact Fisher–Yates: `j` uniform on `0..=i` via Lemire's
                // `u64` bounded sampling, never a 53-bit float scaling
                // (which would make the `i + 1` outcomes unequal).
                let j = bounded_uniform(rng, (i + 1) as u64) as usize;
                perm.swap(i, j);
            }
        }
        GroupElement { signs, perm }
    }

    /// Group generators: one sign flip per block and one adjacent
    /// transposition per neighbouring pair (restricted to the declared kind).
    /// Invariance under the generators implies invariance under all of `G`.
    pub fn generators(&self) -> Vec<GroupElement> {
        let mut out = Vec::new();
        if self.allows_signs() {
            for h in 0..self.n_blocks {
                let mut signs = vec![1i8; self.n_blocks];
                signs[h] = -1;
                out.push(GroupElement {
                    signs,
                    perm: (0..self.n_blocks).collect(),
                });
            }
        }
        if self.allows_permutation() {
            for h in 0..self.n_blocks.saturating_sub(1) {
                let mut perm: Vec<usize> = (0..self.n_blocks).collect();
                perm.swap(h, h + 1);
                out.push(GroupElement {
                    signs: vec![1; self.n_blocks],
                    perm,
                });
            }
        }
        out
    }

    /// Canonical chamber representative and the element realizing it:
    /// `apply(theta, g) == theta_canon` with `theta_canon` in `F`, where `F`
    /// is defined by (a) the first nonzero coordinate of every block is
    /// positive (sign gauge, when signs are in the group) and (b) blocks are
    /// in nondecreasing lexicographic order (when permutations are).
    /// Walls (zero blocks, tied blocks) have Lebesgue measure zero.
    ///
    /// # Errors
    ///
    /// Returns an error on invalid dimensions, layout, or non-finite inputs (see the error type).
    pub fn canonicalize(&self, theta: &[f64]) -> Result<(Vec<f64>, GroupElement), SymmetryError> {
        self.check_point(theta)?;
        let b = self.block_dim;
        let h = self.n_blocks;
        // Sign gauge per block: flip iff the first nonzero coordinate is < 0.
        // No per-block copies: gauged values are compared and written through
        // the per-block sign, which is exact in floating point (`|s| = 1`).
        let mut signs = vec![1i8; h];
        for blk in 0..h {
            let src = &theta[blk * b..(blk + 1) * b];
            let first_nonzero = src.iter().find(|&&x| x != 0.0);
            if self.allows_signs() && first_nonzero.is_some_and(|&x| x < 0.0) {
                signs[blk] = -1;
            }
        }
        // Sort blocks lexicographically by their gauged values.
        let mut order: Vec<usize> = (0..h).collect();
        if self.allows_permutation() {
            order.sort_by(|&a, &c| {
                compare_blocks_signed(
                    &theta[a * b..(a + 1) * b],
                    f64::from(signs[a]),
                    &theta[c * b..(c + 1) * b],
                    f64::from(signs[c]),
                )
            });
        }
        let mut out = vec![0.0; self.dim];
        let mut canon_signs = vec![1i8; h];
        for (i, &src_blk) in order.iter().enumerate() {
            let s = f64::from(signs[src_blk]);
            out[i * b..(i + 1) * b]
                .iter_mut()
                .zip(&theta[src_blk * b..(src_blk + 1) * b])
                .for_each(|(o, &x)| *o = s * x);
            canon_signs[i] = signs[src_blk];
        }
        let covered = h * b;
        out[covered..].copy_from_slice(&theta[covered..]);
        Ok((
            out,
            GroupElement {
                signs: canon_signs,
                perm: order,
            },
        ))
    }

    /// Zero-allocation fast canonicality test: returns `true` iff `theta` has valid
    /// length, no NaN coordinates, satisfies the block sign gauge (if signs are allowed),
    /// and has lexicographically nondecreasing blocks (if permutations are allowed).
    /// Whenever this returns `true`, `canonicalize(theta)` is guaranteed to be the
    /// identity (by idempotence of `canonicalize`).
    fn is_canonical_fast(&self, theta: &[f64]) -> bool {
        if theta.len() != self.dim || theta.iter().any(|x| x.is_nan()) {
            return false;
        }
        let b = self.block_dim;
        let h = self.n_blocks;
        if self.allows_signs() {
            for blk in 0..h {
                let src = &theta[blk * b..(blk + 1) * b];
                if src.iter().find(|&&x| x != 0.0).is_some_and(|&x| x < 0.0) {
                    return false;
                }
            }
        }
        if self.allows_permutation() {
            for blk in 0..h.saturating_sub(1) {
                let a = &theta[blk * b..(blk + 1) * b];
                let c = &theta[(blk + 1) * b..(blk + 2) * b];
                if compare_blocks_signed(a, 1.0, c, 1.0) == core::cmp::Ordering::Greater {
                    return false;
                }
            }
        }
        true
    }

    /// Single-pass canonicality check that also validates length and rejects NaN.
    fn check_canonical_fast(&self, theta: &[f64]) -> Result<bool, SymmetryError> {
        self.check_point(theta)?;
        let b = self.block_dim;
        let h = self.n_blocks;
        if self.allows_signs() {
            for blk in 0..h {
                let src = &theta[blk * b..(blk + 1) * b];
                if src.iter().find(|&&x| x != 0.0).is_some_and(|&x| x < 0.0) {
                    return Ok(false);
                }
            }
        }
        if self.allows_permutation() {
            for blk in 0..h.saturating_sub(1) {
                let a = &theta[blk * b..(blk + 1) * b];
                let c = &theta[(blk + 1) * b..(blk + 2) * b];
                if compare_blocks_signed(a, 1.0, c, 1.0) == core::cmp::Ordering::Greater {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    /// In-place reflection of `(q, p)` into the canonical chamber `F` using caller-provided
    /// scratch buffers (zero heap allocations). Returns immediately without touching scratch
    /// buffers when `q` is already canonical.
    fn reflect_in_place(
        &self,
        q: &mut [f64],
        p: &mut [f64],
        q_buf: &mut [f64],
        p_buf: &mut [f64],
        signs: &mut [i8],
        order: &mut [usize],
    ) -> Result<(), SymmetryError> {
        if self.check_canonical_fast(q)? {
            return Ok(());
        }
        let b = self.block_dim;
        let h = self.n_blocks;
        for blk in 0..h {
            let src = &q[blk * b..(blk + 1) * b];
            let first_nonzero = src.iter().find(|&&x| x != 0.0);
            signs[blk] = if self.allows_signs() && first_nonzero.is_some_and(|&x| x < 0.0) {
                -1
            } else {
                1
            };
        }
        for (i, slot) in order.iter_mut().enumerate() {
            *slot = i;
        }
        if self.allows_permutation() {
            order.sort_by(|&a, &c| {
                compare_blocks_signed(
                    &q[a * b..(a + 1) * b],
                    f64::from(signs[a]),
                    &q[c * b..(c + 1) * b],
                    f64::from(signs[c]),
                )
            });
        }
        for (i, &src_blk) in order.iter().enumerate() {
            let s = f64::from(signs[src_blk]);
            let src = src_blk * b;
            let dst = i * b;
            for j in 0..b {
                q_buf[dst + j] = s * q[src + j];
                p_buf[dst + j] = s * p[src + j];
            }
        }
        let covered = h * b;
        q[..covered].copy_from_slice(&q_buf[..covered]);
        p[..covered].copy_from_slice(&p_buf[..covered]);
        Ok(())
    }

    /// Whether `theta` already lies in the canonical chamber `F`.
    ///
    /// # Errors
    ///
    /// Returns an error on invalid dimensions, layout, or non-finite inputs (see the error type).
    pub fn is_canonical(&self, theta: &[f64]) -> Result<bool, SymmetryError> {
        self.check_point(theta)?;
        Ok(self.is_canonical_fast(theta))
    }

    /// Runtime invariance audit: checks `|log pi(g.theta) - log pi(theta)|`
    /// and gradient equivariance `grad(g.theta) == g.grad(theta)` (the
    /// action of the orthogonal signed permutation `g` on the gradient) for
    /// every generator and one seeded random element per block, *refuses*
    /// (returns [`SymmetryError::InvarianceViolated`] /
    /// [`SymmetryError::GradientInvarianceViolated`]) if any violation
    /// exceeds the summation-error tolerance
    /// `(d + 1) * eps * max(1, |log pi(theta)|)`. A declared group is never
    /// trusted on faith. Both points outside the support (`-inf`) agree,
    /// and the gradient comparison is skipped there (the gradient of a
    /// zero density off-support is meaningless).
    ///
    /// The supplied `theta` is never audited alone: a point on a fixed-point
    /// wall (e.g. `theta = 0` for a sign flip, or tied blocks for a
    /// permutation) is fixed by the very generators being tested, so an
    /// asymmetric target such as `N(1, 1)` at `theta = [0.0]` would spuriously
    /// pass. The audit therefore also probes [`INVARIANCE_PERTURBATIONS`]
    /// deterministic seeded unit-scale Gaussian perturbations of `theta`,
    /// de-degenerated so every coordinate is nonzero and all coordinates are
    /// pairwise distinct (no block can be zero or tied, hence no generator
    /// fixes a perturbation). This is a **finite diagnostic audit, not a
    /// proof of global symmetry**: passing certifies invariance only at the
    /// probed points; the caller remains responsible for the mathematical
    /// claim that the declared group is a symmetry of the target.
    ///
    /// # Errors
    ///
    /// Returns an error on invalid dimensions, layout, or non-finite inputs (see the error type).
    pub fn verify_invariance(
        &self,
        target: &dyn Target,
        theta: &[f64],
        seed: u64,
    ) -> Result<InvarianceReport, SymmetryError> {
        self.check_point(theta)?;
        if target.dim() != self.dim {
            return Err(SymmetryError::Dimension {
                expected: self.dim,
                actual: target.dim(),
            });
        }
        let mut probes = self.generators();
        let mut rng = stream(seed, PhaseDomain::Production, 0, StreamTag::Kernel, 0);
        for _ in 0..self.n_blocks {
            probes.push(self.random_element(&mut rng));
        }
        // Probe points: the supplied point plus seeded nondegenerate
        // perturbations (unit-scale Gaussian, forced nonzero/distinct).
        let mut points: Vec<Vec<f64>> = vec![theta.to_vec()];
        for _ in 0..INVARIANCE_PERTURBATIONS {
            let mut p: Vec<f64> = theta.iter().map(|&t| t + rng.normal_f64()).collect();
            for i in 0..p.len() {
                if p[i] == 0.0 {
                    p[i] = 0.37 * (i + 1) as f64;
                }
                // Force pairwise-distinct coordinates (measure-zero event
                // under the Gaussian draw, enforced for every seed).
                for j in 0..i {
                    if p[i].to_bits() == p[j].to_bits() {
                        p[i] += 0.5 + 0.25 * j as f64;
                    }
                }
                if p[i] == 0.0 {
                    p[i] = 0.37 * (i + 1) as f64;
                }
            }
            points.push(p);
        }
        let mut max_violation = 0.0f64;
        let mut worst_tolerance = 0.0f64;
        let mut n_checked = 0usize;
        let d = self.dim;
        let mut grad_base = vec![0.0; d];
        let mut grad_moved = vec![0.0; d];
        for point in &points {
            let base = target.log_density(point);
            let scale = if base.is_finite() {
                base.abs().max(1.0)
            } else {
                1.0
            };
            let tolerance = (d + 1) as f64 * f64::EPSILON * scale;
            let grad_ok =
                base.is_finite() && target.log_density_grad(point, &mut grad_base).is_finite();
            let grad_scale = if grad_ok {
                grad_base.iter().fold(1.0f64, |a, &g| a.max(g.abs()))
            } else {
                1.0
            };
            for g in &probes {
                let moved = self.apply(point, g)?;
                let v = target.log_density(&moved);
                let violation = match (base.is_finite(), v.is_finite()) {
                    (true, true) => (v - base).abs(),
                    (false, false) => 0.0,
                    _ => f64::INFINITY,
                };
                max_violation = max_violation.max(violation);
                worst_tolerance = worst_tolerance.max(tolerance);
                n_checked += 1;
                if violation > tolerance {
                    return Err(SymmetryError::InvarianceViolated {
                        violation,
                        tolerance,
                        n_checked,
                    });
                }
                // Gradient equivariance: grad(g.point) == g.grad(point).
                if grad_ok && v.is_finite() {
                    let expected = self.apply(&grad_base, g)?;
                    let gv = target.log_density_grad(&moved, &mut grad_moved);
                    if gv.is_finite() {
                        let gscale = grad_scale
                            .max(expected.iter().fold(0.0f64, |a, &e| a.max(e.abs())))
                            .max(grad_moved.iter().fold(0.0f64, |a, &e| a.max(e.abs())));
                        let gtol = 64.0 * (d + 1) as f64 * f64::EPSILON * gscale.max(1.0);
                        let gviol = expected
                            .iter()
                            .zip(&grad_moved)
                            .map(|(&e, &a)| (a - e).abs())
                            .fold(0.0f64, f64::max);
                        if gviol > gtol {
                            return Err(SymmetryError::GradientInvarianceViolated {
                                violation: gviol,
                                tolerance: gtol,
                                n_checked,
                            });
                        }
                    }
                }
            }
        }
        Ok(InvarianceReport {
            max_violation,
            tolerance: worst_tolerance,
            n_checked,
        })
    }

    /// Push a covariance through `g`: returns `S cov Sᵀ` (row-major)
    /// for the signed permutation `S = apply(·, g)`, so a Gaussian
    /// `N(mu, cov)` maps to `N(g.mu, S cov Sᵀ)` exactly. Used to carry a
    /// folded-space reference Gaussian into the chamber `F`.
    ///
    /// # Errors
    ///
    /// Returns an error on invalid dimensions, layout, or non-finite inputs (see the error type).
    pub fn transform_covariance(
        &self,
        cov: &[f64],
        g: &GroupElement,
    ) -> Result<Vec<f64>, SymmetryError> {
        self.check_element(g)?;
        if cov.len() != self.dim * self.dim {
            return Err(SymmetryError::Dimension {
                expected: self.dim * self.dim,
                actual: cov.len(),
            });
        }
        let b = self.block_dim;
        let covered = self.n_blocks * b;
        // dst index -> (src index, sign) under S.
        let mut src = vec![0usize; self.dim];
        let mut sign = vec![1.0f64; self.dim];
        for i in 0..self.n_blocks {
            for j in 0..b {
                src[i * b + j] = g.perm[i] * b + j;
                sign[i * b + j] = f64::from(g.signs[i]);
            }
        }
        for k in covered..self.dim {
            src[k] = k;
        }
        let d = self.dim;
        let mut out = vec![0.0; d * d];
        for a in 0..d {
            for c in 0..d {
                out[a * d + c] = sign[a] * sign[c] * cov[src[a] * d + src[c]];
            }
        }
        Ok(out)
    }

    /// Reflect `(q, p)` into the chamber: apply the canonicalizing element
    /// `g(q)` to both position and momentum. This is the exact billiard
    /// reflection across chamber walls composed into one signed permutation:
    /// symplectic, volume preserving (`|det J| = 1`), energy preserving for
    /// any `G`-invariant potential, and the identity on `F` itself. On
    /// chamber walls `g(q)` is not unique (any stabilizer element also
    /// canonicalizes `q`); the deterministic tie-breaking of
    /// [`Self::canonicalize`] picks one representative, so boundary
    /// reflection is defined up to that choice — a measure-zero set of
    /// states (see [`reflected_leapfrog_step`]).
    ///
    /// # Errors
    ///
    /// Returns an error on invalid dimensions, layout, or non-finite inputs (see the error type).
    pub fn reflect_position_momentum(
        &self,
        q: &[f64],
        p: &[f64],
    ) -> Result<(Vec<f64>, Vec<f64>, GroupElement), SymmetryError> {
        if p.len() != self.dim {
            return Err(SymmetryError::Dimension {
                expected: self.dim,
                actual: p.len(),
            });
        }
        let (qc, g) = self.canonicalize(q)?;
        let pc = self.apply(p, &g)?;
        Ok((qc, pc, g))
    }

    /// Exact full-space recovery: apply an independent `g_i ~ Unif(G)`
    /// (seeded per draw index, so the result is batching-order stable) to
    /// every draw from `F`. The output is distributed exactly as `pi` on the
    /// full space whenever the input is distributed as `|G| * pi` on `F`.
    ///
    /// Uses [`crate::par::par_map`] with per-draw Philox substreams, preserving
    /// bit-exact parity with serial evaluation.
    ///
    /// # Errors
    ///
    /// Returns an error on invalid dimensions, layout, or non-finite inputs (see the error type).
    pub fn pushforward_uniform_group(
        &self,
        draws_in_f: &[Vec<f64>],
        seed: u64,
    ) -> Result<Vec<Vec<f64>>, SymmetryError> {
        const CHUNK: usize = 128;
        let n = draws_in_f.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let n_chunks = n.div_ceil(CHUNK);
        let chunks: Result<Vec<Vec<Vec<f64>>>, SymmetryError> =
            crate::par::par_map(n_chunks, |c| {
                let start = c * CHUNK;
                let end = (start + CHUNK).min(n);
                let mut signs = vec![1i8; self.n_blocks];
                let mut perm = vec![0usize; self.n_blocks];
                let mut local = Vec::with_capacity(end - start);
                for i in start..end {
                    let mut rng = stream(
                        seed,
                        PhaseDomain::Production,
                        i as u64,
                        StreamTag::Kernel,
                        0,
                    );
                    self.random_element_into(&mut rng, &mut signs, &mut perm);
                    local.push(self.apply_slices(&draws_in_f[i], &signs, &perm)?);
                }
                Ok(local)
            })
            .into_iter()
            .collect();
        let chunks = chunks?;
        let mut out = Vec::with_capacity(n);
        for chunk in chunks {
            out.extend(chunk);
        }
        Ok(out)
    }

    /// Exact full-space recovery for chain-structured draws `[chain][draw]`:
    /// chain `c` is pushed forward with the per-draw streams seeded from
    /// `seed + c + 1`, so chains do not share one group-element sequence.
    /// `G`-invariant observables (e.g. function-space predictions) are
    /// unchanged draw-by-draw.
    ///
    /// # Errors
    ///
    /// Returns an error on invalid dimensions, layout, or non-finite inputs (see the error type).
    pub fn pushforward_uniform_group_chains(
        &self,
        chains_in_f: &[Vec<Vec<f64>>],
        seed: u64,
    ) -> Result<Vec<Vec<Vec<f64>>>, SymmetryError> {
        let mut out = Vec::with_capacity(chains_in_f.len());
        for (c, chain) in chains_in_f.iter().enumerate() {
            out.push(self.pushforward_uniform_group(chain, seed.wrapping_add(c as u64 + 1))?);
        }
        Ok(out)
    }
}

/// Exact uniform draw on `0..bound` (`bound >= 1`) by Lemire's nearly-divisionless
/// method: form the 128-bit product `x * bound` of a full `u64` word `x`, take
/// the high word as the result, and reject/redraw only in the rare low-word
/// window `l < bound.wrapping_neg() % bound` that would bias the outcome.
/// Every outcome is exactly equiprobable (unlike scaling a 53-bit `f64`, whose
/// rounded bins cannot be exactly equal when `bound` does not divide `2^53`).
fn bounded_uniform(rng: &mut Substream, bound: u64) -> u64 {
    debug_assert!(bound >= 1);
    let mut product = u128::from(rng.next_u64()) * u128::from(bound);
    let mut low = product as u64;
    if low < bound {
        let threshold = bound.wrapping_neg() % bound;
        while low < threshold {
            product = u128::from(rng.next_u64()) * u128::from(bound);
            low = product as u64;
        }
    }
    (product >> 64) as u64
}

/// Number of seeded nondegenerate perturbations probed (in addition to the
/// supplied point) by [`SymmetryGroup::verify_invariance`].
const INVARIANCE_PERTURBATIONS: usize = 8;

fn compare_blocks_signed(a: &[f64], sa: f64, b: &[f64], sb: f64) -> core::cmp::Ordering {
    for (&x, &y) in a.iter().zip(b) {
        let ord = (sa * x)
            .partial_cmp(&(sb * y))
            .unwrap_or(core::cmp::Ordering::Equal);
        if ord != core::cmp::Ordering::Equal {
            return ord;
        }
    }
    core::cmp::Ordering::Equal
}

/// Outcome of a passed [`SymmetryGroup::verify_invariance`] audit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InvarianceReport {
    /// Largest `|log pi(g.theta) - log pi(theta)|` observed.
    pub max_violation: f64,
    /// Derived tolerance that was not exceeded.
    pub tolerance: f64,
    /// Group elements checked across all probe points (generators plus
    /// seeded random elements, at the supplied point and at each seeded
    /// perturbation).
    pub n_checked: usize,
}

/// The chamber-restricted target: `pi_F(theta) = |G| * pi(theta)` for
/// `theta` in the canonical chamber `F`, and `-inf` (zero density) outside
/// `F`. This is a density *on `F`* viewed as a [`Target`] on `R^d` with
/// support `F`: because `pi` is `G`-invariant, `R^d` is (up to the
/// measure-zero chamber walls) the disjoint union of the `|G|` images of
/// `F`, each carrying mass `1/|G|` under `pi`, so `∫_F |G| pi = 1` —
/// adding `+ ln|G|` strictly inside `F` makes the normalization exactly
/// the inner target's (an `Exact` inner target stays `Exact`; see the
/// unit test integrating `2 phi` over `[0, inf)` for the sign-flip group).
/// Outside `F` the density is `-inf` and the gradient is `-inf` with a
/// zeroed gradient buffer (the chamber law has no density there; wall
/// points themselves are Lebesgue measure zero and carry the formula
/// value, but no gradient is claimed on the walls). For the everywhere-
/// defined folded extension (constant on chambers) use
/// [`FoldedDomainTarget`] instead — it is a leapfrog potential, not the
/// chamber law, and its normalization is downgraded accordingly.
pub struct FundamentalDomainTarget<'a> {
    inner: &'a dyn Target,
    group: &'a SymmetryGroup,
}

impl core::fmt::Debug for FundamentalDomainTarget<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("FundamentalDomainTarget")
            .field("dim", &self.inner.dim())
            .finish_non_exhaustive()
    }
}

impl<'a> FundamentalDomainTarget<'a> {
    /// Wrap `inner` without an invariance audit (the caller must have run
    /// [`SymmetryGroup::verify_invariance`] or [`Self::verified`]).
    pub const fn new(inner: &'a dyn Target, group: &'a SymmetryGroup) -> Self {
        Self { inner, group }
    }

    /// Wrap `inner` only after the runtime invariance audit passes at
    /// `theta`; refuses otherwise.
    ///
    /// # Errors
    ///
    /// Returns an error on invalid dimensions, layout, or non-finite inputs (see the error type).
    pub fn verified(
        inner: &'a dyn Target,
        group: &'a SymmetryGroup,
        theta: &[f64],
        seed: u64,
    ) -> Result<Self, SymmetryError> {
        group.verify_invariance(inner, theta, seed)?;
        Ok(Self { inner, group })
    }

    /// The declared group.
    pub const fn group(&self) -> &'a SymmetryGroup {
        self.group
    }
}

impl Target for FundamentalDomainTarget<'_> {
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        if !self.group.is_canonical_fast(x) {
            return f64::NEG_INFINITY;
        }
        let v = self.inner.log_density(x);
        if v.is_finite() {
            v + self.group.log_order()
        } else {
            v
        }
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        if grad.len() != self.dim() || !self.group.is_canonical_fast(x) {
            if grad.len() == self.dim() {
                grad.fill(0.0);
            }
            return f64::NEG_INFINITY;
        }
        let v = self.inner.log_density_grad(x, grad);
        if v.is_finite() {
            v + self.group.log_order()
        } else {
            v
        }
    }

    /// Normalization provenance: the `+ ln|G|` inside `F` exactly offsets
    /// the `1/|G|` chamber mass of a `G`-invariant `pi`, so the chamber
    /// law inherits the inner target's provenance verbatim (`Exact`
    /// included) — provided the caller audited invariance (see
    /// [`Self::verified`]).
    fn normalization(&self) -> numenomics_core::oracle::NormalizationProvenance {
        self.inner.normalization()
    }

    fn param_names(&self) -> Vec<String> {
        self.inner.param_names()
    }
}

/// The folded extension: `pi_fold(theta) = |G| * pi(canon(theta))` defined
/// on *all* of `R^d`, constant on chambers. This is **not** a normalized
/// law on `R^d` (it integrates to `|G|` over the full space when `pi` is
/// normalized): it exists purely as the smooth (a.e.) leapfrog potential
/// behind [`reflected_leapfrog_step`], whose gradient is the exact
/// pullback through the canonicalizing signed permutation. Its
/// normalization therefore downgrades `Exact` to `Unnormalized` (every
/// other provenance is preserved, since `|G|` is a known constant).
pub struct FoldedDomainTarget<'a> {
    inner: &'a dyn Target,
    group: &'a SymmetryGroup,
}

impl core::fmt::Debug for FoldedDomainTarget<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("FoldedDomainTarget")
            .field("dim", &self.inner.dim())
            .finish_non_exhaustive()
    }
}

impl<'a> FoldedDomainTarget<'a> {
    /// Wrap `inner` (the caller must have audited `G`-invariance, as for
    /// [`FundamentalDomainTarget::new`]).
    pub const fn new(inner: &'a dyn Target, group: &'a SymmetryGroup) -> Self {
        Self { inner, group }
    }

    /// The declared group.
    pub const fn group(&self) -> &'a SymmetryGroup {
        self.group
    }
}

impl Target for FoldedDomainTarget<'_> {
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        if x.len() != self.dim() {
            return f64::NEG_INFINITY;
        }
        if self.group.is_canonical_fast(x) {
            let v = self.inner.log_density(x);
            return if v.is_finite() {
                v + self.group.log_order()
            } else {
                v
            };
        }
        match self.group.canonicalize(x) {
            Ok((canon, _)) => {
                let v = self.inner.log_density(&canon);
                if v.is_finite() {
                    v + self.group.log_order()
                } else {
                    v
                }
            }
            Err(_) => f64::NEG_INFINITY,
        }
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        if x.len() != self.dim() || grad.len() != x.len() {
            return f64::NEG_INFINITY;
        }
        if self.group.is_canonical_fast(x) {
            let v = self.inner.log_density_grad(x, grad);
            return if v.is_finite() {
                v + self.group.log_order()
            } else {
                v
            };
        }
        let Ok((canon, g)) = self.group.canonicalize(x) else {
            grad.fill(0.0);
            return f64::NEG_INFINITY;
        };
        let b = self.group.block_dim();
        let mut grad_canon = vec![0.0; x.len()];
        let v = self.inner.log_density_grad(&canon, &mut grad_canon);
        if !v.is_finite() {
            return v;
        }
        // Pullback: grad_x[perm[i] block] = signs[i] * grad_canon[i block].
        grad.fill(0.0);
        for i in 0..self.group.n_blocks() {
            let s = f64::from(g.signs[i]);
            let dst = g.perm[i] * b;
            for j in 0..b {
                grad[dst + j] = s * grad_canon[i * b + j];
            }
        }
        let covered = self.group.n_blocks() * b;
        grad[covered..].copy_from_slice(&grad_canon[covered..]);
        v + self.group.log_order()
    }

    fn normalization(&self) -> numenomics_core::oracle::NormalizationProvenance {
        use numenomics_core::oracle::NormalizationProvenance;
        match self.inner.normalization() {
            // The folded density integrates to `|G|`, not 1, over `R^d`.
            NormalizationProvenance::Exact => NormalizationProvenance::Unnormalized,
            other => other,
        }
    }

    fn param_names(&self) -> Vec<String> {
        self.inner.param_names()
    }
}

/// One kick–drift–kick leapfrog step for the folded chamber target with an
/// exact wall reflection after the drift: the drift may cross chamber walls,
/// and the composed signed-permutation reflection of `(q, p)` folds the
/// trajectory back into `F`. The map is volume preserving and, on `F`,
/// time-reversible: with `rev(q, p) = (q, -p)`,
/// `rev(step(rev(step(q, p)))) == (q, p)` (the reflected leapfrog is the
/// ordinary leapfrog of the `G`-invariant folded potential, conjugated by
/// the chamber projection). `eps` is the caller-supplied step size.
///
/// Reversibility is a statement about *interior* states, i.e. it holds
/// almost everywhere (Lebesgue-a.e.): it is exact whenever `q` lies in the
/// interior of `F` and the drifted point does not land exactly on a chamber
/// wall (a zero block for sign flips, tied blocks for permutations). On a
/// wall the canonicalizing element is not unique (the stabilizer of `q` is
/// nontrivial), so the folded map sends the boundary representative to
/// another representative of the same boundary equivalence class and raw
/// two-sided equality `rev(step(rev(step(q, p)))) == (q, p)` can fail by a
/// nontrivial stabilizer element. Wall states have Lebesgue measure zero, so
/// this does not affect the invariant measure or detailed balance of the kernel.
///
/// # Errors
///
/// Returns an error on invalid dimensions, layout, or non-finite inputs (see the error type).
pub fn reflected_leapfrog_step(
    group: &SymmetryGroup,
    target: &dyn Target,
    q: &[f64],
    p: &[f64],
    eps: f64,
) -> Result<(Vec<f64>, Vec<f64>), SymmetryError> {
    let inv_mass = vec![1.0; q.len()];
    reflected_leapfrog_step_metric(group, target, q, p, eps, &inv_mass)
}

/// [`reflected_leapfrog_step`] with a diagonal inverse mass: the drift is
/// `q += eps * inv_mass * p_half`. The reflection still applies the
/// canonicalizing signed permutation to both `q` and `p`; volume
/// preservation and reversibility (a.e.) require the inverse mass to
/// commute with `G` (`G M⁻¹ Gᵀ = M⁻¹`), so `inv_mass` is first projected
/// onto the `G`-invariant diagonal metrics by orbit averaging (see
/// [`SymmetryGroup::invariant_inv_mass`]): a non-invariant entry is
/// replaced by its orbit mean before the drift, which is exactly the
/// metric for which reflecting `(q, p)` across a wall is reversible.
/// With the invariant metric the kinetic energy
/// `pᵀ diag(inv_mass) p / 2` is also preserved by the reflection itself.
///
/// # Errors
///
/// Returns an error on invalid dimensions, layout, or non-finite inputs (see the error type).
pub fn reflected_leapfrog_step_metric(
    group: &SymmetryGroup,
    target: &dyn Target,
    q: &[f64],
    p: &[f64],
    eps: f64,
    inv_mass: &[f64],
) -> Result<(Vec<f64>, Vec<f64>), SymmetryError> {
    if q.len() != group.dim() || p.len() != group.dim() || inv_mass.len() != group.dim() {
        return Err(SymmetryError::Dimension {
            expected: group.dim(),
            actual: q.len().min(p.len()).min(inv_mass.len()),
        });
    }
    if inv_mass.iter().any(|&m| !(m > 0.0) || !m.is_finite()) {
        return Err(SymmetryError::Layout(
            "inverse mass must be positive and finite",
        ));
    }
    // Reversibility across permutation walls needs a `G`-invariant
    // metric; project onto the orbit-averaged invariant metric.
    let inv_mass_owned = group.invariant_inv_mass(inv_mass)?;
    let inv_mass: &[f64] = &inv_mass_owned;
    if !(eps > 0.0) || !eps.is_finite() {
        return Err(SymmetryError::Layout(
            "step size must be positive and finite",
        ));
    }
    let folded = FoldedDomainTarget::new(target, group);
    let d = group.dim();
    let mut grad = vec![0.0; d];
    let lp = folded.log_density_grad(q, &mut grad);
    if !lp.is_finite() {
        return Err(SymmetryError::Layout(
            "non-finite folded log-density gradient",
        ));
    }
    let p_half: Vec<f64> = p
        .iter()
        .zip(&grad)
        .map(|(&pi, &gi)| pi + 0.5 * eps * gi)
        .collect();
    let q_drift: Vec<f64> = q
        .iter()
        .zip(&p_half)
        .zip(inv_mass)
        .map(|((&qi, &ph), &m)| qi + eps * m * ph)
        .collect();
    let (q_new, mut p_new, _) = group.reflect_position_momentum(&q_drift, &p_half)?;
    // `q_new` is already canonical after reflection, so skip redundant canonicalization.
    let lp2 = target.log_density_grad(&q_new, &mut grad);
    if !lp2.is_finite() {
        return Err(SymmetryError::Layout(
            "non-finite folded log-density gradient",
        ));
    }
    for (pi, &gi) in p_new.iter_mut().zip(&grad) {
        *pi += 0.5 * eps * gi;
    }
    // The second kick preserves the chamber (gradient of an invariant
    // folded potential at a chamber point needs no further reflection).
    Ok((q_new, p_new))
}

/// Internal fused reflected-leapfrog trajectory for an already-validated `G`-invariant
/// diagonal inverse mass. Carries `(lp, grad)` across steps (`n_steps + 1` evaluations
/// instead of `2 * n_steps + 1`), merges interior half-kicks into full kicks, skips
/// redundant `canonicalize` calls on already-canonical states, and eliminates the
/// redundant final `log_density` call.
enum FusedTrajectoryOutcome {
    Ok { q: Vec<f64>, p: Vec<f64>, lp: f64 },
    BudgetExhausted,
    NonFinite,
}

#[allow(clippy::too_many_arguments)]
fn reflected_leapfrog_trajectory_invariant(
    group: &SymmetryGroup,
    target: &dyn Target,
    q0: &[f64],
    p0: &[f64],
    eps: f64,
    inv_mass: &[f64],
    n_steps: usize,
    is_exhausted: impl Fn() -> bool,
) -> Result<FusedTrajectoryOutcome, SymmetryError> {
    let d = group.dim();
    let log_order = group.log_order();
    let folded = FoldedDomainTarget::new(target, group);
    if n_steps == 0 {
        if is_exhausted() {
            return Ok(FusedTrajectoryOutcome::BudgetExhausted);
        }
        let lp = folded.log_density(q0);
        if !lp.is_finite() {
            return Ok(if is_exhausted() {
                FusedTrajectoryOutcome::BudgetExhausted
            } else {
                FusedTrajectoryOutcome::NonFinite
            });
        }
        return Ok(FusedTrajectoryOutcome::Ok {
            q: q0.to_vec(),
            p: p0.to_vec(),
            lp,
        });
    }

    let mut q = q0.to_vec();
    let mut p = p0.to_vec();
    let mut grad = vec![0.0; d];
    let mut q_buf = vec![0.0; d];
    let mut p_buf = vec![0.0; d];
    let mut signs = vec![1i8; group.n_blocks()];
    let mut order: Vec<usize> = (0..group.n_blocks()).collect();

    // Initial gradient evaluation at q0 (eval #1 of `n_steps + 1`).
    if is_exhausted() {
        return Ok(FusedTrajectoryOutcome::BudgetExhausted);
    }
    let lp0 = folded.log_density_grad(&q, &mut grad);
    if !lp0.is_finite() {
        return Ok(if is_exhausted() {
            FusedTrajectoryOutcome::BudgetExhausted
        } else {
            FusedTrajectoryOutcome::NonFinite
        });
    }

    let half_eps = 0.5 * eps;
    for (pi, &gi) in p.iter_mut().zip(&grad) {
        *pi += half_eps * gi;
    }

    let mut lp = lp0;
    for step in 0..n_steps {
        if is_exhausted() {
            return Ok(FusedTrajectoryOutcome::BudgetExhausted);
        }
        for ((qi, &pi), &m) in q.iter_mut().zip(&p).zip(inv_mass) {
            *qi += eps * m * pi;
        }
        group.reflect_in_place(
            &mut q, &mut p, &mut q_buf, &mut p_buf, &mut signs, &mut order,
        )?;
        // `q` is guaranteed canonical after `reflect_in_place`, so evaluate `target`
        // directly without redundant canonicalization or gradient-buffer copy.
        let v = target.log_density_grad(&q, &mut grad);
        if !v.is_finite() {
            return Ok(if is_exhausted() {
                FusedTrajectoryOutcome::BudgetExhausted
            } else {
                FusedTrajectoryOutcome::NonFinite
            });
        }
        lp = v + log_order;
        let kick_eps = if step + 1 < n_steps { eps } else { half_eps };
        for (pi, &gi) in p.iter_mut().zip(&grad) {
            *pi += kick_eps * gi;
        }
    }

    Ok(FusedTrajectoryOutcome::Ok { q, p, lp })
}

/// Fused `n_steps` reflected-leapfrog trajectory with a diagonal inverse mass:
/// carries `(lp, grad)` across steps to perform exactly `n_steps + 1` target
/// evaluations (for `n_steps >= 1`) instead of `2 * n_steps + 1`, hoists
/// `invariant_inv_mass` out of the step loop, skips redundant `canonicalize` on
/// already-canonical points, and returns the terminal folded log-density `lp`
/// directly without an extra `log_density` evaluation.
///
/// # Errors
///
/// Returns an error on invalid dimensions, non-positive/non-finite `eps` or
/// `inv_mass`, NaN coordinates, or non-finite folded log-density gradient.
pub fn reflected_leapfrog_trajectory_metric(
    group: &SymmetryGroup,
    target: &dyn Target,
    q: &[f64],
    p: &[f64],
    eps: f64,
    inv_mass: &[f64],
    n_steps: usize,
) -> Result<(Vec<f64>, Vec<f64>, f64), SymmetryError> {
    if q.len() != group.dim() || p.len() != group.dim() || inv_mass.len() != group.dim() {
        return Err(SymmetryError::Dimension {
            expected: group.dim(),
            actual: q.len().min(p.len()).min(inv_mass.len()),
        });
    }
    if inv_mass.iter().any(|&m| !(m > 0.0) || !m.is_finite()) {
        return Err(SymmetryError::Layout(
            "inverse mass must be positive and finite",
        ));
    }
    if !(eps > 0.0) || !eps.is_finite() {
        return Err(SymmetryError::Layout(
            "step size must be positive and finite",
        ));
    }
    let inv_mass_owned = group.invariant_inv_mass(inv_mass)?;
    match reflected_leapfrog_trajectory_invariant(
        group,
        target,
        q,
        p,
        eps,
        &inv_mass_owned,
        n_steps,
        || false,
    )? {
        FusedTrajectoryOutcome::Ok { q, p, lp } => Ok((q, p, lp)),
        FusedTrajectoryOutcome::BudgetExhausted | FusedTrajectoryOutcome::NonFinite => Err(
            SymmetryError::Layout("non-finite folded log-density gradient"),
        ),
    }
}

/// Driver metric for [`run_fundamental_domain_hmc`]: a strictly
/// `G`-invariant diagonal inverse mass. Reflecting `(q, p)` across a
/// permutation wall conjugates the drift by that wall's signed
/// permutation, so reversibility needs `G M⁻¹ Gᵀ = M⁻¹`; a
/// dense (or non-invariant diagonal) fitted covariance breaks it. The
/// metric is therefore always diagonal, orbit-averaged
/// ([`SymmetryGroup::invariant_inv_mass`]): identical entries within
/// each permuted block slot across all blocks, arbitrary (but
/// sign-flip-invariant) entries for sign-only groups and the remainder.
struct DriverMetric {
    inv_mass: Vec<f64>,
    mass_sd: Vec<f64>,
}

impl DriverMetric {
    fn identity(d: usize) -> Self {
        Self {
            inv_mass: vec![1.0; d],
            mass_sd: vec![1.0; d],
        }
    }

    /// Diagonal metric from a covariance diagonal (invalid entries fall
    /// back to `1`), projected onto the `G`-invariant diagonal metrics.
    ///
    /// # Errors
    ///
    /// Returns an error on invalid dimensions, layout, or non-finite inputs (see the error type).
    fn from_covariance_diag(
        group: &SymmetryGroup,
        cov: &[f64],
        d: usize,
    ) -> Result<Self, SymmetryError> {
        let raw: Vec<f64> = (0..d)
            .map(|j| {
                let v = cov[j * d + j];
                if v.is_finite() && v > 0.0 { v } else { 1.0 }
            })
            .collect();
        let inv_mass = group.invariant_inv_mass(&raw)?;
        let mass_sd: Vec<f64> = inv_mass.iter().map(|m| (1.0 / m).sqrt()).collect();
        Ok(Self { inv_mass, mass_sd })
    }

    fn sample_momentum(&self, rng: &mut Substream, d: usize) -> Vec<f64> {
        (0..d).map(|j| rng.normal_f64() * self.mass_sd[j]).collect()
    }

    fn kinetic(&self, p: &[f64], _d: usize) -> f64 {
        0.5 * p
            .iter()
            .zip(&self.inv_mass)
            .map(|(&pj, &m)| m * pj * pj)
            .sum::<f64>()
    }

    fn trajectory(
        &self,
        group: &SymmetryGroup,
        target: &SharedBudgetTarget<'_>,
        q: &[f64],
        p: &[f64],
        eps: f64,
        n_steps: usize,
    ) -> Result<FusedTrajectoryOutcome, SymmetryError> {
        // `self.inv_mass` is already projected onto the `G`-invariant diagonal metrics
        // at construction time, so no per-step `invariant_inv_mass` projection is needed.
        reflected_leapfrog_trajectory_invariant(
            group,
            target,
            q,
            p,
            eps,
            &self.inv_mass,
            n_steps,
            || target.exhausted(),
        )
    }
}

/// A coordinate reordering `blocked[i] = original[perm[i]]`: an orthogonal
/// isometry (`|det J| = 1`, no Jacobian term) that relocates scattered
/// parameter groups (e.g. one hidden unit's `(W1[h, :], b1[h], W2[:, h])`,
/// which are not contiguous in a layer-major layout) into the contiguous
/// blocks a [`SymmetryGroup`] acts on. [`PermutedTarget`] is the pullback of
/// a target through this map; draws produced in blocked coordinates return
/// to the original layout with [`Self::apply_inverse`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoordinatePermutation {
    perm: Vec<usize>,
}

impl CoordinatePermutation {
    /// Declared reordering; validates `perm` is a permutation of `0..dim`.
    ///
    /// # Errors
    ///
    /// Returns an error on invalid dimensions, layout, or non-finite inputs (see the error type).
    pub fn new(dim: usize, perm: Vec<usize>) -> Result<Self, SymmetryError> {
        if perm.len() != dim {
            return Err(SymmetryError::Dimension {
                expected: dim,
                actual: perm.len(),
            });
        }
        let mut seen = vec![false; dim];
        for &p in &perm {
            if p >= dim || seen[p] {
                return Err(SymmetryError::Layout("not a permutation of coordinates"));
            }
            seen[p] = true;
        }
        Ok(Self { perm })
    }

    /// Ambient dimension.
    pub const fn dim(&self) -> usize {
        self.perm.len()
    }

    /// Blocked index `i` reads original coordinate `perm[i]`.
    pub fn perm(&self) -> &[usize] {
        &self.perm
    }

    fn check(&self, x: &[f64]) -> Result<(), SymmetryError> {
        if x.len() != self.dim() {
            return Err(SymmetryError::Dimension {
                expected: self.dim(),
                actual: x.len(),
            });
        }
        Ok(())
    }

    /// Gather `original -> blocked`: `out[i] = x[perm[i]]`.
    ///
    /// # Errors
    ///
    /// Returns an error on invalid dimensions, layout, or non-finite inputs (see the error type).
    pub fn apply(&self, x: &[f64]) -> Result<Vec<f64>, SymmetryError> {
        self.check(x)?;
        Ok(self.perm.iter().map(|&p| x[p]).collect())
    }

    /// Scatter `blocked -> original`: inverse of [`Self::apply`].
    ///
    /// # Errors
    ///
    /// Returns an error on invalid dimensions, layout, or non-finite inputs (see the error type).
    pub fn apply_inverse(&self, x: &[f64]) -> Result<Vec<f64>, SymmetryError> {
        self.check(x)?;
        let mut out = vec![0.0; self.dim()];
        for (i, &p) in self.perm.iter().enumerate() {
            out[p] = x[i];
        }
        Ok(out)
    }

    fn gather_into(&self, src: &[f64], dst: &mut [f64]) {
        for (i, &p) in self.perm.iter().enumerate() {
            dst[i] = src[p];
        }
    }
}

/// Pullback of `inner` through a [`CoordinatePermutation`]: the density in
/// blocked coordinates is `inner(original)` (a permutation has unit
/// Jacobian, so no constant appears and normalization provenance passes
/// through verbatim), and the gradient is the gather pullback. This is the
/// adapter that lets a layer-major target (scattered hidden units) be
/// sampled in the blocked layout a [`SymmetryGroup`] requires.
pub struct PermutedTarget<'a> {
    inner: &'a dyn Target,
    perm: &'a CoordinatePermutation,
}

impl core::fmt::Debug for PermutedTarget<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PermutedTarget")
            .field("dim", &self.inner.dim())
            .finish_non_exhaustive()
    }
}

impl<'a> PermutedTarget<'a> {
    /// Wrap `inner` (the permutation dimension must equal `inner.dim()`).
    pub fn new(inner: &'a dyn Target, perm: &'a CoordinatePermutation) -> Self {
        debug_assert_eq!(inner.dim(), perm.dim());
        Self { inner, perm }
    }

    /// The declared reordering.
    pub const fn permutation(&self) -> &'a CoordinatePermutation {
        self.perm
    }
}

impl Target for PermutedTarget<'_> {
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        if x.len() != self.dim() {
            return f64::NEG_INFINITY;
        }
        // Blocked -> original is the scatter inverse of the gather.
        let mut original = vec![0.0; self.dim()];
        for (i, &p) in self.perm.perm.iter().enumerate() {
            original[p] = x[i];
        }
        self.inner.log_density(&original)
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        if x.len() != self.dim() || grad.len() != x.len() {
            return f64::NEG_INFINITY;
        }
        let mut original = vec![0.0; self.dim()];
        for (i, &p) in self.perm.perm.iter().enumerate() {
            original[p] = x[i];
        }
        let mut grad_original = vec![0.0; self.dim()];
        let v = self.inner.log_density_grad(&original, &mut grad_original);
        // Pullback through the scatter: grad_blocked[i] = grad_orig[perm[i]].
        self.perm.gather_into(&grad_original, grad);
        v
    }

    fn normalization(&self) -> numenomics_core::oracle::NormalizationProvenance {
        self.inner.normalization()
    }

    fn param_names(&self) -> Vec<String> {
        let names = self.inner.param_names();
        if names.len() != self.dim() {
            return names;
        }
        self.perm.perm.iter().map(|&p| names[p].clone()).collect()
    }
}

/// Errors raised by [`run_fundamental_domain_tce`].
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum SymmetryQuotientError {
    /// The declared symmetry group was refused or misapplied.
    #[error(transparent)]
    Symmetry(#[from] SymmetryError),
    /// The chamber-space TCE run failed.
    #[error(transparent)]
    Tce(#[from] VNextError),
    /// Preprocessing (invariance audit + reference fitting) alone spent
    /// the whole shared evaluation budget, so no chamber run could be
    /// started within budget.
    #[error(
        "symmetry quotient budget exhausted during preprocessing: used {used} of {budget} evaluations"
    )]
    BudgetExhausted {
        /// Evaluations spent by preprocessing.
        used: u64,
        /// Total evaluation budget.
        budget: u64,
    },
}

/// Output of [`run_fundamental_domain_tce`]: the folded-space TCE run (its
/// `draws`, stationary chains, RB moments and convergence diagnostics are
/// folded coordinates — the diagnostics of the run that produced them) plus
/// the exact full-space draws/chains recovered by canonicalizing into the
/// fundamental domain `F` and pushing forward by uniform group elements.
/// `G`-invariant observables agree draw-by-draw between the two;
/// function-space diagnostics computed from either are identical.
///
/// Two corrections are applied to `chamber` before it is returned: its
/// `n_evals` counts *all* target evaluations of the driver (invariance
/// audit and quotient reference fitting included, charged against the
/// same budget — see [`run_fundamental_domain_tce`]), and its `log_z`
/// is shifted down by `ln|G|` so it estimates the evidence of the
/// original `target`, not of the folded density `|G| * pi` (whose
/// integral is `|G| * Z`). When the driver fitted the reference itself,
/// the discovered basins are preserved through the run
/// (`TceConfig::prepared_basins`), so `chamber.n_basins` /
/// `chamber.basin_weights` describe the quotient basins.
#[derive(Debug)]
pub struct SymmetryQuotientOutput {
    /// Folded-space TCE run (draws may lie in any chamber).
    pub chamber: TceOutput,
    /// Full-space draws: canonicalized `chamber.draws`, then pushed forward
    /// by `g_i ~ Unif(G)`.
    pub draws: Vec<Vec<f64>>,
    /// Full-space stationary chains, when the chamber run produced them.
    pub chains: Option<Vec<Vec<Vec<f64>>>>,
    /// Passed runtime invariance audit of the declared group.
    pub invariance: InvarianceReport,
}

/// Reference-fit start: the configured init, else a seeded
/// unit-Gaussian perturbation of `probe` canonicalized into `F` (the probe
/// itself may be a saddle/wall point, e.g. all-zero BNN weights, which
/// sends Pathfinder's saddle escape diverging).
fn perturbed_init(
    cfg: &TceConfig,
    group: &SymmetryGroup,
    probe: &[f64],
) -> Result<Vec<f64>, SymmetryError> {
    if let Some(init) = &cfg.init {
        return Ok(init.clone());
    }
    let mut rng = stream(
        cfg.contract.seed,
        PhaseDomain::Production,
        0,
        StreamTag::Kernel,
        0,
    );
    let perturbed: Vec<f64> = probe.iter().map(|&t| t + rng.normal_f64()).collect();
    Ok(group.canonicalize(&perturbed)?.0)
}

/// Single-basin quotient reference for the confined HMC driver: one
/// Pathfinder fit on the smooth `target` (same `budget_evals / 20` pool
/// law as the multipath reference, but a single launch — the confined
/// chains explore this basin), canonicalized into `F`.
fn quotient_reference_single(
    target: &dyn Target,
    group: &SymmetryGroup,
    cfg: &TceConfig,
    probe: &[f64],
) -> Result<(Arc<dyn Proposal>, Vec<PathfinderResult>), SymmetryQuotientError> {
    use crate::tce::pathfinder::pathfinder;

    let init = perturbed_init(cfg, group, probe)?;
    let fit = pathfinder(
        target,
        Some(&init),
        &PathfinderConfig::new(
            cfg.contract.budget_evals / 20,
            cfg.contract.seed,
            cfg.contract.alpha,
        ),
    )?;
    let (mean_in_f, g) = group.canonicalize(&fit.q.mean)?;
    let cov_in_f = group.transform_covariance(&fit.q.cov(), &g)?;
    let cand = PathfinderResult {
        q: GaussianProposal::from_cov(mean_in_f, &cov_in_f)?,
        elbo: fit.elbo,
        mode: group.canonicalize(&fit.mode)?.0,
        iterations: fit.iterations,
        n_evals: fit.n_evals,
        laplace: None,
        saddle_escapes: fit.saddle_escapes,
    };
    let q0: Arc<dyn Proposal> = Arc::new(cand.q.clone());
    Ok((q0, vec![cand]))
}

/// Fit the quotient reference: multipath Pathfinder basins on the smooth
/// `target`, each basin Gaussian canonicalized into `F`, canonical
/// duplicates merged (`same_basin`, higher ELBO wins). Returns the
/// defensive basin mixture over quotient basins and the canonical basin
/// fits (best ELBO first, as `multipath_basins` orders them).
fn quotient_reference(
    target: &dyn Target,
    group: &SymmetryGroup,
    cfg: &TceConfig,
    probe: &[f64],
) -> Result<(Arc<dyn Proposal>, Vec<PathfinderResult>), SymmetryQuotientError> {
    // Default fit init: a seeded unit-Gaussian perturbation of the probe
    // (as in `verify_invariance`). The probe itself may be a saddle or
    // wall point (e.g. all-zero BNN weights, where every weight gradient
    // vanishes), which sends Pathfinder's saddle escape diverging.
    let init = perturbed_init(cfg, group, probe)?;
    let alpha = cfg.contract.alpha;
    let multi = multipath_basins(
        target,
        Some(&init),
        &PathfinderConfig::new(cfg.contract.budget_evals / 20, cfg.contract.seed, alpha),
        alpha,
    )?;
    // Quotient the basins: canonicalize each Gaussian into F and merge
    // canonical duplicates, keeping the higher-ELBO representative per
    // quotient basin.
    let mut canon_basins: Vec<PathfinderResult> = Vec::new();
    for basin in &multi.basins {
        let (mean_in_f, g) = group.canonicalize(&basin.q.mean)?;
        let cov_in_f = group.transform_covariance(&basin.q.cov(), &g)?;
        let cand = PathfinderResult {
            q: GaussianProposal::from_cov(mean_in_f, &cov_in_f)?,
            elbo: basin.elbo,
            mode: group.canonicalize(&basin.mode)?.0,
            iterations: basin.iterations,
            n_evals: basin.n_evals,
            laplace: None,
            saddle_escapes: basin.saddle_escapes,
        };
        if let Some(i) = canon_basins
            .iter()
            .position(|b| same_basin(b, &cand, alpha))
        {
            if cand.elbo > canon_basins[i].elbo {
                canon_basins[i] = cand;
            }
        } else {
            canon_basins.push(cand);
        }
    }
    let mixture = basin_mixture(&canon_basins, alpha)?;
    Ok((Arc::new(mixture), canon_basins))
}

/// Sample `target` with Cascade vNext on the canonical fundamental domain
/// of `group`, then restore the full-space law `pi` exactly.
///
/// The run itself uses the folded extension [`FoldedDomainTarget`]
/// (`|G| * pi(canon(x))`, smooth a.e. on all of `R^d`): the `run_tce`
/// pilot/SMC machinery proposes unconstrained points, and a random point
/// lies in the chamber `F` with probability only `1/|G|`, so the
/// hard-walled [`FundamentalDomainTarget`] starves every unconstrained
/// proposal of finite density. Draws from the folded law canonicalize to
/// the chamber law `|G| * pi|_F` exactly (the chambers partition `R^d`),
/// and an independent uniform pushforward `g_i ~ Unif(G)` then restores
/// `pi` on the full space exactly (`|det J| = 1` throughout, zero added
/// variance for every `G`-invariant observable). The declared group is
/// refused unless [`SymmetryGroup::verify_invariance`] passes at `probe`
/// (in target coordinates). A configured `cfg.init` is canonicalized into
/// `F` first (a chamber representative of the same orbit).
///
/// Basin confinement: unless the caller supplies `cfg.q0`, the driver fits
/// the usual multipath Pathfinder reference on the smooth `target` itself
/// (priced by the same `budget_evals / 20` pool and defensive weight
/// `lambda = alpha` that `run_tce`'s own reference uses; the folded
/// potential's gradient jumps at chamber walls would corrupt BFGS curvature
/// pairs), canonicalizes every basin Gaussian into `F` (mean and covariance
/// through the realizing signed permutation), deduplicates basins that
/// coincide after canonicalization (`same_basin`), and supplies the
/// resulting quotient mixture together with the basins themselves
/// (`TceConfig::prepared_basins`) for the folded run, so TCE's basin
/// reweighting, stratified seeding and trapping checks see the
/// discovered quotient basins instead of an opaque caller mixture.
/// Genuine function-space basins survive; only their `|G|` symmetric copies
/// collapse. Without this, multipath discovery re-locates every copy and
/// strands SMC/stationary seeds in separated copies that can never jointly
/// converge, so the run burns its whole evaluation budget.
///
/// Budget: every target evaluation of this driver — the invariance
/// audit and the quotient reference fit included — is charged against
/// the shared `cfg.contract.budget_evals` through one counting
/// wrapper; the fitted reference's cost is subtracted before
/// `run_tce` is called with the remainder, and added back to the
/// reported `chamber.n_evals`, so the reported total is the true
/// number of target calls and never exceeds the budget. If
/// preprocessing alone exhausts the budget the driver returns
/// [`SymmetryQuotientError::BudgetExhausted`] without starting the
/// chamber run. `chamber.log_z` is corrected by `-ln|G|` (see
/// [`SymmetryQuotientOutput`]).
///
/// # Errors
///
/// Returns an error if the invariance audit refuses the group, if the
/// layout is invalid, or if the folded TCE run fails.
pub fn run_fundamental_domain_tce(
    target: &dyn Target,
    group: &SymmetryGroup,
    cfg: &TceConfig,
    probe: &[f64],
    seed: u64,
) -> Result<SymmetryQuotientOutput, SymmetryQuotientError> {
    let budget_total = cfg.contract.budget_evals as u64;
    let used = AtomicU64::new(0);
    let counted = SharedBudgetTarget::new(target, &used, budget_total);
    let invariance = match group.verify_invariance(&counted, probe, seed) {
        Ok(r) => r,
        Err(_) if counted.exhausted() => {
            return Err(SymmetryQuotientError::BudgetExhausted {
                used: counted.used(),
                budget: budget_total,
            });
        }
        Err(e) => return Err(e.into()),
    };
    let mut cfg = cfg.clone();
    if let Some(init) = &cfg.init {
        cfg.init = Some(group.canonicalize(init)?.0);
    }
    if cfg.q0.is_none() && cfg.prepared_basins.is_none() {
        let (q0, basins) = match quotient_reference(&counted, group, &cfg, probe) {
            Ok(pair) => pair,
            Err(_) if counted.exhausted() => {
                return Err(SymmetryQuotientError::BudgetExhausted {
                    used: counted.used(),
                    budget: budget_total,
                });
            }
            Err(e) => return Err(e),
        };
        if let Some(best) = basins.first() {
            cfg.init = Some(best.mode.clone());
        }
        cfg.q0 = Some(q0);
        cfg.prepared_basins = Some(basins);
    }
    let preprocessing = counted.used();
    if preprocessing >= budget_total {
        return Err(SymmetryQuotientError::BudgetExhausted {
            used: preprocessing,
            budget: budget_total,
        });
    }
    // Charge preprocessing against the shared budget: the chamber run
    // sees only the remainder, and the same capped counter keeps the
    // grand total at or under `budget_total`.
    cfg.contract.budget_evals = (budget_total - preprocessing) as usize;
    let folded_target = FoldedDomainTarget::new(&counted, group);
    let mut chamber = run_tce(&folded_target, &cfg)?;
    let actual = counted.used();
    chamber.n_evals = actual;
    chamber.completed &= actual <= budget_total;
    if chamber.log_z.is_finite() {
        chamber.log_z -= group.log_order();
    }
    let canonical = |draws: &[Vec<f64>]| -> Result<Vec<Vec<f64>>, SymmetryError> {
        draws
            .iter()
            .map(|x| Ok(group.canonicalize(x)?.0))
            .collect::<Result<Vec<_>, _>>()
    };
    let draws_in_f = canonical(&chamber.draws)?;
    let draws = group.pushforward_uniform_group(&draws_in_f, seed)?;
    let chains = chamber
        .stationary
        .as_ref()
        .map(|s| -> Result<Vec<Vec<Vec<f64>>>, SymmetryError> {
            let chains_in_f: Vec<Vec<Vec<f64>>> = s
                .chains
                .iter()
                .map(|c| canonical(c))
                .collect::<Result<_, _>>()?;
            group.pushforward_uniform_group_chains(&chains_in_f, seed)
        })
        .transpose()?;
    Ok(SymmetryQuotientOutput {
        chamber,
        draws,
        chains,
        invariance,
    })
}

/// Output of [`run_fundamental_domain_hmc`]: full-space draws and chains
/// (uniform group pushforward of the chamber-confined chains), the
/// chamber-space convergence diagnostics that stopped the run, and the
/// evaluation/divergence accounting.
#[derive(Debug)]
pub struct FundamentalDomainHmcOutput {
    /// Full-space draws pooled over chains.
    pub draws: Vec<Vec<f64>>,
    /// Full-space chains `[chain][draw]`.
    pub chains: Vec<Vec<Vec<f64>>>,
    /// `true` when the convergence stopping rule was met within budget.
    pub converged: bool,
    /// Convergence diagnostics at stop (chamber coordinates; function-space
    /// diagnostics are identical after pushforward).
    pub convergence: Convergence,
    /// Total target evaluations actually made by the driver (audit,
    /// reference fit, setup, warmup and production; never above
    /// `cfg.contract.budget_evals`).
    pub n_evals: u64,
    /// Divergent transitions (`|dH| > MAX_ENERGY_ERROR`, the symmetric
    /// endpoint rule).
    pub n_divergent: u64,
    /// Final per-chain step sizes after dual-averaging warmup.
    pub step_sizes: Vec<f64>,
    /// Passed runtime invariance audit of the declared group.
    pub invariance: InvarianceReport,
}

struct ReflectedChain {
    x: Vec<f64>,
    lp: f64,
    rng: Substream,
    da: DualAveraging,
    eps: f64,
    warmed: bool,
    draws: Vec<Vec<f64>>,
}

impl ReflectedChain {
    /// One reflected-leapfrog HMC transition; returns
    /// `(divergent, budget_exhausted)`. The budget is checked before
    /// the transition and before every leapfrog step (and enforced by
    /// the shared capped target itself), so an exhausted budget aborts
    /// the trajectory mid-flight without accepting or recording a draw.
    #[allow(clippy::too_many_arguments)]
    fn transition(
        &mut self,
        inner: &SharedBudgetTarget<'_>,
        group: &SymmetryGroup,
        metric: &DriverMetric,
        warmup: bool,
    ) -> (bool, bool) {
        if inner.exhausted() {
            return (false, true);
        }
        let d = self.x.len();
        let p0 = metric.sample_momentum(&mut self.rng, d);
        let h0 = -self.lp + metric.kinetic(&p0, d);
        // Jittered trajectory length uniform on (0, pi) (class T law).
        let traj = core::f64::consts::PI * self.rng.uniform_f64_half_open();
        let n_steps = ((traj / self.eps).round() as usize).max(1);
        let (q, p, lp_prop) = match metric.trajectory(group, inner, &self.x, &p0, self.eps, n_steps)
        {
            Ok(FusedTrajectoryOutcome::Ok { q, p, lp }) => (q, p, lp),
            Ok(FusedTrajectoryOutcome::BudgetExhausted) => return (false, true),
            Ok(FusedTrajectoryOutcome::NonFinite) | Err(_) => {
                if inner.exhausted() {
                    return (false, true);
                }
                (Vec::new(), Vec::new(), f64::NEG_INFINITY)
            }
        };
        let dh = if lp_prop.is_finite() {
            -lp_prop + metric.kinetic(&p, d) - h0
        } else {
            f64::INFINITY
        };
        // Symmetric endpoint rule (F-18): reject iff |dH| exceeds the bound.
        let divergent = !(dh.abs() <= MAX_ENERGY_ERROR);
        let accept_stat = if divergent { 0.0 } else { (-dh).exp().min(1.0) };
        if warmup {
            self.eps = self.da.update(accept_stat);
        }
        if !divergent && self.rng.uniform_f64() < accept_stat {
            self.x = q;
            self.lp = lp_prop;
        }
        (divergent, false)
    }

    /// Warmup (dual averaging to `HMC_OPTIMAL_ACCEPT`) once, then
    /// `n_batch` production transitions recorded as draws. Returns
    /// `(n_divergent, budget_exhausted)`; on exhaustion the batch stops
    /// immediately (no draw for the aborted transition, warmup not
    /// marked complete if it was interrupted).
    #[allow(clippy::too_many_arguments)]
    fn run_batch(
        &mut self,
        inner: &SharedBudgetTarget<'_>,
        group: &SymmetryGroup,
        metric: &DriverMetric,
        n_warmup: usize,
        n_batch: usize,
    ) -> (u64, bool) {
        let mut n_div = 0u64;
        if !self.warmed {
            for _ in 0..n_warmup {
                let (dv, exhausted) = self.transition(inner, group, metric, true);
                n_div += u64::from(dv);
                if exhausted {
                    return (n_div, true);
                }
            }
            self.eps = self.da.final_eps();
            self.warmed = true;
        }
        for _ in 0..n_batch {
            let (dv, exhausted) = self.transition(inner, group, metric, false);
            if exhausted {
                return (n_div, true);
            }
            n_div += u64::from(dv);
            self.draws.push(self.x.clone());
        }
        (n_div, inner.exhausted())
    }
}

/// Exact fundamental-domain sampling by reflected-leapfrog HMC: chains are
/// confined to the canonical chamber `F` by construction (every leapfrog
/// step reflects `(q, p)` into `F`), so the `|G|` symmetric copies never
/// appear as separated chain modes and the ordinary weight-space
/// convergence diagnostics are meaningful. This is the kernel-level
/// counterpart of [`run_fundamental_domain_tce`] for draws-only contracts:
/// no SMC ensemble is built, so the whole evaluation budget goes to
/// confined HMC transitions. Sizing follows the same laws as the TCE
/// stationary continuation (`select_width_and_kernel` width,
/// `optimal_warmup_length` warmup, dual averaging to
/// `HMC_OPTIMAL_ACCEPT`, jittered `(0, pi)` trajectories); the inverse
/// mass is a strictly `G`-invariant diagonal metric: the best quotient
/// basin's canonical covariance diagonal, orbit-averaged so permuted
/// block slots share one entry (a dense or non-invariant metric would
/// break reversibility of the wall reflection — see
/// [`SymmetryGroup::invariant_inv_mass`]), identity when the caller
/// supplies `cfg.q0` without basins.
/// Initial points are canonicalized reference draws, one per superchain.
/// The reference is a single Pathfinder basin (the confined chains explore
/// that basin; secondary genuine basins are the multi-basin
/// [`run_fundamental_domain_tce`] driver's domain). Draws are pushed
/// forward by `g_i ~ Unif(G)` for exact full-space `pi`-invariance. Runs
/// in production batches until the convergence stopping rule is met or
/// `cfg.contract.budget_evals` is exhausted.
///
/// Budget: one shared capped counter covers *all* target calls —
/// invariance audit, reference fitting, init search, initial
/// log-densities, warmup and production value/gradient calls. It is
/// checked before every transition and every leapfrog step (and
/// enforced atomically by the counter wrapper), so the total number
/// of target calls never exceeds `budget_evals`; the reported
/// `n_evals` is that true total, and `converged` is `false` whenever
/// the budget ran out before the stopping rule was met.
///
/// # Errors
///
/// Returns an error if the invariance audit refuses the group, if the
/// layout is invalid, or if the reference fit fails.
pub fn run_fundamental_domain_hmc(
    target: &dyn Target,
    group: &SymmetryGroup,
    cfg: &TceConfig,
    probe: &[f64],
    seed: u64,
) -> Result<FundamentalDomainHmcOutput, SymmetryQuotientError> {
    let budget = cfg.contract.budget_evals as u64;
    let used = AtomicU64::new(0);
    let counted = SharedBudgetTarget::new(target, &used, budget);
    let invariance = match group.verify_invariance(&counted, probe, seed) {
        Ok(r) => r,
        Err(_) if counted.exhausted() => {
            return Err(SymmetryQuotientError::BudgetExhausted {
                used: counted.used(),
                budget,
            });
        }
        Err(e) => return Err(e.into()),
    };
    let (q0, basins) = match &cfg.q0 {
        Some(q0) => (Arc::clone(q0), Vec::new()),
        None => match quotient_reference_single(&counted, group, cfg, probe) {
            Ok(pair) => pair,
            Err(_) if counted.exhausted() => {
                return Err(SymmetryQuotientError::BudgetExhausted {
                    used: counted.used(),
                    budget,
                });
            }
            Err(e) => return Err(e),
        },
    };
    let d = target.dim();
    let n_req = cfg.contract.n_req();
    let decision = select_width_and_kernel(
        &cfg.hardware,
        &cfg.contract,
        &KernelCostModel::prior(d, n_req),
    )
    .ok();
    let chains_n = decision.map_or(4, |w| w.width).max(4);
    let superchains = (chains_n / 2).clamp(2, 4);
    let per_super = (chains_n / superchains).max(1);
    let superchain_of: Vec<usize> = (0..chains_n)
        .map(|c| (c / per_super).min(superchains - 1))
        .collect();
    // Strictly `G`-invariant diagonal inverse mass from the best
    // canonical basin covariance diagonal (orbit-averaged); identity
    // when no basin covariance is available.
    let metric = match basins.first() {
        Some(best) => DriverMetric::from_covariance_diag(group, &best.q.cov(), d)?,
        None => DriverMetric::identity(d),
    };
    let folded = FoldedDomainTarget::new(&counted, group);
    // One canonicalized, finite-density init per superchain: reference
    // draws canonicalized into F, falling back to the best basin mode.
    let mut inits: Vec<Vec<f64>> = Vec::new();
    for s in 0..superchains {
        let mut rng = stream(
            seed,
            PhaseDomain::Production,
            1000 + s as u64,
            StreamTag::Kernel,
            0,
        );
        let mut init = None;
        let mut tries = 0u64;
        while init.is_none() && tries < budget && !counted.exhausted() {
            tries += 1;
            let cand = q0.sample(&mut rng);
            if cand.len() != d {
                break;
            }
            if let Ok((cand_f, _)) = group.canonicalize(&cand)
                && folded.log_density(&cand_f).is_finite()
            {
                init = Some(cand_f);
            }
        }
        let init = match init {
            Some(i) => i,
            None => match basins.first() {
                Some(best) => best.mode.clone(),
                None => group.canonicalize(probe)?.0,
            },
        };
        inits.push(init);
    }
    let n_warmup = optimal_warmup_length(d, n_req).max(50);
    let batch_draws = n_req.div_ceil(chains_n).max(50);
    let eps0 = 1.0 / (d.max(1) as f64).powf(0.25);
    let mut states: Vec<ReflectedChain> = (0..chains_n)
        .map(|c| {
            let x = inits[superchain_of[c] % inits.len()].clone();
            let lp = folded.log_density(&x);
            ReflectedChain {
                x,
                lp,
                rng: stream(
                    seed,
                    PhaseDomain::Production,
                    c as u64,
                    StreamTag::Kernel,
                    0,
                ),
                da: DualAveraging::new(eps0, HMC_OPTIMAL_ACCEPT),
                eps: eps0,
                warmed: false,
                draws: Vec::new(),
            }
        })
        .collect();
    let mut n_divergent = 0u64;
    let mut conv = convergence(
        &states.iter().map(|s| s.draws.clone()).collect::<Vec<_>>(),
        &superchain_of,
        n_req,
    );
    let mut converged = false;
    while !counted.exhausted() {
        let draws_before: usize = states.iter().map(|s| s.draws.len()).sum();
        let mut batch_div = 0u64;
        let mut batch_exhausted = false;
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(states.len());
            for st in &mut states {
                let metric_ref = &metric;
                let counted_ref = &counted;
                handles.push(scope.spawn(move || {
                    st.run_batch(counted_ref, group, metric_ref, n_warmup, batch_draws)
                }));
            }
            for h in handles {
                let (dv, exhausted) = h.join().unwrap_or((0, true));
                batch_div += dv;
                batch_exhausted |= exhausted;
            }
        });
        n_divergent += batch_div;
        let chains_now: Vec<Vec<Vec<f64>>> = states.iter().map(|s| s.draws.clone()).collect();
        conv = convergence(&chains_now, &superchain_of, n_req);
        if conv.met(n_req) {
            converged = true;
            break;
        }
        let draws_after: usize = states.iter().map(|s| s.draws.len()).sum();
        if batch_exhausted || counted.exhausted() || draws_after == draws_before {
            break;
        }
    }
    // `converged` stays `false` unless the stopping rule was met
    // above, so budget exhaustion before completing production is
    // never reported as convergence.
    let n_evals = counted.used();
    let chains_in_f: Vec<Vec<Vec<f64>>> = states.iter().map(|s| s.draws.clone()).collect();
    let chains = group.pushforward_uniform_group_chains(&chains_in_f, seed)?;
    let draws: Vec<Vec<f64>> = chains.iter().flatten().cloned().collect();
    Ok(FundamentalDomainHmcOutput {
        draws,
        chains,
        converged,
        convergence: conv,
        n_evals,
        n_divergent,
        step_sizes: states.iter().map(|s| s.eps).collect(),
        invariance,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::target::FnTarget;

    /// `log pi(theta) = -1/2 * sum_h (||u_h||^2 - 1)^2` on the blocks plus
    /// `-1/2 * ||remainder||^2`: permutation- and sign-invariant by
    /// construction (depends on blocks only through their squared norms).
    fn ring_target(dim: usize, block_dim: usize, n_blocks: usize) -> impl Target {
        FnTarget::new(
            dim,
            move |x: &[f64]| {
                let mut v = 0.0;
                for h in 0..n_blocks {
                    let r2: f64 = x[h * block_dim..(h + 1) * block_dim]
                        .iter()
                        .map(|y| y * y)
                        .sum();
                    v -= 0.5 * (r2 - 1.0) * (r2 - 1.0);
                }
                let covered = n_blocks * block_dim;
                v -= 0.5 * x[covered..].iter().map(|y| y * y).sum::<f64>();
                v
            },
            move |x: &[f64], grad: &mut [f64]| {
                let mut v = 0.0;
                for h in 0..n_blocks {
                    let r2: f64 = x[h * block_dim..(h + 1) * block_dim]
                        .iter()
                        .map(|y| y * y)
                        .sum();
                    v -= 0.5 * (r2 - 1.0) * (r2 - 1.0);
                    for j in 0..block_dim {
                        grad[h * block_dim + j] = -2.0 * (r2 - 1.0) * x[h * block_dim + j];
                    }
                }
                let covered = n_blocks * block_dim;
                for (i, &xi) in x[covered..].iter().enumerate() {
                    grad[covered + i] = -xi;
                }
                v - 0.5 * x[covered..].iter().map(|y| y * y).sum::<f64>()
            },
        )
    }

    #[test]
    fn canonicalize_is_exact_chamber_projection_with_unit_jacobian() {
        // H = 3 blocks of length 2, plus a 1-d remainder.
        let group = SymmetryGroup::hyperoctahedral(7, 2, 3).unwrap();
        let theta = vec![-0.5, 2.0, 1.0, -3.0, 0.25, 0.5, 9.0];
        let (canon, g) = group.canonicalize(&theta).unwrap();
        assert_eq!(group.apply(&theta, &g).unwrap(), canon);
        assert!(group.is_canonical(&canon).unwrap());
        // Idempotent: canonicalizing a chamber point is the identity element.
        let (canon2, g2) = group.canonicalize(&canon).unwrap();
        assert_eq!(canon, canon2);
        assert!(g2.is_identity());
        // Signed permutation: Euclidean norm and pairwise block inner
        // products are preserved exactly, remainder untouched.
        let n0: f64 = theta.iter().map(|x| x * x).sum();
        let n1: f64 = canon.iter().map(|x| x * x).sum();
        assert_eq!(n0.to_bits(), n1.to_bits());
        assert_eq!(canon[6].to_bits(), theta[6].to_bits());
        // First nonzero coordinate of each canonical block is positive and
        // blocks are lexicographically nondecreasing.
        for h in 0..3 {
            let blk = &canon[h * 2..(h + 1) * 2];
            let first = blk.iter().find(|&&x| x != 0.0).copied().unwrap_or(0.0);
            assert!(first >= 0.0, "sign gauge violated: {blk:?}");
        }
        assert!(canon[0..2] <= canon[2..4] && canon[2..4] <= canon[4..6]);
        // Group inverse undoes the element exactly.
        let back = group.apply(&canon, &g.inverse()).unwrap();
        assert_eq!(back, theta);
    }

    #[test]
    fn sign_only_and_permutation_only_chambers() {
        let sign = SymmetryGroup::sign_flip_blocks(4, 2, 2).unwrap();
        let (canon, _) = sign.canonicalize(&[-1.0, 2.0, 3.0, -4.0]).unwrap();
        // No sorting: block order preserved, signs gauged.
        assert_eq!(canon, vec![1.0, -2.0, 3.0, -4.0]);
        let perm = SymmetryGroup::permutation_blocks(4, 2, 2).unwrap();
        let (canon, _) = perm.canonicalize(&[3.0, 1.0, -2.0, 5.0]).unwrap();
        // No sign flips: purely reordered.
        assert_eq!(canon, vec![-2.0, 5.0, 3.0, 1.0]);
        // Order of B_2 is 2! * 2^2 = 8.
        let hyper = SymmetryGroup::hyperoctahedral(4, 2, 2).unwrap();
        assert!((hyper.log_order() - 8f64.ln()).abs() < 1e-14);
    }

    #[test]
    fn verify_invariance_accepts_invariant_and_refuses_asymmetric() {
        let group = SymmetryGroup::hyperoctahedral(6, 2, 3).unwrap();
        let theta = vec![0.3, -1.2, 2.0, 0.7, -0.4, 0.9];
        let good = ring_target(6, 2, 3);
        let report = group.verify_invariance(&good, &theta, 17).unwrap();
        assert!(report.max_violation <= report.tolerance);
        assert!(report.n_checked >= 5); // 3 sign flips + 2 transpositions
        // Same target plus a linear tilt in coordinate 0 breaks sign symmetry.
        let tilted = FnTarget::new(
            6,
            |x: &[f64]| -0.5 * x.iter().map(|v| v * v).sum::<f64>() + 0.7 * x[0],
            |x: &[f64], grad: &mut [f64]| {
                for (g, &xi) in grad.iter_mut().zip(x) {
                    *g = -xi;
                }
                grad[0] += 0.7;
                -0.5 * x.iter().map(|v| v * v).sum::<f64>() + 0.7 * x[0]
            },
        );
        let err = group.verify_invariance(&tilted, &theta, 17).unwrap_err();
        assert!(matches!(err, SymmetryError::InvarianceViolated { .. }));
        // The chamber target refuses construction on the tilted density.
        assert!(FundamentalDomainTarget::verified(&tilted, &group, &theta, 17).is_err());
        assert!(FundamentalDomainTarget::verified(&good, &group, &theta, 17).is_ok());
    }

    #[test]
    fn reflected_leapfrog_is_reversible_and_confined() {
        let group = SymmetryGroup::hyperoctahedral(4, 2, 2).unwrap();
        let target = ring_target(4, 2, 2);
        // Chamber point: sign-gauged, blocks sorted.
        let q = vec![0.2, 1.0, 0.9, 0.4];
        assert!(group.is_canonical(&q).unwrap());
        let p = vec![0.3, -0.7, 1.1, 0.2];
        let eps = 0.05;
        let (q1, p1) = reflected_leapfrog_step(&group, &target, &q, &p, eps).unwrap();
        assert!(group.is_canonical(&q1).unwrap(), "step left the chamber");
        // Exact reversibility (up to summation rounding): rev∘step∘rev∘step = id.
        let rev = |p_: &[f64]| p_.iter().map(|v| -v).collect::<Vec<f64>>();
        let (q2, p2) = reflected_leapfrog_step(&group, &target, &q1, &rev(&p1), eps).unwrap();
        let tol =
            64.0 * f64::EPSILON * (1.0 + q.iter().chain(&p).fold(0.0f64, |a, &x| a.max(x.abs())));
        for (a, &b) in q2.iter().zip(&q) {
            assert!((a - b).abs() < tol, "position reversibility: {a} vs {b}");
        }
        for (a, &b) in p2.iter().zip(&rev(&p)) {
            assert!((a - b).abs() < tol, "momentum reversibility: {a} vs {b}");
        }
        // Reflection preserves the Hamiltonian exactly at the reflection instant:
        // |p| is unchanged by signed permutation.
        let (qc, pc, _) = group
            .reflect_position_momentum(&[-2.0, 0.5, 0.25, -1.0], &[3.0, -4.0, 0.0, 12.0])
            .unwrap();
        assert!(group.is_canonical(&qc).unwrap());
        let n0: f64 = [3.0f64, -4.0, 0.0, 12.0].iter().map(|x| x * x).sum();
        let n1: f64 = pc.iter().map(|x| x * x).sum();
        assert_eq!(n0.to_bits(), n1.to_bits());
    }

    #[test]
    fn reflected_leapfrog_invariant_metric_is_reversible_on_b2() {
        // B2 = hyperoctahedral group on 2 blocks of length 1. The raw
        // diagonal inverse mass [1, 4] is not G-invariant (the two
        // coordinates are one permutation orbit); the orbit-averaged
        // metric [2.5, 2.5] commutes with G, so reflection across the
        // permutation wall is reversible. The step projects any
        // supplied metric onto that invariant metric.
        let group = SymmetryGroup::hyperoctahedral(2, 1, 2).unwrap();
        let target = FnTarget::new(
            2,
            |x: &[f64]| -0.5 * x.iter().map(|v| v * v).sum::<f64>(),
            |x: &[f64], g: &mut [f64]| {
                for (gi, &xi) in g.iter_mut().zip(x) {
                    *gi = -xi;
                }
                -0.5 * x.iter().map(|v| v * v).sum::<f64>()
            },
        );
        let invariant = group.invariant_inv_mass(&[1.0, 4.0]).unwrap();
        assert_eq!(invariant, vec![2.5, 2.5]);
        let q = vec![0.1, 0.2];
        let p = vec![1.0, -0.2];
        let eps = 0.1;
        for metric in [invariant.as_slice(), &[1.0, 4.0][..]] {
            let (q1, p1) =
                reflected_leapfrog_step_metric(&group, &target, &q, &p, eps, metric).unwrap();
            assert!(group.is_canonical(&q1).unwrap());
            let rev_p1: Vec<f64> = p1.iter().map(|v| -v).collect();
            let (q2, p2) =
                reflected_leapfrog_step_metric(&group, &target, &q1, &rev_p1, eps, metric).unwrap();
            for (a, &b) in q2.iter().zip(&q) {
                assert!((a - b).abs() < 1e-13, "position reversibility: {a} vs {b}");
            }
            for (&a, &b) in p2.iter().zip(&p) {
                assert!(
                    (-a - b).abs() < 1e-13,
                    "momentum reversibility: {} vs {b}",
                    -a
                );
            }
        }
    }

    #[test]
    fn fundamental_domain_hmc_strict_eval_budget() {
        use crate::laws::{HardwareProfile, UserContract};
        use std::sync::atomic::{AtomicU64, Ordering};

        for budget in [1_000usize, 7_000] {
            let evals = Arc::new(AtomicU64::new(0));
            let e1 = Arc::clone(&evals);
            let e2 = Arc::clone(&evals);
            let target = FnTarget::new(
                2,
                move |x: &[f64]| {
                    e1.fetch_add(1, Ordering::Relaxed);
                    -0.5 * x.iter().map(|v| v * v).sum::<f64>()
                },
                move |x: &[f64], g: &mut [f64]| {
                    e2.fetch_add(1, Ordering::Relaxed);
                    for (gi, &xi) in g.iter_mut().zip(x) {
                        *gi = -xi;
                    }
                    -0.5 * x.iter().map(|v| v * v).sum::<f64>()
                },
            );
            let group = SymmetryGroup::hyperoctahedral(2, 1, 2).unwrap();
            let mut cfg = TceConfig::new(
                UserContract {
                    budget_evals: budget,
                    seed: 5,
                    ..UserContract::default()
                },
                HardwareProfile::multicore(1e-5, 2, 16, 1 << 16),
            );
            cfg.q0 = Some(Arc::new(GaussianProposal::isotropic(vec![0.0; 2], 1.0)));
            let out = run_fundamental_domain_hmc(&target, &group, &cfg, &[0.3, 1.2], 5)
                .expect("HMC driver should run within budget");
            let actual = evals.load(Ordering::Relaxed);
            assert!(
                actual <= budget as u64,
                "budget {budget}: actual calls {actual} exceed budget"
            );
            assert_eq!(
                out.n_evals, actual,
                "budget {budget}: reported evals must equal actual calls"
            );
            if actual >= budget as u64 {
                assert!(
                    !out.converged,
                    "budget {budget}: exhausted budget must not report convergence"
                );
            }
        }
    }

    #[test]
    fn fundamental_domain_tce_charges_preprocessing_and_preserves_basins() {
        use crate::laws::{HardwareProfile, UserContract};
        use std::sync::atomic::{AtomicU64, Ordering};

        let budget = 5_000usize;
        let evals = Arc::new(AtomicU64::new(0));
        let e1 = Arc::clone(&evals);
        let e2 = Arc::clone(&evals);
        let target = FnTarget::new(
            2,
            move |x: &[f64]| {
                e1.fetch_add(1, Ordering::Relaxed);
                -0.5 * x.iter().map(|v| v * v).sum::<f64>()
            },
            move |x: &[f64], g: &mut [f64]| {
                e2.fetch_add(1, Ordering::Relaxed);
                for (gi, &xi) in g.iter_mut().zip(x) {
                    *gi = -xi;
                }
                -0.5 * x.iter().map(|v| v * v).sum::<f64>()
            },
        );
        let group = SymmetryGroup::hyperoctahedral(2, 1, 2).unwrap();
        let mut cfg = TceConfig::new(
            UserContract {
                budget_evals: budget,
                seed: 5,
                ..UserContract::default()
            },
            HardwareProfile::multicore(1e-5, 2, 16, 1 << 16),
        );
        cfg.stationary = false;
        cfg.force_depth = Some(0);
        let out = run_fundamental_domain_tce(&target, &group, &cfg, &[0.3, 1.2], 5)
            .expect("TCE quotient driver should run within budget");
        let actual = evals.load(Ordering::Relaxed);
        assert_eq!(
            out.chamber.n_evals, actual,
            "reported evals must include audit + reference fitting and equal actual calls"
        );
        assert!(
            actual <= budget as u64 || !out.chamber.completed,
            "actual {actual} over budget {budget} must be reflected in completion status"
        );
        assert!(
            actual <= budget as u64,
            "shared capped counter: actual {actual} exceeds budget {budget}"
        );
        // Prepared basins survive through TCE's reference/output interface.
        assert_eq!(out.chamber.n_basins, Some(1));
        // log_z matches the original target (Z = 2π for the unnormalized
        // standard normal in d = 2), not the folded |G|·Z.
        let log_z_true = (2.0 * core::f64::consts::PI).ln();
        assert!(
            (out.chamber.log_z - log_z_true).abs() < 0.75,
            "corrected log_z {} vs original-target {}",
            out.chamber.log_z,
            log_z_true
        );
    }

    fn mixture_draw(rng: &mut Substream, centers: &[f64]) -> Vec<f64> {
        let k = (rng.uniform_f64_half_open() * centers.len() as f64) as usize;
        let c = centers[k.min(centers.len() - 1)];
        vec![c + rng.normal_f64()]
    }

    #[test]
    fn pushforward_recovers_bimodal_and_eight_mode_laws() {
        // --- Sign symmetry, 2 modes: 1/2 N(-8,1) + 1/2 N(8,1) on R. ---
        let sign = SymmetryGroup::sign_flip_blocks(1, 1, 1).unwrap();
        let mut rng = stream(5, PhaseDomain::Production, 0, StreamTag::Proposal, 0);
        let n = 20_000usize;
        let full: Vec<Vec<f64>> = (0..n)
            .map(|_| mixture_draw(&mut rng, &[-8.0, 8.0]))
            .collect();
        let in_f: Vec<Vec<f64>> = full
            .iter()
            .map(|x| sign.canonicalize(x).unwrap().0)
            .collect();
        assert!(in_f.iter().all(|x| x[0] >= 0.0));
        let pushed = sign.pushforward_uniform_group(&in_f, 9).unwrap();
        // Moments of the recovered law: E[X]=0, E[X^2]=65, E[X^4]=4483.
        let mean: f64 = pushed.iter().map(|x| x[0]).sum::<f64>() / n as f64;
        let m2: f64 = pushed.iter().map(|x| x[0] * x[0]).sum::<f64>() / n as f64;
        let m4: f64 = pushed.iter().map(|x| x[0].powi(4)).sum::<f64>() / n as f64;
        // Standard errors from the analytic moments (6-sigma gates).
        let nf = n as f64;
        assert!(mean.abs() < 6.0 * ((65.0f64) / nf).sqrt(), "mean {mean}");
        assert!(
            (m2 - 65.0).abs() < 6.0 * ((4483.0 - 65.0 * 65.0) / nf).sqrt(),
            "m2 {m2}"
        );
        // E[X^8] for (±8 + Z): sum_k C(8,2k) 8^(8-2k) E[Z^(2k)]
        // = 8^8 + 28*8^6 + 70*8^4*3 + 28*8^2*15 + 105.
        let ex8 = 8f64.powi(8) + 28.0 * 8f64.powi(6) + 210.0 * 8f64.powi(4) + 420.0 * 64.0 + 105.0;
        assert!(
            (m4 - 4483.0).abs() < 6.0 * ((ex8 - 4483.0f64.powi(2)) / nf).sqrt(),
            "m4 {m4}"
        );
        // KS distance against the analytic mixture CDF, DKW bound at delta = 1/n.
        let mut sorted: Vec<f64> = pushed.iter().map(|x| x[0]).collect();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let cdf = |x: f64| {
            f64::midpoint(
                numenomics_core::special::normal_lcdf(x + 8.0).exp(),
                numenomics_core::special::normal_lcdf(x - 8.0).exp(),
            )
        };
        let mut ks = 0.0f64;
        for (i, &x) in sorted.iter().enumerate() {
            let f = cdf(x);
            ks = ks
                .max(((i + 1) as f64 / nf - f).abs())
                .max((f - i as f64 / nf).abs());
        }
        let dkw = ((2.0 * nf).ln() / (2.0 * nf)).sqrt();
        assert!(ks < dkw, "KS {ks} vs DKW {dkw}");
        // G-invariant observable: pushforward adds exactly zero variance.
        let inv = |x: &[f64]| x[0] * x[0];
        assert!(
            pushed
                .iter()
                .zip(&in_f)
                .all(|(a, b)| inv(a).to_bits() == inv(b).to_bits())
        );

        // --- Hyperoctahedral symmetry, 8 modes at (±2,±2,±2). ---
        let hyper = SymmetryGroup::hyperoctahedral(3, 1, 3).unwrap();
        let centers: Vec<f64> = {
            let mut v = Vec::new();
            for mask in 0..8u32 {
                for j in 0..3 {
                    v.push(if mask & (1 << j) == 0 { -2.0 } else { 2.0 });
                }
            }
            v
        };
        let mode = |i: usize| {
            [
                centers[chunks(i)],
                centers[chunks(i) + 1],
                centers[chunks(i) + 2],
            ]
        };
        fn chunks(i: usize) -> usize {
            i * 3
        }
        let draws: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                let m = mode(i % 8);
                m.iter().map(|&c| c + rng.normal_f64()).collect()
            })
            .collect();
        let in_f: Vec<Vec<f64>> = draws
            .iter()
            .map(|x| hyper.canonicalize(x).unwrap().0)
            .collect();
        let pushed = hyper.pushforward_uniform_group(&in_f, 13).unwrap();
        for j in 0..3 {
            let mean_j: f64 = pushed.iter().map(|x| x[j]).sum::<f64>() / nf;
            let m2_j: f64 = pushed.iter().map(|x| x[j] * x[j]).sum::<f64>() / nf;
            assert!(
                mean_j.abs() < 6.0 * (5.0 / nf).sqrt(),
                "coord {j} mean {mean_j}"
            );
            // Var(X^2) = E[X^4] - E[X^2]^2 = (16 + 24 + 3) - 25 = 18 for
            // X = ±2 + Z (`E[X^4] = c^4 + 6 c^2 + 3` at `c = 2`).
            assert!(
                (m2_j - 5.0).abs() < 6.0 * ((16.0 + 24.0 + 3.0 - 25.0) / nf).sqrt(),
                "coord {j} m2 {m2_j}"
            );
        }
        // Each of the 8 octants gets fraction 1/8 (binomial 6-sigma gate).
        let mut oct = [0usize; 8];
        for x in &pushed {
            let mut idx = 0usize;
            for j in 0..3 {
                if x[j] > 0.0 {
                    idx |= 1 << j;
                }
            }
            oct[idx] += 1;
        }
        let tol = 6.0 * (0.125 * 0.875 / nf).sqrt();
        for (k, &c) in oct.iter().enumerate() {
            assert!(
                (c as f64 / nf - 0.125).abs() < tol,
                "octant {k}: {}",
                c as f64 / nf
            );
        }
    }

    #[test]
    fn fundamental_domain_target_density_and_gradient() {
        let group = SymmetryGroup::hyperoctahedral(4, 2, 2).unwrap();
        let inner = ring_target(4, 2, 2);
        let chamber = FundamentalDomainTarget::new(&inner, &group);
        let folded = FoldedDomainTarget::new(&inner, &group);
        let x = vec![-1.5, 0.25, 0.5, 2.0];
        let (canon, _) = group.canonicalize(&x).unwrap();
        assert!(!group.is_canonical(&x).unwrap());
        assert!(group.is_canonical(&canon).unwrap());
        // Chamber-restricted target: `-inf` outside `F` (density and
        // gradient), `|G| * pi` inside `F`.
        assert_eq!(chamber.log_density(&x), f64::NEG_INFINITY);
        let mut grad_out = vec![9.0; 4];
        assert_eq!(
            chamber.log_density_grad(&x, &mut grad_out),
            f64::NEG_INFINITY
        );
        assert!(grad_out.iter().all(|&g| g == 0.0));
        let expect = inner.log_density(&canon) + group.log_order();
        assert!((chamber.log_density(&canon) - expect).abs() < 1e-13);
        // Folded extension: density `|G| * pi(canon(x))` everywhere.
        assert!((folded.log_density(&x) - expect).abs() < 1e-13);
        assert!(
            (folded.log_density(&x) - (inner.log_density(&x) + group.log_order())).abs() < 1e-12
        );
        assert!((folded.log_density(&canon) - expect).abs() < 1e-13);
        // Gradient agrees with centred finite differences of the folded
        // density at an interior-of-chamber point (pullback through canon).
        let mut grad = vec![0.0; 4];
        folded.log_density_grad(&x, &mut grad);
        let h = 1e-6;
        for j in 0..4 {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[j] += h;
            xm[j] -= h;
            let fd = (folded.log_density(&xp) - folded.log_density(&xm)) / (2.0 * h);
            assert!(
                (grad[j] - fd).abs() < 1e-6,
                "coord {j}: analytic {} vs fd {fd}",
                grad[j]
            );
        }
        // Chamber gradient inside `F` agrees with FD of the chamber density.
        let mut grad_c = vec![0.0; 4];
        chamber.log_density_grad(&canon, &mut grad_c);
        for j in 0..4 {
            let mut xp = canon.clone();
            let mut xm = canon.clone();
            xp[j] += h;
            xm[j] -= h;
            let fd = (chamber.log_density(&xp) - chamber.log_density(&xm)) / (2.0 * h);
            assert!(
                (grad_c[j] - fd).abs() < 1e-6,
                "chamber coord {j}: analytic {} vs fd {fd}",
                grad_c[j]
            );
        }
    }

    #[test]
    fn invariance_audit_rejects_asymmetric_target_at_fixed_point() {
        // `N(1, 1)` is not sign-flip invariant, but at the fixed point
        // `theta = [0.0]` every generator fixes the point, so an audit of
        // the supplied point alone would spuriously accept it. The seeded
        // perturbations must expose the asymmetry.
        let sign = SymmetryGroup::sign_flip_blocks(1, 1, 1).unwrap();
        let shifted = FnTarget::new(
            1,
            |x: &[f64]| -0.5 * (x[0] - 1.0).powi(2),
            |x: &[f64], g: &mut [f64]| {
                g[0] = 1.0 - x[0];
                -0.5 * (x[0] - 1.0).powi(2)
            },
        );
        let err = sign.verify_invariance(&shifted, &[0.0], 7).unwrap_err();
        // Either the density audit at a perturbation or the gradient
        // equivariance audit (which already fails at the fixed point:
        // `grad(0) = 1 != -grad(0)`) may fire first; both refuse.
        assert!(
            matches!(
                err,
                SymmetryError::InvarianceViolated { .. }
                    | SymmetryError::GradientInvarianceViolated { .. }
            ),
            "expected invariance violation, got {err:?}"
        );
        assert!(FundamentalDomainTarget::verified(&shifted, &sign, &[0.0], 7).is_err());
        // A genuinely symmetric target still passes at the same fixed point.
        let symmetric = FnTarget::new(
            1,
            |x: &[f64]| -0.5 * x[0] * x[0],
            |x: &[f64], g: &mut [f64]| {
                g[0] = -x[0];
                -0.5 * x[0] * x[0]
            },
        );
        assert!(FundamentalDomainTarget::verified(&symmetric, &sign, &[0.0], 7).is_ok());
    }

    #[test]
    fn chamber_target_integrates_to_one_and_preserves_exact() {
        // 1D `N(0,1)` with the sign-flip group (`|G| = 2`): the chamber
        // target is `2 phi(x)` on `[0, inf)` and `-inf` outside, so
        // `∫_0^∞ 2 phi(x) dx = 1` exactly and `Exact` is preserved.
        use numenomics_core::oracle::NormalizationProvenance;

        use crate::nrpt::StandardNormalReference;

        let sign = SymmetryGroup::sign_flip_blocks(1, 1, 1).unwrap();
        let normal = StandardNormalReference::new(1);
        assert_eq!(normal.normalization(), NormalizationProvenance::Exact);
        let chamber = FundamentalDomainTarget::new(&normal, &sign);
        assert_eq!(chamber.normalization(), NormalizationProvenance::Exact);
        assert_eq!(chamber.log_density(&[-1.0]), f64::NEG_INFINITY);
        assert!(chamber.log_density(&[1.0]).is_finite());
        let folded = FoldedDomainTarget::new(&normal, &sign);
        assert_eq!(
            folded.normalization(),
            NormalizationProvenance::Unnormalized
        );
        // Midpoint quadrature over `[-10, 10]` of the chamber density.
        let n = 200_000u32;
        let dx = 20.0 / f64::from(n);
        let z: f64 = (0..n)
            .map(|i| {
                chamber
                    .log_density(&[-10.0 + (f64::from(i) + 0.5) * dx])
                    .exp()
                    * dx
            })
            .sum();
        assert!((z - 1.0).abs() < 1e-6, "chamber integral {z}");
        // The folded density integrates to `|G| = 2` over the same range.
        let z_fold: f64 = (0..n)
            .map(|i| {
                folded
                    .log_density(&[-10.0 + (f64::from(i) + 0.5) * dx])
                    .exp()
                    * dx
            })
            .sum();
        assert!((z_fold - 2.0).abs() < 1e-5, "folded integral {z_fold}");
    }

    #[test]
    fn bounded_uniform_is_exact_and_in_range() {
        let mut rng = stream(31, PhaseDomain::Production, 0, StreamTag::Kernel, 0);
        assert_eq!(bounded_uniform(&mut rng, 1), 0);
        for bound in [2u64, 3, 5, 16, 1000] {
            let trials = 60_000u64;
            let mut counts = vec![0u64; bound as usize];
            for _ in 0..trials {
                let v = bounded_uniform(&mut rng, bound);
                assert!(v < bound, "draw {v} out of range for bound {bound}");
                counts[v as usize] += 1;
            }
            if bound <= 16 {
                // 6-sigma binomial gate at the exact uniform mean.
                let mean = trials as f64 / bound as f64;
                let sd = (mean * (1.0 - 1.0 / bound as f64)).sqrt();
                for &c in &counts {
                    assert!(
                        (c as f64 - mean).abs() < 6.0 * sd,
                        "bound {bound}: count {c} vs mean {mean}"
                    );
                }
            }
        }
    }

    #[test]
    fn permuted_target_pulls_back_density_and_gradient() {
        // Blocked layout of a 2-hidden-unit layer-major vector:
        // blocked = [w1_0, b1_0, w2_0, w1_1, b1_1, w2_1], remainder-free.
        let perm = CoordinatePermutation::new(6, vec![0, 2, 4, 1, 3, 5]).unwrap();
        let inner = ring_target(6, 3, 2);
        let blocked = PermutedTarget::new(&inner, &perm);
        let x_blocked = vec![0.3, -1.1, 0.7, 2.0, 0.2, -0.9];
        let x_orig = perm.apply_inverse(&x_blocked).unwrap();
        assert_eq!(perm.apply(&x_orig).unwrap(), x_blocked);
        let mut grad_blocked = vec![0.0; 6];
        let lp_blocked = blocked.log_density_grad(&x_blocked, &mut grad_blocked);
        let mut grad_orig = vec![0.0; 6];
        let lp_orig = inner.log_density_grad(&x_orig, &mut grad_orig);
        assert_eq!(lp_blocked, lp_orig);
        for (i, &p) in perm.perm().iter().enumerate() {
            assert_eq!(grad_blocked[i], grad_orig[p], "coord {i}");
        }
        assert!(CoordinatePermutation::new(3, vec![0, 0, 1]).is_err());
        assert!(CoordinatePermutation::new(3, vec![0, 1]).is_err());
    }

    #[test]
    fn transform_covariance_pulls_gaussian_back_exactly() {
        use crate::tce::proposal::{GaussianProposal, Proposal};

        let group = SymmetryGroup::hyperoctahedral(7, 2, 3).unwrap();
        let d = 7;
        // PD covariance cov = A A^T + I for a fixed patterned A.
        let mut cov = vec![0.0; d * d];
        for i in 0..d {
            for j in 0..d {
                let aij = ((i * d + j) as f64) * 0.05 - 0.4;
                for k in 0..d {
                    let aik = ((i * d + k) as f64) * 0.05 - 0.4;
                    let ajk = ((j * d + k) as f64) * 0.05 - 0.4;
                    cov[i * d + j] += aik * ajk;
                }
                let _ = aij;
            }
            cov[i * d + i] += 1.0;
        }
        let mean = vec![0.3, -1.0, 2.0, 0.5, -0.2, 0.9, 4.0];
        let q = GaussianProposal::from_cov(mean.clone(), &cov).unwrap();
        let mut rng = stream(23, PhaseDomain::Production, 0, StreamTag::Kernel, 0);
        let g = group.random_element(&mut rng);
        let mean_moved = group.apply(&mean, &g).unwrap();
        let cov_moved = group.transform_covariance(&cov, &g).unwrap();
        let q_moved = GaussianProposal::from_cov(mean_moved, &cov_moved).unwrap();
        for x in [
            vec![0.1, 0.2, -0.3, 0.7, 1.1, -0.6, 0.0],
            vec![-2.0, 0.5, 0.25, -1.0, 0.0, 3.0, 1.5],
        ] {
            let gx = group.apply(&x, &g).unwrap();
            let (a, b) = (q.log_prob(&x), q_moved.log_prob(&gx));
            assert!(
                (a - b).abs() < 1e-9 * (1.0 + a.abs()),
                "log_prob {a} vs {b}"
            );
        }
    }

    #[test]
    fn fundamental_domain_hmc_recovers_full_space() {
        use crate::laws::{HardwareProfile, UserContract};

        let group = SymmetryGroup::hyperoctahedral(4, 2, 2).unwrap();
        let target = ring_target(4, 2, 2);
        let cfg = TceConfig::new(
            UserContract {
                budget_evals: 80_000,
                seed: 5,
                ..UserContract::default()
            },
            HardwareProfile::multicore(1e-5, 2, 16, 1 << 16),
        );
        let probe = vec![0.3, -1.2, 2.0, 0.7];
        let out = run_fundamental_domain_hmc(&target, &group, &cfg, &probe, 5)
            .expect("reflected HMC should run on the ring target");
        assert_ne!(out.draws.len(), 0);
        assert_eq!(
            out.draws.len(),
            out.chains.iter().map(Vec::len).sum::<usize>()
        );
        assert!(out.chains.len() >= 4);
        // All chains have equal length (lockstep batches).
        assert!(out.chains.iter().all(|c| c.len() == out.chains[0].len()));
        // Pushforward draws are full-space points of finite density with
        // block norms concentrated near the ring radius (r2 ~ 1 per block).
        for x in &out.draws {
            assert!(target.log_density(x).is_finite());
        }
        let mean_r2: f64 = out
            .draws
            .iter()
            .map(|x| {
                (0..2)
                    .map(|h| x[h * 2..(h + 1) * 2].iter().map(|v| v * v).sum::<f64>())
                    .sum::<f64>()
                    / 2.0
            })
            .sum::<f64>()
            / out.draws.len() as f64;
        assert!(
            (mean_r2 - 1.0).abs() < 0.35,
            "ring radius² should concentrate near 1, got {mean_r2}"
        );
    }

    #[test]
    fn fundamental_domain_tce_pushforward_recovers_full_space() {
        use crate::laws::{HardwareProfile, UserContract};

        let group = SymmetryGroup::hyperoctahedral(4, 2, 2).unwrap();
        let target = ring_target(4, 2, 2);
        let cfg = TceConfig::new(
            UserContract {
                budget_evals: 60_000,
                seed: 3,
                ..UserContract::default()
            },
            HardwareProfile::multicore(1e-5, 2, 16, 1 << 16),
        );
        let probe = vec![0.3, -1.2, 2.0, 0.7];
        let out = run_fundamental_domain_tce(&target, &group, &cfg, &probe, 3)
            .expect("chamber TCE should run on the ring target");
        assert!(out.invariance.n_checked > 0);
        assert!(!out.draws.is_empty(), "pushforward draws must be nonempty");
        assert_eq!(out.draws.len(), out.chamber.draws.len());
        // Canonicalizing a folded draw lands in F.
        assert!(out.chamber.draws.iter().all(|x| {
            group
                .is_canonical(&group.canonicalize(x).unwrap().0)
                .unwrap()
        }));
        // Pushforward preserves the G-invariant observable `sorted squared
        // block norms` exactly, draw by draw.
        let inv = |x: &[f64]| {
            let mut v = [0.0f64; 2];
            for h in 0..2 {
                v[h] = x[h * 2..(h + 1) * 2].iter().map(|y| y * y).sum();
            }
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v
        };
        for (full, chamber_draw) in out.draws.iter().zip(&out.chamber.draws) {
            assert_eq!(inv(full), inv(chamber_draw));
            assert!(target.log_density(full).is_finite());
        }
    }
}

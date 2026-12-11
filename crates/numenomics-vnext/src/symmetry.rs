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
//! group's generators (sign flips and adjacent transpositions generate `G`),
//! and the chamber density is `|G| * pi` with `log |G|` computed in closed form.

use numenomics_core::rng::{PhaseDomain, Substream};

use crate::sampling::{StreamTag, stream};
use crate::target::Target;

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

    /// Apply `g` to `theta`: signed block permutation, remainder fixed.
    /// `|det J| = 1` exactly (signs and shuffling are exact in floating point).
    ///
    /// # Errors
    ///
    /// Returns an error on invalid dimensions, layout, or non-finite inputs (see the error type).
    pub fn apply(&self, theta: &[f64], g: &GroupElement) -> Result<Vec<f64>, SymmetryError> {
        self.check_point(theta)?;
        self.check_element(g)?;
        let b = self.block_dim;
        let mut out = vec![0.0; self.dim];
        for i in 0..self.n_blocks {
            let s = f64::from(g.signs[i]);
            let src = g.perm[i] * b;
            out[i * b..(i + 1) * b]
                .iter_mut()
                .zip(&theta[src..src + b])
                .for_each(|(o, &x)| *o = s * x);
        }
        let covered = self.n_blocks * b;
        out[covered..].copy_from_slice(&theta[covered..]);
        Ok(out)
    }

    /// Uniform random group element from `rng` (Fisher–Yates over blocks,
    /// fair sign coins, restricted to the declared kind).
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
                let j = (rng.uniform_f64_half_open() * (i + 1) as f64) as usize;
                perm.swap(i, j.min(i));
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
        let mut signs = vec![1i8; h];
        let mut gauged: Vec<Vec<f64>> = Vec::with_capacity(h);
        for blk in 0..h {
            let src = &theta[blk * b..(blk + 1) * b];
            let first_nonzero = src.iter().find(|&&x| x != 0.0);
            if self.allows_signs() && first_nonzero.is_some_and(|&x| x < 0.0) {
                signs[blk] = -1;
            }
            let s = f64::from(signs[blk]);
            gauged.push(src.iter().map(|&x| s * x).collect());
        }
        // Sort blocks lexicographically by their gauged values.
        let mut order: Vec<usize> = (0..h).collect();
        if self.allows_permutation() {
            order.sort_by(|&a, &c| compare_blocks(&gauged[a], &gauged[c]));
        }
        let mut out = vec![0.0; self.dim];
        let mut canon_signs = vec![1i8; h];
        for (i, &src_blk) in order.iter().enumerate() {
            out[i * b..(i + 1) * b].copy_from_slice(&gauged[src_blk]);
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

    /// Whether `theta` already lies in the canonical chamber `F`.
    ///
    /// # Errors
    ///
    /// Returns an error on invalid dimensions, layout, or non-finite inputs (see the error type).
    pub fn is_canonical(&self, theta: &[f64]) -> Result<bool, SymmetryError> {
        self.check_point(theta)?;
        let (canon, g) = self.canonicalize(theta)?;
        Ok(g.is_identity() && canon == theta.to_vec())
    }

    /// Runtime invariance audit: checks `|log pi(g.theta) - log pi(theta)|`
    /// for every generator and one seeded random element per block, and
    /// *refuses* (returns [`SymmetryError::InvarianceViolated`]) if any
    /// violation exceeds the summation-error tolerance
    /// `(d + 1) * eps * max(1, |log pi(theta)|)`. A declared group is never
    /// trusted on faith. Both points outside the support (`-inf`) agree.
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
        let base = target.log_density(theta);
        let scale = if base.is_finite() {
            base.abs().max(1.0)
        } else {
            1.0
        };
        let tolerance = (self.dim + 1) as f64 * f64::EPSILON * scale;
        let mut probes = self.generators();
        let mut rng = stream(seed, PhaseDomain::Production, 0, StreamTag::Kernel, 0);
        for _ in 0..self.n_blocks {
            probes.push(self.random_element(&mut rng));
        }
        let mut max_violation = 0.0f64;
        let mut n_checked = 0usize;
        for g in &probes {
            let moved = self.apply(theta, g)?;
            let v = target.log_density(&moved);
            let violation = match (base.is_finite(), v.is_finite()) {
                (true, true) => (v - base).abs(),
                (false, false) => 0.0,
                _ => f64::INFINITY,
            };
            max_violation = max_violation.max(violation);
            n_checked += 1;
        }
        if max_violation > tolerance {
            return Err(SymmetryError::InvarianceViolated {
                violation: max_violation,
                tolerance,
                n_checked,
            });
        }
        Ok(InvarianceReport {
            max_violation,
            tolerance,
            n_checked,
        })
    }

    /// Reflect `(q, p)` into the chamber: apply the canonicalizing element
    /// `g(q)` to both position and momentum. This is the exact billiard
    /// reflection across chamber walls composed into one signed permutation:
    /// symplectic, volume preserving (`|det J| = 1`), energy preserving for
    /// any `G`-invariant potential, and the identity on `F` itself.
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
    /// # Errors
    ///
    /// Returns an error on invalid dimensions, layout, or non-finite inputs (see the error type).
    pub fn pushforward_uniform_group(
        &self,
        draws_in_f: &[Vec<f64>],
        seed: u64,
    ) -> Result<Vec<Vec<f64>>, SymmetryError> {
        let mut out = Vec::with_capacity(draws_in_f.len());
        for (i, x) in draws_in_f.iter().enumerate() {
            let mut rng = stream(
                seed,
                PhaseDomain::Production,
                i as u64,
                StreamTag::Kernel,
                0,
            );
            let g = self.random_element(&mut rng);
            out.push(self.apply(x, &g)?);
        }
        Ok(out)
    }
}

fn compare_blocks(a: &[f64], b: &[f64]) -> core::cmp::Ordering {
    for (&x, &y) in a.iter().zip(b) {
        let ord = x.partial_cmp(&y).unwrap_or(core::cmp::Ordering::Equal);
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
    /// Group elements checked (generators plus seeded random elements).
    pub n_checked: usize,
}

/// The chamber-restricted target: `pi_F(theta) = |G| * pi(canon(theta))`,
/// a density on all of `R^d` (constant on chambers) whose restriction to
/// `F` is the normalized chamber law. Gradients are the exact pullback
/// through the canonicalizing signed permutation (orthogonal, so the
/// transpose is its inverse signed permutation).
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
        if x.len() != self.dim() {
            return f64::NEG_INFINITY;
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
        let Ok((canon, g)) = self.group.canonicalize(x) else {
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
        self.inner.normalization()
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
    if q.len() != group.dim() || p.len() != group.dim() {
        return Err(SymmetryError::Dimension {
            expected: group.dim(),
            actual: q.len().min(p.len()),
        });
    }
    if !(eps > 0.0) || !eps.is_finite() {
        return Err(SymmetryError::Layout(
            "step size must be positive and finite",
        ));
    }
    let folded = FundamentalDomainTarget::new(target, group);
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
        .map(|(&qi, &ph)| qi + eps * ph)
        .collect();
    let (q_new, mut p_new, _) = group.reflect_position_momentum(&q_drift, &p_half)?;
    let lp2 = folded.log_density_grad(&q_new, &mut grad);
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
                numenomics_ir::special::normal_lcdf(x + 8.0).exp(),
                numenomics_ir::special::normal_lcdf(x - 8.0).exp(),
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
            assert!(
                (m2_j - 5.0).abs() < 6.0 * ((16.0 + 8.0 + 3.0 - 25.0) / nf).sqrt(),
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
        let folded = FundamentalDomainTarget::new(&inner, &group);
        let x = vec![-1.5, 0.25, 0.5, 2.0];
        let (canon, _) = group.canonicalize(&x).unwrap();
        // Density: |G| * pi(canon) = pi(x) * |G| by invariance.
        let expect = inner.log_density(&canon) + group.log_order();
        assert!((folded.log_density(&x) - expect).abs() < 1e-13);
        assert!(
            (folded.log_density(&x) - (inner.log_density(&x) + group.log_order())).abs() < 1e-12
        );
        // Gradient agrees with centred finite differences of the folded density.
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
    }
}

//! **Numenomics Cascade vNext**: `CertifiedCore` & `AutoHorizon-SPDMP`.
//!
//! Pure-Rust, `wasm32`-clean by default (`--no-default-features` disables `rayon` and uses
//! zero OS threads, filesystem, sockets, or `std::time`). All randomness is driven by
//! deterministic counter-based `Philox-4x32-10` [`numenomics_core::rng::Substream`]s.
//!
//! # Modules
//! - [`enclosure`]: Outward-rounded IEEE-754 interval arithmetic, ULP-safe transcendental
//!   enclosures (`exp`, `ln`, `erf`, `erfc`), 2nd-order quadratic Taylor enclosures, exact
//!   closed-form 1D Gaussian & tilted-Gaussian cell integrals, and exact truncated-normal /
//!   tilted-uniform cell sampling.
//! - [`cert_core`]: `CertifiedCore` with zero-magic-number cost admission law ($C^*(h) \le B$),
//!   best-first gap refinement, explicit exterior tail honesty, All-Events `T1` TV certificates,
//!   Theorem-B finite-sample Hoeffding stratification, Rhee-Glynn randomized bracket unbiasing,
//!   blockwise certification, and independent replayable proof verification.
//! - [`spdmp`]: `AutoHorizon-SPDMP` event engine featuring 1D ray Taylor-model certified
//!   thinning, exact analytic log-barrier simulation & pole-aware horizons, state-dependent
//!   interacting Ising inclusion-mask Sticky Zig-Zag with zero-alloc implicit lattice
//!   neighbors, windowed conservative-parallel Sticky Zig-Zag (bit-identical to sequential),
//!   and global-clock Sticky Bouncy Particle Sampler (`StickyBps`).

pub mod cert_core;
pub mod enclosure;
pub mod spdmp;

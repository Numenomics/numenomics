---
status: proposed
---

# Stan and C-ABI Bridge Architecture

`numenomics-stan` loads BridgeStan 2.9.0+ shared libraries directly via `libloading` rather than spawning `cmdstan` CLI subprocesses or wrapping the `bridgestan` crate opaquely, inspecting `bs_model_info()` at load time to enforce `STAN_THREADS=true` safety. All other native foreign targets (Julia, C/C++, Numba `@cfunc`, JAX XLA FFI) cross a single panic-safe `extern "C"` seam (`numenomics-ffi`) built on opaque handles, a versioned `NumenomicsOracleVTable`, and zero-copy column-major / Arrow C Data Interface buffers.

## Considered Options

- **Wrap the upstream `bridgestan` Rust crate directly:** Rejected. The upstream wrapper does not provide the `STAN_THREADS=true` inspection and automatic isolated $N$-process worker-pool fallback (`bridgestan#336`) already proven in `apin-broker`, nor direct control over per-worker `bs_rng*` lifetimes and `DensitySemantics` enforcement.
- **Require `STAN_THREADS=true` unconditionally and reject all other Stan `.so` files:** Rejected. Many existing `cmdstanr` / `posteriordb` compiled models omit `STAN_THREADS=true`; safe automatic fallback (mutex serialization or isolated process pool) preserves out-of-the-box ergonomics without risking autodiff arena data races.
- **Expose internal Rust traits over dynamic Rust ABI (`abi_stable`):** Rejected. Adds macro complexity and still cannot be consumed from C, Julia `ccall`, or Python `ctypes`/Numba.

## Consequences

- **Zero concurrent autodiff UB:** Non-`STAN_THREADS` Stan libraries never run concurrent reverse-mode sweeps in one address space.
- **Explicit `propto` / `jacobian` safety:** `DensitySemantics` maps directly onto BridgeStan's `(propto, jacobian)` parameters, preventing silent corruption of marginal likelihoods (Papers 04, 06, 08).
- **Deterministic `generated quantities`:** Each worker `Evaluator` owns an independent `bs_rng*` seeded from the `Substream` hierarchy and destroys `bs_model*` before unloading the `libloading::Library`.
- **Zero-UB C ABI firewall:** Every `numenomics-ffi` entry point wraps execution in `std::panic::catch_unwind`, guaranteeing Rust panics never unwind into C, Julia, or Python callers.

---
status: proposed
---

# Acyclic Crate Layering and WASM Seam

The `numenomics` workspace enforces a strict five-layer acyclic crate DAG where **Layer 0 (`numenomics-core`)**, **Layer 1 (`numenomics-diag`)**, and **Layer 2a (`numenomics-algo`, default features)** are pure Rust with zero OS I/O, zero thread spawning, zero dynamic library loading, and zero GPU dependencies, compiling natively to `wasm32-unknown-unknown` with `+simd128`. Native concurrency (`rayon`), BridgeStan dynamic loading (`numenomics-stan`), GPU kernels (`numenomics-gpu`), and foreign language bindings (`numenomics-ffi`, `numenomics-py`, `numenomics-r`) live exclusively above or beside that seam.

## Considered Options

- **Single monolithic `numenomics` crate with `#[cfg(not(target_arch = "wasm32"))]` everywhere:** Rejected. Conditional compilation spreads OS/GPU/FFI assumptions across algorithm files, breaks compile-time verification of WASM cleanliness, and forces R CRAN vendoring and browser builds to pull in `cubecl`/`cudarc`/`pyo3` dependency trees.
- **Require multi-threaded `wasm-bindgen-rayon` as the default browser target:** Rejected. Multi-threaded WASM requires nightly Rust (`-Z build-std`), `SharedArrayBuffer`, and strict COOP/COEP HTTP headers that break embedding on standard static documentation hosts and notebooks. Single-threaded `+simd128` works on stable Rust everywhere; multi-threaded WASM remains an opt-in build profile.

## Consequences

- **Zero-server browser visualizations:** `numenomics-wasm` links directly against `numenomics-core`, `numenomics-diag`, and `numenomics-algo`, running real NUTS, Paper 01/04 samplers, and Paper 14 `HZ-PSIS` diagnostics in the browser using the exact same Rust implementations as native CPU.
- **Minimal CRAN and wheel dependency closures:** `numenomics-r` depends on `numenomics-engine` without `numenomics-gpu` by default, keeping the CRAN `vendor.tar.xz` tarball small and fast to compile offline.
- **CI-enforced seam integrity:** Every pull request runs `cargo check --target wasm32-unknown-unknown` on `core`, `diag`, `algo`, and `wasm`, catching accidental OS or GPU dependency leaks immediately.

---
status: proposed
---

# R, Python, and Julia Language Binding Strategy

`numenomics` builds thin, zero-logic leaf adapters tailored to each ecosystem's native distribution and zero-copy idioms: **`extendr` / `rextendr`** for R (targeting CRAN and `posterior`/`cmdstanr`), **`pyo3 0.30` + `maturin 1.14` + `dlpark` + `pyo3-arrow`** for Python (targeting GIL-free native/DLPack execution and ArviZ), and **`numenomics-ffi` (`extern "C"`) + `BinaryBuilder.jl` / Yggdrasil JLL + `ccall`** for Julia (targeting `LogDensityProblems.jl`). All three share a canonical column-major `[n_draws, n_chains, n_params]` archive layout.

## Considered Options

- **R: `savvy` instead of `extendr` / `rextendr`:** Rejected. While `savvy` produces a slightly smaller generated binding surface, `rextendr::vendor_crates()` automates CRAN-mandated 100% offline vendoring (`vendor.tar.xz`, `.cargo/config.toml`, Windows 260-character path handling) and is battle-tested across major CRAN Rust packages. Keeping `numenomics-r` strictly thin avoids `extendr` macro bloat while securing turnkey CRAN compliance for our primary Stan/R audience.
- **Julia: `jlrs` (`0.24.x`) instead of C ABI + Yggdrasil JLL:** Rejected. `jlrs` couples binary builds tightly to specific Julia runtime versions and GC-rooting boilerplate; `ccall` + `@cfunction` over `numenomics-ffi` delivers zero-GC hot loops, trivial `LogDensityProblems.jl` integration, and automatic cross-platform binaries via `numenomics_jll`.
- **Python: Pure `ctypes`/`cffi` over `numenomics-ffi` instead of `pyo3`:** Rejected. `pyo3 0.30` + `maturin` provides safe `PyCapsule` DLPack (`dlpark`) GPU tensor exchange, zero-copy NumPy strided views, `pyo3-arrow`, and idiomatic exception handling while still accepting raw C function pointers (`Numba @cfunc`, `ctypes`, JAX XLA FFI) to stay completely GIL-free in hot loops.
- **Row-major `[n_chains, n_draws, n_params]` canonical draw layout:** Rejected. Forces an expensive full-archive transpose in R (`posterior::draws_array`) and Julia (`Array{Float64, 3}`); column-major `[n_draws, n_chains, n_params]` is zero-copy in both R and Julia and an $O(1)$ strided `F`-contiguous view in NumPy/ArviZ.

## Consequences

- **One engine, zero duplicated math:** Bug fixes and new papers in `numenomics-algo` / `numenomics-diag` propagate simultaneously to R, Python, Julia, and Rust.
- **Three-tier Python performance clarity:** BridgeStan/C-pointer Oracles run 100% GIL-free; JAX/PyTorch batched DLPack Oracles amortize GIL cost across batch size $B$; plain Python callbacks work for prototyping but are explicitly stamped `gil_bound` in provenance.
- **CRAN packaging discipline:** Workspace dependencies used by `numenomics-r` (Layers 0–3 without GPU) must remain pure-Rust or cleanly vendorable offline with no network access during `R CMD INSTALL`.

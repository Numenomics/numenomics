//! Deterministic data parallelism.
//!
//! Every parallel task is indexed and draws its randomness from its own counter-based
//! substream, so `par_map` returns bit-identical results with and without the `parallel`
//! feature (Rayon) and for any worker count.

#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
pub use numenomics_vnext_parallel::{par_for_each_mut, par_map};

/// Map `f` over `0..n` (serial WASM-clean build).
#[cfg(not(all(feature = "parallel", not(target_arch = "wasm32"))))]
pub fn par_map<T, F>(n: usize, f: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize) -> T + Sync + Send,
{
    (0..n).map(f).collect()
}

/// Apply `f` to every element of `items` mutably (serial WASM-clean build).
#[cfg(not(all(feature = "parallel", not(target_arch = "wasm32"))))]
pub fn par_for_each_mut<T, F>(items: &mut [T], f: F)
where
    T: Send,
    F: Fn(usize, &mut T) + Sync + Send,
{
    for (i, t) in items.iter_mut().enumerate() {
        f(i, t);
    }
}

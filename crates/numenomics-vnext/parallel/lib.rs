//! Deterministic Rayon operations and native parallel backend dependencies.
//! This crate is excluded from wasm32, where faer/rayon's spindle dependency
//! has no atomic-wait implementation.

/// Map `f` over `0..n`, in parallel when the `parallel` feature is enabled.
pub fn par_map<T, F>(n: usize, f: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize) -> T + Sync + Send,
{
    use rayon::prelude::*;
    (0..n).into_par_iter().map(f).collect()
}

/// Apply `f` to every element of `items` mutably, in parallel when enabled.
pub fn par_for_each_mut<T, F>(items: &mut [T], f: F)
where
    T: Send,
    F: Fn(usize, &mut T) + Sync + Send,
{
    use rayon::prelude::*;
    items.par_iter_mut().enumerate().for_each(|(i, t)| f(i, t));
}

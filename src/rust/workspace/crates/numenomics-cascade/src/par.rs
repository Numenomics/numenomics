//! Deterministic data parallelism.
//!
//! Every parallel task is indexed and draws its randomness from its own counter-based
//! substream, so `par_map` returns bit-identical results with and without the `parallel`
//! feature (Rayon) and for any worker count.

#[cfg(feature = "parallel")]
std::thread_local! {
    /// Nesting depth of caller-thread-only serial execution scopes.
    static FORCE_SERIAL: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

/// Runs `f` with [`par_map`] and [`par_for_each_mut`] executing strictly on the calling
/// thread, guaranteeing zero Rayon cross-thread hops for `CallerThreadOnly` FFI callbacks.
pub fn with_serial_execution<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(feature = "parallel")]
    {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                FORCE_SERIAL.with(|depth| depth.set(depth.get().saturating_sub(1)));
            }
        }
        FORCE_SERIAL.with(|depth| depth.set(depth.get() + 1));
        let _guard = Reset;
        f()
    }
    #[cfg(not(feature = "parallel"))]
    {
        f()
    }
}

#[cfg(feature = "parallel")]
/// Map `f` over `0..n`, in parallel when the `parallel` feature is enabled (unless
/// running inside [`with_serial_execution`]).
pub fn par_map<T, F>(n: usize, f: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize) -> T + Sync + Send,
{
    if FORCE_SERIAL.with(core::cell::Cell::get) > 0 {
        return (0..n).map(f).collect();
    }
    use rayon::prelude::*;
    (0..n).into_par_iter().map(f).collect()
}

#[cfg(feature = "parallel")]
/// Apply `f` to every element of `items` mutably, in parallel when enabled (unless
/// running inside [`with_serial_execution`]).
pub fn par_for_each_mut<T, F>(items: &mut [T], f: F)
where
    T: Send,
    F: Fn(usize, &mut T) + Sync + Send,
{
    if FORCE_SERIAL.with(core::cell::Cell::get) > 0 {
        for (i, t) in items.iter_mut().enumerate() {
            f(i, t);
        }
        return;
    }
    use rayon::prelude::*;
    items.par_iter_mut().enumerate().for_each(|(i, t)| f(i, t));
}

/// Map `f` over `0..n` (serial WASM-clean build).
#[cfg(not(feature = "parallel"))]
pub fn par_map<T, F>(n: usize, f: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize) -> T + Sync + Send,
{
    (0..n).map(f).collect()
}

/// Apply `f` to every element of `items` mutably (serial WASM-clean build).
#[cfg(not(feature = "parallel"))]
pub fn par_for_each_mut<T, F>(items: &mut [T], f: F)
where
    T: Send,
    F: Fn(usize, &mut T) + Sync + Send,
{
    for (i, t) in items.iter_mut().enumerate() {
        f(i, t);
    }
}

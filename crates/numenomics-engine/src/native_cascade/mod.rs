//! Self-hosted native `.num` -> `ReducedPosterior` -> Cascade [`Target`] session.
//!
//! Eliminates runtime `stanc3` / C++ / `BridgeStan` compilation during evaluation and
//! provides one unified execution path for both `num_bench` and `numenomics-worker`
//! across all three Cascade regimes:
//!
//! 1. [`CascadeRegime::FullNative`]: native `.num` compiled through the full certified
//!    pass stack (`optimize = 6, certified = true`: Passes 2–6).
//! 2. [`CascadeRegime::Ported`]: zero-`stanc` `.stan` import via `numenomics-stan-import`
//!    compiled through the full certified pass stack (`optimize = 6, certified = true`).
//! 3. [`CascadeRegime::BlackBox`]: native `.num` compiled via `compile_black_box`
//!    (Pass 0 + Pass 6 support bijectors only; Passes 2–5 disabled), evaluated strictly as
//!    an opaque `(logp, grad)` Cascade target.

mod collapsed_core;
mod config;
mod data;
mod reconstruct;
mod session;
mod target;
mod zero_dim;

#[cfg(test)]
#[allow(clippy::cast_precision_loss, clippy::many_single_char_names)]
mod tests;
#[cfg(test)]
#[allow(clippy::cast_precision_loss, clippy::many_single_char_names)]
mod tests_provenance;
#[cfg(test)]
#[allow(clippy::cast_precision_loss, clippy::many_single_char_names)]
mod tests_transport;

pub use config::{
    BenchOutput, CascadeRegime, NativeFlatRunResult, NativeLaplaceResult, NativeOptimizeResult,
    NativePathfinderResult, NativeRunConfig, NativeRunResult, ParityProbeResult,
};
pub use data::{load_bound_data_from_file, load_bound_data_from_value};
pub use numenomics_passes::{
    audit_normalization_provenance, audit_normalization_provenance_with_data,
};
pub use target::ReducedPosteriorTarget;

use std::sync::{Arc, Mutex, OnceLock};

use numenomics_cascade::cascade::engine::LogZReliability;
use numenomics_core::oracle::NormalizationProvenance;
use numenomics_ir::ModelGraph;
use numenomics_passes::{FlatReconstructPlan, ReducedPosterior};

/// Maximum number of distinct thread-count Rayon pools retained in [`cached_rayon_pool`].
const MAX_CACHED_RAYON_POOLS: usize = 8;

/// Return a cached, pre-warmed Rayon thread pool of size `k` so repeated `NativeCascadeSession`
/// calls with `threads = Some(k)` avoid OS thread spawn/teardown and cold-worker wakeup stalls.
///
/// The cache is bounded to [`MAX_CACHED_RAYON_POOLS`] entries (LRU eviction) so long-lived
/// embedders varying `k` do not accumulate OS threads unboundedly.
///
/// Note: Rayon worker threads do not survive POSIX `fork()`; embedders that fork must do so
/// before invoking multi-threaded native Cascade sessions.
fn cached_rayon_pool(k: usize) -> Result<Arc<rayon::ThreadPool>, String> {
    type CachedRayonPools = Mutex<Vec<(usize, Arc<rayon::ThreadPool>)>>;
    static POOLS: OnceLock<CachedRayonPools> = OnceLock::new();
    let cache = POOLS.get_or_init(|| Mutex::new(Vec::with_capacity(MAX_CACHED_RAYON_POOLS)));
    {
        let mut guard = cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(pos) = guard.iter().position(|(n, _)| *n == k) {
            let entry = guard.remove(pos);
            let pool = Arc::clone(&entry.1);
            guard.push(entry);
            return Ok(pool);
        }
    }
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(k)
            .build()
            .map_err(|e| format!("build rayon thread pool ({k}): {e}"))?,
    );
    // Pre-warm worker threads once so the first parallel stage sees zero thread-boot stall.
    pool.broadcast(|_| {});
    let evicted = {
        let mut guard = cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(pos) = guard.iter().position(|(n, _)| *n == k) {
            let entry = guard.remove(pos);
            let existing = Arc::clone(&entry.1);
            guard.push(entry);
            return Ok(existing);
        }
        let evicted = if guard.len() >= MAX_CACHED_RAYON_POOLS {
            Some(guard.remove(0).1)
        } else {
            None
        };
        guard.push((k, Arc::clone(&pool)));
        evicted
    };
    // Drop any evicted pool outside the mutex so thread teardown never blocks cache readers.
    drop(evicted);
    Ok(pool)
}

/// Output slot specification mapping reconstructed `Draw` entries into Stan-ordered columns.
#[derive(Clone, Debug)]
struct OutputSlot {
    /// Variable or emit name in `Draw::values`.
    var_name: String,
    /// Shape of the variable/emit in row-major `.num` order.
    shape: Vec<usize>,
    /// Linear element index into `Draw::values[var_name]` (column-major for 2D Stan matrices).
    row_major_index: usize,
    /// Stan-style 1-based column name (e.g. `mu`, `theta.1`, `A.2.1`).
    stan_name: String,
}

/// Mapping from reduced `q` + reconstructed `Draw` into original continuous unconstrained vector.
#[derive(Clone, Debug)]
struct UnconstrainedSlot {
    var_name: String,
    /// If the parameter survived into `post_constrained`, copy directly from `q[u_off..u_off+u_len]`.
    surviving_q_range: Option<(usize, usize)>,
    /// Otherwise (Pass 4 eliminated or Pass 5 non-centered — both `Support::Real`), copy from `Draw`.
    expected_len: usize,
}

/// Ready-to-run self-hosted native Cascade session for one `.num` or imported `.stan` model.
#[derive(Debug)]
pub struct NativeCascadeSession {
    regime: CascadeRegime,
    posterior: Arc<ReducedPosterior>,
    model_graph: Option<ModelGraph>,
    provenance: NormalizationProvenance,
    compile_s: f64,
    certificates_verified: usize,
    passes_fired: Vec<String>,
    output_slots: Vec<OutputSlot>,
    param_names: Vec<String>,
    unc_slots: Vec<UnconstrainedSlot>,
    unc_dim: usize,
    flat_plan: Option<FlatReconstructPlan>,
    import_warnings: Vec<String>,
}

struct WorkerDiagMeta<'a> {
    regime: &'a str,
    optimize_level: u8,
    reduced_dim: usize,
    constrained_dim: usize,
    passes_fired: &'a [String],
    certificates_verified: usize,
    model_hash: &'a str,
    n_faults: u64,
    compile_s: f64,
    reconstruct_s: f64,
    log_z: Option<f64>,
    log_z_lb: Option<f64>,
    log_z_ub: Option<f64>,
    log_z_se: Option<f64>,
    log_z_reliability: Option<LogZReliability>,
}

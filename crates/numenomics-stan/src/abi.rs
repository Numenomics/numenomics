//! Raw `BridgeStan` 2.9 C ABI bindings, strict `KEY=VALUE` `bs_model_info()` parser,
//! keep-loaded unload protection (`bridgestan#111`), and process-global non-threaded AD lock.

use std::collections::{BTreeMap, HashMap};
use std::ffi::{CStr, CString, c_char, c_int, c_uint};
use std::fmt;
use std::mem::ManuallyDrop;
use std::path::{Path, PathBuf};
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use libloading::Library;
use numenomics_core::oracle::DerivativeSource;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Process-global lock protecting Stan Math's global `AutodiffStackStorage` whenever
/// a non-`STAN_THREADS` `BridgeStan` library is used in-process.
///
/// Covers `bs_model_construct`, EVERY evaluation call (`bs_log_density*`,
/// `bs_param_constrain`, `bs_param_unconstrain`), RNG construction/destruction, AND
/// `bs_model_destruct` across ALL non-threaded handles in the process.
pub(crate) static STAN_GLOBAL_AD_LOCK: Mutex<()> = Mutex::new(());

/// Acquire the process-global Stan AD lock, recovering cleanly from poison.
pub(crate) fn lock_global_stan_ad() -> MutexGuard<'static, ()> {
    STAN_GLOBAL_AD_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Monotonic process-unique identifier assigned to each loaded [`BridgeStanLibrary`].
///
/// Prevents passing a [`BridgeStanRng`] created by one DSO into a [`BridgeStanModel`]
/// loaded from a different DSO (whose C++ `bs_rng` ABI/layout may differ).
static NEXT_LIBRARY_ID: AtomicU64 = AtomicU64::new(1);

/// Process-global keep-loaded library cache (`bridgestan#111`).
///
/// Threaded Stan/TBB shared libraries can deadlock during `dlclose` / TLS teardown.
/// Keeping each loaded `Library` mapped for process lifetime guarantees it is never
/// unloaded while `bs_model_destruct` and `bs_rng_destruct` still run on handle drop.
static LOADED_LIBRARIES: OnceLock<Mutex<HashMap<PathBuf, Arc<BridgeStanLibrary>>>> =
    OnceLock::new();

/// Opaque `BridgeStan` `bs_model` handle.
#[derive(Debug)]
#[repr(C)]
pub struct BsModel {
    _private: [u8; 0],
}

/// Opaque `BridgeStan` `bs_rng` handle.
#[derive(Debug)]
#[repr(C)]
pub struct BsRng {
    _private: [u8; 0],
}

/// `BridgeStan` C ABI semantic version read from `bs_major_version`, `bs_minor_version`,
/// and `bs_patch_version`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BridgeStanAbiVersion {
    /// Major ABI version (must equal `2`).
    pub major: i32,
    /// Minor ABI version (must be `>= 0`).
    pub minor: i32,
    /// Patch ABI version.
    pub patch: i32,
}

impl fmt::Display for BridgeStanAbiVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

/// Parsed build-flag metadata from `bs_model_info()`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BridgeStanBuildFlags {
    /// `true` ONLY when `STAN_THREADS=true` appears as an exact `KEY=VALUE` line.
    pub stan_threads: bool,
    /// `true` ONLY when `BRIDGESTAN_AD_HESSIAN=true` appears as an exact `KEY=VALUE` line.
    pub ad_hessian: bool,
    /// Honest derivative provenance for Hessian and HVP evaluations:
    /// [`DerivativeSource::ExactAd`] ONLY when `ad_hessian == true`, otherwise
    /// [`DerivativeSource::FiniteDifference`].
    pub hessian_source: DerivativeSource,
    /// All trimmed `KEY=VALUE` entries parsed line-by-line from `bs_model_info()`.
    pub entries: BTreeMap<String, String>,
}

/// Parse `bs_model_info()` strictly line-by-line into `KEY=VALUE` pairs.
///
/// Never checks substring presence: `BRIDGESTAN_AD_HESSIAN=false` (emitted by
/// `BridgeStan` 2.9 when finite differences are used) is parsed as `ad_hessian = false`
/// and [`DerivativeSource::FiniteDifference`].
#[must_use]
pub fn parse_model_info(info: &str) -> BridgeStanBuildFlags {
    let mut entries = BTreeMap::new();
    for line in info.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some((raw_key, raw_val)) = trimmed.split_once('=') {
            let key = raw_key.trim();
            let val = raw_val.trim();
            if !key.is_empty() {
                entries.insert(key.to_owned(), val.to_owned());
            }
        }
    }

    let stan_threads = entries.get("STAN_THREADS").map(String::as_str) == Some("true");
    let ad_hessian = entries.get("BRIDGESTAN_AD_HESSIAN").map(String::as_str) == Some("true");
    let hessian_source = if ad_hessian {
        DerivativeSource::ExactAd
    } else {
        DerivativeSource::FiniteDifference
    };

    BridgeStanBuildFlags {
        stan_threads,
        ad_hessian,
        hessian_source,
        entries,
    }
}

/// Errors produced when loading or invoking a `BridgeStan` shared library.
#[derive(Debug, Error)]
pub enum BridgeStanError {
    /// Failed to load shared library or resolve a required C ABI symbol.
    #[error("failed to load BridgeStan library or symbol: {0}")]
    LibraryLoad(String),
    /// Library ABI version did not satisfy `major == 2 && minor >= 0`.
    #[error("incompatible BridgeStan ABI version {actual} (expected major == 2, minor >= 0)")]
    IncompatibleAbiVersion {
        /// Version reported by the shared library.
        actual: BridgeStanAbiVersion,
    },
    /// Invalid interior NUL byte in a C string argument.
    #[error("string contains interior NUL byte: {0}")]
    InvalidCString(#[from] std::ffi::NulError),
    /// Model or RNG construction failed with a Stan error message.
    #[error("BridgeStan construction failed: {0}")]
    ConstructFailed(String),
    /// Evaluation call returned a non-zero status code.
    #[error("BridgeStan evaluation failed: {0}")]
    EvaluationFailed(String),
    /// UTF-8 decoding failed for a string returned by `BridgeStan`.
    #[error("BridgeStan returned invalid UTF-8 string: {0}")]
    InvalidUtf8(#[from] std::str::Utf8Error),
    /// Invalid dimension or negative count returned by `BridgeStan`.
    #[error("BridgeStan returned invalid count/dimension: {0}")]
    InvalidDimension(String),
    /// Invalid configuration (e.g., attesting `Exact` normalization when `propto = true`).
    #[error("invalid BridgeStan configuration: {0}")]
    InvalidConfig(String),
    /// `BridgeStanRng` was constructed from a different shared library than `BridgeStanModel`.
    #[error(
        "BridgeStan DSO mismatch: model belongs to library_id={model_library_id}, rng belongs to library_id={rng_library_id}"
    )]
    LibraryMismatch {
        /// Unique ID of the model's loaded `BridgeStanLibrary`.
        model_library_id: u64,
        /// Unique ID of the RNG's loaded `BridgeStanLibrary`.
        rng_library_id: u64,
    },
    /// Worker process / IPC error.
    #[error("BridgeStan worker error: {0}")]
    Worker(String),
    /// I/O error (e.g. hashing shared library file).
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

type BsModelConstructFn =
    unsafe extern "C" fn(*const c_char, c_uint, *mut *mut c_char) -> *mut BsModel;
type BsModelDestructFn = unsafe extern "C" fn(*mut BsModel);
type BsFreeErrorMsgFn = unsafe extern "C" fn(*mut c_char);
type BsNameFn = unsafe extern "C" fn(*const BsModel) -> *const c_char;
type BsModelInfoFn = unsafe extern "C" fn(*const BsModel) -> *const c_char;
type BsParamUncNumFn = unsafe extern "C" fn(*const BsModel) -> c_int;
type BsParamNumFn = unsafe extern "C" fn(*const BsModel, bool, bool) -> c_int;
type BsParamNamesFn = unsafe extern "C" fn(*const BsModel, bool, bool) -> *const c_char;
type BsParamUncNamesFn = unsafe extern "C" fn(*const BsModel) -> *const c_char;
type BsLogDensityFn = unsafe extern "C" fn(
    *const BsModel,
    bool,
    bool,
    *const f64,
    *mut f64,
    *mut *mut c_char,
) -> c_int;
type BsLogDensityGradientFn = unsafe extern "C" fn(
    *const BsModel,
    bool,
    bool,
    *const f64,
    *mut f64,
    *mut f64,
    *mut *mut c_char,
) -> c_int;
type BsLogDensityHessianFn = unsafe extern "C" fn(
    *const BsModel,
    bool,
    bool,
    *const f64,
    *mut f64,
    *mut f64,
    *mut f64,
    *mut *mut c_char,
) -> c_int;
type BsLogDensityHvpFn = unsafe extern "C" fn(
    *const BsModel,
    bool,
    bool,
    *const f64,
    *const f64,
    *mut f64,
    *mut f64,
    *mut *mut c_char,
) -> c_int;
type BsParamConstrainFn = unsafe extern "C" fn(
    *const BsModel,
    bool,
    bool,
    *const f64,
    *mut f64,
    *mut BsRng,
    *mut *mut c_char,
) -> c_int;
type BsParamUnconstrainFn =
    unsafe extern "C" fn(*const BsModel, *const f64, *mut f64, *mut *mut c_char) -> c_int;
type BsRngConstructFn = unsafe extern "C" fn(c_uint, *mut *mut c_char) -> *mut BsRng;
type BsRngDestructFn = unsafe extern "C" fn(*mut BsRng);

/// Resolved function pointers for the `BridgeStan` 2.9 C ABI.
#[allow(clippy::struct_field_names)]
struct BridgeStanSymbols {
    bs_model_construct: BsModelConstructFn,
    bs_model_destruct: BsModelDestructFn,
    bs_free_error_msg: BsFreeErrorMsgFn,
    bs_name: Option<BsNameFn>,
    bs_model_info: BsModelInfoFn,
    bs_param_unc_num: BsParamUncNumFn,
    bs_param_num: BsParamNumFn,
    bs_param_names: BsParamNamesFn,
    bs_param_unc_names: BsParamUncNamesFn,
    bs_log_density: BsLogDensityFn,
    bs_log_density_gradient: BsLogDensityGradientFn,
    bs_log_density_hessian: BsLogDensityHessianFn,
    bs_log_density_hvp: BsLogDensityHvpFn,
    bs_param_constrain: BsParamConstrainFn,
    bs_param_unconstrain: BsParamUnconstrainFn,
    bs_rng_construct: BsRngConstructFn,
    bs_rng_destruct: BsRngDestructFn,
}

/// Loaded `BridgeStan` 2.9 shared library with keep-loaded unload protection (`bridgestan#111`).
///
/// The underlying `libloading::Library` is deliberately kept mapped via [`ManuallyDrop`]
/// and a process-global cache so threaded Stan/TBB shared libraries never deadlock on unload.
pub struct BridgeStanLibrary {
    /// Kept mapped forever to avoid `bridgestan#111` unload deadlocks.
    lib: ManuallyDrop<Library>,
    library_id: u64,
    symbols: BridgeStanSymbols,
    abi_version: BridgeStanAbiVersion,
    path: PathBuf,
}

impl fmt::Debug for BridgeStanLibrary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BridgeStanLibrary")
            .field("library_id", &self.library_id)
            .field("path", &self.path)
            .field("abi_version", &self.abi_version)
            .finish_non_exhaustive()
    }
}

// SAFETY: A loaded shared library handle and its immutable C function pointers
// can be shared across threads; model-level thread safety is enforced separately
// based on `STAN_THREADS == "true"` or `STAN_GLOBAL_AD_LOCK`.
unsafe impl Send for BridgeStanLibrary {}
// SAFETY: See above.
unsafe impl Sync for BridgeStanLibrary {}

impl Drop for BridgeStanLibrary {
    fn drop(&mut self) {
        // Deliberately leak the `Library` handle (`bridgestan#111`): unloading a
        // threaded Stan/TBB shared library via `dlclose` can deadlock in TLS teardown.
        // SAFETY: `self.lib` is only taken once during `Drop` and immediately forgotten.
        let lib = unsafe { ManuallyDrop::take(&mut self.lib) };
        std::mem::forget(lib);
    }
}

/// RAII guard ensuring `bs_free_error_msg` is ALWAYS invoked for any non-null error string.
struct ErrorMsgGuard {
    msg: *mut c_char,
    free_fn: BsFreeErrorMsgFn,
}

impl ErrorMsgGuard {
    const fn new(free_fn: BsFreeErrorMsgFn) -> Self {
        Self {
            msg: ptr::null_mut(),
            free_fn,
        }
    }

    const fn as_mut_ptr(&mut self) -> *mut *mut c_char {
        &raw mut self.msg
    }

    fn message(&self) -> String {
        if self.msg.is_null() {
            return "BridgeStan returned an error without an error message".to_owned();
        }
        // SAFETY: `BridgeStan` guarantees `self.msg` is a NUL-terminated C string
        // valid until `bs_free_error_msg(self.msg)` is called in `Drop`.
        unsafe { CStr::from_ptr(self.msg) }
            .to_string_lossy()
            .into_owned()
    }
}

impl Drop for ErrorMsgGuard {
    fn drop(&mut self) {
        if !self.msg.is_null() {
            // SAFETY: `self.msg` was allocated by `BridgeStan` and must be freed via `bs_free_error_msg`.
            unsafe { (self.free_fn)(self.msg) };
            self.msg = ptr::null_mut();
        }
    }
}

unsafe fn load_symbol<T: Copy>(lib: &Library, name: &[u8]) -> Result<T, BridgeStanError> {
    // SAFETY: Caller guarantees `T` matches the exact C ABI signature of `name` in `lib`.
    let sym: libloading::Symbol<'_, T> = unsafe { lib.get(name) }.map_err(|e| {
        let sym_name = String::from_utf8_lossy(name);
        BridgeStanError::LibraryLoad(format!("symbol `{sym_name}`: {e}"))
    })?;
    Ok(*sym)
}

impl BridgeStanLibrary {
    /// Open (or reuse from the process-global keep-loaded cache) a `BridgeStan` 2.9+ library.
    ///
    /// Inspects `bs_major_version`, `bs_minor_version`, and `bs_patch_version` before
    /// binding any model symbols, requiring `major == 2 && minor >= 0`.
    ///
    /// # Errors
    /// Returns [`BridgeStanError::LibraryLoad`] if the library or a required symbol is missing,
    /// or [`BridgeStanError::IncompatibleAbiVersion`] if the ABI version is incompatible.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Arc<Self>, BridgeStanError> {
        let raw_path = path.as_ref();
        let cache_key = std::fs::canonicalize(raw_path).unwrap_or_else(|_| raw_path.to_path_buf());

        let cache = LOADED_LIBRARIES.get_or_init(|| Mutex::new(HashMap::new()));
        {
            let guard = cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(existing) = guard.get(&cache_key) {
                return Ok(Arc::clone(existing));
            }
        }

        let loaded = Arc::new(Self::open_uncached(&cache_key)?);
        let mut guard = cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Ok(Arc::clone(
            guard
                .entry(cache_key)
                .or_insert_with(|| Arc::clone(&loaded)),
        ))
    }

    fn open_uncached(path: &Path) -> Result<Self, BridgeStanError> {
        // SAFETY: Opening a dynamic library executes its platform initializers; the path
        // is caller-supplied and expected to be a compiled BridgeStan shared library.
        let library = unsafe { Library::new(path) }
            .map_err(|e| BridgeStanError::LibraryLoad(format!("{}: {e}", path.display())))?;

        // Wrap immediately in `ManuallyDrop` so even on subsequent error paths we do not
        // trigger `dlclose` deadlocks on threaded Stan/TBB libraries (`bridgestan#111`).
        let library = ManuallyDrop::new(library);

        // 1. Strict ABI version check BEFORE binding model symbols.
        // SAFETY: `bs_*_version` are exported `const int` globals in BridgeStan 2.x.
        let major_ptr: libloading::Symbol<'_, *const c_int> =
            unsafe { library.get(b"bs_major_version\0") }
                .map_err(|e| BridgeStanError::LibraryLoad(format!("bs_major_version: {e}")))?;
        // SAFETY: Symbol pointer points to a valid `const c_int` global in the loaded library.
        let major = unsafe { **major_ptr };

        // SAFETY: `bs_minor_version` is an exported `const int` global in BridgeStan 2.x.
        let minor_ptr: libloading::Symbol<'_, *const c_int> =
            unsafe { library.get(b"bs_minor_version\0") }
                .map_err(|e| BridgeStanError::LibraryLoad(format!("bs_minor_version: {e}")))?;
        // SAFETY: Symbol pointer points to a valid `const c_int` global in the loaded library.
        let minor = unsafe { **minor_ptr };

        // SAFETY: `bs_patch_version` is an exported `const int` global in BridgeStan 2.x.
        let patch_ptr: libloading::Symbol<'_, *const c_int> =
            unsafe { library.get(b"bs_patch_version\0") }
                .map_err(|e| BridgeStanError::LibraryLoad(format!("bs_patch_version: {e}")))?;
        // SAFETY: Symbol pointer points to a valid `const c_int` global in the loaded library.
        let patch_ver = unsafe { **patch_ptr };

        let abi_version = BridgeStanAbiVersion {
            major,
            minor,
            patch: patch_ver,
        };
        if !(abi_version.major == 2 && abi_version.minor >= 0) {
            return Err(BridgeStanError::IncompatibleAbiVersion {
                actual: abi_version,
            });
        }

        // 2. Bind all required BridgeStan 2.9 symbols.
        // SAFETY: Every signature matches `bridgestan.h` for BridgeStan 2.9+.
        let bs_model_construct = unsafe { load_symbol(&library, b"bs_model_construct\0") }?;
        // SAFETY: Exact BridgeStan 2.9 C ABI signature.
        let bs_model_destruct = unsafe { load_symbol(&library, b"bs_model_destruct\0") }?;
        // SAFETY: Exact BridgeStan 2.9 C ABI signature.
        let bs_free_error_msg = unsafe { load_symbol(&library, b"bs_free_error_msg\0") }?;
        // SAFETY: Exact BridgeStan 2.9 C ABI signature (optional for minimal mocks).
        let bs_name = unsafe { load_symbol(&library, b"bs_name\0") }.ok();
        // SAFETY: Exact BridgeStan 2.9 C ABI signature.
        let bs_model_info = unsafe { load_symbol(&library, b"bs_model_info\0") }?;
        // SAFETY: Exact BridgeStan 2.9 C ABI signature.
        let bs_param_unc_num = unsafe { load_symbol(&library, b"bs_param_unc_num\0") }?;
        // SAFETY: Exact BridgeStan 2.9 C ABI signature.
        let bs_param_num = unsafe { load_symbol(&library, b"bs_param_num\0") }?;
        // SAFETY: Exact BridgeStan 2.9 C ABI signature.
        let bs_param_names = unsafe { load_symbol(&library, b"bs_param_names\0") }?;
        // SAFETY: Exact BridgeStan 2.9 C ABI signature.
        let bs_param_unc_names = unsafe { load_symbol(&library, b"bs_param_unc_names\0") }?;
        // SAFETY: Exact BridgeStan 2.9 C ABI signature.
        let bs_log_density = unsafe { load_symbol(&library, b"bs_log_density\0") }?;
        // SAFETY: Exact BridgeStan 2.9 C ABI signature.
        let bs_log_density_gradient =
            unsafe { load_symbol(&library, b"bs_log_density_gradient\0") }?;
        // SAFETY: Exact BridgeStan 2.9 C ABI signature.
        let bs_log_density_hessian = unsafe { load_symbol(&library, b"bs_log_density_hessian\0") }?;
        // Upstream BridgeStan 2.9 exports `bs_log_density_hessian_vector_product`;
        // fall back to `bs_log_density_hvp` if a test library uses the short alias.
        // SAFETY: Exact BridgeStan 2.9 C ABI signature.
        let bs_log_density_hvp =
            unsafe { load_symbol(&library, b"bs_log_density_hessian_vector_product\0") }.or_else(
                |_| {
                    // SAFETY: Exact BridgeStan 2.9 HVP signature under alias `bs_log_density_hvp`.
                    unsafe { load_symbol(&library, b"bs_log_density_hvp\0") }
                },
            )?;
        // SAFETY: Exact BridgeStan 2.9 C ABI signature.
        let bs_param_constrain = unsafe { load_symbol(&library, b"bs_param_constrain\0") }?;
        // SAFETY: Exact BridgeStan 2.9 C ABI signature.
        let bs_param_unconstrain = unsafe { load_symbol(&library, b"bs_param_unconstrain\0") }?;
        // SAFETY: Exact BridgeStan 2.9 C ABI signature.
        let bs_rng_construct = unsafe { load_symbol(&library, b"bs_rng_construct\0") }?;
        // SAFETY: Exact BridgeStan 2.9 C ABI signature.
        let bs_rng_destruct = unsafe { load_symbol(&library, b"bs_rng_destruct\0") }?;

        let library_id = NEXT_LIBRARY_ID.fetch_add(1, Ordering::Relaxed);

        Ok(Self {
            lib: library,
            library_id,
            symbols: BridgeStanSymbols {
                bs_model_construct,
                bs_model_destruct,
                bs_free_error_msg,
                bs_name,
                bs_model_info,
                bs_param_unc_num,
                bs_param_num,
                bs_param_names,
                bs_param_unc_names,
                bs_log_density,
                bs_log_density_gradient,
                bs_log_density_hessian,
                bs_log_density_hvp,
                bs_param_constrain,
                bs_param_unconstrain,
                bs_rng_construct,
                bs_rng_destruct,
            },
            abi_version,
            path: path.to_path_buf(),
        })
    }

    /// Return the process-unique identifier for this loaded `BridgeStan` shared library.
    #[must_use]
    pub const fn library_id(&self) -> u64 {
        self.library_id
    }

    /// Return the verified `BridgeStan` ABI version.
    #[must_use]
    pub const fn abi_version(&self) -> BridgeStanAbiVersion {
        self.abi_version
    }

    /// Return the library path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }
}

/// Owned `BridgeStan` `bs_rng*` instance for `generated quantities`.
///
/// Calls `bs_rng_destruct` deterministically on drop.
pub struct BridgeStanRng {
    lib: Arc<BridgeStanLibrary>,
    library_id: u64,
    ptr: NonNull<BsRng>,
    serialized_global_ad: bool,
}

impl fmt::Debug for BridgeStanRng {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BridgeStanRng")
            .field("library_id", &self.library_id)
            .field("serialized_global_ad", &self.serialized_global_ad)
            .finish_non_exhaustive()
    }
}

// SAFETY: `BridgeStanRng` is exclusively owned (`&mut self` required for use) and
// holds an `Arc<BridgeStanLibrary>`.
unsafe impl Send for BridgeStanRng {}

impl BridgeStanRng {
    /// Construct a `bs_rng*` seeded with `gq_seed` (strictly separate from
    /// `model_construction_seed`).
    ///
    /// # Errors
    /// Returns [`BridgeStanError::ConstructFailed`] if `bs_rng_construct` fails.
    pub fn new(
        lib: Arc<BridgeStanLibrary>,
        gq_seed: u32,
        serialized_global_ad: bool,
    ) -> Result<Self, BridgeStanError> {
        let _guard = serialized_global_ad.then(lock_global_stan_ad);
        let mut err = ErrorMsgGuard::new(lib.symbols.bs_free_error_msg);
        // SAFETY: `bs_rng_construct` writes an error string into `err` on failure and
        // returns either a valid `bs_rng*` or null.
        let raw = unsafe { (lib.symbols.bs_rng_construct)(gq_seed as c_uint, err.as_mut_ptr()) };
        let Some(ptr) = NonNull::new(raw) else {
            return Err(BridgeStanError::ConstructFailed(err.message()));
        };
        let library_id = lib.library_id();
        Ok(Self {
            lib,
            library_id,
            ptr,
            serialized_global_ad,
        })
    }

    /// Return the process-unique ID of the `BridgeStanLibrary` that created this RNG.
    #[must_use]
    pub const fn library_id(&self) -> u64 {
        self.library_id
    }

    /// Raw `bs_rng*` pointer for `bs_param_constrain`.
    #[must_use]
    pub const fn as_ptr(&mut self) -> *mut BsRng {
        self.ptr.as_ptr()
    }
}

impl Drop for BridgeStanRng {
    fn drop(&mut self) {
        let _guard = self.serialized_global_ad.then(lock_global_stan_ad);
        // SAFETY: `self.ptr` was returned by `bs_rng_construct` from `self.lib` and has
        // not yet been destroyed.
        unsafe { (self.lib.symbols.bs_rng_destruct)(self.ptr.as_ptr()) };
    }
}

/// Owned `BridgeStan` `bs_model*` handle.
///
/// - Always calls `bs_model_destruct` on `Drop`.
/// - When `build_flags.stan_threads == false`, acquires [`STAN_GLOBAL_AD_LOCK`] around
///   construction, EVERY evaluation call, and `bs_model_destruct`.
pub struct BridgeStanModel {
    lib: Arc<BridgeStanLibrary>,
    library_id: u64,
    ptr: NonNull<BsModel>,
    build_flags: BridgeStanBuildFlags,
    model_name: String,
    unc_dim: usize,
    constrained_dim: usize,
    /// Cached `bs_param_num(include_tp, include_gq)` indexed by
    /// `usize::from(include_tp) | (usize::from(include_gq) << 1)`.
    param_nums: [usize; 4],
    param_unc_names: Vec<String>,
}

impl fmt::Debug for BridgeStanModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BridgeStanModel")
            .field("model_name", &self.model_name)
            .field("unc_dim", &self.unc_dim)
            .field("constrained_dim", &self.constrained_dim)
            .field("build_flags", &self.build_flags)
            .finish_non_exhaustive()
    }
}

// SAFETY: When `stan_threads == true`, BridgeStan models are thread-safe for concurrent
// evaluations. When `stan_threads == false`, every method and `Drop` acquires the
// process-global `STAN_GLOBAL_AD_LOCK`.
unsafe impl Send for BridgeStanModel {}
// SAFETY: See above.
unsafe impl Sync for BridgeStanModel {}

impl BridgeStanModel {
    /// Construct a `BridgeStan` model instance from `lib`, optional `data_json` (path or
    /// JSON string literal), and `model_construction_seed` (for `transformed data` RNG).
    ///
    /// Construction is always serialized under `STAN_GLOBAL_AD_LOCK` because `STAN_THREADS`
    /// is only known after `bs_model_info()` is inspected on the constructed handle.
    ///
    /// # Errors
    /// Returns [`BridgeStanError`] if construction fails or metadata is invalid.
    pub fn new(
        lib: &Arc<BridgeStanLibrary>,
        data_json: Option<&str>,
        model_construction_seed: u32,
    ) -> Result<Self, BridgeStanError> {
        let data_cstr = match data_json {
            Some(s) if !s.is_empty() => Some(CString::new(s)?),
            _ => None,
        };
        let data_ptr = data_cstr.as_ref().map_or(ptr::null(), |c| c.as_ptr());

        // Hold process-global lock during construction and initial metadata inspection
        // so non-`STAN_THREADS` models can never race during `transformed data` init.
        let _guard = lock_global_stan_ad();

        let mut err = ErrorMsgGuard::new(lib.symbols.bs_free_error_msg);
        // SAFETY: `data_ptr` is either null or a valid NUL-terminated C string living
        // through this call; `err` receives an allocated error message on failure.
        let raw = unsafe {
            (lib.symbols.bs_model_construct)(
                data_ptr,
                model_construction_seed as c_uint,
                err.as_mut_ptr(),
            )
        };
        drop(data_cstr);

        let Some(ptr) = NonNull::new(raw) else {
            return Err(BridgeStanError::ConstructFailed(err.message()));
        };

        // Ensure we destruct the model if any metadata query below returns an error.
        let raw_ptr = ptr.as_ptr();
        let build_result = (|| -> Result<Self, BridgeStanError> {
            // SAFETY: `raw_ptr` is a valid constructed `bs_model*`.
            let info_ptr = unsafe { (lib.symbols.bs_model_info)(raw_ptr) };
            let info_text = if info_ptr.is_null() {
                ""
            } else {
                // SAFETY: `bs_model_info` returns a NUL-terminated C string owned by `bs_model`.
                unsafe { CStr::from_ptr(info_ptr) }.to_str()?
            };
            let build_flags = parse_model_info(info_text);

            let model_name = if let Some(name_fn) = lib.symbols.bs_name {
                // SAFETY: `raw_ptr` is a valid `bs_model*`.
                let name_ptr = unsafe { name_fn(raw_ptr) };
                if name_ptr.is_null() {
                    fallback_model_name(lib.path())
                } else {
                    // SAFETY: `bs_name` returns a NUL-terminated C string owned by `bs_model`.
                    unsafe { CStr::from_ptr(name_ptr) }.to_str()?.to_owned()
                }
            } else {
                fallback_model_name(lib.path())
            };

            // SAFETY: `raw_ptr` is a valid `bs_model*`.
            let unc_raw = unsafe { (lib.symbols.bs_param_unc_num)(raw_ptr) };
            let unc_dim = usize::try_from(unc_raw).map_err(|_| {
                BridgeStanError::InvalidDimension(format!("negative bs_param_unc_num: {unc_raw}"))
            })?;

            let mut param_nums = [0_usize; 4];
            for include_tp in [false, true] {
                for include_gq in [false, true] {
                    let idx = usize::from(include_tp) | (usize::from(include_gq) << 1);
                    // SAFETY: `raw_ptr` is a valid `bs_model*`.
                    let raw_n =
                        unsafe { (lib.symbols.bs_param_num)(raw_ptr, include_tp, include_gq) };
                    param_nums[idx] = usize::try_from(raw_n).map_err(|_| {
                        BridgeStanError::InvalidDimension(format!(
                            "negative bs_param_num({include_tp}, {include_gq}): {raw_n}"
                        ))
                    })?;
                }
            }
            let constrained_dim = param_nums[0];

            // SAFETY: `raw_ptr` is a valid `bs_model*`.
            let names_ptr = unsafe { (lib.symbols.bs_param_unc_names)(raw_ptr) };
            let param_unc_names = if names_ptr.is_null() {
                Vec::new()
            } else {
                // SAFETY: `bs_param_unc_names` returns a NUL-terminated CSV string owned by `bs_model`.
                let csv = unsafe { CStr::from_ptr(names_ptr) }.to_str()?;
                split_csv_names(csv)
            };

            Ok(Self {
                lib: Arc::clone(lib),
                library_id: lib.library_id(),
                ptr,
                build_flags,
                model_name,
                unc_dim,
                constrained_dim,
                param_nums,
                param_unc_names,
            })
        })();

        match build_result {
            Ok(model) => Ok(model),
            Err(e) => {
                // SAFETY: `raw_ptr` was constructed above and is not owned by any `Self`.
                unsafe { (lib.symbols.bs_model_destruct)(raw_ptr) };
                Err(e)
            }
        }
    }

    #[inline]
    fn needs_global_lock(&self) -> bool {
        !self.build_flags.stan_threads
    }

    /// Reference to the underlying [`BridgeStanLibrary`].
    #[must_use]
    pub fn library(&self) -> &Arc<BridgeStanLibrary> {
        &self.lib
    }

    /// Process-unique identifier of the underlying [`BridgeStanLibrary`].
    #[must_use]
    pub const fn library_id(&self) -> u64 {
        self.library_id
    }

    /// Parsed build flags from `bs_model_info()`.
    #[must_use]
    pub const fn build_flags(&self) -> &BridgeStanBuildFlags {
        &self.build_flags
    }

    /// Model name reported by `bs_name` (or fallback library stem).
    #[must_use]
    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    /// Number of unconstrained parameters.
    #[must_use]
    pub const fn unc_dim(&self) -> usize {
        self.unc_dim
    }

    /// Number of constrained parameters (excluding transformed parameters & generated quantities).
    #[must_use]
    pub const fn constrained_dim(&self) -> usize {
        self.constrained_dim
    }

    /// Number of constrained parameters for the given `(include_tp, include_gq)` selection
    /// (cached at construction time with zero FFI or lock overhead).
    #[must_use]
    pub const fn param_num_cached(&self, include_tp: bool, include_gq: bool) -> usize {
        let idx = (include_tp as usize) | ((include_gq as usize) << 1);
        self.param_nums[idx]
    }

    /// Number of constrained parameters for the given `(include_tp, include_gq)` selection.
    ///
    /// # Errors
    /// Infallible once constructed (values are validated and cached at [`Self::new`]).
    pub fn param_num(&self, include_tp: bool, include_gq: bool) -> Result<usize, BridgeStanError> {
        Ok(self.param_num_cached(include_tp, include_gq))
    }

    /// Unconstrained parameter names.
    #[must_use]
    pub fn param_unc_names(&self) -> &[String] {
        &self.param_unc_names
    }

    /// Constrained parameter names (optionally including transformed parameters and generated quantities).
    ///
    /// # Errors
    /// Returns [`BridgeStanError::InvalidUtf8`] if `BridgeStan` returns non-UTF-8 bytes.
    pub fn param_names(
        &self,
        include_tp: bool,
        include_gq: bool,
    ) -> Result<Vec<String>, BridgeStanError> {
        let _guard = self.needs_global_lock().then(lock_global_stan_ad);
        // SAFETY: `self.ptr` is a valid `bs_model*`.
        let ptr =
            unsafe { (self.lib.symbols.bs_param_names)(self.ptr.as_ptr(), include_tp, include_gq) };
        if ptr.is_null() {
            return Ok(Vec::new());
        }
        // SAFETY: `bs_param_names` returns a NUL-terminated CSV string owned by `bs_model`.
        let csv = unsafe { CStr::from_ptr(ptr) }.to_str()?;
        Ok(split_csv_names(csv))
    }

    /// Create a fresh `bs_rng*` for `generated quantities` seeded with `gq_seed`.
    ///
    /// # Errors
    /// Returns [`BridgeStanError::ConstructFailed`] if `bs_rng_construct` fails.
    pub fn new_rng(&self, gq_seed: u32) -> Result<BridgeStanRng, BridgeStanError> {
        BridgeStanRng::new(Arc::clone(&self.lib), gq_seed, self.needs_global_lock())
    }

    /// Evaluate `bs_log_density`.
    ///
    /// # Errors
    /// Returns [`BridgeStanError`] on dimension mismatch or Stan evaluation failure.
    pub fn log_density(
        &self,
        theta_unc: &[f64],
        propto: bool,
        jacobian: bool,
    ) -> Result<f64, BridgeStanError> {
        if theta_unc.len() != self.unc_dim {
            return Err(BridgeStanError::InvalidDimension(format!(
                "theta_unc len {} != unc_dim {}",
                theta_unc.len(),
                self.unc_dim
            )));
        }
        let _guard = self.needs_global_lock().then(lock_global_stan_ad);
        let mut lp = 0.0_f64;
        let mut err = ErrorMsgGuard::new(self.lib.symbols.bs_free_error_msg);
        // SAFETY: `self.ptr` is valid, `theta_unc` has length `self.unc_dim`, `lp` and `err` are valid out-ptrs.
        let rc = unsafe {
            (self.lib.symbols.bs_log_density)(
                self.ptr.as_ptr(),
                propto,
                jacobian,
                theta_unc.as_ptr(),
                &raw mut lp,
                err.as_mut_ptr(),
            )
        };
        if rc == 0 {
            Ok(lp)
        } else {
            Err(BridgeStanError::EvaluationFailed(err.message()))
        }
    }

    /// Evaluate `bs_log_density_gradient`.
    ///
    /// # Errors
    /// Returns [`BridgeStanError`] on dimension mismatch or Stan evaluation failure.
    pub fn log_density_gradient(
        &self,
        theta_unc: &[f64],
        propto: bool,
        jacobian: bool,
        grad_out: &mut [f64],
    ) -> Result<f64, BridgeStanError> {
        if theta_unc.len() != self.unc_dim || grad_out.len() != self.unc_dim {
            return Err(BridgeStanError::InvalidDimension(format!(
                "theta_unc len {} / grad_out len {} != unc_dim {}",
                theta_unc.len(),
                grad_out.len(),
                self.unc_dim
            )));
        }
        let _guard = self.needs_global_lock().then(lock_global_stan_ad);
        let mut lp = 0.0_f64;
        let mut err = ErrorMsgGuard::new(self.lib.symbols.bs_free_error_msg);
        // SAFETY: `theta_unc` and `grad_out` both have length `self.unc_dim`.
        let rc = unsafe {
            (self.lib.symbols.bs_log_density_gradient)(
                self.ptr.as_ptr(),
                propto,
                jacobian,
                theta_unc.as_ptr(),
                &raw mut lp,
                grad_out.as_mut_ptr(),
                err.as_mut_ptr(),
            )
        };
        if rc == 0 {
            Ok(lp)
        } else {
            Err(BridgeStanError::EvaluationFailed(err.message()))
        }
    }

    /// Evaluate `bs_log_density_hessian`.
    ///
    /// # Errors
    /// Returns [`BridgeStanError`] on dimension mismatch or Stan evaluation failure.
    pub fn log_density_hessian(
        &self,
        theta_unc: &[f64],
        propto: bool,
        jacobian: bool,
        grad_out: &mut [f64],
        hessian_out: &mut [f64],
    ) -> Result<f64, BridgeStanError> {
        let hess_len = self.unc_dim.checked_mul(self.unc_dim).ok_or_else(|| {
            BridgeStanError::InvalidDimension("unc_dim * unc_dim overflow".to_owned())
        })?;
        if theta_unc.len() != self.unc_dim
            || grad_out.len() != self.unc_dim
            || hessian_out.len() != hess_len
        {
            return Err(BridgeStanError::InvalidDimension(format!(
                "theta/grad/hessian len mismatch for unc_dim {}",
                self.unc_dim
            )));
        }
        let _guard = self.needs_global_lock().then(lock_global_stan_ad);
        let mut lp = 0.0_f64;
        let mut err = ErrorMsgGuard::new(self.lib.symbols.bs_free_error_msg);
        // SAFETY: Buffers have exact lengths `unc_dim`, `unc_dim`, and `unc_dim * unc_dim`.
        let rc = unsafe {
            (self.lib.symbols.bs_log_density_hessian)(
                self.ptr.as_ptr(),
                propto,
                jacobian,
                theta_unc.as_ptr(),
                &raw mut lp,
                grad_out.as_mut_ptr(),
                hessian_out.as_mut_ptr(),
                err.as_mut_ptr(),
            )
        };
        if rc == 0 {
            Ok(lp)
        } else {
            Err(BridgeStanError::EvaluationFailed(err.message()))
        }
    }

    /// Evaluate `bs_log_density_hessian_vector_product`.
    ///
    /// # Errors
    /// Returns [`BridgeStanError`] on dimension mismatch or Stan evaluation failure.
    pub fn log_density_hvp(
        &self,
        theta_unc: &[f64],
        v: &[f64],
        propto: bool,
        jacobian: bool,
        hvp_out: &mut [f64],
    ) -> Result<f64, BridgeStanError> {
        if theta_unc.len() != self.unc_dim
            || v.len() != self.unc_dim
            || hvp_out.len() != self.unc_dim
        {
            return Err(BridgeStanError::InvalidDimension(format!(
                "theta/v/hvp len mismatch for unc_dim {}",
                self.unc_dim
            )));
        }
        let _guard = self.needs_global_lock().then(lock_global_stan_ad);
        let mut lp = 0.0_f64;
        let mut err = ErrorMsgGuard::new(self.lib.symbols.bs_free_error_msg);
        // SAFETY: `theta_unc`, `v`, and `hvp_out` all have length `self.unc_dim`.
        let rc = unsafe {
            (self.lib.symbols.bs_log_density_hvp)(
                self.ptr.as_ptr(),
                propto,
                jacobian,
                theta_unc.as_ptr(),
                v.as_ptr(),
                &raw mut lp,
                hvp_out.as_mut_ptr(),
                err.as_mut_ptr(),
            )
        };
        if rc == 0 {
            Ok(lp)
        } else {
            Err(BridgeStanError::EvaluationFailed(err.message()))
        }
    }

    /// Evaluate `bs_param_constrain`.
    ///
    /// # Errors
    /// Returns [`BridgeStanError`] on dimension mismatch, missing RNG when `include_gq == true`,
    /// or Stan evaluation failure.
    pub fn param_constrain(
        &self,
        theta_unc: &[f64],
        include_tp: bool,
        include_gq: bool,
        rng: Option<&mut BridgeStanRng>,
        out: &mut [f64],
    ) -> Result<(), BridgeStanError> {
        if theta_unc.len() != self.unc_dim {
            return Err(BridgeStanError::InvalidDimension(format!(
                "theta_unc len {} != unc_dim {}",
                theta_unc.len(),
                self.unc_dim
            )));
        }
        let expected_out = self.param_num(include_tp, include_gq)?;
        if out.len() != expected_out {
            return Err(BridgeStanError::InvalidDimension(format!(
                "constrain out len {} != expected {}",
                out.len(),
                expected_out
            )));
        }
        if include_gq && rng.is_none() {
            return Err(BridgeStanError::InvalidConfig(
                "bs_rng is required when include_gq == true".to_owned(),
            ));
        }
        if let Some(r) = rng.as_ref()
            && r.library_id() != self.library_id()
        {
            return Err(BridgeStanError::LibraryMismatch {
                model_library_id: self.library_id(),
                rng_library_id: r.library_id(),
            });
        }

        let _guard = self.needs_global_lock().then(lock_global_stan_ad);
        let rng_ptr = rng.map_or(ptr::null_mut(), BridgeStanRng::as_ptr);
        let mut err = ErrorMsgGuard::new(self.lib.symbols.bs_free_error_msg);
        // SAFETY: `theta_unc` has length `self.unc_dim`, `out` has length `expected_out`,
        // and `rng_ptr` is non-null whenever `include_gq == true`.
        let rc = unsafe {
            (self.lib.symbols.bs_param_constrain)(
                self.ptr.as_ptr(),
                include_tp,
                include_gq,
                theta_unc.as_ptr(),
                out.as_mut_ptr(),
                rng_ptr,
                err.as_mut_ptr(),
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(BridgeStanError::EvaluationFailed(err.message()))
        }
    }

    /// Evaluate `bs_param_unconstrain`.
    ///
    /// # Errors
    /// Returns [`BridgeStanError`] on dimension mismatch or Stan evaluation failure.
    pub fn param_unconstrain(
        &self,
        theta: &[f64],
        theta_unc_out: &mut [f64],
    ) -> Result<(), BridgeStanError> {
        if theta.len() != self.constrained_dim || theta_unc_out.len() != self.unc_dim {
            return Err(BridgeStanError::InvalidDimension(format!(
                "theta len {} != constrained_dim {} or theta_unc_out len {} != unc_dim {}",
                theta.len(),
                self.constrained_dim,
                theta_unc_out.len(),
                self.unc_dim
            )));
        }
        let _guard = self.needs_global_lock().then(lock_global_stan_ad);
        let mut err = ErrorMsgGuard::new(self.lib.symbols.bs_free_error_msg);
        // SAFETY: `theta` has length `constrained_dim` and `theta_unc_out` has length `unc_dim`.
        let rc = unsafe {
            (self.lib.symbols.bs_param_unconstrain)(
                self.ptr.as_ptr(),
                theta.as_ptr(),
                theta_unc_out.as_mut_ptr(),
                err.as_mut_ptr(),
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(BridgeStanError::EvaluationFailed(err.message()))
        }
    }
}

impl Drop for BridgeStanModel {
    fn drop(&mut self) {
        let _guard = self.needs_global_lock().then(lock_global_stan_ad);
        // SAFETY: `self.ptr` was constructed by `bs_model_construct` and has not yet been freed.
        unsafe { (self.lib.symbols.bs_model_destruct)(self.ptr.as_ptr()) };
    }
}

fn fallback_model_name(path: &Path) -> String {
    path.file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("bridgestan_model")
        .to_owned()
}

fn split_csv_names(csv: &str) -> Vec<String> {
    if csv.is_empty() {
        Vec::new()
    } else {
        csv.split(',').map(str::to_owned).collect()
    }
}

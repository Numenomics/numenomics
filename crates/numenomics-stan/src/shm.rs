//! SPSC shared-memory request/response slot protocol for sub-microsecond cross-process
//! `BridgeStan` evaluation.
//!
//! Implements the 5-state machine and memory layout formalized in Lean
//! (`pudding/lean/src/Cascade/Certificates/ShmSlotProtocol.lean`):
//! `{IDLE, REQ_READY, PROCESSING, RESP_READY, CLOSED}` with monotonically increasing
//! `(req_seq, resp_seq)` epochs and `SeqCst`/`Acquire`/`Release` synchronization.
//!
//! - **Exclusive ownership**: the parent writes request payload buffers ONLY in `IDLE`,
//!   the worker reads request and writes response buffers ONLY in `REQ_READY`/`PROCESSING`,
//!   the parent reads response buffers ONLY in `RESP_READY`, and neither side touches
//!   payload buffers in `CLOSED`.
//! - **Defensive validation**: both sides verify header `magic`, `version`, capacities,
//!   `unc_dim`, `constrained_dim`, valid state transitions, and strict epoch equality; any
//!   unexpected or corrupted state transitions the slot to `CLOSED` and returns a fatal error
//!   rather than hanging or causing UB.
//! - **SIGBUS-free backing allocation**: on Unix, backing files are created with
//!   `O_CREAT | O_EXCL | O_NOFOLLOW` (`0600`), eagerly zero-filled before `mmap` so backing
//!   pages are physically committed (preventing `SIGBUS` on `/dev/shm` exhaustion), validated
//!   via `fstat` (regular file, owner UID, exact `0600` mode, exact byte size), and unlinked
//!   immediately after worker attachment.
//! - **Kill switch**: set `NUMENOMICS_STAN_SHM=0` (or `false`/`no`/`off`) to disable SHM
//!   and route all calls over the binary pipe protocol.
//! - **Miri-verifiable core**: [`ShmSlotView`] is decoupled from POSIX `mmap` via [`SlotWake`],
//!   allowing full 2-thread in-process verification under both Stacked Borrows and Tree Borrows.

use std::cell::UnsafeCell;
use std::fmt;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use crate::worker::WorkerError;

/// Magic header tag (`"NMXSHM01"`) validating a shared-memory slot mapping.
pub const SHM_MAGIC: u64 = 0x4E4D_5853_484D_3031;

/// Current binary layout version of [`ShmSlotHeader`].
pub const SHM_VERSION: u32 = 1;

/// Environment variable controlling the Unix SHM fast path (`0`/`false`/`no`/`off` disables SHM).
pub const SHM_ENABLE_ENV_VAR: &str = "NUMENOMICS_STAN_SHM";

/// Legacy opt-out environment variable (`1`/`true` disables SHM).
pub const SHM_LEGACY_DISABLE_ENV_VAR: &str = "NUMENOMICS_STAN_DISABLE_SHM";

/// Maximum per-buffer `f64` capacity supported by the SHM fast path.
/// Requests exceeding this capacity fall back seamlessly to binary pipe framing.
pub const SHM_MAX_F64_CAP: usize = 4096;

/// Upper bound on total mapping size in bytes (matches Lean `ShmSlotProtocol.maxTotalBytes`).
pub const SHM_MAX_TOTAL_BYTES: usize = 66_560;

/// Fixed error-message buffer size in bytes inside the SHM slot.
pub const SHM_ERR_BUF_LEN: usize = 512;

/// Single-byte wake token written to `stdin`/`stdout` when waking a parked peer.
/// Distinct from `BINARY_FRAME_SYNC[0]` (`0x00`) so `read_binary_frame` cleanly skips it.
pub const SHM_WAKE_BYTE: u8 = 0x57;

/// Default adaptive spin count before parking on the wake channel.
pub const DEFAULT_SPIN_ITERS: u32 = 4096;

/// Parse kill-switch environment variable values to determine whether SHM is enabled.
///
/// SHM is enabled by default unless `NUMENOMICS_STAN_SHM` is set to a falsy value
/// (`0`, `false`, `no`, `off`, case-insensitive) or legacy `NUMENOMICS_STAN_DISABLE_SHM`
/// is set to a truthy value (`1`, `true`, `yes`, `on`, case-insensitive).
#[must_use]
pub fn parse_shm_env_enabled(shm_val: Option<&str>, legacy_disable: Option<&str>) -> bool {
    if let Some(raw) = shm_val {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("0")
            || trimmed.eq_ignore_ascii_case("false")
            || trimmed.eq_ignore_ascii_case("no")
            || trimmed.eq_ignore_ascii_case("off")
        {
            return false;
        }
    }
    if let Some(raw) = legacy_disable {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("1")
            || trimmed.eq_ignore_ascii_case("true")
            || trimmed.eq_ignore_ascii_case("yes")
            || trimmed.eq_ignore_ascii_case("on")
        {
            return false;
        }
    }
    true
}

/// Return `true` if the Unix SHM fast path is enabled by the current process environment.
#[must_use]
pub fn shm_enabled_by_env() -> bool {
    let shm_val = std::env::var(SHM_ENABLE_ENV_VAR).ok();
    let legacy = std::env::var(SHM_LEGACY_DISABLE_ENV_VAR).ok();
    parse_shm_env_enabled(shm_val.as_deref(), legacy.as_deref())
}

/// Atomic 5-state machine states matching `Cascade.Certificates.ShmSlotProtocol.SlotState`.
pub mod slot_state {
    /// Slot is idle; parent exclusively owns request payload buffers.
    pub const IDLE: u32 = 0;
    /// Request has been published; worker may acquire it.
    pub const REQ_READY: u32 = 1;
    /// Worker exclusively owns request/response payload buffers while evaluating.
    pub const PROCESSING: u32 = 2;
    /// Response has been published; parent exclusively owns response payload buffers.
    pub const RESP_READY: u32 = 3;
    /// Absorbing terminal closed state; neither side may access payload buffers.
    pub const CLOSED: u32 = 4;
}

/// Operation codes carried in [`ShmSlotHeader::op`].
pub mod shm_op {
    /// Scalar `log_density`.
    pub const LOG_DENSITY: u32 = 1;
    /// `log_density` + gradient.
    pub const LOG_DENSITY_GRAD: u32 = 2;
    /// Single-draw `param_constrain`.
    pub const CONSTRAIN: u32 = 3;
    /// Control handoff: next request/response uses standard binary pipe framing.
    pub const PIPE_FRAME: u32 = 4;
    /// Graceful worker shutdown.
    pub const SHUTDOWN: u32 = 5;
}

/// Response outcome/status codes carried in [`ShmSlotHeader::resp_status`].
pub mod shm_status {
    /// Finite valid evaluation.
    pub const FINITE: u32 = 0;
    /// Outside target support (`log_density == -inf`).
    pub const OUTSIDE_SUPPORT: u32 = 1;
    /// Non-finite numerical output (`NaN`, `+inf`, or non-finite gradient); detail in `err_buf`.
    pub const NON_FINITE: u32 = 2;
    /// Recoverable Stan model domain error; message in `err_buf`.
    pub const DOMAIN_ERROR: u32 = 3;
    /// Fatal worker/protocol error; message in `err_buf`.
    pub const FATAL_ERROR: u32 = 4;
}

/// Model dimensions bound immutably into [`ShmSlotHeader`] and verified on both sides.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShmSlotDims {
    /// Unconstrained parameter dimension (`bs_param_unc_num`).
    pub unc_dim: usize,
    /// Constrained parameter dimension (`bs_param_num(false, false)`).
    pub constrained_dim: usize,
}

/// 128-byte (2 cache-line) SPSC shared-memory header.
///
/// Cache line 0 holds immutable geometry/model dimensions and the atomic state machine.
/// Cache line 1 holds request/response metadata protected by `SeqCst`/`Acquire`/`Release`
/// handoffs on [`Self::state`].
#[repr(C, align(64))]
pub struct ShmSlotHeader {
    /// Must equal [`SHM_MAGIC`].
    pub magic: u64,
    /// Must equal [`SHM_VERSION`].
    pub version: u32,
    /// Capacity of the `f64` input slice (elements).
    pub input_cap: u32,
    /// Capacity of the `f64` output slice (elements).
    pub output_cap: u32,
    /// Bound unconstrained parameter dimension (`bs_param_unc_num`).
    pub unc_dim: u32,
    /// Bound constrained parameter dimension (`bs_param_num(false, false)`).
    pub constrained_dim: u32,
    /// Current state from [`slot_state`].
    pub state: AtomicU32,
    /// `1` while the worker is parked waiting on the wake channel, `0` otherwise.
    pub worker_sleeping: AtomicU32,
    /// `1` while the parent is parked waiting on the wake channel, `0` otherwise.
    pub parent_sleeping: AtomicU32,
    /// Monotonically increasing request sequence epoch written by parent before `REQ_READY`.
    pub req_seq: AtomicU64,
    /// Response sequence epoch written by worker (`resp_seq == req_seq`) before `RESP_READY`.
    pub resp_seq: AtomicU64,
    /// Padding to complete cache line 0 (64 bytes).
    _pad0: [u8; 8],

    /// Operation code from [`shm_op`] (parent writes in `IDLE`, worker reads in `PROCESSING`).
    pub op: UnsafeCell<u32>,
    /// Bit flags (for `CONSTRAIN`: bit0=`include_tp`, bit1=`include_gq`, bit2=`has_gq_seed`).
    pub req_flags: UnsafeCell<u32>,
    /// Optional `gq_seed` for `CONSTRAIN`.
    pub req_seed: UnsafeCell<u32>,
    /// Number of input `f64` elements written into `in_f64`.
    pub req_len: UnsafeCell<u32>,
    /// Outcome status from [`shm_status`] (worker writes in `PROCESSING`, parent reads in `RESP_READY`).
    pub resp_status: UnsafeCell<u32>,
    /// Number of output `f64` elements written into `out_f64`.
    pub resp_len: UnsafeCell<u32>,
    /// Number of UTF-8 error bytes written into `err_buf`.
    pub err_len: UnsafeCell<u32>,
    /// Reserved alignment padding.
    _pad1: u32,
    /// IEEE-754 bit pattern of scalar `log_density` output.
    pub resp_lp_bits: UnsafeCell<u64>,
    /// Padding to complete cache line 1 (128 bytes total).
    _pad2: [u8; 24],
}

const _: () = {
    assert!(std::mem::size_of::<ShmSlotHeader>() == 128);
    assert!(std::mem::align_of::<ShmSlotHeader>() == 64);
    assert!(std::mem::offset_of!(ShmSlotHeader, req_seq) == 40);
    assert!(std::mem::offset_of!(ShmSlotHeader, resp_seq) == 48);
    assert!(std::mem::offset_of!(ShmSlotHeader, op) == 64);
    assert!(std::mem::offset_of!(ShmSlotHeader, resp_lp_bits) == 96);
    assert!(SHM_ERR_BUF_LEN.is_multiple_of(64));
};

impl fmt::Debug for ShmSlotHeader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ShmSlotHeader")
            .field("magic", &format_args!("{:#x}", self.magic))
            .field("version", &self.version)
            .field("input_cap", &self.input_cap)
            .field("output_cap", &self.output_cap)
            .field("unc_dim", &self.unc_dim)
            .field("constrained_dim", &self.constrained_dim)
            .field("state", &self.state.load(Ordering::Relaxed))
            .field("req_seq", &self.req_seq.load(Ordering::Relaxed))
            .field("resp_seq", &self.resp_seq.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

const fn align_up_64(n: usize) -> Option<usize> {
    match n.checked_add(63) {
        Some(v) => Some(v & !63),
        None => None,
    }
}

/// Byte offsets and capacities of an initialized SHM slot region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShmLayout {
    /// Input `f64` element capacity.
    pub input_cap: usize,
    /// Output `f64` element capacity.
    pub output_cap: usize,
    /// Byte offset of the UTF-8 error buffer (`SHM_ERR_BUF_LEN` bytes).
    pub err_offset: usize,
    /// Byte offset of the `f64` input slice (`input_cap * 8` bytes).
    pub in_offset: usize,
    /// Byte offset of the `f64` output slice (`output_cap * 8` bytes).
    pub out_offset: usize,
    /// Total mapping size in bytes (multiple of 64, in `[4096, SHM_MAX_TOTAL_BYTES]`).
    pub total_bytes: usize,
}

impl ShmLayout {
    /// Compute a verified 64-byte-aligned slot layout for `(input_cap, output_cap)`.
    ///
    /// Returns `None` if capacities are zero, exceed [`SHM_MAX_F64_CAP`], or overflow `usize`.
    /// Disjointness, alignment, and bounds are formally proved in Lean
    /// (`Cascade.Certificates.ShmSlotProtocol.layout_regions_disjoint_and_in_bounds`).
    #[must_use]
    pub const fn compute(input_cap: usize, output_cap: usize) -> Option<Self> {
        if input_cap == 0
            || output_cap == 0
            || input_cap > SHM_MAX_F64_CAP
            || output_cap > SHM_MAX_F64_CAP
        {
            return None;
        }
        let err_offset = std::mem::size_of::<ShmSlotHeader>();
        let Some(in_offset) = err_offset.checked_add(SHM_ERR_BUF_LEN) else {
            return None;
        };
        let Some(in_bytes) = input_cap.checked_mul(std::mem::size_of::<f64>()) else {
            return None;
        };
        let Some(in_end) = in_offset.checked_add(in_bytes) else {
            return None;
        };
        let Some(out_offset) = align_up_64(in_end) else {
            return None;
        };
        let Some(out_bytes) = output_cap.checked_mul(std::mem::size_of::<f64>()) else {
            return None;
        };
        let Some(out_end) = out_offset.checked_add(out_bytes) else {
            return None;
        };
        let Some(aligned_end) = align_up_64(out_end) else {
            return None;
        };
        let total_bytes = if aligned_end < 4096 {
            4096
        } else {
            aligned_end
        };
        if total_bytes > SHM_MAX_TOTAL_BYTES {
            return None;
        }
        Some(Self {
            input_cap,
            output_cap,
            err_offset,
            in_offset,
            out_offset,
            total_bytes,
        })
    }
}

/// Wake/park channel used when adaptive spinning expires on either side of the SHM slot.
pub trait SlotWake {
    /// Signal the peer to wake from parking.
    ///
    /// # Errors
    /// Returns [`WorkerError`] on I/O failure.
    fn wake_peer(&mut self) -> Result<(), WorkerError>;

    /// Park until woken by the peer.
    ///
    /// Returns `Ok(true)` when woken, or `Ok(false)` on clean EOF / peer death.
    ///
    /// # Errors
    /// Returns [`WorkerError`] on I/O failure.
    fn wait_for_wake(&mut self) -> Result<bool, WorkerError>;
}

/// Non-owning view over an initialized 64-byte-aligned SHM slot region.
///
/// Both parent and worker hold a [`ShmSlotView`] referencing the same backing shared memory
/// (either a POSIX `MAP_SHARED` mapping or an aligned heap allocation in Miri tests).
/// All cross-thread/cross-process accesses are strictly synchronized via the 5-state atomic
/// state machine in [`ShmSlotHeader`].
#[derive(Clone, Copy)]
pub struct ShmSlotView {
    base: NonNull<u8>,
    layout: ShmLayout,
    dims: ShmSlotDims,
}

impl fmt::Debug for ShmSlotView {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ShmSlotView")
            .field("layout", &self.layout)
            .field("dims", &self.dims)
            .finish_non_exhaustive()
    }
}

// SAFETY: `ShmSlotView` accesses shared memory strictly through atomics and exclusive
// ownership states synchronized by `SeqCst`/`Acquire`/`Release` transitions on `state`.
unsafe impl Send for ShmSlotView {}
// SAFETY: See above.
unsafe impl Sync for ShmSlotView {}

/// Decoded request header observed by the worker after claiming `PROCESSING`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AcquiredRequest {
    /// Request sequence epoch (`req_seq`) to echo into `resp_seq` upon completion.
    pub seq: u64,
    /// Operation code from [`shm_op`].
    pub op: u32,
    /// Request bit flags.
    pub flags: u32,
    /// Optional `gq_seed` for `CONSTRAIN`.
    pub seed: u32,
    /// Number of valid `f64` inputs in the SHM input slice.
    pub input_len: usize,
}

/// Outcome of a completed SHM evaluation returned to the parent.
#[derive(Clone, Debug, PartialEq)]
pub enum ShmResponseOutcome {
    /// Finite evaluation with `lp` and `output_len` floats written to the caller's output slice.
    Finite {
        /// Scalar log density (0.0 for `CONSTRAIN`).
        lp: f64,
        /// Number of `f64` elements copied to output slice.
        output_len: usize,
    },
    /// Point lies outside target support (`-inf`).
    OutsideSupport,
    /// Non-finite numerical output (`NaN`, `+inf`, or non-finite gradient).
    NonFinite {
        /// Diagnostic detail.
        detail: String,
    },
    /// Recoverable Stan model domain error.
    DomainError {
        /// Diagnostic message.
        message: String,
    },
    /// Fatal worker/protocol error.
    FatalError {
        /// Diagnostic message.
        message: String,
    },
}

/// Response metadata published by the worker during `PROCESSING -> RESP_READY`.
#[derive(Clone, Copy, Debug)]
pub struct ShmPublishPayload<'a> {
    /// Outcome status code from [`shm_status`].
    pub status: u32,
    /// Scalar log density (0.0 for non-density operations).
    pub lp: f64,
    /// Number of `f64` elements written into `out_f64`.
    pub output_len: usize,
    /// Optional UTF-8 error/diagnostic message written into `err_buf`.
    pub err_msg: Option<&'a str>,
}

impl ShmSlotView {
    /// Initialize a freshly allocated, zeroed, 64-byte-aligned region as an `IDLE` SHM slot.
    ///
    /// # Panics
    /// Panics if `layout` capacities or `dims` exceed `u32::MAX`.
    ///
    /// # Safety
    /// - `base` must be 64-byte aligned and point to a valid writable allocation of at least
    ///   `layout.total_bytes` bytes that outlives all views created from it.
    /// - Caller must have exclusive access to the region during initialization (before
    ///   publishing the mapping to the peer).
    #[must_use]
    #[allow(clippy::cast_ptr_alignment)]
    pub unsafe fn init(base: NonNull<u8>, layout: ShmLayout, dims: ShmSlotDims) -> Self {
        debug_assert_eq!((base.as_ptr() as usize) % 64, 0);
        let hdr_ptr = base.as_ptr().cast::<ShmSlotHeader>();
        let input_cap = u32::try_from(layout.input_cap).expect("input_cap fits in u32");
        let output_cap = u32::try_from(layout.output_cap).expect("output_cap fits in u32");
        let unc_dim = u32::try_from(dims.unc_dim).expect("unc_dim fits in u32");
        let constrained_dim =
            u32::try_from(dims.constrained_dim).expect("constrained_dim fits in u32");
        // SAFETY: `base` is 64-byte aligned, exclusively owned, and at least `size_of::<ShmSlotHeader>()` bytes.
        unsafe {
            hdr_ptr.write(ShmSlotHeader {
                magic: SHM_MAGIC,
                version: SHM_VERSION,
                input_cap,
                output_cap,
                unc_dim,
                constrained_dim,
                state: AtomicU32::new(slot_state::IDLE),
                worker_sleeping: AtomicU32::new(0),
                parent_sleeping: AtomicU32::new(0),
                req_seq: AtomicU64::new(0),
                resp_seq: AtomicU64::new(0),
                _pad0: [0; 8],
                op: UnsafeCell::new(0),
                req_flags: UnsafeCell::new(0),
                req_seed: UnsafeCell::new(0),
                req_len: UnsafeCell::new(0),
                resp_status: UnsafeCell::new(0),
                resp_len: UnsafeCell::new(0),
                err_len: UnsafeCell::new(0),
                _pad1: 0,
                resp_lp_bits: UnsafeCell::new(0),
                _pad2: [0; 24],
            });
        }
        Self { base, layout, dims }
    }

    /// Attach to an already-initialized SHM slot region and verify its header magic, version,
    /// capacities, model dimensions, and initial `IDLE` state.
    ///
    /// # Safety
    /// - `base` must be 64-byte aligned and point to a valid shared memory mapping of at least
    ///   `layout.total_bytes` bytes that outlives this view.
    /// - The peer must have already completed [`Self::init`] before this call (synchronized via
    ///   the `REQ_ATTACH_SHM` control message).
    ///
    /// # Errors
    /// Returns [`WorkerError::RemoteError`] if magic, version, capacities, model dimensions,
    /// or initial state do not match.
    pub unsafe fn attach(
        base: NonNull<u8>,
        layout: ShmLayout,
        dims: ShmSlotDims,
    ) -> Result<Self, WorkerError> {
        if !(base.as_ptr() as usize).is_multiple_of(64) {
            return Err(WorkerError::RemoteError(
                "SHM mapping base is not 64-byte aligned".to_owned(),
            ));
        }
        let view = Self { base, layout, dims };
        view.validate_header()?;
        let st = view.header().state.load(Ordering::Acquire);
        if st != slot_state::IDLE {
            return Err(WorkerError::RemoteError(format!(
                "SHM initial state mismatch on attach: expected IDLE (0), got {st}"
            )));
        }
        Ok(view)
    }

    /// Defensively validate immutable header fields (`magic`, `version`, capacities, `unc_dim`,
    /// `constrained_dim`). On any corruption, marks the slot `CLOSED` and returns a fatal error.
    ///
    /// # Errors
    /// Returns [`WorkerError::RemoteError`] on any header integrity violation.
    pub fn validate_header(&self) -> Result<(), WorkerError> {
        let hdr = self.header();
        if hdr.magic != SHM_MAGIC {
            self.mark_closed();
            return Err(WorkerError::RemoteError(format!(
                "SHM magic mismatch: expected {SHM_MAGIC:#x}, got {:#x}",
                hdr.magic
            )));
        }
        if hdr.version != SHM_VERSION {
            self.mark_closed();
            return Err(WorkerError::RemoteError(format!(
                "SHM version mismatch: expected {SHM_VERSION}, got {}",
                hdr.version
            )));
        }
        if hdr.input_cap as usize != self.layout.input_cap
            || hdr.output_cap as usize != self.layout.output_cap
        {
            self.mark_closed();
            return Err(WorkerError::RemoteError(format!(
                "SHM capacity mismatch: expected ({}, {}), got ({}, {})",
                self.layout.input_cap, self.layout.output_cap, hdr.input_cap, hdr.output_cap
            )));
        }
        if hdr.unc_dim as usize != self.dims.unc_dim
            || hdr.constrained_dim as usize != self.dims.constrained_dim
        {
            self.mark_closed();
            return Err(WorkerError::RemoteError(format!(
                "SHM model dims mismatch: expected ({}, {}), got ({}, {})",
                self.dims.unc_dim, self.dims.constrained_dim, hdr.unc_dim, hdr.constrained_dim
            )));
        }
        Ok(())
    }

    /// Return the layout of this slot.
    #[must_use]
    pub const fn layout(&self) -> ShmLayout {
        self.layout
    }

    /// Return the bound model dimensions of this slot.
    #[must_use]
    pub const fn dims(&self) -> ShmSlotDims {
        self.dims
    }

    /// Maximum `f64` input count.
    #[must_use]
    pub const fn input_cap(&self) -> usize {
        self.layout.input_cap
    }

    /// Maximum `f64` output count.
    #[must_use]
    pub const fn output_cap(&self) -> usize {
        self.layout.output_cap
    }

    #[inline]
    #[allow(clippy::cast_ptr_alignment)]
    fn header(&self) -> &ShmSlotHeader {
        // SAFETY: `self.base` is 64-byte aligned, valid for `layout.total_bytes >= 128`,
        // and initialized as a `ShmSlotHeader`. All mutable header fields use atomics or
        // `UnsafeCell`, so shared references on parent and worker are sound.
        unsafe { &*self.base.as_ptr().cast::<ShmSlotHeader>() }
    }

    #[inline]
    #[allow(clippy::cast_ptr_alignment)]
    fn in_f64_ptr(&self) -> *mut f64 {
        // SAFETY: `layout.in_offset` is 64-byte aligned (hence 8-byte aligned) and within
        // `layout.total_bytes`.
        unsafe { self.base.as_ptr().add(self.layout.in_offset).cast::<f64>() }
    }

    #[inline]
    #[allow(clippy::cast_ptr_alignment)]
    fn out_f64_ptr(&self) -> *mut f64 {
        // SAFETY: `layout.out_offset` is 64-byte aligned (hence 8-byte aligned) and within
        // `layout.total_bytes`.
        unsafe { self.base.as_ptr().add(self.layout.out_offset).cast::<f64>() }
    }

    #[inline]
    fn err_buf_ptr(&self) -> *mut u8 {
        // SAFETY: `layout.err_offset` is within `layout.total_bytes` with `SHM_ERR_BUF_LEN` bytes.
        unsafe { self.base.as_ptr().add(self.layout.err_offset) }
    }

    /// Transition the slot to the absorbing `CLOSED` state.
    pub fn mark_closed(&self) {
        self.header()
            .state
            .store(slot_state::CLOSED, Ordering::SeqCst);
    }

    /// Inspect whether the worker is currently marked sleeping (for diagnostics/tests).
    #[must_use]
    pub fn is_worker_sleeping(&self) -> bool {
        self.header().worker_sleeping.load(Ordering::Acquire) != 0
    }

    /// Current atomic state (for diagnostics/tests).
    #[must_use]
    pub fn state(&self) -> u32 {
        self.header().state.load(Ordering::Acquire)
    }

    // -------------------------------------------------------------------------
    // Parent-side protocol methods
    // -------------------------------------------------------------------------

    /// Submit a request from the parent while in `IDLE`, transitioning `IDLE -> REQ_READY`,
    /// and wake the worker if it is parked.
    ///
    /// Returns the monotonically increasing sequence epoch `seq` of the submitted request.
    ///
    /// # Errors
    /// Returns [`WorkerError`] if the header is corrupted, the slot is not `IDLE`,
    /// `input.len() > input_cap`, sequence overflows, or waking the peer fails.
    pub fn parent_submit<W: SlotWake>(
        &self,
        op: u32,
        flags: u32,
        seed: u32,
        input: &[f64],
        wake: &mut W,
    ) -> Result<u64, WorkerError> {
        self.validate_header()?;
        if input.len() > self.layout.input_cap {
            return Err(WorkerError::RemoteError(format!(
                "SHM input len {} exceeds cap {}",
                input.len(),
                self.layout.input_cap
            )));
        }
        let hdr = self.header();
        let cur = hdr.state.load(Ordering::Acquire);
        if cur != slot_state::IDLE {
            if cur == slot_state::CLOSED {
                return Err(WorkerError::UnexpectedEof);
            }
            self.mark_closed();
            return Err(WorkerError::RemoteError(format!(
                "SHM parent_submit expected IDLE, found corrupted/unexpected state {cur}"
            )));
        }

        let cur_req = hdr.req_seq.load(Ordering::Acquire);
        let cur_resp = hdr.resp_seq.load(Ordering::Acquire);
        if cur_req != cur_resp {
            self.mark_closed();
            return Err(WorkerError::RemoteError(format!(
                "SHM IDLE epoch invariant violated: req_seq={cur_req} != resp_seq={cur_resp}"
            )));
        }
        let next_seq = cur_req.checked_add(1).ok_or_else(|| {
            self.mark_closed();
            WorkerError::RemoteError("SHM req_seq overflow".to_owned())
        })?;

        let input_len_u32 = u32::try_from(input.len())
            .map_err(|_| WorkerError::RemoteError("SHM input len exceeds u32::MAX".to_owned()))?;

        // Exclusive parent ownership in IDLE: write request metadata and input payload.
        // SAFETY: State is `IDLE`; per Lean `exclusive_parentWrite_workerAccess`, the worker
        // will not read any request field until it observes `REQ_READY` with Acquire ordering.
        unsafe {
            *hdr.op.get() = op;
            *hdr.req_flags.get() = flags;
            *hdr.req_seed.get() = seed;
            *hdr.req_len.get() = input_len_u32;
            if !input.is_empty() {
                std::ptr::copy_nonoverlapping(input.as_ptr(), self.in_f64_ptr(), input.len());
            }
        }

        hdr.req_seq.store(next_seq, Ordering::Relaxed);
        // SeqCst store publishes all request writes and pairs with worker's SeqCst sleep check.
        hdr.state.store(slot_state::REQ_READY, Ordering::SeqCst);

        // Fast-path plain load avoids an expensive LOCK CMPXCHG on every hot-path call when
        // the worker is awake/spinning; SeqCst preserves the Dekker wakeup invariant.
        if hdr.worker_sleeping.load(Ordering::SeqCst) != 0
            && hdr
                .worker_sleeping
                .compare_exchange(1, 0, Ordering::SeqCst, Ordering::SeqCst)
                .is_ok()
        {
            wake.wake_peer()?;
        }

        Ok(next_seq)
    }

    /// Wait for the worker to publish `RESP_READY` for `expected_seq`, decode the response
    /// directly into `out_buf` (zero heap allocation on the finite hot path!), and reset
    /// the slot `RESP_READY -> IDLE`.
    ///
    /// # Errors
    /// Returns [`WorkerError::UnexpectedEof`] immediately if the slot closes or the wake pipe
    /// hits EOF (e.g. worker `SIGKILL` mid-request), or [`WorkerError::RemoteError`] if any
    /// header field, state value, or sequence epoch is corrupted.
    #[allow(clippy::too_many_lines)]
    pub fn parent_wait_and_consume<W: SlotWake>(
        &self,
        expected_seq: u64,
        out_buf: Option<&mut [f64]>,
        spin_iters: u32,
        wake: &mut W,
    ) -> Result<ShmResponseOutcome, WorkerError> {
        let hdr = self.header();

        'wait: loop {
            for _ in 0..spin_iters {
                match hdr.state.load(Ordering::Acquire) {
                    slot_state::RESP_READY => break 'wait,
                    slot_state::REQ_READY | slot_state::PROCESSING => std::hint::spin_loop(),
                    slot_state::CLOSED => return Err(WorkerError::UnexpectedEof),
                    unexpected => {
                        self.mark_closed();
                        return Err(WorkerError::RemoteError(format!(
                            "SHM corrupted/unexpected state {unexpected} while waiting for response"
                        )));
                    }
                }
            }

            // Dekker SeqCst sleep announcement before blocking on wake channel.
            hdr.parent_sleeping.store(1, Ordering::SeqCst);
            match hdr.state.load(Ordering::SeqCst) {
                slot_state::RESP_READY => {
                    hdr.parent_sleeping.store(0, Ordering::Release);
                    break 'wait;
                }
                slot_state::REQ_READY | slot_state::PROCESSING => {}
                slot_state::CLOSED => {
                    hdr.parent_sleeping.store(0, Ordering::Release);
                    return Err(WorkerError::UnexpectedEof);
                }
                unexpected => {
                    hdr.parent_sleeping.store(0, Ordering::Release);
                    self.mark_closed();
                    return Err(WorkerError::RemoteError(format!(
                        "SHM corrupted/unexpected state {unexpected} before sleep"
                    )));
                }
            }

            let peer_awake = wake.wait_for_wake()?;
            hdr.parent_sleeping.store(0, Ordering::Release);
            if !peer_awake {
                self.mark_closed();
                return Err(WorkerError::UnexpectedEof);
            }
        }

        // Defensively validate header integrity and epoch equality (Lean `no_stale_response`).
        self.validate_header()?;
        let resp_seq = hdr.resp_seq.load(Ordering::Acquire);
        if resp_seq != expected_seq {
            self.mark_closed();
            return Err(WorkerError::RemoteError(format!(
                "SHM epoch mismatch: expected {expected_seq}, got {resp_seq}"
            )));
        }

        // Exclusive parent ownership in RESP_READY: read response metadata and output payload.
        // SAFETY: State is `RESP_READY` observed with Acquire ordering; per Lean
        // `exclusive_parentRead_workerAccess`, the worker does not touch payload buffers until
        // we transition `RESP_READY -> IDLE -> REQ_READY`.
        let (status, resp_len, err_len, lp_bits) = unsafe {
            (
                *hdr.resp_status.get(),
                *hdr.resp_len.get() as usize,
                *hdr.err_len.get() as usize,
                *hdr.resp_lp_bits.get(),
            )
        };

        let outcome = match status {
            shm_status::FINITE => {
                if resp_len > self.layout.output_cap {
                    self.mark_closed();
                    return Err(WorkerError::RemoteError(format!(
                        "SHM response len {resp_len} exceeds cap {}",
                        self.layout.output_cap
                    )));
                }
                if let Some(dst) = out_buf {
                    if dst.len() < resp_len {
                        self.mark_closed();
                        return Err(WorkerError::RemoteError(format!(
                            "SHM caller out_buf len {} < resp_len {resp_len}",
                            dst.len()
                        )));
                    }
                    if resp_len > 0 {
                        // SAFETY: State is `RESP_READY`, `resp_len <= output_cap`, and `dst` is valid for `resp_len` elements.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                self.out_f64_ptr(),
                                dst.as_mut_ptr(),
                                resp_len,
                            );
                        }
                    }
                }
                ShmResponseOutcome::Finite {
                    lp: f64::from_bits(lp_bits),
                    output_len: resp_len,
                }
            }
            shm_status::OUTSIDE_SUPPORT => ShmResponseOutcome::OutsideSupport,
            shm_status::NON_FINITE => ShmResponseOutcome::NonFinite {
                detail: self.read_err_string(err_len),
            },
            shm_status::DOMAIN_ERROR => ShmResponseOutcome::DomainError {
                message: self.read_err_string(err_len),
            },
            shm_status::FATAL_ERROR => ShmResponseOutcome::FatalError {
                message: self.read_err_string(err_len),
            },
            other => {
                self.mark_closed();
                return Err(WorkerError::RemoteError(format!(
                    "invalid SHM response status {other}"
                )));
            }
        };

        // Transition RESP_READY -> IDLE (Release ensures all payload reads complete first).
        hdr.state.store(slot_state::IDLE, Ordering::Release);
        Ok(outcome)
    }

    /// Complete a `PIPE_FRAME` handoff on the parent side after the binary response frame
    /// has already been received on `stdout`, verifying header, `RESP_READY`, and `resp_seq`
    /// before resetting `RESP_READY -> IDLE`.
    ///
    /// # Errors
    /// Returns [`WorkerError`] if the slot is closed, corrupted, or epoch mismatches.
    pub fn parent_finish_pipe_handoff(&self, expected_seq: u64) -> Result<(), WorkerError> {
        self.validate_header()?;
        let hdr = self.header();
        let st = hdr.state.load(Ordering::Acquire);
        if st == slot_state::CLOSED {
            return Err(WorkerError::UnexpectedEof);
        }
        if st != slot_state::RESP_READY {
            self.mark_closed();
            return Err(WorkerError::RemoteError(format!(
                "SHM pipe handoff expected RESP_READY, found {st}"
            )));
        }
        let resp_seq = hdr.resp_seq.load(Ordering::Acquire);
        if resp_seq != expected_seq {
            self.mark_closed();
            return Err(WorkerError::RemoteError(format!(
                "SHM pipe handoff epoch mismatch: expected {expected_seq}, got {resp_seq}"
            )));
        }
        hdr.state.store(slot_state::IDLE, Ordering::Release);
        Ok(())
    }

    // -------------------------------------------------------------------------
    // Worker-side protocol methods
    // -------------------------------------------------------------------------

    /// Wait for the parent to publish `REQ_READY` (spinning up to `spin_iters` before parking
    /// on `wake`), claim `REQ_READY -> PROCESSING`, validate header/epoch/bounds, and return
    /// the request metadata.
    ///
    /// Returns `Ok(None)` when the slot transitions to `CLOSED` or the wake pipe hits EOF.
    ///
    /// # Errors
    /// Returns [`WorkerError`] on I/O error or any header/state/epoch corruption.
    pub fn worker_acquire_request<W: SlotWake>(
        &self,
        spin_iters: u32,
        wake: &mut W,
    ) -> Result<Option<AcquiredRequest>, WorkerError> {
        let hdr = self.header();

        'wait: loop {
            for _ in 0..spin_iters {
                match hdr.state.load(Ordering::Acquire) {
                    slot_state::REQ_READY => break 'wait,
                    slot_state::IDLE | slot_state::RESP_READY => std::hint::spin_loop(),
                    slot_state::CLOSED => return Ok(None),
                    unexpected => {
                        self.mark_closed();
                        if hdr.parent_sleeping.load(Ordering::SeqCst) != 0
                            && hdr
                                .parent_sleeping
                                .compare_exchange(1, 0, Ordering::SeqCst, Ordering::SeqCst)
                                .is_ok()
                        {
                            let _ = wake.wake_peer();
                        }
                        return Err(WorkerError::RemoteError(format!(
                            "SHM worker observed corrupted/unexpected state {unexpected}"
                        )));
                    }
                }
            }

            // Dekker SeqCst sleep announcement before blocking on wake channel.
            hdr.worker_sleeping.store(1, Ordering::SeqCst);
            match hdr.state.load(Ordering::SeqCst) {
                slot_state::REQ_READY => {
                    hdr.worker_sleeping.store(0, Ordering::Release);
                    break 'wait;
                }
                slot_state::IDLE | slot_state::RESP_READY => {}
                slot_state::CLOSED => {
                    hdr.worker_sleeping.store(0, Ordering::Release);
                    return Ok(None);
                }
                unexpected => {
                    hdr.worker_sleeping.store(0, Ordering::Release);
                    self.mark_closed();
                    return Err(WorkerError::RemoteError(format!(
                        "SHM worker observed corrupted/unexpected state {unexpected} before sleep"
                    )));
                }
            }

            let peer_awake = wake.wait_for_wake()?;
            hdr.worker_sleeping.store(0, Ordering::Release);
            if !peer_awake {
                self.mark_closed();
                return Ok(None);
            }
        }

        // Claim REQ_READY -> PROCESSING (Acquire pairs with parent's SeqCst publish).
        if let Err(actual) = hdr.state.compare_exchange(
            slot_state::REQ_READY,
            slot_state::PROCESSING,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            if actual == slot_state::CLOSED {
                return Ok(None);
            }
            self.mark_closed();
            return Err(WorkerError::RemoteError(format!(
                "SHM worker CAS REQ_READY -> PROCESSING observed unexpected state {actual}"
            )));
        }

        self.validate_header()?;
        let seq = hdr.req_seq.load(Ordering::Acquire);
        let prev_resp = hdr.resp_seq.load(Ordering::Acquire);
        if prev_resp.checked_add(1) != Some(seq) {
            self.mark_closed();
            return Err(WorkerError::RemoteError(format!(
                "SHM worker epoch invariant violated: req_seq={seq} != resp_seq+1 (resp_seq={prev_resp})"
            )));
        }

        // SAFETY: Worker exclusively owns payload metadata in `PROCESSING` (Lean `workerAcquire`).
        let (op, flags, seed, input_len) = unsafe {
            (
                *hdr.op.get(),
                *hdr.req_flags.get(),
                *hdr.req_seed.get(),
                *hdr.req_len.get() as usize,
            )
        };
        if input_len > self.layout.input_cap {
            self.mark_closed();
            return Err(WorkerError::RemoteError(format!(
                "SHM worker observed input_len {input_len} > cap {}",
                self.layout.input_cap
            )));
        }

        Ok(Some(AcquiredRequest {
            seq,
            op,
            flags,
            seed,
            input_len,
        }))
    }

    /// Borrow the input `f64` slice and mutable output `f64` slice during `PROCESSING`.
    ///
    /// # Safety
    /// Caller must currently hold exclusive worker ownership (`state == PROCESSING`),
    /// `input_len <= self.input_cap()`, and `output_len <= self.output_cap()`.
    /// Returned slices MUST be dropped before calling [`Self::worker_publish_response`].
    #[inline]
    #[must_use]
    pub unsafe fn worker_payload_slices(
        &mut self,
        input_len: usize,
        output_len: usize,
    ) -> (&[f64], &mut [f64]) {
        debug_assert!(input_len <= self.layout.input_cap);
        debug_assert!(output_len <= self.layout.output_cap);
        // SAFETY: `in_f64_ptr` and `out_f64_ptr` are strictly disjoint, 64-byte aligned regions
        // within the SHM allocation, and the worker holds exclusive ownership in `PROCESSING`.
        unsafe {
            let inp = std::slice::from_raw_parts(self.in_f64_ptr(), input_len);
            let out = std::slice::from_raw_parts_mut(self.out_f64_ptr(), output_len);
            (inp, out)
        }
    }

    /// Publish a completed response from `PROCESSING -> RESP_READY` and wake the parent if parked.
    ///
    /// When `notify_parent` is `false` (used for `PIPE_FRAME` where the worker is about to
    /// flush a binary response frame on `stdout`), no separate wake byte is sent.
    ///
    /// # Errors
    /// Returns [`WorkerError`] if waking the parent fails or `output_len` overflows.
    pub fn worker_publish_response<W: SlotWake>(
        &self,
        seq: u64,
        payload: ShmPublishPayload<'_>,
        notify_parent: bool,
        wake: &mut W,
    ) -> Result<(), WorkerError> {
        let hdr = self.header();
        let out_len_u32 = u32::try_from(payload.output_len)
            .map_err(|_| WorkerError::RemoteError("SHM output_len exceeds u32::MAX".to_owned()))?;
        let err_len_u32 = if let Some(msg) = payload.err_msg {
            self.write_err_string(msg)
        } else {
            0
        };

        // SAFETY: Worker exclusively owns response metadata in `PROCESSING` (Lean `workerComplete`).
        unsafe {
            *hdr.resp_status.get() = payload.status;
            *hdr.resp_len.get() = out_len_u32;
            *hdr.err_len.get() = err_len_u32;
            *hdr.resp_lp_bits.get() = payload.lp.to_bits();
        }
        hdr.resp_seq.store(seq, Ordering::Relaxed);
        // SeqCst store publishes all response writes and pairs with parent's SeqCst sleep check.
        hdr.state.store(slot_state::RESP_READY, Ordering::SeqCst);

        if notify_parent
            && hdr.parent_sleeping.load(Ordering::SeqCst) != 0
            && hdr
                .parent_sleeping
                .compare_exchange(1, 0, Ordering::SeqCst, Ordering::SeqCst)
                .is_ok()
        {
            wake.wake_peer()?;
        }
        Ok(())
    }

    fn write_err_string(&self, msg: &str) -> u32 {
        let bytes = msg.as_bytes();
        let mut copy_len = bytes.len().min(SHM_ERR_BUF_LEN);
        while copy_len > 0 && !msg.is_char_boundary(copy_len) {
            copy_len -= 1;
        }
        if copy_len > 0 {
            // SAFETY: Worker exclusively owns `err_buf` in `PROCESSING`, `copy_len <= SHM_ERR_BUF_LEN`.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.err_buf_ptr(), copy_len);
            }
        }
        u32::try_from(copy_len).unwrap_or(0)
    }

    fn read_err_string(&self, raw_len: usize) -> String {
        let len = raw_len.min(SHM_ERR_BUF_LEN);
        let mut buf = vec![0_u8; len];
        if len > 0 {
            // SAFETY: Parent exclusively owns `err_buf` in `RESP_READY`, `len <= SHM_ERR_BUF_LEN`.
            unsafe {
                std::ptr::copy_nonoverlapping(self.err_buf_ptr(), buf.as_mut_ptr(), len);
            }
        }
        String::from_utf8_lossy(&buf).into_owned()
    }
}

// =============================================================================
// Unix POSIX MAP_SHARED mmap backing (Linux & macOS)
// =============================================================================

#[cfg(unix)]
pub mod unix {
    //! Hardened POSIX `MAP_SHARED` file-backed `mmap` owner for [`ShmSlotView`].
    //!
    //! Security & reliability invariants:
    //! - Creates a `0600` private temporary file with `O_CREAT | O_EXCL | O_NOFOLLOW`
    //!   (and `O_CLOEXEC` set by `std::fs::OpenOptions`).
    //! - Eagerly zero-fills every byte via `write_all` before `mmap` so backing pages are
    //!   physically committed and `SIGBUS` on `/dev/shm` or `/tmp` exhaustion cannot occur.
    //! - Verifies `fstat` regular-file type, effective UID ownership, exact `0600` permissions,
    //!   and exact `total_bytes` size on BOTH parent and worker before calling `mmap`.
    //! - Unlinks the path immediately after child attachment (and on any early error via
    //!   [`UnlinkOnDrop`]) so zero leftover files remain on disk even after `SIGKILL`.

    use std::ffi::{c_int, c_void};
    use std::fs::{File, OpenOptions};
    use std::io::Write;
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
    use std::os::unix::io::AsRawFd;
    use std::path::{Path, PathBuf};
    use std::ptr::{self, NonNull};
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::{ShmLayout, ShmSlotDims, ShmSlotView};
    use crate::worker::WorkerError;

    const PROT_READ: c_int = 0x1;
    const PROT_WRITE: c_int = 0x2;
    const MAP_SHARED: c_int = 0x1;

    // Platform-specific POSIX `O_NOFOLLOW` values (verified per OS/arch; 0 fallback still
    // guarded by explicit `symlink_metadata` + `fstat` regular-file checks).
    #[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")))]
    const O_NOFOLLOW: c_int = 0x10000;
    #[cfg(all(
        target_os = "linux",
        not(any(
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "mips",
            target_arch = "mips64",
            target_arch = "powerpc",
            target_arch = "powerpc64",
            target_arch = "sparc",
            target_arch = "sparc64"
        ))
    ))]
    const O_NOFOLLOW: c_int = 0x20000;
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "openbsd",
        target_os = "dragonfly"
    ))]
    const O_NOFOLLOW: c_int = 0x0100;
    #[cfg(not(any(
        all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")),
        all(
            target_os = "linux",
            not(any(
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "mips",
                target_arch = "mips64",
                target_arch = "powerpc",
                target_arch = "powerpc64",
                target_arch = "sparc",
                target_arch = "sparc64"
            ))
        ),
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "openbsd",
        target_os = "dragonfly"
    )))]
    const O_NOFOLLOW: c_int = 0;

    #[cfg(all(target_os = "linux", target_pointer_width = "32"))]
    type OffT = i32;
    #[cfg(not(all(target_os = "linux", target_pointer_width = "32")))]
    type OffT = i64;

    unsafe extern "C" {
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: OffT,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> c_int;
        fn geteuid() -> u32;
    }

    fn current_euid() -> u32 {
        // SAFETY: POSIX `geteuid()` takes no arguments, never fails, and returns `uid_t` (`u32`).
        unsafe { geteuid() }
    }

    static SHM_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

    /// RAII owner of a POSIX `MAP_SHARED` `mmap` region backing a [`ShmSlotView`].
    pub struct UnixShmRegion {
        view: ShmSlotView,
        ptr: NonNull<c_void>,
        len: usize,
    }

    impl std::fmt::Debug for UnixShmRegion {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("UnixShmRegion")
                .field("layout", &self.view.layout())
                .field("dims", &self.view.dims())
                .field("len", &self.len)
                .finish_non_exhaustive()
        }
    }

    // SAFETY: The `mmap` mapping is process-wide and `ShmSlotView` enforces atomic SPSC
    // synchronization; moving ownership of the mapping between threads is sound.
    unsafe impl Send for UnixShmRegion {}
    // SAFETY: See above.
    unsafe impl Sync for UnixShmRegion {}

    impl Drop for UnixShmRegion {
        fn drop(&mut self) {
            self.view.mark_closed();
            // SAFETY: `self.ptr` and `self.len` were returned by a successful POSIX `mmap` call
            // and have not yet been unmapped.
            unsafe {
                let _ = munmap(self.ptr.as_ptr(), self.len);
            }
        }
    }

    /// RAII guard ensuring the temporary SHM backing file is unlinked even on early error.
    #[derive(Debug)]
    pub struct UnlinkOnDrop {
        path: Option<PathBuf>,
    }

    impl UnlinkOnDrop {
        /// Create a guard that unlinks `path` on drop unless already unlinked.
        #[must_use]
        pub const fn new(path: PathBuf) -> Self {
            Self { path: Some(path) }
        }

        /// Return the backing path while still linked.
        #[must_use]
        pub fn path(&self) -> Option<&Path> {
            self.path.as_deref()
        }

        /// Unlink the backing file immediately (idempotent).
        pub fn unlink_now(&mut self) {
            if let Some(p) = self.path.take() {
                let _ = std::fs::remove_file(p);
            }
        }
    }

    impl Drop for UnlinkOnDrop {
        fn drop(&mut self) {
            self.unlink_now();
        }
    }

    fn choose_shm_dir() -> PathBuf {
        #[cfg(target_os = "linux")]
        {
            let dev_shm = Path::new("/dev/shm");
            if dev_shm.is_dir() {
                return dev_shm.to_path_buf();
            }
        }
        std::env::temp_dir()
    }

    /// Verify via `fstat` on the already-open descriptor that the SHM backing file is a
    /// regular file owned by the current effective UID with exact `0600` permissions and
    /// exact `expected_bytes` length.
    fn verify_shm_file_metadata(file: &File, expected_bytes: usize) -> Result<(), WorkerError> {
        let meta = file.metadata()?;
        if !meta.is_file() {
            return Err(WorkerError::RemoteError(
                "SHM backing path is not a regular file".to_owned(),
            ));
        }
        let expected_u64 = u64::try_from(expected_bytes)
            .map_err(|_| WorkerError::RemoteError("SHM expected_bytes overflow".to_owned()))?;
        if meta.size() != expected_u64 {
            return Err(WorkerError::RemoteError(format!(
                "SHM file size mismatch: expected {expected_u64}, got {}",
                meta.size()
            )));
        }
        let perms = meta.mode() & 0o777;
        if perms != 0o600 {
            return Err(WorkerError::RemoteError(format!(
                "SHM file permissions mismatch: expected 0600, got {perms:04o}"
            )));
        }
        let euid = current_euid();
        if meta.uid() != euid {
            return Err(WorkerError::RemoteError(format!(
                "SHM file owner UID mismatch: expected {euid}, got {}",
                meta.uid()
            )));
        }
        Ok(())
    }

    /// Eagerly zero-fill all `total_bytes` of `file` via `write_all` + `flush` so the OS
    /// physically commits every backing page before `mmap` (eliminating `SIGBUS` on tmpfs
    /// or filesystem exhaustion).
    fn preallocate_zero_filled(file: &mut File, total_bytes: usize) -> Result<(), WorkerError> {
        const ZERO_PAGE: [u8; 4096] = [0_u8; 4096];
        let mut remaining = total_bytes;
        while remaining > 0 {
            let chunk = remaining.min(ZERO_PAGE.len());
            file.write_all(&ZERO_PAGE[..chunk])?;
            remaining -= chunk;
        }
        file.flush()?;
        Ok(())
    }

    fn create_private_shm_file(total_bytes: usize) -> Result<(File, UnlinkOnDrop), WorkerError> {
        let dir = choose_shm_dir();
        let pid = std::process::id();
        for _ in 0..32 {
            let seq = SHM_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = dir.join(format!("nmx-stan-shm-{pid}-{seq}.bin"));
            match OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .mode(0o600)
                .custom_flags(O_NOFOLLOW)
                .open(&path)
            {
                Ok(mut file) => {
                    let guard = UnlinkOnDrop::new(path);
                    preallocate_zero_filled(&mut file, total_bytes)?;
                    verify_shm_file_metadata(&file, total_bytes)?;
                    return Ok((file, guard));
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(e) => return Err(WorkerError::Io(e)),
            }
        }
        Err(WorkerError::RemoteError(
            "failed to allocate unique SHM temp file after 32 attempts".to_owned(),
        ))
    }

    fn mmap_shared(file: &File, len: usize) -> Result<NonNull<c_void>, WorkerError> {
        let map_failed = std::ptr::without_provenance_mut::<c_void>(usize::MAX);
        // SAFETY: `file` is a valid, pre-allocated, `fstat`-verified regular file descriptor of
        // exact length `len`. Passing `ptr::null_mut()` lets the kernel choose a page-aligned
        // (hence 64-byte-aligned) address for a `MAP_SHARED` mapping.
        let raw = unsafe {
            mmap(
                ptr::null_mut(),
                len,
                PROT_READ | PROT_WRITE,
                MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if raw == map_failed || raw.is_null() {
            return Err(WorkerError::Io(std::io::Error::last_os_error()));
        }
        NonNull::new(raw).ok_or_else(|| {
            WorkerError::RemoteError("mmap returned null pointer unexpectedly".to_owned())
        })
    }

    impl UnixShmRegion {
        /// Create and initialize a new parent-side SHM region backed by a pre-allocated,
        /// zero-filled `0600` temp file.
        ///
        /// Caller should pass `guard.path()` to the child worker in `REQ_ATTACH_SHM`, and
        /// immediately call `guard.unlink_now()` once the child acknowledges attachment.
        ///
        /// # Errors
        /// Returns [`WorkerError`] if temp-file creation, zero-fill pre-allocation, `fstat`
        /// verification, or `mmap` fails.
        pub fn create_parent(
            layout: ShmLayout,
            dims: ShmSlotDims,
        ) -> Result<(Self, UnlinkOnDrop), WorkerError> {
            let (file, guard) = create_private_shm_file(layout.total_bytes)?;
            let ptr = mmap_shared(&file, layout.total_bytes)?;
            drop(file);
            let base = ptr.cast::<u8>();
            // SAFETY: `mmap` returns page-aligned (>= 4096, hence 64-byte aligned) zeroed
            // memory of length `layout.total_bytes` that is exclusively owned until the path
            // is sent to the worker.
            let view = unsafe { ShmSlotView::init(base, layout, dims) };
            Ok((
                Self {
                    view,
                    ptr,
                    len: layout.total_bytes,
                },
                guard,
            ))
        }

        /// Open and map an existing SHM region on the child worker side, rejecting symlinks,
        /// non-regular files, wrong UID/permissions/size, and invalid header metadata.
        ///
        /// # Errors
        /// Returns [`WorkerError`] if opening, `fstat` verification, `mmap`, or header
        /// verification fails.
        pub fn attach_worker(
            path: &Path,
            layout: ShmLayout,
            dims: ShmSlotDims,
        ) -> Result<Self, WorkerError> {
            let sym_meta = std::fs::symlink_metadata(path)?;
            if sym_meta.file_type().is_symlink() {
                return Err(WorkerError::RemoteError(
                    "refusing to attach SHM through symlink".to_owned(),
                ));
            }
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .custom_flags(O_NOFOLLOW)
                .open(path)?;
            verify_shm_file_metadata(&file, layout.total_bytes)?;
            let ptr = mmap_shared(&file, layout.total_bytes)?;
            drop(file);
            let base = ptr.cast::<u8>();
            // SAFETY: `mmap` returned a page-aligned mapping of exact length `layout.total_bytes`
            // initialized by the parent before sending `REQ_ATTACH_SHM`.
            let view = match unsafe { ShmSlotView::attach(base, layout, dims) } {
                Ok(v) => v,
                Err(e) => {
                    // SAFETY: `ptr` was just returned by `mmap_shared` and is not stored anywhere.
                    unsafe {
                        let _ = munmap(ptr.as_ptr(), layout.total_bytes);
                    }
                    return Err(e);
                }
            };
            Ok(Self {
                view,
                ptr,
                len: layout.total_bytes,
            })
        }

        /// Return the non-owning [`ShmSlotView`] for this mapping.
        #[must_use]
        pub const fn view(&self) -> ShmSlotView {
            self.view
        }
    }
}

// =============================================================================
// Miri-verifiable 2-thread SPSC unit tests (Stacked Borrows & Tree Borrows)
// =============================================================================

#[cfg(test)]
mod tests {
    use std::alloc::{Layout, alloc_zeroed, dealloc};
    use std::ptr::NonNull;
    use std::sync::{Arc, Condvar, Mutex};
    use std::thread;

    use super::*;

    /// Owned 64-byte-aligned heap allocation for Miri testing of [`ShmSlotView`].
    struct HeapShmBacking {
        ptr: NonNull<u8>,
        alloc_layout: Layout,
        slot_layout: ShmLayout,
        dims: ShmSlotDims,
    }

    // SAFETY: `HeapShmBacking` owns a raw heap allocation whose accesses are synchronized
    // strictly through `ShmSlotView`'s atomic state machine.
    unsafe impl Send for HeapShmBacking {}
    // SAFETY: See above.
    unsafe impl Sync for HeapShmBacking {}

    impl HeapShmBacking {
        fn new(input_cap: usize, output_cap: usize, dims: ShmSlotDims) -> Arc<Self> {
            let slot_layout = ShmLayout::compute(input_cap, output_cap).expect("valid layout");
            let alloc_layout =
                Layout::from_size_align(slot_layout.total_bytes, 64).expect("valid alloc layout");
            // SAFETY: `alloc_layout` has non-zero size and power-of-two alignment 64.
            let raw = unsafe { alloc_zeroed(alloc_layout) };
            let ptr = NonNull::new(raw).expect("allocation failed");
            // SAFETY: `ptr` is freshly allocated, 64-byte aligned, exclusively owned, and
            // valid for `slot_layout.total_bytes`.
            let _ = unsafe { ShmSlotView::init(ptr, slot_layout, dims) };
            Arc::new(Self {
                ptr,
                alloc_layout,
                slot_layout,
                dims,
            })
        }

        fn view(&self) -> ShmSlotView {
            // SAFETY: `self.ptr` was initialized by `ShmSlotView::init` and lives for the
            // lifetime of `Arc<Self>`.
            unsafe { ShmSlotView::attach(self.ptr, self.slot_layout, self.dims) }
                .expect("attach valid")
        }

        #[allow(clippy::cast_ptr_alignment)]
        fn header_raw(&self) -> *mut ShmSlotHeader {
            self.ptr.as_ptr().cast::<ShmSlotHeader>()
        }
    }

    impl Drop for HeapShmBacking {
        fn drop(&mut self) {
            // SAFETY: `self.ptr` was allocated with `alloc_zeroed(self.alloc_layout)` and
            // this `Drop` runs only after all `Arc` clones are gone.
            unsafe { dealloc(self.ptr.as_ptr(), self.alloc_layout) };
        }
    }

    /// In-process 1-way wake channel (Miri-compatible stand-in for Unix pipe).
    struct WakeState {
        pending: usize,
        closed: bool,
    }

    struct WakeChannel {
        lock: Mutex<WakeState>,
        cv: Condvar,
    }

    impl WakeChannel {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                lock: Mutex::new(WakeState {
                    pending: 0,
                    closed: false,
                }),
                cv: Condvar::new(),
            })
        }

        fn send(&self) {
            let mut st = self.lock.lock().expect("lock");
            st.pending += 1;
            self.cv.notify_one();
        }

        fn close(&self) {
            let mut st = self.lock.lock().expect("lock");
            st.closed = true;
            self.cv.notify_all();
        }

        fn recv(&self) -> bool {
            let mut st = self.lock.lock().expect("lock");
            while st.pending == 0 && !st.closed {
                st = self.cv.wait(st).expect("wait");
            }
            if st.pending > 0 {
                st.pending -= 1;
                true
            } else {
                false
            }
        }
    }

    struct PairWake {
        tx: Arc<WakeChannel>,
        rx: Arc<WakeChannel>,
    }

    impl SlotWake for PairWake {
        fn wake_peer(&mut self) -> Result<(), WorkerError> {
            self.tx.send();
            Ok(())
        }

        fn wait_for_wake(&mut self) -> Result<bool, WorkerError> {
            Ok(self.rx.recv())
        }
    }

    #[test]
    fn miri_layout_bounds_and_kill_switch_env() {
        // Invalid zero or oversized capacities return None (triggering clean pipe fallback).
        assert_eq!(ShmLayout::compute(0, 64), None);
        assert_eq!(ShmLayout::compute(64, 0), None);
        assert_eq!(ShmLayout::compute(SHM_MAX_F64_CAP + 1, 64), None);
        assert_eq!(ShmLayout::compute(64, SHM_MAX_F64_CAP + 1), None);

        // Valid boundaries satisfy alignment, disjointness, and total_bytes upper bound.
        for (in_cap, out_cap) in [
            (1, 1),
            (1, SHM_MAX_F64_CAP),
            (SHM_MAX_F64_CAP, 1),
            (SHM_MAX_F64_CAP, SHM_MAX_F64_CAP),
        ] {
            let l = ShmLayout::compute(in_cap, out_cap).expect("valid layout");
            assert_eq!(l.err_offset, 128);
            assert_eq!(l.in_offset, 640);
            assert_eq!(l.err_offset % 64, 0);
            assert_eq!(l.in_offset % 64, 0);
            assert_eq!(l.out_offset % 64, 0);
            assert_eq!(l.total_bytes % 64, 0);
            assert!(l.in_offset + l.input_cap * 8 <= l.out_offset);
            assert!(l.out_offset + l.output_cap * 8 <= l.total_bytes);
            assert!(l.total_bytes >= 4096 && l.total_bytes <= SHM_MAX_TOTAL_BYTES);
        }

        // Kill switch `NUMENOMICS_STAN_SHM=0` (and truthy/falsy variants).
        assert!(parse_shm_env_enabled(None, None));
        assert!(parse_shm_env_enabled(Some("1"), None));
        assert!(parse_shm_env_enabled(Some("true"), None));
        assert!(!parse_shm_env_enabled(Some("0"), None));
        assert!(!parse_shm_env_enabled(Some(" 0 "), None));
        assert!(!parse_shm_env_enabled(Some("false"), None));
        assert!(!parse_shm_env_enabled(Some("FALSE"), None));
        assert!(!parse_shm_env_enabled(Some("no"), None));
        assert!(!parse_shm_env_enabled(Some("off"), None));
        assert!(!parse_shm_env_enabled(None, Some("1")));
        assert!(!parse_shm_env_enabled(None, Some("true")));
        assert!(parse_shm_env_enabled(None, Some("0")));
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn miri_spsc_roundtrip_spin_and_park() {
        let dims = ShmSlotDims {
            unc_dim: 4,
            constrained_dim: 4,
        };
        let backing = HeapShmBacking::new(8, 8, dims);
        let p2w = WakeChannel::new();
        let w2p = WakeChannel::new();

        let worker_backing = Arc::clone(&backing);
        let mut worker_view = worker_backing.view();
        let mut worker_wake = PairWake {
            tx: Arc::clone(&w2p),
            rx: Arc::clone(&p2w),
        };
        let worker_tx_close = Arc::clone(&w2p);

        let worker_handle = thread::spawn(move || {
            let _keep_backing_alive = worker_backing;
            // Low spin budget (2) exercises both spin and park/wake paths under Miri!
            while let Some(req) = worker_view
                .worker_acquire_request(2, &mut worker_wake)
                .expect("acquire")
            {
                match req.op {
                    shm_op::LOG_DENSITY_GRAD => {
                        let (lp, status, msg) = {
                            // SAFETY: Worker holds exclusive ownership in `PROCESSING`.
                            let (inp, out) = unsafe {
                                worker_view.worker_payload_slices(req.input_len, req.input_len)
                            };
                            if inp[0].is_nan() {
                                (0.0, shm_status::NON_FINITE, Some("input was NaN"))
                            } else if inp[0] < -1000.0 {
                                (f64::NEG_INFINITY, shm_status::OUTSIDE_SUPPORT, None)
                            } else if inp[0] > 1000.0 {
                                (0.0, shm_status::DOMAIN_ERROR, Some("domain exceeded"))
                            } else {
                                let mut sum = 0.0_f64;
                                for (i, &x) in inp.iter().enumerate() {
                                    sum += -0.5 * x * x;
                                    out[i] = -x;
                                }
                                (sum, shm_status::FINITE, None)
                            }
                        };
                        let output_len = if status == shm_status::FINITE {
                            req.input_len
                        } else {
                            0
                        };
                        worker_view
                            .worker_publish_response(
                                req.seq,
                                ShmPublishPayload {
                                    status,
                                    lp,
                                    output_len,
                                    err_msg: msg,
                                },
                                true,
                                &mut worker_wake,
                            )
                            .expect("publish");
                    }
                    shm_op::SHUTDOWN => {
                        worker_view
                            .worker_publish_response(
                                req.seq,
                                ShmPublishPayload {
                                    status: shm_status::FINITE,
                                    lp: 0.0,
                                    output_len: 0,
                                    err_msg: None,
                                },
                                true,
                                &mut worker_wake,
                            )
                            .expect("publish shutdown");
                        break;
                    }
                    _ => unreachable!("unexpected op"),
                }
            }
            worker_tx_close.close();
        });

        let view = backing.view();
        let mut parent_wake = PairWake {
            tx: Arc::clone(&p2w),
            rx: Arc::clone(&w2p),
        };
        let mut grad = [0.0_f64; 4];

        for iter in 0..16_u32 {
            let x = [f64::from(iter) * 0.25, -1.5, 2.0, f64::from(iter) * -0.1];
            let seq = view
                .parent_submit(shm_op::LOG_DENSITY_GRAD, 0, 0, &x, &mut parent_wake)
                .expect("submit");
            assert_eq!(seq, u64::from(iter) + 1);
            let outcome = view
                .parent_wait_and_consume(seq, Some(&mut grad), 2, &mut parent_wake)
                .expect("consume");
            let expected_lp: f64 = x.iter().map(|v| -0.5 * v * v).sum();
            match outcome {
                ShmResponseOutcome::Finite { lp, output_len } => {
                    assert_eq!(output_len, 4);
                    assert_eq!(lp.to_bits(), expected_lp.to_bits());
                    for i in 0..4 {
                        assert_eq!(grad[i].to_bits(), (-x[i]).to_bits());
                    }
                }
                other => panic!("expected Finite, got {other:?}"),
            }
        }

        // OutsideSupport
        let seq = view
            .parent_submit(
                shm_op::LOG_DENSITY_GRAD,
                0,
                0,
                &[-2000.0, 0.0, 0.0, 0.0],
                &mut parent_wake,
            )
            .expect("submit outside");
        assert_eq!(
            view.parent_wait_and_consume(seq, Some(&mut grad), 2, &mut parent_wake)
                .expect("consume outside"),
            ShmResponseOutcome::OutsideSupport
        );

        // NonFinite
        let seq = view
            .parent_submit(
                shm_op::LOG_DENSITY_GRAD,
                0,
                0,
                &[f64::NAN, 0.0, 0.0, 0.0],
                &mut parent_wake,
            )
            .expect("submit nan");
        assert_eq!(
            view.parent_wait_and_consume(seq, Some(&mut grad), 2, &mut parent_wake)
                .expect("consume nan"),
            ShmResponseOutcome::NonFinite {
                detail: "input was NaN".to_owned()
            }
        );

        // DomainError
        let seq = view
            .parent_submit(
                shm_op::LOG_DENSITY_GRAD,
                0,
                0,
                &[2000.0, 0.0, 0.0, 0.0],
                &mut parent_wake,
            )
            .expect("submit domain");
        assert_eq!(
            view.parent_wait_and_consume(seq, Some(&mut grad), 2, &mut parent_wake)
                .expect("consume domain"),
            ShmResponseOutcome::DomainError {
                message: "domain exceeded".to_owned()
            }
        );

        // Clean shutdown
        let seq = view
            .parent_submit(shm_op::SHUTDOWN, 0, 0, &[], &mut parent_wake)
            .expect("submit shutdown");
        let _ = view
            .parent_wait_and_consume(seq, None, 2, &mut parent_wake)
            .expect("consume shutdown");
        view.mark_closed();
        p2w.close();
        worker_handle.join().expect("worker join");
    }

    #[test]
    fn miri_spsc_worker_crash_eof_terminates_cleanly() {
        let dims = ShmSlotDims {
            unc_dim: 2,
            constrained_dim: 2,
        };
        let backing = HeapShmBacking::new(4, 4, dims);
        let p2w = WakeChannel::new();
        let w2p = WakeChannel::new();

        let worker_backing = Arc::clone(&backing);
        let worker_view = worker_backing.view();
        let mut worker_wake = PairWake {
            tx: Arc::clone(&w2p),
            rx: Arc::clone(&p2w),
        };
        let worker_tx_close = Arc::clone(&w2p);

        let worker_handle = thread::spawn(move || {
            let _keep_backing_alive = worker_backing;
            let req = worker_view
                .worker_acquire_request(2, &mut worker_wake)
                .expect("acquire");
            assert!(req.is_some());
            // Simulate abrupt crash mid-request: close wake pipe without publishing RESP_READY!
            worker_tx_close.close();
        });

        let view = backing.view();
        let mut parent_wake = PairWake {
            tx: Arc::clone(&p2w),
            rx: Arc::clone(&w2p),
        };
        let seq = view
            .parent_submit(shm_op::LOG_DENSITY, 0, 0, &[1.0, 2.0], &mut parent_wake)
            .expect("submit");
        let res = view.parent_wait_and_consume(seq, None, 2, &mut parent_wake);
        assert!(matches!(res, Err(WorkerError::UnexpectedEof)));
        assert_eq!(view.state(), slot_state::CLOSED);

        p2w.close();
        worker_handle.join().expect("worker join");
    }

    #[test]
    fn miri_corrupted_header_magic_version_dims_and_initial_state_rejected() {
        let dims = ShmSlotDims {
            unc_dim: 4,
            constrained_dim: 6,
        };
        // 1. Dimension mismatch on attach.
        let backing = HeapShmBacking::new(8, 8, dims);
        let wrong_dims = ShmSlotDims {
            unc_dim: 5,
            constrained_dim: 6,
        };
        // SAFETY: `backing.ptr` is initialized and valid for `slot_layout.total_bytes`.
        let err = unsafe { ShmSlotView::attach(backing.ptr, backing.slot_layout, wrong_dims) };
        assert!(matches!(err, Err(WorkerError::RemoteError(_))));

        // 2. Bad magic on attach.
        let b_magic = HeapShmBacking::new(8, 8, dims);
        // SAFETY: Single-threaded exclusive access during test setup before attach.
        unsafe { (*b_magic.header_raw()).magic = 0xDEAD_BEEF };
        // SAFETY: `b_magic.ptr` is valid for `slot_layout.total_bytes`.
        let err = unsafe { ShmSlotView::attach(b_magic.ptr, b_magic.slot_layout, dims) };
        assert!(matches!(err, Err(WorkerError::RemoteError(_))));

        // 3. Bad protocol version on attach.
        let b_ver = HeapShmBacking::new(8, 8, dims);
        // SAFETY: Single-threaded exclusive access during test setup before attach.
        unsafe { (*b_ver.header_raw()).version = SHM_VERSION + 1 };
        // SAFETY: `b_ver.ptr` is valid for `slot_layout.total_bytes`.
        let err = unsafe { ShmSlotView::attach(b_ver.ptr, b_ver.slot_layout, dims) };
        assert!(matches!(err, Err(WorkerError::RemoteError(_))));

        // 4. Non-IDLE initial state rejected on attach.
        let b_state = HeapShmBacking::new(8, 8, dims);
        // SAFETY: Single-threaded atomic write before attach.
        unsafe {
            (*b_state.header_raw())
                .state
                .store(slot_state::REQ_READY, Ordering::SeqCst);
        };
        // SAFETY: `b_state.ptr` is valid for `slot_layout.total_bytes`.
        let err = unsafe { ShmSlotView::attach(b_state.ptr, b_state.slot_layout, dims) };
        assert!(matches!(err, Err(WorkerError::RemoteError(_))));
    }

    #[test]
    fn miri_corrupted_state_and_seq_mismatch_rejected_without_hanging() {
        let dims = ShmSlotDims {
            unc_dim: 2,
            constrained_dim: 2,
        };
        let p2w = WakeChannel::new();
        let w2p = WakeChannel::new();
        let mut wake = PairWake {
            tx: Arc::clone(&p2w),
            rx: Arc::clone(&w2p),
        };

        // 1. Corrupted raw state (99) while parent waits -> immediate RemoteError + CLOSED.
        let b1 = HeapShmBacking::new(4, 4, dims);
        let v1 = b1.view();
        let seq = v1
            .parent_submit(shm_op::LOG_DENSITY, 0, 0, &[1.0, 2.0], &mut wake)
            .expect("submit");
        v1.header().state.store(99, Ordering::SeqCst);
        let res = v1.parent_wait_and_consume(seq, None, 4, &mut wake);
        assert!(matches!(res, Err(WorkerError::RemoteError(_))));
        assert_eq!(v1.state(), slot_state::CLOSED);

        // 2. Stale / mismatched `resp_seq` in RESP_READY -> immediate RemoteError + CLOSED.
        let b2 = HeapShmBacking::new(4, 4, dims);
        let v2 = b2.view();
        let seq2 = v2
            .parent_submit(shm_op::LOG_DENSITY, 0, 0, &[1.0, 2.0], &mut wake)
            .expect("submit 2");
        // Corrupt resp_seq to stale epoch 0 while marking RESP_READY.
        v2.header().resp_seq.store(0, Ordering::Relaxed);
        v2.header()
            .state
            .store(slot_state::RESP_READY, Ordering::SeqCst);
        let res2 = v2.parent_wait_and_consume(seq2, None, 4, &mut wake);
        assert!(matches!(res2, Err(WorkerError::RemoteError(_))));
        assert_eq!(v2.state(), slot_state::CLOSED);

        // 3. Worker observing corrupted state (7) -> immediate RemoteError + CLOSED.
        let b3 = HeapShmBacking::new(4, 4, dims);
        let v3 = b3.view();
        v3.header().state.store(7, Ordering::SeqCst);
        let res3 = v3.worker_acquire_request(4, &mut wake);
        assert!(matches!(res3, Err(WorkerError::RemoteError(_))));
        assert_eq!(v3.state(), slot_state::CLOSED);

        // 4. Worker observing non-monotonic req_seq (skipping epoch) -> RemoteError + CLOSED.
        let b4 = HeapShmBacking::new(4, 4, dims);
        let v4 = b4.view();
        v4.header().req_seq.store(5, Ordering::Relaxed);
        v4.header()
            .state
            .store(slot_state::REQ_READY, Ordering::SeqCst);
        let res4 = v4.worker_acquire_request(4, &mut wake);
        assert!(matches!(res4, Err(WorkerError::RemoteError(_))));
        assert_eq!(v4.state(), slot_state::CLOSED);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn miri_concurrent_multi_request_stress_alternating_spin_and_forced_park() {
        let dims = ShmSlotDims {
            unc_dim: 6,
            constrained_dim: 6,
        };
        let backing = HeapShmBacking::new(8, 8, dims);
        let p2w = WakeChannel::new();
        let w2p = WakeChannel::new();

        let worker_backing = Arc::clone(&backing);
        let mut worker_view = worker_backing.view();
        let mut worker_wake = PairWake {
            tx: Arc::clone(&w2p),
            rx: Arc::clone(&p2w),
        };
        let worker_tx_close = Arc::clone(&w2p);

        let worker = thread::spawn(move || {
            let _keep_backing_alive = worker_backing;
            let mut count = 0_u32;
            loop {
                // Alternate 0-spin (guaranteed park/wake) and 8-spin (spin path).
                let spin = if count.is_multiple_of(2) { 0 } else { 8 };
                let Some(req) = worker_view
                    .worker_acquire_request(spin, &mut worker_wake)
                    .expect("acquire")
                else {
                    break;
                };
                if req.op == shm_op::SHUTDOWN {
                    worker_view
                        .worker_publish_response(
                            req.seq,
                            ShmPublishPayload {
                                status: shm_status::FINITE,
                                lp: 0.0,
                                output_len: 0,
                                err_msg: None,
                            },
                            true,
                            &mut worker_wake,
                        )
                        .expect("publish shutdown");
                    break;
                }
                let lp = {
                    // SAFETY: Exclusive worker ownership in `PROCESSING`.
                    let (inp, out) =
                        unsafe { worker_view.worker_payload_slices(req.input_len, req.input_len) };
                    let mut acc = 0.0_f64;
                    for (i, &x) in inp.iter().enumerate() {
                        acc += x * x;
                        out[i] = 2.0 * x;
                    }
                    -0.5 * acc
                };
                worker_view
                    .worker_publish_response(
                        req.seq,
                        ShmPublishPayload {
                            status: shm_status::FINITE,
                            lp,
                            output_len: req.input_len,
                            err_msg: None,
                        },
                        true,
                        &mut worker_wake,
                    )
                    .expect("publish");
                count += 1;
            }
            worker_tx_close.close();
        });

        let view = backing.view();
        let mut parent_wake = PairWake {
            tx: Arc::clone(&p2w),
            rx: Arc::clone(&w2p),
        };
        let mut out = [0.0_f64; 6];
        for step in 0..48_u32 {
            let len = usize::try_from((step % 6) + 1).expect("len");
            let mut inp = [0.0_f64; 6];
            for (i, slot) in inp.iter_mut().enumerate().take(len) {
                *slot = f64::from(step) * 0.125 - f64::from(u32::try_from(i).expect("i"));
            }
            let seq = view
                .parent_submit(
                    shm_op::LOG_DENSITY_GRAD,
                    0,
                    0,
                    &inp[..len],
                    &mut parent_wake,
                )
                .expect("submit");
            let spin = if step.is_multiple_of(3) { 0 } else { 8 };
            let res = view
                .parent_wait_and_consume(seq, Some(&mut out[..len]), spin, &mut parent_wake)
                .expect("consume");
            let expected_lp: f64 = -0.5 * inp[..len].iter().map(|v| v * v).sum::<f64>();
            match res {
                ShmResponseOutcome::Finite { lp, output_len } => {
                    assert_eq!(output_len, len);
                    assert_eq!(lp.to_bits(), expected_lp.to_bits());
                    for i in 0..len {
                        assert_eq!(out[i].to_bits(), (2.0 * inp[i]).to_bits());
                    }
                }
                other => panic!("unexpected {other:?}"),
            }
        }
        let seq = view
            .parent_submit(shm_op::SHUTDOWN, 0, 0, &[], &mut parent_wake)
            .expect("shutdown");
        let _ = view
            .parent_wait_and_consume(seq, None, 4, &mut parent_wake)
            .expect("shutdown consume");
        view.mark_closed();
        p2w.close();
        worker.join().expect("join");
    }
}

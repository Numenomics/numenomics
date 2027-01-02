"""
    Numenomics

Julia interface to the Rust `numenomics-ffi` C ABI (`libnumenomics_ffi`).

Safety contracts:
- `LogDensityProblems.jl` models default to `ExecutionAffinity::CallerThreadOnly`
  and run strictly on the registering OS thread.
- All `@cfunction` callbacks wrap user evaluation in `try/catch` trampolines so
  Julia exceptions never unwind across `extern "C"`.
- Models and callback states are rooted in a global `IdDict` root table across
  the full registration lifetime (`retain_context` / `release_context`).
- Exported draw buffers are wrapped in `NumenomicsReadOnlyArray{Float64, 3} <: AbstractArray{Float64, 3}`
  which forbids `setindex!` and calls `numenomics_buffer_view_release` in its finalizer;
  writable `unsafe_wrap(Array, ...)` over shared `*const f64` memory is NEVER used.
- Call `copy_draws(view)` (or `Array(view)`) to obtain a freshly allocated mutable `Array{Float64, 3}`.
"""
module Numenomics

using Artifacts
using JSON3
using Libdl
using LinearAlgebra
using LogDensityProblems
using Tables
import Base: summary

export NumenomicsOracleHandle,
       NumenomicsResultHandle,
       NumenomicsReadOnlyArray,
       NUMENOMICS_NORM_EXACT,
       NUMENOMICS_NORM_UNNORMALIZED,
       NUMENOMICS_NORM_UNKNOWN,
       NUMENOMICS_CASCADE_FORCE_NUTS,
       NUMENOMICS_CASCADE_DISABLE_FUNNEL,
       NUMENOMICS_CASCADE_REQUEST_EVIDENCE,
       NUMENOMICS_CASCADE_FLAG_PROGRESS,
       NUMENOMICS_CASCADE_FLAG_DELAYED_ACCEPT,
       NUMENOMICS_CASCADE_FLAG_NO_WALNUTS,
       NUMENOMICS_CASCADE_FLAG_EXACT_CONSTANTS,
       NUMENOMICS_CASCADE_FLAG_MAMS,
       NUMENOMICS_CASCADE_FLAG_MN2,
       NUMENOMICS_CASCADE_FLAG_NO_BDLR,
       NUMENOMICS_CASCADE_FLAG_WARMUP_FUNNEL,
       register_logdensity_oracle,
       run_nuts,
       run_cascade,
       run_importance,
       draws_view,
       copy_draws,
       diagnostics_dict,
       set_library_path!,
       # Native PPL API & Turing/MCMCChains interop
       UnsupportedTuringModelError,
       TuringLoweringResult,
       TabularDataResult,
       NumFitParamSummary,
       NumFit,
       prepare_tabular_data,
       check_num,
       explain_num,
       audit_num,
       sample_num,
       optimize_num,
       laplace_num,
       pathfinder_num,
       save_numfit,
       load_numfit,
       loo_num,
       loo_compare_num,
       priorsense_num,
       predict_num,
       posterior_linpred,
       posterior_epred,
       posterior_predict,
       sbc_num,
       posterior_sbc,
       import_stan,
       log_density_num,
       from_turing,
       to_chains,
       draws,
       diagnostics,
       # Pure-Rust SBI (`.numsbi/v1`) API
       NumenomicsPrismHandle,
       sbi_verify,
       sbi_fit,
       sbi_to_numsbi,
       sbi_load,
       sbi_sample,
       sbi_log_prob,
       sbi_prior_shift,
       sbi_diagnose,
       sbi_compare,
       sbi_verify_policy,
       sbi_escalate

# ============================================================================
# Library Discovery
# ============================================================================

const _LIB_PATH = Ref{String}("")
const _LIB_LOCK = ReentrantLock()
const _LIB_HANDLE = Ref{Ptr{Cvoid}}(C_NULL)
const _SYM_CACHE = Dict{Symbol, Ptr{Cvoid}}()

const _COMPILE_TIME_ARTIFACTS_TOML = Artifacts.find_artifacts_toml(@__FILE__)
if _COMPILE_TIME_ARTIFACTS_TOML !== nothing
    Base.include_dependency(_COMPILE_TIME_ARTIFACTS_TOML)
end

function _lib_filenames()::Vector{String}
    ext = Libdl.dlext
    if Sys.iswindows()
        return ["numenomics_ffi.$(ext)", "libnumenomics_ffi.$(ext)"]
    end
    return ["libnumenomics_ffi.$(ext)"]
end

function _in_workspace_checkout()::Bool
    repo_root = normpath(joinpath(@__DIR__, "..", "..", ".."))
    return isfile(joinpath(repo_root, "Cargo.toml")) &&
           isdir(joinpath(repo_root, "bindings", "numenomics-ffi"))
end

function _find_workspace_lib(attempted::Vector{String})::Union{String, Nothing}
    repo_root = normpath(joinpath(@__DIR__, "..", "..", ".."))
    for profile in ("dist", "release", "debug")
        for fname in _lib_filenames()
            candidate = joinpath(repo_root, "target", profile, fname)
            push!(attempted, "workspace build: $(candidate)")
            if isfile(candidate)
                return candidate
            end
        end
    end
    return nothing
end

function _find_artifacts_toml_path()::Union{String, Nothing}
    toml = Artifacts.find_artifacts_toml(@__FILE__)
    if toml !== nothing
        return toml
    end
    pdir = pkgdir(@__MODULE__)
    if pdir !== nothing
        return Artifacts.find_artifacts_toml(joinpath(pdir, "Project.toml"))
    end
    return nothing
end

function _find_artifact_lib(attempted::Vector{String})::Union{String, Nothing}
    artifacts_toml = _find_artifacts_toml_path()
    if artifacts_toml === nothing
        push!(attempted, "Artifacts.toml (not found)")
        return nothing
    end
    pkg_uuid = Base.PkgId(@__MODULE__).uuid
    art_hash = Artifacts.artifact_hash("numenomics_ffi", artifacts_toml; pkg_uuid = pkg_uuid)
    if art_hash === nothing
        push!(attempted, "Artifacts.toml at $(artifacts_toml) (no platform entry for `numenomics_ffi`)")
        return nothing
    end
    if !Artifacts.artifact_exists(art_hash)
        push!(
            attempted,
            "Artifacts.toml at $(artifacts_toml) (artifact $(art_hash) not installed; run `Pkg.instantiate()`)",
        )
        return nothing
    end
    art_dir = Artifacts.artifact_path(art_hash)
    for fname in _lib_filenames()
        for candidate in (joinpath(art_dir, fname), joinpath(art_dir, "lib", fname))
            push!(attempted, "artifact `numenomics_ffi`: $(candidate)")
            if isfile(candidate)
                return candidate
            end
        end
    end
    return nothing
end

"""
    libnumenomics() -> String

Resolve the `libnumenomics_ffi` shared library path (thread-safely under `_LIB_LOCK`)
using the following precedence:
1. Explicit path set via [`set_library_path!`](@ref).
2. Explicit dev override `ENV["NUMENOMICS_FFI_LIB"]` (throws an error if set to a missing file).
3. Local Cargo workspace build (`target/dist`, `target/release`, `target/debug`) when running
   inside a Numenomics source checkout.
4. Prebuilt `Pkg.Artifacts` binary (`numenomics_ffi` in `Artifacts.toml`).
5. System dynamic linker search (`Libdl.find_library`).

Throws an `ErrorException` listing all attempted locations if no library can be located.
"""
function libnumenomics()::String
    return lock(_LIB_LOCK) do
        if !isempty(_LIB_PATH[])
            return _LIB_PATH[]
        end
        env_path = get(ENV, "NUMENOMICS_FFI_LIB", "")
        if !isempty(env_path)
            if isfile(env_path)
                _LIB_PATH[] = env_path
                return env_path
            end
            error(
                "ENV[\"NUMENOMICS_FFI_LIB\"] is set to $(repr(env_path)), but that file does not exist. " *
                "Unset NUMENOMICS_FFI_LIB or point it to a built libnumenomics_ffi shared library.",
            )
        end
        attempted = String[
            "set_library_path! (not set)",
            "ENV[\"NUMENOMICS_FFI_LIB\"] (not set)",
        ]
        if _in_workspace_checkout()
            ws_lib = _find_workspace_lib(attempted)
            if ws_lib !== nothing
                _LIB_PATH[] = ws_lib
                return ws_lib
            end
        else
            push!(attempted, "workspace build (skipped; not inside a Numenomics source checkout)")
        end
        art_lib = _find_artifact_lib(attempted)
        if art_lib !== nothing
            _LIB_PATH[] = art_lib
            return art_lib
        end
        sys_names = vcat(_lib_filenames(), [Sys.iswindows() ? "numenomics_ffi" : "libnumenomics_ffi"])
        sys_lib = Libdl.find_library(sys_names)
        if !isempty(sys_lib)
            _LIB_PATH[] = sys_lib
            return sys_lib
        end
        push!(attempted, "system dynamic linker (`Libdl.find_library` for $(join(sys_names, ", ")))")
        error(
            "Could not locate `libnumenomics_ffi` shared library. Attempted locations:\n  - " *
            join(attempted, "\n  - ") *
            "\nBuild locally with `cargo build --release -p numenomics-ffi`, set ENV[\"NUMENOMICS_FFI_LIB\"], " *
            "or install via `Pkg.instantiate()` when `Artifacts.toml` is present.",
        )
    end
end

function _lib_handle()::Ptr{Cvoid}
    return lock(_LIB_LOCK) do
        if _LIB_HANDLE[] == C_NULL
            _LIB_HANDLE[] = Libdl.dlopen(libnumenomics())
        end
        return _LIB_HANDLE[]
    end
end

function _dlsym(sym::Symbol)::Ptr{Cvoid}
    return lock(_LIB_LOCK) do
        ptr = get(_SYM_CACHE, sym, C_NULL)
        if ptr == C_NULL
            ptr = Libdl.dlsym(_lib_handle(), sym)
            _SYM_CACHE[sym] = ptr
        end
        return ptr
    end
end

function _try_dlsym(sym::Symbol)::Ptr{Cvoid}
    return lock(_LIB_LOCK) do
        ptr = get(_SYM_CACHE, sym, C_NULL)
        if ptr == C_NULL
            found = Libdl.dlsym(_lib_handle(), sym; throw_error = false)
            if found !== nothing && found != C_NULL
                ptr = found
                _SYM_CACHE[sym] = ptr
            end
        end
        return ptr
    end
end

"""
    set_library_path!(path::AbstractString)

Override the shared library path used for `libnumenomics_ffi`.
"""
function set_library_path!(path::AbstractString)
    lock(_LIB_LOCK) do
        _LIB_PATH[] = String(path)
        _LIB_HANDLE[] = C_NULL
        empty!(_SYM_CACHE)
    end
    return _LIB_PATH[]
end

# ============================================================================
# C ABI Constants & Structs (exact match to include/numenomics.h)
# ============================================================================

const NUMENOMICS_ABI_VERSION = UInt32(1)

const NUMENOMICS_OK                    = Cint(0)
const NUMENOMICS_ERR_NULL_POINTER      = Cint(-1)
const NUMENOMICS_ERR_MALFORMED_VTABLE  = Cint(-2)
const NUMENOMICS_ERR_RETAIN_FAILED     = Cint(-3)
const NUMENOMICS_ERR_WRONG_THREAD      = Cint(-4)
const NUMENOMICS_ERR_PLAN_VALIDATION   = Cint(-5)
const NUMENOMICS_ERR_ORACLE_EVAL       = Cint(-6)
const NUMENOMICS_ERR_RESULT_KIND       = Cint(-7)
const NUMENOMICS_ERR_PANIC             = Cint(-8)
const NUMENOMICS_ERR_INVALID_ARG       = Cint(-9)

const NUMENOMICS_AFFINITY_CALLER_THREAD_ONLY    = UInt32(0)
const NUMENOMICS_AFFINITY_ANY_THREAD_SERIALIZED = UInt32(1)
const NUMENOMICS_AFFINITY_CONCURRENT_WORKERS    = UInt32(2)

const NUMENOMICS_CAP_LOG_DENSITY = UInt64(1) << 0
const NUMENOMICS_CAP_CONSTRAIN   = UInt64(1) << 1
const NUMENOMICS_CAP_GRAD        = UInt64(1) << 2
const NUMENOMICS_CAP_HVP         = UInt64(1) << 3
const NUMENOMICS_CAP_HESSIAN     = UInt64(1) << 4

const NUMENOMICS_NORM_EXACT        = UInt32(0)
const NUMENOMICS_NORM_UNNORMALIZED = UInt32(1)
const NUMENOMICS_NORM_UNKNOWN      = UInt32(2)

const NUMENOMICS_MEASURE_LEBESGUE      = UInt32(0)
const NUMENOMICS_MEASURE_COUNTING      = UInt32(1)
const NUMENOMICS_MEASURE_PRODUCT_MIXED = UInt32(2)

const NUMENOMICS_EVAL_OK              = Cint(0)
const NUMENOMICS_EVAL_OUTSIDE_SUPPORT = Cint(1)
const NUMENOMICS_EVAL_DOMAIN_ERROR    = Cint(-1)
const NUMENOMICS_EVAL_HOST_EXCEPTION  = Cint(-2)
const NUMENOMICS_EVAL_INTERRUPTED     = Cint(-3)

const NUMENOMICS_CASCADE_FORCE_NUTS          = UInt32(1) << 0
const NUMENOMICS_CASCADE_DISABLE_FUNNEL      = UInt32(1) << 1
const NUMENOMICS_CASCADE_REQUEST_EVIDENCE    = UInt32(1) << 2
const NUMENOMICS_CASCADE_FLAG_PROGRESS       = UInt32(1) << 4
const NUMENOMICS_CASCADE_FLAG_DELAYED_ACCEPT = UInt32(1) << 5
const NUMENOMICS_CASCADE_FLAG_NO_WALNUTS     = UInt32(1) << 6
const NUMENOMICS_CASCADE_FLAG_EXACT_CONSTANTS = UInt32(1) << 7
const NUMENOMICS_CASCADE_FLAG_MAMS           = UInt32(1) << 8
const NUMENOMICS_CASCADE_FLAG_MN2            = UInt32(1) << 9
const NUMENOMICS_CASCADE_FLAG_NO_BDLR        = UInt32(1) << 10
const NUMENOMICS_CASCADE_FLAG_WARMUP_FUNNEL  = UInt32(1) << 11

struct NumenomicsOracleVTable
    struct_size::Csize_t
    abi_version::UInt32
    affinity::UInt32
    capabilities::UInt64
    dim::Csize_t
    normalization::UInt32
    reference_measure::UInt32
    context::Ptr{Cvoid}
    retain_context::Ptr{Cvoid}
    release_context::Ptr{Cvoid}
    log_density::Ptr{Cvoid}
    log_density_grad::Ptr{Cvoid}
    log_density_hvp::Ptr{Cvoid}
    log_density_hessian::Ptr{Cvoid}
end

struct NumenomicsBufferView
    ptr::Ptr{Float64}
    shape::NTuple{3, Csize_t}
    strides::NTuple{3, Csize_t}
    owner::Ptr{Cvoid}
    release::Ptr{Cvoid}
end

# ============================================================================
# Error Handling
# ============================================================================

function _consume_error(err_ptr::Ptr{Cvoid})::String
    if err_ptr == C_NULL
        return "unknown numenomics error"
    end
    msg_ptr = ccall(_dlsym(:numenomics_error_message), Cstring, (Ptr{Cvoid},), err_ptr)
    msg = msg_ptr == C_NULL ? "unknown numenomics error" : unsafe_string(msg_ptr)
    ccall(_dlsym(:numenomics_error_free), Cvoid, (Ptr{Cvoid},), err_ptr)
    return msg
end

function _check_status(status::Cint, err_ref::Ref{Ptr{Cvoid}})
    if status != NUMENOMICS_OK
        msg = _consume_error(err_ref[])
        error("Numenomics FFI error (code=$(Int(status))): $(msg)")
    end
    return nothing
end

# ============================================================================
# Read-Only Zero-Copy Array View (NEVER writable unsafe_wrap!)
# ============================================================================

"""
    NumenomicsReadOnlyArray <: AbstractArray{Float64, 3}

Immutable, independently ref-counted zero-copy strided view over Rust
`[n_draws, n_chains, n_params]` draw storage (column-major for `ChainDraws`,
row-major `[n_params, n_params, 1]` for `WeightedParticles`).

- Forbids `setindex!` (throws `ErrorException`).
- Safely outlives `NumenomicsResultHandle` because it owns its own Rust `Arc<[f64]>` clone.
- Releases the backing Rust `Arc` deterministically in its GC finalizer (or via `close(view)`).
"""
mutable struct NumenomicsReadOnlyArray <: AbstractArray{Float64, 3}
    view::Ref{NumenomicsBufferView}
    ptr::Ptr{Float64}
    dims::NTuple{3, Int}
    strides_elems::NTuple{3, Int}
    lock::ReentrantLock
    closed::Bool

    function NumenomicsReadOnlyArray(raw::NumenomicsBufferView)
        dims = (Int(raw.shape[1]), Int(raw.shape[2]), Int(raw.shape[3]))
        st = (Int(raw.strides[1]), Int(raw.strides[2]), Int(raw.strides[3]))
        arr = new(Ref(raw), raw.ptr, dims, st, ReentrantLock(), false)
        finalizer(_finalize_readonly_array!, arr)
        return arr
    end
end

function _finalize_readonly_array!(arr::NumenomicsReadOnlyArray)
    lock(arr.lock) do
        if !arr.closed
            arr.closed = true
            arr.ptr = C_NULL
            GC.@preserve arr begin
                ccall(_dlsym(:numenomics_buffer_view_release), Cvoid, (Ref{NumenomicsBufferView},), arr.view)
            end
        end
    end
    return nothing
end

Base.close(arr::NumenomicsReadOnlyArray) = _finalize_readonly_array!(arr)
Base.size(arr::NumenomicsReadOnlyArray) = arr.dims
Base.IndexStyle(::Type{NumenomicsReadOnlyArray}) = IndexCartesian()

@inline function Base.getindex(arr::NumenomicsReadOnlyArray, i::Int, j::Int, k::Int)::Float64
    @boundscheck checkbounds(arr, i, j, k)
    arr.closed && error("NumenomicsReadOnlyArray has already been released")
    offset = (i - 1) * arr.strides_elems[1] +
             (j - 1) * arr.strides_elems[2] +
             (k - 1) * arr.strides_elems[3]
    GC.@preserve arr begin
        return unsafe_load(arr.ptr, offset + 1)
    end
end

function Base.setindex!(::NumenomicsReadOnlyArray, _, _...)
    error("NumenomicsReadOnlyArray is strictly read-only; call copy_draws(view) for a mutable Array{Float64, 3}")
end

"""
    copy_draws(view::NumenomicsReadOnlyArray) -> Array{Float64, 3}

Allocate a fresh mutable Julia `Array{Float64, 3}` containing a copy of `view`.
"""
function copy_draws(view::NumenomicsReadOnlyArray)::Array{Float64, 3}
    return lock(view.lock) do
        view.closed && error("NumenomicsReadOnlyArray has already been released")
        out = Array{Float64, 3}(undef, view.dims)
        GC.@preserve view out begin
            total = prod(view.dims)
            if total > 0 && view.strides_elems == (1, view.dims[1], view.dims[1] * view.dims[2])
                unsafe_copyto!(pointer(out), view.view[].ptr, total)
            else
                ptr = view.view[].ptr
                st1, st2, st3 = view.strides_elems
                @inbounds for k in 1:view.dims[3], j in 1:view.dims[2], i in 1:view.dims[1]
                    offset = (i - 1) * st1 + (j - 1) * st2 + (k - 1) * st3
                    out[i, j, k] = unsafe_load(ptr, offset + 1)
                end
            end
        end
        return out
    end
end

# ============================================================================
# GC Root Table & LogDensityProblems.jl Trampolines
# ============================================================================

mutable struct _RootedModelBox
    model::Any
    dim::Int
    theta_buf::Vector{Float64}
    refcount::Int
end

const _ROOT_LOCK = ReentrantLock()
const _ROOT_TABLE = IdDict{_RootedModelBox, Nothing}()

function _write_err_buf(msg::AbstractString, err_buf::Ptr{UInt8}, err_buf_len::Csize_t, err_written::Ptr{Csize_t})
    if err_buf == C_NULL || err_buf_len == 0
        if err_written != C_NULL
            unsafe_store!(err_written, Csize_t(0))
        end
        return
    end
    bytes = codeunits(String(msg))
    n = min(length(bytes), Int(err_buf_len))
    for i in 1:n
        unsafe_store!(err_buf, bytes[i], i)
    end
    if err_written != C_NULL
        unsafe_store!(err_written, Csize_t(n))
    end
    return
end

function _cb_retain(ctx::Ptr{Cvoid})::Cint
    try
        box = unsafe_pointer_to_objref(ctx)::_RootedModelBox
        lock(_ROOT_LOCK) do
            box.refcount += 1
            _ROOT_TABLE[box] = nothing
        end
        return Cint(0)
    catch
        return Cint(-1)
    end
end

function _cb_release(ctx::Ptr{Cvoid})::Cvoid
    try
        box = unsafe_pointer_to_objref(ctx)::_RootedModelBox
        lock(_ROOT_LOCK) do
            box.refcount -= 1
            if box.refcount <= 0
                delete!(_ROOT_TABLE, box)
            end
        end
    catch
        # Never throw across extern "C"
    end
    return nothing
end

function _cb_log_density(
    ctx::Ptr{Cvoid},
    theta_ptr::Ptr{Float64},
    dim::Csize_t,
    out_lp::Ptr{Float64},
    err_buf::Ptr{UInt8},
    err_buf_len::Csize_t,
    err_written::Ptr{Csize_t},
)::Cint
    try
        box = unsafe_pointer_to_objref(ctx)::_RootedModelBox
        d = Int(dim)
        θ = box.theta_buf
        @inbounds for i in 1:d
            θ[i] = unsafe_load(theta_ptr, i)
        end
        lp = Float64(LogDensityProblems.logdensity(box.model, θ))
        if lp == -Inf
            unsafe_store!(out_lp, -Inf)
            unsafe_store!(err_written, Csize_t(0))
            return NUMENOMICS_EVAL_OUTSIDE_SUPPORT
        end
        unsafe_store!(out_lp, lp)
        unsafe_store!(err_written, Csize_t(0))
        return NUMENOMICS_EVAL_OK
    catch e
        _write_err_buf(sprint(showerror, e), err_buf, err_buf_len, err_written)
        return e isa InterruptException ? NUMENOMICS_EVAL_INTERRUPTED : NUMENOMICS_EVAL_HOST_EXCEPTION
    end
end

function _cb_log_density_grad(
    ctx::Ptr{Cvoid},
    theta_ptr::Ptr{Float64},
    dim::Csize_t,
    out_lp::Ptr{Float64},
    out_grad::Ptr{Float64},
    err_buf::Ptr{UInt8},
    err_buf_len::Csize_t,
    err_written::Ptr{Csize_t},
)::Cint
    try
        box = unsafe_pointer_to_objref(ctx)::_RootedModelBox
        d = Int(dim)
        θ = box.theta_buf
        @inbounds for i in 1:d
            θ[i] = unsafe_load(theta_ptr, i)
        end
        lp_raw, g = LogDensityProblems.logdensity_and_gradient(box.model, θ)
        lp = Float64(lp_raw)
        if lp == -Inf
            unsafe_store!(out_lp, -Inf)
            unsafe_store!(err_written, Csize_t(0))
            return NUMENOMICS_EVAL_OUTSIDE_SUPPORT
        end
        if length(g) != d
            _write_err_buf(
                "LogDensityProblems.logdensity_and_gradient returned gradient of length $(length(g)), expected $(d)",
                err_buf,
                err_buf_len,
                err_written,
            )
            return NUMENOMICS_EVAL_HOST_EXCEPTION
        end
        unsafe_store!(out_lp, lp)
        @inbounds for i in 1:d
            unsafe_store!(out_grad, Float64(g[i]), i)
        end
        unsafe_store!(err_written, Csize_t(0))
        return NUMENOMICS_EVAL_OK
    catch e
        _write_err_buf(sprint(showerror, e), err_buf, err_buf_len, err_written)
        return e isa InterruptException ? NUMENOMICS_EVAL_INTERRUPTED : NUMENOMICS_EVAL_HOST_EXCEPTION
    end
end

# ============================================================================
# Safe Handle Wrappers
# ============================================================================

"""
    NumenomicsOracleHandle

Owned handle to a registered `NumenomicsOracle*`. Must be evaluated and freed on
the registering OS thread when `CallerThreadOnly`.
"""
mutable struct NumenomicsOracleHandle
    ptr::Ptr{Cvoid}
    box::_RootedModelBox
    closed::Bool

    function NumenomicsOracleHandle(ptr::Ptr{Cvoid}, box::_RootedModelBox)
        h = new(ptr, box, false)
        finalizer(close, h)
        return h
    end
end

function Base.close(h::NumenomicsOracleHandle)
    if !h.closed && h.ptr != C_NULL
        err_ref = Ref{Ptr{Cvoid}}(C_NULL)
        status = GC.@preserve h begin
            ccall(
                _dlsym(:numenomics_oracle_free),
                Cint,
                (Ptr{Cvoid}, Ref{Ptr{Cvoid}}),
                h.ptr,
                err_ref,
            )
        end
        if status == NUMENOMICS_ERR_WRONG_THREAD
            # Do NOT zero or close the live handle on wrong-thread rejection;
            # keep `h.ptr` intact so the registering owner OS thread can still free it.
            if err_ref[] != C_NULL
                _consume_error(err_ref[])
            end
            return nothing
        end
        h.closed = true
        h.ptr = C_NULL
        if status != NUMENOMICS_OK && err_ref[] != C_NULL
            _consume_error(err_ref[])
        end
    end
    return nothing
end

"""
    NumenomicsResultHandle

Owned handle to a `NumenomicsResult*`. Exported `NumenomicsReadOnlyArray` views
remain valid after `close(res)` or GC finalization of `res`.
"""
mutable struct NumenomicsResultHandle
    ptr::Ptr{Cvoid}
    closed::Bool

    function NumenomicsResultHandle(ptr::Ptr{Cvoid})
        r = new(ptr, false)
        finalizer(close, r)
        return r
    end
end

function Base.close(r::NumenomicsResultHandle)
    if !r.closed && r.ptr != C_NULL
        r.closed = true
        GC.@preserve r begin
            ccall(_dlsym(:numenomics_result_free), Cvoid, (Ptr{Cvoid},), r.ptr)
        end
        r.ptr = C_NULL
    end
    return nothing
end

"""
    register_logdensity_oracle(model; normalization = NUMENOMICS_NORM_UNKNOWN) -> NumenomicsOracleHandle

Register a `LogDensityProblems.jl`-compatible `model` as a `CallerThreadOnly`
Numenomics Oracle with `try/catch` `@cfunction` trampolines and GC rooting.
"""
function register_logdensity_oracle(
    model;
    normalization::UInt32 = NUMENOMICS_NORM_UNKNOWN,
)::NumenomicsOracleHandle
    dim = Int(LogDensityProblems.dimension(model))
    dim >= 1 || error("model dimension must be >= 1, got $(dim)")

    cap_order = LogDensityProblems.capabilities(model)
    has_grad = cap_order !== nothing && cap_order isa LogDensityProblems.LogDensityOrder &&
               first(typeof(cap_order).parameters) >= 1

    caps = NUMENOMICS_CAP_LOG_DENSITY | (has_grad ? NUMENOMICS_CAP_GRAD : UInt64(0))

    box = _RootedModelBox(model, dim, zeros(Float64, dim), 0)
    # Root before passing pointer to C so GC cannot move/collect during registration.
    lock(_ROOT_LOCK) do
        _ROOT_TABLE[box] = nothing
    end

    c_retain = @cfunction(_cb_retain, Cint, (Ptr{Cvoid},))
    c_release = @cfunction(_cb_release, Cvoid, (Ptr{Cvoid},))
    c_log_density = @cfunction(
        _cb_log_density,
        Cint,
        (Ptr{Cvoid}, Ptr{Float64}, Csize_t, Ptr{Float64}, Ptr{UInt8}, Csize_t, Ptr{Csize_t}),
    )
    c_log_density_grad = has_grad ? @cfunction(
        _cb_log_density_grad,
        Cint,
        (Ptr{Cvoid}, Ptr{Float64}, Csize_t, Ptr{Float64}, Ptr{Float64}, Ptr{UInt8}, Csize_t, Ptr{Csize_t}),
    ) : C_NULL

    oracle_ref = Ref{Ptr{Cvoid}}(C_NULL)
    err_ref = Ref{Ptr{Cvoid}}(C_NULL)

    GC.@preserve box begin
        ctx_ptr = pointer_from_objref(box)
        vtable = Ref(NumenomicsOracleVTable(
            Csize_t(sizeof(NumenomicsOracleVTable)),
            NUMENOMICS_ABI_VERSION,
            NUMENOMICS_AFFINITY_CALLER_THREAD_ONLY,
            caps,
            Csize_t(dim),
            normalization,
            NUMENOMICS_MEASURE_LEBESGUE,
            ctx_ptr,
            c_retain,
            c_release,
            c_log_density,
            c_log_density_grad,
            C_NULL,
            C_NULL,
        ))
        status = ccall(
            _dlsym(:numenomics_oracle_register),
            Cint,
            (Ref{NumenomicsOracleVTable}, Ref{Ptr{Cvoid}}, Ref{Ptr{Cvoid}}),
            vtable,
            oracle_ref,
            err_ref,
        )
        if status != NUMENOMICS_OK
            lock(_ROOT_LOCK) do
                if box.refcount <= 0
                    delete!(_ROOT_TABLE, box)
                end
            end
            _check_status(status, err_ref)
        end
    end

    return NumenomicsOracleHandle(oracle_ref[], box)
end

"""
    run_nuts(oracle::NumenomicsOracleHandle; n_chains=4, n_warmup=200, n_draws=500, seed=0) -> NumenomicsResultHandle
"""
function run_nuts(
    oracle::NumenomicsOracleHandle;
    n_chains::Integer = 4,
    n_warmup::Integer = 200,
    n_draws::Integer = 500,
    seed::Integer = 0,
)::NumenomicsResultHandle
    oracle.closed && error("NumenomicsOracleHandle is closed")
    res_ref = Ref{Ptr{Cvoid}}(C_NULL)
    err_ref = Ref{Ptr{Cvoid}}(C_NULL)
    GC.@preserve oracle begin
        status = ccall(
            _dlsym(:numenomics_run_nuts),
            Cint,
            (Ptr{Cvoid}, Csize_t, Csize_t, Csize_t, UInt64, Ref{Ptr{Cvoid}}, Ref{Ptr{Cvoid}}),
            oracle.ptr,
            Csize_t(n_chains),
            Csize_t(n_warmup),
            Csize_t(n_draws),
            UInt64(seed),
            res_ref,
            err_ref,
        )
        _check_status(status, err_ref)
    end
    return NumenomicsResultHandle(res_ref[])
end

"""
    run_cascade(oracle::NumenomicsOracleHandle; n_chains=4, n_warmup=200, n_draws=500, max_evals=0, seed=0, mode_flags=UInt32(0), request_evidence=false) -> NamedTuple{(:result, :summary)}

Run production Cascade on a registered [`NumenomicsOracleHandle`](@ref), returning
`(result = NumenomicsResultHandle, summary = Dict{String, Any})`.

`summary` always includes `"engine"`, `"route"`, `"log_evidence"`, `"eval_count"`,
`"n_chains"`, and `"n_draws"`. On standard Cascade HMC/NUTS routes (`"route" == "Cascade"`),
it additionally includes `"kernel"`, `"n_divergent"`, `"log_z_se"`, and `"log_z_reliability"`
(`"reliable"`, `"unreliable"`, or `nothing`, enforcing the v0.9.0 MCSE < 0.3 reliability gate).
Setting `request_evidence = true` requires `oracle` to be registered with
`normalization = NUMENOMICS_NORM_EXACT`; otherwise `numenomics_run_cascade` returns a plan
validation error (`code = -5`).
On MAMS routes (`NUMENOMICS_CASCADE_FLAG_MAMS`, `"route" == "MicrocanonicalMams"`),
`"kernel"`, `"n_divergent"`, `"log_z_se"`, and `"log_z_reliability"` are omitted and
`"log_evidence"` is `nothing`.
"""
function run_cascade(
    oracle::NumenomicsOracleHandle;
    n_chains::Integer = 4,
    n_warmup::Integer = 200,
    n_draws::Integer = 500,
    max_evals::Integer = 0,
    seed::Integer = 0,
    mode_flags::Integer = UInt32(0),
    request_evidence::Bool = false,
)
    oracle.closed && error("NumenomicsOracleHandle is closed")
    flags = UInt32(mode_flags) | (request_evidence ? NUMENOMICS_CASCADE_REQUEST_EVIDENCE : UInt32(0))
    res_ref = Ref{Ptr{Cvoid}}(C_NULL)
    json_ref = Ref{Ptr{Cchar}}(C_NULL)
    err_ref = Ref{Ptr{Cvoid}}(C_NULL)
    GC.@preserve oracle begin
        status = ccall(
            _dlsym(:numenomics_run_cascade),
            Cint,
            (Ptr{Cvoid}, Csize_t, Csize_t, Csize_t, Csize_t, UInt64, UInt32, Ref{Ptr{Cvoid}}, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
            oracle.ptr,
            Csize_t(n_chains),
            Csize_t(n_warmup),
            Csize_t(n_draws),
            Csize_t(max_evals),
            UInt64(seed),
            flags,
            res_ref,
            json_ref,
            err_ref,
        )
        _check_status(status, err_ref)
    end
    res_handle = NumenomicsResultHandle(res_ref[])
    summary = if json_ref[] != C_NULL
        try
            _json_to_plain(JSON3.read(unsafe_string(json_ref[])))
        finally
            ccall(_dlsym(:numenomics_string_free), Cvoid, (Ptr{Cchar},), json_ref[])
        end
    else
        Dict{String, Any}()
    end
    return (result = res_handle, summary = summary)
end

"""
    run_importance(oracle::NumenomicsOracleHandle; n_particles=1000, seed=0) -> NumenomicsResultHandle
"""
function run_importance(
    oracle::NumenomicsOracleHandle;
    n_particles::Integer = 1000,
    seed::Integer = 0,
)::NumenomicsResultHandle
    oracle.closed && error("NumenomicsOracleHandle is closed")
    res_ref = Ref{Ptr{Cvoid}}(C_NULL)
    err_ref = Ref{Ptr{Cvoid}}(C_NULL)
    GC.@preserve oracle begin
        status = ccall(
            _dlsym(:numenomics_run_importance),
            Cint,
            (Ptr{Cvoid}, Csize_t, UInt64, Ref{Ptr{Cvoid}}, Ref{Ptr{Cvoid}}),
            oracle.ptr,
            Csize_t(n_particles),
            UInt64(seed),
            res_ref,
            err_ref,
        )
        _check_status(status, err_ref)
    end
    return NumenomicsResultHandle(res_ref[])
end

"""
    draws_view(res::NumenomicsResultHandle) -> NumenomicsReadOnlyArray

Export an immutable zero-copy `[n_draws, n_chains, n_params]` view backed by an
independent Rust `Arc<[f64]>` clone.
"""
function draws_view(res::NumenomicsResultHandle)::NumenomicsReadOnlyArray
    res.closed && error("NumenomicsResultHandle is closed")
    view_ref = Ref(NumenomicsBufferView(C_NULL, (Csize_t(0), Csize_t(0), Csize_t(0)), (Csize_t(0), Csize_t(0), Csize_t(0)), C_NULL, C_NULL))
    err_ref = Ref{Ptr{Cvoid}}(C_NULL)
    GC.@preserve res begin
        status = ccall(
            _dlsym(:numenomics_result_draws_view),
            Cint,
            (Ptr{Cvoid}, Ref{NumenomicsBufferView}, Ref{Ptr{Cvoid}}),
            res.ptr,
            view_ref,
            err_ref,
        )
        _check_status(status, err_ref)
    end
    return NumenomicsReadOnlyArray(view_ref[])
end

"""
    diagnostics_dict(res::NumenomicsResultHandle) -> Dict{String, Any}

Deserialize the paired diagnostics of `res` from JSON.
"""
function diagnostics_dict(res::NumenomicsResultHandle)::Dict{String, Any}
    res.closed && error("NumenomicsResultHandle is closed")
    json_ref = Ref{Ptr{Cchar}}(C_NULL)
    err_ref = Ref{Ptr{Cvoid}}(C_NULL)
    GC.@preserve res begin
        status = ccall(
            _dlsym(:numenomics_result_diagnostics_json),
            Cint,
            (Ptr{Cvoid}, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
            res.ptr,
            json_ref,
            err_ref,
        )
        _check_status(status, err_ref)
    end
    str = unsafe_string(json_ref[])
    ccall(_dlsym(:numenomics_string_free), Cvoid, (Ptr{Cchar},), json_ref[])
    return _json_to_plain(JSON3.read(str))
end

include("ppl.jl")
include("tabular.jl")
include("sbi.jl")

end # module Numenomics

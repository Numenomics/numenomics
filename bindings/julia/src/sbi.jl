# ============================================================================
# Pure-Rust Simulation-Based Inference (`.numsbi/v1`) Bindings via `libnumenomics_ffi`
# ============================================================================

function _require_v011_sbi_symbol(
    sym::Symbol,
    api_name::AbstractString;
    resolver::Function = _try_dlsym,
)::Ptr{Cvoid}
    ptr = resolver(sym)
    if ptr == C_NULL
        error(
            "$(api_name) requires libnumenomics_ffi >= 0.11.0 " *
            "(symbol `$(sym)` not found in loaded shared library). " *
            "Rebuild `numenomics-ffi` or set ENV[\"NUMENOMICS_FFI_LIB\"] to a >= 0.11.0 library.",
        )
    end
    return ptr
end

"""
    NumenomicsPrismHandle

Opaque handle wrapping a verified Rust `NumenomicsPrismModel` allocated by
`numenomics-ffi`. Automatically freed via `numenomics_prism_free` in its
finalizer or deterministically via `close(handle)`.
"""
mutable struct NumenomicsPrismHandle
    ptr::Ptr{Cvoid}
    d_y::Int
    d_theta::Int
    closed::Bool

    function NumenomicsPrismHandle(ptr::Ptr{Cvoid}, d_y::Int, d_theta::Int)
        handle = new(ptr, d_y, d_theta, false)
        finalizer(handle) do h
            if !h.closed && h.ptr != C_NULL
                ccall(_require_v011_sbi_symbol(:numenomics_prism_free, "close(::NumenomicsPrismHandle)"), Cvoid, (Ptr{Cvoid},), h.ptr)
                h.ptr = C_NULL
                h.closed = true
            end
        end
        return handle
    end
end

function Base.close(h::NumenomicsPrismHandle)
    if !h.closed && h.ptr != C_NULL
        ccall(_require_v011_sbi_symbol(:numenomics_prism_free, "close(::NumenomicsPrismHandle)"), Cvoid, (Ptr{Cvoid},), h.ptr)
        h.ptr = C_NULL
        h.closed = true
    end
    return nothing
end

function _opt_cstr(s::Union{Nothing, String})::Cstring
    return s === nothing ? Cstring(C_NULL) : Base.unsafe_convert(Cstring, s)
end

function _take_ffi_string(ptr::Ptr{Cchar})::String
    ptr == C_NULL && error("unexpected NULL JSON string from numenomics-ffi")
    try
        return unsafe_string(ptr)
    finally
        ccall(_dlsym(:numenomics_string_free), Cvoid, (Ptr{Cchar},), ptr)
    end
end

"""
    sbi_verify(artifact_json::AbstractString) -> Dict{String, Any}

Verify any `.numsbi/v1` JSON artifact offline against `NumsbiArtifactV1::verify_contract`,
returning the structured receipt dictionary (`"status" => "ACCEPTED" | "REJECTED"`,
provenance fields, and `"errors"`).
"""
function sbi_verify(artifact_json::AbstractString)::Dict{String, Any}
    receipt_ref = Ref{Ptr{Cchar}}(C_NULL)
    err_ref = Ref{Ptr{Cvoid}}(C_NULL)
    s = String(artifact_json)
    status = ccall(
        _require_v011_sbi_symbol(:numenomics_sbi_verify_json, "sbi_verify"),
        Cint,
        (Cstring, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
        s,
        receipt_ref,
        err_ref,
    )
    if err_ref[] != C_NULL
        ccall(_dlsym(:numenomics_error_free), Cvoid, (Ptr{Cvoid},), err_ref[])
        err_ref[] = C_NULL
    end
    if receipt_ref[] != C_NULL
        return _json_to_plain(JSON3.read(_take_ffi_string(receipt_ref[])))
    end
    error("numenomics_sbi_verify_json failed with status $(status) without receipt")
end

"""
    sbi_fit(train_y::AbstractMatrix{<:Real}, train_theta::AbstractMatrix{<:Real};
            seed::Integer=42, config::Union{Nothing, Dict}=nothing) -> NumenomicsPrismHandle

Fit a pure-Rust CPU `f64` Prism portfolio on row-indexed dense matrices `train_y (n_train, d_y)`
and `train_theta (n_train, d_theta)`.
"""
function sbi_fit(
    train_y::AbstractMatrix{<:Real},
    train_theta::AbstractMatrix{<:Real};
    seed::Integer = 42,
    config::Union{Nothing, AbstractDict} = nothing,
)::NumenomicsPrismHandle
    n_train, d_y = size(train_y)
    n_th, d_theta = size(train_theta)
    n_train == n_th || throw(ArgumentError("row mismatch: train_y has $(n_train), train_theta has $(n_th)"))
    # Convert Julia column-major (n, d) to C row-major flat buffer
    y_flat = vec(permutedims(Float64.(train_y)))
    th_flat = vec(permutedims(Float64.(train_theta)))
    cfg_str = config === nothing ? nothing : JSON3.write(config)
    model_ref = Ref{Ptr{Cvoid}}(C_NULL)
    err_ref = Ref{Ptr{Cvoid}}(C_NULL)
    GC.@preserve y_flat th_flat cfg_str begin
        cfg_ptr = _opt_cstr(cfg_str)
        status = ccall(
            _require_v011_sbi_symbol(:numenomics_prism_fit_dense, "sbi_fit"),
            Cint,
            (
                Ptr{Cdouble},
                Csize_t,
                Csize_t,
                Ptr{Cdouble},
                Csize_t,
                Ptr{Int32},
                Ptr{Cdouble},
                Ptr{Cdouble},
                Cstring,
                UInt64,
                Ref{Ptr{Cvoid}},
                Ptr{Ptr{Cchar}},
                Ref{Ptr{Cvoid}},
            ),
            y_flat,
            Csize_t(n_train),
            Csize_t(d_y),
            th_flat,
            Csize_t(d_theta),
            C_NULL,
            C_NULL,
            C_NULL,
            cfg_ptr,
            UInt64(seed),
            model_ref,
            C_NULL,
            err_ref,
        )
        _check_status(status, err_ref)
    end
    return NumenomicsPrismHandle(model_ref[], d_y, d_theta)
end

"""
    sbi_to_numsbi(model::NumenomicsPrismHandle; artifact_id=nothing, model_id=nothing, simulator_version=nothing) -> String

Export `model` as a contract-verified `.numsbi/v1` JSON string.
"""
function sbi_to_numsbi(
    model::NumenomicsPrismHandle;
    artifact_id::Union{Nothing, AbstractString} = nothing,
    model_id::Union{Nothing, AbstractString} = nothing,
    simulator_version::Union{Nothing, AbstractString} = nothing,
)::String
    model.closed && error("NumenomicsPrismHandle is closed")
    out_ref = Ref{Ptr{Cchar}}(C_NULL)
    err_ref = Ref{Ptr{Cvoid}}(C_NULL)
    a_s = artifact_id === nothing ? nothing : String(artifact_id)
    m_s = model_id === nothing ? nothing : String(model_id)
    v_s = simulator_version === nothing ? nothing : String(simulator_version)
    GC.@preserve model a_s m_s v_s begin
        a_ptr = _opt_cstr(a_s)
        m_ptr = _opt_cstr(m_s)
        v_ptr = _opt_cstr(v_s)
        status = ccall(
            _require_v011_sbi_symbol(:numenomics_prism_to_numsbi_json, "sbi_to_numsbi"),
            Cint,
            (Ptr{Cvoid}, Cstring, Cstring, Cstring, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
            model.ptr,
            a_ptr,
            m_ptr,
            v_ptr,
            out_ref,
            err_ref,
        )
        _check_status(status, err_ref)
    end
    return _take_ffi_string(out_ref[])
end

"""
    sbi_load(artifact_json::AbstractString) -> NumenomicsPrismHandle

Load and contract-verify a `.numsbi/v1` `Prism` or dense `GraphIr` artifact into a
[`NumenomicsPrismHandle`]. Fails closed on contract violations and unsupported/malformed payloads.
"""
function sbi_load(artifact_json::AbstractString)::NumenomicsPrismHandle
    s = String(artifact_json)
    model_ref = Ref{Ptr{Cvoid}}(C_NULL)
    err_ref = Ref{Ptr{Cvoid}}(C_NULL)
    status = ccall(
        _require_v011_sbi_symbol(:numenomics_prism_from_numsbi_json, "sbi_load"),
        Cint,
        (Cstring, Ref{Ptr{Cvoid}}, Ref{Ptr{Cvoid}}),
        s,
        model_ref,
        err_ref,
    )
    _check_status(status, err_ref)
    # Query exact parameter/observation dimensions from diagnose_json
    tmp = NumenomicsPrismHandle(model_ref[], 0, 0)
    diag = sbi_diagnose(tmp)
    tmp.d_theta = Int(diag["param_dim"])
    schema_s = String(diag["observation_schema"])
    m = match(r"DenseVector\((\d+)\)", schema_s)
    if m === nothing
        m = match(r"DenseVector\s*\{\s*dim:\s*(\d+)\s*\}", schema_s)
    end
    tmp.d_y = m === nothing ? 0 : parse(Int, m.captures[1])
    return tmp
end

function _check_dense_obs(model::NumenomicsPrismHandle, y_vec::Vector{Float64})
    model.d_y >= 1 || throw(
        ArgumentError(
            "dense observation query requires a DenseVector Prism schema (model d_y=$(model.d_y))",
        ),
    )
    length(y_vec) == model.d_y || throw(
        ArgumentError("obs length $(length(y_vec)) != model d_y $(model.d_y)"),
    )
end

"""
    sbi_sample(model::NumenomicsPrismHandle, obs::AbstractVector{<:Real};
               draws::Integer=1000, seed::Integer=1, return_log_q::Bool=true)

Sample `draws` posterior draws for dense observation `obs`, returning `(draws, log_qs, ood_score)`.
Set `return_log_q=false` when querying `PosteriorSampler` artifacts.
Throws `ArgumentError` if `length(obs) != model.d_y` or if the model does not use a dense schema.
"""
function sbi_sample(
    model::NumenomicsPrismHandle,
    obs::AbstractVector{<:Real};
    draws::Integer = 1000,
    seed::Integer = 1,
    return_log_q::Bool = true,
)
    model.closed && error("NumenomicsPrismHandle is closed")
    y_vec = Float64.(obs)
    _check_dense_obs(model, y_vec)
    n_draws = Int(draws)
    n_draws >= 1 || throw(ArgumentError("draws must be >= 1"))
    out_samples = Vector{Float64}(undef, n_draws * model.d_theta)
    out_lqs = return_log_q ? Vector{Float64}(undef, n_draws) : nothing
    out_ood = Vector{Float64}(undef, 1)
    err_ref = Ref{Ptr{Cvoid}}(C_NULL)
    GC.@preserve model y_vec out_samples out_lqs out_ood begin
        lq_ptr = out_lqs === nothing ? C_NULL : pointer(out_lqs)
        status = ccall(
            _require_v011_sbi_symbol(:numenomics_prism_sample_dense, "sbi_sample"),
            Cint,
            (
                Ptr{Cvoid},
                Ptr{Cdouble},
                Csize_t,
                Csize_t,
                UInt64,
                Ptr{Cdouble},
                Ptr{Cdouble},
                Ptr{Cdouble},
                Ref{Ptr{Cvoid}},
            ),
            model.ptr,
            y_vec,
            Csize_t(1),
            Csize_t(n_draws),
            UInt64(seed),
            out_samples,
            lq_ptr,
            out_ood,
            err_ref,
        )
        _check_status(status, err_ref)
    end
    draws_mat = permutedims(reshape(out_samples, model.d_theta, n_draws))
    return (draws = draws_mat, log_qs = out_lqs, ood_score = out_ood[1])
end

"""
    sbi_log_prob(model::NumenomicsPrismHandle, obs::AbstractVector{<:Real},
                 theta::AbstractMatrix{<:Real}) -> Vector{Float64}

Evaluate normalized `log q(theta | obs)` (fails closed on `PosteriorSampler` and boundary saturation).
"""
function sbi_log_prob(
    model::NumenomicsPrismHandle,
    obs::AbstractVector{<:Real},
    theta::AbstractMatrix{<:Real},
)::Vector{Float64}
    model.closed && error("NumenomicsPrismHandle is closed")
    n_pts, d_th = size(theta)
    d_th == model.d_theta || throw(ArgumentError("theta width $(d_th) != model d_theta $(model.d_theta)"))
    y_vec = Float64.(obs)
    _check_dense_obs(model, y_vec)
    th_flat = vec(permutedims(Float64.(theta)))
    out_lp = Vector{Float64}(undef, n_pts)
    err_ref = Ref{Ptr{Cvoid}}(C_NULL)
    GC.@preserve model y_vec th_flat out_lp begin
        status = ccall(
            _require_v011_sbi_symbol(:numenomics_prism_log_prob_dense, "sbi_log_prob"),
            Cint,
            (
                Ptr{Cvoid},
                Ptr{Cdouble},
                Csize_t,
                Ptr{Cdouble},
                Csize_t,
                Ptr{Cdouble},
                Ref{Ptr{Cvoid}},
            ),
            model.ptr,
            y_vec,
            Csize_t(1),
            th_flat,
            Csize_t(n_pts),
            out_lp,
            err_ref,
        )
        _check_status(status, err_ref)
    end
    return out_lp
end

"""
    sbi_prior_shift(candidates::AbstractMatrix{<:Real}, log_ratios::AbstractVector{<:Real};
                    n_out::Integer=size(candidates, 1), seed::Integer=1)

Zero-retrain HZ-PSIS prior-shift importance resampling, returning `(draws, ess, psis_k_hat)`.
"""
function sbi_prior_shift(
    candidates::AbstractMatrix{<:Real},
    log_ratios::AbstractVector{<:Real};
    n_out::Integer = size(candidates, 1),
    seed::Integer = 1,
)
    n_cands, d_th = size(candidates)
    (n_cands >= 1 && d_th >= 1) || throw(ArgumentError("candidates must be non-empty"))
    length(log_ratios) == n_cands || throw(ArgumentError("log_ratios length mismatch"))
    n_o = Int(n_out)
    n_o >= 1 || throw(ArgumentError("n_out must be >= 1"))
    c_flat = vec(permutedims(Float64.(candidates)))
    lr_vec = Float64.(log_ratios)
    out_draws = Vector{Float64}(undef, n_o * d_th)
    out_ess = Ref{Cdouble}(0.0)
    out_khat = Ref{Cdouble}(NaN)
    err_ref = Ref{Ptr{Cvoid}}(C_NULL)
    GC.@preserve c_flat lr_vec out_draws begin
        status = ccall(
            _require_v011_sbi_symbol(:numenomics_prism_prior_shift_resample, "sbi_prior_shift"),
            Cint,
            (
                Ptr{Cdouble},
                Ptr{Cdouble},
                Csize_t,
                Csize_t,
                Csize_t,
                UInt64,
                Ptr{Cdouble},
                Ref{Cdouble},
                Ref{Cdouble},
                Ref{Ptr{Cvoid}},
            ),
            c_flat,
            lr_vec,
            Csize_t(n_cands),
            Csize_t(d_th),
            Csize_t(n_o),
            UInt64(seed),
            out_draws,
            out_ess,
            out_khat,
            err_ref,
        )
        _check_status(status, err_ref)
    end
    return (
        draws = permutedims(reshape(out_draws, d_th, n_o)),
        ess = out_ess[],
        psis_k_hat = out_khat[],
    )
end

"""
    sbi_diagnose(model::NumenomicsPrismHandle; obs=nothing) -> Dict{String, Any}

Return calibration, stacking, provenance, and optional dense-observation OOD diagnostics.
"""
function sbi_diagnose(
    model::NumenomicsPrismHandle;
    obs::Union{Nothing, AbstractVector{<:Real}} = nothing,
)::Dict{String, Any}
    model.closed && error("NumenomicsPrismHandle is closed")
    y_vec = obs === nothing ? nothing : Float64.(obs)
    out_ref = Ref{Ptr{Cchar}}(C_NULL)
    err_ref = Ref{Ptr{Cvoid}}(C_NULL)
    GC.@preserve model y_vec begin
        y_ptr = y_vec === nothing ? C_NULL : pointer(y_vec)
        y_len = y_vec === nothing ? Csize_t(0) : Csize_t(length(y_vec))
        status = ccall(
            _require_v011_sbi_symbol(:numenomics_prism_diagnose_json, "sbi_diagnose"),
            Cint,
            (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
            model.ptr,
            y_ptr,
            y_len,
            out_ref,
            err_ref,
        )
        _check_status(status, err_ref)
    end
    return _json_to_plain(JSON3.read(_take_ffi_string(out_ref[])))
end

"""
    sbi_compare(request::AbstractDict) -> Dict{String, Any}

Run calibrated multi-model comparison with conformal all-OOD abstention (`bf_suppressed=true`,
`log_bayes_factors=nothing` when `OodAbstain`).

Each entry in `request["models"]` may pass `"y"` as either a vector of row vectors or an
`AbstractMatrix{<:Real}` (automatically converted to row-major rows).
"""
function sbi_compare(request::AbstractDict)::Dict{String, Any}
    normalized = Dict{String, Any}()
    for (k, v) in request
        ks = String(k)
        if ks == "models" && v isa AbstractVector
            models_norm = Vector{Any}(undef, length(v))
            for (idx, entry) in enumerate(v)
                if entry isa AbstractDict
                    ed = Dict{String, Any}(String(ek) => ev for (ek, ev) in entry)
                    if haskey(ed, "y") && ed["y"] isa AbstractMatrix
                        mat = ed["y"]
                        ed["y"] = [collect(Float64, view(mat, r, :)) for r in 1:size(mat, 1)]
                    end
                    models_norm[idx] = ed
                else
                    models_norm[idx] = entry
                end
            end
            normalized[ks] = models_norm
        else
            normalized[ks] = v
        end
    end
    req_str = JSON3.write(normalized)
    out_ref = Ref{Ptr{Cchar}}(C_NULL)
    err_ref = Ref{Ptr{Cvoid}}(C_NULL)
    status = ccall(
        _require_v011_sbi_symbol(:numenomics_sbi_compare_json, "sbi_compare"),
        Cint,
        (Cstring, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
        req_str,
        out_ref,
        err_ref,
    )
    _check_status(status, err_ref)
    return _json_to_plain(JSON3.read(_take_ffi_string(out_ref[])))
end

"""
    sbi_verify_policy(policy::Union{AbstractString, AbstractDict};
                      raise_on_reject::Bool=false) -> Dict{String, Any}

Verify an `sbi-policy/v1` (`non_fm` or `escalation`) descriptor offline via
`numenomics_sbi_verify_policy_json`, returning the structured receipt dictionary
(`"status" => "ACCEPTED" | "REJECTED"`, `"schema"`, `"kind"`, and `"errors"`).
"""
function sbi_verify_policy(
    policy::Union{AbstractString, AbstractDict};
    raise_on_reject::Bool = false,
)::Dict{String, Any}
    s = policy isa AbstractDict ? JSON3.write(policy) : String(policy)
    receipt_ref = Ref{Ptr{Cchar}}(C_NULL)
    err_ref = Ref{Ptr{Cvoid}}(C_NULL)
    status = ccall(
        _require_v011_sbi_symbol(:numenomics_sbi_verify_policy_json, "sbi_verify_policy"),
        Cint,
        (Cstring, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
        s,
        receipt_ref,
        err_ref,
    )
    if err_ref[] != C_NULL
        ccall(_dlsym(:numenomics_error_free), Cvoid, (Ptr{Cvoid},), err_ref[])
        err_ref[] = C_NULL
    end
    if receipt_ref[] == C_NULL
        error("numenomics_sbi_verify_policy_json failed with status $(status) without receipt")
    end
    rec = _json_to_plain(JSON3.read(_take_ffi_string(receipt_ref[])))
    if raise_on_reject && get(rec, "status", nothing) != "ACCEPTED"
        errs = get(rec, "errors", Any[])
        detail = join(["[$(e["code"])] $(e["message"])" for e in errs], "; ")
        error("policy failed `sbi-policy/v1` verification: $(isempty(detail) ? "policy rejected" : detail)")
    end
    return rec
end

"""
    sbi_escalate(; ood_rejected::Bool, has_explicit_likelihood::Bool,
                 psis_k_hat::Union{Nothing, Real}=nothing,
                 transport_frozen_before_sampling::Bool=true,
                 target_is_heavy_tailed::Bool=false,
                 base_is_heavy_tailed::Bool=false,
                 bridge_cross_fitted::Bool=true,
                 tsnpe_defensive_beta::Real=0.10,
                 require_exact_asymptotics::Bool=false) -> Dict{String, Any}

Compute a verified 3-tier `sbi-policy/v1` (`kind = "escalation"`) routing policy via
`numenomics_sbi_escalate_json`.
"""
function sbi_escalate(;
    ood_rejected::Bool,
    has_explicit_likelihood::Bool,
    psis_k_hat::Union{Nothing, Real} = nothing,
    transport_frozen_before_sampling::Bool = true,
    target_is_heavy_tailed::Bool = false,
    base_is_heavy_tailed::Bool = false,
    bridge_cross_fitted::Bool = true,
    tsnpe_defensive_beta::Real = 0.10,
    require_exact_asymptotics::Bool = false,
)::Dict{String, Any}
    req = Dict{String, Any}(
        "ood_rejected" => ood_rejected,
        "has_explicit_likelihood" => has_explicit_likelihood,
        "transport_frozen_before_sampling" => transport_frozen_before_sampling,
        "target_is_heavy_tailed" => target_is_heavy_tailed,
        "base_is_heavy_tailed" => base_is_heavy_tailed,
        "bridge_cross_fitted" => bridge_cross_fitted,
        "require_exact_asymptotics" => require_exact_asymptotics,
    )
    if psis_k_hat !== nothing
        psis_k_hat isa Bool && throw(ArgumentError("psis_k_hat must be a finite Real, not Bool"))
        k_val = Float64(psis_k_hat)
        isfinite(k_val) || throw(ArgumentError("psis_k_hat must be finite, got $(psis_k_hat)"))
        req["psis_k_hat"] = k_val
    end
    tsnpe_defensive_beta isa Bool && throw(ArgumentError("tsnpe_defensive_beta must be a finite Real, not Bool"))
    beta_val = Float64(tsnpe_defensive_beta)
    isfinite(beta_val) || throw(ArgumentError("tsnpe_defensive_beta must be finite, got $(tsnpe_defensive_beta)"))
    req["tsnpe_defensive_beta"] = beta_val

    req_str = JSON3.write(req)
    out_ref = Ref{Ptr{Cchar}}(C_NULL)
    err_ref = Ref{Ptr{Cvoid}}(C_NULL)
    status = ccall(
        _require_v011_sbi_symbol(:numenomics_sbi_escalate_json, "sbi_escalate"),
        Cint,
        (Cstring, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
        req_str,
        out_ref,
        err_ref,
    )
    _check_status(status, err_ref)
    return _json_to_plain(JSON3.read(_take_ffi_string(out_ref[])))
end

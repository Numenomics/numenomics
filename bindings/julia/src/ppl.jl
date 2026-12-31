# ============================================================================
# Native PPL Bindings (`.num` check / explain / audit / sample / Stan import)
# ============================================================================

"""
    UnsupportedTuringModelError <: Exception

Thrown by [`from_turing`](@ref) whenever a `Turing.jl` / `DynamicPPL.jl` model
uses a construct that cannot be lowered to `.num` with exact log-density parity.

See `bindings/julia/LOWERING_TURING.md` for the sound-or-raise lowering contract.
"""
struct UnsupportedTuringModelError <: Exception
    construct::String
    reason::String
end

UnsupportedTuringModelError(reason::AbstractString) =
    UnsupportedTuringModelError("unsupported_construct", String(reason))

function Base.showerror(io::IO, err::UnsupportedTuringModelError)
    print(io, "UnsupportedTuringModelError(", err.construct, "): ", err.reason)
end

"""
    TuringLoweringResult

Result of lowering a `Turing.@model` (`DynamicPPL.Model`) via [`from_turing`](@ref).

Fields:
- `num_source::String`: Canonical `.num` source text.
- `data::Dict{String, Any}`: Bound data dictionary ready for [`sample_num`](@ref),
  [`explain_num`](@ref), [`audit_num`](@ref), and [`log_density_num`](@ref).
- `model_name::String`: `.num` model identifier.
- `param_names::Vector{String}`: Lowered latent parameter names.
- `warnings::Vector{String}`: Non-fatal translation notes (e.g. 1-based → 0-based shifts).
- `categorical_obs::Set{String}`: Observed variable names shifted from 1-based to 0-based.
"""
struct TuringLoweringResult
    num_source::String
    data::Dict{String, Any}
    model_name::String
    param_names::Vector{String}
    warnings::Vector{String}
    categorical_obs::Set{String}
end

"""
    NumFitParamSummary

Posterior summary and convergence diagnostics for a single scalar parameter in [`NumFit`](@ref).
"""
struct NumFitParamSummary
    name::String
    mean::Float64
    sd::Float64
    q05::Float64
    q50::Float64
    q95::Float64
    rhat::Union{Float64, Nothing}
    ess_bulk::Union{Float64, Nothing}
end

"""
    NumFit

Structured posterior fit returned by [`sample_num`](@ref), parsed from a `numfit/v1` artifact.

Accessors:
- [`summary(fit)`](@ref): `Vector{NumFitParamSummary}` of per-parameter posterior summaries.
- [`draws(fit)`](@ref): 3-D `Array{Float64, 3}` of shape `(draws_per_chain, chains, n_params)`.
- [`diagnostics(fit)`](@ref): `Dict{String, Any}` of sampling and certification diagnostics.
- [`to_chains(fit)`](@ref) / `MCMCChains.Chains(fit)`: `MCMCChains.Chains` object (when `MCMCChains` is loaded).
"""
struct NumFit
    schema_version::String
    model_name::String
    model_hash::String
    num_source::String
    dim_sizes::Dict{String, Int}
    orig_dim::Int
    reduced_dim::Int
    explain_text::String
    certificates_verified::Int
    param_names::Vector{String}
    draws_matrix::Matrix{Float64}        # [n_total_draws, n_params] (chain-major rows)
    draws_array::Array{Float64, 3}       # [draws_per_chain, chains, n_params]
    summaries::Vector{NumFitParamSummary}
    divergences::Int
    chains::Int
    warmup::Int
    draws_per_chain::Int
    raw_json::String
    engine::Union{String, Nothing}
    route::Union{String, Nothing}
    n_evals::Union{Int, Nothing}
    warmup_evals::Union{Int, Nothing}
    pareto_k::Union{Float64, Nothing}
    elbo::Union{Float64, Nothing}
    log_det_cov::Union{Float64, Nothing}
    laplace_log_z::Union{Float64, Nothing}
    log_density_mode::Union{Float64, Nothing}
    grad_norm::Union{Float64, Nothing}
    converged::Union{Bool, Nothing}
    hessian_method::Union{String, Nothing}
    hessian_regularized::Union{Bool, Nothing}
    group_encodings::Dict{String, Vector{String}}
    dim_encodings::Dict{String, Vector{String}}
end

function Base.show(io::IO, fit::NumFit)
    print(
        io,
        "NumFit(model=",
        repr(fit.model_name),
        ", chains=",
        fit.chains,
        ", draws_per_chain=",
        fit.draws_per_chain,
        ", params=",
        length(fit.param_names),
        ", divergences=",
        fit.divergences,
        ", certs=",
        fit.certificates_verified,
        ")",
    )
end

"""
    summary(fit::NumFit) -> Vector{NumFitParamSummary}

Return per-parameter posterior summaries (`mean`, `sd`, `q05`, `q50`, `q95`, `rhat`, `ess_bulk`).
"""
Base.summary(fit::NumFit) = fit.summaries
Base.summary(io::IO, fit::NumFit) = show(io, fit)

"""
    draws(fit::NumFit) -> Array{Float64, 3}

Return a 3-D array of reconstructed constrained posterior draws with shape
`(draws_per_chain, chains, n_params)`.
"""
draws(fit::NumFit) = fit.draws_array

"""
    diagnostics(fit::NumFit) -> Dict{String, Any}

Return sampling, compilation, and certificate diagnostics for `fit`.
"""
function diagnostics(fit::NumFit)::Dict{String, Any}
    rhats = Dict{String, Union{Float64, Nothing}}(s.name => s.rhat for s in fit.summaries)
    ess = Dict{String, Union{Float64, Nothing}}(s.name => s.ess_bulk for s in fit.summaries)
    d = Dict{String, Any}(
        "schema_version" => fit.schema_version,
        "model_name" => fit.model_name,
        "model_hash" => fit.model_hash,
        "orig_dim" => fit.orig_dim,
        "reduced_dim" => fit.reduced_dim,
        "certificates_verified" => fit.certificates_verified,
        "divergences" => fit.divergences,
        "chains" => fit.chains,
        "warmup" => fit.warmup,
        "draws_per_chain" => fit.draws_per_chain,
        "total_draws" => fit.chains * fit.draws_per_chain,
        "rhat" => rhats,
        "ess_bulk" => ess,
        "explain_text" => fit.explain_text,
    )
    fit.engine !== nothing && (d["engine"] = fit.engine)
    fit.route !== nothing && (d["route"] = fit.route)
    fit.n_evals !== nothing && (d["n_evals"] = fit.n_evals)
    fit.warmup_evals !== nothing && (d["warmup_evals"] = fit.warmup_evals)
    fit.pareto_k !== nothing && (d["pareto_k"] = fit.pareto_k)
    fit.elbo !== nothing && (d["elbo"] = fit.elbo)
    fit.log_det_cov !== nothing && (d["log_det_cov"] = fit.log_det_cov)
    fit.laplace_log_z !== nothing && (d["laplace_log_z"] = fit.laplace_log_z)
    fit.log_density_mode !== nothing && (d["log_density_mode"] = fit.log_density_mode)
    fit.grad_norm !== nothing && (d["grad_norm"] = fit.grad_norm)
    fit.converged !== nothing && (d["converged"] = fit.converged)
    fit.hessian_method !== nothing && (d["hessian_method"] = fit.hessian_method)
    fit.hessian_regularized !== nothing && (d["hessian_regularized"] = fit.hessian_regularized)
    return d
end

"""
    to_chains(fit::NumFit)

Convert a [`NumFit`](@ref) into an `MCMCChains.Chains` object. Requires `using MCMCChains`
(provided by the `NumenomicsMCMCChainsExt` package extension).
"""
function to_chains(fit::Any)
    if fit isa NumFit
        error("`to_chains(::NumFit)` requires `MCMCChains`. Run `using MCMCChains` first.")
    end
    error("`to_chains` expects a `Numenomics.NumFit`, got $(typeof(fit))")
end

"""
    from_turing(model; model_name=nothing, validate=true) -> TuringLoweringResult

Lower a `Turing.@model` (`DynamicPPL.Model`) into canonical `.num` source and a
bound data dictionary under the strict sound-or-raise contract (`LOWERING_TURING.md`).
Requires `using Turing` (or `using DynamicPPL, Distributions`).
"""
function from_turing(model::Any; kwargs...)
    error(
        "`from_turing` requires `DynamicPPL` and `Distributions` (e.g. `using Turing`). " *
        "Load them before calling `from_turing(model)`.",
    )
end

# ============================================================================
# Row-Major JSON Encoding & PPL C-String Handling
# ============================================================================

function _ppl_normalize_value(v)
    if v isa AbstractDict
        return Dict{String, Any}(String(k) => _ppl_normalize_value(val) for (k, val) in v)
    elseif v isa NamedTuple
        return Dict{String, Any}(String(k) => _ppl_normalize_value(getfield(v, k)) for k in keys(v))
    elseif v isa Tuple
        return Any[_ppl_normalize_value(x) for x in v]
    elseif v isa LinearAlgebra.Cholesky
        # Extract lower triangular factor in row-major order
        L = Matrix{Float64}(v.L)
        return vec(permutedims(L, (2, 1)))
    elseif v isa LinearAlgebra.LowerTriangular || v isa LinearAlgebra.UpperTriangular || v isa LinearAlgebra.Symmetric
        M = Matrix(v)
        return vec(permutedims(M, (2, 1)))
    elseif v isa AbstractArray
        if ndims(v) <= 1
            return collect(v)
        else
            # `.num` tensors are row-major; Julia arrays are column-major.
            perm = Tuple(ndims(v):-1:1)
            return vec(permutedims(Array(v), perm))
        end
    else
        return v
    end
end

function _ppl_encode_json(data)::String
    if data === nothing
        return "{}"
    elseif data isa AbstractString
        return String(data)
    elseif data isa AbstractDict || data isa NamedTuple
        return JSON3.write(_ppl_normalize_value(data))
    else
        error("expected JSON string, Dict, NamedTuple, or nothing; got $(typeof(data))")
    end
end

function _ppl_take_json_string(ptr_ref::Ref{Ptr{Cchar}})::String
    ptr = ptr_ref[]
    ptr == C_NULL && error("Numenomics PPL FFI returned NULL JSON pointer on NUMENOMICS_OK")
    try
        return unsafe_string(ptr)
    finally
        ccall(_dlsym(:numenomics_ppl_string_free), Cvoid, (Ptr{Cchar},), ptr)
    end
end

function _json_to_plain(x)
    if x isa JSON3.Object
        return Dict{String, Any}(String(k) => _json_to_plain(v) for (k, v) in pairs(x))
    elseif x isa JSON3.Array
        return Any[_json_to_plain(v) for v in x]
    else
        return x
    end
end

function _opt_cstr(s::Union{Nothing, AbstractString})
    return s === nothing ? C_NULL : String(s)
end

function _float_or_nan(v)::Float64
    return v === nothing ? NaN : Float64(v)
end

function _float_or_nothing(v)::Union{Float64, Nothing}
    return v === nothing ? nothing : Float64(v)
end

function _parse_numfit(
    json_str::String;
    group_encodings::Dict{String, Vector{String}} = Dict{String, Vector{String}}(),
    dim_encodings::Dict{String, Vector{String}} = Dict{String, Vector{String}}(),
)::NumFit
    obj = JSON3.read(json_str)
    schema_version = String(obj[:schema_version])
    schema_version == "numfit/v1" ||
        error("unsupported NumFit schema_version $(repr(schema_version)) (expected \"numfit/v1\")")
    model_name = String(obj[:model_name])
    model_hash = String(obj[:model_hash])
    num_source = String(obj[:num_source])
    dim_sizes = Dict{String, Int}(String(k) => Int(v) for (k, v) in pairs(obj[:dim_sizes]))
    orig_dim = Int(obj[:orig_dim])
    reduced_dim = Int(obj[:reduced_dim])
    explain_text = String(obj[:explain_text])
    certificates_verified = Int(obj[:certificates_verified])
    param_names = String[String(p) for p in obj[:param_names]]
    divergences = Int(obj[:divergences])
    chains = Int(obj[:chains])
    warmup = Int(obj[:warmup])
    draws_per_chain = Int(obj[:draws_per_chain])

    raw_draws = obj[:draws]
    n_total = length(raw_draws)
    n_params = length(param_names)
    draws_matrix = Matrix{Float64}(undef, n_total, n_params)
    @inbounds for r in 1:n_total
        row = raw_draws[r]
        for p in 1:n_params
            draws_matrix[r, p] = Float64(row[p])
        end
    end

    # `numenomics_lower::sample_posterior` stores rows in deterministic chain-major order:
    # row = (c - 1) * draws_per_chain + d.
    draws_array = Array{Float64, 3}(undef, draws_per_chain, chains, n_params)
    if n_total == chains * draws_per_chain
        @inbounds for c in 1:chains
            base = (c - 1) * draws_per_chain
            for d in 1:draws_per_chain
                r = base + d
                for p in 1:n_params
                    draws_array[d, c, p] = draws_matrix[r, p]
                end
            end
        end
    else
        error("NumFit draw row count $(n_total) != chains ($(chains)) * draws_per_chain ($(draws_per_chain))")
    end

    summaries = NumFitParamSummary[]
    for s in obj[:summaries]
        push!(
            summaries,
            NumFitParamSummary(
                String(s[:name]),
                _float_or_nan(s[:mean]),
                _float_or_nan(s[:sd]),
                _float_or_nan(s[:q05]),
                _float_or_nan(s[:q50]),
                _float_or_nan(s[:q95]),
                _float_or_nothing(get(s, :rhat, nothing)),
                _float_or_nothing(get(s, :ess_bulk, nothing)),
            ),
        )
    end

    _str_or_nothing(v) = v === nothing ? nothing : String(v)
    _int_or_nothing(v) = v === nothing ? nothing : Int(v)
    _bool_or_nothing(v) = v === nothing ? nothing : Bool(v)
    _parse_enc_dict(raw) = begin
        out = Dict{String, Vector{String}}()
        if raw !== nothing
            for (k, v) in pairs(raw)
                out[String(k)] = String[String(x) for x in v]
            end
        end
        out
    end

    final_group_enc = isempty(group_encodings) ? _parse_enc_dict(get(obj, :group_encodings, nothing)) : group_encodings
    final_dim_enc = isempty(dim_encodings) ? _parse_enc_dict(get(obj, :dim_encodings, nothing)) : dim_encodings

    persisted_json = if (!isempty(group_encodings) || !isempty(dim_encodings)) &&
                        (get(obj, :group_encodings, nothing) === nothing || get(obj, :dim_encodings, nothing) === nothing)
        doc = _json_to_plain(obj)
        !isempty(final_group_enc) && (doc["group_encodings"] = final_group_enc)
        !isempty(final_dim_enc) && (doc["dim_encodings"] = final_dim_enc)
        JSON3.write(doc)
    else
        json_str
    end

    return NumFit(
        schema_version,
        model_name,
        model_hash,
        num_source,
        dim_sizes,
        orig_dim,
        reduced_dim,
        explain_text,
        certificates_verified,
        param_names,
        draws_matrix,
        draws_array,
        summaries,
        divergences,
        chains,
        warmup,
        draws_per_chain,
        persisted_json,
        _str_or_nothing(get(obj, :engine, nothing)),
        _str_or_nothing(get(obj, :route, nothing)),
        _int_or_nothing(get(obj, :n_evals, nothing)),
        _int_or_nothing(get(obj, :warmup_evals, nothing)),
        _float_or_nothing(get(obj, :pareto_k, nothing)),
        _float_or_nothing(get(obj, :elbo, nothing)),
        _float_or_nothing(get(obj, :log_det_cov, nothing)),
        _float_or_nothing(get(obj, :laplace_log_z, nothing)),
        _float_or_nothing(get(obj, :log_density_mode, nothing)),
        _float_or_nothing(get(obj, :grad_norm, nothing)),
        _bool_or_nothing(get(obj, :converged, nothing)),
        _str_or_nothing(get(obj, :hessian_method, nothing)),
        _bool_or_nothing(get(obj, :hessian_regularized, nothing)),
        final_group_enc,
        final_dim_enc,
    )
end

# ============================================================================
# Public PPL Entry Points
# ============================================================================

"""
    check_num(source::AbstractString; model=nothing) -> Dict{String, Any}

Parse, lower, and Pass-0 statically validate a `.num` source string.
Returns a dictionary with `"ok" => true` and model metadata, or `"ok" => false`
with structured `"stage"` and `"diagnostics"`.
"""
function check_num(
    source::AbstractString;
    model::Union{Nothing, AbstractString} = nothing,
)::Dict{String, Any}
    src = String(source)
    m_arg = _opt_cstr(model)
    out_ref = Ref{Ptr{Cchar}}(C_NULL)
    err_ref = Ref{Ptr{Cvoid}}(C_NULL)
    status = if m_arg === C_NULL
        ccall(
            _dlsym(:numenomics_ppl_check),
            Cint,
            (Cstring, Ptr{Cchar}, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
            src,
            C_NULL,
            out_ref,
            err_ref,
        )
    else
        ccall(
            _dlsym(:numenomics_ppl_check),
            Cint,
            (Cstring, Cstring, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
            src,
            m_arg,
            out_ref,
            err_ref,
        )
    end
    _check_status(status, err_ref)
    return _json_to_plain(JSON3.read(_ppl_take_json_string(out_ref)))
end

"""
    explain_num(source::AbstractString, data=nothing; model=nothing, optimize=6) -> Dict{String, Any}

Compile a `.num` model, replay all emitted rewrite certificates, and return the
structured compilation explanation report.
"""
function explain_num(
    source::AbstractString,
    data = nothing;
    model::Union{Nothing, AbstractString} = nothing,
    optimize::Integer = 6,
)::Dict{String, Any}
    src = String(source)
    data_str, _, _ = _resolve_ppl_data(src, data; model = model)
    m_arg = _opt_cstr(model)
    out_ref = Ref{Ptr{Cchar}}(C_NULL)
    err_ref = Ref{Ptr{Cvoid}}(C_NULL)
    status = if m_arg === C_NULL
        ccall(
            _dlsym(:numenomics_ppl_explain),
            Cint,
            (Cstring, Cstring, Ptr{Cchar}, UInt8, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
            src,
            data_str,
            C_NULL,
            UInt8(optimize),
            out_ref,
            err_ref,
        )
    else
        ccall(
            _dlsym(:numenomics_ppl_explain),
            Cint,
            (Cstring, Cstring, Cstring, UInt8, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
            src,
            data_str,
            m_arg,
            UInt8(optimize),
            out_ref,
            err_ref,
        )
    end
    _check_status(status, err_ref)
    return _json_to_plain(JSON3.read(_ppl_take_json_string(out_ref)))
end

"""
    audit_num(source::AbstractString, data=nothing; model=nothing) -> Dict{String, Any}

Replay all compiler rewrite certificates and run the differential Bayes-factorization
audit against the zero-shared-kernel Reference Interpreter.
"""
function audit_num(
    source::AbstractString,
    data = nothing;
    model::Union{Nothing, AbstractString} = nothing,
)::Dict{String, Any}
    src = String(source)
    data_str, _, _ = _resolve_ppl_data(src, data; model = model)
    m_arg = _opt_cstr(model)
    out_ref = Ref{Ptr{Cchar}}(C_NULL)
    err_ref = Ref{Ptr{Cvoid}}(C_NULL)
    status = if m_arg === C_NULL
        ccall(
            _dlsym(:numenomics_ppl_audit),
            Cint,
            (Cstring, Cstring, Ptr{Cchar}, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
            src,
            data_str,
            C_NULL,
            out_ref,
            err_ref,
        )
    else
        ccall(
            _dlsym(:numenomics_ppl_audit),
            Cint,
            (Cstring, Cstring, Cstring, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
            src,
            data_str,
            m_arg,
            out_ref,
            err_ref,
        )
    end
    _check_status(status, err_ref)
    return _json_to_plain(JSON3.read(_ppl_take_json_string(out_ref)))
end

function _resolve_sample_symbol(
    mode_str::AbstractString;
    resolver::Function = _try_dlsym,
)::Tuple{Symbol, Ptr{Cvoid}}
    ptr = resolver(:numenomics_ppl_sample_with_mode)
    if ptr != C_NULL
        return (:numenomics_ppl_sample_with_mode, ptr)
    end
    norm_mode = lowercase(strip(String(mode_str)))
    if norm_mode == "cascade"
        legacy_ptr = resolver(:numenomics_ppl_sample)
        if legacy_ptr != C_NULL
            return (:numenomics_ppl_sample, legacy_ptr)
        end
    end
    error(
        "sample_num(..., mode=$(repr(String(mode_str)))) requires libnumenomics_ffi >= 0.10.0 " *
        "(symbol `numenomics_ppl_sample_with_mode` not found in loaded shared library). " *
        "Rebuild `numenomics-ffi` or set ENV[\"NUMENOMICS_FFI_LIB\"] to a >= 0.10.0 library.",
    )
end

function _require_v010_symbol(
    sym::Symbol,
    api_name::AbstractString;
    resolver::Function = _try_dlsym,
)::Ptr{Cvoid}
    ptr = resolver(sym)
    if ptr == C_NULL
        error(
            "$(api_name) requires libnumenomics_ffi >= 0.10.0 " *
            "(symbol `$(sym)` not found in loaded shared library). " *
            "Rebuild `numenomics-ffi` or set ENV[\"NUMENOMICS_FFI_LIB\"] to a >= 0.10.0 library.",
        )
    end
    return ptr
end

"""
    sample_num(source::AbstractString, data=nothing; model=nothing, chains=4, warmup=200, draws=200, seed=42, mode="cascade") -> NumFit

Format, compile, verify rewrite certificates, and run inference on a `.num` model
(`mode="cascade"` [default], `"nuts"`, `"pathfinder"`, `"laplace"`, or `"optimize"`),
returning a structured [`NumFit`](@ref).

When running against an older `libnumenomics_ffi` (`< 0.10.0`) that predates
`numenomics_ppl_sample_with_mode`, default `mode="cascade"` falls back cleanly to
`numenomics_ppl_sample`; explicit non-default modes raise an actionable `ErrorException`.
"""
function sample_num(
    source::AbstractString,
    data = nothing;
    model::Union{Nothing, AbstractString} = nothing,
    chains::Integer = 4,
    warmup::Integer = 200,
    draws::Integer = 200,
    seed::Integer = 42,
    mode::AbstractString = "cascade",
)::NumFit
    src = String(source)
    data_str, group_enc, dim_enc = _resolve_ppl_data(src, data; model = model)
    m_arg = _opt_cstr(model)
    mode_str = String(mode)
    sym_name, sym_ptr = _resolve_sample_symbol(mode_str)
    out_ref = Ref{Ptr{Cchar}}(C_NULL)
    err_ref = Ref{Ptr{Cvoid}}(C_NULL)
    status = if sym_name === :numenomics_ppl_sample_with_mode
        if m_arg === C_NULL
            ccall(
                sym_ptr,
                Cint,
                (Cstring, Cstring, Ptr{Cchar}, Cstring, Csize_t, Csize_t, Csize_t, UInt64, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
                src,
                data_str,
                C_NULL,
                mode_str,
                Csize_t(chains),
                Csize_t(warmup),
                Csize_t(draws),
                UInt64(seed),
                out_ref,
                err_ref,
            )
        else
            ccall(
                sym_ptr,
                Cint,
                (Cstring, Cstring, Cstring, Cstring, Csize_t, Csize_t, Csize_t, UInt64, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
                src,
                data_str,
                m_arg,
                mode_str,
                Csize_t(chains),
                Csize_t(warmup),
                Csize_t(draws),
                UInt64(seed),
                out_ref,
                err_ref,
            )
        end
    else
        # Backwards-compatible fallback to v0.9.1 `numenomics_ppl_sample`.
        if m_arg === C_NULL
            ccall(
                sym_ptr,
                Cint,
                (Cstring, Cstring, Ptr{Cchar}, Csize_t, Csize_t, Csize_t, UInt64, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
                src,
                data_str,
                C_NULL,
                Csize_t(chains),
                Csize_t(warmup),
                Csize_t(draws),
                UInt64(seed),
                out_ref,
                err_ref,
            )
        else
            ccall(
                sym_ptr,
                Cint,
                (Cstring, Cstring, Cstring, Csize_t, Csize_t, Csize_t, UInt64, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
                src,
                data_str,
                m_arg,
                Csize_t(chains),
                Csize_t(warmup),
                Csize_t(draws),
                UInt64(seed),
                out_ref,
                err_ref,
            )
        end
    end
    _check_status(status, err_ref)
    return _parse_numfit(
        _ppl_take_json_string(out_ref);
        group_encodings = group_enc,
        dim_encodings = dim_enc,
    )
end

"""
    sample_num(lowered::TuringLoweringResult; kwargs...) -> NumFit

Convenience overload sampling a lowered [`TuringLoweringResult`](@ref) produced by [`from_turing`](@ref).
"""
function sample_num(lowered::TuringLoweringResult; kwargs...)::NumFit
    return sample_num(lowered.num_source, lowered.data; model = lowered.model_name, kwargs...)
end

"""
    optimize_num(source::AbstractString, data=nothing; model=nothing, jacobian=true, max_iters=500, grad_tol=1e-8, seed=42) -> Dict{String, Any}

Compute an L-BFGS MAP (`jacobian=true`) or constrained penalized-MLE (`jacobian=false`)
point estimate over a `.num` model, preserving Pass 3/4/5 reconstruction and `emit`s.
Requires `libnumenomics_ffi >= 0.10.0`.
"""
function optimize_num(
    source::AbstractString,
    data = nothing;
    model::Union{Nothing, AbstractString} = nothing,
    jacobian::Bool = true,
    max_iters::Integer = 500,
    grad_tol::Real = 1e-8,
    seed::Integer = 42,
)::Dict{String, Any}
    src = String(source)
    data_str, _, _ = _resolve_ppl_data(src, data; model = model)
    m_arg = _opt_cstr(model)
    sym_ptr = _require_v010_symbol(:numenomics_ppl_optimize, "optimize_num")
    out_ref = Ref{Ptr{Cchar}}(C_NULL)
    err_ref = Ref{Ptr{Cvoid}}(C_NULL)
    status = if m_arg === C_NULL
        ccall(
            sym_ptr,
            Cint,
            (Cstring, Cstring, Ptr{Cchar}, Cint, Csize_t, Cdouble, UInt64, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
            src,
            data_str,
            C_NULL,
            Cint(jacobian ? 1 : 0),
            Csize_t(max_iters),
            Cdouble(grad_tol),
            UInt64(seed),
            out_ref,
            err_ref,
        )
    else
        ccall(
            sym_ptr,
            Cint,
            (Cstring, Cstring, Cstring, Cint, Csize_t, Cdouble, UInt64, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
            src,
            data_str,
            m_arg,
            Cint(jacobian ? 1 : 0),
            Csize_t(max_iters),
            Cdouble(grad_tol),
            UInt64(seed),
            out_ref,
            err_ref,
        )
    end
    _check_status(status, err_ref)
    return _json_to_plain(JSON3.read(_ppl_take_json_string(out_ref)))
end

function optimize_num(lowered::TuringLoweringResult; kwargs...)::Dict{String, Any}
    return optimize_num(lowered.num_source, lowered.data; model = lowered.model_name, kwargs...)
end

"""
    laplace_num(source::AbstractString, data=nothing; model=nothing, draws=1000, max_iters=500, grad_tol=1e-8, seed=42) -> NumFit

Compute a Laplace Gaussian approximation at the MAP mode (unconditionally including the
Pass 6 support bijector log-Jacobian) using exact AD HVP / central-FD Hessian and return a
[`NumFit`](@ref) with `log_det_cov`, `hessian_method`, `hessian_regularized`,
`laplace_log_z` (when sound), reconstructed Pass 3/4/5 latents, and `emit`s.
Requires `libnumenomics_ffi >= 0.10.0`.
"""
function laplace_num(
    source::AbstractString,
    data = nothing;
    model::Union{Nothing, AbstractString} = nothing,
    draws::Integer = 1000,
    max_iters::Integer = 500,
    grad_tol::Real = 1e-8,
    seed::Integer = 42,
)::NumFit
    src = String(source)
    data_str, group_enc, dim_enc = _resolve_ppl_data(src, data; model = model)
    m_arg = _opt_cstr(model)
    sym_ptr = _require_v010_symbol(:numenomics_ppl_laplace, "laplace_num")
    out_ref = Ref{Ptr{Cchar}}(C_NULL)
    err_ref = Ref{Ptr{Cvoid}}(C_NULL)
    status = if m_arg === C_NULL
        ccall(
            sym_ptr,
            Cint,
            (Cstring, Cstring, Ptr{Cchar}, Csize_t, Csize_t, Cdouble, UInt64, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
            src,
            data_str,
            C_NULL,
            Csize_t(draws),
            Csize_t(max_iters),
            Cdouble(grad_tol),
            UInt64(seed),
            out_ref,
            err_ref,
        )
    else
        ccall(
            sym_ptr,
            Cint,
            (Cstring, Cstring, Cstring, Csize_t, Csize_t, Cdouble, UInt64, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
            src,
            data_str,
            m_arg,
            Csize_t(draws),
            Csize_t(max_iters),
            Cdouble(grad_tol),
            UInt64(seed),
            out_ref,
            err_ref,
        )
    end
    _check_status(status, err_ref)
    return _parse_numfit(
        _ppl_take_json_string(out_ref);
        group_encodings = group_enc,
        dim_encodings = dim_enc,
    )
end

function laplace_num(lowered::TuringLoweringResult; kwargs...)::NumFit
    return laplace_num(lowered.num_source, lowered.data; model = lowered.model_name, kwargs...)
end

"""
    pathfinder_num(source::AbstractString, data=nothing; model=nothing, paths=4, draws=1000, draws_per_path=0, max_evals_per_path=0, seed=42) -> NumFit

Run multi-path Pathfinder with PSIS resampling and return a [`NumFit`](@ref) with
`pareto_k`, `elbo`, reconstructed Pass 3/4/5 latents, and `emit`s.
Requires `libnumenomics_ffi >= 0.10.0`.
"""
function pathfinder_num(
    source::AbstractString,
    data = nothing;
    model::Union{Nothing, AbstractString} = nothing,
    paths::Integer = 4,
    draws::Integer = 1000,
    draws_per_path::Integer = 0,
    max_evals_per_path::Integer = 0,
    seed::Integer = 42,
)::NumFit
    src = String(source)
    data_str, group_enc, dim_enc = _resolve_ppl_data(src, data; model = model)
    m_arg = _opt_cstr(model)
    sym_ptr = _require_v010_symbol(:numenomics_ppl_pathfinder, "pathfinder_num")
    out_ref = Ref{Ptr{Cchar}}(C_NULL)
    err_ref = Ref{Ptr{Cvoid}}(C_NULL)
    status = if m_arg === C_NULL
        ccall(
            sym_ptr,
            Cint,
            (Cstring, Cstring, Ptr{Cchar}, Csize_t, Csize_t, Csize_t, Csize_t, UInt64, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
            src,
            data_str,
            C_NULL,
            Csize_t(paths),
            Csize_t(draws),
            Csize_t(draws_per_path),
            Csize_t(max_evals_per_path),
            UInt64(seed),
            out_ref,
            err_ref,
        )
    else
        ccall(
            sym_ptr,
            Cint,
            (Cstring, Cstring, Cstring, Csize_t, Csize_t, Csize_t, Csize_t, UInt64, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
            src,
            data_str,
            m_arg,
            Csize_t(paths),
            Csize_t(draws),
            Csize_t(draws_per_path),
            Csize_t(max_evals_per_path),
            UInt64(seed),
            out_ref,
            err_ref,
        )
    end
    _check_status(status, err_ref)
    return _parse_numfit(
        _ppl_take_json_string(out_ref);
        group_encodings = group_enc,
        dim_encodings = dim_enc,
    )
end

function pathfinder_num(lowered::TuringLoweringResult; kwargs...)::NumFit
    return pathfinder_num(lowered.num_source, lowered.data; model = lowered.model_name, kwargs...)
end

"""
    import_stan(stan_source::AbstractString; module_name=nothing, model_name=nothing) -> Dict{String, Any}

Translate a supported Stan / `brms` `.stan` program into canonical `.num` source and metadata.
"""
function import_stan(
    stan_source::AbstractString;
    module_name::Union{Nothing, AbstractString} = nothing,
    model_name::Union{Nothing, AbstractString} = nothing,
)::Dict{String, Any}
    stan = String(stan_source)
    mod_arg = _opt_cstr(module_name)
    name_arg = _opt_cstr(model_name)
    out_ref = Ref{Ptr{Cchar}}(C_NULL)
    err_ref = Ref{Ptr{Cvoid}}(C_NULL)
    status = if mod_arg === C_NULL && name_arg === C_NULL
        ccall(
            _dlsym(:numenomics_ppl_import_stan),
            Cint,
            (Cstring, Ptr{Cchar}, Ptr{Cchar}, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
            stan,
            C_NULL,
            C_NULL,
            out_ref,
            err_ref,
        )
    elseif mod_arg === C_NULL
        ccall(
            _dlsym(:numenomics_ppl_import_stan),
            Cint,
            (Cstring, Ptr{Cchar}, Cstring, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
            stan,
            C_NULL,
            name_arg,
            out_ref,
            err_ref,
        )
    elseif name_arg === C_NULL
        ccall(
            _dlsym(:numenomics_ppl_import_stan),
            Cint,
            (Cstring, Cstring, Ptr{Cchar}, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
            stan,
            mod_arg,
            C_NULL,
            out_ref,
            err_ref,
        )
    else
        ccall(
            _dlsym(:numenomics_ppl_import_stan),
            Cint,
            (Cstring, Cstring, Cstring, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
            stan,
            mod_arg,
            name_arg,
            out_ref,
            err_ref,
        )
    end
    _check_status(status, err_ref)
    return _json_to_plain(JSON3.read(_ppl_take_json_string(out_ref)))
end

"""
    log_density_num(source::AbstractString, data, params; model=nothing) -> Float64

Evaluate the exact joint constrained log-density `log p(params, data)` of a `.num`
model via the zero-shared-kernel Reference Interpreter (`numenomics_ppl_log_density`).
Returns `-Inf` when `params` lies outside support, or throws an error on evaluation fault.
"""
function log_density_num(
    source::AbstractString,
    data,
    params;
    model::Union{Nothing, AbstractString} = nothing,
)::Float64
    src = String(source)
    data_str, _, _ = _resolve_ppl_data(src, data; model = model)
    params_str = _ppl_encode_json(params)
    m_arg = _opt_cstr(model)
    out_ref = Ref{Ptr{Cchar}}(C_NULL)
    err_ref = Ref{Ptr{Cvoid}}(C_NULL)
    status = if m_arg === C_NULL
        ccall(
            _dlsym(:numenomics_ppl_log_density),
            Cint,
            (Cstring, Cstring, Cstring, Ptr{Cchar}, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
            src,
            data_str,
            params_str,
            C_NULL,
            out_ref,
            err_ref,
        )
    else
        ccall(
            _dlsym(:numenomics_ppl_log_density),
            Cint,
            (Cstring, Cstring, Cstring, Cstring, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
            src,
            data_str,
            params_str,
            m_arg,
            out_ref,
            err_ref,
        )
    end
    _check_status(status, err_ref)
    doc = _json_to_plain(JSON3.read(_ppl_take_json_string(out_ref)))
    outcome = doc["outcome"]
    if outcome == "finite"
        return Float64(doc["log_density"])
    elseif outcome == "outside_support"
        return -Inf
    else
        error("Numenomics log_density fault ($(get(doc, "fault_kind", "unknown"))): $(get(doc, "message", ""))")
    end
end

"""
    log_density_num(lowered::TuringLoweringResult, params) -> Float64

Evaluate the exact joint constrained log-density of a lowered [`TuringLoweringResult`](@ref).
"""
function log_density_num(lowered::TuringLoweringResult, params)::Float64
    return log_density_num(lowered.num_source, lowered.data, params; model = lowered.model_name)
end

# ============================================================================
# NumFit Persistence, Post-Fit Workflow Diagnostics, Prediction & SBC
# ============================================================================

"""
    save_numfit(fit::NumFit, path::AbstractString) -> String

Persist a [`NumFit`](@ref) (`numfit/v1` JSON artifact) to `path` and return `String(path)`.
"""
function save_numfit(fit::NumFit, path::AbstractString)::String
    dest = String(path)
    write(dest, fit.raw_json)
    return dest
end

"""
    load_numfit(path::AbstractString) -> NumFit

Load and validate a persisted `numfit/v1` JSON artifact from `path`.
"""
function load_numfit(path::AbstractString)::NumFit
    return _parse_numfit(read(String(path), String))
end

function _ppl_normalize_loo_value(v)
    if v isa AbstractDict
        return Dict{String, Any}(String(k) => _ppl_normalize_loo_value(val) for (k, val) in v)
    elseif v isa NamedTuple
        return Dict{String, Any}(String(k) => _ppl_normalize_loo_value(getfield(v, k)) for k in keys(v))
    elseif v isa AbstractArray
        return Any[_ppl_normalize_loo_value(x) for x in v]
    elseif v isa Tuple
        return Any[_ppl_normalize_loo_value(x) for x in v]
    elseif v isa AbstractFloat && !isfinite(v)
        return nothing
    else
        return v
    end
end

function _ppl_encode_named_loos(named_loos)::String
    if named_loos isa AbstractString
        return String(named_loos)
    elseif named_loos isa AbstractDict
        return JSON3.write(Dict{String, Any}(String(k) => _ppl_normalize_loo_value(v) for (k, v) in named_loos))
    elseif named_loos isa NamedTuple
        return JSON3.write(Dict{String, Any}(String(k) => _ppl_normalize_loo_value(getfield(named_loos, k)) for k in keys(named_loos)))
    elseif named_loos isa AbstractVector{<:Pair}
        entries = [
            Dict{String, Any}("name" => String(first(p)), "loo" => _ppl_normalize_loo_value(last(p)))
            for p in named_loos
        ]
        return JSON3.write(entries)
    elseif named_loos isa AbstractVector
        return JSON3.write([_ppl_normalize_loo_value(x) for x in named_loos])
    else
        error(
            "expected Dict, NamedTuple, Vector of Pair, Vector of Dict, or JSON string for named_loos; " *
            "got $(typeof(named_loos))",
        )
    end
end

function _validate_no_unseen_dim_encodings(
    train_encodings::Dict{String, Vector{String}},
    got_encodings::Dict{String, Vector{String}},
    op::AbstractString,
)
    extra_dims = sort!(collect(setdiff(keys(got_encodings), keys(train_encodings))))
    if !isempty(extra_dims)
        error(
            "$(op)() cannot encode categorical/string group labels for index dimension(s) " *
            "$(extra_dims) without a persisted training dictionary (`dim_encodings` missing)",
        )
    end
    for (dim_name, got_levels) in got_encodings
        train_levels = train_encodings[dim_name]
        if length(got_levels) > length(train_levels) &&
           got_levels[1:length(train_levels)] == train_levels
            unseen = got_levels[(length(train_levels) + 1):end]
            error(
                "$(op)() rejected unseen level(s) $(unseen) for index dimension `$(dim_name)` " *
                "(training levels: $(train_levels))",
            )
        end
        if got_levels != train_levels
            error(
                "$(op)() group encoding mismatch for index dimension `$(dim_name)` " *
                "(expected $(train_levels), got $(got_levels))",
            )
        end
    end
    return nothing
end

function _resolve_ppl_data_for_fit(
    fit::NumFit,
    data,
    op::AbstractString,
)::String
    if data isa TabularDataResult
        _validate_tabular_result_for_predict(fit, data)
        _validate_no_unseen_dim_encodings(fit.dim_encodings, data.dim_encodings, op)
        return data.data_json
    elseif _is_tabular_input(data)
        res = prepare_tabular_data(data, fit)
        _validate_no_unseen_dim_encodings(fit.dim_encodings, res.dim_encodings, op)
        return res.data_json
    end
    return _ppl_encode_json(data)
end

"""
    loo_num(fit::NumFit, data=nothing) -> Dict{String, Any}

Compute Hurwitz-Zeta debiased PSIS-LOO-CV and WAIC diagnostics for a [`NumFit`](@ref)
artifact against `data`.
"""
function loo_num(fit::NumFit, data = nothing)::Dict{String, Any}
    data_str = _resolve_ppl_data_for_fit(fit, data, "loo_num")
    out_ref = Ref{Ptr{Cchar}}(C_NULL)
    err_ref = Ref{Ptr{Cvoid}}(C_NULL)
    status = ccall(
        _dlsym(:numenomics_ppl_loo),
        Cint,
        (Cstring, Cstring, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
        fit.raw_json,
        data_str,
        out_ref,
        err_ref,
    )
    _check_status(status, err_ref)
    return _json_to_plain(JSON3.read(_ppl_take_json_string(out_ref)))
end

"""
    loo_compare_num(named_loos) -> Dict{String, Any}

Compare multiple [`loo_num`](@ref) results and compute Yao et al. (2018) Bayesian
stacking weights.

`named_loos` may be a `Dict` (`Dict("m1" => loo1, "m2" => loo2)`), a `NamedTuple`,
a `Vector` of `Pair`s (`["m1" => loo1, "m2" => loo2]`), a `Vector` of
`Dict("name" => ..., "loo" => ...)` entries, or a pre-encoded JSON string.

Returns a `Dict{String, Any}` with `"comparison"` (ranked per-model rows) and
`"stacking_weights"` (model name to simplex weight mapping).
"""
function loo_compare_num(named_loos)::Dict{String, Any}
    payload = _ppl_encode_named_loos(named_loos)
    out_ref = Ref{Ptr{Cchar}}(C_NULL)
    err_ref = Ref{Ptr{Cvoid}}(C_NULL)
    status = ccall(
        _dlsym(:numenomics_ppl_loo_compare),
        Cint,
        (Cstring, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
        payload,
        out_ref,
        err_ref,
    )
    _check_status(status, err_ref)
    return _json_to_plain(JSON3.read(_ppl_take_json_string(out_ref)))
end

"""
    priorsense_num(fit::NumFit, data=nothing; alpha=1.05) -> Dict{String, Any}

Compute Kallioinen et al. (2024) power-scaling prior and likelihood sensitivity
diagnostics for `fit` against `data` with exponent `alpha > 1.0`.
"""
function priorsense_num(
    fit::NumFit,
    data = nothing;
    alpha::Real = 1.05,
)::Dict{String, Any}
    data_str = _resolve_ppl_data_for_fit(fit, data, "priorsense_num")
    out_ref = Ref{Ptr{Cchar}}(C_NULL)
    err_ref = Ref{Ptr{Cvoid}}(C_NULL)
    status = ccall(
        _dlsym(:numenomics_ppl_priorsense),
        Cint,
        (Cstring, Cstring, Cdouble, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
        fit.raw_json,
        data_str,
        Float64(alpha),
        out_ref,
        err_ref,
    )
    _check_status(status, err_ref)
    return _json_to_plain(JSON3.read(_ppl_take_json_string(out_ref)))
end

"""
    predict_num(fit::NumFit, newdata=nothing; allow_new_levels=true, seed=42, kind="predict") -> Dict{String, Any}

Evaluate out-of-sample posterior predictions for `fit` on `newdata` at the requested
scale `kind` (`"linpred"`, `"epred"`, or `"predict"`).

When `allow_new_levels=true`, fresh random-effect draws are generated for unseen
`Set`-dim group levels; when `false`, unseen group levels raise an error.
"""
function predict_num(
    fit::NumFit,
    newdata = nothing;
    allow_new_levels::Bool = true,
    seed::Integer = 42,
    kind::AbstractString = "predict",
)::Dict{String, Any}
    newdata_str = if newdata isa TabularDataResult
        _validate_tabular_result_for_predict(fit, newdata)
    elseif _is_tabular_input(newdata)
        _prepare_predict_tabular(fit, newdata)
    else
        _ppl_encode_json(newdata)
    end
    kind_str = String(kind)
    out_ref = Ref{Ptr{Cchar}}(C_NULL)
    err_ref = Ref{Ptr{Cvoid}}(C_NULL)
    status = ccall(
        _dlsym(:numenomics_ppl_predict),
        Cint,
        (Cstring, Cstring, Cint, UInt64, Cstring, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
        fit.raw_json,
        newdata_str,
        Cint(allow_new_levels ? 1 : 0),
        UInt64(seed),
        kind_str,
        out_ref,
        err_ref,
    )
    _check_status(status, err_ref)
    return _json_to_plain(JSON3.read(_ppl_take_json_string(out_ref)))
end

"""
    posterior_linpred(fit::NumFit, newdata=nothing; allow_new_levels=true, seed=42) -> Dict{String, Any}

Evaluate posterior linear-predictor draws on the link scale (`kind="linpred"`).
"""
function posterior_linpred(
    fit::NumFit,
    newdata = nothing;
    allow_new_levels::Bool = true,
    seed::Integer = 42,
)::Dict{String, Any}
    return predict_num(fit, newdata; allow_new_levels = allow_new_levels, seed = seed, kind = "linpred")
end

"""
    posterior_epred(fit::NumFit, newdata=nothing; allow_new_levels=true, seed=42) -> Dict{String, Any}

Evaluate expected posterior predictive draws on the response scale (`kind="epred"`).
"""
function posterior_epred(
    fit::NumFit,
    newdata = nothing;
    allow_new_levels::Bool = true,
    seed::Integer = 42,
)::Dict{String, Any}
    return predict_num(fit, newdata; allow_new_levels = allow_new_levels, seed = seed, kind = "epred")
end

"""
    posterior_predict(fit::NumFit, newdata=nothing; allow_new_levels=true, seed=42) -> Dict{String, Any}

Evaluate posterior predictive draws including observation noise (`kind="predict"`).
"""
function posterior_predict(
    fit::NumFit,
    newdata = nothing;
    allow_new_levels::Bool = true,
    seed::Integer = 42,
)::Dict{String, Any}
    return predict_num(fit, newdata; allow_new_levels = allow_new_levels, seed = seed, kind = "predict")
end

"""
    sbc_num(source::AbstractString, data=nothing; model=nothing, sims=24, chains=2, warmup=80, draws=80, seed=42, primed_bounds=nothing, mode="prior") -> Dict{String, Any}

Run Simulation-Based Calibration (Talts / Säilynoja / Modrák + Primed-Prior &
Posterior SBC) over a `.num` model.

- `mode`: `"prior"` (default) or data-conditioned `"posterior"` (Säilynoja et al. 2025).
- `primed_bounds`: optional `Dict` or `NamedTuple` mapping parameter names to
  2-element finite bounds `(lo, hi)` / `[lo, hi]` with `lo < hi` (supported in `"prior"` mode).
"""
function sbc_num(
    source::AbstractString,
    data = nothing;
    model::Union{Nothing, AbstractString} = nothing,
    sims::Integer = 24,
    chains::Integer = 2,
    warmup::Integer = 80,
    draws::Integer = 80,
    seed::Integer = 42,
    primed_bounds = nothing,
    mode::AbstractString = "prior",
)::Dict{String, Any}
    src = String(source)
    data_str, _, _ = _resolve_ppl_data(src, data; model = model)
    m_arg = _opt_cstr(model)
    pb_arg = primed_bounds === nothing ? C_NULL : _ppl_encode_json(primed_bounds)
    mode_str = String(mode)
    out_ref = Ref{Ptr{Cchar}}(C_NULL)
    err_ref = Ref{Ptr{Cvoid}}(C_NULL)
    status = if m_arg === C_NULL && pb_arg === C_NULL
        ccall(
            _dlsym(:numenomics_ppl_sbc),
            Cint,
            (Cstring, Cstring, Ptr{Cchar}, Csize_t, Csize_t, Csize_t, Csize_t, UInt64, Ptr{Cchar}, Cstring, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
            src,
            data_str,
            C_NULL,
            Csize_t(sims),
            Csize_t(chains),
            Csize_t(warmup),
            Csize_t(draws),
            UInt64(seed),
            C_NULL,
            mode_str,
            out_ref,
            err_ref,
        )
    elseif m_arg === C_NULL
        ccall(
            _dlsym(:numenomics_ppl_sbc),
            Cint,
            (Cstring, Cstring, Ptr{Cchar}, Csize_t, Csize_t, Csize_t, Csize_t, UInt64, Cstring, Cstring, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
            src,
            data_str,
            C_NULL,
            Csize_t(sims),
            Csize_t(chains),
            Csize_t(warmup),
            Csize_t(draws),
            UInt64(seed),
            pb_arg,
            mode_str,
            out_ref,
            err_ref,
        )
    elseif pb_arg === C_NULL
        ccall(
            _dlsym(:numenomics_ppl_sbc),
            Cint,
            (Cstring, Cstring, Cstring, Csize_t, Csize_t, Csize_t, Csize_t, UInt64, Ptr{Cchar}, Cstring, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
            src,
            data_str,
            m_arg,
            Csize_t(sims),
            Csize_t(chains),
            Csize_t(warmup),
            Csize_t(draws),
            UInt64(seed),
            C_NULL,
            mode_str,
            out_ref,
            err_ref,
        )
    else
        ccall(
            _dlsym(:numenomics_ppl_sbc),
            Cint,
            (Cstring, Cstring, Cstring, Csize_t, Csize_t, Csize_t, Csize_t, UInt64, Cstring, Cstring, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
            src,
            data_str,
            m_arg,
            Csize_t(sims),
            Csize_t(chains),
            Csize_t(warmup),
            Csize_t(draws),
            UInt64(seed),
            pb_arg,
            mode_str,
            out_ref,
            err_ref,
        )
    end
    _check_status(status, err_ref)
    return _json_to_plain(JSON3.read(_ppl_take_json_string(out_ref)))
end

"""
    sbc_num(lowered::TuringLoweringResult; kwargs...) -> Dict{String, Any}

Convenience overload running SBC on a lowered [`TuringLoweringResult`](@ref) produced by [`from_turing`](@ref).
"""
function sbc_num(lowered::TuringLoweringResult; kwargs...)::Dict{String, Any}
    return sbc_num(lowered.num_source, lowered.data; model = lowered.model_name, kwargs...)
end

"""
    posterior_sbc(source::AbstractString, data=nothing; model=nothing, sims=24, chains=2, warmup=80, draws=80, seed=42) -> Dict{String, Any}

Run data-conditioned Posterior SBC (Säilynoja, Bürkner, Vehtari 2025) over a `.num` model.
"""
function posterior_sbc(
    source::AbstractString,
    data = nothing;
    model::Union{Nothing, AbstractString} = nothing,
    sims::Integer = 24,
    chains::Integer = 2,
    warmup::Integer = 80,
    draws::Integer = 80,
    seed::Integer = 42,
)::Dict{String, Any}
    return sbc_num(
        source,
        data;
        model = model,
        sims = sims,
        chains = chains,
        warmup = warmup,
        draws = draws,
        seed = seed,
        mode = "posterior",
    )
end

"""
    posterior_sbc(lowered::TuringLoweringResult; kwargs...) -> Dict{String, Any}

Convenience overload running data-conditioned Posterior SBC on a lowered [`TuringLoweringResult`](@ref).
"""
function posterior_sbc(lowered::TuringLoweringResult; kwargs...)::Dict{String, Any}
    return posterior_sbc(lowered.num_source, lowered.data; model = lowered.model_name, kwargs...)
end

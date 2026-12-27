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
    return Dict{String, Any}(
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

function _parse_numfit(json_str::String)::NumFit
    obj = JSON3.read(json_str)
    schema_version = String(obj[:schema_version])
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
        json_str,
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
    data_str = _ppl_encode_json(data)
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
    data_str = _ppl_encode_json(data)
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

"""
    sample_num(source::AbstractString, data=nothing; model=nothing, chains=4, warmup=200, draws=200, seed=42) -> NumFit

Format, compile, verify rewrite certificates, and sample a `.num` model via Cascade/NUTS,
returning a structured [`NumFit`](@ref).
"""
function sample_num(
    source::AbstractString,
    data = nothing;
    model::Union{Nothing, AbstractString} = nothing,
    chains::Integer = 4,
    warmup::Integer = 200,
    draws::Integer = 200,
    seed::Integer = 42,
)::NumFit
    src = String(source)
    data_str = _ppl_encode_json(data)
    m_arg = _opt_cstr(model)
    out_ref = Ref{Ptr{Cchar}}(C_NULL)
    err_ref = Ref{Ptr{Cvoid}}(C_NULL)
    status = if m_arg === C_NULL
        ccall(
            _dlsym(:numenomics_ppl_sample),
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
            _dlsym(:numenomics_ppl_sample),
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
    _check_status(status, err_ref)
    return _parse_numfit(_ppl_take_json_string(out_ref))
end

"""
    sample_num(lowered::TuringLoweringResult; kwargs...) -> NumFit

Convenience overload sampling a lowered [`TuringLoweringResult`](@ref) produced by [`from_turing`](@ref).
"""
function sample_num(lowered::TuringLoweringResult; kwargs...)::NumFit
    return sample_num(lowered.num_source, lowered.data; model = lowered.model_name, kwargs...)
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
    data_str = _ppl_encode_json(data)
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

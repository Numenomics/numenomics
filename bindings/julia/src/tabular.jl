# ============================================================================
# Tables.jl Tabular Data Inputs (Strict Hierarchical Group-ID Encoding Only)
# ============================================================================

"""
    TabularDataResult

Result of validating and binding a `Tables.jl`-compatible table against a `.num`
model via [`prepare_tabular_data`](@ref).

Fields:
- `data::Dict{String, Any}`: Bound `.num` data dictionary (`"dims"` + variable arrays).
- `data_json::String`: Canonical serialized JSON payload ready for `.num` inference.
- `dims::Dict{String, Int}`: Inferred and verified dimension sizes.
- `group_encodings::Dict{String, Vector{String}}`: Per-column deterministic level
  dictionaries (`label = group_encodings[col][id + 1]` for 0-based `.num` ID `id`).
- `dim_encodings::Dict{String, Vector{String}}`: Per-codomain-dimension unified
  level dictionaries (`label = dim_encodings[Dim][id + 1]`).
- `warnings::Vector{String}`: Non-fatal informational notes.
- `n_rows::Int`: Number of bound table rows.
- `columns::Vector{String}`: Ordered column names from the input table.
"""
struct TabularDataResult
    data::Dict{String, Any}
    data_json::String
    dims::Dict{String, Int}
    group_encodings::Dict{String, Vector{String}}
    dim_encodings::Dict{String, Vector{String}}
    warnings::Vector{String}
    n_rows::Int
    columns::Vector{String}
end

const _TABULAR_WIRE_KEY = "__numenomics_tabular__"

"""
Return `true` when `data` should be treated as a `Tables.jl` tabular input rather
than a raw `.num` parameter/dimension dictionary (`AbstractDict`, `String`, `Nothing`,
or a non-tabular `NamedTuple` containing `dims`, scalars, or matrices).
"""
function _is_tabular_input(data)::Bool
    if data === nothing || data isa AbstractString || data isa AbstractDict || data isa TabularDataResult
        return false
    end
    if !Tables.istable(data)
        return false
    end
    # Distinguish a flat `.num` NamedTuple (e.g. `(dims = (N = 4,), y = [1.0, 2.0])`)
    # from a column-table NamedTuple (all values are 1-D AbstractVectors of equal length).
    if data isa NamedTuple
        if isempty(data)
            return false
        end
        vals = values(data)
        all(v -> v isa AbstractVector, vals) || return false
        first_len = length(vals[1])
        # If a NamedTuple has mismatched vector lengths, treat as non-tabular only if
        # there are no strings/missings; otherwise let tabular validation report the error.
        if !all(v -> length(v) == first_len, vals)
            has_text_or_missing = any(
                v -> any(x -> x === missing || x === nothing || x isa AbstractString || x isa Symbol, v),
                vals,
            )
            return has_text_or_missing
        end
        return true
    end
    return true
end

function _extract_categorical_column(col_name::String, col)::Union{Dict{String, Any}, Nothing}
    # Duck-typed support for `CategoricalArrays.CategoricalVector` (and compatible mocks):
    # checks for `.pool.levels` + `.refs` (1-based refs where 0 denotes missing) OR explicit
    # `.levels` + `.codes` (0-based codes with missing/nothing).
    if hasproperty(col, :pool) && hasproperty(col, :refs)
        pool = getproperty(col, :pool)
        if hasproperty(pool, :levels)
            raw_levels = getproperty(pool, :levels)
            refs = getproperty(col, :refs)
            lvls = String[]
            for (li, lv) in enumerate(raw_levels)
                (lv === missing || lv === nothing) &&
                    error("categorical column `$(col_name)` has a missing level at position $(li)")
                s = lv isa Symbol ? String(lv) : (lv isa AbstractString ? String(lv) :
                    error("categorical column `$(col_name)` level $(li) must be a string, got $(typeof(lv))"))
                push!(lvls, s)
            end
            codes = Any[]
            for (r, ref) in enumerate(refs)
                if ref === missing || ref === nothing || ref == 0
                    error("missing or non-finite value `missing` at row $(r), column `$(col_name)`")
                end
                push!(codes, Int(ref) - 1)
            end
            return Dict{String, Any}(
                "name" => col_name,
                "kind" => "categorical",
                "levels" => lvls,
                "codes" => codes,
            )
        end
    end
    return nothing
end

function _classify_julia_column(col_name::String, raw_col)::Dict{String, Any}
    cat = _extract_categorical_column(col_name, raw_col)
    cat !== nothing && return cat

    vals = collect(raw_col)
    n = length(vals)

    has_bool = false
    has_int = false
    has_float = false
    has_str = false

    for (r, v) in enumerate(vals)
        if v === missing || v === nothing
            error("missing or non-finite value `$(v)` at row $(r), column `$(col_name)`")
        elseif v isa Bool
            has_bool = true
        elseif v isa Integer
            has_int = true
        elseif v isa AbstractFloat
            if !isfinite(v)
                error("missing or non-finite value `$(v)` at row $(r), column `$(col_name)`")
            end
            has_float = true
        elseif v isa AbstractString || v isa Symbol
            s = strip(String(v))
            if isempty(s)
                error("missing or empty string at row $(r), column `$(col_name)`")
            end
            has_str = true
        else
            error(
                "unsupported value type `$(typeof(v))` at row $(r), column `$(col_name)` " *
                "(supported types: Real, Integer, Bool, AbstractString, Symbol, categorical)",
            )
        end
    end

    if has_str && (has_bool || has_int || has_float)
        error(
            "mixed string and non-string values in column `$(col_name)`; " *
            "each tabular column must have a single homogeneous type",
        )
    end
    if has_bool && (has_int || has_float)
        error(
            "mixed boolean and numeric values in column `$(col_name)`; " *
            "each tabular column must have a single homogeneous type",
        )
    end

    if has_str
        return Dict{String, Any}(
            "name" => col_name,
            "kind" => "str",
            "values" => String[String(v) for v in vals],
        )
    elseif has_float
        return Dict{String, Any}(
            "name" => col_name,
            "kind" => "float",
            "values" => Float64[Float64(v) for v in vals],
        )
    elseif has_int
        out_ints = Int64[]
        sizehint!(out_ints, n)
        for (r, v) in enumerate(vals)
            if v < typemin(Int64) || v > typemax(Int64)
                error("integer value $(v) out of Int64 range at row $(r), column `$(col_name)`")
            end
            push!(out_ints, Int64(v))
        end
        return Dict{String, Any}(
            "name" => col_name,
            "kind" => "int",
            "values" => out_ints,
        )
    elseif has_bool
        return Dict{String, Any}(
            "name" => col_name,
            "kind" => "bool",
            "values" => Bool[Bool(v) for v in vals],
        )
    else
        return Dict{String, Any}(
            "name" => col_name,
            "kind" => "float",
            "values" => Float64[],
        )
    end
end

function _extract_tables_payload(table)::Dict{String, Any}
    Tables.istable(table) ||
        error("expected a Tables.jl-compatible table, got $(typeof(table))")

    # Inspect schema/columnnames before `Tables.columntable` so duplicate column names
    # in custom Tables.jl sources are caught cleanly instead of silently overwritten.
    sch = Tables.schema(table)
    raw_names = if sch !== nothing
        collect(sch.names)
    else
        ct_probe = Tables.columntable(table)
        collect(keys(ct_probe))
    end

    isempty(raw_names) && error("tabular input has 0 columns")

    seen = Set{String}()
    col_names = String[]
    for (idx, nm) in enumerate(raw_names)
        s = strip(String(nm))
        isempty(s) && error("empty column header at column $(idx)")
        s in seen && error("duplicate column header `$(s)`")
        push!(seen, s)
        push!(col_names, s)
    end

    ct = Tables.columntable(table)
    ct_keys = collect(keys(ct))
    length(ct_keys) == length(col_names) ||
        error("duplicate or mismatched column names in table")

    n_rows::Union{Int, Nothing} = nothing
    columns = Dict{String, Any}[]
    for (idx, k) in enumerate(ct_keys)
        cname = col_names[idx]
        col = getfield(ct, k)
        col_len = length(col)
        if n_rows === nothing
            n_rows = col_len
        elseif col_len != n_rows
            error("column `$(cname)` has $(col_len) row(s), expected $(n_rows)")
        end
        push!(columns, _classify_julia_column(cname, col))
    end

    (n_rows === nothing || n_rows == 0) && error("tabular input has 0 data rows")

    return Dict{String, Any}(
        _TABULAR_WIRE_KEY => true,
        "format" => "dataframe",
        "n_rows" => n_rows,
        "columns" => columns,
    )
end

function _encode_optional_map(m)::Union{Nothing, String}
    m === nothing && return nothing
    if m isa AbstractString
        return String(m)
    elseif m isa AbstractDict
        return JSON3.write(Dict{String, Any}(String(k) => v for (k, v) in m))
    elseif m isa NamedTuple
        return JSON3.write(Dict{String, Any}(String(k) => getfield(m, k) for k in keys(m)))
    else
        error("expected Dict, NamedTuple, JSON string, or nothing; got $(typeof(m))")
    end
end

"""
    prepare_tabular_data(table, source::AbstractString; model=nothing, column_map=nothing) -> TabularDataResult

Validate and bind any `Tables.jl`-compatible `table` (such as a `DataFrame`,
`NamedTuple` of column vectors, `Vector` of `NamedTuple` rows, `CSV.File`, or
`Arrow.Table`) against a `.num` model's declared data signature.

Strict statistical semantics:
- Categorical / string / symbol columns are mapped deterministically to 0-based `.num`
  integer group IDs (`0..G-1`) **only** when bound to `index[Group][Obs]` declarations,
  returning exact `group_encodings` and `dim_encodings`.
- Categorical / string columns bound to continuous/predictor declarations (`real[...]`,
  `positive[...]`, `real[Obs, K]`) are strictly rejected (never auto-contrast-coded).
- Missing values (`missing`, `nothing`, `NaN`, `Inf`), empty tables, duplicate column
  names, and mixed/unsupported types raise actionable `ErrorException`s.
"""
function prepare_tabular_data(
    table,
    source::AbstractString;
    model::Union{Nothing, AbstractString} = nothing,
    column_map = nothing,
)::TabularDataResult
    if table isa TabularDataResult
        return table
    end
    payload = _extract_tables_payload(table)
    payload_json = JSON3.write(payload)
    src = String(source)
    m_arg = _opt_cstr(model)
    cm_arg = _opt_cstr(_encode_optional_map(column_map))
    sym_ptr = _require_v010_symbol(:numenomics_ppl_bind_tabular, "prepare_tabular_data")
    out_ref = Ref{Ptr{Cchar}}(C_NULL)
    err_ref = Ref{Ptr{Cvoid}}(C_NULL)
    status = if m_arg === C_NULL && cm_arg === C_NULL
        ccall(
            sym_ptr,
            Cint,
            (Cstring, Cstring, Ptr{Cchar}, Ptr{Cchar}, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
            src,
            payload_json,
            C_NULL,
            C_NULL,
            out_ref,
            err_ref,
        )
    elseif m_arg === C_NULL
        ccall(
            sym_ptr,
            Cint,
            (Cstring, Cstring, Ptr{Cchar}, Cstring, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
            src,
            payload_json,
            C_NULL,
            cm_arg,
            out_ref,
            err_ref,
        )
    elseif cm_arg === C_NULL
        ccall(
            sym_ptr,
            Cint,
            (Cstring, Cstring, Cstring, Ptr{Cchar}, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
            src,
            payload_json,
            m_arg,
            C_NULL,
            out_ref,
            err_ref,
        )
    else
        ccall(
            sym_ptr,
            Cint,
            (Cstring, Cstring, Cstring, Cstring, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
            src,
            payload_json,
            m_arg,
            cm_arg,
            out_ref,
            err_ref,
        )
    end
    _check_status(status, err_ref)
    doc = _json_to_plain(JSON3.read(_ppl_take_json_string(out_ref)))
    data_json = String(doc["data_json"])
    data_dict = _json_to_plain(JSON3.read(data_json))
    dims = Dict{String, Int}(String(k) => Int(v) for (k, v) in doc["dims"])
    group_enc = Dict{String, Vector{String}}(
        String(k) => String[String(x) for x in v] for (k, v) in get(doc, "group_encodings", Dict())
    )
    dim_enc = Dict{String, Vector{String}}(
        String(k) => String[String(x) for x in v] for (k, v) in get(doc, "dim_encodings", Dict())
    )
    warnings = String[String(w) for w in get(doc, "warnings", Any[])]
    columns = String[String(c) for c in get(doc, "columns", Any[])]
    return TabularDataResult(
        data_dict,
        data_json,
        dims,
        group_enc,
        dim_enc,
        warnings,
        Int(doc["n_rows"]),
        columns,
    )
end

function _prepare_predict_tabular(
    fit::NumFit,
    newdata;
    column_map = nothing,
)::String
    return prepare_tabular_data(newdata, fit; column_map = column_map).data_json
end

function _validate_tabular_result_for_predict(
    fit::NumFit,
    res::TabularDataResult,
)::String
    if !isempty(fit.dim_encodings)
        for (dim_name, train_levels) in fit.dim_encodings
            pred_levels = get(res.dim_encodings, dim_name, nothing)
            if pred_levels === nothing ||
               length(pred_levels) < length(train_levels) ||
               pred_levels[1:length(train_levels)] != train_levels
                error(
                    "TabularDataResult passed to predict_num() has incompatible or missing " *
                    "group encoding for index dimension `$(dim_name)` (expected training prefix " *
                    "$(train_levels), got $(pred_levels)); pass the table directly to " *
                    "`predict_num(fit, table)` / `posterior_epred(fit, table)` or call " *
                    "`prepare_tabular_data(table, fit)`",
                )
            end
        end
    elseif !isempty(res.dim_encodings)
        dims_list = sort!(collect(keys(res.dim_encodings)))
        error(
            "cannot predict with categorically encoded TabularDataResult for index " *
            "dimension(s) $(dims_list) because this fit has no persisted training group " *
            "dictionary (`dim_encodings` is empty); fit from tabular data so `dim_encodings` " *
            "is persisted, or pass explicit 0-based integer group IDs",
        )
    end
    return res.data_json
end

"""
    prepare_tabular_data(table, fit::NumFit; column_map=nothing) -> TabularDataResult

Validate and bind a `Tables.jl`-compatible `table` as out-of-sample prediction data
against `fit`, reusing `fit.dim_encodings` so training group IDs stay aligned.
"""
function prepare_tabular_data(
    table,
    fit::NumFit;
    column_map = nothing,
)::TabularDataResult
    if table isa TabularDataResult
        _validate_tabular_result_for_predict(fit, table)
        return table
    end
    payload = _extract_tables_payload(table)
    payload_json = JSON3.write(payload)
    cm_arg = _opt_cstr(_encode_optional_map(column_map))
    known_arg = isempty(fit.dim_encodings) ? C_NULL : JSON3.write(fit.dim_encodings)
    sym_ptr = _require_v010_symbol(:numenomics_ppl_bind_tabular_predict, "prepare_tabular_data(table, fit)")
    out_ref = Ref{Ptr{Cchar}}(C_NULL)
    err_ref = Ref{Ptr{Cvoid}}(C_NULL)
    status = if cm_arg === C_NULL && known_arg === C_NULL
        ccall(
            sym_ptr,
            Cint,
            (Cstring, Cstring, Ptr{Cchar}, Ptr{Cchar}, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
            fit.raw_json,
            payload_json,
            C_NULL,
            C_NULL,
            out_ref,
            err_ref,
        )
    elseif cm_arg === C_NULL
        ccall(
            sym_ptr,
            Cint,
            (Cstring, Cstring, Ptr{Cchar}, Cstring, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
            fit.raw_json,
            payload_json,
            C_NULL,
            known_arg,
            out_ref,
            err_ref,
        )
    elseif known_arg === C_NULL
        ccall(
            sym_ptr,
            Cint,
            (Cstring, Cstring, Cstring, Ptr{Cchar}, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
            fit.raw_json,
            payload_json,
            cm_arg,
            C_NULL,
            out_ref,
            err_ref,
        )
    else
        ccall(
            sym_ptr,
            Cint,
            (Cstring, Cstring, Cstring, Cstring, Ref{Ptr{Cchar}}, Ref{Ptr{Cvoid}}),
            fit.raw_json,
            payload_json,
            cm_arg,
            known_arg,
            out_ref,
            err_ref,
        )
    end
    _check_status(status, err_ref)
    doc = _json_to_plain(JSON3.read(_ppl_take_json_string(out_ref)))
    newdata_json = String(doc["newdata_json"])
    data_dict = _json_to_plain(JSON3.read(newdata_json))
    dims = Dict{String, Int}(String(k) => Int(v) for (k, v) in doc["dims"])
    group_enc = Dict{String, Vector{String}}(
        String(k) => String[String(x) for x in v] for (k, v) in get(doc, "group_encodings", Dict())
    )
    dim_enc = Dict{String, Vector{String}}(
        String(k) => String[String(x) for x in v] for (k, v) in get(doc, "dim_encodings", Dict())
    )
    warnings = String[String(w) for w in get(doc, "warnings", Any[])]
    columns = String[String(c) for c in get(doc, "columns", Any[])]
    return TabularDataResult(
        data_dict,
        newdata_json,
        dims,
        group_enc,
        dim_enc,
        warnings,
        Int(doc["n_rows"]),
        columns,
    )
end

function _resolve_ppl_data(
    source::AbstractString,
    data;
    model::Union{Nothing, AbstractString} = nothing,
)::Tuple{String, Dict{String, Vector{String}}, Dict{String, Vector{String}}}
    if data isa TabularDataResult
        return (data.data_json, data.group_encodings, data.dim_encodings)
    elseif _is_tabular_input(data)
        res = prepare_tabular_data(data, source; model = model)
        return (res.data_json, res.group_encodings, res.dim_encodings)
    end
    return (_ppl_encode_json(data), Dict{String, Vector{String}}(), Dict{String, Vector{String}}())
end

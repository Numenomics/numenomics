module NumenomicsTuringExt

using Distributions
using DynamicPPL
using LinearAlgebra
using Numenomics

const _SF = Distributions.StatsFuns
const _APPL = DynamicPPL.AbstractPPL

const _NUM_KEYWORDS = Set{String}([
    "module", "import", "as", "model", "fn", "dist", "plate", "in",
    "observe", "emit", "return", "scan", "scan_all", "init", "with",
    "potential", "set", "seq", "nested", "true", "false",
    "real", "int", "bool", "positive", "unit", "lower", "upper",
    "interval", "index", "simplex", "ordered", "zero_sum", "chol_corr",
    "spd", "unit_vector", "finite",
])

_unsupported(construct::AbstractString, reason::AbstractString) =
    throw(Numenomics.UnsupportedTuringModelError(String(construct), String(reason)))

# ============================================================================
# Symbolic AST Nodes & Scalar / Vector / Matrix / Cholesky Proxies
# ============================================================================

abstract type _SymNode end

struct _SymLit <: _SymNode
    val::Float64
end

struct _SymIntLit <: _SymNode
    val::Int
end

struct _SymVar <: _SymNode
    name::String
    dims::Tuple{Vararg{String}}
end

struct _SymPlateVar <: _SymNode
    name::String
end

struct _SymIdx <: _SymNode
    base::_SymNode
    indices::Tuple
end

struct _SymUnary <: _SymNode
    op::Symbol
    arg::_SymNode
end

struct _SymBinary <: _SymNode
    op::Symbol
    lhs::_SymNode
    rhs::_SymNode
end

struct _SymCall <: _SymNode
    fn::Symbol
    args::Tuple
end

struct _SymDataRef <: _SymNode
    name::String
    values::Any
    dims::Tuple{Vararg{String}}
end

struct _SymReal <: Real
    node::_SymNode
end

function _to_node(x::_SymReal)::_SymNode
    return x.node
end

function _to_node(x::Integer)::_SymNode
    return _SymIntLit(Int(x))
end

function _to_node(x::Real)::_SymNode
    v = Float64(x)
    isfinite(v) || _unsupported("non_finite_constant", "non-finite constant $(x) cannot be lowered to .num")
    return _SymLit(v)
end

function _to_node(x::_SymNode)::_SymNode
    return x
end

_const_float(n::_SymLit) = n.val
_const_float(n::_SymIntLit) = Float64(n.val)
_const_float(::_SymNode) = nothing

function _is_zero_node(n::_SymNode)::Bool
    v = _const_float(n)
    return v !== nothing && v == 0.0
end

# Promotion & basic numeric traits for _SymReal
Base.promote_rule(::Type{_SymReal}, ::Type{T}) where {T <: Real} = _SymReal
Base.convert(::Type{_SymReal}, x::_SymReal) = x
Base.convert(::Type{_SymReal}, x::Real) = _SymReal(_to_node(x))
Base.zero(::Type{_SymReal}) = _SymReal(_SymLit(0.0))
Base.zero(::_SymReal) = _SymReal(_SymLit(0.0))
Base.one(::Type{_SymReal}) = _SymReal(_SymLit(1.0))
Base.one(::_SymReal) = _SymReal(_SymLit(1.0))
function Base.iszero(x::_SymReal)
    v = _const_float(x.node)
    v === nothing && _unsupported("control_flow", "parameter-dependent `iszero` / branching cannot be lowered to .num")
    return v == 0.0
end
function Base.isone(x::_SymReal)
    v = _const_float(x.node)
    v === nothing && _unsupported("control_flow", "parameter-dependent `isone` / branching cannot be lowered to .num")
    return v == 1.0
end
Base.conj(x::_SymReal) = x
Base.transpose(x::_SymReal) = x
Base.adjoint(x::_SymReal) = x
Base.float(x::_SymReal) = x

# Supported arithmetic
Base.:-(x::_SymReal) = _SymReal(_SymUnary(:neg, x.node))
Base.:+(a::_SymReal, b::_SymReal) = _SymReal(_SymBinary(:+, a.node, b.node))
Base.:-(a::_SymReal, b::_SymReal) = _SymReal(_SymBinary(:-, a.node, b.node))
Base.:*(a::_SymReal, b::_SymReal) = _SymReal(_SymBinary(:*, a.node, b.node))
Base.:/(a::_SymReal, b::_SymReal) = _SymReal(_SymBinary(:/, a.node, b.node))
Base.:^(a::_SymReal, b::_SymReal) = _SymReal(_SymBinary(:^, a.node, b.node))
Base.:^(a::_SymReal, b::Integer) = _SymReal(_SymBinary(:^, a.node, _SymIntLit(Int(b))))
Base.:^(a::_SymReal, b::Real) = _SymReal(_SymBinary(:^, a.node, _to_node(b)))
Base.:^(a::Real, b::_SymReal) = _SymReal(_SymBinary(:^, _to_node(a), b.node))
Base.literal_pow(::typeof(^), a::_SymReal, ::Val{p}) where {p} =
    _SymReal(_SymBinary(:^, a.node, _SymIntLit(Int(p))))

# Supported elementary & link functions
Base.exp(x::_SymReal) = _SymReal(_SymUnary(:exp, x.node))
Base.log(x::_SymReal) = _SymReal(_SymUnary(:log, x.node))
Base.log1p(x::_SymReal) = _SymReal(_SymUnary(:log1p, x.node))
Base.sqrt(x::_SymReal) = _SymReal(_SymUnary(:sqrt, x.node))
Base.abs(x::_SymReal) = _SymReal(_SymUnary(:abs, x.node))
Base.abs2(x::_SymReal) = _SymReal(_SymBinary(:^, x.node, _SymIntLit(2)))
Base.tanh(x::_SymReal) = _SymReal(_SymUnary(:tanh, x.node))
Base.sin(x::_SymReal) = _SymReal(_SymUnary(:sin, x.node))
Base.cos(x::_SymReal) = _SymReal(_SymUnary(:cos, x.node))
Base.atan(x::_SymReal) = _SymReal(_SymUnary(:atan, x.node))
Base.expm1(x::_SymReal) = _SymReal(_SymUnary(:expm1, x.node))
Base.inv(x::_SymReal) = _SymReal(_SymBinary(:/, _SymLit(1.0), x.node))

# LogExpFunctions / StatsFuns links (zero extra weakdeps; accessed via Distributions.StatsFuns)
_SF.logistic(x::_SymReal) = _SymReal(_SymUnary(:sigmoid, x.node))
_SF.logit(x::_SymReal) = _SymReal(_SymUnary(:logit, x.node))
_SF.log1pexp(x::_SymReal) = _SymReal(_SymUnary(:softplus, x.node))

# SOUNDNESS GUARD: parameter-dependent comparisons, branching, & non-.num ops MUST throw!
for op in (:<, :<=, :>, :>=, :isless)
    @eval begin
        Base.$op(::_SymReal, ::_SymReal) = _unsupported(
            "control_flow",
            "parameter-dependent comparison `" * string($(QuoteNode(op))) * "` / branching cannot be lowered to .num",
        )
        Base.$op(::_SymReal, ::Real) = _unsupported(
            "control_flow",
            "parameter-dependent comparison `" * string($(QuoteNode(op))) * "` / branching cannot be lowered to .num",
        )
        Base.$op(::Real, ::_SymReal) = _unsupported(
            "control_flow",
            "parameter-dependent comparison `" * string($(QuoteNode(op))) * "` / branching cannot be lowered to .num",
        )
    end
end

Base.:(==)(::_SymReal, ::_SymReal) =
    _unsupported("control_flow", "parameter-dependent equality `==` / branching cannot be lowered to .num")
Base.:(==)(::_SymReal, ::Real) =
    _unsupported("control_flow", "parameter-dependent equality `==` / branching cannot be lowered to .num")
Base.:(==)(::Real, ::_SymReal) =
    _unsupported("control_flow", "parameter-dependent equality `==` / branching cannot be lowered to .num")
Base.Bool(::_SymReal) =
    _unsupported("control_flow", "parameter-dependent boolean coercion cannot be lowered to .num")

for badop in (:min, :max, :mod, :rem, :div, :fld, :cld)
    @eval begin
        Base.$badop(::_SymReal, ::_SymReal) =
            _unsupported(string($(QuoteNode(badop))), "function `" * string($(QuoteNode(badop))) * "` on symbolic parameters is not supported")
        Base.$badop(::_SymReal, ::Real) =
            _unsupported(string($(QuoteNode(badop))), "function `" * string($(QuoteNode(badop))) * "` on symbolic parameters is not supported")
        Base.$badop(::Real, ::_SymReal) =
            _unsupported(string($(QuoteNode(badop))), "function `" * string($(QuoteNode(badop))) * "` on symbolic parameters is not supported")
    end
end

for bad1 in (:floor, :ceil, :round, :sign, :trunc)
    @eval Base.$bad1(::_SymReal) =
        _unsupported(string($(QuoteNode(bad1))), "function `" * string($(QuoteNode(bad1))) * "` on symbolic parameters is not supported")
end

Base.clamp(::_SymReal, ::Real, ::Real) =
    _unsupported("clamp", "function `clamp` on symbolic parameters is not supported")
Base.clamp(::_SymReal, ::_SymReal, ::_SymReal) =
    _unsupported("clamp", "function `clamp` on symbolic parameters is not supported")

# ============================================================================
# Symbolic Vectors, Matrices & Cholesky Factors
# ============================================================================

struct _SymVec <: AbstractVector{_SymReal}
    node::_SymNode
    len::Int
    dim_name::String
end

Base.size(v::_SymVec) = (v.len,)
Base.IndexStyle(::Type{_SymVec}) = IndexLinear()

function Base.getindex(v::_SymVec, i::Int)
    (1 <= i <= v.len) || throw(BoundsError(v, i))
    return _SymReal(_SymIdx(v.node, (i,)))
end

function Base.getindex(v::_SymVec, i::_SymReal)
    _unsupported("param_index", "parameter-dependent indexing is not supported in .num")
end

Base.sum(v::_SymVec) = _SymReal(_SymCall(:sum, (v.node,)))

struct _SymMat <: AbstractMatrix{_SymReal}
    node::_SymNode
    nrows::Int
    ncols::Int
    row_dim::String
    col_dim::String
end

Base.size(m::_SymMat) = (m.nrows, m.ncols)
Base.IndexStyle(::Type{_SymMat}) = IndexCartesian()

function Base.getindex(m::_SymMat, i::Int, j::Int)
    (1 <= i <= m.nrows && 1 <= j <= m.ncols) || throw(BoundsError(m, (i, j)))
    return _SymReal(_SymIdx(m.node, (i, j)))
end

function Base.getindex(m::_SymMat, i::Int, ::Colon)
    (1 <= i <= m.nrows) || throw(BoundsError(m, (i, :)))
    return _SymVec(_SymIdx(m.node, (i,)), m.ncols, m.col_dim)
end

struct _SymDataMat <: AbstractMatrix{Float64}
    name::String
    values::Matrix{Float64}
end

Base.size(m::_SymDataMat) = size(m.values)
Base.IndexStyle(::Type{_SymDataMat}) = IndexCartesian()
Base.getindex(m::_SymDataMat, i::Int, j::Int) = m.values[i, j]

function Base.getindex(m::_SymDataMat, i::Int, ::Colon)
    return _SymDataRow(m.name, i, m.values[i, :], m.values)
end

struct _SymDataRow <: AbstractVector{Float64}
    mat_name::String
    row_idx::Int
    values::Vector{Float64}
    parent_mat::Matrix{Float64}
end

Base.size(r::_SymDataRow) = size(r.values)
Base.IndexStyle(::Type{_SymDataRow}) = IndexLinear()
Base.getindex(r::_SymDataRow, j::Int) = r.values[j]

# Matrix-vector multiplication & dot products preserving `.num` `@` / `dot`
function Base.:*(A::_SymDataMat, v::_SymVec)
    size(A, 2) == v.len || throw(DimensionMismatch("matrix columns $(size(A, 2)) != vector length $(v.len)"))
    mat_node = _SymDataRef(A.name, A.values, ())
    return _SymVec(_SymBinary(:matmul, mat_node, v.node), size(A, 1), "")
end

function Base.:*(A::AbstractMatrix{<:Real}, v::_SymVec)
    size(A, 2) == v.len || throw(DimensionMismatch("matrix columns $(size(A, 2)) != vector length $(v.len)"))
    mat_node = _SymDataRef("", Matrix{Float64}(A), ())
    return _SymVec(_SymBinary(:matmul, mat_node, v.node), size(A, 1), "")
end

function LinearAlgebra.dot(a::_SymDataRow, b::_SymVec)
    length(a) == b.len || throw(DimensionMismatch("dot length mismatch"))
    mat_node = _SymDataRef(a.mat_name, a.parent_mat, ())
    return _SymReal(_SymBinary(:matmul, _SymIdx(mat_node, (a.row_idx,)), b.node))
end

function LinearAlgebra.dot(a::_SymVec, b::_SymDataRow)
    return LinearAlgebra.dot(b, a)
end

function LinearAlgebra.dot(a::_SymVec, b::_SymVec)
    a.len == b.len || throw(DimensionMismatch("dot length mismatch"))
    return _SymReal(_SymCall(:dot, (a.node, b.node)))
end

function LinearAlgebra.dot(a::AbstractVector{<:Real}, b::_SymVec)
    length(a) == b.len || throw(DimensionMismatch("dot length mismatch"))
    vec_node = _SymDataRef("", Float64[Float64(x) for x in a], ())
    return _SymReal(_SymCall(:dot, (vec_node, b.node)))
end

LinearAlgebra.dot(a::_SymVec, b::AbstractVector{<:Real}) = LinearAlgebra.dot(b, a)

# Symbolic Cholesky factor returned by `L ~ LKJCholesky(d, eta)`
struct _SymChol
    name::String
    d::Int
    dim_name::String
end

function Base.getproperty(c::_SymChol, s::Symbol)
    if s === :L
        return _SymMat(_SymVar(getfield(c, :name), (getfield(c, :dim_name), getfield(c, :dim_name))), getfield(c, :d), getfield(c, :d), getfield(c, :dim_name), getfield(c, :dim_name))
    elseif s === :U
        _unsupported("lkj_cholesky_upper", "upper-triangular factor `.U` of LKJCholesky is not supported; .num chol_corr is strictly lower-triangular")
    elseif s === :uplo
        return 'L'
    else
        return getfield(c, s)
    end
end

# ============================================================================
# Symbolic Distribution Wrappers (Zero Type Piracy — Only Dispatched on _Sym*)
# ============================================================================

abstract type _AbstractSymDist <: Distributions.Distribution{Univariate, Continuous} end

struct _SymDist <: _AbstractSymDist
    family::Symbol
    args::Tuple
end

struct _SymTruncDist <: _AbstractSymDist
    inner::Any # _SymDist or Distributions.UnivariateDistribution
    lower::Any # nothing, Real, or _SymReal
    upper::Any # nothing, Real, or _SymReal
end

struct _SymMvDist <: Distributions.Distribution{Multivariate, Continuous}
    family::Symbol # :MvNormal, :Dirichlet
    dim::Int
    args::Tuple
end

struct _SymCholDist <: Distributions.Distribution{Matrixvariate, Continuous}
    d::Int
    eta::_SymNode
end

struct _SymFillDist{N} <: Distributions.Distribution{ArrayLikeVariate{N}, Continuous}
    inner::Any
    dims::NTuple{N, Int}
end

struct _SymArrayDist{N} <: Distributions.Distribution{ArrayLikeVariate{N}, Continuous}
    dists::Array{Any, N}
end

const _SymOrReal = Union{_SymReal, Real}

# Univariate constructors when at least one argument is _SymReal
for (DType, fam) in (
    (:Normal, :Normal),
    (:Gamma, :Gamma),
    (:InverseGamma, :InverseGamma),
    (:Beta, :Beta),
    (:Uniform, :Uniform),
    (:Cauchy, :Cauchy),
    (:LogNormal, :LogNormal),
    (:Laplace, :Laplace),
    (:Weibull, :Weibull),
)
    @eval begin
        Distributions.$DType(a::_SymReal, b::_SymReal) = _SymDist($(QuoteNode(fam)), (a.node, b.node))
        Distributions.$DType(a::_SymReal, b::Real) = _SymDist($(QuoteNode(fam)), (a.node, _to_node(b)))
        Distributions.$DType(a::Real, b::_SymReal) = _SymDist($(QuoteNode(fam)), (_to_node(a), b.node))
    end
end

Distributions.Binomial(n::Integer, p::_SymReal) = _SymDist(:Binomial, (_SymIntLit(Int(n)), p.node))
Distributions.Binomial(n::_SymReal, p::Real) = _SymDist(:Binomial, (n.node, _to_node(p)))
Distributions.Binomial(n::_SymReal, p::_SymReal) = _SymDist(:Binomial, (n.node, p.node))

Distributions.Normal(μ::_SymReal) = _SymDist(:Normal, (μ.node, _SymLit(1.0)))
Distributions.TDist(ν::_SymReal) = _SymDist(:TDist, (ν.node,))
Distributions.Exponential(θ::_SymReal) = _SymDist(:Exponential, (θ.node,))
Distributions.Bernoulli(p::_SymReal) = _SymDist(:Bernoulli, (p.node,))
Distributions.Poisson(λ::_SymReal) = _SymDist(:Poisson, (λ.node,))

# LocationScale & affine StudentT: `μ + σ * TDist(ν)`
Distributions.LocationScale(μ::_SymReal, σ::_SymReal, d::Distributions.TDist) =
    _SymDist(:LocationScale, (μ.node, σ.node, d))
Distributions.LocationScale(μ::_SymReal, σ::Real, d::Distributions.TDist) =
    _SymDist(:LocationScale, (μ.node, _to_node(σ), d))
Distributions.LocationScale(μ::Real, σ::_SymReal, d::Distributions.TDist) =
    _SymDist(:LocationScale, (_to_node(μ), σ.node, d))
Distributions.LocationScale(μ::_SymOrReal, σ::_SymOrReal, d::_SymDist) =
    _SymDist(:LocationScale, (_to_node(μ), _to_node(σ), d))

Base.:*(σ::_SymReal, d::Distributions.TDist) = _SymDist(:LocationScale, (_SymLit(0.0), σ.node, d))
Base.:*(σ::_SymReal, d::_SymDist) = _SymDist(:LocationScale, (_SymLit(0.0), σ.node, d))
Base.:*(σ::Real, d::_SymDist) = _SymDist(:LocationScale, (_SymLit(0.0), _to_node(σ), d))

function Base.:+(μ::_SymReal, d::Distributions.LocationScale)
    return _SymDist(:LocationScale, (_SymBinary(:+, μ.node, _to_node(d.μ)), _to_node(d.σ), d.ρ))
end
Base.:+(d::Distributions.LocationScale, μ::_SymReal) = μ + d

function Base.:+(μ::_SymReal, d::_SymDist)
    if d.family === :LocationScale
        return _SymDist(:LocationScale, (_SymBinary(:+, μ.node, d.args[1]), d.args[2], d.args[3]))
    end
    return _SymDist(:LocationScale, (μ.node, _SymLit(1.0), d))
end
function Base.:+(μ::Real, d::_SymDist)
    if d.family === :LocationScale
        return _SymDist(:LocationScale, (_SymBinary(:+, _to_node(μ), d.args[1]), d.args[2], d.args[3]))
    end
    return _SymDist(:LocationScale, (_to_node(μ), _SymLit(1.0), d))
end
Base.:+(d::_SymDist, μ::_SymReal) = μ + d
Base.:+(d::_SymDist, μ::Real) = μ + d
Base.:+(μ::_SymReal, d::Distributions.TDist) = _SymDist(:LocationScale, (μ.node, _SymLit(1.0), d))
Base.:+(d::Distributions.TDist, μ::_SymReal) = μ + d

# Truncated distributions with symbolic base or bounds (explicitly disambiguated against Distributions.jl)
Distributions.truncated(d::_AbstractSymDist; lower = nothing, upper = nothing) =
    _SymTruncDist(d, lower, upper)
Distributions.truncated(d::_AbstractSymDist, l::Real, u::Real) = _SymTruncDist(d, l, u)
Distributions.truncated(d::_AbstractSymDist, l::Nothing, u::Real) = _SymTruncDist(d, l, u)
Distributions.truncated(d::_AbstractSymDist, l::Real, u::Nothing) = _SymTruncDist(d, l, u)
Distributions.truncated(d::_AbstractSymDist, l::Nothing, u::Nothing) = _SymTruncDist(d, l, u)
Distributions.truncated(d::Distributions.UnivariateDistribution, l::_SymReal, u::Real) = _SymTruncDist(d, l, u)
Distributions.truncated(d::Distributions.UnivariateDistribution, l::_SymReal, u::Nothing) = _SymTruncDist(d, l, u)
Distributions.truncated(d::Distributions.UnivariateDistribution, l::Real, u::_SymReal) = _SymTruncDist(d, l, u)
Distributions.truncated(d::Distributions.UnivariateDistribution, l::Nothing, u::_SymReal) = _SymTruncDist(d, l, u)
Distributions.truncated(d::Distributions.UnivariateDistribution, l::_SymReal, u::_SymReal) = _SymTruncDist(d, l, u)

# Categorical & Dirichlet with symbolic vectors
function Distributions.Categorical(p::_SymVec)
    return _SymDist(:Categorical, (p.node, p.len, p.dim_name))
end

function Distributions.Categorical(p::AbstractVector{_SymReal})
    _unsupported("categorical_vector_expr", "Categorical with elementwise symbolic vector expression is not supported; pass a Simplex parameter (e.g. Dirichlet)")
end

function Distributions.Dirichlet(α::_SymVec)
    return _SymMvDist(:Dirichlet, α.len, (α.node,))
end

function Distributions.Dirichlet(k::Integer, α::_SymReal)
    k > 0 || _unsupported("dirichlet_dim", "Dirichlet dimension must be >= 1")
    return _SymMvDist(:DirichletSym, Int(k), (α.node,))
end

# LKJCholesky with symbolic eta
function Distributions.LKJCholesky(d::Integer, η::_SymReal, uplo::Char = 'L')
    uplo == 'L' || _unsupported("lkj_cholesky_upper", "LKJCholesky with uplo='$(uplo)' is not supported; only lower-triangular uplo='L' matches .num chol_corr")
    d >= 2 || _unsupported("lkj_cholesky_dim", "LKJCholesky dimension must be >= 2")
    return _SymCholDist(Int(d), η.node)
end

# MvNormal with symbolic mean and/or covariance
function _sym_mvnormal_cov(Σ, d::Int)
    if Σ isa LinearAlgebra.UniformScaling
        # `MvNormal(μ, v * I)` -> variance = v
        node = _to_node(Σ.λ)
        _require_positive_const(node, "MvNormal", "variance")
        return (:diag_scalar, node)
    elseif Σ isa Real
        # `MvNormal(μ, σ::Real)` -> std = σ (must be strictly positive; do NOT square into σ^2!)
        node = _to_node(Σ)
        _require_positive_const(node, "MvNormal", "std σ")
        return (:std_scalar, node)
    elseif Σ isa LinearAlgebra.Diagonal
        length(Σ.diag) == d || throw(DimensionMismatch("Diagonal length mismatch"))
        if Σ.diag isa _SymVec
            return (:diag_vec, Σ.diag.node)
        elseif all(x -> x isa Real && !(x isa _SymReal), Σ.diag)
            return (:diag_const, Float64[Float64(x) for x in Σ.diag])
        else
            return (:diag_exprs, _SymNode[_to_node(x) for x in Σ.diag])
        end
    elseif Σ isa AbstractMatrix{<:Real} && !(Σ isa AbstractMatrix{_SymReal})
        size(Σ) == (d, d) || throw(DimensionMismatch("MvNormal covariance matrix size mismatch"))
        return (:dense_const, Matrix{Float64}(Σ))
    else
        _unsupported("mvnormal_symbolic_cov", "parameter-dependent dense covariance matrix in MvNormal is not supported; use constant SPD matrix, `v * I`, or `Diagonal(...)`")
    end
end

function _sym_mvnormal_mean(μ)
    if μ isa _SymVec
        return (:vec_node, μ.node, μ.len)
    elseif μ isa AbstractVector{_SymReal}
        return (:elem_nodes, _SymNode[x.node for x in μ], length(μ))
    elseif μ isa AbstractVector{<:Real}
        return (:const_vec, Float64[Float64(x) for x in μ], length(μ))
    else
        _unsupported("mvnormal_mean", "unsupported MvNormal mean type $(typeof(μ))")
    end
end

for MuT in (:_SymVec, :(AbstractVector{_SymReal}))
    for SigT in (
        :(LinearAlgebra.UniformScaling),
        :(LinearAlgebra.UniformScaling{<:Real}),
        :(LinearAlgebra.UniformScaling{_SymReal}),
        :(LinearAlgebra.Diagonal),
        :(LinearAlgebra.Diagonal{<:Real}),
        :(LinearAlgebra.Diagonal{_SymReal}),
        :(AbstractMatrix{<:Real}),
        :(Matrix{<:Real}),
        :Real,
        :_SymReal,
    )
        @eval function Distributions.MvNormal(μ::$MuT, Σ::$SigT)
            m_spec = _sym_mvnormal_mean(μ)
            c_spec = _sym_mvnormal_cov(Σ, length(μ))
            return _SymMvDist(:MvNormal, length(μ), (m_spec, c_spec))
        end
    end
end

function Distributions.MvNormal(μ::AbstractVector{<:Real}, Σ::LinearAlgebra.UniformScaling{_SymReal})
    m_spec = _sym_mvnormal_mean(μ)
    c_spec = _sym_mvnormal_cov(Σ, length(μ))
    return _SymMvDist(:MvNormal, length(μ), (m_spec, c_spec))
end

function Distributions.MvNormal(μ::AbstractVector{<:Real}, σ::_SymReal)
    m_spec = _sym_mvnormal_mean(μ)
    c_spec = _sym_mvnormal_cov(σ, length(μ))
    return _SymMvDist(:MvNormal, length(μ), (m_spec, c_spec))
end

function Distributions.MvNormal(μ::AbstractVector{<:Real}, Σ::LinearAlgebra.Diagonal{_SymReal})
    m_spec = _sym_mvnormal_mean(μ)
    c_spec = _sym_mvnormal_cov(Σ, length(μ))
    return _SymMvDist(:MvNormal, length(μ), (m_spec, c_spec))
end

function Distributions.MvNormal(Σ::LinearAlgebra.Diagonal{_SymReal})
    d = length(Σ.diag)
    return _SymMvDist(:MvNormal, d, ((:zero, nothing, d), _sym_mvnormal_cov(Σ, d)))
end

function Distributions.MvNormal(μ::AbstractVector{<:Real}, Σ::AbstractMatrix{_SymReal})
    _unsupported("mvnormal_symbolic_cov", "parameter-dependent dense covariance matrix in MvNormal is not supported")
end

# filldist / arraydist / product_distribution for symbolic distributions
function DynamicPPL.filldist(d::_AbstractSymDist, n::Int)
    n > 0 || _unsupported("filldist_dim", "filldist dimension must be >= 1")
    return _SymFillDist(d, (n,))
end

function DynamicPPL.filldist(d::_AbstractSymDist, n1::Int, n2::Int)
    (n1 > 0 && n2 > 0) || _unsupported("filldist_dim", "filldist dimensions must be >= 1")
    return _SymFillDist(d, (n1, n2))
end

function DynamicPPL.filldist(d::_AbstractSymDist, dims::Integer...)
    all(>(0), dims) || _unsupported("filldist_dim", "filldist dimensions must be >= 1")
    return _SymFillDist(d, Tuple(Int.(dims)))
end

function DynamicPPL.filldist(d::_SymMvDist, n::Int)
    n > 0 || _unsupported("filldist_dim", "filldist dimension must be >= 1")
    return _SymFillDist(d, (n,))
end

function DynamicPPL.filldist(d::_SymMvDist, dims::Integer...)
    all(>(0), dims) || _unsupported("filldist_dim", "filldist dimensions must be >= 1")
    return _SymFillDist(d, Tuple(Int.(dims)))
end

function DynamicPPL.arraydist(ds::AbstractArray{<:_AbstractSymDist})
    return _SymArrayDist(Array{Any}(ds))
end

function Distributions.product_distribution(ds::AbstractArray{<:_AbstractSymDist})
    return _SymArrayDist(Array{Any}(ds))
end

# ============================================================================
# DynamicPPL Tracing Context & VarInfo
# ============================================================================

struct _TraceEvent
    kind::Symbol         # :assume or :observe
    base_sym::Symbol
    indices::Tuple       # () for whole var, (i,) or (i, j) for indexed
    dist::Any
    obs_value::Any       # nothing for :assume, concrete data for :observe
end

mutable struct _TraceState
    events::Vector{_TraceEvent}
    seen_full_params::Set{Symbol}
    seen_indexed_params::Set{Tuple{Symbol, Tuple}}
    param_dims::Dict{Symbol, Tuple{Vararg{String}}}
    dim_sizes::Dict{String, Int}
    next_dim_id::Int
    data_args::Dict{Symbol, Any}
end

function _TraceState(data_args::Dict{Symbol, Any})
    return _TraceState(
        _TraceEvent[],
        Set{Symbol}(),
        Set{Tuple{Symbol, Tuple}}(),
        Dict{Symbol, Tuple{Vararg{String}}}(),
        Dict{String, Int}(),
        1,
        data_args,
    )
end

function _alloc_dim!(st::_TraceState, hint::AbstractString, len::Int)::String
    len >= 1 || _unsupported("zero_dim", "dimension `$(hint)` has non-positive size $(len)")
    base = uppercasefirst(replace(String(hint), r"[^A-Za-z0-9_]" => "_"))
    if isempty(base) || !isletter(first(base))
        base = "D_" * base
    end
    if lowercase(base) in _NUM_KEYWORDS
        base = "Dim_" * base
    end
    cand = base
    while haskey(st.dim_sizes, cand)
        st.next_dim_id += 1
        cand = "$(base)_$(st.next_dim_id)"
    end
    st.dim_sizes[cand] = len
    return cand
end

struct _TraceContext{C <: DynamicPPL.AbstractContext} <: DynamicPPL.AbstractParentContext
    child::C
    state::_TraceState
end

DynamicPPL.childcontext(ctx::_TraceContext) = ctx.child
DynamicPPL.setchildcontext(ctx::_TraceContext, child) = _TraceContext(child, ctx.state)

struct _TraceVarInfo <: DynamicPPL.AbstractVarInfo end

Base.eltype(::_TraceVarInfo) = _SymReal
DynamicPPL.resetaccs!!(vi::_TraceVarInfo) = vi
DynamicPPL.getaccs(::_TraceVarInfo) = NamedTuple()
DynamicPPL.setaccs!!(vi::_TraceVarInfo, accs) = vi

# Trap ALL `@addlogprob!` / manual log-density accumulation!
DynamicPPL.hasacc(::_TraceVarInfo, ::Val{:LogLikelihood}) = true
DynamicPPL.hasacc(::_TraceVarInfo, ::Val) = false

function DynamicPPL.accloglikelihood!!(::_TraceVarInfo, val)
    _unsupported("@addlogprob!", "manual log-density accumulation (`@addlogprob!`) is not supported")
end

function DynamicPPL.acclogprior!!(::_TraceVarInfo, val)
    _unsupported("@addlogprob!", "manual log-density accumulation (`@addlogprob!`) is not supported")
end

function DynamicPPL.acclogp!!(::_TraceVarInfo, val; kwargs...)
    _unsupported("@addlogprob!", "manual log-density accumulation (`@addlogprob!`) is not supported")
end

function _extract_vn_indices(vn::DynamicPPL.VarName)::Tuple
    optic = DynamicPPL.getoptic(vn)
    if optic isa _APPL.Iden
        return ()
    elseif optic isa _APPL.Index
        if !(optic.child isa _APPL.Iden)
            _unsupported("nested_indexing", "nested VarName optic `$(vn)` is not supported")
        end
        idxs = optic.ix
        all(x -> x isa Integer, idxs) ||
            _unsupported("non_integer_index", "non-integer VarName index `$(vn)` is not supported")
        return Tuple(Int(x) for x in idxs)
    else
        _unsupported("complex_varname", "VarName optic `$(vn)` is not supported")
    end
end

function _validate_var_name(sym::Symbol)
    name = String(sym)
    if name in _NUM_KEYWORDS
        _unsupported("reserved_keyword", "variable name `$(name)` is a reserved `.num` keyword")
    end
    if !occursin(r"^[A-Za-z_][A-Za-z0-9_]*$", name)
        _unsupported("invalid_identifier", "variable name `$(name)` is not a valid `.num` identifier")
    end
    return name
end

function _proxy_for_assume(st::_TraceState, sym::Symbol, indices::Tuple, dist)
    name = _validate_var_name(sym)
    if !isempty(indices)
        # Scalar element of an indexed vector/matrix parameter (e.g. `theta[i] ~ Normal(mu, tau)`)
        if !(dist isa Distributions.UnivariateDistribution || dist isa _AbstractSymDist)
            _unsupported("indexed_multivariate_prior", "indexed multivariate prior `$(sym)[$(join(indices, ", "))]` is not supported")
        end
        return _SymReal(_SymIdx(_SymVar(name, ()), indices))
    end

    # Whole-variable prior
    if dist isa _SymCholDist || dist isa Distributions.LKJCholesky
        d = dist isa _SymCholDist ? dist.d : dist.d
        if dist isa Distributions.LKJCholesky && dist.uplo != 'L'
            _unsupported("lkj_cholesky_upper", "LKJCholesky with uplo='$(dist.uplo)' is not supported; only lower-triangular uplo='L' matches .num chol_corr")
        end
        dim_name = _alloc_dim!(st, "D_$(name)", d)
        st.param_dims[sym] = (dim_name, dim_name)
        return _SymChol(name, d, dim_name)
    elseif dist isa _SymFillDist
        if length(dist.dims) == 1
            n = dist.dims[1]
            dim_name = _alloc_dim!(st, "D_$(name)", n)
            st.param_dims[sym] = (dim_name,)
            return _SymVec(_SymVar(name, (dim_name,)), n, dim_name)
        elseif length(dist.dims) == 2
            r, c = dist.dims
            d1 = _alloc_dim!(st, "D_$(name)_1", r)
            d2 = _alloc_dim!(st, "D_$(name)_2", c)
            st.param_dims[sym] = (d1, d2)
            return _SymMat(_SymVar(name, (d1, d2)), r, c, d1, d2)
        else
            _unsupported("high_rank_filldist", "filldist of rank $(length(dist.dims)) is not supported (max rank 2)")
        end
    elseif dist isa _SymArrayDist
        nd = ndims(dist.dists)
        if nd == 1
            n = length(dist.dists)
            dim_name = _alloc_dim!(st, "D_$(name)", n)
            st.param_dims[sym] = (dim_name,)
            return _SymVec(_SymVar(name, (dim_name,)), n, dim_name)
        else
            _unsupported("high_rank_arraydist", "arraydist of rank $(nd) is not supported (max rank 1)")
        end
    elseif dist isa _SymMvDist
        d = dist.dim
        dim_name = _alloc_dim!(st, "D_$(name)", d)
        st.param_dims[sym] = (dim_name,)
        return _SymVec(_SymVar(name, (dim_name,)), d, dim_name)
    elseif dist isa Distributions.MultivariateDistribution
        d = length(dist)
        dim_name = _alloc_dim!(st, "D_$(name)", d)
        st.param_dims[sym] = (dim_name,)
        return _SymVec(_SymVar(name, (dim_name,)), d, dim_name)
    elseif dist isa Distributions.ProductDistribution
        sz = size(dist)
        if length(sz) == 2
            # e.g. filldist(Normal(...), R, C)
            d1 = _alloc_dim!(st, "D_$(name)_1", sz[1])
            d2 = _alloc_dim!(st, "D_$(name)_2", sz[2])
            st.param_dims[sym] = (d1, d2)
            return _SymMat(_SymVar(name, (d1, d2)), sz[1], sz[2], d1, d2)
        else
            _unsupported("product_distribution_rank", "ProductDistribution of shape $(sz) is not supported")
        end
    elseif dist isa Distributions.MatrixDistribution
        _unsupported("matrix_distribution", "matrix distribution `$(typeof(dist))` is not supported")
    elseif dist isa Distributions.UnivariateDistribution || dist isa _AbstractSymDist
        st.param_dims[sym] = ()
        return _SymReal(_SymVar(name, ()))
    else
        _unsupported("unknown_distribution", "unsupported distribution type `$(typeof(dist))`")
    end
end

function DynamicPPL.tilde_assume!!(
    ctx::_TraceContext,
    right::DynamicPPL.Submodel,
    vn::DynamicPPL.VarName,
    template,
    vi::_TraceVarInfo,
)
    _unsupported("submodel", "DynamicPPL submodels (`to_submodel`) are not supported")
end

function DynamicPPL.tilde_assume!!(
    ctx::_TraceContext,
    right::Distributions.Distribution,
    vn::DynamicPPL.VarName,
    template,
    vi::_TraceVarInfo,
)
    sym = DynamicPPL.getsym(vn)
    indices = _extract_vn_indices(vn)
    st = ctx.state

    if isempty(indices)
        if sym in st.seen_full_params || any(p -> p[1] === sym, st.seen_indexed_params)
            _unsupported("duplicate_prior", "parameter `$(sym)` is sampled more than once")
        end
        push!(st.seen_full_params, sym)
    else
        if sym in st.seen_full_params || (sym, indices) in st.seen_indexed_params
            _unsupported("duplicate_prior", "parameter `$(vn)` is sampled more than once")
        end
        push!(st.seen_indexed_params, (sym, indices))
    end

    push!(st.events, _TraceEvent(:assume, sym, indices, right, nothing))
    val = _proxy_for_assume(st, sym, indices, right)
    return val, vi
end

function DynamicPPL.tilde_observe!!(
    ctx::_TraceContext,
    right::DynamicPPL.Submodel,
    left,
    vn,
    template,
    vi::_TraceVarInfo,
)
    _unsupported("submodel", "DynamicPPL submodels (`to_submodel`) are not supported")
end

function DynamicPPL.tilde_observe!!(
    ctx::_TraceContext,
    right::Distributions.Distribution,
    left,
    vn::Union{Nothing, DynamicPPL.VarName},
    template,
    vi::_TraceVarInfo,
)
    # If the model was conditioned via `model | (y = ...,)` on an argument passed as `missing`,
    # resolve the conditioned value from the wrapped child context before validating `left`.
    if vn !== nothing && isdefined(DynamicPPL, :hasconditioned_nested) && DynamicPPL.hasconditioned_nested(ctx.child, vn)
        left = DynamicPPL.getconditioned_nested(ctx.child, vn)
    end
    if left === missing || (left isa AbstractArray && any(ismissing, left))
        _unsupported("missing_observation", "missing observations / imputation are not supported")
    end
    if left isa _SymReal || left isa _SymVec || left isa _SymMat || left isa _SymChol
        _unsupported("transformed_observation", "observing a parameter-dependent expression directly is not supported")
    end
    if left isa Real && !(left isa Bool) && !isfinite(Float64(left))
        _unsupported("non_finite_observation", "non-finite observed value `$(left)` is not supported")
    end
    if left isa AbstractArray && any(x -> x isa Real && !(x isa Bool) && !isfinite(Float64(x)), left)
        _unsupported("non_finite_observation", "non-finite observed array element is not supported")
    end

    if vn === nothing
        sym = Symbol("_obs_", length(ctx.state.events) + 1)
        indices = ()
    else
        sym = DynamicPPL.getsym(vn)
        indices = _extract_vn_indices(vn)
    end
    _validate_var_name(sym)
    push!(ctx.state.events, _TraceEvent(:observe, sym, indices, right, left))
    return left, vi
end

# ============================================================================
# Context Validation & Data Wrapping
# ============================================================================

function _validate_model_context(ctx)
    if ctx isa DynamicPPL.DefaultContext
        return nothing
    elseif isdefined(DynamicPPL, :CondFixContext) && ctx isa DynamicPPL.CondFixContext
        # Allow Condition; reject Fix (which removes prior terms from logjoint)
        if isdefined(DynamicPPL, :Fix) && ctx isa DynamicPPL.CondFixContext{DynamicPPL.Fix}
            _unsupported("fix_context", "`DynamicPPL.fix` context is not supported; use `condition` (`|`) for observations")
        end
        _validate_model_context(DynamicPPL.childcontext(ctx))
    else
        _unsupported("unsupported_context", "DynamicPPL context `$(typeof(ctx))` is not supported")
    end
end

function _wrap_model_args(args::NamedTuple)
    wrapped_vals = Any[]
    raw_map = Dict{Symbol, Any}()
    for k in keys(args)
        v = getfield(args, k)
        raw_map[k] = v
        if v isa AbstractMatrix{<:Real} && !(v isa AbstractMatrix{Bool}) && !(v isa AbstractMatrix{<:Integer})
            push!(wrapped_vals, _SymDataMat(String(k), Matrix{Float64}(v)))
        else
            push!(wrapped_vals, v)
        end
    end
    return NamedTuple{keys(args)}(Tuple(wrapped_vals)), raw_map
end

# ============================================================================
# Distribution Translation (Sound-or-Raise)
# ============================================================================

struct _LoweredDist
    family::String               # canonical .num family name (e.g. "normal", "exponential")
    args::Vector{_SymNode}       # canonical .num arguments
    support::String              # "real", "positive", "unit", "interval(a, b)", "lower(a)", "upper(b)", "simplex[D]", "chol_corr[D]", "int"
    trunc_lo::Union{Nothing, _SymNode}
    trunc_hi::Union{Nothing, _SymNode}
    is_discrete::Bool
    is_categorical::Bool
    cat_k::Int
    event_dim::Union{Nothing, Int} # >0 for multivariate/matrix distributions
end

const _TRUNC_SUPPORTED_FAMILIES = Set{String}([
    "normal", "cauchy", "exponential", "log_normal", "laplace", "weibull",
])

const _POSITIVE_FAMILIES = Set{String}([
    "half_normal", "half_cauchy", "exponential", "gamma", "inv_gamma", "log_normal", "weibull",
])

function _require_positive_const(n::_SymNode, dist_name::String, param_name::String)
    v = _const_float(n)
    if v !== nothing && v <= 0.0
        _unsupported("invalid_dist_param", "$(dist_name) requires positive $(param_name), got $(v)")
    end
end

function _require_unit_const(n::_SymNode, dist_name::String, param_name::String)
    v = _const_float(n)
    if v !== nothing && (v <= 0.0 || v >= 1.0)
        _unsupported("boundary_dist_param", "$(dist_name) constant $(param_name)=$(v) lies on or outside strict interior support (0, 1) required by .num")
    end
end

function _lower_scalar_dist(dist, is_observed::Bool)::_LoweredDist
    # Truncated distributions
    if dist isa Distributions.Truncated || dist isa _SymTruncDist
        inner_raw = dist isa Distributions.Truncated ? dist.untruncated : dist.inner
        lo_raw = dist.lower
        hi_raw = dist.upper
        lo_node = (lo_raw === nothing || (lo_raw isa Real && !(lo_raw isa _SymReal) && isinf(lo_raw) && lo_raw < 0)) ? nothing : _to_node(lo_raw)
        hi_node = (hi_raw === nothing || (hi_raw isa Real && !(hi_raw isa _SymReal) && isinf(hi_raw) && hi_raw > 0)) ? nothing : _to_node(hi_raw)

        # Reject non-finite bounds of wrong sign or lo >= hi
        if lo_raw isa Real && !(lo_raw isa _SymReal) && (isnan(lo_raw) || lo_raw == Inf)
            _unsupported("invalid_truncation", "invalid lower truncation bound $(lo_raw)")
        end
        if hi_raw isa Real && !(hi_raw isa _SymReal) && (isnan(hi_raw) || hi_raw == -Inf)
            _unsupported("invalid_truncation", "invalid upper truncation bound $(hi_raw)")
        end
        if lo_node !== nothing && hi_node !== nothing
            lv = _const_float(lo_node)
            hv = _const_float(hi_node)
            if lv !== nothing && hv !== nothing && lv >= hv
                _unsupported("invalid_truncation", "truncation requires lower < upper, got [$(lv), $(hv)]")
            end
        end

        if inner_raw isa Distributions.Truncated || inner_raw isa _SymTruncDist
            _unsupported(
                "nested_truncation",
                "nested truncated distributions (`truncated(truncated(...))`) are not supported; combine bounds into a single `truncated(d, lo, hi)` call",
            )
        end

        inner = _lower_scalar_dist(inner_raw, is_observed)
        if inner.trunc_lo !== nothing || inner.trunc_hi !== nothing
            _unsupported(
                "nested_truncation",
                "nested truncated distributions are not supported; combine bounds into a single `truncated(d, lo, hi)` call",
            )
        end
        if inner.is_discrete
            _unsupported("truncated_discrete", "truncated discrete distribution `$(inner.family)` is not supported in .num")
        end
        if !(inner.family in _TRUNC_SUPPORTED_FAMILIES)
            _unsupported("truncated_family", "truncation of `$(inner.family)` is not supported in .num")
        end

        # Recognize half_normal(sigma) and half_cauchy(scale) when lower == 0, upper == nothing, loc == 0
        if hi_node === nothing && lo_node !== nothing && _is_zero_node(lo_node)
            if inner.family == "normal" && _is_zero_node(inner.args[1])
                return _LoweredDist("half_normal", [inner.args[2]], "positive", nothing, nothing, false, false, 0, nothing)
            elseif inner.family == "cauchy" && _is_zero_node(inner.args[1])
                return _LoweredDist("half_cauchy", [inner.args[2]], "positive", nothing, nothing, false, false, 0, nothing)
            end
        end

        # If inner family is strictly positive (0, Inf), ignore lower <= 0
        eff_lo = lo_node
        if inner.family in _POSITIVE_FAMILIES && eff_lo !== nothing
            lv = _const_float(eff_lo)
            if lv !== nothing && lv <= 0.0
                eff_lo = nothing
            end
        end

        sup = if eff_lo !== nothing && hi_node !== nothing
            "interval($(_render_expr(eff_lo)), $(_render_expr(hi_node)))"
        elseif eff_lo !== nothing
            "lower($(_render_expr(eff_lo)))"
        elseif hi_node !== nothing
            if inner.family in _POSITIVE_FAMILIES
                "interval(0, $(_render_expr(hi_node)))"
            else
                "upper($(_render_expr(hi_node)))"
            end
        else
            inner.support
        end
        return _LoweredDist(inner.family, inner.args, sup, eff_lo, hi_node, false, false, 0, nothing)
    end

    # Concrete & symbolic univariate families
    if dist isa Distributions.Normal
        p1, p2 = Distributions.params(dist)
        μ, σ = _to_node(p1), _to_node(p2)
        _require_positive_const(σ, "Normal", "σ")
        return _LoweredDist("normal", [μ, σ], "real", nothing, nothing, false, false, 0, nothing)
    elseif dist isa _SymDist && dist.family === :Normal
        μ, σ = dist.args[1], dist.args[2]
        _require_positive_const(σ, "Normal", "σ")
        return _LoweredDist("normal", [μ, σ], "real", nothing, nothing, false, false, 0, nothing)

    elseif dist isa Distributions.TDist
        (p1,) = Distributions.params(dist)
        ν = _to_node(p1)
        _require_positive_const(ν, "TDist", "ν")
        return _LoweredDist("student_t", [ν, _SymLit(0.0), _SymLit(1.0)], "real", nothing, nothing, false, false, 0, nothing)
    elseif dist isa _SymDist && dist.family === :TDist
        ν = dist.args[1]
        _require_positive_const(ν, "TDist", "ν")
        return _LoweredDist("student_t", [ν, _SymLit(0.0), _SymLit(1.0)], "real", nothing, nothing, false, false, 0, nothing)

    elseif dist isa Distributions.LocationScale
        p1, p2, ρ = Distributions.params(dist)
        μ, σ = _to_node(p1), _to_node(p2)
        _require_positive_const(σ, "LocationScale", "σ")
        if ρ isa Distributions.TDist
            (nu_val,) = Distributions.params(ρ)
            ν = _to_node(nu_val)
            _require_positive_const(ν, "TDist", "ν")
            return _LoweredDist("student_t", [ν, μ, σ], "real", nothing, nothing, false, false, 0, nothing)
        else
            _unsupported("location_scale", "LocationScale over `$(typeof(ρ))` is not supported (supported: TDist)")
        end
    elseif dist isa _SymDist && dist.family === :LocationScale
        μ, σ, ρ = dist.args[1], dist.args[2], dist.args[3]
        _require_positive_const(σ, "LocationScale", "σ")
        if ρ isa Distributions.TDist
            (nu_val,) = Distributions.params(ρ)
            ν = _to_node(nu_val)
            _require_positive_const(ν, "TDist", "ν")
            return _LoweredDist("student_t", [ν, μ, σ], "real", nothing, nothing, false, false, 0, nothing)
        elseif ρ isa _SymDist && ρ.family === :TDist
            ν = ρ.args[1]
            _require_positive_const(ν, "TDist", "ν")
            return _LoweredDist("student_t", [ν, μ, σ], "real", nothing, nothing, false, false, 0, nothing)
        else
            _unsupported("location_scale", "LocationScale over `$(typeof(ρ))` is not supported (supported: TDist)")
        end

    elseif dist isa Distributions.Exponential
        (p1,) = Distributions.params(dist)
        θ = _to_node(p1)
        _require_positive_const(θ, "Exponential", "scale θ")
        # Distributions.Exponential(θ) uses SCALE θ; .num exponential(rate) uses RATE = 1/θ!
        rate = _SymBinary(:/, _SymLit(1.0), θ)
        return _LoweredDist("exponential", [rate], "positive", nothing, nothing, false, false, 0, nothing)
    elseif dist isa _SymDist && dist.family === :Exponential
        θ = dist.args[1]
        _require_positive_const(θ, "Exponential", "scale θ")
        rate = _SymBinary(:/, _SymLit(1.0), θ)
        return _LoweredDist("exponential", [rate], "positive", nothing, nothing, false, false, 0, nothing)

    elseif dist isa Distributions.Gamma
        p1, p2 = Distributions.params(dist)
        α, θ = _to_node(p1), _to_node(p2)
        _require_positive_const(α, "Gamma", "shape α")
        _require_positive_const(θ, "Gamma", "scale θ")
        # Distributions.Gamma(α, θ) uses (shape, scale); .num gamma(α, β) uses (shape, rate = 1/θ)!
        rate = _SymBinary(:/, _SymLit(1.0), θ)
        return _LoweredDist("gamma", [α, rate], "positive", nothing, nothing, false, false, 0, nothing)
    elseif dist isa _SymDist && dist.family === :Gamma
        α, θ = dist.args[1], dist.args[2]
        _require_positive_const(α, "Gamma", "shape α")
        _require_positive_const(θ, "Gamma", "scale θ")
        rate = _SymBinary(:/, _SymLit(1.0), θ)
        return _LoweredDist("gamma", [α, rate], "positive", nothing, nothing, false, false, 0, nothing)

    elseif dist isa Distributions.InverseGamma
        p1, p2 = Distributions.params(dist)
        α, θ = _to_node(p1), _to_node(p2)
        _require_positive_const(α, "InverseGamma", "shape α")
        _require_positive_const(θ, "InverseGamma", "scale θ")
        return _LoweredDist("inv_gamma", [α, θ], "positive", nothing, nothing, false, false, 0, nothing)
    elseif dist isa _SymDist && dist.family === :InverseGamma
        α, θ = dist.args[1], dist.args[2]
        _require_positive_const(α, "InverseGamma", "shape α")
        _require_positive_const(θ, "InverseGamma", "scale θ")
        return _LoweredDist("inv_gamma", [α, θ], "positive", nothing, nothing, false, false, 0, nothing)

    elseif dist isa Distributions.Beta
        p1, p2 = Distributions.params(dist)
        α, β = _to_node(p1), _to_node(p2)
        _require_positive_const(α, "Beta", "α")
        _require_positive_const(β, "Beta", "β")
        return _LoweredDist("beta", [α, β], "unit", nothing, nothing, false, false, 0, nothing)
    elseif dist isa _SymDist && dist.family === :Beta
        α, β = dist.args[1], dist.args[2]
        _require_positive_const(α, "Beta", "α")
        _require_positive_const(β, "Beta", "β")
        return _LoweredDist("beta", [α, β], "unit", nothing, nothing, false, false, 0, nothing)

    elseif dist isa Distributions.Uniform
        p1, p2 = Distributions.params(dist)
        a, b = _to_node(p1), _to_node(p2)
        av, bv = _const_float(a), _const_float(b)
        if av !== nothing && bv !== nothing && av >= bv
            _unsupported("invalid_uniform", "Uniform requires a < b, got [$(av), $(bv)]")
        end
        return _LoweredDist("uniform", [a, b], "interval($(_render_expr(a)), $(_render_expr(b)))", nothing, nothing, false, false, 0, nothing)
    elseif dist isa _SymDist && dist.family === :Uniform
        a, b = dist.args[1], dist.args[2]
        return _LoweredDist("uniform", [a, b], "interval($(_render_expr(a)), $(_render_expr(b)))", nothing, nothing, false, false, 0, nothing)

    elseif dist isa Distributions.Cauchy
        p1, p2 = Distributions.params(dist)
        μ, σ = _to_node(p1), _to_node(p2)
        _require_positive_const(σ, "Cauchy", "σ")
        return _LoweredDist("cauchy", [μ, σ], "real", nothing, nothing, false, false, 0, nothing)
    elseif dist isa _SymDist && dist.family === :Cauchy
        μ, σ = dist.args[1], dist.args[2]
        _require_positive_const(σ, "Cauchy", "σ")
        return _LoweredDist("cauchy", [μ, σ], "real", nothing, nothing, false, false, 0, nothing)

    elseif dist isa Distributions.LogNormal
        p1, p2 = Distributions.params(dist)
        μ, σ = _to_node(p1), _to_node(p2)
        _require_positive_const(σ, "LogNormal", "σ")
        return _LoweredDist("log_normal", [μ, σ], "positive", nothing, nothing, false, false, 0, nothing)
    elseif dist isa _SymDist && dist.family === :LogNormal
        μ, σ = dist.args[1], dist.args[2]
        _require_positive_const(σ, "LogNormal", "σ")
        return _LoweredDist("log_normal", [μ, σ], "positive", nothing, nothing, false, false, 0, nothing)

    elseif dist isa Distributions.Laplace
        p1, p2 = Distributions.params(dist)
        μ, θ = _to_node(p1), _to_node(p2)
        _require_positive_const(θ, "Laplace", "scale θ")
        return _LoweredDist("laplace", [μ, θ], "real", nothing, nothing, false, false, 0, nothing)
    elseif dist isa _SymDist && dist.family === :Laplace
        μ, θ = dist.args[1], dist.args[2]
        _require_positive_const(θ, "Laplace", "scale θ")
        return _LoweredDist("laplace", [μ, θ], "real", nothing, nothing, false, false, 0, nothing)

    elseif dist isa Distributions.Weibull
        p1, p2 = Distributions.params(dist)
        α, θ = _to_node(p1), _to_node(p2)
        _require_positive_const(α, "Weibull", "shape α")
        _require_positive_const(θ, "Weibull", "scale θ")
        return _LoweredDist("weibull", [α, θ], "positive", nothing, nothing, false, false, 0, nothing)
    elseif dist isa _SymDist && dist.family === :Weibull
        α, θ = dist.args[1], dist.args[2]
        _require_positive_const(α, "Weibull", "shape α")
        _require_positive_const(θ, "Weibull", "scale θ")
        return _LoweredDist("weibull", [α, θ], "positive", nothing, nothing, false, false, 0, nothing)

    # Discrete likelihood families
    elseif dist isa Distributions.Bernoulli || (dist isa _SymDist && dist.family === :Bernoulli)
        is_observed || _unsupported("discrete_latent", "discrete latent parameter with `Bernoulli` is not supported")
        p = dist isa Distributions.Bernoulli ? _to_node(dist.p) : dist.args[1]
        if p isa _SymUnary && p.op === :sigmoid
            return _LoweredDist("bernoulli_logit", [p.arg], "int", nothing, nothing, true, false, 0, nothing)
        end
        _require_unit_const(p, "Bernoulli", "p")
        return _LoweredDist("bernoulli", [p], "int", nothing, nothing, true, false, 0, nothing)

    elseif dist isa Distributions.Binomial || (dist isa _SymDist && dist.family === :Binomial)
        is_observed || _unsupported("discrete_latent", "discrete latent parameter with `Binomial` is not supported")
        n_node = dist isa Distributions.Binomial ? _SymIntLit(Int(dist.n)) : dist.args[1]
        p = dist isa Distributions.Binomial ? _to_node(dist.p) : dist.args[2]
        if !(n_node isa _SymIntLit)
            _unsupported("binomial_symbolic_n", "Binomial trial count `n` must be data/constant integer")
        end
        n_node.val >= 0 || _unsupported("invalid_dist_param", "Binomial requires n >= 0")
        if p isa _SymUnary && p.op === :sigmoid
            return _LoweredDist("binomial_logit", [n_node, p.arg], "int", nothing, nothing, true, false, 0, nothing)
        end
        _require_unit_const(p, "Binomial", "p")
        return _LoweredDist("binomial", [n_node, p], "int", nothing, nothing, true, false, 0, nothing)

    elseif dist isa Distributions.Poisson || (dist isa _SymDist && dist.family === :Poisson)
        is_observed || _unsupported("discrete_latent", "discrete latent parameter with `Poisson` is not supported")
        λ = dist isa Distributions.Poisson ? _to_node(dist.λ) : dist.args[1]
        if λ isa _SymUnary && λ.op === :exp
            return _LoweredDist("poisson_log", [λ.arg], "int", nothing, nothing, true, false, 0, nothing)
        end
        _require_positive_const(λ, "Poisson", "λ")
        return _LoweredDist("poisson", [λ], "int", nothing, nothing, true, false, 0, nothing)

    elseif dist isa Distributions.Categorical
        is_observed || _unsupported("discrete_latent", "discrete latent parameter with `Categorical` is not supported")
        probs = Float64[Float64(x) for x in dist.p]
        all(>(0.0), probs) || _unsupported("boundary_dist_param", "Categorical requires strictly positive probabilities in .num")
        p_node = _SymDataRef("", probs, ())
        return _LoweredDist("categorical", [p_node], "int", nothing, nothing, true, true, length(probs), nothing)
    elseif dist isa _SymDist && dist.family === :Categorical
        is_observed || _unsupported("discrete_latent", "discrete latent parameter with `Categorical` is not supported")
        return _LoweredDist("categorical", [dist.args[1]], "int", nothing, nothing, true, true, dist.args[2], nothing)

    else
        _unsupported("unsupported_distribution", "distribution `$(typeof(dist))` is not supported in .num")
    end
end

# ============================================================================
# Expression Rendering (Exact Precedence Parenthesization)
# ============================================================================

const _PREC_ADD = 7
const _PREC_MUL = 9
const _PREC_MATMUL = 11
const _PREC_NEG = 13
const _PREC_POW = 15
const _PREC_ATOM = 100

function _fmt_float(v::Float64)::String
    isfinite(v) || _unsupported("non_finite_constant", "non-finite value $(v)")
    if isinteger(v) && abs(v) < 1e15
        return string(Int(v))
    end
    return repr(v)
end

function _render_expr(node::_SymNode, min_prec::Int = 0)::String
    text, prec = _render_with_prec(node)
    return prec < min_prec ? "($(text))" : text
end

function _render_with_prec(node::_SymNode)::Tuple{String, Int}
    if node isa _SymLit
        s = _fmt_float(node.val)
        return (s, startswith(s, "-") ? _PREC_NEG : _PREC_ATOM)
    elseif node isa _SymIntLit
        s = string(node.val)
        return (s, node.val < 0 ? _PREC_NEG : _PREC_ATOM)
    elseif node isa _SymVar
        return (node.name, _PREC_ATOM)
    elseif node isa _SymPlateVar
        return (node.name, _PREC_ATOM)
    elseif node isa _SymDataRef
        isempty(node.name) && _unsupported("unbound_data_ref", "internal error: unnamed data reference during emission")
        return (node.name, _PREC_ATOM)
    elseif node isa _SymIdx
        base_s = _render_expr(node.base, _PREC_ATOM)
        idx_strs = String[]
        for ix in node.indices
            if ix isa _SymNode
                push!(idx_strs, _render_expr(ix, 0))
            elseif ix isa Integer
                # Concrete 1-based Julia index -> 0-based .num index
                push!(idx_strs, string(Int(ix) - 1))
            else
                _unsupported("unsupported_index", "unsupported index $(ix)")
            end
        end
        return ("$(base_s)[$(join(idx_strs, ", "))]", _PREC_ATOM)
    elseif node isa _SymUnary
        if node.op === :neg
            return ("-$(_render_expr(node.arg, _PREC_NEG + 1))", _PREC_NEG)
        else
            return ("$(node.op)($(_render_expr(node.arg, 0)))", _PREC_ATOM)
        end
    elseif node isa _SymBinary
        if node.op === :matmul
            l = _render_expr(node.lhs, _PREC_MATMUL)
            r = _render_expr(node.rhs, _PREC_MATMUL + 1)
            return ("$(l) @ $(r)", _PREC_MATMUL)
        elseif node.op === :^
            l = _render_expr(node.lhs, _PREC_POW + 1)
            r = _render_expr(node.rhs, _PREC_NEG)
            return ("$(l) ^ $(r)", _PREC_POW)
        elseif node.op === :+ || node.op === :-
            l = _render_expr(node.lhs, _PREC_ADD)
            r = _render_expr(node.rhs, _PREC_ADD + 1)
            return ("$(l) $(node.op) $(r)", _PREC_ADD)
        elseif node.op === :* || node.op === :/
            l = _render_expr(node.lhs, _PREC_MUL)
            r = _render_expr(node.rhs, _PREC_MUL + 1)
            return ("$(l) $(node.op) $(r)", _PREC_MUL)
        else
            _unsupported("binary_op", "unsupported binary op $(node.op)")
        end
    elseif node isa _SymCall
        arg_strs = String[_render_expr(a, 0) for a in node.args]
        return ("$(node.fn)($(join(arg_strs, ", ")))", _PREC_ATOM)
    else
        _unsupported("expr_node", "unsupported expression node $(typeof(node))")
    end
end

# ============================================================================
# Emission Builder (Dims, Data Declarations, Plate Unification, `.num` Printer)
# ============================================================================

mutable struct _EmitBuilder
    dims_order::Vector{String}
    dim_sizes::Dict{String, Int}
    seq_dims::Set{String}
    data_order::Vector{String}
    data_types::Dict{String, String}      # name -> ".num type" e.g. "real[N]"
    data_values::Dict{String, Any}        # name -> Julia value (0-based for index/categorical)
    body_lines::Vector{String}
    param_names::Vector{String}
    warnings::Vector{String}
    categorical_obs::Set{String}
    raw_args::Dict{Symbol, Any}
    param_dims::Dict{Symbol, Tuple{Vararg{String}}}
    anon_counter::Int
end

function _EmitBuilder(st::_TraceState)
    b = _EmitBuilder(
        String[],
        Dict{String, Int}(),
        Set{String}(),
        String[],
        Dict{String, String}(),
        Dict{String, Any}(),
        String[],
        String[],
        String[],
        Set{String}(),
        st.data_args,
        st.param_dims,
        0,
    )
    for (d, sz) in sort!(collect(st.dim_sizes); by = first)
        _register_dim!(b, d, sz)
    end
    return b
end

function _register_dim!(b::_EmitBuilder, name::String, sz::Int)::String
    if haskey(b.dim_sizes, name)
        b.dim_sizes[name] == sz || _unsupported("dim_mismatch", "dimension `$(name)` size mismatch: $(b.dim_sizes[name]) vs $(sz)")
        return name
    end
    push!(b.dims_order, name)
    b.dim_sizes[name] = sz
    return name
end

function _fresh_dim!(b::_EmitBuilder, hint::AbstractString, sz::Int)::String
    sz >= 1 || _unsupported("zero_dim", "dimension `$(hint)` has non-positive size $(sz)")
    base = uppercasefirst(replace(String(hint), r"[^A-Za-z0-9_]" => "_"))
    if isempty(base) || !isletter(first(base))
        base = "D_" * base
    end
    if lowercase(base) in _NUM_KEYWORDS
        base = "Dim_" * base
    end
    cand = base
    i = 2
    while haskey(b.dim_sizes, cand)
        cand = "$(base)_$(i)"
        i += 1
    end
    return _register_dim!(b, cand, sz)
end

function _data_values_identical(a, c)::Bool
    typeof(a) === typeof(c) || return false
    if a isa AbstractArray
        size(a) == size(c) || return false
        for (x, y) in zip(a, c)
            x === y || return false
        end
        return true
    else
        return a === c
    end
end

function _register_data!(b::_EmitBuilder, name::String, ty::String, val)::String
    if haskey(b.data_types, name)
        if b.data_types[name] == ty && _data_values_identical(b.data_values[name], val)
            return name
        end
        # Disambiguate when same raw name is reused under a different dim identity or value
        new_name = _fresh_data_name!(b, name)
        push!(b.data_order, new_name)
        b.data_types[new_name] = ty
        b.data_values[new_name] = val
        return new_name
    end
    push!(b.data_order, name)
    b.data_types[name] = ty
    b.data_values[name] = val
    return name
end

function _match_arg_name(b::_EmitBuilder, vals::AbstractArray)::Union{Nothing, String}
    for (k, v) in b.raw_args
        if v isa AbstractArray && size(v) == size(vals)
            same = true
            for (a, c) in zip(v, vals)
                if !(a isa Real && c isa Real && Float64(a) == Float64(c))
                    same = false
                    break
                end
            end
            if same
                s = String(k)
                if !(s in _NUM_KEYWORDS)
                    return s
                end
            end
        end
    end
    return nothing
end

function _fresh_data_name!(b::_EmitBuilder, prefix::String)::String
    b.anon_counter += 1
    cand = "$(prefix)_$(b.anon_counter)"
    while haskey(b.data_types, cand) || haskey(b.param_dims, Symbol(cand)) || cand in _NUM_KEYWORDS
        b.anon_counter += 1
        cand = "$(prefix)_$(b.anon_counter)"
    end
    return cand
end

# Resolve any `_SymDataRef` inside a standalone (non-plated) expression into named data vars
function _resolve_data_refs!(b::_EmitBuilder, node::_SymNode, expected_dims::Tuple{Vararg{String}} = ())::_SymNode
    if node isa _SymDataRef
        vals = node.values
        if vals isa AbstractVector{<:Real}
            dim = length(expected_dims) == 1 ? expected_dims[1] : _fresh_dim!(b, isempty(node.name) ? "D_vec" : "D_$(node.name)", length(vals))
            dname = isempty(node.name) ? something(_match_arg_name(b, vals), _fresh_data_name!(b, "data_vec")) : node.name
            dname = _register_data!(b, dname, "real[$(dim)]", Float64[Float64(x) for x in vals])
            return _SymVar(dname, (dim,))
        elseif vals isa AbstractMatrix{<:Real}
            r, c = size(vals)
            d1 = length(expected_dims) >= 1 ? expected_dims[1] : _fresh_dim!(b, isempty(node.name) ? "R" : "R_$(node.name)", r)
            d2 = length(expected_dims) >= 2 ? expected_dims[2] : _fresh_dim!(b, isempty(node.name) ? "C" : "C_$(node.name)", c)
            dname = isempty(node.name) ? something(_match_arg_name(b, vals), _fresh_data_name!(b, "data_mat")) : node.name
            dname = _register_data!(b, dname, "real[$(d1), $(d2)]", Matrix{Float64}(vals))
            return _SymVar(dname, (d1, d2))
        else
            _unsupported("data_ref", "unsupported data reference value $(typeof(vals))")
        end
    elseif node isa _SymUnary
        return _SymUnary(node.op, _resolve_data_refs!(b, node.arg))
    elseif node isa _SymBinary
        if node.op === :matmul && node.lhs isa _SymDataRef && node.rhs isa _SymVar && length(node.rhs.dims) == 1
            col_dim = node.rhs.dims[1]
            r = size(node.lhs.values, 1)
            row_dim = length(expected_dims) == 1 ? expected_dims[1] : _fresh_dim!(b, isempty(node.lhs.name) ? "N" : "N_$(node.lhs.name)", r)
            lhs_res = _resolve_data_refs!(b, node.lhs, (row_dim, col_dim))
            return _SymBinary(:matmul, lhs_res, node.rhs)
        end
        return _SymBinary(node.op, _resolve_data_refs!(b, node.lhs), _resolve_data_refs!(b, node.rhs))
    elseif node isa _SymIdx
        if node.base isa _SymVar
            pdims = isempty(node.base.dims) ? get(b.param_dims, Symbol(node.base.name), ()) : node.base.dims
            for (ax, ix) in enumerate(node.indices)
                if ix isa Integer && ax <= length(pdims)
                    # Literal integer indexing along axis `ax` requires `seq` dim in `.num`
                    push!(b.seq_dims, pdims[ax])
                end
            end
        end
        return _SymIdx(_resolve_data_refs!(b, node.base), node.indices)
    elseif node isa _SymCall
        if node.fn === :dot && length(node.args) == 2
            a1, a2 = node.args
            if a1 isa _SymDataRef && a2 isa _SymVar && length(a2.dims) == 1
                return _SymCall(:dot, (_resolve_data_refs!(b, a1, a2.dims), a2))
            elseif a2 isa _SymDataRef && a1 isa _SymVar && length(a1.dims) == 1
                return _SymCall(:dot, (a1, _resolve_data_refs!(b, a2, a1.dims)))
            end
        end
        return _SymCall(node.fn, Tuple(_resolve_data_refs!(b, a) for a in node.args))
    else
        return node
    end
end

# Structural unification of N expressions across `plate idx_var in plate_dim` (1..N)
function _unify_plate_exprs!(
    b::_EmitBuilder,
    nodes::Vector{_SymNode},
    plate_var::String,
    plate_dim::String,
)::_SymNode
    n = length(nodes)
    first_node = nodes[1]

    # Case 1: All nodes are identical constants or identical scalar vars
    if all(x -> x == first_node, nodes)
        return _resolve_data_refs!(b, first_node)
    end

    # Case 2: All numeric literals (real or int) varying across i = 1..n -> bind real[plate_dim] or int[plate_dim]!
    if all(x -> x isa _SymIntLit, nodes)
        vals = Int[x.val for x in nodes]
        dname = something(_match_arg_name(b, vals), _fresh_data_name!(b, "data_int"))
        dname = _register_data!(b, dname, "int[$(plate_dim)]", vals)
        return _SymIdx(_SymVar(dname, (plate_dim,)), (_SymPlateVar(plate_var),))
    end
    if all(x -> x isa _SymLit || x isa _SymIntLit, nodes)
        vals = Float64[_const_float(x) for x in nodes]
        dname = something(_match_arg_name(b, vals), _fresh_data_name!(b, "data_x"))
        dname = _register_data!(b, dname, "real[$(plate_dim)]", vals)
        return _SymIdx(_SymVar(dname, (plate_dim,)), (_SymPlateVar(plate_var),))
    end

    # Case 3: Indexing into a matrix-vector multiply `(X @ beta)[i]` -> `X[i] @ beta`
    if all(x -> x isa _SymIdx && x.base isa _SymBinary && x.base.op === :matmul && length(x.indices) == 1 && x.indices[1] isa Integer, nodes)
        idxs = Int[x.indices[1] for x in nodes]
        lhs0 = first_node.base.lhs
        rhs0 = first_node.base.rhs
        if idxs == collect(1:n) && all(x -> x.base.lhs == lhs0 && x.base.rhs == rhs0, nodes) &&
           lhs0 isa _SymDataRef && rhs0 isa _SymVar && length(rhs0.dims) == 1
            col_dim = rhs0.dims[1]
            mat_var = _resolve_data_refs!(b, lhs0, (plate_dim, col_dim))
            return _SymBinary(:matmul, _SymIdx(mat_var, (_SymPlateVar(plate_var),)), rhs0)
        end
    end

    # Case 4: `X[i, :] @ beta` directly (from `dot(X[i, :], beta)`)
    if all(x -> x isa _SymBinary && x.op === :matmul && x.lhs isa _SymIdx && x.lhs.base isa _SymDataRef && length(x.lhs.indices) == 1 && x.lhs.indices[1] isa Integer, nodes)
        idxs = Int[x.lhs.indices[1] for x in nodes]
        mat0 = first_node.lhs.base
        rhs0 = first_node.rhs
        if idxs == collect(1:n) && all(x -> x.lhs.base == mat0 && x.rhs == rhs0, nodes) &&
           rhs0 isa _SymVar && length(rhs0.dims) == 1
            col_dim = rhs0.dims[1]
            mat_var = _resolve_data_refs!(b, mat0, (plate_dim, col_dim))
            return _SymBinary(:matmul, _SymIdx(mat_var, (_SymPlateVar(plate_var),)), rhs0)
        end
    end

    # Case 5: Indexing into a vector parameter `theta[g_i]`
    if all(x -> x isa _SymIdx && x.base isa _SymVar && length(x.indices) == 1 && x.indices[1] isa Integer, nodes)
        base_name = first_node.base.name
        if all(x -> x.base.name == base_name, nodes)
            idxs = Int[x.indices[1] for x in nodes]
            param_dim_tuple = get(b.param_dims, Symbol(base_name), first_node.base.dims)
            if isempty(param_dim_tuple)
                _unsupported("unknown_param_dim", "cannot infer dimension of indexed parameter `$(base_name)`")
            end
            pdim = param_dim_tuple[1]
            plen = b.dim_sizes[pdim]
            if idxs == collect(1:n) && plen == n && pdim == plate_dim
                return _SymIdx(_SymVar(base_name, (pdim,)), (_SymPlateVar(plate_var),))
            end
            # General group-index map `g[i]` (1-based Julia -> 0-based `.num` `index[pdim][plate_dim]`)
            all(k -> 1 <= k <= plen, idxs) ||
                _unsupported("index_out_of_bounds", "index into `$(base_name)` out of bounds 1:$(plen)")
            idx_name = something(_match_arg_name(b, idxs), _fresh_data_name!(b, "idx_$(base_name)"))
            zero_based = Int[k - 1 for k in idxs]
            idx_name = _register_data!(b, idx_name, "index[$(pdim)][$(plate_dim)]", zero_based)
            push!(b.warnings, "shifted 1-based index `$(idx_name)` to 0-based `index[$(pdim)][$(plate_dim)]`")
            return _SymIdx(
                _SymVar(base_name, (pdim,)),
                (_SymIdx(_SymVar(idx_name, (plate_dim,)), (_SymPlateVar(plate_var),)),),
            )
        end
    end

    # Case 6: Recursive unary / binary / call unification
    if all(x -> x isa _SymUnary && x.op === first_node.op, nodes)
        arg_u = _unify_plate_exprs!(b, _SymNode[x.arg for x in nodes], plate_var, plate_dim)
        return _SymUnary(first_node.op, arg_u)
    end

    if all(x -> x isa _SymBinary && x.op === first_node.op, nodes)
        lhs_u = _unify_plate_exprs!(b, _SymNode[x.lhs for x in nodes], plate_var, plate_dim)
        rhs_u = _unify_plate_exprs!(b, _SymNode[x.rhs for x in nodes], plate_var, plate_dim)
        return _SymBinary(first_node.op, lhs_u, rhs_u)
    end

    if all(x -> x isa _SymCall && x.fn === first_node.fn && length(x.args) == length(first_node.args), nodes)
        unified_args = _SymNode[]
        for k in 1:length(first_node.args)
            push!(unified_args, _unify_plate_exprs!(b, _SymNode[x.args[k] for x in nodes], plate_var, plate_dim))
        end
        return _SymCall(first_node.fn, Tuple(unified_args))
    end

    _unsupported("heterogeneous_plate_expression", "loop iterations have incompatible expression structure across plate `$(plate_dim)`")
end

function _format_dist_call(family::String, args::Vector{_SymNode}, trunc_lo, trunc_hi)::String
    arg_s = join([_render_expr(a, 0) for a in args], ", ")
    base = "$(family)($(arg_s))"
    if trunc_lo !== nothing || trunc_hi !== nothing
        lo_s = trunc_lo === nothing ? "_" : _render_expr(trunc_lo, 0)
        hi_s = trunc_hi === nothing ? "_" : _render_expr(trunc_hi, 0)
        return "$(base) | trunc($(lo_s), $(hi_s))"
    end
    return base
end

# ============================================================================
# High-Level Event Lowering (Scalar, Multivariate, filldist, arraydist, Plates)
# ============================================================================

function _emit_mv_normal!(
    b::_EmitBuilder,
    kind::Symbol,
    name::String,
    dim_name::String,
    mean_spec,
    cov_spec,
    obs_val,
)
    d = b.dim_sizes[dim_name]

    # Scalar-std `MvNormal(μ, σ)` MUST enforce `σ > 0` directly (never square `σ` into `σ^2`,
    # which would silently accept negative `σ`!). Emit plated univariate `normal(μ_i, σ)`.
    if cov_spec[1] === :std_scalar
        pvar = "i"
        sigma_node = _resolve_data_refs!(b, cov_spec[2])
        _require_positive_const(sigma_node, "MvNormal", "std σ")
        mu_i = if mean_spec[1] === :zero
            _SymLit(0.0)
        elseif mean_spec[1] === :vec_node
            mv = _resolve_data_refs!(b, mean_spec[2], (dim_name,))
            _SymIdx(mv, (_SymPlateVar(pvar),))
        elseif mean_spec[1] === :const_vec
            vals = mean_spec[2]
            if all(==(vals[1]), vals)
                _SymLit(vals[1])
            else
                mname = something(_match_arg_name(b, vals), _fresh_data_name!(b, "mu_$(name)"))
                mname = _register_data!(b, mname, "real[$(dim_name)]", vals)
                _SymIdx(_SymVar(mname, (dim_name,)), (_SymPlateVar(pvar),))
            end
        elseif mean_spec[1] === :elem_nodes
            _unify_plate_exprs!(b, mean_spec[2], pvar, dim_name)
        else
            _unsupported("mvnormal_mean", "unsupported MvNormal mean specification")
        end

        if kind === :assume
            push!(b.param_names, name)
            push!(b.body_lines, "    plate $(pvar) in $(dim_name) {")
            push!(b.body_lines, "        $(name)[$(pvar)]: real ~ normal($(_render_expr(mu_i)), $(_render_expr(sigma_node)))")
            push!(b.body_lines, "    }")
        else
            obs_vec = Float64[Float64(x) for x in obs_val]
            dname = _register_data!(b, name, "real[$(dim_name)]", obs_vec)
            push!(b.body_lines, "    plate $(pvar) in $(dim_name) {")
            push!(b.body_lines, "        observe $(dname)[$(pvar)] ~ normal($(_render_expr(mu_i)), $(_render_expr(sigma_node)))")
            push!(b.body_lines, "    }")
        end
        return
    end

    # Build mean expression
    mu_node = if mean_spec[1] === :zero
        _SymCall(:zeros, (_SymVar(dim_name, ()),))
    elseif mean_spec[1] === :vec_node
        _resolve_data_refs!(b, mean_spec[2], (dim_name,))
    elseif mean_spec[1] === :const_vec
        vals = mean_spec[2]
        if all(==(vals[1]), vals)
            if vals[1] == 0.0
                _SymCall(:zeros, (_SymVar(dim_name, ()),))
            else
                _SymCall(:expand, (_SymLit(vals[1]), _SymVar(dim_name, ())))
            end
        else
            mname = something(_match_arg_name(b, vals), _fresh_data_name!(b, "mu_$(name)"))
            mname = _register_data!(b, mname, "real[$(dim_name)]", vals)
            _SymVar(mname, (dim_name,))
        end
    elseif mean_spec[1] === :elem_nodes
        # Vector of elementwise symbolic expressions -> unify if possible, or check if `alpha .+ X * beta`
        nodes = mean_spec[2]
        # Special check: if cov is diagonal scalar/const, we can emit a plate over elementwise normals!
        if cov_spec[1] === :diag_scalar || cov_spec[1] === :diag_const
            pvar = "i"
            mu_i = _unify_plate_exprs!(b, nodes, pvar, dim_name)
            sigma_i = if cov_spec[1] === :diag_scalar
                vnode = _resolve_data_refs!(b, cov_spec[2])
                _require_positive_const(vnode, "MvNormal", "variance")
                _SymUnary(:sqrt, vnode)
            else
                all(>(0.0), cov_spec[2]) || _unsupported("invalid_dist_param", "MvNormal diagonal variances must be > 0")
                stds = Float64[sqrt(x) for x in cov_spec[2]]
                if all(==(stds[1]), stds)
                    _SymLit(stds[1])
                else
                    sname = _register_data!(b, _fresh_data_name!(b, "sd_$(name)"), "real[$(dim_name)]", stds)
                    _SymIdx(_SymVar(sname, (dim_name,)), (_SymPlateVar(pvar),))
                end
            end
            if kind === :assume
                push!(b.param_names, name)
                push!(b.body_lines, "    plate $(pvar) in $(dim_name) {")
                push!(b.body_lines, "        $(name)[$(pvar)]: real ~ normal($(_render_expr(mu_i)), $(_render_expr(sigma_i)))")
                push!(b.body_lines, "    }")
            else
                obs_vec = Float64[Float64(x) for x in obs_val]
                dname = _register_data!(b, name, "real[$(dim_name)]", obs_vec)
                push!(b.body_lines, "    plate $(pvar) in $(dim_name) {")
                push!(b.body_lines, "        observe $(dname)[$(pvar)] ~ normal($(_render_expr(mu_i)), $(_render_expr(sigma_i)))")
                push!(b.body_lines, "    }")
            end
            return
        else
            _unsupported("mvnormal_elem_mean_dense", "MvNormal with elementwise symbolic mean vector and dense covariance is not supported")
        end
    else
        _unsupported("mvnormal_mean", "unsupported MvNormal mean specification")
    end

    # Build covariance LinOp expression
    cov_node = if cov_spec[1] === :diag_scalar
        vnode = _resolve_data_refs!(b, cov_spec[2])
        _require_positive_const(vnode, "MvNormal", "variance")
        _SymCall(:diag, (vnode, _SymVar(dim_name, ())))
    elseif cov_spec[1] === :diag_const
        vars = cov_spec[2]
        all(>(0.0), vars) || _unsupported("invalid_dist_param", "MvNormal diagonal variances must be > 0")
        vname = _register_data!(b, _fresh_data_name!(b, "var_$(name)"), "real[$(dim_name)]", vars)
        _SymCall(:diag, (_SymVar(vname, (dim_name,)),))
    elseif cov_spec[1] === :diag_vec
        vnode = _resolve_data_refs!(b, cov_spec[2], (dim_name,))
        _SymCall(:diag, (vnode,))
    elseif cov_spec[1] === :dense_const
        mat = cov_spec[2]
        issymmetric(mat) || _unsupported("mvnormal_nonsym", "MvNormal covariance matrix must be symmetric")
        isposdef(mat) || _unsupported("mvnormal_nonpd", "MvNormal covariance matrix must be positive definite")
        cname = something(_match_arg_name(b, mat), _fresh_data_name!(b, "cov_$(name)"))
        cname = _register_data!(b, cname, "real[$(dim_name), $(dim_name)]", mat)
        _SymCall(:dense, (_SymVar(cname, (dim_name, dim_name)),))
    else
        _unsupported("mvnormal_cov", "unsupported MvNormal covariance specification $(cov_spec[1])")
    end

    dist_str = "mv_normal($(_render_expr(mu_node)), $(_render_expr(cov_node)))"
    if kind === :assume
        push!(b.param_names, name)
        push!(b.body_lines, "    $(name): real[$(dim_name)] ~ $(dist_str)")
    else
        obs_vec = Float64[Float64(x) for x in obs_val]
        dname = _register_data!(b, name, "real[$(dim_name)]", obs_vec)
        push!(b.body_lines, "    observe $(dname) ~ $(dist_str)")
    end
end

function _extract_concrete_mvnormal(dist::Distributions.AbstractMvNormal)
    if dist isa Distributions.MvNormalCanon
        _unsupported("mvnormal_canon", "`MvNormalCanon` is not supported; use `MvNormal(μ, Σ)`")
    end
    hasproperty(dist, :Σ) || _unsupported("unsupported_mvnormal", "unsupported AbstractMvNormal subtype `$(typeof(dist))`")
    d = length(dist)
    mu_raw = Distributions.mean(dist)
    mean_spec = if all(==(0.0), mu_raw)
        (:zero, nothing, d)
    else
        (:const_vec, Float64[Float64(x) for x in mu_raw], d)
    end
    Σ = dist.Σ
    cov_spec = if Σ isa Distributions.PDMats.ScalMat
        (:diag_scalar, _SymLit(Float64(Σ.value)))
    elseif Σ isa Distributions.PDMats.PDiagMat
        (:diag_const, Float64[Float64(x) for x in Σ.diag])
    else
        (:dense_const, Matrix{Float64}(Distributions.cov(dist)))
    end
    return d, mean_spec, cov_spec
end

function _emit_homogeneous_vector_dist!(
    b::_EmitBuilder,
    kind::Symbol,
    name::String,
    dim_name::String,
    dists::Vector{Any},
    obs_val,
)
    n = length(dists)
    lowered = _LoweredDist[_lower_scalar_dist(d, kind === :observe) for d in dists]
    f0 = lowered[1].family
    has_lo = lowered[1].trunc_lo !== nothing
    has_hi = lowered[1].trunc_hi !== nothing
    for l in lowered
        if l.family != f0 || (l.trunc_lo !== nothing) != has_lo || (l.trunc_hi !== nothing) != has_hi
            _unsupported("heterogeneous_plate", "variable `$(name)` has heterogeneous distribution families or truncation across elements (`$(f0)` vs `$(l.family)`)")
        end
    end

    pvar = "i"
    nargs = length(lowered[1].args)
    unified_args = _SymNode[]
    for k in 1:nargs
        push!(unified_args, _unify_plate_exprs!(b, _SymNode[l.args[k] for l in lowered], pvar, dim_name))
    end
    u_lo = has_lo ? _unify_plate_exprs!(b, _SymNode[l.trunc_lo for l in lowered], pvar, dim_name) : nothing
    u_hi = has_hi ? _unify_plate_exprs!(b, _SymNode[l.trunc_hi for l in lowered], pvar, dim_name) : nothing

    dist_str = _format_dist_call(f0, unified_args, u_lo, u_hi)
    if kind === :assume
        sup = if u_lo !== nothing && u_hi !== nothing
            "interval($(_render_expr(u_lo)), $(_render_expr(u_hi)))"
        elseif u_lo !== nothing
            "lower($(_render_expr(u_lo)))"
        elseif u_hi !== nothing
            f0 in _POSITIVE_FAMILIES ? "interval(0, $(_render_expr(u_hi)))" : "upper($(_render_expr(u_hi)))"
        else
            lowered[1].support
        end
        push!(b.param_names, name)
        push!(b.body_lines, "    plate $(pvar) in $(dim_name) {")
        push!(b.body_lines, "        $(name)[$(pvar)]: $(sup) ~ $(dist_str)")
        push!(b.body_lines, "    }")
    else
        dname = _register_observed_vector!(b, name, dim_name, obs_val, lowered[1])
        push!(b.body_lines, "    plate $(pvar) in $(dim_name) {")
        push!(b.body_lines, "        observe $(dname)[$(pvar)] ~ $(dist_str)")
        push!(b.body_lines, "    }")
    end
end

function _require_obs_int(v, dist_family::String)::Int
    if v isa Bool
        return Int(v)
    elseif v isa Integer
        return Int(v)
    elseif v isa AbstractFloat
        if isfinite(v) && isinteger(v) && abs(v) < 9.0e15
            return Int(v)
        end
        _unsupported("non_integer_discrete_obs", "discrete distribution `$(dist_family)` received non-integer observation $(v)")
    else
        _unsupported("invalid_discrete_obs", "discrete distribution `$(dist_family)` received unsupported observation type $(typeof(v))")
    end
end

function _register_observed_vector!(
    b::_EmitBuilder,
    name::String,
    dim_name::String,
    obs_val,
    ld::_LoweredDist,
)::String
    if ld.is_categorical
        raw = Int[]
        for v in obs_val
            (v isa Integer && !(v isa Bool)) || _unsupported("categorical_obs_type", "Categorical observations must be integers in 1..$(ld.cat_k)")
            iv = Int(v)
            (1 <= iv <= ld.cat_k) || _unsupported("categorical_obs_bounds", "Categorical observation $(iv) out of support 1..$(ld.cat_k)")
            push!(raw, iv - 1)
        end
        push!(b.categorical_obs, name)
        push!(b.warnings, "shifted 1-based Categorical observation `$(name)` to 0-based (0..$(ld.cat_k - 1))")
        return _register_data!(b, name, "int[$(dim_name)]", raw)
    elseif ld.is_discrete
        raw = Int[_require_obs_int(v, ld.family) for v in obs_val]
        return _register_data!(b, name, "int[$(dim_name)]", raw)
    else
        raw = Float64[Float64(v) for v in obs_val]
        return _register_data!(b, name, "real[$(dim_name)]", raw)
    end
end

function _register_observed_matrix!(
    b::_EmitBuilder,
    name::String,
    d1::String,
    d2::String,
    obs_val,
    ld::_LoweredDist,
)::String
    obs_val isa AbstractMatrix || _unsupported("obs_shape_mismatch", "2-D observation `$(name)` must be a matrix, got $(typeof(obs_val))")
    r, c = size(obs_val)
    (r == b.dim_sizes[d1] && c == b.dim_sizes[d2]) ||
        _unsupported("obs_shape_mismatch", "2-D observation `$(name)` has size ($(r), $(c)), expected ($(b.dim_sizes[d1]), $(b.dim_sizes[d2]))")
    if ld.is_categorical
        raw = Matrix{Int}(undef, r, c)
        for j in 1:c, i in 1:r
            v = obs_val[i, j]
            (v isa Integer && !(v isa Bool)) || _unsupported("categorical_obs_type", "Categorical observations must be integers in 1..$(ld.cat_k)")
            iv = Int(v)
            (1 <= iv <= ld.cat_k) || _unsupported("categorical_obs_bounds", "Categorical observation $(iv) out of support 1..$(ld.cat_k)")
            raw[i, j] = iv - 1
        end
        push!(b.categorical_obs, name)
        push!(b.warnings, "shifted 1-based Categorical observation `$(name)` to 0-based (0..$(ld.cat_k - 1))")
        return _register_data!(b, name, "int[$(d1), $(d2)]", raw)
    elseif ld.is_discrete
        raw = Matrix{Int}(undef, r, c)
        for j in 1:c, i in 1:r
            raw[i, j] = _require_obs_int(obs_val[i, j], ld.family)
        end
        return _register_data!(b, name, "int[$(d1), $(d2)]", raw)
    else
        raw = Matrix{Float64}(undef, r, c)
        for j in 1:c, i in 1:r
            raw[i, j] = Float64(obs_val[i, j])
        end
        return _register_data!(b, name, "real[$(d1), $(d2)]", raw)
    end
end

function _register_observed_scalar!(
    b::_EmitBuilder,
    name::String,
    obs_val,
    ld::_LoweredDist,
)::String
    if ld.is_categorical
        (obs_val isa Integer && !(obs_val isa Bool)) || _unsupported("categorical_obs_type", "Categorical observation must be an integer in 1..$(ld.cat_k)")
        iv = Int(obs_val)
        (1 <= iv <= ld.cat_k) || _unsupported("categorical_obs_bounds", "Categorical observation $(iv) out of support 1..$(ld.cat_k)")
        push!(b.categorical_obs, name)
        push!(b.warnings, "shifted 1-based Categorical observation `$(name)` to 0-based (0..$(ld.cat_k - 1))")
        return _register_data!(b, name, "int", iv - 1)
    elseif ld.is_discrete
        return _register_data!(b, name, "int", _require_obs_int(obs_val, ld.family))
    else
        return _register_data!(b, name, "real", Float64(obs_val))
    end
end

function _emit_whole_event!(b::_EmitBuilder, ev::_TraceEvent)
    name = String(ev.base_sym)
    dist = ev.dist
    kind = ev.kind

    # 1. LKJCholesky
    if dist isa _SymCholDist || dist isa Distributions.LKJCholesky
        kind === :assume || _unsupported("observed_lkj", "observed LKJCholesky is not supported")
        d = dist.d
        if dist isa Distributions.LKJCholesky && dist.uplo != 'L'
            _unsupported("lkj_cholesky_upper", "LKJCholesky with uplo='$(dist.uplo)' is not supported; use uplo='L'")
        end
        eta = dist isa _SymCholDist ? _resolve_data_refs!(b, dist.eta) : _to_node(dist.η)
        _require_positive_const(eta, "LKJCholesky", "η")
        dim_name = b.param_dims[ev.base_sym][1]
        push!(b.param_names, name)
        push!(b.body_lines, "    $(name): chol_corr[$(dim_name)] ~ lkj_corr_chol($(_render_expr(eta)))")
        return
    end

    # 2. Dirichlet
    if dist isa Distributions.Dirichlet || (dist isa _SymMvDist && (dist.family === :Dirichlet || dist.family === :DirichletSym))
        if dist isa Distributions.Dirichlet
            d = length(dist)
            dim_name = kind === :assume ? b.param_dims[ev.base_sym][1] : _fresh_dim!(b, "D_$(name)", d)
            alpha_vec = Float64[Float64(x) for x in dist.alpha]
            all(>(0.0), alpha_vec) || _unsupported("invalid_dist_param", "Dirichlet concentration α must be > 0")
            alpha_node = if all(==(alpha_vec[1]), alpha_vec)
                _SymCall(:expand, (_SymLit(alpha_vec[1]), _SymVar(dim_name, ())))
            else
                aname = something(_match_arg_name(b, alpha_vec), _fresh_data_name!(b, "alpha_$(name)"))
                aname = _register_data!(b, aname, "real[$(dim_name)]", alpha_vec)
                _SymVar(aname, (dim_name,))
            end
        elseif dist.family === :DirichletSym
            d = dist.dim
            dim_name = kind === :assume ? b.param_dims[ev.base_sym][1] : _fresh_dim!(b, "D_$(name)", d)
            a_node = _resolve_data_refs!(b, dist.args[1])
            _require_positive_const(a_node, "Dirichlet", "α")
            alpha_node = _SymCall(:expand, (a_node, _SymVar(dim_name, ())))
        else
            d = dist.dim
            dim_name = kind === :assume ? b.param_dims[ev.base_sym][1] : _fresh_dim!(b, "D_$(name)", d)
            alpha_node = _resolve_data_refs!(b, dist.args[1], (dim_name,))
        end
        if kind === :assume
            push!(b.param_names, name)
            push!(b.body_lines, "    $(name): simplex[$(dim_name)] ~ dirichlet($(_render_expr(alpha_node)))")
        else
            obs_vec = Float64[Float64(x) for x in ev.obs_value]
            dname = _register_data!(b, name, "real[$(dim_name)]", obs_vec)
            push!(b.body_lines, "    observe $(dname) ~ dirichlet($(_render_expr(alpha_node)))")
        end
        return
    end

    # 3. MvNormal (concrete & symbolic)
    if dist isa Distributions.AbstractMvNormal
        d, mean_spec, cov_spec = _extract_concrete_mvnormal(dist)
        dim_name = kind === :assume ? b.param_dims[ev.base_sym][1] : _fresh_dim!(b, "D_$(name)", d)
        _emit_mv_normal!(b, kind, name, dim_name, mean_spec, cov_spec, ev.obs_value)
        return
    elseif dist isa _SymMvDist && dist.family === :MvNormal
        d = dist.dim
        mean_spec = dist.args[1]
        inferred_dim = if mean_spec[1] === :vec_node && mean_spec[2] isa _SymVar && length(mean_spec[2].dims) == 1
            mean_spec[2].dims[1]
        else
            nothing
        end
        dim_name = if kind === :assume
            b.param_dims[ev.base_sym][1]
        elseif inferred_dim !== nothing
            inferred_dim
        else
            _fresh_dim!(b, "D_$(name)", d)
        end
        _emit_mv_normal!(b, kind, name, dim_name, mean_spec, dist.args[2], ev.obs_value)
        return
    end

    # 4. filldist / Product / arraydist (univariate 1-D or 2-D)
    if dist isa _SymFillDist
        if length(dist.dims) == 1
            n = dist.dims[1]
            dim_name = kind === :assume ? b.param_dims[ev.base_sym][1] : _fresh_dim!(b, "D_$(name)", n)
            _emit_homogeneous_vector_dist!(b, kind, name, dim_name, Any[dist.inner for _ in 1:n], ev.obs_value)
            return
        elseif length(dist.dims) == 2
            r, c = dist.dims
            d1, d2 = kind === :assume ? b.param_dims[ev.base_sym] : (_fresh_dim!(b, "R_$(name)", r), _fresh_dim!(b, "C_$(name)", c))
            ld = _lower_scalar_dist(dist.inner, kind === :observe)
            resolved_args = _SymNode[_resolve_data_refs!(b, a) for a in ld.args]
            r_lo = ld.trunc_lo === nothing ? nothing : _resolve_data_refs!(b, ld.trunc_lo)
            r_hi = ld.trunc_hi === nothing ? nothing : _resolve_data_refs!(b, ld.trunc_hi)
            dist_str = _format_dist_call(ld.family, resolved_args, r_lo, r_hi)
            if kind === :assume
                sup = if r_lo !== nothing && r_hi !== nothing
                    "interval($(_render_expr(r_lo)), $(_render_expr(r_hi)))"
                elseif r_lo !== nothing
                    "lower($(_render_expr(r_lo)))"
                elseif r_hi !== nothing
                    ld.family in _POSITIVE_FAMILIES ? "interval(0, $(_render_expr(r_hi)))" : "upper($(_render_expr(r_hi)))"
                else
                    ld.support
                end
                push!(b.param_names, name)
                push!(b.body_lines, "    plate i in $(d1) {")
                push!(b.body_lines, "        plate j in $(d2) {")
                push!(b.body_lines, "            $(name)[i, j]: $(sup) ~ $(dist_str)")
                push!(b.body_lines, "        }")
                push!(b.body_lines, "    }")
            else
                dname = _register_observed_matrix!(b, name, d1, d2, ev.obs_value, ld)
                push!(b.body_lines, "    plate i in $(d1) {")
                push!(b.body_lines, "        plate j in $(d2) {")
                push!(b.body_lines, "            observe $(dname)[i, j] ~ $(dist_str)")
                push!(b.body_lines, "        }")
                push!(b.body_lines, "    }")
            end
            return
        else
            _unsupported("high_rank_filldist", "filldist of rank $(length(dist.dims)) is not supported")
        end
    elseif dist isa _SymArrayDist
        ndims(dist.dists) == 1 || _unsupported("high_rank_arraydist", "arraydist of rank $(ndims(dist.dists)) is not supported")
        n = length(dist.dists)
        dim_name = kind === :assume ? b.param_dims[ev.base_sym][1] : _fresh_dim!(b, "D_$(name)", n)
        _emit_homogeneous_vector_dist!(b, kind, name, dim_name, Any[d for d in dist.dists], ev.obs_value)
        return
    elseif dist isa Distributions.Product
        # Concrete `filldist(d, N)` or `arraydist(ds)` over 1-D univariate distributions
        ds = Any[d for d in dist.v]
        n = length(ds)
        dim_name = kind === :assume ? b.param_dims[ev.base_sym][1] : _fresh_dim!(b, "D_$(name)", n)
        _emit_homogeneous_vector_dist!(b, kind, name, dim_name, ds, ev.obs_value)
        return
    elseif dist isa Distributions.ProductDistribution
        # 2-D `filldist(d, R, C)` or multivariate product
        sz = size(dist)
        if length(sz) == 2 && eltype(dist.dists) <: Distributions.UnivariateDistribution
            ds = dist.dists
            d0 = first(ds)
            all(==(d0), ds) || _unsupported("heterogeneous_product_distribution", "2-D ProductDistribution with heterogeneous elements is not supported")
            r, c = sz
            d1, d2 = kind === :assume ? b.param_dims[ev.base_sym] : (_fresh_dim!(b, "R_$(name)", r), _fresh_dim!(b, "C_$(name)", c))
            ld = _lower_scalar_dist(d0, kind === :observe)
            resolved_args = _SymNode[_resolve_data_refs!(b, a) for a in ld.args]
            r_lo = ld.trunc_lo === nothing ? nothing : _resolve_data_refs!(b, ld.trunc_lo)
            r_hi = ld.trunc_hi === nothing ? nothing : _resolve_data_refs!(b, ld.trunc_hi)
            dist_str = _format_dist_call(ld.family, resolved_args, r_lo, r_hi)
            if kind === :assume
                sup = if r_lo !== nothing && r_hi !== nothing
                    "interval($(_render_expr(r_lo)), $(_render_expr(r_hi)))"
                elseif r_lo !== nothing
                    "lower($(_render_expr(r_lo)))"
                elseif r_hi !== nothing
                    ld.family in _POSITIVE_FAMILIES ? "interval(0, $(_render_expr(r_hi)))" : "upper($(_render_expr(r_hi)))"
                else
                    ld.support
                end
                push!(b.param_names, name)
                push!(b.body_lines, "    plate i in $(d1) {")
                push!(b.body_lines, "        plate j in $(d2) {")
                push!(b.body_lines, "            $(name)[i, j]: $(sup) ~ $(dist_str)")
                push!(b.body_lines, "        }")
                push!(b.body_lines, "    }")
            else
                dname = _register_observed_matrix!(b, name, d1, d2, ev.obs_value, ld)
                push!(b.body_lines, "    plate i in $(d1) {")
                push!(b.body_lines, "        plate j in $(d2) {")
                push!(b.body_lines, "            observe $(dname)[i, j] ~ $(dist_str)")
                push!(b.body_lines, "        }")
                push!(b.body_lines, "    }")
            end
            return
        end
        _unsupported("product_distribution", "ProductDistribution `$(typeof(dist))` is not supported")
    end

    # 5. Scalar univariate distribution
    ld = _lower_scalar_dist(dist, kind === :observe)
    resolved_args = _SymNode[_resolve_data_refs!(b, a) for a in ld.args]
    r_lo = ld.trunc_lo === nothing ? nothing : _resolve_data_refs!(b, ld.trunc_lo)
    r_hi = ld.trunc_hi === nothing ? nothing : _resolve_data_refs!(b, ld.trunc_hi)
    dist_str = _format_dist_call(ld.family, resolved_args, r_lo, r_hi)

    if kind === :assume
        push!(b.param_names, name)
        push!(b.body_lines, "    $(name): $(ld.support) ~ $(dist_str)")
    else
        dname = _register_observed_scalar!(b, name, ev.obs_value, ld)
        push!(b.body_lines, "    observe $(dname) ~ $(dist_str)")
    end
end

function _emit_events!(b::_EmitBuilder, events::Vector{_TraceEvent})
    i = 1
    n_ev = length(events)
    while i <= n_ev
        ev = events[i]
        if isempty(ev.indices)
            _emit_whole_event!(b, ev)
            i += 1
            continue
        end

        # Group contiguous indexed events sharing (kind, base_sym)
        j = i
        while j <= n_ev && events[j].kind === ev.kind && events[j].base_sym === ev.base_sym && !isempty(events[j].indices)
            j += 1
        end
        group = events[i:(j - 1)]
        name = String(ev.base_sym)
        rank = length(ev.indices)
        all(e -> length(e.indices) == rank, group) ||
            _unsupported("inconsistent_index_rank", "inconsistent indexing rank on `$(name)`")

        if rank == 1
            idxs = Int[e.indices[1] for e in group]
            n = length(idxs)
            idxs == collect(1:n) ||
                _unsupported("non_contiguous_plate", "indexed variable `$(name)` must be indexed contiguously 1:$(n), got $(idxs)")
            dim_name = _fresh_dim!(b, "D_$(name)", n)
            if ev.kind === :assume
                b.param_dims[ev.base_sym] = (dim_name,)
            end
            dists = Any[e.dist for e in group]
            obs_vals = ev.kind === :observe ? Any[e.obs_value for e in group] : nothing
            _emit_homogeneous_vector_dist!(b, ev.kind, name, dim_name, dists, obs_vals)
        else
            _unsupported("high_rank_indexed_loop", "multi-dimensional indexed loop `$(name)` (rank $(rank)) is not supported; use `filldist`")
        end

        i = j
    end
end

function _sanitize_model_name(raw::AbstractString)::String
    s = replace(String(raw), r"[^A-Za-z0-9_]" => "_")
    if isempty(s) || !isletter(first(s))
        s = "turing_" * s
    end
    if s in _NUM_KEYWORDS
        s = "turing_" * s
    end
    return s
end

function _render_num_source(b::_EmitBuilder, model_name::String)::String
    dim_decls = String[]
    for d in b.dims_order
        if d in b.seq_dims
            push!(dim_decls, "seq $(d)")
        else
            push!(dim_decls, d)
        end
    end
    dim_part = isempty(dim_decls) ? "" : "[" * join(dim_decls, ", ") * "]"

    data_decls = String["$(d): $(b.data_types[d])" for d in b.data_order]
    header = "model $(model_name)$(dim_part)(" * join(data_decls, ", ") * ") {"

    lines = String[header]
    append!(lines, b.body_lines)
    push!(lines, "}")
    return join(lines, "\n") * "\n"
end

function _build_data_dict(b::_EmitBuilder)::Dict{String, Any}
    out = Dict{String, Any}()
    if !isempty(b.dim_sizes)
        out["dims"] = Dict{String, Int}(d => b.dim_sizes[d] for d in b.dims_order)
    end
    for d in b.data_order
        out[d] = b.data_values[d]
    end
    return out
end

# ============================================================================
# Public Entry Point: `Numenomics.from_turing`
# ============================================================================

function _is_sym_error(err)::Bool
    if err isa MethodError
        return any(a -> a isa _SymReal || a isa _SymVec || a isa _SymMat || a isa _SymChol || a isa _AbstractSymDist || a isa _SymMvDist || a isa _SymCholDist || a isa _SymFillDist || a isa _SymArrayDist, err.args)
    elseif err isa TypeError
        return err.got isa _SymReal || err.got isa _SymVec || err.got isa _SymMat || err.got isa _SymChol
    end
    return false
end

"""
    Numenomics.from_turing(model::DynamicPPL.Model; model_name=nothing, validate=true) -> TuringLoweringResult

Lower a `Turing.@model` (`DynamicPPL.Model`) into canonical `.num` source and a
bound data dictionary under the strict sound-or-raise contract (`LOWERING_TURING.md`).

Throws `Numenomics.UnsupportedTuringModelError` on any construct that cannot be
translated with exact log-density parity.
"""
function Numenomics.from_turing(
    model::DynamicPPL.Model;
    model_name::Union{Nothing, AbstractString} = nothing,
    validate::Bool = true,
)::Numenomics.TuringLoweringResult
    _validate_model_context(model.context)

    # Reject missing model arguments upfront (even when DynamicPPL would otherwise treat
    # unconditioned `missing` / `[missing, missing]` as latent imputation via `tilde_assume!!`).
    for k in keys(model.args)
        v = getfield(model.args, k)
        if v === missing || (v isa AbstractArray && any(ismissing, v))
            _unsupported("missing_observation", "missing model argument `$(k)` / imputation is not supported")
        end
    end

    wrapped_args, raw_args = _wrap_model_args(model.args)
    st = _TraceState(raw_args)
    trace_ctx = _TraceContext(model.context, st)
    trace_model = DynamicPPL.Model{false}(model.f, wrapped_args, model.defaults, trace_ctx)

    try
        if isdefined(DynamicPPL, :evaluate_nowarn!!)
            DynamicPPL.evaluate_nowarn!!(trace_model, _TraceVarInfo())
        else
            DynamicPPL.evaluate!!(trace_model, _TraceVarInfo())
        end
    catch e
        if e isa Numenomics.UnsupportedTuringModelError
            rethrow(e)
        elseif _is_sym_error(e)
            fname = e isa MethodError ? string(e.f) : "type_coercion"
            _unsupported(fname, "unsupported operation `$(fname)` on symbolic model parameters: $(sprint(showerror, e))")
        else
            _unsupported("trace_error", "failed to trace Turing model cleanly: $(sprint(showerror, e))")
        end
    end

    isempty(st.events) && _unsupported("empty_model", "Turing model contains no `~` statements")

    mname = _sanitize_model_name(model_name === nothing ? string(nameof(model.f)) : model_name)
    builder = _EmitBuilder(st)
    _emit_events!(builder, st.events)

    isempty(builder.param_names) && _unsupported("no_parameters", "Turing model contains no latent parameters")

    num_src = _render_num_source(builder, mname)
    data = _build_data_dict(builder)

    if validate
        chk = Numenomics.check_num(num_src; model = mname)
        if !get(chk, "ok", false)
            _unsupported(
                "num_compile_failed",
                "emitted `.num` failed Pass-0 check ($(get(chk, "stage", "unknown"))): $(get(chk, "diagnostics", Any[]))",
            )
        end
    end

    return Numenomics.TuringLoweringResult(
        num_src,
        data,
        mname,
        builder.param_names,
        builder.warnings,
        builder.categorical_obs,
    )
end

end # module NumenomicsTuringExt

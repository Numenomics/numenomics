"""Symbolic PyMC graph importer translating PyMC / PyTensor models into Numenomics `.num`.

Supports both real `pymc.Model` instances (via duck-typed attribute and
PyTensor `owner.op` inspection) and a lightweight built-in duck-typed graph
protocol (`PyMcModel`, `PyMcData`, `PyMcRV`, `PyMcDeterministic`, `PyMcExpr`)
so models can be translated and tested cleanly even without `pymc` installed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .ppl import (
    BernoulliLogit,
    Beta,
    Bool,
    Categorical,
    CholCorr,
    DimRef,
    Dirichlet,
    Dist,
    Exponential,
    Expr,
    Gamma,
    HalfCauchy,
    HalfNormal,
    Index,
    Int,
    LkjCorrChol,
    ModelBuilder,
    MvNormal,
    MvNormalChol,
    NegBinomial2Log,
    Normal,
    PoissonLog,
    Positive,
    Real,
    StudentT,
    TypeSpec,
    Uniform,
    Unit,
    diag,
    dot,
    exp,
    log,
    sigmoid,
    tanh,
)

# ============================================================================
# Lightweight duck-typed PyMC-compatible graph protocol (no pymc dependency)
# ============================================================================


@dataclass
class PyMcExpr:
    """Symbolic expression node compatible with `from_pymc`."""

    op: str
    args: tuple[Any, ...] = ()
    name: str | None = None
    dims: tuple[str, ...] = ()

    def __getitem__(self, item: Any) -> PyMcExpr:
        idx = item if isinstance(item, tuple) else (item,)
        return PyMcExpr(op="index", args=(self, *idx))

    def __neg__(self) -> PyMcExpr:
        return PyMcExpr(op="neg", args=(self,))

    def __add__(self, other: Any) -> PyMcExpr:
        return PyMcExpr(op="add", args=(self, other))

    def __radd__(self, other: Any) -> PyMcExpr:
        return PyMcExpr(op="add", args=(other, self))

    def __sub__(self, other: Any) -> PyMcExpr:
        return PyMcExpr(op="sub", args=(self, other))

    def __rsub__(self, other: Any) -> PyMcExpr:
        return PyMcExpr(op="sub", args=(other, self))

    def __mul__(self, other: Any) -> PyMcExpr:
        return PyMcExpr(op="mul", args=(self, other))

    def __rmul__(self, other: Any) -> PyMcExpr:
        return PyMcExpr(op="mul", args=(other, self))

    def __truediv__(self, other: Any) -> PyMcExpr:
        return PyMcExpr(op="div", args=(self, other))

    def __rtruediv__(self, other: Any) -> PyMcExpr:
        return PyMcExpr(op="div", args=(other, self))

    def __pow__(self, other: Any) -> PyMcExpr:
        return PyMcExpr(op="pow", args=(self, other))

    def __matmul__(self, other: Any) -> PyMcExpr:
        return PyMcExpr(op="matmul", args=(self, other))


@dataclass
class PyMcData(PyMcExpr):
    """Duck-typed representation of `pm.Data` / observed array input."""

    dtype: str = "real"
    index_of: str | None = None

    def __init__(
        self,
        name: str,
        *,
        dims: tuple[str, ...] | str = (),
        dtype: str = "real",
        index_of: str | None = None,
    ) -> None:
        dim_tuple = (dims,) if isinstance(dims, str) else tuple(dims)
        super().__init__(op="data", args=(), name=name, dims=dim_tuple)
        self.dtype = dtype
        self.index_of = index_of


@dataclass
class PyMcRV(PyMcExpr):
    """Duck-typed representation of a PyMC free or observed random variable."""

    dist_name: str = ""
    params: tuple[Any, ...] = ()
    observed: Any = None
    support: str | None = None
    kwargs: dict[str, Any] = field(default_factory=dict)

    def __init__(
        self,
        name: str,
        dist_name: str,
        *params: Any,
        dims: tuple[str, ...] | str = (),
        observed: Any = None,
        support: str | None = None,
        **kwargs: Any,
    ) -> None:
        dim_tuple = (dims,) if isinstance(dims, str) else tuple(dims)
        super().__init__(op="rv", args=params, name=name, dims=dim_tuple)
        self.dist_name = dist_name
        self.params = params
        self.observed = observed
        self.support = support
        self.kwargs = kwargs


@dataclass
class PyMcDeterministic(PyMcExpr):
    """Duck-typed representation of `pm.Deterministic`."""

    expr: Any = None
    emit: bool | None = None

    def __init__(
        self,
        name: str,
        expr: Any,
        *,
        dims: tuple[str, ...] | str = (),
        emit: bool | None = None,
    ) -> None:
        dim_tuple = (dims,) if isinstance(dims, str) else tuple(dims)
        super().__init__(op="deterministic", args=(expr,), name=name, dims=dim_tuple)
        self.expr = expr
        self.emit = emit


@dataclass
class PyMcModel:
    """Lightweight duck-typed `pymc.Model` container for testing without PyMC."""

    name: str = "model"
    coords: dict[str, Any] = field(default_factory=dict)
    data_vars: list[Any] = field(default_factory=list)
    free_RVs: list[Any] = field(default_factory=list)
    observed_RVs: list[Any] = field(default_factory=list)
    deterministics: list[Any] = field(default_factory=list)
    named_vars_to_dims: dict[str, tuple[str, ...]] = field(default_factory=dict)
    rvs_to_values: dict[Any, Any] = field(default_factory=dict)


# ============================================================================
# Symbolic inspection & translation into Numenomics `ModelBuilder`
# ============================================================================


_PYTENSOR_RV_MAP: dict[str, str] = {
    "normal": "normal",
    "normalrv": "normal",
    "halfnormal": "half_normal",
    "halfnormalrv": "half_normal",
    "exponential": "exponential",
    "exponentialrv": "exponential",
    "halfcauchy": "half_cauchy",
    "halfcauchyrv": "half_cauchy",
    "studentt": "student_t",
    "studenttrv": "student_t",
    "gamma": "gamma",
    "gammarv": "gamma",
    "beta": "beta",
    "betarv": "beta",
    "uniform": "uniform",
    "uniformrv": "uniform",
    "bernoulli": "bernoulli_logit",
    "bernoullirv": "bernoulli_logit",
    "bernoullilogit": "bernoulli_logit",
    "poisson": "poisson_log",
    "poissonrv": "poisson_log",
    "poissonlog": "poisson_log",
    "negativebinomial": "neg_binomial_2_log",
    "negativebinomialrv": "neg_binomial_2_log",
    "negbinomial2log": "neg_binomial_2_log",
    "negbinomial2logrv": "neg_binomial_2_log",
    "categorical": "categorical",
    "categoricalrv": "categorical",
    "dirichlet": "dirichlet",
    "dirichletrv": "dirichlet",
    "mvnormal": "mv_normal",
    "mvnormalrv": "mv_normal",
    "mvnormalchol": "mv_normal_chol",
    "mvnormalcholrv": "mv_normal_chol",
    "lkjcorrchol": "lkj_corr_chol",
    "lkjcorrcholrv": "lkj_corr_chol",
    "lkjcholeskycov": "lkj_corr_chol",
    "lkjcholeskycovrv": "lkj_corr_chol",
    "truncated": "truncated",
    "truncatedrv": "truncated",
}

_BINARY_OP_MAP: dict[str, str] = {
    "add": "+",
    "elemwise_add": "+",
    "sub": "-",
    "elemwise_sub": "-",
    "mul": "*",
    "elemwise_mul": "*",
    "div": "/",
    "truediv": "/",
    "true_div": "/",
    "pow": "^",
    "power": "^",
    "matmul": "@",
    "dot": "@",
    "gemm": "@",
    "gemv": "@",
}

_UNARY_FN_MAP: dict[str, Any] = {
    "exp": exp,
    "log": log,
    "tanh": tanh,
    "sigmoid": sigmoid,
    "invlogit": sigmoid,
    "inv_logit": sigmoid,
}

_SUPPORT_CONSTRUCTORS: dict[str, TypeSpec] = {
    "real": Real,
    "positive": Positive,
    "unit": Unit,
    "int": Int,
    "bool": Bool,
}


def _choose_plate_var(dim: str) -> str:
    if dim in ("Obs", "N"):
        return "i"
    if dim in ("School", "Group"):
        return "g"
    if dim in ("T", "Time"):
        return "t"
    return "i"


def _fmt_scalar(val: Any) -> Expr:
    if isinstance(val, bool):
        return Expr("true" if val else "false")
    if isinstance(val, int):
        return Expr(str(val))
    if isinstance(val, float):
        if val.is_integer() and abs(val) < 1e15:
            return Expr(str(int(val)))
        return Expr(repr(val))
    raise TypeError(f"unsupported scalar in PyMC model graph: {val!r}")


def _unwrap_scalar_constant(node: Any) -> Any | None:
    """Extracts a scalar Python value from PyTensor `TensorConstant` or primitives."""
    if isinstance(node, (bool, int, float)):
        return node
    data = getattr(node, "data", None)
    if data is not None:
        item = getattr(data, "item", None)
        if callable(item) and getattr(data, "ndim", 0) == 0:
            return item()
        if isinstance(data, (bool, int, float)):
            return data
    return None


def _get_dims(node: Any, named_vars_to_dims: dict[str, Any]) -> tuple[str, ...]:
    name = getattr(node, "name", None)
    if name and name in named_vars_to_dims:
        raw = named_vars_to_dims[name]
        return tuple(str(d) for d in raw)
    raw = getattr(node, "dims", None)
    if raw:
        return tuple(str(d) for d in raw)
    return ()


def _infer_data_type(node: Any, dims: tuple[str, ...]) -> TypeSpec:
    index_of = getattr(node, "index_of", None)
    if index_of is None:
        attrs = getattr(node, "attrs", None)
        if isinstance(attrs, dict):
            index_of = attrs.get("index_of")
    if index_of is not None:
        base: TypeSpec = Index(str(index_of))
    else:
        dtype = str(getattr(node, "dtype", "real")).lower()
        if "int" in dtype:
            base = Int
        elif "bool" in dtype:
            base = Bool
        elif dtype == "positive":
            base = Positive
        elif dtype == "unit":
            base = Unit
        else:
            base = Real
    return base[dims] if dims else base


def _extract_rv_spec(rv: Any) -> tuple[str, tuple[Any, ...], dict[str, Any]]:
    """Extracts canonical `(dist_name, positional_args, kwargs)` from a PyMC or duck-typed RV."""
    kwargs = dict(getattr(rv, "kwargs", {}) or {})

    # Duck-typed / explicit `.dist_name`
    dist_name = getattr(rv, "dist_name", None)
    if dist_name:
        raw_name = str(dist_name).lower().replace("_", "")
        canon = _PYTENSOR_RV_MAP.get(raw_name, str(dist_name).lower())
        params = tuple(getattr(rv, "params", None) or getattr(rv, "args", ()) or ())
        return _normalize_rv_spec(canon, params, kwargs)

    # Real PyTensor RandomVariable node via `rv.owner.op` and `rv.owner.inputs`
    owner = getattr(rv, "owner", None)
    if owner is not None:
        op = getattr(owner, "op", None)
        op_cls = op.__class__.__name__.lower() if op is not None else ""
        op_name = str(getattr(op, "name", "") or "").lower().replace("_", "")
        canon = _PYTENSOR_RV_MAP.get(op_cls) or _PYTENSOR_RV_MAP.get(op_name)
        if canon is None:
            raise NotImplementedError(
                f"unsupported PyMC/PyTensor distribution op {op_cls!r} on RV {getattr(rv, 'name', '<unnamed>')!r}"
            )
        inputs = tuple(getattr(owner, "inputs", ()) or ())
        # PyTensor RandomVariable signature: (rng, size, [dtype,] *dist_params)
        if len(inputs) >= 3:
            sliced = inputs[2:]
            # Older PyTensor includes a scalar integer dtype code before dist params
            if sliced and isinstance(sliced[0], int) and len(sliced) > 1:
                sliced = sliced[1:]
            return _normalize_rv_spec(canon, sliced, kwargs)
        return _normalize_rv_spec(canon, inputs, kwargs)

    raise ValueError(
        f"cannot inspect distribution of RV {getattr(rv, 'name', '<unnamed>')!r}; "
        "expected `.dist_name` or PyTensor `.owner.op`"
    )


def _normalize_rv_spec(
    canon: str,
    params: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[str, tuple[Any, ...], dict[str, Any]]:
    """Normalizes `pm.Truncated`, `mvnormal(chol=...)`, and bound kwargs."""
    if canon == "truncated" and params:
        trunc_bounds = kwargs.get("trunc")
        if trunc_bounds is None and ("lower" in kwargs or "upper" in kwargs):
            trunc_bounds = (kwargs.get("lower"), kwargs.get("upper"))
        inner = params[0]
        if isinstance(inner, str):
            raw_inner = inner.lower().replace("_", "")
            inner_canon = _PYTENSOR_RV_MAP.get(raw_inner, inner.lower())
            inner_params = params[1:]
            merged = dict(kwargs)
        else:
            inner_canon, inner_params, inner_kwargs = _extract_rv_spec(inner)
            merged = {**inner_kwargs, **kwargs}
        if trunc_bounds is not None:
            merged["trunc"] = trunc_bounds
        merged.pop("lower", None)
        merged.pop("upper", None)
        return _normalize_rv_spec(inner_canon, inner_params, merged)

    if canon == "mv_normal" and "chol" in kwargs:
        chol = kwargs["chol"]
        rest = {k: v for k, v in kwargs.items() if k != "chol"}
        new_params = (params[0], chol) if len(params) == 1 else params
        return "mv_normal_chol", new_params, rest

    if "trunc" not in kwargs and ("lower" in kwargs or "upper" in kwargs):
        kwargs = dict(kwargs)
        kwargs["trunc"] = (kwargs.pop("lower", None), kwargs.pop("upper", None))

    return canon, params, kwargs


def _apply_dist_modifiers(
    dist: Dist,
    kwargs: dict[str, Any],
    var_dims: dict[str, tuple[str, ...]],
    plate: tuple[str, str] | None,
) -> Dist:
    trunc = kwargs.get("trunc")
    if trunc is not None:
        lo_raw, hi_raw = trunc
        lo = None if lo_raw is None else _render_node(lo_raw, var_dims, plate)
        hi = None if hi_raw is None else _render_node(hi_raw, var_dims, plate)
        if lo is not None or hi is not None:
            dist = dist.trunc(lo, hi)
    weight_raw = kwargs.get("weight")
    if weight_raw is not None:
        dist = dist.weight(_render_node(weight_raw, var_dims, plate))
    return dist


def _build_dist(canon_name: str, args: list[Expr], kwargs: dict[str, Any]) -> Dist:
    if canon_name == "normal":
        mu, sigma = args[0], args[1]
        return Normal(mu, sigma)
    if canon_name == "half_normal":
        return HalfNormal(args[0])
    if canon_name == "exponential":
        return Exponential(args[0])
    if canon_name == "half_cauchy":
        return HalfCauchy(args[0])
    if canon_name == "student_t":
        return StudentT(args[0], args[1], args[2])
    if canon_name == "gamma":
        return Gamma(args[0], args[1])
    if canon_name == "beta":
        return Beta(args[0], args[1])
    if canon_name == "uniform":
        return Uniform(args[0], args[1])
    if canon_name == "bernoulli_logit":
        if "logit_p" in kwargs and not args:
            raise ValueError("logit_p must be lowered via symbolic expression list")
        return BernoulliLogit(args[0])
    if canon_name == "poisson_log":
        return PoissonLog(args[0])
    if canon_name == "neg_binomial_2_log":
        return NegBinomial2Log(args[0], args[1])
    if canon_name == "categorical":
        return Categorical(args[0])
    if canon_name == "dirichlet":
        return Dirichlet(args[0])
    if canon_name == "mv_normal":
        return MvNormal(args[0], args[1])
    if canon_name == "mv_normal_chol":
        return MvNormalChol(args[0], args[1])
    if canon_name == "lkj_corr_chol":
        return LkjCorrChol(args[0])
    return Dist(canon_name, tuple(args))


def _infer_support(
    canon_name: str,
    explicit: str | None,
    dims: tuple[str, ...] = (),
) -> TypeSpec | None:
    if explicit is not None:
        if explicit.lower() == "chol_corr" and dims:
            return CholCorr(dims[0])
        return _SUPPORT_CONSTRUCTORS.get(explicit.lower())
    if canon_name == "lkj_corr_chol" and dims:
        return CholCorr(dims[0])
    if canon_name in ("half_normal", "half_cauchy", "exponential", "gamma", "inv_gamma", "log_normal"):
        return Positive
    if canon_name == "beta":
        return Unit
    return None


def _collect_referenced_names(node: Any, out: set[str]) -> None:
    if node is None or isinstance(node, (bool, int, float, str)):
        return
    if isinstance(node, Expr):
        return
    if isinstance(node, (tuple, list)):
        for item in node:
            _collect_referenced_names(item, out)
        return
    name = getattr(node, "name", None)
    if isinstance(name, str) and getattr(node, "op", None) in ("data", "rv", "deterministic", None):
        out.add(name)
    for child in getattr(node, "args", ()) or ():
        _collect_referenced_names(child, out)
    for child in getattr(node, "params", ()) or ():
        _collect_referenced_names(child, out)
    expr = getattr(node, "expr", None)
    if expr is not None:
        _collect_referenced_names(expr, out)
    owner = getattr(node, "owner", None)
    if owner is not None:
        for child in getattr(owner, "inputs", ()) or ():
            _collect_referenced_names(child, out)
    kwargs = getattr(node, "kwargs", None)
    if isinstance(kwargs, dict):
        for child in kwargs.values():
            _collect_referenced_names(child, out)


def _render_node(
    node: Any,
    var_dims: dict[str, tuple[str, ...]],
    plate: tuple[str, str] | None,
    *,
    is_target: bool = False,
) -> Expr:
    scalar = _unwrap_scalar_constant(node)
    if scalar is not None:
        return _fmt_scalar(scalar)

    if isinstance(node, Expr):
        return node

    # Duck-typed `PyMcExpr` operators
    op = getattr(node, "op", None)
    if op in ("data", "rv", "deterministic"):
        name = str(node.name)
        if not is_target and plate is not None:
            idx_var, plate_dim = plate
            dims = var_dims.get(name, ())
            if dims and dims[0] == plate_dim:
                return Expr(f"{name}[{idx_var}]")
        return Expr(name)

    if op == "index":
        base_node, *idx_nodes = node.args
        base_name = getattr(base_node, "name", None)
        base_expr = (
            Expr(str(base_name))
            if base_name is not None
            else _render_node(base_node, var_dims, plate)
        )
        idx_exprs = tuple(_render_node(idx, var_dims, plate) for idx in idx_nodes)
        return base_expr[idx_exprs if len(idx_exprs) > 1 else idx_exprs[0]]

    if op == "neg":
        inner = _render_node(node.args[0], var_dims, plate)
        return Expr(f"-{inner.render()}")

    if op == "dot" and len(node.args) == 2:
        lhs = _render_node(node.args[0], var_dims, plate)
        rhs = _render_node(node.args[1], var_dims, plate)
        return dot(lhs, rhs)

    if op in _BINARY_OP_MAP:
        sym = _BINARY_OP_MAP[op]
        lhs = _render_node(node.args[0], var_dims, plate)
        rhs = _render_node(node.args[1], var_dims, plate)
        return Expr(f"{lhs.render()} {sym} {rhs.render()}")

    if op in _UNARY_FN_MAP:
        inner = _render_node(node.args[0], var_dims, plate)
        return _UNARY_FN_MAP[op](inner)

    if op == "diag":
        inner = _render_node(node.args[0], var_dims, plate)
        if len(node.args) == 2:
            dim_arg = node.args[1]
            dim_name = dim_arg if isinstance(dim_arg, str) else getattr(dim_arg, "name", dim_arg)
            return diag(inner, dim_name)
        return diag(inner)

    # Named PyTensor tensor / variable leaf without an op (or RV/Data leaf)
    owner = getattr(node, "owner", None)
    name = getattr(node, "name", None)
    if owner is None and isinstance(name, str):
        if not is_target and plate is not None:
            idx_var, plate_dim = plate
            dims = var_dims.get(name, ())
            if dims and dims[0] == plate_dim:
                return Expr(f"{name}[{idx_var}]")
        return Expr(name)

    # Real PyTensor composite `Apply` node
    if owner is not None:
        pt_op = getattr(owner, "op", None)
        pt_cls = pt_op.__class__.__name__.lower() if pt_op is not None else ""
        pt_name = str(getattr(pt_op, "name", "") or "").lower()
        inputs = tuple(getattr(owner, "inputs", ()) or ())

        if "subtensor" in pt_cls:
            base_node = inputs[0]
            base_name = getattr(base_node, "name", None)
            base_expr = (
                Expr(str(base_name))
                if base_name is not None
                else _render_node(base_node, var_dims, plate)
            )
            idx_exprs = tuple(_render_node(idx, var_dims, plate) for idx in inputs[1:])
            return base_expr[idx_exprs if len(idx_exprs) > 1 else idx_exprs[0]]

        # Check named RV referenced inside another RV's parameter expression
        if isinstance(name, str) and pt_cls.endswith("rv"):
            if not is_target and plate is not None:
                idx_var, plate_dim = plate
                dims = var_dims.get(name, ())
                if dims and dims[0] == plate_dim:
                    return Expr(f"{name}[{idx_var}]")
            return Expr(name)

        scalar_op = getattr(pt_op, "scalar_op", None)
        scalar_key = scalar_op.__class__.__name__.lower() if scalar_op is not None else ""
        for key in (pt_cls, pt_name, scalar_key):
            if key in _BINARY_OP_MAP and len(inputs) == 2:
                sym = _BINARY_OP_MAP[key]
                lhs = _render_node(inputs[0], var_dims, plate)
                rhs = _render_node(inputs[1], var_dims, plate)
                return Expr(f"{lhs.render()} {sym} {rhs.render()}")
            if key in _UNARY_FN_MAP and len(inputs) == 1:
                inner = _render_node(inputs[0], var_dims, plate)
                return _UNARY_FN_MAP[key](inner)
            if key == "neg" and len(inputs) == 1:
                inner = _render_node(inputs[0], var_dims, plate)
                return Expr(f"-{inner.render()}")
            if key == "diag" and len(inputs) == 1:
                inner = _render_node(inputs[0], var_dims, plate)
                return diag(inner)

    if isinstance(name, str):
        if not is_target and plate is not None:
            idx_var, plate_dim = plate
            dims = var_dims.get(name, ())
            if dims and dims[0] == plate_dim:
                return Expr(f"{name}[{idx_var}]")
        return Expr(name)

    raise NotImplementedError(f"unsupported PyMC expression node: {node!r}")


def _infer_expr_dims(node: Any, var_dims: dict[str, tuple[str, ...]]) -> tuple[str, ...]:
    """Best-effort symbolic dim inference for deterministics without explicit `dims=`."""
    if node is None or isinstance(node, (bool, int, float, str, Expr)):
        return ()
    op = getattr(node, "op", None)
    if op in ("data", "rv", "deterministic"):
        name = getattr(node, "name", None)
        return var_dims.get(str(name), ()) if name else ()
    if op == "matmul" and len(getattr(node, "args", ())) == 2:
        ld = _infer_expr_dims(node.args[0], var_dims)
        rd = _infer_expr_dims(node.args[1], var_dims)
        if len(ld) == 2 and len(rd) == 1:
            return (ld[0],)
        if len(ld) == 2 and len(rd) == 2:
            return (ld[0], rd[1])
        if len(ld) == 1 and len(rd) == 2:
            return (rd[1],)
        return ()
    if op in ("add", "sub", "mul", "div", "pow") and len(getattr(node, "args", ())) == 2:
        ld = _infer_expr_dims(node.args[0], var_dims)
        rd = _infer_expr_dims(node.args[1], var_dims)
        return ld if len(ld) >= len(rd) else rd
    if op == "neg" and getattr(node, "args", ()):
        return _infer_expr_dims(node.args[0], var_dims)
    if op == "diag" and getattr(node, "args", ()):
        inner_dims = _infer_expr_dims(node.args[0], var_dims)
        if len(inner_dims) == 1:
            return (inner_dims[0], inner_dims[0])
        return ()
    if op == "dot":
        return ()
    if op == "index" and len(getattr(node, "args", ())) >= 2:
        return _infer_expr_dims(node.args[1], var_dims)
    name = getattr(node, "name", None)
    if isinstance(name, str) and name in var_dims:
        return var_dims[name]
    return ()


def from_pymc(
    pm_model: Any,
    *,
    name: str | None = None,
    module: str | None = None,
) -> ModelBuilder:
    """Translates a PyMC or duck-typed PyMC-style symbolic model into a [`ModelBuilder`].

    Call `.export_num()` on the returned builder to eject canonical `.num` source
    text whose lowered `ModelGraph` v2 IR hash matches native `.num` and Stan.
    """
    model_name = name if name is not None else str(getattr(pm_model, "name", "") or "model")
    m = ModelBuilder(name=model_name, module=module)

    named_vars_to_dims: dict[str, Any] = dict(getattr(pm_model, "named_vars_to_dims", None) or {})
    coords: dict[str, Any] = dict(getattr(pm_model, "coords", None) or {})
    dim_refs: dict[str, DimRef] = {}
    for dim_name in coords:
        dim_refs[str(dim_name)] = m.dim_set(str(dim_name))

    var_dims: dict[str, tuple[str, ...]] = {}

    # 1. Data inputs (`pm.Data` / observed arrays)
    data_vars = list(getattr(pm_model, "data_vars", None) or [])
    for dv in data_vars:
        dv_name = str(getattr(dv, "name", ""))
        dims = _get_dims(dv, named_vars_to_dims)
        var_dims[dv_name] = dims
        m.data(dv_name, _infer_data_type(dv, dims))

    # Record dims for free RVs, observed RVs, and deterministics up front so
    # forward/indexed references resolve cleanly.
    free_rvs = list(getattr(pm_model, "free_RVs", None) or [])
    obs_rvs = list(getattr(pm_model, "observed_RVs", None) or [])
    deterministics = list(getattr(pm_model, "deterministics", None) or [])
    rvs_to_values: dict[Any, Any] = dict(getattr(pm_model, "rvs_to_values", None) or {})

    for node in (*free_rvs, *obs_rvs, *deterministics):
        node_name = getattr(node, "name", None)
        if node_name:
            node_dims = _get_dims(node, named_vars_to_dims)
            if not node_dims and getattr(node, "expr", None) is not None:
                node_dims = _infer_expr_dims(node.expr, var_dims)
            var_dims[str(node_name)] = node_dims

    # Identify which deterministics are referenced by downstream RVs/obs (emit as `bind`)
    # versus pure outputs (emit as `emit`).
    referenced: set[str] = set()
    for rv in (*free_rvs, *obs_rvs):
        _collect_referenced_names(rv, referenced)
    for det in deterministics:
        inner = getattr(det, "expr", None)
        if inner is not None:
            _collect_referenced_names(inner, referenced)

    bind_dets: list[Any] = []
    emit_dets: list[Any] = []
    for det in deterministics:
        det_name = str(getattr(det, "name", ""))
        explicit_emit = getattr(det, "emit", None)
        if explicit_emit is True:
            emit_dets.append(det)
        elif explicit_emit is False or det_name in referenced:
            bind_dets.append(det)
        else:
            emit_dets.append(det)

    # 2. Free random variables (flushing ready intermediate deterministics on dependency satisfaction)
    emitted_vars: set[str] = set(var_dims) - {
        str(getattr(n, "name", "")) for n in (*free_rvs, *bind_dets) if getattr(n, "name", None)
    }
    pending_binds: list[tuple[Any, set[str]]] = []
    deferred_names = {
        str(getattr(n, "name", "")) for n in (*free_rvs, *bind_dets) if getattr(n, "name", None)
    }
    for det in bind_dets:
        deps: set[str] = set()
        inner = getattr(det, "expr", None)
        if inner is not None:
            _collect_referenced_names(inner, deps)
        det_name = str(getattr(det, "name", ""))
        deps.discard(det_name)
        pending_binds.append((det, deps & deferred_names))

    def _emit_bind(det: Any) -> None:
        det_name = str(getattr(det, "name", ""))
        inner = getattr(det, "expr", None)
        if inner is None:
            owner = getattr(det, "owner", None)
            inner = det if owner is not None else None
        if inner is not None:
            m.bind(det_name, _render_node(inner, var_dims, None))
            emitted_vars.add(det_name)

    def _flush_binds() -> None:
        while True:
            progressed = False
            still_waiting: list[tuple[Any, set[str]]] = []
            for det, deps in pending_binds:
                if deps <= emitted_vars:
                    _emit_bind(det)
                    progressed = True
                else:
                    still_waiting.append((det, deps))
            pending_binds[:] = still_waiting
            if not progressed:
                break

    _flush_binds()

    non_plated_dists = ("dirichlet", "mv_normal", "mv_normal_chol", "lkj_corr_chol")
    for rv in free_rvs:
        rv_name = str(getattr(rv, "name", ""))
        dims = var_dims.get(rv_name, ())
        canon_name, raw_params, kwargs = _extract_rv_spec(rv)
        support = _infer_support(canon_name, getattr(rv, "support", None), dims)

        if len(dims) == 1 and canon_name not in non_plated_dists:
            dim_name = dims[0]
            plate_var = _choose_plate_var(dim_name)
            plate_ctx = (plate_var, dim_name)
            dist_args = [_render_node(p, var_dims, plate_ctx) for p in raw_params]
            if canon_name == "bernoulli_logit" and not dist_args and "logit_p" in kwargs:
                dist_args = [_render_node(kwargs["logit_p"], var_dims, plate_ctx)]
            dist = _apply_dist_modifiers(
                _build_dist(canon_name, dist_args, kwargs), kwargs, var_dims, plate_ctx
            )
            with m.plate(plate_var, dim_name) as idx:
                m.rv(rv_name, dist, support=support, index=idx)
        elif len(dims) == 2 and canon_name in ("mv_normal", "mv_normal_chol"):
            plate_dim, event_dim = dims
            plate_var = _choose_plate_var(plate_dim)
            plate_ctx = (plate_var, plate_dim)
            dist_args = [_render_node(p, var_dims, plate_ctx) for p in raw_params]
            dist = _apply_dist_modifiers(
                _build_dist(canon_name, dist_args, kwargs), kwargs, var_dims, plate_ctx
            )
            vec_support = support if support is not None else Real[event_dim]
            with m.plate(plate_var, plate_dim) as idx:
                m.rv(rv_name, dist, support=vec_support, index=idx)
        else:
            dist_args = [_render_node(p, var_dims, None) for p in raw_params]
            if canon_name == "bernoulli_logit" and not dist_args and "logit_p" in kwargs:
                dist_args = [_render_node(kwargs["logit_p"], var_dims, None)]
            dist = _apply_dist_modifiers(
                _build_dist(canon_name, dist_args, kwargs), kwargs, var_dims, None
            )
            m.rv(rv_name, dist, support=support)
        emitted_vars.add(rv_name)
        _flush_binds()

    # 3. Any remaining intermediate deterministic bindings (used by likelihoods)
    for det, _deps in pending_binds:
        _emit_bind(det)

    # 4. Observed random variables (likelihoods)
    for rv in obs_rvs:
        rv_name = str(getattr(rv, "name", ""))
        dims = var_dims.get(rv_name, ())
        canon_name, raw_params, kwargs = _extract_rv_spec(rv)

        obs_target = getattr(rv, "observed", None)
        if obs_target is None and rv in rvs_to_values:
            obs_target = rvs_to_values[rv]
        if obs_target is None:
            obs_expr: Any = Expr(rv_name)
        else:
            obs_name = getattr(obs_target, "name", None)
            if isinstance(obs_name, str) and obs_name not in var_dims:
                obs_dims = _get_dims(obs_target, named_vars_to_dims) or dims
                var_dims[obs_name] = obs_dims
                m.data(obs_name, _infer_data_type(obs_target, obs_dims))
            obs_expr = obs_target

        if len(dims) == 1 and canon_name not in non_plated_dists:
            dim_name = dims[0]
            plate_var = _choose_plate_var(dim_name)
            plate_ctx = (plate_var, dim_name)
            dist_args = [_render_node(p, var_dims, plate_ctx) for p in raw_params]
            if canon_name == "bernoulli_logit" and not dist_args and "logit_p" in kwargs:
                dist_args = [_render_node(kwargs["logit_p"], var_dims, plate_ctx)]
            dist = _apply_dist_modifiers(
                _build_dist(canon_name, dist_args, kwargs), kwargs, var_dims, plate_ctx
            )
            target_rendered = (
                Expr(f"{obs_expr.name}[{plate_var}]")
                if getattr(obs_expr, "name", None)
                else _render_node(obs_expr, var_dims, plate_ctx)
            )
            with m.plate(plate_var, dim_name):
                m.observe(target_rendered, dist)
        elif len(dims) == 2 and canon_name in ("mv_normal", "mv_normal_chol"):
            plate_dim = dims[0]
            plate_var = _choose_plate_var(plate_dim)
            plate_ctx = (plate_var, plate_dim)
            dist_args = [_render_node(p, var_dims, plate_ctx) for p in raw_params]
            dist = _apply_dist_modifiers(
                _build_dist(canon_name, dist_args, kwargs), kwargs, var_dims, plate_ctx
            )
            target_rendered = (
                Expr(f"{obs_expr.name}[{plate_var}]")
                if getattr(obs_expr, "name", None)
                else _render_node(obs_expr, var_dims, plate_ctx)
            )
            with m.plate(plate_var, plate_dim):
                m.observe(target_rendered, dist)
        else:
            dist_args = [_render_node(p, var_dims, None) for p in raw_params]
            if canon_name == "bernoulli_logit" and not dist_args and "logit_p" in kwargs:
                dist_args = [_render_node(kwargs["logit_p"], var_dims, None)]
            dist = _apply_dist_modifiers(
                _build_dist(canon_name, dist_args, kwargs), kwargs, var_dims, None
            )
            target_rendered = _render_node(obs_expr, var_dims, None)
            m.observe(target_rendered, dist)

    # 5. Generated quantity `emit` deterministics
    for det in emit_dets:
        det_name = str(getattr(det, "name", ""))
        inner = getattr(det, "expr", None)
        if inner is None:
            owner = getattr(det, "owner", None)
            inner = det if owner is not None else None
        if inner is not None:
            m.emit(det_name, _render_node(inner, var_dims, None))

    return m

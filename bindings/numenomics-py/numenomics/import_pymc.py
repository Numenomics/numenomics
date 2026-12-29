"""Symbolic PyMC graph importer translating PyMC / PyTensor models into Numenomics `.num`.

Accepts real `pymc.Model` instances and a small duck-typed graph protocol
(`PyMcModel`, `PyMcData`, `PyMcRV`, `PyMcDeterministic`, `PyMcExpr`) that needs no
`pymc` install. Both are first normalized to one expression tree, so there is one
set of translation rules:

* **Links.** A family keeps PyMC's own parametrization: `Poisson(mu)` becomes
  `poisson(mu)`, where `mu` is the rate. It becomes the log/logit-scale family only
  when the parameter *is* the inverse link of a predictor: `Poisson(exp(eta))` becomes
  `poisson_log(eta)`, and `Bernoulli(sigmoid(eta))` or `Bernoulli(logit_p=eta)` becomes
  `bernoulli_logit(eta)`.
* **Expressions.** `.num` text is parenthesized so that it parses back to exactly the
  imported tree.
* **`LKJCholeskyCov(eta, n, sd_dist)`** is the Cholesky factor `L` of
  `diag(s) R diag(s)` with `s[k] ~ sd_dist` and `R ~ LKJ(eta)`. It becomes the scales
  `<name>_stds`, the correlation factor `<name>_corr_chol` and
  `<name> = diag(<name>_stds) @ <name>_corr_chol`. It is recognized by the graph that PyMC
  builds, never by the name of a variable.
* **`MvNormal(chol=C)`** is the density of the covariance `C @ C.T`. It becomes
  `mv_normal_chol` only when `C` is proven to be lower triangular with a positive diagonal:
  an LKJ Cholesky factor, or `diag(s) @ C` of one with positive scales `s`. Pass any other
  covariance as `cov=`.
* **Axes** are matched by dim name. A dim indexed by an integer literal (`u[g, 1]`) is
  declared `seq`, because `.num` `set` dims have no order.

* **Vectors.** The probabilities of a `Categorical` and the argument of a `softmax` need a
  named last dim, because `.num` normalizes over a dim. A constant array has none.
* **Number types.** `.num` computes in double precision. A cast is dropped only when it keeps
  every value, such as `float32` to `float64`. Other casts raise, and so does arithmetic in
  single precision, because it rounds. A constant is rounded as the cast does. The overflow of
  integer data is not reproduced.

Anything that cannot be translated exactly raises. Nothing is dropped or guessed.

**Support contract.** `.num` densities have strict interior support, while PyMC accepts some
boundary values. `poisson` and `neg_binomial_2` need a mean `> 0`, and `bernoulli` and
`binomial` need `0 < p < 1`. PyMC gives `Poisson(mu=0)` at 0 and `Bernoulli(p=1)` at 1 the
log density 0, and `.num` gives them `-inf`. A constant parameter on or outside the boundary
raises here. A parameter that depends on data or on other variables is not checked: where it
reaches the boundary, the `.num` density is `-inf`. The same holds for an observed value on the
boundary of a continuous family, such as an `Exponential` observation of 0.
"""

from __future__ import annotations

import math
import re
import warnings
from contextlib import ExitStack
from dataclasses import InitVar, dataclass, field
from typing import Any, Iterator

from .ppl import (
    Bool,
    CholCorr,
    DimRef,
    Dist,
    Expr,
    Index,
    Int,
    ModelBuilder,
    Positive,
    Real,
    Simplex,
    TypeSpec,
    Unit,
    diag,
    dot,
    literal,
    ones,
    select,
    zeros,
)

_PYMC_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_PYMC_NUM_KEYWORDS = frozenset(
    {
        "as",
        "bool",
        "emit",
        "false",
        "import",
        "in",
        "init",
        "int",
        "let",
        "model",
        "module",
        "nested",
        "observe",
        "plate",
        "positive",
        "potential",
        "real",
        "return",
        "scan",
        "scan_all",
        "seq",
        "true",
        "unit",
        "with",
    }
)

# ============================================================================
# Lightweight duck-typed PyMC-compatible graph protocol (no pymc dependency)
# ============================================================================


@dataclass
class PyMcExpr:
    """Symbolic expression node compatible with `from_pymc`.

    `args` may name model variables by string: `PyMcExpr("mul", ("b", "x"))`.
    """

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


def _dims_tuple(dims: tuple[str, ...] | list[str] | str) -> tuple[str, ...]:
    return (dims,) if isinstance(dims, str) else tuple(dims)


@dataclass
class PyMcData(PyMcExpr):
    """Duck-typed representation of `pm.Data` / observed array input."""

    dtype: str = "real"
    index_of: str | None = None

    def __init__(
        self,
        name: str,
        dtype: str = "real",
        *,
        dims: tuple[str, ...] | str = (),
        index_of: str | None = None,
    ) -> None:
        super().__init__(op="data", args=(), name=name, dims=_dims_tuple(dims))
        self.dtype = dtype
        self.index_of = index_of


@dataclass
class PyMcRV(PyMcExpr):
    """Duck-typed representation of a PyMC free or observed random variable.

    `params` and `kwargs` follow the PyMC signature of `dist_name`. The parameters may
    also be given as one tuple. `observed` is the observed data variable, or `True` if
    the observed data has the name of the variable itself.
    """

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
        if len(params) == 1 and isinstance(params[0], tuple):
            params = params[0]
        super().__init__(op="rv", args=params, name=name, dims=_dims_tuple(dims))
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
        super().__init__(op="deterministic", args=(expr,), name=name, dims=_dims_tuple(dims))
        self.expr = expr
        self.emit = emit


@dataclass
class PyMcModel:
    """Lightweight duck-typed `pymc.Model` container for testing without PyMC.

    `data` and `rvs` are shorthands. `data` extends `data_vars`. `rvs` takes the
    variables in declaration order and sorts them into free RVs, observed RVs and
    deterministics.
    """

    name: str = "pymc_model"
    coords: dict[str, Any] = field(default_factory=dict)
    data_vars: list[Any] = field(default_factory=list)
    free_RVs: list[Any] = field(default_factory=list)
    observed_RVs: list[Any] = field(default_factory=list)
    deterministics: list[Any] = field(default_factory=list)
    named_vars_to_dims: dict[str, tuple[str, ...]] = field(default_factory=dict)
    rvs_to_values: dict[Any, Any] = field(default_factory=dict)
    data: InitVar[Any] = None
    rvs: InitVar[Any] = None

    def __post_init__(self, data: Any, rvs: Any) -> None:
        self.data_vars = [*self.data_vars, *(data or ())]
        self.free_RVs = list(self.free_RVs)
        self.observed_RVs = list(self.observed_RVs)
        self.deterministics = list(self.deterministics)
        for var in rvs or ():
            if isinstance(var, PyMcDeterministic):
                self.deterministics.append(var)
            elif isinstance(var, PyMcRV):
                is_free = var.observed is None or var.observed is False
                (self.free_RVs if is_free else self.observed_RVs).append(var)
            else:
                raise TypeError(f"`rvs` expects PyMcRV or PyMcDeterministic, got {var!r}")


# ============================================================================
# Distribution families: PyMC signature -> `.num` family
# ============================================================================


@dataclass(frozen=True)
class _Family:
    """One PyMC distribution: its `.num` family and its positional parameter names."""

    num: str
    params: tuple[str, ...]
    defaults: dict[str, float] = field(default_factory=dict)
    support: TypeSpec | None = None
    discrete: bool = False
    event_rank: int = 0


_LOC_SCALE = {"mu": 0, "sigma": 1}

# Keyed by the PyMC class name in lower case without underscores.
_FAMILIES: dict[str, _Family] = {
    "normal": _Family("normal", ("mu", "sigma"), _LOC_SCALE),
    "halfnormal": _Family("half_normal", ("sigma",), {"sigma": 1}, Positive),
    "exponential": _Family("exponential", ("lam",), support=Positive),
    "halfcauchy": _Family("half_cauchy", ("beta",), support=Positive),
    "cauchy": _Family("cauchy", ("alpha", "beta")),
    "studentt": _Family("student_t", ("nu", "mu", "sigma"), _LOC_SCALE),
    "halfstudentt": _Family("half_student_t", ("nu", "sigma"), {"sigma": 1}, Positive),
    "gamma": _Family("gamma", ("alpha", "beta"), support=Positive),
    "inversegamma": _Family("inv_gamma", ("alpha", "beta"), support=Positive),
    "lognormal": _Family("log_normal", ("mu", "sigma"), _LOC_SCALE, Positive),
    "weibull": _Family("weibull", ("alpha", "beta"), support=Positive),
    "laplace": _Family("laplace", ("mu", "b")),
    "beta": _Family("beta", ("alpha", "beta"), support=Unit),
    "uniform": _Family("uniform", ("lower", "upper"), {"lower": 0, "upper": 1}),
    "bernoulli": _Family("bernoulli", ("p",), discrete=True),
    "poisson": _Family("poisson", ("mu",), discrete=True),
    "negativebinomial": _Family("neg_binomial_2", ("mu", "alpha"), discrete=True),
    "binomial": _Family("binomial", ("n", "p"), discrete=True),
    "categorical": _Family("categorical", ("p",), discrete=True),
    "dirichlet": _Family("dirichlet", ("a",), event_rank=1),
    "mvnormal": _Family("mv_normal", ("mu", "cov"), event_rank=1),
    "lkjcholeskycov": _Family("lkj_corr_chol", ("eta", "n", "sd_dist"), event_rank=2),
    # Families named by their `.num` parametrization. The parameter is on the link scale.
    "bernoullilogit": _Family("bernoulli_logit", ("logit_p",), discrete=True),
    "poissonlog": _Family("poisson_log", ("eta",), discrete=True),
    "negbinomial2": _Family("neg_binomial_2", ("mu", "alpha"), discrete=True),
    "negbinomial2log": _Family("neg_binomial_2_log", ("eta", "alpha"), discrete=True),
    "binomiallogit": _Family("binomial_logit", ("n", "logit_p"), discrete=True),
    "categoricallogit": _Family("categorical_logit", ("logit_p",), discrete=True),
    "mvnormalchol": _Family("mv_normal_chol", ("mu", "chol"), event_rank=1),
    "mvnormalprec": _Family("mv_normal_prec", ("mu", "tau"), event_rank=1),
    "lkjcorrchol": _Family("lkj_corr_chol", ("eta",), event_rank=2),
}

_FAMILY_ALIASES = {"invgamma": "inversegamma", "weibullbeta": "weibull", "negbinomial": "negativebinomial"}

# `.num` family -> (inverse link, parameter position, family on the link scale)
_LINKS: dict[str, tuple[str, int, str]] = {
    "poisson": ("exp", 0, "poisson_log"),
    "neg_binomial_2": ("exp", 0, "neg_binomial_2_log"),
    "bernoulli": ("sigmoid", 0, "bernoulli_logit"),
    "binomial": ("sigmoid", 1, "binomial_logit"),
    "categorical": ("softmax", 0, "categorical_logit"),
}

# `.num` families with an open parameter range `(0, upper)`: parameter position and `upper`
_OPEN_RANGES: dict[str, tuple[int, float]] = {
    "poisson": (0, math.inf),
    "neg_binomial_2": (0, math.inf),
    "bernoulli": (0, 1),
    "binomial": (1, 1),
}

# Parameters of PyTensor `RandomVariable` ops where they differ from the PyMC signature.
# `loc` must be zero, and `scale` is the reciprocal of the PyMC rate.
_RV_OP_PARAMS: dict[str, tuple[str, ...]] = {
    "halfnormal": ("loc", "sigma"),
    "exponential": ("scale",),
    "gamma": ("alpha", "scale"),
    "negativebinomial": ("n", "p"),
    "truncatednormal": ("mu", "sigma", "lower", "upper"),
}

_SUPPORT_CONSTRUCTORS: dict[str, TypeSpec] = {
    "real": Real,
    "positive": Positive,
    "unit": Unit,
    "int": Int,
    "bool": Bool,
}


def _family_key(name: str) -> str:
    key = name.lower().replace("_", "")
    if key not in _FAMILIES and key.endswith("rv"):
        key = key[:-2]
    return _FAMILY_ALIASES.get(key, key)


# ============================================================================
# Normalized expression trees
#
# Leaves are Python scalars, raw `Expr` text and `PyMcExpr("ref", name=...)`. Inner
# nodes are `PyMcExpr`s whose `op` is a key below or one of
# `neg index matmul dot diag zeros ones`.
# ============================================================================

_BINARY_OPS: dict[str, Any] = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
    "div": lambda a, b: a / b,
    "pow": lambda a, b: a**b,
    "eq": lambda a, b: a.eq(b),
    "ne": lambda a, b: Expr(f"({a.render()} != {b.render()})"),
    "lt": lambda a, b: Expr(f"({a.render()} < {b.render()})"),
    "le": lambda a, b: Expr(f"({a.render()} <= {b.render()})"),
    "gt": lambda a, b: Expr(f"({a.render()} > {b.render()})"),
    "ge": lambda a, b: Expr(f"({a.render()} >= {b.render()})"),
    "and": lambda a, b: Expr(f"({a.render()} && {b.render()})"),
    "or": lambda a, b: Expr(f"({a.render()} || {b.render()})"),
}

_BINARY_ALIASES = {"truediv": "div", "true_div": "div", "power": "pow", "neq": "ne"}

# PyMC / PyTensor name -> `.num` function
_UNARY_FNS: dict[str, str] = {
    "exp": "exp",
    "log": "log",
    "log1p": "log1p",
    "expm1": "expm1",
    "sqrt": "sqrt",
    "abs": "abs",
    "sqr": "square",
    "square": "square",
    "tanh": "tanh",
    "sin": "sin",
    "cos": "cos",
    "sigmoid": "sigmoid",
    "invlogit": "sigmoid",
    "inv_logit": "sigmoid",
    "expit": "sigmoid",
    "logit": "logit",
    "softplus": "softplus",
    "log1pexp": "softplus",
    "softmax": "softmax",
}


def _or_inf(fn: Any) -> Any:
    """`fn`, but infinity where `math` raises on overflow."""

    def call(a: float) -> float:
        try:
            return fn(a)
        except OverflowError:
            return math.inf

    return call


def _constant_div(a: float, b: float) -> float:
    if b != 0:
        return a / b
    return math.nan if a == 0 or math.isnan(a) else math.copysign(math.inf, a) * math.copysign(1, b)


def _constant_pow(a: float, b: float) -> float:
    if isinstance(a, int) and isinstance(b, int) and 0 <= b <= 1024:
        return a**b
    infinity = math.copysign(math.inf, a) if b % 2 == 1 else math.inf
    if a == 0 and b < 0:
        return infinity
    try:
        return math.pow(a, b)
    except OverflowError:
        return infinity


def _constant_sigmoid(a: float) -> float:
    return 1 / (1 + math.exp(-a)) if a >= 0 else math.exp(a) / (1 + math.exp(a))


def _constant_logit(a: float) -> float:
    return math.copysign(math.inf, a - 0.5) if a in (0, 1) else math.log(a / (1 - a))


def _constant_softplus(a: float) -> float:
    return a + math.log1p(math.exp(-a)) if a > 0 else math.log1p(math.exp(a))


# Every op on a constant, with the IEEE results that PyTensor gives where `math` raises.
# `softmax` never has a constant argument.
_CONSTANT_FNS: dict[str, Any] = {
    "exp": _or_inf(math.exp),
    "log": lambda a: math.log(a) if a != 0 else -math.inf,
    "log1p": lambda a: math.log1p(a) if a != -1 else -math.inf,
    "expm1": _or_inf(math.expm1),
    "sqrt": math.sqrt,
    "abs": abs,
    "square": lambda a: a * a,
    "tanh": math.tanh,
    "sin": math.sin,
    "cos": math.cos,
    "sigmoid": _constant_sigmoid,
    "logit": _constant_logit,
    "softplus": _constant_softplus,
}
_CONSTANT_OPS: dict[str, Any] = {
    **_BINARY_OPS,
    "neg": lambda a: -a,
    "div": _constant_div,
    "pow": _constant_pow,
    **_CONSTANT_FNS,
}

_FULL_SLICE = slice(None)

# (plate variable, dim) for each enclosing plate, outermost first
_Plates = tuple[tuple[str, str], ...]


def _is_op(node: Any, op: str) -> bool:
    return isinstance(node, PyMcExpr) and node.op == op


def _is_scalar(node: Any) -> bool:
    return isinstance(node, (bool, int, float))


def _call(op: str, *args: Any) -> PyMcExpr:
    return PyMcExpr(op, args)


def _reciprocal(node: Any) -> Any:
    """`1 / node`, undoing a reciprocal that is already there."""
    if _is_op(node, "div") and node.args[0] == 1:
        return node.args[1]
    return _call("div", 1, node)


def _refs(node: Any) -> Iterator[str]:
    """Names of all model variables that a normalized tree reads."""
    if isinstance(node, PyMcExpr):
        if node.op == "ref":
            yield str(node.name)
        for arg in node.args:
            yield from _refs(arg)


def _constant_data(node: Any) -> Any | None:
    """The scalar or array held by a Python number, NumPy value or PyTensor constant."""
    data = getattr(node, "data", node)
    if _is_scalar(data):
        return data
    is_array = callable(getattr(data, "tolist", None)) and callable(getattr(data, "reshape", None))
    # Symbolic PyTensor variables have the array methods but no `tolist`.
    return data if is_array and not hasattr(data, "owner") else None


def _constant_value(node: Any) -> Any | None:
    """Python scalar for a constant whose elements are all equal, else `None`.

    A constant array counts as its common element, because elementwise uses broadcast it.
    Uses that depend on the length of a vector require a named dim (`_vector_dim`). An array
    with different elements has no `.num` literal and raises.
    """
    data = _constant_data(node)
    if data is None or _is_scalar(data):
        return data
    flat = data.reshape(-1).tolist()
    if not flat or any(v != flat[0] for v in flat[1:]):
        raise NotImplementedError(
            f"constant array of shape {tuple(data.shape)} has no `.num` literal; "
            "register it with `pm.Data(..., dims=...)`"
        )
    return flat[0]


# ============================================================================
# PyTensor graph patterns
# ============================================================================


def _apply_of(var: Any, op_name: str) -> list[Any] | None:
    """Inputs of `var` if the op class (or scalar op class) that computes it is `op_name`."""
    owner = getattr(var, "owner", None)
    if owner is None:
        return None
    op = getattr(owner.op, "core_op", owner.op)
    op = getattr(op, "scalar_op", op)
    return list(owner.inputs) if type(op).__name__ == op_name else None


def _strip_views(var: Any) -> Any:
    """Drop the wrapper that `pm.Deterministic` adds."""
    while (inputs := _apply_of(var, "ViewOp")) is not None:
        var = inputs[0]
    return var


def _strip_new_axes(var: Any) -> Any:
    """Drop dimshuffles that only add axes."""
    while (inputs := _apply_of(var, "DimShuffle")) is not None:
        order = var.owner.op.new_order
        if [axis for axis in order if axis != "x"] != list(range(inputs[0].ndim)):
            break
        var = inputs[0]
    return var


def _gram_factor(cov: Any) -> Any | None:
    """`C` when `cov` is the graph `C @ C.T`, which `pm.MvNormal(chol=C)` builds."""
    inputs = _apply_of(_strip_new_axes(cov), "Dot")
    if inputs is None:
        return None
    lhs, rhs = (_strip_new_axes(i) for i in inputs)
    transposed = _apply_of(rhs, "DimShuffle")
    if transposed is None or tuple(rhs.owner.op.new_order) != (1, 0):
        return None
    return lhs if _strip_new_axes(transposed[0]) is lhs else None


def _is_zero_matrix(var: Any, n: int) -> bool:
    inputs = _apply_of(var, "Alloc")
    if inputs is not None:
        return [_constant_data(i) for i in inputs] == [0, n, n]
    data = _constant_data(var)
    return getattr(data, "shape", None) == (n, n) and not data.any()


def _packed_lower_triangle(var: Any) -> Any | None:
    """`packed` when `var` is the graph of `pm.expand_packed_triangular(n, packed)`.

    That graph fills the lower triangle of a floating-point zero matrix row by row. Any other
    fill, such as the upper triangle, is not a match.
    """
    inputs = _apply_of(var, "AdvancedIncSubtensor")
    if inputs is None or len(inputs) != 4 or not var.owner.op.set_instead_of_inc:
        return None
    base, packed, rows, cols = inputs
    n = var.type.shape[0]
    idx_list = getattr(var.owner.op, "idx_list", (0, 1))
    if tuple(idx_list) != (0, 1) or n is None or not _is_zero_matrix(base, n):
        return None
    if str(base.dtype) not in ("float32", "float64"):  # an integer base truncates `packed`
        return None
    fill = [(i, j) for i in range(n) for j in range(i + 1)]
    for index, want in ((rows, [i for i, _ in fill]), (cols, [j for _, j in fill])):
        data = _constant_data(index)
        if getattr(data, "ndim", None) != 1 or data.tolist() != want:
            return None
    return packed


def _row_norm_factor(var: Any) -> Any | None:
    """`C` when `var` is `sqrt(diag(C @ C.T))`, the scales that `LKJCholeskyCov` returns."""
    root = _apply_of(_strip_views(var), "Sqrt")
    diagonal = None if root is None else _apply_of(root[0], "ExtractDiag")
    if diagonal is None:
        return None
    op = root[0].owner.op
    return _gram_factor(diagonal[0]) if (op.offset, op.axis1, op.axis2) == (0, 0, 1) else None


def _correlation_factor(var: Any) -> Any | None:
    """`C` when `var` is the correlation matrix that `LKJCholeskyCov` returns."""

    def inverse_scale_factor(node: Any, order: tuple[Any, ...]) -> Any | None:
        shuffled = _apply_of(node, "DimShuffle")
        if shuffled is None or tuple(node.owner.op.new_order) != order:
            return None
        quotient = _apply_of(shuffled[0], "TrueDiv")
        if quotient is None or _constant_data(_strip_new_axes(quotient[0])) != 1:
            return None
        return _row_norm_factor(quotient[1])

    outer = _apply_of(_strip_views(var), "Mul")
    inner = None if outer is None or len(outer) != 2 else _apply_of(outer[0], "Mul")
    if inner is None or len(inner) != 2:
        return None
    factor = _gram_factor(inner[1])
    columns = inverse_scale_factor(inner[0], ("x", 0))
    rows = inverse_scale_factor(outer[1], (0, "x"))
    return factor if factor is not None and factor is columns and factor is rows else None


def _check_cast(source: Any, target: Any, *, is_constant: bool = False) -> None:
    """Raise if casting PyTensor variable `source` to the type of `target` can change its value.

    A constant may be rounded to a narrower float, because its value is then computed.
    """
    import numpy as np

    old, new = np.dtype(source.dtype), np.dtype(target.dtype)
    if not (np.can_cast(old, new, "safe") or (is_constant and new.kind == "f")):
        raise NotImplementedError(
            f"cannot translate the cast of {source!r} from {old} to {new}, "
            "because it can change the value"
        )


def _rounded(value: float, dtype: str) -> float:
    """The constant `value` rounded to the float type `dtype`."""
    import numpy as np

    with np.errstate(all="ignore"):
        return np.dtype(dtype).type(value).item()


def _fits_dtype(value: float, dtype: str) -> bool:
    """Whether an array of type `dtype` holds the constant `value` exactly."""
    import numpy as np

    if dtype.startswith("float"):
        return math.isnan(value) or _rounded(value, dtype) == value
    if "int" not in dtype or not math.isfinite(value):
        return False
    info = np.iinfo(dtype)
    return value == int(value) and info.min <= value <= info.max


def _axis_names(var: Any, dims: tuple[str, ...]) -> dict[int, str]:
    """Which axis of PyTensor `var`, counted from the right, has which of its named `dims`.

    The other axes have size 1, except for a constant array, which has no named axis.
    """
    if not dims:
        return {}
    axes = list(range(-var.ndim, 0))
    if len(axes) != len(dims):
        axes = [k - var.ndim for k, size in enumerate(var.type.shape) if size != 1]
    if len(axes) != len(dims):
        raise NotImplementedError("cannot tell the unnamed axes of an array from the named ones")
    return dict(zip(axes, dims))


def _unnamed_axes(var: Any, dims: tuple[str, ...]) -> set[int]:
    return set(range(-var.ndim, 0)) - _axis_names(var, dims).keys()


def _squeezed(var: Any) -> tuple[Any, set[int]]:
    """The array of which `var` is a squeeze, and the axes that the squeeze removes."""
    axes = list(range(var.ndim))
    while (inputs := _apply_of(var, "DimShuffle")) is not None:
        order = list(var.owner.op.new_order)
        if "x" in order or order != sorted(order):
            break
        axes = [order[axis] for axis in axes]
        var = inputs[0]
    return var, {axis - var.ndim for axis in range(var.ndim) if axis not in axes}


@dataclass
class _Site:
    """A random variable after normalization, before its dims are resolved."""

    name: str
    key: str
    family: _Family
    params: dict[str, Any]
    dims: tuple[str, ...]
    support: str | None = None
    trunc: tuple[Any, Any] | None = None
    weight: Any = None


class _PyMcTranslator:
    """Translates one PyMC (or duck-typed) model. See the module docstring for the rules."""

    def __init__(self, pm_model: Any, name: str, module: str | None) -> None:
        self.model = pm_model
        self.out = ModelBuilder(name=name, module=module)
        self.coords: dict[str, Any] = {
            str(k): v for k, v in dict(getattr(pm_model, "coords", None) or {}).items()
        }
        self.model_dims = dict(getattr(pm_model, "named_vars_to_dims", None) or {})
        self.data = list(getattr(pm_model, "data_vars", None) or [])
        self.free = list(getattr(pm_model, "free_RVs", None) or [])
        self.observed = list(getattr(pm_model, "observed_RVs", None) or [])
        self.dets = list(getattr(pm_model, "deterministics", None) or [])
        if getattr(pm_model, "potentials", None):
            raise NotImplementedError("`pm.Potential` terms are not supported by from_pymc()")

        # Model variables by name, and the dims of everything that has a `.num` name.
        self.registry: dict[str, Any] = {}
        self.dims: dict[str, tuple[str, ...]] = {}
        # Variables whose `.num` name differs from their PyMC name.
        self.alias: dict[str, str] = {}
        self.data_types: dict[str, TypeSpec] = {}
        self.index_of: dict[str, str] = {}
        self.seq_dims: set[str] = set()
        # Packed PyTensor `LKJCholeskyCov` vectors, which only make sense once expanded.
        self.packed_chol: set[str] = set()
        # The deterministics that `pm.LKJCholeskyCov` registered itself.
        self.lkj_dets: set[str] = set()
        self.untranslatable: dict[str, str] = {}
        self.det_exprs: dict[str, Any] = {}
        self.sites: dict[str, _Site] = {}
        # PyMC -> valid `.num` identifier map (populated only when sanitization is needed,
        # plus identity entries for easy lookup) and extracted concrete data arrays.
        self.used_num_names: set[str] = set()
        self.name_map: dict[str, str] = {}
        self.extracted_data: dict[str, Any] = {}
        self._lifted_const_counter = 0
        self._lifted_const_cache: dict[tuple[Any, ...], str] = {}
        self._lifted_const_arrays: dict[str, Any] = {}
        self._current_target_dims: tuple[str, ...] = ()

    def _num_ident(self, raw_name: str) -> str:
        """Return a valid `.num` identifier for `raw_name`, keeping valid names unchanged."""
        if raw_name in self.name_map:
            return self.name_map[raw_name]
        if _PYMC_IDENT_RE.fullmatch(raw_name) and raw_name not in _PYMC_NUM_KEYWORDS:
            self.name_map[raw_name] = raw_name
            self.used_num_names.add(raw_name)
            return raw_name
        cleaned = re.sub(r"[^A-Za-z0-9_]", "_", raw_name)
        if not cleaned or cleaned[0].isdigit() or cleaned in _PYMC_NUM_KEYWORDS:
            cleaned = f"v_{cleaned}"
        candidate = cleaned
        suffix = 1
        while candidate in self.used_num_names or candidate in _PYMC_NUM_KEYWORDS:
            candidate = f"{cleaned}_{suffix}"
            suffix += 1
        self.used_num_names.add(candidate)
        self.name_map[raw_name] = candidate
        return candidate

    def _lift_const_data(
        self, arr: Any, dims: tuple[str, ...], *, is_int: bool = False, hint: str = "const"
    ) -> PyMcExpr:
        """Lift a constant array into a `.num` data variable and record its values."""
        raw_bytes = (
            arr.tobytes()
            if callable(getattr(arr, "tobytes", None))
            else repr(arr.tolist()).encode()
        )
        key = (tuple(arr.shape), str(getattr(arr, "dtype", "")), raw_bytes, dims, is_int)
        cached = self._lifted_const_cache.get(key)
        if cached is not None:
            return PyMcExpr("ref", name=cached)
        clean_hint = re.sub(r"[^A-Za-z0-9_]", "_", hint).strip("_") or "const"
        if clean_hint[0].isdigit():
            clean_hint = f"v_{clean_hint}"
        self._lifted_const_counter += 1
        raw = f"{clean_hint}_{self._lifted_const_counter}"
        while raw in self.dims or raw in self.used_num_names:
            self._lifted_const_counter += 1
            raw = f"{clean_hint}_{self._lifted_const_counter}"
        name = self._num_ident(raw)
        self._lifted_const_cache[key] = name
        self._lifted_const_arrays[name] = arr
        self.dims[name] = dims
        self.data_types[name] = Int if is_int else Real
        if callable(getattr(arr, "astype", None)):
            self.extracted_data[name] = (
                arr.astype("int64").tolist() if is_int else arr.astype("float64").tolist()
            )
        else:
            self.extracted_data[name] = arr.tolist()
        return PyMcExpr("ref", name=name)

    def _try_lift_tensor_constant(self, node: Any) -> PyMcExpr | None:
        """Auto-lift a non-uniform PyTensor `TensorConstant` array when its dims are unambiguous.

        Enables Bambi multi-predictor (`y ~ x + z`) and varying-slope (`y ~ x + (1 + x | g)`)
        graphs that embed raw constant predictor vectors/matrices without `pm.Data(..., dims=...)`.
        Uniform constant arrays are left to `_constant_value` so scalar broadcasting and
        fail-closed constant-vector checks remain unchanged.
        """
        cdata = _constant_data(node)
        if cdata is None or getattr(cdata, "ndim", 0) < 1:
            return None
        flat = cdata.reshape(-1).tolist()
        if not flat or all(v == flat[0] for v in flat[1:]):
            return None
        shape = tuple(int(s) for s in cdata.shape)
        non_unit = tuple(s for s in shape if s != 1)
        if not non_unit:
            return None

        target_dims: tuple[str, ...] | None = None
        if len(non_unit) == 1:
            size = non_unit[0]
            matches = [d for d in self._current_target_dims if self._coord_size(d) == size]
            if len(matches) == 1:
                target_dims = (matches[0],)
            elif not self._current_target_dims:
                coord_matches = [d for d in self.coords if self._coord_size(d) == size]
                if len(coord_matches) == 1:
                    target_dims = (coord_matches[0],)
        elif (
            len(non_unit) == len(self._current_target_dims)
            and tuple(self._coord_size(d) for d in self._current_target_dims) == non_unit
        ):
            target_dims = self._current_target_dims

        if target_dims is None:
            return None

        lifted_arr = cdata if shape == non_unit else cdata.reshape(non_unit)
        dtype_obj = getattr(cdata, "dtype", None)
        kind = getattr(dtype_obj, "kind", "")
        is_int = kind in ("i", "u") or (not kind and all(isinstance(v, int) and not isinstance(v, bool) for v in flat))
        raw_name = getattr(node, "name", None)
        hint = raw_name if isinstance(raw_name, str) and raw_name else "const"
        return self._lift_const_data(lifted_arr, target_dims, is_int=is_int, hint=hint)

    # ---------------------------------------------------------------- driver

    def translate(self) -> ModelBuilder:
        for var in (*self.data, *self.free, *self.observed, *self.dets):
            self.registry[str(var.name)] = var
            self._num_ident(str(var.name))
        self._register_data()
        self._register_rvs()
        dets = [det for det in self.dets if str(det.name) not in self.lkj_dets]

        # Deterministics come in declaration order, so the dims of the ones that a
        # deterministic reads are known when it is normalized.
        for det in dets:
            name = str(det.name)
            inner = det.expr if isinstance(det, PyMcExpr) else det
            declared = self._declared_dims(det)
            prev_target = self._current_target_dims
            self._current_target_dims = declared
            try:
                expr = self._normalize(inner, definition=True)
            finally:
                self._current_target_dims = prev_target
            self.det_exprs[name] = expr
            if declared:
                self._check_dims(name, expr, declared)
            # `.num` infers the dims of a binding from its expression.
            self.dims[name] = declared if isinstance(expr, Expr) else self._dims_of(expr)
        for rv in (*self.free, *self.observed):
            prev_target = self._current_target_dims
            self._current_target_dims = self.dims.get(str(rv.name), ())
            try:
                self.sites[str(rv.name)] = self._site(rv)
            finally:
                self._current_target_dims = prev_target
        self._infer_index_types()

        dim_sizes_out: dict[str, int] = {}
        for dim in self.coords:
            num_dim = self._num_ident(dim)
            (self.out.dim_seq if dim in self.seq_dims else self.out.dim_set)(num_dim)
            sz = self._coord_size(dim)
            if sz is not None:
                dim_sizes_out[num_dim] = int(sz)
        for name, ty in self.data_types.items():
            if name in self.index_of:
                ty = Index(self._num_ident(self.index_of[name]))
            num_dims = tuple(self._num_ident(d) for d in self.dims[name])
            self.out.data(self._num_ident(name), ty[num_dims] if num_dims else ty)

        # Populate extracted concrete data for live PyMC/Bambi execution
        extracted: dict[str, Any] = {"dims": dim_sizes_out}
        for name, val in self.extracted_data.items():
            extracted[self._num_ident(name)] = val
        for var in self.data:
            vname = self._num_ident(str(var.name))
            getter = getattr(var, "get_value", None)
            if callable(getter):
                arr = getter()
                extracted[vname] = arr.tolist() if hasattr(arr, "tolist") else arr
        rvs_to_values = dict(getattr(self.model, "rvs_to_values", None) or {})
        for rv in self.observed:
            if isinstance(rv, PyMcExpr):
                continue
            obs_val = rvs_to_values.get(rv)
            if obs_val is not None:
                cdata = _constant_data(obs_val)
                if cdata is not None:
                    vname = self._num_ident(self.alias[str(rv.name)])
                    extracted.setdefault(
                        vname, cdata.tolist() if hasattr(cdata, "tolist") else cdata
                    )

        self._emit_body(dets)
        self.out.extracted_data = extracted  # type: ignore[attr-defined]
        self.out.name_map = dict(self.name_map)  # type: ignore[attr-defined]
        return self.out

    def _emit_body(self, dets: list[Any]) -> None:
        read = {n for site in self.sites.values() for n in self._site_refs(site)}
        read |= {n for expr in self.det_exprs.values() for n in _refs(expr)}
        binds: list[str] = []
        emits: list[str] = []
        for det in dets:
            name = str(det.name)
            emit = getattr(det, "emit", None) if isinstance(det, PyMcExpr) else None
            is_emit = emit if emit is not None else name not in read
            (emits if is_emit else binds).append(name)

        # Bind each deterministic as soon as the free variables it reads are defined.
        undefined = {str(rv.name) for rv in self.free} | set(binds)
        undefined |= {f"{name}_stds" for name in self.packed_chol}

        def flush_binds() -> None:
            progressed = True
            while progressed:
                progressed = False
                for name in list(binds):
                    if undefined.isdisjoint(_refs(self.det_exprs[name])):
                        self.out.bind(self._num_ident(name), self._render(self.det_exprs[name], ()))
                        binds.remove(name)
                        undefined.discard(name)
                        progressed = True

        flush_binds()
        for rv in self.free:
            name = str(rv.name)
            self._emit_free(self.sites[name])
            undefined -= {name, f"{name}_stds"} if name in self.packed_chol else {name}
            flush_binds()
        if binds:
            raise ValueError(f"deterministics {binds} depend on each other")
        for rv in self.observed:
            self._emit_observed(self.sites[str(rv.name)])
        for name in emits:
            self.out.emit(self._num_ident(name), self._render(self.det_exprs[name], ()))

    # ---------------------------------------------------------- registration

    def _declared_dims(self, var: Any) -> tuple[str, ...]:
        raw = self.model_dims.get(getattr(var, "name", None))
        if raw is None:
            raw = getattr(var, "dims", None) if isinstance(var, PyMcExpr) else None
        dims = tuple(str(d) for d in raw or ())
        for dim in dims:
            if dim not in self.coords:
                raise ValueError(f"dim {dim!r} of {var.name!r} is not in the model coords")
        if dims and not isinstance(var, PyMcExpr) and self._ndim(var) != len(dims):
            raise ValueError(f"{var.name!r} has {self._ndim(var)} axes but dims {dims}")
        return dims

    @staticmethod
    def _ndim(var: Any) -> int:
        """Number of axes of a PyTensor variable. Duck-typed variables only have dims."""
        return 0 if isinstance(var, PyMcExpr) else int(getattr(var, "ndim", 0))

    def _register_data(self) -> None:
        for var in self.data:
            name = str(var.name)
            self._declare_data(name, var, self._declared_dims(var))

    def _declare_data(self, name: str, var: Any, dims: tuple[str, ...]) -> None:
        if self._ndim(var) > len(dims):
            raise ValueError(f"data {name!r} is an array; give it `dims=`")
        self.dims[name] = dims
        dtype = str(getattr(var, "dtype", "real")).lower()
        index_of = getattr(var, "index_of", None)
        if index_of is None and dtype.startswith("index[") and dtype.endswith("]"):
            index_of = str(var.dtype)[len("index[") : -1]
        if index_of is not None:
            self.index_of[name] = str(index_of)
        if "int" in dtype:
            self.data_types[name] = Int
        else:
            self.data_types[name] = _SUPPORT_CONSTRUCTORS.get(dtype, Real)

    def _register_rvs(self) -> None:
        """Record the dims of all random variables."""
        for rv in self.free:
            name = str(rv.name)
            dims = self._declared_dims(rv)
            self._check_transform(rv)
            if self._rv_key(rv) in ("lkjcholeskycov", "lkjcorrchol"):
                dim = self._lkj_dim(rv, dims)
                self.dims[name] = (dim, dim)
                if not isinstance(rv, PyMcExpr):
                    self.packed_chol.add(name)
                    self._register_lkj_dets(name, dim)
                continue
            if self._ndim(rv) > len(dims):
                raise ValueError(f"random variable {name!r} is an array; give it `dims=`")
            self.dims[name] = dims
        for rv in self.observed:
            self._register_observed(rv)

    def _register_lkj_dets(self, name: str, dim: str) -> None:
        """Find the scales and correlations that `pm.LKJCholeskyCov(name, ...)` registered."""
        stds, corr = f"{name}_stds", f"{name}_corr"
        for det in self.dets:
            if det.name == stds and self._lkj_name(_row_norm_factor(det)) == name:
                self.lkj_dets.add(stds)
            if det.name == corr and self._lkj_name(_correlation_factor(det)) == name:
                self.lkj_dets.add(corr)
                self.untranslatable[corr] = "the LKJ correlation matrix"
                warnings.warn(
                    f"from_pymc() does not translate the derived matrix {corr}; "
                    f"compute it from {name}_corr_chol",
                    stacklevel=5,
                )
        for part in (stds, f"{name}_corr_chol"):
            if part in self.registry and part not in self.lkj_dets:
                raise ValueError(f"{part!r} is needed for the parts of {name!r}; rename it")
        self.dims[stds] = (dim,)

    def _lkj_name(self, factor: Any) -> str | None:
        """Name of the `LKJCholeskyCov` whose expanded Cholesky factor is `factor`."""
        packed = _packed_lower_triangle(factor)
        name = getattr(packed, "name", None)
        return name if name in self.packed_chol and self.registry[name] is packed else None

    def _check_transform(self, rv: Any) -> None:
        """Raise on a user-given transform, which can restrict the support.

        `ordered` does, and so does an `Interval` with other bounds. A transform counts as
        PyMC's default only if both compute the same graph.
        """
        transforms = dict(getattr(self.model, "rvs_to_transforms", None) or {})
        transform = None if isinstance(rv, PyMcExpr) else transforms.get(rv)
        if transform is None:
            return
        from pymc.distributions.transforms import _default_transform
        from pytensor.graph.basic import equal_computations

        inputs = rv.owner.inputs
        default = _default_transform(rv.owner.op, rv)
        if type(transform) is not type(default) or not equal_computations(
            [transform.forward(rv, *inputs)], [default.forward(rv, *inputs)]
        ):
            raise NotImplementedError(
                f"the transform {type(transform).__name__} of {rv.name!r} is not supported"
            )

    def _register_observed(self, rv: Any) -> None:
        name = str(rv.name)
        dims = self._declared_dims(rv)
        if isinstance(rv, PyMcExpr):
            target = rv.observed
        else:
            target = dict(getattr(self.model, "rvs_to_values", None) or {}).get(rv)
            while getattr(target, "owner", None) is not None:
                target = self._observed_input(target)
        data_name = target if isinstance(target, str) else getattr(target, "name", None)
        data_name = data_name if isinstance(data_name, str) else name
        self.alias[name] = data_name
        if data_name in self.data_types:
            self.dims.setdefault(name, dims or self.dims[data_name])
        else:
            if isinstance(target, PyMcExpr):
                dims = dims or self._declared_dims(target)
                self._declare_data(data_name, target, dims)
            else:
                if self._ndim(rv) > len(dims):
                    raise ValueError(f"observed variable {name!r} is an array; give it `dims=`")
                family = _FAMILIES.get(self._rv_key(rv))
                self.data_types[data_name] = Int if family and family.discrete else Real
            self.dims[data_name] = dims
            self.dims[name] = dims

    def _observed_input(self, var: Any) -> Any:
        if _apply_of(var, "Cast") is not None:
            _check_cast(var.owner.inputs[0], var)
            return var.owner.inputs[0]
        if type(var.owner.op).__name__.lower() in _IDENTITY_OPS:
            return var.owner.inputs[0]
        raise NotImplementedError(f"observed data of {var.name!r} is computed, not `pm.Data`")

    def _rv_key(self, rv: Any) -> str:
        if isinstance(rv, PyMcExpr):
            key = _family_key(str(getattr(rv, "dist_name", "")))
            if key == "truncated" and rv.params:
                inner = rv.params[0]
                return _family_key(inner) if isinstance(inner, str) else self._rv_key(inner)
            return key
        op = getattr(getattr(rv, "owner", None), "op", None)
        if op is None:
            raise ValueError(
                f"cannot inspect distribution of RV {getattr(rv, 'name', '<unnamed>')!r}; "
                "expected `.dist_name` or PyTensor `.owner.op`"
            )
        return _family_key(type(op).__name__)

    def _lkj_dim(self, rv: Any, dims: tuple[str, ...]) -> str:
        """The coefficient dim of an LKJ Cholesky factor."""
        size: Any = None
        if self._rv_key(rv) == "lkjcholeskycov":
            if isinstance(rv, PyMcExpr):
                size = rv.kwargs.get("n", rv.params[1] if len(rv.params) > 1 else None)
            else:
                size = rv.owner.inputs[1]
            size = None if size is None else _constant_value(size)
        if dims:
            if len(set(dims)) != 1:
                raise ValueError(f"{rv.name!r} is a square factor but has dims {dims}")
            coord = self._coord_size(dims[0])
            if size is not None and coord is not None and coord != size:
                raise ValueError(f"{rv.name!r} has n={size} but dim {dims[0]!r} has size {coord}")
            return dims[0]
        found = [d for d in self.coords if size is not None and self._coord_size(d) == size]
        if len(found) > 1:
            used = {
                self._declared_dims(v)[-1]
                for v in (*self.free, *self.observed)
                if self._rv_key(v).startswith("mvnormal") and self._declared_dims(v)
            }
            found = [d for d in found if d in used]
        if len(found) != 1:
            raise ValueError(
                f"cannot tell which dim {rv.name!r} (n={size}) ranges over; "
                "give the coefficient dim to the MvNormal that uses it, or to the factor"
            )
        return found[0]

    def _coord_size(self, dim: str) -> int | None:
        coord = self.coords.get(dim)
        if isinstance(coord, int):
            return coord
        return len(coord) if hasattr(coord, "__len__") else None

    # --------------------------------------------------------- normalization

    def _normalize(self, node: Any, *, definition: bool = False) -> Any:
        """Convert a duck-typed or PyTensor expression to a normalized tree.

        `definition` is set for the body of a deterministic. The node itself then
        carries the name of the variable that it defines.
        """
        if isinstance(node, Expr):
            return node
        if isinstance(node, str):
            return self._ref(node)
        if isinstance(node, PyMcExpr):
            if node.op in ("data", "rv", "deterministic", "ref"):
                return self._ref(str(node.name))
            return self._normalize_op(node)
        lifted = self._try_lift_tensor_constant(node)
        if lifted is not None:
            return lifted
        value = _constant_value(node)
        if value is not None:
            return value
        name = getattr(node, "name", None)
        if not definition and name is not None and self.registry.get(name) is node:
            if name in self.packed_chol:
                raise NotImplementedError(f"cannot translate a use of the packed vector {name!r}")
            return self._ref(name)
        if getattr(node, "owner", None) is not None:
            return self._normalize_apply(node)
        raise NotImplementedError(f"unsupported PyMC expression node: {node!r}")

    def _ref(self, name: str) -> PyMcExpr:
        if name in self.untranslatable:
            raise NotImplementedError(f"{self.untranslatable[name]} {name!r} is not supported")
        name = self.alias.get(name, name)
        if name not in self.dims:
            raise ValueError(f"expression reads {name!r}, which is not a variable of the model")
        return PyMcExpr("ref", name=name)

    def _normalize_op(self, node: PyMcExpr) -> Any:
        op = node.op.lower()
        op = op.removeprefix("elemwise_")
        if op in ("zeros", "ones"):
            sizes = node.args[0] if len(node.args) == 1 else node.args
            sizes = sizes if isinstance(sizes, (tuple, list)) else (sizes,)
            names = [d.name if isinstance(d, DimRef) else d for d in sizes]
            dims = tuple(names) if names and all(isinstance(d, str) for d in names) else node.dims
            for dim in dims:
                if dim not in self.coords:
                    raise ValueError(f"dim {dim!r} of `{op}` is not in the model coords")
            # A constant given by sizes only broadcasts like the scalar.
            return PyMcExpr(op, dims=dims) if dims else int(op == "ones")
        if op == "diag":
            arg = self._normalize(node.args[0])
            dim = node.args[1] if len(node.args) > 1 else None
            dim = getattr(dim, "name", dim)
            return PyMcExpr("diag", (arg,), dims=() if dim is None else (str(dim),))
        if op == "index":
            base, *elems = node.args
            return self._index(self._normalize(base), [self._index_elem(e) for e in elems])
        return self._apply(op, [self._normalize(a) for a in node.args], node)

    def _apply(self, op: str, args: list[Any], source: Any) -> Any:
        """Build an elementwise or matrix-product node."""
        op = _BINARY_ALIASES.get(op, op)
        if op in ("add", "mul") and len(args) >= 2:
            tree = args[0]
            for arg in args[1:]:
                tree = _call(op, tree, arg)
            return tree
        if op == "switch" and len(args) == 3:
            return _call("select", *args)
        if op in _BINARY_OPS and len(args) == 2:
            return _call(op, *args)
        if op in ("matmul", "dot") and len(args) == 2:
            return self._product("dot" if op == "dot" else "matmul", *args)
        if op == "neg" and len(args) == 1:
            return _call("neg", *args)
        if op in ("reciprocal", "inv") and len(args) == 1:
            return _call("div", 1, *args)
        if op == "softmax" and len(args) == 1:
            self._vector_dim(args[0], "the argument of `softmax`")
        if op in _UNARY_FNS and len(args) == 1:
            return _call(_UNARY_FNS[op], *args)
        raise NotImplementedError(f"unsupported PyMC expression node: {op!r} in {source!r}")

    def _product(self, op: str, lhs: Any, rhs: Any) -> PyMcExpr:
        """`matmul` contracts like `@`. `dot` contracts the last axis of both, row by row."""
        node = _call(op, lhs, rhs)
        if isinstance(lhs, Expr) or isinstance(rhs, Expr):
            return node
        ld, rd = self._dims_of(lhs), self._dims_of(rhs)
        if not ld or not rd:
            raise NotImplementedError("matrix product with an operand that has no named dims")
        if op == "dot" and ld[-1] == rd[-1]:
            return node
        if ld[-1] != (rd[0] if len(rd) == 1 else rd[-2]):
            raise ValueError(f"matrix product of dims {ld} and {rd} does not match")
        return _call("matmul", lhs, rhs)

    def _index_elem(self, elem: Any) -> Any:
        if isinstance(elem, slice):
            if elem != _FULL_SLICE:
                raise NotImplementedError(f"cannot translate the partial slice {elem!r}")
            return elem
        if not isinstance(elem, PyMcExpr) and getattr(_constant_data(elem), "ndim", 0):
            raise NotImplementedError(
                "cannot translate a constant index array; register it with `pm.Data(..., dims=...)`"
            )
        out = self._normalize(elem)
        if _is_scalar(out) and (isinstance(out, bool) or int(out) != out or out < 0):
            raise NotImplementedError(f"cannot translate the index {out!r}")
        return int(out) if _is_scalar(out) else out

    def _index(self, base: Any, elems: list[Any]) -> Any:
        """`base[elems]`. An index of an index becomes one index of the inner base."""
        rank = len(self._dims_of(base))
        if len(elems) > rank and not isinstance(base, Expr):
            raise ValueError(f"{len(elems)} indices for a value with {rank} named dims")
        if not _is_op(base, "index"):
            return PyMcExpr("index", (base, *elems))
        inner_base, *inner = base.args
        inner += [_FULL_SLICE] * (len(self._dims_of(inner_base)) - len(inner))
        axes = [p for p, e in enumerate(inner) if e == _FULL_SLICE or self._dims_of(e)]
        if len(axes) != rank:
            raise NotImplementedError("cannot index the result of a multi-axis array index")
        for axis, elem in zip(axes, elems):
            if elem == _FULL_SLICE:
                continue
            old = inner[axis]
            inner[axis] = elem if old == _FULL_SLICE else self._index(old, [elem])
        return PyMcExpr("index", (inner_base, *inner))

    def _normalize_apply(self, var: Any) -> Any:
        """Normalize the output of a PyTensor `Apply` node."""
        op = var.owner.op
        inputs = list(var.owner.inputs)
        cls = type(op).__name__.lower()
        if cls == "blockwise":
            op = op.core_op
            cls = type(op).__name__.lower()
        if cls in _IDENTITY_OPS:
            return self._normalize(inputs[0])
        lkj_name = self._lkj_name(var)
        if lkj_name is not None:
            return self._ref(lkj_name)
        lkj_name = self._lkj_name(_row_norm_factor(var))
        if lkj_name is not None:
            return self._ref(f"{lkj_name}_stds")
        if cls == "dimshuffle":
            kept = [axis for axis in op.new_order if axis != "x"]
            if kept != sorted(kept):
                raise NotImplementedError("cannot translate a transposed array")
            array, removed = _squeezed(var)
            if removed and _apply_of(array, "Dot") is not None:
                bambi_dot = self._try_bambi_design_dot(array, removed)
                if bambi_dot is not None:
                    return bambi_dot
                return self._normalize_product(array, removed)
            node = self._normalize(inputs[0])
            removed = {axis - inputs[0].ndim for axis in range(inputs[0].ndim) if axis not in kept}
            if removed - _unnamed_axes(inputs[0], self._dims_of(node)):
                raise NotImplementedError("cannot translate the removal of a named axis")
            return node
        if cls == "elemwise":
            scalar = type(op.scalar_op).__name__.lower()
            if scalar == "cast":
                node = self._normalize(inputs[0])
                value = self._constant(node)
                _check_cast(inputs[0], var, is_constant=value is not None)
                if value is None or _fits_dtype(value, str(var.dtype)):
                    return node
                return _rounded(value, str(var.dtype))
            if scalar == "identity":
                return self._normalize(inputs[0])
            if scalar == "second":  # broadcasts input 1 to the shape of input 0
                return self._normalize(inputs[1])
            args = [self._normalize(i) for i in inputs]
            node = self._apply(scalar, args, var)
            aligned = self._align([(i, self._dims_of(a)) for i, a in zip(inputs, args)])
            if aligned != self._dims_of(node):
                raise NotImplementedError(f"cannot translate the broadcast to dims {aligned}")
            names = _axis_names(var, aligned)  # raises if a constant array adds an unnamed axis
            for i, arg in zip(inputs, args):
                for axis in _axis_names(i, self._dims_of(arg)):
                    if i.type.shape[axis] == 1 and var.type.shape[axis] != 1:
                        raise NotImplementedError(f"cannot broadcast dim {names[axis]!r} of size 1")
            return self._in_dtype(var, node)
        if cls == "softmax":
            axis = op.axis
            axes = tuple(range(var.ndim)) if axis is None else axis
            axes = (axes,) if isinstance(axes, int) else tuple(axes)
            if [a % var.ndim for a in axes] != [var.ndim - 1]:
                raise NotImplementedError(
                    f"cannot translate a softmax over axis {axis}; only the last axis is supported"
                )
            arg = self._normalize(inputs[0])
            self._require_last_axis(inputs[0], arg)
            return self._in_dtype(var, self._apply("softmax", [arg], var))
        if cls == "allocdiag":
            arg = self._normalize(inputs[0])
            if (op.offset, op.axis1, op.axis2, inputs[0].ndim) != (0, 0, 1, 1):
                raise NotImplementedError("only `diag` of a vector on the main diagonal is supported")
            self._vector_dim(arg, "the argument of `diag`")
            return _call("diag", arg)
        if cls == "dot":
            bambi_dot = self._try_bambi_design_dot(var, set())
            if bambi_dot is not None:
                return bambi_dot
            return self._normalize_product(var, set())
        if cls == "sum":
            return self._in_dtype(var, self._normalize_sum(op, inputs[0]))
        if cls in ("subtensor", "advancedsubtensor"):
            idx_list = getattr(op, "idx_list", None)
            if idx_list is None:
                idx_list = tuple(range(len(inputs) - 1))
            base = self._normalize(inputs[0])
            self._require_named_axes(inputs[0], base)
            elems = []
            arrays: list[int] = []
            next_input = 1
            for pos, entry in enumerate(idx_list):
                if isinstance(entry, int):
                    idx_var = inputs[1 + entry]
                    is_position = True
                elif isinstance(entry, slice):
                    idx_var = entry
                    is_position = False
                else:
                    # PyTensor >= 2.38 stores Type objects (e.g. ScalarType(int64)) in `idx_list`.
                    idx_var = inputs[next_input]
                    next_input += 1
                    is_position = True
                bambi_idx = (
                    self._try_bambi_const_index(base, pos, idx_var)
                    if is_position and cls == "advancedsubtensor"
                    else None
                )
                if bambi_idx is not None:
                    elem = bambi_idx
                    arrays.append(pos)
                else:
                    elem = self._index_elem(idx_var)
                    if is_position:
                        self._require_named_axes(idx_var, elem)
                        if cls == "advancedsubtensor":
                            arrays.append(pos)
                elems.append(elem)
            # NumPy moves the axis of array indices that a slice separates to the front.
            if arrays and arrays != list(range(arrays[0], arrays[-1] + 1)):
                raise NotImplementedError("cannot translate array indices separated by a slice")
            return self._index(base, elems)
        raise NotImplementedError(f"unsupported PyMC expression node: {op} in {var!r}")

    def _try_bambi_const_index(self, base: Any, pos: int, idx_var: Any) -> PyMcExpr | None:
        """Lift a Bambi constant 1D integer group-index array when unambiguous."""
        cdata = _constant_data(idx_var)
        if cdata is None or getattr(cdata, "ndim", 0) != 1:
            return None
        if getattr(cdata.dtype, "kind", "") not in ("i", "u"):
            return None
        # Keep uniform constant arrays rejecting (e.g. `np.zeros(2, int)`).
        flat = cdata.reshape(-1).tolist()
        if not flat or all(v == flat[0] for v in flat[1:]):
            return None
        base_dims = self._dims_of(base)
        if pos >= len(base_dims):
            return None
        target_dim = base_dims[pos]
        target_size = self._coord_size(target_dim)
        if target_size is not None and any(v < 0 or v >= target_size for v in flat):
            return None
        # Require an enclosing 1D target dim whose size matches `len(flat)`.
        obs_dim = next(
            (d for d in self._current_target_dims if self._coord_size(d) == len(flat)),
            None,
        )
        if obs_dim is None:
            return None
        ref = self._lift_const_data(cdata, (obs_dim,), is_int=True, hint="idx")
        self.index_of[str(ref.name)] = target_dim
        return ref

    def _try_bambi_design_dot(self, dot_var: Any, removed: set[int]) -> Any | None:
        """Recognize Bambi's `Dot(X_const_(N,P), v)` (with or without `ExpandDims`/`Squeeze`)."""
        if removed not in ({-1}, set()):
            return None
        lhs, rhs = dot_var.owner.inputs
        x_const = _constant_data(lhs)
        if x_const is None or getattr(x_const, "ndim", 0) != 2:
            return None
        if removed == set() and getattr(rhs, "ndim", 0) != 1:
            return None
        n_rows, n_cols = int(x_const.shape[0]), int(x_const.shape[1])
        obs_dim = next(
            (d for d in self._current_target_dims if self._coord_size(d) == n_rows),
            None,
        )
        if obs_dim is None:
            return None
        # Unwrap outer ExpandDims{axis=1} on rhs
        rhs_inner = _strip_new_axes(rhs)
        # Collect 1D pieces (either a single scalar/1D var, `Join(axis=0, ...)`, or `MakeVector(...)`)
        join_inputs = _apply_of(rhs_inner, "Join")
        make_vec_inputs = _apply_of(rhs_inner, "MakeVector")
        if join_inputs is not None:
            axis_val = _constant_data(join_inputs[0])
            if axis_val is None or int(axis_val) != 0:
                return None
            raw_pieces = join_inputs[1:]
        elif make_vec_inputs is not None:
            raw_pieces = make_vec_inputs
        else:
            raw_pieces = [rhs_inner]

        terms: list[Any] = []
        col_cursor = 0
        for piece in raw_pieces:
            unwrapped = _strip_new_axes(piece)
            p_node = self._normalize(unwrapped)
            p_dims = self._dims_of(p_node)
            if not p_dims:
                if col_cursor >= n_cols:
                    return None
                col_vec = x_const[:, col_cursor]
                col_cursor += 1
                col_ref = self._lift_const_data(col_vec, (obs_dim,), is_int=False, hint="X")
                terms.append(_call("mul", col_ref, p_node))
            elif len(p_dims) == 1:
                p_size = self._coord_size(p_dims[0])
                if p_size is None or col_cursor + p_size > n_cols:
                    return None
                block = x_const[:, col_cursor : col_cursor + p_size]
                col_cursor += p_size
                block_ref = self._lift_const_data(
                    block, (obs_dim, p_dims[0]), is_int=False, hint="X"
                )
                terms.append(_call("matmul", block_ref, p_node))
            else:
                return None
        if col_cursor != n_cols or not terms:
            return None
        acc = terms[0]
        for t in terms[1:]:
            acc = _call("add", acc, t)
        return acc

    def _normalize_product(self, var: Any, removed: set[int]) -> Any:
        """Normalize the matrix product `var`, of which a squeeze drops the axes `removed`.

        PyTensor computes a product with a vector by adding an axis to it and dropping that
        axis from the result. No other axis of the operands may be unnamed.
        """
        args = [self._normalize(i) for i in var.owner.inputs]
        added: set[int] = set()
        for arg, i, axis in zip(args, var.owner.inputs, (-2, -1)):
            unnamed = _unnamed_axes(i, self._dims_of(arg))
            if unnamed - {axis}:
                raise NotImplementedError("cannot translate a product over an unnamed axis")
            added |= unnamed
        if added != removed:
            raise NotImplementedError("cannot translate a product with an unnamed axis")
        node = self._apply("matmul", args, var)
        if len(self._dims_of(node)) != var.ndim - len(removed):
            raise NotImplementedError("cannot translate an outer product")
        return self._in_dtype(var, node)

    def _in_dtype(self, var: Any, node: Any) -> Any:
        """`node`, the translation of the result `var` of an operation, if its type is exact.

        `.num` computes in double precision. A result in a narrower type can be rounded or
        wrap around, and its value then even depends on how PyTensor rewrites the graph.
        """
        dtype = str(var.dtype)
        if "int" in dtype and _is_op(node, "pow"):
            exponent = self._constant(node.args[1])
            if exponent is None or exponent < 0:  # PyTensor rounds `n ** -1` to 0
                raise NotImplementedError("cannot translate a negative integer power")
        value = self._constant(node)
        if dtype in ("float64", "bool") or (value is not None and _fits_dtype(value, dtype)):
            return node
        if value is not None or "int" not in dtype:
            raise NotImplementedError(
                f"cannot translate {dtype} arithmetic that `.num` does in double precision; "
                "use float64 data and constants, and `pytensor.config.floatX = 'float64'`"
            )
        return node

    @staticmethod
    def _align(operands: list[tuple[Any, tuple[str, ...]]]) -> tuple[str, ...]:
        """Named dims of the broadcast of PyTensor `operands`, given each one's own dims.

        PyTensor aligns axes by position from the right, and `.num` by name. Raises
        where the two disagree.
        """
        names: dict[int, str] = {}
        for var, dims in operands:
            for axis, dim in _axis_names(var, dims).items():
                if names.setdefault(axis, dim) != dim:
                    raise NotImplementedError(
                        f"PyMC broadcasts dim {dim!r} against dim {names[axis]!r}; "
                        "`.num` aligns dims by name"
                    )
        return tuple(names[axis] for axis in sorted(names))

    def _normalize_sum(self, op: Any, arg: Any) -> Any:
        """`(a * b).sum(axis=-1)` is a row-wise inner product. Other sums have no translation."""
        node = self._normalize(arg)
        if tuple(op.axis or ()) == (arg.ndim - 1,) and _is_op(node, "mul"):
            lhs, rhs = node.args
            ld, rd = self._dims_of(lhs), self._dims_of(rhs)
            if ld and rd and ld[-1] == rd[-1]:
                self._require_last_axis(arg, node)
                return self._product("dot", lhs, rhs)
        raise NotImplementedError("only sums of the form `(a * b).sum(axis=-1)` are supported")

    # ---------------------------------------------------------- named dims

    def _dims_of(self, node: Any) -> tuple[str, ...]:
        if not isinstance(node, PyMcExpr):
            return ()
        if node.op == "ref":
            return self.dims[str(node.name)]
        if node.op in ("zeros", "ones"):
            return node.dims
        if node.op == "diag":
            if node.dims:
                return node.dims * 2
            arg_dims = self._dims_of(node.args[0])
            return (*arg_dims, *arg_dims[-1:])
        if node.op == "index":
            base, *elems = node.args
            out: list[str] = []
            base_dims = self._dims_of(base)
            for pos, dim in enumerate(base_dims):
                elem = elems[pos] if pos < len(elems) else _FULL_SLICE
                new = (dim,) if elem == _FULL_SLICE else self._dims_of(elem)
                out += [d for d in new if elem == _FULL_SLICE or d not in out]
            return tuple(out)
        dims = [self._dims_of(a) for a in node.args]
        if node.op == "matmul":
            ld, rd = dims
            return (*ld[:-1], *rd[:-2], *(rd[-1:] if len(rd) > 1 else ()))
        if node.op == "dot":
            dims = [d[:-1] for d in dims]
        longest = max(dims, key=len, default=())
        extra = [d for ds in dims for d in ds if d not in longest]
        return (*longest, *dict.fromkeys(extra))

    def _check_dims(
        self, name: str, expr: Any, dims: tuple[str, ...], *, event_rank: int = 0
    ) -> None:
        """Require that `expr`, without its last `event_rank` dims, broadcasts to `dims`."""
        rest = iter(dims)
        read = self._dims_of(expr)
        if not all(dim in rest for dim in read[: len(read) - event_rank]):
            raise ValueError(f"{name!r} has dims {dims}, but reads a value with dims {read}")

    def _vector_dim(self, node: Any, what: str) -> None:
        """Require that `node` is a vector over a named dim."""
        if not self._dims_of(node) and not isinstance(node, Expr):
            raise ValueError(
                f"{what} is a constant or a value without a named dim; "
                "register the array with `pm.Data(..., dims=...)`"
            )

    def _require_named_axes(self, var: Any, node: Any) -> None:
        """Require that the axes of PyTensor `var` are exactly the named dims of its `node`.

        An index selects by position, so an axis that `x[None, :]` adds would shift it.
        """
        if var.ndim != len(self._dims_of(node)):
            raise NotImplementedError("cannot translate an index that involves an unnamed axis")

    def _require_last_axis(self, var: Any, node: Any) -> None:
        """Require that the last axis of PyTensor `var` is the last named dim of its `node`."""
        dims = self._dims_of(node)
        if dims and _axis_names(var, dims).get(-1) != dims[-1]:
            raise NotImplementedError("cannot translate a reduction over an unnamed axis")

    def _infer_index_types(self) -> None:
        """Find which data indexes which dim, and which dims are indexed by position."""
        trees = list(self.det_exprs.values())
        for site in self.sites.values():
            trees += self._site_exprs(site)
        while trees:
            node = trees.pop()
            if not isinstance(node, PyMcExpr):
                continue
            trees += node.args
            if node.op != "index":
                continue
            base, *elems = node.args
            for dim, elem in zip(self._dims_of(base), elems):
                if _is_scalar(elem):
                    size = self._coord_size(dim)
                    if size is not None and elem >= size:
                        raise IndexError(f"index {elem} is out of bounds for dim {dim!r}")
                    self.seq_dims.add(dim)
                elif _is_op(elem, "ref") and elem.name in self.data_types:
                    if self.index_of.setdefault(elem.name, dim) != dim:
                        raise ValueError(
                            f"data {elem.name!r} indexes both {self.index_of[elem.name]!r} "
                            f"and {dim!r}"
                        )

    # ------------------------------------------------------------ rendering

    def _render(self, node: Any, plates: _Plates) -> Expr:
        """Render the element of `node` that belongs to the current `plates`."""
        if isinstance(node, Expr):
            return node
        if _is_scalar(node):
            return literal(node)
        if node.op == "ref":
            return self._render_indexed(
                Expr(self._num_ident(node.name)), self._dims_of(node), [], plates
            )
        if node.op == "index":
            base, *elems = node.args
            return self._render_indexed(
                self._render(base, ()), self._dims_of(base), elems, plates
            )
        if node.op == "select":
            c, t, f = (self._render(a, plates) for a in node.args)
            plate_dims = {d for _, d in plates}
            out_dims = [d for d in self._dims_of(node) if d not in plate_dims]
            then_dims = [d for d in self._dims_of(node.args[1]) if d not in plate_dims]
            if out_dims and not then_dims:
                t = t * ones(*(self._num_ident(d) for d in out_dims))
            return select(c, t, f)
        if node.op in ("zeros", "ones"):
            rest = [d for d in node.dims if d not in {dim for _, dim in plates}]
            if not rest:
                return Expr("0" if node.op == "zeros" else "1")
            return (zeros if node.op == "zeros" else ones)(*rest)
        if node.op == "neg":
            return -self._render(node.args[0], plates)
        if node.op in _BINARY_OPS:
            lhs, rhs = (self._render(a, plates) for a in node.args)
            return _BINARY_OPS[node.op](lhs, rhs)
        if node.op == "diag":
            arg = node.args[0]
            if node.dims:
                return diag(self._render(arg, plates), node.dims[0])
            return diag(self._render_along(arg, -1, plates))
        if node.op in ("matmul", "dot"):
            return self._render_product(node, plates)
        if node.op == "softmax":
            inner = self._render_along(node.args[0], -1, plates)
        else:
            inner = self._render(node.args[0], plates)
        return Expr(f"{node.op}({inner.render()})")

    def _render_product(self, node: PyMcExpr, plates: _Plates) -> Expr:
        lhs, rhs = node.args
        rd = self._dims_of(rhs)
        left = self._render_along(lhs, -1, plates)
        right = self._render_along(rhs, -1 if node.op == "dot" or len(rd) < 2 else -2, plates)
        if node.op == "matmul":
            return left @ right
        in_plates = {dim for _, dim in plates}
        ranks = [sum(d not in in_plates for d in self._dims_of(a)[:-1]) for a in (lhs, rhs)]
        if min(ranks) > 0:
            raise NotImplementedError("a row-wise `dot` must be used inside a plate over the rows")
        return dot(left, right)

    def _render_along(self, node: Any, axis: int, plates: _Plates) -> Expr:
        """Render `node` with `axis` kept whole, because the enclosing operator consumes it."""
        dims = self._dims_of(node)
        if not dims:
            return self._render(node, plates)
        dim = dims[axis]
        if dims.count(dim) == 1 or all(d != dim for _, d in plates):
            return self._render(node, tuple(p for p in plates if p[1] != dim))
        if _is_op(node, "ref") and axis == -1:
            # Square matrix: only the leading axis belongs to the plate.
            return self._render_indexed(Expr(str(node.name)), dims[:-1], [], plates)
        raise NotImplementedError(f"cannot tell the two {dim!r} axes of an expression apart")

    def _render_indexed(
        self, base: Expr, dims: tuple[str, ...], elems: list[Any], plates: _Plates
    ) -> Expr:
        """Index `base` by `elems` and, on the axes that are left, by the plate variables."""
        free_plates = list(plates)
        out: list[Any] = []
        skipped = False
        for pos, dim in enumerate(dims):
            elem = elems[pos] if pos < len(elems) else _FULL_SLICE
            if elem == _FULL_SLICE:
                found = [p for p in free_plates if p[1] == dim]
                if len(found) > dims.count(dim) - dims[:pos].count(dim):
                    raise NotImplementedError(f"cannot tell the two {dim!r} plates apart")
                if not found:
                    skipped = True
                    continue
                free_plates.remove(found[0])
                elem_out: Any = Expr(found[0][0])
            else:
                elem_out = self._render(elem, plates)
            if skipped:
                raise NotImplementedError(
                    f"`.num` cannot index dim {dim!r} of `{base.render()}` "
                    "and keep an earlier dim whole"
                )
            out.append(elem_out)
        return base[tuple(out)] if out else base

    # ---------------------------------------------------- random variables

    def _site(self, rv: Any) -> _Site:
        name = str(getattr(rv, "name", None) or "")
        if isinstance(rv, PyMcExpr):
            return self._site_from_signature(rv, name)
        return self._site_from_op(rv, name)

    def _site_from_signature(self, rv: Any, name: str) -> _Site:
        """Bind the arguments of a duck-typed RV to the PyMC signature of its family."""
        dist_name, args, kwargs = str(rv.dist_name), list(rv.params), dict(rv.kwargs)
        kwargs.pop("initval", None)
        trunc, weight = kwargs.pop("trunc", None), kwargs.pop("weight", None)
        if _family_key(dist_name) == "truncated":
            inner = kwargs.pop("dist", None) if "dist" in kwargs else args.pop(0)
            if isinstance(inner, PyMcExpr):
                kwargs = {**dict(zip(("lower", "upper"), args)), **kwargs}
                dist_name, args = str(inner.dist_name), list(inner.params)
                bounds = (kwargs.pop("lower", None), kwargs.pop("upper", None))
                kwargs = {**inner.kwargs, **kwargs}
                trunc = trunc or bounds
            else:
                dist_name = str(inner)
        key = _family_key(dist_name)
        family = _FAMILIES.get(key)
        if family is None:
            if dist_name != dist_name.lower():
                raise NotImplementedError(f"unsupported PyMC distribution {dist_name!r} on {name!r}")
            # A `.num` family by its own name. The `.num` checker validates it.
            family = _Family(dist_name, tuple(f"arg{i}" for i in range(len(args))))
        if "lower" not in family.params and ("lower" in kwargs or "upper" in kwargs):
            trunc = trunc or (kwargs.pop("lower", None), kwargs.pop("upper", None))

        if len(args) > len(family.params):
            raise TypeError(f"{dist_name} takes {len(family.params)} parameters, got {len(args)}")
        params = dict(zip(family.params, args))
        for param in set(params) & set(kwargs):
            raise TypeError(f"{name!r} got two values for {param!r}")
        # A Cholesky factor in the covariance slot can only be meant as the factor.
        if key == "mvnormal" and "cov" in params and self._is_chol(self._normalize(params["cov"])):
            params["chol"] = params.pop("cov")
        params.update(kwargs)
        sd_dist = params.pop("sd_dist", None)
        params = {k: self._normalize(v) for k, v in params.items() if v is not None}
        if sd_dist is not None:
            params["sd_dist"] = sd_dist
        return self._make_site(name, key, family, params, rv.support, trunc, weight)

    def _site_from_op(self, rv: Any, name: str) -> _Site:
        """Read the parameters of a PyTensor random variable."""
        key = self._rv_key(rv)
        inputs = list(rv.owner.inputs)
        if key == "lkjcholeskycov":
            size, eta, sd_dist = inputs[1:4]
            params = {
                "eta": self._normalize(eta),
                "n": self._normalize(size),
                "sd_dist": sd_dist,
            }
            return self._make_site(name, key, _FAMILIES[key], params, None, None, None)
        is_truncated_normal = key == "truncatednormal"
        family = _FAMILIES.get("normal" if is_truncated_normal else key)
        if family is None:
            raise NotImplementedError(
                f"unsupported PyMC/PyTensor distribution op {type(rv.owner.op).__name__!r} "
                f"on RV {name!r}"
            )
        names = _RV_OP_PARAMS.get(key, family.params)
        values = inputs[2:]  # after the generator and the size
        if len(values) != len(names):
            raise NotImplementedError(f"unexpected parameters of {key!r} on RV {name!r}")
        if key == "mvnormal":
            chol = _gram_factor(values[1])
            if chol is not None:
                params = {"mu": self._normalize(values[0]), "chol": self._normalize(chol)}
                return self._make_site(name, key, family, params, None, None, None)
        # PyMC lowers `Exponential(lam)` and `Gamma(alpha, beta)` via `scale = Reciprocal(rate)`.
        # Unwrap `Reciprocal(inner)` before normalizing so PyTensor >= 2.38's float32 scalar
        # constants (e.g. `3.0`) do not fail precision checks on `1 / 3.0`.
        unwrapped_rate = False
        if key in ("exponential", "gamma"):
            scale_idx = 0 if key == "exponential" else 1
            rec_in = _apply_of(_strip_new_axes(values[scale_idx]), "Reciprocal")
            if rec_in is not None:
                values[scale_idx] = rec_in[0]
                unwrapped_rate = True
        params = {}
        for n, v in zip(names, values):
            cdata = _constant_data(v)
            if (
                cdata is not None
                and getattr(cdata, "ndim", 0) == 1
                and len(self.dims.get(name, ())) == 1
                and int(cdata.shape[0]) == self._coord_size(self.dims[name][0])
                and len(set(cdata.reshape(-1).tolist())) > 1
            ):
                params[n] = self._lift_const_data(
                    cdata, self.dims[name], is_int=False, hint=f"{name}_{n}"
                )
            else:
                params[n] = self._normalize(v)
        if name and key == "categorical":
            self._align_batch(rv, name, values[0], params["p"])
        elif name:
            operands = [(v, self._dims_of(params[n])) for n, v in zip(names, values)]
            self._align([(rv, self.dims[name]), *(operands[:1] if family.event_rank else operands)])
        if params.pop("loc", 0) != 0:
            raise NotImplementedError(f"{key!r} with a nonzero location on RV {name!r}")
        if key == "exponential" and unwrapped_rate:
            params["lam"] = params.pop("scale")
        if key == "gamma":
            params["beta"] = params.pop("scale") if unwrapped_rate else _reciprocal(params.pop("scale"))
        if key == "negativebinomial":
            params = {"mu": self._neg_binomial_mean(**params), "alpha": params["n"]}
        trunc = (params.pop("lower"), params.pop("upper")) if is_truncated_normal else None
        return self._make_site(name, key, family, params, None, trunc, None)

    def _align_batch(self, rv: Any, name: str, probs: Any, node: Any) -> None:
        """Require that the leading axes of `probs` have the dims of the variable `name`."""
        self._vector_dim(node, f"{name!r}: the probability vector of a `Categorical`")
        self._require_last_axis(probs, node)
        own = _axis_names(rv, self.dims[name])
        for axis, dim in _axis_names(probs, self._dims_of(node)).items():
            if axis != -1 and own.get(axis + 1) != dim:
                raise NotImplementedError(
                    f"{name!r} has dims {self.dims[name]}, "
                    f"but its probabilities have dims {self._dims_of(node)}"
                )

    @staticmethod
    def _neg_binomial_mean(n: Any, p: Any) -> Any:
        """Mean of the negative binomial with `n` successes of probability `p`."""
        if _is_op(p, "sigmoid") and _is_op(p.args[0], "sub"):  # sigmoid(log(n) - log(mu))
            lhs, rhs = p.args[0].args
            if lhs == _call("log", n) and _is_op(rhs, "log"):
                return rhs.args[0]
        if _is_op(p, "div") and p.args[0] == n and _is_op(p.args[1], "add"):  # n / (mu + n)
            lhs, rhs = p.args[1].args
            if n in (lhs, rhs):
                return lhs if rhs == n else rhs
        return _call("div", _call("mul", n, _call("sub", 1, p)), p)

    def _make_site(
        self,
        name: str,
        key: str,
        family: _Family,
        params: dict[str, Any],
        support: str | None,
        trunc: Any,
        weight: Any,
    ) -> _Site:
        """Reduce PyMC's alternative parametrizations to the parameters of `family`."""
        if "logit_p" in params and "p" in family.params:
            link = "softmax" if key == "categorical" else "sigmoid"
            params["p"] = _call(link, params.pop("logit_p"))
        if "scale" in params and "lam" in family.params:
            params["lam"] = _reciprocal(params.pop("scale"))
        if "tau" in params and "sigma" in family.params:
            params["sigma"] = _call("pow", params.pop("tau"), -0.5)
        if key == "mvnormal" and "cov" not in params:
            for alternative in ("chol", "tau"):
                if alternative in params:
                    family = _FAMILIES["mvnormalchol" if alternative == "chol" else "mvnormalprec"]
        if key == "mvnormal" and self._is_chol(params.get("cov")):
            raise ValueError(f"{name!r}: `cov=` is a Cholesky factor; pass it as `chol=`")
        if "chol" in params:
            self._check_chol(name, params["chol"])
        params = {**family.defaults, **params}
        optional = {"n", "sd_dist"} if key == "lkjcholeskycov" else set()
        if set(params) - optional != set(family.params) - optional:
            raise TypeError(
                f"{name!r}: {family.num} needs parameters {family.params}, got {tuple(params)}"
            )
        if trunc is not None:
            bounds = [None if b is None else self._normalize(b) for b in trunc]
            bounds = [None if isinstance(b, float) and math.isinf(b) else b for b in bounds]
            trunc = tuple(bounds) if any(b is not None for b in bounds) else None
        weight = None if weight is None else self._normalize(weight)
        if family.num in _OPEN_RANGES:
            pos, upper = _OPEN_RANGES[family.num]
            param = family.params[pos]
            is_link = _is_op(params[param], _LINKS[family.num][0])
            if not is_link:
                value = self._constant(params[param])
                if value is not None and not 0 < value < upper:
                    raise ValueError(
                        f"{name!r}: `{family.num}` has strict interior support and needs "
                        f"0 < {param} < {upper}, got the constant {value}"
                    )
                lifted_arr = (
                    self._lifted_const_arrays.get(str(params[param].name))
                    if _is_op(params[param], "ref")
                    else None
                )
                if lifted_arr is not None:
                    flat = lifted_arr.reshape(-1).tolist()
                    bad = [v for v in flat if not (0 < float(v) < upper)]
                    if bad:
                        raise ValueError(
                            f"{name!r}: `{family.num}` has strict interior support and needs "
                            f"0 < {param} < {upper} for every element, got {bad[0]}"
                        )
        # Check positivity for lifted constant parameter arrays on positive-parameter families too.
        for p_name, p_node in params.items():
            if not _is_op(p_node, "ref") or str(p_node.name) not in self._lifted_const_arrays:
                continue
            if p_name in ("sigma", "beta", "alpha", "lam", "nu", "b", "a") and family.num in (
                "normal",
                "half_normal",
                "exponential",
                "half_cauchy",
                "cauchy",
                "student_t",
                "half_student_t",
                "gamma",
                "inv_gamma",
                "log_normal",
                "weibull",
                "laplace",
                "beta",
                "dirichlet",
                "neg_binomial_2",
                "neg_binomial_2_log",
            ):
                if family.num == "cauchy" and p_name == "alpha":
                    continue  # Cauchy location can be any real
                arr = self._lifted_const_arrays[str(p_node.name)]
                flat = arr.reshape(-1).tolist()
                bad = [v for v in flat if not (math.isfinite(float(v)) and float(v) > 0.0)]
                if bad:
                    raise ValueError(
                        f"{name!r}: `{family.num}` requires strictly positive `{p_name}` "
                        f"for every element, got {bad[0]}"
                    )
        return _Site(name, key, family, params, self.dims.get(name, ()), support, trunc, weight)

    def _constant(self, node: Any) -> float | None:
        """Value of an expression that reads no variables, or NaN if it cannot be computed."""
        if _is_scalar(node):
            return node
        if not isinstance(node, PyMcExpr):
            return None
        if node.op == "ref":
            return self._constant(self.det_exprs.get(str(node.name)))
        if node.op in ("zeros", "ones"):
            return int(node.op == "ones")
        if node.op == "index":
            return self._constant(node.args[0])
        fn = _CONSTANT_OPS.get(node.op)
        args = [self._constant(a) for a in node.args]
        if any(a is None for a in args):
            return None
        if fn is None:
            return math.nan
        try:
            value = fn(*args)
        except (ArithmeticError, ValueError):
            return math.nan
        return value if _is_scalar(value) else math.nan

    def _is_positive(self, node: Any) -> bool:
        """Whether every element of `node` is proven to be positive."""
        value = self._constant(node)
        if value is not None:
            return value > 0
        if not isinstance(node, PyMcExpr):
            return False
        if node.op == "ref":
            name = str(node.name)
            if name in self.det_exprs:
                return self._is_positive(self.det_exprs[name])
            if name in {f"{chol}_stds" for chol in self.packed_chol}:
                return True
            rv = next((rv for rv in self.free if str(rv.name) == name), None)
            if rv is None:
                return False
            if getattr(rv, "support", None) is not None:
                return str(rv.support).lower() in ("positive", "unit")
            family = _FAMILIES.get(self._rv_key(rv))
            return family is not None and family.support in (Positive, Unit)
        if node.op in ("exp", "sigmoid", "softplus"):
            return True
        if node.op in ("sqrt", "square", "abs", "add", "mul", "div"):
            return all(self._is_positive(a) for a in node.args)
        return node.op in ("index", "pow") and self._is_positive(node.args[0])

    def _check_chol(self, name: str, chol: Any) -> None:
        """Require a proven Cholesky factor. Raw `.num` text is taken as it is."""
        if isinstance(chol, Expr):
            return
        problem = None
        if not self._is_chol(chol):
            problem = "is not known to be lower triangular"
        elif not self._has_positive_diagonal(chol):
            problem = "is not known to have a positive diagonal"
        if problem:
            raise NotImplementedError(
                f"{name!r}: the Cholesky factor of its covariance {problem}. Use the factor of an "
                "`LKJCholeskyCov`, or register the covariance matrix with `pm.Data` and pass it as `cov=`"
            )

    def _has_positive_diagonal(self, chol: Any) -> bool:
        if _is_op(chol, "ref") and chol.name in self.det_exprs:
            return self._has_positive_diagonal(self.det_exprs[chol.name])
        if _is_op(chol, "matmul"):
            scales, factor = chol.args
            return self._is_positive(scales.args[0]) and self._has_positive_diagonal(factor)
        return True  # an LKJ factor

    def _is_chol(self, node: Any) -> bool:
        """Whether `node` is an LKJ Cholesky factor, or a diagonal matrix times one."""
        if _is_op(node, "ref"):
            if node.name in self.det_exprs:
                return self._is_chol(self.det_exprs[node.name])
            var = self.registry.get(node.name)
            is_rv = var is not None and any(var is rv for rv in self.free)
            return is_rv and self._rv_key(var) in ("lkjcholeskycov", "lkjcorrchol")
        return (
            _is_op(node, "matmul") and _is_op(node.args[0], "diag") and self._is_chol(node.args[1])
        )

    def _site_exprs(self, site: _Site) -> list[Any]:
        exprs = [v for k, v in site.params.items() if k != "sd_dist"]
        exprs += [e for e in (*(site.trunc or ()), site.weight) if e is not None]
        if "sd_dist" in site.params:
            exprs += self._site_exprs(self._sd_site(site))
        return exprs

    def _site_refs(self, site: _Site) -> Iterator[str]:
        for expr in self._site_exprs(site):
            yield from _refs(expr)

    # -------------------------------------------------------------- emission

    def _plates_for(self, dims: tuple[str, ...]) -> _Plates:
        plates: list[tuple[str, str]] = []
        taken = {*self.dims, *self.coords}
        for dim in dims:
            if dim in ("School", "Group"):
                preferred = "g"
            elif dim in ("T", "Time"):
                preferred = "t"
            else:
                preferred = "i"
            candidates = (preferred, *"ijklmn", *(f"i{n}" for n in range(len(taken) + 1)))
            var = next(c for c in candidates if c not in taken)
            taken.add(var)
            plates.append((var, dim))
        return tuple(plates)

    def _emit_free(self, site: _Site) -> None:
        if site.family.num == "lkj_corr_chol":
            self._emit_lkj(site)
            return
        batch, event = self._split_dims(site)
        plates = self._plates_for(batch)
        support = self._support(site, event)
        with ExitStack() as stack:
            index = tuple(
                stack.enter_context(self.out.plate(var, self._num_ident(dim)))
                for var, dim in plates
            )
            dist = self._dist(site, plates, event)
            self.out.rv(self._num_ident(site.name), dist, support=support, index=index or None)

    def _emit_observed(self, site: _Site) -> None:
        batch, event = self._split_dims(site)
        plates = self._plates_for(batch)
        data_name = self.alias[site.name]
        with ExitStack() as stack:
            for var, dim in plates:
                stack.enter_context(self.out.plate(var, self._num_ident(dim)))
            target = self._render(PyMcExpr("ref", name=data_name), plates)
            self.out.observe(target, self._dist(site, plates, event))

    def _emit_lkj(self, site: _Site) -> None:
        dim = self.dims[site.name][0]
        corr_name = f"{site.name}_corr_chol" if "sd_dist" in site.params else site.name
        if corr_name != site.name:
            scales = self._sd_site(site)
            for name in (scales.name, corr_name):
                var = self.registry.get(name)
                if var is not None and name not in self.lkj_dets:
                    raise ValueError(f"{name!r} is needed for the parts of {site.name!r}")
            self._emit_free(scales)
        dist = Dist("lkj_corr_chol", (self._render(site.params["eta"], ()),))
        self.out.rv(corr_name, dist, support=CholCorr(dim))
        if corr_name != site.name:
            self.out.bind(site.name, diag(Expr(f"{site.name}_stds")) @ Expr(corr_name))

    def _sd_site(self, site: _Site) -> _Site:
        """The prior of the scales of an `LKJCholeskyCov`."""
        sd_dist = site.params["sd_dist"]
        if getattr(sd_dist, "name", None) in self.registry:
            raise ValueError(
                f"{site.name!r}: `sd_dist` must be an unregistered distribution "
                "(`pm.Exponential.dist(1.0)`), not a variable of the model"
            )
        scales = self._site(sd_dist)
        if scales.family.support != Positive:
            raise ValueError(f"{site.name!r}: `sd_dist` must be a positive distribution")
        scales.name = f"{site.name}_stds"
        scales.dims = self.dims[site.name][:1]
        return scales

    def _split_dims(self, site: _Site) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Split the dims of a variable into plates and the event dims of its family."""
        rank = site.family.event_rank
        if not rank:
            return site.dims, ()
        if len(site.dims) >= rank:
            batch, event = site.dims[:-rank], site.dims[-rank:]
            if set(batch) & set(event):
                raise NotImplementedError(f"{site.name!r} repeats a dim: {site.dims}")
            return batch, event
        for param in site.params.values():
            dims = self._dims_of(param)
            if dims:
                return (), dims[-rank:]
        raise ValueError(f"{site.name!r} is a vector; give it `dims=`")

    def _support(self, site: _Site, event: tuple[str, ...]) -> TypeSpec | None:
        if site.support is not None:
            support = _SUPPORT_CONSTRUCTORS.get(site.support.lower())
            if support is None:
                raise ValueError(f"{site.name!r}: unknown support {site.support!r}")
            return support[event] if event else support
        if site.family.num == "dirichlet":
            return Simplex(event[0])
        return Real[event] if event else site.family.support

    def _dist(self, site: _Site, plates: _Plates, event: tuple[str, ...]) -> Dist:
        num = site.family.num
        args = [site.params[p] for p in site.family.params]
        if num in _LINKS:
            inverse_link, pos, link_family = _LINKS[num]
            if _is_op(args[pos], inverse_link):
                num, args[pos] = link_family, args[pos].args[0]
        if event:
            rendered = [self._vector(args[0], event[0], plates)]
            for matrix in args[1:]:
                dims = self._dims_of(matrix)
                if len(dims) < 2 and not isinstance(matrix, Expr):
                    raise ValueError(f"{site.name!r}: the matrix of `{num}` has no named dims")
                if dims and dims[-2:] != event * 2:
                    raise ValueError(
                        f"{site.name!r}: the matrix of `{num}` has dims {dims}, not {event * 2}"
                    )
                rendered.append(self._render(matrix, plates))
        elif num in ("categorical", "categorical_logit"):
            self._vector_dim(args[0], f"{site.name!r}: the probability vector of a `Categorical`")
            self._check_dims(site.name, args[0], site.dims, event_rank=1)
            rendered = [self._render_along(args[0], -1, plates)]
        else:
            rendered = [self._render(a, plates) for a in args]
        for arg in args if site.name and not event and "categorical" not in num else ():
            self._check_dims(site.name, arg, site.dims)
        dist = Dist(num, tuple(rendered))
        if site.trunc is not None:
            dist = dist.trunc(
                *(None if b is None else self._render(b, plates) for b in site.trunc)
            )
        if site.weight is not None:
            dist = dist.weight(self._render(site.weight, plates))
        return dist

    def _vector(self, node: Any, dim: str, plates: _Plates) -> Expr:
        """Render a vector parameter over `dim`. PyMC broadcasts scalars, `.num` does not."""
        rendered = self._render(node, plates)
        if isinstance(node, Expr) or self._dims_of(node)[-1:] == (dim,):
            return rendered
        if _is_scalar(node) and node in (0, 1):
            return (ones if node else zeros)(dim)
        return rendered * ones(dim)


# PyTensor ops that return their first input unchanged
_IDENTITY_OPS = frozenset(
    {"viewop", "tensorcopy", "tensorfromscalar", "scalarfromtensor", "specifyshape", "checkparametervalue", "checkandraise", "assert"}
)


def from_pymc(
    pm_model: Any,
    *,
    name: str | None = None,
    module: str | None = None,
) -> ModelBuilder:
    """Translate a PyMC or duck-typed PyMC-style model into a [`ModelBuilder`].

    Call `.export_num()` on the returned builder to get canonical `.num` source text.
    The module docstring lists the translation rules.

    `.num` densities have strict interior support: a mean of 0 or a probability of 0 or 1 is
    outside the support, although PyMC accepts it. A constant like that raises `ValueError`.
    One that comes from data or from other variables is not checked, and gives the density
    `-inf` in `.num`. See the support contract in the module docstring.

    Raises `TypeError` if `pm_model` is not a model, and `NotImplementedError` or
    `ValueError` if a part of the model has no exact translation.
    """
    if not (hasattr(pm_model, "free_RVs") and hasattr(pm_model, "observed_RVs")):
        hint = "; source text cannot be imported" if isinstance(pm_model, (str, bytes)) else ""
        raise TypeError(
            "from_pymc() expects a `pymc.Model` or `PyMcModel` instance, "
            f"got {type(pm_model).__name__}{hint}"
        )
    model_name = name if name is not None else str(getattr(pm_model, "name", "") or "pymc_model")
    return _PyMcTranslator(pm_model, model_name, module).translate()

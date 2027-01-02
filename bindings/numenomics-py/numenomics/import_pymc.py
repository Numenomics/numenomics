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
    Interval,
    Lower,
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
class PyMcPotential(PyMcExpr):
    """Duck-typed representation of `pm.Potential`."""

    expr: Any = None
    deps: tuple[str, ...] | None = None

    def __init__(
        self,
        name: str,
        expr: Any,
        *,
        deps: tuple[str, ...] | list[str] | str | None = None,
    ) -> None:
        super().__init__(op="potential", args=(expr,), name=name, dims=())
        self.expr = expr
        if deps is None:
            self.deps = None
        elif isinstance(deps, str):
            self.deps = (deps,)
        else:
            self.deps = tuple(str(d) for d in deps)


@dataclass
class PyMcModel:
    """Lightweight duck-typed `pymc.Model` container for testing without PyMC.

    `data` and `rvs` are shorthands. `data` extends `data_vars`. `rvs` takes the
    variables in declaration order and sorts them into free RVs, observed RVs,
    deterministics, and potentials.
    """

    name: str = "pymc_model"
    coords: dict[str, Any] = field(default_factory=dict)
    data_vars: list[Any] = field(default_factory=list)
    free_RVs: list[Any] = field(default_factory=list)
    observed_RVs: list[Any] = field(default_factory=list)
    deterministics: list[Any] = field(default_factory=list)
    potentials: list[Any] = field(default_factory=list)
    named_vars_to_dims: dict[str, tuple[str, ...]] = field(default_factory=dict)
    rvs_to_values: dict[Any, Any] = field(default_factory=dict)
    data: InitVar[Any] = None
    rvs: InitVar[Any] = None

    def __post_init__(self, data: Any, rvs: Any) -> None:
        self.data_vars = [*self.data_vars, *(data or ())]
        self.free_RVs = list(self.free_RVs)
        self.observed_RVs = list(self.observed_RVs)
        self.deterministics = list(self.deterministics)
        self.potentials = list(self.potentials)
        for var in rvs or ():
            if isinstance(var, PyMcDeterministic):
                self.deterministics.append(var)
            elif isinstance(var, PyMcPotential):
                self.potentials.append(var)
            elif isinstance(var, PyMcRV):
                is_free = var.observed is None or var.observed is False
                (self.free_RVs if is_free else self.observed_RVs).append(var)
            else:
                raise TypeError(
                    f"`rvs` expects PyMcRV, PyMcDeterministic, or PyMcPotential, got {var!r}"
                )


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
    "pareto": _Family("pareto", ("alpha", "m"), support=Positive),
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
    "bessel_ive": lambda a, b: Expr(f"bessel_ive({a.render()}, {b.render()})"),
}

_BINARY_ALIASES = {
    "truediv": "div",
    "true_div": "div",
    "power": "pow",
    "neq": "ne",
    "ive": "bessel_ive",
}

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
    "erfcx": "erfcx",
}

_REDUCE_OPS: dict[str, str] = {
    "sum": "sum",
    "mean": "mean",
    "prod": "prod",
    "max": "max",
    "min": "min",
    "logsumexp": "log_sum_exp",
    "log_sum_exp": "log_sum_exp",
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


def _constant_erfcx(a: float) -> float:
    if math.isnan(a):
        return math.nan
    if math.isinf(a):
        return 0.0 if a > 0.0 else math.inf
    if a > 26.0:
        inv = 1.0 / (2.0 * a * a)
        acc = 1.0
        term = 1.0
        for k in range(1, 10):
            term *= -(2 * k - 1) * inv
            acc += term
        return acc / (math.sqrt(math.pi) * a)
    if a < 0.0:
        try:
            two_exp = 2.0 * math.exp(a * a)
        except OverflowError:
            return math.inf
        if math.isinf(two_exp):
            return math.inf
        return two_exp - _constant_erfcx(-a)
    return math.erfc(a) * math.exp(a * a)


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
    "erfcx": _constant_erfcx,
}
def _constant_bessel_ive(v: float, x: float) -> float:
    if (
        isinstance(v, bool)
        or not isinstance(v, (int, float))
        or not math.isfinite(float(v))
        or not float(v).is_integer()
    ):
        raise RuntimeError(f"bessel_ive requires a finite integer order v, got {v!r}")
    try:
        from scipy.special import ive
    except ImportError as exc:
        raise ImportError(
            "scipy is required to evaluate constant bessel_ive(v, x); install scipy"
        ) from exc
    res = float(ive(int(v), float(x)))
    if not math.isfinite(res):
        raise RuntimeError(f"bessel_ive({int(v)}, {x!r}) evaluated to non-finite {res!r}")
    return res


_CONSTANT_OPS: dict[str, Any] = {
    **_BINARY_OPS,
    "neg": lambda a: -a,
    "div": _constant_div,
    "pow": _constant_pow,
    "eq": lambda a, b: a == b,
    "ne": lambda a, b: a != b,
    "lt": lambda a, b: a < b,
    "le": lambda a, b: a <= b,
    "gt": lambda a, b: a > b,
    "ge": lambda a, b: a >= b,
    "and": lambda a, b: bool(a) and bool(b),
    "or": lambda a, b: bool(a) or bool(b),
    "bessel_ive": _constant_bessel_ive,
    "select": lambda c, t, f: t if c else f,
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
            return
        if node.op == "scan":
            # (seq_dim, t_var, carry_var, init_expr, body_expr, collect_all)
            yield from _refs(node.args[3])
            yield from _refs(node.args[4])
            return
        for arg in node.args:
            yield from _refs(arg)


def _pymc_cse_key(node: Any) -> Any:
    """Hashable structural key for `PyMcExpr` trees (safe across all Python versions)."""
    if isinstance(node, PyMcExpr):
        return (
            "PyMcExpr",
            node.op,
            node.name,
            node.dims,
            tuple(_pymc_cse_key(a) for a in node.args),
        )
    if isinstance(node, slice):
        return ("slice", node.start, node.stop, node.step)
    if isinstance(node, tuple):
        return ("tuple", tuple(_pymc_cse_key(a) for a in node))
    if isinstance(node, list):
        return ("list", tuple(_pymc_cse_key(a) for a in node))
    if isinstance(node, Expr):
        return ("Expr", node.render())
    if isinstance(node, float):
        return ("float", repr(node))
    return (type(node).__name__, node)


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
    if type(op).__name__ == op_name:
        return list(owner.inputs)
    scalar_op = getattr(op, "scalar_op", None)
    if scalar_op is not None and type(scalar_op).__name__ == op_name:
        return list(owner.inputs)
    return None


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


def _transpose_2d(var: Any) -> Any | None:
    """`M` when `var` is the 2D transpose of `M` (`MatrixTranspose` or `DimShuffle{(1, 0)}`)."""
    mt = _apply_of(var, "MatrixTranspose")
    if mt is not None and getattr(mt[0], "ndim", None) == 2:
        return mt[0]
    ds = _apply_of(var, "DimShuffle")
    if ds is not None and tuple(var.owner.op.new_order) == (1, 0):
        return ds[0]
    return None


def _dot_or_matmul_inputs(var: Any) -> list[Any] | None:
    """Inputs of `var` if it is a PyTensor `Dot` or `Matmul`."""
    return _apply_of(var, "Dot") or _apply_of(var, "Matmul")


def _cholesky_input(var: Any) -> Any | None:
    """`K` when `var` is a lower-triangular `Cholesky(K)` (with or without `Blockwise`)."""
    owner = getattr(var, "owner", None)
    if owner is None:
        return None
    op = getattr(owner.op, "core_op", owner.op)
    if type(op).__name__ == "Cholesky" and getattr(op, "lower", True):
        return owner.inputs[0]
    return None


def _gram_factor(cov: Any) -> Any | None:
    """`C` when `cov` is the graph `C @ C.T`, which `pm.MvNormal(chol=C)` builds."""
    inputs = _dot_or_matmul_inputs(_strip_new_axes(cov))
    if inputs is None:
        return None
    lhs, rhs = (_strip_new_axes(i) for i in inputs)
    transposed = _transpose_2d(rhs)
    if transposed is None:
        return None
    return lhs if _strip_new_axes(transposed) is lhs else None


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
        self.potentials = list(getattr(pm_model, "potentials", None) or [])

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
        self.pot_exprs: list[tuple[str, Any, tuple[str, ...] | None]] = []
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
        self._synth_dim_counter = 0
        self._synth_dims: set[str] = set()
        self._dim_aliases: dict[str, str] = {}
        self._pure_const_cache: dict[int, Any] = {}
        self._slice_dims: dict[tuple[str, int], str] = {}
        self._slice_index_data: dict[tuple[str, str, int, int], str] = {}
        self._repeat_plate_dims: dict[tuple[str, int], str] = {}
        self._repeat_plate_aliases: dict[str, tuple[str, str]] = {}
        self._stack_dims: set[str] = set()
        self._synth_stack_dims: set[str] = set()
        self._concat_dims: set[str] = set()
        self._lkj_contracted_axes: dict[tuple[str, int], str] = {}
        self._scan_env: dict[int, Any] = {}
        self._scan_origin_ref: dict[int, str] = {}
        self._scan_counter = 0
        self._scan_var_dims: dict[str, tuple[str, ...]] = {}
        self._hoist_counter = 0
        self._hoisted_map: dict[Any, PyMcExpr] = {}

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

    def _synth_dim(self, size: int, hint: str = "dim", *, seq: bool = False) -> str:
        """Create and register a fresh synthetic coordinate dimension of known `size`."""
        clean = re.sub(r"[^A-Za-z0-9_]", "_", hint).strip("_") or "dim"
        if clean[0].isdigit() or clean in _PYMC_NUM_KEYWORDS:
            clean = f"d_{clean}"
        candidate = clean
        while candidate in self.coords or candidate in self.dims or candidate in self.used_num_names:
            self._synth_dim_counter += 1
            candidate = f"{clean}_{self._synth_dim_counter}"
        self.coords[candidate] = range(int(size))
        self._num_ident(candidate)
        self._synth_dims.add(candidate)
        if seq:
            self.seq_dims.add(candidate)
        return candidate

    def _resolve_dim(self, dim: str) -> str:
        cur = dim
        while cur in self._dim_aliases:
            cur = self._dim_aliases[cur]
        return cur

    def _resolve_dims(self, dims: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(self._resolve_dim(d) for d in dims)

    def _try_unify_dims(self, d1: str, d2: str) -> str | None:
        """Unify two dims if identical or if at least one is synthetic and sizes match."""
        r1 = self._resolve_dim(d1)
        r2 = self._resolve_dim(d2)
        if r1 == r2:
            return r1
        s1, s2 = self._coord_size(r1), self._coord_size(r2)
        if s1 is None or s2 is None or s1 != s2:
            return None
        # Never merge two distinct user-declared coordinate dims!
        if r1 not in self._synth_dims and r2 not in self._synth_dims:
            return None
        if r1 not in self._synth_dims:
            self._dim_aliases[r2] = r1
            if r2 in self.seq_dims:
                self.seq_dims.add(r1)
            return r1
        if r2 not in self._synth_dims:
            self._dim_aliases[r1] = r2
            if r1 in self.seq_dims:
                self.seq_dims.add(r2)
            return r2
        self._dim_aliases[r2] = r1
        if r2 in self.seq_dims:
            self.seq_dims.add(r1)
        return r1

    def _is_pure_const_pytensor(self, var: Any) -> bool:
        """True iff `var` is a PyTensor `Apply` graph depending solely on exact float64/int/bool constants."""
        if getattr(var, "owner", None) is None:
            return False
        if id(var) in self._scan_env:
            return False
        name = getattr(var, "name", None)
        if name is not None and self.registry.get(name) is var:
            return False
        _SAFE_DTYPES = frozenset(
            {
                "float64",
                "int64",
                "int32",
                "int16",
                "int8",
                "uint64",
                "uint32",
                "uint16",
                "uint8",
                "bool",
            }
        )
        root_dt = str(getattr(var, "dtype", ""))
        if root_dt and root_dt not in _SAFE_DTYPES:
            return False
        stack = [var]
        seen: set[int] = set()
        found_leaf = False
        while stack:
            cur = stack.pop()
            cid = id(cur)
            if cid in seen:
                continue
            seen.add(cid)
            if cid in self._scan_env:
                return False
            cname = getattr(cur, "name", None)
            if cname is not None and self.registry.get(cname) is cur:
                return False
            dt = str(getattr(cur, "dtype", ""))
            owner = getattr(cur, "owner", None)
            if owner is None:
                # Bare float32 scalar/array constants (e.g. PyTensor 2.x `autocast_float(1.0)`
                # inside `pm.gp.HSGP`) upcast losslessly into float64 subgraphs.
                if dt and dt not in _SAFE_DTYPES and dt != "float32":
                    return False
                if _constant_data(cur) is None:
                    return False
                found_leaf = True
            else:
                if dt and dt not in _SAFE_DTYPES:
                    return False
                op_cls = type(owner.op).__name__.lower()
                if "random" in op_cls or op_cls in ("scan", "sharedvariable"):
                    return False
                # Do not silently fold narrowing casts (e.g. float64 -> int64).
                if op_cls == "elemwise" and type(owner.op.scalar_op).__name__.lower() == "cast":
                    import numpy as np

                    if not np.can_cast(
                        np.dtype(owner.inputs[0].dtype), np.dtype(cur.dtype), "safe"
                    ):
                        return False
                stack.extend(owner.inputs)
        return found_leaf

    def _eval_pure_const_pytensor(self, var: Any) -> Any | None:
        """Evaluate a pure-constant PyTensor `Apply` graph to a concrete NumPy array (cached)."""
        vid = id(var)
        if vid in self._pure_const_cache:
            return self._pure_const_cache[vid]
        if not self._is_pure_const_pytensor(var):
            self._pure_const_cache[vid] = None
            return None
        try:
            import numpy as np
            import pytensor

            fn = pytensor.function([], var, mode="FAST_COMPILE")
            val = np.asarray(fn())
            if val.dtype.kind == "f" and not bool(np.all(np.isfinite(val))):
                self._pure_const_cache[vid] = None
                return None
            self._pure_const_cache[vid] = val
            return val
        except Exception:
            self._pure_const_cache[vid] = None
            return None

    def _eval_const_array(self, var: Any) -> Any | None:
        """Return concrete NumPy scalar/array for a constant or pure-constant PyTensor subgraph."""
        cdata = _constant_data(var)
        if cdata is not None:
            return cdata
        return self._eval_pure_const_pytensor(var)

    def _slice_dim_for(self, base_dim: str, length: int) -> str:
        """Return (or create) the `seq` dim representing a contiguous slice of `base_dim`."""
        key = (base_dim, int(length))
        existing = self._slice_dims.get(key)
        if existing is not None:
            return existing
        self.seq_dims.add(base_dim)
        dim = self._synth_dim(length, f"{base_dim}_s{length}", seq=True)
        self._slice_dims[key] = dim
        return dim

    def _static_shape(self, var: Any) -> tuple[int, ...] | None:
        """Return static positive integer shape of a PyTensor var, or `None` if unknown."""
        var_type = getattr(var, "type", None)
        shape = getattr(var_type, "shape", None)
        if shape is None or len(shape) != self._ndim(var):
            return None
        if all(isinstance(s, int) and s > 0 for s in shape):
            return tuple(int(s) for s in shape)
        return None

    def _prescan_lkj_contractions(self) -> None:
        """Record `(rv_name, axis) -> lkj_dim` when an LKJ factor contracts with an unnamed RV."""
        if not self.packed_chol:
            return
        roots: list[Any] = [
            v
            for v in (*self.observed, *self.dets, *self.potentials)
            if not isinstance(v, PyMcExpr) and getattr(v, "owner", None) is not None
        ]
        visited: set[int] = set()
        stack = list(roots)
        while stack:
            node = stack.pop()
            nid = id(node)
            if nid in visited:
                continue
            visited.add(nid)
            owner = getattr(node, "owner", None)
            if owner is None:
                continue
            dot_in = _dot_or_matmul_inputs(node)
            if dot_in is not None:
                lhs, rhs = (_strip_new_axes(i) for i in dot_in)
                lhs_lkj = self._lkj_name(lhs)
                rhs_lkj = self._lkj_name(rhs)
                if lhs_lkj is not None:
                    dim = self.dims[lhs_lkj][0]
                    rhs_t = _transpose_2d(rhs)
                    if rhs_t is not None and getattr(rhs_t, "name", None) in self.registry:
                        self._lkj_contracted_axes[(str(rhs_t.name), 1)] = dim
                    elif getattr(rhs, "name", None) in self.registry:
                        ax = 0 if self._ndim(rhs) == 1 else max(0, self._ndim(rhs) - 2)
                        self._lkj_contracted_axes[(str(rhs.name), ax)] = dim
                if rhs_lkj is not None:
                    dim = self.dims[rhs_lkj][0]
                    lhs_t = _transpose_2d(lhs)
                    if lhs_t is not None and getattr(lhs_t, "name", None) in self.registry:
                        self._lkj_contracted_axes[(str(lhs_t.name), 0)] = dim
                    elif getattr(lhs, "name", None) in self.registry:
                        self._lkj_contracted_axes[(str(lhs.name), self._ndim(lhs) - 1)] = dim
            stack.extend(owner.inputs)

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
        for idx, pot in enumerate(self.potentials):
            pot_name = str(getattr(pot, "name", None) or f"potential_{idx}")
            explicit_deps = pot.deps if isinstance(pot, PyMcPotential) else None
            inner = pot.expr if isinstance(pot, PyMcPotential) else pot
            prev_target = self._current_target_dims
            self._current_target_dims = ()
            try:
                expr = self._normalize(inner, definition=True)
            finally:
                self._current_target_dims = prev_target
            if not isinstance(pot, PyMcExpr) and self._ndim(pot) > 0:
                unnamed = _unnamed_axes(pot, self._dims_of(expr))
                if unnamed:
                    shape = getattr(getattr(pot, "type", None), "shape", None)
                    if shape is None or len(shape) != self._ndim(pot):
                        raise NotImplementedError(
                            f"cannot determine static shape for potential {pot_name!r}"
                        )
                    mult = 1
                    for ax in sorted(unnamed):
                        size = shape[ax]
                        if not isinstance(size, int) or size <= 0:
                            raise NotImplementedError(
                                f"cannot translate potential {pot_name!r} with dynamic or empty unnamed axis"
                            )
                        mult *= size
                    if mult != 1:
                        expr = _call("mul", mult, expr)
            self.pot_exprs.append((pot_name, expr, explicit_deps))
        self._canonicalize_dims()
        self._prune_unused_slice_dims()
        self._infer_index_types()
        self._prepare_pre_emission()
        self._canonicalize_dims()

        # Drop merged alias dims and unused virtual concat/stack dims from emitted declarations.
        used_in_decls: set[str] = set()
        for d_tuple in self.dims.values():
            for d in d_tuple:
                used_in_decls.add(self._resolve_dim(d))
        for idx_target in self.index_of.values():
            used_in_decls.add(self._resolve_dim(idx_target))
        for site in self.sites.values():
            for d in site.dims:
                used_in_decls.add(self._resolve_dim(d))

        dim_sizes_out: dict[str, int] = {}
        for dim in self.coords:
            if dim in self._dim_aliases:
                continue
            if dim in self._concat_dims and dim not in used_in_decls:
                continue
            num_dim = self._num_ident(dim)
            (self.out.dim_seq if dim in self.seq_dims else self.out.dim_set)(num_dim)
            sz = self._coord_size(dim)
            if sz is not None:
                dim_sizes_out[num_dim] = int(sz)
        for name, ty in self.data_types.items():
            if name in self.index_of:
                ty = Index(self._num_ident(self._resolve_dim(self.index_of[name])))
            num_dims = tuple(self._num_ident(self._resolve_dim(d)) for d in self.dims[name])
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
        read |= {n for _, expr, _ in self.pot_exprs for n in _refs(expr)}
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

        free_names = {str(rv.name) for rv in self.free}
        free_names |= {f"{name}_stds" for name in self.packed_chol}

        def flush_binds() -> None:
            progressed = True
            while progressed:
                progressed = False
                for name in list(binds):
                    det_expr = self.det_exprs[name]
                    if self._contains_raw_expr(det_expr) and not undefined.isdisjoint(free_names):
                        continue
                    if undefined.isdisjoint(_refs(det_expr)):
                        det_h = self._hoist_and_emit_shared(det_expr)
                        self.det_exprs[name] = det_h
                        self.out.bind(self._num_ident(name), self._render(det_h, ()))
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
        for pot_name, pot_expr, pot_deps in self.pot_exprs:
            self._emit_potential(pot_name, pot_expr, explicit_deps=pot_deps)
        for name in emits:
            emit_h = self._hoist_and_emit_shared(self.det_exprs[name])
            self.det_exprs[name] = emit_h
            self.out.emit(self._num_ident(name), self._render(emit_h, ()))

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
        # First pass: register LKJ factors so we can pre-scan contractions with unnamed RVs.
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
        self._prescan_lkj_contractions()
        for rv in self.free:
            name = str(rv.name)
            if self._rv_key(rv) in ("lkjcholeskycov", "lkjcorrchol"):
                continue
            dims = self._declared_dims(rv)
            if self._ndim(rv) > len(dims):
                shape = None if isinstance(rv, PyMcExpr) else self._static_shape(rv)
                if not dims and shape is not None:
                    synth: list[str] = []
                    for ax, sz in enumerate(shape):
                        contracted = self._lkj_contracted_axes.get((name, ax))
                        if contracted is not None and self._coord_size(contracted) == sz:
                            synth.append(contracted)
                        else:
                            synth.append(self._synth_dim(sz, f"{name}_d{ax}"))
                    dims = tuple(synth)
                else:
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
                    shape = self._static_shape(rv)
                    if not dims and shape is not None:
                        dims = tuple(
                            self._synth_dim(sz, f"{data_name}_d{ax}")
                            for ax, sz in enumerate(shape)
                        )
                    else:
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
        if len(found) == 0 and size is not None and not isinstance(rv, PyMcExpr):
            return self._synth_dim(int(size), f"{rv.name}_dim")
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
        if id(node) in self._scan_env:
            return self._scan_env[id(node)]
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
        if op in _REDUCE_OPS:
            arg = self._normalize(node.args[0])
            red_dims = node.dims
            for dim in red_dims:
                if dim not in self.coords:
                    raise ValueError(f"dim {dim!r} of `{op}` is not in the model coords")
            return PyMcExpr(_REDUCE_OPS[op], (arg,), dims=red_dims)
        return self._apply(op, [self._normalize(a) for a in node.args], node)

    @staticmethod
    def _try_fold_shifted_lse(lhs: Any, rhs: Any) -> PyMcExpr | None:
        """Fold `m + log_sum_exp(u - m)` (where `m = max(u)`) into `log_sum_exp(u)`."""
        for m, lse in ((lhs, rhs), (rhs, lhs)):
            if not (_is_op(m, "max") and _is_op(lse, "log_sum_exp") and m.dims == lse.dims):
                continue
            u = m.args[0]
            inner = lse.args[0]
            if _is_op(inner, "sub") and inner.args[0] == u and inner.args[1] == m:
                return PyMcExpr("log_sum_exp", (u,), dims=lse.dims)
            if _is_op(inner, "add"):
                a, b = inner.args
                if (a == u and _is_op(b, "neg") and b.args[0] == m) or (
                    b == u and _is_op(a, "neg") and a.args[0] == m
                ):
                    return PyMcExpr("log_sum_exp", (u,), dims=lse.dims)
        return None

    def _apply(self, op: str, args: list[Any], source: Any) -> Any:
        """Build an elementwise or matrix-product node."""
        op = _BINARY_ALIASES.get(op, op)
        if op in ("add", "mul") and len(args) >= 2:
            tree = args[0]
            for arg in args[1:]:
                folded = self._try_fold_shifted_lse(tree, arg) if op == "add" else None
                tree = folded if folded is not None else _call(op, tree, arg)
            return tree
        if op == "switch" and len(args) == 3:
            return _call("select", *args)
        if op in ("maximum", "minimum") and len(args) == 2:
            # Match PyTensor `Maximum`/`Minimum`: propagate NaN from EITHER operand and route
            # tie gradients (`a == b`) to the first operand `a` (`ge` / `le`).
            a, b = args
            cmp_op = "ge" if op == "maximum" else "le"
            res: Any = _call("select", _call(cmp_op, a, b), a, b)
            if not (_is_scalar(b) and not math.isnan(float(b))):
                res = _call("select", _call("ne", b, b), b, res)
            if not (_is_scalar(a) and not math.isnan(float(a))):
                res = _call("select", _call("ne", a, a), a, res)
            return res
        if op in _BINARY_OPS and len(args) == 2:
            return _call(op, *args)
        if op in ("matmul", "dot") and len(args) == 2:
            return self._product("dot" if op == "dot" else "matmul", *args)
        if op == "neg" and len(args) == 1:
            return _call("neg", *args)
        if op in ("reciprocal", "inv") and len(args) == 1:
            return _call("div", 1, *args)
        if op == "log" and len(args) == 1:
            # Fold PyMC 5.x expanded `log(sum(exp(u)))` into `.num`'s stable `log_sum_exp(u)`.
            if _is_op(args[0], "sum") and _is_op(args[0].args[0], "exp"):
                return PyMcExpr("log_sum_exp", (args[0].args[0].args[0],), dims=args[0].dims)
        if op == "erfc" and len(args) == 1:
            # Lower `erfc(a)` (used by PyMC 5.x `normal_lcdf`) via overflow-free `erfcx(|a|)`.
            a = args[0]
            c_val = self._constant(a)
            if c_val is not None:
                return math.erfc(c_val)
            u = _call("select", _call("lt", a, 0), _call("neg", a), a)
            erfc_abs = _call(
                "mul",
                _call("exp", _call("neg", _call("square", u))),
                _call("erfcx", u),
            )
            return _call("select", _call("lt", a, 0), _call("sub", 2, erfc_abs), erfc_abs)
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
        if _is_op(base, "slice_axis"):
            cur: Any = base
            slice_layers: dict[int, tuple[str, int, int]] = {}
            while _is_op(cur, "slice_axis"):
                inner_base, pos, start, stop = cur.args
                pos_i = int(pos)
                if pos_i not in slice_layers:
                    slice_layers[pos_i] = (cur.dims[0], int(start), int(stop))
                cur = inner_base
            for pos, (slice_dim, start, stop) in slice_layers.items():
                if pos < len(elems) and _is_scalar(elems[pos]):
                    idx_val = int(elems[pos])
                    if not (0 <= idx_val < stop - start):
                        raise IndexError(
                            f"index {idx_val} is out of bounds for dim {slice_dim!r}"
                        )
            if slice_layers and all(
                pos < len(elems) and _is_scalar(elems[pos]) for pos in slice_layers
            ):
                new_elems = list(elems)
                for pos, (_, start, _) in slice_layers.items():
                    new_elems[pos] = start + int(new_elems[pos])
                return self._index(cur, new_elems)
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
        if _is_op(inner_base, "slice_axis"):
            return self._index(inner_base, inner)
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
        if cls == "matrixtranspose":
            row_mm = self._try_transposed_dot(var)
            if row_mm is not None:
                return row_mm
            raise NotImplementedError("cannot translate a transposed array")
        if cls == "dimshuffle":
            kept = [axis for axis in op.new_order if axis != "x"]
            if kept != sorted(kept):
                row_mm = self._try_transposed_dot(var)
                if row_mm is not None:
                    return row_mm
                raise NotImplementedError("cannot translate a transposed array")
            array, removed = _squeezed(var)
            if removed and _dot_or_matmul_inputs(array) is not None:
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
            if scalar in ("truediv", "true_div") and len(inputs) == 2:
                mean_node = self._try_normalize_mean(var, inputs[0], inputs[1])
                if mean_node is not None:
                    return self._in_dtype(var, mean_node)
            if scalar == "log" and len(inputs) == 1:
                # Recognize PyMC 5.x expanded `log(sum(exp(u), axis=...))` BEFORE reducing so
                # positional axes (non-trailing / repeated-dim `log_sum_exp_axes`) are preserved!
                # Remap `Sum.axis` across any intermediate new-axis-only `DimShuffle` layers so
                # inserted `'x'` axes are never confused with real axes of `u`.
                sum_v = _strip_new_axes(inputs[0])
                sum_in = _apply_of(sum_v, "Sum")
                if sum_in is not None and len(sum_in) == 1:
                    cur_v = sum_in[0]
                    raw_ax = getattr(sum_v.owner.op, "axis", None)
                    if cur_v.ndim == 0:
                        remapped_axes: tuple[int, ...] = ()
                    elif raw_ax is None:
                        remapped_axes = tuple(range(cur_v.ndim))
                    elif isinstance(raw_ax, int):
                        remapped_axes = (raw_ax % cur_v.ndim,)
                    else:
                        remapped_axes = tuple(a % cur_v.ndim for a in raw_ax)
                    while (ds_in := _apply_of(cur_v, "DimShuffle")) is not None:
                        order = cur_v.owner.op.new_order
                        if [a for a in order if a != "x"] != list(range(ds_in[0].ndim)):
                            break
                        remapped_axes = tuple(
                            int(order[ax]) for ax in remapped_axes if order[ax] != "x"
                        )
                        cur_v = ds_in[0]
                    exp_in = _apply_of(cur_v, "Exp")
                    if exp_in is not None:
                        if not remapped_axes:
                            # Reduction was strictly over inserted size-1 `'x'` axes: identity on `u`.
                            return self._in_dtype(var, self._normalize(exp_in[0]))
                        return self._in_dtype(
                            var,
                            self._normalize_reduce(
                                sum_v.owner.op,
                                exp_in[0],
                                "log_sum_exp",
                                axes_override=remapped_axes,
                            ),
                        )
            # Pure-constant HSGP elemwise graph (e.g. Switch(Gt(ARange(20), 0), 2, 1))
            if self._is_pure_const_pytensor(var) and var.ndim >= 1:
                cval = self._eval_pure_const_pytensor(var)
                if cval is not None:
                    folded_c = self._try_lift_const_array(cval, var)
                    if folded_c is not None:
                        return folded_c
            args = self._normalize_elemwise_inputs(inputs)
            aligned = self._align([(i, self._dims_of(a)) for i, a in zip(inputs, args)])
            # Re-read dims after `_align` may have unified synthetic dims!
            var_ndim = int(getattr(var, "ndim", 0))
            has_repeated = len(set(aligned)) != len(aligned)
            wrapped_args: list[Any] = []
            used_axis_map = False
            for inp, arg in zip(inputs, args):
                ad = self._dims_of(arg)
                ax_map = _axis_names(inp, ad)
                if ax_map and len(aligned) == var_ndim:
                    pos_tuple = tuple(ax + var_ndim for ax in sorted(ax_map))
                    is_trailing = pos_tuple == tuple(range(var_ndim - len(pos_tuple), var_ndim))
                    if has_repeated or not is_trailing:
                        arg = PyMcExpr("axis_map", (arg, pos_tuple, var_ndim))
                        used_axis_map = True
                wrapped_args.append(arg)
            node = self._apply(scalar, wrapped_args, var)
            if (used_axis_map or has_repeated) and isinstance(node, PyMcExpr):
                node = PyMcExpr(node.op, node.args, name=node.name, dims=aligned)
            if aligned != self._dims_of(node):
                raise NotImplementedError(f"cannot translate the broadcast to dims {aligned}")
            names = _axis_names(var, aligned)  # raises if a constant array adds an unnamed axis
            for i, arg in zip(inputs, args):
                for axis in _axis_names(i, self._dims_of(arg)):
                    if i.type.shape[axis] == 1 and var.type.shape[axis] != 1:
                        raise NotImplementedError(f"cannot broadcast dim {names[axis]!r} of size 1")
            return self._in_dtype(var, node)
        if cls == "ive":
            args = self._normalize_elemwise_inputs(inputs)
            v_const = self._constant(args[0])
            if v_const is not None and (
                isinstance(v_const, bool)
                or not isinstance(v_const, (int, float))
                or not math.isfinite(float(v_const))
                or not float(v_const).is_integer()
            ):
                raise NotImplementedError(
                    f"bessel_ive requires an integer order v, got {v_const!r}"
                )
            aligned = self._align([(i, self._dims_of(a)) for i, a in zip(inputs, args)])
            node = self._apply("bessel_ive", args, var)
            return self._in_dtype(var, node)
        if cls == "scan":
            return self._normalize_scan(var, want_final_only=False)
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
        if cls in ("dot", "matmul"):
            bambi_dot = self._try_bambi_design_dot(var, set())
            if bambi_dot is not None:
                return bambi_dot
            return self._normalize_product(var, set())
        if cls in ("sum", "prod", "max", "min", "logsumexp"):
            return self._in_dtype(var, self._normalize_reduce(op, inputs[0], _REDUCE_OPS[cls]))
        if cls == "join":
            stacked = self._try_normalize_stack(op, inputs, var)
            if stacked is not None:
                return stacked
            concat_node = self._try_normalize_concat(op, inputs, var)
            if concat_node is not None:
                return concat_node
            raise NotImplementedError(f"unsupported PyMC expression node: {op} in {var!r}")
        if cls in ("subtensor", "advancedsubtensor"):
            return self._normalize_subtensor(op, inputs, cls)
        # Pure-constant tensor construction graphs (e.g. PyMC HSGP `Alloc`, `ARange`, `Reshape`).
        if cls in ("alloc", "arange", "reshape", "makevector", "shape"):
            cval = self._eval_pure_const_pytensor(var)
            if cval is not None:
                folded_c = self._try_lift_const_array(cval, var)
                if folded_c is not None:
                    return folded_c
        raise NotImplementedError(f"unsupported PyMC expression node: {op} in {var!r}")

    def _try_transposed_dot(self, var: Any) -> PyMcExpr | None:
        """Recognize `(A @ B.T).T` (`MatrixTranspose(Dot/Matmul(A, MatrixTranspose(B)))`)."""
        inner = _transpose_2d(var)
        if inner is None:
            return None
        dot_in = _dot_or_matmul_inputs(_strip_new_axes(inner))
        if dot_in is None:
            return None
        lhs_var, rhs_var = (_strip_new_axes(i) for i in dot_in)
        rhs_orig = _transpose_2d(rhs_var)
        if rhs_orig is None:
            return None
        lhs_node = self._normalize(lhs_var)
        rhs_node = self._normalize(rhs_orig)
        ld, rd = self._dims_of(lhs_node), self._dims_of(rhs_node)
        if len(ld) != 2 or len(rd) != 2 or ld[-1] != rd[-1]:
            return None
        return PyMcExpr("row_matmul", (lhs_node, rhs_node))

    @staticmethod
    def _replace_dim(node: Any, old_dim: str, new_dim: str) -> Any:
        """Replace synthetic dim `old_dim` with `new_dim` in a normalized subtree."""
        if not isinstance(node, PyMcExpr):
            return node
        new_dims = tuple(new_dim if d == old_dim else d for d in node.dims)
        new_args = tuple(_PyMcTranslator._replace_dim(a, old_dim, new_dim) for a in node.args)
        return PyMcExpr(node.op, new_args, name=node.name, dims=new_dims)

    def _normalize_elemwise_inputs(self, inputs: list[Any]) -> list[Any]:
        """Normalize elemwise operands, sharing sibling dims with constants and synthetic stacks."""
        results: list[Any] = [None] * len(inputs)
        deferred: list[int] = []
        sibling_dims: tuple[str, ...] = ()
        for idx, inp in enumerate(inputs):
            cdata = _constant_data(inp)
            is_nonuniform_const = (
                cdata is not None
                and getattr(cdata, "ndim", 0) >= 1
                and len(set(cdata.reshape(-1).tolist())) > 1
            )
            if is_nonuniform_const:
                deferred.append(idx)
                continue
            node = self._normalize(inp)
            results[idx] = node
            nd = self._dims_of(node)
            if len(nd) > len(sibling_dims):
                sibling_dims = nd
        prev_target = self._current_target_dims
        if deferred and not prev_target and sibling_dims:
            self._current_target_dims = sibling_dims
        try:
            for idx in deferred:
                results[idx] = self._normalize(inputs[idx])
        finally:
            self._current_target_dims = prev_target
        # Unify any synthetic stack dim with a non-synthetic sibling dim of the same size at the
        # same right-aligned axis position (e.g., `prev + h * pt.stack([...], axis=1)`).
        known_axis_dims: dict[int, str] = {}
        for inp, node in zip(inputs, results):
            for axis, dim in _axis_names(inp, self._dims_of(node)).items():
                if dim not in self._synth_stack_dims:
                    known_axis_dims.setdefault(axis, dim)
        for idx, (inp, node) in enumerate(zip(inputs, results)):
            for axis, dim in list(_axis_names(inp, self._dims_of(node)).items()):
                target = known_axis_dims.get(axis)
                if (
                    dim in self._synth_stack_dims
                    and target is not None
                    and target != dim
                    and self._coord_size(dim) == self._coord_size(target)
                ):
                    node = self._replace_dim(node, dim, target)
                    results[idx] = node
                    self.coords.pop(dim, None)
                    self._synth_stack_dims.discard(dim)
                    self._stack_dims.discard(dim)
                    self._stack_dims.add(target)
                    self.seq_dims.add(target)
        return results

    def _try_normalize_mean(self, var: Any, num_var: Any, denom_var: Any) -> Any | None:
        """Recognize PyTensor's `pt.mean(x, axis=...)` (`Sum(x, axis) / size(x, axis)`)."""
        sum_var = _strip_new_axes(num_var)
        sum_inputs = _apply_of(sum_var, "Sum")
        if sum_inputs is None:
            return None
        arg = sum_inputs[0]
        sum_op = sum_var.owner.op
        raw_axis = getattr(sum_op, "axis", None)
        if raw_axis is None:
            norm_axes = tuple(range(arg.ndim))
        elif isinstance(raw_axis, int):
            norm_axes = (raw_axis % arg.ndim,)
        else:
            norm_axes = tuple(a % arg.ndim for a in raw_axis)
        if not self._is_axis_size_divisor(denom_var, arg, norm_axes):
            return None
        return self._normalize_reduce(sum_op, arg, "mean")

    def _is_axis_size_divisor(self, denom: Any, arg: Any, axes: tuple[int, ...]) -> bool:
        """Whether `denom` computes the element count of `arg` along `axes`."""
        cur = _strip_new_axes(denom)
        while True:
            cast_in = _apply_of(cur, "Cast")
            if cast_in is not None:
                cur = _strip_new_axes(cast_in[0])
                continue
            if getattr(cur, "owner", None) is not None and type(cur.owner.op).__name__.lower() in _IDENTITY_OPS:
                cur = _strip_new_axes(cur.owner.inputs[0])
                continue
            break
        # Case 1: Single-axis `Shape(arg)[ax]` (or `Cast(Shape(arg))[ax]`)
        sub_in = _apply_of(cur, "Subtensor")
        if sub_in is not None and len(axes) == 1:
            base = _strip_new_axes(sub_in[0])
            while (cast_in := _apply_of(base, "Cast")) is not None:
                base = _strip_new_axes(cast_in[0])
            shape_in = _apply_of(base, "Shape")
            if shape_in is not None and shape_in[0] is arg and len(sub_in) == 2:
                idx_val = _constant_data(sub_in[1])
                if idx_val is not None and int(idx_val) % arg.ndim == axes[0]:
                    return True
        # Case 2: Multi-axis `Prod(Shape(arg))` (when summing all axes) or `Prod(Subtensor(Shape(arg), ...))`
        prod_in = _apply_of(cur, "Prod")
        if prod_in is not None:
            inner = _strip_new_axes(prod_in[0])
            while (cast_in := _apply_of(inner, "Cast")) is not None:
                inner = _strip_new_axes(cast_in[0])
            shape_in = _apply_of(inner, "Shape")
            if shape_in is not None and shape_in[0] is arg and len(axes) == arg.ndim:
                return True
            mv_in = _apply_of(inner, "MakeVector")
            if mv_in is not None and len(mv_in) == len(axes):
                if all(self._is_axis_size_divisor(el, arg, (ax,)) for el, ax in zip(mv_in, axes)):
                    return True
        # Case 3: Constant-folded integer/float equal to product of static axis sizes
        cval = _constant_data(cur)
        if cval is not None and getattr(cval, "ndim", 0) == 0:
            shape = getattr(getattr(arg, "type", None), "shape", None)
            if shape is not None and all(isinstance(shape[a], int) and shape[a] > 0 for a in axes):
                expected = math.prod(int(shape[a]) for a in axes)
                if float(cval) == float(expected):
                    return True
        return False

    def _try_normalize_stack(self, op: Any, inputs: list[Any], var: Any) -> PyMcExpr | None:
        """Recognize small static `pt.stack([e0, ..., ek-1], axis=ax)` (`Join` of `ExpandDims`)."""
        if hasattr(op, "axis"):
            axis = int(op.axis)
            pieces = inputs
        else:
            axis_val = _constant_data(inputs[0])
            if axis_val is None:
                return None
            axis = int(axis_val)
            pieces = inputs[1:]
        if not (1 <= len(pieces) <= 16):
            return None
        axis = axis % var.ndim
        items: list[Any] = []
        for piece in pieces:
            ds_in = _apply_of(piece, "DimShuffle")
            if ds_in is None:
                return None
            order = list(piece.owner.op.new_order)
            if axis >= len(order) or order[axis] != "x":
                return None
            rest = [ax for i, ax in enumerate(order) if i != axis]
            if rest != list(range(ds_in[0].ndim)):
                return None
            items.append(self._normalize(ds_in[0]))
        first_dims = self._dims_of(items[0])
        if any(self._dims_of(it) != first_dims for it in items[1:]):
            return None
        # Reuse a matching seq dim of size len(items) if unambiguous, else synthesize one.
        k = len(items)
        stack_dim: str | None = None
        if axis < len(self._current_target_dims) and self._coord_size(self._current_target_dims[axis]) == k:
            stack_dim = self._current_target_dims[axis]
        if stack_dim is None:
            stack_dim = self._synth_dim(k, f"stack_{k}", seq=True)
            self._synth_stack_dims.add(stack_dim)
        else:
            self.seq_dims.add(stack_dim)
        self._stack_dims.add(stack_dim)
        return PyMcExpr("stack", (axis, *items), dims=(stack_dim,))

    def _try_lift_const_array(self, cval: Any, var: Any) -> Any | None:
        """Fold a concrete constant array into a Python scalar (if uniform) or lifted data ref."""
        if _is_scalar(cval) or getattr(cval, "ndim", 0) == 0:
            return cval.item() if hasattr(cval, "item") else cval
        flat = cval.reshape(-1).tolist()
        if not flat:
            return None
        if all(v == flat[0] for v in flat[1:]):
            return flat[0]
        shape = tuple(int(s) for s in cval.shape)
        non_unit = tuple(s for s in shape if s != 1)
        if not non_unit:
            return flat[0]
        target_dims: tuple[str, ...] | None = None
        if len(non_unit) == 1:
            size = non_unit[0]
            matches = [d for d in self._current_target_dims if self._coord_size(d) == size]
            if len(matches) == 1:
                target_dims = (matches[0],)
            else:
                target_dims = (self._synth_dim(size, f"c_{size}"),)
        elif (
            len(non_unit) == len(self._current_target_dims)
            and tuple(self._coord_size(d) for d in self._current_target_dims) == non_unit
        ):
            target_dims = self._current_target_dims
        else:
            target_dims = tuple(
                self._synth_dim(sz, f"c_{sz}_{ax}") for ax, sz in enumerate(non_unit)
            )
        lifted_arr = cval if shape == non_unit else cval.reshape(non_unit)
        kind = getattr(getattr(cval, "dtype", None), "kind", "")
        is_int = kind in ("i", "u") or (
            not kind and all(isinstance(v, int) and not isinstance(v, bool) for v in flat)
        )
        raw_name = getattr(var, "name", None)
        hint = raw_name if isinstance(raw_name, str) and raw_name else "const"
        return self._lift_const_data(lifted_arr, target_dims, is_int=is_int, hint=hint)

    def _try_normalize_concat(self, op: Any, inputs: list[Any], var: Any) -> PyMcExpr | None:
        """Normalize axis-0 PyTensor `Join` (`pt.concatenate([...], axis=0)`)."""
        if hasattr(op, "axis"):
            axis = int(op.axis)
            pieces = inputs
        else:
            axis_val = _constant_data(inputs[0])
            if axis_val is None:
                return None
            axis = int(axis_val)
            pieces = inputs[1:]
        if not (1 <= len(pieces) <= 16):
            return None
        axis = axis % var.ndim
        if axis != 0:
            return None
        part_sizes: list[int] = []
        part_nodes: list[Any] = []
        non_cat_dims: list[str | None] = [None] * (var.ndim - 1)
        for piece in pieces:
            p_shape = self._static_shape(piece)
            if p_shape is None:
                # Try pure-constant evaluation or known dim size
                pc = self._eval_const_array(piece)
                if pc is not None and hasattr(pc, "shape") and len(pc.shape) == var.ndim:
                    p_shape = tuple(int(s) for s in pc.shape)
            p_node = self._normalize(piece)
            p_dims = self._dims_of(p_node)
            if p_shape is None:
                if len(p_dims) == var.ndim:
                    sz0 = self._coord_size(p_dims[0])
                    if sz0 is None:
                        return None
                    part_sizes.append(int(sz0))
                else:
                    return None
            else:
                part_sizes.append(int(p_shape[0]))
            if len(p_dims) == var.ndim:
                for ax_i in range(1, var.ndim):
                    d_i = p_dims[ax_i]
                    if non_cat_dims[ax_i - 1] is None:
                        non_cat_dims[ax_i - 1] = d_i
                    else:
                        u = self._try_unify_dims(non_cat_dims[ax_i - 1], d_i)
                        if u is None:
                            return None
                        non_cat_dims[ax_i - 1] = u
            elif len(p_dims) == var.ndim - 1 and part_sizes[-1] == 1:
                for ax_i in range(var.ndim - 1):
                    d_i = p_dims[ax_i]
                    if non_cat_dims[ax_i] is None:
                        non_cat_dims[ax_i] = d_i
                    else:
                        u = self._try_unify_dims(non_cat_dims[ax_i], d_i)
                        if u is None:
                            return None
                        non_cat_dims[ax_i] = u
            elif len(p_dims) != 0:
                return None
            part_nodes.append(p_node)
        total_len = sum(part_sizes)
        if total_len <= 0:
            return None
        cat_dim = self._synth_dim(total_len, f"cat_{total_len}", seq=True)
        self._concat_dims.add(cat_dim)
        return PyMcExpr("concat", (0, tuple(part_sizes), *part_nodes), dims=(cat_dim,))

    def _subst_pymc_expr(self, expr: Any, mapping: dict[tuple[str, str], Any]) -> Any:
        """Substitute `scan_carry` / `scan_idx` / `ref` nodes inside a normalized PyMcExpr tree."""
        if not isinstance(expr, PyMcExpr):
            return expr
        if expr.op in ("scan_carry", "scan_idx", "ref") and expr.name is not None:
            key = (expr.op, str(expr.name))
            if key in mapping:
                return mapping[key]
            return expr
        if expr.op == "scan":
            seq_d, t_v, c_v, init_e, body_e, coll = expr.args
            new_init = self._subst_pymc_expr(init_e, mapping)
            inner_map = {
                k: v
                for k, v in mapping.items()
                if k not in {("scan_idx", str(t_v)), ("scan_carry", str(c_v))}
            }
            new_body = self._subst_pymc_expr(body_e, inner_map)
            return PyMcExpr("scan", (seq_d, t_v, c_v, new_init, new_body, coll), dims=expr.dims)
        if expr.op == "concat":
            dim, sizes, *parts = expr.args
            return PyMcExpr(
                "concat",
                (dim, sizes, *(self._subst_pymc_expr(p, mapping) for p in parts)),
                dims=expr.dims,
            )
        if expr.op == "stack":
            axis, *parts = expr.args
            return PyMcExpr(
                "stack",
                (axis, *(self._subst_pymc_expr(p, mapping) for p in parts)),
                dims=expr.dims,
            )
        if expr.op == "axis_map":
            inner_e, positions, out_rank = expr.args
            return PyMcExpr(
                "axis_map",
                (self._subst_pymc_expr(inner_e, mapping), positions, out_rank),
                dims=expr.dims,
            )
        if expr.op == "log_sum_exp_axes":
            inner_e, axes = expr.args
            return PyMcExpr(
                "log_sum_exp_axes",
                (self._subst_pymc_expr(inner_e, mapping), axes),
                dims=expr.dims,
            )
        return PyMcExpr(
            expr.op,
            tuple(self._subst_pymc_expr(a, mapping) for a in expr.args),
            name=expr.name,
            dims=expr.dims,
        )

    def _pack_carry_exprs(
        self,
        exprs: list[Any],
        shapes: list[tuple[int, ...]],
        dims_list: list[tuple[str, ...]],
        pack_dim: str,
        *,
        is_int: bool = False,
    ) -> PyMcExpr:
        """Pack multiple scalar/1D carry expressions into one 1D vector over `pack_dim`."""
        self.seq_dims.add(pack_dim)
        self._scan_counter += 1
        p_var = self._num_ident(f"sp_{self._scan_counter}")
        p_idx = PyMcExpr("scan_idx", name=p_var, dims=(pack_dim,))
        offsets: list[int] = []
        sizes: list[int] = []
        acc = 0
        for sh in shapes:
            sz = 1
            for s in sh:
                sz *= int(s)
            offsets.append(acc)
            sizes.append(sz)
            acc += sz
        pieces: list[Any] = []
        for j, (e, sh, dims, off, sz) in enumerate(zip(exprs, shapes, dims_list, offsets, sizes)):
            if len(sh) == 0:
                pieces.append(e)
            elif len(sh) == 1:
                self.seq_dims.add(dims[0])
                if j == 0:
                    local_i: Any = _call("select", _call("lt", p_idx, sz), p_idx, 0)
                elif j == len(exprs) - 1:
                    local_i = _call("select", _call("lt", p_idx, off), 0, _call("sub", p_idx, off))
                else:
                    in_rng = _call("and", _call("ge", p_idx, off), _call("lt", p_idx, off + sz))
                    local_i = _call("select", in_rng, _call("sub", p_idx, off), 0)
                pieces.append(self._index(e, [local_i]))
            else:
                raise NotImplementedError(
                    f"multi-carry pytensor.scan element with rank-{len(sh)} shape {sh} is not supported"
                )
        body = pieces[-1]
        for j in range(len(pieces) - 2, -1, -1):
            bound = offsets[j] + sizes[j]
            body = _call("select", _call("lt", p_idx, bound), pieces[j], body)
        zero_lit: Any = 0 if is_int else 0.0
        return PyMcExpr("scan", (pack_dim, p_var, "_", zero_lit, body, True), dims=(pack_dim,))

    def _unpack_carry_expr(
        self,
        packed_expr: Any,
        offset: int,
        shape: tuple[int, ...],
        dims: tuple[str, ...],
        pack_dim: str,
        *,
        is_int: bool = False,
    ) -> Any:
        """Unpack one scalar or 1D carry element starting at `offset` from `packed_expr`."""
        self.seq_dims.add(pack_dim)
        if len(shape) == 0:
            return self._index(packed_expr, [offset])
        if len(shape) == 1:
            d0 = dims[0]
            self.seq_dims.add(d0)
            self._scan_counter += 1
            k_var = self._num_ident(f"uk_{self._scan_counter}")
            k_idx = PyMcExpr("scan_idx", name=k_var, dims=(d0,))
            idx_e = _call("add", k_idx, offset)
            elem = self._index(packed_expr, [idx_e])
            zero_lit: Any = 0 if is_int else 0.0
            return PyMcExpr("scan", (d0, k_var, "_", zero_lit, elem, True), dims=(d0,))
        raise NotImplementedError(
            f"multi-carry pytensor.scan element with rank-{len(shape)} shape {shape} is not supported"
        )

    @staticmethod
    def _unwrap_scan_sit_sot_init(sit_sot_var: Any) -> Any:
        """Recover `init_carry` from PyTensor's `SetSubtensor{:1}(AllocEmpty(...), ExpandDims{0}(init))`."""
        owner = getattr(sit_sot_var, "owner", None)
        if owner is None:
            raise NotImplementedError("cannot extract initial carry from pytensor.scan sit_sot input")
        op_cls = type(owner.op).__name__.lower()
        if op_cls not in ("incsubtensor", "setsubtensor") or not getattr(
            owner.op, "set_instead_of_inc", True
        ):
            raise NotImplementedError(
                f"unsupported pytensor.scan sit_sot buffer op {type(owner.op).__name__!r}"
            )
        init_expanded = owner.inputs[1]
        ds_in = _apply_of(init_expanded, "DimShuffle")
        if ds_in is not None and tuple(init_expanded.owner.op.new_order)[:1] == ("x",):
            rest = list(init_expanded.owner.op.new_order)[1:]
            if rest == list(range(ds_in[0].ndim)):
                return ds_in[0]
        return _strip_new_axes(init_expanded)

    def _unwrap_scan_seq_var(self, seq_var: Any, n_steps: int) -> tuple[Any, bool]:
        """Unwrap PyTensor's `Subtensor{:n_steps}(Subtensor{0:}(raw_seq))` (and optional `[::-1]`)."""
        cur = seq_var
        is_reversed = False
        while getattr(cur, "owner", None) is not None and type(cur.owner.op).__name__.lower() == "subtensor":
            op = cur.owner.op
            idx_list = getattr(op, "idx_list", ())
            if len(idx_list) != 1 or not isinstance(idx_list[0], slice):
                break
            sl = idx_list[0]
            next_i = 1
            def _tb(slot: Any) -> Any:
                nonlocal next_i
                if slot is None:
                    return None
                if isinstance(slot, int):
                    return cur.owner.inputs[1 + slot]
                val = cur.owner.inputs[next_i]
                next_i += 1
                return val
            st_v = _tb(sl.start)
            sp_v = _tb(sl.stop)
            step_v = _tb(sl.step)
            st_c = None if st_v is None else self._eval_const_array(st_v)
            sp_c = None if sp_v is None else self._eval_const_array(sp_v)
            step_c = None if step_v is None else self._eval_const_array(step_v)
            base_shape = self._static_shape(cur.owner.inputs[0])
            if step_c is not None and int(step_c) == -1 and st_c is None and sp_c is None:
                is_reversed = not is_reversed
                cur = cur.owner.inputs[0]
                continue
            if step_c is not None and int(step_c) != 1:
                raise NotImplementedError(
                    f"pytensor.scan sequence with non-unit slice step {int(step_c)} is not supported"
                )
            if (st_c is None or int(st_c) == 0) and (
                sp_c is None or (base_shape is not None and int(sp_c) == base_shape[0]) or int(sp_c) == n_steps
            ):
                cur = cur.owner.inputs[0]
                continue
            break
        return cur, is_reversed

    def _normalize_scan(
        self,
        scan_out_var: Any,
        *,
        want_final_only: bool,
        dropped_init_row: bool = False,
    ) -> Any:
        """Normalize a PyTensor `Scan` output node into `.num` `scan` / `scan_all`."""
        owner = scan_out_var.owner
        scan_op = owner.op
        info = scan_op.info
        inputs = list(owner.inputs)

        # ---- Strict fail-closed checks on unsupported Scan modes
        if getattr(info, "as_while", False):
            raise NotImplementedError(
                "pytensor.scan with `until` conditional termination (while_loop) is not supported"
            )
        if info.mit_mot_in_slices or info.mit_mot_out_slices or info.mit_sot_in_slices:
            raise NotImplementedError(
                "pytensor.scan with multi-step taps (mit_mot / mit_sot) is not supported"
            )
        if any(tuple(taps) != (-1,) for taps in info.sit_sot_in_slices):
            raise NotImplementedError(
                f"pytensor.scan sit_sot taps {info.sit_sot_in_slices!r} are not supported "
                "(only single-step tap (-1,) is supported)"
            )
        has_shared_updates = (
            getattr(info, "n_untraced_sit_sot", 0)
            if hasattr(info, "n_untraced_sit_sot")
            else getattr(info, "n_shared_outs", 0)
        )
        if has_shared_updates or getattr(scan_op, "destroy_map", None):
            raise NotImplementedError(
                "pytensor.scan with shared-variable updates or in-place mutations is not supported"
            )

        n_steps_val = self._eval_const_array(inputs[0])
        if n_steps_val is None or getattr(n_steps_val, "ndim", 0) != 0:
            raise NotImplementedError(
                "pytensor.scan requires a static positive integer n_steps"
            )
        n_steps = int(n_steps_val.item() if hasattr(n_steps_val, "item") else n_steps_val)
        if n_steps <= 0:
            raise NotImplementedError(
                f"pytensor.scan requires n_steps > 0, got {n_steps}"
            )

        n_seqs = int(info.n_seqs)
        n_sit_sot = len(info.sit_sot_in_slices)
        n_nit_sot = int(info.n_nit_sot)
        n_non_seqs = int(info.n_non_seqs)

        cursor = 1
        outer_seqs = inputs[cursor : cursor + n_seqs]
        cursor += n_seqs
        outer_sit_sots = inputs[cursor : cursor + n_sit_sot]
        cursor += n_sit_sot
        outer_nit_lens = inputs[cursor : cursor + n_nit_sot]
        cursor += n_nit_sot
        for ni, nit_len_var in enumerate(outer_nit_lens):
            nit_len_val = self._eval_const_array(nit_len_var)
            if nit_len_val is None or getattr(nit_len_val, "ndim", 0) != 0:
                raise NotImplementedError(
                    f"pytensor.scan nit_sot[{ni}] requires a constant scalar length matching n_steps={n_steps}"
                )
            raw_len = nit_len_val.item() if hasattr(nit_len_val, "item") else nit_len_val
            if isinstance(raw_len, bool) or (
                isinstance(raw_len, float)
                and (not math.isfinite(raw_len) or not raw_len.is_integer())
            ):
                raise NotImplementedError(
                    f"pytensor.scan nit_sot[{ni}] length must be an integer, got {raw_len!r}"
                )
            nit_len = int(raw_len)
            if nit_len != n_steps:
                raise NotImplementedError(
                    f"pytensor.scan nit_sot[{ni}] length {nit_len} != n_steps {n_steps} is not supported"
                )
        outer_non_seqs = inputs[cursor : cursor + n_non_seqs]

        out_idx = owner.outputs.index(scan_out_var)
        if out_idx < n_sit_sot and not dropped_init_row and not want_final_only:
            raise NotImplementedError(
                "raw un-sliced pytensor.scan sit_sot output (including t=0 row) is not supported; "
                "use the return value of pytensor.scan() directly"
            )

        # Resolve/create sequence dim `seq_dim` of size `n_steps`.
        seq_dim: str | None = None
        norm_seqs: list[tuple[Any, bool, str | None]] = []
        for s_var in outer_seqs:
            raw_seq, is_rev = self._unwrap_scan_seq_var(s_var, n_steps)
            s_cval = self._eval_const_array(raw_seq)
            if s_cval is not None and getattr(s_cval, "ndim", 0) >= 1:
                if int(s_cval.shape[0]) != n_steps:
                    raise NotImplementedError(
                        f"pytensor.scan sequence length {s_cval.shape[0]} != n_steps {n_steps}"
                    )
                if seq_dim is None:
                    seq_dim = self._synth_dim(n_steps, f"scan_{n_steps}", seq=True)
                rem_dims = tuple(
                    self._synth_dim(int(sz), f"seq_d{ax}")
                    for ax, sz in enumerate(s_cval.shape[1:])
                )
                is_int = getattr(getattr(s_cval, "dtype", None), "kind", "") in ("i", "u")
                s_ref = self._lift_const_data(
                    s_cval, (seq_dim, *rem_dims), is_int=is_int, hint="seq"
                )
                norm_seqs.append((s_ref, is_rev, str(s_ref.name)))
            else:
                s_node = self._normalize(raw_seq)
                s_dims = self._dims_of(s_node)
                if not s_dims:
                    raise NotImplementedError(
                        "pytensor.scan sequence input has no named leading dimension"
                    )
                d0 = s_dims[0]
                if self._coord_size(d0) != n_steps:
                    raise NotImplementedError(
                        f"pytensor.scan sequence dim {d0!r} (size {self._coord_size(d0)}) != n_steps {n_steps}"
                    )
                if seq_dim is None:
                    seq_dim = d0
                else:
                    u = self._try_unify_dims(seq_dim, d0)
                    if u is not None:
                        seq_dim = u
                    else:
                        self.seq_dims.add(d0)
                origin_ref = str(s_node.name) if _is_op(s_node, "ref") else None
                norm_seqs.append((s_node, is_rev, origin_ref))

        if seq_dim is None:
            seq_dim = self._synth_dim(n_steps, f"scan_{n_steps}", seq=True)
        self.seq_dims.add(seq_dim)

        self._scan_counter += 1
        t_var = self._num_ident(f"t_{self._scan_counter}")
        t_idx = PyMcExpr("scan_idx", name=t_var, dims=(seq_dim,))

        # Normalize outer non_seqs and initial carries BEFORE entering inner scan scope!
        norm_non_seqs = [self._normalize(ns) for ns in outer_non_seqs]
        init_carries: list[Any] = []
        carry_dims_list: list[tuple[str, ...]] = []
        carry_shapes: list[tuple[int, ...]] = []
        carry_dtypes: list[str] = []
        carry_vars: list[str] = []
        for ci, ss_var in enumerate(outer_sit_sots):
            init_var = self._unwrap_scan_sit_sot_init(ss_var)
            init_expr = self._normalize(init_var)
            c_dims = self._dims_of(init_expr)
            c_shape = tuple(int(self._coord_size(d)) for d in c_dims)
            if init_var.ndim != len(c_dims):
                raise NotImplementedError(
                    f"pytensor.scan initial carry[{ci}] has unnamed axes (ndim={init_var.ndim}, dims={c_dims})"
                )
            init_carries.append(init_expr)
            carry_dims_list.append(c_dims)
            carry_shapes.append(c_shape)
            carry_dtypes.append(str(getattr(getattr(init_var, "type", None), "dtype", "float64")))
            self._scan_counter += 1
            c_var = self._num_ident(f"c_{self._scan_counter}")
            carry_vars.append(c_var)
            self._scan_var_dims[c_var] = c_dims

        # Populate inner scan scope and normalize every inner output!
        inner_inputs = list(scan_op.inner_inputs)
        inner_outputs = list(scan_op.inner_outputs)
        prev_scan_env = dict(self._scan_env)
        prev_origin_ref = dict(self._scan_origin_ref)
        try:
            for s_in, (s_node, is_rev, origin_ref) in zip(inner_inputs[:n_seqs], norm_seqs):
                s_dims = self._dims_of(s_node)
                d0 = s_dims[0]
                if is_rev:
                    self.seq_dims.add(d0)
                    idx_e: Any = _call("sub", n_steps - 1, t_idx)
                elif self._resolve_dim(d0) != self._resolve_dim(seq_dim):
                    self.seq_dims.add(d0)
                    idx_e = _call("add", t_idx, 0)
                else:
                    idx_e = t_idx
                elem_e = self._index(s_node, [idx_e, *([_FULL_SLICE] * (len(s_dims) - 1))])
                self._scan_env[id(s_in)] = elem_e
                if origin_ref is not None:
                    self._scan_origin_ref[id(s_in)] = origin_ref

            for c_in, c_var, c_dims in zip(
                inner_inputs[n_seqs : n_seqs + n_sit_sot], carry_vars, carry_dims_list
            ):
                self._scan_env[id(c_in)] = PyMcExpr("scan_carry", name=c_var, dims=c_dims)

            for ns_in, ns_node in zip(inner_inputs[n_seqs + n_sit_sot :], norm_non_seqs):
                self._scan_env[id(ns_in)] = ns_node

            inner_carry_outs = [self._normalize(o) for o in inner_outputs[:n_sit_sot]]
            inner_nit_outs = [self._normalize(o) for o in inner_outputs[n_sit_sot:]]
        finally:
            self._scan_env = prev_scan_env
            self._scan_origin_ref = prev_origin_ref

        # Validate carry dim compatibility and unify synthetic dims between init and body!
        for ci, (c_dims, co_expr, co_var) in enumerate(
            zip(carry_dims_list, inner_carry_outs, inner_outputs[:n_sit_sot])
        ):
            co_dims = self._dims_of(co_expr)
            if len(co_dims) != len(c_dims):
                raise NotImplementedError(
                    f"pytensor.scan carry[{ci}] rank changed from {c_dims} to {co_dims}"
                )
            for ax, (d_in, d_out) in enumerate(zip(c_dims, co_dims)):
                u = self._try_unify_dims(d_in, d_out)
                if u is None:
                    raise NotImplementedError(
                        f"pytensor.scan carry[{ci}] axis {ax} dim mismatch: {d_in!r} vs {d_out!r}"
                    )
            new_cd = self._resolve_dims(c_dims)
            carry_dims_list[ci] = new_cd
            self._scan_var_dims[carry_vars[ci]] = new_cd
            if new_cd and _is_scalar(co_expr):
                inner_carry_outs[ci] = _call("mul", co_expr, PyMcExpr("ones", dims=new_cd))

        def _is_int_var(v: Any) -> bool:
            dt = str(getattr(getattr(v, "type", None), "dtype", ""))
            return dt.startswith(("int", "uint"))

        # ---- Case 0: pure nit_sot (no carries)
        if n_sit_sot == 0:
            nit_idx = out_idx
            y_expr = inner_nit_outs[nit_idx]
            y_dims = self._dims_of(y_expr)
            y_zero: Any = 0 if _is_int_var(inner_outputs[out_idx]) else 0.0
            z_init: Any = PyMcExpr("zeros", dims=y_dims) if y_dims else y_zero
            scan_all_e = PyMcExpr(
                "scan", (seq_dim, t_var, "_", z_init, y_expr, True), dims=(seq_dim, *y_dims)
            )
            if want_final_only:
                return self._index(scan_all_e, [n_steps - 1, *([_FULL_SLICE] * len(y_dims))])
            return scan_all_e

        # ---- Case 1: single carry (`n_sit_sot == 1`)
        if n_sit_sot == 1:
            c_dims = carry_dims_list[0]
            c_var = carry_vars[0]
            if out_idx == 0:
                if want_final_only:
                    return PyMcExpr(
                        "scan",
                        (seq_dim, t_var, c_var, init_carries[0], inner_carry_outs[0], False),
                        dims=c_dims,
                    )
                return PyMcExpr(
                    "scan",
                    (seq_dim, t_var, c_var, init_carries[0], inner_carry_outs[0], True),
                    dims=(seq_dim, *c_dims),
                )
            # nit_sot output depending on single carry
            all_c = PyMcExpr(
                "scan",
                (seq_dim, t_var, c_var, init_carries[0], inner_carry_outs[0], True),
                dims=(seq_dim, *c_dims),
            )
            self._scan_counter += 1
            t_var_y = self._num_ident(f"ty_{self._scan_counter}")
            t_idx_y = PyMcExpr("scan_idx", name=t_var_y, dims=(seq_dim,))
            prev_t = _call("select", _call("eq", t_idx_y, 0), 0, _call("sub", t_idx_y, 1))
            prev_c = _call(
                "select",
                _call("eq", t_idx_y, 0),
                init_carries[0],
                self._index(all_c, [prev_t, *([_FULL_SLICE] * len(c_dims))]),
            )
            y_expr = self._subst_pymc_expr(
                inner_nit_outs[out_idx - 1],
                {("scan_carry", c_var): prev_c, ("scan_idx", t_var): t_idx_y},
            )
            y_dims = self._dims_of(y_expr)
            y_zero = 0 if _is_int_var(inner_outputs[out_idx]) else 0.0
            z_init = PyMcExpr("zeros", dims=y_dims) if y_dims else y_zero
            y_all = PyMcExpr(
                "scan", (seq_dim, t_var_y, "_", z_init, y_expr, True), dims=(seq_dim, *y_dims)
            )
            if want_final_only:
                return self._index(y_all, [n_steps - 1, *([_FULL_SLICE] * len(y_dims))])
            return y_all

        # ---- Case 2: multi-element carry (`n_sit_sot >= 2`) via 1D CarryPack
        carry_kind_tags: set[str] = set()
        for ci, (sh, dt) in enumerate(zip(carry_shapes, carry_dtypes)):
            if dt.startswith(("int", "uint")):
                carry_kind_tags.add("int")
            elif dt.startswith("float"):
                carry_kind_tags.add("float")
            else:
                raise NotImplementedError(
                    f"multi-carry pytensor.scan carry[{ci}] has unsupported dtype {dt!r}"
                )
            if len(sh) > 1:
                raise NotImplementedError(
                    f"multi-carry pytensor.scan carry[{ci}] with rank-{len(sh)} shape {sh} is not supported"
                )
        if len(carry_kind_tags) > 1:
            raise NotImplementedError(
                "multi-carry pytensor.scan CarryPack with mixed integer and floating-point carries is not supported"
            )
        pack_is_int = "int" in carry_kind_tags
        pack_zero: Any = 0 if pack_is_int else 0.0
        total_pack = sum(1 if not sh else int(sh[0]) for sh in carry_shapes)
        pack_dim = self._synth_dim(total_pack, f"carry_pack_{total_pack}", seq=True)
        init_packed = self._pack_carry_exprs(
            init_carries, carry_shapes, carry_dims_list, pack_dim, is_int=pack_is_int
        )
        self._scan_counter += 1
        pack_var = self._num_ident(f"cp_{self._scan_counter}")
        self._scan_var_dims[pack_var] = (pack_dim,)
        pack_ref = PyMcExpr("scan_carry", name=pack_var, dims=(pack_dim,))

        unpack_map: dict[tuple[str, str], Any] = {}
        offsets_c: list[int] = []
        off = 0
        for c_var, sh, cd in zip(carry_vars, carry_shapes, carry_dims_list):
            offsets_c.append(off)
            unpack_map[("scan_carry", c_var)] = self._unpack_carry_expr(
                pack_ref, off, sh, cd, pack_dim, is_int=pack_is_int
            )
            off += 1 if not sh else int(sh[0])
        subst_outs = [self._subst_pymc_expr(co, unpack_map) for co in inner_carry_outs]
        body_packed = self._pack_carry_exprs(
            subst_outs, carry_shapes, carry_dims_list, pack_dim, is_int=pack_is_int
        )

        if out_idx < n_sit_sot and want_final_only:
            final_packed = PyMcExpr(
                "scan",
                (seq_dim, t_var, pack_var, init_packed, body_packed, False),
                dims=(pack_dim,),
            )
            return self._unpack_carry_expr(
                final_packed,
                offsets_c[out_idx],
                carry_shapes[out_idx],
                carry_dims_list[out_idx],
                pack_dim,
                is_int=pack_is_int,
            )

        all_packed = PyMcExpr(
            "scan",
            (seq_dim, t_var, pack_var, init_packed, body_packed, True),
            dims=(seq_dim, pack_dim),
        )
        if out_idx < n_sit_sot:
            c_off = offsets_c[out_idx]
            sh = carry_shapes[out_idx]
            cd = carry_dims_list[out_idx]
            self._scan_counter += 1
            t_var_u = self._num_ident(f"tu_{self._scan_counter}")
            t_idx_u = PyMcExpr("scan_idx", name=t_var_u, dims=(seq_dim,))
            if len(sh) == 0:
                u_at_t: Any = self._index(all_packed, [t_idx_u, c_off])
            else:
                d0 = cd[0]
                self.seq_dims.add(d0)
                self._scan_counter += 1
                k_var = self._num_ident(f"uk_{self._scan_counter}")
                k_idx = PyMcExpr("scan_idx", name=k_var, dims=(d0,))
                row_e = self._index(all_packed, [t_idx_u, _call("add", k_idx, c_off)])
                u_at_t = PyMcExpr("scan", (d0, k_var, "_", pack_zero, row_e, True), dims=(d0,))
            z_init = PyMcExpr("zeros", dims=cd) if cd else pack_zero
            return PyMcExpr(
                "scan", (seq_dim, t_var_u, "_", z_init, u_at_t, True), dims=(seq_dim, *cd)
            )
        self._scan_counter += 1
        t_var_y = self._num_ident(f"ty_{self._scan_counter}")
        t_idx_y = PyMcExpr("scan_idx", name=t_var_y, dims=(seq_dim,))
        prev_t = _call("select", _call("eq", t_idx_y, 0), 0, _call("sub", t_idx_y, 1))
        ys_map: dict[tuple[str, str], Any] = {("scan_idx", t_var): t_idx_y}
        for c_var, init_c, c_off, sh, cd in zip(
            carry_vars, init_carries, offsets_c, carry_shapes, carry_dims_list
        ):
            if len(sh) == 0:
                prev_el: Any = _call(
                    "select",
                    _call("eq", t_idx_y, 0),
                    init_c,
                    self._index(all_packed, [prev_t, c_off]),
                )
            else:
                d0 = cd[0]
                self.seq_dims.add(d0)
                self._scan_counter += 1
                k_var = self._num_ident(f"uk_{self._scan_counter}")
                k_idx = PyMcExpr("scan_idx", name=k_var, dims=(d0,))
                row_e = self._index(all_packed, [prev_t, _call("add", k_idx, c_off)])
                prev_vec = PyMcExpr("scan", (d0, k_var, "_", pack_zero, row_e, True), dims=(d0,))
                prev_el = _call("select", _call("eq", t_idx_y, 0), init_c, prev_vec)
            ys_map[("scan_carry", c_var)] = prev_el
        y_expr = self._subst_pymc_expr(inner_nit_outs[out_idx - n_sit_sot], ys_map)
        y_dims = self._dims_of(y_expr)
        y_zero = 0 if _is_int_var(inner_outputs[out_idx]) else 0.0
        z_init = PyMcExpr("zeros", dims=y_dims) if y_dims else y_zero
        y_all = PyMcExpr(
            "scan", (seq_dim, t_var_y, "_", z_init, y_expr, True), dims=(seq_dim, *y_dims)
        )
        if want_final_only:
            return self._index(y_all, [n_steps - 1, *([_FULL_SLICE] * len(y_dims))])
        return y_all

    def _try_normalize_scan_subtensor(self, op: Any, inputs: list[Any], cls: str) -> Any | None:
        """Intercept `pytensor.scan` wrapper slices: `Scan[1:]`, `Scan[1:][-1]`, and `Scan[k]`."""
        if cls != "subtensor":
            return None
        idx_list = getattr(op, "idx_list", ())
        if len(idx_list) != 1:
            return None
        entry = idx_list[0]
        base_var = inputs[0]

        def _take_single(slot: Any, arr_inputs: list[Any], pos_cursor: list[int]) -> Any:
            if slot is None:
                return None
            if isinstance(slot, int):
                return arr_inputs[1 + slot]
            val = arr_inputs[pos_cursor[0]]
            pos_cursor[0] += 1
            return val

        # Pattern 1: `Subtensor{start=1:}(Scan.out)` -> `scan_all` (ONLY for `sit_sot` outputs whose
        # row 0 is the initial carry; `nit_sot` outputs have no init row so `[1:]` is a real slice!).
        if isinstance(entry, slice) and getattr(base_var, "owner", None) is not None and type(base_var.owner.op).__name__.lower() == "scan":
            n_sit = len(base_var.owner.op.info.sit_sot_in_slices)
            oi = base_var.owner.outputs.index(base_var)
            if oi >= n_sit:
                return None
            cur = [1]
            st_v = _take_single(entry.start, inputs, cur)
            sp_v = _take_single(entry.stop, inputs, cur)
            step_v = _take_single(entry.step, inputs, cur)
            st_c = None if st_v is None else self._eval_const_array(st_v)
            sp_c = None if sp_v is None else self._eval_const_array(sp_v)
            step_c = None if step_v is None else self._eval_const_array(step_v)
            if st_c is not None and int(st_c) == 1 and sp_c is None and (step_c is None or int(step_c) == 1):
                return self._normalize_scan(base_var, want_final_only=False, dropped_init_row=True)
            return None

        # Pattern 2: `Subtensor{i=k}(Subtensor{start=1:}(Scan.out))` (ONLY for `sit_sot` outputs!)
        if not isinstance(entry, slice):
            idx_var = inputs[1 + entry] if isinstance(entry, int) else inputs[1]
            idx_c = self._eval_const_array(idx_var)
            if idx_c is not None and getattr(idx_c, "ndim", 0) == 0:
                idx_i = int(idx_c.item() if hasattr(idx_c, "item") else idx_c)
                # Check if `base_var` is `Subtensor{start=1:}(Scan.sit_sot_out)`
                if (
                    getattr(base_var, "owner", None) is not None
                    and type(base_var.owner.op).__name__.lower() == "subtensor"
                    and len(getattr(base_var.owner.op, "idx_list", ())) == 1
                    and isinstance(base_var.owner.op.idx_list[0], slice)
                ):
                    inner_scan = base_var.owner.inputs[0]
                    if (
                        getattr(inner_scan, "owner", None) is not None
                        and type(inner_scan.owner.op).__name__.lower() == "scan"
                        and inner_scan.owner.outputs.index(inner_scan)
                        < len(inner_scan.owner.op.info.sit_sot_in_slices)
                    ):
                        sl = base_var.owner.op.idx_list[0]
                        cur2 = [1]
                        st_v = _take_single(sl.start, base_var.owner.inputs, cur2)
                        sp_v = _take_single(sl.stop, base_var.owner.inputs, cur2)
                        step_v = _take_single(sl.step, base_var.owner.inputs, cur2)
                        st_c = None if st_v is None else self._eval_const_array(st_v)
                        sp_c = None if sp_v is None else self._eval_const_array(sp_v)
                        step_c = None if step_v is None else self._eval_const_array(step_v)
                        if st_c is not None and int(st_c) == 1 and sp_c is None and (step_c is None or int(step_c) == 1):
                            if idx_i == -1:
                                return self._normalize_scan(
                                    inner_scan, want_final_only=True, dropped_init_row=True
                                )
                            scan_all_e = self._normalize_scan(
                                inner_scan, want_final_only=False, dropped_init_row=True
                            )
                            s_dims = self._dims_of(scan_all_e)
                            n_sz = self._coord_size(s_dims[0])
                            if n_sz is not None and idx_i < 0:
                                idx_i += n_sz
                            if n_sz is not None and not (0 <= idx_i < n_sz):
                                raise IndexError(f"scan index {idx_i} out of bounds for length {n_sz}")
                            self.seq_dims.add(s_dims[0])
                            return self._index(scan_all_e, [idx_i])
                # Check if `base_var` is `Scan.out` directly (e.g. `nit_sot` output indexed by `-1`)
                if (
                    getattr(base_var, "owner", None) is not None
                    and type(base_var.owner.op).__name__.lower() == "scan"
                ):
                    scan_op = base_var.owner.op
                    n_sit = len(scan_op.info.sit_sot_in_slices)
                    oi = base_var.owner.outputs.index(base_var)
                    if oi >= n_sit and idx_i == -1:
                        return self._normalize_scan(base_var, want_final_only=True, dropped_init_row=True)
                    if oi < n_sit and idx_i == -1:
                        return self._normalize_scan(base_var, want_final_only=True, dropped_init_row=True)
        return None

    def _normalize_subtensor(self, op: Any, inputs: list[Any], cls: str) -> Any:
        """Normalize PyTensor `Subtensor` / `AdvancedSubtensor`, including contiguous slices."""
        scan_hit = self._try_normalize_scan_subtensor(op, inputs, cls)
        if scan_hit is not None:
            return scan_hit
        idx_list = getattr(op, "idx_list", None)
        if idx_list is None:
            idx_list = tuple(range(len(inputs) - 1))
        base = self._normalize(inputs[0])
        self._require_named_axes(inputs[0], base)
        base_dims = self._dims_of(base)
        elems: list[Any] = []
        slices: list[tuple[int, int, int]] = []  # (axis_pos, start, stop)
        arrays: list[int] = []
        next_input = 1

        def _take_bound(slot: Any) -> Any:
            nonlocal next_input
            if slot is None:
                return None
            if isinstance(slot, int):
                return inputs[1 + slot]
            val = inputs[next_input]
            next_input += 1
            return val

        for pos, entry in enumerate(idx_list):
            if isinstance(entry, slice):
                start_v = _take_bound(entry.start)
                stop_v = _take_bound(entry.stop)
                step_v = _take_bound(entry.step)
                if start_v is None and stop_v is None and step_v is None:
                    elems.append(_FULL_SLICE)
                    continue
                # Contiguous slice with known static bounds on a dim of known size.
                if step_v is not None:
                    step_c = _constant_data(step_v)
                    if step_c is None or int(step_c) != 1:
                        raise NotImplementedError(f"cannot translate non-unit slice step {step_c!r}")
                if pos >= len(base_dims):
                    raise ValueError(f"slice at axis {pos} exceeds dims {base_dims}")
                dim_name = base_dims[pos]
                dim_size = self._coord_size(dim_name)
                if dim_size is None:
                    raise NotImplementedError(
                        f"cannot translate partial slice on dim {dim_name!r} without a known size"
                    )
                start_i = 0
                if start_v is not None:
                    sc = self._eval_const_array(start_v)
                    if sc is None:
                        raise NotImplementedError("cannot translate symbolic slice start")
                    start_i = int(sc)
                    if start_i < 0:
                        start_i += dim_size
                stop_i = dim_size
                if stop_v is not None:
                    ec = self._eval_const_array(stop_v)
                    if ec is None:
                        raise NotImplementedError("cannot translate symbolic slice stop")
                    stop_i = int(ec)
                    if stop_i < 0:
                        stop_i += dim_size
                if not (0 <= start_i < stop_i <= dim_size):
                    raise NotImplementedError(
                        f"cannot translate out-of-range slice [{start_i}:{stop_i}] on dim {dim_name!r} (size {dim_size})"
                    )
                if start_i == 0 and stop_i == dim_size:
                    elems.append(_FULL_SLICE)
                else:
                    slices.append((pos, start_i, stop_i))
                    elems.append(_FULL_SLICE)
                continue
            if isinstance(entry, int):
                idx_var = inputs[1 + entry]
            else:
                idx_var = inputs[next_input]
                next_input += 1
            bambi_idx = (
                self._try_bambi_const_index(base, pos, idx_var)
                if cls == "advancedsubtensor"
                else None
            )
            if bambi_idx is not None:
                elem = bambi_idx
                arrays.append(pos)
            else:
                # If `idx_var` is a scan sequence element (wrapped in `ScalarFromTensor`), bind its backing array as `index[target_dim]`.
                unwrapped_idx = idx_var
                while getattr(unwrapped_idx, "owner", None) is not None and type(unwrapped_idx.owner.op).__name__.lower() in _IDENTITY_OPS:
                    unwrapped_idx = unwrapped_idx.owner.inputs[0]
                origin_ref = self._scan_origin_ref.get(id(unwrapped_idx))
                if origin_ref is not None and pos < len(base_dims):
                    target_dim = base_dims[pos]
                    t_size = self._coord_size(target_dim)
                    arr = self._lifted_const_arrays.get(origin_ref)
                    if arr is not None and t_size is not None:
                        flat = arr.reshape(-1).tolist()
                        if any(int(v) < 0 or int(v) >= t_size for v in flat):
                            raise IndexError(
                                f"scan index array {origin_ref!r} out of bounds for dim {target_dim!r} (size {t_size})"
                            )
                    prev_idx_dim = self.index_of.get(origin_ref)
                    if prev_idx_dim is None:
                        self.index_of[origin_ref] = target_dim
                    else:
                        u = self._try_unify_dims(prev_idx_dim, target_dim)
                        if u is None:
                            raise ValueError(
                                f"data {origin_ref!r} indexes both {prev_idx_dim!r} and {target_dim!r}"
                            )
                        self.index_of[origin_ref] = u
                elem = self._index_elem(idx_var)
                self._require_named_axes(idx_var, elem)
                if cls == "advancedsubtensor":
                    arrays.append(pos)
            elems.append(elem)

        # NumPy moves the axis of array indices that a slice separates to the front.
        if arrays and arrays != list(range(arrays[0], arrays[-1] + 1)):
            raise NotImplementedError("cannot translate array indices separated by a slice")

        out: Any = base
        for pos, start_i, stop_i in slices:
            out = self._slice_axis(out, pos, start_i, stop_i)
        if any(e != _FULL_SLICE for e in elems):
            out = self._index(out, elems)
        return out

    def _slice_axis(self, base: Any, pos: int, start: int, stop: int) -> PyMcExpr:
        """Apply contiguous slice `[start:stop]` on axis `pos`, composing nested same-axis slices."""
        base_dims = self._dims_of(base)
        dim_name = base_dims[pos]
        dim_size = self._coord_size(dim_name)
        if dim_size is None:
            raise NotImplementedError(
                f"cannot translate partial slice on dim {dim_name!r} without a known size"
            )
        if not (0 <= start < stop <= dim_size):
            raise NotImplementedError(
                f"cannot translate out-of-range slice [{start}:{stop}] on dim {dim_name!r} (size {dim_size})"
            )
        if _is_op(base, "slice_axis"):
            inner_base, inner_pos, inner_start, inner_stop = base.args
            if int(inner_pos) == pos:
                inner_len = int(inner_stop) - int(inner_start)
                if not (0 <= start < stop <= inner_len):
                    raise NotImplementedError(
                        f"cannot translate out-of-range nested slice [{start}:{stop}] on slice of length {inner_len}"
                    )
                return self._slice_axis(
                    inner_base, pos, int(inner_start) + start, int(inner_start) + stop
                )
            pushed = self._slice_axis(inner_base, pos, start, stop)
            return PyMcExpr(
                "slice_axis",
                (pushed, int(inner_pos), int(inner_start), int(inner_stop)),
                dims=base.dims,
            )
        s_dim = self._slice_dim_for(dim_name, stop - start)
        return PyMcExpr("slice_axis", (base, pos, start, stop), dims=(s_dim,))

    def _prune_unused_slice_dims(self) -> None:
        """Drop intermediate synthetic slice dims eliminated by slice composition or folding."""
        if not self._slice_dims:
            return
        used: set[str] = set()
        for d_tuple in self.dims.values():
            used.update(d_tuple)
        trees: list[Any] = list(self.det_exprs.values()) + [expr for _, expr, _ in self.pot_exprs]
        for site in self.sites.values():
            trees += self._site_exprs(site)
        while trees:
            node = trees.pop()
            if not isinstance(node, PyMcExpr):
                continue
            used.update(node.dims)
            trees.extend(node.args)
        for key, s_dim in list(self._slice_dims.items()):
            if s_dim not in used:
                self.coords.pop(s_dim, None)
                self.seq_dims.discard(s_dim)
                self._slice_dims.pop(key, None)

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
        # For virtual `concat` axes, keep the index data as plain `Int` so `< bound` / `- offset` work!
        if not (_is_op(base, "concat") and pos == int(base.args[0])):
            self.index_of[str(ref.name)] = target_dim
        return ref

    def _try_bambi_design_dot(self, dot_var: Any, removed: set[int]) -> Any | None:
        """Recognize Bambi's `Dot(X_const_(N,P), v)` (with or without `ExpandDims`/`Squeeze`)."""
        if removed not in ({-1}, set()):
            return None
        lhs, rhs = dot_var.owner.inputs
        x_const = self._eval_const_array(lhs)
        if x_const is None or getattr(x_const, "ndim", 0) != 2:
            return None
        if removed == set() and getattr(rhs, "ndim", 0) != 1:
            return None
        n_rows, n_cols = int(x_const.shape[0]), int(x_const.shape[1])
        obs_dim = next(
            (d for d in self._current_target_dims if self._coord_size(d) == n_rows),
            None,
        )
        synth_obs_dim: str | None = None
        if obs_dim is None:
            synth_obs_dim = self._synth_dim(n_rows, f"obs_{n_rows}")
            obs_dim = synth_obs_dim
        # Unwrap outer ExpandDims{axis=1} on rhs
        rhs_inner = _strip_new_axes(rhs)
        # Collect 1D pieces (either a single scalar/1D var, `Join(axis=0, ...)`, or `MakeVector(...)`)
        join_inputs = _apply_of(rhs_inner, "Join")
        make_vec_inputs = _apply_of(rhs_inner, "MakeVector")
        if join_inputs is not None:
            join_op = rhs_inner.owner.op
            if hasattr(join_op, "axis"):
                axis_val = join_op.axis
                raw_pieces = join_inputs
            else:
                axis_val = _constant_data(join_inputs[0])
                raw_pieces = join_inputs[1:]
            if axis_val is None or int(axis_val) != 0:
                if synth_obs_dim is not None:
                    self.coords.pop(synth_obs_dim, None)
                return None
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
                    if synth_obs_dim is not None:
                        self.coords.pop(synth_obs_dim, None)
                    return None
                col_vec = x_const[:, col_cursor]
                col_cursor += 1
                col_ref = self._lift_const_data(col_vec, (obs_dim,), is_int=False, hint="X")
                terms.append(_call("mul", col_ref, p_node))
            elif len(p_dims) == 1:
                p_size = self._coord_size(p_dims[0])
                if p_size is None or col_cursor + p_size > n_cols:
                    if synth_obs_dim is not None:
                        self.coords.pop(synth_obs_dim, None)
                    return None
                block = x_const[:, col_cursor : col_cursor + p_size]
                col_cursor += p_size
                block_ref = self._lift_const_data(
                    block, (obs_dim, p_dims[0]), is_int=False, hint="X"
                )
                terms.append(_call("matmul", block_ref, p_node))
            else:
                if synth_obs_dim is not None:
                    self.coords.pop(synth_obs_dim, None)
                return None
        if col_cursor != n_cols or not terms:
            if synth_obs_dim is not None:
                self.coords.pop(synth_obs_dim, None)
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

    @staticmethod
    def _all_int_leaves(var: Any) -> bool:
        """Whether every leaf of PyTensor constant graph `var` has an integer dtype."""
        stack = [var]
        seen: set[int] = set()
        found_leaf = False
        while stack:
            cur = stack.pop()
            cid = id(cur)
            if cid in seen:
                continue
            seen.add(cid)
            owner = getattr(cur, "owner", None)
            if owner is None:
                found_leaf = True
                if "int" not in str(getattr(cur, "dtype", "")):
                    return False
            else:
                if _apply_of(cur, "Cast") is not None and str(getattr(cur, "dtype", "")).startswith(
                    "float"
                ):
                    return False
                stack.extend(owner.inputs)
        return found_leaf

    @staticmethod
    def _is_unary_autocast_const(var: Any) -> bool:
        """Whether `var` is a unary non-cast op on a bare constant (PyTensor 2.x `autocast_float`)."""
        owner = getattr(var, "owner", None)
        if owner is None or len(owner.inputs) != 1 or _apply_of(var, "Cast") is not None:
            return False
        inp = owner.inputs[0]
        return getattr(inp, "owner", None) is None and _constant_data(inp) is not None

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
        # PyTensor 2.x autocasts small exact literals (e.g. `2.0` -> `float32`, `2` -> `int8`),
        # so transcendental constants like `pt.sqrt(2.0)` inside PyMC 5.x `normal_lcdf` evaluate
        # as `float32`. Preserve the exact rounded float32 constant for implicit narrow-int ops
        # and unary ops on bare constants, while keeping explicit float32 casts/arithmetic rejected.
        if (
            value is not None
            and dtype.startswith("float")
            and (self._all_int_leaves(var) or self._is_unary_autocast_const(var))
        ):
            return _rounded(value, dtype)
        if value is not None or "int" not in dtype:
            raise NotImplementedError(
                f"cannot translate {dtype} arithmetic that `.num` does in double precision; "
                "use float64 data and constants, and `pytensor.config.floatX = 'float64'`"
            )
        return node

    def _align(self, operands: list[tuple[Any, tuple[str, ...]]]) -> tuple[str, ...]:
        """Named dims of the broadcast of PyTensor `operands`, given each one's own dims.

        PyTensor aligns axes by position from the right, and `.num` by name. Unifies
        synthetic dims of matching size; raises when two distinct user dims disagree.
        """
        names: dict[int, str] = {}
        for var, dims in operands:
            for axis, dim in _axis_names(var, dims).items():
                r_dim = self._resolve_dim(dim)
                if axis not in names:
                    names[axis] = r_dim
                else:
                    existing = self._resolve_dim(names[axis])
                    if existing != r_dim:
                        u = self._try_unify_dims(existing, r_dim)
                        if u is None:
                            raise NotImplementedError(
                                f"PyMC broadcasts dim {dim!r} against dim {names[axis]!r}; "
                                "`.num` aligns dims by name"
                            )
                        names[axis] = u
        return tuple(self._resolve_dim(names[axis]) for axis in sorted(names))

    def _normalize_reduce(
        self,
        op: Any,
        arg: Any,
        reduce_name: str,
        *,
        axes_override: tuple[int, ...] | None = None,
    ) -> Any:
        """Lower PyTensor reductions (`Sum`, `Mean`, `LogSumExp`, `Prod`, `Max`, `Min`)."""
        if axes_override is not None:
            norm_axes = axes_override
        elif arg.ndim == 0:
            norm_axes = ()
        else:
            raw_axis = getattr(op, "axis", None)
            if raw_axis is None:
                norm_axes = tuple(range(arg.ndim))
            elif isinstance(raw_axis, int):
                norm_axes = (raw_axis % arg.ndim,)
            else:
                norm_axes = tuple(a % arg.ndim for a in raw_axis)

        # If reducing a 1D expression in an untargeted context (e.g., `pm.Potential` with
        # raw constant arrays), offer a provisional dim that is dropped if unused.
        provisional_dim: str | None = None
        prev_target = self._current_target_dims
        if not prev_target and arg.ndim == 1:
            shape = self._static_shape(arg)
            if shape is not None:
                provisional_dim = self._synth_dim(shape[0], f"red_{shape[0]}")
                self._current_target_dims = (provisional_dim,)
        try:
            node = self._normalize(arg)
        finally:
            self._current_target_dims = prev_target
        if provisional_dim is not None and provisional_dim not in self._dims_of(node):
            self.coords.pop(provisional_dim, None)

        # Reducing `prod` solely over unnamed size-1 axes is the identity (e.g. `Prod(shape=(1,))` in HSGP).
        node_dims = self._dims_of(node)
        axis_map = _axis_names(arg, node_dims)
        neg_axes = [a - arg.ndim for a in norm_axes]
        arg_shape = getattr(getattr(arg, "type", None), "shape", None)
        if reduce_name == "prod" and all(
            na not in axis_map and arg_shape is not None and arg_shape[na] == 1
            for na in neg_axes
        ):
            return node

        # Preserve row-wise inner-product fusion `(a * b).sum(axis=-1)` -> `dot(a, b)`.
        if reduce_name == "sum" and norm_axes == (arg.ndim - 1,) and _is_op(node, "mul"):
            lhs, rhs = node.args
            ld, rd = self._dims_of(lhs), self._dims_of(rhs)
            if ld and rd and ld[-1] == rd[-1]:
                self._require_last_axis(arg, node)
                return self._product("dot", lhs, rhs)

        if any(na not in axis_map for na in neg_axes):
            raise NotImplementedError("cannot translate a reduction over an unnamed axis")
        red_dims = tuple(axis_map[na] for na in neg_axes)
        if not red_dims:
            return node
        if reduce_name == "log_sum_exp" and (
            len(red_dims) < len(node_dims)
            or self._contains_op(node, {"axis_map"}, stop_at_scan=True)
            or self._has_trailing_partial_index(node)
            or any(node_dims.count(d) > red_dims.count(d) for d in set(red_dims))
        ):
            ordered_axes = sorted(axis_map)
            pos_axes = tuple(ordered_axes.index(na) for na in neg_axes)
            return PyMcExpr("log_sum_exp_axes", (node, pos_axes))
        # Reject ambiguous partial reductions over one copy of a repeated dim.
        for d in set(red_dims):
            if node_dims.count(d) > red_dims.count(d):
                raise NotImplementedError(
                    f"cannot translate partial reduction over repeated dim {d!r}"
                )
        if len(red_dims) == len(node_dims):
            return PyMcExpr(reduce_name, (node,), dims=())
        return PyMcExpr(reduce_name, (node,), dims=red_dims)

    # ---------------------------------------------------------- named dims

    def _dims_of(self, node: Any) -> tuple[str, ...]:
        if not isinstance(node, PyMcExpr):
            return ()
        if node.op == "scan_idx":
            return ()
        if node.op == "scan_carry":
            return self._resolve_dims(self._scan_var_dims.get(str(node.name), node.dims))
        if node.op == "scan":
            return self._resolve_dims(node.dims)
        if node.op == "axis_map":
            return self._dims_of(node.args[0])
        if node.op == "log_sum_exp_axes":
            in_d = self._dims_of(node.args[0])
            red_set = {int(a) for a in node.args[1]}
            return tuple(d for i, d in enumerate(in_d) if i not in red_set)
        if node.op == "ref":
            return self._resolve_dims(self.dims[str(node.name)])
        if node.op in ("zeros", "ones"):
            return self._resolve_dims(node.dims)
        if node.op == "diag":
            if node.dims:
                return self._resolve_dims(node.dims) * 2
            arg_dims = self._dims_of(node.args[0])
            return (*arg_dims, *arg_dims[-1:])
        if node.op == "slice_axis":
            base, pos, _, _ = node.args
            base_dims = list(self._dims_of(base))
            base_dims[int(pos)] = self._resolve_dim(node.dims[0])
            return tuple(base_dims)
        if node.op == "concat":
            dim = int(node.args[0])
            cat_dim = self._resolve_dim(node.dims[0])
            part_sizes = node.args[1]
            parts = node.args[2:]
            for sz, p in zip(part_sizes, parts):
                pd = self._dims_of(p)
                if sz > 1 and len(pd) >= 1:
                    out_d = list(pd)
                    out_d[dim] = cat_dim
                    return tuple(out_d)
            best_non_cat = max((self._dims_of(p) for p in parts), key=len, default=())
            return (cat_dim, *best_non_cat)
        if node.op == "stack":
            axis = int(node.args[0])
            item_dims = self._dims_of(node.args[1])
            return (*item_dims[:axis], self._resolve_dim(node.dims[0]), *item_dims[axis:])
        if node.op == "row_matmul":
            lhs, rhs = node.args
            ld, rd = self._dims_of(lhs), self._dims_of(rhs)
            return (*rd[:-1], *ld[:-1])
        if node.op in ("sum", "mean", "prod", "max", "min", "log_sum_exp"):
            if not node.dims:
                return ()
            red = {self._resolve_dim(d) for d in node.dims}
            return tuple(d for d in self._dims_of(node.args[0]) if d not in red)
        if node.op == "index":
            base, *elems = node.args
            out: list[str] = []
            base_dims = self._dims_of(base)
            for pos, dim in enumerate(base_dims):
                elem = elems[pos] if pos < len(elems) else _FULL_SLICE
                new = (dim,) if elem == _FULL_SLICE else self._dims_of(elem)
                out += [d for d in new if elem == _FULL_SLICE or d not in out]
            return tuple(out)
        if node.op == "matmul":
            ld, rd = self._dims_of(node.args[0]), self._dims_of(node.args[1])
            return (*ld[:-1], *rd[:-2], *(rd[-1:] if len(rd) > 1 else ()))
        if node.dims:
            return self._resolve_dims(node.dims)
        dims = [self._dims_of(a) for a in node.args]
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
        trees = list(self.det_exprs.values()) + [expr for _, expr, _ in self.pot_exprs]
        for site in self.sites.values():
            trees += self._site_exprs(site)
        while trees:
            node = trees.pop()
            if not isinstance(node, PyMcExpr):
                continue
            if node.op == "scan":
                trees.append(node.args[3])
                trees.append(node.args[4])
                continue
            trees += node.args
            if node.op != "index":
                continue
            base, *elems = node.args
            for pos, (dim, elem) in enumerate(zip(self._dims_of(base), elems)):
                r_dim = self._resolve_dim(dim)
                if _is_scalar(elem):
                    size = self._coord_size(r_dim)
                    if size is not None and elem >= size:
                        raise IndexError(f"index {elem} is out of bounds for dim {r_dim!r}")
                    self.seq_dims.add(r_dim)
                elif _is_op(elem, "ref") and elem.name in self.data_types:
                    # Keep concat-axis index data as plain `Int` for `< bound` / `- offset`.
                    if _is_op(base, "concat") and pos == int(base.args[0]):
                        continue
                    prev = self.index_of.get(elem.name)
                    if prev is None:
                        self.index_of[elem.name] = r_dim
                    else:
                        u = self._try_unify_dims(prev, r_dim)
                        if u is None:
                            raise ValueError(
                                f"data {elem.name!r} indexes both {prev!r} and {r_dim!r}"
                            )
                        self.index_of[elem.name] = u

    # ------------------------------------------------------------ rendering

    def _render(self, node: Any, plates: _Plates) -> Expr:
        """Render the element of `node` that belongs to the current `plates`."""
        if isinstance(node, Expr):
            return node
        if _is_scalar(node):
            return literal(node)
        if node.op == "scan_idx":
            return Expr(str(node.name))
        if node.op == "scan_carry":
            return self._render_indexed(
                Expr(str(node.name)), self._dims_of(node), [], plates
            )
        if node.op == "scan":
            return self._render_scan(node, [], plates)
        if node.op == "log_sum_exp_axes":
            return self._render_log_sum_exp_axes(node.args[0], node.args[1], plates)
        if node.op == "axis_map":
            inner_e, positions, out_rank = node.args
            if len(plates) >= int(out_rank):
                base_off = len(plates) - int(out_rank)
                outer_p = plates[:base_off]
                axis_p = plates[base_off:]
                mapped_plates = (*outer_p, *(axis_p[int(p)] for p in positions))
                return self._render(inner_e, mapped_plates)
            return self._render(inner_e, plates)
        if node.op == "ref":
            return self._render_indexed(
                Expr(self._num_ident(node.name)), self._dims_of(node), [], plates
            )
        if node.op == "slice_axis":
            return self._render_slice(node, [], plates)
        if node.op == "concat":
            return self._render_concat(node, [], plates)
        if node.op == "row_matmul":
            return self._render_row_matmul(node, [], plates)
        if node.op == "stack":
            raise NotImplementedError("cannot translate `stack` outside a summed or indexed context")
        if node.op == "index":
            base, *elems = node.args
            if _is_op(base, "scan"):
                return self._render_scan(base, elems, plates)
            if _is_op(base, "slice_axis"):
                return self._render_slice(base, elems, plates)
            if _is_op(base, "concat"):
                return self._render_concat(base, elems, plates)
            if _is_op(base, "row_matmul"):
                return self._render_row_matmul(base, elems, plates)
            if _is_op(base, "stack"):
                axis = int(base.args[0])
                if axis < len(elems) and _is_scalar(elems[axis]):
                    chosen = base.args[1 + int(elems[axis])]
                    rest = elems[:axis] + elems[axis + 1 :]
                    return self._render(
                        self._index(chosen, rest) if any(e != _FULL_SLICE for e in rest) else chosen,
                        plates,
                    )
                raise NotImplementedError("cannot index a `stack` with a non-constant index")
            return self._render_indexed(
                self._render(base, ()), self._dims_of(base), elems, plates
            )
        if node.op in ("sum", "mean", "prod", "max", "min", "log_sum_exp"):
            inner_node = node.args[0]
            node_dims = self._dims_of(inner_node)
            red_dims = self._resolve_dims(node.dims) if node.dims else node_dims
            inner_plates = tuple(p for p in plates if p[1] not in red_dims)
            inner = self._render(inner_node, inner_plates)
            if node.dims:
                dim_args = ", ".join(self._num_ident(d) for d in red_dims)
                return Expr(f"{node.op}({inner.render()}, {dim_args})")
            return Expr(f"{node.op}({inner.render()})")
        if node.op == "select":
            c, t, f = (self._render(a, plates) for a in node.args)
            plate_dims = {d for _, d in plates}
            out_dims = [d for d in self._dims_of(node) if d not in plate_dims]
            then_dims = [d for d in self._dims_of(node.args[1]) if d not in plate_dims]
            if out_dims and not then_dims:
                t = t * ones(*(self._num_ident(d) for d in out_dims))
            return select(c, t, f)
        if node.op in ("zeros", "ones"):
            rest = [d for d in self._resolve_dims(node.dims) if d not in {dim for _, dim in plates}]
            if not rest:
                return Expr("0" if node.op == "zeros" else "1")
            return (zeros if node.op == "zeros" else ones)(
                *(self._num_ident(d) for d in rest)
            )
        if node.op == "neg":
            return -self._render(node.args[0], plates)
        if node.op in _BINARY_OPS:
            lhs, rhs = (self._render(a, plates) for a in node.args)
            return _BINARY_OPS[node.op](lhs, rhs)
        if node.op == "diag":
            arg = node.args[0]
            if node.dims:
                return diag(
                    self._render(arg, plates), self._num_ident(self._resolve_dim(node.dims[0]))
                )
            return diag(self._render_along(arg, -1, plates))
        if node.op in ("matmul", "dot"):
            return self._render_product(node, plates)
        if node.op == "softmax":
            inner = self._render_along(node.args[0], -1, plates)
        else:
            inner = self._render(node.args[0], plates)
        return Expr(f"{node.op}({inner.render()})")

    def _get_loop_dim_for(self, dim: str, active_dims: set[str]) -> str:
        """Return `dim` if not active in enclosing plates/scans, else a fresh companion `seq` dim."""
        d_res = self._resolve_dim(dim)
        if d_res not in active_dims:
            self.seq_dims.add(d_res)
            return d_res
        cnt = 2
        while True:
            key = (d_res, cnt)
            alias_dim = self._repeat_plate_dims.get(key)
            if alias_dim is None:
                sz = self._coord_size(d_res)
                if sz is None:
                    raise NotImplementedError(
                        f"cannot create companion loop dim for unsized dim {d_res!r}"
                    )
                alias_dim = self._synth_dim(int(sz), f"{d_res}_r{cnt}", seq=True)
                idx_name = self._num_ident(f"id_{d_res}_{alias_dim}")
                self.dims[idx_name] = (alias_dim,)
                self.index_of[idx_name] = d_res
                self.data_types[idx_name] = Int
                self.extracted_data[idx_name] = list(range(int(sz)))
                self._repeat_plate_dims[key] = alias_dim
                self._repeat_plate_aliases[alias_dim] = (d_res, idx_name)
            if alias_dim not in active_dims:
                self.seq_dims.add(alias_dim)
                return alias_dim
            cnt += 1

    def _pop_plate_for_dim(
        self,
        free_plates: list[tuple[str, str]],
        target_dim: str,
        *,
        for_arith: bool = False,
    ) -> Expr | None:
        """Consume the first free plate matching `target_dim` (direct or repeat alias) in positional order."""
        r_target = self._resolve_dim(target_dim)
        for p in free_plates:
            p_dim = self._resolve_dim(p[1])
            if p_dim == r_target:
                free_plates.remove(p)
                return Expr(p[0])
            alias = self._repeat_plate_aliases.get(p_dim)
            if alias is not None and self._resolve_dim(alias[0]) == r_target:
                free_plates.remove(p)
                return Expr(p[0]) if for_arith else Expr(f"{self._num_ident(alias[1])}[{p[0]}]")
        return None

    def _needs_scan_all_materialization(self, expr: Any, target_dims: tuple[str, ...]) -> bool:
        if not target_dims:
            return False
        if len(set(target_dims)) != len(target_dims):
            return True
        if self._contains_op(
            expr,
            {
                "axis_map",
                "concat",
                "row_matmul",
                "stack",
                "log_sum_exp_axes",
                "slice_axis",
            },
            stop_at_scan=True,
        ):
            return True
        return self._has_trailing_partial_index(expr)

    def _render_vectorized(
        self, expr: Any, target_dims: tuple[str, ...], plates: _Plates
    ) -> Expr:
        """Render `expr` with free dims `target_dims`, wrapping in `scan_all` if needed."""
        t_dims = self._resolve_dims(target_dims)
        if not t_dims or not self._needs_scan_all_materialization(expr, t_dims):
            return self._render(expr, plates)
        active_dims = {self._resolve_dim(d) for _, d in plates}
        loop_plates: list[tuple[str, str]] = []
        taken = set(self.used_num_names) | set(self.coords) | set(self.dims) | {v for v, _ in plates}
        for d in t_dims:
            loop_d = self._get_loop_dim_for(d, active_dims)
            active_dims.add(loop_d)
            v = next(
                c for c in ("k", "j", "i", "m", "n", *(f"s{n}" for n in range(len(taken) + 2)))
                if c not in taken
            )
            taken.add(v)
            loop_plates.append((v, loop_d))
        body_e = self._render(expr, (*plates, *loop_plates))
        for idx in range(len(loop_plates) - 1, -1, -1):
            v, loop_d = loop_plates[idx]
            rem_dims = tuple(self._num_ident(ld) for _, ld in loop_plates[idx + 1 :])
            init_e = zeros(*rem_dims) if rem_dims else Expr("0.0")
            body_e = Expr(
                f"scan_all {v} in {self._num_ident(loop_d)} init {init_e.render()} with |_| {{ {body_e.render()} }}"
            )
        return body_e

    def _render_scan(self, node: PyMcExpr, elems: list[Any], plates: _Plates) -> Expr:
        seq_dim, t_var, carry_var, init_expr, body_expr, collect_all = node.args
        r_seq = self._resolve_dim(seq_dim)
        out_dims = self._dims_of(node)
        carry_dims = out_dims[1:] if collect_all else out_dims

        active_dims = {self._resolve_dim(d) for _, d in plates}
        loop_seq = self._get_loop_dim_for(r_seq, active_dims)

        outer_for_init = tuple(p for p in plates if self._resolve_dim(p[1]) not in set(out_dims))
        init_e = self._render_vectorized(init_expr, carry_dims, outer_for_init)
        body_plates = (*outer_for_init, (str(t_var), loop_seq))
        body_e = self._render_vectorized(body_expr, carry_dims, body_plates)
        kw = "scan_all" if collect_all else "scan"
        scan_e = Expr(
            f"{kw} {t_var} in {self._num_ident(loop_seq)} init {init_e.render()} with |{carry_var}| {{ {body_e.render()} }}"
        )
        actual_out_dims = (loop_seq, *carry_dims) if collect_all else carry_dims
        if elems or any(self._resolve_dim(p[1]) in actual_out_dims for p in plates):
            return self._render_indexed(scan_e, actual_out_dims, elems, plates)
        return scan_e

    def _render_log_sum_exp_axes(
        self, inner: Any, lse_axes: tuple[int, ...], plates: _Plates
    ) -> Expr:
        in_dims = self._dims_of(inner)
        red_ax_set = {int(a) for a in lse_axes}
        red_dims = tuple(in_dims[a] for a in sorted(red_ax_set))
        rem_dims = tuple(d for i, d in enumerate(in_dims) if i not in red_ax_set)
        plate_dim_set = {self._resolve_dim(d) for _, d in plates}

        direct_ok = (
            len(set(in_dims)) == len(in_dims)
            and all(d not in plate_dim_set for d in red_dims)
            and not self._contains_op(
                inner,
                {
                    "axis_map",
                    "concat",
                    "row_matmul",
                    "slice_axis",
                    "stack",
                    "log_sum_exp_axes",
                },
                stop_at_scan=True,
            )
            and not self._has_trailing_partial_index(inner)
        )
        if direct_ok:
            inner_e = self._render(
                inner, tuple(p for p in plates if self._resolve_dim(p[1]) not in red_dims)
            )
            if not rem_dims:
                return Expr(f"log_sum_exp({inner_e.render()})")
            dim_args = ", ".join(self._num_ident(d) for d in red_dims)
            return Expr(f"log_sum_exp({inner_e.render()}, {dim_args})")

        free_plates = list(plates)
        active_dims = {self._resolve_dim(d) for _, d in plates}
        taken = set(self.used_num_names) | set(self.coords) | set(self.dims) | {v for v, _ in plates}
        axis_plates: list[tuple[str, str] | None] = [None] * len(in_dims)
        red_loop_plates: list[tuple[str, str]] = []

        for ax, d in enumerate(in_dims):
            if ax in red_ax_set:
                continue
            matched = next((p for p in free_plates if self._resolve_dim(p[1]) == d), None)
            if matched is None:
                matched = next(
                    (
                        p
                        for p in free_plates
                        if self._resolve_dim(p[1]) in self._repeat_plate_aliases
                        and self._resolve_dim(self._repeat_plate_aliases[self._resolve_dim(p[1])][0]) == d
                    ),
                    None,
                )
            if matched is None:
                raise NotImplementedError(
                    f"logsumexp over axis {lse_axes} with unplated remaining dim {d!r} is not supported"
                )
            free_plates.remove(matched)
            axis_plates[ax] = matched

        for ax in sorted(red_ax_set):
            d = in_dims[ax]
            loop_d = self._get_loop_dim_for(d, active_dims)
            active_dims.add(loop_d)
            v = next(
                c for c in ("r", "q", "k", "j", "i", *(f"r{n}" for n in range(len(taken) + 2)))
                if c not in taken
            )
            taken.add(v)
            axis_plates[ax] = (v, loop_d)
            red_loop_plates.append((v, loop_d))

        full_plates = (*free_plates, *(p for p in axis_plates if p is not None))
        elem_e = self._render(inner, full_plates)
        for idx in range(len(red_loop_plates) - 1, -1, -1):
            v, loop_d = red_loop_plates[idx]
            rem_loop_dims = tuple(self._num_ident(ld) for _, ld in red_loop_plates[idx + 1 :])
            init_e = zeros(*rem_loop_dims) if rem_loop_dims else Expr("0.0")
            elem_e = Expr(
                f"scan_all {v} in {self._num_ident(loop_d)} init {init_e.render()} with |_| {{ {elem_e.render()} }}"
            )
        return Expr(f"log_sum_exp({elem_e.render()})")

    def _render_concat(self, node: PyMcExpr, elems: list[Any], plates: _Plates) -> Expr:
        """Render axis-0 `concat` at a static scalar, plate variable, or integer data index."""
        dim = int(node.args[0])
        part_sizes: tuple[int, ...] = tuple(int(s) for s in node.args[1])
        parts = list(node.args[2:])
        cat_dim = self._resolve_dim(node.dims[0])
        node_dims = self._dims_of(node)
        if dim != 0:
            raise NotImplementedError(f"pt.concatenate along axis {dim} is not supported")
        elem0 = elems[0] if len(elems) > 0 else _FULL_SLICE
        rest_elems = list(elems[1:])
        rem_plates = list(plates)
        if elem0 == _FULL_SLICE:
            idx_popped = self._pop_plate_for_dim(rem_plates, cat_dim, for_arith=True)
            if idx_popped is None:
                raise NotImplementedError(
                    "cannot translate `pt.concatenate` outside an indexed or plated context"
                )
            idx_e: Expr = idx_popped
        elif _is_scalar(elem0):
            ci = int(elem0)
            off = 0
            for sz, part in zip(part_sizes, parts):
                if ci < off + sz:
                    local_i = ci - off
                    p_dims = self._dims_of(part)
                    if sz == 1 and len(p_dims) == len(node_dims) - 1:
                        return self._render(
                            self._index(part, rest_elems)
                            if any(e != _FULL_SLICE for e in rest_elems)
                            else part,
                            tuple(rem_plates),
                        )
                    return self._render(
                        self._index(part, [local_i, *rest_elems]),
                        tuple(rem_plates),
                    )
                off += sz
            raise IndexError(
                f"index {ci} out of bounds for concatenated axis of size {sum(part_sizes)}"
            )
        else:
            idx_e = self._render(elem0, plates)

        offsets: list[int] = []
        acc_off = 0
        for sz in part_sizes:
            offsets.append(acc_off)
            acc_off += sz

        piece_exprs: list[Expr] = []
        for j, (off_j, sz_j, part) in enumerate(zip(offsets, part_sizes, parts)):
            p_dims = self._dims_of(part)
            if sz_j == 1 and len(p_dims) == len(node_dims) - 1:
                if any(e != _FULL_SLICE for e in rest_elems):
                    p_expr = self._render(
                        self._index(part, rest_elems), tuple(rem_plates)
                    )
                else:
                    p_expr = self._render(part, tuple(rem_plates))
            else:
                if sz_j == 1:
                    local_idx: Any = literal(0)
                elif len(parts) == 1:
                    local_idx = idx_e
                elif j == 0:
                    local_idx = select(Expr(f"({idx_e.render()} < {sz_j})"), idx_e, literal(0))
                elif j == len(parts) - 1:
                    local_idx = select(
                        Expr(f"({idx_e.render()} < {off_j})"),
                        literal(0),
                        idx_e - literal(off_j),
                    )
                else:
                    in_rng = Expr(
                        f"(({idx_e.render()} >= {off_j}) && ({idx_e.render()} < {off_j + sz_j}))"
                    )
                    local_idx = select(in_rng, idx_e - literal(off_j), literal(0))
                p_expr = self._render(
                    self._index(part, [local_idx, *rest_elems]),
                    tuple(rem_plates),
                )
            piece_exprs.append(p_expr)

        res = piece_exprs[-1]
        for j in range(len(parts) - 2, -1, -1):
            bound = offsets[j] + part_sizes[j]
            res = select(Expr(f"({idx_e.render()} < {bound})"), piece_exprs[j], res)
        return res

    def _render_slice(self, node: PyMcExpr, elems: list[Any], plates: _Plates) -> Expr:
        """Render a `slice_axis` node inside enclosing plates over its slice dim(s)."""
        cur: Any = node
        slice_map: dict[int, tuple[str, int]] = {}
        while _is_op(cur, "slice_axis"):
            base, pos, start, _ = cur.args
            pos_i = int(pos)
            slice_dim = self._resolve_dim(cur.dims[0])
            if pos_i in slice_map:
                outer_dim, outer_start = slice_map[pos_i]
                slice_map[pos_i] = (outer_dim, outer_start + int(start))
            else:
                slice_map[pos_i] = (slice_dim, int(start))
            cur = base
        base_dims = self._dims_of(cur)
        base_expr = self._render(cur, ())
        free_plates = list(plates)
        out: list[Any] = []
        skipped = False
        for pos, dim in enumerate(base_dims):
            elem = elems[pos] if pos < len(elems) else _FULL_SLICE
            if pos in slice_map:
                slice_dim, start = slice_map[pos]
                if elem == _FULL_SLICE:
                    idx_expr_opt = self._pop_plate_for_dim(free_plates, slice_dim, for_arith=True)
                    if idx_expr_opt is None:
                        raise NotImplementedError(
                            f"cannot translate partial slice on {dim!r} outside a plated or summed context"
                        )
                    idx_expr = idx_expr_opt
                    # `.num` requires an integer expression (not a bare plate index of a different dim)
                    # when indexing `seq` dim `dim` from inside a plate over `slice_dim`.
                    elem_out: Any = (
                        idx_expr
                        if (start == 0 and slice_dim == dim)
                        else (idx_expr + literal(start))
                    )
                elif _is_scalar(elem):
                    elem_out = literal(int(elem) + start)
                else:
                    idx_expr = self._render(elem, plates)
                    elem_out = idx_expr if start == 0 else (idx_expr + literal(start))
            elif elem == _FULL_SLICE:
                popped = self._pop_plate_for_dim(free_plates, dim)
                if popped is None:
                    skipped = True
                    continue
                elem_out = popped
            else:
                elem_out = self._render(elem, plates)
            if skipped:
                raise NotImplementedError(
                    f"`.num` cannot index dim {dim!r} of `{base_expr.render()}` "
                    "and keep an earlier dim whole"
                )
            out.append(elem_out)
        return base_expr[tuple(out)] if out else base_expr

    def _render_row_matmul(self, node: PyMcExpr, elems: list[Any], plates: _Plates) -> Expr:
        """Render `(A @ B.T).T` indexed at `(row_idx, col_idx)` as `(A @ B[row_idx])[col_idx]`."""
        lhs, rhs = node.args
        ld, rd = self._dims_of(lhs), self._dims_of(rhs)
        row_dim, col_dim = rd[0], ld[0]
        row_elem = elems[0] if len(elems) > 0 else _FULL_SLICE
        col_elem = elems[1] if len(elems) > 1 else _FULL_SLICE
        if row_elem == _FULL_SLICE:
            found_row = [p for p in plates if p[1] == row_dim]
            if not found_row:
                raise NotImplementedError(
                    "cannot translate `(A @ B.T).T` without indexing or plating its leading dim"
                )
            row_idx_expr: Any = Expr(found_row[0][0])
        else:
            row_idx_expr = self._render(row_elem, plates)
        lhs_expr = self._render(lhs, ())
        rhs_row_expr = self._render(rhs, ())[row_idx_expr]
        vec_expr = lhs_expr @ rhs_row_expr
        if col_elem == _FULL_SLICE:
            found_col = [p for p in plates if p[1] == col_dim]
            if found_col:
                return vec_expr[Expr(found_col[0][0])]
            return vec_expr
        return vec_expr[self._render(col_elem, plates)]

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
        if dims.count(dim) == 1 or all(self._resolve_dim(d) != dim for _, d in plates):
            return self._render(node, tuple(p for p in plates if self._resolve_dim(p[1]) != dim))
        if _is_op(node, "ref") and axis == -1:
            # Square matrix: only the leading axis belongs to the plate.
            return self._render_indexed(Expr(self._num_ident(str(node.name))), dims[:-1], [], plates)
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
                popped = self._pop_plate_for_dim(free_plates, dim)
                if popped is None:
                    skipped = True
                    continue
                elem_out: Any = popped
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
                chol_base = _cholesky_input(_strip_new_axes(chol))
                if chol_base is not None:
                    params = {"mu": self._normalize(values[0]), "cov": self._normalize(chol_base)}
                    return self._make_site(name, key, family, params, None, None, None)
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
                dtype_kind = getattr(getattr(cdata, "dtype", None), "kind", "")
                params[n] = self._lift_const_data(
                    cdata,
                    self.dims[name],
                    is_int=dtype_kind in ("i", "u"),
                    hint=f"{name}_{n}",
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
        # Validate strictly positive Pareto parameters (`alpha > 0` and `m > 0`).
        if family.num == "pareto":
            for p_name in ("alpha", "m"):
                val = self._constant(params[p_name])
                if val is not None and not (math.isfinite(val) and val > 0.0):
                    raise ValueError(
                        f"{name!r}: `pareto` requires strictly positive `{p_name}`, got {val}"
                    )
        # Check positivity for lifted constant parameter arrays on positive-parameter families too.
        for p_name, p_node in params.items():
            if not _is_op(p_node, "ref") or str(p_node.name) not in self._lifted_const_arrays:
                continue
            if p_name in ("sigma", "beta", "alpha", "lam", "nu", "b", "a", "m") and family.num in (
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
                "pareto",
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
        if node.op in (
            "scan",
            "scan_idx",
            "scan_carry",
            "concat",
            "stack",
            "axis_map",
            "log_sum_exp_axes",
        ):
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
        self._hoist_site_exprs(site)
        batch, event = self._split_dims(site)
        plates = self._plates_for(batch)
        support = self._support(site, event, plates)
        with ExitStack() as stack:
            index = tuple(
                stack.enter_context(self.out.plate(var, self._num_ident(dim)))
                for var, dim in plates
            )
            dist = self._dist(site, plates, event)
            self.out.rv(self._num_ident(site.name), dist, support=support, index=index or None)

    def _emit_observed(self, site: _Site) -> None:
        self._hoist_site_exprs(site)
        batch, event = self._split_dims(site)
        plates = self._plates_for(batch)
        data_name = self.alias[site.name]
        with ExitStack() as stack:
            for var, dim in plates:
                stack.enter_context(self.out.plate(var, self._num_ident(dim)))
            target = self._render(PyMcExpr("ref", name=data_name), plates)
            self.out.observe(target, self._dist(site, plates, event))

    def _contains_raw_expr(self, node: Any, visited_dets: set[str] | None = None) -> bool:
        """Whether `node` contains an opaque `.num` `Expr` (directly or via a deterministic)."""
        if isinstance(node, Expr):
            return True
        if not isinstance(node, PyMcExpr):
            return False
        if visited_dets is None:
            visited_dets = set()
        if node.op == "ref":
            ref = str(node.name)
            if ref in self.det_exprs and ref not in visited_dets:
                visited_dets.add(ref)
                return self._contains_raw_expr(self.det_exprs[ref], visited_dets)
            return False
        return any(self._contains_raw_expr(a, visited_dets) for a in node.args)

    def _free_param_scope(
        self,
        pot_name: str,
        expr: Any,
        explicit_deps: tuple[str, ...] | None = None,
    ) -> tuple[str, ...]:
        """Collect all free `.num` parameter names referenced directly or transitively by `expr`."""
        has_raw_expr = self._contains_raw_expr(expr)
        if has_raw_expr and not explicit_deps:
            raise ValueError(
                f"potential {pot_name!r} contains an opaque `Expr` whose free parameter "
                "dependencies cannot be discovered automatically; pass explicit `deps=(...)` "
                "or construct it with `PyMcExpr`"
            )
        free_names = {str(rv.name) for rv in self.free}
        lkj_parts = {
            part
            for name in self.packed_chol
            for part in (f"{name}_stds", f"{name}_corr_chol")
        }
        queue = list(_refs(expr))
        if explicit_deps is not None:
            for dep in explicit_deps:
                if dep not in free_names and dep not in self.det_exprs and dep not in lkj_parts:
                    raise ValueError(
                        f"potential {pot_name!r}: explicit dep {dep!r} is not a free parameter "
                        "or deterministic of the model"
                    )
                queue.append(dep)
        visited_dets: set[str] = set()
        found_raw: set[str] = set()
        while queue:
            ref = queue.pop()
            if ref in self.det_exprs and ref not in visited_dets:
                visited_dets.add(ref)
                queue.extend(_refs(self.det_exprs[ref]))
            elif ref in self.packed_chol:
                found_raw.add(f"{ref}_stds")
                found_raw.add(f"{ref}_corr_chol")
            else:
                found_raw.add(ref)
        ordered_free: list[str] = []
        for rv in self.free:
            name = str(rv.name)
            if name in self.packed_chol:
                for part in (f"{name}_stds", f"{name}_corr_chol"):
                    if part in found_raw:
                        ordered_free.append(self._num_ident(part))
            elif name in found_raw:
                ordered_free.append(self._num_ident(name))
        if has_raw_expr and not ordered_free:
            raise ValueError(
                f"potential {pot_name!r} with an opaque `Expr` must declare at least one "
                "free parameter in `deps`"
            )
        return tuple(ordered_free)

    @staticmethod
    def _contains_op(node: Any, ops: set[str], *, stop_at_scan: bool = False) -> bool:
        if not isinstance(node, PyMcExpr):
            return False
        if node.op in ops:
            return True
        if stop_at_scan and node.op == "scan":
            return False
        return any(
            _PyMcTranslator._contains_op(a, ops, stop_at_scan=stop_at_scan) for a in node.args
        )

    @staticmethod
    def _has_trailing_partial_index(node: Any) -> bool:
        """True if `node` contains `index(base, elems)` outside a `scan` skipping an earlier dim."""
        if not isinstance(node, PyMcExpr):
            return False
        if node.op == "scan":
            return False
        if node.op == "index":
            _, *elems = node.args
            seen_slice = False
            for e in elems:
                if e == _FULL_SLICE:
                    seen_slice = True
                elif seen_slice:
                    return True
        return any(_PyMcTranslator._has_trailing_partial_index(a) for a in node.args)

    def _canonicalize_dims(self) -> None:
        """Resolve all `_dim_aliases` across dims, index_of, seq_dims, sites, and scan vars."""
        for vname in list(self.dims):
            self.dims[vname] = self._resolve_dims(self.dims[vname])
        for dname in list(self.index_of):
            self.index_of[dname] = self._resolve_dim(self.index_of[dname])
        self.seq_dims = {self._resolve_dim(d) for d in self.seq_dims}
        self._stack_dims = {self._resolve_dim(d) for d in self._stack_dims}
        self._concat_dims = {self._resolve_dim(d) for d in self._concat_dims}
        for s_var in list(self._scan_var_dims):
            self._scan_var_dims[s_var] = self._resolve_dims(self._scan_var_dims[s_var])
        for site in self.sites.values():
            site.dims = self._resolve_dims(site.dims)

    def _get_or_create_slice_index_data(
        self, base_dim: str, s_dim: str, st: int, lim: int
    ) -> str:
        b_res = self._resolve_dim(base_dim)
        s_res = self._resolve_dim(s_dim)
        key = (b_res, s_res, int(st), int(lim))
        existing = self._slice_index_data.get(key)
        if existing is not None:
            return existing
        raw = f"sidx_{b_res}_{st}_{lim}"
        idx_name = self._num_ident(raw)
        while idx_name in self.dims:
            self._lifted_const_counter += 1
            idx_name = self._num_ident(f"{raw}_{self._lifted_const_counter}")
        self.dims[idx_name] = (s_res,)
        self.index_of[idx_name] = b_res
        self.data_types[idx_name] = Int
        self.extracted_data[idx_name] = list(range(int(st), int(lim)))
        self._slice_index_data[key] = idx_name
        return idx_name

    def _materialize_unplated_slices(self, expr: Any, plate_dims: set[str]) -> Any:
        """Convert unplated `slice_axis` on bindable bases into static `index[Base][Slice]` lookups."""
        if not isinstance(expr, PyMcExpr):
            return expr
        if expr.op == "slice_axis":
            base, pos, st, lim = expr.args
            pos_i, st_i, lim_i = int(pos), int(st), int(lim)
            if not expr.dims:
                return PyMcExpr(
                    "slice_axis",
                    (self._materialize_unplated_slices(base, plate_dims), pos_i, st_i, lim_i),
                    dims=(),
                )
            s_dim = self._resolve_dim(expr.dims[0])
            if s_dim in plate_dims:
                return PyMcExpr(
                    "slice_axis",
                    (self._materialize_unplated_slices(base, plate_dims), pos_i, st_i, lim_i),
                    dims=(s_dim,),
                )
            if (
                pos_i != 0
                or _is_op(base, "concat")
                or _is_op(base, "stack")
                or _is_op(base, "row_matmul")
                or (_is_op(base, "index") and _is_op(base.args[0], "concat"))
            ):
                return PyMcExpr(
                    "slice_axis",
                    (self._materialize_unplated_slices(base, plate_dims), pos_i, st_i, lim_i),
                    dims=(s_dim,),
                )
            new_base = self._materialize_unplated_slices(base, set())
            base_dims = self._dims_of(new_base)
            if not base_dims:
                return PyMcExpr("slice_axis", (new_base, pos_i, st_i, lim_i), dims=(s_dim,))
            idx_name = self._get_or_create_slice_index_data(base_dims[0], s_dim, st_i, lim_i)
            return PyMcExpr("index", (new_base, PyMcExpr("ref", name=idx_name)))
        if expr.op == "index":
            base, *elems = expr.args
            base_dims = self._dims_of(base)
            for pos, e in enumerate(elems):
                if e != _FULL_SLICE and _is_scalar(e) and pos < len(base_dims):
                    self.seq_dims.add(base_dims[pos])
            if _is_op(base, "slice_axis"):
                extra_s = {self._resolve_dim(base.dims[0])} if base.dims else set()
                new_base = self._materialize_unplated_slices(base, plate_dims | extra_s)
                new_elems = [self._materialize_unplated_slices(e, plate_dims) for e in elems]
                return PyMcExpr("index", (new_base, *new_elems))
            new_base = self._materialize_unplated_slices(base, set())
            new_elems = [self._materialize_unplated_slices(e, plate_dims) for e in elems]
            return PyMcExpr("index", (new_base, *new_elems))
        if expr.op in ("sum", "mean", "prod", "max", "min", "log_sum_exp", "softmax"):
            inner_plates = set(plate_dims)
            if expr.op == "softmax":
                d = self._dims_of(expr.args[0])
                if d:
                    inner_plates.discard(d[-1])
            elif expr.dims:
                for rd in expr.dims:
                    inner_plates.discard(self._resolve_dim(rd))
            else:
                inner_plates.clear()
            return PyMcExpr(
                expr.op,
                (self._materialize_unplated_slices(expr.args[0], inner_plates),),
                dims=expr.dims,
            )
        if expr.op in ("matmul", "dot"):
            lhs, rhs = expr.args
            ld, rd = self._dims_of(lhs), self._dims_of(rhs)
            l_plates = plate_dims - ({ld[-1]} if ld else set())
            r_plates = plate_dims - set(rd)
            return PyMcExpr(
                expr.op,
                (
                    self._materialize_unplated_slices(lhs, l_plates),
                    self._materialize_unplated_slices(rhs, r_plates),
                ),
                dims=expr.dims,
            )
        if expr.op == "scan":
            seq_d, t_v, c_v, init_e, body_e, coll = expr.args
            r_seq = self._resolve_dim(seq_d)
            new_init = self._materialize_unplated_slices(init_e, set())
            new_body = self._materialize_unplated_slices(body_e, {r_seq})
            return PyMcExpr("scan", (seq_d, t_v, c_v, new_init, new_body, coll), dims=expr.dims)
        if expr.op == "log_sum_exp_axes":
            inner_e, lse_axes = expr.args
            in_d = self._dims_of(inner_e)
            red_set = {int(a) for a in lse_axes}
            inner_plates = set(plate_dims) | {in_d[a] for a in red_set if a < len(in_d)}
            return PyMcExpr(
                "log_sum_exp_axes",
                (self._materialize_unplated_slices(inner_e, inner_plates), lse_axes),
                dims=expr.dims,
            )
        if expr.op == "concat":
            dim, sizes, *parts = expr.args
            return PyMcExpr(
                "concat",
                (dim, sizes, *(self._materialize_unplated_slices(p, plate_dims) for p in parts)),
                dims=expr.dims,
            )
        if expr.op == "stack":
            axis, *parts = expr.args
            return PyMcExpr(
                "stack",
                (axis, *(self._materialize_unplated_slices(p, plate_dims) for p in parts)),
                dims=expr.dims,
            )
        if expr.op == "axis_map":
            inner_e, positions, out_rank = expr.args
            return PyMcExpr(
                "axis_map",
                (self._materialize_unplated_slices(inner_e, plate_dims), positions, out_rank),
                dims=expr.dims,
            )
        return PyMcExpr(
            expr.op,
            tuple(self._materialize_unplated_slices(a, plate_dims) for a in expr.args),
            name=expr.name,
            dims=expr.dims,
        )

    def _collect_seq_dims_for_expr(self, expr: Any, plate_dims: set[str]) -> None:
        """Mark all base/plate dims requiring `seq` and pre-register repeat companion dims."""
        if not isinstance(expr, PyMcExpr):
            return
        if expr.op == "scan":
            seq_d, t_v, c_v, init_e, body_e, coll = expr.args
            r_seq = self._resolve_dim(seq_d)
            out_dims = self._dims_of(expr)
            carry_dims = out_dims[1:] if coll else out_dims
            eff_plates = set() if not self._has_free_scan_vars(expr) else set(plate_dims)
            loop_seq = self._get_loop_dim_for(r_seq, eff_plates)
            self.seq_dims.add(loop_seq)
            outer_for_init = eff_plates - set(out_dims)
            self._precollect_vectorized(init_e, carry_dims, outer_for_init)
            self._precollect_vectorized(body_e, carry_dims, outer_for_init | {loop_seq})
            return
        if expr.op == "log_sum_exp_axes":
            inner_e, lse_axes = expr.args
            in_dims = self._dims_of(inner_e)
            red_ax_set = {int(a) for a in lse_axes}
            red_dims = tuple(in_dims[a] for a in sorted(red_ax_set))
            direct_ok = (
                len(set(in_dims)) == len(in_dims)
                and all(d not in plate_dims for d in red_dims)
                and not self._contains_op(
                    inner_e,
                    {
                        "axis_map",
                        "concat",
                        "row_matmul",
                        "slice_axis",
                        "stack",
                        "log_sum_exp_axes",
                    },
                    stop_at_scan=True,
                )
                and not self._has_trailing_partial_index(inner_e)
            )
            if direct_ok:
                self._collect_seq_dims_for_expr(inner_e, plate_dims - set(red_dims))
            else:
                active = set(plate_dims)
                for ax in sorted(red_ax_set):
                    loop_d = self._get_loop_dim_for(in_dims[ax], active)
                    active.add(loop_d)
                self._collect_seq_dims_for_expr(inner_e, active)
            return
        if expr.op == "slice_axis":
            cur_s: Any = expr
            layers: list[tuple[int, str | None, int]] = []
            while _is_op(cur_s, "slice_axis"):
                inner_base, pos, st, _ = cur_s.args
                s_dim = self._resolve_dim(cur_s.dims[0]) if cur_s.dims else None
                layers.append((int(pos), s_dim, int(st)))
                cur_s = inner_base
            base_dims = self._dims_of(cur_s)
            for pos_i, s_dim, st_i in layers:
                if pos_i < len(base_dims):
                    b_dim = base_dims[pos_i]
                    if s_dim is None or not (st_i == 0 and s_dim == b_dim):
                        self.seq_dims.add(b_dim)
                        if s_dim is not None and s_dim in plate_dims:
                            self.seq_dims.add(s_dim)
            self._collect_seq_dims_for_expr(cur_s, plate_dims)
            return
        if expr.op == "concat":
            dim, part_sizes, *parts = expr.args
            cat_dim = self._resolve_dim(expr.dims[0])
            if cat_dim in plate_dims:
                self.seq_dims.add(cat_dim)
            for sz, p in zip(part_sizes, parts):
                pd = self._dims_of(p)
                if sz > 1 and pd:
                    self.seq_dims.add(pd[0])
                elif sz == 1 and pd and len(pd) == len(self._dims_of(expr)):
                    self.seq_dims.add(pd[0])
                self._collect_seq_dims_for_expr(p, plate_dims)
            return
        if expr.op == "index":
            base, *elems = expr.args
            base_dims = self._dims_of(base)
            for pos, e in enumerate(elems):
                if e != _FULL_SLICE and _is_scalar(e) and pos < len(base_dims):
                    self.seq_dims.add(base_dims[pos])
            self._collect_seq_dims_for_expr(base, plate_dims)
            for e in elems:
                self._collect_seq_dims_for_expr(e, plate_dims)
            return
        for a in expr.args:
            self._collect_seq_dims_for_expr(a, plate_dims)

    def _precollect_vectorized(
        self, expr: Any, target_dims: tuple[str, ...], active_plates: set[str]
    ) -> None:
        t_dims = self._resolve_dims(target_dims)
        if t_dims and self._needs_scan_all_materialization(expr, t_dims):
            active = set(active_plates)
            for d in t_dims:
                loop_d = self._get_loop_dim_for(d, active)
                active.add(loop_d)
            self._collect_seq_dims_for_expr(expr, active)
        else:
            self._collect_seq_dims_for_expr(expr, active_plates)

    def _prepare_pre_emission(self) -> None:
        """Materialize unplated slices and pre-collect `seq` / companion dims before declarations."""
        for name in list(self.det_exprs):
            e = self._materialize_unplated_slices(self.det_exprs[name], set())
            self._collect_seq_dims_for_expr(e, set())
            self.det_exprs[name] = e
        for site in self.sites.values():
            batch, _ = self._split_dims(site)
            p_set = set(batch)
            for k in list(site.params):
                if k == "sd_dist":
                    continue
                e = self._materialize_unplated_slices(site.params[k], p_set)
                self._collect_seq_dims_for_expr(e, p_set)
                site.params[k] = e
            if site.trunc is not None:
                new_trunc = []
                for b in site.trunc:
                    if b is None:
                        new_trunc.append(None)
                    else:
                        be = self._materialize_unplated_slices(b, p_set)
                        self._collect_seq_dims_for_expr(be, p_set)
                        new_trunc.append(be)
                site.trunc = tuple(new_trunc)
            if site.weight is not None:
                we = self._materialize_unplated_slices(site.weight, p_set)
                self._collect_seq_dims_for_expr(we, p_set)
                site.weight = we
        new_pots: list[tuple[str, Any, tuple[str, ...] | None]] = []
        for pot_name, pot_expr, pot_deps in self.pot_exprs:
            body, unwrapped = self._unwrap_plated_sum(pot_expr)
            p_dims = set(self._dims_of(body)) - self._stack_dims if unwrapped or self._dims_of(body) else set()
            if unwrapped:
                mat_body = self._materialize_unplated_slices(body, p_dims)
                self._collect_seq_dims_for_expr(mat_body, p_dims)
                pe: Any = PyMcExpr("sum", (mat_body,), dims=())
            else:
                pe = self._materialize_unplated_slices(pot_expr, p_dims)
                self._collect_seq_dims_for_expr(pe, p_dims)
            new_pots.append((pot_name, pe, pot_deps))
        self.pot_exprs = new_pots

    @staticmethod
    def _has_free_scan_vars(expr: Any, bound: frozenset[str] = frozenset()) -> bool:
        """True iff `expr` references a `scan_idx` or `scan_carry` not bound inside `expr`."""
        if not isinstance(expr, PyMcExpr):
            return False
        if expr.op in ("scan_carry", "scan_idx"):
            return str(expr.name) not in bound
        if expr.op == "scan":
            _, t_v, c_v, init_e, body_e, _ = expr.args
            if _PyMcTranslator._has_free_scan_vars(init_e, bound):
                return True
            inner_bound = bound | {str(t_v)} | ({str(c_v)} if str(c_v) != "_" else set())
            return _PyMcTranslator._has_free_scan_vars(body_e, inner_bound)
        return any(_PyMcTranslator._has_free_scan_vars(a, bound) for a in expr.args)

    def _is_top_level_bindable(self, expr: Any) -> bool:
        """True iff `expr` can be cleanly bound via top-level `tmp = <expr>` in `.num`."""
        if not isinstance(expr, PyMcExpr):
            return False
        if expr.op in ("ref", "zeros", "ones"):
            return False
        if self._has_free_scan_vars(expr):
            return False
        if self._contains_op(
            expr,
            {
                "slice_axis",
                "concat",
                "stack",
                "row_matmul",
                "axis_map",
                "log_sum_exp_axes",
            },
            stop_at_scan=True,
        ):
            return False
        if self._has_trailing_partial_index(expr):
            return False
        dims = self._dims_of(expr)
        if any(d in self._stack_dims or d in self._concat_dims or d not in self.coords for d in dims):
            return False
        return True

    def _hoist_and_emit_shared(self, expr: Any) -> Any:
        """Hoist non-ref bases of `index`/`concat` and shared non-trivial subexpressions."""
        hoisted_map = self._hoisted_map
        counts: dict[Any, int] = {}
        force_hoist: set[Any] = set()
        order: list[tuple[Any, PyMcExpr]] = []

        def _visit(node: Any) -> None:
            if not isinstance(node, PyMcExpr):
                return
            key = _pymc_cse_key(node)
            if key in hoisted_map:
                return
            if key in counts:
                counts[key] += 1
                return
            if node.op == "scan":
                _visit(node.args[3])
                _visit(node.args[4])
            elif node.op == "index":
                base, *elems = node.args
                if isinstance(base, PyMcExpr) and base.op != "ref" and self._is_top_level_bindable(base):
                    force_hoist.add(_pymc_cse_key(base))
                _visit(base)
                for e in elems:
                    _visit(e)
            elif node.op == "slice_axis":
                base = node.args[0]
                if isinstance(base, PyMcExpr) and base.op != "ref" and self._is_top_level_bindable(base):
                    force_hoist.add(_pymc_cse_key(base))
                _visit(base)
            elif node.op == "concat":
                _, part_sizes, *parts = node.args
                node_rank = len(self._dims_of(node))
                for sz, p in zip(part_sizes, parts):
                    if (
                        isinstance(p, PyMcExpr)
                        and p.op != "ref"
                        and (sz > 1 or len(self._dims_of(p)) == node_rank)
                        and self._is_top_level_bindable(p)
                    ):
                        force_hoist.add(_pymc_cse_key(p))
                    _visit(p)
            else:
                for a in node.args:
                    _visit(a)
            counts[key] = 1
            order.append((key, node))

        _visit(expr)

        def _rewrite(node: Any) -> Any:
            if not isinstance(node, PyMcExpr):
                return node
            key = _pymc_cse_key(node)
            if key in hoisted_map:
                return hoisted_map[key]
            if node.op == "scan":
                seq_d, t_v, c_v, init_e, body_e, coll = node.args
                return PyMcExpr(
                    "scan", (seq_d, t_v, c_v, _rewrite(init_e), _rewrite(body_e), coll), dims=node.dims
                )
            if node.op == "log_sum_exp_axes":
                inner_e, axes = node.args
                return PyMcExpr("log_sum_exp_axes", (_rewrite(inner_e), axes), dims=node.dims)
            if node.op == "concat":
                dim, sizes, *parts = node.args
                return PyMcExpr("concat", (dim, sizes, *(_rewrite(p) for p in parts)), dims=node.dims)
            if node.op == "stack":
                axis, *parts = node.args
                return PyMcExpr("stack", (axis, *(_rewrite(p) for p in parts)), dims=node.dims)
            if node.op == "axis_map":
                inner_e, positions, out_rank = node.args
                return PyMcExpr("axis_map", (_rewrite(inner_e), positions, out_rank), dims=node.dims)
            return PyMcExpr(
                node.op,
                tuple(_rewrite(a) for a in node.args),
                name=node.name,
                dims=node.dims,
            )

        for key, node in order:
            if key in hoisted_map:
                continue
            should_hoist = key in force_hoist or (
                counts.get(key, 0) >= 2
                and node.op not in ("neg",)
                and self._is_top_level_bindable(node)
            )
            if not should_hoist:
                continue
            rewritten = _rewrite(node)
            self._hoist_counter += 1
            raw = f"h_{self._hoist_counter}"
            while raw in self.dims or raw in self.used_num_names or raw in self.coords:
                self._hoist_counter += 1
                raw = f"h_{self._hoist_counter}"
            tmp_name = self._num_ident(raw)
            self.dims[tmp_name] = self._dims_of(rewritten)
            self.det_exprs[tmp_name] = rewritten
            self.out.bind(tmp_name, self._render(rewritten, ()))
            hoisted_map[key] = PyMcExpr("ref", name=tmp_name)

        return _rewrite(expr)

    def _hoist_site_exprs(self, site: _Site) -> None:
        """Hoist subexpressions of a site's params/trunc/weight while preserving `_LINKS` upgrades."""
        link_info = _LINKS.get(site.family.num)
        link_param = site.family.params[link_info[1]] if link_info is not None else None
        for k, val in list(site.params.items()):
            if k == "sd_dist":
                continue
            if (
                link_info is not None
                and k == link_param
                and _is_op(val, link_info[0])
                and len(val.args) == 1
            ):
                site.params[k] = PyMcExpr(
                    val.op,
                    (self._hoist_and_emit_shared(val.args[0]),),
                    name=val.name,
                    dims=val.dims,
                )
            else:
                site.params[k] = self._hoist_and_emit_shared(val)
        if site.trunc is not None:
            site.trunc = tuple(
                None if b is None else self._hoist_and_emit_shared(b) for b in site.trunc
            )
        if site.weight is not None:
            site.weight = self._hoist_and_emit_shared(site.weight)

    def _substitute_dim_index(self, node: Any, target_dim: str, idx: int) -> Any:
        """Specialize `node` along `target_dim` to static literal index `idx`."""
        if not isinstance(node, PyMcExpr):
            return node
        if node.op == "stack" and node.dims and node.dims[0] == target_dim:
            return node.args[1 + idx]
        dims = self._dims_of(node)
        if target_dim not in dims:
            return node
        if node.op in ("ref", "slice_axis", "index", "row_matmul"):
            self.seq_dims.add(target_dim)
            pos = dims.index(target_dim)
            elems: list[Any] = [_FULL_SLICE] * len(dims)
            elems[pos] = idx
            return self._index(node, elems)
        if node.op in ("zeros", "ones"):
            rest = tuple(d for d in node.dims if d != target_dim)
            return PyMcExpr(node.op, dims=rest) if rest else int(node.op == "ones")
        if node.op == "stack":
            axis = int(node.args[0])
            new_items = [self._substitute_dim_index(a, target_dim, idx) for a in node.args[1:]]
            return PyMcExpr("stack", (axis, *new_items), dims=node.dims)
        new_args = tuple(self._substitute_dim_index(a, target_dim, idx) for a in node.args)
        return PyMcExpr(node.op, new_args, name=node.name, dims=node.dims)

    def _hoist_repeated_matmuls(self, expr: Any) -> Any:
        """Bind any `matmul` subexpression occurring >= 2 times in `expr` to a `.num` local."""
        counts: dict[str, int] = {}
        nodes: dict[str, PyMcExpr] = {}

        def _count(node: Any) -> None:
            if not isinstance(node, PyMcExpr):
                return
            if node.op == "matmul":
                key = repr(node)
                counts[key] = counts.get(key, 0) + 1
                nodes[key] = node
                return
            for a in node.args:
                _count(a)

        _count(expr)
        repl: dict[str, PyMcExpr] = {}
        for key, cnt in counts.items():
            if cnt < 2:
                continue
            mat_node = nodes[key]
            self._lifted_const_counter += 1
            raw = f"lin_{self._lifted_const_counter}"
            while raw in self.dims or raw in self.used_num_names:
                self._lifted_const_counter += 1
                raw = f"lin_{self._lifted_const_counter}"
            name = self._num_ident(raw)
            self.dims[name] = self._dims_of(mat_node)
            self.det_exprs[name] = mat_node
            self.out.bind(name, self._render(mat_node, ()))
            repl[key] = PyMcExpr("ref", name=name)
        if not repl:
            return expr

        def _rewrite(node: Any) -> Any:
            if not isinstance(node, PyMcExpr):
                return node
            if node.op == "matmul":
                r = repl.get(repr(node))
                if r is not None:
                    return r
            return PyMcExpr(
                node.op,
                tuple(_rewrite(a) for a in node.args),
                name=node.name,
                dims=node.dims,
            )

        return _rewrite(expr)

    def _unwrap_plated_sum(self, node: Any) -> tuple[Any, bool]:
        """Unwrap a total `sum` (optionally wrapped in scalar `neg`/`mul`/`div`) that needs plating."""
        if _is_op(node, "sum") and not node.dims:
            inner = node.args[0]
            if (
                self._contains_op(
                    inner,
                    {
                        "slice_axis",
                        "concat",
                        "stack",
                        "axis_map",
                        "log_sum_exp_axes",
                        "erfcx",
                        "select",
                    },
                    stop_at_scan=True,
                )
                or self._has_trailing_partial_index(inner)
            ):
                return inner, True
            return node, False
        if _is_op(node, "neg"):
            inner, ok = self._unwrap_plated_sum(node.args[0])
            if ok:
                return _call("neg", inner), True
        if _is_op(node, "mul"):
            lhs, rhs = node.args
            if not self._dims_of(lhs):
                inner, ok = self._unwrap_plated_sum(rhs)
                if ok:
                    return _call("mul", lhs, inner), True
            if not self._dims_of(rhs):
                inner, ok = self._unwrap_plated_sum(lhs)
                if ok:
                    return _call("mul", inner, rhs), True
        if _is_op(node, "div"):
            lhs, rhs = node.args
            if not self._dims_of(rhs):
                inner, ok = self._unwrap_plated_sum(lhs)
                if ok:
                    return _call("div", inner, rhs), True
        return node, False

    def _emit_potential(
        self,
        pot_name: str,
        expr: Any,
        *,
        explicit_deps: tuple[str, ...] | None = None,
    ) -> None:
        """Emit a PyMC `pm.Potential` as `.num` `potential(<scope>) += <expr>`."""
        scope = self._free_param_scope(pot_name, expr, explicit_deps=explicit_deps)
        expr = self._hoist_and_emit_shared(expr)
        expr = self._hoist_repeated_matmuls(expr)
        body, unwrapped_sum = self._unwrap_plated_sum(expr)
        body_dims = self._dims_of(body)
        if not body_dims and not unwrapped_sum:
            self.out.potential(scope, self._render(body, ()))
            return
        # Unroll any static `stack` dims into explicit sums, and plate over remaining dims.
        stack_dims = [d for d in body_dims if d in self._stack_dims]
        plate_dims = tuple(d for d in body_dims if d not in self._stack_dims)
        terms: list[Any] = [body]
        for sdim in stack_dims:
            size = self._coord_size(sdim)
            if size is None:
                raise NotImplementedError(f"cannot unroll stack dim {sdim!r} without known size")
            next_terms: list[Any] = []
            for term in terms:
                for k in range(size):
                    next_terms.append(self._substitute_dim_index(term, sdim, k))
            terms = next_terms
        summed = terms[0]
        for term in terms[1:]:
            summed = _call("add", summed, term)
        plates = self._plates_for(plate_dims)
        with ExitStack() as stack:
            for var, dim in plates:
                stack.enter_context(self.out.plate(var, self._num_ident(dim)))
            self.out.potential(scope, self._render(summed, plates))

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
            if rank >= 2 and (set(batch) & set(event)):
                raise NotImplementedError(f"{site.name!r} repeats a dim: {site.dims}")
            return batch, event
        for param in site.params.values():
            dims = self._dims_of(param)
            if dims:
                return (), dims[-rank:]
        raise ValueError(f"{site.name!r} is a vector; give it `dims=`")

    def _support(
        self, site: _Site, event: tuple[str, ...], plates: _Plates = ()
    ) -> TypeSpec | None:
        if site.support is not None:
            support = _SUPPORT_CONSTRUCTORS.get(site.support.lower())
            if support is None:
                raise ValueError(f"{site.name!r}: unknown support {site.support!r}")
            return support[event] if event else support
        if site.family.num == "dirichlet":
            return Simplex(event[0])
        if site.family.num == "pareto":
            m_v = site.params["m"]
            if self._dims_of(m_v):
                raise NotImplementedError(
                    f"{site.name!r}: `.num` `lower(...)` support requires a scalar lower bound `m`, "
                    f"got plated/array dims {self._dims_of(m_v)}"
                )
            lo = Lower(self._render(m_v, ()))
            return lo[event] if event else lo
        if site.family.num == "uniform":
            lo_v, hi_v = site.params["lower"], site.params["upper"]
            if self._constant(lo_v) == 0 and self._constant(hi_v) == 1:
                sup = Unit
            else:
                if self._dims_of(lo_v) or self._dims_of(hi_v):
                    raise NotImplementedError(
                        f"{site.name!r}: `.num` `interval(lower, upper)` support requires scalar "
                        f"bounds, got dims {self._dims_of(lo_v)} and {self._dims_of(hi_v)}"
                    )
                sup = Interval(self._render(lo_v, ()), self._render(hi_v, ()))
            return sup[event] if event else sup
        return Real[event] if event else site.family.support

    def _dist(self, site: _Site, plates: _Plates, event: tuple[str, ...]) -> Dist:
        num = site.family.num
        args = [site.params[p] for p in site.family.params]
        if num == "pareto":
            args = [site.params["m"], site.params["alpha"]]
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
                mat_plates = (
                    tuple(p for p in plates if self._resolve_dim(p[1]) not in event)
                    if dims and len(dims) == 2
                    else plates
                )
                rendered.append(self._render(matrix, mat_plates))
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
        if isinstance(node, Expr) or self._dims_of(node)[-1:] == (dim,):
            return self._render_along(node, -1, plates)
        rendered = self._render(node, plates)
        num_dim = self._num_ident(dim)
        if _is_scalar(node) and node in (0, 1):
            return (ones if node else zeros)(num_dim)
        return rendered * ones(num_dim)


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

"""Exact sound-or-raise NumPyro/JAX -> Numenomics `.num` importer.

See `LOWERING_NUMPYRO.md` for the full lowering specification and soundness contract:
`from_numpyro(model, *args, **kwargs)` either emits a `.num` program whose constrained
joint log-density matches live NumPyro `log_density` numerically, or raises
`UnsupportedNumPyroModelError` naming the exact unsupported construct.
"""

from __future__ import annotations

import inspect
import math
import re
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Iterator

if TYPE_CHECKING:
    import numpy as np

from .ppl import (
    Bool,
    CholCorr,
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
    Upper,
    diag,
    dot,
    literal,
    ones,
    select,
    zeros,
)


class UnsupportedNumPyroModelError(NotImplementedError):
    """Raised when a NumPyro model construct cannot be lowered to `.num` exactly."""


_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_NUM_KEYWORDS = frozenset(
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


def _sanitize_ident(raw: str, used: set[str], prefix: str = "v_") -> str:
    """Return a collision-free valid `.num` identifier for `raw`."""
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", raw)
    if not cleaned or cleaned[0].isdigit() or cleaned in _NUM_KEYWORDS:
        cleaned = f"{prefix}{cleaned}"
    if not _IDENT_RE.fullmatch(cleaned):
        cleaned = f"{prefix}ident"
    candidate = cleaned
    suffix = 1
    while candidate in used or candidate in _NUM_KEYWORDS:
        candidate = f"{cleaned}_{suffix}"
        suffix += 1
    used.add(candidate)
    return candidate


def _require_numpyro_jax() -> tuple[Any, Any, Any, Any, Any, Any]:
    try:
        import jax
        import jax.numpy as jnp
        import numpy as np
        import numpyro
        import numpyro.distributions as dist
        from numpyro import handlers
    except ImportError as exc:
        raise ImportError(
            "from_numpyro() requires `numpy`, `jax`, and `numpyro`; install them with "
            "`pip install numpy jax numpyro`"
        ) from exc
    return np, jax, jnp, numpyro, dist, handlers


def _is_array_like(val: Any) -> bool:
    import numpy as np

    return isinstance(val, np.ndarray) or hasattr(val, "__jax_array__") or (
        hasattr(val, "shape") and hasattr(val, "dtype") and hasattr(val, "ndim")
    )


def _to_numpy(val: Any) -> np.ndarray:
    import numpy as np

    return np.asarray(val)


def _to_json_data(arr: np.ndarray, *, is_int: bool = False) -> Any:
    import numpy as np

    if is_int:
        if arr.dtype.kind == "f":
            if not np.all(np.isfinite(arr)) or not np.all(arr == np.floor(arr)):
                raise UnsupportedNumPyroModelError(
                    "integer/discrete data contains non-integer or non-finite float values "
                    "(silent truncation is not allowed)"
                )
        elif arr.dtype.kind not in ("i", "u", "b"):
            raise UnsupportedNumPyroModelError(
                f"integer/discrete data has unsupported dtype {arr.dtype}"
            )
    if arr.ndim == 0:
        return int(arr.item()) if is_int else float(arr.item())
    if is_int:
        return arr.astype(np.int64).tolist()
    return arr.astype(np.float64).tolist()


def _is_scalar(val: Any) -> bool:
    import numpy as np

    return isinstance(val, (bool, int, float, np.bool_, np.integer, np.floating))


def _py_scalar(val: Any) -> bool | int | float:
    import numpy as np

    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    return float(val)


# ============================================================================
# Symbolic expression IR for normalized JAX Jaxpr -> `.num`
# ============================================================================


@dataclass(frozen=True)
class _SymExpr:
    op: str
    args: tuple[Any, ...] = ()
    name: str | None = None
    dims: tuple[str, ...] = ()


@dataclass
class _Node:
    expr: Any  # Python scalar or _SymExpr
    shape: tuple[int, ...]
    dims: tuple[str | None, ...]
    dtype: np.dtype[Any]
    const_val: np.ndarray | None = None  # concrete numpy array/scalar if constant
    is_jax_index_norm_of: _Node | None = None  # passive metadata for gather index wraparound
    index_norm_size: int | None = None
    gather_only_cast_error: str | None = None  # set if int64->int32 cast is valid ONLY for gather
    concat_parts: tuple[_Node, ...] | None = None  # remembers gather index concatenation
    slice_info: tuple[_Node, int, int] | None = None  # (base, axis, index) before squeeze


def _is_op(node: Any, op: str) -> bool:
    return isinstance(node, _SymExpr) and node.op == op


def _sym_refs(expr: Any) -> Iterator[str]:
    if isinstance(expr, _SymExpr):
        if expr.op == "ref" and expr.name is not None:
            yield expr.name
        for a in expr.args:
            yield from _sym_refs(a)


def _named_dims(dims: tuple[str | None, ...]) -> tuple[str, ...]:
    return tuple(d for d in dims if d is not None)


def _constant_scalar(arr: np.ndarray | None) -> bool | int | float | None:
    if arr is None:
        return None
    if arr.ndim == 0:
        return _py_scalar(arr.item())
    flat = arr.reshape(-1)
    if flat.size == 0:
        return None
    import numpy as np

    first = flat[0]
    if np.all(flat == first):
        return _py_scalar(first)
    return None


def _all_finite(arr: np.ndarray) -> bool:
    if arr.dtype.kind == "b" or arr.dtype.kind in ("i", "u"):
        return True
    import numpy as np

    return bool(np.all(np.isfinite(arr)))


# ============================================================================
# Distribution catalog & wrapper unwrapping
# ============================================================================


@dataclass(frozen=True)
class _DistSpec:
    num: str
    support: TypeSpec | None = None
    discrete: bool = False
    event_rank: int = 0


_NUM_DISTS: dict[str, _DistSpec] = {
    "normal": _DistSpec("normal"),
    "half_normal": _DistSpec("half_normal", Positive),
    "student_t": _DistSpec("student_t"),
    "exponential": _DistSpec("exponential", Positive),
    "gamma": _DistSpec("gamma", Positive),
    "inv_gamma": _DistSpec("inv_gamma", Positive),
    "beta": _DistSpec("beta", Unit),
    "uniform": _DistSpec("uniform"),
    "cauchy": _DistSpec("cauchy"),
    "half_cauchy": _DistSpec("half_cauchy", Positive),
    "log_normal": _DistSpec("log_normal", Positive),
    "laplace": _DistSpec("laplace"),
    "weibull": _DistSpec("weibull", Positive),
    "bernoulli": _DistSpec("bernoulli", discrete=True),
    "bernoulli_logit": _DistSpec("bernoulli_logit", discrete=True),
    "binomial": _DistSpec("binomial", discrete=True),
    "binomial_logit": _DistSpec("binomial_logit", discrete=True),
    "poisson": _DistSpec("poisson", discrete=True),
    "poisson_log": _DistSpec("poisson_log", discrete=True),
    "neg_binomial_2": _DistSpec("neg_binomial_2", discrete=True),
    "neg_binomial_2_log": _DistSpec("neg_binomial_2_log", discrete=True),
    "categorical": _DistSpec("categorical", discrete=True),
    "categorical_logit": _DistSpec("categorical_logit", discrete=True),
    "dirichlet": _DistSpec("dirichlet", event_rank=1),
    "mv_normal": _DistSpec("mv_normal", event_rank=1),
    "mv_normal_chol": _DistSpec("mv_normal_chol", event_rank=1),
    "mv_normal_prec": _DistSpec("mv_normal_prec", event_rank=1),
    "lkj_corr_chol": _DistSpec("lkj_corr_chol", event_rank=2),
}

_TRUNCATABLE_NUM_DISTS = frozenset({"normal", "student_t", "cauchy", "laplace"})

_OPEN_RANGE_PARAM: dict[str, tuple[int, float]] = {
    "poisson": (0, math.inf),
    "neg_binomial_2": (0, math.inf),
    "bernoulli": (0, 1.0),
    "binomial": (1, 1.0),
}

_LINK_UPGRADE: dict[str, tuple[str, int, str]] = {
    "poisson": ("exp", 0, "poisson_log"),
    "neg_binomial_2": ("exp", 0, "neg_binomial_2_log"),
    "bernoulli": ("sigmoid", 0, "bernoulli_logit"),
    "binomial": ("sigmoid", 1, "binomial_logit"),
    "categorical": ("softmax", 0, "categorical_logit"),
}


@dataclass
class _CapturedPlate:
    name: str
    dim: int
    size: int


@dataclass
class _CapturedSite:
    kind: str  # "latent" | "observed" | "deterministic" | "factor"
    raw_name: str
    plates: tuple[_CapturedPlate, ...]
    shape: tuple[int, ...]
    dtype: np.dtype[Any]
    dist_info: _CapturedDist | None = None
    out_indices: dict[str, int] = field(default_factory=dict)
    obs_concrete: np.ndarray | None = None
    obs_arg_name: str | None = None
    reinterpreted_batch_ndims: int = 0
    expanded_batch_shape: tuple[int, ...] | None = None


@dataclass
class _CapturedDist:
    num_family: str
    param_keys: tuple[str, ...]
    trunc_low_key: str | None = None
    trunc_high_key: str | None = None
    affine_loc_key: str | None = None
    affine_scale_key: str | None = None
    lkj_dim: int | None = None
    mv_mode: str | None = None  # "cov" | "chol" | "prec"
    nb_mode: str | None = None  # "mean" | "probs" | "logits"


def _extract_dist_info(
    site_name: str,
    fn: Any,
    dist_mod: Any,
    record_expr: Callable[[Any], int],
    *,
    is_observed: bool,
) -> tuple[_CapturedDist, dict[str, int], int, tuple[int, ...] | None]:
    """Unwrap NumPyro distribution wrappers and record every parameter expression."""
    reinterpreted = 0
    expanded_batch: tuple[int, ...] | None = None

    while True:
        if isinstance(fn, dist_mod.MaskedDistribution):
            raise UnsupportedNumPyroModelError(
                f"site {site_name!r}: MaskedDistribution / handlers.mask is not supported"
            )
        if isinstance(fn, dist_mod.ExpandedDistribution):
            if expanded_batch is None:
                expanded_batch = tuple(int(s) for s in fn.batch_shape)
            fn = fn.base_dist
            continue
        if isinstance(fn, dist_mod.Independent):
            reinterpreted += int(fn.reinterpreted_batch_ndims)
            fn = fn.base_dist
            continue
        break

    if isinstance(fn, dist_mod.FoldedDistribution):
        raise UnsupportedNumPyroModelError(
            f"site {site_name!r}: FoldedDistribution is not supported"
        )

    trunc_low_key: str | None = None
    trunc_high_key: str | None = None
    out_idx: dict[str, int] = {}

    if isinstance(
        fn,
        (
            dist_mod.LeftTruncatedDistribution,
            dist_mod.RightTruncatedDistribution,
            dist_mod.TwoSidedTruncatedDistribution,
        ),
    ):
        if hasattr(fn, "low") and fn.low is not None:
            trunc_low_key = "__trunc_low__"
            out_idx[trunc_low_key] = record_expr(fn.low)
        if hasattr(fn, "high") and fn.high is not None:
            trunc_high_key = "__trunc_high__"
            out_idx[trunc_high_key] = record_expr(fn.high)
        fn = fn.base_dist
        # Unwrap any inner ExpandedDistribution inside truncation.
        while isinstance(fn, dist_mod.ExpandedDistribution):
            fn = fn.base_dist

    # Exact TransformedDistribution handling (note: LogNormal and InverseGamma are subclasses!)
    affine_loc_key: str | None = None
    affine_scale_key: str | None = None
    if isinstance(fn, dist_mod.LogNormal):
        out_idx["loc"] = record_expr(fn.loc)
        out_idx["scale"] = record_expr(fn.scale)
        cd = _CapturedDist("log_normal", ("loc", "scale"), trunc_low_key, trunc_high_key)
        return cd, out_idx, reinterpreted, expanded_batch

    if isinstance(fn, dist_mod.InverseGamma):
        out_idx["concentration"] = record_expr(fn.concentration)
        out_idx["rate"] = record_expr(fn.rate)
        cd = _CapturedDist("inv_gamma", ("concentration", "rate"), trunc_low_key, trunc_high_key)
        return cd, out_idx, reinterpreted, expanded_batch

    if isinstance(fn, dist_mod.TransformedDistribution):
        if trunc_low_key is not None or trunc_high_key is not None:
            raise UnsupportedNumPyroModelError(
                f"site {site_name!r}: truncated TransformedDistribution is not supported"
            )
        transforms = list(fn.transforms)
        base = fn.base_dist
        while isinstance(base, dist_mod.ExpandedDistribution):
            base = base.base_dist
        if not transforms:
            fn = base
        elif len(transforms) == 1 and isinstance(transforms[0], dist_mod.transforms.ExpTransform):
            if isinstance(base, dist_mod.Normal):
                out_idx["loc"] = record_expr(base.loc)
                out_idx["scale"] = record_expr(base.scale)
                return (
                    _CapturedDist("log_normal", ("loc", "scale")),
                    out_idx,
                    reinterpreted,
                    expanded_batch,
                )
            raise UnsupportedNumPyroModelError(
                f"site {site_name!r}: TransformedDistribution({type(base).__name__}, ExpTransform) "
                "has no exact closed-form .num family"
            )
        elif len(transforms) == 1 and isinstance(
            transforms[0], dist_mod.transforms.PowerTransform
        ):
            exp_val = transforms[0].exponent
            if isinstance(base, dist_mod.Gamma) and _is_scalar(exp_val) and float(exp_val) == -1.0:
                out_idx["concentration"] = record_expr(base.concentration)
                out_idx["rate"] = record_expr(base.rate)
                return (
                    _CapturedDist("inv_gamma", ("concentration", "rate")),
                    out_idx,
                    reinterpreted,
                    expanded_batch,
                )
            raise UnsupportedNumPyroModelError(
                f"site {site_name!r}: TransformedDistribution({type(base).__name__}, PowerTransform) "
                "is not supported"
            )
        elif all(isinstance(t, dist_mod.transforms.AffineTransform) for t in transforms):
            # Fold composed AffineTransform chain: y = loc_k + scale_k * (... (loc_0 + scale_0 * x))
            cur_loc: Any = 0.0
            cur_scale: Any = 1.0
            for t in transforms:
                if getattr(t, "event_dim", 0) != 0:
                    raise UnsupportedNumPyroModelError(
                        f"site {site_name!r}: AffineTransform with event_dim={t.event_dim} is not supported"
                    )
                cur_loc = t.loc + t.scale * cur_loc
                cur_scale = t.scale * cur_scale
            affine_loc_key = "__affine_loc__"
            affine_scale_key = "__affine_scale__"
            out_idx[affine_loc_key] = record_expr(cur_loc)
            out_idx[affine_scale_key] = record_expr(cur_scale)
            fn = base
        else:
            tnames = [type(t).__name__ for t in transforms]
            raise UnsupportedNumPyroModelError(
                f"site {site_name!r}: TransformedDistribution with transforms {tnames} "
                "cannot be lowered exactly to .num"
            )

    # Match concrete distribution classes
    cls = type(fn)
    cls_name = cls.__name__

    if isinstance(fn, dist_mod.Normal):
        out_idx["loc"] = record_expr(fn.loc)
        out_idx["scale"] = record_expr(fn.scale)
        cd = _CapturedDist(
            "normal",
            ("loc", "scale"),
            trunc_low_key,
            trunc_high_key,
            affine_loc_key,
            affine_scale_key,
        )
    elif isinstance(fn, dist_mod.HalfNormal):
        out_idx["scale"] = record_expr(fn.scale)
        cd = _CapturedDist(
            "half_normal",
            ("scale",),
            trunc_low_key,
            trunc_high_key,
            affine_loc_key,
            affine_scale_key,
        )
    elif isinstance(fn, dist_mod.StudentT):
        out_idx["df"] = record_expr(fn.df)
        out_idx["loc"] = record_expr(fn.loc)
        out_idx["scale"] = record_expr(fn.scale)
        cd = _CapturedDist(
            "student_t",
            ("df", "loc", "scale"),
            trunc_low_key,
            trunc_high_key,
            affine_loc_key,
            affine_scale_key,
        )
    elif isinstance(fn, dist_mod.Exponential):
        out_idx["rate"] = record_expr(fn.rate)
        cd = _CapturedDist(
            "exponential",
            ("rate",),
            trunc_low_key,
            trunc_high_key,
            affine_loc_key,
            affine_scale_key,
        )
    elif isinstance(fn, dist_mod.Gamma):
        out_idx["concentration"] = record_expr(fn.concentration)
        out_idx["rate"] = record_expr(fn.rate)
        cd = _CapturedDist(
            "gamma",
            ("concentration", "rate"),
            trunc_low_key,
            trunc_high_key,
            affine_loc_key,
            affine_scale_key,
        )
    elif isinstance(fn, dist_mod.Beta):
        out_idx["concentration1"] = record_expr(fn.concentration1)
        out_idx["concentration0"] = record_expr(fn.concentration0)
        cd = _CapturedDist(
            "beta",
            ("concentration1", "concentration0"),
            trunc_low_key,
            trunc_high_key,
            affine_loc_key,
            affine_scale_key,
        )
    elif isinstance(fn, dist_mod.Uniform):
        out_idx["low"] = record_expr(fn.low)
        out_idx["high"] = record_expr(fn.high)
        cd = _CapturedDist(
            "uniform",
            ("low", "high"),
            trunc_low_key,
            trunc_high_key,
            affine_loc_key,
            affine_scale_key,
        )
    elif isinstance(fn, dist_mod.Cauchy):
        out_idx["loc"] = record_expr(fn.loc)
        out_idx["scale"] = record_expr(fn.scale)
        cd = _CapturedDist(
            "cauchy",
            ("loc", "scale"),
            trunc_low_key,
            trunc_high_key,
            affine_loc_key,
            affine_scale_key,
        )
    elif isinstance(fn, dist_mod.HalfCauchy):
        out_idx["scale"] = record_expr(fn.scale)
        cd = _CapturedDist(
            "half_cauchy",
            ("scale",),
            trunc_low_key,
            trunc_high_key,
            affine_loc_key,
            affine_scale_key,
        )
    elif isinstance(fn, dist_mod.Laplace):
        out_idx["loc"] = record_expr(fn.loc)
        out_idx["scale"] = record_expr(fn.scale)
        cd = _CapturedDist(
            "laplace",
            ("loc", "scale"),
            trunc_low_key,
            trunc_high_key,
            affine_loc_key,
            affine_scale_key,
        )
    elif isinstance(fn, dist_mod.Weibull):
        # NumPyro: Weibull(scale, concentration); .num: weibull(alpha=concentration, sigma=scale)
        out_idx["concentration"] = record_expr(fn.concentration)
        out_idx["scale"] = record_expr(fn.scale)
        cd = _CapturedDist(
            "weibull",
            ("concentration", "scale"),
            trunc_low_key,
            trunc_high_key,
            affine_loc_key,
            affine_scale_key,
        )
    elif isinstance(fn, dist_mod.BernoulliProbs):
        out_idx["probs"] = record_expr(fn.probs)
        cd = _CapturedDist("bernoulli", ("probs",), trunc_low_key, trunc_high_key)
    elif isinstance(fn, dist_mod.BernoulliLogits):
        out_idx["logits"] = record_expr(fn.logits)
        cd = _CapturedDist("bernoulli_logit", ("logits",), trunc_low_key, trunc_high_key)
    elif isinstance(fn, dist_mod.BinomialProbs):
        out_idx["total_count"] = record_expr(fn.total_count)
        out_idx["probs"] = record_expr(fn.probs)
        cd = _CapturedDist("binomial", ("total_count", "probs"), trunc_low_key, trunc_high_key)
    elif isinstance(fn, dist_mod.BinomialLogits):
        out_idx["total_count"] = record_expr(fn.total_count)
        out_idx["logits"] = record_expr(fn.logits)
        cd = _CapturedDist(
            "binomial_logit", ("total_count", "logits"), trunc_low_key, trunc_high_key
        )
    elif isinstance(fn, dist_mod.Poisson):
        out_idx["rate"] = record_expr(fn.rate)
        cd = _CapturedDist("poisson", ("rate",), trunc_low_key, trunc_high_key)
    elif isinstance(fn, dist_mod.NegativeBinomial2):
        # NegativeBinomial2 stores concentration and rate = concentration / mean
        out_idx["mean"] = record_expr(fn.mean)
        out_idx["concentration"] = record_expr(fn.concentration)
        cd = _CapturedDist(
            "neg_binomial_2", ("mean", "concentration"), trunc_low_key, trunc_high_key, nb_mode="mean"
        )
    elif isinstance(fn, dist_mod.NegativeBinomialProbs):
        out_idx["total_count"] = record_expr(fn.total_count)
        out_idx["probs"] = record_expr(fn.probs)
        cd = _CapturedDist(
            "neg_binomial_2",
            ("total_count", "probs"),
            trunc_low_key,
            trunc_high_key,
            nb_mode="probs",
        )
    elif isinstance(fn, dist_mod.NegativeBinomialLogits):
        out_idx["total_count"] = record_expr(fn.total_count)
        out_idx["logits"] = record_expr(fn.logits)
        cd = _CapturedDist(
            "neg_binomial_2_log",
            ("total_count", "logits"),
            trunc_low_key,
            trunc_high_key,
            nb_mode="logits",
        )
    elif isinstance(fn, dist_mod.CategoricalProbs):
        out_idx["probs"] = record_expr(fn.probs)
        cd = _CapturedDist("categorical", ("probs",), trunc_low_key, trunc_high_key)
    elif isinstance(fn, dist_mod.CategoricalLogits):
        out_idx["logits"] = record_expr(fn.logits)
        cd = _CapturedDist("categorical_logit", ("logits",), trunc_low_key, trunc_high_key)
    elif isinstance(fn, dist_mod.Dirichlet):
        out_idx["concentration"] = record_expr(fn.concentration)
        cd = _CapturedDist("dirichlet", ("concentration",), trunc_low_key, trunc_high_key)
    elif isinstance(fn, dist_mod.MultivariateNormal):
        out_idx["loc"] = record_expr(fn.loc)
        if "covariance_matrix" in fn.__dict__ and fn.__dict__["covariance_matrix"] is not None:
            out_idx["cov"] = record_expr(fn.__dict__["covariance_matrix"])
            cd = _CapturedDist("mv_normal", ("loc", "cov"), mv_mode="cov")
        elif "precision_matrix" in fn.__dict__ and fn.__dict__["precision_matrix"] is not None:
            out_idx["prec"] = record_expr(fn.__dict__["precision_matrix"])
            cd = _CapturedDist("mv_normal_prec", ("loc", "prec"), mv_mode="prec")
        elif "scale_tril" in fn.__dict__ and fn.__dict__["scale_tril"] is not None:
            out_idx["chol"] = record_expr(fn.__dict__["scale_tril"])
            cd = _CapturedDist("mv_normal_chol", ("loc", "chol"), mv_mode="chol")
        else:
            raise UnsupportedNumPyroModelError(
                f"site {site_name!r}: MultivariateNormal has no covariance, precision, or scale_tril"
            )
    elif isinstance(fn, dist_mod.LKJCholesky):
        out_idx["concentration"] = record_expr(fn.concentration)
        cd = _CapturedDist("lkj_corr_chol", ("concentration",), lkj_dim=int(fn.dimension))
    else:
        raise UnsupportedNumPyroModelError(
            f"site {site_name!r}: unsupported NumPyro distribution {cls_name!r}"
        )

    spec = _NUM_DISTS[cd.num_family]
    if spec.discrete and not is_observed:
        raise UnsupportedNumPyroModelError(
            f"site {site_name!r}: discrete latent distribution {cls_name!r} is not supported "
            "(only observed discrete likelihoods are supported)"
        )
    if (trunc_low_key is not None or trunc_high_key is not None) and (
        cd.num_family not in _TRUNCATABLE_NUM_DISTS
    ):
        raise UnsupportedNumPyroModelError(
            f"site {site_name!r}: truncation of {cls_name!r} is not supported in .num"
        )
    if affine_loc_key is not None and cd.num_family not in (
        "normal",
        "cauchy",
        "laplace",
        "student_t",
        "uniform",
        "exponential",
        "half_normal",
        "half_cauchy",
    ):
        raise UnsupportedNumPyroModelError(
            f"site {site_name!r}: AffineTransform on {cls_name!r} has no exact closed-form .num family"
        )

    return cd, out_idx, reinterpreted, expanded_batch


# ============================================================================
# Two-pass NumPyro Messenger + JAX Jaxpr Translator
# ============================================================================


class _NumPyroTranslator:
    def __init__(
        self,
        model_fn: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        *,
        name: str | None = None,
        module: str | None = None,
    ) -> None:
        self.np, self.jax, self.jnp, self.numpyro, self.dist, self.handlers = (
            _require_numpyro_jax()
        )
        self.model_fn = model_fn
        self.args = args
        self.kwargs = kwargs
        self.used_idents: set[str] = set()
        raw_model_name = name if name is not None else getattr(model_fn, "__name__", "numpyro_model")
        if not raw_model_name or raw_model_name == "<lambda>":
            raw_model_name = "numpyro_model"
        self.model_name = _sanitize_ident(str(raw_model_name), set(), prefix="m_")
        self.out = ModelBuilder(name=self.model_name, module=module)

        # Mappings & metadata
        self.name_map: dict[str, str] = {}
        self.param_names_map: dict[str, str] = {}
        self.dim_sizes: dict[str, int] = {}
        self.dim_name_map: dict[str, str] = {}  # raw plate name -> .num dim name
        self.plate_dim_names: set[str] = set()  # user-declared plate dims (never auto-merged)
        self.anon_dim_names: set[str] = set()  # auto-generated dims (unifiable when same size)
        self.dim_aliases: dict[str, str] = {}  # union-find parent for unified anon dims
        self.seq_dims: set[str] = set()
        self.data_types: dict[str, TypeSpec] = {}
        self.var_dims: dict[str, tuple[str, ...]] = {}
        self.index_of: dict[str, str] = {}
        self.extracted_data: dict[str, Any] = {}
        self.raw_data_arrays: dict[str, np.ndarray] = {}

        # Discovery / capture state
        self.data_arg_specs: list[tuple[str, str, np.ndarray]] = []  # (arg_name, num_name, arr)
        self.latent_specs: list[tuple[str, str, tuple[int, ...], np.dtype[Any]]] = []
        self.sites: list[_CapturedSite] = []
        self.site_by_num_name: dict[str, _CapturedSite] = {}
        self.latent_num_names: set[str] = set()
        self.det_nodes: dict[str, _Node] = {}
        self.const_counter = 0

    def _get_or_create_dim(self, raw_name: str, size: int) -> str:
        if size <= 0:
            raise UnsupportedNumPyroModelError(
                f"plate {raw_name!r} has non-positive size {size}"
            )
        if raw_name in self.dim_name_map:
            num_dim = self.dim_name_map[raw_name]
            if self.dim_sizes[num_dim] != size:
                raise UnsupportedNumPyroModelError(
                    f"plate {raw_name!r} used with conflicting sizes "
                    f"{self.dim_sizes[num_dim]} and {size}"
                )
            return num_dim
        num_dim = _sanitize_ident(raw_name, self.used_idents, prefix="D_")
        self.dim_name_map[raw_name] = num_dim
        self.name_map[raw_name] = num_dim
        self.dim_sizes[num_dim] = int(size)
        self.plate_dim_names.add(num_dim)
        return num_dim

    def _create_anon_dim(self, hint: str, size: int) -> str:
        if size <= 0:
            raise UnsupportedNumPyroModelError(f"dimension {hint!r} has non-positive size {size}")
        num_dim = _sanitize_ident(hint, self.used_idents, prefix="D_")
        self.dim_sizes[num_dim] = int(size)
        self.anon_dim_names.add(num_dim)
        return num_dim

    def _resolve_dim(self, dim: str | None) -> str | None:
        if dim is None:
            return None
        cur = dim
        while cur in self.dim_aliases:
            cur = self.dim_aliases[cur]
        return cur

    def _resolve_dims(self, dims: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(str(self._resolve_dim(d)) for d in dims)

    def _try_unify_dims(self, d1: str, d2: str) -> str | None:
        """Unify two dims if identical or if at least one is an auto-generated anon dim of equal size."""
        r1 = str(self._resolve_dim(d1))
        r2 = str(self._resolve_dim(d2))
        if r1 == r2:
            return r1
        if self.dim_sizes[r1] != self.dim_sizes[r2]:
            return None
        # Never merge two distinct user-declared plate dims!
        if r1 in self.plate_dim_names and r2 in self.plate_dim_names:
            return None
        if r1 in self.plate_dim_names:
            self.dim_aliases[r2] = r1
            return r1
        if r2 in self.plate_dim_names:
            self.dim_aliases[r1] = r2
            return r2
        # Both are anon dims of identical size -> merge r2 into r1
        self.dim_aliases[r2] = r1
        return r1

    def _bind_arguments(self) -> tuple[dict[str, Any], list[tuple[str, Any]]]:
        """Bind `*args, **kwargs` to parameter names using `inspect.signature`."""
        try:
            sig = inspect.signature(self.model_fn)
            bound = sig.bind(*self.args, **self.kwargs)
            bound.apply_defaults()
            return dict(bound.arguments), list(bound.arguments.items())
        except (TypeError, ValueError):
            items: list[tuple[str, Any]] = [
                (f"arg_{i}", v) for i, v in enumerate(self.args)
            ] + list(self.kwargs.items())
            return dict(items), items

    # ---------------------------------------------------- Pass 1: discovery

    def _pass1_discover(self) -> None:
        dist_mod = self.dist
        handlers = self.handlers
        numpyro = self.numpyro

        latent_seen: list[tuple[str, tuple[int, ...], np.dtype[Any]]] = []
        seen_site_names: set[str] = set()

        class _DiscoveryMessenger(numpyro.primitives.Messenger):
            def process_message(inner_self, msg: dict[str, Any]) -> None:
                mtype = msg.get("type")
                mname = str(msg.get("name", ""))
                if mtype == "param":
                    raise UnsupportedNumPyroModelError(
                        f"numpyro.param({mname!r}) is not supported "
                        "(SVI variational parameters cannot lower to .num)"
                    )
                if mtype == "prng_key":
                    raise UnsupportedNumPyroModelError(
                        f"numpyro.prng_key({mname!r}) is not supported in .num models"
                    )
                if mtype in ("control_flow", "mutate"):
                    raise UnsupportedNumPyroModelError(
                        f"NumPyro primitive {mtype!r} ({mname!r}) is not supported"
                    )
                if mtype == "plate":
                    p_args = msg.get("args", ())
                    p_kwargs = msg.get("kwargs", {})
                    subsample_size = p_kwargs.get("subsample_size")
                    if subsample_size is None and len(p_args) >= 2:
                        subsample_size = p_args[1]
                    if subsample_size is not None or p_kwargs.get("subsample") is not None:
                        raise UnsupportedNumPyroModelError(
                            f"subsampled plate {mname!r} (subsample_size={subsample_size!r}) "
                            "is not supported"
                        )
                    scale = msg.get("scale")
                    if scale is not None and float(scale) != 1.0:
                        raise UnsupportedNumPyroModelError(
                            f"scaled plate {mname!r} (scale={scale!r}) is not supported"
                        )
                    return

                if mtype == "sample":
                    if mname in seen_site_names:
                        raise UnsupportedNumPyroModelError(
                            f"duplicate sample site name {mname!r} is not supported"
                        )
                    seen_site_names.add(mname)
                    infer = msg.get("infer") or {}
                    if "enumerate" in infer:
                        raise UnsupportedNumPyroModelError(
                            f"site {mname!r}: discrete enumeration (infer={infer!r}) is not supported"
                        )
                    if msg.get("kwargs", {}).get("obs_mask") is not None:
                        raise UnsupportedNumPyroModelError(
                            f"site {mname!r}: obs_mask is not supported"
                        )
                    scale = msg.get("scale")
                    if scale is not None:
                        raise UnsupportedNumPyroModelError(
                            f"site {mname!r}: numpyro.handlers.scale is not supported"
                        )
                    mask = msg.get("mask")
                    if mask is not None and mask is not True:
                        raise UnsupportedNumPyroModelError(
                            f"site {mname!r}: numpyro.handlers.mask is not supported"
                        )
                    fn = msg.get("fn")
                    if isinstance(fn, dist_mod.ImproperUniform):
                        raise UnsupportedNumPyroModelError(
                            f"site {mname!r}: unsupported NumPyro distribution 'ImproperUniform'"
                        )
                    stack = msg.get("cond_indep_stack") or []
                    plate_names_in_stack = [f.name for f in stack]
                    if len(plate_names_in_stack) != len(set(plate_names_in_stack)):
                        raise UnsupportedNumPyroModelError(
                            f"site {mname!r}: nested plates over the same dim {plate_names_in_stack!r} "
                            "are not supported"
                        )
                    for frame in stack:
                        if frame.dim is None or int(frame.dim) >= 0:
                            raise UnsupportedNumPyroModelError(
                                f"site {mname!r}: plate {frame.name!r} must have negative dim, "
                                f"got {frame.dim!r}"
                            )
                        self._get_or_create_dim(str(frame.name), int(frame.size))
                    return

                if mtype == "deterministic":
                    if mname in seen_site_names:
                        raise UnsupportedNumPyroModelError(
                            f"duplicate site name {mname!r} is not supported"
                        )
                    seen_site_names.add(mname)
                    return

                if mtype is not None:
                    raise UnsupportedNumPyroModelError(
                        f"unsupported NumPyro effect message type {mtype!r} on {mname!r}"
                    )

            def postprocess_message(inner_self, msg: dict[str, Any]) -> None:
                if msg.get("type") == "sample":
                    fn = msg["fn"]
                    is_unit = isinstance(fn, dist_mod.Unit)
                    if not is_unit and not msg.get("is_observed", False):
                        val = _to_numpy(msg["value"])
                        latent_seen.append((str(msg["name"]), tuple(val.shape), val.dtype))

        with _DiscoveryMessenger():
            with handlers.seed(rng_seed=0):
                self.model_fn(*self.args, **self.kwargs)

        # Register array arguments from `*args, **kwargs`.
        _, bound_items = self._bind_arguments()
        for arg_name, val in bound_items:
            if _is_array_like(val):
                arr = _to_numpy(val)
                if not _all_finite(arr):
                    raise UnsupportedNumPyroModelError(
                        f"data argument {arg_name!r} contains non-finite values"
                    )
                num_name = _sanitize_ident(arg_name, self.used_idents, prefix="d_")
                self.name_map[arg_name] = num_name
                self.data_arg_specs.append((arg_name, num_name, arr))
                self.raw_data_arrays[num_name] = arr

        # Register latent variable names in execution order.
        for raw_name, shape, dtype in latent_seen:
            num_name = _sanitize_ident(raw_name, self.used_idents, prefix="p_")
            self.name_map[raw_name] = num_name
            self.param_names_map[raw_name] = num_name
            self.latent_num_names.add(num_name)
            self.latent_specs.append((raw_name, num_name, shape, dtype))

    # ---------------------------------------------------- Pass 2: Jaxpr capture

    def _pass2_capture_jaxpr(self) -> Any:
        np = self.np
        jax = self.jax
        jnp = self.jnp
        dist_mod = self.dist
        numpyro = self.numpyro

        # Map original Python object id of array arguments -> arg_name for obs alias detection.
        bound_map, _ = self._bind_arguments()
        arg_obj_id_to_name: dict[int, str] = {}
        for arg_name, _, _ in self.data_arg_specs:
            arg_obj_id_to_name[id(bound_map[arg_name])] = arg_name

        # Concrete arrays for obs= closed over outside args/kwargs
        obs_by_site_concrete: dict[str, np.ndarray] = {}
        obs_by_site_arg_name: dict[str, str | None] = {}

        # Record concrete observed values via quick seed trace (needed for obs= constants).
        class _ObsCollector(numpyro.primitives.Messenger):
            def process_message(inner_self, msg: dict[str, Any]) -> None:
                if msg.get("type") == "sample" and msg.get("is_observed", False):
                    if not isinstance(msg["fn"], dist_mod.Unit):
                        sname = str(msg["name"])
                        val = msg["value"]
                        obs_by_site_arg_name[sname] = arg_obj_id_to_name.get(id(val))
                        obs_by_site_concrete[sname] = _to_numpy(val)

        with _ObsCollector():
            with self.handlers.seed(rng_seed=0):
                self.model_fn(*self.args, **self.kwargs)

        captured_sites: list[_CapturedSite] = []
        recorded_outputs: list[Any] = []
        latent_name_to_idx = {raw: i for i, (raw, _, _, _) in enumerate(self.latent_specs)}
        data_arg_names = [a for a, _, _ in self.data_arg_specs]

        def record_expr(val: Any) -> int:
            idx = len(recorded_outputs)
            recorded_outputs.append(jnp.asarray(val))
            return idx

        def trace_fn(*flat_inputs: Any) -> tuple[Any, ...]:
            n_data = len(self.data_arg_specs)
            traced_data = {data_arg_names[i]: flat_inputs[i] for i in range(n_data)}
            traced_latents = {
                self.latent_specs[i][0]: flat_inputs[n_data + i]
                for i in range(len(self.latent_specs))
            }

            # Reconstruct call args/kwargs substituting traced data arrays.
            try:
                sig = inspect.signature(self.model_fn)
                bound = sig.bind(*self.args, **self.kwargs)
                bound.apply_defaults()
                for aname, tval in traced_data.items():
                    bound.arguments[aname] = tval
                call_args = bound.args
                call_kwargs = bound.kwargs
            except (TypeError, ValueError):
                call_args = tuple(
                    traced_data.get(f"arg_{i}", v) for i, v in enumerate(self.args)
                )
                call_kwargs = {
                    k: traced_data.get(k, v) for k, v in self.kwargs.items()
                }

            class _CaptureMessenger(numpyro.primitives.Messenger):
                def process_message(inner_self, msg: dict[str, Any]) -> None:
                    mtype = msg.get("type")
                    mname = str(msg.get("name", ""))
                    if mtype == "plate":
                        return
                    if mtype == "deterministic":
                        val = msg["value"]
                        idx = record_expr(val)
                        arr_aval = jnp.asarray(val)
                        stack = tuple(
                            _CapturedPlate(str(f.name), int(f.dim), int(f.size))
                            for f in (msg.get("cond_indep_stack") or [])
                        )
                        captured_sites.append(
                            _CapturedSite(
                                kind="deterministic",
                                raw_name=mname,
                                plates=stack,
                                shape=tuple(int(s) for s in arr_aval.shape),
                                dtype=np.dtype(arr_aval.dtype),
                                out_indices={"value": idx},
                            )
                        )
                        return

                    if mtype == "sample":
                        fn = msg["fn"]
                        stack = tuple(
                            _CapturedPlate(str(f.name), int(f.dim), int(f.size))
                            for f in (msg.get("cond_indep_stack") or [])
                        )
                        if isinstance(fn, dist_mod.Unit):
                            lf = fn.log_factor
                            idx = record_expr(lf)
                            arr_aval = jnp.asarray(lf)
                            captured_sites.append(
                                _CapturedSite(
                                    kind="factor",
                                    raw_name=mname,
                                    plates=stack,
                                    shape=tuple(int(s) for s in arr_aval.shape),
                                    dtype=np.dtype(arr_aval.dtype),
                                    out_indices={"log_factor": idx},
                                )
                            )
                            msg["value"] = jnp.zeros(fn.shape())
                            msg["stop"] = True
                            return

                        is_obs = bool(msg.get("is_observed", False))
                        cd, out_idx, reinterp, exp_batch = _extract_dist_info(
                            mname, fn, dist_mod, record_expr, is_observed=is_obs
                        )
                        if is_obs:
                            obs_val = msg["value"]
                            out_idx["__obs__"] = record_expr(obs_val)
                            obs_aval = jnp.asarray(obs_val)
                            obs_shape = tuple(int(s) for s in obs_aval.shape)
                            fn_shape = tuple(int(s) for s in fn.shape())
                            try:
                                bcast_shape = tuple(np.broadcast_shapes(obs_shape, fn_shape))
                            except ValueError as exc:
                                raise UnsupportedNumPyroModelError(
                                    f"observed site {mname!r}: obs shape {obs_shape} is "
                                    f"incompatible with distribution shape {fn_shape}"
                                ) from exc
                            if obs_shape != bcast_shape:
                                raise UnsupportedNumPyroModelError(
                                    f"observed site {mname!r}: obs shape {obs_shape} is "
                                    f"broadcast across distribution shape {fn_shape} "
                                    "(broadcasted observations alter likelihood multiplicity; "
                                    f"pass an explicit array of shape {bcast_shape})"
                                )
                            captured_sites.append(
                                _CapturedSite(
                                    kind="observed",
                                    raw_name=mname,
                                    plates=stack,
                                    shape=obs_shape,
                                    dtype=np.dtype(obs_aval.dtype),
                                    dist_info=cd,
                                    out_indices=out_idx,
                                    obs_concrete=obs_by_site_concrete.get(mname),
                                    obs_arg_name=obs_by_site_arg_name.get(mname),
                                    reinterpreted_batch_ndims=reinterp,
                                    expanded_batch_shape=exp_batch,
                                )
                            )
                            msg["stop"] = True
                        else:
                            if mname not in latent_name_to_idx:
                                raise UnsupportedNumPyroModelError(
                                    f"dynamic sample site {mname!r} appeared during tracing"
                                )
                            tval = traced_latents[mname]
                            tval_shape = tuple(int(s) for s in tval.shape)
                            fn_shape = tuple(int(s) for s in fn.shape())
                            if tval_shape != fn_shape:
                                raise UnsupportedNumPyroModelError(
                                    f"latent site {mname!r}: sampled shape {tval_shape} does "
                                    f"not match distribution shape {fn_shape}"
                                )
                            captured_sites.append(
                                _CapturedSite(
                                    kind="latent",
                                    raw_name=mname,
                                    plates=stack,
                                    shape=tval_shape,
                                    dtype=np.dtype(tval.dtype),
                                    dist_info=cd,
                                    out_indices=out_idx,
                                    reinterpreted_batch_ndims=reinterp,
                                    expanded_batch_shape=exp_batch,
                                )
                            )
                            msg["value"] = tval
                            msg["stop"] = True

            with _CaptureMessenger():
                self.model_fn(*call_args, **call_kwargs)
            return tuple(recorded_outputs)

        # Build abstract ShapeDtypeStructs matching exact Pass 1 shapes and dtypes.
        in_avals = [
            jax.ShapeDtypeStruct(arr.shape, arr.dtype) for _, _, arr in self.data_arg_specs
        ] + [
            jax.ShapeDtypeStruct(shape, dtype) for _, _, shape, dtype in self.latent_specs
        ]
        try:
            closed_jaxpr = jax.make_jaxpr(trace_fn)(*in_avals)
        except UnsupportedNumPyroModelError:
            raise
        except Exception as exc:
            ename = type(exc).__name__
            if "Tracer" in ename or "Concretization" in ename:
                raise UnsupportedNumPyroModelError(
                    f"data-dependent Python control flow on traced value is not supported: {exc}"
                ) from exc
            raise UnsupportedNumPyroModelError(
                f"failed to trace NumPyro model into a static JAX graph ({ename}): {exc}"
            ) from exc

        self.sites = captured_sites
        return closed_jaxpr

    # ---------------------------------------------------- Dimension assignment

    def _assign_site_and_data_dims(self) -> tuple[list[tuple[str | None, ...]], list[tuple[str | None, ...]]]:
        """Assign named dims to latent sites and data arguments before Jaxpr interpretation."""
        latent_dim_map: dict[str, tuple[str, ...]] = {}
        # Map (plate_dim_index -> num_dim) per site, and create event dims for Dirichlet/MvNormal/LKJ.
        event_dim_by_size: dict[int, list[str]] = {}

        def resolve_site_dims(site: _CapturedSite) -> tuple[str, ...]:
            cd = site.dist_info
            assert cd is not None
            spec = _NUM_DISTS[cd.num_family]
            event_rank = spec.event_rank
            rank = len(site.shape)
            if rank < event_rank:
                raise UnsupportedNumPyroModelError(
                    f"site {site.raw_name!r}: shape {site.shape} has fewer axes than "
                    f"distribution event_rank {event_rank}"
                )
            batch_rank = rank - event_rank

            # Map plate frames (which use negative indices into batch_shape) to batch axes.
            batch_dims: list[str | None] = [None] * batch_rank
            for p in site.plates:
                ax = batch_rank + p.dim
                if ax < 0 or ax >= batch_rank:
                    raise UnsupportedNumPyroModelError(
                        f"site {site.raw_name!r}: plate {p.name!r} (dim={p.dim}, size={p.size}) "
                        f"does not align with batch shape {site.shape[:batch_rank]}"
                    )
                if site.shape[ax] != p.size:
                    raise UnsupportedNumPyroModelError(
                        f"site {site.raw_name!r}: plate {p.name!r} has size {p.size} "
                        f"but site axis {ax} has size {site.shape[ax]}"
                    )
                num_dim = self._get_or_create_dim(p.name, p.size)
                if batch_dims[ax] is not None and batch_dims[ax] != num_dim:
                    raise UnsupportedNumPyroModelError(
                        f"site {site.raw_name!r}: conflicting plates on axis {ax}"
                    )
                batch_dims[ax] = num_dim

            # Check reinterpreted_batch_ndims (from dist.Independent / to_event)
            if site.reinterpreted_batch_ndims > 0:
                # Independent(d, k) is exact ONLY when the reinterpreted batch axes correspond
                # to independent draws over named dims (plates or newly created event-plate dims).
                for ax in range(batch_rank):
                    if batch_dims[ax] is None:
                        batch_dims[ax] = self._create_anon_dim(
                            f"{site.raw_name}_dim{ax}", site.shape[ax]
                        )

            # Any remaining unnamed batch axes: if expanded_batch_shape matches an existing plate or
            # create a dedicated dim when unambiguous.
            for ax in range(batch_rank):
                if batch_dims[ax] is None:
                    # Try matching a uniquely-sized existing dim? No — never guess across distinct dims!
                    # Create a fresh named dim for unplated batch axes (e.g. `dist.Normal(0, 1).expand([K])`).
                    batch_dims[ax] = self._create_anon_dim(
                        f"{site.raw_name}_dim{ax}", site.shape[ax]
                    )

            # Event dims (for Dirichlet, MvNormal, LKJCholesky)
            event_dims: list[str] = []
            if event_rank == 1:
                ev_size = site.shape[-1]
                # Reuse an existing event dim of the same size if LKJ/Dirichlet/MvNormal share it
                # (we check compatibility when translating MvNormal covariance/chol).
                existing = event_dim_by_size.get(ev_size, [])
                if existing:
                    ev_dim = existing[0]
                else:
                    ev_dim = self._create_anon_dim(f"{site.raw_name}_dim", ev_size)
                    event_dim_by_size.setdefault(ev_size, []).append(ev_dim)
                event_dims = [ev_dim]
            elif event_rank == 2:
                if site.shape[-1] != site.shape[-2]:
                    raise UnsupportedNumPyroModelError(
                        f"site {site.raw_name!r}: LKJCholesky requires square shape, got {site.shape}"
                    )
                ev_size = site.shape[-1]
                existing = event_dim_by_size.get(ev_size, [])
                if existing:
                    ev_dim = existing[0]
                else:
                    ev_dim = self._create_anon_dim(f"{site.raw_name}_dim", ev_size)
                    event_dim_by_size.setdefault(ev_size, []).append(ev_dim)
                event_dims = [ev_dim, ev_dim]

            final_dims = tuple(str(d) for d in batch_dims) + tuple(event_dims)
            if len(set(batch_dims)) != len(batch_dims):
                raise UnsupportedNumPyroModelError(
                    f"site {site.raw_name!r}: repeated plate dimension {final_dims}"
                )
            return final_dims

        # First pass over LKJCholesky sites so their dim is registered first for MvNormal sharing.
        for site in self.sites:
            if site.kind == "latent" and site.dist_info and site.dist_info.num_family == "lkj_corr_chol":
                num_name = self.name_map[site.raw_name]
                dims = resolve_site_dims(site)
                latent_dim_map[num_name] = dims
                self.var_dims[num_name] = dims

        for site in self.sites:
            if site.kind == "latent":
                num_name = self.name_map[site.raw_name]
                if num_name in latent_dim_map:
                    continue
                dims = resolve_site_dims(site)
                latent_dim_map[num_name] = dims
                self.var_dims[num_name] = dims
            elif site.kind == "observed":
                dims = resolve_site_dims(site)
                site_num_name = self._register_observed_data(site, dims)
                self.site_by_num_name[site_num_name] = site

        # Assign dims to non-observed data arguments.
        data_in_dims: list[tuple[str | None, ...]] = []
        for arg_name, num_name, arr in self.data_arg_specs:
            if num_name in self.var_dims:
                # Already assigned (e.g. used as obs=).
                data_in_dims.append(self.var_dims[num_name])
                continue
            dims = self._infer_data_arg_dims(arg_name, num_name, arr)
            self.var_dims[num_name] = dims
            if arr.dtype.kind == "b":
                self.data_types[num_name] = Bool
            elif arr.dtype.kind in ("i", "u"):
                self.data_types[num_name] = Int
            elif arr.dtype.kind == "f":
                self.data_types[num_name] = Real
            else:
                raise UnsupportedNumPyroModelError(
                    f"data argument {arg_name!r} has unsupported dtype {arr.dtype}"
                )
            data_in_dims.append(dims)

        latent_in_dims = [latent_dim_map[num_name] for _, num_name, _, _ in self.latent_specs]
        return data_in_dims, latent_in_dims

    def _validate_observed_concrete(self, site: _CapturedSite, spec: _DistSpec) -> None:
        arr = site.obs_concrete
        if arr is None:
            return
        np = self.np
        if not _all_finite(arr):
            raise UnsupportedNumPyroModelError(
                f"observed site {site.raw_name!r} contains non-finite values"
            )
        if spec.discrete:
            if arr.dtype.kind == "b":
                if site.dist_info and site.dist_info.num_family not in (
                    "bernoulli",
                    "bernoulli_logit",
                ):
                    raise UnsupportedNumPyroModelError(
                        f"observed site {site.raw_name!r}: boolean observations are not "
                        f"supported for {site.dist_info.num_family!r}"
                    )
            elif arr.dtype.kind == "f":
                if not np.all(arr == np.floor(arr)):
                    raise UnsupportedNumPyroModelError(
                        f"observed site {site.raw_name!r}: discrete distribution "
                        f"{site.dist_info.num_family if site.dist_info else ''!r} requires "
                        "integer observations, got non-integer float value(s)"
                    )
            elif arr.dtype.kind not in ("i", "u"):
                raise UnsupportedNumPyroModelError(
                    f"observed site {site.raw_name!r}: unsupported discrete obs dtype {arr.dtype}"
                )

    def _register_observed_data(self, site: _CapturedSite, dims: tuple[str, ...]) -> str:
        assert site.dist_info is not None
        spec = _NUM_DISTS[site.dist_info.num_family]
        self._validate_observed_concrete(site, spec)
        if site.obs_arg_name is not None:
            data_num_name = self.name_map[site.obs_arg_name]
            if data_num_name in self.var_dims and self.var_dims[data_num_name] != dims:
                raise UnsupportedNumPyroModelError(
                    f"observed site {site.raw_name!r}: data argument {site.obs_arg_name!r} "
                    f"used with incompatible dims {self.var_dims[data_num_name]} vs {dims}"
                )
            self.var_dims[data_num_name] = dims
            self.data_types[data_num_name] = Int if spec.discrete else Real
            if site.obs_concrete is not None:
                self.raw_data_arrays[data_num_name] = site.obs_concrete
            self.name_map[site.raw_name] = data_num_name
            return data_num_name

        # Closed-over observed array (not passed as a named model argument)
        data_num_name = _sanitize_ident(site.raw_name, self.used_idents, prefix="y_")
        self.name_map[site.raw_name] = data_num_name
        self.var_dims[data_num_name] = dims
        self.data_types[data_num_name] = Int if spec.discrete else Real
        if site.obs_concrete is not None:
            self.raw_data_arrays[data_num_name] = site.obs_concrete
        return data_num_name

    def _infer_data_arg_dims(self, arg_name: str, num_name: str, arr: np.ndarray) -> tuple[str, ...]:
        if arr.ndim == 0:
            return ()
        dims: list[str] = []
        # Match against uniquely-sized declared plate dims, otherwise create a fresh named dim.
        for ax, sz in enumerate(arr.shape):
            matching_plates = [d for d, s in self.dim_sizes.items() if s == sz]
            if len(matching_plates) == 1:
                dims.append(matching_plates[0])
            else:
                dims.append(self._create_anon_dim(f"{num_name}_dim{ax}", int(sz)))
        return tuple(dims)

    # ---------------------------------------------------- Jaxpr interpreter

    def _interpret_jaxpr(
        self,
        closed_jaxpr: Any,
        data_in_dims: list[tuple[str | None, ...]],
        latent_in_dims: list[tuple[str | None, ...]],
    ) -> list[_Node]:
        env: dict[Any, _Node] = {}
        jaxpr = closed_jaxpr.jaxpr

        # Populate constvars
        for cvar, cval in zip(jaxpr.constvars, closed_jaxpr.consts):
            arr = _to_numpy(cval)
            env[cvar] = self._const_node(arr)

        # Populate invars: [data_args..., latents...]
        n_data = len(self.data_arg_specs)
        for i, (_, num_name, arr) in enumerate(self.data_arg_specs):
            ivar = jaxpr.invars[i]
            env[ivar] = _Node(
                expr=_SymExpr("ref", name=num_name),
                shape=tuple(int(s) for s in arr.shape),
                dims=data_in_dims[i],
                dtype=arr.dtype,
                const_val=None,
            )

        for i, (_, num_name, shape, dtype) in enumerate(self.latent_specs):
            ivar = jaxpr.invars[n_data + i]
            env[ivar] = _Node(
                expr=_SymExpr("ref", name=num_name),
                shape=shape,
                dims=latent_in_dims[i],
                dtype=dtype,
                const_val=None,
            )

        self._eval_eqns(jaxpr.eqns, env, live_only_jaxpr=jaxpr)
        return [self._lookup_atom(atom, env) for atom in jaxpr.outvars]

    def _const_node(self, arr: np.ndarray) -> _Node:
        scalar = _constant_scalar(arr)
        shape = tuple(int(s) for s in arr.shape)
        if scalar is not None:
            return _Node(
                expr=scalar,
                shape=shape,
                dims=(None,) * len(shape),
                dtype=arr.dtype,
                const_val=arr,
            )
        # Non-uniform constant array -> keep concrete array in const_val (lifted lazily if used).
        return _Node(
            expr=_SymExpr("const_array"),
            shape=shape,
            dims=(None,) * len(shape),
            dtype=arr.dtype,
            const_val=arr,
        )

    def _lookup_atom(self, atom: Any, env: dict[Any, _Node]) -> _Node:
        if hasattr(atom, "val"):
            # jax.extend.core.Literal / jax.core.Literal
            arr = self.np.asarray(atom.val)
            return self._const_node(arr)
        return env[atom]

    def _lift_const_array(self, node: _Node, target_dims: tuple[str, ...] | None = None) -> _Node:
        """Promote a non-uniform constant array into a `.num` data parameter."""
        if not _is_op(node.expr, "const_array"):
            return node
        assert node.const_val is not None
        arr = node.const_val
        if not _all_finite(arr):
            raise UnsupportedNumPyroModelError("constant array contains non-finite values")
        self.const_counter += 1
        num_name = _sanitize_ident(f"const_{self.const_counter}", self.used_idents, prefix="c_")
        if target_dims is not None:
            if len(target_dims) != arr.ndim:
                raise UnsupportedNumPyroModelError(
                    f"constant array of shape {arr.shape} does not match dims {target_dims}"
                )
            for d, sz in zip(target_dims, arr.shape):
                if self.dim_sizes[d] != sz:
                    raise UnsupportedNumPyroModelError(
                        f"constant array axis size {sz} does not match dim {d!r} "
                        f"(size {self.dim_sizes[d]})"
                    )
            dims = target_dims
        else:
            dims = self._infer_data_arg_dims(num_name, num_name, arr)
        self.var_dims[num_name] = dims
        self.data_types[num_name] = Int if arr.dtype.kind in ("i", "u") else Real
        self.raw_data_arrays[num_name] = arr
        return _Node(
            expr=_SymExpr("ref", name=num_name),
            shape=node.shape,
            dims=dims,
            dtype=arr.dtype,
            const_val=arr,
        )

    def _live_eqns(self, jaxpr: Any) -> list[Any]:
        """Return only equations whose outputs reach `jaxpr.outvars` (drops dead plate aranges)."""
        needed = {v for v in jaxpr.outvars if not hasattr(v, "val")}
        live_rev: list[Any] = []
        for eqn in reversed(jaxpr.eqns):
            if any(ov in needed for ov in eqn.outvars):
                live_rev.append(eqn)
                for iv in eqn.invars:
                    if not hasattr(iv, "val"):
                        needed.add(iv)
        live_rev.reverse()
        return live_rev

    def _eval_eqns(self, eqns: list[Any], env: dict[Any, _Node], *, live_only_jaxpr: Any = None) -> None:
        active = self._live_eqns(live_only_jaxpr) if live_only_jaxpr is not None else eqns
        # Fail fast on any control-flow/callback primitives before interpreting helper casts.
        for eqn in active:
            prim = eqn.primitive.name
            if prim in ("cond", "scan", "while", "switch", "pcall", "pure_callback", "io_callback"):
                raise UnsupportedNumPyroModelError(
                    f"JAX control-flow/callback primitive {prim!r} is not supported"
                )
        for eqn in active:
            prim = eqn.primitive.name
            in_nodes = [self._lookup_atom(a, env) for a in eqn.invars]
            out_nodes = self._eval_primitive(prim, in_nodes, eqn.params, eqn.outvars)
            if len(out_nodes) != len(eqn.outvars):
                raise UnsupportedNumPyroModelError(
                    f"internal mismatch evaluating JAX primitive {prim!r}"
                )
            for ov, onode in zip(eqn.outvars, out_nodes):
                env[ov] = onode

    def _eval_primitive(
        self,
        prim: str,
        ins: list[_Node],
        params: dict[str, Any],
        outvars: list[Any],
    ) -> list[_Node]:
        np = self.np
        out_aval = outvars[0].aval if outvars else None
        out_shape = tuple(int(s) for s in out_aval.shape) if out_aval is not None else ()
        out_dtype = np.dtype(out_aval.dtype) if out_aval is not None else np.dtype(np.float64)

        # Reject any gather-only narrowing cast that escapes into a non-gather primitive!
        if prim not in ("broadcast_in_dim", "concatenate", "gather"):
            for node in ins:
                if node.gather_only_cast_error is not None:
                    raise UnsupportedNumPyroModelError(node.gather_only_cast_error)

        # ---- Control flow & unsupported ops (explicit rejections)
        if prim in ("cond", "scan", "while", "switch", "pcall", "pure_callback", "io_callback"):
            raise UnsupportedNumPyroModelError(
                f"JAX control-flow/callback primitive {prim!r} is not supported"
            )

        # ---- Composite jit / pjit / custom_jvp_call
        if prim in ("jit", "pjit", "xla_call", "custom_jvp_call", "custom_vjp_call"):
            return self._eval_composite(prim, ins, params, outvars)

        # ---- Type conversion (strict `from_pymc()` cast soundness contract)
        if prim == "convert_element_type":
            x = ins[0]
            new_dt = np.dtype(params["new_dtype"])
            old_dt = x.dtype
            if x.const_val is not None:
                with np.errstate(all="ignore"):
                    casted = x.const_val.astype(new_dt)
                return [self._const_node(casted)]
            # Allow JAX's internal int64->int32 cast ONLY when it wraps a gather index norm;
            # any use outside `gather` raises `gather_only_cast_error`!
            if x.is_jax_index_norm_of is not None and old_dt.kind == "i" and new_dt == np.dtype(np.int32):
                return [
                    _Node(
                        expr=x.expr,
                        shape=x.shape,
                        dims=x.dims,
                        dtype=new_dt,
                        const_val=None,
                        is_jax_index_norm_of=x.is_jax_index_norm_of,
                        index_norm_size=x.index_norm_size,
                        gather_only_cast_error=(
                            f"narrowing or value-changing cast from {old_dt} to {new_dt} is not supported"
                        ),
                    )
                ]
            if old_dt == new_dt:
                return [x]
            if old_dt.kind == "b":
                raise UnsupportedNumPyroModelError(
                    f"cast from boolean to {new_dt} is not supported"
                )
            if not np.can_cast(old_dt, new_dt, "safe"):
                raise UnsupportedNumPyroModelError(
                    f"narrowing or value-changing cast from {old_dt} to {new_dt} is not supported"
                )
            # `np.can_cast(int64, float64, 'safe')` is True in NumPy, but float64 only represents
            # integers up to 2^53 exactly. Verify concrete int64 data arguments stay within 2^53.
            if old_dt == np.dtype(np.int64) and new_dt == np.dtype(np.float64) and _is_op(x.expr, "ref"):
                raw_arr = self.raw_data_arrays.get(str(x.expr.name))
                if raw_arr is not None and np.any(np.abs(raw_arr) > (1 << 53)):
                    raise UnsupportedNumPyroModelError(
                        f"cast of int64 data {x.expr.name!r} with magnitude > 2^53 to float64 "
                        "loses precision"
                    )
            return [_Node(x.expr, x.shape, x.dims, new_dt)]

        # ---- Broadcasting
        if prim == "broadcast_in_dim":
            x = ins[0]
            bdims = tuple(int(d) for d in params["broadcast_dimensions"])
            keep_gather_meta = (
                x.is_jax_index_norm_of is not None
                and len(out_shape) == len(x.shape) + 1
                and out_shape[-1] == 1
                and bdims == tuple(range(len(x.shape)))
            )
            if x.gather_only_cast_error is not None and not keep_gather_meta:
                raise UnsupportedNumPyroModelError(x.gather_only_cast_error)
            new_dims: list[str | None] = [None] * len(out_shape)
            for src_ax, dst_ax in enumerate(bdims):
                src_dim = x.dims[src_ax]
                if x.shape[src_ax] == 1 and out_shape[dst_ax] != 1 and src_dim is not None:
                    raise UnsupportedNumPyroModelError(
                        f"cannot broadcast named dim {src_dim!r} of size 1 to size {out_shape[dst_ax]}"
                    )
                if x.shape[src_ax] == out_shape[dst_ax]:
                    new_dims[dst_ax] = src_dim
            cval = (
                np.broadcast_to(
                    np.expand_dims(x.const_val, tuple(i for i in range(len(out_shape)) if i not in bdims)),
                    out_shape,
                )
                if x.const_val is not None and bdims == tuple(sorted(bdims))
                else None
            )
            return [
                _Node(
                    expr=x.expr,
                    shape=out_shape,
                    dims=tuple(new_dims),
                    dtype=out_dtype,
                    const_val=cval,
                    is_jax_index_norm_of=x.is_jax_index_norm_of if keep_gather_meta else None,
                    index_norm_size=x.index_norm_size if keep_gather_meta else None,
                    gather_only_cast_error=x.gather_only_cast_error if keep_gather_meta else None,
                )
            ]

        # ---- Reshape (only pure unnamed size-1 axis insertion/removal without transpose)
        if prim == "reshape":
            x = ins[0]
            dims_perm = params.get("dimensions")
            if dims_perm is not None and tuple(int(d) for d in dims_perm) != tuple(
                range(len(x.shape))
            ):
                raise UnsupportedNumPyroModelError(
                    f"transposing reshape (dimensions={dims_perm}) is not supported"
                )
            if x.const_val is not None:
                cval = np.reshape(x.const_val, out_shape)
                cnode = self._const_node(cval)
                return [cnode]
            if x.shape == ():
                return [_Node(x.expr, out_shape, (None,) * len(out_shape), out_dtype)]
            in_non1 = [(ax, sz, x.dims[ax]) for ax, sz in enumerate(x.shape) if sz != 1]
            out_non1 = [(ax, sz) for ax, sz in enumerate(out_shape) if sz != 1]
            if [sz for _, sz, _ in in_non1] != [sz for _, sz in out_non1]:
                raise UnsupportedNumPyroModelError(
                    f"non-trivial reshape from {x.shape} to {out_shape} is not supported"
                )
            # Ensure no named size-1 axis was silently dropped if out_shape has fewer axes
            in_size1_named = [d for sz, d in zip(x.shape, x.dims) if sz == 1 and d is not None]
            if in_size1_named and len(out_shape) < len(x.shape):
                raise UnsupportedNumPyroModelError(
                    f"reshape drops named size-1 axis {in_size1_named!r}"
                )
            new_dims: list[str | None] = [None] * len(out_shape)
            for (_, _, d), (oax, _) in zip(in_non1, out_non1):
                new_dims[oax] = d
            return [_Node(x.expr, out_shape, tuple(new_dims), out_dtype)]

        # ---- Slice & Squeeze (static integer indexing)
        if prim == "slice":
            x = ins[0]
            starts = tuple(int(s) for s in params["start_indices"])
            limits = tuple(int(l) for l in params["limit_indices"])
            strides = params.get("strides")
            if strides is not None and any(int(s) != 1 for s in strides):
                raise UnsupportedNumPyroModelError(
                    f"strided slice (strides={strides}) is not supported"
                )
            sliced_axes: list[tuple[int, int]] = []
            for ax, (st, lim, dim_sz) in enumerate(zip(starts, limits, x.shape)):
                if st == 0 and lim == dim_sz:
                    continue
                if lim == st + 1 and 0 <= st < dim_sz:
                    sliced_axes.append((ax, st))
                else:
                    raise UnsupportedNumPyroModelError(
                        f"partial slice [{st}:{lim}] on axis {ax} of shape {x.shape} is not supported"
                    )
            if len(sliced_axes) == 0:
                return [x]
            if len(sliced_axes) != 1:
                raise UnsupportedNumPyroModelError(
                    f"multi-axis slice {starts}:{limits} is not supported"
                )
            ax, idx_val = sliced_axes[0]
            cval = (
                x.const_val[tuple(slice(s, l) for s, l in zip(starts, limits))]
                if x.const_val is not None
                else None
            )
            return [
                _Node(
                    expr=x.expr,
                    shape=out_shape,
                    dims=x.dims,
                    dtype=out_dtype,
                    const_val=cval,
                    slice_info=(x, ax, idx_val),
                )
            ]

        if prim == "squeeze":
            x = ins[0]
            sq_dims = tuple(int(d) for d in params["dimensions"])
            if x.slice_info is not None and sq_dims == (x.slice_info[1],):
                base, ax, idx_val = x.slice_info
                base = self._lift_const_array(base)
                dim_name = base.dims[ax]
                if dim_name is None:
                    raise UnsupportedNumPyroModelError(
                        "cannot index into an unnamed axis"
                    )
                self.seq_dims.add(dim_name)
                elems: list[Any] = [slice(None)] * len(base.shape)
                elems[ax] = idx_val
                rem_dims = tuple(d for i, d in enumerate(base.dims) if i != ax)
                return [
                    _Node(
                        expr=self._make_index_expr(base.expr, elems),
                        shape=out_shape,
                        dims=rem_dims,
                        dtype=out_dtype,
                        const_val=np.squeeze(x.const_val, axis=sq_dims)
                        if x.const_val is not None
                        else None,
                    )
                ]
            # Squeezing a named axis (not from slice) is forbidden unless it is unnamed.
            for ax in sq_dims:
                if x.dims[ax] is not None:
                    raise UnsupportedNumPyroModelError(
                        f"cannot squeeze named axis {x.dims[ax]!r}"
                    )
            rem_dims = tuple(d for i, d in enumerate(x.dims) if i not in sq_dims)
            return [
                _Node(
                    expr=x.expr,
                    shape=out_shape,
                    dims=rem_dims,
                    dtype=out_dtype,
                    const_val=np.squeeze(x.const_val, axis=sq_dims)
                    if x.const_val is not None
                    else None,
                )
            ]

        # ---- Concatenate (only accepted as JAX's internal gather index builder!)
        if prim == "concatenate":
            dim = int(params["dimension"])
            if (
                out_dtype.kind == "i"
                and dim == len(out_shape) - 1
                and all(len(n.shape) == len(out_shape) and n.shape[-1] == 1 for n in ins)
            ):
                return [
                    _Node(
                        expr=_SymExpr("gather_indices"),
                        shape=out_shape,
                        dims=ins[0].dims[:-1] + (None,),
                        dtype=out_dtype,
                        concat_parts=tuple(ins),
                    )
                ]
            raise UnsupportedNumPyroModelError(
                f"jnp.concatenate along axis {dim} is not supported"
            )

        # ---- Gather (array / multi-axis indexing: a[group], u[group, 1])
        if prim == "gather":
            return [self._eval_gather(ins[0], ins[1], params, out_shape, out_dtype)]

        # ---- Select / where (`select_n(pred, false_val, true_val)`)
        if prim == "select_n":
            if len(ins) != 3:
                raise UnsupportedNumPyroModelError(
                    f"select_n with {len(ins)} operands is not supported"
                )
            pred, on_false, on_true = ins
            # ALWAYS preserve the genuine `select(...)` expression! Attach index-normalization
            # provenance ONLY as passive metadata consumed strictly by `_eval_gather`.
            norm_match = self._match_index_norm(pred, on_false, on_true)
            merged_dims = self._align_elementwise([pred, on_true, on_false], out_shape)
            p_n = self._lift_const_array(
                pred, _named_dims(merged_dims) if _is_op(pred.expr, "const_array") else None
            )
            t_n = self._lift_const_array(
                on_true, _named_dims(merged_dims) if _is_op(on_true.expr, "const_array") else None
            )
            f_n = self._lift_const_array(
                on_false, _named_dims(merged_dims) if _is_op(on_false.expr, "const_array") else None
            )
            cval = (
                np.where(pred.const_val, on_true.const_val, on_false.const_val)
                if pred.const_val is not None
                and on_true.const_val is not None
                and on_false.const_val is not None
                else None
            )
            return [
                _Node(
                    expr=_SymExpr("select", (p_n.expr, t_n.expr, f_n.expr)),
                    shape=out_shape,
                    dims=merged_dims,
                    dtype=out_dtype,
                    const_val=cval,
                    is_jax_index_norm_of=norm_match[0] if norm_match is not None else None,
                    index_norm_size=norm_match[1] if norm_match is not None else None,
                )
            ]

        # ---- Binary arithmetic & comparisons
        _BIN_MAP = {
            "add": ("add", np.add),
            "sub": ("sub", np.subtract),
            "mul": ("mul", np.multiply),
            "div": ("div", np.divide),
            "pow": ("pow", np.power),
            "eq": ("eq", np.equal),
            "ne": ("ne", np.not_equal),
            "lt": ("lt", np.less),
            "le": ("le", np.less_equal),
            "gt": ("gt", np.greater),
            "ge": ("ge", np.greater_equal),
            "and": ("and", np.logical_and),
            "or": ("or", np.logical_or),
        }
        if prim in _BIN_MAP:
            sym_op, np_fn = _BIN_MAP[prim]
            lhs, rhs = ins[0], ins[1]
            if prim == "div" and lhs.dtype.kind in ("i", "u") and rhs.dtype.kind in ("i", "u"):
                raise UnsupportedNumPyroModelError(
                    "integer floor division is not supported in .num"
                )
            merged_dims = self._align_elementwise([lhs, rhs], out_shape)
            if lhs.const_val is not None and rhs.const_val is not None:
                with np.errstate(all="ignore"):
                    cval = np.asarray(np_fn(lhs.const_val, rhs.const_val), dtype=out_dtype)
                cnode = self._const_node(cval)
                cnode.dims = merged_dims
                return [cnode]
            if self.jax.config.jax_enable_x64 and out_dtype == np.dtype(np.float32):
                raise UnsupportedNumPyroModelError(
                    f"float32 arithmetic ({prim!r}) is not supported when jax_enable_x64=True; "
                    "use float64 inputs and constants"
                )
            if _is_op(lhs.expr, "const_array"):
                lhs = self._lift_const_array(
                    lhs, tuple(d for d in merged_dims if d is not None) if len(lhs.shape) == len(_named_dims(merged_dims)) else None
                )
            if _is_op(rhs.expr, "const_array"):
                rhs = self._lift_const_array(
                    rhs, tuple(d for d in merged_dims if d is not None) if len(rhs.shape) == len(_named_dims(merged_dims)) else None
                )
            return [
                _Node(
                    expr=_SymExpr(sym_op, (lhs.expr, rhs.expr)),
                    shape=out_shape,
                    dims=merged_dims,
                    dtype=out_dtype,
                )
            ]

        if prim == "integer_pow":
            x = ins[0]
            y_exp = int(params["y"])
            if x.dtype.kind in ("i", "u") and y_exp < 0:
                raise UnsupportedNumPyroModelError("negative integer power is not supported")
            if x.const_val is not None:
                with np.errstate(all="ignore"):
                    cval = np.power(x.const_val.astype(np.float64 if y_exp < 0 else x.dtype), y_exp)
                cnode = self._const_node(np.asarray(cval, dtype=out_dtype))
                cnode.dims = x.dims
                return [cnode]
            x = self._lift_const_array(x)
            if y_exp == 0:
                return [self._const_node(np.ones(out_shape, dtype=out_dtype))]
            if y_exp == 1:
                return [x]
            if y_exp == 2:
                return [_Node(_SymExpr("square", (x.expr,)), out_shape, x.dims, out_dtype)]
            if y_exp == -1:
                return [_Node(_SymExpr("div", (1, x.expr)), out_shape, x.dims, out_dtype)]
            return [_Node(_SymExpr("pow", (x.expr, y_exp)), out_shape, x.dims, out_dtype)]

        # ---- Unary math ops
        _UNARY_MAP: dict[str, tuple[str, Any]] = {
            "neg": ("neg", np.negative),
            "exp": ("exp", np.exp),
            "log": ("log", np.log),
            "log1p": ("log1p", np.log1p),
            "expm1": ("expm1", np.expm1),
            "sqrt": ("sqrt", np.sqrt),
            "abs": ("abs", np.abs),
            "tanh": ("tanh", np.tanh),
            "sin": ("sin", np.sin),
            "cos": ("cos", np.cos),
            "atan": ("atan", np.arctan),
            "logistic": ("sigmoid", lambda a: 1.0 / (1.0 + np.exp(-a))),
            "lgamma": ("lgamma", None),
        }
        if prim in _UNARY_MAP:
            sym_op, np_fn = _UNARY_MAP[prim]
            x = ins[0]
            if x.const_val is not None and np_fn is not None:
                with np.errstate(all="ignore"):
                    cval = np.asarray(np_fn(x.const_val.astype(np.float64)), dtype=out_dtype)
                cnode = self._const_node(cval)
                cnode.dims = x.dims
                return [cnode]
            if self.jax.config.jax_enable_x64 and out_dtype == np.dtype(np.float32):
                raise UnsupportedNumPyroModelError(
                    f"float32 arithmetic ({prim!r}) is not supported when jax_enable_x64=True; "
                    "use float64 inputs and constants"
                )
            x = self._lift_const_array(x)
            return [_Node(_SymExpr(sym_op, (x.expr,)), out_shape, x.dims, out_dtype)]

        # ---- Linear algebra: dot_general
        if prim == "dot_general":
            return [self._eval_dot_general(ins[0], ins[1], params, out_shape, out_dtype)]

        # ---- Reductions: reduce_sum
        if prim == "reduce_sum":
            x = ins[0]
            axes = tuple(int(a) for a in params["axes"])
            if x.const_val is not None:
                cval = np.sum(x.const_val, axis=axes)
                cnode = self._const_node(np.asarray(cval, dtype=out_dtype))
                cnode.dims = tuple(d for i, d in enumerate(x.dims) if i not in axes)
                return [cnode]
            x = self._lift_const_array(x)
            if axes == (len(x.shape) - 1,):
                if x.dims[-1] is None:
                    raise UnsupportedNumPyroModelError(
                        "cannot reduce_sum over an unnamed axis"
                    )
                rem_dims = x.dims[:-1]
                return [_Node(_SymExpr("sum", (x.expr,)), out_shape, rem_dims, out_dtype)]
            if axes == tuple(range(len(x.shape))):
                if any(d is None for d in x.dims):
                    raise UnsupportedNumPyroModelError(
                        "cannot reduce_sum over an unnamed axis"
                    )
                expr = x.expr
                for _ in range(len(x.shape)):
                    expr = _SymExpr("sum", (expr,))
                return [_Node(expr, out_shape, (), out_dtype)]
            raise UnsupportedNumPyroModelError(
                f"reduce_sum over non-trailing axes {axes} of shape {x.shape} is not supported"
            )

        raise UnsupportedNumPyroModelError(
            f"unsupported JAX primitive {prim!r} (params={list(params.keys())})"
        )

    @staticmethod
    def _is_lit(atom: Any, value: float) -> bool:
        return hasattr(atom, "val") and float(atom.val) == value

    @staticmethod
    def _var_shape(var: Any) -> tuple[int, ...] | None:
        aval = getattr(var, "aval", None)
        shape = getattr(aval, "shape", None)
        if shape is None:
            return None
        return tuple(int(s) for s in shape)

    @staticmethod
    def _is_standard_broadcast(
        in_shape: tuple[int, ...] | None,
        out_shape: tuple[int, ...] | None,
        bdims: tuple[int, ...],
    ) -> bool:
        if in_shape is None or out_shape is None:
            return False
        if len(in_shape) > len(out_shape) or len(bdims) != len(in_shape):
            return False
        expected = tuple(range(len(out_shape) - len(in_shape), len(out_shape)))
        if bdims != expected:
            return False
        return all(
            in_shape[i] == out_shape[d] or in_shape[i] == 1
            for i, d in enumerate(expected)
        )

    def _is_keepdims_broadcast(
        self,
        eqn: Any,
        x_shape: tuple[int, ...],
        axes: tuple[int, ...],
    ) -> bool:
        in_shape = self._var_shape(eqn.invars[0])
        out_shape = self._var_shape(eqn.outvars[0])
        kept_axes = tuple(i for i in range(len(x_shape)) if i not in axes)
        reduced_shape = tuple(x_shape[i] for i in kept_axes)
        keepdims_shape = tuple(
            1 if i in axes else x_shape[i] for i in range(len(x_shape))
        )
        b_shape = tuple(int(s) for s in eqn.params.get("shape", ()))
        bdims = tuple(int(d) for d in eqn.params.get("broadcast_dimensions", ()))
        return (
            in_shape == reduced_shape
            and bdims == kept_axes
            and b_shape in (keepdims_shape, x_shape)
            and out_shape == b_shape
        )

    def _match_diag_jaxpr(self, jaxpr: Any, in_node: _Node, out_shape: tuple[int, ...]) -> bool:
        """Prove wire-by-wire that `jaxpr` computes `jnp.diag(v, k=0)` on a 1D vector `v`."""
        if len(jaxpr.invars) != 1 or len(jaxpr.outvars) != 1:
            return False
        if len(in_node.shape) != 1 or out_shape != (in_node.shape[0], in_node.shape[0]):
            return False
        v_var = jaxpr.invars[0]
        n = in_node.shape[0]
        if self._var_shape(v_var) != (n,) or self._var_shape(jaxpr.outvars[0]) != (n, n):
            return False
        eqns = self._live_eqns(jaxpr)
        # Expected JAX _diag structure on 1D vector:
        # 1. Optional pad(v, ((0,0,0),), 0)
        # 2. i0 = iota[dim=0, shape=(n,n)], i1 = iota[dim=1, shape=(n,n)]
        # 3. i0k = add(i0, k)  (if k != 0, explicitly reject as non-zero offset!)
        # 4. mask = eq(i0k, i1)
        # 5. vb = broadcast_in_dim[bdims=(0,), shape in ((n,1),(n,n))](padded_v)
        # 6. out = _where(mask, vb, 0.0) or select_n(mask, 0.0, vb)
        v_cur = v_var
        iota0 = None
        iota1 = None
        i0_shifted = None
        mask_var = None
        vb_var = None
        out_var = None
        for eqn in eqns:
            p = eqn.primitive.name
            if p == "pad" and eqn.invars[0] is v_cur and self._is_lit(eqn.invars[1], 0.0):
                cfg = eqn.params.get("padding_config")
                if cfg == ((0, 0, 0),) and self._var_shape(eqn.outvars[0]) == (n,):
                    v_cur = eqn.outvars[0]
                    continue
                return False
            if p == "iota" and tuple(eqn.params.get("shape", ())) == (n, n):
                dim = int(eqn.params.get("dimension", -1))
                if dim == 0 and iota0 is None:
                    iota0 = eqn.outvars[0]
                    continue
                if dim == 1 and iota1 is None:
                    iota1 = eqn.outvars[0]
                    continue
                return False
            if p == "add" and iota0 is not None and eqn.invars[0] is iota0 and hasattr(eqn.invars[1], "val"):
                k = int(eqn.invars[1].val)
                if k != 0:
                    raise UnsupportedNumPyroModelError(
                        f"jnp.diag with non-zero offset k={k} is not supported"
                    )
                if self._var_shape(eqn.outvars[0]) != (n, n):
                    return False
                i0_shifted = eqn.outvars[0]
                continue
            if p == "eq" and eqn.invars[0] in (iota0, i0_shifted) and eqn.invars[1] is iota1:
                if self._var_shape(eqn.outvars[0]) != (n, n):
                    return False
                mask_var = eqn.outvars[0]
                continue
            if (
                p == "broadcast_in_dim"
                and eqn.invars[0] is v_cur
                and tuple(int(d) for d in eqn.params.get("broadcast_dimensions", ())) == (0,)
                and tuple(int(s) for s in eqn.params.get("shape", ())) in ((n, 1), (n, n))
                and self._var_shape(eqn.outvars[0]) == tuple(int(s) for s in eqn.params.get("shape", ()))
            ):
                vb_var = eqn.outvars[0]
                continue
            if p in ("jit", "pjit") and mask_var is not None and vb_var is not None:
                if (
                    len(eqn.invars) == 3
                    and eqn.invars[0] is mask_var
                    and eqn.invars[1] is vb_var
                    and self._is_lit(eqn.invars[2], 0.0)
                    and self._var_shape(eqn.outvars[0]) == (n, n)
                ):
                    sub = eqn.params.get("jaxpr")
                    sub_jx = getattr(sub, "jaxpr", sub)
                    if sub_jx is not None and self._match_where_jaxpr(sub_jx):
                        out_var = eqn.outvars[0]
                        continue
                return False
            if (
                p == "select_n"
                and mask_var is not None
                and vb_var is not None
                and len(eqn.invars) == 3
                and eqn.invars[0] is mask_var
                and self._is_lit(eqn.invars[1], 0.0)
                and eqn.invars[2] is vb_var
                and self._var_shape(eqn.outvars[0]) == (n, n)
            ):
                out_var = eqn.outvars[0]
                continue
            return False
        return out_var is jaxpr.outvars[0] and mask_var is not None and vb_var is not None

    def _match_where_jaxpr(self, jaxpr: Any) -> bool:
        """Prove wire-by-wire that `jaxpr(cond, x, y)` computes `select_n(cond, y, x)` with standard NumPy broadcasting."""
        if len(jaxpr.invars) != 3 or len(jaxpr.outvars) != 1:
            return False
        c_var, x_var, y_var = jaxpr.invars
        c_shape = self._var_shape(c_var)
        x_shape = self._var_shape(x_var)
        y_shape = self._var_shape(y_var)
        out_shape = self._var_shape(jaxpr.outvars[0])
        if None in (c_shape, x_shape, y_shape, out_shape):
            return False
        try:
            if out_shape != self.np.broadcast_shapes(c_shape, x_shape, y_shape):
                return False
        except ValueError:
            return False
        eqns = self._live_eqns(jaxpr)
        c_cur, x_cur, y_cur = c_var, x_var, y_var
        out_var = None
        for eqn in eqns:
            p = eqn.primitive.name
            if p == "broadcast_in_dim":
                b_shape = tuple(int(s) for s in eqn.params.get("shape", ()))
                bdims = tuple(int(d) for d in eqn.params.get("broadcast_dimensions", ()))
                in_s = self._var_shape(eqn.invars[0])
                if (
                    b_shape != out_shape
                    or self._var_shape(eqn.outvars[0]) != out_shape
                    or not self._is_standard_broadcast(in_s, b_shape, bdims)
                ):
                    return False
                if eqn.invars[0] is c_cur:
                    c_cur = eqn.outvars[0]
                    continue
                if eqn.invars[0] is x_cur:
                    x_cur = eqn.outvars[0]
                    continue
                if eqn.invars[0] is y_cur:
                    y_cur = eqn.outvars[0]
                    continue
                return False
            if (
                p == "select_n"
                and len(eqn.invars) == 3
                and eqn.invars[0] is c_cur
                and eqn.invars[1] is y_cur
                and eqn.invars[2] is x_cur
                and self._var_shape(c_cur) == out_shape
                and self._var_shape(x_cur) == out_shape
                and self._var_shape(y_cur) == out_shape
                and self._var_shape(eqn.outvars[0]) == out_shape
            ):
                out_var = eqn.outvars[0]
                continue
            return False
        return out_var is jaxpr.outvars[0]

    def _match_softmax_jaxpr(self, jaxpr: Any) -> tuple[int, ...] | None:
        """Prove wire-by-wire (including exact shapes & broadcast_dimensions) that `jaxpr(x)` computes `softmax(x, axis=A)`."""
        if len(jaxpr.invars) != 1 or len(jaxpr.outvars) != 1:
            return None
        x_var = jaxpr.invars[0]
        x_shape = self._var_shape(x_var)
        out_shape = self._var_shape(jaxpr.outvars[0])
        if x_shape is None or out_shape != x_shape or len(x_shape) < 1:
            return None
        eqns = self._live_eqns(jaxpr)
        rm_var = None
        axes: tuple[int, ...] | None = None
        reduced_shape: tuple[int, ...] | None = None
        bm_var = None
        sub_var = None
        exp_var = None
        rs_var = None
        bs_var = None
        out_var = None
        for eqn in eqns:
            p = eqn.primitive.name
            if p == "reduce_max" and eqn.invars == [x_var] and rm_var is None:
                axes = tuple(int(a) for a in eqn.params["axes"])
                if not axes or len(set(axes)) != len(axes) or any(a < 0 or a >= len(x_shape) for a in axes):
                    return None
                reduced_shape = tuple(x_shape[i] for i in range(len(x_shape)) if i not in axes)
                if self._var_shape(eqn.outvars[0]) != reduced_shape:
                    return None
                rm_var = eqn.outvars[0]
                continue
            if (
                p == "max"
                and rm_var is not None
                and bm_var is None
                and (
                    (eqn.invars[0] is rm_var and hasattr(eqn.invars[1], "val") and float(eqn.invars[1].val) == float("-inf"))
                    or (eqn.invars[1] is rm_var and hasattr(eqn.invars[0], "val") and float(eqn.invars[0].val) == float("-inf"))
                )
                and self._var_shape(eqn.outvars[0]) == reduced_shape
            ):
                rm_var = eqn.outvars[0]
                continue
            if (
                p == "broadcast_in_dim"
                and rm_var is not None
                and axes is not None
                and eqn.invars == [rm_var]
                and bm_var is None
                and self._is_keepdims_broadcast(eqn, x_shape, axes)
            ):
                bm_var = eqn.outvars[0]
                continue
            if (
                p == "sub"
                and bm_var is not None
                and eqn.invars == [x_var, bm_var]
                and sub_var is None
                and self._var_shape(eqn.outvars[0]) == x_shape
            ):
                sub_var = eqn.outvars[0]
                continue
            if (
                p == "exp"
                and sub_var is not None
                and eqn.invars == [sub_var]
                and exp_var is None
                and self._var_shape(eqn.outvars[0]) == x_shape
            ):
                exp_var = eqn.outvars[0]
                continue
            if p == "reduce_sum" and exp_var is not None and eqn.invars == [exp_var] and rs_var is None:
                if tuple(int(a) for a in eqn.params["axes"]) != axes:
                    return None
                if self._var_shape(eqn.outvars[0]) != reduced_shape:
                    return None
                rs_var = eqn.outvars[0]
                continue
            if (
                p == "broadcast_in_dim"
                and rs_var is not None
                and axes is not None
                and eqn.invars == [rs_var]
                and bs_var is None
                and self._is_keepdims_broadcast(eqn, x_shape, axes)
            ):
                bs_var = eqn.outvars[0]
                continue
            if (
                p == "div"
                and exp_var is not None
                and bs_var is not None
                and eqn.invars == [exp_var, bs_var]
                and self._var_shape(eqn.outvars[0]) == x_shape
            ):
                out_var = eqn.outvars[0]
                continue
            return None
        if out_var is jaxpr.outvars[0] and axes is not None:
            return axes
        return None

    def _match_logaddexp_jaxpr(self, jaxpr: Any) -> bool:
        """Prove wire-by-wire (including exact shapes) that `jaxpr(a, b)` computes exact `logaddexp(a, b)`."""
        if len(jaxpr.invars) != 2 or len(jaxpr.outvars) != 1:
            return False
        a_var, b_var = jaxpr.invars
        a_shape = self._var_shape(a_var)
        b_shape = self._var_shape(b_var)
        out_shape = self._var_shape(jaxpr.outvars[0])
        if None in (a_shape, b_shape, out_shape):
            return False
        try:
            if out_shape != self.np.broadcast_shapes(a_shape, b_shape):
                return False
        except ValueError:
            return False
        eqns = self._live_eqns(jaxpr)
        m_var = d_var = nan_var = s_var = abs_var = neg_var = exp_var = log1p_var = add_var = out_var = None
        for eqn in eqns:
            p = eqn.primitive.name
            if self._var_shape(eqn.outvars[0]) != out_shape:
                return False
            if p == "max" and eqn.invars == [a_var, b_var] and m_var is None:
                m_var = eqn.outvars[0]
            elif p == "sub" and eqn.invars == [a_var, b_var] and d_var is None:
                d_var = eqn.outvars[0]
            elif p == "ne" and d_var is not None and eqn.invars == [d_var, d_var] and nan_var is None:
                nan_var = eqn.outvars[0]
            elif p == "add" and eqn.invars == [a_var, b_var] and s_var is None:
                s_var = eqn.outvars[0]
            elif p == "abs" and d_var is not None and eqn.invars == [d_var] and abs_var is None:
                abs_var = eqn.outvars[0]
            elif p == "neg" and abs_var is not None and eqn.invars == [abs_var] and neg_var is None:
                neg_var = eqn.outvars[0]
            elif p == "exp" and neg_var is not None and eqn.invars == [neg_var] and exp_var is None:
                exp_var = eqn.outvars[0]
            elif p == "log1p" and exp_var is not None and eqn.invars == [exp_var] and log1p_var is None:
                log1p_var = eqn.outvars[0]
            elif p == "add" and m_var is not None and log1p_var is not None and eqn.invars == [m_var, log1p_var] and add_var is None:
                add_var = eqn.outvars[0]
            elif p == "select_n" and nan_var is not None and add_var is not None and s_var is not None and eqn.invars == [nan_var, add_var, s_var]:
                out_var = eqn.outvars[0]
            else:
                return False
        return out_var is jaxpr.outvars[0]

    def _match_relu_jaxpr(self, jaxpr: Any) -> bool:
        """Prove wire-by-wire (including exact shapes) that `jaxpr(x)` computes `max(x, 0.0)`."""
        if len(jaxpr.invars) != 1 or len(jaxpr.outvars) != 1:
            return False
        x_var = jaxpr.invars[0]
        x_shape = self._var_shape(x_var)
        out_shape = self._var_shape(jaxpr.outvars[0])
        if x_shape is None or out_shape != x_shape:
            return False
        eqns = self._live_eqns(jaxpr)
        if len(eqns) == 1 and eqns[0].primitive.name in ("jit", "pjit"):
            if eqns[0].invars == [x_var] and eqns[0].outvars == [jaxpr.outvars[0]]:
                sub = eqns[0].params.get("jaxpr")
                sub_jx = getattr(sub, "jaxpr", sub)
                return sub_jx is not None and self._match_relu_jaxpr(sub_jx)
            return False
        if len(eqns) == 1 and eqns[0].primitive.name == "max":
            iv = eqns[0].invars
            return (
                eqns[0].outvars == [jaxpr.outvars[0]]
                and self._var_shape(eqns[0].outvars[0]) == x_shape
                and (
                    (iv[0] is x_var and self._is_lit(iv[1], 0.0) and self._var_shape(iv[1]) == ())
                    or (iv[1] is x_var and self._is_lit(iv[0], 0.0) and self._var_shape(iv[0]) == ())
                )
            )
        return False

    def _match_logsumexp_jaxpr(self, jaxpr: Any) -> tuple[int, ...] | None:
        """Prove wire-by-wire (including exact shapes & broadcast_dimensions) that `jaxpr(x)` computes exact `logsumexp(x, axis=A)`."""
        if len(jaxpr.invars) != 1 or len(jaxpr.outvars) != 1:
            return None
        x_var = jaxpr.invars[0]
        x_shape = self._var_shape(x_var)
        out_shape = self._var_shape(jaxpr.outvars[0])
        if x_shape is None or out_shape is None or len(x_shape) < 1:
            return None
        eqns = self._live_eqns(jaxpr)
        axes: tuple[int, ...] | None = None
        reduced_shape: tuple[int, ...] | None = None
        rm_var = max_var = fin_var = zero_bcast_var = sel_var = sg_var = bcast_var = sub_var = exp_var = rs_var = abs_var = log_var = out_var = None
        for eqn in eqns:
            p = eqn.primitive.name
            if p == "reduce_max" and eqn.invars == [x_var] and rm_var is None:
                axes = tuple(int(a) for a in eqn.params["axes"])
                if not axes or len(set(axes)) != len(axes) or any(a < 0 or a >= len(x_shape) for a in axes):
                    return None
                reduced_shape = tuple(x_shape[i] for i in range(len(x_shape)) if i not in axes)
                if out_shape != reduced_shape or self._var_shape(eqn.outvars[0]) != reduced_shape:
                    return None
                rm_var = eqn.outvars[0]
            elif (
                p == "max"
                and rm_var is not None
                and max_var is None
                and (
                    (eqn.invars[0] is rm_var and hasattr(eqn.invars[1], "val") and float(eqn.invars[1].val) == float("-inf"))
                    or (eqn.invars[1] is rm_var and hasattr(eqn.invars[0], "val") and float(eqn.invars[0].val) == float("-inf"))
                )
                and self._var_shape(eqn.outvars[0]) == reduced_shape
            ):
                max_var = eqn.outvars[0]
            elif (
                p == "is_finite"
                and max_var is not None
                and eqn.invars == [max_var]
                and fin_var is None
                and self._var_shape(eqn.outvars[0]) == reduced_shape
            ):
                fin_var = eqn.outvars[0]
            elif (
                p == "broadcast_in_dim"
                and fin_var is not None
                and sel_var is None
                and zero_bcast_var is None
                and len(eqn.invars) == 1
                and self._is_lit(eqn.invars[0], 0.0)
                and self._var_shape(eqn.invars[0]) == ()
                and tuple(int(d) for d in eqn.params.get("broadcast_dimensions", ())) == ()
                and tuple(int(s) for s in eqn.params.get("shape", ())) == reduced_shape
                and self._var_shape(eqn.outvars[0]) == reduced_shape
            ):
                zero_bcast_var = eqn.outvars[0]
            elif (
                p == "select_n"
                and fin_var is not None
                and max_var is not None
                and sel_var is None
                and len(eqn.invars) == 3
                and eqn.invars[0] is fin_var
                and (
                    (zero_bcast_var is not None and eqn.invars[1] is zero_bcast_var)
                    or (zero_bcast_var is None and self._is_lit(eqn.invars[1], 0.0) and reduced_shape == ())
                )
                and eqn.invars[2] is max_var
                and self._var_shape(eqn.outvars[0]) == reduced_shape
            ):
                sel_var = eqn.outvars[0]
            elif (
                p == "stop_gradient"
                and sel_var is not None
                and eqn.invars == [sel_var]
                and self._var_shape(eqn.outvars[0]) == reduced_shape
            ):
                sg_var = eqn.outvars[0]
            elif (
                p == "broadcast_in_dim"
                and axes is not None
                and eqn.invars == [sg_var if sg_var is not None else sel_var]
                and bcast_var is None
                and self._is_keepdims_broadcast(eqn, x_shape, axes)
            ):
                bcast_var = eqn.outvars[0]
            elif (
                p == "sub"
                and bcast_var is not None
                and eqn.invars == [x_var, bcast_var]
                and sub_var is None
                and self._var_shape(eqn.outvars[0]) == x_shape
            ):
                sub_var = eqn.outvars[0]
            elif (
                p == "exp"
                and sub_var is not None
                and eqn.invars == [sub_var]
                and exp_var is None
                and self._var_shape(eqn.outvars[0]) == x_shape
            ):
                exp_var = eqn.outvars[0]
            elif p == "reduce_sum" and exp_var is not None and eqn.invars == [exp_var] and rs_var is None:
                if tuple(int(a) for a in eqn.params["axes"]) != axes:
                    return None
                if self._var_shape(eqn.outvars[0]) != reduced_shape:
                    return None
                rs_var = eqn.outvars[0]
            elif (
                p == "abs"
                and rs_var is not None
                and eqn.invars == [rs_var]
                and abs_var is None
                and self._var_shape(eqn.outvars[0]) == reduced_shape
            ):
                abs_var = eqn.outvars[0]
            elif (
                p == "log"
                and eqn.invars == [abs_var if abs_var is not None else rs_var]
                and log_var is None
                and self._var_shape(eqn.outvars[0]) == reduced_shape
            ):
                log_var = eqn.outvars[0]
            elif (
                p == "add"
                and log_var is not None
                and eqn.invars in ([log_var, sg_var], [sg_var, log_var], [log_var, sel_var], [sel_var, log_var])
                and self._var_shape(eqn.outvars[0]) == reduced_shape
            ):
                out_var = eqn.outvars[0]
            else:
                return None
        if out_var is jaxpr.outvars[0] and axes is not None:
            return axes
        return None

    def _match_logit_jaxpr(self, jaxpr: Any) -> bool:
        """Prove wire-by-wire (including exact shapes) that `jaxpr(p)` computes JAX's exact piecewise `logit(p)`."""
        if len(jaxpr.invars) != 1 or len(jaxpr.outvars) != 1:
            return False
        o_var = jaxpr.invars[0]
        o_shape = self._var_shape(o_var)
        out_shape = self._var_shape(jaxpr.outvars[0])
        if o_shape is None or out_shape != o_shape:
            return False
        eqns = self._live_eqns(jaxpr)
        # Verify every single eqn in JAX's `_logit` implementation!
        if len(eqns) != 18:
            return False
        if any(len(eqn.outvars) != 1 or self._var_shape(eqn.outvars[0]) != o_shape for eqn in eqns):
            return False

        def is_where(e: Any, cond: Any, tv: Any, fv: Any) -> bool:
            if e.primitive.name in ("jit", "pjit") and e.invars == [cond, tv, fv]:
                sub = e.params.get("jaxpr")
                sub_jx = getattr(sub, "jaxpr", sub)
                return sub_jx is not None and self._match_where_jaxpr(sub_jx)
            return e.primitive.name == "select_n" and e.invars == [cond, fv, tv]

        e = eqns
        # 0: p = lt(o, 0.5)
        if not (e[0].primitive.name == "lt" and e[0].invars[0] is o_var and self._is_lit(e[0].invars[1], 0.5)):
            return False
        p_var = e[0].outvars[0]
        # 1: q = sub(1.0, o)
        if not (e[1].primitive.name == "sub" and self._is_lit(e[1].invars[0], 1.0) and e[1].invars[1] is o_var):
            return False
        q_var = e[1].outvars[0]
        # 2: r = where(p, o, q)
        if not is_where(e[2], p_var, o_var, q_var):
            return False
        r_var = e[2].outvars[0]
        # 3: s = sub(0.5, o)
        if not (e[3].primitive.name == "sub" and self._is_lit(e[3].invars[0], 0.5) and e[3].invars[1] is o_var):
            return False
        s_var = e[3].outvars[0]
        # 4: t = sub(o, 0.5)
        if not (e[4].primitive.name == "sub" and e[4].invars[0] is o_var and self._is_lit(e[4].invars[1], 0.5)):
            return False
        t_var = e[4].outvars[0]
        # 5: u = where(p, s, t)
        if not is_where(e[5], p_var, s_var, t_var):
            return False
        u_var = e[5].outvars[0]
        # 6: v = le(u, 0.25)
        if not (e[6].primitive.name == "le" and e[6].invars[0] is u_var and self._is_lit(e[6].invars[1], 0.25)):
            return False
        v_var = e[6].outvars[0]
        # 7: w = mul(2.0, u)
        if not (e[7].primitive.name == "mul" and self._is_lit(e[7].invars[0], 2.0) and e[7].invars[1] is u_var):
            return False
        w_var = e[7].outvars[0]
        # 8: x = div(w, r)
        if not (e[8].primitive.name == "div" and e[8].invars == [w_var, r_var]):
            return False
        x_var = e[8].outvars[0]
        # 9: y = neg(r)
        if not (e[9].primitive.name == "neg" and e[9].invars == [r_var]):
            return False
        y_var = e[9].outvars[0]
        # 10: z = where(v, x, y)
        if not is_where(e[10], v_var, x_var, y_var):
            return False
        z_var = e[10].outvars[0]
        # 11: ba = log1p(z)
        if not (e[11].primitive.name == "log1p" and e[11].invars == [z_var]):
            return False
        ba_var = e[11].outvars[0]
        # 12: bb = neg(ba)
        if not (e[12].primitive.name == "neg" and e[12].invars == [ba_var]):
            return False
        bb_var = e[12].outvars[0]
        # 13: bc = log(r)
        if not (e[13].primitive.name == "log" and e[13].invars == [r_var]):
            return False
        bc_var = e[13].outvars[0]
        # 14: bd = sub(bc, ba)
        if not (e[14].primitive.name == "sub" and e[14].invars == [bc_var, ba_var]):
            return False
        bd_var = e[14].outvars[0]
        # 15: be = where(v, bb, bd)
        if not is_where(e[15], v_var, bb_var, bd_var):
            return False
        be_var = e[15].outvars[0]
        # 16: bf = neg(be)
        if not (e[16].primitive.name == "neg" and e[16].invars == [be_var]):
            return False
        bf_var = e[16].outvars[0]
        # 17: bg = where(p, be, bf)
        if not is_where(e[17], p_var, be_var, bf_var):
            return False
        return e[17].outvars[0] is jaxpr.outvars[0]

    def _eval_composite(
        self,
        prim: str,
        ins: list[_Node],
        params: dict[str, Any],
        outvars: list[Any],
    ) -> list[_Node]:
        np = self.np
        sub_closed = params.get("jaxpr") or params.get("call_jaxpr")
        if sub_closed is None:
            raise UnsupportedNumPyroModelError(
                f"unsupported composite JAX call {prim!r}"
            )
        inner_jaxpr = getattr(sub_closed, "jaxpr", sub_closed)
        inner_consts = getattr(sub_closed, "consts", ())
        out_aval = outvars[0].aval if outvars else None
        out_shape = tuple(int(s) for s in out_aval.shape) if out_aval is not None else ()
        out_dtype = np.dtype(out_aval.dtype) if out_aval is not None else np.dtype(np.float64)

        if prim == "custom_vjp_call":
            raise UnsupportedNumPyroModelError(
                "custom_vjp_call is not supported (cannot guarantee exact derivative equivalence)"
            )

        # ---- Exact structural dataflow verification for `custom_jvp_call` (NEVER by name!)
        if prim == "custom_jvp_call":
            if len(ins) == 1:
                # 1. Exact softmax
                sm_axes = self._match_softmax_jaxpr(inner_jaxpr)
                if sm_axes is not None:
                    x = ins[0]
                    if sm_axes != (len(x.shape) - 1,):
                        raise UnsupportedNumPyroModelError(
                            f"jax.nn.softmax over axis {sm_axes} is not supported; "
                            "only the last axis (-1) is supported"
                        )
                    if not x.dims or x.dims[-1] is None:
                        raise UnsupportedNumPyroModelError(
                            "jax.nn.softmax requires a named last dimension"
                        )
                    x = self._lift_const_array(x)
                    return [_Node(_SymExpr("softmax", (x.expr,)), out_shape, x.dims, out_dtype)]

                # 2. Exact relu
                if self._match_relu_jaxpr(inner_jaxpr):
                    x = ins[0]
                    if x.const_val is not None:
                        cval = np.maximum(x.const_val, 0.0)
                        cnode = self._const_node(np.asarray(cval, dtype=out_dtype))
                        cnode.dims = x.dims
                        return [cnode]
                    x = self._lift_const_array(x)
                    return [_Node(_SymExpr("relu", (x.expr,)), out_shape, x.dims, out_dtype)]

                # 3. Exact logsumexp
                lse_axes = self._match_logsumexp_jaxpr(inner_jaxpr)
                if lse_axes is not None:
                    x = ins[0]
                    if lse_axes != (len(x.shape) - 1,):
                        raise UnsupportedNumPyroModelError(
                            f"logsumexp over non-trailing axis {lse_axes} is not supported"
                        )
                    if not x.dims or x.dims[-1] is None:
                        raise UnsupportedNumPyroModelError(
                            "logsumexp requires a named last dimension"
                        )
                    x = self._lift_const_array(x)
                    return [_Node(_SymExpr("log_sum_exp", (x.expr,)), out_shape, x.dims[:-1], out_dtype)]

                # 4. Exact logit
                if self._match_logit_jaxpr(inner_jaxpr):
                    x = ins[0]
                    if x.const_val is not None:
                        with np.errstate(all="ignore"):
                            p = x.const_val.astype(np.float64)
                            cval = np.log(p / (1.0 - p))
                        cnode = self._const_node(np.asarray(cval, dtype=out_dtype))
                        cnode.dims = x.dims
                        return [cnode]
                    x = self._lift_const_array(x)
                    return [_Node(_SymExpr("logit", (x.expr,)), out_shape, x.dims, out_dtype)]

            elif len(ins) == 2 and self._match_logaddexp_jaxpr(inner_jaxpr):
                # Exact logaddexp(a, b): when one operand is constant 0.0, this is exact softplus!
                a, b = ins[0], ins[1]
                ac = _constant_scalar(a.const_val)
                bc = _constant_scalar(b.const_val)
                if a.const_val is not None and b.const_val is not None:
                    cval = np.logaddexp(a.const_val.astype(np.float64), b.const_val.astype(np.float64))
                    cnode = self._const_node(np.asarray(cval, dtype=out_dtype))
                    cnode.dims = self._align_elementwise([a, b], out_shape)
                    return [cnode]
                if bc == 0.0 and b.shape == ():
                    a = self._lift_const_array(a)
                    return [_Node(_SymExpr("softplus", (a.expr,)), out_shape, a.dims, out_dtype)]
                if ac == 0.0 and a.shape == ():
                    b = self._lift_const_array(b)
                    return [_Node(_SymExpr("softplus", (b.expr,)), out_shape, b.dims, out_dtype)]

            raise UnsupportedNumPyroModelError(
                "unsupported custom_jvp_call (only verified standard JAX math identities "
                "softmax/softplus/logit/relu/logsumexp are supported)"
            )

        # ---- Pure `jit` / `pjit` / `xla_call`: NEVER match by name!
        # Only recognize exact structural 1D main-diagonal `jnp.diag`, otherwise inline `inner_jaxpr`.
        if len(ins) == 1 and self._match_diag_jaxpr(inner_jaxpr, ins[0], out_shape):
            x = ins[0]
            if x.dims[0] is None:
                raise UnsupportedNumPyroModelError("jnp.diag requires a vector with a named dim")
            x = self._lift_const_array(x)
            return [
                _Node(
                    expr=_SymExpr("diag", (x.expr,), dims=(x.dims[0],)),
                    shape=out_shape,
                    dims=(x.dims[0], x.dims[0]),
                    dtype=out_dtype,
                )
            ]

        sub_env: dict[Any, _Node] = {}
        for cvar, cval in zip(inner_jaxpr.constvars, inner_consts):
            sub_env[cvar] = self._const_node(_to_numpy(cval))
        for ivar, inode in zip(inner_jaxpr.invars, ins):
            sub_env[ivar] = inode
        self._eval_eqns(inner_jaxpr.eqns, sub_env, live_only_jaxpr=inner_jaxpr)
        return [self._lookup_atom(atom, sub_env) for atom in inner_jaxpr.outvars]

    def _match_index_norm(
        self, pred: _Node, on_false: _Node, on_true: _Node
    ) -> tuple[_Node, int] | None:
        """Recognize JAX's `select_n(lt(idx, 0), idx, add(idx, size))` gather index guard."""
        if (
            _is_op(pred.expr, "lt")
            and pred.expr.args[1] == 0
            and _is_op(on_true.expr, "add")
            and pred.expr.args[0] == on_false.expr
            and on_true.expr.args[0] == on_false.expr
            and _is_scalar(on_true.expr.args[1])
        ):
            return on_false, int(on_true.expr.args[1])
        return None

    def _eval_gather(
        self,
        operand: _Node,
        start_indices: _Node,
        params: dict[str, Any],
        out_shape: tuple[int, ...],
        out_dtype: np.dtype[Any],
    ) -> _Node:
        np = self.np
        dnums = params["dimension_numbers"]
        collapsed = tuple(int(d) for d in dnums.collapsed_slice_dims)
        start_map = tuple(int(d) for d in dnums.start_index_map)
        slice_sizes = tuple(int(s) for s in params["slice_sizes"])

        if collapsed != start_map:
            raise UnsupportedNumPyroModelError(
                f"unsupported gather indexing pattern (collapsed={collapsed}, start_map={start_map})"
            )
        if any(slice_sizes[ax] != 1 for ax in collapsed):
            raise UnsupportedNumPyroModelError("partial slice gather indexing is not supported")

        operand = self._lift_const_array(operand)
        if any(d is None for d in operand.dims):
            raise UnsupportedNumPyroModelError("cannot index into an array with unnamed axes")

        # Unpack index components (either single index array or concatenated index columns).
        if start_indices.concat_parts is not None:
            parts = list(start_indices.concat_parts)
        else:
            parts = [start_indices]

        if len(parts) != len(start_map):
            raise UnsupportedNumPyroModelError(
                f"gather index arity mismatch: {len(parts)} vs {len(start_map)}"
            )

        elems: list[Any] = [slice(None)] * len(operand.shape)
        index_dim_set: list[str] = []

        for ax, part in zip(start_map, parts):
            target_dim = operand.dims[ax]
            assert target_dim is not None
            dim_size = operand.shape[ax]
            # Unwrap broadcast-to-(..., 1) wrapper if present; verify exact axis-size wraparound!
            orig = part.is_jax_index_norm_of
            if orig is not None:
                if part.index_norm_size != dim_size:
                    raise UnsupportedNumPyroModelError(
                        f"gather index normalization size {part.index_norm_size} does not match "
                        f"axis size {dim_size}"
                    )
                # Validate concrete index data is in [0, dim_size - 1] (no negative wraparound!)
                if _is_op(orig.expr, "ref"):
                    idx_name = str(orig.expr.name)
                    if idx_name in self.latent_num_names:
                        raise UnsupportedNumPyroModelError(
                            f"indexing by latent variable {idx_name!r} is not supported"
                        )
                    raw_arr = self.raw_data_arrays.get(idx_name)
                    if raw_arr is not None:
                        if np.any(raw_arr < 0) or np.any(raw_arr >= dim_size):
                            raise UnsupportedNumPyroModelError(
                                f"index array {idx_name!r} has out-of-range or negative indices "
                                f"for dim {target_dim!r} (size {dim_size})"
                            )
                    if self.index_of.setdefault(idx_name, target_dim) != target_dim:
                        raise UnsupportedNumPyroModelError(
                            f"index data {idx_name!r} indexes both "
                            f"{self.index_of[idx_name]!r} and {target_dim!r}"
                        )
                    elems[ax] = orig.expr
                    for d in orig.dims:
                        if d is not None and d not in index_dim_set:
                            index_dim_set.append(d)
                else:
                    raise UnsupportedNumPyroModelError(
                        "computed/non-data array indexing is not supported"
                    )
            else:
                # Must be a constant integer scalar broadcast to the gather index shape!
                c = _constant_scalar(part.const_val)
                if c is None or isinstance(c, bool) or int(c) != c:
                    raise UnsupportedNumPyroModelError(
                        "indexing with non-constant computed indices is not supported"
                    )
                ci = int(c)
                if ci < 0 or ci >= dim_size:
                    raise UnsupportedNumPyroModelError(
                        f"index {ci} out of bounds for dim {target_dim!r} (size {dim_size})"
                    )
                self.seq_dims.add(target_dim)
                elems[ax] = ci

        # Compute resulting dims: index batch dims + remaining uncollapsed operand dims
        rem_dims: list[str] = list(index_dim_set)
        for ax, d in enumerate(operand.dims):
            if ax not in collapsed:
                assert d is not None
                rem_dims.append(d)

        if len(rem_dims) != len(out_shape):
            raise UnsupportedNumPyroModelError(
                f"gather result dims {tuple(rem_dims)} do not match output shape {out_shape}"
            )

        return _Node(
            expr=self._make_index_expr(operand.expr, elems),
            shape=out_shape,
            dims=tuple(rem_dims),
            dtype=out_dtype,
        )

    @staticmethod
    def _make_index_expr(base: Any, elems: list[Any]) -> _SymExpr:
        if _is_op(base, "index"):
            inner_base, *inner = base.args
            merged = list(inner)
            # Substitute non-slice elems into open slots
            slot = 0
            for e in elems:
                while slot < len(merged) and merged[slot] != slice(None):
                    slot += 1
                if slot < len(merged):
                    merged[slot] = e
                    slot += 1
                else:
                    merged.append(e)
            return _SymExpr("index", (inner_base, *merged))
        return _SymExpr("index", (base, *elems))

    def _eval_dot_general(
        self,
        lhs: _Node,
        rhs: _Node,
        params: dict[str, Any],
        out_shape: tuple[int, ...],
        out_dtype: np.dtype[Any],
    ) -> _Node:
        (lc, rc), (lb, rb) = params["dimension_numbers"]
        lc, rc, lb, rb = tuple(lc), tuple(rc), tuple(lb), tuple(rb)
        if lb or rb:
            raise UnsupportedNumPyroModelError(
                f"batched dot_general (batch_dims=({lb}, {rb})) is not supported"
            )
        if len(lc) != 1 or len(rc) != 1:
            raise UnsupportedNumPyroModelError(
                f"multi-axis tensor contraction (contract_dims=({lc}, {rc})) is not supported"
            )
        lhs = self._lift_const_array(lhs)
        rhs = self._lift_const_array(rhs)
        l_rank, r_rank = len(lhs.shape), len(rhs.shape)
        # Standard contractions:
        # 1D @ 1D: lc=(0,), rc=(0,)
        # 2D @ 1D: lc=(1,), rc=(0,)
        # 2D @ 2D: lc=(1,), rc=(0,)
        if lc != (l_rank - 1,) or rc != (0,) or l_rank not in (1, 2) or r_rank not in (1, 2):
            raise UnsupportedNumPyroModelError(
                f"unsupported matrix contraction shapes {lhs.shape} @ {rhs.shape} "
                f"with contract_dims=({lc}, {rc})"
            )
        ld = lhs.dims[-1]
        rd = rhs.dims[0]
        if ld is None or rd is None:
            raise UnsupportedNumPyroModelError(
                "matrix product requires operands with named contracting dimensions"
            )
        unified = self._try_unify_dims(ld, rd)
        if unified is None:
            raise UnsupportedNumPyroModelError(
                f"matrix product contracts dim {ld!r} against distinct dim {rd!r}"
            )
        res_dims = tuple(self._resolve_dim(d) for d in (lhs.dims[:-1] + rhs.dims[1:]))
        return _Node(
            expr=_SymExpr("matmul", (lhs.expr, rhs.expr)),
            shape=out_shape,
            dims=res_dims,
            dtype=out_dtype,
        )

    def _align_elementwise(
        self, nodes: list[_Node], out_shape: tuple[int, ...]
    ) -> tuple[str | None, ...]:
        rank = len(out_shape)
        aligned: list[str | None] = [None] * rank
        for node in nodes:
            if node.shape == ():
                continue
            if len(node.shape) != rank:
                raise UnsupportedNumPyroModelError(
                    f"elementwise rank mismatch: {node.shape} vs {out_shape}"
                )
            for ax in range(rank):
                d = self._resolve_dim(node.dims[ax])
                if d is not None:
                    if aligned[ax] is not None and aligned[ax] != d:
                        unified = self._try_unify_dims(aligned[ax], d)
                        if unified is None:
                            raise UnsupportedNumPyroModelError(
                                f"broadcast conflict on axis {ax}: dim {aligned[ax]!r} vs {d!r}"
                            )
                        aligned[ax] = unified
                    else:
                        aligned[ax] = d
        return tuple(aligned)

    # ---------------------------------------------------- Constant & positivity checks

    def _is_positive_node(self, node: _Node) -> bool:
        c = _constant_scalar(node.const_val)
        if c is not None:
            return not isinstance(c, bool) and float(c) > 0.0
        expr = node.expr
        if _is_op(expr, "ref"):
            name = str(expr.name)
            if name in self.det_nodes:
                return self._is_positive_node(self.det_nodes[name])
            site = self.site_by_num_name.get(name)
            if site and site.dist_info:
                spec = _NUM_DISTS[site.dist_info.num_family]
                return spec.support in (Positive, Unit)
            return False
        if _is_op(expr, "exp") or _is_op(expr, "sigmoid") or _is_op(expr, "softplus"):
            return True
        if _is_op(expr, "mul") or _is_op(expr, "div") or _is_op(expr, "add"):
            return all(self._is_positive_expr(a) for a in expr.args)
        return False

    def _is_positive_expr(self, expr: Any) -> bool:
        if _is_scalar(expr):
            return not isinstance(expr, bool) and float(expr) > 0.0
        if _is_op(expr, "ref"):
            name = str(expr.name)
            if name in self.det_nodes:
                return self._is_positive_node(self.det_nodes[name])
            site = self.site_by_num_name.get(name)
            if site and site.dist_info:
                return _NUM_DISTS[site.dist_info.num_family].support in (Positive, Unit)
            return False
        if _is_op(expr, "exp") or _is_op(expr, "sigmoid") or _is_op(expr, "softplus"):
            return True
        if _is_op(expr, "mul") or _is_op(expr, "div") or _is_op(expr, "add"):
            return all(self._is_positive_expr(a) for a in expr.args)
        return False

    def _is_proven_cholesky(self, node: _Node) -> bool:
        """True iff `node` is proven lower-triangular with strictly positive diagonal."""
        if node.const_val is not None:
            np = self.np
            arr = node.const_val
            if arr.ndim == 2 and arr.shape[0] == arr.shape[1]:
                upper = np.triu(arr, k=1)
                diag_vals = np.diag(arr)
                return bool(np.all(upper == 0.0) and np.all(diag_vals > 0.0))
            return False
        expr = node.expr
        if _is_op(expr, "ref"):
            name = str(expr.name)
            if name in self.det_nodes:
                return self._is_proven_cholesky(self.det_nodes[name])
            site = self.site_by_num_name.get(name)
            return bool(site and site.dist_info and site.dist_info.num_family == "lkj_corr_chol")
        if _is_op(expr, "matmul") and len(expr.args) == 2:
            lhs, rhs = expr.args
            if _is_op(lhs, "diag") and self._is_positive_expr(lhs.args[0]):
                return self._is_proven_chol_expr(rhs)
        return False

    def _is_proven_chol_expr(self, expr: Any) -> bool:
        if _is_op(expr, "ref"):
            name = str(expr.name)
            if name in self.det_nodes:
                return self._is_proven_cholesky(self.det_nodes[name])
            site = self.site_by_num_name.get(name)
            return bool(site and site.dist_info and site.dist_info.num_family == "lkj_corr_chol")
        if _is_op(expr, "matmul") and len(expr.args) == 2:
            lhs, rhs = expr.args
            if _is_op(lhs, "diag") and self._is_positive_expr(lhs.args[0]):
                return self._is_proven_chol_expr(rhs)
        return False

    # ---------------------------------------------------- Rendering to `.num`

    def _plates_for(self, dims: tuple[str, ...]) -> tuple[tuple[str, str], ...]:
        plates: list[tuple[str, str]] = []
        taken = set(self.used_idents) | set(self.dim_sizes) | set(self.var_dims)
        for dim in dims:
            preferred = "g" if dim.lower() in ("group", "school", "g") else "i"
            candidates = (preferred, *"ijklmn", *(f"i{n}" for n in range(len(taken) + 1)))
            var = next(c for c in candidates if c not in taken)
            taken.add(var)
            plates.append((var, dim))
        return tuple(plates)

    def _render_expr(
        self, expr: Any, plates: tuple[tuple[str, str], ...]
    ) -> Expr:
        if isinstance(expr, Expr):
            return expr
        if _is_scalar(expr):
            return literal(_py_scalar(expr))
        assert isinstance(expr, _SymExpr), f"unexpected expression {expr!r}"
        op = expr.op
        if op == "ref":
            name = str(expr.name)
            dims = self.var_dims.get(name, ())
            return self._render_indexed(Expr(name), dims, [], plates)
        if op == "index":
            base, *elems = expr.args
            base_expr = self._render_expr(base, ())
            base_dims = self._expr_dims(base)
            return self._render_indexed(base_expr, base_dims, elems, plates)
        if op == "neg":
            return -self._render_expr(expr.args[0], plates)
        if op == "select":
            c, t, f = (self._render_expr(a, plates) for a in expr.args)
            plate_dims = {d for _, d in plates}
            out_dims = [d for d in self._expr_dims(expr) if d not in plate_dims]
            then_dims = [d for d in self._expr_dims(expr.args[1]) if d not in plate_dims]
            if out_dims and not then_dims:
                t = t * ones(*out_dims)
            return select(c, t, f)
        if op == "diag":
            arg = expr.args[0]
            return diag(self._render_along(arg, -1, plates))
        if op == "matmul":
            lhs, rhs = expr.args
            ld, rd = self._expr_dims(lhs), self._expr_dims(rhs)
            left = self._render_along(lhs, -1, plates)
            right = self._render_along(rhs, 0 if len(rd) == 1 else -2, plates)
            if len(rd) == 2:
                # Keep both dims of 2D rhs whole if contracting
                right = self._render_expr(
                    rhs, tuple(p for p in plates if p[1] not in rd)
                )
            return left @ right
        if op in ("softmax", "sum", "log_sum_exp"):
            inner = self._render_along(expr.args[0], -1, plates)
            return Expr(f"{op}({inner.render()})")
        _BIN_STR = {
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
        if op in _BIN_STR:
            return _BIN_STR[op](
                self._render_expr(expr.args[0], plates),
                self._render_expr(expr.args[1], plates),
            )
        # Standard unary functions (`exp`, `log`, `sigmoid`, `softplus`, `logit`, `sqrt`, ...)
        inner = self._render_expr(expr.args[0], plates)
        return Expr(f"{op}({inner.render()})")

    def _expr_dims(self, expr: Any) -> tuple[str, ...]:
        if not isinstance(expr, _SymExpr):
            return ()
        if expr.op == "ref":
            return self.var_dims.get(str(expr.name), ())
        if expr.op == "diag":
            if expr.dims:
                return expr.dims * 2
            d = self._expr_dims(expr.args[0])
            return (*d, *d[-1:])
        if expr.op == "index":
            base, *elems = expr.args
            base_dims = self._expr_dims(base)
            out: list[str] = []
            for pos, dim in enumerate(base_dims):
                elem = elems[pos] if pos < len(elems) else slice(None)
                new = (dim,) if elem == slice(None) else self._expr_dims(elem)
                out += [d for d in new if elem == slice(None) or d not in out]
            return tuple(out)
        if expr.op == "matmul":
            ld, rd = self._expr_dims(expr.args[0]), self._expr_dims(expr.args[1])
            return (*ld[:-1], *rd[1:])
        if expr.op in ("sum", "log_sum_exp"):
            d = self._expr_dims(expr.args[0])
            return d[:-1]
        ds = [self._expr_dims(a) for a in expr.args]
        longest = max(ds, key=len, default=())
        extra = [d for sub in ds for d in sub if d not in longest]
        return (*longest, *dict.fromkeys(extra))

    def _render_along(
        self, expr: Any, axis: int, plates: tuple[tuple[str, str], ...]
    ) -> Expr:
        dims = self._expr_dims(expr)
        if not dims:
            return self._render_expr(expr, plates)
        dim = dims[axis]
        if dims.count(dim) == 1 or all(d != dim for _, d in plates):
            return self._render_expr(expr, tuple(p for p in plates if p[1] != dim))
        raise UnsupportedNumPyroModelError(
            f"ambiguous repeated dimension {dim!r} in expression"
        )

    def _render_indexed(
        self,
        base: Expr,
        dims: tuple[str, ...],
        elems: list[Any],
        plates: tuple[tuple[str, str], ...],
    ) -> Expr:
        free_plates = list(plates)
        out: list[Any] = []
        skipped = False
        for pos, dim in enumerate(dims):
            elem = elems[pos] if pos < len(elems) else slice(None)
            if elem == slice(None):
                found = [p for p in free_plates if p[1] == dim]
                if not found:
                    skipped = True
                    continue
                free_plates.remove(found[0])
                elem_out: Any = Expr(found[0][0])
            else:
                elem_out = self._render_expr(elem, plates)
            if skipped:
                raise UnsupportedNumPyroModelError(
                    f"`.num` cannot index dim {dim!r} of `{base.render()}` while keeping an earlier dim whole"
                )
            out.append(elem_out)
        return base[tuple(out)] if out else base

    def _render_vector_param(
        self, node: _Node, event_dim: str, plates: tuple[tuple[str, str], ...]
    ) -> Expr:
        if _is_op(node.expr, "const_array"):
            node = self._lift_const_array(node, (event_dim,))
        if node.shape == () or (len(node.dims) == 0):
            c = _constant_scalar(node.const_val)
            if c == 0:
                return zeros(event_dim)
            if c == 1:
                return ones(event_dim)
            return self._render_expr(node.expr, plates) * ones(event_dim)
        if node.dims[-1] is None:
            c = _constant_scalar(node.const_val)
            if c is not None:
                if c == 0:
                    return zeros(event_dim)
                if c == 1:
                    return ones(event_dim)
                return literal(c) * ones(event_dim)
            node = self._lift_const_array(node, (*_named_dims(node.dims[:-1]), event_dim))
        return self._render_along(node.expr, -1, plates)

    # ---------------------------------------------------- Main translation driver

    def translate(self) -> ModelBuilder:
        self._pass1_discover()
        closed_jaxpr = self._pass2_capture_jaxpr()
        data_in_dims, latent_in_dims = self._assign_site_and_data_dims()
        out_nodes = self._interpret_jaxpr(closed_jaxpr, data_in_dims, latent_in_dims)

        # Ensure no gather-only narrowing cast escaped directly to any site output!
        for out_n in out_nodes:
            if out_n.gather_only_cast_error is not None:
                raise UnsupportedNumPyroModelError(out_n.gather_only_cast_error)

        # Register deterministic sites & validate/build distribution sites
        det_order: list[str] = []
        det_read_by: set[str] = set()
        rendered_stmts_plan: list[tuple[str, Any]] = []

        # Map latent site_by_num_name so positivity/cholesky checks work during emission
        for site in self.sites:
            if site.kind == "latent":
                self.site_by_num_name[self.name_map[site.raw_name]] = site

        for site in self.sites:
            if site.kind == "deterministic":
                num_name = _sanitize_ident(site.raw_name, self.used_idents, prefix="det_")
                self.name_map[site.raw_name] = num_name
                node = out_nodes[site.out_indices["value"]]
                # Lift constant arrays if deterministic is a constant array
                if _is_op(node.expr, "const_array"):
                    node = self._lift_const_array(node)
                # Ensure dims match plates if any
                self.var_dims[num_name] = _named_dims(node.dims)
                self.det_nodes[num_name] = node
                det_order.append(num_name)
                rendered_stmts_plan.append(("deterministic", num_name))
            elif site.kind == "latent":
                num_name = self.name_map[site.raw_name]
                rendered_stmts_plan.append(("latent", (site, num_name)))
            elif site.kind == "observed":
                obs_num_name = self.name_map[site.raw_name]
                # Ensure observed value does not depend on any latent variable
                obs_node = out_nodes[site.out_indices["__obs__"]]
                obs_refs = set(_sym_refs(obs_node.expr))
                if obs_refs & self.latent_num_names:
                    raise UnsupportedNumPyroModelError(
                        f"observed site {site.raw_name!r}: obs= depends on latent variables "
                        f"{sorted(obs_refs & self.latent_num_names)}"
                    )
                rendered_stmts_plan.append(("observed", (site, obs_num_name)))
            elif site.kind == "factor":
                rendered_stmts_plan.append(("factor", site))

        # Check all site parameter nodes and lift any constant arrays cleanly BEFORE declaring dims/data
        prepared_sites: dict[
            int,
            tuple[
                str,
                list[_Node],
                tuple[_Node | None, _Node | None] | None,
                TypeSpec | None,
                tuple[str, ...],
                tuple[str, ...],
            ],
        ] = {}
        prepared_factors: dict[int, tuple[_Node, tuple[str, ...], list[str]]] = {}

        for idx_s, site in enumerate(self.sites):
            if site.kind in ("latent", "observed"):
                num_name = self.name_map[site.raw_name]
                site_dims = self.var_dims[num_name]
                (
                    num_family,
                    param_nodes,
                    trunc_nodes,
                    support_ty,
                    batch_dims,
                    event_dims,
                    used_refs,
                ) = self._build_site_dist(site, site_dims, out_nodes)
                det_read_by |= used_refs
                prepared_sites[idx_s] = (
                    num_family,
                    param_nodes,
                    trunc_nodes,
                    support_ty,
                    batch_dims,
                    event_dims,
                )
            elif site.kind == "factor":
                lf_node = out_nodes[site.out_indices["log_factor"]]
                if _is_op(lf_node.expr, "const_array"):
                    lf_node = self._lift_const_array(lf_node)
                plate_dims = tuple(
                    self._get_or_create_dim(p.name, p.size) for p in site.plates
                )
                lf_named = _named_dims(lf_node.dims)
                if len(lf_node.shape) > 0 and len(lf_named) != len(lf_node.shape):
                    raise UnsupportedNumPyroModelError(
                        f"factor {site.raw_name!r}: non-scalar log_factor has unnamed axes"
                    )
                refs = set(_sym_refs(lf_node.expr))
                det_read_by |= refs
                scope_latents = sorted(self._transitive_latent_refs(lf_node.expr))
                prepared_factors[idx_s] = (lf_node, plate_dims, scope_latents)

        # Also propagate deterministic reads transitively
        for dname in det_order:
            det_read_by |= set(_sym_refs(self.det_nodes[dname].expr))

        # Canonicalize all dim aliases (from unified anon dims) before checking/emitting!
        for vname in list(self.var_dims):
            self.var_dims[vname] = self._resolve_dims(self.var_dims[vname])
        for dname in list(self.index_of):
            self.index_of[dname] = str(self._resolve_dim(self.index_of[dname]))
        self.seq_dims = {str(self._resolve_dim(d)) for d in self.seq_dims}
        for node in out_nodes:
            node.dims = tuple(self._resolve_dim(d) for d in node.dims)
        for dname, dnode in self.det_nodes.items():
            dnode.dims = tuple(self._resolve_dim(d) for d in dnode.dims)

        # Resolve any dim aliases embedded in prepared_sites support types (e.g. CholCorr/Real[ev])
        for idx_s, site in enumerate(self.sites):
            if site.kind in ("latent", "observed") and idx_s in prepared_sites:
                num_family, param_nodes, trunc_nodes, support_ty, batch_dims, event_dims = (
                    prepared_sites[idx_s]
                )
                event_dims = self._resolve_dims(event_dims)
                batch_dims = self._resolve_dims(batch_dims)
                for pn in param_nodes:
                    pn.dims = tuple(self._resolve_dim(d) for d in pn.dims)
                if trunc_nodes is not None:
                    for tn in trunc_nodes:
                        if tn is not None:
                            tn.dims = tuple(self._resolve_dim(d) for d in tn.dims)
                if site.kind == "latent" and support_ty is not None and event_dims:
                    if num_family == "dirichlet":
                        support_ty = Simplex(event_dims[0])
                    elif num_family == "lkj_corr_chol":
                        support_ty = CholCorr(event_dims[0])
                    else:
                        support_ty = Real[event_dims]
                prepared_sites[idx_s] = (
                    num_family,
                    param_nodes,
                    trunc_nodes,
                    support_ty,
                    batch_dims,
                    event_dims,
                )

        # Active canonical dims (drop merged anon aliases)
        active_dims = {
            d: sz for d, sz in self.dim_sizes.items() if d not in self.dim_aliases
        }

        # 1. Emit dimensions (in declaration order)
        for dim_name in active_dims:
            if dim_name in self.seq_dims:
                self.out.dim_seq(dim_name)
            else:
                self.out.dim_set(dim_name)

        # 2. Emit data parameters (and populate extracted_data!)
        self.extracted_data = {"dims": dict(active_dims)}
        for data_name, ty in self.data_types.items():
            dims = self.var_dims.get(data_name, ())
            final_ty = Index(self.index_of[data_name]) if data_name in self.index_of else ty
            self.out.data(data_name, final_ty[dims] if dims else final_ty)
            if data_name in self.raw_data_arrays:
                is_int = final_ty == Int or data_name in self.index_of or final_ty == Bool
                self.extracted_data[data_name] = _to_json_data(
                    self.raw_data_arrays[data_name], is_int=is_int
                )

        # 3. Emit statements in topological execution order
        emits: list[str] = []
        for idx_s, site in enumerate(self.sites):
            if site.kind == "deterministic":
                num_name = self.name_map[site.raw_name]
                if num_name in det_read_by:
                    self.out.bind(num_name, self._render_expr(self.det_nodes[num_name].expr, ()))
                else:
                    emits.append(num_name)
            elif site.kind == "latent":
                num_name = self.name_map[site.raw_name]
                num_family, param_nodes, trunc_nodes, support_ty, batch_dims, event_dims = (
                    prepared_sites[idx_s]
                )
                plates = self._plates_for(batch_dims)
                with ExitStack() as stack:
                    index = tuple(
                        stack.enter_context(self.out.plate(v, d)) for v, d in plates
                    )
                    dist_rendered = self._render_prepared_dist(
                        num_family, param_nodes, trunc_nodes, event_dims, plates
                    )
                    self.out.rv(num_name, dist_rendered, support=support_ty, index=index or None)
            elif site.kind == "observed":
                obs_num_name = self.name_map[site.raw_name]
                num_family, param_nodes, trunc_nodes, _, batch_dims, event_dims = (
                    prepared_sites[idx_s]
                )
                plates = self._plates_for(batch_dims)
                with ExitStack() as stack:
                    for v, d in plates:
                        stack.enter_context(self.out.plate(v, d))
                    target = self._render_expr(_SymExpr("ref", name=obs_num_name), plates)
                    dist_rendered = self._render_prepared_dist(
                        num_family, param_nodes, trunc_nodes, event_dims, plates
                    )
                    self.out.observe(target, dist_rendered)
            elif site.kind == "factor":
                lf_node, plate_dims, scope_latents = prepared_factors[idx_s]
                lf_named = _named_dims(lf_node.dims)
                # In NumPyro, `numpyro.factor("f", val)` sums `val` over all axes.
                # Emit inside plate if `lf_named` matches `plate_dims`, else wrap in `sum(...)`.
                if lf_named and lf_named == plate_dims:
                    plates = self._plates_for(plate_dims)
                    with ExitStack() as stack:
                        for v, d in plates:
                            stack.enter_context(self.out.plate(v, d))
                        body = self._render_expr(lf_node.expr, plates)
                        self._emit_potential(scope_latents, body)
                elif lf_named:
                    plates = self._plates_for(lf_named)
                    with ExitStack() as stack:
                        for v, d in plates:
                            stack.enter_context(self.out.plate(v, d))
                        body = self._render_expr(lf_node.expr, plates)
                        self._emit_potential(scope_latents, body)
                elif plate_dims:
                    # Scalar factor inside a plate: repeated once per plate element!
                    plates = self._plates_for(plate_dims)
                    with ExitStack() as stack:
                        for v, d in plates:
                            stack.enter_context(self.out.plate(v, d))
                        body = self._render_expr(lf_node.expr, plates)
                        self._emit_potential(scope_latents, body)
                else:
                    body = self._render_expr(lf_node.expr, ())
                    self._emit_potential(scope_latents, body)

        for dname in emits:
            self.out.emit(dname, self._render_expr(self.det_nodes[dname].expr, ()))

        # Attach metadata on ModelBuilder
        self.out.extracted_data = self.extracted_data  # type: ignore[attr-defined]
        self.out.name_map = dict(self.name_map)  # type: ignore[attr-defined]
        self.out.param_names_map = dict(self.param_names_map)  # type: ignore[attr-defined]
        return self.out

    def _emit_potential(self, scope: list[str], expr: Expr) -> None:
        self.out._stack[-1].append(f"potential({', '.join(scope)}) += {expr.render()}")

    def _transitive_latent_refs(self, expr: Any) -> set[str]:
        out: set[str] = set()
        seen: set[str] = set()
        stack = list(_sym_refs(expr))
        while stack:
            n = stack.pop()
            if n in seen:
                continue
            seen.add(n)
            if n in self.latent_num_names:
                out.add(n)
            elif n in self.det_nodes:
                stack.extend(_sym_refs(self.det_nodes[n].expr))
        return out

    def _prepare_param_nodes(
        self,
        site: _CapturedSite,
        site_dims: tuple[str, ...],
        out_nodes: list[_Node],
    ) -> tuple[str, list[_Node], tuple[_Node | None, _Node | None] | None]:
        np = self.np
        assert site.dist_info is not None
        cd = site.dist_info
        spec = _NUM_DISTS[cd.num_family]
        batch_dims = site_dims[: len(site_dims) - spec.event_rank]
        event_dims = site_dims[len(site_dims) - spec.event_rank :]

        param_nodes = [out_nodes[site.out_indices[k]] for k in cd.param_keys]

        # Handle NegativeBinomial2 `mean = concentration / (concentration / mu)` simplification
        num_family = cd.num_family
        if cd.nb_mode == "mean":
            mean_node, conc_node = param_nodes
            # NumPyro NegativeBinomial2 stores rate = concentration / mean, so fn.mean = conc / (conc / mu)
            if (
                _is_op(mean_node.expr, "div")
                and mean_node.expr.args[0] == conc_node.expr
                and _is_op(mean_node.expr.args[1], "div")
                and mean_node.expr.args[1].args[0] == conc_node.expr
            ):
                param_nodes[0] = _Node(
                    expr=mean_node.expr.args[1].args[1],
                    shape=mean_node.shape,
                    dims=mean_node.dims,
                    dtype=mean_node.dtype,
                    const_val=mean_node.const_val,
                )
        elif cd.nb_mode == "probs":
            r_node, p_node = param_nodes
            # Check strict interior on ALL elements of constant p (scalar or array!)
            if p_node.const_val is not None:
                p_arr = np.asarray(p_node.const_val, dtype=np.float64)
                if not np.all(np.isfinite(p_arr) & (p_arr > 0.0) & (p_arr < 1.0)):
                    raise UnsupportedNumPyroModelError(
                        f"site {site.raw_name!r}: NegativeBinomialProbs requires 0 < probs < 1 "
                        f"for every element, got {p_arr.tolist()}"
                    )
            # mean = r * p / (1 - p)
            mean_expr = _SymExpr("div", (_SymExpr("mul", (r_node.expr, p_node.expr)), _SymExpr("sub", (1, p_node.expr))))
            mean_cval = (
                r_node.const_val * p_node.const_val / (1.0 - p_node.const_val)
                if r_node.const_val is not None and p_node.const_val is not None
                else None
            )
            mean_node = _Node(
                expr=mean_expr,
                shape=p_node.shape if len(p_node.shape) >= len(r_node.shape) else r_node.shape,
                dims=p_node.dims if len(p_node.dims) >= len(r_node.dims) else r_node.dims,
                dtype=np.dtype(np.float64),
                const_val=mean_cval,
            )
            param_nodes = [mean_node, r_node]
            num_family = "neg_binomial_2"
        elif cd.nb_mode == "logits":
            r_node, logits_node = param_nodes
            # mean = r * exp(logits) -> eta = log(r) + logits
            eta_expr = _SymExpr("add", (_SymExpr("log", (r_node.expr,)), logits_node.expr))
            eta_cval = (
                np.log(r_node.const_val) + logits_node.const_val
                if r_node.const_val is not None and logits_node.const_val is not None
                else None
            )
            eta_node = _Node(
                expr=eta_expr,
                shape=logits_node.shape if len(logits_node.shape) >= len(r_node.shape) else r_node.shape,
                dims=logits_node.dims if len(logits_node.dims) >= len(r_node.dims) else r_node.dims,
                dtype=np.dtype(np.float64),
                const_val=eta_cval,
            )
            param_nodes = [eta_node, r_node]
            num_family = "neg_binomial_2_log"

        # Handle exact AffineTransform folding
        if cd.affine_loc_key is not None and cd.affine_scale_key is not None:
            a_node = out_nodes[site.out_indices[cd.affine_loc_key]]
            b_node = out_nodes[site.out_indices[cd.affine_scale_key]]
            if not self._is_positive_node(b_node):
                raise UnsupportedNumPyroModelError(
                    f"site {site.raw_name!r}: AffineTransform scale must be proven strictly positive"
                )
            a_c = _constant_scalar(a_node.const_val)
            b_c = _constant_scalar(b_node.const_val)

            def mul_expr(x: Any, y: Any) -> Any:
                return _SymExpr("mul", (x, y))

            def add_expr(x: Any, y: Any) -> Any:
                return _SymExpr("add", (x, y))

            if num_family in ("normal", "cauchy", "laplace"):
                loc_n, sc_n = param_nodes
                new_loc = _Node(
                    add_expr(a_node.expr, mul_expr(b_node.expr, loc_n.expr)),
                    loc_n.shape,
                    loc_n.dims,
                    np.dtype(np.float64),
                    a_node.const_val + b_node.const_val * loc_n.const_val
                    if a_node.const_val is not None and b_node.const_val is not None and loc_n.const_val is not None
                    else None,
                )
                new_sc = _Node(
                    mul_expr(b_node.expr, sc_n.expr),
                    sc_n.shape,
                    sc_n.dims,
                    np.dtype(np.float64),
                    b_node.const_val * sc_n.const_val
                    if b_node.const_val is not None and sc_n.const_val is not None
                    else None,
                )
                param_nodes = [new_loc, new_sc]
            elif num_family == "student_t":
                df_n, loc_n, sc_n = param_nodes
                new_loc = _Node(
                    add_expr(a_node.expr, mul_expr(b_node.expr, loc_n.expr)),
                    loc_n.shape,
                    loc_n.dims,
                    np.dtype(np.float64),
                )
                new_sc = _Node(
                    mul_expr(b_node.expr, sc_n.expr),
                    sc_n.shape,
                    sc_n.dims,
                    np.dtype(np.float64),
                )
                param_nodes = [df_n, new_loc, new_sc]
            elif num_family == "uniform":
                lo_n, hi_n = param_nodes
                new_lo = _Node(
                    add_expr(a_node.expr, mul_expr(b_node.expr, lo_n.expr)),
                    lo_n.shape,
                    lo_n.dims,
                    np.dtype(np.float64),
                    a_node.const_val + b_node.const_val * lo_n.const_val
                    if a_node.const_val is not None and b_node.const_val is not None and lo_n.const_val is not None
                    else None,
                )
                new_hi = _Node(
                    add_expr(a_node.expr, mul_expr(b_node.expr, hi_n.expr)),
                    hi_n.shape,
                    hi_n.dims,
                    np.dtype(np.float64),
                    a_node.const_val + b_node.const_val * hi_n.const_val
                    if a_node.const_val is not None and b_node.const_val is not None and hi_n.const_val is not None
                    else None,
                )
                param_nodes = [new_lo, new_hi]
            elif num_family in ("half_normal", "half_cauchy", "exponential"):
                if a_c is None or float(a_c) != 0.0:
                    raise UnsupportedNumPyroModelError(
                        f"site {site.raw_name!r}: AffineTransform with non-zero loc on {num_family!r} "
                        "shifts support away from 0 and is not supported"
                    )
                p0 = param_nodes[0]
                if num_family == "exponential":
                    new_rate = _Node(
                        _SymExpr("div", (p0.expr, b_node.expr)),
                        p0.shape,
                        p0.dims,
                        np.dtype(np.float64),
                        p0.const_val / b_node.const_val
                        if p0.const_val is not None and b_node.const_val is not None
                        else None,
                    )
                    param_nodes = [new_rate]
                else:
                    new_sc = _Node(
                        mul_expr(b_node.expr, p0.expr),
                        p0.shape,
                        p0.dims,
                        np.dtype(np.float64),
                        b_node.const_val * p0.const_val
                        if b_node.const_val is not None and p0.const_val is not None
                        else None,
                    )
                    param_nodes = [new_sc]

        # Lift any remaining non-uniform constant arrays in distribution parameters cleanly
        lifted_params: list[_Node] = []
        for p_idx, pnode in enumerate(param_nodes):
            if _is_op(pnode.expr, "const_array"):
                if spec.event_rank == 1 and p_idx == 0:
                    pnode = self._lift_const_array(pnode, event_dims)
                elif spec.event_rank == 1 and p_idx == 1 and len(pnode.shape) == 2:
                    pnode = self._lift_const_array(pnode, event_dims * 2)
                elif len(pnode.shape) == len(batch_dims):
                    pnode = self._lift_const_array(pnode, batch_dims)
                elif num_family in ("categorical", "categorical_logit"):
                    if len(pnode.shape) == 1:
                        k_dim = self._create_anon_dim(f"{site.raw_name}_cat", pnode.shape[0])
                        pnode = self._lift_const_array(pnode, (k_dim,))
                    elif len(pnode.shape) == len(batch_dims) + 1:
                        k_dim = self._create_anon_dim(f"{site.raw_name}_cat", pnode.shape[-1])
                        pnode = self._lift_const_array(pnode, (*batch_dims, k_dim))
                    else:
                        pnode = self._lift_const_array(pnode)
                else:
                    pnode = self._lift_const_array(pnode)
            lifted_params.append(pnode)
        param_nodes = lifted_params

        # Validate Cholesky factor for mv_normal_chol
        if num_family == "mv_normal_chol":
            chol_node = param_nodes[1]
            if not self._is_proven_cholesky(chol_node):
                raise UnsupportedNumPyroModelError(
                    f"site {site.raw_name!r}: MultivariateNormal(scale_tril=...) requires a "
                    "proven lower-triangular Cholesky factor with positive diagonal "
                    "(LKJCholesky, diag(positive) @ LKJCholesky, or verified constant lower-triangular matrix)"
                )

        # Validate Categorical last axis has a named dim
        if num_family in ("categorical", "categorical_logit"):
            p0 = param_nodes[0]
            if not p0.dims or p0.dims[-1] is None:
                # If uniform constant array e.g. [0.5, 0.5], raise (just like from_pymc)
                if p0.const_val is not None and p0.const_val.ndim == 1:
                    k_dim = self._create_anon_dim(f"{site.raw_name}_cat", p0.const_val.shape[0])
                    # Lift uniform constant vector as data so Categorical([0.5, 0.5]) works cleanly!
                    p0_lifted = _Node(
                        expr=_SymExpr("const_array"),
                        shape=p0.shape,
                        dims=p0.dims,
                        dtype=p0.dtype,
                        const_val=p0.const_val,
                    )
                    param_nodes[0] = self._lift_const_array(p0_lifted, (k_dim,))
                else:
                    raise UnsupportedNumPyroModelError(
                        f"site {site.raw_name!r}: Categorical probabilities/logits require a named last dimension"
                    )

        # Link upgrade (Poisson(exp(eta)) -> poisson_log(eta), Bernoulli(sigmoid(eta)) -> bernoulli_logit(eta), etc.)
        if num_family in _LINK_UPGRADE:
            inv_link, pos, link_fam = _LINK_UPGRADE[num_family]
            if _is_op(param_nodes[pos].expr, inv_link):
                num_family = link_fam
                inner_expr = param_nodes[pos].expr.args[0]
                param_nodes[pos] = _Node(
                    expr=inner_expr,
                    shape=param_nodes[pos].shape,
                    dims=param_nodes[pos].dims,
                    dtype=param_nodes[pos].dtype,
                )

        # Strict interior support boundary checks on ALL elements of constant parameters
        # (both scalar constants AND uniform/nonuniform constant arrays!).
        if num_family in _OPEN_RANGE_PARAM:
            pos, upper = _OPEN_RANGE_PARAM[num_family]
            cval = param_nodes[pos].const_val
            if cval is not None:
                arr_c = np.asarray(cval, dtype=np.float64)
                if not np.all(np.isfinite(arr_c) & (arr_c > 0.0) & (arr_c < upper)):
                    raise UnsupportedNumPyroModelError(
                        f"site {site.raw_name!r}: `{num_family}` requires strict interior "
                        f"parameter in (0, {upper}) for every element, got {arr_c.tolist()}"
                    )
        if num_family in ("binomial", "binomial_logit"):
            n_cval = param_nodes[0].const_val
            if n_cval is not None:
                n_arr = np.asarray(n_cval, dtype=np.float64)
                if not np.all(np.isfinite(n_arr) & (n_arr >= 0.0) & (n_arr == np.floor(n_arr))):
                    raise UnsupportedNumPyroModelError(
                        f"site {site.raw_name!r}: `{num_family}` requires non-negative integer "
                        f"total_count, got {n_arr.tolist()}"
                    )
        if num_family == "categorical":
            p_cval = param_nodes[0].const_val
            if p_cval is not None:
                p_arr = np.asarray(p_cval, dtype=np.float64)
                if not np.all(np.isfinite(p_arr) & (p_arr > 0.0)):
                    raise UnsupportedNumPyroModelError(
                        f"site {site.raw_name!r}: `categorical` requires strictly positive "
                        f"probabilities (0 < p) for every category, got {p_arr.tolist()}"
                    )
                sums = np.sum(p_arr, axis=-1)
                if not np.all(np.abs(sums - 1.0) <= 1e-6):
                    raise UnsupportedNumPyroModelError(
                        f"site {site.raw_name!r}: `categorical` probabilities must sum to 1"
                    )
        if num_family == "uniform":
            lo_cv, hi_cv = param_nodes[0].const_val, param_nodes[1].const_val
            if lo_cv is not None and hi_cv is not None:
                lo_a = np.asarray(lo_cv, dtype=np.float64)
                hi_a = np.asarray(hi_cv, dtype=np.float64)
                if not np.all(np.isfinite(lo_a) & np.isfinite(hi_a) & (lo_a < hi_a)):
                    raise UnsupportedNumPyroModelError(
                        f"site {site.raw_name!r}: Uniform requires low < high for every element, "
                        f"got low={lo_a.tolist()}, high={hi_a.tolist()}"
                    )
        if num_family in ("normal", "half_normal", "cauchy", "half_cauchy", "laplace", "log_normal"):
            sc_idx = 0 if num_family in ("half_normal", "half_cauchy") else 1
            sc_cv = param_nodes[sc_idx].const_val
            if sc_cv is not None:
                sc_a = np.asarray(sc_cv, dtype=np.float64)
                if not np.all(np.isfinite(sc_a) & (sc_a > 0.0)):
                    raise UnsupportedNumPyroModelError(
                        f"site {site.raw_name!r}: `{num_family}` requires positive scale for every "
                        f"element, got {sc_a.tolist()}"
                    )
        if num_family in (
            "exponential",
            "gamma",
            "inv_gamma",
            "beta",
            "weibull",
            "student_t",
            "dirichlet",
            "lkj_corr_chol",
            "neg_binomial_2",
            "neg_binomial_2_log",
        ):
            for p_i, pn in enumerate(param_nodes):
                if num_family == "student_t" and p_i == 1:
                    continue  # loc can be any real
                if num_family == "neg_binomial_2_log" and p_i == 0:
                    continue  # log-mean eta can be any real
                pcv = pn.const_val
                if pcv is not None:
                    pa = np.asarray(pcv, dtype=np.float64)
                    if not np.all(np.isfinite(pa) & (pa > 0.0)):
                        raise UnsupportedNumPyroModelError(
                            f"site {site.raw_name!r}: `{num_family}` requires strictly positive "
                            f"parameter for every element, got {pa.tolist()}"
                        )

        # Truncation bounds
        trunc_nodes: tuple[_Node | None, _Node | None] | None = None
        if cd.trunc_low_key is not None or cd.trunc_high_key is not None:
            lo_n = out_nodes[site.out_indices[cd.trunc_low_key]] if cd.trunc_low_key else None
            hi_n = out_nodes[site.out_indices[cd.trunc_high_key]] if cd.trunc_high_key else None
            lo_c = _constant_scalar(lo_n.const_val) if lo_n is not None else None
            hi_c = _constant_scalar(hi_n.const_val) if hi_n is not None else None
            if lo_c is not None and math.isinf(float(lo_c)) and float(lo_c) < 0:
                lo_n = None
                lo_c = None
            if hi_c is not None and math.isinf(float(hi_c)) and float(hi_c) > 0:
                hi_n = None
                hi_c = None
            if lo_n is not None and hi_n is not None and lo_n.const_val is not None and hi_n.const_val is not None:
                lo_a = np.asarray(lo_n.const_val, dtype=np.float64)
                hi_a = np.asarray(hi_n.const_val, dtype=np.float64)
                if not np.all(lo_a < hi_a):
                    raise UnsupportedNumPyroModelError(
                        f"site {site.raw_name!r}: truncation requires low < high for every element, "
                        f"got low={lo_a.tolist()}, high={hi_a.tolist()}"
                    )
            if lo_n is not None or hi_n is not None:
                trunc_nodes = (lo_n, hi_n)

        return num_family, param_nodes, trunc_nodes

    def _build_site_dist(
        self,
        site: _CapturedSite,
        site_dims: tuple[str, ...],
        out_nodes: list[_Node],
    ) -> tuple[
        str,
        list[_Node],
        tuple[_Node | None, _Node | None] | None,
        TypeSpec | None,
        tuple[str, ...],
        tuple[str, ...],
        set[str],
    ]:
        assert site.dist_info is not None
        num_family, param_nodes, trunc_nodes = self._prepare_param_nodes(site, site_dims, out_nodes)
        spec = _NUM_DISTS[num_family]
        batch_dims = site_dims[: len(site_dims) - spec.event_rank]
        event_dims = site_dims[len(site_dims) - spec.event_rank :]

        # Validate parameter dims align with site batch_dims
        for p_idx, pnode in enumerate(param_nodes):
            p_named = tuple(str(self._resolve_dim(d)) for d in _named_dims(pnode.dims))
            if spec.event_rank > 0:
                if p_idx == 1 and spec.event_rank == 1 and len(p_named) >= 2:
                    p_batch = p_named[:-2]
                    mat_ev = p_named[-2:]
                    u0 = self._try_unify_dims(mat_ev[0], event_dims[0])
                    u1 = self._try_unify_dims(mat_ev[1], event_dims[0])
                    if u0 is None or u1 is None:
                        raise UnsupportedNumPyroModelError(
                            f"site {site.raw_name!r}: matrix parameter dims {p_named} "
                            f"do not match event dims {event_dims * 2}"
                        )
                else:
                    p_batch = p_named[: max(0, len(p_named) - spec.event_rank)]
                    if p_named and spec.event_rank == 1:
                        if self._try_unify_dims(p_named[-1], event_dims[0]) is None:
                            raise UnsupportedNumPyroModelError(
                                f"site {site.raw_name!r}: vector parameter dims {p_named} "
                                f"do not match event dims {event_dims}"
                            )
            elif num_family in ("categorical", "categorical_logit"):
                p_batch = p_named[:-1]
            else:
                p_batch = p_named
            resolved_batch = self._resolve_dims(batch_dims)
            for d in p_batch:
                if d not in resolved_batch:
                    raise UnsupportedNumPyroModelError(
                        f"site {site.raw_name!r}: parameter dim {d!r} is not in site batch dims {resolved_batch}"
                    )

        # Support type for latent variables
        support_ty: TypeSpec | None = None
        if site.kind == "latent":
            if num_family == "dirichlet":
                support_ty = Simplex(event_dims[0])
            elif num_family == "lkj_corr_chol":
                support_ty = CholCorr(event_dims[0])
            elif event_dims:
                support_ty = Real[event_dims]
            elif trunc_nodes is not None:
                lo_n, hi_n = trunc_nodes
                if lo_n is not None and hi_n is not None:
                    support_ty = Interval(self._render_expr(lo_n.expr, ()), self._render_expr(hi_n.expr, ()))
                elif lo_n is not None:
                    support_ty = Lower(self._render_expr(lo_n.expr, ()))
                elif hi_n is not None:
                    support_ty = Upper(self._render_expr(hi_n.expr, ()))
            elif num_family == "uniform":
                support_ty = None  # `.num` infers interval(lo, hi) from uniform(lo, hi)
            else:
                support_ty = spec.support

        used_refs: set[str] = set()
        for pn in param_nodes:
            used_refs |= set(_sym_refs(pn.expr))
        if trunc_nodes is not None:
            for tn in trunc_nodes:
                if tn is not None:
                    used_refs |= set(_sym_refs(tn.expr))

        return (
            num_family,
            param_nodes,
            trunc_nodes,
            support_ty,
            batch_dims,
            event_dims,
            used_refs,
        )

    def _render_prepared_dist(
        self,
        num_family: str,
        param_nodes: list[_Node],
        trunc_nodes: tuple[_Node | None, _Node | None] | None,
        event_dims: tuple[str, ...],
        plates: tuple[tuple[str, str], ...],
    ) -> Dist:
        spec = _NUM_DISTS[num_family]

        if spec.event_rank == 1:
            rendered_args = [self._render_vector_param(param_nodes[0], event_dims[0], plates)]
            for mat_node in param_nodes[1:]:
                rendered_args.append(
                    self._render_expr(
                        mat_node.expr,
                        tuple(p for p in plates if p[1] not in event_dims),
                    )
                )
        elif num_family in ("categorical", "categorical_logit"):
            rendered_args = [self._render_along(param_nodes[0].expr, -1, plates)]
        else:
            rendered_args = [self._render_expr(pn.expr, plates) for pn in param_nodes]

        dist_obj = Dist(num_family, tuple(rendered_args))
        if trunc_nodes is not None:
            lo_n, hi_n = trunc_nodes
            lo_e = None if lo_n is None else self._render_expr(lo_n.expr, plates)
            hi_e = None if hi_n is None else self._render_expr(hi_n.expr, plates)
            dist_obj = dist_obj.trunc(lo_e, hi_e)
        return dist_obj


def lower_numpyro(
    model: Callable[..., Any],
    args: tuple[Any, ...] = (),
    kwargs: dict[str, Any] | None = None,
    *,
    name: str | None = None,
    module: str | None = None,
) -> ModelBuilder:
    """Lower a NumPyro model callable with explicit `args`, `kwargs`, `.num` `name`, and `module`.

    Returns a [`ModelBuilder`] with `.extracted_data`, `.name_map`, and `.param_names_map`
    attached. Raises `UnsupportedNumPyroModelError` if any construct cannot be preserved exactly.
    """
    if not callable(model):
        raise TypeError(
            f"from_numpyro() expects a callable NumPyro model function, got {type(model).__name__}"
        )
    return _NumPyroTranslator(
        model, tuple(args), dict(kwargs or {}), name=name, module=module
    ).translate()


def from_numpyro(model: Callable[..., Any], *args: Any, **kwargs: Any) -> ModelBuilder:
    """Translate a NumPyro model callable `model(*args, **kwargs)` into a [`ModelBuilder`].

    Preserves the exact NumPyro constrained joint log-density or raises
    [`UnsupportedNumPyroModelError`] naming the exact unsupported construct.

    The returned [`ModelBuilder`] has:
    - `.extracted_data`: `dict` ready for `builder.sample(builder.extracted_data)`
    - `.name_map`: mapping from original NumPyro site/plate/arg names to `.num` identifiers
    - `.param_names_map`: mapping from original NumPyro latent site names to `.num` parameter names
    """
    return lower_numpyro(model, args=args, kwargs=kwargs)

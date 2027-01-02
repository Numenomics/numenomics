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


_MAX_EXACT_FLOAT64_INT_I = 1 << 53
_MAX_EXACT_FLOAT64_INT = float(_MAX_EXACT_FLOAT64_INT_I)


def _validate_nonneg_exact_int_array(arr: Any, *, context: str) -> None:
    """Validate that `arr` contains exact non-negative integers in [0, 2^53] without float rounding."""
    import numpy as np

    a = np.asarray(arr)
    if np.issubdtype(a.dtype, np.integer):
        if not np.all((a >= 0) & (a <= _MAX_EXACT_FLOAT64_INT_I)):
            raise UnsupportedNumPyroModelError(
                f"{context} requires non-negative exact integer total_count in [0, 2^53], "
                f"got {a.tolist()}"
            )
        return
    if np.issubdtype(a.dtype, np.floating):
        af = np.asarray(a, dtype=np.float64)
        if not np.all(
            np.isfinite(af)
            & (af >= 0.0)
            & (af <= _MAX_EXACT_FLOAT64_INT)
            & (af == np.floor(af))
        ):
            raise UnsupportedNumPyroModelError(
                f"{context} requires non-negative exact integer total_count in [0, 2^53], "
                f"got {af.tolist()}"
            )
        return
    raise UnsupportedNumPyroModelError(
        f"{context} requires integer or integer-valued float total_count, got dtype {a.dtype}"
    )


def _to_json_data(arr: np.ndarray, *, is_int: bool = False) -> Any:
    import numpy as np

    if is_int:
        if arr.dtype.kind == "f":
            if (
                not np.all(np.isfinite(arr))
                or not np.all(arr == np.floor(arr))
                or not np.all(np.abs(arr) <= _MAX_EXACT_FLOAT64_INT)
            ):
                raise UnsupportedNumPyroModelError(
                    "integer/discrete data contains non-integer, non-finite, or out-of-range "
                    "(|x| > 2^53) float values (silent truncation/overflow is not allowed)"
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
    is_jax_index_norm_of: _Node | None = None  # passive metadata for gather/dynamic_slice wraparound
    index_norm_size: int | None = None
    gather_only_cast_error: str | None = None  # set if int64->int32 cast is valid ONLY for indexing
    dynamic_index_source: _Node | None = None  # scalar int64 source before int32 cast for dynamic_slice
    origin_array_ref: str | None = None  # data ref name for a scan element sliced from a data array
    concat_parts: tuple[_Node, ...] | None = None  # remembers gather index concatenation


def _is_op(node: Any, op: str) -> bool:
    return isinstance(node, _SymExpr) and node.op == op


def _count_ft_leaves(ft: Any) -> int:
    """Count flat leaf slots in a JAX 0.12+ `ft_in` / `ft_out` tree descriptor (`FTTuple`)."""
    if hasattr(ft, "elts"):
        return sum(_count_ft_leaves(x) for x in ft.elts)
    if isinstance(ft, (tuple, list)):
        return sum(_count_ft_leaves(x) for x in ft)
    return 1


def _sym_refs(expr: Any) -> Iterator[str]:
    if isinstance(expr, _SymExpr):
        if expr.op == "ref" and expr.name is not None:
            yield expr.name
        elif expr.op == "scan":
            # (seq_dim, t_var, carry_var, init_expr, body_expr, collect_all)
            yield from _sym_refs(expr.args[3])
            yield from _sym_refs(expr.args[4])
            return
        for a in expr.args:
            yield from _sym_refs(a)


def _cse_key(expr: Any) -> Any:
    """Return a strictly hashable canonical key (Python 3.10+ safe; never contains raw `slice`)."""
    if isinstance(expr, slice):
        return ("__slice__", expr.start, expr.stop, expr.step)
    if isinstance(expr, _SymExpr):
        return (
            "__sym__",
            expr.op,
            expr.name,
            expr.dims,
            tuple(_cse_key(a) for a in expr.args),
        )
    if isinstance(expr, tuple):
        return ("__tuple__", tuple(_cse_key(a) for a in expr))
    return expr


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
    "pareto": _DistSpec("pareto", Positive),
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
    pareto_from_affine: bool = False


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

    if isinstance(fn, dist_mod.Pareto):
        out_idx["scale"] = record_expr(fn.scale)
        out_idx["alpha"] = record_expr(fn.alpha)
        cd = _CapturedDist("pareto", ("scale", "alpha"), trunc_low_key, trunc_high_key)
        if trunc_low_key is not None or trunc_high_key is not None:
            raise UnsupportedNumPyroModelError(
                f"site {site_name!r}: truncation of 'Pareto' is not supported in .num"
            )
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
        elif (
            len(transforms) == 2
            and isinstance(transforms[0], dist_mod.transforms.ExpTransform)
            and isinstance(transforms[1], dist_mod.transforms.AffineTransform)
            and isinstance(base, dist_mod.Exponential)
        ):
            aff = transforms[1]
            if getattr(aff, "event_dim", 0) != 0:
                raise UnsupportedNumPyroModelError(
                    f"site {site_name!r}: AffineTransform with event_dim={aff.event_dim} is not supported"
                )
            loc_val = aff.loc
            if not (_is_scalar(loc_val) and float(loc_val) == 0.0):
                raise UnsupportedNumPyroModelError(
                    f"site {site_name!r}: TransformedDistribution(Exponential, [ExpTransform, AffineTransform]) "
                    "requires zero affine loc to lower to exact pareto(scale, alpha)"
                )
            out_idx["scale"] = record_expr(aff.scale)
            out_idx["alpha"] = record_expr(base.rate)
            return (
                _CapturedDist("pareto", ("scale", "alpha"), pareto_from_affine=True),
                out_idx,
                reinterpreted,
                expanded_batch,
            )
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
        self.stack_dims: set[str] = set()
        self.slice_dims: dict[tuple[str, int], str] = {}
        self.slice_index_data: dict[tuple[str, str, int, int], str] = {}
        self.repeat_plate_dims: dict[tuple[str, int], str] = {}
        self.repeat_plate_aliases: dict[str, tuple[str, str]] = {}
        self.lifted_const_cache: dict[tuple[int, tuple[int, ...], str], _Node] = {}
        self.special_jvp_ref_cache: dict[tuple[str, tuple[int, ...], str], Any] = {}
        self.hoisted_binds: list[tuple[str, Any]] = []
        self.hoist_counter = 0
        self.scan_counter = 0
        self.scan_var_dims: dict[str, tuple[str, ...]] = {}
        self.out_nodes: list[_Node] = []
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

    def _get_or_create_slice_dim(self, base_dim: str, length: int) -> str:
        resolved_base = str(self._resolve_dim(base_dim))
        key = (resolved_base, int(length))
        existing = self.slice_dims.get(key)
        if existing is not None:
            return str(self._resolve_dim(existing))
        s_dim = self._create_anon_dim(f"{resolved_base}_s{length}", int(length))
        self.slice_dims[key] = s_dim
        return s_dim

    def _lift_const_array(
        self,
        node: _Node,
        target_dims: tuple[str | None, ...] | None = None,
        *,
        force_int: bool = False,
    ) -> _Node:
        """Promote a non-uniform constant array into a `.num` data parameter."""
        if not _is_op(node.expr, "const_array"):
            return node
        assert node.const_val is not None
        arr = node.const_val
        if not _all_finite(arr):
            raise UnsupportedNumPyroModelError("constant array contains non-finite values")

        if target_dims is not None:
            if len(target_dims) != arr.ndim:
                raise UnsupportedNumPyroModelError(
                    f"constant array of shape {arr.shape} does not match dims {target_dims}"
                )
            for d, sz in zip(target_dims, arr.shape):
                if d is not None:
                    rd = str(self._resolve_dim(d))
                    if self.dim_sizes[rd] != sz:
                        raise UnsupportedNumPyroModelError(
                            f"constant array axis size {sz} does not match dim {rd!r} "
                            f"(size {self.dim_sizes[rd]})"
                        )

        # Reuse cached lifted data parameter for the exact same array object when dims unify cleanly
        cache_key = (id(arr), arr.shape, str(arr.dtype))
        cached = self.lifted_const_cache.get(cache_key)
        if cached is not None and cached.const_val is arr:
            cached_name = str(cached.expr.name)
            cached_dims = self._resolve_dims(tuple(str(d) for d in cached.dims))
            if target_dims is None:
                if force_int:
                    self.data_types[cached_name] = Int
                return _Node(
                    expr=cached.expr,
                    shape=cached.shape,
                    dims=cached_dims,
                    dtype=cached.dtype,
                    const_val=arr,
                )
            # Check if every non-None target dim unifies with cached_dims
            can_reuse = True
            for cd, td in zip(cached_dims, target_dims):
                if td is not None:
                    r_cd = str(self._resolve_dim(cd))
                    r_td = str(self._resolve_dim(td))
                    if r_cd != r_td and (
                        self.dim_sizes[r_cd] != self.dim_sizes[r_td]
                        or (r_cd in self.plate_dim_names and r_td in self.plate_dim_names)
                    ):
                        can_reuse = False
                        break
            if can_reuse:
                unified_dims: list[str] = []
                for cd, td in zip(cached_dims, target_dims):
                    if td is not None:
                        u = self._try_unify_dims(cd, td)
                        assert u is not None
                        unified_dims.append(u)
                    else:
                        unified_dims.append(str(self._resolve_dim(cd)))
                if force_int:
                    self.data_types[cached_name] = Int
                return _Node(
                    expr=cached.expr,
                    shape=cached.shape,
                    dims=tuple(unified_dims),
                    dtype=cached.dtype,
                    const_val=arr,
                )

        self.const_counter += 1
        num_name = _sanitize_ident(f"const_{self.const_counter}", self.used_idents, prefix="c_")
        if target_dims is not None:
            resolved_list: list[str] = []
            for ax, (d, sz) in enumerate(zip(target_dims, arr.shape)):
                if d is not None:
                    resolved_list.append(str(self._resolve_dim(d)))
                else:
                    resolved_list.append(self._create_anon_dim(f"{num_name}_dim{ax}", int(sz)))
            dims = tuple(resolved_list)
        else:
            dims = tuple(
                self._create_anon_dim(f"{num_name}_dim{ax}", int(sz))
                for ax, sz in enumerate(arr.shape)
            )
        self.var_dims[num_name] = dims
        if force_int or arr.dtype.kind in ("i", "u"):
            self.data_types[num_name] = Int
        elif arr.dtype.kind == "b":
            self.data_types[num_name] = Bool
        else:
            self.data_types[num_name] = Real
        self.raw_data_arrays[num_name] = arr
        lifted = _Node(
            expr=_SymExpr("ref", name=num_name),
            shape=node.shape,
            dims=dims,
            dtype=arr.dtype,
            const_val=arr,
        )
        self.lifted_const_cache[cache_key] = lifted
        return lifted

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
        # Fail fast on unsupported control-flow/callback primitives before interpreting helper casts.
        for eqn in active:
            prim = eqn.primitive.name
            if prim in ("cond", "while", "switch", "pcall", "pure_callback", "io_callback"):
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

        # Reject any indexing-only narrowing cast that escapes into a non-indexing primitive!
        if prim not in ("broadcast_in_dim", "concatenate", "gather", "dynamic_slice"):
            allow_dyn_idx_norm = (
                (
                    prim == "lt"
                    and len(ins) == 2
                    and ins[0].dynamic_index_source is not None
                    and ins[1].gather_only_cast_error is None
                    and _constant_scalar(ins[1].const_val) == 0
                )
                or (
                    prim == "add"
                    and len(ins) == 2
                    and ins[0].dynamic_index_source is not None
                    and ins[1].gather_only_cast_error is None
                    and _constant_scalar(ins[1].const_val) is not None
                    and not isinstance(_constant_scalar(ins[1].const_val), bool)
                    and int(_constant_scalar(ins[1].const_val)) > 0
                )
                or (
                    prim == "select_n"
                    and len(ins) == 3
                    and ins[1].dynamic_index_source is not None
                    and self._match_index_norm(ins[0], ins[1], ins[2]) is not None
                )
            )
            if not allow_dyn_idx_norm:
                for node in ins:
                    if node.gather_only_cast_error is not None:
                        raise UnsupportedNumPyroModelError(node.gather_only_cast_error)

        # ---- Control flow & unsupported ops (explicit rejections)
        if prim in ("cond", "while", "switch", "pcall", "pure_callback", "io_callback"):
            raise UnsupportedNumPyroModelError(
                f"JAX control-flow/callback primitive {prim!r} is not supported"
            )

        # ---- Pure JAX scan (`jax.lax.scan`)
        if prim == "scan":
            return self._eval_scan(ins, params, outvars)

        # ---- Dynamic slice (`arr[:, dynamic_idx]`)
        if prim == "dynamic_slice":
            return [self._eval_dynamic_slice(ins[0], ins[1:], params, out_shape, out_dtype)]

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
                cnode = self._const_node(casted)
                if x.is_jax_index_norm_of is not None and old_dt.kind == "i" and new_dt == np.dtype(np.int32):
                    cnode.is_jax_index_norm_of = x.is_jax_index_norm_of
                    cnode.index_norm_size = x.index_norm_size
                return [cnode]
            # Allow JAX's internal int64->int32 cast ONLY when it wraps a gather index norm
            # or a scalar integer index entering `dynamic_slice` wraparound normalization;
            # any use outside indexing raises `gather_only_cast_error`!
            if old_dt.kind == "i" and new_dt == np.dtype(np.int32):
                if x.is_jax_index_norm_of is not None:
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
                if x.shape == ():
                    return [
                        _Node(
                            expr=x.expr,
                            shape=x.shape,
                            dims=x.dims,
                            dtype=new_dt,
                            const_val=None,
                            dynamic_index_source=x,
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
            out_expr = x.expr
            if cval is None and not keep_gather_meta and any(d is not None for d in new_dims):
                out_expr = self._wrap_axis_map(x.expr, x.dims, bdims, tuple(new_dims), len(out_shape))
            return [
                _Node(
                    expr=out_expr,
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
            # First collapse any unnamed size-1 input axes (including singleton `slice_axis`
            # and `axis_map`), then re-wrap `axis_map` only if `out_shape` has unnamed size-1 axes.
            in_unnamed_s1 = tuple(
                ax for ax, (sz, d) in enumerate(zip(x.shape, x.dims)) if sz == 1 and d is None
            )
            base_expr = (
                self._squeeze_axes_expr(x.expr, len(x.shape), in_unnamed_s1)
                if in_unnamed_s1
                else x.expr
            )
            out_expr = base_expr
            if any(d is not None for d in new_dims):
                if _is_op(base_expr, "axis_map"):
                    inner_e, _, _ = base_expr.args
                    named_out_pos = tuple(i for i, d in enumerate(new_dims) if d is not None)
                    if len(named_out_pos) == len(out_shape) and named_out_pos == tuple(range(len(out_shape))):
                        out_expr = inner_e
                    else:
                        out_expr = _SymExpr("axis_map", (inner_e, named_out_pos, len(out_shape)))
                elif len(out_shape) != len(in_non1):
                    named_out_pos = tuple(i for i, d in enumerate(new_dims) if d is not None)
                    if not (len(named_out_pos) == len(out_shape) and named_out_pos == tuple(range(len(out_shape)))):
                        out_expr = _SymExpr("axis_map", (base_expr, named_out_pos, len(out_shape)))
            return [_Node(out_expr, out_shape, tuple(new_dims), out_dtype)]

        # ---- Static iota (e.g. jnp.arange(N)) -> constant array
        if prim == "iota":
            iota_shape = tuple(int(s) for s in params["shape"])
            iota_dim = int(params["dimension"])
            iota_dt = np.dtype(params["dtype"])
            if not iota_shape or any(s <= 0 for s in iota_shape):
                raise UnsupportedNumPyroModelError(
                    f"iota with non-positive or empty shape {iota_shape} is not supported"
                )
            if iota_dim < 0 or iota_dim >= len(iota_shape):
                raise UnsupportedNumPyroModelError(
                    f"iota dimension {iota_dim} out of range for shape {iota_shape}"
                )
            if iota_dt.kind not in ("i", "u", "f"):
                raise UnsupportedNumPyroModelError(
                    f"iota with unsupported dtype {iota_dt}"
                )
            base_vec = np.arange(iota_shape[iota_dim], dtype=iota_dt)
            view_shape = [iota_shape[iota_dim] if i == iota_dim else 1 for i in range(len(iota_shape))]
            arr = np.broadcast_to(base_vec.reshape(view_shape), iota_shape).copy()
            return [self._const_node(arr)]

        # ---- Transpose (2D matrix transpose or constant transpose; reject >2D non-identity)
        if prim == "transpose":
            x = ins[0]
            perm = tuple(int(p) for p in params["permutation"])
            if len(perm) != len(x.shape) or sorted(perm) != list(range(len(x.shape))):
                raise UnsupportedNumPyroModelError(
                    f"invalid transpose permutation {perm} for shape {x.shape}"
                )
            if perm == tuple(range(len(x.shape))):
                return [x]
            if x.const_val is not None:
                cval = np.transpose(x.const_val, perm).copy()
                cnode = self._const_node(cval)
                cnode.dims = tuple(x.dims[p] for p in perm)
                return [cnode]
            if len(x.shape) != 2 or perm != (1, 0):
                raise UnsupportedNumPyroModelError(
                    f"transpose with permutation {perm} on rank-{len(x.shape)} array is not supported "
                    "(only 2D transpose (1, 0) is supported)"
                )
            x = self._lift_const_array(x)
            new_dims = (x.dims[1], x.dims[0])
            if _is_op(x.expr, "transpose"):
                return [_Node(x.expr.args[0], out_shape, new_dims, out_dtype)]
            if _is_op(x.expr, "matmul") and len(x.expr.args) == 2 and _is_op(x.expr.args[1], "transpose"):
                # `(A @ B.T).T` -> `row_matmul(A, B)` where `(row_matmul(A, B))[r, c] = (A @ B[r])[c]`
                a_expr = x.expr.args[0]
                b_expr = x.expr.args[1].args[0]
                return [_Node(_SymExpr("row_matmul", (a_expr, b_expr)), out_shape, new_dims, out_dtype)]
            return [_Node(_SymExpr("transpose", (x.expr,)), out_shape, new_dims, out_dtype)]

        # ---- Direct Cholesky primitive
        if prim == "cholesky":
            x = ins[0]
            if len(x.shape) != 2 or x.shape[0] != x.shape[1]:
                raise UnsupportedNumPyroModelError(
                    f"cholesky requires a 2D square matrix, got shape {x.shape}"
                )
            if x.const_val is not None:
                arr = np.asarray(x.const_val, dtype=np.float64)
                if not np.array_equal(arr, arr.T):
                    raise UnsupportedNumPyroModelError(
                        "cholesky requires a strictly symmetric matrix"
                    )
                try:
                    chol = np.linalg.cholesky(arr)
                except np.linalg.LinAlgError as exc:
                    raise UnsupportedNumPyroModelError(
                        f"constant matrix passed to cholesky is not positive definite: {exc}"
                    ) from exc
                cnode = self._const_node(np.asarray(chol, dtype=out_dtype))
                cnode.dims = x.dims
                return [cnode]
            x = self._lift_const_array(x)
            if not self._is_proven_symmetric(x):
                raise UnsupportedNumPyroModelError(
                    "cholesky requires a proven symmetric matrix"
                )
            if x.dims[0] is None or x.dims[1] is None:
                raise UnsupportedNumPyroModelError("cholesky requires named square matrix dimensions")
            u_dim = self._try_unify_dims(x.dims[0], x.dims[1])
            if u_dim is None:
                raise UnsupportedNumPyroModelError(
                    f"cholesky requires matching square dims, got {x.dims}"
                )
            return [_Node(_SymExpr("cholesky", (x.expr,)), out_shape, (u_dim, u_dim), out_dtype)]

        # ---- Slice & Squeeze (static integer indexing & contiguous partial slices)
        if prim == "slice":
            x = ins[0]
            starts = tuple(int(s) for s in params["start_indices"])
            limits = tuple(int(l) for l in params["limit_indices"])
            strides = params.get("strides")
            if strides is not None and any(int(s) != 1 for s in strides):
                raise UnsupportedNumPyroModelError(
                    f"strided slice (strides={strides}) is not supported"
                )
            sliced_axes: list[tuple[int, int, int]] = []
            for ax, (st, lim, dim_sz) in enumerate(zip(starts, limits, x.shape)):
                if st < 0 or lim > dim_sz or st >= lim:
                    raise UnsupportedNumPyroModelError(
                        f"out-of-bounds or empty slice [{st}:{lim}] on axis {ax} of shape {x.shape}"
                    )
                if st == 0 and lim == dim_sz:
                    continue
                sliced_axes.append((ax, st, lim))
            if len(sliced_axes) == 0:
                return [x]
            cval = (
                x.const_val[tuple(slice(s, l) for s, l in zip(starts, limits))].copy()
                if x.const_val is not None
                else None
            )
            if cval is not None:
                return [self._const_node(cval)]
            is_all_singleton = all(lim == st + 1 for _, st, lim in sliced_axes)
            if len(sliced_axes) != 1 and not is_all_singleton:
                raise UnsupportedNumPyroModelError(
                    f"multi-axis slice {starts}:{limits} is not supported"
                )
            # Keep logical axis positions intact via `slice_axis` (with empty `dims=()` for
            # singleton slices) so chained slices across different axes (`X[1:2, :][:, 2:3]`)
            # compose cleanly and never lose or shift axis slots before `squeeze` / `reduce_sum`.
            x = self._lift_const_array(x)
            cur_expr = x.expr
            new_dims_list = list(x.dims)
            for ax, st, lim in sliced_axes:
                base_dim = new_dims_list[ax]
                if base_dim is None:
                    raise UnsupportedNumPyroModelError(
                        f"partial slice [{st}:{lim}] on unnamed axis {ax} of shape {x.shape} is not supported"
                    )
                if lim == st + 1:
                    s_dim: str | None = None
                    new_dims_list[ax] = None
                else:
                    s_dim = self._get_or_create_slice_dim(base_dim, lim - st)
                    new_dims_list[ax] = s_dim
                cur_expr = self._make_slice_expr(cur_expr, ax, st, lim, s_dim)
            return [
                _Node(
                    expr=cur_expr,
                    shape=out_shape,
                    dims=tuple(new_dims_list),
                    dtype=out_dtype,
                )
            ]

        if prim == "squeeze":
            x = ins[0]
            sq_dims = tuple(int(d) for d in params["dimensions"])
            if x.const_val is not None:
                return [self._const_node(np.squeeze(x.const_val, axis=sq_dims))]
            # Squeezing a named axis is forbidden; singleton slices have `dims[ax] is None`.
            for ax in sq_dims:
                if x.dims[ax] is not None:
                    raise UnsupportedNumPyroModelError(
                        f"cannot squeeze named axis {x.dims[ax]!r}"
                    )
            rem_dims = tuple(d for i, d in enumerate(x.dims) if i not in sq_dims)
            out_expr = self._squeeze_axes_expr(x.expr, len(x.shape), sq_dims)
            return [
                _Node(
                    expr=out_expr,
                    shape=out_shape,
                    dims=rem_dims,
                    dtype=out_dtype,
                )
            ]

        # ---- Stack (JAX 0.12+ first-class `jnp.stack`)
        if prim == "stack":
            axis = int(params["axis"])
            if axis < 0:
                axis += len(out_shape)
            if axis < 0 or axis >= len(out_shape):
                raise UnsupportedNumPyroModelError(
                    f"stack axis {axis} out of range for shape {out_shape}"
                )
            if all(n.const_val is not None for n in ins):
                cval = np.stack([n.const_val for n in ins], axis=axis)
                return [self._const_node(np.asarray(cval, dtype=out_dtype))]
            if not (1 <= len(ins) <= 16):
                raise UnsupportedNumPyroModelError(
                    f"jnp.stack with {len(ins)} operands is not supported (max 16)"
                )
            item_shape = ins[0].shape
            if any(n.shape != item_shape for n in ins):
                raise UnsupportedNumPyroModelError("jnp.stack inputs must have identical shapes")
            aligned_item_dims = self._align_elementwise(ins, item_shape)
            lifted_items: list[_Node] = []
            for n in ins:
                if _is_op(n.expr, "const_array"):
                    n = self._lift_const_array(n, aligned_item_dims)
                lifted_items.append(n)
            aligned_item_dims = self._align_elementwise(lifted_items, item_shape)
            stack_dim = self._create_anon_dim(f"stack_{len(ins)}", len(ins))
            self.stack_dims.add(stack_dim)
            out_dims = aligned_item_dims[:axis] + (stack_dim,) + aligned_item_dims[axis:]
            return [
                _Node(
                    expr=_SymExpr("stack", (axis, *(n.expr for n in lifted_items)), dims=(stack_dim,)),
                    shape=out_shape,
                    dims=out_dims,
                    dtype=out_dtype,
                )
            ]

        # ---- Concatenate (gather index builder OR axis-0 / general tensor concatenation)
        if prim == "concatenate":
            dim = int(params["dimension"])
            concat_cast_err = next(
                (n.gather_only_cast_error for n in ins if n.gather_only_cast_error is not None),
                None,
            )
            if (
                out_dtype.kind == "i"
                and dim == len(out_shape) - 1
                and all(len(n.shape) == len(out_shape) and n.shape[-1] == 1 for n in ins)
                and any(
                    n.is_jax_index_norm_of is not None or n.gather_only_cast_error is not None
                    for n in ins
                )
            ):
                return [
                    _Node(
                        expr=_SymExpr("gather_indices"),
                        shape=out_shape,
                        dims=ins[0].dims[:-1] + (None,),
                        dtype=out_dtype,
                        concat_parts=tuple(ins),
                        gather_only_cast_error=concat_cast_err,
                    )
                ]
            if concat_cast_err is not None:
                raise UnsupportedNumPyroModelError(concat_cast_err)
            if all(n.const_val is not None for n in ins):
                cval = np.concatenate([n.const_val for n in ins], axis=dim)
                return [self._const_node(np.asarray(cval, dtype=out_dtype))]
            if dim != 0:
                raise UnsupportedNumPyroModelError(
                    f"jnp.concatenate along axis {dim} is not supported (only axis 0 is supported)"
                )
            if not (1 <= len(ins) <= 16):
                raise UnsupportedNumPyroModelError(
                    f"jnp.concatenate with {len(ins)} operands is not supported (max 16)"
                )
            rank = len(out_shape)
            if any(len(n.shape) != rank for n in ins):
                raise UnsupportedNumPyroModelError("jnp.concatenate operands must have matching rank")
            # Align all non-concat axes across operands
            non_cat_dims: list[str | None] = [None] * rank
            for n in ins:
                for ax in range(rank):
                    if ax == dim:
                        continue
                    if n.shape[ax] != out_shape[ax]:
                        raise UnsupportedNumPyroModelError(
                            f"jnp.concatenate non-concat axis {ax} shape mismatch: {n.shape[ax]} vs {out_shape[ax]}"
                        )
                    d = self._resolve_dim(n.dims[ax])
                    if d is not None:
                        if non_cat_dims[ax] is not None and non_cat_dims[ax] != d:
                            u = self._try_unify_dims(non_cat_dims[ax], d)
                            if u is None:
                                raise UnsupportedNumPyroModelError(
                                    f"jnp.concatenate dim conflict on axis {ax}: {non_cat_dims[ax]!r} vs {d!r}"
                                )
                            non_cat_dims[ax] = u
                        else:
                            non_cat_dims[ax] = d
            lifted_parts: list[_Node] = []
            part_sizes: list[int] = []
            for n in ins:
                part_sizes.append(int(n.shape[dim]))
                if _is_op(n.expr, "const_array"):
                    t_dims = tuple(None if ax == dim else non_cat_dims[ax] for ax in range(rank))
                    n = self._lift_const_array(n, t_dims)
                for ax in range(rank):
                    if ax != dim and n.dims[ax] is not None:
                        if non_cat_dims[ax] is None:
                            non_cat_dims[ax] = str(self._resolve_dim(n.dims[ax]))
                        else:
                            u = self._try_unify_dims(non_cat_dims[ax], str(n.dims[ax]))
                            if u is None:
                                raise UnsupportedNumPyroModelError(
                                    f"jnp.concatenate dim conflict on axis {ax}"
                                )
                            non_cat_dims[ax] = u
                lifted_parts.append(n)
            cat_dim = self._create_anon_dim(f"cat_{out_shape[dim]}", int(out_shape[dim]))
            out_dims_list = list(non_cat_dims)
            out_dims_list[dim] = cat_dim
            part_exprs: list[Any] = []
            for sz_p, n in zip(part_sizes, lifted_parts):
                p_e = n.expr
                if sz_p == 1 and n.dims[dim] is None and _is_op(p_e, "axis_map"):
                    inner_e, old_pos, _ = p_e.args
                    if dim not in old_pos:
                        new_pos = tuple(p - (1 if p > dim else 0) for p in old_pos)
                        if len(new_pos) == rank - 1 and new_pos == tuple(range(rank - 1)):
                            p_e = inner_e
                        else:
                            p_e = _SymExpr("axis_map", (inner_e, new_pos, rank - 1))
                part_exprs.append(p_e)
            return [
                _Node(
                    expr=_SymExpr(
                        "concat",
                        (dim, tuple(part_sizes), *part_exprs),
                        dims=(cat_dim,),
                    ),
                    shape=out_shape,
                    dims=tuple(out_dims_list),
                    dtype=out_dtype,
                )
            ]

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
            # Eliminate NumPyro's `validate_sample` finiteness guard `where(is_finite(v), lp, -inf)`
            # ONLY when `v` is provably finite on the `.num` parameter/data domain!
            # Never erase genuine domain restrictions like `where(isfinite(log(x)), x, -inf)`.
            guard_target = self._finiteness_guard_target(pred.expr)
            if guard_target is not None and self._is_proven_finite_expr(guard_target):
                f_c = _constant_scalar(on_false.const_val)
                if f_c is not None and not isinstance(f_c, bool) and math.isinf(float(f_c)) and float(f_c) < 0:
                    return [on_true]
            # ALWAYS preserve the genuine `select(...)` expression! Attach index-normalization
            # provenance ONLY as passive metadata consumed strictly by `_eval_gather`.
            norm_match = self._match_index_norm(pred, on_false, on_true)
            merged_dims = self._align_elementwise([pred, on_true, on_false], out_shape)
            if (
                pred.const_val is not None
                and on_true.const_val is not None
                and on_false.const_val is not None
            ):
                cval = np.asarray(
                    np.where(pred.const_val, on_true.const_val, on_false.const_val),
                    dtype=out_dtype,
                )
                cnode = self._const_node(cval)
                cnode.dims = merged_dims
                if norm_match is not None:
                    cnode.is_jax_index_norm_of = norm_match[0]
                    cnode.index_norm_size = norm_match[1]
                return [cnode]
            def _lift_for_out(n: _Node, dims_hint: tuple[str | None, ...]) -> _Node:
                if not _is_op(n.expr, "const_array"):
                    return n
                assert n.const_val is not None
                if n.shape != out_shape:
                    b_arr = np.broadcast_to(n.const_val, out_shape).copy()
                    n = self._const_node(b_arr)
                return self._lift_const_array(n, dims_hint)

            p_n = _lift_for_out(pred, merged_dims)
            merged_dims = self._align_elementwise([p_n, on_true, on_false], out_shape)
            t_n = _lift_for_out(on_true, merged_dims)
            merged_dims = self._align_elementwise([p_n, t_n, on_false], out_shape)
            f_n = _lift_for_out(on_false, merged_dims)
            final_dims = self._align_elementwise([p_n, t_n, f_n], out_shape)
            p_e, t_e, f_e = self._simplify_trailing_axis_maps([p_n, t_n, f_n], final_dims)
            explicit_dims = self._explicit_elemwise_dims(final_dims, [p_e, t_e, f_e])
            norm_src = None
            norm_sz = None
            norm_cast_err = None
            if norm_match is not None:
                norm_node, norm_sz = norm_match
                if norm_node.dynamic_index_source is not None:
                    norm_src = norm_node.dynamic_index_source
                    norm_cast_err = norm_node.gather_only_cast_error
                else:
                    norm_src = norm_node
            return [
                _Node(
                    expr=_SymExpr("select", (p_e, t_e, f_e), dims=explicit_dims),
                    shape=out_shape,
                    dims=final_dims,
                    dtype=out_dtype,
                    const_val=None,
                    is_jax_index_norm_of=norm_src,
                    index_norm_size=norm_sz,
                    gather_only_cast_error=norm_cast_err,
                )
            ]

        # ---- Binary arithmetic, comparisons, and elementwise max/min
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
            "max": ("max_elem", np.maximum),
            "min": ("min_elem", np.minimum),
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
                if lhs.shape != out_shape and lhs.const_val is not None:
                    lhs = self._const_node(np.broadcast_to(lhs.const_val, out_shape).copy())
                lhs = self._lift_const_array(lhs, merged_dims)
                merged_dims = self._align_elementwise([lhs, rhs], out_shape)
            if _is_op(rhs.expr, "const_array"):
                if rhs.shape != out_shape and rhs.const_val is not None:
                    rhs = self._const_node(np.broadcast_to(rhs.const_val, out_shape).copy())
                rhs = self._lift_const_array(rhs, merged_dims)
            final_dims = self._align_elementwise([lhs, rhs], out_shape)
            lhs_e, rhs_e = self._simplify_trailing_axis_maps([lhs, rhs], final_dims)
            explicit_dims = self._explicit_elemwise_dims(final_dims, [lhs_e, rhs_e])
            if sym_op == "max_elem":
                if out_dtype.kind == "f":
                    # Exact JAX `max_p` semantics on finite domains: propagate NaN from either
                    # operand (both `>` comparisons are false on NaN, falling into
                    # `lhs + (0.5 * rhs - 0.5 * lhs) = NaN`), numerically exact for all finite ties
                    # including subnormals, overflow-free across all finite opposite-sign extremes
                    # (even when CSE-hoisted), and exact `(0.5, 0.5)` tie gradients matching JAX.
                    mid = _SymExpr(
                        "add",
                        (
                            lhs_e,
                            _SymExpr(
                                "sub",
                                (
                                    _SymExpr("mul", (0.5, rhs_e), dims=explicit_dims),
                                    _SymExpr("mul", (0.5, lhs_e), dims=explicit_dims),
                                ),
                                dims=explicit_dims,
                            ),
                        ),
                        dims=explicit_dims,
                    )
                    inner = _SymExpr(
                        "select",
                        (_SymExpr("gt", (rhs_e, lhs_e), dims=explicit_dims), rhs_e, mid),
                        dims=explicit_dims,
                    )
                    expr = _SymExpr(
                        "select",
                        (_SymExpr("gt", (lhs_e, rhs_e), dims=explicit_dims), lhs_e, inner),
                        dims=explicit_dims,
                    )
                else:
                    expr = _SymExpr(
                        "select",
                        (_SymExpr("ge", (lhs_e, rhs_e), dims=explicit_dims), lhs_e, rhs_e),
                        dims=explicit_dims,
                    )
            elif sym_op == "min_elem":
                if out_dtype.kind == "f":
                    # Exact JAX `min_p` semantics on finite domains: propagate NaN from either
                    # operand, numerically exact for all finite ties including subnormals,
                    # overflow-free across all finite opposite-sign extremes (even when CSE-hoisted),
                    # and exact `(0.5, 0.5)` tie gradients matching JAX.
                    mid = _SymExpr(
                        "add",
                        (
                            lhs_e,
                            _SymExpr(
                                "sub",
                                (
                                    _SymExpr("mul", (0.5, rhs_e), dims=explicit_dims),
                                    _SymExpr("mul", (0.5, lhs_e), dims=explicit_dims),
                                ),
                                dims=explicit_dims,
                            ),
                        ),
                        dims=explicit_dims,
                    )
                    inner = _SymExpr(
                        "select",
                        (_SymExpr("lt", (rhs_e, lhs_e), dims=explicit_dims), rhs_e, mid),
                        dims=explicit_dims,
                    )
                    expr = _SymExpr(
                        "select",
                        (_SymExpr("lt", (lhs_e, rhs_e), dims=explicit_dims), lhs_e, inner),
                        dims=explicit_dims,
                    )
                else:
                    expr = _SymExpr(
                        "select",
                        (_SymExpr("le", (lhs_e, rhs_e), dims=explicit_dims), lhs_e, rhs_e),
                        dims=explicit_dims,
                    )
            else:
                expr = _SymExpr(sym_op, (lhs_e, rhs_e), dims=explicit_dims)
            dyn_src = (
                lhs.dynamic_index_source
                if prim in ("lt", "add") and lhs.dynamic_index_source is not None
                else None
            )
            dyn_cast_err = lhs.gather_only_cast_error if dyn_src is not None else None
            return [
                _Node(
                    expr=expr,
                    shape=out_shape,
                    dims=final_dims,
                    dtype=out_dtype,
                    dynamic_index_source=dyn_src,
                    gather_only_cast_error=dyn_cast_err,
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
            "lgamma": ("lgamma", np.vectorize(math.lgamma, otypes=[np.float64])),
            "erfc": ("erfc", np.vectorize(math.erfc, otypes=[np.float64])),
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
            if any(a < 0 or a >= len(x.shape) for a in axes):
                raise UnsupportedNumPyroModelError(
                    f"reduce_sum axes {axes} out of range for shape {x.shape}"
                )
            # Reducing over unnamed size-1 axes (e.g. unsqueezed singleton slices `X[1:2, 2:3]`
            # or `X[1:2, :][:, 2:3]`) collapses those singleton axes cleanly before reducing
            # any remaining named axes.
            singleton_axes = tuple(
                a for a in axes if x.dims[a] is None and x.shape[a] == 1
            )
            real_axes = tuple(a for a in axes if a not in singleton_axes)
            rem_dims = tuple(d for i, d in enumerate(x.dims) if i not in axes)
            work_expr = (
                self._squeeze_axes_expr(x.expr, len(x.shape), singleton_axes)
                if singleton_axes
                else x.expr
            )
            if not real_axes:
                return [_Node(work_expr, out_shape, rem_dims, out_dtype)]
            red_dims = tuple(x.dims[a] for a in real_axes)
            if any(d is None for d in red_dims):
                raise UnsupportedNumPyroModelError(
                    "cannot reduce_sum over an unnamed axis"
                )
            # If reducing directly over a `stack` axis, unroll the stack into an explicit sum
            # of its pieces so `sum(stack([ones(3), x]))` works in both factors and distributions!
            if _is_op(work_expr, "stack"):
                stack_ax = int(work_expr.args[0])
                shifted_real = tuple(
                    a - sum(1 for s in singleton_axes if s < a) for a in real_axes
                )
                if stack_ax in shifted_real:
                    items = work_expr.args[1:]
                    summed_items = items[0]
                    for it in items[1:]:
                        summed_items = _SymExpr("add", (summed_items, it))
                    rem_red_axes = tuple(
                        a for a, sa in zip(real_axes, shifted_real) if sa != stack_ax
                    )
                    if not rem_red_axes:
                        return [_Node(summed_items, out_shape, rem_dims, out_dtype)]
                    rem_red_dims = tuple(str(x.dims[a]) for a in rem_red_axes)
                    if len(rem_red_axes) == len(x.shape) - len(singleton_axes) - 1:
                        return [_Node(_SymExpr("sum", (summed_items,), dims=()), out_shape, (), out_dtype)]
                    return [
                        _Node(
                            _SymExpr("sum", (summed_items,), dims=rem_red_dims),
                            out_shape,
                            rem_dims,
                            out_dtype,
                        )
                    ]
            if len(axes) == len(x.shape):
                return [_Node(_SymExpr("sum", (work_expr,), dims=()), out_shape, (), out_dtype)]
            return [
                _Node(
                    _SymExpr("sum", (work_expr,), dims=tuple(str(d) for d in red_dims)),
                    out_shape,
                    rem_dims,
                    out_dtype,
                )
            ]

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

    @staticmethod
    def _wrap_axis_map(
        expr: Any,
        in_dims: tuple[str | None, ...],
        bdims: tuple[int, ...],
        out_dims: tuple[str | None, ...],
        out_rank: int,
    ) -> Any:
        """Record exact output axis positions of `expr`'s named dims across rank/size broadcasts."""
        if _is_scalar(expr):
            return expr
        # Map each named axis in `in_dims` to its new position in `out_dims`
        if _is_op(expr, "axis_map"):
            inner_e, old_pos, _ = expr.args
            mapped_pos = tuple(bdims[p] for p in old_pos)
            if len(mapped_pos) == out_rank and mapped_pos == tuple(range(out_rank)):
                return inner_e
            return _SymExpr("axis_map", (inner_e, mapped_pos, out_rank))
        in_named_axes = tuple(i for i, d in enumerate(in_dims) if d is not None)
        if not in_named_axes:
            return expr
        mapped_pos = tuple(bdims[i] for i in in_named_axes)
        if len(mapped_pos) == out_rank and mapped_pos == tuple(range(out_rank)):
            return expr
        return _SymExpr("axis_map", (expr, mapped_pos, out_rank))

    def _simplify_trailing_axis_maps(
        self, nodes: list[_Node], final_dims: tuple[str | None, ...]
    ) -> list[Any]:
        """Unwrap `axis_map` ONLY when trailing-aligned against a sibling owning all distinct dims."""
        resolved = tuple(self._resolve_dim(d) for d in final_dims)
        all_named = all(d is not None for d in resolved)
        distinct = all_named and len(set(resolved)) == len(resolved)
        has_full_owner = any(
            not _is_op(n.expr, "axis_map")
            and len(n.dims) == len(final_dims)
            and all(d is not None for d in n.dims)
            for n in nodes
        )
        out: list[Any] = []
        for n in nodes:
            e = n.expr
            if _is_op(e, "axis_map") and distinct and has_full_owner:
                inner_e, positions, out_rank = e.args
                if out_rank == len(final_dims) and positions == tuple(
                    range(out_rank - len(positions), out_rank)
                ):
                    e = inner_e
            out.append(e)
        return out

    def _explicit_elemwise_dims(
        self, final_dims: tuple[str | None, ...], arg_exprs: list[Any]
    ) -> tuple[str, ...]:
        """Store explicit positional dims on elementwise ops whenever axis_map or repeated dims exist."""
        if not all(d is not None for d in final_dims):
            return ()
        resolved = tuple(str(self._resolve_dim(d)) for d in final_dims)
        has_axis_map = any(self._contains_op(a, {"axis_map"}) for a in arg_exprs)
        has_repeated = len(set(resolved)) != len(resolved)
        if has_axis_map or has_repeated:
            return resolved
        return ()

    @staticmethod
    def _finiteness_guard_target(expr: Any) -> Any | None:
        """Return guarded target `v` if `expr` is `(v == v) & (v != inf) & (v != -inf)`, else `None`."""
        leaves: list[Any] = []
        stack = [expr]
        while stack:
            cur = stack.pop()
            if _is_op(cur, "and") and len(cur.args) == 2:
                stack.append(cur.args[0])
                stack.append(cur.args[1])
            else:
                leaves.append(cur)
        if len(leaves) != 3:
            return None
        eq_target: Any = None
        has_pos_inf = False
        has_neg_inf = False
        for leaf in leaves:
            if _is_op(leaf, "eq") and len(leaf.args) == 2 and leaf.args[0] == leaf.args[1]:
                eq_target = leaf.args[0]
        if eq_target is None:
            return None
        for leaf in leaves:
            if _is_op(leaf, "ne") and len(leaf.args) == 2:
                a, b = leaf.args
                other = b if a == eq_target else (a if b == eq_target else None)
                if other is not None and _is_scalar(other) and not isinstance(other, bool):
                    fv = float(other)
                    if math.isinf(fv) and fv > 0:
                        has_pos_inf = True
                    elif math.isinf(fv) and fv < 0:
                        has_neg_inf = True
        return eq_target if (has_pos_inf and has_neg_inf) else None

    def _is_proven_finite_expr(self, expr: Any) -> bool:
        """True iff `expr` is provably always finite on the valid `.num` parameter/data domain."""
        if _is_scalar(expr):
            return isinstance(expr, (bool, int)) or math.isfinite(float(expr))
        if not isinstance(expr, _SymExpr):
            return False
        if expr.op == "ref":
            name = str(expr.name)
            if name in self.latent_num_names:
                return True
            if name in self.raw_data_arrays:
                arr = self.raw_data_arrays[name]
                if arr.dtype.kind in ("i", "u", "b"):
                    return True
                return bool(self.np.all(self.np.isfinite(arr)))
            if name in self.data_types:
                return True
            if name in self.det_nodes:
                return self._is_proven_finite_expr(self.det_nodes[name].expr)
            return False
        if expr.op in ("slice_axis", "transpose", "axis_map"):
            return self._is_proven_finite_expr(expr.args[0])
        if expr.op == "index":
            return self._is_proven_finite_expr(expr.args[0])
        if expr.op == "concat":
            return all(self._is_proven_finite_expr(p) for p in expr.args[2:])
        if expr.op == "stack":
            return all(self._is_proven_finite_expr(p) for p in expr.args[1:])
        return False

    def _make_slice_expr(
        self, base_expr: Any, ax: int, st: int, lim: int, s_dim: str | None
    ) -> _SymExpr:
        """Construct a `slice_axis` node, composing nested/interleaved same-axis slices with bounds checks."""
        out_dims = (s_dim,) if s_dim is not None else ()
        if _is_op(base_expr, "slice_axis"):
            inner_base, inner_ax, inner_st, inner_lim = base_expr.args
            inner_ax_i = int(inner_ax)
            inner_st_i = int(inner_st)
            inner_lim_i = int(inner_lim)
            if inner_ax_i == ax:
                inner_len = inner_lim_i - inner_st_i
                if st < 0 or lim > inner_len or st >= lim:
                    raise UnsupportedNumPyroModelError(
                        f"out-of-bounds nested slice [{st}:{lim}] on slice of length {inner_len}"
                    )
                return _SymExpr(
                    "slice_axis",
                    (inner_base, ax, inner_st_i + st, inner_st_i + lim),
                    dims=out_dims,
                )
            # Push slice through distinct-axis slice so interleaved slices on the same axis
            # (e.g. `X[1:, :][:, 1:][1:, :]` or `X[1:2, :][:, 2:3]`) always meet and compose!
            pushed = self._make_slice_expr(inner_base, ax, st, lim, s_dim)
            return _SymExpr(
                "slice_axis",
                (pushed, inner_ax_i, inner_st_i, inner_lim_i),
                dims=base_expr.dims,
            )
        return _SymExpr("slice_axis", (base_expr, ax, st, lim), dims=out_dims)

    def _squeeze_axes_expr(
        self, expr: Any, rank: int, sq_dims: tuple[int, ...]
    ) -> Any:
        """Collapse squeezed size-1 axes `sq_dims` through `dyn_slice`, `slice_axis`, or `axis_map`."""
        if not sq_dims:
            return expr
        sq_set = set(sq_dims)
        if _is_op(expr, "dyn_slice"):
            base_e, pairs = expr.args
            pair_map = {int(ax): idx_e for ax, idx_e in pairs}
            if all(ax in sq_set for ax in pair_map):
                elems: list[Any] = [slice(None)] * rank
                for ax, idx_e in pair_map.items():
                    elems[ax] = idx_e
                rem_sq = tuple(
                    ax - sum(1 for p in pair_map if p < ax)
                    for ax in sq_dims
                    if ax not in pair_map
                )
                indexed = self._make_index_expr(base_e, elems)
                if rem_sq:
                    return self._squeeze_axes_expr(indexed, rank - len(pair_map), rem_sq)
                return indexed
        if _is_op(expr, "slice_axis"):
            cur: Any = expr
            slices_by_ax: dict[int, tuple[int, int, tuple[str, ...]]] = {}
            while _is_op(cur, "slice_axis"):
                inner_base, pos, st, lim = cur.args
                pos_i = int(pos)
                if pos_i not in slices_by_ax:
                    slices_by_ax[pos_i] = (int(st), int(lim), cur.dims)
                else:
                    o_st, o_lim, o_dims = slices_by_ax[pos_i]
                    slices_by_ax[pos_i] = (o_st + int(st), o_lim + int(st), o_dims)
                cur = inner_base
            squeezed_sliced = [ax for ax in sq_dims if ax in slices_by_ax]
            if squeezed_sliced:
                elems: list[Any] = [slice(None)] * rank
                for ax in squeezed_sliced:
                    st_i, lim_i, _ = slices_by_ax.pop(ax)
                    if lim_i != st_i + 1:
                        raise UnsupportedNumPyroModelError(
                            f"cannot squeeze non-singleton slice [{st_i}:{lim_i}] on axis {ax}"
                        )
                    elems[ax] = st_i
                cur = self._make_index_expr(cur, elems)
                for old_ax, (st_i, lim_i, s_dims) in sorted(slices_by_ax.items()):
                    new_ax = old_ax - sum(1 for s in squeezed_sliced if s < old_ax)
                    cur = _SymExpr("slice_axis", (cur, new_ax, st_i, lim_i), dims=s_dims)
                rem_sq = tuple(
                    ax - sum(1 for s in squeezed_sliced if s < ax)
                    for ax in sq_dims
                    if ax not in squeezed_sliced
                )
                if rem_sq:
                    return self._squeeze_axes_expr(cur, rank - len(squeezed_sliced), rem_sq)
                return cur
        if _is_op(expr, "axis_map"):
            inner_e, old_pos, _ = expr.args
            new_rank = rank - len(sq_set)
            new_pos = tuple(
                p - sum(1 for s in sq_set if s < p) for p in old_pos if p not in sq_set
            )
            if len(new_pos) == new_rank and new_pos == tuple(range(new_rank)):
                return inner_e
            return _SymExpr("axis_map", (inner_e, new_pos, new_rank))
        return expr

    _IGNORED_JAXPR_PARAM_KEYS = frozenset(
        {
            "name",
            "debug_info",
            "keep_unused",
            "inline",
            "sharding",
            "in_shardings",
            "out_shardings",
            "in_layouts",
            "out_layouts",
            "ctx_mesh",
            "compiler_options_kvs",
            "donated_invars",
            "out_sharding",
        }
    )

    def _atoms_equal(
        self, a1: Any, a2: Any, map1: dict[Any, int], map2: dict[Any, int]
    ) -> bool:
        lit1 = hasattr(a1, "val")
        lit2 = hasattr(a2, "val")
        if lit1 != lit2:
            return False
        if lit1:
            v1 = self.np.asarray(a1.val)
            v2 = self.np.asarray(a2.val)
            return v1.shape == v2.shape and v1.dtype == v2.dtype and bool(
                self.np.array_equal(v1, v2, equal_nan=True)
            )
        return map1.get(a1) == map2.get(a2) and map1.get(a1) is not None

    def _jaxprs_structurally_equal(
        self,
        jx1: Any,
        jx2: Any,
        consts1: tuple[Any, ...] = (),
        consts2: tuple[Any, ...] = (),
        *,
        jvp_depth: int = 1,
    ) -> bool:
        """Prove wire-by-wire structural equivalence of two JAX Jaxprs (primitives, shapes, dtypes, literals, JVP)."""
        if (
            len(jx1.invars) != len(jx2.invars)
            or len(jx1.outvars) != len(jx2.outvars)
            or len(jx1.constvars) != len(jx2.constvars)
            or len(consts1) != len(consts2)
        ):
            return False
        for c1, c2 in zip(consts1, consts2):
            a1, a2 = self.np.asarray(c1), self.np.asarray(c2)
            if a1.shape != a2.shape or a1.dtype != a2.dtype or not self.np.array_equal(a1, a2, equal_nan=True):
                return False

        map1: dict[Any, int] = {}
        map2: dict[Any, int] = {}
        next_id = 0
        for v1, v2 in list(zip(jx1.constvars, jx2.constvars)) + list(zip(jx1.invars, jx2.invars)):
            if self._var_shape(v1) != self._var_shape(v2) or getattr(v1.aval, "dtype", None) != getattr(v2.aval, "dtype", None):
                return False
            map1[v1] = next_id
            map2[v2] = next_id
            next_id += 1

        eqns1 = self._live_eqns(jx1)
        eqns2 = self._live_eqns(jx2)
        if len(eqns1) != len(eqns2):
            return False

        for e1, e2 in zip(eqns1, eqns2):
            if e1.primitive != e2.primitive:
                return False
            if len(e1.invars) != len(e2.invars) or len(e1.outvars) != len(e2.outvars):
                return False
            for iv1, iv2 in zip(e1.invars, e2.invars):
                if not self._atoms_equal(iv1, iv2, map1, map2):
                    return False
            k1 = {k for k in e1.params if k not in self._IGNORED_JAXPR_PARAM_KEYS}
            k2 = {k for k in e2.params if k not in self._IGNORED_JAXPR_PARAM_KEYS}
            if k1 != k2:
                return False
            for k in k1:
                p1, p2 = e1.params[k], e2.params[k]
                if k in ("jaxpr", "call_jaxpr"):
                    sub1 = getattr(p1, "jaxpr", p1)
                    sub2 = getattr(p2, "jaxpr", p2)
                    c1 = tuple(getattr(p1, "consts", ()))
                    c2 = tuple(getattr(p2, "consts", ()))
                    if not self._jaxprs_structurally_equal(
                        sub1, sub2, c1, c2, jvp_depth=jvp_depth
                    ):
                        return False
                elif k == "jvp_jaxpr_fun":
                    if jvp_depth <= 0:
                        continue
                    try:
                        j1_jx, j1_c, j1_z = p1.call_wrapped(False)
                        j2_jx, j2_c, j2_z = p2.call_wrapped(False)
                    except Exception:
                        return False
                    if list(j1_z) != list(j2_z):
                        return False
                    if not self._jaxprs_structurally_equal(
                        getattr(j1_jx, "jaxpr", j1_jx),
                        getattr(j2_jx, "jaxpr", j2_jx),
                        tuple(j1_c),
                        tuple(j2_c),
                        jvp_depth=jvp_depth - 1,
                    ):
                        return False
                else:
                    if p1 != p2:
                        return False
            for ov1, ov2 in zip(e1.outvars, e2.outvars):
                if self._var_shape(ov1) != self._var_shape(ov2) or getattr(ov1.aval, "dtype", None) != getattr(ov2.aval, "dtype", None):
                    return False
                map1[ov1] = next_id
                map2[ov2] = next_id
                next_id += 1

        for o1, o2 in zip(jx1.outvars, jx2.outvars):
            if not self._atoms_equal(o1, o2, map1, map2):
                return False
        return True

    def _get_ref_special_custom_jvp(
        self, kind: str, shape: tuple[int, ...], dtype: np.dtype[Any]
    ) -> Any | None:
        key = (kind, shape, str(dtype))
        if key in self.special_jvp_ref_cache:
            return self.special_jvp_ref_cache[key]
        import jax.scipy.special as jsp

        fn = jsp.log_ndtr if kind == "log_ndtr" else jsp.ndtr
        try:
            closed = self.jax.make_jaxpr(fn)(self.jax.ShapeDtypeStruct(shape, dtype))
        except Exception:
            self.special_jvp_ref_cache[key] = None
            return None
        cur_jx = closed.jaxpr
        found = None
        for _ in range(4):
            eqns = self._live_eqns(cur_jx)
            if len(eqns) != 1:
                break
            e = eqns[0]
            if e.primitive.name == "custom_jvp_call":
                found = e
                break
            if e.primitive.name in ("jit", "pjit", "xla_call"):
                sub = e.params.get("jaxpr") or e.params.get("call_jaxpr")
                cur_jx = getattr(sub, "jaxpr", sub)
                continue
            break
        self.special_jvp_ref_cache[key] = found
        return found

    def _match_special_custom_jvp(
        self,
        params: dict[str, Any],
        inner_jaxpr: Any,
        inner_consts: tuple[Any, ...],
        shape: tuple[int, ...],
        dtype: np.dtype[Any],
    ) -> str | None:
        """Prove wire-by-wire (both primal AND JVP jaxpr!) that `custom_jvp_call` is exact `log_ndtr` or `ndtr`."""
        jvp_fun = params.get("jvp_jaxpr_fun")
        if jvp_fun is None:
            return None
        for kind in ("log_ndtr", "ndtr"):
            ref_eqn = self._get_ref_special_custom_jvp(kind, shape, dtype)
            if ref_eqn is None:
                continue
            ref_sub = ref_eqn.params.get("call_jaxpr") or ref_eqn.params.get("jaxpr")
            ref_jx = getattr(ref_sub, "jaxpr", ref_sub)
            ref_consts = tuple(getattr(ref_sub, "consts", ()))
            if not self._jaxprs_structurally_equal(inner_jaxpr, ref_jx, inner_consts, ref_consts):
                continue
            ref_jvp_fun = ref_eqn.params.get("jvp_jaxpr_fun")
            if ref_jvp_fun is None:
                continue
            try:
                j1_jx, j1_c, j1_z = jvp_fun.call_wrapped(False)
                j2_jx, j2_c, j2_z = ref_jvp_fun.call_wrapped(False)
            except Exception:
                continue
            if list(j1_z) == list(j2_z) and self._jaxprs_structurally_equal(
                getattr(j1_jx, "jaxpr", j1_jx),
                getattr(j2_jx, "jaxpr", j2_jx),
                tuple(j1_c),
                tuple(j2_c),
                jvp_depth=0,
            ):
                return kind
        return None

    def _match_cholesky_jaxpr(
        self, jaxpr: Any, in_node: _Node, out_shape: tuple[int, ...]
    ) -> bool:
        """Prove wire-by-wire that `jaxpr(K)` computes `tril(cholesky(0.5 * (K + K.T)))`."""
        if len(jaxpr.invars) != 1 or len(jaxpr.outvars) != 1:
            return False
        if len(in_node.shape) != 2 or in_node.shape[0] != in_node.shape[1]:
            return False
        n = in_node.shape[0]
        if out_shape != (n, n):
            return False
        k_var = jaxpr.invars[0]
        if self._var_shape(k_var) != (n, n) or self._var_shape(jaxpr.outvars[0]) != (n, n):
            return False
        eqns = self._live_eqns(jaxpr)
        t_var = add_var = sym_var = chol_var = iota0 = iota1 = i0_shift = mask_var = zero_var = out_var = None
        for eqn in eqns:
            p = eqn.primitive.name
            if p == "transpose" and eqn.invars == [k_var] and tuple(eqn.params.get("permutation", ())) == (1, 0) and t_var is None:
                t_var = eqn.outvars[0]
            elif p == "add" and t_var is not None and add_var is None and eqn.invars in ([k_var, t_var], [t_var, k_var]):
                add_var = eqn.outvars[0]
            elif (
                (p == "div" and add_var is not None and eqn.invars[0] is add_var and self._is_lit(eqn.invars[1], 2.0))
                or (
                    p == "mul"
                    and add_var is not None
                    and (
                        (eqn.invars[0] is add_var and self._is_lit(eqn.invars[1], 0.5))
                        or (eqn.invars[1] is add_var and self._is_lit(eqn.invars[0], 0.5))
                    )
                )
            ) and sym_var is None:
                sym_var = eqn.outvars[0]
            elif p == "cholesky" and sym_var is not None and eqn.invars == [sym_var] and chol_var is None:
                chol_var = eqn.outvars[0]
            elif p == "iota" and tuple(eqn.params.get("shape", ())) == (n, n):
                dim = int(eqn.params.get("dimension", -1))
                if dim == 0 and iota0 is None:
                    iota0 = eqn.outvars[0]
                elif dim == 1 and iota1 is None:
                    iota1 = eqn.outvars[0]
                else:
                    return False
            elif p == "add" and iota0 is not None and eqn.invars[0] is iota0 and self._is_lit(eqn.invars[1], 0.0) and i0_shift is None:
                i0_shift = eqn.outvars[0]
            elif p == "ge" and eqn.invars[0] in (iota0, i0_shift) and eqn.invars[1] is iota1 and mask_var is None:
                mask_var = eqn.outvars[0]
            elif (
                p == "broadcast_in_dim"
                and len(eqn.invars) == 1
                and self._is_lit(eqn.invars[0], 0.0)
                and tuple(int(s) for s in eqn.params.get("shape", ())) == (n, n)
                and zero_var is None
            ):
                zero_var = eqn.outvars[0]
            elif (
                p == "select_n"
                and mask_var is not None
                and chol_var is not None
                and len(eqn.invars) == 3
                and eqn.invars[0] is mask_var
                and (eqn.invars[1] is zero_var or self._is_lit(eqn.invars[1], 0.0))
                and eqn.invars[2] is chol_var
            ):
                out_var = eqn.outvars[0]
            elif (
                p in ("jit", "pjit")
                and mask_var is not None
                and chol_var is not None
                and len(eqn.invars) == 3
                and eqn.invars[0] is mask_var
                and eqn.invars[1] is chol_var
                and (eqn.invars[2] is zero_var or self._is_lit(eqn.invars[2], 0.0))
            ):
                sub = eqn.params.get("jaxpr")
                sub_jx = getattr(sub, "jaxpr", sub)
                if sub_jx is not None and self._match_where_jaxpr(sub_jx):
                    out_var = eqn.outvars[0]
                else:
                    return False
            else:
                return False
        return chol_var is not None and (out_var is jaxpr.outvars[0] or chol_var is jaxpr.outvars[0])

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
        inner_consts = tuple(getattr(sub_closed, "consts", ()))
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
                    x = self._lift_const_array(ins[0])
                    if sm_axes != (len(x.shape) - 1,):
                        raise UnsupportedNumPyroModelError(
                            f"jax.nn.softmax over axis {sm_axes} is not supported; "
                            "only the last axis (-1) is supported"
                        )
                    if not x.dims or x.dims[-1] is None:
                        raise UnsupportedNumPyroModelError(
                            "jax.nn.softmax requires a named last dimension"
                        )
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

                # 3. Exact logsumexp (any named axis or subset of axes, including non-trailing / repeated dims!)
                lse_axes = self._match_logsumexp_jaxpr(inner_jaxpr)
                if lse_axes is not None:
                    x = ins[0]
                    if x.const_val is not None:
                        m = np.max(x.const_val, axis=lse_axes, keepdims=True)
                        cval = np.squeeze(m, axis=lse_axes) + np.log(
                            np.sum(np.exp(x.const_val - m), axis=lse_axes)
                        )
                        cnode = self._const_node(np.asarray(cval, dtype=out_dtype))
                        cnode.dims = tuple(d for i, d in enumerate(x.dims) if i not in lse_axes)
                        return [cnode]
                    x = self._lift_const_array(x)
                    if any(a < 0 or a >= len(x.shape) for a in lse_axes):
                        raise UnsupportedNumPyroModelError(
                            f"logsumexp axes {lse_axes} out of range for shape {x.shape}"
                        )
                    singleton_axes = tuple(
                        a for a in lse_axes if x.dims[a] is None and x.shape[a] == 1
                    )
                    real_axes = tuple(a for a in lse_axes if a not in singleton_axes)
                    rem_dims = tuple(d for i, d in enumerate(x.dims) if i not in lse_axes)
                    work_expr = (
                        self._squeeze_axes_expr(x.expr, len(x.shape), singleton_axes)
                        if singleton_axes
                        else x.expr
                    )
                    if not real_axes:
                        return [_Node(work_expr, out_shape, rem_dims, out_dtype)]
                    if any(x.dims[a] is None for a in real_axes):
                        raise UnsupportedNumPyroModelError(
                            "logsumexp requires named dimension(s) on all reduced axes"
                        )
                    shifted_real = tuple(
                        a - sum(1 for s in singleton_axes if s < a) for a in real_axes
                    )
                    if (
                        len(shifted_real) == len(x.shape) - len(singleton_axes)
                        and not self._contains_op(work_expr, {"axis_map"})
                        and not self._has_trailing_partial_index(work_expr)
                    ):
                        return [
                            _Node(
                                _SymExpr("log_sum_exp", (work_expr,), dims=()),
                                out_shape,
                                (),
                                out_dtype,
                            )
                        ]
                    return [
                        _Node(
                            _SymExpr("log_sum_exp_axes", (work_expr, shifted_real)),
                            out_shape,
                            rem_dims,
                            out_dtype,
                        )
                    ]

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

                # 5. Exact jax.scipy.special.log_ndtr / ndtr (verified primal + JVP jaxpr!)
                special_kind = self._match_special_custom_jvp(
                    params, inner_jaxpr, inner_consts, ins[0].shape, ins[0].dtype
                )
                if special_kind is not None:
                    x = ins[0]
                    if x.const_val is not None:
                        import jax.scipy.special as jsp

                        fn_s = jsp.log_ndtr if special_kind == "log_ndtr" else jsp.ndtr
                        cval = np.asarray(
                            fn_s(self.jnp.asarray(x.const_val, dtype=self.jnp.float64)),
                            dtype=out_dtype,
                        )
                        cnode = self._const_node(cval)
                        cnode.dims = x.dims
                        return [cnode]
                    if self.jax.config.jax_enable_x64 and out_dtype == np.dtype(np.float32):
                        raise UnsupportedNumPyroModelError(
                            f"float32 arithmetic ({special_kind!r}) is not supported when jax_enable_x64=True; "
                            "use float64 inputs and constants"
                        )
                    x = self._lift_const_array(x)
                    sym_op = "log_ndtr" if special_kind == "log_ndtr" else "normal_cdf"
                    return [_Node(_SymExpr(sym_op, (x.expr,)), out_shape, x.dims, out_dtype)]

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
                "softmax/softplus/logit/relu/logsumexp/log_ndtr/ndtr are supported)"
            )

        # ---- Pure `jit` / `pjit` / `xla_call`: NEVER match by name!
        # Recognize exact structural 1D main-diagonal `jnp.diag` and symmetric `jnp.linalg.cholesky`,
        # otherwise inline `inner_jaxpr`.
        if len(ins) == 1 and self._match_diag_jaxpr(inner_jaxpr, ins[0], out_shape):
            x = self._lift_const_array(ins[0])
            if x.dims[0] is None:
                raise UnsupportedNumPyroModelError("jnp.diag requires a vector with a named dim")
            return [
                _Node(
                    expr=_SymExpr("diag", (x.expr,), dims=(x.dims[0],)),
                    shape=out_shape,
                    dims=(x.dims[0], x.dims[0]),
                    dtype=out_dtype,
                )
            ]

        if len(ins) == 1 and self._match_cholesky_jaxpr(inner_jaxpr, ins[0], out_shape):
            x = ins[0]
            if x.const_val is not None:
                arr = np.asarray(x.const_val, dtype=np.float64)
                if not np.array_equal(arr, arr.T):
                    raise UnsupportedNumPyroModelError(
                        "jnp.linalg.cholesky requires a strictly symmetric matrix"
                    )
                try:
                    chol = np.linalg.cholesky(arr)
                except np.linalg.LinAlgError as exc:
                    raise UnsupportedNumPyroModelError(
                        f"constant matrix passed to cholesky is not positive definite: {exc}"
                    ) from exc
                cnode = self._const_node(np.asarray(chol, dtype=out_dtype))
                cnode.dims = x.dims
                return [cnode]
            x = self._lift_const_array(x)
            if not self._is_proven_symmetric(x):
                raise UnsupportedNumPyroModelError(
                    "jnp.linalg.cholesky requires a proven symmetric matrix "
                    "(JAX symmetrizes asymmetric inputs via 0.5 * (K + K.T))"
                )
            if x.dims[0] is None or x.dims[1] is None:
                raise UnsupportedNumPyroModelError(
                    "jnp.linalg.cholesky requires named square matrix dimensions"
                )
            u_dim = self._try_unify_dims(x.dims[0], x.dims[1])
            if u_dim is None:
                raise UnsupportedNumPyroModelError(
                    f"jnp.linalg.cholesky requires matching square dims, got {x.dims}"
                )
            return [_Node(_SymExpr("cholesky", (x.expr,)), out_shape, (u_dim, u_dim), out_dtype)]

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
        # Constant-folded integer array index normalization:
        # `pred = (idx < 0)`, `on_false = idx`, `on_true = idx + size`
        if (
            pred.const_val is not None
            and on_false.const_val is not None
            and on_true.const_val is not None
            and pred.dtype.kind == "b"
            and on_false.dtype.kind in ("i", "u")
            and on_true.dtype.kind in ("i", "u")
            and on_false.const_val.shape == on_true.const_val.shape
            and on_false.const_val.ndim >= 1
        ):
            np = self.np
            if np.array_equal(pred.const_val, on_false.const_val < 0):
                diff = on_true.const_val.astype(np.int64) - on_false.const_val.astype(np.int64)
                flat = diff.reshape(-1)
                if flat.size > 0 and int(flat[0]) > 0 and bool(np.all(flat == flat[0])):
                    return on_false, int(flat[0])
        return None

    def _eval_dynamic_slice(
        self,
        operand: _Node,
        start_indices: list[_Node],
        params: dict[str, Any],
        out_shape: tuple[int, ...],
        out_dtype: np.dtype[Any],
    ) -> _Node:
        np = self.np
        slice_sizes = tuple(int(s) for s in params["slice_sizes"])
        if len(start_indices) != len(operand.shape) or len(slice_sizes) != len(operand.shape):
            raise UnsupportedNumPyroModelError(
                f"dynamic_slice rank mismatch: operand shape {operand.shape}, "
                f"slice_sizes={slice_sizes}, start_indices={len(start_indices)}"
            )
        if operand.const_val is not None and all(s.const_val is not None for s in start_indices):
            slices = []
            for ax, (s_idx, sz, dim_sz) in enumerate(zip(start_indices, slice_sizes, operand.shape)):
                st = int(_constant_scalar(s_idx.const_val))
                st = max(0, min(st, dim_sz - sz))
                slices.append(slice(st, st + sz))
            cval = np.asarray(operand.const_val[tuple(slices)], dtype=out_dtype).copy()
            return self._const_node(cval)

        operand = self._lift_const_array(operand)
        pairs: list[tuple[int, Any]] = []
        new_dims: list[str | None] = list(operand.dims)

        for ax, (s_idx, sz, dim_sz) in enumerate(zip(start_indices, slice_sizes, operand.shape)):
            if sz == dim_sz:
                c0 = _constant_scalar(s_idx.const_val)
                if c0 is None or int(c0) != 0:
                    raise UnsupportedNumPyroModelError(
                        f"dynamic_slice full axis {ax} must have start index 0, got {s_idx.expr!r}"
                    )
                continue
            if sz != 1:
                raise UnsupportedNumPyroModelError(
                    f"dynamic_slice with non-unit slice_size={sz} on axis {ax} is not supported"
                )
            target_dim = operand.dims[ax]
            if target_dim is None:
                raise UnsupportedNumPyroModelError(
                    f"dynamic_slice cannot index unnamed axis {ax} of shape {operand.shape}"
                )
            orig = s_idx.is_jax_index_norm_of
            if orig is not None:
                if s_idx.index_norm_size != dim_sz:
                    raise UnsupportedNumPyroModelError(
                        f"dynamic_slice index normalization size {s_idx.index_norm_size} "
                        f"does not match axis size {dim_sz}"
                    )
                idx_expr = self._resolve_scalar_index_node(orig, target_dim, dim_sz)
            else:
                ci = _constant_scalar(s_idx.const_val)
                if ci is not None and not isinstance(ci, bool) and int(ci) == ci:
                    ci_i = int(ci)
                    if not (0 <= ci_i < dim_sz):
                        raise UnsupportedNumPyroModelError(
                            f"dynamic_slice index {ci_i} out of bounds for dim {target_dim!r} (size {dim_sz})"
                        )
                    self.seq_dims.add(target_dim)
                    idx_expr = ci_i
                elif s_idx.gather_only_cast_error is not None:
                    raise UnsupportedNumPyroModelError(s_idx.gather_only_cast_error)
                else:
                    raise UnsupportedNumPyroModelError(
                        f"dynamic_slice with unvalidated non-constant index on axis {ax} is not supported"
                    )
            pairs.append((ax, idx_expr))
            new_dims[ax] = None

        if not pairs:
            return operand
        return _Node(
            expr=_SymExpr("dyn_slice", (operand.expr, tuple(pairs))),
            shape=out_shape,
            dims=tuple(new_dims),
            dtype=out_dtype,
        )

    def _resolve_scalar_index_node(
        self, orig: _Node, target_dim: str, dim_sz: int
    ) -> Any:
        """Validate a scalar integer index node `orig` indexing `target_dim` (size `dim_sz`)."""
        np = self.np
        if orig.const_val is not None:
            ci = _constant_scalar(orig.const_val)
            if ci is None or isinstance(ci, bool) or int(ci) != ci:
                raise UnsupportedNumPyroModelError(
                    f"index value must be an integer, got {ci!r}"
                )
            ci_i = int(ci)
            if not (0 <= ci_i < dim_sz):
                raise UnsupportedNumPyroModelError(
                    f"index {ci_i} out of bounds for dim {target_dim!r} (size {dim_sz})"
                )
            self.seq_dims.add(target_dim)
            return ci_i

        # Identify backing integer data array if `orig` came from a data/lifted ref or scan element
        arr_ref: str | None = orig.origin_array_ref
        if arr_ref is None and _is_op(orig.expr, "ref"):
            arr_ref = str(orig.expr.name)
        elif (
            arr_ref is None
            and _is_op(orig.expr, "index")
            and _is_op(orig.expr.args[0], "ref")
        ):
            arr_ref = str(orig.expr.args[0].name)

        if arr_ref is not None:
            if arr_ref in self.latent_num_names:
                raise UnsupportedNumPyroModelError(
                    f"indexing by latent variable {arr_ref!r} is not supported"
                )
            raw_arr = self.raw_data_arrays.get(arr_ref)
            if raw_arr is not None:
                if raw_arr.dtype.kind not in ("i", "u"):
                    raise UnsupportedNumPyroModelError(
                        f"index array {arr_ref!r} must have integer dtype, got {raw_arr.dtype}"
                    )
                if np.any(raw_arr < 0) or np.any(raw_arr >= dim_sz):
                    raise UnsupportedNumPyroModelError(
                        f"index array {arr_ref!r} has out-of-range or negative indices "
                        f"for dim {target_dim!r} (size {dim_sz})"
                    )
            prev_dim = self.index_of.get(arr_ref)
            if prev_dim is None:
                self.index_of[arr_ref] = target_dim
            else:
                u = self._try_unify_dims(prev_dim, target_dim)
                if u is None:
                    raise UnsupportedNumPyroModelError(
                        f"index data {arr_ref!r} indexes both {prev_dim!r} and {target_dim!r}"
                    )
                self.index_of[arr_ref] = u
            return orig.expr

        if orig.dtype.kind in ("i", "u"):
            self.seq_dims.add(target_dim)
            if orig.dtype.kind == "i" and not _is_op(orig.expr, "scan_idx"):
                # Preserve JAX negative-index wraparound `select(idx < 0, idx + dim_sz, idx)`
                # on non-proven-nonnegative computed signed integer indices.
                return _SymExpr(
                    "select",
                    (
                        _SymExpr("lt", (orig.expr, 0)),
                        _SymExpr("add", (orig.expr, dim_sz)),
                        orig.expr,
                    ),
                )
            return orig.expr

        raise UnsupportedNumPyroModelError(
            f"computed/non-integer dynamic index {orig.expr!r} is not supported"
        )

    def _subst_sym_expr(self, expr: Any, mapping: dict[tuple[str, str], Any]) -> Any:
        """Substitute `scan_carry` / `scan_idx` / `ref` nodes according to `mapping`."""
        if not isinstance(expr, _SymExpr):
            return expr
        if expr.op in ("scan_carry", "scan_idx", "ref") and expr.name is not None:
            key = (expr.op, str(expr.name))
            if key in mapping:
                return mapping[key]
            return expr
        if expr.op == "scan":
            seq_d, t_v, c_v, init_e, body_e, coll = expr.args
            new_init = self._subst_sym_expr(init_e, mapping)
            inner_map = {
                k: v
                for k, v in mapping.items()
                if k not in {("scan_idx", str(t_v)), ("scan_carry", str(c_v))}
            }
            new_body = self._subst_sym_expr(body_e, inner_map)
            return _SymExpr("scan", (seq_d, t_v, c_v, new_init, new_body, coll), dims=expr.dims)
        if expr.op == "concat":
            dim, sizes, *parts = expr.args
            return _SymExpr(
                "concat",
                (dim, sizes, *(self._subst_sym_expr(p, mapping) for p in parts)),
                dims=expr.dims,
            )
        if expr.op == "stack":
            axis, *parts = expr.args
            return _SymExpr(
                "stack",
                (axis, *(self._subst_sym_expr(p, mapping) for p in parts)),
                dims=expr.dims,
            )
        if expr.op == "axis_map":
            inner_e, positions, out_rank = expr.args
            return _SymExpr(
                "axis_map", (self._subst_sym_expr(inner_e, mapping), positions, out_rank), dims=expr.dims
            )
        if expr.op == "log_sum_exp_axes":
            inner_e, axes = expr.args
            return _SymExpr(
                "log_sum_exp_axes", (self._subst_sym_expr(inner_e, mapping), axes), dims=expr.dims
            )
        if expr.op == "dyn_slice":
            base_e, pairs = expr.args
            new_pairs = tuple((ax, self._subst_sym_expr(ie, mapping)) for ax, ie in pairs)
            return _SymExpr("dyn_slice", (self._subst_sym_expr(base_e, mapping), new_pairs), dims=expr.dims)
        return _SymExpr(
            expr.op,
            tuple(self._subst_sym_expr(a, mapping) for a in expr.args),
            name=expr.name,
            dims=expr.dims,
        )

    def _ensure_named_carry_node(self, node: _Node, hint: str) -> tuple[_Node, tuple[str, ...]]:
        """Ensure a scan carry node has concrete named dims and a `.num`-renderable init expr."""
        if _is_op(node.expr, "const_array"):
            node = self._lift_const_array(node)
        dims_list: list[str] = []
        for ax, (sz, d) in enumerate(zip(node.shape, node.dims)):
            if sz <= 0:
                raise UnsupportedNumPyroModelError(
                    f"jax.lax.scan carry with zero-sized axis {node.shape} is not supported"
                )
            if d is None:
                dims_list.append(self._create_anon_dim(f"{hint}_d{ax}", int(sz)))
            else:
                dims_list.append(str(self._resolve_dim(d)))
        c_dims = tuple(dims_list)
        expr = node.expr
        if c_dims and _is_scalar(expr):
            expr = _SymExpr("const_fill", (_py_scalar(expr),), dims=c_dims)
        return _Node(expr, node.shape, c_dims, node.dtype, const_val=node.const_val), c_dims

    def _pack_carry_exprs(
        self,
        exprs: list[Any],
        shapes: list[tuple[int, ...]],
        dims_list: list[tuple[str, ...]],
        pack_dim: str,
        *,
        is_int: bool = False,
    ) -> _SymExpr:
        """Pack multiple scalar/1D carry expressions into one 1D vector over `pack_dim`."""
        self.seq_dims.add(pack_dim)
        self.scan_counter += 1
        p_var = _sanitize_ident(f"sp_{self.scan_counter}", self.used_idents, prefix="sp_")
        p_idx = _SymExpr("scan_idx", name=p_var, dims=(pack_dim,))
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
                    local_i: Any = _SymExpr("select", (_SymExpr("lt", (p_idx, sz)), p_idx, 0))
                elif j == len(exprs) - 1:
                    local_i = _SymExpr(
                        "select",
                        (_SymExpr("lt", (p_idx, off)), 0, _SymExpr("sub", (p_idx, off))),
                    )
                else:
                    in_rng = _SymExpr(
                        "and",
                        (_SymExpr("ge", (p_idx, off)), _SymExpr("lt", (p_idx, off + sz))),
                    )
                    local_i = _SymExpr("select", (in_rng, _SymExpr("sub", (p_idx, off)), 0))
                pieces.append(self._make_index_expr(e, [local_i]))
            else:
                raise UnsupportedNumPyroModelError(
                    f"multi-element jax.lax.scan carry with rank-{len(sh)} element shape {sh} is not supported"
                )
        body = pieces[-1]
        for j in range(len(pieces) - 2, -1, -1):
            bound = offsets[j] + sizes[j]
            body = _SymExpr("select", (_SymExpr("lt", (p_idx, bound)), pieces[j], body))
        zero_lit: Any = 0 if is_int else 0.0
        return _SymExpr("scan", (pack_dim, p_var, "_", zero_lit, body, True), dims=(pack_dim,))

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
            return self._make_index_expr(packed_expr, [offset])
        if len(shape) == 1:
            d0 = dims[0]
            self.seq_dims.add(d0)
            self.scan_counter += 1
            k_var = _sanitize_ident(f"uk_{self.scan_counter}", self.used_idents, prefix="uk_")
            k_idx = _SymExpr("scan_idx", name=k_var, dims=(d0,))
            idx_e = _SymExpr("add", (k_idx, offset)) if offset != 0 else _SymExpr("add", (k_idx, 0))
            elem = self._make_index_expr(packed_expr, [idx_e])
            zero_lit: Any = 0 if is_int else 0.0
            return _SymExpr("scan", (d0, k_var, "_", zero_lit, elem, True), dims=(d0,))
        raise UnsupportedNumPyroModelError(
            f"multi-element jax.lax.scan carry with rank-{len(shape)} element shape {shape} is not supported"
        )

    def _eval_scan(
        self,
        ins: list[_Node],
        params: dict[str, Any],
        outvars: list[Any],
    ) -> list[_Node]:
        """Lower a pure `jax.lax.scan` primitive to `.num` `scan` / `scan_all`."""
        np = self.np
        sub_closed = params.get("jaxpr")
        if sub_closed is None:
            raise UnsupportedNumPyroModelError("jax.lax.scan missing inner jaxpr")
        inner_jaxpr = getattr(sub_closed, "jaxpr", sub_closed)
        inner_consts = tuple(getattr(sub_closed, "consts", ()))

        # Fail closed on side-effecting scan bodies.
        effects = getattr(inner_jaxpr, "effects", ())
        if effects:
            raise UnsupportedNumPyroModelError(
                f"jax.lax.scan body contains unsupported effects: {effects!r}"
            )

        length = params.get("length")
        if not isinstance(length, (int, np.integer)) or isinstance(length, bool) or int(length) < 0:
            raise UnsupportedNumPyroModelError(
                f"jax.lax.scan requires a static non-negative integer length, got {length!r}"
            )
        length = int(length)

        reverse = bool(params.get("reverse", False))
        unroll = params.get("unroll", 1)
        if not isinstance(unroll, (bool, int, np.integer)):
            raise UnsupportedNumPyroModelError(
                f"jax.lax.scan has unsupported unroll parameter {unroll!r}"
            )

        # Partition inputs into (consts, carry, xs) across both JAX <=0.6 and JAX 0.12+ schemas.
        if "num_consts" in params and "num_carry" in params:
            num_consts = int(params["num_consts"])
            num_carry = int(params["num_carry"])
            num_xs = len(ins) - num_consts - num_carry
        elif "ft_in" in params:
            ft_elts = getattr(params["ft_in"], "elts", params["ft_in"])
            if isinstance(ft_elts, (tuple, list)) and len(ft_elts) == 3:
                ft_c, ft_carry, ft_xs = ft_elts
                num_consts = _count_ft_leaves(ft_c)
                num_carry = _count_ft_leaves(ft_carry)
                num_xs = _count_ft_leaves(ft_xs)
            else:
                raise UnsupportedNumPyroModelError(
                    f"cannot determine jax.lax.scan input layout from ft_in={params['ft_in']!r}"
                )
        else:
            raise UnsupportedNumPyroModelError(
                f"cannot determine jax.lax.scan input layout from params {sorted(params.keys())}"
            )

        if num_consts < 0 or num_carry < 0 or num_xs < 0 or (num_consts + num_carry + num_xs) != len(ins):
            raise UnsupportedNumPyroModelError(
                f"jax.lax.scan input partition mismatch: consts={num_consts}, carry={num_carry}, "
                f"xs={num_xs}, total={len(ins)}"
            )
        if len(inner_jaxpr.invars) != len(ins):
            raise UnsupportedNumPyroModelError(
                f"jax.lax.scan body invars ({len(inner_jaxpr.invars)}) != inputs ({len(ins)})"
            )
        num_ys = len(inner_jaxpr.outvars) - num_carry
        if num_ys < 0 or len(outvars) != len(inner_jaxpr.outvars):
            raise UnsupportedNumPyroModelError(
                f"jax.lax.scan output arity mismatch: outvars={len(outvars)}, body_out={len(inner_jaxpr.outvars)}"
            )

        const_ins = ins[:num_consts]
        carry_ins = ins[num_consts : num_consts + num_carry]
        xs_ins = ins[num_consts + num_carry :]

        # Validate xs leading length matches `length`.
        for xi, x_node in enumerate(xs_ins):
            if len(x_node.shape) < 1 or x_node.shape[0] != length:
                raise UnsupportedNumPyroModelError(
                    f"jax.lax.scan xs[{xi}] shape {x_node.shape} does not match length {length}"
                )

        if length == 0:
            if num_ys > 0:
                raise UnsupportedNumPyroModelError(
                    "jax.lax.scan with length=0 and non-empty ys outputs is not supported in .num"
                )
            return list(carry_ins)

        # Resolve or create the sequence dim `seq_dim` of size `length`.
        seq_dim: str | None = None
        lifted_xs: list[_Node] = []
        for xi, x_node in enumerate(xs_ins):
            if _is_op(x_node.expr, "const_array"):
                target_d = (seq_dim, *x_node.dims[1:]) if seq_dim is not None else None
                x_node = self._lift_const_array(x_node, target_d)
            if x_node.dims and x_node.dims[0] is not None:
                d0 = str(self._resolve_dim(x_node.dims[0]))
                if seq_dim is None:
                    seq_dim = d0
                else:
                    u = self._try_unify_dims(seq_dim, d0)
                    if u is not None:
                        seq_dim = u
                    else:
                        # Distinct user plate dim of same length: keep `seq_dim` and index via `t + 0`.
                        self.seq_dims.add(d0)
            lifted_xs.append(x_node)
        if seq_dim is None:
            seq_dim = self._create_anon_dim(f"scan_{length}", length)
        self.seq_dims.add(seq_dim)

        # Allocate fresh scan loop variable `t_var` and per-step index expression.
        self.scan_counter += 1
        t_var = _sanitize_ident(f"t_{self.scan_counter}", self.used_idents, prefix="t_")
        t_idx_expr = _SymExpr("scan_idx", name=t_var, dims=(seq_dim,))
        step_idx_expr: Any = (
            _SymExpr("sub", (length - 1, t_idx_expr)) if reverse else t_idx_expr
        )

        # Build per-step xs nodes `x_t` inside the scan body.
        x_step_nodes: list[_Node] = []
        for x_node in lifted_xs:
            elem_shape = x_node.shape[1:]
            elem_dims = x_node.dims[1:]
            if x_node.const_val is not None and not _is_op(x_node.expr, "ref"):
                # Uniform constant array (e.g. jnp.ones((T,))): constant element directly!
                elem_cval = np.asarray(x_node.const_val[0], dtype=x_node.dtype)
                x_step_nodes.append(self._const_node(elem_cval))
                continue
            x_d0 = x_node.dims[0]
            if x_d0 is not None:
                r_xd0 = str(self._resolve_dim(x_d0))
                if reverse or r_xd0 != str(self._resolve_dim(seq_dim)):
                    self.seq_dims.add(r_xd0)
                    idx_for_x: Any = (
                        step_idx_expr if reverse else _SymExpr("add", (t_idx_expr, 0))
                    )
                else:
                    idx_for_x = t_idx_expr
            else:
                raise UnsupportedNumPyroModelError(
                    "jax.lax.scan sequence input has unnamed leading dimension"
                )
            origin_ref = str(x_node.expr.name) if _is_op(x_node.expr, "ref") else None
            elem_expr = self._make_index_expr(
                x_node.expr, [idx_for_x, *([slice(None)] * len(elem_shape))]
            )
            x_step_nodes.append(
                _Node(
                    expr=elem_expr,
                    shape=elem_shape,
                    dims=elem_dims,
                    dtype=x_node.dtype,
                    const_val=None,
                    origin_array_ref=origin_ref,
                )
            )

        # Prepare carry inputs & carry binder placeholders.
        norm_carries: list[_Node] = []
        carry_dims_list: list[tuple[str, ...]] = []
        carry_vars: list[str] = []
        carry_nodes: list[_Node] = []
        for ci, c_node in enumerate(carry_ins):
            nc, c_dims = self._ensure_named_carry_node(c_node, f"carry_{self.scan_counter}_{ci}")
            norm_carries.append(nc)
            carry_dims_list.append(c_dims)
            self.scan_counter += 1
            c_var = _sanitize_ident(f"c_{self.scan_counter}", self.used_idents, prefix="c_")
            carry_vars.append(c_var)
            self.scan_var_dims[c_var] = c_dims
            carry_nodes.append(
                _Node(
                    expr=_SymExpr("scan_carry", name=c_var, dims=c_dims),
                    shape=nc.shape,
                    dims=c_dims,
                    dtype=nc.dtype,
                    const_val=None,
                )
            )

        # Evaluate scan body Jaxpr once symbolically!
        sub_env: dict[Any, _Node] = {}
        for cvar, cval in zip(inner_jaxpr.constvars, inner_consts):
            sub_env[cvar] = self._const_node(_to_numpy(cval))
        for ivar, inode in zip(
            inner_jaxpr.invars, [*const_ins, *carry_nodes, *x_step_nodes]
        ):
            sub_env[ivar] = inode
        # Evaluate ALL equations in the scan body (including checks for unsupported ops).
        self._eval_eqns(inner_jaxpr.eqns, sub_env, live_only_jaxpr=inner_jaxpr)
        body_outs = [self._lookup_atom(atom, sub_env) for atom in inner_jaxpr.outvars]

        carry_outs = body_outs[:num_carry]
        ys_outs = body_outs[num_carry:]

        # Validate carry output shapes, dtypes, and unify dims with carry inputs.
        for ci, (c_in, c_out, c_dims) in enumerate(zip(norm_carries, carry_outs, carry_dims_list)):
            if c_out.shape != c_in.shape:
                raise UnsupportedNumPyroModelError(
                    f"jax.lax.scan carry[{ci}] shape changed from {c_in.shape} to {c_out.shape}"
                )
            if c_in.dtype.kind != c_out.dtype.kind:
                raise UnsupportedNumPyroModelError(
                    f"jax.lax.scan carry[{ci}] dtype kind changed from {c_in.dtype} to {c_out.dtype}"
                )
            if _is_op(c_out.expr, "const_array"):
                c_out = self._lift_const_array(c_out, c_dims)
                carry_outs[ci] = c_out
            for ax, (d_in, d_out) in enumerate(zip(c_dims, c_out.dims)):
                if d_out is not None:
                    u = self._try_unify_dims(d_in, d_out)
                    if u is None:
                        raise UnsupportedNumPyroModelError(
                            f"jax.lax.scan carry[{ci}] axis {ax} dim mismatch: {d_in!r} vs {d_out!r}"
                        )
            # Refresh canonical carry dims after unification
            new_cd = self._resolve_dims(c_dims)
            carry_dims_list[ci] = new_cd
            self.scan_var_dims[carry_vars[ci]] = new_cd
            if new_cd and _is_scalar(c_out.expr):
                carry_outs[ci] = _Node(
                    _SymExpr("const_fill", (_py_scalar(c_out.expr),), dims=new_cd),
                    c_out.shape,
                    new_cd,
                    c_out.dtype,
                )

        # Prepare ys outputs (lift constants, ensure named dims).
        ys_dims_list: list[tuple[str, ...]] = []
        for yi, y_out in enumerate(ys_outs):
            yn, y_dims = self._ensure_named_carry_node(y_out, f"scan_y_{self.scan_counter}_{yi}")
            ys_outs[yi] = yn
            ys_dims_list.append(y_dims)

        def _zero_init_for_dtype(dims: tuple[str, ...], dtype: Any) -> Any:
            z_lit: Any = 0 if getattr(dtype, "kind", "") in ("i", "u") else 0.0
            return _SymExpr("const_fill", (z_lit,), dims=dims) if dims else z_lit

        def _maybe_reverse_y(y_expr: Any, y_dims: tuple[str, ...], y_dtype: Any) -> Any:
            if not reverse:
                return y_expr
            self.scan_counter += 1
            rv = _sanitize_ident(f"r_{self.scan_counter}", self.used_idents, prefix="r_")
            r_idx = _SymExpr("scan_idx", name=rv, dims=(seq_dim,))
            rev_i = _SymExpr("sub", (length - 1, r_idx))
            elem = self._make_index_expr(y_expr, [rev_i, *([slice(None)] * len(y_dims))])
            zero_init = _zero_init_for_dtype(y_dims, y_dtype)
            return _SymExpr(
                "scan", (seq_dim, rv, "_", zero_init, elem, True), dims=(seq_dim, *y_dims)
            )

        out_nodes_result: list[_Node] = []

        # ---- Case 0: zero carries (pure map over xs -> ys via scan_all)
        if num_carry == 0:
            for yi, (y_out, y_dims) in enumerate(zip(ys_outs, ys_dims_list)):
                zero_init = _zero_init_for_dtype(y_dims, y_out.dtype)
                y_scan = _SymExpr(
                    "scan",
                    (seq_dim, t_var, "_", zero_init, y_out.expr, True),
                    dims=(seq_dim, *y_dims),
                )
                y_final = _maybe_reverse_y(y_scan, y_dims, y_out.dtype)
                out_nodes_result.append(
                    _Node(y_final, (length, *y_out.shape), (seq_dim, *y_dims), y_out.dtype)
                )
            return out_nodes_result

        # ---- Case 1: single carry
        if num_carry == 1:
            c_in = norm_carries[0]
            c_out = carry_outs[0]
            c_dims = carry_dims_list[0]
            c_var = carry_vars[0]
            if num_ys == 0:
                scan_e = _SymExpr(
                    "scan",
                    (seq_dim, t_var, c_var, c_in.expr, c_out.expr, False),
                    dims=c_dims,
                )
                return [_Node(scan_e, c_in.shape, c_dims, c_in.dtype)]

            # Collect full carry trajectory with `scan_all` so final carry AND arbitrary `ys` work!
            all_c = _SymExpr(
                "scan",
                (seq_dim, t_var, c_var, c_in.expr, c_out.expr, True),
                dims=(seq_dim, *c_dims),
            )
            final_c = self._make_index_expr(
                all_c, [length - 1, *([slice(None)] * len(c_dims))]
            )
            out_nodes_result.append(_Node(final_c, c_in.shape, c_dims, c_in.dtype))

            # Reconstruct each `y_j`: direct alias if `y == carry_out`, else `scan_all` reading prev carry!
            self.scan_counter += 1
            t_var_y = _sanitize_ident(f"ty_{self.scan_counter}", self.used_idents, prefix="t_")
            t_idx_y = _SymExpr("scan_idx", name=t_var_y, dims=(seq_dim,))
            prev_t_clamped = _SymExpr(
                "select",
                (_SymExpr("eq", (t_idx_y, 0)), 0, _SymExpr("sub", (t_idx_y, 1))),
            )
            prev_c_at_t = _SymExpr(
                "select",
                (
                    _SymExpr("eq", (t_idx_y, 0)),
                    c_in.expr,
                    self._make_index_expr(all_c, [prev_t_clamped, *([slice(None)] * len(c_dims))]),
                ),
            )
            for yi, (y_out, y_dims) in enumerate(zip(ys_outs, ys_dims_list)):
                if _cse_key(y_out.expr) == _cse_key(c_out.expr):
                    y_raw = all_c
                else:
                    y_body = self._subst_sym_expr(
                        y_out.expr,
                        {("scan_carry", c_var): prev_c_at_t, ("scan_idx", t_var): t_idx_y},
                    )
                    zero_init = _zero_init_for_dtype(y_dims, y_out.dtype)
                    y_raw = _SymExpr(
                        "scan",
                        (seq_dim, t_var_y, "_", zero_init, y_body, True),
                        dims=(seq_dim, *y_dims),
                    )
                y_final = _maybe_reverse_y(y_raw, y_dims, y_out.dtype)
                out_nodes_result.append(
                    _Node(y_final, (length, *y_out.shape), (seq_dim, *y_dims), y_out.dtype)
                )
            return out_nodes_result

        # ---- Case 2: multi-element carry (pack into 1D flat carry vector over `pack_dim`)
        carry_kind_tags: set[str] = set()
        for ci, c_in in enumerate(norm_carries):
            if c_in.dtype.kind not in ("f", "i", "u"):
                raise UnsupportedNumPyroModelError(
                    f"multi-element jax.lax.scan carry[{ci}] has unsupported dtype {c_in.dtype}"
                )
            carry_kind_tags.add("int" if c_in.dtype.kind in ("i", "u") else "float")
            if len(c_in.shape) > 1:
                raise UnsupportedNumPyroModelError(
                    f"multi-element jax.lax.scan carry[{ci}] with rank-{len(c_in.shape)} shape "
                    f"{c_in.shape} is not supported (only scalar and 1D carries are supported)"
                )
        if len(carry_kind_tags) > 1:
            raise UnsupportedNumPyroModelError(
                "multi-element jax.lax.scan CarryPack with mixed integer and floating-point carries is not supported"
            )
        pack_is_int = "int" in carry_kind_tags
        pack_zero: Any = 0 if pack_is_int else 0.0
        total_pack = sum(1 if not c.shape else int(c.shape[0]) for c in norm_carries)
        pack_dim = self._create_anon_dim(f"carry_pack_{total_pack}", total_pack)
        self.seq_dims.add(pack_dim)

        init_packed = self._pack_carry_exprs(
            [c.expr for c in norm_carries],
            [c.shape for c in norm_carries],
            carry_dims_list,
            pack_dim,
            is_int=pack_is_int,
        )
        self.scan_counter += 1
        pack_var = _sanitize_ident(f"cp_{self.scan_counter}", self.used_idents, prefix="cp_")
        self.scan_var_dims[pack_var] = (pack_dim,)
        pack_ref = _SymExpr("scan_carry", name=pack_var, dims=(pack_dim,))

        # Map each individual `carry_vars[i]` -> unpacked view of `pack_ref`
        unpack_map: dict[tuple[str, str], Any] = {}
        offsets_c: list[int] = []
        off = 0
        for ci, (c_var, c_in, c_dims) in enumerate(zip(carry_vars, norm_carries, carry_dims_list)):
            offsets_c.append(off)
            unpack_map[("scan_carry", c_var)] = self._unpack_carry_expr(
                pack_ref, off, c_in.shape, c_dims, pack_dim, is_int=pack_is_int
            )
            off += 1 if not c_in.shape else int(c_in.shape[0])

        subst_carry_outs = [self._subst_sym_expr(co.expr, unpack_map) for co in carry_outs]
        body_packed = self._pack_carry_exprs(
            subst_carry_outs,
            [c.shape for c in norm_carries],
            carry_dims_list,
            pack_dim,
            is_int=pack_is_int,
        )

        if num_ys == 0:
            final_packed = _SymExpr(
                "scan",
                (seq_dim, t_var, pack_var, init_packed, body_packed, False),
                dims=(pack_dim,),
            )
            for ci, (c_in, c_dims, c_off) in enumerate(zip(norm_carries, carry_dims_list, offsets_c)):
                u_expr = self._unpack_carry_expr(
                    final_packed, c_off, c_in.shape, c_dims, pack_dim, is_int=pack_is_int
                )
                out_nodes_result.append(_Node(u_expr, c_in.shape, c_dims, c_in.dtype))
            return out_nodes_result

        all_packed = _SymExpr(
            "scan",
            (seq_dim, t_var, pack_var, init_packed, body_packed, True),
            dims=(seq_dim, pack_dim),
        )
        final_packed = self._make_index_expr(all_packed, [length - 1, slice(None)])
        for ci, (c_in, c_dims, c_off) in enumerate(zip(norm_carries, carry_dims_list, offsets_c)):
            u_expr = self._unpack_carry_expr(
                final_packed, c_off, c_in.shape, c_dims, pack_dim, is_int=pack_is_int
            )
            out_nodes_result.append(_Node(u_expr, c_in.shape, c_dims, c_in.dtype))

        # Unpack each carry element directly from `init` vs `all_packed[prev_t, ...]` so `.num` never indexes a `select`!
        self.scan_counter += 1
        t_var_y = _sanitize_ident(f"ty_{self.scan_counter}", self.used_idents, prefix="t_")
        t_idx_y = _SymExpr("scan_idx", name=t_var_y, dims=(seq_dim,))
        prev_t_clamped = _SymExpr(
            "select",
            (_SymExpr("eq", (t_idx_y, 0)), 0, _SymExpr("sub", (t_idx_y, 1))),
        )
        ys_unpack_map: dict[tuple[str, str], Any] = {("scan_idx", t_var): t_idx_y}
        for ci, (c_var, c_in, c_dims, c_off) in enumerate(
            zip(carry_vars, norm_carries, carry_dims_list, offsets_c)
        ):
            if len(c_in.shape) == 0:
                prev_elem = _SymExpr(
                    "select",
                    (
                        _SymExpr("eq", (t_idx_y, 0)),
                        c_in.expr,
                        self._make_index_expr(all_packed, [prev_t_clamped, c_off]),
                    ),
                )
            else:
                d0 = c_dims[0]
                self.seq_dims.add(d0)
                self.scan_counter += 1
                kv = _sanitize_ident(f"uk_{self.scan_counter}", self.used_idents, prefix="k_")
                k_idx = _SymExpr("scan_idx", name=kv, dims=(d0,))
                row_elem = self._make_index_expr(
                    all_packed, [prev_t_clamped, _SymExpr("add", (k_idx, c_off))]
                )
                prev_vec = _SymExpr("scan", (d0, kv, "_", pack_zero, row_elem, True), dims=(d0,))
                prev_elem = _SymExpr(
                    "select",
                    (_SymExpr("eq", (t_idx_y, 0)), c_in.expr, prev_vec),
                )
            ys_unpack_map[("scan_carry", c_var)] = prev_elem
        for yi, (y_out, y_dims) in enumerate(zip(ys_outs, ys_dims_list)):
            y_body = self._subst_sym_expr(y_out.expr, ys_unpack_map)
            zero_init = _zero_init_for_dtype(y_dims, y_out.dtype)
            y_raw = _SymExpr(
                "scan",
                (seq_dim, t_var_y, "_", zero_init, y_body, True),
                dims=(seq_dim, *y_dims),
            )
            y_final = _maybe_reverse_y(y_raw, y_dims, y_out.dtype)
            out_nodes_result.append(
                _Node(y_final, (length, *y_out.shape), (seq_dim, *y_dims), y_out.dtype)
            )
        return out_nodes_result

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
        operand_is_concat = _is_op(operand.expr, "concat")

        for ax, part in zip(start_map, parts):
            target_dim = operand.dims[ax]
            assert target_dim is not None
            dim_size = operand.shape[ax]
            is_concat_axis = operand_is_concat and int(operand.expr.args[0]) == ax
            # Unwrap broadcast-to-(..., 1) wrapper if present; verify exact axis-size wraparound!
            orig = part.is_jax_index_norm_of
            if orig is not None:
                if part.index_norm_size != dim_size:
                    raise UnsupportedNumPyroModelError(
                        f"gather index normalization size {part.index_norm_size} does not match "
                        f"axis size {dim_size}"
                    )
                if _is_op(orig.expr, "const_array") or (
                    orig.const_val is not None and not _is_op(orig.expr, "ref")
                ):
                    # Closure-captured constant integer index array
                    assert orig.const_val is not None
                    raw_arr = orig.const_val
                    if raw_arr.dtype.kind not in ("i", "u"):
                        raise UnsupportedNumPyroModelError(
                            f"index array must have integer dtype, got {raw_arr.dtype}"
                        )
                    if np.any(raw_arr < 0) or np.any(raw_arr >= dim_size):
                        raise UnsupportedNumPyroModelError(
                            f"constant index array has out-of-range or negative indices "
                            f"for dim {target_dim!r} (size {dim_size})"
                        )
                    lifted_idx = self._lift_const_array(orig, force_int=True)
                    idx_name = str(lifted_idx.expr.name)
                    if not is_concat_axis:
                        prev_dim = self.index_of.get(idx_name)
                        if prev_dim is None:
                            self.index_of[idx_name] = target_dim
                        else:
                            u = self._try_unify_dims(prev_dim, target_dim)
                            if u is None:
                                raise UnsupportedNumPyroModelError(
                                    f"index data {idx_name!r} indexes both "
                                    f"{prev_dim!r} and {target_dim!r}"
                                )
                            self.index_of[idx_name] = u
                    elems[ax] = lifted_idx.expr
                    for d in lifted_idx.dims:
                        if d is not None and d not in index_dim_set:
                            index_dim_set.append(d)
                elif _is_op(orig.expr, "ref"):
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
                    if not is_concat_axis:
                        prev_dim = self.index_of.get(idx_name)
                        if prev_dim is None:
                            self.index_of[idx_name] = target_dim
                        else:
                            u = self._try_unify_dims(prev_dim, target_dim)
                            if u is None:
                                raise UnsupportedNumPyroModelError(
                                    f"index data {idx_name!r} indexes both "
                                    f"{prev_dim!r} and {target_dim!r}"
                                )
                            self.index_of[idx_name] = u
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

    def _make_index_expr(self, base: Any, elems: list[Any]) -> Any:
        # Static indexing into `axis_map(inner, positions, out_rank)`: map elems to inner axes!
        if _is_op(base, "axis_map"):
            inner_e, positions, out_rank = base.args
            if len(elems) == int(out_rank):
                mapped_elems = [elems[p] for p in positions]
                inner_idx = (
                    self._make_index_expr(inner_e, mapped_elems)
                    if any(e != slice(None) for e in mapped_elems)
                    else inner_e
                )
                kept_axes = [ax for ax in range(int(out_rank)) if elems[ax] == slice(None)]
                new_pos = tuple(
                    kept_axes.index(p) for p in positions if elems[p] == slice(None)
                )
                if not new_pos or (
                    len(new_pos) == len(kept_axes) and new_pos == tuple(range(len(kept_axes)))
                ):
                    return inner_idx
                return _SymExpr("axis_map", (inner_idx, new_pos, len(kept_axes)))
        # Static indexing into `transpose(M)`: swap the two indices -> `M[j, i]`!
        if _is_op(base, "transpose") and len(elems) == 2:
            return self._make_index_expr(base.args[0], [elems[1], elems[0]])
        # Static scalar indexing into `stack(axis, p0, ..., pk-1)`: pick piece directly!
        if _is_op(base, "stack"):
            axis = int(base.args[0])
            items = base.args[1:]
            if axis < len(elems) and _is_scalar(elems[axis]):
                idx_i = int(elems[axis])
                if not (0 <= idx_i < len(items)):
                    raise UnsupportedNumPyroModelError(
                        f"index {idx_i} out of bounds for stack of length {len(items)}"
                    )
                chosen = items[idx_i]
                rest = elems[:axis] + elems[axis + 1 :]
                if any(e != slice(None) for e in rest):
                    return self._make_index_expr(chosen, rest)
                return chosen
        # Static scalar indexing into `slice_axis(inner, pos, st, lim)`: accumulate offsets additively!
        if _is_op(base, "slice_axis"):
            cur: Any = base
            # Map axis -> (accumulated_start, outer_length)
            slice_layers: dict[int, tuple[int, int]] = {}
            while _is_op(cur, "slice_axis"):
                inner_base, pos, st, lim = cur.args
                pos_i = int(pos)
                st_i, lim_i = int(st), int(lim)
                if pos_i not in slice_layers:
                    slice_layers[pos_i] = (st_i, lim_i - st_i)
                else:
                    acc_st, outer_len = slice_layers[pos_i]
                    slice_layers[pos_i] = (acc_st + st_i, outer_len)
                cur = inner_base
            for pos, (acc_st, outer_len) in slice_layers.items():
                if pos < len(elems) and _is_scalar(elems[pos]):
                    idx_val = int(elems[pos])
                    if not (0 <= idx_val < outer_len):
                        raise UnsupportedNumPyroModelError(
                            f"index {idx_val} out of bounds for slice of length {outer_len}"
                        )
            if slice_layers and all(
                pos < len(elems) and _is_scalar(elems[pos]) for pos in slice_layers
            ):
                new_elems = list(elems)
                for pos, (acc_st, _) in slice_layers.items():
                    new_elems[pos] = acc_st + int(new_elems[pos])
                return self._make_index_expr(cur, new_elems)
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
        l_rank, r_rank = len(lhs.shape), len(rhs.shape)
        if lc != (l_rank - 1,) or rc != (0,) or l_rank not in (1, 2) or r_rank not in (1, 2):
            raise UnsupportedNumPyroModelError(
                f"unsupported matrix contraction shapes {lhs.shape} @ {rhs.shape} "
                f"with contract_dims=({lc}, {rc})"
            )
        if lhs.const_val is not None and rhs.const_val is not None:
            cval = self.np.asarray(lhs.const_val @ rhs.const_val, dtype=out_dtype)
            cnode = self._const_node(cval)
            cnode.dims = lhs.dims[:-1] + rhs.dims[1:]
            return cnode
        # Lift constant arrays, reusing the already-known contracting dim from the sibling when available
        if _is_op(lhs.expr, "const_array") and rhs.dims and rhs.dims[0] is not None:
            l_target = (None,) * (l_rank - 1) + (rhs.dims[0],)
            lhs = self._lift_const_array(lhs, l_target)
        else:
            lhs = self._lift_const_array(lhs)
        if _is_op(rhs.expr, "const_array") and lhs.dims and lhs.dims[-1] is not None:
            r_target = (lhs.dims[-1],) + (None,) * (r_rank - 1)
            rhs = self._lift_const_array(rhs, r_target)
        else:
            rhs = self._lift_const_array(rhs)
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

    def _is_positive_site(self, site: _CapturedSite) -> bool:
        if not site.dist_info:
            return False
        cd = site.dist_info
        spec = _NUM_DISTS[cd.num_family]
        if spec.support in (Positive, Unit):
            return True
        if cd.num_family == "uniform" and "low" in site.out_indices and self.out_nodes:
            lo_node = self.out_nodes[site.out_indices["low"]]
            if lo_node.const_val is not None:
                arr = self.np.asarray(lo_node.const_val, dtype=self.np.float64)
                return bool(self.np.all(self.np.isfinite(arr) & (arr >= 0.0)))
        if cd.trunc_low_key is not None and cd.trunc_low_key in site.out_indices and self.out_nodes:
            lo_node = self.out_nodes[site.out_indices[cd.trunc_low_key]]
            if lo_node.const_val is not None:
                arr = self.np.asarray(lo_node.const_val, dtype=self.np.float64)
                return bool(self.np.all(self.np.isfinite(arr) & (arr >= 0.0)))
        return False

    def _is_positive_node(self, node: _Node) -> bool:
        if node.const_val is not None:
            if node.const_val.dtype.kind == "b":
                return False
            arr = self.np.asarray(node.const_val, dtype=self.np.float64)
            return bool(arr.size > 0 and self.np.all(self.np.isfinite(arr) & (arr > 0.0)))
        return self._is_positive_expr(node.expr)

    def _is_positive_expr(self, expr: Any) -> bool:
        if _is_scalar(expr):
            return not isinstance(expr, bool) and math.isfinite(float(expr)) and float(expr) > 0.0
        if _is_op(expr, "ref"):
            name = str(expr.name)
            if name in self.det_nodes:
                return self._is_positive_node(self.det_nodes[name])
            site = self.site_by_num_name.get(name)
            if site is not None:
                return self._is_positive_site(site)
            raw_arr = self.raw_data_arrays.get(name)
            if raw_arr is not None and raw_arr.dtype.kind != "b":
                arr = self.np.asarray(raw_arr, dtype=self.np.float64)
                return bool(arr.size > 0 and self.np.all(self.np.isfinite(arr) & (arr > 0.0)))
            return False
        if _is_op(expr, "exp") or _is_op(expr, "sigmoid") or _is_op(expr, "softplus"):
            return True
        if _is_op(expr, "mul") or _is_op(expr, "div") or _is_op(expr, "add"):
            return all(self._is_positive_expr(a) for a in expr.args)
        return False

    def _is_proven_symmetric(self, node: _Node) -> bool:
        """True iff `node` is proven to be a square symmetric 2D matrix (`M == M.T`)."""
        if node.const_val is not None:
            arr = node.const_val
            return arr.ndim == 2 and arr.shape[0] == arr.shape[1] and bool(
                self.np.array_equal(arr, arr.T)
            )
        return self._is_proven_symmetric_expr(node.expr)

    def _is_proven_symmetric_expr(self, expr: Any) -> bool:
        if _is_scalar(expr):
            return True
        if _is_op(expr, "ref"):
            name = str(expr.name)
            if name in self.det_nodes:
                return self._is_proven_symmetric(self.det_nodes[name])
            raw_arr = self.raw_data_arrays.get(name)
            if raw_arr is not None:
                if raw_arr.ndim == 0:
                    return True
                return raw_arr.ndim == 2 and raw_arr.shape[0] == raw_arr.shape[1] and bool(
                    self.np.array_equal(raw_arr, raw_arr.T)
                )
            dims = self.var_dims.get(name, ())
            return len(dims) == 0
        if _is_op(expr, "diag"):
            return True
        if _is_op(expr, "add") and len(expr.args) == 2:
            a, b = expr.args
            if (_is_op(a, "transpose") and a.args[0] == b) or (
                _is_op(b, "transpose") and b.args[0] == a
            ):
                return True
            return self._is_proven_symmetric_expr(a) and self._is_proven_symmetric_expr(b)
        if _is_op(expr, "sub") or _is_op(expr, "mul") or _is_op(expr, "div") or _is_op(expr, "pow"):
            return all(self._is_proven_symmetric_expr(a) for a in expr.args)
        if _is_op(expr, "select"):
            return all(self._is_proven_symmetric_expr(a) for a in expr.args)
        if isinstance(expr, _SymExpr) and expr.op in (
            "neg",
            "exp",
            "log",
            "log1p",
            "expm1",
            "sqrt",
            "abs",
            "square",
            "tanh",
            "sin",
            "cos",
            "atan",
            "sigmoid",
            "softplus",
            "relu",
            "logit",
            "lgamma",
            "erfc",
            "log_ndtr",
            "normal_cdf",
        ):
            return self._is_proven_symmetric_expr(expr.args[0])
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
            val = _py_scalar(expr)
            if isinstance(val, float) and not math.isfinite(val):
                raise UnsupportedNumPyroModelError(
                    f"non-finite literal {val!r} cannot be lowered to .num"
                )
            return literal(val)
        assert isinstance(expr, _SymExpr), f"unexpected expression {expr!r}"
        op = expr.op
        if op == "axis_map":
            inner_e, positions, out_rank = expr.args
            out_r = int(out_rank)
            if len(plates) >= out_r:
                outer_p = plates[: len(plates) - out_r]
                tail_p = plates[len(plates) - out_r :]
                mapped_plates = tuple(tail_p[p] for p in positions)
                return self._render_expr(inner_e, (*outer_p, *mapped_plates))
            raise UnsupportedNumPyroModelError(
                "unplated broadcast along independent or repeated axes is not supported in .num"
            )
        if op == "const_fill":
            val = expr.args[0]
            r_dims = self._resolve_dims(expr.dims)
            plate_dims = {d for _, d in plates}
            rem = [d for d in r_dims if d not in plate_dims]
            if not rem:
                return literal(val)
            if val == 0 or val == 0.0:
                return zeros(*rem)
            if val == 1 or val == 1.0:
                return ones(*rem)
            return literal(val) * ones(*rem)
        if op == "scan_idx":
            return Expr(str(expr.name))
        if op == "scan_carry":
            name = str(expr.name)
            dims = self._resolve_dims(self.scan_var_dims.get(name, expr.dims))
            return self._render_indexed(Expr(name), dims, [], plates)
        if op == "scan":
            return self._render_scan(expr, [], plates)
        if op == "log_sum_exp_axes":
            return self._render_log_sum_exp_axes(expr.args[0], expr.args[1], plates)
        if op == "dyn_slice":
            raise UnsupportedNumPyroModelError(
                "unsqueezed dynamic_slice is not supported in .num"
            )
        if op == "ref":
            name = str(expr.name)
            dims = self.var_dims.get(name, ())
            return self._render_indexed(Expr(name), dims, [], plates)
        if op == "slice_axis":
            return self._render_slice(expr, [], plates)
        if op == "concat":
            return self._render_concat(expr, [], plates)
        if op == "row_matmul":
            return self._render_row_matmul(expr, [], plates)
        if op == "transpose":
            return self._render_transpose(expr, [], plates)
        if op == "cholesky":
            raise UnsupportedNumPyroModelError(
                "jnp.linalg.cholesky is only supported as scale_tril of MultivariateNormal "
                "(standalone cholesky expression is not supported in .num)"
            )
        if op == "stack":
            raise UnsupportedNumPyroModelError(
                "cannot translate `jnp.stack` outside a summed or indexed context"
            )
        if op == "index":
            base, *elems = expr.args
            if _is_op(base, "scan"):
                return self._render_scan(base, elems, plates)
            if _is_op(base, "slice_axis"):
                return self._render_slice(base, elems, plates)
            if _is_op(base, "concat"):
                return self._render_concat(base, elems, plates)
            if _is_op(base, "row_matmul"):
                return self._render_row_matmul(base, elems, plates)
            if _is_op(base, "transpose"):
                return self._render_transpose(base, elems, plates)
            if _is_op(base, "stack"):
                axis = int(base.args[0])
                items = base.args[1:]
                if axis < len(elems) and _is_scalar(elems[axis]):
                    chosen = items[int(elems[axis])]
                    rest = elems[:axis] + elems[axis + 1 :]
                    return self._render_expr(
                        self._make_index_expr(chosen, rest) if any(e != slice(None) for e in rest) else chosen,
                        plates,
                    )
                raise UnsupportedNumPyroModelError(
                    "cannot index a `jnp.stack` with a non-constant index"
                )
            base_expr = self._render_expr(base, ())
            base_dims = self._expr_dims(base)
            return self._render_indexed(base_expr, base_dims, elems, plates)
        if op == "neg":
            return -self._render_expr(expr.args[0], plates)
        if op == "log_ndtr":
            x_e = self._render_expr(expr.args[0], plates)
            inv_sqrt2 = literal(math.sqrt(0.5))
            is_neg = Expr(f"({x_e.render()} < 0)")
            u = select(is_neg, -x_e, x_e) * inv_sqrt2
            neg_half_sq = literal(-0.5) * Expr(f"square({x_e.render()})")
            erfcx_u = Expr(f"erfcx({u.render()})")
            neg_branch = neg_half_sq + Expr(f"log({(literal(0.5) * erfcx_u).render()})")
            pos_branch = Expr(
                f"log1p({(literal(-0.5) * Expr(f'exp({neg_half_sq.render()})') * erfcx_u).render()})"
            )
            return select(is_neg, neg_branch, pos_branch)
        if op == "erfc":
            x_e = self._render_expr(expr.args[0], plates)
            is_neg = Expr(f"({x_e.render()} < 0)")
            u = select(is_neg, -x_e, x_e)
            erfc_abs = Expr(f"exp(-square({u.render()}))") * Expr(f"erfcx({u.render()})")
            return select(is_neg, literal(2) - erfc_abs, erfc_abs)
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
            if _is_op(rhs, "transpose") and len(ld) == 2 and len(rd) == 2:
                # `B @ A.T` == `row_matmul(A, B)`
                return self._render_row_matmul(_SymExpr("row_matmul", (rhs.args[0], lhs)), [], plates)
            left = self._render_along(lhs, -1, plates)
            right = self._render_along(rhs, 0 if len(rd) == 1 else -2, plates)
            if len(rd) == 2:
                # Keep both dims of 2D rhs whole if contracting
                right = self._render_expr(
                    rhs, tuple(p for p in plates if p[1] not in rd)
                )
            return left @ right
        if op == "softmax":
            inner = self._render_along(expr.args[0], -1, plates)
            return Expr(f"softmax({inner.render()})")
        if op in ("sum", "log_sum_exp"):
            inner_node = expr.args[0]
            red_dims = tuple(str(self._resolve_dim(d)) for d in expr.dims) if expr.dims else ()
            if red_dims:
                inner_plates = tuple(p for p in plates if p[1] not in red_dims)
                inner = self._render_expr(inner_node, inner_plates)
                dim_args = ", ".join(red_dims)
                return Expr(f"{op}({inner.render()}, {dim_args})")
            all_dims = self._expr_dims(inner_node)
            inner_plates = tuple(p for p in plates if p[1] not in all_dims)
            inner = self._render_expr(inner_node, inner_plates)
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
        # Standard unary functions (`exp`, `log`, `sigmoid`, `softplus`, `logit`, `sqrt`, `normal_cdf`, ...)
        inner = self._render_expr(expr.args[0], plates)
        return Expr(f"{op}({inner.render()})")

    def _get_loop_dim_for(self, dim: str, active_dims: set[str]) -> str:
        """Return `dim` if not active in enclosing plates/scans, else a fresh companion `seq` dim."""
        d_res = str(self._resolve_dim(dim))
        if d_res not in active_dims:
            self.seq_dims.add(d_res)
            return d_res
        cnt = 2
        while True:
            key = (d_res, cnt)
            alias_dim = self.repeat_plate_dims.get(key)
            if alias_dim is None:
                sz = self.dim_sizes[d_res]
                alias_dim = _sanitize_ident(f"{d_res}_r{cnt}", self.used_idents, prefix="D_")
                self.dim_sizes[alias_dim] = int(sz)
                idx_name = _sanitize_ident(
                    f"id_{d_res}_{alias_dim}", self.used_idents, prefix="i_"
                )
                self.var_dims[idx_name] = (alias_dim,)
                self.index_of[idx_name] = d_res
                self.data_types[idx_name] = Int
                self.raw_data_arrays[idx_name] = self.np.arange(int(sz), dtype=self.np.int64)
                self.repeat_plate_dims[key] = alias_dim
                self.repeat_plate_aliases[alias_dim] = (d_res, idx_name)
            if alias_dim not in active_dims:
                self.seq_dims.add(alias_dim)
                return alias_dim
            cnt += 1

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
                "transpose",
                "row_matmul",
                "stack",
                "dyn_slice",
                "log_sum_exp_axes",
                "slice_axis",
            },
            stop_at_scan=True,
        ):
            return True
        return self._has_trailing_partial_index(expr)

    def _render_vectorized(
        self,
        expr: Any,
        target_dims: tuple[str, ...],
        plates: tuple[tuple[str, str], ...],
    ) -> Expr:
        """Render `expr` with free dims `target_dims`, wrapping in `scan_all` if needed."""
        t_dims = self._resolve_dims(target_dims)
        if not t_dims or not self._needs_scan_all_materialization(expr, t_dims):
            return self._render_expr(expr, plates)
        active_dims = {d for _, d in plates}
        loop_plates: list[tuple[str, str]] = []
        taken = set(self.used_idents) | set(self.dim_sizes) | set(self.var_dims) | {v for v, _ in plates}
        for d in t_dims:
            loop_d = self._get_loop_dim_for(d, active_dims)
            active_dims.add(loop_d)
            v = next(
                c for c in ("k", "j", "i", "m", "n", *(f"s{n}" for n in range(len(taken) + 2)))
                if c not in taken
            )
            taken.add(v)
            loop_plates.append((v, loop_d))
        body_e = self._render_expr(expr, (*plates, *loop_plates))
        for idx in range(len(loop_plates) - 1, -1, -1):
            v, loop_d = loop_plates[idx]
            rem_dims = tuple(ld for _, ld in loop_plates[idx + 1 :])
            init_e = zeros(*rem_dims) if rem_dims else Expr("0.0")
            body_e = Expr(
                f"scan_all {v} in {loop_d} init {init_e.render()} with |_| {{ {body_e.render()} }}"
            )
        return body_e

    def _render_scan(
        self,
        node: _SymExpr,
        elems: list[Any],
        plates: tuple[tuple[str, str], ...],
    ) -> Expr:
        seq_dim, t_var, carry_var, init_expr, body_expr, collect_all = node.args
        r_seq = str(self._resolve_dim(seq_dim))
        out_dims = self._expr_dims(node)
        carry_dims = out_dims[1:] if collect_all else out_dims

        # Ensure the scan's sequence dim does not collide with enclosing plates/scans.
        active_dims = {d for _, d in plates}
        loop_seq = self._get_loop_dim_for(r_seq, active_dims)

        # Render init and body with scan's own carry dims (never indexing out_dims via outer plates).
        outer_for_init = tuple(p for p in plates if p[1] not in set(out_dims))
        init_e = self._render_vectorized(init_expr, carry_dims, outer_for_init)
        body_plates = (*outer_for_init, (str(t_var), loop_seq))
        body_e = self._render_vectorized(body_expr, carry_dims, body_plates)
        kw = "scan_all" if collect_all else "scan"
        scan_e = Expr(
            f"{kw} {t_var} in {loop_seq} init {init_e.render()} with |{carry_var}| {{ {body_e.render()} }}"
        )
        # Apply any explicit indexing `elems` or remaining outer plates matching `out_dims`.
        actual_out_dims = (loop_seq, *carry_dims) if collect_all else carry_dims
        if elems or any(p[1] in actual_out_dims for p in plates):
            return self._render_indexed(scan_e, actual_out_dims, elems, plates)
        return scan_e

    def _render_log_sum_exp_axes(
        self,
        inner: Any,
        lse_axes: tuple[int, ...],
        plates: tuple[tuple[str, str], ...],
    ) -> Expr:
        in_dims = self._expr_dims(inner)
        red_ax_set = {int(a) for a in lse_axes}
        red_dims = tuple(in_dims[a] for a in sorted(red_ax_set))
        rem_dims = tuple(d for i, d in enumerate(in_dims) if i not in red_ax_set)
        plate_dim_set = {d for _, d in plates}

        direct_ok = (
            len(set(in_dims)) == len(in_dims)
            and all(d not in plate_dim_set for d in red_dims)
            and not self._contains_op(
                inner,
                {
                    "axis_map",
                    "dyn_slice",
                    "concat",
                    "transpose",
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
            inner_e = self._render_expr(inner, tuple(p for p in plates if p[1] not in red_dims))
            if not rem_dims:
                return Expr(f"log_sum_exp({inner_e.render()})")
            return Expr(f"log_sum_exp({inner_e.render()}, {', '.join(red_dims)})")

        # Materialize the reduced axes via nested `scan_all`s while aligning remaining axes with `plates`.
        free_plates = list(plates)
        active_dims = {d for _, d in plates}
        taken = set(self.used_idents) | set(self.dim_sizes) | set(self.var_dims) | {v for v, _ in plates}
        axis_plates: list[tuple[str, str] | None] = [None] * len(in_dims)
        red_loop_plates: list[tuple[str, str]] = []

        # First match non-reduced axes against enclosing plates.
        for ax, d in enumerate(in_dims):
            if ax in red_ax_set:
                continue
            matched = next((p for p in free_plates if p[1] == d), None)
            if matched is None:
                matched = next(
                    (
                        p
                        for p in free_plates
                        if p[1] in self.repeat_plate_aliases
                        and self.repeat_plate_aliases[p[1]][0] == d
                    ),
                    None,
                )
            if matched is None:
                raise UnsupportedNumPyroModelError(
                    f"logsumexp over axis {lse_axes} with unplated remaining dim {d!r} is not supported"
                )
            free_plates.remove(matched)
            axis_plates[ax] = matched

        # Now allocate non-colliding `seq` loop dims for every reduced axis.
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

        # Place unused enclosing plates (e.g. outer scan loop var `t`) FIRST, then positional `axis_plates`!
        full_plates = (*free_plates, *(p for p in axis_plates if p is not None))
        elem_e = self._render_expr(inner, full_plates)
        for idx in range(len(red_loop_plates) - 1, -1, -1):
            v, loop_d = red_loop_plates[idx]
            rem_loop_dims = tuple(ld for _, ld in red_loop_plates[idx + 1 :])
            init_e = zeros(*rem_loop_dims) if rem_loop_dims else Expr("0.0")
            elem_e = Expr(
                f"scan_all {v} in {loop_d} init {init_e.render()} with |_| {{ {elem_e.render()} }}"
            )
        return Expr(f"log_sum_exp({elem_e.render()})")

    def _pop_plate_for_dim(
        self,
        free_plates: list[tuple[str, str]],
        target_dim: str,
        *,
        for_arith: bool = False,
    ) -> Expr | None:
        """Consume the first free plate matching `target_dim` (directly or via repeat-plate alias) in positional order."""
        for p in free_plates:
            if p[1] == target_dim:
                free_plates.remove(p)
                return Expr(p[0])
            alias = self.repeat_plate_aliases.get(p[1])
            if alias is not None and alias[0] == target_dim:
                free_plates.remove(p)
                return Expr(p[0]) if for_arith else Expr(f"{alias[1]}[{p[0]}]")
        return None

    def _render_slice(
        self, node: _SymExpr, elems: list[Any], plates: tuple[tuple[str, str], ...]
    ) -> Expr:
        """Render a `slice_axis` node inside enclosing plates or via static scalar/array offset."""
        cur: Any = node
        slice_map: dict[int, tuple[str | None, int]] = {}
        while _is_op(cur, "slice_axis"):
            base, pos, st, _ = cur.args
            pos_i = int(pos)
            s_dim = str(self._resolve_dim(cur.dims[0])) if cur.dims else None
            if pos_i in slice_map:
                outer_dim, outer_st = slice_map[pos_i]
                slice_map[pos_i] = (outer_dim, outer_st + int(st))
            else:
                slice_map[pos_i] = (s_dim, int(st))
            cur = base
        base_dims = self._expr_dims(cur)
        free_plates = list(plates)
        shifted_elems: list[Any] = []
        for pos, dim in enumerate(base_dims):
            elem = elems[pos] if pos < len(elems) else slice(None)
            if pos in slice_map:
                slice_dim, start = slice_map[pos]
                if elem == slice(None):
                    if slice_dim is None:
                        elem_out: Any = literal(start)
                    else:
                        idx_expr = self._pop_plate_for_dim(free_plates, slice_dim, for_arith=True)
                        if idx_expr is None:
                            raise UnsupportedNumPyroModelError(
                                f"cannot translate partial slice on {dim!r} outside a plated or indexed context"
                            )
                        elem_out = (
                            idx_expr
                            if (start == 0 and slice_dim == dim)
                            else (idx_expr + literal(start))
                        )
                elif _is_scalar(elem):
                    elem_out = literal(int(elem) + start)
                else:
                    idx_expr = self._render_expr(elem, plates)
                    elem_out = idx_expr if start == 0 else (idx_expr + literal(start))
                shifted_elems.append(elem_out)
            else:
                shifted_elems.append(elem)
        while _is_op(cur, "index"):
            inner_base, *inner_elems = cur.args
            merged = list(inner_elems)
            slot = 0
            for e in shifted_elems:
                while slot < len(merged) and merged[slot] != slice(None):
                    slot += 1
                if slot < len(merged):
                    merged[slot] = e
                    slot += 1
                else:
                    merged.append(e)
            cur = inner_base
            shifted_elems = merged
            base_dims = self._expr_dims(cur)
        if _is_op(cur, "concat"):
            return self._render_concat(cur, shifted_elems, tuple(free_plates))
        if _is_op(cur, "row_matmul"):
            return self._render_row_matmul(cur, shifted_elems, tuple(free_plates))
        if _is_op(cur, "transpose"):
            return self._render_transpose(cur, shifted_elems, tuple(free_plates))
        base_expr = self._render_expr(cur, ())
        return self._render_indexed(base_expr, base_dims, shifted_elems, tuple(free_plates))

    def _render_concat(
        self, node: _SymExpr, elems: list[Any], plates: tuple[tuple[str, str], ...]
    ) -> Expr:
        """Render axis-0 `concat` at a static scalar, plate variable, or integer data index."""
        dim = int(node.args[0])
        part_sizes: tuple[int, ...] = tuple(int(s) for s in node.args[1])
        parts = list(node.args[2:])
        cat_dim = str(self._resolve_dim(node.dims[0]))
        node_dims = self._expr_dims(node)
        if dim != 0:
            raise UnsupportedNumPyroModelError(
                f"jnp.concatenate along axis {dim} is not supported"
            )
        elem0 = elems[0] if len(elems) > 0 else slice(None)
        rest_elems = list(elems[1:])
        rem_plates = list(plates)
        if elem0 == slice(None):
            idx_popped = self._pop_plate_for_dim(rem_plates, cat_dim, for_arith=True)
            if idx_popped is None:
                raise UnsupportedNumPyroModelError(
                    "cannot translate `jnp.concatenate` outside an indexed or plated context"
                )
            idx_e: Expr = idx_popped
        elif _is_scalar(elem0):
            ci = int(elem0)
            off = 0
            for sz, part in zip(part_sizes, parts):
                if ci < off + sz:
                    local_i = ci - off
                    p_dims = self._expr_dims(part)
                    if sz == 1 and len(p_dims) == len(node_dims) - 1:
                        return self._render_expr(
                            self._make_index_expr(part, rest_elems)
                            if any(e != slice(None) for e in rest_elems)
                            else part,
                            tuple(rem_plates),
                        )
                    return self._render_expr(
                        self._make_index_expr(part, [local_i, *rest_elems]),
                        tuple(rem_plates),
                    )
                off += sz
            raise UnsupportedNumPyroModelError(
                f"index {ci} out of bounds for concatenated axis of size {sum(part_sizes)}"
            )
        else:
            idx_e = self._render_expr(elem0, plates)

        # Build safe clamped in-bounds select chain across pieces
        offsets: list[int] = []
        acc_off = 0
        for sz in part_sizes:
            offsets.append(acc_off)
            acc_off += sz

        piece_exprs: list[Expr] = []
        for j, (off_j, sz_j, part) in enumerate(zip(offsets, part_sizes, parts)):
            p_dims = self._expr_dims(part)
            if sz_j == 1 and len(p_dims) == len(node_dims) - 1:
                if any(e != slice(None) for e in rest_elems):
                    p_expr = self._render_expr(
                        self._make_index_expr(part, rest_elems), tuple(rem_plates)
                    )
                else:
                    p_expr = self._render_expr(part, tuple(rem_plates))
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
                p_expr = self._render_expr(
                    self._make_index_expr(part, [local_idx, *rest_elems]),
                    tuple(rem_plates),
                )
            piece_exprs.append(p_expr)

        res = piece_exprs[-1]
        for j in range(len(parts) - 2, -1, -1):
            bound = offsets[j] + part_sizes[j]
            res = select(Expr(f"({idx_e.render()} < {bound})"), piece_exprs[j], res)
        return res

    def _render_row_matmul(
        self, node: _SymExpr, elems: list[Any], plates: tuple[tuple[str, str], ...]
    ) -> Expr:
        """Render `(A @ B.T).T` indexed at `(row_idx, col_idx)` as `(A @ B[row_idx])[col_idx]`."""
        lhs, rhs = node.args
        ld, rd = self._expr_dims(lhs), self._expr_dims(rhs)
        row_dim, col_dim = rd[0], ld[0]
        row_elem = elems[0] if len(elems) > 0 else slice(None)
        col_elem = elems[1] if len(elems) > 1 else slice(None)
        rem_plates = list(plates)
        if row_elem == slice(None):
            row_popped = self._pop_plate_for_dim(rem_plates, row_dim)
            if row_popped is None:
                raise UnsupportedNumPyroModelError(
                    "cannot translate `(A @ B.T).T` without indexing or plating its leading dim"
                )
            row_idx_expr: Any = row_popped
        else:
            row_idx_expr = self._render_expr(row_elem, plates)
        lhs_expr = self._render_expr(lhs, ())
        rhs_row_expr = self._render_expr(rhs, ())[row_idx_expr]
        vec_expr = lhs_expr @ rhs_row_expr
        if col_elem == slice(None):
            col_popped = self._pop_plate_for_dim(rem_plates, col_dim)
            if col_popped is not None:
                return vec_expr[col_popped]
            return vec_expr
        return vec_expr[self._render_expr(col_elem, plates)]

    def _render_transpose(
        self, node: _SymExpr, elems: list[Any], plates: tuple[tuple[str, str], ...]
    ) -> Expr:
        """Render 2D `transpose(M)` indexed at `(i, j)` or inside 2D plates as `M[j, i]`."""
        inner = node.args[0]
        in_dims = self._expr_dims(inner)
        if len(in_dims) != 2:
            raise UnsupportedNumPyroModelError(
                "cannot lower transpose on non-2D expression to .num"
            )
        t_dims = (in_dims[1], in_dims[0])
        e0 = elems[0] if len(elems) > 0 else slice(None)
        e1 = elems[1] if len(elems) > 1 else slice(None)
        free_plates = list(plates)
        if e0 == slice(None):
            p0 = self._pop_plate_for_dim(free_plates, t_dims[0])
            if p0 is None:
                raise UnsupportedNumPyroModelError(
                    "cannot lower unindexed 2D matrix transpose to .num"
                )
            idx0: Any = p0
        else:
            idx0 = self._render_expr(e0, plates)
        if e1 == slice(None):
            p1 = self._pop_plate_for_dim(free_plates, t_dims[1])
            if p1 is None:
                raise UnsupportedNumPyroModelError(
                    "cannot lower partially indexed 2D matrix transpose to .num"
                )
            idx1: Any = p1
        else:
            idx1 = self._render_expr(e1, plates)
        inner_expr = self._render_expr(inner, ())
        return inner_expr[(idx1, idx0)]

    def _expr_dims(self, expr: Any) -> tuple[str, ...]:
        if not isinstance(expr, _SymExpr):
            return ()
        if expr.op == "const_fill":
            return self._resolve_dims(expr.dims)
        if expr.op == "scan_idx":
            return ()
        if expr.op == "scan_carry":
            name = str(expr.name)
            return self._resolve_dims(self.scan_var_dims.get(name, expr.dims))
        if expr.op == "scan":
            return self._resolve_dims(expr.dims)
        if expr.op == "log_sum_exp_axes":
            in_d = self._expr_dims(expr.args[0])
            red_set = {int(a) for a in expr.args[1]}
            return tuple(d for i, d in enumerate(in_d) if i not in red_set)
        if expr.op == "ref":
            return self._resolve_dims(self.var_dims.get(str(expr.name), ()))
        if expr.op == "diag":
            if expr.dims:
                d0 = str(self._resolve_dim(expr.dims[0]))
                return (d0, d0)
            d = self._expr_dims(expr.args[0])
            return (*d, *d[-1:])
        if expr.op == "slice_axis":
            cur_s: Any = expr
            layer_dims: dict[int, str | None] = {}
            while _is_op(cur_s, "slice_axis"):
                inner_base, pos, _, _ = cur_s.args
                pos_i = int(pos)
                if pos_i not in layer_dims:
                    layer_dims[pos_i] = (
                        str(self._resolve_dim(cur_s.dims[0])) if cur_s.dims else None
                    )
                cur_s = inner_base
            base_dims = self._expr_dims(cur_s)
            out_sd: list[str] = []
            for i, d in enumerate(base_dims):
                if i in layer_dims:
                    ld = layer_dims[i]
                    if ld is not None:
                        out_sd.append(ld)
                else:
                    out_sd.append(d)
            return tuple(out_sd)
        if expr.op == "concat":
            dim = int(expr.args[0])
            cat_dim = str(self._resolve_dim(expr.dims[0]))
            parts = expr.args[2:]
            # Find a piece that has full rank (including concat axis) or infer non-concat dims
            best_non_cat: tuple[str, ...] = ()
            for p in parts:
                pd = self._expr_dims(p)
                if len(pd) > len(best_non_cat):
                    best_non_cat = pd
            if len(best_non_cat) == 0:
                return (cat_dim,)
            # Non-concat dims come from a full-rank piece (dropping axis `dim`)
            # Check if any piece has a dim matching a size-1 broadcast vs full rank
            part_sizes = expr.args[1]
            for sz, p in zip(part_sizes, parts):
                pd = self._expr_dims(p)
                if sz > 1 and len(pd) >= 1:
                    out_d = list(pd)
                    out_d[dim] = cat_dim
                    return tuple(out_d)
            return (cat_dim, *best_non_cat)
        if expr.op == "stack":
            axis = int(expr.args[0])
            s_dim = str(self._resolve_dim(expr.dims[0]))
            item_dims = max((self._expr_dims(a) for a in expr.args[1:]), key=len, default=())
            return (*item_dims[:axis], s_dim, *item_dims[axis:])
        if expr.op == "axis_map":
            return self._expr_dims(expr.args[0])
        if expr.op == "transpose":
            d = self._expr_dims(expr.args[0])
            return (d[1], d[0]) if len(d) == 2 else d
        if expr.op == "row_matmul":
            ld, rd = self._expr_dims(expr.args[0]), self._expr_dims(expr.args[1])
            return (rd[0], ld[0])
        if expr.op == "cholesky":
            return self._expr_dims(expr.args[0])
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
            if expr.dims:
                red = {str(self._resolve_dim(rd)) for rd in expr.dims}
                return tuple(x for x in d if x not in red)
            return ()
        if expr.dims:
            return self._resolve_dims(expr.dims)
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
                popped = self._pop_plate_for_dim(free_plates, dim)
                if popped is None:
                    skipped = True
                    continue
                elem_out: Any = popped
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
        if _is_op(node.expr, "axis_map"):
            inner_e, positions, out_rank = node.expr.args
            if (
                len(plates) == int(out_rank) - 1
                and positions
                and positions[-1] == int(out_rank) - 1
            ):
                mapped_plates = tuple(plates[p] for p in positions[:-1])
                return self._render_expr(inner_e, mapped_plates)
        return self._render_along(node.expr, -1, plates)

    # ---------------------------------------------------- Main translation driver

    def translate(self) -> ModelBuilder:
        self._pass1_discover()
        closed_jaxpr = self._pass2_capture_jaxpr()
        data_in_dims, latent_in_dims = self._assign_site_and_data_dims()
        out_nodes = self._interpret_jaxpr(closed_jaxpr, data_in_dims, latent_in_dims)
        self.out_nodes = out_nodes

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
        self.stack_dims = {str(self._resolve_dim(d)) for d in self.stack_dims}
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

        # Prepare factors (unwrap plated sum & unroll stack dims) and materialize unplated slices
        # + collect required `seq` dims BEFORE emitting dims & data!
        prepared_factor_bodies: dict[int, tuple[Any, tuple[str, ...], list[str]]] = {}
        for idx_s, (lf_node, plate_dims, scope_latents) in prepared_factors.items():
            body, eff_plates = self._prepare_factor_body(lf_node, plate_dims)
            body = self._materialize_unplated_slices(body, set(eff_plates))
            self._collect_seq_dims_for_expr(body, set(eff_plates))
            eff_plates = self._dedup_repeat_plates(eff_plates)
            prepared_factor_bodies[idx_s] = (body, eff_plates, scope_latents)

        for idx_s, (
            num_family,
            param_nodes,
            trunc_nodes,
            support_ty,
            batch_dims,
            event_dims,
        ) in list(prepared_sites.items()):
            plate_set = set(batch_dims)
            for pn in param_nodes:
                pn.expr = self._materialize_unplated_slices(pn.expr, plate_set)
                self._collect_seq_dims_for_expr(pn.expr, plate_set)
            if trunc_nodes is not None:
                for tn in trunc_nodes:
                    if tn is not None:
                        tn.expr = self._materialize_unplated_slices(tn.expr, plate_set)
                        self._collect_seq_dims_for_expr(tn.expr, plate_set)

        for dname, dnode in self.det_nodes.items():
            dnode.expr = self._materialize_unplated_slices(dnode.expr, set())
            self._collect_seq_dims_for_expr(dnode.expr, set())

        # Canonicalize once more in case seq_dims or slice index data added dims
        self.seq_dims = {str(self._resolve_dim(d)) for d in self.seq_dims}

        # Active canonical dims (drop merged anon aliases, and drop pure synthetic stack dims
        # that are not used by any latent/observed/data variable)
        used_in_decls: set[str] = set()
        for vd in self.var_dims.values():
            for d in vd:
                used_in_decls.add(str(self._resolve_dim(d)))
        for idx_target in self.index_of.values():
            used_in_decls.add(str(self._resolve_dim(idx_target)))
        active_dims = {
            d: sz
            for d, sz in self.dim_sizes.items()
            if d not in self.dim_aliases and (d not in self.stack_dims or d in used_in_decls)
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
        hoisted_map: dict[Any, _SymExpr] = {}
        for idx_s, site in enumerate(self.sites):
            if site.kind == "deterministic":
                num_name = self.name_map[site.raw_name]
                if num_name in det_read_by:
                    expr_h = self._hoist_and_emit_shared(
                        self.det_nodes[num_name].expr, hoisted_map
                    )
                    self.out.bind(num_name, self._render_expr(expr_h, ()))
                else:
                    emits.append(num_name)
            elif site.kind == "latent":
                num_name = self.name_map[site.raw_name]
                num_family, param_nodes, trunc_nodes, support_ty, batch_dims, event_dims = (
                    prepared_sites[idx_s]
                )
                for pn in param_nodes:
                    pn.expr = self._hoist_and_emit_shared(pn.expr, hoisted_map)
                if trunc_nodes is not None:
                    for tn in trunc_nodes:
                        if tn is not None:
                            tn.expr = self._hoist_and_emit_shared(tn.expr, hoisted_map)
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
                for pn in param_nodes:
                    pn.expr = self._hoist_and_emit_shared(pn.expr, hoisted_map)
                if trunc_nodes is not None:
                    for tn in trunc_nodes:
                        if tn is not None:
                            tn.expr = self._hoist_and_emit_shared(tn.expr, hoisted_map)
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
                body, eff_plates, scope_latents = prepared_factor_bodies[idx_s]
                body = self._hoist_and_emit_shared(body, hoisted_map)
                if eff_plates:
                    plates = self._plates_for(eff_plates)
                    with ExitStack() as stack:
                        for v, d in plates:
                            stack.enter_context(self.out.plate(v, d))
                        rendered = self._render_expr(body, plates)
                        self._emit_potential(scope_latents, rendered)
                else:
                    rendered = self._render_expr(body, ())
                    self._emit_potential(scope_latents, rendered)

        for dname in emits:
            expr_h = self._hoist_and_emit_shared(self.det_nodes[dname].expr, hoisted_map)
            self.out.emit(dname, self._render_expr(expr_h, ()))

        # Attach metadata on ModelBuilder
        self.out.extracted_data = self.extracted_data  # type: ignore[attr-defined]
        self.out.name_map = dict(self.name_map)  # type: ignore[attr-defined]
        self.out.param_names_map = dict(self.param_names_map)  # type: ignore[attr-defined]
        return self.out

    @staticmethod
    def _contains_op(expr: Any, ops: set[str], *, stop_at_scan: bool = False) -> bool:
        if not isinstance(expr, _SymExpr):
            return False
        if expr.op in ops:
            return True
        if stop_at_scan and expr.op == "scan":
            return False
        return any(
            _NumPyroTranslator._contains_op(a, ops, stop_at_scan=stop_at_scan) for a in expr.args
        )

    def _substitute_dim_index(self, expr: Any, target_dim: str, idx: int) -> Any:
        """Specialize `expr` along `target_dim` to static literal index `idx`."""
        if not isinstance(expr, _SymExpr):
            return expr
        if expr.op == "stack" and expr.dims and str(self._resolve_dim(expr.dims[0])) == target_dim:
            return expr.args[1 + idx]
        dims = self._expr_dims(expr)
        if target_dim not in dims:
            return expr
        if expr.op in ("ref", "slice_axis", "index", "concat", "row_matmul", "transpose"):
            self.seq_dims.add(target_dim)
            pos = dims.index(target_dim)
            elems: list[Any] = [slice(None)] * len(dims)
            elems[pos] = idx
            return self._make_index_expr(expr, elems)
        if expr.op == "stack":
            axis = int(expr.args[0])
            new_items = [self._substitute_dim_index(a, target_dim, idx) for a in expr.args[1:]]
            return _SymExpr("stack", (axis, *new_items), dims=expr.dims)
        new_args = tuple(self._substitute_dim_index(a, target_dim, idx) for a in expr.args)
        return _SymExpr(expr.op, new_args, name=expr.name, dims=expr.dims)

    def _unwrap_plated_sum(self, expr: Any) -> tuple[Any, bool]:
        """Unwrap a total `sum` (optionally wrapped in scalar `neg`/`mul`/`div`) that needs plating."""
        if _is_op(expr, "sum") and not expr.dims:
            inner = expr.args[0]
            if self._contains_op(
                inner,
                {
                    "slice_axis",
                    "concat",
                    "stack",
                    "transpose",
                    "row_matmul",
                    "axis_map",
                    "log_ndtr",
                    "erfc",
                    "select",
                },
            ) or self._has_trailing_partial_index(inner):
                return inner, True
            return expr, False
        if _is_op(expr, "neg"):
            inner, ok = self._unwrap_plated_sum(expr.args[0])
            if ok:
                return _SymExpr("neg", (inner,)), True
        if _is_op(expr, "mul"):
            lhs, rhs = expr.args
            if not self._expr_dims(lhs):
                inner, ok = self._unwrap_plated_sum(rhs)
                if ok:
                    return _SymExpr("mul", (lhs, inner)), True
            if not self._expr_dims(rhs):
                inner, ok = self._unwrap_plated_sum(lhs)
                if ok:
                    return _SymExpr("mul", (inner, rhs)), True
        if _is_op(expr, "div"):
            lhs, rhs = expr.args
            if not self._expr_dims(rhs):
                inner, ok = self._unwrap_plated_sum(lhs)
                if ok:
                    return _SymExpr("div", (inner, rhs)), True
        return expr, False

    def _prepare_factor_body(
        self, lf_node: _Node, plate_dims: tuple[str, ...]
    ) -> tuple[Any, tuple[str, ...]]:
        """Unwrap plated sums and unroll small `stack` dims for a `numpyro.factor` body."""
        expr = lf_node.expr
        resolved_plates = self._resolve_dims(plate_dims)
        lf_named = self._resolve_dims(_named_dims(lf_node.dims))
        body, unwrapped = self._unwrap_plated_sum(expr)
        if unwrapped:
            body_dims = self._expr_dims(body)
        elif lf_named:
            body_dims = lf_named
        else:
            return body, resolved_plates
        # Unroll any static `stack` dims into explicit sums; plate remaining dims.
        stack_dims = [d for d in body_dims if d in self.stack_dims]
        rem_plate_dims = tuple(d for d in body_dims if d not in self.stack_dims)
        if stack_dims:
            terms: list[Any] = [body]
            for sdim in stack_dims:
                sz = self.dim_sizes[sdim]
                next_terms: list[Any] = []
                for term in terms:
                    for k in range(sz):
                        next_terms.append(self._substitute_dim_index(term, sdim, k))
                terms = next_terms
            summed = terms[0]
            for term in terms[1:]:
                summed = _SymExpr("add", (summed, term))
            body = summed
        if resolved_plates and not rem_plate_dims:
            return body, resolved_plates
        return body, rem_plate_dims

    def _dedup_repeat_plates(self, eff_plates: tuple[str, ...]) -> tuple[str, ...]:
        """Give repeated nested plate dims a distinct companion dim + identity `index[D][D_rK]`."""
        seen_counts: dict[str, int] = {}
        out: list[str] = []
        for d in eff_plates:
            d_res = str(self._resolve_dim(d))
            cnt = seen_counts.get(d_res, 0) + 1
            seen_counts[d_res] = cnt
            if cnt == 1:
                out.append(d_res)
                continue
            key = (d_res, cnt)
            alias_dim = self.repeat_plate_dims.get(key)
            if alias_dim is None:
                sz = self.dim_sizes[d_res]
                alias_dim = _sanitize_ident(f"{d_res}_r{cnt}", self.used_idents, prefix="D_")
                self.dim_sizes[alias_dim] = int(sz)
                idx_name = _sanitize_ident(f"id_{d_res}_{alias_dim}", self.used_idents, prefix="i_")
                self.var_dims[idx_name] = (alias_dim,)
                self.index_of[idx_name] = d_res
                self.data_types[idx_name] = Int
                self.raw_data_arrays[idx_name] = self.np.arange(int(sz), dtype=self.np.int64)
                self.repeat_plate_dims[key] = alias_dim
                self.repeat_plate_aliases[alias_dim] = (d_res, idx_name)
            if d_res in self.seq_dims:
                self.seq_dims.add(alias_dim)
            out.append(alias_dim)
        return tuple(out)

    def _get_or_create_slice_index_data(
        self, base_dim: str, s_dim: str, st: int, lim: int
    ) -> str:
        b_res = str(self._resolve_dim(base_dim))
        s_res = str(self._resolve_dim(s_dim))
        key = (b_res, s_res, int(st), int(lim))
        existing = self.slice_index_data.get(key)
        if existing is not None:
            return existing
        idx_name = _sanitize_ident(f"sidx_{b_res}_{st}_{lim}", self.used_idents, prefix="i_")
        self.var_dims[idx_name] = (s_res,)
        self.index_of[idx_name] = b_res
        self.data_types[idx_name] = Int
        self.raw_data_arrays[idx_name] = self.np.arange(int(st), int(lim), dtype=self.np.int64)
        self.slice_index_data[key] = idx_name
        return idx_name

    def _materialize_unplated_slices(self, expr: Any, plate_dims: set[str]) -> Any:
        """Convert unplated `slice_axis` on bindable bases into static `index[Base][Slice]` lookups."""
        if not isinstance(expr, _SymExpr):
            return expr
        if expr.op == "slice_axis":
            base, pos, st, lim = expr.args
            pos_i = int(pos)
            st_i = int(st)
            lim_i = int(lim)
            if not expr.dims:
                new_base = self._materialize_unplated_slices(base, plate_dims)
                return _SymExpr("slice_axis", (new_base, pos_i, st_i, lim_i), dims=())
            s_dim = str(self._resolve_dim(expr.dims[0]))
            if s_dim in plate_dims:
                new_base = self._materialize_unplated_slices(base, plate_dims)
                return _SymExpr("slice_axis", (new_base, pos_i, st_i, lim_i), dims=(s_dim,))
            # Unplated `slice_axis` (e.g. `s_yr[1:]` inside `phi_sin @ (s_yr[1:] * b_sin)` or `sum(a[1:3])`)
            if (
                pos_i != 0
                or _is_op(base, "concat")
                or _is_op(base, "stack")
                or _is_op(base, "transpose")
                or _is_op(base, "row_matmul")
                or (_is_op(base, "index") and _is_op(base.args[0], "concat"))
            ):
                new_base = self._materialize_unplated_slices(base, plate_dims)
                return _SymExpr("slice_axis", (new_base, pos_i, st_i, lim_i), dims=(s_dim,))
            new_base = self._materialize_unplated_slices(base, set())
            base_dims = self._expr_dims(new_base)
            if not base_dims:
                return _SymExpr("slice_axis", (new_base, pos_i, st_i, lim_i), dims=(s_dim,))
            idx_name = self._get_or_create_slice_index_data(base_dims[0], s_dim, st_i, lim_i)
            return _SymExpr("index", (new_base, _SymExpr("ref", name=idx_name)))
        if expr.op == "index":
            base, *elems = expr.args
            base_dims = self._expr_dims(base)
            for pos, e in enumerate(elems):
                if e != slice(None) and _is_scalar(e) and pos < len(base_dims):
                    self.seq_dims.add(base_dims[pos])
            if _is_op(base, "slice_axis"):
                # Indexed `slice_axis` uses Mode A offset shifting cleanly
                extra_s = {str(self._resolve_dim(base.dims[0]))} if base.dims else set()
                new_base = self._materialize_unplated_slices(base, plate_dims | extra_s)
                new_elems = [self._materialize_unplated_slices(e, plate_dims) for e in elems]
                return _SymExpr("index", (new_base, *new_elems))
            new_base = self._materialize_unplated_slices(base, set())
            new_elems = [self._materialize_unplated_slices(e, plate_dims) for e in elems]
            return _SymExpr("index", (new_base, *new_elems))
        if expr.op in ("sum", "log_sum_exp", "softmax"):
            inner_plates = set(plate_dims)
            if expr.op == "softmax":
                d = self._expr_dims(expr.args[0])
                if d:
                    inner_plates.discard(d[-1])
            elif expr.dims:
                for rd in expr.dims:
                    inner_plates.discard(str(self._resolve_dim(rd)))
            else:
                inner_plates.clear()
            return _SymExpr(
                expr.op,
                (self._materialize_unplated_slices(expr.args[0], inner_plates),),
                dims=expr.dims,
            )
        if expr.op == "matmul":
            lhs, rhs = expr.args
            ld, rd = self._expr_dims(lhs), self._expr_dims(rhs)
            l_plates = plate_dims - ({ld[-1]} if ld else set())
            r_plates = plate_dims - set(rd)
            return _SymExpr(
                "matmul",
                (
                    self._materialize_unplated_slices(lhs, l_plates),
                    self._materialize_unplated_slices(rhs, r_plates),
                ),
            )
        if expr.op == "scan":
            seq_d, t_v, c_v, init_e, body_e, coll = expr.args
            r_seq = str(self._resolve_dim(seq_d))
            new_init = self._materialize_unplated_slices(init_e, set())
            new_body = self._materialize_unplated_slices(body_e, {r_seq})
            return _SymExpr("scan", (seq_d, t_v, c_v, new_init, new_body, coll), dims=expr.dims)
        if expr.op == "log_sum_exp_axes":
            inner_e, lse_axes = expr.args
            in_d = self._expr_dims(inner_e)
            red_set = {int(a) for a in lse_axes}
            inner_plates = set(plate_dims) | {in_d[a] for a in red_set if a < len(in_d)}
            return _SymExpr(
                "log_sum_exp_axes",
                (self._materialize_unplated_slices(inner_e, inner_plates), lse_axes),
                dims=expr.dims,
            )
        if expr.op == "concat":
            dim, sizes, *parts = expr.args
            new_parts = [self._materialize_unplated_slices(p, plate_dims) for p in parts]
            return _SymExpr("concat", (dim, sizes, *new_parts), dims=expr.dims)
        if expr.op == "stack":
            axis, *parts = expr.args
            new_parts = [self._materialize_unplated_slices(p, plate_dims) for p in parts]
            return _SymExpr("stack", (axis, *new_parts), dims=expr.dims)
        new_args = tuple(self._materialize_unplated_slices(a, plate_dims) for a in expr.args)
        return _SymExpr(expr.op, new_args, name=expr.name, dims=expr.dims)

    def _collect_seq_dims_for_expr(self, expr: Any, plate_dims: set[str]) -> None:
        """Mark all base/plate dims that require `seq` (for `+ start`, `- offset`, or `< bound`)."""
        if not isinstance(expr, _SymExpr):
            return
        if expr.op == "scan":
            seq_d, t_v, c_v, init_e, body_e, coll = expr.args
            r_seq = str(self._resolve_dim(seq_d))
            out_dims = self._expr_dims(expr)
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
            in_dims = self._expr_dims(inner_e)
            red_ax_set = {int(a) for a in lse_axes}
            red_dims = tuple(in_dims[a] for a in sorted(red_ax_set))
            direct_ok = (
                len(set(in_dims)) == len(in_dims)
                and all(d not in plate_dims for d in red_dims)
                and not self._contains_op(
                    inner_e,
                    {
                        "axis_map",
                        "dyn_slice",
                        "concat",
                        "transpose",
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
                s_dim = str(self._resolve_dim(cur_s.dims[0])) if cur_s.dims else None
                layers.append((int(pos), s_dim, int(st)))
                cur_s = inner_base
            base_dims = self._expr_dims(cur_s)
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
            cat_dim = str(self._resolve_dim(expr.dims[0]))
            if cat_dim in plate_dims:
                self.seq_dims.add(cat_dim)
            for sz, p in zip(part_sizes, parts):
                pd = self._expr_dims(p)
                if sz > 1 and pd:
                    self.seq_dims.add(pd[0])
                elif sz == 1 and pd and len(pd) == len(self._expr_dims(expr)):
                    self.seq_dims.add(pd[0])
                self._collect_seq_dims_for_expr(p, plate_dims)
            return
        if expr.op == "index":
            base, *elems = expr.args
            base_dims = self._expr_dims(base)
            for pos, e in enumerate(elems):
                if e != slice(None) and _is_scalar(e) and pos < len(base_dims):
                    self.seq_dims.add(base_dims[pos])
            if _is_op(base, "slice_axis"):
                if base.dims:
                    s_dim = str(self._resolve_dim(base.dims[0]))
                    if s_dim in plate_dims:
                        self.seq_dims.add(s_dim)
                self._collect_seq_dims_for_expr(base, plate_dims)
            elif _is_op(base, "concat"):
                self._collect_seq_dims_for_expr(base, plate_dims)
            else:
                self._collect_seq_dims_for_expr(base, plate_dims)
            for e in elems:
                self._collect_seq_dims_for_expr(e, plate_dims)
            return
        for a in expr.args:
            self._collect_seq_dims_for_expr(a, plate_dims)

    def _precollect_vectorized(
        self, expr: Any, target_dims: tuple[str, ...], active_plates: set[str]
    ) -> None:
        """Pre-register any `seq` dims and repeat companion dims needed by `_render_vectorized`."""
        t_dims = self._resolve_dims(target_dims)
        if t_dims and self._needs_scan_all_materialization(expr, t_dims):
            active = set(active_plates)
            for d in t_dims:
                loop_d = self._get_loop_dim_for(d, active)
                active.add(loop_d)
            self._collect_seq_dims_for_expr(expr, active)
        else:
            self._collect_seq_dims_for_expr(expr, active_plates)

    def _has_trailing_partial_index(self, expr: Any) -> bool:
        """True if `expr` contains `index(base, elems)` outside a `scan` that skips an earlier dim while indexing a later dim."""
        if not isinstance(expr, _SymExpr):
            return False
        if expr.op == "scan":
            return False
        if expr.op == "index":
            base, *elems = expr.args
            seen_slice = False
            for e in elems:
                if e == slice(None):
                    seen_slice = True
                elif seen_slice:
                    return True
        return any(self._has_trailing_partial_index(a) for a in expr.args)

    @staticmethod
    def _has_free_scan_vars(expr: Any, bound: frozenset[str] = frozenset()) -> bool:
        """True iff `expr` references a `scan_idx` or `scan_carry` not bound inside `expr`."""
        if not isinstance(expr, _SymExpr):
            return False
        if expr.op in ("scan_carry", "scan_idx"):
            return str(expr.name) not in bound
        if expr.op == "scan":
            _, t_v, c_v, init_e, body_e, _ = expr.args
            if _NumPyroTranslator._has_free_scan_vars(init_e, bound):
                return True
            inner_bound = bound | {str(t_v)} | ({str(c_v)} if str(c_v) != "_" else set())
            return _NumPyroTranslator._has_free_scan_vars(body_e, inner_bound)
        return any(_NumPyroTranslator._has_free_scan_vars(a, bound) for a in expr.args)

    def _is_top_level_bindable(self, expr: Any) -> bool:
        """True iff `expr` can be cleanly bound via top-level `tmp = <expr>` in `.num`."""
        if not isinstance(expr, _SymExpr):
            return False
        if expr.op in ("ref", "const_array", "gather_indices"):
            return False
        if self._has_free_scan_vars(expr):
            return False
        if self._contains_op(
            expr,
            {
                "slice_axis",
                "concat",
                "stack",
                "transpose",
                "row_matmul",
                "cholesky",
                "axis_map",
                "dyn_slice",
                "log_sum_exp_axes",
            },
            stop_at_scan=True,
        ):
            return False
        if self._has_trailing_partial_index(expr):
            return False
        dims = self._expr_dims(expr)
        if any(d in self.stack_dims or d not in self.dim_sizes for d in dims):
            return False
        return True

    def _hoist_and_emit_shared(
        self, expr: Any, hoisted_map: dict[Any, _SymExpr]
    ) -> Any:
        """Hoist shared non-trivial subexpressions (DAG CSE) and non-ref index/log_ndtr bases into `.num` locals."""
        # Count structural occurrences & force-hoist non-ref bases of `index` / `log_ndtr` / `erfc`.
        # Key all dicts/sets via `_cse_key` (never raw `slice`, which is unhashable in Python 3.10–3.11!).
        counts: dict[Any, int] = {}
        force_hoist: set[Any] = set()
        order: list[tuple[Any, _SymExpr]] = []

        def _visit(node: Any) -> None:
            if not isinstance(node, _SymExpr):
                return
            key = _cse_key(node)
            if key in hoisted_map:
                return
            if key in counts:
                counts[key] += 1
                return
            if node.op == "scan":
                seq_d, t_v, c_v, init_e, body_e, coll = node.args
                _visit(init_e)
                _visit(body_e)
            elif node.op == "index":
                base, *elems = node.args
                if isinstance(base, _SymExpr) and base.op != "ref" and self._is_top_level_bindable(base):
                    force_hoist.add(_cse_key(base))
                _visit(base)
                for e in elems:
                    _visit(e)
            elif node.op in ("log_ndtr", "erfc"):
                arg = node.args[0]
                if isinstance(arg, _SymExpr) and arg.op != "ref" and self._is_top_level_bindable(arg):
                    if not (arg.op == "neg" and isinstance(arg.args[0], _SymExpr) and arg.args[0].op == "ref"):
                        force_hoist.add(_cse_key(arg))
                _visit(arg)
            else:
                for a in node.args:
                    _visit(a)
            counts[key] = 1
            order.append((key, node))

        _visit(expr)

        def _rewrite(node: Any) -> Any:
            if not isinstance(node, _SymExpr):
                return node
            key = _cse_key(node)
            if key in hoisted_map:
                return hoisted_map[key]
            if node.op == "scan":
                seq_d, t_v, c_v, init_e, body_e, coll = node.args
                return _SymExpr(
                    "scan", (seq_d, t_v, c_v, _rewrite(init_e), _rewrite(body_e), coll), dims=node.dims
                )
            if node.op == "log_sum_exp_axes":
                inner_e, axes = node.args
                return _SymExpr("log_sum_exp_axes", (_rewrite(inner_e), axes), dims=node.dims)
            if node.op == "concat":
                dim, sizes, *parts = node.args
                return _SymExpr("concat", (dim, sizes, *(_rewrite(p) for p in parts)), dims=node.dims)
            if node.op == "stack":
                axis, *parts = node.args
                return _SymExpr("stack", (axis, *(_rewrite(p) for p in parts)), dims=node.dims)
            if node.op == "axis_map":
                inner_e, positions, out_rank = node.args
                return _SymExpr("axis_map", (_rewrite(inner_e), positions, out_rank), dims=node.dims)
            return _SymExpr(
                node.op,
                tuple(_rewrite(a) for a in node.args),
                name=node.name,
                dims=node.dims,
            )

        # Emit hoisted bindings in post-order (children before parents)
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
            self.hoist_counter += 1
            tmp_name = _sanitize_ident(f"t_{self.hoist_counter}", self.used_idents, prefix="t_")
            self.var_dims[tmp_name] = self._expr_dims(rewritten)
            self.out.bind(tmp_name, self._render_expr(rewritten, ()))
            ref_expr = _SymExpr("ref", name=tmp_name)
            hoisted_map[key] = ref_expr

        return _rewrite(expr)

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
            is_binom_n = num_family in ("binomial", "binomial_logit") and p_idx == 0
            if _is_op(pnode.expr, "const_array"):
                if spec.event_rank == 1 and p_idx == 0:
                    pnode = self._lift_const_array(pnode, event_dims)
                elif spec.event_rank == 1 and p_idx == 1 and len(pnode.shape) == 2:
                    pnode = self._lift_const_array(pnode, event_dims * 2)
                elif len(pnode.shape) == len(batch_dims):
                    pnode = self._lift_const_array(pnode, batch_dims, force_int=is_binom_n)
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
                    pnode = self._lift_const_array(pnode, force_int=is_binom_n)
            elif is_binom_n and _is_op(pnode.expr, "ref"):
                # Validate integer/float total_count in its original dtype BEFORE any float cast
                ref_name = str(pnode.expr.name)
                if ref_name in self.data_types and ref_name in self.raw_data_arrays:
                    _validate_nonneg_exact_int_array(
                        self.raw_data_arrays[ref_name],
                        context=f"site {site.raw_name!r}: `{num_family}`",
                    )
                    self.data_types[ref_name] = Int
            lifted_params.append(pnode)
        param_nodes = lifted_params

        # Simplify `mv_normal_chol(loc, cholesky(K))` -> `mv_normal(loc, K)` and validate Cholesky factor
        if num_family == "mv_normal_chol":
            chol_node = param_nodes[1]
            chol_expr = chol_node.expr
            if _is_op(chol_expr, "ref") and str(chol_expr.name) in self.det_nodes:
                chol_expr = self.det_nodes[str(chol_expr.name)].expr
            if _is_op(chol_expr, "cholesky"):
                cov_expr = chol_expr.args[0]
                param_nodes[1] = _Node(
                    expr=cov_expr,
                    shape=chol_node.shape,
                    dims=chol_node.dims,
                    dtype=chol_node.dtype,
                )
                num_family = "mv_normal"
            elif not self._is_proven_cholesky(chol_node):
                raise UnsupportedNumPyroModelError(
                    f"site {site.raw_name!r}: MultivariateNormal(scale_tril=...) requires a "
                    "proven lower-triangular Cholesky factor with positive diagonal "
                    "(LKJCholesky, diag(positive) @ LKJCholesky, cholesky(symmetric_K), "
                    "or verified constant lower-triangular matrix)"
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
                _validate_nonneg_exact_int_array(
                    n_cval,
                    context=f"site {site.raw_name!r}: `{num_family}`",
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
            "pareto",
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

        if num_family == "pareto" and cd.pareto_from_affine:
            if not self._is_positive_node(param_nodes[0]):
                raise UnsupportedNumPyroModelError(
                    f"site {site.raw_name!r}: AffineTransform scale for Pareto must be proven "
                    "strictly positive"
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
            if len(p_batch) > len(resolved_batch):
                raise UnsupportedNumPyroModelError(
                    f"site {site.raw_name!r}: parameter dims {p_batch} exceed site batch dims {resolved_batch}"
                )
            aligned_site_batch = resolved_batch[len(resolved_batch) - len(p_batch) :]
            for pd, bd in zip(p_batch, aligned_site_batch):
                if pd != bd:
                    if self._try_unify_dims(pd, bd) is None:
                        raise UnsupportedNumPyroModelError(
                            f"site {site.raw_name!r}: parameter dim {pd!r} is not in site batch dims {resolved_batch}"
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
            elif num_family == "pareto":
                scale_n = param_nodes[0]
                if _named_dims(scale_n.dims):
                    raise UnsupportedNumPyroModelError(
                        f"site {site.raw_name!r}: `.num` `lower(...)` support for Pareto requires "
                        f"a scalar scale bound, got dims {_named_dims(scale_n.dims)}"
                    )
                support_ty = Lower(self._render_expr(scale_n.expr, ()))
            elif num_family == "uniform":
                lo_n, hi_n = param_nodes[0], param_nodes[1]
                if _named_dims(lo_n.dims) or _named_dims(hi_n.dims):
                    raise UnsupportedNumPyroModelError(
                        f"site {site.raw_name!r}: `.num` `interval(low, high)` support for Uniform "
                        f"requires scalar bounds, got dims {_named_dims(lo_n.dims)} and {_named_dims(hi_n.dims)}"
                    )
                lo_c = _constant_scalar(lo_n.const_val)
                hi_c = _constant_scalar(hi_n.const_val)
                if lo_c is not None and hi_c is not None and float(lo_c) == 0.0 and float(hi_c) == 1.0:
                    support_ty = Unit
                else:
                    support_ty = Interval(
                        self._render_expr(lo_n.expr, ()),
                        self._render_expr(hi_n.expr, ()),
                    )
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

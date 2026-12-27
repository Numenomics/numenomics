"""ArviZ conversion (`InferenceData` / `xarray.DataTree`) for Numenomics `NumFit` artifacts."""

from __future__ import annotations

import inspect
import json
import re
from typing import TYPE_CHECKING, Any, Mapping

from .ppl import NumFit, _native_module

if TYPE_CHECKING:
    import numpy as np

_INDEXED_RE = re.compile(r"^([^\[]+)\[([0-9,\s]+)\]$")


def _require_arviz() -> Any:
    try:
        import arviz as az
    except ImportError as exc:
        raise ImportError(
            "arviz is required for NumFit.to_arviz(); install it with: "
            "pip install 'numenomics[arviz]' (or pip install arviz)"
        ) from exc
    return az


def _uses_arviz_v1_from_dict(from_dict_fn: Any, az_mod: Any) -> bool:
    """Return True when `az.from_dict` uses the ArviZ >= 1.0 `(data, ...)` signature."""
    try:
        params = inspect.signature(from_dict_fn).parameters
    except (TypeError, ValueError):
        params = {}
    if "posterior" in params:
        return False
    if "data" in params:
        return True
    version = str(getattr(az_mod, "__version__", ""))
    if version:
        major = version.split(".", 1)[0]
        if major.isdigit():
            return int(major) >= 1
    return False


def _group_posterior_draws(
    draws_cdp: np.ndarray, param_names: list[str]
) -> dict[str, np.ndarray]:
    """Group column-indexed scalar draws `(chains, draws, n_params)` into named arrays.

    Examples:
    - `["mu"]` -> `{"mu": shape (chains, draws)}`
    - `["a[0]", "a[1]", "a[2]"]` -> `{"a": shape (chains, draws, 3)}`
    - `["u[0,0]", "u[0,1]", "u[1,0]", "u[1,1]"]` -> `{"u": shape (chains, draws, 2, 2)}`
    """
    n_chains, n_draws, n_params = draws_cdp.shape
    import numpy as np

    if len(param_names) != n_params:
        raise ValueError(
            f"param_names length {len(param_names)} does not match draw columns {n_params}"
        )

    grouped: dict[str, list[tuple[tuple[int, ...] | None, int]]] = {}
    order: list[str] = []
    for col, raw_name in enumerate(param_names):
        m = _INDEXED_RE.match(raw_name)
        if m:
            base = m.group(1)
            idx = tuple(int(part.strip()) for part in m.group(2).split(","))
        else:
            base = raw_name
            idx = None
        if base not in grouped:
            grouped[base] = []
            order.append(base)
        grouped[base].append((idx, col))

    posterior: dict[str, np.ndarray] = {}
    for base in order:
        entries = grouped[base]
        if len(entries) == 1 and entries[0][0] is None:
            posterior[base] = np.ascontiguousarray(draws_cdp[:, :, entries[0][1]])
            continue
        if any(idx is None for idx, _ in entries):
            # Mixed scalar and indexed with same base: keep distinct verbatim names.
            for idx, col in entries:
                posterior[param_names[col]] = np.ascontiguousarray(draws_cdp[:, :, col])
            continue
        ranks = {len(idx) for idx, _ in entries if idx is not None}
        if len(ranks) != 1:
            for _, col in entries:
                posterior[param_names[col]] = np.ascontiguousarray(draws_cdp[:, :, col])
            continue
        rank = next(iter(ranks))
        # Support both 0-based (`numfit`) and 1-based (`Stan`) indexing consistently.
        mins = [min(idx[d] for idx, _ in entries if idx is not None) for d in range(rank)]
        maxs = [max(idx[d] for idx, _ in entries if idx is not None) for d in range(rank)]
        offset = [0 if mn == 0 else mn for mn in mins]
        shape = tuple(mx - off + 1 for mx, off in zip(maxs, offset))
        out = np.full((n_chains, n_draws, *shape), np.nan, dtype=np.float64)
        for idx, col in entries:
            assert idx is not None
            shifted = tuple(i - off for i, off in zip(idx, offset))
            out[(slice(None), slice(None), *shifted)] = draws_cdp[:, :, col]
        posterior[base] = out
    return posterior


def _reshape_stat_array(
    val: Any, n_chains: int, n_draws: int, name: str
) -> np.ndarray:
    import numpy as np

    arr = np.asarray(val)
    if arr.shape == (n_chains, n_draws):
        return arr
    if arr.shape == (n_draws, n_chains):
        return arr.T
    if arr.ndim == 1 and arr.size == n_chains * n_draws:
        return arr.reshape(n_chains, n_draws)
    raise ValueError(
        f"sample_stats[{name!r}] has shape {arr.shape}, expected "
        f"({n_chains}, {n_draws}) or ({n_chains * n_draws},)"
    )


def _extract_observed_names_from_source(num_source: str) -> list[str]:
    names: list[str] = []
    for match in re.finditer(r"\bobserve\s+([A-Za-z_][A-Za-z0-9_]*)", num_source):
        nm = match.group(1)
        if nm not in names:
            names.append(nm)
    return names


def to_arviz(
    fit: NumFit,
    *,
    data: Mapping[str, Any] | None = None,
    coords: Mapping[str, Any] | None = None,
    dims: Mapping[str, Any] | None = None,
    log_likelihood: Mapping[str, Any] | None = None,
    observed_data: Mapping[str, Any] | None = None,
    sample_stats: Mapping[str, Any] | None = None,
) -> Any:
    """Convert a [`NumFit`] artifact into an ArviZ `InferenceData` (0.x) or `xarray.DataTree` (1.x).

    Populates:
    - `posterior`: chain-structured `(chain, draw, ...)` arrays grouped by parameter name.
    - `sample_stats`: per-draw `diverging` (when exact per-draw stats are available or total
      divergences is 0), plus `energy`, `tree_depth`, `step_size`, `acceptance_rate`, `lp`
      when present in `fit` or supplied via `sample_stats`.
    - `log_likelihood`: supplied explicitly via `log_likelihood`, or computed automatically
      via `ppl_log_likelihood` when `data` is provided and `fit.num_source` is available.
    - `observed_data`: supplied explicitly via `observed_data`, or extracted automatically
      from `data` for observed model variables.

    Supports both ArviZ `< 1.0` (`az.from_dict(posterior=..., ...)`) and ArviZ `>= 1.0`
    (`az.from_dict({"posterior": ..., ...}, ...)`).
    Raises `ImportError` with an install hint when `arviz` is not installed.
    """
    if not isinstance(fit, NumFit):
        raise TypeError(f"to_arviz() expects a NumFit instance, got {type(fit).__name__}")

    az = _require_arviz()
    import numpy as np

    raw_draws = np.asarray(fit.draws, dtype=np.float64)
    if raw_draws.ndim != 2 or raw_draws.shape[0] == 0:
        raise ValueError("NumFit contains no draws to convert to InferenceData")
    n_total, n_params = raw_draws.shape
    n_chains = fit.chains if fit.chains > 0 else 1
    n_draws = fit.draws_per_chain if fit.draws_per_chain > 0 else n_total // n_chains
    if n_chains * n_draws != n_total:
        raise ValueError(
            f"NumFit draw count {n_total} does not match chains ({n_chains}) * "
            f"draws_per_chain ({n_draws})"
        )

    # `NumFit.draws` is stored in deterministic chain-major order.
    draws_cdp = raw_draws.reshape(n_chains, n_draws, n_params)
    posterior = _group_posterior_draws(draws_cdp, fit.param_names)

    # Assemble sample_stats
    stats_out: dict[str, np.ndarray] = {}
    payload_stats = fit._payload.get("sample_stats")
    if isinstance(payload_stats, Mapping):
        for key in ("diverging", "energy", "tree_depth", "treedepth", "step_size", "acceptance_rate", "lp"):
            if key in payload_stats and payload_stats[key] is not None:
                arr = _reshape_stat_array(payload_stats[key], n_chains, n_draws, key)
                stats_out["tree_depth" if key == "treedepth" else key] = (
                    arr.astype(bool) if key == "diverging" else arr
                )

    if sample_stats is not None:
        for key, val in sample_stats.items():
            if val is None:
                continue
            arr = _reshape_stat_array(val, n_chains, n_draws, key)
            stats_out["tree_depth" if key == "treedepth" else key] = (
                arr.astype(bool) if key == "diverging" else arr
            )

    # If total divergences == 0, every draw is provably non-divergent.
    if "diverging" not in stats_out and fit.divergences == 0:
        stats_out["diverging"] = np.zeros((n_chains, n_draws), dtype=bool)

    # Compute or reshape log_likelihood
    ll_out: dict[str, np.ndarray] | None = None
    computed_obs_names: list[str] = []
    if log_likelihood is not None:
        ll_out = {}
        for key, val in log_likelihood.items():
            arr = np.asarray(val, dtype=np.float64)
            if arr.shape[:2] == (n_chains, n_draws):
                ll_out[str(key)] = arr
            elif arr.ndim >= 1 and arr.shape[0] == n_total:
                ll_out[str(key)] = arr.reshape(n_chains, n_draws, *arr.shape[1:])
            else:
                raise ValueError(
                    f"log_likelihood[{key!r}] has shape {arr.shape}, incompatible with "
                    f"({n_chains}, {n_draws}, ...)"
                )
    elif data is not None and fit.num_source.strip():
        native = _native_module()
        if native is not None and hasattr(native, "ppl_log_likelihood"):
            ll_doc = json.loads(
                native.ppl_log_likelihood(fit.to_json(), json.dumps(dict(data)))
            )
            computed_obs_names = list(ll_doc.get("obs_names", []))
            raw_ll_map = ll_doc.get("log_likelihood", {})
            if raw_ll_map:
                ll_out = {}
                for obs_name, mat in raw_ll_map.items():
                    arr = np.asarray(mat, dtype=np.float64)
                    if arr.shape[0] == n_total:
                        ll_out[str(obs_name)] = arr.reshape(n_chains, n_draws, *arr.shape[1:])

    # Assemble observed_data
    obs_out: dict[str, np.ndarray] | None = None
    if observed_data is not None:
        obs_out = {str(k): np.asarray(v) for k, v in observed_data.items()}
    elif data is not None:
        obs_candidates = list(computed_obs_names)
        if not obs_candidates and fit.num_source:
            obs_candidates = _extract_observed_names_from_source(fit.num_source)
        found = {
            k: np.asarray(data[k])
            for k in obs_candidates
            if k in data and k != "dims"
        }
        if found:
            obs_out = found

    groups: dict[str, dict[str, np.ndarray]] = {"posterior": posterior}
    if stats_out:
        groups["sample_stats"] = stats_out
    if ll_out:
        groups["log_likelihood"] = ll_out
    if obs_out:
        groups["observed_data"] = obs_out

    coords_arg = dict(coords) if coords is not None else None
    dims_arg = dict(dims) if dims is not None else None

    if _uses_arviz_v1_from_dict(az.from_dict, az):
        idata = az.from_dict(groups, coords=coords_arg, dims=dims_arg)
    else:
        idata = az.from_dict(**groups, coords=coords_arg, dims=dims_arg)
    idata.attrs["model_name"] = fit.model_name
    idata.attrs["model_hash"] = fit.model_hash
    idata.attrs["certificates_verified"] = fit.certificates_verified
    idata.attrs["divergences"] = fit.divergences
    if isinstance(payload_stats, Mapping) and "e_bfmi" in payload_stats:
        idata.attrs["e_bfmi"] = list(payload_stats["e_bfmi"])
    return idata

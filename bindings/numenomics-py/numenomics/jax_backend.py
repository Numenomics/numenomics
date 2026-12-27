"""Black-box JAX adapter bridging arbitrary `log_prob_fn` densities into Numenomics NUTS.

Use `sample_jax(log_prob_fn, init_dim_or_params, ...)` when a custom JAX density
cannot (or need not) lower to `.num` — for example, neural-network likelihoods,
custom differential-equation solvers, or arbitrary user-defined JAX functions.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

from .ppl import NumFit, _native_module

if TYPE_CHECKING:
    import numpy as np


def _require_jax() -> tuple[Any, Any, Any]:
    try:
        import jax
        import jax.flatten_util
        import jax.numpy as jnp
    except ImportError as exc:
        raise ImportError(
            "sample_jax() requires `jax`; install it with `pip install jax`"
        ) from exc
    return jax, jnp, jax.flatten_util


def _pytree_param_names(params: Mapping[str, Any]) -> list[str]:
    """Generate canonical `NumFit` column names matching `jax.flatten_util.ravel_pytree` order."""
    import numpy as np

    # `jax.tree_util.tree_flatten` traverses dicts in sorted key order.
    names: list[str] = []
    for key in sorted(params.keys()):
        arr = np.asarray(params[key])
        if arr.ndim == 0 or arr.size == 1:
            names.append(str(key))
        elif arr.ndim == 1:
            for i in range(arr.shape[0]):
                names.append(f"{key}[{i}]")
        else:
            for idx in np.ndindex(arr.shape):
                idx_str = ",".join(str(i) for i in idx)
                names.append(f"{key}[{idx_str}]")
    return names


def _build_summaries(
    draws_chain_major: np.ndarray,
    param_names: list[str],
    rhats: Sequence[float],
    ess_bulks: Sequence[float],
) -> list[dict[str, Any]]:
    """Build `numfit/v1`-compatible parameter summary records from chain-major draws."""
    import numpy as np

    summaries: list[dict[str, Any]] = []
    for col, name in enumerate(param_names):
        vals = draws_chain_major[:, col]
        mean = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
        q05, q50, q95 = (float(q) for q in np.quantile(vals, [0.05, 0.50, 0.95]))
        rhat_v = float(rhats[col]) if col < len(rhats) else float("nan")
        ess_v = float(ess_bulks[col]) if col < len(ess_bulks) else float("nan")
        summaries.append(
            {
                "name": name,
                "mean": mean,
                "sd": sd,
                "q05": q05,
                "q50": q50,
                "q95": q95,
                "rhat": rhat_v if np.isfinite(rhat_v) else None,
                "ess_bulk": ess_v if np.isfinite(ess_v) else None,
            }
        )
    return summaries


def sample_jax(
    log_prob_fn: Callable[[Any], Any],
    init_dim_or_params: int | Mapping[str, Any] | np.ndarray | Sequence[float],
    *,
    chains: int = 4,
    warmup: int = 200,
    draws: int = 200,
    seed: int = 42,
    param_names: Sequence[str] | None = None,
    target_accept: float = 0.8,
    max_tree_depth: int = 10,
    model_name: str = "jax_model",
    jit: bool = True,
) -> NumFit:
    """Sample an arbitrary JAX `log_prob_fn` via Numenomics NUTS and return a [`NumFit`].

    Compiles `jax.jit(jax.value_and_grad(log_prob_fn))` and bridges it into the native
    Rust Numenomics Multinomial NUTS sampler (`run_callback_nuts`).

    Parameters
    ----------
    log_prob_fn:
        Callable returning a scalar log-density (up to an additive constant).
        Accepts either a 1D JAX array of shape `(dim,)` (when `init_dim_or_params` is an
        `int` or 1D sequence/array) or a `Mapping[str, ArrayLike]` PyTree (when
        `init_dim_or_params` is a mapping, e.g. `{"mu": 0.0, "beta": jnp.zeros(3)}`).
    init_dim_or_params:
        Either an integer dimension `dim >= 1`, a 1D initial parameter vector, or a
        `Mapping[str, ArrayLike]` defining the parameter PyTree structure.
    chains, warmup, draws, seed:
        MCMC chain count, warmup iterations, post-warmup draws per chain, and Philox seed.
    param_names:
        Optional explicit scalar parameter names (length `dim`). Inferred automatically
        from PyTree keys when `init_dim_or_params` is a mapping.
    target_accept:
        Dual-averaging target Metropolis acceptance probability in `(0, 1)`.
    max_tree_depth:
        Maximum NUTS binary tree depth.
    model_name:
        Model label recorded in the returned [`NumFit`].
    jit:
        Whether to wrap `jax.value_and_grad` in `jax.jit` (default `True`).
    """
    if not callable(log_prob_fn):
        raise TypeError(
            f"sample_jax() expects a callable log_prob_fn, got {type(log_prob_fn).__name__}"
        )
    native = _native_module()
    if native is None or not hasattr(native, "run_callback_nuts"):
        raise RuntimeError(
            "sample_jax() requires the compiled `numenomics._numenomics` native extension "
            "with `run_callback_nuts`"
        )

    jax, jnp, flatten_util = _require_jax()
    import numpy as np

    # Determine dimensionality, PyTree flattening, initial position, and canonical parameter names.
    user_init_position: list[float] | None = None
    if isinstance(init_dim_or_params, bool):
        raise TypeError("init_dim_or_params must be an int dimension, 1D array, or mapping")
    if isinstance(init_dim_or_params, int):
        if init_dim_or_params <= 0:
            raise ValueError(f"init_dim_or_params must be >= 1, got {init_dim_or_params}")
        dim = int(init_dim_or_params)
        probe_vec = jnp.zeros(dim, dtype=jnp.float64 if jax.config.jax_enable_x64 else jnp.float32)
        inferred_names = ["theta"] if dim == 1 else [f"theta[{i}]" for i in range(dim)]

        def flat_log_prob(theta: Any) -> Any:
            return log_prob_fn(theta)

    elif isinstance(init_dim_or_params, Mapping):
        if not init_dim_or_params:
            raise ValueError("init_dim_or_params mapping must be non-empty")
        float_dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
        canonical_map = {
            str(k): jnp.asarray(v, dtype=float_dtype) for k, v in init_dim_or_params.items()
        }
        probe_vec, unravel = flatten_util.ravel_pytree(canonical_map)
        dim = int(probe_vec.size)
        if dim <= 0:
            raise ValueError("init_dim_or_params mapping contains zero scalar parameters")
        probe_np = np.asarray(probe_vec, dtype=np.float64)
        if not np.all(np.isfinite(probe_np)):
            raise ValueError("init_dim_or_params mapping contains non-finite values")
        user_init_position = probe_np.tolist()
        inferred_names = _pytree_param_names(canonical_map)

        def flat_log_prob(theta: Any) -> Any:
            return log_prob_fn(unravel(theta))

    else:
        arr = np.asarray(init_dim_or_params, dtype=np.float64)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError(
                f"init_dim_or_params array must be non-empty 1D, got shape {arr.shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("init_dim_or_params array contains non-finite values")
        dim = int(arr.size)
        float_dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
        probe_vec = jnp.asarray(arr, dtype=float_dtype)
        user_init_position = arr.tolist()
        inferred_names = ["theta"] if dim == 1 else [f"theta[{i}]" for i in range(dim)]

        def flat_log_prob(theta: Any) -> Any:
            return log_prob_fn(theta)

    names = list(param_names) if param_names is not None else inferred_names
    if len(names) != dim:
        raise ValueError(f"param_names length {len(names)} does not match dim {dim}")

    def scalar_flat_log_prob(theta: Any) -> Any:
        val = flat_log_prob(theta)
        arr = jnp.asarray(val)
        if arr.ndim != 0:
            if arr.size == 1:
                arr = jnp.reshape(arr, ())
            else:
                raise ValueError(
                    f"log_prob_fn must return a scalar, got shape {tuple(arr.shape)}"
                )
        return arr

    vg_fn = jax.value_and_grad(scalar_flat_log_prob)
    if jit:
        vg_fn = jax.jit(vg_fn)

    # Probe once up front to trigger compilation and validate scalar output + gradient shape.
    probe_lp, probe_grad = vg_fn(probe_vec)
    probe_grad_np = np.asarray(probe_grad, dtype=np.float64)
    if probe_grad_np.shape != (dim,):
        raise ValueError(
            f"gradient of log_prob_fn has shape {probe_grad_np.shape}, expected ({dim},)"
        )
    _ = float(np.asarray(probe_lp))

    use_x64 = bool(jax.config.jax_enable_x64)
    in_dtype = jnp.float64 if use_x64 else jnp.float32

    def callback(theta_np: np.ndarray) -> tuple[float, np.ndarray]:
        lp_val, grad_val = vg_fn(jnp.asarray(theta_np, dtype=in_dtype))
        return float(np.asarray(lp_val)), np.ascontiguousarray(grad_val, dtype=np.float64)

    raw = native.run_callback_nuts(
        callback,
        dim,
        n_chains=int(chains),
        n_warmup=int(warmup),
        n_draws=int(draws),
        seed=int(seed),
        param_names=names,
        target_accept=float(target_accept),
        max_tree_depth=int(max_tree_depth),
        init_position=user_init_position,
    )

    # `raw["draws"]` is read-only `[n_draws, n_chains, n_params]`; convert to chain-major
    # `[n_chains * n_draws, n_params]` for `numfit/v1`.
    arr_dcp = np.asarray(raw["draws"], dtype=np.float64)
    n_draws_out, n_chains_out, n_params_out = arr_dcp.shape
    draws_chain_major = np.transpose(arr_dcp, (1, 0, 2)).reshape(
        n_chains_out * n_draws_out, n_params_out
    )

    summaries = _build_summaries(
        draws_chain_major,
        names,
        raw.get("split_rank_rhat", []),
        raw.get("ess_bulk", []),
    )
    payload: dict[str, Any] = {
        "schema_version": "numfit/v1",
        "model_name": str(model_name),
        "model_hash": "jax-blackbox",
        "num_source": "",
        "dim_sizes": {},
        "orig_dim": dim,
        "reduced_dim": dim,
        "explain_text": (
            f"Black-box JAX NUTS ({model_name}): dim={dim}, "
            f"jit={jit}, chains={n_chains_out}, draws={n_draws_out}"
        ),
        "certificates_verified": 0,
        "param_names": names,
        "draws": draws_chain_major.tolist(),
        "summaries": summaries,
        "summaries_from_draws": True,
        "divergences": int(raw.get("n_divergent", 0)),
        "chains": int(n_chains_out),
        "warmup": int(warmup),
        "draws_per_chain": int(n_draws_out),
        "sample_stats": {
            "e_bfmi": [float(x) for x in raw.get("e_bfmi", [])],
        },
    }
    return NumFit(payload)

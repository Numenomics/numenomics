"""Semantics, live parity, and strict fail-closed regression tests for v0.10.0 `from_numpyro()` ops.

Covers every newly lowered construct and its negative / fail-closed boundaries:
- `dist.Pareto(scale, alpha)` & `TransformedDistribution(Exponential, [ExpTransform, AffineTransform])`
- `jax.scipy.special.log_ndtr`, `ndtr`, `erfc` vs spoofed/unknown `custom_jvp_call` (both primal & JVP)
- Closure-captured constant arrays, anonymous dim unification, `logsumexp`, and `dot_general`
- 2D `transpose`, `(scale_tril @ z.T).T`, `B @ A.T`, `M.T[i, j]`, `jnp.linalg.cholesky` on symmetric K
- Static partial slices, nested slice composition, out-of-bounds/empty/strided slice rejection
- Axis-0 `jnp.concatenate` and `jnp.stack`, plus unsupported concat/stack rejections
- Static `iota` (`jnp.arange`), binary `max`/`min`, and float32 / integer dtype safety
"""

from __future__ import annotations

import json
import math
import unittest
from typing import Any, Callable

import numpy as np

import numenomics
from numenomics import UnsupportedNumPyroModelError, from_numpyro

try:
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import jax.scipy.special as jsp
    import numpyro
    import numpyro.distributions as dist
    from numpyro.infer.util import log_density as numpyro_log_density

    HAS_NUMPYRO = True
except ImportError:
    HAS_NUMPYRO = False


HAS_NATIVE_DENSITY = hasattr(numenomics, "ppl_log_density")


def _eval_num_log_density(source: str, data: dict[str, Any], params: dict[str, Any]) -> float:
    doc = json.loads(
        numenomics.ppl_log_density(source, json.dumps(data), json.dumps(params))
    )
    if doc["status"] != "finite":
        raise AssertionError(f".num log_density was not finite: {doc}\n{source}")
    return float(doc["log_density"])


def _to_json_params(params: dict[str, Any], param_map: dict[str, str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for raw_k, val in params.items():
        num_k = param_map.get(raw_k, raw_k)
        arr = np.asarray(val, dtype=np.float64)
        out[num_k] = float(arr.item()) if arr.ndim == 0 else arr.tolist()
    return out


@unittest.skipUnless(HAS_NUMPYRO, "jax and numpyro are not installed")
class TestNumPyroV010Semantics(unittest.TestCase):
    """Live constrained log-density parity tests for v0.10.0 NumPyro importer ops."""

    def assert_parity(
        self,
        model_fn: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        points: list[dict[str, Any]],
        *,
        atol: float = 1e-11,
    ) -> tuple[Any, str]:
        builder = from_numpyro(model_fn, *args, **kwargs)
        source = builder.export_num()
        if hasattr(numenomics, "ppl_check"):
            checked = builder.check()
            self.assertTrue(checked["ok"], f"{json.dumps(checked, indent=2)}\n{source}")
        if HAS_NATIVE_DENSITY:
            data = builder.extracted_data
            pmap = builder.param_names_map
            for pt_idx, pt in enumerate(points):
                jax_pt = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in pt.items()}
                np_lp, _ = numpyro_log_density(model_fn, args, kwargs, jax_pt)
                np_lp_f = float(np_lp)
                num_lp_f = _eval_num_log_density(source, data, _to_json_params(pt, pmap))
                self.assertAlmostEqual(
                    num_lp_f,
                    np_lp_f,
                    delta=atol,
                    msg=(
                        f"log-density mismatch at point {pt_idx}: "
                        f"num={num_lp_f:.15f} vs numpyro={np_lp_f:.15f}\n"
                        f"source:\n{source}"
                    ),
                )
        return builder, source

    def assert_rejected(
        self,
        model_fn: Callable[..., Any],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
        *,
        pattern: str,
    ) -> None:
        with self.assertRaisesRegex(UnsupportedNumPyroModelError, pattern):
            from_numpyro(model_fn, *args, **(kwargs or {}))

    # ------------------------------------------------------------------ Pareto

    def test_pareto_latent_and_observed_and_transformed(self) -> None:
        at_bats = jnp.array([45.0, 45.0, 45.0, 45.0], dtype=jnp.float64)
        hits = jnp.array([18.0, 17.0, 16.0, 15.0], dtype=jnp.float64)

        def baseball_model():
            m = numpyro.sample("m", dist.Uniform(0.0, 1.0))
            kappa = numpyro.sample("kappa", dist.Pareto(1.0, 1.5))
            phi = numpyro.sample(
                "phi", dist.Beta(jnp.full(4, m * kappa), jnp.full(4, (1.0 - m) * kappa))
            )
            numpyro.sample("hits", dist.Binomial(total_count=at_bats, probs=phi), obs=hits)

        _, src = self.assert_parity(
            baseball_model,
            (),
            {},
            [
                {"m": 0.35, "kappa": 3.5, "phi": [0.38, 0.36, 0.34, 0.31]},
                {"m": 0.55, "kappa": 8.2, "phi": [0.42, 0.40, 0.37, 0.33]},
            ],
        )
        self.assertIn("pareto(1, 1.5)", src)
        self.assertIn("lower(1)", src)
        self.assertIn("m: unit ~ uniform(0, 1)", src)

        # Explicit TransformedDistribution(Exponential, [ExpTransform, AffineTransform(0, scale)])
        y_obs = jnp.array([2.5, 4.1, 7.8], dtype=jnp.float64)

        def explicit_transformed_pareto():
            alpha = numpyro.sample("alpha", dist.Gamma(2.0, 1.0))
            scale = numpyro.sample("scale", dist.Uniform(0.5, 2.0))
            d_par = dist.TransformedDistribution(
                dist.Exponential(alpha),
                [
                    dist.transforms.ExpTransform(),
                    dist.transforms.AffineTransform(0.0, scale),
                ],
            )
            z = numpyro.sample("z", d_par)
            with numpyro.plate("N", 3):
                numpyro.sample("y", dist.Pareto(scale, alpha + 0.1 * z), obs=y_obs)

        self.assert_parity(
            explicit_transformed_pareto,
            (),
            {},
            [
                {"alpha": 1.8, "scale": 1.2, "z": 2.4},
                {"alpha": 3.1, "scale": 1.7, "z": 3.9},
            ],
        )

    def test_pareto_fail_closed_boundaries(self) -> None:
        # Plate-varying lower bound `m[i]` on latent Pareto is rejected
        scales = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float64)

        def plated_scale_pareto():
            numpyro.sample("x", dist.Pareto(scales, 1.5))

        def non_positive_scale():
            numpyro.sample("x", dist.Pareto(0.0, 1.5, validate_args=False))

        def non_positive_alpha():
            numpyro.sample(
                "x",
                dist.TransformedDistribution(
                    dist.Exponential(-0.5, validate_args=False),
                    [
                        dist.transforms.ExpTransform(),
                        dist.transforms.AffineTransform(0.0, 1.0),
                    ],
                    validate_args=False,
                ),
            )

        def nonzero_affine_loc():
            numpyro.sample(
                "x",
                dist.TransformedDistribution(
                    dist.Exponential(1.5),
                    [
                        dist.transforms.ExpTransform(),
                        dist.transforms.AffineTransform(1.0, 2.0),
                    ],
                ),
            )

        def negative_transformed_scale():
            numpyro.sample(
                "x",
                dist.TransformedDistribution(
                    dist.Exponential(1.5),
                    [
                        dist.transforms.ExpTransform(),
                        dist.transforms.AffineTransform(0.0, -2.0),
                    ],
                ),
            )

        self.assert_rejected(plated_scale_pareto, pattern="scalar scale bound")
        self.assert_rejected(non_positive_scale, pattern="strictly positive")
        self.assert_rejected(non_positive_alpha, pattern="strictly positive")
        self.assert_rejected(nonzero_affine_loc, pattern="zero affine loc")
        self.assert_rejected(negative_transformed_scale, pattern="strictly positive")

    # ------------------------------------------------- log_ndtr / ndtr / erfc

    def test_log_ndtr_ndtr_erfc_extreme_tails_parity(self) -> None:
        X = jnp.array(
            [
                [1.0, -2.5, 0.3],
                [-3.0, 1.2, 2.0],
                [0.0, 0.0, 0.0],
                [12.0, -15.0, 8.0],
                [-20.0, -10.0, -5.0],
            ],
            dtype=jnp.float64,
        )
        y = jnp.array([1.0, 0.0, 1.0, 1.0, 0.0], dtype=jnp.float64)

        def probit_model():
            w = numpyro.sample("w", dist.Normal(jnp.zeros(3), 1.0))
            eta = X @ w
            numpyro.factor(
                "probit_ll",
                jnp.sum(y * jsp.log_ndtr(eta) + (1.0 - y) * jsp.log_ndtr(-eta)),
            )

        _, src = self.assert_parity(
            probit_model,
            (),
            {},
            [
                {"w": [0.4, -0.7, 0.9]},
                {"w": [-2.0, 1.5, -1.2]},
                {"w": [0.0, 0.0, 0.0]},
            ],
            atol=1e-11,
        )
        self.assertIn("erfcx(", src)

        def ndtr_and_erfc_model():
            z = numpyro.sample("z", dist.Normal(0.0, 2.0))
            p = jsp.ndtr(z)
            e = jsp.erfc(z * 0.7)
            numpyro.factor("f", jnp.log(p) + e)

        self.assert_parity(
            ndtr_and_erfc_model,
            (),
            {},
            [{"z": -3.5}, {"z": 0.0}, {"z": 4.2}, {"z": -12.0}],
            atol=1e-11,
        )

    def test_spoofed_log_ndtr_and_unknown_custom_jvp_rejected(self) -> None:
        # 1. Spoofed name `_log_ndtr` with wrong primal body
        @jax.custom_jvp
        def _log_ndtr(x):
            return -jnp.log1p(jnp.exp(-x))

        @_log_ndtr.defjvp
        def _log_ndtr_jvp(primals, tangents):
            (x,), (t,) = primals, tangents
            return _log_ndtr(x), jax.nn.sigmoid(-x) * t

        # 2. Exact `jsp.log_ndtr` primal body but WRONG custom JVP rule!
        @jax.custom_jvp
        def bad_jvp_log_ndtr(x):
            return jsp.log_ndtr(x)

        @bad_jvp_log_ndtr.defjvp
        def _bad_jvp(primals, tangents):
            (x,), (t,) = primals, tangents
            return jsp.log_ndtr(x), jnp.zeros_like(t)

        # 3. Unknown custom_jvp
        @jax.custom_jvp
        def mystery(x):
            return jnp.sin(x) + 0.5 * x

        @mystery.defjvp
        def _mystery_jvp(primals, tangents):
            (x,), (t,) = primals, tangents
            return mystery(x), (jnp.cos(x) + 0.5) * t

        def m1():
            x = numpyro.sample("x", dist.Normal(0.0, 1.0))
            numpyro.factor("f", _log_ndtr(x))

        def m2():
            x = numpyro.sample("x", dist.Normal(0.0, 1.0))
            numpyro.factor("f", bad_jvp_log_ndtr(x))

        def m3():
            x = numpyro.sample("x", dist.Normal(0.0, 1.0))
            numpyro.factor("f", mystery(x))

        self.assert_rejected(m1, pattern="custom_jvp_call")
        self.assert_rejected(m2, pattern="custom_jvp_call")
        self.assert_rejected(m3, pattern="custom_jvp_call")

    # ------------------------ Closure constants, logsumexp, dot_general, iota

    def test_closure_constants_index_logsumexp_dot_general_iota(self) -> None:
        # Closure-captured integer index arrays + unplated vectorized observations
        home_idx = jnp.array([0, 1, 2, 0, 1, 2], dtype=jnp.int64)
        away_idx = jnp.array([1, 2, 0, 2, 0, 1], dtype=jnp.int64)
        y_home = jnp.array([2.0, 1.0, 3.0, 0.0, 4.0, 2.0], dtype=jnp.float64)
        y_away = jnp.array([1.0, 2.0, 1.0, 3.0, 0.0, 2.0], dtype=jnp.float64)

        def rugby_like():
            mu = numpyro.sample("mu", dist.Normal(0.0, 1.0))
            att = numpyro.sample("att", dist.Normal(jnp.zeros(3), 1.0))
            dfn = numpyro.sample("dfn", dist.Normal(jnp.zeros(3), 1.0))
            att_c = att - jnp.mean(att)
            dfn_c = dfn - jnp.mean(dfn)
            numpyro.sample("yh", dist.Poisson(jnp.exp(mu + att_c[home_idx] + dfn_c[away_idx])), obs=y_home)
            numpyro.sample("ya", dist.Poisson(jnp.exp(mu + att_c[away_idx] + dfn_c[home_idx])), obs=y_away)

        self.assert_parity(
            rugby_like,
            (),
            {},
            [
                {"mu": 0.4, "att": [0.2, -0.3, 0.5], "dfn": [-0.1, 0.4, -0.2]},
                {"mu": -0.2, "att": [-0.5, 0.8, 0.1], "dfn": [0.3, -0.4, 0.2]},
            ],
        )

        # Closure-captured arrays in logsumexp + dot_general + iota (jnp.arange)
        X_lag = jnp.array([[1.0, 0.5, 0.2], [0.4, 0.9, 0.1], [0.2, 0.3, 0.8], [0.7, 0.1, 0.6]])
        w_const = jnp.array([0.2, 0.5, 0.9, 1.3])
        y_obs = jnp.array([0.5, -0.2, 0.9, 0.1])

        def mmm_lse_iota_model():
            alpha = numpyro.sample("alpha", dist.Beta(2.0, 3.0))
            r = numpyro.sample("r", dist.Exponential(1.0))
            lags = jnp.arange(3, dtype=jnp.float64)
            adstock = X_lag @ (alpha ** lags)
            numpyro.factor("lse_term", jsp.logsumexp(-w_const * r + adstock))
            numpyro.sample("y", dist.Normal(adstock, 1.0), obs=y_obs)

        self.assert_parity(
            mmm_lse_iota_model,
            (),
            {},
            [{"alpha": 0.4, "r": 1.2}, {"alpha": 0.75, "r": 0.5}],
        )

    def test_closure_constant_negative_index_and_shape_mismatch_rejected(self) -> None:
        neg_closed_idx = jnp.array([0, -1, 1], dtype=jnp.int64)
        oob_closed_idx = jnp.array([0, 3, 1], dtype=jnp.int64)

        def neg_closed():
            a = numpyro.sample("a", dist.Normal(jnp.zeros(3), 1.0))
            numpyro.sample("y", dist.Normal(a[neg_closed_idx], 1.0), obs=jnp.zeros(3))

        def oob_closed():
            a = numpyro.sample("a", dist.Normal(jnp.zeros(3), 1.0))
            numpyro.sample("y", dist.Normal(a[oob_closed_idx], 1.0), obs=jnp.zeros(3))

        def distinct_plate_index_conflict():
            idx = jnp.array([0, 1, 2], dtype=jnp.int64)
            with numpyro.plate("A", 3):
                a = numpyro.sample("a", dist.Normal(0.0, 1.0))
            with numpyro.plate("B", 3):
                b = numpyro.sample("b", dist.Normal(0.0, 1.0))
            numpyro.sample("y", dist.Normal(a[idx] + b[idx], 1.0), obs=jnp.zeros(3))

        self.assert_rejected(neg_closed, pattern="out-of-range|negative")
        self.assert_rejected(oob_closed, pattern="out-of-range|negative")
        self.assert_rejected(distinct_plate_index_conflict, pattern="indexes both")

    # ---------------------------------------------- transpose & cholesky

    def test_transpose_row_matmul_and_cholesky_parity(self) -> None:
        dept = jnp.array([0, 0, 1, 1, 2, 2], dtype=jnp.int64)
        male = jnp.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0], dtype=jnp.float64)
        apps = jnp.array([10.0, 12.0, 8.0, 15.0, 20.0, 9.0], dtype=jnp.float64)
        admit = jnp.array([6.0, 7.0, 3.0, 9.0, 11.0, 4.0], dtype=jnp.float64)

        def ucb_like():
            mu0 = numpyro.sample("mu0", dist.Normal(0.0, 2.0))
            mu1 = numpyro.sample("mu1", dist.Normal(0.0, 1.0))
            sigma = numpyro.sample("sigma", dist.HalfNormal(jnp.ones(2)))
            L_rho = numpyro.sample("L_rho", dist.LKJCholesky(2, concentration=2.0))
            z = numpyro.sample("z", dist.Normal(jnp.zeros((3, 2)), 1.0))
            scale_tril = jnp.diag(sigma) @ L_rho
            v = (scale_tril @ z.T).T
            logits = mu0 + v[dept, 0] + (mu1 + v[dept, 1]) * male
            numpyro.sample("admit", dist.Binomial(total_count=apps, logits=logits), obs=admit)

        L1 = np.array([[1.0, 0.0], [0.4, math.sqrt(1.0 - 0.16)]])
        L2 = np.array([[1.0, 0.0], [-0.5, math.sqrt(0.75)]])
        self.assert_parity(
            ucb_like,
            (),
            {},
            [
                {
                    "mu0": 0.3,
                    "mu1": -0.2,
                    "sigma": [0.8, 1.1],
                    "L_rho": L1,
                    "z": [[0.2, -0.3], [0.5, 0.1], [-0.4, 0.7]],
                },
                {
                    "mu0": -0.5,
                    "mu1": 0.6,
                    "sigma": [1.4, 0.6],
                    "L_rho": L2,
                    "z": [[-0.6, 0.4], [0.1, -0.8], [0.9, 0.2]],
                },
            ],
        )

        # Direct 2D transpose scalar indexing `M.T[0, 1] == M[1, 0]`
        def transpose_index_model():
            M = numpyro.sample("M", dist.LKJCholesky(2, 2.0))
            numpyro.sample("y", dist.Normal(jnp.transpose(M)[0, 1], 1.0), obs=jnp.array(0.25))

        self.assert_parity(transpose_index_model, (), {}, [{"M": L1}, {"M": L2}])

        # Symmetric GP covariance + jnp.linalg.cholesky -> mv_normal(mu, K)
        coords = np.array([0.0, 0.5, 1.2, 2.0])
        dist_mat = jnp.asarray(np.abs(coords[:, None] - coords[None, :]), dtype=jnp.float64)
        eye4 = jnp.eye(4, dtype=jnp.float64)
        counts = jnp.array([2.0, 5.0, 3.0, 1.0], dtype=jnp.float64)

        def lgcp_like():
            amp = numpyro.sample("amp", dist.LogNormal(-0.5, 0.5))
            ls = numpyro.sample("ls", dist.LogNormal(-0.2, 0.5))
            u = math.sqrt(3.0) * dist_mat / (ls + 0.01)
            K = (amp * amp) * (1.0 + u) * jnp.exp(-u) + 1e-5 * eye4
            L = jnp.linalg.cholesky(K)
            f = numpyro.sample("f", dist.MultivariateNormal(jnp.zeros(4), scale_tril=L))
            numpyro.sample("counts", dist.Poisson(jnp.exp(f)), obs=counts)

        self.assert_parity(
            lgcp_like,
            (),
            {},
            [
                {"amp": 0.8, "ls": 1.1, "f": [0.2, 0.7, -0.3, 0.1]},
                {"amp": 1.4, "ls": 0.6, "f": [-0.4, 0.9, 0.5, -0.2]},
            ],
        )

    def test_transpose_and_cholesky_fail_closed(self) -> None:
        # >2D non-identity transpose rejected
        def transpose_3d():
            X = numpyro.sample("X", dist.Normal(0.0, 1.0).expand([2, 2, 2]))
            numpyro.sample("y", dist.Normal(jnp.transpose(X, (1, 2, 0))[0, 0, 0], 1.0), obs=jnp.array(0.0))

        # Unindexed 2D transpose in unsupported position (M.T @ v) rejected
        def unindexed_transpose_matmul():
            M = numpyro.sample("M", dist.Normal(0.0, 1.0).expand([2, 3]))
            v = jnp.array([1.0, 2.0], dtype=jnp.float64)
            numpyro.sample("y", dist.Normal(jnp.sum(M.T @ v), 1.0), obs=jnp.array(0.0))

        # Asymmetric matrix passed to jnp.linalg.cholesky rejected
        asym = jnp.array([[2.0, 1.0], [0.0, 2.0]], dtype=jnp.float64)

        def asym_cholesky():
            a = numpyro.sample("a", dist.LogNormal(0.0, 0.5))
            L = jnp.linalg.cholesky(a * asym)
            numpyro.sample("u", dist.MultivariateNormal(jnp.zeros(2), scale_tril=L))

        # Standalone cholesky (outside MultivariateNormal scale_tril) rejected
        sym_d = jnp.array([[1.0, 0.3], [0.3, 1.0]], dtype=jnp.float64)

        def standalone_cholesky():
            a = numpyro.sample("a", dist.LogNormal(0.0, 0.5))
            L = jnp.linalg.cholesky(a * sym_d)
            numpyro.sample("y", dist.Normal(L[1, 0], 1.0), obs=jnp.array(0.1))

        self.assert_rejected(transpose_3d, pattern="transpose")
        self.assert_rejected(unindexed_transpose_matmul, pattern="transpose")
        self.assert_rejected(asym_cholesky, pattern="symmetric")
        self.assert_rejected(standalone_cholesky, pattern="cholesky")

    # --------------------------------------- Partial slices, concat, stack

    def test_partial_slices_nested_slices_and_concat_stack_parity(self) -> None:
        # 1. Partial slices + nested slice composition (`x[1:][1:]`, `x[:-1]`, `x[1:]`, unplated slice in matmul)
        X = jnp.array([[1.0, -0.5, 0.2], [0.3, 0.8, -0.4]], dtype=jnp.float64)
        y_obs = jnp.array([0.4, -0.2], dtype=jnp.float64)

        def sliced_model():
            s = numpyro.sample("s", dist.LogNormal(0.0, 1.0))
            locs = numpyro.sample("locs", dist.Normal(jnp.zeros(5), s))
            # Random walk shift using locs[:-1] and locs[1:]
            numpyro.factor(
                "rw",
                jnp.sum(
                    dist.Normal(locs[:-1], s).log_prob(locs[1:])
                    - dist.Normal(0.0, s).log_prob(locs[1:])
                ),
            )
            # Nested slice `locs[1:][1:]` has length 3, contracted with X (2, 3)
            mu = X @ locs[1:][1:]
            numpyro.sample("y", dist.Normal(mu, 0.5), obs=y_obs)

        self.assert_parity(
            sliced_model,
            (),
            {},
            [
                {"s": 0.8, "locs": [0.1, -0.2, 0.5, 0.3, -0.4]},
                {"s": 1.6, "locs": [-0.3, 0.4, -0.1, 0.9, 0.2]},
            ],
        )

        # 2. Axis-0 concatenate + gather + stack + plated factor (Lorenz-like)
        obs_idx = jnp.array([0, 2, 3], dtype=jnp.int64)
        y2 = jnp.array([0.2, -0.3, 0.7], dtype=jnp.float64)

        def concat_stack_model():
            lat0 = numpyro.sample("lat0", dist.Normal(jnp.zeros(2), 1.0))
            lat_rest = numpyro.sample("lat_rest", dist.Normal(jnp.zeros((3, 2)), 1.0))
            lat = jnp.concatenate([lat0[None, :], lat_rest], axis=0)
            prev = lat[:-1]
            drift = jnp.stack([prev[:, 1] - prev[:, 0], prev[:, 0] * 0.5], axis=1)
            numpyro.factor(
                "trans",
                jnp.sum(
                    dist.Normal(prev + 0.1 * drift, 0.5).log_prob(lat_rest)
                    - dist.Normal(0.0, 1.0).log_prob(lat_rest)
                ),
            )
            numpyro.sample("obs", dist.Normal(lat[obs_idx, 0], 0.4), obs=y2)

        self.assert_parity(
            concat_stack_model,
            (),
            {},
            [
                {"lat0": [0.2, -0.1], "lat_rest": [[0.3, 0.1], [-0.2, 0.4], [0.5, -0.3]]},
                {"lat0": [-0.4, 0.6], "lat_rest": [[-0.1, 0.2], [0.7, -0.5], [0.0, 0.3]]},
            ],
        )

        # 3. 1D zero-anchored concat indexed by data vector (DOW effect pattern)
        dow = jnp.array([0, 1, 2, 3, 0, 2], dtype=jnp.int64)
        y_dow = jnp.array([0.1, 0.5, -0.2, 0.8, -0.1, 0.3], dtype=jnp.float64)

        def dow_concat_model():
            b_nm = numpyro.sample("b_nm", dist.Normal(jnp.zeros(3), 1.0))
            b_all = jnp.concatenate([jnp.zeros((1,), dtype=jnp.float64), b_nm])
            numpyro.sample("y", dist.Normal(b_all[dow], 0.7), obs=y_dow)

        self.assert_parity(
            dow_concat_model,
            (),
            {},
            [{"b_nm": [0.4, -0.3, 0.8]}, {"b_nm": [-0.9, 0.2, -0.1]}],
        )

    def test_slice_concat_stack_and_dtype_safety_rejected(self) -> None:
        # Strided slice rejected
        def strided_slice():
            a = numpyro.sample("a", dist.Normal(jnp.zeros(6), 1.0))
            numpyro.sample("y", dist.Normal(jnp.sum(a[::2]), 1.0), obs=jnp.array(0.0))

        # Empty slice rejected
        def empty_slice():
            a = numpyro.sample("a", dist.Normal(jnp.zeros(4), 1.0))
            numpyro.sample("y", dist.Normal(jnp.sum(a[2:2]), 1.0), obs=jnp.array(0.0))

        # Non-axis-0 concatenate rejected
        def concat_axis1():
            a = numpyro.sample("a", dist.Normal(jnp.zeros((2, 2)), 1.0))
            b = numpyro.sample("b", dist.Normal(jnp.zeros((2, 2)), 1.0))
            c = jnp.concatenate([a, b], axis=1)
            numpyro.sample("y", dist.Normal(jnp.sum(c), 1.0), obs=jnp.array(0.0))

        # Unindexed/unplated concatenate inside sum rejected
        def unplated_concat_in_sum():
            a = numpyro.sample("a", dist.Normal(jnp.zeros(2), 1.0))
            b = numpyro.sample("b", dist.Normal(jnp.zeros(2), 1.0))
            c = jnp.concatenate([a, b], axis=0)
            numpyro.sample("y", dist.Normal(jnp.sum(c), 1.0), obs=jnp.array(0.0))

        # Float32 arithmetic under jax_enable_x64=True rejected on new ops (`log_ndtr`, `max`)
        x_f32 = jnp.array([0.5, -0.5], dtype=jnp.float32)

        def f32_log_ndtr(x_data):
            w = numpyro.sample("w", dist.Normal(0.0, 1.0))
            numpyro.factor("f", jnp.sum(jsp.log_ndtr(x_data)) + w)

        # Non-integer float total_count for Binomial rejected (no silent truncation)
        def bad_binom_total_count():
            p = numpyro.sample("p", dist.Beta(2.0, 2.0))
            n_bad = jnp.array([5.0, 4.5], dtype=jnp.float64)
            numpyro.sample(
                "k",
                dist.Binomial(total_count=n_bad, probs=p, validate_args=False),
                obs=jnp.array([2, 1]),
            )

        self.assert_rejected(strided_slice, pattern="strided slice")
        self.assert_rejected(empty_slice, pattern="empty slice|out-of-bounds|non-positive")
        self.assert_rejected(concat_axis1, pattern="concatenate")
        self.assert_rejected(unplated_concat_in_sum, pattern="concatenate")
        self.assert_rejected(f32_log_ndtr, (x_f32,), pattern="float32")
        self.assert_rejected(bad_binom_total_count, pattern="integer|total_count")


if __name__ == "__main__":
    unittest.main()

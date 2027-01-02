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

    # --------------------------------------- Astra R1 regressions (6 P1 + 3 P2)

    def test_r1_p1_1_finiteness_domain_guard_not_erased(self) -> None:
        # P1 #1: `where((z == z) & (z != inf) & (z != -inf), x, -inf)` and `where(isfinite(z), x, -inf)`
        # with `z = log(x)` restrict the domain to `x > 0` and MUST NOT be silently erased into `potential(x) += x`!
        def domain_restricted_explicit():
            x = numpyro.sample("x", dist.Normal(0.0, 1.0))
            z = jnp.log(x)
            cond = (z == z) & (z != jnp.inf) & (z != -jnp.inf)
            numpyro.factor("f", jnp.where(cond, x, -jnp.inf))

        def domain_restricted_isfinite():
            x = numpyro.sample("x", dist.Normal(0.0, 1.0))
            z = jnp.log(x)
            numpyro.factor("f", jnp.where(jnp.isfinite(z), x, -jnp.inf))

        self.assert_rejected(domain_restricted_explicit, pattern="non-finite|inf")
        self.assert_rejected(domain_restricted_isfinite, pattern="is_finite|non-finite|inf")

    def test_r1_p1_2_interleaved_nested_slices_parity(self) -> None:
        # P1 #2: `X[1:, :][:, 1:][1:, :][0, 0]` must emit exact `X[2, 1]` (not `X[1, 1]`)!
        def interleaved_slices():
            X = numpyro.sample("X", dist.Normal(jnp.zeros((4, 4)), 1.0))
            val = X[1:, :][:, 1:][1:, :][0, 0]
            numpyro.sample("y", dist.Normal(val, 0.5), obs=jnp.array(0.3))

        X1 = np.arange(16, dtype=np.float64).reshape(4, 4) * 0.1
        X2 = -np.arange(1, 17, dtype=np.float64).reshape(4, 4) * 0.15
        _, src = self.assert_parity(interleaved_slices, (), {}, [{"X": X1}, {"X": X2}])
        self.assertIn("X[2, 1]", src)

    def test_r1_p1_3_unsqueezed_multi_axis_singleton_slice_parity(self) -> None:
        # P1 #3: `sum(X[1:2, 2:3])`, chained `sum(X[1:2, :][:, 2:3])`, and
        # `X[1:2, :][:, 2:3][0, 0]` must all evaluate exact `X[1, 2]` on a non-symmetric matrix!
        def singleton_slice_sum():
            X = numpyro.sample("X", dist.Normal(jnp.zeros((4, 4)), 1.0))
            numpyro.sample("y", dist.Normal(jnp.sum(X[1:2, 2:3]), 0.5), obs=jnp.array(0.7))

        def chained_singleton_slice_sum():
            X = numpyro.sample("X", dist.Normal(jnp.zeros((4, 4)), 1.0))
            numpyro.sample("y", dist.Normal(jnp.sum(X[1:2, :][:, 2:3]), 0.5), obs=jnp.array(0.7))

        def chained_singleton_slice_indexed():
            X = numpyro.sample("X", dist.Normal(jnp.zeros((4, 4)), 1.0))
            val = X[1:2, :][:, 2:3][0, 0]
            numpyro.sample("y", dist.Normal(val, 0.5), obs=jnp.array(0.7))

        # Distinct non-symmetric entries so X[1, 2] != X[2, 1] != sum(X[1, :]) != sum(X)
        X1 = np.array(
            [
                [0.11, 0.23, 0.37, 0.41],
                [-0.53, 0.67, 1.29, -0.83],
                [0.97, -1.13, 0.19, 0.59],
                [-0.29, 0.71, -0.47, 0.89],
            ],
            dtype=np.float64,
        )
        X2 = np.array(
            [
                [-0.73, 0.17, -0.91, 0.31],
                [0.43, -1.21, -0.61, 1.07],
                [0.29, 0.83, -0.37, -0.59],
                [1.19, -0.13, 0.53, -0.79],
            ],
            dtype=np.float64,
        )
        for fn in (singleton_slice_sum, chained_singleton_slice_sum, chained_singleton_slice_indexed):
            _, src = self.assert_parity(fn, (), {}, [{"X": X1}, {"X": X2}])
            self.assertIn("X[1, 2]", src)

    def test_r1_p1_4_equal_sized_independent_broadcast_axes_parity(self) -> None:
        # P1 #4: `sum(maximum(a[:, None] * x - b[None, :], 0))` has N^2 terms, NEVER N diagonal terms!
        def outer_factor_unplated():
            a = numpyro.sample("a", dist.Normal(jnp.zeros(3), 1.0))
            b = numpyro.sample("b", dist.Normal(jnp.zeros(3), 1.0))
            x = numpyro.sample("x", dist.Normal(0.0, 1.0))
            numpyro.factor("f", jnp.sum(jnp.maximum(a[:, None] * x - b[None, :], 0.0)))

        def outer_factor_same_plate():
            with numpyro.plate("N", 3):
                a = numpyro.sample("a", dist.Normal(0.0, 1.0))
                b = numpyro.sample("b", dist.Normal(0.0, 1.0))
            x = numpyro.sample("x", dist.Normal(0.0, 1.0))
            numpyro.factor("f", jnp.sum(jnp.maximum(a[:, None] * x - b[None, :], 0.0)))

        pts = [
            {"a": [0.5, -0.3, 1.2], "b": [-0.2, 0.7, 0.1], "x": 0.9},
            {"a": [-1.1, 0.4, 0.8], "b": [0.3, -0.9, 0.2], "x": -0.6},
        ]
        self.assert_parity(outer_factor_unplated, (), {}, pts)
        self.assert_parity(outer_factor_same_plate, (), {}, pts)

        # Unplated outer broadcast inside a distribution param must fail closed, never collapse to diagonal!
        def unplated_outer_in_dist():
            with numpyro.plate("N", 3):
                a = numpyro.sample("a", dist.Normal(0.0, 1.0))
                b = numpyro.sample("b", dist.Normal(0.0, 1.0))
            x = numpyro.sample("x", dist.Normal(0.0, 1.0))
            numpyro.sample(
                "y",
                dist.Normal(jnp.sum(jnp.maximum(a[:, None] * x - b[None, :], 0.0)), 1.0),
                obs=jnp.array(0.0),
            )

        self.assert_rejected(unplated_outer_in_dist, pattern="broadcast|axes")

    def test_r1_p1_5_unsymmetrized_and_asymmetric_cholesky_rejected(self) -> None:
        # P1 #5: Asymmetric constant matrix `[[4, 2], [0, 4]]` with `symmetrize_input=False`
        # (or default symmetrized `jnp.linalg.cholesky`) MUST be rejected, never silently symmetrized!
        asym = jnp.array([[4.0, 2.0], [0.0, 4.0]], dtype=jnp.float64)

        def unsym_lax_chol():
            L = jax.lax.linalg.cholesky(asym, symmetrize_input=False)
            numpyro.sample("u", dist.MultivariateNormal(jnp.zeros(2), scale_tril=L))

        def asym_jnp_chol():
            L = jnp.linalg.cholesky(asym)
            numpyro.sample("u", dist.MultivariateNormal(jnp.zeros(2), scale_tril=L))

        self.assert_rejected(unsym_lax_chol, pattern="symmetric")
        self.assert_rejected(asym_jnp_chol, pattern="symmetric")

    def test_r1_p1_6_symbolic_affine_pareto_scale_positivity_required(self) -> None:
        # P1 #6: Symbolic negative/unproven `scale` in `TransformedDistribution(Exponential,
        # [ExpTransform, AffineTransform(0, scale)])` must be rejected!
        def neg_symbolic_scale():
            x = numpyro.sample("x", dist.LogNormal(0.0, 1.0))
            numpyro.sample(
                "z",
                dist.TransformedDistribution(
                    dist.Exponential(1.5),
                    [
                        dist.transforms.ExpTransform(),
                        dist.transforms.AffineTransform(0.0, -x),
                    ],
                ),
            )

        def real_symbolic_scale():
            x = numpyro.sample("x", dist.Normal(0.0, 1.0))
            numpyro.sample(
                "z",
                dist.TransformedDistribution(
                    dist.Exponential(1.5),
                    [
                        dist.transforms.ExpTransform(),
                        dist.transforms.AffineTransform(0.0, x),
                    ],
                ),
            )

        self.assert_rejected(neg_symbolic_scale, pattern="positive")
        self.assert_rejected(real_symbolic_scale, pattern="positive")

    def test_r1_p2_7_binomial_total_count_above_2_53_rejected(self) -> None:
        # P2 #7: Float `total_count > 2^53` (e.g. 1e20) AND exact `int64(2^53 + 1)`
        # must be rejected cleanly without float64 rounding or int64 wrap!
        def huge_binom_const():
            p = numpyro.sample("p", dist.Beta(2.0, 2.0))
            n_huge = jnp.array([1e20, 4.0], dtype=jnp.float64)
            numpyro.sample(
                "k",
                dist.Binomial(total_count=n_huge, probs=p, validate_args=False),
                obs=jnp.array([2, 1]),
            )

        def huge_binom_int64_const():
            p = numpyro.sample("p", dist.Beta(2.0, 2.0))
            n_huge = jnp.array([(1 << 53) + 1], dtype=jnp.int64)
            numpyro.sample(
                "k",
                dist.Binomial(total_count=n_huge, probs=p, validate_args=False),
                obs=jnp.array([2]),
            )

        def huge_binom_arg(n_huge):
            p = numpyro.sample("p", dist.Beta(2.0, 2.0))
            numpyro.sample(
                "k",
                dist.Binomial(total_count=n_huge, probs=p, validate_args=False),
                obs=jnp.array([2, 1]),
            )

        def huge_binom_arg_1(n_huge):
            p = numpyro.sample("p", dist.Beta(2.0, 2.0))
            numpyro.sample(
                "k",
                dist.Binomial(total_count=n_huge, probs=p, validate_args=False),
                obs=jnp.array([2]),
            )

        self.assert_rejected(huge_binom_const, pattern="2\\^53|integer|total_count")
        self.assert_rejected(huge_binom_int64_const, pattern="2\\^53|integer|total_count")
        self.assert_rejected(
            huge_binom_arg,
            (jnp.array([1e20, 4.0], dtype=jnp.float64),),
            pattern="2\\^53|integer|total_count",
        )
        self.assert_rejected(
            huge_binom_arg_1,
            (np.array([(1 << 53) + 1], dtype=np.int64),),
            pattern="2\\^53|integer|total_count",
        )

    def test_r1_p2_8_stack_dim_inference_across_all_operands_parity(self) -> None:
        # P2 #8: `sum(stack([ones(3), x]))` must retain `x`'s dim and evaluate `3 + sum(x)`!
        def stack_in_factor():
            x = numpyro.sample("x", dist.Normal(jnp.zeros(3), 1.0))
            numpyro.factor("f", jnp.sum(jnp.stack([jnp.ones(3), x])))

        def stack_in_dist():
            x = numpyro.sample("x", dist.Normal(jnp.zeros(3), 1.0))
            numpyro.sample("y", dist.Normal(jnp.sum(jnp.stack([jnp.ones(3), x])), 1.0), obs=jnp.array(1.5))

        pts = [{"x": [0.2, -0.5, 1.1]}, {"x": [-1.3, 0.7, 0.4]}]
        self.assert_parity(stack_in_factor, (), {}, pts)
        self.assert_parity(stack_in_dist, (), {}, pts)

    def test_r1_p2_9_cse_key_contains_no_raw_slice_objects(self) -> None:
        # P2 #9: CSE keys must normalize `slice` to tagged tuples so Python 3.10–3.11 never fails hashing!
        from numenomics.import_numpyro import _SymExpr, _cse_key

        expr = _SymExpr(
            "add",
            (
                _SymExpr("index", (_SymExpr("ref", name="X"), slice(None), 0)),
                _SymExpr("index", (_SymExpr("ref", name="X"), slice(1, 3, None), 1)),
            ),
        )
        key = _cse_key(expr)
        # Verify hashable and recursively free of raw `slice` instances
        self.assertIsInstance(hash(key), int)

        def _assert_no_raw_slice(obj: Any) -> None:
            self.assertNotIsInstance(obj, slice)
            if isinstance(obj, tuple):
                for item in obj:
                    _assert_no_raw_slice(item)

        _assert_no_raw_slice(key)

    def test_scan_single_multi_carry_reverse_xs_none_and_hmm_parity(self) -> None:
        # 1. Single-carry AR(1) scan with closure-captured params + stacked ys
        xs = jnp.array([0.5, -1.2, 0.8, 0.3], dtype=jnp.float64)

        def ar1_scan(xs_in):
            z0 = numpyro.sample("z0", dist.Normal(0.0, 1.0))
            phi = numpyro.sample("phi", dist.Normal(0.0, 1.0))

            def step(c, x):
                nxt = phi * c + x
                return nxt, nxt * 0.5

            zf, ys = jax.lax.scan(step, z0, xs_in)
            numpyro.factor("ll", -0.5 * (zf**2 + jnp.sum(ys**2)))

        self.assert_parity(
            ar1_scan,
            (xs,),
            {},
            [{"z0": 0.4, "phi": 0.7}, {"z0": -0.9, "phi": -0.35}],
        )

        # 2. Multi-element carry (scalar + 1D vector) + reverse=True + xs=None
        def multi_carry_rev(xs_in):
            s0 = numpyro.sample("s0", dist.Normal(0.0, 1.0))
            v0 = numpyro.sample("v0", dist.Normal(jnp.zeros(2), 1.0))

            def step(carry, x):
                s, v = carry
                ns = 0.6 * s + x
                nv = 0.8 * v + ns * jnp.array([1.0, -0.5])
                return (ns, nv), ns + jnp.sum(nv)

            (sf, vf), ys = jax.lax.scan(step, (s0, v0), xs_in, reverse=True)
            s_none, _ = jax.lax.scan(lambda c, _: (c * 0.7 + 0.25, None), sf, None, length=3)
            numpyro.factor("ll", -0.25 * (s_none**2 + jnp.sum(vf**2) + jnp.sum(ys**2)))

        self.assert_parity(
            multi_carry_rev,
            (xs,),
            {},
            [
                {"s0": 0.3, "v0": [0.5, -0.4]},
                {"s0": -1.1, "v0": [-0.2, 0.9]},
            ],
        )

        # 3. Semi-supervised HMM forward scan (Dirichlet + Categorical + lax.scan + logsumexp(axis=0))
        K, V = 3, 4
        sup_cats = jnp.array([0, 1, 2, 1, 0], dtype=jnp.int64)
        sup_words = jnp.array([1, 2, 0, 3, 1], dtype=jnp.int64)
        unsup_words = jnp.array([2, 0, 3, 1, 2, 0], dtype=jnp.int64)
        log_pi0 = -math.log(float(K))

        def hmm_model():
            T = numpyro.sample("T", dist.Dirichlet(jnp.ones((K, K))))
            E = numpyro.sample("E", dist.Dirichlet(jnp.full((K, V), 0.5)))
            with numpyro.plate("sup_t", len(sup_cats) - 1):
                numpyro.sample("sup_trans", dist.Categorical(probs=T[sup_cats[:-1]]), obs=sup_cats[1:])
            with numpyro.plate("sup_e", len(sup_cats)):
                numpyro.sample("sup_emit", dist.Categorical(probs=E[sup_cats]), obs=sup_words)
            logT = jnp.log(T)
            logE = jnp.log(E)
            init_alpha = log_pi0 + logE[:, unsup_words[0]]

            def _fwd(prev_alpha, w_t):
                nxt = logE[:, w_t] + jax.scipy.special.logsumexp(prev_alpha[:, None] + logT, axis=0)
                return nxt, None

            final_alpha, _ = jax.lax.scan(_fwd, init_alpha, unsup_words[1:])
            numpyro.factor("unsup_forward", jax.scipy.special.logsumexp(final_alpha))

        mb_hmm = from_numpyro(hmm_model)
        aud = mb_hmm.audit(mb_hmm.extracted_data)
        self.assertTrue(aud["passed"] and aud["grad_passed"], aud)
        self.assert_parity(
            hmm_model,
            (),
            {},
            [
                {
                    "T": [[0.6, 0.25, 0.15], [0.2, 0.5, 0.3], [0.1, 0.3, 0.6]],
                    "E": [
                        [0.4, 0.3, 0.2, 0.1],
                        [0.15, 0.35, 0.25, 0.25],
                        [0.2, 0.1, 0.5, 0.2],
                    ],
                }
            ],
        )

    def test_maximum_minimum_clip_tie_gradient_and_nan_parity(self) -> None:
        """R2 P1 #2: JAX `maximum`/`minimum`/`clip` route exact ties `(0.5, 0.5)` and propagate NaN."""
        import os
        import subprocess
        import tempfile
        from pathlib import Path
        from numenomics import ppl_log_density

        def max_min_clip_model():
            a = numpyro.sample("a", dist.Normal(0.0, 2.0))
            b = numpyro.sample("b", dist.Normal(0.0, 2.0))
            c = numpyro.sample("c", dist.Normal(0.0, 2.0))
            numpyro.factor("max_zero", jnp.maximum(a, 0.0))
            numpyro.factor("max_ab", jnp.maximum(a, b))
            numpyro.factor("min_ab", 0.25 * jnp.minimum(a, b))
            numpyro.factor("clip_c", jnp.clip(c, -0.5, 0.5))

        mb = from_numpyro(max_min_clip_model)
        self.assertTrue(mb.check()["ok"])
        aud = mb.audit(mb.extracted_data)
        self.assertTrue(aud["passed"] and aud["grad_passed"], aud)

        # Verify exact logp AND JAX grad at ties (`a == 0.0`, `a == b`, `c == ±0.5`) and strict points!
        probes = [
            {"a": 0.0, "b": 0.0, "c": 0.5},
            {"a": 0.7, "b": 0.7, "c": -0.5},
            {"a": 0.0, "b": -0.4, "c": 0.1},
            {"a": -0.3, "b": 0.9, "c": 1.2},
        ]
        self.assert_parity(max_min_clip_model, (), {}, probes)

        repo_root = Path(__file__).resolve().parents[3]
        candidates = [
            Path(os.environ["NUM_BENCH_BIN"]) if "NUM_BENCH_BIN" in os.environ else None,
            repo_root / "target" / "release" / "num_bench",
            repo_root / "target" / "debug" / "num_bench",
        ]
        bench = next((p for p in candidates if p is not None and p.is_file()), None)
        if bench is not None:
            def _jax_lp(vec):
                lp, _ = numpyro.infer.util.log_density(
                    max_min_clip_model, (), {}, {"a": vec[0], "b": vec[1], "c": vec[2]}
                )
                return lp

            jax_val_grad = jax.value_and_grad(_jax_lp)
            q_list = [[p["a"], p["b"], p["c"]] for p in probes]
            data_flat = {}
            for k, v in mb.extracted_data.items():
                if k == "dims" and isinstance(v, dict):
                    data_flat.update({dk: int(dv) for dk, dv in v.items()})
                else:
                    data_flat[k] = v
            with tempfile.TemporaryDirectory() as td:
                nf, df, qf = Path(td) / "m.num", Path(td) / "d.json", Path(td) / "q.json"
                nf.write_text(mb.export_num(), encoding="utf-8")
                df.write_text(json.dumps(data_flat), encoding="utf-8")
                qf.write_text(json.dumps(q_list), encoding="utf-8")
                proc = subprocess.run(
                    [
                        str(bench),
                        "--num-model",
                        str(nf),
                        "--data",
                        str(df),
                        "--regime",
                        "blackbox",
                        "--probe-parity",
                        str(qf),
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                rep = json.loads(proc.stdout)
            for q_pt, pr in zip(q_list, rep["probes"]):
                self.assertEqual(pr["status"], "finite", pr)
                lp_ref, g_ref = jax_val_grad(jnp.asarray(q_pt, dtype=jnp.float64))
                self.assertAlmostEqual(float(pr["logp"]) - float(pr["log_jac"]), float(lp_ref), places=11)
                self.assertTrue(
                    np.allclose(np.asarray(pr["grad"], dtype=float), np.asarray(g_ref, dtype=float), rtol=1e-11, atol=1e-11),
                    (q_pt, pr["grad"], g_ref),
                )

        # NaN in EITHER operand of `jnp.maximum` / `jnp.minimum` must propagate NaN (OutsideSupport).
        for label, build_fn in [
            ("max_lhs_nan", lambda a, b: jnp.maximum(jnp.log(a), b)),
            ("max_rhs_nan", lambda a, b: jnp.maximum(b, jnp.log(a))),
            ("min_lhs_nan", lambda a, b: jnp.minimum(jnp.log(a), b)),
            ("min_rhs_nan", lambda a, b: jnp.minimum(b, jnp.log(a))),
        ]:
            with self.subTest(label=label):
                def _nan_model(fn=build_fn):
                    a = numpyro.sample("a", dist.Normal(0.0, 2.0))
                    b = numpyro.sample("b", dist.Normal(0.0, 2.0))
                    numpyro.factor("f", fn(a, b))

                mb_nan = from_numpyro(_nan_model)
                self.assertTrue(mb_nan.check()["ok"])
                doc = json.loads(
                    ppl_log_density(
                        mb_nan.export_num(),
                        json.dumps(mb_nan.extracted_data),
                        json.dumps({"a": -1.0, "b": 2.0}),
                    )
                )
                self.assertNotEqual(doc["status"], "finite", (label, doc))

        # R3 P2 #1: bit-exact subnormal ties (`5e-324` and odd subnormal `1.5e-323`) must not
        # underflow or round (`max(x, y)/x == 1.0`, `min(x, y)/x == 1.0`) and keep `(0.5, 0.5)` grad.
        for sub_val in (float(np.nextafter(0.0, 1.0)), float(3.0 * np.nextafter(0.0, 1.0))):
            with self.subTest(subnormal=sub_val):
                def _sub_ratio_model():
                    a = numpyro.sample("a", dist.Normal(0.0, 1.0))
                    b = numpyro.sample("b", dist.Normal(0.0, 1.0))
                    numpyro.factor("r_max", jnp.maximum(a, b) / a)
                    numpyro.factor("r_min", jnp.minimum(a, b) / a)

                mb_sub = from_numpyro(_sub_ratio_model)
                self.assertTrue(mb_sub.check()["ok"])
                # Compare against exact IEEE-754 float64 value (`max(s, s)/s == 1.0`, `min(s, s)/s == 1.0`,
                # since XLA CPU flushes subnormal division to NaN).
                lp_exact = -math.log(2.0 * math.pi) - sub_val * sub_val + 2.0
                doc_sub = json.loads(
                    ppl_log_density(
                        mb_sub.export_num(),
                        json.dumps(mb_sub.extracted_data),
                        json.dumps({"a": sub_val, "b": sub_val}),
                    )
                )
                self.assertEqual(doc_sub["status"], "finite", doc_sub)
                self.assertAlmostEqual(float(doc_sub["log_density"]), lp_exact, places=12)

                if bench is not None:
                    def _sub_grad_model():
                        a = numpyro.sample("a", dist.Normal(0.0, 1.0))
                        b = numpyro.sample("b", dist.Normal(0.0, 1.0))
                        numpyro.factor("f_max", jnp.maximum(a, b))
                        numpyro.factor("f_min", 0.25 * jnp.minimum(a, b))

                    mb_sg = from_numpyro(_sub_grad_model)
                    self.assertTrue(mb_sg.check()["ok"])
                    lp_sg_ref, g_sg_ref = jax.value_and_grad(
                        lambda v: numpyro.infer.util.log_density(
                            _sub_grad_model, (), {}, {"a": v[0], "b": v[1]}
                        )[0]
                    )(jnp.asarray([sub_val, sub_val], dtype=jnp.float64))
                    with tempfile.TemporaryDirectory() as td:
                        nf, df, qf = Path(td) / "m.num", Path(td) / "d.json", Path(td) / "q.json"
                        nf.write_text(mb_sg.export_num(), encoding="utf-8")
                        df.write_text(json.dumps({}), encoding="utf-8")
                        qf.write_text(json.dumps([[sub_val, sub_val]]), encoding="utf-8")
                        proc = subprocess.run(
                            [
                                str(bench),
                                "--num-model",
                                str(nf),
                                "--data",
                                str(df),
                                "--regime",
                                "blackbox",
                                "--probe-parity",
                                str(qf),
                            ],
                            capture_output=True,
                            text=True,
                            check=True,
                        )
                        pr = json.loads(proc.stdout)["probes"][0]
                    self.assertEqual(pr["status"], "finite", pr)
                    self.assertAlmostEqual(float(pr["logp"]) - float(pr["log_jac"]), float(lp_sg_ref), places=12)
                    self.assertTrue(
                        np.allclose(
                            np.asarray(pr["grad"], dtype=float),
                            np.asarray(g_sg_ref, dtype=float),
                            rtol=1e-12,
                            atol=1e-12,
                        ),
                        (pr["grad"], g_sg_ref),
                    )

        # R4 P2: CSE-hoisted shared midpoint of `maximum(a, b)` & `minimum(a, b)` must never
        # overflow on finite opposite-sign extremes (`a = 1e308, b = -1e308`).
        def _extreme_opp_model():
            a = numpyro.sample("a", dist.Normal(0.0, 1e308))
            b = numpyro.sample("b", dist.Normal(0.0, 1e308))
            numpyro.factor("combo", jnp.maximum(a, b) + 0.25 * jnp.minimum(a, b))

        mb_ext = from_numpyro(_extreme_opp_model)
        self.assertTrue(mb_ext.check()["ok"])
        doc_ext = json.loads(
            ppl_log_density(
                mb_ext.export_num(),
                json.dumps(mb_ext.extracted_data),
                json.dumps({"a": 1e308, "b": -1e308}),
            )
        )
        self.assertEqual(doc_ext["status"], "finite", doc_ext)
        self.assertTrue(
            np.isclose(float(doc_ext["log_density"]), 7.5e307, rtol=1e-12, atol=0.0),
            doc_ext,
        )
        if bench is not None:
            with tempfile.TemporaryDirectory() as td:
                nf, df, qf = Path(td) / "m.num", Path(td) / "d.json", Path(td) / "q.json"
                nf.write_text(mb_ext.export_num(), encoding="utf-8")
                df.write_text(json.dumps({}), encoding="utf-8")
                qf.write_text(json.dumps([[1e308, -1e308]]), encoding="utf-8")
                proc = subprocess.run(
                    [
                        str(bench),
                        "--num-model",
                        str(nf),
                        "--data",
                        str(df),
                        "--regime",
                        "blackbox",
                        "--probe-parity",
                        str(qf),
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                pr_ext = json.loads(proc.stdout)["probes"][0]
            self.assertEqual(pr_ext["status"], "finite", pr_ext)
            self.assertTrue(
                np.isclose(float(pr_ext["logp"]) - float(pr_ext["log_jac"]), 7.5e307, rtol=1e-12, atol=0.0),
                pr_ext,
            )
            self.assertTrue(
                np.allclose(np.asarray(pr_ext["grad"], dtype=float), [1.0, 0.25], rtol=1e-12, atol=1e-12),
                pr_ext,
            )


if __name__ == "__main__":
    unittest.main()

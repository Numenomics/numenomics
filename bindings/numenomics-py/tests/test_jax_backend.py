"""Live tests for the black-box JAX NUTS adapter (`sample_jax`)."""

from __future__ import annotations

import unittest

import numpy as np

import numenomics
from numenomics import NumFit, sample_jax

try:
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    HAS_JAX = True
except ImportError:
    HAS_JAX = False

HAS_NATIVE_CALLBACK = hasattr(numenomics, "run_callback_nuts")


@unittest.skipUnless(HAS_JAX and HAS_NATIVE_CALLBACK, "jax and native run_callback_nuts required")
class TestSampleJax(unittest.TestCase):
    def test_vector_correlated_gaussian_recovery(self) -> None:
        target_mean = jnp.array([2.5, -1.0, 0.75])
        target_sd = jnp.array([0.8, 1.2, 0.5])

        def log_prob(theta):
            z = (theta - target_mean) / target_sd
            return -0.5 * jnp.sum(z**2)

        fit = sample_jax(
            log_prob,
            3,
            chains=4,
            warmup=300,
            draws=400,
            seed=123,
            param_names=["a", "b", "c"],
            model_name="diag_gaussian_jax",
        )
        self.assertIsInstance(fit, NumFit)
        self.assertEqual(fit.schema_version, "numfit/v1")
        self.assertEqual(fit.model_name, "diag_gaussian_jax")
        self.assertEqual(fit.param_names, ["a", "b", "c"])
        self.assertEqual(fit.chains, 4)
        self.assertEqual(fit.draws_per_chain, 400)
        self.assertEqual(len(fit.draws), 1600)
        self.assertEqual(fit.divergences, 0)

        draws_arr = np.asarray(fit.draws)
        np.testing.assert_allclose(draws_arr.mean(axis=0), [2.5, -1.0, 0.75], atol=0.12)
        np.testing.assert_allclose(draws_arr.std(axis=0, ddof=1), [0.8, 1.2, 0.5], atol=0.12)
        for s in fit.summaries:
            self.assertIsNotNone(s["rhat"])
            self.assertLess(s["rhat"], 1.05)

    def test_pytree_mapping_params_and_non_jit(self) -> None:
        def log_prob(params):
            mu = params["mu"]
            beta = params["beta"]
            return -0.5 * ((mu - 1.0) / 0.5) ** 2 - 0.5 * jnp.sum((beta - jnp.array([-0.5, 2.0])) ** 2)

        fit = sample_jax(
            log_prob,
            {"mu": 0.0, "beta": jnp.zeros(2)},
            chains=2,
            warmup=200,
            draws=250,
            seed=7,
            jit=False,
        )
        self.assertEqual(fit.param_names, ["beta[0]", "beta[1]", "mu"])
        draws_arr = np.asarray(fit.draws)
        np.testing.assert_allclose(draws_arr.mean(axis=0), [-0.5, 2.0, 1.0], atol=0.18)

    def test_domain_rejection_returns_finite_posterior(self) -> None:
        # Half-normal density via explicit -inf domain barrier in log_prob_fn
        def log_prob(theta):
            x = theta[0]
            return jnp.where(x > 0.0, -0.5 * x**2, -jnp.inf)

        fit = sample_jax(log_prob, np.array([1.0]), chains=2, warmup=150, draws=200, seed=99)
        vals = np.asarray(fit.draws)[:, 0]
        self.assertTrue(np.all(vals > 0.0))
        # Exact mean of HalfNormal(1) is sqrt(2/pi) ~= 0.7979
        self.assertAlmostEqual(float(vals.mean()), float(np.sqrt(2.0 / np.pi)), delta=0.15)

    def test_init_params_far_from_origin_with_narrow_support(self) -> None:
        # Regression (Bug 7): `init_dim_or_params` must actually initialize chains near
        # the supplied position so densities supported only near 100.0 initialize & sample!
        def log_prob_vec(theta):
            x = theta[0]
            return jnp.where(
                jnp.abs(x - 100.0) < 2.0,
                -0.5 * ((x - 100.0) / 0.1) ** 2,
                -jnp.inf,
            )

        fit_vec = sample_jax(
            log_prob_vec,
            np.array([100.0]),
            chains=4,
            warmup=250,
            draws=300,
            seed=42,
        )
        vals = np.asarray(fit_vec.draws)[:, 0]
        self.assertTrue(np.all(np.abs(vals - 100.0) < 2.0))
        self.assertAlmostEqual(float(vals.mean()), 100.0, delta=0.04)
        self.assertAlmostEqual(float(vals.std(ddof=1)), 0.1, delta=0.04)
        self.assertEqual(fit_vec.divergences, 0)
        self.assertLess(fit_vec.summaries[0]["rhat"], 1.05)

        def log_prob_dict(params):
            x = params["x"]
            return jnp.where(
                jnp.abs(x - 100.0) < 2.0,
                -0.5 * ((x - 100.0) / 0.1) ** 2,
                -jnp.inf,
            )

        fit_dict = sample_jax(
            log_prob_dict,
            {"x": 100.0},
            chains=2,
            warmup=200,
            draws=250,
            seed=7,
        )
        vals_d = np.asarray(fit_dict.draws)[:, 0]
        self.assertAlmostEqual(float(vals_d.mean()), 100.0, delta=0.05)
        self.assertAlmostEqual(float(vals_d.std(ddof=1)), 0.1, delta=0.04)

    def test_validation_errors(self) -> None:
        with self.assertRaises(TypeError):
            sample_jax("not_callable", 2)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            sample_jax(lambda x: -0.5 * jnp.sum(x**2), 0)
        with self.assertRaises(ValueError):
            sample_jax(lambda x: -0.5 * jnp.sum(x**2), 2, param_names=["only_one"])
        with self.assertRaises(ValueError):
            sample_jax(lambda x: x, 2)  # non-scalar log_prob output


if __name__ == "__main__":
    unittest.main()

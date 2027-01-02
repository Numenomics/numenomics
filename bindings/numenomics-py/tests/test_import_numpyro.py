"""Live parity and strict soundness tests for `from_numpyro()`."""

from __future__ import annotations

import json
import math
import unittest
from typing import Any, Callable

import numpy as np

import numenomics
from numenomics import UnsupportedNumPyroModelError, from_numpyro, lower_numpyro

try:
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist
    from numpyro import handlers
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
class TestNumPyroLiveParity(unittest.TestCase):
    """Verify exact constrained log-density parity (to 1e-10 in x64) across 25+ models."""

    def assert_parity(
        self,
        model_fn: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        points: list[dict[str, Any]],
        *,
        atol: float = 1e-10,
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

    def test_01_normal_normal_conjugate(self) -> None:
        y = jnp.array([1.2, 0.8, 1.5, 2.1, 0.4])

        def model(y):
            mu = numpyro.sample("mu", dist.Normal(0.0, 5.0))
            with numpyro.plate("N", len(y)):
                numpyro.sample("obs", dist.Normal(mu, 1.5), obs=y)

        self.assert_parity(model, (y,), {}, [{"mu": 0.5}, {"mu": -1.3}, {"mu": 2.7}])

    def test_02_linear_regression_halfnormal(self) -> None:
        x = jnp.array([-1.5, -0.5, 0.2, 1.1, 2.0])
        y = jnp.array([-2.1, -0.4, 0.9, 2.5, 4.1])

        def model(x, y):
            a = numpyro.sample("a", dist.Normal(0.0, 3.0))
            b = numpyro.sample("b", dist.Normal(0.0, 2.0))
            sigma = numpyro.sample("sigma", dist.HalfNormal(2.0))
            with numpyro.plate("Obs", len(x)):
                numpyro.sample("y", dist.Normal(a + b * x, sigma), obs=y)

        self.assert_parity(
            model,
            (x, y),
            {},
            [
                {"a": 0.2, "b": 1.8, "sigma": 0.7},
                {"a": -0.5, "b": 0.3, "sigma": 2.1},
            ],
        )

    def test_03_student_t_robust_regression(self) -> None:
        x = jnp.array([0.0, 1.0, 2.0, 3.0])
        y = jnp.array([0.5, 1.2, 5.0, 3.1])

        def model(x, y):
            b = numpyro.sample("b", dist.StudentT(4.0, 0.0, 2.0))
            sigma = numpyro.sample("sigma", dist.Exponential(1.5))
            with numpyro.plate("Obs", len(x)):
                numpyro.sample("y", dist.StudentT(3.0, b * x, sigma), obs=y)

        self.assert_parity(
            model,
            (x, y),
            {},
            [{"b": 1.1, "sigma": 0.9}, {"b": -0.4, "sigma": 2.3}],
        )

    def test_04_gamma_and_inverse_gamma(self) -> None:
        y = jnp.array([0.4, 1.2, 2.5, 0.8])

        def model(y):
            alpha = numpyro.sample("alpha", dist.Gamma(2.5, 1.2))
            beta = numpyro.sample("beta", dist.InverseGamma(3.0, 2.0))
            with numpyro.plate("N", len(y)):
                numpyro.sample("y", dist.Gamma(alpha, beta), obs=y)

        self.assert_parity(
            model,
            (y,),
            {},
            [{"alpha": 1.7, "beta": 0.8}, {"alpha": 3.2, "beta": 2.4}],
        )

    def test_05_beta_binomial_probs(self) -> None:
        k = jnp.array([2, 5, 7, 1])

        def model(k):
            p = numpyro.sample("p", dist.Beta(2.0, 3.0))
            with numpyro.plate("N", len(k)):
                numpyro.sample("k", dist.Binomial(total_count=10, probs=p), obs=k)

        self.assert_parity(model, (k,), {}, [{"p": 0.35}, {"p": 0.72}])

    def test_06_binomial_logits_glm(self) -> None:
        x = jnp.array([-1.0, 0.0, 0.5, 1.5])
        n_trials = jnp.array([5, 8, 6, 10])
        k = jnp.array([1, 4, 4, 8])

        def model(x, n_trials, k):
            a = numpyro.sample("a", dist.Normal(0.0, 2.0))
            b = numpyro.sample("b", dist.Normal(0.0, 1.5))
            with numpyro.plate("N", len(x)):
                numpyro.sample("k", dist.BinomialLogits(a + b * x, total_count=n_trials), obs=k)

        self.assert_parity(
            model,
            (x, n_trials, k),
            {},
            [{"a": 0.1, "b": 0.9}, {"a": -0.7, "b": -0.2}],
        )

    def test_07_uniform_prior(self) -> None:
        y = jnp.array([0.2, 0.8, 1.1])

        def model(y):
            theta = numpyro.sample("theta", dist.Uniform(-2.0, 4.0))
            with numpyro.plate("N", len(y)):
                numpyro.sample("y", dist.Normal(theta, 1.0), obs=y)

        self.assert_parity(model, (y,), {}, [{"theta": 0.5}, {"theta": -1.5}])

    def test_08_cauchy_and_half_cauchy(self) -> None:
        y = jnp.array([0.1, -0.3, 1.4])

        def model(y):
            loc = numpyro.sample("loc", dist.Cauchy(0.0, 2.0))
            scale = numpyro.sample("scale", dist.HalfCauchy(1.5))
            with numpyro.plate("N", len(y)):
                numpyro.sample("y", dist.Cauchy(loc, scale), obs=y)

        self.assert_parity(
            model,
            (y,),
            {},
            [{"loc": 0.4, "scale": 1.2}, {"loc": -1.1, "scale": 0.5}],
        )

    def test_09_lognormal_prior_and_likelihood(self) -> None:
        y = jnp.array([0.5, 1.8, 3.2, 0.9])

        def model(y):
            mu = numpyro.sample("mu", dist.Normal(0.0, 1.0))
            sigma = numpyro.sample("sigma", dist.LogNormal(0.0, 0.5))
            with numpyro.plate("N", len(y)):
                numpyro.sample("y", dist.LogNormal(mu, sigma), obs=y)

        self.assert_parity(
            model,
            (y,),
            {},
            [{"mu": 0.3, "sigma": 0.8}, {"mu": -0.4, "sigma": 1.4}],
        )

    def test_10_laplace_and_weibull_arg_order(self) -> None:
        y = jnp.array([0.6, 1.5, 2.2, 0.9])

        def model(y):
            mu = numpyro.sample("mu", dist.Laplace(0.5, 1.2))
            conc = numpyro.sample("conc", dist.Gamma(2.0, 1.0))
            scale = numpyro.sample("scale", dist.Exponential(0.5))
            with numpyro.plate("N", len(y)):
                # NumPyro Weibull(scale, concentration) vs .num weibull(alpha=conc, sigma=scale)!
                numpyro.sample("y", dist.Weibull(scale + jnp.exp(mu) * 0.1, conc), obs=y)

        self.assert_parity(
            model,
            (y,),
            {},
            [{"mu": 0.2, "conc": 2.3, "scale": 1.4}, {"mu": -0.6, "conc": 0.9, "scale": 2.5}],
        )

    def test_11_bernoulli_probs_and_sigmoid_link_upgrade(self) -> None:
        x = jnp.array([-1.2, -0.3, 0.4, 1.5])
        y = jnp.array([0, 0, 1, 1])

        def model(x, y):
            p = numpyro.sample("p", dist.Beta(2.0, 2.0))
            b = numpyro.sample("b", dist.Normal(0.0, 2.0))
            with numpyro.plate("N", len(x)):
                numpyro.sample("y1", dist.Bernoulli(probs=p), obs=y)
                numpyro.sample("y2", dist.Bernoulli(probs=jax.nn.sigmoid(b * x)), obs=y)

        _, src = self.assert_parity(
            model,
            (x, y),
            {},
            [{"p": 0.6, "b": 1.3}, {"p": 0.25, "b": -0.8}],
        )
        self.assertIn("bernoulli(p)", src)
        self.assertIn("bernoulli_logit(b * x[i])", src)

    def test_12_bernoulli_logits_logistic_regression(self) -> None:
        x = jnp.array([-2.0, -0.5, 0.3, 1.2, 2.1])
        y = jnp.array([0, 0, 1, 1, 1])

        def model(x, y):
            a = numpyro.sample("a", dist.Normal(0.0, 2.5))
            b = numpyro.sample("b", dist.Normal(0.0, 2.5))
            with numpyro.plate("Obs", len(x)):
                numpyro.sample("y", dist.BernoulliLogits(a + b * x), obs=y)

        self.assert_parity(
            model,
            (x, y),
            {},
            [{"a": 0.2, "b": 1.1}, {"a": -0.9, "b": -0.4}],
        )

    def test_13_poisson_rate_and_log_link(self) -> None:
        x = jnp.array([-0.5, 0.0, 0.5, 1.0])
        y = jnp.array([1, 2, 4, 6])

        def model(x, y):
            lam = numpyro.sample("lam", dist.Exponential(1.0))
            b = numpyro.sample("b", dist.Normal(0.0, 1.0))
            with numpyro.plate("N", len(x)):
                numpyro.sample("y_plain", dist.Poisson(lam), obs=y)
                numpyro.sample("y_log", dist.Poisson(jnp.exp(b * x + 0.5)), obs=y)

        _, src = self.assert_parity(
            model,
            (x, y),
            {},
            [{"lam": 2.5, "b": 0.8}, {"lam": 0.7, "b": -0.3}],
        )
        self.assertIn("poisson(lam)", src)
        self.assertIn("poisson_log(", src)

    def test_14_neg_binomial_2_and_log_link(self) -> None:
        x = jnp.array([-0.5, 0.2, 0.8, 1.3])
        y = jnp.array([0, 2, 5, 7])

        def model(x, y):
            a = numpyro.sample("a", dist.Normal(0.5, 1.0))
            b = numpyro.sample("b", dist.Normal(0.0, 1.0))
            phi = numpyro.sample("phi", dist.Exponential(1.0))
            with numpyro.plate("N", len(x)):
                numpyro.sample("y", dist.NegativeBinomial2(jnp.exp(a + b * x), phi), obs=y)

        _, src = self.assert_parity(
            model,
            (x, y),
            {},
            [{"a": 0.4, "b": 0.7, "phi": 2.0}, {"a": -0.2, "b": 1.1, "phi": 0.6}],
        )
        self.assertIn("neg_binomial_2_log(", src)

    def test_15_neg_binomial_probs_and_logits(self) -> None:
        y = jnp.array([0, 3, 5, 2])

        def model(y):
            r = numpyro.sample("r", dist.Gamma(2.0, 1.0))
            p = numpyro.sample("p", dist.Beta(2.0, 2.0))
            eta = numpyro.sample("eta", dist.Normal(0.0, 1.0))
            with numpyro.plate("N", len(y)):
                numpyro.sample("y_probs", dist.NegativeBinomialProbs(r, p), obs=y)
                numpyro.sample("y_logits", dist.NegativeBinomialLogits(r, eta), obs=y)

        self.assert_parity(
            model,
            (y,),
            {},
            [{"r": 2.5, "p": 0.6, "eta": 0.3}, {"r": 1.2, "p": 0.3, "eta": -0.7}],
        )

    def test_16_categorical_probs_softmax_and_logits(self) -> None:
        y = jnp.array([0, 2, 1, 0, 2])

        def model(y):
            p = numpyro.sample("p", dist.Dirichlet(jnp.array([1.5, 2.0, 1.0])))
            logits = numpyro.sample("logits", dist.Normal(0.0, 1.0).expand([3]))
            with numpyro.plate("N", len(y)):
                numpyro.sample("y1", dist.Categorical(probs=p), obs=y)
                numpyro.sample("y2", dist.Categorical(probs=jax.nn.softmax(logits)), obs=y)
                numpyro.sample("y3", dist.CategoricalLogits(logits), obs=y)

        self.assert_parity(
            model,
            (y,),
            {},
            [
                {"p": [0.2, 0.5, 0.3], "logits": [0.4, -0.2, 0.7]},
                {"p": [0.6, 0.1, 0.3], "logits": [-1.0, 0.5, 0.1]},
            ],
        )

    def test_17_dirichlet_simplex(self) -> None:
        def model():
            alpha = numpyro.sample("alpha", dist.Gamma(2.0, 1.0))
            numpyro.sample("w", dist.Dirichlet(jnp.array([1.0, 2.0, 3.0]) * alpha))

        self.assert_parity(
            model,
            (),
            {},
            [{"alpha": 1.3, "w": [0.2, 0.3, 0.5]}, {"alpha": 0.7, "w": [0.5, 0.25, 0.25]}],
        )

    def test_18_mvnormal_cov_and_precision(self) -> None:
        cov = jnp.array([[1.5, 0.4], [0.4, 1.2]])
        prec = jnp.linalg.inv(cov)
        y = jnp.array([[0.3, -0.5], [1.1, 0.2], [-0.4, 0.9]])

        def model(cov, prec, y):
            mu = numpyro.sample("mu", dist.MultivariateNormal(jnp.zeros(2), covariance_matrix=cov))
            with numpyro.plate("N", len(y)):
                numpyro.sample("y", dist.MultivariateNormal(mu, precision_matrix=prec), obs=y)

        self.assert_parity(
            model,
            (cov, prec, y),
            {},
            [{"mu": [0.2, -0.3]}, {"mu": [-0.8, 0.6]}],
        )

    def test_19_lkj_cholesky_and_mvnormal_chol(self) -> None:
        def model():
            stds = numpyro.sample("stds", dist.HalfNormal(1.5).expand([2]))
            L_corr = numpyro.sample("L_corr", dist.LKJCholesky(2, concentration=2.0))
            L_cov = jnp.diag(stds) @ L_corr
            numpyro.sample("u", dist.MultivariateNormal(jnp.zeros(2), scale_tril=L_cov))

        L1 = np.array([[1.0, 0.0], [0.5, math.sqrt(0.75)]])
        L2 = np.array([[1.0, 0.0], [-0.3, math.sqrt(0.91)]])
        self.assert_parity(
            model,
            (),
            {},
            [
                {"stds": [1.2, 0.8], "L_corr": L1, "u": [0.4, -0.7]},
                {"stds": [0.5, 2.1], "L_corr": L2, "u": [-1.2, 0.9]},
            ],
        )

    def test_20_nested_plates_2d_grid(self) -> None:
        y = jnp.array([[0.1, 0.5, -0.2], [1.0, 0.8, 1.3]])

        def model(y):
            mu = numpyro.sample("mu", dist.Normal(0.0, 2.0))
            with numpyro.plate("Col", 3, dim=-1):
                col_eff = numpyro.sample("col_eff", dist.Normal(0.0, 1.0))
                with numpyro.plate("Row", 2, dim=-2):
                    numpyro.sample("y", dist.Normal(mu + col_eff, 0.8), obs=y)

        self.assert_parity(
            model,
            (y,),
            {},
            [{"mu": 0.3, "col_eff": [-0.2, 0.4, 0.1]}],
        )

    def test_21_hierarchical_varying_intercepts_and_deterministic(self) -> None:
        x = jnp.array([-1.0, -0.2, 0.5, 1.3, -0.7, 0.9])
        group = jnp.array([0, 0, 1, 1, 2, 2])
        y = jnp.array([0.2, 0.5, 1.4, 2.1, -0.8, 0.1])

        def model(x, group, y):
            mu = numpyro.sample("mu", dist.Normal(0.0, 5.0))
            tau = numpyro.sample("tau", dist.HalfNormal(2.0))
            beta = numpyro.sample("beta", dist.Normal(0.0, 2.0))
            sigma = numpyro.sample("sigma", dist.Exponential(1.0))
            with numpyro.plate("Group", 3):
                alpha = numpyro.sample("alpha", dist.Normal(mu, tau))
            eta = numpyro.deterministic("eta", alpha[group] + beta * x)
            numpyro.deterministic("mu_plus_beta", mu + beta)
            with numpyro.plate("Obs", len(x)):
                numpyro.sample("y", dist.Normal(eta, sigma), obs=y)

        builder, src = self.assert_parity(
            model,
            (x, group, y),
            {},
            [
                {"mu": 0.4, "tau": 0.9, "beta": 0.7, "sigma": 0.6, "alpha": [0.1, 1.2, -0.5]},
                {"mu": -0.3, "tau": 1.5, "beta": -0.2, "sigma": 1.3, "alpha": [-0.4, 0.2, 0.8]},
            ],
        )
        self.assertIn("eta = alpha[group] + beta * x", src)
        self.assertIn("emit mu_plus_beta = mu + beta", src)

        # Also verify end-to-end sampling and certified audit!
        if hasattr(numenomics, "ppl_audit") and hasattr(numenomics, "ppl_sample"):
            aud = builder.audit(builder.extracted_data)
            self.assertTrue(aud["passed"], aud)
            fit = builder.sample(builder.extracted_data, chains=2, warmup=30, draws=30, seed=42)
            self.assertEqual(len(fit.draws), 60)

    def test_22_varying_slopes_indexed_2d_and_lkj(self) -> None:
        x = jnp.array([-1.0, 0.5, 1.2, -0.4, 0.8, 1.5])
        group = jnp.array([0, 0, 1, 1, 2, 2])
        y = jnp.array([0.1, 0.9, 1.7, -0.2, 0.6, 1.4])

        def model(x, group, y):
            stds = numpyro.sample("stds", dist.Exponential(1.0).expand([2]))
            L_corr = numpyro.sample("L_corr", dist.LKJCholesky(2, concentration=2.0))
            L_cov = jnp.diag(stds) @ L_corr
            with numpyro.plate("Group", 3):
                u = numpyro.sample("u", dist.MultivariateNormal(jnp.zeros(2), scale_tril=L_cov))
            sigma = numpyro.sample("sigma", dist.HalfNormal(1.0))
            with numpyro.plate("Obs", len(x)):
                mu_i = u[group, 0] + u[group, 1] * x
                numpyro.sample("y", dist.Normal(mu_i, sigma), obs=y)

        L = np.array([[1.0, 0.0], [0.3, math.sqrt(0.91)]])
        u_pt = np.array([[0.1, 0.5], [-0.2, 0.8], [0.4, -0.3]])
        self.assert_parity(
            model,
            (x, group, y),
            {},
            [{"stds": [1.1, 0.7], "L_corr": L, "u": u_pt, "sigma": 0.5}],
        )

    def test_23_factor_scalar_and_plated(self) -> None:
        x = jnp.array([0.5, -0.3, 1.2])

        def model(x):
            theta = numpyro.sample("theta", dist.Normal(0.0, 2.0))
            numpyro.factor("quad_pen", -0.25 * theta**2)
            with numpyro.plate("N", len(x)):
                numpyro.factor("data_pot", -0.5 * (theta - x) ** 2)

        _, src = self.assert_parity(model, (x,), {}, [{"theta": 0.4}, {"theta": -1.2}])
        self.assertIn("potential(theta) +=", src)

    def test_24_truncated_distributions(self) -> None:
        def model():
            x_two = numpyro.sample("x_two", dist.TruncatedNormal(0.5, 1.5, low=-1.0, high=2.5))
            x_left = numpyro.sample("x_left", dist.TruncatedDistribution(dist.Normal(0.0, 2.0), low=0.2))
            x_right = numpyro.sample("x_right", dist.TruncatedDistribution(dist.Cauchy(0.0, 1.0), high=3.0))
            numpyro.sample("y", dist.Normal(x_two + x_left + x_right, 1.0), obs=jnp.array(1.5))

        self.assert_parity(
            model,
            (),
            {},
            [{"x_two": 0.3, "x_left": 1.1, "x_right": -0.4}],
        )

    def test_25_exact_transformed_distributions(self) -> None:
        def model():
            a = numpyro.sample(
                "a",
                dist.TransformedDistribution(
                    dist.Normal(0.5, 1.2), dist.transforms.ExpTransform()
                ),
            )
            b = numpyro.sample(
                "b",
                dist.TransformedDistribution(
                    dist.Normal(1.0, 2.0), dist.transforms.AffineTransform(3.0, 0.5)
                ),
            )
            c = numpyro.sample(
                "c",
                dist.TransformedDistribution(
                    dist.Gamma(2.5, 1.5), dist.transforms.PowerTransform(-1.0)
                ),
            )
            d = numpyro.sample(
                "d",
                dist.TransformedDistribution(
                    dist.HalfNormal(1.5), dist.transforms.AffineTransform(0.0, 2.0)
                ),
            )
            e = numpyro.sample(
                "e",
                dist.TransformedDistribution(
                    dist.Uniform(0.0, 1.0),
                    [
                        dist.transforms.AffineTransform(1.0, 2.0),
                        dist.transforms.AffineTransform(-0.5, 3.0),
                    ],
                ),
            )
            numpyro.sample("obs", dist.Normal(a + b + c + d + e, 1.0), obs=jnp.array(5.0))

        self.assert_parity(
            model,
            (),
            {},
            [{"a": 1.4, "b": 3.2, "c": 0.9, "d": 1.7, "e": 5.0}],
        )

    def test_26_jax_numpy_math_links_and_matmul(self) -> None:
        X = jnp.array([[1.0, -0.5], [0.2, 1.3], [-1.1, 0.4], [0.7, -0.8]])
        y = jnp.array([0.3, 1.1, -0.6, 0.5])

        def model(X, y):
            beta = numpyro.sample("beta", dist.Normal(0.0, 2.0).expand([2]))
            raw_s = numpyro.sample("raw_s", dist.Normal(0.0, 1.0))
            sigma = jax.nn.softplus(raw_s) + 0.1
            lin = X @ beta
            mean = jnp.tanh(lin) + 0.2 * jnp.sin(lin) + 0.1 * jnp.cos(lin)
            adj = jnp.where(raw_s > 0.0, jnp.log1p(jnp.exp(-jnp.abs(raw_s))), jnp.expm1(0.2))
            with numpyro.plate("Obs", len(y)):
                numpyro.sample("y", dist.Normal(mean + adj, sigma), obs=y)

        self.assert_parity(
            model,
            (X, y),
            {},
            [
                {"beta": [0.6, -0.4], "raw_s": 0.5},
                {"beta": [-0.3, 0.9], "raw_s": -0.7},
            ],
        )

    def test_27_lower_numpyro_explicit_name_and_module(self) -> None:
        def f():
            numpyro.sample("x", dist.Normal(0.0, 1.0))

        b = lower_numpyro(f, name="custom_mod", module="demo.numpyro")
        src = b.export_num()
        self.assertIn("module demo.numpyro", src)
        self.assertIn("model custom_mod()", src)

    def test_28_conditional_where_not_dropped_as_index_norm(self) -> None:
        # Regression (Bug 1): `jnp.where(x < 0, x + 10, x)` must NOT be mistaken for
        # JAX's negative-index wraparound and silently dropped to `x`!
        def model():
            x = numpyro.sample("x", dist.Normal(0.0, 2.0))
            mu = jnp.where(x < 0.0, x + 10.0, x)
            numpyro.sample("y", dist.Normal(mu, 1.0), obs=jnp.array(3.0))

        _, src = self.assert_parity(
            model,
            (),
            {},
            [{"x": -1.5}, {"x": 1.5}, {"x": -0.1}],
        )
        self.assertIn("select(", src)

    def test_29_jit_function_named_softplus_or_logit_preserves_actual_math(self) -> None:
        # Regression (Bug 3): `@jax.jit def softplus(x): return x + 9` must NEVER be
        # substituted with mathematical `softplus(x)` based on its function name!
        @jax.jit
        def softplus(x):
            return x + 9.0

        @jax.jit
        def logit(x):
            return x * 3.0

        def model():
            x = numpyro.sample("x", dist.Normal(0.0, 2.0))
            numpyro.sample("y", dist.Normal(softplus(x) + logit(x), 1.0), obs=jnp.array(10.0))

        _, src = self.assert_parity(model, (), {}, [{"x": 0.4}, {"x": -1.2}])
        self.assertNotIn("softplus(", src)
        self.assertNotIn("logit(", src)

    def test_30_constant_int32_to_float32_rounding_preserved(self) -> None:
        # Regression (Bug 4, pure constant): `int32(16777217).astype(float32) - 16777216`
        # rounds to 0.0 in JAX and must evaluate to 0.0 (not 1.0) in `.num`.
        def model():
            x = numpyro.sample("x", dist.Normal(0.0, 1.0))
            c = jnp.int32(16777217).astype(jnp.float32) - jnp.float32(16777216.0)
            numpyro.sample("y", dist.Normal(x + c.astype(jnp.float64), 1.0), obs=jnp.array(0.5))

        self.assert_parity(model, (), {}, [{"x": 0.3}, {"x": -0.7}])


@unittest.skipUnless(HAS_NUMPYRO, "jax and numpyro are not installed")
class TestNumPyroUnsupportedRejections(unittest.TestCase):
    """Verify 35+ unsupported / edge-case NumPyro constructs raise cleanly."""

    def assert_rejected(
        self,
        model_fn: Callable[..., Any],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
        pattern: str = "",
    ) -> None:
        with self.assertRaisesRegex(UnsupportedNumPyroModelError, pattern):
            from_numpyro(model_fn, *args, **(kwargs or {}))

    def test_non_callable_raises_type_error(self) -> None:
        for bad in ("not_a_model", 123, None, {}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                from_numpyro(bad)  # type: ignore[arg-type]

    def test_svi_param_rejected(self) -> None:
        def m():
            loc = numpyro.param("loc", 0.0)
            numpyro.sample("x", dist.Normal(loc, 1.0))

        self.assert_rejected(m, pattern="param")

    def test_prng_key_rejected(self) -> None:
        def m():
            _ = numpyro.prng_key()
            numpyro.sample("x", dist.Normal(0.0, 1.0))

        self.assert_rejected(m, pattern="prng_key")

    def test_subsampled_plate_rejected(self) -> None:
        y = jnp.zeros(10)

        def m(y):
            mu = numpyro.sample("mu", dist.Normal(0.0, 1.0))
            with numpyro.plate("N", 10, subsample_size=4) as idx:
                numpyro.sample("y", dist.Normal(mu, 1.0), obs=y[idx])

        self.assert_rejected(m, (y,), pattern="subsampled plate")

    def test_handlers_scale_rejected(self) -> None:
        def m():
            with handlers.scale(scale=2.0):
                numpyro.sample("x", dist.Normal(0.0, 1.0))

        self.assert_rejected(m, pattern="scale")

    def test_handlers_mask_rejected(self) -> None:
        def m():
            with handlers.mask(mask=False):
                numpyro.sample("x", dist.Normal(0.0, 1.0))

        self.assert_rejected(m, pattern="mask")

    def test_masked_distribution_rejected(self) -> None:
        y = jnp.array([1.0, 2.0])
        msk = jnp.array([True, False])

        def m(y, msk):
            mu = numpyro.sample("mu", dist.Normal(0.0, 1.0))
            with numpyro.plate("N", 2):
                numpyro.sample("y", dist.Normal(mu, 1.0).mask(msk), obs=y)

        self.assert_rejected(m, (y, msk), pattern="MaskedDistribution")

    def test_obs_mask_rejected(self) -> None:
        y = jnp.array([1.0, 2.0])
        msk = jnp.array([True, False])

        def m(y, msk):
            mu = numpyro.sample("mu", dist.Normal(0.0, 1.0))
            with numpyro.plate("N", 2):
                numpyro.sample("y", dist.Normal(mu, 1.0), obs=y, obs_mask=msk)

        self.assert_rejected(m, (y, msk), pattern="obs_mask|MaskedDistribution")

    def test_discrete_latent_distributions_rejected(self) -> None:
        cases = [
            ("bernoulli", lambda: numpyro.sample("z", dist.Bernoulli(probs=0.5))),
            ("poisson", lambda: numpyro.sample("z", dist.Poisson(3.0))),
            ("binomial", lambda: numpyro.sample("z", dist.Binomial(5, probs=0.4))),
            ("categorical", lambda: numpyro.sample("z", dist.Categorical(probs=jnp.array([0.3, 0.7])))),
            ("negbin", lambda: numpyro.sample("z", dist.NegativeBinomial2(2.0, 1.0))),
            (
                "enumerate",
                lambda: numpyro.sample(
                    "z", dist.Bernoulli(probs=0.5), infer={"enumerate": "parallel"}
                ),
            ),
        ]
        for label, fn in cases:
            with self.subTest(label=label):
                self.assert_rejected(fn, pattern="discrete|enumerate")

    def test_unsupported_distributions_rejected(self) -> None:
        cases = [
            ("Gumbel", lambda: numpyro.sample("x", dist.Gumbel(0.0, 1.0))),
            ("Logistic", lambda: numpyro.sample("x", dist.Logistic(0.0, 1.0))),
            ("VonMises", lambda: numpyro.sample("x", dist.VonMises(0.0, 1.0))),
            ("Folded", lambda: numpyro.sample("x", dist.FoldedDistribution(dist.Normal(1.0, 1.0)))),
            ("ImproperUniform", lambda: numpyro.sample("x", dist.ImproperUniform(dist.constraints.real, (), ()))),
        ]
        for label, fn in cases:
            with self.subTest(label=label):
                self.assert_rejected(fn, pattern="unsupported|Folded|Transformed")

    def test_unsupported_transformed_distributions_rejected(self) -> None:
        cases = [
            (
                "SigmoidTransform",
                lambda: numpyro.sample(
                    "x",
                    dist.TransformedDistribution(
                        dist.Normal(0.0, 1.0), dist.transforms.SigmoidTransform()
                    ),
                ),
            ),
            (
                "SoftplusTransform",
                lambda: numpyro.sample(
                    "x",
                    dist.TransformedDistribution(
                        dist.Normal(0.0, 1.0), dist.transforms.SoftplusTransform()
                    ),
                ),
            ),
            (
                "OrderedTransform",
                lambda: numpyro.sample(
                    "x",
                    dist.TransformedDistribution(
                        dist.Normal(0.0, 1.0).expand([3]).to_event(1),
                        dist.transforms.OrderedTransform(),
                    ),
                ),
            ),
            (
                "NegativeAffineScale",
                lambda: numpyro.sample(
                    "x",
                    dist.TransformedDistribution(
                        dist.Normal(0.0, 1.0), dist.transforms.AffineTransform(0.0, -2.0)
                    ),
                ),
            ),
            (
                "UnknownSignAffineScale",
                lambda: numpyro.sample(
                    "x",
                    dist.TransformedDistribution(
                        dist.Normal(0.0, 1.0),
                        dist.transforms.AffineTransform(
                            0.0, numpyro.sample("s", dist.Normal(0.0, 1.0))
                        ),
                    ),
                ),
            ),
            (
                "ShiftedHalfNormal",
                lambda: numpyro.sample(
                    "x",
                    dist.TransformedDistribution(
                        dist.HalfNormal(1.0), dist.transforms.AffineTransform(1.0, 2.0)
                    ),
                ),
            ),
            (
                "ExpOfBeta",
                lambda: numpyro.sample(
                    "x",
                    dist.TransformedDistribution(
                        dist.Beta(2.0, 2.0), dist.transforms.ExpTransform()
                    ),
                ),
            ),
            (
                "PowerTransform2",
                lambda: numpyro.sample(
                    "x",
                    dist.TransformedDistribution(
                        dist.Gamma(2.0, 1.0), dist.transforms.PowerTransform(2.0)
                    ),
                ),
            ),
        ]
        for label, fn in cases:
            with self.subTest(label=label):
                self.assert_rejected(fn, pattern="Transformed|AffineTransform|positive|loc")

    def test_bad_truncation_rejected(self) -> None:
        def bad_bounds():
            numpyro.sample("x", dist.TruncatedNormal(0.0, 1.0, low=2.0, high=1.0))

        def trunc_logistic():
            numpyro.sample("x", dist.TruncatedDistribution(dist.Logistic(0.0, 1.0), low=0.0))

        self.assert_rejected(bad_bounds, pattern="low < high")
        self.assert_rejected(trunc_logistic, pattern="unsupported|truncation")

    def test_unproven_cholesky_rejected(self) -> None:
        non_lower = jnp.array([[1.0, 0.5], [0.0, 1.0]])

        def non_lower_model(A):
            numpyro.sample(
                "u", dist.MultivariateNormal(jnp.zeros(2), scale_tril=A, validate_args=False)
            )

        def signed_diag_model():
            s = numpyro.sample("s", dist.Normal(0.0, 1.0).expand([2]))
            L = numpyro.sample("L", dist.LKJCholesky(2, 2.0))
            numpyro.sample(
                "u",
                dist.MultivariateNormal(
                    jnp.zeros(2), scale_tril=jnp.diag(s) @ L, validate_args=False
                ),
            )

        self.assert_rejected(non_lower_model, (non_lower,), pattern="Cholesky")
        self.assert_rejected(signed_diag_model, pattern="Cholesky")

    def test_dynamic_and_lax_control_flow_rejected(self) -> None:
        def py_branch():
            z = numpyro.sample("z", dist.Normal(0.0, 1.0))
            if z > 0:
                numpyro.sample("y", dist.Normal(1.0, 1.0), obs=jnp.array(0.5))
            else:
                numpyro.sample("y", dist.Normal(-1.0, 1.0), obs=jnp.array(0.5))

        def lax_cond():
            z = numpyro.sample("z", dist.Normal(0.0, 1.0))
            mu = jax.lax.cond(z > 0, lambda v: v * 2.0, lambda v: v - 1.0, z)
            numpyro.sample("y", dist.Normal(mu, 1.0), obs=jnp.array(0.5))

        def lax_while():
            z = numpyro.sample("z", dist.Normal(0.0, 1.0))
            out = jax.lax.while_loop(lambda c: c < 2.0, lambda c: c + 1.0, z)
            numpyro.sample("y", dist.Normal(out, 1.0), obs=jnp.array(0.5))

        self.assert_rejected(py_branch, pattern="control flow")
        self.assert_rejected(lax_cond, pattern="cond")
        self.assert_rejected(lax_while, pattern="while")

    def test_unsupported_jax_primitives_rejected(self) -> None:
        def sort_model():
            x = numpyro.sample("x", dist.Normal(0.0, 1.0).expand([3]))
            numpyro.sample("y", dist.Normal(jnp.sort(x)[0], 1.0), obs=jnp.array(0.0))

        def transpose_3d_model():
            X = numpyro.sample("X", dist.Normal(0.0, 1.0).expand([2, 3, 4]))
            numpyro.sample("y", dist.Normal(jnp.transpose(X, (2, 0, 1))[0, 0, 0], 1.0), obs=jnp.array(0.0))

        def concat_axis1_model():
            a = numpyro.sample("a", dist.Normal(0.0, 1.0).expand([2, 2]))
            b = numpyro.sample("b", dist.Normal(0.0, 1.0).expand([2, 2]))
            c = jnp.concatenate([a, b], axis=1)
            numpyro.sample("y", dist.Normal(jnp.sum(c), 1.0), obs=jnp.array(0.0))

        def multi_axis_partial_slice_model():
            a = numpyro.sample("a", dist.Normal(0.0, 1.0).expand([4, 4]))
            numpyro.sample("y", dist.Normal(jnp.sum(a[1:3, 1:3]), 1.0), obs=jnp.array(0.0))

        def strided_slice_model():
            a = numpyro.sample("a", dist.Normal(0.0, 1.0).expand([4]))
            numpyro.sample("y", dist.Normal(jnp.sum(a[::2]), 1.0), obs=jnp.array(0.0))

        def softmax_axis0_model():
            X = jnp.array([[0.1, 0.2], [0.3, 0.4]])
            b = numpyro.sample("b", dist.Normal(0.0, 1.0))
            probs = jax.nn.softmax(X + b, axis=0)
            with numpyro.plate("N", 2):
                numpyro.sample(
                    "y", dist.Categorical(probs=probs, validate_args=False), obs=jnp.array([0, 1])
                )

        def diag_offset_model():
            s = numpyro.sample("s", dist.HalfNormal(1.0).expand([2]))
            D = jnp.diag(s, k=1)
            numpyro.sample("y", dist.Normal(D[0, 1], 1.0), obs=jnp.array(0.0))

        self.assert_rejected(sort_model, pattern="sort")
        self.assert_rejected(transpose_3d_model, pattern="transpose")
        self.assert_rejected(concat_axis1_model, pattern="concatenate")
        self.assert_rejected(multi_axis_partial_slice_model, pattern="multi-axis slice")
        self.assert_rejected(strided_slice_model, pattern="strided slice")
        self.assert_rejected(softmax_axis0_model, pattern="softmax.*axis")
        self.assert_rejected(diag_offset_model, pattern="offset|pad")

    def test_lossy_casts_rejected(self) -> None:
        def float_to_int():
            x = numpyro.sample("x", dist.Normal(0.0, 1.0))
            numpyro.sample("y", dist.Normal(x.astype(jnp.int64).astype(jnp.float64), 1.0), obs=jnp.array(0.0))

        def f64_to_f32():
            x = numpyro.sample("x", dist.Normal(0.0, 1.0))
            numpyro.sample("y", dist.Normal(x.astype(jnp.float32).astype(jnp.float64), 1.0), obs=jnp.array(0.0))

        self.assert_rejected(float_to_int, pattern="cast")
        self.assert_rejected(f64_to_f32, pattern="cast")

    def test_boundary_constants_rejected(self) -> None:
        cases = [
            ("poisson_zero", lambda: numpyro.sample("y", dist.Poisson(0.0), obs=jnp.array(0))),
            ("bern_zero", lambda: numpyro.sample("y", dist.Bernoulli(probs=0.0), obs=jnp.array(0))),
            ("bern_one", lambda: numpyro.sample("y", dist.Bernoulli(probs=1.0), obs=jnp.array(1))),
            ("binom_zero", lambda: numpyro.sample("y", dist.Binomial(5, probs=0.0), obs=jnp.array(0))),
            ("uniform_bad", lambda: numpyro.sample("x", dist.Uniform(2.0, 1.0))),
        ]
        for label, fn in cases:
            with self.subTest(label=label):
                self.assert_rejected(fn, pattern="strict interior|low < high")

    def test_bad_indexing_and_broadcast_and_plates_rejected(self) -> None:
        neg_idx = jnp.array([0, -1, 1])
        oob_idx = jnp.array([0, 3, 1])

        def neg_index_model(idx):
            with numpyro.plate("G", 3):
                a = numpyro.sample("a", dist.Normal(0.0, 1.0))
            with numpyro.plate("N", 3):
                numpyro.sample("y", dist.Normal(a[idx], 1.0), obs=jnp.zeros(3))

        def oob_index_model(idx):
            with numpyro.plate("G", 3):
                a = numpyro.sample("a", dist.Normal(0.0, 1.0))
            with numpyro.plate("N", 3):
                numpyro.sample("y", dist.Normal(a[idx], 1.0), obs=jnp.zeros(3))

        def mismatched_plate_broadcast():
            with numpyro.plate("A", 3):
                a = numpyro.sample("a", dist.Normal(0.0, 1.0))
            with numpyro.plate("B", 3):
                b = numpyro.sample("b", dist.Normal(0.0, 1.0))
                numpyro.sample("y", dist.Normal(a + b, 1.0), obs=jnp.zeros(3))

        def nested_duplicate_plate():
            with numpyro.plate("G", 2, dim=-1):
                with numpyro.plate("G", 2, dim=-2):
                    numpyro.sample("x", dist.Normal(0.0, 1.0))

        def obs_depends_on_latent():
            x = numpyro.sample("x", dist.Normal(0.0, 1.0))
            numpyro.sample("y", dist.Normal(0.0, 1.0), obs=x + 1.0)

        self.assert_rejected(neg_index_model, (neg_idx,), pattern="out-of-range|negative")
        self.assert_rejected(oob_index_model, (oob_idx,), pattern="out-of-range|negative")
        self.assert_rejected(mismatched_plate_broadcast, pattern="broadcast conflict")
        self.assert_rejected(nested_duplicate_plate, pattern="nested plates")
        self.assert_rejected(obs_depends_on_latent, pattern="depends on latent")

    def test_expanded_observation_multiplicity_rejected(self) -> None:
        # Regression (Bug 2): scalar `obs=0.` on `.expand([3])` or inside a plate has
        # likelihood multiplicity 3 in NumPyro and must NEVER silently emit 1 term!
        def expanded_obs():
            x = numpyro.sample("x", dist.Normal(0.0, 1.0))
            numpyro.sample("y", dist.Normal(x, 1.0).expand([3]), obs=0.0)

        def plated_scalar_obs():
            x = numpyro.sample("x", dist.Normal(0.0, 1.0))
            with numpyro.plate("N", 3):
                numpyro.sample("y", dist.Normal(x, 1.0), obs=0.0)

        self.assert_rejected(expanded_obs, pattern="multiplicity|broadcast")
        self.assert_rejected(plated_scalar_obs, pattern="multiplicity|broadcast")

    def test_spoofed_custom_jvp_rejected(self) -> None:
        # Regression (Bug 3 + P1): arbitrary custom_jvp containing softmax primitives with
        # altered dataflow OR wrong broadcast_dimensions must be rejected, NEVER matched as `softmax`.
        @jax.custom_jvp
        def fake_softmax(x):
            m = jnp.max(x, axis=-1, keepdims=True)
            e = jnp.exp(x - m)
            return e / (jnp.sum(e, axis=-1, keepdims=True) + 1.0)

        @fake_softmax.defjvp
        def _fake_jvp(primals, tangents):
            (x,), (t,) = primals, tangents
            return fake_softmax(x), t

        @jax.custom_jvp
        def fake_softmax_wrong_bcast(x):
            e = jnp.exp(x - jnp.max(x, axis=-1, keepdims=True))
            return e / jnp.sum(e, axis=-1)[None, :]

        @fake_softmax_wrong_bcast.defjvp
        def _fake_wrong_bcast_jvp(primals, tangents):
            (x,), (t,) = primals, tangents
            return fake_softmax_wrong_bcast(x), t

        def model():
            logits = numpyro.sample("logits", dist.Normal(0.0, 1.0).expand([2]))
            numpyro.sample("y", dist.Normal(jnp.sum(fake_softmax(logits)), 1.0), obs=jnp.array(0.5))

        def model_wrong_bcast():
            with numpyro.plate("R", 2, dim=-2):
                with numpyro.plate("C", 2, dim=-1):
                    logits = numpyro.sample("logits", dist.Normal(0.0, 1.0))
            numpyro.sample(
                "y",
                dist.Normal(jnp.sum(fake_softmax_wrong_bcast(logits)), 1.0),
                obs=jnp.array(0.5),
            )

        self.assert_rejected(model, pattern="custom_jvp_call")
        self.assert_rejected(model_wrong_bcast, pattern="custom_jvp_call")

    def test_lossy_symbolic_int32_to_float32_cast_rejected(self) -> None:
        # Regression (Bug 4): symbolic `int32 -> float32` cast loses precision above 2^24.
        n = jnp.array([16777217], dtype=jnp.int32)

        def model(n):
            x = numpyro.sample("x", dist.Normal(0.0, 1.0))
            shifted = (n.astype(jnp.float32) - jnp.float32(16777216.0)).astype(jnp.float64)
            with numpyro.plate("N", 1):
                numpyro.sample("y", dist.Normal(x + shifted, 1.0), obs=jnp.array([0.0]))

        self.assert_rejected(model, (n,), pattern="cast")

    def test_nonuniform_constant_array_boundary_rejected(self) -> None:
        # Regression (Bug 5): nonuniform constant parameter arrays containing a boundary
        # element (0.0 or 1.0) must be rejected elementwise!
        def bern_boundary():
            with numpyro.plate("N", 2):
                numpyro.sample(
                    "y",
                    dist.Bernoulli(probs=jnp.array([0.0, 0.5])),
                    obs=jnp.array([0, 1]),
                )

        def pois_boundary():
            with numpyro.plate("N", 2):
                numpyro.sample(
                    "y",
                    dist.Poisson(rate=jnp.array([0.0, 2.0])),
                    obs=jnp.array([0, 1]),
                )

        def cat_boundary():
            numpyro.sample(
                "y",
                dist.Categorical(probs=jnp.array([0.0, 1.0])),
                obs=jnp.array(1),
            )

        self.assert_rejected(bern_boundary, pattern="strict interior")
        self.assert_rejected(pois_boundary, pattern="strict interior")
        self.assert_rejected(cat_boundary, pattern="strictly positive")

    def test_non_integer_discrete_observation_rejected(self) -> None:
        # Regression (Bug 6): non-integer float observations on discrete likelihoods
        # must raise, NEVER silently truncate via `int(...)`!
        def pois_float_obs():
            x = numpyro.sample("x", dist.Normal(0.0, 1.0))
            numpyro.sample("y", dist.Poisson(jnp.exp(x)), obs=jnp.array(1.75))

        def binom_float_obs():
            p = numpyro.sample("p", dist.Beta(2.0, 2.0))
            with numpyro.plate("N", 2):
                numpyro.sample("y", dist.Binomial(5, probs=p), obs=jnp.array([1.0, 2.5]))

        self.assert_rejected(pois_float_obs, pattern="integer observations|non-integer")
        self.assert_rejected(binom_float_obs, pattern="integer observations|non-integer")


@unittest.skipUnless(HAS_NUMPYRO, "jax and numpyro are required")
class TestNumPyroScanLowering(unittest.TestCase):
    def assert_rejected(
        self,
        model_fn: Any,
        args: tuple[Any, ...] = (),
        *,
        pattern: str = "",
    ) -> None:
        with self.assertRaisesRegex(UnsupportedNumPyroModelError, pattern):
            from_numpyro(model_fn, *args)

    def test_scan_single_carry_and_ys_lowers_to_scan_and_checks(self) -> None:
        def model():
            z = numpyro.sample("z", dist.Normal(0.0, 1.0))
            a = numpyro.sample("a", dist.Normal(0.5, 1.0))
            xs = jnp.array([1.0, -0.5, 0.25])
            final, ys = jax.lax.scan(lambda c, x: (a * c + x, c + x), z, xs)
            numpyro.sample("y", dist.Normal(final + jnp.sum(ys), 1.0), obs=jnp.array(0.5))

        mb = from_numpyro(model)
        src = mb.export_num()
        self.assertIn("scan_all ", src)
        if HAS_NATIVE_DENSITY:
            self.assertTrue(mb.check()["ok"])
            aud = mb.audit(mb.extracted_data)
            self.assertTrue(aud["passed"] and aud["grad_passed"], aud)

        def carry_only_model():
            z = numpyro.sample("z", dist.Normal(0.0, 1.0))
            final, _ = jax.lax.scan(lambda c, x: (0.5 * c + x, None), z, jnp.array([1.0, 2.0]))
            numpyro.sample("y", dist.Normal(final, 1.0), obs=jnp.array(0.5))

        mb_c = from_numpyro(carry_only_model)
        self.assertIn("scan ", mb_c.export_num())
        if HAS_NATIVE_DENSITY:
            self.assertTrue(mb_c.check()["ok"])

    def test_scan_multi_carry_xs_none_reverse_and_unroll(self) -> None:
        def model():
            z0 = numpyro.sample("z0", dist.Normal(0.0, 1.0))
            v0 = numpyro.sample("v0", dist.Normal(jnp.zeros(2), 1.0))
            xs = jnp.array([0.5, -1.0, 2.0])

            def step(carry, x):
                s, v = carry
                return (s + x, v * 0.9 + s + x), s - jnp.sum(v)

            (sf, vf), ys = jax.lax.scan(step, (z0, v0), xs, reverse=True, unroll=2)
            # Also exercise xs=None with explicit length
            s_none, _ = jax.lax.scan(lambda c, _: (c * 0.8 + 0.1, None), sf, None, length=4)
            numpyro.sample(
                "y",
                dist.Normal(s_none + jnp.sum(vf) + jnp.sum(ys), 1.0),
                obs=jnp.array(0.2),
            )

        mb = from_numpyro(model)
        src = mb.export_num()
        self.assertIn("scan ", src)
        if HAS_NATIVE_DENSITY:
            self.assertTrue(mb.check()["ok"])
            aud = mb.audit(mb.extracted_data)
            self.assertTrue(aud["passed"] and aud["grad_passed"], aud)

    def test_scan_fail_closed_on_unsupported_modes(self) -> None:
        def side_effect_scan():
            z = numpyro.sample("z", dist.Normal(0.0, 1.0))

            def step(c, x):
                jax.debug.print("c={c}", c=c)
                return c + x, c

            final, _ = jax.lax.scan(step, z, jnp.array([1.0, 2.0]))
            numpyro.sample("y", dist.Normal(final, 1.0), obs=jnp.array(0.0))

        def cond_in_scan():
            z = numpyro.sample("z", dist.Normal(0.0, 1.0))

            def step(c, x):
                out = jax.lax.cond(c > 0.0, lambda v: v + x, lambda v: v - x, c)
                return out, out

            final, _ = jax.lax.scan(step, z, jnp.array([1.0, 2.0]))
            numpyro.sample("y", dist.Normal(final, 1.0), obs=jnp.array(0.0))

        def rank2_multi_carry_scan():
            s = numpyro.sample("s", dist.Normal(0.0, 1.0))
            m = numpyro.sample("m", dist.Normal(jnp.zeros((2, 2)), 1.0))
            (sf, _), _ = jax.lax.scan(
                lambda c, x: ((c[0] + x, c[1] + x), None), (s, m), jnp.array([1.0, 2.0])
            )
            numpyro.sample("y", dist.Normal(sf, 1.0), obs=jnp.array(0.0))

        def bad_dynamic_slice():
            w = numpyro.sample("w", dist.Normal(jnp.zeros(4), 1.0))
            idx = jnp.array(1, dtype=jnp.int32)
            # Slice size 2 (non-unit) on a dynamic index must fail closed.
            sl = jax.lax.dynamic_slice(w, (idx,), (2,))
            numpyro.sample("y", dist.Normal(jnp.sum(sl), 1.0), obs=jnp.array(0.0))

        def escaping_int64_to_int32_cast(idx_arr):
            x = numpyro.sample("x", dist.Normal(0.0, 1.0))
            narrowed = idx_arr.astype(jnp.int32)
            numpyro.sample(
                "y",
                dist.Normal(x + jnp.sum(narrowed.astype(jnp.float64)), 1.0),
                obs=jnp.array(0.0),
            )

        def concat_leaking_int64_to_int32_cast(idx_arr):
            x = numpyro.sample("x", dist.Normal(0.0, 1.0))
            narrowed = idx_arr.astype(jnp.int32)
            joined = jnp.concatenate([narrowed, jnp.array([3], dtype=jnp.int32)], axis=0)
            numpyro.sample(
                "y",
                dist.Normal(x + jnp.sum(joined.astype(jnp.float64)), 1.0),
                obs=jnp.array(0.0),
            )

        def concat_fallthrough_gather_only_cast(idx_arr):
            # R2 P2 #3: `jnp.where(idx < 0, idx + 3, idx)` sets `is_jax_index_norm_of`, so
            # `.astype(jnp.int32)` passes `convert_element_type` with `gather_only_cast_error`
            # and genuinely reaches `concatenate`'s fall-through rejection!
            x = numpyro.sample("x", dist.Normal(0.0, 1.0))
            norm = jnp.where(idx_arr < 0, idx_arr + 3, idx_arr)
            narrowed = norm.astype(jnp.int32)
            joined = jnp.concatenate([narrowed, jnp.array([1], dtype=jnp.int32)], axis=0)
            numpyro.sample(
                "y",
                dist.Normal(x + jnp.sum(joined.astype(jnp.float64)), 1.0),
                obs=jnp.array(0.0),
            )

        def concat_gather_indices_propagated_cast(idx_arr):
            # R2 P2 #3: `concatenate(..., axis=1)` over shape `(2, 1)` takes the `gather_indices`
            # branch and propagates `gather_only_cast_error`, which must still fail closed when
            # consumed outside `gather`!
            x = numpyro.sample("x", dist.Normal(0.0, 1.0))
            norm = jnp.where(idx_arr < 0, idx_arr + 3, idx_arr)
            narrowed = norm.astype(jnp.int32)
            joined = jnp.concatenate(
                [narrowed[:, None], jnp.array([[0], [1]], dtype=jnp.int32)], axis=1
            )
            numpyro.sample(
                "y",
                dist.Normal(x + jnp.sum(joined.astype(jnp.float64)), 1.0),
                obs=jnp.array(0.0),
            )

        self.assert_rejected(side_effect_scan, pattern="effect|debug|scan")
        self.assert_rejected(cond_in_scan, pattern="cond")
        self.assert_rejected(rank2_multi_carry_scan, pattern="multi-carry|rank")
        self.assert_rejected(bad_dynamic_slice, pattern="dynamic_slice")
        self.assert_rejected(
            escaping_int64_to_int32_cast,
            (jnp.array([1, 2], dtype=jnp.int64),),
            pattern="narrowing|cast",
        )
        self.assert_rejected(
            concat_leaking_int64_to_int32_cast,
            (jnp.array([1, 2], dtype=jnp.int64),),
            pattern="narrowing|cast",
        )
        self.assert_rejected(
            concat_fallthrough_gather_only_cast,
            (jnp.array([1, 2], dtype=jnp.int64),),
            pattern="narrowing|cast",
        )
        self.assert_rejected(
            concat_gather_indices_propagated_cast,
            (jnp.array([1, 2], dtype=jnp.int64),),
            pattern="narrowing|cast",
        )


class TestNumPyroHardeningUnit(unittest.TestCase):
    """Dependency-free unit tests for P1-7 NumPyro importer hardening fixes."""

    def _make_translator(self) -> Any:
        from numenomics.import_numpyro import _NumPyroTranslator

        tr = _NumPyroTranslator.__new__(_NumPyroTranslator)
        tr.np = np
        tr.seq_dims = set()
        tr.latent_num_names = set()
        tr.raw_data_arrays = {}
        tr.index_of = {}
        tr.scan_counter = 0
        tr.used_idents = set()
        tr.scan_var_dims = {}
        tr.dim_sizes = {}
        return tr

    def test_computed_signed_index_preserves_negative_wraparound_select(self) -> None:
        from numenomics.import_numpyro import _Node, _SymExpr

        tr = self._make_translator()
        t_idx = _SymExpr("scan_idx", name="t_1", dims=("T",))
        computed = _SymExpr("sub", (t_idx, 1))
        node = _Node(expr=computed, shape=(), dims=(), dtype=np.dtype(np.int64))

        resolved = tr._resolve_scalar_index_node(node, "T", 5)
        self.assertIsInstance(resolved, _SymExpr)
        self.assertEqual(resolved.op, "select")
        cond, on_true, on_false = resolved.args
        self.assertEqual(cond.op, "lt")
        self.assertEqual(cond.args, (computed, 0))
        self.assertEqual(on_true.op, "add")
        self.assertEqual(on_true.args, (computed, 5))
        self.assertEqual(on_false, computed)

        # Unsigned computed index cannot be negative -> no wraparound needed.
        u_node = _Node(expr=computed, shape=(), dims=(), dtype=np.dtype(np.uint32))
        self.assertEqual(tr._resolve_scalar_index_node(u_node, "T", 5), computed)

        # Bare `scan_idx` is provably non-negative -> preserved without redundant wraparound.
        scan_node = _Node(expr=t_idx, shape=(), dims=(), dtype=np.dtype(np.int64))
        self.assertEqual(tr._resolve_scalar_index_node(scan_node, "T", 5), t_idx)

    def test_carry_pack_selects_zero_by_dtype_and_rejects_mixed_int_float(self) -> None:
        from numenomics.import_numpyro import _Node, _SymExpr

        tr = self._make_translator()
        int_pack = tr._pack_carry_exprs(
            [1, 2], [(), ()], [(), ()], "cp_2", is_int=True
        )
        self.assertEqual(int_pack.op, "scan")
        self.assertIs(type(int_pack.args[3]), int)
        self.assertEqual(int_pack.args[3], 0)

        float_pack = tr._pack_carry_exprs(
            [1.0, 2.0], [(), ()], [(), ()], "cp_2", is_int=False
        )
        self.assertIs(type(float_pack.args[3]), float)
        self.assertEqual(float_pack.args[3], 0.0)

        int_unpack = tr._unpack_carry_expr(
            _SymExpr("ref", name="cp"), 0, (3,), ("D",), "cp_3", is_int=True
        )
        self.assertEqual(int_unpack.op, "scan")
        self.assertIs(type(int_unpack.args[3]), int)
        self.assertEqual(int_unpack.args[3], 0)

        # Mixed int/float CarryPack must fail closed.
        tr._eval_jaxpr_body = lambda *a, **k: []  # not reached before CarryPack dtype check
        tr._create_anon_dim = lambda hint, sz: hint
        tr._ensure_named_carry_node = lambda n, hint: (n, ())
        tr.dim_sizes["T"] = 3

        class _FakeEqn:
            pass

        # Directly verify mixed carry rejection in `_eval_scan` Case 2 by supplying 1 int + 1 float carry.
        int_c = _Node(expr=0, shape=(), dims=(), dtype=np.dtype(np.int64))
        flt_c = _Node(expr=0.0, shape=(), dims=(), dtype=np.dtype(np.float64))

        class _FakeVar:
            def __init__(self, shape: tuple[int, ...], dtype: Any) -> None:
                self.aval = type("_Aval", (), {"shape": shape, "dtype": dtype})()

        v_int = _FakeVar((), np.dtype(np.int64))
        v_flt = _FakeVar((), np.dtype(np.float64))

        class _FakeJaxpr:
            invars = [v_int, v_flt]
            outvars = [v_int, v_flt]
            constvars: list[Any] = []
            eqns: list[Any] = []
            effects: set[Any] = set()

        class _FakeClosedJaxpr:
            jaxpr = _FakeJaxpr()
            consts: list[Any] = []

        tr._eval_jaxpr_body = lambda _j, _c, _env: [int_c, flt_c]
        with self.assertRaisesRegex(UnsupportedNumPyroModelError, "mixed integer and floating-point"):
            tr._eval_scan(
                [int_c, flt_c],
                {
                    "jaxpr": _FakeClosedJaxpr(),
                    "length": 3,
                    "reverse": False,
                    "num_consts": 0,
                    "num_carry": 2,
                    "unroll": 1,
                },
                _FakeJaxpr.outvars,
            )


if __name__ == "__main__":
    unittest.main()

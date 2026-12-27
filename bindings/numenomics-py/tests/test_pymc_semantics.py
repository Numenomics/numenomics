"""The model that `from_pymc()` emits must have the density of the model it reads (#193)."""

from __future__ import annotations

import json
import unittest
import warnings
from typing import Any

from numenomics.import_pymc import (
    PyMcData,
    PyMcDeterministic,
    PyMcExpr,
    PyMcModel,
    PyMcRV,
    from_pymc,
)
from numenomics.ppl import Expr, Normal, _find_cli_binary, _native_module, exp

try:
    import numpy as np
    import pymc as pm
except ImportError:
    pm = None

X = PyMcData("x", "real", dims=("Obs",))
E = PyMcExpr


def _has_checker() -> bool:
    if hasattr(_native_module(), "ppl_check"):
        return True
    try:
        _find_cli_binary()
    except RuntimeError:
        return False
    return True


HAS_CHECKER = _has_checker()


class ModelTestCase(unittest.TestCase):
    def num(self, model: Any) -> str:
        """Translate `model`, and compile the result if the `.num` compiler is available."""
        builder = from_pymc(model)
        source = builder.export_num()
        if HAS_CHECKER:
            report = builder.check()
            self.assertTrue(report["ok"], f"{json.dumps(report, indent=1)}\n{source}")
        return source

    def observed(self, *params: Any, family: str, priors: tuple[Any, ...] = (), **kwargs: Any) -> str:
        """The `observe` line of a model with one likelihood over `Obs`."""
        rvs = [
            PyMcRV("b", "Normal", (0.0, 1.0)),
            PyMcRV("lam", "Exponential", (1.0,)),
            PyMcRV("p", "Beta", (1.0, 1.0)),
            *priors,
            PyMcRV("y", family, params, dims=("Obs",), observed=True, **kwargs),
        ]
        source = self.num(PyMcModel(name="m", coords={"Obs": 10}, data=[X], rvs=rvs))
        return next(line.strip() for line in source.splitlines() if "observe" in line)


class TestLinks(ModelTestCase):
    def test_issue_reproducer_double_exp(self) -> None:
        model = PyMcModel(
            name="pois_bug",
            coords={"Obs": 10},
            data=[PyMcData("x", "real", dims=("Obs",))],
            rvs=[
                PyMcRV("b", "Normal", (0.0, 1.0)),
                PyMcRV(
                    "cases",
                    "Poisson",
                    (PyMcExpr("exp", (PyMcExpr("mul", ("b", "x")),)),),
                    dims=("Obs",),
                    observed=True,
                ),
            ],
        )
        self.assertEqual(
            self.num(model),
            "model pois_bug[Obs](x: real[Obs], cases: int[Obs]) {\n"
            "    b ~ normal(0, 1)\n"
            "    plate i in Obs {\n"
            "        observe cases[i] ~ poisson_log(b * x[i])\n"
            "    }\n"
            "}\n",
        )

    def test_inverse_link_selects_the_link_family(self) -> None:
        eta = E("mul", ("b", "x"))
        phi = PyMcRV("phi", "Exponential", (1.0,))
        cases = [
            (("Poisson", E("exp", (eta,))), "poisson_log(b * x[i])"),
            (("Bernoulli", E("sigmoid", (eta,))), "bernoulli_logit(b * x[i])"),
            (("Bernoulli", E("invlogit", (eta,))), "bernoulli_logit(b * x[i])"),
            (("Binomial", 5, E("invlogit", (eta,))), "binomial_logit(5, b * x[i])"),
            (("NegativeBinomial", E("exp", (eta,)), "phi"), "neg_binomial_2_log(b * x[i], phi)"),
            (("PoissonLog", eta), "poisson_log(b * x[i])"),
            (("BernoulliLogit", eta), "bernoulli_logit(b * x[i])"),
        ]
        for (family, *params), want in cases:
            with self.subTest(family=family):
                got = self.observed(*params, family=family, priors=(phi,))
                self.assertEqual(got, f"observe y[i] ~ {want}")
        for family, want in (("Bernoulli", "bernoulli_logit(b)"), ("Binomial", "binomial_logit(5, b)")):
            kwargs = {"n": 5} if family == "Binomial" else {}
            got = self.observed(family=family, logit_p="b", **kwargs)
            self.assertEqual(got, f"observe y[i] ~ {want}")

    def test_plain_parameters_keep_the_plain_family(self) -> None:
        exp_b = E("exp", ("b",))
        phi = PyMcRV("phi", "Exponential", (1.0,))
        cases = [
            (("Poisson", "lam"), "poisson(lam)"),
            (("Poisson", E("mul", (2, exp_b))), "poisson(2 * exp(b))"),
            (("Poisson", E("sigmoid", ("b",))), "poisson(sigmoid(b))"),
            (("Bernoulli", "p"), "bernoulli(p)"),
            (("Bernoulli", E("exp", (E("neg", ("lam",)),))), "bernoulli(exp(-lam))"),
            (("Binomial", 5, "p"), "binomial(5, p)"),
            (("NegativeBinomial", "lam", "phi"), "neg_binomial_2(lam, phi)"),
        ]
        for (family, *params), want in cases:
            with self.subTest(want=want):
                got = self.observed(*params, family=family, priors=(phi,))
                self.assertEqual(got, f"observe y[i] ~ {want}")

    def test_rate_behind_a_deterministic_is_not_exponentiated_again(self) -> None:
        mu = PyMcDeterministic("mu", E("exp", (E("mul", ("b", "x")),)))
        got = self.observed("mu", family="Poisson", priors=(mu,))
        self.assertEqual(got, "observe y[i] ~ poisson(mu[i])")

    def test_alternative_parametrizations(self) -> None:
        self.assertIn("exponential(1 / 3)", self.observed(family="Exponential", scale=3))
        self.assertIn("normal(0, lam ^ -0.5)", self.observed(family="Normal", tau="lam"))
        self.assertIn("uniform(0, 2)", self.observed(family="Uniform", lower=0, upper=2))


class TestPrecedence(ModelTestCase):
    def test_issue_reproducer_dropped_parentheses(self) -> None:
        mean = PyMcExpr(
            "add",
            (
                PyMcExpr("add", ("b0", "u")),
                PyMcExpr("mul", (PyMcExpr("add", ("b1", "u")), "x")),
            ),
        )
        model = PyMcModel(
            name="paren_bug",
            coords={"Obs": 10},
            data=[PyMcData("x", "real", dims=("Obs",))],
            rvs=[
                PyMcRV("b0", "Normal", (0.0, 5.0)),
                PyMcRV("b1", "Normal", (0.0, 5.0)),
                PyMcRV("u", "Normal", (0.0, 1.0)),
                PyMcRV("s", "Exponential", (1.0,)),
                PyMcRV("y", "Normal", (mean, "s"), dims=("Obs",), observed=True),
            ],
        )
        self.assertIn("observe y[i] ~ normal(b0 + u + (b1 + u) * x[i], s)", self.num(model))

    def test_parentheses(self) -> None:
        a, b, c = Expr("a"), Expr("b"), Expr("c")
        cases = [
            ((a + b) * c, "(a + b) * c"),
            (a + b * c, "a + b * c"),
            (a - (b - c), "a - (b - c)"),
            (a - b - c, "a - b - c"),
            (a / (b * c), "a / (b * c)"),
            (a / b * c, "a / b * c"),
            (a @ (b * c), "a @ (b * c)"),
            (a * (b @ c), "a * b @ c"),
            ((a * b) @ c, "(a * b) @ c"),
            (-(a + b), "-(a + b)"),
            (Expr.__neg__(-a), "-(-a)"),
            (-a * b, "-a * b"),
            (-(a**2), "-a ^ 2"),
            ((-a) ** 2, "(-a) ^ 2"),
            ((a**b) ** c, "(a ^ b) ^ c"),
            (a ** (b**c), "a ^ b ^ c"),
            (a**-0.5, "a ^ -0.5"),
            (Expr("a") - -2, "a - -2"),
            (2 ** (a + b), "2 ^ (a + b)"),
            ((a + b)[c], "(a + b)[c]"),
            (exp(a + b) * c, "exp(a + b) * c"),
            (Expr("a + b") * c, "(a + b) * c"),
            ((a + b).eq(c), "a + b == c"),
        ]
        for expr, want in cases:
            with self.subTest(want=want):
                self.assertEqual(expr.render(), want)

    def test_literals_and_modifiers_that_num_cannot_express(self) -> None:
        with self.assertRaises(ValueError):
            Normal(0, float("inf")).render()
        with self.assertRaisesRegex(ValueError, "one modifier"):
            Normal(0, 1).trunc(0, None).weight(2)


class TestLkjCholeskyCov(ModelTestCase):
    def slopes(self, *u_params: Any, coef: str = "Coef", **u_kwargs: Any) -> PyMcModel:
        intercept, slope = E("index", ("u", "group", 0)), E("index", ("u", "group", 1))
        chol = PyMcRV(
            "chol",
            "LKJCholeskyCov",
            n=2,
            eta=2.0,
            sd_dist=PyMcRV("sd", "Exponential", 1.0),
            dims=coef,
        )
        return PyMcModel(
            name="slopes",
            coords={"Group": 5, "Coef": 2, "Obs": 20},
            data=[X, PyMcData("group", "int", dims="Obs")],
            rvs=[
                chol,
                PyMcRV("u", "MvNormal", *u_params, dims=("Group", "Coef"), **u_kwargs),
                PyMcRV(
                    "y",
                    "Normal",
                    E("add", (intercept, E("mul", (slope, "x")))),
                    1.0,
                    dims="Obs",
                    observed=True,
                ),
            ],
        )

    def test_scales_are_kept_and_the_factor_is_used_as_a_factor(self) -> None:
        want = """\
model slopes[Group, seq Coef, Obs](
    x: real[Obs],
    group: index[Group][Obs],
    y: real[Obs]
) {
    plate i in Coef {
        chol_stds[i]: positive ~ exponential(1)
    }
    chol_corr_chol: chol_corr[Coef] ~ lkj_corr_chol(2)
    chol = diag(chol_stds) @ chol_corr_chol
    plate g in Group {
        u[g]: real[Coef] ~ mv_normal_chol(zeros(Coef), chol)
    }
    plate i in Obs {
        observe y[i] ~ normal(u[group[i], 0] + u[group[i], 1] * x[i], 1)
    }
}
"""
        zeros = E("zeros", ("Coef",))
        self.assertEqual(self.num(self.slopes(zeros, "chol")), want)
        self.assertEqual(self.num(self.slopes(zeros, chol="chol")), want)
        self.assertEqual(self.num(self.slopes(E("zeros", (2,)), chol="chol")), want)
        self.assertEqual(self.num(self.slopes(mu=0, chol="chol")), want)

    def test_errors(self) -> None:
        with self.assertRaisesRegex(ValueError, "pass it as `chol=`"):
            from_pymc(self.slopes(mu=0, cov="chol"))
        with self.assertRaisesRegex(ValueError, "n=2 but dim 'Group' has size 5"):
            from_pymc(self.slopes(mu=0, chol="chol", coef="Group"))


class TestNothingIsDropped(ModelTestCase):
    def test_only_models_are_accepted(self) -> None:
        for value in ("model m() {}", b"", None, {}, 3):
            with self.subTest(value=value), self.assertRaisesRegex(TypeError, "from_pymc"):
                from_pymc(value)

    def test_unnamed_model_gets_a_name_that_compiles(self) -> None:
        self.assertIn("model pymc_model()", self.num(PyMcModel(name="")))

    def test_dims_become_plates(self) -> None:
        source = self.num(
            PyMcModel(
                name="m",
                coords={"Group": 3, "K": 2},
                rvs=[
                    PyMcRV("m", "Normal", 0, 1, dims="K"),
                    PyMcRV("z", "Normal", "m", 1, dims=("Group", "K")),
                    PyMcRV("w", "Dirichlet", E("ones", ("K",)), dims=("Group", "K")),
                ],
            )
        )
        self.assertIn("z[g, i] ~ normal(m[i], 1)", source)
        self.assertIn("w[g]: simplex[K] ~ dirichlet(ones(K))", source)

    def test_plate_variables_do_not_shadow_model_variables(self) -> None:
        source = self.num(
            PyMcModel(
                name="m",
                coords={"Obs": 3},
                rvs=[
                    PyMcRV("i", "Normal", 0, 1),
                    PyMcRV("y", "Normal", "i", 1, dims="Obs", observed=True),
                ],
            )
        )
        self.assertIn("observe y[j] ~ normal(i, 1)", source)

    def test_untranslatable_input_raises(self) -> None:
        def model(*rvs: Any, **fields: Any) -> PyMcModel:
            return PyMcModel(name="m", coords={"Obs": 3, "K": 2}, data=[X], rvs=rvs, **fields)

        with_potential = model()
        with_potential.potentials = [E("neg", (1,))]  # type: ignore[attr-defined]
        cases = [
            (model(PyMcRV("a", "Normal", "nope", 1)), ValueError, "'nope'"),
            (model(PyMcRV("a", "Normal", 0, 1, dims="Nope")), ValueError, "'Nope'"),
            (model(PyMcRV("a", "Normal", 0, 1, foo=2)), TypeError, "foo"),
            (model(PyMcRV("a", "Gamma", 2)), TypeError, "beta"),
            (model(PyMcRV("a", "SkewNormal", 0, 1, 2)), NotImplementedError, "SkewNormal"),
            (model(PyMcRV("a", "Normal", E("erf", ("x",)), 1)), NotImplementedError, "erf"),
            (model(PyMcRV("a", "Normal", "x", 1, dims="K")), ValueError, "dims"),
            (with_potential, NotImplementedError, "Potential"),
        ]
        for bad, error, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(error, message):
                from_pymc(bad)


@unittest.skipIf(pm is None, "pymc is not installed")
class TestLivePyMc(ModelTestCase):
    def test_glm_priors_and_links(self) -> None:
        with pm.Model(coords={"Obs": range(5), "Group": range(2)}, name="") as model:
            x = pm.Data("x", np.arange(5.0), dims="Obs")
            group = pm.Data("group", np.array([0, 0, 1, 1, 1]), dims="Obs")
            b = pm.Normal("b", 0, 1)
            s = pm.HalfNormal("s", 2.0)
            rate = pm.Exponential("rate", 3.0)
            a = pm.Normal("a", 0, s, dims="Group")
            counts = np.ones(5, int)
            eta = (b + a[group]) * x
            pm.Poisson("y1", mu=pm.math.exp(eta), observed=counts, dims="Obs")
            pm.Poisson("y2", mu=rate, observed=counts, dims="Obs")
            pm.Bernoulli("y3", logit_p=eta, observed=counts, dims="Obs")
            pm.NegativeBinomial("y4", mu=pm.math.exp(eta), alpha=rate, observed=counts, dims="Obs")
        source = self.num(model)
        for line in (
            "s: positive ~ half_normal(2)",
            "rate: positive ~ exponential(3)",
            "observe y1[i] ~ poisson_log((b + a[group[i]]) * x[i])",
            "observe y2[i] ~ poisson(rate)",
            "observe y3[i] ~ bernoulli_logit((b + a[group[i]]) * x[i])",
            "observe y4[i] ~ neg_binomial_2_log((b + a[group[i]]) * x[i], rate)",
        ):
            self.assertIn(line, source)

    def test_lkj_cholesky_cov(self) -> None:
        with pm.Model(coords={"Obs": range(4), "Group": range(3), "K": range(2)}) as model:
            group = pm.Data("group", np.array([0, 1, 2, 0]), dims="Obs")
            chol, _, _ = pm.LKJCholeskyCov("L", n=2, eta=2.0, sd_dist=pm.HalfNormal.dist(1.5))
            u = pm.MvNormal("u", mu=np.zeros(2), chol=chol, dims=("Group", "K"))
            pm.Normal("y", u[group, 1], 1.0, observed=np.zeros(4), dims="Obs")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            source = self.num(model)
        self.assertTrue(any("L_corr" in str(w.message) for w in caught))
        self.assertIn("L_stds[i]: positive ~ half_normal(1.5)", source)
        self.assertIn("L_corr_chol: chol_corr[K] ~ lkj_corr_chol(2)", source)
        self.assertIn("L = diag(L_stds) @ L_corr_chol", source)
        self.assertIn("u[g]: real[K] ~ mv_normal_chol(zeros(K), L)", source)

    def test_position_and_name_alignment_must_agree(self) -> None:
        with pm.Model(coords={"A": range(2), "B": range(2)}) as model:
            a = pm.Normal("a", 0, 1, dims="A")
            pm.Normal("b", a, 1, dims="B")
        with self.assertRaisesRegex(NotImplementedError, "by name"):
            from_pymc(model)


if __name__ == "__main__":
    unittest.main()

"""The model that `from_pymc()` emits must have the density of the model it reads (#193)."""

from __future__ import annotations

import json
import unittest
import warnings
from typing import Any

from numenomics.import_pymc import (
    _CONSTANT_FNS,
    _CONSTANT_OPS,
    _UNARY_FNS,
    PyMcData,
    PyMcDeterministic,
    PyMcExpr,
    PyMcModel,
    PyMcPotential,
    PyMcRV,
    from_pymc,
)
from numenomics.ppl import Expr, Normal, _find_cli_binary, _native_module, exp

try:
    import numpy as np
    import pymc as pm
    import pytensor.tensor as pt
    from pymc.distributions.transforms import Interval, ordered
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


class TestConstants(unittest.TestCase):
    def test_ieee_results(self) -> None:
        inf = float("inf")
        cases = {
            "softplus": [(1000, 1000.0), (800.0, 800.0), (-1000, 0.0), (0, 0.6931471805599453)],
            "sigmoid": [(1000, 1.0), (-1000, 0.0), (0, 0.5), (-700, 9.859676543759770e-305)],
            "logit": [(0.5, 0.0), (0, -inf), (1, inf)],
            "exp": [(1000, inf), (-1000, 0.0)],
            "expm1": [(1000, inf), (-1000, -1.0)],
            "log": [(0, -inf), (1, 0.0)],
            "log1p": [(-1, -inf), (0, 0.0)],
        }
        for name, points in cases.items():
            for arg, want in points:
                with self.subTest(name=name, arg=arg):
                    got = _CONSTANT_FNS[name](arg)
                    self.assertTrue(got == want or abs(got - want) <= 1e-12 * abs(want), got)


    def test_overflowing_power_keeps_its_sign(self) -> None:
        inf = float("inf")
        cases = [
            (-1e200, 2, inf),
            (-1e200, 3, -inf),
            (-1e200, 3.0, -inf),
            (1e200, 3, inf),
            (0.0, -1, inf),
            (-0.0, -3, -inf),
            (-0.0, -2, inf),
            (-1e200, -3, 0.0),
            (-2, 3, -8),
        ]
        for base, exponent, want in cases:
            with self.subTest(base=base, exponent=exponent):
                self.assertEqual(_CONSTANT_OPS["pow"](base, exponent), want)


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

    def test_only_a_proven_cholesky_factor_is_used_as_one(self) -> None:
        def scaled(prior: str) -> PyMcModel:
            model = self.slopes(mu=0, chol=E("diag", ("t",)) @ E("ref", name="chol"))
            model.free_RVs.insert(0, PyMcRV("t", prior, 1.0, dims="Coef"))
            if prior == "Normal":
                model.free_RVs[0].params = (0.0, 1.0)
            return model

        self.assertIn("mv_normal_chol(zeros(Coef), diag(t) @ chol)", self.num(scaled("HalfNormal")))
        with self.assertRaisesRegex(NotImplementedError, "positive diagonal"):
            from_pymc(scaled("Normal"))
        matrix = PyMcData("A", "real", dims=("Coef", "Coef"))
        model = self.slopes(mu=0, chol="A")
        model.data_vars.append(matrix)
        with self.assertRaisesRegex(NotImplementedError, "lower triangular"):
            from_pymc(model)

    def test_errors(self) -> None:
        with self.assertRaisesRegex(ValueError, "pass it as `chol=`"):
            from_pymc(self.slopes(mu=0, cov="chol"))
        with self.assertRaisesRegex(ValueError, "n=2 but dim 'Group' has size 5"):
            from_pymc(self.slopes(mu=0, chol="chol", coef="Group"))


class TestNothingIsDropped(ModelTestCase):
    def test_every_function_of_a_constant_can_be_evaluated(self) -> None:
        self.assertEqual({*_CONSTANT_FNS}, {*_UNARY_FNS.values()} - {"softmax"})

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

        cases = [
            (model(PyMcRV("a", "Normal", "nope", 1)), ValueError, "'nope'"),
            (model(PyMcRV("a", "Normal", 0, 1, dims="Nope")), ValueError, "'Nope'"),
            (model(PyMcRV("a", "Normal", 0, 1, foo=2)), TypeError, "foo"),
            (model(PyMcRV("a", "Gamma", 2)), TypeError, "beta"),
            (model(PyMcRV("a", "SkewNormal", 0, 1, 2)), NotImplementedError, "SkewNormal"),
            (model(PyMcRV("a", "Normal", E("erf", ("x",)), 1)), NotImplementedError, "erf"),
            (model(PyMcRV("a", "Normal", "x", 1, dims="K")), ValueError, "dims"),
            (model(PyMcRV("a", "Poisson", 0)), ValueError, "strict interior"),
            (model(PyMcRV("a", "NegativeBinomial", 0, 1)), ValueError, "strict interior"),
            (model(PyMcRV("a", "Bernoulli", 1)), ValueError, "strict interior"),
            (model(PyMcRV("a", "Binomial", 3, 0.0)), ValueError, "strict interior"),
            (model(PyMcRV("a", "Pareto", alpha=0.0, m=1.0)), ValueError, "strictly positive"),
            (model(PyMcRV("a", "Pareto", alpha=1.5, m=0.0)), ValueError, "strictly positive"),
            (model(PyMcRV("a", "Categorical", 0.5)), ValueError, "named dim"),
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

    def assert_not_translated(
        self, build: Any, error: type[Exception], message: str, logp: float | None = None, **point: Any
    ) -> None:
        """`from_pymc()` must reject the model of `build()`, whose PyMC log density is `logp`."""
        with pm.Model(coords={"K": range(2), "J": range(2), "Obs": range(3)}) as model:
            build()
        if logp is not None:
            point = {k: np.asarray(v, dtype=float) for k, v in point.items()}
            self.assertAlmostEqual(float(model.compile_logp()(point)), logp, places=5)
        with self.assertRaisesRegex(error, message):
            from_pymc(model)

    def test_general_matrix_is_not_a_cholesky_factor(self) -> None:
        def gram(**kwargs: Any) -> None:
            matrix = pm.Data("A", np.array([[1.0, 1.0], [0.0, 1.0]]), dims=("K", "K"))
            cov = {"cov": matrix @ matrix.T} if kwargs["cov"] else {"chol": matrix}
            pm.MvNormal("u", mu=np.zeros(2), dims="K", **cov)

        u = [0.0, 1.0]
        message = "lower triangular"
        # `mv_normal_chol(0, A)` would give -2.337877.
        self.assert_not_translated(
            lambda: gram(cov=True), NotImplementedError, message, -2.837877, u=u
        )
        self.assert_not_translated(lambda: gram(cov=False), NotImplementedError, message)

        def signed_scales() -> None:
            chol, _, _ = pm.LKJCholeskyCov("L", n=2, eta=2.0, sd_dist=pm.HalfNormal.dist(1.0))
            scales = pm.Normal("t", 0, 1, dims="K")
            pm.MvNormal("u", mu=np.zeros(2), chol=pt.diag(scales) @ chol, dims="K")

        self.assert_not_translated(signed_scales, NotImplementedError, "positive diagonal")

    def test_casts_that_change_the_value(self) -> None:
        def cast(dtype: str) -> None:
            x = pm.Normal("x", 0, 1)
            pm.Normal("y", pt.cast(x, dtype), 1)

        std = -0.9189385
        # The mean is 1, not 1.5.
        logp = 2 * std - 0.5 * 1.5**2 - 0.5 * (1.5 - 1) ** 2
        self.assert_not_translated(
            lambda: cast("int64"), NotImplementedError, "cast", logp, x=1.5, y=1.5
        )
        self.assert_not_translated(lambda: cast("bool"), NotImplementedError, "cast")

        def narrow() -> None:
            group = pm.Data("group", np.array([0, 1, 300]), dims="Obs")
            pm.Normal("y", pt.cast(group, "int8"), 1, dims="Obs")

        self.assert_not_translated(narrow, NotImplementedError, "cast")

        def observed() -> None:
            x = pm.Data("x", np.array([0.5, 1.5, 2.5]), dims="Obs")
            pm.Poisson("y", 2.0, observed=x, dims="Obs")

        self.assert_not_translated(observed, NotImplementedError, "cast")

    def test_single_precision_rounding(self) -> None:
        def mean(build: Any) -> None:
            pm.Normal("y", build(pm.Normal("x", 0, 1)), 1)

        logp = 2 * -0.9189385
        # The mean is 0 in single precision, not 0.5.
        self.assert_not_translated(
            lambda: mean(lambda x: pt.cast(x + 100000000.5, "float32") - 100000000.0),
            NotImplementedError,
            "float32",
            logp,
            x=0.0,
            y=0.0,
        )
        for build in (
            lambda x: pt.cast(x, "float32").astype("float64"),
            lambda x: x + (pt.as_tensor(np.float32(16777216)) + np.float32(1)),
        ):
            with self.subTest(build=build):
                self.assert_not_translated(lambda: mean(build), NotImplementedError, "float32")

        # The cast of a constant is computed.
        with pm.Model() as model:
            mean(lambda x: x + (pt.cast(pt.as_tensor(100000000.5), "float32") - 100000000.0))
        got = model.compile_logp()({"x": np.array(0.0), "y": np.array(0.0)})
        self.assertAlmostEqual(float(got), logp, places=5)
        self.assertRegex(self.num(model), r"y ~ normal\(x \+ \(100000000 - 100000000\), 1\)")

    def test_integer_power(self) -> None:
        def power(exponent: int) -> None:
            n = pm.Data("n", np.array([2, 4, 8]), dims="Obs")
            pm.Normal("y", n**exponent, 1, observed=np.zeros(3), dims="Obs")

        # PyTensor rounds `n ** -1` to 0.
        self.assert_not_translated(lambda: power(-1), NotImplementedError, "power", 3 * -0.9189385)
        for base in (1, 2):
            with self.subTest(base=base):
                self.assert_not_translated(
                    lambda: pm.Normal("y", pt.as_tensor(np.int32(base)) ** -1, 1),
                    NotImplementedError,
                    "negative integer power",
                )
        with pm.Model(coords={"Obs": range(3)}) as model:
            power(2)
        self.assertIn("normal(n[i] ^ 2, 1)", self.num(model))

    def test_constants_do_not_overflow(self) -> None:
        with pm.Model(coords={"Obs": range(3)}) as model:
            pm.Poisson("y", mu=pt.softplus(1000.0), observed=np.ones(3, int), dims="Obs")
        logp = float(model.compile_logp()({}))
        self.assertAlmostEqual(logp, 3 * (float(np.log(1000.0)) - 1000.0), places=5)
        self.assertIn("poisson(softplus(1000))", self.num(model))

    def test_product_with_an_added_axis(self) -> None:
        def product(build: Any) -> None:
            x = pm.Normal("x", 0, 1, dims="K")
            z = pm.Normal("z", 0, 1, dims=("K", "J"))
            pm.Deterministic("d", build(x, z))

        for case, build in enumerate(
            [
                lambda x, z: x[None, :] @ z,
                lambda x, z: pt.dot(x[None, :], z),
                lambda x, z: pt.dot(z.T, x[:, None]),
                lambda x, z: x[None, :] @ x[:, None],
                lambda x, z: x[:, None] @ x[None, :],
            ]
        ):
            with self.subTest(case=case):
                self.assert_not_translated(
                    lambda: product(build), NotImplementedError, "unnamed axis|transposed"
                )
        with pm.Model(coords={"K": range(2), "J": range(2)}) as model:
            product(lambda x, z: pt.dot(x, z) + x @ x)
        self.assertIn("emit d = x @ z + x @ x", self.num(model))

    def test_squeeze_of_a_named_axis(self) -> None:
        def squeeze(build: Any) -> None:
            x = pm.Normal("x", 0, 1, shape=(1,), dims="One")
            pm.Normal("y", build(x), 1, dims="One")

        for build in (lambda x: x[:, None].squeeze(axis=0), lambda x: x.squeeze(axis=0)):
            with self.assertRaisesRegex(NotImplementedError, "named"):
                with pm.Model(coords={"One": range(1)}) as model:
                    squeeze(build)
                from_pymc(model)

    def test_casts_that_keep_the_value(self) -> None:
        with pm.Model(coords={"Obs": range(3)}) as model:
            n = pm.Data("n", np.arange(3), dims="Obs")
            b = pm.Normal("b", 0, 1)
            mean = pt.cast(b, "float64") * pt.cast(n, "int64").astype("float64")
            pm.Normal("y", mean, 1, observed=np.zeros(3), dims="Obs")
        self.assertIn("observe y[i] ~ normal(b * n[i], 1)", self.num(model))

    def test_softmax_axis(self) -> None:
        def choice(axis: int | None) -> None:
            x = pm.Data("X", np.log([[24.0, 2.0], [6.0, 8.0]]), dims=("J", "K"))
            pm.Categorical("y", p=pm.math.softmax(x, axis=axis), observed=[0, 1], dims="J")

        # Over the last axis the log density is -0.639658.
        self.assert_not_translated(lambda: choice(0), NotImplementedError, "axis", -0.446287)
        self.assert_not_translated(lambda: choice(None), NotImplementedError, "axis")

        def unnamed_axis() -> None:
            x = pm.Normal("x", 0, 1, dims="Obs")
            pm.Deterministic("d", pm.math.softmax(x[:, None], axis=-1)[:, 0], dims="Obs")

        self.assert_not_translated(unnamed_axis, NotImplementedError, "unnamed axis")
        with pm.Model(coords={"J": range(2), "K": range(2)}) as model:
            choice(-1)
        self.assertIn("observe y[i] ~ categorical_logit(X[i])", self.num(model))

    def test_sum_over_an_unnamed_axis(self) -> None:
        def product() -> None:
            x = pm.Normal("x", 0, 1, dims="Obs")
            pm.Normal("y", (x[:, None] * x[:, None]).sum(axis=-1), 1, dims="Obs")

        self.assert_not_translated(product, NotImplementedError, "unnamed axis")

    def test_lkj_parts_are_found_by_graph_not_by_name(self) -> None:
        def packed() -> Any:
            sd_dist = pm.Exponential.dist(1.0)
            return pm.LKJCholeskyCov("L", n=2, eta=2.0, sd_dist=sd_dist, compute_corr=False)

        def use(chol: Any) -> None:
            pm.MvNormal("u", mu=np.zeros(2), chol=chol, dims="K")

        def unrelated_stds() -> None:
            use(pm.math.expand_packed_triangular(2, packed()))
            m = pm.Normal("m", 0, 1, dims="K")
            pm.Normal("z", pm.Deterministic("L_stds", 3 * m, dims="K"), 1, dims="K")

        def upper() -> None:
            use(pm.math.expand_packed_triangular(2, packed(), lower=False))

        def swapped() -> None:
            rows, cols = np.array([0, 1, 1]), np.array([0, 1, 0])
            use(pt.set_subtensor(pt.zeros((2, 2))[rows, cols], packed()))

        def nonzero_base() -> None:
            use(pt.set_subtensor(pt.ones((2, 2))[np.tril_indices(2)], packed()))

        def integer_base() -> None:  # truncates the factor
            base = pt.zeros((2, 2), dtype="int32")
            use(pt.set_subtensor(base[np.tril_indices(2)], packed()))

        self.assert_not_translated(unrelated_stds, ValueError, "'L_stds'.*rename")
        for build in (upper, swapped, nonzero_base, integer_base):
            with self.subTest(build=build.__name__):
                self.assert_not_translated(build, NotImplementedError, "Subtensor")

        with pm.Model(coords={"K": range(2)}) as model:
            use(pm.math.expand_packed_triangular(2, packed()))
            m = pm.Normal("m", 0, 1, dims="K")
            pm.Normal("z", pm.Deterministic("L_corr", 3 * m, dims="K"), 1, dims="K")
        self.assertIn("z[i] ~ normal(L_corr[i], 1)", self.num(model))

    def test_lkj_scales_without_a_name(self) -> None:
        with pm.Model(coords={"K": range(2)}) as model:
            chol, _, stds = pm.LKJCholeskyCov(
                "L", n=2, eta=2.0, sd_dist=pm.Exponential.dist(1.0), store_in_trace=False
            )
            pm.MvNormal("u", mu=pm.Deterministic("v", 2 * stds, dims="K"), chol=chol, dims="K")
        source = self.num(model)
        self.assertLess(source.index("L_stds[i]: positive"), source.index("v = 2 * L_stds"))

    def test_index_of_an_added_axis(self) -> None:
        def build(index: Any) -> None:
            x = pm.Normal("x", 0, 1, dims="K")
            pm.Normal("y", index(x), 1, dims="K")

        # The mean of `y` is `x`, not `x[0]`.
        logp = 4 * -0.9189385 - 0.5 * (1.0 + 4.0)
        cases = [
            lambda x: x[None, :][0],
            lambda x: x[:, None][:, 0],
            lambda x: pm.Deterministic("d", x[None, :])[0],
            lambda x: x[None, :][np.zeros(2, int), pm.Data("k", np.arange(2), dims="K")],
        ]
        for case, index in enumerate(cases):
            with self.subTest(case=case):
                self.assert_not_translated(
                    lambda: build(index),
                    NotImplementedError,
                    "unnamed axis|constant index array",
                    logp,
                    x=[1.0, 2.0],
                    y=[1.0, 2.0],
                )

    def test_boundary_constants(self) -> None:
        zeros, ones, message = np.zeros(3, int), np.ones(3, int), "strict interior"
        cases = [
            lambda: pm.Poisson("y", mu=0, observed=zeros, dims="Obs"),
            lambda: pm.NegativeBinomial("y", mu=0.0, alpha=1.0, observed=zeros, dims="Obs"),
            lambda: pm.Bernoulli("y", p=1, observed=ones, dims="Obs"),
            lambda: pm.Bernoulli("y", p=0.0, observed=zeros, dims="Obs"),
            lambda: pm.Bernoulli("y", p=pt.as_tensor(1.0) - 0.0, observed=ones, dims="Obs"),
            lambda: pm.Binomial("y", n=1, p=1.0, observed=ones, dims="Obs"),
            lambda: pm.Bernoulli("y", p=pt.sin(0.0), observed=zeros, dims="Obs"),
            lambda: pm.Bernoulli("y", p=pt.cos(0.0), observed=ones, dims="Obs"),
            lambda: pm.Bernoulli("y", p=pm.math.logit(0.5), observed=zeros, dims="Obs"),
            lambda: pm.Bernoulli(
                "y", p=1 + 1 / (pt.as_tensor(-1e200) ** 2), observed=ones, dims="Obs"
            ),
            lambda: pm.Bernoulli(
                "y", p=1 + 1 / (pt.as_tensor(-1e200) ** 3), observed=ones, dims="Obs"
            ),
            lambda: pm.Bernoulli(
                "y", p=pt.cast(pt.as_tensor(1.0) - 1e-12, "float32"), observed=ones, dims="Obs"
            ),
        ]
        for case, build in enumerate(cases):
            with self.subTest(case=case):
                # PyMC >= 5.28 returns -inf for NegativeBinomial(mu=0) (older PyMC returned 0.0).
                expected_logp = None if case == 1 else 0.0
                self.assert_not_translated(build, ValueError, message, expected_logp)

    def test_nonuniform_constant_array_boundary_constants(self) -> None:
        # Regression (Bug 5): lifted nonuniform constant parameter arrays must also
        # enforce `.num`'s strict interior support on every element.
        self.assert_not_translated(
            lambda: pm.Bernoulli("y", p=np.array([0.0, 0.5]), observed=np.array([0, 1]), dims="K"),
            ValueError,
            "strict interior",
        )
        self.assert_not_translated(
            lambda: pm.Poisson("y", mu=np.array([0.0, 2.0]), observed=np.array([0, 1]), dims="K"),
            ValueError,
            "strict interior",
        )

    def test_constant_probability_vector(self) -> None:
        def constant() -> None:
            pm.Categorical("y", p=[0.5, 0.5], observed=[0, 1, 0], dims="Obs")

        self.assert_not_translated(constant, ValueError, "named dim", 3 * float(np.log(0.5)))
        with pm.Model(coords={"K": range(2), "Obs": range(3)}) as model:
            p = pm.Data("p", np.array([0.5, 0.5]), dims="K")
            pm.Categorical("y", p=p, observed=[0, 1, 0], dims="Obs")
        self.assertIn("observe y[i] ~ categorical(p)", self.num(model))

    def test_transform_that_restricts_the_support(self) -> None:
        self.assert_not_translated(
            lambda: pm.Normal("x", 0, 1, dims="K", transform=ordered, initval=[0.0, 1.0]),
            NotImplementedError,
            "transform Ordered",
        )

        def upper_from_model() -> None:
            upper = pm.Exponential("upper", 1.0)
            half = Interval(bounds_fn=lambda *args: (args[-2], args[-1] * 0.5))
            pm.Uniform("x", 0, upper, default_transform=half)

        middle = Interval(lower=0.25, upper=0.75)
        # The log Jacobian of (0.25, 0.75) at its midpoint, not the one of (0, 1).
        self.assert_not_translated(
            lambda: pm.Uniform("x", 0, 1, default_transform=middle),
            NotImplementedError,
            "transform Interval",
            float(np.log(0.125)),
            x_interval__=0.0,
        )
        self.assert_not_translated(upper_from_model, NotImplementedError, "transform Interval")

    def test_default_transforms_are_accepted(self) -> None:
        with pm.Model(coords={"K": range(2)}) as model:
            upper = pm.Exponential("upper", 1.0)
            pm.Uniform("a", 0, upper)
            pm.Uniform("b", 0, 1, default_transform=Interval(lower=0, upper=1))
            pm.Truncated("c", pm.Normal.dist(0, 1), lower=-1.0, upper=upper)
            pm.Dirichlet("d", np.ones(2), dims="K")
            pm.Beta("e", 2, 2)
        source = self.num(model)
        self.assertIn("a: interval(0, upper) ~ uniform(0, upper)", source)
        self.assertIn("b: unit ~ uniform(0, 1)", source)


class TestPotentialParetoAndOps(ModelTestCase):
    def test_duck_typed_potential_scalar_array_and_transitive_scope(self) -> None:
        a = PyMcRV("a", "Normal", 0.0, 1.0)
        b = PyMcRV("b", "Exponential", 1.0)
        d = PyMcDeterministic("d", a + b)
        p_scalar = PyMcPotential("p_scalar", -0.5 * (d**2))
        p_array = PyMcPotential("p_array", a * X)
        model = PyMcModel(
            name="pot_demo",
            coords={"Obs": 4},
            data=[X],
            rvs=[a, b, d, p_scalar, p_array],
        )
        source = self.num(model)
        self.assertIn("d = a + b", source)
        self.assertIn("potential(a, b) += -0.5 * d ^ 2", source)
        self.assertIn("plate i in Obs {\n        potential(a) += a * x[i]\n    }", source)

    def test_duck_typed_pareto_parameter_order_and_lower_support(self) -> None:
        # PyMC signature is Pareto(alpha, m); `.num` signature is pareto(m, alpha) with lower(m).
        model_pos = PyMcModel(
            name="pareto_pos",
            rvs=[PyMcRV("kappa", "Pareto", 1.5, 2.5)],
        )
        src_pos = self.num(model_pos)
        self.assertIn("kappa: lower(2.5) ~ pareto(2.5, 1.5)", src_pos)

        model_kw = PyMcModel(
            name="pareto_kw",
            rvs=[PyMcRV("kappa", "Pareto", alpha=3.2, m=1.25)],
        )
        src_kw = self.num(model_kw)
        self.assertIn("kappa: lower(1.25) ~ pareto(1.25, 3.2)", src_kw)

    def test_duck_typed_reductions(self) -> None:
        model = PyMcModel(
            name="red_demo",
            coords={"T": 6},
            rvs=[
                PyMcRV("u", "Normal", 0.0, 1.0, dims="T"),
                PyMcDeterministic("u_centered", E("sub", ("u", E("mean", ("u",)))), dims="T"),
                PyMcPotential("p_lse", E("logsumexp", ("u",))),
                PyMcPotential("p_sum", E("sum", ("u",))),
            ],
        )
        source = self.num(model)
        self.assertIn("u_centered = u - mean(u)", source)
        self.assertIn("potential(u) += log_sum_exp(u)", source)
        self.assertIn("potential(u) += sum(u)", source)

    @unittest.skipIf(pm is None, "pymc is not installed")
    def test_live_potential_scalar_and_logsumexp_and_array(self) -> None:
        with pm.Model(coords={"Obs": range(4)}) as model:
            x = pm.Data("x", np.array([1.0, 2.0, 3.0, 4.0]), dims="Obs")
            a = pm.Normal("a", 0.0, 1.0)
            b = pm.Exponential("b", 1.0)
            c = pm.Deterministic("c", a + pt.log(b))
            pm.Potential("quad", -0.25 * c**2)
            pm.Potential("lse", pm.math.logsumexp(a * x - b))
            pm.Potential("lse_expanded", pt.log(pt.sum(pt.exp(a * x - b))))
            u = a * x - b
            m_u = pt.max(u)
            pm.Potential("lse_shifted", m_u + pt.log(pt.sum(pt.exp(u - m_u))))
            pm.Potential("arr", -0.1 * (a - x) ** 2)
        source = self.num(model)
        self.assertIn("c = a + log(b)", source)
        self.assertIn("potential(a, b) += -0.25 * c ^ 2", source)
        self.assertEqual(source.count("potential(a, b) += log_sum_exp(a * x - b)"), 3)
        self.assertIn("potential(a) += -0.1 * (a - x[i]) ^ 2", source)

    @unittest.skipIf(pm is None, "pymc is not installed")
    def test_live_pareto_and_mean_and_cholesky_and_lkj_and_erfcx(self) -> None:
        # 1. Pareto(alpha=1.5, m=2.0) -> lower(2) ~ pareto(2, 1.5)
        with pm.Model() as m_pareto:
            pm.Pareto("kappa", alpha=1.5, m=2.0)
        src_p = self.num(m_pareto)
        self.assertIn("kappa: lower(2) ~ pareto(2, 1.5)", src_p)

        # 2. pt.mean / pt.sum general reductions
        with pm.Model(coords={"T": range(6), "N": range(4)}) as m_mean:
            idx = pm.Data("idx", np.array([0, 1, 2, 3]), dims="N")
            a = pm.Normal("a", 0.0, 1.0, dims="T")
            centered = a - pt.mean(a)
            pm.Poisson("y", mu=pt.exp(centered[idx] + pt.sum(a) * 0.1), observed=np.ones(4, int), dims="N")
        src_m = self.num(m_mean)
        self.assertIn("mean(a)", src_m)
        self.assertIn("sum(a)", src_m)

        # 3. pt.linalg.cholesky(K) inside MvNormal(chol=L) -> mv_normal(mu, K)
        with pm.Model(coords={"N": range(3)}) as m_chol:
            dmat = pm.Data("dmat", np.abs(np.subtract.outer([0.0, 1.0, 2.0], [0.0, 1.0, 2.0])), dims=("N", "N"))
            eye = pm.Data("eye", np.eye(3), dims=("N", "N"))
            amp = pm.LogNormal("amp", 0.0, 0.5)
            K = (amp * amp) * pt.exp(-dmat) + 1e-4 * eye
            L = pt.linalg.cholesky(K)
            pm.MvNormal("f", mu=np.zeros(3), chol=L, dims="N")
        src_c = self.num(m_chol)
        self.assertIn("f: real[N] ~ mv_normal(zeros(N),", src_c)

        # Upper-triangular Cholesky must still be rejected (L @ L.T != K).
        with pm.Model(coords={"N": range(3)}) as m_upper:
            eye = pm.Data("eye", np.eye(3), dims=("N", "N"))
            L_up = pt.linalg.cholesky(eye, lower=False)
            pm.MvNormal("f", mu=np.zeros(3), chol=L_up, dims="N")
        with self.assertRaises(NotImplementedError):
            from_pymc(m_upper)

        # 4. LKJCholeskyCov dim inference without coords + (chol @ z.T).T
        with pm.Model() as m_lkj:
            chol, _, _ = pm.LKJCholeskyCov("chol", n=2, eta=2.0, sd_dist=pm.HalfNormal.dist(1.0), compute_corr=True)
            z = pm.Normal("z", 0.0, 1.0, shape=(4, 2))
            v = pt.dot(chol, z.T).T
            dept = np.array([0, 1, 2, 3, 0, 1])
            pm.Normal("y", mu=v[dept, 0] + v[dept, 1], sigma=1.0, observed=np.zeros(6))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            src_l = self.num(m_lkj)
        self.assertIn("chol_corr_chol: chol_corr[chol_dim] ~ lkj_corr_chol(2)", src_l)
        self.assertIn("(chol @ z[", src_l)

        # 5. Probit Potential via pm.logcdf (Erfcx)
        with pm.Model() as m_probit:
            w = pm.Normal("weights", 0.0, 1.0, shape=3)
            X_mat = np.array([[1.0, -0.5, 0.2], [-0.3, 0.8, 1.1], [0.4, 0.2, -0.9], [0.0, -1.0, 0.5]])
            y_bin = np.array([1.0, 0.0, 1.0, 0.0])
            eta = pt.dot(X_mat, w)
            std_norm = pm.Normal.dist(0.0, 1.0)
            pm.Potential("probit", pt.sum(y_bin * pm.logcdf(std_norm, eta) + (1.0 - y_bin) * pm.logcdf(std_norm, -eta)))
        src_pr = self.num(m_probit)
        self.assertIn("erfcx(", src_pr)
        self.assertIn("potential(weights) +=", src_pr)

        # 6. Random-walk sliced potential (`locs[:-1]`, `locs[1:]`)
        with pm.Model() as m_rw:
            s = pm.LogNormal("s", 0.0, 1.0)
            locs = pm.Normal("locs", 0.0, s, shape=5)
            pm.Potential(
                "rw",
                pt.sum(
                    pm.logp(pm.Normal.dist(mu=locs[:-1], sigma=s), locs[1:])
                    - pm.logp(pm.Normal.dist(mu=0.0, sigma=s), locs[1:])
                ),
            )
        src_rw = self.num(m_rw)
        self.assertIn("potential(s, locs) +=", src_rw)
        self.assertIn("locs[i + 1]", src_rw)
        self.assertIn("locs[i + 0]", src_rw)

    @unittest.skipIf(pm is None, "pymc is not installed")
    def test_live_logp_grad_parity_against_pymc_oracle(self) -> None:
        """Verify exact constrained logp + gradient parity against PyMC when `num_bench` is built."""
        import os
        import subprocess
        import tempfile
        from pathlib import Path

        repo_root = Path(__file__).resolve().parents[3]
        candidates = [
            Path(os.environ["NUM_BENCH_BIN"]) if "NUM_BENCH_BIN" in os.environ else None,
            repo_root / "target" / "release" / "num_bench",
            repo_root / "target" / "debug" / "num_bench",
        ]
        bench = next((p for p in candidates if p is not None and p.is_file()), None)
        if bench is None:
            self.skipTest("num_bench binary not built")

        def flatten_data(ext: dict[str, Any]) -> dict[str, Any]:
            out: dict[str, Any] = {}
            for k, v in ext.items():
                if k == "dims" and isinstance(v, dict):
                    out.update({dk: int(dv) for dk, dv in v.items()})
                else:
                    out[k] = v
            return out

        def probe_num(builder: Any, q: list[float]) -> tuple[float, list[float]]:
            src = builder.export_num()
            data = flatten_data(getattr(builder, "extracted_data", {}))
            with tempfile.TemporaryDirectory() as td:
                nf = Path(td) / "model.num"
                df = Path(td) / "data.json"
                qf = Path(td) / "probes.json"
                nf.write_text(src, encoding="utf-8")
                df.write_text(json.dumps(data), encoding="utf-8")
                qf.write_text(json.dumps([q]), encoding="utf-8")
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
                pr = rep["probes"][0]
                self.assertEqual(pr["status"], "finite", pr)
                return float(pr["logp"]) - float(pr["log_jac"]), [float(g) for g in pr["grad"]]

        # 1. Pareto(alpha=1.5, m=2.0) + Uniform(0, 1) + Beta-Binomial
        def build_baseball(constrained: bool) -> Any:
            kw: dict[str, Any] = {"default_transform": None} if constrained else {}
            with pm.Model(coords={"N": range(3)}) as m:
                n_d = pm.Data("n", np.array([20, 30, 40], dtype=np.int64), dims="N")
                mv = pm.Uniform("m", 0.0, 1.0, **kw)
                kap = pm.Pareto("kappa", alpha=1.5, m=2.0, **kw)
                phi = pm.Beta("phi", alpha=mv * kap, beta=(1.0 - mv) * kap, dims="N", **kw)
                pm.Binomial("hits", n=n_d, p=phi, observed=np.array([5, 10, 15], dtype=np.int64), dims="N")
            return m

        m_imp = build_baseball(False)
        m_ref = build_baseball(True)
        b_imp = from_pymc(m_imp, name="baseball_pareto")
        # Constrained point: m=0.35, kappa=3.5 (lower=2.0 -> u=log(1.5)), phi=[0.25, 0.35, 0.45]
        th_m, th_k, th_p = 0.35, 3.5, np.array([0.25, 0.35, 0.45])
        pt_dict = {"m": th_m, "kappa": th_k, "phi": th_p}
        lp_ref = float(m_ref.compile_logp(jacobian=False)(pt_dict))
        g_ref = np.asarray(m_ref.compile_dlogp(jacobian=False)(pt_dict), dtype=float).reshape(-1)
        u_m = float(np.log(th_m / (1.0 - th_m)))
        u_k = float(np.log(th_k - 2.0))
        u_p = [float(np.log(p / (1.0 - p))) for p in th_p]
        lp_num, g_unc = probe_num(b_imp, [u_m, u_k, *u_p])
        # Pull back unconstrained grad via bijector derivatives:
        # d(m)/d(u_m) = m(1-m), d(kappa)/d(u_k) = kappa - 2.0, d(phi)/d(u_p) = phi(1-phi)
        # Note: num_bench grad includes d(log_jac)/du, so subtract d(log_jac)/du before dividing!
        g_num = np.array(
            [
                (g_unc[0] - (1.0 - 2.0 * th_m)) / (th_m * (1.0 - th_m)),
                (g_unc[1] - 1.0) / (th_k - 2.0),
                *[(g_unc[2 + i] - (1.0 - 2.0 * th_p[i])) / (th_p[i] * (1.0 - th_p[i])) for i in range(3)],
            ]
        )
        self.assertAlmostEqual(lp_num, lp_ref, places=12)
        self.assertTrue(np.allclose(g_num, g_ref, rtol=1e-11, atol=1e-11), (g_num, g_ref))

        # 2. Multi-parameter pm.Potential (LogSumExp + quadratic)
        def build_pot(constrained: bool) -> Any:
            kw: dict[str, Any] = {"default_transform": None} if constrained else {}
            with pm.Model() as m:
                r1 = pm.Exponential("r1", lam=1.0, **kw)
                r2 = pm.Exponential("r2", lam=1.0, **kw)
                c1 = np.array([1.0, 2.0, 3.0, 4.0])
                c2 = np.array([4.0, 3.0, 2.0, 1.0])
                pm.Potential("mix", pm.math.logsumexp(c1 * pt.log(r1) - c2 * r2))
            return m

        mp_imp = build_pot(False)
        mp_ref = build_pot(True)
        bp_imp = from_pymc(mp_imp, name="pot_lse")
        r1_v, r2_v = 1.7, 0.8
        lp_p_ref = float(mp_ref.compile_logp(jacobian=False)({"r1": r1_v, "r2": r2_v}))
        g_p_ref = np.asarray(mp_ref.compile_dlogp(jacobian=False)({"r1": r1_v, "r2": r2_v}), dtype=float).reshape(-1)
        lp_p_num, g_p_unc = probe_num(bp_imp, [float(np.log(r1_v)), float(np.log(r2_v))])
        g_p_num = np.array([(g_p_unc[0] - 1.0) / r1_v, (g_p_unc[1] - 1.0) / r2_v])
        self.assertAlmostEqual(lp_p_num, lp_p_ref, places=12)
        self.assertTrue(np.allclose(g_p_num, g_p_ref, rtol=1e-11, atol=1e-11), (g_p_num, g_p_ref))

        # 3. Probit Potential via pm.logcdf (Erfcx)
        X_pr = np.array([[0.7, -0.4, 0.3], [-1.2, 0.5, 0.9], [0.2, 1.1, -0.8], [-0.5, -0.3, 0.6]])
        y_pr = np.array([1.0, 0.0, 1.0, 0.0])

        def build_probit(constrained: bool) -> Any:
            kw: dict[str, Any] = {"default_transform": None} if constrained else {}
            with pm.Model() as m:
                w = pm.Normal("w", 0.0, 1.0, shape=3, **kw)
                eta = pt.dot(X_pr, w)
                sn = pm.Normal.dist(0.0, 1.0)
                pm.Potential("probit", pt.sum(y_pr * pm.logcdf(sn, eta) + (1.0 - y_pr) * pm.logcdf(sn, -eta)))
            return m

        mpr_imp = build_probit(False)
        mpr_ref = build_probit(True)
        bpr_imp = from_pymc(mpr_imp, name="probit_erfcx")
        w_v = np.array([0.4, -0.7, 0.25])
        lp_pr_ref = float(mpr_ref.compile_logp(jacobian=False)({"w": w_v}))
        g_pr_ref = np.asarray(mpr_ref.compile_dlogp(jacobian=False)({"w": w_v}), dtype=float).reshape(-1)
        lp_pr_num, g_pr_num = probe_num(bpr_imp, w_v.tolist())
        self.assertAlmostEqual(lp_pr_num, lp_pr_ref, places=12)
        self.assertTrue(np.allclose(g_pr_num, g_pr_ref, rtol=1e-11, atol=1e-11), (g_pr_num, g_pr_ref))

    def test_opaque_expr_in_potential_requires_explicit_deps(self) -> None:
        from numenomics import Expr

        # Raw opaque Expr without explicit deps MUST be rejected (never emit `potential()`).
        m_missing = PyMcModel(
            name="raw_pot_missing",
            free_RVs=[PyMcRV("theta", "Normal", 0.0, 1.0)],
            potentials=[PyMcPotential("p", Expr("-theta * theta"))],
        )
        with self.assertRaisesRegex(ValueError, "opaque `Expr`"):
            from_pymc(m_missing)

        # Empty explicit deps on raw Expr MUST also be rejected.
        m_empty = PyMcModel(
            name="raw_pot_empty",
            free_RVs=[PyMcRV("theta", "Normal", 0.0, 1.0)],
            potentials=[PyMcPotential("p", Expr("-theta * theta"), deps=())],
        )
        with self.assertRaisesRegex(ValueError, "opaque `Expr`"):
            from_pymc(m_empty)

        # Unknown explicit dep MUST be rejected.
        m_unknown = PyMcModel(
            name="raw_pot_unknown",
            free_RVs=[PyMcRV("theta", "Normal", 0.0, 1.0)],
            potentials=[PyMcPotential("p", Expr("-theta * theta"), deps=("nonexistent",))],
        )
        with self.assertRaisesRegex(ValueError, "explicit dep"):
            from_pymc(m_unknown)

        # Raw Expr nested inside PyMcExpr or hidden behind a Deterministic MUST be rejected.
        m_nested = PyMcModel(
            name="raw_pot_nested",
            free_RVs=[PyMcRV("theta", "Normal", 0.0, 1.0)],
            potentials=[PyMcPotential("p", -0.5 * Expr("theta * theta"))],
        )
        with self.assertRaisesRegex(ValueError, "opaque `Expr`"):
            from_pymc(m_nested)

        m_det = PyMcModel(
            name="raw_pot_det",
            free_RVs=[PyMcRV("theta", "Normal", 0.0, 1.0)],
            deterministics=[PyMcDeterministic("d", Expr("-theta * theta"))],
            potentials=[PyMcPotential("p", "d")],
        )
        with self.assertRaisesRegex(ValueError, "opaque `Expr`"):
            from_pymc(m_det)

        # Explicit valid deps compiles cleanly with the declared parameter scope.
        m_ok = PyMcModel(
            name="raw_pot_ok",
            free_RVs=[PyMcRV("theta", "Normal", 0.0, 1.0)],
            potentials=[PyMcPotential("p", Expr("-theta * theta"), deps=("theta",))],
        )
        src_ok = self.num(m_ok)
        self.assertIn("potential(theta) += -theta * theta", src_ok)

        m_det_ok = PyMcModel(
            name="raw_pot_det_ok",
            free_RVs=[PyMcRV("theta", "Normal", 0.0, 1.0)],
            deterministics=[PyMcDeterministic("d", Expr("-theta * theta"))],
            potentials=[PyMcPotential("p", "d", deps=("theta",))],
        )
        src_det_ok = self.num(m_det_ok)
        self.assertIn("potential(theta) += d", src_det_ok)

    def test_constant_erfcx_exact_overflow_threshold(self) -> None:
        import math

        from numenomics.import_pymc import _constant_erfcx

        # Negative values above the IEEE-754 overflow threshold (~-26.6287) must stay finite and exact.
        for x in (-26.1, -26.5, -26.62):
            val = _constant_erfcx(x)
            self.assertTrue(math.isfinite(val), f"expected finite erfcx({x}), got {val}")
            expected = 2.0 * math.exp(x * x)
            self.assertLess(abs(val - expected) / expected, 1e-14)
        # Past IEEE-754 overflow threshold must overflow cleanly to +inf.
        self.assertEqual(_constant_erfcx(-26.63), math.inf)
        self.assertEqual(_constant_erfcx(-27.0), math.inf)
        self.assertEqual(_constant_erfcx(-math.inf), math.inf)
        self.assertEqual(_constant_erfcx(math.inf), 0.0)
        self.assertTrue(math.isnan(_constant_erfcx(math.nan)))
        self.assertAlmostEqual(_constant_erfcx(0.0), 1.0, places=15)
        try:
            from scipy.special import erfcx as scipy_erfcx
        except ImportError:
            scipy_erfcx = None
        if scipy_erfcx is not None:
            for x in (-26.1, -5.0, -0.5, 0.5, 10.0, 30.0, 100.0):
                ref = float(scipy_erfcx(x))
                got = _constant_erfcx(x)
                self.assertLess(abs(got - ref) / max(abs(ref), 1e-300), 1e-13, (x, got, ref))

    @staticmethod
    def _find_num_bench() -> Any:
        import os
        from pathlib import Path

        repo_root = Path(__file__).resolve().parents[3]
        candidates = [
            Path(os.environ["NUM_BENCH_BIN"]) if "NUM_BENCH_BIN" in os.environ else None,
            repo_root / "target" / "release" / "num_bench",
            repo_root / "target" / "debug" / "num_bench",
        ]
        return next((p for p in candidates if p is not None and p.is_file()), None)

    @staticmethod
    def _flatten_extracted_data(ext: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in ext.items():
            if k == "dims" and isinstance(v, dict):
                out.update({dk: int(dv) for dk, dv in v.items()})
            else:
                out[k] = v
        return out

    def _probe_num_bench(self, bench: Any, builder: Any, q: list[float]) -> tuple[float, list[float]]:
        import subprocess
        import tempfile
        from pathlib import Path

        src = builder.export_num()
        data = self._flatten_extracted_data(getattr(builder, "extracted_data", {}))
        with tempfile.TemporaryDirectory() as td:
            nf, df, qf = Path(td) / "m.num", Path(td) / "d.json", Path(td) / "q.json"
            nf.write_text(src, encoding="utf-8")
            df.write_text(json.dumps(data), encoding="utf-8")
            qf.write_text(json.dumps([q]), encoding="utf-8")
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
            return float(pr["logp"]) - float(pr["log_jac"]), [float(g) for g in pr["grad"]]

    def test_plated_dynamic_bounds_for_pareto_and_uniform(self) -> None:
        # Duck-typed varying bounds m[i], lower[i], upper[i] must be rejected cleanly.
        m_var_pareto = PyMcModel(
            name="varying_pareto_m",
            coords={"N": range(3)},
            data_vars=[PyMcData("m_vec", dims="N")],
            free_RVs=[PyMcRV("x", "Pareto", alpha=2.5, m="m_vec", dims="N")],
        )
        with self.assertRaisesRegex(NotImplementedError, "scalar lower bound"):
            from_pymc(m_var_pareto)

        m_var_unif_lo = PyMcModel(
            name="varying_unif_lo",
            coords={"N": range(3)},
            data_vars=[PyMcData("lo_vec", dims="N")],
            free_RVs=[PyMcRV("u", "Uniform", lower="lo_vec", upper=5.0, dims="N")],
        )
        with self.assertRaisesRegex(NotImplementedError, "scalar bounds"):
            from_pymc(m_var_unif_lo)

        m_var_unif_hi = PyMcModel(
            name="varying_unif_hi",
            coords={"N": range(3)},
            data_vars=[PyMcData("hi_vec", dims="N")],
            free_RVs=[PyMcRV("u", "Uniform", lower=0.0, upper="hi_vec", dims="N")],
        )
        with self.assertRaisesRegex(NotImplementedError, "scalar bounds"):
            from_pymc(m_var_unif_hi)

        if pm is None:
            return
        bench = self._find_num_bench()

        with pm.Model(coords={"N": range(3)}) as m_live_var:
            m_vec = pm.Data("m_vec", np.array([1.0, 2.0, 3.0]), dims="N")
            pm.Pareto("x", alpha=2.5, m=m_vec, dims="N")
        with self.assertRaisesRegex(NotImplementedError, "scalar lower bound"):
            from_pymc(m_live_var)

        with pm.Model(coords={"N": range(3)}) as m_live_unif_var:
            lo_vec = pm.Data("lo_vec", np.array([-1.0, 0.0, 1.0]), dims="N")
            hi_vec = pm.Data("hi_vec", np.array([2.0, 3.0, 4.0]), dims="N")
            pm.Uniform("u", lower=lo_vec, upper=hi_vec, dims="N")
        with self.assertRaisesRegex(NotImplementedError, "scalar bounds"):
            from_pymc(m_live_unif_var)

        def build_scalar_bound_plated(constrained: bool) -> Any:
            kw: dict[str, Any] = {"default_transform": None} if constrained else {}
            with pm.Model(coords={"N": range(3)}) as m:
                m_lo = pm.Exponential("m_lo", lam=1.0, **kw)
                pm.Pareto("x", alpha=2.5, m=m_lo, dims="N", **kw)
                pm.Uniform("u", lower=-1.5, upper=3.5, dims="N", **kw)
            return m

        m_ok = build_scalar_bound_plated(False)
        src_ok = self.num(m_ok)
        self.assertIn("lower(m_lo)", src_ok)
        self.assertIn("interval(-1.5, 3.5)", src_ok)

        if bench is not None:
            b_ok = from_pymc(m_ok, name="plated_scalar_bounds")
            m_ref = build_scalar_bound_plated(True)
            m_lo_v = 1.4
            x_v = np.array([2.1, 3.0, 4.5])
            u_v = np.array([-0.2, 0.8, 2.3])
            lp_ref = float(m_ref.compile_logp(jacobian=False)({"m_lo": m_lo_v, "x": x_v, "u": u_v}))
            q = [
                float(np.log(m_lo_v)),
                *[float(np.log(xv - m_lo_v)) for xv in x_v],
                *[float(np.log((uv + 1.5) / (3.5 - uv))) for uv in u_v],
            ]
            lp_num, _ = self._probe_num_bench(bench, b_ok, q)
            self.assertAlmostEqual(lp_num, lp_ref, places=12)

    @unittest.skipIf(pm is None, "pymc is not installed")
    def test_potential_array_multiplicity_and_nested_slices_live_parity(self) -> None:
        bench = self._find_num_bench()

        # 1. Potential array multiplicity: `-theta**2 * np.ones(10)` MUST emit 10x penalty.
        def build_mult(shape: tuple[int, ...], constrained: bool) -> Any:
            kw: dict[str, Any] = {"default_transform": None} if constrained else {}
            with pm.Model() as m:
                theta = pm.Normal("theta", 0.0, 1.0, **kw)
                pm.Potential("p", -(theta**2) * np.ones(shape))
            return m

        for shape in ((10,), (2, 5)):
            m_imp = build_mult(shape, False)
            m_ref = build_mult(shape, True)
            src_mult = self.num(m_imp)
            self.assertIn("10", src_mult)
            if bench is not None:
                b_imp = from_pymc(m_imp, name="pot_mult")
                th = 1.35
                lp_ref = float(m_ref.compile_logp(jacobian=False)({"theta": th}))
                g_ref = np.asarray(m_ref.compile_dlogp(jacobian=False)({"theta": th}), dtype=float).reshape(-1)
                lp_num, g_num = self._probe_num_bench(bench, b_imp, [th])
                self.assertAlmostEqual(lp_num, lp_ref, places=12)
                self.assertTrue(np.allclose(g_num, g_ref, rtol=1e-11, atol=1e-11), (g_num, g_ref))

        # Empty uniform potential must fail closed.
        with pm.Model() as m_empty_pot:
            theta = pm.Normal("theta", 0.0, 1.0)
            pm.Potential("p_empty", -(theta**2) * np.ones(0))
        with self.assertRaises(NotImplementedError):
            from_pymc(m_empty_pot)

        # 2. Nested same-axis slices: `x[1:][1:][0]` MUST resolve to `x[2]`, NOT `x[1]`.
        def build_nested_idx(constrained: bool) -> Any:
            kw: dict[str, Any] = {"default_transform": None} if constrained else {}
            with pm.Model(coords={"T": range(6)}) as m:
                x = pm.Normal("x", 0.0, 1.0, dims="T", **kw)
                pm.Potential("p_idx", -0.5 * (x[1:][1:][0] ** 2))
            return m

        m_ni = build_nested_idx(False)
        m_ni_ref = build_nested_idx(True)
        src_ni = self.num(m_ni)
        self.assertIn("x[2]", src_ni)
        self.assertNotIn("x[1]", src_ni)
        if bench is not None:
            b_ni = from_pymc(m_ni, name="nested_slice_idx")
            xv = np.array([0.1, -0.4, 1.7, -0.9, 0.3, 0.8])
            lp_ref = float(m_ni_ref.compile_logp(jacobian=False)({"x": xv}))
            g_ref = np.asarray(m_ni_ref.compile_dlogp(jacobian=False)({"x": xv}), dtype=float).reshape(-1)
            lp_num, g_num = self._probe_num_bench(bench, b_ni, xv.tolist())
            self.assertAlmostEqual(lp_num, lp_ref, places=12)
            self.assertTrue(np.allclose(g_num, g_ref, rtol=1e-11, atol=1e-11), (g_num, g_ref))

        # 3. Nested slice potential `pt.sum((x[1:][1:] - x[:-1][:-1]) ** 2)` matches PyMC exactly.
        def build_nested_pot(constrained: bool) -> Any:
            kw: dict[str, Any] = {"default_transform": None} if constrained else {}
            with pm.Model(coords={"T": range(6)}) as m:
                x = pm.Normal("x", 0.0, 1.0, dims="T", **kw)
                pm.Potential("rw2", -0.5 * pt.sum((x[1:][1:] - x[:-1][:-1]) ** 2))
            return m

        m_np = build_nested_pot(False)
        m_np_ref = build_nested_pot(True)
        src_np = self.num(m_np)
        self.assertNotIn("T_s5", src_np)
        if bench is not None:
            b_np = from_pymc(m_np, name="nested_slice_pot")
            xv = np.array([0.1, -0.4, 1.7, -0.9, 0.3, 0.8])
            lp_ref = float(m_np_ref.compile_logp(jacobian=False)({"x": xv}))
            g_ref = np.asarray(m_np_ref.compile_dlogp(jacobian=False)({"x": xv}), dtype=float).reshape(-1)
            lp_num, g_num = self._probe_num_bench(bench, b_np, xv.tolist())
            self.assertAlmostEqual(lp_num, lp_ref, places=12)
            self.assertTrue(np.allclose(g_num, g_ref, rtol=1e-11, atol=1e-11), (g_num, g_ref))

        # 4. 2D interleaved nested slices `M[1:, :][:, 2:][1:, :][0, 0]` -> `M[2, 2]`.
        with pm.Model(coords={"R": range(5), "C": range(5)}) as m_2d:
            M = pm.Normal("M", 0.0, 1.0, dims=("R", "C"))
            pm.Potential("p2d", -0.5 * (M[1:, :][:, 2:][1:, :][0, 0] ** 2))
        src_2d = self.num(m_2d)
        self.assertIn("M[2, 2]", src_2d)

        # 5. Out-of-bounds and empty composed slices MUST be rejected cleanly.
        with pm.Model(coords={"T": range(4)}) as m_oob_idx:
            x = pm.Normal("x", 0.0, 1.0, dims="T")
            pm.Potential("p_oob", x[1:][1:][2])
        with self.assertRaises(IndexError):
            from_pymc(m_oob_idx)

        with pm.Model(coords={"T": range(4)}) as m_empty_slice:
            x = pm.Normal("x", 0.0, 1.0, dims="T")
            pm.Potential("p_empty_s", pt.sum(x[2:][2:]))
        with self.assertRaises(NotImplementedError):
            from_pymc(m_empty_slice)

        with pm.Model(coords={"T": range(4)}) as m_neg_len:
            x = pm.Normal("x", 0.0, 1.0, dims="T")
            pm.Potential("p_neg_s", pt.sum(x[2:][:-2]))
        with self.assertRaises(NotImplementedError):
            from_pymc(m_neg_len)

        # 6. Mixed scalar + slice indexing on a 2D sliced matrix validates each scalar index
        # against its own sliced axis extent (`M[1:3, 1:3]` has shape 2x2).
        with pm.Model(coords={"R": range(5), "C": range(5)}) as m_mixed_oob_row:
            M = pm.Normal("M", 0.0, 1.0, dims=("R", "C"))
            pm.Potential("p_row_oob", pt.sum(M[1:3, 1:3][2, :]))
        with self.assertRaises(IndexError):
            from_pymc(m_mixed_oob_row)

        with pm.Model(coords={"R": range(5), "C": range(5)}) as m_mixed_oob_col:
            M = pm.Normal("M", 0.0, 1.0, dims=("R", "C"))
            pm.Potential("p_col_oob", pt.sum(M[1:3, 1:3][:, 2]))
        with self.assertRaises(IndexError):
            from_pymc(m_mixed_oob_col)

        def build_mixed_ok(constrained: bool) -> Any:
            kw: dict[str, Any] = {"default_transform": None} if constrained else {}
            with pm.Model(coords={"R": range(5), "C": range(5)}) as m:
                M = pm.Normal("M", 0.0, 1.0, dims=("R", "C"), **kw)
                pm.Potential("p_mixed_ok", -0.5 * pt.sum(M[1:3, 1:3][1, :] ** 2))
            return m

        m_mok = build_mixed_ok(False)
        m_mok_ref = build_mixed_ok(True)
        src_mok = self.num(m_mok)
        self.assertIn("M[2, i + 1]", src_mok)
        if bench is not None:
            b_mok = from_pymc(m_mok, name="mixed_slice_ok")
            Mv = np.arange(25, dtype=float).reshape(5, 5) * 0.1 - 1.0
            lp_ref = float(m_mok_ref.compile_logp(jacobian=False)({"M": Mv}))
            g_ref = np.asarray(m_mok_ref.compile_dlogp(jacobian=False)({"M": Mv}), dtype=float).reshape(-1)
            lp_num, g_num = self._probe_num_bench(bench, b_mok, Mv.reshape(-1).tolist())
            self.assertAlmostEqual(lp_num, lp_ref, places=12)
            self.assertTrue(np.allclose(g_num, g_ref, rtol=1e-11, atol=1e-11), (g_num, g_ref))

        # 7. PyMC 5.x / PyTensor 2.x compatibility: `erfc` + `sqrt(float32(2.0))` (from
        # PyTensor 2.x `autocast_float(2.0)`) and `sqrt(int8(2))` inside `normal_lcdf`.
        def build_pymc5_probit(constrained: bool) -> Any:
            kw: dict[str, Any] = {"default_transform": None} if constrained else {}
            with pm.Model(coords={"N": range(3)}) as m:
                z = pm.Normal("z", 0.0, 1.0, dims="N", **kw)
                sqrt2_f32 = pt.sqrt(pt.as_tensor(np.float32(2.0)))
                lp = pt.switch(
                    pt.lt(z, -1.0),
                    pt.log(pt.erfcx(-z / sqrt2_f32) / 2.0) - pt.sqr(z) / 2.0,
                    pt.log1p(-pt.erfc(z / sqrt2_f32) / 2.0),
                )
                pm.Potential("probit_pymc5", pt.sum(lp))
            return m

        m_p5 = build_pymc5_probit(False)
        m_p5_ref = build_pymc5_probit(True)
        src_p5 = self.num(m_p5)
        self.assertIn("erfcx(", src_p5)
        if bench is not None:
            b_p5 = from_pymc(m_p5, name="pymc5_probit")
            zv = np.array([-2.5, -0.3, 1.4])
            lp_ref = float(m_p5_ref.compile_logp(jacobian=False)({"z": zv}))
            g_ref = np.asarray(m_p5_ref.compile_dlogp(jacobian=False)({"z": zv}), dtype=float).reshape(-1)
            lp_num, g_num = self._probe_num_bench(bench, b_p5, zv.tolist())
            self.assertAlmostEqual(lp_num, lp_ref, places=12)
            self.assertTrue(np.allclose(g_num, g_ref, rtol=1e-11, atol=1e-11), (g_num, g_ref))

        # Explicit float32 cast arithmetic on int8 constants must still be rejected, while
        # implicit narrow-int/autocast-float unary constants (`pt.sqrt(int8(2))`, `pt.sqrt(float32(2.0))`) succeed.
        with pm.Model() as m_explicit_f32:
            z = pm.Normal("z", 0.0, 1.0)
            ratio = pt.cast(pt.as_tensor_variable(np.int8(1)), "float32") / pt.cast(
                pt.as_tensor_variable(np.int8(3)), "float32"
            )
            pm.Potential("p_f32", z * ratio)
        with self.assertRaisesRegex(NotImplementedError, "float32"):
            from_pymc(m_explicit_f32)

        with pm.Model() as m_explicit_unary_cast:
            z = pm.Normal("z", 0.0, 1.0)
            pm.Potential("p_f32_u", z * pt.sqrt(pt.cast(pt.as_tensor_variable(np.int8(2)), "float32")))
        with self.assertRaisesRegex(NotImplementedError, "float32"):
            from_pymc(m_explicit_unary_cast)

        with pm.Model() as m_implicit_i8:
            z = pm.Normal("z", 0.0, 1.0)
            pm.Potential("p_i8", z * pt.sqrt(pt.as_tensor_variable(np.int8(2))))
        self.num(m_implicit_i8)

    @unittest.skipIf(pm is None, "pymc is not installed")
    def test_pytensor_scan_single_multi_carry_reverse_nit_sot_and_hmm_parity(self) -> None:
        import pytensor

        bench = self._find_num_bench()

        # 1. Single-carry + multi-carry + go_backwards=True + nit_sot exact logp/grad parity
        xs_np = np.array([0.4, -1.1, 0.7, 0.2], dtype=np.float64)

        def build_scan_suite(constrained: bool) -> Any:
            kw: dict[str, Any] = {"default_transform": None} if constrained else {}
            with pm.Model(coords={"D": range(2)}) as m:
                s0 = pm.Normal("s0", 0.0, 1.0, **kw)
                v0 = pm.Normal("v0", 0.0, 1.0, dims="D", **kw)
                phi = pm.Normal("phi", 0.0, 1.0, **kw)
                xs_t = pt.as_tensor_variable(xs_np)

                # Single carry + non_sequences
                s_seq, _ = pytensor.scan(
                    fn=lambda x, c, p: p * c + x,
                    sequences=[xs_t],
                    outputs_info=[s0],
                    non_sequences=[phi],
                )
                # Multi-carry (scalar + vector) + nit_sot + go_backwards=True
                (ms_seq, mv_seq, y_seq), _ = pytensor.scan(
                    fn=lambda x, s, v, p: (
                        0.6 * s + x,
                        0.8 * v + p * s + x,
                        s - pt.sum(v),
                    ),
                    sequences=[xs_t],
                    outputs_info=[s0, v0, None],
                    non_sequences=[phi],
                    go_backwards=True,
                )
                pm.Potential(
                    "scan_ll",
                    -0.25
                    * (
                        s_seq[-1] ** 2
                        + pt.sum(s_seq**2)
                        + ms_seq[-1] ** 2
                        + pt.sum(mv_seq[-1] ** 2)
                        + pt.sum(y_seq**2)
                    ),
                )
            return m

        m_sc = build_scan_suite(False)
        m_sc_ref = build_scan_suite(True)
        b_sc = from_pymc(m_sc, name="pymc_scan_suite")
        self.assertTrue(b_sc.check()["ok"])
        aud_sc = b_sc.audit(b_sc.extracted_data)
        self.assertTrue(aud_sc["passed"] and aud_sc["grad_passed"], aud_sc)
        if bench is not None:
            s0_v, v0_v, phi_v = 0.35, np.array([0.6, -0.45]), 0.72
            pt_d = {"s0": s0_v, "v0": v0_v, "phi": phi_v}
            lp_ref = float(m_sc_ref.compile_logp(jacobian=False)(pt_d))
            g_ref = np.asarray(m_sc_ref.compile_dlogp(jacobian=False)(pt_d), dtype=float).reshape(-1)
            lp_num, g_num = self._probe_num_bench(bench, b_sc, [s0_v, *v0_v.tolist(), phi_v])
            self.assertAlmostEqual(lp_num, lp_ref, places=11)
            self.assertTrue(np.allclose(g_num, g_ref, rtol=1e-11, atol=1e-11), (g_num, g_ref))

        # 2. Semi-supervised HMM forward scan (`pytensor.scan` + `Dirichlet` + `logsumexp(axis=0)`)
        K, V = 3, 4
        sup_cats = np.array([0, 1, 2, 1, 0], dtype=np.int64)
        sup_words = np.array([1, 2, 0, 3, 1], dtype=np.int64)
        unsup_words = np.array([2, 0, 3, 1, 2, 0], dtype=np.int64)
        log_pi0 = -float(np.log(K))
        with pm.Model() as m_hmm:
            T_mat = pm.Dirichlet("transition_prob", a=np.ones((K, K)))
            E_mat = pm.Dirichlet("emission_prob", a=np.full((K, V), 0.5))
            pm.Categorical("sup_trans", p=T_mat[sup_cats[:-1]], observed=sup_cats[1:])
            pm.Categorical("sup_emit", p=E_mat[sup_cats], observed=sup_words)
            logT, logE = pt.log(T_mat), pt.log(E_mat)
            init_alpha = log_pi0 + logE[:, unsup_words[0]]
            alphas, _ = pytensor.scan(
                fn=lambda w_t, prev_a, lT, lE: lE[:, w_t] + pm.math.logsumexp(prev_a[:, None] + lT, axis=0),
                sequences=[pt.as_tensor_variable(unsup_words[1:])],
                outputs_info=[init_alpha],
                non_sequences=[logT, logE],
            )
            pm.Potential("unsup_forward", pm.math.logsumexp(alphas[-1]))
        b_hmm = from_pymc(m_hmm, name="pymc_hmm")
        self.assertTrue(b_hmm.check()["ok"])
        aud_hmm = b_hmm.audit(b_hmm.extracted_data)
        self.assertTrue(aud_hmm["passed"] and aud_hmm["grad_passed"], aud_hmm)
        # Verify exact constrained log-density against PyMC using ppl_log_density
        with pm.Model() as m_hmm_ref:
            T_r = pm.Dirichlet("transition_prob", a=np.ones((K, K)), default_transform=None)
            E_r = pm.Dirichlet("emission_prob", a=np.full((K, V), 0.5), default_transform=None)
            pm.Categorical("sup_trans", p=T_r[sup_cats[:-1]], observed=sup_cats[1:])
            pm.Categorical("sup_emit", p=E_r[sup_cats], observed=sup_words)
            logT_r, logE_r = pt.log(T_r), pt.log(E_r)
            init_r = log_pi0 + logE_r[:, unsup_words[0]]
            alphas_r, _ = pytensor.scan(
                fn=lambda w_t, prev_a, lT, lE: lE[:, w_t] + pm.math.logsumexp(prev_a[:, None] + lT, axis=0),
                sequences=[pt.as_tensor_variable(unsup_words[1:])],
                outputs_info=[init_r],
                non_sequences=[logT_r, logE_r],
            )
            pm.Potential("unsup_forward", pm.math.logsumexp(alphas_r[-1]))
        T_pt = np.array([[0.6, 0.25, 0.15], [0.2, 0.5, 0.3], [0.1, 0.3, 0.6]])
        E_pt = np.array(
            [[0.4, 0.3, 0.2, 0.1], [0.15, 0.35, 0.25, 0.25], [0.2, 0.1, 0.5, 0.2]]
        )
        lp_hmm_ref = float(
            m_hmm_ref.compile_logp(jacobian=False)({"transition_prob": T_pt, "emission_prob": E_pt})
        )
        from numenomics import ppl_log_density

        hmm_doc = json.loads(
            ppl_log_density(
                b_hmm.export_num(),
                json.dumps(b_hmm.extracted_data),
                json.dumps({"transition_prob": T_pt.tolist(), "emission_prob": E_pt.tolist()}),
            )
        )
        self.assertEqual(hmm_doc["status"], "finite", hmm_doc)
        self.assertAlmostEqual(float(hmm_doc["log_density"]), lp_hmm_ref, places=11)

    @unittest.skipIf(pm is None, "pymc is not installed")
    def test_hsgp_hsgp_periodic_bessel_ive_and_concat_parity(self) -> None:
        bench = self._find_num_bench()
        x_col = np.linspace(-1.0, 1.0, 12, dtype=np.float64)[:, None]
        y_obs = np.sin(2.0 * np.pi * x_col[:, 0]) * 0.5 + 0.1
        dow = np.arange(12, dtype=np.int64) % 7
        m_tr, m_per = 5, 5

        def build_hsgp(constrained: bool) -> Any:
            kw: dict[str, Any] = {"default_transform": None} if constrained else {}
            with pm.Model(
                coords={
                    "N": range(12),
                    "M_tr": range(m_tr),
                    "M_per": range(m_per),
                    "M_sin": range(m_per - 1),
                    "Dow": range(6),
                }
            ) as m:
                amp_tr = pm.HalfNormal("amp_tr", sigma=np.float64(1.0), **kw)
                ls_tr = pm.LogNormal("ls_tr", mu=np.float64(0.0), sigma=np.float64(0.5), **kw)
                gp_tr = pm.gp.HSGP(m=[m_tr], c=1.5, cov_func=amp_tr * pm.gp.cov.ExpQuad(1, ls=ls_tr))
                phi_tr, sqrt_psd_tr = gp_tr.prior_linearized(X=x_col)
                b_tr = pm.Normal("b_tr", np.float64(0.0), np.float64(1.0), dims="M_tr", **kw)
                f_tr = pt.dot(phi_tr, sqrt_psd_tr * b_tr)

                amp_yr = pm.HalfNormal("amp_yr", sigma=np.float64(1.0), **kw)
                ls_yr = pm.LogNormal("ls_yr", mu=np.float64(0.5), sigma=np.float64(0.5), **kw)
                gp_yr = pm.gp.HSGPPeriodic(
                    m=m_per, scale=amp_yr, cov_func=pm.gp.cov.Periodic(1, period=1.0, ls=ls_yr)
                )
                (phi_cos, phi_sin), psd_yr = gp_yr.prior_linearized(X=x_col)
                b_cos = pm.Normal("b_cos", np.float64(0.0), np.float64(1.0), dims="M_per", **kw)
                b_sin = pm.Normal("b_sin", np.float64(0.0), np.float64(1.0), dims="M_sin", **kw)
                f_yr = pt.dot(phi_cos, psd_yr * b_cos) + pt.dot(phi_sin[:, 1:], psd_yr[1:] * b_sin)

                b_dow_nm = pm.Normal("b_dow_nm", np.float64(0.0), np.float64(1.0), dims="Dow", **kw)
                b_dow = pt.concatenate([pt.zeros(1), b_dow_nm])
                sigma = pm.HalfNormal("sigma", sigma=np.float64(0.5), **kw)
                pm.Normal("y", mu=f_tr + f_yr + b_dow[dow], sigma=sigma, observed=y_obs, dims="N")
            return m

        m_gp = build_hsgp(False)
        m_gp_ref = build_hsgp(True)
        b_gp = from_pymc(m_gp, name="hsgp_periodic_test")
        src = b_gp.export_num()
        self.assertIn("bessel_ive(", src)
        self.assertTrue(b_gp.check()["ok"])
        aud_gp = b_gp.audit(b_gp.extracted_data)
        self.assertTrue(aud_gp["passed"] and aud_gp["grad_passed"], aud_gp)
        if bench is not None:
            th = {
                "amp_tr": 0.7,
                "ls_tr": 0.85,
                "b_tr": np.array([0.2, -0.3, 0.4, -0.1, 0.25]),
                "amp_yr": 0.6,
                "ls_yr": 1.35,
                "b_cos": np.array([0.1, -0.2, 0.3, -0.15, 0.05]),
                "b_sin": np.array([-0.25, 0.15, -0.05, 0.3]),
                "b_dow_nm": np.array([0.1, -0.1, 0.2, -0.2, 0.05, -0.05]),
                "sigma": 0.4,
            }
            lp_ref = float(m_gp_ref.compile_logp(jacobian=False)(th))
            g_ref = np.asarray(m_gp_ref.compile_dlogp(jacobian=False)(th), dtype=float).reshape(-1)
            q = [
                float(np.log(th["amp_tr"])),
                float(np.log(th["ls_tr"])),
                *th["b_tr"].tolist(),
                float(np.log(th["amp_yr"])),
                float(np.log(th["ls_yr"])),
                *th["b_cos"].tolist(),
                *th["b_sin"].tolist(),
                *th["b_dow_nm"].tolist(),
                float(np.log(th["sigma"])),
            ]
            lp_num, g_unc = self._probe_num_bench(bench, b_gp, q)
            g_num = np.asarray(g_unc, dtype=float)
            pos_indices = {
                0: th["amp_tr"],
                1: th["ls_tr"],
                7: th["amp_yr"],
                8: th["ls_yr"],
                len(g_num) - 1: th["sigma"],
            }
            for idx_p, val_p in pos_indices.items():
                g_num[idx_p] = (g_num[idx_p] - 1.0) / val_p
            self.assertAlmostEqual(lp_num, lp_ref, places=11)
            self.assertTrue(np.allclose(g_num, g_ref, rtol=1e-11, atol=1e-11), (g_num, g_ref))

    @unittest.skipIf(pm is None, "pymc is not installed")
    def test_nit_sot_slice_one_onward_and_maximum_minimum_nan_tie_parity(self) -> None:
        import pytensor
        import pytensor.tensor as pt
        from numenomics import ppl_log_density

        bench = self._find_num_bench()
        xs_seq = np.array([1.2, -0.4, 0.8, -1.1], dtype=np.float64)

        # P1 (#3): explicit `ys[1:]` and `ys[1:][1]` on a `nit_sot` scan output must DROP `ys[0]`,
        # never mis-lower as dropping a non-existent `sit_sot` initial-state row!
        with pm.Model() as m_nit:
            a = pm.Normal("a", 0.0, 1.0)
            b = pm.Normal("b", 0.0, 1.0)
            outs, _ = pytensor.scan(
                fn=lambda x_t, c, p: (c * p + x_t, c * 2.0 + x_t * x_t),
                sequences=[pt.as_tensor_variable(xs_seq)],
                outputs_info=[a, None],
                non_sequences=[b],
            )
            _, ys = outs
            pm.Potential("slice_sum", pt.sum(ys[1:]) + 0.5 * ys[1:][1])

        b_nit = from_pymc(m_nit, name="pymc_nit_sot_slice")
        self.assertTrue(b_nit.check()["ok"])
        aud_nit = b_nit.audit(b_nit.extracted_data)
        self.assertTrue(aud_nit["passed"] and aud_nit["grad_passed"], aud_nit)
        pt_nit = {"a": 0.45, "b": -0.35}
        lp_nit_ref = float(m_nit.compile_logp(jacobian=False)(pt_nit))
        g_nit_ref = np.asarray(m_nit.compile_dlogp(jacobian=False)(pt_nit), dtype=float).reshape(-1)
        doc_nit = json.loads(
            ppl_log_density(
                b_nit.export_num(),
                json.dumps(b_nit.extracted_data),
                json.dumps(pt_nit),
            )
        )
        self.assertEqual(doc_nit["status"], "finite", doc_nit)
        self.assertAlmostEqual(float(doc_nit["log_density"]), lp_nit_ref, places=11)
        if bench is not None:
            lp_num, g_num = self._probe_num_bench(bench, b_nit, [pt_nit["a"], pt_nit["b"]])
            self.assertAlmostEqual(lp_num, lp_nit_ref, places=11)
            self.assertTrue(np.allclose(g_num, g_nit_ref, rtol=1e-11, atol=1e-11), (g_num, g_nit_ref))

        # P1 (#4): `pt.maximum` / `pt.minimum` exact tie-gradient routing (`a == b`) AND NaN propagation.
        with pm.Model() as m_mm:
            a = pm.Normal("a", np.float64(0.0), np.float64(2.0))
            b = pm.Normal("b", np.float64(0.0), np.float64(2.0))
            pm.Potential("max_term", pt.maximum(a, b))
            pm.Potential("min_term", np.float64(0.25) * pt.minimum(a, b))

        b_mm = from_pymc(m_mm, name="pymc_max_min_tie")
        self.assertTrue(b_mm.check()["ok"])
        aud_mm = b_mm.audit(b_mm.extracted_data)
        self.assertTrue(aud_mm["passed"] and aud_mm["grad_passed"], aud_mm)
        if bench is not None:
            # At tie `a == b = 0.7`, PyTensor routes BOTH max and min tie gradients to `a`.
            pt_tie = {"a": 0.7, "b": 0.7}
            lp_tie_ref = float(m_mm.compile_logp(jacobian=False)(pt_tie))
            g_tie_ref = np.asarray(m_mm.compile_dlogp(jacobian=False)(pt_tie), dtype=float).reshape(-1)
            lp_tie_num, g_tie_num = self._probe_num_bench(bench, b_mm, [0.7, 0.7])
            self.assertAlmostEqual(lp_tie_num, lp_tie_ref, places=11)
            self.assertTrue(
                np.allclose(g_tie_num, g_tie_ref, rtol=1e-11, atol=1e-11),
                (g_tie_num, g_tie_ref),
            )
        # NaN in EITHER operand (first OR second) of `pt.maximum` / `pt.minimum` must propagate
        # NaN (OutsideSupport), never drop!
        for label, build_nan_expr in [
            ("max_lhs_nan", lambda a, b: pt.maximum(pt.log(a), b)),
            ("max_rhs_nan", lambda a, b: pt.maximum(b, pt.log(a))),
            ("min_lhs_nan", lambda a, b: pt.minimum(pt.log(a), b)),
            ("min_rhs_nan", lambda a, b: pt.minimum(b, pt.log(a))),
        ]:
            with self.subTest(label=label):
                with pm.Model() as m_nan:
                    a = pm.Normal("a", np.float64(0.0), np.float64(2.0))
                    b = pm.Normal("b", np.float64(0.0), np.float64(2.0))
                    pm.Potential("nan_term", build_nan_expr(a, b))
                b_nan = from_pymc(m_nan, name=f"pymc_{label}")
                self.assertTrue(b_nan.check()["ok"])
                doc_nan = json.loads(
                    ppl_log_density(
                        b_nan.export_num(),
                        json.dumps(b_nan.extracted_data),
                        json.dumps({"a": -1.0, "b": 2.0}),
                    )
                )
                self.assertNotEqual(doc_nan["status"], "finite", (label, doc_nan))

    @unittest.skipIf(pm is None, "pymc is not installed")
    def test_log_sum_exp_with_new_axis_dimshuffle_parity(self) -> None:
        """R2 P1 #1: `log(sum(exp(u), axis=...))` with inserted `'x'` axes must remap `axis` cleanly."""
        import pytensor.tensor as pt
        from numenomics import ppl_log_density

        bench = self._find_num_bench()

        # Case 1: reduction strictly over the inserted size-1 axis -> identity on `a`!
        with pm.Model(coords={"N": range(2)}) as m_id:
            a = pm.Normal("a", np.float64(0.0), np.float64(1.0), dims="N")
            pm.Potential("lse_x", pt.sum(pt.log(pt.sum(pt.exp(a)[:, None], axis=1))))

        b_id = from_pymc(m_id, name="pymc_lse_x_identity")
        self.assertTrue(b_id.check()["ok"])
        aud_id = b_id.audit(b_id.extracted_data)
        self.assertTrue(aud_id["passed"] and aud_id["grad_passed"], aud_id)
        a1 = np.array([0.3, -0.8], dtype=np.float64)
        lp_id_ref = float(m_id.compile_logp(jacobian=False)({"a": a1}))
        g_id_ref = np.asarray(m_id.compile_dlogp(jacobian=False)({"a": a1}), dtype=float).reshape(-1)
        doc_id = json.loads(
            ppl_log_density(
                b_id.export_num(), json.dumps(b_id.extracted_data), json.dumps({"a": a1.tolist()})
            )
        )
        self.assertEqual(doc_id["status"], "finite", doc_id)
        self.assertAlmostEqual(float(doc_id["log_density"]), lp_id_ref, places=11)
        if bench is not None:
            lp_num, g_num = self._probe_num_bench(bench, b_id, a1.tolist())
            self.assertAlmostEqual(lp_num, lp_id_ref, places=11)
            self.assertTrue(np.allclose(g_num, g_id_ref, rtol=1e-11, atol=1e-11), (g_num, g_id_ref))

        # Case 2: 2D `a` with inserted middle axis `(0, 'x', 1)` reduced along axis=2 -> reduces axis=1!
        with pm.Model(coords={"R": range(2), "C": range(3)}) as m_2d:
            a = pm.Normal("a", np.float64(0.0), np.float64(1.0), dims=("R", "C"))
            pm.Potential(
                "lse_mid_x",
                pt.log(pt.sum(pt.exp(a).dimshuffle(0, "x", 1), axis=2)),
            )

        b_2d = from_pymc(m_2d, name="pymc_lse_mid_x")
        self.assertTrue(b_2d.check()["ok"])
        aud_2d = b_2d.audit(b_2d.extracted_data)
        self.assertTrue(aud_2d["passed"] and aud_2d["grad_passed"], aud_2d)
        a2 = np.array([[0.2, -0.5, 1.1], [-0.4, 0.7, -0.1]], dtype=np.float64)
        lp_2d_ref = float(m_2d.compile_logp(jacobian=False)({"a": a2}))
        g_2d_ref = np.asarray(m_2d.compile_dlogp(jacobian=False)({"a": a2}), dtype=float).reshape(-1)
        doc_2d = json.loads(
            ppl_log_density(
                b_2d.export_num(), json.dumps(b_2d.extracted_data), json.dumps({"a": a2.tolist()})
            )
        )
        self.assertEqual(doc_2d["status"], "finite", doc_2d)
        self.assertAlmostEqual(float(doc_2d["log_density"]), lp_2d_ref, places=11)
        if bench is not None:
            lp_num, g_num = self._probe_num_bench(bench, b_2d, a2.reshape(-1).tolist())
            self.assertAlmostEqual(lp_num, lp_2d_ref, places=11)
            self.assertTrue(np.allclose(g_num, g_2d_ref, rtol=1e-11, atol=1e-11), (g_num, g_2d_ref))

        # Case 3: reduction over BOTH real axis and inserted `'x'` axis (`axis=(0, 1)` on `(N, 1)`).
        with pm.Model(coords={"N": range(2)}) as m_both:
            a = pm.Normal("a", np.float64(0.0), np.float64(1.0), dims="N")
            pm.Potential("lse_both", pt.log(pt.sum(pt.exp(a)[:, None], axis=(0, 1))))

        b_both = from_pymc(m_both, name="pymc_lse_both_x")
        self.assertTrue(b_both.check()["ok"])
        lp_b_ref = float(m_both.compile_logp(jacobian=False)({"a": a1}))
        g_b_ref = np.asarray(m_both.compile_dlogp(jacobian=False)({"a": a1}), dtype=float).reshape(-1)
        if bench is not None:
            lp_num, g_num = self._probe_num_bench(bench, b_both, a1.tolist())
            self.assertAlmostEqual(lp_num, lp_b_ref, places=11)
            self.assertTrue(np.allclose(g_num, g_b_ref, rtol=1e-11, atol=1e-11), (g_num, g_b_ref))

        # Case 4: non-trivial axis-reordering `dimshuffle(1, 0)` between `Exp` and `Sum` must NOT
        # silently mis-apply the `log(sum(exp))` rewrite (must fail closed on transposed dims).
        with pm.Model(coords={"R": range(2), "C": range(3)}) as m_tr:
            a = pm.Normal("a", np.float64(0.0), np.float64(1.0), dims=("R", "C"))
            pm.Potential("lse_tr", pt.log(pt.sum(pt.exp(a).dimshuffle(1, 0), axis=0)))
        with self.assertRaises(NotImplementedError):
            from_pymc(m_tr, name="pymc_lse_transposed")

        # Case 5 (R3 P2 #2): 0-d scalar reduction with `axis=0` must be identity (no ZeroDivisionError).
        with pm.Model() as m_sc:
            a = pm.Normal("a", np.float64(0.0), np.float64(1.0))
            pm.Potential("lse_sc", pt.log(pt.sum(pt.exp(a), axis=0)) + np.float64(0.5) * pt.sum(a, axis=0))
        b_sc = from_pymc(m_sc, name="pymc_lse_scalar_axis0")
        self.assertTrue(b_sc.check()["ok"])
        aud_sc = b_sc.audit(b_sc.extracted_data)
        self.assertTrue(aud_sc["passed"] and aud_sc["grad_passed"], aud_sc)
        lp_sc_ref = float(m_sc.compile_logp(jacobian=False)({"a": np.float64(0.45)}))
        g_sc_ref = np.asarray(m_sc.compile_dlogp(jacobian=False)({"a": np.float64(0.45)}), dtype=float).reshape(-1)
        doc_sc = json.loads(
            ppl_log_density(
                b_sc.export_num(), json.dumps(b_sc.extracted_data), json.dumps({"a": 0.45})
            )
        )
        self.assertEqual(doc_sc["status"], "finite", doc_sc)
        self.assertAlmostEqual(float(doc_sc["log_density"]), lp_sc_ref, places=11)
        if bench is not None:
            lp_num, g_num = self._probe_num_bench(bench, b_sc, [0.45])
            self.assertAlmostEqual(lp_num, lp_sc_ref, places=11)
            self.assertTrue(np.allclose(g_num, g_sc_ref, rtol=1e-11, atol=1e-11), (g_num, g_sc_ref))


if __name__ == "__main__":
    unittest.main()

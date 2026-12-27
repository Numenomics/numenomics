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
            (model(PyMcRV("a", "Poisson", 0)), ValueError, "strict interior"),
            (model(PyMcRV("a", "NegativeBinomial", 0, 1)), ValueError, "strict interior"),
            (model(PyMcRV("a", "Bernoulli", 1)), ValueError, "strict interior"),
            (model(PyMcRV("a", "Binomial", 3, 0.0)), ValueError, "strict interior"),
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
        self.assertIn("a ~ uniform(0, upper)", source)
        self.assertIn("b ~ uniform(0, 1)", source)


if __name__ == "__main__":
    unittest.main()

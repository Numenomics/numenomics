"""Unit tests for Gate 10 PyMC importer and PPL builder extensions."""

from __future__ import annotations

import unittest

from numenomics.import_pymc import (
    PyMcData,
    PyMcDeterministic,
    PyMcExpr,
    PyMcModel,
    PyMcRV,
    from_pymc,
)
from numenomics.ppl import (
    CholCorr,
    Expr,
    LkjCorrChol,
    MvNormalChol,
    NegBinomial2Log,
    Normal,
    diag,
    dot,
    export_num,
)


class TestImportPyMcGate10(unittest.TestCase):
    def test_hierarchical_logistic_glmm_canonical_num(self) -> None:
        school = PyMcData("school", dims="Obs", index_of="School")
        y = PyMcData("y", dims="Obs", dtype="int")
        mu = PyMcRV("mu", "Normal", 0, 5)
        tau = PyMcRV("tau", "HalfNormal", 5)
        alpha = PyMcRV("alpha", "Normal", mu, tau, dims="School")
        y_obs = PyMcRV("y_obs", "BernoulliLogit", alpha[school], dims="Obs", observed=y)

        pm_model = PyMcModel(
            name="schools_logit",
            coords={"School": range(5), "Obs": range(10)},
            data_vars=[school, y],
            free_RVs=[mu, tau, alpha],
            observed_RVs=[y_obs],
        )

        expected = """\
module demo.schools_logit

model schools_logit[School, Obs](school: index[School][Obs], y: int[Obs]) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(5)
    plate g in School {
        alpha[g] ~ normal(mu, tau)
    }
    plate i in Obs {
        observe y[i] ~ bernoulli_logit(alpha[school[i]])
    }
}
"""
        self.assertEqual(
            export_num(from_pymc(pm_model, name="schools_logit", module="demo.schools_logit")),
            expected,
        )

    def test_hierarchical_poisson_and_negbin_glmm(self) -> None:
        school = PyMcData("school", dims="Obs", index_of="School")
        y = PyMcData("y", dims="Obs", dtype="int")
        mu = PyMcRV("mu", "Normal", 0, 5)
        tau = PyMcRV("tau", "HalfNormal", 5)
        alpha = PyMcRV("alpha", "Normal", mu, tau, dims="School")

        pois_obs = PyMcRV("y_obs", "PoissonLog", alpha[school], dims="Obs", observed=y)
        pois_model = PyMcModel(
            name="schools_poisson",
            coords={"School": range(5), "Obs": range(10)},
            data_vars=[school, y],
            free_RVs=[mu, tau, alpha],
            observed_RVs=[pois_obs],
        )
        pois_expected = """\
module demo.schools_poisson

model schools_poisson[School, Obs](school: index[School][Obs], y: int[Obs]) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(5)
    plate g in School {
        alpha[g] ~ normal(mu, tau)
    }
    plate i in Obs {
        observe y[i] ~ poisson_log(alpha[school[i]])
    }
}
"""
        self.assertEqual(
            export_num(
                from_pymc(pois_model, name="schools_poisson", module="demo.schools_poisson")
            ),
            pois_expected,
        )

        phi = PyMcRV("phi", "Exponential", 1)
        nb_obs = PyMcRV("y_obs", "NegativeBinomial", alpha[school], phi, dims="Obs", observed=y)
        nb_model = PyMcModel(
            name="schools_nb",
            coords={"School": range(5), "Obs": range(10)},
            data_vars=[school, y],
            free_RVs=[mu, tau, alpha, phi],
            observed_RVs=[nb_obs],
        )
        nb_expected = """\
module demo.schools_nb

model schools_nb[School, Obs](school: index[School][Obs], y: int[Obs]) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(5)
    plate g in School {
        alpha[g] ~ normal(mu, tau)
    }
    phi: positive ~ exponential(1)
    plate i in Obs {
        observe y[i] ~ neg_binomial_2_log(alpha[school[i]], phi)
    }
}
"""
        self.assertEqual(
            export_num(from_pymc(nb_model, name="schools_nb", module="demo.schools_nb")),
            nb_expected,
        )

    def test_correlated_varying_slopes_canonical_num(self) -> None:
        X = PyMcData("X", dims=("Obs", "K"), dtype="real")
        group = PyMcData("group", dims="Obs", index_of="Group")
        y = PyMcData("y", dims="Obs", dtype="real")
        mu = PyMcRV("mu", "Normal", 0, 5, dims="K")
        tau = PyMcRV("tau", "HalfNormal", 2, dims="K")
        l_omega = PyMcRV("l_omega", "LkjCholeskyCov", 2, dims="K")
        l_cov = PyMcDeterministic("l_cov", PyMcExpr("diag", (tau,)) @ l_omega, dims=("K", "K"))
        sigma = PyMcRV("sigma", "HalfNormal", 2)
        beta = PyMcRV("beta", "MvNormalChol", mu, l_cov, dims=("Group", "K"))
        y_obs = PyMcRV(
            "y_obs",
            "Normal",
            PyMcExpr("dot", (X, beta[group])),
            sigma,
            dims="Obs",
            observed=y,
        )

        pm_model = PyMcModel(
            name="varying_slopes",
            coords={"Group": range(6), "K": range(2), "Obs": range(24)},
            data_vars=[X, group, y],
            free_RVs=[mu, tau, l_omega, sigma, beta],
            observed_RVs=[y_obs],
            deterministics=[l_cov],
        )

        expected = """\
module canonical.radon

model varying_slopes[Group, K, Obs](
    X: real[Obs, K],
    group: index[Group][Obs],
    y: real[Obs]
) {
    plate i in K {
        mu[i] ~ normal(0, 5)
    }
    plate i in K {
        tau[i]: positive ~ half_normal(2)
    }
    l_omega: chol_corr[K] ~ lkj_corr_chol(2)
    l_cov = diag(tau) @ l_omega
    sigma: positive ~ half_normal(2)
    plate g in Group {
        beta[g]: real[K] ~ mv_normal_chol(mu, l_cov)
    }
    plate i in Obs {
        observe y[i] ~ normal(dot(X[i], beta[group[i]]), sigma)
    }
}
"""
        self.assertEqual(
            export_num(from_pymc(pm_model, name="varying_slopes", module="canonical.radon")),
            expected,
        )

        # Also accept PyMC's `MvNormal(..., chol=l_cov)` form.
        beta_kw = PyMcRV("beta", "MvNormal", mu, chol=l_cov, dims=("Group", "K"))
        pm_model_kw = PyMcModel(
            name="varying_slopes",
            coords={"Group": range(6), "K": range(2), "Obs": range(24)},
            data_vars=[X, group, y],
            free_RVs=[mu, tau, l_omega, sigma, beta_kw],
            observed_RVs=[y_obs],
            deterministics=[l_cov],
        )
        self.assertEqual(
            export_num(from_pymc(pm_model_kw, name="varying_slopes", module="canonical.radon")),
            expected,
        )

    def test_truncated_and_weighted_observations_canonical_num(self) -> None:
        y = PyMcData("y", dims="Obs", dtype="real")
        mu = PyMcRV("mu", "Normal", 0, 5)
        sigma = PyMcRV("sigma", "HalfNormal", 2)

        y_trunc = PyMcRV("y_obs", "Normal", mu, sigma, dims="Obs", observed=y, trunc=(0, 10))
        trunc_model = PyMcModel(
            name="truncated_normal",
            coords={"Obs": range(12)},
            data_vars=[y],
            free_RVs=[mu, sigma],
            observed_RVs=[y_trunc],
        )
        trunc_expected = """\
module demo.truncated

model truncated_normal[Obs](y: real[Obs]) {
    mu ~ normal(0, 5)
    sigma: positive ~ half_normal(2)
    plate i in Obs {
        observe y[i] ~ normal(mu, sigma) | trunc(0, 10)
    }
}
"""
        self.assertEqual(
            export_num(from_pymc(trunc_model, name="truncated_normal", module="demo.truncated")),
            trunc_expected,
        )

        # pm.Truncated wrapper form with open upper bound
        y_open = PyMcRV(
            "y_obs",
            "Truncated",
            PyMcRV("base", "Normal", mu, sigma),
            dims="Obs",
            observed=y,
            lower=0,
        )
        open_model = PyMcModel(
            name="truncated_normal",
            coords={"Obs": range(12)},
            data_vars=[y],
            free_RVs=[mu, sigma],
            observed_RVs=[y_open],
        )
        self.assertIn("| trunc(0, _)", export_num(from_pymc(open_model)))

        # Weighted regression
        w = PyMcData("w", dims="Obs", dtype="real")
        x = PyMcData("x", dims="Obs", dtype="real")
        alpha = PyMcRV("alpha", "Normal", 0, 5)
        beta = PyMcRV("beta", "Normal", 0, 2)
        y_wt = PyMcRV(
            "y_obs",
            "Normal",
            alpha + beta * x,
            sigma,
            dims="Obs",
            observed=y,
            weight=w,
        )
        wt_model = PyMcModel(
            name="weighted_reg",
            coords={"Obs": range(12)},
            data_vars=[w, x, y],
            free_RVs=[alpha, beta, sigma],
            observed_RVs=[y_wt],
        )
        wt_expected = """\
module demo.weighted

model weighted_reg[Obs](
    w: real[Obs],
    x: real[Obs],
    y: real[Obs]
) {
    alpha ~ normal(0, 5)
    beta ~ normal(0, 2)
    sigma: positive ~ half_normal(2)
    plate i in Obs {
        observe y[i] ~ normal(alpha + beta * x[i], sigma) | weight(w[i])
    }
}
"""
        self.assertEqual(
            export_num(from_pymc(wt_model, name="weighted_reg", module="demo.weighted")),
            wt_expected,
        )

    def test_ppl_helpers_render(self) -> None:
        self.assertEqual(CholCorr("K").render(), "chol_corr[K]")
        self.assertEqual(LkjCorrChol(2).render(), "lkj_corr_chol(2)")
        self.assertEqual(
            MvNormalChol(diag(Expr("a")), Expr("b")).render(),
            "mv_normal_chol(diag(a), b)",
        )
        self.assertEqual(
            NegBinomial2Log(dot(Expr("x"), Expr("b")), Expr("phi")).render(),
            "neg_binomial_2_log(dot(x, b), phi)",
        )
        self.assertEqual(Normal(0, 1).trunc(0, 10).render(), "normal(0, 1) | trunc(0, 10)")
        self.assertEqual(Normal(0, 1).trunc(0, None).render(), "normal(0, 1) | trunc(0, _)")
        self.assertEqual(Normal(0, 1).weight(Expr("w")).render(), "normal(0, 1) | weight(w)")


if __name__ == "__main__":
    unittest.main()

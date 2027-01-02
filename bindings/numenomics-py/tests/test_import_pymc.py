"""Unit tests for Gate 10 PyMC importer and PPL builder extensions."""

from __future__ import annotations

import unittest

from numenomics.import_pymc import (
    PyMcData,
    PyMcDeterministic,
    PyMcExpr,
    PyMcModel,
    PyMcPotential,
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
        nb_obs = PyMcRV("y_obs", "NegBinomial2Log", alpha[school], phi, dims="Obs", observed=y)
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


class _FakeDtype:
    def __init__(self, name: str, kind: str) -> None:
        self._name = name
        self.kind = kind

    def __str__(self) -> str:
        return self._name


class _FakeArray:
    """Minimal NumPy-like array supporting shape/ndim/dtype/tolist/reshape/indexing."""

    def __init__(self, values: list[object], shape: tuple[int, ...], kind: str = "f") -> None:
        self._values = values
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = _FakeDtype("int64" if kind == "i" else "float64", kind)

    def tolist(self) -> list[object]:
        return self._values

    def _flat(self, obj: object = None) -> list[object]:
        cur = self._values if obj is None else obj
        if isinstance(cur, list):
            out: list[object] = []
            for item in cur:
                out.extend(self._flat(item))
            return out
        return [cur]

    def reshape(self, *shape: object) -> "_FakeArray":
        if len(shape) == 1 and isinstance(shape[0], tuple):
            target = shape[0]
        else:
            target = tuple(int(s) for s in shape)  # type: ignore[arg-type]
        flat = self._flat()
        if target == (-1,) or len(target) == 1:
            return _FakeArray(list(flat), (len(flat),), self.dtype.kind)
        if len(target) == 2:
            rows, cols = int(target[0]), int(target[1])
            grid = [flat[r * cols : (r + 1) * cols] for r in range(rows)]
            return _FakeArray(grid, (rows, cols), self.dtype.kind)
        raise NotImplementedError(target)

    def __getitem__(self, idx: object) -> "_FakeArray":
        if isinstance(idx, tuple) and len(idx) == 2 and idx[0] == slice(None):
            col_spec = idx[1]
            if isinstance(col_spec, int):
                col = [row[col_spec] for row in self._values]  # type: ignore[index]
                return _FakeArray(col, (len(col),), self.dtype.kind)
            if isinstance(col_spec, slice):
                sub = [row[col_spec] for row in self._values]  # type: ignore[index]
                ncols = len(sub[0]) if sub else 0
                return _FakeArray(sub, (len(sub), ncols), self.dtype.kind)
        raise NotImplementedError(idx)


class _FakeType:
    def __init__(self, shape: tuple[int, ...], dtype: str = "float64") -> None:
        self.shape = shape
        self.dtype = dtype


class _FakeTensor:
    def __init__(
        self,
        shape: tuple[int, ...],
        *,
        dtype: str = "float64",
        name: str | None = None,
        owner: object = None,
        data: _FakeArray | None = None,
    ) -> None:
        self.type = _FakeType(shape, dtype)
        self.ndim = len(shape)
        self.dtype = dtype
        self.name = name
        self.owner = owner
        if data is not None:
            self.data = data


class _FakeApply:
    def __init__(self, op: object, inputs: list[object]) -> None:
        self.op = op
        self.inputs = inputs


class _FakeScalarOp:
    pass


class Add(_FakeScalarOp):
    pass


class Mul(_FakeScalarOp):
    pass


class Elemwise:
    def __init__(self, scalar_op: object) -> None:
        self.scalar_op = scalar_op


class DimShuffle:
    def __init__(self, new_order: tuple[object, ...]) -> None:
        self.new_order = new_order


class Dot:
    pass


class MakeVector:
    pass


class AdvancedSubtensor:
    def __init__(self, idx_list: tuple[object, ...]) -> None:
        self.idx_list = idx_list


class NormalRV:
    name = "normal"


class HalfNormalRV:
    name = "halfnormal"


class _FakePyMcModel:
    def __init__(
        self,
        *,
        name: str,
        coords: dict[str, object],
        named_vars_to_dims: dict[str, tuple[str, ...]],
        free_RVs: list[_FakeTensor],
        observed_RVs: list[_FakeTensor],
        deterministics: list[_FakeTensor],
        rvs_to_values: dict[object, object],
    ) -> None:
        self.name = name
        self.coords = coords
        self.named_vars_to_dims = named_vars_to_dims
        self.data_vars: list[object] = []
        self.free_RVs = free_RVs
        self.observed_RVs = observed_RVs
        self.deterministics = deterministics
        self.potentials: list[object] = []
        self.rvs_to_values = rvs_to_values
        self.rvs_to_transforms: dict[object, object] = {}


def _const_tensor(
    values: list[object], shape: tuple[int, ...], *, kind: str = "f", name: str | None = None
) -> _FakeTensor:
    arr = _FakeArray(values, shape, kind=kind)
    return _FakeTensor(shape, dtype=str(arr.dtype), name=name, data=arr)


def _normal_rv(name: str, mu: object, sigma: object, shape: tuple[int, ...] = ()) -> _FakeTensor:
    return _FakeTensor(
        shape,
        name=name,
        owner=_FakeApply(NormalRV(), [None, None, mu, sigma]),
    )


def _halfnormal_rv(name: str, sigma: object, shape: tuple[int, ...] = ()) -> _FakeTensor:
    return _FakeTensor(
        shape,
        name=name,
        owner=_FakeApply(HalfNormalRV(), [None, None, 0.0, sigma]),
    )


class TestBambiTensorConstantAutoLift(unittest.TestCase):
    def test_multi_predictor_elementwise_and_makevector_dot(self) -> None:
        # 1. Elementwise unnamed TensorConstants for `y ~ x + z`
        intercept = _normal_rv("Intercept", 0.0, 5.0)
        beta_x = _normal_rv("x", 0.0, 2.5)
        beta_z = _normal_rv("z", 0.0, 2.5)
        sigma = _halfnormal_rv("sigma", 1.0)

        x_const = _const_tensor([-1.0, 0.0, 1.0, 2.0], (4,))
        z_const = _const_tensor([0.5, -0.5, 1.5, -1.5], (4,))
        y_const = _const_tensor([1.0, 1.5, 2.0, 2.5], (4,))

        term_x = _FakeTensor((4,), owner=_FakeApply(Elemwise(Mul()), [x_const, beta_x]))
        term_z = _FakeTensor((4,), owner=_FakeApply(Elemwise(Mul()), [z_const, beta_z]))
        mu = _FakeTensor(
            (4,),
            name="mu",
            owner=_FakeApply(Elemwise(Add()), [intercept, term_x, term_z]),
        )
        y_rv = _normal_rv("y", mu, sigma, shape=(4,))

        pm_model = _FakePyMcModel(
            name="bambi_multi_pred",
            coords={"__obs__": range(4)},
            named_vars_to_dims={"mu": ("__obs__",), "y": ("__obs__",)},
            free_RVs=[intercept, beta_x, beta_z, sigma],
            observed_RVs=[y_rv],
            deterministics=[mu],
            rvs_to_values={y_rv: y_const},
        )
        builder = from_pymc(pm_model, name="bambi_multi_pred")
        num_src = export_num(builder)
        self.assertIn("const_1: real[__obs__]", num_src)
        self.assertIn("const_2: real[__obs__]", num_src)
        self.assertEqual(builder.extracted_data["const_1"], [-1.0, 0.0, 1.0, 2.0])
        self.assertEqual(builder.extracted_data["const_2"], [0.5, -0.5, 1.5, -1.5])
        self.assertEqual(builder.extracted_data["y"], [1.0, 1.5, 2.0, 2.5])

        # 2. Bare `Dot(X_const_(N, 2), MakeVector(x, z))` without outer Squeeze
        x_mat = _const_tensor([[-1.0, 0.5], [0.0, -0.5], [1.0, 1.5], [2.0, -1.5]], (4, 2))
        stacked = _FakeTensor((2,), owner=_FakeApply(MakeVector(), [beta_x, beta_z]))
        dot_term = _FakeTensor((4,), owner=_FakeApply(Dot(), [x_mat, stacked]))
        mu_dot = _FakeTensor(
            (4,),
            name="mu",
            owner=_FakeApply(Elemwise(Add()), [intercept, dot_term]),
        )
        y_dot_rv = _normal_rv("y", mu_dot, sigma, shape=(4,))
        pm_dot_model = _FakePyMcModel(
            name="bambi_multi_dot",
            coords={"__obs__": range(4)},
            named_vars_to_dims={"mu": ("__obs__",), "y": ("__obs__",)},
            free_RVs=[intercept, beta_x, beta_z, sigma],
            observed_RVs=[y_dot_rv],
            deterministics=[mu_dot],
            rvs_to_values={y_dot_rv: y_const},
        )
        dot_builder = from_pymc(pm_dot_model, name="bambi_multi_dot")
        dot_src = export_num(dot_builder)
        self.assertIn("X_1: real[__obs__]", dot_src)
        self.assertIn("X_2: real[__obs__]", dot_src)
        self.assertEqual(dot_builder.extracted_data["X_1"], [-1.0, 0.0, 1.0, 2.0])
        self.assertEqual(dot_builder.extracted_data["X_2"], [0.5, -0.5, 1.5, -1.5])

    def test_varying_slopes_bambi_tensor_constant(self) -> None:
        # Varying-slope graph: `y ~ x + (1 + x | g)` with unnamed 1D & (N, 1) TensorConstants
        intercept = _normal_rv("Intercept", 0.0, 5.0)
        beta_x = _normal_rv("x", 0.0, 2.5)
        sigma = _halfnormal_rv("sigma", 1.0)
        u_int_sigma = _halfnormal_rv("1|g_sigma", 1.0)
        u_int_off = _normal_rv("1|g_offset", 0.0, 1.0, shape=(2,))
        u_slp_sigma = _halfnormal_rv("x|g_sigma", 1.0)
        u_slp_off = _normal_rv("x|g_offset", 0.0, 1.0, shape=(2,))

        u_int = _FakeTensor(
            (2,),
            name="1|g",
            owner=_FakeApply(Elemwise(Mul()), [u_int_off, u_int_sigma]),
        )
        u_slp = _FakeTensor(
            (2,),
            name="x|g",
            owner=_FakeApply(Elemwise(Mul()), [u_slp_off, u_slp_sigma]),
        )

        group_idx = _const_tensor([0, 1, 0, 1], (4,), kind="i")
        x_const_1d = _const_tensor([-1.0, 0.2, 1.1, 2.3], (4,))
        # Also test a (N, 1) column-vector TensorConstant squeezed to (N,)
        x_const_col = _const_tensor([[-1.0], [0.2], [1.1], [2.3]], (4, 1))
        x_const_squeezed = _FakeTensor(
            (4,), owner=_FakeApply(DimShuffle((0,)), [x_const_col])
        )
        y_const = _const_tensor([0.5, 1.2, 2.1, 3.0], (4,))

        u_int_obs = _FakeTensor(
            (4,), owner=_FakeApply(AdvancedSubtensor((0,)), [u_int, group_idx])
        )
        u_slp_obs = _FakeTensor(
            (4,), owner=_FakeApply(AdvancedSubtensor((0,)), [u_slp, group_idx])
        )
        fixed_x = _FakeTensor((4,), owner=_FakeApply(Elemwise(Mul()), [x_const_1d, beta_x]))
        vary_x = _FakeTensor(
            (4,), owner=_FakeApply(Elemwise(Mul()), [u_slp_obs, x_const_squeezed])
        )
        mu = _FakeTensor(
            (4,),
            name="mu",
            owner=_FakeApply(Elemwise(Add()), [intercept, fixed_x, u_int_obs, vary_x]),
        )
        y_rv = _normal_rv("y", mu, sigma, shape=(4,))

        pm_model = _FakePyMcModel(
            name="bambi_varying_slopes",
            coords={"__obs__": range(4), "g__factor_group": ["a", "b"]},
            named_vars_to_dims={
                "1|g_offset": ("g__factor_group",),
                "x|g_offset": ("g__factor_group",),
                "1|g": ("g__factor_group",),
                "x|g": ("g__factor_group",),
                "mu": ("__obs__",),
                "y": ("__obs__",),
            },
            free_RVs=[
                intercept,
                beta_x,
                sigma,
                u_int_sigma,
                u_int_off,
                u_slp_sigma,
                u_slp_off,
            ],
            observed_RVs=[y_rv],
            deterministics=[u_int, u_slp, mu],
            rvs_to_values={y_rv: y_const},
        )
        builder = from_pymc(pm_model, name="bambi_varying_slopes")
        num_src = export_num(builder)
        self.assertIn("v_1_g_offset", num_src)
        self.assertIn("x_g_offset", num_src)
        self.assertIn("idx_2: index[g__factor_group][__obs__]", num_src)
        # Deduplicated constant array: both (4,) and (4, 1) share the same lifted data var!
        self.assertIn("const_1: real[__obs__]", num_src)
        self.assertEqual(builder.extracted_data["const_1"], [-1.0, 0.2, 1.1, 2.3])
        self.assertEqual(builder.extracted_data["idx_2"], [0, 1, 0, 1])

    def test_mismatched_shape_tensor_constant_still_fails_closed(self) -> None:
        # Shape (3,) does not match __obs__ (size 4), so it must still raise NotImplementedError.
        intercept = _normal_rv("Intercept", 0.0, 5.0)
        sigma = _halfnormal_rv("sigma", 1.0)
        bad_const = _const_tensor([1.0, 2.0, 3.0], (3,))
        mu = _FakeTensor(
            (4,),
            name="mu",
            owner=_FakeApply(Elemwise(Add()), [intercept, bad_const]),
        )
        y_rv = _normal_rv("y", mu, sigma, shape=(4,))
        pm_model = _FakePyMcModel(
            name="bad_const_shape",
            coords={"__obs__": range(4)},
            named_vars_to_dims={"mu": ("__obs__",), "y": ("__obs__",)},
            free_RVs=[intercept, sigma],
            observed_RVs=[y_rv],
            deterministics=[mu],
            rvs_to_values={y_rv: _const_tensor([1.0, 2.0, 3.0, 4.0], (4,))},
        )
        with self.assertRaisesRegex(NotImplementedError, "constant array of shape"):
            from_pymc(pm_model, name="bad_const_shape")


class TestPyMcScanAndHsgpUnit(unittest.TestCase):
    def test_duck_typed_bessel_ive_and_maximum(self) -> None:
        orders = PyMcData("orders", dtype="int", dims="M")
        ell = PyMcRV("ell", "LogNormal", 0.0, 1.0)
        z = 1.0 / (4.0 * (ell**2))
        iv = PyMcExpr("bessel_ive", (orders, z))
        clamped = PyMcExpr("maximum", (iv, 1e-12))
        pot = PyMcPotential("psd", PyMcExpr("sum", (clamped,)))
        model = PyMcModel(
            name="bessel_duck",
            coords={"M": 4},
            data=[orders],
            rvs=[ell, pot],
        )
        builder = from_pymc(model, name="bessel_duck")
        src = export_num(builder)
        self.assertIn("bessel_ive(orders, 1 / (4 * ell ^ 2))", src)
        self.assertIn("select(", src)
        import numenomics

        if hasattr(numenomics, "ppl_check"):
            self.assertTrue(builder.check()["ok"])

    def test_live_pytensor_scan_fail_closed_modes(self) -> None:
        try:
            import numpy as np
            import pymc as pm
            import pytensor
            import pytensor.tensor as pt
        except ImportError:
            self.skipTest("pymc is not installed")

        # 1. `until` conditional termination (while loop) must fail closed.
        from pytensor.scan.utils import until as scan_until

        with pm.Model() as m_until:
            z0 = pm.Normal("z0", 0.0, 1.0)
            res, _ = pytensor.scan(
                fn=lambda c: (c + 0.5, scan_until(c > 2.0)),
                outputs_info=[z0],
                n_steps=5,
            )
            pm.Potential("p", res[-1])
        with self.assertRaisesRegex(NotImplementedError, "until|while"):
            from_pymc(m_until)

        # 2. Multi-step taps `[-2, -1]` (mit_sot) must fail closed.
        with pm.Model() as m_taps:
            init2 = pm.Normal("init2", 0.0, 1.0, shape=2)
            res, _ = pytensor.scan(
                fn=lambda c_m2, c_m1: 0.5 * c_m1 + 0.25 * c_m2,
                outputs_info=[{"initial": init2, "taps": [-2, -1]}],
                n_steps=4,
            )
            pm.Potential("p", pt.sum(res))
        with self.assertRaisesRegex(NotImplementedError, "multi-step|tap"):
            from_pymc(m_taps)

        # 3. Shared-variable update inside scan must fail closed.
        sh = pytensor.shared(np.float64(0.0))
        with pm.Model() as m_shared:
            z0 = pm.Normal("z0", 0.0, 1.0)
            res, _ = pytensor.scan(
                fn=lambda c: (c + sh, {sh: sh + 1.0}),
                outputs_info=[z0],
                n_steps=3,
            )
            pm.Potential("p", res[-1])
        with self.assertRaises(NotImplementedError):
            from_pymc(m_shared)

        # 4. Non-unit slice step on sequence must fail closed.
        with pm.Model() as m_step2:
            z0 = pm.Normal("z0", 0.0, 1.0)
            xs = pt.as_tensor_variable(np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
            res, _ = pytensor.scan(
                fn=lambda x, c: c + x,
                sequences=[xs[::2]],
                outputs_info=[z0],
            )
            pm.Potential("p", res[-1])
        with self.assertRaisesRegex(NotImplementedError, "non-unit slice step|step"):
            from_pymc(m_step2)

        # 5. Dynamic parameter order in `bessel_ive` must fail closed at compile/audit time.
        import numenomics
        from pytensor.tensor.math import ive as pt_ive

        if hasattr(numenomics, "ppl_audit"):
            with pm.Model() as m_dyn_ive:
                v = pm.Normal("v", 0.0, 1.0)
                pm.Potential("p", pt_ive(v, 1.5))
            b_dyn = from_pymc(m_dyn_ive)
            with self.assertRaises(Exception):
                b_dyn.audit(b_dyn.extracted_data)


class TestPyMcHardeningUnit(unittest.TestCase):
    """Dependency-free unit tests for P1-7 PyMC importer hardening fixes."""

    def test_constant_bessel_ive_rejects_non_integer_v_and_missing_scipy(self) -> None:
        import builtins
        from unittest import mock
        from numenomics.import_pymc import _constant_bessel_ive

        # 1. Non-integer / bool / non-finite order `v` must raise (never return NaN).
        for bad_v in (0.5, -1.25, float("nan"), float("inf"), True):
            with self.assertRaises(RuntimeError):
                _constant_bessel_ive(bad_v, 1.5)  # type: ignore[arg-type]

        # 2. Missing scipy must raise ImportError (never silently return NaN).
        real_import = builtins.__import__

        def _block_scipy(name: str, *args: object, **kwargs: object) -> object:
            if name == "scipy" or name.startswith("scipy."):
                raise ImportError("simulated missing scipy")
            return real_import(name, *args, **kwargs)

        with mock.patch("builtins.__import__", side_effect=_block_scipy):
            with self.assertRaises(ImportError):
                _constant_bessel_ive(0, 1.5)

    def test_carry_pack_dtype_zero_and_mixed_int_float_and_nit_len_mismatch(self) -> None:
        import numpy as np
        from numenomics.import_pymc import _PyMcTranslator

        tr = _PyMcTranslator.__new__(_PyMcTranslator)
        tr.seq_dims = set()
        tr._scan_counter = 0
        tr._scan_var_dims = {}
        tr._scan_env = {}
        tr._scan_origin_ref = {}
        tr._used_idents = set()
        tr.dims = {}
        tr._num_ident = lambda base: base
        tr._synth_dim = lambda sz, hint, seq=False: hint
        tr._dims_of = lambda e: getattr(e, "dims", ())
        tr._coord_size = lambda d: 3
        tr._resolve_dims = lambda ds: ds
        tr._try_unify_dims = lambda a, b: a

        # 1. `_pack_carry_exprs` / `_unpack_carry_expr` pick `0` vs `0.0` by dtype.
        int_pack = tr._pack_carry_exprs([1, 2], [(), ()], [(), ()], "cp_2", is_int=True)
        self.assertIs(type(int_pack.args[3]), int)
        self.assertEqual(int_pack.args[3], 0)
        flt_pack = tr._pack_carry_exprs([1.0, 2.0], [(), ()], [(), ()], "cp_2", is_int=False)
        self.assertIs(type(flt_pack.args[3]), float)
        self.assertEqual(flt_pack.args[3], 0.0)
        int_unpack = tr._unpack_carry_expr(
            PyMcExpr("ref", name="cp", dims=("cp_3",)), 0, (3,), ("D",), "cp_3", is_int=True
        )
        self.assertIs(type(int_unpack.args[3]), int)
        self.assertEqual(int_unpack.args[3], 0)

        # 2. `_outer_nit_lens != n_steps` must fail closed!
        class _FakeType:
            def __init__(self, dtype: str = "float64") -> None:
                self.dtype = dtype

        class _FakeVar:
            def __init__(self, val: object = None, dtype: str = "float64", ndim: int = 0) -> None:
                self.val = val
                self.type = _FakeType(dtype)
                self.ndim = ndim
                self.owner = None

        class _FakeInfo:
            def __init__(self, n_sit_sot: int, n_nit_sot: int) -> None:
                self.n_seqs = 0
                self.sit_sot_in_slices = [[-1]] * n_sit_sot
                self.n_nit_sot = n_nit_sot
                self.n_non_seqs = 0
                self.mit_mot_in_slices: list[object] = []
                self.mit_mot_out_slices: list[object] = []
                self.mit_sot_in_slices: list[object] = []
                self.n_shared_outs = 0
                self.as_while = False

        tr._eval_const_array = lambda v: np.asarray(v.val) if v.val is not None else None

        n_steps_var = _FakeVar(5, "int64")
        bad_nit_len_var = _FakeVar(3, "int64")  # 3 != 5!
        scan_out_nit = _FakeVar(None, "float64")

        class _FakeScanOpNit:
            info = _FakeInfo(n_sit_sot=0, n_nit_sot=1)
            inner_inputs: list[object] = []
            inner_outputs = [_FakeVar(0.0, "float64")]

        scan_out_nit.owner = type(
            "_Owner",
            (),
            {
                "op": _FakeScanOpNit(),
                "inputs": [n_steps_var, bad_nit_len_var],
                "outputs": [scan_out_nit],
            },
        )()
        with self.assertRaisesRegex(NotImplementedError, "length 3 != n_steps 5"):
            tr._normalize_scan(scan_out_nit, want_final_only=False)

        # 3. Mixed int/float CarryPack must fail closed!
        init_int = _FakeVar(0, "int64", ndim=0)
        init_flt = _FakeVar(0.0, "float64", ndim=0)
        ss_int = _FakeVar(None, "int64", ndim=1)
        ss_flt = _FakeVar(None, "float64", ndim=1)
        tr._unwrap_scan_sit_sot_init = lambda v: init_int if v is ss_int else init_flt
        tr._normalize = lambda v: 0 if v is init_int else 0.0

        c_in_0 = _FakeVar(None, "int64", ndim=0)
        c_in_1 = _FakeVar(None, "float64", ndim=0)
        c_out_0 = _FakeVar(None, "int64", ndim=0)
        c_out_1 = _FakeVar(None, "float64", ndim=0)
        scan_out_c0 = _FakeVar(None, "int64", ndim=1)
        scan_out_c1 = _FakeVar(None, "float64", ndim=1)

        class _FakeScanOpMixed:
            info = _FakeInfo(n_sit_sot=2, n_nit_sot=0)
            inner_inputs = [c_in_0, c_in_1]
            inner_outputs = [c_out_0, c_out_1]

        scan_out_c0.owner = type(
            "_Owner",
            (),
            {
                "op": _FakeScanOpMixed(),
                "inputs": [_FakeVar(4, "int64"), ss_int, ss_flt],
                "outputs": [scan_out_c0, scan_out_c1],
            },
        )()
        with self.assertRaisesRegex(NotImplementedError, "mixed integer and floating-point"):
            tr._normalize_scan(scan_out_c0, want_final_only=True, dropped_init_row=True)


if __name__ == "__main__":
    unittest.main()

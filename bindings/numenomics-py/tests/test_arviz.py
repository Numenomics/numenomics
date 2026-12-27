"""Unit and live tests for `NumFit.to_arviz()` / `numenomics.to_arviz()`."""

from __future__ import annotations

import os
import subprocess
import sys
import types
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numenomics
from numenomics import Normal, NumFit, Positive, Real, model, to_arviz

try:
    import numpy as np

    HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore[assignment]
    HAS_NUMPY = False

try:
    import arviz as az

    HAS_ARVIZ = True
except ImportError:
    az = None  # type: ignore[assignment]
    HAS_ARVIZ = False

try:
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    HAS_JAX = True
except ImportError:
    HAS_JAX = False


def _group_names(idata: Any) -> set[str]:
    if callable(getattr(idata, "groups", None)):
        return set(idata.groups())
    if hasattr(idata, "children"):
        return set(idata.children.keys())
    return {g.lstrip("/") for g in getattr(idata, "groups", ()) if g != "/"}


class _FakeDataContainer:
    """Minimal stand-in returned by mocked `arviz.from_dict` implementations."""

    def __init__(self, groups: dict[str, Any], coords: Any, dims: Any) -> None:
        self.groups_dict = groups
        self.coords = coords
        self.dims = dims
        self.attrs: dict[str, Any] = {}


def _make_synthetic_fit() -> NumFit:
    """Create a 2-chain x 3-draw fit with unique per-(chain, draw, param) values."""
    # Chain 0: draws 0, 1, 2; Chain 1: draws 0, 1, 2 (chain-major order).
    draws = [
        # chain 0
        [10.0, 1.0, 2.0, 0.1, 0.2, 0.3, 0.4],
        [11.0, 1.1, 2.1, 1.1, 1.2, 1.3, 1.4],
        [12.0, 1.2, 2.2, 2.1, 2.2, 2.3, 2.4],
        # chain 1
        [20.0, 3.0, 4.0, 3.1, 3.2, 3.3, 3.4],
        [21.0, 3.1, 4.1, 4.1, 4.2, 4.3, 4.4],
        [22.0, 3.2, 4.2, 5.1, 5.2, 5.3, 5.4],
    ]
    payload: dict[str, Any] = {
        "schema_version": "numfit/v1",
        "model_name": "synthetic",
        "model_hash": "deadbeef1234",
        "num_source": "",
        "dim_sizes": {"G": 2},
        "orig_dim": 7,
        "reduced_dim": 7,
        "explain_text": "synthetic",
        "certificates_verified": 1,
        "param_names": ["mu", "a[0]", "a[1]", "M[0,0]", "M[0,1]", "M[1,0]", "M[1,1]"],
        "draws": draws,
        "summaries": [],
        "divergences": 0,
        "chains": 2,
        "warmup": 10,
        "draws_per_chain": 3,
        "sample_stats": {
            "energy": [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
            "treedepth": [[3, 4, 3], [5, 4, 3]],
        },
    }
    return NumFit(payload)


class TestArvizImportHint(unittest.TestCase):
    def test_missing_arviz_raises_clear_install_hint(self) -> None:
        fit = _make_synthetic_fit()
        with mock.patch.dict(sys.modules, {"arviz": None}):
            with self.assertRaisesRegex(ImportError, r"pip install 'numenomics\[arviz\]'"):
                fit.to_arviz()

    def test_import_numenomics_keeps_numpy_and_arviz_lazy(self) -> None:
        pkg_root = str(Path(__file__).resolve().parents[1])
        env = dict(os.environ)
        env["PYTHONPATH"] = (
            f"{pkg_root}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else pkg_root
        )
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, numenomics; "
                "assert 'numpy' not in sys.modules, 'numpy eagerly imported'; "
                "assert 'arviz' not in sys.modules, 'arviz eagerly imported'",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)


@unittest.skipUnless(HAS_NUMPY, "numpy is not installed")
class TestArvizVersionDispatch(unittest.TestCase):
    def test_dispatches_arviz_v0_keyword_signature(self) -> None:
        fit = _make_synthetic_fit()
        captured: dict[str, Any] = {}

        def fake_from_dict_v0(
            *,
            posterior: Any = None,
            sample_stats: Any = None,
            log_likelihood: Any = None,
            observed_data: Any = None,
            coords: Any = None,
            dims: Any = None,
        ) -> _FakeDataContainer:
            captured["posterior"] = posterior
            captured["sample_stats"] = sample_stats
            captured["log_likelihood"] = log_likelihood
            captured["observed_data"] = observed_data
            captured["coords"] = coords
            captured["dims"] = dims
            return _FakeDataContainer(
                {
                    "posterior": posterior,
                    "sample_stats": sample_stats,
                    "log_likelihood": log_likelihood,
                    "observed_data": observed_data,
                },
                coords,
                dims,
            )

        fake_az = types.ModuleType("arviz")
        fake_az.__version__ = "0.21.0"  # type: ignore[attr-defined]
        fake_az.from_dict = fake_from_dict_v0  # type: ignore[attr-defined]

        with mock.patch.dict(sys.modules, {"arviz": fake_az}):
            idata = fit.to_arviz(
                coords={"G": ["g0", "g1"]},
                dims={"a": ["G"]},
                observed_data={"y": np.array([1.0, 2.0, 3.0])},
                log_likelihood={"y": np.ones((2, 3, 3)) * -0.5},
            )

        self.assertIsInstance(idata, _FakeDataContainer)
        np.testing.assert_allclose(
            captured["posterior"]["mu"],
            [[10.0, 11.0, 12.0], [20.0, 21.0, 22.0]],
        )
        self.assertEqual(captured["posterior"]["a"].shape, (2, 3, 2))
        self.assertEqual(captured["posterior"]["M"].shape, (2, 3, 2, 2))
        self.assertIn("diverging", captured["sample_stats"])
        self.assertIn("tree_depth", captured["sample_stats"])
        self.assertEqual(captured["log_likelihood"]["y"].shape, (2, 3, 3))
        np.testing.assert_allclose(captured["observed_data"]["y"], [1.0, 2.0, 3.0])
        self.assertEqual(captured["coords"], {"G": ["g0", "g1"]})
        self.assertEqual(captured["dims"], {"a": ["G"]})
        self.assertEqual(idata.attrs["model_name"], "synthetic")
        self.assertEqual(idata.attrs["certificates_verified"], 1)

    def test_dispatches_arviz_v1_nested_dict_signature(self) -> None:
        fit = _make_synthetic_fit()
        captured: dict[str, Any] = {}

        def fake_from_dict_v1(
            data: dict[str, Any],
            *,
            name: Any = None,
            coords: Any = None,
            dims: Any = None,
            attrs: Any = None,
        ) -> _FakeDataContainer:
            captured["data"] = data
            captured["coords"] = coords
            captured["dims"] = dims
            return _FakeDataContainer(data, coords, dims)

        fake_az = types.ModuleType("arviz")
        fake_az.__version__ = "1.4.0"  # type: ignore[attr-defined]
        fake_az.from_dict = fake_from_dict_v1  # type: ignore[attr-defined]

        with mock.patch.dict(sys.modules, {"arviz": fake_az}):
            idata = fit.to_arviz(
                coords={"G": ["g0", "g1"]},
                dims={"a": ["G"]},
                observed_data={"y": np.array([1.0, 2.0, 3.0])},
                log_likelihood={"y": np.ones((2, 3, 3)) * -0.5},
            )

        self.assertIsInstance(idata, _FakeDataContainer)
        self.assertEqual(
            set(captured["data"].keys()),
            {"posterior", "sample_stats", "log_likelihood", "observed_data"},
        )
        np.testing.assert_allclose(
            captured["data"]["posterior"]["mu"],
            [[10.0, 11.0, 12.0], [20.0, 21.0, 22.0]],
        )
        np.testing.assert_allclose(
            captured["data"]["posterior"]["M"][0, 0],
            [[0.1, 0.2], [0.3, 0.4]],
        )
        self.assertFalse(bool(captured["data"]["sample_stats"]["diverging"].any()))
        self.assertEqual(captured["coords"], {"G": ["g0", "g1"]})
        self.assertEqual(captured["dims"], {"a": ["G"]})
        self.assertEqual(idata.attrs["model_name"], "synthetic")
        self.assertEqual(idata.attrs["model_hash"], "deadbeef1234")

    def test_opaque_wrapper_falls_back_to_arviz_major_version(self) -> None:
        fit = _make_synthetic_fit()
        calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

        def opaque_from_dict(*args: Any, **kwargs: Any) -> _FakeDataContainer:
            calls.append((args, kwargs))
            return _FakeDataContainer({}, kwargs.get("coords"), kwargs.get("dims"))

        fake_az = types.ModuleType("arviz")
        fake_az.__version__ = "1.4.0"  # type: ignore[attr-defined]
        fake_az.from_dict = opaque_from_dict  # type: ignore[attr-defined]

        with mock.patch.dict(sys.modules, {"arviz": fake_az}):
            fit.to_arviz()

        self.assertEqual(len(calls), 1)
        pos_args, kw_args = calls[0]
        self.assertEqual(len(pos_args), 1)
        self.assertIn("posterior", pos_args[0])
        self.assertNotIn("posterior", kw_args)


@unittest.skipUnless(HAS_ARVIZ and HAS_NUMPY, "arviz and numpy are not installed")
class TestArvizConversion(unittest.TestCase):
    def test_chain_order_grouping_and_sample_stats(self) -> None:
        fit = _make_synthetic_fit()
        idata = fit.to_arviz(
            coords={"G": ["g0", "g1"]},
            dims={"a": ["G"]},
            observed_data={"y": np.array([1.0, 2.0, 3.0])},
            log_likelihood={"y": np.ones((2, 3, 3)) * -0.5},
        )
        groups = _group_names(idata)
        self.assertIn("posterior", groups)
        self.assertIn("sample_stats", groups)
        self.assertIn("log_likelihood", groups)
        self.assertIn("observed_data", groups)

        # Exact chain-major ordering check!
        np.testing.assert_allclose(
            idata.posterior["mu"].values,
            [[10.0, 11.0, 12.0], [20.0, 21.0, 22.0]],
        )
        np.testing.assert_allclose(
            idata.posterior["a"].values[0, 1],
            [1.1, 2.1],
        )
        np.testing.assert_allclose(
            idata.posterior["a"].values[1, 2],
            [3.2, 4.2],
        )
        self.assertEqual(list(idata.posterior.coords["G"].values), ["g0", "g1"])
        self.assertEqual(idata.posterior["M"].shape, (2, 3, 2, 2))
        np.testing.assert_allclose(
            idata.posterior["M"].values[0, 0],
            [[0.1, 0.2], [0.3, 0.4]],
        )

        # sample_stats checks
        self.assertEqual(idata.sample_stats["diverging"].shape, (2, 3))
        self.assertFalse(bool(idata.sample_stats["diverging"].values.any()))
        np.testing.assert_allclose(
            idata.sample_stats["energy"].values,
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        )
        np.testing.assert_array_equal(
            idata.sample_stats["tree_depth"].values,
            [[3, 4, 3], [5, 4, 3]],
        )
        self.assertEqual(idata.attrs["model_name"], "synthetic")
        self.assertEqual(idata.attrs["certificates_verified"], 1)

        # Core ArviZ diagnostics work cleanly on both 0.x InferenceData and 1.x DataTree.
        summary_df = az.summary(idata)
        self.assertIn("mu", summary_df.index)
        rhat = az.rhat(idata)
        ess = az.ess(idata)
        self.assertIsNotNone(rhat)
        self.assertIsNotNone(ess)

    def test_default_to_arviz_without_optional_kwargs(self) -> None:
        fit = _make_synthetic_fit()
        idata = fit.to_arviz()
        groups = _group_names(idata)
        self.assertIn("posterior", groups)
        self.assertIn("sample_stats", groups)
        np.testing.assert_allclose(
            idata.posterior["mu"].values,
            [[10.0, 11.0, 12.0], [20.0, 21.0, 22.0]],
        )
        summary_df = az.summary(idata)
        self.assertIn("mu", summary_df.index)

    @unittest.skipUnless(hasattr(numenomics, "ppl_sample"), "native ppl_sample not built")
    def test_live_numfit_to_arviz_with_log_likelihood_and_loo(self) -> None:
        with model("linreg") as m:
            N = m.dim_set("N")
            x = m.data("x", Real[N])
            y = m.data("y", Real[N])
            a = m.rv("a", Normal(0.0, 3.0))
            b = m.rv("b", Normal(0.0, 3.0))
            s = m.rv("s", Normal(0.0, 2.0).trunc(0.0, None), support=Positive)
            with m.plate("i", N) as i:
                m.observe(y[i], Normal(a + b * x[i], s))

        data = {
            "dims": {"N": 8},
            "x": [-2.0, -1.2, -0.5, 0.0, 0.4, 1.0, 1.6, 2.3],
            "y": [-3.1, -1.5, -0.2, 0.8, 1.5, 2.7, 3.9, 5.1],
        }
        fit = m.sample(data, chains=2, warmup=80, draws=80, seed=42)
        idata = fit.to_arviz(data=data)

        groups = _group_names(idata)
        self.assertIn("posterior", groups)
        self.assertIn("sample_stats", groups)
        self.assertIn("log_likelihood", groups)
        self.assertIn("observed_data", groups)

        self.assertEqual(idata.posterior["a"].shape, (2, 80))
        self.assertEqual(idata.log_likelihood["y"].shape, (2, 80, 8))
        np.testing.assert_allclose(idata.observed_data["y"].values, data["y"])

        summary_df = az.summary(idata)
        self.assertIn("a", summary_df.index)
        self.assertIn("b", summary_df.index)
        self.assertIn("s", summary_df.index)

        # ArviZ LOO works directly on our populated log_likelihood group (0.x `.elpd_loo`, 1.x `.elpd`).
        loo_res = az.loo(idata)
        elpd_val = getattr(loo_res, "elpd_loo", getattr(loo_res, "elpd", None))
        self.assertIsNotNone(elpd_val)
        self.assertTrue(np.isfinite(float(elpd_val)))

    @unittest.skipUnless(
        HAS_JAX and hasattr(numenomics, "run_callback_nuts"),
        "jax and native run_callback_nuts required",
    )
    def test_sample_jax_to_arviz_integration(self) -> None:
        fit = numenomics.sample_jax(
            lambda p: -0.5 * p["mu"] ** 2 - 0.5 * jnp.sum(p["v"] ** 2),
            {"mu": 0.0, "v": jnp.zeros(2)},
            chains=2,
            warmup=60,
            draws=60,
            seed=11,
        )
        idata = to_arviz(fit)
        self.assertEqual(idata.posterior["mu"].shape, (2, 60))
        self.assertEqual(idata.posterior["v"].shape, (2, 60, 2))
        self.assertIn("e_bfmi", idata.attrs)
        self.assertEqual(len(idata.attrs["e_bfmi"]), 2)


if __name__ == "__main__":
    unittest.main()

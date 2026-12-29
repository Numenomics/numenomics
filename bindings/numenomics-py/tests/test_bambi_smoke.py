"""Live Bambi smoke tests verifying exact log-density parity via `from_pymc()`."""

from __future__ import annotations

import json
import unittest
from typing import Any

import numpy as np

import numenomics
from numenomics import from_pymc

try:
    import bambi as bmb
    import pandas as pd
    import pymc as pm

    HAS_BAMBI = True
except ImportError:
    HAS_BAMBI = False

HAS_NATIVE_DENSITY = hasattr(numenomics, "ppl_log_density")


def _eval_pymc_constrained_logp(pm_model: Any, constrained_point: dict[str, Any]) -> float:
    """Evaluate PyMC's exact constrained joint log-density `log p(theta, y)` (no Jacobian)."""
    # Build unconstrained input point for `compile_logp(jacobian=False)` using each RV's transform.
    unc_point: dict[str, Any] = {}
    for rv in pm_model.free_RVs:
        val_var = pm_model.rvs_to_values[rv]
        raw_val = np.asarray(constrained_point[rv.name], dtype=np.float64)
        transform = pm_model.rvs_to_transforms.get(rv)
        if transform is not None:
            unc_val = transform.forward(raw_val, *rv.owner.inputs).eval()
            unc_point[val_var.name] = np.asarray(unc_val, dtype=np.float64)
        else:
            unc_point[val_var.name] = raw_val
    return float(pm_model.compile_logp(jacobian=False)(unc_point))


def _eval_num_logp(source: str, data: dict[str, Any], params: dict[str, Any]) -> float:
    doc = json.loads(
        numenomics.ppl_log_density(source, json.dumps(data), json.dumps(params))
    )
    if doc["status"] != "finite":
        raise AssertionError(f".num log_density was not finite: {doc}\n{source}")
    return float(doc["log_density"])


@unittest.skipUnless(HAS_BAMBI, "bambi and pymc are not installed")
class TestBambiLiveSmoke(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(42)
        n = 16
        self.df = pd.DataFrame(
            {
                "x": rng.normal(size=n),
                "z": rng.normal(size=n),
                "g": pd.Categorical(["a", "b", "c", "d"] * (n // 4)),
                "y": rng.normal(loc=1.5, scale=0.8, size=n),
                "y_bin": rng.integers(0, 2, size=n),
            }
        )

    def assert_bambi_parity(
        self,
        formula: str,
        family: str,
        points: list[dict[str, Any]],
        *,
        atol: float = 1e-6,
    ) -> tuple[Any, str]:
        bm = bmb.Model(formula, self.df, family=family)
        bm.build()
        pm_model = bm.backend.model
        builder = from_pymc(pm_model, name="bambi_smoke")
        source = builder.export_num()

        if hasattr(numenomics, "ppl_check"):
            checked = builder.check()
            self.assertTrue(checked["ok"], f"{json.dumps(checked, indent=2)}\n{source}")

        if HAS_NATIVE_DENSITY:
            data = builder.extracted_data
            nmap = builder.name_map
            for pt in points:
                pymc_lp = _eval_pymc_constrained_logp(pm_model, pt)
                num_params = {
                    nmap.get(k, k): (
                        float(np.asarray(v).item())
                        if np.asarray(v).ndim == 0
                        else np.asarray(v, dtype=np.float64).tolist()
                    )
                    for k, v in pt.items()
                }
                num_lp = _eval_num_logp(source, data, num_params)
                self.assertAlmostEqual(
                    num_lp,
                    pymc_lp,
                    delta=atol,
                    msg=(
                        f"Bambi ({formula}, {family}) log-density mismatch: "
                        f"num={num_lp:.12f} vs pymc={pymc_lp:.12f}\n{source}"
                    ),
                )
        return builder, source

    def test_bambi_linear_regression(self) -> None:
        builder, _ = self.assert_bambi_parity(
            "y ~ x",
            "gaussian",
            [
                {"Intercept": 1.2, "x": 0.4, "sigma": 0.9},
                {"Intercept": 0.5, "x": -0.7, "sigma": 1.6},
            ],
        )
        if hasattr(numenomics, "ppl_sample"):
            fit = builder.sample(builder.extracted_data, chains=2, warmup=40, draws=40, seed=42)
            self.assertEqual(len(fit.draws), 80)

    def test_bambi_multi_predictor_linear_regression(self) -> None:
        self.assert_bambi_parity(
            "y ~ x + z",
            "gaussian",
            [
                {"Intercept": 1.1, "x": 0.3, "z": -0.5, "sigma": 0.8},
                {"Intercept": -0.2, "x": -0.8, "z": 0.9, "sigma": 1.4},
            ],
        )

    def test_bambi_logistic_glm(self) -> None:
        self.assert_bambi_parity(
            "y_bin ~ x",
            "bernoulli",
            [
                {"Intercept": 0.2, "x": 0.7},
                {"Intercept": -0.6, "x": -0.3},
            ],
        )

    def test_bambi_hierarchical_varying_intercepts(self) -> None:
        builder, src = self.assert_bambi_parity(
            "y ~ x + (1|g)",
            "gaussian",
            [
                {
                    "Intercept": 1.0,
                    "x": 0.3,
                    "sigma": 0.7,
                    "1|g_sigma": 0.5,
                    "1|g_offset": [0.2, -0.4, 0.1, 0.3],
                },
                {
                    "Intercept": 1.8,
                    "x": -0.5,
                    "sigma": 1.2,
                    "1|g_sigma": 1.1,
                    "1|g_offset": [-0.3, 0.6, -0.1, 0.5],
                },
            ],
        )
        self.assertIn("v_1_g_sigma", src)
        self.assertIn("v_1_g_offset", src)
        if hasattr(numenomics, "ppl_audit"):
            aud = builder.audit(builder.extracted_data)
            self.assertTrue(aud["passed"], aud)

    def test_bambi_hierarchical_varying_slopes(self) -> None:
        builder, src = self.assert_bambi_parity(
            "y ~ x + (1 + x|g)",
            "gaussian",
            [
                {
                    "Intercept": 1.0,
                    "x": 0.3,
                    "sigma": 0.7,
                    "1|g_sigma": 0.5,
                    "1|g_offset": [0.2, -0.4, 0.1, 0.3],
                    "x|g_sigma": 0.4,
                    "x|g_offset": [-0.2, 0.3, -0.1, 0.4],
                },
                {
                    "Intercept": 1.8,
                    "x": -0.5,
                    "sigma": 1.2,
                    "1|g_sigma": 1.1,
                    "1|g_offset": [-0.3, 0.6, -0.1, 0.5],
                    "x|g_sigma": 0.8,
                    "x|g_offset": [0.4, -0.5, 0.2, -0.3],
                },
            ],
        )
        self.assertIn("v_1_g_sigma", src)
        self.assertIn("x_g_sigma", src)
        if hasattr(numenomics, "ppl_audit"):
            aud = builder.audit(builder.extracted_data)
            self.assertTrue(aud["passed"], aud)


if __name__ == "__main__":
    unittest.main()

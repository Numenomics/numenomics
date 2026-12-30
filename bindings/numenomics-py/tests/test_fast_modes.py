"""Tests for Cascade default sampling + fast modes (optimize, laplace, pathfinder)."""

from __future__ import annotations

import json
import math
import unittest
from pathlib import Path
from unittest import mock

import numenomics
from numenomics import ppl

NORMAL_NUM = """
model normal_known[N](y: real[N]) {
    mu: real ~ normal(0, 2)
    plate i in N {
        observe y[i] ~ normal(mu, 1)
    }
    emit mu_sq = mu * mu
}
"""

HIER_NUM = """
model hier_py[J](y: real[J], sigma: positive[J]) {
    mu: real ~ normal(0, 5)
    tau: positive ~ half_normal(2)
    plate j in J {
        theta[j]: real ~ normal(mu, tau)
        observe y[j] ~ normal(theta[j], sigma[j])
    }
    emit school_shift = theta - mu
}
"""

NORMAL_DATA = {"dims": {"N": 4}, "y": [2.0, 3.0, 2.5, 3.5]}
HIER_DATA = {
    "dims": {"J": 4},
    "y": [2.0, -1.0, 4.0, 1.0],
    "sigma": [1.0, 1.0, 1.0, 1.0],
}


class TestFastModesApi(unittest.TestCase):
    def test_top_level_exports_exist(self) -> None:
        for name in ("sample_num", "optimize_num", "laplace_num", "pathfinder_num"):
            self.assertTrue(hasattr(numenomics, name), f"missing export {name}")
            self.assertIn(name, numenomics.__all__)

    @mock.patch.object(ppl, "_native_module", lambda: None)
    def test_invalid_mode_rejected(self) -> None:
        with self.assertRaises(ValueError):
            numenomics.sample_num(NORMAL_NUM, NORMAL_DATA, mode="bogus")

    def test_laplace_has_no_jacobian_toggle(self) -> None:
        with self.assertRaises(TypeError):
            numenomics.laplace_num(NORMAL_NUM, NORMAL_DATA, jacobian=False)  # type: ignore[call-arg]

    @mock.patch.object(ppl, "_native_module", lambda: None)
    def test_cli_fallback_fast_modes_mocked(self) -> None:
        seen: list[list[str]] = []

        def fake_cli(args: list[str], **_: object) -> str:
            seen.append(args)
            cmd = args[0]
            if cmd == "optimize":
                return json.dumps(
                    {
                        "ok": True,
                        "model_name": "normal_known",
                        "engine": "optimize",
                        "jacobian": False,
                        "converged": True,
                        "grad_norm": 1e-10,
                        "log_density": -5.0,
                        "params": {"mu": [2.5]},
                        "emits": {"mu_sq": [6.25]},
                    }
                )
            fit_path = Path(args[args.index("--save-fit") + 1])
            engine = cmd if cmd != "sample" else args[args.index("--mode") + 1]
            payload = {
                "schema_version": "numfit/v1",
                "model_name": "normal_known",
                "model_hash": "abc",
                "num_source": NORMAL_NUM,
                "dim_sizes": {"N": 4},
                "orig_dim": 1,
                "reduced_dim": 1,
                "explain_text": "",
                "certificates_verified": 0,
                "param_names": ["mu"],
                "draws": [[2.5], [2.6]],
                "summaries": [],
                "divergences": 0,
                "chains": 1,
                "warmup": 0,
                "draws_per_chain": 2,
                "engine": engine,
                "pareto_k": 0.1 if engine == "pathfinder" else None,
                "laplace_log_z": -6.5 if engine == "laplace" else None,
                "log_det_cov": -1.2 if engine == "laplace" else None,
                "hessian_method": "exact_hvp" if engine == "laplace" else None,
                "hessian_regularized": False if engine == "laplace" else None,
            }
            fit_path.write_text(json.dumps(payload), encoding="utf-8")
            return "ok"

        with mock.patch.object(ppl, "_run_cli", fake_cli):
            opt = numenomics.optimize_num(NORMAL_NUM, NORMAL_DATA, jacobian=False)
            self.assertEqual(opt["engine"], "optimize")
            self.assertIn("--no-jacobian", seen[-1])

            lap = numenomics.laplace_num(NORMAL_NUM, NORMAL_DATA, draws=50)
            self.assertEqual(lap.engine, "laplace")
            self.assertAlmostEqual(lap.laplace_log_z or 0.0, -6.5)
            self.assertAlmostEqual(lap.log_det_cov or 0.0, -1.2)
            self.assertEqual(lap.hessian_method, "exact_hvp")
            self.assertIs(lap.hessian_regularized, False)
            self.assertNotIn("--no-jacobian", seen[-1])

            pf = numenomics.pathfinder_num(NORMAL_NUM, NORMAL_DATA, paths=2, draws=50)
            self.assertEqual(pf.engine, "pathfinder")
            self.assertAlmostEqual(pf.pareto_k or 0.0, 0.1)

            nuts_fit = numenomics.sample_num(NORMAL_NUM, NORMAL_DATA, mode="nuts", chains=2, draws=10)
            self.assertEqual(nuts_fit.engine, "nuts")
            self.assertIn("nuts", seen[-1])

    @mock.patch.object(ppl, "_native_module", lambda: None)
    def test_end_to_end_cli_cascade_and_fast_modes(self) -> None:
        try:
            ppl._find_cli_binary()
        except RuntimeError as err:
            self.skipTest(str(err))

        fit = numenomics.sample_num(NORMAL_NUM, NORMAL_DATA, chains=2, warmup=40, draws=60, seed=42)
        self.assertEqual(fit.engine, "cascade")
        self.assertEqual(len(fit.draws), 120)

        opt = numenomics.optimize_num(NORMAL_NUM, NORMAL_DATA, seed=42)
        self.assertTrue(opt["converged"])
        self.assertLess(opt["grad_norm"], 1e-6)
        self.assertAlmostEqual(opt["params"]["mu"][0], 11.0 / 4.25, places=6)

        lap = numenomics.laplace_num(HIER_NUM, HIER_DATA, draws=200, seed=42)
        self.assertEqual(lap.engine, "laplace")
        self.assertEqual(len(lap.draws), 200)
        self.assertTrue(math.isfinite(lap.laplace_log_z or float("nan")))
        self.assertIsNotNone(lap.hessian_method)
        self.assertIs(lap.hessian_regularized, False)
        self.assertIn("theta[0]", lap.param_names)
        self.assertIn("school_shift[0]", lap.param_names)

        pf = numenomics.pathfinder_num(HIER_NUM, HIER_DATA, paths=4, draws=200, seed=42)
        self.assertEqual(pf.engine, "pathfinder")
        self.assertEqual(len(pf.draws), 200)
        self.assertTrue(math.isfinite(pf.pareto_k or float("nan")))
        self.assertIn("theta[0]", pf.param_names)
        self.assertIn("school_shift[0]", pf.param_names)


if __name__ == "__main__":
    unittest.main()

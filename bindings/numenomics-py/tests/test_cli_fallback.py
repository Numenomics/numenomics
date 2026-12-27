"""`sample()` without the native extension must return a complete `NumFit` (#194)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest import mock

from numenomics import ppl

DATA = {"dims": {"N": 4}, "y": [1.0, 1.2, 2.0, 2.1]}


def _model() -> ppl.ModelBuilder:
    m = ppl.model("m")
    m.dim_set("N")
    y = m.data("y", ppl.Real["N"])
    mu = m.rv("mu", ppl.Normal(0, 5))
    with m.plate("i", "N") as i:
        m.observe(y[i], ppl.Normal(mu, 1))
    return m


@mock.patch.object(ppl, "_native_module", lambda: None)
class TestCliFallback(unittest.TestCase):
    def test_sample_returns_the_saved_artifact(self) -> None:
        saved = {"schema_version": "numfit/v1", "draws": [[0.5]], "summaries": [{"q05": 0.1}]}
        paths: list[Path] = []

        def run_cli(args: list[str], **_: object) -> str:
            self.assertNotIn("--json", args)
            paths.append(Path(args[args.index("--save-fit") + 1]))
            paths[0].write_text(json.dumps(saved), encoding="utf-8")
            return "Model: m"

        with mock.patch.object(ppl, "_run_cli", run_cli):
            fit = _model().sample(DATA)
        self.assertEqual(fit.to_dict(), saved)
        self.assertFalse(paths[0].exists())

    def test_downstream_helpers_accept_the_fit(self) -> None:
        try:
            ppl._find_cli_binary()
        except RuntimeError as err:
            self.skipTest(str(err))
        fit = _model().sample(DATA, chains=2, warmup=50, draws=50, seed=7)
        self.assertEqual(len(fit.draws), 100)
        self.assertEqual(fit.dim_sizes, {"N": 4})
        self.assertEqual(fit.param_names, ["mu"])
        for summary in fit.summaries:
            self.assertLessEqual(summary["q05"], summary["q50"])
            self.assertLessEqual(summary["q50"], summary["q95"])
        self.assertEqual(len(fit.loo(DATA)["pointwise_elpd"]), 4)
        self.assertTrue(fit.priorsense(DATA))
        for kind in ("linpred", "epred", "predict"):
            self.assertEqual(fit.predict({"dims": {"N": 4}}, kind=kind)["kind"], kind)
        self.assertIn(f"dims={fit.orig_dim}->{fit.reduced_dim}", repr(fit))

    def test_loo_compare_cli_fallback_mocked(self) -> None:
        fake_loo = {
            "model_name": "m",
            "n_draws": 10,
            "n_obs": 2,
            "elpd_loo": -3.0,
            "se_elpd_loo": 0.5,
            "p_loo": 0.4,
            "elpd_waic": -3.0,
            "p_waic": 0.4,
            "max_pareto_k": 0.1,
            "n_k_good": 2,
            "n_k_ok": 0,
            "n_k_bad": 0,
            "n_k_very_bad": 0,
            "pointwise_elpd": [-1.5, -1.5],
            "pointwise_pareto_k": [0.1, 0.1],
        }
        expected_cli_out = {
            "ok": True,
            "n_obs": 2,
            "comparison": [{"name": "a", "elpd_diff": 0.0, "se_diff": 0.0}],
            "stacking_weights": {"a": 1.0},
        }
        seen_args: list[list[str]] = []

        def run_cli(args: list[str], **_: object) -> str:
            seen_args.append(args)
            loos_path = Path(args[args.index("--loos") + 1])
            loaded = json.loads(loos_path.read_text(encoding="utf-8"))
            self.assertEqual(list(loaded.keys()), ["a"])
            return json.dumps(expected_cli_out)

        with mock.patch.object(ppl, "_run_cli", run_cli):
            res = ppl.loo_compare({"a": fake_loo})
        self.assertEqual(seen_args[0][0], "loo-compare")
        self.assertIn("--json", seen_args[0])
        self.assertEqual(res["comparison"], expected_cli_out["comparison"])
        self.assertEqual(res["stacking_weights"], expected_cli_out["stacking_weights"])

    def test_loo_compare_cli_fallback_end_to_end(self) -> None:
        try:
            ppl._find_cli_binary()
        except RuntimeError as err:
            self.skipTest(str(err))
        m_good = _model()
        m_bad = ppl.model("m_bad")
        m_bad.dim_set("N")
        y = m_bad.data("y", ppl.Real["N"])
        mu = m_bad.rv("mu", ppl.Normal(20, 0.1))
        with m_bad.plate("i", "N") as i:
            m_bad.observe(y[i], ppl.Normal(mu, 1))

        fit_good = m_good.sample(DATA, chains=2, warmup=50, draws=50, seed=7)
        fit_bad = m_bad.sample(DATA, chains=2, warmup=50, draws=50, seed=7)
        loo_good = fit_good.loo(DATA)
        loo_bad = fit_bad.loo(DATA)

        cmp_res = ppl.loo_compare({"good": loo_good, "bad": loo_bad})
        rows = cmp_res["comparison"]
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["name"], "good")
        self.assertEqual(rows[0]["elpd_diff"], 0.0)
        self.assertLess(rows[1]["elpd_diff"], 0.0)
        self.assertGreater(rows[1]["se_diff"], 0.0)
        weights = cmp_res["stacking_weights"]
        self.assertAlmostEqual(sum(weights.values()), 1.0, places=6)
        self.assertGreater(weights["good"], weights["bad"])


if __name__ == "__main__":
    unittest.main()

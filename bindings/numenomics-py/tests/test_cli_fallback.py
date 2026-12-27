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


if __name__ == "__main__":
    unittest.main()

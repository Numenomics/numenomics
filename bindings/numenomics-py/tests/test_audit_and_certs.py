"""Regression tests for native `ppl_audit()` and Pass 5 `certificates_verified` (#215)."""

from __future__ import annotations

import json
import unittest

import numenomics
from numenomics import ppl


VEC_AUDIT_SRC = """
model vec_audit[K](y: real[K]) {
    a: real[K] ~ normal(0, 2)
    plate k in K { observe y[k] ~ normal(a[k], 1.0) }
}
"""
VEC_AUDIT_DATA = {"dims": {"K": 3}, "y": [0.1, 0.2, 0.3]}

GLMM_NC_SRC = """
model glmm_nc[G, N](g: index[G][N], y: int[N]) {
    mu ~ normal(0, 2)
    tau: positive ~ half_normal(1)
    plate j in G { u[j] ~ normal(mu, tau) }
    plate i in N { observe y[i] ~ bernoulli_logit(u[g[i]]) }
}
"""
GLMM_NC_DATA = {
    "dims": {"G": 3, "N": 6},
    "g": [0, 0, 1, 1, 2, 2],
    "y": [1, 0, 1, 1, 0, 0],
}

STRUCTURED_SRC = """
model structured[K](y: real[K]) {
    theta: simplex[K] ~ dirichlet(ones(K))
    L: chol_corr[K] ~ lkj_corr_chol(2.0)
    plate k in K { observe y[k] ~ normal(theta[k], 1.0) }
}
"""
STRUCTURED_DATA = {"dims": {"K": 3}, "y": [0.2, 0.4, 0.3]}


class TestAuditAndCertificates(unittest.TestCase):
    def setUp(self) -> None:
        if not hasattr(numenomics, "ppl_audit"):
            self.skipTest("native `numenomics._numenomics` extension is not built")

    def test_ppl_audit_handles_surviving_vector_param(self) -> None:
        report = json.loads(numenomics.ppl_audit(VEC_AUDIT_SRC, json.dumps(VEC_AUDIT_DATA)))
        self.assertTrue(report["passed"], report)
        self.assertLess(report["max_diff"], report["tolerance"])
        self.assertTrue(report["receipt"]["all_certificates_verified"])

    def test_pass5_non_centering_audit_and_sample_certificates_verified(self) -> None:
        audit = json.loads(numenomics.ppl_audit(GLMM_NC_SRC, json.dumps(GLMM_NC_DATA)))
        self.assertTrue(audit["passed"], audit)
        self.assertLess(audit["max_diff"], audit["tolerance"])
        self.assertEqual(audit["certificates_verified"], 1)
        self.assertEqual(audit["certificates"][0]["pass"], 5)
        self.assertEqual(audit["certificates"][0]["rule_id"], "non_center_chart")

        fit_json = numenomics.ppl_sample(
            GLMM_NC_SRC,
            json.dumps(GLMM_NC_DATA),
            chains=2,
            warmup=30,
            draws=30,
            seed=42,
        )
        fit = ppl.NumFit.from_json(fit_json)
        self.assertEqual(fit.certificates_verified, 1)

    def test_ppl_audit_handles_simplex_and_chol_corr(self) -> None:
        report = json.loads(
            numenomics.ppl_audit(STRUCTURED_SRC, json.dumps(STRUCTURED_DATA))
        )
        self.assertTrue(report["passed"], report)
        self.assertLess(report["max_diff"], report["tolerance"])


if __name__ == "__main__":
    unittest.main()

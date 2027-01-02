"""End-to-end tests for pure-Rust `numenomics.sbi` Python bindings (native & CLI fallback)."""

from __future__ import annotations

from collections import UserDict
import json
import math
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from numenomics import Prism, compare_models, escalate, ppl, sbi, verify_artifact, verify_policy


def _has_sbi_backend() -> bool:
    if sbi._native_sbi() is not None:
        return True
    try:
        ppl._find_cli_binary()
        return True
    except RuntimeError:
        return False


class TestNumenomicsSbi(unittest.TestCase):
    def setUp(self) -> None:
        if not _has_sbi_backend():
            self.skipTest("neither compiled `_numenomics` SBI extension nor `numenomics` CLI binary found")

    def test_fit_verify_sample_prior_shift_log_prob_diagnose_and_fail_closed(self) -> None:
        prism = Prism.from_simulator(
            prior_fn=lambda n, rng: rng.uniform(0.1, 0.9, size=(n, 1)),
            simulator_fn=lambda th, rng: th + 0.12 * rng.standard_normal(th.shape),
            n_sim=80,
            supports=[{"bounded": [0.0, 1.0]}],
            epochs=6,
            hidden=12,
            seed=7,
        )
        receipt = prism.verify()
        self.assertEqual(receipt["status"], "ACCEPTED")
        self.assertEqual(receipt["payload_kind"], "Prism")
        self.assertEqual(receipt["capability"], "NormalizedPosterior")

        # Save / load roundtrip
        with tempfile.TemporaryDirectory() as td:
            saved = prism.save(Path(td) / "model.numsbi.json")
            reloaded = Prism.load(saved)
            self.assertEqual(reloaded.capability, "NormalizedPosterior")

        # Sample returns NumPy arrays
        samp = prism.sample(np.array([0.55]), draws=64, seed=9)
        self.assertEqual(samp["draws"].shape, (64, 1))
        self.assertEqual(samp["log_qs"].shape, (64,))
        self.assertTrue(np.all((samp["draws"] > 0.0) & (samp["draws"] < 1.0)))
        self.assertTrue(math.isfinite(samp["ood_score"]))

        # Prior-shift resampling returns weighted_is_with_diagnostics + escalate_or_retrain
        cands = np.linspace(0.1, 0.9, 32)[:, None]
        lrs = -2.0 * (cands[:, 0] - 0.7) ** 2
        ps = prism.prior_shift_resample(np.array([0.55]), cands, lrs, draws=32, seed=11)
        self.assertEqual(ps["method_tier"], "weighted_is_with_diagnostics")
        self.assertEqual(ps["draws"].shape, (32, 1))
        self.assertGreater(ps["ess"], 1.0)
        self.assertIsInstance(ps["escalate_or_retrain"], bool)

        # Log-prob evaluates interior points, maps out-of-support to -inf & in_conformal_hpd=False
        lp = prism.log_prob(np.array([0.55]), np.array([[0.55], [0.25], [-0.5]]))
        self.assertEqual(lp["saturation_count"], 0)
        self.assertEqual(lp["out_of_support_count"], 1)
        self.assertTrue(math.isfinite(float(lp["log_probs"][0])))
        self.assertEqual(float(lp["log_probs"][2]), -math.inf)
        self.assertFalse(bool(lp["in_conformal_hpd"][2]))

        # Support-boundary saturation fails closed
        with self.assertRaisesRegex(ValueError, "NUMSBI_SUPPORT_SATURATION"):
            prism.log_prob(np.array([0.55]), np.array([[1e-20]]))

        # Diagnose returns decoded floats + observation OOD
        diag = prism.diagnose(np.array([0.55]))
        self.assertTrue(diag["ok"])
        self.assertTrue(math.isfinite(diag["observation"]["ood_score"]))

        # Mutated SilentTf32 artifact fails verify_artifact
        bad_doc = prism.to_dict()
        bad_doc["provenance"]["precision"] = "SilentTf32"
        bad_rec = verify_artifact(bad_doc)
        self.assertEqual(bad_rec["status"], "REJECTED")
        self.assertEqual(bad_rec["errors"][0]["code"], "NUMSBI_DISALLOWED_GPU_CONFIG")
        with self.assertRaises(ValueError):
            Prism.from_json(json.dumps(bad_doc))

        # Malformed JSON yields structured REJECTED receipt (including long `[`-prefixed strings)
        mal_rec = verify_artifact("{ not valid json")
        self.assertEqual(mal_rec["status"], "REJECTED")
        self.assertEqual(mal_rec["errors"][0]["code"], "NUMSBI_INVALID_JSON")

        long_bracket = "[" + ("x" * 5000)
        long_rec = verify_artifact(long_bracket)
        self.assertEqual(long_rec["status"], "REJECTED")
        self.assertEqual(long_rec["errors"][0]["code"], "NUMSBI_INVALID_JSON")

        # Missing Path and missing path-like str return structured NUMSBI_IO_ERROR consistently
        missing_path = Path("/nonexistent/numenomics_sbi_missing_artifact.numsbi.json")
        self.assertEqual(verify_artifact(missing_path)["errors"][0]["code"], "NUMSBI_IO_ERROR")
        self.assertEqual(verify_artifact(str(missing_path))["errors"][0]["code"], "NUMSBI_IO_ERROR")

        # Valid Mapping subclasses (UserDict) normalize cleanly
        self.assertEqual(verify_artifact(UserDict(prism.to_dict()))["status"], "ACCEPTED")

        # Contract-valid GraphIr artifact passes verify_artifact but is rejected by Prism.from_json
        graph_ir_doc = {
            "provenance": prism.provenance,
            "payload": {
                "GraphIr": {
                    "topology": "FilledGraphAutoregressiveFlow",
                    "param_dim": 2,
                    "causal_edges": [[0, 1]],
                    "coupling_visits": [],
                    "required_inversion_depth": 1,
                    "inversion_depth_executed": 1,
                    "config_json": "{}",
                    "tensors": [{"name": "w", "shape": [2], "data": [1.0, 2.0]}],
                }
            },
        }
        graph_rec = verify_artifact(graph_ir_doc)
        self.assertEqual(graph_rec["status"], "ACCEPTED")
        self.assertEqual(graph_rec["payload_kind"], "GraphIr")
        with self.assertRaisesRegex(ValueError, "NUMSBI_UNSUPPORTED_PAYLOAD"):
            Prism.from_json(json.dumps(graph_ir_doc))

        # Invalid fit/sample/diagnose inputs raise ValueError consistently (never raw RuntimeError)
        with self.assertRaises(ValueError):
            Prism.fit(np.zeros((4, 1)), np.zeros((4, 1)), epochs=0)
        with self.assertRaises(ValueError):
            prism.sample(np.array([0.55, 0.1]), draws=8)
        with self.assertRaises(ValueError):
            prism.diagnose(np.array([0.55, 0.1]))

        # PosteriorSampler fails closed on log_prob and prior_shift_resample
        sampler_doc = prism.to_dict()
        sampler_doc["provenance"]["capability"] = "PosteriorSampler"
        sampler_prism = Prism.from_json(json.dumps(sampler_doc))
        with self.assertRaisesRegex(ValueError, "NUMSBI_CAPABILITY_VIOLATION"):
            sampler_prism.log_prob(np.array([0.55]), np.array([[0.55]]))
        with self.assertRaisesRegex(ValueError, "NUMSBI_CAPABILITY_VIOLATION"):
            sampler_prism.prior_shift_resample(np.array([0.55]), cands, lrs, draws=16)

    def test_compare_models_accepts_id_and_suppresses_bf_on_ood(self) -> None:
        rng = np.random.default_rng(2028)
        y0 = np.column_stack([-2.0 + 0.3 * rng.standard_normal(160), 0.3 * rng.standard_normal(160)])
        y1 = np.column_stack([2.0 + 0.3 * rng.standard_normal(160), 0.3 * rng.standard_normal(160)])

        res_id = compare_models(
            {"left": y0, "right": y1},
            np.array([2.05, -0.05]),
            epochs=12,
            hidden=16,
            seed=42,
        )
        self.assertEqual(res_id["verdict"], "Accepted")
        self.assertEqual(res_id["best_model"], "right")
        self.assertFalse(res_id["bf_suppressed"])
        self.assertEqual(res_id["log_bayes_factors"].shape, (2, 2))

        res_ood = compare_models(
            {"left": y0, "right": y1},
            np.array([50.0, -50.0]),
            epochs=12,
            hidden=16,
            seed=42,
        )
        self.assertEqual(res_ood["verdict"], "OodAbstain")
        self.assertTrue(res_ood["ood_abstained"])
        self.assertTrue(res_ood["bf_suppressed"])
        self.assertIsNone(res_ood["log_bayes_factors"])

        with self.assertRaisesRegex(ValueError, "NUMSBI_CAPABILITY_VIOLATION"):
            compare_models(
                [
                    {"name": "m0", "capability": "PosteriorSampler", "y": y0},
                    {"name": "m1", "y": y1},
                ],
                np.array([0.0, 0.0]),
            )


class TestNumenomicsSbiPathLoading(unittest.TestCase):
    def test_relative_numsbi_and_existing_filenames_round_trip(self) -> None:
        payload = '{"schema":"numsbi/v1"}'
        prev_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                os.chdir(tmp)
                # Missing relative .numsbi returns structured NUMSBI_IO_ERROR
                raw_missing, err_missing = sbi._load_artifact_text("missing_model.numsbi")
                self.assertIsNone(raw_missing)
                self.assertIsNotNone(err_missing)
                assert err_missing is not None
                self.assertEqual(err_missing["errors"][0]["code"], "NUMSBI_IO_ERROR")

                # Existing relative .numsbi and arbitrary-extension files both load cleanly
                for fname in ("model.numsbi", "artifact_no_ext"):
                    Path(fname).write_text(payload, encoding="utf-8")
                    raw_ok, err_ok = sbi._load_artifact_text(fname)
                    self.assertIsNone(err_ok)
                    self.assertEqual(raw_ok, payload)
            finally:
                os.chdir(prev_cwd)


class TestNumenomicsSbiPolicyAndEscalation(unittest.TestCase):
    def setUp(self) -> None:
        native = sbi._native_sbi()
        if native is not None and hasattr(native, "sbi_verify_policy_json"):
            return
        try:
            help_out = ppl._run_cli(["sbi", "--help"])
            if "verify-policy" in help_out and "escalate" in help_out:
                return
        except RuntimeError:
            pass
        self.skipTest(
            "neither compiled `_numenomics` policy symbols nor `numenomics sbi verify-policy/escalate` CLI found"
        )

    def test_verify_policy_non_fm_and_error_receipts(self) -> None:
        # Accepted normalized AR Riemann-Bar + Lomax policy
        good_ar = {
            "schema": "sbi-policy/v1",
            "kind": "non_fm",
            "method": "ar_riemann_bar_lomax",
            "claimed_capability": "normalized_posterior",
            "base_head_normalized": True,
            "psis_gate_enabled": False,
            "base_kl_nats_x100": 0,
            "max_hybrid_kl_nats_x100": 200,
            "target_is_multimodal_bayesian": True,
        }
        rec = verify_policy(good_ar, raise_on_reject=True)
        self.assertEqual(rec["status"], "ACCEPTED")
        self.assertEqual(rec["kind"], "non_fm")

        # File round-trip (relative path + Path)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "policy.json"
            p.write_text(json.dumps(good_ar), encoding="utf-8")
            self.assertEqual(verify_policy(p)["status"], "ACCEPTED")
            self.assertEqual(verify_policy(str(p))["status"], "ACCEPTED")
            missing = Path(td) / "does_not_exist.json"
            miss_rec = verify_policy(missing)
            self.assertEqual(miss_rec["status"], "REJECTED")
            self.assertEqual(miss_rec["errors"][0]["code"], "POLICY_IO_ERROR")

        # Distinct Lean sampler-only error codes
        for method, expected_code in (
            ("conditional_mean_flow", "NONFM_CMF_MUST_BE_SAMPLER"),
            ("compositional_score_smc", "NONFM_CSM_MUST_BE_SAMPLER"),
            ("raw_eqm_non_unit_schedule", "NONFM_EQM_MUST_BE_SAMPLER"),
        ):
            bad = dict(good_ar, method=method, base_head_normalized=False, target_is_multimodal_bayesian=False)
            bad_rec = verify_policy(bad)
            self.assertEqual(bad_rec["status"], "REJECTED")
            self.assertEqual(bad_rec["errors"][0]["code"], expected_code)
            with self.assertRaisesRegex(ValueError, expected_code):
                verify_policy(bad, raise_on_reject=True)

        # Malformed JSON, non-object JSON, invalid kind, unknown field, and invalid schema fail closed
        self.assertEqual(verify_policy("{not json")["errors"][0]["code"], "POLICY_INVALID_JSON")
        self.assertEqual(verify_policy("[]")["errors"][0]["code"], "POLICY_INVALID_KIND")
        self.assertEqual(verify_policy({"schema": "sbi-policy/v1"})["errors"][0]["code"], "POLICY_INVALID_KIND")
        self.assertEqual(
            verify_policy(dict(good_ar, unknown_extra=1))["errors"][0]["code"],
            "POLICY_DESERIALIZE_ERROR",
        )
        self.assertEqual(
            verify_policy(dict(good_ar, schema="sbi-policy/v999"))["errors"][0]["code"],
            "POLICY_INVALID_SCHEMA",
        )

    def test_escalate_three_tiers_and_policy_parity(self) -> None:
        # Tier 1: in-distribution amortized accept
        p1 = escalate(ood_rejected=False, has_explicit_likelihood=True, psis_k_hat=0.30)
        self.assertEqual(p1["schema"], "sbi-policy/v1")
        self.assertEqual(p1["kind"], "escalation")
        self.assertEqual(p1["route"], "accept_amortized")
        self.assertEqual(verify_policy(p1, raise_on_reject=True)["status"], "ACCEPTED")

        # Tier 1.5: moderate PSIS k-hat -> psis_reweight
        p15 = escalate(ood_rejected=False, has_explicit_likelihood=True, psis_k_hat=0.60)
        self.assertEqual(p15["route"], "psis_reweight")
        self.assertEqual(verify_policy(p15, raise_on_reject=True)["status"], "ACCEPTED")

        # Tier 2: explicit likelihood + high PSIS k-hat -> escalate_mcmc_smc
        p2 = escalate(
            ood_rejected=False,
            has_explicit_likelihood=True,
            psis_k_hat=0.85,
            target_is_heavy_tailed=True,
            base_is_heavy_tailed=True,
        )
        self.assertEqual(p2["route"], "escalate_mcmc_smc")
        self.assertEqual(verify_policy(p2, raise_on_reject=True)["status"], "ACCEPTED")

        # Tier 2 via require_exact_asymptotics=True even at low PSIS k-hat
        p2_exact = escalate(
            ood_rejected=False,
            has_explicit_likelihood=True,
            psis_k_hat=0.20,
            require_exact_asymptotics=True,
        )
        self.assertEqual(p2_exact["route"], "escalate_mcmc_smc")
        self.assertEqual(verify_policy(p2_exact, raise_on_reject=True)["status"], "ACCEPTED")

        # Tier 3: implicit simulator OOD -> tsnpe_defensive_round
        p3 = escalate(
            ood_rejected=True,
            has_explicit_likelihood=False,
            tsnpe_defensive_beta=0.15,
        )
        self.assertEqual(p3["route"], "tsnpe_defensive_round")
        self.assertEqual(verify_policy(p3, raise_on_reject=True)["status"], "ACCEPTED")

        # Fail closed on invalid inputs & Tier-2/Tier-3 guard violations
        with self.assertRaises(ValueError):
            escalate(ood_rejected=False, has_explicit_likelihood=True, psis_k_hat=math.nan)
        with self.assertRaises(ValueError):
            escalate(ood_rejected=1, has_explicit_likelihood=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            escalate(ood_rejected=False, has_explicit_likelihood=True, psis_k_hat=True)  # type: ignore[arg-type]
        for bad_kwargs in (
            # Defensive beta out of (0, 1]
            {"ood_rejected": True, "has_explicit_likelihood": False, "tsnpe_defensive_beta": 0.0},
            {"ood_rejected": True, "has_explicit_likelihood": False, "tsnpe_defensive_beta": 1.5},
            # Unfrozen transport before MCMC sampling
            {
                "ood_rejected": False,
                "has_explicit_likelihood": True,
                "psis_k_hat": 0.85,
                "transport_frozen_before_sampling": False,
            },
            # Light-tailed base on heavy-tailed target (Lipschitz barrier violation)
            {
                "ood_rejected": False,
                "has_explicit_likelihood": True,
                "psis_k_hat": 0.85,
                "target_is_heavy_tailed": True,
                "base_is_heavy_tailed": False,
            },
            # Bridge proposal not cross-fitted
            {
                "ood_rejected": False,
                "has_explicit_likelihood": True,
                "psis_k_hat": 0.85,
                "bridge_cross_fitted": False,
            },
        ):
            with self.assertRaises(ValueError):
                escalate(**bad_kwargs)
        # Non-finite float inside mapping returns structured POLICY_INVALID_JSON receipt
        nan_rec = verify_policy({"schema": "sbi-policy/v1", "kind": "non_fm", "x": math.nan})
        self.assertEqual(nan_rec["status"], "REJECTED")
        self.assertEqual(nan_rec["errors"][0]["code"], "POLICY_INVALID_JSON")

    def test_graph_ir_dense_load_sample_log_prob_prior_shift_diagnose_and_guards(self) -> None:
        def zero_lin(in_dim: int, out_dim: int) -> dict[str, object]:
            return {
                "in_dim": in_dim,
                "out_dim": out_dim,
                "weight": [0.0] * (in_dim * out_dim),
                "bias": [0.0] * out_dim,
            }

        blk = {
            "act_log_scale": [0.0, 0.0],
            "act_bias": [0.0, 0.0],
            "perm_fwd": [1, 0],
            "perm_inv": [1, 0],
            "d1": 1,
            "d2": 1,
            "net1": {
                "fc1": zero_lin(3, 4),
                "fc2": zero_lin(4, 4),
                "out": zero_lin(4, 2),
            },
            "net2": {
                "fc1": zero_lin(3, 4),
                "fc2": zero_lin(4, 4),
                "out": zero_lin(4, 2),
            },
        }
        posterior_cfg = {
            "param_dim": 2,
            "obs_dim": 2,
            "bounds": [{"kind": "bounded", "lo": 0.0, "hi": 1.0}, {"kind": "unbounded"}],
            "scaler": {
                "mean": [0.0, 0.0],
                "scale": [1.0, 1.0],
                "used_isotropic": True,
                "max_to_median_std_ratio": 1.0,
            },
            "stage0": {
                "kind": "ridge",
                "param_dim": 2,
                "obs_dim": 2,
                "mean_u": [0.0, 0.0],
                "mean_x": [0.0, 0.0],
                "weight": [0.0, 0.0, 0.0, 0.0],
                "chol_lower": [1.0, 0.0, 0.0, 1.0],
                "log_det_whiten": 0.0,
                "selected_ridge": None,
            },
            "flow": {
                "DualCouplingEnsemble": {
                    "dim": 2,
                    "cond_dim": 2,
                    "stack_weights": [1.0],
                    "members": [{"blocks": [blk], "mobius": None, "low_rank_base": None}],
                }
            },
        }

        def make_graph_ir(capability: str) -> str:
            parity = (
                {
                    "LogDensity": {
                        "n_probe": 64,
                        "n_nonfinite": 0,
                        "median_nats": 1e-4,
                        "p90_nats": 2e-4,
                        "max_nats": 4e-4,
                        "cpu32_median_nats": 1e-4,
                        "cpu32_p90_nats": 2e-4,
                    }
                }
                if capability == "NormalizedPosterior"
                else {
                    "SampleMap": {
                        "n_probe": 64,
                        "n_nonfinite": 0,
                        "max_scaled_diff": 1e-3,
                    }
                }
            )
            return json.dumps(
                {
                    "provenance": {
                        "schema": "numsbi/v1",
                        "artifact_id": "py-graph-ir",
                        "model_id": "demo-2d",
                        "simulator_version": "v1",
                        "backend": "BurnWgpuVulkan",
                        "arch": "NvidiaSm120Blackwell",
                        "precision": "NativeF32",
                        "burn_ge_023": False,
                        "cuda_tf32_opt_out": False,
                        "shared_autotune_cache": False,
                        "capability": capability,
                        "support_charts_fitted_in_f64": True,
                        "calibration_computed_in_f64": True,
                        "parity_evidence": parity,
                        "grad_receipt": {
                            "driver_build_id": "burn-0.22.1-wgpu",
                            "op_families_checked": True,
                            "full_batch_checked": True,
                            "n_nonfinite": 0,
                            "max_rel_err": 1e-4,
                        },
                    },
                    "payload": {
                        "GraphIr": {
                            "topology": "GmmCouplingFlow",
                            "param_dim": 2,
                            "causal_edges": [],
                            "coupling_visits": [
                                {"mask": [False, True], "edges": [[0, 1]]},
                                {"mask": [True, False], "edges": [[1, 0]]},
                            ],
                            "required_inversion_depth": 2,
                            "inversion_depth_executed": 2,
                            "config_json": json.dumps(posterior_cfg),
                            "tensors": [{"name": "ensemble.stack_weights", "shape": [1], "data": [1.0]}],
                        }
                    },
                }
            )

        norm_json = make_graph_ir("NormalizedPosterior")
        self.assertEqual(verify_artifact(norm_json)["status"], "ACCEPTED")
        model = Prism.from_json(norm_json)

        samp = model.sample([0.1, -0.2], draws=12, seed=7)
        self.assertEqual(samp["payload_kind"], "GraphIr")
        self.assertEqual(samp["draws"].shape, (12, 2))
        self.assertIsNotNone(samp["log_qs"])
        self.assertIsNone(samp["ood_score"])
        self.assertTrue(np.all((samp["draws"][:, 0] > 0.0) & (samp["draws"][:, 0] < 1.0)))

        lp = model.log_prob([0.1, -0.2], [[0.5, 0.0], [-0.2, 0.0]])
        self.assertEqual(lp["payload_kind"], "GraphIr")
        self.assertEqual(lp["out_of_support_count"], 1)
        self.assertTrue(np.isfinite(lp["log_probs"][0]))
        self.assertEqual(lp["log_probs"][1], float("-inf"))
        self.assertIsNone(lp["in_conformal_hpd"])

        ps = model.prior_shift_resample(
            [0.1, -0.2], samp["draws"], np.zeros(12, dtype=np.float64), draws=6, seed=9
        )
        self.assertEqual(ps["payload_kind"], "GraphIr")
        self.assertEqual(ps["draws"].shape, (6, 2))

        diag = model.diagnose([0.1, -0.2])
        self.assertEqual(diag["payload_kind"], "GraphIr")
        self.assertEqual(diag["flow_kind"], "DualCouplingEnsemble")
        self.assertIsNone(diag["calibration"])
        self.assertTrue(np.isfinite(diag["observation"]["stage0_log_det_whiten"]))

        sampler_model = Prism.from_json(make_graph_ir("PosteriorSampler"))
        s_out = sampler_model.sample([0.1, -0.2], draws=4, seed=3)
        self.assertIsNone(s_out["log_qs"])
        with self.assertRaisesRegex(ValueError, "NUMSBI_CAPABILITY_VIOLATION"):
            sampler_model.log_prob([0.1, -0.2], [0.5, 0.0])


if __name__ == "__main__":
    unittest.main()

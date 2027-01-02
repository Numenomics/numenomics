"""Pure-Rust Simulation-Based Inference (`numenomics.sbi`) Python API.

Backed directly by `numenomics._numenomics` (pure-Rust `numenomics-sbi`, zero Burn/CubeCL/GPU
dependencies) with transparent fallback to the `numenomics sbi` CLI binary when running without
a compiled wheel. Enforces identical `.numsbi/v1` verification, `PosteriorSampler` fail-closed
guards, `NUMSBI_SUPPORT_SATURATION` checks, and `bf_suppressed` OOD abstention semantics.
"""

from __future__ import annotations

import json
import math
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

from . import ppl


def _np() -> Any:
    import numpy as np

    return np


def _native_sbi() -> Any | None:
    mod = ppl._native_module()
    if mod is not None and hasattr(mod, "sbi_verify_json"):
        return mod
    return None


def _decode_ext_f64(val: Any) -> float:
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("inf", "+inf", "infinity", "+infinity"):
            return math.inf
        if low in ("-inf", "-infinity"):
            return -math.inf
        if low == "nan":
            return math.nan
    raise ValueError(f"invalid extended float value: {val!r}")


def _to_json_array(arr: Any) -> Any:
    if type(arr).__module__.startswith("numpy"):
        if hasattr(arr, "tolist"):
            return arr.tolist()
        if hasattr(arr, "item"):
            return arr.item()
    if isinstance(arr, Mapping):
        return {str(k): _to_json_array(v) for k, v in arr.items()}
    if isinstance(arr, (list, tuple)):
        return [_to_json_array(x) for x in arr]
    return arr


def _encode_log_ratios(log_ratios: Sequence[float] | np.ndarray) -> list[Any]:
    out: list[Any] = []
    np = _np()
    for raw in np.asarray(log_ratios, dtype=np.float64).ravel().tolist():
        if math.isfinite(raw):
            out.append(float(raw))
        elif raw == -math.inf:
            out.append("-inf")
        else:
            raise ValueError(
                f"invalid log importance ratio {raw!r} (expected finite float or -inf)"
            )
    return out


def _rejected_receipt(code: str, message: str) -> dict[str, Any]:
    return {
        "status": "REJECTED",
        "schema": None,
        "artifact_id": None,
        "model_id": None,
        "payload_kind": None,
        "capability": None,
        "backend": None,
        "arch": None,
        "precision": None,
        "errors": [{"code": code, "message": message}],
    }


def _looks_like_file_path(text: str) -> bool:
    stripped = text.lstrip()
    if not stripped or stripped[0] in '{["':
        return False
    if "\n" in text or "\r" in text or len(text) > 4096:
        return False
    if "/" in text or "\\" in text or stripped.endswith((".json", ".numsbi")):
        return True
    try:
        return Path(text).is_file()
    except OSError:
        return False


def _load_artifact_text(artifact: str | Path | Mapping[str, Any]) -> tuple[str | None, dict[str, Any] | None]:
    """Return `(raw_json, None)` or `(None, structured_rejected_receipt)` consistently across backends."""
    if isinstance(artifact, Path):
        try:
            return artifact.read_text(encoding="utf-8"), None
        except OSError as exc:
            return None, _rejected_receipt(
                "NUMSBI_IO_ERROR", f"failed to read artifact `{artifact}`: {exc}"
            )
    if isinstance(artifact, Mapping):
        return json.dumps(_to_json_array(artifact)), None
    if isinstance(artifact, str):
        if _looks_like_file_path(artifact):
            p = Path(artifact)
            try:
                return p.read_text(encoding="utf-8"), None
            except OSError as exc:
                return None, _rejected_receipt(
                    "NUMSBI_IO_ERROR", f"failed to read artifact `{artifact}`: {exc}"
                )
        return artifact, None
    raise TypeError(
        f"expected path, JSON string, or mapping for artifact, got {type(artifact).__name__}"
    )


def _run_sbi_cli(args: list[str], *, allow_nonzero_json: bool = False) -> dict[str, Any]:
    try:
        raw = ppl._run_cli(["sbi", *args], allow_nonzero_json=allow_nonzero_json)
    except RuntimeError as exc:
        raise ValueError(str(exc)) from exc
    return json.loads(raw)


def verify_artifact(
    artifact: str | Path | Mapping[str, Any], *, raise_on_reject: bool = False
) -> dict[str, Any]:
    """Verify a `.numsbi/v1` artifact offline against `NumsbiArtifactV1::verify_contract()`.

    Accepts a file path, raw JSON string, or Mapping (including `UserDict`), returning a structured
    receipt (`status: "ACCEPTED" | "REJECTED"`, `errors: [{code, message}]`) symmetric with
    `numenomics sbi verify --json` and `plan_validator check-sbi`.
    """
    raw_json, io_rejection = _load_artifact_text(artifact)
    if io_rejection is not None:
        receipt = io_rejection
    else:
        assert raw_json is not None
        native = _native_sbi()
        if native is not None:
            receipt = json.loads(native.sbi_verify_json(raw_json))
        else:
            with tempfile.TemporaryDirectory(prefix="numenomics_sbi_") as td:
                art_path = Path(td) / "artifact.numsbi.json"
                art_path.write_text(raw_json, encoding="utf-8")
                receipt = _run_sbi_cli(["verify", str(art_path), "--json"], allow_nonzero_json=True)

    if raise_on_reject and receipt.get("status") != "ACCEPTED":
        errs = receipt.get("errors") or []
        detail = "; ".join(f"[{e.get('code')}] {e.get('message')}" for e in errs) or str(receipt)
        raise ValueError(f"artifact failed `.numsbi/v1` verification: {detail}")
    return receipt


class Prism:
    """Verified pure-Rust `.numsbi/v1` Prism or dense `GraphIr` amortized posterior artifact."""

    def __init__(self, artifact_json: str, *, _verified: bool = False) -> None:
        self._artifact_json = artifact_json
        if not _verified:
            receipt = verify_artifact(artifact_json, raise_on_reject=True)
            if receipt.get("payload_kind") not in ("Prism", "GraphIr"):
                raise ValueError(
                    f"NUMSBI_UNSUPPORTED_PAYLOAD: Prism requires payload_kind in ('Prism', 'GraphIr'), "
                    f"got {receipt.get('payload_kind')!r}"
                )
        self._doc: dict[str, Any] = json.loads(artifact_json)
        payload = self._doc.get("payload", {})
        if not isinstance(payload, dict) or ("Prism" not in payload and "GraphIr" not in payload):
            raise ValueError(
                "NUMSBI_UNSUPPORTED_PAYLOAD: Prism requires a `Prism` or dense `GraphIr` payload"
            )
        if "GraphIr" in payload:
            # Eagerly decode & validate dense GraphIr runtime snapshot so unsupported/tampered
            # GraphIr payloads fail closed at load time (matching FFI/WASM/R).
            self.diagnose()

    @property
    def provenance(self) -> dict[str, Any]:
        return dict(self._doc["provenance"])

    @property
    def capability(self) -> str:
        return str(self._doc["provenance"]["capability"])

    def to_json(self) -> str:
        return self._artifact_json

    def to_dict(self) -> dict[str, Any]:
        return json.loads(self._artifact_json)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self._artifact_json, encoding="utf-8")
        return out

    @classmethod
    def from_json(cls, artifact_json: str) -> Prism:
        """Load and verify a `.numsbi/v1` JSON string fail-closed."""
        return cls(artifact_json, _verified=False)

    @classmethod
    def load(cls, path: str | Path) -> Prism:
        """Load and verify a `.numsbi/v1` JSON file fail-closed."""
        text = Path(path).read_text(encoding="utf-8")
        return cls(text, _verified=False)

    def verify(self, *, raise_on_reject: bool = False) -> dict[str, Any]:
        return verify_artifact(self._artifact_json, raise_on_reject=raise_on_reject)

    @classmethod
    def fit(
        cls,
        theta: Any,
        y: Any,
        *,
        supports: Sequence[Any] | None = None,
        schema: str | None = None,
        seed: int = 42,
        epochs: int | None = None,
        hidden: int | None = None,
        batch_size: int | None = None,
        model_id: str | None = None,
        artifact_id: str | None = None,
        simulator_version: str | None = None,
    ) -> Prism:
        """Fit a pure-Rust CPU `f64` Prism portfolio on `(theta, y)` and return a verified `.numsbi/v1` artifact."""
        np = _np()
        theta_arr = np.asarray(theta, dtype=np.float64)
        if theta_arr.ndim == 1:
            theta_arr = theta_arr[:, None]
        payload: dict[str, Any] = {
            "theta": theta_arr.tolist(),
            "y": _to_json_array(y),
        }
        if supports is not None:
            payload["supports"] = list(supports)
        if schema is not None:
            payload["schema"] = schema

        native = _native_sbi()
        if native is not None:
            art_json = native.sbi_fit_json(
                json.dumps(payload),
                schema=schema,
                model_id=model_id,
                artifact_id=artifact_id,
                simulator_version=simulator_version,
                seed=int(seed),
                epochs=epochs,
                hidden=hidden,
                batch_size=batch_size,
            )
            return cls(art_json, _verified=True)

        with tempfile.TemporaryDirectory(prefix="numenomics_sbi_") as td:
            td_path = Path(td)
            data_path = td_path / "train.json"
            out_path = td_path / "model.numsbi.json"
            data_path.write_text(json.dumps(payload), encoding="utf-8")
            cli_args = [
                "fit",
                "--data",
                str(data_path),
                "--out",
                str(out_path),
                "--seed",
                str(int(seed)),
                "--json",
            ]
            if schema is not None:
                cli_args += ["--schema", schema]
            if epochs is not None:
                cli_args += ["--epochs", str(int(epochs))]
            if hidden is not None:
                cli_args += ["--hidden", str(int(hidden))]
            if batch_size is not None:
                cli_args += ["--batch-size", str(int(batch_size))]
            if model_id is not None:
                cli_args += ["--model-id", model_id]
            if artifact_id is not None:
                cli_args += ["--artifact-id", artifact_id]
            if simulator_version is not None:
                cli_args += ["--simulator-version", simulator_version]
            _run_sbi_cli(cli_args)
            return cls(out_path.read_text(encoding="utf-8"), _verified=True)

    @classmethod
    def from_simulator(
        cls,
        prior_fn: Callable[[int, np.random.Generator], Any],
        simulator_fn: Callable[[np.ndarray, np.random.Generator], Any],
        n_sim: int,
        *,
        seed: int = 42,
        **fit_kwargs: Any,
    ) -> Prism:
        """Draw `n_sim` pairs from `(prior_fn, simulator_fn)` and fit a verified Prism artifact."""
        if n_sim < 1:
            raise ValueError("`n_sim` must be >= 1")
        np = _np()
        rng = np.random.default_rng(int(seed))
        theta = np.asarray(prior_fn(int(n_sim), rng), dtype=np.float64)
        y = simulator_fn(theta, rng)
        return cls.fit(theta, y, seed=seed, **fit_kwargs)

    def sample(self, y_obs: Any, draws: int = 1000, *, seed: int = 1) -> dict[str, Any]:
        """Draw amortized posterior samples for observation `y_obs`."""
        obs_json = json.dumps({"y": _to_json_array(y_obs)})
        native = _native_sbi()
        if native is not None:
            res = json.loads(
                native.sbi_sample_json(self._artifact_json, obs_json, int(draws), int(seed))
            )
        else:
            with tempfile.TemporaryDirectory(prefix="numenomics_sbi_") as td:
                td_path = Path(td)
                art_path = td_path / "model.numsbi.json"
                obs_path = td_path / "obs.json"
                art_path.write_text(self._artifact_json, encoding="utf-8")
                obs_path.write_text(obs_json, encoding="utf-8")
                res = _run_sbi_cli(
                    [
                        "sample",
                        str(art_path),
                        "--obs",
                        str(obs_path),
                        "--draws",
                        str(int(draws)),
                        "--seed",
                        str(int(seed)),
                        "--json",
                    ]
                )
        np = _np()
        res["draws"] = np.asarray(res["draws"], dtype=np.float64)
        res["log_qs"] = (
            np.asarray(res["log_qs"], dtype=np.float64) if res.get("log_qs") is not None else None
        )
        res["ood_score"] = (
            _decode_ext_f64(res["ood_score"]) if res.get("ood_score") is not None else None
        )
        return res

    def prior_shift_resample(
        self,
        y_obs: Any,
        candidates: Any,
        log_ratios: Sequence[float] | np.ndarray,
        draws: int = 1000,
        *,
        seed: int = 1,
    ) -> dict[str, Any]:
        """Zero-retrain HZ-PSIS prior-shift importance resampling (fails closed on `PosteriorSampler`)."""
        np = _np()
        obs_json = json.dumps({"y": _to_json_array(y_obs)})
        cand_arr = np.asarray(candidates, dtype=np.float64)
        if cand_arr.ndim == 1:
            cand_arr = cand_arr[:, None]
        encoded_lr = _encode_log_ratios(log_ratios)

        native = _native_sbi()
        if native is not None:
            res = json.loads(
                native.sbi_prior_shift_json(
                    self._artifact_json,
                    obs_json,
                    json.dumps(cand_arr.tolist()),
                    json.dumps(encoded_lr),
                    int(draws),
                    int(seed),
                )
            )
        else:
            with tempfile.TemporaryDirectory(prefix="numenomics_sbi_") as td:
                td_path = Path(td)
                art_path = td_path / "model.numsbi.json"
                obs_path = td_path / "obs.json"
                ps_path = td_path / "prior_shift.json"
                art_path.write_text(self._artifact_json, encoding="utf-8")
                obs_path.write_text(obs_json, encoding="utf-8")
                ps_path.write_text(
                    json.dumps({"candidates": cand_arr.tolist(), "log_ratios": encoded_lr}),
                    encoding="utf-8",
                )
                try:
                    res = _run_sbi_cli(
                        [
                            "sample",
                            str(art_path),
                            "--obs",
                            str(obs_path),
                            "--draws",
                            str(int(draws)),
                            "--seed",
                            str(int(seed)),
                            "--prior-shift",
                            str(ps_path),
                            "--json",
                        ]
                    )
                except RuntimeError as exc:
                    raise ValueError(str(exc)) from exc
        res["draws"] = np.asarray(res["draws"], dtype=np.float64)
        res["ess"] = _decode_ext_f64(res["ess"])
        if res.get("psis_k_hat") is not None:
            res["psis_k_hat"] = _decode_ext_f64(res["psis_k_hat"])
        res["ood_score"] = (
            _decode_ext_f64(res["ood_score"]) if res.get("ood_score") is not None else None
        )
        return res

    def log_prob(self, y_obs: Any, theta: Any) -> dict[str, Any]:
        """Evaluate normalized `log q(theta | y_obs)` (fails closed on `PosteriorSampler` & saturation)."""
        obs_json = json.dumps({"y": _to_json_array(y_obs)})
        theta_json = json.dumps({"theta": _to_json_array(theta)})
        native = _native_sbi()
        if native is not None:
            res = json.loads(native.sbi_log_prob_json(self._artifact_json, obs_json, theta_json))
        else:
            with tempfile.TemporaryDirectory(prefix="numenomics_sbi_") as td:
                td_path = Path(td)
                art_path = td_path / "model.numsbi.json"
                obs_path = td_path / "obs.json"
                th_path = td_path / "theta.json"
                art_path.write_text(self._artifact_json, encoding="utf-8")
                obs_path.write_text(obs_json, encoding="utf-8")
                th_path.write_text(theta_json, encoding="utf-8")
                try:
                    res = _run_sbi_cli(
                        [
                            "log-prob",
                            str(art_path),
                            "--obs",
                            str(obs_path),
                            "--theta",
                            str(th_path),
                            "--json",
                        ]
                    )
                except RuntimeError as exc:
                    raise ValueError(str(exc)) from exc
        np = _np()
        res["log_probs"] = np.array(
            [_decode_ext_f64(v) for v in res["log_probs"]], dtype=np.float64
        )
        res["in_conformal_hpd"] = (
            np.asarray(res["in_conformal_hpd"], dtype=bool)
            if res.get("in_conformal_hpd") is not None
            else None
        )
        res["ood_score"] = (
            _decode_ext_f64(res["ood_score"]) if res.get("ood_score") is not None else None
        )
        return res

    def diagnose(self, y_obs: Any | None = None) -> dict[str, Any]:
        """Return portfolio calibration, stacking weights, and optional observation OOD diagnostics."""
        obs_json = json.dumps({"y": _to_json_array(y_obs)}) if y_obs is not None else None
        native = _native_sbi()
        if native is not None:
            res = json.loads(native.sbi_diagnose_json(self._artifact_json, obs_json))
        else:
            with tempfile.TemporaryDirectory(prefix="numenomics_sbi_") as td:
                td_path = Path(td)
                art_path = td_path / "model.numsbi.json"
                art_path.write_text(self._artifact_json, encoding="utf-8")
                cli_args = ["diagnose", str(art_path), "--json"]
                if obs_json is not None:
                    obs_path = td_path / "obs.json"
                    obs_path.write_text(obs_json, encoding="utf-8")
                    cli_args += ["--obs", str(obs_path)]
                res = _run_sbi_cli(cli_args)
        if res.get("stacked_selection_nll") is not None:
            res["stacked_selection_nll"] = _decode_ext_f64(res["stacked_selection_nll"])
        if isinstance(res.get("calibration"), dict):
            for key in (
                "conformal_alpha",
                "conformal_hpd_threshold",
                "cal_mean_log_prob",
                "cal_energy_score",
                "ood_median_dist",
                "ood_q95_threshold",
            ):
                if res["calibration"].get(key) is not None:
                    res["calibration"][key] = _decode_ext_f64(res["calibration"][key])
        if isinstance(res.get("observation"), dict):
            if res["observation"].get("ood_score") is not None:
                res["observation"]["ood_score"] = _decode_ext_f64(res["observation"]["ood_score"])
            if res["observation"].get("stage0_log_det_whiten") is not None:
                res["observation"]["stage0_log_det_whiten"] = _decode_ext_f64(
                    res["observation"]["stage0_log_det_whiten"]
                )
        return res


def compare_models(
    models: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    y_obs: Any,
    *,
    schema: str | None = None,
    alpha_ood: float = 0.05,
    seed: int = 42,
    epochs: int | None = None,
    hidden: int | None = None,
) -> dict[str, Any]:
    """Run calibrated multi-model comparison with conformal all-OOD abstention (`bf_suppressed`)."""
    if isinstance(models, Mapping):
        model_list = [
            {"name": str(name), "y": _to_json_array(ys)} for name, ys in models.items()
        ]
    else:
        model_list = []
        for item in models:
            entry = dict(item)
            if "y" in entry:
                entry["y"] = _to_json_array(entry["y"])
            model_list.append(entry)

    payload: dict[str, Any] = {"models": model_list}
    if schema is not None:
        payload["schema"] = schema
    obs_json = json.dumps({"y": _to_json_array(y_obs)})

    native = _native_sbi()
    if native is not None:
        res = json.loads(
            native.sbi_compare_json(
                json.dumps(payload),
                obs_json,
                schema=schema,
                alpha_ood=float(alpha_ood),
                seed=int(seed),
                epochs=epochs,
                hidden=hidden,
            )
        )
    else:
        with tempfile.TemporaryDirectory(prefix="numenomics_sbi_") as td:
            td_path = Path(td)
            data_path = td_path / "models.json"
            obs_path = td_path / "obs.json"
            data_path.write_text(json.dumps(payload), encoding="utf-8")
            obs_path.write_text(obs_json, encoding="utf-8")
            cli_args = [
                "compare",
                "--data",
                str(data_path),
                "--obs",
                str(obs_path),
                "--alpha-ood",
                str(float(alpha_ood)),
                "--seed",
                str(int(seed)),
                "--json",
            ]
            if schema is not None:
                cli_args += ["--schema", schema]
            if epochs is not None:
                cli_args += ["--epochs", str(int(epochs))]
            if hidden is not None:
                cli_args += ["--hidden", str(int(hidden))]
            try:
                res = _run_sbi_cli(cli_args)
            except RuntimeError as exc:
                raise ValueError(str(exc)) from exc

    np = _np()
    res["probs"] = np.asarray(res["probs"], dtype=np.float64)
    res["log_probs"] = np.asarray(res["log_probs"], dtype=np.float64)
    res["conformal_p_values"] = np.asarray(res["conformal_p_values"], dtype=np.float64)
    if res.get("log_bayes_factors") is not None:
        k = len(res["model_names"])
        res["log_bayes_factors"] = np.asarray(res["log_bayes_factors"], dtype=np.float64).reshape(k, k)
    res["ood_score"] = _decode_ext_f64(res["ood_score"])
    return res


def _rejected_policy_receipt(code: str, message: str) -> dict[str, Any]:
    return {
        "status": "REJECTED",
        "schema": None,
        "kind": None,
        "errors": [{"code": code, "message": message}],
    }


def _load_policy_text(
    policy: str | Path | Mapping[str, Any],
) -> tuple[str | None, dict[str, Any] | None]:
    """Return `(raw_json, None)` or `(None, structured_rejected_receipt)` consistently across backends."""
    if isinstance(policy, Path):
        try:
            return policy.read_text(encoding="utf-8"), None
        except OSError as exc:
            return None, _rejected_policy_receipt(
                "POLICY_IO_ERROR", f"failed to read policy `{policy}`: {exc}"
            )
    if isinstance(policy, Mapping):
        try:
            return json.dumps(_to_json_array(policy), allow_nan=False), None
        except (TypeError, ValueError) as exc:
            return None, _rejected_policy_receipt(
                "POLICY_INVALID_JSON", f"non-JSON-serializable policy mapping: {exc}"
            )
    if isinstance(policy, str):
        if _looks_like_file_path(policy):
            p = Path(policy)
            try:
                return p.read_text(encoding="utf-8"), None
            except OSError as exc:
                return None, _rejected_policy_receipt(
                    "POLICY_IO_ERROR", f"failed to read policy `{policy}`: {exc}"
                )
        return policy, None
    raise TypeError(
        f"expected path, JSON string, or mapping for policy, got {type(policy).__name__}"
    )


def verify_policy(
    policy: str | Path | Mapping[str, Any], *, raise_on_reject: bool = False
) -> dict[str, Any]:
    """Verify an `sbi-policy/v1` (`non_fm` or `escalation`) descriptor offline.

    Accepts a file path, raw JSON string, or Mapping, returning a structured receipt
    (`status: "ACCEPTED" | "REJECTED"`, `schema`, `kind`, `errors: [{code, message}]`)
    symmetric with `numenomics sbi verify-policy --json` and `plan_validator check-sbi-policy`.
    """
    raw_json, io_rejection = _load_policy_text(policy)
    if io_rejection is not None:
        receipt = io_rejection
    else:
        assert raw_json is not None
        native = _native_sbi()
        if native is not None and hasattr(native, "sbi_verify_policy_json"):
            receipt = json.loads(native.sbi_verify_policy_json(raw_json))
        else:
            with tempfile.TemporaryDirectory(prefix="numenomics_sbi_") as td:
                pol_path = Path(td) / "policy.json"
                pol_path.write_text(raw_json, encoding="utf-8")
                receipt = _run_sbi_cli(
                    ["verify-policy", str(pol_path), "--json"], allow_nonzero_json=True
                )

    if raise_on_reject and receipt.get("status") != "ACCEPTED":
        errs = receipt.get("errors") or []
        detail = "; ".join(f"[{e.get('code')}] {e.get('message')}" for e in errs) or str(receipt)
        raise ValueError(f"policy failed `sbi-policy/v1` verification: {detail}")
    return receipt


def escalate(
    *,
    ood_rejected: bool,
    has_explicit_likelihood: bool,
    psis_k_hat: float | None = None,
    transport_frozen_before_sampling: bool = True,
    target_is_heavy_tailed: bool = False,
    base_is_heavy_tailed: bool = False,
    bridge_cross_fitted: bool = True,
    tsnpe_defensive_beta: float = 0.10,
    require_exact_asymptotics: bool = False,
) -> dict[str, Any]:
    """Compute a verified 3-tier `sbi-policy/v1` (`kind == "escalation"`) routing policy.

    Routes cleanly between `accept_amortized`, `psis_reweight`, `escalate_mcmc_smc`,
    and `tsnpe_defensive_round`, enforcing identical fail-closed guards to
    `numenomics sbi escalate --json` and `SbiEscalationRef`.
    """
    for name, val in (
        ("ood_rejected", ood_rejected),
        ("has_explicit_likelihood", has_explicit_likelihood),
        ("transport_frozen_before_sampling", transport_frozen_before_sampling),
        ("target_is_heavy_tailed", target_is_heavy_tailed),
        ("base_is_heavy_tailed", base_is_heavy_tailed),
        ("bridge_cross_fitted", bridge_cross_fitted),
        ("require_exact_asymptotics", require_exact_asymptotics),
    ):
        if not isinstance(val, bool):
            raise ValueError(f"field `{name}` must be a bool, got {type(val).__name__}")

    if psis_k_hat is not None:
        if isinstance(psis_k_hat, bool):
            raise ValueError("field `psis_k_hat` must be a float, not bool")
        psis_val = float(psis_k_hat)
        if not math.isfinite(psis_val):
            raise ValueError(f"field `psis_k_hat` must be finite, got {psis_k_hat!r}")
    else:
        psis_val = None

    if isinstance(tsnpe_defensive_beta, bool):
        raise ValueError("field `tsnpe_defensive_beta` must be a float, not bool")
    beta_val = float(tsnpe_defensive_beta)
    if not math.isfinite(beta_val):
        raise ValueError(
            f"field `tsnpe_defensive_beta` must be finite, got {tsnpe_defensive_beta!r}"
        )

    req = {
        "ood_rejected": ood_rejected,
        "psis_k_hat": psis_val,
        "has_explicit_likelihood": has_explicit_likelihood,
        "transport_frozen_before_sampling": transport_frozen_before_sampling,
        "target_is_heavy_tailed": target_is_heavy_tailed,
        "base_is_heavy_tailed": base_is_heavy_tailed,
        "bridge_cross_fitted": bridge_cross_fitted,
        "tsnpe_defensive_beta": beta_val,
        "require_exact_asymptotics": require_exact_asymptotics,
    }
    req_json = json.dumps(req, allow_nan=False)
    native = _native_sbi()
    if native is not None and hasattr(native, "sbi_escalate_json"):
        return json.loads(native.sbi_escalate_json(req_json))

    with tempfile.TemporaryDirectory(prefix="numenomics_sbi_") as td:
        in_path = Path(td) / "escalate.json"
        in_path.write_text(req_json, encoding="utf-8")
        return _run_sbi_cli(["escalate", "--input", str(in_path), "--json"])


__all__ = [
    "Prism",
    "compare_models",
    "escalate",
    "verify_artifact",
    "verify_policy",
]

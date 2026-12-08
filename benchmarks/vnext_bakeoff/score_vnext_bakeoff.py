#!/usr/bin/env python3
"""Prepare inputs and score the Head-to-Head Cascade vNext vs Cascade v0.2 Bake-Off.

Implements docs/CASCADE_VNEXT_DESIGN.md §6 Finalized Release Scoring Contract.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from metrics import (
    ScoringResult,
    TargetReference,
    aggregate_scoring_results,
    evaluate_scoring_contract,
)
from targets import (
    _hsgp_basis_1d,
    _ill_cond_cov,
    _wiener_fpt_simulate,
    bimodal_separated_20d_exact_reference,
    build_birthdays_additive_gp,
    build_ddm_hierarchical,
    build_motorcycle_hsgp,
    eight_schools_exact_reference,
    eight_schools_transform_draws,
    ill_cond_gauss_100d_exact_reference,
    rosenbrock_20d_exact_reference,
)


def prepare_inputs(out_path: Path, repo_root: Path) -> None:
    """Export deterministic target data for rust_vnext_bakeoff."""
    # 1. Ill-conditioned 100D precision matrix
    prec, _, _ = _ill_cond_cov(dim=100, kappa=1e4, seed=42)

    # 2. Birthdays additive GP (seed=2026)
    rng_bd = np.random.default_rng(2026)
    N_bd, M_bd = 3650, 40
    t_bd = np.linspace(-1.0, 1.0, N_bd)
    Phi_1, lam_1 = _hsgp_basis_1d(t_bd, 1.5, M_bd)
    t_yr = np.sin(2.0 * np.pi * (t_bd + 1.0) * 5.0)
    Phi_2, lam_2 = _hsgp_basis_1d(t_yr, 1.5, M_bd)
    t_wk = np.cos(2.0 * np.pi * (t_bd + 1.0) * 260.0)
    Phi_3, lam_3 = _hsgp_basis_1d(t_wk, 1.5, M_bd)
    Phi_bd = np.hstack([Phi_1, Phi_2, Phi_3])
    y_true_bd = 0.4 * t_bd + 0.6 * np.sin(2.0 * np.pi * 5.0 * t_bd) + 0.25 * np.cos(2.0 * np.pi * 260.0 * t_bd)
    y_bd = y_true_bd + 0.35 * rng_bd.standard_normal(N_bd)
    lam_bd = np.concatenate([lam_1, lam_2, lam_3])

    # 3. Motorcycle HSGP (seed=2026)
    rng_mc = np.random.default_rng(2026)
    N_mc, M_f, M_g = 133, 20, 12
    x_mc = np.sort(rng_mc.uniform(-1.0, 1.0, size=N_mc))
    f_true_mc = -1.5 * np.exp(-((x_mc + 0.25) / 0.18) ** 2) + 0.8 * np.exp(-((x_mc - 0.2) / 0.35) ** 2) * np.sin(4.0 * x_mc)
    log_sig_mc = -1.6 + 1.1 * np.exp(-((x_mc - 0.05) / 0.4) ** 2)
    y_mc = f_true_mc + np.exp(log_sig_mc) * rng_mc.standard_normal(N_mc)
    Phi_f, lam_f = _hsgp_basis_1d(x_mc, 1.5, M_f)
    Phi_g, lam_g = _hsgp_basis_1d(x_mc, 1.5, M_g)

    # 4. DDM Hierarchical N=30, M=10 (seed=2026, matching targets.py)
    rng_ddm = np.random.default_rng(2026)
    N_ddm, M_ddm, rho, beta_true = 30, 10, 0.0, 0.5
    tau_true = 0.5
    alpha_true = np.array([0.0, 0.0, -1.0])
    Sigma = (tau_true ** 2) * (np.eye(3) * (1.0 - rho) + rho)
    U_true = rng_ddm.multivariate_normal(np.zeros(3), Sigma, size=N_ddm)
    drift_true = alpha_true[0] + U_true[:, 0]
    bs_true = np.exp(alpha_true[1] + U_true[:, 1])
    ndt_true = np.exp(alpha_true[2] + U_true[:, 2])
    id_list, rt_list, dec_list = [], [], []
    for i in range(N_ddm):
        rt_i, dec_i = _wiener_fpt_simulate(rng_ddm, M_ddm, bs_true[i], ndt_true[i], drift_true[i])
        for m in range(M_ddm):
            id_list.append(i + 1)
            rt_list.append(float(rt_i[m]))
            dec_list.append(int(dec_i[m]))
    y_ddm = rng_ddm.normal(0.0 + U_true @ np.array([beta_true, beta_true, beta_true]), 1.0)

    ddm_data_json = json.dumps({
        "N": N_ddm,
        "n": N_ddm * M_ddm,
        "id": id_list,
        "rt": rt_list,
        "dec": dec_list,
        "y": y_ddm.tolist(),
        "drift_log": 0,
    })

    fixtures_dir = repo_root / "crates" / "numenomics-ir" / "tests" / "fixtures"
    ddm_mir = (fixtures_dir / "ddm.mir").read_text()
    ddm_info = (fixtures_dir / "ddm.info.json").read_text()

    payload = {
        "ill_cond_prec": prec.ravel().tolist(),
        "birthdays": {
            "n": N_bd,
            "m": M_bd,
            "phi": Phi_bd.ravel().tolist(),
            "y": y_bd.tolist(),
            "lam": lam_bd.tolist(),
        },
        "motorcycle": {
            "n": N_mc,
            "m_f": M_f,
            "m_g": M_g,
            "phi_f": Phi_f.ravel().tolist(),
            "lam_f": lam_f.tolist(),
            "phi_g": Phi_g.ravel().tolist(),
            "lam_g": lam_g.tolist(),
            "y": y_mc.tolist(),
        },
        "ddm": {
            "n_person": N_ddm,
            "n_trials": M_ddm,
            "data_json": ddm_data_json,
            "ddm_mir": ddm_mir,
            "ddm_info": ddm_info,
        },
    }
    out_path.write_text(json.dumps(payload))
    print(f"[prepare] wrote {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")


def _build_references() -> Dict[str, Dict[str, Any]]:
    from run_colab_baselines import _reference_from_high_budget

    refs: Dict[str, Dict[str, Any]] = {}
    refs["eight_schools_centered"] = {
        "ref": eight_schools_exact_reference(),
        "eps_tol": 0.20,
        "transform": eight_schools_transform_draws,
    }
    refs["rosenbrock_20d"] = {
        "ref": rosenbrock_20d_exact_reference(),
        "eps_tol": 0.20,
        "transform": None,
    }
    refs["ill_cond_gauss_100d"] = {
        "ref": ill_cond_gauss_100d_exact_reference(),
        "eps_tol": 0.20,
        "transform": None,
    }
    refs["bimodal_separated_20d"] = {
        "ref": bimodal_separated_20d_exact_reference(),
        "eps_tol": 0.20,
        "transform": None,
    }

    for builder in (build_birthdays_additive_gp, build_motorcycle_hsgp):
        spec = builder()
        tname = spec["name"]
        scored = spec["scored_indices"]
        ref_col = _reference_from_high_budget(
            tname, spec["log_prob_collapsed"], spec["dim_collapsed"], scored, init_scale=0.25
        )
        mean_raw = np.zeros(spec["dim_raw"])
        sd_raw = np.ones(spec["dim_raw"])
        q05_raw = np.full(spec["dim_raw"], -1.645)
        q95_raw = np.full(spec["dim_raw"], 1.645)
        mean_raw[scored] = ref_col.mean[scored]
        sd_raw[scored] = ref_col.sd[scored]
        q05_raw[scored] = ref_col.q05[scored]
        q95_raw[scored] = ref_col.q95[scored]
        ref_raw = TargetReference(
            name=tname,
            dim=spec["dim_raw"],
            mean=mean_raw,
            sd=sd_raw,
            q05=q05_raw,
            q95=q95_raw,
            scored_indices=scored,
        )
        refs[tname] = {"ref": ref_raw, "eps_tol": 0.20, "transform": None}

    ddm_spec = build_ddm_hierarchical(N=30, M=10, rho=0.0, beta_true=0.5, seed=2026)
    ddm_tname = ddm_spec["name"]
    ddm_scored = ddm_spec["scored_indices"]
    ddm_ref_col = _reference_from_high_budget(
        ddm_tname, ddm_spec["log_prob_collapsed"], ddm_spec["dim_collapsed"], ddm_scored, init_scale=0.15
    )
    ddm_ref_11 = TargetReference(
        name=ddm_tname,
        dim=11,
        mean=ddm_ref_col.mean[:11],
        sd=ddm_ref_col.sd[:11],
        q05=ddm_ref_col.q05[:11],
        q95=ddm_ref_col.q95[:11],
        scored_indices=np.arange(11),
    )
    refs[ddm_tname] = {"ref": ddm_ref_11, "eps_tol": 0.25, "transform": None}
    return refs


def _fmt(v: Optional[float], fmt: str = ".3f", suffix: str = "") -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{v:{fmt}}{suffix}"


def _detect_hw() -> str:
    cores = os.cpu_count() or 2
    cpu = platform.processor() or "x86_64"
    gpu = subprocess.getoutput("nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null").strip()
    if gpu and "not found" not in gpu.lower() and "failed" not in gpu.lower():
        return f"{gpu} · {cores} CPU cores ({cpu})"
    return f"{cores} CPU cores ({cpu})"


def score_runs(raw_json_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    refs = _build_references()
    runs = json.loads(raw_json_path.read_text())

    scored_results: List[ScoringResult] = []
    for r in runs:
        tname = r["target_name"]
        if tname not in refs:
            print(f"[warn] unknown target {tname}, skipping")
            continue
        spec = refs[tname]
        ref: TargetReference = spec["ref"]
        draws = np.asarray(r["draws"], dtype=np.float64)
        if spec["transform"] is not None and np.all(np.isfinite(draws)):
            draws = spec["transform"](draws)

        sr = evaluate_scoring_contract(
            draws=draws,
            ref=ref,
            method=r["method"],
            seed=int(r["seed"]),
            compile_time_s=float(r["compile_time_s"]),
            exec_time_s=float(r["exec_time_s"]),
            eps_tol=float(spec["eps_tol"]),
            n_divergences=int(r["n_divergences"]),
            log_z_est=r.get("log_z_est"),
            extra={
                "evals": int(r["evals"]),
                "route": r["route"],
                "completed": bool(r["completed"]),
                "timed_out": bool(r["timed_out"]),
                "vnext_rhat": r.get("vnext_rhat"),
                "vnext_ess": r.get("vnext_ess"),
                "claims": r.get("claims", []),
            },
        )
        scored_results.append(sr)
        print(
            f"  {tname:26s} | {r['method']:16s} | seed={sr.seed} | "
            f"total={sr.total_time_s:6.2f}s | eps={sr.worst_eps:6.3f} | "
            f"BiasESS/s={sr.bias_ess_per_s_worst:8.2f} | {sr.status} | route={r['route']}"
        )

    # Aggregate by (target_name, method) preserving target order
    target_order = [
        "eight_schools_centered",
        "rosenbrock_20d",
        "ill_cond_gauss_100d",
        "bimodal_separated_20d",
        "birthdays_additive_gp",
        "motorcycle_hsgp",
        "ddm_hierarchical_N30_M10",
    ]
    grouped: Dict[tuple, List[ScoringResult]] = {}
    for sr in scored_results:
        grouped.setdefault((sr.target_name, sr.method), []).append(sr)

    summaries: List[Dict[str, Any]] = []
    for tname in target_order:
        for method in ("Cascade_vNext", "Cascade_v02_Rust"):
            rs = grouped.get((tname, method), [])
            if not rs:
                continue
            agg = aggregate_scoring_results(rs)
            agg["target_name"] = tname
            agg["method"] = method
            agg["route"] = rs[0].extra.get("route", "")
            agg["timed_out_rate"] = sum(1 for x in rs if x.extra.get("timed_out")) / len(rs)
            agg["median_divergences"] = float(np.median([x.n_divergences for x in rs]))
            bulk_vals = [x.gated_bulk_min_ess_per_s for x in rs if x.gated_bulk_min_ess_per_s is not None]
            tail_vals = [x.gated_tail_min_ess_per_s for x in rs if x.gated_tail_min_ess_per_s is not None]
            agg["median_gated_bulk_min_ess_per_s"] = float(np.median(bulk_vals)) if bulk_vals else None
            agg["median_gated_tail_min_ess_per_s"] = float(np.median(tail_vals)) if tail_vals else None
            agg["claims_summary"] = [
                f"{c['tier']}:{c['kind']}" for c in rs[0].extra.get("claims", [])
            ]
            summaries.append(agg)

    hw_desc = _detect_hw()
    out_json = out_dir / "vnext_vs_v02.json"
    out_json.write_text(
        json.dumps(
            {
                "hardware": hw_desc,
                "runs": [sr.to_dict() for sr in scored_results],
                "summaries": summaries,
            },
            indent=2,
        )
    )

    lines = [
        "# Cascade vNext (`numenomics-vnext`) vs. Cascade v0.2 (`numenomics-algo::cascade`) — Head-to-Head Bake-Off",
        "",
        f"- **Hardware:** {hw_desc}",
        "- **Contract:** `docs/CASCADE_VNEXT_DESIGN.md` §6 (worst-parameter standardized error $\\varepsilon$, time-to-$\\varepsilon$ w/ & w/o compile time, Ground-Truth Bias-ESS/s, convergence-gated Bulk/Tail MinESS/s, divergences, censored rate, and `T1`/`T0` certificates).",
        "- **Replicates:** 3 seeds (`0, 1, 2`) per target, identical hardware and `TargetReference` objects.",
        "",
        "## 1. Head-to-Head Scoring-Contract Scoreboard (3-Seed Medians)",
        "",
        "| Target | Method | Route | Median $\\varepsilon_{\\text{worst}}$ | Bias-ESS/s | $t_{\\to\\varepsilon}$ (exec / total) | Gated Bulk / Tail MinESS/s | Censored | Status | Divs | Certificates |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :--- |",
    ]

    for s in summaries:
        t_exec = (
            _fmt(s["median_time_to_eps_exec_s"], ".2f", "s")
            if s["median_time_to_eps_exec_s"] is not None
            else "CENSORED"
        )
        t_tot = (
            _fmt(s["median_time_to_eps_total_s"], ".2f", "s")
            if s["median_time_to_eps_total_s"] is not None
            else "CENSORED"
        )
        bulk_s = _fmt(s["median_gated_bulk_min_ess_per_s"], ".1f")
        tail_s = _fmt(s["median_gated_tail_min_ess_per_s"], ".1f")
        cens = f"{100.0 * s['censored_rate']:.0f}%"
        status = "CONVERGED" if s["converged_rate"] >= 0.5 else "UNCONVERGED"
        certs = ", ".join(s["claims_summary"]) if s["claims_summary"] else "—"
        lines.append(
            f"| `{s['target_name']}` | `{s['method']}` | `{s['route']}` | "
            f"{_fmt(s['median_worst_eps'])} | {_fmt(s['median_bias_ess_per_s'], '.2f')} | "
            f"{t_exec} / {t_tot} | {bulk_s} / {tail_s} | {cens} | {status} | "
            f"{s['median_divergences']:.0f} | {certs} |"
        )

    out_md = out_dir / "vnext_vs_v02_report.md"
    out_md.write_text("\n".join(lines) + "\n")
    print(f"\n[score] wrote {out_json} and {out_md}")


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--out", required=True)
    p_prep.add_argument("--repo-root", default=".")

    p_score = sub.add_parser("score")
    p_score.add_argument("--raw-json", required=True)
    p_score.add_argument("--out-dir", required=True)

    args = p.parse_args()
    if args.cmd == "prepare":
        prepare_inputs(Path(args.out), Path(args.repo_root))
    elif args.cmd == "score":
        score_runs(Path(args.raw_json), Path(args.out_dir))


if __name__ == "__main__":
    main()

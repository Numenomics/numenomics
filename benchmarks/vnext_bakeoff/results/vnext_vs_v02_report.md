# Cascade vNext (`numenomics-vnext`) vs. Cascade v0.2 (`numenomics-algo::cascade`) — Head-to-Head Bake-Off

- **Hardware:** Tesla T4 · 2 CPU cores (x86_64)
- **Contract:** `docs/CASCADE_VNEXT_DESIGN.md` §6 (worst-parameter standardized error $\varepsilon$, time-to-$\varepsilon$ w/ & w/o compile time, Ground-Truth Bias-ESS/s, convergence-gated Bulk/Tail MinESS/s, divergences, censored rate, and `T1`/`T0` certificates).
- **Replicates:** 3 seeds (`0, 1, 2`) per target, identical hardware and `TargetReference` objects.

## 1. Head-to-Head Scoring-Contract Scoreboard (3-Seed Medians)

| Target | Method | Route | Median $\varepsilon_{\text{worst}}$ | Bias-ESS/s | $t_{\to\varepsilon}$ (exec / total) | Gated Bulk / Tail MinESS/s | Censored | Status | Divs | Certificates |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :--- |
| `eight_schools_centered` | `Cascade_vNext` | `CertifiedCore` | 0.265 | 2160.01 | CENSORED / CENSORED | — / — | 100% | UNCONVERGED | 0 | T0:Evidence, T1:EvidenceBounds, T1:TvBound, T1:PosteriorDraws |
| `eight_schools_centered` | `Cascade_v02_Rust` | `CascadeV02` | 0.046 | 4448.04 | 0.11s / 0.11s | 27673.4 / 18202.4 | 0% | CONVERGED | 0 | — |
| `rosenbrock_20d` | `Cascade_vNext` | `Tce` | 0.166 | 59.22 | 0.62s / 0.62s | 952.4 / 670.8 | 0% | CONVERGED | 0 | T2:Holonomy, T2:PosteriorDraws |
| `rosenbrock_20d` | `Cascade_v02_Rust` | `CascadeV02` | 0.158 | 107.25 | 0.37s / 0.37s | 2914.8 / 2258.7 | 0% | CONVERGED | 8 | — |
| `ill_cond_gauss_100d` | `Cascade_vNext` | `Tce` | 0.092 | 5.73 | 17.37s / 17.37s | 47.1 / 37.4 | 0% | CONVERGED | 0 | T0:Evidence, T2:Holonomy, T2:PosteriorDraws |
| `ill_cond_gauss_100d` | `Cascade_v02_Rust` | `CascadeV02` | 1.000 | 7.97 | CENSORED / CENSORED | — / — | 100% | UNCONVERGED | 0 | — |
| `bimodal_separated_20d` | `Cascade_vNext` | `TIMEOUT` | 0.729 | 0.00 | CENSORED / CENSORED | — / — | 100% | UNCONVERGED | 0 | — |
| `bimodal_separated_20d` | `Cascade_v02_Rust` | `CascadeV02` | 1.528 | 10.00 | CENSORED / CENSORED | — / — | 100% | UNCONVERGED | 0 | — |
| `birthdays_additive_gp` | `Cascade_vNext` | `TIMEOUT` | — | 0.00 | CENSORED / CENSORED | — / — | 100% | UNCONVERGED | 0 | — |
| `birthdays_additive_gp` | `Cascade_v02_Rust` | `CascadeV02` | — | 0.00 | CENSORED / CENSORED | — / — | 100% | UNCONVERGED | 0 | — |
| `motorcycle_hsgp` | `Cascade_vNext` | `TIMEOUT` | — | 0.00 | CENSORED / CENSORED | — / — | 100% | UNCONVERGED | 0 | — |
| `motorcycle_hsgp` | `Cascade_v02_Rust` | `CascadeV02` | — | 0.00 | CENSORED / CENSORED | — / — | 100% | UNCONVERGED | 0 | — |
| `ddm_hierarchical_N30_M10` | `Cascade_vNext` | `TIMEOUT` | — | 0.00 | CENSORED / CENSORED | — / — | 100% | UNCONVERGED | 0 | — |
| `ddm_hierarchical_N30_M10` | `Cascade_v02_Rust` | `CascadeV02` | — | 0.00 | CENSORED / CENSORED | — / — | 100% | UNCONVERGED | 0 | — |

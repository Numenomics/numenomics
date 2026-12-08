# Numenomics Cascade vNext — Official Scoring-Contract Baseline Report

- **Hardware:** Tesla T4 · 2 CPU cores · JAX 0.11.1 · BlackJAX 1.7.1
- **Contract:** `docs/CASCADE_VNEXT_DESIGN.md` §6 (worst-parameter standardized error $\varepsilon$, time-to-$\varepsilon$ w/ & w/o compile time, Ground-Truth Bias-ESS/s, convergence-gated MinESS/s, SBI split-conformal coverage & sharpness + `LC2ST`).

## 1. MCMC / SMC Scoring-Contract Scoreboard (3-Seed Medians)

| Target | Method | Median $\varepsilon_{\text{worst}}$ | Bias-ESS/s | $t_{\to\varepsilon}$ (exec / total) | Censored | Status | Divs |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: |
| `eight_schools_centered` | `Cascade_v02_Rust` | 0.046 | 4266.15 | 0.11s / 0.11s | 0% | CONVERGED | 0 |
| `rosenbrock_20d` | `Cascade_v02_Rust` | 0.158 | 104.05 | 0.38s / 0.38s | 0% | CONVERGED | 25 |
| `ill_cond_gauss_100d` | `Cascade_v02_Rust` | 1.000 | 8.00 | CENSORED / CENSORED | 100% | UNCONVERGED | 0 |
| `bimodal_separated_20d` | `Cascade_v02_Rust` | 1.528 | 24.30 | CENSORED / CENSORED | 100% | UNCONVERGED | 0 |
| `motorcycle_hsgp` | `Raw_Joint_NUTS_W4` | 0.099 | 1.64 | 32.19s / 45.40s | 0% | CONVERGED | 68 |
| `motorcycle_hsgp` | `Stage0_Collapsed_NUTS` | 0.092 | 1.46 | 46.43s / 61.94s | 0% | CONVERGED | 172 |
| `birthdays_additive_gp` | `Raw_Joint_NUTS_W4` | 0.098 | 0.42 | 153.30s / 167.79s | 0% | CONVERGED | 733 |
| `birthdays_additive_gp` | `Stage0_Collapsed_NUTS` | 0.053 | 3.00 | 83.18s / 96.26s | 0% | CONVERGED | 0 |
| `ddm_hierarchical_N30_M10` | `Raw_Joint_DDM_NUTS` | 0.134 | 0.40 | 92.28s / 108.68s | 0% | UNCONVERGED | 603 |
| `ddm_hierarchical_N30_M10` | `Girsanov_WallChart_NUTS` | 0.083 | 5.22 | 8.76s / 25.56s | 0% | CONVERGED | 0 |
| `ddm_hierarchical_N100_M10` | `Raw_Joint_DDM_NUTS` | 0.366 | 0.05 | 116.03s / 132.28s | 33% | UNCONVERGED | 738 |
| `ddm_hierarchical_N100_M10` | `Girsanov_WallChart_NUTS` | 0.081 | 4.38 | 15.04s / 33.21s | 0% | CONVERGED | 0 |
| `eight_schools_centered` | `NUTS_W4` | 0.243 | 0.95 | CENSORED / CENSORED | 100% | UNCONVERGED | 211 |
| `eight_schools_centered` | `NUTS_W256` | 0.283 | 0.41 | CENSORED / CENSORED | 100% | UNCONVERGED | 1810 |
| `eight_schools_centered` | `MEADS_GHMC_W4` | 1.449 | 0.07 | CENSORED / CENSORED | 100% | UNCONVERGED | 9600 |
| `eight_schools_centered` | `MEADS_GHMC_W256` | 0.247 | 1.79 | CENSORED / CENSORED | 100% | UNCONVERGED | 9 |
| `rosenbrock_20d` | `NUTS_W4` | 0.195 | 0.85 | 22.04s / 31.06s | 0% | CONVERGED | 2 |
| `rosenbrock_20d` | `NUTS_W256` | 0.055 | 7.51 | 31.63s / 43.06s | 0% | UNCONVERGED | 19 |
| `rosenbrock_20d` | `MEADS_GHMC_W4` | 3.212 | 0.02 | CENSORED / CENSORED | 100% | UNCONVERGED | 9600 |
| `rosenbrock_20d` | `MEADS_GHMC_W256` | 0.298 | 1.51 | CENSORED / CENSORED | 100% | UNCONVERGED | 0 |
| `ill_cond_gauss_100d` | `NUTS_W4` | 0.056 | 3.93 | 42.11s / 51.89s | 0% | CONVERGED | 0 |
| `ill_cond_gauss_100d` | `NUTS_W256` | 0.022 | 9.72 | 173.58s / 184.47s | 0% | CONVERGED | 0 |
| `ill_cond_gauss_100d` | `MEADS_GHMC_W4` | 3.212 | 0.01 | CENSORED / CENSORED | 100% | UNCONVERGED | 9600 |
| `ill_cond_gauss_100d` | `MEADS_GHMC_W256` | 0.452 | 0.60 | CENSORED / CENSORED | 100% | UNCONVERGED | 0 |
| `neals_funnel_20d` | `NUTS_W4` | 0.663 | 0.11 | CENSORED / CENSORED | 100% | UNCONVERGED | 1 |
| `neals_funnel_20d` | `NUTS_W256` | 0.294 | 0.19 | CENSORED / CENSORED | 100% | UNCONVERGED | 40 |
| `neals_funnel_20d` | `MEADS_GHMC_W4` | 0.989 | 0.17 | CENSORED / CENSORED | 100% | UNCONVERGED | 9600 |
| `neals_funnel_20d` | `MEADS_GHMC_W256` | 0.685 | 0.24 | CENSORED / CENSORED | 100% | UNCONVERGED | 2 |
| `bimodal_separated_20d` | `NUTS_W4` | 0.438 | 0.47 | 1.33s / 10.45s | 67% | UNCONVERGED | 0 |
| `bimodal_separated_20d` | `NUTS_W256` | 0.266 | 0.99 | CENSORED / CENSORED | 100% | UNCONVERGED | 0 |
| `bimodal_separated_20d` | `MEADS_GHMC_W4` | 3.212 | 0.01 | CENSORED / CENSORED | 100% | UNCONVERGED | 9600 |
| `bimodal_separated_20d` | `MEADS_GHMC_W256` | 0.368 | 0.90 | CENSORED / CENSORED | 100% | UNCONVERGED | 0 |
| `eight_schools_centered` | `ChEES_HMC_W4` | 0.229 | 2.89 | CENSORED / CENSORED | 100% | UNCONVERGED | 71 |
| `eight_schools_centered` | `ChEES_HMC_W256` | 0.072 | 23.62 | 5.08s / 7.77s | 0% | UNCONVERGED | 160 |
| `rosenbrock_20d` | `ChEES_HMC_W4` | 0.206 | 3.71 | 6.17s / 8.15s | 67% | UNCONVERGED | 336 |
| `rosenbrock_20d` | `ChEES_HMC_W256` | 0.048 | 52.18 | 4.67s / 7.10s | 0% | CONVERGED | 5 |
| `ill_cond_gauss_100d` | `ChEES_HMC_W4` | 0.126 | 7.71 | 5.07s / 6.96s | 33% | UNCONVERGED | 0 |
| `ill_cond_gauss_100d` | `ChEES_HMC_W256` | 0.038 | 71.95 | 6.19s / 9.17s | 0% | UNCONVERGED | 0 |
| `neals_funnel_20d` | `ChEES_HMC_W4` | 0.701 | 0.35 | CENSORED / CENSORED | 100% | UNCONVERGED | 9 |
| `neals_funnel_20d` | `ChEES_HMC_W256` | 0.604 | 0.29 | CENSORED / CENSORED | 100% | UNCONVERGED | 0 |
| `bimodal_separated_20d` | `ChEES_HMC_W4` | 0.436 | 0.95 | 3.35s / 5.34s | 67% | UNCONVERGED | 0 |
| `bimodal_separated_20d` | `ChEES_HMC_W256` | 0.353 | 1.19 | CENSORED / CENSORED | 100% | UNCONVERGED | 0 |

## 2. SBI Heavy-Tail Cognitive Scoreboard (3-Seed Means, Target Coverage = 0.90)

| Method | Regime | Proper Log Score | Split-Conformal Coverage | Mean 90% Width | LC2ST Stat |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `Gaussian_NPE_Baseline` | `in_dist` | -3.171 | 0.904 | 1.772 | 0.0091 |
| `Gaussian_NPE_Baseline` | `prior_shift` | -4.259 | 0.824 | 2.166 | — |
| `Gaussian_NPE_Baseline` | `misspecified` | -6.160 | 0.628 | 2.032 | — |
| `TailFlow_SBI_Prototype` | `in_dist` | -3.124 | 0.903 | 1.784 | 0.0107 |
| `TailFlow_SBI_Prototype` | `prior_shift` | -3.862 | 0.851 | 2.153 | — |
| `TailFlow_SBI_Prototype` | `misspecified` | -5.529 | 0.617 | 2.018 | — |

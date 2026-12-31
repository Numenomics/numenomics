# Numenomics

Native Rust probabilistic programming language (**Numenomics PPL**, `.num`) and **Cascade** Bayesian inference engine with zero-copy read-only NumPy views, certificate-checked graph rewrites, fast approximate inference (`optimize`, `laplace`, `pathfinder`), tabular DataFrame ingestion, Stan / PyMC / NumPyro importers, and BridgeStan support.

- **Website:** [numenomics.com](https://numenomics.com)
- **Documentation:** [numenomics.com/docs](https://numenomics.com/docs/)
- **Source & Issues:** [github.com/Numenomics/numenomics](https://github.com/Numenomics/numenomics)
- **Language & Importer Guides:** [NumPyro Lowering Guide](https://github.com/Numenomics/numenomics/blob/main/bindings/numenomics-py/LOWERING_NUMPYRO.md) · [`.num` LLM Reference (`docs/llms.txt`)](https://github.com/Numenomics/numenomics/blob/main/docs/llms.txt)

## Installation

Prebuilt universal `cp310-abi3` wheels are published for Linux (`x86_64`, `aarch64`), macOS (`arm64`), and Windows (`x64`) across Python 3.10+ with zero C++ toolchain required:

```bash
pip install numenomics
```

Optional ArviZ integration:

```bash
pip install "numenomics[arviz]"
```

## Quickstart

### Declarative Numenomics PPL

```python
import numenomics as nm

with nm.model("schools") as m:
    G = m.dim_set("G")
    N = m.dim_set("N")
    g = m.data("g", nm.Index(G)[N])
    y = m.data("y", nm.Real[N])

    mu = m.rv("mu", nm.Normal(0, 5))
    tau = m.rv("tau", nm.HalfNormal(5), support=nm.Positive)
    sigma = m.rv("sigma", nm.Exponential(1), support=nm.Positive)
    with m.plate("j", G) as j:
        a = m.rv("a", nm.Normal(mu, tau), index=j)
    with m.plate("i", N) as i:
        m.observe(y[i], nm.Normal(a[g[i]], sigma))

data = {"dims": {"G": 2, "N": 4}, "g": [0, 0, 1, 1], "y": [1.0, 1.2, 2.0, 2.1]}
print(m.explain(data))
fit = m.sample(data, chains=4, warmup=200, draws=500, seed=42)
```

### Tabular DataFrame Inputs (`pandas`, `polars`, `pyarrow`)

Pass a `pandas.DataFrame`, `polars.DataFrame`, or `pyarrow.Table` directly to `m.explain(df)`, `m.sample(df)`, `nm.optimize_num(...)`, `nm.laplace_num(...)`, `nm.pathfinder_num(...)`, or `fit.predict(new_df)` — or inspect the bound payload and factor-level encodings explicitly with `nm.prepare_tabular_data(df, m)`:

```python
import pandas as pd
import numenomics as nm

df = pd.DataFrame({"g": ["north", "north", "south", "south"], "y": [1.0, 1.2, 2.0, 2.1]})
prepared = nm.prepare_tabular_data(df, m)
fit = m.sample(df, chains=4, warmup=200, draws=500, seed=42)
```

### Fast Inference Modes (`optimize`, `laplace`, `pathfinder`)

Run L-BFGS MAP / penalized-MLE point estimation, Laplace Gaussian approximation at the MAP mode, or multi-path Pathfinder with PSIS resampling either via dedicated helpers or via `mode=` on `sample` / `sample_num`:

```python
opt = nm.optimize_num(m, data, jacobian=True)
lap = nm.laplace_num(m, data, draws=1000, seed=42)
pf  = nm.pathfinder_num(m, data, paths=4, draws=1000, seed=42)

# Or select the inference mode directly on `sample` / `sample_num`:
fit_pf = m.sample(data, mode="pathfinder", draws=1000, seed=42)
fit_nuts = m.sample(data, mode="nuts", chains=4, warmup=200, draws=500, seed=42)
```

### Prediction, Model Criticism & ArviZ

```python
# Out-of-sample predictions (linear predictor, response expectation, posterior predictive)
lin  = fit.posterior_linpred(newdata, seed=42)
ep   = fit.posterior_epred(newdata, seed=42)
pp   = fit.posterior_predict(newdata, seed=42)
pred = fit.predict(newdata, kind="predict", allow_new_levels=True, seed=42)

# PSIS-LOO-CV, pairwise model comparison & stacking, power-scaling sensitivity, ArviZ
loo1 = fit.loo(data)
cmp  = nm.loo_compare({"m1": loo1, "m2": loo2})
ps   = fit.priorsense(data, alpha=1.05)
idata = nm.to_arviz(fit)
```

### Importers (NumPyro, PyMC & Stan)

Translate existing NumPyro, PyMC, and Stan models directly into `.num`:

```python
lowered_np = nm.from_numpyro(numpyro_model, X, y)
fit_np = lowered_np.sample(lowered_np.extracted_data, chains=4, draws=500, seed=42)

lowered_pm = nm.from_pymc(pymc_model)
imported_stan = nm.import_stan(stan_source, model_name="schools")
```

See [`LOWERING_NUMPYRO.md`](https://github.com/Numenomics/numenomics/blob/main/bindings/numenomics-py/LOWERING_NUMPYRO.md) for the exact NumPyro lowering contract.

### Direct Sampling & BridgeStan

```python
import numenomics

funnel = numenomics.run_nuts_golden("neals_funnel", dim=10, n_chains=4, n_draws=1000, seed=42)
res = numenomics.run_stan_nuts("model_model.so", data_json="data.json", n_chains=4, n_draws=1000)
```

## License

Licensed under the [Apache License, Version 2.0](https://github.com/Numenomics/numenomics/blob/main/LICENSE).

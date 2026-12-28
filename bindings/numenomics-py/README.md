# Numenomics

Native Rust probabilistic programming language (**Numenomics PPL**, `.num`) and **Cascade** Bayesian inference engine with zero-copy read-only NumPy views, certificate-checked graph rewrites, Stan & PyMC migration importers, and BridgeStan support.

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

PyMC and Stan models can also be translated directly to `.num` via `nm.from_pymc(...)` and `nm.import_stan(...)`.

### Direct Sampling & BridgeStan

```python
import numenomics

funnel = numenomics.run_nuts_golden("neals_funnel", dim=10, n_chains=4, n_draws=1000, seed=42)
res = numenomics.run_stan_nuts("model_model.so", data_json="data.json", n_chains=4, n_draws=1000)
```

## License

Licensed under the [Apache License, Version 2.0](https://github.com/Numenomics/numenomics/blob/main/LICENSE).

# Numenomics

Native Rust probabilistic programming language (**Numenomics PPL**) and **Cascade** Bayesian inference engine with zero-copy read-only NumPy views, declarative `.num` modeling, Stan & PyMC migration importers, and BridgeStan support.

- **Website:** [numenomics.com](https://numenomics.com)
- **Documentation:** [numenomics.com/docs](https://numenomics.com/docs/)
- **Source & Issues:** [github.com/Numenomics/numenomics](https://github.com/Numenomics/numenomics)

## Installation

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

@nm.model
def eight_schools(m):
    G = m.dim("G")
    sigma = m.data("sigma", nm.Positive, G)
    y = m.data("y", nm.Real, G)

    mu = m.param("mu", nm.Real) ~ nm.Normal(0.0, 5.0)
    tau = m.param("tau", nm.Positive) ~ nm.HalfCauchy(5.0)
    with m.plate("j", G) as j:
        theta = m.param("theta", nm.Real, G)[j] ~ nm.Normal(mu, tau)
        m.observe(y[j] ~ nm.Normal(theta, sigma[j]))

source = nm.export_num(eight_schools)
print(nm.ppl_check(source))
```

### Direct Sampling & BridgeStan

```python
import numenomics

funnel = numenomics.run_nuts_golden("neals_funnel", dim=10, n_chains=4, n_draws=1000, seed=42)
res = numenomics.run_stan_nuts("model_model.so", data_json="data.json", n_chains=4, n_draws=1000)
```

## License

Licensed under the [Apache License, Version 2.0](https://github.com/Numenomics/numenomics/blob/main/LICENSE).

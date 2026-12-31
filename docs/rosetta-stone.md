# Numenomics `.num` Rosetta Stone

Side-by-side translation guide mapping **Stan**, **PyMC**, **R (`model({})`)**, and **Python (`with model(...)`)** idioms directly to canonical **`.num`** models.

Every `.num` snippet in Sections 1–13 matches the current `numenomics-syntax` lexer, parser, lowerer, and Pass-0 static checker verbatim. Install the CLI via `cargo binstall numenomics-cli numenomics-lsp` or `cargo install numenomics-cli numenomics-lsp` (crates.io) and compare fits with `numenomics loo-compare`.

---

## 1. Hierarchical Varying Intercepts (Eight Schools)

In `.num`, you write the natural centered parameterization. Pass 2 collapses observation sufficient statistics (`Obs → School`) and Pass 4 eliminates `alpha[School]` analytically via certified `LogQuad` / `BlockDiag` elimination (`10,003 → 3 → 10,003`).

### `.num`
```num
model schools[School, Obs](
    school: index[School][Obs],
    y: real[Obs]
) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(5)
    sigma: positive ~ exponential(1)
    plate g in School {
        alpha[g] ~ normal(mu, tau)
    }
    plate i in Obs {
        observe y[i] ~ normal(alpha[school[i]], sigma)
    }
    emit school_mean = alpha
}
```

### Stan
```stan
data {
  int<lower=1> J;
  int<lower=1> N;
  array[N] int<lower=1, upper=J> school;
  vector[N] y;
}
parameters {
  real mu;
  real<lower=0> tau;
  real<lower=0> sigma;
  vector[J] alpha;
}
model {
  mu ~ normal(0, 5);
  tau ~ normal(0, 5);
  sigma ~ exponential(1);
  alpha ~ normal(mu, tau);
  y ~ normal(alpha[school], sigma);
}
```

### PyMC
```python
with pm.Model(coords={"School": schools, "Obs": obs}) as m:
    mu = pm.Normal("mu", 0, 5)
    tau = pm.HalfNormal("tau", 5)
    sigma = pm.Exponential("sigma", 1)
    alpha = pm.Normal("alpha", mu, tau, dims="School")
    pm.Normal("y", alpha[school_idx], sigma, observed=y_obs, dims="Obs")
```

### R (`numenomics`)
```r
schools <- model({
  School <- dim_set()
  Obs <- dim_set()
  school[Obs] <- data(index(School))
  y[Obs] <- data(real())
  mu ~ normal(0, 5)
  tau: positive() ~ half_normal(5)
  sigma: positive() ~ exponential(1)
  alpha[School] ~ normal(mu, tau)
  observe(y[Obs]) ~ normal(alpha[school[Obs]], sigma)
  emit(school_mean = alpha)
})
```

### Python (`numenomics`)
```python
with model(School=J, Obs=N) as m:
    mu = rv("mu", Normal(0, 5))
    tau = rv("tau", HalfNormal(5), support=Positive)
    sigma = rv("sigma", Exponential(1), support=Positive)
    alpha = rv("alpha", Normal(mu, tau), plate=School)
    observe("y", Normal(alpha[school_idx], sigma), plate=Obs, data=y_obs)
    emit("school_mean", alpha)
```

---

## 2. Horseshoe Shrinkage Regression

### `.num`
```num
model horseshoe[Obs, P](
    X: real[Obs, P],
    y: real[Obs]
) {
    tau: positive ~ half_cauchy(1)
    sigma: positive ~ exponential(1)
    plate j in P {
        lam[j]: positive ~ half_cauchy(1)
        beta[j] ~ normal(0, tau * lam[j])
    }
    plate i in Obs {
        observe y[i] ~ normal(dot(X[i], beta), sigma)
    }
}
```

### Stan
```stan
data {
  int<lower=1> N;
  int<lower=1> P;
  matrix[N, P] X;
  vector[N] y;
}
parameters {
  real<lower=0> tau;
  real<lower=0> sigma;
  vector<lower=0>[P] lam;
  vector[P] beta;
}
model {
  tau ~ cauchy(0, 1);
  sigma ~ exponential(1);
  lam ~ cauchy(0, 1);
  beta ~ normal(0, tau * lam);
  y ~ normal(X * beta, sigma);
}
```

### PyMC
```python
with pm.Model(coords={"Obs": obs, "P": features}) as m:
    tau = pm.HalfCauchy("tau", 1)
    sigma = pm.Exponential("sigma", 1)
    lam = pm.HalfCauchy("lam", 1, dims="P")
    beta = pm.Normal("beta", 0, tau * lam, dims="P")
    pm.Normal("y", pt.dot(X, beta), sigma, observed=y_obs, dims="Obs")
```

### R / Python (`numenomics`)
```r
hs <- model({
  tau: positive() ~ half_cauchy(1)
  sigma: positive() ~ exponential(1)
  lam[P]: positive() ~ half_cauchy(1)
  beta[P] ~ normal(0, tau * lam[P])
  observe(y[Obs]) ~ normal(dot(X[Obs], beta), sigma)
})
```

---

## 3. GLMM with Nested `IndexMap`

Declaring `Obs: nested(County, county)` binds the validated `IndexMap` directly into the dimension type so Pass 0 enforces domain/codomain safety and Pass 2 recognizes group aggregation.

### `.num`
```num
model radon_poisson[County, Obs: nested(County, county), Feature](
    county: index[County][Obs],
    X: real[Obs, Feature],
    y: int[Obs]
) {
    mu_a ~ normal(0, 5)
    tau_a: positive ~ half_normal(2)
    plate c in County {
        a[c] ~ normal(mu_a, tau_a)
    }
    plate k in Feature {
        beta[k] ~ normal(0, 2.5)
    }
    plate i in Obs {
        observe y[i] ~ poisson_log(a[county[i]] + dot(X[i], beta))
    }
}
```

### Stan
```stan
data {
  int<lower=1> C;
  int<lower=1> N;
  int<lower=1> K;
  array[N] int<lower=1, upper=C> county;
  matrix[N, K] X;
  array[N] int<lower=0> y;
}
parameters {
  real mu_a;
  real<lower=0> tau_a;
  vector[C] a;
  vector[K] beta;
}
model {
  mu_a ~ normal(0, 5);
  tau_a ~ normal(0, 2);
  a ~ normal(mu_a, tau_a);
  beta ~ normal(0, 2.5);
  y ~ poisson_log(a[county] + X * beta);
}
```

### PyMC
```python
with pm.Model(coords={"County": counties, "Obs": obs, "Feature": feats}) as m:
    mu_a = pm.Normal("mu_a", 0, 5)
    tau_a = pm.HalfNormal("tau_a", 2)
    a = pm.Normal("a", mu_a, tau_a, dims="County")
    beta = pm.Normal("beta", 0, 2.5, dims="Feature")
    eta = a[county_idx] + pt.dot(X, beta)
    pm.Poisson("y", pt.exp(eta), observed=y_obs, dims="Obs")
```

### R / Python (`numenomics`)
```python
with model(County=C, Obs=N, Feature=K) as m:
    mu_a = rv("mu_a", Normal(0, 5))
    tau_a = rv("tau_a", HalfNormal(2), support=Positive)
    a = rv("a", Normal(mu_a, tau_a), plate=County)
    beta = rv("beta", Normal(0, 2.5), plate=Feature)
    observe("y", PoissonLog(a[county_idx] + dot(X, beta)), plate=Obs, data=y_obs)
```

---

## 4. Discrete HMM with `seq Time` and Guarded `select`

Unlike Stan—where users hand-write the forward algorithm with `log_sum_exp`—`.num` declares `finite[State]` latents directly. Pass 0 enforces flow-sensitive index safety (`N30`): omitting `select(t == 0, ...)` is refused with a JSON counterexample `{"Time": 0}`.

### `.num`
```num
model hmm[seq Time, State](
    y: real[Time]
) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        mu[s] ~ normal(0, 5)
    }
    sigma: positive ~ exponential(1)
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ normal(mu[z[t]], sigma)
    }
}
```

### Stan (manual forward algorithm)
```stan
parameters {
  simplex[K] pi;
  array[K] simplex[K] trans;
  vector[K] mu;
  real<lower=0> sigma;
}
model {
  vector[K] lp = log(pi);
  for (k in 1:K) lp[k] += normal_lpdf(y[1] | mu[k], sigma);
  for (t in 2:T) {
    vector[K] lp_next;
    for (k in 1:K) {
      lp_next[k] = log_sum_exp(lp + log(trans[:, k])) + normal_lpdf(y[t] | mu[k], sigma);
    }
    lp = lp_next;
  }
  target += log_sum_exp(lp);
}
```

### PyMC
```python
with pm.Model() as m:
    pi = pm.Dirichlet("pi", np.ones(K))
    trans = pm.Dirichlet("trans", np.ones(K), shape=(K, K))
    mu = pm.Normal("mu", 0, 5, shape=K)
    sigma = pm.Exponential("sigma", 1)
    # Discrete marginalization requires pymc-extras or custom pytensor.scan
```

### R / Python (`numenomics`)
```python
with model(Time=seq(T), State=K) as m:
    pi = rv("pi", Dirichlet(ones(State)), support=Simplex(State))
    trans = rv("trans", Dirichlet(ones(State)), plate=State, support=Simplex(State))
    mu = rv("mu", Normal(0, 5), plate=State)
    sigma = rv("sigma", Exponential(1), support=Positive)
    z = rv("z", Categorical(select(t == 0, pi, trans[z[t - 1]])), plate=Time, support=Finite(State))
    observe("y", Normal(mu[z], sigma), plate=Time, data=y_obs)
```

---

## 5. Gaussian Process with `rbf + diag`

Structured `LinOp` composition (`rbf(x, alpha, ell) + diag(sigma * sigma, N)`) preserves algebraic positive-definiteness without manual Cholesky boilerplate or jitter pattern matching.

### `.num`
```num
model gp_reg[N](
    x: real[N],
    y: real[N]
) {
    alpha: positive ~ half_normal(2)
    ell: positive ~ inv_gamma(5, 5)
    sigma: positive ~ half_normal(1)
    K = rbf(x, alpha, ell) + diag(sigma * sigma, N)
    observe y ~ mv_normal(zeros(N), K)
}
```

### Stan
```stan
data {
  int<lower=1> N;
  array[N] real x;
  vector[N] y;
}
parameters {
  real<lower=0> alpha;
  real<lower=0> ell;
  real<lower=0> sigma;
}
model {
  alpha ~ normal(0, 2);
  ell ~ inv_gamma(5, 5);
  sigma ~ normal(0, 1);
  matrix[N, N] K = gp_exp_quad_cov(x, alpha, ell);
  for (n in 1:N) K[n, n] += square(sigma);
  y ~ multi_normal_cholesky(rep_vector(0, N), cholesky_decompose(K));
}
```

### PyMC
```python
with pm.Model() as m:
    alpha = pm.HalfNormal("alpha", 2)
    ell = pm.InverseGamma("ell", 5, 5)
    sigma = pm.HalfNormal("sigma", 1)
    cov = alpha**2 * pm.gp.cov.ExpQuad(1, ell)
    gp = pm.gp.Marginal(cov_func=cov)
    gp.marginal_likelihood("y", X=x[:, None], y=y_obs, sigma=sigma)
```

### R / Python (`numenomics`)
```python
with model(N=N) as m:
    alpha = rv("alpha", HalfNormal(2), support=Positive)
    ell = rv("ell", InvGamma(5, 5), support=Positive)
    sigma = rv("sigma", HalfNormal(1), support=Positive)
    K = rbf(x, alpha, ell) + diag(sigma * sigma, N)
    observe("y", MvNormal(zeros(N), K), data=y_obs)
```

---

## 6. Two-Layer Bayesian Neural Network (BNN)

Unindexed array declarations like `w1: real[In, H] ~ normal(0, 1)` lift non-event dimensions into factor plates automatically.

### `.num`
```num
model bnn[Obs, In, H](
    X: real[Obs, In],
    y: real[Obs]
) {
    w1: real[In, H] ~ normal(0, 1)
    b1: real[H] ~ normal(0, 1)
    w2: real[H] ~ normal(0, 1)
    b2 ~ normal(0, 1)
    sigma: positive ~ exponential(1)
    plate i in Obs {
        observe y[i] ~ normal(dot(tanh(X[i] @ w1 + b1), w2) + b2, sigma)
    }
}
```

### Stan
```stan
parameters {
  matrix[In, H] w1;
  row_vector[H] b1;
  vector[H] w2;
  real b2;
  real<lower=0> sigma;
}
model {
  to_vector(w1) ~ normal(0, 1);
  b1 ~ normal(0, 1);
  w2 ~ normal(0, 1);
  b2 ~ normal(0, 1);
  sigma ~ exponential(1);
  for (i in 1:N) {
    y[i] ~ normal(tanh(X[i] * w1 + b1) * w2 + b2, sigma);
  }
}
```

### PyMC
```python
with pm.Model() as m:
    w1 = pm.Normal("w1", 0, 1, shape=(In, H))
    b1 = pm.Normal("b1", 0, 1, shape=(H,))
    w2 = pm.Normal("w2", 0, 1, shape=(H,))
    b2 = pm.Normal("b2", 0, 1)
    sigma = pm.Exponential("sigma", 1)
    h = pt.tanh(X @ w1 + b1)
    pm.Normal("y", h @ w2 + b2, sigma, observed=y_obs)
```

---

## 7. Hygienic Reusable Submodels & Modules

Calling `a = varying_intercept[School](mu)` namespaces all internal latents as `a.tau`, `a.alpha`—multiple instantiations never collide.

### `.num`
```num
module hierarchy

model varying_intercept[Group](mu: real) {
    tau: positive ~ exponential(1)
    plate g in Group {
        alpha[g] ~ normal(mu, tau)
    }
    return alpha
}

model crossed[G1, G2, Obs](
    g1: index[G1][Obs],
    g2: index[G2][Obs],
    y: real[Obs]
) {
    mu ~ student_t(4, 0, 5)
    sigma: positive ~ exponential(1)
    a = varying_intercept[G1](mu)
    b = varying_intercept[G2](0)
    plate i in Obs {
        observe y[i] ~ normal(a[g1[i]] + b[g2[i]], sigma)
    }
}
```

### Stan
```stan
// Requires manual prefixing (a_tau, b_tau, a_alpha, b_alpha) in parameters/model blocks.
// Stan functions cannot declare new parameters.
```

### PyMC
```python
def varying_intercept(prefix, dim, mu):
    tau = pm.Exponential(f"{prefix}.tau", 1)
    return pm.Normal(f"{prefix}.alpha", mu, tau, dims=dim)
```

---

## 8. Generated Quantities (`emit`) & `<dist>_rng`

`emit` always evaluates against the immutable Level 1 `Model` using reconstructed constrained draws (never invalidated by Pass 2/4 eliminations). All **62/62** built-in distributions provide `<dist>_rng(...)` random-variate generators inside `emit` (and `import-stan` translates Stan `generated quantities` blocks directly into `emit` statements).

### `.num`
```num
model logistic[Obs, P](
    X: real[Obs, P],
    y: int[Obs]
) {
    alpha ~ normal(0, 5)
    plate k in P {
        beta[k] ~ normal(0, 2.5)
    }
    plate i in Obs {
        observe y[i] ~ bernoulli_logit(alpha + dot(X[i], beta))
    }
    emit odds_ratio = exp(beta)
    emit intercept_prob = sigmoid(alpha)
    emit y_rep = bernoulli_logit_rng(alpha + X @ beta)
}
```

### Stan
```stan
generated quantities {
  vector[P] odds_ratio = exp(beta);
  real intercept_prob = inv_logit(alpha);
  array[N] int y_rep = bernoulli_logit_rng(alpha + X * beta);
}
```

### PyMC
```python
with m:
    pm.Deterministic("odds_ratio", pt.exp(beta))
    pm.Deterministic("intercept_prob", pm.math.sigmoid(alpha))
```

---

## 9. AR(1) / State-Space Sequence with `scan_all`

Ordered sequences declare `seq Time` and accumulate state cleanly via functional `scan` / `scan_all`.

### `.num`
```num
model ar1[seq Time](
    y: real[Time]
) {
    phi: interval(-1, 1) ~ uniform(-1, 1)
    sigma: positive ~ half_normal(1)
    x0 ~ normal(0, 1)
    plate t in Time {
        eps[t] ~ normal(0, sigma)
    }
    x = scan_all t in Time init x0 with |prev| { phi * prev + eps[t] }
    plate t in Time {
        observe y[t] ~ normal(x[t], sigma)
    }
}
```

### Stan
```stan
transformed parameters {
  vector[T] x;
  x[1] = phi * x0 + eps[1];
  for (t in 2:T) x[t] = phi * x[t - 1] + eps[t];
}
```

### PyMC
```python
# Requires pytensor.scan or pm.AR
x, _ = pytensor.scan(lambda e, prev, phi: phi * prev + e, sequences=eps, outputs_info=x0, non_sequences=phi)
```

---

## 10. Ordered Cutpoints (Ordinal Latent Thresholds)

### `.num`
```num
model ordinal_base[Obs, Cut](
    y: int[Obs]
) {
    c: ordered[Cut] ~ normal(0, 5)
    eta ~ normal(0, 1)
    emit threshold = c
    emit mean_shift = eta
}
```

### Stan
```stan
parameters {
  ordered[K - 1] c;
  real eta;
}
model {
  c ~ normal(0, 5);
  eta ~ normal(0, 1);
}
```

### PyMC
```python
with pm.Model() as m:
    c = pm.Normal("c", 0, 5, transform=pm.distributions.transforms.univariate_ordered, shape=K - 1)
    eta = pm.Normal("eta", 0, 1)
```

---

## 11. Simplex & Mixture Components

### `.num`
```num
model gmm[Obs, K](
    y: real[Obs]
) {
    w: simplex[K] ~ dirichlet(ones(K))
    plate k in K {
        mu[k] ~ normal(0, 5)
    }
    sigma: positive ~ exponential(1)
    plate i in Obs {
        z[i]: finite[K] ~ categorical(w)
        observe y[i] ~ normal(mu[z[i]], sigma)
    }
}
```

### Stan (manual log-sum-exp)
```stan
model {
  for (i in 1:N) {
    vector[K] lps = log(w);
    for (k in 1:K) lps[k] += normal_lpdf(y[i] | mu[k], sigma);
    target += log_sum_exp(lps);
  }
}
```

### PyMC
```python
with pm.Model() as m:
    w = pm.Dirichlet("w", np.ones(K))
    mu = pm.Normal("mu", 0, 5, shape=K)
    sigma = pm.Exponential("sigma", 1)
    pm.NormalMixture("y", w=w, mu=mu, sigma=sigma, observed=y_obs)
```

---

## 12. Correlated Random Effects with LKJ Cholesky

### `.num`
```num
model corr_slopes[Group, K](
    y: real[Group, K]
) {
    L: chol_corr[K] ~ lkj_corr_chol(2.0)
    mu: real[K] ~ normal(0, 5)
    plate g in Group {
        observe y[g] ~ mv_normal_chol(mu, L)
    }
}
```

### Stan
```stan
parameters {
  cholesky_factor_corr[K] L;
  vector[K] mu;
}
model {
  L ~ lkj_corr_cholesky(2.0);
  mu ~ normal(0, 5);
  for (g in 1:G) y[g] ~ multi_normal_cholesky(mu, L);
}
```

### PyMC
```python
with pm.Model() as m:
    L, corr, stds = pm.LKJCholeskyCov("L", n=K, eta=2.0, sd_dist=pm.Exponential.dist(1.0))
    mu = pm.Normal("mu", 0, 5, shape=K)
    pm.MvNormal("y", mu=mu, chol=L, observed=y_obs)
```

---

## 13. Likelihood Modifiers, Supports, Linear Algebra, `*_lpdf` Kernels, ODEs & Tabular Inputs

Numenomics supports chainable likelihood modifiers (`| trunc(lo, hi)`, `| cens(lo, hi)`, `| weight(w)`, `| mi(mask)`), 13 typed supports (including `positive_ordered[K]`, `chol_cov[M, N]`, `spd[K]`, `unit_vector[K]`), 16 linear-algebra ops + `kron(A, B)`, seven built-in `*_lpdf` density kernels (`normal_lpdf`, `mv_normal_lpdf`, `mv_normal_chol_lpdf`, `mv_student_t_lpdf`, `mv_student_t_chol_lpdf`, `mv_normal_mix_lpdf`, `mv_student_t_mix_lpdf`), 7-arg `ode_rk45_lotka_volterra(y0, t0, ts, theta, rtol, atol, max_steps)`, and direct tabular data inputs (CLI CSV/TSV/Parquet, Python `pandas`/`polars`/`pyarrow`, R `data.frame`/`tibble`, and Julia `Tables.jl`/`DataFrames.jl`):

```num
// Truncation, open-sided censoring (`_` leaves a bound open), and observation weights
model modifiers[Obs](
    y: real[Obs],
    t: positive[Obs],
    censor_time: positive[Obs],
    w: positive[Obs]
) {
    mu ~ normal(0, 5)
    sigma: positive ~ exponential(1)
    rate: positive ~ exponential(1)
    plate i in Obs {
        observe y[i] ~ normal(mu, sigma) | trunc(0, 10)
        observe t[i] ~ exponential(rate) | cens(censor_time[i], _)
        observe y[i] ~ normal(mu, sigma) | weight(w[i])
    }
}

// Missing-value indicator (`is_missing: bool[Obs]` on parameter or `observe`)
model masked[Obs](is_missing: bool[Obs], y: real[Obs] | mi(is_missing)) {
    mu ~ normal(0, 5)
    sigma: positive ~ exponential(1)
    plate i in Obs {
        observe y[i] ~ normal(mu, sigma)
    }
}

// Structured supports: positive_ordered[K], chol_cov[M, N], spd[K], unit_vector[K]
// Built-in linear algebra & math helpers:
// cholesky(A), solve_lower(L, b), lower_self_transpose(L), eigenvalues_sym(A),
// eigenvectors_sym(A), log_determinant(A), quad_form(A, B), tcrossprod(A), crossprod(A),
// diag_pre_multiply(v, M), diag_post_multiply(M, v), trace(A), diagonal(A),
// cumulative_sum(v), variance(x), sd(x), kron(A, B), log_add_exp(a, b),
// cauchit_inv(eta), hypot(x, y), floor(x), ceil(x)
// Built-in log-density kernels & 7-arg RK45 ODE tolerances:
// normal_lpdf(x, mu, sigma), mv_normal_lpdf(x, mu, Sigma), mv_normal_chol_lpdf(x, mu, L),
// mv_student_t_lpdf(x, nu, mu, Sigma), mv_student_t_chol_lpdf(x, nu, mu, L),
// mv_normal_mix_lpdf(x, log_w, mu, Sigma), mv_student_t_mix_lpdf(x, log_w, nu, mu, Sigma)
// sol = ode_rk45_lotka_volterra(y0, t0, ts, theta, 1e-6, 1e-6, 1000000)
```

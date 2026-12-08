
data {
  int<lower=1> N, n;
  array[n] int<lower=1, upper=N> id;
  vector<lower=0>[n] rt;
  array[n] int<lower=0, upper=1> dec;
  vector[N] y;
  int<lower=0, upper=1> drift_log;
}
transformed data {
  array[sum(dec)] int up;
  array[n - sum(dec)] int lo;
  { int a = 1; int b = 1;
    for (k in 1:n) if (dec[k]) { up[a] = k; a += 1; } else { lo[b] = k; b += 1; } }
}
parameters {
  vector[3] alpha;              // intercepts: drift, log bs, log ndt
  vector<lower=0>[3] tau;       // random-effect sds
  matrix[3, N] z;               // non-centered latents
  real beta0;
  vector[3] beta;
  real<lower=0> sigma;
}
transformed parameters {
  matrix[3, N] u = diag_pre_multiply(tau, z);
}
model {
  vector[N] eta = alpha[1] + u[1]';
  vector[N] drift = drift_log ? exp(eta) : eta;
  vector[N] bs  = exp(alpha[2] + u[2]');
  vector[N] ndt = exp(alpha[3] + u[3]');
  // upper-boundary responses use drift, lower ones the mirrored process
  rt[up] ~ wiener(bs[id[up]], ndt[id[up]], 0.5, drift[id[up]]);
  rt[lo] ~ wiener(bs[id[lo]], ndt[id[lo]], 0.5, -drift[id[lo]]);
  y ~ normal(beta0 + u' * beta, sigma);

  alpha[1] ~ normal(0, 3);
  alpha[2] ~ normal(-0.6, 1.3);
  alpha[3] ~ normal(-0.5, 2);
  tau ~ normal(0.7, 0.25);
  to_vector(z) ~ std_normal();
  beta0 ~ student_t(3, 0, 2.5);
  beta ~ normal(0, 1);
  sigma ~ normal(1, 0.3);
}
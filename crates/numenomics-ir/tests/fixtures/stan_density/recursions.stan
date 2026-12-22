data {
  int<lower=2> T;
  vector[T] y;
  array[T] int<lower=0, upper=1> hit;
}
transformed data {
  vector[T] before = rep_vector(0, T);
  for (t in 2 : T) {
    before[t] = before[t - 1] + hit[t - 1];
  }
}
parameters {
  real mu;
  real<lower=-1, upper=1> phi;
  real<lower=-1, upper=1> theta;
  real<lower=0> a0;
  real<lower=0, upper=1> a1;
  real<lower=0, upper=1 - a1> b1;
  real<lower=0, upper=1> p;
  ordered[2] centre;
}
model {
  vector[T] err;
  array[T] real variance;
  err[1] = y[1] - mu;
  variance[1] = 1;
  for (t in 2 : T) {
    err[t] = y[t] - (mu + phi * y[t - 1] + theta * err[t - 1]);
    variance[t] = a0 + a1 * square(y[t - 1] - mu) + b1 * variance[t - 1];
  }
  err ~ normal(0, 1.5);
  y ~ normal(mu, sqrt(variance));
  centre ~ normal(0, 2);
  for (t in 1 : T) {
    hit[t] ~ bernoulli(p ^ before[t] * 0.9);
    target += log_mix(a1, normal_lpdf(y[t] | centre[1], 1),
                      normal_lpdf(y[t] | centre[2], 1));
  }
}

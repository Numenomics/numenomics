functions {
  array[] real sir(real t, array[] real z, array[] real theta,
                   array[] real x_r, array[] int x_i) {
    real infections = theta[1] * (1 + x_r[1] * sin(t)) * z[1] * z[2] / x_i[1];
    return {-infections, infections - theta[2] * z[2]};
  }
}
data {
  int<lower=1> N;
  array[N] real ts;
  array[N] real<lower=0> y;
}
transformed data {
  array[1] real season = {0.3};
  array[1] int people = {100};
}
parameters {
  array[2] real<lower=0> theta;
  real<lower=0> first;
}
model {
  array[N, 2] real loose = integrate_ode_rk45(sir, {99, first}, 0, ts, theta,
                                              season, people, 1e-3, 1e-3, 8);
  array[N, 2] real tight = integrate_ode_rk45(sir, {99.0, 1.0}, 0, ts, theta,
                                              season, people);
  theta ~ lognormal(0, 1);
  first ~ lognormal(0, 1);
  y ~ normal(loose[ : , 2], 5);
  y ~ normal(tight[ : , 1], 40);
}

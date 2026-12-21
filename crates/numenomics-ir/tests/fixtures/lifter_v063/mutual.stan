data {
  int<lower=2> T;
  vector[T] y;
}
parameters {
  real mu;
  real phi;
  real theta;
}
model {
  vector[T] nu;
  vector[T] err;
  target += normal_lpdf(mu | 0, 1);
  nu[1] = mu;
  err[1] = y[1] - nu[1];
  for (t in 2 : T) {
    nu[t] = mu + phi * nu[t - 1] + theta * err[t - 1];
    err[t] = y[t] - nu[t];
  }
  target += normal_lpdf(err | 0, 1);
}

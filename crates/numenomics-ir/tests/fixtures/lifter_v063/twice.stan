data {
  int<lower=2> T;
  vector[T] y;
}
parameters {
  real r;
}
model {
  vector[T] x;
  target += normal_lpdf(r | 0, 1);
  x[1] = r;
  for (t in 2 : T) {
    x[t] = 0.5 * (x[t - 1] + tanh(r * x[t - 1]));
  }
  target += normal_lpdf(y | x, 1);
}

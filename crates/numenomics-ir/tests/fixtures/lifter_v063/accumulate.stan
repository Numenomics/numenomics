data {
  int<lower=1> T;
  vector[T] y;
}
parameters {
  real a;
  real b;
  real log_s;
}
model {
  real lp = 0;
  for (t in 1 : T) {
    lp = lp + normal_lpdf(y[t] | a + b * t / T + a * b * square(t * 1.0 / T), exp(log_s));
  }
  target += lp;
}

data {
  int<lower=2> T;
  vector[T] y;
}
parameters {
  real log_a0;
  real log_a1;
  real logit_b1;
}
model {
  vector[T] s;
  target += normal_lpdf(log_a0 | -1, 1);
  target += normal_lpdf(log_a1 | -2, 1);
  s[1] = 1;
  for (t in 2 : T) {
    s[t] = sqrt(exp(log_a0) + exp(log_a1) * square(y[t - 1])
                + inv_logit(logit_b1) * square(s[t - 1]));
  }
  target += normal_lpdf(y | 0, s);
  target += normal_lpdf(logit_b1 | 0, 2);
}

data {
  int<lower=2> d;
  matrix[d, d] A;
  matrix[d, d] Q;
  vector[d] b;
  vector[d] c;
}
parameters {
  vector[d] z;
}
model {
  vector[d] u = A * z + b;
  real s = 2 * u[2];
  vector[d] w = Q' * u + c;
  target += normal_lpdf(w[1] | 0, 3) + normal_lpdf(w[2 : d] | 0, exp(w[1] / 2)) + 1.5;
  target += -square(s);
}

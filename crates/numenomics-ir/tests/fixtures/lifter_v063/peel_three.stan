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
  vector[d] w = Q' * u + c;
  vector[d] v = A * w + c;
  target += normal_lpdf(v[1] | 0, 3) + normal_lpdf(v[2 : d] | 0, exp(v[1] / 2)) + 1.5;
}

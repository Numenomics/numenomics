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
  u = Q * u + c;
  u = A * u + c;
  target += normal_lpdf(u[1] | 0, 3) + normal_lpdf(u[2 : d] | 0, exp(u[1] / 2)) + 1.5;
}

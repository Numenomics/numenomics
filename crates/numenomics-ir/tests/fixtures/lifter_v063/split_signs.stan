data {
  real lambda;
  cov_matrix[2] S;
}
parameters {
  real a;
  real b;
  real c;
  vector[2] y;
}
model {
  target += normal_lpdf(a | 0, 1) - lambda * exp(b)
            - (multi_student_t_lpdf(y | 4, rep_vector(c, 2), S) - normal_lpdf(c | a, 2))
            + (-(-square(a)) - (b - 0.25 * c));
}

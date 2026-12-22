data {
  cov_matrix[3] S;
}
parameters {
  real tau;
  vector[3] theta;
  vector[3] y;
}
model {
  target += normal_lpdf(tau | 0, 3) + normal_lpdf(theta | 0, exp(tau / 2))
            + multi_student_t_lpdf(y | 4, theta, S);
}

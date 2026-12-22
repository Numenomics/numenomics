data {
  int<lower=1> N;
  int<lower=1> K;
  int<lower=1> P;
  array[N] real x;
  matrix[N, P] B;
  array[N] vector[K] w;
  vector[N] y;
}
parameters {
  real<lower=0> alpha;
  real<lower=0> rho;
  real<lower=0> sigma;
  vector[P] beta;
  matrix[N, K] z;
  cholesky_factor_corr[K] L;
  vector<lower=0>[K] tau;
  ordered[K] level;
}
transformed parameters {
  matrix[N, N] C = gp_exp_quad_cov(x, alpha, rho)
                   + diag_matrix(rep_vector(square(sigma), N));
  matrix[N, N] LC = cholesky_decompose(C);
  matrix[K, K] LS = diag_pre_multiply(tau, L);
  matrix[N, K] f = LC * z * LS';
}
model {
  matrix[K, K] S = multiply_lower_tri_self_transpose(LS);
  vector[K] lambda = eigenvalues_sym(S);
  vector[K] turned = eigenvectors_sym(S) * diag_matrix(sqrt(lambda))
                     * eigenvectors_sym(S)' * level;
  alpha ~ std_normal();
  rho ~ lognormal(0, 1);
  sigma ~ normal(0, 1);
  tau ~ cauchy(0, 2);
  L ~ lkj_corr_cholesky(2);
  to_vector(z) ~ std_normal();
  beta ~ normal(0, 1);
  level ~ normal(0, 3);
  w ~ multi_normal_cholesky(level, LS);
  y ~ multi_normal_cholesky(B * beta, LC);
  y ~ normal(f * turned, 1);
  target += -sum(log1p(lambda));
}

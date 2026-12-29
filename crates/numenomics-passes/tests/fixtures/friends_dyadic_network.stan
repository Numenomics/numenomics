// Friends v0.6: Dyadic social-relations Poisson network (natural centered, H=13, D=188) on u = A * z + b.
functions {
  real log_sech(real x) {
    real a = abs(x);
    return -(a + log1p_exp(-2.0 * a) - log2());
  }
  real log_lkj2_atanh(real eta) {
    return log(0.75) + 4.0 * log_sech(eta);
  }
}
data {
  int<lower=1> D;
  matrix[D, D] A;
  vector[D] b;
  real log_abs_det_A;
  int<lower=1> H;
  int<lower=1> K;
  array[K] int<lower=1, upper=H> hh_a;
  array[K] int<lower=1, upper=H> hh_b;
  array[K] int<lower=0> y_ab;
  array[K] int<lower=0> y_ba;
}
parameters {
  vector[D] z;
}
model {
  vector[D] u = A * z + b;
  real half_log_2pi = 0.5 * log(2.0 * pi());
  real alpha = u[1];
  real log_sg = u[2];
  real log_sr = u[3];
  real eta_gr = u[4];
  real log_sd = u[5];
  real eta_d = u[6];

  real sg = exp(log_sg);
  real sr = exp(log_sr);
  real sd = exp(log_sd);
  real rho_gr = tanh(eta_gr);
  real rho_d = tanh(eta_d);
  real inv_sech_gr = cosh(eta_gr);
  real inv_sech_d = cosh(eta_d);
  real lsech_gr = log_sech(eta_gr);
  real lsech_d = log_sech(eta_d);

  target += normal_lpdf(alpha | 0.0, 1.5)
          + normal_lpdf(sg | 0.0, 1.0) + log2() + log_sg
          + normal_lpdf(sr | 0.0, 1.0) + log2() + log_sr
          + log_lkj2_atanh(eta_gr)
          + normal_lpdf(sd | 0.0, 1.0) + log2() + log_sd
          + log_lkj2_atanh(eta_d);

  vector[H] g_eff;
  vector[H] r_eff;
  for (h in 1:H) {
    real gh = u[6 + 2 * h - 1];
    real rh = u[6 + 2 * h];
    g_eff[h] = gh;
    r_eff[h] = rh;
    real z0 = gh / sg;
    real z1 = (rh / sr - rho_gr * z0) * inv_sech_gr;
    target += -0.5 * (square(z0) + square(z1)) - (log_sg + log_sr + lsech_gr + 2.0 * half_log_2pi);
  }
  int off_d = 6 + 2 * H;
  vector[K] eta_ab;
  vector[K] eta_ba;
  for (k in 1:K) {
    real dab = u[off_d + 2 * k - 1];
    real dba = u[off_d + 2 * k];
    real z0 = dab / sd;
    real z1 = (dba / sd - rho_d * z0) * inv_sech_d;
    target += -0.5 * (square(z0) + square(z1)) - (2.0 * log_sd + lsech_d + 2.0 * half_log_2pi);
    eta_ab[k] = alpha + g_eff[hh_a[k]] + r_eff[hh_b[k]] + dab;
    eta_ba[k] = alpha + g_eff[hh_b[k]] + r_eff[hh_a[k]] + dba;
  }
  target += poisson_log_lpmf(y_ab | eta_ab) + poisson_log_lpmf(y_ba | eta_ba)
          + log_abs_det_A;
}

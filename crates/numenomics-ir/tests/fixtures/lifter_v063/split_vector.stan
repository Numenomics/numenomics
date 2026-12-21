parameters {
  vector[3] v;
  real s;
  real q;
}
model {
  target += v - s;
  target += square(v) + s * q;
}

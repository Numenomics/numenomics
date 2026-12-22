functions {
  real weird(real x) {
    return atan(x);
  }
}
parameters {
  real a;
  real b;
  real k;
}
model {
  target += -(square(a) - (weird(k) - square(b))) - (-3 * a * b);
}

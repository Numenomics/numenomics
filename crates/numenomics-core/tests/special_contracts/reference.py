#!/usr/bin/env python3
"""Reference values for `special_contracts.rs`, from mpmath with 60 digits.

    pip install mpmath
    python3 reference.py | rustfmt --edition 2024 > reference.rs

Arguments are doubles, taken exactly. Results are rounded to the nearest double.
"""

import math

from mpmath import mp, mpf

mp.dps = 60
SUBNORMAL = 5e-324


def ln_normal_cdf(x):
    with mp.workdps(80):
        z = mpf(x) / mp.sqrt(2)
        return mp.log1p(-mp.erfc(z) / 2) if x > 0 else mp.log(mp.erfc(-z) / 2)


def normal_quantile(p):
    with mp.workdps(80):
        p = mpf(p)
        if p == mpf(1) / 2:
            return mpf(0)
        tail = min(p, 1 - p)
        x = -mp.sqrt(-2 * mp.log(tail)) if tail < 0.02 else (tail - 0.5) * mp.sqrt(2 * mp.pi)
        for _ in range(200):
            f = ln_normal_cdf(x) - mp.log(tail)
            step = f / mp.exp(-x * x / 2 - mp.log(2 * mp.pi) / 2 - ln_normal_cdf(x))
            x -= step
            if abs(step) < mpf(10) ** -65 * max(1, abs(x)):
                break
        else:
            raise ArithmeticError(p)
        return x if p < 0.5 else -x


def gamma_tails(a, x):
    """`(P(a, x), Q(a, x))`. mpmath's own `gammainc` gives up for large `a`; the two agree below."""
    a, x = mpf(a), mpf(x)
    with mp.workdps(100):
        kernel = mp.exp(a * mp.log(x) - x - mp.loggamma(a))
        tiny = mpf(10) ** -95
        if x < a + 1:
            term = total = 1 / a
            k = a
            while term > total * tiny:
                k += 1
                term *= x / k
                total += term
            return kernel * total, 1 - kernel * total
        # Continued fraction by Lentz's recurrence.
        b = x + 1 - a
        d = 1 / b
        c, h, i = b, d, 0
        step = mpf(0)
        while abs(step - 1) > tiny:
            i += 1
            b += 2
            n = -i * (i - a)
            if n == 0:
                break
            d = 1 / (b + n * d)
            c = b + n / c if i > 1 else b
            step = c * d
            h *= step
        return 1 - kernel * h, kernel * h


def beta_inc(a, b, x, y):
    with mp.workdps(80):
        a, b, x, y = map(mpf, (a, b, x, y))
        if x <= y:
            return mp.betainc(a, b, 0, x, regularized=True)
        return 1 - mp.betainc(b, a, 0, y, regularized=True)


def signed(xs):
    return sorted({s * x for x in xs for s in (-1.0, 1.0)})


LINE = signed([1e-300, 1e-17, 1e-9, 1e-3, 0.1, 0.3, 0.49, 0.5, 0.51, 0.69, 1.0, 1.7, 2.5, 3.99, 4.0, 4.01, 6.0])
LOGISTIC = signed([1e-300, 1e-17, 1e-9, 0.1, 0.88, 0.89, 1.0, 3.0, 19.9, 20.1, 36.0, 37.5, 300.0, 699.5, 700.5, 707.0])
GAMMA = [
    SUBNORMAL, 1e-310, 1e-100, 9e-18, 1.1e-17, 1e-8, 0.1, 0.3, 0.4999, 0.5, 0.9, 1.0, 1.0000001, 1.2, 1.4616321449683623,
    1.5, 1.9999, 2.0, 2.0001, 3.0, 5.5, 9.99, 10.0, 10.01, 25.0, 171.7, 1e3, 1e6, 1e15, 1e100, 1e305, 2.5e305,
]
GAMMA_NEGATIVE = [-1e-310, -1e-9, -0.3, -0.5, -0.999, -1.5, -2.25, -7.75, -30.5, -100.125]
INCOMPLETE = [
    (a, a * f)
    for a in (0.01, 0.5, 1.0, 2.5, 9.99, 10.0, 60.0, 1e3, 1e5)
    for f in (1e-10, 0.1, 0.5, 0.9, 0.99, 1.0, 1.01, 1.1, 1.6, 4.0, 30.0)
]
BETA = [
    (a, b, x, 1.0 - x)
    for a, b in ((0.5, 0.5), (1.0, 3.0), (2.5, 0.5), (0.5, 40.0), (30.5, 70.5), (500.0, 0.5), (4000.5, 6000.5), (0.05, 7.0))
    for x in (2.0**-40, 0.0625, 0.25, 0.390625, 0.5, 0.75, 0.96875, 1.0 - 2.0**-30)
] + [(a, 0.5, 1.0, u) for a in (0.5, 2.0, 50.0) for u in (1e-300, 1e-40, 1e-17)]

TABLES = {
    "SOFTPLUS": [(x, mp.log1p(mp.exp(mpf(x)))) for x in LOGISTIC],
    "SIGMOID": [(x, 1 / (1 + mp.exp(-mpf(x)))) for x in LOGISTIC],
    "ERF": [(x, mp.erf(mpf(x))) for x in LINE],
    "ERFC": [(x, mp.erfc(mpf(x))) for x in LINE + [10.0, 20.0, 26.0, 26.5]],
    "NORMAL_CDF": [
        (x, mp.erfc(-mpf(x) / mp.sqrt(2)) / 2) for x in LINE + [-37.5, -37.1234567, -30.3, -20.7, -10.1, -8.3, 8.0, 9.0]
    ],
    "NORMAL_LCDF": [
        (x, ln_normal_cdf(x)) for x in LINE + [-1e4, -300.0, -40.0, -37.123, -20.0, -8.3, 8.0, 20.0, 37.0]
    ],
    "NORMAL_QUANTILE": [
        (p, normal_quantile(p))
        for p in [
            SUBNORMAL, 1e-320, 1e-308, 1e-300, 1e-100, 1e-20, 1e-10, 1e-3, 0.02, 0.0242499, 0.02425, 0.0242501, 0.05, 0.1,
            0.2, 0.3, 0.45, 0.4999999, 0.5 - 2.0**-54, 0.5, 0.5 + 2.0**-53, 0.5000001, 0.6, 0.8, 0.9, 0.975, 0.9757499,
            0.97575, 0.9757501, 0.99, 0.999999, 1.0 - 1e-12, 1.0 - 2.0**-53,
        ]
    ],
    "LGAMMA": [(x, mp.log(abs(mp.gamma(mpf(x)))) if x < 1e4 else mp.loggamma(mpf(x))) for x in GAMMA],
    "LGAMMA_NEGATIVE": [(x, mp.log(abs(mp.gamma(mpf(x))))) for x in GAMMA_NEGATIVE],
    "POLYGAMMA": [
        (n, x, mp.psi(n, mpf(x)))
        for n in range(7)
        for x in (1e-3, 0.3, 1.0, 1.4616321449683623, 2.0, 7.5, 15.9, 16.0, 22.5, 1e3, 1e8)
    ],
    "LN_GAMMA_Q": [(a, x, mp.log(gamma_tails(a, x)[1])) for a, x in INCOMPLETE],
    "GAMMA_P": [(a, x, gamma_tails(a, x)[0]) for a, x in INCOMPLETE],
    "BETA_INC": [(a, b, x, y, beta_inc(a, b, x, y)) for a, b, x, y in BETA],
    "LOG_DIFF_EXP": [
        (a, b, mpf(a) + mp.log(-mp.expm1(mpf(b) - mpf(a))))
        for a, b in [
            (0.0, -1e-12), (1.0, 0.9999), (0.3, -0.3), (0.3, -0.5), (2.0, -1.0), (-700.0, -710.0), (1e3, 1e3 - 0.25),
            (5.0, -800.0),
        ]
    ],
    "LOG_ADD_EXP": [
        (a, b, max(mpf(a), mpf(b)) + mp.log1p(mp.exp(-abs(mpf(a) - mpf(b)))))
        for a, b in [
            (0.0, 0.0), (1.0, 2.0), (0.0, -0.88), (0.0, -0.9), (1e-3, -1e-3), (-1e3, -1003.0), (1e6, 1e6 - 0.5),
            (0.0, -36.0), (0.0, -745.0), (1e300, 1.0), (-0.7, -0.68),
        ]
    ],
}


def literal(v):
    v = float(v)
    assert math.isfinite(v), v
    return repr(v)


for a, x in INCOMPLETE:
    if a <= 60:
        q = mp.gammainc(mpf(a), mpf(x), mp.inf, regularized=True)
        assert abs(gamma_tails(a, x)[1] / q - 1) < mpf(10) ** -40, (a, x)

print("//! Generated by `reference.py`. Do not edit.\n")
for name, rows in TABLES.items():
    print(f"pub const {name}: [[f64; {len(rows[0])}]; {len(rows)}] = [")
    for row in rows:
        print("    [" + ", ".join(literal(v) for v in row) + "],")
    print("];\n")

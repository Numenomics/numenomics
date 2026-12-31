#!/usr/bin/env python3
"""Fail on a second implementation of a plain f64 maths routine.

`numenomics-core` holds the one implementation of each (`special`, `stats`, `simd`). This lint
rejects a definition of one of their names, or of a usual alias, anywhere else in the workspace,
except for the variants in ALLOWED, which compute something else. `tests/` directories are not
checked: a test may hold an independent reference.

It compares names only, so it catches the usual copy, not one under a new name.
"""

from __future__ import annotations

import pathlib
import re
import sys

HOME = "crates/numenomics-core/"

ROUTINES = {
    "simd::dot": r"dot(_fast|_slice|_product)?",
    "simd::cholesky_in_place": r"cholesky(_in_place|_f64|_spd|_lower|_packed)?",
    "special::softplus": r"softplus(_gate)?|log1p_?exp",
    "special::sigmoid": r"sigmoid|logistic|expit|inv_logit",
    "special::softplus_and_sigmoid": r"softplus_and_sigmoid",
    "special::log_sigmoid": r"log_sigmoid",
    "special::log_add_exp": r"log_?add_?exp",
    "special::log_sum_exp": r"\w*log_?sum_?exp",
    "special::log_diff_exp": r"log_?diff_?exp",
    "special::erf": r"erf(_f64|_scalar|_approx)?",
    "special::erfc": r"erfc(_f64|_scalar|_approx)?",
    "special::normal_cdf": r"norm(al)?_cdf(_f64)?|ndtr",
    "special::normal_lcdf": r"norm(al)?_l(og_)?c?cdf(_f64)?|log_ndtr",
    "special::normal_quantile": r"norm(al)?_quantile|ndtri|(inv_)?norm(al)?_(inv_|ppf)\w*|inv_norm(al)?_cdf(_f64)?",
    "special::lgamma": r"lgamma(_pos)?|ln_gamma(_f64)?",
    "special::digamma": r"digamma|trigamma|polygamma",
    "special::gamma_p": r"(reg_)?(lower_)?(inc_)?gamma_p|gammp",
    "special::gamma_q": r"(reg_)?(ln_)?gamma_q(_cf)?|gammq",
    "special::beta_inc": r"beta_inc|(reg_)?inc(omplete)?_beta|reg_incomplete_beta|beta_?cf|beta_fraction",
    "stats::median": r"median(_f64|_in_place|_slice|_pair|_sorted)?|lower_median",
    "stats::quantile_sorted": r"(sorted_quantile|quantile_sorted)",
}

# Definitions that share a name but compute something else, by file.
ALLOWED = {
    "crates/numenomics-ir/src/scalar.rs": (
        "the `Real` trait: f64 forwards to core; dual numbers and jets carry derivatives",
        "softplus sigmoid log_sigmoid erf normal_lcdf normal_lccdf log_add_exp log_diff_exp lgamma "
        "polygamma logsumexp cholesky",
    ),
    "crates/numenomics-ir/src/interval.rs": (
        "outward-rounded intervals",
        "softplus sigmoid erf normal_lcdf lgamma polygamma log_add_exp logsumexp",
    ),
    "crates/numenomics-ir/src/graph/expr.rs": (
        "builds expression nodes",
        "softplus sigmoid log_sigmoid normal_lcdf normal_lccdf log_add_exp log_diff_exp",
    ),
    "crates/numenomics-ir/src/density_builder.rs": (
        "builds IR expression nodes for regularized incomplete gamma and beta special functions",
        "gamma_p gamma_q inc_beta",
    ),
    "crates/numenomics-ir/src/stan_mir.rs": ("builds expression nodes", "log_add_exp"),
    "crates/numenomics-ir/src/linalg.rs": (
        "Cholesky over any `Real`, and the choice between core and faer by size",
        "cholesky_in_place cholesky_f64",
    ),
    "crates/numenomics-ref/src/math.rs": (
        "zero-shared-kernel independent reference oracle (RFC-000); intentionally avoids numenomics-core",
        "log_add_exp log_sum_exp softplus sigmoid lgamma cholesky_lower log_diff_exp erfc_approx "
        "erf_approx normal_lcdf normal_lccdf",
    ),
}

DEFINITION = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:(?:const|unsafe|async)\s+)*fn\s+(\w+)")
CONSTANT = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?const\s+(?:HALF_LN_2_?PI|HALF_LOG_2_?PI|LN_2PI)\s*:")


def routine(name: str) -> str | None:
    return next((home for home, names in ROUTINES.items() if re.fullmatch(names, name)), None)


def check(root: pathlib.Path) -> list[str]:
    errors = []
    unused = {(path, name) for path, (_, names) in ALLOWED.items() for name in names.split()}
    files = sorted(f for top in ("crates", "bindings") for f in (root / top).rglob("*.rs"))
    if not files:
        return [f"no Rust files under {root}"]
    for file in files:
        path = file.relative_to(root)
        if path.as_posix().startswith(HOME) or {"tests", "target"} & set(path.parts):
            continue
        for number, line in enumerate(file.read_text(encoding="utf-8").splitlines(), 1):
            if CONSTANT.match(line):
                errors.append(f"{path}:{number}: use `numenomics_core::special::HALF_LN_2PI`")
            found = DEFINITION.match(line)
            home = found and routine(found[1])
            if not home:
                continue
            if found[1] in ALLOWED.get(path.as_posix(), ("", ""))[1].split():
                unused.discard((path.as_posix(), found[1]))
            else:
                errors.append(f"{path}:{number}: `{found[1]}` duplicates `numenomics_core::{home}`")
    errors += [f"{path}: `{name}` is in ALLOWED but not defined" for path, name in sorted(unused)]
    return errors


def main() -> int:
    errors = check(pathlib.Path(__file__).resolve().parent.parent.parent)
    for error in errors:
        print(f"error: {error}", file=sys.stderr)
    if errors:
        print(
            "Call the routine in numenomics-core. If this is a different function, add it to "
            "ALLOWED in .github/scripts/math_routines.py with the reason.",
            file=sys.stderr,
        )
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
